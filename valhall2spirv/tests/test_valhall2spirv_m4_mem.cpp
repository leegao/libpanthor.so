#include "analysis/vh_direct_desc_precheck.h"
#include "analysis/vh_structurize.h"
#include "ir/spv_validate.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "valhall_to_spirv_vulkend.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"

#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unordered_map>
#include <vector>

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,      \
                         #cond);                                                              \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

namespace {

// Minimal real Valhall v11 instruction encoder using nterp's single-source opcode metadata.
uint64_t encode_vh_op(uint16_t op_id,
                      uint8_t dst_or_sr,
                      uint8_t src0,
                      uint8_t src1,
                      uint32_t imm16,
                      uint8_t flow_ctrl,
                      uint64_t extra_bits = 0ULL) {
    CHECK(op_id < nterp::kNterpTotalSpecs);
    const auto &m = nterp::kNterpOpMeta[op_id];
    uint64_t raw = 0ULL;
    raw |= static_cast<uint64_t>(src0 & 0xFFu);
    raw |= static_cast<uint64_t>(src1 & 0xFFu) << 8;
    if (imm16 != 0u) {
        raw |= static_cast<uint64_t>(imm16 & 0xFFFFu) << 8;
    }
    if (v2s::kVhLowerRules[op_id].dispatch <= v2s::VH_LDISP_ALU64) {
        raw |= (3ULL << 46);
    }
    raw |= static_cast<uint64_t>(dst_or_sr & 0x3Fu) << 40;
    raw |= static_cast<uint64_t>(flow_ctrl & 0xFu) << 59;
    raw |= extra_bits;
    raw = (raw & ~m.mask) | m.value;
    raw = (raw | m.reserved_one) & ~m.reserved_zero;
    // Satisfy Valhall v11 field restriction rules (e.g., LOAD sign-extension mode at bit 33).
    const auto &dm = v2s::kVhOpMeta[op_id];
    for (uint16_t ri = 0; ri < dm.restrict_count; ++ri) {
        const auto &rule = v2s::kVhRestrictRules[dm.restrict_start + ri];
        const uint64_t fmask = (1ULL << rule.width) - 1ULL;
        const uint32_t cur = static_cast<uint32_t>((raw >> rule.pos) & fmask);
        if (((rule.allowed_mask >> cur) & 1ULL) == 0ULL && rule.allowed_mask != 0ULL) {
            const uint32_t first_ok = static_cast<uint32_t>(__builtin_ctzll(rule.allowed_mask));
            raw = (raw & ~(fmask << rule.pos)) | (static_cast<uint64_t>(first_ok) << rule.pos);
        }
    }
    return raw;
}

uint64_t encode_lea_buf_imm(uint8_t dst, uint8_t off_src, uint32_t tbl, uint32_t idx, uint8_t flow = 0u) {
    uint32_t enc_tbl = (tbl >= 60u) ? ((tbl & 3u) | 12u) : (tbl & 0xFu);
    uint64_t extra = (static_cast<uint64_t>(enc_tbl & 0xFu) << 8) |
                     (static_cast<uint64_t>(idx & 0xFu) << 12);
    return encode_vh_op(nterp::NTERP_OP_LEA_BUF_IMM, dst, off_src, 0u, 0u, flow, extra);
}

uint64_t encode_atom(uint16_t op_id, uint8_t sr_in, uint8_t sr_out, uint8_t addr_src,
                     uint8_t byte_off, uint32_t sub_opc, uint8_t flow = 0u) {
    uint64_t extra = (static_cast<uint64_t>(byte_off) << 8) |
                     (static_cast<uint64_t>(sr_out & 0x3Fu) << 16) |
                     (static_cast<uint64_t>(sub_opc & 0xFu) << 22);
    return encode_vh_op(op_id, sr_in, addr_src, 0u, 0u, flow, extra);
}

// Sparse 48-bit guest page table for both vulkend_mem and src/nterp.
struct SparseGuestMem {
    std::unordered_map<uint64_t, std::vector<uint8_t>> pages;

    void map(uint64_t va, size_t size_bytes) {
        const uint64_t start = (va & 0x0000FFFFFFFFFFFFULL) & ~0xFFFULL;
        const uint64_t end = ((va & 0x0000FFFFFFFFFFFFULL) + size_bytes + 0xFFFULL) & ~0xFFFULL;
        for (uint64_t p = start; p < end; p += 4096u) {
            if (pages.find(p) == pages.end()) {
                pages[p].assign(4096u, 0u);
            }
        }
    }

    static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn,
                            vulkend_page_info_t *out) {
        auto *self = static_cast<SparseGuestMem *>(ctx);
        const uint64_t va_page = (vpn << 12) & 0x0000FFFFFFFFFFFFULL;
        auto it = self->pages.find(va_page);
        if (it == self->pages.end()) return false;
        out->host_ptr = it->second.data();
        out->phys_addr = va_page;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        out->valid = true;
        return true;
    }
};

// Minimal Vulkan 1.3 Lavapipe runner supporting PhysicalStorageBuffer64, Int64Atomics,
// and the reconciled Set 0 / Set 1 / Set 3 compute layout.
struct LavapipeM4Runner {
    void *lib = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0u;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSetLayout set0_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout set1_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout set2_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout set3_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;

    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkCreateInstance create_inst = nullptr;
    PFN_vkDestroyInstance destroy_inst = nullptr;
    PFN_vkEnumeratePhysicalDevices enum_phys = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qprops = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mprops = nullptr;
    PFN_vkCreateDevice create_dev = nullptr;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    PFN_vkDestroyDevice destroy_dev = nullptr;
    PFN_vkGetDeviceQueue get_queue = nullptr;
    PFN_vkCreateBuffer create_buf = nullptr;
    PFN_vkDestroyBuffer destroy_buf = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buf_req = nullptr;
    PFN_vkAllocateMemory alloc_mem = nullptr;
    PFN_vkFreeMemory free_mem = nullptr;
    PFN_vkBindBufferMemory bind_buf = nullptr;
    PFN_vkMapMemory map_mem = nullptr;
    PFN_vkUnmapMemory unmap_mem = nullptr;
    PFN_vkGetBufferDeviceAddress get_bda = nullptr;
    PFN_vkCreateDescriptorSetLayout create_dsl = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_dsl = nullptr;
    PFN_vkCreatePipelineLayout create_pl = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pl = nullptr;
    PFN_vkCreateShaderModule create_sm = nullptr;
    PFN_vkDestroyShaderModule destroy_sm = nullptr;
    PFN_vkCreateComputePipelines create_cp = nullptr;
    PFN_vkDestroyPipeline destroy_pipe = nullptr;
    PFN_vkCreateDescriptorPool create_dp = nullptr;
    PFN_vkDestroyDescriptorPool destroy_dp = nullptr;
    PFN_vkAllocateDescriptorSets alloc_ds = nullptr;
    PFN_vkResetDescriptorPool reset_dp = nullptr;
    PFN_vkUpdateDescriptorSets update_ds = nullptr;
    PFN_vkCreateCommandPool create_cpool = nullptr;
    PFN_vkDestroyCommandPool destroy_cpool = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cb = nullptr;
    PFN_vkFreeCommandBuffers free_cb = nullptr;
    PFN_vkBeginCommandBuffer begin_cb = nullptr;
    PFN_vkEndCommandBuffer end_cb = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipe = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_ds = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkQueueWaitIdle queue_wait = nullptr;

    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void *ptr = nullptr;
        uint64_t bda = 0ULL;
        VkDeviceSize size = 0u;
    };

    bool init() {
        lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return false;
        gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
        if (!gipa) return false;
        create_inst = reinterpret_cast<PFN_vkCreateInstance>(gipa(VK_NULL_HANDLE, "vkCreateInstance"));
        if (!create_inst) return false;

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "test_valhall2spirv_m4_mem";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) return false;

        destroy_inst = reinterpret_cast<PFN_vkDestroyInstance>(gipa(inst, "vkDestroyInstance"));
        enum_phys = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(gipa(inst, "vkEnumeratePhysicalDevices"));
        get_qprops = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties"));
        get_mprops = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa(inst, "vkGetPhysicalDeviceMemoryProperties"));
        create_dev = reinterpret_cast<PFN_vkCreateDevice>(gipa(inst, "vkCreateDevice"));
        gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst, "vkGetDeviceProcAddr"));

        uint32_t cnt = 0;
        enum_phys(inst, &cnt, nullptr);
        if (cnt == 0) return false;
        std::vector<VkPhysicalDevice> devs(cnt);
        enum_phys(inst, &cnt, devs.data());
        phys = devs[0];

        uint32_t qcnt = 0;
        get_qprops(phys, &qcnt, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qcnt);
        get_qprops(phys, &qcnt, qps.data());
        for (uint32_t i = 0; i < qcnt; ++i) {
            if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qfam = i;
                break;
            }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkPhysicalDeviceFeatures feats{};
        feats.shaderInt64 = VK_TRUE;

        VkPhysicalDeviceShaderAtomicInt64Features a64{};
        a64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
        a64.shaderBufferInt64Atomics = VK_TRUE;

        VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
        f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        f16i8.shaderFloat16 = VK_TRUE;
        f16i8.shaderInt8 = VK_TRUE;
        f16i8.pNext = &a64;

        VkPhysicalDeviceBufferDeviceAddressFeatures bda{};
        bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        bda.bufferDeviceAddress = VK_TRUE;
        bda.pNext = &f16i8;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &bda;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &feats;
        if (create_dev(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;

#define LD(f, n) f = reinterpret_cast<decltype(f)>(gdpa(dev, n))
        LD(destroy_dev, "vkDestroyDevice");
        LD(get_queue, "vkGetDeviceQueue");
        LD(create_buf, "vkCreateBuffer");
        LD(destroy_buf, "vkDestroyBuffer");
        LD(get_buf_req, "vkGetBufferMemoryRequirements");
        LD(alloc_mem, "vkAllocateMemory");
        LD(free_mem, "vkFreeMemory");
        LD(bind_buf, "vkBindBufferMemory");
        LD(map_mem, "vkMapMemory");
        LD(unmap_mem, "vkUnmapMemory");
        LD(get_bda, "vkGetBufferDeviceAddress");
        LD(create_dsl, "vkCreateDescriptorSetLayout");
        LD(destroy_dsl, "vkDestroyDescriptorSetLayout");
        LD(create_pl, "vkCreatePipelineLayout");
        LD(destroy_pl, "vkDestroyPipelineLayout");
        LD(create_sm, "vkCreateShaderModule");
        LD(destroy_sm, "vkDestroyShaderModule");
        LD(create_cp, "vkCreateComputePipelines");
        LD(destroy_pipe, "vkDestroyPipeline");
        LD(create_dp, "vkCreateDescriptorPool");
        LD(destroy_dp, "vkDestroyDescriptorPool");
        LD(alloc_ds, "vkAllocateDescriptorSets");
        LD(reset_dp, "vkResetDescriptorPool");
        LD(update_ds, "vkUpdateDescriptorSets");
        LD(create_cpool, "vkCreateCommandPool");
        LD(destroy_cpool, "vkDestroyCommandPool");
        LD(alloc_cb, "vkAllocateCommandBuffers");
        LD(free_cb, "vkFreeCommandBuffers");
        LD(begin_cb, "vkBeginCommandBuffer");
        LD(end_cb, "vkEndCommandBuffer");
        LD(cmd_bind_pipe, "vkCmdBindPipeline");
        LD(cmd_bind_ds, "vkCmdBindDescriptorSets");
        LD(cmd_dispatch, "vkCmdDispatch");
        LD(queue_submit, "vkQueueSubmit");
        LD(queue_wait, "vkQueueWaitIdle");
#undef LD

        get_queue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = qfam;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        CHECK(create_cpool(dev, &cpci, nullptr, &cmd_pool) == VK_SUCCESS);

        VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256u};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 64u;
        dpci.poolSizeCount = 1u;
        dpci.pPoolSizes = &psz;
        CHECK(create_dp(dev, &dpci, nullptr, &desc_pool) == VK_SUCCESS);

        VkDescriptorSetLayoutBinding s0b[3] = {
            {0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {14u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {15u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dl0{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, s0b};
        CHECK(create_dsl(dev, &dl0, nullptr, &set0_layout) == VK_SUCCESS);

        VkDescriptorSetLayoutBinding s1b[4] = {};
        for (uint32_t i = 0; i < 4u; ++i) {
            s1b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dl1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, s1b};
        CHECK(create_dsl(dev, &dl1, nullptr, &set1_layout) == VK_SUCCESS);

        VkDescriptorSetLayoutCreateInfo dl2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr};
        CHECK(create_dsl(dev, &dl2, nullptr, &set2_layout) == VK_SUCCESS);

        VkDescriptorSetLayoutBinding s3b[2] = {
            {8u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dl3{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, s3b};
        CHECK(create_dsl(dev, &dl3, nullptr, &set3_layout) == VK_SUCCESS);

        VkDescriptorSetLayout all_sets[4] = {set0_layout, set1_layout, set2_layout, set3_layout};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 4u;
        plci.pSetLayouts = all_sets;
        CHECK(create_pl(dev, &plci, nullptr, &pipe_layout) == VK_SUCCESS);
        return true;
    }

    uint32_t find_mem_type(uint32_t bits) const {
        VkPhysicalDeviceMemoryProperties mp{};
        get_mprops(phys, &mp);
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
                return i;
            }
        }
        return 0u;
    }

    Buf create_bda_buf(VkDeviceSize sz) {
        Buf b{};
        b.size = sz;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        CHECK(create_buf(dev, &bci, nullptr, &b.buf) == VK_SUCCESS);
        VkMemoryRequirements mr{};
        get_buf_req(dev, b.buf, &mr);
        VkMemoryAllocateFlagsInfo afi{};
        afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &afi;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem_type(mr.memoryTypeBits);
        CHECK(alloc_mem(dev, &mai, nullptr, &b.mem) == VK_SUCCESS);
        CHECK(bind_buf(dev, b.buf, b.mem, 0u) == VK_SUCCESS);
        CHECK(map_mem(dev, b.mem, 0u, sz, 0u, &b.ptr) == VK_SUCCESS);
        std::memset(b.ptr, 0, sz);
        VkBufferDeviceAddressInfo bai{};
        bai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bai.buffer = b.buf;
        b.bda = get_bda(dev, &bai);
        CHECK(b.bda != 0ULL);
        return b;
    }

    void destroy_bda_buf(Buf &b) {
        if (b.ptr) unmap_mem(dev, b.mem);
        if (b.buf) destroy_buf(dev, b.buf, nullptr);
        if (b.mem) free_mem(dev, b.mem, nullptr);
        b = Buf{};
    }

    void dispatch(const std::vector<uint32_t> &spv,
                  const Buf &fau,
                  const Buf &bda_tbl,
                  const Buf &fault_fb,
                  const Buf ssbos[4],
                  const Buf &wls,
                  const Buf &tls,
                  uint32_t gx = 1u, uint32_t gy = 1u, uint32_t gz = 1u) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv.size() * sizeof(uint32_t);
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        CHECK(create_sm(dev, &smci, nullptr, &sm) == VK_SUCCESS);

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.layout = pipe_layout;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        VkPipeline pipe = VK_NULL_HANDLE;
        CHECK(create_cp(dev, VK_NULL_HANDLE, 1u, &cpci, nullptr, &pipe) == VK_SUCCESS);

        CHECK(reset_dp(dev, desc_pool, 0u) == VK_SUCCESS);
        VkDescriptorSetLayout dls[4] = {set0_layout, set1_layout, set2_layout, set3_layout};
        VkDescriptorSet sets[4] = {};
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool;
        dsai.descriptorSetCount = 4u;
        dsai.pSetLayouts = dls;
        CHECK(alloc_ds(dev, &dsai, sets) == VK_SUCCESS);

        VkDescriptorBufferInfo bi[9] = {
            {fau.buf, 0u, fau.size},
            {bda_tbl.buf, 0u, bda_tbl.size},
            {fault_fb.buf, 0u, fault_fb.size},
            {ssbos[0].buf, 0u, ssbos[0].size},
            {ssbos[1].buf, 0u, ssbos[1].size},
            {ssbos[2].buf, 0u, ssbos[2].size},
            {ssbos[3].buf, 0u, ssbos[3].size},
            {wls.buf, 0u, wls.size},
            {tls.buf, 0u, tls.size},
        };
        VkWriteDescriptorSet writes[9] = {};
        auto set_w = [&](uint32_t idx, VkDescriptorSet ds, uint32_t bind) {
            writes[idx].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[idx].dstSet = ds;
            writes[idx].dstBinding = bind;
            writes[idx].descriptorCount = 1u;
            writes[idx].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[idx].pBufferInfo = &bi[idx];
        };
        set_w(0, sets[0], 0u);
        set_w(1, sets[0], 14u);
        set_w(2, sets[0], 15u);
        set_w(3, sets[1], 0u);
        set_w(4, sets[1], 1u);
        set_w(5, sets[1], 2u);
        set_w(6, sets[1], 3u);
        set_w(7, sets[3], 8u);
        set_w(8, sets[3], 9u);
        update_ds(dev, 9u, writes, 0u, nullptr);

        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                         cmd_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
        CHECK(alloc_cb(dev, &cbai, &cb) == VK_SUCCESS);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                      VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        CHECK(begin_cb(cb, &cbbi) == VK_SUCCESS);
        cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0u, 4u, sets, 0u, nullptr);
        cmd_dispatch(cb, gx, gy, gz);
        CHECK(end_cb(cb) == VK_SUCCESS);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
        CHECK(queue_submit(queue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS);
        CHECK(queue_wait(queue) == VK_SUCCESS);

        free_cb(dev, cmd_pool, 1u, &cb);
        destroy_pipe(dev, pipe, nullptr);
        destroy_sm(dev, sm, nullptr);
    }

    ~LavapipeM4Runner() {
        if (dev) {
            if (pipe_layout) destroy_pl(dev, pipe_layout, nullptr);
            if (set0_layout) destroy_dsl(dev, set0_layout, nullptr);
            if (set1_layout) destroy_dsl(dev, set1_layout, nullptr);
            if (set2_layout) destroy_dsl(dev, set2_layout, nullptr);
            if (set3_layout) destroy_dsl(dev, set3_layout, nullptr);
            if (desc_pool) destroy_dp(dev, desc_pool, nullptr);
            if (cmd_pool) destroy_cpool(dev, cmd_pool, nullptr);
            destroy_dev(dev, nullptr);
        }
        if (inst) destroy_inst(inst, nullptr);
        if (lib) dlclose(lib);
    }
};

void validate_spv_or_die(const std::vector<uint32_t> &spv, const char *label) {
    v2s::SpvValidateReport vr = v2s::validate_spirv_out_of_process(spv.data(), spv.size());
    if (vr.status == v2s::SpvValidateStatus::InvalidSpirv ||
        vr.status == v2s::SpvValidateStatus::SpawnError) {
        std::fprintf(stderr, "[FAIL] spirv-val failed for %s:\n%s\n%s\n",
                     label, vr.validator_stderr.c_str(), vr.disassembly.c_str());
        std::abort();
    }
}

void test_4a_srt_fast_path(LavapipeM4Runner &vk) {
    // r60 = GlobalInvocationId.x; byte_off = r60 << 2
    // LEA_BUF_IMM r10:r11, [tbl=0, idx=0] + byte_off
    // LOAD.i32 r12, [r10:r11]
    // IADD_IMM.i32 r12, r12, #42
    // LEA_BUF_IMM r14:r15, [tbl=0, idx=1] + byte_off
    // STORE.i32 [r14:r15], r12 (FLOW_END)
    uint64_t prog[7] = {
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 9, 60, 60, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 9, 9, 9, 0, 0),
        encode_lea_buf_imm(10, 9, 0u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_LOAD_i32, 12, 10, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_IMM_i32, 12, 12, 0, 42u, 0),
        encode_lea_buf_imm(14, 9, 0u, 1u, 0u),
        encode_vh_op(nterp::NTERP_OP_STORE_i32, 12, 14, 0, 0, 15),
    };

    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = 11u;
    opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts.workgroup_size[0] = 16u;
    opts.srt_ssbo_count = 2u;

    std::vector<uint32_t> spv;
    v2s::VhCfgTranslateStats stats{};
    v2s::VhCfgDiag diag{};
    auto st_tr = v2s::vh_translate_compute_cfg(prog, 7u, opts, spv, &stats, &diag);
    if (st_tr != v2s::VhCfgStatus::Ok) {
        std::fprintf(stderr, "translate failed st=%d pc=%u op=%u msg=%s\n",
                     (int)st_tr, diag.fault_pc, diag.fault_opcode, diag.message.c_str());
    }
    CHECK(st_tr == v2s::VhCfgStatus::Ok);
    CHECK(!stats.uses_bda);
    CHECK((stats.used_ssbo_mask & 0x3u) == 0x3u);
    validate_spv_or_die(spv, "4A_srt_fast_path");

    auto fau = vk.create_bda_buf(1024u);
    auto bda_tbl = vk.create_bda_buf(VULKEND_BDA_HASH_SLOTS * sizeof(vulkend_bda_hash_slot_t));
    auto fault_fb = vk.create_bda_buf(64u);
    LavapipeM4Runner::Buf ssbos[4] = {
        vk.create_bda_buf(256u), vk.create_bda_buf(256u),
        vk.create_bda_buf(64u), vk.create_bda_buf(64u),
    };
    auto wls = vk.create_bda_buf(64u);
    auto tls = vk.create_bda_buf(64u);

    auto *in0 = static_cast<uint32_t *>(ssbos[0].ptr);
    for (uint32_t i = 0; i < 16u; ++i) in0[i] = 100u + i * 7u;

    vk.dispatch(spv, fau, bda_tbl, fault_fb, ssbos, wls, tls, 1u, 1u, 1u);

    const auto *out1 = static_cast<const uint32_t *>(ssbos[1].ptr);
    for (uint32_t i = 0; i < 16u; ++i) {
        CHECK(out1[i] == (100u + i * 7u) + 42u);
    }

    vk.destroy_bda_buf(fau);
    vk.destroy_bda_buf(bda_tbl);
    vk.destroy_bda_buf(fault_fb);
    for (auto &b : ssbos) vk.destroy_bda_buf(b);
    vk.destroy_bda_buf(wls);
    vk.destroy_bda_buf(tls);
    std::printf("[PASS] Workstream 4A: Reconciled Set 0-3 SRT fast path (0 BDA overhead, 16 lanes)\n");
}

void test_4a_wls_barrier_and_tls(LavapipeM4Runner &vk) {
    // 8-lane workgroup:
    // Each lane i stores (i + 10) into WLS[i], calls BARRIER, loads WLS[7 - i],
    // round-trips through TLS[0], calls FENCE, and stores result into Set 1 SSBO 0[i].
    // r60 = gid.x (0..7)
    // r2 = r60 << 2
    // r3 = r60 + 10
    // LEA_BUF_IMM r4:r5, [tbl=62 WLS] + r2; STORE.i32 [r4:r5], r3
    // BARRIER
    // r6 = 7 - r60 (ISUB.i32 r6, #7, r60 -> use XOR with 7 since 0..7!)
    // r7 = r6 << 2
    // LEA_BUF_IMM r8:r9, [tbl=62 WLS] + r7; LOAD.i32 r10, [r8:r9]
    // LEA_BUF_IMM r12:r13, [tbl=63 TLS] + #0; STORE.i32 [r12:r13], r10; LOAD.i32 r11, [r12:r13]
    // FENCE
    // LEA_BUF_IMM r14:r15, [tbl=0, idx=0] + r2; STORE.i32 [r14:r15], r11 (FLOW_END)
    std::vector<uint64_t> full_prog = {
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 2, 60, 60, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 2, 2, 2, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_IMM_i32, 3, 60, 0, 10u, 0),
        encode_lea_buf_imm(4, 2, 62u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_STORE_i32, 3, 4, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_BARRIER, 0, 0, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_IMM_i32, 5, 0xC0 | 0, 0, 7u, 0),
        encode_vh_op(nterp::NTERP_OP_XOR_i32, 6, 60, 0, 0, 0, 5ULL << 16),
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 7, 6, 6, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 7, 7, 7, 0, 0),
        encode_lea_buf_imm(8, 7, 62u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_LOAD_i32, 10, 8, 0, 0, 0),
        encode_lea_buf_imm(12, 0xC0 | 0, 63u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_STORE_i32, 10, 12, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_LOAD_i32, 11, 12, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_FENCE, 0, 0, 0, 0, 0),
        encode_lea_buf_imm(14, 2, 0u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_STORE_i32, 11, 14, 0, 0, 15),
    };

    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = 11u;
    opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts.workgroup_size[0] = 8u;
    opts.srt_ssbo_count = 1u;
    opts.wls_size_bytes = 256u;
    opts.tls_size_bytes = 64u;

    std::vector<uint32_t> spv;
    v2s::VhCfgTranslateStats stats{};
    CHECK(v2s::vh_translate_compute_cfg(full_prog.data(), full_prog.size(), opts, spv, &stats) ==
          v2s::VhCfgStatus::Ok);
    CHECK(stats.uses_wls);
    CHECK(!stats.uses_bda);
    validate_spv_or_die(spv, "4A_wls_barrier_tls");

    auto fau = vk.create_bda_buf(1024u);
    auto bda_tbl = vk.create_bda_buf(VULKEND_BDA_HASH_SLOTS * sizeof(vulkend_bda_hash_slot_t));
    auto fault_fb = vk.create_bda_buf(64u);
    LavapipeM4Runner::Buf ssbos[4] = {
        vk.create_bda_buf(256u), vk.create_bda_buf(64u),
        vk.create_bda_buf(64u), vk.create_bda_buf(64u),
    };
    auto wls = vk.create_bda_buf(256u);
    auto tls = vk.create_bda_buf(64u);

    vk.dispatch(spv, fau, bda_tbl, fault_fb, ssbos, wls, tls, 1u, 1u, 1u);

    const auto *out0 = static_cast<const uint32_t *>(ssbos[0].ptr);
    for (uint32_t i = 0; i < 8u; ++i) {
        if (out0[i] != (7u - i) + 10u) { std::fprintf(stderr, "out0[%u]=0x%08x expected=0x%08x\n", i, out0[i], (7u - i) + 10u); CHECK(false); }
    }

    vk.destroy_bda_buf(fau);
    vk.destroy_bda_buf(bda_tbl);
    vk.destroy_bda_buf(fault_fb);
    for (auto &b : ssbos) vk.destroy_bda_buf(b);
    vk.destroy_bda_buf(wls);
    vk.destroy_bda_buf(tls);
    std::printf("[PASS] Workstream 4A: WLS Workgroup + OpControlBarrier + TLS Private + OpMemoryBarrier\n");
}

void test_4b_sparse_48bit_bda_aliasing_lockstep(LavapipeM4Runner &vk) {
    // Two sparse 48-bit guest VAs with IDENTICAL low 32 bits (0x12340000) and distinct upper 16 bits!
    const uint64_t va_a = 0x0000A50012340000ULL;
    const uint64_t va_b = 0x00005A0012340000ULL;

    SparseGuestMem gmem;
    gmem.map(va_a, 4096u);
    gmem.map(va_b, 4096u);
    vulkend_mem_ops_t mops{};
    mops.lookup_page = SparseGuestMem::lookup_page;
    vulkend_mem *vmem = vulkend_mem_create(&mops, &gmem);
    CHECK(vmem != nullptr);

    auto fau = vk.create_bda_buf(1024u);
    auto bda_tbl = vk.create_bda_buf(VULKEND_BDA_HASH_SLOTS * sizeof(vulkend_bda_hash_slot_t));
    auto fault_fb = vk.create_bda_buf(64u);
    auto buf_a = vk.create_bda_buf(4096u);
    auto buf_b = vk.create_bda_buf(4096u);
    LavapipeM4Runner::Buf ssbos[4] = {
        vk.create_bda_buf(64u), vk.create_bda_buf(64u),
        vk.create_bda_buf(64u), vk.create_bda_buf(64u),
    };
    auto wls = vk.create_bda_buf(64u);
    auto tls = vk.create_bda_buf(64u);

    uint32_t init_a[16], init_b[16];
    for (uint32_t i = 0; i < 16u; ++i) {
        init_a[i] = 0x1000u + i * 13u;
        init_b[i] = 0x2000u + i * 29u;
    }
    std::memcpy(buf_a.ptr, init_a, sizeof(init_a));
    std::memcpy(buf_b.ptr, init_b, sizeof(init_b));
    CHECK(vulkend_mem_write(vmem, 0, va_a, init_a, sizeof(init_a)).ok);
    CHECK(vulkend_mem_write(vmem, 0, va_b, init_b, sizeof(init_b)).ok);

    CHECK(vulkend_mem_bda_register(vmem, 0, va_a, 4096u, buf_a.bda,
                                   VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
    CHECK(vulkend_mem_bda_register(vmem, 0, va_b, 4096u, buf_b.bda,
                                   VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
    const uint32_t filled = vulkend_mem_bda_fill_hash_table(
        vmem, 0, static_cast<vulkend_bda_hash_slot_t *>(bda_tbl.ptr), VULKEND_BDA_HASH_SLOTS);
    CHECK(filled == 2u);

    // FAU u0:u1 = va_a, u2:u3 = va_b
    uint32_t fau_words[64] = {};
    fau_words[0] = static_cast<uint32_t>(va_a & 0xFFFFFFFFULL);
    fau_words[1] = static_cast<uint32_t>(va_a >> 32);
    fau_words[2] = static_cast<uint32_t>(va_b & 0xFFFFFFFFULL);
    fau_words[3] = static_cast<uint32_t>(va_b >> 32);
    std::memcpy(fau.ptr, fau_words, sizeof(fau_words));

    // Shader:
    // r2 = r60 << 2
    // r4 = u0 + r2; r5 = u1
    // r6 = u2 + r2; r7 = u3
    // LOAD.i32 r10, [r4:r5]
    // LOAD.i32 r11, [r6:r7]
    // IADD.u32 r10, r10, r11
    // STORE.i32 [r4:r5], r10 (FLOW_END)
    uint64_t prog[10] = {
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 2, 60, 60, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 2, 2, 2, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 4, 0x80 | 0, 2, 0, 0),
        encode_vh_op(nterp::NTERP_OP_MOV_i32, 5, 0x80 | 1, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 6, 0x80 | 2, 2, 0, 0),
        encode_vh_op(nterp::NTERP_OP_MOV_i32, 7, 0x80 | 3, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_LOAD_i32, 10, 4, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_LOAD_i32, 11, 6, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 10, 10, 11, 0, 0),
        encode_vh_op(nterp::NTERP_OP_STORE_i32, 10, 4, 0, 0, 15),
    };

    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = 11u;
    opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts.workgroup_size[0] = 16u;
    opts.srt_ssbo_count = 0u;

    std::vector<uint32_t> spv;
    v2s::VhCfgTranslateStats stats{};
    CHECK(v2s::vh_translate_compute_cfg(prog, 10u, opts, spv, &stats) == v2s::VhCfgStatus::Ok);
    CHECK(stats.uses_bda);
    validate_spv_or_die(spv, "4B_sparse_48bit_bda_aliasing");

    // 1. Execute on live Lavapipe via %fn_bda_translate
    vk.dispatch(spv, fau, bda_tbl, fault_fb, ssbos, wls, tls, 1u, 1u, 1u);
    const auto *ff = static_cast<const uint32_t *>(fault_fb.ptr);
    CHECK(ff[0] == 0u);  // Zero faults

    // 2. Execute reference on src/nterp
    nterp::NterpVulkendAdapter adapter{};
    vulkend_dispatch_ctx_t dctx{};
    dctx.mem = vmem;
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.code = reinterpret_cast<const uint8_t *>(prog);
    dctx.code_bytes = sizeof(prog);
    dctx.wg_size[0] = 16u;
    dctx.wg_size[1] = 1u;
    dctx.wg_size[2] = 1u;
    dctx.wg_count[0] = 1u;
    dctx.wg_count[1] = 1u;
    dctx.wg_count[2] = 1u;
    dctx.fau_words = fau_words;
    dctx.fau_word_count = 64u;
    CHECK(adapter.execute_dispatch(&dctx) == 0);

    uint32_t nterp_a[16] = {};
    CHECK(vulkend_mem_read(vmem, 0, va_a, nterp_a, sizeof(nterp_a), VULKEND_ACCESS_READ).ok);
    const auto *gpu_a = static_cast<const uint32_t *>(buf_a.ptr);
    for (uint32_t i = 0; i < 16u; ++i) {
        CHECK(gpu_a[i] == init_a[i] + init_b[i]);
        CHECK(gpu_a[i] == nterp_a[i]);
    }

    vulkend_mem_destroy(vmem);
    vk.destroy_bda_buf(fau);
    vk.destroy_bda_buf(bda_tbl);
    vk.destroy_bda_buf(fault_fb);
    vk.destroy_bda_buf(buf_a);
    vk.destroy_bda_buf(buf_b);
    for (auto &b : ssbos) vk.destroy_bda_buf(b);
    vk.destroy_bda_buf(wls);
    vk.destroy_bda_buf(tls);
    std::printf("[PASS] Workstream 4B: Sparse 48-bit BDA aliasing (0xA500_12340000 vs 0x5A00_12340000, 0 diffs)\n");
}

void test_4b_unmapped_page_fault_parity(LavapipeM4Runner &vk) {
    const uint64_t bad_va = 0x0000DEADBEEF0040ULL;
    const uint64_t canary_va = 0x0000123456780000ULL;

    SparseGuestMem gmem;
    gmem.map(canary_va, 4096u);
    vulkend_mem_ops_t mops{};
    mops.lookup_page = SparseGuestMem::lookup_page;
    vulkend_mem *vmem = vulkend_mem_create(&mops, &gmem);
    CHECK(vmem != nullptr);

    auto fau = vk.create_bda_buf(1024u);
    auto bda_tbl = vk.create_bda_buf(VULKEND_BDA_HASH_SLOTS * sizeof(vulkend_bda_hash_slot_t));
    auto fault_fb = vk.create_bda_buf(64u);
    auto canary_buf = vk.create_bda_buf(4096u);
    LavapipeM4Runner::Buf ssbos[4] = {
        vk.create_bda_buf(64u), vk.create_bda_buf(64u),
        vk.create_bda_buf(64u), vk.create_bda_buf(64u),
    };
    auto wls = vk.create_bda_buf(64u);
    auto tls = vk.create_bda_buf(64u);

    const uint32_t kCanary = 0xCAFEBABEu;
    std::memcpy(canary_buf.ptr, &kCanary, 4u);
    CHECK(vulkend_mem_write(vmem, 0, canary_va, &kCanary, 4u).ok);
    CHECK(vulkend_mem_bda_register(vmem, 0, canary_va, 4096u, canary_buf.bda,
                                   VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
    vulkend_mem_bda_fill_hash_table(vmem, 0,
                                    static_cast<vulkend_bda_hash_slot_t *>(bda_tbl.ptr),
                                    VULKEND_BDA_HASH_SLOTS);

    uint32_t fau_words[64] = {};
    fau_words[0] = static_cast<uint32_t>(bad_va & 0xFFFFFFFFULL);
    fau_words[1] = static_cast<uint32_t>(bad_va >> 32);
    std::memcpy(fau.ptr, fau_words, sizeof(fau_words));

    // pc=0: MOV r4, u0; pc=1: MOV r5, u1; pc=2: STORE.i32 [r4:r5], r4 (unmapped! PC=0x10)
    uint64_t prog[3] = {
        encode_vh_op(nterp::NTERP_OP_MOV_i32, 4, 0x80 | 0, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_MOV_i32, 5, 0x80 | 1, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_STORE_i32, 4, 4, 0, 0, 15),
    };

    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = 11u;
    opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts.workgroup_size[0] = 1u;

    std::vector<uint32_t> spv;
    CHECK(v2s::vh_translate_compute_cfg(prog, 3u, opts, spv) == v2s::VhCfgStatus::Ok);
    validate_spv_or_die(spv, "4B_unmapped_fault_injection");

    // 1. Live Lavapipe fault injection
    vk.dispatch(spv, fau, bda_tbl, fault_fb, ssbos, wls, tls, 1u, 1u, 1u);
    const auto *ff = static_cast<const uint32_t *>(fault_fb.ptr);
    const uint64_t gpu_fault_va = static_cast<uint64_t>(ff[2]) |
                                  (static_cast<uint64_t>(ff[3]) << 32);
    CHECK(ff[0] == 1u);
    CHECK(ff[1] == VULKEND_FAULT_MMU_TRANSLATION);
    CHECK(gpu_fault_va == bad_va);
    CHECK(ff[4] == 16u);  // pc=2 * 8 = 16
    CHECK(*static_cast<const uint32_t *>(canary_buf.ptr) == kCanary);

    // 2. Reference src/nterp fault injection — verify identical fault type, VA, and PC
    nterp::NterpVulkendAdapter adapter{};
    vulkend_dispatch_ctx_t dctx{};
    dctx.mem = vmem;
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.code = reinterpret_cast<const uint8_t *>(prog);
    dctx.code_bytes = sizeof(prog);
    dctx.wg_size[0] = 1u;
    dctx.wg_size[1] = 1u;
    dctx.wg_size[2] = 1u;
    dctx.wg_count[0] = 1u;
    dctx.wg_count[1] = 1u;
    dctx.wg_count[2] = 1u;
    dctx.fau_words = fau_words;
    dctx.fau_word_count = 64u;
    CHECK(adapter.execute_dispatch(&dctx) != 0);
    CHECK(adapter.last_fault == nterp::NTERP_FAULT_MMU_TRANSLATION);
    CHECK(adapter.last_fault_va == gpu_fault_va);
    CHECK(adapter.last_fault_pc == ff[4]);

    vulkend_mem_destroy(vmem);
    vk.destroy_bda_buf(fau);
    vk.destroy_bda_buf(bda_tbl);
    vk.destroy_bda_buf(fault_fb);
    vk.destroy_bda_buf(canary_buf);
    for (auto &b : ssbos) vk.destroy_bda_buf(b);
    vk.destroy_bda_buf(wls);
    vk.destroy_bda_buf(tls);
    std::printf("[PASS] Workstream 4B: Unmapped-page fault injection matches src/nterp identically (VA=0x%llx PC=0x%x)\n",
                (unsigned long long)bad_va, 16u);
}

void test_4b_all_12_atomics_lockstep(LavapipeM4Runner &vk) {
    struct AtomicCase {
        const char *name;
        uint16_t op_id;
        bool is_i64;
        bool returns_old;
        bool is_atom1;
        bool is_cmpxchg;
        uint32_t sub_opc;
        uint64_t init_mem;
        uint64_t arg_val;
        uint64_t cmp_val;
    };

    const AtomicCase cases[] = {
        {"ATOM.i32 (add)",          nterp::NTERP_OP_ATOM_i32,          false, false, false, false, 0u,  100ULL, 23ULL, 0ULL},
        {"ATOM.i64 (add)",          nterp::NTERP_OP_ATOM_i64,          true,  false, false, false, 0u,  0x100000000ULL, 0x200000005ULL, 0ULL},
        {"ATOM1.i32 (inc)",         nterp::NTERP_OP_ATOM1_i32,         false, false, true,  false, 0u,  41ULL,  0ULL, 0ULL},
        {"ATOM1.i64 (inc)",         nterp::NTERP_OP_ATOM1_i64,         true,  false, true,  false, 0u,  0x00000001FFFFFFFFULL, 0ULL, 0ULL},
        {"ATOM_RETURN.i32 (xor)",   nterp::NTERP_OP_ATOM_RETURN_i32,   false, true,  false, false, 14u, 0xAA55u, 0x0FF0u, 0ULL},
        {"ATOM_RETURN.i64 (or)",    nterp::NTERP_OP_ATOM_RETURN_i64,   true,  true,  false, false, 13u, 0x0102030400000001ULL, 0x00000000F0F0F0F0ULL, 0ULL},
        {"ATOM1_RETURN.i32 (dec)",  nterp::NTERP_OP_ATOM1_RETURN_i32,  false, true,  true,  false, 1u,  99ULL,  0ULL, 0ULL},
        {"ATOM1_RETURN.i64 (dec)",  nterp::NTERP_OP_ATOM1_RETURN_i64,  true,  true,  true,  false, 1u,  0x0000000200000000ULL, 0ULL, 0ULL},
        {"AXCHG.i32",               nterp::NTERP_OP_AXCHG_i32,         false, true,  false, false, 0u,  0x12345678u, 0x87654321u, 0ULL},
        {"AXCHG.i64",               nterp::NTERP_OP_AXCHG_i64,         true,  true,  false, false, 0u,  0x1122334455667788ULL, 0xAABBCCDDEEFF0011ULL, 0ULL},
        {"ACMPXCHG.i32 (hit)",      nterp::NTERP_OP_ACMPXCHG_i32,      false, true,  false, true,  0u,  0x5555u, 0x9999u, 0x5555u},
        {"ACMPXCHG.i32 (miss)",     nterp::NTERP_OP_ACMPXCHG_i32,      false, true,  false, true,  0u,  0x5555u, 0x9999u, 0x4444u},
        {"ACMPXCHG.i64 (hit)",      nterp::NTERP_OP_ACMPXCHG_i64,      true,  true,  false, true,  0u,  0x0000000100000002ULL, 0x0000000900000008ULL, 0x0000000100000002ULL},
        {"ACMPXCHG.i64 (miss)",     nterp::NTERP_OP_ACMPXCHG_i64,      true,  true,  false, true,  0u,  0x0000000100000002ULL, 0x0000000900000008ULL, 0x0000000100000003ULL},
    };

    const uint64_t target_va = 0x0000770010000000ULL;
    const uint64_t ret_va    = 0x0000770010000010ULL;

    auto fau = vk.create_bda_buf(1024u);
    auto bda_tbl = vk.create_bda_buf(VULKEND_BDA_HASH_SLOTS * sizeof(vulkend_bda_hash_slot_t));
    auto fault_fb = vk.create_bda_buf(64u);
    auto data_buf = vk.create_bda_buf(4096u);
    LavapipeM4Runner::Buf ssbos[4] = {
        vk.create_bda_buf(64u), vk.create_bda_buf(64u),
        vk.create_bda_buf(64u), vk.create_bda_buf(64u),
    };
    auto wls = vk.create_bda_buf(64u);
    auto tls = vk.create_bda_buf(64u);

    for (const auto &tc : cases) {
        SparseGuestMem gmem;
        gmem.map(target_va, 4096u);
        vulkend_mem_ops_t mops{};
        mops.lookup_page = SparseGuestMem::lookup_page;
        vulkend_mem *vmem = vulkend_mem_create(&mops, &gmem);
        CHECK(vmem != nullptr);

        std::memset(data_buf.ptr, 0, 64u);
        std::memset(fault_fb.ptr, 0, 64u);
        std::memcpy(data_buf.ptr, &tc.init_mem, sizeof(uint64_t));
        CHECK(vulkend_mem_write(vmem, 0, target_va, &tc.init_mem, sizeof(uint64_t)).ok);
        uint64_t zero64 = 0ULL;
        CHECK(vulkend_mem_write(vmem, 0, ret_va, &zero64, sizeof(uint64_t)).ok);

        CHECK(vulkend_mem_bda_register(vmem, 0, target_va, 4096u, data_buf.bda,
                                       VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
        vulkend_mem_bda_fill_hash_table(vmem, 0,
                                        static_cast<vulkend_bda_hash_slot_t *>(bda_tbl.ptr),
                                        VULKEND_BDA_HASH_SLOTS);

        uint32_t fau_words[64] = {};
        fau_words[0] = static_cast<uint32_t>(target_va & 0xFFFFFFFFULL);
        fau_words[1] = static_cast<uint32_t>(target_va >> 32);
        fau_words[2] = static_cast<uint32_t>(tc.arg_val & 0xFFFFFFFFULL);
        fau_words[3] = static_cast<uint32_t>(tc.arg_val >> 32);
        fau_words[4] = static_cast<uint32_t>(tc.cmp_val & 0xFFFFFFFFULL);
        fau_words[5] = static_cast<uint32_t>(tc.cmp_val >> 32);
        fau_words[6] = static_cast<uint32_t>(ret_va & 0xFFFFFFFFULL);
        fau_words[7] = static_cast<uint32_t>(ret_va >> 32);
        std::memcpy(fau.ptr, fau_words, sizeof(fau_words));

        // r4:r5 = target_va, r6:r7 = ret_va
        // r8:r9 = arg_val (sr_in=8); for ACMPXCHG i32: r9 = cmp_val; for ACMPXCHG i64: r10:r11 = cmp_val
        // sr_out = 12 (or sr_in = 8 for ATOM1_RETURN)
        std::vector<uint64_t> prog;
        prog.push_back(encode_vh_op(nterp::NTERP_OP_MOV_i32, 4, 0x80 | 0, 0, 0, 0));
        prog.push_back(encode_vh_op(nterp::NTERP_OP_MOV_i32, 5, 0x80 | 1, 0, 0, 0));
        prog.push_back(encode_vh_op(nterp::NTERP_OP_MOV_i32, 6, 0x80 | 6, 0, 0, 0));
        prog.push_back(encode_vh_op(nterp::NTERP_OP_MOV_i32, 7, 0x80 | 7, 0, 0, 0));
        prog.push_back(encode_vh_op(nterp::NTERP_OP_MOV_i32, 8, 0x80 | 2, 0, 0, 0));
        if (tc.is_i64) {
            prog.push_back(encode_vh_op(nterp::NTERP_OP_MOV_i32, 9, 0x80 | 3, 0, 0, 0));
            if (tc.is_cmpxchg) {
                prog.push_back(encode_vh_op(nterp::NTERP_OP_MOV_i32, 10, 0x80 | 4, 0, 0, 0));
                prog.push_back(encode_vh_op(nterp::NTERP_OP_MOV_i32, 11, 0x80 | 5, 0, 0, 0));
            }
        } else if (tc.is_cmpxchg) {
            prog.push_back(encode_vh_op(nterp::NTERP_OP_MOV_i32, 9, 0x80 | 4, 0, 0, 0));
        }

        const uint8_t ret_r = tc.is_atom1 ? 8u : 12u;
        prog.push_back(encode_atom(tc.op_id, 8u, 12u, 4u, 0u, tc.sub_opc,
                                   tc.returns_old ? 0u : 15u));
        if (tc.returns_old) {
            prog.push_back(encode_vh_op(tc.is_i64 ? nterp::NTERP_OP_STORE_i64 : nterp::NTERP_OP_STORE_i32,
                                        ret_r, 6u, 0u, 0u, 15u));
        }

        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.workgroup_size[0] = 1u;
        std::vector<uint32_t> spv;
        CHECK(v2s::vh_translate_compute_cfg(prog.data(), prog.size(), opts, spv) ==
              v2s::VhCfgStatus::Ok);
        validate_spv_or_die(spv, tc.name);

        vk.dispatch(spv, fau, bda_tbl, fault_fb, ssbos, wls, tls, 1u, 1u, 1u);
        CHECK(static_cast<const uint32_t *>(fault_fb.ptr)[0] == 0u);

        nterp::NterpVulkendAdapter adapter{};
        vulkend_dispatch_ctx_t dctx{};
        dctx.mem = vmem;
        dctx.as_nr = 0u;
        dctx.gpu_arch = 11u;
        dctx.code = reinterpret_cast<const uint8_t *>(prog.data());
        dctx.code_bytes = prog.size() * sizeof(uint64_t);
        dctx.wg_size[0] = 1u;
        dctx.wg_size[1] = 1u;
        dctx.wg_size[2] = 1u;
        dctx.wg_count[0] = 1u;
        dctx.wg_count[1] = 1u;
        dctx.wg_count[2] = 1u;
        dctx.fau_words = fau_words;
        dctx.fau_word_count = 64u;
        CHECK(adapter.execute_dispatch(&dctx) == 0);

        uint64_t nterp_mem = 0ULL, nterp_ret = 0ULL;
        CHECK(vulkend_mem_read(vmem, 0, target_va, &nterp_mem, 8u, VULKEND_ACCESS_READ).ok);
        CHECK(vulkend_mem_read(vmem, 0, ret_va, &nterp_ret, 8u, VULKEND_ACCESS_READ).ok);

        uint64_t gpu_mem = 0ULL, gpu_ret = 0ULL;
        std::memcpy(&gpu_mem, data_buf.ptr, 8u);
        std::memcpy(&gpu_ret, static_cast<const uint8_t *>(data_buf.ptr) + 16u, 8u);

        if (tc.is_i64) {
            CHECK(gpu_mem == nterp_mem);
            if (tc.returns_old) CHECK(gpu_ret == nterp_ret);
        } else {
            CHECK(static_cast<uint32_t>(gpu_mem) == static_cast<uint32_t>(nterp_mem));
            if (tc.returns_old) {
                CHECK(static_cast<uint32_t>(gpu_ret) == static_cast<uint32_t>(nterp_ret));
            }
        }
        vulkend_mem_destroy(vmem);
    }

    vk.destroy_bda_buf(fau);
    vk.destroy_bda_buf(bda_tbl);
    vk.destroy_bda_buf(fault_fb);
    vk.destroy_bda_buf(data_buf);
    for (auto &b : ssbos) vk.destroy_bda_buf(b);
    vk.destroy_bda_buf(wls);
    vk.destroy_bda_buf(tls);
    std::printf("[PASS] Workstream 4B: All 12 Valhall atomic specs (14 cases, i32+i64, Scope::Device+AcqRel, 0 diffs)\n");
}


void test_2a_radix_3hop_linked_list(LavapipeM4Runner &vk) {
    /* Live GPU 2-level radix (fault_fb[6] = 1) 3-level linked-list pointer chasing across
     * 4 scattered 4 MiB L2 chunks separated by >48 MiB each (>144 MiB guest VA span).
     * Node layout (16 bytes): { uint64_t next_va; uint32_t payload; uint32_t pad; }
     * FAU[0..1] = head_va (node0), FAU[2..3] = out_va. */
    std::vector<uint64_t> prog = {
        /* r2:r3 = head_va from FAU[0..1], r4:r5 = out_va from FAU[2..3] */
        encode_vh_op(nterp::NTERP_OP_MOV_i32, 2u, 0x80u | 0u, 0u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_MOV_i32, 3u, 0x80u | 1u, 0u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_MOV_i32, 4u, 0x80u | 2u, 0u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_MOV_i32, 5u, 0x80u | 3u, 0u, 0u, 0u),
        /* Hop 0: load node0.payload (+8) -> r10, node0.next_va (+0) -> r6:r7 */
        encode_vh_op(nterp::NTERP_OP_LOAD_i32, 10u, 2u, 0u, 8u, 0u),
        encode_vh_op(nterp::NTERP_OP_LOAD_i64, 6u, 2u, 0u, 0u, 0u),
        /* Hop 1: load node1.payload (+8) -> r11, sum -> r10, node1.next_va -> r6:r7 */
        encode_vh_op(nterp::NTERP_OP_LOAD_i32, 11u, 6u, 0u, 8u, 0u),
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 10u, 10u, 11u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_LOAD_i64, 6u, 6u, 0u, 0u, 0u),
        /* Hop 2: load node2.payload (+8) -> r11, sum -> r10, node2.next_va -> r6:r7 */
        encode_vh_op(nterp::NTERP_OP_LOAD_i32, 11u, 6u, 0u, 8u, 0u),
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 10u, 10u, 11u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_LOAD_i64, 6u, 6u, 0u, 0u, 0u),
        /* Hop 3: load node3.payload (+8) -> r11, sum -> r10 */
        encode_vh_op(nterp::NTERP_OP_LOAD_i32, 11u, 6u, 0u, 8u, 0u),
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 10u, 10u, 11u, 0u, 0u),
        /* Store total sum to out_va */
        encode_vh_op(nterp::NTERP_OP_STORE_i32, 10u, 4u, 0u, 0u, 15u),
    };

    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = 11u;
    opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts.workgroup_size[0] = 1u;
    std::vector<uint32_t> spv;
    v2s::VhCfgTranslateStats stats{};
    CHECK(v2s::vh_translate_compute_cfg(prog.data(), prog.size(), opts, spv, &stats) ==
          v2s::VhCfgStatus::Ok);
    CHECK(stats.uses_bda);
    validate_spv_or_die(spv, "2A_radix_3hop_linked_list");

    auto fau = vk.create_bda_buf(256u);
    auto bda_tbl = vk.create_bda_buf(VULKEND_BDA_HASH_SLOTS * sizeof(vulkend_bda_hash_slot_t));
    auto fault_fb = vk.create_bda_buf(64u);
    LavapipeM4Runner::Buf ssbos[4] = {
        vk.create_bda_buf(64u), vk.create_bda_buf(64u),
        vk.create_bda_buf(64u), vk.create_bda_buf(64u),
    };
    auto wls = vk.create_bda_buf(64u);
    auto tls = vk.create_bda_buf(64u);

    /* Allocate 4 scattered node buffers + 1 output buffer, each on its own 4 MiB L2 chunk. */
    const uint64_t node_vas[4] = {
        0x0000510000000000ULL,
        0x0000510030000000ULL,
        0x0000510070000000ULL,
        0x00005100B0000000ULL,
    };
    const uint64_t out_va = 0x00005100F0000000ULL;
    LavapipeM4Runner::Buf node_bufs[4] = {
        vk.create_bda_buf(4096u), vk.create_bda_buf(4096u),
        vk.create_bda_buf(4096u), vk.create_bda_buf(4096u),
    };
    auto out_buf = vk.create_bda_buf(4096u);

    struct Node { uint64_t next; uint32_t val; uint32_t pad; };
    const Node init_nodes[4] = {
        {node_vas[1], 11u, 0u},
        {node_vas[2], 22u, 0u},
        {node_vas[3], 33u, 0u},
        {0ULL, 44u, 0u},
    };
    vulkend_mem_ops_t dummy_ops{};
    struct vulkend_mem *vmem = vulkend_mem_create(&dummy_ops, nullptr);
    CHECK(vmem != nullptr);
    for (int i = 0; i < 4; ++i) {
        std::memcpy(node_bufs[i].ptr, &init_nodes[i], sizeof(Node));
        CHECK(vulkend_mem_bda_register(vmem, 0u, node_vas[i], 4096u, node_bufs[i].bda,
                                       VULKEND_ACCESS_READ));
    }
    CHECK(vulkend_mem_bda_register(vmem, 0u, out_va, 4096u, out_buf.bda,
                                   VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));

    struct VkL2Pool {
        LavapipeM4Runner *vk;
        std::vector<LavapipeM4Runner::Buf> leaves;
    } pool{&vk, {}};
    auto alloc_vk_l2 = [](void *ctx, size_t bytes, void **out_cpu_ptr, uint64_t *out_host_bda) -> bool {
        auto *p = static_cast<VkL2Pool *>(ctx);
        auto b = p->vk->create_bda_buf(bytes);
        std::memset(b.ptr, 0, bytes);
        *out_cpu_ptr = b.ptr;
        *out_host_bda = b.bda;
        p->leaves.push_back(b);
        return true;
    };
    /* Register an additional 32,768 pages (128 MiB) spanning 32 L2 tables (4 MiB each) to verify the
     * Phase 2 Exit Gate: 128 MiB+ working set with 0 overflow and live 3-hop pointer chasing. */
    const uint64_t bulk_base_va = 0x200000000ULL; /* 8 GiB */
    const size_t kBulkBytes = 128ULL * 1024ULL * 1024ULL; /* 128 MiB = 32,768 pages */
    vulkend_mem_bda_register(vmem, 0u, bulk_base_va, kBulkBytes, node_bufs[0].bda,
                             VULKEND_ACCESS_READ);

    uint32_t l2_tables = 0u;
    uint32_t overflow = 0u;
    const uint32_t pages = vulkend_mem_bda_fill_radix_l1(
        vmem, 0u, static_cast<vulkend_bda_hash_slot_t *>(bda_tbl.ptr),
        VULKEND_BDA_HASH_SLOTS, alloc_vk_l2, &pool, &l2_tables, &overflow);
    CHECK(overflow == 0u && pages == 32773u && l2_tables == 37u && pool.leaves.size() == 37u);

    auto *fau_w = static_cast<uint32_t *>(fau.ptr);
    fau_w[0] = static_cast<uint32_t>(node_vas[0]);
    fau_w[1] = static_cast<uint32_t>(node_vas[0] >> 32);
    fau_w[2] = static_cast<uint32_t>(out_va);
    fau_w[3] = static_cast<uint32_t>(out_va >> 32);
    /* Enable 2-level GPU radix mode via fault_fb[6] = 1. */
    static_cast<uint32_t *>(fault_fb.ptr)[6] = 1u;

    vk.dispatch(spv, fau, bda_tbl, fault_fb, ssbos, wls, tls, 1u, 1u, 1u);
    CHECK(static_cast<const uint32_t *>(fault_fb.ptr)[0] == 0u);
    CHECK(static_cast<const uint32_t *>(out_buf.ptr)[0] == 110u);

    vulkend_mem_destroy(vmem);
    for (auto &lb : pool.leaves) vk.destroy_bda_buf(lb);
    for (auto &nb : node_bufs) vk.destroy_bda_buf(nb);
    vk.destroy_bda_buf(out_buf);
    vk.destroy_bda_buf(fau);
    vk.destroy_bda_buf(bda_tbl);
    vk.destroy_bda_buf(fault_fb);
    for (auto &b : ssbos) vk.destroy_bda_buf(b);
    vk.destroy_bda_buf(wls);
    vk.destroy_bda_buf(tls);
    std::printf("[PASS] Phase 2A.2: Live GPU 2-level radix 128 MiB+ (32,773 pages, 37 L2 tables) 3-hop linked-list BDA pointer chasing (sum=110, 0 faults)\n");
}


void test_v205_direct_desc_review_fixes(LavapipeM4Runner &vk) {
    auto encode_ld_pka_i32 = [](uint8_t dst, uint8_t off_src, uint8_t pkt_src, uint8_t flow = 0u) -> uint64_t {
        return 0x006a800018000000ULL |
               (static_cast<uint64_t>(flow & 0xFu) << 59) |
               (static_cast<uint64_t>(dst & 0x3Fu) << 40) |
               (1ULL << 33) |
               (static_cast<uint64_t>(pkt_src) << 8) |
               static_cast<uint64_t>(off_src);
    };

    // Review Fix #1: VS with LEA_BUF table=61 (IDVS) into r0 plus a non-IDVS STORE to r2
    // must classify the STORE as raw_store_ops=1 and keep needs_bda=true (never ZeroBdaDirect).
    {
        std::vector<uint64_t> vs_prog = {
            encode_lea_buf_imm(0u, 0xC0u, 61u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 2u, 0x80u | 0u, 0u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 3u, 0x80u | 1u, 0u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_STORE_i32, 4u, 2u, 0u, 0u, 15u),
        };
        v2s::VhCfg cfg{};
        CHECK(v2s::vh_build_cfg(vs_prog.data(), vs_prog.size(), 11u, cfg) == v2s::VhCfgStatus::Ok);
        const v2s::VhDirectDescPlan plan =
            v2s::vh_run_direct_desc_precheck(cfg, nullptr, v2s::VhShaderStage::Vertex, 16u);
        CHECK(plan.idvs_buf_ops == 1u);
        CHECK(plan.raw_store_ops == 1u);
        CHECK(plan.needs_bda);
        CHECK(plan.tier != v2s::VhDirectDescTier::ZeroBdaDirect);
    }

    // Review Fix #4: Mixed static FAU LD_PKA + dynamic GPR LD_PKA must set eligible_direct_pka=false
    // and export direct_pka_slot_count == 0.
    {
        std::vector<uint64_t> dyn_prog = {
            encode_ld_pka_i32(4u, 0xC0u, 0x82u, 0u),
            encode_ld_pka_i32(5u, 0xC0u, 6u, 15u),
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.workgroup_size[0] = 1u;
        opts.enable_direct_desc_fastpath = true;
        std::vector<uint32_t> spv;
        v2s::VhCfgTranslateStats stats{};
        CHECK(v2s::vh_translate_compute_cfg(dyn_prog.data(), dyn_prog.size(), opts, spv, &stats, nullptr) ==
              v2s::VhCfgStatus::Ok);
        CHECK(stats.direct_pka_slot_count == 0u);
    }

    // v205 IDVS secondary FAU separation: identical u4 in primary and secondary CFGs with
    // secondary_fau_offset=256 must produce 2 distinct slots (word 4 and word 260).
    {
        std::vector<uint64_t> pos_prog = { encode_ld_pka_i32(4u, 0xC0u, 0x84u, 15u) };
        std::vector<uint64_t> vary_prog = { encode_ld_pka_i32(5u, 0xC0u, 0x84u, 15u) };
        v2s::VhCfg pos_cfg{}, vary_cfg{};
        CHECK(v2s::vh_build_cfg(pos_prog.data(), pos_prog.size(), 11u, pos_cfg) == v2s::VhCfgStatus::Ok);
        CHECK(v2s::vh_build_cfg(vary_prog.data(), vary_prog.size(), 11u, vary_cfg) == v2s::VhCfgStatus::Ok);
        const v2s::VhDirectDescPlan plan =
            v2s::vh_run_direct_desc_precheck(pos_cfg, &vary_cfg, v2s::VhShaderStage::Vertex, 16u, 256u);
        CHECK(plan.eligible_direct_pka);
        CHECK(plan.pka_slots.size() == 2u);
        CHECK(plan.pka_slots[0].fau_word_idx == 4u);
        CHECK(plan.pka_slots[1].fau_word_idx == 260u);
        CHECK(plan.find_pka_binding(0u, 0x84u, 0u) == 0);
        CHECK(plan.find_pka_binding(0u, 0x84u, 256u) == 1);
    }

    // Review Fix #3: Live Lavapipe unaligned LD_PKA.i32 across byte offsets 0, 1, 2, 3
    // via direct Set 1 StorageBuffer lowering (branchless cross-word extraction).
    {
        std::vector<uint64_t> prog = {
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 2u, 0x80u | 0u, 0u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 3u, 0x80u | 1u, 0u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 10u, 0x80u | 3u, 0u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 11u, 0x80u | 4u, 0u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 12u, 0x80u | 5u, 0u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 13u, 0x80u | 6u, 0u, 0u, 0u),
            encode_ld_pka_i32(20u, 10u, 0x82u, 0u),
            encode_ld_pka_i32(21u, 11u, 0x82u, 0u),
            encode_ld_pka_i32(22u, 12u, 0x82u, 0u),
            encode_ld_pka_i32(23u, 13u, 0x82u, 0u),
            encode_vh_op(nterp::NTERP_OP_STORE_i32, 20u, 2u, 0u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_STORE_i32, 21u, 2u, 0u, 4u, 0u),
            encode_vh_op(nterp::NTERP_OP_STORE_i32, 22u, 2u, 0u, 8u, 0u),
            encode_vh_op(nterp::NTERP_OP_STORE_i32, 23u, 2u, 0u, 12u, 15u),
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.workgroup_size[0] = 1u;
        opts.enable_direct_desc_fastpath = true;
        std::vector<uint32_t> spv;
        v2s::VhCfgTranslateStats stats{};
        CHECK(v2s::vh_translate_compute_cfg(prog.data(), prog.size(), opts, spv, &stats, nullptr) ==
              v2s::VhCfgStatus::Ok);
        CHECK(stats.direct_pka_slot_count == 1u);
        CHECK(stats.direct_pka_fau_words[0] == 2u);
        validate_spv_or_die(spv, "v205_unaligned_direct_pka");

        auto fau = vk.create_bda_buf(256u);
        auto bda_tbl = vk.create_bda_buf(VULKEND_BDA_TOTAL_SLOTS * sizeof(vulkend_bda_hash_slot_t));
        auto fault_fb = vk.create_bda_buf(256u);
        auto out_buf = vk.create_bda_buf(4096u);
        auto wls = vk.create_bda_buf(256u);
        auto tls = vk.create_bda_buf(256u);
        LavapipeM4Runner::Buf ssbos[4];
        for (uint32_t i = 0; i < 4u; ++i) ssbos[i] = vk.create_bda_buf(256u);

        auto *ssbo0 = static_cast<uint32_t *>(ssbos[0].ptr);
        ssbo0[0] = 0x04030201u;
        ssbo0[1] = 0x08070605u;
        std::memset(out_buf.ptr, 0, 64u);
        std::memset(fault_fb.ptr, 0, 64u);

        const uint64_t out_va = 0x000010000000ULL;
        SparseGuestMem gmem{};
        gmem.map(out_va, 4096u);
        vulkend_mem_ops_t mops{};
        mops.lookup_page = SparseGuestMem::lookup_page;
        vulkend_mem *vmem = vulkend_mem_create(&mops, &gmem);
        CHECK(vmem != nullptr);
        CHECK(vulkend_mem_bda_register(vmem, 0, out_va, 4096u, out_buf.bda,
                                       VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
        vulkend_mem_bda_fill_hash_table(vmem, 0,
                                        static_cast<vulkend_bda_hash_slot_t *>(bda_tbl.ptr),
                                        VULKEND_BDA_HASH_SLOTS);

        auto *fw = static_cast<uint32_t *>(fau.ptr);
        fw[0] = static_cast<uint32_t>(out_va & 0xFFFFFFFFULL);
        fw[1] = static_cast<uint32_t>(out_va >> 32);
        fw[2] = 0x01000000u;
        fw[3] = 0u;
        fw[4] = 1u;
        fw[5] = 2u;
        fw[6] = 3u;

        vk.dispatch(spv, fau, bda_tbl, fault_fb, ssbos, wls, tls, 1u, 1u, 1u);
        CHECK(static_cast<const uint32_t *>(fault_fb.ptr)[0] == 0u);
        const auto *out_w = static_cast<const uint32_t *>(out_buf.ptr);
        CHECK(out_w[0] == 0x04030201u);
        CHECK(out_w[1] == 0x05040302u);
        CHECK(out_w[2] == 0x06050403u);
        CHECK(out_w[3] == 0x07060504u);

        vulkend_mem_destroy(vmem);
        vk.destroy_bda_buf(out_buf);
        vk.destroy_bda_buf(fau);
        vk.destroy_bda_buf(bda_tbl);
        vk.destroy_bda_buf(fault_fb);
        for (auto &b : ssbos) vk.destroy_bda_buf(b);
        vk.destroy_bda_buf(wls);
        vk.destroy_bda_buf(tls);
    }

    std::printf("[PASS] v205 Direct-Descriptor Review Fixes (#1 IDVS dataflow, #3 unaligned LD_PKA live, #4 slot-count guard, IDVS secondary FAU offset)\n");
}

void test_v206_emit_ssbo_load_vec(LavapipeM4Runner &vk) {
    auto encode_ld_pka_i128 = [](uint8_t dst, uint8_t off_src, uint8_t pkt_src, uint8_t flow = 0u) -> uint64_t {
        return 0x006a80f838000000ULL |
               (static_cast<uint64_t>(flow & 0xFu) << 59) |
               (static_cast<uint64_t>(dst & 0x3Fu) << 40) |
               (4ULL << 33) |
               (static_cast<uint64_t>(pkt_src) << 8) |
               static_cast<uint64_t>(off_src);
    };

    /* 1. Compile-time constant aligned LD_PKA.i128 (off_src = 0xC0 = 0):
     *    must emit 0 OpSelect in main() and load 4 words bit-exactly on Lavapipe. */
    {
        std::vector<uint64_t> prog = {
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 0u, 0x80u | 0u, 0u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 1u, 0x80u | 1u, 0u, 0u, 0u),
            encode_ld_pka_i128(4u, 0xC0u, 0x82u, 0u),
            encode_vh_op(nterp::NTERP_OP_STORE_i128, 4u, 0u, 0u, 0u, 15u),
        };

        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.enable_direct_desc_fastpath = true;
        opts.workgroup_size[0] = 1u;
        v2s::VhCfgTranslateStats stats{};
        std::vector<uint32_t> spv;
        CHECK(v2s::vh_translate_compute_cfg(prog.data(), prog.size(), opts, spv, &stats, nullptr) ==
              v2s::VhCfgStatus::Ok);
        validate_spv_or_die(spv, "v206_const_aligned_ld_pka_i128");
        CHECK(stats.direct_pka_slot_count == 1u);
        CHECK(stats.direct_pka_fau_words[0] == 2u);

        uint32_t fn_count = 0u;
        for (size_t wi = 5u; wi < spv.size(); ) {
            const uint32_t wc = spv[wi] >> 16;
            const uint32_t op = spv[wi] & 0xFFFFu;
            CHECK(wc >= 1u);
            if (op == 54u /* OpFunction */) fn_count++;
            wi += wc;
        }
        uint32_t last_fn_selects = 0u;
        uint32_t cur_fn = 0u;
        bool in_fn = false;
        for (size_t wi = 5u; wi < spv.size(); ) {
            const uint32_t wc = spv[wi] >> 16;
            const uint32_t op = spv[wi] & 0xFFFFu;
            if (op == 54u) { cur_fn++; in_fn = true; }
            else if (op == 56u) { in_fn = false; }
            else if (in_fn && cur_fn == fn_count && op == 169u /* OpSelect */) { last_fn_selects++; }
            wi += wc;
        }
        CHECK(last_fn_selects == 0u);

        auto fau = vk.create_bda_buf(256u);
        auto bda_tbl = vk.create_bda_buf(VULKEND_BDA_TOTAL_SLOTS * sizeof(vulkend_bda_hash_slot_t));
        auto fault_fb = vk.create_bda_buf(256u);
        auto out_buf = vk.create_bda_buf(4096u);
        auto wls = vk.create_bda_buf(256u);
        auto tls = vk.create_bda_buf(256u);
        LavapipeM4Runner::Buf ssbos[4];
        for (uint32_t i = 0; i < 4u; ++i) ssbos[i] = vk.create_bda_buf(256u);

        auto *src_w = static_cast<uint32_t *>(ssbos[0].ptr);
        for (uint32_t i = 0; i < 8u; ++i) src_w[i] = 0xA0B0C000u + i;
        std::memset(out_buf.ptr, 0, 64u);
        std::memset(fault_fb.ptr, 0, 64u);

        const uint64_t out_va = 0x0000100080000000ULL;
        SparseGuestMem gmem{};
        gmem.map(out_va, 4096u);
        vulkend_mem_ops_t mops{};
        mops.lookup_page = SparseGuestMem::lookup_page;
        vulkend_mem *vmem = vulkend_mem_create(&mops, &gmem);
        CHECK(vmem != nullptr);
        CHECK(vulkend_mem_bda_register(vmem, 0, out_va, 4096u, out_buf.bda,
                                       VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
        vulkend_mem_bda_fill_hash_table(vmem, 0,
                                        static_cast<vulkend_bda_hash_slot_t *>(bda_tbl.ptr),
                                        VULKEND_BDA_HASH_SLOTS);

        auto *fw = static_cast<uint32_t *>(fau.ptr);
        fw[0] = static_cast<uint32_t>(out_va & 0xFFFFFFFFULL);
        fw[1] = static_cast<uint32_t>(out_va >> 32);
        fw[2] = 0x01000000u;

        vk.dispatch(spv, fau, bda_tbl, fault_fb, ssbos, wls, tls, 1u, 1u, 1u);
        CHECK(static_cast<const uint32_t *>(fault_fb.ptr)[0] == 0u);
        const auto *out_w = static_cast<const uint32_t *>(out_buf.ptr);
        CHECK(out_w[0] == 0xA0B0C000u);
        CHECK(out_w[1] == 0xA0B0C001u);
        CHECK(out_w[2] == 0xA0B0C002u);
        CHECK(out_w[3] == 0xA0B0C003u);

        vulkend_mem_destroy(vmem);
        vk.destroy_bda_buf(out_buf);
        vk.destroy_bda_buf(fau);
        vk.destroy_bda_buf(bda_tbl);
        vk.destroy_bda_buf(fault_fb);
        for (auto &b : ssbos) vk.destroy_bda_buf(b);
        vk.destroy_bda_buf(wls);
        vk.destroy_bda_buf(tls);
    }

    /* 2. Dynamic unaligned LD_PKA.i128 live Lavapipe parity across byte offsets 0, 1, 2, 3. */
    {
        std::vector<uint64_t> prog = {
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 0u, 0x80u | 0u, 0u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 1u, 0x80u | 1u, 0u, 0u, 0u),
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 8u, 0x80u | 3u, 0u, 0u, 0u),
            encode_ld_pka_i128(4u, 8u, 0x82u, 0u),
            encode_vh_op(nterp::NTERP_OP_STORE_i128, 4u, 0u, 0u, 0u, 15u),
        };

        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.enable_direct_desc_fastpath = true;
        opts.workgroup_size[0] = 1u;
        std::vector<uint32_t> spv;
        CHECK(v2s::vh_translate_compute_cfg(prog.data(), prog.size(), opts, spv) ==
              v2s::VhCfgStatus::Ok);
        validate_spv_or_die(spv, "v206_dynamic_unaligned_ld_pka_i128");

        auto fau = vk.create_bda_buf(256u);
        auto bda_tbl = vk.create_bda_buf(VULKEND_BDA_TOTAL_SLOTS * sizeof(vulkend_bda_hash_slot_t));
        auto fault_fb = vk.create_bda_buf(256u);
        auto out_buf = vk.create_bda_buf(4096u);
        auto wls = vk.create_bda_buf(256u);
        auto tls = vk.create_bda_buf(256u);
        LavapipeM4Runner::Buf ssbos[4];
        for (uint32_t i = 0; i < 4u; ++i) ssbos[i] = vk.create_bda_buf(256u);

        auto *src_b = static_cast<uint8_t *>(ssbos[0].ptr);
        for (uint32_t i = 0; i < 32u; ++i) src_b[i] = static_cast<uint8_t>(0x10u + i);

        const uint64_t out_va = 0x0000100080010000ULL;
        SparseGuestMem gmem{};
        gmem.map(out_va, 4096u);
        vulkend_mem_ops_t mops{};
        mops.lookup_page = SparseGuestMem::lookup_page;
        vulkend_mem *vmem = vulkend_mem_create(&mops, &gmem);
        CHECK(vmem != nullptr);
        CHECK(vulkend_mem_bda_register(vmem, 0, out_va, 4096u, out_buf.bda,
                                       VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
        vulkend_mem_bda_fill_hash_table(vmem, 0,
                                        static_cast<vulkend_bda_hash_slot_t *>(bda_tbl.ptr),
                                        VULKEND_BDA_HASH_SLOTS);

        auto *fw = static_cast<uint32_t *>(fau.ptr);
        fw[0] = static_cast<uint32_t>(out_va & 0xFFFFFFFFULL);
        fw[1] = static_cast<uint32_t>(out_va >> 32);
        fw[2] = 0x01000000u;

        for (uint32_t off = 0u; off < 4u; ++off) {
            std::memset(out_buf.ptr, 0, 64u);
            std::memset(fault_fb.ptr, 0, 64u);
            fw[3] = off;
            vk.dispatch(spv, fau, bda_tbl, fault_fb, ssbos, wls, tls, 1u, 1u, 1u);
            CHECK(static_cast<const uint32_t *>(fault_fb.ptr)[0] == 0u);
            const auto *out_b = static_cast<const uint8_t *>(out_buf.ptr);
            for (uint32_t bi = 0; bi < 16u; ++bi) {
                CHECK(out_b[bi] == src_b[off + bi]);
            }
        }

        vulkend_mem_destroy(vmem);
        vk.destroy_bda_buf(out_buf);
        vk.destroy_bda_buf(fau);
        vk.destroy_bda_buf(bda_tbl);
        vk.destroy_bda_buf(fault_fb);
        for (auto &b : ssbos) vk.destroy_bda_buf(b);
        vk.destroy_bda_buf(wls);
        vk.destroy_bda_buf(tls);
    }

    std::printf("[PASS] v206 emit_ssbo_load_vec (const-aligned 0-OpSelect + dynamic unaligned i128 offsets 0..3 live)\n");
}

}  // namespace

int main() {
    LavapipeM4Runner vk{};
    CHECK(vk.init());
    test_4a_srt_fast_path(vk);
    test_4a_wls_barrier_and_tls(vk);
    test_4b_sparse_48bit_bda_aliasing_lockstep(vk);
    test_4b_unmapped_page_fault_parity(vk);
    test_4b_all_12_atomics_lockstep(vk);
    test_2a_radix_3hop_linked_list(vk);
    test_v205_direct_desc_review_fixes(vk);
    test_v206_emit_ssbo_load_vec(vk);
    {
        /* v211: Verify single-thread workgroup (1x1x1) lowers BARRIER to OpMemoryBarrier
         * (0 OpControlBarrier) and WMASK/CLPER directly without subgroup ops, while 2x1x1
         * preserves OpControlBarrier. */
        const uint64_t insns[] = {
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 0, 0xC1u, 0, 0, 0),
            encode_vh_op(nterp::NTERP_OP_BARRIER, 0, 0, 0, 0, 0),
            encode_vh_op(nterp::NTERP_OP_WMASK, 1, 0, 0, 0, 0),
            encode_vh_op(nterp::NTERP_OP_CLPER, 2, 1, 0xC0u, 0, 0),
            encode_vh_op(nterp::NTERP_OP_IADD_u32, 3, 1, 2, 0, 8u /* END */),
        };
        auto count_spv_op = [](const std::vector<uint32_t> &spv, uint16_t target_op) -> uint32_t {
            uint32_t cnt = 0u;
            size_t i = 5u;
            while (i < spv.size()) {
                uint32_t wc = spv[i] >> 16;
                uint16_t op = static_cast<uint16_t>(spv[i] & 0xFFFFu);
                if (wc == 0u) break;
                if (op == target_op) ++cnt;
                i += wc;
            }
            return cnt;
        };

        v2s::VhCfgTranslateOptions o1{};
        o1.gpu_arch = 11u;
        o1.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        o1.workgroup_size[0] = 1u; o1.workgroup_size[1] = 1u; o1.workgroup_size[2] = 1u;
        o1.srt_ssbo_count = 1u;
        o1.enable_bda_xlate_hook = false;
        v2s::VhCfgTranslateStats st1{};
        std::vector<uint32_t> spv1;
        CHECK(v2s::vh_translate_compute_cfg(insns, 5u, o1, spv1, &st1, nullptr) == v2s::VhCfgStatus::Ok);
        validate_spv_or_die(spv1, "v211_single_thread_wg_1x1x1");
        CHECK(st1.num_irreducible_fallbacks == 0u);
        CHECK(count_spv_op(spv1, 224u /* OpControlBarrier */) == 0u);
        CHECK(count_spv_op(spv1, 225u /* OpMemoryBarrier */) >= 1u);
        CHECK(count_spv_op(spv1, 339u /* OpGroupNonUniformBallot */) == 0u);
        CHECK(count_spv_op(spv1, 345u /* OpGroupNonUniformShuffle */) == 0u);

        v2s::VhCfgTranslateOptions o2 = o1;
        o2.workgroup_size[0] = 2u;
        v2s::VhCfgTranslateStats st2{};
        std::vector<uint32_t> spv2;
        CHECK(v2s::vh_translate_compute_cfg(insns, 5u, o2, spv2, &st2, nullptr) == v2s::VhCfgStatus::Ok);
        validate_spv_or_die(spv2, "v211_multi_thread_wg_2x1x1");
        CHECK(count_spv_op(spv2, 224u /* OpControlBarrier */) >= 1u);
        std::printf("[PASS] v211 single-thread WG (1x1x1: 0 OpControlBarrier, >=1 OpMemoryBarrier, 0 Ballot/Shuffle; 2x1x1: >=1 OpControlBarrier)\n");
    }
    {
        /* v212 Workstream 2A: Verify SpvModule::is_known_align4_u32 static provenance propagation. */
        v2s::SpvModule mod;
        const v2s::SpvTypeId t_void = mod.type_void();
        const v2s::SpvTypeId t_u32 = mod.type_int(32u, false);
        const v2s::SpvTypeId t_fn = mod.type_function(t_void);
        mod.emit_function(t_void, v2s::spv::FunctionControlMask::None, t_fn.as_id());
        mod.emit_label();

        const v2s::SpvId c0 = mod.const_u32(0u);
        const v2s::SpvId c1 = mod.const_u32(1u);
        const v2s::SpvId c2 = mod.const_u32(2u);
        const v2s::SpvId c4 = mod.const_u32(4u);
        const v2s::SpvId c16 = mod.const_u32(16u);
        const v2s::SpvId mask4 = mod.const_u32(~3u);
        CHECK(mod.is_known_align4_u32(c0));
        CHECK(!mod.is_known_align4_u32(c1));
        CHECK(!mod.is_known_align4_u32(c2));
        CHECK(mod.is_known_align4_u32(c4));
        CHECK(mod.is_known_align4_u32(c16));

        const v2s::SpvId dyn = mod.emit_i_add(t_u32, c1, c2); /* 3, not align4 */
        CHECK(!mod.is_known_align4_u32(dyn));
        const v2s::SpvId shl2 = mod.emit_shift_left_logical(t_u32, dyn, c2);
        CHECK(mod.is_known_align4_u32(shl2));
        const v2s::SpvId shl1 = mod.emit_shift_left_logical(t_u32, dyn, c1);
        CHECK(!mod.is_known_align4_u32(shl1));
        const v2s::SpvId mul4 = mod.emit_i_mul(t_u32, dyn, c4);
        CHECK(mod.is_known_align4_u32(mul4));
        const v2s::SpvId add4 = mod.emit_i_add(t_u32, mul4, c16);
        CHECK(mod.is_known_align4_u32(add4));
        const v2s::SpvId add_bad = mod.emit_i_add(t_u32, mul4, c1);
        CHECK(!mod.is_known_align4_u32(add_bad));
        const v2s::SpvId and4 = mod.emit_bitwise_and(t_u32, dyn, mask4);
        CHECK(mod.is_known_align4_u32(and4));
        const v2s::SpvId sel4 = mod.emit_select(t_u32, mod.const_bool(true), add4, and4);
        CHECK(mod.is_known_align4_u32(sel4));
        const v2s::SpvId sel_bad = mod.emit_select(t_u32, mod.const_bool(true), add4, dyn);
        CHECK(!mod.is_known_align4_u32(sel_bad));
        mod.emit_return();
        mod.emit_function_end();
        std::printf("[PASS] v212 SpvModule::is_known_align4_u32 static provenance\n");
    }
    {
        /* v212 Workstream 2B: Verify direct_pka_aligned4 eliminates the unaligned funnel-shift
         * ladder on FAU-sourced LD_PKA.i128 and records the exact FAU offset word index. */
        const uint64_t insns[] = {
            /* LD_PKA.i128 r0, u4 (0x84), u8 (0x88) ; FAU offset=u4, FAU handle=u8 */
            encode_vh_op(nterp::NTERP_OP_LD_PKA_i128, 0, 0x84u, 0x88u, 0, 0u),
            /* Consume r0..r3 via STORE_i128 so live unaligned funnel-shift OpSelects survive DCE. */
            encode_vh_op(nterp::NTERP_OP_STORE_i128, 0, 10, 0, 0, 8u /* END */),
        };
        auto count_spv_op = [](const std::vector<uint32_t> &spv, uint16_t target_op) -> uint32_t {
            uint32_t cnt = 0u;
            size_t i = 5u;
            while (i < spv.size()) {
                uint32_t wc = spv[i] >> 16;
                uint16_t op = static_cast<uint16_t>(spv[i] & 0xFFFFu);
                if (wc == 0u) break;
                if (op == target_op) ++cnt;
                i += wc;
            }
            return cnt;
        };

        v2s::VhCfgTranslateOptions o_unaligned{};
        o_unaligned.gpu_arch = 11u;
        o_unaligned.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        o_unaligned.srt_ssbo_count = 1u;
        o_unaligned.enable_direct_desc_fastpath = true;
        o_unaligned.direct_pka_aligned4 = false;
        v2s::VhCfgTranslateStats st_u{};
        std::vector<uint32_t> spv_u;
        CHECK(v2s::vh_translate_compute_cfg(insns, 2u, o_unaligned, spv_u, &st_u, nullptr) == v2s::VhCfgStatus::Ok);
        validate_spv_or_die(spv_u, "v212_direct_pka_unaligned");
        CHECK(st_u.direct_pka_slot_count == 1u);
        CHECK(st_u.direct_pka_fau_words[0] == 8u);
        CHECK(st_u.direct_pka_off_count == 0u);

        v2s::VhCfgTranslateOptions o_aligned = o_unaligned;
        o_aligned.direct_pka_aligned4 = true;
        v2s::VhCfgTranslateStats st_a{};
        std::vector<uint32_t> spv_a;
        CHECK(v2s::vh_translate_compute_cfg(insns, 2u, o_aligned, spv_a, &st_a, nullptr) == v2s::VhCfgStatus::Ok);
        validate_spv_or_die(spv_a, "v212_direct_pka_aligned4");
        CHECK(st_a.direct_pka_slot_count == 1u);
        CHECK(st_a.direct_pka_off_count == 1u);
        CHECK(st_a.direct_pka_off_fau_words[0] == 4u);
        CHECK(spv_a.size() < spv_u.size());
        CHECK(count_spv_op(spv_u, 169u /* OpSelect */) >= count_spv_op(spv_a, 169u /* OpSelect */) + 4u);
        CHECK(count_spv_op(spv_u, 198u /* OpBitwiseOr */) >= count_spv_op(spv_a, 198u /* OpBitwiseOr */));
        std::printf("[PASS] v212 direct_pka_aligned4 (unaligned=%zu words, OpSelect=%u -> aligned=%zu words, OpSelect=%u)\n",
                    spv_u.size(), count_spv_op(spv_u, 169u),
                    spv_a.size(), count_spv_op(spv_a, 169u));
    }
    /* v224 P8.3: ST_CVT dispatch-time OpSpecConstant specialization (SpecId 10/11/12). */
    {
        /* Exact kinny compute 0xadbe234626d8e112 LEA_TEX_IMM + ST_CVT pair (+ flow END on ST_CVT). */
        const uint64_t insns[2] = {
            0x0067b82600113635ULL,                // LEA_TEX_IMM r56
            0x00717c08307a0078ULL | (1ULL << 59), // ST_CVT r60 (flow=END)
        };
        v2s::VhCfgTranslateOptions opt{};
        opt.gpu_arch = 11u;
        opt.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opt.srt_ssbo_count = 1u;
        opt.enable_bda_xlate_hook = true;
        v2s::VhCfgTranslateStats st{};
        std::vector<uint32_t> spv;
        CHECK(v2s::vh_translate_compute_cfg(insns, 2u, opt, spv, &st, nullptr) == v2s::VhCfgStatus::Ok);
        validate_spv_or_die(spv, "v224_p8_3_st_cvt_spec_const");

        uint32_t spec_const_count = 0u;
        bool has_spec10 = false, has_spec11 = false, has_spec12 = false;
        size_t i = 5u;
        while (i < spv.size()) {
            uint32_t wc = spv[i] >> 16;
            uint16_t op = static_cast<uint16_t>(spv[i] & 0xFFFFu);
            if (wc == 0u) break;
            if (op == 50u /* OpSpecConstant */) ++spec_const_count;
            if (op == 71u /* OpDecorate */ && wc >= 4u && spv[i + 2u] == 1u /* SpecId */) {
                if (spv[i + 3u] == 10u) has_spec10 = true;
                if (spv[i + 3u] == 11u) has_spec11 = true;
                if (spv[i + 3u] == 12u) has_spec12 = true;
            }
            i += wc;
        }
        CHECK(spec_const_count == 3u);
        CHECK(has_spec10 && has_spec11 && has_spec12);
        std::printf("[PASS] v224 P8.3 ST_CVT OpSpecConstant (SpecId 10/11/12, %zu words, spirv-val clean)\n",
                    spv.size());
    }
    /* v225 P8.4: SPIR-V IR Diet (constant folding + align4 provenance + per-BB OpAccessChain/ALU CSE + pure DCE). */
    {
        auto count_op = [](const std::vector<uint32_t> &s, uint16_t target_op) -> uint32_t {
            uint32_t n = 0u;
            for (size_t i = 5u; i < s.size();) {
                const uint32_t wc = s[i] >> 16u;
                if (wc == 0u || i + wc > s.size()) break;
                if ((s[i] & 0xFFFFu) == target_op) ++n;
                i += wc;
            }
            return n;
        };
        v2s::SpvModule mod;
        mod.require_capability(v2s::spv::Capability::Shader);
        mod.emit_memory_model(v2s::spv::AddressingModel::Logical, v2s::spv::MemoryModel::GLSL450);
        const v2s::SpvTypeId t_void = mod.type_void();
        const v2s::SpvTypeId t_u32 = mod.type_int(32u, false);
        const v2s::SpvTypeId t_f32 = mod.type_float(32u);
        const v2s::SpvTypeId t_arr = mod.type_runtime_array(t_u32);
        mod.decorate_u32(t_arr.as_id(), v2s::spv::Decoration::ArrayStride, 4u);
        const v2s::SpvTypeId st_members[1] = {t_arr};
        const v2s::SpvTypeId t_struct = mod.type_struct(st_members);
        mod.decorate(t_struct.as_id(), v2s::spv::Decoration::Block);
        mod.member_decorate_u32(t_struct, 0u, v2s::spv::Decoration::Offset, 0u);
        const v2s::SpvTypeId t_ptr_sb = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_struct);
        const v2s::SpvTypeId t_ptr_u32 = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_u32);
        const v2s::SpvId buf = mod.emit_global_variable(t_ptr_sb, v2s::spv::StorageClass::StorageBuffer);
        mod.decorate_u32(buf, v2s::spv::Decoration::DescriptorSet, 0u);
        mod.decorate_u32(buf, v2s::spv::Decoration::Binding, 0u);
        const v2s::SpvTypeId t_fn = mod.type_function(t_void);
        const v2s::SpvId fn = mod.emit_function(t_void, v2s::spv::FunctionControlMask::None, t_fn.as_id());
        const v2s::SpvId iface[1] = {buf}; mod.emit_entry_point(v2s::spv::ExecutionModel::GLCompute, fn, "main", iface);
        mod.emit_execution_mode(fn, v2s::spv::ExecutionMode::LocalSize, std::array<uint32_t, 3>{1u, 1u, 1u});
        mod.emit_label_id(mod.alloc_label_id());

        // 1. Constant folding of OpBitFieldUExtract + OpBitwiseAnd + OpBitwiseOr -> preserves is_known_align4_u32.
        const v2s::SpvId c_sh = mod.emit_bit_field_u_extract(t_u32, mod.const_u32(117835012u), mod.const_u32(24u), mod.const_u32(8u));
        const v2s::SpvId c_sh_masked = mod.emit_bitwise_and(t_u32, mod.emit_bitwise_and(t_u32, c_sh, mod.const_u32(255u)), mod.const_u32(31u));
        uint32_t folded_sh = 0u;
        CHECK(mod.try_get_const_u32(c_sh_masked, &folded_sh) && folded_sh == 7u);
        const v2s::SpvId c_off = mod.emit_bit_field_u_extract(t_u32, mod.const_u32(1885360176u), mod.const_u32(8u), mod.const_u32(8u));
        uint32_t folded_off = 0u;
        CHECK(mod.try_get_const_u32(c_off, &folded_off) && folded_off == 80u);

        const v2s::SpvId idxs0[2] = {mod.const_u32(0u), mod.const_u32(0u)};
        const v2s::SpvId p0_a = mod.emit_access_chain(t_ptr_u32, buf, idxs0);
        const v2s::SpvId p0_b = mod.emit_access_chain(t_ptr_u32, buf, idxs0);
        // 2. Per-BB OpAccessChain CSE returns identical SSA ID.
        CHECK(p0_a == p0_b);
        const v2s::SpvId dyn = mod.emit_load(t_u32, p0_a);
        const v2s::SpvId shifted = mod.emit_shift_left_logical(t_u32, dyn, c_sh_masked);
        const v2s::SpvId or0 = mod.emit_bitwise_or(t_u32, shifted, mod.const_u32(0u));
        CHECK(or0 == shifted);
        const v2s::SpvId byte_addr = mod.emit_i_add(t_u32, or0, c_off);
        CHECK(mod.is_known_align4_u32(byte_addr));

        // 3. Dead pure-instruction DCE in finalize() strips unused intermediate ALU + OpAccessChain.
        const v2s::SpvId dead_add = mod.emit_i_add(t_u32, byte_addr, mod.const_u32(12u));
        (void)dead_add;
        const v2s::SpvId idxs1[2] = {mod.const_u32(0u), mod.const_u32(1u)};
        const v2s::SpvId p1 = mod.emit_access_chain(t_ptr_u32, buf, idxs1);
        const v2s::SpvId f_val = mod.emit_bitcast(t_f32, byte_addr);
        const v2s::SpvId u_val = mod.emit_bitcast(t_u32, mod.emit_f_negate(t_f32, f_val));
        mod.emit_store(p1, u_val);
        mod.emit_return();
        mod.emit_function_end();

        std::vector<uint32_t> spv;
        CHECK(mod.finalize(spv));
        validate_spv_or_die(spv, "v225_p84_spirv_ir_diet");
        // OpBitFieldUExtract (203), OpBitwiseAnd (199), OpBitwiseOr (198) must all be 0 (folded away).
        CHECK(count_op(spv, 203u /* OpBitFieldUExtract */) == 0u);
        CHECK(count_op(spv, 199u /* OpBitwiseAnd */) == 0u);
        CHECK(count_op(spv, 198u /* OpBitwiseOr */) == 0u);
        // OpAccessChain (65): only 2 (p0 and p1), not 3.
        CHECK(count_op(spv, 65u /* OpAccessChain */) == 2u);
        // OpIAdd (128): only 1 (byte_addr); dead_add stripped by finalize() DCE.
        CHECK(count_op(spv, 128u /* OpIAdd */) == 1u);
        std::printf("[PASS] v225 P8.4 SPIR-V IR Diet (const-fold align4, OpAccessChain CSE, pure DCE, spirv-val clean)\n");
    }
    /* v232 S4B.3: Verify SpvModule OpFNegate CSE + double-negation folding, GLSL.std.450 CSE,
     * pure OpExtInst DCE, and dead Private OpVariable pruning (including OpEntryPoint/OpName). */
    {
        v2s::SpvModule mod;
        mod.require_capability(v2s::spv::Capability::Shader);
        mod.emit_memory_model(v2s::spv::AddressingModel::Logical, v2s::spv::MemoryModel::GLSL450);
        const v2s::SpvTypeId t_void = mod.type_void();
        const v2s::SpvTypeId t_u32 = mod.type_int(32u, false);
        const v2s::SpvTypeId t_f32 = mod.type_float(32u);
        const v2s::SpvTypeId t_vec2f = mod.type_vector(t_f32, 2u);
        const v2s::SpvTypeId t_rta = mod.type_runtime_array(t_u32);
        mod.decorate_u32(t_rta.as_id(), v2s::spv::Decoration::ArrayStride, 4u);
        const v2s::SpvTypeId mtypes[1] = {t_rta};
        const v2s::SpvTypeId t_ssbo = mod.type_struct(mtypes, 0x23201u);
        mod.decorate(t_ssbo.as_id(), v2s::spv::Decoration::Block);
        mod.member_decorate_u32(t_ssbo, 0u, v2s::spv::Decoration::Offset, 0u);
        const v2s::SpvTypeId t_ptr_ssbo = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_ssbo);
        const v2s::SpvTypeId t_ptr_u32 = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_u32);
        const v2s::SpvTypeId t_ptr_priv = mod.type_pointer(v2s::spv::StorageClass::Private, t_u32);
        const v2s::SpvId buf = mod.emit_global_variable(t_ptr_ssbo, v2s::spv::StorageClass::StorageBuffer);
        mod.decorate_u32(buf, v2s::spv::Decoration::DescriptorSet, 0u);
        mod.decorate_u32(buf, v2s::spv::Decoration::Binding, 0u);
        const v2s::SpvId live_priv = mod.emit_global_variable(t_ptr_priv, v2s::spv::StorageClass::Private);
        const v2s::SpvId dead_priv1 = mod.emit_global_variable(t_ptr_priv, v2s::spv::StorageClass::Private);
        const v2s::SpvId dead_priv2 = mod.emit_global_variable(t_ptr_priv, v2s::spv::StorageClass::Private);
        mod.set_debug_symbols(true);
        mod.debug_name(dead_priv1, "unused_r62");
        const v2s::SpvTypeId t_fn = mod.type_function(t_void);
        const v2s::SpvId fn = mod.emit_function(t_void, v2s::spv::FunctionControlMask::None, t_fn.as_id());
        const v2s::SpvId ifaces[4] = {buf, live_priv, dead_priv1, dead_priv2};
        mod.emit_entry_point(v2s::spv::ExecutionModel::GLCompute, fn, "main", ifaces);
        const uint32_t ls[3] = {1u, 1u, 1u};
        mod.emit_execution_mode(fn, v2s::spv::ExecutionMode::LocalSize, ls);
        mod.emit_label_id(mod.alloc_label_id());
        const v2s::SpvId idx0[2] = {mod.const_u32(0u), mod.const_u32(0u)};
        const v2s::SpvId p0 = mod.emit_access_chain(t_ptr_u32, buf, idx0);
        const v2s::SpvId raw = mod.emit_load(t_u32, p0);
        mod.emit_store(live_priv, raw);
        const v2s::SpvId raw2 = mod.emit_load(t_u32, live_priv);
        // Duplicate UnpackHalf2x16 in same BB must CSE to 1 OpExtInst.
        const v2s::SpvId u_arg[1] = {raw2};
        const v2s::SpvId h_a = mod.emit_glsl_ext(t_vec2f, v2s::spv::GLSLstd450::UnpackHalf2x16, u_arg);
        const v2s::SpvId h_b = mod.emit_glsl_ext(t_vec2f, v2s::spv::GLSLstd450::UnpackHalf2x16, u_arg);
        CHECK(h_a == h_b);
        // Dead pure OpExtInst must be stripped by finalize() DCE.
        const v2s::SpvId x0 = mod.emit_composite_extract(t_f32, h_a, std::array<uint32_t, 1>{0u});
        const v2s::SpvId dead_ext_arg[1] = {x0};
        (void)mod.emit_glsl_ext(t_f32, v2s::spv::GLSLstd450::FAbs, dead_ext_arg);
        // OpFNegate CSE + double-negation folding.
        const v2s::SpvId neg_a = mod.emit_f_negate(t_f32, x0);
        const v2s::SpvId neg_b = mod.emit_f_negate(t_f32, x0);
        CHECK(neg_a == neg_b);
        const v2s::SpvId dneg = mod.emit_f_negate(t_f32, neg_a);
        CHECK(dneg == x0);
        const v2s::SpvId idx1[2] = {mod.const_u32(0u), mod.const_u32(1u)};
        const v2s::SpvId p1 = mod.emit_access_chain(t_ptr_u32, buf, idx1);
        mod.emit_store(p1, mod.emit_bitcast(t_u32, mod.emit_f_add(t_f32, neg_a, dneg)));
        mod.emit_return();
        mod.emit_function_end();

        std::vector<uint32_t> spv;
        CHECK(mod.finalize(spv));
        validate_spv_or_die(spv, "v232_s4b3_ir_compaction");
        auto count_op = [](const std::vector<uint32_t> &s, uint16_t target_op) -> uint32_t {
            uint32_t cnt = 0u;
            for (size_t i = 5u; i < s.size();) {
                uint32_t wc = s[i] >> 16;
                if (wc == 0u) break;
                if ((s[i] & 0xFFFFu) == target_op) ++cnt;
                i += wc;
            }
            return cnt;
        };
        // Only 1 OpExtInst (UnpackHalf2x16; duplicate CSEd, dead FAbs stripped).
        CHECK(count_op(spv, 12u /* OpExtInst */) == 1u);
        // Only 1 OpFNegate (duplicate CSEd, double-neg folded to x0).
        CHECK(count_op(spv, 127u /* OpFNegate */) == 1u);
        // Only 1 OpVariable (buf): v233 per-BB store-to-load forwarding turns live_priv
        // into a write-only Private var, so live_priv, dead_priv1 & dead_priv2 are all pruned!
        CHECK(raw2 == raw);
        CHECK(count_op(spv, 59u /* OpVariable */) == 1u);
        std::printf("[PASS] v232 S4B.3 + v233 SPIR-V IR compaction (GLSL CSE, FNegate CSE/fold, pure ExtInst DCE, local var forwarding & pruning)\n");
    }
    /* v233 Pillar 2: Verify write-only Private/Function OpVariable + dead OpStore + dead
     * local OpLoad + feeding ALU chain elimination, and cross-BB preservation of live locals. */
    {
        v2s::SpvModule mod;
        mod.require_capability(v2s::spv::Capability::Shader);
        mod.emit_memory_model(v2s::spv::AddressingModel::Logical, v2s::spv::MemoryModel::GLSL450);
        const v2s::SpvTypeId t_void = mod.type_void();
        const v2s::SpvTypeId t_u32 = mod.type_int(32u, false);
        const v2s::SpvTypeId t_rta = mod.type_runtime_array(t_u32);
        mod.decorate_u32(t_rta.as_id(), v2s::spv::Decoration::ArrayStride, 4u);
        const v2s::SpvTypeId mtypes[1] = {t_rta};
        const v2s::SpvTypeId t_ssbo = mod.type_struct(mtypes, 0x23301u);
        mod.decorate(t_ssbo.as_id(), v2s::spv::Decoration::Block);
        mod.member_decorate_u32(t_ssbo, 0u, v2s::spv::Decoration::Offset, 0u);
        const v2s::SpvTypeId t_ptr_ssbo = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_ssbo);
        const v2s::SpvTypeId t_ptr_u32 = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_u32);
        const v2s::SpvTypeId t_ptr_priv = mod.type_pointer(v2s::spv::StorageClass::Private, t_u32);
        const v2s::SpvTypeId t_ptr_fn = mod.type_pointer(v2s::spv::StorageClass::Function, t_u32);
        const v2s::SpvId buf = mod.emit_global_variable(t_ptr_ssbo, v2s::spv::StorageClass::StorageBuffer);
        mod.decorate_u32(buf, v2s::spv::Decoration::DescriptorSet, 0u);
        mod.decorate_u32(buf, v2s::spv::Decoration::Binding, 0u);
        const v2s::SpvId wo_priv = mod.emit_global_variable(t_ptr_priv, v2s::spv::StorageClass::Private);
        const v2s::SpvId live_cross_bb_priv = mod.emit_global_variable(t_ptr_priv, v2s::spv::StorageClass::Private);
        mod.set_debug_symbols(true);
        mod.debug_name(wo_priv, "write_only_priv");
        const v2s::SpvTypeId t_fn = mod.type_function(t_void);
        const v2s::SpvId fn = mod.emit_function(t_void, v2s::spv::FunctionControlMask::None, t_fn.as_id());
        const v2s::SpvId ifaces[3] = {buf, wo_priv, live_cross_bb_priv};
        mod.emit_entry_point(v2s::spv::ExecutionModel::GLCompute, fn, "main", ifaces);
        const uint32_t ls[3] = {1u, 1u, 1u};
        mod.emit_execution_mode(fn, v2s::spv::ExecutionMode::LocalSize, ls);

        const v2s::SpvLabelId bb0 = mod.alloc_label_id();
        const v2s::SpvLabelId bb1 = mod.alloc_label_id();
        mod.emit_label_id(bb0);
        const v2s::SpvId wo_fn = mod.emit_function_variable(t_ptr_fn);
        mod.debug_name(wo_fn, "write_only_fn");
        const v2s::SpvId idx0[2] = {mod.const_u32(0u), mod.const_u32(0u)};
        const v2s::SpvId p0 = mod.emit_access_chain(t_ptr_u32, buf, idx0);
        const v2s::SpvId in_v = mod.emit_load(t_u32, p0);
        // Write-only Private var fed by an otherwise-dead OpIAdd: both OpStore and OpIAdd must die.
        const v2s::SpvId dead_calc = mod.emit_i_add(t_u32, in_v, mod.const_u32(77u));
        mod.emit_store(wo_priv, dead_calc);
        // Write-only Function var with a dead OpLoad in another BB: cascades to strip wo_fn too.
        mod.emit_store(wo_fn, mod.emit_i_add(t_u32, in_v, mod.const_u32(99u)));
        // Live cross-BB Private var: stored in bb0, loaded twice in bb1 (2nd load CSEs to 1st).
        mod.emit_store(live_cross_bb_priv, in_v);
        mod.emit_branch(bb1.as_id());

        mod.emit_label_id(bb1);
        const v2s::SpvId dead_fn_load = mod.emit_load(t_u32, wo_fn);
        (void)dead_fn_load;
        const v2s::SpvId l1 = mod.emit_load(t_u32, live_cross_bb_priv);
        const v2s::SpvId l2 = mod.emit_load(t_u32, live_cross_bb_priv);
        CHECK(l1 == l2);
        const v2s::SpvId idx1[2] = {mod.const_u32(0u), mod.const_u32(1u)};
        const v2s::SpvId p1 = mod.emit_access_chain(t_ptr_u32, buf, idx1);
        mod.emit_store(p1, l2);
        mod.emit_return();
        mod.emit_function_end();

        std::vector<uint32_t> spv;
        CHECK(mod.finalize(spv));
        validate_spv_or_die(spv, "v233_p2_write_only_local_var_and_bb_forwarding");
        auto count_op = [](const std::vector<uint32_t> &s, uint16_t target_op) -> uint32_t {
            uint32_t cnt = 0u;
            for (size_t i = 5u; i < s.size();) {
                uint32_t wc = s[i] >> 16;
                if (wc == 0u) break;
                if ((s[i] & 0xFFFFu) == target_op) ++cnt;
                i += wc;
            }
            return cnt;
        };
        // Only buf + live_cross_bb_priv survive (wo_priv & wo_fn stripped).
        CHECK(count_op(spv, 59u /* OpVariable */) == 2u);
        // Both dead OpIAdd producers stripped (0 OpIAdd left).
        CHECK(count_op(spv, 128u /* OpIAdd */) == 0u);
        // Only 2 OpStore survive (live_cross_bb_priv in bb0 + SSBO store in bb1).
        CHECK(count_op(spv, 62u /* OpStore */) == 2u);
        // Only 2 OpLoad survive (SSBO load in bb0 + 1 load of live_cross_bb_priv in bb1).
        CHECK(count_op(spv, 61u /* OpLoad */) == 2u);
        std::printf("[PASS] v233 Pillar 2 write-only Private/Function OpVariable + dead OpStore/OpLoad DCE & per-BB forwarding\n");
    }
    std::printf("ALL test_valhall2spirv_m4_mem CHECKS PASSED\n");
    return 0;
}
