#include "fuzzer/oracle_runner.h"

#include "analysis/vh_structurize.h"
#include "ir/spv_validate.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "nterp_decode_gen.h"
#include "nterp_isa_tables_gen.h"
#include "vulkend/vulkend.h"
#include "valhall_to_spirv_vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <unistd.h>

namespace panthor::fuzzer {

namespace {

uint8_t extract_dest_width(uint32_t spec_id, uint64_t raw) noexcept {
    if (spec_id < nterp::kNterpTotalSpecs) {
        const auto &m = nterp::kNterpOpMeta[spec_id];
        if (m.dst_w > 0u) return m.dst_w;
    }
    return static_cast<uint8_t>((raw >> 46) & 0x3u);
}

uint16_t pack_structurizer_flags(const v2s::VhCfgTranslateStats &st) noexcept {
    uint16_t f = 0u;
    if (st.num_blocks > 1u) f |= CoverageMap::kStructMultiBlock;
    if (st.num_reducible_selections > 0u) f |= CoverageMap::kStructReducibleSel;
    if (st.num_reducible_loops > 0u) f |= CoverageMap::kStructReducibleLoop;
    if (st.num_irreducible_fallbacks > 0u || st.is_irreducible) {
        f |= CoverageMap::kStructIrreducibleFallback;
    }
    if (st.num_natural_loops > 0u) f |= CoverageMap::kStructNaturalLoop;
    if (st.num_synthetic_latches > 0u) f |= CoverageMap::kStructSyntheticLatch;
    if (st.uses_bda) f |= CoverageMap::kStructUsesBda;
    if (st.uses_wls) f |= CoverageMap::kStructUsesWls;
    if (st.uses_discard) f |= CoverageMap::kStructUsesDiscard;
    if (st.writes_frag_depth) f |= CoverageMap::kStructWritesDepth;
    if (st.num_ssa_forwards > 0u) f |= CoverageMap::kStructHasSsaForwards;
    if (st.num_func_vars > 0u) f |= CoverageMap::kStructHasFuncVars;
    return f;
}

struct GuestPage {
    std::vector<uint8_t> data;
    uint32_t perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
};

struct RecordedFault {
    vulkend_fault_kind_t kind = VULKEND_FAULT_NONE;
    vulkend_fault_access_t access = VULKEND_FAULT_ACCESS_READ;
    uint64_t fault_va = 0ULL;
    std::string detail;
};

struct FuzzGuestMem {
    std::map<uint64_t, GuestPage> pages;
    uint32_t fault_count = 0u;
    std::vector<RecordedFault> faults;

    void reset() {
        pages.clear();
        fault_count = 0u;
        faults.clear();
    }

    void clear_faults() {
        fault_count = 0u;
        faults.clear();
    }

    void map(uint64_t va, size_t size,
             uint32_t perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC) {
        const uint64_t s = va >> 12;
        const uint64_t e = (va + size + 4095ULL) >> 12;
        for (uint64_t vpn = s; vpn < e; ++vpn) {
            auto &p = pages[vpn];
            if (p.data.size() != 4096u) p.data.assign(4096u, 0u);
            p.perm = perm;
        }
    }

    static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn,
                            vulkend_page_info_t *out) {
        auto *self = static_cast<FuzzGuestMem *>(ctx);
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->valid = true;
        out->host_ptr = it->second.data.data();
        out->phys_addr = vpn << 12;
        out->perm_flags = it->second.perm;
        out->fault_level = 0;
        return true;
    }

    static void on_fault(const vulkend_fault_info_t *f, void *user) {
        auto *self = static_cast<FuzzGuestMem *>(user);
        if (!self) return;
        ++self->fault_count;
        RecordedFault rf{};
        if (f) {
            rf.kind = f->kind;
            rf.access = f->access;
            rf.fault_va = f->fault_va;
            if (f->detail) rf.detail = f->detail;
        }
        self->faults.push_back(std::move(rf));
    }
};

}  // namespace

struct OracleV2s::Impl {
    void *vk_lib = nullptr;
    PFN_vkGetInstanceProcAddr get_inst_proc = nullptr;
    PFN_vkCreateInstance create_inst = nullptr;
    PFN_vkDestroyInstance destroy_inst = nullptr;
    PFN_vkEnumeratePhysicalDevices enum_phys = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qfp = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props = nullptr;
    PFN_vkCreateDevice create_dev = nullptr;
    PFN_vkGetDeviceProcAddr get_dev_proc = nullptr;

    PFN_vkDestroyDevice destroy_dev = nullptr;
    PFN_vkGetDeviceQueue get_queue = nullptr;
    PFN_vkCreateBuffer create_buf = nullptr;
    PFN_vkDestroyBuffer destroy_buf = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buf_req = nullptr;
    PFN_vkAllocateMemory alloc_mem = nullptr;
    PFN_vkFreeMemory free_mem = nullptr;
    PFN_vkBindBufferMemory bind_buf_mem = nullptr;
    PFN_vkMapMemory map_mem = nullptr;
    PFN_vkUnmapMemory unmap_mem = nullptr;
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
    PFN_vkUpdateDescriptorSets update_ds = nullptr;
    PFN_vkCreateCommandPool create_cmd_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_cmd_pool = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cmd = nullptr;
    PFN_vkBeginCommandBuffer begin_cmd = nullptr;
    PFN_vkEndCommandBuffer end_cmd = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipe = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_ds = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkQueueWaitIdle queue_wait = nullptr;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkBuffer in_buf = VK_NULL_HANDLE;
    VkBuffer out_buf = VK_NULL_HANDLE;
    VkDeviceMemory in_mem = VK_NULL_HANDLE;
    VkDeviceMemory out_mem = VK_NULL_HANDLE;
    uint32_t *in_mapped = nullptr;
    uint32_t *out_mapped = nullptr;
    bool ready = false;

    // Persistent libvulkend lockstep device for VulkendCompute (A3/A4/Lane B) & VulkendGraphics (A5).
    FuzzGuestMem vulkend_gmem{};
    nterp::NterpVulkendAdapter vulkend_nterp_adapter{};
    struct vulkend_device *vulkend_dev = nullptr;
    uint8_t vulkend_dev_arch = 0u;

    template <typename Fn>
    Fn load_inst(const char *name) const {
        return reinterpret_cast<Fn>(get_inst_proc(instance, name));
    }
    template <typename Fn>
    Fn load_dev(const char *name) const {
        return reinterpret_cast<Fn>(get_dev_proc(device, name));
    }

    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags props) const {
        VkPhysicalDeviceMemoryProperties mp{};
        get_mem_props(phys, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if (((type_bits >> i) & 1u) && (mp.memoryTypes[i].propertyFlags & props) == props) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    bool create_host_ssbo(VkDeviceSize sz, VkBuffer &buf, VkDeviceMemory &mem, uint32_t *&mapped) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (create_buf(device, &bci, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        get_buf_req(device, buf, &mr);
        const uint32_t mt = find_mem_type(mr.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (alloc_mem(device, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        if (bind_buf_mem(device, buf, mem, 0) != VK_SUCCESS) return false;
        void *ptr = nullptr;
        if (map_mem(device, mem, 0, sz, 0, &ptr) != VK_SUCCESS) return false;
        mapped = static_cast<uint32_t *>(ptr);
        return true;
    }

    bool ensure_vulkend_device(uint8_t gpu_arch, std::string &err) {
        if (vulkend_dev && vulkend_dev_arch == gpu_arch) return true;
        if (vulkend_dev) {
            vulkend_device_destroy(vulkend_dev);
            vulkend_dev = nullptr;
        }
        vulkend_config_t cfg{};
        cfg.gpu_arch = gpu_arch;
        cfg.mode = VULKEND_MODE_LOCKSTEP_DIFF;
        cfg.enable_async_batching = false;
        cfg.force_sync_per_kick = true;
        cfg.mem_ops.lookup_page = FuzzGuestMem::lookup_page;
        cfg.mem_ctx = &vulkend_gmem;
        cfg.on_fault = FuzzGuestMem::on_fault;
        cfg.on_fault_user = &vulkend_gmem;

        vulkend_dev = vulkend_device_create(&cfg);
        if (!vulkend_dev) {
            err = "vulkend_device_create failed";
            return false;
        }
        vulkend_shader_provider_ops_t v2s_ops = valhall_to_spirv_make_vulkend_provider_ops();
        if (vulkend_register_shader_provider(vulkend_dev, &v2s_ops, nullptr, 100) != 0) {
            vulkend_device_destroy(vulkend_dev);
            vulkend_dev = nullptr;
            err = "vulkend_register_shader_provider(v2s) failed";
            return false;
        }
        vulkend_shader_provider_ops_t nterp_ops = nterp::nterp_make_vulkend_provider_ops();
        if (vulkend_register_shader_provider(vulkend_dev, &nterp_ops, &vulkend_nterp_adapter, 50) != 0) {
            vulkend_device_destroy(vulkend_dev);
            vulkend_dev = nullptr;
            err = "vulkend_register_shader_provider(nterp) failed";
            return false;
        }
        vulkend_dev_arch = gpu_arch;
        return true;
    }

    bool init(std::string &err) {
        vk_lib = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!vk_lib) vk_lib = ::dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!vk_lib) {
            err = "dlopen(libvulkan.so.1) failed";
            return false;
        }
        get_inst_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            ::dlsym(vk_lib, "vkGetInstanceProcAddr"));
        if (!get_inst_proc) {
            err = "dlsym(vkGetInstanceProcAddr) failed";
            return false;
        }
        create_inst = reinterpret_cast<PFN_vkCreateInstance>(
            get_inst_proc(VK_NULL_HANDLE, "vkCreateInstance"));
        if (!create_inst) {
            err = "vkCreateInstance missing";
            return false;
        }

        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.pApplicationName = "panthor_fuzzer";
        ai.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        if (create_inst(&ici, nullptr, &instance) != VK_SUCCESS) {
            err = "vkCreateInstance failed";
            return false;
        }

        destroy_inst = load_inst<PFN_vkDestroyInstance>("vkDestroyInstance");
        enum_phys = load_inst<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
        get_qfp = load_inst<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
        get_mem_props = load_inst<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
        create_dev = load_inst<PFN_vkCreateDevice>("vkCreateDevice");
        get_dev_proc = load_inst<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");

        uint32_t pd_cnt = 0;
        if (enum_phys(instance, &pd_cnt, nullptr) != VK_SUCCESS || pd_cnt == 0) {
            err = "no Vulkan physical devices";
            return false;
        }
        std::vector<VkPhysicalDevice> pds(pd_cnt);
        enum_phys(instance, &pd_cnt, pds.data());
        phys = pds[0];

        uint32_t qf_cnt = 0;
        get_qfp(phys, &qf_cnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfps(qf_cnt);
        get_qfp(phys, &qf_cnt, qfps.data());
        queue_family = UINT32_MAX;
        for (uint32_t i = 0; i < qf_cnt; ++i) {
            if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                queue_family = i;
                break;
            }
        }
        if (queue_family == UINT32_MAX) {
            err = "no compute queue family";
            return false;
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkPhysicalDeviceVulkan12Features feat12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        feat12.shaderFloat16 = VK_TRUE;
        VkPhysicalDeviceFeatures feat10{};
        feat10.shaderInt64 = VK_TRUE;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &feat12;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &feat10;
        if (create_dev(phys, &dci, nullptr, &device) != VK_SUCCESS) {
            err = "vkCreateDevice failed";
            return false;
        }

        destroy_dev = load_dev<PFN_vkDestroyDevice>("vkDestroyDevice");
        get_queue = load_dev<PFN_vkGetDeviceQueue>("vkGetDeviceQueue");
        create_buf = load_dev<PFN_vkCreateBuffer>("vkCreateBuffer");
        destroy_buf = load_dev<PFN_vkDestroyBuffer>("vkDestroyBuffer");
        get_buf_req = load_dev<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements");
        alloc_mem = load_dev<PFN_vkAllocateMemory>("vkAllocateMemory");
        free_mem = load_dev<PFN_vkFreeMemory>("vkFreeMemory");
        bind_buf_mem = load_dev<PFN_vkBindBufferMemory>("vkBindBufferMemory");
        map_mem = load_dev<PFN_vkMapMemory>("vkMapMemory");
        unmap_mem = load_dev<PFN_vkUnmapMemory>("vkUnmapMemory");
        create_dsl = load_dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout");
        destroy_dsl = load_dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
        create_pl = load_dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout");
        destroy_pl = load_dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
        create_sm = load_dev<PFN_vkCreateShaderModule>("vkCreateShaderModule");
        destroy_sm = load_dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
        create_cp = load_dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines");
        destroy_pipe = load_dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
        create_dp = load_dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool");
        destroy_dp = load_dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
        alloc_ds = load_dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets");
        update_ds = load_dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets");
        create_cmd_pool = load_dev<PFN_vkCreateCommandPool>("vkCreateCommandPool");
        destroy_cmd_pool = load_dev<PFN_vkDestroyCommandPool>("vkDestroyCommandPool");
        alloc_cmd = load_dev<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers");
        begin_cmd = load_dev<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer");
        end_cmd = load_dev<PFN_vkEndCommandBuffer>("vkEndCommandBuffer");
        cmd_bind_pipe = load_dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline");
        cmd_bind_ds = load_dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets");
        cmd_dispatch = load_dev<PFN_vkCmdDispatch>("vkCmdDispatch");
        queue_submit = load_dev<PFN_vkQueueSubmit>("vkQueueSubmit");
        queue_wait = load_dev<PFN_vkQueueWaitIdle>("vkQueueWaitIdle");

        get_queue(device, queue_family, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = queue_family;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (create_cmd_pool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) {
            err = "vkCreateCommandPool failed";
            return false;
        }
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (alloc_cmd(device, &cbai, &cmd_buf) != VK_SUCCESS) {
            err = "vkAllocateCommandBuffers failed";
            return false;
        }

        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = 2;
        dslci.pBindings = bindings;
        if (create_dsl(device, &dslci, nullptr, &dsl) != VK_SUCCESS) {
            err = "vkCreateDescriptorSetLayout failed";
            return false;
        }

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        if (create_pl(device, &plci, nullptr, &pl) != VK_SUCCESS) {
            err = "vkCreatePipelineLayout failed";
            return false;
        }

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        if (create_dp(device, &dpci, nullptr, &dp) != VK_SUCCESS) {
            err = "vkCreateDescriptorPool failed";
            return false;
        }

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        if (alloc_ds(device, &dsai, &ds) != VK_SUCCESS) {
            err = "vkAllocateDescriptorSets failed";
            return false;
        }

        // ProbeTest in_buf holds [0..63] GPRs + [64..127] FAU words (128 u32s).
        if (!create_host_ssbo(128u * sizeof(uint32_t), in_buf, in_mem, in_mapped) ||
            !create_host_ssbo(64u * sizeof(uint32_t), out_buf, out_mem, out_mapped)) {
            err = "create_host_ssbo failed";
            return false;
        }

        VkDescriptorBufferInfo in_info{in_buf, 0, 128u * sizeof(uint32_t)};
        VkDescriptorBufferInfo out_info{out_buf, 0, 64u * sizeof(uint32_t)};
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = ds;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &in_info;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = ds;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &out_info;
        update_ds(device, 2, writes, 0, nullptr);

        ready = true;
        return true;
    }

    bool exec_probe_spv(const std::vector<uint32_t> &spv,
                        const std::array<uint32_t, 64> &in_regs,
                        const std::vector<uint32_t> &fau_words,
                        std::array<uint32_t, 64> &out_regs,
                        std::string &err) {
        if (!ready) {
            err = "Vulkan probe runner not initialized";
            return false;
        }
        std::memcpy(in_mapped, in_regs.data(), 64u * sizeof(uint32_t));
        std::memset(in_mapped + 64u, 0, 64u * sizeof(uint32_t));
        if (!fau_words.empty()) {
            const size_t n = std::min<size_t>(fau_words.size(), 64u);
            std::memcpy(in_mapped + 64u, fau_words.data(), n * sizeof(uint32_t));
        }
        std::memset(out_mapped, 0, 64u * sizeof(uint32_t));

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * sizeof(uint32_t);
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (create_sm(device, &smci, nullptr, &sm) != VK_SUCCESS) {
            err = "vkCreateShaderModule failed";
            return false;
        }

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        VkPipeline pipe = VK_NULL_HANDLE;
        const VkResult pr = create_cp(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
        destroy_sm(device, sm, nullptr);
        if (pr != VK_SUCCESS) {
            err = "vkCreateComputePipelines failed";
            return false;
        }

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        begin_cmd(cmd_buf, &bi);
        cmd_bind_pipe(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        cmd_bind_ds(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        cmd_dispatch(cmd_buf, 1, 1, 1);
        end_cmd(cmd_buf);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_buf;
        const VkResult sr = queue_submit(queue, 1, &si, VK_NULL_HANDLE);
        if (sr == VK_SUCCESS) {
            queue_wait(queue);
        }
        destroy_pipe(device, pipe, nullptr);
        if (sr != VK_SUCCESS) {
            err = "vkQueueSubmit failed";
            return false;
        }
        std::memcpy(out_regs.data(), out_mapped, 64u * sizeof(uint32_t));
        return true;
    }

    OracleStatus exec_vulkend_compute_lockstep(const FuzzCase &fc,
                                               const std::vector<uint32_t> &spv,
                                               std::string &out_detail) {
        std::string err;
        if (!ensure_vulkend_device(fc.gpu_arch, err)) {
            out_detail = err;
            return OracleStatus::ExecError;
        }

        vulkend_gmem.reset();
        struct vulkend_mem *mem = vulkend_device_mem(vulkend_dev);
        vulkend_mem_invalidate_tlb(mem);
        vulkend_mem_bda_clear_as(mem, 0u);

        const uint64_t code_va = 0x10000ULL;
        const uint64_t spd_va = 0x20000ULL;
        const uint64_t srt_va = 0x30000ULL;
        const uint64_t default_ssbo_va = 0x40000ULL;

        const size_t code_bytes = fc.valhall_words.size() * sizeof(uint64_t);
        vulkend_gmem.map(code_va, std::max<size_t>(4096u, code_bytes));
        vulkend_gmem.map(spd_va, 4096u);
        vulkend_gmem.map(srt_va, 4096u);
        vulkend_gmem.map(default_ssbo_va, 4096u);

        // Map 4-page sparse 48-bit guest VA table for Profile A3 BDA/atomic tests
        // (leaving 0x0000DEAD0000ULL unmapped as a guard page).
        static constexpr uint64_t kSparseVas[4] = {
            0x000010000000ULL,
            0x00000FFF0000ULL,
            0x000020004000ULL,
            0x00007F000000ULL,
        };
        for (uint32_t p = 0; p < 4u; ++p) {
            vulkend_gmem.map(kSparseVas[p], 4096u);
            uint32_t init_words[16];
            for (uint32_t k = 0; k < 16u; ++k) {
                init_words[k] = 0x1000u * (p + 1u) + k;
            }
            (void)vulkend_mem_write(mem, 0, kSparseVas[p], init_words, sizeof(init_words));
        }

        // Write shader binary and SPD.
        (void)vulkend_mem_write(mem, 0, code_va, fc.valhall_words.data(), code_bytes);
        uint32_t spd[16] = {};
        spd[0] = 8u | (1u << 4);
        spd[2] = static_cast<uint32_t>(code_va & 0xFFFFFFFFu);
        spd[3] = static_cast<uint32_t>(code_va >> 32);
        (void)vulkend_mem_write(mem, 0, spd_va, spd, sizeof(spd));

        // Build SRDT buffer descriptors from fc.ssbo_snapshots (or default 4 KB SSBO).
        const uint64_t tbl_va = srt_va + 256u;
        const uint32_t num_ssbos = fc.ssbo_snapshots.empty()
                                       ? 1u
                                       : static_cast<uint32_t>(std::min<size_t>(fc.ssbo_snapshots.size(), 4u));
        uint32_t bufs[32] = {};
        if (fc.ssbo_snapshots.empty()) {
            uint32_t seed_buf[64];
            for (uint32_t k = 0; k < 64u; ++k) seed_buf[k] = fc.initial_regs[k % 64u];
            (void)vulkend_mem_write(mem, 0, default_ssbo_va, seed_buf, sizeof(seed_buf));
            bufs[0] = 9u | (1u << 4);
            bufs[1] = 4096u;
            bufs[2] = static_cast<uint32_t>(default_ssbo_va & 0xFFFFFFFFu);
            bufs[3] = static_cast<uint32_t>(default_ssbo_va >> 32);
        } else {
            for (uint32_t s = 0; s < num_ssbos; ++s) {
                uint64_t sva = fc.ssbo_snapshots[s].guest_va;
                if (sva == 0ULL) sva = default_ssbo_va + static_cast<uint64_t>(s) * 0x10000ULL;
                const uint32_t ssz = static_cast<uint32_t>(
                    std::max<size_t>(256u, fc.ssbo_snapshots[s].data.size()));
                vulkend_gmem.map(sva, std::max<size_t>(4096u, ssz));
                if (!fc.ssbo_snapshots[s].data.empty()) {
                    (void)vulkend_mem_write(mem, 0, sva, fc.ssbo_snapshots[s].data.data(),
                                            fc.ssbo_snapshots[s].data.size());
                }
                bufs[s * 8u + 0u] = 9u | (1u << 4);
                bufs[s * 8u + 1u] = ssz;
                bufs[s * 8u + 2u] = static_cast<uint32_t>(sva & 0xFFFFFFFFu);
                bufs[s * 8u + 3u] = static_cast<uint32_t>(sva >> 32);
            }
        }
        (void)vulkend_mem_write(mem, 0, tbl_va, bufs, num_ssbos * 8u * sizeof(uint32_t));

        uint32_t srdt[4] = {};
        srdt[0] = static_cast<uint32_t>(tbl_va & 0xFFFFFFFFu);
        srdt[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (1u << 24);
        srdt[2] = num_ssbos * 32u;
        (void)vulkend_mem_write(mem, 0, srt_va, srdt, sizeof(srdt));

        const uint64_t fau_va = srt_va + 512u;
        uint32_t fau[64] = {};
        if (!fc.fau_words.empty()) {
            const size_t nf = std::min<size_t>(fc.fau_words.size(), 64u);
            std::memcpy(fau, fc.fau_words.data(), nf * sizeof(uint32_t));
        } else {
            std::memcpy(fau, fc.initial_regs.data(), 16u * sizeof(uint32_t));
        }
        (void)vulkend_mem_write(mem, 0, fau_va, fau, sizeof(fau));

        // Reuse the pre-translated SPIR-V binary via vulkend_register_spirv_override
        // to avoid a redundant second valhall2spirv translation inside vulkend.
        const uint64_t code_hash = vulkend_hash_code(fc.valhall_words.data(), code_bytes);
        if (!spv.empty()) {
            (void)vulkend_register_spirv_override(vulkend_dev, code_hash, spv.data(), spv.size());
        }

        // Snapshot initial guest pages so if Lavapipe faults early in flush_batch_locked()
        // we can restore guest memory and execute src/nterp to diff both fault logs.
        const std::map<uint64_t, GuestPage> saved_pages = vulkend_gmem.pages;

        uint32_t regs[96] = {};
        regs[32] = std::max<uint32_t>(1u, fc.wg_count[0]);
        regs[33] = std::max<uint32_t>(1u, fc.wg_count[1]);
        regs[34] = std::max<uint32_t>(1u, fc.wg_count[2]);
        regs[36] = std::max<uint32_t>(1u, fc.wg_size[0]);
        regs[37] = std::max<uint32_t>(1u, fc.wg_size[1]);
        regs[38] = std::max<uint32_t>(1u, fc.wg_size[2]);
        regs[40] = static_cast<uint32_t>(spd_va & 0xFFFFFFFFu);
        regs[41] = static_cast<uint32_t>(spd_va >> 32);
        regs[44] = static_cast<uint32_t>(fau_va & 0xFFFFFFFFu);
        regs[45] = static_cast<uint32_t>(fau_va >> 32);
        regs[46] = static_cast<uint32_t>(srt_va & 0xFFFFFFFFu);
        regs[47] = static_cast<uint32_t>(srt_va >> 32);
        regs[48] = 64u;
        regs[49] = 1u;

        vulkend_stats_t before{};
        vulkend_get_stats(vulkend_dev, &before);
        const int rc = vulkend_exec_cs_compute(vulkend_dev, 0u, 0x04u, regs, 96u);
        vulkend_stats_t after{};
        vulkend_get_stats(vulkend_dev, &after);

        if (after.lockstep_diffs > before.lockstep_diffs) {
            out_detail = "vulkend compute lockstep diff (Lavapipe != nterp)";
            return OracleStatus::DiffMismatch;
        }

        if (rc != 0 || !vulkend_gmem.faults.empty()) {
            // Partition faults captured during vulkend_exec_cs_compute into GPU Set0:B15
            // fault-feedback records vs src/nterp LPAE callback records.
            std::vector<RecordedFault> vk_faults;
            std::vector<RecordedFault> nterp_faults;
            for (const auto &rf : vulkend_gmem.faults) {
                if (rf.detail.find("Fault Feedback SSBO") != std::string::npos) {
                    vk_faults.push_back(rf);
                } else {
                    nterp_faults.push_back(rf);
                }
            }

            // When Lavapipe faulted in flush_batch_locked(), vulkend returned before
            // invoking src/nterp. Restore guest memory and run src/nterp directly so
            // both sides' fault logs can be compared differentially.
            if (!vk_faults.empty() && nterp_faults.empty() &&
                after.lockstep_checks == before.lockstep_checks) {
                vulkend_gmem.pages = saved_pages;
                vulkend_gmem.clear_faults();
                vulkend_mem_invalidate_tlb(mem);

                vulkend_dispatch_ctx_t dctx{};
                dctx.as_nr = 0u;
                dctx.gpu_arch = fc.gpu_arch;
                dctx.wg_count[0] = std::max<uint32_t>(1u, fc.wg_count[0]);
                dctx.wg_count[1] = std::max<uint32_t>(1u, fc.wg_count[1]);
                dctx.wg_count[2] = std::max<uint32_t>(1u, fc.wg_count[2]);
                dctx.wg_size[0] = std::max<uint32_t>(1u, fc.wg_size[0]);
                dctx.wg_size[1] = std::max<uint32_t>(1u, fc.wg_size[1]);
                dctx.wg_size[2] = std::max<uint32_t>(1u, fc.wg_size[2]);
                dctx.code = reinterpret_cast<const uint8_t *>(fc.valhall_words.data());
                dctx.code_bytes = code_bytes;
                dctx.code_hash = code_hash;
                dctx.fau_words = fau;
                dctx.fau_word_count = 64u;
                dctx.srt_va = srt_va;
                dctx.srt_count = 1u;
                dctx.ssbo_count = num_ssbos;
                if (fc.ssbo_snapshots.empty()) {
                    dctx.ssbo_vas[0] = default_ssbo_va;
                    dctx.ssbo_sizes[0] = 4096u;
                } else {
                    for (uint32_t s = 0; s < num_ssbos; ++s) {
                        uint64_t sva = fc.ssbo_snapshots[s].guest_va;
                        if (sva == 0ULL) sva = default_ssbo_va + static_cast<uint64_t>(s) * 0x10000ULL;
                        dctx.ssbo_vas[s] = sva;
                        dctx.ssbo_sizes[s] = static_cast<uint32_t>(
                            std::max<size_t>(256u, fc.ssbo_snapshots[s].data.size()));
                    }
                }
                dctx.mem = mem;

                vulkend_shader_provider_ops_t nterp_ops = nterp::nterp_make_vulkend_provider_ops();
                (void)nterp_ops.execute_direct(&vulkend_nterp_adapter, &dctx);
                nterp_faults = vulkend_gmem.faults;
            }

            if (!vk_faults.empty() || !nterp_faults.empty()) {
                auto fmt_fault = [](const std::vector<RecordedFault> &fl) -> std::string {
                    if (fl.empty()) return "none(count=0)";
                    char buf[160];
                    std::snprintf(buf, sizeof(buf),
                                  "count=%zu kind=%u access=%u va=0x%012llx",
                                  fl.size(),
                                  static_cast<unsigned>(fl[0].kind),
                                  static_cast<unsigned>(fl[0].access),
                                  static_cast<unsigned long long>(fl[0].fault_va & 0x0000FFFFFFFFFFFFULL));
                    return std::string(buf);
                };

                const bool presence_match = (vk_faults.empty() == nterp_faults.empty());
                const bool count_match = (vk_faults.size() == nterp_faults.size());
                bool va_kind_access_match = false;
                if (presence_match && !vk_faults.empty()) {
                    const uint64_t vk_va = vk_faults[0].fault_va & 0x0000FFFFFFFFFFFFULL;
                    const uint64_t nt_va = nterp_faults[0].fault_va & 0x0000FFFFFFFFFFFFULL;
                    va_kind_access_match = (vk_va == nt_va) &&
                                           (vk_faults[0].kind == nterp_faults[0].kind) &&
                                           (vk_faults[0].access == nterp_faults[0].access);
                }

                if (!presence_match || !count_match || !va_kind_access_match) {
                    out_detail = "BDA fault mismatch: vulkan=[" + fmt_fault(vk_faults) +
                                 "] nterp=[" + fmt_fault(nterp_faults) + "]";
                    return OracleStatus::DiffMismatch;
                }
                out_detail = "BDA fault matched: vulkan=[" + fmt_fault(vk_faults) +
                             "] nterp=[" + fmt_fault(nterp_faults) + "]";
                return OracleStatus::Ok;
            }

            out_detail = "vulkend_exec_cs_compute returned error (rc=" + std::to_string(rc) +
                         ", checks=" + std::to_string(after.lockstep_checks - before.lockstep_checks) +
                         ", diffs=" + std::to_string(after.lockstep_diffs - before.lockstep_diffs) +
                         ", faults=" + std::to_string(vulkend_gmem.fault_count) + ")";
            return OracleStatus::ExecError;
        }
        return OracleStatus::Ok;
    }

    OracleStatus exec_vulkend_graphics_lockstep(const FuzzCase &fc,
                                                const std::vector<uint32_t> &vs_spv,
                                                const std::vector<uint32_t> &fs_spv,
                                                std::string &out_detail) {
        std::string err;
        if (!ensure_vulkend_device(fc.gpu_arch, err)) {
            out_detail = err;
            return OracleStatus::ExecError;
        }

        vulkend_gmem.reset();
        struct vulkend_mem *mem = vulkend_device_mem(vulkend_dev);
        vulkend_mem_invalidate_tlb(mem);

        const uint64_t rt_va = 0x100000ULL;
        const uint64_t vb_va = 0x110000ULL;
        const uint64_t ds_va = 0x120000ULL;
        constexpr uint32_t kW = 16u;
        constexpr uint32_t kH = 16u;
        vulkend_gmem.map(rt_va, 64u * 1024u);
        vulkend_gmem.map(vb_va, 4096u);
        if (fc.enable_depth_attachment) {
            vulkend_gmem.map(ds_va, 64u * 1024u);
        }

        // Non-degenerate fullscreen triangle (attr 0 = clip-space position, attr 1 = varying vec4).
        const float verts[24] = {
            -1.0f, -1.0f, 0.25f, 1.0f,   0.80f, 0.20f, 0.40f, 1.00f,
             3.0f, -1.0f, 0.25f, 1.0f,   0.20f, 0.80f, 0.40f, 1.00f,
            -1.0f,  3.0f, 0.25f, 1.0f,   0.40f, 0.20f, 0.80f, 1.00f,
        };
        (void)vulkend_mem_write(mem, 0u, vb_va, verts, sizeof(verts));

        // Pre-populate RT0 with deterministic non-zero base color {64, 128, 64, 255} so
        // LD_TILE + FADD + ST_TILE produces measurable non-base pixels.
        std::vector<uint8_t> init_rt(kW * kH * 4u);
        for (uint32_t p = 0; p < kW * kH; ++p) {
            init_rt[p * 4u + 0u] = 64u;
            init_rt[p * 4u + 1u] = 128u;
            init_rt[p * 4u + 2u] = 64u;
            init_rt[p * 4u + 3u] = 255u;
        }
        (void)vulkend_mem_write(mem, 0u, rt_va, init_rt.data(), init_rt.size());

        // NterpVulkendAdapter::execute_graphics_pass() is a fullscreen fragment-pass
        // reference that rasterizes every pixel in [0..kW)x[0..kH) without running vs_code.
        // For Lane B corpus/mutated VS+FS pairs (whose real or mutated VS may emit a
        // degenerate or offscreen triangle in Lavapipe), fc.valhall_words has already
        // been translated and spirv-val checked by run_case(); pair the translated FS
        // with the canonical pass-through fullscreen VS so Lavapipe and nterp rasterize
        // identical fullscreen coverage.
        std::vector<uint64_t> eff_vs_words;
        std::vector<uint32_t> eff_vs_spv;
        const uint64_t *vs_code_ptr = fc.valhall_words.data();
        size_t vs_code_cnt = fc.valhall_words.size();
        const uint32_t *vs_spv_ptr = vs_spv.data();
        size_t vs_spv_cnt = vs_spv.size();
        if (fc.lane == FuzzLane::LaneB_CorpusMut) {
            auto enc_ld_attr_v4 = [](uint8_t sr_reg, uint32_t attr_idx, uint8_t flow) -> uint64_t {
                return (static_cast<uint64_t>(flow & 0xFu) << 59) |
                       (6ULL << 52) | (6ULL << 48) | (2ULL << 46) |
                       (static_cast<uint64_t>(sr_reg & 0x3Fu) << 40) |
                       (4ULL << 33) | (3ULL << 28) | (2ULL << 24) |
                       (static_cast<uint64_t>(attr_idx & 0xFu) << 20) |
                       (0xC0ULL << 8) | 0xC0ULL;
            };
            eff_vs_words = {
                enc_ld_attr_v4(0u, 0u, 0u),
                enc_ld_attr_v4(4u, 1u, 15u),
            };
            v2s::VhCfgTranslateOptions pv_opts{};
            pv_opts.gpu_arch = fc.gpu_arch;
            pv_opts.stage = v2s::VhShaderStage::Vertex;
            pv_opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
            pv_opts.validate_spirv = false;
            if (v2s::vh_translate_shader_cfg(eff_vs_words.data(), eff_vs_words.size(),
                                             pv_opts, eff_vs_spv, nullptr, nullptr) ==
                v2s::VhCfgStatus::Ok) {
                vs_code_ptr = eff_vs_words.data();
                vs_code_cnt = eff_vs_words.size();
                vs_spv_ptr = eff_vs_spv.data();
                vs_spv_cnt = eff_vs_spv.size();
            }
        }

        const uint64_t vs_hash = vulkend_hash_code(vs_code_ptr, vs_code_cnt * sizeof(uint64_t));
        const uint64_t fs_hash = vulkend_hash_code(fc.secondary_words.data(),
                                                   fc.secondary_words.size() * sizeof(uint64_t));
        if (vulkend_register_spirv_override(vulkend_dev, vs_hash, vs_spv_ptr, vs_spv_cnt) != 0 ||
            vulkend_register_spirv_override(vulkend_dev, fs_hash, fs_spv.data(), fs_spv.size()) != 0) {
            out_detail = "vulkend_register_spirv_override(gfx) failed";
            return OracleStatus::ExecError;
        }

        vulkend_vertex_binding_t vb{};
        vb.binding = 0u;
        vb.guest_va = vb_va;
        vb.size_bytes = sizeof(verts);
        vb.stride = 8u * sizeof(float);
        vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;

        vulkend_vertex_attr_t vattrs[2] = {};
        vattrs[0].location = 0u;
        vattrs[0].binding = 0u;
        vattrs[0].format = VK_FORMAT_R32G32B32A32_SFLOAT;
        vattrs[0].offset = 0u;
        vattrs[1].location = 1u;
        vattrs[1].binding = 0u;
        vattrs[1].format = VK_FORMAT_R32G32B32A32_SFLOAT;
        vattrs[1].offset = 4u * sizeof(float);

        vulkend_graphics_pass_t pass{};
        pass.as_nr = 0u;
        pass.width = kW;
        pass.height = kH;
        pass.sample_count = 1u;
        pass.rt_count = 1u;
        pass.rts[0].mali_format = 187u;  // RGBA8_UNORM
        pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        pass.rts[0].guest_va = rt_va;
        pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
        pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        if (!fc.blend_words.empty()) {
            pass.rts[0].blend_shader_code = reinterpret_cast<const uint8_t *>(fc.blend_words.data());
            pass.rts[0].blend_shader_bytes = fc.blend_words.size() * sizeof(uint64_t);
            pass.rts[0].blend_shader_hash = vulkend_hash_code(
                fc.blend_words.data(), fc.blend_words.size() * sizeof(uint64_t));
        }
        if (fc.enable_depth_attachment) {
            pass.ds.enabled = true;
            pass.ds.mali_format = 76u;  // D32_SFLOAT
            pass.ds.block_format = VULKEND_BLOCK_LINEAR;
            pass.ds.guest_va = ds_va;
            pass.ds.depth_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
            pass.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_STORE;
            pass.ds.clear_depth = 1.0f;
            pass.ds.depth_test_enable = true;
            pass.ds.depth_write_enable = true;
            pass.ds.depth_compare_op = VK_COMPARE_OP_LESS_OR_EQUAL;
        }
        pass.vs_code = reinterpret_cast<const uint8_t *>(vs_code_ptr);
        pass.vs_code_bytes = vs_code_cnt * sizeof(uint64_t);
        pass.vs_code_hash = vs_hash;
        pass.fs_code = reinterpret_cast<const uint8_t *>(fc.secondary_words.data());
        pass.fs_code_bytes = fc.secondary_words.size() * sizeof(uint64_t);
        pass.fs_code_hash = fs_hash;
        if (!fc.fau_words.empty()) {
            pass.vs_fau_words = fc.fau_words.data();
            pass.vs_fau_word_count = static_cast<uint32_t>(fc.fau_words.size());
            pass.fs_fau_words = fc.fau_words.data();
            pass.fs_fau_word_count = static_cast<uint32_t>(fc.fau_words.size());
        }
        pass.vertex_bindings = &vb;
        pass.vertex_binding_count = 1u;
        pass.vertex_attrs = vattrs;
        pass.vertex_attr_count = 2u;
        pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        pass.vertex_count = 3u;
        pass.instance_count = 1u;

        vulkend_stats_t before{};
        vulkend_get_stats(vulkend_dev, &before);
        const int rc = vulkend_exec_graphics(vulkend_dev, &pass);
        vulkend_stats_t after{};
        vulkend_get_stats(vulkend_dev, &after);

        if (after.lockstep_diffs > before.lockstep_diffs) {
            out_detail = "vulkend graphics lockstep diff (Lavapipe != nterp)";
            return OracleStatus::DiffMismatch;
        }
        if (rc != 0) {
            out_detail = "vulkend_exec_graphics returned error";
            return OracleStatus::ExecError;
        }

        std::vector<uint8_t> out_rt(kW * kH * 4u, 0u);
        uint32_t modified_pixels = 0u;
        if (vulkend_mem_read(mem, 0u, rt_va, out_rt.data(), out_rt.size(), VULKEND_ACCESS_READ).ok) {
            for (uint32_t p = 0; p < kW * kH; ++p) {
                if (std::memcmp(&out_rt[p * 4u], &init_rt[p * 4u], 4u) != 0) {
                    ++modified_pixels;
                }
            }
        }
        uint32_t modified_depth_pixels = 0u;
        if (fc.enable_depth_attachment) {
            std::vector<float> out_ds(kW * kH, 1.0f);
            if (vulkend_mem_read(mem, 0u, ds_va, out_ds.data(), out_ds.size() * sizeof(float),
                                 VULKEND_ACCESS_READ)
                    .ok) {
                for (uint32_t p = 0; p < kW * kH; ++p) {
                    if (out_ds[p] != 1.0f) ++modified_depth_pixels;
                }
            }
        }
        out_detail = "gfx_lockstep_ok modified_pixels=" + std::to_string(modified_pixels) +
                     (fc.blend_words.empty() ? "" : " blend=1") +
                     (fc.enable_depth_attachment
                          ? (" depth=D32F modified_depth_pixels=" + std::to_string(modified_depth_pixels))
                          : "");
        return OracleStatus::Ok;
    }

    void shutdown() {
        if (vulkend_dev) {
            vulkend_device_destroy(vulkend_dev);
            vulkend_dev = nullptr;
            vulkend_dev_arch = 0u;
        }
        if (device) {
            if (in_mem) { unmap_mem(device, in_mem); free_mem(device, in_mem, nullptr); }
            if (out_mem) { unmap_mem(device, out_mem); free_mem(device, out_mem, nullptr); }
            if (in_buf) destroy_buf(device, in_buf, nullptr);
            if (out_buf) destroy_buf(device, out_buf, nullptr);
            if (dp) destroy_dp(device, dp, nullptr);
            if (pl) destroy_pl(device, pl, nullptr);
            if (dsl) destroy_dsl(device, dsl, nullptr);
            if (cmd_pool) destroy_cmd_pool(device, cmd_pool, nullptr);
            destroy_dev(device, nullptr);
        }
        if (instance && destroy_inst) destroy_inst(instance, nullptr);
        if (vk_lib) ::dlclose(vk_lib);
        vk_lib = nullptr;
        instance = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
        ready = false;
    }
};

OracleV2s::OracleV2s() : impl_(new Impl()) {}
OracleV2s::~OracleV2s() {
    shutdown();
    delete impl_;
}

bool OracleV2s::init(std::string &out_err) {
    return impl_->init(out_err);
}

void OracleV2s::shutdown() {
    if (impl_) impl_->shutdown();
}

OracleResult OracleV2s::run_case(const FuzzCase &fc, const OracleNterp &nterp) {
    OracleResult res{};

    if (fc.inject_fault == FaultInjection::Sigsegv) {
        volatile int *null_p = nullptr;
        *null_p = 42;
    } else if (fc.inject_fault == FaultInjection::InfiniteLoop) {
        for (;;) {
            ::usleep(10000);
        }
    }

    for (uint64_t raw : fc.valhall_words) {
        nterp::NterpInsn insn{};
        if (nterp::nterp_decode(raw, fc.gpu_arch, &insn) == nterp::NTERP_FAULT_NONE) {
            const uint32_t stage_a = static_cast<uint32_t>((raw >> 24) & 0xFFFFu);
            const uint8_t dw = extract_dest_width(insn.opcode, raw);
            res.coverage.record_valhall_insn(static_cast<uint16_t>(insn.opcode), stage_a, dw);
        }
    }

    sancov_reset_run();

    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = fc.gpu_arch;
    switch (fc.stage) {
        case ShaderStage::Vertex: opts.stage = v2s::VhShaderStage::Vertex; break;
        case ShaderStage::Varying: opts.stage = v2s::VhShaderStage::Vertex; break;
        case ShaderStage::Fragment: opts.stage = v2s::VhShaderStage::Fragment; break;
        case ShaderStage::Pilot: opts.stage = v2s::VhShaderStage::Compute; break;
        case ShaderStage::Blend: opts.stage = v2s::VhShaderStage::Blend; break;
        default: opts.stage = v2s::VhShaderStage::Compute; break;
    }
    opts.abi_mode = (fc.execute_lockstep && fc.exec_path == V2sExecPath::ProbeTest)
                        ? v2s::VhComputeAbiMode::ProbeTest
                        : v2s::VhComputeAbiMode::VulkendReconciled;
    opts.workgroup_size[0] = std::max<uint32_t>(1u, fc.wg_size[0]);
    opts.workgroup_size[1] = std::max<uint32_t>(1u, fc.wg_size[1]);
    opts.workgroup_size[2] = std::max<uint32_t>(1u, fc.wg_size[2]);
    opts.srt_ssbo_count = fc.ssbo_snapshots.empty()
                              ? (fc.exec_path == V2sExecPath::VulkendCompute ? 1u : 0u)
                              : static_cast<uint32_t>(fc.ssbo_snapshots.size());
    opts.enable_bda_xlate_hook = (fc.exec_path == V2sExecPath::VulkendCompute);
    opts.validate_spirv = fc.validate_spirv;

    v2s::VhCfgTranslateStats stats{};
    v2s::VhCfgDiag diag{};
    const auto st = v2s::vh_translate_shader_cfg(
        fc.valhall_words.data(), fc.valhall_words.size(), opts, res.translated_spv, &stats, &diag);

    res.coverage.structurizer_flags |= pack_structurizer_flags(stats);

    if (st != v2s::VhCfgStatus::Ok) {
        res.failing_pc = diag.fault_pc;
        res.failing_opcode = diag.fault_opcode;
        res.detail = diag.message;
        if (res.failing_opcode == 0u && diag.fault_pc / 8u < fc.valhall_words.size()) {
            nterp::NterpInsn insn{};
            if (nterp::nterp_decode(fc.valhall_words[diag.fault_pc / 8u], fc.gpu_arch, &insn) ==
                nterp::NTERP_FAULT_NONE) {
                res.failing_opcode = static_cast<uint16_t>(insn.opcode);
            }
        }
        sancov_capture(res.coverage);
        if (st == v2s::VhCfgStatus::ErrInternal &&
            diag.message.find("spirv-val") != std::string::npos) {
            res.status = OracleStatus::SpirvValFail;
        } else if (st == v2s::VhCfgStatus::ErrInternal) {
            res.status = OracleStatus::TranslateInternalErr;
        } else {
            res.status = OracleStatus::TranslateExpectedReject;
        }
        return res;
    }

    sancov_capture(res.coverage);
    res.coverage.record_spirv_module(res.translated_spv.data(), res.translated_spv.size());

    if (!fc.execute_lockstep) {
        res.status = OracleStatus::Ok;
        return res;
    }

    // VulkendCompute lockstep path (Profile A3 BDA/atomic/barrier, A4 subgroup, Lane B SSBOs).
    if (fc.exec_path == V2sExecPath::VulkendCompute) {
        std::string detail;
        res.status = impl_->exec_vulkend_compute_lockstep(fc, res.translated_spv, detail);
        res.detail = std::move(detail);
        return res;
    }

    // VulkendGraphics lockstep path (Profile A5 paired VS + FS).
    if (fc.exec_path == V2sExecPath::VulkendGraphics && !fc.secondary_words.empty()) {
        v2s::VhCfgTranslateOptions fs_opts{};
        fs_opts.gpu_arch = fc.gpu_arch;
        fs_opts.stage = v2s::VhShaderStage::Fragment;
        fs_opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fs_opts.validate_spirv = fc.validate_spirv;
        if (!fc.blend_words.empty()) {
            fs_opts.secondary_words = fc.blend_words.data();
            fs_opts.secondary_word_count = fc.blend_words.size();
        }
        std::vector<uint32_t> fs_spv;
        v2s::VhCfgTranslateStats fs_stats{};
        v2s::VhCfgDiag fs_diag{};
        const auto fst = v2s::vh_translate_shader_cfg(
            fc.secondary_words.data(), fc.secondary_words.size(), fs_opts, fs_spv, &fs_stats, &fs_diag);
        res.coverage.structurizer_flags |= pack_structurizer_flags(fs_stats);
        if (fst != v2s::VhCfgStatus::Ok) {
            res.failing_pc = fs_diag.fault_pc;
            res.failing_opcode = fs_diag.fault_opcode;
            res.detail = "fs: " + fs_diag.message;
            res.status = (fst == v2s::VhCfgStatus::ErrInternal)
                             ? OracleStatus::TranslateInternalErr
                             : OracleStatus::TranslateExpectedReject;
            return res;
        }
        res.coverage.record_spirv_module(fs_spv.data(), fs_spv.size());
        std::string detail;
        res.status = impl_->exec_vulkend_graphics_lockstep(fc, res.translated_spv, fs_spv, detail);
        res.detail = std::move(detail);
        return res;
    }

    // ProbeTest lockstep path (Profiles A1, A2, A4 register-file differential).
    std::array<uint32_t, 64> nterp_regs{};
    std::string nterp_err;
    if (!nterp.execute_probe(fc, nterp_regs, nterp_err)) {
        res.status = OracleStatus::ExecError;
        res.detail = "nterp: " + nterp_err;
        return res;
    }

    std::array<uint32_t, 64> vk_regs{};
    std::string vk_err;
    if (!impl_->exec_probe_spv(res.translated_spv, fc.initial_regs, fc.fau_words, vk_regs, vk_err)) {
        res.status = OracleStatus::ExecError;
        res.detail = "vulkan: " + vk_err;
        return res;
    }

    auto f16_is_nan = [](uint16_t x) -> bool {
        return ((x & 0x7C00u) == 0x7C00u) && ((x & 0x03FFu) != 0u);
    };

    // Exact IEEE match with NaN canonicalization only (no 1-ULP slack, no +0.0 == -0.0).
    auto fp_exact_nan_canon = [&](uint32_t a, uint32_t b) -> bool {
        if (a == b) return true;
        float fa = 0.0f, fb = 0.0f;
        std::memcpy(&fa, &a, sizeof(float));
        std::memcpy(&fb, &b, sizeof(float));
        if (std::isnan(fa) && std::isnan(fb)) return true;
        const uint16_t a_lo = static_cast<uint16_t>(a & 0xFFFFu);
        const uint16_t b_lo = static_cast<uint16_t>(b & 0xFFFFu);
        const uint16_t a_hi = static_cast<uint16_t>(a >> 16);
        const uint16_t b_hi = static_cast<uint16_t>(b >> 16);
        const bool lo_ok = (a_lo == b_lo) || (f16_is_nan(a_lo) && f16_is_nan(b_lo));
        const bool hi_ok = (a_hi == b_hi) || (f16_is_nan(a_hi) && f16_is_nan(b_hi));
        return lo_ok && hi_ok;
    };

    // Transcendental tolerance: NaN canonicalization + <= 1 ULP bound.
    auto fp_transcendental_1ulp = [&](uint32_t a, uint32_t b) -> bool {
        if (fp_exact_nan_canon(a, b)) return true;
        float fa = 0.0f, fb = 0.0f;
        std::memcpy(&fa, &a, sizeof(float));
        std::memcpy(&fb, &b, sizeof(float));
        if (fa == 0.0f && fb == 0.0f) return true;
        auto f16_1ulp = [&](uint16_t x, uint16_t y) -> bool {
            if (x == y) return true;
            if (f16_is_nan(x) && f16_is_nan(y)) return true;
            if (((x & 0x7FFFu) == 0u) && ((y & 0x7FFFu) == 0u)) return true;
            if ((x & 0x8000u) == (y & 0x8000u)) {
                uint16_t d = (x > y) ? static_cast<uint16_t>(x - y) : static_cast<uint16_t>(y - x);
                if (d <= 1u) return true;
            }
            return false;
        };
        if (f16_1ulp(static_cast<uint16_t>(a & 0xFFFFu), static_cast<uint16_t>(b & 0xFFFFu)) &&
            f16_1ulp(static_cast<uint16_t>(a >> 16), static_cast<uint16_t>(b >> 16))) {
            return true;
        }
        if (std::isfinite(fa) && std::isfinite(fb) && ((a ^ b) & 0x80000000u) == 0u) {
            const uint32_t ulp = (a > b) ? (a - b) : (b - a);
            if (ulp <= 1u) return true;
        }
        return false;
    };

    for (uint32_t r = 0; r < 64u; ++r) {
        bool match = false;
        if (fc.compare_mode == CompareMode::FpExactNanCanon) {
            match = fp_exact_nan_canon(nterp_regs[r], vk_regs[r]);
        } else if (fc.compare_mode == CompareMode::FpNanCanon1Ulp) {
            match = fp_transcendental_1ulp(nterp_regs[r], vk_regs[r]);
        } else {
            match = (nterp_regs[r] == vk_regs[r]);
        }
        if (!match) {
            res.status = OracleStatus::DiffMismatch;
            res.diff_reg = r;
            res.nterp_val = nterp_regs[r];
            res.vulkend_val = vk_regs[r];
            uint32_t matched_spec = 0u;
            uint32_t matched_pc = 0u;
            uint32_t first_spec = 0u;
            for (size_t wi = 0; wi < fc.valhall_words.size(); ++wi) {
                nterp::NterpInsn insn{};
                if (nterp::nterp_decode(fc.valhall_words[wi], fc.gpu_arch, &insn) ==
                    nterp::NTERP_FAULT_NONE) {
                    if (first_spec == 0u) first_spec = insn.opcode;
                    if (insn.dst == r) {
                        matched_spec = insn.opcode;
                        matched_pc = static_cast<uint32_t>(wi * 8u);
                    }
                }
            }
            res.failing_opcode = (matched_spec != 0u) ? matched_spec : first_spec;
            res.failing_pc = matched_pc;
            res.detail = "register mismatch";
            return res;
        }
    }

    res.status = OracleStatus::Ok;
    return res;
}

}  // namespace panthor::fuzzer
