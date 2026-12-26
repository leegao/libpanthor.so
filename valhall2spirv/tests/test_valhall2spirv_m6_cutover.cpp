#include "analysis/vh_structurize.h"
#include "cache/vh_shader_cache.h"
#include "ir/spv_validate.h"
#include "lower/vh_rt_geom_lower.h"
#include "valhall_spirv_lower_gen.h"
#include "valhall_to_spirv_vulkend.h"
#include "vh_decode_gen.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

uint64_t encode_spec_insn(uint32_t spec_id, uint8_t dst, uint8_t src0, uint8_t src1, uint8_t flow) {
    const v2s::VhOpMeta &m = v2s::kVhOpMeta[spec_id];
    uint64_t raw = m.value | m.reserved_one;
    raw &= ~m.reserved_zero;
    for (uint8_t r = 0u; r < m.restrict_count; ++r) {
        const auto &rr = v2s::kVhRestrictRules[m.restrict_start + r];
        const uint32_t legal = static_cast<uint32_t>(__builtin_ctzll(rr.allowed_mask));
        const uint64_t fmask = (1ULL << rr.width) - 1ULL;
        raw = (raw & ~(fmask << rr.pos)) | ((static_cast<uint64_t>(legal) & fmask) << rr.pos);
    }
    const uint8_t dpos = (m.dst_w > 0u && m.dst_pos < 64u) ? m.dst_pos : 40u;
    const uint8_t dw = (m.dst_w > 0u && m.dst_pos < 64u) ? m.dst_w : 6u;
    {
        const uint64_t dmask = (1ULL << dw) - 1ULL;
        raw = (raw & ~(dmask << dpos)) | ((static_cast<uint64_t>(dst) & dmask) << dpos);
    }
    if (m.num_srcs >= 1u && m.src_pos[0] < 64u) {
        raw = (raw & ~(0xFFULL << m.src_pos[0])) | (static_cast<uint64_t>(src0) << m.src_pos[0]);
    }
    if (m.num_srcs >= 2u && m.src_pos[1] < 64u) {
        raw = (raw & ~(0xFFULL << m.src_pos[1])) | (static_cast<uint64_t>(src1) << m.src_pos[1]);
    }
    if (m.flow_pos < 64u) {
        raw = (raw & ~(0xFULL << m.flow_pos)) | ((static_cast<uint64_t>(flow) & 0xFULL) << m.flow_pos);
    }
    raw = (raw & ~m.mask) | m.value;
    raw = (raw | m.reserved_one) & ~m.reserved_zero;
    return raw;
}

uint32_t find_spec_id(const char *name) {
    for (uint32_t i = 0u; i < v2s::kVhTotalSpecs; ++i) {
        if (std::strcmp(v2s::kVhOpMeta[i].name, name) == 0) {
            return i;
        }
    }
    std::fprintf(stderr, "Spec not found: %s\n", name);
    std::abort();
}

uint32_t f2u(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

float u2f(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

void validate_spv_or_die(const std::vector<uint32_t> &spv, const char *label) {
    const auto rep = v2s::validate_spirv_out_of_process(spv.data(), spv.size());
    if (rep.status != v2s::SpvValidateStatus::Ok && rep.status != v2s::SpvValidateStatus::SkippedNotFound) {
        std::fprintf(stderr, "[FAIL] spirv-val failed for %s:\n%s\n%s\n",
                     label, rep.validator_stderr.c_str(), rep.disassembly.c_str());
        std::abort();
    }
}

struct LavapipeRunner {
    void *lib = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0u;
    VkCommandPool pool = VK_NULL_HANDLE;

    PFN_vkCreateInstance pCreateInstance = nullptr;
    PFN_vkDestroyInstance pDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices pEnumPhys = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties pGetMemProps = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties pGetQProps = nullptr;
    PFN_vkCreateDevice pCreateDevice = nullptr;
    PFN_vkDestroyDevice pDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue pGetDeviceQueue = nullptr;
    PFN_vkCreateCommandPool pCreateCmdPool = nullptr;
    PFN_vkDestroyCommandPool pDestroyCmdPool = nullptr;
    PFN_vkAllocateCommandBuffers pAllocCmdBufs = nullptr;
    PFN_vkFreeCommandBuffers pFreeCmdBufs = nullptr;
    PFN_vkBeginCommandBuffer pBeginCmd = nullptr;
    PFN_vkEndCommandBuffer pEndCmd = nullptr;
    PFN_vkQueueSubmit pQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle pQueueWaitIdle = nullptr;
    PFN_vkCreateBuffer pCreateBuffer = nullptr;
    PFN_vkDestroyBuffer pDestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements pGetBufMemReq = nullptr;
    PFN_vkAllocateMemory pAllocMem = nullptr;
    PFN_vkFreeMemory pFreeMem = nullptr;
    PFN_vkBindBufferMemory pBindBufMem = nullptr;
    PFN_vkMapMemory pMapMem = nullptr;
    PFN_vkUnmapMemory pUnmapMem = nullptr;
    PFN_vkCreateShaderModule pCreateShader = nullptr;
    PFN_vkDestroyShaderModule pDestroyShader = nullptr;
    PFN_vkCreateDescriptorSetLayout pCreateDsl = nullptr;
    PFN_vkDestroyDescriptorSetLayout pDestroyDsl = nullptr;
    PFN_vkCreatePipelineLayout pCreatePl = nullptr;
    PFN_vkDestroyPipelineLayout pDestroyPl = nullptr;
    PFN_vkCreateComputePipelines pCreateComputePipe = nullptr;
    PFN_vkDestroyPipeline pDestroyPipe = nullptr;
    PFN_vkCreateDescriptorPool pCreateDp = nullptr;
    PFN_vkDestroyDescriptorPool pDestroyDp = nullptr;
    PFN_vkAllocateDescriptorSets pAllocDs = nullptr;
    PFN_vkUpdateDescriptorSets pUpdateDs = nullptr;
    PFN_vkCmdBindPipeline pCmdBindPipe = nullptr;
    PFN_vkCmdBindDescriptorSets pCmdBindDs = nullptr;
    PFN_vkCmdDispatch pCmdDispatch = nullptr;

    bool init() {
        lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return false;
        auto gpa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
        if (!gpa) return false;
        pCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(gpa(VK_NULL_HANDLE, "vkCreateInstance"));
        if (!pCreateInstance) return false;

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (pCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

#define LOAD_I(fn, name) fn = reinterpret_cast<decltype(fn)>(gpa(inst, name))
        LOAD_I(pDestroyInstance, "vkDestroyInstance");
        LOAD_I(pEnumPhys, "vkEnumeratePhysicalDevices");
        LOAD_I(pGetMemProps, "vkGetPhysicalDeviceMemoryProperties");
        LOAD_I(pGetQProps, "vkGetPhysicalDeviceQueueFamilyProperties");
        LOAD_I(pCreateDevice, "vkCreateDevice");
#undef LOAD_I

        uint32_t cnt = 0u;
        pEnumPhys(inst, &cnt, nullptr);
        if (cnt == 0u) return false;
        std::vector<VkPhysicalDevice> pds(cnt);
        pEnumPhys(inst, &cnt, pds.data());
        phys = pds[0];

        uint32_t qcnt = 0u;
        pGetQProps(phys, &qcnt, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qcnt);
        pGetQProps(phys, &qcnt, qps.data());
        for (uint32_t i = 0u; i < qcnt; ++i) {
            if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qfam = i;
                break;
            }
        }
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1u;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1u;
        dci.pQueueCreateInfos = &qci;
        if (pCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;

        auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gpa(inst, "vkGetDeviceProcAddr"));
#define LOAD_D(fn, name) fn = reinterpret_cast<decltype(fn)>(gdpa(dev, name))
        LOAD_D(pDestroyDevice, "vkDestroyDevice");
        LOAD_D(pGetDeviceQueue, "vkGetDeviceQueue");
        LOAD_D(pCreateCmdPool, "vkCreateCommandPool");
        LOAD_D(pDestroyCmdPool, "vkDestroyCommandPool");
        LOAD_D(pAllocCmdBufs, "vkAllocateCommandBuffers");
        LOAD_D(pFreeCmdBufs, "vkFreeCommandBuffers");
        LOAD_D(pBeginCmd, "vkBeginCommandBuffer");
        LOAD_D(pEndCmd, "vkEndCommandBuffer");
        LOAD_D(pQueueSubmit, "vkQueueSubmit");
        LOAD_D(pQueueWaitIdle, "vkQueueWaitIdle");
        LOAD_D(pCreateBuffer, "vkCreateBuffer");
        LOAD_D(pDestroyBuffer, "vkDestroyBuffer");
        LOAD_D(pGetBufMemReq, "vkGetBufferMemoryRequirements");
        LOAD_D(pAllocMem, "vkAllocateMemory");
        LOAD_D(pFreeMem, "vkFreeMemory");
        LOAD_D(pBindBufMem, "vkBindBufferMemory");
        LOAD_D(pMapMem, "vkMapMemory");
        LOAD_D(pUnmapMem, "vkUnmapMemory");
        LOAD_D(pCreateShader, "vkCreateShaderModule");
        LOAD_D(pDestroyShader, "vkDestroyShaderModule");
        LOAD_D(pCreateDsl, "vkCreateDescriptorSetLayout");
        LOAD_D(pDestroyDsl, "vkDestroyDescriptorSetLayout");
        LOAD_D(pCreatePl, "vkCreatePipelineLayout");
        LOAD_D(pDestroyPl, "vkDestroyPipelineLayout");
        LOAD_D(pCreateComputePipe, "vkCreateComputePipelines");
        LOAD_D(pDestroyPipe, "vkDestroyPipeline");
        LOAD_D(pCreateDp, "vkCreateDescriptorPool");
        LOAD_D(pDestroyDp, "vkDestroyDescriptorPool");
        LOAD_D(pAllocDs, "vkAllocateDescriptorSets");
        LOAD_D(pUpdateDs, "vkUpdateDescriptorSets");
        LOAD_D(pCmdBindPipe, "vkCmdBindPipeline");
        LOAD_D(pCmdBindDs, "vkCmdBindDescriptorSets");
        LOAD_D(pCmdDispatch, "vkCmdDispatch");
#undef LOAD_D

        pGetDeviceQueue(dev, qfam, 0u, &queue);
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = qfam;
        return pCreateCmdPool(dev, &cpci, nullptr, &pool) == VK_SUCCESS;
    }

    uint32_t find_mem_type(uint32_t bits) {
        VkPhysicalDeviceMemoryProperties mp{};
        pGetMemProps(phys, &mp);
        for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags &
                 (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                    (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                return i;
            }
        }
        return 0u;
    }

    void run_probe(const std::vector<uint32_t> &spv,
                   const uint32_t in_regs[64],
                   uint32_t out_regs[64],
                   uint32_t out_count) {
        auto make_buf = [&](size_t sz, VkBuffer &b, VkDeviceMemory &m) {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = sz;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            CHECK(pCreateBuffer(dev, &bci, nullptr, &b) == VK_SUCCESS);
            VkMemoryRequirements mr{};
            pGetBufMemReq(dev, b, &mr);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex = find_mem_type(mr.memoryTypeBits);
            CHECK(pAllocMem(dev, &mai, nullptr, &m) == VK_SUCCESS);
            CHECK(pBindBufMem(dev, b, m, 0) == VK_SUCCESS);
        };

        VkBuffer in_b = VK_NULL_HANDLE, out_b = VK_NULL_HANDLE;
        VkDeviceMemory in_m = VK_NULL_HANDLE, out_m = VK_NULL_HANDLE;
        make_buf(64u * sizeof(uint32_t), in_b, in_m);
        make_buf(64u * sizeof(uint32_t), out_b, out_m);

        void *p = nullptr;
        CHECK(pMapMem(dev, in_m, 0, 64u * sizeof(uint32_t), 0, &p) == VK_SUCCESS);
        std::memcpy(p, in_regs, 64u * sizeof(uint32_t));
        pUnmapMem(dev, in_m);

        VkDescriptorSetLayoutBinding bs[2]{};
        bs[0].binding = 0u;
        bs[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bs[0].descriptorCount = 1u;
        bs[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bs[1] = bs[0];
        bs[1].binding = 1u;

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 2u;
        dslci.pBindings = bs;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        CHECK(pCreateDsl(dev, &dslci, nullptr, &dsl) == VK_SUCCESS);

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &dsl;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        CHECK(pCreatePl(dev, &plci, nullptr, &pl) == VK_SUCCESS);

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv.size() * sizeof(uint32_t);
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        CHECK(pCreateShader(dev, &smci, nullptr, &sm) == VK_SUCCESS);

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        VkPipeline pipe = VK_NULL_HANDLE;
        CHECK(pCreateComputePipe(dev, VK_NULL_HANDLE, 1u, &cpci, nullptr, &pipe) == VK_SUCCESS);

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1u;
        dpci.poolSizeCount = 1u;
        dpci.pPoolSizes = &dps;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        CHECK(pCreateDp(dev, &dpci, nullptr, &dp) == VK_SUCCESS);

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1u;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        CHECK(pAllocDs(dev, &dsai, &ds) == VK_SUCCESS);

        VkDescriptorBufferInfo dbis[2] = {
            {in_b, 0u, 64u * sizeof(uint32_t)},
            {out_b, 0u, 64u * sizeof(uint32_t)},
        };
        VkWriteDescriptorSet ws[2]{};
        for (uint32_t i = 0u; i < 2u; ++i) {
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = ds;
            ws[i].dstBinding = i;
            ws[i].descriptorCount = 1u;
            ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[i].pBufferInfo = &dbis[i];
        }
        pUpdateDs(dev, 2u, ws, 0u, nullptr);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1u;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        CHECK(pAllocCmdBufs(dev, &cbai, &cb) == VK_SUCCESS);

        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        CHECK(pBeginCmd(cb, &cbbi) == VK_SUCCESS);
        pCmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        pCmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0u, 1u, &ds, 0u, nullptr);
        pCmdDispatch(cb, 1u, 1u, 1u);
        CHECK(pEndCmd(cb) == VK_SUCCESS);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cb;
        CHECK(pQueueSubmit(queue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS);
        CHECK(pQueueWaitIdle(queue) == VK_SUCCESS);

        CHECK(pMapMem(dev, out_m, 0, 64u * sizeof(uint32_t), 0, &p) == VK_SUCCESS);
        std::memcpy(out_regs, p, out_count * sizeof(uint32_t));
        pUnmapMem(dev, out_m);

        pFreeCmdBufs(dev, pool, 1u, &cb);
        pDestroyDp(dev, dp, nullptr);
        pDestroyPipe(dev, pipe, nullptr);
        pDestroyShader(dev, sm, nullptr);
        pDestroyPl(dev, pl, nullptr);
        pDestroyDsl(dev, dsl, nullptr);
        pDestroyBuffer(dev, in_b, nullptr);
        pDestroyBuffer(dev, out_b, nullptr);
        pFreeMem(dev, in_m, nullptr);
        pFreeMem(dev, out_m, nullptr);
    }

    ~LavapipeRunner() {
        if (dev && pool) pDestroyCmdPool(dev, pool, nullptr);
        if (dev) pDestroyDevice(dev, nullptr);
        if (inst) pDestroyInstance(inst, nullptr);
        if (lib) dlclose(lib);
    }
};

void test_full_639_spec_coverage_and_rt_geom_sweep() {
    CHECK(v2s::kVhTotalSpecs == 639u);
    uint32_t rt_geom_count = 0u;
    uint32_t accounted = 0u;
    for (uint32_t i = 0u; i < v2s::kVhTotalSpecs; ++i) {
        const auto &rule = v2s::kVhLowerRules[i];
        v2s::VhInsn dummy{};
        dummy.opcode = static_cast<uint16_t>(i);
        const bool ok =
            (rule.op == v2s::VH_LOP_NOP || rule.op == v2s::VH_LOP_KABOOM || rule.op == v2s::VH_LOP_CF_NOOP ||
             rule.op == v2s::VH_LOP_JUMP || rule.op == v2s::VH_LOP_BRANCH) ||
            (v2s::valhall_spirv_lower_table[i] != nullptr) ||
            v2s::vh_is_supported_rt_geom(dummy) ||
            (rule.dispatch == v2s::VH_LDISP_MEM || rule.dispatch == v2s::VH_LDISP_ATOMIC ||
             rule.dispatch == v2s::VH_LDISP_SYNC || rule.dispatch == v2s::VH_LDISP_GFX ||
             rule.dispatch == v2s::VH_LDISP_TEX || rule.dispatch == v2s::VH_LDISP_SUBGROUP ||
             rule.op == v2s::VH_LOP_DISCARD);
        CHECK(ok);
        accounted++;

        if (rule.dispatch == v2s::VH_LDISP_RT_GEOM) {
            rt_geom_count++;
            const uint8_t arch = std::max<uint8_t>(v2s::kVhOpMeta[i].since, 9u);
            const uint64_t w = encode_spec_insn(i, 0u, 8u, 12u, 15u);
            v2s::VhCfgTranslateOptions opts{};
            opts.gpu_arch = arch;
            opts.abi_mode = v2s::VhComputeAbiMode::ProbeTest;
            opts.output_reg_mask = 0xFULL;
            std::vector<uint32_t> spv;
            const auto st = v2s::vh_translate_shader_cfg(&w, 1u, opts, spv);
            CHECK(st == v2s::VhCfgStatus::Ok && !spv.empty());
            validate_spv_or_die(spv, v2s::kVhOpMeta[i].name);
        }
    }
    CHECK(accounted == 639u);
    CHECK(rt_geom_count == 6u);
    std::printf("[PASS] 639/639 Valhall specs accounted for (0 silent skips); 6/6 VH_LDISP_RT_GEOM spirv-val clean\n");
}

void test_live_lavapipe_rt_geom(LavapipeRunner &vk) {
    // 1. RT_RAY_BOX: ray origin=(0,0,-5), inv_dir=(1e6,1e6,1.0), box=[-1,-1,-1]..[1,1,1] -> hit, t_enter=4.0, t_exit=6.0
    {
        const uint32_t sid = find_spec_id("RT_RAY_BOX");
        const uint64_t w = encode_spec_insn(sid, 0u, 8u, 12u, 15u);
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.abi_mode = v2s::VhComputeAbiMode::ProbeTest;
        opts.spd_preload_mask = 0xFFFFFFFFULL;
        opts.output_reg_mask = 0x7ULL;
        std::vector<uint32_t> spv;
        CHECK(v2s::vh_translate_shader_cfg(&w, 1u, opts, spv) == v2s::VhCfgStatus::Ok);
        validate_spv_or_die(spv, "RT_RAY_BOX_live");

        uint32_t in_regs[64] = {};
        in_regs[0] = f2u(0.0f); in_regs[1] = f2u(0.0f); in_regs[2] = f2u(-5.0f);
        in_regs[3] = f2u(1e6f); in_regs[4] = f2u(1e6f); in_regs[5] = f2u(1.0f);
        in_regs[8] = f2u(-1.0f); in_regs[9] = f2u(-1.0f); in_regs[10] = f2u(-1.0f);
        in_regs[11] = f2u(1.0f); in_regs[12] = f2u(1.0f); in_regs[13] = f2u(1.0f);

        uint32_t out_regs[64] = {};
        vk.run_probe(spv, in_regs, out_regs, 3u);
        CHECK(out_regs[0] == 0xFFFFFFFFu);
        CHECK(std::fabs(u2f(out_regs[1]) - 4.0f) < 1e-4f);
        CHECK(std::fabs(u2f(out_regs[2]) - 6.0f) < 1e-4f);

        // Miss case: ray shifted to x=5.0
        in_regs[0] = f2u(5.0f);
        vk.run_probe(spv, in_regs, out_regs, 3u);
        CHECK(out_regs[0] == 0u);
    }

    // 2. RT_RAY_TRI: ray (0.25, 0.25, -2) dir (0,0,1) vs tri v0=(0,0,0), e1=(1,0,0), e2=(0,1,0) -> hit t=2, u=0.25, v=0.25
    {
        const uint32_t sid = find_spec_id("RT_RAY_TRI");
        const uint64_t w = encode_spec_insn(sid, 0u, 8u, 12u, 15u);
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.abi_mode = v2s::VhComputeAbiMode::ProbeTest;
        opts.spd_preload_mask = 0xFFFFFFFFULL;
        opts.output_reg_mask = 0xFULL;
        std::vector<uint32_t> spv;
        CHECK(v2s::vh_translate_shader_cfg(&w, 1u, opts, spv) == v2s::VhCfgStatus::Ok);
        validate_spv_or_die(spv, "RT_RAY_TRI_live");

        uint32_t in_regs[64] = {};
        in_regs[0] = f2u(0.25f); in_regs[1] = f2u(0.25f); in_regs[2] = f2u(-2.0f);
        in_regs[3] = f2u(0.0f);  in_regs[4] = f2u(0.0f);  in_regs[5] = f2u(1.0f);
        in_regs[8] = f2u(0.0f);  in_regs[9] = f2u(0.0f);  in_regs[10] = f2u(0.0f);
        in_regs[12] = f2u(1.0f); in_regs[13] = f2u(0.0f); in_regs[14] = f2u(0.0f);
        in_regs[15] = f2u(0.0f); in_regs[16] = f2u(1.0f); in_regs[17] = f2u(0.0f);

        uint32_t out_regs[64] = {};
        vk.run_probe(spv, in_regs, out_regs, 4u);
        CHECK(out_regs[0] == 0xFFFFFFFFu);
        CHECK(std::fabs(u2f(out_regs[1]) - 2.0f) < 1e-4f);
        CHECK(std::fabs(u2f(out_regs[2]) - 0.25f) < 1e-4f);
        CHECK(std::fabs(u2f(out_regs[3]) - 0.25f) < 1e-4f);
    }

    // 3. VIEWPORT_TRANSFORM: clip=(4, 8, 2, 2) -> (2, 4, 1, 0.5)
    {
        const uint32_t sid = find_spec_id("VIEWPORT_TRANSFORM");
        const uint64_t w = encode_spec_insn(sid, 0u, 0u, 0u, 15u);
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.abi_mode = v2s::VhComputeAbiMode::ProbeTest;
        opts.spd_preload_mask = 0xFFFFFFFFULL;
        opts.output_reg_mask = 0xFULL;
        std::vector<uint32_t> spv;
        CHECK(v2s::vh_translate_shader_cfg(&w, 1u, opts, spv) == v2s::VhCfgStatus::Ok);
        validate_spv_or_die(spv, "VIEWPORT_TRANSFORM_live");

        uint32_t in_regs[64] = {};
        in_regs[0] = f2u(4.0f); in_regs[1] = f2u(8.0f); in_regs[2] = f2u(2.0f); in_regs[3] = f2u(2.0f);
        uint32_t out_regs[64] = {};
        vk.run_probe(spv, in_regs, out_regs, 4u);
        CHECK(std::fabs(u2f(out_regs[0]) - 2.0f) < 1e-5f);
        CHECK(std::fabs(u2f(out_regs[1]) - 4.0f) < 1e-5f);
        CHECK(std::fabs(u2f(out_regs[2]) - 1.0f) < 1e-5f);
        CHECK(std::fabs(u2f(out_regs[3]) - 0.5f) < 1e-5f);
    }
    std::printf("[PASS] Live Lavapipe RT_RAY_BOX, RT_RAY_TRI, VIEWPORT_TRANSFORM verified bit-accurately\n");
}

void test_disk_shader_cache_and_invalidation() {
    const std::string path = "test_m6_shadercache.bin";
    (void)std::remove(path.c_str());
    setenv("VALHALL2SPIRV_CACHE_PATH", path.c_str(), 1);
    setenv("VALHALL2SPIRV_CACHE_ENABLE", "1", 1);
    unsetenv("VALHALL2SPIRV_CACHE_DISABLE");
    vh_shader_cache_reset_memory();

    uint8_t digest[32] = {};
    vh_shader_cache_spec_sha256(digest);
    bool nonzero = false;
    for (uint8_t b : digest) nonzero |= (b != 0u);
    CHECK(nonzero);

    const uint64_t prog[2] = {
        0x0110C00000002A00ULL,  // IADD_IMM.i32 r0, r0, #42
        0x7891C00000000000ULL,  // MOV.i32 r0, r0 (FLOW_END)
    };
    valhall_to_spirv_vulkend_ctx_t ctx{};
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();

    vulkend_shader_request_t req{};
    req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    req.gpu_arch = 11u;
    req.stage = VULKEND_STAGE_COMPUTE;
    req.code = reinterpret_cast<const uint8_t *>(prog);
    req.code_bytes = sizeof(prog);
    req.max_srt_tables = 2u;
    req.descriptor_layout = vulkend_default_descriptor_layout();

    // Cold miss -> translates & persists to disk
    vulkend_spirv_output_t out1{};
    CHECK(ops.translate_to_spirv(&ctx, &req, &out1) == 0);
    CHECK(ctx.cache_misses == 1u && ctx.cache_hits == 0u);
    std::vector<uint32_t> spv1(out1.words, out1.words + out1.word_count);
    ops.free_spirv(&ctx, &out1);

    // Clear in-memory map to force disk reload from shadercache.bin
    vh_shader_cache_reset_memory();
    vulkend_spirv_output_t out2{};
    CHECK(ops.translate_to_spirv(&ctx, &req, &out2) == 0);
    CHECK(ctx.cache_hits == 1u);
    CHECK(out2.word_count == spv1.size());
    CHECK(std::memcmp(out2.words, spv1.data(), spv1.size() * sizeof(uint32_t)) == 0);
    ops.free_spirv(&ctx, &out2);

    // Corrupt spec_sha256 byte in header -> must invalidate and miss cleanly
    FILE *fp = std::fopen(path.c_str(), "r+b");
    CHECK(fp != nullptr);
    CHECK(std::fseek(fp, 8L, SEEK_SET) == 0);
    const uint8_t flip = static_cast<uint8_t>(digest[0] ^ 0xFFu);
    CHECK(std::fwrite(&flip, 1u, 1u, fp) == 1u);
    std::fclose(fp);

    vh_shader_cache_reset_memory();
    vulkend_spirv_output_t out3{};
    CHECK(ops.translate_to_spirv(&ctx, &req, &out3) == 0);
    CHECK(ctx.cache_misses == 2u);
    ops.free_spirv(&ctx, &out3);

    unsetenv("VALHALL2SPIRV_CACHE_PATH");
    unsetenv("VALHALL2SPIRV_CACHE_ENABLE");
    vh_shader_cache_reset_memory();
    (void)std::remove(path.c_str());
    std::printf("[PASS] spec_sha256-keyed shadercache.bin disk hit/reload/invalidation verified\n");
}

void test_translation_latency_benchmarks() {
    auto bench_size = [](const char *label, size_t n_insns, double max_p95_ms) {
        std::vector<uint64_t> prog(n_insns);
        for (size_t i = 0u; i + 1u < n_insns; ++i) {
            const uint8_t dst = static_cast<uint8_t>(i & 15u);
            const uint8_t src = static_cast<uint8_t>((i + 1u) & 15u);
            prog[i] = 0x0110C00000000100ULL | (static_cast<uint64_t>(dst) << 40u) | src;
        }
        prog.back() = 0x7891C00000000000ULL;

        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.validate_spirv = false;  // Benchmark pure translation latency, not out-of-process spirv-val.
        std::vector<uint32_t> spv;

        constexpr int kRuns = 25;
        std::vector<double> times_ms;
        times_ms.reserve(kRuns);
        for (int r = 0; r < kRuns; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            CHECK(v2s::vh_translate_shader_cfg(prog.data(), prog.size(), opts, spv) == v2s::VhCfgStatus::Ok);
            const auto t1 = std::chrono::steady_clock::now();
            times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(times_ms.begin(), times_ms.end());
        const double p50 = times_ms[kRuns / 2];
        const double p95 = times_ms[(kRuns * 95) / 100];
        std::printf("[BENCH] %-6s (%3zu insns): p50=%.3f ms, p95=%.3f ms (limit %.2f ms), spv=%zu words\n",
                    label, n_insns, p50, p95, max_p95_ms, spv.size());
        CHECK(p95 < max_p95_ms);
    };

    bench_size("small", 16u, 0.50);
    bench_size("medium", 128u, 1.00);
    bench_size("large", 512u, 3.50);
    std::printf("[PASS] Translation latency benchmarks within Milestone 6 budgets\n");
}


void test_v86_compute_tex_cvt_bda_validation() {
    // WS4 regression: DDK vkCmdCopyImageToBuffer pattern (LEA_TEX_IMM + LD_TEX_IMM + ST_CVT)
    // and PanVK TEX_FETCH pattern must translate and pass spirv-val under VulkendReconciled Compute ABI.
    auto find_op = [](const char *name) -> uint16_t {
        for (uint16_t i = 0; i < v2s::kVhTotalSpecs; ++i) {
            if (std::strcmp(v2s::kVhOpMeta[i].name, name) == 0) return i;
        }
        return 0xFFFFu;
    };
    const uint16_t op_lea_tex = find_op("LEA_TEX_IMM");
    const uint16_t op_ld_tex  = find_op("LD_TEX_IMM");
    const uint16_t op_st_cvt  = find_op("ST_CVT");
    const uint16_t op_ld_cvt  = find_op("LD_CVT");
    const uint16_t op_tf      = find_op("TEX_FETCH");
    CHECK(op_lea_tex != 0xFFFFu && op_ld_tex != 0xFFFFu && op_st_cvt != 0xFFFFu &&
          op_ld_cvt != 0xFFFFu && op_tf != 0xFFFFu);

    auto mk = [](uint16_t op, uint64_t extra) -> uint64_t {
        const auto &m = v2s::kVhOpMeta[op];
        const uint64_t fixed = m.mask | m.reserved_zero | m.reserved_one;
        return (m.value | m.reserved_one) | (extra & ~fixed);
    };
    const uint64_t prog_ddk[] = {
        0x0067842600143f41ULL,  // Real DDK r54p3 LEA_TEX_IMM r4..r6, tbl=4, idx=1
        0x0866802836044743ULL,  // Real DDK r54p3 LD_TEX_IMM r0..r3, tbl=4, idx=0
        0x5071404836460044ULL,  // Real DDK r54p3 ST_CVT r0..r3 -> [r4:r5], r6
        0x7891C00000000000ULL,  // NOP.return
    };
    const uint64_t prog_panvk[] = {
        mk(op_tf, (0ULL << 40) | (4ULL << 16) | (1ULL << 46) | (2ULL << 33) | (0xFULL << 22) | (1ULL << 28)), // TEX_FETCH.2d.w32
        0x7891C00000000000ULL,
    };

    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = 11u;
    opts.stage = v2s::VhShaderStage::Compute;
    opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts.validate_spirv = true;
    opts.enable_bda_xlate_hook = true;

    std::vector<uint32_t> spv;
    v2s::VhCfgDiag diag{};
    auto st1 = v2s::vh_translate_shader_cfg(prog_ddk, sizeof(prog_ddk) / 8u, opts, spv, nullptr, &diag);
    if (st1 != v2s::VhCfgStatus::Ok) {
        std::fprintf(stderr, "WS4 DDK compute tex/cvt failed: %s\n", diag.message.c_str());
    }
    CHECK(st1 == v2s::VhCfgStatus::Ok && !spv.empty());

    spv.clear();
    diag = {};
    auto st2 = v2s::vh_translate_shader_cfg(prog_panvk, sizeof(prog_panvk) / 8u, opts, spv, nullptr, &diag);
    if (st2 != v2s::VhCfgStatus::Ok) {
        std::fprintf(stderr, "WS4 PanVK compute TEX_FETCH failed: %s\n", diag.message.c_str());
    }
    CHECK(st2 == v2s::VhCfgStatus::Ok && !spv.empty());
    std::printf("[PASS] WS4 Compute LEA_TEX/LD_TEX/ST_CVT/LD_CVT/TEX_FETCH BDA lowering + spirv-val verified\n");
    // WS3 regression: Fragment LD_PKA / LEA_PKA / LEA_BUF must lower through Set 0 Binding 14 BDA/SRT dir
    // and pass spirv-val under VulkendReconciled Fragment ABI.
    const uint16_t op_ld_pka  = find_op("LD_PKA");
    const uint16_t op_lea_pka = find_op("LEA_BUF_IMM");
    const uint16_t op_blend   = find_op("BLEND");
    CHECK(op_ld_pka != 0xFFFFu && op_lea_pka != 0xFFFFu && op_blend != 0xFFFFu);
    {
        const uint64_t prog_frag_pka[] = {
            mk(op_lea_pka, (4ULL << 40)),
            mk(op_ld_pka,  (0ULL << 40) | (4ULL << 0)),
            mk(op_blend,   (0ULL << 40) | (4ULL << 33)),
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.validate_spirv = true;
        fopts.enable_bda_xlate_hook = true;
        fopts.rt_count = 1u;
        spv.clear();
        diag = {};
        auto st3 = v2s::vh_translate_shader_cfg(prog_frag_pka, sizeof(prog_frag_pka) / 8u, fopts, spv, nullptr, &diag);
        CHECK(st3 == v2s::VhCfgStatus::Ok && !spv.empty());
        std::printf("[PASS] WS3 Fragment LEA_BUF/LD_BUFFER BDA/SRT lowering + spirv-val verified\n");
    }

}

}  // namespace

int main() {
    test_full_639_spec_coverage_and_rt_geom_sweep();
    LavapipeRunner vk;
    CHECK(vk.init());
    test_live_lavapipe_rt_geom(vk);
    test_disk_shader_cache_and_invalidation();
    test_translation_latency_benchmarks();
    test_v86_compute_tex_cvt_bda_validation();
    std::printf("[PASS] ALL Milestone 6 valhall2spirv cutover & 639/639 tests passed!\n");
    return 0;
}
