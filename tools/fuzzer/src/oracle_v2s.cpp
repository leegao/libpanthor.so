#include "fuzzer/oracle_runner.h"

#include "analysis/vh_structurize.h"
#include "ir/spv_validate.h"
#include "nterp_decode_gen.h"

#include <vulkan/vulkan.h>

#include <cstring>
#include <dlfcn.h>
#include <cmath>
#include <unistd.h>

namespace panthor::fuzzer {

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

        if (!create_host_ssbo(64u * sizeof(uint32_t), in_buf, in_mem, in_mapped) ||
            !create_host_ssbo(64u * sizeof(uint32_t), out_buf, out_mem, out_mapped)) {
            err = "create_host_ssbo failed";
            return false;
        }

        VkDescriptorBufferInfo in_info{in_buf, 0, 64u * sizeof(uint32_t)};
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

    bool exec_spv(const std::vector<uint32_t> &spv,
                  const std::array<uint32_t, 64> &in_regs,
                  std::array<uint32_t, 64> &out_regs,
                  std::string &err) {
        if (!ready) {
            err = "Vulkan probe runner not initialized";
            return false;
        }
        std::memcpy(in_mapped, in_regs.data(), 64u * sizeof(uint32_t));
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

    void shutdown() {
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
        *this = Impl{};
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
            res.coverage.record_valhall_insn(static_cast<uint16_t>(insn.opcode), stage_a, 0u);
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
    opts.abi_mode = fc.execute_lockstep
                        ? v2s::VhComputeAbiMode::ProbeTest
                        : v2s::VhComputeAbiMode::VulkendReconciled;
    opts.validate_spirv = fc.validate_spirv;

    v2s::VhCfgDiag diag{};
    const auto st = v2s::vh_translate_shader_cfg(
        fc.valhall_words.data(), fc.valhall_words.size(), opts, res.translated_spv, nullptr, &diag);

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

    std::array<uint32_t, 64> nterp_regs{};
    std::string nterp_err;
    if (!nterp.execute_probe(fc, nterp_regs, nterp_err)) {
        res.status = OracleStatus::ExecError;
        res.detail = "nterp: " + nterp_err;
        return res;
    }

    std::array<uint32_t, 64> vk_regs{};
    std::string vk_err;
    if (!impl_->exec_spv(res.translated_spv, fc.initial_regs, vk_regs, vk_err)) {
        res.status = OracleStatus::ExecError;
        res.detail = "vulkan: " + vk_err;
        return res;
    }

    auto fp_regs_match = [](uint32_t a, uint32_t b) -> bool {
        if (a == b) return true;
        float fa = 0.0f, fb = 0.0f;
        std::memcpy(&fa, &a, sizeof(float));
        std::memcpy(&fb, &b, sizeof(float));
        // Canonicalize NaNs: any two NaNs match.
        if (std::isnan(fa) && std::isnan(fb)) return true;
        // Treat +0.0 and -0.0 as equal in FP tolerance mode.
        if (fa == 0.0f && fb == 0.0f) return true;
        // Also check packed v2f16 NaN/zero/1-ULP equivalence when f32 differs.
        auto f16_close = [](uint16_t x, uint16_t y) -> bool {
            if (x == y) return true;
            const bool x_nan = ((x & 0x7C00u) == 0x7C00u) && ((x & 0x03FFu) != 0u);
            const bool y_nan = ((y & 0x7C00u) == 0x7C00u) && ((y & 0x03FFu) != 0u);
            if (x_nan && y_nan) return true;
            if (((x & 0x7FFFu) == 0u) && ((y & 0x7FFFu) == 0u)) return true;
            if ((x & 0x8000u) == (y & 0x8000u)) {
                uint16_t d = (x > y) ? static_cast<uint16_t>(x - y) : static_cast<uint16_t>(y - x);
                if (d <= 1u) return true;
            }
            return false;
        };
        if (f16_close(static_cast<uint16_t>(a & 0xFFFFu), static_cast<uint16_t>(b & 0xFFFFu)) &&
            f16_close(static_cast<uint16_t>(a >> 16), static_cast<uint16_t>(b >> 16))) {
            return true;
        }
        if (std::isfinite(fa) && std::isfinite(fb) && ((a ^ b) & 0x80000000u) == 0u) {
            const uint32_t ulp = (a > b) ? (a - b) : (b - a);
            if (ulp <= 1u) return true;
        }
        return false;
    };

    for (uint32_t r = 0; r < 64u; ++r) {
        const bool match = (fc.compare_mode == CompareMode::FpNanCanon1Ulp)
                               ? fp_regs_match(nterp_regs[r], vk_regs[r])
                               : (nterp_regs[r] == vk_regs[r]);
        if (!match) {
            res.status = OracleStatus::DiffMismatch;
            res.diff_reg = r;
            res.nterp_val = nterp_regs[r];
            res.vulkend_val = vk_regs[r];
            res.detail = "register mismatch";
            return res;
        }
    }

    res.status = OracleStatus::Ok;
    return res;
}

}  // namespace panthor::fuzzer
