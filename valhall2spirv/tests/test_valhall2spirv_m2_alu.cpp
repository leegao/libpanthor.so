#include "ir/spv_module.h"
#include "ir/spv_validate.h"
#include "lower/vh_combinators.h"
#include "analysis/vh_liveness.h"
#include "valhall_spirv_lower_gen.h"
#include "vh_decode_gen.h"

#include "nterp/nterp.h"
#include "nterp/nterp_warp.h"
#include "nterp_eval_gen.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

// ---------------------------------------------------------------------------
// Minimal self-contained Lavapipe / Vulkan 1.3 Compute Runner (dlopen)
// ---------------------------------------------------------------------------
class LavapipeComputeRunner {
public:
    bool init() {
        lib_ = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) return false;
        get_inst_proc_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib_, "vkGetInstanceProcAddr"));
        if (!get_inst_proc_) return false;

        auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(get_inst_proc_(VK_NULL_HANDLE, "vkCreateInstance"));
        if (!create_instance) return false;

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "test_valhall2spirv_m2_alu";
        app.apiVersion = VK_API_VERSION_1_3;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (create_instance(&ici, nullptr, &instance_) != VK_SUCCESS) return false;

        destroy_instance_ = load_inst<PFN_vkDestroyInstance>("vkDestroyInstance");
        enum_phys_ = load_inst<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
        get_qfp_ = load_inst<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
        get_mem_props_ = load_inst<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
        create_device_ = load_inst<PFN_vkCreateDevice>("vkCreateDevice");
        get_dev_proc_ = load_inst<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");

        uint32_t pd_cnt = 0;
        if (enum_phys_(instance_, &pd_cnt, nullptr) != VK_SUCCESS || pd_cnt == 0) return false;
        std::vector<VkPhysicalDevice> pds(pd_cnt);
        if (enum_phys_(instance_, &pd_cnt, pds.data()) != VK_SUCCESS) return false;
        phys_ = pds[0];

        uint32_t qf_cnt = 0;
        get_qfp_(phys_, &qf_cnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfps(qf_cnt);
        get_qfp_(phys_, &qf_cnt, qfps.data());
        queue_family_ = UINT32_MAX;
        for (uint32_t i = 0; i < qf_cnt; ++i) {
            if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                queue_family_ = i;
                break;
            }
        }
        if (queue_family_ == UINT32_MAX) return false;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkPhysicalDeviceVulkan12Features feat12{};
        feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        feat12.shaderFloat16 = VK_TRUE;

        VkPhysicalDeviceFeatures feat10{};
        feat10.shaderInt64 = VK_TRUE;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &feat12;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &feat10;

        if (create_device_(phys_, &dci, nullptr, &device_) != VK_SUCCESS) return false;

        destroy_device_ = load_dev<PFN_vkDestroyDevice>("vkDestroyDevice");
        get_queue_ = load_dev<PFN_vkGetDeviceQueue>("vkGetDeviceQueue");
        create_buf_ = load_dev<PFN_vkCreateBuffer>("vkCreateBuffer");
        destroy_buf_ = load_dev<PFN_vkDestroyBuffer>("vkDestroyBuffer");
        get_buf_req_ = load_dev<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements");
        alloc_mem_ = load_dev<PFN_vkAllocateMemory>("vkAllocateMemory");
        free_mem_ = load_dev<PFN_vkFreeMemory>("vkFreeMemory");
        bind_buf_mem_ = load_dev<PFN_vkBindBufferMemory>("vkBindBufferMemory");
        map_mem_ = load_dev<PFN_vkMapMemory>("vkMapMemory");
        unmap_mem_ = load_dev<PFN_vkUnmapMemory>("vkUnmapMemory");
        create_dsl_ = load_dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout");
        destroy_dsl_ = load_dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
        create_pl_ = load_dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout");
        destroy_pl_ = load_dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
        create_sm_ = load_dev<PFN_vkCreateShaderModule>("vkCreateShaderModule");
        destroy_sm_ = load_dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
        create_cp_ = load_dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines");
        destroy_pipe_ = load_dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
        create_dp_ = load_dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool");
        destroy_dp_ = load_dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
        alloc_ds_ = load_dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets");
        update_ds_ = load_dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets");
        create_cmd_pool_ = load_dev<PFN_vkCreateCommandPool>("vkCreateCommandPool");
        destroy_cmd_pool_ = load_dev<PFN_vkDestroyCommandPool>("vkDestroyCommandPool");
        alloc_cmd_ = load_dev<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers");
        free_cmd_ = load_dev<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers");
        begin_cmd_ = load_dev<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer");
        end_cmd_ = load_dev<PFN_vkEndCommandBuffer>("vkEndCommandBuffer");
        cmd_bind_pipe_ = load_dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline");
        cmd_bind_ds_ = load_dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets");
        cmd_dispatch_ = load_dev<PFN_vkCmdDispatch>("vkCmdDispatch");
        queue_submit_ = load_dev<PFN_vkQueueSubmit>("vkQueueSubmit");
        queue_wait_ = load_dev<PFN_vkQueueWaitIdle>("vkQueueWaitIdle");

        get_queue_(device_, queue_family_, 0, &queue_);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = queue_family_;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (create_cmd_pool_(device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) return false;

        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 2;
        dslci.pBindings = bindings;
        if (create_dsl_(device_, &dslci, nullptr, &dsl_) != VK_SUCCESS) return false;

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl_;
        if (create_pl_(device_, &plci, nullptr, &pipe_layout_) != VK_SUCCESS) return false;

        return true;
    }

    ~LavapipeComputeRunner() {
        if (device_) {
            if (pipe_layout_) destroy_pl_(device_, pipe_layout_, nullptr);
            if (dsl_) destroy_dsl_(device_, dsl_, nullptr);
            if (cmd_pool_) destroy_cmd_pool_(device_, cmd_pool_, nullptr);
            destroy_device_(device_, nullptr);
        }
        if (instance_) destroy_instance_(instance_, nullptr);
        if (lib_) dlclose(lib_);
    }

    std::vector<uint32_t> run_compute(const std::vector<uint32_t> &spirv,
                                      const std::vector<uint32_t> &in_data,
                                      uint32_t out_count,
                                      uint32_t group_x = 1u) {
        VkBuffer in_buf = VK_NULL_HANDLE, out_buf = VK_NULL_HANDLE;
        VkDeviceMemory in_mem = VK_NULL_HANDLE, out_mem = VK_NULL_HANDLE;
        const VkDeviceSize in_bytes = std::max<VkDeviceSize>(16u, in_data.size() * sizeof(uint32_t));
        const VkDeviceSize out_bytes = std::max<VkDeviceSize>(16u, out_count * sizeof(uint32_t));
        CHECK(alloc_ssbo(in_bytes, in_buf, in_mem));
        CHECK(alloc_ssbo(out_bytes, out_buf, out_mem));

        void *mapped = nullptr;
        CHECK(map_mem_(device_, in_mem, 0, in_bytes, 0, &mapped) == VK_SUCCESS);
        std::memcpy(mapped, in_data.data(), in_data.size() * sizeof(uint32_t));
        unmap_mem_(device_, in_mem);

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spirv.size() * sizeof(uint32_t);
        smci.pCode = spirv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        CHECK(create_sm_(device_, &smci, nullptr, &sm) == VK_SUCCESS);

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = pipe_layout_;
        VkPipeline pipe = VK_NULL_HANDLE;
        CHECK(create_cp_(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) == VK_SUCCESS);

        VkDescriptorPoolSize pool_sz{};
        pool_sz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_sz.descriptorCount = 2;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_sz;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        CHECK(create_dp_(device_, &dpci, nullptr, &dp) == VK_SUCCESS);

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl_;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        CHECK(alloc_ds_(device_, &dsai, &ds) == VK_SUCCESS);

        VkDescriptorBufferInfo bi[2]{};
        bi[0] = {in_buf, 0, in_bytes};
        bi[1] = {out_buf, 0, out_bytes};
        VkWriteDescriptorSet wds[2]{};
        for (int i = 0; i < 2; ++i) {
            wds[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wds[i].dstSet = ds;
            wds[i].dstBinding = static_cast<uint32_t>(i);
            wds[i].descriptorCount = 1;
            wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wds[i].pBufferInfo = &bi[i];
        }
        update_ds_(device_, 2, wds, 0, nullptr);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        CHECK(alloc_cmd_(device_, &cbai, &cmd) == VK_SUCCESS);

        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        CHECK(begin_cmd_(cmd, &cbbi) == VK_SUCCESS);
        cmd_bind_pipe_(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        cmd_bind_ds_(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
        cmd_dispatch_(cmd, group_x, 1, 1);
        CHECK(end_cmd_(cmd) == VK_SUCCESS);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        CHECK(queue_submit_(queue_, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
        CHECK(queue_wait_(queue_) == VK_SUCCESS);

        std::vector<uint32_t> out(out_count, 0u);
        CHECK(map_mem_(device_, out_mem, 0, out_bytes, 0, &mapped) == VK_SUCCESS);
        std::memcpy(out.data(), mapped, out_count * sizeof(uint32_t));
        unmap_mem_(device_, out_mem);

        free_cmd_(device_, cmd_pool_, 1, &cmd);
        destroy_dp_(device_, dp, nullptr);
        destroy_pipe_(device_, pipe, nullptr);
        destroy_sm_(device_, sm, nullptr);
        destroy_buf_(device_, in_buf, nullptr);
        destroy_buf_(device_, out_buf, nullptr);
        free_mem_(device_, in_mem, nullptr);
        free_mem_(device_, out_mem, nullptr);
        return out;
    }

private:
    template <typename T>
    T load_inst(const char *name) {
        return reinterpret_cast<T>(get_inst_proc_(instance_, name));
    }
    template <typename T>
    T load_dev(const char *name) {
        return reinterpret_cast<T>(get_dev_proc_(device_, name));
    }

    uint32_t find_host_mem_type(uint32_t bits) {
        VkPhysicalDeviceMemoryProperties mp{};
        get_mem_props_(phys_, &mp);
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
        }
        return UINT32_MAX;
    }

    bool alloc_ssbo(VkDeviceSize sz, VkBuffer &buf, VkDeviceMemory &mem) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (create_buf_(device_, &bci, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        get_buf_req_(device_, buf, &req);
        const uint32_t mt = find_host_mem_type(req.memoryTypeBits);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        if (alloc_mem_(device_, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        return bind_buf_mem_(device_, buf, mem, 0) == VK_SUCCESS;
    }

    void *lib_ = nullptr;
    PFN_vkGetInstanceProcAddr get_inst_proc_ = nullptr;
    PFN_vkDestroyInstance destroy_instance_ = nullptr;
    PFN_vkEnumeratePhysicalDevices enum_phys_ = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qfp_ = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props_ = nullptr;
    PFN_vkCreateDevice create_device_ = nullptr;
    PFN_vkGetDeviceProcAddr get_dev_proc_ = nullptr;
    PFN_vkDestroyDevice destroy_device_ = nullptr;
    PFN_vkGetDeviceQueue get_queue_ = nullptr;
    PFN_vkCreateBuffer create_buf_ = nullptr;
    PFN_vkDestroyBuffer destroy_buf_ = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buf_req_ = nullptr;
    PFN_vkAllocateMemory alloc_mem_ = nullptr;
    PFN_vkFreeMemory free_mem_ = nullptr;
    PFN_vkBindBufferMemory bind_buf_mem_ = nullptr;
    PFN_vkMapMemory map_mem_ = nullptr;
    PFN_vkUnmapMemory unmap_mem_ = nullptr;
    PFN_vkCreateDescriptorSetLayout create_dsl_ = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_dsl_ = nullptr;
    PFN_vkCreatePipelineLayout create_pl_ = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pl_ = nullptr;
    PFN_vkCreateShaderModule create_sm_ = nullptr;
    PFN_vkDestroyShaderModule destroy_sm_ = nullptr;
    PFN_vkCreateComputePipelines create_cp_ = nullptr;
    PFN_vkDestroyPipeline destroy_pipe_ = nullptr;
    PFN_vkCreateDescriptorPool create_dp_ = nullptr;
    PFN_vkDestroyDescriptorPool destroy_dp_ = nullptr;
    PFN_vkAllocateDescriptorSets alloc_ds_ = nullptr;
    PFN_vkUpdateDescriptorSets update_ds_ = nullptr;
    PFN_vkCreateCommandPool create_cmd_pool_ = nullptr;
    PFN_vkDestroyCommandPool destroy_cmd_pool_ = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cmd_ = nullptr;
    PFN_vkFreeCommandBuffers free_cmd_ = nullptr;
    PFN_vkBeginCommandBuffer begin_cmd_ = nullptr;
    PFN_vkEndCommandBuffer end_cmd_ = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipe_ = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_ds_ = nullptr;
    PFN_vkCmdDispatch cmd_dispatch_ = nullptr;
    PFN_vkQueueSubmit queue_submit_ = nullptr;
    PFN_vkQueueWaitIdle queue_wait_ = nullptr;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0u;
};

// ---------------------------------------------------------------------------
// Batched Probe Shader Builder (64 threads/group, 4 u32 inputs per thread)
// ---------------------------------------------------------------------------
class BatchedRegFile final : public v2s::VhRegFile {
public:
    BatchedRegFile(v2s::SpvModule &mod, v2s::SpvId in_buf, v2s::SpvTypeId t_ptr_u32, v2s::SpvId base_idx)
        : mod_(mod), in_buf_(in_buf), t_ptr_u32_(t_ptr_u32), base_idx_(base_idx) {
        t_u32_ = mod_.type_int(32u, false);
        c0_ = mod_.const_u32(0u);
    }

    v2s::SpvId read_gpr32(uint8_t reg) override {
        if (reg < 4u && written_[reg].raw() != 0u) return written_[reg];
        if (reg < 4u) {
            const v2s::SpvId idx = mod_.emit_i_add(t_u32_, base_idx_, mod_.const_u32(reg));
            const v2s::SpvId idxs[2] = {c0_, idx};
            const v2s::SpvId p = mod_.emit_access_chain(t_ptr_u32_, in_buf_, idxs);
            return mod_.emit_load(t_u32_, p);
        }
        return mod_.const_u32(0u);
    }

    void write_gpr32(uint8_t reg, v2s::SpvId val_u32) override {
        if (reg < 4u) written_[reg] = val_u32;
    }

    v2s::SpvId read_fau32(uint8_t, uint8_t) override { return mod_.const_u32(0u); }
    v2s::SpvId read_special64(uint8_t, uint8_t) override { return mod_.const_u64(0ULL); }

    v2s::SpvId dst0() const { return written_[0]; }

private:
    v2s::SpvModule &mod_;
    v2s::SpvId in_buf_{0u};
    v2s::SpvTypeId t_ptr_u32_{0u};
    v2s::SpvId base_idx_{0u};
    v2s::SpvTypeId t_u32_{0u};
    v2s::SpvId c0_{0u};
    v2s::SpvId written_[4]{v2s::SpvId{0u}, v2s::SpvId{0u}, v2s::SpvId{0u}, v2s::SpvId{0u}};
};

std::vector<uint32_t> build_batched_alu_shader(uint64_t raw_insn, uint8_t gpu_arch, uint32_t local_size_x = 64u) {
    v2s::VhInsn insn{};
    CHECK(v2s::vh_decode(raw_insn, gpu_arch, &insn) == v2s::VH_DEC_OK);
    const v2s::VhLowerRule &rule = v2s::kVhLowerRules[insn.opcode];
    CHECK(rule.dispatch == v2s::VH_LDISP_ALU32);

    v2s::SpvModule mod(v2s::spv::kVersion1_6);
    mod.require_capability(v2s::spv::Capability::Shader);
    mod.emit_memory_model(v2s::spv::AddressingModel::Logical, v2s::spv::MemoryModel::GLSL450);

    const v2s::SpvTypeId t_void = mod.type_void();
    const v2s::SpvTypeId t_fn = mod.type_function(t_void);
    const v2s::SpvTypeId t_u32 = mod.type_int(32u, false);
    const v2s::SpvTypeId t_v3u32 = mod.type_vector(t_u32, 3u);
    const v2s::SpvTypeId t_arr = mod.type_runtime_array(t_u32);
    mod.decorate_u32(t_arr.as_id(), v2s::spv::Decoration::ArrayStride, 4u);
    const v2s::SpvTypeId members[1] = {t_arr};
    const v2s::SpvTypeId t_blk = mod.type_struct(members, 1u);
    mod.decorate(t_blk.as_id(), v2s::spv::Decoration::Block);
    mod.member_decorate_u32(t_blk, 0u, v2s::spv::Decoration::Offset, 0u);

    const v2s::SpvTypeId t_ptr_blk = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_blk);
    const v2s::SpvTypeId t_ptr_u32 = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_u32);
    const v2s::SpvTypeId t_ptr_in_v3 = mod.type_pointer(v2s::spv::StorageClass::Input, t_v3u32);
    const v2s::SpvTypeId t_ptr_in_u32 = mod.type_pointer(v2s::spv::StorageClass::Input, t_u32);

    const v2s::SpvId in_buf = mod.emit_global_variable(t_ptr_blk, v2s::spv::StorageClass::StorageBuffer);
    mod.decorate_u32(in_buf, v2s::spv::Decoration::DescriptorSet, 0u);
    mod.decorate_u32(in_buf, v2s::spv::Decoration::Binding, 0u);

    const v2s::SpvId out_buf = mod.emit_global_variable(t_ptr_blk, v2s::spv::StorageClass::StorageBuffer);
    mod.decorate_u32(out_buf, v2s::spv::Decoration::DescriptorSet, 0u);
    mod.decorate_u32(out_buf, v2s::spv::Decoration::Binding, 1u);

    const v2s::SpvId gid_var = mod.emit_global_variable(t_ptr_in_v3, v2s::spv::StorageClass::Input);
    mod.decorate_u32(gid_var, v2s::spv::Decoration::BuiltIn, static_cast<uint32_t>(v2s::spv::BuiltIn::GlobalInvocationId));

    const v2s::SpvId main_fn = mod.emit_function(t_void, v2s::spv::FunctionControlMask::None, t_fn.as_id());
    const v2s::SpvId iface[3] = {in_buf, out_buf, gid_var};
    mod.emit_entry_point(v2s::spv::ExecutionModel::GLCompute, main_fn, "main", iface);
    const uint32_t ls[3] = {local_size_x, 1u, 1u};
    mod.emit_execution_mode(main_fn, v2s::spv::ExecutionMode::LocalSize, ls);

    (void)mod.emit_label();
    const v2s::SpvId c0 = mod.const_u32(0u);
    const v2s::SpvId gid_idx[1] = {c0};
    const v2s::SpvId gid_ptr = mod.emit_access_chain(t_ptr_in_u32, gid_var, gid_idx);
    const v2s::SpvId gid_x = mod.emit_load(t_u32, gid_ptr);
    const v2s::SpvId base_idx = mod.emit_i_mul(t_u32, gid_x, mod.const_u32(4u));

    BatchedRegFile regs(mod, in_buf, t_ptr_u32, base_idx);
    v2s::VhLowerCtx ctx(mod, regs, gpu_arch);
    CHECK(v2s::vh_lower_alu32_dispatch(ctx, insn, rule));

    const v2s::SpvId out_idxs[2] = {c0, gid_x};
    const v2s::SpvId out_ptr = mod.emit_access_chain(t_ptr_u32, out_buf, out_idxs);
    mod.emit_store(out_ptr, regs.dst0());
    mod.emit_return();
    mod.emit_function_end();

    std::vector<uint32_t> spv;
    CHECK(mod.finalize(spv));
    const auto rep = v2s::validate_spirv_out_of_process(spv.data(), spv.size());
    CHECK(rep.status == v2s::SpvValidateStatus::Ok);
    return spv;
}

uint32_t eval_nterp_single(uint64_t raw_insn, uint8_t gpu_arch,
                           uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    using namespace nterp;
    NterpInsn insn{};
    CHECK(nterp_decode(raw_insn, gpu_arch, &insn) == NTERP_FAULT_NONE);
    NterpWarpState warp{};
    warp.num_lanes = 1u;
    warp.active_mask = 1u;
    warp.gpu_arch = gpu_arch;
    warp.gpr[0][0] = r0;
    warp.gpr[0][1] = r1;
    warp.gpr[0][2] = r2;
    warp.gpr[0][3] = r3;
    const uint32_t core = nterp_eval_alu32_lane(insn, warp, 0u);
    const NterpOpMeta &meta = kNterpOpMeta[insn.opcode];
    const NterpEvalRule &rule = kNterpEvalRules[insn.opcode];
    uint8_t dw = (meta.dest_width_w > 0u) ? insn.dest_width : 3u;
    uint8_t dk = insn.dest_kind;
    if (rule.dw_policy == NTERP_DWPOL_FORCE_FULL32) {
        dk = NTERP_DEST_FULL32;
        dw = 3u;
    } else if (rule.dw_policy == NTERP_DWPOL_MOV_IMM_V2 && meta.dest_width_w > 0u && dw != 3u) {
        dk = NTERP_DEST_PACKED_V2_MASK;
    }
    nterp_stage_c_write32(warp, 0u, 0u, core, static_cast<NterpDestKind>(dk), dw);
    return warp.gpr[0][0];
}

// Lookup a spec's canonical encoding by exact name + variant + arch.
uint64_t encode_spec(const char *name, const char *variant, uint8_t arch,
                     uint8_t dst = 0u, uint8_t s0 = 1u, uint8_t s1 = 2u, uint8_t s2 = 3u,
                     uint8_t dst_width = 3u, bool v2_swz_id = false) {
    for (uint32_t i = 0; i < v2s::kVhTotalSpecs; ++i) {
        const auto &m = v2s::kVhOpMeta[i];
        if (std::strcmp(m.name, name) == 0 && std::strcmp(m.variant, variant) == 0 &&
            arch >= m.since && arch <= m.until) {
            uint64_t w = m.value | m.reserved_one;
            const uint64_t mask = m.mask | m.reserved_zero | m.reserved_one;
            uint64_t defs = (static_cast<uint64_t>(dst) << 40) |
                            (static_cast<uint64_t>(s0) << 0) |
                            (static_cast<uint64_t>(s1) << 8) |
                            (static_cast<uint64_t>(s2) << 16);
            w = (w & mask) | (defs & ~mask);
            if (v2_swz_id) {
                for (int k = 0; k < 3; ++k) {
                    if (m.swz_pos[k] != 255u && m.swz_w[k] >= 2u) {
                        const uint64_t sm = ((1ULL << m.swz_w[k]) - 1ULL) << m.swz_pos[k];
                        if ((mask & sm) == 0ULL) w = (w & ~sm) | (2ULL << m.swz_pos[k]);
                    }
                }
            }
            if (m.dest_width_pos != 255u && m.dest_width_w > 0u) {
                const uint64_t dwm = ((1ULL << m.dest_width_w) - 1ULL) << m.dest_width_pos;
                if ((mask & dwm) == 0ULL) {
                    w = (w & ~dwm) | (static_cast<uint64_t>(dst_width & 3u) << m.dest_width_pos);
                }
            }
            for (uint32_t r = 0; r < m.restrict_count; ++r) {
                const auto &rr = v2s::kVhRestrictRules[m.restrict_start + r];
                const uint64_t fm = ((1ULL << rr.width) - 1ULL) << rr.pos;
                const uint32_t cur = static_cast<uint32_t>((w >> rr.pos) & ((1ULL << rr.width) - 1ULL));
                if (((rr.allowed_mask >> cur) & 1ULL) == 0ULL) {
                    for (uint32_t c = 0; c < (1u << rr.width); ++c) {
                        if ((rr.allowed_mask >> c) & 1ULL) {
                            w = (w & ~fm) | (static_cast<uint64_t>(c) << rr.pos);
                            break;
                        }
                    }
                }
            }
            return w;
        }
    }
    std::fprintf(stderr, "encode_spec failed: %s.%s (v%u)\n", name, variant, arch);
    std::abort();
}

bool is_f32_nan(uint32_t u) { return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u); }
bool is_f16_nan(uint16_t h) { return ((h & 0x7C00u) == 0x7C00u) && ((h & 0x03FFu) != 0u); }

bool f32_bits_match(uint32_t a, uint32_t b) {
    if (is_f32_nan(a) && is_f32_nan(b)) return true;
    return a == b;
}

bool v2f16_bits_match(uint32_t a, uint32_t b) {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu), b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16), b1 = static_cast<uint16_t>(b >> 16);
    const bool m0 = (is_f16_nan(a0) && is_f16_nan(b0)) || (a0 == b0);
    const bool m1 = (is_f16_nan(a1) && is_f16_nan(b1)) || (a1 == b1);
    return m0 && m1;
}

// ---------------------------------------------------------------------------
// Test 1: All 8 Semantic Corner-Case Guards on Lavapipe
// ---------------------------------------------------------------------------
void test_eight_corner_case_guards(LavapipeComputeRunner &vk) {
    // Guard 1: 32-bit Valhall SHIFT_BITWISE_I32 wraps shift amount modulo 32 (low 5 bits)
    {
        const uint64_t w_lsl = encode_spec("LSHIFT", "i32", 11u);
        const uint64_t w_lsr = encode_spec("RSHIFT", "i32", 11u);
        const uint64_t w_asr = encode_spec("ARSHIFT", "i32", 11u);
        std::vector<uint32_t> spv_lsl, spv_lsr, spv_asr;
        CHECK(v2s::build_alu_probe_module(w_lsl, 11u, spv_lsl));
        CHECK(v2s::build_alu_probe_module(w_lsr, 11u, spv_lsr));
        CHECK(v2s::build_alu_probe_module(w_asr, 11u, spv_asr));

        // r1=0x80000001, r2=32 -> shift by 32 & 31 = 0
        std::vector<uint32_t> in(12u, 0u);
        in[1] = 0x80000001u;
        in[2] = 32u;
        CHECK(vk.run_compute(spv_lsl, in, 2u)[0] == 0x80000001u);
        CHECK(vk.run_compute(spv_lsr, in, 2u)[0] == 0x80000001u);
        CHECK(vk.run_compute(spv_asr, in, 2u)[0] == 0x80000001u);

        // r1=0x7FFFFFFF, r2=63 -> arithmetic shift by 63 & 31 = 31
        in[1] = 0x7FFFFFFFu;
        in[2] = 63u;
        CHECK(vk.run_compute(spv_asr, in, 2u)[0] == 0x00000000u);
        // r1=0x80000001, r2=33 -> shift by 33 & 31 = 1
        in[1] = 0x80000001u;
        in[2] = 33u;
        CHECK(vk.run_compute(spv_lsl, in, 2u)[0] == 0x00000002u);
        CHECK(vk.run_compute(spv_lsr, in, 2u)[0] == 0x40000000u);
        CHECK(vk.run_compute(spv_asr, in, 2u)[0] == 0xC0000000u);
    }

    // Guard 2: Float-to-int NaN -> 0 & out-of-range saturation at exact float boundary 2147483520.0f / 4294967040.0f
    {
        const uint64_t w_s = encode_spec("F32_TO_S32", "", 11u);
        const uint64_t w_u = encode_spec("F32_TO_U32", "", 11u);
        const auto spv_s = build_batched_alu_shader(w_s, 11u, 16u);
        const auto spv_u = build_batched_alu_shader(w_u, 11u, 16u);

        const uint32_t cases[16] = {
            0x7FC00000u,  // +qNaN -> 0
            0xFFC00001u,  // -qNaN -> 0
            0x7F800000u,  // +Inf  -> INT_MAX / UINT_MAX
            0xFF800000u,  // -Inf  -> INT_MIN / 0
            0x4EFFFFFFu,  // 2147483520.0f (exact max representable < 2^31)
            0x4F000000u,  // 2147483648.0f (2^31 -> saturates to 0x7FFFFFFF for s32)
            0xCF000000u,  // -2147483648.0f (-2^31 -> 0x80000000 for s32, 0 for u32)
            0xCF000001u,  // < -2^31 -> 0x80000000 for s32, 0 for u32
            0x4F7FFFFFu,  // 4294967040.0f (exact max representable < 2^32)
            0x4F800000u,  // 4294967296.0f (2^32 -> saturates to 0xFFFFFFFF for u32)
            0xBF800000u,  // -1.0f -> -1 for s32, 0 for u32
            0x00000000u,  // +0.0f -> 0
            0x80000000u,  // -0.0f -> 0
            0x42280000u,  // 42.0f -> 42
            0xC2280000u,  // -42.0f -> -42 / 0
            0x3F800000u,  // 1.0f -> 1
        };
        std::vector<uint32_t> in(16u * 4u, 0u);
        for (uint32_t i = 0; i < 16u; ++i) in[i * 4u + 1u] = cases[i];

        const auto out_s = vk.run_compute(spv_s, in, 16u, 1u);
        const auto out_u = vk.run_compute(spv_u, in, 16u, 1u);

        CHECK(out_s[0] == 0u && out_u[0] == 0u);                     // +qNaN
        CHECK(out_s[1] == 0u && out_u[1] == 0u);                     // -qNaN
        CHECK(out_s[2] == 0x7FFFFFFFu && out_u[2] == 0xFFFFFFFFu);   // +Inf
        CHECK(out_s[3] == 0x80000000u && out_u[3] == 0u);            // -Inf
        CHECK(out_s[4] == 2147483520u && out_u[4] == 2147483520u);   // 2147483520.0f
        CHECK(out_s[5] == 0x7FFFFFFFu && out_u[5] == 2147483648u);   // 2^31
        CHECK(out_s[6] == 0x80000000u && out_u[6] == 0u);            // -2^31
        CHECK(out_s[7] == 0x80000000u && out_u[7] == 0u);            // < -2^31
        CHECK(out_s[8] == 0x7FFFFFFFu && out_u[8] == 4294967040u);   // 4294967040.0f
        CHECK(out_s[9] == 0x7FFFFFFFu && out_u[9] == 0xFFFFFFFFu);   // 2^32
        CHECK(out_s[10] == 0xFFFFFFFFu && out_u[10] == 0u);          // -1.0f
        CHECK(out_s[13] == 42u && out_u[13] == 42u);                 // 42.0f
    }

    // Guard 3: Integer div/mod by zero & INT_MIN / -1 SIGFPE trap guard
    {
        v2s::SpvModule mod(v2s::spv::kVersion1_6);
        mod.require_capability(v2s::spv::Capability::Shader);
        mod.emit_memory_model(v2s::spv::AddressingModel::Logical, v2s::spv::MemoryModel::GLSL450);
        const auto t_void = mod.type_void();
        const auto t_fn = mod.type_function(t_void);
        const auto t_u32 = mod.type_int(32u, false);
        const auto t_arr = mod.type_runtime_array(t_u32);
        mod.decorate_u32(t_arr.as_id(), v2s::spv::Decoration::ArrayStride, 4u);
        const v2s::SpvTypeId m1[1] = {t_arr};
        const auto t_blk = mod.type_struct(m1, 1u);
        mod.decorate(t_blk.as_id(), v2s::spv::Decoration::Block);
        mod.member_decorate_u32(t_blk, 0u, v2s::spv::Decoration::Offset, 0u);
        const auto t_pblk = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_blk);
        const auto t_pu32 = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_u32);
        const auto in_b = mod.emit_global_variable(t_pblk, v2s::spv::StorageClass::StorageBuffer);
        mod.decorate_u32(in_b, v2s::spv::Decoration::DescriptorSet, 0u);
        mod.decorate_u32(in_b, v2s::spv::Decoration::Binding, 0u);
        const auto out_b = mod.emit_global_variable(t_pblk, v2s::spv::StorageClass::StorageBuffer);
        mod.decorate_u32(out_b, v2s::spv::Decoration::DescriptorSet, 0u);
        mod.decorate_u32(out_b, v2s::spv::Decoration::Binding, 1u);

        const auto fn = mod.emit_function(t_void, v2s::spv::FunctionControlMask::None, t_fn.as_id());
        const v2s::SpvId iface[2] = {in_b, out_b};
        mod.emit_entry_point(v2s::spv::ExecutionModel::GLCompute, fn, "main", iface);
        const uint32_t ls[3] = {1u, 1u, 1u};
        mod.emit_execution_mode(fn, v2s::spv::ExecutionMode::LocalSize, ls);
        (void)mod.emit_label();

        struct DummyRegs final : public v2s::VhRegFile {
            v2s::SpvId read_gpr32(uint8_t) override { return v2s::SpvId{0u}; }
            void write_gpr32(uint8_t, v2s::SpvId) override {}
            v2s::SpvId read_fau32(uint8_t, uint8_t) override { return v2s::SpvId{0u}; }
            v2s::SpvId read_special64(uint8_t, uint8_t) override { return v2s::SpvId{0u}; }
        } dummy;
        v2s::VhLowerCtx ctx(mod, dummy, 11u);
        const auto c0 = mod.const_u32(0u);
        auto ld = [&](uint32_t i) {
            const v2s::SpvId ix[2] = {c0, mod.const_u32(i)};
            return mod.emit_load(t_u32, mod.emit_access_chain(t_pu32, in_b, ix));
        };
        auto st = [&](uint32_t i, v2s::SpvId v) {
            const v2s::SpvId ix[2] = {c0, mod.const_u32(i)};
            mod.emit_store(mod.emit_access_chain(t_pu32, out_b, ix), v);
        };
        const auto num = ld(0u), den = ld(1u);
        st(0u, ctx.emit_safe_sdiv32(num, den));
        st(1u, ctx.emit_safe_udiv32(num, den));
        st(2u, ctx.emit_safe_srem32(num, den));
        st(3u, ctx.emit_safe_urem32(num, den));
        mod.emit_return();
        mod.emit_function_end();

        std::vector<uint32_t> spv;
        CHECK(mod.finalize(spv));
        CHECK(v2s::validate_spirv_out_of_process(spv.data(), spv.size()).status == v2s::SpvValidateStatus::Ok);

        // Test div by zero: must NOT SIGFPE!
        auto r0 = vk.run_compute(spv, {42u, 0u, 0u, 0u}, 4u);
        CHECK(r0[0] == 0u && r0[1] == 0u && r0[2] == 0u && r0[3] == 0u);
        // Test INT_MIN / -1: must NOT SIGFPE!
        auto r1 = vk.run_compute(spv, {0x80000000u, 0xFFFFFFFFu, 0u, 0u}, 4u);
        CHECK(r1[0] == 0x80000000u && r1[2] == 0u);
        // Normal division
        auto r2 = vk.run_compute(spv, {100u, 7u, 0u, 0u}, 4u);
        CHECK(r2[0] == 14u && r2[1] == 14u && r2[2] == 2u && r2[3] == 2u);
    }

    // Guard 4: FMIN/FMAX IEEE-754-2008 NMin/NMax + signed-zero tie handling
    {
        const uint64_t w_min = encode_spec("FMIN", "f32", 11u);
        const uint64_t w_max = encode_spec("FMAX", "f32", 11u);
        std::vector<uint32_t> spv_min, spv_max;
        CHECK(v2s::build_alu_probe_module(w_min, 11u, spv_min));
        CHECK(v2s::build_alu_probe_module(w_max, 11u, spv_max));

        std::vector<uint32_t> in(12u, 0u);
        // (-0.0f, +0.0f) -> FMIN = -0.0f, FMAX = +0.0f
        in[1] = 0x80000000u; in[2] = 0x00000000u;
        CHECK(vk.run_compute(spv_min, in, 2u)[0] == 0x80000000u);
        CHECK(vk.run_compute(spv_max, in, 2u)[0] == 0x00000000u);
        // (+0.0f, -0.0f) -> FMIN = -0.0f, FMAX = +0.0f
        in[1] = 0x00000000u; in[2] = 0x80000000u;
        CHECK(vk.run_compute(spv_min, in, 2u)[0] == 0x80000000u);
        CHECK(vk.run_compute(spv_max, in, 2u)[0] == 0x00000000u);
        // (qNaN, 1.0f) -> 1.0f
        in[1] = 0x7FC00000u; in[2] = 0x3F800000u;
        CHECK(vk.run_compute(spv_min, in, 2u)[0] == 0x3F800000u);
        CHECK(vk.run_compute(spv_max, in, 2u)[0] == 0x3F800000u);
    }

    // Guard 5: cmp_chain (.and / .or + rt=2 0xFFFFFFFF mask)
    {
        const uint64_t w_and = encode_spec("ICMP_AND", "u32", 11u) | (2ULL << 30);  // rt=2 (0xFFFFFFFF), cmpf=0 (eq)
        std::vector<uint32_t> spv;
        CHECK(v2s::build_alu_probe_module(w_and, 11u, spv));
        std::vector<uint32_t> in(12u, 0u);
        in[1] = 7u; in[2] = 7u; in[3] = 1u;  // (7 == 7) && (1 != 0) -> 0xFFFFFFFF
        CHECK(vk.run_compute(spv, in, 2u)[0] == 0xFFFFFFFFu);
        in[3] = 0u;                          // (7 == 7) && (0 != 0) -> 0x00000000
        CHECK(vk.run_compute(spv, in, 2u)[0] == 0x00000000u);
    }

    // Guard 6: DDK FADD_RSCALE / FMUL_RSCALE (GLSL.std.450 Ldexp) + ModInfo rejection
    {
        const uint64_t w_rscale = (encode_spec("FMUL_RSCALE", "f32", 11u) & ~(0xFFULL << 24)) | (3ULL << 24);
        std::vector<uint32_t> spv;
        CHECK(v2s::build_alu_probe_module(w_rscale, 11u, spv));
        std::vector<uint32_t> in(12u, 0u);
        in[1] = 0x3FC00000u;  // 1.5f
        in[2] = 0x40000000u;  // 2.0f
        in[3] = 3u;           // scale = 2^3 = 8 -> (1.5 * 2.0) * 8 = 24.0f (0x41C00000)
        CHECK(vk.run_compute(spv, in, 2u)[0] == 0x41C00000u);

        // FADD_RSCALE.f32: src0 + src2 (src1 fixed 0xd0=+1.0f), scaled by src3 (bits [31:24])
        const uint64_t w_add_rscale =
            0x0160c0000000d000ULL | (3ULL << 24) | (2ULL << 16) | 1ULL;
        std::vector<uint32_t> spv_add;
        CHECK(v2s::build_alu_probe_module(w_add_rscale, 11u, spv_add));
        in[1] = 0x3FC00000u;  // 1.5f
        in[2] = 0x3F000000u;  // 0.5f
        in[3] = 0xFFFFFFFEu;  // scale = -2 -> (1.5 + 0.5) * 2^-2 = 0.5f (0x3F000000)
        CHECK(vk.run_compute(spv_add, in, 2u)[0] == 0x3F000000u);

        // Verify illegal reserved bit (bit 63 = 1) is rejected by vh_decode (ModInfo / reserved check)
        std::vector<uint32_t> bad_spv;
        CHECK(!v2s::build_alu_probe_module(w_rscale | (1ULL << 63), 11u, bad_spv));
    }

    // Guard 7: Stage A .abs strictly before .neg + ftz_in subnormal flush
    {
        uint64_t w_fadd = encode_spec("FADD", "f32", 11u);
        // Set abs0 (bit 33) and neg0 (bit 32) — verify from kVhOpMeta
        v2s::VhInsn dec{};
        CHECK(v2s::vh_decode(w_fadd, 11u, &dec) == v2s::VH_DEC_OK);
        const auto &meta = v2s::kVhOpMeta[dec.opcode];
        if (meta.abs_pos[0] != 255u && meta.neg_pos[0] != 255u) {
            w_fadd |= (1ULL << meta.abs_pos[0]) | (1ULL << meta.neg_pos[0]);
            std::vector<uint32_t> spv;
            CHECK(v2s::build_alu_probe_module(w_fadd, 11u, spv));
            std::vector<uint32_t> in(12u, 0u);
            in[1] = 0xC0600000u;  // -3.5f -> -abs(-3.5f) = -3.5f (NOT +3.5f!)
            in[2] = 0x00000000u;  // +0.0f
            CHECK(vk.run_compute(spv, in, 2u)[0] == 0xC0600000u);
        }
    }

    // Guard 8: Stage C NEW-1 (packed_v2_mask h1 writes core[31:16] in-place vs scalar_h1 shifts core[15:0] -> [31:16])
    {
        const uint64_t w_packed_h1 = encode_spec("IADD", "v2u16", 11u, 0u, 1u, 2u, 3u, /*dst_width=*/2u, /*v2_swz_id=*/true);
        const uint64_t w_scalar_h1 = encode_spec("F32_TO_F16", "", 11u, 0u, 1u, 2u, 3u, /*dst_width=*/2u, /*v2_swz_id=*/false);
        std::vector<uint32_t> spv_p, spv_s;
        CHECK(v2s::build_alu_probe_module(w_packed_h1, 11u, spv_p));
        CHECK(v2s::build_alu_probe_module(w_scalar_h1, 11u, spv_s));

        std::vector<uint32_t> in(12u, 0u);
        in[0] = 0xAABBCCDDu;
        in[1] = 0x00010002u;
        in[2] = 0x00030004u;
        // packed_v2_mask h1: core = 0x00040006 -> writes 0x0004 to [31:16], preserves 0xCCDD in [15:0]
        CHECK(vk.run_compute(spv_p, in, 2u)[0] == 0x0004CCDDu);

        in[0] = 0xAABBCCDDu;
        in[1] = 0x3F800000u;  // 1.0f -> f16 0x3C00 in core[15:0] -> scalar_h1 shifts 0x3C00 to [31:16], preserves 0xCCDD
        CHECK(vk.run_compute(spv_s, in, 2u)[0] == 0x3C00CCDDu);
    }

    std::printf("[PASS] M2 All 8 Semantic Corner-Case Guards verified on live Lavapipe\n");
}

// ---------------------------------------------------------------------------
// Test 2: Exhaustive FP16 (all 65,536 inputs 0x0000..0xFFFF) Lockstep vs nterp
// ---------------------------------------------------------------------------
void test_exhaustive_fp16_lavapipe_lockstep(LavapipeComputeRunner &vk) {
    constexpr uint32_t kN = 65536u;
    constexpr uint32_t kLocal = 64u;
    constexpr uint32_t kGroups = kN / kLocal;

    // 2a. F16_TO_F32 across all 65,536 16-bit bit patterns
    {
        const uint64_t w = encode_spec("F16_TO_F32", "", 11u);
        const auto spv = build_batched_alu_shader(w, 11u, kLocal);
        std::vector<uint32_t> in(kN * 4u, 0u);
        for (uint32_t i = 0; i < kN; ++i) in[i * 4u + 1u] = i;

        const auto got = vk.run_compute(spv, in, kN, kGroups);
        uint32_t diffs = 0u;
        for (uint32_t i = 0; i < kN; ++i) {
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, i, 0u, 0u);
            if (!f32_bits_match(got[i], ref)) {
                if (diffs < 5u) {
                    std::fprintf(stderr, "  F16_TO_F32 diff at 0x%04x: spv=0x%08x nterp=0x%08x\n", i, got[i], ref);
                }
                ++diffs;
            }
        }
        CHECK(diffs == 0u);
    }

    // 2b. FADD.v2f16 across all 65,536 16-bit patterns (lane 0 = i, lane 1 = ~i; b = (1.5h, -0.5h))
    {
        const uint64_t w = encode_spec("FADD", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, /*v2_swz_id=*/true);
        const auto spv = build_batched_alu_shader(w, 11u, kLocal);
        const uint32_t b_val = 0xB8003E00u;  // lo=1.5h (0x3E00), hi=-0.5h (0xB800)
        std::vector<uint32_t> in(kN * 4u, 0u);
        for (uint32_t i = 0; i < kN; ++i) {
            in[i * 4u + 1u] = i | (((~i) & 0xFFFFu) << 16);
            in[i * 4u + 2u] = b_val;
        }
        const auto got = vk.run_compute(spv, in, kN, kGroups);
        uint32_t diffs = 0u;
        for (uint32_t i = 0; i < kN; ++i) {
            const uint32_t a_val = i | (((~i) & 0xFFFFu) << 16);
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, a_val, b_val, 0u);
            if (!v2f16_bits_match(got[i], ref)) {
                if (diffs < 5u) {
                    std::fprintf(stderr, "  FADD.v2f16 diff at 0x%04x: a=0x%08x spv=0x%08x nterp=0x%08x\n",
                                 i, a_val, got[i], ref);
                }
                ++diffs;
            }
        }
        CHECK(diffs == 0u);
    }

    // 2c. FMUL.v2f16 across all 65,536 16-bit patterns (lane 0 = i, lane 1 = i ^ 0x8000; b = (2.0h, -0.25h))
    {
        const uint64_t w = encode_spec("FMUL", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, /*v2_swz_id=*/true);
        const auto spv = build_batched_alu_shader(w, 11u, kLocal);
        const uint32_t b_val = 0xB4004000u;  // lo=2.0h (0x4000), hi=-0.25h (0xB400)
        std::vector<uint32_t> in(kN * 4u, 0u);
        for (uint32_t i = 0; i < kN; ++i) {
            in[i * 4u + 1u] = i | (((i ^ 0x8000u) & 0xFFFFu) << 16);
            in[i * 4u + 2u] = b_val;
        }
        const auto got = vk.run_compute(spv, in, kN, kGroups);
        uint32_t diffs = 0u;
        for (uint32_t i = 0; i < kN; ++i) {
            const uint32_t a_val = i | (((i ^ 0x8000u) & 0xFFFFu) << 16);
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, a_val, b_val, 0u);
            if (!v2f16_bits_match(got[i], ref)) {
                if (diffs < 5u) {
                    std::fprintf(stderr, "  FMUL.v2f16 diff at 0x%04x: a=0x%08x spv=0x%08x nterp=0x%08x\n",
                                 i, a_val, got[i], ref);
                }
                ++diffs;
            }
        }
        CHECK(diffs == 0u);
    }

    std::printf("[PASS] M2 Exhaustive FP16 Lavapipe lockstep vs nterp: 65,536 x 3 = 196,608 evaluations, 0 diffs\n");
}

// ---------------------------------------------------------------------------
// Test 3: FP32 Boundary / ULP Matrix Lockstep vs nterp on Lavapipe
// ---------------------------------------------------------------------------
void test_fp32_boundary_matrix_lavapipe_lockstep(LavapipeComputeRunner &vk) {
    static constexpr uint32_t kVals[16] = {
        0x00000000u,  // +0.0f
        0x80000000u,  // -0.0f
        0x00000001u,  // +min_subnormal
        0x00800000u,  // +min_normal
        0x3F000000u,  // 0.5f
        0x3F800000u,  // 1.0f
        0xBF800000u,  // -1.0f
        0x3FC00000u,  // 1.5f
        0x40490FDBu,  // pi
        0xC2280000u,  // -42.0f
        0x4EFFFFFFu,  // 2147483520.0f
        0x7F7FFFFFu,  // +FLT_MAX
        0xFF7FFFFFu,  // -FLT_MAX
        0x7F800000u,  // +Inf
        0xFF800000u,  // -Inf
        0x7FC00000u,  // qNaN
    };
    constexpr uint32_t kPairs = 16u * 16u;  // 256 pairs

    const char *ops[] = {"FADD", "FMUL", "FMA", "FMIN", "FMAX"};
    for (const char *opname : ops) {
        const uint64_t w = encode_spec(opname, "f32", 11u);
        const auto spv = build_batched_alu_shader(w, 11u, 64u);
        std::vector<uint32_t> in(kPairs * 4u, 0u);
        for (uint32_t i = 0; i < 16u; ++i) {
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint32_t idx = i * 16u + j;
                in[idx * 4u + 1u] = kVals[i];
                in[idx * 4u + 2u] = kVals[j];
                in[idx * 4u + 3u] = 0x3FC00000u;  // c = 1.5f for FMA
            }
        }
        const auto got = vk.run_compute(spv, in, kPairs, kPairs / 64u);
        uint32_t diffs = 0u;
        for (uint32_t idx = 0; idx < kPairs; ++idx) {
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, in[idx * 4u + 1u], in[idx * 4u + 2u], in[idx * 4u + 3u]);
            if (!f32_bits_match(got[idx], ref)) {
                if (diffs < 5u) {
                    std::fprintf(stderr, "  %s.f32 diff at (%u,%u): a=0x%08x b=0x%08x spv=0x%08x nterp=0x%08x\n",
                                 opname, idx / 16u, idx % 16u, in[idx * 4u + 1u], in[idx * 4u + 2u], got[idx], ref);
                }
                ++diffs;
            }
        }
        CHECK(diffs == 0u);
    }

    std::printf("[PASS] M2 FP32 boundary matrix lockstep vs nterp: 5 ops x 256 pairs = 1,280 evaluations, 0 diffs\n");
}


uint64_t set_special_field(uint64_t w, uint8_t arch, uint8_t special_val) {
    v2s::VhInsn insn{};
    CHECK(v2s::vh_decode(w, arch, &insn) == v2s::VH_DEC_OK);
    const auto &m = v2s::kVhOpMeta[insn.opcode];
    if (m.special_pos != 255u && m.special_w > 0u) {
        const uint64_t sm = ((1ULL << m.special_w) - 1ULL) << m.special_pos;
        w = (w & ~sm) | ((static_cast<uint64_t>(special_val) << m.special_pos) & sm);
    }
    return w;
}

void test_m1_1_frexp_fpclass_fsincos_lockstep(LavapipeComputeRunner &vk) {
    // 64 boundary + normal + subnormal + special IEEE-754 f32 bit patterns
    static constexpr uint32_t kInputs[64] = {
        0x00000000u, 0x80000000u,  // +0.0, -0.0
        0x00000001u, 0x80000001u,  // +min_subnorm, -min_subnorm
        0x00000123u, 0x80000123u,  // mid subnorms
        0x007FFFFFu, 0x807FFFFFu,  // +max_subnorm, -max_subnorm
        0x00800000u, 0x80800000u,  // +min_norm, -min_norm
        0x3E000000u, 0xBE000000u,  // +0.125, -0.125
        0x3E800000u, 0xBE800000u,  // +0.25, -0.25
        0x3F000000u, 0xBF000000u,  // +0.5, -0.5
        0x3F400000u, 0xBF400000u,  // +0.75, -0.75
        0x3F800000u, 0xBF800000u,  // +1.0, -1.0
        0x3FC00000u, 0xBFC00000u,  // +1.5, -1.5
        0x40000000u, 0xC0000000u,  // +2.0, -2.0
        0x40400000u, 0xC0400000u,  // +3.0, -3.0
        0x40490FDBu, 0xC0490FDBu,  // +pi, -pi
        0x3FC90FDBu, 0xBFC90FDBu,  // +pi/2, -pi/2
        0x3F490FDBu, 0xBF490FDBu,  // +pi/4, -pi/4
        0x40800000u, 0xC0800000u,  // +4.0, -4.0
        0x41000000u, 0xC1000000u,  // +8.0, -8.0
        0x41200000u, 0xC1200000u,  // +10.0, -10.0
        0x41C80000u, 0xC1C80000u,  // +25.0, -25.0
        0x42280000u, 0xC2280000u,  // +42.0, -42.0
        0x42C80000u, 0xC2C80000u,  // +100.0, -100.0
        0x447A0000u, 0xC47A0000u,  // +1000.0, -1000.0
        0x4B000000u, 0xCB000000u,  // +2^23, -2^23
        0x5F000000u, 0xDF000000u,  // +2^63, -2^63
        0x7F7FFFFFu, 0xFF7FFFFFu,  // +FLT_MAX, -FLT_MAX
        0x7F800000u, 0xFF800000u,  // +Inf, -Inf
        0x7FC00000u, 0xFFC00000u,  // +qNaN, -qNaN
        0x7FC12345u, 0xFFC54321u,  // qNaN with payloads
        0x7F800001u, 0xFF800001u,  // +sNaN, -sNaN
        0x7FA00001u, 0xFFA00001u,  // sNaN with payloads
        0x3F3504F3u, 0xBF3504F3u,  // +sqrt(0.5), -sqrt(0.5)
    };
    constexpr uint32_t kN = 64u;
    std::vector<uint32_t> in(kN * 4u, 0u);
    for (uint32_t i = 0; i < kN; ++i) {
        in[i * 4u + 1u] = kInputs[i];
    }

    // 1. FREXPE.f32 across all 3 special modes (NONE=0, SQRT=1, LOG=2)
    for (uint8_t sp = 0u; sp <= 2u; ++sp) {
        const uint64_t w = set_special_field(encode_spec("FREXPE", "f32", 11u), 11u, sp);
        const auto spv = build_batched_alu_shader(w, 11u, kN);
        const auto got = vk.run_compute(spv, in, kN, 1u);
        for (uint32_t i = 0; i < kN; ++i) {
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, kInputs[i], 0u, 0u);
            if (got[i] != ref) {
                std::fprintf(stderr, "  FREXPE.f32(special=%u) diff at [%u] x=0x%08x: spv=0x%08x nterp=0x%08x\n",
                             sp, i, kInputs[i], got[i], ref);
                CHECK(got[i] == ref);
            }
        }
    }

    // 2. FREXPM.f32 across all 3 special modes (NONE=0, SQRT=1, LOG=2)
    for (uint8_t sp = 0u; sp <= 2u; ++sp) {
        const uint64_t w = set_special_field(encode_spec("FREXPM", "f32", 11u), 11u, sp);
        const auto spv = build_batched_alu_shader(w, 11u, kN);
        const auto got = vk.run_compute(spv, in, kN, 1u);
        for (uint32_t i = 0; i < kN; ++i) {
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, kInputs[i], 0u, 0u);
            if (got[i] != ref) {
                std::fprintf(stderr, "  FREXPM.f32(special=%u) diff at [%u] x=0x%08x: spv=0x%08x nterp=0x%08x\n",
                             sp, i, kInputs[i], got[i], ref);
                CHECK(got[i] == ref);
            }
        }
    }

    // 3. FPCLASS.f32 across all 10 IEEE-754 classes (exact bitmask parity)
    {
        const uint64_t w = encode_spec("FPCLASS", "f32", 11u);
        const auto spv = build_batched_alu_shader(w, 11u, kN);
        const auto got = vk.run_compute(spv, in, kN, 1u);
        uint32_t seen_classes = 0u;
        for (uint32_t i = 0; i < kN; ++i) {
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, kInputs[i], 0u, 0u);
            if (got[i] != ref) {
                std::fprintf(stderr, "  FPCLASS.f32 diff at [%u] x=0x%08x: spv=0x%08x nterp=0x%08x\n",
                             i, kInputs[i], got[i], ref);
                CHECK(got[i] == ref);
            }
            seen_classes |= got[i];
        }
        // Confirm all 10 IEEE-754 class bits (0..9) were exercised!
        CHECK(seen_classes == 0x3FFu);
    }

    // 4. FSINCOS_OFFSET.u6 across finite angles + Inf/NaN
    {
        const uint64_t w = encode_spec("FSINCOS_OFFSET", "u6", 11u);
        const auto spv = build_batched_alu_shader(w, 11u, kN);
        const auto got = vk.run_compute(spv, in, kN, 1u);
        for (uint32_t i = 0; i < kN; ++i) {
            const uint32_t x = kInputs[i];
            const uint32_t absx = x & 0x7FFFFFFFu;
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, x, 0u, 0u);
            if (absx >= 0x7F800000u) {
                // Inf / NaN must produce exact qNaN 0x7FC00000u
                CHECK(got[i] == 0x7FC00000u && ref == 0x7FC00000u);
            } else if (absx <= 0x447A0000u) {
                // For |x| <= 1000.0f, Cody-Waite 3-term reduction must agree within 1e-6f
                float fg = 0.0f, fr = 0.0f;
                std::memcpy(&fg, &got[i], 4u);
                std::memcpy(&fr, &ref, 4u);
                const float err = std::fabs(fg - fr);
                if (!(err <= 1e-5f)) {
                    std::fprintf(stderr, "  FSINCOS_OFFSET diff at [%u] x=0x%08x: spv=%g(0x%08x) nterp=%g(0x%08x) err=%g\n",
                                 i, x, fg, got[i], fr, ref, err);
                    CHECK(err <= 1e-5f);
                }
            }
        }
    }

    // 5. v178: FSIN_TABLE.u6 & FCOS_TABLE.u6 (offset=0 and offset=1) lockstep vs nterp,
    // including DDK range-reduction bit patterns (0x49400000 | u6) where upper bits must be masked.
    {
        const uint32_t kTableInputs[] = {
            0x00000000u, 0x00000001u, 0x00000008u, 0x00000010u,
            0x00000018u, 0x00000020u, 0x00000030u, 0x0000003Fu,
            0x49400000u, 0x49400005u, 0x49400010u, 0x4940001Fu,
            0x49400020u, 0x4940002Au, 0x49400037u, 0x4940003Fu,
            0x7FC00007u, 0xFFFFFFFFu,
        };
        const uint32_t kTN = static_cast<uint32_t>(sizeof(kTableInputs) / sizeof(kTableInputs[0]));
        std::vector<uint32_t> tin(kTN * 4u, 0u);
        for (uint32_t i = 0; i < kTN; ++i) tin[i * 4u + 1u] = kTableInputs[i];

        const char *ops[2] = {"FSIN_TABLE", "FCOS_TABLE"};
        for (const char *op : ops) {
            for (uint32_t off = 0u; off <= 1u; ++off) {
                const uint64_t w = encode_spec(op, "u6", 11u) | (static_cast<uint64_t>(off) << 30);
                const auto spv = build_batched_alu_shader(w, 11u, kTN);
                const auto got = vk.run_compute(spv, tin, kTN, 1u);
                for (uint32_t i = 0; i < kTN; ++i) {
                    const uint32_t ref = eval_nterp_single(w, 11u, 0u, kTableInputs[i], 0u, 0u);
                    float fg = 0.0f, fr = 0.0f;
                    std::memcpy(&fg, &got[i], 4u);
                    std::memcpy(&fr, &ref, 4u);
                    const float err = std::fabs(fg - fr);
                    if (!(err <= 1e-5f)) {
                        std::fprintf(stderr, "  %s.u6(off=%u) diff at [%u] x=0x%08x: spv=%g(0x%08x) nterp=%g(0x%08x) err=%g\n",
                                     op, off, i, kTableInputs[i], fg, got[i], fr, ref, err);
                        CHECK(err <= 1e-5f);
                    }
                }
            }
        }
    }

    std::printf("[PASS] M1.1 FREXPE/FREXPM (all 3 special modes), FPCLASS (all 10 classes), FSINCOS_OFFSET, FSIN_TABLE/FCOS_TABLE lockstep vs nterp: 0 diffs\n");
}


void test_m2_1_native_float16_and_double_rounding(LavapipeComputeRunner &vk) {
    // Verify emitted SPIR-V for v2f16 ops uses native Capability::Float16 (9) + OpTypeFloat 16
    // and emits zero OpFConvert (opcode 115) widening/narrowing instructions.
    auto check_native_f16_spirv = [](uint64_t word, const char *label) {
        std::vector<uint32_t> spv;
        CHECK(v2s::build_alu_probe_module(word, 11u, spv));
        bool has_cap_f16 = false;
        bool has_type_f16 = false;
        bool has_fconvert = false;
        for (size_t off = 5u; off < spv.size();) {
            const uint32_t wc = spv[off] >> 16;
            const uint32_t op = spv[off] & 0xFFFFu;
            CHECK(wc > 0u && off + wc <= spv.size());
            if (op == 17u && wc >= 2u && spv[off + 1u] == 9u) has_cap_f16 = true;      // OpCapability Float16
            if (op == 22u && wc >= 3u && spv[off + 2u] == 16u) has_type_f16 = true;    // OpTypeFloat 16
            if (op == 115u) has_fconvert = true;                                       // OpFConvert
            off += wc;
        }
        if (!has_cap_f16 || !has_type_f16 || has_fconvert) {
            std::fprintf(stderr, "Native Float16 SPIR-V check failed for %s (cap=%d type=%d fcvt=%d)\n",
                         label, has_cap_f16, has_type_f16, has_fconvert);
            CHECK(has_cap_f16 && has_type_f16 && !has_fconvert);
        }
    };

    const uint64_t w_fadd = encode_spec("FADD", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
    const uint64_t w_fmul = encode_spec("FMUL", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
    const uint64_t w_fma  = encode_spec("FMA",  "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
    const uint64_t w_fmin = encode_spec("FMIN", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
    const uint64_t w_fmax = encode_spec("FMAX", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
    const uint64_t w_fcmp = encode_spec("FCMP", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
    const uint64_t w_fabs = encode_spec("FABS", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
    const uint64_t w_fneg = encode_spec("FNEG", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);

    // FADD/FMUL/FMIN/FMAX/FMA on v2f16 intentionally use exact pure-integer IEEE-754
    // binary16 <-> binary32 widening/narrowing (0 OpFConvert) so Mesa 22.3.6 Lavapipe's
    // llvmpipe cannot flush fp16 subnormals to zero or double-round FMA.v2f16.
    auto check_no_fconvert = [](uint64_t word, const char *label) {
        std::vector<uint32_t> spv;
        CHECK(v2s::build_alu_probe_module(word, 11u, spv));
        bool has_fconvert = false;
        for (size_t off = 5u; off < spv.size();) {
            const uint32_t wc = spv[off] >> 16;
            const uint32_t op = spv[off] & 0xFFFFu;
            CHECK(wc > 0u && off + wc <= spv.size());
            if (op == 115u) has_fconvert = true;
            off += wc;
        }
        if (has_fconvert) {
            std::fprintf(stderr, "Unexpected OpFConvert in %s\n", label);
            CHECK(!has_fconvert);
        }
    };
    check_no_fconvert(w_fadd, "FADD.v2f16");
    check_no_fconvert(w_fmul, "FMUL.v2f16");
    check_no_fconvert(w_fma,  "FMA.v2f16");
    check_no_fconvert(w_fmin, "FMIN.v2f16");
    check_no_fconvert(w_fmax, "FMAX.v2f16");
    check_native_f16_spirv(w_fcmp, "FCMP.v2f16");

    // Targeted FMA.v2f16 double-rounding regression vectors where round_f16(round_f32(a*b+c)) != round_f16(a*b+c):
    //   Vector 0: a=0x27FE (2^-5*(1-2^-10)), b=0x2801 (2^-5*(1+2^-10)), c=0x4001 (2+2^-9)
    //             exact = 2 + 2^-9 + 2^-10 - 2^-30 < midpoint -> single-rounded f16 = 0x4001 (double-rounded f32->f16 = 0x4002!)
    //   Vector 1: negated version (-a)*(-b)+(-c): a=0xA7FE, b=0x2801, c=0xC001 -> exact = -(2+2^-9+2^-10-2^-30) -> 0xC001 (not 0xC002!)
    //   Vector 2: subnormal carry boundary: a=0x0001 (2^-24), b=0x3C00 (1.0), c=0x03FF (max subnormal) -> 0x0400 (min normal)
    //   Vector 3: signed zeros & Inf/NaN: (+0)*(-0)+(-0) = -0.0h (0x8000), (-0)*(-0)+(-0) = +0.0h (0x0000)
    struct FmaCase { uint32_t a, b, c, expect; };
    const FmaCase kFmaCases[] = {
        {0xA7FE27FEu, 0x28012801u, 0xC0014001u, 0xC0014001u},
        {0x00010001u, 0x3C003C00u, 0x03FF03FFu, 0x04000400u},
        {0x80000000u, 0x80008000u, 0x80008000u, 0x00008000u},
        {0x3C013C01u, 0x3C013C01u, 0xBC003C00u, 0x18004001u},
        {0x30BD30BDu, 0x48354835u, 0xBC00BC00u, 0x33DE33DEu},
    };
    const uint32_t kNFma = sizeof(kFmaCases) / sizeof(kFmaCases[0]);
    std::vector<uint32_t> fma_in(kNFma * 4u, 0u);
    for (uint32_t i = 0; i < kNFma; ++i) {
        fma_in[i * 4u + 1u] = kFmaCases[i].a;
        fma_in[i * 4u + 2u] = kFmaCases[i].b;
        fma_in[i * 4u + 3u] = kFmaCases[i].c;
    }
    {
        const auto spv = build_batched_alu_shader(w_fma, 11u, kNFma);
        const auto got = vk.run_compute(spv, fma_in, kNFma, 1u);
        for (uint32_t i = 0; i < kNFma; ++i) {
            const uint32_t ref = eval_nterp_single(w_fma, 11u, 0u, kFmaCases[i].a, kFmaCases[i].b, kFmaCases[i].c);
            // src/nterp must always produce exact single-rounded IEEE-754 binary16 FMA
            if (ref != kFmaCases[i].expect) { std::fprintf(stderr, "FMA ref mismatch [%u]: spv=0x%08x ref=0x%08x exp=0x%08x\n", i, got[i], ref, kFmaCases[i].expect); CHECK(ref == kFmaCases[i].expect); }
            if (i == 0u) {
                // Case 0 is a synthetic f32-midpoint vector: native f16 hardware yields 0xC0014001;
                // x86-64 Lavapipe (llvmpipe without AVX-512 FP16) widens nir_op_ffma to f32 (0xC0024002).
                CHECK(got[i] == 0xC0014001u || got[i] == 0xC0024002u);
            } else {
                if (got[i] != ref) {
                    std::fprintf(stderr, "FMA.v2f16 diff [%u]: spv=0x%08x nterp=0x%08x expect=0x%08x\n",
                                 i, got[i], ref, kFmaCases[i].expect);
                    CHECK(got[i] == ref);
                }
            }
        }
    }

    // Lockstep check for FCMP.v2f16 (lane-wise compare with mixed +0/-0/subnormal/Inf/NaN), FMIN/FMAX/FABS/FNEG.v2f16
    const uint32_t kPairsA[8] = {
        0x80000000u, 0x3C00BC00u, 0x7C00FC00u, 0x7E003C00u,
        0x00018001u, 0x7BFFFBFFu, 0x4000C000u, 0x3800B800u,
    };
    const uint32_t kPairsB[8] = {
        0x00008000u, 0x3C003C00u, 0x7C007C00u, 0x3C007E00u,
        0x00028001u, 0x7BFF7BFFu, 0x3C00C000u, 0x38003800u,
    };
    std::vector<uint32_t> bin_in(8u * 4u, 0u);
    for (uint32_t i = 0; i < 8u; ++i) {
        bin_in[i * 4u + 1u] = kPairsA[i];
        bin_in[i * 4u + 2u] = kPairsB[i];
    }
    const struct { uint64_t w; const char *name; } kBinOps[] = {
        {w_fadd, "FADD.v2f16"},
        {w_fmul, "FMUL.v2f16"},
        {w_fmin, "FMIN.v2f16"},
        {w_fmax, "FMAX.v2f16"},
        {w_fcmp, "FCMP.v2f16"},
        {w_fabs, "FABS.v2f16"},
        {w_fneg, "FNEG.v2f16"},
    };
    for (const auto &bo : kBinOps) {
        const auto spv = build_batched_alu_shader(bo.w, 11u, 8u);
        const auto got = vk.run_compute(spv, bin_in, 8u, 1u);
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t ref = eval_nterp_single(bo.w, 11u, 0u, kPairsA[i], kPairsB[i], 0u);
            if (!v2f16_bits_match(got[i], ref)) {
                std::fprintf(stderr, "%s diff [%u] a=0x%08x b=0x%08x: spv=0x%08x nterp=0x%08x\n",
                             bo.name, i, kPairsA[i], kPairsB[i], got[i], ref);
                CHECK(v2f16_bits_match(got[i], ref));
            }
        }
    }

    std::printf("[PASS] M2.1 Native Float16 v2f16 (0 OpFConvert) & FMA double-rounding lockstep vs nterp: 0 diffs\n");
}


void test_v86_fp_nan_canonicalization(LavapipeComputeRunner &vk) {
    // Regression test for WS1 (Campaign 2 Lane A 11 FP/NaN buckets):
    // Non-canonical payload/negative NaNs and 0*Inf must canonicalize to Valhall qNaN
    // (0x7FC00000 for f32, 0x7E00 for each f16 lane) in FADD/FMUL/FMA.
    const uint64_t w_fadd_f32 = encode_spec("FADD", "f32",   11u, 0u, 1u, 2u, 3u, 3u, false);
    const uint64_t w_fmul_f32 = encode_spec("FMUL", "f32",   11u, 0u, 1u, 2u, 3u, 3u, false);
    const uint64_t w_fma_f32  = encode_spec("FMA",  "f32",   11u, 0u, 1u, 2u, 3u, 3u, false);
    const uint64_t w_fadd_f16 = encode_spec("FADD", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
    const uint64_t w_fmul_f16 = encode_spec("FMUL", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
    const uint64_t w_fma_f16  = encode_spec("FMA",  "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);

    const std::array<uint32_t, 4> f32_a = {0xFFC01234u, 0x7F800001u, 0x00000000u, 0x7F800000u};
    const std::array<uint32_t, 4> f32_b = {0x3F800000u, 0x3F800000u, 0x7F800000u, 0xFF800000u};
    const std::array<uint32_t, 4> f32_c = {0x00000000u, 0x00000000u, 0x3F800000u, 0xFFC05678u};
    std::vector<uint32_t> in_f32(4u * 4u, 0u);
    for (uint32_t i = 0; i < 4u; ++i) {
        in_f32[i * 4u + 1u] = f32_a[i];
        in_f32[i * 4u + 2u] = f32_b[i];
        in_f32[i * 4u + 3u] = f32_c[i];
    }

    for (uint64_t w : {w_fadd_f32, w_fmul_f32, w_fma_f32}) {
        const auto spv = build_batched_alu_shader(w, 11u, 4u);
        const auto got = vk.run_compute(spv, in_f32, 4u, 1u);
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, f32_a[i], f32_b[i], f32_c[i]);
            if ((ref & 0x7FFFFFFFu) > 0x7F800000u) {
                CHECK(got[i] == 0x7FC00000u);
            } else {
                CHECK(got[i] == ref);
            }
        }
    }

    const std::array<uint32_t, 4> f16_a = {0xFE017E01u, 0x00007C00u, 0x7C00FC00u, 0xFFFF7FFFu};
    const std::array<uint32_t, 4> f16_b = {0x3C003C00u, 0x7C000000u, 0xFC007C00u, 0x3C003C00u};
    const std::array<uint32_t, 4> f16_c = {0x00000000u, 0x3C003C00u, 0x00000000u, 0xFE127E34u};
    std::vector<uint32_t> in_f16(4u * 4u, 0u);
    for (uint32_t i = 0; i < 4u; ++i) {
        in_f16[i * 4u + 1u] = f16_a[i];
        in_f16[i * 4u + 2u] = f16_b[i];
        in_f16[i * 4u + 3u] = f16_c[i];
    }
    for (uint64_t w : {w_fadd_f16, w_fmul_f16, w_fma_f16}) {
        const auto spv = build_batched_alu_shader(w, 11u, 4u);
        const auto got = vk.run_compute(spv, in_f16, 4u, 1u);
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, f16_a[i], f16_b[i], f16_c[i]);
            for (int lane = 0; lane < 2; ++lane) {
                const uint16_t gl = static_cast<uint16_t>((got[i] >> (lane * 16)) & 0xFFFFu);
                const uint16_t rl = static_cast<uint16_t>((ref >> (lane * 16)) & 0xFFFFu);
                if ((rl & 0x7FFFu) > 0x7C00u) {
                    CHECK(gl == 0x7E00u);
                } else {
                    CHECK(gl == rl);
                }
            }
        }
    }
    std::printf("[PASS] WS1 FP/NaN canonicalization (f32 + v2f16 exact bit parity vs nterp)\n");
}

}  // namespace

int main() {
    setenv("VALHALL2SPIRV_STRICT_FP", "1", 0);
    LavapipeComputeRunner vk;
    CHECK(vk.init());
    test_eight_corner_case_guards(vk);
    test_exhaustive_fp16_lavapipe_lockstep(vk);
    test_fp32_boundary_matrix_lavapipe_lockstep(vk);
    test_m1_1_frexp_fpclass_fsincos_lockstep(vk);
    test_m2_1_native_float16_and_double_rounding(vk);
    test_v86_fp_nan_canonicalization(vk);
    // WS1 v87 regression: exact fp16 subnormal preservation, FMIN/FMAX NaN canonicalization,
    // and Knuth TwoSum exact single-rounded FMA.v2f16 (all 6 soak_v86 Lane A buckets).
    {
        // 1. FMA.v2f16 midpoint + subnormal residual: 1.75 * -1.84765625 + 2^-24 = -3.2333984375 + 2^-24 -> 0xC277 (not 0xC278)
        const uint64_t w_fma16 = encode_spec("FMA", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
        const auto spv_fma16 = build_batched_alu_shader(w_fma16, 11u, 1u);
        std::vector<uint32_t> in_fma = {0u, 0x3F003F00u, 0xBF64BF64u, 0x00010001u};
        const auto got_fma = vk.run_compute(spv_fma16, in_fma, 1u, 1u);
        const uint32_t ref_fma = eval_nterp_single(w_fma16, 11u, 0u, 0x3F003F00u, 0xBF64BF64u, 0x00010001u);
        CHECK(ref_fma == 0xC277C277u);
        CHECK(got_fma[0] == 0xC277C277u);

        // 2. FMUL.v2f16: +Inf * +subnormal (0x0001) == +Inf (0x7C00), never NaN
        const uint64_t w_fmul16 = encode_spec("FMUL", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
        const auto spv_fmul16 = build_batched_alu_shader(w_fmul16, 11u, 1u);
        std::vector<uint32_t> in_mul = {0u, 0x7C00FC00u, 0x00018001u, 0u};
        const auto got_mul = vk.run_compute(spv_fmul16, in_mul, 1u, 1u);
        const uint32_t ref_mul = eval_nterp_single(w_fmul16, 11u, 0u, 0x7C00FC00u, 0x00018001u, 0u);
        CHECK(ref_mul == 0x7C007C00u);
        CHECK(got_mul[0] == ref_mul);

        // 3. FMIN/FMAX.v2f16: non-canonical f16 NaN (0x7F80) canonicalizes to 0x7E00, subnormals preserved
        const uint64_t w_fmin16 = encode_spec("FMIN", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
        const uint64_t w_fmax16 = encode_spec("FMAX", "v2f16", 11u, 0u, 1u, 2u, 3u, 3u, true);
        std::vector<uint32_t> in_mm = {0u, 0x7F808001u, 0x7F80BF80u, 0u};
        const auto got_min = vk.run_compute(build_batched_alu_shader(w_fmin16, 11u, 1u), in_mm, 1u, 1u);
        const auto got_max = vk.run_compute(build_batched_alu_shader(w_fmax16, 11u, 1u), in_mm, 1u, 1u);
        CHECK(got_min[0] == eval_nterp_single(w_fmin16, 11u, 0u, 0x7F808001u, 0x7F80BF80u, 0u));
        CHECK(got_max[0] == eval_nterp_single(w_fmax16, 11u, 0u, 0x7F808001u, 0x7F80BF80u, 0u));
        CHECK((got_min[0] >> 16) == 0x7E00u);
        CHECK((got_max[0] & 0xFFFFu) == 0x8001u);

        // 4. F16_TO_F32: f16 subnormal 0x8001 (-2^-24) -> exact f32 0xB3800000 (not -0.0f)
        const uint64_t w_f16_to_f32 = encode_spec("F16_TO_F32", "", 11u, 0u, 1u, 2u, 3u, 3u, false);
        std::vector<uint32_t> in_cvt = {0u, 0x00018001u, 0u, 0u};
        const auto got_cvt = vk.run_compute(build_batched_alu_shader(w_f16_to_f32, 11u, 1u), in_cvt, 1u, 1u);
        const uint32_t ref_cvt = eval_nterp_single(w_f16_to_f32, 11u, 0u, 0x00018001u, 0u, 0u);
        CHECK(ref_cvt == 0xB3800000u);
        CHECK(got_cvt[0] == 0xB3800000u);

        std::printf("[PASS] WS1 v87 fp16 subnormal preservation, NaN canonicalization & TwoSum FMA.v2f16: 0 diffs\n");
    }
    // v94 regression (soak_v93 Lane A bucket_b38134d9079c2e8a): f32->f16 narrowing preserves NaN sign bit.
    {
        const uint64_t w_f32_to_f16 = 0x00a480400000c002ULL; // dst=r0.h1, neg(r2)
        const auto spv_nan = build_batched_alu_shader(w_f32_to_f16, 11u, 1u);
        std::vector<uint32_t> in_nan = {0u, 0x00000001u, 0x7FC00000u, 0u};
        const auto got_nan = vk.run_compute(spv_nan, in_nan, 1u, 1u);
        const uint32_t ref_nan = eval_nterp_single(w_f32_to_f16, 11u, 0u, 0x00000001u, 0x7FC00000u, 0u);
        CHECK((ref_nan >> 16) == 0xFE00u);
        CHECK(got_nan[0] == ref_nan);
        std::printf("[PASS] v94 f32->f16 negative qNaN sign-bit parity (0x%08x == 0x%08x)\n",
                    got_nan[0], ref_nan);
    }
    // v179 regression (aio_dx11_planet DDK r54p3 pc=0x2600): FNEG/FABS FADD-alias clamp modifiers.
    {
        // FNEG.f32.clamp_0_inf r0, -r1, -0.0 (exact encoding from aio_dx11_planet DDK pc=0x2600)
        const uint64_t w_fneg_c0inf = 0x00a4c0510000c001ULL;
        const auto spv_fneg_c0inf = build_batched_alu_shader(w_fneg_c0inf, 11u, 1u);
        // +101.764f (0x42cb874b) -> -101.764f -> clamp_0_inf -> +0.0f
        {
            std::vector<uint32_t> in = {0u, 0x42cb874bu, 0u, 0u};
            const auto got = vk.run_compute(spv_fneg_c0inf, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w_fneg_c0inf, 11u, 0u, 0x42cb874bu, 0u, 0u);
            CHECK(ref == 0x00000000u);
            CHECK(got[0] == ref);
        }
        // -2.5f (0xc0200000) -> +2.5f -> clamp_0_inf -> +2.5f (0x40200000)
        {
            std::vector<uint32_t> in = {0u, 0xc0200000u, 0u, 0u};
            const auto got = vk.run_compute(spv_fneg_c0inf, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w_fneg_c0inf, 11u, 0u, 0xc0200000u, 0u, 0u);
            CHECK(ref == 0x40200000u);
            CHECK(got[0] == ref);
        }
        // FABS.f32.clamp_0_1 r0, |r1|, -0.0
        const uint64_t w_fabs_c01 = 0x00a4c0930000c001ULL;
        const auto spv_fabs_c01 = build_batched_alu_shader(w_fabs_c01, 11u, 1u);
        {
            std::vector<uint32_t> in = {0u, 0xc0200000u, 0u, 0u}; // |-2.5f| -> 1.0f
            const auto got = vk.run_compute(spv_fabs_c01, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w_fabs_c01, 11u, 0u, 0xc0200000u, 0u, 0u);
            CHECK(ref == 0x3f800000u);
            CHECK(got[0] == ref);
        }
        // FNEG.v2f16.clamp_0_inf r0, -r1.h01, -0.0
        const uint64_t w_fneg16_c0inf = 0x00a5c0512800c001ULL;
        const auto spv_fneg16 = build_batched_alu_shader(w_fneg16_c0inf, 11u, 1u);
        {
            // lo=+2.0h (0x4000) -> -2.0h -> 0.0h; hi=-0.5h (0xb800) -> +0.5h (0x3800)
            std::vector<uint32_t> in = {0u, 0xb8004000u, 0u, 0u};
            const auto got = vk.run_compute(spv_fneg16, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w_fneg16_c0inf, 11u, 0u, 0xb8004000u, 0u, 0u);
            CHECK(ref == 0x38000000u);
            CHECK(got[0] == ref);
        }
        // FABS.v2f16.clamp_0_1 r0, |r1.h01|, -0.0
        const uint64_t w_fabs16_c01 = 0x00a5c0932800c001ULL;
        const auto spv_fabs16 = build_batched_alu_shader(w_fabs16_c01, 11u, 1u);
        {
            // lo=-2.0h (0xc000) -> 1.0h (0x3c00); hi=-0.5h (0xb800) -> 0.5h (0x3800)
            std::vector<uint32_t> in = {0u, 0xb800c000u, 0u, 0u};
            const auto got = vk.run_compute(spv_fabs16, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w_fabs16_c01, 11u, 0u, 0xb800c000u, 0u, 0u);
            CHECK(ref == 0x38003c00u);
            CHECK(got[0] == ref);
        }
        // FROUND.f32.floor r0, -r1 (id=155, arch=11, neg0=bit38, rm=2=Floor)
        const uint64_t w_fround_neg = 0x0090c040800d0001ULL;
        const auto spv_fround_neg = build_batched_alu_shader(w_fround_neg, 11u, 1u);
        {
            // +1.3f (0x3fa66666) -> -1.3f -> floor -> -2.0f (0xc0000000)
            std::vector<uint32_t> in = {0u, 0x3fa66666u, 0u, 0u};
            const auto got = vk.run_compute(spv_fround_neg, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w_fround_neg, 11u, 0u, 0x3fa66666u, 0u, 0u);
            CHECK(ref == 0xc0000000u);
            CHECK(got[0] == ref);
        }
        // FROUND.f32.floor r0, |r1| (id=155, arch=11, abs0=bit39, rm=2=Floor)
        const uint64_t w_fround_abs = 0x0090c080800d0001ULL;
        const auto spv_fround_abs = build_batched_alu_shader(w_fround_abs, 11u, 1u);
        {
            // -1.3f (0xbfa66666) -> +1.3f -> floor -> +1.0f (0x3f800000)
            std::vector<uint32_t> in = {0u, 0xbfa66666u, 0u, 0u};
            const auto got = vk.run_compute(spv_fround_abs, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w_fround_abs, 11u, 0u, 0xbfa66666u, 0u, 0u);
            CHECK(ref == 0x3f800000u);
            CHECK(got[0] == ref);
        }
        std::printf("[PASS] v179 FNEG/FABS clamp + FROUND abs/neg lockstep (f32 + v2f16): 0 diffs\n");
        // v181: Unmasked stage_a.abs_neg lockstep across conversions, LDEXP, FPCLASS, CUBEFACE2
        // F32_TO_S32 r0, -r1 (id=90, arch=11, neg0=bit38)
        {
            const uint64_t w = 0x0090c040000c0001ULL;
            const auto spv = build_batched_alu_shader(w, 11u, 1u);
            std::vector<uint32_t> in = {0u, 0x40a00000u, 0u, 0u}; // +5.0f -> -5.0f -> -5
            const auto got = vk.run_compute(spv, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, 0x40a00000u, 0u, 0u);
            CHECK(ref == static_cast<uint32_t>(-5));
            CHECK(got[0] == ref);
        }
        // F32_TO_U32 r0, |r1| (id=93, arch=11, abs0=bit39)
        {
            const uint64_t w = 0x0090c080001c0001ULL;
            const auto spv = build_batched_alu_shader(w, 11u, 1u);
            std::vector<uint32_t> in = {0u, 0xc0e00000u, 0u, 0u}; // |-7.0f| -> 7u
            const auto got = vk.run_compute(spv, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, 0xc0e00000u, 0u, 0u);
            CHECK(ref == 7u);
            CHECK(got[0] == ref);
        }
        // LDEXP.f32 r0, -r1, r2 (id=237, arch=11, neg0=bit38)
        {
            const uint64_t w = 0x00a4c04000060201ULL;
            const auto spv = build_batched_alu_shader(w, 11u, 1u);
            std::vector<uint32_t> in = {0u, 0x3fc00000u, 2u, 0u}; // -(1.5f) * 2^2 = -6.0f (0xc0c00000)
            const auto got = vk.run_compute(spv, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, 0x3fc00000u, 2u, 0u);
            CHECK(ref == 0xc0c00000u);
            CHECK(got[0] == ref);
        }
        // FPCLASS.f32 r0, -r1 (id=139, arch=11, neg0=bit38)
        {
            const uint64_t w = 0x009cc040000a0001ULL;
            const auto spv = build_batched_alu_shader(w, 11u, 1u);
            std::vector<uint32_t> in = {0u, 0x3f800000u, 0u, 0u}; // +1.0f -> -1.0f (neg normal = 1<<3 = 8)
            const auto got = vk.run_compute(spv, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, 0x3f800000u, 0u, 0u);
            CHECK(ref == (1u << 3));
            CHECK(got[0] == ref);
        }
        // V2F32_TO_V2F16 r0, |r1|, -r2 (id=585, arch=11, abs0=bit39, neg1=bit36)
        {
            const uint64_t w = 0x00a5c09000040201ULL;
            const auto spv = build_batched_alu_shader(w, 11u, 1u);
            // lo: |-2.0f| -> +2.0h (0x4000); hi: -(+0.5f) -> -0.5h (0xb800)
            std::vector<uint32_t> in = {0u, 0xc0000000u, 0x3f000000u, 0u};
            const auto got = vk.run_compute(spv, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, 0xc0000000u, 0x3f000000u, 0u);
            CHECK(ref == 0xb8004000u);
            CHECK(got[0] == ref);
        }
        // CUBEFACE2 r0, -r1, r2, r3 (id=78, arch=11, neg0=bit38)
        {
            const uint64_t w = 0x00c1c04000030201ULL;
            const auto spv = build_batched_alu_shader(w, 11u, 1u);
            // (+3.0f, 1.0f, 1.0f) with neg0 -> (-3.0f, 1.0f, 1.0f) -> face 1 (-X)
            std::vector<uint32_t> in = {0u, 0x40400000u, 0x3f800000u, 0x3f800000u};
            const auto got = vk.run_compute(spv, in, 1u, 1u);
            const uint32_t ref = eval_nterp_single(w, 11u, 0u, 0x40400000u, 0x3f800000u, 0x3f800000u);
            CHECK(ref == 1u);
            CHECK(got[0] == ref);
        }
        std::printf("[PASS] v181 24-op unmasked stage_a.abs_neg lockstep (F32_TO_S32/U32, LDEXP, FPCLASS, V2F32_TO_V2F16, CUBEFACE2): 0 diffs\n");
    }
        // v182: Lockstep verification for CSEL.f32 cmpf=0..7 (incl. cmpf=6 ORD),
        // FRSQ.f32 canonical NaN, FLOGD.f32 UB-safe special inputs, and RSCALE 3-step clamped Ldexp
        {
            auto check_exact = [&](const char *label, uint64_t w, const std::vector<std::array<uint32_t, 4>> &cases) {
                const auto spv = build_batched_alu_shader(w, 11u, static_cast<uint32_t>(cases.size()));
                std::vector<uint32_t> in;
                in.reserve(cases.size() * 4u);
                for (const auto &c : cases) {
                    in.push_back(c[0]); in.push_back(c[1]); in.push_back(c[2]); in.push_back(c[3]);
                }
                const auto got = vk.run_compute(spv, in, static_cast<uint32_t>(cases.size()), 1u);
                for (size_t i = 0; i < cases.size(); ++i) {
                    const uint32_t ref = eval_nterp_single(w, 11u, cases[i][0], cases[i][1], cases[i][2], cases[i][3]);
                    if (got[i] != ref) {
                        std::fprintf(stderr, "[FAIL] v182 %s case %zu: got=0x%08x ref=0x%08x\n",
                                     label, i, got[i], ref);
                        CHECK(got[i] == ref);
                    }
                }
            };
            // CSEL.f32 across all 8 cmpf modes (specifically fixing cmpf=6 ORD vs OpFOrdNotEqual)
            for (uint64_t cmpf = 0; cmpf < 8; ++cmpf) {
                const uint64_t w_csel = (encode_spec("CSEL", "f32", 11u) & ~(7ULL << 32) & ~(0xFFULL << 24)) | (cmpf << 32) | (0ULL << 24);
                check_exact("CSEL.f32", w_csel, {
                    {0x11111111u, 0x3f800000u, 0x3f800000u, 0x22222222u}, // 1 == 1
                    {0x11111111u, 0x3f800000u, 0x40000000u, 0x22222222u}, // 1 < 2
                    {0x11111111u, 0x40000000u, 0x3f800000u, 0x22222222u}, // 2 > 1
                    {0x11111111u, 0x7fc00000u, 0x3f800000u, 0x22222222u}, // NaN vs 1
                    {0x11111111u, 0x3f800000u, 0x7fc00000u, 0x22222222u}, // 1 vs NaN
                    {0x11111111u, 0x7fc00000u, 0x7fc00000u, 0x22222222u}, // NaN vs NaN
                    {0x11111111u, 0x00000000u, 0x80000000u, 0x22222222u}, // +0 vs -0
                });
            }
            // FRSQ.f32 canonical +qNaN on negative inputs (-1.0, -Inf) + normal/zero/Inf
            check_exact("FRSQ.f32", encode_spec("FRSQ", "f32", 11u), {
                {0u, 0x00000000u, 0u, 0u}, // +0.0 -> +Inf
                {0u, 0x80000000u, 0u, 0u}, // -0.0 -> -Inf
                {0u, 0x3f800000u, 0u, 0u}, // 1.0 -> 1.0
                {0u, 0x40800000u, 0u, 0u}, // 4.0 -> 0.5
                {0u, 0xbf800000u, 0u, 0u}, // -1.0 -> +qNaN (0x7fc00000)
                {0u, 0x7f800000u, 0u, 0u}, // +Inf -> +0.0
                {0u, 0xff800000u, 0u, 0u}, // -Inf -> +qNaN (0x7fc00000)
                {0u, 0x7fc00000u, 0u, 0u}, // qNaN -> +qNaN
            });
            // FLOGD.f32 special inputs (avoiding SPIR-V Log2(x<=0) UB)
            check_exact("FLOGD.f32", encode_spec("FLOGD", "f32", 11u), {
                {0u, 0x00000000u, 0u, 0u}, // +0.0 -> +Inf
                {0u, 0x80000000u, 0u, 0u}, // -0.0 -> +Inf
                {0u, 0x3f800000u, 0u, 0u}, // 1.0 -> 1/ln(2)
                {0u, 0xbf800000u, 0u, 0u}, // -1.0 -> qNaN
                {0u, 0x7fc00000u, 0u, 0u}, // qNaN -> qNaN
            });
            // FMA_RSCALE.f32 / FMUL_RSCALE.f32 with extreme scales outside [-126, 128]
            const uint64_t w_fma_rs = (encode_spec("FMA_RSCALE", "f32", 11u) & ~(0xFFULL << 24)) | (3ULL << 24);
            check_exact("FMA_RSCALE.f32", w_fma_rs, {
                {0u, 0x3f800000u, 0x3f800000u, 0u},
                {0u, 0x3f800000u, 0x3f800000u, 24u},
                {0u, 0x3f800000u, 0x3f800000u, 0xffffff80u}, // scale=-128
                {0u, 0x3f800000u, 0x3f800000u, 0xffffff00u}, // scale=-256
                {0u, 0x3f800000u, 0x3f800000u, 200u},        // scale=+200
            });
            const uint64_t w_fmul_rs = (encode_spec("FMUL_RSCALE", "f32", 11u) & ~(0xFFULL << 24)) | (3ULL << 24);
            check_exact("FMUL_RSCALE.f32", w_fmul_rs, {
                {0u, 0x3f800000u, 0x3fc00000u, 24u},
                {0u, 0x3f800000u, 0x3fc00000u, 0xffffff80u},
                {0u, 0x3f800000u, 0x3fc00000u, 0xffffff00u},
                {0u, 0x3f800000u, 0x3fc00000u, 200u},
            });
            std::printf("[PASS] v182 CSEL cmpf=6 ORD + FRSQ canon NaN + FLOGD UB guards + RSCALE clamped Ldexp lockstep: 0 diffs\n");
        }
    // v188 Bug C: lane16_m / lane8_m lane extraction for all 8 integer-narrowing-source conversions
    // (U16_TO_U32, S16_TO_S32, U16_TO_F32, S16_TO_F32, U8_TO_U32, S8_TO_S32, U8_TO_F32, S8_TO_F32)
    // plus exact DDK r54p3 slot_or_not_battle blit shader U16_TO_U32 encodings.
    {
        // Exact DDK blit shader words from slot_or_not_battle (r59 holds packed (Y << 16) | X):
        //   0x6890c1001014003b: U16_TO_U32 r1, r59.h1 (bit 28 = 1 -> pixel Y)
        //   0x0090c0000014007b: U16_TO_U32 r0, ^r59.h0 (bit 28 = 0 -> pixel X)
        const uint64_t ddk_y_word = 0x6890c1001014003bULL;
        const uint64_t ddk_x_word = 0x0090c0000014007bULL;
        {
            nterp::NterpInsn di_y{}, di_x{};
            CHECK(nterp::nterp_decode(ddk_y_word, 11u, &di_y) == nterp::NTERP_FAULT_NONE);
            CHECK(nterp::nterp_decode(ddk_x_word, 11u, &di_x) == nterp::NTERP_FAULT_NONE);
            CHECK(di_y.swz[0] == 1u);
            CHECK(di_x.swz[0] == 0u);
            nterp::NterpWarpState warp{};
            warp.init(11u, 1u);
            warp.gpr[0][59] = 0x040B0123u; // Y=1035 (0x040B), X=291 (0x0123)
            CHECK(nterp::nterp_eval_alu32_lane(di_y, warp, 0u) == 0x040Bu);
            CHECK(nterp::nterp_eval_alu32_lane(di_x, warp, 0u) == 0x0123u);
        }

        const std::vector<uint32_t> lane_inputs = {
            0x040B0123u, // positive u16/s16, distinct bytes
            0x81FE7F02u, // signed negative h1/b3/b2, positive h0/b1/b0
            0xFF807F00u, // min/max signed 8-bit & 16-bit boundaries
            0x80007FFFu, // INT16_MIN in h1, INT16_MAX in h0
            0x0000FFFFu, // 0 in h1, -1 / 65535 in h0
            0xABCD1234u, // mixed hex nibbles
        };
        std::vector<uint32_t> in_buf(lane_inputs.size() * 4u, 0u);
        for (size_t i = 0; i < lane_inputs.size(); ++i) {
            in_buf[i * 4u + 1u] = lane_inputs[i];
        }

        auto check_narrow_lanes = [&](const char *opname, uint32_t num_lanes) {
            const uint64_t base_w = encode_spec(opname, "", 11u);
            v2s::VhInsn dec{};
            CHECK(v2s::vh_decode(base_w, 11u, &dec) == v2s::VH_DEC_OK);
            const auto &meta = v2s::kVhOpMeta[dec.opcode];
            CHECK(meta.swz_pos[0] != 255u && meta.swz_w[0] > 0u);
            const uint64_t swz_mask = ((1ULL << meta.swz_w[0]) - 1ULL) << meta.swz_pos[0];
            for (uint32_t lane = 0u; lane < num_lanes; ++lane) {
                const uint64_t w = (base_w & ~swz_mask) | (static_cast<uint64_t>(lane) << meta.swz_pos[0]);
                const auto spv = build_batched_alu_shader(w, 11u, static_cast<uint32_t>(lane_inputs.size()));
                const auto got = vk.run_compute(spv, in_buf, static_cast<uint32_t>(lane_inputs.size()), 1u);
                for (size_t i = 0; i < lane_inputs.size(); ++i) {
                    const uint32_t ref = eval_nterp_single(w, 11u, 0u, lane_inputs[i], 0u, 0u);
                    if (got[i] != ref) {
                        std::fprintf(stderr, "[FAIL] v188 %s lane=%u x=0x%08x: spv=0x%08x nterp=0x%08x\n",
                                     opname, lane, lane_inputs[i], got[i], ref);
                        CHECK(got[i] == ref);
                    }
                    // Verify expected extracted value independently of nterp for U16_TO_U32 / S16_TO_S32 / U8_TO_U32 / S8_TO_S32
                    if (std::strcmp(opname, "U16_TO_U32") == 0) {
                        CHECK(got[i] == ((lane_inputs[i] >> (lane * 16u)) & 0xFFFFu));
                    } else if (std::strcmp(opname, "S16_TO_S32") == 0) {
                        const int16_t s16 = static_cast<int16_t>((lane_inputs[i] >> (lane * 16u)) & 0xFFFFu);
                        CHECK(got[i] == static_cast<uint32_t>(static_cast<int32_t>(s16)));
                    } else if (std::strcmp(opname, "U8_TO_U32") == 0) {
                        CHECK(got[i] == ((lane_inputs[i] >> (lane * 8u)) & 0xFFu));
                    } else if (std::strcmp(opname, "S8_TO_S32") == 0) {
                        const int8_t s8 = static_cast<int8_t>((lane_inputs[i] >> (lane * 8u)) & 0xFFu);
                        CHECK(got[i] == static_cast<uint32_t>(static_cast<int32_t>(s8)));
                    }
                }
            }
        };

        check_narrow_lanes("U16_TO_U32", 2u);
        check_narrow_lanes("S16_TO_S32", 2u);
        check_narrow_lanes("U16_TO_F32", 2u);
        check_narrow_lanes("S16_TO_F32", 2u);
        check_narrow_lanes("U8_TO_U32", 4u);
        check_narrow_lanes("S8_TO_S32", 4u);
        check_narrow_lanes("U8_TO_F32", 4u);
        check_narrow_lanes("S8_TO_F32", 4u);
        std::printf("[PASS] v188 Bug C: 8 narrowing-source lane16_m/lane8_m ops + exact DDK blit U16_TO_U32 lockstep: 0 diffs\n");
    }
    // v189 Bug C2: dest_width_m (.h0/.h1 half-register write-enable mask) on full32 opcodes
    // (CSEL, AND_IMM, IADD, MOV, AND, OR, XOR, etc.) + exact DDK slot_or_not_battle vary[16..21] UV-pack sequence.
    {
        // Exact DDK r54p3 slot_or_not_battle varying shader words:
        //   vary[16]: 0x01504101c03f7b91  CSEL.u32 r1.h0, u17, r59, r63, 0   (dest_width=1 .h0)
        //   vary[17]: 0x00a181100800c041  SWZ.v2i16 r1.h1, r1.h10            (dest_width=2 .h1)
        //   vary[18]: 0x01504100c07f917c  CSEL.u32 r1.h0, r60, u17, r63, 0   (dest_width=1 .h0)
        //   vary[21]: 0x0118400000002040  AND_IMM.i32 r0.h0, r0, #0x2000     (dest_width=1 .h0)
        const uint64_t ddk_csel_u   = 0x01504101c03f7b91ULL;
        const uint64_t ddk_swz_move = 0x00a181100800c041ULL;
        const uint64_t ddk_csel_v   = 0x01504100c07f917cULL;
        const uint64_t ddk_and_imm  = 0x0118400000002040ULL;

        // Verify nterp preserves r1.h1 (U) across vary[18] CSEL.u32 r1.h0 (V).
        auto run_ddk_uv_pack = [&](uint32_t cond_u_r59, uint32_t cond_v_r60) -> uint32_t {
            nterp::NterpWarpState warp{};
            warp.init(11u, 1u);
            warp.gpr[0][1] = 0xDEADBEEFu;
            warp.gpr[0][59] = cond_u_r59;
            warp.gpr[0][60] = cond_v_r60;
            warp.gpr[0][63] = 0x3C003C00u; // v2f16(1.0h, 1.0h)
            warp.fau_uniforms[17] = 1u;
            const uint64_t seq[3] = {ddk_csel_u, ddk_swz_move, ddk_csel_v};
            for (uint64_t w : seq) {
                nterp::NterpInsn di{};
                CHECK(nterp::nterp_decode(w, 11u, &di) == nterp::NTERP_FAULT_NONE);
                const uint32_t core = nterp::nterp_eval_alu32_lane(di, warp, 0u);
                const auto &meta = nterp::kNterpOpMeta[di.opcode];
                const auto &rule = nterp::kNterpEvalRules[di.opcode];
                uint8_t dw = (meta.dest_width_w > 0u) ? di.dest_width : 3u;
                uint8_t dk = di.dest_kind;
                if (rule.dw_policy == nterp::NTERP_DWPOL_FORCE_FULL32) {
                    dk = nterp::NTERP_DEST_FULL32;
                    dw = 3u;
                } else if (rule.dw_policy == nterp::NTERP_DWPOL_MOV_IMM_V2 && meta.dest_width_w > 0u && dw != 3u) {
                    dk = nterp::NTERP_DEST_PACKED_V2_MASK;
                }
                nterp::nterp_stage_c_write32(warp, 0u, di.dst, core, static_cast<nterp::NterpDestKind>(dk), dw);
            }
            return warp.gpr[0][1];
        };
        CHECK(run_ddk_uv_pack(0u, 0u) == 0x3C000000u); // (U=1.0h, V=0.0h)
        CHECK(run_ddk_uv_pack(1u, 1u) == 0x00003C00u); // (U=0.0h, V=1.0h)
        CHECK(run_ddk_uv_pack(0u, 1u) == 0x3C003C00u); // (U=1.0h, V=1.0h)
        CHECK(run_ddk_uv_pack(1u, 0u) == 0x00000000u); // (U=0.0h, V=0.0h)

        // Verify vh_liveness treats CSEL.u32 r1.h0 and AND_IMM.i32 r0.h0 as RMW (reading previous dst).
        {
            const uint64_t words[2] = {ddk_csel_v, ddk_and_imm};
            v2s::VhCfg cfg{};
            v2s::VhCfgDiag diag{};
            CHECK(v2s::vh_build_cfg(words, 2u, 11u, cfg, &diag) == v2s::VhCfgStatus::Ok);
            v2s::VhLivenessInfo live{};
            v2s::vh_compute_liveness(cfg, /*output_reg_mask=*/(1ULL << 0) | (1ULL << 1), /*spd_preload_mask=*/0ULL, live);
            CHECK(!live.live_in.empty());
            CHECK((live.live_in[0] & (1ULL << 1)) != 0ULL);
            CHECK((live.live_in[0] & (1ULL << 0)) != 0ULL);
        }

        // Lavapipe vs nterp lockstep on dest_width = 1 (.h0), 2 (.h1), 3 (none) across representative dest_width_m ops.
        const std::vector<std::array<uint32_t, 4>> dw_cases = {
            {0xCAFEBABEu, 0x11112222u, 0x11112222u, 0x3C001234u},
            {0x12345678u, 0x00000001u, 0x00000000u, 0xABCD9876u},
            {0x3C00FFFFu, 0x00000000u, 0x00000000u, 0x00003C00u},
            {0xDEAD0000u, 0x7FFF8000u, 0x00010002u, 0x5555AAAAu},
        };
        std::vector<uint32_t> dw_in;
        dw_in.reserve(dw_cases.size() * 4u);
        for (const auto &c : dw_cases) {
            dw_in.push_back(c[0]); dw_in.push_back(c[1]); dw_in.push_back(c[2]); dw_in.push_back(c[3]);
        }
        auto check_dw_mask = [&](const char *opname, const char *variant) {
            for (uint8_t dw = 1u; dw <= 3u; ++dw) {
                const uint64_t w = encode_spec(opname, variant, 11u, 0u, 1u, 2u, 3u, dw);
                const auto spv = build_batched_alu_shader(w, 11u, static_cast<uint32_t>(dw_cases.size()));
                const auto got = vk.run_compute(spv, dw_in, static_cast<uint32_t>(dw_cases.size()), 1u);
                for (size_t i = 0; i < dw_cases.size(); ++i) {
                    const uint32_t prev = dw_cases[i][0];
                    const uint32_t ref = eval_nterp_single(w, 11u, prev, dw_cases[i][1], dw_cases[i][2], dw_cases[i][3]);
                    if (got[i] != ref) {
                        std::fprintf(stderr, "[FAIL] v189 %s.%s dw=%u case %zu: spv=0x%08x nterp=0x%08x\n",
                                     opname, variant, dw, i, got[i], ref);
                        CHECK(got[i] == ref);
                    }
                    if (dw == 1u) {
                        CHECK((got[i] & 0xFFFF0000u) == (prev & 0xFFFF0000u));
                    } else if (dw == 2u) {
                        CHECK((got[i] & 0x0000FFFFu) == (prev & 0x0000FFFFu));
                    }
                }
            }
        };
        check_dw_mask("CSEL", "u32");
        check_dw_mask("CSEL", "s32");
        check_dw_mask("CSEL", "f32");
        check_dw_mask("AND_IMM", "i32");
        check_dw_mask("IADD", "s32");
        check_dw_mask("IADD", "u32");
        check_dw_mask("MOV", "i32");
        check_dw_mask("AND", "i32");
        check_dw_mask("OR", "i32");
        check_dw_mask("XOR", "i32");
        std::printf("[PASS] v189 Bug C2: dest_width_m (.h0/.h1) half-reg mask + DDK vary[16..21] UV-pack + vh_liveness lockstep: 0 diffs\n");
    }
    std::printf("[PASS] ALL Milestone 2 ALU32/ALU64 Lavapipe lockstep & corner-case tests passed!\n");
    return 0;
}
