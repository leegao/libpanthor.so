#include "analysis/vh_dom.h"
#include "analysis/vh_liveness.h"
#include "analysis/vh_structurize.h"
#include "frontend/vh_cfg.h"
#include "ir/spv_validate.h"
#include "vh_decode_gen.h"

#include "nterp/nterp.h"
#include "nterp/nterp_control_flow.h"
#include "nterp/nterp_warp.h"
#include "nterp_eval_gen.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <string_view>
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
        app.pApplicationName = "test_valhall2spirv_m3_cfg";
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

        // Persistent reusable I/O buffers + descriptor pool + command buffer for high-speed lockstep runs.
        CHECK(alloc_ssbo(512u, in_buf_, in_mem_));
        CHECK(alloc_ssbo(512u, out_buf_, out_mem_));
        CHECK(map_mem_(device_, in_mem_, 0, 512u, 0, &in_mapped_) == VK_SUCCESS);
        CHECK(map_mem_(device_, out_mem_, 0, 512u, 0, &out_mapped_) == VK_SUCCESS);

        VkDescriptorPoolSize pool_sz{};
        pool_sz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_sz.descriptorCount = 2;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_sz;
        CHECK(create_dp_(device_, &dpci, nullptr, &desc_pool_) == VK_SUCCESS);

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl_;
        CHECK(alloc_ds_(device_, &dsai, &desc_set_) == VK_SUCCESS);

        VkDescriptorBufferInfo dbi[2]{};
        dbi[0].buffer = in_buf_;
        dbi[0].offset = 0;
        dbi[0].range = 512u;
        dbi[1].buffer = out_buf_;
        dbi[1].offset = 0;
        dbi[1].range = 512u;
        VkWriteDescriptorSet writes[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = desc_set_;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &dbi[i];
        }
        update_ds_(device_, 2, writes, 0, nullptr);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        CHECK(alloc_cmd_(device_, &cbai, &cmd_buf_) == VK_SUCCESS);

        return true;
    }

    ~LavapipeComputeRunner() {
        if (device_) {
            if (cmd_buf_) free_cmd_(device_, cmd_pool_, 1, &cmd_buf_);
            if (desc_pool_) destroy_dp_(device_, desc_pool_, nullptr);
            if (in_mapped_) unmap_mem_(device_, in_mem_);
            if (out_mapped_) unmap_mem_(device_, out_mem_);
            if (in_buf_) destroy_buf_(device_, in_buf_, nullptr);
            if (out_buf_) destroy_buf_(device_, out_buf_, nullptr);
            if (in_mem_) free_mem_(device_, in_mem_, nullptr);
            if (out_mem_) free_mem_(device_, out_mem_, nullptr);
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
                                      uint32_t out_count) {
        std::memset(in_mapped_, 0, 512u);
        std::memcpy(in_mapped_, in_data.data(), std::min<size_t>(512u, in_data.size() * sizeof(uint32_t)));
        std::memset(out_mapped_, 0xCC, 512u);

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

        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        CHECK(begin_cmd_(cmd_buf_, &cbbi) == VK_SUCCESS);
        cmd_bind_pipe_(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        cmd_bind_ds_(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_set_, 0, nullptr);
        cmd_dispatch_(cmd_buf_, 1, 1, 1);
        CHECK(end_cmd_(cmd_buf_) == VK_SUCCESS);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_buf_;
        CHECK(queue_submit_(queue_, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
        CHECK(queue_wait_(queue_) == VK_SUCCESS);

        std::vector<uint32_t> out(out_count, 0u);
        std::memcpy(out.data(), out_mapped_, out_count * sizeof(uint32_t));

        destroy_pipe_(device_, pipe, nullptr);
        destroy_sm_(device_, sm, nullptr);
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

    bool alloc_ssbo(VkDeviceSize sz, VkBuffer &buf, VkDeviceMemory &mem) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (create_buf_(device_, &bci, nullptr, &buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        get_buf_req_(device_, buf, &mr);
        VkPhysicalDeviceMemoryProperties mp{};
        get_mem_props_(phys_, &mp);

        uint32_t mem_type = UINT32_MAX;
        const VkMemoryPropertyFlags want =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((mr.memoryTypeBits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & want) == want)) {
                mem_type = i;
                break;
            }
        }
        if (mem_type == UINT32_MAX) return false;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mem_type;
        if (alloc_mem_(device_, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        return bind_buf_mem_(device_, buf, mem, 0) == VK_SUCCESS;
    }

    void *lib_ = nullptr;
    PFN_vkGetInstanceProcAddr get_inst_proc_ = nullptr;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkBuffer in_buf_ = VK_NULL_HANDLE, out_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory in_mem_ = VK_NULL_HANDLE, out_mem_ = VK_NULL_HANDLE;
    void *in_mapped_ = nullptr, *out_mapped_ = nullptr;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet desc_set_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf_ = VK_NULL_HANDLE;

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
};

// ---------------------------------------------------------------------------
// Reference src/nterp single-lane CFG execution oracle
// ---------------------------------------------------------------------------
std::vector<uint32_t> run_nterp_program(const std::vector<uint64_t> &words,
                                        uint8_t gpu_arch,
                                        const std::vector<uint32_t> &init_regs,
                                        uint64_t preload_mask,
                                        uint64_t output_mask,
                                        uint32_t max_steps = 4096u) {
    nterp::NterpWarpState warp{};
    warp.num_lanes = 1u;
    warp.active_mask = 1u;
    warp.gpu_arch = gpu_arch;
    warp.pc = 0u;
    for (uint32_t r = 0u; r < 64u && r < init_regs.size(); ++r) {
        if ((preload_mask >> r) & 1ULL) {
            warp.gpr[0][r] = init_regs[r];
        }
    }
    for (uint32_t u = 0u; u < 64u && (64u + u) < init_regs.size(); ++u) {
        warp.fau_uniforms[u] = init_regs[64u + u];
    }

    const uint64_t code_bytes = static_cast<uint64_t>(words.size()) * 8ull;
    uint32_t steps = 0u;
    while (warp.pc < code_bytes && steps < max_steps) {
        const uint32_t idx = static_cast<uint32_t>(warp.pc / 8ull);
        nterp::NterpInsn insn{};
        CHECK(nterp::nterp_decode(words[idx], gpu_arch, &insn) == nterp::NTERP_FAULT_NONE);
        const nterp::NterpEvalRule &rule = nterp::kNterpEvalRules[insn.opcode];
        if (rule.op == nterp::NTERP_EOP_BRANCH) {
            int32_t raw_off = static_cast<int32_t>(insn.imm32 & 0x07FFFFFFu);
            if (raw_off & 0x04000000) raw_off |= ~0x07FFFFFF;
            const bool is_z = (rule.op_flags & 1u) ? true :
                              ((rule.op_flags & 2u) ? false : (((insn.raw >> 36) & 1u) != 0));
            const int32_t rel = (rule.op_flags & 4u) ? (raw_off + 1) : raw_off;
            uint32_t cv = nterp::nterp_read_src32(warp, 0u, insn.src[0], insn.fau_page);
            if ((rule.op_flags & 4u) != 0u) {
                const uint8_t comb = static_cast<uint8_t>((insn.raw >> 37) & 7u);
                switch (comb) {
                    case 1u: cv = cv & 0xFFFFu; break;
                    case 2u: cv = cv >> 16; break;
                    case 3u: cv = ((cv & 0xFFFFu) != 0u && (cv >> 16) != 0u) ? 1u : 0u; break;
                    case 4u: cv = cv & 0x00010001u; break;
                    default: break;
                }
            }
            const bool take = is_z ? (cv == 0u) : (cv != 0u);
            if (take) {
                warp.pc = static_cast<uint64_t>(static_cast<int64_t>(warp.pc) + static_cast<int64_t>(rel) * 8ll);
            } else {
                warp.pc += 8ull;
            }
        } else {
            if (rule.dispatch == nterp::NTERP_EDISP_ALU32 || rule.dispatch == nterp::NTERP_EDISP_ALU64) {
                nterp::nterp_eval_alu_warp(warp, insn);
            }
            warp.pc += 8ull;
        }
        ++steps;
        if (insn.flow == 15u) break;
    }

    std::vector<uint32_t> out;
    uint64_t om = output_mask;
    while (om != 0ULL) {
        const uint32_t r = static_cast<uint32_t>(__builtin_ctzll(om));
        om &= (om - 1ULL);
        out.push_back(warp.gpr[0][r]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Valhall v11 instruction encoders (verified against vh_decode_gen.cpp)
// ---------------------------------------------------------------------------
uint64_t enc_nop(uint8_t flow = 0u) {
    return 0x0000c00000000000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59);
}

uint64_t enc_mov_i32(uint8_t dst, uint8_t src0, uint8_t flow = 0u) {
    return 0x0091c00000000000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (static_cast<uint64_t>(dst & 0x3Fu) << 40) | src0;
}

uint64_t enc_iadd_u32(uint8_t dst, uint8_t src0, uint8_t src1, uint8_t flow = 0u) {
    return 0x00a0c00000000000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (static_cast<uint64_t>(dst & 0x3Fu) << 40) |
           (static_cast<uint64_t>(src1) << 8) | src0;
}

uint64_t enc_iadd_imm_i32(uint8_t dst, uint8_t src0, int32_t imm32, uint8_t flow = 0u) {
    return 0x0110c00000000000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (static_cast<uint64_t>(dst & 0x3Fu) << 40) |
           (static_cast<uint64_t>(static_cast<uint32_t>(imm32)) << 8) | src0;
}

uint64_t enc_icmp_s32(uint8_t dst, uint8_t src0, uint8_t src1, uint8_t cmpf, uint8_t flow = 0u) {
    return 0x00f8c00000c00000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (static_cast<uint64_t>(dst & 0x3Fu) << 40) |
           (static_cast<uint64_t>(cmpf & 7u) << 32) |
           (static_cast<uint64_t>(src1) << 8) | src0;
}

uint64_t enc_branch(uint8_t src0, int32_t rel_from_next, bool is_z, uint8_t comb = 0u, uint8_t flow = 0u) {
    return 0x001fc00000000000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (static_cast<uint64_t>(comb & 7u) << 37) |
           (static_cast<uint64_t>(is_z ? 1u : 0u) << 36) |
           (static_cast<uint64_t>(static_cast<uint32_t>(rel_from_next) & 0x07FFFFFFu) << 8) | src0;
}

uint64_t enc_jmp(int32_t rel_from_next, uint8_t flow = 0u) {
    // Valhall unconditional branch: BRANCHZ with inline constant 0xC0 (= 0).
    return enc_branch(0xC0u, rel_from_next, true, 0u, flow);
}

void verify_lockstep(LavapipeComputeRunner &runner,
                     const char *name,
                     const std::vector<uint64_t> &prog,
                     const std::vector<std::vector<uint32_t>> &inputs,
                     const v2s::VhCfgTranslateOptions &opts,
                     v2s::VhCfgTranslateStats *out_stats = nullptr) {
    std::vector<uint32_t> spv;
    v2s::VhCfgTranslateStats stats{};
    v2s::VhCfgDiag diag{};
    v2s::VhCfgTranslateOptions run_opts = opts;
    run_opts.validate_spirv = true;
    const v2s::VhCfgStatus st = v2s::vh_translate_compute_cfg(
        prog.data(), prog.size(), run_opts, spv, &stats, &diag);
    if (st != v2s::VhCfgStatus::Ok) {
        std::fprintf(stderr, "[FAIL] %s: translate/spirv-val failed (status=%u pc=%u): %s\n",
                     name, static_cast<unsigned>(st), diag.fault_pc, diag.message.c_str());
        std::abort();
    }
    if (out_stats) *out_stats = stats;

    const uint32_t out_cnt = static_cast<uint32_t>(__builtin_popcountll(opts.output_reg_mask));
    for (size_t idx = 0u; idx < inputs.size(); ++idx) {
        const auto expected = run_nterp_program(
            prog, opts.gpu_arch, inputs[idx], opts.spd_preload_mask, opts.output_reg_mask);
        const auto actual = runner.run_compute(spv, inputs[idx], out_cnt);
        if (expected != actual) {
            std::fprintf(stderr, "[FAIL] %s input[%zu] lockstep mismatch!\n", name, idx);
            for (uint32_t k = 0u; k < out_cnt; ++k) {
                if (expected[k] != actual[k]) {
                    std::fprintf(stderr, "  out[%u]: nterp=0x%08x vs lavapipe=0x%08x\n",
                                 k, expected[k], actual[k]);
                }
            }
            std::abort();
        }
    }
}

void test_pass1_bounds_and_errors() {
    v2s::VhCfg cfg{};
    v2s::VhCfgDiag diag{};

    // Empty shader
    CHECK(v2s::vh_build_cfg(nullptr, 0u, 11u, cfg, &diag) == v2s::VhCfgStatus::ErrIllegalEncoding);

    // Illegal encoding at PC 1
    std::vector<uint64_t> bad_enc = {enc_nop(), 0xFFFFFFFFFFFFFFFFULL};
    CHECK(v2s::vh_build_cfg(bad_enc.data(), bad_enc.size(), 11u, cfg, &diag) ==
          v2s::VhCfgStatus::ErrIllegalEncoding);
    CHECK(diag.fault_pc == 1u);

    // Out-of-bounds positive branch target
    std::vector<uint64_t> oob_pos = {enc_branch(0u, 10, true), enc_nop(15u)};
    CHECK(v2s::vh_build_cfg(oob_pos.data(), oob_pos.size(), 11u, cfg, &diag) ==
          v2s::VhCfgStatus::ErrIllegalEncoding);
    CHECK(diag.fault_pc == 0u);

    // Out-of-bounds negative branch target
    std::vector<uint64_t> oob_neg = {enc_branch(0u, -5, true), enc_nop(15u)};
    CHECK(v2s::vh_build_cfg(oob_neg.data(), oob_neg.size(), 11u, cfg, &diag) ==
          v2s::VhCfgStatus::ErrIllegalEncoding);
    CHECK(diag.fault_pc == 0u);

    // Over 1 MB limit
    uint64_t dummy = enc_nop(15u);
    CHECK(v2s::vh_build_cfg(&dummy, v2s::kVhMaxShaderWords + 1u, 11u, cfg, &diag) ==
          v2s::VhCfgStatus::ErrLimitExceeded);

    std::printf("[PASS] test_pass1_bounds_and_errors\n");
}

void test_pass3_hybrid_ssa_and_preload(LavapipeComputeRunner &runner) {
    // 1. Single-block straight-line program: cross_mask MUST be 0 (0 OpVariable Function!)
    //    r6 = r0 + r1; r7 = r6 + r2; r3 = r7 + 100; FLOW_END
    std::vector<uint64_t> straight = {
        enc_iadd_u32(6u, 0u, 1u),
        enc_iadd_u32(7u, 6u, 2u),
        enc_iadd_imm_i32(3u, 7u, 100, 15u),
    };
    v2s::VhCfgTranslateOptions opts{};
    opts.spd_preload_mask = 0x07ULL;  // r0, r1, r2
    opts.output_reg_mask = (1ULL << 3);
    v2s::VhCfgTranslateStats stats{};
    verify_lockstep(runner, "straight_pure_ssa", straight,
                    {{10u, 20u, 30u}, {0xFFFFFFFFu, 2u, 5u}}, opts, &stats);
    CHECK(stats.num_blocks == 1u);
    CHECK(stats.cross_mask == 0ULL);
    CHECK(stats.num_func_vars == 0u);
    CHECK(stats.num_ssa_forwards >= 2u);
    CHECK(stats.num_irreducible_fallbacks == 0u);

    // 2. Diamond with block-local temporary r6 (should NOT allocate OpVariable for r6!)
    //    PC0: BRANCHZ r0 -> PC3 (else)
    //    PC1: r6 = r1 + r2
    //    PC2: r3 = r6 + 10; JMP -> PC5
    //    PC3: r6 = r1 + 99
    //    PC4: r3 = r6 + 1
    //    PC5: r4 = r3 + r2; FLOW_END
    std::vector<uint64_t> diamond_ssa = {
        enc_branch(0u, 2, true),            // PC0: if r0==0 goto PC3
        enc_iadd_u32(6u, 1u, 2u),           // PC1: r6 = r1 + r2
        enc_iadd_imm_i32(3u, 6u, 10),       // PC2: r3 = r6 + 10
        enc_jmp(2),                         // PC3: goto PC6
        enc_iadd_imm_i32(6u, 1u, 99),       // PC4: r6 = r1 + 99
        enc_iadd_imm_i32(3u, 6u, 1),        // PC5: r3 = r6 + 1
        enc_iadd_u32(4u, 3u, 2u, 15u),      // PC6: r4 = r3 + r2; END
    };
    // Fix PC0 target to PC4 (rel_from_next = 4 - 1 = 3)
    diamond_ssa[0] = enc_branch(0u, 3, true);

    opts.spd_preload_mask = 0x07ULL;  // r0, r1, r2
    opts.output_reg_mask = (1ULL << 4);
    verify_lockstep(runner, "diamond_hybrid_ssa", diamond_ssa,
                    {{0u, 5u, 7u}, {1u, 5u, 7u}, {42u, 100u, 200u}}, opts, &stats);
    CHECK(((stats.cross_mask >> 6) & 1ULL) == 0ULL);  // r6 is block-local -> pure SSA!
    CHECK(((stats.cross_mask >> 3) & 1ULL) == 1ULL);  // r3 crosses into merge -> OpVariable!
    CHECK(stats.num_func_vars == static_cast<uint32_t>(__builtin_popcountll(stats.cross_mask)));
    CHECK(stats.num_reducible_selections == 1u);
    CHECK(stats.num_irreducible_fallbacks == 0u);

    std::printf("[PASS] test_pass3_hybrid_ssa_and_preload (cross=0x%llx, vars=%u, fwd=%u)\n",
                static_cast<unsigned long long>(stats.cross_mask), stats.num_func_vars,
                stats.num_ssa_forwards);
}

void test_reducible_diamonds_and_cmp(LavapipeComputeRunner &runner) {
    v2s::VhCfgTranslateOptions opts{};
    opts.spd_preload_mask = 0x0FULL;
    opts.output_reg_mask = 0x0FULL;
    opts.debug_symbols = true;

    // 1. All 5 Valhall branch combine modes x both polarities (BRANCHZ / BRANCHNZ)
    for (uint8_t comb = 0u; comb <= 4u; ++comb) {
        for (int z = 0; z < 2; ++z) {
            std::vector<uint64_t> prog = {
                enc_branch(0u, 2, z != 0, comb),  // PC0: cond -> PC3
                enc_iadd_imm_i32(1u, 1u, 111),    // PC1: fallthrough
                enc_jmp(1),                       // PC2: -> PC4
                enc_iadd_imm_i32(1u, 1u, 222),    // PC3: taken
                enc_nop(15u),                     // PC4: merge + END
            };
            v2s::VhCfgTranslateStats stats{};
            verify_lockstep(runner, "branch_comb_polarity", prog,
                            {
                                {0x00000000u, 10u, 0u, 0u},
                                {0x00000001u, 10u, 0u, 0u},
                                {0x00010000u, 10u, 0u, 0u},
                                {0x00010001u, 10u, 0u, 0u},
                                {0x00020000u, 10u, 0u, 0u},
                                {0xFFFF0000u, 10u, 0u, 0u},
                                {0x0000FFFFu, 10u, 0u, 0u},
                            },
                            opts, &stats);
            CHECK(stats.num_irreducible_fallbacks == 0u);
        }
    }

    // 2. ICMP.s32 (.eq=0, .gt=1, .ge=2, .ne=3, .lt=4, .le=5) -> BRANCHZ
    for (uint8_t cmpf = 0u; cmpf <= 5u; ++cmpf) {
        std::vector<uint64_t> prog = {
            enc_icmp_s32(3u, 0u, 1u, cmpf),  // PC0: r3 = cmp(r0, r1)
            enc_branch(3u, 2, true),         // PC1: if r3==0 goto PC4
            enc_iadd_imm_i32(2u, 2u, 10),    // PC2
            enc_jmp(1),                      // PC3 -> PC5
            enc_iadd_imm_i32(2u, 2u, 20),    // PC4
            enc_nop(15u),                    // PC5
        };
        v2s::VhCfgTranslateStats stats{};
        verify_lockstep(runner, "icmp_branchz", prog,
                        {
                            {5u, 5u, 1u, 0u},
                            {3u, 5u, 1u, 0u},
                            {7u, 5u, 1u, 0u},
                            {0xFFFFFFFFu, 1u, 1u, 0u},  // -1 vs +1 signed
                        },
                        opts, &stats);
        CHECK(stats.num_irreducible_fallbacks == 0u);
    }

    // 3. Nested if/else sharing the SAME ipdom (tests nested OpSelectionMerge trampoline!)
    //    if (r0 != 0) { if (r1 != 0) { r2 += 100; } }  r2 += 1; END
    std::vector<uint64_t> nested_if = {
        enc_branch(0u, 2, true),          // PC0: if r0==0 goto PC3 (merge)
        enc_branch(1u, 1, true),          // PC1: if r1==0 goto PC3 (same merge!)
        enc_iadd_imm_i32(2u, 2u, 100),    // PC2: r2 += 100
        enc_iadd_imm_i32(2u, 2u, 1, 15u), // PC3: r2 += 1; END
    };
    v2s::VhCfgTranslateStats stats{};
    verify_lockstep(runner, "nested_if_shared_ipdom", nested_if,
                    {{0u, 0u, 5u, 0u}, {0u, 1u, 5u, 0u}, {1u, 0u, 5u, 0u}, {1u, 1u, 5u, 0u}},
                    opts, &stats);
    CHECK(stats.num_reducible_selections == 2u);
    CHECK(stats.num_irreducible_fallbacks == 0u);

    std::printf("[PASS] test_reducible_diamonds_and_cmp\n");
}

void test_loops_nested_break_continue_and_early_end(LavapipeComputeRunner &runner) {
    v2s::VhCfgTranslateOptions opts{};
    opts.spd_preload_mask = 0x1FULL;
    opts.output_reg_mask = 0x1FULL;

    // 1. Simple countdown loop: r1 = sum(1..r0)
    //    PC0: BRANCHZ r0 -> PC4 (exit)
    //    PC1: r1 = r1 + r0
    //    PC2: r0 = r0 + (-1)
    //    PC3: BRANCHNZ r0 -> PC1 (back-edge)
    //    PC4: NOP.end
    std::vector<uint64_t> simple_loop = {
        enc_branch(0u, 3, true),         // PC0: if r0==0 goto PC4
        enc_iadd_u32(1u, 1u, 0u),        // PC1: r1 += r0
        enc_iadd_imm_i32(0u, 0u, -1),    // PC2: r0 -= 1
        enc_branch(0u, -3, false),       // PC3: if r0!=0 goto PC1 (rel = 1 - 4 = -3)
        enc_nop(15u),                    // PC4: END
    };
    v2s::VhCfgTranslateStats stats{};
    verify_lockstep(runner, "simple_countdown_loop", simple_loop,
                    {{0u, 0u, 0u, 0u, 0u}, {1u, 0u, 0u, 0u, 0u}, {10u, 0u, 0u, 0u, 0u}, {25u, 7u, 0u, 0u, 0u}},
                    opts, &stats);
    CHECK(stats.num_natural_loops == 1u);
    CHECK(stats.num_reducible_loops == 1u);
    CHECK(stats.num_irreducible_fallbacks == 0u);

    // 2. Nested 2D loop: for (i = r0; i > 0; --i) for (j = r1; j > 0; --j) r2 += 1
    //    PC0: BRANCHZ r0 -> PC8
    //    PC1: r3 = r1               (outer header)
    //    PC2: BRANCHZ r3 -> PC6
    //    PC3: r2 = r2 + 1           (inner header)
    //    PC4: r3 = r3 - 1
    //    PC5: BRANCHNZ r3 -> PC3
    //    PC6: r0 = r0 - 1
    //    PC7: BRANCHNZ r0 -> PC1
    //    PC8: NOP.end
    std::vector<uint64_t> nested_loop = {
        enc_branch(0u, 7, true),         // PC0 -> PC8
        enc_mov_i32(3u, 1u),             // PC1: r3 = r1
        enc_branch(3u, 3, true),         // PC2 -> PC6
        enc_iadd_imm_i32(2u, 2u, 1),     // PC3: r2 += 1
        enc_iadd_imm_i32(3u, 3u, -1),    // PC4: r3 -= 1
        enc_branch(3u, -3, false),       // PC5 -> PC3
        enc_iadd_imm_i32(0u, 0u, -1),    // PC6: r0 -= 1
        enc_branch(0u, -7, false),       // PC7 -> PC1
        enc_nop(15u),                    // PC8: END
    };
    verify_lockstep(runner, "nested_2d_loop", nested_loop,
                    {{0u, 5u, 0u, 0u, 0u}, {4u, 0u, 0u, 0u, 0u}, {4u, 6u, 10u, 0u, 0u}},
                    opts, &stats);
    CHECK(stats.num_natural_loops == 2u);
    CHECK(stats.num_reducible_loops == 2u);
    CHECK(stats.num_irreducible_fallbacks == 0u);

    // 3. Loop with BOTH `continue` (multi-latch -> synthetic latch!) AND `break`:
    //    while (r0 != 0) {
    //      r0 -= 1;
    //      if (r0 == r3) break;
    //      if (r0 == r4) continue;   // 2nd back-edge to PC0 -> synthetic latch!
    //      r1 += r0;
    //    }
    //    PC0: BRANCHZ r0 -> PC9 (exit)
    //    PC1: r0 = r0 - 1
    //    PC2: r2 = ICMP.s32.eq(r0, r3)
    //    PC3: BRANCHNZ r2 -> PC9 (break)
    //    PC4: r2 = ICMP.s32.eq(r0, r4)
    //    PC5: BRANCHNZ r2 -> PC0 (continue latch #1!)
    //    PC6: r1 = r1 + r0
    //    PC7: JMP -> PC0         (normal latch #2!)
    //    PC8: NOP (unused -> tighten to PC8 exit)
    std::vector<uint64_t> break_cont_loop = {
        enc_branch(0u, 7, true),         // PC0: if r0==0 goto PC8
        enc_iadd_imm_i32(0u, 0u, -1),    // PC1: r0 -= 1
        enc_icmp_s32(2u, 0u, 3u, 0u),    // PC2: r2 = (r0 == r3)
        enc_branch(2u, 4, false),        // PC3: if r2!=0 goto PC8 (break)
        enc_icmp_s32(2u, 0u, 4u, 0u),    // PC4: r2 = (r0 == r4)
        enc_branch(2u, -6, false),       // PC5: if r2!=0 goto PC0 (continue)
        enc_iadd_u32(1u, 1u, 0u),        // PC6: r1 += r0
        enc_jmp(-8),                     // PC7: goto PC0 (latch #2)
        enc_nop(15u),                    // PC8: END
    };
    verify_lockstep(runner, "loop_break_continue_synth_latch", break_cont_loop,
                    {
                        {10u, 0u, 0u, 99u, 5u},  // skips 5 via continue, runs to 0
                        {10u, 0u, 0u, 3u, 7u},   // skips 7, breaks at 3
                        {0u, 42u, 0u, 3u, 7u},   // 0 trips
                    },
                    opts, &stats);
    CHECK(stats.num_natural_loops == 1u);
    CHECK(stats.num_synthetic_latches == 1u);
    CHECK(stats.num_reducible_loops == 1u);
    CHECK(stats.num_irreducible_fallbacks == 0u);

    // 4. Early FLOW_END inside a loop
    //    PC0: BRANCHZ r0 -> PC6
    //    PC1: r1 = r1 + r0
    //    PC2: r2 = ICMP.s32.eq(r0, r3)
    //    PC3: BRANCHZ r2 -> PC5
    //    PC4: r4 = r1 + 777; FLOW_END  (early return inside loop!)
    //    PC5: r0 = r0 - 1; (followed by PC6: JMP -> PC0)
    //    PC7: r4 = r1 + 1; FLOW_END
    std::vector<uint64_t> early_end_loop = {
        enc_branch(0u, 6, true),          // PC0: if r0==0 goto PC7
        enc_iadd_u32(1u, 1u, 0u),         // PC1: r1 += r0
        enc_icmp_s32(2u, 0u, 3u, 0u),     // PC2: r2 = (r0 == r3)
        enc_branch(2u, 1, true),          // PC3: if r2==0 goto PC5
        enc_iadd_imm_i32(4u, 1u, 777, 15u), // PC4: r4 = r1 + 777; FLOW_END
        enc_iadd_imm_i32(0u, 0u, -1),     // PC5: r0 -= 1
        enc_jmp(-7),                      // PC6: goto PC0
        enc_iadd_imm_i32(4u, 1u, 1, 15u), // PC7: r4 = r1 + 1; FLOW_END
    };
    verify_lockstep(runner, "early_flow_end_in_loop", early_end_loop,
                    {{6u, 0u, 0u, 3u, 0u}, {6u, 0u, 0u, 99u, 0u}, {0u, 5u, 0u, 3u, 0u}},
                    opts, &stats);
    CHECK(stats.num_natural_loops == 1u);
    CHECK(stats.num_irreducible_fallbacks == 1u);  // 2-exit loop (early FLOW_END + normal exit)

    std::printf("[PASS] test_loops_nested_break_continue_and_early_end\n");
}

void test_irreducible_two_entry_loop(LavapipeComputeRunner &runner) {
    // Classic 2-entry irreducible loop:
    //   B0 (PC0): if (r0 == 0) goto B1 (PC1) else goto B2 (PC4)
    //   B1 (PC1..3): r1 += 3; r2 -= 1; if (r2 != 0) goto B2 (PC4) else goto B3 (PC7)
    //   B2 (PC4..6): r1 += 7; r2 -= 1; if (r2 != 0) goto B1 (PC1) else goto B3 (PC7)
    //   B3 (PC7):    NOP.end
    std::vector<uint64_t> irred = {
        enc_branch(0u, 3, false),        // PC0: if r0!=0 goto PC4 (B2), else fallthrough PC1 (B1)
        enc_iadd_imm_i32(1u, 1u, 3),     // PC1 (B1): r1 += 3
        enc_iadd_imm_i32(2u, 2u, -1),    // PC2: r2 -= 1
        enc_branch(2u, 3, true),         // PC3: if r2==0 goto PC7 (B3), else fallthrough PC4 (B2)
        enc_iadd_imm_i32(1u, 1u, 7),     // PC4 (B2): r1 += 7
        enc_iadd_imm_i32(2u, 2u, -1),    // PC5: r2 -= 1
        enc_branch(2u, -6, false),       // PC6: if r2!=0 goto PC1 (B1), else fallthrough PC7 (B3)
        enc_nop(15u),                    // PC7 (B3): END
    };

    v2s::VhCfgTranslateOptions opts{};
    opts.spd_preload_mask = 0x07ULL;
    opts.output_reg_mask = 0x07ULL;
    opts.debug_symbols = true;

    v2s::VhCfgTranslateStats stats{};
    verify_lockstep(runner, "irreducible_two_entry_loop", irred,
                    {
                        {0u, 100u, 1u},
                        {1u, 100u, 1u},
                        {0u, 100u, 5u},
                        {1u, 100u, 5u},
                        {0u, 0u, 12u},
                        {1u, 0u, 12u},
                    },
                    opts, &stats);
    CHECK(stats.is_irreducible == true);
    CHECK(stats.num_irreducible_fallbacks == 1u);

    std::printf("[PASS] test_irreducible_two_entry_loop (blocks=%u, irred_fallback=%u, vars=%u)\n",
                stats.num_blocks, stats.num_irreducible_fallbacks, stats.num_func_vars);
}

/**
 * Batch lockstep verification mode invoked by tools/verify/fuzz_valhall2spirv.py
 * and tools/verify/ddmin.py.
 *
 * File format (binary):
 *   repeated records:
 *     uint32_t num_words
 *     uint32_t num_in_regs (up to 64)
 *     uint64_t preload_mask
 *     uint64_t output_mask
 *     uint32_t trip_guard
 *     uint32_t flags (bit0=validate_spirv, bit1=run_lavapipe)
 *     uint64_t words[num_words]
 *     uint32_t init_regs[num_in_regs]
 */
int run_batch_lockstep(const char *path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "batch-lockstep: cannot open %s\n", path);
        return 2;
    }

    LavapipeComputeRunner runner;
    bool runner_ready = false;

    uint32_t total = 0u;
    uint32_t validated = 0u;
    uint32_t executed_vk = 0u;
    uint32_t reducible_cnt = 0u;
    uint32_t irred_cnt = 0u;
    uint32_t corpus_ok = 0u;
    uint32_t corpus_rejected = 0u;

    while (true) {
        uint32_t hdr32[2] = {};
        if (!ifs.read(reinterpret_cast<char *>(hdr32), sizeof(hdr32))) break;
        const uint32_t nw = hdr32[0];
        const uint32_t nr = hdr32[1];

        uint64_t masks[2] = {};
        uint32_t tail32[2] = {};
        if (!ifs.read(reinterpret_cast<char *>(masks), sizeof(masks)) ||
            !ifs.read(reinterpret_cast<char *>(tail32), sizeof(tail32))) {
            std::fprintf(stderr, "batch-lockstep: truncated record %u\n", total);
            return 2;
        }
        std::vector<uint64_t> words(nw);
        std::vector<uint32_t> init_regs(nr);
        if (!ifs.read(reinterpret_cast<char *>(words.data()), nw * sizeof(uint64_t)) ||
            !ifs.read(reinterpret_cast<char *>(init_regs.data()), nr * sizeof(uint32_t))) {
            std::fprintf(stderr, "batch-lockstep: truncated payload %u\n", total);
            return 2;
        }

        const bool do_val = (tail32[1] & 1u) != 0u;
        const bool do_vk = (tail32[1] & 2u) != 0u;
        const bool allow_clean_reject = (tail32[1] & 4u) != 0u;
        uint8_t gpu_arch = static_cast<uint8_t>((tail32[1] >> 8) & 0xFFu);
        if (gpu_arch == 0u) gpu_arch = 11u;

        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = gpu_arch;
        opts.spd_preload_mask = masks[0];
        opts.output_reg_mask = masks[1];
        opts.fuzzer_trip_guard = tail32[0];
        opts.validate_spirv = do_val;
        if (allow_clean_reject) {
            opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
            opts.srt_ssbo_count = 4u;
            opts.wls_size_bytes = 4096u;
            opts.tls_size_bytes = 4096u;
        }

        std::vector<uint32_t> spv;
        v2s::VhCfgTranslateStats stats{};
        v2s::VhCfgDiag diag{};
        const v2s::VhCfgStatus st = v2s::vh_translate_compute_cfg(
            words.data(), words.size(), opts, spv, &stats, &diag);
        if (st != v2s::VhCfgStatus::Ok) {
            if (allow_clean_reject &&
                (st == v2s::VhCfgStatus::ErrIllegalEncoding ||
                 st == v2s::VhCfgStatus::ErrUnsupportedOp ||
                 st == v2s::VhCfgStatus::ErrLimitExceeded)) {
                ++corpus_rejected;
                ++total;
                continue;
            }
            std::fprintf(stderr, "FAIL_CASE=%u REASON=translate_or_val status=%u pc=%u msg=%s\n",
                         total, static_cast<unsigned>(st), diag.fault_pc, diag.message.c_str());
            return 1;
        }
        if (allow_clean_reject) ++corpus_ok;
        if (do_val) ++validated;
        if (stats.num_irreducible_fallbacks > 0u) ++irred_cnt;
        else ++reducible_cnt;

        if (do_vk) {
            if (!runner_ready) {
                CHECK(runner.init());
                runner_ready = true;
            }
            const uint32_t out_cnt = static_cast<uint32_t>(__builtin_popcountll(opts.output_reg_mask));
            const auto expected = run_nterp_program(words, gpu_arch, init_regs, opts.spd_preload_mask, opts.output_reg_mask);
            const auto actual = runner.run_compute(spv, init_regs, out_cnt);
            if (expected != actual) {
                std::fprintf(stderr, "FAIL_CASE=%u REASON=lockstep_diff\n", total);
                for (uint32_t k = 0u; k < out_cnt; ++k) {
                    if (expected[k] != actual[k]) {
                        std::fprintf(stderr, "  out[%u]: nterp=0x%08x lavapipe=0x%08x\n",
                                     k, expected[k], actual[k]);
                    }
                }
                return 1;
            }
            ++executed_vk;
        }
        ++total;
    }

    std::printf("BATCH_OK total=%u validated=%u executed_vk=%u reducible=%u irreducible=%u corpus_ok=%u corpus_rejected=%u\n",
                total, validated, executed_vk, reducible_cnt, irred_cnt, corpus_ok, corpus_rejected);
    return 0;
}

}  // namespace


void test_v72_fuzzer_regressions(LavapipeComputeRunner &runner) {
    // Regression 1 (v72 fuzzer Shard 1 #3): RSHIFT_AND.v4i8 saturating shift parity
    // between src/nterp and valhall2spirv when shift amount >= lane width (8 bits).
    {
        const std::vector<uint64_t> words = {
            0x001fc09000000400ULL,
            0x00a24500000a0205ULL,
            0x00b543290205c005ULL,
            0x00b6830040030501ULL, // RSHIFT_AND.v4i8.h1 with out-of-range lane shifts
            0x001fc010000002c0ULL,
            0x0101c30000000100ULL,
            0x00b4c5095100c002ULL,
            0x00b5453b02060301ULL,
            0x7910c4fffffea7c0ULL,
        };
        const std::vector<uint32_t> init = {
            65536u, 2487209310u, 1487566069u, 2504513534u,
            64746769u, 3417051881u, 1818261773u
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.spd_preload_mask = 0x7FULL;
        opts.output_reg_mask = 0x7FULL;
        opts.validate_spirv = true;
        std::vector<uint32_t> spv;
        CHECK(v2s::vh_translate_compute_cfg(words.data(), words.size(), opts, spv) == v2s::VhCfgStatus::Ok);
        const auto expected = run_nterp_program(words, 11u, init, opts.spd_preload_mask, opts.output_reg_mask);
        const auto actual = runner.run_compute(spv, init, 7u);
        CHECK(expected == actual);
    }

    // Regression 2 (v72 fuzzer Shard 0 #43): Stage C VH_DEST_FULL32 f32 -> f16 narrowing
    // (dest_width = 1/2 -> h0/h1) preserving untouched halfword + liveness.
    {
        // FABS.f32.h1 r5, r0 (r0 = -2.5f = 0xc0200000 -> +2.5f -> f16 0x4100 in h1, preserve r5.h0 = 0x43d1)
        const std::vector<uint64_t> words = {
            0x78a485900000c000ULL, // FABS.f32.h1 r5, r0, flow=END
        };
        const std::vector<uint32_t> init = {
            0xc0200000u, 0u, 0u, 0u, 0u, 0x4ae743d1u
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.spd_preload_mask = 0x3FULL;
        opts.output_reg_mask = 0x3FULL;
        opts.validate_spirv = true;
        std::vector<uint32_t> spv;
        CHECK(v2s::vh_translate_compute_cfg(words.data(), words.size(), opts, spv) == v2s::VhCfgStatus::Ok);
        const auto expected = run_nterp_program(words, 11u, init, opts.spd_preload_mask, opts.output_reg_mask);
        const auto actual = runner.run_compute(spv, init, 6u);
        CHECK(expected == actual);
        CHECK(actual[5] == 0x410043d1u);
    }

    // Regression 3 (v72 fuzzer Shard 0 #21813 & Shard 1 #3284, ddmin-minimized):
    // Valhall register-discard bit (^rN, 0x40..0x7F) on CSEL.s32 src3 in vh_liveness.cpp.
    {
        const std::vector<uint64_t> words1 = { 0x7958440344030202ULL };
        const std::vector<uint32_t> init1 = {
            0x83c643a1u, 0x1a06b743u, 0x452b3b92u, 0xffffffffu,
            0x851dbe80u, 0x740a1330u, 0x8d76bb30u
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.spd_preload_mask = 0x7FULL;
        opts.output_reg_mask = 0x7FULL;
        opts.validate_spirv = true;
        std::vector<uint32_t> spv;
        CHECK(v2s::vh_translate_compute_cfg(words1.data(), words1.size(), opts, spv) == v2s::VhCfgStatus::Ok);
        const auto expected = run_nterp_program(words1, 11u, init1, opts.spd_preload_mask, opts.output_reg_mask);
        const auto actual = runner.run_compute(spv, init1, 7u);
        CHECK(expected == actual);
        CHECK(actual[4] == 0x851dbe80u);

        const std::vector<uint64_t> words2 = { 0x7958850445020102ULL };
        const std::vector<uint32_t> init2 = {
            0x1u, 0xa01e9c24u, 0xcd55f85cu, 0x28703c44u,
            0x3e504028u, 0xfbcf88f5u, 0xfe806fdau
        };
        spv.clear();
        CHECK(v2s::vh_translate_compute_cfg(words2.data(), words2.size(), opts, spv) == v2s::VhCfgStatus::Ok);
        const auto exp2 = run_nterp_program(words2, 11u, init2, opts.spd_preload_mask, opts.output_reg_mask);
        const auto act2 = runner.run_compute(spv, init2, 7u);
        CHECK(exp2 == act2);
        CHECK(act2[5] == 0xfbcf88f5u);
    }

    // Regression 4 (v72 fuzzer Shard 0 #2): ProbeTest ABI must reject memory ops
    // with ErrUnsupportedOp (never ErrInternal).
    {
        const std::vector<uint64_t> words = { 0x78617d0258008000ULL };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 10u;
        opts.abi_mode = v2s::VhComputeAbiMode::ProbeTest;
        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        const auto st = v2s::vh_translate_compute_cfg(words.data(), words.size(), opts, spv, nullptr, &diag);
        CHECK(st == v2s::VhCfgStatus::ErrUnsupportedOp);
    }

    std::printf("[PASS] test_v72_fuzzer_regressions (4 shrunk fuzzer bugs verified)\n");
}

int main(int argc, char **argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--batch-lockstep") {
        return run_batch_lockstep(argv[2]);
    }

    test_pass1_bounds_and_errors();

    LavapipeComputeRunner runner;
    CHECK(runner.init());

    test_pass3_hybrid_ssa_and_preload(runner);
    test_reducible_diamonds_and_cmp(runner);
    test_loops_nested_break_continue_and_early_end(runner);
    test_irreducible_two_entry_loop(runner);
    test_v72_fuzzer_regressions(runner);

    // v187 emit_dag_topo regression: acyclic shared-tail DAG (natural_loops == 0) where
    // two branches share a common intermediate tail block B3 -> B4. Must compile via
    // topological forward-branch lowering with num_irreducible_fallbacks == 0, pass
    // spirv-val, and match nterp on Lavapipe across all input combinations.
    {
        // B0 (PC0): if r0 == 0 goto B2 (PC4), else fallthrough B1 (PC1)
        // B1 (PC1..3): r3 += 10; if r1 == 0 goto B3 (PC7), else goto B4 (PC8)
        // B2 (PC4..6): r3 += 20; if r2 == 0 goto B3 (PC7), else goto B4 (PC8)
        // B3 (PC7):    r3 += 100 (shared tail, falls through to B4)
        // B4 (PC8):    r3 += 1; FLOW_END
        const std::vector<uint64_t> shared_tail_dag = {
            enc_branch(0u, 3, true),             // PC0: if r0==0 goto PC4 (B2)
            enc_iadd_imm_i32(3u, 3u, 10),        // PC1 (B1): r3 += 10
            enc_branch(1u, 4, true),             // PC2: if r1==0 goto PC7 (B3)
            enc_jmp(4),                          // PC3: goto PC8 (B4)
            enc_iadd_imm_i32(3u, 3u, 20),        // PC4 (B2): r3 += 20
            enc_branch(2u, 1, true),             // PC5: if r2==0 goto PC7 (B3)
            enc_jmp(1),                          // PC6: goto PC8 (B4)
            enc_iadd_imm_i32(3u, 3u, 100),       // PC7 (B3): r3 += 100
            enc_iadd_imm_i32(3u, 3u, 1, 15u),    // PC8 (B4): r3 += 1; FLOW_END
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.spd_preload_mask = 0x0FULL;
        opts.output_reg_mask = (1ULL << 3);
        v2s::VhCfgTranslateStats stats{};
        verify_lockstep(runner, "v187_emit_dag_topo_shared_tail", shared_tail_dag,
                        {
                            {0u, 0u, 0u, 5u}, // B0->B2->B3->B4: 5+20+100+1 = 126
                            {0u, 0u, 1u, 5u}, // B0->B2->B4:     5+20+1     = 26
                            {1u, 0u, 0u, 5u}, // B0->B1->B3->B4: 5+10+100+1 = 116
                            {1u, 1u, 0u, 5u}, // B0->B1->B4:     5+10+1     = 16
                        },
                        opts, &stats);
        CHECK(stats.num_natural_loops == 0u);
        CHECK(stats.num_irreducible_fallbacks == 0u);
        std::printf("[PASS] v187 emit_dag_topo shared-tail DAG (blocks=%u, irred=%u)\n",
                    stats.num_blocks, stats.num_irreducible_fallbacks);
    }

    std::printf("[ALL PASS] test_valhall2spirv_m3_cfg\n");
    return 0;
}
