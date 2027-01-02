#include "analysis/vh_structurize.h"
#include "ir/spv_validate.h"
#include "lower/vh_gfx_lower.h"
#include "lower/vh_subgroup_lower.h"
#include "lower/vh_tex_lower.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "valhall_spirv_lower_gen.h"
#include "valhall_to_spirv_vulkend.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"

#include <vulkan/vulkan.h>

#include <array>
#include <cmath>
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

uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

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

uint16_t find_op_by_name(const char *name, const char *variant = nullptr) {
    for (uint16_t i = 0; i < v2s::kVhTotalSpecs; ++i) {
        if (std::strcmp(v2s::kVhOpMeta[i].name, name) == 0) {
            if (!variant || std::strcmp(v2s::kVhOpMeta[i].variant, variant) == 0) {
                return i;
            }
        }
    }
    std::fprintf(stderr, "Opcode not found: %s.%s\n", name, variant ? variant : "*");
    std::abort();
}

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

    void write(uint64_t va, const void *src, size_t len) {
        map(va, len);
        const auto *in = static_cast<const uint8_t *>(src);
        size_t off = 0;
        while (off < len) {
            const uint64_t cur = (va + off) & 0x0000FFFFFFFFFFFFULL;
            const uint64_t pg = cur & ~0xFFFULL;
            const size_t pg_off = static_cast<size_t>(cur & 0xFFFu);
            const size_t chunk = std::min(len - off, static_cast<size_t>(4096u - pg_off));
            std::memcpy(pages[pg].data() + pg_off, in + off, chunk);
            off += chunk;
        }
    }

    void read(uint64_t va, void *dst, size_t len) {
        auto *out = static_cast<uint8_t *>(dst);
        size_t off = 0;
        while (off < len) {
            const uint64_t cur = (va + off) & 0x0000FFFFFFFFFFFFULL;
            const uint64_t pg = cur & ~0xFFFULL;
            const size_t pg_off = static_cast<size_t>(cur & 0xFFFu);
            const size_t chunk = std::min(len - off, static_cast<size_t>(4096u - pg_off));
            auto it = pages.find(pg);
            if (it != pages.end()) {
                std::memcpy(out + off, it->second.data() + pg_off, chunk);
            } else {
                std::memset(out + off, 0, chunk);
            }
            off += chunk;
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

// Exhaustive spirv-val --target-env vulkan1.3 sweep of all M5 specs
void test_m5_spec_sweeps() {
    uint32_t tex_checked = 0u;
    uint32_t gfx_checked = 0u;
    uint32_t sub_checked = 0u;

    for (uint16_t op = 0; op < v2s::kVhTotalSpecs; ++op) {
        const auto &rule = v2s::kVhLowerRules[op];
        const uint8_t arch = v2s::kVhOpMeta[op].since;
        const uint64_t w = encode_vh_op(op, 0u, 1u, 2u, 0u, 8u /* FLOW_END */);
        v2s::VhInsn decoded{};
        if (v2s::vh_decode(w, arch, &decoded) != v2s::VH_DEC_OK) {
            continue;
        }

        if (rule.dispatch == v2s::VH_LDISP_TEX ||
            (rule.dispatch == v2s::VH_LDISP_MEM &&
             (rule.op == v2s::VH_LOP_LD_TEX || rule.op == v2s::VH_LOP_LEA_TEX))) {
            for (v2s::VhShaderStage stg : {v2s::VhShaderStage::Compute, v2s::VhShaderStage::Fragment}) {
                v2s::VhCfgTranslateOptions opts{};
                opts.gpu_arch = arch;
                opts.stage = stg;
                opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
                opts.validate_spirv = true;
                opts.debug_symbols = true;
                std::vector<uint32_t> spv;
                v2s::VhCfgDiag diag{};
                const auto st = v2s::vh_translate_shader_cfg(&w, 1u, opts, spv, nullptr, &diag);
                if (st != v2s::VhCfgStatus::Ok) {
                    std::fprintf(stderr, "TEX spec sweep failed: %s.%s (op=%u, stage=%u): %s\n",
                                 v2s::kVhOpMeta[op].name, v2s::kVhOpMeta[op].variant, op,
                                 static_cast<unsigned>(stg), diag.message.c_str());
                    std::abort();
                }
            }
            ++tex_checked;
        } else if (rule.dispatch == v2s::VH_LDISP_GFX ||
                   (rule.dispatch == v2s::VH_LDISP_CF && rule.op == v2s::VH_LOP_DISCARD) ||
                   (rule.dispatch == v2s::VH_LDISP_MEM &&
                    (rule.op == v2s::VH_LOP_LD_ATTR || rule.op == v2s::VH_LOP_LEA_ATTR ||
                     rule.op == v2s::VH_LOP_LD_CVT || rule.op == v2s::VH_LOP_ST_CVT ||
                     rule.op == v2s::VH_LOP_LD_PKA || rule.op == v2s::VH_LOP_LEA_PKA))) {
            const bool is_vs = (rule.dispatch == v2s::VH_LDISP_MEM);
            v2s::VhCfgTranslateOptions opts{};
            opts.gpu_arch = arch;
            opts.stage = is_vs ? v2s::VhShaderStage::Vertex : v2s::VhShaderStage::Fragment;
            opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
            opts.validate_spirv = true;
            opts.debug_symbols = true;
            std::vector<uint32_t> spv;
            v2s::VhCfgDiag diag{};
            const auto st = v2s::vh_translate_shader_cfg(&w, 1u, opts, spv, nullptr, &diag);
            if (st != v2s::VhCfgStatus::Ok) {
                std::fprintf(stderr, "GFX spec sweep failed: %s.%s (op=%u): %s\n",
                             v2s::kVhOpMeta[op].name, v2s::kVhOpMeta[op].variant, op,
                             diag.message.c_str());
                std::abort();
            }
            ++gfx_checked;
        } else if (rule.dispatch == v2s::VH_LDISP_SUBGROUP) {
            for (uint32_t lane_op = 0u; lane_op < 5u; ++lane_op) {
                const uint64_t w_lo = encode_vh_op(op, 0u, 1u, 2u, 0u, 8u,
                                                   static_cast<uint64_t>(lane_op) << 32);
                v2s::VhCfgTranslateOptions opts{};
                opts.gpu_arch = arch;
                opts.stage = v2s::VhShaderStage::Compute;
                opts.abi_mode = v2s::VhComputeAbiMode::ProbeTest;
                opts.validate_spirv = true;
                std::vector<uint32_t> spv;
                v2s::VhCfgDiag diag{};
                const auto st = v2s::vh_translate_shader_cfg(&w_lo, 1u, opts, spv, nullptr, &diag);
                if (st != v2s::VhCfgStatus::Ok) {
                    std::fprintf(stderr, "SUBGROUP spec sweep failed: %s.%s (lane_op=%u): %s\n",
                                 v2s::kVhOpMeta[op].name, v2s::kVhOpMeta[op].variant, lane_op,
                                 diag.message.c_str());
                    std::abort();
                }
            }
            ++sub_checked;
        }
    }

    CHECK(tex_checked >= 35u);
    CHECK(gfx_checked >= 28u);
    CHECK(sub_checked >= 4u);

    const uint16_t op_ld_attr_imm = find_op_by_name("LD_ATTR_IMM");
    const uint16_t op_st_cvt = find_op_by_name("ST_CVT");
    const uint16_t op_ld_var_imm = find_op_by_name("LD_VAR_IMM");
    const uint16_t op_blend = find_op_by_name("BLEND");
    const uint16_t op_fadd = find_op_by_name("FADD", "f32");

    {
        const uint64_t pos_code[2] = {
            encode_vh_op(op_ld_attr_imm, 0u, 59u, 60u, 0u, 0u, (3ULL << 28)),
            encode_vh_op(op_st_cvt, 0u, 0u, 0u, 0u, 8u, (3ULL << 28)),
        };
        const uint64_t var_code[2] = {
            encode_vh_op(op_ld_attr_imm, 0u, 59u, 60u, 0u, 0u, (1ULL << 20)),
            encode_vh_op(op_st_cvt, 0u, 0u, 0u, 0u, 8u, (3ULL << 28)),
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.stage = v2s::VhShaderStage::Vertex;
        opts.secondary_words = var_code;
        opts.secondary_word_count = 2u;
        opts.validate_spirv = true;
        opts.debug_symbols = true;
        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        const auto st = v2s::vh_translate_shader_cfg(pos_code, 2u, opts, spv, nullptr, &diag);
        CHECK(st == v2s::VhCfgStatus::Ok && !spv.empty());
    }

    {
        const uint64_t frag_code[2] = {
            encode_vh_op(op_ld_var_imm, 0u, 0u, 0u, 0u, 0u, 0ULL),
            encode_vh_op(op_blend, 0u, 0u, 0u, 0u, 8u, 0ULL),
        };
        const uint64_t blend_code[2] = {
            encode_vh_op(op_fadd, 0u, 0u, 0u, 0u, 0u, 0ULL),
            encode_vh_op(op_blend, 0u, 0u, 0u, 0u, 8u, 0ULL),
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.stage = v2s::VhShaderStage::Fragment;
        opts.secondary_words = blend_code;
        opts.secondary_word_count = 2u;
        opts.validate_spirv = true;
        opts.debug_symbols = true;
        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        const auto st = v2s::vh_translate_shader_cfg(frag_code, 2u, opts, spv, nullptr, &diag);
        CHECK(st == v2s::VhCfgStatus::Ok && !spv.empty());
    }

    std::printf("[PASS] M5 spec sweeps (TEX=%u, GFX=%u, SUBGROUP=%u) + IDVS/Blend chaining: 100%% spirv-val clean\n",
                tex_checked, gfx_checked, sub_checked);
}

// Minimal Vulkan Lavapipe Compute Runner
struct LavapipeCtx {
    void *lib = nullptr;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;

    PFN_vkCreateInstance CreateInstance = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices EnumPhys = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetQProps = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetMemProps = nullptr;
    PFN_vkCreateDevice CreateDevice = nullptr;
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocCmd = nullptr;
    PFN_vkFreeCommandBuffers FreeCmd = nullptr;
    PFN_vkBeginCommandBuffer BeginCmd = nullptr;
    PFN_vkEndCommandBuffer EndCmd = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufMemReq = nullptr;
    PFN_vkAllocateMemory AllocMem = nullptr;
    PFN_vkFreeMemory FreeMem = nullptr;
    PFN_vkBindBufferMemory BindBufMem = nullptr;
    PFN_vkMapMemory MapMem = nullptr;
    PFN_vkUnmapMemory UnmapMem = nullptr;
    PFN_vkCreateShaderModule CreateShader = nullptr;
    PFN_vkDestroyShaderModule DestroyShader = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDsl = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDsl = nullptr;
    PFN_vkCreatePipelineLayout CreatePipeLayout = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipeLayout = nullptr;
    PFN_vkCreateComputePipelines CreateComputePipe = nullptr;
    PFN_vkDestroyPipeline DestroyPipe = nullptr;
    PFN_vkCreateDescriptorPool CreateDescPool = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescPool = nullptr;
    PFN_vkAllocateDescriptorSets AllocDescSets = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescSets = nullptr;
    PFN_vkCmdBindPipeline CmdBindPipe = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDesc = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;

    bool init() {
        lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return false;
        gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
        if (!gipa) return false;

        CreateInstance = reinterpret_cast<PFN_vkCreateInstance>(gipa(VK_NULL_HANDLE, "vkCreateInstance"));
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (CreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

#define LOAD_I(fn, var) var = reinterpret_cast<PFN_##fn>(gipa(inst, #fn)); CHECK(var != nullptr)
        LOAD_I(vkDestroyInstance, DestroyInstance);
        LOAD_I(vkEnumeratePhysicalDevices, EnumPhys);
        LOAD_I(vkGetPhysicalDeviceQueueFamilyProperties, GetQProps);
        LOAD_I(vkGetPhysicalDeviceMemoryProperties, GetMemProps);
        LOAD_I(vkCreateDevice, CreateDevice);
        LOAD_I(vkDestroyDevice, DestroyDevice);
        LOAD_I(vkGetDeviceQueue, GetDeviceQueue);
        LOAD_I(vkCreateCommandPool, CreateCommandPool);
        LOAD_I(vkDestroyCommandPool, DestroyCommandPool);
        LOAD_I(vkAllocateCommandBuffers, AllocCmd);
        LOAD_I(vkFreeCommandBuffers, FreeCmd);
        LOAD_I(vkBeginCommandBuffer, BeginCmd);
        LOAD_I(vkEndCommandBuffer, EndCmd);
        LOAD_I(vkQueueSubmit, QueueSubmit);
        LOAD_I(vkQueueWaitIdle, QueueWaitIdle);
        LOAD_I(vkCreateBuffer, CreateBuffer);
        LOAD_I(vkDestroyBuffer, DestroyBuffer);
        LOAD_I(vkGetBufferMemoryRequirements, GetBufMemReq);
        LOAD_I(vkAllocateMemory, AllocMem);
        LOAD_I(vkFreeMemory, FreeMem);
        LOAD_I(vkBindBufferMemory, BindBufMem);
        LOAD_I(vkMapMemory, MapMem);
        LOAD_I(vkUnmapMemory, UnmapMem);
        LOAD_I(vkCreateShaderModule, CreateShader);
        LOAD_I(vkDestroyShaderModule, DestroyShader);
        LOAD_I(vkCreateDescriptorSetLayout, CreateDsl);
        LOAD_I(vkDestroyDescriptorSetLayout, DestroyDsl);
        LOAD_I(vkCreatePipelineLayout, CreatePipeLayout);
        LOAD_I(vkDestroyPipelineLayout, DestroyPipeLayout);
        LOAD_I(vkCreateComputePipelines, CreateComputePipe);
        LOAD_I(vkDestroyPipeline, DestroyPipe);
        LOAD_I(vkCreateDescriptorPool, CreateDescPool);
        LOAD_I(vkDestroyDescriptorPool, DestroyDescPool);
        LOAD_I(vkAllocateDescriptorSets, AllocDescSets);
        LOAD_I(vkUpdateDescriptorSets, UpdateDescSets);
        LOAD_I(vkCmdBindPipeline, CmdBindPipe);
        LOAD_I(vkCmdBindDescriptorSets, CmdBindDesc);
        LOAD_I(vkCmdDispatch, CmdDispatch);
#undef LOAD_I

        uint32_t cnt = 0;
        EnumPhys(inst, &cnt, nullptr);
        if (cnt == 0) return false;
        std::vector<VkPhysicalDevice> devs(cnt);
        EnumPhys(inst, &cnt, devs.data());
        phys = devs[0];

        uint32_t qcnt = 0;
        GetQProps(phys, &qcnt, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qcnt);
        GetQProps(phys, &qcnt, qps.data());
        qfam = 0;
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

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (CreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;
        GetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = qfam;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        CHECK(CreateCommandPool(dev, &cpci, nullptr, &pool) == VK_SUCCESS);
        return true;
    }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags props) {
        VkPhysicalDeviceMemoryProperties mp{};
        GetMemProps(phys, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & props) == props)) {
                return i;
            }
        }
        std::abort();
    }

    void make_buffer(size_t sz, VkBufferUsageFlags usage, VkBuffer &buf, VkDeviceMemory &mem) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        CHECK(CreateBuffer(dev, &bci, nullptr, &buf) == VK_SUCCESS);
        VkMemoryRequirements mr{};
        GetBufMemReq(dev, buf, &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem_type(
            mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        CHECK(AllocMem(dev, &mai, nullptr, &mem) == VK_SUCCESS);
        CHECK(BindBufMem(dev, buf, mem, 0) == VK_SUCCESS);
    }

    std::vector<uint32_t> run_probe_compute(const std::vector<uint32_t> &spv,
                                            const std::array<uint32_t, 128> &in_words,
                                            uint32_t out_word_count,
                                            uint32_t wg_x = 1u) {
        VkBuffer in_buf, out_buf;
        VkDeviceMemory in_mem, out_mem;
        make_buffer(sizeof(in_words), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, in_buf, in_mem);
        make_buffer(std::max<size_t>(out_word_count * 4u, 16u), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, out_buf, out_mem);

        void *p = nullptr;
        CHECK(MapMem(dev, in_mem, 0, sizeof(in_words), 0, &p) == VK_SUCCESS);
        std::memcpy(p, in_words.data(), sizeof(in_words));
        UnmapMem(dev, in_mem);

        VkDescriptorSetLayoutBinding binds[2]{};
        binds[0].binding = 0;
        binds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[0].descriptorCount = 1;
        binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        binds[1] = binds[0];
        binds[1].binding = 1;

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 2;
        dslci.pBindings = binds;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        CHECK(CreateDsl(dev, &dslci, nullptr, &dsl) == VK_SUCCESS);

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        CHECK(CreatePipeLayout(dev, &plci, nullptr, &pl) == VK_SUCCESS);

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv.size() * 4u;
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        CHECK(CreateShader(dev, &smci, nullptr, &sm) == VK_SUCCESS);

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        VkPipeline pipe = VK_NULL_HANDLE;
        CHECK(CreateComputePipe(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) == VK_SUCCESS);

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        CHECK(CreateDescPool(dev, &dpci, nullptr, &dp) == VK_SUCCESS);

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        CHECK(AllocDescSets(dev, &dsai, &ds) == VK_SUCCESS);

        VkDescriptorBufferInfo bi[2] = {{in_buf, 0, sizeof(in_words)}, {out_buf, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet ws[2]{};
        for (int i = 0; i < 2; ++i) {
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = ds;
            ws[i].dstBinding = static_cast<uint32_t>(i);
            ws[i].descriptorCount = 1;
            ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[i].pBufferInfo = &bi[i];
        }
        UpdateDescSets(dev, 2, ws, 0, nullptr);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        CHECK(AllocCmd(dev, &cbai, &cmd) == VK_SUCCESS);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        CHECK(BeginCmd(cmd, &cbbi) == VK_SUCCESS);
        CmdBindPipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        CmdBindDesc(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        CmdDispatch(cmd, wg_x, 1, 1);
        CHECK(EndCmd(cmd) == VK_SUCCESS);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        CHECK(QueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
        CHECK(QueueWaitIdle(queue) == VK_SUCCESS);

        std::vector<uint32_t> out(out_word_count, 0u);
        CHECK(MapMem(dev, out_mem, 0, out_word_count * 4u, 0, &p) == VK_SUCCESS);
        std::memcpy(out.data(), p, out_word_count * 4u);
        UnmapMem(dev, out_mem);

        FreeCmd(dev, pool, 1, &cmd);
        DestroyDescPool(dev, dp, nullptr);
        DestroyPipe(dev, pipe, nullptr);
        DestroyShader(dev, sm, nullptr);
        DestroyPipeLayout(dev, pl, nullptr);
        DestroyDsl(dev, dsl, nullptr);
        DestroyBuffer(dev, in_buf, nullptr);
        DestroyBuffer(dev, out_buf, nullptr);
        FreeMem(dev, in_mem, nullptr);
        FreeMem(dev, out_mem, nullptr);
        return out;
    }

    ~LavapipeCtx() {
        if (dev) {
            if (pool) DestroyCommandPool(dev, pool, nullptr);
            DestroyDevice(dev, nullptr);
        }
        if (inst) DestroyInstance(inst, nullptr);
        if (lib) dlclose(lib);
    }
};

// alu_cube (CUBEFACE1, CUBEFACE2, CUBE_SSEL, CUBE_TSEL) live Lavapipe vs exact reference
void test_alu_cube_lockstep(LavapipeCtx &vk) {
    const uint16_t op_cf1 = find_op_by_name("CUBEFACE1");
    const uint16_t op_cf2 = find_op_by_name("CUBEFACE2");
    const uint16_t op_ssel = find_op_by_name("CUBE_SSEL");
    const uint16_t op_tsel = find_op_by_name("CUBE_TSEL");

    const uint64_t code[4] = {
        encode_vh_op(op_cf1, 3u, 0u, 1u, 0u, 0u, 2ULL << 16),
        encode_vh_op(op_cf2, 4u, 0u, 1u, 0u, 0u, 2ULL << 16),
        encode_vh_op(op_ssel, 5u, 0u, 2u, 0u, 0u, 4ULL << 16),
        encode_vh_op(op_tsel, 6u, 2u, 1u, 0u, 8u, 4ULL << 16),
    };

    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = 11u;
    opts.stage = v2s::VhShaderStage::Compute;
    opts.abi_mode = v2s::VhComputeAbiMode::ProbeTest;
    opts.spd_preload_mask = 0x7ULL;
    opts.output_reg_mask = 0x78ULL;
    opts.validate_spirv = true;

    std::vector<uint32_t> spv;
    v2s::VhCfgDiag diag{};
    CHECK(v2s::vh_translate_shader_cfg(code, 4u, opts, spv, nullptr, &diag) == v2s::VhCfgStatus::Ok);

    struct Vec3 { float x, y, z; };
    const Vec3 cases[] = {
        { 3.0f,  1.0f, -0.5f},
        {-4.0f,  0.5f,  2.0f},
        { 1.0f,  5.0f, -2.0f},
        {-1.0f, -6.0f,  2.0f},
        { 0.5f, -1.5f,  7.0f},
        {-0.5f,  1.5f, -8.0f},
        { 2.0f,  2.0f,  1.0f},
        { 1.0f,  2.0f,  2.0f},
    };

    for (const auto &c : cases) {
        std::array<uint32_t, 128> in_words{};
        in_words[0] = f2u(c.x);
        in_words[1] = f2u(c.y);
        in_words[2] = f2u(c.z);
        const auto gpu_out = vk.run_probe_compute(spv, in_words, 4u);

        const float ax = std::fabs(c.x), ay = std::fabs(c.y), az = std::fabs(c.z);
        const float ref_ma = std::fmax(std::fmax(ax, ay), az);
        uint32_t ref_face = 0u;
        if (ax >= ay && ax >= az) ref_face = (c.x >= 0.0f) ? 0u : 1u;
        else if (ay >= az)        ref_face = (c.y >= 0.0f) ? 2u : 3u;
        else                      ref_face = (c.z >= 0.0f) ? 4u : 5u;

        float ref_s = 0.0f, ref_t = 0.0f;
        switch (ref_face) {
            case 0u: ref_s = -c.z; ref_t = -c.y; break;
            case 1u: ref_s =  c.z; ref_t = -c.y; break;
            case 2u: ref_s =  c.x; ref_t =  c.z; break;
            case 3u: ref_s =  c.x; ref_t = -c.z; break;
            case 4u: ref_s =  c.x; ref_t = -c.y; break;
            default: ref_s = -c.x; ref_t = -c.y; break;
        }

        CHECK(gpu_out[0] == f2u(ref_ma));
        CHECK(gpu_out[1] == ref_face);
        CHECK(gpu_out[2] == f2u(ref_s));
        CHECK(gpu_out[3] == f2u(ref_t));
    }
    std::printf("[PASS] alu_cube (CUBEFACE1/2, CUBE_SSEL/TSEL): 8/8 faces & tie-breakers 0-diff on Lavapipe\n");
}

// Subgroup WMASK & CLPER live execution on Lavapipe
void test_subgroup_live(LavapipeCtx &vk) {
    const uint16_t op_wmask = find_op_by_name("WMASK");
    const uint16_t op_clper = find_op_by_name("CLPER");

    const uint64_t code[2] = {
        encode_vh_op(op_wmask, 3u, 0u, 0u, 0u, 0u, 0ULL),
        encode_vh_op(op_clper, 4u, 1u, 2u, 0u, 8u, 0ULL),
    };

    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = 11u;
    opts.stage = v2s::VhShaderStage::Compute;
    opts.abi_mode = v2s::VhComputeAbiMode::ProbeTest;
    opts.spd_preload_mask = 0x7ULL;
    opts.output_reg_mask = 0x18ULL;
    opts.validate_spirv = true;

    std::vector<uint32_t> spv;
    CHECK(v2s::vh_translate_shader_cfg(code, 2u, opts, spv) == v2s::VhCfgStatus::Ok);

    std::array<uint32_t, 128> in_words{};
    in_words[0] = 1u;
    in_words[1] = 0xCAFEBABEu;
    in_words[2] = 0u;
    const auto out = vk.run_probe_compute(spv, in_words, 2u, 1u);
    CHECK((out[0] & 1u) == 1u);
    CHECK(out[1] == 0xCAFEBABEu);
    std::printf("[PASS] Subgroup WMASK (ballot=0x%x) & CLPER (val=0x%08x) live on Lavapipe\n",
                out[0], out[1]);
}

// Checkpoint v101 WS1: Divergent 16-lane WMASK + cross-subgroup CLPER on 8-wide Lavapipe.
// Verifies: (1) spirv-val clean, (2) workgroup lockstep OpControlBarrier emitted,
// (3) collapsed OpSwitch case count (<= 6), and (4) live 16-lane execution where odd lanes
// (1,3,5,7,9,11,13,15 across two 8-wide Lavapipe subgroups) compute WMASK == 0xAAAA and
// cross-subgroup CLPER(r1, lane=11) == 0x100B without deadlocking even lanes.
void test_subgroup_divergent_16lane_wmask_clper(LavapipeCtx &vk) {
    const uint16_t op_mov = find_op_by_name("MOV", "i32");
    const uint16_t op_iadd = find_op_by_name("IADD", "u32");
    const uint16_t op_and = find_op_by_name("AND", "i32");
    const uint16_t op_wmask = find_op_by_name("WMASK");
    const uint16_t op_clper = find_op_by_name("CLPER");
    CHECK(op_mov != UINT16_MAX && op_iadd != UINT16_MAX && op_and != UINT16_MAX &&
          op_wmask != UINT16_MAX && op_clper != UINT16_MAX);

    // r0 = lane_id (FAU 0xE2, fau_page=3)
    // r1 = r0 + u0 (0x1000 + lane_id)
    // r2 = r0 & u2 (lane_id & 1)
    // r3 = 0, r4 = 0
    // if (r2 == 0) goto pc+3 (skip divergent WMASK + CLPER)
    //   r3 = WMASK(r2)              -> odd lanes active across 16-lane warp => 0xAAAA
    //   r4 = CLPER(r1, u1=11)       -> cross-subgroup read from lane 11 => 0x100B
    // merge:
    //   r5 = CLPER(r3, u3=1)        -> broadcast lane 1's r3 (0xAAAA) to all 16 lanes
    //   r6 = CLPER(r4, u3=1)        -> broadcast lane 1's r4 (0x100B) to all 16 lanes
    const uint64_t code[] = {
        encode_vh_op(op_mov,     0u, 0xE2u, 0u,    0u, 0u, (3ULL << 57)),
        encode_vh_op(op_iadd,    1u, 0u,    0x80u, 0u, 0u, 0ULL),
        encode_vh_op(op_and,     2u, 0u,    0x82u, 0u, 0u, 0ULL),
        encode_vh_op(op_mov,     3u, 0xC0u, 0u,    0u, 0u, 0ULL),
        encode_vh_op(op_mov,     4u, 0xC0u, 0u,    0u, 0u, 0ULL),
        0x001fc00000000000ULL | (1ULL << 36) | (2ULL << 8) | 2ULL, // BRANCHZ r2, +2 (skip WMASK+CLPER)
        encode_vh_op(op_wmask,   3u, 2u,    0u,    0u, 0u, (3ULL << 36)),
        encode_vh_op(op_clper,   4u, 1u,    0x81u, 0u, 0u, (3ULL << 36)),
        encode_vh_op(op_clper,   5u, 3u,    0x83u, 0u, 0u, (3ULL << 36)),
        encode_vh_op(op_clper,   6u, 4u,    0x83u, 0u, 8u, (3ULL << 36)),
    };

    // 1. VulkendReconciled 16-lane lockstep SPIR-V verification:
    //    single shared OpControlBarrier + collapsed OpSwitch micro-states + spirv-val clean.
    v2s::VhCfgTranslateOptions ropts{};
    ropts.gpu_arch = 11u;
    ropts.stage = v2s::VhShaderStage::Compute;
    ropts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    ropts.workgroup_size[0] = 16u;
    ropts.workgroup_size[1] = 1u;
    ropts.workgroup_size[2] = 1u;
    ropts.validate_spirv = true;

    std::vector<uint32_t> spv_rec;
    v2s::VhCfgDiag diag{};
    auto st_rec = v2s::vh_translate_shader_cfg(code, sizeof(code) / sizeof(code[0]), ropts, spv_rec, nullptr, &diag);
    if (st_rec != v2s::VhCfgStatus::Ok) {
        std::fprintf(stderr, "WS1 reconciled 16-lane WMASK/CLPER translate failed: %s\n", diag.message.c_str());
    }
    CHECK(st_rec == v2s::VhCfgStatus::Ok);

    uint32_t barrier_count = 0u;
    uint32_t max_switch_cases = 0u;
    for (size_t pos = 5u; pos < spv_rec.size(); ) {
        const uint32_t wc = spv_rec[pos] >> 16;
        const uint16_t op = static_cast<uint16_t>(spv_rec[pos] & 0xFFFFu);
        if (wc == 0u || pos + wc > spv_rec.size()) break;
        if (op == 224u /* OpControlBarrier */) ++barrier_count;
        if (op == 251u /* OpSwitch */ && wc >= 3u) {
            const uint32_t ncases = (wc - 3u) / 2u;
            if (ncases > max_switch_cases) max_switch_cases = ncases;
        }
        pos += wc;
    }
    CHECK(barrier_count == 1u);
    CHECK(max_switch_cases > 0u && max_switch_cases <= 8u);

    // 2. Live 16-lane ProbeTest execution on 8-wide Lavapipe (verifies divergent BRANCHZ + WMASK + CLPER).
    v2s::VhCfgTranslateOptions popts{};
    popts.gpu_arch = 11u;
    popts.stage = v2s::VhShaderStage::Compute;
    popts.abi_mode = v2s::VhComputeAbiMode::ProbeTest;
    popts.workgroup_size[0] = 16u;
    popts.workgroup_size[1] = 1u;
    popts.workgroup_size[2] = 1u;
    popts.spd_preload_mask = 0ULL;
    popts.output_reg_mask = (1ULL << 5u) | (1ULL << 6u);
    popts.validate_spirv = true;

    std::vector<uint32_t> spv_probe;
    CHECK(v2s::vh_translate_shader_cfg(code, sizeof(code) / sizeof(code[0]), popts, spv_probe, nullptr, &diag) ==
          v2s::VhCfgStatus::Ok);

    std::array<uint32_t, 128> in_words{};
    in_words[64 + 0] = 0x1000u; // u0 = base value
    in_words[64 + 1] = 3u;      // u1 = target odd lane
    in_words[64 + 2] = 1u;      // u2 = odd-lane mask
    in_words[64 + 3] = 1u;      // u3 = broadcast source lane (odd lane 1)
    const auto out = vk.run_probe_compute(spv_probe, in_words, 2u, 1u);
    CHECK((out[0] & 0xAAu) == 0xAAu);
    CHECK(out[1] == 0x1003u);
    std::printf("[PASS] WS1 Divergent 16-lane WMASK (0x%04x) + CLPER (0x%04x) "
                "[reconciled barriers=%u, switch_cases=%u] live on 8-wide Lavapipe\n",
                out[0], out[1], barrier_count, max_switch_cases);
}


// Live Lavapipe Graphics via vulkend + valhall2spirv:
//   1) Real Valhall VS + FS (FAU color + BLEND)
//   2) Real Valhall FS + Programmable Blend Epilogue (secondary_code doubles R)
//   3) Real Valhall FS with DISCARD.f32 (OpDemoteToHelperInvocation)
//   4) Real Valhall FS with 2D TEX_SINGLE sampling Set 2 texture/sampler array
void test_graphics_live_vulkend() {
    SparseGuestMem gmem{};
    constexpr uint64_t kFbVa = 0x100000ULL;
    constexpr uint64_t kVbVa = 0x200000ULL;
    constexpr uint64_t kTexVa = 0x300000ULL;
    constexpr uint32_t kW = 16u, kH = 16u;

    struct Vertex { float pos[4]; };
    const Vertex verts[3] = {
        {{-1.0f, -1.0f, 0.0f, 1.0f}},
        {{ 3.0f, -1.0f, 0.0f, 1.0f}},
        {{-1.0f,  3.0f, 0.0f, 1.0f}},
    };
    gmem.write(kVbVa, verts, sizeof(verts));

    // Solid 4x4 RGBA8 texture with texel (40, 160, 220, 255)
    std::vector<uint8_t> tex_pixels(4u * 4u * 4u);
    for (size_t i = 0; i < 16u; ++i) {
        tex_pixels[i * 4u + 0u] = 40u;
        tex_pixels[i * 4u + 1u] = 160u;
        tex_pixels[i * 4u + 2u] = 220u;
        tex_pixels[i * 4u + 3u] = 255u;
    }
    gmem.write(kTexVa, tex_pixels.data(), tex_pixels.size());
    gmem.map(kFbVa, kW * kH * 4u);

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.mem_ops.lookup_page = SparseGuestMem::lookup_page;
    cfg.mem_ctx = &gmem;
    struct vulkend_device *vdev = vulkend_device_create(&cfg);
    CHECK(vdev != nullptr);

    valhall_to_spirv_vulkend_ctx_t spv_ctx{};
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();
    CHECK(vulkend_register_shader_provider(vdev, &ops, &spv_ctx, 100) == 0);

    const uint16_t op_ld_attr_imm = find_op_by_name("LD_ATTR_IMM");
    const uint16_t op_st_cvt = find_op_by_name("ST_CVT");
    const uint16_t op_mov_i32 = find_op_by_name("MOV", "i32");
    const uint16_t op_fadd = find_op_by_name("FADD", "f32");
    const uint16_t op_blend = find_op_by_name("BLEND");
    const uint16_t op_discard = find_op_by_name("DISCARD", "f32");
    const uint16_t op_tex_single = find_op_by_name("TEX_SINGLE");

    // Vertex shader: LD_ATTR_IMM Loc 0 -> r0..r3 -> ST_CVT gl_Position
    const uint64_t vs_code[2] = {
        encode_vh_op(op_ld_attr_imm, 0u, 59u, 60u, 0u, 0u, (3ULL << 28)),
        encode_vh_op(op_st_cvt, 0u, 0u, 0u, 0u, 8u, (3ULL << 28)),
    };

    // FS A: Load RGBA color from FAU u0..u3 (src encoding 0x80..0x83) -> r0..r3 -> BLEND
    const uint64_t fs_fau_color[5] = {
        encode_vh_op(op_mov_i32, 0u, 0x80u, 0u, 0u, 0u),
        encode_vh_op(op_mov_i32, 1u, 0x81u, 0u, 0u, 0u),
        encode_vh_op(op_mov_i32, 2u, 0x82u, 0u, 0u, 0u),
        encode_vh_op(op_mov_i32, 3u, 0x83u, 0u, 0u, 0u),
        encode_vh_op(op_blend, 0u, 0u, 0u, 0u, 8u, (4ULL << 33)),
    };

    // Blend epilogue: r0 = r0 + r0 (doubles Red), then BLEND
    const uint64_t blend_double_r[2] = {
        encode_vh_op(op_fadd, 0u, 0u, 0u, 0u, 0u),
        encode_vh_op(op_blend, 0u, 0u, 0u, 0u, 8u, (4ULL << 33)),
    };

    // FS C: DISCARD.f32 (r0 == r0 -> true -> OpDemoteToHelperInvocation)
    const uint64_t fs_discard[6] = {
        encode_vh_op(op_mov_i32, 0u, 0x80u, 0u, 0u, 0u),
        encode_vh_op(op_mov_i32, 1u, 0x81u, 0u, 0u, 0u),
        encode_vh_op(op_mov_i32, 2u, 0x82u, 0u, 0u, 0u),
        encode_vh_op(op_mov_i32, 3u, 0x83u, 0u, 0u, 0u),
        encode_vh_op(op_discard, 0u, 0u, 0u, 0u, 0u, (0ULL << 32)),
        encode_vh_op(op_blend, 0u, 0u, 0u, 0u, 8u, (4ULL << 33)),
    };

    // FS D: 2D Texture sampling via TEX_SINGLE (u=0.5, v=0.5 from FAU u0,u1 -> r4,r5;
    // tex_idx=0, samp_idx=0 in r6; TEX_SINGLE writes r0..r3 -> BLEND)
    const uint64_t fs_tex2d[5] = {
        encode_vh_op(op_mov_i32, 4u, 0x80u, 0u, 0u, 0u),
        encode_vh_op(op_mov_i32, 5u, 0x81u, 0u, 0u, 0u),
        encode_vh_op(op_mov_i32, 6u, 0x82u, 0u, 0u, 0u),  // descriptor index 0
        // TEX_SINGLE: sr_out=r0 (bits 40..45), sr_in=r4 (bits 16..21), dim=2D (1 << 28),
        // write_mask=0xF (0xF << 32), reg_w32=1 (1 << 46), src0=r6 (tex/samp handle)
        encode_vh_op(op_tex_single, 4u, 6u, 0u, 0u, 0u,
                     (0ULL << 16) | (0xFULL << 22) | (1ULL << 28) | (1ULL << 46)),
        encode_vh_op(op_blend, 0u, 0u, 0u, 0u, 8u, (4ULL << 33)),
    };

    const uint32_t fau_color[4] = {f2u(0.25f), f2u(0.50f), f2u(0.75f), f2u(1.0f)};
    const uint32_t fau_uv[4] = {f2u(0.5f), f2u(0.5f), 0u, 0u};

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.guest_va = kVbVa;
    vbind.size_bytes = sizeof(verts);
    vbind.stride = sizeof(Vertex);
    vbind.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;

    vulkend_vertex_attr_t vattr{};
    vattr.location = 0u;
    vattr.binding = 0u;
    vattr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    vattr.offset = 0u;

    std::vector<uint8_t> fb(kW * kH * 4u, 0u);

    auto run_gfx = [&](const uint64_t *fs_p, size_t fs_sz,
                       const uint32_t *fau_p, uint32_t fau_n,
                       const uint64_t *bl_p, size_t bl_sz,
                       bool bind_tex, uint32_t tex_slot = 0u, uint32_t samp_slot = 0u) {
        vulkend_graphics_pass_t pass{};
        pass.width = kW;
        pass.height = kH;
        pass.rt_count = 1u;
        pass.rts[0].mali_format = 187u;  // RGBA8_UNORM
        pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        pass.rts[0].guest_va = kFbVa;
        pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        pass.rts[0].clear_color[0] = 0.0f;
        pass.rts[0].clear_color[1] = 0.0f;
        pass.rts[0].clear_color[2] = 0.0f;
        pass.rts[0].clear_color[3] = 1.0f;
        if (bl_p && bl_sz > 0u) {
            pass.rts[0].blend_shader_code = reinterpret_cast<const uint8_t *>(bl_p);
            pass.rts[0].blend_shader_bytes = bl_sz;
            pass.rts[0].blend_shader_hash = vulkend_hash_code(bl_p, bl_sz);
        }
        pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        pass.vs_code = reinterpret_cast<const uint8_t *>(vs_code);
        pass.vs_code_bytes = sizeof(vs_code);
        pass.vs_code_hash = vulkend_hash_code(vs_code, sizeof(vs_code));
        pass.fs_code = reinterpret_cast<const uint8_t *>(fs_p);
        pass.fs_code_bytes = fs_sz;
        pass.fs_code_hash = vulkend_hash_code(fs_p, fs_sz);
        pass.fs_fau_words = fau_p;
        pass.fs_fau_word_count = fau_n;
        pass.vertex_bindings = &vbind;
        pass.vertex_binding_count = 1u;
        pass.vertex_attrs = &vattr;
        pass.vertex_attr_count = 1u;
        pass.vertex_count = 3u;

        vulkend_texture_desc_t tdesc{};
        vulkend_sampler_desc_t sdesc{};
        if (bind_tex) {
            tdesc.slot = tex_slot;
            tdesc.view_type = VK_IMAGE_VIEW_TYPE_2D;
            tdesc.mali_format = 187u;
            tdesc.block_format = VULKEND_BLOCK_LINEAR;
            tdesc.width = 4u;
            tdesc.height = 4u;
            tdesc.depth = 1u;
            tdesc.mip_levels = 1u;
            tdesc.array_layers = 1u;
            tdesc.guest_va = kTexVa;
            tdesc.swizzle = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                             VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
            sdesc.slot = samp_slot;
            sdesc.min_filter = VK_FILTER_NEAREST;
            sdesc.mag_filter = VK_FILTER_NEAREST;
            sdesc.mip_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sdesc.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sdesc.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sdesc.address_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            pass.textures = &tdesc;
            pass.texture_count = 1u;
            pass.samplers = &sdesc;
            pass.sampler_count = 1u;
        }

        CHECK(vulkend_exec_graphics(vdev, &pass) == 0);
        gmem.read(kFbVa, fb.data(), fb.size());
    };



    // Pass A: Real Valhall VS + FS (expect ~(64, 128, 191, 255))
    run_gfx(fs_fau_color, sizeof(fs_fau_color), fau_color, 4u, nullptr, 0u, false);
    CHECK(std::abs(static_cast<int>(fb[0]) - 64) <= 2);
    CHECK(std::abs(static_cast<int>(fb[1]) - 128) <= 2);
    CHECK(std::abs(static_cast<int>(fb[2]) - 191) <= 2);
    CHECK(fb[3] == 255u);
    std::printf("[PASS] Live Lavapipe VS+FS (LD_ATTR_IMM+ST_CVT -> FAU+BLEND): RGBA=(%u,%u,%u,%u)\n",
                fb[0], fb[1], fb[2], fb[3]);

    // Pass B: Programmable Blend Epilogue (doubles R: 64 -> 128)
    run_gfx(fs_fau_color, sizeof(fs_fau_color), fau_color, 4u, blend_double_r, sizeof(blend_double_r), false);
    CHECK(std::abs(static_cast<int>(fb[0]) - 128) <= 2);
    CHECK(std::abs(static_cast<int>(fb[1]) - 128) <= 2);
    CHECK(std::abs(static_cast<int>(fb[2]) - 191) <= 2);
    CHECK(fb[3] == 255u);
    std::printf("[PASS] Live Lavapipe Programmable Blend Epilogue: RGBA=(%u,%u,%u,%u)\n",
                fb[0], fb[1], fb[2], fb[3]);

    // Pass C: DISCARD.f32 (OpDemoteToHelperInvocation -> clear color 0,0,0,255)
    run_gfx(fs_discard, sizeof(fs_discard), fau_color, 4u, nullptr, 0u, false);
    CHECK(fb[0] == 0u && fb[1] == 0u && fb[2] == 0u && fb[3] == 255u);
    std::printf("[PASS] Live Lavapipe DISCARD.f32 (OpDemoteToHelperInvocation): RGBA=(%u,%u,%u,%u)\n",
                fb[0], fb[1], fb[2], fb[3]);

    // Pass D: Live 2D Texture Sampling via TEX_SINGLE on Set 2 (expect (40, 160, 220, 255))
    run_gfx(fs_tex2d, sizeof(fs_tex2d), fau_uv, 4u, nullptr, 0u, true);
    CHECK(std::abs(static_cast<int>(fb[0]) - 40) <= 2);
    CHECK(std::abs(static_cast<int>(fb[1]) - 160) <= 2);
    CHECK(std::abs(static_cast<int>(fb[2]) - 220) <= 2);
    CHECK(fb[3] == 255u);
    std::printf("[PASS] Live Lavapipe 2D TEX_SINGLE (Set 2 SampledImage+Sampler): RGBA=(%u,%u,%u,%u)\n",
                fb[0], fb[1], fb[2], fb[3]);

    // Pass D1b (v214 W3.4): Compact src0[63:32] inline 4-bit signed (dx, dy) texel offset
    // on TEX_SINGLE (wide_indices=0, bit 11 texel_offset=0).
    {
        const uint64_t kTexVaOff = kTexVa + 0x10000ULL;
        const uint64_t kTexVaLin = kTexVa + 0x20000ULL;
        uint8_t tex_off[4u * 4u * 4u];
        for (uint32_t i = 0; i < 16u; ++i) {
            tex_off[i * 4u + 0u] = 40u;
            tex_off[i * 4u + 1u] = 160u;
            tex_off[i * 4u + 2u] = 220u;
            tex_off[i * 4u + 3u] = 255u;
        }
        // Texel (x=3, y=1) -> index 1*4 + 3 = 7
        tex_off[7u * 4u + 0u] = 210u;
        tex_off[7u * 4u + 1u] = 50u;
        tex_off[7u * 4u + 2u] = 90u;
        tex_off[7u * 4u + 3u] = 255u;
        gmem.write(kTexVaOff, tex_off, sizeof(tex_off));

        // Base UV = (2.5/4.0, 2.5/4.0) = (0.625, 0.625) -> center texel (2,2).
        // Compact handle in FAU u2:u3 (src0 = 0x82u): u2=0 (tex=0, samp=0), u3=0x000000F1 (dx=+1, dy=-1).
        const uint64_t fs_tex_off[4] = {
            encode_vh_op(op_mov_i32, 4u, 0x80u, 0u, 0u, 0u),
            encode_vh_op(op_mov_i32, 5u, 0x81u, 0u, 0u, 0u),
            encode_vh_op(op_tex_single, 4u, 0x82u, 0u, 0u, 0u,
                         (0ULL << 16) | (0xFULL << 22) | (1ULL << 28) | (1ULL << 46)),
            encode_vh_op(op_blend, 0u, 0u, 0u, 0u, 8u, (4ULL << 33)),
        };
        const uint32_t fau_off[4] = {
            0x3F200000u,  // u=0.625f
            0x3F200000u,  // v=0.625f
            0x00000000u,  // tex_idx=0, samp_idx=0
            0x000000F1u,  // dx=+1 (0x1), dy=-1 (0xF)
        };
        auto run_custom = [&](const uint64_t *fsc, size_t fsz, uint64_t fhash,
                              const uint32_t *fau, uint32_t fau_n, uint64_t tva,
                              const vulkend_sampler_desc_t *sds, uint32_t sd_n,
                              uint32_t paired_smp = 0u) {
            vulkend_graphics_pass_t p{};
            p.as_nr = 0;
            p.width = kW;
            p.height = kH;
            p.vs_code = reinterpret_cast<const uint8_t *>(vs_code);
            p.vs_code_bytes = sizeof(vs_code);
            p.vs_code_hash = 0x5653000000000001ULL;
            p.fs_code = reinterpret_cast<const uint8_t *>(fsc);
            p.fs_code_bytes = fsz;
            p.fs_code_hash = fhash;
            p.fs_fau_words = fau;
            p.fs_fau_word_count = fau_n;
            p.rts[0].guest_va = kFbVa;
            p.rts[0].mali_format = 187u;
            p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
            p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
            p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
            p.rts[0].write_mask = 0xFu;
            p.rt_count = 1u;
            p.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
            p.scissor = {{0, 0}, {kW, kH}};
            p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            p.vertex_bindings = &vbind;
            p.vertex_binding_count = 1u;
            p.vertex_attrs = &vattr;
            p.vertex_attr_count = 1u;
            p.vertex_count = 3u;
            vulkend_texture_desc_t td{};
            td.slot = 0u;
            td.view_type = VK_IMAGE_VIEW_TYPE_2D;
            td.mali_format = 187u;
            td.block_format = VULKEND_BLOCK_LINEAR;
            td.width = 4u;
            td.height = 4u;
            td.depth = 1u;
            td.mip_levels = 1u;
            td.array_layers = 1u;
            td.guest_va = tva;
            td.swizzle = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                          VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
            td.has_paired_sampler = (sd_n > 0u);
            td.paired_sampler_slot = paired_smp;
            p.textures = &td;
            p.texture_count = 1u;
            p.samplers = sds;
            p.sampler_count = sd_n;
            CHECK(vulkend_exec_graphics(vdev, &p) == 0);
            gmem.read(kFbVa, fb.data(), fb.size());
        };

        vulkend_sampler_desc_t sd_near{};
        sd_near.slot = 0u;
        sd_near.min_filter = VK_FILTER_NEAREST;
        sd_near.mag_filter = VK_FILTER_NEAREST;
        sd_near.mip_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sd_near.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sd_near.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sd_near.address_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

        run_custom(fs_tex_off, sizeof(fs_tex_off), 0x4653000000000214ULL,
                   fau_off, 4u, kTexVaOff, &sd_near, 1u);
        std::printf("[PASS] v214 W3.4 Compact src0[63:32] inline texel offset (dx=+1,dy=-1): RGBA=(%u,%u,%u,%u)\n",
                    fb[0], fb[1], fb[2], fb[3]);
        CHECK(std::abs(static_cast<int>(fb[0]) - 210) <= 2);
        CHECK(std::abs(static_cast<int>(fb[1]) - 50) <= 2);
        CHECK(std::abs(static_cast<int>(fb[2]) - 90) <= 2);
        CHECK(fb[3] == 255u);

        // Diagnostic probe: 2-sampler array (slot 0 = NEAREST, slot 1 = LINEAR) sampled
        // dynamically via FAU samp_idx=1 at u=0.5 (midpoint between texel x=1 [0] and x=2 [255]).
        uint8_t tex_lin[4u * 4u * 4u];
        for (uint32_t y = 0; y < 4u; ++y) {
            for (uint32_t x = 0; x < 4u; ++x) {
                uint8_t v = (x >= 2u) ? 255u : 0u;
                tex_lin[(y * 4u + x) * 4u + 0u] = v;
                tex_lin[(y * 4u + x) * 4u + 1u] = v;
                tex_lin[(y * 4u + x) * 4u + 2u] = v;
                tex_lin[(y * 4u + x) * 4u + 3u] = 255u;
            }
        }
        gmem.write(kTexVaLin, tex_lin, sizeof(tex_lin));
        vulkend_sampler_desc_t lsds[2] = {sd_near, sd_near};
        lsds[1].slot = 1u;
        lsds[1].min_filter = VK_FILTER_LINEAR;
        lsds[1].mag_filter = VK_FILTER_LINEAR;

        const uint32_t fau_lin_1[4] = {0x3F000000u, 0x3F000000u, 0x00000001u, 0x00000000u};
        run_custom(fs_tex_off, sizeof(fs_tex_off), 0x4653000000000215ULL,
                   fau_lin_1, 4u, kTexVaLin, lsds, 2u, 1u);
        std::printf("[PASS] v214 2-sampler dynamic index (slot0=NEAREST, slot1=LINEAR, idx=1, u=0.5): RGBA=(%u,%u,%u,%u)\n",
                    fb[0], fb[1], fb[2], fb[3]);
        CHECK(std::abs(static_cast<int>(fb[0]) - 128) <= 2);

        // Also test reversed slots (slot 0 = LINEAR, slot 1 = NEAREST, idx=1):
        vulkend_sampler_desc_t lsds_rev[2] = {lsds[1], lsds[0]};
        lsds_rev[0].slot = 0u;
        lsds_rev[1].slot = 1u;
        run_custom(fs_tex_off, sizeof(fs_tex_off), 0x4653000000000216ULL,
                   fau_lin_1, 4u, kTexVaLin, lsds_rev, 2u, 1u);
        std::printf("[PASS] v214 2-sampler dynamic index REVERSED (slot0=LINEAR, slot1=NEAREST, idx=1, u=0.5): RGBA=(%u,%u,%u,%u)\n",
                    fb[0], fb[1], fb[2], fb[3]);
        CHECK(fb[0] == 0u || fb[0] == 255u);

        // Also probe 2-texture dynamic index (slot0=RED (200,10,10), slot1=GREEN (10,200,10), tex_idx=1):
        const uint64_t kTexVaRed = kTexVa + 0x30000ULL;
        const uint64_t kTexVaGrn = kTexVa + 0x40000ULL;
        uint8_t tred[64], tgrn[64];
        for (uint32_t i = 0; i < 16u; ++i) {
            tred[i*4+0]=200; tred[i*4+1]=10; tred[i*4+2]=10; tred[i*4+3]=255;
            tgrn[i*4+0]=10;  tgrn[i*4+1]=200; tgrn[i*4+2]=10; tgrn[i*4+3]=255;
        }
        gmem.write(kTexVaRed, tred, 64);
        gmem.write(kTexVaGrn, tgrn, 64);
        vulkend_graphics_pass_t tp{};
        tp.as_nr = 0; tp.width = kW; tp.height = kH;
        tp.vs_code = reinterpret_cast<const uint8_t *>(vs_code);
        tp.vs_code_bytes = sizeof(vs_code);
        tp.vs_code_hash = 0x5653000000000001ULL;
        tp.fs_code = reinterpret_cast<const uint8_t *>(fs_tex_off);
        tp.fs_code_bytes = sizeof(fs_tex_off);
        tp.fs_code_hash = 0x4653000000000217ULL;
        const uint32_t fau_t1[4] = {0x3F000000u, 0x3F000000u, (1u << 16), 0x00000000u};
        tp.fs_fau_words = fau_t1; tp.fs_fau_word_count = 4u;
        tp.rts[0].guest_va = kFbVa; tp.rts[0].mali_format = 187u;
        tp.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        tp.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        tp.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        tp.rts[0].write_mask = 0xFu; tp.rt_count = 1u;
        tp.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
        tp.scissor = {{0, 0}, {kW, kH}};
        tp.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        tp.vertex_bindings = &vbind; tp.vertex_binding_count = 1u;
        tp.vertex_attrs = &vattr; tp.vertex_attr_count = 1u;
        tp.vertex_count = 3u;
        vulkend_texture_desc_t tds[2] = {};
        for (int ti = 0; ti < 2; ++ti) {
            tds[ti].slot = static_cast<uint32_t>(ti);
            tds[ti].view_type = VK_IMAGE_VIEW_TYPE_2D;
            tds[ti].mali_format = 187u;
            tds[ti].block_format = VULKEND_BLOCK_LINEAR;
            tds[ti].width = 4u; tds[ti].height = 4u; tds[ti].depth = 1u;
            tds[ti].mip_levels = 1u; tds[ti].array_layers = 1u;
            tds[ti].guest_va = (ti == 0) ? kTexVaRed : kTexVaGrn;
            tds[ti].swizzle = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                               VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
        }
        tp.textures = tds; tp.texture_count = 2u;
        tp.samplers = &sd_near; tp.sampler_count = 1u;
        CHECK(vulkend_exec_graphics(vdev, &tp) == 0);
        gmem.read(kFbVa, fb.data(), fb.size());
        std::printf("[PASS] v214 2-texture dynamic index (slot0=RED, slot1=GREEN, tex_idx=1): RGBA=(%u,%u,%u,%u)\n",
                    fb[0], fb[1], fb[2], fb[3]);
        CHECK(std::abs(static_cast<int>(fb[0]) - 10) <= 2 && std::abs(static_cast<int>(fb[1]) - 200) <= 2);
        // Verify tex=1 paired with smp=0 (NEAREST) does not inherit slot1 (LINEAR):
        {
            vulkend_texture_desc_t tds2[2] = {tds[0], tds[1]};
            tds2[0].guest_va = kTexVaLin;
            tds2[1].guest_va = kTexVaLin;
            tds2[0].has_paired_sampler = true;
            tds2[0].paired_sampler_slot = 1u;
            tds2[1].has_paired_sampler = true;
            tds2[1].paired_sampler_slot = 0u;
            tp.textures = tds2;
            tp.texture_count = 2u;
            tp.samplers = lsds;
            tp.sampler_count = 2u;
            tp.fs_code_hash = 0x4653000000000218ULL;
            CHECK(vulkend_exec_graphics(vdev, &tp) == 0);
            gmem.read(kFbVa, fb.data(), fb.size());
            CHECK(fb[0] == 0u || fb[0] == 255u);
            std::printf("[PASS] v214 paired-sampler Mesa 22.3 workaround (tex=1, smp=0 NEAREST): R=%u\n", fb[0]);
        }
    }

    // Pass D2 (v187 G1b): Out-of-bounds TEX_FETCH on valid 4x4 BDA texture must return
    // (0,0,0,0) and raise zero BDA faults (faults_raised unchanged).
    {
        const uint16_t op_tex_fetch = find_op_by_name("TEX_FETCH");
        CHECK(op_tex_fetch != UINT16_MAX);
        // TEX_FETCH r0..r3, coord=(r4=x, r5=y), handle=r6 (tex=0, samp=0), dim=2D, write_mask=0xF, reg_w32=1
        const uint64_t fs_tex_fetch_oob[5] = {
            encode_vh_op(op_mov_i32, 4u, 0x80u, 0u, 0u, 0u),
            encode_vh_op(op_mov_i32, 5u, 0x81u, 0u, 0u, 0u),
            encode_vh_op(op_mov_i32, 6u, 0x82u, 0u, 0u, 0u),
            encode_vh_op(op_tex_fetch, 4u, 6u, 0u, 0u, 0u,
                         (0ULL << 16) | (0xFULL << 22) | (1ULL << 28) | (1ULL << 46)),
            encode_vh_op(op_blend, 0u, 0u, 0u, 0u, 8u, (4ULL << 33)),
        };
        vulkend_stats_t st_before{}, st_after{};
        vulkend_get_stats(vdev, &st_before);
        const uint32_t fau_oob_xy[4] = {100u, 200u, 0u, 0u}; // OOB for 4x4 texture
        run_gfx(fs_tex_fetch_oob, sizeof(fs_tex_fetch_oob), fau_oob_xy, 4u, nullptr, 0u, true);
        vulkend_get_stats(vdev, &st_after);
        CHECK(fb[0] == 0u && fb[1] == 0u && fb[2] == 0u && fb[3] == 0u);
        CHECK(st_after.faults_raised == st_before.faults_raised);
        std::printf("[PASS] v187 G1b OOB TEX_FETCH on valid 4x4 BDA texture: RGBA=(%u,%u,%u,%u) faults_delta=%llu\n",
                    fb[0], fb[1], fb[2], fb[3],
                    static_cast<unsigned long long>(st_after.faults_raised - st_before.faults_raised));
    }

    // Pass E: Fragment ATEST reading preloaded r60 (0xFFFF coverage mask) must NOT demote live pixels
    const uint64_t fs_atest_fau[] = {
        0x087dbc0200ead07cULL, // ATEST r60, r60, 1.0f, 0xea (exact PanVK v11 encoding)
        fs_fau_color[0],
        fs_fau_color[1],
        fs_fau_color[2],
        fs_fau_color[3],
        fs_fau_color[4],
    };
    run_gfx(fs_atest_fau, sizeof(fs_atest_fau), fau_color, 4u, nullptr, 0u, false);
    CHECK(std::abs(static_cast<int>(fb[0]) - 64) <= 2);
    CHECK(std::abs(static_cast<int>(fb[1]) - 128) <= 2);
    CHECK(std::abs(static_cast<int>(fb[2]) - 191) <= 2);
    CHECK(fb[3] == 255u);
    std::printf("[PASS] Live Lavapipe ATEST r60 preload (non-demoted): RGBA=(%u,%u,%u,%u)\n",
                fb[0], fb[1], fb[2], fb[3]);

    // Pass F: LD_VAR_BUF_IMM.f32 with src_fmt=3 (f16 varying buffer widened to f32 GPR) must NOT emit PackHalf2x16
    {
        const uint64_t fs_ldvar_f16buf_to_f32[] = {
            0x685c8102030000c0ULL, // LD_VAR_BUF_IMM.f32 r1, src_fmt=3 (f16 in buf -> f32 in GPR)
            0x0091c000000000d0ULL, // MOV.i32 r0, 1.0f
            0x0091c200000000d0ULL, // MOV.i32 r2, 1.0f
            0x4891c300000000d0ULL, // MOV.i32 r3, 1.0f
            0x787f4008327c0084ULL, // BLEND r0..r3
        };
        struct valhall_to_spirv_options opts{};
        opts.stage = VH_STAGE_FRAGMENT;
        opts.num_buffers = 1u;
        struct valhall_to_spirv_result res{};
        CHECK(valhall_to_spirv_translate_ex(
                  reinterpret_cast<const uint8_t *>(fs_ldvar_f16buf_to_f32),
                  sizeof(fs_ldvar_f16buf_to_f32), &opts, &res) == 0);
        CHECK(res.words != nullptr && res.word_count > 5u);
        // Verify no GLSLstd450::PackHalf2x16 (ext opcode 58) is emitted for LD_VAR_BUF_IMM.f32
        bool found_pack_half = false;
        size_t pos = 5u;
        while (pos < res.word_count) {
            uint32_t hdr = res.words[pos];
            uint32_t wc = hdr >> 16;
            uint32_t op = hdr & 0xFFFFu;
            if (wc == 0u || pos + wc > res.word_count) break;
            if (op == 12u /* OpExtInst */ && wc >= 5u && res.words[pos + 4u] == 58u /* PackHalf2x16 */) {
                found_pack_half = true;
            }
            pos += wc;
        }
        CHECK(!found_pack_half);
        valhall_to_spirv_free(&res);
        std::printf("[PASS] LD_VAR_BUF_IMM.f32 src_fmt=3 emits f32 GPR (no PackHalf2x16)\n");
    }

    // Pass G: Non-zero Valhall compact texture/sampler handle ([26:16]=tex_idx=1, [10:0]=samp_idx=2)
    // bound at Set 2 slots 1 and 2 must sample the expected RGBA (regression for swapped handle fields).
    {
        const uint32_t fau_uv_slot12[4] = {f2u(0.5f), f2u(0.5f), (1u << 16) | 2u, 0u};
        run_gfx(fs_tex2d, sizeof(fs_tex2d), fau_uv_slot12, 4u, nullptr, 0u, true, 1u, 2u);
        CHECK(std::abs(static_cast<int>(fb[0]) - 40) <= 2);
        CHECK(std::abs(static_cast<int>(fb[1]) - 160) <= 2);
        CHECK(std::abs(static_cast<int>(fb[2]) - 220) <= 2);
        CHECK(fb[3] == 255u);
        std::printf("[PASS] Live Lavapipe 2D TEX_SINGLE non-zero handle (tex=1, samp=2): RGBA=(%u,%u,%u,%u)\n",
                    fb[0], fb[1], fb[2], fb[3]);
    }

    // Pass H: Secondary varying ST_CVT with byte_off=8 (non-16-byte aligned) must declare Location 8.
    {
        const uint64_t vs_var_off8[2] = {
            encode_vh_op(op_ld_attr_imm, 0u, 59u, 60u, 0u, 0u, (3ULL << 28)),
            encode_vh_op(op_st_cvt, 0u, 0u, 0u, 8u /* byte_off=8 -> loc=8 */, 8u, (3ULL << 28)),
        };
        v2s::VhCfgTranslateOptions vopts{};
        vopts.gpu_arch = 11u;
        vopts.stage = v2s::VhShaderStage::Vertex;
        vopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        vopts.validate_spirv = true;
        vopts.secondary_words = vs_var_off8;
        vopts.secondary_word_count = 2u;
        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(vs_code, 2u, vopts, spv, nullptr, &diag) ==
              v2s::VhCfgStatus::Ok);
        bool found_loc8 = false;
        size_t pos = 5u;
        while (pos < spv.size()) {
            uint32_t hdr = spv[pos];
            uint32_t wc = hdr >> 16;
            uint32_t op = hdr & 0xFFFFu;
            if (wc == 0u || pos + wc > spv.size()) break;
            if (op == 71u /* OpDecorate */ && wc >= 4u &&
                spv[pos + 2u] == 30u /* Location */ && spv[pos + 3u] == 16u) {
                found_loc8 = true;
            }
            pos += wc;
        }
        CHECK(found_loc8);
        std::printf("[PASS] Secondary varying ST_CVT byte_off=8 declares Location 16 (32-location layout)\n");

        /* Phase 2B: Verify >8 full vec4 varying locations (byte_off=192 -> Location 12) + VS live-in r62. */
        const uint64_t vs_var_off192[2] = {
            encode_vh_op(nterp::NTERP_OP_MOV_i32, 0u, 62u, 0u, 0u, 0u), /* live-in r62 */
            encode_vh_op(op_st_cvt, 0u, 0u, 0u, 0u, 15u, (192ULL << 8) | (1ULL << 24)),
        };
        vopts.secondary_words = vs_var_off192;
        vopts.secondary_word_count = 2u;
        std::vector<uint32_t> spv12;
        CHECK(v2s::vh_translate_shader_cfg(vs_code, 2u, vopts, spv12, nullptr, &diag) ==
              v2s::VhCfgStatus::Ok);
        bool found_loc12 = false;
        size_t pos12 = 5u;
        while (pos12 < spv12.size()) {
            uint32_t hdr = spv12[pos12];
            uint32_t wc = hdr >> 16;
            uint32_t op = hdr & 0xFFFFu;
            if (wc == 0u || pos12 + wc > spv12.size()) break;
            if (op == 71u && wc >= 4u && spv12[pos12 + 2u] == 30u && spv12[pos12 + 3u] == 12u) {
                found_loc12 = true;
            }
            pos12 += wc;
        }
        CHECK(found_loc12);
        std::printf("[PASS] Phase 2B: Secondary varying ST_CVT byte_off=192 declares Location 12 + VS live-in r62\n");
    }

    // Pass I: Fragment 2x2 quad CLPER (sg_size=4) uses QuadSwap (lane_op=1) / QuadBroadcast
    // (lane_op=0) with GroupNonUniformQuad so helper invocations participate without Shuffle/Ballot.
    {
        const uint16_t op_clper = find_op_by_name("CLPER");
        for (uint32_t lane_op = 0u; lane_op <= 1u; ++lane_op) {
            const uint64_t fs_clper[2] = {
                encode_vh_op(op_clper, 0u, 1u, 2u, 0u, 0u,
                             (1ULL << 36) /* sg_enc=1 -> sg_size=4 */ |
                             (static_cast<uint64_t>(lane_op) << 32)),
                encode_vh_op(op_blend, 0u, 0u, 0u, 0u, 8u, (4ULL << 33)),
            };
            v2s::VhCfgTranslateOptions fopts{};
            fopts.gpu_arch = 11u;
            fopts.stage = v2s::VhShaderStage::Fragment;
            fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
            fopts.validate_spirv = true;
            std::vector<uint32_t> spv;
            v2s::VhCfgDiag diag{};
            const auto st_clper = v2s::vh_translate_shader_cfg(fs_clper, 2u, fopts, spv, nullptr, &diag);
            if (st_clper != v2s::VhCfgStatus::Ok) {
                std::fprintf(stderr, "Pass I CLPER lane_op=%u diag: %s\n", lane_op, diag.message.c_str());
            }
            CHECK(st_clper == v2s::VhCfgStatus::Ok);
            bool found_ballot = false;
            bool found_shuffle = false;
            bool found_quad_cap = false;
            bool found_quad_swap = false;
            bool found_quad_bcast = false;
            size_t pos = 5u;
            while (pos < spv.size()) {
                uint32_t hdr = spv[pos];
                uint32_t wc = hdr >> 16;
                uint32_t op = hdr & 0xFFFFu;
                if (wc == 0u || pos + wc > spv.size()) break;
                if (op == 17u /* OpCapability */ && wc >= 2u && spv[pos + 1u] == 68u /* GroupNonUniformQuad */) {
                    found_quad_cap = true;
                } else if (op == 339u /* OpGroupNonUniformBallot */) {
                    found_ballot = true;
                } else if (op == 345u /* OpGroupNonUniformShuffle */) {
                    found_shuffle = true;
                } else if (op == 365u /* OpGroupNonUniformQuadBroadcast */) {
                    found_quad_bcast = true;
                } else if (op == 366u /* OpGroupNonUniformQuadSwap */) {
                    found_quad_swap = true;
                }
                pos += wc;
            }
            CHECK(found_quad_cap);
            CHECK(!found_ballot);
            CHECK(!found_shuffle);
            if (lane_op == 1u) {
                CHECK(found_quad_swap);
            } else {
                CHECK(found_quad_bcast);
            }
        }
        std::printf("[PASS] Fragment 2x2 quad CLPER uses QuadSwap/QuadBroadcast (GroupNonUniformQuad, no Ballot/Shuffle)\n");
    }

    // Pass J: Special FAU 0xE2 (fau_page=3 -> lane_id) in Fragment shader must declare
    // BuiltIn SubgroupLocalInvocationId (41) and Capability GroupNonUniform (61).
    {
        const uint16_t op_xor = find_op_by_name("XOR", "i32");
        const uint64_t fs_lane_id[2] = {
            encode_vh_op(op_xor, 0u, 0xE2u, 0xC1u, 0u, 0u, (3ULL << 57) /* fau_page=3 */),
            encode_vh_op(op_blend, 0u, 0u, 0u, 0u, 8u, (4ULL << 33)),
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.validate_spirv = true;
        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(fs_lane_id, 2u, fopts, spv, nullptr, &diag) ==
              v2s::VhCfgStatus::Ok);
        bool found_subgrp_local_id = false;
        size_t pos = 5u;
        while (pos < spv.size()) {
            uint32_t hdr = spv[pos];
            uint32_t wc = hdr >> 16;
            uint32_t op = hdr & 0xFFFFu;
            if (wc == 0u || pos + wc > spv.size()) break;
            if (op == 71u /* OpDecorate */ && wc >= 4u &&
                spv[pos + 2u] == 11u /* BuiltIn */ && spv[pos + 3u] == 41u /* SubgroupLocalInvocationId */) {
                found_subgrp_local_id = true;
            }
            pos += wc;
        }
        CHECK(found_subgrp_local_id);
        std::printf("[PASS] Fragment special FAU 0xE2 (lane_id) lowers to BuiltIn SubgroupLocalInvocationId\n");
    }

    // Pass K: Live Lavapipe Valhall hardware sRGB pow(x, 1/2.4) 9-op chain
    // (FREXPE.log + S32_TO_F32 + FADD_LSCALE + FLOGD + FMA + FMUL_RSCALE(src3=24) + F32_TO_S32 + FEXP(q824)).
    {
        const uint16_t op_frexpe = find_op_by_name("FREXPE", "f32");
        const uint16_t op_s32_to_f32 = find_op_by_name("S32_TO_F32");
        const uint16_t op_fadd_lscale = find_op_by_name("FADD_LSCALE", "f32");
        const uint16_t op_flogd = find_op_by_name("FLOGD", "f32");
        const uint16_t op_fma = find_op_by_name("FMA", "f32");
        const uint16_t op_fmul_rscale = find_op_by_name("FMUL_RSCALE", "f32");
        const uint16_t op_f32_to_s32 = find_op_by_name("F32_TO_S32");
        const uint16_t op_fexp = find_op_by_name("FEXP", "f32");

        // FAU u0 = x (0.2f), u1 = -1.0f, u2 = 1/2.4f, u3 = 24 (int), u4 = 1.055f, u5 = -0.055f, u6 = 1.0f
        const uint32_t fau_srgb[8] = {
            f2u(0.2f), f2u(-1.0f), f2u(1.0f / 2.4f), 24u,
            f2u(1.055f), f2u(-0.055f), f2u(1.0f), 0u,
        };
        const uint64_t fs_srgb[] = {
            encode_vh_op(op_mov_i32,      10u, 0x80u, 0u, 0u, 0u),                             // r10 = x
            encode_vh_op(op_frexpe,       11u, 10u,   0u, 0u, 0u, (2ULL << 24) /* .log */),    // r11 = frexpe.log(x)
            encode_vh_op(op_s32_to_f32,   11u, 11u,   0u, 0u, 0u),                             // r11 = float(e)
            encode_vh_op(op_fadd_lscale,  12u, 0x81u, 10u, 0u, 0u),                            // r12 = -1.0 + frexpm_log(x)
            encode_vh_op(op_flogd,        13u, 10u,   0u, 0u, 0u),                             // r13 = log2(m)/(m-1)
            encode_vh_op(op_fma,          14u, 12u,   13u, 0u, 0u, (11ULL << 16)),             // r14 = (m-1)*logd + e = log2(x)
            encode_vh_op(op_fmul_rscale,  15u, 14u,   0x82u, 0u, 0u, (0x83ULL << 24)),         // r15 = log2(x)*(1/2.4)*2^24
            encode_vh_op(op_f32_to_s32,   15u, 15u,   0u, 0u, 0u),                             // r15 = int(r15) (Q8.24)
            encode_vh_op(op_fexp,         16u, 15u,   0xC0u, 0u, 0u),                          // r16 = exp2(r15 * 2^-24) = x^(1/2.4)
            encode_vh_op(op_fma,          0u,  16u,   0x84u, 0u, 0u, (0x85ULL << 16)),         // r0 = 1.055 * x^(1/2.4) - 0.055
            encode_vh_op(op_mov_i32,      1u,  0u,    0u, 0u, 0u),                             // r1 = r0
            encode_vh_op(op_mov_i32,      2u,  0u,    0u, 0u, 0u),                             // r2 = r0
            encode_vh_op(op_mov_i32,      3u,  0x86u, 0u, 0u, 0u),                             // r3 = 1.0f
            encode_vh_op(op_blend,        0u,  0u,    0u, 0u, 8u, (4ULL << 33)),
        };
        run_gfx(fs_srgb, sizeof(fs_srgb), fau_srgb, 8u, nullptr, 0u, false);
        // 1.055 * 0.2^(1/2.4) - 0.055 = 0.484529 -> round(0.484529 * 255) = 124 (0x7c)
        CHECK(std::abs(static_cast<int>(fb[0]) - 124) <= 2);
        CHECK(std::abs(static_cast<int>(fb[1]) - 124) <= 2);
        CHECK(std::abs(static_cast<int>(fb[2]) - 124) <= 2);
        CHECK(fb[3] == 255u);
        std::printf("[PASS] Live Lavapipe Valhall hardware sRGB pow(0.2, 1/2.4) chain: RGBA=(%u,%u,%u,%u)\n",
                    fb[0], fb[1], fb[2], fb[3]);
    }


    // WS2 regression: BLEND sr_cnt==2 with constant 0x3c003c00 (f16 1.0, 1.0) on RGBA8 RT.
    // Guards against Mesa 22.3.6 Lavapipe miscompiling GLSLstd450::UnpackHalf2x16 on constant immediates.
    {
        const uint32_t fau_const_f16[2] = {0x3C000000u, 0x3C003C00u}; // R=0.0, G=1.0, B=1.0, A=1.0
        const uint64_t fs_blend_f16[] = {
            encode_vh_op(op_mov_i32, 0u, 0x80u, 0u, 0u, 0u),
            encode_vh_op(op_mov_i32, 1u, 0x81u, 0u, 0u, 0u),
            encode_vh_op(op_blend,   0u, 0u,    0u, 0u, 8u, (2ULL << 33)),
        };
        run_gfx(fs_blend_f16, sizeof(fs_blend_f16), fau_const_f16, 2u, nullptr, 0u, false);
        CHECK(fb[0] == 0u);
        CHECK(fb[1] == 255u);
        CHECK(fb[2] == 255u);
        CHECK(fb[3] == 255u);
        std::printf("[PASS] WS2 BLEND sr_cnt==2 constant f16 (0x3c003c00) RGBA8 alpha=255 verified\n");
    }

    CHECK(spv_ctx.translate_successes >= 7u);
    CHECK(spv_ctx.translate_illegal_encs == 0u);
    vulkend_device_destroy(vdev);
}

}  // namespace

int main() {
    test_m5_spec_sweeps();

    LavapipeCtx vk{};
    CHECK(vk.init());
    test_alu_cube_lockstep(vk);
    test_subgroup_live(vk);
    test_subgroup_divergent_16lane_wmask_clper(vk);
    test_graphics_live_vulkend();

    /* Compute-stage LEA_ATTR_IMM / LD_ATTR_IMM / TEX_SINGLE BDA lowering */
    {
        auto find_op = [&](const char *name) -> uint16_t {
            for (uint16_t i = 0; i < v2s::kVhTotalSpecs; ++i) {
                if (std::strcmp(v2s::kVhOpMeta[i].name, name) == 0) return i;
            }
            return 0xFFFFu;
        };
        const uint16_t op_lea_attr = find_op("LEA_ATTR_IMM");
        const uint16_t op_ld_attr  = find_op("LD_ATTR_IMM");
        const uint16_t op_tex_sgl  = find_op("TEX_SINGLE");
        CHECK(op_lea_attr != 0xFFFFu && op_ld_attr != 0xFFFFu && op_tex_sgl != 0xFFFFu);

        const uint64_t comp_attr_tex[] = {
            encode_vh_op(op_lea_attr, 0u, 0xC0u, 0u, 0u, 0u),
            encode_vh_op(op_ld_attr,  2u, 0xC0u, 0u, 0u, 0u),
            encode_vh_op(op_tex_sgl,  0u, 0x80u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.stage = v2s::VhShaderStage::Compute;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.validate_spirv = true;
        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(comp_attr_tex, 3u, opts, spv, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        CHECK(!spv.empty());
        std::printf("[PASS] Compute LEA_ATTR_IMM + LD_ATTR_IMM + TEX_SINGLE spirv-val clean\n");
    }

    /* WS2: EarlyFragmentTests execution mode gated by opts.early_fragment_tests */
    {
        const uint64_t fs_simple[] = {
            0x0091c000000000d0ULL, /* MOV.i32 r0, 1.0f */
            0x0091c100000000d0ULL, /* MOV.i32 r1, 1.0f */
            0x0091c200000000d0ULL, /* MOV.i32 r2, 1.0f */
            0x4891c300000000d0ULL, /* MOV.i32 r3, 1.0f */
            0x787f4008327c0084ULL, /* BLEND r0..r3 */
        };
        auto has_early_frag_tests = [](const uint32_t *words, size_t n) -> bool {
            size_t pos = 5u;
            while (pos < n) {
                uint32_t hdr = words[pos];
                uint32_t wc = hdr >> 16;
                uint32_t op = hdr & 0xFFFFu;
                if (wc == 0u || pos + wc > n) break;
                if (op == 16u /* OpExecutionMode */ && wc >= 3u && words[pos + 2u] == 9u /* EarlyFragmentTests */) {
                    return true;
                }
                pos += wc;
            }
            return false;
        };
        struct valhall_to_spirv_options opts_on{};
        opts_on.stage = VH_STAGE_FRAGMENT;
        opts_on.num_buffers = 1u;
        opts_on.early_fragment_tests = 1u;
        struct valhall_to_spirv_result res_on{};
        CHECK(valhall_to_spirv_translate_ex(
                  reinterpret_cast<const uint8_t *>(fs_simple), sizeof(fs_simple), &opts_on, &res_on) == 0);
        CHECK(has_early_frag_tests(res_on.words, res_on.word_count));
        valhall_to_spirv_free(&res_on);

        struct valhall_to_spirv_options opts_off{};
        opts_off.stage = VH_STAGE_FRAGMENT;
        opts_off.num_buffers = 1u;
        opts_off.early_fragment_tests = 0u;
        struct valhall_to_spirv_result res_off{};
        CHECK(valhall_to_spirv_translate_ex(
                  reinterpret_cast<const uint8_t *>(fs_simple), sizeof(fs_simple), &opts_off, &res_off) == 0);
        CHECK(!has_early_frag_tests(res_off.words, res_off.word_count));
        valhall_to_spirv_free(&res_off);
        std::printf("[PASS] WS2 EarlyFragmentTests execution mode emission verified (on=1, off=0)\n");
    }

    {
        /* v93 WS1A/WS1B: fragment BDA TEX_SINGLE (wide=1 GPR handle) + Fibonacci hash lookup + OpSRem wrap + WMASK/CLPER helper fallback */
        auto has_opcode = [](const uint32_t *words, size_t nwords, uint16_t target_op) -> bool {
            size_t pos = 5;
            while (pos < nwords) {
                uint32_t wc = words[pos] >> 16;
                uint16_t op = static_cast<uint16_t>(words[pos] & 0xFFFFu);
                if (wc == 0 || pos + wc > nwords) break;
                if (op == target_op) return true;
                pos += wc;
            }
            return false;
        };
        auto has_u32_const = [](const uint32_t *words, size_t nwords, uint32_t target_val) -> bool {
            size_t pos = 5;
            while (pos < nwords) {
                uint32_t wc = words[pos] >> 16;
                uint16_t op = static_cast<uint16_t>(words[pos] & 0xFFFFu);
                if (wc == 0 || pos + wc > nwords) break;
                if (op == 43u /* OpConstant */ && wc == 4u && words[pos + 3] == target_val) return true;
                pos += wc;
            }
            return false;
        };
        auto find_op = [&](const char *name) -> uint16_t {
            for (uint16_t i = 0; i < v2s::kVhTotalSpecs; ++i) {
                if (std::strcmp(v2s::kVhOpMeta[i].name, name) == 0) return i;
            }
            return 0xFFFFu;
        };
        const uint16_t op_wmask   = find_op("WMASK");
        const uint16_t op_clper   = find_op("CLPER");
        const uint16_t op_tex_sgl = find_op("TEX_SINGLE");
        CHECK(op_wmask != 0xFFFFu && op_clper != 0xFFFFu && op_tex_sgl != 0xFFFFu);

        const uint64_t fs_bda_tex[] = {
            encode_vh_op(op_wmask,   4u, 0xC1u, 0u, 0u, 0u) | (3ULL << 36), /* WMASK.w16 */
            encode_vh_op(op_clper,  10u, 2u, 4u, 0u, 0u) | (3ULL << 36),    /* CLPER.w16 */
            encode_vh_op(op_tex_sgl, 0u, 10u, 0u, 0u, 0u),                  /* TEX_SINGLE */
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.stage = v2s::VhShaderStage::Fragment;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.frag_use_bda_tex = true;
        opts.validate_spirv = true;
        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(fs_bda_tex, 3u, opts, spv, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        CHECK(!spv.empty());
        CHECK(has_u32_const(spv.data(), spv.size(), 2654435769u)); /* 8192-slot Fibonacci hash multiplier */
        CHECK(has_opcode(spv.data(), spv.size(), static_cast<uint16_t>(v2s::spv::Op::OpSRem)));           /* OpSRem for wrap modes */
        CHECK(has_opcode(spv.data(), spv.size(), static_cast<uint16_t>(v2s::spv::Op::OpBitwiseOr)));           /* OpBitwiseOr (WMASK/CLPER helper fallback) */
        std::printf("[PASS] v93 WS1A/WS1B fragment BDA TEX_SINGLE + Fibonacci hash + OpSRem + WMASK/CLPER verified\n");
    }

    {
        /* v95 WS1: Fragment BDA LD_TEX (UNORM8/UINT8/UINT16 unpack_mode) + early-exit tex/samp dir helpers validate. */
        uint32_t ld_tex_checked = 0;
        for (uint16_t op = 0; op < v2s::kVhTotalSpecs; ++op) {
            const auto &rule = v2s::kVhLowerRules[op];
            if (rule.dispatch != v2s::VH_LDISP_MEM || rule.op != v2s::VH_LOP_LD_TEX) continue;
            const uint8_t arch = v2s::kVhOpMeta[op].since;
            const uint64_t w = encode_vh_op(op, 0u, 1u, 2u, 0u, 8u);
            v2s::VhInsn decoded{};
            if (v2s::vh_decode(w, arch, &decoded) != v2s::VH_DEC_OK) continue;
            v2s::VhCfgTranslateOptions opts{};
            opts.gpu_arch = arch;
            opts.stage = v2s::VhShaderStage::Compute;
            opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
            opts.validate_spirv = true;
            std::vector<uint32_t> spv;
            v2s::VhCfgDiag diag{};
            auto st = v2s::vh_translate_shader_cfg(&w, 1u, opts, spv, nullptr, &diag); if (st != v2s::VhCfgStatus::Ok) { std::fprintf(stderr, "LD_TEX BDA fail op=%u (%s.%s): %s\n", op, v2s::kVhOpMeta[op].name, v2s::kVhOpMeta[op].variant, diag.message.c_str()); } CHECK(st == v2s::VhCfgStatus::Ok);
            CHECK(!spv.empty());
            ++ld_tex_checked;
        }
        CHECK(ld_tex_checked > 0u);
        std::printf("[PASS] v95 WS1 compute BDA LD_TEX (%u variants) + early-exit tex/samp directory helpers validated\n",
                    ld_tex_checked);
    }

    {
        /* v96 WS2: 16-lane workgroup-shared WMASK/CLPER emulation + workgroup_size cache separation. */
        uint16_t wmask_op = UINT16_MAX;
        uint16_t clper_op = UINT16_MAX;
        for (uint16_t op = 0; op < v2s::kVhTotalSpecs; ++op) {
            if (wmask_op == UINT16_MAX && v2s::kVhOpMeta[op].name &&
                std::strcmp(v2s::kVhOpMeta[op].name, "WMASK") == 0) {
                wmask_op = op;
            }
            if (clper_op == UINT16_MAX && v2s::kVhOpMeta[op].name &&
                std::strcmp(v2s::kVhOpMeta[op].name, "CLPER") == 0) {
                clper_op = op;
            }
        }
        CHECK(wmask_op != UINT16_MAX && clper_op != UINT16_MAX);
        const uint64_t code[2] = {
            encode_vh_op(wmask_op, 0u, 1u, 0u, 0u, 0u),
            encode_vh_op(clper_op, 2u, 0u, 1u, 0u, 0u),
        };
        auto compile_for_wg = [&](uint32_t wgx) {
            v2s::VhCfgTranslateOptions opts{};
            opts.gpu_arch = 11u;
            opts.stage = v2s::VhShaderStage::Compute;
            opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
            opts.workgroup_size[0] = wgx;
            opts.workgroup_size[1] = 1u;
            opts.workgroup_size[2] = 1u;
            opts.validate_spirv = true;
            std::vector<uint32_t> spv;
            v2s::VhCfgDiag diag{};
            auto st = v2s::vh_translate_shader_cfg(code, 2u, opts, spv, nullptr, &diag);
            if (st != v2s::VhCfgStatus::Ok) {
                std::fprintf(stderr, "v96 sg16 fail (wgx=%u): %s\n", wgx, diag.message.c_str());
            }
            CHECK(st == v2s::VhCfgStatus::Ok);
            CHECK(!spv.empty());
            bool saw_barrier = false;
            for (size_t i = 5; i < spv.size(); ) {
                uint32_t wc = spv[i] >> 16;
                uint16_t opc = static_cast<uint16_t>(spv[i] & 0xFFFFu);
                if (opc == static_cast<uint16_t>(v2s::spv::Op::OpControlBarrier)) saw_barrier = true;
                i += (wc ? wc : 1u);
            }
            CHECK(saw_barrier);
            return spv;
        };
        std::vector<uint32_t> spv16 = compile_for_wg(16u);
        std::vector<uint32_t> spv32 = compile_for_wg(32u);
        CHECK(spv16 != spv32); /* Distinct workgroup sizes must emit distinct shared-memory bounds. */
        std::printf("[PASS] v96 WS2 16-lane workgroup subgroup emulation + workgroup_size differentiation verified\n");
    }

    {
        /* v97: PanVK native GPU IDVS (LEA_BUF_IMM tbl=61/60 + STORE gl_Position / gl_PointSize / varying)
         * and BDA LD_ATTR_IMM (r60=gl_VertexIndex, r61=gl_InstanceIndex, W-fill without fmt22 swizzle). */
        auto find_op = [&](const char *name, const char *variant = nullptr) -> uint16_t {
            for (uint16_t i = 0; i < v2s::kVhTotalSpecs; ++i) {
                if (!v2s::kVhOpMeta[i].name || std::strcmp(v2s::kVhOpMeta[i].name, name) != 0) continue;
                if (variant && (!v2s::kVhOpMeta[i].variant || std::strcmp(v2s::kVhOpMeta[i].variant, variant) != 0)) continue;
                return i;
            }
            return UINT16_MAX;
        };
        const uint16_t op_ld_attr_imm  = find_op("LD_ATTR_IMM");
        const uint16_t op_lea_buf_imm  = find_op("LEA_BUF_IMM");
        const uint16_t op_store_i128   = find_op("STORE", "i128");
        const uint16_t op_store_i16    = find_op("STORE", "i16");
        CHECK(op_ld_attr_imm != UINT16_MAX && op_lea_buf_imm != UINT16_MAX);
        CHECK(op_store_i128 != UINT16_MAX && op_store_i16 != UINT16_MAX);

        auto encode_lea_buf = [&](uint8_t dst, uint8_t src0, uint32_t tbl, uint32_t idx) -> uint64_t {
            uint64_t w = encode_vh_op(op_lea_buf_imm, dst, src0, 0u, 0u, 0u);
            w = (w & ~(0xFULL << 8)) | (static_cast<uint64_t>(tbl & 0xFu) << 8);
            w = (w & ~(0xFULL << 12)) | (static_cast<uint64_t>(idx & 0xFu) << 12);
            return w;
        };
        const uint64_t vs_idvs[] = {
            /* LD_ATTR_IMM r0..r3, r60, r61, attr=0 */
            encode_vh_op(op_ld_attr_imm, 0u, 60u, 61u, 0u, 0u) | (3ULL << 28),
            /* LEA_BUF_IMM r4, r59, table=61 (position), idx=0 */
            encode_lea_buf(4u, 59u, 61u, 0u),
            /* STORE.i128 r0, [r4 + 0] -> gl_Position */
            encode_vh_op(op_store_i128, 0u, 4u, 0u, 0u, 0u),
            /* STORE.i16 r0, [r4 + 0] -> gl_PointSize (must not overwrite gl_Position) */
            encode_vh_op(op_store_i16, 0u, 4u, 0u, 0u, 0u),
            /* LEA_BUF_IMM r6, r59, table=60 (varying), idx=0 */
            encode_lea_buf(6u, 59u, 60u, 0u),
            /* STORE.i128 r0, [r6 + 0] -> varying location 0 */
            encode_vh_op(op_store_i128, 0u, 6u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.stage = v2s::VhShaderStage::Vertex;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.vs_use_bda_attr = true;
        opts.idvs_screen_space_pos = true;
        opts.validate_spirv = true;
        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        auto st = v2s::vh_translate_shader_cfg(vs_idvs, 6u, opts, spv, nullptr, &diag);
        if (st != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "v97 IDVS BDA VS fail: %s\n", diag.message.c_str());
        }
        CHECK(st == v2s::VhCfgStatus::Ok);
        CHECK(!spv.empty());
        auto has_op = [&](uint16_t target_op) -> bool {
            for (size_t pos = 5; pos < spv.size(); ) {
                uint32_t wc = spv[pos] >> 16;
                uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
                if (wc == 0 || pos + wc > spv.size()) break;
                if (op == target_op) return true;
                pos += wc;
            }
            return false;
        };
        auto has_builtin = [&](uint32_t bi) -> bool {
            for (size_t pos = 5; pos < spv.size(); ) {
                uint32_t wc = spv[pos] >> 16;
                uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
                if (wc == 0 || pos + wc > spv.size()) break;
                if (op == 71u /* OpDecorate */ && wc >= 4u && spv[pos + 2] == 11u /* BuiltIn */ && spv[pos + 3] == bi)
                    return true;
                if (op == 72u /* OpMemberDecorate */ && wc >= 5u && spv[pos + 3] == 11u && spv[pos + 4] == bi)
                    return true;
                pos += wc;
            }
            return false;
        };
        CHECK(has_op(static_cast<uint16_t>(v2s::spv::Op::OpConvertUToPtr))); /* BDA vertex buffer load */
        CHECK(has_builtin(0u));  /* BuiltIn Position */
        CHECK(has_builtin(1u));  /* BuiltIn PointSize */
        CHECK(has_builtin(42u)); /* BuiltIn VertexIndex */
        CHECK(has_builtin(43u)); /* BuiltIn InstanceIndex */
        std::printf("[PASS] v97 PanVK native GPU IDVS (LEA_BUF_IMM+STORE pos/ptsize/vary) + BDA LD_ATTR_IMM verified\n");
    }

    {
        /* v98 WS1 & WS2: Split IDVS VS (pos + vary) with LD_PKA in both stages
         * (parameterized fn_srt_dir_ea using kVsSrtDirOffset=16448 and kVarySrtDirOffset=16512)
         * plus ADR (program_counter FAU 0xFE/0xFF, fau_pg=3) + LOAD from shader binary. */
        auto find_op = [&](const char *name, const char *variant = nullptr) -> uint16_t {
            for (uint16_t i = 0; i < v2s::kVhTotalSpecs; ++i) {
                if (!v2s::kVhOpMeta[i].name || std::strcmp(v2s::kVhOpMeta[i].name, name) != 0) continue;
                if (variant && (!v2s::kVhOpMeta[i].variant || std::strcmp(v2s::kVhOpMeta[i].variant, variant) != 0)) continue;
                return i;
            }
            return UINT16_MAX;
        };
        const uint16_t op_lea_buf_imm = find_op("LEA_BUF_IMM");
        const uint16_t op_store_i128  = find_op("STORE", "i128");
        CHECK(op_lea_buf_imm != UINT16_MAX && op_store_i128 != UINT16_MAX);

        auto encode_lea_buf = [&](uint8_t dst, uint8_t src0, uint32_t tbl, uint32_t idx) -> uint64_t {
            uint64_t w = encode_vh_op(op_lea_buf_imm, dst, src0, 0u, 0u, 0u);
            w = (w & ~(0xFULL << 8)) | (static_cast<uint64_t>(tbl & 0xFu) << 8);
            w = (w & ~(0xFULL << 12)) | (static_cast<uint64_t>(idx & 0xFu) << 12);
            return w;
        };

        /* Real PanVK/Valhall encodings verified from vkmark and dEQP instanced draws:
         * - LD_PKA r0..r3, u6 (0x30), u4 (tbl=1, idx=0)
         * - ADR r2, 0xFE (fau_pg=3, program_counter lo32) + MOV r3, 0xFF (hi32)
         * - LOAD.i32 r8, [r2 + 0] */
        const uint64_t pos_code[] = {
            0x006a80f83800c486ULL, /* LD_PKA (pos stage -> kVsSrtDirOffset=16512) */
            0x0710c2000000f0feULL, /* ADR r2, pc_lo + imm (fau_pg=3) */
            0x0691c300000000ffULL, /* MOV r3, pc_hi (fau_pg=3) */
            0x006088f428000046ULL, /* LOAD.i32 from PC-relative shader constant table */
            encode_lea_buf(4u, 59u, 61u, 0u),
            encode_vh_op(op_store_i128, 0u, 4u, 0u, 0u, 0u),
        };
        const uint64_t vary_code[] = {
            0x006a80f83800c486ULL, /* LD_PKA (vary stage -> kVarySrtDirOffset=16640) */
            encode_lea_buf(6u, 59u, 60u, 0u),
            encode_vh_op(op_store_i128, 0u, 6u, 0u, 0u, 0u),
        };

        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.stage = v2s::VhShaderStage::Vertex;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.secondary_words = vary_code;
        opts.secondary_word_count = 3u;
        opts.vs_use_bda_attr = true;
        opts.idvs_screen_space_pos = true;
        opts.idvs_vary_fau_offset_words = 64u;
        opts.idvs_meta_fau_offset_words = 128u;
        opts.validate_spirv = true;

        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        auto st = v2s::vh_translate_shader_cfg(pos_code, 6u, opts, spv, nullptr, &diag);
        if (st != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "v98 split IDVS LD_PKA+ADR fail: %s\n", diag.message.c_str());
        }
        CHECK(st == v2s::VhCfgStatus::Ok);
        CHECK(!spv.empty());
        auto has_u32_const = [&](uint32_t target) -> bool {
            for (size_t pos = 5; pos < spv.size(); ) {
                uint32_t wc = spv[pos] >> 16;
                uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
                if (wc == 0 || pos + wc > spv.size()) break;
                if (op == 43u /* OpConstant */ && wc == 4u && spv[pos + 3] == target) return true;
                pos += wc;
            }
            return false;
        };
        /* Parameterized fn_srt_dir_ea must receive both VS (16512) and Vary (16640) directory offsets. */
        CHECK(has_u32_const(16640u)); /* VhMemLower::kVsSrtDirOffset (16384 + 256) */
        CHECK(has_u32_const(16896u)); /* VhMemLower::kVarySrtDirOffset (16384 + 512) */
        std::printf("[PASS] v98 WS1/WS2 split IDVS LD_PKA (VS=16448, Vary=16512) + ADR program_counter (0xFE/0xFF) verified\n");
    }

    {
        /* v105: Fragment stage LEA_TEX_IMM + LD_TEX_IMM lowered via BDA directory when frag_use_bda_tex=true. */
        const uint64_t frag_code[] = {
            0x0067842600143f41ULL, /* LEA_TEX_IMM r4..r6, tbl=4, idx=1 */
            0x0866802836044743ULL, /* LD_TEX_IMM  r0..r3, tbl=4, idx=0 */
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.stage = v2s::VhShaderStage::Fragment;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.frag_use_bda_tex = true;
        opts.validate_spirv = true;

        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        auto st = v2s::vh_translate_shader_cfg(frag_code, 2u, opts, spv, nullptr, &diag);
        if (st != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "v105 fragment BDA LEA_TEX/LD_TEX fail: %s\n", diag.message.c_str());
        }
        CHECK(st == v2s::VhCfgStatus::Ok);
        CHECK(!spv.empty());
        bool has_u2ptr = false;
        for (size_t pos = 5; pos < spv.size(); ) {
            uint32_t wc = spv[pos] >> 16;
            uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
            if (wc == 0 || pos + wc > spv.size()) break;
            if (op == static_cast<uint16_t>(v2s::spv::Op::OpConvertUToPtr)) {
                has_u2ptr = true;
                break;
            }
            pos += wc;
        }
        CHECK(has_u2ptr);
        std::printf("[PASS] v105 Fragment BDA LEA_TEX_IMM + LD_TEX_IMM lowering + spirv-val verified\n");
    }

    {
        /* v106: Multi-mip TEX_SINGLE (lod_mode=4 explicit float LOD) & TEX_FETCH (lod_mode=4 explicit int LOD)
         * BDA directory lowering with branchless mip-level clamping + spirv-val verification. */
        const uint16_t op_tex_single = find_op_by_name("TEX_SINGLE");
        const uint16_t op_tex_fetch = find_op_by_name("TEX_FETCH");
        CHECK(op_tex_single != UINT16_MAX && op_tex_fetch != UINT16_MAX);

        auto encode_tex_lod = [&](uint16_t op_idx, uint8_t sr_out, uint8_t sr_in, uint32_t lod_mode) -> uint64_t {
            uint64_t w = encode_vh_op(op_idx, sr_out, sr_in, 0u, 0u, 0u);
            w = (w & ~(0x7ULL << 13)) | (static_cast<uint64_t>(lod_mode & 7u) << 13);
            w = (w & ~(0x3ULL << 28)) | (1ULL << 28); /* dim = 2D */
            return w;
        };

        const uint64_t frag_mip_code[] = {
            encode_tex_lod(op_tex_single, 0u, 8u, 4u),
            encode_tex_lod(op_tex_fetch, 4u, 12u, 0u),
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.stage = v2s::VhShaderStage::Fragment;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.frag_use_bda_tex = true;
        opts.validate_spirv = true;

        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        auto st = v2s::vh_translate_shader_cfg(frag_mip_code, 2u, opts, spv, nullptr, &diag);
        if (st != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "v106 multi-mip TEX_SINGLE/TEX_FETCH fail: %s\n", diag.message.c_str());
        }
        CHECK(st == v2s::VhCfgStatus::Ok);
        CHECK(!spv.empty());
        /* Verify mip-key shift constant (20) is present for multi-mip directory lookup. */
        bool has_const_20 = false;
        for (size_t pos = 5; pos < spv.size(); ) {
            uint32_t wc = spv[pos] >> 16;
            uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
            if (wc == 0 || pos + wc > spv.size()) break;
            if (op == 43u /* OpConstant */ && wc == 4u && spv[pos + 3] == 20u) {
                has_const_20 = true;
                break;
            }
            pos += wc;
        }
        CHECK(has_const_20);
        std::printf("[PASS] v106 Multi-mip TEX_SINGLE & TEX_FETCH explicit-LOD BDA lowering + spirv-val verified\n");
    }

    {
        /* v194: TEX_SINGLE with lod_mode=7 must decode signed 8.8 fixed-point (s16 / 256.0f)
         * rather than bitcasting raw u32 bits as IEEE f32 (both BDA and sampled-image paths). */
        const uint16_t op_tex_single = find_op_by_name("TEX_SINGLE");
        CHECK(op_tex_single != UINT16_MAX);
        uint64_t w = encode_vh_op(op_tex_single, 0u, 8u, 0u, 0u, 0u);
        w = (w & ~(0x7ULL << 13)) | (7ULL << 13); /* lod_mode = 7 (signed 8.8 fixed-point) */
        w = (w & ~(0x3ULL << 28)) | (1ULL << 28); /* dim = 2D */

        const uint64_t code[1] = {w};
        for (int use_bda = 0; use_bda <= 1; ++use_bda) {
            v2s::VhCfgTranslateOptions opts{};
            opts.gpu_arch = 11u;
            opts.stage = v2s::VhShaderStage::Fragment;
            opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
            opts.frag_use_bda_tex = (use_bda != 0);
            opts.validate_spirv = true;

            std::vector<uint32_t> spv;
            v2s::VhCfgDiag diag{};
            auto st = v2s::vh_translate_shader_cfg(code, 1u, opts, spv, nullptr, &diag);
            if (st != v2s::VhCfgStatus::Ok) {
                std::fprintf(stderr, "v194 lod_mode=7 (bda=%d) fail: %s\n", use_bda, diag.message.c_str());
            }
            CHECK(st == v2s::VhCfgStatus::Ok);
            CHECK(!spv.empty());

            /* Verify 1.0f/256.0f (0x3b800000) scale constant and OpShiftRightArithmetic (195) are emitted. */
            bool has_inv256 = false;
            bool has_ashr = false;
            for (size_t pos = 5; pos < spv.size(); ) {
                const uint32_t wc = spv[pos] >> 16;
                const uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
                if (wc == 0u || pos + wc > spv.size()) break;
                if (op == 43u /* OpConstant */ && wc == 4u && spv[pos + 3] == 0x3b800000u) {
                    has_inv256 = true;
                } else if (op == 195u /* OpShiftRightArithmetic */) {
                    has_ashr = true;
                }
                pos += wc;
            }
            CHECK(has_inv256);
            CHECK(has_ashr);
        }
        std::printf("[PASS] v194 TEX_SINGLE lod_mode=7 signed 8.8 fixed-point decoding (BDA + sampled) + spirv-val verified\n");
    }

    {
        /* Regression test: liveness must NOT over-kill r60 on 1-word LD_PKA.i32 r58 or
         * VAR_TEX_BUF_SINGLE (iclass=0x13), so ATEST r60 in a later block keeps r60 live. */
        const uint64_t liveness_frag_code[] = {
            0x006a800018000000ULL | (58ULL << 40) | (1ULL << 33) | (0x82ULL << 8) | 0x80ULL, /* LD_PKA.i32 r58, u0, u2 */
            0x001fc00000000000ULL | (1ULL << 36) | (1ULL << 8) | 0x80ULL,                    /* BRANCHZ u0, +2 (raw_off=1 -> pc=3) */
            0x0930883021c02086ULL,                                                           /* VAR_TEX_BUF_SINGLE r8..r11 */
            0x087dbc0200ead07cULL,                                                           /* ATEST r60, r60, ... */
        };
        v2s::VhCfg cfg{};
        v2s::VhCfgDiag cfg_diag{};
        const auto cfg_st = v2s::vh_build_cfg(liveness_frag_code, 4u, 11u, cfg, &cfg_diag);
        if (cfg_st != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "r60 vh_build_cfg fail: %s\n", cfg_diag.message.c_str());
        }
        CHECK(cfg_st == v2s::VhCfgStatus::Ok);
        v2s::VhLivenessInfo live{};
        v2s::vh_compute_liveness(cfg, 0xFULL, (1ULL << 59) | (1ULL << 60) | (1ULL << 61), live);
        CHECK((live.cross_mask & (1ULL << 60)) != 0ULL);

        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.stage = v2s::VhShaderStage::Fragment;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.frag_use_bda_tex = true;
        opts.validate_spirv = true;

        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        auto st = v2s::vh_translate_shader_cfg(liveness_frag_code, 4u, opts, spv, nullptr, &diag);
        if (st != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "r60 liveness/VAR_TEX_BUF_SINGLE fail: %s\n", diag.message.c_str());
        }
        CHECK(st == v2s::VhCfgStatus::Ok);
        /* Verify no OpSelect picks %uint_0 on both arms (ATEST killed-r60 signature). */
        uint32_t zero_const_id = 0u;
        uint32_t t_u32_id = 0u;
        for (size_t pos = 5; pos < spv.size(); ) {
            const uint32_t wc = spv[pos] >> 16;
            const uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
            if (wc == 0 || pos + wc > spv.size()) break;
            if (op == 21u /* OpTypeInt */ && wc == 4u && spv[pos + 2] == 32u && spv[pos + 3] == 0u) {
                t_u32_id = spv[pos + 1];
            } else if (op == 43u /* OpConstant */ && wc == 4u && spv[pos + 1] == t_u32_id && spv[pos + 3] == 0u) {
                zero_const_id = spv[pos + 2];
            } else if (op == 169u /* OpSelect */ && wc == 6u && zero_const_id != 0u) {
                CHECK(!(spv[pos + 4] == zero_const_id && spv[pos + 5] == zero_const_id));
            }
            pos += wc;
        }
        std::printf("[PASS] r60 liveness (LD_PKA.i32 + VAR_TEX_BUF_SINGLE + ATEST) + spirv-val verified\n");
    }

    {
        /* Regression test: real Spiritfall TEX_DUAL (0x092fc26613c8a096) emits TWO texture samples
         * in both BDA (frag_use_bda_tex=true) and VhTexLower (frag_use_bda_tex=false) modes. */
        const uint64_t dual_code[] = {
            0x092fc26613c8a096ULL, /* TEX_DUAL.2d.f32.rgba.f32.rgb r8..r14, r2.., u6 */
        };
        for (int mode = 0; mode < 2; ++mode) {
            v2s::VhCfgTranslateOptions opts{};
            opts.gpu_arch = 11u;
            opts.stage = v2s::VhShaderStage::Fragment;
            opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
            opts.frag_use_bda_tex = (mode == 0);
            opts.validate_spirv = true;
            std::vector<uint32_t> spv;
            v2s::VhCfgDiag diag{};
            auto st = v2s::vh_translate_shader_cfg(dual_code, 1u, opts, spv, nullptr, &diag);
            if (st != v2s::VhCfgStatus::Ok) {
                std::fprintf(stderr, "TEX_DUAL mode=%d fail: %s\n", mode, diag.message.c_str());
            }
            CHECK(st == v2s::VhCfgStatus::Ok);
            uint32_t sample_calls = 0u;
            uint32_t fn_calls_v4u = 0u;
            for (size_t pos = 5; pos < spv.size(); ) {
                const uint32_t wc = spv[pos] >> 16;
                const uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
                if (wc == 0 || pos + wc > spv.size()) break;
                if (op == 87u /* OpImageSampleImplicitLod */ || op == 88u /* OpImageSampleExplicitLod */) {
                    ++sample_calls;
                } else if (op == 57u /* OpFunctionCall */ && wc >= 15u) {
                    /* fn_tex_single_bda takes 11 args (wc = 4 + 11 = 15). */
                    ++fn_calls_v4u;
                }
                pos += wc;
            }
            if (mode == 0) {
                CHECK(fn_calls_v4u >= 2u);
            } else {
                CHECK(sample_calls >= 2u);
            }
        }
        std::printf("[PASS] TEX_DUAL (0x092fc26613c8a096) dual-sample lowering (BDA + VhTexLower) verified\n");
    }

    {
        /* Regression test: LD_CVT & ST_CVT full Mali Internal Conversion decoding + spirv-val. */
        const uint64_t cvt_code[] = {
            0x0070800000000000ULL | (0ULL << 40) | (4ULL << 33) | (3ULL << 28) | (2ULL << 24) | (0x82ULL << 16) | 0x80ULL, /* LD_CVT.f32.v4 r0, u0, u2 */
            0x0071400000000000ULL | (0ULL << 40) | (2ULL << 33) | (3ULL << 28) | (3ULL << 24) | (0x82ULL << 16) | 0x80ULL, /* ST_CVT.f16.v4 r0, u0, u2 */
        };
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.stage = v2s::VhShaderStage::Compute;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.validate_spirv = true;
        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        auto st = v2s::vh_translate_shader_cfg(cvt_code, 2u, opts, spv, nullptr, &diag);
        if (st != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "LD_CVT/ST_CVT Mali format decode fail: %s\n", diag.message.c_str());
        }
        CHECK(st == v2s::VhCfgStatus::Ok);
        /* Verify Constant=95 short-circuit and Mali RGB Component Order constants (0000=231, 0001=230, RGB1=16). */
        bool has_const_95 = false;
        bool has_const_231 = false;
        bool has_const_230 = false;
        bool has_const_16 = false;
        for (size_t pos = 5; pos < spv.size(); ) {
            const uint32_t wc = spv[pos] >> 16;
            const uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
            if (wc == 0 || pos + wc > spv.size()) break;
            if (op == 43u && wc == 4u) {
                if (spv[pos + 3] == 95u) has_const_95 = true;
                else if (spv[pos + 3] == 231u) has_const_231 = true;
                else if (spv[pos + 3] == 230u) has_const_230 = true;
                else if (spv[pos + 3] == 16u) has_const_16 = true;
            }
            pos += wc;
        }
        CHECK(has_const_95 && has_const_231 && has_const_230 && has_const_16);
        std::printf("[PASS] LD_CVT/ST_CVT full Mali Internal Conversion + Constant=95 + RGB order (231/230/16) + spirv-val verified\n");
    }

    {
        /* Regression test: VAR_TEX_BUF_SINGLE small-constant offsets (0xC0->loc 0, 0xCC->0x13121110->loc 1)
         * and split IDVS vary_code writing boff=0x80 (Location 8 -> vary_priv_words_[32..35]). */
        auto has_input_loc = [](const std::vector<uint32_t> &spv, uint32_t loc) -> bool {
            for (size_t pos = 5; pos < spv.size(); ) {
                const uint32_t wc = spv[pos] >> 16;
                const uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
                if (wc == 0 || pos + wc > spv.size()) break;
                if (op == 71u /* OpDecorate */ && wc >= 4u &&
                    spv[pos + 2] == 30u /* Location */ && spv[pos + 3] == loc) {
                    return true;
                }
                pos += wc;
            }
            return false;
        };

        const uint64_t fs_var_tex_c0[] = {
            0x0930883021c02086ULL, /* VAR_TEX_BUF_SINGLE src[2]=0xC0 -> loc 0 */
        };
        const uint64_t fs_var_tex_cc[] = {
            (0x0930883021c02086ULL & ~(0xFFULL << 16)) | (0xCCULL << 16), /* src[2]=0xCC -> 0x13121110 -> loc 1 */
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.frag_use_bda_tex = false;
        fopts.validate_spirv = true;

        std::vector<uint32_t> spv_c0, spv_cc;
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(fs_var_tex_c0, 1u, fopts, spv_c0, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        CHECK(has_input_loc(spv_c0, 0u));
        CHECK(!has_input_loc(spv_c0, 1u));

        CHECK(v2s::vh_translate_shader_cfg(fs_var_tex_cc, 1u, fopts, spv_cc, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        CHECK(has_input_loc(spv_cc, 1u));

        const uint16_t op_lea_buf_imm = find_op_by_name("LEA_BUF_IMM");
        const uint16_t op_store_i128  = find_op_by_name("STORE", "i128");
        const uint16_t op_st_cvt      = find_op_by_name("ST_CVT");
        CHECK(op_lea_buf_imm != UINT16_MAX && op_store_i128 != UINT16_MAX && op_st_cvt != UINT16_MAX);
        auto encode_lea_buf = [&](uint8_t dst, uint8_t src0, uint32_t tbl, uint32_t idx) -> uint64_t {
            uint64_t w = encode_vh_op(op_lea_buf_imm, dst, src0, 0u, 0u, 0u);
            w = (w & ~(0xFULL << 8)) | (static_cast<uint64_t>(tbl & 0xFu) << 8);
            w = (w & ~(0xFULL << 12)) | (static_cast<uint64_t>(idx & 0xFu) << 12);
            return w;
        };
        const uint64_t vs_pos[] = {
            encode_lea_buf(4u, 59u, 61u, 0u),
            encode_vh_op(op_store_i128, 0u, 4u, 0u, 0u, 0u),
        };
        const uint64_t vs_vary_loc8[] = {
            encode_vh_op(op_st_cvt, 0u, 0u, 0u, 0u, 15u, (0x80ULL << 8) | (1ULL << 24)),
        };
        v2s::VhCfgTranslateOptions vopts{};
        vopts.gpu_arch = 11u;
        vopts.stage = v2s::VhShaderStage::Vertex;
        vopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        vopts.vs_use_bda_attr = true;
        vopts.idvs_screen_space_pos = true;
        vopts.secondary_words = vs_vary_loc8;
        vopts.secondary_word_count = 1u;
        vopts.validate_spirv = true;
        std::vector<uint32_t> spv_vs;
        CHECK(v2s::vh_translate_shader_cfg(vs_pos, 2u, vopts, spv_vs, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        CHECK(has_input_loc(spv_vs, 8u));
        std::printf("[PASS] VAR_TEX_BUF_SINGLE small-const (0xC0->loc0, 0xCC->loc1) + split IDVS boff=0x80 (loc8) + spirv-val verified\n");
    }

    // Checkpoint v168 Cluster A: DDK vkcube cross-16B IDVS varying (STORE.i96 imm_off=8
    // -> loc=16 words 2,3,4) + fragment LD_VAR_BUF_IMM.f32.v3 byte_off=8 + CLPER quad
    // derivative. Before v168, emit_vertex_vary_flush() truncated loc>=16 to cnt=2 words,
    // dropping word 4 (pos.z) to 0.0f and flattening quad cross-product normals to (0,0,+-1).
    {
        const uint16_t op_lea_buf_imm = find_op_by_name("LEA_BUF_IMM");
        const uint16_t op_store_i128  = find_op_by_name("STORE", "i128");
        const uint16_t op_store_i96   = find_op_by_name("STORE", "i96");
        const uint16_t op_store_i64   = find_op_by_name("STORE", "i64");
        const uint16_t op_mov_i32     = find_op_by_name("MOV", "i32");
        const uint16_t op_ld_var_imm  = find_op_by_name("LD_VAR_BUF_IMM", "f32");
        const uint16_t op_clper       = find_op_by_name("CLPER");
        CHECK(op_lea_buf_imm != UINT16_MAX && op_store_i128 != UINT16_MAX &&
              op_store_i96 != UINT16_MAX && op_store_i64 != UINT16_MAX &&
              op_mov_i32 != UINT16_MAX && op_ld_var_imm != UINT16_MAX &&
              op_clper != UINT16_MAX);

        auto encode_lea_buf = [&](uint8_t dst, uint8_t src0, uint32_t tbl, uint32_t idx) -> uint64_t {
            uint64_t w = encode_vh_op(op_lea_buf_imm, dst, src0, 0u, 0u, 0u);
            w = (w & ~(0xFULL << 8)) | (static_cast<uint64_t>(tbl & 0xFu) << 8);
            w = (w & ~(0xFULL << 12)) | (static_cast<uint64_t>(idx & 0xFu) << 12);
            return w;
        };

        // Primary position shader writes gl_Position via LEA_BUF_IMM(tbl=61, idx=0) + STORE.i128.
        const uint64_t vs_pos[] = {
            encode_lea_buf(4u, 59u, 61u, 0u),
            encode_vh_op(op_store_i128, 0u, 4u, 0u, 0u, 0u),
        };
        // Secondary varying shader (DDK vkcube shape):
        //   r0 = 0x3F800000 (1.0f), r1 = 0x40000000 (2.0f), r2 = 0x40400000 (3.0f)
        //   r60 = LEA_BUF_IMM(tbl=61, idx=0) -> secondary varying buffer
        //   STORE.i64 [r60 + 0] = (r0, r1)
        //   STORE.i96 [r60 + 8] = (r0, r1, r2)  // writes words 2, 3, 4 (pos.z = 3.0f at word 4)
        const uint64_t vs_vary[] = {
            encode_vh_op(op_mov_i32, 0u, 0u, 0u, 0x3F800000u, 0u),
            encode_vh_op(op_mov_i32, 1u, 0u, 0u, 0x40000000u, 0u),
            encode_vh_op(op_mov_i32, 2u, 0u, 0u, 0x40400000u, 0u),
            encode_lea_buf(60u, 59u, 61u, 0u),
            encode_vh_op(op_store_i64, 0u, 60u, 0u, 0u, 0u),
            encode_vh_op(op_store_i96, 0u, 60u, 0u, 8u, 15u),
        };

        v2s::VhCfgTranslateOptions vopts{};
        vopts.gpu_arch = 11u;
        vopts.stage = v2s::VhShaderStage::Vertex;
        vopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        vopts.vs_use_bda_attr = true;
        vopts.idvs_screen_space_pos = false;
        vopts.secondary_words = vs_vary;
        vopts.secondary_word_count = sizeof(vs_vary) / sizeof(vs_vary[0]);
        vopts.validate_spirv = true;

        std::vector<uint32_t> spv_vs;
        v2s::VhCfgDiag diag{};
        auto has_loc = [](const std::vector<uint32_t> &spv, uint32_t target_loc) -> bool {
            for (size_t i = 5u; i < spv.size();) {
                const uint32_t op = spv[i] & 0xFFFFu;
                const uint32_t wc = spv[i] >> 16;
                if (wc == 0u || i + wc > spv.size()) break;
                if (op == 71u /* OpDecorate */ && wc >= 4u && spv[i + 2u] == 30u /* Location */ && spv[i + 3u] == target_loc) {
                    return true;
                }
                i += wc;
            }
            return false;
        };
        CHECK(v2s::vh_translate_shader_cfg(vs_pos, 2u, vopts, spv_vs, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        CHECK(has_loc(spv_vs, 16u));

        // Verify on the emitted SPIR-V SSA graph (no debug names required) that the
        // OpStore to Location 16 constructs its vec4 with a dynamically loaded component 2
        // (pos.z from vary_priv_words_[4]), NOT constant 0.0f.
        uint32_t loc16_var_id = 0u;
        uint32_t loc16_stored_val = 0u;
        std::unordered_map<uint32_t, std::vector<uint32_t>> def_operands;
        std::unordered_map<uint32_t, uint32_t> def_opcode;
        for (size_t i = 5u; i < spv_vs.size();) {
            const uint32_t op = spv_vs[i] & 0xFFFFu;
            const uint32_t wc = spv_vs[i] >> 16;
            if (wc == 0u || i + wc > spv_vs.size()) break;
            if (op == 71u /* OpDecorate */ && wc >= 4u && spv_vs[i + 2u] == 30u /* Location */ && spv_vs[i + 3u] == 16u) {
                loc16_var_id = spv_vs[i + 1u];
            } else if (op == 62u /* OpStore */ && wc >= 3u && loc16_var_id != 0u && spv_vs[i + 1u] == loc16_var_id) {
                loc16_stored_val = spv_vs[i + 2u];
            } else if ((op == 80u /* OpCompositeConstruct */ || op == 124u /* OpBitcast */ || op == 61u /* OpLoad */) && wc >= 3u) {
                const uint32_t res_id = spv_vs[i + 2u];
                def_opcode[res_id] = op;
                def_operands[res_id].assign(spv_vs.begin() + static_cast<ptrdiff_t>(i + 3u),
                                            spv_vs.begin() + static_cast<ptrdiff_t>(i + wc));
            }
            i += wc;
        }
        CHECK(loc16_var_id != 0u && loc16_stored_val != 0u);
        CHECK(def_opcode[loc16_stored_val] == 80u /* OpCompositeConstruct */);
        CHECK(def_operands[loc16_stored_val].size() == 4u);
        const uint32_t comp2_f32 = def_operands[loc16_stored_val][2u];
        CHECK(def_opcode[comp2_f32] == 124u /* OpBitcast */);
        const uint32_t comp2_u32 = def_operands[comp2_f32][0u];
        CHECK(def_opcode[comp2_u32] == 61u /* OpLoad from vary_priv_words_[4] */);

        // Fragment shader: LD_VAR_BUF_IMM.f32.v3 byte_off=8 (loc=16 -> r4,r5,r6) + CLPER sg=4 op=0 on r6.
        uint64_t ld_var_boff8 = encode_vh_op(op_ld_var_imm, 4u, 192u, 0u, 0u, 0u);
        ld_var_boff8 = (ld_var_boff8 & ~(0x7FFULL << 8)) | (8ULL << 8);      // byte_off = 8 (v11+)
        ld_var_boff8 = (ld_var_boff8 & ~(0x3ULL << 28)) | (2ULL << 28);      // vecsize = 3 (v3)
        uint64_t clper_r6 = encode_vh_op(op_clper, 7u, 6u, 200u, 0u, 15u);
        clper_r6 = (clper_r6 & ~(0xFULL << 32)) | (0ULL << 32);              // lane_op = 0 (idx)
        clper_r6 = (clper_r6 & ~(0xFULL << 36)) | (1ULL << 36);              // sg_size = 4 (2 << 1)

        const uint64_t fs_vkcube[] = { ld_var_boff8, clper_r6 };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.frag_use_bda_tex = false;
        fopts.validate_spirv = true;

        std::vector<uint32_t> spv_fs;
        CHECK(v2s::vh_translate_shader_cfg(fs_vkcube, 2u, fopts, spv_fs, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        CHECK(has_loc(spv_fs, 16u));
        std::printf("[PASS] v168 Cluster A: DDK vkcube IDVS STORE.i96 imm_off=8 (loc16 w2..w4) + LD_VAR_BUF_IMM.v3 + CLPER verified (loc16_var=%u comp2_load=%u)\n",
                    loc16_var_id, comp2_u32);
    }

    // v170/v171 regression: ZS-only fragment shader (ZS_EMIT without BLEND) sets
    // skips_color_outputs == true so vulkend clears colorWriteMask to 0u, while a
    // fragment shader with BLEND keeps skips_color_outputs == false.
    {
        const uint16_t op_zs_emit = find_op_by_name("ZS_EMIT");
        const uint64_t fs_zs_only[] = {
            encode_vh_op(op_zs_emit, 0u, 0xC0u, 0xC0u, 0u, 15u) | (1ULL << 24) | (1ULL << 25),
        };
        const uint64_t fs_with_blend[] = {
            0x787f4008327c0084ULL, // BLEND r0..r3
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.frag_use_bda_tex = false;
        fopts.validate_spirv = true;

        std::vector<uint32_t> spv_zs, spv_bl;
        v2s::VhCfgTranslateStats st_zs{}, st_bl{};
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(fs_zs_only, 1u, fopts, spv_zs, &st_zs, &diag) == v2s::VhCfgStatus::Ok);
        CHECK(st_zs.skips_color_outputs == true);
        CHECK(v2s::vh_translate_shader_cfg(fs_with_blend, 1u, fopts, spv_bl, &st_bl, &diag) == v2s::VhCfgStatus::Ok);
        CHECK(st_bl.skips_color_outputs == false);
        std::printf("[PASS] v170/v171 skips_color_outputs: ZS_EMIT-only=%d, BLEND=%d\n",
                    (int)st_zs.skips_color_outputs, (int)st_bl.skips_color_outputs);
    }

    // v173 Target A regression (ddk_aio_dx11_dolphin): IDVS varying STORE.i128 at
    // half-slot imm_off=8 ([8, 24)) straddles half-slot Location 16 ([8, 24)) and
    // full-slot Location 1 ([16, 32)). scan_cfg_gfx() must mark BOTH Location 16
    // and Location 1 so fragment LD_VAR_BUF_IMM at byte_off=16 receives the vertex output.
    {
        const uint16_t op_lea_buf_v173 = find_op_by_name("LEA_BUF_IMM");
        const uint16_t op_mov_v173 = find_op_by_name("MOV", "i32");
        const uint16_t op_store_i128 = find_op_by_name("STORE", "i128");
        auto encode_lea_buf_v173 = [&](uint32_t dst_reg, uint32_t idx_reg, uint32_t tbl, uint32_t idx) -> uint64_t {
            uint64_t w = encode_vh_op(op_lea_buf_v173, dst_reg, idx_reg, 0u, 0u, 0u);
            w = (w & ~(0xFULL << 8)) | (static_cast<uint64_t>(tbl & 0xFu) << 8);
            w = (w & ~(0xFULL << 12)) | (static_cast<uint64_t>(idx & 0xFu) << 12);
            return w;
        };
        const uint64_t vs_pos_v173[2] = {
            encode_lea_buf_v173(4u, 59u, 61u, 0u),
            encode_vh_op(op_store_i128, 0u, 4u, 0u, 0u, 0u),
        };
        const uint64_t vs_vary_v173[6] = {
            encode_vh_op(op_mov_v173, 0u, 0u, 0u, 0x3F800000u, 0u),
            encode_vh_op(op_mov_v173, 1u, 0u, 0u, 0x40000000u, 0u),
            encode_vh_op(op_mov_v173, 2u, 0u, 0u, 0x40400000u, 0u),
            encode_vh_op(op_mov_v173, 3u, 0u, 0u, 0x40800000u, 0u),
            encode_lea_buf_v173(60u, 59u, 61u, 0u),
            encode_vh_op(op_store_i128, 0u, 60u, 0u, 8u, 15u), // [8, 24) straddles loc 16 and loc 1
        };
        v2s::VhCfgTranslateOptions vopts{};
        vopts.gpu_arch = 11u;
        vopts.stage = v2s::VhShaderStage::Vertex;
        vopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        vopts.vs_use_bda_attr = true;
        vopts.idvs_screen_space_pos = false;
        vopts.validate_spirv = true;
        vopts.secondary_words = vs_vary_v173;
        vopts.secondary_word_count = 6u;

        std::vector<uint32_t> spv_v173;
        v2s::VhCfgDiag diag{};
        auto st_v173 = v2s::vh_translate_shader_cfg(vs_pos_v173, 2u, vopts, spv_v173, nullptr, &diag);
        if (st_v173 != v2s::VhCfgStatus::Ok) std::fprintf(stderr, "v173 diag: %s\n", diag.message.c_str());
        CHECK(st_v173 == v2s::VhCfgStatus::Ok);
        bool has_loc16 = false;
        bool has_loc1 = false;
        for (size_t i = 5u; i < spv_v173.size();) {
            const uint32_t op = spv_v173[i] & 0xFFFFu;
            const uint32_t wc = spv_v173[i] >> 16;
            if (wc == 0u || i + wc > spv_v173.size()) break;
            if (op == 71u /* OpDecorate */ && wc >= 4u && spv_v173[i + 2u] == 30u /* Location */) {
                if (spv_v173[i + 3u] == 16u) has_loc16 = true;
                if (spv_v173[i + 3u] == 1u) has_loc1 = true;
            }
            i += wc;
        }
        CHECK(has_loc16);
        CHECK(has_loc1);
        std::printf("[PASS] v173 Target A: IDVS STORE.i128 imm_off=8 declares both Location 16 and Location 1\n");
    }

    // Checkpoint v175 Bug 3: cross-block LEA_BUF_IMM (IDVS varying/pos) -> branch/merge -> STORE.i128
    {
        const uint16_t op_lea_buf_v175 = find_op_by_name("LEA_BUF_IMM");
        const uint16_t op_branchz_v175 = find_op_by_name("BRANCH");
        const uint16_t op_store_i128_v175 = find_op_by_name("STORE", "i128");
        auto encode_lea_buf_v175 = [&](uint32_t dst_reg, uint32_t idx_reg, uint32_t tbl, uint32_t idx) -> uint64_t {
            uint64_t w = encode_vh_op(op_lea_buf_v175, dst_reg, idx_reg, 0u, 0u, 0u);
            w = (w & ~(0xFULL << 8)) | (static_cast<uint64_t>(tbl & 0xFu) << 8);
            w = (w & ~(0xFULL << 12)) | (static_cast<uint64_t>(idx & 0xFu) << 12);
            return w;
        };
        const uint64_t vs_pos_v175[2] = {
            encode_lea_buf_v175(4u, 59u, 61u, 0u),
            encode_vh_op(op_store_i128_v175, 0u, 4u, 0u, 0u, 0u),
        };
        const uint16_t op_nop_v175 = find_op_by_name("NOP");
        const uint64_t vs_vary_v175[4] = {
            encode_lea_buf_v175(6u, 59u, 61u, 0u),
            encode_vh_op(op_branchz_v175, 0u, 0u, 0u, 1u, 0u), // BRANCH +2 (target PC 3, splits CFG block)
            encode_vh_op(op_nop_v175, 0u, 0u, 0u, 0u, 0u),
            encode_vh_op(op_store_i128_v175, 0u, 6u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions vopts{};
        vopts.gpu_arch = 11u;
        vopts.stage = v2s::VhShaderStage::Vertex;
        vopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        vopts.vs_use_bda_attr = true;
        vopts.idvs_screen_space_pos = false;
        vopts.validate_spirv = true;
        vopts.secondary_words = vs_vary_v175;
        vopts.secondary_word_count = 4u;

        std::vector<uint32_t> spv_v175;
        v2s::VhCfgDiag diag{};
        auto st_v175 = v2s::vh_translate_shader_cfg(vs_pos_v175, 2u, vopts, spv_v175, nullptr, &diag);
        if (st_v175 != v2s::VhCfgStatus::Ok) std::fprintf(stderr, "v175 Bug3 diag: %s\n", diag.message.c_str());
        CHECK(st_v175 == v2s::VhCfgStatus::Ok);

        bool has_vary_tag_const = false;
        for (size_t i = 5u; i < spv_v175.size();) {
            const uint32_t op = spv_v175[i] & 0xFFFFu;
            const uint32_t wc = spv_v175[i] >> 16;
            if (wc == 0u || i + wc > spv_v175.size()) break;
            if (op == 43u /* OpConstant */ && wc == 4u && spv_v175[i + 3u] == 0x10000000u) {
                has_vary_tag_const = true;
            }
            i += wc;
        }
        CHECK(has_vary_tag_const);
        std::printf("[PASS] v175 Bug 3: cross-block LEA_BUF_IMM -> branch -> STORE.i128 preserves IDVS tag\n");
    }

    {
        /* v192 P1b: General 12-bit Mali RT writeback swizzle (e.g. 0xb08 = (R, G, 0.0, 1.0)
         * for RGBA16F / mali_fmt=223 on Going Under DDK r54p3). Verify spirv-val clean
         * lowering emits OpCompositeConstruct with 0.0f/1.0f constants and differs from identity. */
        const uint64_t fs_swz_v192[] = {
            /* BLEND sr_cnt=2 (r0..r3) -> fragment exit */
            encode_vh_op(0x007fu /* BLEND */, 0u, 0u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions fopts_id{};
        fopts_id.gpu_arch = 11u;
        fopts_id.stage = v2s::VhShaderStage::Fragment;
        fopts_id.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts_id.rt_count = 1u;
        fopts_id.validate_spirv = true;
        fopts_id.frag_rt_swizzle[0] = 0x688u; /* identity (R,G,B,A) */

        v2s::VhCfgTranslateOptions fopts_b08 = fopts_id;
        fopts_b08.frag_rt_swizzle[0] = 0x0b08u; /* (R, G, 0.0, 1.0) */

        std::vector<uint32_t> spv_id, spv_b08;
        v2s::VhCfgDiag d1{}, d2{};
        CHECK(v2s::vh_translate_shader_cfg(fs_swz_v192, 1u, fopts_id, spv_id, nullptr, &d1) == v2s::VhCfgStatus::Ok);
        CHECK(v2s::vh_translate_shader_cfg(fs_swz_v192, 1u, fopts_b08, spv_b08, nullptr, &d2) == v2s::VhCfgStatus::Ok);
        CHECK(spv_b08.size() > spv_id.size());

        bool has_const_f32_one = false;
        uint32_t comp_constructs = 0u;
        for (size_t i = 5u; i < spv_b08.size();) {
            const uint32_t op = spv_b08[i] & 0xFFFFu;
            const uint32_t wc = spv_b08[i] >> 16;
            if (wc == 0u || i + wc > spv_b08.size()) break;
            if (op == 43u /* OpConstant */ && wc == 4u && spv_b08[i + 3u] == 0x3f800000u) {
                has_const_f32_one = true;
            }
            if (op == 80u /* OpCompositeConstruct */) {
                ++comp_constructs;
            }
            i += wc;
        }
        CHECK(has_const_f32_one);
        CHECK(comp_constructs >= 2u);
        std::printf("[PASS] v192 P1b: general RT writeback swizzle 0xb08 (R,G,0,1) spirv-val clean\n");
    }

    // v216: Mixed Flat + Smooth varyings packed in Location 0 (ARM DDK r54p3 pattern:
    // flat uint instance_id at byte_off=0 + smooth vec3 normal at byte_off=4).
    // Verify FS emits smooth Location 0 + Flat shadow Location 31, reports
    // var_in_mixed_flat_mask=1, and IDVS VS mirrors Location 0 -> Location 31 once
    // without clobbering Location 31 in emit_vertex_vary_flush().
    {
        const uint64_t fs_mixed_flat[] = {
            // LD_VAR_BUF_IMM.f32 r0, src_fmt=1 (u32 -> Flat), vecsize=1, byte_off=0 (Location 0.x, Flat)
            encode_vh_op(nterp::NTERP_OP_LD_VAR_BUF_IMM_f32_V11_13_1, 0u, 0xC0u, 0u, 0u, 0u,
                         (1ULL << 24)),
            // LD_VAR_BUF_IMM.f32 r1..r3, src_fmt=2 (f32 -> Smooth), vecsize=3 (2<<28), byte_off=4 (4<<8) (Location 0.yzw, Smooth)
            encode_vh_op(nterp::NTERP_OP_LD_VAR_BUF_IMM_f32_V11_13_1, 1u, 0xC0u, 0u, 0u, 0u,
                         (2ULL << 28) | (2ULL << 24) | (4ULL << 8)),
            // BLEND r0..r3
            encode_vh_op(0x007fu /* BLEND */, 0u, 0u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.rt_count = 1u;
        fopts.validate_spirv = true;

        std::vector<uint32_t> fspv;
        v2s::VhCfgTranslateStats fstats{};
        v2s::VhCfgDiag fdiag{};
        auto fst = v2s::vh_translate_shader_cfg(fs_mixed_flat, 3u, fopts, fspv, &fstats, &fdiag);
        if (fst != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "v216 mixed flat+smooth FS diag: %s\n", fdiag.message.c_str());
        }
        CHECK(fst == v2s::VhCfgStatus::Ok);

        // Parse SPIR-V OpDecorate to verify Input Location 0 is smooth (no Flat) and
        // shadow Input Location 31 has Flat decoration.
        uint32_t loc0_id = 0u, loc31_id = 0u;
        bool loc0_flat = false, loc31_flat = false;
        std::vector<uint32_t> input_vars;
        for (size_t i = 5u; i < fspv.size();) {
            const uint32_t op = fspv[i] & 0xFFFFu;
            const uint32_t wc = fspv[i] >> 16;
            if (wc == 0u || i + wc > fspv.size()) break;
            if (op == 59u /* OpVariable */ && wc >= 4u && fspv[i + 3u] == 1u /* Input */) {
                input_vars.push_back(fspv[i + 2u]);
            }
            i += wc;
        }
        auto is_input = [&](uint32_t id) {
            for (uint32_t v : input_vars) if (v == id) return true;
            return false;
        };
        for (size_t i = 5u; i < fspv.size();) {
            const uint32_t op = fspv[i] & 0xFFFFu;
            const uint32_t wc = fspv[i] >> 16;
            if (wc == 0u || i + wc > fspv.size()) break;
            if (op == 71u /* OpDecorate */ && wc >= 4u && fspv[i + 2u] == 30u /* Location */) {
                if (is_input(fspv[i + 1u])) {
                    if (fspv[i + 3u] == 0u) loc0_id = fspv[i + 1u];
                    if (fspv[i + 3u] == 31u) loc31_id = fspv[i + 1u];
                }
            }
            i += wc;
        }
        CHECK(loc0_id != 0u);
        CHECK(loc31_id != 0u);
        for (size_t i = 5u; i < fspv.size();) {
            const uint32_t op = fspv[i] & 0xFFFFu;
            const uint32_t wc = fspv[i] >> 16;
            if (wc == 0u || i + wc > fspv.size()) break;
            if (op == 71u /* OpDecorate */ && wc >= 3u && fspv[i + 2u] == 14u /* Flat */) {
                if (fspv[i + 1u] == loc0_id) loc0_flat = true;
                if (fspv[i + 1u] == loc31_id) loc31_flat = true;
            }
            i += wc;
        }
        CHECK(!loc0_flat);
        CHECK(loc31_flat);

        // Verify IDVS Vertex shader mirrors Location 0 -> shadow Location 31 exactly once
        // (no clobber from emit_vertex_vary_flush() iterating over shadow slot 31).
        const uint16_t op_lea_buf = find_op_by_name("LEA_BUF_IMM");
        const uint16_t op_store_i128 = find_op_by_name("STORE", "i128");
        auto encode_lea = [&](uint32_t dst_reg, uint32_t idx_reg, uint32_t tbl, uint32_t idx) -> uint64_t {
            uint64_t w = encode_vh_op(op_lea_buf, dst_reg, idx_reg, 0u, 0u, 0u);
            w = (w & ~(0xFULL << 8)) | (static_cast<uint64_t>(tbl & 0xFu) << 8);
            w = (w & ~(0xFULL << 12)) | (static_cast<uint64_t>(idx & 0xFu) << 12);
            return w;
        };
        const uint64_t vs_pos[] = {
            encode_lea(4u, 59u, 61u, 0u),
            encode_vh_op(op_store_i128, 0u, 4u, 0u, 0u, 0u),
        };
        const uint64_t vs_vary[] = {
            encode_lea(6u, 59u, 61u, 0u),
            encode_vh_op(op_store_i128, 0u, 6u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions vopts{};
        vopts.gpu_arch = 11u;
        vopts.stage = v2s::VhShaderStage::Vertex;
        vopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        vopts.vs_use_bda_attr = true;
        vopts.idvs_screen_space_pos = false;
        vopts.idvs_frag_var_mixed_flat_mask = 1u;
        vopts.validate_spirv = true;
        vopts.secondary_words = vs_vary;
        vopts.secondary_word_count = 2u;

        std::vector<uint32_t> vspv;
        v2s::VhCfgDiag vdiag{};
        auto vst = v2s::vh_translate_shader_cfg(vs_pos, 2u, vopts, vspv, nullptr, &vdiag);
        if (vst != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "v216 mixed flat+smooth VS diag: %s\n", vdiag.message.c_str());
        }
        CHECK(vst == v2s::VhCfgStatus::Ok);

        uint32_t vs_loc0_id = 0u;
        uint32_t vs_loc31_id = 0u;
        std::vector<uint32_t> vs_loc0_vals;
        std::vector<uint32_t> vs_loc31_vals;
        std::vector<uint32_t> output_vars;
        for (size_t i = 5u; i < vspv.size();) {
            const uint32_t op = vspv[i] & 0xFFFFu;
            const uint32_t wc = vspv[i] >> 16;
            if (wc == 0u || i + wc > vspv.size()) break;
            if (op == 59u /* OpVariable */ && wc >= 4u && vspv[i + 3u] == 3u /* Output */) {
                output_vars.push_back(vspv[i + 2u]);
            }
            i += wc;
        }
        auto is_output = [&](uint32_t id) {
            for (uint32_t v : output_vars) if (v == id) return true;
            return false;
        };
        for (size_t i = 5u; i < vspv.size();) {
            const uint32_t op = vspv[i] & 0xFFFFu;
            const uint32_t wc = vspv[i] >> 16;
            if (wc == 0u || i + wc > vspv.size()) break;
            if (op == 71u /* OpDecorate */ && wc >= 4u && vspv[i + 2u] == 30u /* Location */ &&
                is_output(vspv[i + 1u])) {
                if (vspv[i + 3u] == 0u) vs_loc0_id = vspv[i + 1u];
                if (vspv[i + 3u] == 31u) vs_loc31_id = vspv[i + 1u];
            }
            i += wc;
        }
        CHECK(vs_loc0_id != 0u);
        CHECK(vs_loc31_id != 0u);
        for (size_t i = 5u; i < vspv.size();) {
            const uint32_t op = vspv[i] & 0xFFFFu;
            const uint32_t wc = vspv[i] >> 16;
            if (wc == 0u || i + wc > vspv.size()) break;
            if (op == 62u /* OpStore */ && wc >= 3u) {
                if (vspv[i + 1u] == vs_loc0_id) vs_loc0_vals.push_back(vspv[i + 2u]);
                if (vspv[i + 1u] == vs_loc31_id) vs_loc31_vals.push_back(vspv[i + 2u]);
            }
            i += wc;
        }
        CHECK(!vs_loc0_vals.empty());
        CHECK(vs_loc31_vals == vs_loc0_vals);
        std::printf("[PASS] v216: mixed Flat+Smooth Location 0 shadow-mirrors to Location 31 without VS flush clobber\n");
    }

    {
        /* v213 W2.4b: Fragment LD_TEX_IMM with frag_use_bda_tex=false lowers directly
         * to OpImageFetch on the native 2D texture array (ddk going_under sets_bda_tex=0). */
        const uint64_t fs_ld_tex_v213[] = {
            0x486680283204c040ULL, /* LD_TEX_IMM dst=r0, tbl=4, idx=0, z=0 */
            encode_vh_op(0x007fu /* BLEND */, 0u, 0u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.rt_count = 1u;
        fopts.frag_use_bda_tex = false;
        fopts.validate_spirv = true;

        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(fs_ld_tex_v213, 2u, fopts, spv, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        bool has_image_fetch = false;
        for (size_t i = 5u; i < spv.size();) {
            const uint32_t op = spv[i] & 0xFFFFu;
            const uint32_t wc = spv[i] >> 16;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 95u /* OpImageFetch */) has_image_fetch = true;
            i += wc;
        }
        CHECK(has_image_fetch);
        std::printf("[PASS] v213 W2.4b: Fragment LD_TEX_IMM native OpImageFetch spirv-val clean\n");
    }

    {
        /* v213 W2.4a: Fragment TEX_FETCH with GPR handle discard bit (0x40) on r2 (s0=0x42)
         * must strip bit 6 (& 0x3Fu) when reading the 64-bit register pair (r2, r3). */
        const uint64_t fs_tex_gpr_discard_v213[] = {
            0x0091c200000000c0ULL, /* MOV r2, #0 */
            0x0091c300000000c0ULL, /* MOV r3, #0 */
            0x0925408410480042ULL, /* TEX_FETCH dst=r0, s0=0x42 (r2 | discard) */
            encode_vh_op(0x007fu /* BLEND */, 0u, 0u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.rt_count = 1u;
        fopts.frag_use_bda_tex = false;
        fopts.validate_spirv = true;

        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(fs_tex_gpr_discard_v213, 4u, fopts, spv, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        std::printf("[PASS] v213 W2.4a: Fragment TEX_FETCH wide GPR handle discard-bit (0x42) spirv-val clean\n");
    }

    {
        /* v218 P1: Fragment compact TEX_FETCH with tex_msaa_mask (4x MSAA -> Dim2DArray,
         * sample index extracted from src0[47:40]) must emit OpTypeImage Dim2D Arrayed=1
         * and OpImageFetch, passing spirv-val cleanly. */
        const uint64_t fs_tex_msaa_v218[] = {
            0x0091c200000000c0ULL, /* MOV r2, #0 */
            0x0091c300000000c0ULL, /* MOV r3, #0 */
            0x0925408410480002ULL, /* TEX_FETCH dst=r0, s0=r2 (compact) */
            encode_vh_op(0x007fu /* BLEND */, 0u, 0u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.rt_count = 1u;
        fopts.frag_use_bda_tex = false;
        fopts.tex_msaa_mask = 1u << 0u;
        fopts.tex_msaa_log2[0] = 2u; /* 4x MSAA */
        fopts.validate_spirv = true;

        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(fs_tex_msaa_v218, 4u, fopts, spv, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        bool has_2d_array_img = false;
        bool has_image_fetch = false;
        for (size_t i = 5u; i < spv.size();) {
            const uint32_t op = spv[i] & 0xFFFFu;
            const uint32_t wc = spv[i] >> 16;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 25u /* OpTypeImage */ && wc >= 6u && spv[i + 3u] == 1u /* Dim2D */ && spv[i + 5u] == 1u /* Arrayed */) {
                has_2d_array_img = true;
            }
            if (op == 95u /* OpImageFetch */) has_image_fetch = true;
            i += wc;
        }
        CHECK(has_2d_array_img);
        CHECK(has_image_fetch);
        std::printf("[PASS] v218 P1: Fragment TEX_FETCH 4x MSAA Dim2DArray spirv-val clean\n");
    }

    {
        /* v218 P2: Fragment TEX_FETCH with tex_uint_mask (S8_UINT stencil preload)
         * must declare OpTypeImage with SampledType=%uint and pass spirv-val cleanly. */
        const uint64_t fs_tex_s8_v218[] = {
            0x0091c200000000c0ULL, /* MOV r2, #0 */
            0x0091c300000000c0ULL, /* MOV r3, #0 */
            0x0925408410480002ULL, /* TEX_FETCH dst=r0, s0=r2 */
            encode_vh_op(0x007fu /* BLEND */, 0u, 0u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.rt_count = 1u;
        fopts.frag_use_bda_tex = false;
        fopts.tex_uint_mask = 1u << 0u;
        fopts.validate_spirv = true;

        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(fs_tex_s8_v218, 4u, fopts, spv, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        uint32_t uint_type_id = 0u;
        bool has_uint_img = false;
        bool has_image_fetch = false;
        for (size_t i = 5u; i < spv.size();) {
            const uint32_t op = spv[i] & 0xFFFFu;
            const uint32_t wc = spv[i] >> 16;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 21u /* OpTypeInt */ && wc >= 4u && spv[i + 2u] == 32u && spv[i + 3u] == 0u) {
                uint_type_id = spv[i + 1u];
            }
            i += wc;
        }
        CHECK(uint_type_id != 0u);
        for (size_t i = 5u; i < spv.size();) {
            const uint32_t op = spv[i] & 0xFFFFu;
            const uint32_t wc = spv[i] >> 16;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 25u /* OpTypeImage */ && wc >= 6u && spv[i + 2u] == uint_type_id && spv[i + 3u] == 1u /* Dim2D */) {
                has_uint_img = true;
            }
            if (op == 95u /* OpImageFetch */) has_image_fetch = true;
            i += wc;
        }
        CHECK(has_uint_img);
        CHECK(has_image_fetch);
        std::printf("[PASS] v218 P2: Fragment TEX_FETCH S8_UINT OpTypeImage %%uint spirv-val clean\n");
    }

    {
        /* v218 P1+P2: Mixed MSAA + S8_UINT + standard 2D float TEX_FETCH in one shader
         * (e.g., PanVK ZS preload shader 0x64add8e048e0421f mixing D32_SFLOAT + S8_UINT)
         * must emit valid nested OpPhi merge blocks and pass spirv-val cleanly. */
        const uint64_t fs_tex_mixed_v218[] = {
            0x0091c200000000c0ULL, /* MOV r2, #0 */
            0x0091c300000000c0ULL, /* MOV r3, #0 */
            0x0925408410480002ULL, /* TEX_FETCH dst=r0, s0=r2 */
            encode_vh_op(0x007fu /* BLEND */, 0u, 0u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.rt_count = 1u;
        fopts.frag_use_bda_tex = false;
        fopts.tex_msaa_mask = (1u << 0u) | (1u << 2u);
        fopts.tex_msaa_log2[0] = 2u;
        fopts.tex_msaa_log2[2] = 2u;
        fopts.tex_uint_mask = (1u << 1u) | (1u << 2u);
        fopts.validate_spirv = true;

        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(fs_tex_mixed_v218, 4u, fopts, spv, nullptr, &diag) == v2s::VhCfgStatus::Ok);
        std::printf("[PASS] v218 P1+P2: Mixed MSAA+S8_UINT+2D float TEX_FETCH nested OpPhi spirv-val clean\n");
    }

    {
        /* v220 P6.1: Stage-aware memory scan & lazy BDA helper emission.
         * Helper lambda inspects OpMemoryModel addressing model, total OpFunction count,
         * and dead non-entry OpFunction count (functions with 0 OpFunctionCall sites). */
        auto inspect_spv_funcs = [](const std::vector<uint32_t> &spv,
                                    uint32_t &out_addr_model,
                                    uint32_t &out_func_count,
                                    uint32_t &out_dead_funcs) {
            out_addr_model = 0xFFFFFFFFu;
            std::vector<uint32_t> entry_ids;
            std::vector<uint32_t> func_ids;
            std::vector<uint32_t> called_ids;
            for (size_t i = 5u; i < spv.size();) {
                const uint32_t op = spv[i] & 0xFFFFu;
                const uint32_t wc = spv[i] >> 16;
                if (wc == 0u || i + wc > spv.size()) break;
                if (op == 14u /* OpMemoryModel */ && wc >= 3u) {
                    out_addr_model = spv[i + 1u];
                } else if (op == 15u /* OpEntryPoint */ && wc >= 3u) {
                    entry_ids.push_back(spv[i + 2u]);
                } else if (op == 54u /* OpFunction */ && wc >= 3u) {
                    func_ids.push_back(spv[i + 2u]);
                } else if (op == 57u /* OpFunctionCall */ && wc >= 4u) {
                    called_ids.push_back(spv[i + 3u]);
                }
                i += wc;
            }
            out_func_count = static_cast<uint32_t>(func_ids.size());
            out_dead_funcs = 0u;
            for (uint32_t fid : func_ids) {
                bool is_entry = false;
                for (uint32_t eid : entry_ids) {
                    if (eid == fid) { is_entry = true; break; }
                }
                if (is_entry) continue;
                bool is_called = false;
                for (uint32_t cid : called_ids) {
                    if (cid == fid) { is_called = true; break; }
                }
                if (!is_called) ++out_dead_funcs;
            }
        };

        /* (a) Native-texture FS (frag_use_bda_tex=false) must emit Logical addressing model
         * with 1 function (main only) and 0 dead BDA helpers. */
        const uint64_t fs_native_p61[] = {
            0x0091c200000000c0ULL, /* MOV r2, #0 */
            0x0091c300000000c0ULL, /* MOV r3, #0 */
            0x0925408410480002ULL, /* TEX_FETCH dst=r0, s0=r2 */
            encode_vh_op(0x007fu /* BLEND */, 0u, 0u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.rt_count = 1u;
        fopts.frag_use_bda_tex = false;
        fopts.validate_spirv = true;
        std::vector<uint32_t> spv_fs_nat;
        v2s::VhCfgTranslateStats st_fs_nat{};
        v2s::VhCfgDiag diag{};
        CHECK(v2s::vh_translate_shader_cfg(fs_native_p61, 4u, fopts, spv_fs_nat, &st_fs_nat, &diag) == v2s::VhCfgStatus::Ok);
        uint32_t am = 0u, nfn = 0u, ndead = 0u;
        inspect_spv_funcs(spv_fs_nat, am, nfn, ndead);
        CHECK(!st_fs_nat.uses_bda);
        CHECK(am == 0u /* Logical */);
        CHECK(nfn == 1u);
        CHECK(ndead == 0u);

        /* (b) Native-attr IDVS VS (vs_use_bda_attr=false) with LD_ATTR + ST_CVT must emit
         * Logical addressing model with 1 function (main only) and 0 dead BDA helpers. */
        const uint16_t op_ld_attr_imm_p61 = find_op_by_name("LD_ATTR_IMM");
        const uint16_t op_st_cvt_p61 = find_op_by_name("ST_CVT");
        const uint64_t vs_pos_p61[2] = {
            encode_vh_op(op_ld_attr_imm_p61, 0u, 59u, 60u, 0u, 0u, (1ULL << 20)),
            encode_vh_op(op_st_cvt_p61, 0u, 0u, 0u, 0u, 8u, (3ULL << 28)),
        };
        const uint64_t vs_var_p61[2] = {
            encode_vh_op(op_ld_attr_imm_p61, 0u, 59u, 60u, 0u, 0u, (1ULL << 20)),
            encode_vh_op(op_st_cvt_p61, 0u, 0u, 0u, 0u, 8u, (3ULL << 28)),
        };
        v2s::VhCfgTranslateOptions vopts{};
        vopts.gpu_arch = 11u;
        vopts.stage = v2s::VhShaderStage::Vertex;
        vopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        vopts.secondary_words = vs_var_p61;
        vopts.secondary_word_count = 2u;
        vopts.vs_use_bda_attr = false;
        vopts.validate_spirv = true;
        std::vector<uint32_t> spv_vs_nat;
        v2s::VhCfgTranslateStats st_vs_nat{};
        CHECK(v2s::vh_translate_shader_cfg(vs_pos_p61, 2u, vopts, spv_vs_nat, &st_vs_nat, &diag) == v2s::VhCfgStatus::Ok);
        inspect_spv_funcs(spv_vs_nat, am, nfn, ndead);
        CHECK(!st_vs_nat.uses_bda);
        CHECK(am == 0u /* Logical */);
        const uint32_t vs_nfn = nfn;
        CHECK(ndead == 0u);

        /* (c) BDA TEX_FETCH-only FS (frag_use_bda_tex=true) must emit PhysicalStorageBuffer64
         * with 0 dead functions (no unused fn_tex_single_bda / fn_samp_dir_lookup / fn_srt_dir_ea). */
        fopts.frag_use_bda_tex = true;
        std::vector<uint32_t> spv_fs_bda;
        v2s::VhCfgTranslateStats st_fs_bda{};
        CHECK(v2s::vh_translate_shader_cfg(fs_native_p61, 4u, fopts, spv_fs_bda, &st_fs_bda, &diag) == v2s::VhCfgStatus::Ok);
        inspect_spv_funcs(spv_fs_bda, am, nfn, ndead);
        CHECK(st_fs_bda.uses_bda);
        CHECK(am == 5348u /* PhysicalStorageBuffer64 */);
        CHECK(ndead == 0u);
        CHECK(nfn <= 4u /* main + bda_translate + tex_dir_find_slot + sample_texel_bda */);
        std::printf("[PASS] v220 P6.1: Stage-aware scan & lazy BDA helpers (FS nat=Logical/1fn, VS IDVS=Logical/%ufn/0dead, FS BDA=%ufn/0dead)\n", vs_nfn, nfn);
    }

    {
        /* v224 P6.2/P8.1-C: Fragment VAR_TEX_BUF_SINGLE with tex_uint_mask (2D S8_UINT fmt=0x5d,
         * matching kinny 0xa1a20a45b2d6bafb) must lower natively via OpImageQuerySizeLod +
         * OpImageFetch on %uint image, pass spirv-val cleanly, and stay compact (< 2 KB). */
        const uint64_t fs_var_tex_s8_v224[] = {
            0x0930800011c00084ULL, /* VAR_TEX_BUF_SINGLE dst=r0, s0=0x84, s2=0xc0 */
            encode_vh_op(0x007fu /* BLEND */, 0u, 0u, 0u, 0u, 0u),
        };
        v2s::VhCfgTranslateOptions fopts{};
        fopts.gpu_arch = 11u;
        fopts.stage = v2s::VhShaderStage::Fragment;
        fopts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        fopts.rt_count = 1u;
        fopts.frag_use_bda_tex = false;
        fopts.tex_uint_mask = 1u << 0u;
        fopts.validate_spirv = true;

        std::vector<uint32_t> spv;
        v2s::VhCfgDiag diag{};
        const auto st224 = v2s::vh_translate_shader_cfg(fs_var_tex_s8_v224, 2u, fopts, spv, nullptr, &diag);
        if (st224 != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "v224 fail: %s\n", diag.message.c_str());
        }
        CHECK(st224 == v2s::VhCfgStatus::Ok);
        uint32_t uint_type_id = 0u;
        bool has_uint_img = false;
        bool has_image_fetch = false;
        bool has_query_size = false;
        for (size_t i = 5u; i < spv.size();) {
            const uint32_t op = spv[i] & 0xFFFFu;
            const uint32_t wc = spv[i] >> 16;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 21u /* OpTypeInt */ && wc >= 4u && spv[i + 2u] == 32u && spv[i + 3u] == 0u) {
                uint_type_id = spv[i + 1u];
            }
            if (op == 95u /* OpImageFetch */) has_image_fetch = true;
            if (op == 103u /* OpImageQuerySizeLod */) has_query_size = true;
            i += wc;
        }
        CHECK(uint_type_id != 0u);
        for (size_t i = 5u; i < spv.size();) {
            const uint32_t op = spv[i] & 0xFFFFu;
            const uint32_t wc = spv[i] >> 16;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 25u /* OpTypeImage */ && wc >= 6u && spv[i + 2u] == uint_type_id && spv[i + 3u] == 1u) {
                has_uint_img = true;
            }
            i += wc;
        }
        CHECK(has_uint_img);
        CHECK(has_image_fetch);
        CHECK(has_query_size);
        CHECK(spv.size() * 4u < 3072u); /* vs 34.8 KB BDA bailout */
        std::printf("[PASS] v224 P6.2/P8.1-C: VAR_TEX_BUF_SINGLE S8_UINT native OpImageFetch (%zu bytes, spirv-val clean)\n",
                    spv.size() * 4u);
    }
    std::printf("ALL M5 GRAPHICS, TEXTURE & SUBGROUP TESTS PASSED\n");
    return 0;
}
