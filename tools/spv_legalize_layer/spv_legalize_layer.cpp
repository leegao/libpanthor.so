/* SPDX-License-Identifier: MIT */
/*
 * Opt-in Vulkan explicit layer (VK_LAYER_PANTHOR_spv_legalize) that legalizes
 * SPIR-V modules on vkCreateShaderModule and cross-stage VS->FS interfaces on
 * vkCreateGraphicsPipelines:
 *   1. Promotes invalid OpConstantComposite referencing specialization constants
 *      to OpSpecConstantComposite (DXVK bug rejected by strict drivers).
 *   2. Strips unsupported SPV_EXT_shader_stencil_export (StencilExportEXT) and
 *      SPV_EXT_shader_viewport_index_layer (ShaderViewportIndexLayerEXT) when
 *      the VkDevice was created without those extensions/features (e.g. RADV
 *      GFXReconstruct captures replayed on Arm Mali DDK r54p3).
 *   3. Widens narrower VS Output Locations to match wider FS Input Locations
 *      (e.g. VS float -> FS vec2 at the same Location, rejected by Arm Mali
 *      DDK r54p3 with VK_ERROR_INITIALIZATION_FAILED).
 *
 * Intentionally decoupled from panthor_ko, mali_kbase_ko, src/vulkend, and
 * src/nterp: works transparently in front of Arm DDK r54p3, PanVK, or Lavapipe.
 */

#include "spv_legalize_pass.h"

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <dlfcn.h>
#include <link.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#define SPV_LEGALIZE_EXPORT __attribute__((visibility("default")))

namespace {

constexpr const char *kLayerName = "VK_LAYER_PANTHOR_spv_legalize";

using SpirvBuffer = std::shared_ptr<const std::vector<uint32_t>>;

struct InstanceState {
    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
};

using MaliAotEntryFn = void (*)(void *);
using MaliInvokeGuestFn = uint64_t (*)(MaliAotEntryFn fn,
                                       uint64_t a0, uint64_t a1, uint64_t a2,
                                       uint64_t a3, uint64_t a4,
                                       uint64_t a5, uint64_t a6, uint64_t a7);

struct AotFpBridge {
    MaliInvokeGuestFn invoke_guest_fn = nullptr;
    MaliAotEntryFn aot_cmd_set_depth_bias = nullptr;
    MaliAotEntryFn aot_cmd_set_depth_bounds = nullptr;
    MaliAotEntryFn aot_cmd_set_line_width = nullptr;
};

struct DeviceState {
    PFN_vkGetDeviceProcAddr next_gdpa = nullptr;
    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkCreateShaderModule create_shader_module = nullptr;
    PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
    PFN_vkCreateGraphicsPipelines create_graphics_pipelines = nullptr;
    PFN_vkCmdSetDepthBias cmd_set_depth_bias = nullptr;
    PFN_vkCmdSetDepthBounds cmd_set_depth_bounds = nullptr;
    PFN_vkCmdSetLineWidth cmd_set_line_width = nullptr;
    AotFpBridge aot_fp{};
    spv_legalize::LegalizeOptions legalize_opts{};
    std::unordered_map<uint64_t, SpirvBuffer> module_spv;
};

/*
 * Workaround for prebuilt AOT ARM64->x86_64 Mali DDK ICD trampolines whose
 * aapcs64TrampolineEntry<N> -> invokeAapcs64Raw12 zeroes AOTCPUState and only
 * forwards integer x0..x7, dropping SysV x86_64 xmm0..xmm2 float parameters
 * (so vkCmdSetDepthBias / vkCmdSetDepthBounds / vkCmdSetLineWidth receive 0.0f).
 *
 * We invoke the ICD's own exported mali_vulkan_icd_invoke_guest_fn with this
 * tiny thunk: x0 carries VkCommandBuffer, x1..x3 carry up to 3 IEEE-754 float
 * bit patterns, and x4 carries the aot_vkCmdSet* entry point. The thunk writes
 * the floats into AAPCS64 v0.s0..v2.s0 (AOTCPUState offsets 0x110, 0x120, 0x130)
 * and tail-calls the AOT guest entry point.
 */
constexpr size_t kAotCpuStateX1Off = 0x08u;
constexpr size_t kAotCpuStateX2Off = 0x10u;
constexpr size_t kAotCpuStateX3Off = 0x18u;
constexpr size_t kAotCpuStateX4Off = 0x20u;
constexpr size_t kAotCpuStateV0Off = 0x110u;
constexpr size_t kAotCpuStateV1Off = 0x120u;
constexpr size_t kAotCpuStateV2Off = 0x130u;

void aot_fp_thunk(void *cpu_state) {
    auto *b = static_cast<uint8_t *>(cpu_state);
    uint64_t f0 = 0, f1 = 0, f2 = 0, target = 0;
    std::memcpy(&f0, b + kAotCpuStateX1Off, sizeof(f0));
    std::memcpy(&f1, b + kAotCpuStateX2Off, sizeof(f1));
    std::memcpy(&f2, b + kAotCpuStateX3Off, sizeof(f2));
    std::memcpy(&target, b + kAotCpuStateX4Off, sizeof(target));
    const uint64_t zero = 0;
    std::memcpy(b + kAotCpuStateX1Off, &zero, sizeof(zero));
    std::memcpy(b + kAotCpuStateX2Off, &zero, sizeof(zero));
    std::memcpy(b + kAotCpuStateX3Off, &zero, sizeof(zero));
    std::memcpy(b + kAotCpuStateX4Off, &zero, sizeof(zero));
    const uint32_t u0 = static_cast<uint32_t>(f0);
    const uint32_t u1 = static_cast<uint32_t>(f1);
    const uint32_t u2 = static_cast<uint32_t>(f2);
    std::memcpy(b + kAotCpuStateV0Off, &u0, sizeof(u0));
    std::memcpy(b + kAotCpuStateV1Off, &u1, sizeof(u1));
    std::memcpy(b + kAotCpuStateV2Off, &u2, sizeof(u2));
    if (target != 0u) {
        reinterpret_cast<MaliAotEntryFn>(target)(cpu_state);
    }
}

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

bool fp_trampoline_enabled() {
    const char *env = std::getenv("PANTHOR_SPV_LEGALIZE_FP_TRAMPOLINE");
    return !(env && env[0] == '0' && env[1] == '\0');
}

AotFpBridge detect_aot_fp_bridge() {
    AotFpBridge out{};
    if (!fp_trampoline_enabled()) return out;
    struct Probe {
        AotFpBridge *out;
    } probe{&out};
    dl_iterate_phdr(
        [](struct dl_phdr_info *info, size_t, void *data) -> int {
            if (!info || !info->dlpi_name || info->dlpi_name[0] == '\0') return 0;
            if (!std::strstr(info->dlpi_name, "mali") || !std::strstr(info->dlpi_name, "icd"))
                return 0;
            void *h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
            if (!h) return 0;
            auto invoke = reinterpret_cast<MaliInvokeGuestFn>(
                dlsym(h, "mali_vulkan_icd_invoke_guest_fn"));
            auto db = reinterpret_cast<MaliAotEntryFn>(dlsym(h, "aot_vkCmdSetDepthBias"));
            if (invoke && db) {
                auto *p = static_cast<Probe *>(data);
                p->out->invoke_guest_fn = invoke;
                p->out->aot_cmd_set_depth_bias = db;
                p->out->aot_cmd_set_depth_bounds = reinterpret_cast<MaliAotEntryFn>(
                    dlsym(h, "aot_vkCmdSetDepthBounds"));
                p->out->aot_cmd_set_line_width = reinterpret_cast<MaliAotEntryFn>(
                    dlsym(h, "aot_vkCmdSetLineWidth"));
                dlclose(h);
                return 1;
            }
            dlclose(h);
            return 0;
        },
        &probe);
    return out;
}

std::mutex g_mu;
std::unordered_map<void *, InstanceState> g_instances;
std::unordered_map<void *, DeviceState> g_devices;

inline void *dispatch_key(void *handle) {
    return *reinterpret_cast<void **>(handle);
}

template <typename HandleT>
inline uint64_t handle_key(HandleT h) {
    return reinterpret_cast<uint64_t>(h);
}

bool log_enabled() {
    const char *env = std::getenv("PANTHOR_SPV_LEGALIZE_LOG");
    return env && env[0] != '\0' && env[0] != '0';
}

bool strip_unsupported_enabled() {
    const char *env = std::getenv("PANTHOR_SPV_LEGALIZE_STRIP_UNSUPPORTED");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    return true;
}

bool interface_legalize_enabled() {
    const char *env = std::getenv("PANTHOR_SPV_LEGALIZE_INTERFACE");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    return true;
}

spv_legalize::LegalizeOptions detect_device_legalize_opts(const VkDeviceCreateInfo *pCreateInfo) {
    spv_legalize::LegalizeOptions opts{};
    if (!pCreateInfo || !strip_unsupported_enabled()) {
        return opts;
    }

    bool has_stencil_export = false;
    bool has_vp_layer = false;
    bool has_geometry_streams = false;

    for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
        const char *ext = pCreateInfo->ppEnabledExtensionNames[i];
        if (!ext) continue;
        if (std::strcmp(ext, "VK_EXT_shader_stencil_export") == 0) {
            has_stencil_export = true;
        } else if (std::strcmp(ext, "VK_EXT_shader_viewport_index_layer") == 0) {
            has_vp_layer = true;
        }
    }

    const auto *pnext = reinterpret_cast<const VkBaseInStructure *>(pCreateInfo->pNext);
    while (pnext) {
        if (pnext->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
            const auto *f12 = reinterpret_cast<const VkPhysicalDeviceVulkan12Features *>(pnext);
            if (f12->shaderOutputLayer == VK_TRUE || f12->shaderOutputViewportIndex == VK_TRUE) {
                has_vp_layer = true;
            }
        } else if (pnext->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT) {
            const auto *xfb =
                reinterpret_cast<const VkPhysicalDeviceTransformFeedbackFeaturesEXT *>(pnext);
            if (xfb->geometryStreams == VK_TRUE) {
                has_geometry_streams = true;
            }
        }
        pnext = pnext->pNext;
    }

    opts.strip_stencil_export = !has_stencil_export;
    opts.strip_viewport_index_layer = !has_vp_layer;
    opts.lower_geometry_streams = !has_geometry_streams;
    return opts;
}

VkLayerInstanceCreateInfo *find_instance_chain_info(const VkInstanceCreateInfo *pCreateInfo) {
    auto *chain = const_cast<VkLayerInstanceCreateInfo *>(
        reinterpret_cast<const VkLayerInstanceCreateInfo *>(pCreateInfo->pNext));
    while (chain) {
        if (chain->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
            chain->function == VK_LAYER_LINK_INFO) {
            return chain;
        }
        chain = const_cast<VkLayerInstanceCreateInfo *>(
            reinterpret_cast<const VkLayerInstanceCreateInfo *>(chain->pNext));
    }
    return nullptr;
}

VkLayerDeviceCreateInfo *find_device_chain_info(const VkDeviceCreateInfo *pCreateInfo) {
    auto *chain = const_cast<VkLayerDeviceCreateInfo *>(
        reinterpret_cast<const VkLayerDeviceCreateInfo *>(pCreateInfo->pNext));
    while (chain) {
        if (chain->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
            chain->function == VK_LAYER_LINK_INFO) {
            return chain;
        }
        chain = const_cast<VkLayerDeviceCreateInfo *>(
            reinterpret_cast<const VkLayerDeviceCreateInfo *>(chain->pNext));
    }
    return nullptr;
}

VKAPI_ATTR VkResult VKAPI_CALL legalize_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                                                       const VkAllocationCallbacks *pAllocator,
                                                       VkInstance *pInstance) {
    auto *chain = find_instance_chain_info(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    auto create_inst =
        reinterpret_cast<PFN_vkCreateInstance>(next_gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!create_inst) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = create_inst(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS) return res;

    InstanceState st;
    st.next_gipa = next_gipa;
    st.destroy_instance =
        reinterpret_cast<PFN_vkDestroyInstance>(next_gipa(*pInstance, "vkDestroyInstance"));

    std::lock_guard<std::mutex> lock(g_mu);
    g_instances[dispatch_key(*pInstance)] = st;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL legalize_DestroyInstance(VkInstance instance,
                                                    const VkAllocationCallbacks *pAllocator) {
    if (!instance) return;
    PFN_vkDestroyInstance next_destroy = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_instances.find(dispatch_key(instance));
        if (it != g_instances.end()) {
            next_destroy = it->second.destroy_instance;
            g_instances.erase(it);
        }
    }
    if (next_destroy) next_destroy(instance, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL legalize_CreateDevice(VkPhysicalDevice physicalDevice,
                                                     const VkDeviceCreateInfo *pCreateInfo,
                                                     const VkAllocationCallbacks *pAllocator,
                                                     VkDevice *pDevice) {
    auto *chain = find_device_chain_info(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr next_gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    auto create_dev =
        reinterpret_cast<PFN_vkCreateDevice>(next_gipa(VK_NULL_HANDLE, "vkCreateDevice"));
    if (!create_dev) return VK_ERROR_INITIALIZATION_FAILED;

    const spv_legalize::LegalizeOptions dev_opts = detect_device_legalize_opts(pCreateInfo);

    VkResult res = create_dev(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (res != VK_SUCCESS) return res;

    DeviceState st;
    st.next_gdpa = next_gdpa;
    st.destroy_device =
        reinterpret_cast<PFN_vkDestroyDevice>(next_gdpa(*pDevice, "vkDestroyDevice"));
    st.create_shader_module =
        reinterpret_cast<PFN_vkCreateShaderModule>(next_gdpa(*pDevice, "vkCreateShaderModule"));
    st.destroy_shader_module =
        reinterpret_cast<PFN_vkDestroyShaderModule>(next_gdpa(*pDevice, "vkDestroyShaderModule"));
    st.create_graphics_pipelines =
        reinterpret_cast<PFN_vkCreateGraphicsPipelines>(
            next_gdpa(*pDevice, "vkCreateGraphicsPipelines"));
    st.legalize_opts = dev_opts;
    st.cmd_set_depth_bias =
        reinterpret_cast<PFN_vkCmdSetDepthBias>(next_gdpa(*pDevice, "vkCmdSetDepthBias"));
    st.cmd_set_depth_bounds =
        reinterpret_cast<PFN_vkCmdSetDepthBounds>(next_gdpa(*pDevice, "vkCmdSetDepthBounds"));
    st.cmd_set_line_width =
        reinterpret_cast<PFN_vkCmdSetLineWidth>(next_gdpa(*pDevice, "vkCmdSetLineWidth"));
    st.aot_fp = detect_aot_fp_bridge();

    if (log_enabled()) {
        std::fprintf(stderr,
                     "[spv_legalize] device created: strip_stencil_export=%d strip_viewport_index_layer=%d lower_geometry_streams=%d interface_widen=%d\n",
                     st.legalize_opts.strip_stencil_export ? 1 : 0,
                     st.legalize_opts.strip_viewport_index_layer ? 1 : 0,
                     st.legalize_opts.lower_geometry_streams ? 1 : 0,
                     interface_legalize_enabled() ? 1 : 0);
    }

    std::lock_guard<std::mutex> lock(g_mu);
    g_devices[dispatch_key(*pDevice)] = std::move(st);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL legalize_DestroyDevice(VkDevice device,
                                                  const VkAllocationCallbacks *pAllocator) {
    if (!device) return;
    PFN_vkDestroyDevice next_destroy = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) {
            next_destroy = it->second.destroy_device;
            g_devices.erase(it);
        }
    }
    if (next_destroy) next_destroy(device, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL legalize_CreateShaderModule(
    VkDevice device,
    const VkShaderModuleCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkShaderModule *pShaderModule) {
    PFN_vkCreateShaderModule next_fn = nullptr;
    spv_legalize::LegalizeOptions opts{};
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) {
            next_fn = it->second.create_shader_module;
            opts = it->second.legalize_opts;
        }
    }
    if (!next_fn) return VK_ERROR_INITIALIZATION_FAILED;

    std::vector<uint32_t> patched;
    bool used_patched = false;
    VkResult res = VK_ERROR_INITIALIZATION_FAILED;

    if (pCreateInfo && pCreateInfo->pCode && (pCreateInfo->codeSize % 4u) == 0u) {
        static std::atomic<uint32_t> s_dump_seq{0u};
        const char *dump_dir = std::getenv("PANTHOR_SPV_LEGALIZE_DUMP_DIR");
        const uint32_t seq = dump_dir && dump_dir[0] ? s_dump_seq.fetch_add(1u, std::memory_order_relaxed) : 0u;
        if (dump_dir && dump_dir[0]) {
            char pbuf[512];
            std::snprintf(pbuf, sizeof(pbuf), "%s/mod_%04u_raw_%zuB.spv",
                          dump_dir, seq, pCreateInfo->codeSize);
            std::ofstream ofs(pbuf, std::ios::binary);
            if (ofs) {
                ofs.write(reinterpret_cast<const char *>(pCreateInfo->pCode),
                          static_cast<std::streamsize>(pCreateInfo->codeSize));
            }
        }
        const size_t nwords = pCreateInfo->codeSize / sizeof(uint32_t);
        const spv_legalize::LegalizeResult lr =
            spv_legalize::legalize_spirv_module(pCreateInfo->pCode, nwords, opts, patched);
        if (lr.modified) {
            if (log_enabled()) {
                std::fprintf(stderr,
                             "[spv_legalize] legalized module (words %zu -> %zu): promoted_composites=%u stripped_caps=%u stripped_insts=%u lowered_stream_ops=%u\n",
                             nwords, patched.size(), lr.promoted_composites,
                             lr.stripped_capabilities, lr.stripped_instructions,
                             lr.lowered_stream_ops);
            }
            VkShaderModuleCreateInfo mod_ci = *pCreateInfo;
            mod_ci.pCode = patched.data();
            mod_ci.codeSize = patched.size() * sizeof(uint32_t);
            used_patched = true;
            res = next_fn(device, &mod_ci, pAllocator, pShaderModule);
        } else {
            res = next_fn(device, pCreateInfo, pAllocator, pShaderModule);
        }

        if (res == VK_SUCCESS && pShaderModule && *pShaderModule != VK_NULL_HANDLE &&
            interface_legalize_enabled()) {
            SpirvBuffer buf;
            if (used_patched) {
                buf = std::make_shared<std::vector<uint32_t>>(std::move(patched));
            } else {
                buf = std::make_shared<std::vector<uint32_t>>(
                    pCreateInfo->pCode, pCreateInfo->pCode + nwords);
            }
            std::lock_guard<std::mutex> lock(g_mu);
            auto it = g_devices.find(dispatch_key(device));
            if (it != g_devices.end()) {
                it->second.module_spv[handle_key(*pShaderModule)] = std::move(buf);
            }
        }
        return res;
    }

    return next_fn(device, pCreateInfo, pAllocator, pShaderModule);
}

VKAPI_ATTR void VKAPI_CALL legalize_DestroyShaderModule(
    VkDevice device,
    VkShaderModule shaderModule,
    const VkAllocationCallbacks *pAllocator) {
    PFN_vkDestroyShaderModule next_fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) {
            next_fn = it->second.destroy_shader_module;
            if (shaderModule != VK_NULL_HANDLE) {
                it->second.module_spv.erase(handle_key(shaderModule));
            }
        }
    }
    if (next_fn) next_fn(device, shaderModule, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL legalize_CreateGraphicsPipelines(
    VkDevice device,
    VkPipelineCache pipelineCache,
    uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo *pCreateInfos,
    const VkAllocationCallbacks *pAllocator,
    VkPipeline *pPipelines) {
    PFN_vkCreateGraphicsPipelines next_create_pipes = nullptr;
    PFN_vkCreateShaderModule next_create_mod = nullptr;
    PFN_vkDestroyShaderModule next_destroy_mod = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) {
            next_create_pipes = it->second.create_graphics_pipelines;
            next_create_mod = it->second.create_shader_module;
            next_destroy_mod = it->second.destroy_shader_module;
        }
    }
    if (!next_create_pipes) return VK_ERROR_INITIALIZATION_FAILED;

    if (!pCreateInfos || createInfoCount == 0u || !next_create_mod || !next_destroy_mod ||
        !interface_legalize_enabled()) {
        return next_create_pipes(device, pipelineCache, createInfoCount, pCreateInfos,
                                 pAllocator, pPipelines);
    }

    std::vector<VkGraphicsPipelineCreateInfo> patched_cis;
    std::vector<std::vector<VkPipelineShaderStageCreateInfo>> patched_stages;
    std::vector<VkShaderModule> temp_modules;

    for (uint32_t i = 0u; i < createInfoCount; ++i) {
        const VkGraphicsPipelineCreateInfo &ci = pCreateInfos[i];
        if (!ci.pStages || ci.stageCount < 2u) continue;

        int vs_idx = -1;
        int fs_idx = -1;
        bool has_intermediate_stage = false;
        for (uint32_t s = 0u; s < ci.stageCount; ++s) {
            const VkShaderStageFlagBits st = ci.pStages[s].stage;
            if (st == VK_SHADER_STAGE_VERTEX_BIT) {
                vs_idx = static_cast<int>(s);
            } else if (st == VK_SHADER_STAGE_FRAGMENT_BIT) {
                fs_idx = static_cast<int>(s);
            } else if (st == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT ||
                       st == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT ||
                       st == VK_SHADER_STAGE_GEOMETRY_BIT) {
                has_intermediate_stage = true;
            }
        }
        if (vs_idx < 0 || fs_idx < 0 || has_intermediate_stage) continue;

        const VkShaderModule vs_mod = ci.pStages[vs_idx].module;
        const VkShaderModule fs_mod = ci.pStages[fs_idx].module;
        if (vs_mod == VK_NULL_HANDLE || fs_mod == VK_NULL_HANDLE) continue;

        SpirvBuffer vs_spv;
        SpirvBuffer fs_spv;
        {
            std::lock_guard<std::mutex> lock(g_mu);
            auto it = g_devices.find(dispatch_key(device));
            if (it != g_devices.end()) {
                auto vs_it = it->second.module_spv.find(handle_key(vs_mod));
                auto fs_it = it->second.module_spv.find(handle_key(fs_mod));
                if (vs_it != it->second.module_spv.end()) vs_spv = vs_it->second;
                if (fs_it != it->second.module_spv.end()) fs_spv = fs_it->second;
            }
        }
        if (!vs_spv || !fs_spv) continue;

        std::vector<uint32_t> widened_vs;
        const spv_legalize::InterfaceLegalizeResult ir =
            spv_legalize::legalize_vs_fs_location_widths(
                vs_spv->data(), vs_spv->size(), fs_spv->data(), fs_spv->size(), widened_vs);
        if (!ir.modified) continue;

        VkShaderModuleCreateInfo tmp_ci{};
        tmp_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        tmp_ci.codeSize = widened_vs.size() * sizeof(uint32_t);
        tmp_ci.pCode = widened_vs.data();

        VkShaderModule tmp_mod = VK_NULL_HANDLE;
        if (next_create_mod(device, &tmp_ci, pAllocator, &tmp_mod) != VK_SUCCESS ||
            tmp_mod == VK_NULL_HANDLE) {
            continue;
        }
        temp_modules.push_back(tmp_mod);

        if (log_enabled()) {
            std::fprintf(stderr,
                         "[spv_legalize] widened %u VS Output location(s) to match FS Input (pipeline[%u], words %zu -> %zu)\n",
                         ir.widened_outputs, i, vs_spv->size(), widened_vs.size());
        }

        if (patched_cis.empty()) {
            patched_cis.assign(pCreateInfos, pCreateInfos + createInfoCount);
            patched_stages.resize(createInfoCount);
        }
        patched_stages[i].assign(ci.pStages, ci.pStages + ci.stageCount);
        patched_stages[i][static_cast<size_t>(vs_idx)].module = tmp_mod;
        patched_cis[i].pStages = patched_stages[i].data();
    }

    const VkGraphicsPipelineCreateInfo *active_cis =
        patched_cis.empty() ? pCreateInfos : patched_cis.data();
    const VkResult res = next_create_pipes(device, pipelineCache, createInfoCount, active_cis,
                                           pAllocator, pPipelines);

    for (VkShaderModule m : temp_modules) {
        next_destroy_mod(device, m, pAllocator);
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL legalize_CmdSetDepthBias(
    VkCommandBuffer commandBuffer,
    float depthBiasConstantFactor,
    float depthBiasClamp,
    float depthBiasSlopeFactor) {
    PFN_vkCmdSetDepthBias next_fn = nullptr;
    MaliInvokeGuestFn aot_invoke = nullptr;
    MaliAotEntryFn aot_fn = nullptr;
    if (commandBuffer != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(commandBuffer));
        if (it != g_devices.end()) {
            next_fn = it->second.cmd_set_depth_bias;
            aot_invoke = it->second.aot_fp.invoke_guest_fn;
            aot_fn = it->second.aot_fp.aot_cmd_set_depth_bias;
        }
    }
    if (aot_invoke && aot_fn && commandBuffer != VK_NULL_HANDLE) {
        aot_invoke(&aot_fp_thunk,
                   reinterpret_cast<uint64_t>(commandBuffer),
                   static_cast<uint64_t>(f32_bits(depthBiasConstantFactor)),
                   static_cast<uint64_t>(f32_bits(depthBiasClamp)),
                   static_cast<uint64_t>(f32_bits(depthBiasSlopeFactor)),
                   reinterpret_cast<uint64_t>(aot_fn),
                   0u, 0u, 0u);
        return;
    }
    if (next_fn) next_fn(commandBuffer, depthBiasConstantFactor, depthBiasClamp, depthBiasSlopeFactor);
}

VKAPI_ATTR void VKAPI_CALL legalize_CmdSetDepthBounds(
    VkCommandBuffer commandBuffer,
    float minDepthBounds,
    float maxDepthBounds) {
    PFN_vkCmdSetDepthBounds next_fn = nullptr;
    MaliInvokeGuestFn aot_invoke = nullptr;
    MaliAotEntryFn aot_fn = nullptr;
    if (commandBuffer != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(commandBuffer));
        if (it != g_devices.end()) {
            next_fn = it->second.cmd_set_depth_bounds;
            aot_invoke = it->second.aot_fp.invoke_guest_fn;
            aot_fn = it->second.aot_fp.aot_cmd_set_depth_bounds;
        }
    }
    if (aot_invoke && aot_fn && commandBuffer != VK_NULL_HANDLE) {
        aot_invoke(&aot_fp_thunk,
                   reinterpret_cast<uint64_t>(commandBuffer),
                   static_cast<uint64_t>(f32_bits(minDepthBounds)),
                   static_cast<uint64_t>(f32_bits(maxDepthBounds)),
                   0u,
                   reinterpret_cast<uint64_t>(aot_fn),
                   0u, 0u, 0u);
        return;
    }
    if (next_fn) next_fn(commandBuffer, minDepthBounds, maxDepthBounds);
}

VKAPI_ATTR void VKAPI_CALL legalize_CmdSetLineWidth(
    VkCommandBuffer commandBuffer,
    float lineWidth) {
    PFN_vkCmdSetLineWidth next_fn = nullptr;
    MaliInvokeGuestFn aot_invoke = nullptr;
    MaliAotEntryFn aot_fn = nullptr;
    if (commandBuffer != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(commandBuffer));
        if (it != g_devices.end()) {
            next_fn = it->second.cmd_set_line_width;
            aot_invoke = it->second.aot_fp.invoke_guest_fn;
            aot_fn = it->second.aot_fp.aot_cmd_set_line_width;
        }
    }
    if (aot_invoke && aot_fn && commandBuffer != VK_NULL_HANDLE) {
        aot_invoke(&aot_fp_thunk,
                   reinterpret_cast<uint64_t>(commandBuffer),
                   static_cast<uint64_t>(f32_bits(lineWidth)),
                   0u, 0u,
                   reinterpret_cast<uint64_t>(aot_fn),
                   0u, 0u, 0u);
        return;
    }
    if (next_fn) next_fn(commandBuffer, lineWidth);
}

VKAPI_ATTR VkResult VKAPI_CALL legalize_EnumerateInstanceLayerProperties(
    uint32_t *pPropertyCount, VkLayerProperties *pProperties) {
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    if (!pProperties) {
        *pPropertyCount = 1;
        return VK_SUCCESS;
    }
    if (*pPropertyCount < 1) return VK_INCOMPLETE;
    *pPropertyCount = 1;
    std::memset(pProperties, 0, sizeof(VkLayerProperties));
    std::strncpy(pProperties->layerName, kLayerName, VK_MAX_EXTENSION_NAME_SIZE - 1);
    pProperties->specVersion = VK_API_VERSION_1_3;
    pProperties->implementationVersion = 3;
    std::strncpy(pProperties->description,
                 "SPIR-V spec-constant composite, unsupported extension, and VS->FS interface legalization layer",
                 VK_MAX_DESCRIPTION_SIZE - 1);
    return VK_SUCCESS;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
legalize_GetDeviceProcAddr(VkDevice device, const char *pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_GetDeviceProcAddr);
    if (std::strcmp(pName, "vkDestroyDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_DestroyDevice);
    if (std::strcmp(pName, "vkCreateShaderModule") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CreateShaderModule);
    if (std::strcmp(pName, "vkDestroyShaderModule") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_DestroyShaderModule);
    if (std::strcmp(pName, "vkCreateGraphicsPipelines") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CreateGraphicsPipelines);
    if (std::strcmp(pName, "vkCmdSetDepthBias") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CmdSetDepthBias);
    if (std::strcmp(pName, "vkCmdSetDepthBounds") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CmdSetDepthBounds);
    if (std::strcmp(pName, "vkCmdSetLineWidth") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CmdSetLineWidth);

    PFN_vkGetDeviceProcAddr next_gdpa = nullptr;
    if (device) {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) next_gdpa = it->second.next_gdpa;
    }
    return next_gdpa ? next_gdpa(device, pName) : nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
legalize_GetInstanceProcAddr(VkInstance instance, const char *pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetInstanceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_GetInstanceProcAddr);
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_GetDeviceProcAddr);
    if (std::strcmp(pName, "vkCreateInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CreateInstance);
    if (std::strcmp(pName, "vkDestroyInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_DestroyInstance);
    if (std::strcmp(pName, "vkCreateDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CreateDevice);
    if (std::strcmp(pName, "vkCreateShaderModule") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CreateShaderModule);
    if (std::strcmp(pName, "vkDestroyShaderModule") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_DestroyShaderModule);
    if (std::strcmp(pName, "vkCreateGraphicsPipelines") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CreateGraphicsPipelines);
    if (std::strcmp(pName, "vkCmdSetDepthBias") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CmdSetDepthBias);
    if (std::strcmp(pName, "vkCmdSetDepthBounds") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CmdSetDepthBounds);
    if (std::strcmp(pName, "vkCmdSetLineWidth") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CmdSetLineWidth);
    if (std::strcmp(pName, "vkEnumerateInstanceLayerProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_EnumerateInstanceLayerProperties);

    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    if (instance) {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_instances.find(dispatch_key(instance));
        if (it != g_instances.end()) next_gipa = it->second.next_gipa;
    }
    return next_gipa ? next_gipa(instance, pName) : nullptr;
}

}  // namespace

extern "C" {

SPV_LEGALIZE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char *pName) {
    return legalize_GetDeviceProcAddr(device, pName);
}

SPV_LEGALIZE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char *pName) {
    return legalize_GetInstanceProcAddr(instance, pName);
}

SPV_LEGALIZE_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion > 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
    }
    /* Return internal symbols so ELF interposition against libvulkan.so.1 cannot hijack dispatch. */
    pVersionStruct->pfnGetInstanceProcAddr = legalize_GetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr = legalize_GetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}

}  // extern "C"
