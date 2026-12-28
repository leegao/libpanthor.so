/* SPDX-License-Identifier: MIT */
/*
 * Opt-in Vulkan explicit layer (VK_LAYER_PANTHOR_spv_legalize) that legalizes
 * SPIR-V modules on vkCreateShaderModule:
 *   1. Promotes invalid OpConstantComposite referencing specialization constants
 *      to OpSpecConstantComposite (DXVK bug rejected by strict drivers).
 *   2. Strips unsupported SPV_EXT_shader_stencil_export (StencilExportEXT) and
 *      SPV_EXT_shader_viewport_index_layer (ShaderViewportIndexLayerEXT) when
 *      the VkDevice was created without those extensions/features (e.g. RADV
 *      GFXReconstruct captures replayed on Arm Mali DDK r54p3).
 *
 * Intentionally decoupled from panthor_ko, mali_kbase_ko, src/vulkend, and
 * src/nterp: works transparently in front of Arm DDK r54p3, PanVK, or Lavapipe.
 */

#include "spv_legalize_pass.h"

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#define SPV_LEGALIZE_EXPORT __attribute__((visibility("default")))

namespace {

constexpr const char *kLayerName = "VK_LAYER_PANTHOR_spv_legalize";

struct InstanceState {
    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
};

struct DeviceState {
    PFN_vkGetDeviceProcAddr next_gdpa = nullptr;
    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkCreateShaderModule create_shader_module = nullptr;
    spv_legalize::LegalizeOptions legalize_opts{};
};

std::mutex g_mu;
std::unordered_map<void *, InstanceState> g_instances;
std::unordered_map<void *, DeviceState> g_devices;

inline void *dispatch_key(void *handle) {
    return *reinterpret_cast<void **>(handle);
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

spv_legalize::LegalizeOptions detect_device_legalize_opts(const VkDeviceCreateInfo *pCreateInfo) {
    spv_legalize::LegalizeOptions opts{};
    if (!pCreateInfo || !strip_unsupported_enabled()) {
        return opts;
    }

    bool has_stencil_export = false;
    bool has_vp_layer = false;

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
        }
        pnext = pnext->pNext;
    }

    opts.strip_stencil_export = !has_stencil_export;
    opts.strip_viewport_index_layer = !has_vp_layer;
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
    st.legalize_opts = dev_opts;

    if (log_enabled()) {
        std::fprintf(stderr,
                     "[spv_legalize] device created: strip_stencil_export=%d strip_viewport_index_layer=%d\n",
                     st.legalize_opts.strip_stencil_export ? 1 : 0,
                     st.legalize_opts.strip_viewport_index_layer ? 1 : 0);
    }

    std::lock_guard<std::mutex> lock(g_mu);
    g_devices[dispatch_key(*pDevice)] = st;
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
        std::vector<uint32_t> patched;
        const size_t nwords = pCreateInfo->codeSize / sizeof(uint32_t);
        const spv_legalize::LegalizeResult lr =
            spv_legalize::legalize_spirv_module(pCreateInfo->pCode, nwords, opts, patched);
        if (lr.modified) {
            if (log_enabled()) {
                std::fprintf(stderr,
                             "[spv_legalize] legalized module (words %zu -> %zu): promoted_composites=%u stripped_caps=%u stripped_insts=%u\n",
                             nwords, patched.size(), lr.promoted_composites,
                             lr.stripped_capabilities, lr.stripped_instructions);
            }
            VkShaderModuleCreateInfo mod_ci = *pCreateInfo;
            mod_ci.pCode = patched.data();
            mod_ci.codeSize = patched.size() * sizeof(uint32_t);
            return next_fn(device, &mod_ci, pAllocator, pShaderModule);
        }
    }

    return next_fn(device, pCreateInfo, pAllocator, pShaderModule);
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
    pProperties->implementationVersion = 2;
    std::strncpy(pProperties->description,
                 "SPIR-V spec-constant composite and unsupported extension legalization layer",
                 VK_MAX_DESCRIPTION_SIZE - 1);
    return VK_SUCCESS;
}

}  // namespace

extern "C" {

SPV_LEGALIZE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char *pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkGetDeviceProcAddr);
    if (std::strcmp(pName, "vkDestroyDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_DestroyDevice);
    if (std::strcmp(pName, "vkCreateShaderModule") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CreateShaderModule);

    PFN_vkGetDeviceProcAddr next_gdpa = nullptr;
    if (device) {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) next_gdpa = it->second.next_gdpa;
    }
    return next_gdpa ? next_gdpa(device, pName) : nullptr;
}

SPV_LEGALIZE_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char *pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetInstanceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkGetInstanceProcAddr);
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkGetDeviceProcAddr);
    if (std::strcmp(pName, "vkCreateInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CreateInstance);
    if (std::strcmp(pName, "vkDestroyInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_DestroyInstance);
    if (std::strcmp(pName, "vkCreateDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CreateDevice);
    if (std::strcmp(pName, "vkCreateShaderModule") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(legalize_CreateShaderModule);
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

SPV_LEGALIZE_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion > 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
    }
    pVersionStruct->pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr = vkGetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}

}  // extern "C"
