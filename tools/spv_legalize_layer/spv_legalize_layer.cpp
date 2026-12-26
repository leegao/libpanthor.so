/* SPDX-License-Identifier: MIT */
/*
 * Opt-in Vulkan explicit layer (VK_LAYER_PANTHOR_spv_legalize) that legalizes
 * invalid OpConstantComposite instructions referencing specialization constants
 * into OpSpecConstantComposite on vkCreateShaderModule.
 *
 * Intentionally decoupled from panthor_ko, mali_kbase_ko, src/vulkend, and
 * src/nterp: works transparently in front of Arm DDK r54p3, PanVK, or Lavapipe.
 */

#include "spv_legalize_pass.h"

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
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

    VkResult res = create_dev(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (res != VK_SUCCESS) return res;

    DeviceState st;
    st.next_gdpa = next_gdpa;
    st.destroy_device =
        reinterpret_cast<PFN_vkDestroyDevice>(next_gdpa(*pDevice, "vkDestroyDevice"));
    st.create_shader_module =
        reinterpret_cast<PFN_vkCreateShaderModule>(next_gdpa(*pDevice, "vkCreateShaderModule"));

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
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) {
            next_fn = it->second.create_shader_module;
        }
    }
    if (!next_fn) return VK_ERROR_INITIALIZATION_FAILED;

    if (pCreateInfo && pCreateInfo->pCode && (pCreateInfo->codeSize % 4u) == 0u) {
        std::vector<uint32_t> patched;
        const size_t nwords = pCreateInfo->codeSize / sizeof(uint32_t);
        const spv_legalize::LegalizeResult lr =
            spv_legalize::legalize_spec_const_composites(pCreateInfo->pCode, nwords, patched);
        if (lr.modified) {
            if (log_enabled()) {
                std::fprintf(stderr,
                             "[spv_legalize] promoted %u OpConstantComposite -> OpSpecConstantComposite (words=%zu)\n",
                             lr.promoted_composites, nwords);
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
    pProperties->implementationVersion = 1;
    std::strncpy(pProperties->description,
                 "SPIR-V OpConstantComposite -> OpSpecConstantComposite legalization layer",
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
