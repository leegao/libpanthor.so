/* SPDX-License-Identifier: MIT */
/*
 * Opt-in Vulkan layer (VK_LAYER_PANTHOR_spv_tap) that captures raw guest SPIR-V
 * shader binaries passed to vkCreateShaderModule when PANTHOR_FUZZ_TAP_DIR
 * (or PANTHOR_SPV_TAP_DIR) is set. Zero-overhead pass-through when unset.
 *
 * Intentionally decoupled from panthor_ko, mali_kbase_ko, src/vulkend, and
 * src/nterp: works identically with PanVK, Arm DDK r54p3, and Lavapipe.
 */

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

#define SPV_TAP_EXPORT __attribute__((visibility("default")))

namespace {

constexpr const char *kLayerName = "VK_LAYER_PANTHOR_spv_tap";
constexpr uint32_t kSpirvMagic = 0x07230203u;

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
std::atomic<uint64_t> g_seq{0};

inline void *dispatch_key(void *handle) {
    return *reinterpret_cast<void **>(handle);
}

uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void ensure_dir_exists(const std::string &path) {
    if (path.empty()) return;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1) {
            ::mkdir(cur.c_str(), 0755);
        }
    }
    ::mkdir(cur.c_str(), 0755);
}

const char *get_tap_dir() {
    const char *dir = std::getenv("PANTHOR_SPV_TAP_DIR");
    if (dir && dir[0] != '\0') return dir;
    dir = std::getenv("PANTHOR_FUZZ_TAP_DIR");
    if (dir && dir[0] != '\0') return dir;
    return nullptr;
}

void dump_spirv_module(const VkShaderModuleCreateInfo *info) {
    const char *base_dir = get_tap_dir();
    if (!base_dir || !info || !info->pCode || info->codeSize < 20 || (info->codeSize % 4) != 0) {
        return;
    }
    if (info->pCode[0] != kSpirvMagic) {
        return;
    }

    const auto *bytes = reinterpret_cast<const uint8_t *>(info->pCode);
    const uint64_t h1 = fnv1a_64(bytes, info->codeSize);
    const uint64_t h2 = fnv1a_64(bytes + 4, info->codeSize - 4) ^
                        (static_cast<uint64_t>(info->codeSize) * 0x9e3779b97f4a7c15ULL);

    std::string spv_dir = std::string(base_dir) + "/spv";
    char final_name[64];
    std::snprintf(final_name, sizeof(final_name), "spv_%016llx_%016llx.spv",
                  static_cast<unsigned long long>(h1), static_cast<unsigned long long>(h2));
    std::string final_path = spv_dir + "/" + final_name;

    if (::access(final_path.c_str(), F_OK) == 0) {
        return;
    }

    ensure_dir_exists(spv_dir);
    uint64_t seq = g_seq.fetch_add(1, std::memory_order_relaxed);
    char tmp_name[96];
    std::snprintf(tmp_name, sizeof(tmp_name), ".tmp_%d_%llu.spv",
                  static_cast<int>(::getpid()), static_cast<unsigned long long>(seq));
    std::string tmp_path = spv_dir + "/" + tmp_name;

    FILE *fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) return;
    size_t written = std::fwrite(bytes, 1, info->codeSize, fp);
    std::fclose(fp);
    if (written == info->codeSize) {
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
        }
    } else {
        ::unlink(tmp_path.c_str());
    }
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

VKAPI_ATTR VkResult VKAPI_CALL tap_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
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

VKAPI_ATTR void VKAPI_CALL tap_DestroyInstance(VkInstance instance,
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

VKAPI_ATTR VkResult VKAPI_CALL tap_CreateDevice(VkPhysicalDevice physicalDevice,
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

VKAPI_ATTR void VKAPI_CALL tap_DestroyDevice(VkDevice device,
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

VKAPI_ATTR VkResult VKAPI_CALL tap_CreateShaderModule(VkDevice device,
                                                      const VkShaderModuleCreateInfo *pCreateInfo,
                                                      const VkAllocationCallbacks *pAllocator,
                                                      VkShaderModule *pShaderModule) {
    dump_spirv_module(pCreateInfo);

    PFN_vkCreateShaderModule next_fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) {
            next_fn = it->second.create_shader_module;
        }
    }
    if (!next_fn) return VK_ERROR_INITIALIZATION_FAILED;
    return next_fn(device, pCreateInfo, pAllocator, pShaderModule);
}

VKAPI_ATTR VkResult VKAPI_CALL tap_EnumerateInstanceLayerProperties(uint32_t *pPropertyCount,
                                                                    VkLayerProperties *pProperties) {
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
    std::strncpy(pProperties->description, "Opt-in SPIR-V shader donor tap for panthor_fuzzer",
                 VK_MAX_DESCRIPTION_SIZE - 1);
    return VK_SUCCESS;
}

}  // namespace

extern "C" {

SPV_TAP_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device,
                                                                            const char *pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkGetDeviceProcAddr);
    if (std::strcmp(pName, "vkDestroyDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(tap_DestroyDevice);
    if (std::strcmp(pName, "vkCreateShaderModule") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(tap_CreateShaderModule);

    PFN_vkGetDeviceProcAddr next_gdpa = nullptr;
    if (device) {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) next_gdpa = it->second.next_gdpa;
    }
    return next_gdpa ? next_gdpa(device, pName) : nullptr;
}

SPV_TAP_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance,
                                                                              const char *pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetInstanceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkGetInstanceProcAddr);
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkGetDeviceProcAddr);
    if (std::strcmp(pName, "vkCreateInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(tap_CreateInstance);
    if (std::strcmp(pName, "vkDestroyInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(tap_DestroyInstance);
    if (std::strcmp(pName, "vkCreateDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(tap_CreateDevice);
    if (std::strcmp(pName, "vkCreateShaderModule") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(tap_CreateShaderModule);
    if (std::strcmp(pName, "vkEnumerateInstanceLayerProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(tap_EnumerateInstanceLayerProperties);

    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    if (instance) {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_instances.find(dispatch_key(instance));
        if (it != g_instances.end()) next_gipa = it->second.next_gipa;
    }
    return next_gipa ? next_gipa(instance, pName) : nullptr;
}

SPV_TAP_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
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
