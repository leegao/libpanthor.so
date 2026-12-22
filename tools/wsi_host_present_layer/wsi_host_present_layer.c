#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#define LAYER_EXPORT __attribute__((visibility("default")))

/*
 * VK_LAYER_PANTHOR_wsi_host_present (Phase 7D Option B)
 *
 * Lightweight passthrough Vulkan layer for headed WSI sessions (X11/Wayland/DXVK)
 * running on PanVK or Mali DDK through libpanthor_emu.so.
 *
 * Design:
 *   - Tracks guest VkSwapchainKHR creation, image lists, and present boundaries.
 *   - Dynamically probes for nterp_csf_bridge_export_wsi_dmabuf() via dlsym()
 *     so the layer has zero hard link-time dependency on libpanthor_emu.so.
 *   - Cooperates with panthor_emu's PRIME_HANDLE_TO_FD zero-copy dma-buf export
 *     (Option A) by tracking swapchain geometry and emitting present-boundary
 *     diagnostics when VULKEND_WSI_LAYER_STATS=1 is set.
 *   - Always forwards cleanly to the next layer/ICD when running outside
 *     libpanthor_emu.so or on headless/Lavapipe setups.
 */

/* Must match nterp_csf_bridge_export_wsi_dmabuf() in src/nterp/include/nterp/nterp_csf_bridge.h. */
typedef int (*pfn_export_wsi_dmabuf_t)(uint64_t guest_va, int *out_dmabuf_fd,
                                       int *out_sync_fd, uint64_t *out_modifier,
                                       uint32_t *out_stride);

typedef struct InstanceState {
    VkInstance instance;
    PFN_vkGetInstanceProcAddr next_gipa;
    PFN_vkDestroyInstance destroy_instance;
    struct InstanceState *next;
} InstanceState;

typedef struct SwapchainRecord {
    VkSwapchainKHR swapchain;
    uint32_t width;
    uint32_t height;
    VkFormat format;
    uint32_t image_count;
    uint64_t present_count;
    struct SwapchainRecord *next;
} SwapchainRecord;

typedef struct DeviceState {
    VkDevice device;
    PFN_vkGetDeviceProcAddr next_gdpa;
    PFN_vkDestroyDevice destroy_device;
    PFN_vkCreateSwapchainKHR create_swapchain;
    PFN_vkDestroySwapchainKHR destroy_swapchain;
    PFN_vkGetSwapchainImagesKHR get_swapchain_images;
    PFN_vkQueuePresentKHR queue_present;
    SwapchainRecord *swapchains;
    uint64_t total_presents;
    uint64_t bridge_probes;
    bool has_dmabuf_bridge;
    struct DeviceState *next;
} DeviceState;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static InstanceState *g_instances = NULL;
static DeviceState *g_devices = NULL;
static pfn_export_wsi_dmabuf_t g_export_dmabuf_fn = NULL;
static bool g_probed_bridge = false;

static void *dispatch_key(const void *obj) {
    return *(void *const *)obj;
}

static void wsi_layer_atexit_stats(void) {
    pthread_mutex_lock(&g_mu);
    for (DeviceState *d = g_devices; d; d = d->next) {
        fprintf(stderr,
                "[wsi_host_present] atexit: presents=%llu bridge=%d\n",
                (unsigned long long)d->total_presents,
                d->has_dmabuf_bridge ? 1 : 0);
    }
    pthread_mutex_unlock(&g_mu);
}

static bool stats_enabled(void) {
    const char *e = getenv("VULKEND_WSI_LAYER_STATS");
    return e && e[0] != '\0' && strcmp(e, "0") != 0;
}

static pfn_export_wsi_dmabuf_t get_dmabuf_bridge_locked(void) {
    if (!g_probed_bridge) {
        g_probed_bridge = true;
        g_export_dmabuf_fn = (pfn_export_wsi_dmabuf_t)dlsym(
            RTLD_DEFAULT, "nterp_csf_bridge_export_wsi_dmabuf");
    }
    return g_export_dmabuf_fn;
}

static InstanceState *find_instance_locked(VkInstance inst) {
    void *key = dispatch_key(inst);
    for (InstanceState *s = g_instances; s; s = s->next) {
        if (dispatch_key(s->instance) == key) return s;
    }
    return NULL;
}

static DeviceState *find_device_locked(void *dispatchable_obj) {
    void *key = dispatch_key(dispatchable_obj);
    for (DeviceState *s = g_devices; s; s = s->next) {
        if (dispatch_key(s->device) == key) return s;
    }
    return NULL;
}

static SwapchainRecord *find_swapchain_locked(DeviceState *ds, VkSwapchainKHR sc) {
    for (SwapchainRecord *r = ds->swapchains; r; r = r->next) {
        if (r->swapchain == sc) return r;
    }
    return NULL;
}

static const VkLayerInstanceCreateInfo *find_instance_chain_info(const VkInstanceCreateInfo *pCreateInfo) {
    const VkLayerInstanceCreateInfo *info =
        (const VkLayerInstanceCreateInfo *)pCreateInfo->pNext;
    while (info) {
        if (info->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
            info->function == VK_LAYER_LINK_INFO) {
            return info;
        }
        info = (const VkLayerInstanceCreateInfo *)info->pNext;
    }
    return NULL;
}

static const VkLayerDeviceCreateInfo *find_device_chain_info(const VkDeviceCreateInfo *pCreateInfo) {
    const VkLayerDeviceCreateInfo *info =
        (const VkLayerDeviceCreateInfo *)pCreateInfo->pNext;
    while (info) {
        if (info->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
            info->function == VK_LAYER_LINK_INFO) {
            return info;
        }
        info = (const VkLayerDeviceCreateInfo *)info->pNext;
    }
    return NULL;
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_CreateInstance(
    const VkInstanceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkInstance *pInstance) {
    VkLayerInstanceCreateInfo *chain =
        (VkLayerInstanceCreateInfo *)find_instance_chain_info(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateInstance next_create =
        (PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = next_create(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS) return res;

    InstanceState *st = (InstanceState *)calloc(1, sizeof(*st));
    if (!st) return VK_ERROR_OUT_OF_HOST_MEMORY;
    st->instance = *pInstance;
    st->next_gipa = next_gipa;
    st->destroy_instance =
        (PFN_vkDestroyInstance)next_gipa(*pInstance, "vkDestroyInstance");

    pthread_mutex_lock(&g_mu);
    st->next = g_instances;
    g_instances = st;
    pthread_mutex_unlock(&g_mu);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL hp_DestroyInstance(
    VkInstance instance,
    const VkAllocationCallbacks *pAllocator) {
    if (instance == VK_NULL_HANDLE) return;
    PFN_vkDestroyInstance next_destroy = NULL;
    pthread_mutex_lock(&g_mu);
    void *key = dispatch_key(instance);
    InstanceState **pp = &g_instances;
    while (*pp) {
        if (dispatch_key((*pp)->instance) == key) {
            InstanceState *dead = *pp;
            *pp = dead->next;
            next_destroy = dead->destroy_instance;
            free(dead);
            break;
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&g_mu);
    if (next_destroy) next_destroy(instance, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_CreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkDevice *pDevice) {
    VkLayerDeviceCreateInfo *chain =
        (VkLayerDeviceCreateInfo *)find_device_chain_info(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr next_gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateDevice next_create =
        (PFN_vkCreateDevice)next_gipa(VK_NULL_HANDLE, "vkCreateDevice");
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = next_create(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (res != VK_SUCCESS) return res;

    DeviceState *ds = (DeviceState *)calloc(1, sizeof(*ds));
    if (!ds) return VK_ERROR_OUT_OF_HOST_MEMORY;
    ds->device = *pDevice;
    ds->next_gdpa = next_gdpa;
    ds->destroy_device =
        (PFN_vkDestroyDevice)next_gdpa(*pDevice, "vkDestroyDevice");
    ds->create_swapchain =
        (PFN_vkCreateSwapchainKHR)next_gdpa(*pDevice, "vkCreateSwapchainKHR");
    ds->destroy_swapchain =
        (PFN_vkDestroySwapchainKHR)next_gdpa(*pDevice, "vkDestroySwapchainKHR");
    ds->get_swapchain_images =
        (PFN_vkGetSwapchainImagesKHR)next_gdpa(*pDevice, "vkGetSwapchainImagesKHR");
    ds->queue_present =
        (PFN_vkQueuePresentKHR)next_gdpa(*pDevice, "vkQueuePresentKHR");

    static bool g_atexit_registered = false;
    pthread_mutex_lock(&g_mu);
    ds->has_dmabuf_bridge = (get_dmabuf_bridge_locked() != NULL);
    ds->next = g_devices;
    g_devices = ds;
    if (stats_enabled()) {
        fprintf(stderr, "[wsi_host_present] active: bridge=%d\n",
                ds->has_dmabuf_bridge ? 1 : 0);
        if (!g_atexit_registered) {
            g_atexit_registered = true;
            atexit(wsi_layer_atexit_stats);
        }
    }
    pthread_mutex_unlock(&g_mu);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL hp_DestroyDevice(
    VkDevice device,
    const VkAllocationCallbacks *pAllocator) {
    if (device == VK_NULL_HANDLE) return;
    PFN_vkDestroyDevice next_destroy = NULL;
    pthread_mutex_lock(&g_mu);
    void *key = dispatch_key(device);
    DeviceState **pp = &g_devices;
    while (*pp) {
        if (dispatch_key((*pp)->device) == key) {
            DeviceState *dead = *pp;
            *pp = dead->next;
            next_destroy = dead->destroy_device;
            if (stats_enabled()) {
                fprintf(stderr,
                        "[wsi_host_present] teardown: presents=%llu bridge=%d\n",
                        (unsigned long long)dead->total_presents,
                        dead->has_dmabuf_bridge ? 1 : 0);
            }
            SwapchainRecord *sc = dead->swapchains;
            while (sc) {
                SwapchainRecord *next = sc->next;
                free(sc);
                sc = next;
            }
            free(dead);
            break;
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&g_mu);
    if (next_destroy) next_destroy(device, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_CreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkSwapchainKHR *pSwapchain) {
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(device);
    PFN_vkCreateSwapchainKHR next_fn = ds ? ds->create_swapchain : NULL;
    pthread_mutex_unlock(&g_mu);
    if (!next_fn) return VK_ERROR_EXTENSION_NOT_PRESENT;

    VkResult res = next_fn(device, pCreateInfo, pAllocator, pSwapchain);
    if (res != VK_SUCCESS || !pSwapchain || *pSwapchain == VK_NULL_HANDLE) {
        return res;
    }

    SwapchainRecord *rec = (SwapchainRecord *)calloc(1, sizeof(*rec));
    if (rec) {
        rec->swapchain = *pSwapchain;
        rec->width = pCreateInfo->imageExtent.width;
        rec->height = pCreateInfo->imageExtent.height;
        rec->format = pCreateInfo->imageFormat;
        rec->image_count = pCreateInfo->minImageCount;
        pthread_mutex_lock(&g_mu);
        ds = find_device_locked(device);
        if (ds) {
            rec->next = ds->swapchains;
            ds->swapchains = rec;
        } else {
            free(rec);
        }
        pthread_mutex_unlock(&g_mu);
    }
    return res;
}

static VKAPI_ATTR void VKAPI_CALL hp_DestroySwapchainKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    const VkAllocationCallbacks *pAllocator) {
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(device);
    PFN_vkDestroySwapchainKHR next_fn = ds ? ds->destroy_swapchain : NULL;
    if (ds && swapchain != VK_NULL_HANDLE) {
        SwapchainRecord **pp = &ds->swapchains;
        while (*pp) {
            if ((*pp)->swapchain == swapchain) {
                SwapchainRecord *dead = *pp;
                *pp = dead->next;
                free(dead);
                break;
            }
            pp = &(*pp)->next;
        }
    }
    pthread_mutex_unlock(&g_mu);
    if (next_fn) next_fn(device, swapchain, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_GetSwapchainImagesKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    uint32_t *pSwapchainImageCount,
    VkImage *pSwapchainImages) {
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(device);
    PFN_vkGetSwapchainImagesKHR next_fn = ds ? ds->get_swapchain_images : NULL;
    pthread_mutex_unlock(&g_mu);
    if (!next_fn) return VK_ERROR_EXTENSION_NOT_PRESENT;

    VkResult res = next_fn(device, swapchain, pSwapchainImageCount, pSwapchainImages);
    if (res == VK_SUCCESS && pSwapchainImageCount) {
        pthread_mutex_lock(&g_mu);
        ds = find_device_locked(device);
        if (ds) {
            SwapchainRecord *rec = find_swapchain_locked(ds, swapchain);
            if (rec) rec->image_count = *pSwapchainImageCount;
        }
        pthread_mutex_unlock(&g_mu);
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_QueuePresentKHR(
    VkQueue queue,
    const VkPresentInfoKHR *pPresentInfo) {
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(queue);
    PFN_vkQueuePresentKHR next_fn = ds ? ds->queue_present : NULL;
    if (ds && pPresentInfo) {
        ds->total_presents += pPresentInfo->swapchainCount;
        for (uint32_t i = 0; i < pPresentInfo->swapchainCount; ++i) {
            SwapchainRecord *rec = find_swapchain_locked(ds, pPresentInfo->pSwapchains[i]);
            if (rec) rec->present_count++;
        }
    }
    pthread_mutex_unlock(&g_mu);
    if (!next_fn) return VK_ERROR_EXTENSION_NOT_PRESENT;
    return next_fn(queue, pPresentInfo);
}

LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(
    VkDevice device,
    const char *pName) {
    if (!pName) return NULL;
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0)
        return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
    if (strcmp(pName, "vkDestroyDevice") == 0)
        return (PFN_vkVoidFunction)hp_DestroyDevice;
    if (strcmp(pName, "vkCreateSwapchainKHR") == 0)
        return (PFN_vkVoidFunction)hp_CreateSwapchainKHR;
    if (strcmp(pName, "vkDestroySwapchainKHR") == 0)
        return (PFN_vkVoidFunction)hp_DestroySwapchainKHR;
    if (strcmp(pName, "vkGetSwapchainImagesKHR") == 0)
        return (PFN_vkVoidFunction)hp_GetSwapchainImagesKHR;
    if (strcmp(pName, "vkQueuePresentKHR") == 0)
        return (PFN_vkVoidFunction)hp_QueuePresentKHR;

    if (device == VK_NULL_HANDLE) return NULL;
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(device);
    PFN_vkGetDeviceProcAddr next_gdpa = ds ? ds->next_gdpa : NULL;
    pthread_mutex_unlock(&g_mu);
    return next_gdpa ? next_gdpa(device, pName) : NULL;
}

LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(
    VkInstance instance,
    const char *pName) {
    if (!pName) return NULL;
    if (strcmp(pName, "vkGetInstanceProcAddr") == 0)
        return (PFN_vkVoidFunction)vkGetInstanceProcAddr;
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0)
        return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
    if (strcmp(pName, "vkCreateInstance") == 0)
        return (PFN_vkVoidFunction)hp_CreateInstance;
    if (strcmp(pName, "vkDestroyInstance") == 0)
        return (PFN_vkVoidFunction)hp_DestroyInstance;
    if (strcmp(pName, "vkCreateDevice") == 0)
        return (PFN_vkVoidFunction)hp_CreateDevice;

    if (instance == VK_NULL_HANDLE) return NULL;
    pthread_mutex_lock(&g_mu);
    InstanceState *st = find_instance_locked(instance);
    PFN_vkGetInstanceProcAddr next_gipa = st ? st->next_gipa : NULL;
    pthread_mutex_unlock(&g_mu);
    return next_gipa ? next_gipa(instance, pName) : NULL;
}

LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(
    VkNegotiateLayerInterface *pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion > 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
    }
    pVersionStruct->pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr = vkGetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}
