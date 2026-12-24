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
 * VK_LAYER_PANTHOR_wsi_host_present (v156 P6.1 — Real Host Swapchain Substitution)
 *
 * Vulkan layer for headed WSI sessions (X11 XCB/Xlib, Wayland, DXVK) running on
 * PanVK or Mali DDK through libpanthor_emu.so.
 *
 * Modes:
 *   - VULKEND_WSI_HOST_PRESENT=1 (active):
 *     * Captures native window handles in vkCreate{Xcb,Xlib,Wayland}SurfaceKHR
 *       while forwarding surface queries to PanVK.
 *     * In vkCreateSwapchainKHR, creates a real host VkSwapchainKHR inside
 *       vulkend's existing host VkDevice + VkQueue via nterp_csf_bridge_host_present_*,
 *       allocates N normal offscreen PanVK VkImages (dedicated memory, zero PRIME
 *       DMA-BUF), and maps each image index to its guest GPU VA via
 *       panthor_emu_get_last_vm_bind_va().
 *     * Intercepts vkGetSwapchainImagesKHR, vkAcquireNextImageKHR/2KHR,
 *       vkQueuePresentKHR, and vkDestroySwapchainKHR so vulkend presents directly
 *       from its OPTIMAL/DCC resident color RT into the host swapchain image in
 *       the same GFX command buffer.
 *   - Default / headless / Lavapipe / unavailable bridge:
 *     * Seamless passthrough to the next layer/ICD.
 */

/* Headerless ABI-compatible WSI surface create infos (match Vulkan 1.3 spec). */
typedef struct HpXcbSurfaceCreateInfoKHR {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    void *connection;
    uint32_t window;
} HpXcbSurfaceCreateInfoKHR;

typedef struct HpXlibSurfaceCreateInfoKHR {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    void *dpy;
    unsigned long window;
} HpXlibSurfaceCreateInfoKHR;

typedef struct HpWaylandSurfaceCreateInfoKHR {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    void *display;
    void *surface;
} HpWaylandSurfaceCreateInfoKHR;

typedef VkResult(VKAPI_PTR *PFN_hpCreateXcbSurfaceKHR)(
    VkInstance, const HpXcbSurfaceCreateInfoKHR *, const VkAllocationCallbacks *, VkSurfaceKHR *);
typedef VkResult(VKAPI_PTR *PFN_hpCreateXlibSurfaceKHR)(
    VkInstance, const HpXlibSurfaceCreateInfoKHR *, const VkAllocationCallbacks *, VkSurfaceKHR *);
typedef VkResult(VKAPI_PTR *PFN_hpCreateWaylandSurfaceKHR)(
    VkInstance, const HpWaylandSurfaceCreateInfoKHR *, const VkAllocationCallbacks *, VkSurfaceKHR *);

/* Must match nterp_csf_bridge.h and panthor_emu_kernel_bridge.c. */
typedef int (*pfn_export_wsi_dmabuf_t)(uint64_t guest_va, int *out_dmabuf_fd,
                                       int *out_sync_fd, uint64_t *out_modifier,
                                       uint32_t *out_stride);
typedef uint64_t (*pfn_hp_create_t)(uint32_t kind, uint32_t width, uint32_t height,
                                    uint32_t vk_format, uint32_t present_mode,
                                    uint32_t min_image_count,
                                    void *native_display, uint64_t native_window,
                                    uint32_t *out_image_count);
typedef int (*pfn_hp_register_image_t)(uint64_t swapchain_handle, uint32_t img_idx,
                                       uint64_t guest_va, uint32_t width,
                                       uint32_t height, uint32_t vk_format);
typedef int (*pfn_hp_acquire_t)(uint64_t swapchain_handle, uint64_t timeout_ns,
                                uint32_t *out_host_idx);
typedef int (*pfn_hp_submit_t)(uint64_t swapchain_handle, uint32_t guest_img_idx);
typedef void (*pfn_hp_destroy_t)(uint64_t swapchain_handle);
typedef uint64_t (*pfn_get_last_vm_bind_va_t)(void);
typedef int (*pfn_drain_csf_cpu_t)(uint64_t timeout_ns);

#define HP_SURFACE_NONE    0u
#define HP_SURFACE_XCB     1u
#define HP_SURFACE_XLIB    2u
#define HP_SURFACE_WAYLAND 3u
#define HP_MAX_SWAPCHAIN_IMAGES 8u

typedef struct SurfaceRecord {
    VkSurfaceKHR surface;
    uint32_t kind;
    void *native_display;
    uint64_t native_window;
    struct SurfaceRecord *next;
} SurfaceRecord;

typedef struct InstanceState {
    VkInstance instance;
    PFN_vkGetInstanceProcAddr next_gipa;
    PFN_vkDestroyInstance destroy_instance;
    PFN_hpCreateXcbSurfaceKHR create_xcb_surface;
    PFN_hpCreateXlibSurfaceKHR create_xlib_surface;
    PFN_hpCreateWaylandSurfaceKHR create_wayland_surface;
    PFN_vkDestroySurfaceKHR destroy_surface;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props;
    SurfaceRecord *surfaces;
    struct InstanceState *next;
} InstanceState;

typedef struct SwapchainRecord {
    VkSwapchainKHR swapchain;
    uint32_t width;
    uint32_t height;
    VkFormat format;
    uint32_t image_count;
    uint64_t present_count;
    bool is_host_present;
    uint64_t host_handle;
    uint32_t acquire_cursor;
    VkImage guest_images[HP_MAX_SWAPCHAIN_IMAGES];
    VkDeviceMemory guest_mems[HP_MAX_SWAPCHAIN_IMAGES];
    uint64_t guest_vas[HP_MAX_SWAPCHAIN_IMAGES];
    struct SwapchainRecord *next;
} SwapchainRecord;

typedef struct DeviceState {
    VkDevice device;
    VkPhysicalDevice physical_device;
    InstanceState *inst;
    PFN_vkGetDeviceProcAddr next_gdpa;
    PFN_vkDestroyDevice destroy_device;
    PFN_vkGetDeviceQueue get_device_queue;
    PFN_vkGetDeviceQueue2 get_device_queue2;
    PFN_vkQueueSubmit queue_submit;
    PFN_vkCreateImage create_image;
    PFN_vkDestroyImage destroy_image;
    PFN_vkGetImageMemoryRequirements get_img_mem_reqs;
    PFN_vkAllocateMemory alloc_mem;
    PFN_vkFreeMemory free_mem;
    PFN_vkBindImageMemory bind_img_mem;
    PFN_vkCreateSwapchainKHR create_swapchain;
    PFN_vkDestroySwapchainKHR destroy_swapchain;
    PFN_vkGetSwapchainImagesKHR get_swapchain_images;
    PFN_vkAcquireNextImageKHR acquire_next_image;
    PFN_vkAcquireNextImage2KHR acquire_next_image2;
    PFN_vkQueuePresentKHR queue_present;
    VkQueue default_queue;
    SwapchainRecord *swapchains;
    uint64_t total_presents;
    uint64_t host_presents;
    uint64_t bridge_probes;
    bool has_dmabuf_bridge;
    struct DeviceState *next;
} DeviceState;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static InstanceState *g_instances = NULL;
static DeviceState *g_devices = NULL;

static bool g_probed_bridge = false;
static pfn_export_wsi_dmabuf_t g_export_dmabuf_fn = NULL;
static pfn_hp_create_t g_hp_create_fn = NULL;
static pfn_hp_register_image_t g_hp_register_image_fn = NULL;
static pfn_hp_acquire_t g_hp_acquire_fn = NULL;
static pfn_hp_submit_t g_hp_submit_fn = NULL;
static pfn_hp_destroy_t g_hp_destroy_fn = NULL;
static pfn_get_last_vm_bind_va_t g_get_last_vm_bind_va_fn = NULL;
static pfn_drain_csf_cpu_t g_drain_csf_cpu_fn = NULL;

static void *dispatch_key(const void *obj) {
    return *(void *const *)obj;
}

static bool host_present_env_enabled(void) {
    const char *e = getenv("VULKEND_WSI_HOST_PRESENT");
    return e && e[0] != '\0' && strcmp(e, "0") != 0;
}

static bool host_present_drain_csf_enabled(void) {
    const char *e = getenv("VULKEND_HOST_PRESENT_DRAIN_CSF");
    return !e || e[0] == '\0' || strcmp(e, "0") != 0;
}

static bool stats_enabled(void) {
    const char *e = getenv("VULKEND_WSI_LAYER_STATS");
    return e && e[0] != '\0' && strcmp(e, "0") != 0;
}

static void wsi_layer_atexit_stats(void) {
    pthread_mutex_lock(&g_mu);
    for (DeviceState *d = g_devices; d; d = d->next) {
        fprintf(stderr,
                "[wsi_host_present] atexit: presents=%llu host_presents=%llu bridge=%d\n",
                (unsigned long long)d->total_presents,
                (unsigned long long)d->host_presents,
                d->has_dmabuf_bridge ? 1 : 0);
    }
    pthread_mutex_unlock(&g_mu);
}

static void probe_bridge_symbols_locked(void) {
    if (g_probed_bridge) return;
    g_probed_bridge = true;
    g_export_dmabuf_fn = (pfn_export_wsi_dmabuf_t)dlsym(
        RTLD_DEFAULT, "nterp_csf_bridge_export_wsi_dmabuf");
    g_hp_create_fn = (pfn_hp_create_t)dlsym(
        RTLD_DEFAULT, "nterp_csf_bridge_host_present_create");
    g_hp_register_image_fn = (pfn_hp_register_image_t)dlsym(
        RTLD_DEFAULT, "nterp_csf_bridge_host_present_register_image");
    g_hp_acquire_fn = (pfn_hp_acquire_t)dlsym(
        RTLD_DEFAULT, "nterp_csf_bridge_host_present_acquire");
    g_hp_submit_fn = (pfn_hp_submit_t)dlsym(
        RTLD_DEFAULT, "nterp_csf_bridge_host_present_submit");
    g_hp_destroy_fn = (pfn_hp_destroy_t)dlsym(
        RTLD_DEFAULT, "nterp_csf_bridge_host_present_destroy");
    g_get_last_vm_bind_va_fn = (pfn_get_last_vm_bind_va_t)dlsym(
        RTLD_DEFAULT, "panthor_emu_get_last_vm_bind_va");
    g_drain_csf_cpu_fn = (pfn_drain_csf_cpu_t)dlsym(
        RTLD_DEFAULT, "panthor_emu_drain_csf_cpu");
}

static bool has_host_present_bridge_locked(void) {
    probe_bridge_symbols_locked();
    return g_hp_create_fn && g_hp_register_image_fn && g_hp_acquire_fn &&
           g_hp_submit_fn && g_hp_destroy_fn;
}

static InstanceState *find_instance_locked(VkInstance inst) {
    if (inst == VK_NULL_HANDLE) return NULL;
    void *key = dispatch_key(inst);
    for (InstanceState *s = g_instances; s; s = s->next) {
        if (dispatch_key(s->instance) == key) return s;
    }
    return NULL;
}

static InstanceState *find_instance_by_phys_dev_locked(VkPhysicalDevice pd) {
    if (pd == VK_NULL_HANDLE) return g_instances;
    void *key = dispatch_key(pd);
    for (InstanceState *s = g_instances; s; s = s->next) {
        if (dispatch_key(s->instance) == key) return s;
    }
    return g_instances;
}

static DeviceState *find_device_locked(void *dispatchable_obj) {
    if (!dispatchable_obj) return NULL;
    void *key = dispatch_key(dispatchable_obj);
    for (DeviceState *s = g_devices; s; s = s->next) {
        if (dispatch_key(s->device) == key) return s;
    }
    return NULL;
}

static SurfaceRecord *find_surface_locked(VkSurfaceKHR surf) {
    if (surf == VK_NULL_HANDLE) return NULL;
    for (InstanceState *inst = g_instances; inst; inst = inst->next) {
        for (SurfaceRecord *sr = inst->surfaces; sr; sr = sr->next) {
            if (sr->surface == surf) return sr;
        }
    }
    return NULL;
}

static SwapchainRecord *find_swapchain_locked(DeviceState *ds, VkSwapchainKHR sc) {
    if (!ds || sc == VK_NULL_HANDLE) return NULL;
    for (SwapchainRecord *r = ds->swapchains; r; r = r->next) {
        if (r->swapchain == sc) return r;
    }
    return NULL;
}

static VkResult map_bridge_rc(int rc) {
    if (rc == 0) return VK_SUCCESS;
    if (rc == 1) return VK_SUBOPTIMAL_KHR;
    if (rc == -2) return VK_ERROR_OUT_OF_DATE_KHR;
    return VK_ERROR_SURFACE_LOST_KHR;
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

static void record_surface(VkInstance instance, VkSurfaceKHR surface,
                           uint32_t kind, void *native_display, uint64_t native_window) {
    if (surface == VK_NULL_HANDLE) return;
    SurfaceRecord *sr = (SurfaceRecord *)calloc(1, sizeof(*sr));
    if (!sr) return;
    sr->surface = surface;
    sr->kind = kind;
    sr->native_display = native_display;
    sr->native_window = native_window;
    pthread_mutex_lock(&g_mu);
    InstanceState *st = find_instance_locked(instance);
    if (st) {
        sr->next = st->surfaces;
        st->surfaces = sr;
    } else {
        free(sr);
    }
    pthread_mutex_unlock(&g_mu);
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_CreateXcbSurfaceKHR(
    VkInstance instance,
    const HpXcbSurfaceCreateInfoKHR *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkSurfaceKHR *pSurface) {
    pthread_mutex_lock(&g_mu);
    InstanceState *st = find_instance_locked(instance);
    PFN_hpCreateXcbSurfaceKHR next_fn = st ? st->create_xcb_surface : NULL;
    pthread_mutex_unlock(&g_mu);
    if (!next_fn) return VK_ERROR_EXTENSION_NOT_PRESENT;
    VkResult res = next_fn(instance, pCreateInfo, pAllocator, pSurface);
    if (res == VK_SUCCESS && pCreateInfo && pSurface) {
        record_surface(instance, *pSurface, HP_SURFACE_XCB,
                       pCreateInfo->connection, (uint64_t)pCreateInfo->window);
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_CreateXlibSurfaceKHR(
    VkInstance instance,
    const HpXlibSurfaceCreateInfoKHR *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkSurfaceKHR *pSurface) {
    pthread_mutex_lock(&g_mu);
    InstanceState *st = find_instance_locked(instance);
    PFN_hpCreateXlibSurfaceKHR next_fn = st ? st->create_xlib_surface : NULL;
    pthread_mutex_unlock(&g_mu);
    if (!next_fn) return VK_ERROR_EXTENSION_NOT_PRESENT;
    VkResult res = next_fn(instance, pCreateInfo, pAllocator, pSurface);
    if (res == VK_SUCCESS && pCreateInfo && pSurface) {
        record_surface(instance, *pSurface, HP_SURFACE_XLIB,
                       pCreateInfo->dpy, (uint64_t)pCreateInfo->window);
    }
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_CreateWaylandSurfaceKHR(
    VkInstance instance,
    const HpWaylandSurfaceCreateInfoKHR *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkSurfaceKHR *pSurface) {
    pthread_mutex_lock(&g_mu);
    InstanceState *st = find_instance_locked(instance);
    PFN_hpCreateWaylandSurfaceKHR next_fn = st ? st->create_wayland_surface : NULL;
    pthread_mutex_unlock(&g_mu);
    if (!next_fn) return VK_ERROR_EXTENSION_NOT_PRESENT;
    VkResult res = next_fn(instance, pCreateInfo, pAllocator, pSurface);
    if (res == VK_SUCCESS && pCreateInfo && pSurface) {
        record_surface(instance, *pSurface, HP_SURFACE_WAYLAND,
                       pCreateInfo->display, (uint64_t)(uintptr_t)pCreateInfo->surface);
    }
    return res;
}

static VKAPI_ATTR void VKAPI_CALL hp_DestroySurfaceKHR(
    VkInstance instance,
    VkSurfaceKHR surface,
    const VkAllocationCallbacks *pAllocator) {
    PFN_vkDestroySurfaceKHR next_fn = NULL;
    pthread_mutex_lock(&g_mu);
    InstanceState *st = find_instance_locked(instance);
    if (st) {
        next_fn = st->destroy_surface;
        SurfaceRecord **pp = &st->surfaces;
        while (*pp) {
            if ((*pp)->surface == surface) {
                SurfaceRecord *dead = *pp;
                *pp = dead->next;
                free(dead);
                break;
            }
            pp = &(*pp)->next;
        }
    }
    pthread_mutex_unlock(&g_mu);
    if (next_fn) next_fn(instance, surface, pAllocator);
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
    st->create_xcb_surface =
        (PFN_hpCreateXcbSurfaceKHR)next_gipa(*pInstance, "vkCreateXcbSurfaceKHR");
    st->create_xlib_surface =
        (PFN_hpCreateXlibSurfaceKHR)next_gipa(*pInstance, "vkCreateXlibSurfaceKHR");
    st->create_wayland_surface =
        (PFN_hpCreateWaylandSurfaceKHR)next_gipa(*pInstance, "vkCreateWaylandSurfaceKHR");
    st->destroy_surface =
        (PFN_vkDestroySurfaceKHR)next_gipa(*pInstance, "vkDestroySurfaceKHR");
    st->get_mem_props =
        (PFN_vkGetPhysicalDeviceMemoryProperties)next_gipa(*pInstance, "vkGetPhysicalDeviceMemoryProperties");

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
            SurfaceRecord *sr = dead->surfaces;
            while (sr) {
                SurfaceRecord *nxt = sr->next;
                free(sr);
                sr = nxt;
            }
            free(dead);
            break;
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&g_mu);
    if (next_destroy) next_destroy(instance, pAllocator);
}

static VKAPI_ATTR void VKAPI_CALL hp_GetDeviceQueue(
    VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue *pQueue) {
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(device);
    PFN_vkGetDeviceQueue next_fn = ds ? ds->get_device_queue : NULL;
    pthread_mutex_unlock(&g_mu);
    if (next_fn) next_fn(device, queueFamilyIndex, queueIndex, pQueue);
    if (pQueue && *pQueue != VK_NULL_HANDLE) {
        pthread_mutex_lock(&g_mu);
        ds = find_device_locked(device);
        if (ds && ds->default_queue == VK_NULL_HANDLE) ds->default_queue = *pQueue;
        pthread_mutex_unlock(&g_mu);
    }
}

static VKAPI_ATTR void VKAPI_CALL hp_GetDeviceQueue2(
    VkDevice device, const VkDeviceQueueInfo2 *pQueueInfo, VkQueue *pQueue) {
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(device);
    PFN_vkGetDeviceQueue2 next_fn = ds ? ds->get_device_queue2 : NULL;
    pthread_mutex_unlock(&g_mu);
    if (next_fn) next_fn(device, pQueueInfo, pQueue);
    if (pQueue && *pQueue != VK_NULL_HANDLE) {
        pthread_mutex_lock(&g_mu);
        ds = find_device_locked(device);
        if (ds && ds->default_queue == VK_NULL_HANDLE) ds->default_queue = *pQueue;
        pthread_mutex_unlock(&g_mu);
    }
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
    ds->physical_device = physicalDevice;
    ds->next_gdpa = next_gdpa;
    ds->destroy_device = (PFN_vkDestroyDevice)next_gdpa(*pDevice, "vkDestroyDevice");
    ds->get_device_queue = (PFN_vkGetDeviceQueue)next_gdpa(*pDevice, "vkGetDeviceQueue");
    ds->get_device_queue2 = (PFN_vkGetDeviceQueue2)next_gdpa(*pDevice, "vkGetDeviceQueue2");
    ds->queue_submit = (PFN_vkQueueSubmit)next_gdpa(*pDevice, "vkQueueSubmit");
    ds->create_image = (PFN_vkCreateImage)next_gdpa(*pDevice, "vkCreateImage");
    ds->destroy_image = (PFN_vkDestroyImage)next_gdpa(*pDevice, "vkDestroyImage");
    ds->get_img_mem_reqs = (PFN_vkGetImageMemoryRequirements)next_gdpa(*pDevice, "vkGetImageMemoryRequirements");
    ds->alloc_mem = (PFN_vkAllocateMemory)next_gdpa(*pDevice, "vkAllocateMemory");
    ds->free_mem = (PFN_vkFreeMemory)next_gdpa(*pDevice, "vkFreeMemory");
    ds->bind_img_mem = (PFN_vkBindImageMemory)next_gdpa(*pDevice, "vkBindImageMemory");
    ds->create_swapchain = (PFN_vkCreateSwapchainKHR)next_gdpa(*pDevice, "vkCreateSwapchainKHR");
    ds->destroy_swapchain = (PFN_vkDestroySwapchainKHR)next_gdpa(*pDevice, "vkDestroySwapchainKHR");
    ds->get_swapchain_images = (PFN_vkGetSwapchainImagesKHR)next_gdpa(*pDevice, "vkGetSwapchainImagesKHR");
    ds->acquire_next_image = (PFN_vkAcquireNextImageKHR)next_gdpa(*pDevice, "vkAcquireNextImageKHR");
    ds->acquire_next_image2 = (PFN_vkAcquireNextImage2KHR)next_gdpa(*pDevice, "vkAcquireNextImage2KHR");
    ds->queue_present = (PFN_vkQueuePresentKHR)next_gdpa(*pDevice, "vkQueuePresentKHR");

    pthread_mutex_lock(&g_mu);
    ds->inst = find_instance_by_phys_dev_locked(physicalDevice);
    probe_bridge_symbols_locked();
    ds->has_dmabuf_bridge = (g_export_dmabuf_fn != NULL);
    static bool registered_atexit = false;
    if (!registered_atexit && stats_enabled()) {
        registered_atexit = true;
        atexit(wsi_layer_atexit_stats);
    }
    ds->next = g_devices;
    g_devices = ds;
    pthread_mutex_unlock(&g_mu);
    return VK_SUCCESS;
}

static void free_host_present_swapchain_resources(DeviceState *ds, SwapchainRecord *rec) {
    if (!rec || !rec->is_host_present) return;
    if (rec->host_handle != 0 && g_hp_destroy_fn) {
        g_hp_destroy_fn(rec->host_handle);
        rec->host_handle = 0;
    }
    if (ds) {
        for (uint32_t i = 0; i < rec->image_count && i < HP_MAX_SWAPCHAIN_IMAGES; ++i) {
            if (rec->guest_images[i] != VK_NULL_HANDLE && ds->destroy_image) {
                ds->destroy_image(ds->device, rec->guest_images[i], NULL);
                rec->guest_images[i] = VK_NULL_HANDLE;
            }
            if (rec->guest_mems[i] != VK_NULL_HANDLE && ds->free_mem) {
                ds->free_mem(ds->device, rec->guest_mems[i], NULL);
                rec->guest_mems[i] = VK_NULL_HANDLE;
            }
        }
    }
}

static VKAPI_ATTR void VKAPI_CALL hp_DestroyDevice(
    VkDevice device,
    const VkAllocationCallbacks *pAllocator) {
    if (device == VK_NULL_HANDLE) return;
    DeviceState *dead = NULL;
    pthread_mutex_lock(&g_mu);
    void *key = dispatch_key(device);
    DeviceState **pp = &g_devices;
    while (*pp) {
        if (dispatch_key((*pp)->device) == key) {
            dead = *pp;
            *pp = dead->next;
            break;
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&g_mu);

    if (dead) {
        if (stats_enabled()) {
            fprintf(stderr,
                    "[wsi_host_present] device destroyed: presents=%llu host_presents=%llu bridge=%d\n",
                    (unsigned long long)dead->total_presents,
                    (unsigned long long)dead->host_presents,
                    dead->has_dmabuf_bridge ? 1 : 0);
        }
        SwapchainRecord *sc = dead->swapchains;
        while (sc) {
            SwapchainRecord *nxt = sc->next;
            free_host_present_swapchain_resources(dead, sc);
            free(sc);
            sc = nxt;
        }
        PFN_vkDestroyDevice next_destroy = dead->destroy_device;
        free(dead);
        if (next_destroy) next_destroy(device, pAllocator);
    }
}

static uint32_t find_device_local_mem_type(DeviceState *ds, uint32_t type_bits) {
    if (!ds || !ds->inst || !ds->inst->get_mem_props || ds->physical_device == VK_NULL_HANDLE) {
        for (uint32_t i = 0; i < 32u; ++i) {
            if (type_bits & (1u << i)) return i;
        }
        return UINT32_MAX;
    }
    VkPhysicalDeviceMemoryProperties mp;
    memset(&mp, 0, sizeof(mp));
    ds->inst->get_mem_props(ds->physical_device, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            return i;
        }
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if (type_bits & (1u << i)) return i;
    }
    return UINT32_MAX;
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_CreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkSwapchainKHR *pSwapchain) {
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(device);
    PFN_vkCreateSwapchainKHR next_fn = ds ? ds->create_swapchain : NULL;
    bool try_hp = false;
    uint32_t surf_kind = HP_SURFACE_NONE;
    void *surf_disp = NULL;
    uint64_t surf_win = 0;
    if (ds && pCreateInfo && host_present_env_enabled() && has_host_present_bridge_locked() &&
        ds->create_image && ds->destroy_image && ds->get_img_mem_reqs &&
        ds->alloc_mem && ds->free_mem && ds->bind_img_mem) {
        SurfaceRecord *sr = find_surface_locked(pCreateInfo->surface);
        if (sr && sr->kind != HP_SURFACE_NONE && sr->native_display && sr->native_window != 0) {
            try_hp = true;
            surf_kind = sr->kind;
            surf_disp = sr->native_display;
            surf_win = sr->native_window;
        }
    }
    pthread_mutex_unlock(&g_mu);

    if (try_hp) {
        uint32_t host_img_count = 0;
        uint64_t host_handle = g_hp_create_fn(
            surf_kind,
            pCreateInfo->imageExtent.width,
            pCreateInfo->imageExtent.height,
            (uint32_t)pCreateInfo->imageFormat,
            (uint32_t)pCreateInfo->presentMode,
            pCreateInfo->minImageCount,
            surf_disp,
            surf_win,
            &host_img_count);
        if (host_handle != 0) {
            uint32_t n_imgs = pCreateInfo->minImageCount;
            if (host_img_count > n_imgs) n_imgs = host_img_count;
            if (n_imgs < 2u) n_imgs = 2u;
            if (n_imgs > HP_MAX_SWAPCHAIN_IMAGES) n_imgs = HP_MAX_SWAPCHAIN_IMAGES;

            SwapchainRecord *rec = (SwapchainRecord *)calloc(1, sizeof(*rec));
            if (rec) {
                rec->swapchain = (VkSwapchainKHR)(uintptr_t)rec;
                rec->width = pCreateInfo->imageExtent.width;
                rec->height = pCreateInfo->imageExtent.height;
                rec->format = pCreateInfo->imageFormat;
                rec->image_count = n_imgs;
                rec->is_host_present = true;
                rec->host_handle = host_handle;

                bool alloc_ok = true;
                for (uint32_t i = 0; i < n_imgs; ++i) {
                    VkImageCreateInfo ici;
                    memset(&ici, 0, sizeof(ici));
                    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                    ici.imageType = VK_IMAGE_TYPE_2D;
                    ici.format = pCreateInfo->imageFormat;
                    ici.extent.width = pCreateInfo->imageExtent.width;
                    ici.extent.height = pCreateInfo->imageExtent.height;
                    ici.extent.depth = 1u;
                    ici.mipLevels = 1u;
                    ici.arrayLayers = pCreateInfo->imageArrayLayers ? pCreateInfo->imageArrayLayers : 1u;
                    ici.samples = VK_SAMPLE_COUNT_1_BIT;
                    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
                    ici.usage = pCreateInfo->imageUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    if (ds->create_image(device, &ici, NULL, &rec->guest_images[i]) != VK_SUCCESS) {
                        alloc_ok = false;
                        break;
                    }
                    VkMemoryRequirements req;
                    memset(&req, 0, sizeof(req));
                    ds->get_img_mem_reqs(device, rec->guest_images[i], &req);
                    uint32_t mt = find_device_local_mem_type(ds, req.memoryTypeBits);
                    if (mt == UINT32_MAX) {
                        alloc_ok = false;
                        break;
                    }
                    VkMemoryDedicatedAllocateInfo ded;
                    memset(&ded, 0, sizeof(ded));
                    ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
                    ded.image = rec->guest_images[i];

                    VkMemoryAllocateInfo mai;
                    memset(&mai, 0, sizeof(mai));
                    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    mai.pNext = &ded;
                    mai.allocationSize = req.size;
                    mai.memoryTypeIndex = mt;
                    if (ds->alloc_mem(device, &mai, NULL, &rec->guest_mems[i]) != VK_SUCCESS) {
                        alloc_ok = false;
                        break;
                    }
                    if (ds->bind_img_mem(device, rec->guest_images[i], rec->guest_mems[i], 0) != VK_SUCCESS) {
                        alloc_ok = false;
                        break;
                    }
                    uint64_t gva = g_get_last_vm_bind_va_fn ? g_get_last_vm_bind_va_fn() : 0ULL;
                    rec->guest_vas[i] = gva;
                    g_hp_register_image_fn(host_handle, i, gva,
                                           rec->width, rec->height, (uint32_t)rec->format);
                }

                if (alloc_ok) {
                    pthread_mutex_lock(&g_mu);
                    ds = find_device_locked(device);
                    if (ds) {
                        rec->next = ds->swapchains;
                        ds->swapchains = rec;
                    }
                    pthread_mutex_unlock(&g_mu);
                    *pSwapchain = rec->swapchain;
                    if (stats_enabled()) {
                        fprintf(stderr,
                                "[wsi_host_present] P6.1 host swapchain active: %ux%u fmt=%d imgs=%u handle=%llu\n",
                                rec->width, rec->height, (int)rec->format, rec->image_count,
                                (unsigned long long)host_handle);
                    }
                    return VK_SUCCESS;
                }
                free_host_present_swapchain_resources(ds, rec);
                free(rec);
            } else {
                g_hp_destroy_fn(host_handle);
            }
        }
    }

    /* Passthrough fallback */
    if (!next_fn) return VK_ERROR_EXTENSION_NOT_PRESENT;
    VkResult res = next_fn(device, pCreateInfo, pAllocator, pSwapchain);
    if (res == VK_SUCCESS && pCreateInfo && pSwapchain && *pSwapchain != VK_NULL_HANDLE) {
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
    }
    return res;
}

static VKAPI_ATTR void VKAPI_CALL hp_DestroySwapchainKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    const VkAllocationCallbacks *pAllocator) {
    SwapchainRecord *dead = NULL;
    DeviceState *ds = NULL;
    PFN_vkDestroySwapchainKHR next_fn = NULL;
    pthread_mutex_lock(&g_mu);
    ds = find_device_locked(device);
    next_fn = ds ? ds->destroy_swapchain : NULL;
    if (ds && swapchain != VK_NULL_HANDLE) {
        SwapchainRecord **pp = &ds->swapchains;
        while (*pp) {
            if ((*pp)->swapchain == swapchain) {
                dead = *pp;
                *pp = dead->next;
                break;
            }
            pp = &(*pp)->next;
        }
    }
    pthread_mutex_unlock(&g_mu);

    if (dead && dead->is_host_present) {
        free_host_present_swapchain_resources(ds, dead);
        free(dead);
        return;
    }
    free(dead);
    if (next_fn) next_fn(device, swapchain, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_GetSwapchainImagesKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    uint32_t *pSwapchainImageCount,
    VkImage *pSwapchainImages) {
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(device);
    SwapchainRecord *rec = ds ? find_swapchain_locked(ds, swapchain) : NULL;
    if (rec && rec->is_host_present) {
        if (!pSwapchainImages) {
            if (pSwapchainImageCount) *pSwapchainImageCount = rec->image_count;
            pthread_mutex_unlock(&g_mu);
            return VK_SUCCESS;
        }
        uint32_t cap = pSwapchainImageCount ? *pSwapchainImageCount : 0u;
        uint32_t n = (cap < rec->image_count) ? cap : rec->image_count;
        for (uint32_t i = 0; i < n; ++i) {
            pSwapchainImages[i] = rec->guest_images[i];
        }
        if (pSwapchainImageCount) *pSwapchainImageCount = n;
        VkResult r = (n < rec->image_count) ? VK_INCOMPLETE : VK_SUCCESS;
        pthread_mutex_unlock(&g_mu);
        return r;
    }
    PFN_vkGetSwapchainImagesKHR next_fn = ds ? ds->get_swapchain_images : NULL;
    pthread_mutex_unlock(&g_mu);
    if (!next_fn) return VK_ERROR_EXTENSION_NOT_PRESENT;

    VkResult res = next_fn(device, swapchain, pSwapchainImageCount, pSwapchainImages);
    if (res == VK_SUCCESS && pSwapchainImageCount) {
        pthread_mutex_lock(&g_mu);
        ds = find_device_locked(device);
        if (ds) {
            rec = find_swapchain_locked(ds, swapchain);
            if (rec) rec->image_count = *pSwapchainImageCount;
        }
        pthread_mutex_unlock(&g_mu);
    }
    return res;
}

static VkResult hp_acquire_common(DeviceState *ds, SwapchainRecord *rec,
                                  uint64_t timeout, VkSemaphore semaphore,
                                  VkFence fence, uint32_t *pImageIndex) {
    uint64_t host_handle = rec->host_handle;
    uint32_t img_count = rec->image_count ? rec->image_count : 1u;
    uint32_t guest_idx = rec->acquire_cursor % img_count;
    rec->acquire_cursor = (guest_idx + 1u) % img_count;
    VkQueue q = ds->default_queue;
    PFN_vkQueueSubmit qsub = ds->queue_submit;
    pthread_mutex_unlock(&g_mu);

    uint32_t host_idx = 0;
    int rc = g_hp_acquire_fn(host_handle, timeout, &host_idx);
    VkResult vr = map_bridge_rc(rc);
    if (vr == VK_SUCCESS || vr == VK_SUBOPTIMAL_KHR) {
        if (pImageIndex) *pImageIndex = (host_idx < img_count) ? host_idx : guest_idx;
        if ((semaphore != VK_NULL_HANDLE || fence != VK_NULL_HANDLE) &&
            q != VK_NULL_HANDLE && qsub) {
            VkSubmitInfo si;
            memset(&si, 0, sizeof(si));
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            if (semaphore != VK_NULL_HANDLE) {
                si.signalSemaphoreCount = 1u;
                si.pSignalSemaphores = &semaphore;
            }
            (void)qsub(q, 1u, &si, fence);
        }
    }
    return vr;
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_AcquireNextImageKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    uint64_t timeout,
    VkSemaphore semaphore,
    VkFence fence,
    uint32_t *pImageIndex) {
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(device);
    SwapchainRecord *rec = ds ? find_swapchain_locked(ds, swapchain) : NULL;
    if (rec && rec->is_host_present) {
        return hp_acquire_common(ds, rec, timeout, semaphore, fence, pImageIndex);
    }
    PFN_vkAcquireNextImageKHR next_fn = ds ? ds->acquire_next_image : NULL;
    pthread_mutex_unlock(&g_mu);
    if (!next_fn) return VK_ERROR_EXTENSION_NOT_PRESENT;
    return next_fn(device, swapchain, timeout, semaphore, fence, pImageIndex);
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_AcquireNextImage2KHR(
    VkDevice device,
    const VkAcquireNextImageInfoKHR *pAcquireInfo,
    uint32_t *pImageIndex) {
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(device);
    SwapchainRecord *rec = (ds && pAcquireInfo) ? find_swapchain_locked(ds, pAcquireInfo->swapchain) : NULL;
    if (rec && rec->is_host_present) {
        return hp_acquire_common(ds, rec, pAcquireInfo->timeout,
                                 pAcquireInfo->semaphore, pAcquireInfo->fence, pImageIndex);
    }
    PFN_vkAcquireNextImage2KHR next_fn = ds ? ds->acquire_next_image2 : NULL;
    pthread_mutex_unlock(&g_mu);
    if (!next_fn) return VK_ERROR_EXTENSION_NOT_PRESENT;
    return next_fn(device, pAcquireInfo, pImageIndex);
}

static VKAPI_ATTR VkResult VKAPI_CALL hp_QueuePresentKHR(
    VkQueue queue,
    const VkPresentInfoKHR *pPresentInfo) {
    pthread_mutex_lock(&g_mu);
    DeviceState *ds = find_device_locked(queue);
    if (ds && ds->default_queue == VK_NULL_HANDLE) ds->default_queue = queue;
    PFN_vkQueuePresentKHR next_fn = ds ? ds->queue_present : NULL;
    PFN_vkQueueSubmit qsub = ds ? ds->queue_submit : NULL;

    bool all_host_present = (ds && pPresentInfo && pPresentInfo->swapchainCount > 0u);
    uint64_t handles[8];
    uint32_t indices[8];
    uint32_t sc_cnt = 0;
    if (ds && pPresentInfo) {
        ds->total_presents += pPresentInfo->swapchainCount;
        sc_cnt = pPresentInfo->swapchainCount < 8u ? pPresentInfo->swapchainCount : 8u;
        for (uint32_t i = 0; i < sc_cnt; ++i) {
            SwapchainRecord *rec = find_swapchain_locked(ds, pPresentInfo->pSwapchains[i]);
            if (rec) {
                rec->present_count++;
                if (rec->is_host_present) {
                    handles[i] = rec->host_handle;
                    indices[i] = pPresentInfo->pImageIndices[i];
                } else {
                    all_host_present = false;
                }
            } else {
                all_host_present = false;
            }
        }
        if (all_host_present) ds->host_presents += sc_cnt;
    }
    pthread_mutex_unlock(&g_mu);

    if (all_host_present && sc_cnt > 0u && g_hp_submit_fn) {
        if (pPresentInfo->waitSemaphoreCount > 0u && qsub) {
            VkPipelineStageFlags stages[8];
            uint32_t wcnt = pPresentInfo->waitSemaphoreCount < 8u ? pPresentInfo->waitSemaphoreCount : 8u;
            for (uint32_t i = 0; i < wcnt; ++i) stages[i] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkSubmitInfo si;
            memset(&si, 0, sizeof(si));
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.waitSemaphoreCount = wcnt;
            si.pWaitSemaphores = pPresentInfo->pWaitSemaphores;
            si.pWaitDstStageMask = stages;
            (void)qsub(queue, 1u, &si, VK_NULL_HANDLE);
        }
        /* Drain CPU-side CSF execution for the preceding render submit (without waiting
         * on the host GPU timeline) so Frame N's graphics pass is recorded directly into
         * the acquired host swapchain image before host_present_submit() consumes the slot. */
        if (g_drain_csf_cpu_fn && host_present_drain_csf_enabled()) {
            (void)g_drain_csf_cpu_fn(2000000000ULL);
        }
        VkResult overall = VK_SUCCESS;
        for (uint32_t i = 0; i < sc_cnt; ++i) {
            VkResult r = map_bridge_rc(g_hp_submit_fn(handles[i], indices[i]));
            if (pPresentInfo->pResults) pPresentInfo->pResults[i] = r;
            if (r < 0) overall = r;
            else if (r == VK_SUBOPTIMAL_KHR && overall == VK_SUCCESS) overall = r;
        }
        return overall;
    }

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
    if (strcmp(pName, "vkGetDeviceQueue") == 0)
        return (PFN_vkVoidFunction)hp_GetDeviceQueue;
    if (strcmp(pName, "vkGetDeviceQueue2") == 0)
        return (PFN_vkVoidFunction)hp_GetDeviceQueue2;
    if (strcmp(pName, "vkCreateSwapchainKHR") == 0)
        return (PFN_vkVoidFunction)hp_CreateSwapchainKHR;
    if (strcmp(pName, "vkDestroySwapchainKHR") == 0)
        return (PFN_vkVoidFunction)hp_DestroySwapchainKHR;
    if (strcmp(pName, "vkGetSwapchainImagesKHR") == 0)
        return (PFN_vkVoidFunction)hp_GetSwapchainImagesKHR;
    if (strcmp(pName, "vkAcquireNextImageKHR") == 0)
        return (PFN_vkVoidFunction)hp_AcquireNextImageKHR;
    if (strcmp(pName, "vkAcquireNextImage2KHR") == 0)
        return (PFN_vkVoidFunction)hp_AcquireNextImage2KHR;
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
    if (strcmp(pName, "vkCreateXcbSurfaceKHR") == 0)
        return (PFN_vkVoidFunction)hp_CreateXcbSurfaceKHR;
    if (strcmp(pName, "vkCreateXlibSurfaceKHR") == 0)
        return (PFN_vkVoidFunction)hp_CreateXlibSurfaceKHR;
    if (strcmp(pName, "vkCreateWaylandSurfaceKHR") == 0)
        return (PFN_vkVoidFunction)hp_CreateWaylandSurfaceKHR;
    if (strcmp(pName, "vkDestroySurfaceKHR") == 0)
        return (PFN_vkVoidFunction)hp_DestroySurfaceKHR;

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
