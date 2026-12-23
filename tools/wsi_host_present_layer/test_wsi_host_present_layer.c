#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include "nterp/nterp_csf_bridge.h"

/* Compile-time guard: keeps the layer's dlsym() typedef in lockstep with nterp_csf_bridge.h. */
typedef int (*expected_export_wsi_dmabuf_t)(uint64_t guest_va, int *out_dmabuf_fd,
                                            int *out_sync_fd, uint64_t *out_modifier,
                                            uint32_t *out_stride);
_Static_assert(
    __builtin_types_compatible_p(typeof(&nterp_csf_bridge_export_wsi_dmabuf),
                                 expected_export_wsi_dmabuf_t),
    "nterp_csf_bridge_export_wsi_dmabuf signature drifted from wsi_host_present_layer.c");
typedef uint64_t (*expected_hp_create_t)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                         uint32_t, void *, uint64_t, uint32_t *);
typedef int (*expected_hp_reg_t)(uint64_t, uint32_t, uint64_t, uint32_t, uint32_t, uint32_t);
typedef int (*expected_hp_acq_t)(uint64_t, uint64_t, uint32_t *);
typedef int (*expected_hp_sub_t)(uint64_t, uint32_t);
typedef void (*expected_hp_des_t)(uint64_t);
_Static_assert(__builtin_types_compatible_p(typeof(&nterp_csf_bridge_host_present_create), expected_hp_create_t),
               "nterp_csf_bridge_host_present_create signature drifted");
_Static_assert(__builtin_types_compatible_p(typeof(&nterp_csf_bridge_host_present_register_image), expected_hp_reg_t),
               "nterp_csf_bridge_host_present_register_image signature drifted");
_Static_assert(__builtin_types_compatible_p(typeof(&nterp_csf_bridge_host_present_acquire), expected_hp_acq_t),
               "nterp_csf_bridge_host_present_acquire signature drifted");
_Static_assert(__builtin_types_compatible_p(typeof(&nterp_csf_bridge_host_present_submit), expected_hp_sub_t),
               "nterp_csf_bridge_host_present_submit signature drifted");
_Static_assert(__builtin_types_compatible_p(typeof(&nterp_csf_bridge_host_present_destroy), expected_hp_des_t),
               "nterp_csf_bridge_host_present_destroy signature drifted");

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                         \
        }                                                                     \
    } while (0)

typedef struct FakeObj {
    void *dispatch_table;
} FakeObj;

static int g_fake_presents = 0;

static VKAPI_ATTR VkResult VKAPI_CALL fake_QueuePresentKHR(
    VkQueue queue, const VkPresentInfoKHR *pPresentInfo) {
    (void)queue;
    if (pPresentInfo) g_fake_presents += (int)pPresentInfo->swapchainCount;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL fake_CreateSwapchainKHR(
    VkDevice dev, const VkSwapchainCreateInfoKHR *ci,
    const VkAllocationCallbacks *alloc, VkSwapchainKHR *sc) {
    (void)dev;
    (void)ci;
    (void)alloc;
    *sc = (VkSwapchainKHR)(uintptr_t)0x12345678ULL;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL fake_DestroySwapchainKHR(
    VkDevice dev, VkSwapchainKHR sc, const VkAllocationCallbacks *alloc) {
    (void)dev;
    (void)sc;
    (void)alloc;
}

static VKAPI_ATTR void VKAPI_CALL fake_DestroyDevice(
    VkDevice dev, const VkAllocationCallbacks *alloc) {
    (void)dev;
    (void)alloc;
}

static FakeObj g_fake_device = { &g_fake_device };

static VKAPI_ATTR VkResult VKAPI_CALL fake_CreateDevice(
    VkPhysicalDevice pd, const VkDeviceCreateInfo *ci,
    const VkAllocationCallbacks *alloc, VkDevice *dev) {
    (void)pd;
    (void)ci;
    (void)alloc;
    *dev = (VkDevice)&g_fake_device;
    return VK_SUCCESS;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL fake_gdpa(VkDevice dev, const char *name) {
    (void)dev;
    if (strcmp(name, "vkCreateSwapchainKHR") == 0)
        return (PFN_vkVoidFunction)fake_CreateSwapchainKHR;
    if (strcmp(name, "vkDestroySwapchainKHR") == 0)
        return (PFN_vkVoidFunction)fake_DestroySwapchainKHR;
    if (strcmp(name, "vkQueuePresentKHR") == 0)
        return (PFN_vkVoidFunction)fake_QueuePresentKHR;
    if (strcmp(name, "vkDestroyDevice") == 0)
        return (PFN_vkVoidFunction)fake_DestroyDevice;
    return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL fake_gipa(VkInstance inst, const char *name) {
    (void)inst;
    if (strcmp(name, "vkCreateDevice") == 0)
        return (PFN_vkVoidFunction)fake_CreateDevice;
    return NULL;
}

int main(void) {
    void *lib = dlopen(WSI_HOST_PRESENT_LAYER_SO, RTLD_NOW | RTLD_LOCAL);
    CHECK(lib != NULL, "dlopen libVkLayer_panthor_wsi_host_present.so failed");

    PFN_vkNegotiateLoaderLayerInterfaceVersion neg =
        (PFN_vkNegotiateLoaderLayerInterfaceVersion)dlsym(
            lib, "vkNegotiateLoaderLayerInterfaceVersion");
    CHECK(neg != NULL, "missing vkNegotiateLoaderLayerInterfaceVersion");

    VkNegotiateLayerInterface iface;
    memset(&iface, 0, sizeof(iface));
    iface.sType = LAYER_NEGOTIATE_INTERFACE_STRUCT;
    iface.loaderLayerInterfaceVersion = 2;
    CHECK(neg(&iface) == VK_SUCCESS, "layer negotiation failed");
    CHECK(iface.pfnGetInstanceProcAddr != NULL, "missing pfnGetInstanceProcAddr");
    CHECK(iface.pfnGetDeviceProcAddr != NULL, "missing pfnGetDeviceProcAddr");

    PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)iface.pfnGetInstanceProcAddr(
        VK_NULL_HANDLE, "vkCreateDevice");
    CHECK(create_dev != NULL, "missing vkCreateDevice");

    VkLayerDeviceLink link;
    memset(&link, 0, sizeof(link));
    link.pfnNextGetInstanceProcAddr = fake_gipa;
    link.pfnNextGetDeviceProcAddr = fake_gdpa;

    VkLayerDeviceCreateInfo lci;
    memset(&lci, 0, sizeof(lci));
    lci.sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO;
    lci.function = VK_LAYER_LINK_INFO;
    lci.u.pLayerInfo = &link;

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &lci;

    VkDevice dev = VK_NULL_HANDLE;
    CHECK(create_dev(VK_NULL_HANDLE, &dci, NULL, &dev) == VK_SUCCESS,
          "hp_CreateDevice failed");
    CHECK(dev == (VkDevice)&g_fake_device, "unexpected VkDevice handle");

    PFN_vkCreateSwapchainKHR create_sc =
        (PFN_vkCreateSwapchainKHR)iface.pfnGetDeviceProcAddr(dev, "vkCreateSwapchainKHR");
    PFN_vkDestroySwapchainKHR destroy_sc =
        (PFN_vkDestroySwapchainKHR)iface.pfnGetDeviceProcAddr(dev, "vkDestroySwapchainKHR");
    PFN_vkQueuePresentKHR present_fn =
        (PFN_vkQueuePresentKHR)iface.pfnGetDeviceProcAddr(dev, "vkQueuePresentKHR");
    PFN_vkDestroyDevice destroy_dev =
        (PFN_vkDestroyDevice)iface.pfnGetDeviceProcAddr(dev, "vkDestroyDevice");
    CHECK(create_sc && destroy_sc && present_fn && destroy_dev,
          "missing hooked swapchain/device entrypoints");

    VkSwapchainCreateInfoKHR sci;
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    sci.imageExtent.width = 1280;
    sci.imageExtent.height = 720;
    sci.minImageCount = 3;

    VkSwapchainKHR sc = VK_NULL_HANDLE;
    CHECK(create_sc(dev, &sci, NULL, &sc) == VK_SUCCESS, "hp_CreateSwapchainKHR failed");

    uint32_t img_idx = 0;
    VkPresentInfoKHR pi;
    memset(&pi, 0, sizeof(pi));
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.swapchainCount = 1;
    pi.pSwapchains = &sc;
    pi.pImageIndices = &img_idx;

    CHECK(present_fn((VkQueue)dev, &pi) == VK_SUCCESS, "hp_QueuePresentKHR failed");
    CHECK(g_fake_presents == 1, "present was not forwarded to next layer");

    destroy_sc(dev, sc, NULL);
    destroy_dev(dev, NULL);
    dlclose(lib);
    printf("PASS: test_v121_wsi_host_present_layer (presents=%d)\n", g_fake_presents);
    return 0;
}
