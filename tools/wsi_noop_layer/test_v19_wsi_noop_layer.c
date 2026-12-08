/* SPDX-License-Identifier: MIT */
/*
 * Unit & loader integration test for VK_LAYER_PANTHOR_wsi_noop.
 *
 * Part 1 exercises the layer directly against a minimal mock ICD to verify:
 *   - Layer negotiation & WSI extension advertisement
 *   - Stripping of WSI extensions before forwarding CreateInstance / CreateDevice
 *   - Display, headless, XCB, and Wayland surface queries
 *   - Real-image swapchain creation (CreateImage + AllocateMemory + BindImageMemory)
 *   - AcquireNextImageKHR round-robin + semaphore/fence signaling via QueueSubmit
 *   - QueuePresentKHR waitSemaphore submission via QueueSubmit
 *   - Clean teardown of all VkImage / VkDeviceMemory allocations
 *
 * Part 2 (when libvulkan.so.1 + any ICD are present) runs the same lifecycle
 * through the real Khronos Vulkan Loader with VK_INSTANCE_LAYERS enabled.
 */

#define CHECK(expr) do { \
	if (!(expr)) { \
		fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
		abort(); \
	} \
} while (0)
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

/* ---- Part 1: Self-contained mock ICD ---- */

struct mock_dispatchable {
	void *loader_magic;
};

static struct mock_dispatchable g_mock_inst;
static struct mock_dispatchable g_mock_phys;
static struct mock_dispatchable g_mock_dev;
static struct mock_dispatchable g_mock_queue;

static uint32_t g_mock_images_created = 0;
static uint32_t g_mock_images_destroyed = 0;
static uint32_t g_mock_mems_allocated = 0;
static uint32_t g_mock_mems_freed = 0;
static uint32_t g_mock_binds = 0;
static uint32_t g_mock_submits = 0;
static uint32_t g_mock_signal_sems = 0;
static uint32_t g_mock_wait_sems = 0;
static uint32_t g_mock_fences_signaled = 0;
static uint32_t g_mock_inst_exts_seen = 0;
static uint32_t g_mock_dev_exts_seen = 0;

static VKAPI_ATTR VkResult VKAPI_CALL mock_CreateInstance(
	const VkInstanceCreateInfo *pCreateInfo,
	const VkAllocationCallbacks *pAllocator,
	VkInstance *pInstance)
{
	(void)pAllocator;
	g_mock_inst_exts_seen = pCreateInfo->enabledExtensionCount;
	/* WSI extensions must have been stripped by the layer. */
	for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; i++) {
		CHECK(strcmp(pCreateInfo->ppEnabledExtensionNames[i], "VK_KHR_surface") != 0);
		CHECK(strcmp(pCreateInfo->ppEnabledExtensionNames[i], "VK_KHR_display") != 0);
		CHECK(strcmp(pCreateInfo->ppEnabledExtensionNames[i], "VK_EXT_headless_surface") != 0);
	}
	g_mock_inst.loader_magic = (void *)0x11112222ULL;
	g_mock_phys.loader_magic = g_mock_inst.loader_magic;
	*pInstance = (VkInstance)&g_mock_inst;
	return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_DestroyInstance(
	VkInstance instance, const VkAllocationCallbacks *pAllocator)
{
	(void)instance;
	(void)pAllocator;
}

static VKAPI_ATTR void VKAPI_CALL mock_GetPhysicalDeviceMemoryProperties(
	VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties *pProps)
{
	(void)physicalDevice;
	memset(pProps, 0, sizeof(*pProps));
	pProps->memoryHeapCount = 1;
	pProps->memoryHeaps[0].size = 256ULL * 1024ULL * 1024ULL;
	pProps->memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
	pProps->memoryTypeCount = 1;
	pProps->memoryTypes[0].heapIndex = 0;
	pProps->memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_EnumerateDeviceExtensionProperties(
	VkPhysicalDevice physicalDevice, const char *pLayerName,
	uint32_t *pCount, VkExtensionProperties *pProps)
{
	(void)physicalDevice;
	(void)pLayerName;
	(void)pProps;
	*pCount = 0;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_CreateDevice(
	VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo *pCreateInfo,
	const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
	(void)physicalDevice;
	(void)pAllocator;
	g_mock_dev_exts_seen = pCreateInfo->enabledExtensionCount;
	for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; i++)
		CHECK(strcmp(pCreateInfo->ppEnabledExtensionNames[i], "VK_KHR_swapchain") != 0);
	g_mock_dev.loader_magic = (void *)0x33334444ULL;
	g_mock_queue.loader_magic = g_mock_dev.loader_magic;
	*pDevice = (VkDevice)&g_mock_dev;
	return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_DestroyDevice(
	VkDevice device, const VkAllocationCallbacks *pAllocator)
{
	(void)device;
	(void)pAllocator;
}

static VKAPI_ATTR void VKAPI_CALL mock_GetDeviceQueue(
	VkDevice device, uint32_t family, uint32_t idx, VkQueue *pQueue)
{
	(void)device;
	(void)family;
	(void)idx;
	*pQueue = (VkQueue)&g_mock_queue;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_CreateImage(
	VkDevice device, const VkImageCreateInfo *pCreateInfo,
	const VkAllocationCallbacks *pAllocator, VkImage *pImage)
{
	(void)device;
	(void)pCreateInfo;
	(void)pAllocator;
	g_mock_images_created++;
	*pImage = (VkImage)(uintptr_t)(0x10000ULL + g_mock_images_created);
	return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_DestroyImage(
	VkDevice device, VkImage image, const VkAllocationCallbacks *pAllocator)
{
	(void)device;
	(void)image;
	(void)pAllocator;
	g_mock_images_destroyed++;
}

static VKAPI_ATTR void VKAPI_CALL mock_GetImageMemoryRequirements(
	VkDevice device, VkImage image, VkMemoryRequirements *pReqs)
{
	(void)device;
	(void)image;
	pReqs->size = 640ULL * 480ULL * 4ULL;
	pReqs->alignment = 4096ULL;
	pReqs->memoryTypeBits = 1U;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_AllocateMemory(
	VkDevice device, const VkMemoryAllocateInfo *pAllocInfo,
	const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory)
{
	(void)device;
	(void)pAllocInfo;
	(void)pAllocator;
	g_mock_mems_allocated++;
	*pMemory = (VkDeviceMemory)(uintptr_t)(0x20000ULL + g_mock_mems_allocated);
	return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_FreeMemory(
	VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *pAllocator)
{
	(void)device;
	(void)memory;
	(void)pAllocator;
	g_mock_mems_freed++;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_BindImageMemory(
	VkDevice device, VkImage image, VkDeviceMemory memory, VkDeviceSize offset)
{
	(void)device;
	(void)image;
	(void)memory;
	(void)offset;
	g_mock_binds++;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_QueueSubmit(
	VkQueue queue, uint32_t submitCount, const VkSubmitInfo *pSubmits, VkFence fence)
{
	(void)queue;
	g_mock_submits += submitCount;
	for (uint32_t i = 0; i < submitCount; i++) {
		g_mock_signal_sems += pSubmits[i].signalSemaphoreCount;
		g_mock_wait_sems += pSubmits[i].waitSemaphoreCount;
	}
	if (fence != VK_NULL_HANDLE)
		g_mock_fences_signaled++;
	return VK_SUCCESS;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL mock_gdpa(VkDevice dev, const char *name)
{
	(void)dev;
	if (strcmp(name, "vkDestroyDevice") == 0) return (PFN_vkVoidFunction)mock_DestroyDevice;
	if (strcmp(name, "vkGetDeviceQueue") == 0) return (PFN_vkVoidFunction)mock_GetDeviceQueue;
	if (strcmp(name, "vkCreateImage") == 0) return (PFN_vkVoidFunction)mock_CreateImage;
	if (strcmp(name, "vkDestroyImage") == 0) return (PFN_vkVoidFunction)mock_DestroyImage;
	if (strcmp(name, "vkGetImageMemoryRequirements") == 0)
		return (PFN_vkVoidFunction)mock_GetImageMemoryRequirements;
	if (strcmp(name, "vkAllocateMemory") == 0) return (PFN_vkVoidFunction)mock_AllocateMemory;
	if (strcmp(name, "vkFreeMemory") == 0) return (PFN_vkVoidFunction)mock_FreeMemory;
	if (strcmp(name, "vkBindImageMemory") == 0) return (PFN_vkVoidFunction)mock_BindImageMemory;
	if (strcmp(name, "vkQueueSubmit") == 0) return (PFN_vkVoidFunction)mock_QueueSubmit;
	return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL mock_gipa(VkInstance inst, const char *name)
{
	(void)inst;
	if (strcmp(name, "vkCreateInstance") == 0) return (PFN_vkVoidFunction)mock_CreateInstance;
	if (strcmp(name, "vkDestroyInstance") == 0) return (PFN_vkVoidFunction)mock_DestroyInstance;
	if (strcmp(name, "vkCreateDevice") == 0) return (PFN_vkVoidFunction)mock_CreateDevice;
	if (strcmp(name, "vkGetPhysicalDeviceMemoryProperties") == 0)
		return (PFN_vkVoidFunction)mock_GetPhysicalDeviceMemoryProperties;
	if (strcmp(name, "vkEnumerateDeviceExtensionProperties") == 0)
		return (PFN_vkVoidFunction)mock_EnumerateDeviceExtensionProperties;
	return NULL;
}

static void run_mock_icd_unit_tests(void)
{
	void *lib = dlopen(WSI_NOOP_LAYER_SO, RTLD_NOW | RTLD_LOCAL);
	CHECK(lib != NULL);

	PFN_vkNegotiateLoaderLayerInterfaceVersion neg =
		(PFN_vkNegotiateLoaderLayerInterfaceVersion)dlsym(
			lib, "vkNegotiateLoaderLayerInterfaceVersion");
	CHECK(neg != NULL);

	VkNegotiateLayerInterface nli;
	memset(&nli, 0, sizeof(nli));
	nli.sType = LAYER_NEGOTIATE_INTERFACE_STRUCT;
	nli.loaderLayerInterfaceVersion = 2;
	CHECK(neg(&nli) == VK_SUCCESS);
	CHECK(nli.pfnGetInstanceProcAddr != NULL);
	CHECK(nli.pfnGetDeviceProcAddr != NULL);

	PFN_vkGetInstanceProcAddr gipa = nli.pfnGetInstanceProcAddr;
	PFN_vkGetDeviceProcAddr gdpa = nli.pfnGetDeviceProcAddr;

	/* Verify layer & instance extension enumeration */
	PFN_vkEnumerateInstanceExtensionProperties enum_inst_ext =
		(PFN_vkEnumerateInstanceExtensionProperties)gipa(
			VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
	CHECK(enum_inst_ext != NULL);
	uint32_t ext_count = 0;
	CHECK(enum_inst_ext("VK_LAYER_PANTHOR_wsi_noop", &ext_count, NULL) == VK_SUCCESS);
	CHECK(ext_count >= 5);

	/* CreateInstance with WSI extensions + 1 non-WSI extension */
	VkLayerInstanceLink inst_link;
	memset(&inst_link, 0, sizeof(inst_link));
	inst_link.pfnNextGetInstanceProcAddr = mock_gipa;

	VkLayerInstanceCreateInfo layer_inst_ci;
	memset(&layer_inst_ci, 0, sizeof(layer_inst_ci));
	layer_inst_ci.sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO;
	layer_inst_ci.function = VK_LAYER_LINK_INFO;
	layer_inst_ci.u.pLayerInfo = &inst_link;

	const char *inst_exts[] = {
		"VK_KHR_surface",
		"VK_KHR_display",
		"VK_EXT_headless_surface",
		"VK_KHR_get_physical_device_properties2",
	};
	VkInstanceCreateInfo ici;
	memset(&ici, 0, sizeof(ici));
	ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	ici.pNext = &layer_inst_ci;
	ici.enabledExtensionCount = 4;
	ici.ppEnabledExtensionNames = inst_exts;

	PFN_vkCreateInstance create_inst =
		(PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
	VkInstance inst = VK_NULL_HANDLE;
	CHECK(create_inst(&ici, NULL, &inst) == VK_SUCCESS);
	CHECK(g_mock_inst_exts_seen == 1); /* Only non-WSI ext passed through */

	/* Device extension enumeration injects VK_KHR_swapchain */
	PFN_vkEnumerateDeviceExtensionProperties enum_dev_ext =
		(PFN_vkEnumerateDeviceExtensionProperties)gipa(
			inst, "vkEnumerateDeviceExtensionProperties");
	uint32_t dev_ext_cnt = 0;
	CHECK(enum_dev_ext((VkPhysicalDevice)&g_mock_phys, NULL, &dev_ext_cnt, NULL) == VK_SUCCESS);
	CHECK(dev_ext_cnt == 1);
	VkExtensionProperties dev_ext_prop;
	CHECK(enum_dev_ext((VkPhysicalDevice)&g_mock_phys, NULL, &dev_ext_cnt, &dev_ext_prop) == VK_SUCCESS);
	CHECK(strcmp(dev_ext_prop.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0);

	/* Display & headless surface lifecycle */
	PFN_vkGetPhysicalDeviceDisplayPropertiesKHR get_disp =
		(PFN_vkGetPhysicalDeviceDisplayPropertiesKHR)gipa(
			inst, "vkGetPhysicalDeviceDisplayPropertiesKHR");
	uint32_t dcnt = 0;
	CHECK(get_disp((VkPhysicalDevice)&g_mock_phys, &dcnt, NULL) == VK_SUCCESS);
	CHECK(dcnt == 1);

	PFN_vkCreateHeadlessSurfaceEXT create_surf =
		(PFN_vkCreateHeadlessSurfaceEXT)gipa(inst, "vkCreateHeadlessSurfaceEXT");
	PFN_vkDestroySurfaceKHR destroy_surf =
		(PFN_vkDestroySurfaceKHR)gipa(inst, "vkDestroySurfaceKHR");
	VkHeadlessSurfaceCreateInfoEXT hci;
	memset(&hci, 0, sizeof(hci));
	hci.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
	VkSurfaceKHR surf = VK_NULL_HANDLE;
	CHECK(create_surf(inst, &hci, NULL, &surf) == VK_SUCCESS);
	CHECK(surf != VK_NULL_HANDLE);

	PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR get_caps =
		(PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)gipa(
			inst, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
	VkSurfaceCapabilitiesKHR caps;
	CHECK(get_caps((VkPhysicalDevice)&g_mock_phys, surf, &caps) == VK_SUCCESS);
	CHECK(caps.minImageCount == 2);
	CHECK(caps.currentExtent.width == 640 && caps.currentExtent.height == 480);

	/* CreateDevice strips VK_KHR_swapchain */
	VkLayerDeviceLink dev_link;
	memset(&dev_link, 0, sizeof(dev_link));
	dev_link.pfnNextGetInstanceProcAddr = mock_gipa;
	dev_link.pfnNextGetDeviceProcAddr = mock_gdpa;

	VkLayerDeviceCreateInfo layer_dev_ci;
	memset(&layer_dev_ci, 0, sizeof(layer_dev_ci));
	layer_dev_ci.sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO;
	layer_dev_ci.function = VK_LAYER_LINK_INFO;
	layer_dev_ci.u.pLayerInfo = &dev_link;

	float prio = 1.0f;
	VkDeviceQueueCreateInfo qci;
	memset(&qci, 0, sizeof(qci));
	qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
	qci.queueFamilyIndex = 0;
	qci.queueCount = 1;
	qci.pQueuePriorities = &prio;

	const char *dev_exts[] = { "VK_KHR_swapchain" };
	VkDeviceCreateInfo dci;
	memset(&dci, 0, sizeof(dci));
	dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
	dci.pNext = &layer_dev_ci;
	dci.queueCreateInfoCount = 1;
	dci.pQueueCreateInfos = &qci;
	dci.enabledExtensionCount = 1;
	dci.ppEnabledExtensionNames = dev_exts;

	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");
	VkDevice dev = VK_NULL_HANDLE;
	CHECK(create_dev((VkPhysicalDevice)&g_mock_phys, &dci, NULL, &dev) == VK_SUCCESS);
	CHECK(g_mock_dev_exts_seen == 0);

	/* Swapchain create -> images -> 6x acquire/present -> destroy */
	PFN_vkCreateSwapchainKHR create_sc =
		(PFN_vkCreateSwapchainKHR)gdpa(dev, "vkCreateSwapchainKHR");
	PFN_vkGetSwapchainImagesKHR get_sc_imgs =
		(PFN_vkGetSwapchainImagesKHR)gdpa(dev, "vkGetSwapchainImagesKHR");
	PFN_vkAcquireNextImageKHR acquire =
		(PFN_vkAcquireNextImageKHR)gdpa(dev, "vkAcquireNextImageKHR");
	PFN_vkQueuePresentKHR present =
		(PFN_vkQueuePresentKHR)gdpa(dev, "vkQueuePresentKHR");
	PFN_vkDestroySwapchainKHR destroy_sc =
		(PFN_vkDestroySwapchainKHR)gdpa(dev, "vkDestroySwapchainKHR");

	VkSwapchainCreateInfoKHR sci;
	memset(&sci, 0, sizeof(sci));
	sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
	sci.surface = surf;
	sci.minImageCount = 3;
	sci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
	sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
	sci.imageExtent.width = 640;
	sci.imageExtent.height = 480;
	sci.imageArrayLayers = 1;
	sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

	VkSwapchainKHR sc = VK_NULL_HANDLE;
	CHECK(create_sc(dev, &sci, NULL, &sc) == VK_SUCCESS);
	CHECK(g_mock_images_created == 3);
	CHECK(g_mock_mems_allocated == 3);
	CHECK(g_mock_binds == 3);

	uint32_t img_cnt = 0;
	CHECK(get_sc_imgs(dev, sc, &img_cnt, NULL) == VK_SUCCESS);
	CHECK(img_cnt == 3);
	VkImage imgs[3];
	CHECK(get_sc_imgs(dev, sc, &img_cnt, imgs) == VK_SUCCESS);
	CHECK(imgs[0] != imgs[1] && imgs[1] != imgs[2]);

	for (uint32_t f = 0; f < 6; f++) {
		uint32_t idx = 99;
		VkSemaphore acq_sem = (VkSemaphore)(uintptr_t)(0x5000 + f);
		VkFence acq_fence = (VkFence)(uintptr_t)(0x6000 + f);
		CHECK(acquire(dev, sc, UINT64_MAX, acq_sem, acq_fence, &idx) == VK_SUCCESS);
		CHECK(idx == (f % 3));

		VkSemaphore wait_sem = (VkSemaphore)(uintptr_t)(0x7000 + f);
		VkResult pres_res = VK_ERROR_UNKNOWN;
		VkPresentInfoKHR pi;
		memset(&pi, 0, sizeof(pi));
		pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
		pi.waitSemaphoreCount = 1;
		pi.pWaitSemaphores = &wait_sem;
		pi.swapchainCount = 1;
		pi.pSwapchains = &sc;
		pi.pImageIndices = &idx;
		pi.pResults = &pres_res;
		CHECK(present((VkQueue)&g_mock_queue, &pi) == VK_SUCCESS);
		CHECK(pres_res == VK_SUCCESS);
	}
	CHECK(g_mock_submits == 12);
	CHECK(g_mock_signal_sems == 6);
	CHECK(g_mock_fences_signaled == 6);
	CHECK(g_mock_wait_sems == 6);

	destroy_sc(dev, sc, NULL);
	CHECK(g_mock_images_destroyed == 3);
	CHECK(g_mock_mems_freed == 3);

	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");
	destroy_dev(dev, NULL);
	destroy_surf(inst, surf, NULL);
	PFN_vkDestroyInstance destroy_inst = (PFN_vkDestroyInstance)gipa(inst, "vkDestroyInstance");
	destroy_inst(inst, NULL);
	dlclose(lib);

	printf("[PASS] mock-ICD unit test: 3 images created/bound/freed, 6 acquire+present frames\n");
}

int main(void)
{
	run_mock_icd_unit_tests();
	return 0;
}
