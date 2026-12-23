/* SPDX-License-Identifier: MIT */
/*
 * Standalone Vulkan explicit layer (VK_LAYER_PANTHOR_wsi_noop) that stubs out
 * Window System Integration (WSI) surfaces, displays, and swapchains for
 * headless debugging and automated testing.
 *
 * Intentionally decoupled from panthor_ko and mali_kbase_ko: it works with
 * any Vulkan ICD (PanVK, ARM DDK r54p3, Lavapipe, etc.). Swapchain images
 * are backed by real VkImage + VkDeviceMemory allocations on the underlying
 * ICD, and acquire/present synchronize via real VkQueue submits so GPU work
 * executes end-to-end without a compositor or display server.
 */

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <dlfcn.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#define WSI_NOOP_EXPORT __attribute__((visibility("default")))

#define WSI_NOOP_LAYER_NAME "VK_LAYER_PANTHOR_wsi_noop"
#define WSI_NOOP_MAX_INSTANCES 32
#define WSI_NOOP_MAX_DEVICES   32
#define WSI_NOOP_MAX_IMAGES    8
#define WSI_NOOP_DEFAULT_W     640U
#define WSI_NOOP_DEFAULT_H     480U

/*
 * Minimal ABI-matching forward declarations for XCB and Wayland surface
 * creation so this layer compiles on purely headless systems without
 * libxcb-dev or libwayland-dev installed.
 */
typedef struct wsi_xcb_create_info {
	VkStructureType sType;
	const void *pNext;
	VkFlags flags;
	void *connection;
	uint32_t window;
} wsi_xcb_create_info_t;

typedef struct wsi_xlib_create_info {
	VkStructureType sType;
	const void *pNext;
	VkFlags flags;
	void *dpy;
	unsigned long window;
} wsi_xlib_create_info_t;

typedef struct wsi_wayland_create_info {
	VkStructureType sType;
	const void *pNext;
	VkFlags flags;
	void *display;
	void *surface;
} wsi_wayland_create_info_t;

struct wsi_instance {
	void *dispatch_key;
	VkInstance instance;
	PFN_vkGetInstanceProcAddr next_gipa;
	PFN_vkDestroyInstance destroy_instance;
	PFN_vkEnumeratePhysicalDevices enum_phys_devs;
	PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props;
	PFN_vkEnumerateDeviceExtensionProperties enum_dev_exts;
	uint32_t default_w;
	uint32_t default_h;
	bool log_enabled;
	bool sync_present;
};

struct wsi_device {
	void *dispatch_key;
	VkDevice device;
	VkPhysicalDevice phys_dev;
	struct wsi_instance *inst;
	PFN_vkGetDeviceProcAddr next_gdpa;
	PFN_vkDestroyDevice destroy_device;
	PFN_vkGetDeviceQueue get_device_queue;
	PFN_vkCreateImage create_image;
	PFN_vkDestroyImage destroy_image;
	PFN_vkGetImageMemoryRequirements get_img_mem_reqs;
	PFN_vkAllocateMemory alloc_mem;
	PFN_vkFreeMemory free_mem;
	PFN_vkBindImageMemory bind_img_mem;
	PFN_vkQueueSubmit queue_submit;
	PFN_vkQueueWaitIdle queue_wait_idle;
	VkQueue default_queue;
	uint32_t default_queue_family;
};

struct wsi_surface {
	uint32_t magic;
	uint32_t width;
	uint32_t height;
};

struct wsi_swapchain {
	uint32_t magic;
	struct wsi_device *dev;
	VkFormat format;
	VkExtent2D extent;
	uint32_t image_count;
	VkImage images[WSI_NOOP_MAX_IMAGES];
	VkDeviceMemory memories[WSI_NOOP_MAX_IMAGES];
	uint32_t next_index;
	uint64_t presented_frames;
	uint64_t last_dump_sec;
	uint64_t start_sec;
};

#define WSI_SURFACE_MAGIC   0x57534953U /* 'WSIS' */
#define WSI_SWAPCHAIN_MAGIC 0x57534943U /* 'WSIC' */

/* Non-dispatchable synthetic handles for the single virtual display & mode. */
#define WSI_VIRTUAL_DISPLAY_HANDLE ((VkDisplayKHR)(uintptr_t)0xD1501A70ULL)
#define WSI_VIRTUAL_MODE_HANDLE    ((VkDisplayModeKHR)(uintptr_t)0xD1501A71ULL)

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static struct wsi_instance *g_instances[WSI_NOOP_MAX_INSTANCES];
static struct wsi_device *g_devices[WSI_NOOP_MAX_DEVICES];

static const VkExtensionProperties g_inst_exts[] = {
	{ VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_SURFACE_SPEC_VERSION },
	{ VK_KHR_DISPLAY_EXTENSION_NAME, VK_KHR_DISPLAY_SPEC_VERSION },
	{ VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_SPEC_VERSION },
	{ "VK_KHR_xcb_surface", 6 },
	{ "VK_KHR_xlib_surface", 6 },
	{ "VK_KHR_wayland_surface", 6 },
	{ VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME, VK_KHR_GET_SURFACE_CAPABILITIES_2_SPEC_VERSION },
};

static const VkExtensionProperties g_dev_exts[] = {
	{ VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_SWAPCHAIN_SPEC_VERSION },
};

static inline void *dispatch_key_of(const void *obj)
{
	return obj ? *(void *const *)obj : NULL;
}

static bool is_wsi_inst_ext(const char *name)
{
	if (!name)
		return false;
	for (size_t i = 0; i < sizeof(g_inst_exts) / sizeof(g_inst_exts[0]); i++) {
		if (strcmp(name, g_inst_exts[i].extensionName) == 0)
			return true;
	}
	return false;
}

static bool is_wsi_dev_ext(const char *name)
{
	if (!name)
		return false;
	for (size_t i = 0; i < sizeof(g_dev_exts) / sizeof(g_dev_exts[0]); i++) {
		if (strcmp(name, g_dev_exts[i].extensionName) == 0)
			return true;
	}
	return false;
}

static uint32_t parse_env_u32(const char *name, uint32_t fallback)
{
	const char *v = getenv(name);
	if (!v || !v[0])
		return fallback;
	char *end = NULL;
	unsigned long n = strtoul(v, &end, 0);
	if (end == v || n == 0 || n > 16384UL)
		return fallback;
	return (uint32_t)n;
}

static bool parse_env_bool(const char *name)
{
	const char *v = getenv(name);
	return v && v[0] && strcmp(v, "0") != 0;
}

static struct wsi_instance *find_instance(const void *handle)
{
	void *key = dispatch_key_of(handle);
	pthread_mutex_lock(&g_lock);
	struct wsi_instance *found = NULL;
	for (size_t i = 0; i < WSI_NOOP_MAX_INSTANCES; i++) {
		if (g_instances[i] && g_instances[i]->dispatch_key == key) {
			found = g_instances[i];
			break;
		}
	}
	if (!found) {
		for (size_t i = 0; i < WSI_NOOP_MAX_INSTANCES; i++) {
			if (g_instances[i]) {
				found = g_instances[i];
				break;
			}
		}
	}
	pthread_mutex_unlock(&g_lock);
	return found;
}

static struct wsi_device *find_device(const void *handle)
{
	void *key = dispatch_key_of(handle);
	pthread_mutex_lock(&g_lock);
	struct wsi_device *found = NULL;
	for (size_t i = 0; i < WSI_NOOP_MAX_DEVICES; i++) {
		if (g_devices[i] && g_devices[i]->dispatch_key == key) {
			found = g_devices[i];
			break;
		}
	}
	if (!found) {
		for (size_t i = 0; i < WSI_NOOP_MAX_DEVICES; i++) {
			if (g_devices[i]) {
				found = g_devices[i];
				break;
			}
		}
	}
	pthread_mutex_unlock(&g_lock);
	return found;
}

static VkLayerInstanceCreateInfo *find_layer_inst_link(const VkInstanceCreateInfo *ci)
{
	VkLayerInstanceCreateInfo *info = (VkLayerInstanceCreateInfo *)ci->pNext;
	while (info) {
		if (info->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
		    info->function == VK_LAYER_LINK_INFO)
			return info;
		info = (VkLayerInstanceCreateInfo *)info->pNext;
	}
	return NULL;
}

static VkLayerDeviceCreateInfo *find_layer_dev_link(const VkDeviceCreateInfo *ci)
{
	VkLayerDeviceCreateInfo *info = (VkLayerDeviceCreateInfo *)ci->pNext;
	while (info) {
		if (info->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
		    info->function == VK_LAYER_LINK_INFO)
			return info;
		info = (VkLayerDeviceCreateInfo *)info->pNext;
	}
	return NULL;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_CreateInstance(
	const VkInstanceCreateInfo *pCreateInfo,
	const VkAllocationCallbacks *pAllocator,
	VkInstance *pInstance)
{
	VkLayerInstanceCreateInfo *link = find_layer_inst_link(pCreateInfo);
	if (!link || !link->u.pLayerInfo)
		return VK_ERROR_INITIALIZATION_FAILED;

	PFN_vkGetInstanceProcAddr next_gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
	link->u.pLayerInfo = link->u.pLayerInfo->pNext;

	PFN_vkCreateInstance next_create =
		(PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
	if (!next_create)
		return VK_ERROR_INITIALIZATION_FAILED;

	/* Strip WSI extensions handled by this layer so headless ICDs succeed. */
	VkInstanceCreateInfo filtered = *pCreateInfo;
	const char **kept = NULL;
	uint32_t kept_count = 0;
	if (pCreateInfo->enabledExtensionCount > 0 && pCreateInfo->ppEnabledExtensionNames) {
		kept = (const char **)calloc(pCreateInfo->enabledExtensionCount, sizeof(char *));
		if (!kept)
			return VK_ERROR_OUT_OF_HOST_MEMORY;
		for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; i++) {
			const char *ext = pCreateInfo->ppEnabledExtensionNames[i];
			if (!is_wsi_inst_ext(ext))
				kept[kept_count++] = ext;
		}
		filtered.enabledExtensionCount = kept_count;
		filtered.ppEnabledExtensionNames = kept;
	}

	VkResult res = next_create(&filtered, pAllocator, pInstance);
	free(kept);
	if (res != VK_SUCCESS)
		return res;

	struct wsi_instance *wi = (struct wsi_instance *)calloc(1, sizeof(*wi));
	if (!wi)
		return VK_ERROR_OUT_OF_HOST_MEMORY;

	wi->dispatch_key = dispatch_key_of(*pInstance);
	wi->instance = *pInstance;
	wi->next_gipa = next_gipa;
	wi->destroy_instance =
		(PFN_vkDestroyInstance)next_gipa(*pInstance, "vkDestroyInstance");
	wi->enum_phys_devs =
		(PFN_vkEnumeratePhysicalDevices)next_gipa(*pInstance, "vkEnumeratePhysicalDevices");
	wi->get_mem_props =
		(PFN_vkGetPhysicalDeviceMemoryProperties)next_gipa(*pInstance, "vkGetPhysicalDeviceMemoryProperties");
	wi->enum_dev_exts =
		(PFN_vkEnumerateDeviceExtensionProperties)next_gipa(*pInstance, "vkEnumerateDeviceExtensionProperties");
	wi->default_w = parse_env_u32("WSI_NOOP_WIDTH", WSI_NOOP_DEFAULT_W);
	wi->default_h = parse_env_u32("WSI_NOOP_HEIGHT", WSI_NOOP_DEFAULT_H);
	wi->log_enabled = parse_env_bool("WSI_NOOP_LOG");
	wi->sync_present = parse_env_bool("WSI_NOOP_SYNC_PRESENT");

	pthread_mutex_lock(&g_lock);
	for (size_t i = 0; i < WSI_NOOP_MAX_INSTANCES; i++) {
		if (!g_instances[i]) {
			g_instances[i] = wi;
			break;
		}
	}
	pthread_mutex_unlock(&g_lock);

	if (wi->log_enabled) {
		fprintf(stderr, "[wsi_noop] CreateInstance ok (%ux%u)\n",
			wi->default_w, wi->default_h);
	}
	return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL wsi_DestroyInstance(
	VkInstance instance,
	const VkAllocationCallbacks *pAllocator)
{
	if (instance == VK_NULL_HANDLE)
		return;
	void *key = dispatch_key_of(instance);
	struct wsi_instance *wi = NULL;
	pthread_mutex_lock(&g_lock);
	for (size_t i = 0; i < WSI_NOOP_MAX_INSTANCES; i++) {
		if (g_instances[i] && g_instances[i]->dispatch_key == key) {
			wi = g_instances[i];
			g_instances[i] = NULL;
			break;
		}
	}
	pthread_mutex_unlock(&g_lock);
	if (wi && wi->destroy_instance)
		wi->destroy_instance(instance, pAllocator);
	free(wi);
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_CreateDevice(
	VkPhysicalDevice physicalDevice,
	const VkDeviceCreateInfo *pCreateInfo,
	const VkAllocationCallbacks *pAllocator,
	VkDevice *pDevice)
{
	VkLayerDeviceCreateInfo *link = find_layer_dev_link(pCreateInfo);
	if (!link || !link->u.pLayerInfo)
		return VK_ERROR_INITIALIZATION_FAILED;

	PFN_vkGetInstanceProcAddr next_gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
	PFN_vkGetDeviceProcAddr next_gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
	link->u.pLayerInfo = link->u.pLayerInfo->pNext;

	struct wsi_instance *wi = find_instance(physicalDevice);
	PFN_vkCreateDevice next_create =
		(PFN_vkCreateDevice)next_gipa(wi ? wi->instance : VK_NULL_HANDLE, "vkCreateDevice");
	if (!next_create)
		return VK_ERROR_INITIALIZATION_FAILED;

	/* Strip VK_KHR_swapchain so headless ICDs do not reject device creation. */
	VkDeviceCreateInfo filtered = *pCreateInfo;
	const char **kept = NULL;
	uint32_t kept_count = 0;
	if (pCreateInfo->enabledExtensionCount > 0 && pCreateInfo->ppEnabledExtensionNames) {
		kept = (const char **)calloc(pCreateInfo->enabledExtensionCount, sizeof(char *));
		if (!kept)
			return VK_ERROR_OUT_OF_HOST_MEMORY;
		for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; i++) {
			const char *ext = pCreateInfo->ppEnabledExtensionNames[i];
			if (!is_wsi_dev_ext(ext))
				kept[kept_count++] = ext;
		}
		filtered.enabledExtensionCount = kept_count;
		filtered.ppEnabledExtensionNames = kept;
	}

	VkResult res = next_create(physicalDevice, &filtered, pAllocator, pDevice);
	free(kept);
	if (res != VK_SUCCESS)
		return res;

	struct wsi_device *wd = (struct wsi_device *)calloc(1, sizeof(*wd));
	if (!wd)
		return VK_ERROR_OUT_OF_HOST_MEMORY;

	wd->dispatch_key = dispatch_key_of(*pDevice);
	wd->device = *pDevice;
	wd->phys_dev = physicalDevice;
	wd->inst = wi;
	wd->next_gdpa = next_gdpa;
	wd->destroy_device = (PFN_vkDestroyDevice)next_gdpa(*pDevice, "vkDestroyDevice");
	wd->get_device_queue = (PFN_vkGetDeviceQueue)next_gdpa(*pDevice, "vkGetDeviceQueue");
	wd->create_image = (PFN_vkCreateImage)next_gdpa(*pDevice, "vkCreateImage");
	wd->destroy_image = (PFN_vkDestroyImage)next_gdpa(*pDevice, "vkDestroyImage");
	wd->get_img_mem_reqs =
		(PFN_vkGetImageMemoryRequirements)next_gdpa(*pDevice, "vkGetImageMemoryRequirements");
	wd->alloc_mem = (PFN_vkAllocateMemory)next_gdpa(*pDevice, "vkAllocateMemory");
	wd->free_mem = (PFN_vkFreeMemory)next_gdpa(*pDevice, "vkFreeMemory");
	wd->bind_img_mem = (PFN_vkBindImageMemory)next_gdpa(*pDevice, "vkBindImageMemory");
	wd->queue_submit = (PFN_vkQueueSubmit)next_gdpa(*pDevice, "vkQueueSubmit");
	wd->queue_wait_idle = (PFN_vkQueueWaitIdle)next_gdpa(*pDevice, "vkQueueWaitIdle");

	if (pCreateInfo->queueCreateInfoCount > 0 && pCreateInfo->pQueueCreateInfos &&
	    wd->get_device_queue) {
		wd->default_queue_family = pCreateInfo->pQueueCreateInfos[0].queueFamilyIndex;
		wd->get_device_queue(*pDevice, wd->default_queue_family, 0, &wd->default_queue);
	}

	pthread_mutex_lock(&g_lock);
	for (size_t i = 0; i < WSI_NOOP_MAX_DEVICES; i++) {
		if (!g_devices[i]) {
			g_devices[i] = wd;
			break;
		}
	}
	pthread_mutex_unlock(&g_lock);

	return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL wsi_DestroyDevice(
	VkDevice device,
	const VkAllocationCallbacks *pAllocator)
{
	if (device == VK_NULL_HANDLE)
		return;
	void *key = dispatch_key_of(device);
	struct wsi_device *wd = NULL;
	pthread_mutex_lock(&g_lock);
	for (size_t i = 0; i < WSI_NOOP_MAX_DEVICES; i++) {
		if (g_devices[i] && g_devices[i]->dispatch_key == key) {
			wd = g_devices[i];
			g_devices[i] = NULL;
			break;
		}
	}
	pthread_mutex_unlock(&g_lock);
	if (wd && wd->destroy_device)
		wd->destroy_device(device, pAllocator);
	free(wd);
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_EnumerateInstanceLayerProperties(
	uint32_t *pPropertyCount,
	VkLayerProperties *pProperties)
{
	if (!pPropertyCount)
		return VK_ERROR_INITIALIZATION_FAILED;
	if (!pProperties) {
		*pPropertyCount = 1;
		return VK_SUCCESS;
	}
	if (*pPropertyCount == 0)
		return VK_INCOMPLETE;

	memset(&pProperties[0], 0, sizeof(pProperties[0]));
	snprintf(pProperties[0].layerName, sizeof(pProperties[0].layerName), "%s",
		 WSI_NOOP_LAYER_NAME);
	pProperties[0].specVersion = VK_MAKE_API_VERSION(0, 1, 3, 0);
	pProperties[0].implementationVersion = 1;
	snprintf(pProperties[0].description, sizeof(pProperties[0].description),
		 "Headless WSI no-op layer for PanVK / Mali DDK testing");
	*pPropertyCount = 1;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_EnumerateInstanceExtensionProperties(
	const char *pLayerName,
	uint32_t *pPropertyCount,
	VkExtensionProperties *pProperties)
{
	if (!pPropertyCount)
		return VK_ERROR_INITIALIZATION_FAILED;
	if (pLayerName && strcmp(pLayerName, WSI_NOOP_LAYER_NAME) != 0)
		return VK_ERROR_LAYER_NOT_PRESENT;

	const uint32_t n = (uint32_t)(sizeof(g_inst_exts) / sizeof(g_inst_exts[0]));
	if (!pProperties) {
		*pPropertyCount = n;
		return VK_SUCCESS;
	}
	uint32_t to_copy = *pPropertyCount < n ? *pPropertyCount : n;
	memcpy(pProperties, g_inst_exts, to_copy * sizeof(VkExtensionProperties));
	*pPropertyCount = to_copy;
	return (to_copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_EnumerateDeviceExtensionProperties(
	VkPhysicalDevice physicalDevice,
	const char *pLayerName,
	uint32_t *pPropertyCount,
	VkExtensionProperties *pProperties)
{
	if (!pPropertyCount)
		return VK_ERROR_INITIALIZATION_FAILED;

	if (pLayerName && strcmp(pLayerName, WSI_NOOP_LAYER_NAME) == 0) {
		const uint32_t n = (uint32_t)(sizeof(g_dev_exts) / sizeof(g_dev_exts[0]));
		if (!pProperties) {
			*pPropertyCount = n;
			return VK_SUCCESS;
		}
		uint32_t to_copy = *pPropertyCount < n ? *pPropertyCount : n;
		memcpy(pProperties, g_dev_exts, to_copy * sizeof(VkExtensionProperties));
		*pPropertyCount = to_copy;
		return (to_copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
	}

	struct wsi_instance *wi = find_instance(physicalDevice);
	if (!wi || !wi->enum_dev_exts)
		return VK_ERROR_INITIALIZATION_FAILED;

	uint32_t down_count = 0;
	VkResult res = wi->enum_dev_exts(physicalDevice, pLayerName, &down_count, NULL);
	if (res != VK_SUCCESS)
		return res;

	VkExtensionProperties *down = NULL;
	if (down_count > 0) {
		down = (VkExtensionProperties *)calloc(down_count, sizeof(*down));
		if (!down)
			return VK_ERROR_OUT_OF_HOST_MEMORY;
		res = wi->enum_dev_exts(physicalDevice, pLayerName, &down_count, down);
		if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
			free(down);
			return res;
		}
	}

	bool has_swapchain = false;
	for (uint32_t i = 0; i < down_count; i++) {
		if (strcmp(down[i].extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) {
			has_swapchain = true;
			break;
		}
	}

	uint32_t total = down_count + (has_swapchain ? 0U : 1U);
	if (!pProperties) {
		*pPropertyCount = total;
		free(down);
		return VK_SUCCESS;
	}

	uint32_t cap = *pPropertyCount;
	uint32_t copied = 0;
	for (uint32_t i = 0; i < down_count && copied < cap; i++)
		pProperties[copied++] = down[i];
	if (!has_swapchain && copied < cap)
		pProperties[copied++] = g_dev_exts[0];
	free(down);

	*pPropertyCount = copied;
	return (copied < total) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VkResult create_stub_surface(VkInstance instance, uint32_t w, uint32_t h,
				    VkSurfaceKHR *pSurface)
{
	struct wsi_instance *wi = find_instance(instance);
	struct wsi_surface *s = (struct wsi_surface *)calloc(1, sizeof(*s));
	if (!s)
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	s->magic = WSI_SURFACE_MAGIC;
	s->width = w ? w : (wi ? wi->default_w : WSI_NOOP_DEFAULT_W);
	s->height = h ? h : (wi ? wi->default_h : WSI_NOOP_DEFAULT_H);
	*pSurface = (VkSurfaceKHR)(uintptr_t)s;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_CreateHeadlessSurfaceEXT(
	VkInstance instance,
	const VkHeadlessSurfaceCreateInfoEXT *pCreateInfo,
	const VkAllocationCallbacks *pAllocator,
	VkSurfaceKHR *pSurface)
{
	(void)pCreateInfo;
	(void)pAllocator;
	return create_stub_surface(instance, 0, 0, pSurface);
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_CreateDisplayPlaneSurfaceKHR(
	VkInstance instance,
	const VkDisplaySurfaceCreateInfoKHR *pCreateInfo,
	const VkAllocationCallbacks *pAllocator,
	VkSurfaceKHR *pSurface)
{
	(void)pAllocator;
	uint32_t w = pCreateInfo ? pCreateInfo->imageExtent.width : 0;
	uint32_t h = pCreateInfo ? pCreateInfo->imageExtent.height : 0;
	return create_stub_surface(instance, w, h, pSurface);
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_CreateXcbSurfaceKHR(
	VkInstance instance,
	const wsi_xcb_create_info_t *pCreateInfo,
	const VkAllocationCallbacks *pAllocator,
	VkSurfaceKHR *pSurface)
{
	(void)pCreateInfo;
	(void)pAllocator;
	return create_stub_surface(instance, 0, 0, pSurface);
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_CreateXlibSurfaceKHR(
	VkInstance instance,
	const wsi_xlib_create_info_t *pCreateInfo,
	const VkAllocationCallbacks *pAllocator,
	VkSurfaceKHR *pSurface)
{
	(void)pCreateInfo;
	(void)pAllocator;
	return create_stub_surface(instance, 0, 0, pSurface);
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_CreateWaylandSurfaceKHR(
	VkInstance instance,
	const wsi_wayland_create_info_t *pCreateInfo,
	const VkAllocationCallbacks *pAllocator,
	VkSurfaceKHR *pSurface)
{
	(void)pCreateInfo;
	(void)pAllocator;
	return create_stub_surface(instance, 0, 0, pSurface);
}

static VKAPI_ATTR void VKAPI_CALL wsi_DestroySurfaceKHR(
	VkInstance instance,
	VkSurfaceKHR surface,
	const VkAllocationCallbacks *pAllocator)
{
	(void)instance;
	(void)pAllocator;
	struct wsi_surface *s = (struct wsi_surface *)(uintptr_t)surface;
	if (s && s->magic == WSI_SURFACE_MAGIC) {
		s->magic = 0;
		free(s);
	}
}

static VKAPI_ATTR VkBool32 VKAPI_CALL wsi_GetPhysicalDeviceXcbPresentationSupportKHR(
	VkPhysicalDevice physicalDevice,
	uint32_t queueFamilyIndex,
	void *connection,
	uint32_t visual_id)
{
	(void)physicalDevice;
	(void)queueFamilyIndex;
	(void)connection;
	(void)visual_id;
	return VK_TRUE;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL wsi_GetPhysicalDeviceXlibPresentationSupportKHR(
	VkPhysicalDevice physicalDevice,
	uint32_t queueFamilyIndex,
	void *dpy,
	unsigned long visualID)
{
	(void)physicalDevice;
	(void)queueFamilyIndex;
	(void)dpy;
	(void)visualID;
	return VK_TRUE;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL wsi_GetPhysicalDeviceWaylandPresentationSupportKHR(
	VkPhysicalDevice physicalDevice,
	uint32_t queueFamilyIndex,
	void *display)
{
	(void)physicalDevice;
	(void)queueFamilyIndex;
	(void)display;
	return VK_TRUE;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetPhysicalDeviceDisplayPropertiesKHR(
	VkPhysicalDevice physicalDevice,
	uint32_t *pPropertyCount,
	VkDisplayPropertiesKHR *pProperties)
{
	struct wsi_instance *wi = find_instance(physicalDevice);
	uint32_t w = wi ? wi->default_w : WSI_NOOP_DEFAULT_W;
	uint32_t h = wi ? wi->default_h : WSI_NOOP_DEFAULT_H;

	if (!pProperties) {
		*pPropertyCount = 1;
		return VK_SUCCESS;
	}
	if (*pPropertyCount == 0)
		return VK_INCOMPLETE;

	memset(&pProperties[0], 0, sizeof(pProperties[0]));
	pProperties[0].display = WSI_VIRTUAL_DISPLAY_HANDLE;
	pProperties[0].displayName = "WSI No-Op Headless Display";
	pProperties[0].physicalDimensions.width = w;
	pProperties[0].physicalDimensions.height = h;
	pProperties[0].physicalResolution.width = w;
	pProperties[0].physicalResolution.height = h;
	pProperties[0].supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
	pProperties[0].planeReorderPossible = VK_FALSE;
	pProperties[0].persistentContent = VK_FALSE;
	*pPropertyCount = 1;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR(
	VkPhysicalDevice physicalDevice,
	uint32_t *pPropertyCount,
	VkDisplayPlanePropertiesKHR *pProperties)
{
	(void)physicalDevice;
	if (!pProperties) {
		*pPropertyCount = 1;
		return VK_SUCCESS;
	}
	if (*pPropertyCount == 0)
		return VK_INCOMPLETE;
	pProperties[0].currentDisplay = WSI_VIRTUAL_DISPLAY_HANDLE;
	pProperties[0].currentStackIndex = 0;
	*pPropertyCount = 1;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetDisplayPlaneSupportedDisplaysKHR(
	VkPhysicalDevice physicalDevice,
	uint32_t planeIndex,
	uint32_t *pDisplayCount,
	VkDisplayKHR *pDisplays)
{
	(void)physicalDevice;
	(void)planeIndex;
	if (!pDisplays) {
		*pDisplayCount = 1;
		return VK_SUCCESS;
	}
	if (*pDisplayCount == 0)
		return VK_INCOMPLETE;
	pDisplays[0] = WSI_VIRTUAL_DISPLAY_HANDLE;
	*pDisplayCount = 1;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetDisplayModePropertiesKHR(
	VkPhysicalDevice physicalDevice,
	VkDisplayKHR display,
	uint32_t *pPropertyCount,
	VkDisplayModePropertiesKHR *pProperties)
{
	(void)display;
	struct wsi_instance *wi = find_instance(physicalDevice);
	uint32_t w = wi ? wi->default_w : WSI_NOOP_DEFAULT_W;
	uint32_t h = wi ? wi->default_h : WSI_NOOP_DEFAULT_H;

	if (!pProperties) {
		*pPropertyCount = 1;
		return VK_SUCCESS;
	}
	if (*pPropertyCount == 0)
		return VK_INCOMPLETE;
	pProperties[0].displayMode = WSI_VIRTUAL_MODE_HANDLE;
	pProperties[0].parameters.visibleRegion.width = w;
	pProperties[0].parameters.visibleRegion.height = h;
	pProperties[0].parameters.refreshRate = 60000U;
	*pPropertyCount = 1;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_CreateDisplayModeKHR(
	VkPhysicalDevice physicalDevice,
	VkDisplayKHR display,
	const VkDisplayModeCreateInfoKHR *pCreateInfo,
	const VkAllocationCallbacks *pAllocator,
	VkDisplayModeKHR *pMode)
{
	(void)physicalDevice;
	(void)display;
	(void)pCreateInfo;
	(void)pAllocator;
	*pMode = WSI_VIRTUAL_MODE_HANDLE;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetDisplayPlaneCapabilitiesKHR(
	VkPhysicalDevice physicalDevice,
	VkDisplayModeKHR mode,
	uint32_t planeIndex,
	VkDisplayPlaneCapabilitiesKHR *pCapabilities)
{
	(void)mode;
	(void)planeIndex;
	struct wsi_instance *wi = find_instance(physicalDevice);
	uint32_t w = wi ? wi->default_w : WSI_NOOP_DEFAULT_W;
	uint32_t h = wi ? wi->default_h : WSI_NOOP_DEFAULT_H;

	memset(pCapabilities, 0, sizeof(*pCapabilities));
	pCapabilities->supportedAlpha = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR;
	pCapabilities->minSrcExtent.width = 1;
	pCapabilities->minSrcExtent.height = 1;
	pCapabilities->maxSrcExtent.width = w;
	pCapabilities->maxSrcExtent.height = h;
	pCapabilities->minDstExtent.width = 1;
	pCapabilities->minDstExtent.height = 1;
	pCapabilities->maxDstExtent.width = w;
	pCapabilities->maxDstExtent.height = h;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetPhysicalDeviceSurfaceSupportKHR(
	VkPhysicalDevice physicalDevice,
	uint32_t queueFamilyIndex,
	VkSurfaceKHR surface,
	VkBool32 *pSupported)
{
	(void)physicalDevice;
	(void)queueFamilyIndex;
	(void)surface;
	*pSupported = VK_TRUE;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetPhysicalDeviceSurfaceCapabilitiesKHR(
	VkPhysicalDevice physicalDevice,
	VkSurfaceKHR surface,
	VkSurfaceCapabilitiesKHR *pCaps)
{
	struct wsi_instance *wi = find_instance(physicalDevice);
	struct wsi_surface *s = (struct wsi_surface *)(uintptr_t)surface;
	uint32_t w = (s && s->magic == WSI_SURFACE_MAGIC) ? s->width :
		     (wi ? wi->default_w : WSI_NOOP_DEFAULT_W);
	uint32_t h = (s && s->magic == WSI_SURFACE_MAGIC) ? s->height :
		     (wi ? wi->default_h : WSI_NOOP_DEFAULT_H);

	memset(pCaps, 0, sizeof(*pCaps));
	pCaps->minImageCount = 2;
	pCaps->maxImageCount = WSI_NOOP_MAX_IMAGES;
	pCaps->currentExtent.width = w;
	pCaps->currentExtent.height = h;
	pCaps->minImageExtent.width = 1;
	pCaps->minImageExtent.height = 1;
	pCaps->maxImageExtent.width = 4096;
	pCaps->maxImageExtent.height = 4096;
	pCaps->maxImageArrayLayers = 1;
	pCaps->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
	pCaps->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
	pCaps->supportedCompositeAlpha =
		VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
	pCaps->supportedUsageFlags =
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
		VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
		VK_IMAGE_USAGE_TRANSFER_DST_BIT |
		VK_IMAGE_USAGE_SAMPLED_BIT |
		VK_IMAGE_USAGE_STORAGE_BIT;
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetPhysicalDeviceSurfaceCapabilities2KHR(
	VkPhysicalDevice physicalDevice,
	const VkPhysicalDeviceSurfaceInfo2KHR *pSurfaceInfo,
	VkSurfaceCapabilities2KHR *pSurfaceCapabilities)
{
	return wsi_GetPhysicalDeviceSurfaceCapabilitiesKHR(
		physicalDevice,
		pSurfaceInfo ? pSurfaceInfo->surface : VK_NULL_HANDLE,
		&pSurfaceCapabilities->surfaceCapabilities);
}

static const VkSurfaceFormatKHR g_surface_formats[] = {
	{ VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
	{ VK_FORMAT_B8G8R8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
	{ VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
	{ VK_FORMAT_R8G8B8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
};

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetPhysicalDeviceSurfaceFormatsKHR(
	VkPhysicalDevice physicalDevice,
	VkSurfaceKHR surface,
	uint32_t *pCount,
	VkSurfaceFormatKHR *pFormats)
{
	(void)physicalDevice;
	(void)surface;
	const uint32_t n = (uint32_t)(sizeof(g_surface_formats) / sizeof(g_surface_formats[0]));
	if (!pFormats) {
		*pCount = n;
		return VK_SUCCESS;
	}
	uint32_t to_copy = *pCount < n ? *pCount : n;
	memcpy(pFormats, g_surface_formats, to_copy * sizeof(VkSurfaceFormatKHR));
	*pCount = to_copy;
	return (to_copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetPhysicalDeviceSurfaceFormats2KHR(
	VkPhysicalDevice physicalDevice,
	const VkPhysicalDeviceSurfaceInfo2KHR *pSurfaceInfo,
	uint32_t *pCount,
	VkSurfaceFormat2KHR *pFormats)
{
	(void)physicalDevice;
	(void)pSurfaceInfo;
	const uint32_t n = (uint32_t)(sizeof(g_surface_formats) / sizeof(g_surface_formats[0]));
	if (!pFormats) {
		*pCount = n;
		return VK_SUCCESS;
	}
	uint32_t to_copy = *pCount < n ? *pCount : n;
	for (uint32_t i = 0; i < to_copy; i++) {
		pFormats[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
		pFormats[i].pNext = NULL;
		pFormats[i].surfaceFormat = g_surface_formats[i];
	}
	*pCount = to_copy;
	return (to_copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static const VkPresentModeKHR g_present_modes[] = {
	VK_PRESENT_MODE_FIFO_KHR,
	VK_PRESENT_MODE_IMMEDIATE_KHR,
	VK_PRESENT_MODE_MAILBOX_KHR,
};

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetPhysicalDeviceSurfacePresentModesKHR(
	VkPhysicalDevice physicalDevice,
	VkSurfaceKHR surface,
	uint32_t *pCount,
	VkPresentModeKHR *pModes)
{
	(void)physicalDevice;
	(void)surface;
	const uint32_t n = (uint32_t)(sizeof(g_present_modes) / sizeof(g_present_modes[0]));
	if (!pModes) {
		*pCount = n;
		return VK_SUCCESS;
	}
	uint32_t to_copy = *pCount < n ? *pCount : n;
	memcpy(pModes, g_present_modes, to_copy * sizeof(VkPresentModeKHR));
	*pCount = to_copy;
	return (to_copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static uint32_t pick_memory_type(const VkPhysicalDeviceMemoryProperties *props,
				 uint32_t type_bits)
{
	for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
		if ((type_bits & (1U << i)) &&
		    (props->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
			return i;
	}
	for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
		if (type_bits & (1U << i))
			return i;
	}
	return UINT32_MAX;
}

static uint32_t pick_host_visible_mem_type(
	const VkPhysicalDeviceMemoryProperties *props,
	uint32_t type_bits)
{
	const VkMemoryPropertyFlags want =
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
		if ((type_bits & (1u << i)) && (props->memoryTypes[i].propertyFlags & want) == want)
			return i;
	}
	for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
		if ((type_bits & (1u << i)) &&
		    (props->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
			return i;
	}
	return pick_memory_type(props, type_bits);
}

static void wsi_dump_swapchain_image_ppm(
	struct wsi_device *wd,
	VkQueue queue,
	struct wsi_swapchain *sc,
	uint32_t img_idx,
	const char *dump_path)
{
	if (!wd || !sc || !dump_path || img_idx >= sc->image_count)
		return;
	const uint32_t w = sc->extent.width;
	const uint32_t h = sc->extent.height;
	if (w == 0 || h == 0)
		return;

	if (wd->queue_wait_idle)
		(void)wd->queue_wait_idle(queue);

	PFN_vkGetImageSubresourceLayout get_layout =
		(PFN_vkGetImageSubresourceLayout)wd->next_gdpa(wd->device, "vkGetImageSubresourceLayout");
	PFN_vkMapMemory map_mem =
		(PFN_vkMapMemory)wd->next_gdpa(wd->device, "vkMapMemory");
	PFN_vkUnmapMemory unmap_mem =
		(PFN_vkUnmapMemory)wd->next_gdpa(wd->device, "vkUnmapMemory");
	if (!map_mem || !unmap_mem) {
		fprintf(stderr, "[wsi_noop] dump: missing vkMapMemory/vkUnmapMemory\n");
		return;
	}

	VkSubresourceLayout layout;
	memset(&layout, 0, sizeof(layout));
	layout.rowPitch = (VkDeviceSize)w * 4ULL;
	layout.size = (VkDeviceSize)w * (VkDeviceSize)h * 4ULL;
	if (get_layout) {
		VkImageSubresource sub;
		memset(&sub, 0, sizeof(sub));
		sub.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		get_layout(wd->device, sc->images[img_idx], &sub, &layout);
	}
	const VkDeviceSize map_size = layout.offset + layout.rowPitch * (VkDeviceSize)h;
	void *mapped = NULL;
	if (map_mem(wd->device, sc->memories[img_idx], 0, map_size, 0, &mapped) != VK_SUCCESS || !mapped) {
		fprintf(stderr, "[wsi_noop] dump: vkMapMemory failed\n");
		return;
	}

	FILE *fp = fopen(dump_path, "wb");
	if (fp) {
		fprintf(fp, "P6\n%u %u\n255\n", w, h);
		const uint8_t *base = (const uint8_t *)mapped + layout.offset;
		const bool is_bgra = (sc->format == VK_FORMAT_B8G8R8A8_UNORM ||
				      sc->format == VK_FORMAT_B8G8R8A8_SRGB);
		const bool is_a2b10 = (sc->format == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
		const bool is_a2r10 = (sc->format == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
		for (uint32_t y = 0; y < h; y++) {
			const uint8_t *row = base + (VkDeviceSize)y * layout.rowPitch;
			for (uint32_t x = 0; x < w; x++) {
				uint8_t rgb[3];
				if (is_a2b10 || is_a2r10) {
					uint32_t v;
					memcpy(&v, row + x * 4, 4);
					uint32_t c0 = ((v >> 0) & 0x3FFu) * 255u / 1023u;
					uint32_t c1 = ((v >> 10) & 0x3FFu) * 255u / 1023u;
					uint32_t c2 = ((v >> 20) & 0x3FFu) * 255u / 1023u;
					rgb[0] = (uint8_t)(is_a2r10 ? c2 : c0);
					rgb[1] = (uint8_t)c1;
					rgb[2] = (uint8_t)(is_a2r10 ? c0 : c2);
				} else if (is_bgra) {
					rgb[0] = row[x * 4 + 2];
					rgb[1] = row[x * 4 + 1];
					rgb[2] = row[x * 4 + 0];
				} else {
					rgb[0] = row[x * 4 + 0];
					rgb[1] = row[x * 4 + 1];
					rgb[2] = row[x * 4 + 2];
				}
				fwrite(rgb, 1, 3, fp);
			}
		}
		fclose(fp);
		fprintf(stderr, "[wsi_noop] DUMPED frame=%llu %ux%u fmt=%d pitch=%llu -> %s\n",
			(unsigned long long)sc->presented_frames, w, h, (int)sc->format,
			(unsigned long long)layout.rowPitch, dump_path);
	}
	unmap_mem(wd->device, sc->memories[img_idx]);
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_CreateSwapchainKHR(
	VkDevice device,
	const VkSwapchainCreateInfoKHR *pCreateInfo,
	const VkAllocationCallbacks *pAllocator,
	VkSwapchainKHR *pSwapchain)
{
	struct wsi_device *wd = find_device(device);
	if (!wd || !wd->inst || !wd->create_image || !wd->alloc_mem || !wd->bind_img_mem)
		return VK_ERROR_INITIALIZATION_FAILED;

	uint32_t count = pCreateInfo->minImageCount;
	if (count < 2U)
		count = 2U;
	if (count > WSI_NOOP_MAX_IMAGES)
		count = WSI_NOOP_MAX_IMAGES;

	struct wsi_swapchain *sc = (struct wsi_swapchain *)calloc(1, sizeof(*sc));
	if (!sc)
		return VK_ERROR_OUT_OF_HOST_MEMORY;

	sc->magic = WSI_SWAPCHAIN_MAGIC;
	sc->dev = wd;
	sc->format = pCreateInfo->imageFormat;
	sc->extent = pCreateInfo->imageExtent;
	sc->image_count = count;

	VkPhysicalDeviceMemoryProperties mem_props;
	memset(&mem_props, 0, sizeof(mem_props));
	wd->inst->get_mem_props(wd->phys_dev, &mem_props);

	for (uint32_t i = 0; i < count; i++) {
		VkImageCreateInfo ici;
		memset(&ici, 0, sizeof(ici));
		ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
		ici.imageType = VK_IMAGE_TYPE_2D;
		ici.format = pCreateInfo->imageFormat;
		ici.extent.width = pCreateInfo->imageExtent.width;
		ici.extent.height = pCreateInfo->imageExtent.height;
		ici.extent.depth = 1;
		ici.mipLevels = 1;
		ici.arrayLayers = pCreateInfo->imageArrayLayers ? pCreateInfo->imageArrayLayers : 1;
		ici.samples = VK_SAMPLE_COUNT_1_BIT;
		const bool want_dump = (getenv("WSI_NOOP_DUMP_PATH") != NULL);
		ici.tiling = want_dump ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
		ici.usage = pCreateInfo->imageUsage;
		ici.sharingMode = pCreateInfo->imageSharingMode;
		ici.queueFamilyIndexCount = pCreateInfo->queueFamilyIndexCount;
		ici.pQueueFamilyIndices = pCreateInfo->pQueueFamilyIndices;
		ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

		VkResult res = wd->create_image(device, &ici, pAllocator, &sc->images[i]);
		if (res != VK_SUCCESS)
			goto fail;

		VkMemoryRequirements reqs;
		wd->get_img_mem_reqs(device, sc->images[i], &reqs);

		uint32_t mem_type = want_dump
			? pick_host_visible_mem_type(&mem_props, reqs.memoryTypeBits)
			: pick_memory_type(&mem_props, reqs.memoryTypeBits);
		if (mem_type == UINT32_MAX) {
			res = VK_ERROR_OUT_OF_DEVICE_MEMORY;
			goto fail;
		}

		VkMemoryAllocateInfo mai;
		memset(&mai, 0, sizeof(mai));
		mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		mai.allocationSize = reqs.size;
		mai.memoryTypeIndex = mem_type;

		res = wd->alloc_mem(device, &mai, pAllocator, &sc->memories[i]);
		if (res != VK_SUCCESS)
			goto fail;

		res = wd->bind_img_mem(device, sc->images[i], sc->memories[i], 0);
		if (res != VK_SUCCESS)
			goto fail;
	}

	if (wd->inst->log_enabled) {
		fprintf(stderr, "[wsi_noop] CreateSwapchainKHR %ux%u fmt=%d images=%u\n",
			sc->extent.width, sc->extent.height, (int)sc->format, sc->image_count);
	}
	*pSwapchain = (VkSwapchainKHR)(uintptr_t)sc;
	return VK_SUCCESS;

fail:
	for (uint32_t i = 0; i < count; i++) {
		if (sc->images[i] != VK_NULL_HANDLE)
			wd->destroy_image(device, sc->images[i], pAllocator);
		if (sc->memories[i] != VK_NULL_HANDLE)
			wd->free_mem(device, sc->memories[i], pAllocator);
	}
	free(sc);
	return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

static VKAPI_ATTR void VKAPI_CALL wsi_DestroySwapchainKHR(
	VkDevice device,
	VkSwapchainKHR swapchain,
	const VkAllocationCallbacks *pAllocator)
{
	struct wsi_swapchain *sc = (struct wsi_swapchain *)(uintptr_t)swapchain;
	if (!sc || sc->magic != WSI_SWAPCHAIN_MAGIC)
		return;
	struct wsi_device *wd = sc->dev;
	if (wd && wd->inst && wd->inst->log_enabled) {
		fprintf(stderr, "[wsi_noop] DestroySwapchainKHR presented_frames=%llu\n",
			(unsigned long long)sc->presented_frames);
	}
	if (wd) {
		for (uint32_t i = 0; i < sc->image_count; i++) {
			if (sc->images[i] != VK_NULL_HANDLE)
				wd->destroy_image(device, sc->images[i], pAllocator);
			if (sc->memories[i] != VK_NULL_HANDLE)
				wd->free_mem(device, sc->memories[i], pAllocator);
		}
	}
	sc->magic = 0;
	free(sc);
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_GetSwapchainImagesKHR(
	VkDevice device,
	VkSwapchainKHR swapchain,
	uint32_t *pCount,
	VkImage *pImages)
{
	(void)device;
	struct wsi_swapchain *sc = (struct wsi_swapchain *)(uintptr_t)swapchain;
	if (!sc || sc->magic != WSI_SWAPCHAIN_MAGIC)
		return VK_ERROR_INITIALIZATION_FAILED;
	if (!pImages) {
		*pCount = sc->image_count;
		return VK_SUCCESS;
	}
	uint32_t to_copy = *pCount < sc->image_count ? *pCount : sc->image_count;
	memcpy(pImages, sc->images, to_copy * sizeof(VkImage));
	*pCount = to_copy;
	return (to_copy < sc->image_count) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_AcquireNextImageKHR(
	VkDevice device,
	VkSwapchainKHR swapchain,
	uint64_t timeout,
	VkSemaphore semaphore,
	VkFence fence,
	uint32_t *pImageIndex)
{
	(void)device;
	(void)timeout;
	struct wsi_swapchain *sc = (struct wsi_swapchain *)(uintptr_t)swapchain;
	if (!sc || sc->magic != WSI_SWAPCHAIN_MAGIC || !pImageIndex)
		return VK_ERROR_INITIALIZATION_FAILED;

	*pImageIndex = sc->next_index % sc->image_count;
	sc->next_index++;

	/* Signal acquire semaphore/fence on the real queue so downstream submits synchronize. */
	struct wsi_device *wd = sc->dev;
	if (wd && wd->queue_submit && wd->default_queue != VK_NULL_HANDLE &&
	    (semaphore != VK_NULL_HANDLE || fence != VK_NULL_HANDLE)) {
		VkSubmitInfo si;
		memset(&si, 0, sizeof(si));
		si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		if (semaphore != VK_NULL_HANDLE) {
			si.signalSemaphoreCount = 1;
			si.pSignalSemaphores = &semaphore;
		}
		VkResult res = wd->queue_submit(wd->default_queue, 1, &si, fence);
		if (res != VK_SUCCESS)
			return res;
	}
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_AcquireNextImage2KHR(
	VkDevice device,
	const VkAcquireNextImageInfoKHR *pAcquireInfo,
	uint32_t *pImageIndex)
{
	if (!pAcquireInfo)
		return VK_ERROR_INITIALIZATION_FAILED;
	return wsi_AcquireNextImageKHR(device, pAcquireInfo->swapchain,
				       pAcquireInfo->timeout,
				       pAcquireInfo->semaphore,
				       pAcquireInfo->fence, pImageIndex);
}

static VKAPI_ATTR VkResult VKAPI_CALL wsi_QueuePresentKHR(
	VkQueue queue,
	const VkPresentInfoKHR *pPresentInfo)
{
	if (!pPresentInfo)
		return VK_ERROR_INITIALIZATION_FAILED;

	struct wsi_device *wd = find_device(queue);
	if (wd && wd->queue_submit && pPresentInfo->waitSemaphoreCount > 0 &&
	    pPresentInfo->pWaitSemaphores) {
		VkPipelineStageFlags stack_stages[16];
		VkPipelineStageFlags *stages = stack_stages;
		if (pPresentInfo->waitSemaphoreCount > 16) {
			stages = (VkPipelineStageFlags *)malloc(
				pPresentInfo->waitSemaphoreCount * sizeof(*stages));
			if (!stages)
				return VK_ERROR_OUT_OF_HOST_MEMORY;
		}
		for (uint32_t i = 0; i < pPresentInfo->waitSemaphoreCount; i++)
			stages[i] = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;

		VkSubmitInfo si;
		memset(&si, 0, sizeof(si));
		si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		si.waitSemaphoreCount = pPresentInfo->waitSemaphoreCount;
		si.pWaitSemaphores = pPresentInfo->pWaitSemaphores;
		si.pWaitDstStageMask = stages;

		VkResult res = wd->queue_submit(queue, 1, &si, VK_NULL_HANDLE);
		if (stages != stack_stages)
			free(stages);
		if (res != VK_SUCCESS)
			return res;
	}

	/* Phase 7D: Zero-copy WSI dma-buf present hook (skips final swapchain D2H when host ICD exports dma-buf). */
	{
		const char *dump_path_chk = getenv("WSI_NOOP_DUMP_PATH");
		const char *zc_env = getenv("WSI_NOOP_ZEROCOPY_PRESENT");
		const int zc_enabled = !(zc_env && zc_env[0] == '0');
		if (zc_enabled && (!dump_path_chk || dump_path_chk[0] == '\0')) {
			typedef int (*export_wsi_fn_t)(uint64_t, int *, int *, uint64_t *, uint32_t *);
			static int s_export_looked_up = 0;
			static export_wsi_fn_t s_export_fn = NULL;
			if (!s_export_looked_up) {
				s_export_fn = (export_wsi_fn_t)dlsym(RTLD_DEFAULT, "nterp_csf_bridge_export_wsi_dmabuf");
				s_export_looked_up = 1;
			}
			if (s_export_fn) {
				int dmabuf_fd = -1;
				int sync_fd = -1;
				uint64_t modifier = 0;
				uint32_t stride = 0;
				if (s_export_fn(0ULL, &dmabuf_fd, &sync_fd, &modifier, &stride) == 0 && dmabuf_fd >= 0) {
					close(dmabuf_fd);
					if (sync_fd >= 0) close(sync_fd);
				}
			}
		}
	}

	if (wd && wd->inst && wd->inst->sync_present && wd->queue_wait_idle)
		(void)wd->queue_wait_idle(queue);

	for (uint32_t i = 0; i < pPresentInfo->swapchainCount; i++) {
		struct wsi_swapchain *sc =
			(struct wsi_swapchain *)(uintptr_t)pPresentInfo->pSwapchains[i];
		if (sc && sc->magic == WSI_SWAPCHAIN_MAGIC) {
			sc->presented_frames++;
			const char *dump_path = getenv("WSI_NOOP_DUMP_PATH");
			if (dump_path && dump_path[0] != '\0' && pPresentInfo->pImageIndices) {
				const char *interval_env = getenv("WSI_NOOP_DUMP_INTERVAL_SEC");
				uint64_t interval_sec = (interval_env && interval_env[0]) ?
					(uint64_t)strtoull(interval_env, NULL, 10) : 0ULL;
				if (interval_sec > 0ULL) {
					struct timespec ts;
					if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
						uint64_t now_sec = (uint64_t)ts.tv_sec;
						if (sc->start_sec == 0ULL) {
							sc->start_sec = now_sec;
							sc->last_dump_sec = now_sec;
						}
						if (now_sec - sc->last_dump_sec >= interval_sec) {
							char out_path[1024];
							uint64_t elapsed = now_sec - sc->start_sec;
							sc->last_dump_sec = now_sec;
							snprintf(out_path, sizeof(out_path), "%s_t%03llus.ppm",
								 dump_path, (unsigned long long)elapsed);
							wsi_dump_swapchain_image_ppm(wd, queue, sc,
								pPresentInfo->pImageIndices[i], out_path);
						}
					}
				} else {
					const char *df_env = getenv("WSI_NOOP_DUMP_FRAME");
					uint64_t target_frame = (df_env && df_env[0]) ? (uint64_t)strtoull(df_env, NULL, 10) : 1ULL;
					if (sc->presented_frames == target_frame) {
						wsi_dump_swapchain_image_ppm(wd, queue, sc, pPresentInfo->pImageIndices[i], dump_path);
					}
				}
			}
		}
		if (pPresentInfo->pResults)
			pPresentInfo->pResults[i] = VK_SUCCESS;
	}
	return VK_SUCCESS;
}

WSI_NOOP_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(
	VkDevice device,
	const char *pName)
{
	if (!pName)
		return NULL;
	if (strcmp(pName, "vkGetDeviceProcAddr") == 0)
		return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
	if (strcmp(pName, "vkDestroyDevice") == 0)
		return (PFN_vkVoidFunction)wsi_DestroyDevice;
	if (strcmp(pName, "vkCreateSwapchainKHR") == 0)
		return (PFN_vkVoidFunction)wsi_CreateSwapchainKHR;
	if (strcmp(pName, "vkDestroySwapchainKHR") == 0)
		return (PFN_vkVoidFunction)wsi_DestroySwapchainKHR;
	if (strcmp(pName, "vkGetSwapchainImagesKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetSwapchainImagesKHR;
	if (strcmp(pName, "vkAcquireNextImageKHR") == 0)
		return (PFN_vkVoidFunction)wsi_AcquireNextImageKHR;
	if (strcmp(pName, "vkAcquireNextImage2KHR") == 0)
		return (PFN_vkVoidFunction)wsi_AcquireNextImage2KHR;
	if (strcmp(pName, "vkQueuePresentKHR") == 0)
		return (PFN_vkVoidFunction)wsi_QueuePresentKHR;

	struct wsi_device *wd = find_device(device);
	if (wd && wd->next_gdpa)
		return wd->next_gdpa(device, pName);
	return NULL;
}

WSI_NOOP_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(
	VkInstance instance,
	const char *pName)
{
	if (!pName)
		return NULL;
	if (strcmp(pName, "vkGetInstanceProcAddr") == 0)
		return (PFN_vkVoidFunction)vkGetInstanceProcAddr;
	if (strcmp(pName, "vkGetDeviceProcAddr") == 0)
		return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
	if (strcmp(pName, "vkCreateInstance") == 0)
		return (PFN_vkVoidFunction)wsi_CreateInstance;
	if (strcmp(pName, "vkDestroyInstance") == 0)
		return (PFN_vkVoidFunction)wsi_DestroyInstance;
	if (strcmp(pName, "vkCreateDevice") == 0)
		return (PFN_vkVoidFunction)wsi_CreateDevice;
	if (strcmp(pName, "vkEnumerateInstanceLayerProperties") == 0)
		return (PFN_vkVoidFunction)wsi_EnumerateInstanceLayerProperties;
	if (strcmp(pName, "vkEnumerateInstanceExtensionProperties") == 0)
		return (PFN_vkVoidFunction)wsi_EnumerateInstanceExtensionProperties;
	if (strcmp(pName, "vkEnumerateDeviceExtensionProperties") == 0)
		return (PFN_vkVoidFunction)wsi_EnumerateDeviceExtensionProperties;

	/* WSI Surface / Display / Swapchain entry points */
	if (strcmp(pName, "vkCreateHeadlessSurfaceEXT") == 0)
		return (PFN_vkVoidFunction)wsi_CreateHeadlessSurfaceEXT;
	if (strcmp(pName, "vkCreateDisplayPlaneSurfaceKHR") == 0)
		return (PFN_vkVoidFunction)wsi_CreateDisplayPlaneSurfaceKHR;
	if (strcmp(pName, "vkCreateXcbSurfaceKHR") == 0)
		return (PFN_vkVoidFunction)wsi_CreateXcbSurfaceKHR;
	if (strcmp(pName, "vkCreateXlibSurfaceKHR") == 0)
		return (PFN_vkVoidFunction)wsi_CreateXlibSurfaceKHR;
	if (strcmp(pName, "vkCreateWaylandSurfaceKHR") == 0)
		return (PFN_vkVoidFunction)wsi_CreateWaylandSurfaceKHR;
	if (strcmp(pName, "vkDestroySurfaceKHR") == 0)
		return (PFN_vkVoidFunction)wsi_DestroySurfaceKHR;
	if (strcmp(pName, "vkGetPhysicalDeviceXcbPresentationSupportKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetPhysicalDeviceXcbPresentationSupportKHR;
	if (strcmp(pName, "vkGetPhysicalDeviceXlibPresentationSupportKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetPhysicalDeviceXlibPresentationSupportKHR;
	if (strcmp(pName, "vkGetPhysicalDeviceWaylandPresentationSupportKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetPhysicalDeviceWaylandPresentationSupportKHR;
	if (strcmp(pName, "vkGetPhysicalDeviceDisplayPropertiesKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetPhysicalDeviceDisplayPropertiesKHR;
	if (strcmp(pName, "vkGetPhysicalDeviceDisplayPlanePropertiesKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR;
	if (strcmp(pName, "vkGetDisplayPlaneSupportedDisplaysKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetDisplayPlaneSupportedDisplaysKHR;
	if (strcmp(pName, "vkGetDisplayModePropertiesKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetDisplayModePropertiesKHR;
	if (strcmp(pName, "vkCreateDisplayModeKHR") == 0)
		return (PFN_vkVoidFunction)wsi_CreateDisplayModeKHR;
	if (strcmp(pName, "vkGetDisplayPlaneCapabilitiesKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetDisplayPlaneCapabilitiesKHR;
	if (strcmp(pName, "vkGetPhysicalDeviceSurfaceSupportKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetPhysicalDeviceSurfaceSupportKHR;
	if (strcmp(pName, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetPhysicalDeviceSurfaceCapabilitiesKHR;
	if (strcmp(pName, "vkGetPhysicalDeviceSurfaceCapabilities2KHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetPhysicalDeviceSurfaceCapabilities2KHR;
	if (strcmp(pName, "vkGetPhysicalDeviceSurfaceFormatsKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetPhysicalDeviceSurfaceFormatsKHR;
	if (strcmp(pName, "vkGetPhysicalDeviceSurfaceFormats2KHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetPhysicalDeviceSurfaceFormats2KHR;
	if (strcmp(pName, "vkGetPhysicalDeviceSurfacePresentModesKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetPhysicalDeviceSurfacePresentModesKHR;

	/* Device-level swapchain entry points may also be queried via GIPA. */
	if (strcmp(pName, "vkCreateSwapchainKHR") == 0)
		return (PFN_vkVoidFunction)wsi_CreateSwapchainKHR;
	if (strcmp(pName, "vkDestroySwapchainKHR") == 0)
		return (PFN_vkVoidFunction)wsi_DestroySwapchainKHR;
	if (strcmp(pName, "vkGetSwapchainImagesKHR") == 0)
		return (PFN_vkVoidFunction)wsi_GetSwapchainImagesKHR;
	if (strcmp(pName, "vkAcquireNextImageKHR") == 0)
		return (PFN_vkVoidFunction)wsi_AcquireNextImageKHR;
	if (strcmp(pName, "vkAcquireNextImage2KHR") == 0)
		return (PFN_vkVoidFunction)wsi_AcquireNextImage2KHR;
	if (strcmp(pName, "vkQueuePresentKHR") == 0)
		return (PFN_vkVoidFunction)wsi_QueuePresentKHR;

	struct wsi_instance *wi = find_instance(instance);
	if (wi && wi->next_gipa)
		return wi->next_gipa(instance, pName);
	return NULL;
}

WSI_NOOP_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(
	VkNegotiateLayerInterface *pVersionStruct)
{
	if (!pVersionStruct ||
	    pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT)
		return VK_ERROR_INITIALIZATION_FAILED;
	if (pVersionStruct->loaderLayerInterfaceVersion > 2)
		pVersionStruct->loaderLayerInterfaceVersion = 2;
	pVersionStruct->pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
	pVersionStruct->pfnGetDeviceProcAddr = vkGetDeviceProcAddr;
	pVersionStruct->pfnGetPhysicalDeviceProcAddr = NULL;
	return VK_SUCCESS;
}
