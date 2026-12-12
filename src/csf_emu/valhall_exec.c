#define _GNU_SOURCE
#include "valhall_exec.h"
#include "valhall_to_spirv.h"

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Minimal ABI-exact Vulkan 1.0 C declarations so valhall_exec.c compiles
 * without requiring system vulkan-headers and dlopens libvulkan_lvp.so
 * directly (bypassing VK_ICD_FILENAMES and LD_PRELOAD recursion).
 */
typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t  VkResult;

typedef struct VkInstance_T       *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef struct VkDevice_T         *VkDevice;
typedef struct VkQueue_T          *VkQueue;
typedef struct VkCommandBuffer_T  *VkCommandBuffer;

typedef uint64_t VkDeviceMemory;
typedef uint64_t VkBuffer;
typedef uint64_t VkShaderModule;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;
typedef uint64_t VkPipelineCache;
typedef uint64_t VkSemaphore;
typedef uint64_t VkImage;
typedef uint64_t VkImageView;
typedef uint64_t VkRenderPass;
typedef uint64_t VkFramebuffer;

#define VK_SUCCESS 0
#define VK_NULL_H  0ULL
#define VK_WHOLE_SIZE (~0ULL)

#define VK_STYPE_APPLICATION_INFO                  0
#define VK_STYPE_INSTANCE_CREATE_INFO              1
#define VK_STYPE_DEVICE_QUEUE_CREATE_INFO          2
#define VK_STYPE_DEVICE_CREATE_INFO                3
#define VK_STYPE_SUBMIT_INFO                       4
#define VK_STYPE_MEMORY_ALLOCATE_INFO              5
#define VK_STYPE_BUFFER_CREATE_INFO                12
#define VK_STYPE_SHADER_MODULE_CREATE_INFO         16
#define VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 18
#define VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO      29
#define VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO       30
#define VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32
#define VK_STYPE_DESCRIPTOR_POOL_CREATE_INFO       33
#define VK_STYPE_DESCRIPTOR_SET_ALLOCATE_INFO      34
#define VK_STYPE_WRITE_DESCRIPTOR_SET              35
#define VK_STYPE_COMMAND_POOL_CREATE_INFO          39
#define VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO      40
#define VK_STYPE_COMMAND_BUFFER_BEGIN_INFO         42

#define VK_QUEUE_COMPUTE_BIT            0x00000002U
#define VK_BUFFER_USAGE_STORAGE_BIT     0x00000020U
#define VK_SHARING_MODE_EXCLUSIVE       0U
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT  0x00000002U
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004U
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER    7U
#define VK_SHADER_STAGE_COMPUTE_BIT          0x00000020U
#define VK_PIPELINE_BIND_POINT_COMPUTE       1U
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY      0U
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_BIT 0x00000001U

struct VkApplicationInfo {
	uint32_t sType;
	const void *pNext;
	const char *pApplicationName;
	uint32_t applicationVersion;
	const char *pEngineName;
	uint32_t engineVersion;
	uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	const struct VkApplicationInfo *pApplicationInfo;
	uint32_t enabledLayerCount;
	const char *const *ppEnabledLayerNames;
	uint32_t enabledExtensionCount;
	const char *const *ppEnabledExtensionNames;
};

struct VkExtent3D {
	uint32_t width;
	uint32_t height;
	uint32_t depth;
};

struct VkQueueFamilyProperties {
	VkFlags queueFlags;
	uint32_t queueCount;
	uint32_t timestampValidBits;
	struct VkExtent3D minImageTransferGranularity;
};

struct VkMemoryType {
	VkFlags propertyFlags;
	uint32_t heapIndex;
};

struct VkMemoryHeap {
	VkDeviceSize size;
	VkFlags flags;
};

struct VkPhysicalDeviceMemoryProperties {
	uint32_t memoryTypeCount;
	struct VkMemoryType memoryTypes[32];
	uint32_t memoryHeapCount;
	struct VkMemoryHeap memoryHeaps[16];
};

struct VkDeviceQueueCreateInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	uint32_t queueFamilyIndex;
	uint32_t queueCount;
	const float *pQueuePriorities;
};

struct VkDeviceCreateInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	uint32_t queueCreateInfoCount;
	const struct VkDeviceQueueCreateInfo *pQueueCreateInfos;
	uint32_t enabledLayerCount;
	const char *const *ppEnabledLayerNames;
	uint32_t enabledExtensionCount;
	const char *const *ppEnabledExtensionNames;
	const void *pEnabledFeatures;
};

struct VkBufferCreateInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	VkDeviceSize size;
	VkFlags usage;
	uint32_t sharingMode;
	uint32_t queueFamilyIndexCount;
	const uint32_t *pQueueFamilyIndices;
};

struct VkMemoryRequirements {
	VkDeviceSize size;
	VkDeviceSize alignment;
	uint32_t memoryTypeBits;
};

struct VkMemoryAllocateInfo {
	uint32_t sType;
	const void *pNext;
	VkDeviceSize allocationSize;
	uint32_t memoryTypeIndex;
};

struct VkShaderModuleCreateInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	size_t codeSize;
	const uint32_t *pCode;
};

struct VkDescriptorSetLayoutBinding {
	uint32_t binding;
	uint32_t descriptorType;
	uint32_t descriptorCount;
	VkFlags stageFlags;
	const uint64_t *pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	uint32_t bindingCount;
	const struct VkDescriptorSetLayoutBinding *pBindings;
};

struct VkPipelineLayoutCreateInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	uint32_t setLayoutCount;
	const VkDescriptorSetLayout *pSetLayouts;
	uint32_t pushConstantRangeCount;
	const void *pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	VkFlags stage;
	VkShaderModule module;
	const char *pName;
	const void *pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	struct VkPipelineShaderStageCreateInfo stage;
	VkPipelineLayout layout;
	VkPipeline basePipelineHandle;
	int32_t basePipelineIndex;
};

struct VkDescriptorPoolSize {
	uint32_t type;
	uint32_t descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	uint32_t maxSets;
	uint32_t poolSizeCount;
	const struct VkDescriptorPoolSize *pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
	uint32_t sType;
	const void *pNext;
	VkDescriptorPool descriptorPool;
	uint32_t descriptorSetCount;
	const VkDescriptorSetLayout *pSetLayouts;
};

struct VkDescriptorBufferInfo {
	VkBuffer buffer;
	VkDeviceSize offset;
	VkDeviceSize range;
};

struct VkWriteDescriptorSet {
	uint32_t sType;
	const void *pNext;
	VkDescriptorSet dstSet;
	uint32_t dstBinding;
	uint32_t dstArrayElement;
	uint32_t descriptorCount;
	uint32_t descriptorType;
	const void *pImageInfo;
	const struct VkDescriptorBufferInfo *pBufferInfo;
	const uint64_t *pTexelBufferView;
};

struct VkCommandPoolCreateInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	uint32_t queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
	uint32_t sType;
	const void *pNext;
	VkCommandPool commandPool;
	uint32_t level;
	uint32_t commandBufferCount;
};

struct VkCommandBufferBeginInfo {
	uint32_t sType;
	const void *pNext;
	VkFlags flags;
	const void *pInheritanceInfo;
};

struct VkSubmitInfo {
	uint32_t sType;
	const void *pNext;
	uint32_t waitSemaphoreCount;
	const VkSemaphore *pWaitSemaphores;
	const VkFlags *pWaitDstStageMask;
	uint32_t commandBufferCount;
	const VkCommandBuffer *pCommandBuffers;
	uint32_t signalSemaphoreCount;
	const VkSemaphore *pSignalSemaphores;
};

typedef void (*PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (*PFN_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef PFN_vkVoidFunction (*PFN_vkGetDeviceProcAddr)(VkDevice, const char *);

/* Global state for stats, SPIR-V registry, and cached Lavapipe device */
static pthread_mutex_t g_vexec_lock = PTHREAD_MUTEX_INITIALIZER;
static struct valhall_exec_stats g_vexec_stats;

#define MAX_SPV_ENTRIES 32U
struct spv_entry {
	bool used;
	uint64_t shader_hash;
	uint32_t *words;
	size_t bytes;
};
static struct spv_entry g_spv_reg[MAX_SPV_ENTRIES];

/* Cached Lavapipe Vulkan context */
struct lvp_ctx {
	bool init_attempted;
	bool ready;
	void *dl;
	PFN_vkGetInstanceProcAddr gipa;
	VkInstance instance;
	VkPhysicalDevice phys_dev;
	VkDevice device;
	VkQueue queue;
	uint32_t compute_qf;
	struct VkPhysicalDeviceMemoryProperties mem_props;
	VkCommandPool cmd_pool;

	/* Resolved Vulkan function pointers */
	VkResult (*CreateInstance)(const struct VkInstanceCreateInfo *, const void *, VkInstance *);
	void (*DestroyInstance)(VkInstance, const void *);
	VkResult (*EnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
	void (*GetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, struct VkQueueFamilyProperties *);
	void (*GetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, struct VkPhysicalDeviceMemoryProperties *);
	VkResult (*CreateDevice)(VkPhysicalDevice, const struct VkDeviceCreateInfo *, const void *, VkDevice *);
	PFN_vkGetDeviceProcAddr GetDeviceProcAddr;

	void (*DestroyDevice)(VkDevice, const void *);
	void (*GetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
	VkResult (*CreateBuffer)(VkDevice, const struct VkBufferCreateInfo *, const void *, VkBuffer *);
	void (*DestroyBuffer)(VkDevice, VkBuffer, const void *);
	void (*GetBufferMemoryRequirements)(VkDevice, VkBuffer, struct VkMemoryRequirements *);
	VkResult (*AllocateMemory)(VkDevice, const struct VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
	void (*FreeMemory)(VkDevice, VkDeviceMemory, const void *);
	VkResult (*BindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
	VkResult (*MapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
	void (*UnmapMemory)(VkDevice, VkDeviceMemory);
	VkResult (*CreateShaderModule)(VkDevice, const struct VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
	void (*DestroyShaderModule)(VkDevice, VkShaderModule, const void *);
	VkResult (*CreateDescriptorSetLayout)(VkDevice, const struct VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
	void (*DestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void *);
	VkResult (*CreatePipelineLayout)(VkDevice, const struct VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
	void (*DestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void *);
	VkResult (*CreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const struct VkComputePipelineCreateInfo *, const void *, VkPipeline *);
	void (*DestroyPipeline)(VkDevice, VkPipeline, const void *);
	VkResult (*CreateDescriptorPool)(VkDevice, const struct VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
	void (*DestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void *);
	VkResult (*AllocateDescriptorSets)(VkDevice, const struct VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
	void (*UpdateDescriptorSets)(VkDevice, uint32_t, const struct VkWriteDescriptorSet *, uint32_t, const void *);
	VkResult (*CreateCommandPool)(VkDevice, const struct VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
	void (*DestroyCommandPool)(VkDevice, VkCommandPool, const void *);
	VkResult (*AllocateCommandBuffers)(VkDevice, const struct VkCommandBufferAllocateInfo *, VkCommandBuffer *);
	void (*FreeCommandBuffers)(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer *);
	VkResult (*BeginCommandBuffer)(VkCommandBuffer, const struct VkCommandBufferBeginInfo *);
	VkResult (*EndCommandBuffer)(VkCommandBuffer);
	void (*CmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline);
	void (*CmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
	void (*CmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
	VkResult (*QueueSubmit)(VkQueue, uint32_t, const struct VkSubmitInfo *, VkFence);
	VkResult (*QueueWaitIdle)(VkQueue);
	VkResult (*CreateImage)(VkDevice, const void *, const void *, VkImage *);
	void (*DestroyImage)(VkDevice, VkImage, const void *);
	void (*GetImageMemoryRequirements)(VkDevice, VkImage, struct VkMemoryRequirements *);
	VkResult (*BindImageMemory)(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize);
	VkResult (*CreateImageView)(VkDevice, const void *, const void *, VkImageView *);
	void (*DestroyImageView)(VkDevice, VkImageView, const void *);
	VkResult (*CreateRenderPass)(VkDevice, const void *, const void *, VkRenderPass *);
	void (*DestroyRenderPass)(VkDevice, VkRenderPass, const void *);
	VkResult (*CreateFramebuffer)(VkDevice, const void *, const void *, VkFramebuffer *);
	void (*DestroyFramebuffer)(VkDevice, VkFramebuffer, const void *);
	VkResult (*CreateGraphicsPipelines)(VkDevice, VkPipelineCache, uint32_t, const void *, const void *, VkPipeline *);
	void (*CmdBeginRenderPass)(VkCommandBuffer, const void *, uint32_t);
	void (*CmdEndRenderPass)(VkCommandBuffer);
	void (*CmdDraw)(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t);
	void (*CmdCopyImageToBuffer)(VkCommandBuffer, VkImage, uint32_t, VkBuffer, uint32_t, const void *);
};

static struct lvp_ctx g_lvp;

static bool lvp_ensure_init_locked(void)
{
	if (g_lvp.init_attempted)
		return g_lvp.ready;
	g_lvp.init_attempted = true;

	const char *paths[] = {
		"/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so",
		"libvulkan_lvp.so",
		NULL
	};
	for (int i = 0; paths[i] && !g_lvp.dl; i++)
		g_lvp.dl = dlopen(paths[i], RTLD_LAZY | RTLD_LOCAL);
	if (!g_lvp.dl)
		return false;

	g_lvp.gipa = (PFN_vkGetInstanceProcAddr)dlsym(g_lvp.dl, "vk_icdGetInstanceProcAddr");
	if (!g_lvp.gipa)
		return false;

	g_lvp.CreateInstance = (typeof(g_lvp.CreateInstance))g_lvp.gipa(NULL, "vkCreateInstance");
	if (!g_lvp.CreateInstance)
		return false;

	struct VkApplicationInfo app = {
		.sType = VK_STYPE_APPLICATION_INFO,
		.pApplicationName = "panthor_valhall_exec",
		.applicationVersion = 1,
		.pEngineName = "valhall_exec",
		.engineVersion = 1,
		.apiVersion = (1U << 22) | (0U << 12),
	};
	struct VkInstanceCreateInfo ici = {
		.sType = VK_STYPE_INSTANCE_CREATE_INFO,
		.pApplicationInfo = &app,
	};
	if (g_lvp.CreateInstance(&ici, NULL, &g_lvp.instance) != VK_SUCCESS || !g_lvp.instance)
		return false;

#define LOAD_I(fn) do { \
	g_lvp.fn = (typeof(g_lvp.fn))g_lvp.gipa(g_lvp.instance, "vk" #fn); \
	if (!g_lvp.fn) return false; \
} while (0)
	LOAD_I(DestroyInstance);
	LOAD_I(EnumeratePhysicalDevices);
	LOAD_I(GetPhysicalDeviceQueueFamilyProperties);
	LOAD_I(GetPhysicalDeviceMemoryProperties);
	LOAD_I(CreateDevice);
	LOAD_I(GetDeviceProcAddr);
#undef LOAD_I

	uint32_t pd_count = 1;
	VkResult r = g_lvp.EnumeratePhysicalDevices(g_lvp.instance, &pd_count, &g_lvp.phys_dev);
	if ((r != VK_SUCCESS && r != 1 /* VK_INCOMPLETE */) || pd_count == 0 || !g_lvp.phys_dev)
		return false;

	uint32_t qf_count = 0;
	g_lvp.GetPhysicalDeviceQueueFamilyProperties(g_lvp.phys_dev, &qf_count, NULL);
	if (qf_count == 0)
		return false;
	struct VkQueueFamilyProperties qfs[16];
	if (qf_count > 16) qf_count = 16;
	g_lvp.GetPhysicalDeviceQueueFamilyProperties(g_lvp.phys_dev, &qf_count, qfs);
	bool found_qf = false;
	for (uint32_t i = 0; i < qf_count; i++) {
		if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
			g_lvp.compute_qf = i;
			found_qf = true;
			break;
		}
	}
	if (!found_qf)
		return false;

	g_lvp.GetPhysicalDeviceMemoryProperties(g_lvp.phys_dev, &g_lvp.mem_props);

	float prio = 1.0f;
	struct VkDeviceQueueCreateInfo qci = {
		.sType = VK_STYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = g_lvp.compute_qf,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	struct VkDeviceCreateInfo dci = {
		.sType = VK_STYPE_DEVICE_CREATE_INFO,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	if (g_lvp.CreateDevice(g_lvp.phys_dev, &dci, NULL, &g_lvp.device) != VK_SUCCESS || !g_lvp.device)
		return false;

#define LOAD_D(fn) do { \
	g_lvp.fn = (typeof(g_lvp.fn))g_lvp.GetDeviceProcAddr(g_lvp.device, "vk" #fn); \
	if (!g_lvp.fn) return false; \
} while (0)
	LOAD_D(DestroyDevice);
	LOAD_D(GetDeviceQueue);
	LOAD_D(CreateBuffer);
	LOAD_D(DestroyBuffer);
	LOAD_D(GetBufferMemoryRequirements);
	LOAD_D(AllocateMemory);
	LOAD_D(FreeMemory);
	LOAD_D(BindBufferMemory);
	LOAD_D(MapMemory);
	LOAD_D(UnmapMemory);
	LOAD_D(CreateShaderModule);
	LOAD_D(DestroyShaderModule);
	LOAD_D(CreateDescriptorSetLayout);
	LOAD_D(DestroyDescriptorSetLayout);
	LOAD_D(CreatePipelineLayout);
	LOAD_D(DestroyPipelineLayout);
	LOAD_D(CreateComputePipelines);
	LOAD_D(DestroyPipeline);
	LOAD_D(CreateDescriptorPool);
	LOAD_D(DestroyDescriptorPool);
	LOAD_D(AllocateDescriptorSets);
	LOAD_D(UpdateDescriptorSets);
	LOAD_D(CreateCommandPool);
	LOAD_D(DestroyCommandPool);
	LOAD_D(AllocateCommandBuffers);
	LOAD_D(FreeCommandBuffers);
	LOAD_D(BeginCommandBuffer);
	LOAD_D(EndCommandBuffer);
	LOAD_D(CmdBindPipeline);
	LOAD_D(CmdBindDescriptorSets);
	LOAD_D(CmdDispatch);
	LOAD_D(QueueSubmit);
	LOAD_D(QueueWaitIdle);
	LOAD_D(CreateImage);
	LOAD_D(DestroyImage);
	LOAD_D(GetImageMemoryRequirements);
	LOAD_D(BindImageMemory);
	LOAD_D(CreateImageView);
	LOAD_D(DestroyImageView);
	LOAD_D(CreateRenderPass);
	LOAD_D(DestroyRenderPass);
	LOAD_D(CreateFramebuffer);
	LOAD_D(DestroyFramebuffer);
	LOAD_D(CreateGraphicsPipelines);
	LOAD_D(CmdBeginRenderPass);
	LOAD_D(CmdEndRenderPass);
	LOAD_D(CmdDraw);
	LOAD_D(CmdCopyImageToBuffer);
#undef LOAD_D

	g_lvp.GetDeviceQueue(g_lvp.device, g_lvp.compute_qf, 0, &g_lvp.queue);

	struct VkCommandPoolCreateInfo cpci = {
		.sType = VK_STYPE_COMMAND_POOL_CREATE_INFO,
		.queueFamilyIndex = g_lvp.compute_qf,
	};
	if (g_lvp.CreateCommandPool(g_lvp.device, &cpci, NULL, &g_lvp.cmd_pool) != VK_SUCCESS)
		return false;

	g_lvp.ready = true;
	return true;
}

static int lvp_find_mem_type(uint32_t type_bits, VkFlags req_flags)
{
	for (uint32_t i = 0; i < g_lvp.mem_props.memoryTypeCount; i++) {
		if ((type_bits & (1U << i)) &&
		    (g_lvp.mem_props.memoryTypes[i].propertyFlags & req_flags) == req_flags)
			return (int)i;
	}
	return -1;
}

int valhall_exec_lavapipe_compute(const uint32_t *spv_words,
				  size_t spv_bytes,
				  void *const *host_ptrs,
				  const size_t *sizes,
				  uint32_t num_buffers,
				  uint32_t wg_x, uint32_t wg_y, uint32_t wg_z)
{
	if (!spv_words || spv_bytes < 20 || (spv_bytes & 3U) != 0)
		return -EINVAL;
	if (num_buffers == 0 || num_buffers > VALHALL_EXEC_MAX_BUFFERS || !host_ptrs || !sizes)
		return -EINVAL;
	if (wg_x == 0) wg_x = 1;
	if (wg_y == 0) wg_y = 1;
	if (wg_z == 0) wg_z = 1;

	pthread_mutex_lock(&g_vexec_lock);
	if (!lvp_ensure_init_locked()) {
		pthread_mutex_unlock(&g_vexec_lock);
		return -ENOENT;
	}

	int rc = 0;
	VkBuffer bufs[VALHALL_EXEC_MAX_BUFFERS] = { 0 };
	VkDeviceMemory mems[VALHALL_EXEC_MAX_BUFFERS] = { 0 };
	VkShaderModule mod = VK_NULL_H;
	VkDescriptorSetLayout dsl = VK_NULL_H;
	VkPipelineLayout pl = VK_NULL_H;
	VkPipeline pipe = VK_NULL_H;
	VkDescriptorPool dpool = VK_NULL_H;
	VkDescriptorSet dset = VK_NULL_H;
	VkCommandBuffer cmd = NULL;

	/* 1. Create host-visible SSBOs and upload guest inputs */
	for (uint32_t i = 0; i < num_buffers; i++) {
		if (!host_ptrs[i] || sizes[i] == 0) {
			rc = -EINVAL;
			goto cleanup;
		}
		struct VkBufferCreateInfo bci = {
			.sType = VK_STYPE_BUFFER_CREATE_INFO,
			.size = (VkDeviceSize)sizes[i],
			.usage = VK_BUFFER_USAGE_STORAGE_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		};
		if (g_lvp.CreateBuffer(g_lvp.device, &bci, NULL, &bufs[i]) != VK_SUCCESS) {
			rc = -EIO;
			goto cleanup;
		}
		struct VkMemoryRequirements req;
		g_lvp.GetBufferMemoryRequirements(g_lvp.device, bufs[i], &req);
		int mt = lvp_find_mem_type(req.memoryTypeBits,
					   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
					   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
		if (mt < 0)
			mt = lvp_find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
		if (mt < 0) {
			rc = -ENOMEM;
			goto cleanup;
		}
		struct VkMemoryAllocateInfo mai = {
			.sType = VK_STYPE_MEMORY_ALLOCATE_INFO,
			.allocationSize = req.size,
			.memoryTypeIndex = (uint32_t)mt,
		};
		if (g_lvp.AllocateMemory(g_lvp.device, &mai, NULL, &mems[i]) != VK_SUCCESS ||
		    g_lvp.BindBufferMemory(g_lvp.device, bufs[i], mems[i], 0) != VK_SUCCESS) {
			rc = -ENOMEM;
			goto cleanup;
		}
		void *mapped = NULL;
		if (g_lvp.MapMemory(g_lvp.device, mems[i], 0, (VkDeviceSize)sizes[i], 0, &mapped) != VK_SUCCESS) {
			rc = -EIO;
			goto cleanup;
		}
		memcpy(mapped, host_ptrs[i], sizes[i]);
		g_lvp.UnmapMemory(g_lvp.device, mems[i]);
	}

	/* 2. Build shader module + descriptor layout + compute pipeline */
	struct VkShaderModuleCreateInfo smci = {
		.sType = VK_STYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = spv_bytes,
		.pCode = spv_words,
	};
	if (g_lvp.CreateShaderModule(g_lvp.device, &smci, NULL, &mod) != VK_SUCCESS) {
		rc = -EINVAL;
		goto cleanup;
	}

	struct VkDescriptorSetLayoutBinding bindings[VALHALL_EXEC_MAX_BUFFERS];
	for (uint32_t i = 0; i < num_buffers; i++) {
		memset(&bindings[i], 0, sizeof(bindings[i]));
		bindings[i].binding = i;
		bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		bindings[i].descriptorCount = 1;
		bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	}
	struct VkDescriptorSetLayoutCreateInfo dslci = {
		.sType = VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = num_buffers,
		.pBindings = bindings,
	};
	if (g_lvp.CreateDescriptorSetLayout(g_lvp.device, &dslci, NULL, &dsl) != VK_SUCCESS) {
		rc = -EIO;
		goto cleanup;
	}

	struct VkPipelineLayoutCreateInfo plci = {
		.sType = VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &dsl,
	};
	if (g_lvp.CreatePipelineLayout(g_lvp.device, &plci, NULL, &pl) != VK_SUCCESS) {
		rc = -EIO;
		goto cleanup;
	}

	struct VkComputePipelineCreateInfo cpci = {
		.sType = VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {
			.sType = VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_COMPUTE_BIT,
			.module = mod,
			.pName = "main",
		},
		.layout = pl,
		.basePipelineIndex = -1,
	};
	if (g_lvp.CreateComputePipelines(g_lvp.device, VK_NULL_H, 1, &cpci, NULL, &pipe) != VK_SUCCESS) {
		rc = -EIO;
		goto cleanup;
	}

	/* 3. Descriptor pool & set */
	struct VkDescriptorPoolSize psize = {
		.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.descriptorCount = num_buffers,
	};
	struct VkDescriptorPoolCreateInfo dpci = {
		.sType = VK_STYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 1,
		.pPoolSizes = &psize,
	};
	if (g_lvp.CreateDescriptorPool(g_lvp.device, &dpci, NULL, &dpool) != VK_SUCCESS) {
		rc = -EIO;
		goto cleanup;
	}
	struct VkDescriptorSetAllocateInfo dsai = {
		.sType = VK_STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = dpool,
		.descriptorSetCount = 1,
		.pSetLayouts = &dsl,
	};
	if (g_lvp.AllocateDescriptorSets(g_lvp.device, &dsai, &dset) != VK_SUCCESS) {
		rc = -EIO;
		goto cleanup;
	}

	struct VkDescriptorBufferInfo binfos[VALHALL_EXEC_MAX_BUFFERS];
	struct VkWriteDescriptorSet writes[VALHALL_EXEC_MAX_BUFFERS];
	for (uint32_t i = 0; i < num_buffers; i++) {
		binfos[i].buffer = bufs[i];
		binfos[i].offset = 0;
		binfos[i].range = (VkDeviceSize)sizes[i];
		memset(&writes[i], 0, sizeof(writes[i]));
		writes[i].sType = VK_STYPE_WRITE_DESCRIPTOR_SET;
		writes[i].dstSet = dset;
		writes[i].dstBinding = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		writes[i].pBufferInfo = &binfos[i];
	}
	g_lvp.UpdateDescriptorSets(g_lvp.device, num_buffers, writes, 0, NULL);

	/* 4. Record and submit compute dispatch */
	struct VkCommandBufferAllocateInfo cbai = {
		.sType = VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = g_lvp.cmd_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	if (g_lvp.AllocateCommandBuffers(g_lvp.device, &cbai, &cmd) != VK_SUCCESS) {
		rc = -EIO;
		goto cleanup;
	}
	struct VkCommandBufferBeginInfo cbbi = {
		.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_BIT,
	};
	g_lvp.BeginCommandBuffer(cmd, &cbbi);
	g_lvp.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	g_lvp.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, NULL);
	g_lvp.CmdDispatch(cmd, wg_x, wg_y, wg_z);
	g_lvp.EndCommandBuffer(cmd);

	struct VkSubmitInfo si = {
		.sType = VK_STYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cmd,
	};
	if (g_lvp.QueueSubmit(g_lvp.queue, 1, &si, VK_NULL_H) != VK_SUCCESS ||
	    g_lvp.QueueWaitIdle(g_lvp.queue) != VK_SUCCESS) {
		rc = -EIO;
		goto cleanup;
	}

	/* 5. Read back computed SSBOs into guest memory */
	for (uint32_t i = 0; i < num_buffers; i++) {
		void *mapped = NULL;
		if (g_lvp.MapMemory(g_lvp.device, mems[i], 0, (VkDeviceSize)sizes[i], 0, &mapped) == VK_SUCCESS) {
			memcpy(host_ptrs[i], mapped, sizes[i]);
			g_lvp.UnmapMemory(g_lvp.device, mems[i]);
		}
	}
	g_vexec_stats.lavapipe_runs++;

cleanup:
	if (rc != 0)
		g_vexec_stats.lavapipe_errors++;
	if (cmd)   g_lvp.FreeCommandBuffers(g_lvp.device, g_lvp.cmd_pool, 1, &cmd);
	if (dpool) g_lvp.DestroyDescriptorPool(g_lvp.device, dpool, NULL);
	if (pipe)  g_lvp.DestroyPipeline(g_lvp.device, pipe, NULL);
	if (pl)    g_lvp.DestroyPipelineLayout(g_lvp.device, pl, NULL);
	if (dsl)   g_lvp.DestroyDescriptorSetLayout(g_lvp.device, dsl, NULL);
	if (mod)   g_lvp.DestroyShaderModule(g_lvp.device, mod, NULL);
	for (uint32_t i = 0; i < num_buffers; i++) {
		if (bufs[i]) g_lvp.DestroyBuffer(g_lvp.device, bufs[i], NULL);
		if (mems[i]) g_lvp.FreeMemory(g_lvp.device, mems[i], NULL);
	}
	pthread_mutex_unlock(&g_vexec_lock);
	return rc;
}

uint64_t valhall_analyze_binary(const uint8_t *code, size_t max_bytes,
				struct valhall_insn_profile *out_profile)
{
	struct valhall_insn_profile prof;
	memset(&prof, 0, sizeof(prof));
	if (!code || max_bytes < 8) {
		if (out_profile) *out_profile = prof;
		return 0;
	}

	uint64_t hash = 14695981039346656037ULL;
	size_t max_insns = max_bytes / 8U;
	if (max_insns > 4096U) max_insns = 4096U;

	for (size_t i = 0; i < max_insns; i++) {
		uint64_t w = 0;
		memcpy(&w, code + i * 8U, 8U);
		if (w == 0)
			break;
		for (int b = 0; b < 8; b++) {
			hash ^= (uint64_t)((w >> (b * 8)) & 0xFFU);
			hash *= 1099511628211ULL;
		}
		prof.total_insns++;

		/* Valhall 64-bit opcode lives in bits [56:48]; flow control in bits [62:59] */
		uint32_t op = (uint32_t)((w >> 48) & 0x1FFU);
		uint32_t flow = (uint32_t)((w >> 59) & 0xFU);
		if (op >= 0x060U && op <= 0x07FU)
			prof.load_store_insns++;
		else if (op >= 0x120U && op <= 0x13FU)
			prof.tex_attrib_insns++;
		else if (op == 0x01FU || op == 0x048U)
			prof.branch_flow_insns++;
		else if (op == 0x045U || op == 0x049U)
			prof.barrier_sync_insns++;
		else
			prof.fma_cvt_insns++;

		if (flow == 0x8U || flow == 0xFU || ((w >> 56) & 0xFFU) == 0x78U) {
			prof.has_end_flow = true;
			break;
		}
	}
	prof.byte_size = prof.total_insns * 8U;
	if (out_profile)
		*out_profile = prof;
	return hash;
}

int valhall_decode_dispatch(const struct csffw_emu_state *st,
			    const MaliCsfGpuRunInfo *info,
			    struct valhall_decoded_dispatch *out)
{
	if (!st || !info || !out)
		return -EINVAL;
	memset(out, 0, sizeof(*out));
	out->opcode = info->opcode;
	out->spd_va = info->spd_va;
	out->srt_va = info->srdt_va;
	uint64_t raw_fau = ((uint64_t)st->cshwif_regs[9] << 32) | (uint64_t)st->cshwif_regs[8];
	out->fau_va = raw_fau & 0x0000FFFFFFFFFFFFULL;
	out->fau_count = (uint32_t)(raw_fau >> 48);
	out->wg_x = info->wg_x;
	out->wg_y = info->wg_y;
	out->wg_z = info->wg_z;
	out->fbd_va = info->fbd_va;
	out->vary_spd_va = ((uint64_t)st->cshwif_regs[19] << 32) | (uint64_t)st->cshwif_regs[18];
	out->frag_spd_va = ((uint64_t)st->cshwif_regs[21] << 32) | (uint64_t)st->cshwif_regs[20];

	if (!st->translate_va_fn)
		return 0;

	/* 1. Decode 32-byte Valhall Shader Program Descriptor (SPD) */
	if (out->spd_va != 0) {
		const uint32_t *spd = (const uint32_t *)st->translate_va_fn(
			out->spd_va, 32, st->translate_va_user);
		if (spd) {
			out->shader_va = ((uint64_t)spd[3] << 32) | (uint64_t)spd[2];
			if (out->shader_va != 0) {
				size_t probe_len = 4096U - (size_t)(out->shader_va & 4095U);
				if (probe_len < 8U) probe_len = 8U;
				const uint8_t *code = (const uint8_t *)st->translate_va_fn(
					out->shader_va, probe_len, st->translate_va_user);
				if (code) {
					out->shader_hash = valhall_analyze_binary(
						code, probe_len, &out->profile);
				}
			}
		}
	}

	/* 1b. For IDVS/Fragment graphics dispatches, decode Varying (r18:r19) & Fragment (r20:r21) SPDs */
	if (info->opcode == 0x06U || info->opcode == 0x07U) {
		if (out->vary_spd_va != 0) {
			const uint32_t *vspd = (const uint32_t *)st->translate_va_fn(
				out->vary_spd_va, 32, st->translate_va_user);
			if (vspd) {
				out->vary_shader_va = ((uint64_t)vspd[3] << 32) | (uint64_t)vspd[2];
				if (out->vary_shader_va != 0) {
					size_t plen = 4096U - (size_t)(out->vary_shader_va & 4095U);
					if (plen < 8U) plen = 8U;
					const uint8_t *vc = (const uint8_t *)st->translate_va_fn(
						out->vary_shader_va, plen, st->translate_va_user);
					if (vc)
						(void)valhall_analyze_binary(vc, plen, &out->vary_profile);
				}
			}
		}
		if (out->frag_spd_va != 0) {
			const uint32_t *fspd = (const uint32_t *)st->translate_va_fn(
				out->frag_spd_va, 32, st->translate_va_user);
			if (fspd) {
				out->frag_shader_va = ((uint64_t)fspd[3] << 32) | (uint64_t)fspd[2];
				if (out->frag_shader_va != 0) {
					size_t plen = 4096U - (size_t)(out->frag_shader_va & 4095U);
					if (plen < 8U) plen = 8U;
					const uint8_t *fc = (const uint8_t *)st->translate_va_fn(
						out->frag_shader_va, plen, st->translate_va_user);
					if (fc)
						(void)valhall_analyze_binary(fc, plen, &out->frag_profile);
				}
			}
		}
	}

	/* 2. Decode Shader Resource Table (SRT) Buffer Descriptors (16B each, type=0x08) */
	if (out->srt_va != 0) {
		size_t srt_len = 4096U - (size_t)(out->srt_va & 4095U);
		if (srt_len > VALHALL_EXEC_MAX_BUFFERS * 16U)
			srt_len = VALHALL_EXEC_MAX_BUFFERS * 16U;
		const uint32_t *srt = (const uint32_t *)st->translate_va_fn(
			out->srt_va, srt_len, st->translate_va_user);
		if (srt && srt_len >= 16U) {
			uint32_t max_entries = (uint32_t)(srt_len / 16U);
			for (uint32_t i = 0; i < max_entries; i++) {
				const uint32_t *e = srt + i * 4U;
				uint32_t dtype = e[0] & 0xFU;
				uint32_t bsize = e[1];
				uint64_t bva = ((uint64_t)e[3] << 32) | (uint64_t)e[2];
				if (dtype == 0x8U && bva != 0 && bsize > 0) {
					void *hva = st->translate_va_fn(bva, bsize, st->translate_va_user);
					if (hva) {
						struct valhall_buffer_desc *bd =
							&out->buffers[out->num_buffers++];
						bd->gpu_va = bva;
						bd->host_va = hva;
						bd->size = bsize;
						bd->desc_type = dtype;
					}
				} else if (e[0] == 0 && e[1] == 0 && e[2] == 0 && e[3] == 0) {
					break;
				}
			}
		}
	}
	return 0;
}

int valhall_exec_register_spv(uint64_t shader_hash,
			      const uint32_t *spv_words,
			      size_t spv_bytes)
{
	if (!spv_words || spv_bytes < 20 || (spv_bytes & 3U) != 0)
		return -EINVAL;
	pthread_mutex_lock(&g_vexec_lock);
	int slot = -1;
	for (uint32_t i = 0; i < MAX_SPV_ENTRIES; i++) {
		if (g_spv_reg[i].used && g_spv_reg[i].shader_hash == shader_hash) {
			slot = (int)i;
			break;
		}
		if (!g_spv_reg[i].used && slot < 0)
			slot = (int)i;
	}
	if (slot < 0) {
		pthread_mutex_unlock(&g_vexec_lock);
		return -ENOSPC;
	}
	uint32_t *copy = (uint32_t *)malloc(spv_bytes);
	if (!copy) {
		pthread_mutex_unlock(&g_vexec_lock);
		return -ENOMEM;
	}
	memcpy(copy, spv_words, spv_bytes);
	free(g_spv_reg[slot].words);
	g_spv_reg[slot].used = true;
	g_spv_reg[slot].shader_hash = shader_hash;
	g_spv_reg[slot].words = copy;
	g_spv_reg[slot].bytes = spv_bytes;
	pthread_mutex_unlock(&g_vexec_lock);
	return 0;
}

void valhall_exec_clear_spv_registry(void)
{
	pthread_mutex_lock(&g_vexec_lock);
	for (uint32_t i = 0; i < MAX_SPV_ENTRIES; i++) {
		free(g_spv_reg[i].words);
		memset(&g_spv_reg[i], 0, sizeof(g_spv_reg[i]));
	}
	pthread_mutex_unlock(&g_vexec_lock);
}

static valhall_exec_vulkend_fn g_vulkend_hook_fn = NULL;
static void *g_vulkend_hook_user = NULL;

void valhall_exec_set_vulkend_hook(valhall_exec_vulkend_fn fn, void *user)
{
	pthread_mutex_lock(&g_vexec_lock);
	g_vulkend_hook_fn = fn;
	g_vulkend_hook_user = user;
	pthread_mutex_unlock(&g_vexec_lock);
}

int valhall_exec_on_gpu_run(const struct csffw_emu_state *st,
			    const MaliCsfGpuRunInfo *info,
			    struct valhall_decoded_dispatch *out_decoded)
{
	struct valhall_decoded_dispatch dec;
	int rc = valhall_decode_dispatch(st, info, &dec);
	if (rc != 0)
		return rc;

	/* V8 cutover: delegate to libvulkend backend when hook is registered. */
	valhall_exec_vulkend_fn vk_fn = NULL;
	void *vk_user = NULL;
	pthread_mutex_lock(&g_vexec_lock);
	vk_fn = g_vulkend_hook_fn;
	vk_user = g_vulkend_hook_user;
	pthread_mutex_unlock(&g_vexec_lock);
	if (vk_fn) {
		int vrc = vk_fn(vk_user, st, info, &dec);
		pthread_mutex_lock(&g_vexec_lock);
		g_vexec_stats.dispatches_decoded++;
		if (vrc == 0)
			g_vexec_stats.vulkend_runs++;
		pthread_mutex_unlock(&g_vexec_lock);
		if (out_decoded)
			*out_decoded = dec;
		return vrc;
	}

	bool is_compute = (info->opcode == 0x04U || info->opcode == 0x09U);
	const uint32_t *spv_words = NULL;
	size_t spv_bytes = 0;

	pthread_mutex_lock(&g_vexec_lock);
	g_vexec_stats.dispatches_decoded++;
	if (is_compute)
		g_vexec_stats.compute_dispatches++;
	else
		g_vexec_stats.graphics_dispatches++;
	g_vexec_stats.total_valhall_insns += dec.profile.total_insns;
	g_vexec_stats.total_buffers_resolved += dec.num_buffers;

	if (is_compute && dec.num_buffers > 0) {
		for (uint32_t i = 0; i < MAX_SPV_ENTRIES; i++) {
			if (g_spv_reg[i].used && g_spv_reg[i].shader_hash == dec.shader_hash) {
				spv_words = g_spv_reg[i].words;
				spv_bytes = g_spv_reg[i].bytes;
				g_vexec_stats.jit_cache_hits++;
				break;
			}
		}
		if (!spv_words) {
			for (uint32_t i = 0; i < MAX_SPV_ENTRIES; i++) {
				if (g_spv_reg[i].used && g_spv_reg[i].shader_hash == 0) {
					spv_words = g_spv_reg[i].words;
					spv_bytes = g_spv_reg[i].bytes;
					g_vexec_stats.jit_cache_hits++;
					break;
				}
			}
		}
	}
	pthread_mutex_unlock(&g_vexec_lock);

	/* M6.2: Auto-JIT Valhall compute shader to SPIR-V if not pre-registered */
	struct valhall_to_spirv_result jit_res = { 0 };
	if (is_compute && !spv_words && dec.num_buffers > 0 && dec.shader_va != 0 &&
	    st->translate_va_fn) {
		size_t plen = 4096U - (size_t)(dec.shader_va & 4095U);
		if (plen < 8U) plen = 8U;
		const uint8_t *code = (const uint8_t *)st->translate_va_fn(
			dec.shader_va, plen, st->translate_va_user);
		if (code && valhall_to_spirv_translate(code, plen, dec.num_buffers, &jit_res) == 0) {
			spv_words = jit_res.words;
			spv_bytes = jit_res.word_count * sizeof(uint32_t);
			if (dec.shader_hash != 0)
				(void)valhall_exec_register_spv(dec.shader_hash, spv_words, spv_bytes);
			pthread_mutex_lock(&g_vexec_lock);
			g_vexec_stats.jit_translations++;
			pthread_mutex_unlock(&g_vexec_lock);
		}
	}

	if (spv_words && dec.num_buffers > 0) {
		void *ptrs[VALHALL_EXEC_MAX_BUFFERS];
		size_t szs[VALHALL_EXEC_MAX_BUFFERS];
		for (uint32_t i = 0; i < dec.num_buffers; i++) {
			ptrs[i] = dec.buffers[i].host_va;
			szs[i] = dec.buffers[i].size;
		}
		rc = valhall_exec_lavapipe_compute(spv_words, spv_bytes,
						   ptrs, szs, dec.num_buffers,
						   dec.wg_x, dec.wg_y, dec.wg_z);
	}

	valhall_to_spirv_free(&jit_res);
	if (out_decoded)
		*out_decoded = dec;
	return rc;
}

void valhall_exec_get_stats(struct valhall_exec_stats *out)
{
	if (!out)
		return;
	pthread_mutex_lock(&g_vexec_lock);
	*out = g_vexec_stats;
	pthread_mutex_unlock(&g_vexec_lock);
}

void valhall_exec_reset_stats(void)
{
	pthread_mutex_lock(&g_vexec_lock);
	memset(&g_vexec_stats, 0, sizeof(g_vexec_stats));
	pthread_mutex_unlock(&g_vexec_lock);
}

/* M7.2: Minimal Vulkan 1.0 graphics structs & offscreen Lavapipe rasterizer */
struct vkl_image_create_info {
	uint32_t sType; const void *pNext; VkFlags flags;
	uint32_t imageType; uint32_t format; struct VkExtent3D extent;
	uint32_t mipLevels; uint32_t arrayLayers; uint32_t samples;
	uint32_t tiling; VkFlags usage; uint32_t sharingMode;
	uint32_t queueFamilyIndexCount; const uint32_t *pQueueFamilyIndices;
	uint32_t initialLayout;
};
struct vkl_image_view_create_info {
	uint32_t sType; const void *pNext; VkFlags flags;
	VkImage image; uint32_t viewType; uint32_t format;
	uint32_t comp_r, comp_g, comp_b, comp_a;
	VkFlags aspectMask; uint32_t baseMipLevel, levelCount, baseArrayLayer, layerCount;
};
struct vkl_attachment_desc {
	VkFlags flags; uint32_t format; uint32_t samples;
	uint32_t loadOp; uint32_t storeOp; uint32_t stencilLoadOp; uint32_t stencilStoreOp;
	uint32_t initialLayout; uint32_t finalLayout;
};
struct vkl_attachment_ref { uint32_t attachment; uint32_t layout; };
struct vkl_subpass_desc {
	VkFlags flags; uint32_t pipelineBindPoint;
	uint32_t inputAttachmentCount; const void *pInputAttachments;
	uint32_t colorAttachmentCount; const struct vkl_attachment_ref *pColorAttachments;
	const void *pResolveAttachments; const void *pDepthStencilAttachment;
	uint32_t preserveAttachmentCount; const uint32_t *pPreserveAttachments;
};
struct vkl_render_pass_create_info {
	uint32_t sType; const void *pNext; VkFlags flags;
	uint32_t attachmentCount; const struct vkl_attachment_desc *pAttachments;
	uint32_t subpassCount; const struct vkl_subpass_desc *pSubpasses;
	uint32_t dependencyCount; const void *pDependencies;
};
struct vkl_framebuffer_create_info {
	uint32_t sType; const void *pNext; VkFlags flags;
	VkRenderPass renderPass; uint32_t attachmentCount; const VkImageView *pAttachments;
	uint32_t width; uint32_t height; uint32_t layers;
};
struct vkl_vi_state {
	uint32_t sType; const void *pNext; VkFlags flags;
	uint32_t vertexBindingDescriptionCount; const void *pVertexBindingDescriptions;
	uint32_t vertexAttributeDescriptionCount; const void *pVertexAttributeDescriptions;
};
struct vkl_ia_state {
	uint32_t sType; const void *pNext; VkFlags flags;
	uint32_t topology; VkBool32 primitiveRestartEnable;
};
struct vkl_viewport { float x, y, width, height, minDepth, maxDepth; };
struct vkl_rect2d { int32_t ox, oy; uint32_t w, h; };
struct vkl_vp_state {
	uint32_t sType; const void *pNext; VkFlags flags;
	uint32_t viewportCount; const struct vkl_viewport *pViewports;
	uint32_t scissorCount; const struct vkl_rect2d *pScissors;
};
struct vkl_rast_state {
	uint32_t sType; const void *pNext; VkFlags flags;
	VkBool32 depthClampEnable; VkBool32 rasterizerDiscardEnable;
	uint32_t polygonMode; VkFlags cullMode; uint32_t frontFace;
	VkBool32 depthBiasEnable; float depthBiasConstantFactor, depthBiasClamp, depthBiasSlopeFactor;
	float lineWidth;
};
struct vkl_ms_state {
	uint32_t sType; const void *pNext; VkFlags flags;
	uint32_t rasterizationSamples; VkBool32 sampleShadingEnable; float minSampleShading;
	const uint32_t *pSampleMask; VkBool32 alphaToCoverageEnable; VkBool32 alphaToOneEnable;
};
struct vkl_cb_attach {
	VkBool32 blendEnable;
	uint32_t srcColor, dstColor, colorOp, srcAlpha, dstAlpha, alphaOp;
	VkFlags colorWriteMask;
};
struct vkl_cb_state {
	uint32_t sType; const void *pNext; VkFlags flags;
	VkBool32 logicOpEnable; uint32_t logicOp;
	uint32_t attachmentCount; const struct vkl_cb_attach *pAttachments;
	float blendConstants[4];
};
struct vkl_gfx_pipeline_ci {
	uint32_t sType; const void *pNext; VkFlags flags;
	uint32_t stageCount; const struct VkPipelineShaderStageCreateInfo *pStages;
	const struct vkl_vi_state *pVertexInputState;
	const struct vkl_ia_state *pInputAssemblyState;
	const void *pTessellationState;
	const struct vkl_vp_state *pViewportState;
	const struct vkl_rast_state *pRasterizationState;
	const struct vkl_ms_state *pMultisampleState;
	const void *pDepthStencilState;
	const struct vkl_cb_state *pColorBlendState;
	const void *pDynamicState;
	VkPipelineLayout layout; VkRenderPass renderPass; uint32_t subpass;
	VkPipeline basePipelineHandle; int32_t basePipelineIndex;
};
struct vkl_rp_begin_info {
	uint32_t sType; const void *pNext;
	VkRenderPass renderPass; VkFramebuffer framebuffer;
	struct vkl_rect2d renderArea;
	uint32_t clearValueCount; const float (*pClearValues)[4];
};
struct vkl_buf_img_copy {
	VkDeviceSize bufferOffset; uint32_t bufferRowLength; uint32_t bufferImageHeight;
	VkFlags aspectMask; uint32_t mipLevel; uint32_t baseArrayLayer; uint32_t layerCount;
	int32_t ox, oy, oz; struct VkExtent3D imageExtent;
};

int valhall_exec_lavapipe_graphics_render(const uint32_t *vert_spv,
					  size_t vert_bytes,
					  const uint32_t *frag_spv,
					  size_t frag_bytes,
					  uint32_t width,
					  uint32_t height,
					  uint32_t vertex_count,
					  uint8_t *out_rgba8)
{
	if (!vert_spv || vert_bytes < 20 || !frag_spv || frag_bytes < 20 ||
	    width == 0 || height == 0 || vertex_count == 0 || !out_rgba8)
		return -EINVAL;

	pthread_mutex_lock(&g_vexec_lock);
	if (!lvp_ensure_init_locked()) {
		pthread_mutex_unlock(&g_vexec_lock);
		return -ENOENT;
	}

	int rc = 0;
	VkImage img = VK_NULL_H;
	VkDeviceMemory img_mem = VK_NULL_H;
	VkImageView view = VK_NULL_H;
	VkRenderPass rp = VK_NULL_H;
	VkFramebuffer fb = VK_NULL_H;
	VkShaderModule vmod = VK_NULL_H, fmod = VK_NULL_H;
	VkPipelineLayout pl = VK_NULL_H;
	VkPipeline pipe = VK_NULL_H;
	VkBuffer dst_buf = VK_NULL_H;
	VkDeviceMemory dst_mem = VK_NULL_H;
	VkCommandBuffer cmd = NULL;
	size_t fb_bytes = (size_t)width * (size_t)height * 4U;

	struct vkl_image_create_info ici = {
		.sType = 14, /* VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO */
		.imageType = 1, /* 2D */
		.format = 37, /* VK_FORMAT_R8G8B8A8_UNORM */
		.extent = { width, height, 1 },
		.mipLevels = 1, .arrayLayers = 1, .samples = 1,
		.tiling = 0, /* OPTIMAL */
		.usage = 0x10U | 0x01U, /* COLOR_ATTACHMENT | TRANSFER_SRC */
		.sharingMode = 0, .initialLayout = 0, /* UNDEFINED */
	};
	if (g_lvp.CreateImage(g_lvp.device, &ici, NULL, &img) != VK_SUCCESS) { rc = -EIO; goto cleanup; }
	struct VkMemoryRequirements req;
	g_lvp.GetImageMemoryRequirements(g_lvp.device, img, &req);
	int mt = lvp_find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
	if (mt < 0) mt = 0;
	struct VkMemoryAllocateInfo mai = { .sType = VK_STYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = (uint32_t)mt };
	if (g_lvp.AllocateMemory(g_lvp.device, &mai, NULL, &img_mem) != VK_SUCCESS ||
	    g_lvp.BindImageMemory(g_lvp.device, img, img_mem, 0) != VK_SUCCESS) { rc = -ENOMEM; goto cleanup; }

	struct vkl_image_view_create_info ivci = {
		.sType = 15, /* IMAGE_VIEW_CREATE_INFO */
		.image = img, .viewType = 1, .format = 37,
		.aspectMask = 1, .levelCount = 1, .layerCount = 1,
	};
	if (g_lvp.CreateImageView(g_lvp.device, &ivci, NULL, &view) != VK_SUCCESS) { rc = -EIO; goto cleanup; }

	struct vkl_attachment_desc att = {
		.format = 37, .samples = 1,
		.loadOp = 1 /* CLEAR */, .storeOp = 0 /* STORE */,
		.stencilLoadOp = 2, .stencilStoreOp = 1,
		.initialLayout = 0 /* UNDEFINED */, .finalLayout = 6 /* TRANSFER_SRC_OPTIMAL */,
	};
	struct vkl_attachment_ref cref = { .attachment = 0, .layout = 2 /* COLOR_ATTACHMENT_OPTIMAL */ };
	struct vkl_subpass_desc sp = { .pipelineBindPoint = 0, .colorAttachmentCount = 1, .pColorAttachments = &cref };
	struct vkl_render_pass_create_info rpci = {
		.sType = 38, .attachmentCount = 1, .pAttachments = &att, .subpassCount = 1, .pSubpasses = &sp,
	};
	if (g_lvp.CreateRenderPass(g_lvp.device, &rpci, NULL, &rp) != VK_SUCCESS) { rc = -EIO; goto cleanup; }

	struct vkl_framebuffer_create_info fbci = {
		.sType = 37, .renderPass = rp, .attachmentCount = 1, .pAttachments = &view,
		.width = width, .height = height, .layers = 1,
	};
	if (g_lvp.CreateFramebuffer(g_lvp.device, &fbci, NULL, &fb) != VK_SUCCESS) { rc = -EIO; goto cleanup; }

	struct VkShaderModuleCreateInfo vsm = { .sType = VK_STYPE_SHADER_MODULE_CREATE_INFO, .codeSize = vert_bytes, .pCode = vert_spv };
	struct VkShaderModuleCreateInfo fsm = { .sType = VK_STYPE_SHADER_MODULE_CREATE_INFO, .codeSize = frag_bytes, .pCode = frag_spv };
	if (g_lvp.CreateShaderModule(g_lvp.device, &vsm, NULL, &vmod) != VK_SUCCESS ||
	    g_lvp.CreateShaderModule(g_lvp.device, &fsm, NULL, &fmod) != VK_SUCCESS) { rc = -EINVAL; goto cleanup; }

	struct VkPipelineLayoutCreateInfo plci = { .sType = VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO };
	if (g_lvp.CreatePipelineLayout(g_lvp.device, &plci, NULL, &pl) != VK_SUCCESS) { rc = -EIO; goto cleanup; }

	struct VkPipelineShaderStageCreateInfo stages[2] = {
		{ .sType = VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = 0x01U /* VERT */, .module = vmod, .pName = "main" },
		{ .sType = VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = 0x10U /* FRAG */, .module = fmod, .pName = "main" },
	};
	struct vkl_vi_state vi = { .sType = 19 };
	struct vkl_ia_state ia = { .sType = 20, .topology = 3 /* TRIANGLE_LIST */ };
	struct vkl_viewport vp = { 0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f };
	struct vkl_rect2d sc = { 0, 0, width, height };
	struct vkl_vp_state vps = { .sType = 22, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc };
	struct vkl_rast_state rs = { .sType = 23, .polygonMode = 0, .cullMode = 0, .frontFace = 0, .lineWidth = 1.0f };
	struct vkl_ms_state ms = { .sType = 24, .rasterizationSamples = 1 };
	struct vkl_cb_attach cba = { .colorWriteMask = 0xFU };
	struct vkl_cb_state cb = { .sType = 26, .attachmentCount = 1, .pAttachments = &cba };
	struct vkl_gfx_pipeline_ci gpci = {
		.sType = 28, .stageCount = 2, .pStages = stages,
		.pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vps,
		.pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cb,
		.layout = pl, .renderPass = rp, .subpass = 0, .basePipelineIndex = -1,
	};
	if (g_lvp.CreateGraphicsPipelines(g_lvp.device, VK_NULL_H, 1, &gpci, NULL, &pipe) != VK_SUCCESS) { rc = -EIO; goto cleanup; }

	/* Readback staging buffer */
	struct VkBufferCreateInfo bci = {
		.sType = VK_STYPE_BUFFER_CREATE_INFO, .size = fb_bytes,
		.usage = 0x02U /* TRANSFER_DST_BIT */, .sharingMode = 0,
	};
	if (g_lvp.CreateBuffer(g_lvp.device, &bci, NULL, &dst_buf) != VK_SUCCESS) { rc = -EIO; goto cleanup; }
	g_lvp.GetBufferMemoryRequirements(g_lvp.device, dst_buf, &req);
	mt = lvp_find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	if (mt < 0) mt = lvp_find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
	if (mt < 0) { rc = -ENOMEM; goto cleanup; }
	struct VkMemoryAllocateInfo bmai = { .sType = VK_STYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = (uint32_t)mt };
	if (g_lvp.AllocateMemory(g_lvp.device, &bmai, NULL, &dst_mem) != VK_SUCCESS ||
	    g_lvp.BindBufferMemory(g_lvp.device, dst_buf, dst_mem, 0) != VK_SUCCESS) { rc = -ENOMEM; goto cleanup; }

	struct VkCommandBufferAllocateInfo cbai = {
		.sType = VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g_lvp.cmd_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
	};
	if (g_lvp.AllocateCommandBuffers(g_lvp.device, &cbai, &cmd) != VK_SUCCESS) { rc = -EIO; goto cleanup; }
	struct VkCommandBufferBeginInfo cbbi = { .sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_BIT };
	g_lvp.BeginCommandBuffer(cmd, &cbbi);
	float clear_col[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	struct vkl_rp_begin_info rpbi = {
		.sType = 43, .renderPass = rp, .framebuffer = fb,
		.renderArea = { 0, 0, width, height }, .clearValueCount = 1, .pClearValues = &clear_col,
	};
	g_lvp.CmdBeginRenderPass(cmd, &rpbi, 0 /* INLINE */);
	g_lvp.CmdBindPipeline(cmd, 0 /* GRAPHICS */, pipe);
	g_lvp.CmdDraw(cmd, vertex_count, 1, 0, 0);
	g_lvp.CmdEndRenderPass(cmd);

	struct vkl_buf_img_copy region = {
		.aspectMask = 1, .layerCount = 1, .imageExtent = { width, height, 1 },
	};
	g_lvp.CmdCopyImageToBuffer(cmd, img, 6 /* TRANSFER_SRC_OPTIMAL */, dst_buf, 1, &region);
	g_lvp.EndCommandBuffer(cmd);

	struct VkSubmitInfo si = { .sType = VK_STYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
	if (g_lvp.QueueSubmit(g_lvp.queue, 1, &si, VK_NULL_H) != VK_SUCCESS ||
	    g_lvp.QueueWaitIdle(g_lvp.queue) != VK_SUCCESS) { rc = -EIO; goto cleanup; }

	void *mapped = NULL;
	if (g_lvp.MapMemory(g_lvp.device, dst_mem, 0, fb_bytes, 0, &mapped) == VK_SUCCESS) {
		memcpy(out_rgba8, mapped, fb_bytes);
		g_lvp.UnmapMemory(g_lvp.device, dst_mem);
	}
	g_vexec_stats.lavapipe_runs++;

cleanup:
	if (rc != 0) g_vexec_stats.lavapipe_errors++;
	if (cmd)     g_lvp.FreeCommandBuffers(g_lvp.device, g_lvp.cmd_pool, 1, &cmd);
	if (dst_buf) g_lvp.DestroyBuffer(g_lvp.device, dst_buf, NULL);
	if (dst_mem) g_lvp.FreeMemory(g_lvp.device, dst_mem, NULL);
	if (pipe)    g_lvp.DestroyPipeline(g_lvp.device, pipe, NULL);
	if (pl)      g_lvp.DestroyPipelineLayout(g_lvp.device, pl, NULL);
	if (vmod)    g_lvp.DestroyShaderModule(g_lvp.device, vmod, NULL);
	if (fmod)    g_lvp.DestroyShaderModule(g_lvp.device, fmod, NULL);
	if (fb)      g_lvp.DestroyFramebuffer(g_lvp.device, fb, NULL);
	if (rp)      g_lvp.DestroyRenderPass(g_lvp.device, rp, NULL);
	if (view)    g_lvp.DestroyImageView(g_lvp.device, view, NULL);
	if (img)     g_lvp.DestroyImage(g_lvp.device, img, NULL);
	if (img_mem) g_lvp.FreeMemory(g_lvp.device, img_mem, NULL);
	pthread_mutex_unlock(&g_vexec_lock);
	return rc;
}
