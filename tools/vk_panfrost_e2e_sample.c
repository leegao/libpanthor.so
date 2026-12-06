/* SPDX-License-Identifier: MIT */
/*
 * Comprehensive Vulkan E2E Sample Harness for unmodified Mesa `libvulkan_panfrost.so`
 * running over `LD_PRELOAD=libpanthor_emu.so` (unmodified lifted Linux Panthor kernel).
 *
 * Exercises 3 real Vulkan workloads:
 *   1. Instance + PhysicalDevice enumeration + properties/memory/queue queries
 *   2. Compute pipeline + SSBO + vkCmdDispatch(4, 2, 1) + vkQueueSubmit + vkQueueWaitIdle
 *   3. Graphics renderpass (64x64 RGBA8) + vertex/fragment pipelines + vkCmdDraw(3) + vkQueueWaitIdle
 */
#define _GNU_SOURCE
#include <vulkan/vulkan.h>

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t *load_spv(const char *path, size_t *out_bytes)
{
	FILE *f = fopen(path, "rb");
	assert(f != NULL);
	fseek(f, 0, SEEK_END);
	long sz = ftell(f);
	fseek(f, 0, SEEK_SET);
	assert(sz > 0 && (sz % 4) == 0);
	uint32_t *buf = (uint32_t *)malloc((size_t)sz);
	assert(buf != NULL);
	assert(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
	fclose(f);
	*out_bytes = (size_t)sz;
	return buf;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
			      uint32_t type_bits, VkMemoryPropertyFlags req)
{
	for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
		if ((type_bits & (1U << i)) &&
		    (mp->memoryTypes[i].propertyFlags & req) == req)
			return i;
	}
	for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
		if (type_bits & (1U << i))
			return i;
	}
	assert(0 && "No matching memory type");
	return 0;
}

int main(int argc, char **argv)
{
	const char *mode = (argc > 1) ? argv[1] : "all";
	const char *spv_dir = (argc > 2) ? argv[2] : ".";

	printf("=== vk_panfrost_e2e_sample (mode=%s) ===\n", mode);

	VkApplicationInfo app = {
		.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
		.pApplicationName = "panthor_lifted_e2e",
		.applicationVersion = 1,
		.pEngineName = "libpanthor_emu",
		.engineVersion = 1,
		.apiVersion = VK_API_VERSION_1_2,
	};
	VkInstanceCreateInfo ici = {
		.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
		.pApplicationInfo = &app,
	};
	VkInstance inst = VK_NULL_HANDLE;
	VkResult r = vkCreateInstance(&ici, NULL, &inst);
	printf("  vkCreateInstance -> %d\n", r);
	assert(r == VK_SUCCESS);

	uint32_t dev_count = 0;
	r = vkEnumeratePhysicalDevices(inst, &dev_count, NULL);
	printf("  vkEnumeratePhysicalDevices count=%u (r=%d)\n", dev_count, r);
	assert(r == VK_SUCCESS && dev_count >= 1);

	VkPhysicalDevice devs[8];
	if (dev_count > 8) dev_count = 8;
	assert(vkEnumeratePhysicalDevices(inst, &dev_count, devs) == VK_SUCCESS);

	VkPhysicalDevice pdev = devs[0];
	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(pdev, &props);
	printf("  PhysicalDevice[0]: name='%s' vendor=0x%04x device=0x%04x api=%u.%u.%u\n",
	       props.deviceName, props.vendorID, props.deviceID,
	       VK_VERSION_MAJOR(props.apiVersion),
	       VK_VERSION_MINOR(props.apiVersion),
	       VK_VERSION_PATCH(props.apiVersion));

	VkPhysicalDeviceMemoryProperties mem_props;
	vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);
	printf("  MemoryTypes=%u Heaps=%u\n", mem_props.memoryTypeCount, mem_props.memoryHeapCount);

	uint32_t qf_count = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, NULL);
	assert(qf_count >= 1);
	VkQueueFamilyProperties qfs[8];
	if (qf_count > 8) qf_count = 8;
	vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, qfs);
	printf("  QueueFamilies=%u qf[0].flags=0x%x count=%u\n",
	       qf_count, qfs[0].queueFlags, qfs[0].queueCount);

	float prio = 1.0f;
	VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev = VK_NULL_HANDLE;
	r = vkCreateDevice(pdev, &dci, NULL, &dev);
	printf("  vkCreateDevice -> %d\n", r);
	assert(r == VK_SUCCESS);

	VkQueue queue = VK_NULL_HANDLE;
	vkGetDeviceQueue(dev, 0, 0, &queue);

	VkCommandPoolCreateInfo cpci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = 0,
	};
	VkCommandPool pool = VK_NULL_HANDLE;
	assert(vkCreateCommandPool(dev, &cpci, NULL, &pool) == VK_SUCCESS);

	/* --- Workload 2: Compute Dispatch --- */
	if (strcmp(mode, "all") == 0 || strcmp(mode, "compute") == 0) {
		printf("  [Workload: Compute] Building SSBO + Compute Pipeline...\n");
		VkBufferCreateInfo bci = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = 4096,
			.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		};
		VkBuffer buf = VK_NULL_HANDLE;
		assert(vkCreateBuffer(dev, &bci, NULL, &buf) == VK_SUCCESS);

		VkMemoryRequirements mreq;
		vkGetBufferMemoryRequirements(dev, buf, &mreq);
		VkMemoryAllocateInfo mai = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
			.allocationSize = mreq.size,
			.memoryTypeIndex = find_mem_type(&mem_props, mreq.memoryTypeBits,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
		};
		VkDeviceMemory mem = VK_NULL_HANDLE;
		assert(vkAllocateMemory(dev, &mai, NULL, &mem) == VK_SUCCESS);
		assert(vkBindBufferMemory(dev, buf, mem, 0) == VK_SUCCESS);

		void *mapped = NULL;
		assert(vkMapMemory(dev, mem, 0, 4096, 0, &mapped) == VK_SUCCESS);
		memset(mapped, 0, 4096);
		vkUnmapMemory(dev, mem);

		char spv_path[512];
		snprintf(spv_path, sizeof(spv_path), "%s/comp.spv", spv_dir);
		size_t spv_sz = 0;
		uint32_t *spv_code = load_spv(spv_path, &spv_sz);
		VkShaderModuleCreateInfo smci = {
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = spv_sz,
			.pCode = spv_code,
		};
		VkShaderModule cs_mod = VK_NULL_HANDLE;
		assert(vkCreateShaderModule(dev, &smci, NULL, &cs_mod) == VK_SUCCESS);
		free(spv_code);

		VkDescriptorSetLayoutBinding bind = {
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
		};
		VkDescriptorSetLayoutCreateInfo dslci = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = 1,
			.pBindings = &bind,
		};
		VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
		assert(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl) == VK_SUCCESS);

		VkPipelineLayoutCreateInfo plci = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &dsl,
		};
		VkPipelineLayout pl = VK_NULL_HANDLE;
		assert(vkCreatePipelineLayout(dev, &plci, NULL, &pl) == VK_SUCCESS);

		VkComputePipelineCreateInfo cpi = {
			.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
			.stage = {
				.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
				.stage = VK_SHADER_STAGE_COMPUTE_BIT,
				.module = cs_mod,
				.pName = "main",
			},
			.layout = pl,
		};
		VkPipeline pipe = VK_NULL_HANDLE;
		assert(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipe) == VK_SUCCESS);

		VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1 };
		VkDescriptorPoolCreateInfo dpci = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = 1,
			.poolSizeCount = 1,
			.pPoolSizes = &dps,
		};
		VkDescriptorPool dp = VK_NULL_HANDLE;
		assert(vkCreateDescriptorPool(dev, &dpci, NULL, &dp) == VK_SUCCESS);

		VkDescriptorSetAllocateInfo dsai = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = dp,
			.descriptorSetCount = 1,
			.pSetLayouts = &dsl,
		};
		VkDescriptorSet ds = VK_NULL_HANDLE;
		assert(vkAllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS);

		VkDescriptorBufferInfo dbi = { .buffer = buf, .offset = 0, .range = 4096 };
		VkWriteDescriptorSet wds = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = ds,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &dbi,
		};
		vkUpdateDescriptorSets(dev, 1, &wds, 0, NULL);

		VkCommandBufferAllocateInfo cbai = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1,
		};
		VkCommandBuffer cb = VK_NULL_HANDLE;
		assert(vkAllocateCommandBuffers(dev, &cbai, &cb) == VK_SUCCESS);

		VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		assert(vkBeginCommandBuffer(cb, &cbbi) == VK_SUCCESS);
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
		vkCmdDispatch(cb, 4, 2, 1);
		assert(vkEndCommandBuffer(cb) == VK_SUCCESS);

		VkSubmitInfo si = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &cb,
		};
		printf("    calling vkQueueSubmit...\n"); assert(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS); printf("    vkQueueSubmit returned, calling vkQueueWaitIdle...\n");
		assert(vkQueueWaitIdle(queue) == VK_SUCCESS);
		printf("  [Workload: Compute] vkQueueSubmit + vkQueueWaitIdle -> SUCCESS!\n");

		vkFreeCommandBuffers(dev, pool, 1, &cb);
		vkDestroyDescriptorPool(dev, dp, NULL);
		vkDestroyPipeline(dev, pipe, NULL);
		vkDestroyPipelineLayout(dev, pl, NULL);
		vkDestroyDescriptorSetLayout(dev, dsl, NULL);
		vkDestroyShaderModule(dev, cs_mod, NULL);
		vkDestroyBuffer(dev, buf, NULL);
		vkFreeMemory(dev, mem, NULL);
	}

	/* --- Workload 3: Graphics RenderPass & Triangle Draw --- */
	if (strcmp(mode, "all") == 0 || strcmp(mode, "graphics") == 0) {
		printf("  [Workload: Graphics] Building 64x64 RenderPass + Triangle Pipeline...\n");
		VkImageCreateInfo ici_img = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
			.imageType = VK_IMAGE_TYPE_2D,
			.format = VK_FORMAT_R8G8B8A8_UNORM,
			.extent = { 64, 64, 1 },
			.mipLevels = 1,
			.arrayLayers = 1,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.tiling = VK_IMAGE_TILING_OPTIMAL,
			.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		};
		VkImage img = VK_NULL_HANDLE;
		assert(vkCreateImage(dev, &ici_img, NULL, &img) == VK_SUCCESS);

		VkMemoryRequirements imreq;
		vkGetImageMemoryRequirements(dev, img, &imreq);
		VkMemoryAllocateInfo imai = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
			.allocationSize = imreq.size,
			.memoryTypeIndex = find_mem_type(&mem_props, imreq.memoryTypeBits,
				VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
		};
		VkDeviceMemory imem = VK_NULL_HANDLE;
		assert(vkAllocateMemory(dev, &imai, NULL, &imem) == VK_SUCCESS);
		assert(vkBindImageMemory(dev, img, imem, 0) == VK_SUCCESS);

		VkImageViewCreateInfo ivci = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.image = img,
			.viewType = VK_IMAGE_VIEW_TYPE_2D,
			.format = VK_FORMAT_R8G8B8A8_UNORM,
			.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
		};
		VkImageView iv = VK_NULL_HANDLE;
		assert(vkCreateImageView(dev, &ivci, NULL, &iv) == VK_SUCCESS);

		VkAttachmentDescription att = {
			.format = VK_FORMAT_R8G8B8A8_UNORM,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		};
		VkAttachmentReference color_ref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
		VkSubpassDescription subpass = {
			.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
			.colorAttachmentCount = 1,
			.pColorAttachments = &color_ref,
		};
		VkRenderPassCreateInfo rpci = {
			.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
			.attachmentCount = 1,
			.pAttachments = &att,
			.subpassCount = 1,
			.pSubpasses = &subpass,
		};
		VkRenderPass rp = VK_NULL_HANDLE;
		assert(vkCreateRenderPass(dev, &rpci, NULL, &rp) == VK_SUCCESS);

		VkFramebufferCreateInfo fbci = {
			.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
			.renderPass = rp,
			.attachmentCount = 1,
			.pAttachments = &iv,
			.width = 64,
			.height = 64,
			.layers = 1,
		};
		VkFramebuffer fb = VK_NULL_HANDLE;
		assert(vkCreateFramebuffer(dev, &fbci, NULL, &fb) == VK_SUCCESS);

		char vpath[512], fpath[512];
		snprintf(vpath, sizeof(vpath), "%s/vert.spv", spv_dir);
		snprintf(fpath, sizeof(fpath), "%s/frag.spv", spv_dir);
		size_t vsz = 0, fsz = 0;
		uint32_t *vcode = load_spv(vpath, &vsz);
		uint32_t *fcode = load_spv(fpath, &fsz);

		VkShaderModuleCreateInfo vsm = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = vsz, .pCode = vcode };
		VkShaderModuleCreateInfo fsm = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = fsz, .pCode = fcode };
		VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
		assert(vkCreateShaderModule(dev, &vsm, NULL, &vs_mod) == VK_SUCCESS);
		assert(vkCreateShaderModule(dev, &fsm, NULL, &fs_mod) == VK_SUCCESS);
		free(vcode);
		free(fcode);

		VkPipelineLayoutCreateInfo gplci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
		VkPipelineLayout gpl = VK_NULL_HANDLE;
		assert(vkCreatePipelineLayout(dev, &gplci, NULL, &gpl) == VK_SUCCESS);

		VkPipelineShaderStageCreateInfo stages[2] = {
			{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main" },
			{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs_mod, .pName = "main" },
		};
		VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
		VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
		VkViewport vp = { 0, 0, 64.0f, 64.0f, 0.0f, 1.0f };
		VkRect2D sc = { {0, 0}, {64, 64} };
		VkPipelineViewportStateCreateInfo vps = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc };
		VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .lineWidth = 1.0f };
		VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
		VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xF };
		VkPipelineColorBlendStateCreateInfo cb_st = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba };

		VkGraphicsPipelineCreateInfo gpci = {
			.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.stageCount = 2,
			.pStages = stages,
			.pVertexInputState = &vi,
			.pInputAssemblyState = &ia,
			.pViewportState = &vps,
			.pRasterizationState = &rs,
			.pMultisampleState = &ms,
			.pColorBlendState = &cb_st,
			.layout = gpl,
			.renderPass = rp,
			.subpass = 0,
		};
		VkPipeline gpipe = VK_NULL_HANDLE;
		assert(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &gpipe) == VK_SUCCESS);

		VkCommandBufferAllocateInfo cbai = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1,
		};
		VkCommandBuffer cb = VK_NULL_HANDLE;
		assert(vkAllocateCommandBuffers(dev, &cbai, &cb) == VK_SUCCESS);

		VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		assert(vkBeginCommandBuffer(cb, &cbbi) == VK_SUCCESS);
		VkClearValue cv = { .color = { .float32 = { 0.1f, 0.2f, 0.3f, 1.0f } } };
		VkRenderPassBeginInfo rpbi = {
			.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
			.renderPass = rp,
			.framebuffer = fb,
			.renderArea = { {0, 0}, {64, 64} },
			.clearValueCount = 1,
			.pClearValues = &cv,
		};
		vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe);
		vkCmdDraw(cb, 3, 1, 0, 0);
		vkCmdEndRenderPass(cb);
		assert(vkEndCommandBuffer(cb) == VK_SUCCESS);

		VkSubmitInfo si = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &cb,
		};
		printf("    calling vkQueueSubmit...\n"); assert(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS); printf("    vkQueueSubmit returned, calling vkQueueWaitIdle...\n");
		assert(vkQueueWaitIdle(queue) == VK_SUCCESS);
		printf("  [Workload: Graphics] vkCmdDraw(3) + vkQueueSubmit + vkQueueWaitIdle -> SUCCESS!\n");

		vkFreeCommandBuffers(dev, pool, 1, &cb);
		vkDestroyPipeline(dev, gpipe, NULL);
		vkDestroyPipelineLayout(dev, gpl, NULL);
		vkDestroyShaderModule(dev, vs_mod, NULL);
		vkDestroyShaderModule(dev, fs_mod, NULL);
		vkDestroyFramebuffer(dev, fb, NULL);
		vkDestroyRenderPass(dev, rp, NULL);
		vkDestroyImageView(dev, iv, NULL);
		vkDestroyImage(dev, img, NULL);
		vkFreeMemory(dev, imem, NULL);
	}

	vkDestroyCommandPool(dev, pool, NULL);
	vkDestroyDevice(dev, NULL);
	vkDestroyInstance(inst, NULL);
	printf("PASS: vk_panfrost_e2e_sample (mode=%s)\n", mode);
	return 0;
}
