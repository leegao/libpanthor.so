#include "vulkend_runtime_internal.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace vulkend::rt {

namespace {

constexpr size_t kDefaultArenaBytes = 16u * 1024u * 1024u;
constexpr uint32_t kMaxSrtSsboBindings = 16u;

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

struct FaultFeedbackHeader {
    uint32_t fault_count;
    uint32_t fault_type;
    uint32_t fault_va_lo;
    uint32_t fault_va_hi;
};

} // namespace

bool VulkanRuntime::load_icd(const char *override_path) {
    const char *candidates[5] = {
        override_path,
        std::getenv("VULKEND_HOST_ICD"),
        "/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so",
        "/usr/lib/aarch64-linux-gnu/libvulkan_lvp.so",
        "libvulkan_lvp.so",
    };

    for (const char *path : candidates) {
        if (!path || !path[0]) continue;
        void *dl = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!dl) continue;
        auto get_ip = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            dlsym(dl, "vk_icdGetInstanceProcAddr"));
        if (!get_ip) {
            get_ip = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
                dlsym(dl, "vkGetInstanceProcAddr"));
        }
        if (!get_ip) {
            dlclose(dl);
            continue;
        }
        vk_.icd_dl = dl;
        vk_.get_inst_proc = get_ip;
        break;
    }

    if (!vk_.icd_dl || !vk_.get_inst_proc) return false;

    vk_.create_instance = reinterpret_cast<PFN_vkCreateInstance>(
        vk_.get_inst_proc(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!vk_.create_instance) return false;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "libpanthor-vulkend";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    if (vk_.create_instance(&ici, nullptr, &instance_) != VK_SUCCESS ||
        instance_ == VK_NULL_HANDLE) {
        return false;
    }

#define LOAD_INST(field, name) \
    vk_.field = reinterpret_cast<decltype(vk_.field)>(vk_.get_inst_proc(instance_, name))

    LOAD_INST(destroy_instance, "vkDestroyInstance");
    LOAD_INST(enum_phys_devs, "vkEnumeratePhysicalDevices");
    LOAD_INST(get_phys_props, "vkGetPhysicalDeviceProperties");
    LOAD_INST(get_mem_props, "vkGetPhysicalDeviceMemoryProperties");
    LOAD_INST(get_qf_props, "vkGetPhysicalDeviceQueueFamilyProperties");
    LOAD_INST(create_device, "vkCreateDevice");
    LOAD_INST(get_dev_proc, "vkGetDeviceProcAddr");
#undef LOAD_INST

    return vk_.destroy_instance && vk_.enum_phys_devs && vk_.create_device && vk_.get_dev_proc;
}

bool VulkanRuntime::create_device() {
    uint32_t dev_count = 0;
    if (vk_.enum_phys_devs(instance_, &dev_count, nullptr) != VK_SUCCESS || dev_count == 0) {
        return false;
    }
    std::vector<VkPhysicalDevice> pdevs(dev_count);
    if (vk_.enum_phys_devs(instance_, &dev_count, pdevs.data()) != VK_SUCCESS) {
        return false;
    }
    phys_dev_ = pdevs[0];

    uint32_t qf_count = 0;
    vk_.get_qf_props(phys_dev_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qf_count);
    vk_.get_qf_props(phys_dev_, &qf_count, qprops.data());

    queue_family_ = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qprops[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) != 0) {
            queue_family_ = i;
            break;
        }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkPhysicalDeviceDynamicRenderingFeatures dr_feat{};
    dr_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dr_feat.dynamicRendering = VK_TRUE;

    VkPhysicalDeviceTimelineSemaphoreFeatures ts_feat{};
    ts_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    ts_feat.timelineSemaphore = VK_TRUE;
    ts_feat.pNext = &dr_feat;

    VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat{};
    bda_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    bda_feat.bufferDeviceAddress = VK_TRUE;
    bda_feat.pNext = &ts_feat;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &bda_feat;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    if (vk_.create_device(phys_dev_, &dci, nullptr, &device_) == VK_SUCCESS) {
        has_bda_ = true;
        has_timeline_sem_ = true;
        has_dynamic_rendering_ = true;
    } else {
        ts_feat.pNext = nullptr;
        if (vk_.create_device(phys_dev_, &dci, nullptr, &device_) == VK_SUCCESS) {
            has_bda_ = true;
            has_timeline_sem_ = true;
            has_dynamic_rendering_ = false;
        } else {
            dci.pNext = nullptr;
            if (vk_.create_device(phys_dev_, &dci, nullptr, &device_) != VK_SUCCESS) {
                return false;
            }
            has_bda_ = false;
            has_timeline_sem_ = false;
            has_dynamic_rendering_ = false;
        }
    }

#define LOAD_DEV(field, name) \
    vk_.field = reinterpret_cast<decltype(vk_.field)>(vk_.get_dev_proc(device_, name))

    LOAD_DEV(destroy_device, "vkDestroyDevice");
    LOAD_DEV(get_queue, "vkGetDeviceQueue");
    LOAD_DEV(queue_submit, "vkQueueSubmit");
    LOAD_DEV(queue_wait_idle, "vkQueueWaitIdle");
    LOAD_DEV(device_wait_idle, "vkDeviceWaitIdle");
    LOAD_DEV(create_buffer, "vkCreateBuffer");
    LOAD_DEV(destroy_buffer, "vkDestroyBuffer");
    LOAD_DEV(get_buf_mem_req, "vkGetBufferMemoryRequirements");
    LOAD_DEV(alloc_mem, "vkAllocateMemory");
    LOAD_DEV(free_mem, "vkFreeMemory");
    LOAD_DEV(bind_buf_mem, "vkBindBufferMemory");
    LOAD_DEV(map_mem, "vkMapMemory");
    LOAD_DEV(unmap_mem, "vkUnmapMemory");
    LOAD_DEV(get_buf_bda, "vkGetBufferDeviceAddress");
    LOAD_DEV(create_image, "vkCreateImage");
    LOAD_DEV(destroy_image, "vkDestroyImage");
    LOAD_DEV(get_img_mem_req, "vkGetImageMemoryRequirements");
    LOAD_DEV(bind_img_mem, "vkBindImageMemory");
    LOAD_DEV(create_image_view, "vkCreateImageView");
    LOAD_DEV(destroy_image_view, "vkDestroyImageView");
    LOAD_DEV(create_sampler, "vkCreateSampler");
    LOAD_DEV(destroy_sampler, "vkDestroySampler");
    LOAD_DEV(create_shader_module, "vkCreateShaderModule");
    LOAD_DEV(destroy_shader_module, "vkDestroyShaderModule");
    LOAD_DEV(create_desc_set_layout, "vkCreateDescriptorSetLayout");
    LOAD_DEV(destroy_desc_set_layout, "vkDestroyDescriptorSetLayout");
    LOAD_DEV(create_pipeline_layout, "vkCreatePipelineLayout");
    LOAD_DEV(destroy_pipeline_layout, "vkDestroyPipelineLayout");
    LOAD_DEV(create_pipeline_cache, "vkCreatePipelineCache");
    LOAD_DEV(destroy_pipeline_cache, "vkDestroyPipelineCache");
    LOAD_DEV(create_compute_pipelines, "vkCreateComputePipelines");
    LOAD_DEV(create_graphics_pipelines, "vkCreateGraphicsPipelines");
    LOAD_DEV(destroy_pipeline, "vkDestroyPipeline");
    LOAD_DEV(create_desc_pool, "vkCreateDescriptorPool");
    LOAD_DEV(destroy_desc_pool, "vkDestroyDescriptorPool");
    LOAD_DEV(alloc_desc_sets, "vkAllocateDescriptorSets");
    LOAD_DEV(reset_desc_pool, "vkResetDescriptorPool");
    LOAD_DEV(update_desc_sets, "vkUpdateDescriptorSets");
    LOAD_DEV(create_cmd_pool, "vkCreateCommandPool");
    LOAD_DEV(destroy_cmd_pool, "vkDestroyCommandPool");
    LOAD_DEV(alloc_cmd_bufs, "vkAllocateCommandBuffers");
    LOAD_DEV(free_cmd_bufs, "vkFreeCommandBuffers");
    LOAD_DEV(begin_cmd_buf, "vkBeginCommandBuffer");
    LOAD_DEV(end_cmd_buf, "vkEndCommandBuffer");
    LOAD_DEV(reset_cmd_pool, "vkResetCommandPool");
    LOAD_DEV(cmd_bind_pipeline, "vkCmdBindPipeline");
    LOAD_DEV(cmd_bind_desc_sets, "vkCmdBindDescriptorSets");
    LOAD_DEV(cmd_dispatch, "vkCmdDispatch");
    LOAD_DEV(cmd_pipeline_barrier, "vkCmdPipelineBarrier");
    LOAD_DEV(cmd_copy_buf_to_img, "vkCmdCopyBufferToImage");
    LOAD_DEV(cmd_copy_img_to_buf, "vkCmdCopyImageToBuffer");
    LOAD_DEV(cmd_begin_rendering, "vkCmdBeginRendering");
    if (!vk_.cmd_begin_rendering) {
        LOAD_DEV(cmd_begin_rendering, "vkCmdBeginRenderingKHR");
    }
    LOAD_DEV(cmd_end_rendering, "vkCmdEndRendering");
    if (!vk_.cmd_end_rendering) {
        LOAD_DEV(cmd_end_rendering, "vkCmdEndRenderingKHR");
    }
    LOAD_DEV(cmd_set_viewport, "vkCmdSetViewport");
    LOAD_DEV(cmd_set_scissor, "vkCmdSetScissor");
    LOAD_DEV(cmd_bind_vertex_buffers, "vkCmdBindVertexBuffers");
    LOAD_DEV(cmd_bind_index_buffer, "vkCmdBindIndexBuffer");
    LOAD_DEV(cmd_draw, "vkCmdDraw");
    LOAD_DEV(cmd_draw_indexed, "vkCmdDrawIndexed");
    LOAD_DEV(create_fence, "vkCreateFence");
    LOAD_DEV(destroy_fence, "vkDestroyFence");
    LOAD_DEV(wait_for_fences, "vkWaitForFences");
    LOAD_DEV(reset_fences, "vkResetFences");
    LOAD_DEV(create_semaphore, "vkCreateSemaphore");
    LOAD_DEV(destroy_semaphore, "vkDestroySemaphore");
    LOAD_DEV(get_sem_counter, "vkGetSemaphoreCounterValue");
    LOAD_DEV(wait_semaphores, "vkWaitSemaphores");
#undef LOAD_DEV

    vk_.get_queue(device_, queue_family_, 0, &queue_);

    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = queue_family_;
    if (vk_.create_cmd_pool(device_, &cp_ci, nullptr, &cmd_pool_) != VK_SUCCESS) {
        return false;
    }

    VkPipelineCacheCreateInfo pc_ci{};
    pc_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    if (vk_.create_pipeline_cache(device_, &pc_ci, nullptr, &pipe_cache_) != VK_SUCCESS) {
        return false;
    }

    if (has_timeline_sem_ && vk_.create_semaphore) {
        VkSemaphoreTypeCreateInfo st_ci{};
        st_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        st_ci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        st_ci.initialValue = 0;

        VkSemaphoreCreateInfo s_ci{};
        s_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        s_ci.pNext = &st_ci;
        if (vk_.create_semaphore(device_, &s_ci, nullptr, &timeline_sem_) != VK_SUCCESS) {
            has_timeline_sem_ = false;
            timeline_sem_ = VK_NULL_HANDLE;
        }
    }

    return true;
}

uint32_t VulkanRuntime::find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties mp{};
    vk_.get_mem_props(phys_dev_, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0 &&
            (mp.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool VulkanRuntime::init_arena(size_t bytes) {
    size_t cap = bytes ? bytes : kDefaultArenaBytes;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = cap;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (has_bda_) {
        bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vk_.create_buffer(device_, &bci, nullptr, &arena_.slab_buf) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    vk_.get_buf_mem_req(device_, arena_.slab_buf, &req);
    uint32_t mt = find_mem_type(
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) return false;

    VkMemoryAllocateFlagsInfo afi{};
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (has_bda_) mai.pNext = &afi;

    if (vk_.alloc_mem(device_, &mai, nullptr, &arena_.slab_mem) != VK_SUCCESS) {
        return false;
    }
    if (vk_.bind_buf_mem(device_, arena_.slab_buf, arena_.slab_mem, 0) != VK_SUCCESS) {
        return false;
    }
    if (vk_.map_mem(device_, arena_.slab_mem, 0, cap, 0, &arena_.slab_mapped) != VK_SUCCESS) {
        return false;
    }

    if (has_bda_ && vk_.get_buf_bda) {
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = arena_.slab_buf;
        arena_.slab_bda = vk_.get_buf_bda(device_, &bdai);
    }

    arena_.capacity = cap;
    arena_.head = 0;
    arena_.tail = 0;
    arena_.current_batch_id = 1;
    return true;
}

bool VulkanRuntime::init_compute_descriptors() {
    /*
     * Set 0 (System & Sideband):
     *   Binding 0 = Stage FAU SSBO/UBO (up to 256 words, Pages 0..3)
     *   Binding 1 = BDA Radix / Fault Feedback SSBO (FaultFeedbackHeader)
     *   Binding 2 = WLS/TLS Backing Buffer
     */
    VkDescriptorSetLayoutBinding s0_bindings[3] = {};
    for (uint32_t i = 0; i < 3; ++i) {
        s0_bindings[i].binding = i;
        s0_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        s0_bindings[i].descriptorCount = 1;
        s0_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo s0_ci{};
    s0_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    s0_ci.bindingCount = 3;
    s0_ci.pBindings = s0_bindings;
    if (vk_.create_desc_set_layout(device_, &s0_ci, nullptr, &set0_layout_) != VK_SUCCESS) {
        return false;
    }

    /* Set 1: SRT Buffer SSBO bindings (0..15) */
    VkDescriptorSetLayoutBinding s1_bindings[kMaxSrtSsboBindings] = {};
    for (uint32_t i = 0; i < kMaxSrtSsboBindings; ++i) {
        s1_bindings[i].binding = i;
        s1_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        s1_bindings[i].descriptorCount = 1;
        s1_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo s1_ci{};
    s1_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    s1_ci.bindingCount = kMaxSrtSsboBindings;
    s1_ci.pBindings = s1_bindings;
    if (vk_.create_desc_set_layout(device_, &s1_ci, nullptr, &set1_layout_) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetLayout layouts[2] = {set0_layout_, set1_layout_};
    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 2;
    pl_ci.pSetLayouts = layouts;
    if (vk_.create_pipeline_layout(device_, &pl_ci, nullptr, &compute_layout_) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorPoolSize pool_sizes[3] = {};
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_sizes[0].descriptorCount = 128u * (3u + kMaxSrtSsboBindings);
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    pool_sizes[1].descriptorCount = 128u * VULKEND_MAX_GFX_TEXTURES;
    pool_sizes[2].type = VK_DESCRIPTOR_TYPE_SAMPLER;
    pool_sizes[2].descriptorCount = 128u * VULKEND_MAX_GFX_SAMPLERS;

    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dp_ci.maxSets = 256u;
    dp_ci.poolSizeCount = 3;
    dp_ci.pPoolSizes = pool_sizes;
    if (vk_.create_desc_pool(device_, &dp_ci, nullptr, &desc_pool_) != VK_SUCCESS) {
        return false;
    }

    return true;
}

bool VulkanRuntime::init_graphics_descriptors() {
    /*
     * Graphics Set 0:
     *   Binding 0 = Vertex FAU SSBO (up to 256 words, Pages 0..3)
     *   Binding 1 = Fragment FAU SSBO (up to 256 words, Pages 0..3)
     *   Binding 2 = Fault Feedback SSBO
     */
    VkDescriptorSetLayoutBinding s0[3] = {};
    for (uint32_t i = 0; i < 3; ++i) {
        s0[i].binding = i;
        s0[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        s0[i].descriptorCount = 1;
        s0[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo s0_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    s0_ci.bindingCount = 3;
    s0_ci.pBindings = s0;
    if (vk_.create_desc_set_layout(device_, &s0_ci, nullptr, &gfx_set0_layout_) != VK_SUCCESS) {
        return false;
    }

    /*
     * Graphics Set 2 (Decoupled Mali Texture & Sampler Arrays):
     *   Binding 0 = SAMPLED_IMAGE[VULKEND_MAX_GFX_TEXTURES]
     *   Binding 1 = SAMPLER[VULKEND_MAX_GFX_SAMPLERS]
     */
    VkDescriptorSetLayoutBinding s2[2] = {};
    s2[0].binding = 0;
    s2[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    s2[0].descriptorCount = VULKEND_MAX_GFX_TEXTURES;
    s2[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    s2[1].binding = 1;
    s2[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    s2[1].descriptorCount = VULKEND_MAX_GFX_SAMPLERS;
    s2[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo s2_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    s2_ci.bindingCount = 2;
    s2_ci.pBindings = s2;
    if (vk_.create_desc_set_layout(device_, &s2_ci, nullptr, &gfx_set2_layout_) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetLayout layouts[3] = {gfx_set0_layout_, set1_layout_, gfx_set2_layout_};
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount = 3;
    pl_ci.pSetLayouts = layouts;
    if (vk_.create_pipeline_layout(device_, &pl_ci, nullptr, &graphics_layout_) != VK_SUCCESS) {
        return false;
    }
    return true;
}

bool VulkanRuntime::init(const vulkend_config_t *cfg, struct vulkend_mem *mem) {
    if (!cfg) return false;
    cfg_ = *cfg;
    mem_ = mem;

    if (!load_icd(cfg->host_icd_path)) return false;
    if (!create_device()) return false;
    if (!init_arena(cfg->transient_arena_bytes)) return false;
    if (!init_compute_descriptors()) return false;
    if (!init_graphics_descriptors()) return false;

    shader_cache_.init(&vk_, device_, pipe_cache_, compute_layout_, graphics_layout_, 256u);
    return true;
}

void VulkanRuntime::destroy() {
    std::lock_guard<std::mutex> lock(exec_mu_);
    shader_cache_.destroy();
    if (vk_.device_wait_idle && device_ != VK_NULL_HANDLE) {
        vk_.device_wait_idle(device_);
    }
    if (arena_.slab_mapped && vk_.unmap_mem && arena_.slab_mem != VK_NULL_HANDLE) {
        vk_.unmap_mem(device_, arena_.slab_mem);
        arena_.slab_mapped = nullptr;
    }
    if (arena_.slab_buf != VK_NULL_HANDLE) vk_.destroy_buffer(device_, arena_.slab_buf, nullptr);
    if (arena_.slab_mem != VK_NULL_HANDLE) vk_.free_mem(device_, arena_.slab_mem, nullptr);
    if (timeline_sem_ != VK_NULL_HANDLE) vk_.destroy_semaphore(device_, timeline_sem_, nullptr);
    if (desc_pool_ != VK_NULL_HANDLE) vk_.destroy_desc_pool(device_, desc_pool_, nullptr);
    if (graphics_layout_ != VK_NULL_HANDLE) vk_.destroy_pipeline_layout(device_, graphics_layout_, nullptr);
    if (gfx_set2_layout_ != VK_NULL_HANDLE) vk_.destroy_desc_set_layout(device_, gfx_set2_layout_, nullptr);
    if (gfx_set0_layout_ != VK_NULL_HANDLE) vk_.destroy_desc_set_layout(device_, gfx_set0_layout_, nullptr);
    if (compute_layout_ != VK_NULL_HANDLE) vk_.destroy_pipeline_layout(device_, compute_layout_, nullptr);
    if (set0_layout_ != VK_NULL_HANDLE) vk_.destroy_desc_set_layout(device_, set0_layout_, nullptr);
    if (set1_layout_ != VK_NULL_HANDLE) vk_.destroy_desc_set_layout(device_, set1_layout_, nullptr);
    if (pipe_cache_ != VK_NULL_HANDLE) vk_.destroy_pipeline_cache(device_, pipe_cache_, nullptr);
    if (cmd_pool_ != VK_NULL_HANDLE) vk_.destroy_cmd_pool(device_, cmd_pool_, nullptr);
    if (device_ != VK_NULL_HANDLE) vk_.destroy_device(device_, nullptr);
    if (instance_ != VK_NULL_HANDLE) vk_.destroy_instance(instance_, nullptr);
    if (vk_.icd_dl) {
        dlclose(vk_.icd_dl);
        vk_.icd_dl = nullptr;
    }
}

bool VulkanRuntime::arena_alloc(size_t size, size_t align,
                                ArenaAllocation *out_alloc, vulkend_stats_t *stats) {
    if (!out_alloc || arena_.slab_buf == VK_NULL_HANDLE) return false;
    size_t a = std::max<size_t>(align, 64u);
    size_t sz = std::max<size_t>(size, 64u);

    size_t aligned_head = align_up(static_cast<size_t>(arena_.head), a);
    if (aligned_head + sz > static_cast<size_t>(arena_.capacity)) {
        /* Wrap ring to 0 if tail allows, or reclaim completed batches. */
        arena_reclaim_completed(stats);
        aligned_head = align_up(static_cast<size_t>(arena_.head), a);
        if (aligned_head + sz > static_cast<size_t>(arena_.capacity)) {
            if (sz <= static_cast<size_t>(arena_.tail) || arena_.pending.empty()) {
                aligned_head = 0;
            } else {
                return false;
            }
        }
    }

    arena_.head = aligned_head + sz;
    out_alloc->buffer = arena_.slab_buf;
    out_alloc->offset = aligned_head;
    out_alloc->size = sz;
    out_alloc->cpu_ptr = static_cast<uint8_t *>(arena_.slab_mapped) + aligned_head;
    out_alloc->bda = arena_.slab_bda ? (arena_.slab_bda + aligned_head) : 0;
    out_alloc->batch_id = arena_.current_batch_id;
    if (stats) stats->arena_alloc_bytes += sz;
    return true;
}

void VulkanRuntime::arena_commit_batch(uint64_t timeline_value) {
    FrameArena::PendingBatch b{};
    b.batch_id = arena_.current_batch_id++;
    b.timeline_value = timeline_value;
    b.end_offset = arena_.head;
    arena_.pending.push_back(b);
}

void VulkanRuntime::arena_reclaim_completed(vulkend_stats_t *stats) {
    if (arena_.pending.empty()) {
        arena_.tail = arena_.head;
        return;
    }
    uint64_t completed = 0;
    if (has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE && vk_.get_sem_counter) {
        if (vk_.get_sem_counter(device_, timeline_sem_, &completed) != VK_SUCCESS) {
            return;
        }
    } else {
        completed = UINT64_MAX;
    }

    while (!arena_.pending.empty() && arena_.pending.front().timeline_value <= completed) {
        arena_.tail = arena_.pending.front().end_offset;
        arena_.pending.pop_front();
        if (stats) stats->arena_reclaimed_batches++;
    }
    if (arena_.pending.empty()) {
        arena_.head = 0;
        arena_.tail = 0;
    }
}

bool VulkanRuntime::submit_and_wait_timeline(VkCommandBuffer cmd, uint64_t *out_val) {
    uint64_t sig_val = timeline_next_++;
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vk_.create_fence(device_, &fci, nullptr, &fence) != VK_SUCCESS) return false;

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    VkTimelineSemaphoreSubmitInfo tsi{};
    if (has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE) {
        tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &sig_val;
        si.pNext = &tsi;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &timeline_sem_;
    }

    VkResult vr = vk_.queue_submit(queue_, 1, &si, fence);
    if (vr == VK_SUCCESS) {
        vr = vk_.wait_for_fences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
    }
    vk_.destroy_fence(device_, fence, nullptr);
    if (out_val) *out_val = sig_val;
    return vr == VK_SUCCESS;
}

bool VulkanRuntime::exec_compute(const vulkend::gpu::DecodedComputeJob &job,
                                 vulkend_stats_t *stats,
                                 vulkend_fault_cb_t fault_cb,
                                 void *fault_user) {
    std::lock_guard<std::mutex> lock(exec_mu_);

    /* Check if direct software provider (src/nterp) is requested and available */
    if (cfg_.mode == VULKEND_MODE_NTERP_ONLY) {
        vulkend_dispatch_ctx_t dctx{};
        dctx.as_nr = job.as_nr;
        dctx.gpu_arch = job.gpu_arch;
        std::memcpy(dctx.wg_count, job.wg_count, sizeof(dctx.wg_count));
        std::memcpy(dctx.wg_size, job.wg_size, sizeof(dctx.wg_size));
        dctx.code = job.spd.code.data();
        dctx.code_bytes = job.spd.code.size();
        dctx.code_hash = job.spd.code_hash;
        dctx.fau_words = job.fau.words;
        dctx.fau_word_count = job.fau.word_count;
        dctx.wls_size_bytes = job.tsd.wls_size_bytes;
        dctx.tls_size_bytes = job.tsd.tls_size_bytes;
        dctx.mem = mem_;

        for (const auto &prov : shader_cache_.providers()) {
            if (prov.ops.execute_direct) {
                return prov.ops.execute_direct(prov.ctx, &dctx) == 0;
            }
        }
        return false;
    }

    vulkend_shader_request_t req{};
    req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    req.gpu_arch = job.gpu_arch;
    req.stage = VULKEND_STAGE_COMPUTE;
    req.code = job.spd.code.data();
    req.code_bytes = job.spd.code.size();
    req.code_hash = job.spd.code_hash;
    req.spd_preload_mask = job.spd.preload_mask;
    std::memcpy(req.workgroup_size, job.wg_size, sizeof(req.workgroup_size));
    req.fau_word_count = job.fau.word_count;
    req.wls_size_bytes = job.tsd.wls_size_bytes;
    req.tls_size_bytes = job.tsd.tls_size_bytes;
    req.max_srt_tables = static_cast<uint32_t>(job.srt_tables.size());
    req.enable_bda_xlate_hook = has_bda_;

    CachedComputePso pso{};
    bool illegal_enc = false;
    uint64_t state_hash = static_cast<uint64_t>(job.gpu_arch) ^
                          (static_cast<uint64_t>(job.fau.word_count) << 16);
    if (!shader_cache_.get_or_create_compute(&req, state_hash, &pso, stats, &illegal_enc)) {
        if (illegal_enc) {
            vulkend::gpu::raise_fault(mem_, fault_cb, fault_user,
                                      VULKEND_FAULT_INSTR_INVALID_ENC,
                                      VULKEND_FAULT_ACCESS_EXEC, job.as_nr, 3,
                                      job.spd.binary_va, 0, 0,
                                      "Illegal Valhall instruction encoding");
        }
        return false;
    }

    /* Stage FAU (up to 256 words), Fault Feedback SSBO, and WLS/TLS into Arena */
    ArenaAllocation fau_alloc{};
    ArenaAllocation fault_alloc{};
    ArenaAllocation wls_alloc{};
    if (!arena_alloc(std::max<size_t>(job.fau.word_count * 4u, 64u), 64u, &fau_alloc, stats) ||
        !arena_alloc(sizeof(FaultFeedbackHeader), 64u, &fault_alloc, stats) ||
        !arena_alloc(std::max<size_t>(job.tsd.wls_size_bytes, 64u), 64u, &wls_alloc, stats)) {
        return false;
    }

    if (job.fau.word_count > 0) {
        std::memcpy(fau_alloc.cpu_ptr, job.fau.words, job.fau.word_count * sizeof(uint32_t));
    } else {
        std::memset(fau_alloc.cpu_ptr, 0, fau_alloc.size);
    }
    std::memset(fault_alloc.cpu_ptr, 0, sizeof(FaultFeedbackHeader));
    std::memset(wls_alloc.cpu_ptr, 0, wls_alloc.size);

    /* Gather SRT SSBO buffers through LPAE validation into Arena shadow slices */
    struct BoundSsbo {
        uint64_t guest_va = 0;
        size_t size_bytes = 0;
        ArenaAllocation alloc{};
    };
    std::vector<BoundSsbo> ssbos;
    for (const auto &tbl : job.srt_tables) {
        for (const auto &buf : tbl.buffers) {
            if (ssbos.size() >= kMaxSrtSsboBindings) break;
            if (buf.address == 0 || buf.size_bytes == 0) continue;
            BoundSsbo b{};
            b.guest_va = buf.address;
            b.size_bytes = static_cast<size_t>(buf.size_bytes);
            if (!arena_alloc(b.size_bytes, 64u, &b.alloc, stats)) return false;
            if (!vulkend_mem_read(mem_, job.as_nr, b.guest_va, b.alloc.cpu_ptr,
                                  b.size_bytes, VULKEND_ACCESS_READ).ok) {
                return false;
            }
            if (has_bda_ && b.alloc.bda != 0) {
                vulkend_mem_bda_register(mem_, job.as_nr, b.guest_va, b.size_bytes,
                                         b.alloc.bda,
                                         VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
            }
            ssbos.push_back(b);
        }
    }

    vk_.reset_desc_pool(device_, desc_pool_, 0);
    VkDescriptorSetLayout layouts[2] = {set0_layout_, set1_layout_};
    VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSetAllocateInfo ds_ai{};
    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_ai.descriptorPool = desc_pool_;
    ds_ai.descriptorSetCount = 2;
    ds_ai.pSetLayouts = layouts;
    if (vk_.alloc_desc_sets(device_, &ds_ai, sets) != VK_SUCCESS) return false;

    std::vector<VkDescriptorBufferInfo> buf_infos;
    std::vector<VkWriteDescriptorSet> writes;
    buf_infos.reserve(3u + kMaxSrtSsboBindings);
    writes.reserve(3u + kMaxSrtSsboBindings);

    auto push_write = [&](VkDescriptorSet dst_set, uint32_t binding, const ArenaAllocation &a) {
        VkDescriptorBufferInfo bi{};
        bi.buffer = a.buffer;
        bi.offset = a.offset;
        bi.range = a.size;
        buf_infos.push_back(bi);

        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = dst_set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &buf_infos.back();
        writes.push_back(w);
    };

    push_write(sets[0], 0, fau_alloc);
    push_write(sets[0], 1, fault_alloc);
    push_write(sets[0], 2, wls_alloc);
    for (uint32_t i = 0; i < kMaxSrtSsboBindings; ++i) {
        const ArenaAllocation &a = (i < ssbos.size()) ? ssbos[i].alloc : fau_alloc;
        push_write(sets[1], i, a);
    }
    vk_.update_desc_sets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    vk_.reset_cmd_pool(device_, cmd_pool_, 0);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = cmd_pool_;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 1;
    if (vk_.alloc_cmd_bufs(device_, &cb_ai, &cmd) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk_.begin_cmd_buf(cmd, &bi) != VK_SUCCESS) return false;

    vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso.pipeline);
    vk_.cmd_bind_desc_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute_layout_,
                           0, 2, sets, 0, nullptr);
    vk_.cmd_dispatch(cmd, job.wg_count[0], job.wg_count[1], job.wg_count[2]);

    if (vk_.end_cmd_buf(cmd) != VK_SUCCESS) return false;

    uint64_t done_val = 0;
    if (!submit_and_wait_timeline(cmd, &done_val)) return false;

    /* Check Fault Feedback SSBO (Set 0, Binding 1) for indirect BDA faults */
    const auto *ff = static_cast<const FaultFeedbackHeader *>(fault_alloc.cpu_ptr);
    if (ff->fault_count > 0) {
        uint64_t fva = static_cast<uint64_t>(ff->fault_va_lo) |
                       (static_cast<uint64_t>(ff->fault_va_hi) << 32);
        vulkend_fault_kind_t fkind = (ff->fault_type == VULKEND_FAULT_MMU_PERMISSION)
                                         ? VULKEND_FAULT_MMU_PERMISSION
                                         : VULKEND_FAULT_MMU_TRANSLATION;
        vulkend::gpu::raise_fault(mem_, fault_cb, fault_user, fkind,
                                  VULKEND_FAULT_ACCESS_WRITE, job.as_nr, 3, fva, 0, 0,
                                  "Shader indirect BDA fault via Fault Feedback SSBO");
        arena_commit_batch(done_val);
        arena_reclaim_completed(stats);
        return false;
    }

    /* Scatter modified SSBOs back to guest memory through LPAE write validation */
    for (const auto &b : ssbos) {
        if (!vulkend_mem_write(mem_, job.as_nr, b.guest_va, b.alloc.cpu_ptr, b.size_bytes).ok) {
            arena_commit_batch(done_val);
            arena_reclaim_completed(stats);
            return false;
        }
    }

    arena_commit_batch(done_val);
    arena_reclaim_completed(stats);
    return true;
}

int VulkanRuntime::flush_cache2(uint32_t flush_flags) {
    (void)flush_flags;
    std::lock_guard<std::mutex> lock(exec_mu_);
    if (vk_.queue_wait_idle && queue_ != VK_NULL_HANDLE) {
        vk_.queue_wait_idle(queue_);
    }
    return 0;
}

int VulkanRuntime::sync_signal(uint32_t as_nr, uint64_t sync_va, uint64_t value, bool is_64bit) {
    std::lock_guard<std::mutex> lock(exec_mu_);
    if (vk_.queue_wait_idle && queue_ != VK_NULL_HANDLE) {
        vk_.queue_wait_idle(queue_);
    }
    size_t sz = is_64bit ? 8u : 4u;
    uint32_t val32 = static_cast<uint32_t>(value);
    const void *src = is_64bit ? static_cast<const void *>(&value)
                               : static_cast<const void *>(&val32);
    return vulkend_mem_write(mem_, as_nr, sync_va, src, sz).ok ? 0 : -1;
}

} // namespace vulkend::rt
