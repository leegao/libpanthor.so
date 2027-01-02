#pragma once

#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan.h>

#include "vulkend/vulkend.h"
#include "vulkend_csf_internal.h"
#include "vulkend_write_watch.h"
#include "vulkend_demand_d2h.h"
#include "vulkend_gpu_pt.h"
#include "vulkend_flat_slab_pool.h"
#include "vulkend_flat_desc.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <list>
#include <thread>
#include <memory>
#include <condition_variable>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>


#ifndef VK_EXT_SHADER_OBJECT_EXTENSION_NAME
#define VK_EXT_SHADER_OBJECT_EXTENSION_NAME "VK_EXT_shader_object"
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkShaderEXT)
typedef uint32_t VkShaderCreateFlagsEXT;
typedef enum VkShaderCodeTypeEXT {
    VK_SHADER_CODE_TYPE_BINARY_EXT = 0,
    VK_SHADER_CODE_TYPE_SPIRV_EXT = 1,
} VkShaderCodeTypeEXT;
typedef struct VkPhysicalDeviceShaderObjectFeaturesEXT {
    VkStructureType sType;
    void *pNext;
    VkBool32 shaderObject;
} VkPhysicalDeviceShaderObjectFeaturesEXT;
typedef struct VkShaderCreateInfoEXT {
    VkStructureType sType;
    const void *pNext;
    VkShaderCreateFlagsEXT flags;
    VkShaderStageFlagBits stage;
    VkShaderStageFlags nextStage;
    VkShaderCodeTypeEXT codeType;
    size_t codeSize;
    const void *pCode;
    const char *pName;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout *pSetLayouts;
    uint32_t pushConstantRangeCount;
    const VkPushConstantRange *pPushConstantRanges;
    const VkSpecializationInfo *pSpecializationInfo;
} VkShaderCreateInfoEXT;
static constexpr VkStructureType kVkStructPhysDevShaderObjectFeaturesEXT =
    static_cast<VkStructureType>(1000482000);
static constexpr VkStructureType kVkStructShaderCreateInfoEXT =
    static_cast<VkStructureType>(1000482002);
typedef VkResult(VKAPI_PTR *PFN_vkCreateShadersEXT)(
    VkDevice, uint32_t, const VkShaderCreateInfoEXT *, const VkAllocationCallbacks *, VkShaderEXT *);
typedef void(VKAPI_PTR *PFN_vkDestroyShaderEXT)(
    VkDevice, VkShaderEXT, const VkAllocationCallbacks *);
typedef void(VKAPI_PTR *PFN_vkCmdBindShadersEXT)(
    VkCommandBuffer, uint32_t, const VkShaderStageFlagBits *, const VkShaderEXT *);
#else
static constexpr VkStructureType kVkStructPhysDevShaderObjectFeaturesEXT =
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT;
static constexpr VkStructureType kVkStructShaderCreateInfoEXT =
    VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
#endif

namespace vulkend::rt {

/* v156 P6.1: Headerless ABI-compatible WSI surface create infos (match Vulkan 1.3 spec). */
struct VulkendXcbSurfaceCreateInfoKHR {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    void *connection;
    uint32_t window;
};
struct VulkendXlibSurfaceCreateInfoKHR {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    void *dpy;
    unsigned long window;
};
struct VulkendWaylandSurfaceCreateInfoKHR {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    void *display;
    void *surface;
};
typedef VkResult(VKAPI_PTR *PFN_vulkendCreateXcbSurfaceKHR)(
    VkInstance, const VulkendXcbSurfaceCreateInfoKHR *, const VkAllocationCallbacks *, VkSurfaceKHR *);
typedef VkResult(VKAPI_PTR *PFN_vulkendCreateXlibSurfaceKHR)(
    VkInstance, const VulkendXlibSurfaceCreateInfoKHR *, const VkAllocationCallbacks *, VkSurfaceKHR *);
typedef VkResult(VKAPI_PTR *PFN_vulkendCreateWaylandSurfaceKHR)(
    VkInstance, const VulkendWaylandSurfaceCreateInfoKHR *, const VkAllocationCallbacks *, VkSurfaceKHR *);

struct VkDispatch {
    void *icd_dl = nullptr;
    PFN_vkGetInstanceProcAddr get_inst_proc = nullptr;
    PFN_vkCreateInstance create_instance = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    PFN_vkEnumeratePhysicalDevices enum_phys_devs = nullptr;
    PFN_vkGetPhysicalDeviceProperties get_phys_props = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 get_phys_props2 = nullptr;
    PFN_vkGetPhysicalDeviceFormatProperties get_phys_fmt_props = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties2 get_phys_img_fmt_props2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures get_phys_feats = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 get_phys_feats2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qf_props = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enum_dev_exts = nullptr;
    PFN_vkCreateDevice create_device = nullptr;
    PFN_vkGetDeviceProcAddr get_dev_proc = nullptr;

    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkGetDeviceQueue get_queue = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkQueueWaitIdle queue_wait_idle = nullptr;
    PFN_vkDeviceWaitIdle device_wait_idle = nullptr;

    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buf_mem_req = nullptr;
    PFN_vkAllocateMemory alloc_mem = nullptr;
    PFN_vkFreeMemory free_mem = nullptr;
    PFN_vkBindBufferMemory bind_buf_mem = nullptr;
    PFN_vkMapMemory map_mem = nullptr;
    PFN_vkUnmapMemory unmap_mem = nullptr;
    PFN_vkGetBufferDeviceAddress get_buf_bda = nullptr;

    PFN_vkCreateImage create_image = nullptr;
    PFN_vkDestroyImage destroy_image = nullptr;
    PFN_vkGetImageMemoryRequirements get_img_mem_req = nullptr;
    PFN_vkBindImageMemory bind_img_mem = nullptr;
    PFN_vkCreateImageView create_image_view = nullptr;
    PFN_vkDestroyImageView destroy_image_view = nullptr;
    PFN_vkCreateSampler create_sampler = nullptr;
    PFN_vkDestroySampler destroy_sampler = nullptr;

    PFN_vkCreateShaderModule create_shader_module = nullptr;
    PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
    PFN_vkCreateDescriptorSetLayout create_desc_set_layout = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_desc_set_layout = nullptr;
    PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;
    PFN_vkCreatePipelineCache create_pipeline_cache = nullptr;
    PFN_vkDestroyPipelineCache destroy_pipeline_cache = nullptr;
    PFN_vkGetPipelineCacheData get_pipeline_cache_data = nullptr;
    PFN_vkCreateComputePipelines create_compute_pipelines = nullptr;
    PFN_vkCreateGraphicsPipelines create_graphics_pipelines = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;

    PFN_vkCreateDescriptorPool create_desc_pool = nullptr;
    PFN_vkDestroyDescriptorPool destroy_desc_pool = nullptr;
    PFN_vkAllocateDescriptorSets alloc_desc_sets = nullptr;
    PFN_vkFreeDescriptorSets free_desc_sets = nullptr;
    PFN_vkResetDescriptorPool reset_desc_pool = nullptr;
    PFN_vkUpdateDescriptorSets update_desc_sets = nullptr;

    PFN_vkCreateCommandPool create_cmd_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_cmd_pool = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cmd_bufs = nullptr;
    PFN_vkFreeCommandBuffers free_cmd_bufs = nullptr;
    PFN_vkBeginCommandBuffer begin_cmd_buf = nullptr;
    PFN_vkEndCommandBuffer end_cmd_buf = nullptr;
    PFN_vkResetCommandPool reset_cmd_pool = nullptr;

    PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_desc_sets = nullptr;
    PFN_vkCmdPushConstants cmd_push_constants = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier = nullptr;
    PFN_vkCmdPipelineBarrier2 cmd_pipeline_barrier2 = nullptr;
    PFN_vkCmdCopyBufferToImage cmd_copy_buf_to_img = nullptr;
    PFN_vkCmdCopyImageToBuffer cmd_copy_img_to_buf = nullptr;
    PFN_vkCmdFillBuffer cmd_fill_buffer = nullptr;
    PFN_vkCmdWriteBufferMarkerAMD cmd_write_buffer_marker_amd = nullptr;
    PFN_vkCmdBeginRendering cmd_begin_rendering = nullptr;
    PFN_vkCmdEndRendering cmd_end_rendering = nullptr;
    PFN_vkCreateRenderPass create_render_pass = nullptr;
    PFN_vkDestroyRenderPass destroy_render_pass = nullptr;
    PFN_vkCreateFramebuffer create_framebuffer = nullptr;
    PFN_vkDestroyFramebuffer destroy_framebuffer = nullptr;
    PFN_vkCmdBeginRenderPass cmd_begin_render_pass = nullptr;
    PFN_vkCmdEndRenderPass cmd_end_render_pass = nullptr;
    PFN_vkGetMemoryHostPointerPropertiesEXT get_mem_host_ptr_props = nullptr;
    PFN_vkGetMemoryFdKHR get_memory_fd = nullptr;
    PFN_vkGetMemoryFdPropertiesKHR get_memory_fd_props = nullptr;
    PFN_vkGetImageSubresourceLayout get_img_subresource_layout = nullptr;
    PFN_vkCmdSetViewport cmd_set_viewport = nullptr;
    PFN_vkCmdSetScissor cmd_set_scissor = nullptr;
    PFN_vkCmdSetBlendConstants cmd_set_blend_constants = nullptr;
    PFN_vkCmdSetStencilCompareMask cmd_set_stencil_compare_mask = nullptr;
    PFN_vkCmdSetStencilWriteMask cmd_set_stencil_write_mask = nullptr;
    PFN_vkCmdSetStencilReference cmd_set_stencil_reference = nullptr;
    /* Phase 8B: Extended Dynamic State 1/2/3 */
    PFN_vkCmdSetCullModeEXT cmd_set_cull_mode = nullptr;
    PFN_vkCmdSetFrontFaceEXT cmd_set_front_face = nullptr;
    PFN_vkCmdSetPrimitiveTopologyEXT cmd_set_primitive_topology = nullptr;
    PFN_vkCmdSetDepthTestEnableEXT cmd_set_depth_test_enable = nullptr;
    PFN_vkCmdSetDepthWriteEnableEXT cmd_set_depth_write_enable = nullptr;
    PFN_vkCmdSetDepthCompareOpEXT cmd_set_depth_compare_op = nullptr;
    PFN_vkCmdSetDepthBoundsTestEnableEXT cmd_set_depth_bounds_test_enable = nullptr;
    PFN_vkCmdSetStencilTestEnableEXT cmd_set_stencil_test_enable = nullptr;
    PFN_vkCmdSetStencilOpEXT cmd_set_stencil_op = nullptr;
    PFN_vkCmdSetRasterizerDiscardEnableEXT cmd_set_rasterizer_discard_enable = nullptr;
    PFN_vkCmdSetDepthBiasEnableEXT cmd_set_depth_bias_enable = nullptr;
    PFN_vkCmdSetPrimitiveRestartEnableEXT cmd_set_primitive_restart_enable = nullptr;
    PFN_vkCmdSetColorBlendEnableEXT cmd_set_color_blend_enable = nullptr;
    PFN_vkCmdSetColorBlendEquationEXT cmd_set_color_blend_equation = nullptr;
    PFN_vkCmdSetColorWriteMaskEXT cmd_set_color_write_mask = nullptr;
    /* Phase 8E: VK_KHR_push_descriptor */
    PFN_vkCmdPushDescriptorSetKHR cmd_push_desc_set = nullptr;
    /* Phase 8B: VK_EXT_shader_object */
    PFN_vkCreateShadersEXT create_shaders_ext = nullptr;
    PFN_vkDestroyShaderEXT destroy_shader_ext = nullptr;
    PFN_vkCmdBindShadersEXT cmd_bind_shaders_ext = nullptr;
    PFN_vkCmdBindVertexBuffers cmd_bind_vertex_buffers = nullptr;
    PFN_vkCmdBindIndexBuffer cmd_bind_index_buffer = nullptr;
    PFN_vkCmdDraw cmd_draw = nullptr;
    PFN_vkCmdDrawIndexed cmd_draw_indexed = nullptr;
    PFN_vkCmdDrawIndirect cmd_draw_indirect = nullptr;
    PFN_vkCmdDrawIndexedIndirect cmd_draw_indexed_indirect = nullptr;
    PFN_vkCmdExecuteCommands cmd_execute_commands = nullptr;

    PFN_vkCreateQueryPool create_query_pool = nullptr;
    PFN_vkDestroyQueryPool destroy_query_pool = nullptr;
    PFN_vkCmdResetQueryPool cmd_reset_query_pool = nullptr;
    PFN_vkCmdBeginQuery cmd_begin_query = nullptr;
    PFN_vkCmdEndQuery cmd_end_query = nullptr;
    PFN_vkCmdWriteTimestamp cmd_write_timestamp = nullptr;
    PFN_vkGetQueryPoolResults get_query_pool_results = nullptr;
    PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT get_phys_cal_time_domains = nullptr;
    PFN_vkGetCalibratedTimestampsEXT get_calibrated_timestamps = nullptr;

    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkWaitForFences wait_for_fences = nullptr;
    PFN_vkResetFences reset_fences = nullptr;

    PFN_vkCreateSemaphore create_semaphore = nullptr;
    PFN_vkDestroySemaphore destroy_semaphore = nullptr;
    PFN_vkGetSemaphoreCounterValue get_sem_counter = nullptr;
    PFN_vkWaitSemaphores wait_semaphores = nullptr;
    PFN_vkGetSemaphoreFdKHR get_semaphore_fd = nullptr;

    /* v156 P6.1: Host WSI + direct image copy/blit */
    PFN_vkEnumerateInstanceExtensionProperties enum_inst_exts = nullptr;
    PFN_vkDestroySurfaceKHR destroy_surface_khr = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR get_phys_surface_support_khr = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR get_phys_surface_caps_khr = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR get_phys_surface_formats_khr = nullptr;
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR get_phys_surface_present_modes_khr = nullptr;
    PFN_vulkendCreateXcbSurfaceKHR create_xcb_surface_khr = nullptr;
    PFN_vulkendCreateXlibSurfaceKHR create_xlib_surface_khr = nullptr;
    PFN_vulkendCreateWaylandSurfaceKHR create_wayland_surface_khr = nullptr;
    PFN_vkCreateSwapchainKHR create_swapchain_khr = nullptr;
    PFN_vkDestroySwapchainKHR destroy_swapchain_khr = nullptr;
    PFN_vkGetSwapchainImagesKHR get_swapchain_images_khr = nullptr;
    PFN_vkAcquireNextImageKHR acquire_next_image_khr = nullptr;
    PFN_vkQueuePresentKHR queue_present_khr = nullptr;
    PFN_vkCmdCopyImage cmd_copy_image = nullptr;
    PFN_vkCmdBlitImage cmd_blit_image = nullptr;
};

struct ArenaAllocation {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    void *cpu_ptr = nullptr;
    VkDeviceAddress bda = 0;
    uint64_t batch_id = 0;
};

struct FrameArena {
    VkBuffer slab_buf = VK_NULL_HANDLE;
    VkDeviceMemory slab_mem = VK_NULL_HANDLE;
    void *slab_mapped = nullptr;
    VkDeviceAddress slab_bda = 0;
    VkDeviceSize capacity = 0;
    VkDeviceSize head = 0;
    VkDeviceSize tail = 0;
    VkDeviceSize batch_start_offset = 0;
    bool batch_has_allocs = false;
    bool wrapped = false;
    uint64_t current_batch_id = 1;

    struct PendingBatch {
        uint64_t batch_id = 0;
        uint64_t timeline_value = 0;
        VkDeviceSize start_offset = 0;
        VkDeviceSize end_offset = 0;
        bool has_allocs = false;
    };
    std::list<PendingBatch> pending;
};

struct ShaderCacheKey {
    uint32_t stage = 0;
    uint64_t code_hash = 0;
    uint64_t state_hash = 0;
    bool operator==(const ShaderCacheKey &o) const {
        return stage == o.stage && code_hash == o.code_hash && state_hash == o.state_hash;
    }
};

struct ShaderCacheKeyHash {
    size_t operator()(const ShaderCacheKey &k) const {
        size_t h = static_cast<size_t>(k.code_hash);
        h ^= static_cast<size_t>(k.state_hash) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<size_t>(k.stage) << 3;
        return h;
    }
};

struct CachedComputePso {
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t used_fau_words = 0;
    uint32_t used_ssbo_mask = 0;
    bool uses_bda = false;
    bool uses_wls = false;
    bool uses_tls = false;
    uint8_t direct_desc_tier = 0;
    uint8_t direct_pka_slot_count = 0;
    uint16_t direct_pka_fau_words[16] = {};
    uint8_t direct_pka_off_count = 0;
    uint16_t direct_pka_off_fau_words[32] = {};
    std::shared_ptr<const std::vector<uint32_t>> spv_words;
};

struct CachedGraphicsPso {
    VkShaderModule vs_module = VK_NULL_HANDLE;
    VkShaderModule fs_module = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool uses_bda_store = false;
    bool skips_color_outputs = false;
    uint8_t frag_written_rt_mask = 0xFFu;
    bool vs_uses_bda = true;
    bool fs_uses_bda = true;
    uint8_t vs_direct_desc_tier = 0;
    uint8_t fs_direct_desc_tier = 0;
    uint8_t vs_direct_pka_slot_count = 0;
    uint8_t fs_direct_pka_slot_count = 0;
    uint8_t fs_direct_pka_base_binding = 0;
    uint16_t vs_direct_pka_fau_words[16] = {};
    uint16_t fs_direct_pka_fau_words[16] = {};
    uint8_t vs_direct_pka_off_count = 0;
    uint8_t fs_direct_pka_off_count = 0;
    uint16_t vs_direct_pka_off_fau_words[32] = {};
    uint16_t fs_direct_pka_off_fau_words[32] = {};
};

struct PooledImageEntry {
    VkImageType img_type = VK_IMAGE_TYPE_2D;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageUsageFlags usage = 0;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct RegisteredProvider {
    vulkend_shader_provider_ops_t ops = {};
    void *ctx = nullptr;
    int priority = 0;
};

class ShaderCache {
public:
    ShaderCache() = default;
    ~ShaderCache();

    void init(const VkDispatch *vk, VkDevice dev, VkPipelineCache pipe_cache,
              VkPipelineLayout compute_layout, VkPipelineLayout graphics_layout,
              size_t max_entries = 4096);
    void destroy();

    void add_provider(const vulkend_shader_provider_ops_t *ops, void *ctx, int priority);
    void add_spirv_override(uint64_t code_hash, const uint32_t *words, size_t word_count);

    bool get_or_create_compute(const vulkend_shader_request_t *req,
                               uint64_t state_hash,
                               CachedComputePso *out_pso,
                               vulkend_stats_t *stats,
                               bool *out_illegal_encoding,
                               const VkSpecializationInfo *spec_info = nullptr);

    bool get_or_create_graphics(const vulkend_shader_request_t *vs_req,
                                const vulkend_shader_request_t *fs_req,
                                uint64_t state_hash,
                                const VkGraphicsPipelineCreateInfo *pipe_ci_template,
                                CachedGraphicsPso *out_pso,
                                vulkend_stats_t *stats,
                                bool *out_illegal_encoding);

    bool probe_fs_input_attachments(const vulkend_shader_request_t *fs_req);
    bool prelift_async(const vulkend_shader_request_t *req);
    uint64_t async_prelift_hits() const { return async_prelift_hits_.load(std::memory_order_relaxed); }

    const std::vector<RegisteredProvider> &providers() const { return providers_; }
    bool find_spirv_override(uint64_t code_hash, std::vector<uint32_t> *out_words) const;

private:
    bool resolve_shader_module(const vulkend_shader_request_t *req,
                               VkShaderModule *out_mod,
                               vulkend_spirv_output_t *out_meta,
                               bool *out_illegal_encoding,
                               std::vector<uint32_t> *out_spv_words = nullptr);

    const VkDispatch *vk_ = nullptr;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkPipelineCache pipe_cache_ = VK_NULL_HANDLE;
    VkPipelineLayout compute_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout graphics_layout_ = VK_NULL_HANDLE;
    size_t max_entries_ = 4096;

    std::mutex mu_;
    std::vector<RegisteredProvider> providers_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> spirv_overrides_;
    std::list<ShaderCacheKey> lru_;
    std::unordered_map<ShaderCacheKey,
                       std::pair<CachedComputePso, std::list<ShaderCacheKey>::iterator>,
                       ShaderCacheKeyHash>
        psos_;
    std::list<ShaderCacheKey> gfx_lru_;
    std::unordered_map<ShaderCacheKey,
                       std::pair<CachedGraphicsPso, std::list<ShaderCacheKey>::iterator>,
                       ShaderCacheKeyHash>
        gfx_psos_;
    /* Negative cache: maps (stage, code_hash, sec_hash) -> is_illegal_encoding. */
    std::unordered_map<ShaderCacheKey, bool, ShaderCacheKeyHash> neg_cache_;
    /* Cached OpCapability InputAttachment scan per (stage, code_hash, sec_hash). */
    std::unordered_map<ShaderCacheKey, bool, ShaderCacheKeyHash> input_att_cache_;
    /* Phase 8B: 2-thread background async shader pre-lifting pool */
    struct PreliftJob {
        vulkend_shader_request_t req{};
        std::vector<uint8_t> code_copy;
        std::vector<uint8_t> sec_copy;
        uint64_t sec_hash = 0;
        uint64_t disk_req_hash = 0;
        uint64_t compiler_build_hash = 0;
    };
    struct PreliftedSpirv {
        std::vector<uint32_t> words;
        vulkend_spirv_output_t meta{};
    };
    void prelift_worker_loop();
    void start_prelift_workers_locked();
    void stop_prelift_workers(bool during_exit = false);
public:
    void detach_prelift_workers_on_exit() { stop_prelift_workers(true); }
private:
    std::mutex prelift_mu_;
    std::condition_variable prelift_cv_;
    std::deque<PreliftJob> prelift_q_;
    std::vector<std::thread> prelift_threads_;
    bool prelift_stop_ = false;
    bool prelift_started_ = false;
    std::unordered_map<uint64_t, PreliftedSpirv> prelifted_spirv_;
    std::atomic<uint64_t> async_prelift_hits_{0};
    std::atomic<uint64_t> spirv_opt_passes_{0};
    std::atomic<uint64_t> spirv_opt_words_before_{0};
    std::atomic<uint64_t> spirv_opt_words_after_{0};
    std::atomic<uint64_t> spv_disk_hits_{0};
public:
    void set_gpl_enabled(bool enabled, bool fast_link = true) {
        gpl_enabled_ = enabled;
        gpl_fast_link_ = fast_link;
    }
    void set_graphics_set_layouts(const VkDescriptorSetLayout *layouts, uint32_t count) {
        gfx_set_layouts_.assign(layouts, layouts + count);
    }
    bool get_or_create_shader_object(const vulkend_shader_request_t *req,
                                     VkShaderStageFlagBits stage,
                                     VkShaderStageFlags next_stage,
                                     VkShaderEXT *out_shader,
                                     bool *out_illegal_encoding,
                                     bool *out_skips_color_outputs = nullptr,
                                     uint8_t *out_written_rt_mask = nullptr);
    uint64_t spirv_opt_passes() const { return spirv_opt_passes_.load(std::memory_order_relaxed); }
    uint64_t spirv_opt_words_before() const { return spirv_opt_words_before_.load(std::memory_order_relaxed); }
    uint64_t spirv_opt_words_after() const { return spirv_opt_words_after_.load(std::memory_order_relaxed); }
    uint64_t spv_disk_hits() const { return spv_disk_hits_.load(std::memory_order_relaxed); }
    uint64_t gpl_links() const { return gpl_links_.load(std::memory_order_relaxed); }
    uint64_t gpl_lib_hits() const { return gpl_lib_hits_.load(std::memory_order_relaxed); }
    uint64_t gpl_lib_misses() const { return gpl_lib_misses_.load(std::memory_order_relaxed); }
    uint64_t shader_obj_hits() const { return shader_obj_hits_.load(std::memory_order_relaxed); }
    uint64_t shader_obj_misses() const { return shader_obj_misses_.load(std::memory_order_relaxed); }
private:
    bool try_create_graphics_gpl_locked(const vulkend_shader_request_t *vs_req,
                                        const vulkend_shader_request_t *fs_req,
                                        VkShaderModule vs_mod,
                                        VkShaderModule fs_mod,
                                        const VkGraphicsPipelineCreateInfo *pipe_ci_template,
                                        VkPipeline *out_pipe);
    bool gpl_enabled_ = false;
    bool gpl_fast_link_ = true;
    std::vector<VkDescriptorSetLayout> gfx_set_layouts_;
    std::unordered_map<uint64_t, VkPipeline> gpl_vi_libs_;
    std::unordered_map<uint64_t, VkPipeline> gpl_prerast_libs_;
    std::unordered_map<uint64_t, VkPipeline> gpl_fs_libs_;
    std::unordered_map<uint64_t, VkPipeline> gpl_foi_libs_;
    struct CachedShaderObject {
        VkShaderEXT shader = VK_NULL_HANDLE;
        bool skips_color_outputs = false;
        uint8_t frag_written_rt_mask = 0xFFu;
    };
    std::unordered_map<uint64_t, CachedShaderObject> shader_objs_;
    std::atomic<uint64_t> gpl_links_{0};
    std::atomic<uint64_t> gpl_lib_hits_{0};
    std::atomic<uint64_t> gpl_lib_misses_{0};
    std::atomic<uint64_t> shader_obj_hits_{0};
    std::atomic<uint64_t> shader_obj_misses_{0};
};

/** Pending SSBO slice staged inside an open async command buffer batch. */
struct BatchedSsbo {
    uint32_t as_nr = 0;
    uint64_t guest_va = 0;
    size_t size_bytes = 0;
    ArenaAllocation alloc{};
    /** Optional initial host snapshot (owned by AsyncBatchState::bda_snaps).
     *  When non-null, flush_batch_locked() writes back only modified 8-byte
     *  words / trailing bytes so concurrent CPU writes to untouched regions
     *  are never clobbered. */
    const uint8_t *snap_ptr = nullptr;
};

/** Pending fault-feedback header checked when an async batch completes. */
struct BatchedFaultCheck {
    uint32_t as_nr = 0;
    ArenaAllocation fault_alloc{};
    vulkend_fault_cb_t fault_cb = nullptr;
    void *fault_user = nullptr;
    uint64_t shader_hash = 0;
    bool fail_only_if_strict = false;
};

/** Cache key for host DEVICE_LOCAL resident color surfaces (Workstream 3A.2). */
struct ResidentSurfaceKey {
    uint32_t as_nr = 0;
    uint64_t guest_va = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    VkImageAspectFlags aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    uint32_t block_format = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;

    bool operator==(const ResidentSurfaceKey &o) const {
        return as_nr == o.as_nr && guest_va == o.guest_va &&
               width == o.width && height == o.height &&
               depth == o.depth && mip_levels == o.mip_levels &&
               array_layers == o.array_layers && view_type == o.view_type &&
               aspect_mask == o.aspect_mask &&
               vk_format == o.vk_format && block_format == o.block_format &&
               samples == o.samples;
    }
};

/** Bounded guest VA range written by a UMA zero-copy compute/G2G/BDA kick. */
struct UmaWriteRange {
    uint32_t as_nr = 0;
    uint64_t va_start = 0;
    uint64_t va_end = 0;
    bool has_origin_surface = false;
    ResidentSurfaceKey origin_surface{};
};

struct ResidentSurfaceKeyHash {
    size_t operator()(const ResidentSurfaceKey &k) const {
        size_t h = static_cast<size_t>(k.guest_va);
        h ^= static_cast<size_t>(k.as_nr) * 0x9e3779b97f4a7c15ULL;
        h ^= (static_cast<size_t>(k.width) << 16) ^ static_cast<size_t>(k.height);
        h ^= (static_cast<size_t>(k.depth) << 24) ^ (static_cast<size_t>(k.mip_levels) << 8) ^
             (static_cast<size_t>(k.array_layers) << 12);
        h ^= (static_cast<size_t>(k.view_type) << 20) ^ (static_cast<size_t>(k.aspect_mask) << 26);
        h ^= (static_cast<size_t>(k.vk_format) << 4) ^ static_cast<size_t>(k.block_format);
        h ^= static_cast<size_t>(k.samples) << 28;
        return h;
    }
};

struct ResidentSurfaceEntry {
    ResidentSurfaceKey key{};
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    /* v209/v237: Lazily created VkImageViews keyed by (swizzle_16b | (VkFormat << 16))
     * sharing the same resident VkImage (eliminates tex_miss_swz & format-alias re-uploads). */
    std::unordered_map<uint64_t, VkImageView> swizzle_views;
    bool mutable_format = false;
    VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageUsageFlags usage = 0;
    uint32_t bpp = 0;
    uint32_t row_stride = 0;
    vulkend_afbc_desc_t afbc_desc{};
    bool dirty_on_gpu = false;
    bool g2g_synced_clean = false;
    bool demand_d2h_unarmable = false;
    uint64_t last_guest_hash = 0;
    /* Raw strided guest-memory hash (fast_hash64_guest) matching texture cache lookup */
    uint64_t last_raw_guest_hash = 0;
    uint64_t last_verified_batch_seq = 0;
    size_t byte_size = 0;
    uint64_t lru_tick = 0;
    /* Phase 6D: O(1) BO-generation & mprotect write-watch dirty tracking */
    uint64_t bo_gen = 0;
    bool bo_no_mmap = false;
    uint64_t surfaces_ptab_hash = 0;
    bool msaa_samples_valid = false;
    uint64_t uma_write_epoch = 0;
    void *watch_host_ptr = nullptr;
    size_t watch_len = 0;
    uint64_t watch_gen = 0;
    int32_t watch_slot_idx = -1;
    /* Phase 6F: Zero-copy dma-buf WSI export metadata */
    bool dmabuf_exportable = false;
    uint64_t dmabuf_modifier = 0;
    uint32_t dmabuf_stride = 0;
    /* v143 P3.2: Direct linear VkImage aliasing guest UMA slab memory (mem is non-owning VK_NULL_HANDLE). */
    bool uma_aliased = false;
    /* v143 P4.1: Exact last-producer stage/access masks for tightened attachment barriers. */
    VkPipelineStageFlags last_stage_mask = 0;
    VkAccessFlags last_access_mask = 0;
    /* v219 P4: Resident layered-MSAA color RT metadata (sample slices stored at guest_va + s * stride). */
    bool msaa_layered = false;
    uint32_t msaa_surface_stride = 0;
    uint32_t msaa_guest_samples = 1;
    /* v221 P4.4: In-batch GPU->GPU layered-MSAA sample extraction into 2D_ARRAY resident textures. */
    std::vector<VkImageView> layer_views;
    uint64_t msaa_write_gen = 0;
    uint64_t msaa_extract_src_gen = 0;
    /* Sprint 3 S3.2: Relaxed MMU BO-identity aliasing metadata */
    uint64_t flat_bo_id = 0;
    uint64_t flat_bo_offset = 0;
};

/** Sprint 3 S3.2: BO-identity secondary key for cross-VA ResidentSurface aliasing. */
struct FlatSurfaceBoKey {
    uint64_t bo_id = 0;
    uint64_t bo_offset = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    VkImageAspectFlags aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    uint32_t block_format = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;

    bool operator==(const FlatSurfaceBoKey &o) const {
        return bo_id == o.bo_id && bo_offset == o.bo_offset &&
               width == o.width && height == o.height &&
               depth == o.depth && mip_levels == o.mip_levels &&
               array_layers == o.array_layers && view_type == o.view_type &&
               aspect_mask == o.aspect_mask && vk_format == o.vk_format &&
               block_format == o.block_format && samples == o.samples;
    }
};

struct FlatSurfaceBoKeyHash {
    size_t operator()(const FlatSurfaceBoKey &k) const {
        size_t h = static_cast<size_t>(k.bo_id) ^ (static_cast<size_t>(k.bo_offset) * 0x9e3779b97f4a7c15ULL);
        h ^= (static_cast<size_t>(k.width) << 16) ^ static_cast<size_t>(k.height);
        h ^= (static_cast<size_t>(k.depth) << 24) ^ (static_cast<size_t>(k.mip_levels) << 8) ^
             (static_cast<size_t>(k.array_layers) << 12);
        h ^= (static_cast<size_t>(k.view_type) << 20) ^ (static_cast<size_t>(k.aspect_mask) << 26);
        h ^= (static_cast<size_t>(k.vk_format) << 4) ^ static_cast<size_t>(k.block_format);
        h ^= static_cast<size_t>(k.samples) << 28;
        return h;
    }
};

/** Deferred guest-RAM writeback scheduled when flushing dirty resident surfaces. */
struct PendingSurfaceWriteback {
    ResidentSurfaceKey key{};
    ArenaAllocation readback{};
    ArenaAllocation tiled_readback{};
    size_t tiled_bytes = 0;
    bool already_tiled = false;
    bool already_in_uma = false;
    uint32_t bpp = 0;
    uint32_t row_stride = 0;
    vulkend_afbc_desc_t afbc_desc{};
    vulkend_fault_cb_t fault_cb = nullptr;
    void *fault_user = nullptr;
    /* v219 P4: Multi-slice layered-MSAA readback metadata. */
    bool msaa_layered = false;
    uint32_t msaa_surface_stride = 0;
    uint32_t msaa_guest_samples = 1;
    uint32_t msaa_host_samples = 1;
};

/** Cache key for host-cached static vertex/index buffers (Workstream 3A.3). */
struct HostBufferCacheKey {
    uint32_t as_nr = 0;
    uint64_t guest_va = 0;
    size_t size_bytes = 0;
    VkBufferUsageFlags usage = 0;

    bool operator==(const HostBufferCacheKey &o) const {
        return as_nr == o.as_nr && guest_va == o.guest_va &&
               size_bytes == o.size_bytes && usage == o.usage;
    }
};

struct HostBufferCacheKeyHash {
    size_t operator()(const HostBufferCacheKey &k) const {
        size_t h = static_cast<size_t>(k.guest_va);
        h ^= static_cast<size_t>(k.size_bytes) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<size_t>(k.as_nr) << 3;
        h ^= static_cast<size_t>(k.usage) << 11;
        return h;
    }
};

struct HostBufferCacheEntry {
    HostBufferCacheKey key{};
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *mapped = nullptr;
    uint64_t content_hash = 0;
    uint64_t lru_tick = 0;
    bool in_use_by_batch = false;
    uint64_t bo_gen = 0;
    bool bo_no_mmap = false;
    uint64_t uma_write_epoch = 0;
    void *watch_host_ptr = nullptr;
    size_t watch_len = 0;
    uint64_t watch_gen = 0;
    int32_t watch_slot_idx = -1;
};

/** Cumulative VULKEND_PROFILE=1 counters emitted on runtime teardown (Workstream 3B.3). */
struct VulkendProfTotals {
    uint64_t batches = 0;
    uint64_t compute_passes = 0;
    uint64_t gfx_passes = 0;
    uint64_t batched_gfx_passes = 0;
    uint64_t resident_rt_hits = 0;
    uint64_t resident_ds_hits = 0;
    uint64_t resident_tex_hits = 0;
    uint64_t coalesced_draws = 0;
    uint64_t static_buf_hits = 0;
    uint64_t d2h_readbacks_skipped = 0;
    uint64_t uma_zerocopy_pages = 0;
    uint64_t sampler_cache_hits = 0;
    uint64_t sampler_cache_misses = 0;
    uint64_t bo_gen_hits = 0;
    uint64_t write_watch_hits = 0;
    uint64_t async_submits = 0;
    uint64_t dmabuf_exports = 0;
    double submit_wait_ms = 0.0;
    double readback_ms = 0.0;
    double cpu_hash_ms = 0.0;
    double desc_parse_ms = 0.0;
    double desc_parse_net_ms = 0.0;
    double exec_gfx_total_ms = 0.0;
    uint64_t ext_tlb_hits = 0;
    uint64_t ext_tlb_misses = 0;
    uint64_t ext_lpae_walks = 0;
    double rt_setup_ms = 0.0;
    double tex_upload_ms = 0.0;
    double rt_preload_ms = 0.0;
    double vb_ib_ms = 0.0;
    double shader_lift_ms = 0.0;
    double pso_lookup_ms = 0.0;
    double h2d_upload_ms = 0.0;
    double cmd_record_ms = 0.0;
    double vk_submit_ms = 0.0;
    double fence_wait_ms = 0.0;
    double d2h_readback_ms = 0.0;
    double gpu_time_ms = 0.0;
    uint64_t gpu_batches = 0;
    uint64_t gpu_tile_dispatches = 0;
    uint64_t demand_d2h_faults = 0;
    uint64_t sync_async_submits = 0;
    uint64_t uma_vb_ib_hits = 0;
    uint64_t wait_all_slots_calls = 0;
    uint64_t desc_set_allocs = 0;
    uint64_t push_desc_hits = 0;
    uint64_t bindless_tex_hits = 0;
    uint64_t eds_pso_reuses = 0;
    uint64_t async_prelift_hits = 0;
    uint64_t mt_secondary_passes = 0;
    uint64_t mt_secondary_draws = 0;
    uint64_t uma_indirect_draws = 0;
    uint64_t timeline_sync_waits = 0;
    uint64_t nb_legacy_rp = 0;
    uint64_t nb_msaa = 0;
    uint64_t nb_msaa_layered = 0;
    uint64_t nb_msaa_ds = 0;
    uint64_t nb_msaa_other = 0;
    uint64_t resident_msaa_layered_hits = 0;
    uint64_t deferred_msaa_extracts = 0;
    uint64_t msaa_g2g_tex_extracts = 0;
    uint64_t msaa_g2g_tex_hits = 0;
    uint64_t msaa_def_ext_reused = 0;
    uint64_t msaa_d2h_skipped = 0;
    uint64_t no_mmap_d2h_skipped = 0;
    uint64_t nb_occ = 0;
    uint64_t nb_ts = 0;
    uint64_t nb_indirect = 0;
    uint64_t nb_ds_rb = 0;
    uint64_t nb_input_att = 0;
    uint64_t tex_miss_swizzle = 0;
    uint64_t tex_miss_hash = 0;
    uint64_t tex_miss_uncacheable = 0;
    uint64_t tex_miss_cold = 0;
    uint64_t compute_flush_skipped = 0;
    uint64_t tex_comp_flush_skips = 0;
    uint64_t vb_comp_flush_skips = 0;
    uint64_t tex_slice_uma_skips = 0;
    uint64_t compute_flush_overlap = 0;
    uint64_t comp_ovlp_ssbo = 0;
    uint64_t comp_ovlp_tex = 0;
    uint64_t comp_ovlp_fau = 0;
    uint64_t comp_ovlp_unres = 0;
    uint64_t comp_ovlp_surfs = 0;
    uint64_t rt_acquire_misses = 0;
    uint64_t rt_temp_creates = 0;
    uint64_t transient_rt_hits = 0;
    uint64_t rt_preload_zero_copy_hits = 0;
    uint64_t fau_bda_skip_hits = 0;
    uint64_t indirect_root_skip_hits = 0;
    uint64_t shader_obj_binds = 0;
    uint64_t comp_g2g_bda_copies = 0;
    uint64_t bda_table_reuse_hits = 0;
    uint64_t rt_preload_ww_hits = 0;
    uint64_t srdt_cache_hits = 0;
    uint64_t srdt_bo_gen_hits = 0;
    uint64_t srdt_cache_misses = 0;
    uint64_t tex_mip_ww_hits = 0;
    uint64_t gpu_pt_maps = 0;
    uint64_t gpu_pt_unmaps = 0;
    uint64_t gpu_pt_l2_allocs = 0;
    uint64_t gpu_pt_ssbo_hits = 0;
    uint64_t gpu_pt_unmap_waits = 0;
    uint64_t relaxed_va_maps = 0;
    uint64_t relaxed_deferred_unmaps = 0;
    uint64_t relaxed_reclaimed = 0;
    uint64_t relaxed_discard_on_unmap = 0;
    uint64_t relaxed_backpressure_waits = 0;
    uint64_t relaxed_flat_desc_hits = 0;
    uint64_t relaxed_bo_alias_hits = 0;
    uint64_t relaxed_srdt_gen_hits = 0;
    uint64_t relaxed_desc_bind_hits = 0;
    uint64_t relaxed_host_span_hits = 0;
    uint64_t rt_preload_uma_g2g = 0;
    uint64_t uma_cpu_sync_waits = 0;
    uint64_t gpu_desc_walk_dispatches = 0;
    uint64_t reused_img_barriers = 0;
    uint64_t same_layout_att_barriers = 0;
    uint64_t bda_faults = 0;
    uint64_t uma_async_va_flushes = 0;
    uint64_t arena_wraps = 0;
    uint64_t arena_slot_reclaims = 0;
    uint64_t compact_bda_persist_hits = 0;
    uint64_t cmd_state_skips = 0;
    uint64_t srdt_miss_cold = 0;
    uint64_t srdt_miss_pay = 0;
    uint64_t srdt_evicts = 0;
    /* v142 P2.1: Flush trigger reason breakdown (sum == batches). */
    uint64_t flush_sync_wait = 0;
    uint64_t flush_compute = 0;
    uint64_t flush_present = 0;
    uint64_t flush_arena_full = 0;
    uint64_t flush_external = 0;
    /* Per-site attribution for uma_cpu_sync & flush_sync_wait */
    static constexpr size_t kUmaSyncSiteCount = 6u;
    uint64_t uma_cpu_sync_site_waits[kUmaSyncSiteCount] = {};
    double uma_cpu_sync_site_ms[kUmaSyncSiteCount] = {};
    uint64_t flush_sync_wait_site[kUmaSyncSiteCount] = {};
    /* SRDT churn audit (VULKEND_SRDT_AUDIT=1) */
    uint64_t srdt_audit_lookups = 0;
    uint64_t srdt_audit_payload_bytes = 0;
    /* v143 P3.2 & P4.1 counters */
    uint64_t comp_g2g_uma_alias_hits = 0;
    uint64_t linear_uma_rt_creates = 0;
    uint64_t tightened_att_barriers = 0;
    /* v144 P4.2 & P4.3 counters */
    uint64_t push_desc_skips = 0;
    uint64_t srdt_table_cache_hits = 0;
    uint64_t srdt_table_evicts = 0;
    uint64_t srdt_table_cache_peak_bytes = 0;
    uint64_t srdt_table_cache_peak_entries = 0;
    /* v146 P4.6 & P4.7 counters */
    uint64_t ww_arm_reuse_hits = 0;
    uint64_t srdt_batch_hits = 0;
    /* v150 P3.3b counters */
    uint64_t async_xfer_submits = 0;
    /* v151 P4.10 & P4.11 counters */
    uint64_t pruned_rt_barriers = 0;
    uint64_t vb_ib_bind_skips = 0;
    uint64_t exec_lock_splits = 0;
    uint64_t coalesced_submits = 0;
    uint64_t direct_pka_draws = 0;
    uint64_t direct_zero_bda_draws = 0;
    uint64_t direct_zero_bda_vs_draws = 0;
    uint64_t direct_zero_bda_fs_draws = 0;
    uint64_t direct_pka_fallbacks = 0;
    uint64_t direct_set1_cache_hits = 0;
    /* v152 P4.12 SRDT parse timing attribution (split out of vb_ib_ms) */
    double srdt_parse_ms = 0.0;
    /* v237 Sprint 0/1: G2G persistence & AFBC GPU-decode rejection telemetry */
    uint64_t fmt_alias_g2g_hits = 0;
    uint64_t mip_g2g_copy_hits = 0;
    uint64_t pre_tex_flushes = 0;
    uint64_t afbc_gpu_dec_rej_tiled = 0;
    uint64_t afbc_gpu_dec_rej_ytr = 0;
    uint64_t afbc_gpu_dec_rej_delta = 0;
    uint64_t afbc_gpu_dec_rej_mips = 0;
    /* v238 Sprint 2: GPU AFBC_TILED+YTR decode/encode, BO-clamp overlap, & rb==0 sync telemetry */
    uint64_t afbc_gpu_dec_hits = 0;
    uint64_t afbc_gpu_enc_hits = 0;
    uint64_t afbc_gpu_enc_rej_bounds = 0;
    uint64_t afbc_gpu_enc_rej_other = 0;
    uint64_t bo_clamp_overlap_skips = 0;
    uint64_t sync_submit_rb0_count = 0;
    double sync_submit_rb0_ms = 0.0;
    double d2h_gpu_copy_wait_ms = 0.0;
    double d2h_cpu_encode_ms = 0.0;
    /* v239 Sprint 3: Zero-readback async CSF sync & overwrite+discard RT D2H skip */
    uint64_t async_zero_rb_submits = 0;
    uint64_t discarded_rt_d2h_skipped = 0;
    /* v142 P1.1: Opt-in per-pass GPU timestamp totals (VULKEND_GPU_PASS_TIMING=1). */
    double gpu_pass_ms[6] = {};
    uint64_t gpu_pass_count[6] = {};
};

/** Reason why flush_batch_locked() submitted a VkCommandBuffer. */
enum class FlushReason : uint8_t {
    kSyncWait = 0,
    kCompute = 1,
    kPresent = 2,
    kArenaFull = 3,
    kExternal = 4,
};

/** Per-pass GPU timestamp category for VULKEND_GPU_PASS_TIMING=1. */
enum class GpuPassKind : uint8_t {
    kGfxPass = 0,
    kCompG2gBda = 1,
    kRtPreloadUmaG2g = 2,
    kComputeDispatch = 3,
    kBarrier = 4,
    kHostPresentCopy = 5,
    kCount = 6,
};

struct GpuPassSpan {
    uint32_t begin_q = 0;
    uint32_t end_q = 0;
    GpuPassKind kind = GpuPassKind::kGfxPass;
    bool closed = false;
};

/** Phase 6E: Init-time parsed environment flags (zero std::getenv() on hot paths). */
struct VulkendEnvConfig {
    int exec_debug = 0;
    bool vulkend_debug = false;
    bool strict_emu = false;
    int profile_level = 0;
    bool dump_passes = false;
    bool dump_on_signal = false;
    bool dump_passes_meta_only = false;
    bool dump_passes_seq_filter = false;
    bool dump_passes_raw = false;
    bool dump_passes_ssbos = false;
    int dump_signal = 0;
    uint32_t dump_passes_count = 0u;
    std::string dump_passes_dir;
    std::vector<std::pair<uint64_t, uint64_t>> dump_passes_seq_ranges;
    bool coalesce_draws = true;
    bool batch_msaa = true;
    bool lazy_d2h = true;
    bool lazy_no_mmap_d2h = true;
    bool async_zero_rb_sync = true;
    bool uma_zerocopy = true;
    bool bo_gen_tracking = true;
    bool write_watch = false;
    bool disk_cache = true;
    std::string pipeline_cache_dir;
    size_t resident_budget_bytes = 512u * 1024u * 1024u;
    size_t srt_table_cache_max_bytes = 16u * 1024u * 1024u;
    uint32_t max_inflight = 6u;
    bool wsi_zerocopy = true;
    uint32_t trace_flush_every_n = 0u;
    uint32_t trace_max_events = 200000u;
    bool trace_subspans = false;
    bool demand_d2h = false;
    bool async_sync = true;
    bool gpu_detile = true;
    int gpu_afbc_encode_override = -1; /* -1: auto (!is_llvmpipe_), 0: off, 1: on */
    bool gpu_afbc_encode = false;
    bool spv_disk_cache = true;
    bool srdt_audit = false;
    std::string trace_json_path;
    bool force_fs_buf_bda_rw = false;
    bool force_tex_bda_rw = false;
    bool force_indirect_bda_rw = false;
    bool allow_nterp_fallback = false;
    uint64_t lockstep_max_compute_threads = 65536ULL;
    bool eds_enabled = true;
    bool push_desc_enabled = true;
    bool bindless_enabled = true;
    bool async_prelift = true;
    /* Phase 9A: Multi-threaded secondary command buffer recording */
    bool mt_record = true;
    uint32_t mt_record_threshold = 256u;
    uint32_t mt_record_threads = 4u;
    size_t uma_max_chunk_bytes = 0u;
    bool exit_diag = false;
    bool gpl_enabled = false;
    bool gpl_fast_link = true;
    bool shader_object_enabled = false;
    bool comp_g2g_bda = true;
    bool linear_uma_rt = true;
    bool async_uma_writes = true;
    bool write_watch_uma = true;
    WriteWatchMode write_watch_mode = WriteWatchMode::kMprotect;
    bool srdt_cache = true;
    bool fast_uma_desc = false;
    bool persistent_gpu_pt = false;
    bool gpu_pass_timing = false;
    bool diag_g2g_ww = false;
    uint32_t timeline_spin_us = 300u;
    bool timeline_spin_us_set = false;
    bool timeline_spin_backoff = false;
    bool timeline_marker_poll = true;
    bool lazy_udmabuf = true;
    size_t lazy_udmabuf_chunk_bytes = 8u * 1024u * 1024u;
    bool bda_tlb = true;
    bool async_xfer_queue = false;
    bool exec_lock_split = true;
    bool lazy_flush = false;
    bool lazy_flush_explicit = false;
    bool selective_optimal_rt = true;
    bool host_present_direct = true;
    bool direct_desc_fastpath = true;
    bool direct_pka_aligned4 = true;
};

/** Phase 6E: Canonical key for persistent VkSampler LRU cache (512 entries). */
struct SamplerCacheKey {
    uint32_t flags = 0;
    uint32_t mag_filter = 0;
    uint32_t min_filter = 0;
    uint32_t mip_mode = 0;
    uint32_t addr_u = 0;
    uint32_t addr_v = 0;
    uint32_t addr_w = 0;
    uint32_t lod_bias_bits = 0;
    uint32_t aniso_enable = 0;
    uint32_t max_aniso_bits = 0;
    uint32_t compare_enable = 0;
    uint32_t compare_op = 0;
    uint32_t min_lod_bits = 0;
    uint32_t max_lod_bits = 0;
    uint32_t border_color = 0;
    uint32_t reduction_mode = 0;
    uint32_t use_custom_border = 0;
    uint32_t unnormalized_coordinates = 0;
    uint32_t custom_border_rgba[4] = {};

    bool operator==(const SamplerCacheKey &o) const {
        return std::memcmp(this, &o, sizeof(SamplerCacheKey)) == 0;
    }
};

struct SamplerCacheKeyHash {
    size_t operator()(const SamplerCacheKey &k) const {
        const auto *w = reinterpret_cast<const uint32_t *>(&k);
        constexpr size_t n = sizeof(SamplerCacheKey) / sizeof(uint32_t);
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (size_t i = 0; i < n; ++i) {
            h = (h ^ w[i]) * 0xbf58476d1ce4e5b9ULL;
            h ^= h >> 27;
        }
        return static_cast<size_t>(h);
    }
};

/** Size in bytes of FaultFeedbackHeader (20 uint32_t words including vary_srdt_va). */
static constexpr size_t kFaultFeedbackHeaderBytes = 80u;

/** Phase 6F / v135: Per-in-flight-frame command & descriptor ring slot (N = 6). */
static constexpr uint32_t kMaxInFlightFrames = 6u;

struct FrameSlot {
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkQueryPool ts_query_pool = VK_NULL_HANDLE;
    bool ts_query_active = false;
    static constexpr uint32_t kMaxPassTsQueries = 128u;
    VkQueryPool pass_ts_pool = VK_NULL_HANDLE;
    uint32_t pass_ts_used = 0u;
    std::vector<GpuPassSpan> pass_ts_spans;
    uint64_t timeline_value = 0;
    uint64_t submit_start_us = 0;
    uint64_t submit_end_us = 0;
    uint32_t gfx_passes = 0;
    bool in_flight = false;
    bool has_uma_bda_writes = false;
    bool uma_write_unbounded = false;
    std::vector<UmaWriteRange> uma_written_ranges;
    std::vector<BatchedFaultCheck> fault_checks;
    std::vector<PooledImageEntry> deferred_images;
    std::vector<VkSampler> deferred_samplers;
    std::vector<VkFramebuffer> deferred_framebuffers;
    std::vector<VkDescriptorSet> deferred_msaa_desc_sets;
    std::vector<std::pair<uint8_t *, size_t>> bda_snaps;
    std::vector<uint32_t> bda_as_nrs;
    struct DirectBufEntry {
        VkDescriptorBufferInfo info{};
        const void *cpu_ptr = nullptr;
    };
    struct DirectSet1Key {
        VkDescriptorBufferInfo bufs[16];
        bool operator==(const DirectSet1Key &o) const noexcept {
            for (uint32_t i = 0u; i < 16u; ++i) {
                if (bufs[i].buffer != o.bufs[i].buffer ||
                    bufs[i].offset != o.bufs[i].offset ||
                    bufs[i].range != o.bufs[i].range) {
                    return false;
                }
            }
            return true;
        }
    };
    struct DirectSet1KeyHash {
        size_t operator()(const DirectSet1Key &k) const noexcept {
            uint64_t h = 0x9E3779B97F4A7C15ULL;
            auto mix = [&](uint64_t v) {
                h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            };
            for (uint32_t i = 0u; i < 16u; ++i) {
                mix(reinterpret_cast<uint64_t>(k.bufs[i].buffer));
                mix(static_cast<uint64_t>(k.bufs[i].offset));
                mix(static_cast<uint64_t>(k.bufs[i].range));
            }
            return static_cast<size_t>(h);
        }
    };
    VkDescriptorBufferInfo direct_dummy_buf{};
    std::unordered_map<uint64_t, DirectBufEntry> direct_buf_cache;
    std::unordered_map<DirectSet1Key, VkDescriptorSet, DirectSet1KeyHash> direct_set1_cache;
};

/** Track IDs used in Perfetto Chrome-JSON traces emitted via VULKEND_TRACE_JSON. */
static constexpr uint32_t kTraceTidCpu = 1u;
static constexpr uint32_t kTraceTidSync = 2u;
static constexpr uint32_t kTraceTidKernel = 3u;
static constexpr uint32_t kTraceTidGpuSlotBase = 10u;
static constexpr uint32_t kTraceTidCounters = 20u;

struct TraceEvent {
    const char *name = "";
    const char *cat = "vulkend";
    char ph = 'X';
    uint32_t tid = kTraceTidCpu;
    uint64_t ts_us = 0;
    uint64_t dur_us = 0;
    uint32_t slot = 0;
    uint32_t kicks = 0;
    bool has_slot_args = true;
    uint8_t extra_count = 0;
    const char *extra_keys[8] = {};
    uint64_t extra_vals[8] = {};
    const char *site = nullptr;
};

struct ActiveRenderPassState {
    bool open = false;
    uint32_t rt_count = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageView color_views[VULKEND_MAX_COLOR_RTS] = {};
    VkImageView msaa_color_views[VULKEND_MAX_COLOR_RTS] = {};
    VkImageView ds_view = VK_NULL_HANDLE;
    VkImageView ds_resolve_view = VK_NULL_HANDLE;
    bool has_depth = false;
    bool has_stencil = false;
    VkRect2D render_area{};
    uint32_t view_mask = 0;
    uint32_t layer_count = 1;
    int gpu_pass_span_idx = -1;
};

struct AsyncBatchState {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint32_t kick_count = 0;
    uint32_t gfx_pass_count = 0;
    bool has_uma_bda_writes = false;
    bool uma_write_unbounded = false;
    std::vector<UmaWriteRange> uma_written_ranges;
    bool has_pending_compute_writes = false;
    ActiveRenderPassState active_rp{};
    struct ActiveCmdState {
        bool valid = false;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorSet desc_sets[4] = {};
        bool set1_dyn_valid = false;
        uint32_t set1_dyn_offsets[16] = {};
        bool push_set0_valid = false;
        VkDescriptorBufferInfo push_set0_bufs[5] = {};
        bool blend_const_valid = false;
        float blend_constants[4] = {};
        bool stencil_cmp_valid = false;
        uint32_t stencil_cmp_front = 0;
        uint32_t stencil_cmp_back = 0;
        bool stencil_wm_valid = false;
        uint32_t stencil_wm_front = 0;
        uint32_t stencil_wm_back = 0;
        bool stencil_ref_valid = false;
        uint32_t stencil_ref_front = 0;
        uint32_t stencil_ref_back = 0;
        bool eds1_valid = false;
        VkCullModeFlags cull_mode = 0;
        VkFrontFace front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkBool32 depth_test = VK_FALSE;
        VkBool32 depth_write = VK_FALSE;
        VkCompareOp depth_compare_op = VK_COMPARE_OP_NEVER;
        VkBool32 depth_bounds_test = VK_FALSE;
        VkBool32 stencil_test = VK_FALSE;
        VkStencilOpState stencil_front{};
        VkStencilOpState stencil_back{};
        bool eds2_valid = false;
        VkBool32 rasterizer_discard = VK_FALSE;
        VkBool32 depth_bias_enable = VK_FALSE;
        VkBool32 primitive_restart = VK_FALSE;
        bool eds3_valid = false;
        uint32_t eds3_rt_count = 0;
        VkBool32 eds3_blend_en[VULKEND_MAX_COLOR_RTS] = {};
        VkColorBlendEquationEXT eds3_blend_eq[VULKEND_MAX_COLOR_RTS] = {};
        VkColorComponentFlags eds3_write_mask[VULKEND_MAX_COLOR_RTS] = {};
        bool viewport_valid = false;
        VkViewport viewport{};
        bool scissor_valid = false;
        VkRect2D scissor{};
        struct BoundVb {
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceSize offset = 0;
        };
        BoundVb vbs[VULKEND_MAX_VERTEX_BINDINGS]{};
        VkBuffer ib_buffer = VK_NULL_HANDLE;
        VkDeviceSize ib_offset = 0;
        VkIndexType ib_type = VK_INDEX_TYPE_UINT16;
    };
    ActiveCmdState cmd_state{};
    /* v144 P4.2: Batch-lifetime FAU & fault_fb arena deduplication (survives render-pass switches). */
    bool last_vs_fau_valid = false;
    size_t last_vs_fau_bytes = 0;
    uint64_t last_vs_fau_hash = 0;
    ArenaAllocation last_vs_fau_alloc{};
    bool last_fs_fau_valid = false;
    uint64_t last_fs_fau_hash = 0;
    ArenaAllocation last_fs_fau_alloc{};
    bool last_fault_fb_valid = false;
    ArenaAllocation last_fault_fb_alloc{};
    std::vector<BatchedSsbo> ssbos;
    std::vector<std::pair<uint8_t *, size_t>> bda_snaps;
    std::vector<BatchedFaultCheck> fault_checks;
    std::vector<uint32_t> bda_as_nrs;
    std::vector<PooledImageEntry> deferred_images;
    std::vector<VkSampler> deferred_samplers;
    std::vector<VkFramebuffer> deferred_framebuffers;
    std::vector<VkDescriptorSet> deferred_msaa_desc_sets;
    std::unordered_set<uint64_t> scanned_indirect_roots;
    std::unordered_set<uint64_t> scanned_fau_bda_bases;
    vulkend_fault_cb_t last_fault_cb = nullptr;
    void *last_fault_user = nullptr;
    struct CachedGfxBdaTable {
        uint32_t as_nr = 0;
        uint64_t bda_gen = 0;
        uint64_t srt_hash = 0;
        bool has_tex_dir = false;
        bool radix_mode = false;
        bool compact_gpu_walk = false;
        ArenaAllocation alloc{};
    };
    static constexpr size_t kMaxCachedGfxBdaTables = 32u;
    std::vector<CachedGfxBdaTable> cached_gfx_bdas;
    uint32_t cached_radix_as = UINT32_MAX;
    uint64_t cached_radix_gen = 0u;
    uint64_t cached_radix_arena_wraps = 0u;
    std::vector<vulkend_bda_hash_slot_t> cached_radix_l1;
};

/** Key for reusable transient (guest_va == 0) RT/DS attachments. */
struct TransientAttachmentKey {
    uint32_t slot_index = 0; /* 0..7 color RT slot, 8 depth/stencil */
    uint32_t width = 0;
    uint32_t height = 0;
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageUsageFlags usage = 0;

    bool operator==(const TransientAttachmentKey &o) const {
        return slot_index == o.slot_index && width == o.width && height == o.height &&
               vk_format == o.vk_format && aspect_mask == o.aspect_mask &&
               samples == o.samples && usage == o.usage;
    }
};

struct TransientAttachmentKeyHash {
    size_t operator()(const TransientAttachmentKey &k) const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&h](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(k.slot_index);
        mix(k.width);
        mix(k.height);
        mix(static_cast<uint64_t>(k.vk_format));
        mix(static_cast<uint64_t>(k.aspect_mask));
        mix(static_cast<uint64_t>(k.samples));
        mix(static_cast<uint64_t>(k.usage));
        return static_cast<size_t>(h);
    }
};

struct TransientAttachmentEntry {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint64_t lru_tick = 0;
    uint32_t last_rt_as_nr = UINT32_MAX;
    uint64_t last_rt_guest_va = 0;
};

/** Exact overlap classification between a compute job and dirty resident surfaces. */
struct ComputeOverlapInfo {
    bool overlap_all = false;
    bool hit_ssbo = false;
    bool hit_tex = false;
    bool hit_fau = false;
    bool hit_unres = false;
    std::vector<ResidentSurfaceKey> keys;
};

struct VulkendV142TestAccess;
struct VulkendV160TestAccess;

struct VulkanRuntimeTestPeer;

class VulkanRuntime {
    friend struct VulkanRuntimeTestPeer;
    friend struct VulkendV142TestAccess;
    friend struct VulkendV160TestAccess;
    friend struct VulkendV161TestAccess;
    friend struct VulkendV164TestAccess;
    friend struct VulkendV166TestAccess;
public:
    ~VulkanRuntime() { destroy(); }
    bool init(const vulkend_config_t *cfg, struct vulkend_mem *mem);

    bool stage_afbc_texture_plane(uint32_t as_nr, uint64_t p_va, uint64_t p_surfaces_va,
                                  uint64_t p_bytes, uint32_t p_w, uint32_t p_h,
                                  uint32_t p_row_stride, uint32_t p_bpp,
                                  uint32_t p_arr, uint32_t p_levels,
                                  uint8_t p_sb_size, bool p_ytr, bool p_tiled_hdr,
                                  vulkend_stats_t *stats,
                                  uint32_t p_afbc_plane_size = 0u,
                                  bool p_split_block = false) {
        std::lock_guard<std::mutex> lk(exec_mu_);
        return stage_afbc_texture_plane_locked(as_nr, p_va, p_surfaces_va, p_bytes,
                                               p_w, p_h, p_row_stride, p_bpp,
                                               p_arr, p_levels, p_sb_size, p_ytr,
                                               p_tiled_hdr, stats,
                                               p_afbc_plane_size, p_split_block);
    }
    uint64_t afbc_decoded_cache_hits() const { return afbc_decoded_cache_hits_; }
    uint64_t afbc_decoded_cache_misses() const { return afbc_decoded_cache_misses_; }
    bool stage_bda_pages_ro_for_test(uint32_t as_nr, uint64_t guest_va, size_t size_bytes,
                                     vulkend_stats_t *stats) {
        return stage_bda_pages_ro(as_nr, guest_va, size_bytes, stats);
    }
    const void *arena_slab_mapped() const { return arena_.slab_mapped; }
    uint64_t arena_slab_bda() const { return static_cast<uint64_t>(arena_.slab_bda); }
    void destroy();

    bool arena_alloc(size_t size, size_t align, ArenaAllocation *out_alloc, vulkend_stats_t *stats);
    void arena_commit_batch(uint64_t timeline_value);
    void arena_reclaim_completed(vulkend_stats_t *stats);

    bool exec_compute(const vulkend::gpu::DecodedComputeJob &job,
                      vulkend_stats_t *stats,
                      vulkend_fault_cb_t fault_cb,
                      void *fault_user);

    bool exec_graphics(const vulkend_graphics_pass_t *pass,
                       vulkend_stats_t *stats,
                       vulkend_fault_cb_t fault_cb,
                       void *fault_user);

    bool exec_graphics_batch(const vulkend_graphics_pass_t *passes,
                             uint32_t pass_count,
                             vulkend_stats_t *stats,
                             vulkend_fault_cb_t fault_cb,
                             void *fault_user);

    const char *last_gfx_reject_reason() const noexcept { return last_gfx_reject_reason_; }
    const char *last_compute_reject_reason() const noexcept { return last_compute_reject_reason_; }

    int flush_cache2(uint32_t flush_flags, vulkend_stats_t *stats);
    int flush_pending(vulkend_stats_t *stats);
    int flush_pending_ex(vulkend_flush_mode_t mode, vulkend_stats_t *stats);
    int flush_va_range(uint32_t as_nr, uint64_t guest_va, size_t size_bytes, vulkend_stats_t *stats);
    int flush_va_range_up_to_tl(uint32_t as_nr, uint64_t guest_va, size_t size_bytes,
                                uint64_t max_tl_cap, vulkend_stats_t *stats);
    bool try_flush_va_range_lockfree(uint32_t as_nr, uint64_t guest_va,
                                     size_t size_bytes, uint64_t max_tl_cap);
    void invalidate_guest_ranges(uint32_t as_nr, const vulkend_guest_range_t *ranges,
                                 size_t count);
    int register_phys_slab(void *host_base, size_t size_bytes, uint64_t phys_base, int memfd = -1);
    int flat_bo_alloc(size_t size_bytes, vulkend_flat_bo_info_t *out_bo);
    int flat_bo_retire(uint64_t bo_id);
    int poll_reclaim_retired(size_t *out_reclaimed);
    int set_retired_bo_watermark(size_t max_bytes);
    int get_relaxed_mmu_stats(vulkend_relaxed_mmu_stats_t *out_stats) const;
    int notify_va_map(uint32_t as_nr, uint64_t guest_va, void *host_ptr,
                      size_t size_bytes, uint32_t perm_flags);
    int notify_va_unmap(uint32_t as_nr, uint64_t guest_va, size_t size_bytes);
    int get_gpu_pt_info(uint32_t as_nr, vulkend_gpu_pt_info_t *out_info) const;
    uint64_t translate_gpu_pt(uint32_t as_nr, uint64_t guest_va,
                              uint32_t required_perm, int *out_faulted) const;
    int export_surface_dmabuf(uint32_t as_nr, uint64_t guest_va,
                              int *out_fd, uint64_t *out_modifier, uint32_t *out_stride);
    int export_surface_dmabuf_sync(uint32_t as_nr, uint64_t guest_va,
                                   int *out_dmabuf_fd, int *out_sync_fd,
                                   uint64_t *out_modifier, uint32_t *out_stride);
    uint64_t get_timeline_value() const;
    uint64_t get_submitted_timeline_value() const;
    uint64_t external_trace_now_us() const;
    void record_external_trace_slice(const char *name, const char *cat, uint32_t tid,
                                     uint64_t ts_us, uint64_t dur_us,
                                     const char *k0, uint64_t v0,
                                     const char *k1, uint64_t v1);
    void record_external_trace_counter(const char *name, const char *key, uint64_t val);
    void set_external_mmu_stats(uint64_t tlb_hits, uint64_t tlb_misses, uint64_t lpae_walks);
    void record_frame_rusage_counters();
    void get_prof_breakdown(vulkend_prof_breakdown_t *out) const;
    int wait_timeline_value(uint64_t value, uint64_t timeout_ns);
    int submit_async_timeline_fence(uint64_t *out_value);
    uint64_t reserve_pending_timeline();
    uint64_t host_present_create(const vulkend_host_surface_desc_t *desc, uint32_t *out_image_count);
    int host_present_register_image(uint64_t swapchain_handle, uint32_t img_idx, uint64_t guest_va,
                                    uint32_t width, uint32_t height, uint32_t vk_format);
    int host_present_acquire(uint64_t swapchain_handle, uint64_t timeout_ns, uint32_t *out_host_idx);
    void host_present_arm(uint64_t swapchain_handle, uint32_t guest_img_idx);
    int host_present_submit(uint64_t swapchain_handle, uint32_t guest_img_idx);
    void host_present_destroy(uint64_t swapchain_handle);
    void flush_trace_and_profile_on_exit();
    int sync_signal(uint32_t as_nr, uint64_t sync_va, uint64_t value,
                    bool is_64bit, bool is_add, vulkend_stats_t *stats);

    ShaderCache &shader_cache() { return shader_cache_; }
    const ShaderCache &shader_cache() const { return shader_cache_; }
    bool has_bda() const { return has_bda_; }
    bool bda_tlb_enabled() const { return has_bda_ && env_.bda_tlb; }
    bool bda_tlb_subgroup_enabled() const { return has_bda_ && env_.bda_tlb && host_bda_tlb_subgroup_ok_; }
    bool bda_tlb_subgroup_vs_enabled() const { return has_bda_ && env_.bda_tlb && host_bda_tlb_subgroup_vs_ok_; }
    bool has_dynamic_rendering() const { return has_dynamic_rendering_; }
    bool has_vertex_divisor() const { return has_vertex_divisor_; }
    bool has_index_type_uint8() const { return has_index_type_uint8_; }
    bool has_sync2() const { return has_sync2_; }
    bool has_shader_float16() const { return has_shader_float16_; }
    bool has_precise_occlusion() const { return has_precise_occlusion_; }
    bool has_shader_atomic_float() const { return has_shader_atomic_float_; }
    bool has_shader_clock() const { return has_shader_clock_; }
    bool has_conservative_rasterization() const { return has_conservative_rasterization_; }
    bool has_rast_order_color_att() const { return has_rast_order_color_att_; }
    bool has_eds1() const { return has_eds1_; }
    bool has_eds2() const { return has_eds2_; }
    bool has_eds3() const { return has_eds3_; }
    bool has_push_desc() const { return has_push_desc_; }
    bool has_bindless() const { return has_bindless_; }
    VkSampleCountFlags supported_color_samples() const { return supported_color_samples_; }
    VkSampleCountFlags supported_depth_samples() const { return supported_depth_samples_; }

    const VkDispatch &vk() const { return vk_; }
    VkDevice device() const { return device_; }
    VkQueue queue() const { return queue_; }
    VkCommandPool cmd_pool() const {
        return frame_slots_[active_slot_].cmd_pool != VK_NULL_HANDLE ? frame_slots_[active_slot_].cmd_pool : cmd_pool_;
    }
    VkDescriptorPool desc_pool() const {
        return frame_slots_[active_slot_].desc_pool != VK_NULL_HANDLE ? frame_slots_[active_slot_].desc_pool : desc_pool_;
    }
    VkDescriptorSetLayout gfx_set0_layout() const { return gfx_set0_layout_; }
    VkDescriptorSetLayout gfx_set2_layout() const { return gfx_set2_layout_; }
    VkDescriptorSetLayout gfx_set3_layout() const { return gfx_set3_layout_; }
    VkPipelineLayout graphics_layout() const { return graphics_layout_; }
    struct vulkend_mem *mem() const { return mem_; }
    const vulkend_config_t &cfg() const { return cfg_; }
    std::vector<PooledImageEntry> &image_pool() const { return image_pool_; }
    std::mutex &exec_mutex() { return exec_mu_; }

    uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const {
        return find_mem_type(type_bits, props);
    }
    bool submit_and_wait_timeline(VkCommandBuffer cmd, uint64_t *out_val,
                                  vulkend_stats_t *stats = nullptr,
                                  uint64_t pre_sig_val = 0u,
                                  uint64_t *out_submit_us = nullptr,
                                  uint64_t *out_wait_us = nullptr);

private:
    bool load_icd(const char *override_path);
    bool create_device();
    bool init_arena(size_t bytes);
    bool init_compute_descriptors();
    bool init_graphics_descriptors();
    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags props) const;

    void init_env_config();
    std::string pipeline_cache_file_path() const;
    void save_pipeline_cache_to_disk() const;
    void write_trace_json_if_enabled() const;
    void emit_prof_summary_locked();
    void sample_slot_gpu_timestamp_locked(FrameSlot &slot, uint32_t slot_idx);
    VkSampler get_or_create_sampler_locked(const vulkend_sampler_desc_t &sd);
    void destroy_sampler_cache_locked();

    bool submit_async_timeline(VkCommandBuffer cmd, uint64_t *out_val,
                               vulkend_stats_t *stats = nullptr,
                               uint64_t pre_sig_val = 0u);
    bool wait_timeline_value(uint64_t val);
    bool tl_mailbox_active() const {
        return env_.timeline_marker_poll && tl_mailbox_ptr_ != nullptr &&
               tl_mailbox_buf_ != VK_NULL_HANDLE;
    }
    static inline bool timeline_marker_reached(uint32_t cur32, uint32_t target32) {
        return static_cast<int32_t>(cur32 - target32) >= 0;
    }
    void emit_timeline_marker_locked(VkCommandBuffer cmd, uint64_t sig_val);
    uint64_t reserve_pending_timeline_locked();
    void record_tl_wake_us(uint64_t tl_val) const;
    double compute_wakeup_lag_p50_us() const;
    bool reclaim_slot_locked(FrameSlot &slot, vulkend_stats_t *stats);
    bool reclaim_completed_slots_locked(vulkend_stats_t *stats);
    bool reclaim_oldest_inflight_slot_locked(vulkend_stats_t *stats);
    bool wait_all_slots_locked(vulkend_stats_t *stats);

    bool ensure_batch_open_locked();
    void close_active_render_pass_locked(VkCommandBuffer cmd);
    void emit_full_barrier_locked(VkCommandBuffer cmd);
    void emit_host_read_barrier_locked(VkCommandBuffer cmd);
    bool flush_batch_locked(vulkend_stats_t *stats, bool flush_surfaces = true, bool wait_gpu = true,
                            const std::vector<ResidentSurfaceKey> *only_surface_keys = nullptr,
                            FlushReason reason = FlushReason::kExternal,
                            bool allow_unlock_exec = false,
                            uint64_t *out_done_val = nullptr,
                            bool skip_msaa_layered = false,
                            bool allow_async_zero_rb = false,
                            bool *out_submitted_async = nullptr);
    int begin_gpu_pass_ts_locked(VkCommandBuffer cmd, GpuPassKind kind);
    void end_gpu_pass_ts_locked(VkCommandBuffer cmd, int span_idx);
    size_t resident_surface_budget_bytes() const;

    ResidentSurfaceEntry *find_resident_surface_locked(const ResidentSurfaceKey &key);
    ResidentSurfaceEntry *find_dirty_resident_compat_locked(const ResidentSurfaceKey &probe);
    ResidentSurfaceEntry *acquire_resident_surface_locked(const ResidentSurfaceKey &key,
                                                          uint32_t bpp,
                                                          uint32_t row_stride,
                                                          const vulkend_afbc_desc_t &afbc_desc);
    bool flush_dirty_resident_surfaces_locked(VkCommandBuffer cmd,
                                              std::vector<PendingSurfaceWriteback> *out_wbs,
                                              vulkend_stats_t *stats,
                                              const std::vector<ResidentSurfaceKey> *only_keys = nullptr,
                                              bool *out_more_dirty = nullptr,
                                              std::vector<VkDescriptorSet> *out_deferred_msaa_sets = nullptr,
                                              bool skip_msaa_layered = false);
    void collect_dirty_resident_overlapping_locked(uint32_t as_nr,
                                                   uint64_t guest_va,
                                                   size_t size_bytes,
                                                   std::vector<ResidentSurfaceKey> *out_keys);
    bool collect_compute_overlapping_surfaces_locked(const vulkend::gpu::DecodedComputeJob &job,
                                                     ComputeOverlapInfo *out) const;
    void destroy_resident_surfaces_locked();
    VkImageView get_or_create_resident_tex_view_locked(ResidentSurfaceEntry *tre,
                                                       const VkComponentMapping &swz,
                                                       VkFormat view_fmt = VK_FORMAT_UNDEFINED,
                                                       VkImageAspectFlags view_aspect = 0u);
    void destroy_resident_entry_views_locked(ResidentSurfaceEntry &entry,
                                             std::vector<PooledImageEntry> *defer_list);
    TransientAttachmentEntry *acquire_transient_attachment_locked(const TransientAttachmentKey &key,
                                                                  bool *out_hit = nullptr);
    void destroy_transient_attachments_locked();
    static bool demand_flush_surface_cb(void *user, uint32_t as_nr, uint64_t guest_va,
                                        void *host_ptr, size_t size_bytes);
    bool flush_single_surface_to_host_locked(uint32_t as_nr, uint64_t guest_va,
                                             void *host_ptr, size_t size_bytes);
    bool arm_dirty_surfaces_for_demand_d2h_locked(vulkend_stats_t *stats);

    bool acquire_cached_host_buffer_locked(uint32_t as_nr,
                                           uint64_t guest_va,
                                           size_t size_bytes,
                                           VkBufferUsageFlags usage,
                                           VkBuffer *out_buf,
                                           VkDeviceSize *out_offset,
                                           vulkend_stats_t *stats);
    void destroy_host_buffer_cache_locked();

    bool exec_graphics_locked(const vulkend_graphics_pass_t *pass,
                              bool allow_async_batch,
                              vulkend_stats_t *stats,
                              vulkend_fault_cb_t fault_cb,
                              void *fault_user);
    const char *last_gfx_reject_reason_ = nullptr;
    const char *last_compute_reject_reason_ = nullptr;
    bool try_import_host_buffer(void *host_ptr, size_t size,
                                VkBuffer *out_buf, VkDeviceMemory *out_mem,
                                VkDeviceSize *out_offset,
                                bool require_coherent = false,
                                const char **out_fail_step = nullptr,
                                VkResult *out_fail_rc = nullptr,
                                uint32_t *out_mem_type = nullptr,
                                VkDeviceSize *out_mem_size = nullptr) const;
    bool try_import_dmabuf_buffer(int dmabuf_fd, size_t size,
                                  VkBuffer *out_buf, VkDeviceMemory *out_mem,
                                  bool require_coherent = false,
                                  const char **out_fail_step = nullptr,
                                  VkResult *out_fail_rc = nullptr,
                                  uint32_t *out_mem_type = nullptr,
                                  VkDeviceSize *out_mem_size = nullptr,
                                  bool *out_dedicated = nullptr) const;
    /** Resolves a host pointer range to its backing non-dedicated ImportedPhysSlab VkDeviceMemory. */
    bool resolve_uma_slab_memory(const void *host_ptr, size_t size_bytes,
                                 VkDeviceMemory *out_mem, VkDeviceSize *out_mem_offset,
                                 VkDeviceSize *out_mem_size, uint32_t *out_mem_type,
                                 bool *out_via_udmabuf) const;
    bool resolve_uma_bda(const void *host_ptr, uint64_t *out_bda) const;
    bool resolve_uma_buffer(const void *host_ptr, size_t size_bytes,
                            VkBuffer *out_buf, VkDeviceSize *out_offset,
                            bool for_ssbo = false) const;
    bool resolve_uma_bda_to_buffer(uint64_t uma_bda, size_t size_bytes,
                                   VkBuffer *out_buf, VkDeviceSize *out_offset,
                                   void **out_host_ptr, bool for_ssbo = false) const;
    bool is_hostptr_uma_slab(const void *host_ptr) const;
    bool can_write_watch_host_ptr(const void *host_ptr) const;
    bool arm_surface_write_watch_locked(ResidentSurfaceEntry *e, size_t raw_bytes);
    void unarm_surface_write_watch_locked(ResidentSurfaceEntry *e);
    void register_resident_image_range_locked(const ResidentSurfaceEntry *e, size_t raw_bytes);
    void unregister_resident_image_range_locked(const ResidentSurfaceKey &key);
    bool decode_srt_tables_cached_locked(uint32_t as_nr, uint64_t srdt_va, uint32_t table_count,
                                         const std::vector<vulkend::gpu::SrtTable> **out_tables,
                                         bool tex_samp_only = false,
                                         bool ignore_non_attr_bufs = false);
    uint8_t *acquire_bda_snap_locked(size_t size_bytes);
    void release_bda_snaps_locked(std::vector<std::pair<uint8_t *, size_t>> &snaps);
    /**
     * Stages all unstaged 4KB guest pages overlapping [guest_va, guest_va + size_bytes)
     * into the frame arena as read-only BDA pages. Already-registered pages in `bda_radix`
     * are preserved so sub-page objects sharing a 4KB page never clobber one another.
     */
    bool stage_bda_pages_ro(uint32_t as_nr, uint64_t guest_va, size_t size_bytes,
                            vulkend_stats_t *stats);
    /**
     * Stages all unstaged 4KB guest pages overlapping [guest_va, guest_va + size_bytes)
     * into the frame arena as read-write BDA pages, reusing any already-registered
     * arena or zero-copy pages without clobbering sibling objects on the same 4KB page.
     * Appends exact [guest_va, guest_va + size_bytes) writeback slices for arena-backed pages.
     */
    bool stage_bda_pages_rw(uint32_t as_nr, uint64_t guest_va, size_t size_bytes,
                            std::vector<BatchedSsbo> *out_writebacks,
                            vulkend_stats_t *stats);
    /**
     * Decodes a single- or multi-layer AFBC texture plane into linear staging arena
     * memory (with content-hashed decoded-layer caching) and registers a read-only BDA
     * mapping at `p_va`. Shared by both compute and graphics fragment texture staging.
     */
    bool stage_afbc_texture_plane_locked(uint32_t as_nr, uint64_t p_va, uint64_t p_surfaces_va,
                                         uint64_t p_bytes, uint32_t p_w, uint32_t p_h,
                                         uint32_t p_row_stride, uint32_t p_bpp,
                                         uint32_t p_arr, uint32_t p_levels,
                                         uint8_t p_sb_size, bool p_ytr, bool p_tiled_hdr,
                                         vulkend_stats_t *stats,
                                         uint32_t p_afbc_plane_size = 0u,
                                         bool p_split_block = false);
    bool fill_bda_radix_table(uint32_t as_nr, vulkend_bda_hash_slot_t *slots,
                              uint32_t *fault_fb_words, vulkend_stats_t *stats,
                              uint32_t *out_overflow);
    void stage_indirect_bda_ptrs(uint32_t as_nr, std::vector<BatchedSsbo> *ssbos,
                                 vulkend_stats_t *stats, uint32_t max_hops = 3u,
                                 const uint32_t *fau_words = nullptr, uint32_t fau_count = 0u,
                                 const std::vector<ArenaAllocation> *extra_roots = nullptr,
                                 bool allow_rw = true);
    VkRenderPass get_or_create_render_pass(const VkFormat *color_fmts,
                                           const VkAttachmentLoadOp *color_loads,
                                           const VkAttachmentStoreOp *color_stores,
                                           uint32_t rt_count,
                                           VkSampleCountFlagBits samples,
                                           bool has_resolve,
                                           bool has_ds,
                                           VkFormat ds_fmt,
                                           VkAttachmentLoadOp depth_load,
                                           VkAttachmentStoreOp depth_store,
                                           bool has_input_attachments = false);

    vulkend_config_t cfg_{};
    struct vulkend_mem *mem_ = nullptr;
    VkDispatch vk_{};
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev_ = VK_NULL_HANDLE;
    bool initialized_ = false;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set0_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set1_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set2_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set3_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout compute_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout gfx_set0_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout gfx_set1_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout gfx_set2_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout gfx_set3_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout graphics_layout_ = VK_NULL_HANDLE;
    VkPipelineCache pipe_cache_ = VK_NULL_HANDLE;
    VkSemaphore timeline_sem_ = VK_NULL_HANDLE;
    uint64_t timeline_next_ = 1;
    std::atomic<uint64_t> pending_open_tl_{0};
    bool batch_had_lazy_sync_ = false;
    bool has_amd_buffer_marker_ = false;
    VkBuffer tl_mailbox_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory tl_mailbox_mem_ = VK_NULL_HANDLE;
    std::atomic<uint32_t> *tl_mailbox_ptr_ = nullptr;
    bool has_bda_ = false;
    bool has_timeline_sem_ = false;
    bool has_dynamic_rendering_ = false;
    bool has_vertex_divisor_ = false;
    bool has_index_type_uint8_ = false;
    bool has_sync2_ = false;
    bool has_shader_float16_ = false;
    bool has_precise_occlusion_ = false;
    bool has_depth_clamp_ = false;
    bool has_depth_clip_enable_ = false;
    bool has_non_seamless_cube_map_ = false;
    bool has_depth_bias_clamp_ = false;
    bool has_sampler_anisotropy_ = false;
    bool has_custom_border_color_ = false;
    bool has_sampler_filter_minmax_ = false;
    bool has_etc2_ = false;
    bool has_astc_ldr_ = false;
    bool has_bc_ = false;
    bool has_dual_src_blend_ = false;
    bool has_logic_op_ = false;
    bool has_independent_blend_ = false;
    bool has_sample_rate_shading_ = false;
    bool has_wide_lines_ = false;
    bool has_alpha_to_one_ = false;
    bool has_shader_atomic_float_ = false;
    bool has_shader_clock_ = false;
    bool has_conservative_rasterization_ = false;
    bool has_rast_order_color_att_ = false;
    bool has_provoking_vertex_ = false;
    bool has_multiview_ = false;
    float max_sampler_anisotropy_ = 1.0f;
    bool has_ext_mem_host_ = false;
    bool has_ext_mem_fd_ = false;
    bool has_ext_mem_dmabuf_ = false;
    bool has_ext_img_drm_mod_ = false;
    bool has_ext_sem_fd_ = false;
    bool has_gpl_ = false;
    bool has_shader_object_ = false;
    bool has_calibrated_timestamps_ = false;
    bool has_cal_clock_monotonic_ = false;
    float timestamp_period_ns_ = 0.0f;
    uint32_t timestamp_valid_bits_ = 0u;
    VkDeviceSize min_imported_host_align_ = 4096u;
    uint32_t max_storage_buffer_range_ = 128u * 1024u * 1024u;
    VkDeviceSize min_ssbo_offset_align_ = 64u;
    uint32_t max_desc_set_ssbo_dynamic_ = 0u;
    bool use_gfx_set1_dynamic_ = false;
    VkDeviceSize direct_set1_dyn_range_ = 0u;
    uint32_t phys_vendor_id_ = 0;
    uint32_t phys_device_id_ = 0;
    bool is_cpu_host_device_ = false;
    bool host_bda_tlb_subgroup_ok_ = false;
    bool host_bda_tlb_subgroup_vs_ok_ = false;
    mutable std::vector<PooledImageEntry> image_pool_;
    bool ensure_msaa_extract_resources();
    VkPipeline get_or_create_msaa_extract_pipeline(VkFormat vk_fmt, uint32_t fmt_kind);
    VkPipeline get_or_create_msaa_preload_pipeline(VkFormat vk_fmt, uint32_t fmt_kind, VkSampleCountFlagBits samples);
    bool ensure_tile_compute_resources_locked();
    void destroy_tile_compute_resources_locked();
    bool dispatch_gpu_tile_op_locked(VkCommandBuffer cmd,
                                     bool is_retile,
                                     VkBuffer src_buf, VkDeviceSize src_off, VkDeviceSize src_size,
                                     VkBuffer dst_buf, VkDeviceSize dst_off, VkDeviceSize dst_size,
                                     uint32_t width, uint32_t height, uint32_t bpp,
                                     uint32_t linear_row_stride,
                                     vulkend_stats_t *stats);
    bool dispatch_gpu_afbc_op_locked(VkCommandBuffer cmd,
                                     bool is_encode,
                                     VkBuffer src_buf, VkDeviceSize src_off, VkDeviceSize src_size,
                                     VkBuffer dst_buf, VkDeviceSize dst_off, VkDeviceSize dst_size,
                                     uint32_t width, uint32_t height, uint32_t bpp,
                                     uint32_t linear_row_stride,
                                     uint32_t body_off_bytes,
                                     uint32_t flags,
                                     vulkend_stats_t *stats);

    std::unordered_map<uint64_t, VkRenderPass> render_pass_cache_;
    VkDescriptorSetLayout msaa_ext_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout msaa_ext_pipe_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool msaa_ext_desc_pool_ = VK_NULL_HANDLE;
    VkShaderModule msaa_ext_vs_ = VK_NULL_HANDLE;
    VkShaderModule msaa_ext_fs_[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::unordered_map<uint64_t, VkPipeline> msaa_ext_pipes_;
    VkShaderModule msaa_pre_fs_[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::unordered_map<uint64_t, VkPipeline> msaa_pre_pipes_;
    VkDescriptorSetLayout tile_desc_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout tile_pipe_layout_ = VK_NULL_HANDLE;
    VkShaderModule tile_detile_mod_ = VK_NULL_HANDLE;
    VkShaderModule tile_retile_mod_ = VK_NULL_HANDLE;
    VkShaderModule afbc_decode_mod_ = VK_NULL_HANDLE;
    VkShaderModule afbc_encode_mod_ = VK_NULL_HANDLE;
    VkPipeline tile_detile_pipe_ = VK_NULL_HANDLE;
    VkPipeline tile_retile_pipe_ = VK_NULL_HANDLE;
    VkPipeline afbc_decode_pipe_ = VK_NULL_HANDLE;
    VkPipeline afbc_encode_pipe_ = VK_NULL_HANDLE;

    struct AfbcDecodedLayerKey {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t row_stride = 0;
        uint32_t bpp = 0;
        uint8_t sb_size = 0;
        bool ytr = false;
        bool tiled_hdr = false;
        size_t raw_size = 0;
        uint64_t raw_hash = 0;
        bool operator==(const AfbcDecodedLayerKey &o) const {
            return width == o.width && height == o.height && row_stride == o.row_stride &&
                   bpp == o.bpp && sb_size == o.sb_size && ytr == o.ytr &&
                   tiled_hdr == o.tiled_hdr && raw_size == o.raw_size && raw_hash == o.raw_hash;
        }
    };
    struct AfbcDecodedLayerEntry {
        AfbcDecodedLayerKey key{};
        std::vector<uint8_t> linear_pixels;
    };
    static constexpr size_t kMaxAfbcDecodedCacheEntries = 256u;
    static constexpr size_t kMaxAfbcDecodedCacheBytes = 64ULL << 20;
    std::vector<AfbcDecodedLayerEntry> afbc_decoded_cache_;
    size_t afbc_decoded_cache_bytes_ = 0u;
    uint64_t afbc_decoded_cache_hits_ = 0u;
    uint64_t afbc_decoded_cache_misses_ = 0u;
    VkImage dummy_tex_image_ = VK_NULL_HANDLE;
    VkDeviceMemory dummy_tex_mem_ = VK_NULL_HANDLE;
    VkImageView dummy_tex_view_ = VK_NULL_HANDLE;
    VkSampler dummy_sampler_ = VK_NULL_HANDLE;
    bool dummy_tex_ready_ = false;
    bool is_llvmpipe_ = false;
    bool is_mesa_22_llvmpipe_ = false;
    VkSampleCountFlags supported_color_samples_ = VK_SAMPLE_COUNT_1_BIT;
    VkSampleCountFlags supported_depth_samples_ = VK_SAMPLE_COUNT_1_BIT;
    /* Eviction is purely byte-budget driven (resident_surface_budget_bytes(),
     * configurable via VULKEND_RESIDENT_BUDGET_MB). No arbitrary entry-count cap. */
    static constexpr size_t kMaxResidentSurfaceBytes = 512u * 1024u * 1024u;
    static constexpr size_t kMaxHostBuffers = 64u;
    static constexpr size_t kMaxHostBufferBytes = 32u * 1024u * 1024u;

    static constexpr size_t kMaxTransientAttachments = 64u;
    std::unordered_map<ResidentSurfaceKey, ResidentSurfaceEntry, ResidentSurfaceKeyHash> resident_surfaces_;
    size_t resident_surface_bytes_ = 0;
    std::unordered_map<TransientAttachmentKey, TransientAttachmentEntry, TransientAttachmentKeyHash> transient_attachments_;
    std::unordered_map<HostBufferCacheKey, HostBufferCacheEntry, HostBufferCacheKeyHash> host_buf_cache_;
    size_t host_buf_cache_bytes_ = 0;
    uint64_t cache_lru_clock_ = 1;
    uint64_t msaa_write_gen_clock_ = 0;
    uint64_t batch_seq_ = 1;
    uint64_t uma_write_epoch_ = 1;
    bool gpu_ts_cal_valid_ = false;
    double gpu_ts_offset_min_us_ = 0.0;
    double gpu_ts_offset_max_us_ = 0.0;
    double gpu_ts_cal_offset_us_ = 0.0;
    uint64_t gpu_ts_cal_batches_ = 0u;
    bool refresh_calibrated_gpu_offset_locked();
    struct ImportedPhysSlab {
        uintptr_t host_base = 0;
        size_t size_bytes = 0;
        uint64_t phys_base = 0;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize buf_offset_base = 0;
        uint64_t bda_base = 0;
        bool via_udmabuf = false;
        bool coherent = true;
        uint32_t mem_type_index = UINT32_MAX;
        VkDeviceSize mem_size_bytes = 0;
        bool dedicated_buffer = false;
    };
    struct LazyUdmabufArena {
        uintptr_t host_base = 0;
        size_t size_bytes = 0;
        uint64_t phys_base = 0;
        size_t chunk_size = 0;
        int memfd_dup = -1;
        int udmabuf_fd = -1;
        bool coherent = true;
        uint32_t num_chunks = 0;
        std::vector<uint8_t> chunk_imported;
        std::vector<uint32_t> chunk_slab_idx;
    };
    struct SrdtCacheKey {
        uint32_t as_nr = 0;
        uint64_t srdt_va = 0;
        uint32_t table_count = 0;
        bool tex_samp_only = false;
        bool ignore_non_attr_bufs = false;
        bool operator==(const SrdtCacheKey &o) const {
            return as_nr == o.as_nr && srdt_va == o.srdt_va && table_count == o.table_count &&
                   tex_samp_only == o.tex_samp_only && ignore_non_attr_bufs == o.ignore_non_attr_bufs;
        }
    };
    struct SrdtCacheKeyHash {
        size_t operator()(const SrdtCacheKey &k) const {
            uint64_t h = k.srdt_va ^ (static_cast<uint64_t>(k.as_nr) * 0x9e3779b97f4a7c15ULL) ^
                         (static_cast<uint64_t>(k.table_count) << 40) ^
                         (k.tex_samp_only ? 0x517cc1b727220a95ULL : 0ULL) ^
                         (k.ignore_non_attr_bufs ? 0x2545f4914f6cdd1dULL : 0ULL);
            h ^= h >> 30;
            h *= 0xbf58476d1ce4e5b9ULL;
            h ^= h >> 27;
            return static_cast<size_t>(h);
        }
    };
    struct CachedSrdtEntry {
        uint64_t dir_hash = 0;
        uint64_t tables_hash = 0;
        uint64_t surfaces_hash = 0;
        uint64_t attr_buf_tables_mask = 0;
        std::vector<uint32_t> attr_buf_entries;
        uint64_t dir_bo_gen = 0;
        uint64_t flat_dir_bo_id = 0;
        uint64_t flat_dir_write_gen = 0;
        bool dir_bo_no_mmap = false;
        bool dir_bo_known_mmapped = false;
        uint64_t uma_write_epoch = 0;
        uint64_t verified_batch_seq = 0;
        std::vector<uint64_t> table_bo_gens;
        std::vector<uint8_t> table_bo_no_mmap;
        uint64_t lru_tick = 0;
        uint64_t pt_gen_tex_mapped = 0;
        uint64_t pt_gen_attr_mapped = 0;
        std::vector<vulkend::gpu::SrtTable> tables;
    };
    static constexpr size_t kMaxSrdtCacheEntries = 8192u;
    std::unordered_map<SrdtCacheKey, CachedSrdtEntry, SrdtCacheKeyHash> srdt_cache_;
    struct SrdtBatchAlias {
        SrdtCacheKey alias_key;
        SrdtCacheKey target_key;
    };
    static constexpr size_t kMaxSrdtBatchAliases = 64u;
    uint64_t srdt_batch_alias_seq_ = 0u;
    uint64_t srdt_batch_alias_uma_epoch_ = 0u;
    std::vector<SrdtBatchAlias> srdt_batch_aliases_;
    struct SrdtDirHashKey {
        uint32_t as_nr = 0;
        uint32_t table_count = 0;
        uint64_t dir_hash = 0;
        bool tex_samp_only = false;
        bool ignore_non_attr_bufs = false;
        bool operator==(const SrdtDirHashKey &o) const {
            return as_nr == o.as_nr && table_count == o.table_count && dir_hash == o.dir_hash &&
                   tex_samp_only == o.tex_samp_only && ignore_non_attr_bufs == o.ignore_non_attr_bufs;
        }
    };
    struct SrdtDirHashKeyHash {
        size_t operator()(const SrdtDirHashKey &k) const {
            uint64_t h = k.dir_hash ^ (static_cast<uint64_t>(k.as_nr) << 48) ^
                         (static_cast<uint64_t>(k.table_count) << 32) ^
                         (k.tex_samp_only ? 0x517cc1b727220a95ULL : 0ULL) ^
                         (k.ignore_non_attr_bufs ? 0x2545f4914f6cdd1dULL : 0ULL);
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdULL;
            h ^= h >> 33;
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<SrdtDirHashKey, SrdtCacheKey, SrdtDirHashKeyHash> srdt_by_dir_hash_;
    uint64_t srdt_cache_lru_ = 0;

    /* v144 P4.3 + v152 P4.12: Content-addressed per-table SRDT decode cache.
     * In Valhall Resource descriptors, res_words[0] is addr_lo and res_words[1][23:0] is
     * addr_hi, while res_words[1][31:24] holds flags (contains_descriptors) and res_words[2..3]
     * hold size/metadata. Keying on (as_nr, table_idx, res_flags, res_word2, res_word3,
     * tbl_bytes, payload_hash) is 100% invariant to rotating ring-buffer VAs. */
    struct SrtTableCacheKey {
        uint32_t as_nr = 0;
        uint32_t table_idx = 0;
        uint32_t res_flags = 0;
        uint32_t res_word2 = 0;
        uint32_t res_word3 = 0;
        uint32_t tbl_bytes = 0;
        uint64_t payload_hash = 0;
        bool operator==(const SrtTableCacheKey &o) const {
            return as_nr == o.as_nr && table_idx == o.table_idx &&
                   res_flags == o.res_flags && res_word2 == o.res_word2 &&
                   res_word3 == o.res_word3 && tbl_bytes == o.tbl_bytes &&
                   payload_hash == o.payload_hash;
        }
    };
    struct SrtTableCacheKeyHash {
        size_t operator()(const SrtTableCacheKey &k) const {
            uint64_t h = k.payload_hash ^
                         ((static_cast<uint64_t>(k.res_word2) |
                           (static_cast<uint64_t>(k.res_word3) << 32)) * 0x9e3779b97f4a7c15ULL);
            h ^= (static_cast<uint64_t>(k.as_nr) << 44) ^
                 (static_cast<uint64_t>(k.table_idx) << 28) ^
                 (static_cast<uint64_t>(k.res_flags) << 20) ^
                 static_cast<uint64_t>(k.tbl_bytes);
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdULL;
            h ^= h >> 33;
            return static_cast<size_t>(h);
        }
    };
    struct CachedSrtTableEntry {
        uint64_t payload_hash = 0;
        uint64_t surfaces_hash = 0;
        size_t approx_bytes = 0;
        std::list<SrtTableCacheKey>::iterator lru_it{};
        vulkend::gpu::SrtTable table{};
    };
    /* v227: O(1) byte-budgeted LRU cache (default 16 MiB via VULKEND_SRT_TABLE_CACHE_MAX_MB)
     * with a high safety ceiling on entry count, replacing the old O(N) scan + arbitrary count cap. */
    static constexpr size_t kSrtTableCacheHardEntryCap = 16384u;
    static constexpr uint64_t kSrtTableThrashWarnThreshold = 64u;
    std::unordered_map<SrtTableCacheKey, CachedSrtTableEntry, SrtTableCacheKeyHash> srt_table_cache_;
    std::list<SrtTableCacheKey> srt_table_lru_order_;
    size_t srt_table_cache_bytes_ = 0;
    bool srt_table_thrash_warned_ = false;
    static size_t estimate_srt_table_entry_bytes(const vulkend::gpu::SrtTable &tbl) {
        return sizeof(CachedSrtTableEntry) + sizeof(SrtTableCacheKey) + 64u +
               tbl.buffers.capacity() * sizeof(vulkend::gpu::SrtBufferDesc) +
               tbl.textures.capacity() * sizeof(vulkend::gpu::SrtTextureDesc) +
               tbl.samplers.capacity() * sizeof(vulkend::gpu::SrtSamplerDesc);
    }

    struct CompactTexSampEntry {
        uint32_t as_nr = 0;
        uint64_t srt_hash = 0;
        uint64_t last_used_tl = 0;
        uint64_t lru_tick = 0;
        vulkend::runtime::GpuPtBuffer buf{};
    };
    static constexpr size_t kMaxCompactTexSampBuffers = 32u;
    std::vector<CompactTexSampEntry> compact_tex_samp_cache_;
    uint64_t compact_tex_samp_lru_ = 0;
    bool acquire_compact_tex_samp_buf_locked(uint32_t as_nr, uint64_t srt_hash, size_t bytes,
                                             ArenaAllocation *out_alloc, bool *out_hit);
    void destroy_compact_tex_samp_cache_locked();
    struct ResidentImageRange {
        uint32_t as_nr = 0;
        uint64_t guest_va = 0;
        uint64_t guest_end = 0;
        ResidentSurfaceKey key{};
    };
    std::vector<ResidentImageRange> resident_image_ranges_;
    mutable std::vector<ImportedPhysSlab> imported_slabs_;
    mutable std::vector<LazyUdmabufArena> lazy_udmabuf_arenas_;
    mutable std::mutex lazy_uma_mu_;
    std::atomic<bool> has_lazy_uma_arenas_{false};
    bool ensure_lazy_uma_chunk_for_ptr(const void *host_ptr, size_t size_bytes) const;
    const ImportedPhysSlab *find_imported_slab_for_ptr(uintptr_t addr) const;
    VkBuffer dummy_scratch_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory dummy_scratch_mem_ = VK_NULL_HANDLE;
    uint64_t dummy_scratch_bda_ = 0;
    std::vector<std::pair<uint8_t *, size_t>> bda_snap_pool_;
    std::vector<uint8_t> host_buf_scratch_;
    static constexpr size_t kMaxCachedSamplers = 512u;
    struct CachedSamplerEntry {
        VkSampler sampler = VK_NULL_HANDLE;
        uint64_t lru_tick = 0;
    };
    std::unordered_map<SamplerCacheKey, CachedSamplerEntry, SamplerCacheKeyHash> sampler_cache_;
    WriteWatchManager write_watch_{};
    DemandD2HManager demand_d2h_{};
    bool demand_d2h_needs_arm_ = true;
    void lock_exec_disarmed(std::unique_lock<std::mutex> &lock) {
        for (;;) {
            demand_d2h_.disarm_all();
            lock.lock();
            if (!demand_d2h_.has_armed()) break;
            lock.unlock();
        }
    }
    VulkendEnvConfig env_{};
    FrameSlot frame_slots_[kMaxInFlightFrames]{};
    uint32_t active_slot_ = 0u;
    uint32_t max_inflight_ = 1u;
    /* v150 P3.3b: Secondary queue family (TRANSFER | COMPUTE) for async G2G copies */
    uint32_t xfer_queue_family_ = UINT32_MAX;
    VkQueue xfer_queue_ = VK_NULL_HANDLE;
    VkCommandPool xfer_cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer xfer_cmds_[kMaxInFlightFrames]{};
    uint64_t xfer_cmd_tl_[kMaxInFlightFrames]{};
    uint32_t xfer_cmd_cursor_ = 0u;
    uint64_t pending_xfer_wait_tl_ = 0u;
    std::vector<ResidentSurfaceKey> pending_xfer_acquire_keys_;
    mutable std::mutex trace_mu_;
    std::vector<TraceEvent> trace_events_;
    uint64_t trace_t0_us_ = 0;
    uint64_t g2g_sync_fidx_ = 0;
    std::unordered_set<uint64_t> logged_bda_fault_keys_;
    uint32_t trace_batches_since_flush_ = 0;
    bool tracing_enabled() const { return !env_.trace_json_path.empty(); }
    uint64_t trace_now_us() const;
    void record_trace_slice_locked(const char *name, const char *cat, uint32_t tid,
                                   uint64_t ts_us, uint64_t dur_us,
                                   uint32_t slot, uint32_t kicks, bool has_slot_args = true,
                                   const char *k0 = nullptr, uint64_t v0 = 0,
                                   const char *k1 = nullptr, uint64_t v1 = 0,
                                   const char *k2 = nullptr, uint64_t v2 = 0,
                                   const char *k3 = nullptr, uint64_t v3 = 0,
                                   const char *k4 = nullptr, uint64_t v4 = 0,
                                   const char *k5 = nullptr, uint64_t v5 = 0,
                                   const char *k6 = nullptr, uint64_t v6 = 0,
                                   const char *k7 = nullptr, uint64_t v7 = 0);
    void record_trace_counter_locked(const char *name, uint64_t ts_us,
                                     const char *key, uint64_t val);
    uint32_t count_inflight_slots_locked() const;
    uint32_t count_dirty_surfaces_locked() const;
    bool summary_emitted_ = false;
    bool has_last_rendered_rt_ = false;
    ResidentSurfaceKey last_rendered_rt_key_{};
    /* Phase 8B/8E capabilities & persistent descriptor caches */
    bool has_eds1_ = false;
    bool has_eds2_ = false;
    bool has_eds3_ = false;
    bool has_eds3_blend_enable_ = false;
    bool has_eds3_blend_eq_ = false;
    bool has_eds3_write_mask_ = false;
    bool has_push_desc_ = false;
    bool has_bindless_ = false;
    VkDescriptorPool persistent_desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet persistent_set1_ = VK_NULL_HANDLE;
    std::unordered_map<uint64_t, VkDescriptorSet> cached_gfx_set2_;
    std::unordered_map<uint64_t, VkDescriptorSet> cached_gfx_set3_;
    std::vector<uint8_t> direct_pka_scratch_;
    std::atomic<bool> device_lost_{false};
    bool check_vk_device_lost(const char *op, VkResult vr);
    bool persistent_desc_reset_pending_ = false;
    void reset_persistent_desc_caches_locked();
    void populate_persistent_gfx_set1_locked();
    static void install_dump_passes_signal(int sig, uint32_t count);
    VkDescriptorSet acquire_persistent_gfx_set2_locked(const VkImageView views[VULKEND_MAX_GFX_TEXTURES],
                                                       const VkSampler samplers[VULKEND_MAX_GFX_SAMPLERS],
                                                       vulkend_stats_t *stats);
    VkDescriptorSet acquire_persistent_gfx_set3_locked(const VkDescriptorImageInfo inputs[VULKEND_MAX_COLOR_RTS],
                                                       vulkend_stats_t *stats);
    /* Phase 9A: Per-worker secondary command pools for MT recording (>256 draws/pass) */
    struct SecondaryCmdWorker {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
    };
    std::vector<SecondaryCmdWorker> mt_sec_workers_;
    bool ensure_mt_sec_workers_locked(uint32_t count);
    void destroy_mt_sec_workers_locked();
    static size_t calc_resident_surface_bytes(const ResidentSurfaceEntry &e);
    bool is_surface_no_mmap_locked(const ResidentSurfaceEntry &e) const;
    bool has_dirty_resident_surfaces_locked(bool skip_msaa_layered = false) const;
    bool has_dirty_resident_surface_overlapping_locked(uint32_t as_nr, uint64_t va, size_t size_bytes) const;
    void record_uma_write_range_locked(uint32_t as_nr, uint64_t va, size_t len,
                                       const ResidentSurfaceKey *origin_surface = nullptr);
    uint32_t diag_g2g_ww_logs_ = 0u;
    void mark_uma_write_unbounded_locked();
    static bool uma_ranges_overlap(const std::vector<UmaWriteRange> &ranges,
                                   uint32_t as_nr, uint64_t va, size_t len);
    bool batch_has_uma_writes_overlapping_locked(uint32_t as_nr, uint64_t va, size_t len) const;
    bool slot_has_uma_writes_overlapping_locked(const FrameSlot &slot, uint32_t as_nr,
                                                uint64_t va, size_t len) const;
    bool has_pending_uma_writes_locked() const;
    bool has_pending_uma_writes_overlapping_locked(uint32_t as_nr, uint64_t va, size_t len,
                                                   uint64_t completed_tl = 0u,
                                                   uint64_t max_tl_cap = 0u) const;
    void invalidate_uma_overlapping_caches_locked(const std::vector<UmaWriteRange> &ranges);
    bool wait_slots_for_va_range_locked(uint32_t as_nr, uint64_t va, size_t len,
                                        vulkend_stats_t *stats,
                                        uint64_t max_tl_cap = 0u);
    bool uma_all_slabs_coherent_locked() const;
    uint64_t max_inflight_uma_timeline_for_range_locked(uint32_t as_nr, uint64_t guest_va,
                                                        size_t size_bytes,
                                                        uint64_t completed_tl = 0u,
                                                        uint64_t max_tl_cap = 0u) const;
    void update_flush_snapshot_locked();
    struct DirtySurfaceRange {
        uint32_t as_nr = 0;
        uint64_t va_start = 0;
        uint64_t va_end = 0;
    };
    struct FlushRangeSnapshot {
        static constexpr size_t kMaxDirtySurfaces = 256u;
        uint32_t dirty_count = 0;
        bool dirty_overflow = false;
        DirtySurfaceRange dirty[kMaxDirtySurfaces]{};
        bool open_batch_has_uma = false;
        bool all_slabs_coherent = true;
        uint64_t slot_uma_tl[kMaxInFlightFrames]{};
    };
    std::atomic<uint64_t> flush_snap_seq_{0u};
    FlushRangeSnapshot flush_snap_{};
    mutable std::atomic<uint64_t> last_completed_tl_{0u};
    std::atomic<uint64_t> last_submitted_tl_{0u};
    void note_completed_tl(uint64_t tl) const {
        uint64_t cur = last_completed_tl_.load(std::memory_order_relaxed);
        while (tl > cur && !last_completed_tl_.compare_exchange_weak(
                               cur, tl, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }
    std::atomic<uint64_t> prof_lockfree_va_flush_skips_{0u};
    std::atomic<uint64_t> prof_timeline_sync_waits_{0u};
    mutable std::atomic<uint64_t> prof_timeline_spin_hits_{0u};
    mutable std::atomic<uint64_t> prof_timeline_spin_fallbacks_{0u};
    mutable std::atomic<uint64_t> prof_timeline_spin_polls_{0u};
    mutable std::atomic<uint64_t> prof_timeline_marker_hits_{0u};
    mutable std::atomic<uint64_t> prof_wsi_host_present_hits_{0u};
    mutable std::atomic<uint64_t> prof_wsi_host_present_copies_{0u};
    mutable std::atomic<uint64_t> prof_wsi_host_present_direct_hits_{0u};
    mutable std::atomic<uint64_t> prof_wsi_host_present_piggyback_hits_{0u};
    mutable std::atomic<uint64_t> prof_hp_direct_miss_fmt_{0u};
    mutable std::atomic<uint64_t> prof_hp_direct_miss_extent_{0u};
    mutable std::atomic<uint64_t> prof_hp_direct_miss_not_acq_{0u};
    mutable std::atomic<uint64_t> prof_hp_direct_miss_load_{0u};
    mutable std::atomic<uint64_t> prof_hp_direct_miss_sem_{0u};
    static constexpr uint32_t kTlWakeRingSize = 16u;
    mutable std::atomic<uint64_t> tl_wake_vals_[kTlWakeRingSize]{};
    mutable std::atomic<uint64_t> tl_wake_us_[kTlWakeRingSize]{};
    std::vector<uint32_t> prof_wakeup_lags_us_;
    mutable std::atomic<uint64_t> prof_uma_lazy_imports_{0u};
    mutable std::atomic<uint64_t> prof_relaxed_va_maps_{0u};
    bool srdt_planes_mapped_cached_locked(uint32_t as_nr, uint64_t srdt_va, uint32_t table_count,
                                          const std::vector<vulkend::gpu::SrtTable> &tbls,
                                          bool check_tex, bool check_attr);
    enum class UmaSyncSite : uint8_t {
        kTexUpload = 0,
        kTexSlice = 1,
        kVbUpload = 2,
        kRtPreload = 3,
        kSrdt = 4,
        kOther = 5,
        kCount = 6,
    };
    static const char *uma_sync_site_name(UmaSyncSite site) {
        switch (site) {
            case UmaSyncSite::kTexUpload: return "tex_upload";
            case UmaSyncSite::kTexSlice:  return "tex_slice";
            case UmaSyncSite::kVbUpload:  return "vb_upload";
            case UmaSyncSite::kRtPreload: return "rt_preload";
            case UmaSyncSite::kSrdt:      return "srdt";
            case UmaSyncSite::kOther:     return "other";
            default:                      return "other";
        }
    }
    bool ensure_uma_writes_visible_to_cpu_locked(vulkend_stats_t *stats,
                                                 UmaSyncSite site = UmaSyncSite::kOther);
    bool ensure_uma_writes_visible_to_cpu_range_locked(uint32_t as_nr, uint64_t va, size_t len,
                                                       vulkend_stats_t *stats,
                                                       UmaSyncSite site = UmaSyncSite::kOther);
    std::unordered_set<uint64_t> srdt_audit_unique_vas_;
    std::unordered_set<uint64_t> srdt_audit_unique_hashes_;
    bool populate_gpu_pt_fault_fb_locked(uint32_t as_nr, uint32_t *fb_words,
                                         uint64_t cs_or_fs_srdt_va,
                                         uint64_t vs_srdt_va = 0ULL,
                                         uint64_t vary_srdt_va = 0ULL) const;
    bool try_g2g_sync_overlapping_surfaces_locked(const std::vector<ResidentSurfaceKey> &keys,
                                                  std::vector<ResidentSurfaceKey> *remaining_keys,
                                                  vulkend_stats_t *stats);
    vulkend::runtime::FlatSlabVkOps make_flat_slab_ops();
    bool ensure_flat_slab_pool_locked();
    size_t drain_retired_bos_locked();
    uint64_t compute_active_retire_epoch_locked() const;
    void enforce_retired_backpressure_locked();
    bool backfill_relaxed_span_uma_locked(uint32_t as_nr, uint64_t start_va,
                                          size_t min_bytes) const;
    bool lookup_contig_run_fast_locked(uint32_t as_nr, uint64_t start_va, uint64_t end_va,
                                       uint32_t req_perms, uint64_t *out_bda,
                                       size_t *out_bytes) const;
    void index_resident_surface_bo_locked(ResidentSurfaceEntry &e);
    void erase_resident_surface_bo_locked(const ResidentSurfaceEntry &e);
    mutable std::mutex flat_slab_mu_{};
    std::atomic<bool> flat_slab_pool_ready_{false};
    vulkend::runtime::FlatSlabPool flat_slab_pool_{};
    vulkend::runtime::FlatDescriptorResolver flat_desc_resolver_{};
    std::unordered_map<FlatSurfaceBoKey, ResidentSurfaceKey, FlatSurfaceBoKeyHash> resident_surface_by_bo_;
    vulkend::runtime::GpuPtBufferOps make_gpu_pt_ops() const;
    void destroy_gpu_pts_locked();
    void destroy_persist_radix_locked();

    struct PersistentRadixSnapshot {
        uint32_t as_nr = UINT32_MAX;
        uint64_t bda_gen = 0u;
        std::vector<vulkend_bda_hash_slot_t> l1;
        std::vector<vulkend::runtime::GpuPtBuffer> l2_slabs;
        size_t l2_slab_off = 0u;
        uint64_t last_use_batch_seq = 0u;
        bool uses_active_slab = false;
    };
    PersistentRadixSnapshot persist_radix_;
    vulkend::runtime::GpuPtBuffer radix_active_slab_{};
    size_t radix_active_slab_off_ = 0u;
    uint64_t radix_active_slab_last_use_seq_ = 0u;
    std::vector<PersistentRadixSnapshot> retired_radix_snapshots_;
    std::vector<vulkend::runtime::GpuPtBuffer> free_radix_l2_slabs_;
    static constexpr uint32_t kMaxGpuPtAs = 8u;
    vulkend::runtime::PersistentGpuScratchPage gpu_pt_scratch_{};
    std::array<std::unique_ptr<vulkend::runtime::PersistentGpuPageTable>, kMaxGpuPtAs> gpu_pts_{};
    std::array<uint32_t, kMaxGpuPtAs> uma_va_mappings_{};
    std::array<uint32_t, kMaxGpuPtAs> non_uma_va_mappings_{};
    std::array<std::unordered_set<uint64_t>, kMaxGpuPtAs> non_uma_mapped_vas_;

    VulkendProfTotals prof_totals_{};

    FrameArena arena_{};
    AsyncBatchState batch_{};
    ShaderCache shader_cache_{};
    mutable std::mutex exec_mu_;
    /* v151 P4.11: Dedicated VkQueue mutex + strict FIFO sequence for exec_mu_ lock split. */
    mutable std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    uint64_t queue_submit_seq_next_ = 1u;
    uint64_t queue_submit_seq_done_ = 0u;

    /* v156 P6.1, P7.1 & v159 P9.1: Host WSI swapchain management + direct-to-swapchain RT */
    struct HostSwapchain {
        static constexpr uint32_t kSyncRing = 4u;
        uint64_t handle = 0;
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        VkSwapchainKHR swapchain = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkFormat alt_format = VK_FORMAT_UNDEFINED;
        VkExtent2D extent{0, 0};
        bool direct_capable = false;
        std::vector<VkImage> host_images;
        std::vector<VkImageView> host_views;
        std::vector<VkImageView> host_alt_views;
        std::array<VkSemaphore, kSyncRing> acquire_sems{};
        std::array<VkSemaphore, kSyncRing> present_sems{};
        uint32_t sync_cursor = 0;
        struct AcquiredSlot {
            uint32_t host_idx = UINT32_MAX;
            uint32_t sync_slot = 0;
            bool acq_sem_pending = false;
            bool direct_rendered = false;
            bool present_armed = false;
            bool present_prepared = false;
            VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        };
        AcquiredSlot last_acquired{};
        std::vector<AcquiredSlot> acquired_by_guest;
        uint32_t in_flight_presents = 0;
        struct GuestImageInfo {
            uint64_t guest_va = 0;
            uint32_t width = 0;
            uint32_t height = 0;
            uint32_t vk_format = 0;
        };
        std::vector<GuestImageInfo> guest_images;
    };
    bool try_acquire_direct_host_rt_locked(uint64_t guest_va, VkFormat fmt,
                                           uint32_t width, uint32_t height,
                                           VkAttachmentLoadOp load_op,
                                           VkImage *out_img, VkImageView *out_view,
                                           HostSwapchain **out_sc, uint32_t *out_guest_idx);
    bool try_piggyback_host_present_locked(VkCommandBuffer cmd,
                                           HostSwapchain **out_sc,
                                           uint32_t *out_guest_idx);
    void rollback_piggyback_host_present_locked(HostSwapchain *sc, uint32_t guest_idx);
    void destroy_host_swapchains_locked();
    std::condition_variable host_present_cv_;
    bool has_ext_surface_ = false;
    bool has_ext_xcb_surface_ = false;
    bool has_ext_xlib_surface_ = false;
    bool has_ext_wayland_surface_ = false;
    bool has_ext_swapchain_ = false;
    bool has_ext_swapchain_mutable_format_ = false;
    uint64_t next_host_swapchain_handle_ = 1u;
    std::unordered_map<uint64_t, std::unique_ptr<HostSwapchain>> host_swapchains_;
    std::unordered_set<uint64_t> host_present_rt_vas_;
    uint64_t last_rendered_color_rt_va_ = 0u;
    VkSemaphore pending_present_wait_sem_ = VK_NULL_HANDLE;
    VkSemaphore pending_present_signal_sem_ = VK_NULL_HANDLE;
};

void fill_srt_directory(vulkend_bda_hash_slot_t *srt_slots,
                        const std::vector<vulkend::gpu::SrtTable> &tables);

bool write_linear_to_guest_surface(struct vulkend_mem *mem,
                                   uint32_t as_nr,
                                   uint64_t guest_va,
                                   vulkend_block_format_t bf,
                                   const vulkend_afbc_desc_t *afbc,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t bpp,
                                   uint32_t linear_stride,
                                   const uint8_t *linear_src,
                                   vulkend_fault_cb_t fault_cb,
                                   void *fault_user);

inline uint64_t fnv1a_bytes_64(const void *data, size_t len) {
    const auto *p = static_cast<const uint8_t *>(data);
    uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(len);
    uint64_t h1 = 0xbf58476d1ce4e5b9ULL ^ (static_cast<uint64_t>(len) << 1);
    uint64_t h2 = 0x94d049bb133111ebULL ^ (static_cast<uint64_t>(len) >> 1);
    uint64_t h3 = 0xd6e8feb86659fd93ULL + static_cast<uint64_t>(len);
    while (len >= 32u) {
        uint64_t v0, v1, v2, v3;
        std::memcpy(&v0, p + 0u, 8u);
        std::memcpy(&v1, p + 8u, 8u);
        std::memcpy(&v2, p + 16u, 8u);
        std::memcpy(&v3, p + 24u, 8u);
        h0 = (h0 ^ v0) * 0xbf58476d1ce4e5b9ULL;
        h1 = (h1 ^ v1) * 0x94d049bb133111ebULL;
        h2 = (h2 ^ v2) * 0xd6e8feb86659fd93ULL;
        h3 = (h3 ^ v3) * 0x9e3779b97f4a7c15ULL;
        p += 32u;
        len -= 32u;
    }
    uint64_t h = (h0 ^ (h1 >> 17)) + (h2 ^ (h3 << 13));
    while (len >= 8u) {
        uint64_t v;
        std::memcpy(&v, p, 8u);
        h = (h ^ v) * 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        p += 8u;
        len -= 8u;
    }
    while (len > 0u) {
        h ^= *p++;
        h *= 1099511628211ULL;
        --len;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return h ? h : 1ULL;
}

void afbc_self_written_erase_range(uint32_t as_nr, uint64_t lo, uint64_t hi);
bool afbc_self_written_contains_for_test(uint32_t as_nr, uint64_t va);
void afbc_self_written_record_for_test(uint32_t as_nr, uint64_t va);

} // namespace vulkend::rt
