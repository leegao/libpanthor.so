#include "vkfc_format.h"

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

namespace {

template <typename H>
inline uint64_t h2u(H h) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
}

struct InstDispatch {
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    PFN_vkCreateDevice create_device = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_phys_mem_props = nullptr;
};

struct DevDispatch {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    PFN_vkGetDeviceProcAddr next_gdpa = nullptr;
    PFN_vkDestroyDevice destroy_device = nullptr;

    PFN_vkCreateShaderModule create_shader_module = nullptr;
    PFN_vkCreateDescriptorSetLayout create_desc_set_layout = nullptr;
    PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
    PFN_vkCreateRenderPass create_render_pass = nullptr;
    PFN_vkCreateFramebuffer create_framebuffer = nullptr;
    PFN_vkCreateGraphicsPipelines create_graphics_pipelines = nullptr;
    PFN_vkCreateComputePipelines create_compute_pipelines = nullptr;
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkCreateImage create_image = nullptr;
    PFN_vkCreateImageView create_image_view = nullptr;
    PFN_vkCreateSampler create_sampler = nullptr;
    PFN_vkAllocateMemory alloc_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
    PFN_vkBindImageMemory bind_image_memory = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;
    PFN_vkFlushMappedMemoryRanges flush_mapped_memory_ranges = nullptr;
    PFN_vkAllocateDescriptorSets alloc_desc_sets = nullptr;
    PFN_vkUpdateDescriptorSets update_desc_sets = nullptr;
    PFN_vkCreateSwapchainKHR create_swapchain = nullptr;
    PFN_vkGetSwapchainImagesKHR get_swapchain_images = nullptr;

    PFN_vkBeginCommandBuffer begin_cmd = nullptr;
    PFN_vkEndCommandBuffer end_cmd = nullptr;
    PFN_vkCmdBeginRenderPass cmd_begin_rp = nullptr;
    PFN_vkCmdEndRenderPass cmd_end_rp = nullptr;
    PFN_vkCmdBeginRendering cmd_begin_rendering = nullptr;
    PFN_vkCmdEndRendering cmd_end_rendering = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_desc_sets = nullptr;
    PFN_vkCmdBindVertexBuffers cmd_bind_vbs = nullptr;
    PFN_vkCmdBindIndexBuffer cmd_bind_ib = nullptr;
    PFN_vkCmdPushConstants cmd_push_constants = nullptr;
    PFN_vkCmdSetViewport cmd_set_viewport = nullptr;
    PFN_vkCmdSetScissor cmd_set_scissor = nullptr;
    PFN_vkCmdDraw cmd_draw = nullptr;
    PFN_vkCmdDrawIndexed cmd_draw_indexed = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCmdCopyBuffer cmd_copy_buffer = nullptr;
    PFN_vkCmdCopyBufferToImage cmd_copy_buf_to_img = nullptr;
    PFN_vkCmdCopyImageToBuffer cmd_copy_img_to_buf = nullptr;
    PFN_vkCmdCopyImage cmd_copy_img = nullptr;
    PFN_vkCmdBlitImage cmd_blit_img = nullptr;
    PFN_vkCmdPipelineBarrier cmd_barrier = nullptr;
    PFN_vkCmdClearColorImage cmd_clear_color = nullptr;
    PFN_vkCmdUpdateBuffer cmd_update_buf = nullptr;
    PFN_vkCmdFillBuffer cmd_fill_buf = nullptr;

    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkQueuePresentKHR queue_present = nullptr;
};

struct MappedMemInfo {
    uint64_t mem_id = 0;
    VkDeviceSize alloc_size = 0;
    uint32_t mem_type_index = 0;
    uint32_t mem_prop_flags = 0;
    bool mapped = false;
    uint8_t *host_ptr = nullptr;
    VkDeviceSize map_offset = 0;
    VkDeviceSize map_size = 0;
};

struct SwapchainImgInfo {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t format = 0;
};

struct CaptureState {
    std::mutex mu;
    bool initialized = false;
    bool on_signal = false;
    int64_t target_frame = 1;
    int64_t frame_index = 0;
    bool capturing = false;
    bool done = false;
    std::string out_path;

    std::vector<uint8_t> init_stream;  /* resource/pipeline creation records */
    std::vector<uint8_t> frame_stream; /* snapshots + cmds + submits + present */

    std::unordered_map<uint64_t, MappedMemInfo> memories;
    std::unordered_map<uint64_t, SwapchainImgInfo> swapchain_images;
    std::unordered_map<void *, InstDispatch> inst_map;
    std::unordered_map<void *, DevDispatch> dev_map;
    std::unordered_map<uint64_t, DevDispatch *> obj_dev_map;
};

static CaptureState g_state;
static std::atomic<bool> g_sig_triggered{false};

void vkfc_sig_handler(int /*sig*/) {
    g_sig_triggered.store(true, std::memory_order_release);
}

inline void *dispatch_key(const void *obj) {
    return *reinterpret_cast<void *const *>(obj);
}

void append_record(std::vector<uint8_t> &dst, VkfcRecordType type, const VkfcWriter &w) {
    VkfcRecordHeader hdr{static_cast<uint32_t>(type), static_cast<uint32_t>(w.buf.size())};
    const auto *hb = reinterpret_cast<const uint8_t *>(&hdr);
    dst.insert(dst.end(), hb, hb + sizeof(hdr));
    dst.insert(dst.end(), w.buf.begin(), w.buf.end());
}

void ensure_init_locked() {
    if (g_state.initialized) return;
    g_state.initialized = true;
    const char *p = std::getenv("VULKEND_VK_CAPTURE_OUT");
    g_state.out_path = (p && p[0]) ? p : "capture.vkfc";
    if (const char *os = std::getenv("VULKEND_VK_CAPTURE_ON_SIGNAL"); os && os[0] == '1') {
        g_state.on_signal = true;
        int sig = SIGUSR2;
        if (const char *sn = std::getenv("VULKEND_VK_CAPTURE_SIGNAL"); sn && sn[0]) {
            int parsed = std::atoi(sn);
            if (parsed > 0) sig = parsed;
        }
        std::signal(sig, vkfc_sig_handler);
        std::fprintf(stderr, "[vkfc] armed on signal %d -> %s\n", sig, g_state.out_path.c_str());
    } else {
        if (const char *fn = std::getenv("VULKEND_VK_CAPTURE_FRAME"); fn && fn[0]) {
            g_state.target_frame = std::strtoll(fn, nullptr, 10);
        } else {
            g_state.target_frame = 0; /* capture very first frame/commands immediately */
        }
        if (g_state.target_frame == 0) {
            g_state.capturing = true;
        }
        std::fprintf(stderr, "[vkfc] armed for frame %lld -> %s\n",
                     static_cast<long long>(g_state.target_frame), g_state.out_path.c_str());
    }
}

void snapshot_all_mapped_locked() {
    for (auto &kv : g_state.memories) {
        MappedMemInfo &m = kv.second;
        if (!m.mapped || !m.host_ptr) continue;
        const size_t sz = (m.map_size == VK_WHOLE_SIZE)
                              ? static_cast<size_t>(m.alloc_size - m.map_offset)
                              : static_cast<size_t>(m.map_size);
        if (sz == 0) continue;
        VkfcWriter w;
        w.write_u64(m.mem_id);
        w.write_u64(static_cast<uint64_t>(m.map_offset));
        w.write_u64(static_cast<uint64_t>(sz));
        w.write_bytes(m.host_ptr, sz);
        append_record(g_state.frame_stream, VKFC_REC_MEM_SNAPSHOT, w);
    }
}

void flush_file_locked() {
    if (g_state.done) return;
    g_state.done = true;
    g_state.capturing = false;
    std::ofstream ofs(g_state.out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "[vkfc] ERROR: failed to open %s for writing\n", g_state.out_path.c_str());
        return;
    }
    VkfcFileHeader fh{kVkfcMagic, kVkfcVersion, 0u, 0u};
    ofs.write(reinterpret_cast<const char *>(&fh), sizeof(fh));
    if (!g_state.init_stream.empty()) {
        ofs.write(reinterpret_cast<const char *>(g_state.init_stream.data()),
                  static_cast<std::streamsize>(g_state.init_stream.size()));
    }
    if (!g_state.frame_stream.empty()) {
        ofs.write(reinterpret_cast<const char *>(g_state.frame_stream.data()),
                  static_cast<std::streamsize>(g_state.frame_stream.size()));
    }
    ofs.flush();
    std::fprintf(stderr, "[vkfc] wrote %s (init=%zu bytes, frame=%zu bytes)\n",
                 g_state.out_path.c_str(), g_state.init_stream.size(), g_state.frame_stream.size());
}

void maybe_start_capture_locked() {
    if (g_state.capturing || g_state.done) return;
    if (g_state.on_signal) {
        if (g_sig_triggered.exchange(false, std::memory_order_acq_rel)) {
            g_state.capturing = true;
            g_state.frame_stream.clear();
            snapshot_all_mapped_locked();
            std::fprintf(stderr, "[vkfc] signal triggered capture at frame %lld\n",
                         static_cast<long long>(g_state.frame_index));
        }
    } else if (g_state.frame_index == g_state.target_frame) {
        g_state.capturing = true;
        g_state.frame_stream.clear();
        snapshot_all_mapped_locked();
    }
}

void write_str(VkfcWriter &w, const char *s) {
    uint32_t len = s ? static_cast<uint32_t>(std::strlen(s)) : 0u;
    w.write_u32(len);
    if (len > 0) w.write_bytes(s, len);
}

/* ---- Instance functions ---- */

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateInstance(
    const VkInstanceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkInstance *pInstance) {
    auto *chain = const_cast<VkLayerInstanceCreateInfo *>(
        reinterpret_cast<const VkLayerInstanceCreateInfo *>(pCreateInfo->pNext));
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO)) {
        chain = const_cast<VkLayerInstanceCreateInfo *>(
            reinterpret_cast<const VkLayerInstanceCreateInfo *>(chain->pNext));
    }
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    auto next_ci = reinterpret_cast<PFN_vkCreateInstance>(next_gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!next_ci) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = next_ci(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS) return res;

    InstDispatch d{};
    d.instance = *pInstance;
    d.next_gipa = next_gipa;
    d.destroy_instance = reinterpret_cast<PFN_vkDestroyInstance>(next_gipa(*pInstance, "vkDestroyInstance"));
    d.create_device = reinterpret_cast<PFN_vkCreateDevice>(next_gipa(*pInstance, "vkCreateDevice"));
    d.get_phys_mem_props = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        next_gipa(*pInstance, "vkGetPhysicalDeviceMemoryProperties"));

    std::lock_guard<std::mutex> lk(g_state.mu);
    ensure_init_locked();
    g_state.inst_map[dispatch_key(*pInstance)] = d;
    return res;
}

VKAPI_ATTR void VKAPI_CALL vkfc_DestroyInstance(VkInstance instance, const VkAllocationCallbacks *pAllocator) {
    PFN_vkDestroyInstance fn = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (g_state.capturing && !g_state.done) {
            flush_file_locked();
        }
        auto it = g_state.inst_map.find(dispatch_key(instance));
        if (it != g_state.inst_map.end()) {
            fn = it->second.destroy_instance;
            g_state.inst_map.erase(it);
        }
    }
    if (fn) fn(instance, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkDevice *pDevice) {
    auto *chain = const_cast<VkLayerDeviceCreateInfo *>(
        reinterpret_cast<const VkLayerDeviceCreateInfo *>(pCreateInfo->pNext));
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO)) {
        chain = const_cast<VkLayerDeviceCreateInfo *>(
            reinterpret_cast<const VkLayerDeviceCreateInfo *>(chain->pNext));
    }
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr next_gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    auto next_cd = reinterpret_cast<PFN_vkCreateDevice>(next_gipa(VK_NULL_HANDLE, "vkCreateDevice"));
    if (!next_cd) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = next_cd(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (res != VK_SUCCESS) return res;

    DevDispatch d{};
    d.device = *pDevice;
    d.phys = physicalDevice;
    d.next_gdpa = next_gdpa;

    auto load = [&](auto &out, const char *name) {
        out = reinterpret_cast<std::decay_t<decltype(out)>>(next_gdpa(*pDevice, name));
    };
    load(d.destroy_device, "vkDestroyDevice");
    load(d.create_shader_module, "vkCreateShaderModule");
    load(d.create_desc_set_layout, "vkCreateDescriptorSetLayout");
    load(d.create_pipeline_layout, "vkCreatePipelineLayout");
    load(d.create_render_pass, "vkCreateRenderPass");
    load(d.create_framebuffer, "vkCreateFramebuffer");
    load(d.create_graphics_pipelines, "vkCreateGraphicsPipelines");
    load(d.create_compute_pipelines, "vkCreateComputePipelines");
    load(d.create_buffer, "vkCreateBuffer");
    load(d.create_image, "vkCreateImage");
    load(d.create_image_view, "vkCreateImageView");
    load(d.create_sampler, "vkCreateSampler");
    load(d.alloc_memory, "vkAllocateMemory");
    load(d.free_memory, "vkFreeMemory");
    load(d.bind_buffer_memory, "vkBindBufferMemory");
    load(d.bind_image_memory, "vkBindImageMemory");
    load(d.map_memory, "vkMapMemory");
    load(d.unmap_memory, "vkUnmapMemory");
    load(d.flush_mapped_memory_ranges, "vkFlushMappedMemoryRanges");
    load(d.alloc_desc_sets, "vkAllocateDescriptorSets");
    load(d.update_desc_sets, "vkUpdateDescriptorSets");
    load(d.create_swapchain, "vkCreateSwapchainKHR");
    load(d.get_swapchain_images, "vkGetSwapchainImagesKHR");

    load(d.begin_cmd, "vkBeginCommandBuffer");
    load(d.end_cmd, "vkEndCommandBuffer");
    load(d.cmd_begin_rp, "vkCmdBeginRenderPass");
    load(d.cmd_end_rp, "vkCmdEndRenderPass");
    load(d.cmd_begin_rendering, "vkCmdBeginRendering");
    if (!d.cmd_begin_rendering) load(d.cmd_begin_rendering, "vkCmdBeginRenderingKHR");
    load(d.cmd_end_rendering, "vkCmdEndRendering");
    if (!d.cmd_end_rendering) load(d.cmd_end_rendering, "vkCmdEndRenderingKHR");
    load(d.cmd_bind_pipeline, "vkCmdBindPipeline");
    load(d.cmd_bind_desc_sets, "vkCmdBindDescriptorSets");
    load(d.cmd_bind_vbs, "vkCmdBindVertexBuffers");
    load(d.cmd_bind_ib, "vkCmdBindIndexBuffer");
    load(d.cmd_push_constants, "vkCmdPushConstants");
    load(d.cmd_set_viewport, "vkCmdSetViewport");
    load(d.cmd_set_scissor, "vkCmdSetScissor");
    load(d.cmd_draw, "vkCmdDraw");
    load(d.cmd_draw_indexed, "vkCmdDrawIndexed");
    load(d.cmd_dispatch, "vkCmdDispatch");
    load(d.cmd_copy_buffer, "vkCmdCopyBuffer");
    load(d.cmd_copy_buf_to_img, "vkCmdCopyBufferToImage");
    load(d.cmd_copy_img_to_buf, "vkCmdCopyImageToBuffer");
    load(d.cmd_copy_img, "vkCmdCopyImage");
    load(d.cmd_blit_img, "vkCmdBlitImage");
    load(d.cmd_barrier, "vkCmdPipelineBarrier");
    load(d.cmd_clear_color, "vkCmdClearColorImage");
    load(d.cmd_update_buf, "vkCmdUpdateBuffer");
    load(d.cmd_fill_buf, "vkCmdFillBuffer");
    load(d.queue_submit, "vkQueueSubmit");
    load(d.queue_present, "vkQueuePresentKHR");

    std::lock_guard<std::mutex> lk(g_state.mu);
    auto iit = g_state.inst_map.find(dispatch_key(physicalDevice));
    if (iit != g_state.inst_map.end() && iit->second.get_phys_mem_props) {
        iit->second.get_phys_mem_props(physicalDevice, &d.mem_props);
    }
    g_state.dev_map[dispatch_key(*pDevice)] = d;
    return res;
}

DevDispatch *get_dev(const void *obj) {
    if (!obj) return nullptr;
    auto it = g_state.dev_map.find(dispatch_key(obj));
    return (it != g_state.dev_map.end()) ? &it->second : nullptr;
}

VKAPI_ATTR void VKAPI_CALL vkfc_DestroyDevice(VkDevice device, const VkAllocationCallbacks *pAllocator) {
    PFN_vkDestroyDevice fn = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (g_state.capturing && !g_state.done) {
            flush_file_locked();
        }
        auto it = g_state.dev_map.find(dispatch_key(device));
        if (it != g_state.dev_map.end()) {
            fn = it->second.destroy_device;
            g_state.dev_map.erase(it);
        }
    }
    if (fn) fn(device, pAllocator);
}

/* ---- Creation hooks ---- */

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateShaderModule(
    VkDevice device, const VkShaderModuleCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkShaderModule *pShaderModule) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(device);
    }
    if (!d || !d->create_shader_module) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_shader_module(device, pCreateInfo, pAllocator, pShaderModule);
    if (res == VK_SUCCESS && pCreateInfo && pShaderModule) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(*pShaderModule));
            w.write_u32(static_cast<uint32_t>(pCreateInfo->flags));
            w.write_u32(static_cast<uint32_t>(pCreateInfo->codeSize));
            w.write_bytes(pCreateInfo->pCode, pCreateInfo->codeSize);
            append_record(g_state.init_stream, VKFC_REC_CREATE_SHADER_MODULE, w);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateDescriptorSetLayout(
    VkDevice device, const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkDescriptorSetLayout *pSetLayout) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->create_desc_set_layout) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_desc_set_layout(device, pCreateInfo, pAllocator, pSetLayout);
    if (res == VK_SUCCESS && pCreateInfo && pSetLayout) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(*pSetLayout));
            w.write_u32(pCreateInfo->flags);
            w.write_u32(pCreateInfo->bindingCount);
            for (uint32_t i = 0; i < pCreateInfo->bindingCount; ++i) {
                const auto &b = pCreateInfo->pBindings[i];
                w.write_u32(b.binding);
                w.write_u32(static_cast<uint32_t>(b.descriptorType));
                w.write_u32(b.descriptorCount);
                w.write_u32(b.stageFlags);
            }
            append_record(g_state.init_stream, VKFC_REC_CREATE_DESC_SET_LAYOUT, w);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreatePipelineLayout(
    VkDevice device, const VkPipelineLayoutCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkPipelineLayout *pPipelineLayout) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->create_pipeline_layout) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_pipeline_layout(device, pCreateInfo, pAllocator, pPipelineLayout);
    if (res == VK_SUCCESS && pCreateInfo && pPipelineLayout) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(*pPipelineLayout));
            w.write_u32(pCreateInfo->flags);
            w.write_u32(pCreateInfo->setLayoutCount);
            for (uint32_t i = 0; i < pCreateInfo->setLayoutCount; ++i) {
                w.write_u64(h2u(pCreateInfo->pSetLayouts[i]));
            }
            w.write_u32(pCreateInfo->pushConstantRangeCount);
            for (uint32_t i = 0; i < pCreateInfo->pushConstantRangeCount; ++i) {
                w.write_pod(pCreateInfo->pPushConstantRanges[i]);
            }
            append_record(g_state.init_stream, VKFC_REC_CREATE_PIPELINE_LAYOUT, w);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateRenderPass(
    VkDevice device, const VkRenderPassCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkRenderPass *pRenderPass) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->create_render_pass) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_render_pass(device, pCreateInfo, pAllocator, pRenderPass);
    if (res == VK_SUCCESS && pCreateInfo && pRenderPass) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(*pRenderPass));
            w.write_u32(pCreateInfo->flags);
            w.write_u32(pCreateInfo->attachmentCount);
            for (uint32_t i = 0; i < pCreateInfo->attachmentCount; ++i) {
                w.write_pod(pCreateInfo->pAttachments[i]);
            }
            w.write_u32(pCreateInfo->subpassCount);
            for (uint32_t i = 0; i < pCreateInfo->subpassCount; ++i) {
                const auto &s = pCreateInfo->pSubpasses[i];
                w.write_u32(s.flags);
                w.write_u32(static_cast<uint32_t>(s.pipelineBindPoint));
                w.write_u32(s.inputAttachmentCount);
                for (uint32_t k = 0; k < s.inputAttachmentCount; ++k) w.write_pod(s.pInputAttachments[k]);
                w.write_u32(s.colorAttachmentCount);
                for (uint32_t k = 0; k < s.colorAttachmentCount; ++k) w.write_pod(s.pColorAttachments[k]);
                uint32_t has_ds = s.pDepthStencilAttachment ? 1u : 0u;
                w.write_u32(has_ds);
                if (has_ds) w.write_pod(*s.pDepthStencilAttachment);
            }
            w.write_u32(pCreateInfo->dependencyCount);
            for (uint32_t i = 0; i < pCreateInfo->dependencyCount; ++i) {
                w.write_pod(pCreateInfo->pDependencies[i]);
            }
            append_record(g_state.init_stream, VKFC_REC_CREATE_RENDER_PASS, w);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateFramebuffer(
    VkDevice device, const VkFramebufferCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkFramebuffer *pFramebuffer) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->create_framebuffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_framebuffer(device, pCreateInfo, pAllocator, pFramebuffer);
    if (res == VK_SUCCESS && pCreateInfo && pFramebuffer) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(*pFramebuffer));
            w.write_u32(pCreateInfo->flags);
            w.write_u64(h2u(pCreateInfo->renderPass));
            w.write_u32(pCreateInfo->attachmentCount);
            for (uint32_t i = 0; i < pCreateInfo->attachmentCount; ++i) {
                w.write_u64(h2u(pCreateInfo->pAttachments[i]));
            }
            w.write_u32(pCreateInfo->width);
            w.write_u32(pCreateInfo->height);
            w.write_u32(pCreateInfo->layers);
            append_record(g_state.init_stream, VKFC_REC_CREATE_FRAMEBUFFER, w);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateGraphicsPipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo *pCreateInfos,
    const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->create_graphics_pipelines) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_graphics_pipelines(device, pipelineCache, createInfoCount, pCreateInfos, pAllocator, pPipelines);
    if (res == VK_SUCCESS && pCreateInfos && pPipelines) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            for (uint32_t i = 0; i < createInfoCount; ++i) {
                const auto &ci = pCreateInfos[i];
                VkfcWriter w;
                w.write_u64(h2u(pPipelines[i]));
                w.write_u32(ci.flags);
                w.write_u64(h2u(ci.layout));
                w.write_u64(h2u(ci.renderPass));
                w.write_u32(ci.subpass);
                w.write_u32(ci.stageCount);
                for (uint32_t s = 0; s < ci.stageCount; ++s) {
                    const auto &st = ci.pStages[s];
                    w.write_u32(static_cast<uint32_t>(st.stage));
                    w.write_u64(h2u(st.module));
                    write_str(w, st.pName);
                }
                /* Vertex input */
                const auto *vi = ci.pVertexInputState;
                w.write_u32(vi ? vi->vertexBindingDescriptionCount : 0u);
                if (vi) for (uint32_t k = 0; k < vi->vertexBindingDescriptionCount; ++k) w.write_pod(vi->pVertexBindingDescriptions[k]);
                w.write_u32(vi ? vi->vertexAttributeDescriptionCount : 0u);
                if (vi) for (uint32_t k = 0; k < vi->vertexAttributeDescriptionCount; ++k) w.write_pod(vi->pVertexAttributeDescriptions[k]);
                /* IA */
                w.write_u32(ci.pInputAssemblyState ? static_cast<uint32_t>(ci.pInputAssemblyState->topology) : 0u);
                w.write_u32(ci.pInputAssemblyState ? ci.pInputAssemblyState->primitiveRestartEnable : 0u);
                /* Viewport */
                const auto *vp = ci.pViewportState;
                w.write_u32(vp ? vp->viewportCount : 0u);
                if (vp && vp->pViewports) for (uint32_t k = 0; k < vp->viewportCount; ++k) w.write_pod(vp->pViewports[k]);
                else if (vp) for (uint32_t k = 0; k < vp->viewportCount; ++k) { VkViewport z{}; w.write_pod(z); }
                w.write_u32(vp ? vp->scissorCount : 0u);
                if (vp && vp->pScissors) for (uint32_t k = 0; k < vp->scissorCount; ++k) w.write_pod(vp->pScissors[k]);
                else if (vp) for (uint32_t k = 0; k < vp->scissorCount; ++k) { VkRect2D z{}; w.write_pod(z); }
                /* Raster */
                VkPipelineRasterizationStateCreateInfo rs{};
                if (ci.pRasterizationState) rs = *ci.pRasterizationState;
                rs.pNext = nullptr;
                w.write_pod(rs);
                /* Multisample */
                VkPipelineMultisampleStateCreateInfo ms{};
                if (ci.pMultisampleState) ms = *ci.pMultisampleState;
                ms.pNext = nullptr;
                ms.pSampleMask = nullptr;
                w.write_pod(ms);
                /* DepthStencil */
                uint32_t has_ds = ci.pDepthStencilState ? 1u : 0u;
                w.write_u32(has_ds);
                if (has_ds) {
                    auto ds = *ci.pDepthStencilState;
                    ds.pNext = nullptr;
                    w.write_pod(ds);
                }
                /* ColorBlend */
                const auto *cb = ci.pColorBlendState;
                w.write_u32(cb ? cb->attachmentCount : 0u);
                if (cb) {
                    for (uint32_t k = 0; k < cb->attachmentCount; ++k) w.write_pod(cb->pAttachments[k]);
                    w.write_bytes(cb->blendConstants, sizeof(cb->blendConstants));
                }
                /* DynamicState */
                const auto *ds = ci.pDynamicState;
                w.write_u32(ds ? ds->dynamicStateCount : 0u);
                if (ds) {
                    for (uint32_t k = 0; k < ds->dynamicStateCount; ++k) {
                        w.write_u32(static_cast<uint32_t>(ds->pDynamicStates[k]));
                    }
                }
                /* Optional VkPipelineRenderingCreateInfo for dynamic rendering */
                const auto *pr = reinterpret_cast<const VkPipelineRenderingCreateInfo *>(ci.pNext);
                while (pr && pr->sType != VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
                    pr = reinterpret_cast<const VkPipelineRenderingCreateInfo *>(pr->pNext);
                }
                w.write_u32(pr ? 1u : 0u);
                if (pr) {
                    w.write_u32(pr->viewMask);
                    w.write_u32(pr->colorAttachmentCount);
                    for (uint32_t k = 0; k < pr->colorAttachmentCount; ++k) {
                        w.write_u32(static_cast<uint32_t>(pr->pColorAttachmentFormats[k]));
                    }
                    w.write_u32(static_cast<uint32_t>(pr->depthAttachmentFormat));
                    w.write_u32(static_cast<uint32_t>(pr->stencilAttachmentFormat));
                }
                append_record(g_state.init_stream, VKFC_REC_CREATE_GRAPHICS_PIPELINE, w);
            }
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateComputePipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkComputePipelineCreateInfo *pCreateInfos,
    const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->create_compute_pipelines) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_compute_pipelines(device, pipelineCache, createInfoCount, pCreateInfos, pAllocator, pPipelines);
    if (res == VK_SUCCESS && pCreateInfos && pPipelines) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            for (uint32_t i = 0; i < createInfoCount; ++i) {
                const auto &ci = pCreateInfos[i];
                VkfcWriter w;
                w.write_u64(h2u(pPipelines[i]));
                w.write_u32(ci.flags);
                w.write_u64(h2u(ci.layout));
                w.write_u64(h2u(ci.stage.module));
                write_str(w, ci.stage.pName);
                append_record(g_state.init_stream, VKFC_REC_CREATE_COMPUTE_PIPELINE, w);
            }
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateBuffer(
    VkDevice device, const VkBufferCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkBuffer *pBuffer) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->create_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_buffer(device, pCreateInfo, pAllocator, pBuffer);
    if (res == VK_SUCCESS && pCreateInfo && pBuffer) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(*pBuffer));
            w.write_u32(pCreateInfo->flags);
            w.write_u64(static_cast<uint64_t>(pCreateInfo->size));
            w.write_u32(static_cast<uint32_t>(pCreateInfo->usage));
            append_record(g_state.init_stream, VKFC_REC_CREATE_BUFFER, w);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateImage(
    VkDevice device, const VkImageCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkImage *pImage) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->create_image) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_image(device, pCreateInfo, pAllocator, pImage);
    if (res == VK_SUCCESS && pCreateInfo && pImage) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            auto ci = *pCreateInfo;
            ci.pNext = nullptr;
            ci.pQueueFamilyIndices = nullptr;
            ci.queueFamilyIndexCount = 0;
            VkfcWriter w;
            w.write_u64(h2u(*pImage));
            w.write_pod(ci);
            append_record(g_state.init_stream, VKFC_REC_CREATE_IMAGE, w);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateImageView(
    VkDevice device, const VkImageViewCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkImageView *pView) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->create_image_view) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_image_view(device, pCreateInfo, pAllocator, pView);
    if (res == VK_SUCCESS && pCreateInfo && pView) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            auto ci = *pCreateInfo;
            ci.pNext = nullptr;
            VkfcWriter w;
            w.write_u64(h2u(*pView));
            w.write_u64(h2u(ci.image));
            w.write_pod(ci);
            append_record(g_state.init_stream, VKFC_REC_CREATE_IMAGE_VIEW, w);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateSampler(
    VkDevice device, const VkSamplerCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkSampler *pSampler) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->create_sampler) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_sampler(device, pCreateInfo, pAllocator, pSampler);
    if (res == VK_SUCCESS && pCreateInfo && pSampler) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            auto ci = *pCreateInfo;
            ci.pNext = nullptr;
            VkfcWriter w;
            w.write_u64(h2u(*pSampler));
            w.write_pod(ci);
            append_record(g_state.init_stream, VKFC_REC_CREATE_SAMPLER, w);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_AllocateMemory(
    VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
    const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->alloc_memory) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->alloc_memory(device, pAllocateInfo, pAllocator, pMemory);
    if (res == VK_SUCCESS && pAllocateInfo && pMemory) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            uint32_t props = 0u;
            if (pAllocateInfo->memoryTypeIndex < d->mem_props.memoryTypeCount) {
                props = d->mem_props.memoryTypes[pAllocateInfo->memoryTypeIndex].propertyFlags;
            }
            MappedMemInfo mi{};
            mi.mem_id = h2u(*pMemory);
            mi.alloc_size = pAllocateInfo->allocationSize;
            mi.mem_type_index = pAllocateInfo->memoryTypeIndex;
            mi.mem_prop_flags = props;
            g_state.memories[mi.mem_id] = mi;

            VkfcWriter w;
            w.write_u64(mi.mem_id);
            w.write_u64(static_cast<uint64_t>(mi.alloc_size));
            w.write_u32(mi.mem_type_index);
            w.write_u32(mi.mem_prop_flags);
            append_record(g_state.init_stream, VKFC_REC_ALLOC_MEMORY, w);
        }
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL vkfc_FreeMemory(
    VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *pAllocator) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(device);
        g_state.memories.erase(h2u(memory));
    }
    if (d && d->free_memory) d->free_memory(device, memory, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_BindBufferMemory(
    VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize memoryOffset) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->bind_buffer_memory) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->bind_buffer_memory(device, buffer, memory, memoryOffset);
    if (res == VK_SUCCESS) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(buffer));
            w.write_u64(h2u(memory));
            w.write_u64(static_cast<uint64_t>(memoryOffset));
            append_record(g_state.init_stream, VKFC_REC_BIND_BUFFER_MEMORY, w);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_BindImageMemory(
    VkDevice device, VkImage image, VkDeviceMemory memory, VkDeviceSize memoryOffset) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->bind_image_memory) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->bind_image_memory(device, image, memory, memoryOffset);
    if (res == VK_SUCCESS) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(image));
            w.write_u64(h2u(memory));
            w.write_u64(static_cast<uint64_t>(memoryOffset));
            append_record(g_state.init_stream, VKFC_REC_BIND_IMAGE_MEMORY, w);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_MapMemory(
    VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
    VkMemoryMapFlags flags, void **ppData) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->map_memory) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->map_memory(device, memory, offset, size, flags, ppData);
    if (res == VK_SUCCESS && ppData && *ppData) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        auto it = g_state.memories.find(h2u(memory));
        if (it != g_state.memories.end()) {
            it->second.mapped = true;
            it->second.host_ptr = static_cast<uint8_t *>(*ppData);
            it->second.map_offset = offset;
            it->second.map_size = size;
        }
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL vkfc_UnmapMemory(VkDevice device, VkDeviceMemory memory) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(device);
        auto it = g_state.memories.find(h2u(memory));
        if (it != g_state.memories.end() && it->second.mapped && it->second.host_ptr && !g_state.done) {
            const auto &m = it->second;
            const size_t sz = (m.map_size == VK_WHOLE_SIZE)
                                  ? static_cast<size_t>(m.alloc_size - m.map_offset)
                                  : static_cast<size_t>(m.map_size);
            if (sz > 0) {
                VkfcWriter w;
                w.write_u64(m.mem_id);
                w.write_u64(static_cast<uint64_t>(m.map_offset));
                w.write_u64(static_cast<uint64_t>(sz));
                w.write_bytes(m.host_ptr, sz);
                append_record(g_state.capturing ? g_state.frame_stream : g_state.init_stream,
                              VKFC_REC_MEM_SNAPSHOT, w);
            }
            it->second.mapped = false;
            it->second.host_ptr = nullptr;
        }
    }
    if (d && d->unmap_memory) d->unmap_memory(device, memory);
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_FlushMappedMemoryRanges(
    VkDevice device, uint32_t memoryRangeCount, const VkMappedMemoryRange *pMemoryRanges) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(device);
        if (!g_state.done && pMemoryRanges) {
            for (uint32_t i = 0; i < memoryRangeCount; ++i) {
                const auto &r = pMemoryRanges[i];
                auto it = g_state.memories.find(h2u(r.memory));
                if (it != g_state.memories.end() && it->second.mapped && it->second.host_ptr) {
                    const auto &m = it->second;
                    if (r.offset >= m.map_offset) {
                        const VkDeviceSize rel = r.offset - m.map_offset;
                        const size_t sz = (r.size == VK_WHOLE_SIZE)
                                              ? static_cast<size_t>(m.alloc_size - r.offset)
                                              : static_cast<size_t>(r.size);
                        if (sz > 0) {
                            VkfcWriter w;
                            w.write_u64(m.mem_id);
                            w.write_u64(static_cast<uint64_t>(r.offset));
                            w.write_u64(static_cast<uint64_t>(sz));
                            w.write_bytes(m.host_ptr + rel, sz);
                            append_record(g_state.capturing ? g_state.frame_stream : g_state.init_stream,
                                          VKFC_REC_MEM_SNAPSHOT, w);
                        }
                    }
                }
            }
        }
    }
    return (d && d->flush_mapped_memory_ranges)
               ? d->flush_mapped_memory_ranges(device, memoryRangeCount, pMemoryRanges)
               : VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_AllocateDescriptorSets(
    VkDevice device, const VkDescriptorSetAllocateInfo *pAllocateInfo, VkDescriptorSet *pDescriptorSets) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->alloc_desc_sets) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->alloc_desc_sets(device, pAllocateInfo, pDescriptorSets);
    if (res == VK_SUCCESS && pAllocateInfo && pDescriptorSets) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        if (!g_state.done) {
            VkfcWriter w;
            w.write_u32(pAllocateInfo->descriptorSetCount);
            for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; ++i) {
                w.write_u64(h2u(pDescriptorSets[i]));
                w.write_u64(h2u(pAllocateInfo->pSetLayouts[i]));
            }
            append_record(g_state.init_stream, VKFC_REC_ALLOC_DESC_SETS, w);
        }
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL vkfc_UpdateDescriptorSets(
    VkDevice device, uint32_t descriptorWriteCount, const VkWriteDescriptorSet *pDescriptorWrites,
    uint32_t descriptorCopyCount, const VkCopyDescriptorSet *pDescriptorCopies) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(device);
        if (!g_state.done && pDescriptorWrites) {
            VkfcWriter w;
            w.write_u32(descriptorWriteCount);
            for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
                const auto &wr = pDescriptorWrites[i];
                w.write_u64(h2u(wr.dstSet));
                w.write_u32(wr.dstBinding);
                w.write_u32(wr.dstArrayElement);
                w.write_u32(wr.descriptorCount);
                w.write_u32(static_cast<uint32_t>(wr.descriptorType));
                uint32_t kind = 0u;
                if (wr.pImageInfo) kind = 1u;
                else if (wr.pBufferInfo) kind = 2u;
                w.write_u32(kind);
                if (kind == 1u) {
                    for (uint32_t k = 0; k < wr.descriptorCount; ++k) {
                        w.write_u64(h2u(wr.pImageInfo[k].sampler));
                        w.write_u64(h2u(wr.pImageInfo[k].imageView));
                        w.write_u32(static_cast<uint32_t>(wr.pImageInfo[k].imageLayout));
                    }
                } else if (kind == 2u) {
                    for (uint32_t k = 0; k < wr.descriptorCount; ++k) {
                        w.write_u64(h2u(wr.pBufferInfo[k].buffer));
                        w.write_u64(static_cast<uint64_t>(wr.pBufferInfo[k].offset));
                        w.write_u64(static_cast<uint64_t>(wr.pBufferInfo[k].range));
                    }
                }
            }
            append_record(g_state.capturing ? g_state.frame_stream : g_state.init_stream,
                          VKFC_REC_UPDATE_DESC_SETS, w);
        }
    }
    if (d && d->update_desc_sets) {
        d->update_desc_sets(device, descriptorWriteCount, pDescriptorWrites, descriptorCopyCount, pDescriptorCopies);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_CreateSwapchainKHR(
    VkDevice device, const VkSwapchainCreateInfoKHR *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkSwapchainKHR *pSwapchain) {
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    if (!d || !d->create_swapchain) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = d->create_swapchain(device, pCreateInfo, pAllocator, pSwapchain);
    if (res == VK_SUCCESS && pCreateInfo && pSwapchain && d->get_swapchain_images) {
        uint32_t cnt = 0;
        if (d->get_swapchain_images(device, *pSwapchain, &cnt, nullptr) == VK_SUCCESS && cnt > 0) {
            std::vector<VkImage> imgs(cnt);
            if (d->get_swapchain_images(device, *pSwapchain, &cnt, imgs.data()) == VK_SUCCESS) {
                std::lock_guard<std::mutex> lk(g_state.mu);
                for (VkImage img : imgs) {
                    const uint64_t iid = h2u(img);
                    g_state.swapchain_images[iid] = {
                        pCreateInfo->imageExtent.width,
                        pCreateInfo->imageExtent.height,
                        static_cast<uint32_t>(pCreateInfo->imageFormat)};
                    VkfcWriter w;
                    w.write_u64(iid);
                    w.write_u32(pCreateInfo->imageExtent.width);
                    w.write_u32(pCreateInfo->imageExtent.height);
                    w.write_u32(static_cast<uint32_t>(pCreateInfo->imageFormat));
                    append_record(g_state.init_stream, VKFC_REC_SWAPCHAIN_IMAGE, w);
                }
            }
        }
    }
    return res;
}

/* ---- Command buffer hooks ---- */

VKAPI_ATTR VkResult VKAPI_CALL vkfc_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo *pBeginInfo) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        maybe_start_capture_locked();
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u32(pBeginInfo ? pBeginInfo->flags : 0u);
            append_record(g_state.frame_stream, VKFC_REC_BEGIN_CMD, w);
        }
    }
    return (d && d->begin_cmd) ? d->begin_cmd(cb, pBeginInfo) : VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_EndCommandBuffer(VkCommandBuffer cb) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            append_record(g_state.frame_stream, VKFC_REC_END_CMD, w);
        }
    }
    return (d && d->end_cmd) ? d->end_cmd(cb) : VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdBeginRenderPass(
    VkCommandBuffer cb, const VkRenderPassBeginInfo *pInfo, VkSubpassContents contents) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done && pInfo) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u64(h2u(pInfo->renderPass));
            w.write_u64(h2u(pInfo->framebuffer));
            w.write_pod(pInfo->renderArea);
            w.write_u32(pInfo->clearValueCount);
            for (uint32_t i = 0; i < pInfo->clearValueCount; ++i) w.write_pod(pInfo->pClearValues[i]);
            w.write_u32(static_cast<uint32_t>(contents));
            append_record(g_state.frame_stream, VKFC_REC_CMD_BEGIN_RENDER_PASS, w);
        }
    }
    if (d && d->cmd_begin_rp) d->cmd_begin_rp(cb, pInfo, contents);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdEndRenderPass(VkCommandBuffer cb) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            append_record(g_state.frame_stream, VKFC_REC_CMD_END_RENDER_PASS, w);
        }
    }
    if (d && d->cmd_end_rp) d->cmd_end_rp(cb);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdBeginRendering(VkCommandBuffer cb, const VkRenderingInfo *pInfo) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done && pInfo) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u32(pInfo->flags);
            w.write_pod(pInfo->renderArea);
            w.write_u32(pInfo->layerCount);
            w.write_u32(pInfo->viewMask);
            w.write_u32(pInfo->colorAttachmentCount);
            for (uint32_t i = 0; i < pInfo->colorAttachmentCount; ++i) {
                auto a = pInfo->pColorAttachments[i];
                a.pNext = nullptr;
                w.write_u64(h2u(a.imageView));
                w.write_u64(h2u(a.resolveImageView));
                w.write_pod(a);
            }
            w.write_u32(pInfo->pDepthAttachment ? 1u : 0u);
            if (pInfo->pDepthAttachment) {
                auto a = *pInfo->pDepthAttachment;
                a.pNext = nullptr;
                w.write_u64(h2u(a.imageView));
                w.write_pod(a);
            }
            w.write_u32(pInfo->pStencilAttachment ? 1u : 0u);
            if (pInfo->pStencilAttachment) {
                auto a = *pInfo->pStencilAttachment;
                a.pNext = nullptr;
                w.write_u64(h2u(a.imageView));
                w.write_pod(a);
            }
            append_record(g_state.frame_stream, VKFC_REC_CMD_BEGIN_RENDERING, w);
        }
    }
    if (d && d->cmd_begin_rendering) d->cmd_begin_rendering(cb, pInfo);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdEndRendering(VkCommandBuffer cb) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            append_record(g_state.frame_stream, VKFC_REC_CMD_END_RENDERING, w);
        }
    }
    if (d && d->cmd_end_rendering) d->cmd_end_rendering(cb);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u32(static_cast<uint32_t>(bp));
            w.write_u64(h2u(p));
            append_record(g_state.frame_stream, VKFC_REC_CMD_BIND_PIPELINE, w);
        }
    }
    if (d && d->cmd_bind_pipeline) d->cmd_bind_pipeline(cb, bp, p);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdBindDescriptorSets(
    VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout,
    uint32_t firstSet, uint32_t setCount, const VkDescriptorSet *pSets,
    uint32_t dynOffCount, const uint32_t *pDynOffs) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u32(static_cast<uint32_t>(bp));
            w.write_u64(h2u(layout));
            w.write_u32(firstSet);
            w.write_u32(setCount);
            for (uint32_t i = 0; i < setCount; ++i) w.write_u64(h2u(pSets[i]));
            w.write_u32(dynOffCount);
            for (uint32_t i = 0; i < dynOffCount; ++i) w.write_u32(pDynOffs[i]);
            append_record(g_state.frame_stream, VKFC_REC_CMD_BIND_DESC_SETS, w);
        }
    }
    if (d && d->cmd_bind_desc_sets) d->cmd_bind_desc_sets(cb, bp, layout, firstSet, setCount, pSets, dynOffCount, pDynOffs);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdBindVertexBuffers(
    VkCommandBuffer cb, uint32_t firstBinding, uint32_t bindingCount,
    const VkBuffer *pBuffers, const VkDeviceSize *pOffsets) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u32(firstBinding);
            w.write_u32(bindingCount);
            for (uint32_t i = 0; i < bindingCount; ++i) w.write_u64(h2u(pBuffers[i]));
            for (uint32_t i = 0; i < bindingCount; ++i) w.write_u64(static_cast<uint64_t>(pOffsets[i]));
            append_record(g_state.frame_stream, VKFC_REC_CMD_BIND_VERTEX_BUFFERS, w);
        }
    }
    if (d && d->cmd_bind_vbs) d->cmd_bind_vbs(cb, firstBinding, bindingCount, pBuffers, pOffsets);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdBindIndexBuffer(
    VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset, VkIndexType indexType) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u64(h2u(buffer));
            w.write_u64(static_cast<uint64_t>(offset));
            w.write_u32(static_cast<uint32_t>(indexType));
            append_record(g_state.frame_stream, VKFC_REC_CMD_BIND_INDEX_BUFFER, w);
        }
    }
    if (d && d->cmd_bind_ib) d->cmd_bind_ib(cb, buffer, offset, indexType);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdPushConstants(
    VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags stageFlags,
    uint32_t offset, uint32_t size, const void *pValues) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u64(h2u(layout));
            w.write_u32(stageFlags);
            w.write_u32(offset);
            w.write_u32(size);
            w.write_bytes(pValues, size);
            append_record(g_state.frame_stream, VKFC_REC_CMD_PUSH_CONSTANTS, w);
        }
    }
    if (d && d->cmd_push_constants) d->cmd_push_constants(cb, layout, stageFlags, offset, size, pValues);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdSetViewport(
    VkCommandBuffer cb, uint32_t first, uint32_t count, const VkViewport *pViewports) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u32(first);
            w.write_u32(count);
            for (uint32_t i = 0; i < count; ++i) w.write_pod(pViewports[i]);
            append_record(g_state.frame_stream, VKFC_REC_CMD_SET_VIEWPORT, w);
        }
    }
    if (d && d->cmd_set_viewport) d->cmd_set_viewport(cb, first, count, pViewports);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdSetScissor(
    VkCommandBuffer cb, uint32_t first, uint32_t count, const VkRect2D *pScissors) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u32(first);
            w.write_u32(count);
            for (uint32_t i = 0; i < count; ++i) w.write_pod(pScissors[i]);
            append_record(g_state.frame_stream, VKFC_REC_CMD_SET_SCISSOR, w);
        }
    }
    if (d && d->cmd_set_scissor) d->cmd_set_scissor(cb, first, count, pScissors);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdDraw(
    VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u32(vc); w.write_u32(ic); w.write_u32(fv); w.write_u32(fi);
            append_record(g_state.frame_stream, VKFC_REC_CMD_DRAW, w);
        }
    }
    if (d && d->cmd_draw) d->cmd_draw(cb, vc, ic, fv, fi);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdDrawIndexed(
    VkCommandBuffer cb, uint32_t ic, uint32_t instc, uint32_t fi, int32_t vo, uint32_t finst) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u32(ic); w.write_u32(instc); w.write_u32(fi); w.write_i32(vo); w.write_u32(finst);
            append_record(g_state.frame_stream, VKFC_REC_CMD_DRAW_INDEXED, w);
        }
    }
    if (d && d->cmd_draw_indexed) d->cmd_draw_indexed(cb, ic, instc, fi, vo, finst);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdDispatch(VkCommandBuffer cb, uint32_t gx, uint32_t gy, uint32_t gz) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u32(gx); w.write_u32(gy); w.write_u32(gz);
            append_record(g_state.frame_stream, VKFC_REC_CMD_DISPATCH, w);
        }
    }
    if (d && d->cmd_dispatch) d->cmd_dispatch(cb, gx, gy, gz);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdCopyBuffer(
    VkCommandBuffer cb, VkBuffer src, VkBuffer dst, uint32_t cnt, const VkBufferCopy *pRegions) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb)); w.write_u64(h2u(src)); w.write_u64(h2u(dst));
            w.write_u32(cnt);
            for (uint32_t i = 0; i < cnt; ++i) w.write_pod(pRegions[i]);
            append_record(g_state.frame_stream, VKFC_REC_CMD_COPY_BUFFER, w);
        }
    }
    if (d && d->cmd_copy_buffer) d->cmd_copy_buffer(cb, src, dst, cnt, pRegions);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdCopyBufferToImage(
    VkCommandBuffer cb, VkBuffer src, VkImage dst, VkImageLayout layout,
    uint32_t cnt, const VkBufferImageCopy *pRegions) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb)); w.write_u64(h2u(src)); w.write_u64(h2u(dst));
            w.write_u32(static_cast<uint32_t>(layout)); w.write_u32(cnt);
            for (uint32_t i = 0; i < cnt; ++i) w.write_pod(pRegions[i]);
            append_record(g_state.frame_stream, VKFC_REC_CMD_COPY_BUFFER_TO_IMAGE, w);
        }
    }
    if (d && d->cmd_copy_buf_to_img) d->cmd_copy_buf_to_img(cb, src, dst, layout, cnt, pRegions);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdCopyImageToBuffer(
    VkCommandBuffer cb, VkImage src, VkImageLayout layout, VkBuffer dst,
    uint32_t cnt, const VkBufferImageCopy *pRegions) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb)); w.write_u64(h2u(src)); w.write_u32(static_cast<uint32_t>(layout));
            w.write_u64(h2u(dst)); w.write_u32(cnt);
            for (uint32_t i = 0; i < cnt; ++i) w.write_pod(pRegions[i]);
            append_record(g_state.frame_stream, VKFC_REC_CMD_COPY_IMAGE_TO_BUFFER, w);
        }
    }
    if (d && d->cmd_copy_img_to_buf) d->cmd_copy_img_to_buf(cb, src, layout, dst, cnt, pRegions);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdCopyImage(
    VkCommandBuffer cb, VkImage src, VkImageLayout sl, VkImage dst, VkImageLayout dl,
    uint32_t cnt, const VkImageCopy *pRegions) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb)); w.write_u64(h2u(src)); w.write_u32(static_cast<uint32_t>(sl));
            w.write_u64(h2u(dst)); w.write_u32(static_cast<uint32_t>(dl)); w.write_u32(cnt);
            for (uint32_t i = 0; i < cnt; ++i) w.write_pod(pRegions[i]);
            append_record(g_state.frame_stream, VKFC_REC_CMD_COPY_IMAGE, w);
        }
    }
    if (d && d->cmd_copy_img) d->cmd_copy_img(cb, src, sl, dst, dl, cnt, pRegions);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdBlitImage(
    VkCommandBuffer cb, VkImage src, VkImageLayout sl, VkImage dst, VkImageLayout dl,
    uint32_t cnt, const VkImageBlit *pRegions, VkFilter filter) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb)); w.write_u64(h2u(src)); w.write_u32(static_cast<uint32_t>(sl));
            w.write_u64(h2u(dst)); w.write_u32(static_cast<uint32_t>(dl)); w.write_u32(cnt);
            for (uint32_t i = 0; i < cnt; ++i) w.write_pod(pRegions[i]);
            w.write_u32(static_cast<uint32_t>(filter));
            append_record(g_state.frame_stream, VKFC_REC_CMD_BLIT_IMAGE, w);
        }
    }
    if (d && d->cmd_blit_img) d->cmd_blit_img(cb, src, sl, dst, dl, cnt, pRegions, filter);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdPipelineBarrier(
    VkCommandBuffer cb, VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
    VkDependencyFlags depFlags, uint32_t mbCnt, const VkMemoryBarrier *pMbs,
    uint32_t bmbCnt, const VkBufferMemoryBarrier *pBmbs,
    uint32_t imbCnt, const VkImageMemoryBarrier *pImbs) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb));
            w.write_u32(srcStage); w.write_u32(dstStage); w.write_u32(depFlags);
            w.write_u32(mbCnt);
            for (uint32_t i = 0; i < mbCnt; ++i) { auto b = pMbs[i]; b.pNext = nullptr; w.write_pod(b); }
            w.write_u32(bmbCnt);
            for (uint32_t i = 0; i < bmbCnt; ++i) { auto b = pBmbs[i]; b.pNext = nullptr; w.write_pod(b); }
            w.write_u32(imbCnt);
            for (uint32_t i = 0; i < imbCnt; ++i) { auto b = pImbs[i]; b.pNext = nullptr; w.write_pod(b); }
            append_record(g_state.frame_stream, VKFC_REC_CMD_PIPELINE_BARRIER, w);
        }
    }
    if (d && d->cmd_barrier) d->cmd_barrier(cb, srcStage, dstStage, depFlags, mbCnt, pMbs, bmbCnt, pBmbs, imbCnt, pImbs);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdClearColorImage(
    VkCommandBuffer cb, VkImage img, VkImageLayout layout,
    const VkClearColorValue *pColor, uint32_t rangeCnt, const VkImageSubresourceRange *pRanges) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done && pColor) {
            VkfcWriter w;
            w.write_u64(h2u(cb)); w.write_u64(h2u(img)); w.write_u32(static_cast<uint32_t>(layout));
            w.write_pod(*pColor); w.write_u32(rangeCnt);
            for (uint32_t i = 0; i < rangeCnt; ++i) w.write_pod(pRanges[i]);
            append_record(g_state.frame_stream, VKFC_REC_CMD_CLEAR_COLOR_IMAGE, w);
        }
    }
    if (d && d->cmd_clear_color) d->cmd_clear_color(cb, img, layout, pColor, rangeCnt, pRanges);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdUpdateBuffer(
    VkCommandBuffer cb, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, const void *pData) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb)); w.write_u64(h2u(dst));
            w.write_u64(static_cast<uint64_t>(offset)); w.write_u64(static_cast<uint64_t>(size));
            w.write_bytes(pData, static_cast<size_t>(size));
            append_record(g_state.frame_stream, VKFC_REC_CMD_UPDATE_BUFFER, w);
        }
    }
    if (d && d->cmd_update_buf) d->cmd_update_buf(cb, dst, offset, size, pData);
}

VKAPI_ATTR void VKAPI_CALL vkfc_CmdFillBuffer(
    VkCommandBuffer cb, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, uint32_t data) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(cb);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u64(h2u(cb)); w.write_u64(h2u(dst));
            w.write_u64(static_cast<uint64_t>(offset)); w.write_u64(static_cast<uint64_t>(size));
            w.write_u32(data);
            append_record(g_state.frame_stream, VKFC_REC_CMD_FILL_BUFFER, w);
        }
    }
    if (d && d->cmd_fill_buf) d->cmd_fill_buf(cb, dst, offset, size, data);
}

/* ---- Submit & Present ---- */

VKAPI_ATTR VkResult VKAPI_CALL vkfc_QueueSubmit(
    VkQueue queue, uint32_t submitCount, const VkSubmitInfo *pSubmits, VkFence fence) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(queue);
        if (g_state.capturing && !g_state.done && pSubmits) {
            for (uint32_t i = 0; i < submitCount; ++i) {
                VkfcWriter w;
                w.write_u32(pSubmits[i].commandBufferCount);
                for (uint32_t k = 0; k < pSubmits[i].commandBufferCount; ++k) {
                    w.write_u64(h2u(pSubmits[i].pCommandBuffers[k]));
                }
                append_record(g_state.frame_stream, VKFC_REC_QUEUE_SUBMIT, w);
            }
        }
    }
    return (d && d->queue_submit) ? d->queue_submit(queue, submitCount, pSubmits, fence) : VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL vkfc_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *pPresentInfo) {
    DevDispatch *d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_state.mu);
        d = get_dev(queue);
        if (g_state.capturing && !g_state.done) {
            VkfcWriter w;
            w.write_u32(static_cast<uint32_t>(g_state.frame_index));
            w.write_u32(pPresentInfo ? pPresentInfo->swapchainCount : 0u);
            if (pPresentInfo) {
                for (uint32_t i = 0; i < pPresentInfo->swapchainCount; ++i) {
                    w.write_u64(h2u(pPresentInfo->pSwapchains[i]));
                    w.write_u32(pPresentInfo->pImageIndices[i]);
                }
            }
            append_record(g_state.frame_stream, VKFC_REC_FRAME_PRESENT, w);
            flush_file_locked();
        }
        g_state.frame_index++;
        maybe_start_capture_locked();
    }
    return (d && d->queue_present) ? d->queue_present(queue, pPresentInfo) : VK_ERROR_INITIALIZATION_FAILED;
}

} // namespace

extern "C" {

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL panthor_vkfc_GetDeviceProcAddr(VkDevice device, const char *pName) {
    if (!pName) return nullptr;
#define HOOK(n, f) if (std::strcmp(pName, n) == 0) return reinterpret_cast<PFN_vkVoidFunction>(f)
    HOOK("vkGetDeviceProcAddr", panthor_vkfc_GetDeviceProcAddr);
    HOOK("vkDestroyDevice", vkfc_DestroyDevice);
    HOOK("vkCreateShaderModule", vkfc_CreateShaderModule);
    HOOK("vkCreateDescriptorSetLayout", vkfc_CreateDescriptorSetLayout);
    HOOK("vkCreatePipelineLayout", vkfc_CreatePipelineLayout);
    HOOK("vkCreateRenderPass", vkfc_CreateRenderPass);
    HOOK("vkCreateFramebuffer", vkfc_CreateFramebuffer);
    HOOK("vkCreateGraphicsPipelines", vkfc_CreateGraphicsPipelines);
    HOOK("vkCreateComputePipelines", vkfc_CreateComputePipelines);
    HOOK("vkCreateBuffer", vkfc_CreateBuffer);
    HOOK("vkCreateImage", vkfc_CreateImage);
    HOOK("vkCreateImageView", vkfc_CreateImageView);
    HOOK("vkCreateSampler", vkfc_CreateSampler);
    HOOK("vkAllocateMemory", vkfc_AllocateMemory);
    HOOK("vkFreeMemory", vkfc_FreeMemory);
    HOOK("vkBindBufferMemory", vkfc_BindBufferMemory);
    HOOK("vkBindImageMemory", vkfc_BindImageMemory);
    HOOK("vkMapMemory", vkfc_MapMemory);
    HOOK("vkUnmapMemory", vkfc_UnmapMemory);
    HOOK("vkFlushMappedMemoryRanges", vkfc_FlushMappedMemoryRanges);
    HOOK("vkAllocateDescriptorSets", vkfc_AllocateDescriptorSets);
    HOOK("vkUpdateDescriptorSets", vkfc_UpdateDescriptorSets);
    HOOK("vkCreateSwapchainKHR", vkfc_CreateSwapchainKHR);
    HOOK("vkBeginCommandBuffer", vkfc_BeginCommandBuffer);
    HOOK("vkEndCommandBuffer", vkfc_EndCommandBuffer);
    HOOK("vkCmdBeginRenderPass", vkfc_CmdBeginRenderPass);
    HOOK("vkCmdEndRenderPass", vkfc_CmdEndRenderPass);
    HOOK("vkCmdBeginRendering", vkfc_CmdBeginRendering);
    HOOK("vkCmdBeginRenderingKHR", vkfc_CmdBeginRendering);
    HOOK("vkCmdEndRendering", vkfc_CmdEndRendering);
    HOOK("vkCmdEndRenderingKHR", vkfc_CmdEndRendering);
    HOOK("vkCmdBindPipeline", vkfc_CmdBindPipeline);
    HOOK("vkCmdBindDescriptorSets", vkfc_CmdBindDescriptorSets);
    HOOK("vkCmdBindVertexBuffers", vkfc_CmdBindVertexBuffers);
    HOOK("vkCmdBindIndexBuffer", vkfc_CmdBindIndexBuffer);
    HOOK("vkCmdPushConstants", vkfc_CmdPushConstants);
    HOOK("vkCmdSetViewport", vkfc_CmdSetViewport);
    HOOK("vkCmdSetScissor", vkfc_CmdSetScissor);
    HOOK("vkCmdDraw", vkfc_CmdDraw);
    HOOK("vkCmdDrawIndexed", vkfc_CmdDrawIndexed);
    HOOK("vkCmdDispatch", vkfc_CmdDispatch);
    HOOK("vkCmdCopyBuffer", vkfc_CmdCopyBuffer);
    HOOK("vkCmdCopyBufferToImage", vkfc_CmdCopyBufferToImage);
    HOOK("vkCmdCopyImageToBuffer", vkfc_CmdCopyImageToBuffer);
    HOOK("vkCmdCopyImage", vkfc_CmdCopyImage);
    HOOK("vkCmdBlitImage", vkfc_CmdBlitImage);
    HOOK("vkCmdPipelineBarrier", vkfc_CmdPipelineBarrier);
    HOOK("vkCmdClearColorImage", vkfc_CmdClearColorImage);
    HOOK("vkCmdUpdateBuffer", vkfc_CmdUpdateBuffer);
    HOOK("vkCmdFillBuffer", vkfc_CmdFillBuffer);
    HOOK("vkQueueSubmit", vkfc_QueueSubmit);
    HOOK("vkQueuePresentKHR", vkfc_QueuePresentKHR);
#undef HOOK
    DevDispatch *d = nullptr;
    { std::lock_guard<std::mutex> lk(g_state.mu); d = get_dev(device); }
    return (d && d->next_gdpa) ? d->next_gdpa(device, pName) : nullptr;
}

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL panthor_vkfc_GetInstanceProcAddr(VkInstance instance, const char *pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetInstanceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(panthor_vkfc_GetInstanceProcAddr);
    if (std::strcmp(pName, "vkCreateInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkfc_CreateInstance);
    if (std::strcmp(pName, "vkDestroyInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkfc_DestroyInstance);
    if (std::strcmp(pName, "vkCreateDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkfc_CreateDevice);
    if (PFN_vkVoidFunction dfn = panthor_vkfc_GetDeviceProcAddr(VK_NULL_HANDLE, pName)) {
        if (instance == VK_NULL_HANDLE) return dfn;
        /* Only return device trampolines when queried on a valid instance */
        return dfn;
    }
    InstDispatch *d = nullptr;
    if (instance != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(g_state.mu);
        auto it = g_state.inst_map.find(dispatch_key(instance));
        if (it != g_state.inst_map.end()) d = &it->second;
    }
    return (d && d->next_gipa) ? d->next_gipa(instance, pName) : nullptr;
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pVersionStruct->loaderLayerInterfaceVersion >= 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
    }
    pVersionStruct->pfnGetInstanceProcAddr = panthor_vkfc_GetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr = panthor_vkfc_GetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}

} // extern "C"
