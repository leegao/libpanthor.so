#include "vulkend_runtime_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace vulkend::rt {

namespace {

constexpr VkStructureType kVkStructXlibSurfaceCreateInfoKHR =
    static_cast<VkStructureType>(1000004000);
constexpr VkStructureType kVkStructXcbSurfaceCreateInfoKHR =
    static_cast<VkStructureType>(1000005000);
constexpr VkStructureType kVkStructWaylandSurfaceCreateInfoKHR =
    static_cast<VkStructureType>(1000006000);

int map_wsi_result(VkResult r) {
    if (r == VK_SUCCESS) return 0;
    if (r == VK_SUBOPTIMAL_KHR) return 1;
    if (r == VK_ERROR_OUT_OF_DATE_KHR) return -2;
    return -1;
}

VkFormat srgb_or_unorm_counterpart(VkFormat f) {
    switch (f) {
        case VK_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_SRGB;
        case VK_FORMAT_B8G8R8A8_SRGB:  return VK_FORMAT_B8G8R8A8_UNORM;
        case VK_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_SRGB;
        case VK_FORMAT_R8G8B8A8_SRGB:  return VK_FORMAT_R8G8B8A8_UNORM;
        default: return VK_FORMAT_UNDEFINED;
    }
}

} // namespace

uint64_t VulkanRuntime::host_present_create(const vulkend_host_surface_desc_t *desc,
                                            uint32_t *out_image_count) {
    if (out_image_count) *out_image_count = 0u;
    if (!desc || !desc->native_display || desc->native_window == 0u) return 0u;
    if (!has_ext_surface_ || !has_ext_swapchain_ ||
        instance_ == VK_NULL_HANDLE || phys_dev_ == VK_NULL_HANDLE || device_ == VK_NULL_HANDLE) {
        return 0u;
    }
    if (!vk_.destroy_surface_khr || !vk_.get_phys_surface_support_khr ||
        !vk_.get_phys_surface_caps_khr || !vk_.get_phys_surface_formats_khr ||
        !vk_.get_phys_surface_present_modes_khr || !vk_.create_swapchain_khr ||
        !vk_.destroy_swapchain_khr || !vk_.get_swapchain_images_khr ||
        !vk_.acquire_next_image_khr || !vk_.queue_present_khr ||
        !vk_.create_semaphore || !vk_.destroy_semaphore) {
        return 0u;
    }

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkResult sr = VK_ERROR_EXTENSION_NOT_PRESENT;
    if (desc->kind == VULKEND_HOST_SURFACE_XCB) {
        if (!has_ext_xcb_surface_ || !vk_.create_xcb_surface_khr) return 0u;
        VulkendXcbSurfaceCreateInfoKHR sci{};
        sci.sType = kVkStructXcbSurfaceCreateInfoKHR;
        sci.connection = desc->native_display;
        sci.window = static_cast<uint32_t>(desc->native_window);
        sr = vk_.create_xcb_surface_khr(instance_, &sci, nullptr, &surface);
    } else if (desc->kind == VULKEND_HOST_SURFACE_XLIB) {
        if (!has_ext_xlib_surface_ || !vk_.create_xlib_surface_khr) return 0u;
        VulkendXlibSurfaceCreateInfoKHR sci{};
        sci.sType = kVkStructXlibSurfaceCreateInfoKHR;
        sci.dpy = desc->native_display;
        sci.window = static_cast<unsigned long>(desc->native_window);
        sr = vk_.create_xlib_surface_khr(instance_, &sci, nullptr, &surface);
    } else if (desc->kind == VULKEND_HOST_SURFACE_WAYLAND) {
        if (!has_ext_wayland_surface_ || !vk_.create_wayland_surface_khr) return 0u;
        VulkendWaylandSurfaceCreateInfoKHR sci{};
        sci.sType = kVkStructWaylandSurfaceCreateInfoKHR;
        sci.display = desc->native_display;
        sci.surface = reinterpret_cast<void *>(static_cast<uintptr_t>(desc->native_window));
        sr = vk_.create_wayland_surface_khr(instance_, &sci, nullptr, &surface);
    } else {
        return 0u;
    }
    if (sr != VK_SUCCESS || surface == VK_NULL_HANDLE) {
        return 0u;
    }

    VkBool32 supported = VK_FALSE;
    if (vk_.get_phys_surface_support_khr(phys_dev_, queue_family_, surface, &supported) != VK_SUCCESS ||
        supported != VK_TRUE) {
        vk_.destroy_surface_khr(instance_, surface, nullptr);
        return 0u;
    }

    VkSurfaceCapabilitiesKHR caps{};
    if (vk_.get_phys_surface_caps_khr(phys_dev_, surface, &caps) != VK_SUCCESS ||
        (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0u) {
        vk_.destroy_surface_khr(instance_, surface, nullptr);
        return 0u;
    }

    uint32_t fmt_count = 0;
    if (vk_.get_phys_surface_formats_khr(phys_dev_, surface, &fmt_count, nullptr) != VK_SUCCESS ||
        fmt_count == 0u) {
        vk_.destroy_surface_khr(instance_, surface, nullptr);
        return 0u;
    }
    std::vector<VkSurfaceFormatKHR> fmts(fmt_count);
    vk_.get_phys_surface_formats_khr(phys_dev_, surface, &fmt_count, fmts.data());

    const VkFormat req_fmt = static_cast<VkFormat>(desc->vk_format);
    const VkFormat alt_fmt = srgb_or_unorm_counterpart(req_fmt);
    VkSurfaceFormatKHR chosen_fmt = fmts[0];
    bool found_exact = false;
    for (const auto &f : fmts) {
        if (f.format == req_fmt && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen_fmt = f;
            found_exact = true;
            break;
        }
    }
    if (!found_exact) {
        for (const auto &f : fmts) {
            if (f.format == req_fmt) {
                chosen_fmt = f;
                found_exact = true;
                break;
            }
        }
    }
    if (!found_exact && alt_fmt != VK_FORMAT_UNDEFINED) {
        for (const auto &f : fmts) {
            if (f.format == alt_fmt) {
                chosen_fmt = f;
                break;
            }
        }
    }

    uint32_t pm_count = 0;
    VkPresentModeKHR chosen_pm = VK_PRESENT_MODE_FIFO_KHR;
    if (vk_.get_phys_surface_present_modes_khr(phys_dev_, surface, &pm_count, nullptr) == VK_SUCCESS &&
        pm_count > 0u) {
        std::vector<VkPresentModeKHR> pms(pm_count);
        vk_.get_phys_surface_present_modes_khr(phys_dev_, surface, &pm_count, pms.data());
        const VkPresentModeKHR req_pm = static_cast<VkPresentModeKHR>(desc->present_mode);
        bool pm_found = false;
        for (auto pm : pms) {
            if (pm == req_pm) {
                chosen_pm = pm;
                pm_found = true;
                break;
            }
        }
        if (!pm_found && (req_pm == VK_PRESENT_MODE_IMMEDIATE_KHR || req_pm == VK_PRESENT_MODE_MAILBOX_KHR)) {
            for (auto pm : pms) {
                if (pm == VK_PRESENT_MODE_IMMEDIATE_KHR || pm == VK_PRESENT_MODE_MAILBOX_KHR) {
                    chosen_pm = pm;
                    break;
                }
            }
        }
    }

    VkExtent2D extent{};
    if (caps.currentExtent.width != UINT32_MAX && caps.currentExtent.width > 0u &&
        caps.currentExtent.height > 0u) {
        extent = caps.currentExtent;
    } else {
        uint32_t w = desc->width ? desc->width : caps.minImageExtent.width;
        uint32_t h = desc->height ? desc->height : caps.minImageExtent.height;
        extent.width = std::clamp(w, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(h, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (extent.width == 0u || extent.height == 0u) {
        vk_.destroy_surface_khr(instance_, surface, nullptr);
        return 0u;
    }

    uint32_t img_count = std::max(caps.minImageCount, desc->min_image_count ? desc->min_image_count : 3u);
    if (caps.maxImageCount > 0u && img_count > caps.maxImageCount) {
        img_count = caps.maxImageCount;
    }

    VkCompositeAlphaFlagBitsKHR comp_alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if ((caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) == 0u) {
        if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR) {
            comp_alpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
        } else if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR) {
            comp_alpha = VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
        } else {
            comp_alpha = VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR;
        }
    }

    VkSwapchainCreateInfoKHR sc_ci{};
    sc_ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_ci.surface = surface;
    sc_ci.minImageCount = img_count;
    sc_ci.imageFormat = chosen_fmt.format;
    sc_ci.imageColorSpace = chosen_fmt.colorSpace;
    sc_ci.imageExtent = extent;
    sc_ci.imageArrayLayers = 1u;
    sc_ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                       (caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    sc_ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sc_ci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                             ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                             : caps.currentTransform;
    sc_ci.compositeAlpha = comp_alpha;
    sc_ci.presentMode = chosen_pm;
    sc_ci.clipped = VK_TRUE;

    const VkFormat swapchain_alt_fmt = srgb_or_unorm_counterpart(chosen_fmt.format);
    const VkFormat fmt_list[2] = {chosen_fmt.format, swapchain_alt_fmt};
    VkImageFormatListCreateInfo fmt_list_ci{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    bool mutable_fmt_enabled = false;
    if (has_ext_swapchain_mutable_format_ && swapchain_alt_fmt != VK_FORMAT_UNDEFINED) {
        fmt_list_ci.viewFormatCount = 2u;
        fmt_list_ci.pViewFormats = fmt_list;
        sc_ci.flags |= VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
        sc_ci.pNext = &fmt_list_ci;
        mutable_fmt_enabled = true;
    }

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    if (vk_.create_swapchain_khr(device_, &sc_ci, nullptr, &swapchain) != VK_SUCCESS ||
        swapchain == VK_NULL_HANDLE) {
        if (mutable_fmt_enabled) {
            sc_ci.flags &= ~VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
            sc_ci.pNext = nullptr;
            mutable_fmt_enabled = false;
            if (vk_.create_swapchain_khr(device_, &sc_ci, nullptr, &swapchain) != VK_SUCCESS ||
                swapchain == VK_NULL_HANDLE) {
                vk_.destroy_surface_khr(instance_, surface, nullptr);
                return 0u;
            }
        } else {
            vk_.destroy_surface_khr(instance_, surface, nullptr);
            return 0u;
        }
    }

    uint32_t actual_imgs = 0;
    if (vk_.get_swapchain_images_khr(device_, swapchain, &actual_imgs, nullptr) != VK_SUCCESS ||
        actual_imgs == 0u) {
        vk_.destroy_swapchain_khr(device_, swapchain, nullptr);
        vk_.destroy_surface_khr(instance_, surface, nullptr);
        return 0u;
    }

    auto sc = std::make_unique<HostSwapchain>();
    sc->surface = surface;
    sc->swapchain = swapchain;
    sc->format = chosen_fmt.format;
    sc->extent = extent;
    sc->host_images.resize(actual_imgs, VK_NULL_HANDLE);
    if (vk_.get_swapchain_images_khr(device_, swapchain, &actual_imgs, sc->host_images.data()) != VK_SUCCESS) {
        vk_.destroy_swapchain_khr(device_, swapchain, nullptr);
        vk_.destroy_surface_khr(instance_, surface, nullptr);
        return 0u;
    }
    sc->acquired_by_guest.resize(actual_imgs);
    if ((sc_ci.imageUsage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u &&
        vk_.create_image_view && vk_.destroy_image_view) {
        sc->host_views.resize(actual_imgs, VK_NULL_HANDLE);
        bool views_ok = true;
        for (uint32_t i = 0; i < actual_imgs; ++i) {
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vci.image = sc->host_images[i];
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format = chosen_fmt.format;
            vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            if (vk_.create_image_view(device_, &vci, nullptr, &sc->host_views[i]) != VK_SUCCESS ||
                sc->host_views[i] == VK_NULL_HANDLE) {
                views_ok = false;
                break;
            }
        }
        if (views_ok) {
            sc->direct_capable = true;
            if (mutable_fmt_enabled && swapchain_alt_fmt != VK_FORMAT_UNDEFINED) {
                sc->host_alt_views.resize(actual_imgs, VK_NULL_HANDLE);
                bool alt_ok = true;
                for (uint32_t i = 0; i < actual_imgs; ++i) {
                    VkImageViewCreateInfo avci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                    avci.image = sc->host_images[i];
                    avci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    avci.format = swapchain_alt_fmt;
                    avci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                    if (vk_.create_image_view(device_, &avci, nullptr, &sc->host_alt_views[i]) != VK_SUCCESS ||
                        sc->host_alt_views[i] == VK_NULL_HANDLE) {
                        alt_ok = false;
                        break;
                    }
                }
                if (alt_ok) {
                    sc->alt_format = swapchain_alt_fmt;
                } else {
                    for (VkImageView v : sc->host_alt_views) {
                        if (v != VK_NULL_HANDLE) vk_.destroy_image_view(device_, v, nullptr);
                    }
                    sc->host_alt_views.clear();
                }
            }
        } else {
            for (VkImageView v : sc->host_views) {
                if (v != VK_NULL_HANDLE) vk_.destroy_image_view(device_, v, nullptr);
            }
            sc->host_views.clear();
        }
    }

    VkSemaphoreCreateInfo sem_ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    bool sems_ok = true;
    for (uint32_t i = 0; i < HostSwapchain::kSyncRing; ++i) {
        if (vk_.create_semaphore(device_, &sem_ci, nullptr, &sc->acquire_sems[i]) != VK_SUCCESS ||
            vk_.create_semaphore(device_, &sem_ci, nullptr, &sc->present_sems[i]) != VK_SUCCESS) {
            sems_ok = false;
            break;
        }
    }
    if (!sems_ok) {
        for (uint32_t i = 0; i < HostSwapchain::kSyncRing; ++i) {
            if (sc->acquire_sems[i] != VK_NULL_HANDLE) vk_.destroy_semaphore(device_, sc->acquire_sems[i], nullptr);
            if (sc->present_sems[i] != VK_NULL_HANDLE) vk_.destroy_semaphore(device_, sc->present_sems[i], nullptr);
        }
        for (VkImageView v : sc->host_views) {
            if (v != VK_NULL_HANDLE && vk_.destroy_image_view) vk_.destroy_image_view(device_, v, nullptr);
        }
        for (VkImageView v : sc->host_alt_views) {
            if (v != VK_NULL_HANDLE && vk_.destroy_image_view) vk_.destroy_image_view(device_, v, nullptr);
        }
        vk_.destroy_swapchain_khr(device_, swapchain, nullptr);
        vk_.destroy_surface_khr(instance_, surface, nullptr);
        return 0u;
    }

    std::lock_guard<std::mutex> lk(exec_mu_);
    const uint64_t handle = next_host_swapchain_handle_++;
    sc->handle = handle;
    host_swapchains_.emplace(handle, std::move(sc));
    if (out_image_count) *out_image_count = actual_imgs;
    if (env_.vulkend_debug) {
        std::fprintf(stderr,
                     "[vulkend:host_present] created handle=%llu kind=%u extent=%ux%u fmt=%u pm=%u imgs=%u\n",
                     static_cast<unsigned long long>(handle), desc->kind,
                     extent.width, extent.height, static_cast<unsigned>(chosen_fmt.format),
                     static_cast<unsigned>(chosen_pm), actual_imgs);
    }
    return handle;
}

int VulkanRuntime::host_present_register_image(uint64_t swapchain_handle, uint32_t img_idx,
                                               uint64_t guest_va, uint32_t width, uint32_t height,
                                               uint32_t vk_format) {
    std::lock_guard<std::mutex> lk(exec_mu_);
    auto it = host_swapchains_.find(swapchain_handle);
    if (it == host_swapchains_.end() || !it->second) return -1;
    HostSwapchain *sc = it->second.get();
    if (img_idx >= sc->guest_images.size()) {
        sc->guest_images.resize(img_idx + 1u);
    }
    if (img_idx >= sc->acquired_by_guest.size()) {
        sc->acquired_by_guest.resize(img_idx + 1u);
    }
    const uint64_t old_va = sc->guest_images[img_idx].guest_va;
    if (old_va != 0u && old_va != guest_va) {
        host_present_rt_vas_.erase(old_va);
    }
    sc->guest_images[img_idx] = {guest_va, width, height, vk_format};
    if (guest_va != 0u) {
        host_present_rt_vas_.insert(guest_va);
    }
    return 0;
}

int VulkanRuntime::host_present_acquire(uint64_t swapchain_handle, uint64_t timeout_ns,
                                        uint32_t *out_host_idx) {
    if (out_host_idx) *out_host_idx = 0u;
    VkSwapchainKHR sc_vk = VK_NULL_HANDLE;
    VkSemaphore acq_sem = VK_NULL_HANDLE;
    uint32_t slot = 0u;
    {
        std::lock_guard<std::mutex> lk(exec_mu_);
        auto it = host_swapchains_.find(swapchain_handle);
        if (it == host_swapchains_.end() || !it->second) return -1;
        HostSwapchain *sc = it->second.get();
        sc_vk = sc->swapchain;
        slot = sc->sync_cursor;
        sc->sync_cursor = (sc->sync_cursor + 1u) % HostSwapchain::kSyncRing;
        acq_sem = sc->acquire_sems[slot];
    }

    uint32_t host_idx = 0u;
    VkResult r = vk_.acquire_next_image_khr(device_, sc_vk, timeout_ns, acq_sem,
                                            VK_NULL_HANDLE, &host_idx);
    if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
        std::lock_guard<std::mutex> lk(exec_mu_);
        auto it = host_swapchains_.find(swapchain_handle);
        if (it != host_swapchains_.end() && it->second) {
            HostSwapchain *sc = it->second.get();
            HostSwapchain::AcquiredSlot aslot{};
            aslot.host_idx = host_idx;
            aslot.sync_slot = slot;
            aslot.acq_sem_pending = true;
            aslot.direct_rendered = false;
            aslot.layout = VK_IMAGE_LAYOUT_UNDEFINED;
            sc->last_acquired = aslot;
            if (host_idx >= sc->acquired_by_guest.size()) {
                sc->acquired_by_guest.resize(host_idx + 1u);
            }
            sc->acquired_by_guest[host_idx] = aslot;
        }
        if (out_host_idx) *out_host_idx = host_idx;
    }
    return map_wsi_result(r);
}

bool VulkanRuntime::try_acquire_direct_host_rt_locked(
    uint64_t guest_va, VkFormat fmt, uint32_t width, uint32_t height,
    VkAttachmentLoadOp load_op, VkImage *out_img, VkImageView *out_view,
    HostSwapchain **out_sc, uint32_t *out_guest_idx) {
    if (!env_.host_present_direct || guest_va == 0u || host_swapchains_.empty()) return false;
    if (host_present_rt_vas_.count(guest_va) == 0u) return false;
    for (auto &kv : host_swapchains_) {
        HostSwapchain *sc = kv.second.get();
        if (!sc || !sc->direct_capable) continue;
        for (uint32_t gi = 0u; gi < static_cast<uint32_t>(sc->guest_images.size()); ++gi) {
            if (sc->guest_images[gi].guest_va != guest_va) continue;
            const bool use_alt = (sc->format != fmt && sc->alt_format == fmt &&
                                  !sc->host_alt_views.empty());
            if (sc->format != fmt && !use_alt) {
                prof_hp_direct_miss_fmt_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (sc->extent.width != width || sc->extent.height != height) {
                prof_hp_direct_miss_extent_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (gi >= sc->acquired_by_guest.size()) {
                prof_hp_direct_miss_not_acq_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            auto &aslot = sc->acquired_by_guest[gi];
            const auto &views = use_alt ? sc->host_alt_views : sc->host_views;
            if (aslot.host_idx == UINT32_MAX || aslot.present_prepared ||
                aslot.host_idx >= sc->host_images.size() ||
                aslot.host_idx >= views.size() || views[aslot.host_idx] == VK_NULL_HANDLE) {
                prof_hp_direct_miss_not_acq_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            /* Only direct-render on LOAD if we already direct-rendered this acquired image
             * in an earlier pass of the same frame (otherwise guest RAM preload is required). */
            if (load_op == VK_ATTACHMENT_LOAD_OP_LOAD && !aslot.direct_rendered) {
                prof_hp_direct_miss_load_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (aslot.acq_sem_pending && pending_present_wait_sem_ != VK_NULL_HANDLE &&
                pending_present_wait_sem_ != sc->acquire_sems[aslot.sync_slot]) {
                prof_hp_direct_miss_sem_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (out_img) *out_img = sc->host_images[aslot.host_idx];
            if (out_view) *out_view = views[aslot.host_idx];
            if (out_sc) *out_sc = sc;
            if (out_guest_idx) *out_guest_idx = gi;
            return true;
        }
    }
    return false;
}

extern "C" uint32_t panthor_emu_pending_csf_submit_count(void) __attribute__((weak));

void VulkanRuntime::host_present_arm(uint64_t swapchain_handle, uint32_t guest_img_idx) {
    std::lock_guard<std::mutex> lk(exec_mu_);
    auto it = host_swapchains_.find(swapchain_handle);
    if (it == host_swapchains_.end() || !it->second) return;
    HostSwapchain *sc = it->second.get();
    if (guest_img_idx < sc->acquired_by_guest.size() &&
        sc->acquired_by_guest[guest_img_idx].host_idx != UINT32_MAX) {
        sc->acquired_by_guest[guest_img_idx].present_armed = true;
        if (sc->last_acquired.host_idx == sc->acquired_by_guest[guest_img_idx].host_idx) {
            sc->last_acquired.present_armed = true;
        }
    } else if (sc->last_acquired.host_idx != UINT32_MAX) {
        sc->last_acquired.present_armed = true;
    }
}

bool VulkanRuntime::try_piggyback_host_present_locked(VkCommandBuffer cmd,
                                                      HostSwapchain **out_sc,
                                                      uint32_t *out_guest_idx) {
    if (out_sc) *out_sc = nullptr;
    if (out_guest_idx) *out_guest_idx = UINT32_MAX;
    if (!env_.host_present_direct || pending_present_signal_sem_ != VK_NULL_HANDLE ||
        host_swapchains_.empty() || !vk_.cmd_pipeline_barrier) {
        return false;
    }
    if (panthor_emu_pending_csf_submit_count && panthor_emu_pending_csf_submit_count() > 1u) {
        return false;
    }
    for (auto &kv : host_swapchains_) {
        HostSwapchain *sc = kv.second.get();
        if (!sc || !sc->direct_capable) continue;
        for (uint32_t gi = 0u; gi < static_cast<uint32_t>(sc->acquired_by_guest.size()); ++gi) {
            auto &aslot = sc->acquired_by_guest[gi];
            if (aslot.host_idx == UINT32_MAX || !aslot.direct_rendered ||
                !aslot.present_armed || aslot.present_prepared ||
                aslot.host_idx >= sc->host_images.size()) {
                continue;
            }
            const VkImage dst_img = sc->host_images[aslot.host_idx];
            const VkSemaphore pres_sem = sc->present_sems[aslot.sync_slot];
            if (dst_img == VK_NULL_HANDLE || pres_sem == VK_NULL_HANDLE) continue;
            VkImageSubresourceRange color_range{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            VkImageMemoryBarrier to_present{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            to_present.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            to_present.dstAccessMask = 0u;
            to_present.oldLayout = aslot.layout;
            to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            to_present.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_present.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_present.image = dst_img;
            to_present.subresourceRange = color_range;
            vk_.cmd_pipeline_barrier(
                cmd,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                0u, 0u, nullptr, 0u, nullptr, 1u, &to_present);
            if (aslot.acq_sem_pending && pending_present_wait_sem_ == VK_NULL_HANDLE) {
                pending_present_wait_sem_ = sc->acquire_sems[aslot.sync_slot];
                aslot.acq_sem_pending = false;
            }
            pending_present_signal_sem_ = pres_sem;
            aslot.layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            aslot.present_prepared = true;
            if (sc->last_acquired.host_idx == aslot.host_idx) {
                sc->last_acquired.acq_sem_pending = aslot.acq_sem_pending;
                sc->last_acquired.layout = aslot.layout;
                sc->last_acquired.present_prepared = true;
            }
            sc->in_flight_presents++;
            prof_wsi_host_present_direct_hits_.fetch_add(1u, std::memory_order_relaxed);
            prof_wsi_host_present_piggyback_hits_.fetch_add(1u, std::memory_order_relaxed);
            if (out_sc) *out_sc = sc;
            if (out_guest_idx) *out_guest_idx = gi;
            return true;
        }
    }
    return false;
}

void VulkanRuntime::rollback_piggyback_host_present_locked(HostSwapchain *sc, uint32_t guest_idx) {
    if (!sc) return;
    if (guest_idx < sc->acquired_by_guest.size()) {
        auto &aslot = sc->acquired_by_guest[guest_idx];
        aslot.present_prepared = false;
        if (sc->last_acquired.host_idx == aslot.host_idx) {
            sc->last_acquired.present_prepared = false;
        }
    }
    if (sc->in_flight_presents > 0u) {
        sc->in_flight_presents--;
        host_present_cv_.notify_all();
    }
}

int VulkanRuntime::host_present_submit(uint64_t swapchain_handle, uint32_t guest_img_idx) {
    std::unique_lock<std::mutex> lk(exec_mu_);
    auto it = host_swapchains_.find(swapchain_handle);
    if (it == host_swapchains_.end() || !it->second) return -1;
    HostSwapchain *sc = it->second.get();

    HostSwapchain::AcquiredSlot aslot{};
    if (guest_img_idx < sc->acquired_by_guest.size() &&
        sc->acquired_by_guest[guest_img_idx].host_idx != UINT32_MAX) {
        aslot = sc->acquired_by_guest[guest_img_idx];
        sc->acquired_by_guest[guest_img_idx] = HostSwapchain::AcquiredSlot{};
        if (sc->last_acquired.host_idx == aslot.host_idx) {
            sc->last_acquired = HostSwapchain::AcquiredSlot{};
        }
    } else if (sc->last_acquired.host_idx != UINT32_MAX) {
        aslot = sc->last_acquired;
        sc->last_acquired = HostSwapchain::AcquiredSlot{};
        if (aslot.host_idx < sc->acquired_by_guest.size() &&
            sc->acquired_by_guest[aslot.host_idx].host_idx == aslot.host_idx) {
            sc->acquired_by_guest[aslot.host_idx] = HostSwapchain::AcquiredSlot{};
        }
    }

    if (aslot.host_idx == UINT32_MAX) {
        const VkSwapchainKHR sc_vk = sc->swapchain;
        const uint32_t slot = sc->sync_cursor;
        sc->sync_cursor = (sc->sync_cursor + 1u) % HostSwapchain::kSyncRing;
        const VkSemaphore acq_sem = sc->acquire_sems[slot];
        lk.unlock();
        uint32_t host_idx = 0u;
        VkResult ar = vk_.acquire_next_image_khr(device_, sc_vk, UINT64_MAX, acq_sem,
                                                 VK_NULL_HANDLE, &host_idx);
        lk.lock();
        it = host_swapchains_.find(swapchain_handle);
        if (it == host_swapchains_.end() || !it->second) return -1;
        sc = it->second.get();
        if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) {
            return map_wsi_result(ar);
        }
        aslot.host_idx = host_idx;
        aslot.sync_slot = slot;
        aslot.acq_sem_pending = true;
        aslot.direct_rendered = false;
        aslot.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    const uint32_t host_idx = aslot.host_idx;
    const uint32_t slot = aslot.sync_slot;
    if (host_idx >= sc->host_images.size()) return -1;

    const VkImage dst_img = sc->host_images[host_idx];
    const VkSemaphore acq_sem = aslot.acq_sem_pending ? sc->acquire_sems[slot] : VK_NULL_HANDLE;
    const VkSemaphore pres_sem = sc->present_sems[slot];
    const VkSwapchainKHR sc_vk = sc->swapchain;

    if (!aslot.present_prepared) {
    /* Locate source guest resident color RT by registered VA (or fallback to last rendered RT VA). */
    auto find_resident_by_va = [&](uint64_t va) -> ResidentSurfaceEntry * {
        if (va == 0u) return nullptr;
        ResidentSurfaceEntry *best = nullptr;
        for (auto &kv : resident_surfaces_) {
            if (kv.first.guest_va == va && kv.second.image != VK_NULL_HANDLE) {
                if ((kv.first.aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) != 0u) {
                    return &kv.second;
                }
                if (!best) best = &kv.second;
            }
        }
        return best;
    };

    uint64_t target_va = 0u;
    if (guest_img_idx < sc->guest_images.size()) {
        target_va = sc->guest_images[guest_img_idx].guest_va;
    }
    ResidentSurfaceEntry *src = find_resident_by_va(target_va);
    if (!src && last_rendered_color_rt_va_ != 0u) {
        src = find_resident_by_va(last_rendered_color_rt_va_);
    }

    if (!ensure_batch_open_locked()) {
        return -1;
    }
    VkCommandBuffer cmd = batch_.cmd;
    close_active_render_pass_locked(cmd);
    VkImageSubresourceRange color_range{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    const int hp_ts_span = begin_gpu_pass_ts_locked(cmd, GpuPassKind::kHostPresentCopy);

    if (aslot.direct_rendered && vk_.cmd_pipeline_barrier) {
        /* P9.1 (v159): Direct-to-swapchain fast-path — image was rendered directly into
         * sc->host_images[host_idx]; skip vkCmdCopyImage/vkCmdBlitImage and transition only. */
        VkImageMemoryBarrier to_present{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        to_present.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        to_present.dstAccessMask = 0u;
        to_present.oldLayout = aslot.layout;
        to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        to_present.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_present.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_present.image = dst_img;
        to_present.subresourceRange = color_range;
        vk_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            0u, 0u, nullptr, 0u, nullptr, 1u, &to_present);
        prof_wsi_host_present_direct_hits_.fetch_add(1u, std::memory_order_relaxed);
    } else if (src && src->image != VK_NULL_HANDLE && vk_.cmd_pipeline_barrier) {
        VkImageMemoryBarrier bars[2]{};
        bars[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bars[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_TRANSFER_WRITE_BIT;
        bars[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bars[0].oldLayout = src->current_layout;
        bars[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        bars[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bars[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bars[0].image = src->image;
        bars[0].subresourceRange = color_range;

        bars[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bars[1].srcAccessMask = 0u;
        bars[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bars[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bars[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bars[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bars[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bars[1].image = dst_img;
        bars[1].subresourceRange = color_range;

        vk_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0u, 0u, nullptr, 0u, nullptr, 2u, bars);

        const bool exact_copy =
            (src->key.vk_format == sc->format) &&
            (src->key.width == sc->extent.width) &&
            (src->key.height == sc->extent.height) &&
            (vk_.cmd_copy_image != nullptr);

        if (exact_copy) {
            VkImageCopy region{};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            region.extent = {sc->extent.width, sc->extent.height, 1u};
            vk_.cmd_copy_image(cmd,
                               src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1u, &region);
        } else if (vk_.cmd_blit_image) {
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            blit.srcOffsets[0] = {0, 0, 0};
            blit.srcOffsets[1] = {static_cast<int32_t>(src->key.width),
                                  static_cast<int32_t>(src->key.height), 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            blit.dstOffsets[0] = {0, 0, 0};
            blit.dstOffsets[1] = {static_cast<int32_t>(sc->extent.width),
                                  static_cast<int32_t>(sc->extent.height), 1};
            vk_.cmd_blit_image(cmd,
                               src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1u, &blit, VK_FILTER_NEAREST);
        }
        src->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        prof_wsi_host_present_copies_.fetch_add(1u, std::memory_order_relaxed);

        VkImageMemoryBarrier to_present{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        to_present.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_present.dstAccessMask = 0u;
        to_present.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        to_present.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_present.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_present.image = dst_img;
        to_present.subresourceRange = color_range;
        vk_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            0u, 0u, nullptr, 0u, nullptr, 1u, &to_present);
    } else if (vk_.cmd_pipeline_barrier) {
        VkImageMemoryBarrier to_present{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        to_present.srcAccessMask = 0u;
        to_present.dstAccessMask = 0u;
        to_present.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        to_present.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_present.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_present.image = dst_img;
        to_present.subresourceRange = color_range;
        vk_.cmd_pipeline_barrier(
            cmd,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            0u, 0u, nullptr, 0u, nullptr, 1u, &to_present);
    }
    end_gpu_pass_ts_locked(cmd, hp_ts_span);

    if (acq_sem != VK_NULL_HANDLE && pending_present_wait_sem_ == VK_NULL_HANDLE) {
        pending_present_wait_sem_ = acq_sem;
    }
    pending_present_signal_sem_ = pres_sem;
    sc->in_flight_presents++;
    const bool flush_ok = flush_batch_locked(nullptr, /*flush_surfaces=*/false,
                                             /*wait_gpu=*/false, nullptr,
                                             FlushReason::kPresent,
                                             /*allow_unlock_exec=*/true);
    /* v160: Only clear if flush_batch_locked returned early before consuming our semaphores;
     * never clobber a concurrent thread's next-frame pending_present_wait_sem_! */
    if (acq_sem != VK_NULL_HANDLE && pending_present_wait_sem_ == acq_sem) {
        pending_present_wait_sem_ = VK_NULL_HANDLE;
    }
    if (pending_present_signal_sem_ == pres_sem) {
        pending_present_signal_sem_ = VK_NULL_HANDLE;
    }
    if (!flush_ok) {
        auto it2 = host_swapchains_.find(swapchain_handle);
        if (it2 != host_swapchains_.end() && it2->second && it2->second->in_flight_presents > 0u) {
            it2->second->in_flight_presents--;
            host_present_cv_.notify_all();
        }
        return -1;
    }
    } /* !aslot.present_prepared */

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1u;
    pi.pWaitSemaphores = &pres_sem;
    pi.swapchainCount = 1u;
    pi.pSwapchains = &sc_vk;
    pi.pImageIndices = &host_idx;

    const uint64_t qseq = queue_submit_seq_next_++;
    lk.unlock();
    VkResult pr = VK_ERROR_UNKNOWN;
    {
        std::unique_lock<std::mutex> qlk(queue_mu_);
        queue_cv_.wait(qlk, [&]() { return queue_submit_seq_done_ + 1u == qseq; });
        pr = vk_.queue_present_khr(queue_, &pi);
        queue_submit_seq_done_ = qseq;
        qlk.unlock();
        queue_cv_.notify_all();
    }
    lk.lock();
    auto it2 = host_swapchains_.find(swapchain_handle);
    if (it2 != host_swapchains_.end() && it2->second && it2->second->in_flight_presents > 0u) {
        it2->second->in_flight_presents--;
        host_present_cv_.notify_all();
    }
    if (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR) {
        prof_wsi_host_present_hits_.fetch_add(1u, std::memory_order_relaxed);
    }
    return map_wsi_result(pr);
}

void VulkanRuntime::host_present_destroy(uint64_t swapchain_handle) {
    std::unique_lock<std::mutex> lk(exec_mu_);
    auto it = host_swapchains_.find(swapchain_handle);
    if (it == host_swapchains_.end() || !it->second) return;
    host_present_cv_.wait(lk, [&]() {
        auto cur = host_swapchains_.find(swapchain_handle);
        return cur == host_swapchains_.end() || !cur->second || cur->second->in_flight_presents == 0u;
    });
    it = host_swapchains_.find(swapchain_handle);
    if (it == host_swapchains_.end() || !it->second) return;
    if (batch_.cmd != VK_NULL_HANDLE) {
        (void)flush_batch_locked(nullptr, /*flush_surfaces=*/false,
                                 /*wait_gpu=*/false, nullptr,
                                 FlushReason::kExternal, /*allow_unlock_exec=*/false);
    }
    if (vk_.queue_wait_idle && queue_ != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> qlk(queue_mu_);
        vk_.queue_wait_idle(queue_);
    }
    HostSwapchain *sc = it->second.get();
    for (const auto &gi : sc->guest_images) {
        if (gi.guest_va != 0u) host_present_rt_vas_.erase(gi.guest_va);
    }
    for (VkImageView v : sc->host_views) {
        if (v != VK_NULL_HANDLE && vk_.destroy_image_view) {
            vk_.destroy_image_view(device_, v, nullptr);
        }
    }
    for (VkImageView v : sc->host_alt_views) {
        if (v != VK_NULL_HANDLE && vk_.destroy_image_view) {
            vk_.destroy_image_view(device_, v, nullptr);
        }
    }
    for (uint32_t i = 0; i < HostSwapchain::kSyncRing; ++i) {
        if (sc->acquire_sems[i] != VK_NULL_HANDLE && vk_.destroy_semaphore) {
            vk_.destroy_semaphore(device_, sc->acquire_sems[i], nullptr);
        }
        if (sc->present_sems[i] != VK_NULL_HANDLE && vk_.destroy_semaphore) {
            vk_.destroy_semaphore(device_, sc->present_sems[i], nullptr);
        }
    }
    if (sc->swapchain != VK_NULL_HANDLE && vk_.destroy_swapchain_khr) {
        vk_.destroy_swapchain_khr(device_, sc->swapchain, nullptr);
    }
    if (sc->surface != VK_NULL_HANDLE && vk_.destroy_surface_khr) {
        vk_.destroy_surface_khr(instance_, sc->surface, nullptr);
    }
    host_swapchains_.erase(it);
}

void VulkanRuntime::destroy_host_swapchains_locked() {
    if (host_swapchains_.empty()) return;
    if (vk_.queue_wait_idle && queue_ != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> qlk(queue_mu_);
        vk_.queue_wait_idle(queue_);
    }
    for (auto &kv : host_swapchains_) {
        HostSwapchain *sc = kv.second.get();
        if (!sc) continue;
        for (VkImageView v : sc->host_views) {
            if (v != VK_NULL_HANDLE && vk_.destroy_image_view) {
                vk_.destroy_image_view(device_, v, nullptr);
            }
        }
        for (VkImageView v : sc->host_alt_views) {
            if (v != VK_NULL_HANDLE && vk_.destroy_image_view) {
                vk_.destroy_image_view(device_, v, nullptr);
            }
        }
        for (uint32_t i = 0; i < HostSwapchain::kSyncRing; ++i) {
            if (sc->acquire_sems[i] != VK_NULL_HANDLE && vk_.destroy_semaphore) {
                vk_.destroy_semaphore(device_, sc->acquire_sems[i], nullptr);
            }
            if (sc->present_sems[i] != VK_NULL_HANDLE && vk_.destroy_semaphore) {
                vk_.destroy_semaphore(device_, sc->present_sems[i], nullptr);
            }
        }
        if (sc->swapchain != VK_NULL_HANDLE && vk_.destroy_swapchain_khr) {
            vk_.destroy_swapchain_khr(device_, sc->swapchain, nullptr);
        }
        if (sc->surface != VK_NULL_HANDLE && vk_.destroy_surface_khr) {
            vk_.destroy_surface_khr(instance_, sc->surface, nullptr);
        }
    }
    host_swapchains_.clear();
    host_present_rt_vas_.clear();
}

} // namespace vulkend::rt
