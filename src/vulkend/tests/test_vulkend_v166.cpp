/**
 * Checkpoint v166 regression test (P9.1g-1 & P9.1g-2):
 *   1. P9.1g-1 (Direct-to-Swapchain Render Pass Coalescing):
 *      Verifies that consecutive LOAD_OP_LOAD draws targeting a direct-rendered host
 *      swapchain image coalesce into the open dynamic render pass (coalesced_draws >= 2)
 *      instead of closing/reopening vkCmdBeginRendering on every draw.
 *   2. P9.1g-2 (Single-Submit Piggybacked Present):
 *      Verifies that when host_present_arm() is called before the final direct-rendered
 *      CS batch flushes via FlushReason::kSyncWait, flush_batch_locked() folds the
 *      COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR transition and present_sem signal
 *      into that single vkQueueSubmit (wsi_host_present_piggyback_hits == 1,
 *      aslot.present_prepared == true, in_flight_presents == 1, flush_present == 0).
 */
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend/vulkend_shader_provider.h"
#include "vulkend_csf_internal.h"
#include "vulkend_runtime_internal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sys/mman.h>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace {

static const uint32_t kVertSpv[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x0000002d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000016, 0x00000022, 0x00030003,
    0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00050005, 0x0000000c,
    0x00736f70, 0x00000000, 0x00000000, 0x00060005, 0x00000014, 0x505f6c67, 0x65567265, 0x78657472,
    0x00000000, 0x00060006, 0x00000014, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006,
    0x00000014, 0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x00000014,
    0x00000002, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x00000014, 0x00000003,
    0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x00000016, 0x00000000, 0x00060005,
    0x00000022, 0x565f6c67, 0x65747265, 0x64497878, 0x00000000, 0x00030047, 0x00000014, 0x00000002,
    0x00050048, 0x00000014, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x00000014, 0x00000001,
    0x0000000b, 0x00000001, 0x00050048, 0x00000014, 0x00000002, 0x0000000b, 0x00000003, 0x00050048,
    0x00000014, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000022, 0x0000000b, 0x0000002a,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x00000008, 0x00000020, 0x00000000,
    0x0004002b, 0x00000008, 0x00000009, 0x00000003, 0x0004001c, 0x0000000a, 0x00000007, 0x00000009,
    0x00040020, 0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006, 0x0000000d, 0xbf800000,
    0x0005002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b, 0x00000006, 0x0000000f,
    0x40400000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d, 0x0005002c, 0x00000007,
    0x00000011, 0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012, 0x0000000e, 0x00000010,
    0x00000011, 0x00040017, 0x00000013, 0x00000006, 0x00000004, 0x0004002b, 0x00000008, 0x00000017,
    0x00000001, 0x0004001c, 0x00000018, 0x00000006, 0x00000017, 0x0006001e, 0x00000014, 0x00000013,
    0x00000006, 0x00000018, 0x00000018, 0x00040020, 0x00000015, 0x00000003, 0x00000014, 0x0004003b,
    0x00000015, 0x00000016, 0x00000003, 0x00040015, 0x00000019, 0x00000020, 0x00000001, 0x0004002b,
    0x00000019, 0x0000001a, 0x00000000, 0x00040020, 0x00000021, 0x00000001, 0x00000019, 0x0004003b,
    0x00000021, 0x00000022, 0x00000001, 0x00040020, 0x00000024, 0x00000007, 0x00000007, 0x0004002b,
    0x00000006, 0x00000027, 0x00000000, 0x0004002b, 0x00000006, 0x00000028, 0x3f800000, 0x00040020,
    0x0000002b, 0x00000003, 0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000007, 0x0003003e, 0x0000000c,
    0x00000012, 0x0004003d, 0x00000019, 0x00000023, 0x00000022, 0x00050041, 0x00000024, 0x00000025,
    0x0000000c, 0x00000023, 0x0004003d, 0x00000007, 0x00000026, 0x00000025, 0x00050051, 0x00000006,
    0x00000029, 0x00000026, 0x00000000, 0x00050051, 0x00000006, 0x0000002a, 0x00000026, 0x00000001,
    0x00070050, 0x00000013, 0x0000002c, 0x00000029, 0x0000002a, 0x00000027, 0x00000028, 0x00050041,
    0x0000002b, 0x00000020, 0x00000016, 0x0000001a, 0x0003003e, 0x00000020, 0x0000002c, 0x000100fd,
    0x00010038
};

static const uint32_t kFragSpv[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x0000000e, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x00030010, 0x00000004,
    0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000,
    0x00040005, 0x00000009, 0x0074756f, 0x00000000, 0x00040047, 0x00000009, 0x0000001e, 0x00000000,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007,
    0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x0004002b, 0x00000006, 0x0000000a, 0x00000000,
    0x0004002b, 0x00000006, 0x0000000b, 0x3f800000, 0x0007002c, 0x00000007, 0x0000000c, 0x0000000a,
    0x0000000b, 0x0000000a, 0x0000000b, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x0003003e, 0x00000009, 0x0000000c, 0x000100fd, 0x00010038
};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t gpu_va = 0x20000000ULL;

    bool init(size_t bytes) {
        size = bytes;
        void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, bytes);
        return true;
    }
    ~SlabMem() {
        if (base) munmap(base, size);
    }
};

static bool slab_lookup_page(void *ctx, uint32_t as_nr, uint64_t gpu_va,
                             vulkend_page_info_t *out) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(ctx);
    if (!m || !out) return false;
    if (gpu_va < m->gpu_va || gpu_va >= m->gpu_va + m->size) return false;
    uint64_t page_off = (gpu_va - m->gpu_va) & ~0xFFFULL;
    out->host_ptr = m->base + page_off;
    out->phys_addr = 0x90000000ULL + page_off;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out->valid = true;
    return true;
}

static bool slab_lookup_range(void *ctx, uint32_t as_nr, uint64_t gpu_va,
                              size_t len, void **out_ptr, uint32_t *out_perms) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(ctx);
    if (!m || !out_ptr) return false;
    if (gpu_va < m->gpu_va || gpu_va + len > m->gpu_va + m->size) return false;
    *out_ptr = m->base + (gpu_va - m->gpu_va);
    if (out_perms) *out_perms = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static int stub_translate(void *ctx, const vulkend_shader_request_t *req,
                          vulkend_spirv_output_t *out) {
    (void)ctx;
    const uint32_t *src = (req->stage == VULKEND_STAGE_VERTEX) ? kVertSpv : kFragSpv;
    const size_t nwords = (req->stage == VULKEND_STAGE_VERTEX)
                              ? (sizeof(kVertSpv) / sizeof(uint32_t))
                              : (sizeof(kFragSpv) / sizeof(uint32_t));
    auto *copy = static_cast<uint32_t *>(std::malloc(nwords * sizeof(uint32_t)));
    if (!copy) return -1;
    std::memcpy(copy, src, nwords * sizeof(uint32_t));
    out->words = copy;
    out->word_count = nwords;
    return 0;
}

static void stub_free(void *ctx, vulkend_spirv_output_t *spv) {
    (void)ctx;
    if (!spv) return;
    std::free(spv->words);
    spv->words = nullptr;
    spv->word_count = 0;
}

} // namespace

namespace vulkend::rt {

struct VulkendV166TestAccess {
    static void run_p9_1g_coalesce_and_piggyback_test() {
        setenv("VULKEND_HOST_PRESENT_DIRECT", "1", 1);

        SlabMem slab;
        CHECK(slab.init(2u * 1024u * 1024u));
        const uint64_t kGuestVa = slab.gpu_va + 0x10000u;

        vulkend_mem_ops_t mops{};
        mops.lookup_page = slab_lookup_page;
        mops.lookup_range = slab_lookup_range;
        struct vulkend_mem *mem = vulkend_mem_create(&mops, &slab);
        CHECK(mem != nullptr);

        vulkend_config_t cfg{};
        cfg.gpu_arch = 11u;
        cfg.gpu_id = 0xB8A20000u;
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.enable_async_batching = true;

        auto rt_ptr = std::make_unique<VulkanRuntime>();
        VulkanRuntime &rt = *rt_ptr;
        CHECK(rt.init(&cfg, mem));

        vulkend_shader_provider_ops_t prov{};
        prov.name = "test_v166";
        prov.translate_to_spirv = stub_translate;
        prov.free_spirv = stub_free;
        rt.shader_cache().add_provider(&prov, nullptr, 100);

        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {64u, 64u, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = 1u;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImage img = VK_NULL_HANDLE;
        CHECK(rt.vk_.create_image(rt.device_, &ici, nullptr, &img) == VK_SUCCESS);

        VkMemoryRequirements req{};
        rt.vk_.get_img_mem_req(rt.device_, img, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0u;
        VkDeviceMemory dev_mem = VK_NULL_HANDLE;
        CHECK(rt.vk_.alloc_mem(rt.device_, &mai, nullptr, &dev_mem) == VK_SUCCESS);
        CHECK(rt.vk_.bind_img_mem(rt.device_, img, dev_mem, 0u) == VK_SUCCESS);

        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = img;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = VK_FORMAT_R8G8B8A8_UNORM;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        VkImageView view = VK_NULL_HANDLE;
        CHECK(rt.vk_.create_image_view(rt.device_, &vci, nullptr, &view) == VK_SUCCESS);

        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore pres_sem = VK_NULL_HANDLE;
        CHECK(rt.vk_.create_semaphore(rt.device_, &sci, nullptr, &pres_sem) == VK_SUCCESS);

        static const uint64_t kVsCode[1] = {0x1660000100000001ULL};
        static const uint64_t kFsCode[1] = {0x1660000200000002ULL};

        auto make_pass = [&](bool has_pre_frame) {
            vulkend_graphics_pass_t p{};
            p.as_nr = 0u;
            p.fbd_va = slab.gpu_va + 0x1000u;
            p.width = 64u;
            p.height = 64u;
            p.sample_count = 1u;
            p.render_area = {{0, 0}, {64u, 64u}};
            p.rt_count = 1u;
            p.rts[0].guest_va = kGuestVa;
            p.rts[0].mali_format = 187u;
            p.rts[0].row_stride = 64u * 4u;
            p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
            p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
            p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
            p.has_pre_frame_shader = has_pre_frame;
            p.vs_code = reinterpret_cast<const uint8_t *>(kVsCode);
            p.vs_code_bytes = sizeof(kVsCode);
            p.vs_code_hash = 0x16600001ULL;
            p.fs_code = reinterpret_cast<const uint8_t *>(kFsCode);
            p.fs_code_bytes = sizeof(kFsCode);
            p.fs_code_hash = 0x16600002ULL;
            p.vertex_count = 3u;
            p.instance_count = 1u;
            p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            p.cull_mode = VK_CULL_MODE_NONE;
            p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            p.viewport = {0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
            p.scissor = {{0, 0}, {64u, 64u}};
            return p;
        };

        vulkend_stats_t stats{};
        VulkanRuntime::HostSwapchain *sc_raw = nullptr;
        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            auto sc = std::make_unique<VulkanRuntime::HostSwapchain>();
            sc->handle = 1u;
            sc->extent = {64u, 64u};
            sc->format = VK_FORMAT_R8G8B8A8_UNORM;
            sc->direct_capable = true;
            sc->host_images = {img};
            sc->host_views = {view};
            sc->present_sems[0] = pres_sem;
            sc->acquired_by_guest.resize(1u);
            sc->acquired_by_guest[0].host_idx = 0u;
            sc->acquired_by_guest[0].sync_slot = 0u;
            sc->acquired_by_guest[0].acq_sem_pending = false;
            sc->acquired_by_guest[0].direct_rendered = false;
            sc->guest_images.push_back({kGuestVa, 64u, 64u, VK_FORMAT_R8G8B8A8_UNORM});
            sc_raw = sc.get();
            rt.host_swapchains_[1u] = std::move(sc);
            rt.host_present_rt_vas_.insert(kGuestVa);

            /* Case 1 (P9.1g-1): 3 draws on direct-rendered swapchain image in one batch.
             * Draw 1 opens dynamic rendering (direct_rendered=true); Draws 2 and 3 MUST
             * coalesce into the open render pass (coalesced_draws == 2). */
            vulkend_graphics_pass_t p1 = make_pass(/*has_pre_frame=*/false);
            vulkend_graphics_pass_t p2 = make_pass(/*has_pre_frame=*/true);
            CHECK(rt.exec_graphics_locked(&p1, true, &stats, nullptr, nullptr));
            CHECK(sc_raw->acquired_by_guest[0].direct_rendered == true);
            CHECK(rt.batch_.active_rp.open == true);
            CHECK(rt.prof_totals_.coalesced_draws == 0u);

            CHECK(rt.exec_graphics_locked(&p2, true, &stats, nullptr, nullptr));
            CHECK(rt.prof_totals_.coalesced_draws == 1u);
            CHECK(rt.batch_.active_rp.open == true);

            CHECK(rt.exec_graphics_locked(&p2, true, &stats, nullptr, nullptr));
            CHECK(rt.prof_totals_.coalesced_draws == 2u);
            CHECK(rt.batch_.active_rp.open == true);
        }

        /* Case 2 (P9.1g-2): Arm host present before flushing the CS batch -> flush_batch_locked
         * MUST piggyback PRESENT_SRC_KHR + present_sem into this single vkQueueSubmit. */
        rt.host_present_arm(1u, 0u);
        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            CHECK(sc_raw->acquired_by_guest[0].present_armed == true);
            CHECK(sc_raw->acquired_by_guest[0].present_prepared == false);
            CHECK(rt.flush_batch_locked(&stats, /*flush_surfaces=*/false, /*wait_gpu=*/true,
                                        nullptr, FlushReason::kSyncWait,
                                        /*allow_unlock_exec=*/false));
            CHECK(sc_raw->acquired_by_guest[0].present_prepared == true);
            CHECK(sc_raw->acquired_by_guest[0].layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
            CHECK(sc_raw->in_flight_presents == 1u);
            CHECK(rt.prof_wsi_host_present_direct_hits_.load() == 1u);
            CHECK(rt.prof_wsi_host_present_piggyback_hits_.load() == 1u);
            CHECK(rt.prof_totals_.batches == 1u);
            CHECK(rt.prof_totals_.flush_present == 0u);

            /* Defensive: try_acquire_direct_host_rt_locked must refuse an already present_prepared slot. */
            VkImage dummy_img = VK_NULL_HANDLE;
            VkImageView dummy_view = VK_NULL_HANDLE;
            VulkanRuntime::HostSwapchain *dummy_sc = nullptr;
            uint32_t dummy_gidx = 0u;
            CHECK(!rt.try_acquire_direct_host_rt_locked(
                kGuestVa, VK_FORMAT_R8G8B8A8_UNORM, 64u, 64u,
                VK_ATTACHMENT_LOAD_OP_LOAD, &dummy_img, &dummy_view, &dummy_sc, &dummy_gidx));

            /* Clean up mock swapchain state before destruction. */
            sc_raw->in_flight_presents = 0u;
            sc_raw->present_sems[0] = VK_NULL_HANDLE;
            rt.host_swapchains_.clear();
            rt.host_present_rt_vas_.clear();
        }

        rt.vk_.destroy_semaphore(rt.device_, pres_sem, nullptr);
        rt.vk_.destroy_image_view(rt.device_, view, nullptr);
        rt.vk_.destroy_image(rt.device_, img, nullptr);
        rt.vk_.free_mem(rt.device_, dev_mem, nullptr);
        vulkend_mem_destroy(mem);
        unsetenv("VULKEND_HOST_PRESENT_DIRECT");
        std::printf("PASS: test_vulkend_v166 P9.1g direct-RT coalescing (coalesced=2) & single-submit piggybacked present\n");
    }
};

} // namespace vulkend::rt

int main() {
    vulkend::rt::VulkendV166TestAccess::run_p9_1g_coalesce_and_piggyback_test();
    std::printf("ALL v166 VULKEND TESTS PASSED\n");
    return 0;
}
