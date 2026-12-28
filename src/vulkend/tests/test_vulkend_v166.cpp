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
            std::_Exit(1);                                                       \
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

static bool slab_lookup_page(void *ctx, uint32_t as_nr, uint64_t vpn,
                             vulkend_page_info_t *out) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(ctx);
    if (!m || !out) return false;
    const uint64_t gpu_va = vpn << 12;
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

static const uint32_t kComputeNoopSpv[] = {
    0x07230203, 0x00010600, 0x00070000, 0x00000005, 0x00000000, 0x00020011, 0x00000001,
    0x0003000e, 0x00000000, 0x00000001, 0x0005000f, 0x00000005, 0x00000001, 0x6e69616d,
    0x00000000, 0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001, 0x00000001,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00050036, 0x00000002,
    0x00000001, 0x00000000, 0x00000003, 0x000200f8, 0x00000004, 0x000100fd, 0x00010038
};

static const uint32_t kSpvCopyS0ToS1[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x00000010u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0007000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
    0x00000003u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00040047u,
    0x00000004u, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000005u, 0x00000002u, 0x00050048u, 0x00000005u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000002u, 0x00000022u, 0x00000001u, 0x00040047u,
    0x00000002u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000003u, 0x00000022u, 0x00000001u, 0x00040047u,
    0x00000003u, 0x00000021u, 0x00000001u, 0x00020013u, 0x00000006u, 0x00030021u, 0x00000007u, 0x00000006u,
    0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x0003001du, 0x00000004u, 0x00000008u, 0x0003001eu,
    0x00000005u, 0x00000004u, 0x00040020u, 0x00000009u, 0x0000000cu, 0x00000005u, 0x00040020u, 0x0000000au,
    0x0000000cu, 0x00000008u, 0x0004003bu, 0x00000009u, 0x00000002u, 0x0000000cu, 0x0004003bu, 0x00000009u,
    0x00000003u, 0x0000000cu, 0x0004002bu, 0x00000008u, 0x0000000bu, 0x00000000u, 0x00050036u, 0x00000006u,
    0x00000001u, 0x00000000u, 0x00000007u, 0x000200f8u, 0x0000000cu, 0x00060041u, 0x0000000au, 0x0000000du,
    0x00000002u, 0x0000000bu, 0x0000000bu, 0x0004003du, 0x00000008u, 0x0000000eu, 0x0000000du, 0x00060041u,
    0x0000000au, 0x0000000fu, 0x00000003u, 0x0000000bu, 0x0000000bu, 0x0003003eu, 0x0000000fu, 0x0000000eu,
    0x000100fdu, 0x00010038u,
};

static int stub_translate(void *ctx, const vulkend_shader_request_t *req,
                          vulkend_spirv_output_t *out) {
    (void)ctx;
    const uint32_t *src = kFragSpv;
    size_t nwords = sizeof(kFragSpv) / sizeof(uint32_t);
    if (req->stage == VULKEND_STAGE_VERTEX) {
        src = kVertSpv;
        nwords = sizeof(kVertSpv) / sizeof(uint32_t);
    } else if (req->stage == VULKEND_STAGE_COMPUTE) {
        if (req->code_hash == 0x16600004ULL) {
            src = kSpvCopyS0ToS1;
            nwords = sizeof(kSpvCopyS0ToS1) / sizeof(uint32_t);
        } else {
            src = kComputeNoopSpv;
            nwords = sizeof(kComputeNoopSpv) / sizeof(uint32_t);
        }
    }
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
        rt.destroy();
        rt_ptr.reset();
        vulkend_mem_destroy(mem);
        unsetenv("VULKEND_HOST_PRESENT_DIRECT");
        std::printf("PASS: test_vulkend_v166 P9.1g direct-RT coalescing (coalesced=2) & single-submit piggybacked present\n");
    }

    static void run_tex_dir_encoding_test() {
        std::vector<vulkend::gpu::SrtTable> tables(1);
        auto &t = tables[0];
        auto add_tex = [&](uint32_t idx, uint32_t mali_code, bool srgb, uint32_t fmt_swz, uint32_t view_swz, uint32_t bpp) {
            vulkend::gpu::SrtTextureDesc td{};
            td.table_idx = 1u;
            td.entry_idx = idx;
            td.plane_va = 0x100000ULL + idx * 0x1000ULL;
            td.surface_bytes = 4096u;
            td.width = 4u;
            td.height = 4u;
            td.depth = 1u;
            td.array_size = 1u;
            td.bpp = bpp;
            td.fmt22 = (mali_code << 12) | (srgb ? (1u << 20) : 0u) | (fmt_swz & 0xFFFu);
            td.swizzle = static_cast<uint16_t>(view_swz & 0xFFFu);
            td.tex_dim = 2u;
            td.mip_levels = 1u;
            t.textures.push_back(td);
        };
        add_tex(0u, 89u, false, 0x688u, 0x688u, 4u);  /* B10G11R11_UFLOAT -> unpack_mode=10 */
        add_tex(1u, 187u, true, 0x688u, 0x000u, 4u);  /* RGBA8_SRGB with explicit RRRR view swizzle */
        add_tex(2u, 187u, false, 4u, 0x688u, 4u);     /* BGRA8_UNORM from Mali RGB order 4 (BGRA) */
        add_tex(3u, 180u, false, 16u, 0x688u, 1u);    /* R8_UNORM with Mali RGB order 16 (RGB1 -> 0xA88) */
        add_tex(4u, 89u, false, 16u, 0x688u, 4u);     /* B10G11R11 with Mali RGB order 16 (RGB1 -> 0xA88) */
        add_tex(5u, 187u, false, 0u, 0xA88u, 4u);     /* RGBA8_UNORM with view_swz=0xA88 (RGB1) */
        add_tex(6u, 187u, false, 0u, 0x000u, 4u);     /* RGBA8_UNORM with view_swz=0x000 (RRRR) */

        std::vector<vulkend_bda_hash_slot_t> slots(VULKEND_TEX_DIR_SLOTS);
        vulkend::gpu::fill_tex_directory_ns(slots.data(), tables, 0u, true, false);
        auto find_entry = [&](uint32_t entry_idx) -> const vulkend_bda_hash_slot_t * {
            const uint32_t key32 = (1u << 24) | entry_idx;
            const uint64_t target = (1ULL << 63) | key32;
            const uint32_t h0 = (key32 * VULKEND_DIR_FIB_HASH_MULT) >> VULKEND_TEX_DIR_HASH_SHIFT;
            for (uint32_t p = 0u; p < VULKEND_TEX_DIR_PROBE_STEPS; ++p) {
                const uint32_t b = (h0 + p) & VULKEND_TEX_DIR_HASH_MASK;
                const uint32_t bs = b * VULKEND_TEX_DIR_SLOTS_PER_ENTRY;
                if ((slots[bs].guest_vpn & 0x80000000FFFFFFFFULL) == target) return &slots[bs];
            }
            return nullptr;
        };

        const auto *e0 = find_entry(0u);
        CHECK(e0 != nullptr);
        CHECK(((e0[0].guest_vpn >> 63) & 1u) == 1u);   /* valid bit */
        CHECK(((e0[2].host_bda >> 5) & 1u) == 0u);     /* non-sRGB bit 5 must stay 0 */
        const uint32_t cvt0 = static_cast<uint32_t>(e0[1].host_bda >> 32);
        CHECK(((cvt0 >> 23) & 1u) == 1u);   /* synthetic flag */
        CHECK(((cvt0 >> 24) & 0xFu) == 3u); /* bpp - 1 = 3 */
        CHECK(((cvt0 >> 28) & 0xFu) == 10u);/* B10G11R11_UFLOAT mode 10 (not truncated to 2!) */

        const auto *e1 = find_entry(1u);
        CHECK(e1 != nullptr);
        CHECK(((e1[0].guest_vpn >> 63) & 1u) == 1u);    /* valid bit */
        CHECK(((e1[2].host_bda >> 5) & 1u) == 1u);      /* sRGB bit 5 */
        CHECK(((e1[2].host_bda >> 6) & 1u) == 1u);      /* swz_valid bit 6 */
        CHECK(((e1[2].host_bda >> 8) & 0xFFFu) == 0u);  /* explicit RRRR swizzle preserved */

        const auto *e2 = find_entry(2u);
        CHECK(e2 != nullptr);
        CHECK(((e2[2].host_bda >> 5) & 1u) == 0u);      /* non-sRGB bit 5 must stay 0 */
        CHECK(((e2[2].host_bda >> 6) & 1u) == 1u);
        CHECK(((e2[2].host_bda >> 8) & 0xFFFu) == 0x60au); /* BGRA composed from fmt22 order=4 */

        const auto *e3 = find_entry(3u);
        CHECK(e3 != nullptr);
        CHECK(((e3[2].host_bda >> 6) & 1u) == 1u);
        CHECK(((e3[2].host_bda >> 8) & 0xFFFu) == 0xA88u); /* R8_UNORM RGB1 */

        const auto *e4 = find_entry(4u);
        CHECK(e4 != nullptr);
        CHECK(((e4[2].host_bda >> 6) & 1u) == 1u);
        CHECK(((e4[2].host_bda >> 8) & 0xFFFu) == 0xA88u); /* B10G11R11 RGB1 */

        const auto *e5 = find_entry(5u);
        CHECK(e5 != nullptr);
        CHECK(((e5[2].host_bda >> 6) & 1u) == 1u);
        CHECK(((e5[2].host_bda >> 8) & 0xFFFu) == 0xA88u); /* view_swz=0xA88 */

        const auto *e6 = find_entry(6u);
        CHECK(e6 != nullptr);
        CHECK(((e6[2].host_bda >> 6) & 1u) == 1u);
        CHECK(((e6[2].host_bda >> 8) & 0xFFFu) == 0x000u); /* view_swz=0x000 (RRRR) */
        std::printf("PASS: test_vulkend_v166 tex_dir B10G11R11 + sRGB + RGB order + view_swz\n");
    }

    static void run_clear_only_pass_test() {
        constexpr uint32_t kW = 16u;
        constexpr uint32_t kH = 16u;
        SlabMem slab;
        CHECK(slab.init(0x40000u));
        const uint64_t kColorVa = slab.gpu_va;
        const uint64_t kDepthVa = slab.gpu_va + 0x10000ULL;
        const uint64_t kDs24Va = slab.gpu_va + 0x20000ULL;

        vulkend_mem_ops_t ops{};
        ops.lookup_page = slab_lookup_page;
        ops.lookup_range = slab_lookup_range;
        struct vulkend_mem *mem = vulkend_mem_create(&ops, &slab);
        CHECK(mem != nullptr);

        vulkend_config_t cfg{};
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.gpu_arch = 11u;
        cfg.force_sync_per_kick = true;
        auto rt_ptr = std::make_unique<VulkanRuntime>();
        CHECK(rt_ptr->init(&cfg, mem));
        VulkanRuntime &rt = *rt_ptr;

        vulkend_stats_t stats{};
        /* U-interleaved RGBA8_UNORM color clear via clear_only=true. */
        vulkend_graphics_pass_t cp{};
        cp.as_nr = 0u;
        cp.width = kW;
        cp.height = kH;
        cp.rt_count = 1u;
        cp.clear_only = true;
        cp.rts[0].guest_va = kColorVa;
        cp.rts[0].mali_format = 187u; /* RGBA8_UNORM */
        cp.rts[0].block_format = VULKEND_BLOCK_TILED_U_INTERLEAVED;
        cp.rts[0].row_stride = 256u * 4u;
        cp.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        cp.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        cp.rts[0].clear_color[0] = 1.0f;
        cp.rts[0].clear_color[1] = 0.0f;
        cp.rts[0].clear_color[2] = 0.5f;
        cp.rts[0].clear_color[3] = 1.0f;
        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            CHECK(rt.exec_graphics_locked(&cp, false, &stats, nullptr, nullptr));
        }
        const uint8_t *cb = slab.base;
        CHECK(cb[0] == 255u && cb[1] == 0u && (cb[2] == 127u || cb[2] == 128u) && cb[3] == 255u);

        /* Second clear-only pass targeting the same guest VA exercises resident-surface coherence. */
        cp.rts[0].clear_color[0] = 0.0f;
        cp.rts[0].clear_color[1] = 1.0f;
        cp.rts[0].clear_color[2] = 0.25f;
        cp.rts[0].clear_color[3] = 1.0f;
        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            CHECK(rt.exec_graphics_locked(&cp, false, &stats, nullptr, nullptr));
        }
        CHECK(cb[0] == 0u && cb[1] == 255u && (cb[2] == 63u || cb[2] == 64u) && cb[3] == 255u);

        /* Depth-only D32F clear (rt_count == 0, ds.enabled == true, clear_only == true). */
        vulkend_graphics_pass_t dp{};
        dp.as_nr = 0u;
        dp.width = kW;
        dp.height = kH;
        dp.rt_count = 0u;
        dp.clear_only = true;
        dp.ds.enabled = true;
        dp.ds.guest_va = kDepthVa;
        dp.ds.mali_format = 76u; /* D32_SFLOAT */
        dp.ds.block_format = VULKEND_BLOCK_LINEAR;
        dp.ds.row_stride = kW * 4u;
        dp.ds.depth_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dp.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_STORE;
        dp.ds.clear_depth = 0.25f;
        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            CHECK(rt.exec_graphics_locked(&dp, false, &stats, nullptr, nullptr));
        }
        float dval = 0.0f;
        std::memcpy(&dval, slab.base + 0x10000u, 4u);
        CHECK(dval > 0.24f && dval < 0.26f);

        /* Combined D24_UNORM_S8_UINT (Mali X8Z24 = 78) depth+stencil clear. */
        vulkend_graphics_pass_t dsp{};
        dsp.as_nr = 0u;
        dsp.width = kW;
        dsp.height = kH;
        dsp.rt_count = 0u;
        dsp.clear_only = true;
        dsp.ds.enabled = true;
        dsp.ds.guest_va = kDs24Va;
        dsp.ds.mali_format = 78u; /* D24_UNORM_S8_UINT (X8Z24) */
        dsp.ds.block_format = VULKEND_BLOCK_LINEAR;
        dsp.ds.row_stride = kW * 4u;
        dsp.ds.depth_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dsp.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_STORE;
        dsp.ds.stencil_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dsp.ds.stencil_store_op = VK_ATTACHMENT_STORE_OP_STORE;
        dsp.ds.clear_depth = 0.5f;
        dsp.ds.clear_stencil = 0x5Au;
        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            CHECK(rt.exec_graphics_locked(&dsp, false, &stats, nullptr, nullptr));
        }
        uint32_t ds_word = 0u;
        std::memcpy(&ds_word, slab.base + 0x20000u, 4u);
        const uint32_t d24 = ds_word & 0x00FFFFFFu;
        const uint32_t s8 = (ds_word >> 24) & 0xFFu;
        CHECK(d24 >= 0x7FFFF0u && d24 <= 0x800010u);
        CHECK(s8 == 0x5Au);

        /* v169 Cluster E3: Stencil-only S8_UINT (Mali 93) clear_only readback + reject_reason check. */
        const uint64_t kStencilVa = kColorVa + 0x30000u;
        std::memset(slab.base + 0x30000u, 0x00, kW * kH);
        vulkend_graphics_pass_t sp{};
        sp.as_nr = 0u;
        sp.width = kW;
        sp.height = kH;
        sp.rt_count = 0u;
        sp.clear_only = true;
        sp.ds.enabled = true;
        sp.ds.guest_va = kStencilVa;
        sp.ds.mali_format = 93u; /* S8_UINT */
        sp.ds.block_format = VULKEND_BLOCK_LINEAR;
        sp.ds.row_stride = kW;
        sp.ds.depth_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        sp.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        sp.ds.stencil_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        sp.ds.stencil_store_op = VK_ATTACHMENT_STORE_OP_STORE;
        sp.ds.clear_stencil = 0xA5u;
        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            CHECK(rt.exec_graphics_locked(&sp, false, &stats, nullptr, nullptr));
            CHECK(rt.last_gfx_reject_reason() == nullptr);
        }
        CHECK(slab.base[0x30000u] == 0xA5u);
        CHECK(slab.base[0x30000u + kW * kH - 1u] == 0xA5u);

        /* Verify structured reject_reason is populated when exec_graphics_locked rejects a pass. */
        vulkend_graphics_pass_t bad_pass{};
        bad_pass.width = 0u;
        bad_pass.height = 0u;
        bad_pass.clear_only = true;
        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            CHECK(!rt.exec_graphics_locked(&bad_pass, false, &stats, nullptr, nullptr));
            CHECK(rt.last_gfx_reject_reason() != nullptr);
            CHECK(std::strcmp(rt.last_gfx_reject_reason(), "invalid_pass_dims_or_attachments") == 0);
        }

        rt.destroy();
        rt_ptr.reset();
        vulkend_mem_destroy(mem);
        std::printf("PASS: test_vulkend_v166 clear_only U-interleaved color + resident coherence + D32F + D24S8 + S8 + reject_reason\n");
    }

    static void run_fau_prefix_overlap_staging_test() {
        SlabMem slab;
        CHECK(slab.init(0x10000u)); /* 64 KiB at 0x20000000..0x20010000 */
        std::memset(slab.base + 0x6000u, 0xAB, 4096u);

        vulkend_mem_ops_t ops{};
        ops.lookup_page = slab_lookup_page;
        ops.lookup_range = slab_lookup_range;
        struct vulkend_mem *mem = vulkend_mem_create(&ops, &slab);
        CHECK(mem != nullptr);

        vulkend_config_t cfg{};
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.gpu_arch = 11u;
        cfg.gpu_id = 0xB8A20000u;
        cfg.enable_async_batching = true;
        auto rt_ptr = std::make_unique<VulkanRuntime>();
        CHECK(rt_ptr->init(&cfg, mem));
        VulkanRuntime &rt = *rt_ptr;
        if (!rt.has_bda_) {
            rt.destroy();
            rt_ptr.reset();
            vulkend_mem_destroy(mem);
            std::printf("SKIP: test_vulkend_v166 FAU prefix-overlap staging (no BDA support)\n");
            return;
        }

        vulkend_shader_provider_ops_t prov{};
        prov.name = "test_v166_fau";
        prov.translate_to_spirv = stub_translate;
        prov.free_spirv = stub_free;
        rt.shader_cache().add_provider(&prov, nullptr, 100);

        vulkend_stats_t stats{};
        /* Pre-stage ONLY the 8 KiB prefix [0x20000000, 0x20002000). */
        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            CHECK(rt.ensure_batch_open_locked());
            CHECK(rt.stage_bda_pages_rw(0u, slab.gpu_va, 0x2000u, &rt.batch_.ssbos, &stats));
        }

        uint64_t tail_bda = 0ULL;
        CHECK(!vulkend_mem_bda_probe(mem, 0u, slab.gpu_va + 0x6000ULL, VULKEND_ACCESS_READ, &tail_bda));

        static const uint64_t kCsCode[1] = {0x1660000300000003ULL};
        vulkend::gpu::DecodedComputeJob job{};
        job.gpu_arch = 11u;
        job.as_nr = 0u;
        job.wg_count[0] = 1u;
        job.wg_count[1] = 1u;
        job.wg_count[2] = 1u;
        job.wg_size[0] = 1u;
        job.wg_size[1] = 1u;
        job.wg_size[2] = 1u;
        job.spd.code.resize(sizeof(kCsCode));
        std::memcpy(job.spd.code.data(), kCsCode, sizeof(kCsCode));
        job.spd.code_hash = 0x16600003ULL;
        job.fau.word_count = 2u;
        job.fau.words[0] = static_cast<uint32_t>(slab.gpu_va & 0xFFFFFFFFULL);
        job.fau.words[1] = static_cast<uint32_t>(slab.gpu_va >> 32);
        CHECK(rt.exec_compute(job, &stats, nullptr, nullptr));

        tail_bda = 0ULL;
        const bool tail_staged = vulkend_mem_bda_probe(
            mem, 0u, slab.gpu_va + 0x6000ULL, VULKEND_ACCESS_READ, &tail_bda);
        CHECK(tail_staged && tail_bda != 0ULL);

        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            (void)rt.flush_batch_locked(&stats, false, true, nullptr, FlushReason::kSyncWait, false);
        }
        rt.destroy();
        rt_ptr.reset();
        vulkend_mem_destroy(mem);
        std::printf("PASS: test_vulkend_v166 compute FAU staging continues past pre-staged prefix\n");
    }

    static void run_notify_va_unmap_async_compute_test() {
        setenv("VULKEND_PERSISTENT_GPU_PT", "0", 1);
        setenv("VULKEND_ASYNC_BATCH", "1", 1);

        SlabMem slab;
        CHECK(slab.init(0x10000u)); /* 64 KiB at 0x20000000..0x20010000 */
        const uint64_t kSrcVa = slab.gpu_va;
        const uint64_t kDstVa = slab.gpu_va + 0x1000ULL;
        const uint32_t kSentinel = 0xDEADBEEFu;
        std::memcpy(slab.base, &kSentinel, 4u);
        std::memset(slab.base + 0x1000u, 0, 4u);

        vulkend_mem_ops_t ops{};
        ops.lookup_page = slab_lookup_page;
        ops.lookup_range = slab_lookup_range;
        struct vulkend_mem *mem = vulkend_mem_create(&ops, &slab);
        CHECK(mem != nullptr);

        vulkend_config_t cfg{};
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.gpu_arch = 11u;
        cfg.gpu_id = 0xB8A20000u;
        cfg.enable_async_batching = true;
        auto rt_ptr = std::make_unique<VulkanRuntime>();
        CHECK(rt_ptr->init(&cfg, mem));
        VulkanRuntime &rt = *rt_ptr;
        CHECK(!rt.env_.persistent_gpu_pt);

        const int slab_rc = rt.register_phys_slab(slab.base, slab.size, 0x90000000ULL, -1);

        vulkend_shader_provider_ops_t prov{};
        prov.name = "test_v166_unmap";
        prov.translate_to_spirv = stub_translate;
        prov.free_spirv = stub_free;
        rt.shader_cache().add_provider(&prov, nullptr, 100);

        static const uint64_t kCsCode[1] = {0x1660000400000004ULL};
        vulkend::gpu::DecodedComputeJob job{};
        job.gpu_arch = 11u;
        job.as_nr = 0u;
        job.wg_count[0] = 1u;
        job.wg_count[1] = 1u;
        job.wg_count[2] = 1u;
        job.wg_size[0] = 1u;
        job.wg_size[1] = 1u;
        job.wg_size[2] = 1u;
        job.spd.code.resize(sizeof(kCsCode));
        std::memcpy(job.spd.code.data(), kCsCode, sizeof(kCsCode));
        job.spd.code_hash = 0x16600004ULL;
        vulkend::gpu::SrtTable tbl{};
        vulkend::gpu::SrtBufferDesc s_desc{};
        s_desc.table_idx = 0u;
        s_desc.entry_idx = 0u;
        s_desc.address = kSrcVa;
        s_desc.size_bytes = 4096u;
        vulkend::gpu::SrtBufferDesc t_desc{};
        t_desc.table_idx = 0u;
        t_desc.entry_idx = 1u;
        t_desc.address = kDstVa;
        t_desc.size_bytes = 4096u;
        tbl.buffers.push_back(s_desc);
        tbl.buffers.push_back(t_desc);
        job.srt_tables.push_back(tbl);

        vulkend_stats_t stats{};
        CHECK(rt.exec_compute(job, &stats, nullptr, nullptr));
        if (slab_rc == 0 && rt.has_bda_) {
            uint64_t bda_before = 0ULL;
            CHECK(vulkend_mem_bda_probe(mem, 0u, kSrcVa, VULKEND_ACCESS_READ, &bda_before));
            CHECK(bda_before != 0ULL);
        }

        CHECK(rt.notify_va_unmap(0u, kSrcVa, 4096u) == 0);
        std::memset(slab.base, 0, 4096u);

        uint64_t bda_after = 0ULL;
        CHECK(!vulkend_mem_bda_probe(mem, 0u, kSrcVa, VULKEND_ACCESS_READ, &bda_after));

        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            CHECK(rt.flush_batch_locked(&stats, true, true, nullptr, FlushReason::kSyncWait, false));
        }

        uint32_t dst_word = 0u;
        std::memcpy(&dst_word, slab.base + 0x1000u, 4u);
        CHECK(dst_word == kSentinel);

        rt.destroy();
        rt_ptr.reset();
        vulkend_mem_destroy(mem);
        unsetenv("VULKEND_PERSISTENT_GPU_PT");
        unsetenv("VULKEND_ASYNC_BATCH");
        std::printf("PASS: test_vulkend_v166 notify_va_unmap drains async compute & clears bda_radix (uma_rc=%d)\n",
                    slab_rc);
    }
};

} // namespace vulkend::rt

int main() {
    vulkend::rt::VulkendV166TestAccess::run_p9_1g_coalesce_and_piggyback_test();
    vulkend::rt::VulkendV166TestAccess::run_tex_dir_encoding_test();
    vulkend::rt::VulkendV166TestAccess::run_clear_only_pass_test();
    vulkend::rt::VulkendV166TestAccess::run_fau_prefix_overlap_staging_test();
    vulkend::rt::VulkendV166TestAccess::run_notify_va_unmap_async_compute_test();
    {
        // v190 Gap 3: non-Plane desc_type=2 tex_dim=0 slot must NOT trigger false-positive
        // unsupported_tex, while a genuine Cube (tex_dim=0) pointing to a Plane (type=10) MUST.
        SlabMem slab;
        CHECK(slab.init(0x10000u));
        vulkend_mem_ops_t ops{};
        ops.lookup_page = slab_lookup_page;
        ops.lookup_range = slab_lookup_range;
        struct vulkend_mem *mem = vulkend_mem_create(&ops, &slab);
        CHECK(mem != nullptr);

        const uint64_t srdt_va = slab.gpu_va + 0x1000ULL;
        const uint64_t tbl_va = slab.gpu_va + 0x2000ULL;
        const uint64_t plane_va = slab.gpu_va + 0x3000ULL;
        const uint64_t nonplane_va = slab.gpu_va + 0x3100ULL;

        // Valid Mali Plane descriptor (type=10 in bits [3:0])
        uint32_t valid_plane[8] = {};
        valid_plane[0] = 10u | (1u << 4);
        CHECK(vulkend_mem_write(mem, 0, plane_va, valid_plane, sizeof(valid_plane)).ok);

        // Non-Plane garbage data (type=0)
        uint32_t garbage[8] = { 0x12345670u, 0, 0, 0, 0, 0, 0, 0 };
        CHECK(vulkend_mem_write(mem, 0, nonplane_va, garbage, sizeof(garbage)).ok);

        // 2-entry SRT table:
        //   entry 0: desc_type=2, tex_dim=0, surfaces_va=nonplane_va (garbage slot -> must be ignored)
        //   entry 1: desc_type=2, tex_dim=0 (real Cube), surfaces_va=plane_va (valid Plane -> must flag unsupported_tex)
        uint32_t entries[16] = {};
        entries[0] = 2u; // desc_type=2, tex_dim=0
        entries[4] = static_cast<uint32_t>(nonplane_va & 0xFFFFFFFFu);
        entries[5] = static_cast<uint32_t>(nonplane_va >> 32);
        entries[6] = 15124u; // arr=15125
        entries[7] = 15124u; // depth=15125

        entries[8 + 0] = 2u | (0u << 4) | (187u << 10); // desc_type=2, tex_dim=0 (Cube), fmt22=187
        entries[8 + 1] = 63u | (63u << 16);             // 64x64
        entries[8 + 4] = static_cast<uint32_t>(plane_va & 0xFFFFFFFFu);
        entries[8 + 5] = static_cast<uint32_t>(plane_va >> 32);
        entries[8 + 6] = 5u; // arr=6
        entries[8 + 7] = 0u; // depth=1
        CHECK(vulkend_mem_write(mem, 0, tbl_va, entries, sizeof(entries)).ok);

        uint32_t srdt[4] = {};
        srdt[0] = static_cast<uint32_t>(tbl_va & 0xFFFFFFFFu);
        srdt[1] = static_cast<uint32_t>((tbl_va >> 32) & 0xFFFFFFu) | (2u << 24);
        srdt[2] = sizeof(entries);
        CHECK(vulkend_mem_write(mem, 0, srdt_va, srdt, sizeof(srdt)).ok);

        std::vector<vulkend::gpu::SrtTable> tbls;
        CHECK(vulkend::gpu::decode_srt_tables(mem, 11u, 0u, srdt_va, 1u, &tbls, nullptr, nullptr));
        CHECK(tbls.size() == 1u);
        CHECK(tbls[0].textures.size() == 1u);
        const auto &td = tbls[0].textures[0];
        CHECK(td.entry_idx == 1u);
        CHECK(td.unsupported_tex);
        CHECK(td.tex_dim == 0u);
        CHECK(td.width == 64u && td.height == 64u);
        CHECK(td.fmt22 == 187u);
        CHECK(td.array_size == 6u);
        vulkend_mem_destroy(mem);
        std::printf("PASS: test_vulkend_v166 non-Plane tex_dim=0 ignored & real Cube flagged\n");
    }
    std::printf("ALL v166 VULKEND TESTS PASSED\n");
    return 0;
}
