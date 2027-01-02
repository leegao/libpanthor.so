#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "panthor_mmu_mode.h"
#include "vulkend/vulkend.h"
#include "vulkend_flat_slab_pool.h"

using vulkend::runtime::FlatBoAlloc;
using vulkend::runtime::FlatSlabBackingKind;
using vulkend::runtime::FlatSlabPool;
using vulkend::runtime::FlatSlabPoolStats;
using vulkend::runtime::FlatSlabVkHandle;
using vulkend::runtime::FlatSlabVkOps;

/* =========================================================================
 * Test 1: FlatSlabPool suballocation, coalescing, host-ptr lookup & fallback
 * ========================================================================= */
static void test_slab_alloc_coalesce_and_fallback() {
    std::printf("[TEST] S2.6.1: FlatSlabPool alloc, coalescing, lookup & FD fallback...\n");

    uint64_t next_bda = 0x100000000ULL;
    int import_host_calls = 0;
    int import_fd_calls = 0;
    int destroy_calls = 0;

    FlatSlabVkOps ops{};
    ops.import_host_ptr = [&](void *host_ptr, size_t size_bytes, FlatSlabVkHandle *out) -> bool {
        (void)host_ptr;
        import_host_calls++;
        /* Force first slab to succeed via VK_EXT_external_memory_host,
         * second slab to fail host import and exercise VK_KHR_external_memory_fd fallback. */
        if (import_host_calls == 2) return false;
        out->buffer = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0xBEEF0000ULL + import_host_calls));
        out->memory = reinterpret_cast<VkDeviceMemory>(static_cast<uintptr_t>(0xCAFE0000ULL + import_host_calls));
        out->bda_base = next_bda;
        next_bda += size_bytes;
        return true;
    };
    ops.import_ext_fd = [&](int memfd, size_t size_bytes, FlatSlabVkHandle *out) -> bool {
        assert(memfd >= 0);
        import_fd_calls++;
        out->buffer = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0xFEED0000ULL + import_fd_calls));
        out->memory = reinterpret_cast<VkDeviceMemory>(static_cast<uintptr_t>(0xF00D0000ULL + import_fd_calls));
        out->bda_base = next_bda;
        next_bda += size_bytes;
        return true;
    };
    ops.destroy_slab = [&](FlatSlabVkHandle *h) {
        destroy_calls++;
        h->buffer = VK_NULL_HANDLE;
        h->memory = VK_NULL_HANDLE;
    };

    FlatSlabPool pool;
    const size_t kTestSlab = 64ULL * 1024ULL; /* 64 KiB slabs for fast unit test */
    assert(pool.init(ops, kTestSlab, 128ULL * 1024ULL));

    FlatBoAlloc a{}, b{}, c{};
    assert(pool.alloc_bo(16384u, &a));
    assert(pool.alloc_bo(16384u, &b));
    assert(pool.alloc_bo(32768u, &c));
    assert(a.host_ptr && b.host_ptr && c.host_ptr);
    assert(a.slab_index == 0u && b.slab_index == 0u && c.slab_index == 0u);
    assert(a.backing_kind == FlatSlabBackingKind::kExtMemoryHost);
    assert(a.vk_bda + 16384ULL == b.vk_bda);

    /* Write via host_ptr and verify lookup_host_ptr resolves exact VkBuffer + BDA. */
    std::memset(b.host_ptr, 0x5A, b.size_bytes);
    VkBuffer lk_buf = VK_NULL_HANDLE;
    VkDeviceSize lk_off = 0;
    uint64_t lk_bda = 0;
    size_t lk_run = 0;
    assert(pool.lookup_host_ptr(static_cast<uint8_t *>(b.host_ptr) + 4096u, 8192u,
                                &lk_buf, &lk_off, &lk_bda, &lk_run));
    assert(lk_buf == b.vk_buffer);
    assert(lk_off == b.slab_offset + 4096u);
    assert(lk_bda == b.vk_bda + 4096ULL);
    assert(lk_run == 8192u);

    /* Allocate a 4th BO: slab 0 is full -> grows slab 1 via VK_KHR_external_memory_fd fallback. */
    FlatBoAlloc d{};
    assert(pool.alloc_bo(16384u, &d));
    assert(d.slab_index == 1u);
    assert(d.backing_kind == FlatSlabBackingKind::kExtMemoryFd);
    assert(import_fd_calls == 1);

    /* Free a, b, c out of order -> adjacent free spans must coalesce back into a full 64 KiB block. */
    assert(pool.free_bo_immediate(b.bo_id));
    assert(pool.free_bo_immediate(a.bo_id));
    assert(pool.free_bo_immediate(c.bo_id));

    FlatBoAlloc full64{};
    assert(pool.alloc_bo(65536u, &full64));
    assert(full64.slab_index == 0u);
    assert(full64.memfd_offset == 0u);

    pool.destroy();
    assert(destroy_calls == 2);
    std::printf("  PASS\n");
}

/* =========================================================================
 * Test 2: Zero-wait deferred epoch reclamation & backpressure watermark
 * ========================================================================= */
static void test_deferred_epoch_reclamation_and_backpressure() {
    std::printf("[TEST] S2.6.2: FIFO timeline-epoch reclamation & backpressure watermark...\n");

    FlatSlabPool pool;
    const size_t kSlabBytes = 256ULL * 1024ULL;
    const size_t kWatermark = 64ULL * 1024ULL; /* 64 KiB watermark */
    assert(pool.init(FlatSlabVkOps{}, kSlabBytes, kWatermark));

    FlatBoAlloc b1{}, b2{}, b3{}, b4{};
    assert(pool.alloc_bo(24576u, &b1)); /* 24 KiB */
    assert(pool.alloc_bo(24576u, &b2)); /* 24 KiB */
    assert(pool.alloc_bo(24576u, &b3)); /* 24 KiB -> 72 KiB > 64 KiB watermark! */
    assert(pool.alloc_bo(16384u, &b4)); /* 16 KiB */

    std::vector<int> reclaim_order;
    /* Retire b1 (epoch 10) and b2 (epoch 20) while GPU is in-flight -> zero wait! */
    pool.retire_bo(b1.bo_id, 10ULL, [&]() { reclaim_order.push_back(1); });
    pool.retire_bo(b2.bo_id, 20ULL, [&]() { reclaim_order.push_back(2); });
    assert(!pool.needs_backpressure()); /* 48 KiB < 64 KiB */
    assert(pool.retired_count() == 2u);
    assert(pool.retired_bytes() == 49152u);
    assert(pool.oldest_retired_epoch() == 10ULL);

    /* Polling below epoch 10 must NOT reclaim b1 or b2 (safe while GPU in-flight). */
    assert(pool.reclaim_up_to_epoch(9ULL) == 0u);
    assert(reclaim_order.empty());
    FlatBoAlloc probe{};
    assert(pool.lookup_bo(b1.bo_id, &probe)); /* still alive until epoch 10 completes! */

    /* Retire b3 (epoch 30) -> retired_bytes = 72 KiB >= 64 KiB -> triggers backpressure! */
    pool.retire_bo(b3.bo_id, 30ULL, [&]() { reclaim_order.push_back(3); });
    assert(pool.needs_backpressure());
    pool.record_backpressure_hit();

    /* Timeline completes epoch 20 -> FIFO drains b1 & b2, dropping below watermark! */
    assert(pool.reclaim_up_to_epoch(20ULL) == 2u);
    assert(reclaim_order.size() == 2u && reclaim_order[0] == 1 && reclaim_order[1] == 2);
    assert(!pool.needs_backpressure());
    assert(!pool.lookup_bo(b1.bo_id, &probe));
    assert(!pool.lookup_bo(b2.bo_id, &probe));
    assert(pool.lookup_bo(b3.bo_id, &probe));
    assert(pool.oldest_retired_epoch() == 30ULL);

    /* Retire b4 at epoch 0 (GPU idle) -> immediate reclamation. */
    int immediate_cb = 0;
    pool.retire_bo(b4.bo_id, 0ULL, [&]() { immediate_cb++; });
    assert(immediate_cb == 1);
    assert(!pool.lookup_bo(b4.bo_id, &probe));

    /* Drain remaining epoch 30. */
    assert(pool.reclaim_up_to_epoch(30ULL) == 1u);
    assert(pool.retired_count() == 0u && pool.retired_bytes() == 0u);

    FlatSlabPoolStats st = pool.get_stats();
    assert(st.deferred_retire_count == 3u);
    assert(st.reclaimed_count == 4u);
    assert(st.backpressure_hits == 1u);
    assert(st.active_bo_count == 0u);

    pool.destroy();
    std::printf("  PASS\n");
}

/* =========================================================================
 * Test 3: Live VulkanRuntime (Lavapipe) Relaxed MMU E2E exit-gate checks
 * ========================================================================= */
static void test_live_vulkan_runtime_relaxed_mmu() {
    std::printf("[TEST] S2.6.3: Live VulkanRuntime Relaxed MMU (gpu_pt=0, zero-wait unmap)...\n");

    panthor_set_mmu_mode_for_test(PANTHOR_MMU_MODE_RELAXED);
    assert(panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED);

    vulkend_config_t cfg{};
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.host_icd_path = std::getenv("VULKEND_HOST_ICD");
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    if (!dev) {
        std::printf("  SKIP (no host Vulkan ICD available in environment)\n");
        panthor_set_mmu_mode_for_test(PANTHOR_MMU_MODE_STRICT);
        return;
    }

    assert(vulkend_set_retired_bo_watermark(dev, 128ULL * 1024ULL) == 0);

    vulkend_flat_bo_info_t bo{};
    assert(vulkend_flat_bo_alloc(dev, 65536u, &bo) == 0);
    assert(bo.bo_id != 0ULL);
    assert(bo.host_ptr != nullptr);
    assert(bo.size_bytes == 65536u);
    std::memset(bo.host_ptr, 0xA5, bo.size_bytes);

    /* Notify VA map & unmap in Relaxed mode -> must bypass PersistentGpuPageTable completely! */
    assert(vulkend_notify_va_map(dev, 1u, 0x20000000ULL, bo.host_ptr, bo.size_bytes, 3u) == 0);
    assert(vulkend_notify_va_unmap(dev, 1u, 0x20000000ULL, bo.size_bytes) == 0);
    assert(vulkend_flat_bo_retire(dev, bo.bo_id) == 0);

    size_t reclaimed = 0u;
    assert(vulkend_poll_reclaim_retired(dev, &reclaimed) == 0);

    vulkend_relaxed_mmu_stats_t st{};
    assert(vulkend_get_relaxed_mmu_stats(dev, &st) == 0);
    std::printf("  stats: relaxed=%llu gpu_pt_maps=%llu gpu_pt_l2=%llu gpu_pt_unmap_waits=%llu "
                "relaxed_va_maps=%llu slabs=%llu active_bos=%llu\n",
                (unsigned long long)st.relaxed_mode_active,
                (unsigned long long)st.gpu_pt_maps,
                (unsigned long long)st.gpu_pt_l2_allocs,
                (unsigned long long)st.gpu_pt_unmap_waits,
                (unsigned long long)st.relaxed_va_maps,
                (unsigned long long)st.flat_slabs_allocated,
                (unsigned long long)st.flat_active_bo_count);

    assert(st.relaxed_mode_active == 1ULL);
    assert(st.gpu_pt_maps == 0ULL);
    assert(st.gpu_pt_l2_allocs == 0ULL);
    assert(st.gpu_pt_unmap_waits == 0ULL);
    assert(st.relaxed_va_maps == 1ULL);
    assert(st.flat_slabs_allocated >= 1ULL);
    assert(st.flat_active_bo_count == 0ULL);

    vulkend_device_destroy(dev);
    panthor_set_mmu_mode_for_test(PANTHOR_MMU_MODE_STRICT);
    std::printf("  PASS\n");
}

int main() {
    test_slab_alloc_coalesce_and_fallback();
    test_deferred_epoch_reclamation_and_backpressure();
    test_live_vulkan_runtime_relaxed_mmu();
    std::printf("PASS: test_vulkend_relaxed_slab_reclaim\n");
    return 0;
}
