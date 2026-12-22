#include "vulkend_runtime_internal.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static bool dummy_lookup_page(void *, uint32_t, uint64_t, vulkend_page_info_t *out) {
    out->valid = false;
    out->fault_level = 3;
    return false;
}

static void test_arena_wrap_never_overwrites_live_pending() {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.transient_arena_bytes = 1024u * 1024u; /* 1 MiB ring */
    cfg.mem_ops.lookup_page = dummy_lookup_page;

    vulkend::rt::VulkanRuntime rt;
    assert(rt.init(&cfg, nullptr));

    vulkend_stats_t stats{};

    /* Batch 1: [0, 512 KiB) — completes immediately (tl=0). */
    vulkend::rt::ArenaAllocation b1{};
    assert(rt.arena_alloc(512u * 1024u, 64u, &b1, &stats));
    assert(b1.offset == 0u);
    std::memset(b1.cpu_ptr, 0x11, b1.size);
    rt.arena_commit_batch(0u);

    /* Batch 2: [512 KiB, 960 KiB) — stays live (future tl=999999). */
    vulkend::rt::ArenaAllocation b2{};
    assert(rt.arena_alloc(448u * 1024u, 64u, &b2, &stats));
    assert(b2.offset == 512u * 1024u);
    std::memset(b2.cpu_ptr, 0xA5, b2.size);
    rt.arena_commit_batch(999999u);

    /* Reclaim Batch 1 so live_start advances to 512 KiB. */
    rt.arena_reclaim_completed(&stats);

    /* Batch 3: 256 KiB does not fit in [960 KiB, 1024 KiB) -> wraps to [0, 256 KiB). */
    vulkend::rt::ArenaAllocation b3{};
    assert(rt.arena_alloc(256u * 1024u, 64u, &b3, &stats));
    assert(b3.offset == 0u);
    std::memset(b3.cpu_ptr, 0x33, b3.size);

    /* Next allocation of 256 KiB would reach 512 KiB == live_start -> MUST fail, not overwrite b2! */
    vulkend::rt::ArenaAllocation b_over{};
    assert(!rt.arena_alloc(256u * 1024u, 64u, &b_over, &stats));

    /* A smaller allocation [256 KiB, 448 KiB) (< 512 KiB live_start) MUST succeed. */
    vulkend::rt::ArenaAllocation b4{};
    assert(rt.arena_alloc(192u * 1024u, 64u, &b4, &stats));
    assert(b4.offset == 256u * 1024u);
    std::memset(b4.cpu_ptr, 0x44, b4.size);

    /* Verify every byte of live Batch 2 is still 0xA5 (zero corruption). */
    const auto *p2 = static_cast<const uint8_t *>(b2.cpu_ptr);
    for (size_t i = 0; i < b2.size; ++i) {
        assert(p2[i] == 0xA5);
    }

    rt.destroy();
    std::printf("PASS: test_arena_wrap_never_overwrites_live_pending\n");
}

static void test_arena_uncommitted_batch_survives_reclaim() {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.transient_arena_bytes = 1024u * 1024u;
    cfg.mem_ops.lookup_page = dummy_lookup_page;

    vulkend::rt::VulkanRuntime rt;
    assert(rt.init(&cfg, nullptr));

    vulkend_stats_t stats{};

    /* Commit a completed batch at [0, 64 KiB). */
    vulkend::rt::ArenaAllocation prev{};
    assert(rt.arena_alloc(64u * 1024u, 64u, &prev, &stats));
    rt.arena_commit_batch(0u);

    /* Begin a new uncommitted batch at [64 KiB, 128 KiB). */
    vulkend::rt::ArenaAllocation cur1{};
    assert(rt.arena_alloc(64u * 1024u, 64u, &cur1, &stats));
    assert(cur1.offset == 64u * 1024u);
    std::memset(cur1.cpu_ptr, 0x7E, cur1.size);

    /* Reclaiming the completed previous batch must NOT reset head to 0 and clobber cur1. */
    rt.arena_reclaim_completed(&stats);

    vulkend::rt::ArenaAllocation cur2{};
    assert(rt.arena_alloc(64u * 1024u, 64u, &cur2, &stats));
    assert(cur2.offset == 128u * 1024u);
    std::memset(cur2.cpu_ptr, 0x2B, cur2.size);

    const auto *p1 = static_cast<const uint8_t *>(cur1.cpu_ptr);
    for (size_t i = 0; i < cur1.size; ++i) {
        assert(p1[i] == 0x7E);
    }

    rt.destroy();
    std::printf("PASS: test_arena_uncommitted_batch_survives_reclaim\n");
}

static void test_arena_wrap_stress_no_overlap() {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.transient_arena_bytes = 512u * 1024u; /* 512 KiB ring */
    cfg.mem_ops.lookup_page = dummy_lookup_page;

    vulkend::rt::VulkanRuntime rt;
    assert(rt.init(&cfg, nullptr));

    vulkend_stats_t stats{};
    /* 1200 x 32 KiB = 37.5 MiB across a 512 KiB ring (~75 full wraps). */
    for (uint32_t i = 0; i < 1200u; ++i) {
        vulkend::rt::ArenaAllocation a1{}, a2{};
        assert(rt.arena_alloc(16u * 1024u, 64u, &a1, &stats));
        assert(rt.arena_alloc(16u * 1024u, 64u, &a2, &stats));
        assert(a1.offset != a2.offset);
        assert((a1.offset + a1.size <= a2.offset) || (a2.offset + a2.size <= a1.offset));
        const uint8_t pat1 = static_cast<uint8_t>((i * 3u + 1u) & 0xFFu);
        const uint8_t pat2 = static_cast<uint8_t>((i * 5u + 7u) & 0xFFu);
        std::memset(a1.cpu_ptr, pat1, a1.size);
        std::memset(a2.cpu_ptr, pat2, a2.size);
        assert(static_cast<const uint8_t *>(a1.cpu_ptr)[0] == pat1);
        assert(static_cast<const uint8_t *>(a1.cpu_ptr)[a1.size - 1] == pat1);
        assert(static_cast<const uint8_t *>(a2.cpu_ptr)[0] == pat2);
        assert(static_cast<const uint8_t *>(a2.cpu_ptr)[a2.size - 1] == pat2);
        rt.arena_commit_batch(0u);
        if ((i % 3u) == 2u) {
            rt.arena_reclaim_completed(&stats);
        }
    }

    rt.destroy();
    std::printf("PASS: test_arena_wrap_stress_no_overlap (1200 cycles, ~75 wraps)\n");
}

int main() {
    test_arena_wrap_never_overwrites_live_pending();
    test_arena_uncommitted_batch_survives_reclaim();
    test_arena_wrap_stress_no_overlap();
    std::printf("ALL v136 TESTS PASSED (3/3)\n");
    return 0;
}
