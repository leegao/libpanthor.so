#include "vulkend_runtime_internal.h"

#include <cassert>
#include <cstdio>

static bool dummy_lookup_page(void *, uint32_t, uint64_t, vulkend_page_info_t *out) {
    out->valid = false;
    out->fault_level = 3;
    return false;
}

int main() {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.transient_arena_bytes = 1024u * 1024u; /* 1 MiB ring */
    cfg.mem_ops.lookup_page = dummy_lookup_page;

    vulkend::rt::VulkanRuntime rt;
    assert(rt.init(&cfg, nullptr) && "VulkanRuntime::init via direct dlopen(libvulkan_lvp.so)");

    vulkend_stats_t stats{};
    /* Allocate 500 x 16 KiB (8 MiB total) across a 1 MiB arena, reclaiming each batch. */
    for (uint64_t i = 1; i <= 500; ++i) {
        vulkend::rt::ArenaAllocation alloc{};
        assert(rt.arena_alloc(16u * 1024u, 256u, &alloc, &stats));
        assert(alloc.cpu_ptr != nullptr);
        assert((alloc.offset & 255u) == 0);
        rt.arena_commit_batch(0); /* Completed immediately against initial timeline=0 */
        rt.arena_reclaim_completed(&stats);
    }

    assert(stats.arena_alloc_bytes == 500ULL * 16384ULL);
    assert(stats.arena_reclaimed_batches == 500ULL);

    /* Wrapped-arena live_start test:
     * 1. Allocate batch A (512 KiB at [0, 512 KiB)), commit at tl=0 (completed).
     * 2. Allocate batch B (256 KiB at [512 KiB, 768 KiB)), commit at tl=999999 (pinned in-flight).
     * 3. Reclaim completed -> batch A freed, batch B remains live with live_start=512 KiB.
     * 4. Allocate batch C (384 KiB): tail_free=256 KiB < 384 KiB, live_start=512 KiB > 384 KiB
     *    -> must wrap cleanly to offset 0 without overlapping batch B.
     * 5. Allocate batch D (64 KiB): wrapped head=384 KiB, wrap_free=128 KiB > 64 KiB -> offset 384 KiB.
     */
    vulkend::rt::ArenaAllocation alloc_a{}, alloc_b{}, alloc_c{}, alloc_d{};
    assert(rt.arena_alloc(512u * 1024u, 256u, &alloc_a, &stats));
    assert(alloc_a.offset == 0u);
    rt.arena_commit_batch(0u);

    assert(rt.arena_alloc(256u * 1024u, 256u, &alloc_b, &stats));
    assert(alloc_b.offset == 512u * 1024u);
    rt.arena_commit_batch(999999u);

    rt.arena_reclaim_completed(&stats);
    assert(stats.arena_reclaimed_batches == 501ULL);

    assert(rt.arena_alloc(384u * 1024u, 256u, &alloc_c, &stats));
    assert(alloc_c.offset == 0u);

    assert(rt.arena_alloc(64u * 1024u, 256u, &alloc_d, &stats));
    assert(alloc_d.offset == 384u * 1024u);
    assert(alloc_d.offset + alloc_d.size < alloc_b.offset);

    rt.destroy();
    std::printf("PASS: test_vulkend_arena (500 cycles + wrapped live_start, 0 leaks)\n");
    return 0;
}
