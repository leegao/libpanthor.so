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

    rt.destroy();
    std::printf("PASS: test_vulkend_arena (500 cycles, 0 leaks)\n");
    return 0;
}
