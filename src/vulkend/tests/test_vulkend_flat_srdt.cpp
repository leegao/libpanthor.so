/*
 * Sprint 3 (S3.6) Unit & Integration Test: FlatDescriptorResolver & API-Directed SRDT Path.
 *
 * Verifies:
 *   1. Direct UBO/SSBO/texture/sampler VkDescriptorBufferInfo resolution (O(1) MRU & O(log N)).
 *   2. Adjacent contiguous span coalescing, cross-buffer rejection, and permission checks.
 *   3. Partial overwrite and middle-range unmap interval splitting with offset/BDA preservation.
 *   4. bo->write_gen invalidation on CPU/GPU rewrite across single and aliased VAs.
 *   5. Cross-VA same-BO aliasing identity resolution (S3.2 ResidentSurface BO-identity key).
 *   6. S3.4 FlatDescBindingCache hit/miss, AS-generation invalidation, and LRU cap (256).
 *   7. S3.5 Contiguous host-span resolution for AFBC/linear/u-interleaved readback.
 *   8. Live Vulkan device E2E smoke test in PANTHOR_MMU_MODE=relaxed (zero gpu_pt maps/waits).
 */

#include <cassert>
#include <cstdio>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "panthor_mmu_mode.h"
#include "vulkend/vulkend.h"
#include "vulkend_flat_desc.h"

using vulkend::runtime::FlatBufferBinding;
using vulkend::runtime::FlatDescBindEntry;
using vulkend::runtime::FlatDescBindKey;
using vulkend::runtime::FlatDescriptorResolver;

static void test_direct_buffer_binding_and_mru() {
    FlatDescriptorResolver r;
    std::vector<uint8_t> backing(64u * 1024u, 0xA5);
    const VkBuffer fake_buf = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0x1001u));
    const uint64_t va0 = 0x10000000ULL;
    const uint64_t bda0 = 0x80000000ULL;

    r.map_span(0u, va0, backing.size(), backing.data(), fake_buf, bda0, 4096u,
               /*bo_id=*/42ULL, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, /*bo_base_offset=*/0ULL);

    /* First lookup: binary search hit, promotes to MRU. */
    FlatBufferBinding b{};
    assert(r.resolve_buffer_info(0u, va0 + 256u, 1024u, VULKEND_ACCESS_READ, &b));
    assert(b.desc_info.buffer == fake_buf);
    assert(b.desc_info.offset == 4096u + 256u);
    assert(b.desc_info.range == 1024u);
    assert(b.vk_bda == bda0 + 256u);
    assert(b.host_ptr == backing.data() + 256u);
    assert(b.bo_id == 42ULL);
    assert(b.bo_offset == 256u);
    assert(b.write_gen == 1ULL);

    /* Second lookup in same span: O(1) MRU hit. */
    FlatBufferBinding b2{};
    assert(r.resolve_buffer_info(0u, va0 + 4096u, 2048u,
                                 VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, &b2));
    assert(b2.desc_info.offset == 4096u + 4096u);
    assert(b2.vk_bda == bda0 + 4096u);

    const auto st = r.get_stats();
    assert(st.binary_hits == 1u);
    assert(st.mru_hits >= 1u);

    /* Out-of-bounds range exceeds span -> must fail cleanly. */
    assert(!r.resolve_buffer_info(0u, va0 + backing.size() - 512u, 1024u,
                                  VULKEND_ACCESS_READ, &b2));

    /* Read-only span must reject RW request. */
    r.map_span(0u, 0x20000000ULL, 4096u, backing.data(), fake_buf, bda0, 0u,
               43ULL, VULKEND_ACCESS_READ);
    assert(r.resolve_buffer_info(0u, 0x20000000ULL, 256u, VULKEND_ACCESS_READ, &b2));
    assert(!r.resolve_buffer_info(0u, 0x20000000ULL, 256u,
                                  VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, &b2));

    std::printf("  [PASS] test_direct_buffer_binding_and_mru\n");
}

static void test_adjacent_coalescing_and_splitting() {
    FlatDescriptorResolver r;
    std::vector<uint8_t> backing(32u * 1024u, 0x5A);
    const VkBuffer buf_a = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0x2001u));
    const VkBuffer buf_b = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0x2002u));

    /* Two adjacent 8 KiB spans in buf_a with contiguous BDA & offset. */
    r.map_span(1u, 0x10000ULL, 8192u, backing.data(), buf_a, 0x90000ULL, 0u, 100ULL,
               VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, 0ULL);
    r.map_span(1u, 0x12000ULL, 8192u, backing.data() + 8192u, buf_a, 0x92000ULL, 8192u, 100ULL,
               VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, 8192ULL);
    /* Adjacent span in a different VkBuffer buf_b (must NOT coalesce across buffers). */
    r.map_span(1u, 0x14000ULL, 4096u, backing.data() + 16384u, buf_b, 0x94000ULL, 16384u, 101ULL,
               VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, 0ULL);

    /* Spanning across the first two buf_a spans succeeds! */
    FlatBufferBinding b{};
    assert(r.resolve_buffer_info(1u, 0x11000ULL, 8192u, VULKEND_ACCESS_READ, &b));
    assert(b.desc_info.buffer == buf_a);
    assert(b.desc_info.offset == 4096u);
    assert(b.vk_bda == 0x91000ULL);
    assert(b.contig_bytes == 12288u);

    /* Spanning into buf_b fails resolve_buffer_info (different VkBuffer). */
    assert(!r.resolve_buffer_info(1u, 0x13000ULL, 8192u, VULKEND_ACCESS_READ, &b));

    /* Unmap middle 4 KiB [0x11000, 0x12000) -> splits first span into [0x10000, 0x11000) */
    r.unmap_range(1u, 0x11000ULL, 4096u);
    assert(r.resolve_buffer_info(1u, 0x10000ULL, 4096u, VULKEND_ACCESS_READ, &b));
    assert(!r.resolve_buffer_info(1u, 0x11000ULL, 4096u, VULKEND_ACCESS_READ, &b));
    assert(r.resolve_buffer_info(1u, 0x12000ULL, 4096u, VULKEND_ACCESS_READ, &b));
    assert(b.vk_bda == 0x92000ULL);
    assert(b.bo_offset == 8192u);

    /* lookup_contig_run matches exact contiguous extent. */
    uint64_t out_bda = 0ULL;
    size_t out_bytes = 0u;
    assert(r.lookup_contig_run(1u, 0x12000ULL, 0x20000ULL, VULKEND_ACCESS_READ,
                               &out_bda, &out_bytes));
    assert(out_bda == 0x92000ULL);
    assert(out_bytes == 12288u); /* 0x12000..0x15000 has sequential BDA 0x92000..0x95000 */

    std::printf("  [PASS] test_adjacent_coalescing_and_splitting\n");
}

static void test_write_gen_and_cross_va_bo_aliasing() {
    FlatDescriptorResolver r;
    std::vector<uint8_t> backing(16u * 1024u, 0x33);
    const VkBuffer buf = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0x3001u));
    const uint64_t shared_bo_id = 777ULL;

    /* Map the same BO at two different guest VAs (cross-VA alias). */
    r.map_span(0u, 0x40000000ULL, 16384u, backing.data(), buf, 0xA0000000ULL, 0u,
               shared_bo_id, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, 0ULL);
    r.map_span(0u, 0x80000000ULL, 16384u, backing.data(), buf, 0xA0000000ULL, 0u,
               shared_bo_id, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, 0ULL);

    uint64_t id1 = 0, off1 = 0, gen1 = 0;
    uint64_t id2 = 0, off2 = 0, gen2 = 0;
    assert(r.lookup_bo_identity(0u, 0x40001000ULL, &id1, &off1, &gen1));
    assert(r.lookup_bo_identity(0u, 0x80001000ULL, &id2, &off2, &gen2));
    assert(id1 == shared_bo_id && id2 == shared_bo_id);
    assert(off1 == 0x1000ULL && off2 == 0x1000ULL);
    assert(gen1 == 1ULL && gen2 == 1ULL);

    /* Simulate CPU/GPU rewrite to BO -> invalidates write_gen across ALL aliased VAs. */
    r.bump_bo_write_gen(shared_bo_id);
    uint64_t gen1_after = 0, gen2_after = 0;
    assert(r.lookup_bo_identity(0u, 0x40001000ULL, &id1, &off1, &gen1_after));
    assert(r.lookup_bo_identity(0u, 0x80001000ULL, &id2, &off2, &gen2_after));
    assert(gen1_after == 2ULL && gen2_after == 2ULL);

    /* VA-range write_gen bump advances only the targeted VA span. */
    r.bump_write_gen(0u, 0x40000000ULL, 4096u);
    assert(r.lookup_bo_identity(0u, 0x40001000ULL, &id1, &off1, &gen1_after));
    assert(r.lookup_bo_identity(0u, 0x80001000ULL, &id2, &off2, &gen2_after));
    assert(gen1_after == 3ULL);
    assert(gen2_after == 2ULL);

    std::printf("  [PASS] test_write_gen_and_cross_va_bo_aliasing\n");
}

static void test_desc_binding_cache_and_host_span() {
    FlatDescriptorResolver r;
    std::vector<uint8_t> host_only(12u * 1024u, 0x77);

    /* S3.5: Non-UMA host-only mapping (vk_buffer == VK_NULL_HANDLE) resolves via resolve_host_span. */
    r.map_span(2u, 0x50000000ULL, host_only.size(), host_only.data(),
               VK_NULL_HANDLE, 0ULL, 0u, 900ULL, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    void *hp = nullptr;
    size_t avail = 0u;
    assert(r.resolve_host_span(2u, 0x50000100ULL, 4096u, VULKEND_ACCESS_READ, &hp, &avail));
    assert(hp == host_only.data() + 0x100u);
    assert(avail == host_only.size() - 0x100u);

    /* S3.4: FlatDescBindingCache store, hit, AS-gen invalidation, and LRU bound. */
    FlatDescBindKey k{0x1111ULL, 900ULL, 1ULL, 0x2222ULL};
    assert(r.lookup_desc_binding(2u, k) == nullptr);

    FlatDescBindEntry ent{};
    ent.key = k;
    ent.valid_mask = 0x3u;
    ent.bdas = {0xAAA0ULL, 0xBBB0ULL};
    r.store_desc_binding(2u, ent);

    const FlatDescBindEntry *hit = r.lookup_desc_binding(2u, k);
    assert(hit != nullptr);
    assert(hit->valid_mask == 0x3u);
    assert(hit->bdas.size() == 2u && hit->bdas[1] == 0xBBB0ULL);

    /* Unmap in AS 2 bumps AS generation and invalidates cached descriptor binding. */
    r.unmap_range(2u, 0x50000000ULL, 4096u);
    assert(r.lookup_desc_binding(2u, k) == nullptr);

    /* LRU cap: insert 300 entries, verify bounded at kMaxDescBindCacheEntries (256). */
    for (uint64_t i = 0; i < 300u; ++i) {
        FlatDescBindEntry e{};
        e.key = FlatDescBindKey{i, 1ULL, 1ULL, 0ULL};
        e.valid_mask = 1u;
        r.store_desc_binding(2u, e);
    }
    const auto st = r.get_stats();
    assert(st.desc_bind_entries == FlatDescriptorResolver::kMaxDescBindCacheEntries);
    assert(st.desc_bind_hits >= 1u);
    assert(st.host_span_hits >= 1u);

    std::printf("  [PASS] test_desc_binding_cache_and_host_span\n");
}

static void test_live_relaxed_device_smoke() {
    setenv("PANTHOR_MMU_MODE", "relaxed", 1);
    setenv("VULKEND_PERSISTENT_GPU_PT", "1", 1);

    vulkend_config_t cfg{};
    cfg.gpu_arch = 10;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    if (!dev) {
        std::printf("  [SKIP] test_live_relaxed_device_smoke (no Vulkan ICD)\n");
        return;
    }

    vulkend_flat_bo_info_t bo{};
    assert(vulkend_flat_bo_alloc(dev, 64u * 1024u, &bo) == 0);
    assert(bo.bo_id != 0ULL && bo.host_ptr != nullptr);

    assert(vulkend_notify_va_map(dev, 0u, 0x60000000ULL, bo.host_ptr, bo.size_bytes,
                                 VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE) == 0);

    vulkend_relaxed_mmu_stats_t st{};
    assert(vulkend_get_relaxed_mmu_stats(dev, &st) == 0);
    assert(st.relaxed_mode_active == 1ULL);
    assert(st.gpu_pt_maps == 0ULL);
    assert(st.gpu_pt_l2_allocs == 0ULL);
    assert(st.gpu_pt_unmap_waits == 0ULL);
    assert(st.relaxed_va_maps >= 1ULL);

    assert(vulkend_notify_va_unmap(dev, 0u, 0x60000000ULL, bo.size_bytes) == 0);
    assert(vulkend_flat_bo_retire(dev, bo.bo_id) == 0);

    vulkend_device_destroy(dev);
    std::printf("  [PASS] test_live_relaxed_device_smoke (relaxed_va_maps=%llu, gpu_pt_maps=0)\n",
                static_cast<unsigned long long>(st.relaxed_va_maps));
}

static void test_scoped_tls_flat_resolver_and_zc_counters() {
    using vulkend::runtime::get_tls_flat_desc_resolver;
    using vulkend::runtime::ScopedFlatDescResolver;
    FlatDescriptorResolver r1, r2;
    assert(get_tls_flat_desc_resolver() == nullptr);
    {
        ScopedFlatDescResolver g1(&r1);
        assert(get_tls_flat_desc_resolver() == &r1);
        r1.note_surf_zc_read();
        r1.note_surf_zc_write();
        r1.note_surf_zc_write();
        {
            ScopedFlatDescResolver g2(&r2);
            assert(get_tls_flat_desc_resolver() == &r2);
            r2.note_surf_zc_read();
        }
        assert(get_tls_flat_desc_resolver() == &r1);
    }
    assert(get_tls_flat_desc_resolver() == nullptr);
    const auto st1 = r1.get_stats();
    const auto st2 = r2.get_stats();
    assert(st1.surf_zc_reads == 1ULL && st1.surf_zc_writes == 2ULL);
    assert(st2.surf_zc_reads == 1ULL && st2.surf_zc_writes == 0ULL);
    std::printf("  [PASS] test_scoped_tls_flat_resolver_and_zc_counters\n");
}

static void test_v232_lazy_uma_backfill_and_concurrent_maps() {
    using vulkend::runtime::FlatDescriptorResolver;
    FlatDescriptorResolver r;
    alignas(4096) uint8_t host_a[8192]{};
    // Map span without VkBuffer/BDA (simulating v232 lazy UMA deferral on VM_BIND).
    r.map_span(/*as_nr=*/0u, 0x80000000ULL, sizeof(host_a), host_a,
               VK_NULL_HANDLE, 0ULL, 0u, 0xAA01ULL, 0x3u, 0ULL);
    uint64_t bda = 0ULL;
    size_t bytes = 0u;
    assert(!r.lookup_contig_run(0u, 0x80000000ULL, 0x80002000ULL, 0x3u, &bda, &bytes));
    void *hp = nullptr;
    size_t avail = 0u;
    assert(r.resolve_host_span(0u, 0x80000000ULL, 4096u, 0x3u, &hp, &avail));
    assert(hp == host_a && avail == sizeof(host_a));
    // Backfill VkBuffer/BDA on first GPU BDA demand.
    const VkBuffer fake_buf = reinterpret_cast<VkBuffer>(uintptr_t{0xB00F1000ULL});
    assert(r.update_span_vk_backing(0u, 0x80000000ULL, sizeof(host_a),
                                    fake_buf, 0xF0000000ULL, 0x1000u, 0xBB02ULL, 0x1000ULL));
    assert(r.lookup_contig_run(0u, 0x80000000ULL, 0x80002000ULL, 0x3u, &bda, &bytes));
    assert(bda == 0xF0000000ULL && bytes == sizeof(host_a));

    // Concurrent VM_BIND map_span writer vs MCU lookup_contig_run reader (S4B.2 lock decoupling).
    std::thread writer([&]() {
        for (uint64_t i = 0; i < 200; ++i) {
            r.map_span(1u, 0x90000000ULL + i * 4096ULL, 4096u, host_a,
                       fake_buf, 0xE0000000ULL + i * 4096ULL, i * 4096ULL, 0xCC00ULL + i, 0x3u, 0ULL);
        }
    });
    std::thread reader([&]() {
        for (uint64_t i = 0; i < 200; ++i) {
            uint64_t ob = 0ULL;
            size_t os = 0u;
            (void)r.lookup_contig_run(1u, 0x90000000ULL + (i % 50u) * 4096ULL,
                                      0x90000000ULL + (i % 50u + 1u) * 4096ULL, 0x1u, &ob, &os);
        }
    });
    writer.join();
    reader.join();
    assert(r.lookup_contig_run(1u, 0x90000000ULL + 199ULL * 4096ULL,
                               0x90000000ULL + 200ULL * 4096ULL, 0x3u, &bda, &bytes));
    assert(bda == 0xE0000000ULL + 199ULL * 4096ULL && bytes == 4096u);
    std::printf("  [PASS] test_v232_lazy_uma_backfill_and_concurrent_maps\n");
}

static void test_v234_resolve_mapped_va_span() {
    using vulkend::runtime::FlatDescriptorResolver;
    FlatDescriptorResolver r;
    alignas(4096) uint8_t h0[8192]{};
    alignas(4096) uint8_t h1[8192]{};
    alignas(4096) uint8_t h2[4096]{};
    // Map two adjacent RW spans (even with disjoint host pointers) followed by an RO span, then a gap.
    r.map_span(/*as_nr=*/2u, 0x10000000ULL, 8192u, h0, VK_NULL_HANDLE, 0ULL, 0u, 1ULL, 0x3u, 0ULL);
    r.map_span(/*as_nr=*/2u, 0x10002000ULL, 8192u, h1, VK_NULL_HANDLE, 0ULL, 0u, 2ULL, 0x3u, 0ULL);
    r.map_span(/*as_nr=*/2u, 0x10004000ULL, 4096u, h2, VK_NULL_HANDLE, 0ULL, 0u, 3ULL, 0x1u, 0ULL);

    uint32_t perms = 0u;
    void *hp = nullptr;
    size_t span = 0u;
    // Non-exact RW match coalesces all 3 readable spans (8K + 8K + 4K = 20K).
    assert(r.resolve_mapped_va_span(2u, 0x10000000ULL, 65536u, 0x1u, false, &perms, &hp, &span));
    assert(perms == 0x3u && hp == h0 && span == 20480u);

    // Exact RW match stops at the RW->RO boundary (8K + 8K = 16K).
    assert(r.resolve_mapped_va_span(2u, 0x10000000ULL, 65536u, 0x1u, true, &perms, &hp, &span));
    assert(perms == 0x3u && hp == h0 && span == 16384u);

    // max_bytes clamping from mid-span offset.
    assert(r.resolve_mapped_va_span(2u, 0x10001000ULL, 8192u, 0x1u, false, &perms, &hp, &span));
    assert(hp == h0 + 4096u && span == 8192u);

    // Unmapped VA returns false.
    assert(!r.resolve_mapped_va_span(2u, 0x10005000ULL, 4096u, 0x1u, false, &perms, &hp, &span));

    // Telemetry counter increments on hits.
    assert(r.get_stats().mapped_va_span_hits == 3ULL);
    std::printf("  [PASS] test_v234_resolve_mapped_va_span\n");
}

int main() {
    std::printf("Running Sprint 3/v231 test_vulkend_flat_srdt...\n");
    test_direct_buffer_binding_and_mru();
    test_adjacent_coalescing_and_splitting();
    test_write_gen_and_cross_va_bo_aliasing();
    test_desc_binding_cache_and_host_span();
    test_scoped_tls_flat_resolver_and_zc_counters();
    test_v232_lazy_uma_backfill_and_concurrent_maps();
    test_v234_resolve_mapped_va_span();
    test_live_relaxed_device_smoke();
    std::printf("ALL test_vulkend_flat_srdt checks PASSED.\n");
    return 0;
}
