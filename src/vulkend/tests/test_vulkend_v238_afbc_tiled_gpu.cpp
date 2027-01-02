/**
 * Unit tests for Checkpoint v238 (Sprint 2 — GPU Compute AFBC_TILED+YTR Codec & BO-Bounds Clamp):
 *   1. S2.1 GPU kSpvAfbc16x16Decode vs CPU vulkend_afbc_decode bit-exactness on 160x144 (10x9
 *      superblocks, crossing the 8x8 tiled-header boundary in both X and Y) with solid 0xFFFFFFFF
 *      (including non-zero colors to test YTR inverse on solid), zero 0x0, and raw uncompressed
 *      superblocks across:
 *        - 4bpp, tiled_headers=true, ytr=false
 *        - 4bpp, tiled_headers=true, ytr=true
 *        - 4bpp, tiled_headers=false, ytr=true
 *        - 8bpp, tiled_headers=true, ytr=false
 *   2. S2.2 GPU kSpvAfbc16x16Encode -> CPU vulkend_afbc_decode bit-exact round-trip on 160x144
 *      across 4bpp tiled (YTR=false/true), 8bpp tiled, and explicit non-default body_offset.
 *      Also verifies VULKEND_GPU_AFBC_ENCODE=1 override on Lavapipe.
 *   3. S2.3 BO-bounds overlap clamp in collect_dirty_resident_overlapping_locked():
 *      - Adjacent disjoint BOs (bo_id 101 vs 102) where padded AFBC estimate spills across BO
 *        boundary -> 0 false overlaps, bo_clamp_overlap_skips >= 1.
 *      - Intra-BO overlap within bo_id 101 -> still detected and returned.
 */

#include "vulkend/vulkend.h"
#include "vulkend_runtime_internal.h"
#include "vulkend_tile_shaders.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_mem.h"
#include "panthor_mmu_mode.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct FlatMemCtx {
    std::vector<uint8_t> ram;
    uint64_t base_va = 0x10000000ULL;
};

bool mock_translate(void *ctx, uint32_t as_nr, uint64_t vpn,
                    vulkend_page_info_t *out_page) {
    (void)as_nr;
    auto *m = static_cast<FlatMemCtx *>(ctx);
    const uint64_t guest_va = vpn << 12;
    if (!m || guest_va < m->base_va) return false;
    const uint64_t off = (guest_va - m->base_va) & ~0xFFFULL;
    if (off + 4096ULL > m->ram.size()) return false;
    out_page->host_ptr = m->ram.data() + off;
    out_page->phys_addr = m->base_va + off;
    out_page->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out_page->valid = true;
    return true;
}

static inline uint32_t ytr_forward_rgba8(uint32_t rgba) {
    const uint32_t r = rgba & 0xFFu;
    const uint32_t g = (rgba >> 8u) & 0xFFu;
    const uint32_t b = (rgba >> 16u) & 0xFFu;
    const uint32_t a = (rgba >> 24u) & 0xFFu;
    const uint32_t dr = (r - g) & 0xFFu;
    const uint32_t db = (b - g) & 0xFFu;
    return g | (dr << 8u) | (db << 16u) | (a << 24u);
}

/* Build a synthetic AFBC v1.2+ buffer with a mix of solid (0xFFFFFFFF), zero (0x0),
 * and uncompressed raw 4x4 subblocks, using tiled or linear header indexing and optional YTR. */
static std::vector<uint8_t> build_synthetic_afbc(uint32_t width, uint32_t height,
                                                 uint32_t bpp, bool tiled_headers,
                                                 bool ytr, uint32_t custom_body_off = 0u) {
    const uint32_t sb_cols = (width + 15u) / 16u;
    const uint32_t sb_rows = (height + 15u) / 16u;
    const uint32_t header_sb_cols = tiled_headers ? ((sb_cols + 7u) & ~7u) : sb_cols;
    const uint32_t header_sb_rows = tiled_headers ? ((sb_rows + 7u) & ~7u) : sb_rows;
    const uint32_t hdr_align = tiled_headers ? 4096u : 64u;
    const uint32_t hdr_bytes = (header_sb_cols * header_sb_rows * 16u + hdr_align - 1u) & ~(hdr_align - 1u);
    const uint32_t body_off = (custom_body_off >= hdr_bytes) ? custom_body_off : hdr_bytes;
    const uint32_t raw_sb_bytes = 256u * bpp;

    std::vector<uint8_t> buf(body_off + sb_cols * sb_rows * raw_sb_bytes, 0u);
    uint32_t cursor = body_off;

    for (uint32_t sby = 0; sby < sb_rows; ++sby) {
        for (uint32_t sbx = 0; sbx < sb_cols; ++sbx) {
            const uint32_t hi = vulkend_afbc_header_index(sbx, sby, sb_cols, tiled_headers);
            uint8_t *hdr = buf.data() + static_cast<size_t>(hi) * 16u;
            const uint32_t mode = (sbx * 7u + sby * 13u) % 4u;

            if (mode == 0u) {
                /* Zero superblock: all header words 0. */
                std::memset(hdr, 0, 16u);
            } else if (mode == 1u && bpp == 4u) {
                /* Solid color superblock: w0 = 0xFFFFFFFF, w2 = color (in YTR space if ytr). */
                const uint32_t w0 = 0xFFFFFFFFu;
                const uint32_t w1 = 0u;
                const uint32_t raw_rgba =
                    ((sbx * 29u + 17u) & 0xFFu) |
                    (((sby * 43u + 55u) & 0xFFu) << 8u) |
                    ((((sbx + sby) * 61u + 99u) & 0xFFu) << 16u) |
                    (0xE0u << 24u);
                const uint32_t w2 = ytr ? ytr_forward_rgba8(raw_rgba) : raw_rgba;
                const uint32_t w3 = 0u;
                std::memcpy(hdr + 0, &w0, 4);
                std::memcpy(hdr + 4, &w1, 4);
                std::memcpy(hdr + 8, &w2, 4);
                std::memcpy(hdr + 12, &w3, 4);
            } else {
                /* Uncompressed raw superblock: all 16 subblocks have sz_code = 1. */
                const uint32_t w0 = cursor;
                const uint32_t w1 = 0x41041041u;
                const uint32_t w2 = 0x10410410u;
                const uint32_t w3 = 0x04104104u;
                std::memcpy(hdr + 0, &w0, 4);
                std::memcpy(hdr + 4, &w1, 4);
                std::memcpy(hdr + 8, &w2, 4);
                std::memcpy(hdr + 12, &w3, 4);

                /* Fill 16 subblocks in AFBC 4x4 subblock order (sb_idx = (sy/4)*4 + (sx/4)). */
                for (uint32_t sub = 0; sub < 16u; ++sub) {
                    const uint32_t sub_x = (sub & 3u) * 4u;
                    const uint32_t sub_y = (sub >> 2u) * 4u;
                    for (uint32_t ly = 0; ly < 4u; ++ly) {
                        for (uint32_t lx = 0; lx < 4u; ++lx) {
                            const uint32_t px = sbx * 16u + sub_x + lx;
                            const uint32_t py = sby * 16u + sub_y + ly;
                            const uint32_t off = cursor + (sub * 16u + ly * 4u + lx) * bpp;
                            if (bpp == 4u) {
                                const uint32_t rgba =
                                    ((px * 3u + py * 5u) & 0xFFu) |
                                    (((px * 7u + py * 11u) & 0xFFu) << 8u) |
                                    (((px * 13u + py * 17u) & 0xFFu) << 16u) |
                                    (((px + py * 2u + 0x80u) & 0xFFu) << 24u);
                                const uint32_t enc = ytr ? ytr_forward_rgba8(rgba) : rgba;
                                std::memcpy(buf.data() + off, &enc, 4u);
                            } else {
                                const uint32_t lo = ((px * 19u + py * 23u) & 0xFFFFu) |
                                                    (((px * 29u + py * 31u) & 0xFFFFu) << 16u);
                                const uint32_t hi = ((px * 37u + py * 41u) & 0xFFFFu) |
                                                    (0x3C00u << 16u);
                                std::memcpy(buf.data() + off, &lo, 4u);
                                std::memcpy(buf.data() + off + 4u, &hi, 4u);
                            }
                        }
                    }
                }
                cursor += raw_sb_bytes;
            }
        }
    }
    return buf;
}

}  // namespace

namespace vulkend::rt {

struct VulkanRuntimeTestPeer {
    static void run_gpu_afbc_op(VulkanRuntime &rt, bool is_encode,
                                const std::vector<uint8_t> &src_bytes,
                                std::vector<uint8_t> &dst_bytes,
                                uint32_t width, uint32_t height, uint32_t bpp,
                                uint32_t linear_row_stride, uint32_t body_offset,
                                uint32_t flags) {
        std::lock_guard<std::mutex> lk(rt.exec_mu_);
        vulkend_stats_t stats{};
        ArenaAllocation src_alloc{}, dst_alloc{};
        assert(rt.arena_alloc(src_bytes.size(), 256u, &src_alloc, &stats));
        assert(rt.arena_alloc(dst_bytes.size(), 256u, &dst_alloc, &stats));
        std::memcpy(src_alloc.cpu_ptr, src_bytes.data(), src_bytes.size());
        std::memset(dst_alloc.cpu_ptr, 0, dst_bytes.size());

        assert(rt.ensure_batch_open_locked());
        VkCommandBuffer cmd = rt.batch_.cmd;
        assert(cmd != VK_NULL_HANDLE);
        const bool ok = rt.dispatch_gpu_afbc_op_locked(
            cmd, is_encode,
            src_alloc.buffer, src_alloc.offset, src_bytes.size(),
            dst_alloc.buffer, dst_alloc.offset, dst_bytes.size(),
            width, height, bpp, linear_row_stride, body_offset, flags, &stats);
        assert(ok);
        rt.emit_host_read_barrier_locked(cmd);
        const bool sub_ok = rt.flush_batch_locked(&stats, /*flush_surfaces=*/false, /*wait_gpu=*/true);
        assert(sub_ok);

        std::memcpy(dst_bytes.data(), dst_alloc.cpu_ptr, dst_bytes.size());
    }

    static void run_all_v238_tests() {
        /* Force VULKEND_GPU_AFBC_ENCODE=1 so we also verify the env override on Lavapipe. */
        setenv("VULKEND_GPU_AFBC_ENCODE", "1", 1);

        FlatMemCtx mctx{};
        mctx.ram.resize(4u * 1024u * 1024u, 0u);
        vulkend_mem_ops_t mops{};
        mops.lookup_page = mock_translate;
        struct vulkend_mem *mem = vulkend_mem_create(&mops, &mctx);
        assert(mem != nullptr);

        vulkend_config_t cfg{};
        cfg.host_icd_path = std::getenv("VULKEND_HOST_ICD");
        if (!cfg.host_icd_path || !cfg.host_icd_path[0]) {
            cfg.host_icd_path = "/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so";
        }

        {
            VulkanRuntime rt;
            if (!rt.init(&cfg, mem)) {
                std::printf("[SKIP] test_vulkend_v238_afbc_tiled_gpu (no host Vulkan ICD)\n");
                vulkend_mem_destroy(mem);
                return;
            }
            assert(rt.env_.gpu_afbc_encode == true);

            /* --- Test 1: S2.1 GPU AFBC_TILED + YTR Decode vs CPU oracle --- */
            struct DecCase {
                uint32_t width;
                uint32_t height;
                uint32_t bpp;
                bool tiled_headers;
                bool ytr;
                const char *label;
            };
            const DecCase dec_cases[] = {
                {160u, 144u, 4u, true,  false, "160x144 4bpp AFBC_TILED ytr=0"},
                {160u, 144u, 4u, true,  true,  "160x144 4bpp AFBC_TILED ytr=1"},
                {160u, 144u, 4u, false, true,  "160x144 4bpp AFBC_LINEAR ytr=1"},
                {160u, 144u, 8u, true,  false, "160x144 8bpp AFBC_TILED ytr=0"},
            };

            for (const auto &tc : dec_cases) {
                std::vector<uint8_t> afbc = build_synthetic_afbc(
                    tc.width, tc.height, tc.bpp, tc.tiled_headers, tc.ytr);
                const uint32_t row_stride = tc.width * tc.bpp;
                std::vector<uint8_t> cpu_linear(static_cast<size_t>(row_stride) * tc.height, 0xCCu);
                std::vector<uint8_t> gpu_linear(static_cast<size_t>(row_stride) * tc.height, 0xDDu);

                vulkend_afbc_desc_t desc{};
                desc.width = tc.width;
                desc.height = tc.height;
                desc.bpp = tc.bpp;
                desc.ytr = tc.ytr;
                desc.tiled_headers = tc.tiled_headers;
                const vulkend_fault_kind_t fk = vulkend_afbc_decode(
                    &desc, afbc.data(), afbc.size(), cpu_linear.data(), row_stride);
                assert(fk == VULKEND_FAULT_NONE);

                const uint32_t flags =
                    (tc.tiled_headers ? kAfbcFlagTiledHeaders : 0u) |
                    (tc.ytr ? kAfbcFlagYtr : 0u);
                run_gpu_afbc_op(rt, /*is_encode=*/false, afbc, gpu_linear,
                                tc.width, tc.height, tc.bpp, row_stride, 0u, flags);

                if (cpu_linear != gpu_linear) {
                    for (size_t i = 0; i < cpu_linear.size(); ++i) {
                        if (cpu_linear[i] != gpu_linear[i]) {
                            std::fprintf(stderr,
                                         "FAIL decode [%s] at byte %zu: cpu=0x%02x gpu=0x%02x\n",
                                         tc.label, i, cpu_linear[i], gpu_linear[i]);
                            break;
                        }
                    }
                    assert(false);
                }
                std::printf("  [PASS] S2.1 GPU AFBC decode bit-exact: %s\n", tc.label);
            }

            /* --- Test 2: S2.2 GPU AFBC_TILED + YTR Encode -> CPU decode round-trip --- */
            struct EncCase {
                uint32_t width;
                uint32_t height;
                uint32_t bpp;
                bool tiled_headers;
                bool ytr;
                uint32_t explicit_body_off;
                const char *label;
            };
            const EncCase enc_cases[] = {
                {160u, 144u, 4u, true,  false, 0u,     "160x144 4bpp AFBC_TILED ytr=0"},
                {160u, 144u, 4u, true,  true,  0u,     "160x144 4bpp AFBC_TILED ytr=1"},
                {160u, 144u, 8u, true,  false, 0u,     "160x144 8bpp AFBC_TILED ytr=0"},
                {160u, 144u, 4u, true,  true,  16384u, "160x144 4bpp AFBC_TILED ytr=1 body_off=16384"},
            };

            for (const auto &tc : enc_cases) {
                const uint32_t row_stride = tc.width * tc.bpp;
                std::vector<uint8_t> src_linear(static_cast<size_t>(row_stride) * tc.height, 0u);
                for (uint32_t y = 0; y < tc.height; ++y) {
                    for (uint32_t x = 0; x < tc.width; ++x) {
                        const size_t off = static_cast<size_t>(y) * row_stride + static_cast<size_t>(x) * tc.bpp;
                        if (tc.bpp == 4u) {
                            /* Make superblock (0,0) solid constant and others varying. */
                            uint32_t px = (x < 16u && y < 16u)
                                              ? 0xFF336699u
                                              : (((x * 5u + y * 9u) & 0xFFu) |
                                                 (((x * 13u + y * 3u) & 0xFFu) << 8u) |
                                                 (((x * 7u + y * 15u) & 0xFFu) << 16u) |
                                                 (0xF0u << 24u));
                            std::memcpy(src_linear.data() + off, &px, 4u);
                        } else {
                            uint32_t lo = ((x * 11u + y * 17u) & 0xFFFFu) |
                                          (((x * 23u + y * 29u) & 0xFFFFu) << 16u);
                            uint32_t hi = ((x * 31u + y * 37u) & 0xFFFFu) | (0x3C00u << 16u);
                            std::memcpy(src_linear.data() + off, &lo, 4u);
                            std::memcpy(src_linear.data() + off + 4u, &hi, 4u);
                        }
                    }
                }

                const uint32_t sb_cols = (tc.width + 15u) / 16u;
                const uint32_t sb_rows = (tc.height + 15u) / 16u;
                const uint32_t header_sb_cols = tc.tiled_headers ? ((sb_cols + 7u) & ~7u) : sb_cols;
                const uint32_t header_sb_rows = tc.tiled_headers ? ((sb_rows + 7u) & ~7u) : sb_rows;
                const uint32_t hdr_align = tc.tiled_headers ? 4096u : 64u;
                const uint32_t default_hdr_b =
                    (header_sb_cols * header_sb_rows * 16u + hdr_align - 1u) & ~(hdr_align - 1u);
                const uint32_t body_off =
                    (tc.explicit_body_off >= default_hdr_b) ? tc.explicit_body_off : default_hdr_b;
                const size_t total_afbc =
                    static_cast<size_t>(body_off) + static_cast<size_t>(sb_cols) * sb_rows * 256u * tc.bpp;

                std::vector<uint8_t> gpu_afbc(total_afbc, 0u);
                const uint32_t flags =
                    (tc.tiled_headers ? kAfbcFlagTiledHeaders : 0u) |
                    (tc.ytr ? kAfbcFlagYtr : 0u);
                run_gpu_afbc_op(rt, /*is_encode=*/true, src_linear, gpu_afbc,
                                tc.width, tc.height, tc.bpp, row_stride, body_off, flags);

                std::vector<uint8_t> roundtrip(src_linear.size(), 0xAAu);
                vulkend_afbc_desc_t desc{};
                desc.width = tc.width;
                desc.height = tc.height;
                desc.bpp = tc.bpp;
                desc.ytr = tc.ytr;
                desc.tiled_headers = tc.tiled_headers;
                const vulkend_fault_kind_t fk = vulkend_afbc_decode(
                    &desc, gpu_afbc.data(), gpu_afbc.size(), roundtrip.data(), row_stride);
                assert(fk == VULKEND_FAULT_NONE);

                if (roundtrip != src_linear) {
                    for (size_t i = 0; i < src_linear.size(); ++i) {
                        if (roundtrip[i] != src_linear[i]) {
                            std::fprintf(stderr,
                                         "FAIL encode round-trip [%s] at byte %zu: orig=0x%02x dec=0x%02x\n",
                                         tc.label, i, src_linear[i], roundtrip[i]);
                            break;
                        }
                    }
                    assert(false);
                }
                std::printf("  [PASS] S2.2 GPU AFBC encode -> CPU decode round-trip: %s\n", tc.label);
            }

            /* --- Test 3: S2.3 BO-bounds overlap clamp in collect_dirty_resident_overlapping_locked --- */
            {
                std::lock_guard<std::mutex> lk(rt.exec_mu_);
                panthor_set_mmu_mode_for_test(PANTHOR_MMU_MODE_RELAXED);
                const uint64_t bo1_va = mctx.base_va + 0x100000ULL;
                const uint64_t bo2_va = mctx.base_va + 0x120000ULL;
                const size_t bo_len = 0x20000u; /* 128 KiB each */
                const VkBuffer fake_buf1 = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0x2001u));
                const VkBuffer fake_buf2 = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0x2002u));
                rt.flat_desc_resolver_.map_span(0u, bo1_va, bo_len, mctx.ram.data() + 0x100000u,
                                       fake_buf1, 0x90000000ULL, 0u, /*bo_id=*/101ULL,
                                       VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, 0ULL);
                rt.flat_desc_resolver_.map_span(0u, bo2_va, bo_len, mctx.ram.data() + 0x120000u,
                                       fake_buf2, 0x90020000ULL, 0u, /*bo_id=*/102ULL,
                                       VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, 0ULL);

                /* Insert a dirty AFBC resident surface in BO 101 whose padded uncompressed estimate
                 * (e.g. 256x256x8bpp = 512 KiB) spills well past bo2_va (0x120000). */
                ResidentSurfaceKey k{};
                k.as_nr = 0u;
                k.guest_va = bo1_va;
                k.width = 256u;
                k.height = 256u;
                k.depth = 1u;
                k.mip_levels = 1u;
                k.array_layers = 1u;
                k.view_type = VK_IMAGE_VIEW_TYPE_2D;
                k.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
                k.vk_format = VK_FORMAT_R16G16B16A16_SFLOAT;
                k.block_format = static_cast<uint32_t>(VULKEND_BLOCK_AFBC_TILED);
                k.samples = VK_SAMPLE_COUNT_1_BIT;

                vulkend_afbc_desc_t afbc{};
                afbc.width = 256u;
                afbc.height = 256u;
                afbc.bpp = 8u;
                afbc.tiled_headers = true;

                ResidentSurfaceEntry *re = rt.acquire_resident_surface_locked(k, 8u, 0u, afbc);
                assert(re != nullptr);
                re->dirty_on_gpu = true;
                re->flat_bo_id = 101ULL;

                const uint64_t skips_before = rt.prof_totals_.bo_clamp_overlap_skips;

                /* Query BO 102: VA range would overlap padded AFBC estimate, but distinct BOs must skip. */
                std::vector<ResidentSurfaceKey> hits;
                rt.collect_dirty_resident_overlapping_locked(0u, bo2_va, bo_len, &hits);
                assert(hits.empty());
                assert(rt.prof_totals_.bo_clamp_overlap_skips >= skips_before + 1u);

                /* Query intra-BO 101: must still detect overlap! */
                hits.clear();
                rt.collect_dirty_resident_overlapping_locked(0u, bo1_va + 0x10000u, 0x10000u, &hits);
                assert(hits.size() == 1u);
                assert(hits[0].guest_va == bo1_va);

                /* Test 3b: Same-BO PanVK AFBC_TILED slab sub-allocation (1920x1080x8bpp):
                 * safe_cap = align4k(120*68*16) + 120*68*256*8 = 0x1010000 vs padded 0x1012000.
                 * Adjacent image at +0x1010000 inside the SAME slab BO must NOT false-overlap. */
                {
                    const uint64_t slab_va = 0x20000000ULL;
                    const size_t slab_len = 0x04000000u; /* 64 MiB slab BO */
                    rt.flat_desc_resolver_.map_span(0u, slab_va, slab_len, mctx.ram.data(),
                                                    fake_buf1, 0xA0000000ULL, 0u, /*bo_id=*/201ULL,
                                                    VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, 0ULL);
                    ResidentSurfaceKey sk{};
                    sk.as_nr = 0u;
                    sk.guest_va = slab_va;
                    sk.width = 1920u;
                    sk.height = 1080u;
                    sk.depth = 1u;
                    sk.mip_levels = 1u;
                    sk.array_layers = 1u;
                    sk.view_type = VK_IMAGE_VIEW_TYPE_2D;
                    sk.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
                    sk.vk_format = VK_FORMAT_R16G16B16A16_SFLOAT;
                    sk.block_format = static_cast<uint32_t>(VULKEND_BLOCK_AFBC_TILED);
                    sk.samples = VK_SAMPLE_COUNT_1_BIT;
                    vulkend_afbc_desc_t safbc{};
                    safbc.width = 1920u;
                    safbc.height = 1080u;
                    safbc.bpp = 8u;
                    safbc.sb_size = VULKEND_AFBC_SB_16X16;
                    safbc.tiled_headers = true;
                    ResidentSurfaceEntry *sre = rt.acquire_resident_surface_locked(sk, 8u, 0u, safbc);
                    assert(sre != nullptr);
                    sre->dirty_on_gpu = true;
                    sre->flat_bo_id = 201ULL;

                    const uint64_t sk_before = rt.prof_totals_.bo_clamp_overlap_skips;
                    hits.clear();
                    rt.collect_dirty_resident_overlapping_locked(0u, slab_va + 0x01010000ULL, 0x01010000u, &hits);
                    assert(hits.empty());
                    assert(rt.prof_totals_.bo_clamp_overlap_skips >= sk_before + 1u);
                }

                std::printf("  [PASS] S2.3 BO-bounds overlap clamp (skips=%llu, intra-BO preserved)\n",
                            static_cast<unsigned long long>(rt.prof_totals_.bo_clamp_overlap_skips));
            }
        }

        vulkend_mem_destroy(mem);
        std::printf("[PASS] test_vulkend_v238_afbc_tiled_gpu\n");
    }
};

}  // namespace vulkend::rt

int main() {
    vulkend::rt::VulkanRuntimeTestPeer::run_all_v238_tests();
    return 0;
}
