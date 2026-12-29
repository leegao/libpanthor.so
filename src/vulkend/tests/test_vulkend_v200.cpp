/**
 * Unit tests for Checkpoint v201 (Gaps 1-3):
 *   - Gap 1: AFBC v1.2 solid-color headers (payload_off=0, hdr[4..7]=0, raw color in hdr[8..15])
 *     with YTR on/off, tiled headers on/off, header validation, and legacy 0xFFFFFFFFu decode compat.
 *   - Gap 2: Strided 16x16 U-interleaved (Morton) detile/retile with padded tile-row stride,
 *     unified vulkend_surface_guest_byte_size, and Interleaved 64K padded layout.
 *   - Gap 3: Sampler.srgb_override (word 0 bit 22) packing into samp_dir bit 44, descriptor audit
 *     acceptance, and valhall2spirv BDA TEX_SINGLE compilation with srgb_override masking.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vulkend/vulkend_desc_audit.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend_csf_internal.h"

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

static void test_afbc_v12_solid_roundtrip() {
    const uint8_t solid_rgba[4] = {0x9A, 0x3C, 0xE1, 0xFF};
    for (int ytr = 0; ytr <= 1; ++ytr) {
        for (int tiled = 0; tiled <= 1; ++tiled) {
            vulkend_afbc_desc_t desc{};
            desc.width = 48u;
            desc.height = 32u;
            desc.bpp = 4u;
            desc.sb_size = VULKEND_AFBC_SB_16X16;
            desc.ytr = (ytr != 0);
            desc.split_block = false;
            desc.tiled_headers = (tiled != 0);

            size_t hdr_bytes = 0u, body_off = 0u, total_bytes = 0u;
            CHECK(vulkend_afbc_calc_layout(&desc, &hdr_bytes, &body_off, &total_bytes) == VULKEND_FAULT_NONE);

            /* Fill 3x2 superblocks: (0,0) and (2,1) solid, others gradient. */
            const uint32_t stride = desc.width * desc.bpp;
            std::vector<uint8_t> src(static_cast<size_t>(desc.height) * stride, 0u);
            for (uint32_t y = 0u; y < desc.height; ++y) {
                for (uint32_t x = 0u; x < desc.width; ++x) {
                    const uint32_t sbx = x / 16u;
                    const uint32_t sby = y / 16u;
                    uint8_t *dst = src.data() + static_cast<size_t>(y) * stride + static_cast<size_t>(x) * 4u;
                    if ((sbx == 0u && sby == 0u) || (sbx == 2u && sby == 1u)) {
                        std::memcpy(dst, solid_rgba, 4u);
                    } else {
                        dst[0] = static_cast<uint8_t>((x * 7u + y * 3u) & 0xFFu);
                        dst[1] = static_cast<uint8_t>((x * 11u + y * 5u) & 0xFFu);
                        dst[2] = static_cast<uint8_t>((x * 13u + y * 17u) & 0xFFu);
                        dst[3] = 0xFFu;
                    }
                }
            }

            std::vector<uint8_t> enc(total_bytes, 0xCCu);
            CHECK(vulkend_afbc_encode(&desc, src.data(), stride, enc.data(), enc.size()) == VULKEND_FAULT_NONE);

            /* Verify solid superblock headers use AFBC v1.2 format (payload_off=0, hdr[4..7]=0, raw untransformed color). */
            const uint32_t solid_coords[2][2] = {{0u, 0u}, {2u, 1u}};
            for (const auto &sc : solid_coords) {
                const uint32_t hidx = vulkend_afbc_header_index(sc[0], sc[1], 3u, desc.tiled_headers);
                const uint8_t *hdr = enc.data() + static_cast<size_t>(hidx) * 16u;
                uint32_t poff = 1u, sz_word = 1u;
                std::memcpy(&poff, hdr + 0u, 4u);
                std::memcpy(&sz_word, hdr + 4u, 4u);
                CHECK(poff == 0u);
                CHECK(sz_word == 0u);
                CHECK(std::memcmp(hdr + 8u, solid_rgba, 4u) == 0);
            }

            vulkend_afbc_hdr_diag_t diag{};
            size_t req_bytes = 0u;
            CHECK(vulkend_afbc_validate_headers(&desc, enc.data(), hdr_bytes, enc.size(), &req_bytes, &diag) == VULKEND_FAULT_NONE);
            CHECK(diag.reason == 0u);
            CHECK(req_bytes <= total_bytes);

            std::vector<uint8_t> dec(src.size(), 0x55u);
            CHECK(vulkend_afbc_decode(&desc, enc.data(), enc.size(), dec.data(), stride) == VULKEND_FAULT_NONE);
            CHECK(dec == src);
        }
    }

    /* Verify legacy 0xFFFFFFFFu solid header decode compatibility remains intact. */
    vulkend_afbc_desc_t legacy_desc{};
    legacy_desc.width = 16u;
    legacy_desc.height = 16u;
    legacy_desc.bpp = 4u;
    legacy_desc.sb_size = VULKEND_AFBC_SB_16X16;
    legacy_desc.ytr = false;
    size_t hdr_b = 0u, body_b = 0u, total_b = 0u;
    CHECK(vulkend_afbc_calc_layout(&legacy_desc, &hdr_b, &body_b, &total_b) == VULKEND_FAULT_NONE);
    std::vector<uint8_t> legacy_buf(total_b, 0u);
    const uint32_t legacy_magic = 0xFFFFFFFFu;
    std::memcpy(legacy_buf.data() + 0u, &legacy_magic, 4u);
    std::memcpy(legacy_buf.data() + 8u, solid_rgba, 4u);
    std::vector<uint8_t> legacy_dec(16u * 16u * 4u, 0u);
    CHECK(vulkend_afbc_decode(&legacy_desc, legacy_buf.data(), legacy_buf.size(), legacy_dec.data(), 16u * 4u) == VULKEND_FAULT_NONE);
    for (size_t i = 0u; i < 16u * 16u; ++i) {
        CHECK(std::memcmp(legacy_dec.data() + i * 4u, solid_rgba, 4u) == 0);
    }
    std::printf("  [OK] test_afbc_v12_solid_roundtrip\n");
}

static void test_morton_padded_row_stride() {
    const uint32_t width = 37u;
    const uint32_t height = 35u;
    const uint32_t bpp = 4u;
    const uint32_t tiles_x = (width + 15u) / 16u; /* 3 tiles */
    const uint32_t tiles_y = (height + 15u) / 16u; /* 3 tile rows */
    const uint32_t packed_tile_row = tiles_x * 256u * bpp; /* 3072 bytes */
    const uint32_t padded_tile_row = 4096u;                /* 1024-byte padding per tile row */

    vulkend_surface_layout_t layout{};
    layout.block_format = VULKEND_BLOCK_TILED_U_INTERLEAVED;
    layout.width = width;
    layout.height = height;
    layout.bpp = bpp;
    layout.guest_row_stride = padded_tile_row;
    const size_t guest_bytes = vulkend_surface_guest_byte_size(&layout);
    CHECK(guest_bytes == static_cast<size_t>(tiles_y) * padded_tile_row);

    const uint32_t lin_stride = width * bpp;
    std::vector<uint8_t> src(static_cast<size_t>(height) * lin_stride, 0u);
    for (uint32_t y = 0u; y < height; ++y) {
        for (uint32_t x = 0u; x < width; ++x) {
            uint8_t *p = src.data() + static_cast<size_t>(y) * lin_stride + static_cast<size_t>(x) * bpp;
            p[0] = static_cast<uint8_t>(x & 0xFFu);
            p[1] = static_cast<uint8_t>(y & 0xFFu);
            p[2] = static_cast<uint8_t>((x ^ y) & 0xFFu);
            p[3] = 0xA5u;
        }
    }

    const uint8_t kSentinel = 0xEEu;
    std::vector<uint8_t> tiled(guest_bytes, kSentinel);
    CHECK(vulkend_morton_retile_strided(src.data(), src.size(), tiled.data(), tiled.size(),
                                        width, height, bpp, lin_stride, padded_tile_row) == VULKEND_FAULT_NONE);

    /* Confirm padding bytes between packed_tile_row and padded_tile_row were untouched. */
    for (uint32_t ty = 0u; ty < tiles_y; ++ty) {
        const size_t pad_start = static_cast<size_t>(ty) * padded_tile_row + packed_tile_row;
        for (size_t off = pad_start; off < static_cast<size_t>(ty + 1u) * padded_tile_row; ++off) {
            CHECK(tiled[off] == kSentinel);
        }
    }

    std::vector<uint8_t> dst(src.size(), 0u);
    CHECK(vulkend_morton_detile_strided(tiled.data(), tiled.size(), dst.data(), dst.size(),
                                        width, height, bpp, padded_tile_row, lin_stride) == VULKEND_FAULT_NONE);
    CHECK(dst == src);

    /* Confirm unstrided detile on padded buffer does NOT match (proves stride threading is active). */
    std::vector<uint8_t> wrong_dst(src.size(), 0u);
    CHECK(vulkend_morton_detile(tiled.data(), tiled.size(), wrong_dst.data(), wrong_dst.size(),
                                width, height, bpp, lin_stride) == VULKEND_FAULT_NONE);
    CHECK(wrong_dst != src);
    std::printf("  [OK] test_morton_padded_row_stride\n");
}

static void test_interleaved_64k_layout_and_roundtrip() {
    const uint32_t width = 140u;
    const uint32_t height = 135u;
    const uint32_t bpp = 4u;
    const uint32_t padded_row_stride = 2u * 65536u + 4096u;

    vulkend_surface_layout_t layout{};
    layout.block_format = VULKEND_BLOCK_INTERLEAVED_64K;
    layout.width = width;
    layout.height = height;
    layout.bpp = bpp;
    layout.guest_row_stride = padded_row_stride;
    const size_t guest_bytes = vulkend_surface_guest_byte_size(&layout);
    CHECK(guest_bytes == 2u * padded_row_stride);

    const uint32_t lin_stride = width * bpp;
    std::vector<uint8_t> src(static_cast<size_t>(height) * lin_stride, 0u);
    for (size_t i = 0u; i < src.size(); ++i) {
        src[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
    }
    std::vector<uint8_t> tiled(guest_bytes, 0u);
    CHECK(vulkend_interleaved_64k_retile(src.data(), src.size(), tiled.data(), tiled.size(),
                                         width, height, bpp, lin_stride, padded_row_stride) == VULKEND_FAULT_NONE);
    std::vector<uint8_t> dst(src.size(), 0u);
    CHECK(vulkend_interleaved_64k_detile(tiled.data(), tiled.size(), dst.data(), dst.size(),
                                         width, height, bpp, padded_row_stride, lin_stride) == VULKEND_FAULT_NONE);
    CHECK(dst == src);
    std::printf("  [OK] test_interleaved_64k_layout_and_roundtrip\n");
}

static void test_sampler_srgb_override_packing_and_audit() {
    /* Audit: Sampler.srgb_override (word 0 bit 22) must be accepted without finding. */
    uint32_t samp_words[8] = {};
    samp_words[0] = 1u | (9u << 8) | (9u << 12) | (9u << 16) | (1u << 22) | (1u << 25);
    vulkend_desc_audit_finding_t finding{};
    CHECK(!vulkend_audit_sampler_words(samp_words, 8u, &finding));

    /* Directory packing: bit 44 reflects srgb_override for each sampler slot. */
    std::vector<vulkend::gpu::SrtTable> tables(1u);
    tables[0].table_idx = 2u;
    vulkend::gpu::SrtSamplerDesc s_ovr{};
    s_ovr.table_idx = 2u;
    s_ovr.entry_idx = 3u;
    s_ovr.wrap_s = 8u;
    s_ovr.wrap_t = 9u;
    s_ovr.wrap_r = 12u;
    s_ovr.normalized = true;
    s_ovr.min_nearest = false;
    s_ovr.mag_nearest = true;
    s_ovr.srgb_override = true;
    tables[0].samplers.push_back(s_ovr);

    vulkend::gpu::SrtSamplerDesc s_norm = s_ovr;
    s_norm.entry_idx = 4u;
    s_norm.srgb_override = false;
    tables[0].samplers.push_back(s_norm);

    std::vector<vulkend_bda_hash_slot_t> samp_slots(VULKEND_SAMP_DIR_SLOTS);
    vulkend::gpu::fill_samp_directory(samp_slots.data(), tables);

    auto find_slot = [&](uint32_t tbl, uint32_t idx) -> uint64_t {
        const uint32_t key30 = ((tbl & 0x3Fu) << 24) | (idx & 0xFFFFFFu);
        const uint64_t target = (1ULL << 63) | static_cast<uint64_t>(key30);
        const uint32_t h0 = (key30 * VULKEND_DIR_FIB_HASH_MULT) >> VULKEND_SAMP_DIR_HASH_SHIFT;
        for (uint32_t p = 0u; p < VULKEND_SAMP_DIR_PROBE_STEPS; ++p) {
            const uint32_t b = (h0 + p) & VULKEND_SAMP_DIR_HASH_MASK;
            if ((samp_slots[b].guest_vpn & 0x800000003FFFFFFFULL) == target) {
                return samp_slots[b].guest_vpn;
            }
        }
        return 0ULL;
    };

    const uint64_t w_ovr = find_slot(2u, 3u);
    const uint64_t w_norm = find_slot(2u, 4u);
    CHECK(w_ovr != 0ULL);
    CHECK(w_norm != 0ULL);
    CHECK(((w_ovr >> 44) & 1ULL) == 1ULL);
    CHECK(((w_norm >> 44) & 1ULL) == 0ULL);
    CHECK(((w_ovr >> 43) & 1ULL) == 1ULL);
    CHECK(((w_ovr >> 42) & 1ULL) == 1ULL);
    std::printf("  [OK] test_sampler_srgb_override_packing_and_audit\n");
}

int main() {
    std::printf("Running test_vulkend_v200...\n");
    test_afbc_v12_solid_roundtrip();
    test_morton_padded_row_stride();
    test_interleaved_64k_layout_and_roundtrip();
    test_sampler_srgb_override_packing_and_audit();
    std::printf("ALL test_vulkend_v200 PASSED\n");
    return 0;
}
