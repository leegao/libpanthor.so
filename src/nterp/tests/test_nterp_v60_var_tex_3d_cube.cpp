/*
 * Regression tests for Checkpoint v60 Wave-7 3D/Cube texture sampling & LEA_TEX fixes:
 *
 * 1. LEA_TEX / LD_TEX z-coordinate unpack:
 *    Valhall packs z/layer in src1[15:0] and sample/lod in src1[31:16].
 *    Previously nterp unpacked (zw >> 16), collapsing all 3D slices and cube faces
 *    into slice 0.
 *
 * 2. VAR_TEX_BUF_SINGLE (Valhall S3A) 3D varying interpolation:
 *    Reads the 3D coordinate from gfx_ctx->vary_buf at byte offset src2, writes
 *    the sampled RGBA result to sr_out = bits[45:40] with width = bit[24].
 *
 * 3. VAR_TEX_BUF_SINGLE Cube projection + 6-face Cube descriptor + AFBC per-face:
 *    Bit 9 on dim==3 (cube) must not trigger projective division; Texture Dimension==0
 *    (Cube) scales array_size by 6; AFBC sample_texel_rgba resolves per-face planes
 *    at surfaces_va + face * levels * 32.
 */

#include "nterp/nterp_gfx.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "vulkend/vulkend_mem.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace nterp;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

struct TestMem {
    static constexpr uint64_t kBase = 0x10000ULL;
    static constexpr size_t kSize = 128u * 1024u;
    std::vector<uint8_t> mem;
    TestMem() : mem(kSize, 0u) {}

    void write32(uint64_t va, uint32_t v) {
        CHECK(va >= kBase && va + 4u <= kBase + kSize);
        std::memcpy(mem.data() + (va - kBase), &v, 4u);
    }
    void write64(uint64_t va, uint64_t v) {
        CHECK(va >= kBase && va + 8u <= kBase + kSize);
        std::memcpy(mem.data() + (va - kBase), &v, 8u);
    }
    void write_bytes(uint64_t va, const void *src, size_t n) {
        CHECK(va >= kBase && va + n <= kBase + kSize);
        std::memcpy(mem.data() + (va - kBase), src, n);
    }

    static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<TestMem *>(ctx);
        uint64_t va = vpn << 12;
        if (va < kBase || va + 4096u > kBase + kSize) return false;
        out->host_ptr = self->mem.data() + (va - kBase);
        out->phys_addr = va;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        out->cache_attr = 1u;
        out->valid = true;
        return true;
    }
};

float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4u);
    return u;
}

void write_sampler_desc(TestMem &tm, uint64_t va) {
    /* Normalized coords=1, wrap=(clamp_to_edge=9), nearest min/mag. */
    uint32_t s[8] = {};
    s[0] = (9u << 8) | (9u << 12) | (9u << 16) | (1u << 25) | (1u << 27) | (1u << 28);
    for (int i = 0; i < 8; ++i) tm.write32(va + static_cast<uint64_t>(i) * 4u, s[i]);
}

void write_rgba8_unorm_tex_desc(TestMem &tm, uint64_t tex_va, uint32_t tex_dim,
                                uint32_t w, uint32_t h, uint32_t depth,
                                uint32_t array_size, uint32_t levels, uint64_t surfaces_va) {
    /* fmt22 = 0xbb000 (PanVK RGBA8_UNORM: format code 0xbb, standard RGBA swizzle). */
    uint32_t t[8] = {};
    t[0] = 2u | ((tex_dim & 7u) << 4) | (1u << 9) | (0xbb000u << 10);
    t[1] = ((w - 1u) & 0xFFFFu) | (((h - 1u) & 0xFFFFu) << 16);
    t[2] = (((levels - 1u) & 0x1Fu) << 16);
    t[4] = static_cast<uint32_t>(surfaces_va & 0xFFFFFFFFu);
    t[5] = static_cast<uint32_t>(surfaces_va >> 32);
    t[6] = (array_size - 1u) & 0xFFFFu;
    t[7] = (depth - 1u) & 0xFFFFu;
    for (int i = 0; i < 8; ++i) tm.write32(tex_va + static_cast<uint64_t>(i) * 4u, t[i]);
}

void write_generic_plane(TestMem &tm, uint64_t plane_va, uint64_t data_va,
                         uint32_t row_stride, uint32_t slice_stride, uint32_t w, uint32_t h) {
    uint32_t p[8] = {};
    p[0] = 10u | (1u << 4) | (0u << 8) | (0x20u << 24); /* Generic linear, 4 bpp */
    p[2] = static_cast<uint32_t>(data_va & 0xFFFFFFFFu);
    p[3] = static_cast<uint32_t>(data_va >> 32);
    p[4] = row_stride;
    p[6] = slice_stride;
    p[7] = ((w - 1u) & 0xFFFFu) | (((h - 1u) & 0xFFFFu) << 16);
    for (int i = 0; i < 8; ++i) tm.write32(plane_va + static_cast<uint64_t>(i) * 4u, p[i]);
}

void write_afbc_solid_plane(TestMem &tm, uint64_t plane_va, uint64_t afbc_va,
                            uint32_t w, uint32_t h, const uint8_t rgba[4]) {
    uint32_t p[8] = {};
    /* Plane type=6 (AFBC), sb_size=0 (16x16), ytr=0, tiled_hdr=0. */
    p[0] = 10u | (6u << 4);
    p[2] = static_cast<uint32_t>(afbc_va & 0xFFFFFFFFu);
    p[3] = static_cast<uint32_t>(afbc_va >> 32);
    p[7] = ((w - 1u) & 0xFFFFu) | (((h - 1u) & 0xFFFFu) << 16);
    for (int i = 0; i < 8; ++i) tm.write32(plane_va + static_cast<uint64_t>(i) * 4u, p[i]);

    /* AFBC solid-color superblock header: payload_off = 0xFFFFFFFF, solid color in bytes [8..11]. */
    uint8_t hdr[16] = {};
    uint32_t solid_tag = 0xFFFFFFFFu;
    std::memcpy(hdr, &solid_tag, 4u);
    std::memcpy(hdr + 8, rgba, 4u);
    tm.write_bytes(afbc_va, hdr, 16u);
}

void test_lea_tex_3d_z_unpack_and_var_tex_3d() {
    TestMem tm;
    vulkend_mem_ops_t ops{};
    ops.lookup_page = TestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &tm);
    CHECK(mem != nullptr);

    const uint64_t srt_va = TestMem::kBase + 0x0000ULL;
    const uint64_t tex_tbl_va = TestMem::kBase + 0x0400ULL;
    const uint64_t smp_tbl_va = TestMem::kBase + 0x0800ULL;
    const uint64_t plane_va = TestMem::kBase + 0x0C00ULL;
    const uint64_t tex_data_va = TestMem::kBase + 0x1000ULL;
    const uint64_t fau_va = TestMem::kBase + 0x4000ULL;

    /* SRT table 2 -> tex_tbl_va, table 0 -> smp_tbl_va */
    tm.write64(srt_va + 0u * 16u, smp_tbl_va);
    tm.write64(srt_va + 2u * 16u, tex_tbl_va);
    write_sampler_desc(tm, smp_tbl_va);
    /* 4x4x4 3D linear RGBA8_UNORM texture: row_stride=16, slice_stride=64. */
    write_rgba8_unorm_tex_desc(tm, tex_tbl_va, 3u /*3D*/, 4u, 4u, 4u, 1u, 1u, plane_va);
    write_generic_plane(tm, plane_va, tex_data_va, 16u, 64u, 4u, 4u);

    /* Populate slice z=0 with red, slice z=2 with blue. */
    const uint8_t red[4] = {255u, 0u, 0u, 255u};
    const uint8_t blue[4] = {0u, 0u, 255u, 255u};
    for (uint32_t y = 0; y < 4u; ++y) {
        for (uint32_t x = 0; x < 4u; ++x) {
            tm.write_bytes(tex_data_va + 0u * 64u + y * 16u + x * 4u, red, 4u);
            tm.write_bytes(tex_data_va + 2u * 64u + y * 16u + x * 4u, blue, 4u);
        }
    }

    /* 1) Verify LEA_TEX unpacks z from src1[15:0] (not src1[31:16]).
     * Real PanVK encoding: 0877842640c44241 LEA_TEX dst=r4, src0=r1(xy), src1=r2(zw), src2=r4(pkt)
     * Use pkt in FAU[0] (src2=0x80) or r3; easier: use real instruction with r1, r2, u4(0x84). */
    tm.write32(fau_va + 4u * 4u, (2u << 24) | 0u); /* tbl=2, idx=0 */
    const uint64_t lea_insns[2] = {
        0x0877842640434241ULL, /* LEA_TEX dst=r4, src0=r1(0x41), src1=r2(0x42), src2=u4(0x84) */
        0x7800c00000000000ULL,
    };
    NterpVulkendAdapter adapter{};
    adapter.invalidate_descriptor_caches();
    NterpDecodedShader lea_shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(lea_insns), sizeof(lea_insns), 11u, &lea_shader) == 0);

    NterpWarpState lea_warp{};
    lea_warp.num_lanes = 4u;
    lea_warp.active_mask = 0x1u;
    lea_warp.gpr[0][1] = (1u << 16) | 2u; /* x=2, y=1 */
    lea_warp.gpr[0][2] = (0u << 16) | 2u;
    lea_warp.gpr[0][3] = (2u << 24) | 0u; /* z=2 in [15:0], lod=0 in [31:16] */

    vulkend_dispatch_ctx_t dctx{};
    dctx.mem = mem;
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.srt_va = srt_va;
    dctx.fau_words = reinterpret_cast<const uint32_t *>(tm.mem.data() + (fau_va - TestMem::kBase));
    dctx.fau_word_count = 16u;
    dctx.wg_size[0] = 4u; dctx.wg_size[1] = 1u; dctx.wg_size[2] = 1u;
    dctx.wg_count[0] = 1u; dctx.wg_count[1] = 1u; dctx.wg_count[2] = 1u;

    NterpGfxStageCtx dummy_gfx{};
    CHECK(adapter.execute_graphics_warp(&dctx, lea_shader, lea_warp, &dummy_gfx) == 0);
    uint64_t got_va = static_cast<uint64_t>(lea_warp.gpr[0][4]) | (static_cast<uint64_t>(lea_warp.gpr[0][5]) << 32);
    uint64_t exp_va = tex_data_va + 2u * 64u + 1u * 16u + 2u * 4u;
    CHECK(got_va == exp_va);

    /* 2) Verify VAR_TEX_BUF_SINGLE 3D (real PanVK instruction 0930883021c02086) samples slice z=2 (blue). */
    /* FAU[6..7] = 64-bit compact handle: tex_tbl=2 (bits[27:22]), tex_idx=0 (bits[15:0]), smp_tbl=0, smp_idx=0 */
    uint32_t handle_lo = (2u << 27);
    tm.write32(fau_va + 6u * 4u, handle_lo);
    tm.write32(fau_va + 7u * 4u, 0u);

    const uint64_t vt3d_insns[2] = {
        0x0930883021c02086ULL, /* VAR_TEX_BUF_SINGLE.3d.f32 dst=r8..r11, src0=u6(0x86), src2=0(0xc0) */
        0x7800c00000000000ULL,
    };
    NterpDecodedShader vt3d_shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(vt3d_insns), sizeof(vt3d_insns), 11u, &vt3d_shader) == 0);

    std::vector<uint8_t> vary_buf(3u * 64u, 0u);
    float uv_z2[3] = {0.5f, 0.5f, 0.625f}; /* z = floor(0.625 * 4) = 2 */
    for (int v = 0; v < 3; ++v) {
        std::memcpy(vary_buf.data() + static_cast<size_t>(v) * 64u, uv_z2, sizeof(uv_z2));
    }
    NterpScreenVertex sv0{0.0f, 0.0f, 0.5f, 1.0f, {{0}}};
    NterpScreenVertex sv1{10.0f, 0.0f, 0.5f, 1.0f, {{0}}};
    NterpScreenVertex sv2{0.0f, 10.0f, 0.5f, 1.0f, {{0}}};
    NterpQuadContext quad{};
    quad.tri[0] = &sv0; quad.tri[1] = &sv1; quad.tri[2] = &sv2;
    quad.bary[0][0] = 1.0f; quad.bary[0][1] = 0.0f; quad.bary[0][2] = 0.0f;

    NterpGfxStageCtx gfx_ctx{};
    gfx_ctx.stage = NterpGfxStageCtx::Stage::FRAGMENT;
    gfx_ctx.quad = &quad;
    gfx_ctx.vary_buf = &vary_buf;
    gfx_ctx.vary_stride = 64u;
    gfx_ctx.tri_vidx[0] = 0u; gfx_ctx.tri_vidx[1] = 1u; gfx_ctx.tri_vidx[2] = 2u;

    NterpWarpState frag_warp{};
    frag_warp.num_lanes = 4u;
    frag_warp.active_mask = 0x1u;
    frag_warp.fau_uniforms[6] = handle_lo;
    CHECK(adapter.execute_graphics_warp(&dctx, vt3d_shader, frag_warp, &gfx_ctx) == 0);
    CHECK(std::fabs(bits_f32(frag_warp.gpr[0][8]) - 0.0f) < 1e-4f);
    CHECK(std::fabs(bits_f32(frag_warp.gpr[0][9]) - 0.0f) < 1e-4f);
    CHECK(std::fabs(bits_f32(frag_warp.gpr[0][10]) - 1.0f) < 1e-4f);
    CHECK(std::fabs(bits_f32(frag_warp.gpr[0][11]) - 1.0f) < 1e-4f);

    vulkend_mem_destroy(mem);
    std::printf("[PASS] test_lea_tex_3d_z_unpack_and_var_tex_3d\n");
}

void test_var_tex_cube_afbc_per_face() {
    TestMem tm;
    vulkend_mem_ops_t ops{};
    ops.lookup_page = TestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &tm);
    CHECK(mem != nullptr);

    const uint64_t srt_va = TestMem::kBase + 0x0000ULL;
    const uint64_t tex_tbl_va = TestMem::kBase + 0x0400ULL;
    const uint64_t smp_tbl_va = TestMem::kBase + 0x0800ULL;
    const uint64_t planes_va = TestMem::kBase + 0x0C00ULL;
    const uint64_t afbc_base_va = TestMem::kBase + 0x2000ULL;
    const uint64_t fau_va = TestMem::kBase + 0x4000ULL;

    tm.write64(srt_va + 0u * 16u, smp_tbl_va);
    tm.write64(srt_va + 2u * 16u, tex_tbl_va);
    write_sampler_desc(tm, smp_tbl_va);
    /* Cube texture (tex_dim=0), array_size=1 (6 faces), levels=2 -> face f mip 0 at planes_va + f*2*32. */
    write_rgba8_unorm_tex_desc(tm, tex_tbl_va, 0u /*Cube*/, 16u, 16u, 1u, 1u, 2u, planes_va);
    const uint8_t face_colors[6][4] = {
        {255u,   0u,   0u, 255u}, /* +X (face 0): red */
        {  0u, 255u,   0u, 255u}, /* -X (face 1): green */
        {  0u,   0u, 255u, 255u}, /* +Y (face 2): blue */
        {255u, 255u,   0u, 255u}, /* -Y (face 3): yellow */
        {  0u, 255u, 255u, 255u}, /* +Z (face 4): cyan */
        {255u,   0u, 255u, 255u}, /* -Z (face 5): magenta */
    };
    for (uint32_t f = 0; f < 6u; ++f) {
        write_afbc_solid_plane(tm, planes_va + f * 2u * 32u, afbc_base_va + f * 64u, 16u, 16u, face_colors[f]);
    }
    tm.write32(fau_va + 6u * 4u, (2u << 27));
    tm.write32(fau_va + 7u * 4u, 0u);

    /* Real PanVK VAR_TEX_BUF_SINGLE.cube encoding (note bit 9 is set!): 0930883031c02286 */
    const uint64_t vtcube_insns[2] = {
        0x0930883031c02286ULL,
        0x7800c00000000000ULL,
    };
    NterpVulkendAdapter adapter{};
    adapter.invalidate_descriptor_caches();
    NterpDecodedShader shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(vtcube_insns), sizeof(vtcube_insns), 11u, &shader) == 0);

    /* Set varying to (-1, 0, 0) -> Face -X (face 1, green). */
    std::vector<uint8_t> vary_buf(3u * 64u, 0u);
    float dir_neg_x[4] = {-1.0f, 0.0f, 0.0f, 0.0f}; /* trailing 0.0f catches accidental proj divide! */
    for (int v = 0; v < 3; ++v) {
        std::memcpy(vary_buf.data() + static_cast<size_t>(v) * 64u, dir_neg_x, sizeof(dir_neg_x));
    }
    NterpScreenVertex sv0{0.0f, 0.0f, 0.5f, 1.0f, {{0}}};
    NterpScreenVertex sv1{10.0f, 0.0f, 0.5f, 1.0f, {{0}}};
    NterpScreenVertex sv2{0.0f, 10.0f, 0.5f, 1.0f, {{0}}};
    NterpQuadContext quad{};
    quad.tri[0] = &sv0; quad.tri[1] = &sv1; quad.tri[2] = &sv2;
    quad.bary[0][0] = 1.0f; quad.bary[0][1] = 0.0f; quad.bary[0][2] = 0.0f;

    NterpGfxStageCtx gfx_ctx{};
    gfx_ctx.stage = NterpGfxStageCtx::Stage::FRAGMENT;
    gfx_ctx.quad = &quad;
    gfx_ctx.vary_buf = &vary_buf;
    gfx_ctx.vary_stride = 64u;
    gfx_ctx.tri_vidx[0] = 0u; gfx_ctx.tri_vidx[1] = 1u; gfx_ctx.tri_vidx[2] = 2u;

    vulkend_dispatch_ctx_t dctx{};
    dctx.mem = mem;
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.srt_va = srt_va;
    dctx.fau_words = reinterpret_cast<const uint32_t *>(tm.mem.data() + (fau_va - TestMem::kBase));
    dctx.fau_word_count = 16u;
    dctx.wg_size[0] = 4u; dctx.wg_size[1] = 1u; dctx.wg_size[2] = 1u;
    dctx.wg_count[0] = 1u; dctx.wg_count[1] = 1u; dctx.wg_count[2] = 1u;

    NterpWarpState warp{};
    warp.num_lanes = 4u;
    warp.active_mask = 0x1u;
    warp.fau_uniforms[6] = (2u << 27);
    CHECK(adapter.execute_graphics_warp(&dctx, shader, warp, &gfx_ctx) == 0);
    /* Expect Face -X (green): (0, 1, 0, 1) */
    CHECK(std::fabs(bits_f32(warp.gpr[0][8]) - 0.0f) < 1e-4f);
    CHECK(std::fabs(bits_f32(warp.gpr[0][9]) - 1.0f) < 1e-4f);
    CHECK(std::fabs(bits_f32(warp.gpr[0][10]) - 0.0f) < 1e-4f);
    CHECK(std::fabs(bits_f32(warp.gpr[0][11]) - 1.0f) < 1e-4f);

    /* Also verify Face +Z (face 4, cyan) for (0, 0, +1). */
    float dir_pos_z[4] = {0.0f, 0.0f, 1.0f, 0.0f};
    for (int v = 0; v < 3; ++v) {
        std::memcpy(vary_buf.data() + static_cast<size_t>(v) * 64u, dir_pos_z, sizeof(dir_pos_z));
    }
    NterpWarpState warp2{};
    warp2.num_lanes = 4u;
    warp2.active_mask = 0x1u;
    warp2.fau_uniforms[6] = (2u << 27);
    CHECK(adapter.execute_graphics_warp(&dctx, shader, warp2, &gfx_ctx) == 0);
    CHECK(std::fabs(bits_f32(warp2.gpr[0][8]) - 0.0f) < 1e-4f);
    CHECK(std::fabs(bits_f32(warp2.gpr[0][9]) - 1.0f) < 1e-4f);
    CHECK(std::fabs(bits_f32(warp2.gpr[0][10]) - 1.0f) < 1e-4f);
    CHECK(std::fabs(bits_f32(warp2.gpr[0][11]) - 1.0f) < 1e-4f);

    vulkend_mem_destroy(mem);
    std::printf("[PASS] test_var_tex_cube_afbc_per_face\n");
}

void test_lea_tex_1d_array_layer_unpack() {
    TestMem tm;
    vulkend_mem_ops_t ops{};
    ops.lookup_page = TestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &tm);
    CHECK(mem != nullptr);

    const uint64_t srt_va = TestMem::kBase + 0x0000ULL;
    const uint64_t tex_tbl_va = TestMem::kBase + 0x0400ULL;
    const uint64_t plane_va = TestMem::kBase + 0x0C00ULL;
    const uint64_t tex_data_va = TestMem::kBase + 0x1000ULL;
    const uint64_t fau_va = TestMem::kBase + 0x4000ULL;

    tm.write64(srt_va + 2u * 16u, tex_tbl_va);
    /* 1D-array texture (tex_dim=1, array_size=4, width=8, height=1, depth=1):
     * row_stride=32, slice_stride=64. */
    write_rgba8_unorm_tex_desc(tm, tex_tbl_va, 1u /*1D*/, 8u, 1u, 1u, 4u, 1u, plane_va);
    write_generic_plane(tm, plane_va, tex_data_va, 32u, 64u, 8u, 1u);

    tm.write32(fau_va + 4u * 4u, (2u << 24) | 0u);
    const uint64_t lea_insns[2] = {
        0x0877842640434241ULL, /* LEA_TEX dst=r4, src0=r1(xy), src1=r2(zw), src2=r3(pkt) */
        0x7800c00000000000ULL,
    };
    NterpVulkendAdapter adapter{};
    adapter.invalidate_descriptor_caches();
    NterpDecodedShader lea_shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(lea_insns), sizeof(lea_insns), 11u, &lea_shader) == 0);

    vulkend_dispatch_ctx_t dctx{};
    dctx.mem = mem;
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.srt_va = srt_va;
    dctx.fau_words = reinterpret_cast<const uint32_t *>(tm.mem.data() + (fau_va - TestMem::kBase));
    dctx.fau_word_count = 16u;
    dctx.wg_size[0] = 4u; dctx.wg_size[1] = 1u; dctx.wg_size[2] = 1u;
    dctx.wg_count[0] = 1u; dctx.wg_count[1] = 1u; dctx.wg_count[2] = 1u;
    NterpGfxStageCtx dummy_gfx{};

    /* Layer 0 with non-zero low-16 bits in src1 must still resolve to layer 0. */
    NterpWarpState w0{};
    w0.num_lanes = 4u;
    w0.active_mask = 0x1u;
    w0.gpr[0][1] = (0u << 16) | 3u;  /* x=3, y=0 */
    w0.gpr[0][2] = (0u << 16) | 2u;  /* array_layer=0 in [31:16], stale z=2 in [15:0] */
    w0.gpr[0][3] = (2u << 24) | 0u;
    CHECK(adapter.execute_graphics_warp(&dctx, lea_shader, w0, &dummy_gfx) == 0);
    uint64_t va0 = static_cast<uint64_t>(w0.gpr[0][4]) | (static_cast<uint64_t>(w0.gpr[0][5]) << 32);
    CHECK(va0 == tex_data_va + 0u * 64u + 3u * 4u);

    /* Layer 2 packed in src1[31:16] must resolve to slice 2 without clobbering layer 0. */
    NterpWarpState w2{};
    w2.num_lanes = 4u;
    w2.active_mask = 0x1u;
    w2.gpr[0][1] = (0u << 16) | 3u;  /* x=3, y=0 */
    w2.gpr[0][2] = (2u << 16) | 0u;  /* array_layer=2 in [31:16] */
    w2.gpr[0][3] = (2u << 24) | 0u;
    CHECK(adapter.execute_graphics_warp(&dctx, lea_shader, w2, &dummy_gfx) == 0);
    uint64_t va2 = static_cast<uint64_t>(w2.gpr[0][4]) | (static_cast<uint64_t>(w2.gpr[0][5]) << 32);
    CHECK(va2 == tex_data_va + 2u * 64u + 3u * 4u);

    vulkend_mem_destroy(mem);
    std::printf("[PASS] test_lea_tex_1d_array_layer_unpack\n");
}

} // namespace

int main() {
    test_lea_tex_3d_z_unpack_and_var_tex_3d();
    test_var_tex_cube_afbc_per_face();
    test_lea_tex_1d_array_layer_unpack();
    std::printf("[PASS] test_nterp_v60_var_tex_3d_cube\n");
    return 0;
}
