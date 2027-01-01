/*
 * Checkpoint v63 regression tests:
 *
 * 1. Mali Buffer descriptor (Type=9, Buffer Type=3 Structure) word-4 Stride
 *    (M-63B: DDK r54p3 vkCmdFillBuffer in synchronization2.op.single_queue.*):
 *    When a Shader Resource Table entry points to a Structured Buffer
 *    (Buffer Type = 3, specs/csf/v13.xml :: Buffer), LEA_BUF / LEA_PKA / LD_PKA
 *    multiply the element index by desc[4] (Stride) to compute the byte address.
 *
 * 2. Valhall v2i16 / v2u16 swiz_int_m byte-widen modes (swz 4..13, e.g. b33=11)
 *    (M-63A: DDK r54p3 image.load_store.with_format.2d.*):
 *    Real DDK encoding 0x00a140b008017cd3 (ISUB.v2u16 dst=r0 srcs=[0xd3(kln2), r60]
 *    swz=[11(b33), 2(h01)]) extracts byte 3 (0x3F = 63) of kln2=0x3F317218 into both
 *    16-bit lanes and subtracts r60.h0 / r60.h1.
 *
 * 3. Valhall ATOM.i32 byte-scaled immediate offset (align(4) at bits[15:8])
 *    (M-63A: DDK r54p3 compute.pipeline.indirect_dispatch.upload_buffer.*):
 *    Real DDK encoding 0x5068420218800c40 (ATOM.i32 offset=0x0c) increments
 *    *(uint32_t*)(base + 12), NOT *(uint32_t*)(base + 48).
 *
 * 4. Mali MSAA Texture sample indexing in TEX_FETCH (constant handle[47:40] and
 *    dynamic texel_offset staging register) and LEA_TEX (zw[15:0])
 *    (M-63A: PanVK & DDK resolve_image.whole_array_image.{4_bit,8_bit}):
 *    Generic Plane MSAA samples are spaced by slice_stride within each layer.
 *
 * 5. Mali Framebuffer Parameters Pre-Frame 1 DCD execution with Sample Count = 4
 *    and r61[4:0] = gl_SampleID resolve averaging
 *    (M-63A: DDK r54p3 resolve_image.whole_array_image.4_bit).
 */

#include "nterp/nterp.h"
#include "nterp/nterp_gfx.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "nterp_csf_gfx.h"
#include "nterp_tex_fmt.h"
#include "vulkend/vulkend_mem.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace nterp;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                        \
        }                                                                        \
    } while (0)

namespace {

struct TestMem {
    static constexpr uint64_t kBase = 0x10000ULL;
    static constexpr size_t kSize = 256u * 1024u;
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
    uint32_t read32(uint64_t va) const {
        CHECK(va >= kBase && va + 4u <= kBase + kSize);
        uint32_t v = 0;
        std::memcpy(&v, mem.data() + (va - kBase), 4u);
        return v;
    }
    uint8_t read8(uint64_t va) const {
        CHECK(va >= kBase && va + 1u <= kBase + kSize);
        return mem[va - kBase];
    }
};

static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
    auto *self = static_cast<TestMem *>(ctx);
    uint64_t va = vpn << 12;
    if (va < TestMem::kBase || va + 4096u > TestMem::kBase + TestMem::kSize) return false;
    out->host_ptr = self->mem.data() + (va - TestMem::kBase);
    out->phys_addr = va;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out->cache_attr = 1u;
    out->valid = true;
    return true;
}

struct vulkend_mem *make_vulkend_mem(TestMem &tm) {
    vulkend_mem_ops_t ops{}; ops.lookup_page = lookup_page;
    vulkend_mem *m = vulkend_mem_create(&ops, &tm);
    CHECK(m != nullptr);
    return m;
}

void test_structured_buffer_stride() {
    TestMem tm;
    vulkend_mem *mem = make_vulkend_mem(tm);

    /* SRT at 0x10000, table 0 points to Buffer descriptor at 0x10100. */
    const uint64_t srt_va = 0x10000ULL;
    const uint64_t tbl_va = 0x10100ULL;
    const uint64_t buf_va = 0x20000ULL;
    tm.write64(srt_va, tbl_va);

    /* Buffer descriptor (Type=9, Buffer Type=3 Structure, Size=1024, Base=buf_va, Stride=16). */
    tm.write32(tbl_va + 0u, (3u << 4) | 9u);
    tm.write32(tbl_va + 4u, 1024u);
    tm.write64(tbl_va + 8u, buf_va);
    tm.write32(tbl_va + 16u, 16u); /* Stride = 16 bytes */

    vulkend_dispatch_ctx_t dctx{};
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.srt_va = srt_va;
    dctx.mem = mem;

    SrtCache cache{};
    uint32_t stride = 0u;
    uint64_t base = resolve_srt_buffer_va(&dctx, &cache, 0u, 0u, &stride);
    CHECK(base == buf_va);
    CHECK(stride == 16u);

    /* v169 Cluster E2: Verify 16-byte aligned (non-64B-aligned) SRDT VA and 8-bit buffer_index >= 16. */
    const uint64_t srt_va_16b = 0x10010ULL; /* 16-byte aligned, NOT 64-byte aligned */
    const uint64_t tbl1_va = 0x14000ULL;
    const uint64_t buf17_va = 0x30000ULL;
    tm.write64(srt_va_16b + 16u, tbl1_va);            /* RTD[1] at srt_va_16b + 1*16 */
    tm.write32(tbl1_va + 17u * 32u + 0u, 9u | (1u << 4)); /* Buffer descriptor type=9, Simple */
    tm.write32(tbl1_va + 17u * 32u + 4u, 256u);
    tm.write64(tbl1_va + 17u * 32u + 8u, buf17_va);

    dctx.srt_va = srt_va_16b;
    SrtCache cache2{};
    uint32_t stride2 = 0u;
    CHECK(resolve_srt_buffer_va(&dctx, &cache2, 1u, 17u, &stride2) == buf17_va);

    /* Encode LEA_BUF_IMM r4, r60, index=17 (0x11 << 12), table=1 (1 << 8) + NOP.end */
    const uint64_t lea_code[2] = {
        0x005e84040001113cULL,
        0x7800c00000000000ULL,
    };
    NterpVulkendAdapter adapter{};
    NterpDecodedShader lea_shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(lea_code), sizeof(lea_code), 11u, &lea_shader) == 0);
    dctx.code = reinterpret_cast<const uint8_t *>(lea_code);
    dctx.code_bytes = sizeof(lea_code);
    NterpWarpState warp{};
    warp.gpu_arch = 11u;
    warp.num_lanes = 1u;
    warp.active_mask = 1u;
    warp.gpr[0][60] = 32u;
    CHECK(adapter.execute_graphics_warp(&dctx, lea_shader, warp, nullptr) == 0);
    const uint64_t ea = (static_cast<uint64_t>(warp.gpr[0][5]) << 32) | warp.gpr[0][4];
    CHECK(ea == buf17_va + 32u);

    vulkend_mem_destroy(mem);
    std::fprintf(stderr, "  [PASS] test_structured_buffer_stride + 16B SRDT + LEA_BUF_IMM 8-bit idx=17\n");
}

void test_v2i16_swiz_int_m_b33() {
    /* Real Mali DDK r54p3 encoding from image.load_store.with_format.2d.r32_uint:
     * 0x00a140b008017cd3: ISUB.v2u16 dst=r0, src0=0xd3 (kln2=0x3F317218), src1=r60, swz=[11(b33), 2(h01)]
     * Followed by NOP.end (0x0800000000000000). */
    const uint64_t code[2] = {0x00a140b008017cd3ULL, 0x7800c00000000000ULL};

    NterpVulkendAdapter adapter{};
    NterpDecodedShader shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(code), sizeof(code), 11u, &shader) == 0);

    TestMem tm;
    vulkend_mem *mem = make_vulkend_mem(tm);
    vulkend_dispatch_ctx_t dctx{};
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.code = reinterpret_cast<const uint8_t *>(code);
    dctx.code_bytes = sizeof(code);
    dctx.mem = mem;

    NterpWarpState warp{};
    warp.gpu_arch = 11u;
    warp.num_lanes = 1u;
    warp.active_mask = 1u;
    warp.gpr[0][60] = (10u << 16) | 5u; /* lane0=5, lane1=10 */

    CHECK(adapter.execute_graphics_warp(&dctx, shader, warp, nullptr) == 0);
    /* Byte 3 of kln2 (0x3F317218) is 0x3F = 63. Expected: (63-5)=58 in h0, (63-10)=53 in h1. */
    uint16_t lo = static_cast<uint16_t>(warp.gpr[0][0] & 0xFFFFu);
    uint16_t hi = static_cast<uint16_t>((warp.gpr[0][0] >> 16) & 0xFFFFu);
    /* 0x00a140b008017cd3 has lane_mask=h0 (0x1): writes lane 0 (63-5=58), preserves lane 1 (0). */
    CHECK(lo == 58u);
    CHECK(hi == 0u);

    vulkend_mem_destroy(mem);
    std::fprintf(stderr, "  [PASS] test_v2i16_swiz_int_m_b33 (lo=%u hi=%u)\n", lo, hi);
}

void test_atom_i32_byte_offset() {
    /* Real Mali DDK r54p3 encoding from compute.pipeline.indirect_dispatch.upload_buffer:
     * 0x5068420218800c40: ATOM.i32.ainc sr=r2, addr=r0:r1, offset=0x0c (12 bytes).
     * Followed by NOP.end. */
    const uint64_t code[2] = {0x5068420218800c40ULL, 0x7800c00000000000ULL};

    NterpVulkendAdapter adapter{};
    NterpDecodedShader shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(code), sizeof(code), 11u, &shader) == 0);

    TestMem tm;
    const uint64_t base_va = 0x20000ULL;
    tm.write32(base_va + 12u, 41u);
    tm.write32(base_va + 48u, 999u);
    vulkend_mem *mem = make_vulkend_mem(tm);

    vulkend_dispatch_ctx_t dctx{};
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.code = reinterpret_cast<const uint8_t *>(code);
    dctx.code_bytes = sizeof(code);
    dctx.mem = mem;

    NterpWarpState warp{};
    warp.gpu_arch = 11u;
    warp.num_lanes = 1u;
    warp.active_mask = 1u;
    warp.gpr[0][0] = static_cast<uint32_t>(base_va & 0xFFFFFFFFULL);
    warp.gpr[0][1] = static_cast<uint32_t>(base_va >> 32);
    warp.gpr[0][2] = 1u;

    CHECK(adapter.execute_graphics_warp(&dctx, shader, warp, nullptr) == 0);
    CHECK(tm.read32(base_va + 12u) == 42u);
    CHECK(tm.read32(base_va + 48u) == 999u);

    vulkend_mem_destroy(mem);
    std::fprintf(stderr, "  [PASS] test_atom_i32_byte_offset\n");
}

void test_msaa_tex_fetch_and_lea_tex() {
    TestMem tm;
    const uint64_t srt_va = 0x10000ULL;
    const uint64_t tex_tbl_va = 0x10200ULL;
    const uint64_t planes_va = 0x10400ULL;
    const uint64_t img_va = 0x20000ULL;
    const uint32_t slice_stride = 256u; /* 8x8 RGBA8 = 256 bytes per sample */

    /* SRT[0] -> tex_tbl_va */
    tm.write64(srt_va, tex_tbl_va);

    /* 2D 4x MSAA Texture descriptor at tex_tbl_va (8x8, RGBA8_UNORM fmt=0x26c00022, samples=4 (log2=2)). */
    tm.write32(tex_tbl_va + 0u, 0x2ec00022u);
    tm.write32(tex_tbl_va + 4u, (7u << 16) | 7u); /* 8x8 */
    tm.write32(tex_tbl_va + 8u, 0x00001688u);     /* 1 level, RGBA swizzle */
    tm.write32(tex_tbl_va + 12u, (2u << 13));     /* Sample count = 1 << 2 = 4 */
    tm.write64(tex_tbl_va + 16u, planes_va);
    tm.write32(tex_tbl_va + 24u, 0u);             /* array_size = 1 */
    tm.write32(tex_tbl_va + 28u, 0u);             /* depth = 1 */

    /* Generic Plane at planes_va: Linear (clump_ord=0), 32bpp (clump_fmt=2), row_stride=32, slice_stride=256. */
    tm.write32(planes_va + 0u, (2u << 24) | 0x0000000au);
    tm.write32(planes_va + 4u, 4u * slice_stride);
    tm.write64(planes_va + 8u, img_va);
    tm.write32(planes_va + 16u, 32u);           /* row_stride = 8 * 4 */
    tm.write32(planes_va + 24u, slice_stride);  /* slice_stride = 256 */
    tm.write32(planes_va + 28u, (7u << 16) | 7u);

    /* Write distinct RGBA values at pixel (2, 1) for samples 0..3. */
    for (uint32_t s = 0; s < 4u; ++s) {
        uint64_t pva = img_va + s * slice_stride + 1u * 32u + 2u * 4u;
        tm.write32(pva, (0xFFu << 24) | (s * 60u)); /* R = 0, 60, 120, 180; A = 255 */
    }

    vulkend_mem *mem = make_vulkend_mem(tm);
    vulkend_dispatch_ctx_t dctx{};
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.mem = mem;
    dctx.srt_va = srt_va;

    /* Verify resolve_lea_tex_addr maps zw[15:0] = sample to exact sample VA. */
    for (uint32_t s = 0; s < 4u; ++s) {
        uint64_t out_va = 0;
        uint32_t out_cvt = 0;
        CHECK(resolve_lea_tex_addr(&dctx, 0u, 0u, 2u, 1u, s, &out_va, &out_cvt));
        CHECK(out_va == img_va + s * slice_stride + 1u * 32u + 2u * 4u);
    }

    /* Verify TEX_FETCH dynamic sample (texel_offset=1, bit 11 set) reads sample from r2 (sr_in+2).
     * 0x492540b61fc00880: TEX_FETCH.2d.toff sr_in=r0, sr_out=r0, src0=u0:u1. */
    const uint64_t code[2] = {0x492540b61fc00880ULL, 0x7800c00000000000ULL};
    NterpVulkendAdapter adapter{};
    NterpDecodedShader shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(code), sizeof(code), 11u, &shader) == 0);
    dctx.code = reinterpret_cast<const uint8_t *>(code);
    dctx.code_bytes = sizeof(code);

    for (uint32_t s = 0; s < 4u; ++s) {
        NterpWarpState warp{};
        warp.gpu_arch = 11u;
        warp.num_lanes = 1u;
        warp.active_mask = 1u;
        warp.fau_uniforms[0] = 0x00000000u; /* tbl=0, idx=0 */
        warp.fau_uniforms[1] = 0x00000000u;
        warp.gpr[0][0] = 2u; /* x */
        warp.gpr[0][1] = 1u; /* y */
        warp.gpr[0][2] = (s << 16); /* Valhall TEX_FETCH toff=1 packs sample in bits[23:16] */
        CHECK(adapter.execute_graphics_warp(&dctx, shader, warp, nullptr) == 0);
        float r = 0.0f;
        std::memcpy(&r, &warp.gpr[0][0], 4u);
        float expected = static_cast<float>(s * 60u) / 255.0f;
        CHECK(std::fabs(r - expected) < 0.01f);
    }

    vulkend_mem_destroy(mem);
    std::fprintf(stderr, "  [PASS] test_msaa_tex_fetch_and_lea_tex\n");
}

void test_pre_frame_dcd_msaa_resolve() {
    TestMem tm;
    const uint64_t fbd_va = 0x10000ULL;
    const uint64_t rtd_va = fbd_va + 128ULL;
    const uint64_t dcds_va = 0x10400ULL;
    const uint64_t dcd1_va = dcds_va + 128ULL; /* Pre Frame 1 */
    const uint64_t spd_va = 0x10800ULL;
    const uint64_t shader_va = 0x10A00ULL;
    const uint64_t srt_va = 0x10C00ULL;
    const uint64_t tex_tbl_va = 0x10E00ULL;
    const uint64_t planes_va = 0x11000ULL;
    const uint64_t fau_va = 0x11200ULL;
    const uint64_t blend_va = 0x11400ULL;
    const uint64_t src_img_va = 0x20000ULL;
    const uint64_t dst_img_va = 0x30000ULL;
    const uint32_t slice_stride = 16u; /* 2x2 RGBA8 = 16 bytes per sample */

    /* 2x2 4x MSAA source texture: samples 0 & 1 = green (0,255,0,255), samples 2 & 3 = blue (0,0,255,255). */
    tm.write64(srt_va, tex_tbl_va);
    tm.write32(tex_tbl_va + 0u, 0x2ec00022u);
    tm.write32(tex_tbl_va + 4u, (1u << 16) | 1u); /* 2x2 */
    tm.write32(tex_tbl_va + 8u, 0x00001688u);
    tm.write32(tex_tbl_va + 12u, (2u << 13));     /* 4x MSAA */
    tm.write64(tex_tbl_va + 16u, planes_va);
    tm.write32(planes_va + 0u, (2u << 24) | 0x0000000au);
    tm.write32(planes_va + 4u, 4u * slice_stride);
    tm.write64(planes_va + 8u, src_img_va);
    tm.write32(planes_va + 16u, 8u);
    tm.write32(planes_va + 24u, slice_stride);
    tm.write32(planes_va + 28u, (1u << 16) | 1u);

    for (uint32_t s = 0; s < 4u; ++s) {
        uint32_t px = (s < 2u) ? 0xFF00FF00u : 0xFFFF0000u; /* RGBA8: green vs blue */
        for (uint32_t i = 0; i < 4u; ++i) {
            tm.write32(src_img_va + s * slice_stride + i * 4u, px);
        }
    }

    /* Real DDK Pre-Frame 1 6-instruction MSAA resolve shader. */
    const uint64_t code[6] = {
        0x6854800412000bc0ULL, /* LD_VAR_IMM dst=r0 (gl_FragCoord.xy) */
        0x0918c2001f00003dULL, /* AND_IMM.i32 dst=r2, r61, 0x1f (gl_SampleID) */
        0x0090c10cc00c0041ULL, /* F32_TO_S32 dst=r1, r1 */
        0x0090c00cc00c0040ULL, /* F32_TO_S32 dst=r0, r0 */
        0x492540b61fc00880ULL, /* TEX_FETCH.2d.toff dst=r0, sr=r0..r2, src0=u0:u1 */
        0x787f4008323c00f0ULL, /* BLEND.end dst=r0 */
    };
    for (size_t i = 0; i < 6u; ++i) tm.write64(shader_va + i * 8u, code[i]);
    tm.write64(spd_va + 8u, shader_va); /* SPD word[2..3] = shader binary VA */

    /* FAU: u0:u1 = handle(tbl=0, idx=0) = 0. */
    tm.write64(fau_va, 0ULL);

    /* Blend descriptor: Opaque (mode=1), write_mask=0xF. */
    tm.write32(blend_va + 0u, 0u);
    tm.write32(blend_va + 4u, 0xF0000000u);
    tm.write32(blend_va + 8u, 1u);
    tm.write32(blend_va + 12u, 0u);

    /* Pre-Frame 1 DCD at dcd1_va (zero-count FAU pointer, matching real DDK r54p3). */
    tm.write32(dcd1_va + 0u, 0x00880828u);
    tm.write32(dcd1_va + 4u, 0x0001FFFFu);
    tm.write64(dcd1_va + 48u, blend_va | 1ULL);
    tm.write64(dcd1_va + 96u, srt_va);
    tm.write64(dcd1_va + 104u, spd_va);
    tm.write64(dcd1_va + 120u, fau_va); /* Count = 0 in bits[63:56] */

    /* Framebuffer Parameters: Pre Frame 1 = Always (1 << 3 = 0x8), 2x2, Sample Count = 4 (log2=2). */
    tm.write32(fbd_va + 0u, 0x00000008u);
    tm.write64(fbd_va + 24u, dcds_va);
    tm.write32(fbd_va + 32u, (1u << 16) | 1u); /* 2x2 */
    tm.write32(fbd_va + 36u, 0u);
    tm.write32(fbd_va + 40u, (1u << 16) | 1u);
    tm.write32(fbd_va + 44u, 2u); /* Sample Count = 1 << 2 = 4, RT count = 1 */

    /* Render Target 0: Linear (blk_fmt=2), RGBA8_UNORM (wb_fmt=19), Write Enable, Average MSAA (1). */
    tm.write32(rtd_va + 0u, (1u << 26));
    tm.write32(rtd_va + 4u, 1u | (19u << 3) | (2u << 8) | (1u << 12) | (1u << 31));
    tm.write64(rtd_va + 32u, dst_img_va);
    tm.write32(rtd_va + 40u, 8u);

    vulkend_mem *mem = make_vulkend_mem(tm);
    CHECK(nterp_csf_gfx_exec_fragment(mem, 0u, fbd_va, 0));

    /* Expected resolved RGBA8 pixel: average of 2x (0,255,0,255) + 2x (0,0,255,255) = (0,128,128,255). */
    for (uint32_t i = 0; i < 4u; ++i) {
        uint8_t r = tm.read8(dst_img_va + i * 4u + 0u);
        uint8_t g = tm.read8(dst_img_va + i * 4u + 1u);
        uint8_t b = tm.read8(dst_img_va + i * 4u + 2u);
        uint8_t a = tm.read8(dst_img_va + i * 4u + 3u);
        CHECK(r == 0u && (g == 127u || g == 128u) && (b == 127u || b == 128u) && a == 255u);
    }

    vulkend_mem_destroy(mem);
    std::fprintf(stderr, "  [PASS] test_pre_frame_dcd_msaa_resolve\n");
}


void test_bit63_null_discard_sentinel() {
    /* W2.4: ARM Valhall bit-63 null/discard sentinel (0x8000000000000000 + small offset).
     * LOAD, STORE, and ATOM targeting 0x8000000000000000 and 0x8000000000000010 must return 0 /
     * drop silently with rc == 0, while VA=0x0 and unmapped 48-bit VAs must still fault. */
    auto find_mem_op = [](const char *name, const char *ty) -> uint16_t {
        for (uint16_t i = 0; i < kNterpTotalSpecs; ++i) {
            if (kNterpOpMeta[i].name && std::strcmp(kNterpOpMeta[i].name, name) == 0 &&
                kNterpOpMeta[i].variant && std::strcmp(kNterpOpMeta[i].variant, ty) == 0) {
                return i;
            }
        }
        CHECK(false && "opcode not found");
        return 0u;
    };
    auto encode_mem = [](uint16_t op_id, uint8_t sr, uint8_t base_r, uint32_t off16) -> uint64_t {
        const auto &m = kNterpOpMeta[op_id];
        uint64_t raw = (static_cast<uint64_t>(base_r & 0x3Fu) << 0) |
                       (static_cast<uint64_t>(off16 & 0xFFFFu) << 8) |
                       (static_cast<uint64_t>(sr & 0x3Fu) << 40);
        raw = (raw & ~m.mask) | m.value;
        raw = (raw | m.reserved_one) & ~m.reserved_zero;
        for (uint16_t ri = 0; ri < m.restrict_count; ++ri) {
            const auto &rule = kNterpRestrictRules[m.restrict_start + ri];
            const uint64_t fmask = (1ULL << rule.width) - 1ULL;
            const uint32_t cur = static_cast<uint32_t>((raw >> rule.pos) & fmask);
            if (((rule.allowed_mask >> cur) & 1ULL) == 0ULL && rule.allowed_mask != 0ULL) {
                const uint32_t first_ok = static_cast<uint32_t>(__builtin_ctzll(rule.allowed_mask));
                raw = (raw & ~(fmask << rule.pos)) | (static_cast<uint64_t>(first_ok) << rule.pos);
            }
        }
        return raw;
    };
    const uint64_t insn_load = encode_mem(find_mem_op("LOAD", "i32"), 2u, 0u, 0u);
    const uint64_t insn_store = encode_mem(find_mem_op("STORE", "i32"), 2u, 0u, 0u);
    const uint64_t insn_atom = 0x5068420218800040ULL; /* ATOM.i32.ainc sr=r2, addr=r0:r1, offset=0 */
    const uint64_t insn_end = 0x7800c00000000000ULL;  /* NOP.end */

    TestMem tm;
    vulkend_mem *mem = make_vulkend_mem(tm);
    NterpVulkendAdapter adapter{};

    auto run_one = [&](uint64_t insn_word, uint64_t va, uint32_t init_r2,
                       uint32_t *out_r2) -> int {
        const uint64_t code[2] = {insn_word, insn_end};
        NterpDecodedShader shader{};
        CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(code), sizeof(code), 11u, &shader) == 0);
        vulkend_dispatch_ctx_t dctx{};
        dctx.as_nr = 0u;
        dctx.gpu_arch = 11u;
        dctx.code = reinterpret_cast<const uint8_t *>(code);
        dctx.code_bytes = sizeof(code);
        dctx.mem = mem;

        NterpWarpState warp{};
        warp.gpu_arch = 11u;
        warp.num_lanes = 1u;
        warp.active_mask = 1u;
        warp.gpr[0][0] = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        warp.gpr[0][1] = static_cast<uint32_t>(va >> 32);
        warp.gpr[0][2] = init_r2;

        int rc = adapter.execute_graphics_warp(&dctx, shader, warp, nullptr);
        if (out_r2) *out_r2 = warp.gpr[0][2];
        return rc;
    };

    const uint64_t sentinels[2] = {0x8000000000000000ULL, 0x8000000000000010ULL};
    for (uint64_t sva : sentinels) {
        uint32_t r2 = 0xDEADBEEFu;
        CHECK(run_one(insn_load, sva, 0xDEADBEEFu, &r2) == 0);
        CHECK(r2 == 0u);

        CHECK(run_one(insn_store, sva, 0xCAFEBABEu, &r2) == 0);

        CHECK(run_one(insn_atom, sva, 0x12345678u, &r2) == 0);
    }

    const uint64_t bad_vas[2] = {0x0ULL, 0x0000DEADBEEF0040ULL};
    for (uint64_t bva : bad_vas) {
        uint32_t r2 = 0u;
        CHECK(run_one(insn_load, bva, 0u, &r2) != 0);
        CHECK(run_one(insn_store, bva, 0x11223344u, &r2) != 0);
    }

    vulkend_mem_destroy(mem);
    std::fprintf(stderr, "  [PASS] test_bit63_null_discard_sentinel (LOAD/STORE/ATOM + negative faults)\n");
}

} // namespace

int main() {
    std::fprintf(stderr, "Running test_nterp_v63_msaa_stride_atom...\n");
    test_structured_buffer_stride();
    test_v2i16_swiz_int_m_b33();
    test_atom_i32_byte_offset();
    test_msaa_tex_fetch_and_lea_tex();
    test_pre_frame_dcd_msaa_resolve();
    test_bit63_null_discard_sentinel();
    std::fprintf(stderr, "ALL test_nterp_v63_msaa_stride_atom PASSED\n");
    return 0;
}
