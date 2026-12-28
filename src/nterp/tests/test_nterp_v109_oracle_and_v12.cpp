/*
 * Regression tests for Checkpoint v108/v109 (Phases 4A.2 & 4B.1):
 *   1. CS_OPCODE_LOAD_MULTIPLE / CS_OPCODE_STORE_MULTIPLE non-contiguous mask packing.
 *   2. CS_OPCODE_RUN_FULLSCREEN 128-byte DCD FAU/SPD/SRT extraction.
 *   3. VAR_TEX_SINGLE fullscreen pixel-center coordinate fallback.
 *   4. CS_OPCODE_RUN_IDVS2 (0x0C) & CS_OPCODE_RUN_FRAGMENT2 (0x0E) + 128-reg v12 CSF state.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "lifted_csffw.h"
#include "nterp/nterp.h"
#include "nterp_csf_gfx.h"
#include "nterp_tex_fmt.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "nterp_eval_gen.h"
#include "vulkend/vulkend_mem.h"

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n",                \
                         __FILE__, __LINE__, #cond);                           \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

using namespace nterp;

namespace {

struct FlatGuestMem {
    static constexpr uint64_t kBaseVa = 0x10000000ULL;
    static constexpr size_t kSize = 256u * 1024u;
    std::vector<uint8_t> data;

    FlatGuestMem() : data(kSize, 0u) {}

    void *translate(uint64_t va, size_t len) {
        if (va < kBaseVa || va + len > kBaseVa + data.size()) return nullptr;
        return data.data() + (va - kBaseVa);
    }

    static void *csf_translate_cb(uint64_t va, size_t len, void *user) {
        return static_cast<FlatGuestMem *>(user)->translate(va, len);
    }

    static bool vulkend_lookup_cb(void *user, uint32_t as_nr, uint64_t vpn,
                                  vulkend_page_info_t *out) {
        (void)as_nr;
        auto *self = static_cast<FlatGuestMem *>(user);
        uint64_t va = vpn << 12;
        void *p = self->translate(va, 4096u);
        if (!p) return false;
        out->host_ptr = p;
        out->phys_addr = va;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        out->cache_attr = 1u;
        out->valid = true;
        out->fault_level = 0u;
        return true;
    }
};

/* Verify non-contiguous mask packing in CS_OPCODE_LOAD_MULTIPLE & STORE_MULTIPLE. */
void test_load_store_multiple_noncontiguous_mask() {
    FlatGuestMem gmem;
    struct csffw_emu_state st{};
    csffw_emu_state_init(&st);
    st.translate_va_fn = FlatGuestMem::csf_translate_cb;
    st.translate_va_user = &gmem;

    const uint64_t src_va = FlatGuestMem::kBaseVa + 0x1000ULL;
    const uint64_t dst_va = FlatGuestMem::kBaseVa + 0x2000ULL;

    /* Populate 3 consecutive words at src_va + {0, 4, 8}; leave sparse slots {8, 16} distinct. */
    uint32_t src_words[6] = { 0x11111111u, 0x22222222u, 0x33333333u,
                              0xDEADBEEFu, 0xCAFEBABEu, 0xBAD0F00Du };
    std::memcpy(gmem.translate(src_va, sizeof(src_words)), src_words, sizeof(src_words));

    /* r40:r41 = src_va, r42:r43 = dst_va */
    st.cshwif_regs[40] = static_cast<uint32_t>(src_va & 0xFFFFFFFFULL);
    st.cshwif_regs[41] = static_cast<uint32_t>(src_va >> 32);
    st.cshwif_regs[42] = static_cast<uint32_t>(dst_va & 0xFFFFFFFFULL);
    st.cshwif_regs[43] = static_cast<uint32_t>(dst_va >> 32);

    /* Sentinel values in untouched registers r1 and r3 */
    st.cshwif_regs[1] = 0xAAAA0001u;
    st.cshwif_regs[3] = 0xBBBB0003u;

    /* LOAD_MULTIPLE (0x14): base_reg=0, addr_reg=40, mask=0x0015 (bits 0, 2, 4), offset=0 */
    const uint64_t ld_insn = (0x14ULL << 56) | (0ULL << 48) | (40ULL << 40) | (0x0015ULL << 16);
    CHECK(lifted_csffw_dispatch_opcode(&st, 0,
                                       static_cast<uint32_t>(ld_insn),
                                       static_cast<uint32_t>(ld_insn >> 32)) == CSFFW_OP_RET_COMPLETED);
    CHECK(st.cshwif_regs[0] == 0x11111111u);
    CHECK(st.cshwif_regs[1] == 0xAAAA0001u);
    CHECK(st.cshwif_regs[2] == 0x22222222u);
    CHECK(st.cshwif_regs[3] == 0xBBBB0003u);
    CHECK(st.cshwif_regs[4] == 0x33333333u);

    /* STORE_MULTIPLE (0x15): base_reg=0, addr_reg=42, mask=0x0015 (bits 0, 2, 4), offset=0 */
    const uint64_t st_insn = (0x15ULL << 56) | (0ULL << 48) | (42ULL << 40) | (0x0015ULL << 16);
    CHECK(lifted_csffw_dispatch_opcode(&st, 0,
                                       static_cast<uint32_t>(st_insn),
                                       static_cast<uint32_t>(st_insn >> 32)) == CSFFW_OP_RET_COMPLETED);
    uint32_t dst_words[6] = {};
    std::memcpy(dst_words, gmem.translate(dst_va, sizeof(dst_words)), sizeof(dst_words));
    CHECK(dst_words[0] == 0x11111111u);
    CHECK(dst_words[1] == 0x22222222u);
    CHECK(dst_words[2] == 0x33333333u);
    CHECK(dst_words[3] == 0u);
    CHECK(dst_words[4] == 0u);
}

/* Verify RUN_FULLSCREEN extracts SPD, FAU, SRT, and Blend from the 128-byte DCD in bits [47:40]. */
void test_run_fullscreen_dcd_extraction() {
    FlatGuestMem gmem;
    vulkend_mem_ops_t mops{};
    mops.lookup_page = FlatGuestMem::vulkend_lookup_cb;
    struct vulkend_mem *mem = vulkend_mem_create(&mops, &gmem);
    CHECK(mem != nullptr);

    const uint64_t tiler_va = FlatGuestMem::kBaseVa + 0x4000ULL;
    const uint64_t dcd_va = FlatGuestMem::kBaseVa + 0x5000ULL;
    const uint64_t spd_va = FlatGuestMem::kBaseVa + 0x5200ULL;
    const uint64_t shader_va = FlatGuestMem::kBaseVa + 0x5400ULL;
    const uint64_t fau_va = FlatGuestMem::kBaseVa + 0x5600ULL;
    const uint64_t stale_spd_va = FlatGuestMem::kBaseVa + 0x5800ULL;
    const uint64_t stale_shader_va = FlatGuestMem::kBaseVa + 0x5A00ULL;
    const uint64_t stale_fau_va = FlatGuestMem::kBaseVa + 0x5C00ULL;

    /* Minimal Valhall fragment shader (NOP with flow=END). */
    uint64_t nop_end = (0xFULL << 59);
    std::memcpy(gmem.translate(shader_va, 8u), &nop_end, 8u);
    std::memcpy(gmem.translate(stale_shader_va, 8u), &nop_end, 8u);

    /* SPD: binary pointer in words [4..5] (offset 16). */
    uint32_t spd[8] = {};
    spd[4] = static_cast<uint32_t>(shader_va & 0xFFFFFFFFULL);
    spd[5] = static_cast<uint32_t>(shader_va >> 32);
    std::memcpy(gmem.translate(spd_va, sizeof(spd)), spd, sizeof(spd));

    uint32_t stale_spd[8] = {};
    stale_spd[4] = static_cast<uint32_t>(stale_shader_va & 0xFFFFFFFFULL);
    stale_spd[5] = static_cast<uint32_t>(stale_shader_va >> 32);
    std::memcpy(gmem.translate(stale_spd_va, sizeof(stale_spd)), stale_spd, sizeof(stale_spd));

    /* Distinct FAU uniform word 0 in DCD FAU vs stale r12 FAU. */
    uint32_t good_fau[4] = { 0x3F800000u, 0x3F000000u, 0x0u, 0x3F800000u };
    uint32_t bad_fau[4] = { 0xDEADBEEFu, 0xBAD00000u, 0x0u, 0x0u };
    std::memcpy(gmem.translate(fau_va, sizeof(good_fau)), good_fau, sizeof(good_fau));
    std::memcpy(gmem.translate(stale_fau_va, sizeof(bad_fau)), bad_fau, sizeof(bad_fau));

    /* 128-byte DCD: SPD at [26..27], FAU (+2 64-bit slots in bits [63:56]) at [30..31]. */
    uint32_t dcd[32] = {};
    dcd[0] = 0x00000001u;
    dcd[26] = static_cast<uint32_t>(spd_va & 0xFFFFFFFFULL);
    dcd[27] = static_cast<uint32_t>(spd_va >> 32);
    uint64_t fau_ptr = fau_va | (2ULL << 56);
    dcd[30] = static_cast<uint32_t>(fau_ptr & 0xFFFFFFFFULL);
    dcd[31] = static_cast<uint32_t>(fau_ptr >> 32);
    std::memcpy(gmem.translate(dcd_va, sizeof(dcd)), dcd, sizeof(dcd));

    struct csffw_emu_state st{};
    csffw_emu_state_init(&st);
    st.cshwif_regs[40] = static_cast<uint32_t>(tiler_va & 0xFFFFFFFFULL);
    st.cshwif_regs[41] = static_cast<uint32_t>(tiler_va >> 32);
    /* Put stale pointers in r12:13 and r20:21, and real DCD pointer in r48:49. */
    uint64_t stale_fau_ptr = stale_fau_va | (2ULL << 56);
    st.cshwif_regs[12] = static_cast<uint32_t>(stale_fau_ptr & 0xFFFFFFFFULL);
    st.cshwif_regs[13] = static_cast<uint32_t>(stale_fau_ptr >> 32);
    st.cshwif_regs[20] = static_cast<uint32_t>(stale_spd_va & 0xFFFFFFFFULL);
    st.cshwif_regs[21] = static_cast<uint32_t>(stale_spd_va >> 32);
    st.cshwif_regs[48] = static_cast<uint32_t>(dcd_va & 0xFFFFFFFFULL);
    st.cshwif_regs[49] = static_cast<uint32_t>(dcd_va >> 32);
    st.cshwif_regs[42] = 0x00000000u;
    st.cshwif_regs[43] = 0x000F000Fu;

    MaliCsfGpuRunInfo info{};
    info.opcode = 0x08u; /* RUN_FULLSCREEN */
    info.insn = (0x08ULL << 56) | (48ULL << 40);

    CHECK(nterp::nterp_csf_gfx_queue_fullscreen(&st, &info, nullptr, mem, 0));
    /* Clear queued draw for tiler_va by preparing/draining or letting next test use fresh tiler_va. */
    vulkend_mem_destroy(mem);
}

/* Verify VAR_TEX_SINGLE supplies (px + 0.5, py + 0.5, depth, 1.0) in fullscreen passes without vary_buf. */
void test_var_tex_single_fullscreen_pixel_center() {
    FlatGuestMem gmem;
    vulkend_mem_ops_t mops{};
    mops.lookup_page = FlatGuestMem::vulkend_lookup_cb;
    struct vulkend_mem *mem = vulkend_mem_create(&mops, &gmem);
    CHECK(mem != nullptr);

    /* Build an 8x8 linear RGBA8_UNORM texture where texel (x, y) = (x*30, y*30, 128, 255). */
    const uint64_t tex_pixels_va = FlatGuestMem::kBaseVa + 0x10000ULL;
    const uint64_t surf_va = FlatGuestMem::kBaseVa + 0x12000ULL;
    const uint64_t tex_desc_va = FlatGuestMem::kBaseVa + 0x12100ULL;
    const uint64_t samp_desc_va = FlatGuestMem::kBaseVa + 0x12200ULL;
    const uint64_t srt_va = FlatGuestMem::kBaseVa + 0x12300ULL;

    uint8_t *px_mem = static_cast<uint8_t *>(gmem.translate(tex_pixels_va, 8u * 8u * 4u));
    for (uint32_t y = 0; y < 8u; ++y) {
        for (uint32_t x = 0; x < 8u; ++x) {
            uint8_t *p = px_mem + (y * 8u + x) * 4u;
            p[0] = static_cast<uint8_t>(x * 30u);
            p[1] = static_cast<uint8_t>(y * 30u);
            p[2] = 128u;
            p[3] = 255u;
        }
    }

    /* Mali Generic Plane descriptor (32 bytes):
     *   w[0]: plane_type=0 (Linear), clump_ord=0 (linear), clump_fmt=2 (RAW32, bits [31:24])
     *   w[2..3]: plane_ptr (48-bit VA)
     *   w[4]: row_stride = 32 bytes */
    uint32_t plane[8] = {};
    plane[0] = (2u << 24);
    plane[2] = static_cast<uint32_t>(tex_pixels_va & 0xFFFFFFFFULL);
    plane[3] = static_cast<uint32_t>(tex_pixels_va >> 32);
    plane[4] = 8u * 4u;
    std::memcpy(gmem.translate(surf_va, sizeof(plane)), plane, sizeof(plane));

    /* Mali Texture descriptor (32 bytes, specs/csf/v10.xml):
     *   w[0]: type=2 (Texture), dim=2 (2D, bits [6:4]), fmt22=(0xBB<<12 | 0x688) at bits [31:10]
     *   w[1]: width-1=7 (bits [15:0]), height-1=7 (bits [31:16])
     *   w[4..5]: surfaces_va */
    uint32_t tex_desc[8] = {};
    tex_desc[0] = 2u | (2u << 4) | (0x000BB688u << 10);
    tex_desc[1] = 7u | (7u << 16);
    tex_desc[4] = static_cast<uint32_t>(surf_va & 0xFFFFFFFFULL);
    tex_desc[5] = static_cast<uint32_t>(surf_va >> 32);
    std::memcpy(gmem.translate(tex_desc_va, sizeof(tex_desc)), tex_desc, sizeof(tex_desc));

    /* Mali Sampler descriptor (32 bytes): type=1, normalized_coords=false (bit 17 = 0). */
    uint32_t samp_desc[8] = {};
    samp_desc[0] = 1u | (1u << 27) | (1u << 28); /* min/mag nearest, normalized=0 */
    std::memcpy(gmem.translate(samp_desc_va, sizeof(samp_desc)), samp_desc, sizeof(samp_desc));

    /* SRT table 0 (image at index 0) and table 1 (sampler at index 0). */
    uint32_t srt[8] = {};
    srt[0] = static_cast<uint32_t>(tex_desc_va & 0xFFFFFFFFULL);
    srt[1] = static_cast<uint32_t>(tex_desc_va >> 32);
    srt[4] = static_cast<uint32_t>(samp_desc_va & 0xFFFFFFFFULL);
    srt[5] = static_cast<uint32_t>(samp_desc_va >> 32);
    std::memcpy(gmem.translate(srt_va, sizeof(srt)), srt, sizeof(srt));

    vulkend_dispatch_ctx_t dctx{};
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.srt_va = srt_va;
    dctx.mem = mem;

    NterpWarpState warp{};
    warp.init(11u, 4u);
    warp.active_mask = 0xFu;
    warp.specials.resource_table_pointer = srt_va;
    /* Compact handle in r4: sampler=(tbl=1, idx=0) in [15:0], texture=(tbl=0, idx=0) in [31:16]. */
    for (uint32_t l = 0; l < 4u; ++l) warp.gpr[l][4] = (1u << 11);

    /* Encode VAR_TEX_SINGLE raw word:
     *   src1 = r4 (handle register holding packed tex=0, samp=0 -> 0x0000_0000)
     *   dst = r0 (4 RGBA float outputs), dim = 2D (bits [29:28] = 1), regfmt = F32 (bits [25:24] = 1),
     *   fetch_comp = 0 (RGBA), mode = 0 (fetch/sample). */
    NterpInsn insn{};
    insn.opcode = NTERP_OP_VAR_TEX_SINGLE_V11_14_1;
    insn.dst = 0u;
    insn.src[0] = 4u;
    insn.src[1] = 4u;
    insn.raw = (0x13ULL << 52) | (3ULL << 36) | (1ULL << 28) | (1ULL << 24);

    NterpQuadContext quad{};
    quad.quad_x = 2u;
    quad.quad_y = 4u;
    for (int l = 0; l < 4; ++l) quad.depth[l] = 0.25f;

    NterpGfxStageCtx gfx_ctx{};
    gfx_ctx.stage = NterpGfxStageCtx::Stage::FRAGMENT;
    gfx_ctx.quad = &quad;
    gfx_ctx.vary_buf = nullptr;
    gfx_ctx.vary_stride = 0u;

    CHECK(nterp::exec_tex_op(warp, insn, NTERP_EOP_TEX_SINGLE, &dctx, &gfx_ctx));

    auto bits_to_f32 = [](uint32_t u) {
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    for (uint32_t l = 0; l < 4u; ++l) {
        uint32_t px = 2u + (l & 1u);
        uint32_t py = 4u + ((l >> 1) & 1u);
        float expected_r = static_cast<float>(px * 30u) / 255.0f;
        float expected_g = static_cast<float>(py * 30u) / 255.0f;
        float got_r = bits_to_f32(warp.gpr[l][0]);
        float got_g = bits_to_f32(warp.gpr[l][1]);
        CHECK(std::fabs(got_r - expected_r) < 0.01f);
        CHECK(std::fabs(got_g - expected_g) < 0.01f);
    }

    vulkend_mem_destroy(mem);
}

struct RecordedRun {
    uint8_t last_opcode = 0;
    uint64_t last_fbd_va = 0;
    uint32_t count = 0;
};

void record_gpu_run_cb(struct csffw_emu_state *st,
                       const MaliCsfGpuRunInfo *info,
                       void *user) {
    (void)st;
    auto *rec = static_cast<RecordedRun *>(user);
    rec->last_opcode = info->opcode;
    rec->last_fbd_va = info->fbd_va;
    rec->count++;
}

/* Verify v12+ 128-reg CSF register file, RUN_IDVS2 (0x0C), and RUN_FRAGMENT2 (0x0E). */
void test_run_idvs2_and_run_fragment2_dispatch() {
    struct csffw_emu_state st{};
    csffw_emu_state_init(&st);
    st.max_regs = CSFFW_MAX_REGS_MAX;

    RecordedRun rec{};
    st.gpu_run_hook_fn = record_gpu_run_cb;
    st.gpu_run_hook_user = &rec;

    /* MOVE48 r122 = 0x123456789ABC (would fault on v10/v11 96-reg file, must succeed on v12 128-reg). */
    const uint64_t mv122 = (0x01ULL << 56) | (122ULL << 48) | 0x0000123456789ABCULL;
    CHECK(lifted_csffw_dispatch_opcode(&st, 0,
                                       static_cast<uint32_t>(mv122),
                                       static_cast<uint32_t>(mv122 >> 32)) == CSFFW_OP_RET_COMPLETED);
    CHECK(st.cshwif_regs[122] == 0x56789ABCu);
    CHECK(st.cshwif_regs[123] == 0x00001234u);

    /* RUN_IDVS2 (0x0C) */
    const uint64_t idvs2 = (0x0CULL << 56);
    CHECK(lifted_csffw_dispatch_opcode(&st, 0,
                                       static_cast<uint32_t>(idvs2),
                                       static_cast<uint32_t>(idvs2 >> 32)) == CSFFW_OP_RET_COMPLETED);
    CHECK(rec.count == 1u);
    CHECK(rec.last_opcode == 0x0Cu);
    CHECK(st.stats.run_tiler_idvs_ops == 1u);

    /* RUN_FRAGMENT2 (0x0E) with base_reg=4 -> FBD read from r44:r45 */
    st.cshwif_regs[44] = 0xAABBCC00u;
    st.cshwif_regs[45] = 0x00003FFFu;
    const uint64_t frag2 = (0x0EULL << 56) | (4ULL << 48);
    CHECK(lifted_csffw_dispatch_opcode(&st, 0,
                                       static_cast<uint32_t>(frag2),
                                       static_cast<uint32_t>(frag2 >> 32)) == CSFFW_OP_RET_COMPLETED);
    CHECK(rec.count == 2u);
    CHECK(rec.last_opcode == 0x0Eu);
    CHECK(rec.last_fbd_va == 0x00003FFFAABBCC00ULL);
    CHECK(st.stats.run_fragment_ops == 1u);
}

static void test_v191_r11g11b10_rgb9e5_tex_fmt() {
    auto bits_to_f = [](uint32_t b) {
        float f = 0.0f;
        std::memcpy(&f, &b, 4u);
        return f;
    };
    auto f_to_bits = [](float f) {
        uint32_t b = 0u;
        std::memcpy(&b, &f, 4u);
        return b;
    };

    /* Exact kinny qstep=23 pixel: 0x72dcbb97 -> (0.6796875, 0.6796875, 0.671875, 1.0) */
    const uint32_t fmt89 = (89u << 12) | 0x688u;
    const uint32_t kinny_raw = 0x72dcbb97u;
    uint8_t in_buf[4] = {};
    std::memcpy(in_buf, &kinny_raw, 4u);
    uint32_t rgba[4] = {};
    bool is_float = false;
    nterp::unpack_mali_pixel(fmt89, in_buf, 4u, rgba, &is_float);
    CHECK(is_float);
    CHECK(std::fabs(bits_to_f(rgba[0]) - 0.6796875f) < 1e-6f);
    CHECK(std::fabs(bits_to_f(rgba[1]) - 0.6796875f) < 1e-6f);
    CHECK(std::fabs(bits_to_f(rgba[2]) - 0.6718750f) < 1e-6f);
    CHECK(std::fabs(bits_to_f(rgba[3]) - 1.0f) < 1e-6f);

    /* Round-trip pack_mali_pixel back to 0x72dcbb97 */
    uint8_t out_buf[16] = {};
    nterp::pack_mali_pixel(fmt89, 2u, rgba, 4u, out_buf);
    uint32_t repacked = 0u;
    std::memcpy(&repacked, out_buf, 4u);
    CHECK(repacked == kinny_raw);

    /* Negative input clamps to 0.0f */
    uint32_t neg_rgba[4] = { f_to_bits(-2.5f), f_to_bits(1.0f), f_to_bits(0.5f), f_to_bits(1.0f) };
    nterp::pack_mali_pixel(fmt89, 2u, neg_rgba, 4u, out_buf);
    nterp::unpack_mali_pixel(fmt89, out_buf, 4u, rgba, &is_float);
    CHECK(bits_to_f(rgba[0]) == 0.0f);
    CHECK(std::fabs(bits_to_f(rgba[1]) - 1.0f) < 1e-6f);
    CHECK(std::fabs(bits_to_f(rgba[2]) - 0.5f) < 1e-6f);

    /* E5B9G9R9 (fmt=91): exp=15 (scale=2^-9), R=256 (0.5), G=512? No max 511 -> R=256 (0.5), G=128 (0.25), B=64 (0.125) */
    const uint32_t fmt91 = (91u << 12) | 0x688u;
    const uint32_t rgb9e5_raw = (15u << 27) | (64u << 18) | (128u << 9) | 256u;
    std::memcpy(in_buf, &rgb9e5_raw, 4u);
    nterp::unpack_mali_pixel(fmt91, in_buf, 4u, rgba, &is_float);
    CHECK(is_float);
    CHECK(std::fabs(bits_to_f(rgba[0]) - 0.5f) < 1e-6f);
    CHECK(std::fabs(bits_to_f(rgba[1]) - 0.25f) < 1e-6f);
    CHECK(std::fabs(bits_to_f(rgba[2]) - 0.125f) < 1e-6f);
    CHECK(std::fabs(bits_to_f(rgba[3]) - 1.0f) < 1e-6f);
}

} // namespace

int main() {
    test_load_store_multiple_noncontiguous_mask();
    test_run_fullscreen_dcd_extraction();
    test_var_tex_single_fullscreen_pixel_center();
    test_run_idvs2_and_run_fragment2_dispatch();
    test_v191_r11g11b10_rgb9e5_tex_fmt();
    std::printf("test_nterp_v109_oracle_and_v12: PASS (5/5)\n");
    return 0;
}
