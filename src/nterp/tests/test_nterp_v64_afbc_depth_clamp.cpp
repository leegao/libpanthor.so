/*
 * Checkpoint v64 regression tests:
 *
 * 1. AFBC sub-region preload/writeback preservation
 *    (M-64A: PanVK blit_image.all_formats.color.2d.r8g8b8a8_unorm.r8g8b8a8_unorm.optimal_optimal_{nearest,linear}):
 *    When a RUN_FRAGMENT pass targets an AFBC render target with a sub-region
 *    bounding box (e.g. [16..31, 16..31] inside a 32x32 image) and clean_write=1,
 *    nterp_csf_gfx_exec_fragment must preload existing AFBC pixels outside the
 *    bounding box before re-encoding the full AFBC image so outside pixels are
 *    preserved instead of zeroed.
 *
 * 2. Mali Depth/Stencil descriptor word 4 bits [24:23] Depth clamp mode
 *    (M-64A: PanVK pipeline.monolithic.depth.depth_clamp_zero_one.{d32_sfloat,d32_sfloat_s8_uint}_no_clamp_no_clip,
 *     specs/csf/v10.xml :: Depth/Stencil):
 *    mode=0 (None) preserves rasterized depth values outside [min_z, max_z] and [0, 1],
 *    whereas mode=2 (Bounds) clamps rasterized depth to [min_z, max_z].
 *
 * 3. 1D workgroup fast-path lane coordinate initialization (lsy == 1 && lsz == 1)
 *    in NterpVulkendAdapter::execute_dispatch.
 */

#include "nterp/nterp.h"
#include "nterp/nterp_gfx.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "nterp_csf_gfx.h"
#include "nterp_tex_fmt.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_mem.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace nterp;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);      \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

struct TestMem {
    static constexpr uint64_t kBase = 0x10000000ULL;
    static constexpr size_t kSize = 256u * 1024u;
    std::vector<uint8_t> buf;
    TestMem() : buf(kSize, 0u) {}

    bool in_range(uint64_t va, size_t n) const {
        return va >= kBase && (va - kBase) + n <= buf.size();
    }
    void write(uint64_t va, const void *src, size_t n) {
        CHECK(in_range(va, n));
        std::memcpy(buf.data() + (va - kBase), src, n);
    }
    void read(uint64_t va, void *dst, size_t n) const {
        CHECK(in_range(va, n));
        std::memcpy(dst, buf.data() + (va - kBase), n);
    }
    void write32(uint64_t va, uint32_t v) { write(va, &v, 4u); }
    void write64(uint64_t va, uint64_t v) { write(va, &v, 8u); }
    uint32_t read32(uint64_t va) const {
        uint32_t v = 0;
        read(va, &v, 4u);
        return v;
    }
};

static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
    auto *tm = static_cast<TestMem *>(ctx);
    uint64_t va = vpn << 12;
    if (!tm->in_range(va, 4096u)) return false;
    out->host_ptr = tm->buf.data() + (va - TestMem::kBase);
    out->phys_addr = va;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out->cache_attr = 1u;
    out->valid = true;
    return true;
}

struct vulkend_mem *make_vulkend_mem(TestMem &tm) {
    vulkend_mem_ops_t ops{};
    ops.lookup_page = lookup_page;
    struct vulkend_mem *m = vulkend_mem_create(&ops, &tm);
    CHECK(m != nullptr);
    return m;
}

static uint32_t f32_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4u);
    return u;
}

static uint64_t enc_nop_end() {
    const NterpOpMeta &m = kNterpOpMeta[NTERP_OP_NOP];
    return m.value | (0xFULL << 59);
}

static uint64_t enc_iadd_u32(uint8_t dst, uint8_t s0, uint8_t s1) {
    const NterpOpMeta &m = kNterpOpMeta[NTERP_OP_IADD_u32];
    uint64_t r = m.value;
    r |= (static_cast<uint64_t>(dst) << 40) | (3ULL << 46);
    r |= (static_cast<uint64_t>(s0) << 0) | (static_cast<uint64_t>(s1) << 8);
    return r;
}

static uint64_t enc_mov_i32(uint8_t dst, uint8_t s0) {
    const NterpOpMeta &m = kNterpOpMeta[NTERP_OP_MOV_i32];
    uint64_t r = m.value;
    r |= (static_cast<uint64_t>(dst) << 40) | (3ULL << 46);
    r |= (static_cast<uint64_t>(s0) << 0);
    return r;
}

static uint64_t enc_load_i128(uint8_t sr, uint8_t addr_reg) {
    const NterpOpMeta &m = kNterpOpMeta[NTERP_OP_LOAD_i128];
    uint64_t r = m.value;
    r |= (static_cast<uint64_t>(sr) << 40);
    r |= (static_cast<uint64_t>(0x40u | addr_reg) << 0);
    return r;
}

static uint64_t enc_store_i128_end(uint8_t sr, uint8_t addr_reg) {
    const NterpOpMeta &m = kNterpOpMeta[NTERP_OP_STORE_i128];
    uint64_t r = m.value;
    r |= (static_cast<uint64_t>(sr) << 40);
    r |= (static_cast<uint64_t>(0x40u | addr_reg) << 0);
    r |= (0xFULL << 59);
    return r;
}

void test_afbc_subregion_preserve() {
    TestMem tm;
    vulkend_mem *mem = make_vulkend_mem(tm);
    const uint32_t W = 32u, H = 32u;
    const uint64_t afbc_va = TestMem::kBase + 0x10000ULL;
    const uint64_t fbd_va = TestMem::kBase + 0x4000ULL;

    /* Encode initial 32x32 green image (0, 255, 0, 255) into AFBC tiled-header YTR. */
    std::vector<uint8_t> init_lin(W * H * 4u, 0u);
    for (uint32_t i = 0; i < W * H; ++i) {
        init_lin[i * 4u + 0u] = 0u;
        init_lin[i * 4u + 1u] = 255u;
        init_lin[i * 4u + 2u] = 0u;
        init_lin[i * 4u + 3u] = 255u;
    }
    vulkend_afbc_desc_t desc{};
    desc.width = W;
    desc.height = H;
    desc.bpp = 4u;
    desc.sb_size = VULKEND_AFBC_SB_16X16;
    desc.ytr = true;
    desc.tiled_headers = true;
    size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
    CHECK(vulkend_afbc_calc_layout(&desc, &hdr_bytes, &body_off, &total_bytes) == VULKEND_FAULT_NONE);
    std::vector<uint8_t> enc(total_bytes, 0u);
    CHECK(vulkend_afbc_encode(&desc, init_lin.data(), W * 4u, enc.data(), enc.size()) == VULKEND_FAULT_NONE);
    tm.write(afbc_va, enc.data(), enc.size());

    /* Build FBP (64B) + Padding (64B) + RTD0 (64B) with sub-region bbox [16..31, 16..31],
     * clean_write=1, and red clear color (R=255, G=0, B=0, A=255). */
    uint32_t fbp[16] = {};
    fbp[8] = ((H - 1u) << 16) | (W - 1u);
    fbp[9] = (16u << 16) | 16u;       /* min_y=16, min_x=16 */
    fbp[10] = (31u << 16) | 31u;      /* max_y=31, max_x=31 */
    fbp[11] = 0u;                     /* rt_count = ((fbp[11] >> 8) & 0xF) + 1 = 1 */
    tm.write(fbd_va, fbp, sizeof(fbp));

    uint32_t rtd[16] = {};
    rtd[0] = (1u << 26);              /* int_fmt = 1 (R8G8B8A8) */
    rtd[1] = (1u << 0) |              /* write_en = 1 */
             (19u << 3) |             /* wb_fmt = 19 (R8G8B8A8_UNORM) */
             (13u << 8) |             /* blk_fmt = 13 (AFBC Tiled Headers) */
             (1u << 31);              /* clean_write = 1 */
    rtd[2] = 1u;                      /* afbc_ytr = 1 */
    rtd[8] = static_cast<uint32_t>(afbc_va & 0xFFFFFFFFu);
    rtd[9] = static_cast<uint32_t>(afbc_va >> 32);
    rtd[10] = 1024u;
    rtd[11] = static_cast<uint32_t>(body_off);
    rtd[12] = 0xFF0000FFu;            /* clear RGBA = (255, 0, 0, 255) */
    tm.write(fbd_va + 128ULL, rtd, sizeof(rtd));

    nterp_csf_gfx_clear_queues();
    CHECK(nterp_csf_gfx_exec_fragment(mem, 0u, fbd_va, 0));

    std::vector<uint8_t> out_enc(total_bytes, 0u);
    tm.read(afbc_va, out_enc.data(), out_enc.size());
    std::vector<uint8_t> out_lin(W * H * 4u, 0u);
    CHECK(vulkend_afbc_decode(&desc, out_enc.data(), out_enc.size(), out_lin.data(), W * 4u) == VULKEND_FAULT_NONE);

    /* Pixel (0, 0) outside bbox [16..31, 16..31] MUST remain green (0, 255, 0, 255). */
    CHECK(out_lin[0] == 0u && out_lin[1] == 255u && out_lin[2] == 0u && out_lin[3] == 255u);
    /* Pixel (20, 20) inside bbox MUST be cleared to red (255, 0, 0, 255). */
    size_t in_off = (20u * W + 20u) * 4u;
    CHECK(out_lin[in_off + 0u] == 255u && out_lin[in_off + 1u] == 0u &&
          out_lin[in_off + 2u] == 0u && out_lin[in_off + 3u] == 255u);

    vulkend_mem_destroy(mem);
    std::printf("[PASS] test_afbc_subregion_preserve\n");
}

void test_depth_clamp_mode_d32_sfloat() {
    auto run_with_mode = [](uint32_t clamp_mode) -> float {
        TestMem tm;
        vulkend_mem *mem = make_vulkend_mem(tm);
        const uint64_t fbd_va   = TestMem::kBase + 0x4000ULL;
        const uint64_t zs_va    = TestMem::kBase + 0x8000ULL;
        const uint64_t ds_va    = TestMem::kBase + 0x2000ULL;
        const uint64_t tiler_va = TestMem::kBase + 0x3000ULL;
        const uint64_t pos_va   = TestMem::kBase + 0x3400ULL;
        const uint64_t frag_va  = TestMem::kBase + 0x3800ULL;
        const uint64_t fau_va   = TestMem::kBase + 0x3A00ULL;
        const uint64_t vbuf_va  = TestMem::kBase + 0x3C00ULL;

        /* 3 screen-space triangle vertices covering [0..4, 0..4] with z = -0.25f (outside [0,1] and [0.25,0.75]). */
        const float verts[12] = {
            -1.0f, -1.0f, -0.25f, 1.0f,
             9.0f, -1.0f, -0.25f, 1.0f,
            -1.0f,  9.0f, -0.25f, 1.0f,
        };
        tm.write(vbuf_va, verts, sizeof(verts));

        /* FAU: u0:u1 = vbuf_va, u2:u3 = kNterpGfxPosBufVaBase. */
        tm.write32(fau_va + 0u,  static_cast<uint32_t>(vbuf_va & 0xFFFFFFFFu));
        tm.write32(fau_va + 4u,  static_cast<uint32_t>(vbuf_va >> 32));
        tm.write32(fau_va + 8u,  static_cast<uint32_t>(kNterpGfxPosBufVaBase & 0xFFFFFFFFu));
        tm.write32(fau_va + 12u, static_cast<uint32_t>(kNterpGfxPosBufVaBase >> 32));

        /* Position shader: copy 16B vertex from vbuf_va + r60*16 to kNterpGfxPosBufVaBase + r59. */
        const uint64_t pos_code[10] = {
            enc_iadd_u32(8u, 0x40u | 60u, 0x40u | 60u),  /* r8 = r60 * 2 */
            enc_iadd_u32(8u, 0x40u | 8u,  0x40u | 8u),   /* r8 = r60 * 4 */
            enc_iadd_u32(8u, 0x40u | 8u,  0x40u | 8u),   /* r8 = r60 * 8 */
            enc_iadd_u32(8u, 0x40u | 8u,  0x40u | 8u),   /* r8 = r60 * 16 */
            enc_iadd_u32(4u, 0x80u, 0x40u | 8u),         /* r4 = u0 + r8 */
            enc_mov_i32(5u, 0x81u),                      /* r5 = u1 */
            enc_load_i128(0u, 4u),                       /* r0..r3 = *(vbuf + r60*16) */
            enc_iadd_u32(6u, 0x82u, 0x40u | 59u),        /* r6 = u2 + r59 */
            enc_mov_i32(7u, 0x83u),                      /* r7 = u3 */
            enc_store_i128_end(0u, 6u),                  /* *(pos_buf + r59) = r0..r3 */
        };
        tm.write(pos_va, pos_code, sizeof(pos_code));
        tm.write64(frag_va, enc_nop_end());

        /* Depth/Stencil descriptor: depth_write=1 (bit 27), depth_func=7 Always (bits 31:29),
         * depth_clamp_mode = clamp_mode (bits 24:23), depth_cull_enable = 0 (bit 22). */
        uint32_t ds[8] = {};
        ds[4] = (clamp_mode << 23) | (1u << 27) | (7u << 29);
        tm.write(ds_va, ds, sizeof(ds));

        /* FBP (64B) + Padding (64B) + ZS Extension (64B). */
        uint32_t fbp[16] = {};
        fbp[8] = (3u << 16) | 3u;   /* 4x4 */
        fbp[10] = (3u << 16) | 3u;  /* max_y=3, max_x=3 */
        fbp[12] = (1u << 21) | (1u << 18); /* has_zs_ext = 1, z_write_en = 1 */
        fbp[13] = f32_to_u32(0.5f); /* clear depth = 0.5f */
        fbp[14] = static_cast<uint32_t>(tiler_va & 0xFFFFFFFFu);
        fbp[15] = static_cast<uint32_t>(tiler_va >> 32);
        tm.write(fbd_va, fbp, sizeof(fbp));

        uint32_t zse[16] = {};
        zse[0] = 14u | (2u << 4);   /* zs_fmt = 14 (D32_SFLOAT), zs_blk_fmt = 2 (Linear) */
        zse[8] = static_cast<uint32_t>(zs_va & 0xFFFFFFFFu);
        zse[9] = static_cast<uint32_t>(zs_va >> 32);
        zse[10] = 4u * 4u;          /* row_stride = 16 */
        tm.write(fbd_va + 128ULL, zse, sizeof(zse));

        nterp_csf_gfx_clear_queues();

        csffw_emu_state st{};
        st.cshwif_regs[8]  = static_cast<uint32_t>(fau_va & 0xFFFFFFFFu);
        st.cshwif_regs[9]  = (2u << 24) | static_cast<uint32_t>(fau_va >> 32); /* 2 x 64-bit FAU slots = 4 words */
        st.cshwif_regs[32] = 0u;
        st.cshwif_regs[33] = 3u; /* vertex_count = 3 */
        st.cshwif_regs[34] = 1u; /* instance_count = 1 */
        st.cshwif_regs[40] = static_cast<uint32_t>(tiler_va & 0xFFFFFFFFu);
        st.cshwif_regs[41] = static_cast<uint32_t>(tiler_va >> 32);
        st.cshwif_regs[42] = 0u;
        st.cshwif_regs[43] = (3u << 16) | 3u;
        st.cshwif_regs[44] = f32_to_u32(0.25f);
        st.cshwif_regs[45] = f32_to_u32(0.75f);
        st.cshwif_regs[52] = static_cast<uint32_t>(ds_va & 0xFFFFFFFFu);
        st.cshwif_regs[53] = static_cast<uint32_t>(ds_va >> 32);
        st.cshwif_regs[56] = 8u; /* non-indexed TRIANGLES */

        MaliCsfGpuRunInfo info{};
        info.insn = 0x0600000000000000ULL;
        valhall_decoded_dispatch dec{};
        dec.shader_va = pos_va;
        dec.frag_shader_va = frag_va;
        CHECK(nterp_csf_gfx_queue_idvs(&st, &info, &dec, mem, 0));
        CHECK(nterp_csf_gfx_exec_fragment(mem, 0u, fbd_va, 0));

        float out_z = -999.0f;
        tm.read(zs_va, &out_z, 4u);
        vulkend_mem_destroy(mem);
        return out_z;
    };

    float z_none   = run_with_mode(0u); /* None: preserves -0.25 */
    float z_unit   = run_with_mode(1u); /* [0,1]: clamps -0.25 -> 0.0 */
    float z_bounds = run_with_mode(2u);
    std::fprintf(stderr, "z_none=%.3f z_unit=%.3f z_bounds=%.3f\n", z_none, z_unit, z_bounds); /* Bounds: clamps -0.25 -> 0.25 */
    CHECK(std::fabs(z_none - (-0.25f)) < 1e-6f);
    CHECK(std::fabs(z_unit - 0.0f) < 1e-6f);
    CHECK(std::fabs(z_bounds - 0.25f) < 1e-6f);
    std::printf("[PASS] test_depth_clamp_mode_d32_sfloat (none=%.3f, unit=%.3f, bounds=%.3f)\n",
                z_none, z_unit, z_bounds);
}

void test_1d_workgroup_fast_path() {
    TestMem tm;
    vulkend_mem *mem = make_vulkend_mem(tm);
    uint64_t code[1] = { enc_nop_end() };
    vulkend_dispatch_ctx_t d{};
    d.mem = mem;
    d.gpu_arch = 11u;
    d.code = reinterpret_cast<const uint8_t *>(code);
    d.code_bytes = sizeof(code);
    d.wg_count[0] = 2u; d.wg_count[1] = 1u; d.wg_count[2] = 1u;
    d.wg_size[0] = 32u; d.wg_size[1] = 1u; d.wg_size[2] = 1u;
    NterpVulkendAdapter adapter{};
    CHECK(adapter.execute_dispatch(&d) == 0);
    vulkend_mem_destroy(mem);
    std::printf("[PASS] test_1d_workgroup_fast_path\n");
}

} // namespace

int main() {
    test_afbc_subregion_preserve();
    test_depth_clamp_mode_d32_sfloat();
    test_1d_workgroup_fast_path();
    std::printf("ALL 3 v64 REGRESSION TESTS PASSED.\n");
    return 0;
}
