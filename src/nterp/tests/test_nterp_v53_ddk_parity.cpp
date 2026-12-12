/*
 * Regression tests for Checkpoint v53 ARM DDK r54p3 live shader parity fixes:
 *
 * 1. MOV_IMM.i32 half-register write masks (.h0 / .h1 / full32):
 *    Observed in DDK r54p3's compiled fragment shader for dEQP-VK.api.smoke.triangle
 *    (0x80000000a700):
 *      00: 69108000000000c0  MOV_IMM.i32 r0.h1 = 0x00000000 (dest_width=2 -> high 16b)
 *      08: 0110c13c003c00c0  MOV_IMM.i32 r1    = 0x3c003c00 (dest_width=3 -> full 32b)
 *      10: 4910403c003c00c0  MOV_IMM.i32 r0.h0 = 0x3c003c00 (dest_width=1 -> low 16b)
 *    In Valhall (v9-v14), bits [47:46] encode a 2-bit packed half-register write mask
 *    on MOV_IMM.i32 (opcode 405, dest_width_bit=46, dest_width_w=2): 1 writes bits [15:0]
 *    preserving [31:16], 2 writes bits [31:16] preserving [15:0], 3 writes all 32 bits.
 *
 * 2. LD_TEX_IMM linear RGBA8 texture load:
 *    Observed in DDK r54p3's 18-instruction internal image/buffer copy-blit compute shader
 *    (0x80000000c300 / 0x80000000c580) across api.smoke.compute, push_constant.overwrite,
 *    ubo.std140.bool.*, and clear_color_image.*a1b5g5r5*:
 *      78: 0866802836044743  LD_TEX_IMM dst=r0, srcs=[r3 (y<<16|x), r7 (z/lod)]
 *      80: 5071404836460044  ST_CVT     dst=r0, addr=r4:r5
 *    LD_TEX_IMM reads texel coordinates from src[0] (packed y<<16|x) and src[1] (z/lod),
 *    resolves the Mali v10 texture + plane descriptor via SRT, and unpacks the texel
 *    without treating src[0]:src[1] as a 64-bit memory VA.
 *
 * 3. RUN_COMPUTE srt_sel / spd_sel register-pair selection:
 *    In CSF v10+ RUN_COMPUTE (opcode 0x04), bits [41:40] select the SRT register pair
 *    r[2*srt_sel : 2*srt_sel+1] and bits [43:42] select the SPD register pair
 *    r[16+2*spd_sel : 16+2*spd_sel+1]. DDK r54p3 uses srt_sel=3 (r6:r7) and spd_sel=3
 *    (r22:r23) (raw=0x0400ff0000000001), whereas PanVK uses slot 0 (r0:r1 / r16:r17).
 */

#include "nterp/nterp_csf_bridge.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "vulkend/vulkend_mem.h"
#include "lifted_csffw.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace nterp;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

struct TestMem {
    static constexpr uint64_t kBase = 0x10000000ULL;
    static constexpr size_t kSize = 0x40000u;
    std::vector<uint8_t> mem;
    TestMem() : mem(kSize, 0u) {}

    void *ptr(uint64_t va) {
        if (va < kBase || va >= kBase + kSize) return nullptr;
        return mem.data() + (va - kBase);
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
        out->fault_level = 0u;
        return true;
    }

    static void *translate_va(uint64_t va, size_t len, void *ctx) {
        auto *self = static_cast<TestMem *>(ctx);
        if (va < kBase || va + len > kBase + kSize) return nullptr;
        return self->mem.data() + (va - kBase);
    }
};

static void test_mov_imm_dest_width_masks() {
    TestMem tm;
    vulkend_mem_ops_t ops{};
    ops.lookup_page = TestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &tm);
    CHECK(mem != nullptr);

    const uint64_t insns[] = {
        0x69108000000000c0ULL, /* MOV_IMM.i32 r0.h1 = 0x00000000 (dest_width=2) */
        0x0110c13c003c00c0ULL, /* MOV_IMM.i32 r1    = 0x3c003c00 (dest_width=3) */
        0x4910403c003c00c0ULL, /* MOV_IMM.i32 r0.h0 = 0x3c003c00 (dest_width=1) */
        0x7800c00000000000ULL, /* NOP (end) */
    };

    NterpVulkendAdapter adapter;
    NterpDecodedShader shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(insns), sizeof(insns), 10u, &shader) == 0);

    vulkend_dispatch_ctx_t dctx{};
    dctx.mem = mem;
    dctx.gpu_arch = 10u;
    dctx.code = reinterpret_cast<const uint8_t *>(insns);
    dctx.code_bytes = sizeof(insns);

    NterpWarpState warp{};
    warp.init(10u, 16u);
    warp.active_mask = 1u;
    warp.gpr[0][0] = 0xDEADBEEFu;
    warp.gpr[0][1] = 0xCAFEBABEu;

    NterpGfxStageCtx gctx{};
    gctx.stage = NterpGfxStageCtx::Stage::FRAGMENT;
    int rc = adapter.execute_graphics_warp(&dctx, shader, warp, &gctx);
    CHECK(rc == 0);
    CHECK(warp.gpr[0][0] == 0x00003c00u);
    CHECK(warp.gpr[0][1] == 0x3c003c00u);

    vulkend_mem_destroy(mem);
    std::printf("[PASS] test_mov_imm_dest_width_masks\n");
}

static void test_ld_tex_imm_linear_rgba8() {
    TestMem tm;
    vulkend_mem_ops_t ops{};
    ops.lookup_page = TestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &tm);
    CHECK(mem != nullptr);

    const uint64_t srt_va = TestMem::kBase + 0x1000ULL;
    const uint64_t tbl_va = TestMem::kBase + 0x2000ULL;
    const uint64_t plane_va = TestMem::kBase + 0x3000ULL;
    const uint64_t img_va = TestMem::kBase + 0x4000ULL;

    /* Instruction 0x0866802836044743 encodes table=4, tex_idx=0 -> 16-byte SRT entry 4. */
    uint32_t *srt = static_cast<uint32_t *>(tm.ptr(srt_va));
    srt[4 * 4 + 0] = static_cast<uint32_t>(tbl_va & 0xFFFFFFFFu);
    srt[4 * 4 + 1] = static_cast<uint32_t>(tbl_va >> 32);

    /* Mali v10 Texture descriptor (specs/csf/v10.xml): 4x4 linear, RGBA8_UNORM (fmt=19, swiz=RGBA). */
    const uint32_t fmt22 = (19u << 12) | 0x688u;
    uint32_t *tex = static_cast<uint32_t *>(tm.ptr(tbl_va));
    tex[0] = 2u | (fmt22 << 10);
    tex[1] = 3u | (3u << 16); /* width-1=3, height-1=3 */
    tex[2] = 0u;
    tex[3] = 0u;
    tex[4] = static_cast<uint32_t>(plane_va & 0xFFFFFFFFu);
    tex[5] = static_cast<uint32_t>(plane_va >> 32);

    /* Mali v10 Generic Plane descriptor: linear (clump_ord=0), 4 bpp, row_stride=16. */
    uint32_t *plane = static_cast<uint32_t *>(tm.ptr(plane_va));
    plane[0] = (1u << 4) | (2u << 24);
    plane[2] = static_cast<uint32_t>(img_va & 0xFFFFFFFFu);
    plane[3] = static_cast<uint32_t>(img_va >> 32);
    plane[4] = 16u;

    /* Pixel (x=2, y=1) = R=0xFF, G=0x00, B=0x80, A=0xFF (little-endian 0xFF8000FF). */
    uint32_t *pixels = static_cast<uint32_t *>(tm.ptr(img_va));
    pixels[1 * 4 + 2] = 0xFF8000FFu;

    const uint64_t insns[] = {
        0x0866802836044743ULL, /* LD_TEX_IMM dst=r0, srcs=[r3, r7] */
        0x7800c00000000000ULL, /* NOP */
    };

    NterpVulkendAdapter adapter;
    NterpDecodedShader shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(insns), sizeof(insns), 10u, &shader) == 0);

    vulkend_dispatch_ctx_t dctx{};
    dctx.mem = mem;
    dctx.gpu_arch = 10u;
    dctx.srt_va = srt_va;
    dctx.code = reinterpret_cast<const uint8_t *>(insns);
    dctx.code_bytes = sizeof(insns);

    NterpWarpState warp{};
    warp.init(10u, 16u);
    warp.active_mask = 1u;
    warp.specials.resource_table_pointer = srt_va;
    warp.gpr[0][3] = (1u << 16) | 2u; /* y=1, x=2 */
    warp.gpr[0][7] = 0u;

    NterpGfxStageCtx gctx{};
    gctx.stage = NterpGfxStageCtx::Stage::FRAGMENT;
    int rc = adapter.execute_graphics_warp(&dctx, shader, warp, &gctx);
    CHECK(rc == 0);
    CHECK(adapter.last_fault == NTERP_FAULT_NONE);
    /* Verify exact 32-bit texel at (x=2, y=1) was loaded into r0 without treating src[0]:src[1] as a VA. */
    CHECK(warp.gpr[0][0] == 0xFF8000FFu);

    vulkend_mem_destroy(mem);
    std::printf("[PASS] test_ld_tex_imm_linear_rgba8 (r0=%08x r1=%08x r2=%08x r3=%08x)\n",
                warp.gpr[0][0], warp.gpr[0][1], warp.gpr[0][2], warp.gpr[0][3]);
}

static void test_run_compute_spd_srt_selectors() {
    TestMem tm;
    struct csffw_emu_state st{};
    csffw_emu_state_init(&st);
    csffw_emu_set_va_translator(&st, TestMem::translate_va, &tm);

    const uint64_t shader_va = TestMem::kBase + 0x8000ULL;
    const uint64_t spd_va = TestMem::kBase + 0x6000ULL;
    const uint64_t srt_va = TestMem::kBase + 0x5000ULL;

    uint64_t *code = static_cast<uint64_t *>(tm.ptr(shader_va));
    code[0] = 0x7800c00000000000ULL;

    uint32_t *spd = static_cast<uint32_t *>(tm.ptr(spd_va));
    spd[0] = 0x00000001u;
    spd[2] = static_cast<uint32_t>(shader_va & 0xFFFFFFFFu);
    spd[3] = static_cast<uint32_t>(shader_va >> 32);

    /* DDK r54p3 places SRT in r6:r7 (srt_sel=3) and SPD in r22:r23 (spd_sel=3). */
    st.cshwif_regs[6] = static_cast<uint32_t>(srt_va & 0xFFFFFFFFu);
    st.cshwif_regs[7] = static_cast<uint32_t>(srt_va >> 32);
    st.cshwif_regs[22] = static_cast<uint32_t>(spd_va & 0xFFFFFFFFu);
    st.cshwif_regs[23] = static_cast<uint32_t>(spd_va >> 32);
    st.cshwif_regs[33] = 0u;
    st.cshwif_regs[37] = 1u;
    st.cshwif_regs[38] = 1u;
    st.cshwif_regs[39] = 1u;

    const uint64_t cs_va = TestMem::kBase + 0x1000ULL;
    uint64_t *cs = static_cast<uint64_t *>(tm.ptr(cs_va));
    cs[0] = 0x0400ff0000000001ULL; /* RUN_COMPUTE srt_sel=3, spd_sel=3 */
    cs[1] = 0x0000000000000000ULL; /* NOP */

    struct Capture { uint64_t spd = 0; uint64_t srt = 0; } cap{};
    csffw_emu_set_gpu_run_hook(
        &st,
        [](struct csffw_emu_state *, const MaliCsfGpuRunInfo *info, void *ud) {
            auto *c = static_cast<Capture *>(ud);
            c->spd = info->spd_va;
            c->srt = info->srdt_va;
        },
        &cap);

    csffw_emu_execute_ring(&st, cs_va, 16u, 64u);
    CHECK(cap.spd == spd_va);
    CHECK(cap.srt == srt_va);
    std::printf("[PASS] test_run_compute_spd_srt_selectors\n");
}

} // namespace

int main() {
    test_mov_imm_dest_width_masks();
    test_ld_tex_imm_linear_rgba8();
    test_run_compute_spd_srt_selectors();
    std::printf("ALL v53 DDK parity tests PASSED.\n");
    return 0;
}
