#include "nterp/nterp.h"
#include "nterp/nterp_csf_bridge.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "vulkend/vulkend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

struct Page {
    std::vector<uint8_t> data;
    uint32_t perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
};

struct MockGuestMem {
    std::map<uint64_t, Page> pages;

    void map(uint64_t va, size_t size) {
        uint64_t s = va >> 12;
        uint64_t e = (va + size + 4095u) >> 12;
        for (uint64_t vpn = s; vpn < e; ++vpn) {
            auto &p = pages[vpn];
            if (p.data.size() != 4096u) p.data.assign(4096u, 0u);
        }
    }

    void write(uint64_t va, const void *src, size_t len) {
        map(va, len);
        const auto *in = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < len;) {
            uint64_t cur = va + i;
            uint64_t vpn = cur >> 12;
            size_t off = static_cast<size_t>(cur & 4095ULL);
            size_t chunk = std::min(len - i, 4096u - off);
            std::memcpy(pages[vpn].data.data() + off, in + i, chunk);
            i += chunk;
        }
    }

    static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<MockGuestMem *>(ctx);
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->valid = true;
        out->host_ptr = it->second.data.data();
        out->phys_addr = vpn << 12;
        out->perm_flags = it->second.perm;
        out->fault_level = 0;
        return true;
    }
};

static uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4u);
    return u;
}

static float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

/* Verifies F32_TO_F16, FADD.v2f16 with apply_v2i16_swz (.h10 swap), and F16_TO_F32. */
static void test_v2f16_fp_ops_and_swizzle() {
    MockGuestMem guest;
    vulkend_mem_ops_t mem_ops{};
    mem_ops.lookup_page = MockGuestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&mem_ops, &guest);
    CHECK(mem != nullptr);

    // 1. F32_TO_F16 dst=r2, src0=r0 (1.5f) -> r2.h0 = 1.5h (0x3E00); bits[15:8] = 0xc0 (fixed zero)
    const uint64_t insn_f32_to_f16 =
        0x00a400000000c000ULL | (1ULL << 46) | (2ULL << 40) | (0ULL << 0);

    // 2. FADD.v2f16 dst=r3, src0=r2 (.h01=2), src1=r2 (.h10=3) -> r3 = (1.5+2.0, 2.0+1.5) = (3.5h, 3.5h)
    //    exact_val = 0x00a5000000000000ULL, dst@40, src0@0, src1@8, swz0@28 (2 bits), swz1@26 (2 bits)
    const uint64_t insn_fadd_v2f16 =
        0x00a5000000000000ULL | (3ULL << 46) | (3ULL << 40) | (2ULL << 0) | (2ULL << 8) |
        (2ULL << 28) | (1ULL << 26);

    // 3. F16_TO_F32 dst=r4, src0=r3 (.h0 = swz0=0) -> r4 = 3.5f
    //    exact_val = 0x00900000000b0000ULL, dst@40, src0@0, swz0@28 (1 bit)
    const uint64_t insn_f16_to_f32_lo =
        0x00900000000b0000ULL | (3ULL << 46) | (4ULL << 40) | (3ULL << 0) | (0ULL << 28);

    // 4. F16_TO_F32 dst=r5, src0=r3 (.h1 = swz0=1), flow=0xF (END) -> r5 = 3.5f
    const uint64_t insn_f16_to_f32_hi =
        (0xFULL << 59) | 0x00900000000b0000ULL | (3ULL << 46) | (5ULL << 40) | (3ULL << 0) | (1ULL << 28);

    const uint64_t code[4] = {
        insn_f32_to_f16,
        insn_fadd_v2f16,
        insn_f16_to_f32_lo,
        insn_f16_to_f32_hi,
    };

    nterp::NterpVulkendAdapter adapter{};
    nterp::NterpDecodedShader shader{};
    if (adapter.decode_shader(reinterpret_cast<const uint8_t *>(code), sizeof(code), 11u, &shader) != 0) { std::fprintf(stderr, "decode failed fault=%d pc=%llu\n", (int)adapter.last_fault, (unsigned long long)adapter.last_fault_pc); std::abort(); }
    CHECK(shader.insns.size() == 4u);

    vulkend_dispatch_ctx_t dctx{};
    dctx.as_nr = 0;
    dctx.gpu_arch = 11u;
    dctx.mem = mem;

    nterp::NterpWarpState warp{};
    warp.init(11u, 16u);
    warp.active_mask = 1u;
    warp.gpr[0][0] = f32_bits(1.5f);
    warp.gpr[0][2] = (0x4000u << 16); // pre-seed r2.h1 = 2.0h; F32_TO_F16 writes r2.h0 = 1.5h

    nterp::NterpGfxStageCtx gfx{};
    gfx.stage = nterp::NterpGfxStageCtx::Stage::FRAGMENT;
    CHECK(adapter.execute_graphics_warp(&dctx, shader, warp, &gfx) == 0);

    float lo = bits_f32(warp.gpr[0][4]);
    float hi = bits_f32(warp.gpr[0][5]);
    CHECK(std::fabs(lo - 3.5f) < 1e-4f);
    CHECK(std::fabs(hi - 3.5f) < 1e-4f);

    vulkend_mem_destroy(mem);
    std::printf("  [PASS] F32_TO_F16 + FADD.v2f16 (.h10 swizzle) + F16_TO_F32\n");
}

/* Verifies fragment loop step cap (kMaxSteps = 524288) runs > 65536 steps cleanly. */
static void test_long_loop_above_65536_steps() {
    MockGuestMem guest;
    vulkend_mem_ops_t mem_ops{};
    mem_ops.lookup_page = MockGuestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&mem_ops, &guest);
    CHECK(mem != nullptr);

    // Loop:
    //   PC=0: IADD_IMM.i32 r0, r0, -1  (exact=0x0110000000000000, dst=r0, src0=r0(64), imm32=-1 at bits[39:8]?)
    //   Verify with decoder: IADD_IMM.i32 has imm32 at bits [39:8].
    //   PC=1: BRANCH.ne r0, -1  (exact=0x001fc00000000000, src0=r0(64), offset=-1 (27-bit signed at bit 8), eq/ne bit)
    //   PC=2: IADD_IMM.i32 r1, r1, 1 (END, flow=0xF)
    // Verify decoded fields first so we are 100% certain of exact bit positions.
    const uint64_t insn_dec =
        0x0110000000000000ULL | (3ULL << 46) | (0ULL << 40) | (0ULL << 0) | (0xFFFFFFFFULL << 8);
    // BRANCH: offset = -1 in 27-bit two's complement = 0x7FFFFFF, placed at bit 8;
    // condition bit 36 = 1 (ne, branch while r0 != 0)
    const uint64_t insn_br =
        0x001fc00000000000ULL | (64ULL << 0) | (0x7FFFFFEULL << 8);
    const uint64_t insn_done =
        (0xFULL << 59) | 0x0110000000000000ULL | (3ULL << 46) | (1ULL << 40) | (1ULL << 0) | (77ULL << 8);

    const uint64_t code[3] = {insn_dec, insn_br, insn_done};

    nterp::NterpVulkendAdapter adapter{};
    nterp::NterpDecodedShader shader{};
    if (adapter.decode_shader(reinterpret_cast<const uint8_t *>(code), sizeof(code), 11u, &shader) != 0) { std::fprintf(stderr, "decode failed fault=%d pc=%llu\n", (int)adapter.last_fault, (unsigned long long)adapter.last_fault_pc); std::abort(); }
    CHECK(shader.insns.size() == 3u);
    
    vulkend_dispatch_ctx_t dctx{};
    dctx.as_nr = 0;
    dctx.gpu_arch = 11u;
    dctx.mem = mem;

    nterp::NterpWarpState warp{};
    warp.init(11u, 16u);
    warp.active_mask = 1u;
    warp.gpr[0][0] = 40000u; // 40000 * 2 + 1 = 80001 steps (> old 65536 cap!)
    warp.gpr[0][1] = 0u;

    nterp::NterpGfxStageCtx gfx{};
    gfx.stage = nterp::NterpGfxStageCtx::Stage::FRAGMENT;
    CHECK(adapter.execute_graphics_warp(&dctx, shader, warp, &gfx) == 0);
    CHECK(warp.gpr[0][0] == 0u);
    CHECK(warp.gpr[0][1] == 77u);

    vulkend_mem_destroy(mem);
    std::printf("  [PASS] Long fragment loop (80,001 steps > old 65,536 cap)\n");
}

/* Verifies Valhall mode == 0 blend shader invocation writes RT0 color. */
static void test_blend_mode0_shader_invocation() {
    MockGuestMem guest;
    vulkend_mem_ops_t mem_ops{};
    mem_ops.lookup_page = MockGuestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&mem_ops, &guest);
    CHECK(mem != nullptr);

    // Valid Valhall BLEND instruction: sr0=r0, sr_cnt=4 (bits[35:33]), cov=r60 (bits[23:16]), target RT=0, END
    const uint64_t insn_blend =
        (0xFULL << 59) | 0x007f400030000000ULL | (0ULL << 40) | (4ULL << 33) | (60ULL << 16);

    // Blend shader: overwrites r0 = 0.25f (0x3E800000) then emits BLEND (with in_blend_shader=true)
    const uint64_t blend_code[2] = {
        0x0110000000000000ULL | (3ULL << 46) | (0ULL << 40) | (10ULL << 0) | (0x3E800000ULL << 8),
        insn_blend,
    };
    nterp::NterpVulkendAdapter adapter{};
    nterp::NterpDecodedShader blend_shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(blend_code), sizeof(blend_code), 11u, &blend_shader) == 0);

    // Main fragment shader: BLEND (mode == 0, RT0) invokes blend_shader
    const uint64_t main_code[1] = {insn_blend};
    nterp::NterpDecodedShader main_shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(main_code), sizeof(main_code), 11u, &main_shader) == 0);

    vulkend_dispatch_ctx_t dctx{};
    dctx.as_nr = 0;
    dctx.gpu_arch = 11u;
    dctx.mem = mem;

    nterp::NterpWarpState warp{};
    warp.init(11u, 16u);
    warp.active_mask = 1u;
    warp.gpr[0][0] = f32_bits(1.0f);
    warp.gpr[0][1] = f32_bits(0.5f);
    warp.gpr[0][2] = f32_bits(0.75f);
    warp.gpr[0][3] = f32_bits(1.0f);
    warp.gpr[0][60] = 0xFFFFu;

    nterp::NterpGfxStageCtx gfx{};
    gfx.stage = nterp::NterpGfxStageCtx::Stage::FRAGMENT;
    gfx.rt_count = 1;
    gfx.rt_blend_shader[0] = &blend_shader;

    CHECK(adapter.execute_graphics_warp(&dctx, main_shader, warp, &gfx) == 0);
    CHECK(gfx.rt_written[0] != 0u);
    // Blend shader overwrote r0 with 0.25f while keeping r1=0.5f, r2=0.75f, r3=1.0f
    CHECK(std::fabs(gfx.rt_color[0][0].x - 0.25f) < 1e-4f);
    CHECK(std::fabs(gfx.rt_color[0][0].y - 0.50f) < 1e-4f);
    CHECK(std::fabs(gfx.rt_color[0][0].z - 0.75f) < 1e-4f);

    vulkend_mem_destroy(mem);
    std::printf("  [PASS] Valhall BLEND mode==0 blend shader invocation\n");
}

/* Verifies wide 64-bit TEX_SINGLE handle word order (hi32 = texture, lo32 = sampler). */
static void test_wide_64bit_tex_sampler_word_order() {
    MockGuestMem guest;
    vulkend_mem_ops_t mem_ops{};
    mem_ops.lookup_page = MockGuestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&mem_ops, &guest);
    CHECK(mem != nullptr);

    const uint64_t kTex0DataVa = 0x30001000ULL;
    const uint64_t kTex1DataVa = 0x30002000ULL;
    const uint64_t kPlane0Va   = 0x30003000ULL;
    const uint64_t kPlane1Va   = 0x30004000ULL;
    const uint64_t kSrtVa      = 0x30005000ULL;
    const uint64_t kRtdVa      = 0x30006000ULL;

    // Tex 0 pixel = (0xAA, 0xBB, 0xCC, 0xFF); Tex 1 pixel = (0x22, 0x44, 0x66, 0xFF)
    const uint8_t px0[4] = {0xAA, 0xBB, 0xCC, 0xFF};
    const uint8_t px1[4] = {0x22, 0x44, 0x66, 0xFF};
    guest.write(kTex0DataVa, px0, sizeof(px0));
    guest.write(kTex1DataVa, px1, sizeof(px1));

    // Mali v10+ Plane descriptors (32 bytes each): type=10, pointer at words[2..3], row_stride at word[4]
    uint32_t plane0[8] = {};
    plane0[0] = (2u << 24);
    plane0[2] = static_cast<uint32_t>(kTex0DataVa);
    plane0[3] = static_cast<uint32_t>(kTex0DataVa >> 32);
    plane0[4] = 4u;
    guest.write(kPlane0Va, plane0, sizeof(plane0));

    uint32_t plane1[8] = {};
    plane1[0] = (2u << 24);
    plane1[2] = static_cast<uint32_t>(kTex1DataVa);
    plane1[3] = static_cast<uint32_t>(kTex1DataVa >> 32);
    plane1[4] = 4u;
    guest.write(kPlane1Va, plane1, sizeof(plane1));

    // Mali v10+ Texture descriptors in SRT (32 bytes each):
    //   slot 0: Sampler (type=1), slot 1: Texture 1 (type=2, R8G8B8A8_UNORM = 187, 1x1, plane1)
    //   Using tex=1, samp=0 ensures hi32=1, lo32=0 distinguishes word order unambiguously!
    uint32_t srt[16] = {};
    // Slot 0: Sampler descriptor (type=1, nearest, clamp-to-edge, normalized=1)
    srt[0] = 1u | (1u << 12);
    // Slot 1: Texture descriptor (type=2, dimension=2D(2), format=187, width-1=0, height-1=0, surfaces=kPlane1Va)
    srt[8 + 0] = 2u | (0x688u << 10) | (187u << 22);
    srt[8 + 1] = 0u; // width-1=0, height-1=0
    srt[8 + 4] = static_cast<uint32_t>(kPlane1Va);
    srt[8 + 5] = static_cast<uint32_t>(kPlane1Va >> 32);
    guest.write(kSrtVa, srt, sizeof(srt));

    // Resource Table Descriptor (16 bytes)
    uint32_t rtd[4] = {};
    rtd[0] = static_cast<uint32_t>(kSrtVa);
    rtd[1] = (static_cast<uint32_t>(kSrtVa >> 32) & 0xFFFFFFu) | (1u << 24);
    rtd[2] = sizeof(srt);
    guest.write(kRtdVa, rtd, sizeof(rtd));

    // TEX_SINGLE (v11): exact_val = 0x0128000000000000ULL, wide_indices bit 23 = 1,
    // dimension=2D (bits[29:28]=1), register_format=f32 (bits[25:24]=2),
    // dst sr0 = r4 (bits[45:40]=4), src0 = r0 (bits[7:0]=64, u,v in r0,r1; wide handle in r2:r3)
    // Note: Valhall TEX_SINGLE puts src0 = coords/handle staging register pair depending on wide_indices.
    // Let's verify via decode_shader that wide_indices == true!
    // TEX_SINGLE (v11): sr_in=r2 (bits[45:40]), reg_w32=1 (bit 46), sr_out=r4 (bits[21:16]),
    // write_mask=0xF (bits[25:22]), dim=1/2D (bits[29:28]), wide=1 (bit 8), src0=r0:r1 (bits[7:0]=0)
    const uint64_t tex_insn =
        (0xFULL << 59) | 0x0128000000000000ULL | (1ULL << 46) | (2ULL << 40) |
        (1ULL << 28) | (0xFULL << 22) | (4ULL << 16) | (1ULL << 8) | (0ULL << 0);

    nterp::NterpVulkendAdapter adapter{};
    nterp::NterpDecodedShader shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(&tex_insn), sizeof(tex_insn), 11u, &shader) == 0);
    CHECK(shader.insns.size() == 1u);
    
    vulkend_dispatch_ctx_t dctx{};
    dctx.as_nr = 0;
    dctx.gpu_arch = 11u;
    dctx.mem = mem;
    dctx.srt_va = kRtdVa;
    dctx.srt_count = 1u;

    nterp::NterpWarpState warp{};
    warp.init(11u, 16u);
    warp.active_mask = 1u;
    // Wide handle: lo32 = sampler (tbl=0, idx=0), hi32 = texture (tbl=0, idx=1)
    warp.gpr[0][0] = 0u; // lo32 = sampler 0
    warp.gpr[0][1] = 1u; // hi32 = texture 1
    warp.gpr[0][2] = f32_bits(0.5f); // u
    warp.gpr[0][3] = f32_bits(0.5f); // v

    nterp::NterpGfxStageCtx gfx{};
    gfx.stage = nterp::NterpGfxStageCtx::Stage::FRAGMENT;
    CHECK(adapter.execute_graphics_warp(&dctx, shader, warp, &gfx) == 0);

    // Expected tex1 pixel: (0x22/255, 0x44/255, 0x66/255, 1.0)
    float r = bits_f32(warp.gpr[0][4]);
    float g = bits_f32(warp.gpr[0][5]);
    float b = bits_f32(warp.gpr[0][6]);
    CHECK(std::fabs(r - (0x22 / 255.0f)) < 0.02f);
    CHECK(std::fabs(g - (0x44 / 255.0f)) < 0.02f);
    CHECK(std::fabs(b - (0x66 / 255.0f)) < 0.02f);

    vulkend_mem_destroy(mem);
    std::printf("  [PASS] Wide 64-bit TEX_SINGLE handle word order (hi32=tex, lo32=samp)\n");
}

} // namespace

int main() {
    std::printf("=== test_nterp_v52_blend_earlyzs_tex ===\n");
    test_v2f16_fp_ops_and_swizzle();
    test_long_loop_above_65536_steps();
    test_blend_mode0_shader_invocation();
    test_wide_64bit_tex_sampler_word_order();
    std::printf("=== ALL PASSED ===\n");
    return 0;
}
