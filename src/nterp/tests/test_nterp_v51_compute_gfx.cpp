#include "nterp/nterp.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_format_tile.h"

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

/* Verifies ICMP result_type decoding at bits [31:30] (i1=0, f1=1, m1=2). */
static void test_icmp_result_type_bits() {
    MockGuestMem guest;
    vulkend_mem_ops_t mem_ops{}; mem_ops.lookup_page = MockGuestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&mem_ops, &guest);
    CHECK(mem != nullptr);

    /* Real PanVK ICMP.s32 encoding from ubo.single_basic_type.std140.bool.both:
       0x68f8c20040c0c040 => ICMP.s32.f1.eq dst=r2, src0=r0(64), src1=0(192), src2=0(192)
       bits[31:30] = 1 (f1 -> 1.0f = 0x3F800000 when true, 0 when false). */
    const uint64_t insn_f1 = 0x78f8c20040c0c040ULL; /* flow=15 (END) */
    const uint64_t insn_m1 = (insn_f1 & ~(3ULL << 30)) | (2ULL << 30); /* result_type=m1 */
    const uint64_t insn_i1 = (insn_f1 & ~(3ULL << 30)) | (0ULL << 30); /* result_type=i1 */

    nterp::NterpVulkendAdapter adapter{};
    vulkend_dispatch_ctx_t dctx{};
    dctx.gpu_arch = 11u;
    dctx.mem = mem;

    auto run_one = [&](uint64_t raw, uint32_t r0_val) -> uint32_t {
        nterp::NterpDecodedShader sh{};
        CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(&raw), 8u, 11u, &sh) == 0);
        nterp::NterpWarpState warp{};
        warp.init(11u, 16u);
        warp.active_mask = 1u;
        warp.gpr[0][0] = r0_val;
        dctx.code = reinterpret_cast<const uint8_t *>(&raw);
        dctx.code_bytes = 8u;
        CHECK(adapter.execute_graphics_warp(&dctx, sh, warp, nullptr) == 0);
        return warp.gpr[0][2];
    };

    CHECK(run_one(insn_f1, 0u) == 0x3F800000u); /* 0 == 0 -> 1.0f */
    CHECK(run_one(insn_f1, 1u) == 0x00000000u); /* 1 == 0 -> 0.0f */
    CHECK(run_one(insn_m1, 0u) == 0xFFFFFFFFu); /* 0 == 0 -> ~0u */
    CHECK(run_one(insn_i1, 0u) == 0x00000001u); /* 0 == 0 -> 1u */
    vulkend_mem_destroy(mem);
    std::printf("[PASS] ICMP result_type [31:30] (i1/f1/m1)\n");
}

/* Verifies LD_VAR_BUF_IMM.f32 with source_format=3 (src_f16 -> f32 widening). */
static void test_ld_var_buf_imm_f16_to_f32() {
    MockGuestMem guest;
    vulkend_mem_ops_t mem_ops{}; mem_ops.lookup_page = MockGuestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&mem_ops, &guest);
    CHECK(mem != nullptr);

    /* Real PanVK LD_VAR_BUF_IMM.f32.src_f16 encoding:
       0x785c8102030000c0 => dst=r1, src0=192, offset=0, source_format=3 (src_f16), flow=END. */
    const uint64_t raw = 0x785c8102030000c0ULL;
    nterp::NterpVulkendAdapter adapter{};
    nterp::NterpDecodedShader sh{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(&raw), 8u, 11u, &sh) == 0);

    std::vector<uint8_t> vary_buf(3u * 64u, 0u);
    const uint16_t h_one = 0x3C00u; /* f16(1.0) */
    for (uint32_t v = 0; v < 3u; ++v) {
        std::memcpy(vary_buf.data() + v * 64u, &h_one, 2u);
    }

    nterp::NterpScreenVertex tri[3] = {
        {0.0f, 0.0f, 0.0f, 1.0f},
        {10.0f, 0.0f, 0.0f, 1.0f},
        {0.0f, 10.0f, 0.0f, 1.0f},
    };
    nterp::NterpQuadContext quad{};
    quad.quad_x = 2u; quad.quad_y = 2u; quad.coverage_mask = 1u;
    quad.tri[0] = &tri[0]; quad.tri[1] = &tri[1]; quad.tri[2] = &tri[2];
    quad.bary[0][0] = 0.25f; quad.bary[0][1] = 0.50f; quad.bary[0][2] = 0.25f;

    nterp::NterpGfxStageCtx gctx{};
    gctx.stage = nterp::NterpGfxStageCtx::Stage::FRAGMENT;
    gctx.vary_buf = &vary_buf;
    gctx.vary_stride = 64u;
    gctx.tri_vidx[0] = 0u; gctx.tri_vidx[1] = 1u; gctx.tri_vidx[2] = 2u;
    gctx.quad = &quad;

    nterp::NterpWarpState warp{};
    warp.init(11u, 16u);
    warp.active_mask = 1u;

    vulkend_dispatch_ctx_t dctx{};
    dctx.gpu_arch = 11u;
    dctx.code = reinterpret_cast<const uint8_t *>(&raw);
    dctx.code_bytes = 8u;
    dctx.mem = mem;

    CHECK(adapter.execute_graphics_warp(&dctx, sh, warp, &gctx) == 0);
    CHECK(std::fabs(bits_f32(warp.gpr[0][1]) - 1.0f) < 1e-5f);
    vulkend_mem_destroy(mem);
    std::printf("[PASS] LD_VAR_BUF_IMM.f32 src_f16 -> f32 widening\n");
}

/* Verifies ADR PC-relative constant-pool addressing using shader_base_va + pc + 8. */
static void test_adr_pc_relative_load() {
    MockGuestMem guest;
    const uint64_t kShaderVa = 0x100000ULL;
    guest.map(kShaderVa, 4096u);
    vulkend_mem_ops_t mem_ops{}; mem_ops.lookup_page = MockGuestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&mem_ops, &guest);
    CHECK(mem != nullptr);

    /* Real PanVK ADR + MOV pc_hi sequence:
       pc=0x00: ADR r2, +0x100 => r2 = low32((kShaderVa + 0 + 8) + 0x100) = 0x100108
       pc=0x08: MOV r3, pc_hi  => r3 = high32(kShaderVa + 8 + 8) = 0 */
    const uint64_t insns[2] = {
        0x0710c200000100feULL, /* ADR r2, +0x100 (imm32 at [39:8] = 0x100) */
        0x7e91c300000000ffULL, /* MOV.i32 r3, pc_hi (fau_page=3, flow=END) */
    };

    nterp::NterpVulkendAdapter adapter{};
    nterp::NterpDecodedShader sh{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(insns), sizeof(insns), 11u, &sh) == 0);

    nterp::NterpWarpState warp{};
    warp.init(11u, 16u);
    warp.active_mask = 1u;
    warp.specials.shader_base_va = kShaderVa;

    vulkend_dispatch_ctx_t dctx{};
    dctx.gpu_arch = 11u;
    dctx.code = reinterpret_cast<const uint8_t *>(insns);
    dctx.code_bytes = sizeof(insns);
    dctx.mem = mem;

    CHECK(adapter.execute_graphics_warp(&dctx, sh, warp, nullptr) == 0);
    uint64_t resolved_va = static_cast<uint64_t>(warp.gpr[0][2]) |
                           (static_cast<uint64_t>(warp.gpr[0][3]) << 32);
    CHECK(resolved_va == kShaderVa + 8ULL + 0x100ULL);
    vulkend_mem_destroy(mem);
    std::printf("[PASS] ADR PC-relative constant-pool addressing (0x%llx)\n",
                static_cast<unsigned long long>(resolved_va));
}

/* Verifies AFBC Tiled+YTR encode -> TEX_FETCH single-texel decode round-trip. */
static void test_afbc_tex_fetch_roundtrip() {
    MockGuestMem guest;
    const uint64_t kSrtVa   = 0x200000ULL;
    const uint64_t kTexVa   = 0x201000ULL;
    const uint64_t kPlaneVa = 0x202000ULL;
    const uint64_t kAfbcVa  = 0x210000ULL;
    guest.map(kSrtVa,   4096u);
    guest.map(kTexVa,   4096u);
    guest.map(kPlaneVa, 4096u);
    guest.map(kAfbcVa,  64u * 1024u);

    vulkend_mem_ops_t mem_ops{}; mem_ops.lookup_page = MockGuestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&mem_ops, &guest);
    CHECK(mem != nullptr);

    /* Create a 16x16 RGBA8 image with distinct colors at (0,0) and (5,7) so superblock is non-solid. */
    std::vector<uint8_t> lin(16u * 16u * 4u, 0u);
    for (uint32_t i = 0; i < 16u * 16u; ++i) {
        lin[i * 4u + 0u] = 0x20u;
        lin[i * 4u + 1u] = 0x40u;
        lin[i * 4u + 2u] = 0xBFu;
        lin[i * 4u + 3u] = 0xFFu;
    }
    const size_t px_off = (7u * 16u + 5u) * 4u;
    lin[px_off + 0u] = 0xE0u;
    lin[px_off + 1u] = 0x10u;
    lin[px_off + 2u] = 0x80u;
    lin[px_off + 3u] = 0xFFu;

    vulkend_afbc_desc_t desc{};
    desc.width = 16u; desc.height = 16u; desc.bpp = 4u;
    desc.sb_size = VULKEND_AFBC_SB_16X16;
    desc.ytr = true;
    desc.tiled_headers = true;
    size_t total = 0;
    CHECK(vulkend_afbc_calc_layout(&desc, nullptr, nullptr, &total) == VULKEND_FAULT_NONE);
    std::vector<uint8_t> enc(total, 0u);
    CHECK(vulkend_afbc_encode(&desc, lin.data(), 16u * 4u, enc.data(), enc.size()) == VULKEND_FAULT_NONE);
    CHECK(vulkend_mem_write(mem, 0u, kAfbcVa, enc.data(), enc.size()).ok);

    /* Wire SRT[0] -> kTexVa, Texture[0] -> kPlaneVa, AFBC Plane -> kAfbcVa. */
    uint64_t rtd = kTexVa;
    CHECK(vulkend_mem_write(mem, 0u, kSrtVa, &rtd, 8u).ok);

    uint32_t tex[8] = {};
    tex[0] = (0xBB688u << 10); /* RGBA8_UNORM (187) + identity swizzle (0x688) */
    tex[1] = (15u) | (15u << 16);
    tex[4] = static_cast<uint32_t>(kPlaneVa & 0xFFFFFFFFu);
    tex[5] = static_cast<uint32_t>(kPlaneVa >> 32);
    CHECK(vulkend_mem_write(mem, 0u, kTexVa, tex, sizeof(tex)).ok);

    uint32_t plane[8] = {};
    plane[0] = 0xAu | (6u << 4) | (1u << 16) | (1u << 19); /* Plane, AFBC, YTR, Tiled header */
    plane[1] = static_cast<uint32_t>(total);
    plane[2] = static_cast<uint32_t>(kAfbcVa & 0xFFFFFFFFu);
    plane[3] = static_cast<uint32_t>(kAfbcVa >> 32);
    CHECK(vulkend_mem_write(mem, 0u, kPlaneVa, plane, sizeof(plane)).ok);

    /* Real PanVK TEX_FETCH 2D encoding:
       sr_in=r0 ([45:40]=0), sr_out=r4 ([21:16]=4), write_mask=0xF ([25:22]=0xF), dim=1 (2D, [29:28]=1),
       src0=u0 (128, handle=0 -> tbl=0, idx=0), flow=END. */
    const uint64_t tex_fetch = 0x7925403613fc0490ULL; /* PanVK TEX_FETCH template */
    /* Adjust sr_in=r0 ([45:40]), sr_out=r4 ([21:16]), src0=r8 ([7:0]=8) */
    uint64_t insn = (tex_fetch & ~(0x3FULL << 40) & ~(0x3FULL << 16) & ~0xFFULL)
                  | (0ULL << 40) | (4ULL << 16) | (64ULL + 8ULL);

    nterp::NterpVulkendAdapter adapter{};
    nterp::NterpDecodedShader sh{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(&insn), 8u, 11u, &sh) == 0);

    nterp::NterpWarpState warp{};
    warp.init(11u, 16u);
    warp.active_mask = 1u;
    warp.specials.resource_table_pointer = kSrtVa;
    warp.gpr[0][0] = 5u; /* x = 5 */
    warp.gpr[0][1] = 7u; /* y = 7 */
    warp.gpr[0][8] = 0u; /* handle lo: tbl=0, idx=0 */
    warp.gpr[0][9] = 0u; /* handle hi */

    vulkend_dispatch_ctx_t dctx{};
    dctx.gpu_arch = 11u;
    dctx.srt_va = kSrtVa;
    dctx.code = reinterpret_cast<const uint8_t *>(&insn);
    dctx.code_bytes = 8u;
    dctx.mem = mem;

    CHECK(adapter.execute_graphics_warp(&dctx, sh, warp, nullptr) == 0);
    CHECK(std::fabs(bits_f32(warp.gpr[0][4]) - (0xE0 / 255.0f)) < 1e-3f);
    CHECK(std::fabs(bits_f32(warp.gpr[0][5]) - (0x10 / 255.0f)) < 1e-3f);
    CHECK(std::fabs(bits_f32(warp.gpr[0][6]) - (0x80 / 255.0f)) < 1e-3f);
    CHECK(std::fabs(bits_f32(warp.gpr[0][7]) - 1.0f) < 1e-3f);
    vulkend_mem_destroy(mem);
    std::printf("[PASS] AFBC Tiled+YTR TEX_FETCH single-texel decode round-trip\n");
}

} // namespace

int main() {
    test_icmp_result_type_bits();
    test_ld_var_buf_imm_f16_to_f32();
    test_adr_pc_relative_load();
    test_afbc_tex_fetch_roundtrip();
    std::printf("test_nterp_v51_compute_gfx: ALL PASSED\n");
    return 0;
}
