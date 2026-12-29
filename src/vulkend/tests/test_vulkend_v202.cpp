/**
 * Unit tests for Checkpoint v202 (Phase 4 — kinny_and_the_cosmic_cauldron B10G11R11 & MSAA):
 *   1. vulkend_color_format_bpp and vulkend_pack_rt_clear_pixel for float internal formats:
 *      RG11F_B10F (int_fmt=20, wb_fmt=20 -> 4 Bpp packed B10G11R11 + swizzle),
 *      RGBA16F/R16F (int_fmt=16..19 -> 2..8 Bpp + swizzle), and non-regression on
 *      normalized R4G4B4A4 (int_fmt=4, wb_fmt=20 -> 2 Bpp).
 *   2. clear_only 4x MSAA layered and resolved B10G11R11_UFLOAT_PACK32 passes via
 *      vulkend_exec_graphics: verifies all 4 sample slices at guest_va + s * surface_stride
 *      receive exact cleared B10G11R11 pixels (previously 0/N written).
 *   3. valhall2spirv BDA LD_TEX_IMM lowering emits packed-format unpack paths (unpack_mode 10..15:
 *      B10G11R11 via UnpackHalf2x16 and E5B9G9R9 via Ldexp) cleanly.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "valhall_to_spirv_vulkend.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend/vulkend_shader_provider.h"

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

struct LinearSlab {
    std::vector<uint8_t> data;
    uint64_t gpu_va = 0x100000ULL;
};

static bool slab_lookup_page(void *user, uint32_t as_nr, uint64_t vpn,
                             vulkend_page_info_t *out) {
    (void)as_nr;
    auto *slab = static_cast<LinearSlab *>(user);
    const uint64_t base_vpn = slab->gpu_va >> 12;
    const uint64_t page_cnt = slab->data.size() >> 12;
    if (vpn < base_vpn || vpn >= base_vpn + page_cnt) return false;
    const uint64_t off = (vpn - base_vpn) << 12;
    out->host_ptr = slab->data.data() + off;
    out->phys_addr = slab->gpu_va + off;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out->cache_attr = 1u;
    out->valid = true;
    out->fault_level = 0u;
    return true;
}

static bool slab_lookup_range(void *user, uint32_t as_nr, uint64_t gpu_va,
                              size_t len, void **out_host_ptr, uint32_t *out_perm_flags) {
    (void)as_nr;
    auto *slab = static_cast<LinearSlab *>(user);
    if (gpu_va < slab->gpu_va) return false;
    const uint64_t off = gpu_va - slab->gpu_va;
    if (off + len > slab->data.size()) return false;
    *out_host_ptr = slab->data.data() + off;
    if (out_perm_flags) {
        *out_perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    }
    return true;
}

static bool spirv_contains_ext_inst(const uint32_t *words, size_t count, uint32_t ext_op) {
    for (size_t i = 5; i < count;) {
        const uint32_t w0 = words[i];
        const uint32_t len = w0 >> 16;
        const uint32_t op = w0 & 0xFFFFu;
        if (len == 0u || i + len > count) break;
        if (op == 12u && len >= 5u && words[i + 4u] == ext_op) {
            return true;
        }
        i += len;
    }
    return false;
}

static void test_color_format_bpp_and_pack_rt_clear_pixel() {
    /* Float internal format disambiguation for color_fmt 16..20. */
    CHECK(vulkend_color_format_bpp(20u, 20u) == 4u); /* RG11F_B10F */
    CHECK(vulkend_color_format_bpp(20u, 4u) == 2u);  /* R4G4B4A4 */
    CHECK(vulkend_color_format_bpp(19u, 19u) == 8u); /* RGBA16F */
    CHECK(vulkend_color_format_bpp(19u, 1u) == 4u);  /* RGBA8 */
    CHECK(vulkend_color_format_bpp(16u, 16u) == 2u); /* R16F */
    CHECK(vulkend_color_format_bpp(16u, 1u) == 1u);  /* R8 */

    /* RG11F_B10F identity swizzle: packed 32-bit B10G11R11 passes through bit-exact. */
    const uint32_t b10g11r11_val = 0x601A0380u; /* R=0.5 (0x380), G=0.25 (0x340), B=0.125 (0x180) */
    const uint32_t clr_r11[4] = {b10g11r11_val, 0u, 0u, 0u};
    uint8_t px[16] = {};
    uint32_t bpp = 0u;
    vulkend_pack_rt_clear_pixel(20u, 20u, 0x688u, clr_r11, px, &bpp);
    CHECK(bpp == 4u);
    uint32_t packed = 0u;
    std::memcpy(&packed, px, 4u);
    CHECK(packed == b10g11r11_val);

    /* RG11F_B10F with B<->R swap swizzle (lane0=B(2), lane1=G(1), lane2=R(0), lane3=A(3) -> 0x60A). */
    vulkend_pack_rt_clear_pixel(20u, 20u, 0x60Au, clr_r11, px, &bpp);
    CHECK(bpp == 4u);
    std::memcpy(&packed, px, 4u);
    /* Swapped: R=0.125 (0x300), G=0.25 (0x340), B=0.5 (0x1C0) -> (0x1C0<<22)|(0x340<<11)|0x300 = 0x701A0300. */
    CHECK(packed == 0x701A0300u);

    /* RGBA16F with swizzle (lane0=1(5), lane1=0(4), lane2=R(0), lane3=G(1) -> 0x225). */
    const uint32_t clr_16f[4] = {0x38003400u, 0x40003C00u, 0u, 0u}; /* R=0x3400, G=0x3800, B=0x3C00, A=0x4000 */
    vulkend_pack_rt_clear_pixel(19u, 19u, 0x225u, clr_16f, px, &bpp);
    CHECK(bpp == 8u);
    uint16_t out16[4] = {};
    std::memcpy(out16, px, 8u);
    CHECK(out16[0] == 0x3C00u);
    CHECK(out16[1] == 0x0000u);
    CHECK(out16[2] == 0x3400u);
    CHECK(out16[3] == 0x3800u);

    /* Non-regression: normalized R4G4B4A4 (int_fmt=4, wb_fmt=20) remains 2 Bpp. */
    const uint32_t clr_4444[4] = {0xF0A05030u, 0u, 0u, 0u};
    vulkend_pack_rt_clear_pixel(4u, 20u, 0x688u, clr_4444, px, &bpp);
    CHECK(bpp == 2u);
    uint16_t out4444 = 0u;
    std::memcpy(&out4444, px, 2u);
    CHECK(out4444 == 0xFA53u);

    std::printf("  [OK] test_color_format_bpp_and_pack_rt_clear_pixel\n");
}

static void test_clear_only_msaa_layered_b10g11r11() {
    constexpr uint32_t kW = 16u;
    constexpr uint32_t kH = 16u;
    constexpr uint32_t kBpp = 4u;
    constexpr uint32_t kSliceBytes = kW * kH * kBpp; /* 1024 B */
    constexpr uint32_t kSliceStride = 0x1000u;       /* 4096 B page-aligned stride */
    constexpr uint32_t kSamples = 4u;
    constexpr uint32_t kExpectedPacked = 0x601A0380u; /* B10G11R11(0.5, 0.25, 0.125) */

    LinearSlab slab;
    slab.data.resize(0x20000u, 0x00u);
    const uint64_t kLayeredVa = slab.gpu_va;
    const uint64_t kResolvedVa = slab.gpu_va + 0x10000ULL;

    /* Pre-fill all 4 layered slices + resolved target with sentinel. */
    auto fill_sentinel = [&](uint64_t va, size_t bytes) {
        auto *p = reinterpret_cast<uint32_t *>(slab.data.data() + (va - slab.gpu_va));
        for (size_t i = 0; i < bytes / 4u; ++i) p[i] = 0xDEADBEEFu;
    };
    for (uint32_t s = 0; s < kSamples; ++s) {
        fill_sentinel(kLayeredVa + s * kSliceStride, kSliceBytes);
    }
    fill_sentinel(kResolvedVa, kSliceBytes);

    vulkend_config_t cfg{};
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.gpu_arch = 11u;
    cfg.force_sync_per_kick = true;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ctx = &slab;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    /* Case A: 4x MSAA layered clear_only on B10G11R11_UFLOAT_PACK32 (mali_format=89). */
    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = kW;
    pass.height = kH;
    pass.sample_count = kSamples;
    pass.rt_count = 1u;
    pass.clear_only = true;
    pass.rts[0].guest_va = kLayeredVa;
    pass.rts[0].mali_format = 89u; /* VK_FORMAT_B10G11R11_UFLOAT_PACK32 */
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].row_stride = kW * kBpp;
    pass.rts[0].msaa_layered = true;
    pass.rts[0].surface_stride = kSliceStride;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[0] = 0.5f;
    pass.rts[0].clear_color[1] = 0.25f;
    pass.rts[0].clear_color[2] = 0.125f;
    pass.rts[0].clear_color[3] = 1.0f;

    CHECK(vulkend_exec_graphics(dev, &pass) == 0);

    for (uint32_t s = 0; s < kSamples; ++s) {
        const auto *slice_px = reinterpret_cast<const uint32_t *>(
            slab.data.data() + (kLayeredVa + s * kSliceStride - slab.gpu_va));
        for (uint32_t p = 0; p < kW * kH; ++p) {
            if (slice_px[p] != kExpectedPacked) {
                std::fprintf(stderr, "FAIL layered slice=%u px=%u got=0x%08x exp=0x%08x\n",
                             s, p, slice_px[p], kExpectedPacked);
                std::exit(1);
            }
        }
    }

    /* Case B: 4x MSAA resolved (!msaa_layered) clear_only on B10G11R11_UFLOAT_PACK32. */
    pass.rts[0].guest_va = kResolvedVa;
    pass.rts[0].msaa_layered = false;
    pass.rts[0].surface_stride = 0u;
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);

    const auto *res_px = reinterpret_cast<const uint32_t *>(
        slab.data.data() + (kResolvedVa - slab.gpu_va));
    for (uint32_t p = 0; p < kW * kH; ++p) {
        if (res_px[p] != kExpectedPacked) {
            std::fprintf(stderr, "FAIL resolved px=%u got=0x%08x exp=0x%08x\n",
                         p, res_px[p], kExpectedPacked);
            std::exit(1);
        }
    }

    vulkend_device_destroy(dev);
    std::printf("  [OK] test_clear_only_msaa_layered_b10g11r11\n");
}

static void test_valhall2spirv_ld_tex_bda_packed_unpack() {
    /* Real DDK r54p3 LD_TEX_IMM r0..r3, tbl=4, idx=0 followed by BLEND END. */
    const uint64_t code[2] = {
        0x0866802836044743ULL,
        0x007f400030000000ULL | (8ULL << 59) | (0ULL << 40) | (4ULL << 33),
    };

    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();
    valhall_to_spirv_vulkend_ctx_t ctx{};

    vulkend_shader_request_t req{};
    req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    req.descriptor_layout = vulkend_default_descriptor_layout();
    req.code = reinterpret_cast<const uint8_t *>(code);
    req.code_bytes = sizeof(code);
    req.stage = VULKEND_STAGE_FRAGMENT;
    req.gpu_arch = 11u;
    req.rt_count = 1u;
    req.frag_use_bda_tex = true;

    vulkend_spirv_output_t res{};
    CHECK(ops.translate_to_spirv(&ctx, &req, &res) == VULKEND_TRANSLATE_OK);
    CHECK(res.words != nullptr && res.word_count > 16u);
    /* GLSLstd450::UnpackHalf2x16 = 62 (used by fp16 & B10G11R11 unpack_mode=10),
     * GLSLstd450::Ldexp = 53 (used exclusively by E5B9G9R9 unpack_mode=13). */
    CHECK(spirv_contains_ext_inst(res.words, res.word_count, 62u));
    CHECK(spirv_contains_ext_inst(res.words, res.word_count, 53u));
    if (ops.free_spirv) ops.free_spirv(&ctx, &res);

    std::printf("  [OK] test_valhall2spirv_ld_tex_bda_packed_unpack\n");
}

int main() {
    std::printf("Running test_vulkend_v202...\n");
    test_color_format_bpp_and_pack_rt_clear_pixel();
    test_clear_only_msaa_layered_b10g11r11();
    test_valhall2spirv_ld_tex_bda_packed_unpack();
    std::printf("ALL test_vulkend_v202 PASSED\n");
    return 0;
}
