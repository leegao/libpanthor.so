#include "nterp_csf_gfx.h"
#include "nterp/nterp_gfx.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "vulkend/vulkend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <thread>
#include <vector>

namespace nterp {

namespace {

static uint64_t reg64(const struct csffw_emu_state *st, uint32_t lo) noexcept {
    return (static_cast<uint64_t>(st->cshwif_regs[lo + 1u]) << 32) |
           static_cast<uint64_t>(st->cshwif_regs[lo]);
}

static float u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}


static float clamp01(float v) noexcept {
    if (std::isnan(v) || v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static float linear_to_srgb(float c) noexcept {
    c = clamp01(c);
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

static float srgb_to_linear(float c) noexcept {
    c = clamp01(c);
    if (c <= 0.04045f) return c / 12.92f;
    return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

static uint32_t morton_interleave_16x16(uint32_t lx, uint32_t ly) noexcept {
    uint32_t x = lx & 0xFu;
    uint32_t y = ly & 0xFu;
    uint32_t xy = x ^ y;
    uint32_t idx = 0;
    for (uint32_t b = 0; b < 4u; ++b) {
        idx |= ((y >> b) & 1u) << (2u * b);
        idx |= ((xy >> b) & 1u) << (2u * b + 1u);
    }
    return idx;
}

static uint32_t color_format_bpp(uint32_t color_fmt) noexcept {
    switch (color_fmt) {
        case 0u: case 16u: return 1u;
        case 1u: case 17u: case 20u: case 21u: case 28u: case 29u: return 2u;
        case 2u: case 18u: return 3u;
        case 3u: case 19u: case 22u: case 24u: case 25u: return 4u;
        case 4u: return 6u;
        case 5u: return 8u;
        case 6u: return 12u;
        case 7u: return 16u;
        default: return 4u;
    }
}

static size_t scan_gfx_shader(struct vulkend_mem *mem, uint64_t shader_va,
                              std::vector<uint8_t> &out_code) {
    out_code.clear();
    if (!mem || shader_va == 0 || (shader_va & 7ULL) != 0) return 0;
    constexpr size_t kMaxInsns = 2048u;
    size_t max_reachable = 1u;
    for (size_t i = 0; i < kMaxInsns; ++i) {
        uint64_t raw = 0;
        if (!vulkend_mem_read(mem, 0u, shader_va + i * 8ULL, &raw, 8u, VULKEND_ACCESS_READ).ok ||
            (raw == 0ULL && i >= max_reachable)) {
            break;
        }
        uint8_t bytes[8];
        std::memcpy(bytes, &raw, 8u);
        out_code.insert(out_code.end(), bytes, bytes + 8u);

        uint32_t iclass = static_cast<uint32_t>((raw >> 52) & 0x1Fu);
        uint32_t op1 = static_cast<uint32_t>((raw >> 48) & 0x0Fu);
        if (iclass == 0x01u && op1 == 0x0Fu) {
            int32_t off = static_cast<int32_t>((raw >> 8) & 0x07FFFFFFu);
            if (off & 0x04000000) off |= ~0x07FFFFFF;
            int64_t target = static_cast<int64_t>(i) + 1LL + static_cast<int64_t>(off);
            if (target >= 0 && (target + 1LL) > static_cast<int64_t>(max_reachable) &&
                (target + 1LL) <= static_cast<int64_t>(kMaxInsns)) {
                max_reachable = static_cast<size_t>(target + 1LL);
            }
        }
        uint32_t flow = static_cast<uint32_t>((raw >> 59) & 0x0Fu);
        if (flow == 15u && (i + 1u) >= max_reachable) {
            break;
        }
    }
    return out_code.size();
}

static uint64_t read_spd_shader_va(struct vulkend_mem *mem, uint64_t spd_va) noexcept {
    spd_va &= 0x0000FFFFFFFFFFFFULL;
    if (!mem || spd_va == 0) return 0;
    uint32_t spd[4] = {};
    if (!vulkend_mem_read(mem, 0u, spd_va, spd, sizeof(spd), VULKEND_ACCESS_READ).ok) {
        return 0;
    }
    return ((static_cast<uint64_t>(spd[3]) << 32) | spd[2]) & 0x0000FFFFFFFFFFFFULL;
}

static void read_fau_words(struct vulkend_mem *mem, uint64_t raw_fau,
                           uint32_t out_words[256], uint32_t *out_count) noexcept {
    *out_count = 0;
    uint64_t va = raw_fau & 0x0000FFFFFFFFFFFFULL;
    uint32_t slots64 = static_cast<uint32_t>((raw_fau >> 56) & 0xFFu);
    if (!mem || va == 0) return;
    if (slots64 == 0u) {
        /* Frame Shader DCDs (Pre/Post-Frame) can pass a non-null FAU VA with Count=0 in bits[63:56].
           Read up to 64 words (32 slots) while mapped. */
        uint32_t n = 0;
        for (uint32_t i = 0; i < 64u; ++i) {
            uint32_t w = 0;
            if (!vulkend_mem_read(mem, 0u, va + i * 4ULL, &w, 4u, VULKEND_ACCESS_READ).ok) break;
            out_words[n++] = w;
        }
        *out_count = n;
        return;
    }
    uint32_t n = std::min<uint32_t>(slots64 * 2u, 256u);
    if (vulkend_mem_read(mem, 0u, va, out_words, n * sizeof(uint32_t), VULKEND_ACCESS_READ).ok) {
        *out_count = n;
    }
}

static void read_tsd_ptrs(struct vulkend_mem *mem, uint64_t raw_tsd,
                          uint64_t *out_tls, uint64_t *out_wls) noexcept {
    *out_tls = 0;
    *out_wls = 0;
    uint64_t va = raw_tsd & 0x0000FFFFFFFFFFFFULL;
    if (!mem || va == 0) return;
    uint32_t tsd[8] = {};
    if (vulkend_mem_read(mem, 0u, va, tsd, sizeof(tsd), VULKEND_ACCESS_READ).ok) {
        *out_tls = (static_cast<uint64_t>(tsd[3] & 0xFFFFu) << 32) | tsd[2];
        *out_wls = (static_cast<uint64_t>(tsd[5]) << 32) | tsd[4];
    }
}

/* Exact Mali v10 fixed-function blend equation (A + B * C) decoded from 16B Blend descriptor. */
struct MaliBlendDesc {
    uint32_t mode = 1u; /* 0=Shader, 1=Opaque, 2=Fixed-Function, 3=Off */
    uint8_t write_mask = 0xFu;
    bool srgb = false;
    bool alpha_to_one = false;
    float constant = 0.0f;
    uint32_t rgb_fn = 0u;
    uint32_t alpha_fn = 0u;
    uint32_t raw[4] = {};
    uint64_t shader_pc = 0u;
    std::vector<uint8_t> shader_code;
    NterpDecodedShader decoded_shader{};
    bool has_decoded_shader = false;
};

static float eval_mali_blend_ch(uint32_t fn, float src, float dst, float src_a, float dst_a, float cst) noexcept {
    uint32_t op_a = fn & 3u;
    bool neg_a = ((fn >> 3) & 1u) != 0;
    uint32_t op_b = (fn >> 4) & 3u;
    bool neg_b = ((fn >> 7) & 1u) != 0;
    uint32_t op_c = (fn >> 8) & 7u;
    bool inv_c = ((fn >> 11) & 1u) != 0;

    float a = 0.0f;
    if (op_a == 2u) a = src;
    else if (op_a == 3u) a = dst;
    if (neg_a) a = -a;

    float b = 0.0f;
    if (op_b == 0u) b = src - dst;
    else if (op_b == 1u) b = src + dst;
    else if (op_b == 2u) b = src;
    else if (op_b == 3u) b = dst;
    if (neg_b) b = -b;

    float c = 0.0f;
    switch (op_c) {
        case 1u: c = 0.0f; break;
        case 2u: c = src; break;
        case 3u: c = dst; break;
        case 4u: c = src * 2.0f; break;
        case 5u: c = src_a; break;
        case 6u: c = dst_a; break;
        case 7u: c = cst; break;
        default: c = 0.0f; break;
    }
    if (inv_c) c = 1.0f - c;

    return a + b * c;
}

static NterpVec4 mali_blend_shader_cb(const NterpVec4 &src, const NterpVec4 &dst, void *user) noexcept {
    const auto *bd = static_cast<const MaliBlendDesc *>(user);
    if (!bd) return src;
    NterpVec4 s = src;
    if (bd->alpha_to_one) s.w = 1.0f;
    NterpVec4 out = dst;
    if (bd->mode == 3u) { /* Off */
        return dst;
    }
    if (bd->mode == 1u || (bd->mode == 0u && !bd->has_decoded_shader)) { /* Opaque (or Shader mode with null/inline-opaque descriptor) */
        if (bd->write_mask & 1u) out.x = s.x;
        if (bd->write_mask & 2u) out.y = s.y;
        if (bd->write_mask & 4u) out.z = s.z;
        if (bd->write_mask & 8u) out.w = s.w;
        return out;
    }
    /* Fixed-Function A + B * C */
    if (bd->write_mask & 1u) out.x = eval_mali_blend_ch(bd->rgb_fn, s.x, dst.x, s.w, dst.w, bd->constant);
    if (bd->write_mask & 2u) out.y = eval_mali_blend_ch(bd->rgb_fn, s.y, dst.y, s.w, dst.w, bd->constant);
    if (bd->write_mask & 4u) out.z = eval_mali_blend_ch(bd->rgb_fn, s.z, dst.z, s.w, dst.w, bd->constant);
    if (bd->write_mask & 8u) out.w = eval_mali_blend_ch(bd->alpha_fn, s.w, dst.w, s.w, dst.w, bd->constant);
    return out;
}

struct DepthStencilDesc {
    bool stencil_enable = false;
    bool depth_write = false;
    bool depth_test = false;
    bool depth_cull_enable = true;
    uint32_t depth_clamp_mode = 2u; /* 0=None, 1=[0,1], 2=Bounds, 3=Bounds+[0,1] */
    uint32_t depth_func = 7u; /* Always */
    uint32_t front_cmp = 7u, front_sfail = 0u, front_dfail = 0u, front_dpass = 0u;
    uint32_t back_cmp = 7u, back_sfail = 0u, back_dfail = 0u, back_dpass = 0u;
    uint8_t front_wmask = 0xFFu, back_wmask = 0xFFu;
    uint8_t front_vmask = 0xFFu, back_vmask = 0xFFu;
    uint8_t front_ref = 0u, back_ref = 0u;
};

static bool eval_func_f(uint32_t func, float a, float b) noexcept {
    switch (func & 7u) {
        case 0u: return false;
        case 1u: return a < b;
        case 2u: return a == b;
        case 3u: return a <= b;
        case 4u: return a > b;
        case 5u: return a != b;
        case 6u: return a >= b;
        case 7u: return true;
        default: return true;
    }
}

static bool eval_func_u8(uint32_t func, uint8_t a, uint8_t b) noexcept {
    switch (func & 7u) {
        case 0u: return false;
        case 1u: return a < b;
        case 2u: return a == b;
        case 3u: return a <= b;
        case 4u: return a > b;
        case 5u: return a != b;
        case 6u: return a >= b;
        case 7u: return true;
        default: return true;
    }
}

static uint8_t apply_stencil_op(uint32_t op, uint8_t cur, uint8_t ref) noexcept {
    switch (op & 7u) {
        case 0u: return cur;
        case 1u: return ref;
        case 2u: return 0u;
        case 3u: return static_cast<uint8_t>(~cur);
        case 4u: return static_cast<uint8_t>(cur + 1u);
        case 5u: return static_cast<uint8_t>(cur - 1u);
        case 6u: return (cur == 255u) ? 255u : static_cast<uint8_t>(cur + 1u);
        case 7u: return (cur == 0u) ? 0u : static_cast<uint8_t>(cur - 1u);
        default: return cur;
    }
}

struct QueuedGfxDraw {
    bool is_fullscreen = false;
    uint64_t tiler_va = 0;

    uint64_t pos_shader_va = 0;
    uint64_t vary_shader_va = 0;
    uint64_t frag_shader_va = 0;
    std::vector<uint8_t> pos_code;
    std::vector<uint8_t> vary_code;
    std::vector<uint8_t> frag_code;

    uint64_t pos_srt_va = 0, vary_srt_va = 0, frag_srt_va = 0;
    uint32_t pos_fau[256] = {}, vary_fau[256] = {}, frag_fau[256] = {};
    uint32_t pos_fau_cnt = 0, vary_fau_cnt = 0, frag_fau_cnt = 0;
    uint64_t pos_tls = 0, pos_wls = 0;
    uint64_t vary_tls = 0, vary_wls = 0;
    uint64_t frag_tls = 0, frag_wls = 0;

    uint32_t first_vertex = 0;
    uint32_t vertex_count = 0;
    uint32_t instance_count = 1;
    uint32_t first_index = 0;
    int32_t base_vertex = 0;
    uint32_t base_instance = 0;
    uint32_t index_array_size = 0;
    uint64_t index_array_va = 0;

    uint32_t scissor_min_x = 0, scissor_min_y = 0;
    uint32_t scissor_max_x = 0xFFFFu, scissor_max_y = 0xFFFFu;
    float min_z = 0.0f, max_z = 1.0f;
    uint64_t occlusion_va = 0;
    uint32_t prim_flags = 0;
    uint32_t dcd_flags0 = 0;
    uint32_t dcd_flags1 = 0x00FF0001u;

    uint32_t blend_count = 0;
    MaliBlendDesc blends[8] = {};
    DepthStencilDesc ds{};
};

std::mutex g_gfx_queue_mu;
std::unordered_map<uint64_t, std::vector<QueuedGfxDraw>> g_gfx_queues;

static void parse_blend_and_ds_raw(struct vulkend_mem *mem,
                                   uint32_t as_nr,
                                   uint64_t raw_blend,
                                   uint64_t ds_va,
                                   QueuedGfxDraw &draw) noexcept {
    uint64_t blend_va = raw_blend & 0x0000FFFFFFFFFFF0ULL;
    uint32_t cnt = static_cast<uint32_t>(raw_blend & 0x7u);
    if (cnt == 0u && blend_va != 0) cnt = 1u;
    if (cnt > 8u) cnt = 8u;
    draw.blend_count = cnt;
    for (uint32_t i = 0; i < 8u; ++i) {
        draw.blends[i] = MaliBlendDesc{};
        if (blend_va != 0 && i < cnt) {
            uint32_t b[4] = {};
            if (vulkend_mem_read(mem, as_nr, blend_va + i * 16ULL, b, sizeof(b), VULKEND_ACCESS_READ).ok) {
                uint32_t mode = b[2] & 3u;
                uint8_t cmask = static_cast<uint8_t>((b[1] >> 28) & 0xFu);
                bool enable = ((b[0] >> 9) & 1u) != 0;
                draw.blends[i].mode = mode;
                draw.blends[i].write_mask = (mode == 3u) ? 0u : ((mode == 0u) ? (cmask ? cmask : 0xFu) : (enable ? cmask : (cmask ? cmask : 0xFu)));
                draw.blends[i].srgb = ((b[0] >> 10) & 1u) != 0;
                draw.blends[i].alpha_to_one = ((b[0] >> 8) & 1u) != 0;
                draw.blends[i].constant = static_cast<float>((b[0] >> 16) & 0xFFFFu) / 65535.0f;
                draw.blends[i].rgb_fn = b[1] & 0xFFFu;
                draw.blends[i].alpha_fn = (b[1] >> 12) & 0xFFFu;
                for (int k = 0; k < 4; ++k) draw.blends[i].raw[k] = b[k];
                if (mode == 0u) {
                    uint64_t bs_va = (draw.frag_shader_va & 0xFFFFFFFF00000000ULL) |
                                     static_cast<uint64_t>(b[3] & 0xFFFFFFF0u);
                    draw.blends[i].shader_pc = bs_va;
                    if (bs_va != 0) {
                        scan_gfx_shader(mem, bs_va, draw.blends[i].shader_code);
                        if (!draw.blends[i].shader_code.empty()) {
                            NterpVulkendAdapter dec_adapter{};
                            draw.blends[i].has_decoded_shader = (dec_adapter.decode_shader(
                                draw.blends[i].shader_code.data(),
                                draw.blends[i].shader_code.size(),
                                11u, &draw.blends[i].decoded_shader) == 0);
                        }
                    }
                }
            }
        }
    }

    ds_va &= 0x0000FFFFFFFFFFFFULL;
    if (ds_va != 0) {
        uint32_t ds[8] = {};
        if (vulkend_mem_read(mem, as_nr, ds_va, ds, sizeof(ds), VULKEND_ACCESS_READ).ok) {
            draw.ds.front_cmp = (ds[0] >> 4) & 7u;
            draw.ds.front_sfail = (ds[0] >> 7) & 7u;
            draw.ds.front_dfail = (ds[0] >> 10) & 7u;
            draw.ds.front_dpass = (ds[0] >> 13) & 7u;
            draw.ds.back_cmp = (ds[0] >> 16) & 7u;
            draw.ds.back_sfail = (ds[0] >> 19) & 7u;
            draw.ds.back_dfail = (ds[0] >> 22) & 7u;
            draw.ds.back_dpass = (ds[0] >> 25) & 7u;
            draw.ds.stencil_enable = ((ds[0] >> 31) & 1u) != 0;
            draw.ds.front_wmask = static_cast<uint8_t>(ds[1] & 0xFFu);
            draw.ds.back_wmask = static_cast<uint8_t>((ds[1] >> 8) & 0xFFu);
            draw.ds.front_vmask = static_cast<uint8_t>((ds[1] >> 16) & 0xFFu);
            draw.ds.back_vmask = static_cast<uint8_t>((ds[1] >> 24) & 0xFFu);
            draw.ds.front_ref = static_cast<uint8_t>(ds[2] & 0xFFu);
            draw.ds.back_ref = static_cast<uint8_t>((ds[2] >> 8) & 0xFFu);
            draw.ds.depth_cull_enable = ((ds[4] >> 22) & 1u) != 0;
            draw.ds.depth_clamp_mode = (ds[4] >> 23) & 3u;
            draw.ds.depth_write = ((ds[4] >> 27) & 1u) != 0;
            draw.ds.depth_func = (ds[4] >> 29) & 7u;
            draw.ds.depth_test = (draw.ds.depth_func != 7u) || draw.ds.depth_write;
        }
    }
}

static void parse_blend_and_ds(struct vulkend_mem *mem,
                               const struct csffw_emu_state *st,
                               QueuedGfxDraw &draw) noexcept {
    parse_blend_and_ds_raw(mem, 0u, reg64(st, 50u), reg64(st, 52u), draw);
}

/* Converts a float RGBA color to Mali writeback format bytes with swizzle & optional sRGB. */
static void pack_rgba_to_wb(const NterpVec4 &c, const uint32_t raw4[4], bool is_raw,
                            uint32_t wb_fmt, uint32_t swizzle, bool srgb,
                            uint8_t out_px[16], uint32_t bpp) noexcept {
    std::memset(out_px, 0, 16u);
    if (is_raw || wb_fmt <= 7u) {
        std::memcpy(out_px, raw4, std::min<uint32_t>(bpp, 16u));
        return;
    }
    float ch[4] = {
        srgb ? linear_to_srgb(c.x) : clamp01(c.x),
        srgb ? linear_to_srgb(c.y) : clamp01(c.y),
        srgb ? linear_to_srgb(c.z) : clamp01(c.z),
        clamp01(c.w),
    };
    float sw[4] = { ch[0], ch[1], ch[2], ch[3] };
    if (swizzle != 0u) {
        for (int i = 0; i < 4; ++i) {
            uint32_t s = (swizzle >> (i * 3)) & 7u;
            if (s < 4u) sw[i] = ch[s];
            else if (s == 4u) sw[i] = 0.0f;
            else if (s == 5u) sw[i] = 1.0f;
        }
    }
    auto u8 = [](float f) -> uint8_t {
        return static_cast<uint8_t>(std::lround(clamp01(f) * 255.0f));
    };
    switch (wb_fmt) {
        case 16u: out_px[0] = u8(sw[0]); break;
        case 17u: out_px[0] = u8(sw[0]); out_px[1] = u8(sw[1]); break;
        case 18u: out_px[0] = u8(sw[0]); out_px[1] = u8(sw[1]); out_px[2] = u8(sw[2]); break;
        case 19u: out_px[0] = u8(sw[0]); out_px[1] = u8(sw[1]); out_px[2] = u8(sw[2]); out_px[3] = u8(sw[3]); break;
        case 20u: {
            uint16_t v = static_cast<uint16_t>(
                (static_cast<uint32_t>(std::lround(sw[0] * 15.0f)) & 0xFu) |
                ((static_cast<uint32_t>(std::lround(sw[1] * 15.0f)) & 0xFu) << 4) |
                ((static_cast<uint32_t>(std::lround(sw[2] * 15.0f)) & 0xFu) << 8) |
                ((static_cast<uint32_t>(std::lround(sw[3] * 15.0f)) & 0xFu) << 12));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        case 21u: {
            uint16_t v = static_cast<uint16_t>(
                (static_cast<uint32_t>(std::lround(sw[0] * 31.0f)) & 0x1Fu) |
                ((static_cast<uint32_t>(std::lround(sw[1] * 63.0f)) & 0x3Fu) << 5) |
                ((static_cast<uint32_t>(std::lround(sw[2] * 31.0f)) & 0x1Fu) << 11));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        case 24u: { /* R10G10B10A2 */
            uint32_t v = (static_cast<uint32_t>(std::lround(sw[0] * 1023.0f)) & 0x3FFu) |
                         ((static_cast<uint32_t>(std::lround(sw[1] * 1023.0f)) & 0x3FFu) << 10) |
                         ((static_cast<uint32_t>(std::lround(sw[2] * 1023.0f)) & 0x3FFu) << 20) |
                         ((static_cast<uint32_t>(std::lround(sw[3] * 3.0f)) & 0x3u) << 30);
            std::memcpy(out_px, &v, 4u);
            break;
        }
        case 28u: {
            uint16_t v = static_cast<uint16_t>(
                (static_cast<uint32_t>(std::lround(sw[0] * 31.0f)) & 0x1Fu) |
                ((static_cast<uint32_t>(std::lround(sw[1] * 31.0f)) & 0x1Fu) << 5) |
                ((static_cast<uint32_t>(std::lround(sw[2] * 31.0f)) & 0x1Fu) << 10) |
                ((sw[3] >= 0.5f ? 1u : 0u) << 15));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        case 29u: {
            uint16_t v = static_cast<uint16_t>(
                (sw[3] >= 0.5f ? 1u : 0u) |
                ((static_cast<uint32_t>(std::lround(sw[2] * 31.0f)) & 0x1Fu) << 1) |
                ((static_cast<uint32_t>(std::lround(sw[1] * 31.0f)) & 0x1Fu) << 6) |
                ((static_cast<uint32_t>(std::lround(sw[0] * 31.0f)) & 0x1Fu) << 11));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        default:
            out_px[0] = u8(sw[0]); out_px[1] = u8(sw[1]); out_px[2] = u8(sw[2]); out_px[3] = u8(sw[3]);
            break;
    }
}

static NterpVec4 unpack_wb_to_rgba(const uint8_t in_px[16], uint32_t wb_fmt,
                                   uint32_t swizzle, bool srgb) noexcept {
    float sw[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    switch (wb_fmt) {
        case 16u: sw[0] = in_px[0] / 255.0f; break;
        case 17u: sw[0] = in_px[0] / 255.0f; sw[1] = in_px[1] / 255.0f; break;
        case 18u: sw[0] = in_px[0] / 255.0f; sw[1] = in_px[1] / 255.0f; sw[2] = in_px[2] / 255.0f; break;
        case 19u: sw[0] = in_px[0] / 255.0f; sw[1] = in_px[1] / 255.0f; sw[2] = in_px[2] / 255.0f; sw[3] = in_px[3] / 255.0f; break;
        case 21u: {
            uint16_t v = 0; std::memcpy(&v, in_px, 2u);
            sw[0] = (v & 0x1Fu) / 31.0f;
            sw[1] = ((v >> 5) & 0x3Fu) / 63.0f;
            sw[2] = ((v >> 11) & 0x1Fu) / 31.0f;
            break;
        }
        default:
            sw[0] = in_px[0] / 255.0f; sw[1] = in_px[1] / 255.0f; sw[2] = in_px[2] / 255.0f; sw[3] = in_px[3] / 255.0f;
            break;
    }
    /* Invert swizzle back to internal RGBA order. */
    float ch[4] = { sw[0], sw[1], sw[2], sw[3] };
    if (swizzle != 0u) {
        for (int i = 0; i < 4; ++i) {
            uint32_t s = (swizzle >> (i * 3)) & 7u;
            if (s < 4u) ch[s] = sw[i];
        }
    }
    if (srgb) {
        ch[0] = srgb_to_linear(ch[0]);
        ch[1] = srgb_to_linear(ch[1]);
        ch[2] = srgb_to_linear(ch[2]);
    }
    return {ch[0], ch[1], ch[2], ch[3]};
}

static NterpVec4 decode_rtd_clear_rgba(uint32_t int_fmt, const uint32_t clr[4]) noexcept {
    if (int_fmt == 0u || int_fmt >= 32u) {
        return { u32_to_f32(clr[0]), u32_to_f32(clr[1]), u32_to_f32(clr[2]), u32_to_f32(clr[3]) };
    }
    uint32_t c0 = clr[0];
    if (int_fmt == 5u) {
        return { ((c0 >> 5) & 0x1Fu) / 31.0f, ((c0 >> 14) & 0x3Fu) / 63.0f,
                 ((c0 >> 25) & 0x1Fu) / 31.0f, 1.0f };
    }
    if (int_fmt == 6u) {
        return { ((c0 >> 5) & 0x1Fu) / 31.0f, ((c0 >> 15) & 0x1Fu) / 31.0f,
                 ((c0 >> 25) & 0x1Fu) / 31.0f, ((c0 >> 31) & 1u) ? 1.0f : 0.0f };
    }
    if (int_fmt == 4u) {
        return { ((c0 >> 4) & 0xFu) / 15.0f, ((c0 >> 12) & 0xFu) / 15.0f,
                 ((c0 >> 20) & 0xFu) / 15.0f, ((c0 >> 28) & 0xFu) / 15.0f };
    }
    return { (c0 & 0xFFu) / 255.0f, ((c0 >> 8) & 0xFFu) / 255.0f,
             ((c0 >> 16) & 0xFFu) / 255.0f, ((c0 >> 24) & 0xFFu) / 255.0f };
}

struct RtDescInfo {
    bool valid = false;
    bool write_en = false;
    bool clean_write = false;
    bool is_raw = false;
    bool srgb = false;
    bool afbc_ytr = false;
    bool afbc_split = false;
    bool afbc_wide = false;
    uint32_t int_fmt = 1u;
    uint32_t wb_fmt = 19u;
    uint32_t blk_fmt = 2u;
    uint32_t swizzle = 0u;
    uint32_t bpp = 4u;
    uint32_t row_stride = 0u;
    uint32_t wb_msaa = 0u;
    uint32_t surface_stride = 0u;
    uint32_t afbc_body_offset = 0u;
    uint64_t dst_va = 0u;
    uint32_t clr[4] = {};
    NterpVec4 clear_rgba{};
};

struct HostFb {
    uint32_t width = 0, height = 0;
    uint32_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
    uint32_t rt_count = 0;
    uint32_t zs_fmt = 0;
    uint32_t layer_index = 0;
    uint32_t sample_count = 1;
    uint32_t cur_sample_id = 0;
    RtDescInfo rts[8] = {};
    std::vector<NterpVec4> color[8];
    std::vector<NterpVec4> msaa_color[8];
    std::vector<uint32_t> raw_color[8]; /* 4 u32s per pixel for raw/integer RTs */
    std::vector<float> depth;
    std::vector<uint8_t> stencil;
};

static void msaa_sample_offset(uint32_t sample_count, uint32_t s, float *ox, float *oy) noexcept {
    static constexpr float kPos2[2][2] = {{0.75f, 0.75f}, {0.25f, 0.25f}};
    static constexpr float kPos4[4][2] = {
        {0.375f, 0.125f}, {0.875f, 0.375f}, {0.125f, 0.625f}, {0.625f, 0.875f}
    };
    static constexpr float kPos8[8][2] = {
        {0.5625f, 0.3125f}, {0.4375f, 0.6875f}, {0.8125f, 0.5625f}, {0.3125f, 0.1875f},
        {0.1875f, 0.8125f}, {0.0625f, 0.4375f}, {0.6875f, 0.9375f}, {0.9375f, 0.0625f}
    };
    if (sample_count == 2u && s < 2u) { *ox = kPos2[s][0]; *oy = kPos2[s][1]; return; }
    if (sample_count == 4u && s < 4u) { *ox = kPos4[s][0]; *oy = kPos4[s][1]; return; }
    if (sample_count == 8u && s < 8u) { *ox = kPos8[s][0]; *oy = kPos8[s][1]; return; }
    uint32_t g = (sample_count == 16u) ? 4u : 1u;
    *ox = (static_cast<float>(s % g) + 0.5f) / static_cast<float>(g);
    *oy = (static_cast<float>((s / g) % g) + 0.5f) / static_cast<float>(g);
}

static void exec_fragment_quad(NterpVulkendAdapter &adapter,
                               const vulkend_dispatch_ctx_t &frag_dctx,
                               const NterpDecodedShader &frag_shader,
                               const QueuedGfxDraw &draw,
                               const NterpQuadContext &quad,
                               const uint32_t tri_vidx[3],
                               bool front_facing,
                               std::vector<uint8_t> *vary_buf,
                               uint32_t vary_stride,
                               HostFb &fb,
                               uint64_t &occlusion_passed,
                               const uint16_t *sample_cov = nullptr) noexcept {
    if (quad.coverage_mask == 0u) return;

    uint8_t live_mask = quad.coverage_mask;
    uint32_t px_idx[4] = {};
    for (uint8_t l = 0; l < 4u; ++l) {
        uint32_t px = quad.quad_x + (l & 1u);
        uint32_t py = quad.quad_y + ((l >> 1) & 1u);
        if (px < fb.width && py < fb.height) {
            px_idx[l] = py * fb.width + px;
        } else {
            live_mask &= static_cast<uint8_t>(~(1u << l));
        }
    }
    if (live_mask == 0u) return;

    auto clamp_draw_depth = [&draw, &fb](float z) noexcept {
        if (draw.ds.depth_clamp_mode == 2u || draw.ds.depth_clamp_mode == 3u) {
            if (std::isfinite(draw.min_z) && std::isfinite(draw.max_z) &&
                (draw.min_z != 0.0f || draw.max_z != 0.0f)) {
                float lo = std::min(draw.min_z, draw.max_z);
                float hi = std::max(draw.min_z, draw.max_z);
                z = std::clamp(z, lo, hi);
            }
        }
        if (draw.ds.depth_clamp_mode == 1u || draw.ds.depth_clamp_mode == 3u || fb.zs_fmt != 14u) {
            z = clamp01(z);
        }
        return z;
    };

    /* Mali v10 DCD Flags 0 bits [5:4] = ZS Update Operation (0=Force Early, 2=Weak Early, 3=Force Late). */
    const uint32_t zs_update_op = (draw.dcd_flags0 >> 4) & 3u;
    const bool force_early_zs = (zs_update_op == 0u);
    if (force_early_zs && (draw.ds.stencil_enable || draw.ds.depth_test || draw.ds.depth_write)) {
        for (uint8_t l = 0; l < 4u; ++l) {
            if (((live_mask >> l) & 1u) == 0u) continue;
            uint32_t idx = px_idx[l];
            float fz = clamp_draw_depth(quad.depth[l]);
            bool z_pass = true;
            if (draw.ds.stencil_enable) {
                uint32_t scmp = front_facing ? draw.ds.front_cmp : draw.ds.back_cmp;
                uint8_t sref = front_facing ? draw.ds.front_ref : draw.ds.back_ref;
                uint8_t svmask = front_facing ? draw.ds.front_vmask : draw.ds.back_vmask;
                uint8_t swmask = front_facing ? draw.ds.front_wmask : draw.ds.back_wmask;
                uint8_t cur_s = fb.stencil[idx];
                if (!eval_func_u8(scmp, static_cast<uint8_t>(sref & svmask), static_cast<uint8_t>(cur_s & svmask))) {
                    uint32_t op = front_facing ? draw.ds.front_sfail : draw.ds.back_sfail;
                    uint8_t ns = apply_stencil_op(op, cur_s, sref);
                    fb.stencil[idx] = static_cast<uint8_t>((cur_s & ~swmask) | (ns & swmask));
                    live_mask &= static_cast<uint8_t>(~(1u << l));
                    continue;
                }
            }
            if (draw.ds.depth_test) {
                z_pass = eval_func_f(draw.ds.depth_func, fz, fb.depth[idx]);
            }
            if (draw.ds.stencil_enable) {
                uint8_t sref = front_facing ? draw.ds.front_ref : draw.ds.back_ref;
                uint8_t swmask = front_facing ? draw.ds.front_wmask : draw.ds.back_wmask;
                uint8_t cur_s = fb.stencil[idx];
                uint32_t op = z_pass ? (front_facing ? draw.ds.front_dpass : draw.ds.back_dpass)
                                     : (front_facing ? draw.ds.front_dfail : draw.ds.back_dfail);
                uint8_t ns = apply_stencil_op(op, cur_s, sref);
                fb.stencil[idx] = static_cast<uint8_t>((cur_s & ~swmask) | (ns & swmask));
            }
            if (!z_pass) {
                live_mask &= static_cast<uint8_t>(~(1u << l));
                continue;
            }
            if (draw.ds.depth_write) {
                fb.depth[idx] = fz;
            }
        }
        if (live_mask == 0u) return;
    }

    NterpGfxStageCtx gfx_ctx{};
    gfx_ctx.stage = NterpGfxStageCtx::Stage::FRAGMENT;
    gfx_ctx.vary_buf = vary_buf;
    gfx_ctx.vary_stride = vary_stride;
    gfx_ctx.quad = &quad;
    gfx_ctx.tri_vidx[0] = tri_vidx[0];
    gfx_ctx.tri_vidx[1] = tri_vidx[1];
    gfx_ctx.tri_vidx[2] = tri_vidx[2];
    gfx_ctx.front_facing = front_facing;
    gfx_ctx.sample_mask = draw.dcd_flags1 & 0xFFFFu;
    if (gfx_ctx.sample_mask == 0u) gfx_ctx.sample_mask = 0xFFFFu;
    gfx_ctx.rt_count = fb.rt_count;

    for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
        gfx_ctx.rt_internal_fmt[rt] = fb.rts[rt].int_fmt;
        gfx_ctx.rt_is_raw[rt] = fb.rts[rt].is_raw ? 1u : 0u;
        gfx_ctx.rt_blend[rt].blend_enable = true;
        gfx_ctx.rt_blend[rt].write_mask = draw.blends[rt].write_mask;
        gfx_ctx.rt_blend[rt].blend_shader = mali_blend_shader_cb;
        gfx_ctx.rt_blend[rt].blend_shader_user = const_cast<MaliBlendDesc *>(&draw.blends[rt]);
        if (draw.blends[rt].mode == 0u && draw.blends[rt].has_decoded_shader) {
            gfx_ctx.rt_blend_shader[rt] = &draw.blends[rt].decoded_shader;
            gfx_ctx.rt_blend_shader_va[rt] = draw.blends[rt].shader_pc;
        }
        for (uint8_t l = 0; l < 4u; ++l) {
            if ((live_mask >> l) & 1u) {
                gfx_ctx.rt_color[rt][l] = fb.color[rt][px_idx[l]];
                if (fb.rts[rt].is_raw) {
                    std::memcpy(gfx_ctx.rt_raw[rt][l], &fb.raw_color[rt][px_idx[l] * 4u], 16u);
                }
            }
        }
    }
    for (uint8_t l = 0; l < 4u; ++l) {
        gfx_ctx.frag_depth[l] = quad.depth[l];
        gfx_ctx.frag_stencil[l] = ((live_mask >> l) & 1u) ? fb.stencil[px_idx[l]] : 0u;
    }

    static thread_local NterpWarpState warp{};
    warp.gpu_arch = frag_shader.arch;
    warp.num_lanes = 4u;
    warp.pc = 0u;
    warp.scoreboard_pending = 0u;
    std::memset(warp.gpr, 0, 4u * sizeof(warp.gpr[0]));
    bool is_point_draw = ((draw.prim_flags & 0xFu) == 1u);
    warp.active_mask = is_point_draw ? live_mask : 0xFu;
    warp.discard_mask = is_point_draw ? 0u : static_cast<uint32_t>((~live_mask) & 0xFu);
    warp.specials.resource_table_pointer = frag_dctx.srt_va;
    warp.specials.shader_base_va = draw.frag_shader_va;
    warp.specials.thread_local_pointer = draw.frag_tls;
    warp.specials.workgroup_local_pointer = draw.frag_wls;
    for (uint32_t rt = 0; rt < 8u; ++rt) {
        warp.specials.blend_descriptor[rt] =
            (static_cast<uint64_t>(draw.blends[rt].raw[3]) << 32) | draw.blends[rt].raw[2];
    }
    if (frag_dctx.fau_words && frag_dctx.fau_word_count > 0) {
        uint32_t n = std::min<uint32_t>(frag_dctx.fau_word_count, kNterpFauWords);
        std::memcpy(warp.fau_uniforms, frag_dctx.fau_words, n * sizeof(uint32_t));
    }
    for (uint8_t l = 0; l < 4u; ++l) {
        uint32_t px = quad.quad_x + (l & 1u);
        uint32_t py = quad.quad_y + ((l >> 1) & 1u);
        warp.gpr[l][59] = ((py & 0xFFFFu) << 16) | (px & 0xFFFFu);
        warp.gpr[l][60] = ((live_mask >> l) & 1u) ? 0x0000FFFFu : 0u;
        warp.gpr[l][61] = (front_facing ? 1u : 0u) | ((fb.cur_sample_id & 0x1Fu) << 16);
        warp.gpr[l][62] = fb.layer_index & 0xFFu;
    }

    if (adapter.execute_graphics_warp(&frag_dctx, frag_shader, warp, &gfx_ctx) != 0) {
        static int f_logged = 0;
        if (f_logged < 3) {
            f_logged++;
            std::fprintf(stderr, "  [gfx_frag_fault] fault=%u pc=0x%llx va=0x%llx\n",
                         static_cast<unsigned>(adapter.last_fault),
                         static_cast<unsigned long long>(adapter.last_fault_pc),
                         static_cast<unsigned long long>(adapter.last_fault_va));
        }
        return;
    }

    /* Commit surviving pixels after discard + depth/stencil test. */
    uint8_t surviving = static_cast<uint8_t>(live_mask & (~gfx_ctx.discard_mask) & (~warp.discard_mask));
    for (uint8_t l = 0; l < 4u; ++l) {
        if (((surviving >> l) & 1u) == 0u) continue;
        uint32_t idx = px_idx[l];
        float fz = clamp_draw_depth(gfx_ctx.frag_depth[l]);
        bool z_pass = true;
        bool s_pass = true;

        if (!force_early_zs) {
            if (draw.ds.stencil_enable) {
                uint32_t scmp = front_facing ? draw.ds.front_cmp : draw.ds.back_cmp;
                uint8_t sref = front_facing ? draw.ds.front_ref : draw.ds.back_ref;
                uint8_t svmask = front_facing ? draw.ds.front_vmask : draw.ds.back_vmask;
                uint8_t swmask = front_facing ? draw.ds.front_wmask : draw.ds.back_wmask;
                uint8_t cur_s = fb.stencil[idx];
                s_pass = eval_func_u8(scmp, static_cast<uint8_t>(sref & svmask), static_cast<uint8_t>(cur_s & svmask));
                if (!s_pass) {
                    uint32_t op = front_facing ? draw.ds.front_sfail : draw.ds.back_sfail;
                    uint8_t ns = apply_stencil_op(op, cur_s, sref);
                    fb.stencil[idx] = static_cast<uint8_t>((cur_s & ~swmask) | (ns & swmask));
                    continue;
                }
            }
            if (draw.ds.depth_test) {
                z_pass = eval_func_f(draw.ds.depth_func, fz, fb.depth[idx]);
            }
            if (draw.ds.stencil_enable) {
                uint8_t sref = front_facing ? draw.ds.front_ref : draw.ds.back_ref;
                uint8_t swmask = front_facing ? draw.ds.front_wmask : draw.ds.back_wmask;
                uint8_t cur_s = fb.stencil[idx];
                uint32_t op = z_pass ? (front_facing ? draw.ds.front_dpass : draw.ds.back_dpass)
                                     : (front_facing ? draw.ds.front_dfail : draw.ds.back_dfail);
                uint8_t ns = apply_stencil_op(op, cur_s, sref);
                fb.stencil[idx] = static_cast<uint8_t>((cur_s & ~swmask) | (ns & swmask));
            }
            if (!z_pass) continue;

            if (draw.ds.depth_write) {
                fb.depth[idx] = fz;
            }
        }
        occlusion_passed++;

        uint32_t rt_mask = (draw.dcd_flags1 >> 16) & 0xFFu;
        if (rt_mask == 0u) rt_mask = 0xFFu;
        for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
            if (((rt_mask >> rt) & 1u) == 0u) continue;
            if (((gfx_ctx.rt_written[rt] >> l) & 1u) == 0u) continue;
            if (fb.rts[rt].is_raw) {
                std::memcpy(&fb.raw_color[rt][idx * 4u], gfx_ctx.rt_raw[rt][l], 16u);
            } else {
                fb.color[rt][idx] = gfx_ctx.rt_color[rt][l];
                if (!fb.msaa_color[rt].empty() && fb.sample_count > 1u) {
                    const uint16_t smask = sample_cov
                        ? sample_cov[l]
                        : static_cast<uint16_t>((1u << fb.sample_count) - 1u);
                    for (uint32_t s = 0; s < fb.sample_count; ++s) {
                        if ((smask >> s) & 1u) {
                            fb.msaa_color[rt][idx * fb.sample_count + s] = gfx_ctx.rt_color[rt][l];
                        }
                    }
                }
            }
        }
    }
}

static void rasterize_triangle_live(NterpVulkendAdapter &adapter,
                                    const vulkend_dispatch_ctx_t &frag_dctx,
                                    const NterpDecodedShader &frag_shader,
                                    const QueuedGfxDraw &draw,
                                    const NterpScreenVertex &v0,
                                    const NterpScreenVertex &v1,
                                    const NterpScreenVertex &v2,
                                    const uint32_t tri_vidx[3],
                                    std::vector<uint8_t> *vary_buf,
                                    uint32_t vary_stride,
                                    HostFb &fb,
                                    uint64_t &occlusion_passed) noexcept {
    float area2 = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
    if (std::fabs(area2) < 1e-8f) return;

    bool front_ccw = ((draw.dcd_flags0 >> 16) & 1u) != 0;
    bool cull_front = ((draw.dcd_flags0 >> 17) & 1u) != 0;
    bool cull_back = ((draw.dcd_flags0 >> 18) & 1u) != 0;
    bool is_front = front_ccw ? (area2 < 0.0f) : (area2 > 0.0f);
    if ((is_front && cull_front) || (!is_front && cull_back)) return;

    float inv_area = 1.0f / area2;
    float sign = (area2 > 0.0f) ? 1.0f : -1.0f;

    auto edge = [](float ax, float ay, float bx, float by, float px, float py) noexcept {
        return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
    };
    auto is_top_left = [sign](float ax, float ay, float bx, float by) noexcept {
        float dx = (bx - ax) * sign;
        float dy = (by - ay) * sign;
        return (dy < 0.0f) || (dy == 0.0f && dx > 0.0f);
    };
    bool tl0 = is_top_left(v1.x, v1.y, v2.x, v2.y);
    bool tl1 = is_top_left(v2.x, v2.y, v0.x, v0.y);
    bool tl2 = is_top_left(v0.x, v0.y, v1.x, v1.y);

    int32_t clip_x0 = static_cast<int32_t>(std::max(fb.min_x, draw.scissor_min_x));
    int32_t clip_y0 = static_cast<int32_t>(std::max(fb.min_y, draw.scissor_min_y));
    int32_t clip_x1 = static_cast<int32_t>(std::min(fb.max_x, draw.scissor_max_x));
    int32_t clip_y1 = static_cast<int32_t>(std::min(fb.max_y, draw.scissor_max_y));

    int32_t min_x = std::max(clip_x0, static_cast<int32_t>(std::floor(std::min({v0.x, v1.x, v2.x}))));
    int32_t min_y = std::max(clip_y0, static_cast<int32_t>(std::floor(std::min({v0.y, v1.y, v2.y}))));
    int32_t max_x = std::min(clip_x1, static_cast<int32_t>(std::ceil(std::max({v0.x, v1.x, v2.x}))));
    int32_t max_y = std::min(clip_y1, static_cast<int32_t>(std::ceil(std::max({v0.y, v1.y, v2.y}))));
    if (min_x > max_x || min_y > max_y) return;

    uint32_t qx0 = static_cast<uint32_t>(min_x) & ~1u;
    uint32_t qy0 = static_cast<uint32_t>(min_y) & ~1u;
    uint32_t qx1 = static_cast<uint32_t>(max_x) & ~1u;
    uint32_t qy1 = static_cast<uint32_t>(max_y) & ~1u;

    for (uint32_t qy = qy0; qy <= qy1; qy += 2u) {
        for (uint32_t qx = qx0; qx <= qx1; qx += 2u) {
            NterpQuadContext quad{};
            quad.quad_x = qx;
            quad.quad_y = qy;
            quad.tri[0] = &v0;
            quad.tri[1] = &v1;
            quad.tri[2] = &v2;

            uint16_t sample_cov[4] = {0u, 0u, 0u, 0u};
            const bool use_msaa = (fb.sample_count > 1u && fb.sample_count <= 16u);
            for (uint8_t l = 0; l < 4u; ++l) {
                uint32_t px = qx + (l & 1u);
                uint32_t py = qy + ((l >> 1) & 1u);
                float sx = static_cast<float>(px) + 0.5f;
                float sy = static_cast<float>(py) + 0.5f;

                float e0 = edge(v1.x, v1.y, v2.x, v2.y, sx, sy);
                float e1 = edge(v2.x, v2.y, v0.x, v0.y, sx, sy);
                float e2 = edge(v0.x, v0.y, v1.x, v1.y, sx, sy);

                quad.bary[l][0] = e0 * inv_area;
                quad.bary[l][1] = e1 * inv_area;
                quad.bary[l][2] = e2 * inv_area;
                quad.depth[l] = quad.bary[l][0] * v0.z + quad.bary[l][1] * v1.z + quad.bary[l][2] * v2.z;

                const bool in_clip =
                    static_cast<int32_t>(px) >= clip_x0 && static_cast<int32_t>(px) <= clip_x1 &&
                    static_cast<int32_t>(py) >= clip_y0 && static_cast<int32_t>(py) <= clip_y1;
                if (!in_clip) continue;
                if (use_msaa) {
                    uint16_t sm = 0u;
                    for (uint32_t s = 0; s < fb.sample_count; ++s) {
                        float ox = 0.5f, oy = 0.5f;
                        msaa_sample_offset(fb.sample_count, s, &ox, &oy);
                        float me0 = edge(v1.x, v1.y, v2.x, v2.y, static_cast<float>(px) + ox, static_cast<float>(py) + oy) * sign;
                        float me1 = edge(v2.x, v2.y, v0.x, v0.y, static_cast<float>(px) + ox, static_cast<float>(py) + oy) * sign;
                        float me2 = edge(v0.x, v0.y, v1.x, v1.y, static_cast<float>(px) + ox, static_cast<float>(py) + oy) * sign;
                        if ((me0 > 0.0f || (me0 == 0.0f && tl0)) &&
                            (me1 > 0.0f || (me1 == 0.0f && tl1)) &&
                            (me2 > 0.0f || (me2 == 0.0f && tl2))) {
                            sm |= static_cast<uint16_t>(1u << s);
                        }
                    }
                    sample_cov[l] = sm;
                    if (sm != 0u) quad.coverage_mask |= static_cast<uint8_t>(1u << l);
                } else {
                    float se0 = e0 * sign;
                    float se1 = e1 * sign;
                    float se2 = e2 * sign;
                    bool inside = (se0 > 0.0f || (se0 == 0.0f && tl0)) &&
                                  (se1 > 0.0f || (se1 == 0.0f && tl1)) &&
                                  (se2 > 0.0f || (se2 == 0.0f && tl2));
                    if (inside) quad.coverage_mask |= static_cast<uint8_t>(1u << l);
                }
            }
            if (quad.coverage_mask != 0u) {
                exec_fragment_quad(adapter, frag_dctx, frag_shader, draw, quad, tri_vidx,
                                   is_front, vary_buf, vary_stride, fb, occlusion_passed,
                                   use_msaa ? sample_cov : nullptr);
            }
        }
    }
}

static void rasterize_point_live(NterpVulkendAdapter &adapter,
                                 const vulkend_dispatch_ctx_t &frag_dctx,
                                 const NterpDecodedShader &frag_shader,
                                 const QueuedGfxDraw &draw,
                                 const NterpScreenVertex &v,
                                 uint32_t vidx,
                                 std::vector<uint8_t> *vary_buf,
                                 uint32_t vary_stride,
                                 HostFb &fb,
                                 uint64_t &occlusion_passed) noexcept {
    int32_t clip_x0 = static_cast<int32_t>(std::max(fb.min_x, draw.scissor_min_x));
    int32_t clip_y0 = static_cast<int32_t>(std::max(fb.min_y, draw.scissor_min_y));
    int32_t clip_x1 = static_cast<int32_t>(std::min(fb.max_x, draw.scissor_max_x));
    int32_t clip_y1 = static_cast<int32_t>(std::min(fb.max_y, draw.scissor_max_y));
    if (clip_x0 > clip_x1 || clip_y0 > clip_y1) return;

    float ps = (std::isfinite(v.point_size) && v.point_size > 1.0f) ? v.point_size : 1.0f;
    if (ps <= 1.0f) {
        int32_t px = static_cast<int32_t>(std::floor(v.x));
        int32_t py = static_cast<int32_t>(std::floor(v.y));
        if (px < clip_x0 || px > clip_x1 || py < clip_y0 || py > clip_y1) return;

        NterpQuadContext quad{};
        quad.quad_x = static_cast<uint32_t>(px) & ~1u;
        quad.quad_y = static_cast<uint32_t>(py) & ~1u;
        quad.tri[0] = &v; quad.tri[1] = &v; quad.tri[2] = &v;
        uint8_t lane = static_cast<uint8_t>(((py & 1) << 1) | (px & 1));
        quad.coverage_mask = static_cast<uint8_t>(1u << lane);
        for (uint8_t l = 0; l < 4u; ++l) {
            quad.bary[l][0] = 1.0f; quad.bary[l][1] = 0.0f; quad.bary[l][2] = 0.0f;
            quad.depth[l] = v.z;
        }
        uint32_t tv[3] = {vidx, vidx, vidx};
        exec_fragment_quad(adapter, frag_dctx, frag_shader, draw, quad, tv, true,
                           vary_buf, vary_stride, fb, occlusion_passed);
        return;
    }

    float half = 0.5f * ps;
    float x_lo = v.x - half, x_hi = v.x + half;
    float y_lo = v.y - half, y_hi = v.y + half;
    int32_t min_x = std::max(clip_x0, static_cast<int32_t>(std::floor(x_lo)));
    int32_t max_x = std::min(clip_x1, static_cast<int32_t>(std::ceil(x_hi)));
    int32_t min_y = std::max(clip_y0, static_cast<int32_t>(std::floor(y_lo)));
    int32_t max_y = std::min(clip_y1, static_cast<int32_t>(std::ceil(y_hi)));
    if (min_x > max_x || min_y > max_y) return;

    uint32_t qx0 = static_cast<uint32_t>(min_x) & ~1u;
    uint32_t qy0 = static_cast<uint32_t>(min_y) & ~1u;
    uint32_t qx1 = static_cast<uint32_t>(max_x) & ~1u;
    uint32_t qy1 = static_cast<uint32_t>(max_y) & ~1u;
    uint32_t tv[3] = {vidx, vidx, vidx};
    for (uint32_t qy = qy0; qy <= qy1; qy += 2u) {
        for (uint32_t qx = qx0; qx <= qx1; qx += 2u) {
            NterpQuadContext quad{};
            quad.quad_x = qx;
            quad.quad_y = qy;
            quad.tri[0] = &v; quad.tri[1] = &v; quad.tri[2] = &v;
            for (uint8_t l = 0; l < 4u; ++l) {
                int32_t px = static_cast<int32_t>(qx + (l & 1u));
                int32_t py = static_cast<int32_t>(qy + ((l >> 1) & 1u));
                quad.bary[l][0] = 1.0f; quad.bary[l][1] = 0.0f; quad.bary[l][2] = 0.0f;
                quad.depth[l] = v.z;
                if (px >= clip_x0 && px <= clip_x1 && py >= clip_y0 && py <= clip_y1) {
                    float cx = static_cast<float>(px) + 0.5f;
                    float cy = static_cast<float>(py) + 0.5f;
                    if (cx >= x_lo && cx < x_hi && cy >= y_lo && cy < y_hi) {
                        quad.coverage_mask |= static_cast<uint8_t>(1u << l);
                    }
                }
            }
            if (quad.coverage_mask != 0u) {
                exec_fragment_quad(adapter, frag_dctx, frag_shader, draw, quad, tv, true,
                                   vary_buf, vary_stride, fb, occlusion_passed);
            }
        }
    }
}

static void rasterize_line_live(NterpVulkendAdapter &adapter,
                                const vulkend_dispatch_ctx_t &frag_dctx,
                                const NterpDecodedShader &frag_shader,
                                const QueuedGfxDraw &draw,
                                const NterpScreenVertex &v0,
                                const NterpScreenVertex &v1,
                                uint32_t vi0, uint32_t vi1,
                                std::vector<uint8_t> *vary_buf,
                                uint32_t vary_stride,
                                HostFb &fb,
                                uint64_t &occlusion_passed) noexcept {
    float dx = v1.x - v0.x;
    float dy = v1.y - v0.y;
    int32_t steps = static_cast<int32_t>(std::ceil(std::max(std::fabs(dx), std::fabs(dy))));
    if (steps <= 0) {
        rasterize_point_live(adapter, frag_dctx, frag_shader, draw, v0, vi0, vary_buf, vary_stride, fb, occlusion_passed);
        return;
    }
    int32_t clip_x0 = static_cast<int32_t>(std::max(fb.min_x, draw.scissor_min_x));
    int32_t clip_y0 = static_cast<int32_t>(std::max(fb.min_y, draw.scissor_min_y));
    int32_t clip_x1 = static_cast<int32_t>(std::min(fb.max_x, draw.scissor_max_x));
    int32_t clip_y1 = static_cast<int32_t>(std::min(fb.max_y, draw.scissor_max_y));
    uint32_t tv[3] = {vi0, vi1, vi1};
    for (int32_t s = 0; s <= steps; ++s) {
        float t = static_cast<float>(s) / static_cast<float>(steps);
        int32_t px = static_cast<int32_t>(std::floor(v0.x + dx * t));
        int32_t py = static_cast<int32_t>(std::floor(v0.y + dy * t));
        if (px < clip_x0 || px > clip_x1 || py < clip_y0 || py > clip_y1) continue;
        NterpQuadContext quad{};
        quad.quad_x = static_cast<uint32_t>(px) & ~1u;
        quad.quad_y = static_cast<uint32_t>(py) & ~1u;
        quad.tri[0] = &v0; quad.tri[1] = &v1; quad.tri[2] = &v1;
        uint8_t lane = static_cast<uint8_t>(((py & 1) << 1) | (px & 1));
        quad.coverage_mask = static_cast<uint8_t>(1u << lane);
        for (uint8_t l = 0; l < 4u; ++l) {
            quad.bary[l][0] = 1.0f - t; quad.bary[l][1] = t; quad.bary[l][2] = 0.0f;
            quad.depth[l] = v0.z * (1.0f - t) + v1.z * t;
        }
        exec_fragment_quad(adapter, frag_dctx, frag_shader, draw, quad, tv, true,
                           vary_buf, vary_stride, fb, occlusion_passed);
    }
}

static bool run_queued_draw(struct vulkend_mem *mem, uint32_t as_nr,
                            const QueuedGfxDraw &draw, HostFb &fb, int debug_log) noexcept {
    if (draw.frag_code.empty()) return false;
    /* Guest drivers reuse command-buffer descriptor pool VAs across draws. */
    NterpVulkendAdapter::invalidate_descriptor_caches();

    NterpVulkendAdapter adapter{};
    NterpDecodedShader frag_shader{};
    if (adapter.decode_shader(draw.frag_code.data(), draw.frag_code.size(), 11u, &frag_shader) != 0) {
        return false;
    }
    if (debug_log >= 2) {
        for (uint32_t rt = 0; rt < 8u; ++rt) {
            if (rt < draw.blend_count) {
                const auto &bd = draw.blends[rt];
                std::fprintf(stderr, "  [gfx_blend rt=%u mode=%u wm=0x%x srgb=%d a2o=%d cst=%.4f rgb_fn=0x%03x a_fn=0x%03x raw=(%08x %08x %08x %08x)]\n",
                             rt, bd.mode, bd.write_mask, bd.srgb ? 1 : 0, bd.alpha_to_one ? 1 : 0,
                             bd.constant, bd.rgb_fn, bd.alpha_fn, bd.raw[0], bd.raw[1], bd.raw[2], bd.raw[3]);
            }
            if (draw.blends[rt].mode == 0u && draw.blends[rt].has_decoded_shader) {
                std::fprintf(stderr, "  [gfx_blend_shader rt=%u va=0x%llx insns=%zu]\n",
                             rt, static_cast<unsigned long long>(draw.blends[rt].shader_pc),
                             draw.blends[rt].decoded_shader.insns.size());
                for (size_t k = 0; k < draw.blends[rt].decoded_shader.insns.size(); ++k) {
                    const auto &di = draw.blends[rt].decoded_shader.insns[k];
                    std::fprintf(stderr, "    bs[%02zx]: %016llx %-14s.%-5s dst=%u srcs=[%u,%u,%u] flow=%u\n",
                                 k * 8u, (unsigned long long)di.raw, kNterpOpMeta[di.opcode].name,
                                 kNterpOpMeta[di.opcode].variant, di.dst, di.src[0], di.src[1], di.src[2],
                                 static_cast<unsigned>((di.raw >> 59) & 0xFu));
                }
            }
        }
    }

    vulkend_dispatch_ctx_t frag_dctx{};
    frag_dctx.as_nr = as_nr;
    frag_dctx.gpu_arch = 11u;
    frag_dctx.code = draw.frag_code.data();
    frag_dctx.code_bytes = draw.frag_code.size();
    frag_dctx.fau_words = draw.frag_fau;
    frag_dctx.fau_word_count = draw.frag_fau_cnt;
    frag_dctx.srt_va = draw.frag_srt_va;
    frag_dctx.mem = mem;

    uint64_t occlusion_passed = 0;

    if (draw.is_fullscreen) {
        if (debug_log >= 4) {
            std::fprintf(stderr, "[nterp_csf_gfx] FULLSCREEN_FRAG va=0x%llx insns=%zu fau=%u srt=0x%llx\n",
                         static_cast<unsigned long long>(draw.frag_shader_va),
                         frag_shader.insns.size(), draw.frag_fau_cnt,
                         static_cast<unsigned long long>(draw.frag_srt_va));
            for (size_t i = 0; i < frag_shader.insns.size(); ++i) {
                const auto &in = frag_shader.insns[i];
                const auto &m = kNterpOpMeta[in.opcode];
                std::fprintf(stderr, "  %03zu: %016llx %-12s %-7s dst=%u srcs=[%u,%u,%u] swz=[%u,%u,%u]\n",
                             i * 8u, static_cast<unsigned long long>(in.raw),
                             m.name ? m.name : "?", m.variant ? m.variant : "",
                             in.dst, in.src[0], in.src[1], in.src[2],
                             in.swz[0], in.swz[1], in.swz[2]);
            }
            if (draw.frag_fau_cnt > 0u) {
                std::fprintf(stderr, "  FRAG_FAU(%u):", draw.frag_fau_cnt);
                for (uint32_t i = 0; i < std::min<uint32_t>(draw.frag_fau_cnt, 32u); ++i) {
                    std::fprintf(stderr, " u%u=0x%08x", i, draw.frag_fau[i]);
                }
                std::fprintf(stderr, "\n");
            }
        }
        uint32_t x0 = std::max(fb.min_x, draw.scissor_min_x);
        uint32_t y0 = std::max(fb.min_y, draw.scissor_min_y);
        uint32_t x1 = std::min(fb.max_x, draw.scissor_max_x);
        uint32_t y1 = std::min(fb.max_y, draw.scissor_max_y);
        if (x0 <= x1 && y0 <= y1) {
            NterpScreenVertex dummy{};
            uint32_t tv[3] = {0, 0, 0};
            for (uint32_t qy = (y0 & ~1u); qy <= (y1 & ~1u); qy += 2u) {
                for (uint32_t qx = (x0 & ~1u); qx <= (x1 & ~1u); qx += 2u) {
                    NterpQuadContext quad{};
                    quad.quad_x = qx;
                    quad.quad_y = qy;
                    quad.tri[0] = &dummy; quad.tri[1] = &dummy; quad.tri[2] = &dummy;
                    for (uint8_t l = 0; l < 4u; ++l) {
                        uint32_t px = qx + (l & 1u);
                        uint32_t py = qy + ((l >> 1) & 1u);
                        quad.bary[l][0] = 1.0f;
                        quad.depth[l] = 0.0f;
                        if (px >= x0 && px <= x1 && py >= y0 && py <= y1) {
                            quad.coverage_mask |= static_cast<uint8_t>(1u << l);
                        }
                    }
                    exec_fragment_quad(adapter, frag_dctx, frag_shader, draw, quad, tv, true,
                                       nullptr, 0u, fb, occlusion_passed);
                }
            }
        }
        return true;
    }

    if (draw.pos_code.empty() || draw.vertex_count == 0 || draw.instance_count == 0) {
        return false;
    }

    NterpDecodedShader pos_shader{};
    if (adapter.decode_shader(draw.pos_code.data(), draw.pos_code.size(), 11u, &pos_shader) != 0) {
        return false;
    }
    NterpDecodedShader vary_shader{};
    bool has_vary = false;
    if (!draw.vary_code.empty()) {
        has_vary = (adapter.decode_shader(draw.vary_code.data(), draw.vary_code.size(), 11u, &vary_shader) == 0);
    }

    vulkend_dispatch_ctx_t pos_dctx{};
    pos_dctx.as_nr = as_nr;
    pos_dctx.gpu_arch = 11u;
    pos_dctx.code = draw.pos_code.data();
    pos_dctx.code_bytes = draw.pos_code.size();
    pos_dctx.fau_words = draw.pos_fau;
    pos_dctx.fau_word_count = draw.pos_fau_cnt;
    pos_dctx.srt_va = draw.pos_srt_va;
    pos_dctx.mem = mem;

    vulkend_dispatch_ctx_t vary_dctx{};
    vary_dctx.as_nr = as_nr;
    vary_dctx.gpu_arch = 11u;
    vary_dctx.code = draw.vary_code.data();
    vary_dctx.code_bytes = draw.vary_code.size();
    vary_dctx.fau_words = draw.vary_fau;
    vary_dctx.fau_word_count = draw.vary_fau_cnt;
    vary_dctx.srt_va = draw.vary_srt_va;
    vary_dctx.mem = mem;

    const uint32_t idx_type = (draw.prim_flags >> 8) & 7u; /* 0=None, 1=U8, 2=U16, 3=U32 */
    const uint32_t draw_mode = draw.prim_flags & 0xFu;
    const uint32_t vcount = std::min<uint32_t>(draw.vertex_count, 65536u);
    const uint32_t icount = std::min<uint32_t>(draw.instance_count, 256u);

    std::vector<uint32_t> indices(vcount);
    for (uint32_t i = 0; i < vcount; ++i) {
        if (idx_type == 0u || draw.index_array_va == 0u) {
            indices[i] = static_cast<uint32_t>(static_cast<int32_t>(draw.first_vertex + i) + draw.base_vertex);
        } else if (idx_type == 1u) {
            uint8_t v = 0;
            vulkend_mem_read(mem, as_nr, draw.index_array_va + (static_cast<uint64_t>(draw.first_index) + i), &v, 1u, VULKEND_ACCESS_READ);
            indices[i] = static_cast<uint32_t>(static_cast<int32_t>(v) + draw.base_vertex);
        } else if (idx_type == 2u) {
            uint16_t v = 0;
            vulkend_mem_read(mem, as_nr, draw.index_array_va + (static_cast<uint64_t>(draw.first_index) + i) * 2ULL, &v, 2u, VULKEND_ACCESS_READ);
            indices[i] = static_cast<uint32_t>(static_cast<int32_t>(v) + draw.base_vertex);
        } else {
            uint32_t v = 0;
            vulkend_mem_read(mem, as_nr, draw.index_array_va + (static_cast<uint64_t>(draw.first_index) + i) * 4ULL, &v, 4u, VULKEND_ACCESS_READ);
            indices[i] = static_cast<uint32_t>(static_cast<int32_t>(v) + draw.base_vertex);
        }
    }

    constexpr uint32_t kPosStride = 128u;
    constexpr uint32_t kVaryStride = 256u;

    for (uint32_t inst = 0; inst < icount; ++inst) {
        uint32_t inst_id = draw.base_instance + inst;
        std::vector<uint8_t> pos_buf(static_cast<size_t>(vcount) * kPosStride, 0u);
        std::vector<uint8_t> vary_buf(has_vary ? static_cast<size_t>(vcount) * kVaryStride : 0u, 0u);
        std::vector<NterpScreenVertex> verts(vcount);

        NterpGfxStageCtx pos_ctx{};
        pos_ctx.stage = NterpGfxStageCtx::Stage::POSITION;
        pos_ctx.pos_buf = &pos_buf;
        pos_ctx.vary_buf = &vary_buf;
        pos_ctx.vary_stride = kVaryStride;

        for (uint32_t base = 0; base < vcount; base += 16u) {
            uint32_t lanes = std::min<uint32_t>(16u, vcount - base);
            NterpWarpState pw{};
            pw.init(pos_shader.arch, 16u);
            pw.active_mask = (lanes == 16u) ? 0xFFFFu : ((1u << lanes) - 1u);
            pw.specials.resource_table_pointer = pos_dctx.srt_va;
            pw.specials.shader_base_va = draw.pos_shader_va;
            pw.specials.thread_local_pointer = draw.pos_tls;
            pw.specials.workgroup_local_pointer = draw.pos_wls;
            if (pos_dctx.fau_words && pos_dctx.fau_word_count > 0) {
                uint32_t n = std::min<uint32_t>(pos_dctx.fau_word_count, kNterpFauWords);
                std::memcpy(pw.fau_uniforms, pos_dctx.fau_words, n * sizeof(uint32_t));
            }
            for (uint32_t l = 0; l < lanes; ++l) {
                uint32_t vi = base + l;
                pw.gpr[l][59] = vi * kPosStride;
                pw.gpr[l][60] = indices[vi];
                pw.gpr[l][61] = inst_id;
                pw.gpr[l][62] = vi;
            }
            int prc = adapter.execute_graphics_warp(&pos_dctx, pos_shader, pw, &pos_ctx);
            if (debug_log >= 2 && base == 0) {
                std::fprintf(stderr, "  [gfx_pos_regs] r0..r7=(%08x %08x %08x %08x | %08x %08x %08x %08x) u0..u7=(%08x %08x %08x %08x %08x %08x %08x %08x)\n",
                             pw.gpr[0][0], pw.gpr[0][1], pw.gpr[0][2], pw.gpr[0][3],
                             pw.gpr[0][4], pw.gpr[0][5], pw.gpr[0][6], pw.gpr[0][7],
                             draw.pos_fau[0], draw.pos_fau[1], draw.pos_fau[2], draw.pos_fau[3],
                             draw.pos_fau[4], draw.pos_fau[5], draw.pos_fau[6], draw.pos_fau[7]);
            }
            if ((debug_log >= 2 && prc != 0) || (debug_log >= 3 && base == 0)) {
                for (size_t k = 0; k < pos_shader.insns.size(); ++k) {
                    const auto &di = pos_shader.insns[k];
                    std::fprintf(stderr, "    pos[%02zx]: %016llx %-14s.%-5s dst=%u srcs=[%u,%u,%u]\n",
                                 k * 8u, (unsigned long long)di.raw, kNterpOpMeta[di.opcode].name, kNterpOpMeta[di.opcode].variant,
                                 di.dst, di.src[0], di.src[1], di.src[2]);
                }
                std::fprintf(stderr, "  [gfx_pos_fault] rc=%d fault=%u pc=0x%llx va=0x%llx\n",
                             prc, static_cast<unsigned>(adapter.last_fault),
                             static_cast<unsigned long long>(adapter.last_fault_pc),
                             static_cast<unsigned long long>(adapter.last_fault_va));
            }

            if (has_vary) {
                NterpGfxStageCtx vary_ctx{};
                vary_ctx.stage = NterpGfxStageCtx::Stage::VARYING;
                vary_ctx.pos_buf = &pos_buf;
                vary_ctx.vary_buf = &vary_buf;
                vary_ctx.vary_stride = kVaryStride;

                NterpWarpState vw{};
                vw.init(vary_shader.arch, 16u);
                vw.active_mask = pw.active_mask;
                vw.specials.resource_table_pointer = vary_dctx.srt_va;
                vw.specials.shader_base_va = draw.vary_shader_va;
                vw.specials.thread_local_pointer = draw.vary_tls;
                vw.specials.workgroup_local_pointer = draw.vary_wls;
                if (vary_dctx.fau_words && vary_dctx.fau_word_count > 0) {
                    uint32_t n = std::min<uint32_t>(vary_dctx.fau_word_count, kNterpFauWords);
                    std::memcpy(vw.fau_uniforms, vary_dctx.fau_words, n * sizeof(uint32_t));
                }
                for (uint32_t l = 0; l < lanes; ++l) {
                    uint32_t vi = base + l;
                    vw.gpr[l][59] = vi * kVaryStride;
                    vw.gpr[l][60] = indices[vi];
                    vw.gpr[l][61] = inst_id;
                    vw.gpr[l][62] = vi;
                }
                int vrc = adapter.execute_graphics_warp(&vary_dctx, vary_shader, vw, &vary_ctx);
                if (debug_log >= 2 && base == 0) {
                    std::fprintf(stderr, "  [gfx_vary] rc=%d fault=%u pc=0x%llx va=0x%llx vary_buf_sz=%zu\n",
                                 vrc, static_cast<unsigned>(adapter.last_fault),
                                 static_cast<unsigned long long>(adapter.last_fault_pc),
                                 static_cast<unsigned long long>(adapter.last_fault_va),
                                 vary_buf.size());
                    for (size_t k = 0; k < vary_shader.insns.size(); ++k) {
                        const auto &di = vary_shader.insns[k];
                        std::fprintf(stderr, "    vary[%02zx]: %016llx %-14s.%-5s dst=%u srcs=[%u,%u,%u]\n",
                                     k * 8u, (unsigned long long)di.raw, kNterpOpMeta[di.opcode].name, kNterpOpMeta[di.opcode].variant,
                                     di.dst, di.src[0], di.src[1], di.src[2]);
                    }
                    for (size_t k = 0; k < frag_shader.insns.size(); ++k) {
                        const auto &di = frag_shader.insns[k];
                        std::fprintf(stderr, "    frag[%02zx]: %016llx %-14s.%-5s dst=%u srcs=[%u,%u,%u]\n",
                                     k * 8u, (unsigned long long)di.raw, kNterpOpMeta[di.opcode].name, kNterpOpMeta[di.opcode].variant,
                                     di.dst, di.src[0], di.src[1], di.src[2]);
                    }
                }
            }
        }

        for (uint32_t i = 0; i < vcount; ++i) {
            float xyzw[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            if (static_cast<size_t>(i) * kPosStride + 16u <= pos_buf.size()) {
                std::memcpy(xyzw, pos_buf.data() + static_cast<size_t>(i) * kPosStride, 16u);
            }
            verts[i].x = xyzw[0];
            verts[i].y = xyzw[1];
            verts[i].z = xyzw[2];
            verts[i].inv_w = (xyzw[3] != 0.0f) ? xyzw[3] : 1.0f;
            for (size_t ps_off : {16u, 64u}) {
                if (static_cast<size_t>(i) * kPosStride + ps_off + 2u <= pos_buf.size()) {
                    uint16_t ps_f16 = 0;
                    std::memcpy(&ps_f16, pos_buf.data() + static_cast<size_t>(i) * kPosStride + ps_off, 2u);
                    if (ps_f16 != 0u) {
                        float ps = nterp_f16_to_f32(ps_f16);
                        if (std::isfinite(ps) && ps > 0.0f) { verts[i].point_size = ps; break; }
                    }
                }
            }
            if (debug_log >= 3 && i == 0 && !has_vary) {
                for (size_t k = 0; k < frag_shader.insns.size(); ++k) {
                    const auto &di = frag_shader.insns[k];
                    std::fprintf(stderr, "    frag[%02zx]: %016llx %-14s.%-5s dst=%u srcs=[%u,%u,%u]\n",
                                 k * 8u, (unsigned long long)di.raw, kNterpOpMeta[di.opcode].name, kNterpOpMeta[di.opcode].variant,
                                 di.dst, di.src[0], di.src[1], di.src[2]);
                }
            }
            if (debug_log >= 2 && i < 6u) {
                std::fprintf(stderr, "  [gfx_vtx %u] pos=(%.2f, %.2f, %.4f, inv_w=%.4f)\n",
                             i, verts[i].x, verts[i].y, verts[i].z, verts[i].inv_w);
            }
        }

        std::vector<uint8_t> *vb_ptr = has_vary ? &vary_buf : nullptr;
        uint32_t vb_stride = has_vary ? kVaryStride : 0u;

        if (draw_mode == 1u) { /* Points */
            bool any_large_pt = false;
            for (uint32_t i = 0; i < vcount; ++i) {
                if (verts[i].point_size > 1.0f) { any_large_pt = true; break; }
            }
            if (vcount >= 512u && !debug_log && !any_large_pt) {
                /* Partition points by integer row parity so the two threads touch
                 * strictly disjoint framebuffer rows with zero pixel-write races. */
                uint64_t occ_even = 0u, occ_odd = 0u;
                std::thread t_odd([&]() {
                    NterpVulkendAdapter worker_adapter;
                    for (uint32_t i = 0; i < vcount; ++i) {
                        int32_t py = static_cast<int32_t>(std::floor(verts[i].y));
                        if ((py & 1) != 0) {
                            rasterize_point_live(worker_adapter, frag_dctx, frag_shader, draw, verts[i], i,
                                                 vb_ptr, vb_stride, fb, occ_odd);
                        }
                    }
                });
                for (uint32_t i = 0; i < vcount; ++i) {
                    int32_t py = static_cast<int32_t>(std::floor(verts[i].y));
                    if ((py & 1) == 0) {
                        rasterize_point_live(adapter, frag_dctx, frag_shader, draw, verts[i], i,
                                             vb_ptr, vb_stride, fb, occ_even);
                    }
                }
                t_odd.join();
                occlusion_passed += occ_even + occ_odd;
            } else {
                for (uint32_t i = 0; i < vcount; ++i) {
                    rasterize_point_live(adapter, frag_dctx, frag_shader, draw, verts[i], i,
                                         vb_ptr, vb_stride, fb, occlusion_passed);
                }
            }
        } else if (draw_mode == 2u) { /* Lines */
            for (uint32_t i = 0; i + 1u < vcount; i += 2u) {
                rasterize_line_live(adapter, frag_dctx, frag_shader, draw, verts[i], verts[i + 1u],
                                    i, i + 1u, vb_ptr, vb_stride, fb, occlusion_passed);
            }
        } else if (draw_mode == 4u || draw_mode == 6u) { /* LineStrip / LineLoop */
            for (uint32_t i = 0; i + 1u < vcount; ++i) {
                rasterize_line_live(adapter, frag_dctx, frag_shader, draw, verts[i], verts[i + 1u],
                                    i, i + 1u, vb_ptr, vb_stride, fb, occlusion_passed);
            }
            if (draw_mode == 6u && vcount >= 2u) {
                rasterize_line_live(adapter, frag_dctx, frag_shader, draw, verts[vcount - 1u], verts[0],
                                    vcount - 1u, 0u, vb_ptr, vb_stride, fb, occlusion_passed);
            }
        } else if (draw_mode == 10u) { /* TriangleStrip */
            for (uint32_t i = 0; i + 2u < vcount; ++i) {
                uint32_t i0 = i, i1 = (i & 1u) ? (i + 2u) : (i + 1u), i2 = (i & 1u) ? (i + 1u) : (i + 2u);
                uint32_t tv[3] = {i0, i1, i2};
                rasterize_triangle_live(adapter, frag_dctx, frag_shader, draw,
                                        verts[i0], verts[i1], verts[i2], tv,
                                        vb_ptr, vb_stride, fb, occlusion_passed);
            }
        } else if (draw_mode == 12u) { /* TriangleFan */
            for (uint32_t i = 1u; i + 1u < vcount; ++i) {
                uint32_t tv[3] = {0u, i, i + 1u};
                rasterize_triangle_live(adapter, frag_dctx, frag_shader, draw,
                                        verts[0], verts[i], verts[i + 1u], tv,
                                        vb_ptr, vb_stride, fb, occlusion_passed);
            }
        } else { /* Triangles (8) */
            for (uint32_t i = 0; i + 2u < vcount; i += 3u) {
                uint32_t tv[3] = {i, i + 1u, i + 2u};
                rasterize_triangle_live(adapter, frag_dctx, frag_shader, draw,
                                        verts[i], verts[i + 1u], verts[i + 2u], tv,
                                        vb_ptr, vb_stride, fb, occlusion_passed);
            }
        }
    }

    uint32_t occ_mode = (draw.dcd_flags0 >> 14) & 3u;
    if (occ_mode != 0u && draw.occlusion_va != 0u) {
        uint64_t cur = 0;
        vulkend_mem_read(mem, as_nr, draw.occlusion_va, &cur, sizeof(cur), VULKEND_ACCESS_READ);
        cur += (occ_mode == 1u) ? (occlusion_passed > 0u ? 1ULL : 0ULL) : occlusion_passed;
        vulkend_mem_write(mem, as_nr, draw.occlusion_va, &cur, sizeof(cur));
    }

    if (debug_log >= 2) {
        NterpVec4 mid = (fb.rt_count > 0 && fb.width > 128 && fb.height > 128) ? fb.color[0][100 * fb.width + 128] : NterpVec4{};
        NterpVec4 bg = (fb.rt_count > 0 && !fb.color[0].empty()) ? fb.color[0][0] : NterpVec4{};
        std::fprintf(stderr, "[nterp_csf_gfx] zs_fmt=%u dcd0=0x%x zs_upd=%u ds=(t=%d w=%d fn=%u) z_samp=(%.3f,%.3f,%.3f) b0_raw=(0x%08x,0x%08x,0x%08x,0x%08x)\n", fb.zs_fmt,
                     draw.dcd_flags0, (draw.dcd_flags0 >> 4) & 3u,
                     draw.ds.depth_test ? 1 : 0, draw.ds.depth_write ? 1 : 0, draw.ds.depth_func,
                     fb.depth.empty() ? -1.0f : fb.depth[0],
                     fb.depth.size() > 512 ? fb.depth[512] : -1.0f,
                     fb.depth.empty() ? -1.0f : fb.depth.back(),
                     draw.blends[0].raw[0], draw.blends[0].raw[1], draw.blends[0].raw[2], draw.blends[0].raw[3]);
        std::fprintf(stderr, "[nterp_csf_gfx] mid=(%.2f,%.2f,%.2f,%.2f) bg=(%.2f,%.2f,%.2f,%.2f) blend0=(mode=%u wm=0x%x) rt0=(wb=%u blk=%u swz=0x%x int=%u raw=%d)\n",
                     mid.x, mid.y, mid.z, mid.w, bg.x, bg.y, bg.z, bg.w,
                     draw.blends[0].mode, draw.blends[0].write_mask,
                     fb.rts[0].wb_fmt, fb.rts[0].blk_fmt, fb.rts[0].swizzle, fb.rts[0].int_fmt, fb.rts[0].is_raw ? 1 : 0);
        std::fprintf(stderr, "[nterp_csf_gfx] DRAW mode=%u v=%u i=%u passed=%llu pos=0x%llx frag=0x%llx\n",
                     draw_mode, vcount, icount, static_cast<unsigned long long>(occlusion_passed),
                     static_cast<unsigned long long>(draw.pos_shader_va),
                     static_cast<unsigned long long>(draw.frag_shader_va));
    }
    return true;
}

} // namespace

bool nterp_csf_gfx_queue_idvs(const struct csffw_emu_state *st,
                              const MaliCsfGpuRunInfo *info,
                              const struct valhall_decoded_dispatch *dec,
                              struct vulkend_mem *mem,
                              int debug_log) noexcept {
    if (!st || !info || !mem) return false;
    uint64_t tiler_va = reg64(st, 40u) & 0x0000FFFFFFFFFFFFULL;
    if (tiler_va == 0) return false;

    QueuedGfxDraw draw{};
    draw.is_fullscreen = false;
    draw.tiler_va = tiler_va;

    const bool vary_srt_sel = ((info->insn >> 35) & 1u) != 0;
    const bool vary_fau_sel = ((info->insn >> 36) & 1u) != 0;
    const bool vary_tsd_sel = ((info->insn >> 37) & 1u) != 0;
    const bool frag_srt_sel = ((info->insn >> 38) & 1u) != 0;
    const bool frag_tsd_sel = ((info->insn >> 39) & 1u) != 0;

    draw.pos_shader_va = (dec && dec->shader_va) ? dec->shader_va : read_spd_shader_va(mem, reg64(st, 16u));
    draw.vary_shader_va = (dec && dec->vary_shader_va) ? dec->vary_shader_va : read_spd_shader_va(mem, reg64(st, 18u));
    draw.frag_shader_va = (dec && dec->frag_shader_va) ? dec->frag_shader_va : read_spd_shader_va(mem, reg64(st, 20u));

    scan_gfx_shader(mem, draw.pos_shader_va, draw.pos_code);
    if (draw.vary_shader_va != 0) scan_gfx_shader(mem, draw.vary_shader_va, draw.vary_code);
    scan_gfx_shader(mem, draw.frag_shader_va, draw.frag_code);

    draw.pos_srt_va = reg64(st, 0u) & ~0x3FULL;
    draw.vary_srt_va = reg64(st, vary_srt_sel ? 2u : 0u) & ~0x3FULL;
    draw.frag_srt_va = reg64(st, frag_srt_sel ? 4u : 0u) & ~0x3FULL;

    read_fau_words(mem, reg64(st, 8u), draw.pos_fau, &draw.pos_fau_cnt);
    read_fau_words(mem, reg64(st, vary_fau_sel ? 10u : 8u), draw.vary_fau, &draw.vary_fau_cnt);
    read_fau_words(mem, reg64(st, 12u), draw.frag_fau, &draw.frag_fau_cnt);

    read_tsd_ptrs(mem, reg64(st, 24u), &draw.pos_tls, &draw.pos_wls);
    read_tsd_ptrs(mem, reg64(st, vary_tsd_sel ? 26u : 24u), &draw.vary_tls, &draw.vary_wls);
    read_tsd_ptrs(mem, reg64(st, frag_tsd_sel ? 28u : 24u), &draw.frag_tls, &draw.frag_wls);

    draw.first_vertex = st->cshwif_regs[32];
    draw.vertex_count = st->cshwif_regs[33];
    draw.instance_count = st->cshwif_regs[34];
    draw.first_index = st->cshwif_regs[35];
    draw.base_instance = st->cshwif_regs[37];
    draw.base_vertex = static_cast<int32_t>(st->cshwif_regs[36]);
    draw.index_array_size = st->cshwif_regs[39];
    draw.index_array_va = reg64(st, 54u) & 0x0000FFFFFFFFFFFFULL;

    draw.scissor_min_x = st->cshwif_regs[42] & 0xFFFFu;
    draw.scissor_min_y = (st->cshwif_regs[42] >> 16) & 0xFFFFu;
    draw.scissor_max_x = st->cshwif_regs[43] & 0xFFFFu;
    draw.scissor_max_y = (st->cshwif_regs[43] >> 16) & 0xFFFFu;
    draw.min_z = u32_to_f32(st->cshwif_regs[44]);
    draw.max_z = u32_to_f32(st->cshwif_regs[45]);
    draw.occlusion_va = reg64(st, 46u) & 0x0000FFFFFFFFFFFFULL;
    draw.prim_flags = st->cshwif_regs[56];
    draw.dcd_flags0 = st->cshwif_regs[57];
    draw.dcd_flags1 = st->cshwif_regs[58];

    parse_blend_and_ds(mem, st, draw);

    uint32_t flags_ovr = static_cast<uint32_t>(info->insn & 0xFFFFFFFFu);
    if (flags_ovr != 0u) draw.prim_flags |= flags_ovr;
    if (debug_log >= 3) {
        std::fprintf(stderr, "[nterp_csf_gfx] r38:39=0x%llx r48:49=0x%llx r50:51=0x%llx r52:53=0x%llx r54:55=0x%llx r59=0x%x\n",
                     (unsigned long long)reg64(st, 38u), (unsigned long long)reg64(st, 48u),
                     (unsigned long long)reg64(st, 50u), (unsigned long long)reg64(st, 52u),
                     (unsigned long long)reg64(st, 54u), st->cshwif_regs[59]);
    }
    if (debug_log >= 3) {
        std::fprintf(stderr, "[nterp_csf_gfx] frag_srt=0x%llx (sel=%d r0=0x%llx r4=0x%llx) frag_fau_raw=0x%llx cnt=%u u0..u3=(0x%x,0x%x,0x%x,0x%x)\n",
                     (unsigned long long)draw.frag_srt_va, frag_srt_sel ? 1 : 0,
                     (unsigned long long)reg64(st, 0u), (unsigned long long)reg64(st, 4u),
                     (unsigned long long)reg64(st, 12u), draw.frag_fau_cnt,
                     draw.frag_fau_cnt > 0 ? draw.frag_fau[0] : 0u,
                     draw.frag_fau_cnt > 1 ? draw.frag_fau[1] : 0u,
                     draw.frag_fau_cnt > 2 ? draw.frag_fau[2] : 0u,
                     draw.frag_fau_cnt > 3 ? draw.frag_fau[3] : 0u);
    }
    if (debug_log >= 2) {
        std::fprintf(stderr, "[nterp_csf_gfx] scissor=(%u,%u,%u,%u) z_range=(%.4f,%.4f) occ_va=0x%llx\n",
                     draw.scissor_min_x, draw.scissor_min_y, draw.scissor_max_x, draw.scissor_max_y,
                     draw.min_z, draw.max_z, static_cast<unsigned long long>(draw.occlusion_va));
        std::fprintf(stderr, "[nterp_csf_gfx] insn=0x%llx r32..r37=(%u,%u,%u,%d,%u,%u) r56=0x%x ovr=0x%x idx_va=0x%llx\n",
                     static_cast<unsigned long long>(info->insn),
                     st->cshwif_regs[32], st->cshwif_regs[33], st->cshwif_regs[34],
                     static_cast<int32_t>(st->cshwif_regs[35]), st->cshwif_regs[36], st->cshwif_regs[37],
                     st->cshwif_regs[56], flags_ovr, static_cast<unsigned long long>(draw.index_array_va));
        std::fprintf(stderr, "[nterp_csf_gfx] QUEUE_IDVS tiler=0x%llx v=%u i=%u pos=0x%llx(%zu) vary=0x%llx(%zu) frag=0x%llx(%zu)\n",
                     static_cast<unsigned long long>(tiler_va), draw.vertex_count, draw.instance_count,
                     static_cast<unsigned long long>(draw.pos_shader_va), draw.pos_code.size() / 8u,
                     static_cast<unsigned long long>(draw.vary_shader_va), draw.vary_code.size() / 8u,
                     static_cast<unsigned long long>(draw.frag_shader_va), draw.frag_code.size() / 8u);
    }

    std::lock_guard<std::mutex> lk(g_gfx_queue_mu);
    g_gfx_queues[tiler_va].push_back(std::move(draw));
    return true;
}

bool nterp_csf_gfx_queue_fullscreen(const struct csffw_emu_state *st,
                                    const MaliCsfGpuRunInfo *info,
                                    const struct valhall_decoded_dispatch *dec,
                                    struct vulkend_mem *mem,
                                    int debug_log) noexcept {
    if (!st || !info || !mem) return false;
    uint64_t tiler_va = reg64(st, 40u) & 0x0000FFFFFFFFFFFFULL;
    if (tiler_va == 0) return false;

    QueuedGfxDraw draw{};
    draw.is_fullscreen = true;
    draw.tiler_va = tiler_va;
    draw.frag_shader_va = (dec && dec->frag_shader_va) ? dec->frag_shader_va : read_spd_shader_va(mem, reg64(st, 20u));
    scan_gfx_shader(mem, draw.frag_shader_va, draw.frag_code);
    draw.frag_srt_va = reg64(st, 4u) & ~0x3FULL;
    if (draw.frag_srt_va == 0) draw.frag_srt_va = reg64(st, 0u) & ~0x3FULL;
    read_fau_words(mem, reg64(st, 12u), draw.frag_fau, &draw.frag_fau_cnt);
    read_tsd_ptrs(mem, reg64(st, 28u) ? reg64(st, 28u) : reg64(st, 24u), &draw.frag_tls, &draw.frag_wls);

    draw.scissor_min_x = st->cshwif_regs[42] & 0xFFFFu;
    draw.scissor_min_y = (st->cshwif_regs[42] >> 16) & 0xFFFFu;
    draw.scissor_max_x = st->cshwif_regs[43] & 0xFFFFu;
    draw.scissor_max_y = (st->cshwif_regs[43] >> 16) & 0xFFFFu;
    draw.dcd_flags0 = st->cshwif_regs[57];
    draw.dcd_flags1 = st->cshwif_regs[58];
    /* RUN_FULLSCREEN does not use r50:r51 (Blend) or r52:r53 (Depth/Stencil);
       those registers may hold stale pointers from prior dispatches. Default to
       opaque color write with depth/stencil disabled. */

    if (debug_log >= 2) {
        std::fprintf(stderr, "[nterp_csf_gfx] QUEUE_FULLSCREEN tiler=0x%llx frag=0x%llx(%zu) box=(%u..%u,%u..%u)\n",
                     static_cast<unsigned long long>(tiler_va),
                     static_cast<unsigned long long>(draw.frag_shader_va), draw.frag_code.size() / 8u,
                     draw.scissor_min_x, draw.scissor_max_x, draw.scissor_min_y, draw.scissor_max_y);
    }

    std::lock_guard<std::mutex> lk(g_gfx_queue_mu);
    g_gfx_queues[tiler_va].push_back(std::move(draw));
    return true;
}


static uint32_t zs_format_bpp(uint32_t zs_fmt) noexcept {
    switch (zs_fmt) {
        case 1u: return 2u; /* D16 */
        case 2u: return 3u; /* D24 */
        case 4u: return 4u; /* D24X8 */
        case 5u: return 4u; /* D24S8 */
        case 14u: return 4u; /* D32 */
        default: return 0u;
    }
}

static void pack_zs_pixel(float z, uint8_t s, uint32_t zs_fmt, uint8_t out[4]) noexcept {
    std::memset(out, 0, 4u);
    switch (zs_fmt) {
        case 1u: { /* D16 */
            uint16_t v = static_cast<uint16_t>(std::lround(clamp01(z) * 65535.0f));
            std::memcpy(out, &v, 2u);
            break;
        }
        case 2u: { /* D24 */
            uint32_t v = static_cast<uint32_t>(std::lround(clamp01(z) * 16777215.0f)) & 0xFFFFFFu;
            out[0] = static_cast<uint8_t>(v & 0xFFu);
            out[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            out[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            break;
        }
        case 4u: { /* D24X8 */
            uint32_t v = static_cast<uint32_t>(std::lround(clamp01(z) * 16777215.0f)) & 0xFFFFFFu;
            std::memcpy(out, &v, 4u);
            break;
        }
        case 5u: { /* D24S8 */
            uint32_t v = (static_cast<uint32_t>(std::lround(clamp01(z) * 16777215.0f)) & 0xFFFFFFu) |
                         (static_cast<uint32_t>(s) << 24);
            std::memcpy(out, &v, 4u);
            break;
        }
        case 14u: { /* D32 */
            std::memcpy(out, &z, 4u);
            break;
        }
        default: break;
    }
}

static void unpack_zs_pixel(const uint8_t *in, uint32_t zs_fmt, float &z, uint8_t &s) noexcept {
    switch (zs_fmt) {
        case 1u: { /* D16 */
            uint16_t v = 0;
            std::memcpy(&v, in, 2u);
            z = static_cast<float>(v) / 65535.0f;
            break;
        }
        case 2u: { /* D24 */
            uint32_t v = static_cast<uint32_t>(in[0]) | (static_cast<uint32_t>(in[1]) << 8) |
                         (static_cast<uint32_t>(in[2]) << 16);
            z = static_cast<float>(v) / 16777215.0f;
            break;
        }
        case 4u: { /* D24X8 */
            uint32_t v = 0;
            std::memcpy(&v, in, 4u);
            z = static_cast<float>(v & 0xFFFFFFu) / 16777215.0f;
            break;
        }
        case 5u: { /* D24S8 */
            uint32_t v = 0;
            std::memcpy(&v, in, 4u);
            z = static_cast<float>(v & 0xFFFFFFu) / 16777215.0f;
            s = static_cast<uint8_t>((v >> 24) & 0xFFu);
            break;
        }
        case 14u: { /* D32 */
            std::memcpy(&z, in, 4u);
            break;
        }
        default: break;
    }
}

bool nterp_csf_gfx_exec_fragment(struct vulkend_mem *mem,
                                 uint32_t as_nr,
                                 uint64_t fbd_va,
                                 int debug_log) noexcept {
    uint64_t base_va = fbd_va & ~0x3FULL;
    if (!mem || base_va == 0) return false;

    uint32_t fbp[16] = {};
    if (!vulkend_mem_read(mem, as_nr, base_va, fbp, sizeof(fbp), VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint64_t tiler_va = ((static_cast<uint64_t>(fbp[15]) << 32) | fbp[14]) & 0x0000FFFFFFFFFFFFULL;

    std::vector<QueuedGfxDraw> draws;
    {
        std::lock_guard<std::mutex> lk(g_gfx_queue_mu);
        auto it = g_gfx_queues.find(tiler_va);
        if (it != g_gfx_queues.end()) {
            draws = std::move(it->second);
            g_gfx_queues.erase(it);
        }
    }

    /* Handle both clear-only passes (draws.empty()) and draw passes directly so
       Linear, 16x16 U-interleaved, and AFBC writeback all share one path. */

    HostFb fb{};
    fb.width = (fbp[8] & 0xFFFFu) + 1u;
    fb.height = ((fbp[8] >> 16) & 0xFFFFu) + 1u;
    fb.min_x = fbp[9] & 0xFFFFu;
    fb.min_y = (fbp[9] >> 16) & 0xFFFFu;
    fb.max_x = fbp[10] & 0xFFFFu;
    fb.max_y = (fbp[10] >> 16) & 0xFFFFu;
    if (fb.max_x >= fb.width) fb.max_x = fb.width - 1u;
    if (fb.max_y >= fb.height) fb.max_y = fb.height - 1u;
    if (fb.min_x > fb.max_x || fb.min_y > fb.max_y || fb.width > 4096u || fb.height > 4096u) {
        return vulkend_exec_csf_fragment_pass(mem, as_nr, fbd_va);
    }

    fb.layer_index = (fbp[0] >> 24) & 0xFFu;
    fb.sample_count = 1u << (fbp[11] & 7u);
    fb.rt_count = std::min<uint32_t>(((fbp[11] >> 19) & 0xFu) + 1u, 8u);
    bool has_zs_ext = ((fbp[12] >> 21) & 1u) != 0;
    uint8_t s_clear = static_cast<uint8_t>(fbp[12] & 0xFFu);
    float z_clear = u32_to_f32(fbp[13]);
    uint64_t rt_base_va = base_va + 128ULL + (has_zs_ext ? 64ULL : 0ULL);

    const size_t npix = static_cast<size_t>(fb.width) * fb.height;
    fb.depth.assign(npix, z_clear);
    fb.stencil.assign(npix, s_clear);

    bool z_write_en = ((fbp[12] >> 18) & 1u) != 0;
    bool z_preload_en = ((fbp[12] >> 19) & 1u) != 0;
    bool s_write_en = ((fbp[12] >> 8) & 1u) != 0;
    bool s_preload_en = ((fbp[12] >> 9) & 1u) != 0;
    uint32_t zs_fmt = 0u, zs_blk_fmt = 0u, zs_row_stride = 0u, zs_afbc_body_off = 0u;
    uint64_t zs_va = 0u;
    if (has_zs_ext) {
        uint32_t zse[16] = {};
        if (vulkend_mem_read(mem, as_nr, base_va + 128ULL, zse, sizeof(zse), VULKEND_ACCESS_READ).ok) {
            zs_fmt = zse[0] & 0xFu;
            fb.zs_fmt = zs_fmt;
            zs_blk_fmt = (zse[0] >> 4) & 0xFu;
            zs_va = (static_cast<uint64_t>(zse[9]) << 32) | zse[8];
            zs_row_stride = zse[10];
            zs_afbc_body_off = zse[11];
        }
    }
    uint32_t zs_bpp = zs_format_bpp(zs_fmt);
    if (has_zs_ext && (z_preload_en || s_preload_en) && zs_va != 0u && zs_bpp > 0u) {
        if (zs_blk_fmt == 2u) { /* Linear */
            uint32_t rstride = zs_row_stride ? zs_row_stride : fb.width * zs_bpp;
            std::vector<uint8_t> row_buf(static_cast<size_t>(fb.max_x - fb.min_x + 1u) * zs_bpp);
            for (uint32_t y = fb.min_y; y <= fb.max_y; ++y) {
                uint64_t va = zs_va + static_cast<uint64_t>(y) * rstride + static_cast<uint64_t>(fb.min_x) * zs_bpp;
                if (vulkend_mem_read(mem, as_nr, va, row_buf.data(), row_buf.size(), VULKEND_ACCESS_READ).ok) {
                    for (uint32_t x = fb.min_x; x <= fb.max_x; ++x) {
                        size_t idx = static_cast<size_t>(y) * fb.width + x;
                        float dz = fb.depth[idx];
                        uint8_t ds = fb.stencil[idx];
                        unpack_zs_pixel(row_buf.data() + static_cast<size_t>(x - fb.min_x) * zs_bpp, zs_fmt, dz, ds);
                        if (z_preload_en) fb.depth[idx] = dz;
                        if (s_preload_en && zs_fmt == 5u) fb.stencil[idx] = ds;
                    }
                }
            }
        } else if (zs_blk_fmt == 1u) { /* Tiled U-Interleaved 16x16 */
            uint32_t tile_bytes = 256u * zs_bpp;
            uint32_t tiles_x = (fb.width + 15u) / 16u;
            uint32_t tile_row_stride = zs_row_stride ? zs_row_stride : (tiles_x * tile_bytes);
            std::vector<uint8_t> tbuf(tile_bytes);
            for (uint32_t ty = fb.min_y / 16u; ty <= fb.max_y / 16u; ++ty) {
                for (uint32_t tx = fb.min_x / 16u; tx <= fb.max_x / 16u; ++tx) {
                    uint64_t tva = zs_va + static_cast<uint64_t>(ty) * tile_row_stride + static_cast<uint64_t>(tx) * tile_bytes;
                    if (!vulkend_mem_read(mem, as_nr, tva, tbuf.data(), tbuf.size(), VULKEND_ACCESS_READ).ok) continue;
                    for (uint32_t ly = 0; ly < 16u; ++ly) {
                        uint32_t y = ty * 16u + ly;
                        if (y < fb.min_y || y > fb.max_y) continue;
                        for (uint32_t lx = 0; lx < 16u; ++lx) {
                            uint32_t x = tx * 16u + lx;
                            if (x < fb.min_x || x > fb.max_x) continue;
                            uint32_t uidx = morton_interleave_16x16(lx, ly);
                            size_t idx = static_cast<size_t>(y) * fb.width + x;
                            float dz = fb.depth[idx];
                            uint8_t ds = fb.stencil[idx];
                            unpack_zs_pixel(tbuf.data() + static_cast<size_t>(uidx) * zs_bpp, zs_fmt, dz, ds);
                            if (z_preload_en) fb.depth[idx] = dz;
                            if (s_preload_en && zs_fmt == 5u) fb.stencil[idx] = ds;
                        }
                    }
                }
            }
        }
    }

    for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
        uint32_t rtd[16] = {};
        if (!vulkend_mem_read(mem, as_nr, rt_base_va + rt * 64ULL, rtd, sizeof(rtd), VULKEND_ACCESS_READ).ok) {
            continue;
        }
        RtDescInfo &ri = fb.rts[rt];
        ri.valid = true;
        ri.int_fmt = (rtd[0] >> 26) & 0x3Fu;
        ri.write_en = (rtd[1] & 1u) != 0;
        ri.wb_fmt = (rtd[1] >> 3) & 0x1Fu;
        ri.blk_fmt = (rtd[1] >> 8) & 0xFu;
        ri.wb_msaa = (rtd[1] >> 12) & 3u;
        ri.srgb = ((rtd[1] >> 14) & 1u) != 0;
        ri.swizzle = (rtd[1] >> 16) & 0xFFFu;
        ri.clean_write = ((rtd[1] >> 31) & 1u) != 0;
        ri.afbc_ytr = (rtd[2] & 1u) != 0;
        ri.afbc_split = ((rtd[2] >> 1) & 1u) != 0;
        ri.afbc_wide = ((rtd[2] >> 2) & 1u) != 0;
        ri.dst_va = (static_cast<uint64_t>(rtd[9]) << 32) | rtd[8];
        ri.bpp = color_format_bpp(ri.wb_fmt);
        const uint32_t raw_rstride = rtd[10] & 0x07FFFFFFu;
        ri.row_stride = raw_rstride ? raw_rstride : (fb.width * ri.bpp);
        ri.surface_stride = rtd[11];
        ri.afbc_body_offset = rtd[11];
        ri.is_raw = (ri.int_fmt == 0u || ri.int_fmt >= 32u || ri.wb_fmt <= 7u);
        for (int k = 0; k < 4; ++k) ri.clr[k] = rtd[12 + k];
        ri.clear_rgba = decode_rtd_clear_rgba(ri.int_fmt, ri.clr);

        fb.color[rt].assign(npix, ri.clear_rgba);
        if (fb.sample_count > 1u && fb.sample_count <= 16u && !ri.is_raw) {
            fb.msaa_color[rt].assign(npix * fb.sample_count, ri.clear_rgba);
        }
        if (ri.is_raw) {
            fb.raw_color[rt].resize(npix * 4u);
            for (size_t p = 0; p < npix; ++p) {
                std::memcpy(&fb.raw_color[rt][p * 4u], ri.clr, 16u);
            }
        }

        /* When LOAD_OP_LOAD is used (clean_write == false), load existing surface contents. */
        if (!ri.clean_write && ri.dst_va != 0 && (ri.blk_fmt == 1u || ri.blk_fmt == 2u)) {
            for (uint32_t y = fb.min_y; y <= fb.max_y; ++y) {
                for (uint32_t x = fb.min_x; x <= fb.max_x; ++x) {
                    uint64_t va = 0;
                    if (ri.blk_fmt == 2u) {
                        va = ri.dst_va + static_cast<uint64_t>(y) * ri.row_stride + static_cast<uint64_t>(x) * ri.bpp;
                    } else {
                        uint32_t tx = x >> 4, ty = y >> 4;
                        va = ri.dst_va + static_cast<uint64_t>(ty) * ri.row_stride +
                             static_cast<uint64_t>(tx) * (256u * ri.bpp) +
                             static_cast<uint64_t>(morton_interleave_16x16(x & 15u, y & 15u)) * ri.bpp;
                    }
                    uint8_t px[16] = {};
                    if (vulkend_mem_read(mem, as_nr, va, px, ri.bpp, VULKEND_ACCESS_READ).ok) {
                        size_t idx = static_cast<size_t>(y) * fb.width + x;
                        if (ri.is_raw) {
                            std::memcpy(&fb.raw_color[rt][idx * 4u], px, std::min<uint32_t>(ri.bpp, 16u));
                        } else {
                            fb.color[rt][idx] = unpack_wb_to_rgba(px, ri.wb_fmt, ri.swizzle, ri.srgb);
                        }
                    }
                }
            }
        } else if (ri.dst_va != 0 && (ri.blk_fmt == 12u || ri.blk_fmt == 13u) &&
                   ri.bpp >= 1u && ri.bpp <= 4u &&
                   (!ri.clean_write || fb.min_x > 0u || fb.min_y > 0u ||
                    fb.max_x + 1u < fb.width || fb.max_y + 1u < fb.height)) {
            vulkend_afbc_desc_t desc{};
            desc.width = fb.width;
            desc.height = fb.height;
            desc.bpp = ri.bpp;
            desc.sb_size = ri.afbc_wide ? VULKEND_AFBC_SB_32X8 : VULKEND_AFBC_SB_16X16;
            desc.ytr = ri.afbc_ytr;
            desc.split_block = ri.afbc_split;
            desc.tiled_headers = (ri.blk_fmt == 13u);
            size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
            if (vulkend_afbc_calc_layout(&desc, &hdr_bytes, &body_off, &total_bytes) == VULKEND_FAULT_NONE &&
                total_bytes <= (64u << 20)) {
                std::vector<uint8_t> afbc_buf(total_bytes, 0);
                if (vulkend_mem_read(mem, as_nr, ri.dst_va, afbc_buf.data(), hdr_bytes, VULKEND_ACCESS_READ).ok) {
                    size_t src_body_off = (ri.afbc_body_offset != 0u) ? ri.afbc_body_offset : body_off;
                    vulkend_mem_read(mem, as_nr, ri.dst_va + src_body_off,
                                     afbc_buf.data() + body_off, total_bytes - body_off, VULKEND_ACCESS_READ);
                    if (src_body_off != body_off) {
                        int64_t delta = static_cast<int64_t>(body_off) - static_cast<int64_t>(src_body_off);
                        for (size_t off = 0; off < hdr_bytes; off += 16u) {
                            uint32_t poff = 0;
                            std::memcpy(&poff, afbc_buf.data() + off, 4u);
                            if (poff != 0u && poff != 0xFFFFFFFFu) {
                                uint32_t adj = static_cast<uint32_t>(static_cast<int64_t>(poff) + delta);
                                std::memcpy(afbc_buf.data() + off, &adj, 4u);
                            }
                        }
                    }
                    std::vector<uint8_t> lin(static_cast<size_t>(fb.width) * fb.height * ri.bpp, 0);
                    if (vulkend_afbc_decode(&desc, afbc_buf.data(), afbc_buf.size(),
                                            lin.data(), fb.width * ri.bpp) == VULKEND_FAULT_NONE) {
                        for (uint32_t y = 0u; y < fb.height; ++y) {
                            for (uint32_t x = 0u; x < fb.width; ++x) {
                                const bool in_bbox = (x >= fb.min_x && x <= fb.max_x &&
                                                      y >= fb.min_y && y <= fb.max_y);
                                if (ri.clean_write && in_bbox) continue;
                                size_t idx = static_cast<size_t>(y) * fb.width + x;
                                const uint8_t *px = lin.data() + idx * ri.bpp;
                                if (ri.is_raw) {
                                    std::memcpy(&fb.raw_color[rt][idx * 4u], px, ri.bpp);
                                } else {
                                    fb.color[rt][idx] = unpack_wb_to_rgba(px, ri.wb_fmt, ri.swizzle, ri.srgb);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (debug_log >= 4 && draws.empty()) {
        uint32_t fbp2[16] = {};
        vulkend_mem_read(mem, as_nr, base_va + 64ULL, fbp2, sizeof(fbp2), VULKEND_ACCESS_READ);
        std::fprintf(stderr, "[nterp_csf_gfx] FBD_EMPTY_DRAWS fbd=0x%llx tiler=0x%llx rt_cnt=%u wh=(%u,%u) fbp0..7=(%08x %08x %08x %08x %08x %08x %08x %08x) fbp11=0x%08x pre=(%08x %08x %08x %08x)\n",
                     static_cast<unsigned long long>(base_va), static_cast<unsigned long long>(tiler_va),
                     fb.rt_count, fb.width, fb.height,
                     fbp[0], fbp[1], fbp[2], fbp[3], fbp[4], fbp[5], fbp[6], fbp[7], fbp[11],
                     fbp2[0], fbp2[1], fbp2[2], fbp2[3]);
        for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
            uint32_t rtd[16] = {};
            vulkend_mem_read(mem, as_nr, rt_base_va + rt * 64ULL, rtd, sizeof(rtd), VULKEND_ACCESS_READ);
            std::fprintf(stderr, "  rtd[%u]: %08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x\n",
                         rt, rtd[0], rtd[1], rtd[2], rtd[3], rtd[4], rtd[5], rtd[6], rtd[7],
                         rtd[8], rtd[9], rtd[10], rtd[11]);
        }
    }
    auto run_frame_shader_dcd = [&](uint64_t dcd_va) {
        uint32_t d[32] = {};
        if (!vulkend_mem_read(mem, as_nr, dcd_va, d, sizeof(d), VULKEND_ACCESS_READ).ok) return;
        uint64_t spd_va = ((static_cast<uint64_t>(d[27]) << 32) | d[26]) & 0x0000FFFFFFFFFFFFULL;
        if (spd_va == 0) return;
        QueuedGfxDraw fd{};
        fd.is_fullscreen = true;
        fd.frag_shader_va = read_spd_shader_va(mem, spd_va);
        if (fd.frag_shader_va == 0) return;
        scan_gfx_shader(mem, fd.frag_shader_va, fd.frag_code);
        if (fd.frag_code.empty()) return;
        fd.frag_srt_va = (((static_cast<uint64_t>(d[25]) << 32) | d[24]) & 0x0000FFFFFFFFFFFFULL) & ~0x3FULL;
        uint64_t raw_fau = (static_cast<uint64_t>(d[31]) << 32) | d[30];
        read_fau_words(mem, raw_fau, fd.frag_fau, &fd.frag_fau_cnt);
        uint64_t tsd_va = ((static_cast<uint64_t>(d[29]) << 32) | d[28]) & 0x0000FFFFFFFFFFFFULL;
        read_tsd_ptrs(mem, tsd_va, &fd.frag_tls, &fd.frag_wls);
        fd.dcd_flags0 = d[0];
        fd.dcd_flags1 = d[1];
        fd.scissor_min_x = fb.min_x;
        fd.scissor_min_y = fb.min_y;
        fd.scissor_max_x = fb.max_x;
        fd.scissor_max_y = fb.max_y;
        uint64_t raw_blend = (static_cast<uint64_t>(d[13]) << 32) | d[12];
        uint64_t ds_va = (static_cast<uint64_t>(d[11]) << 32) | d[10];
        parse_blend_and_ds_raw(mem, as_nr, raw_blend, ds_va, fd);
        if (fb.sample_count > 1u && fb.sample_count <= 16u) {
            std::vector<NterpVec4> accum[8];
            for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
                accum[rt].assign(npix, NterpVec4{0.0f, 0.0f, 0.0f, 0.0f});
            }
            for (uint32_t s = 0; s < fb.sample_count; ++s) {
                fb.cur_sample_id = s;
                run_queued_draw(mem, as_nr, fd, fb, debug_log);
                for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
                    for (size_t i = 0; i < npix; ++i) {
                        accum[rt][i].x += fb.color[rt][i].x;
                        accum[rt][i].y += fb.color[rt][i].y;
                        accum[rt][i].z += fb.color[rt][i].z;
                        accum[rt][i].w += fb.color[rt][i].w;
                    }
                }
            }
            fb.cur_sample_id = 0u;
            const float inv_n = 1.0f / static_cast<float>(fb.sample_count);
            for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
                for (size_t i = 0; i < npix; ++i) {
                    fb.color[rt][i].x = accum[rt][i].x * inv_n;
                    fb.color[rt][i].y = accum[rt][i].y * inv_n;
                    fb.color[rt][i].z = accum[rt][i].z * inv_n;
                    fb.color[rt][i].w = accum[rt][i].w * inv_n;
                }
            }
        } else {
            run_queued_draw(mem, as_nr, fd, fb, debug_log);
        }
    };

    const uint64_t frame_dcds_va = ((static_cast<uint64_t>(fbp[7]) << 32) | fbp[6]) & 0x0000FFFFFFFFFFFFULL;
    const uint32_t pre0_mode = fbp[0] & 7u;
    const uint32_t pre1_mode = (fbp[0] >> 3) & 7u;
    const uint32_t post_mode = (fbp[0] >> 6) & 7u;
    if (frame_dcds_va != 0) {
        if (pre0_mode != 0u) run_frame_shader_dcd(frame_dcds_va + 0ULL);
        if (pre1_mode != 0u) run_frame_shader_dcd(frame_dcds_va + 128ULL);
    }

    for (const auto &d : draws) {
        run_queued_draw(mem, as_nr, d, fb, debug_log);
    }

    if (frame_dcds_va != 0 && post_mode != 0u) {
        run_frame_shader_dcd(frame_dcds_va + 256ULL);
    }

    /* Write back all active RTs (Linear and 16x16 U-Interleaved). */
    for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
        const RtDescInfo &ri = fb.rts[rt];
        if (!ri.valid || !ri.write_en || ri.dst_va == 0 ||
            (ri.blk_fmt != 1u && ri.blk_fmt != 2u && ri.blk_fmt != 12u && ri.blk_fmt != 13u)) {
            continue;
        }
        if (ri.blk_fmt == 12u || ri.blk_fmt == 13u) {
            if (debug_log >= 2) {
                std::fprintf(stderr, "[nterp_csf_gfx] AFBC_WB blk=%u bpp=%u ytr=%d split=%d wide=%d dst=0x%llx stride=%u body_off=%u\n",
                             ri.blk_fmt, ri.bpp, ri.afbc_ytr ? 1 : 0, ri.afbc_split ? 1 : 0, ri.afbc_wide ? 1 : 0,
                             static_cast<unsigned long long>(ri.dst_va), ri.row_stride, ri.afbc_body_offset);
            }
            if (ri.bpp >= 1u && ri.bpp <= 4u) {
                std::vector<uint8_t> lin(static_cast<size_t>(fb.width) * fb.height * ri.bpp, 0);
                for (uint32_t y = 0; y < fb.height; ++y) {
                    for (uint32_t x = 0; x < fb.width; ++x) {
                        size_t idx = static_cast<size_t>(y) * fb.width + x;
                        uint8_t px[16] = {};
                        const uint32_t *rawp = ri.is_raw ? &fb.raw_color[rt][idx * 4u] : ri.clr;
                        pack_rgba_to_wb(fb.color[rt][idx], rawp, ri.is_raw, ri.wb_fmt, ri.swizzle, ri.srgb, px, ri.bpp);
                        std::memcpy(lin.data() + idx * ri.bpp, px, ri.bpp);
                    }
                }
                vulkend_afbc_desc_t desc{};
                desc.width = fb.width;
                desc.height = fb.height;
                desc.bpp = ri.bpp;
                desc.sb_size = ri.afbc_wide ? VULKEND_AFBC_SB_32X8 : VULKEND_AFBC_SB_16X16;
                desc.ytr = ri.afbc_ytr;
                desc.split_block = ri.afbc_split;
                desc.tiled_headers = (ri.blk_fmt == 13u);
                size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
                if (vulkend_afbc_calc_layout(&desc, &hdr_bytes, &body_off, &total_bytes) == VULKEND_FAULT_NONE &&
                    total_bytes <= (64u << 20)) {
                    std::vector<uint8_t> enc(total_bytes, 0);
                    if (vulkend_afbc_encode(&desc, lin.data(), fb.width * ri.bpp, enc.data(), enc.size()) == VULKEND_FAULT_NONE) {
                        size_t dst_body_off = (ri.afbc_body_offset != 0u) ? ri.afbc_body_offset : body_off;
                        if (dst_body_off != body_off) {
                            int64_t delta = static_cast<int64_t>(dst_body_off) - static_cast<int64_t>(body_off);
                            for (size_t off = 0; off < hdr_bytes; off += 16u) {
                                uint32_t poff = 0;
                                std::memcpy(&poff, enc.data() + off, 4u);
                                if (poff != 0u && poff != 0xFFFFFFFFu) {
                                    uint32_t adj = static_cast<uint32_t>(static_cast<int64_t>(poff) + delta);
                                    std::memcpy(enc.data() + off, &adj, 4u);
                                }
                            }
                            vulkend_mem_write(mem, as_nr, ri.dst_va, enc.data(), hdr_bytes);
                            vulkend_mem_write(mem, as_nr, ri.dst_va + dst_body_off,
                                              enc.data() + body_off, total_bytes - body_off);
                        } else {
                            vulkend_mem_write(mem, as_nr, ri.dst_va, enc.data(), enc.size());
                        }
                    }
                }
            }
            continue;
        }
        const bool msaa_layered = (!fb.msaa_color[rt].empty() && fb.sample_count > 1u &&
                                   ri.wb_msaa == 3u && ri.surface_stride > 0u);
        const bool msaa_average = (!fb.msaa_color[rt].empty() && fb.sample_count > 1u &&
                                   ri.wb_msaa == 1u && !draws.empty());
        const uint32_t wb_surfaces = msaa_layered ? fb.sample_count : 1u;
        auto get_wb_color = [&](size_t idx, uint32_t surf) -> NterpVec4 {
            if (msaa_layered) return fb.msaa_color[rt][idx * fb.sample_count + surf];
            if (msaa_average) {
                NterpVec4 acc{0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t s = 0; s < fb.sample_count; ++s) {
                    const auto &c = fb.msaa_color[rt][idx * fb.sample_count + s];
                    acc.x += c.x; acc.y += c.y; acc.z += c.z; acc.w += c.w;
                }
                const float inv = 1.0f / static_cast<float>(fb.sample_count);
                return NterpVec4{acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
            }
            return fb.color[rt][idx];
        };
        for (uint32_t surf = 0; surf < wb_surfaces; ++surf) {
            const uint64_t surf_dst_va = ri.dst_va + static_cast<uint64_t>(surf) * ri.surface_stride;
            if (ri.blk_fmt == 2u) {
                std::vector<uint8_t> row_buf(static_cast<size_t>(fb.max_x - fb.min_x + 1u) * ri.bpp);
                for (uint32_t y = fb.min_y; y <= fb.max_y; ++y) {
                    for (uint32_t x = fb.min_x; x <= fb.max_x; ++x) {
                        size_t idx = static_cast<size_t>(y) * fb.width + x;
                        uint8_t px[16] = {};
                        const uint32_t *rawp = ri.is_raw ? &fb.raw_color[rt][idx * 4u] : ri.clr;
                        pack_rgba_to_wb(get_wb_color(idx, surf), rawp, ri.is_raw, ri.wb_fmt, ri.swizzle, ri.srgb, px, ri.bpp);
                        std::memcpy(row_buf.data() + static_cast<size_t>(x - fb.min_x) * ri.bpp, px, ri.bpp);
                    }
                    uint64_t va = surf_dst_va + static_cast<uint64_t>(y) * ri.row_stride + static_cast<uint64_t>(fb.min_x) * ri.bpp;
                    vulkend_mem_write(mem, as_nr, va, row_buf.data(), row_buf.size());
                }
            } else {
                uint32_t tile_bytes = 256u * ri.bpp;
                std::vector<uint8_t> tile_buf(tile_bytes);
                uint32_t tx0 = fb.min_x >> 4, tx1 = fb.max_x >> 4;
                uint32_t ty0 = fb.min_y >> 4, ty1 = fb.max_y >> 4;
                for (uint32_t ty = ty0; ty <= ty1; ++ty) {
                    for (uint32_t tx = tx0; tx <= tx1; ++tx) {
                        uint64_t tile_va = surf_dst_va + static_cast<uint64_t>(ty) * ri.row_stride +
                                           static_cast<uint64_t>(tx) * tile_bytes;
                        uint32_t x0 = tx << 4, y0 = ty << 4;
                        bool full_tile = (x0 >= fb.min_x && (x0 + 15u) <= fb.max_x &&
                                          y0 >= fb.min_y && (y0 + 15u) <= fb.max_y);
                        if (full_tile) {
                            for (uint32_t ly = 0; ly < 16u; ++ly) {
                                for (uint32_t lx = 0; lx < 16u; ++lx) {
                                    size_t idx = static_cast<size_t>(y0 + ly) * fb.width + (x0 + lx);
                                    uint8_t px[16] = {};
                                    const uint32_t *rawp = ri.is_raw ? &fb.raw_color[rt][idx * 4u] : ri.clr;
                                    pack_rgba_to_wb(get_wb_color(idx, surf), rawp, ri.is_raw, ri.wb_fmt, ri.swizzle, ri.srgb, px, ri.bpp);
                                    std::memcpy(tile_buf.data() + static_cast<size_t>(morton_interleave_16x16(lx, ly)) * ri.bpp,
                                                px, ri.bpp);
                                }
                            }
                            vulkend_mem_write(mem, as_nr, tile_va, tile_buf.data(), tile_bytes);
                        } else {
                            uint32_t ly0 = (y0 < fb.min_y) ? (fb.min_y - y0) : 0u;
                            uint32_t ly1 = (y0 + 15u > fb.max_y) ? (fb.max_y - y0) : 15u;
                            uint32_t lx0 = (x0 < fb.min_x) ? (fb.min_x - x0) : 0u;
                            uint32_t lx1 = (x0 + 15u > fb.max_x) ? (fb.max_x - x0) : 15u;
                            for (uint32_t ly = ly0; ly <= ly1; ++ly) {
                                for (uint32_t lx = lx0; lx <= lx1; ++lx) {
                                    size_t idx = static_cast<size_t>(y0 + ly) * fb.width + (x0 + lx);
                                    uint8_t px[16] = {};
                                    const uint32_t *rawp = ri.is_raw ? &fb.raw_color[rt][idx * 4u] : ri.clr;
                                    pack_rgba_to_wb(get_wb_color(idx, surf), rawp, ri.is_raw, ri.wb_fmt, ri.swizzle, ri.srgb, px, ri.bpp);
                                    uint64_t va = tile_va + static_cast<uint64_t>(morton_interleave_16x16(lx, ly)) * ri.bpp;
                                    vulkend_mem_write(mem, as_nr, va, px, ri.bpp);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /* Write back Depth/Stencil target when z_write_enable or s_write_enable is set. */
    if (has_zs_ext && (z_write_en || s_write_en) && zs_va != 0u && zs_bpp > 0u) {
        if (debug_log >= 2) {
            std::fprintf(stderr, "[nterp_csf_gfx] ZS_WB fmt=%u blk=%u bpp=%u dst=0x%llx stride=%u body_off=%u\n",
                         zs_fmt, zs_blk_fmt, zs_bpp, static_cast<unsigned long long>(zs_va), zs_row_stride, zs_afbc_body_off);
        }
        if (zs_blk_fmt == 2u) { /* Linear */
            uint32_t rstride = zs_row_stride ? zs_row_stride : fb.width * zs_bpp;
            std::vector<uint8_t> row_buf(static_cast<size_t>(fb.max_x - fb.min_x + 1u) * zs_bpp);
            for (uint32_t y = fb.min_y; y <= fb.max_y; ++y) {
                for (uint32_t x = fb.min_x; x <= fb.max_x; ++x) {
                    size_t idx = static_cast<size_t>(y) * fb.width + x;
                    uint8_t px[4] = {};
                    pack_zs_pixel(fb.depth[idx], fb.stencil[idx], zs_fmt, px);
                    std::memcpy(row_buf.data() + static_cast<size_t>(x - fb.min_x) * zs_bpp, px, zs_bpp);
                }
                uint64_t va = zs_va + static_cast<uint64_t>(y) * rstride + static_cast<uint64_t>(fb.min_x) * zs_bpp;
                vulkend_mem_write(mem, as_nr, va, row_buf.data(), row_buf.size());
            }
        } else if (zs_blk_fmt == 1u) { /* Tiled U-Interleaved 16x16 */
            uint32_t tile_bytes = 256u * zs_bpp;
            uint32_t tiles_x = (fb.width + 15u) / 16u;
            uint32_t tile_row_stride = zs_row_stride ? zs_row_stride : (tiles_x * tile_bytes);
            std::vector<uint8_t> tbuf(tile_bytes, 0);
            for (uint32_t ty = fb.min_y / 16u; ty <= fb.max_y / 16u; ++ty) {
                for (uint32_t tx = fb.min_x / 16u; tx <= fb.max_x / 16u; ++tx) {
                    std::fill(tbuf.begin(), tbuf.end(), 0);
                    for (uint32_t ly = 0; ly < 16u; ++ly) {
                        uint32_t y = ty * 16u + ly;
                        if (y < fb.min_y || y > fb.max_y) continue;
                        for (uint32_t lx = 0; lx < 16u; ++lx) {
                            uint32_t x = tx * 16u + lx;
                            if (x < fb.min_x || x > fb.max_x) continue;
                            size_t idx = static_cast<size_t>(y) * fb.width + x;
                            uint8_t px[4] = {};
                            pack_zs_pixel(fb.depth[idx], fb.stencil[idx], zs_fmt, px);
                            uint32_t uidx = morton_interleave_16x16(lx, ly);
                            std::memcpy(tbuf.data() + static_cast<size_t>(uidx) * zs_bpp, px, zs_bpp);
                        }
                    }
                    uint64_t tva = zs_va + static_cast<uint64_t>(ty) * tile_row_stride + static_cast<uint64_t>(tx) * tile_bytes;
                    vulkend_mem_write(mem, as_nr, tva, tbuf.data(), tbuf.size());
                }
            }
        } else if (zs_blk_fmt == 12u || zs_blk_fmt == 13u) { /* AFBC ZS */
            std::vector<uint8_t> lin(static_cast<size_t>(fb.width) * fb.height * zs_bpp, 0);
            for (uint32_t y = 0; y < fb.height; ++y) {
                for (uint32_t x = 0; x < fb.width; ++x) {
                    size_t idx = static_cast<size_t>(y) * fb.width + x;
                    uint8_t px[4] = {};
                    pack_zs_pixel(fb.depth[idx], fb.stencil[idx], zs_fmt, px);
                    std::memcpy(lin.data() + idx * zs_bpp, px, zs_bpp);
                }
            }
            vulkend_afbc_desc_t desc{};
            desc.width = fb.width;
            desc.height = fb.height;
            desc.bpp = zs_bpp;
            desc.sb_size = VULKEND_AFBC_SB_16X16;
            desc.ytr = false;
            desc.split_block = false;
            desc.tiled_headers = (zs_blk_fmt == 13u);
            size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
            if (vulkend_afbc_calc_layout(&desc, &hdr_bytes, &body_off, &total_bytes) == VULKEND_FAULT_NONE &&
                total_bytes <= (64u << 20)) {
                std::vector<uint8_t> enc(total_bytes, 0);
                if (vulkend_afbc_encode(&desc, lin.data(), fb.width * zs_bpp, enc.data(), enc.size()) == VULKEND_FAULT_NONE) {
                    size_t dst_body_off = (zs_afbc_body_off != 0u) ? zs_afbc_body_off : body_off;
                    if (dst_body_off != body_off) {
                        int64_t delta = static_cast<int64_t>(dst_body_off) - static_cast<int64_t>(body_off);
                        for (size_t off = 0; off < hdr_bytes; off += 16u) {
                            uint32_t poff = 0;
                            std::memcpy(&poff, enc.data() + off, 4u);
                            if (poff != 0u && poff != 0xFFFFFFFFu) {
                                uint32_t adj = static_cast<uint32_t>(static_cast<int64_t>(poff) + delta);
                                std::memcpy(enc.data() + off, &adj, 4u);
                            }
                        }
                        vulkend_mem_write(mem, as_nr, zs_va, enc.data(), hdr_bytes);
                        vulkend_mem_write(mem, as_nr, zs_va + dst_body_off,
                                          enc.data() + body_off, total_bytes - body_off);
                    } else {
                        vulkend_mem_write(mem, as_nr, zs_va, enc.data(), enc.size());
                    }
                }
            }
        }
    }

    return true;
}

void nterp_csf_gfx_clear_queues() noexcept {
    std::lock_guard<std::mutex> lk(g_gfx_queue_mu);
    g_gfx_queues.clear();
}

} // namespace nterp
