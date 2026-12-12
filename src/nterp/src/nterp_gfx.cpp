#include "nterp/nterp_gfx.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace nterp {

namespace {

inline float clamp01(float v) noexcept {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

inline uint8_t float_to_u8(float v) noexcept {
    float c = clamp01(v) * 255.0f + 0.5f;
    int iv = static_cast<int>(c);
    if (iv < 0) return 0;
    if (iv > 255) return 255;
    return static_cast<uint8_t>(iv);
}

bool eval_compare(NterpCompareOp op, float a, float b) noexcept {
    switch (op) {
        case NterpCompareOp::NEVER:    return false;
        case NterpCompareOp::LESS:     return a < b;
        case NterpCompareOp::EQUAL:    return a == b;
        case NterpCompareOp::LEQUAL:   return a <= b;
        case NterpCompareOp::GREATER:  return a > b;
        case NterpCompareOp::NOTEQUAL: return a != b;
        case NterpCompareOp::GEQUAL:   return a >= b;
        case NterpCompareOp::ALWAYS:   return true;
        default:                       return false;
    }
}

int32_t wrap_coord(int32_t c, int32_t size, NterpTexWrap wrap) noexcept {
    if (size <= 0) return 0;
    switch (wrap) {
        case NterpTexWrap::CLAMP_TO_EDGE:
            return std::clamp(c, 0, size - 1);
        case NterpTexWrap::REPEAT: {
            int32_t m = c % size;
            return m < 0 ? (m + size) : m;
        }
        case NterpTexWrap::MIRRORED_REPEAT: {
            int32_t period = size * 2;
            int32_t m = c % period;
            if (m < 0) m += period;
            return (m < size) ? m : (period - 1 - m);
        }
        default:
            return std::clamp(c, 0, size - 1);
    }
}

void cube_project(float rx, float ry, float rz, uint32_t* out_face, float* out_u, float* out_v) noexcept {
    float ax = std::fabs(rx);
    float ay = std::fabs(ry);
    float az = std::fabs(rz);
    float ma = 1.0f, sc = 0.0f, tc = 0.0f;
    uint32_t face = 0;

    if (ax >= ay && ax >= az) {
        ma = ax;
        if (rx >= 0.0f) { face = 0; sc = -rz; tc = -ry; } // +X
        else            { face = 1; sc =  rz; tc = -ry; } // -X
    } else if (ay >= ax && ay >= az) {
        ma = ay;
        if (ry >= 0.0f) { face = 2; sc =  rx; tc =  rz; } // +Y
        else            { face = 3; sc =  rx; tc = -rz; } // -Y
    } else {
        ma = az;
        if (rz >= 0.0f) { face = 4; sc =  rx; tc = -ry; } // +Z
        else            { face = 5; sc = -rx; tc = -ry; } // -Z
    }
    if (ma < 1e-12f) ma = 1.0f;
    *out_face = face;
    *out_u = 0.5f * (sc / ma + 1.0f);
    *out_v = 0.5f * (tc / ma + 1.0f);
}

NterpVec4 sample_mip_level(const NterpTexture& tex, const NterpSampler& samp,
                           uint32_t face, uint32_t mip, float u, float v,
                           NterpTexFilter filter, float shadow_ref) noexcept {
    const NterpMipLevel& ml = tex.mips[face][mip];
    if (!ml.data || ml.width == 0 || ml.height == 0) return {};

    auto eval_tap = [&](int32_t tx, int32_t ty) -> NterpVec4 {
        int32_t wx = wrap_coord(tx, static_cast<int32_t>(ml.width), samp.wrap_u);
        int32_t wy = wrap_coord(ty, static_cast<int32_t>(ml.height), samp.wrap_v);
        NterpVec4 t = nterp_tex_fetch(tex, face, wx, wy, mip);
        if (samp.compare_enable) {
            float pass = eval_compare(samp.compare_op, shadow_ref, t.x) ? 1.0f : 0.0f;
            return {pass, pass, pass, 1.0f};
        }
        return t;
    };

    if (filter == NterpTexFilter::NEAREST) {
        int32_t tx = static_cast<int32_t>(std::floor(u * static_cast<float>(ml.width)));
        int32_t ty = static_cast<int32_t>(std::floor(v * static_cast<float>(ml.height)));
        return eval_tap(tx, ty);
    }

    // LINEAR (bilinear 2x2 footprint)
    float fx = u * static_cast<float>(ml.width) - 0.5f;
    float fy = v * static_cast<float>(ml.height) - 0.5f;
    int32_t x0 = static_cast<int32_t>(std::floor(fx));
    int32_t y0 = static_cast<int32_t>(std::floor(fy));
    float ax = fx - static_cast<float>(x0);
    float ay = fy - static_cast<float>(y0);

    NterpVec4 c00 = eval_tap(x0,     y0);
    NterpVec4 c10 = eval_tap(x0 + 1, y0);
    NterpVec4 c01 = eval_tap(x0,     y0 + 1);
    NterpVec4 c11 = eval_tap(x0 + 1, y0 + 1);

    auto bilerp = [&](float a, float b, float c, float d) {
        float top = a * (1.0f - ax) + b * ax;
        float bot = c * (1.0f - ax) + d * ax;
        return top * (1.0f - ay) + bot * ay;
    };
    return {
        bilerp(c00.x, c10.x, c01.x, c11.x),
        bilerp(c00.y, c10.y, c01.y, c11.y),
        bilerp(c00.z, c10.z, c01.z, c11.z),
        bilerp(c00.w, c10.w, c01.w, c11.w),
    };
}

float eval_blend_factor(NterpBlendFactor f, float s, float d, float sa, float da, float c) noexcept {
    switch (f) {
        case NterpBlendFactor::ZERO:                     return 0.0f;
        case NterpBlendFactor::ONE:                      return 1.0f;
        case NterpBlendFactor::SRC_COLOR:                return s;
        case NterpBlendFactor::ONE_MINUS_SRC_COLOR:      return 1.0f - s;
        case NterpBlendFactor::DST_COLOR:                return d;
        case NterpBlendFactor::ONE_MINUS_DST_COLOR:      return 1.0f - d;
        case NterpBlendFactor::SRC_ALPHA:                return sa;
        case NterpBlendFactor::ONE_MINUS_SRC_ALPHA:      return 1.0f - sa;
        case NterpBlendFactor::DST_ALPHA:                return da;
        case NterpBlendFactor::ONE_MINUS_DST_ALPHA:      return 1.0f - da;
        case NterpBlendFactor::CONSTANT_COLOR:           return c;
        case NterpBlendFactor::ONE_MINUS_CONSTANT_COLOR: return 1.0f - c;
        default:                                         return 1.0f;
    }
}

float eval_blend_op(NterpBlendOp op, float s, float sf, float d, float df) noexcept {
    switch (op) {
        case NterpBlendOp::ADD:              return s * sf + d * df;
        case NterpBlendOp::SUBTRACT:         return s * sf - d * df;
        case NterpBlendOp::REVERSE_SUBTRACT: return d * df - s * sf;
        case NterpBlendOp::MIN:              return std::min(s, d);
        case NterpBlendOp::MAX:              return std::max(s, d);
        default:                             return s;
    }
}

inline float edge_fn(float ax, float ay, float bx, float by, float px, float py) noexcept {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

inline bool is_top_left_edge(float ax, float ay, float bx, float by) noexcept {
    float dy = by - ay;
    float dx = bx - ax;
    return (dy == 0.0f && dx > 0.0f) || (dy < 0.0f);
}

} // namespace

void NterpTileBuffer::clear_color(const NterpVec4& c) noexcept {
    for (uint32_t y = 0; y < kNterpTileSize; ++y) {
        for (uint32_t x = 0; x < kNterpTileSize; ++x) {
            color[y][x] = c;
        }
    }
}

void NterpTileBuffer::clear_depth(float d) noexcept {
    for (uint32_t y = 0; y < kNterpTileSize; ++y) {
        for (uint32_t x = 0; x < kNterpTileSize; ++x) {
            depth[y][x] = d;
        }
    }
}

void NterpTileBuffer::clear_stencil(uint8_t s) noexcept {
    std::memset(stencil, s, sizeof(stencil));
}

void NterpTileBuffer::resolve_to_rgba8(uint8_t* dst, uint32_t dst_stride) const noexcept {
    if (!dst) return;
    uint32_t stride = dst_stride ? dst_stride : (kNterpTileSize * 4u);
    for (uint32_t y = 0; y < kNterpTileSize; ++y) {
        uint8_t* row = dst + static_cast<size_t>(y) * stride;
        for (uint32_t x = 0; x < kNterpTileSize; ++x) {
            const NterpVec4& c = color[y][x];
            row[x * 4u + 0u] = float_to_u8(c.x);
            row[x * 4u + 1u] = float_to_u8(c.y);
            row[x * 4u + 2u] = float_to_u8(c.z);
            row[x * 4u + 3u] = float_to_u8(c.w);
        }
    }
}

NterpVec4 nterp_ld_var(const NterpQuadContext& quad, uint8_t lane,
                       uint32_t attr_idx, NterpInterpMode mode) noexcept {
    if (lane >= 4u || attr_idx >= kNterpMaxVaryings ||
        !quad.tri[0] || !quad.tri[1] || !quad.tri[2]) {
        return {};
    }
    const NterpVec4& a0 = quad.tri[0]->varyings[attr_idx];
    const NterpVec4& a1 = quad.tri[1]->varyings[attr_idx];
    const NterpVec4& a2 = quad.tri[2]->varyings[attr_idx];

    if (mode == NterpInterpMode::FLAT) {
        return a0;
    }

    float l0 = quad.bary[lane][0];
    float l1 = quad.bary[lane][1];
    float l2 = quad.bary[lane][2];

    if (mode == NterpInterpMode::NOPERSPECTIVE) {
        return {
            l0 * a0.x + l1 * a1.x + l2 * a2.x,
            l0 * a0.y + l1 * a1.y + l2 * a2.y,
            l0 * a0.z + l1 * a1.z + l2 * a2.z,
            l0 * a0.w + l1 * a1.w + l2 * a2.w,
        };
    }

    // PERSPECTIVE: divide by interpolated 1/w
    float w0 = l0 * quad.tri[0]->inv_w;
    float w1 = l1 * quad.tri[1]->inv_w;
    float w2 = l2 * quad.tri[2]->inv_w;
    float denom = w0 + w1 + w2;
    float inv_denom = (std::fabs(denom) > 1e-12f) ? (1.0f / denom) : 1.0f;
    return {
        (w0 * a0.x + w1 * a1.x + w2 * a2.x) * inv_denom,
        (w0 * a0.y + w1 * a1.y + w2 * a2.y) * inv_denom,
        (w0 * a0.z + w1 * a1.z + w2 * a2.z) * inv_denom,
        (w0 * a0.w + w1 * a1.w + w2 * a2.w) * inv_denom,
    };
}

NterpVec4 nterp_tex_fetch(const NterpTexture& tex, uint32_t face,
                          int32_t x, int32_t y, uint32_t mip) noexcept {
    if (face >= kNterpCubeFaces || mip >= tex.mip_count || mip >= kNterpMaxMipLevels) {
        return {};
    }
    const NterpMipLevel& ml = tex.mips[face][mip];
    if (!ml.data || ml.width == 0 || ml.height == 0) return {};

    int32_t cx = std::clamp(x, 0, static_cast<int32_t>(ml.width) - 1);
    int32_t cy = std::clamp(y, 0, static_cast<int32_t>(ml.height) - 1);

    if (tex.format == NterpTexFormat::RGBA8_UNORM) {
        uint32_t stride = ml.row_stride ? ml.row_stride : (ml.width * 4u);
        const uint8_t* px = ml.data + static_cast<size_t>(cy) * stride + static_cast<size_t>(cx) * 4u;
        return {px[0] / 255.0f, px[1] / 255.0f, px[2] / 255.0f, px[3] / 255.0f};
    }
    if (tex.format == NterpTexFormat::RGBA32_SFLOAT) {
        uint32_t stride = ml.row_stride ? ml.row_stride : (ml.width * 16u);
        const uint8_t* px = ml.data + static_cast<size_t>(cy) * stride + static_cast<size_t>(cx) * 16u;
        NterpVec4 out{};
        std::memcpy(&out, px, sizeof(out));
        return out;
    }
    if (tex.format == NterpTexFormat::D32_SFLOAT) {
        uint32_t stride = ml.row_stride ? ml.row_stride : (ml.width * 4u);
        const uint8_t* px = ml.data + static_cast<size_t>(cy) * stride + static_cast<size_t>(cx) * 4u;
        float d = 0.0f;
        std::memcpy(&d, px, sizeof(d));
        return {d, d, d, 1.0f};
    }
    return {};
}

NterpVec4 nterp_tex_sample_lod(const NterpTexture& tex, const NterpSampler& samp,
                               float u, float v, float w_cube,
                               float lod, float shadow_ref) noexcept {
    if (tex.mip_count == 0) return {};
    uint32_t face = 0;
    float su = u, sv = v;
    if (tex.dim == NterpTexDim::TEX_CUBE) {
        cube_project(u, v, w_cube, &face, &su, &sv);
    }

    float max_valid_lod = static_cast<float>(std::min(tex.mip_count, kNterpMaxMipLevels) - 1u);
    float eff_lod = std::clamp(lod + samp.lod_bias, samp.min_lod, samp.max_lod);
    eff_lod = std::clamp(eff_lod, 0.0f, max_valid_lod);

    NterpTexFilter filt = (eff_lod <= 0.0f) ? samp.mag_filter : samp.min_filter;

    if (!samp.mip_linear || tex.mip_count == 1u) {
        uint32_t m = static_cast<uint32_t>(std::floor(eff_lod + 0.5f));
        m = std::min(m, tex.mip_count - 1u);
        return sample_mip_level(tex, samp, face, m, su, sv, filt, shadow_ref);
    }

    uint32_t m0 = static_cast<uint32_t>(std::floor(eff_lod));
    uint32_t m1 = std::min(m0 + 1u, tex.mip_count - 1u);
    float frac = eff_lod - static_cast<float>(m0);
    NterpVec4 s0 = sample_mip_level(tex, samp, face, m0, su, sv, filt, shadow_ref);
    if (m0 == m1 || frac <= 0.0f) return s0;
    NterpVec4 s1 = sample_mip_level(tex, samp, face, m1, su, sv, filt, shadow_ref);
    return {
        s0.x * (1.0f - frac) + s1.x * frac,
        s0.y * (1.0f - frac) + s1.y * frac,
        s0.z * (1.0f - frac) + s1.z * frac,
        s0.w * (1.0f - frac) + s1.w * frac,
    };
}

void nterp_tex_single_quad(const NterpTexture& tex, const NterpSampler& samp,
                           const float u[4], const float v[4], const float w_cube[4],
                           const float shadow_ref[4], float explicit_lod,
                           bool use_explicit_lod, NterpVec4 out[4]) noexcept {
    float lod = explicit_lod;
    if (!use_explicit_lod && tex.mip_count > 0 && tex.mips[0][0].width > 0) {
        float w0 = static_cast<float>(tex.mips[0][0].width);
        float h0 = static_cast<float>(tex.mips[0][0].height);
        float dudx = (u[1] - u[0]) * w0;
        float dvdx = (v[1] - v[0]) * h0;
        float dudy = (u[2] - u[0]) * w0;
        float dvdy = (v[2] - v[0]) * h0;
        float rho_x = std::sqrt(dudx * dudx + dvdx * dvdx);
        float rho_y = std::sqrt(dudy * dudy + dvdy * dvdy);
        float rho = std::max(rho_x, rho_y);
        lod = (rho > 1e-8f) ? std::log2(rho) : 0.0f;
    }
    for (uint32_t lane = 0; lane < 4u; ++lane) {
        out[lane] = nterp_tex_sample_lod(tex, samp, u[lane], v[lane], w_cube[lane],
                                         lod, shadow_ref[lane]);
    }
}

NterpVec4 nterp_tex_gather(const NterpTexture& tex, const NterpSampler& samp,
                           float u, float v, float w_cube,
                           uint8_t component, float shadow_ref) noexcept {
    if (tex.mip_count == 0) return {};
    uint32_t face = 0;
    float su = u, sv = v;
    if (tex.dim == NterpTexDim::TEX_CUBE) {
        cube_project(u, v, w_cube, &face, &su, &sv);
    }
    const NterpMipLevel& ml = tex.mips[face][0];
    if (!ml.data || ml.width == 0 || ml.height == 0) return {};

    float fx = su * static_cast<float>(ml.width) - 0.5f;
    float fy = sv * static_cast<float>(ml.height) - 0.5f;
    int32_t x0 = static_cast<int32_t>(std::floor(fx));
    int32_t y0 = static_cast<int32_t>(std::floor(fy));

    auto fetch_comp = [&](int32_t tx, int32_t ty) -> float {
        int32_t wx = wrap_coord(tx, static_cast<int32_t>(ml.width), samp.wrap_u);
        int32_t wy = wrap_coord(ty, static_cast<int32_t>(ml.height), samp.wrap_v);
        NterpVec4 t = nterp_tex_fetch(tex, face, wx, wy, 0);
        if (samp.compare_enable) {
            return eval_compare(samp.compare_op, shadow_ref, t.x) ? 1.0f : 0.0f;
        }
        switch (component & 3u) {
            case 0: return t.x;
            case 1: return t.y;
            case 2: return t.z;
            default: return t.w;
        }
    };

    // Vulkan/GLSL textureGather order: (x0,y1), (x1,y1), (x1,y0), (x0,y0)
    return {
        fetch_comp(x0,     y0 + 1),
        fetch_comp(x0 + 1, y0 + 1),
        fetch_comp(x0 + 1, y0),
        fetch_comp(x0,     y0),
    };
}

uint32_t nterp_atest(NterpWarpState& warp, uint8_t lane, float alpha,
                     const NterpAtestState& atest) noexcept {
    if (lane >= warp.num_lanes) return 0;

    uint32_t sc = std::clamp(atest.sample_count, 1u, 16u);
    uint32_t all_samples = (sc == 32u) ? 0xFFFFFFFFu : ((1u << sc) - 1u);
    uint32_t cov = warp.gpr[lane][60] & all_samples & atest.sample_mask;

    if (atest.alpha_to_coverage) {
        float a = clamp01(alpha);
        uint32_t k = static_cast<uint32_t>(std::floor(a * static_cast<float>(sc) + 0.5f));
        k = std::min(k, sc);
        uint32_t a2c_mask = (k == 0u) ? 0u : ((1u << k) - 1u);
        cov &= a2c_mask;
    }

    warp.gpr[lane][60] = cov;
    if (cov == 0u) {
        warp.discard_mask |= (1u << lane);
    }
    return cov;
}

NterpVec4 nterp_blend_pixel(const NterpVec4& src, const NterpVec4& dst,
                            const NterpBlendState& blend) noexcept {
    NterpVec4 res = src;
    if (blend.blend_shader) {
        res = blend.blend_shader(src, dst, blend.blend_shader_user);
    } else if (blend.blend_enable) {
        float sfr = eval_blend_factor(blend.src_color, src.x, dst.x, src.w, dst.w, blend.blend_constants.x);
        float sfg = eval_blend_factor(blend.src_color, src.y, dst.y, src.w, dst.w, blend.blend_constants.y);
        float sfb = eval_blend_factor(blend.src_color, src.z, dst.z, src.w, dst.w, blend.blend_constants.z);
        float sfa = eval_blend_factor(blend.src_alpha, src.w, dst.w, src.w, dst.w, blend.blend_constants.w);

        float dfr = eval_blend_factor(blend.dst_color, src.x, dst.x, src.w, dst.w, blend.blend_constants.x);
        float dfg = eval_blend_factor(blend.dst_color, src.y, dst.y, src.w, dst.w, blend.blend_constants.y);
        float dfb = eval_blend_factor(blend.dst_color, src.z, dst.z, src.w, dst.w, blend.blend_constants.z);
        float dfa = eval_blend_factor(blend.dst_alpha, src.w, dst.w, src.w, dst.w, blend.blend_constants.w);

        res.x = eval_blend_op(blend.color_op, src.x, sfr, dst.x, dfr);
        res.y = eval_blend_op(blend.color_op, src.y, sfg, dst.y, dfg);
        res.z = eval_blend_op(blend.color_op, src.z, sfb, dst.z, dfb);
        res.w = eval_blend_op(blend.alpha_op, src.w, sfa, dst.w, dfa);
    }

    return {
        (blend.write_mask & 1u) ? res.x : dst.x,
        (blend.write_mask & 2u) ? res.y : dst.y,
        (blend.write_mask & 4u) ? res.z : dst.z,
        (blend.write_mask & 8u) ? res.w : dst.w,
    };
}

NterpVec4 nterp_ld_tile(const NterpTileBuffer& tile, uint32_t local_x, uint32_t local_y) noexcept {
    if (local_x >= kNterpTileSize || local_y >= kNterpTileSize) return {};
    return tile.color[local_y][local_x];
}

void nterp_st_tile(NterpTileBuffer& tile, const NterpWarpState& warp, uint8_t lane,
                   uint32_t local_x, uint32_t local_y,
                   const NterpVec4& color, const NterpBlendState& blend) noexcept {
    if (local_x >= kNterpTileSize || local_y >= kNterpTileSize || lane >= warp.num_lanes) {
        return;
    }
    uint32_t live_mask = warp.active_mask & ~warp.discard_mask;
    if ((live_mask & (1u << lane)) == 0u) {
        return;
    }
    NterpVec4 dst = tile.color[local_y][local_x];
    tile.color[local_y][local_x] = nterp_blend_pixel(color, dst, blend);
}

uint32_t nterp_rasterize_triangle(const NterpScreenVertex& v0,
                                  const NterpScreenVertex& v1,
                                  const NterpScreenVertex& v2,
                                  const NterpDepthState& depth_state,
                                  NterpTileBuffer& tile,
                                  NterpFragShaderFn frag_fn,
                                  void* frag_user) noexcept {
    if (!frag_fn) return 0;

    float area = edge_fn(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
    if (std::fabs(area) < 1e-8f) return 0;

    // Normalize orientation so positive edge functions always mean inside the triangle
    const NterpScreenVertex* p0 = &v0;
    const NterpScreenVertex* p1 = (area > 0.0f) ? &v1 : &v2;
    const NterpScreenVertex* p2 = (area > 0.0f) ? &v2 : &v1;
    if (area < 0.0f) area = -area;
    float inv_area = 1.0f / area;

    bool tl0 = is_top_left_edge(p1->x, p1->y, p2->x, p2->y);
    bool tl1 = is_top_left_edge(p2->x, p2->y, p0->x, p0->y);
    bool tl2 = is_top_left_edge(p0->x, p0->y, p1->x, p1->y);

    float min_xf = std::min({p0->x, p1->x, p2->x});
    float max_xf = std::max({p0->x, p1->x, p2->x});
    float min_yf = std::min({p0->y, p1->y, p2->y});
    float max_yf = std::max({p0->y, p1->y, p2->y});

    int32_t tx0 = static_cast<int32_t>(tile.origin_x);
    int32_t ty0 = static_cast<int32_t>(tile.origin_y);
    int32_t min_x = std::max(0, static_cast<int32_t>(std::floor(min_xf)) - tx0);
    int32_t max_x = std::min(static_cast<int32_t>(kNterpTileSize) - 1,
                             static_cast<int32_t>(std::ceil(max_xf)) - tx0);
    int32_t min_y = std::max(0, static_cast<int32_t>(std::floor(min_yf)) - ty0);
    int32_t max_y = std::min(static_cast<int32_t>(kNterpTileSize) - 1,
                             static_cast<int32_t>(std::ceil(max_yf)) - ty0);

    // Align bounding box to 2x2 pixel quads
    min_x &= ~1;
    min_y &= ~1;

    uint32_t covered_pixels = 0;

    for (int32_t qy = min_y; qy <= max_y; qy += 2) {
        for (int32_t qx = min_x; qx <= max_x; qx += 2) {
            NterpQuadContext q{};
            q.quad_x = tile.origin_x + static_cast<uint32_t>(qx);
            q.quad_y = tile.origin_y + static_cast<uint32_t>(qy);
            q.tri[0] = p0;
            q.tri[1] = p1;
            q.tri[2] = p2;

            static constexpr int32_t kDx[4] = {0, 1, 0, 1};
            static constexpr int32_t kDy[4] = {0, 0, 1, 1};

            for (uint32_t lane = 0; lane < 4u; ++lane) {
                uint32_t lx = static_cast<uint32_t>(qx + kDx[lane]);
                uint32_t ly = static_cast<uint32_t>(qy + kDy[lane]);
                q.local_x[lane] = lx;
                q.local_y[lane] = ly;

                float px = static_cast<float>(tile.origin_x + lx) + 0.5f;
                float py = static_cast<float>(tile.origin_y + ly) + 0.5f;

                float e0 = edge_fn(p1->x, p1->y, p2->x, p2->y, px, py);
                float e1 = edge_fn(p2->x, p2->y, p0->x, p0->y, px, py);
                float e2 = edge_fn(p0->x, p0->y, p1->x, p1->y, px, py);

                q.bary[lane][0] = e0 * inv_area;
                q.bary[lane][1] = e1 * inv_area;
                q.bary[lane][2] = e2 * inv_area;
                q.depth[lane] = q.bary[lane][0] * p0->z +
                                q.bary[lane][1] * p1->z +
                                q.bary[lane][2] * p2->z;

                bool in_bounds = (lx < kNterpTileSize && ly < kNterpTileSize);
                bool inside = (e0 > 0.0f || (e0 == 0.0f && tl0)) &&
                              (e1 > 0.0f || (e1 == 0.0f && tl1)) &&
                              (e2 > 0.0f || (e2 == 0.0f && tl2));
                if (in_bounds && inside) {
                    q.coverage_mask |= static_cast<uint8_t>(1u << lane);
                }
            }

            if (q.coverage_mask == 0u) continue;

            NterpWarpState warp{};
            warp.init(11, 16);
            warp.active_mask = 0xFu; // All 4 lanes of the 2x2 quad execute for derivatives
            warp.discard_mask = static_cast<uint32_t>(~q.coverage_mask) & 0xFu;

            uint8_t surviving = 0;
            for (uint32_t lane = 0; lane < 4u; ++lane) {
                if ((q.coverage_mask & (1u << lane)) == 0u) {
                    warp.gpr[lane][60] = 0u;
                    continue;
                }
                bool z_pass = true;
                if (depth_state.depth_test_enable) {
                    float cur_z = tile.depth[q.local_y[lane]][q.local_x[lane]];
                    z_pass = eval_compare(depth_state.compare_op, q.depth[lane], cur_z);
                }
                if (z_pass) {
                    if (depth_state.depth_write_enable) {
                        tile.depth[q.local_y[lane]][q.local_x[lane]] = q.depth[lane];
                    }
                    warp.gpr[lane][60] = 0xFu; // Full 4-sample default coverage in r60
                    surviving |= static_cast<uint8_t>(1u << lane);
                } else {
                    warp.discard_mask |= (1u << lane);
                    warp.gpr[lane][60] = 0u;
                }
            }

            if (surviving == 0u) continue;
            covered_pixels += static_cast<uint32_t>(__builtin_popcount(surviving));
            frag_fn(warp, q, tile, frag_user);
        }
    }

    return covered_pixels;
}

} // namespace nterp
