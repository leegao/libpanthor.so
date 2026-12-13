#pragma once

#include "nterp/nterp_warp.h"

#include <cstdint>

namespace nterp {

inline constexpr uint32_t kNterpTileSize = 16u;
inline constexpr uint32_t kNterpMaxVaryings = 8u;
inline constexpr uint32_t kNterpMaxMipLevels = 16u;
inline constexpr uint32_t kNterpCubeFaces = 6u;

struct NterpVec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

enum class NterpInterpMode : uint8_t {
    PERSPECTIVE = 0,
    NOPERSPECTIVE = 1,
    FLAT = 2,
};

enum class NterpTexFormat : uint8_t {
    RGBA8_UNORM = 0,
    RGBA32_SFLOAT = 1,
    D32_SFLOAT = 2,
};

enum class NterpTexDim : uint8_t {
    TEX_2D = 0,
    TEX_CUBE = 1,
};

enum class NterpTexFilter : uint8_t {
    NEAREST = 0,
    LINEAR = 1,
};

enum class NterpTexWrap : uint8_t {
    REPEAT = 0,
    CLAMP_TO_EDGE = 1,
    MIRRORED_REPEAT = 2,
};

enum class NterpCompareOp : uint8_t {
    NEVER = 0,
    LESS = 1,
    EQUAL = 2,
    LEQUAL = 3,
    GREATER = 4,
    NOTEQUAL = 5,
    GEQUAL = 6,
    ALWAYS = 7,
};

struct NterpMipLevel {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t row_stride = 0; // 0 -> tight width * bpp
    const uint8_t* data = nullptr;
};

struct NterpTexture {
    NterpTexDim dim = NterpTexDim::TEX_2D;
    NterpTexFormat format = NterpTexFormat::RGBA8_UNORM;
    uint32_t mip_count = 1;
    // mips[face][mip], face == 0 for TEX_2D, 0..5 (+X,-X,+Y,-Y,+Z,-Z) for TEX_CUBE
    NterpMipLevel mips[kNterpCubeFaces][kNterpMaxMipLevels] = {};
};

struct NterpSampler {
    NterpTexFilter min_filter = NterpTexFilter::NEAREST;
    NterpTexFilter mag_filter = NterpTexFilter::NEAREST;
    bool mip_linear = false;
    NterpTexWrap wrap_u = NterpTexWrap::CLAMP_TO_EDGE;
    NterpTexWrap wrap_v = NterpTexWrap::CLAMP_TO_EDGE;
    bool compare_enable = false;
    NterpCompareOp compare_op = NterpCompareOp::LEQUAL;
    float min_lod = 0.0f;
    float max_lod = 16.0f;
    float lod_bias = 0.0f;
};

struct NterpAtestState {
    bool alpha_to_coverage = false;
    uint32_t sample_mask = 0xFFFFFFFFu;
    uint32_t sample_count = 4u;
};

enum class NterpBlendFactor : uint8_t {
    ZERO = 0,
    ONE = 1,
    SRC_COLOR = 2,
    ONE_MINUS_SRC_COLOR = 3,
    DST_COLOR = 4,
    ONE_MINUS_DST_COLOR = 5,
    SRC_ALPHA = 6,
    ONE_MINUS_SRC_ALPHA = 7,
    DST_ALPHA = 8,
    ONE_MINUS_DST_ALPHA = 9,
    CONSTANT_COLOR = 10,
    ONE_MINUS_CONSTANT_COLOR = 11,
};

enum class NterpBlendOp : uint8_t {
    ADD = 0,
    SUBTRACT = 1,
    REVERSE_SUBTRACT = 2,
    MIN = 3,
    MAX = 4,
};

using NterpBlendShaderFn = NterpVec4 (*)(const NterpVec4& src, const NterpVec4& dst, void* user);

struct NterpBlendState {
    bool blend_enable = false;
    uint8_t write_mask = 0xFu; // bit0=R, bit1=G, bit2=B, bit3=A
    NterpBlendFactor src_color = NterpBlendFactor::ONE;
    NterpBlendFactor dst_color = NterpBlendFactor::ZERO;
    NterpBlendOp color_op = NterpBlendOp::ADD;
    NterpBlendFactor src_alpha = NterpBlendFactor::ONE;
    NterpBlendFactor dst_alpha = NterpBlendFactor::ZERO;
    NterpBlendOp alpha_op = NterpBlendOp::ADD;
    NterpVec4 blend_constants = {0.0f, 0.0f, 0.0f, 0.0f};
    // Optional programmable blend shader (replaces fixed-function blend when non-null)
    NterpBlendShaderFn blend_shader = nullptr;
    void* blend_shader_user = nullptr;
};

struct NterpTileBuffer {
    uint32_t origin_x = 0;
    uint32_t origin_y = 0;
    NterpVec4 color[kNterpTileSize][kNterpTileSize] = {};
    float depth[kNterpTileSize][kNterpTileSize] = {};
    uint8_t stencil[kNterpTileSize][kNterpTileSize] = {};

    void clear_color(const NterpVec4& c) noexcept;
    void clear_depth(float d) noexcept;
    void clear_stencil(uint8_t s) noexcept;
    void resolve_to_rgba8(uint8_t* dst, uint32_t dst_stride) const noexcept;
};

struct NterpScreenVertex {
    float x = 0.0f;       // Screen-space X (pixels)
    float y = 0.0f;       // Screen-space Y (pixels)
    float z = 0.0f;       // Depth in [0, 1]
    float inv_w = 1.0f;   // 1 / clip.w for perspective-correct interpolation
    NterpVec4 varyings[kNterpMaxVaryings] = {};
    float point_size = 1.0f; // Screen-space gl_PointSize (pixels)
};

struct NterpQuadContext {
    // Lane mapping: 0=(x0,y0), 1=(x0+1,y0), 2=(x0,y0+1), 3=(x0+1,y0+1)
    uint32_t quad_x = 0;
    uint32_t quad_y = 0;
    uint32_t local_x[4] = {};
    uint32_t local_y[4] = {};
    uint8_t coverage_mask = 0;   // Covered pixel bits 0..3 (uncovered lanes are helper lanes)
    float bary[4][3] = {};       // Screen-space barycentric weights (l0, l1, l2) per lane
    float depth[4] = {};
    const NterpScreenVertex* tri[3] = {};
};

struct NterpDepthState {
    bool depth_test_enable = false;
    bool depth_write_enable = false;
    NterpCompareOp compare_op = NterpCompareOp::LESS;
};

using NterpFragShaderFn = void (*)(NterpWarpState& warp,
                                   const NterpQuadContext& quad,
                                   NterpTileBuffer& tile,
                                   void* user);

// LD_VAR: interpolates varying `attr_idx` for `lane` (0..3) of a 2x2 quad.
NterpVec4 nterp_ld_var(const NterpQuadContext& quad, uint8_t lane,
                       uint32_t attr_idx, NterpInterpMode mode) noexcept;

// TEX_FETCH: unfiltered integer texel load from (face, mip, x, y).
NterpVec4 nterp_tex_fetch(const NterpTexture& tex, uint32_t face,
                          int32_t x, int32_t y, uint32_t mip) noexcept;

// TEX_SINGLE (explicit LOD): samples 2D or Cube texture with optional shadow PCF compare.
NterpVec4 nterp_tex_sample_lod(const NterpTexture& tex, const NterpSampler& samp,
                               float u, float v, float w_cube,
                               float lod, float shadow_ref = 0.0f) noexcept;

// TEX_SINGLE (2x2 quad): computes implicit dFdx/dFdy LOD when use_explicit_lod==false.
void nterp_tex_single_quad(const NterpTexture& tex, const NterpSampler& samp,
                           const float u[4], const float v[4], const float w_cube[4],
                           const float shadow_ref[4], float explicit_lod,
                           bool use_explicit_lod, NterpVec4 out[4]) noexcept;

// TEX_GATHER: returns the 4 bilinear footprint taps (x0,y1),(x1,y1),(x1,y0),(x0,y0).
NterpVec4 nterp_tex_gather(const NterpTexture& tex, const NterpSampler& samp,
                           float u, float v, float w_cube,
                           uint8_t component, float shadow_ref = 0.0f) noexcept;

// ATEST: evaluates alpha-to-coverage & sample_mask, updates warp.gpr[lane][60] (r60) & discard_mask.
uint32_t nterp_atest(NterpWarpState& warp, uint8_t lane, float alpha,
                     const NterpAtestState& atest) noexcept;

// BLEND: evaluates fixed-function blend or programmable blend shader callback.
NterpVec4 nterp_blend_pixel(const NterpVec4& src, const NterpVec4& dst,
                            const NterpBlendState& blend) noexcept;

// LD_TILE / ST_TILE: reads/writes 16x16 tilebuffer; ST_TILE suppresses helper/discarded lanes.
NterpVec4 nterp_ld_tile(const NterpTileBuffer& tile, uint32_t local_x, uint32_t local_y) noexcept;
void nterp_st_tile(NterpTileBuffer& tile, const NterpWarpState& warp, uint8_t lane,
                   uint32_t local_x, uint32_t local_y,
                   const NterpVec4& color, const NterpBlendState& blend) noexcept;

// 2x2-quad triangle rasterizer with top-left fill rule, early depth test, and helper lanes.
// Returns the number of covered pixels rasterized into `tile`.
uint32_t nterp_rasterize_triangle(const NterpScreenVertex& v0,
                                  const NterpScreenVertex& v1,
                                  const NterpScreenVertex& v2,
                                  const NterpDepthState& depth_state,
                                  NterpTileBuffer& tile,
                                  NterpFragShaderFn frag_fn,
                                  void* frag_user) noexcept;

} // namespace nterp
