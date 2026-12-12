#include "nterp/nterp_gfx.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);\
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

static bool near_f(float a, float b, float eps = 1e-3f) {
    return std::fabs(a - b) <= eps;
}

using namespace nterp;

static void test_ld_var_perspective_and_flat() {
    NterpScreenVertex v0{}, v1{}, v2{};
    v0.inv_w = 1.0f; v0.varyings[0] = {0.0f, 1.0f, 0.0f, 1.0f};
    v1.inv_w = 0.25f; v1.varyings[0] = {1.0f, 0.0f, 0.0f, 1.0f};
    v2.inv_w = 1.0f; v2.varyings[0] = {0.0f, 0.0f, 1.0f, 1.0f};

    NterpQuadContext q{};
    q.tri[0] = &v0; q.tri[1] = &v1; q.tri[2] = &v2;
    // Screen midpoint between v0 and v1: l0=0.5, l1=0.5, l2=0
    q.bary[0][0] = 0.5f; q.bary[0][1] = 0.5f; q.bary[0][2] = 0.0f;

    NterpVec4 flat = nterp_ld_var(q, 0, 0, NterpInterpMode::FLAT);
    CHECK(near_f(flat.x, 0.0f) && near_f(flat.y, 1.0f));

    NterpVec4 nopersp = nterp_ld_var(q, 0, 0, NterpInterpMode::NOPERSPECTIVE);
    CHECK(near_f(nopersp.x, 0.5f) && near_f(nopersp.y, 0.5f));

    // Perspective-correct: w0 = 0.5*1.0 = 0.5, w1 = 0.5*0.25 = 0.125, denom = 0.625
    // x = 0.125 / 0.625 = 0.2, y = 0.5 / 0.625 = 0.8
    NterpVec4 persp = nterp_ld_var(q, 0, 0, NterpInterpMode::PERSPECTIVE);
    CHECK(near_f(persp.x, 0.2f) && near_f(persp.y, 0.8f));
}

static void test_texture_2d_mip_cube_shadow_gather() {
    // 1. 2D mipmapped RGBA8 texture: mip 0 (4x4) = Red, mip 1 (2x2) = Green, mip 2 (1x1) = Blue
    std::vector<uint8_t> mip0(4 * 4 * 4, 0);
    std::vector<uint8_t> mip1(2 * 2 * 4, 0);
    std::vector<uint8_t> mip2(1 * 1 * 4, 0);
    for (size_t i = 0; i < 16; ++i) { mip0[i*4+0] = 255; mip0[i*4+3] = 255; }
    for (size_t i = 0; i < 4;  ++i) { mip1[i*4+1] = 255; mip1[i*4+3] = 255; }
    mip2[2] = 255; mip2[3] = 255;

    NterpTexture tex2d{};
    tex2d.dim = NterpTexDim::TEX_2D;
    tex2d.format = NterpTexFormat::RGBA8_UNORM;
    tex2d.mip_count = 3;
    tex2d.mips[0][0] = {4, 4, 16, mip0.data()};
    tex2d.mips[0][1] = {2, 2, 8,  mip1.data()};
    tex2d.mips[0][2] = {1, 1, 4,  mip2.data()};

    NterpSampler samp{};
    samp.min_filter = NterpTexFilter::LINEAR;
    samp.mag_filter = NterpTexFilter::LINEAR;
    samp.mip_linear = true;
    samp.wrap_u = NterpTexWrap::REPEAT;
    samp.wrap_v = NterpTexWrap::REPEAT;

    // TEX_FETCH exact mip 1
    NterpVec4 f1 = nterp_tex_fetch(tex2d, 0, 1, 1, 1);
    CHECK(near_f(f1.x, 0.0f) && near_f(f1.y, 1.0f) && near_f(f1.z, 0.0f));

    // Implicit 2x2 quad LOD: du = 0.5 across 1 pixel on a 4x4 texture -> rho = 2.0 -> lod = log2(2) = 1.0 (Green)
    float uq[4] = {0.0f, 0.5f, 0.0f, 0.5f};
    float vq[4] = {0.0f, 0.0f, 0.5f, 0.5f};
    float wq[4] = {0, 0, 0, 0};
    float rq[4] = {0, 0, 0, 0};
    NterpVec4 qout[4]{};
    nterp_tex_single_quad(tex2d, samp, uq, vq, wq, rq, 0.0f, false, qout);
    CHECK(near_f(qout[0].x, 0.0f) && near_f(qout[0].y, 1.0f) && near_f(qout[0].z, 0.0f));

    // Trilinear mip 1.5 -> 50% Green + 50% Blue
    NterpVec4 tri = nterp_tex_sample_lod(tex2d, samp, 0.5f, 0.5f, 0.0f, 1.5f);
    CHECK(near_f(tri.y, 0.5f) && near_f(tri.z, 0.5f));

    // 2. Cube map: 6 distinct face colors
    uint8_t face_px[6][4] = {
        {255, 0,   0,   255}, // +X Red
        {0,   255, 0,   255}, // -X Green
        {0,   0,   255, 255}, // +Y Blue
        {255, 255, 0,   255}, // -Y Yellow
        {0,   255, 255, 255}, // +Z Cyan
        {255, 0,   255, 255}, // -Z Magenta
    };
    NterpTexture cube{};
    cube.dim = NterpTexDim::TEX_CUBE;
    cube.format = NterpTexFormat::RGBA8_UNORM;
    cube.mip_count = 1;
    for (uint32_t f = 0; f < 6; ++f) cube.mips[f][0] = {1, 1, 4, face_px[f]};

    NterpVec4 cpz = nterp_tex_sample_lod(cube, samp, 0.1f, -0.2f, 1.0f, 0.0f);
    CHECK(near_f(cpz.x, 0.0f) && near_f(cpz.y, 1.0f) && near_f(cpz.z, 1.0f)); // +Z Cyan
    NterpVec4 cny = nterp_tex_sample_lod(cube, samp, 0.0f, -1.0f, 0.1f, 0.0f);
    CHECK(near_f(cny.x, 1.0f) && near_f(cny.y, 1.0f) && near_f(cny.z, 0.0f)); // -Y Yellow

    // 3. Shadow map PCF + TEX_GATHER
    // 2x2 D32F depth texture: top row = 0.2, bottom row = 0.8
    float shadow_depths[4] = {0.2f, 0.2f, 0.8f, 0.8f};
    NterpTexture stex{};
    stex.dim = NterpTexDim::TEX_2D;
    stex.format = NterpTexFormat::D32_SFLOAT;
    stex.mip_count = 1;
    stex.mips[0][0] = {2, 2, 8, reinterpret_cast<const uint8_t*>(shadow_depths)};

    NterpSampler ssamp{};
    ssamp.min_filter = NterpTexFilter::LINEAR;
    ssamp.mag_filter = NterpTexFilter::LINEAR;
    ssamp.wrap_u = NterpTexWrap::CLAMP_TO_EDGE;
    ssamp.wrap_v = NterpTexWrap::CLAMP_TO_EDGE;
    ssamp.compare_enable = true;
    ssamp.compare_op = NterpCompareOp::LESS;

    // Sample at center (0.5, 0.5) with ref = 0.5: top 2 taps fail (0.5 < 0.2 false),
    // bottom 2 taps pass (0.5 < 0.8 true) -> PCF average = 0.5
    NterpVec4 pcf = nterp_tex_sample_lod(stex, ssamp, 0.5f, 0.5f, 0.0f, 0.0f, 0.5f);
    CHECK(near_f(pcf.x, 0.5f));

    // TEX_GATHER at (0.5, 0.5): order (x0,y1),(x1,y1),(x1,y0),(x0,y0) -> (1, 1, 0, 0)
    NterpVec4 gath = nterp_tex_gather(stex, ssamp, 0.5f, 0.5f, 0.0f, 0, 0.5f);
    CHECK(near_f(gath.x, 1.0f) && near_f(gath.y, 1.0f) && near_f(gath.z, 0.0f) && near_f(gath.w, 0.0f));
}

static NterpVec4 custom_blend_invert_r(const NterpVec4& src, const NterpVec4& dst, void*) {
    return {1.0f - src.x, 0.5f * (src.y + dst.y), src.z, 1.0f};
}

static void test_atest_blend_and_tile() {
    NterpWarpState warp{};
    warp.init(11, 16);
    warp.active_mask = 0xFu;
    warp.discard_mask = 0;
    for (uint8_t l = 0; l < 4; ++l) warp.gpr[l][60] = 0xFu;

    NterpAtestState atest{};
    atest.alpha_to_coverage = true;
    atest.sample_count = 4;
    atest.sample_mask = 0xFu;

    // Lane 0: alpha=0.5 -> 2 samples survive (0x3)
    CHECK(nterp_atest(warp, 0, 0.5f, atest) == 0x3u);
    CHECK(warp.gpr[0][60] == 0x3u);
    CHECK((warp.discard_mask & 1u) == 0u);

    // Lane 1: alpha=0.0 -> 0 samples survive -> r60=0 & discard_mask bit 1 set!
    CHECK(nterp_atest(warp, 1, 0.0f, atest) == 0u);
    CHECK(warp.gpr[1][60] == 0u);
    CHECK((warp.discard_mask & 2u) != 0u);

    NterpTileBuffer tile{};
    tile.clear_color({0.2f, 0.4f, 0.6f, 1.0f});

    // Fixed-function alpha blend on lane 0 (live)
    NterpBlendState bs{};
    bs.blend_enable = true;
    bs.src_color = NterpBlendFactor::SRC_ALPHA;
    bs.dst_color = NterpBlendFactor::ONE_MINUS_SRC_ALPHA;
    bs.color_op = NterpBlendOp::ADD;
    bs.src_alpha = NterpBlendFactor::ONE;
    bs.dst_alpha = NterpBlendFactor::ZERO;

    nterp_st_tile(tile, warp, 0, 2, 3, {1.0f, 0.0f, 0.0f, 0.5f}, bs);
    NterpVec4 p0 = nterp_ld_tile(tile, 2, 3);
    CHECK(near_f(p0.x, 0.6f) && near_f(p0.y, 0.2f) && near_f(p0.z, 0.3f));

    // Discarded lane 1 must NOT modify tilebuffer
    nterp_st_tile(tile, warp, 1, 4, 5, {1.0f, 1.0f, 1.0f, 1.0f}, bs);
    NterpVec4 p1 = nterp_ld_tile(tile, 4, 5);
    CHECK(near_f(p1.x, 0.2f) && near_f(p1.y, 0.4f) && near_f(p1.z, 0.6f));

    // Programmable blend shader hook
    NterpBlendState pbs{};
    pbs.blend_shader = custom_blend_invert_r;
    nterp_st_tile(tile, warp, 0, 6, 7, {0.25f, 0.8f, 0.1f, 1.0f}, pbs);
    NterpVec4 p2 = nterp_ld_tile(tile, 6, 7);
    CHECK(near_f(p2.x, 0.75f) && near_f(p2.y, 0.6f) && near_f(p2.z, 0.1f));
}

struct RasterFragCtx {
    uint32_t helper_lanes_seen = 0;
    NterpBlendState blend{};
};

static void sample_frag_shader(NterpWarpState& warp, const NterpQuadContext& quad,
                               NterpTileBuffer& tile, void* user) {
    auto* ctx = static_cast<RasterFragCtx*>(user);
    for (uint8_t lane = 0; lane < 4; ++lane) {
        if ((quad.coverage_mask & (1u << lane)) == 0u) {
            ctx->helper_lanes_seen++;
        }
        NterpVec4 col = nterp_ld_var(quad, lane, 0, NterpInterpMode::PERSPECTIVE);
        // ST_TILE automatically suppresses helper lanes (warp.discard_mask)
        nterp_st_tile(tile, warp, lane, quad.local_x[lane], quad.local_y[lane], col, ctx->blend);
    }
}

static void test_2x2_quad_rasterizer_and_depth() {
    NterpTileBuffer tile{};
    tile.clear_color({0.0f, 0.0f, 0.0f, 1.0f});
    tile.clear_depth(1.0f);

    // Draw two adjacent triangles sharing diagonal (0,0)-(16,16) to verify top-left fill rule (0 cracks, 0 double-hits)
    NterpScreenVertex a{0.0f, 0.0f, 0.5f, 1.0f, {{1.0f, 0.0f, 0.0f, 1.0f}}};
    NterpScreenVertex b{16.0f, 0.0f, 0.5f, 1.0f, {{1.0f, 0.0f, 0.0f, 1.0f}}};
    NterpScreenVertex c{16.0f, 16.0f, 0.5f, 1.0f, {{1.0f, 0.0f, 0.0f, 1.0f}}};
    NterpScreenVertex a2{0.0f, 0.0f, 0.5f, 1.0f, {{0.0f, 1.0f, 0.0f, 1.0f}}};
    NterpScreenVertex c2{16.0f, 16.0f, 0.5f, 1.0f, {{0.0f, 1.0f, 0.0f, 1.0f}}};
    NterpScreenVertex d{0.0f, 16.0f, 0.5f, 1.0f, {{0.0f, 1.0f, 0.0f, 1.0f}}};

    NterpDepthState ds{true, true, NterpCompareOp::LESS};
    RasterFragCtx fctx{};

    uint32_t cov1 = nterp_rasterize_triangle(a, b, c, ds, tile, sample_frag_shader, &fctx);
    uint32_t cov2 = nterp_rasterize_triangle(a2, c2, d, ds, tile, sample_frag_shader, &fctx);

    // Exact 16x16 = 256 pixels covered with zero cracks and zero overlaps on shared diagonal!
    CHECK(cov1 + cov2 == 256u);
    CHECK(fctx.helper_lanes_seen > 0u); // Diagonal quads must spawn partial-quad helper lanes

    // Draw a farther triangle (z = 0.8 > 0.5) -> must be completely rejected by depth test
    NterpScreenVertex far_a{0.0f, 0.0f, 0.8f, 1.0f, {{0.0f, 0.0f, 1.0f, 1.0f}}};
    NterpScreenVertex far_b{16.0f, 0.0f, 0.8f, 1.0f, {{0.0f, 0.0f, 1.0f, 1.0f}}};
    NterpScreenVertex far_c{16.0f, 16.0f, 0.8f, 1.0f, {{0.0f, 0.0f, 1.0f, 1.0f}}};
    uint32_t cov_far = nterp_rasterize_triangle(far_a, far_b, far_c, ds, tile, sample_frag_shader, &fctx);
    CHECK(cov_far == 0u);

    // Verify resolved RGBA8 pixels in upper-right (Red) and lower-left (Green)
    uint8_t rgba8[16 * 16 * 4] = {};
    tile.resolve_to_rgba8(rgba8, 16 * 4);
    const uint8_t* ur = &rgba8[(2 * 16 + 13) * 4];
    const uint8_t* ll = &rgba8[(13 * 16 + 2) * 4];
    CHECK(ur[0] == 255 && ur[1] == 0 && ur[2] == 0);
    CHECK(ll[0] == 0 && ll[1] == 255 && ll[2] == 0);
}

int main() {
    test_ld_var_perspective_and_flat();
    test_texture_2d_mip_cube_shadow_gather();
    test_atest_blend_and_tile();
    test_2x2_quad_rasterizer_and_depth();
    std::printf("test_nterp_gfx_units: ALL CHECKS PASSED\n");
    return 0;
}
