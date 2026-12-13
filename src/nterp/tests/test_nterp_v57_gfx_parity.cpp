/*
 * Regression tests for Checkpoint v57 ARM DDK r54p3 graphics parity fixes:
 *
 * 1. LD_VAR_SPECIAL var_kind == 3 (frag_z / gl_FragCoord.z):
 *    Observed in DDK r54p3 fragment shader for
 *    dEQP-VK.clipping.clip_volume.clipped.large_points:
 *      00: 68568132020030c0  LD_VAR_SPECIAL.f32 dst=r1, var_kind=3 (bits [14:12]=3)
 *    In Valhall (v9-v14), bits [14:12] of LD_VAR_SPECIAL select the special
 *    varying input: 0=frag_coord.xy, 1=point_coord, 2=frag_w, 3=frag_z (q.depth[l]).
 *
 * 2. NterpScreenVertex::point_size & aggregate-init preservation:
 *    kPosStride=128u + trailing point_size=1.0f lets existing aggregate
 *    initializers {x, y, z, inv_w, {{...}}} keep default point_size=1.0f while
 *    supporting gl_PointSize > 1.0f square rasterization.
 */

#include "nterp/nterp_gfx.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "vulkend/vulkend_mem.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace nterp;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

struct TestMem {
    static constexpr uint64_t kBase = 0x10000ULL;
    static constexpr size_t kSize = 64u * 1024u;
    std::vector<uint8_t> mem;
    TestMem() : mem(kSize, 0u) {}

    static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<TestMem *>(ctx);
        uint64_t va = vpn << 12;
        if (va < kBase || va + 4096u > kBase + kSize) return false;
        out->host_ptr = self->mem.data() + (va - kBase);
        out->phys_addr = va;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        out->cache_attr = 1u;
        out->valid = true;
        return true;
    }
};

float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

void test_ld_var_special_frag_z() {
    TestMem tm;
    vulkend_mem_ops_t ops{};
    ops.lookup_page = TestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &tm);
    CHECK(mem != nullptr);

    /* DDK r54p3 encoding: LD_VAR_SPECIAL.f32 dst=r1, var_kind=3 (frag_z) + NOP(end) */
    const uint64_t insns[2] = {
        0x68568132020030c0ULL,
        0x7800c00000000000ULL,
    };

    NterpVulkendAdapter adapter{};
    NterpDecodedShader shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(insns), sizeof(insns), 11u, &shader) == 0);

    NterpQuadContext quad{};
    quad.depth[0] = 0.125f;
    quad.depth[1] = 0.375f;
    quad.depth[2] = 0.625f;
    quad.depth[3] = 0.875f;

    NterpGfxStageCtx gfx_ctx{};
    gfx_ctx.stage = NterpGfxStageCtx::Stage::FRAGMENT;
    gfx_ctx.quad = &quad;

    NterpWarpState warp{};
    warp.active_mask = 0xFu;
    warp.pc = 0u;

    vulkend_dispatch_ctx_t dctx{};
    dctx.mem = mem;
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.wg_size[0] = 4u; dctx.wg_size[1] = 1u; dctx.wg_size[2] = 1u;
    dctx.wg_count[0] = 1u; dctx.wg_count[1] = 1u; dctx.wg_count[2] = 1u;

    int rc = adapter.execute_graphics_warp(&dctx, shader, warp, &gfx_ctx);
    CHECK(rc == 0);
    for (int l = 0; l < 4; ++l) {
        CHECK(std::fabs(bits_f32(warp.gpr[l][1]) - quad.depth[l]) < 1e-6f);
    }

    vulkend_mem_destroy(mem);
    std::printf("[PASS] test_ld_var_special_frag_z\n");
}

void test_screen_vertex_aggregate_and_point_size() {
    NterpScreenVertex v{10.0f, 20.0f, 0.5f, 1.0f, {{0}}};
    CHECK(v.x == 10.0f);
    CHECK(v.y == 20.0f);
    CHECK(v.z == 0.5f);
    CHECK(v.inv_w == 1.0f);
    CHECK(v.point_size == 1.0f);
    v.point_size = 12.0f;
    CHECK(v.point_size == 12.0f);
    std::printf("[PASS] test_screen_vertex_aggregate_and_point_size\n");
}

} // namespace

int main() {
    test_ld_var_special_frag_z();
    test_screen_vertex_aggregate_and_point_size();
    std::printf("[PASS] test_nterp_v57_gfx_parity\n");
    return 0;
}
