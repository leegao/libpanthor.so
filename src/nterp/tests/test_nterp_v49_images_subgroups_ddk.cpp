#include "nterp/nterp.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "vulkend/vulkend_mem.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct FlatMem {
    static constexpr uint64_t kBase = 0x10000000ULL;
    std::vector<uint8_t> ram;

    explicit FlatMem(size_t sz = 0x200000u) : ram(sz, 0) {}

    static bool lookup_page_cb(void *ctx, uint32_t as_nr, uint64_t vpn,
                               vulkend_page_info_t *out_page) {
        (void)as_nr;
        auto *self = static_cast<FlatMem *>(ctx);
        uint64_t va = vpn << 12;
        if (!out_page || va < kBase || (va - kBase) + 4096u > self->ram.size()) {
            if (out_page) {
                std::memset(out_page, 0, sizeof(*out_page));
                out_page->valid = false;
                out_page->fault_level = 3u;
            }
            return false;
        }
        out_page->host_ptr = self->ram.data() + (va - kBase);
        out_page->phys_addr = va;
        out_page->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        out_page->cache_attr = 1u;
        out_page->valid = true;
        out_page->fault_level = 0u;
        return true;
    }

    static bool lookup_range_cb(void *ctx, uint32_t as_nr, uint64_t gpu_va,
                                size_t len, void **out_host_ptr,
                                uint32_t *out_perm_flags) {
        (void)as_nr;
        auto *self = static_cast<FlatMem *>(ctx);
        if (gpu_va < kBase || (gpu_va - kBase) + len > self->ram.size()) {
            return false;
        }
        if (out_host_ptr) *out_host_ptr = self->ram.data() + (gpu_va - kBase);
        if (out_perm_flags) *out_perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        return true;
    }

    struct vulkend_mem *make_vmem() {
        vulkend_mem_ops_t ops{};
        ops.lookup_page = lookup_page_cb;
        ops.lookup_range = lookup_range_cb;
        return vulkend_mem_create(&ops, this);
    }

    template <typename T>
    void write(uint64_t va, const T &v) {
        assert(va >= kBase && (va - kBase) + sizeof(T) <= ram.size());
        std::memcpy(ram.data() + (va - kBase), &v, sizeof(T));
    }

    template <typename T>
    T read(uint64_t va) const {
        assert(va >= kBase && (va - kBase) + sizeof(T) <= ram.size());
        T v{};
        std::memcpy(&v, ram.data() + (va - kBase), sizeof(T));
        return v;
    }
};

/* Test 1: DDK table==62 1-level RTD + SHADD.u64 + MOV_IMM + STORE.i32 */
void test_ddk_table62_shadd_mov_imm() {
    FlatMem mem;
    struct vulkend_mem *vmem = mem.make_vmem();
    assert(vmem != nullptr);

    const uint64_t srt_va = FlatMem::kBase + 0x1000ULL;
    const uint64_t buf_table_va = FlatMem::kBase + 0x2000ULL;
    const uint64_t ssbo_va = FlatMem::kBase + 0x4000ULL;

    /* RTD[4] points to buf_table_va (1-level direct lookup when table==62) */
    mem.write<uint64_t>(srt_va + 4ULL * 16ULL, buf_table_va);
    /* Buffer[0].Address at buf_table_va + 8 = ssbo_va */
    mem.write<uint64_t>(buf_table_va + 8ULL, ssbo_va);

    /* FAU: u0 = 0x3e000004 (table=62, entry=4), u1 = 8 (offset to Buffer[0].Address) */
    uint32_t fau[4] = {0x3e000004u, 8u, 0u, 0u};

    /* Shader (matching DDK r54p3 pattern):
     *   000: LD_PKA.i64 r0:r1 = *(rtd[4] + 8) = ssbo_va
     *   008: SHADD.u64  r0:r1 = r0:r1 + (r60 << 2)
     *   010: MOV_IMM.i32 r2 = 0x12345678
     *   018: IADD.u32   r2 = r2 + r60
     *   020: STORE.i32  *r0 = r2
     */
    const uint64_t code[] = {
        0x086a80f428008081ULL, /* LD_PKA.i64 dst=0, srcs=[u1, u0] */
        0x01a3c00020273c40ULL, /* SHADD.u64 dst=0, srcs=[r0, r60], swz=[0,8,0], shift=2 */
        0x0110c212345678c0ULL, /* MOV_IMM.i32 dst=2, imm1w=0x12345678 */
        0x00a0c20000003c42ULL, /* IADD.u32 dst=2, srcs=[r2, r60] */
        0x7861420218000040ULL, /* STORE.i32 dst=2, srcs=[r0], flow=end */
    };

    vulkend_dispatch_ctx_t dctx{};
    dctx.gpu_arch = 11u;
    dctx.wg_count[0] = 2u; dctx.wg_count[1] = 1u; dctx.wg_count[2] = 1u;
    dctx.wg_size[0] = 4u;  dctx.wg_size[1] = 1u;  dctx.wg_size[2] = 1u;
    dctx.code = reinterpret_cast<const uint8_t *>(code);
    dctx.code_bytes = sizeof(code);
    dctx.fau_words = fau;
    dctx.fau_word_count = 4u;
    dctx.srt_va = srt_va;
    dctx.mem = vmem;

    nterp::NterpVulkendAdapter adapter{};
    int rc = adapter.execute_dispatch(&dctx);
    assert(rc == 0);
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t got = mem.read<uint32_t>(ssbo_va + i * 4u);
        assert(got == 0x12345678u + i);
    }
    vulkend_mem_destroy(vmem);
    std::printf("  [OK] test_ddk_table62_shadd_mov_imm\n");
}

/* Test 2: Valhall compute preload registers (r55=ly<<16|lx, r56=lz, r59=wz) + WMASK + CLZ */
void test_preload_wmask_clz() {
    FlatMem mem;
    struct vulkend_mem *vmem = mem.make_vmem();
    assert(vmem != nullptr);

    const uint64_t srt_va = FlatMem::kBase + 0x1000ULL;
    const uint64_t tbl1_va = FlatMem::kBase + 0x2000ULL;
    const uint64_t out_va = FlatMem::kBase + 0x5000ULL;

    mem.write<uint64_t>(srt_va + 1ULL * 16ULL, tbl1_va);
    mem.write<uint64_t>(tbl1_va + 8ULL, out_va);

    /* wg=(1,1,2), ls=(2,4,1) -> 8 lanes per warp, active_mask=0xFF.
     * Each lane writes: r0 = r55.h0 (lx) + r55.h1*10 (ly*10) + r59*100 (wz*100) + WMASK*1000
     * Wait: verify WMASK(0xC1) == 0xFF and CLZ(0xFF) == 24 directly! */
    const uint64_t code[] = {
        0x0095c030000000c1ULL, /* WMASK.subgroup16 dst=0, src0=0xC1 -> 0xFF */
        0x0091c10000040000ULL, /* CLZ.u32 dst=1, src0=r0 -> 24 */
        0x00a0c20000003b37ULL, /* IADD.u32 dst=2, srcs=[r55, r59] -> ((ly<<16)|lx) + wz */
        0x00a0c30000000201ULL, /* IADD.u32 dst=3, srcs=[r1, r2] */
        0x00b4c40119c0c83cULL, /* LSHIFT.i32 dst=4, srcs=[r60, 0xC8(b2=2), 0] -> r60<<2 */
        0x086b86040000c444ULL, /* LEA_PKA dst=6, srcs=[r4, 0xC4(tbl=1,idx=0)] */
        0x7861430218000046ULL, /* STORE.i32 dst=3, srcs=[r6], flow=end */
    };

    vulkend_dispatch_ctx_t dctx{};
    dctx.gpu_arch = 11u;
    dctx.wg_count[0] = 1u; dctx.wg_count[1] = 1u; dctx.wg_count[2] = 1u;
    dctx.wg_size[0] = 2u;  dctx.wg_size[1] = 4u;  dctx.wg_size[2] = 1u;
    dctx.code = reinterpret_cast<const uint8_t *>(code);
    dctx.code_bytes = sizeof(code);
    dctx.srt_va = srt_va;
    dctx.mem = vmem;

    nterp::NterpVulkendAdapter adapter{};
    assert(adapter.execute_dispatch(&dctx) == 0);
    /* Lanes with global_x=0 (lx=0, ly=0..3) write to out[0]; last lane ly=3 writes 24 + (3<<16) */
    uint32_t v0 = mem.read<uint32_t>(out_va + 0u);
    uint32_t v1 = mem.read<uint32_t>(out_va + 4u);
    assert(v0 == 24u + (3u << 16));
    assert(v1 == 24u + (3u << 16) + 1u);
    vulkend_mem_destroy(vmem);
    std::printf("  [OK] test_preload_wmask_clz\n");
}

/* Test 3: LEA_ATTR_IMM + LD_ATTR_IMM + ST_CVT (DDK buffer copy pattern) */
void test_lea_ld_attr_st_cvt() {
    FlatMem mem;
    struct vulkend_mem *vmem = mem.make_vmem();
    assert(vmem != nullptr);

    const uint64_t srt_va = FlatMem::kBase + 0x1000ULL;
    const uint64_t attr_tbl_va = FlatMem::kBase + 0x2000ULL;
    const uint64_t buf_tbl_va = FlatMem::kBase + 0x3000ULL;
    const uint64_t src_va = FlatMem::kBase + 0x6000ULL;
    const uint64_t dst_va = FlatMem::kBase + 0x7000ULL;

    mem.write<uint64_t>(srt_va + 1ULL * 16ULL, attr_tbl_va);
    mem.write<uint64_t>(srt_va + 2ULL * 16ULL, buf_tbl_va);
    /* Buffer[0] = src_va, Buffer[1] = dst_va */
    mem.write<uint64_t>(buf_tbl_va + 8ULL, src_va);
    mem.write<uint64_t>(buf_tbl_va + 32ULL + 8ULL, dst_va);

    /* Attribute[0] = src RGBA32UI (fmt=157<<12, buf_tbl=2, buf_idx=0, stride=16) */
    uint32_t attr0[8] = {(157u << 22), 2u, 0u, 0u, 16u, 0u, 0u, 0u};
    uint32_t attr1[8] = {(157u << 22), 2u, 0u, 1u, 16u, 0u, 0u, 0u};
    for (int i = 0; i < 8; ++i) {
        mem.write<uint32_t>(attr_tbl_va + i * 4ULL, attr0[i]);
        mem.write<uint32_t>(attr_tbl_va + 32ULL + i * 4ULL, attr1[i]);
    }
    for (uint32_t i = 0; i < 16u; ++i) {
        mem.write<uint32_t>(src_va + i * 4ULL, 0xA0000000u + i);
    }

    const uint64_t code[] = {
        0x006784060011c03cULL, /* LEA_ATTR_IMM dst=4, tbl=1, idx=1, src0=r60 */
        0x086680083601c03cULL, /* LD_ATTR_IMM  dst=0, tbl=1, idx=0, src0=r60, vec4 u32 */
        0x78714048b6460044ULL, /* ST_CVT       dst=0, src0=r4:r5, src2=r6, vec4 u32, end */
    };

    vulkend_dispatch_ctx_t dctx{};
    dctx.gpu_arch = 11u;
    dctx.wg_count[0] = 1u; dctx.wg_count[1] = 1u; dctx.wg_count[2] = 1u;
    dctx.wg_size[0] = 4u;  dctx.wg_size[1] = 1u;  dctx.wg_size[2] = 1u;
    dctx.code = reinterpret_cast<const uint8_t *>(code);
    dctx.code_bytes = sizeof(code);
    dctx.srt_va = srt_va;
    dctx.mem = vmem;

    nterp::NterpVulkendAdapter adapter{};
    assert(adapter.execute_dispatch(&dctx) == 0);
    for (uint32_t i = 0; i < 16u; ++i) {
        assert(mem.read<uint32_t>(dst_va + i * 4ULL) == 0xA0000000u + i);
    }
    vulkend_mem_destroy(vmem);
    std::printf("  [OK] test_lea_ld_attr_st_cvt\n");
}

/* Test 4: LEA_TEX + ST_CVT storage image write (Linear 2D RAW32) */
void test_lea_tex_st_cvt() {
    FlatMem mem;
    struct vulkend_mem *vmem = mem.make_vmem();
    assert(vmem != nullptr);

    const uint64_t srt_va = FlatMem::kBase + 0x1000ULL;
    const uint64_t tex_tbl_va = FlatMem::kBase + 0x2000ULL;
    const uint64_t plane_va = FlatMem::kBase + 0x3000ULL;
    const uint64_t img_va = FlatMem::kBase + 0x8000ULL;

    mem.write<uint64_t>(srt_va + 1ULL * 16ULL, tex_tbl_va);
    /* Texture[0]: 4x4 Linear RAW32 (format=2<<12 -> raw32) */
    uint32_t tex[8] = {
        (2u << 22) | (2u << 4) | 2u,
        (3u << 16) | 3u, /* 4x4 (minus 1) */
        0u, 0u,
        static_cast<uint32_t>(plane_va & 0xFFFFFFFFULL),
        static_cast<uint32_t>(plane_va >> 32),
        0u, 0u
    };
    for (int i = 0; i < 8; ++i) mem.write<uint32_t>(tex_tbl_va + i * 4ULL, tex[i]);
    /* Generic Plane: clump_ord=2 (Linear), clump_fmt=2 (RAW32 = 4B), row_stride=16 */
    uint32_t plane[8] = {
        (2u << 24) | (2u << 8) | 0x13u,
        64u,
        static_cast<uint32_t>(img_va & 0xFFFFFFFFULL),
        static_cast<uint32_t>(img_va >> 32),
        16u, 0u, 64u, (3u << 16) | 3u
    };
    for (int i = 0; i < 8; ++i) mem.write<uint32_t>(plane_va + i * 4ULL, plane[i]);

    const uint64_t code[] = {
        0x0110c2deadbeefULL & ~0xFFULL | 0xC0ULL, /* MOV_IMM r2 = 0xdeadbeef (patched below) */
        0x0091c000000000c0ULL,                    /* MOV r0 = 0 (z=0) */
        0x0877842600c40037ULL,                    /* LEA_TEX dst=4, src0=r55(y<<16|x), src1=r0, src2=0xC4(tbl=1,idx=0) */
        0x7871420200460044ULL,                    /* ST_CVT  dst=2, src0=r4:r5, src2=r6, auto32, end */
    };
    uint64_t patched[4];
    std::memcpy(patched, code, sizeof(code));
    patched[0] = (0x0110c200000000c0ULL) | (0xCAFEBABEULL << 8);

    vulkend_dispatch_ctx_t dctx{};
    dctx.gpu_arch = 11u;
    dctx.wg_count[0] = 1u; dctx.wg_count[1] = 1u; dctx.wg_count[2] = 1u;
    dctx.wg_size[0] = 4u;  dctx.wg_size[1] = 4u;  dctx.wg_size[2] = 1u;
    dctx.code = reinterpret_cast<const uint8_t *>(patched);
    dctx.code_bytes = sizeof(patched);
    dctx.srt_va = srt_va;
    dctx.mem = vmem;

    nterp::NterpVulkendAdapter adapter{};
    assert(adapter.execute_dispatch(&dctx) == 0);
    for (uint32_t i = 0; i < 16u; ++i) {
        assert(mem.read<uint32_t>(img_va + i * 4ULL) == 0xCAFEBABEu);
    }
    vulkend_mem_destroy(vmem);
    std::printf("  [OK] test_lea_tex_st_cvt\n");
}

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

/* Test 5 (v55): Reusing the same srt_va across draws after mutating RTD/Buffer descriptors
 * must not serve stale cached buffer addresses (regression for DDK out_of_bounds_set_count_1024). */
void test_srt_cache_invalidation_same_va_reuse() {
    FlatMem mem;
    struct vulkend_mem *vmem = mem.make_vmem();
    CHECK(vmem != nullptr);

    const uint64_t srt_va   = FlatMem::kBase + 0x1000ULL;
    const uint64_t tbl_a_va = FlatMem::kBase + 0x2000ULL;
    const uint64_t tbl_b_va = FlatMem::kBase + 0x2040ULL;
    const uint64_t buf_a_va = FlatMem::kBase + 0x4000ULL;
    const uint64_t buf_b_va = FlatMem::kBase + 0x5000ULL;

    /* Buffer descriptors (32 bytes each; words 2..3 hold the 64-bit buffer VA). */
    mem.write<uint32_t>(tbl_a_va + 0u, 0x19u);
    mem.write<uint32_t>(tbl_a_va + 4u, 4u);
    mem.write<uint64_t>(tbl_a_va + 8u, buf_a_va);

    mem.write<uint32_t>(tbl_b_va + 0u, 0x19u);
    mem.write<uint32_t>(tbl_b_va + 4u, 4u);
    mem.write<uint64_t>(tbl_b_va + 8u, buf_b_va);

    mem.write<uint32_t>(buf_a_va, 0x11111111u);
    mem.write<uint32_t>(buf_b_va, 0x22222222u);

    /* RTD[4] initially points to tbl_a_va. */
    mem.write<uint64_t>(srt_va + 4ULL * 16ULL, tbl_a_va);

    /* Exact DDK fragment LD_PKA.i32 dst=0, srcs=[0 (0xC0), u1 (0x81)] with end flow. */
    const uint64_t code[] = {
        0x786a8082180081c0ULL, /* LD_PKA.i32 dst=0, srcs=[0, u1], flow=END */
    };

    nterp::NterpVulkendAdapter adapter{};
    nterp::NterpDecodedShader shader{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(code), sizeof(code), 11u, &shader) == 0);

    uint32_t fau[2] = {0u, 0x04000000u}; /* u1 = tbl=4, idx=0 */
    vulkend_dispatch_ctx_t dctx{};
    dctx.gpu_arch = 11u;
    dctx.srt_va = srt_va;
    dctx.fau_words = fau;
    dctx.fau_word_count = 2u;
    dctx.mem = vmem;

    nterp::NterpGfxStageCtx gfx_ctx{};
    gfx_ctx.stage = nterp::NterpGfxStageCtx::Stage::FRAGMENT;

    /* Draw 1: expect buf_a_va -> 0x11111111 */
    nterp::NterpVulkendAdapter::invalidate_descriptor_caches();
    nterp::NterpWarpState w1{};
    w1.init(11u, 4u); w1.active_mask = 0x1u; w1.fau_uniforms[0] = fau[0]; w1.fau_uniforms[1] = fau[1];
    CHECK(adapter.execute_graphics_warp(&dctx, shader, w1, &gfx_ctx) == 0);
    CHECK(w1.gpr[0][0] == 0x11111111u);

    /* Draw 2: mutate RTD[4] at the EXACT SAME srt_va to point to tbl_b_va -> 0x22222222 */
    mem.write<uint64_t>(srt_va + 4ULL * 16ULL, tbl_b_va);
    nterp::NterpVulkendAdapter::invalidate_descriptor_caches();
    nterp::NterpWarpState w2{};
    w2.init(11u, 4u); w2.active_mask = 0x1u; w2.fau_uniforms[0] = fau[0]; w2.fau_uniforms[1] = fau[1];
    CHECK(adapter.execute_graphics_warp(&dctx, shader, w2, &gfx_ctx) == 0);
    CHECK(w2.gpr[0][0] == 0x22222222u);

    vulkend_mem_destroy(vmem);
    std::printf("  [OK] test_srt_cache_invalidation_same_va_reuse\n");
}

} // namespace

int main() {
    std::printf("=== test_nterp_v49_images_subgroups_ddk ===\n");
    test_ddk_table62_shadd_mov_imm();
    test_preload_wmask_clz();
    test_lea_ld_attr_st_cvt();
    test_lea_tex_st_cvt();
    test_srt_cache_invalidation_same_va_reuse();
    std::printf("ALL PASSED\n");
    return 0;
}
