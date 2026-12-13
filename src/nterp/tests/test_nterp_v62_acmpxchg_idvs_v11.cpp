/*
 * Checkpoint v62 regression tests:
 *
 * 1. Valhall ACMPXCHG.i32 / ACMPXCHG.i64 staging-register operand order
 *    (M-62B: dEQP-VK.glsl.atomic_operations.comp_swap_unsigned_compute):
 *    Both Mesa PanVK (0x0120c8041fce004c) and Arm Mali DDK r54p3
 *    (cs_acmpxchg.log insn 11: 0x0920c2041fc4007a ATOM_RETURN.i32.compare.axchg)
 *    encode the input staging registers as:
 *      - i32: sr[0] = swap_val (new value), sr[1] = cmp_val (expected old value)
 *      - i64: sr[0:1] = swap_val,           sr[2:3] = cmp_val
 *    and write the previous memory value to sw (bits[21:16]).
 *
 * 2. Valhall v11 (Mali-G715, 0x1c0000) DDK r54p3 arch_until_overrides
 *    (M-62A: 15 Oracle D r54p3 probe encodings):
 *    Verifies all 15 previously-rejected real Mali DDK r54p3 encodings decode
 *    cleanly on arch=11 with NTERP_FAULT_NONE.
 *
 * 3. CSF RUN_IDVS r35 (first_index) + r36 (base_vertex) indexed draw addressing
 *    (M-62B: dEQP-VK.draw.renderpass.indirect_draw.indexed.indirect_draw.*):
 *    PanVK loads VkDrawIndexedIndirectCommand (indexCount, instanceCount,
 *    firstIndex, vertexOffset, firstInstance) directly into CSF r33..r37.
 *    Verifies that indexed draws read index_array_va + (r35 + i) * elem_size
 *    rather than ignoring r35.
 */

#include "nterp/nterp.h"
#include "nterp/nterp_gfx.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "nterp_csf_gfx.h"
#include "lifted_csffw.h"
#include "vulkend/vulkend_mem.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace nterp;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                        \
        }                                                                        \
    } while (0)

namespace {

struct TestMem {
    static constexpr uint64_t kBase = 0x10000ULL;
    static constexpr size_t kSize = 128u * 1024u;
    std::vector<uint8_t> mem;
    TestMem() : mem(kSize, 0u) {}

    void write16(uint64_t va, uint16_t v) {
        CHECK(va >= kBase && va + 2u <= kBase + kSize);
        std::memcpy(mem.data() + (va - kBase), &v, 2u);
    }
    void write32(uint64_t va, uint32_t v) {
        CHECK(va >= kBase && va + 4u <= kBase + kSize);
        std::memcpy(mem.data() + (va - kBase), &v, 4u);
    }
    void write64(uint64_t va, uint64_t v) {
        CHECK(va >= kBase && va + 8u <= kBase + kSize);
        std::memcpy(mem.data() + (va - kBase), &v, 8u);
    }
    uint32_t read32(uint64_t va) const {
        CHECK(va >= kBase && va + 4u <= kBase + kSize);
        uint32_t v = 0;
        std::memcpy(&v, mem.data() + (va - kBase), 4u);
        return v;
    }
    uint64_t read64(uint64_t va) const {
        CHECK(va >= kBase && va + 8u <= kBase + kSize);
        uint64_t v = 0;
        std::memcpy(&v, mem.data() + (va - kBase), 8u);
        return v;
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
        return true;
    }
};

static uint64_t encode_nop_end() {
    return 0x7800c00000000000ULL;
}

static void test_acmpxchg_i32_and_i64() {
    TestMem tm;
    vulkend_mem_ops_t ops{};
    ops.lookup_page = TestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &tm);
    CHECK(mem != nullptr);

    // Case 1: ACMPXCHG.i32 match using exact PanVK encoding 0x0120c8041fce004c
    // (@r14 = old, @r8 = swap, @r9 = cmp, [r12:r13] = addr)
    const uint64_t target32_va = TestMem::kBase + 0x1000ULL;
    tm.write32(target32_va, 0x58c437f8u);

    const uint64_t code32[2] = {
        0x0120c8041fce004cULL,
        encode_nop_end(),
    };

    NterpVulkendAdapter adapter{};
    adapter.invalidate_descriptor_caches();
    NterpDecodedShader shader32{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(code32), sizeof(code32), 11u, &shader32) == 0);

    vulkend_dispatch_ctx_t dctx{};
    dctx.mem = mem;
    dctx.as_nr = 0u;
    dctx.gpu_arch = 11u;
    dctx.wg_size[0] = 1u; dctx.wg_size[1] = 1u; dctx.wg_size[2] = 1u;
    dctx.wg_count[0] = 1u; dctx.wg_count[1] = 1u; dctx.wg_count[2] = 1u;

    NterpWarpState warp{};
    warp.num_lanes = 1u;
    warp.active_mask = 1u;
    warp.gpr[0][8] = 0x17de3778u;  // swap_val
    warp.gpr[0][9] = 0x58c437f8u;  // cmp_val (matches memory)
    warp.gpr[0][12] = static_cast<uint32_t>(target32_va & 0xFFFFFFFFu);
    warp.gpr[0][13] = static_cast<uint32_t>(target32_va >> 32);
    warp.gpr[0][14] = 0u;

    NterpGfxStageCtx dummy_gfx{};
    CHECK(adapter.execute_graphics_warp(&dctx, shader32, warp, &dummy_gfx) == 0);
    CHECK(warp.gpr[0][14] == 0x58c437f8u);
    CHECK(tm.read32(target32_va) == 0x17de3778u);

    // Case 2: ACMPXCHG.i32 mismatch (cmp_val != memory) leaves memory untouched and returns old.
    warp = NterpWarpState{};
    warp.num_lanes = 1u;
    warp.active_mask = 1u;
    warp.gpr[0][8] = 0xAABBCCDDu;  // swap_val
    warp.gpr[0][9] = 0x58c437f8u;  // cmp_val (stale; memory now holds 0x17de3778)
    warp.gpr[0][12] = static_cast<uint32_t>(target32_va & 0xFFFFFFFFu);
    warp.gpr[0][13] = static_cast<uint32_t>(target32_va >> 32);
    warp.gpr[0][14] = 0u;

    CHECK(adapter.execute_graphics_warp(&dctx, shader32, warp, &dummy_gfx) == 0);
    CHECK(warp.gpr[0][14] == 0x17de3778u);
    CHECK(tm.read32(target32_va) == 0x17de3778u);

    // Case 3: ACMPXCHG.i64 match & mismatch
    // Encode ACMPXCHG.i64: sr_in=r8 (r8:r9=swap, r10:r11=cmp), sr_out=r14:r15, addr=[r12:r13]
    const NterpOpMeta &m64 = kNterpOpMeta[NTERP_OP_ACMPXCHG_i64];
    uint64_t raw64 = m64.value;
    raw64 |= (8ULL << 40);    // staging_register_index = r8
    raw64 |= (14ULL << 16);   // staging_register_write_index = r14
    raw64 |= (12ULL << 0);    // src0 = r12:r13 (0x4c -> GPR r12)
    raw64 |= (0x40ULL << 0);  // GPR source bank prefix

    const uint64_t code64[2] = { raw64, encode_nop_end() };
    NterpDecodedShader shader64{};
    CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(code64), sizeof(code64), 11u, &shader64) == 0);

    const uint64_t target64_va = TestMem::kBase + 0x1010ULL;
    tm.write64(target64_va, 0x1122334455667788ULL);

    warp = NterpWarpState{};
    warp.num_lanes = 1u;
    warp.active_mask = 1u;
    warp.gpr[0][8] = 0xCAFEBABEu;  // swap lo
    warp.gpr[0][9] = 0xDEADBEEFu;  // swap hi
    warp.gpr[0][10] = 0x55667788u; // cmp lo
    warp.gpr[0][11] = 0x11223344u; // cmp hi
    warp.gpr[0][12] = static_cast<uint32_t>(target64_va & 0xFFFFFFFFu);
    warp.gpr[0][13] = static_cast<uint32_t>(target64_va >> 32);

    CHECK(adapter.execute_graphics_warp(&dctx, shader64, warp, &dummy_gfx) == 0);
    uint64_t ret64 = static_cast<uint64_t>(warp.gpr[0][14]) | (static_cast<uint64_t>(warp.gpr[0][15]) << 32);
    CHECK(ret64 == 0x1122334455667788ULL);
    CHECK(tm.read64(target64_va) == 0xDEADBEEFCAFEBABEULL);

    vulkend_mem_destroy(mem);
    std::printf("[PASS] ACMPXCHG.i32 & ACMPXCHG.i64 staging-register order (sr[0]=swap, sr[1]=cmp) verified.\n");
}

static void test_v11_r54p3_decoder_probes() {
    struct ProbeCase {
        uint64_t raw;
        uint16_t expected_op;
    };
    const ProbeCase cases[] = {
        { 0x0090ff0cc00a0044ULL, NTERP_OP_F16_TO_S32 },
        { 0x0090ff0cc01a0044ULL, NTERP_OP_F16_TO_U32 },
        { 0x00a0c000000bc040ULL, NTERP_OP_HADD_u32 },
        { 0x0091ff00000a0044ULL, NTERP_OP_IABS_v4s8 },
        { 0x0090ff0000050044ULL, NTERP_OP_S16_TO_F32 },
        { 0x0090ff0000010044ULL, NTERP_OP_S8_TO_F32 },
        { 0x0090ff0000150044ULL, NTERP_OP_U16_TO_F32 },
        { 0x0090ff0000110044ULL, NTERP_OP_U8_TO_F32 },
        { 0x0090ff0ce00e0044ULL, NTERP_OP_V2F16_TO_V2S16 },
        { 0x0090ff0ce01e0044ULL, NTERP_OP_V2F16_TO_V2U16 },
        { 0x00a5ff0c00044445ULL, NTERP_OP_V2F32_TO_V2F16 },
        { 0x0090ff2c00070044ULL, NTERP_OP_V2S16_TO_V2F16 },
        { 0x0090ff4000030044ULL, NTERP_OP_V2S8_TO_V2F16 },
        { 0x0090ff2c00170044ULL, NTERP_OP_V2U16_TO_V2F16 },
        { 0x0090ff4000130044ULL, NTERP_OP_V2U8_TO_V2F16 },
    };
    for (const auto &c : cases) {
        NterpInsn insn{};
        NterpFault flt = nterp_decode(c.raw, 11u, &insn);
        CHECK(flt == NTERP_FAULT_NONE);
        CHECK(insn.opcode == c.expected_op);
    }
    std::printf("[PASS] All 15 Valhall v11 (Mali-G715) DDK r54p3 probe encodings decoded with 0 gaps.\n");
}

static void test_run_idvs_first_index_r35() {
    TestMem tm;
    vulkend_mem_ops_t ops{};
    ops.lookup_page = TestMem::lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &tm);
    CHECK(mem != nullptr);

    const uint64_t tiler_va = TestMem::kBase + 0x2000ULL;
    const uint64_t idx_va   = TestMem::kBase + 0x3000ULL;
    const uint64_t pos_va   = TestMem::kBase + 0x4000ULL;
    const uint64_t frag_va  = TestMem::kBase + 0x4200ULL;
    const uint64_t fbd_va   = TestMem::kBase + 0x5000ULL;
    const uint64_t log_va   = TestMem::kBase + 0x6000ULL;

    const uint16_t ibuf[8] = { 0, 0, 1, 2, 3, 4, 5, 6 };
    for (int i = 0; i < 8; ++i) tm.write16(idx_va + i * 2u, ibuf[i]);

    auto enc_iadd_u32 = [](uint8_t dst, uint8_t s0, uint8_t s1) -> uint64_t {
        const NterpOpMeta &m = kNterpOpMeta[NTERP_OP_IADD_u32];
        uint64_t r = m.value;
        r |= (static_cast<uint64_t>(dst) << 40) | (3ULL << 46);
        r |= (static_cast<uint64_t>(s0) << 0) | (static_cast<uint64_t>(s1) << 8);
        return r;
    };
    auto enc_mov_i32 = [](uint8_t dst, uint8_t s0) -> uint64_t {
        const NterpOpMeta &m = kNterpOpMeta[NTERP_OP_MOV_i32];
        uint64_t r = m.value;
        r |= (static_cast<uint64_t>(dst) << 40) | (3ULL << 46);
        r |= (static_cast<uint64_t>(s0) << 0);
        return r;
    };
    auto enc_store_i32 = [](uint8_t sr, uint8_t addr_reg) -> uint64_t {
        const NterpOpMeta &m = kNterpOpMeta[NTERP_OP_STORE_i32];
        uint64_t r = m.value;
        r |= (static_cast<uint64_t>(sr) << 40);
        r |= (static_cast<uint64_t>(0x40u | addr_reg) << 0);
        r |= (0xFULL << 59); // flow = end
        return r;
    };

    const uint64_t pos_code[5] = {
        enc_iadd_u32(2u, 0x40u | 60u, 0x40u | 60u),  // r2 = r60 * 2
        enc_iadd_u32(2u, 0x40u | 2u, 0x40u | 2u),    // r2 = r60 * 4
        enc_iadd_u32(0u, 0x80u, 0x40u | 2u),         // r0 = u0 + r2
        enc_mov_i32(1u, 0x81u),                      // r1 = u1
        enc_store_i32(60u, 0u),                      // *(uint32_t*)(log_va + r60*4) = r60
    };
    for (int i = 0; i < 5; ++i) tm.write64(pos_va + i * 8u, pos_code[i]);
    tm.write64(frag_va, encode_nop_end());

    const uint64_t fau_va = TestMem::kBase + 0x4400ULL;
    tm.write32(fau_va + 0u, static_cast<uint32_t>(log_va & 0xFFFFFFFFu));
    tm.write32(fau_va + 4u, static_cast<uint32_t>(log_va >> 32));

    tm.write32(fbd_va + 8u * 4u, (7u << 16) | 7u);
    tm.write32(fbd_va + 10u * 4u, (7u << 16) | 7u);
    tm.write64(fbd_va + 14u * 4u, tiler_va);

    nterp_csf_gfx_clear_queues();

    auto queue_draw = [&](uint32_t first_index) {
        csffw_emu_state st{};
        st.cshwif_regs[8]  = static_cast<uint32_t>(fau_va & 0xFFFFFFFFu);
        st.cshwif_regs[9]  = (1u << 24) | static_cast<uint32_t>(fau_va >> 32);
        st.cshwif_regs[32] = 0u;           // first_vertex
        st.cshwif_regs[33] = 3u;           // index_count
        st.cshwif_regs[34] = 1u;           // instance_count
        st.cshwif_regs[35] = first_index;  // first_index (r35)
        st.cshwif_regs[36] = 10u;          // base_vertex (r36)
        st.cshwif_regs[37] = 0u;           // base_instance (r37)
        st.cshwif_regs[39] = sizeof(ibuf); // index_array_size
        st.cshwif_regs[40] = static_cast<uint32_t>(tiler_va & 0xFFFFFFFFu);
        st.cshwif_regs[41] = static_cast<uint32_t>(tiler_va >> 32);
        st.cshwif_regs[42] = 0u;
        st.cshwif_regs[43] = (7u << 16) | 7u;
        st.cshwif_regs[54] = static_cast<uint32_t>(idx_va & 0xFFFFFFFFu);
        st.cshwif_regs[55] = static_cast<uint32_t>(idx_va >> 32);
        st.cshwif_regs[56] = (2u << 8) | 8u; // idx_type=U16 (2), mode=TRIANGLES (8)

        MaliCsfGpuRunInfo info{};
        info.insn = 0x0600000000000000ULL;
        valhall_decoded_dispatch dec{};
        dec.shader_va = pos_va;
        dec.frag_shader_va = frag_va;
        CHECK(nterp_csf_gfx_queue_idvs(&st, &info, &dec, mem, 0));
    };

    queue_draw(2u); // visits indices[2..4] = {1,2,3} + 10 -> {11, 12, 13}
    queue_draw(5u); // visits indices[5..7] = {4,5,6} + 10 -> {14, 15, 16}

    CHECK(nterp_csf_gfx_exec_fragment(mem, 0u, fbd_va, 0));

    CHECK(tm.read32(log_va + 10u * 4u) == 0u);
    CHECK(tm.read32(log_va + 11u * 4u) == 11u);
    CHECK(tm.read32(log_va + 12u * 4u) == 12u);
    CHECK(tm.read32(log_va + 13u * 4u) == 13u);
    CHECK(tm.read32(log_va + 14u * 4u) == 14u);
    CHECK(tm.read32(log_va + 15u * 4u) == 15u);
    CHECK(tm.read32(log_va + 16u * 4u) == 16u);

    vulkend_mem_destroy(mem);
    std::printf("[PASS] RUN_IDVS r35 (first_index) + r36 (base_vertex) indexed draw addressing verified.\n");
}

} // namespace

int main() {
    test_acmpxchg_i32_and_i64();
    test_v11_r54p3_decoder_probes();
    test_run_idvs_first_index_r35();
    std::printf("ALL test_nterp_v62_acmpxchg_idvs_v11 PASSED\n");
    return 0;
}
