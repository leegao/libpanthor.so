#include "nterp/nterp_csf_bridge.h"
#include "nterp_decode_gen.h"
#include "nterp_isa_tables_gen.h"
#include "valhall_exec.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            return 1;                                                             \
        }                                                                         \
    } while (0)

namespace {

struct FakeGuestMem {
    std::unordered_map<uint64_t, std::vector<uint8_t>> pages;

    void map_page(uint64_t va) {
        uint64_t page_va = va & ~0xFFFULL;
        if (pages.find(page_va) == pages.end()) {
            pages[page_va].assign(4096u, 0u);
        }
    }

    void write(uint64_t va, const void *src, size_t n) {
        const auto *p = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < n; ++i) {
            uint64_t a = va + i;
            map_page(a);
            pages[a & ~0xFFFULL][a & 0xFFFULL] = p[i];
        }
    }

    void read(uint64_t va, void *dst, size_t n) const {
        auto *p = static_cast<uint8_t *>(dst);
        for (size_t i = 0; i < n; ++i) {
            uint64_t a = va + i;
            auto it = pages.find(a & ~0xFFFULL);
            p[i] = (it != pages.end()) ? it->second[a & 0xFFFULL] : 0u;
        }
    }

    static void *translate_cb(uint64_t va, size_t /*size*/, void *user) {
        auto *self = static_cast<FakeGuestMem *>(user);
        auto it = self->pages.find(va & ~0xFFFULL);
        if (it == self->pages.end()) return nullptr;
        return it->second.data() + (va & 0xFFFULL);
    }
};

uint64_t encode_op(nterp::NterpOpcode op, uint8_t dst, uint8_t src0, uint8_t src1,
                   uint32_t imm32, uint8_t flow) {
    const nterp::NterpOpMeta &m = nterp::kNterpOpMeta[op];
    uint64_t raw = m.value | m.reserved_one;
    raw &= ~m.reserved_zero;
    for (uint8_t r = 0; r < m.restrict_count; ++r) {
        const auto &rr = nterp::kNterpRestrictRules[m.restrict_start + r];
        uint32_t legal = static_cast<uint32_t>(__builtin_ctzll(rr.allowed_mask));
        uint64_t fmask = (1ULL << rr.width) - 1ULL;
        raw = (raw & ~(fmask << rr.pos)) | ((static_cast<uint64_t>(legal) & fmask) << rr.pos);
    }
    if (m.dst_w > 0 && m.dst_pos < 64u) {
        uint64_t dmask = (1ULL << m.dst_w) - 1ULL;
        raw = (raw & ~(dmask << m.dst_pos)) | ((static_cast<uint64_t>(dst) & dmask) << m.dst_pos);
    }
    if (m.num_srcs >= 1u && m.src_pos[0] < 64u) {
        raw = (raw & ~(0xFFULL << m.src_pos[0])) | (static_cast<uint64_t>(src0) << m.src_pos[0]);
    }
    if (m.num_srcs >= 2u && m.src_pos[1] < 64u) {
        raw = (raw & ~(0xFFULL << m.src_pos[1])) | (static_cast<uint64_t>(src1) << m.src_pos[1]);
    }
    if (m.imm_w > 0 && m.imm_pos < 64u) {
        uint64_t mask = (m.imm_w == 64u) ? ~0ULL : ((1ULL << m.imm_w) - 1ULL);
        raw = (raw & ~(mask << m.imm_pos)) | ((static_cast<uint64_t>(imm32) & mask) << m.imm_pos);
    } else if (imm32 != 0u) {
        raw = (raw & ~(0xFFFFFFFFULL << 8)) | (static_cast<uint64_t>(imm32) << 8);
    }
    if (m.flow_pos < 64u) {
        raw = (raw & ~(0xFULL << m.flow_pos)) | ((static_cast<uint64_t>(flow) & 0xFULL) << m.flow_pos);
    }
    raw = (raw & ~m.mask) | m.value;
    raw = (raw | m.reserved_one) & ~m.reserved_zero;
    return raw;
}

void write_spd(FakeGuestMem &mem, uint64_t spd_va, uint64_t shader_va) {
    uint32_t spd[8] = {};
    spd[2] = static_cast<uint32_t>(shader_va & 0xFFFFFFFFu);
    spd[3] = static_cast<uint32_t>(shader_va >> 32);
    mem.write(spd_va, spd, sizeof(spd));
}

int test_decoder_dst_and_swizzle_fields() {
    using namespace nterp;
    // Regression for v48 Task E0: dest_register_index & staging_register_index must populate dst_pos
    CHECK(kNterpOpMeta[NTERP_OP_IADD_u64_V11_14_1].dst_pos < 64u);
    CHECK(kNterpOpMeta[NTERP_OP_LOAD_i32].dst_pos < 64u);
    CHECK(kNterpOpMeta[NTERP_OP_STORE_i32].dst_pos < 64u);
    CHECK(kNterpOpMeta[NTERP_OP_LEA_PKA].dst_pos < 64u);
    CHECK(kNterpOpMeta[NTERP_OP_ICMP_u32].dst_pos < 64u);
    CHECK(kNterpOpMeta[NTERP_OP_CSEL_u32].dst_pos < 64u);

    uint64_t raw_add = encode_op(NTERP_OP_IADD_u64_V11_14_1, 14, 60, 0x80 /* u0 */, 0, 0);
    NterpInsn insn{};
    CHECK(nterp_decode(raw_add, 11, &insn) == NTERP_FAULT_NONE);
    CHECK(insn.opcode == NTERP_OP_IADD_u64_V11_14_1);
    CHECK(insn.dst == 14u);

    uint64_t raw_ld = encode_op(NTERP_OP_LOAD_i32, 8, 14, 0, 0, 0);
    CHECK(nterp_decode(raw_ld, 11, &insn) == NTERP_FAULT_NONE);
    CHECK(insn.opcode == NTERP_OP_LOAD_i32);
    CHECK(insn.dst == 8u);
    return 0;
}

int test_live_csf_compute_fau_and_iadd64() {
    using namespace nterp;
    FakeGuestMem mem;
    const uint64_t kShaderVa = 0x10000ULL;
    const uint64_t kFauVa    = 0x20000ULL;
    const uint64_t kSrcVa    = 0x30000ULL;
    const uint64_t kDstVa    = 0x40000ULL;
    const uint64_t kSpdVa    = 0x50000ULL;

    uint32_t src_data[16];
    for (uint32_t i = 0; i < 16; ++i) src_data[i] = 0x1000u + i;
    mem.write(kSrcVa, src_data, sizeof(src_data));
    mem.map_page(kDstVa);

    // FAU slots: u0:u1 = kSrcVa, u2:u3 = kDstVa
    uint32_t fau[4] = {
        static_cast<uint32_t>(kSrcVa & 0xFFFFFFFFu), static_cast<uint32_t>(kSrcVa >> 32),
        static_cast<uint32_t>(kDstVa & 0xFFFFFFFFu), static_cast<uint32_t>(kDstVa >> 32),
    };
    mem.write(kFauVa, fau, sizeof(fau));

    const uint64_t insns[] = {
        encode_op(NTERP_OP_IADD_u32,     4, 60, 60, 0, 0),              // r4 = global_x * 2
        encode_op(NTERP_OP_IADD_u32,     4,  4,  4, 0, 0),              // r4 = global_x * 4 (r5 == 0)
        encode_op(NTERP_OP_IADD_u64_V11_14_1,     6,  4, 0x80 /* u0:u1 */, 0, 0),// r6:r7 = src_va + byte_off
        encode_op(NTERP_OP_LOAD_i32,     8,  6,  0, 0, 0),              // r8 = src[global_x]
        encode_op(NTERP_OP_IADD_IMM_i32, 8,  8,  0, 0x100u, 0),         // r8 += 0x100
        encode_op(NTERP_OP_IADD_u64_V11_14_1,    10,  4, 0x82 /* u2:u3 */, 0, 0),// r10:r11 = dst_va + byte_off
        encode_op(NTERP_OP_STORE_i32,    8, 10,  0, 0, 8 /* END */),
    };
    mem.write(kShaderVa, insns, sizeof(insns));
    write_spd(mem, kSpdVa, kShaderVa);

    struct csffw_emu_state st{};
    st.translate_va_fn = FakeGuestMem::translate_cb;
    st.translate_va_user = &mem;
    // r08:r09 = FAU VA | (2 64-bit slots << 56)
    uint64_t raw_fau = kFauVa | (2ULL << 56);
    st.cshwif_regs[8] = static_cast<uint32_t>(raw_fau & 0xFFFFFFFFu);
    st.cshwif_regs[9] = static_cast<uint32_t>(raw_fau >> 32);
    st.cshwif_regs[33] = 15u; // ls=(16,1,1)
    st.cshwif_regs[36] = 1u;
    st.cshwif_regs[37] = 1u;
    st.cshwif_regs[38] = 1u;

    MaliCsfGpuRunInfo info{};
    info.opcode = 0x04u; // RUN_COMPUTE
    info.spd_va = kSpdVa;
    info.wg_x = 1u;
    info.wg_y = 1u;
    info.wg_z = 1u;

    nterp_csf_bridge_reset_stats();
    nterp_csf_bridge_install("nterp");
    valhall_exec_on_gpu_run(&st, &info, nullptr);

    nterp_csf_bridge_stats_t stats{};
    nterp_csf_bridge_get_stats(&stats);
    CHECK(stats.compute_dispatches == 1u);
    CHECK(stats.compute_executed_ok == 1u);
    CHECK(stats.compute_fallbacks == 0u);

    uint32_t dst_data[16] = {};
    mem.read(kDstVa, dst_data, sizeof(dst_data));
    for (uint32_t i = 0; i < 16; ++i) {
        CHECK(dst_data[i] == (0x1100u + i));
    }
    return 0;
}

int test_live_csf_2d_srt_and_lea_pka() {
    using namespace nterp;
    FakeGuestMem mem;
    const uint64_t kShaderVa = 0x11000ULL;
    const uint64_t kSrtVa    = 0x21000ULL;
    const uint64_t kTableVa  = 0x22000ULL;
    const uint64_t kSsboVa   = 0x31000ULL;
    const uint64_t kSpdVa    = 0x51000ULL;

    mem.map_page(kSsboVa);

    // 16-byte Resource Table Descriptor at kSrtVa: bits [55:0] = kTableVa
    uint64_t rtd[2] = { kTableVa, 0ULL };
    mem.write(kSrtVa, rtd, sizeof(rtd));

    // 32-byte Buffer Descriptor at kTableVa: words[2..3] = kSsboVa
    uint32_t buf_desc[8] = {};
    buf_desc[0] = 1u;
    buf_desc[1] = 256u;
    buf_desc[2] = static_cast<uint32_t>(kSsboVa & 0xFFFFFFFFu);
    buf_desc[3] = static_cast<uint32_t>(kSsboVa >> 32);
    mem.write(kTableVa, buf_desc, sizeof(buf_desc));

    const uint64_t insns[] = {
        encode_op(NTERP_OP_LEA_PKA,      2, 0, 0, 0, 0),
        encode_op(NTERP_OP_IADD_IMM_i32, 4, 0, 0, 0xCAFEBABEu, 0),
        encode_op(NTERP_OP_STORE_i32,    4, 2, 0, 0, 8 /* END */),
    };
    mem.write(kShaderVa, insns, sizeof(insns));
    write_spd(mem, kSpdVa, kShaderVa);

    struct csffw_emu_state st{};
    st.translate_va_fn = FakeGuestMem::translate_cb;
    st.translate_va_user = &mem;
    // Live PanVK leaves info.srdt_va == 0 on RUN_COMPUTE and passes SRT in r00:r01
    uint64_t raw_srt = kSrtVa | 1ULL;
    st.cshwif_regs[0] = static_cast<uint32_t>(raw_srt & 0xFFFFFFFFu);
    st.cshwif_regs[1] = static_cast<uint32_t>(raw_srt >> 32);
    st.cshwif_regs[33] = 0u; // ls=(1,1,1)

    MaliCsfGpuRunInfo info{};
    info.opcode = 0x04u;
    info.spd_va = kSpdVa;
    info.srdt_va = 0ULL; // Explicitly 0 to verify r00:r01 fallback
    info.wg_x = 1u;
    info.wg_y = 1u;
    info.wg_z = 1u;

    nterp_csf_bridge_reset_stats();
    nterp_csf_bridge_install("nterp");
    valhall_exec_on_gpu_run(&st, &info, nullptr);

    nterp_csf_bridge_stats_t stats{};
    nterp_csf_bridge_get_stats(&stats);
    CHECK(stats.compute_executed_ok == 1u);

    uint32_t got = 0;
    mem.read(kSsboVa, &got, sizeof(got));
    CHECK(got == 0xCAFEBABEu);
    return 0;
}

int test_budget_guard_and_off_fallback() {
    using namespace nterp;
    FakeGuestMem mem;
    const uint64_t kShaderVa = 0x12000ULL;
    const uint64_t kSpdVa    = 0x52000ULL;
    const uint64_t insns[] = {
        encode_op(NTERP_OP_NOP, 0, 0, 0, 0, 8 /* END */),
    };
    mem.write(kShaderVa, insns, sizeof(insns));
    write_spd(mem, kSpdVa, kShaderVa);

    struct csffw_emu_state st{};
    st.translate_va_fn = FakeGuestMem::translate_cb;
    st.translate_va_user = &mem;
    st.cshwif_regs[33] = 63u; // ls=(64,1,1)

    MaliCsfGpuRunInfo info{};
    info.opcode = 0x04u;
    info.spd_va = kSpdVa;
    info.wg_x = 65536u; // 65536 * 64 = 4194304 > default 2097152 budget
    info.wg_y = 1u;
    info.wg_z = 1u;

    nterp_csf_bridge_reset_stats();
    nterp_csf_bridge_install("nterp");
    valhall_exec_on_gpu_run(&st, &info, nullptr);

    nterp_csf_bridge_stats_t stats{};
    nterp_csf_bridge_get_stats(&stats);
    CHECK(stats.compute_dispatches == 1u);
    CHECK(stats.compute_budget_skipped == 1u);
    CHECK(stats.compute_executed_ok == 0u);

    // Disable bridge and verify hook is bypassed cleanly
    nterp_csf_bridge_install("off");
    info.wg_x = 1u;
    st.cshwif_regs[33] = 0u;
    valhall_exec_on_gpu_run(&st, &info, nullptr);
    nterp_csf_bridge_get_stats(&stats);
    CHECK(stats.compute_dispatches == 1u);

    nterp_csf_bridge_install("nterp");
    return 0;
}

} // namespace

int test_csf_tlb_remap_aba_invalidation() {
    /* Regression test for Checkpoint v58 M-58C (PanVK [042] export_multiple_times_temporary):
     * CsfMemCtx is stack-allocated inside csf_vulkend_hook_cb(), so back-to-back dispatches
     * on the same worker thread reuse the exact same stack pointer (&mctx). Keying the
     * thread-local 1024-entry TLB by a monotonic generation counter (instead of raw &mctx)
     * ensures that unmapping and remapping a GPU VA to a different host page never reads
     * stale host memory from the prior dispatch. */
    using namespace nterp;
    FakeGuestMem mem_a;
    FakeGuestMem mem_b;
    const uint64_t kShaderVa = 0x13000ULL;
    const uint64_t kSpdVa    = 0x53000ULL;
    const uint64_t kFauVa    = 0x7ffffff97080ULL;
    const uint64_t kSsboVa   = 0x63000ULL;

    /* Simple shader: r0 = FAU[0] (u0), r2:r3 = FAU[2..3] (u2:u3 = kSsboVa); STORE.i32 [r2:r3], r0 */
    const uint64_t insns[] = {
        encode_op(NTERP_OP_IADD_IMM_i32, 0, 0x80u /* u0 */, 0, 0, 0),
        encode_op(NTERP_OP_IADD_IMM_i32, 2, 0x82u /* u2 = ssbo lo */, 0, 0, 0),
        encode_op(NTERP_OP_IADD_IMM_i32, 3, 0x83u /* u3 = ssbo hi */, 0, 0, 0),
        encode_op(NTERP_OP_STORE_i32, 0, 2, 0, 0, 8 /* END */),
    };
    for (FakeGuestMem *m : {&mem_a, &mem_b}) {
        m->write(kShaderVa, insns, sizeof(insns));
        write_spd(*m, kSpdVa, kShaderVa);
    }

    uint32_t fau_a[4] = { 0x11112222u, 0u, static_cast<uint32_t>(kSsboVa), static_cast<uint32_t>(kSsboVa >> 32) };
    uint32_t fau_b[4] = { 0x33334444u, 0u, static_cast<uint32_t>(kSsboVa), static_cast<uint32_t>(kSsboVa >> 32) };
    mem_a.write(kFauVa, fau_a, sizeof(fau_a));
    mem_b.write(kFauVa, fau_b, sizeof(fau_b));
    uint32_t zero = 0u;
    mem_a.write(kSsboVa, &zero, sizeof(zero));
    mem_b.write(kSsboVa, &zero, sizeof(zero));

    struct RemapCtx {
        FakeGuestMem *active;
        static void *translate_cb(uint64_t va, size_t len, void *u) {
            return FakeGuestMem::translate_cb(va, len, static_cast<RemapCtx *>(u)->active);
        }
    } rctx{ &mem_a };

    struct csffw_emu_state st{};
    st.translate_va_fn = RemapCtx::translate_cb;
    st.translate_va_user = &rctx;
    st.cshwif_regs[8] = static_cast<uint32_t>(kFauVa & 0xFFFFFFFFu);
    st.cshwif_regs[9] = static_cast<uint32_t>((kFauVa >> 32) & 0xFFFFu) | (2u << 24); /* 2 x 64-bit FAU slots = 4 u32 */
    st.cshwif_regs[33] = 0u; /* ls=(1,1,1) */

    MaliCsfGpuRunInfo info{};
    info.opcode = 0x04u;
    info.spd_va = kSpdVa;
    info.wg_x = 1u; info.wg_y = 1u; info.wg_z = 1u;

    nterp_csf_bridge_install("nterp");
    valhall_exec_on_gpu_run(&st, &info, nullptr);

    uint32_t out_a = 0u;
    mem_a.read(kSsboVa, &out_a, sizeof(out_a));
    CHECK(out_a == 0x11112222u);

    /* Remap the exact same GPU VA (kFauVa) to a different host backing (mem_b) and dispatch again. */
    rctx.active = &mem_b;
    nterp_csf_bridge_invalidate_tlb();
    valhall_exec_on_gpu_run(&st, &info, nullptr);

    uint32_t out_b = 0u;
    mem_b.read(kSsboVa, &out_b, sizeof(out_b));
    CHECK(out_b == 0x33334444u);
    return 0;
}

int main() {
    if (test_decoder_dst_and_swizzle_fields() != 0) return 1;
    if (test_live_csf_compute_fau_and_iadd64() != 0) return 1;
    if (test_live_csf_2d_srt_and_lea_pka() != 0) return 1;
    if (test_budget_guard_and_off_fallback() != 0) return 1;
    if (test_csf_tlb_remap_aba_invalidation() != 0) return 1;
    std::printf("test_nterp_csf_live_bridge: PASS (5/5)\n");
    return 0;
}
