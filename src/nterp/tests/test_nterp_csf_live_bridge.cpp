#include "nterp/nterp_vulkend_adapter.h"
#include "nterp/nterp_csf_bridge.h"
#include "../src/nterp_csf_gfx.h"
#include "nterp_decode_gen.h"
#include "nterp_isa_tables_gen.h"
#include "valhall_exec.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
        if (m.dest_width_w == 2u && rr.pos == m.dest_width_pos &&
            (rr.allowed_mask & (1ULL << 3))) {
            legal = 3u;
        }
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

static int test_live_csf_graphics_vulkend_routing_and_rollback() {
    using namespace nterp;
    FakeGuestMem mem;
    const uint64_t kTilerVa   = 0x70000ULL;
    const uint64_t kFbdVa     = 0x71000ULL;
    const uint64_t kPosSpdVa  = 0x72000ULL;
    const uint64_t kFragSpdVa = 0x72100ULL;
    const uint64_t kPosVa     = 0x73000ULL;
    const uint64_t kFragVa    = 0x73100ULL;
    const uint64_t kPosFauVa  = 0x73200ULL;
    const uint64_t kVbVa      = 0x73400ULL;
    const uint64_t kFbVa      = 0x74000ULL;
    const uint32_t kW = 8u, kH = 8u;

    const float verts[12] = {
        -1.0f, -1.0f, 0.0f, 1.0f,
         3.0f, -1.0f, 0.0f, 1.0f,
        -1.0f,  3.0f, 0.0f, 1.0f,
    };
    mem.write(kVbVa, verts, sizeof(verts));

    const uint32_t pos_fau[4] = {
        static_cast<uint32_t>(kVbVa & 0xFFFFFFFFu),
        static_cast<uint32_t>(kVbVa >> 32),
        static_cast<uint32_t>(0x00FF000000000000ULL & 0xFFFFFFFFu),
        static_cast<uint32_t>(0x00FF000000000000ULL >> 32),
    };
    mem.write(kPosFauVa, pos_fau, sizeof(pos_fau));

    const uint64_t pos_insns[] = {
        0x00a0440000003c3cULL, /* IADD.u32 r4, r60, r60 (2*vid) */
        0x00a0440000000404ULL, /* IADD.u32 r4, r4, r4   (4*vid) */
        0x00a0440000000404ULL, /* IADD.u32 r4, r4, r4   (8*vid) */
        0x00a0440000000404ULL, /* IADD.u32 r4, r4, r4   (16*vid) */
        0x01a3c60000008004ULL, /* IADD.u64 r6:r7, r4, u0:u1 (kVbVa + 16*vid) */
        0x0060800218000006ULL, /* LOAD.i32 r0, [r6:r7 + 0] */
        0x0060810218000406ULL, /* LOAD.i32 r1, [r6:r7 + 4] */
        0x0060820218000806ULL, /* LOAD.i32 r2, [r6:r7 + 8] */
        0x0060830218000c06ULL, /* LOAD.i32 r3, [r6:r7 + 12] */
        0x0091ca000000003bULL, /* MOV.i32 r10, r59 */
        0x01a3c8000000820aULL, /* IADD.u64 r8:r9, r59, u2:u3 (0x00FF000000000000ULL + vi*kPosStride) */
        0x0061400218000008ULL, /* STORE.i32 r0, [r8:r9 + 0] */
        0x0061410218000408ULL, /* STORE.i32 r1, [r8:r9 + 4] */
        0x0061420218000808ULL, /* STORE.i32 r2, [r8:r9 + 8] */
        0x4061430218000c08ULL, /* STORE.i32 r3, [r8:r9 + 12] (END) */
    };
    mem.write(kPosVa, pos_insns, sizeof(pos_insns));

    const uint64_t frag_insns[] = {
        0x0091c000000000d0ULL,
        0x0091c100000000c0ULL,
        0x0091c200000000d0ULL,
        0x4891c300000000d0ULL,
        0x787f4008327c0084ULL,
    };
    mem.write(kFragVa, frag_insns, sizeof(frag_insns));

    uint32_t pos_spd[4] = {};
    pos_spd[2] = static_cast<uint32_t>(kPosVa & 0xFFFFFFFFu);
    pos_spd[3] = static_cast<uint32_t>(kPosVa >> 32);
    mem.write(kPosSpdVa, pos_spd, sizeof(pos_spd));

    uint32_t frag_spd[4] = {};
    frag_spd[2] = static_cast<uint32_t>(kFragVa & 0xFFFFFFFFu);
    frag_spd[3] = static_cast<uint32_t>(kFragVa >> 32);
    mem.write(kFragSpdVa, frag_spd, sizeof(frag_spd));

    uint32_t fbd_and_rtd[48] = {};
    fbd_and_rtd[8] = (kW - 1u) | ((kH - 1u) << 16);
    fbd_and_rtd[9] = 0u;
    fbd_and_rtd[10] = (kW - 1u) | ((kH - 1u) << 16);
    fbd_and_rtd[11] = 0u;
    fbd_and_rtd[14] = static_cast<uint32_t>(kTilerVa & 0xFFFFFFFFu);
    fbd_and_rtd[15] = static_cast<uint32_t>(kTilerVa >> 32);

    uint32_t *rtd = &fbd_and_rtd[32];
    rtd[0] = (1u << 26);
    rtd[1] = (1u << 0) | (19u << 3) | (2u << 8) | (0x688u << 16) | (1u << 31);
    rtd[8] = static_cast<uint32_t>(kFbVa & 0xFFFFFFFFu);
    rtd[9] = static_cast<uint32_t>(kFbVa >> 32);
    rtd[10] = kW * 4u;
    mem.write(kFbdVa, fbd_and_rtd, sizeof(fbd_and_rtd));

    auto run_idvs_pass = [&](const char *backend, uint8_t out_px[4], nterp_csf_bridge_stats_t *out_stats) {
        std::vector<uint8_t> zeros(kW * kH * 4u, 0u);
        mem.write(kFbVa, zeros.data(), zeros.size());

        struct csffw_emu_state st{};
        st.translate_va_fn = FakeGuestMem::translate_cb;
        st.translate_va_user = &mem;
        const uint64_t pos_fau_desc = kPosFauVa | (2ULL << 56);
        st.cshwif_regs[8]  = static_cast<uint32_t>(pos_fau_desc & 0xFFFFFFFFu);
        st.cshwif_regs[9]  = static_cast<uint32_t>(pos_fau_desc >> 32);
        st.cshwif_regs[16] = static_cast<uint32_t>(kPosSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[17] = static_cast<uint32_t>(kPosSpdVa >> 32);
        st.cshwif_regs[20] = static_cast<uint32_t>(kFragSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[21] = static_cast<uint32_t>(kFragSpdVa >> 32);
        st.cshwif_regs[32] = 0u;
        st.cshwif_regs[33] = 3u;
        st.cshwif_regs[34] = 1u;
        st.cshwif_regs[40] = static_cast<uint32_t>(kTilerVa & 0xFFFFFFFFu);
        st.cshwif_regs[41] = static_cast<uint32_t>(kTilerVa >> 32);
        st.cshwif_regs[42] = 0u;
        st.cshwif_regs[43] = (kW - 1u) | ((kH - 1u) << 16);
        st.cshwif_regs[44] = 0x00000000u;
        st.cshwif_regs[45] = 0x3f800000u;
        st.cshwif_regs[56] = 8u;

        nterp_csf_bridge_reset_stats();
        nterp_csf_bridge_install(backend);

        MaliCsfGpuRunInfo idvs_info{};
        idvs_info.opcode = 0x06u;
        valhall_exec_on_gpu_run(&st, &idvs_info, nullptr);

        MaliCsfGpuRunInfo frag_info{};
        frag_info.opcode = 0x07u;
        frag_info.fbd_va = kFbdVa | 3u;
        valhall_exec_on_gpu_run(&st, &frag_info, nullptr);
        /* Direct valhall_exec_on_gpu_run() bypasses csffw_emu_ring_step() SYNC hooks;
         * flush pending async graphics batches before inspecting guest framebuffer RAM. */
        nterp_csf_bridge_flush_pending();

        nterp_csf_bridge_get_stats(out_stats);
        mem.read(kFbVa, out_px, 4u);
    };

    uint8_t px_vulkend[4] = {}, px_nterp[4] = {};
    nterp_csf_bridge_stats_t st_vulkend{}, st_nterp{};

    run_idvs_pass("valhall2spirv", px_vulkend, &st_vulkend);
    CHECK(st_vulkend.graphics_vulkend_routed == 1u);
    CHECK(st_vulkend.graphics_fallbacks == 0u);
    CHECK(px_vulkend[0] == 255u && px_vulkend[1] == 0u && px_vulkend[2] == 255u && px_vulkend[3] == 255u);

    run_idvs_pass("nterp", px_nterp, &st_nterp);
    CHECK(st_nterp.graphics_vulkend_routed == 0u);
    CHECK(st_nterp.compute_executed_ok == 2u);
    CHECK(px_nterp[0] == 255u && px_nterp[1] == 0u && px_nterp[2] == 255u && px_nterp[3] == 255u);

    // Live CSF graphics lockstep (PANTHOR_VULKEND_LOCKSTEP=1) must snapshot, run vulkend,
    // restore, run nterp_csf_gfx_exec_fragment(), and report 1 check / 0 diffs.
    {
        uint8_t px_ls[4] = {};
        nterp_csf_bridge_stats_t st_ls{};
        setenv("PANTHOR_VULKEND_LOCKSTEP", "1", 1);
        run_idvs_pass("valhall2spirv", px_ls, &st_ls);
        unsetenv("PANTHOR_VULKEND_LOCKSTEP");
        CHECK(st_ls.graphics_vulkend_routed == 1u);
        CHECK(st_ls.graphics_lockstep_checks == 1u);
        CHECK(st_ls.graphics_lockstep_diffs == 0u);
        CHECK(st_ls.graphics_fallbacks == 0u);
        CHECK(px_ls[0] == 255u && px_ls[1] == 0u && px_ls[2] == 255u && px_ls[3] == 255u);
    }

    {
        std::vector<uint8_t> zeros(kW * kH * 4u, 0u);
        mem.write(kFbVa, zeros.data(), zeros.size());
        struct csffw_emu_state st{};
        st.translate_va_fn = FakeGuestMem::translate_cb;
        st.translate_va_user = &mem;
        st.cshwif_regs[20] = static_cast<uint32_t>(kFragSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[21] = static_cast<uint32_t>(kFragSpdVa >> 32);
        st.cshwif_regs[40] = static_cast<uint32_t>(kTilerVa & 0xFFFFFFFFu);
        st.cshwif_regs[41] = static_cast<uint32_t>(kTilerVa >> 32);
        st.cshwif_regs[42] = 0u;
        st.cshwif_regs[43] = (kW - 1u) | ((kH - 1u) << 16);

        nterp_csf_bridge_reset_stats();
        nterp_csf_bridge_install("valhall2spirv");
        MaliCsfGpuRunInfo fs_info{};
        fs_info.opcode = 0x08u;
        valhall_exec_on_gpu_run(&st, &fs_info, nullptr);
        MaliCsfGpuRunInfo frag_info{};
        frag_info.opcode = 0x07u;
        frag_info.fbd_va = kFbdVa | 3u;
        valhall_exec_on_gpu_run(&st, &frag_info, nullptr);
        nterp_csf_bridge_flush_pending();

        nterp_csf_bridge_stats_t st_fb{};
        nterp_csf_bridge_get_stats(&st_fb);
        uint8_t px_fb[4] = {};
        mem.read(kFbVa, px_fb, 4u);
        CHECK(st_fb.graphics_vulkend_routed == 1u);
        CHECK(st_fb.graphics_fallbacks == 0u);
        CHECK(px_fb[0] == 255u && px_fb[1] == 0u && px_fb[2] == 255u && px_fb[3] == 255u);
    }

    // Positive test: POINT_LIST topology routes natively through vulkend with gl_PointSize.
    {
        std::vector<uint8_t> zeros(kW * kH * 4u, 0u);
        mem.write(kFbVa, zeros.data(), zeros.size());
        struct csffw_emu_state st{};
        st.translate_va_fn = FakeGuestMem::translate_cb;
        st.translate_va_user = &mem;
        const uint64_t pos_fau_desc = kPosFauVa | (2ULL << 56);
        st.cshwif_regs[8]  = static_cast<uint32_t>(pos_fau_desc & 0xFFFFFFFFu);
        st.cshwif_regs[9]  = static_cast<uint32_t>(pos_fau_desc >> 32);
        st.cshwif_regs[16] = static_cast<uint32_t>(kPosSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[17] = static_cast<uint32_t>(kPosSpdVa >> 32);
        st.cshwif_regs[20] = static_cast<uint32_t>(kFragSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[21] = static_cast<uint32_t>(kFragSpdVa >> 32);
        st.cshwif_regs[32] = 0u;
        st.cshwif_regs[33] = 1u;
        st.cshwif_regs[34] = 1u;
        st.cshwif_regs[40] = static_cast<uint32_t>(kTilerVa & 0xFFFFFFFFu);
        st.cshwif_regs[41] = static_cast<uint32_t>(kTilerVa >> 32);
        st.cshwif_regs[42] = 0u;
        st.cshwif_regs[43] = (kW - 1u) | ((kH - 1u) << 16);
        st.cshwif_regs[44] = 0x00000000u;
        st.cshwif_regs[45] = 0x3f800000u;
        st.cshwif_regs[56] = 1u; /* POINT_LIST -> routed to vulkend */

        nterp_csf_bridge_reset_stats();
        nterp_csf_bridge_install("valhall2spirv");
        MaliCsfGpuRunInfo idvs_info{};
        idvs_info.opcode = 0x06u;
        valhall_exec_on_gpu_run(&st, &idvs_info, nullptr);
        MaliCsfGpuRunInfo frag_info{};
        frag_info.opcode = 0x07u;
        frag_info.fbd_va = kFbdVa | 3u;
        valhall_exec_on_gpu_run(&st, &frag_info, nullptr);
        nterp_csf_bridge_flush_pending();

        nterp_csf_bridge_stats_t st_pt{};
        nterp_csf_bridge_get_stats(&st_pt);
        CHECK(st_pt.graphics_vulkend_routed == 1u);
        CHECK(st_pt.graphics_fallbacks == 0u);
    }

    // Fallback test: unsupported topology (prim_flags = 15) is not routed to vulkend and falls back cleanly to nterp.
    {
        std::vector<uint8_t> zeros(kW * kH * 4u, 0u);
        mem.write(kFbVa, zeros.data(), zeros.size());
        struct csffw_emu_state st{};
        st.translate_va_fn = FakeGuestMem::translate_cb;
        st.translate_va_user = &mem;
        const uint64_t pos_fau_desc = kPosFauVa | (2ULL << 56);
        st.cshwif_regs[8]  = static_cast<uint32_t>(pos_fau_desc & 0xFFFFFFFFu);
        st.cshwif_regs[9]  = static_cast<uint32_t>(pos_fau_desc >> 32);
        st.cshwif_regs[16] = static_cast<uint32_t>(kPosSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[17] = static_cast<uint32_t>(kPosSpdVa >> 32);
        st.cshwif_regs[20] = static_cast<uint32_t>(kFragSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[21] = static_cast<uint32_t>(kFragSpdVa >> 32);
        st.cshwif_regs[32] = 0u;
        st.cshwif_regs[33] = 3u;
        st.cshwif_regs[34] = 1u;
        st.cshwif_regs[40] = static_cast<uint32_t>(kTilerVa & 0xFFFFFFFFu);
        st.cshwif_regs[41] = static_cast<uint32_t>(kTilerVa >> 32);
        st.cshwif_regs[42] = 0u;
        st.cshwif_regs[43] = (kW - 1u) | ((kH - 1u) << 16);
        st.cshwif_regs[44] = 0x00000000u;
        st.cshwif_regs[45] = 0x3f800000u;
        st.cshwif_regs[56] = 15u; /* Unsupported topology -> fallback */

        nterp_csf_bridge_reset_stats();
        nterp_csf_bridge_install("valhall2spirv");
        MaliCsfGpuRunInfo idvs_info{};
        idvs_info.opcode = 0x06u;
        valhall_exec_on_gpu_run(&st, &idvs_info, nullptr);
        MaliCsfGpuRunInfo frag_info{};
        frag_info.opcode = 0x07u;
        frag_info.fbd_va = kFbdVa | 3u;
        valhall_exec_on_gpu_run(&st, &frag_info, nullptr);
        nterp_csf_bridge_flush_pending();

        nterp_csf_bridge_stats_t st_fb{};
        nterp_csf_bridge_get_stats(&st_fb);
        CHECK(st_fb.graphics_vulkend_routed == 0u);
        CHECK(st_fb.graphics_fallbacks == 1u);
    }

    // 4x MSAA (average resolve) routes through vulkend with 0 lockstep diffs.
    {
        fbd_and_rtd[11] = 2u; /* 1 << 2 = 4x MSAA */
        rtd[1] = (1u << 0) | (19u << 3) | (2u << 8) | (1u << 12) /* wb_msaa=Average */ | (0x688u << 16) | (1u << 31);
        mem.write(kFbdVa, fbd_and_rtd, sizeof(fbd_and_rtd));

        uint8_t px_msaa[4] = {};
        nterp_csf_bridge_stats_t st_msaa{};
        setenv("PANTHOR_VULKEND_LOCKSTEP", "1", 1);
        run_idvs_pass("valhall2spirv", px_msaa, &st_msaa);
        unsetenv("PANTHOR_VULKEND_LOCKSTEP");
        CHECK(st_msaa.graphics_vulkend_routed == 1u);
        CHECK(st_msaa.graphics_lockstep_checks == 1u);
        CHECK(st_msaa.graphics_lockstep_diffs == 0u);
        CHECK(st_msaa.graphics_fallbacks == 0u);
        CHECK(px_msaa[0] == 255u && px_msaa[1] == 0u && px_msaa[2] == 255u && px_msaa[3] == 255u);

        // Restore 1x FBD for subsequent subtest
        fbd_and_rtd[11] = 0u;
        rtd[1] = (1u << 0) | (19u << 3) | (2u << 8) | (0x688u << 16) | (1u << 31);
        mem.write(kFbdVa, fbd_and_rtd, sizeof(fbd_and_rtd));
    }

    // Depth-clamp (depth_cull_enable=0, depth_clamp_mode=1 [0,1]) with vertex z=1.5f > 1.0f
    // must NOT clip the triangle and must route through vulkend with 0 lockstep diffs.
    {
        const float verts_z15[12] = {
            -1.0f, -1.0f, 1.5f, 1.0f,
             3.0f, -1.0f, 1.5f, 1.0f,
            -1.0f,  3.0f, 1.5f, 1.0f,
        };
        mem.write(kVbVa, verts_z15, sizeof(verts_z15));

        const uint64_t kDsVa = 0x73600ULL;
        uint32_t ds_desc[8] = {};
        ds_desc[4] = (7u << 29) /* depth_func=ALWAYS */ | (0u << 22) /* depth_cull_enable=0 (clamp) */ | (1u << 23) /* depth_clamp_mode=[0,1] */;
        mem.write(kDsVa, ds_desc, sizeof(ds_desc));

        std::vector<uint8_t> zeros(kW * kH * 4u, 0u);
        mem.write(kFbVa, zeros.data(), zeros.size());

        struct csffw_emu_state st{};
        st.translate_va_fn = FakeGuestMem::translate_cb;
        st.translate_va_user = &mem;
        const uint64_t pos_fau_desc = kPosFauVa | (2ULL << 56);
        st.cshwif_regs[8]  = static_cast<uint32_t>(pos_fau_desc & 0xFFFFFFFFu);
        st.cshwif_regs[9]  = static_cast<uint32_t>(pos_fau_desc >> 32);
        st.cshwif_regs[16] = static_cast<uint32_t>(kPosSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[17] = static_cast<uint32_t>(kPosSpdVa >> 32);
        st.cshwif_regs[20] = static_cast<uint32_t>(kFragSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[21] = static_cast<uint32_t>(kFragSpdVa >> 32);
        st.cshwif_regs[32] = 0u;
        st.cshwif_regs[33] = 3u;
        st.cshwif_regs[34] = 1u;
        st.cshwif_regs[40] = static_cast<uint32_t>(kTilerVa & 0xFFFFFFFFu);
        st.cshwif_regs[41] = static_cast<uint32_t>(kTilerVa >> 32);
        st.cshwif_regs[42] = 0u;
        st.cshwif_regs[43] = (kW - 1u) | ((kH - 1u) << 16);
        st.cshwif_regs[44] = 0x00000000u;
        st.cshwif_regs[45] = 0x3f800000u;
        st.cshwif_regs[52] = static_cast<uint32_t>(kDsVa & 0xFFFFFFFFu);
        st.cshwif_regs[53] = static_cast<uint32_t>(kDsVa >> 32);
        st.cshwif_regs[56] = 8u;

        nterp_csf_bridge_reset_stats();
        nterp_csf_bridge_install("valhall2spirv");
        setenv("PANTHOR_VULKEND_LOCKSTEP", "1", 1);
        MaliCsfGpuRunInfo idvs_info{};
        idvs_info.opcode = 0x06u;
        valhall_exec_on_gpu_run(&st, &idvs_info, nullptr);
        MaliCsfGpuRunInfo frag_info{};
        frag_info.opcode = 0x07u;
        frag_info.fbd_va = kFbdVa | 3u;
        valhall_exec_on_gpu_run(&st, &frag_info, nullptr);
        nterp_csf_bridge_flush_pending();
        unsetenv("PANTHOR_VULKEND_LOCKSTEP");

        nterp_csf_bridge_stats_t st_dc{};
        nterp_csf_bridge_get_stats(&st_dc);
        uint8_t px_dc[4] = {};
        mem.read(kFbVa, px_dc, 4u);
        CHECK(st_dc.graphics_vulkend_routed == 1u);
        CHECK(st_dc.graphics_lockstep_checks == 1u);
        CHECK(st_dc.graphics_lockstep_diffs == 0u);
        CHECK(st_dc.graphics_fallbacks == 0u);
        CHECK(px_dc[0] == 255u && px_dc[1] == 0u && px_dc[2] == 255u && px_dc[3] == 255u);
    }

    nterp_csf_bridge_install("nterp");
    return 0;
}

/**
 * Checkpoint v85 regression:
 * 1. Opt-in nterp fallback defaults to OFF (0) and fails early on rejected passes.
 * 2. wb_fmt=24 (R10G10B10A2) + swizzle=0x60a (BGRA, vkcube) routes through valhall2spirv
 *    and matches nterp bit-for-bit under lockstep (0 fallbacks, 0 diffs).
 * 3. int_fmt=0x23 (RAW64) + wb_fmt=5 (RGBA16F, vkmark) routes through valhall2spirv
 *    and matches nterp bit-for-bit under lockstep (0 fallbacks, 0 diffs).
 */
static int test_v85_rt_formats_swizzle_and_opt_in_fallback() {
    /* Verify opt-in fallback default & setter API */
    unsetenv("PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK");
    nterp_csf_bridge_set_allow_nterp_fallback(-1);
    CHECK(nterp_csf_bridge_get_allow_nterp_fallback() == 0);
    nterp_csf_bridge_set_allow_nterp_fallback(1);
    CHECK(nterp_csf_bridge_get_allow_nterp_fallback() == 1);
    nterp_csf_bridge_set_allow_nterp_fallback(0);
    CHECK(nterp_csf_bridge_get_allow_nterp_fallback() == 0);

    FakeGuestMem mem;
    const uint32_t kW = 4u, kH = 4u;
    const uint64_t kFbdVa     = 0x200000ULL;
    const uint64_t kFbVa      = 0x210000ULL;
    const uint64_t kPosSpdVa  = 0x220000ULL;
    const uint64_t kFragSpdVa = 0x220100ULL;
    const uint64_t kPosBinVa  = 0x230000ULL;
    const uint64_t kFragBinVa = 0x230100ULL;
    const uint64_t kPosFauVa  = 0x240000ULL;
    const uint64_t kVbVa      = 0x241000ULL;
    const uint64_t kTilerVa   = 0x250000ULL;

    const float verts[12] = {
        -1.0f, -1.0f, 0.0f, 1.0f,
         3.0f, -1.0f, 0.0f, 1.0f,
        -1.0f,  3.0f, 0.0f, 1.0f,
    };
    mem.write(kVbVa, verts, sizeof(verts));
    const uint64_t pos_fau[2] = { kVbVa, 0x00FF000000000000ULL };
    mem.write(kPosFauVa, pos_fau, sizeof(pos_fau));

    /* Fullscreen triangle position shader + (1.0, 0.0, 0.5, 1.0) fragment shader. */
    const uint64_t pos_insns[] = {
        0x00a0440000003c3cULL, /* IADD.u32 r4, r60, r60 (2*vid) */
        0x00a0440000000404ULL, /* IADD.u32 r4, r4, r4   (4*vid) */
        0x00a0440000000404ULL, /* IADD.u32 r4, r4, r4   (8*vid) */
        0x00a0440000000404ULL, /* IADD.u32 r4, r4, r4   (16*vid) */
        0x01a3c60000008004ULL, /* IADD.u64 r6:r7, r4, u0:u1 (kVbVa + 16*vid) */
        0x0060800218000006ULL, /* LOAD.i32 r0, [r6:r7 + 0] */
        0x0060810218000406ULL, /* LOAD.i32 r1, [r6:r7 + 4] */
        0x0060820218000806ULL, /* LOAD.i32 r2, [r6:r7 + 8] */
        0x0060830218000c06ULL, /* LOAD.i32 r3, [r6:r7 + 12] */
        0x0091ca000000003bULL, /* MOV.i32 r10, r59 */
        0x01a3c8000000820aULL, /* IADD.u64 r8:r9, r59, u2:u3 (0x00FF000000000000ULL + vi*16) */
        0x0061400218000008ULL, /* STORE.i32 r0, [r8:r9 + 0] */
        0x0061410218000408ULL, /* STORE.i32 r1, [r8:r9 + 4] */
        0x0061420218000808ULL, /* STORE.i32 r2, [r8:r9 + 8] */
        0x4061430218000c08ULL, /* STORE.i32 r3, [r8:r9 + 12] (END) */
    };
    mem.write(kPosBinVa, pos_insns, sizeof(pos_insns));

    /* R=1.0 (0xd0), G=0.0 (0xc0), B=0.5 (0xcf), A=1.0 (0xd0) — asymmetric so BGRA swizzle is observable! */
    const uint64_t frag_insns[] = {
        0x0091c000000000d0ULL, /* MOV.i32 r0, 1.0f */
        0x0091c100000000c0ULL, /* MOV.i32 r1, 0.0f */
        0x0091c200000000cfULL, /* MOV.i32 r2, 0.5f */
        0x4891c300000000d0ULL, /* MOV.i32 r3, 1.0f */
        0x787f4008327c0084ULL, /* BLEND */
    };
    mem.write(kFragBinVa, frag_insns, sizeof(frag_insns));

    write_spd(mem, kPosSpdVa, kPosBinVa);
    write_spd(mem, kFragSpdVa, kFragBinVa);
    uint8_t zero_tiler[64] = {};
    mem.write(kTilerVa, zero_tiler, sizeof(zero_tiler));

    auto run_rtd_case = [&](uint32_t int_fmt, uint32_t wb_fmt, uint32_t swizzle,
                            uint32_t blk_fmt, uint32_t bpp, int allow_fb, bool lockstep,
                            nterp_csf_bridge_stats_t *out_stats) {
        std::vector<uint8_t> fb_init(kW * kH * bpp, 0x5Au);
        mem.write(kFbVa, fb_init.data(), fb_init.size());

        uint32_t fbd_and_rtd[48] = {};
        fbd_and_rtd[8] = (kW - 1u) | ((kH - 1u) << 16);
        fbd_and_rtd[9] = 0u;
        fbd_and_rtd[10] = (kW - 1u) | ((kH - 1u) << 16);
        fbd_and_rtd[11] = 0u;
        fbd_and_rtd[14] = static_cast<uint32_t>(kTilerVa & 0xFFFFFFFFu);
        fbd_and_rtd[15] = static_cast<uint32_t>(kTilerVa >> 32);

        uint32_t *rtd = &fbd_and_rtd[32];
        rtd[0] = (int_fmt << 26);
        rtd[1] = 1u | (wb_fmt << 3) | (blk_fmt << 8) | (swizzle << 16) | (1u << 31);
        rtd[8] = static_cast<uint32_t>(kFbVa & 0xFFFFFFFFu);
        rtd[9] = static_cast<uint32_t>(kFbVa >> 32);
        rtd[10] = kW * bpp;
        mem.write(kFbdVa, fbd_and_rtd, sizeof(fbd_and_rtd));

        csffw_emu_state st{};
        st.translate_va_fn = FakeGuestMem::translate_cb;
        st.translate_va_user = &mem;
        const uint64_t pos_fau_desc = kPosFauVa | (2ULL << 56);
        st.cshwif_regs[8]  = static_cast<uint32_t>(pos_fau_desc & 0xFFFFFFFFu);
        st.cshwif_regs[9]  = static_cast<uint32_t>(pos_fau_desc >> 32);
        st.cshwif_regs[16] = static_cast<uint32_t>(kPosSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[17] = static_cast<uint32_t>(kPosSpdVa >> 32);
        st.cshwif_regs[20] = static_cast<uint32_t>(kFragSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[21] = static_cast<uint32_t>(kFragSpdVa >> 32);
        st.cshwif_regs[32] = 0u;
        st.cshwif_regs[33] = 3u;
        st.cshwif_regs[34] = 1u;
        st.cshwif_regs[40] = static_cast<uint32_t>(kTilerVa & 0xFFFFFFFFu);
        st.cshwif_regs[41] = static_cast<uint32_t>(kTilerVa >> 32);
        st.cshwif_regs[42] = 0u;
        st.cshwif_regs[43] = (kW - 1u) | ((kH - 1u) << 16);
        st.cshwif_regs[44] = 0x00000000u;
        st.cshwif_regs[45] = 0x3F800000u;
        st.cshwif_regs[56] = 8u; /* TRIANGLES */

        nterp_csf_bridge_reset_stats();
        nterp_csf_bridge_install("valhall2spirv");
        nterp_csf_bridge_set_allow_nterp_fallback(allow_fb);
        if (lockstep) setenv("PANTHOR_VULKEND_LOCKSTEP", "1", 1);
        else unsetenv("PANTHOR_VULKEND_LOCKSTEP");

        MaliCsfGpuRunInfo idvs_info{};
        idvs_info.opcode = 0x06u;
        valhall_exec_on_gpu_run(&st, &idvs_info, nullptr);

        MaliCsfGpuRunInfo frag_info{};
        frag_info.opcode = 0x07u;
        frag_info.fbd_va = kFbdVa | 3u;
        valhall_exec_on_gpu_run(&st, &frag_info, nullptr);
        nterp_csf_bridge_flush_pending();

        unsetenv("PANTHOR_VULKEND_LOCKSTEP");
        nterp_csf_bridge_get_stats(out_stats);
    };

    /* Case A: vkcube R10G10B10A2 (int_fmt=2, wb_fmt=24, swizzle=0x60a BGRA, blk_fmt=2 Linear)
     * Must route through valhall2spirv AND match nterp bit-for-bit under lockstep! */
    {
        nterp_csf_bridge_stats_t st{};
        run_rtd_case(2u, 24u, 0x60au, 2u, 4u, 0, true, &st);
        CHECK(st.graphics_vulkend_routed == 1u);
        CHECK(st.graphics_lockstep_checks == 1u);
        CHECK(st.graphics_lockstep_diffs == 0u);
        CHECK(st.graphics_fallbacks == 0u);
    }

    /* Case B1: RGBA16F (int_fmt=18, wb_fmt=5, swizzle=0x688, blk_fmt=2 Linear) with F32 BLEND */
    {
        nterp_csf_bridge_stats_t st{};
        run_rtd_case(18u, 5u, 0x688u, 2u, 8u, 0, true, &st);
        CHECK(st.graphics_vulkend_routed == 1u);
        CHECK(st.graphics_lockstep_checks == 1u);
        CHECK(st.graphics_lockstep_diffs == 0u);
        CHECK(st.graphics_fallbacks == 0u);
    }

    /* Case B2: vkmark RAW64 (int_fmt=0x23, wb_fmt=5, swizzle=0x688, blk_fmt=2 Linear) with F16 BLEND (sr_cnt=2) */
    {
        /* r0 = packHalf2x16(1.0, 0.0) = 0x00003C00, r1 = packHalf2x16(0.5, 1.0) = 0x3C003800 */
        const uint64_t frag_f16_insns[] = {
            encode_op(nterp::NTERP_OP_IADD_IMM_i32, 0, 0xC0u, 0, 0x00003C00u, 0),
            encode_op(nterp::NTERP_OP_IADD_IMM_i32, 1, 0xC0u, 0, 0x3C003800u, 0) | (8ULL << 59),
            (0x787f4008327c0084ULL & ~(7ULL << 33)) | (2ULL << 33), /* BLEND sr_cnt=2 (F16) */
        };
        mem.write(kFragBinVa, frag_f16_insns, sizeof(frag_f16_insns));
        nterp_csf_bridge_stats_t st{};
        run_rtd_case(0x23u, 5u, 0x688u, 2u, 8u, 0, true, &st);
        CHECK(st.graphics_vulkend_routed == 1u);
        CHECK(st.graphics_lockstep_checks == 1u);
        CHECK(st.graphics_lockstep_diffs == 0u);
        CHECK(st.graphics_fallbacks == 0u);
        mem.write(kFragBinVa, frag_insns, sizeof(frag_insns));
    }

    /* Case C: Unsupported blk_fmt=15 fails early when fallback=0 (FB stays 0x5A) */
    {
        nterp_csf_bridge_stats_t st{};
        run_rtd_case(1u, 19u, 0x688u, 15u, 4u, 0, false, &st);
        CHECK(st.graphics_vulkend_routed == 0u);
        CHECK(st.graphics_fallbacks == 1u);
        uint8_t px[4] = {};
        mem.read(kFbVa, px, 4u);
        CHECK(px[0] == 0x5Au && px[1] == 0x5Au && px[2] == 0x5Au && px[3] == 0x5Au);
    }

    nterp_csf_bridge_set_allow_nterp_fallback(-1);
    nterp_csf_bridge_install("nterp");
    return 0;
}

int test_v132_multi_as_propagation() {
    using namespace nterp;
    /* Two independent address spaces (AS 1 and AS 2) sharing the EXACT same guest VAs. */
    FakeGuestMem mem_as1;
    FakeGuestMem mem_as2;

    const uint64_t kShaderVa = 0x100000ULL;
    const uint64_t kSpdVa    = 0x104000ULL;
    const uint64_t kFauVa    = 0x108000ULL;
    const uint64_t kBufVa    = 0x200000ULL;

    /* Simple Valhall compute shader: r0 = 0x11110000 (AS1) / 0x22220000 (AS2) from FAU u2;
     * store u32 r0 at address [u0:u1] (= kBufVa). */
    const uint64_t code[] = {
        /* STORE.i32 [u0:u1], u2  (using MOV r0 = u2, STORE [u0], r0) */
        encode_op(NTERP_OP_IADD_IMM_i32, 0, 0x82u /* u2 */, 0, 0u, 0),
        encode_op(NTERP_OP_STORE_i32, 0, 0x80u /* u0:u1 */, 0, 0u, 8),
    };

    auto init_as = [&](FakeGuestMem &m, uint32_t marker) {
        m.write(kShaderVa, code, sizeof(code));
        write_spd(m, kSpdVa, kShaderVa);
        uint32_t fau[4] = {
            static_cast<uint32_t>(kBufVa & 0xFFFFFFFFu),
            static_cast<uint32_t>(kBufVa >> 32),
            marker,
            0u,
        };
        m.write(kFauVa, fau, sizeof(fau));
        uint32_t zero = 0u;
        m.write(kBufVa, &zero, sizeof(zero));
    };
    init_as(mem_as1, 0xA1A11111u);
    init_as(mem_as2, 0xB2B22222u);

    nterp_csf_bridge_install("nterp");

    auto run_for_as = [&](uint32_t as_nr, FakeGuestMem &m) {
        struct csffw_emu_state st{};
        st.as_nr = as_nr;
        st.translate_va_fn = FakeGuestMem::translate_cb;
        st.translate_va_user = &m;
        uint64_t raw_fau = kFauVa | (2ULL << 56);
        st.cshwif_regs[8] = static_cast<uint32_t>(raw_fau & 0xFFFFFFFFu);
        st.cshwif_regs[9] = static_cast<uint32_t>(raw_fau >> 32);
        st.cshwif_regs[33] = 0u; /* ls=(1,1,1) */
        st.cshwif_regs[36] = 1u;
        st.cshwif_regs[37] = 1u;
        st.cshwif_regs[38] = 1u;

        MaliCsfGpuRunInfo info{};
        info.opcode = 0x04u; /* RUN_COMPUTE */
        info.spd_va = kSpdVa;
        info.wg_x = 1u;
        info.wg_y = 1u;
        info.wg_z = 1u;
        info.as_nr = as_nr;
        valhall_exec_on_gpu_run(&st, &info, nullptr);
    };

    /* Interleave AS 1 and AS 2 back-to-back on the same thread to stress TLB as_nr tagging! */
    run_for_as(1u, mem_as1);
    run_for_as(2u, mem_as2);

    uint32_t out1 = 0, out2 = 0;
    mem_as1.read(kBufVa, &out1, sizeof(out1));
    mem_as2.read(kBufVa, &out2, sizeof(out2));
    CHECK(out1 == 0xA1A11111u);
    CHECK(out2 == 0xB2B22222u);
    return 0;
}

static int test_v153_gfx_dispatch_fastpath() {
    struct FastpathProbe {
        int translate_calls = 0;
        int hook_calls = 0;
        uint32_t last_opcode = 0;
        uint64_t last_fbd_va = 0;
        uint64_t last_shader_va = 0;
        uint64_t last_shader_hash = 0;
        uint32_t spd[8] = {};
    } probe;
    probe.spd[2] = 0x12340000u;
    probe.spd[3] = 0x00000001u;

    struct csffw_emu_state st{};
    st.as_nr = 1u;
    st.translate_va_user = &probe;
    st.translate_va_fn = [](uint64_t va, size_t len, void *user) -> void * {
        auto *p = static_cast<FastpathProbe *>(user);
        p->translate_calls++;
        if (va == 0x20000000ULL && len == 32u) return p->spd;
        return nullptr;
    };

    auto hook_cb = [](void *user, const struct csffw_emu_state *,
                      const MaliCsfGpuRunInfo *info,
                      const struct valhall_decoded_dispatch *dec) -> int {
        auto *p = static_cast<FastpathProbe *>(user);
        p->hook_calls++;
        p->last_opcode = dec->opcode;
        p->last_fbd_va = dec->fbd_va;
        p->last_shader_va = dec->shader_va;
        p->last_shader_hash = dec->shader_hash;
        (void)info;
        return 0;
    };

    valhall_exec_set_vulkend_hook(hook_cb, &probe);

    /* RUN_FRAGMENT (0x07): must skip translate_va_fn completely (0 translations). */
    MaliCsfGpuRunInfo frag_info{};
    frag_info.opcode = 0x07u;
    frag_info.fbd_va = 0x55550000ULL;
    frag_info.spd_va = 0x20000000ULL;
    frag_info.srdt_va = 0x30000000ULL;
    CHECK(valhall_exec_on_gpu_run(&st, &frag_info, nullptr) == 0);
    CHECK(probe.hook_calls == 1);
    CHECK(probe.translate_calls == 0);
    CHECK(probe.last_opcode == 0x07u);
    CHECK(probe.last_fbd_va == 0x55550000ULL);
    CHECK(probe.last_shader_hash == 0u);

    /* RUN_IDVS (0x06): reads 32B SPD for shader_va, skips 4 KiB code scan & SRT walk. */
    MaliCsfGpuRunInfo idvs_info{};
    idvs_info.opcode = 0x06u;
    idvs_info.spd_va = 0x20000000ULL;
    idvs_info.srdt_va = 0x30000000ULL;
    CHECK(valhall_exec_on_gpu_run(&st, &idvs_info, nullptr) == 0);
    CHECK(probe.hook_calls == 2);
    CHECK(probe.translate_calls == 1);
    CHECK(probe.last_shader_va == 0x0000000112340000ULL);
    CHECK(probe.last_shader_hash == 0u);

    /* Restore default nterp hook cleanly. */
    valhall_exec_set_vulkend_hook(nullptr, nullptr);
    nterp_csf_bridge_install(nullptr);
    return 0;
}

static int test_v155_scan_gfx_shader_cache() {
    struct ShaderMemCtx {
        uint8_t page[4096] = {};
        uint64_t bo_gen = 1;
        uint64_t read_calls = 0;
    } ctx{};

    /* 2-instruction shader: NOP + END (flow=15). */
    uint64_t insns[2] = {0x1122334455667788ULL, (15ULL << 59) | 0xAABBCCDDULL};
    std::memcpy(ctx.page, insns, sizeof(insns));

    vulkend_mem_ops_t mops{};
    mops.lookup_page = [](void *u, uint32_t /*as_nr*/, uint64_t vpn,
                          vulkend_page_info_t *out) -> bool {
        auto *c = static_cast<ShaderMemCtx *>(u);
        if ((vpn << 12) != 0x50000000ULL) return false;
        c->read_calls++;
        out->valid = true;
        out->host_ptr = c->page;
        out->phys_addr = 0x50000000ULL;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        out->fault_level = 0;
        return true;
    };
    mops.lookup_bo_gen = [](void *u, uint32_t /*as_nr*/, uint64_t /*va*/, size_t /*sz*/,
                            uint64_t *out_gen, bool *out_no_mmap) -> bool {
        auto *c = static_cast<ShaderMemCtx *>(u);
        if (out_gen) *out_gen = c->bo_gen;
        if (out_no_mmap) *out_no_mmap = true;
        return true;
    };
    struct vulkend_mem *mem = vulkend_mem_create(&mops, &ctx);
    CHECK(mem != nullptr);

    nterp::nterp_gfx_shader_cache_reset();
    std::vector<uint8_t> code1, code2, code3;
    uint64_t h1 = 0, h2 = 0, h3 = 0;
    uint64_t hits = 0, misses = 0;

    /* 1. Cold miss on bo_gen=1. */
    CHECK(nterp::nterp_scan_gfx_shader_cached(mem, 0, 0x50000000ULL, code1, &h1) == 16u);
    CHECK(h1 != 0u);
    nterp::nterp_gfx_shader_cache_stats(&hits, &misses);
    CHECK(hits == 0u && misses == 1u);

    /* 2. Warm hit on unchanged bo_gen=1. */
    CHECK(nterp::nterp_scan_gfx_shader_cached(mem, 0, 0x50000000ULL, code2, &h2) == 16u);
    CHECK(code2 == code1 && h2 == h1);
    nterp::nterp_gfx_shader_cache_stats(&hits, &misses);
    CHECK(hits == 1u && misses == 1u);

    /* 3. Bump bo_gen=2 and modify instruction 1 -> cache invalidates and re-scans. */
    ctx.bo_gen = 2;
    vulkend_mem_invalidate_bo_gen_tlb(mem);
    insns[1] = (15ULL << 59) | 0xDEADBEEFULL;
    std::memcpy(ctx.page, insns, sizeof(insns));
    CHECK(nterp::nterp_scan_gfx_shader_cached(mem, 0, 0x50000000ULL, code3, &h3) == 16u);
    CHECK(code3 != code1 && h3 != h1);
    nterp::nterp_gfx_shader_cache_stats(&hits, &misses);
    CHECK(hits == 1u && misses == 2u);

    vulkend_mem_destroy(mem);
    return 0;
}

static int test_v159_shader_cache_4way_and_chunked_reads() {
    /* Verify P9.3:
     *   1. 256-entry 4-way set-associative shader cache holds 128 distinct shaders with 0 evictions.
     *   2. 64-byte chunked miss read handles multi-chunk shaders (>16 insns) and
     *      page-boundary shaders (falling back cleanly to 8-byte reads at end of page). */
    struct MultiPageCtx {
        uint8_t pages[2][4096]{};
        uint64_t bo_gen = 1;
    } ctx;

    /* Put 128 distinct 2-instruction shaders at offsets 0, 16, 32, ... across page 0 & 1 (2048B total). */
    for (size_t i = 0; i < 128u; ++i) {
        uint64_t insns[2] = {
            0x0000000010000000ULL | i,
            (15ULL << 59) | (0x12340000ULL + i)
        };
        std::memcpy(ctx.pages[0] + i * 16u, insns, sizeof(insns));
    }
    /* Put a 20-instruction shader (160 bytes = 2.5 x 64B chunks) at page 1 offset 0x000. */
    for (size_t k = 0; k < 20u; ++k) {
        uint64_t w = (k == 19u) ? ((15ULL << 59) | 0xCAFE0013ULL) : (0x0000000020000000ULL + k);
        std::memcpy(ctx.pages[1] + k * 8u, &w, 8u);
    }
    /* Put a 2-instruction shader right at the end of page 1 (offset 0xFF0, 16B before unmapped page 2). */
    uint64_t tail_insns[2] = {0x0000000030000001ULL, (15ULL << 59) | 0xBEEF0002ULL};
    std::memcpy(ctx.pages[1] + 0xFF0u, tail_insns, sizeof(tail_insns));

    vulkend_mem_ops_t mops{};
    mops.lookup_page = [](void *u, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) -> bool {
        auto *c = static_cast<MultiPageCtx *>(u);
        const uint64_t page_va = vpn << 12;
        if (page_va >= 0x60000000ULL && page_va < 0x60002000ULL) {
            size_t p = static_cast<size_t>((page_va - 0x60000000ULL) >> 12);
            out->host_ptr = c->pages[p];
            out->phys_addr = 0x60000000ULL + p * 4096ULL;
            out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_EXEC;
            out->valid = true;
            return true;
        }
        return false;
    };
    mops.lookup_bo_gen = [](void *u, uint32_t /*as_nr*/, uint64_t /*va*/, size_t /*sz*/,
                            uint64_t *out_gen, bool *out_no_mmap) -> bool {
        auto *c = static_cast<MultiPageCtx *>(u);
        if (out_gen) *out_gen = c->bo_gen;
        if (out_no_mmap) *out_no_mmap = true;
        return true;
    };
    struct vulkend_mem *mem = vulkend_mem_create(&mops, &ctx);
    CHECK(mem != nullptr);

    nterp::nterp_gfx_shader_cache_reset();
    std::vector<uint8_t> code;
    uint64_t h = 0;

    /* 1. Populate 128 distinct shaders -> 128 misses, 0 hits. */
    for (size_t i = 0; i < 128u; ++i) {
        CHECK(nterp::nterp_scan_gfx_shader_cached(mem, 0, 0x60000000ULL + i * 16ULL, code, &h) == 16u);
    }
    uint64_t hits = 0, misses = 0;
    nterp::nterp_gfx_shader_cache_stats(&hits, &misses);
    CHECK(hits == 0u && misses == 128u);

    /* 2. Re-scan all 128 shaders -> 128/128 hits (0 evictions in 256-entry 4-way cache!). */
    for (size_t i = 0; i < 128u; ++i) {
        CHECK(nterp::nterp_scan_gfx_shader_cached(mem, 0, 0x60000000ULL + i * 16ULL, code, &h) == 16u);
    }
    nterp::nterp_gfx_shader_cache_stats(&hits, &misses);
    CHECK(hits == 128u && misses == 128u);

    /* 3. Multi-chunk 20-instruction shader (160B). */
    CHECK(nterp::nterp_scan_gfx_shader_cached(mem, 0, 0x60001000ULL, code, &h) == 160u);
    CHECK(std::memcmp(code.data(), ctx.pages[1], 160u) == 0);

    /* 4. Page-boundary shader at 0x60001FF0 (16B before unmapped page -> 8B fallback). */
    CHECK(nterp::nterp_scan_gfx_shader_cached(mem, 0, 0x60001FF0ULL, code, &h) == 16u);
    CHECK(std::memcmp(code.data(), tail_insns, 16u) == 0);

    vulkend_mem_destroy(mem);
    return 0;
}


static int test_v160_async_swap_consumes_multi_tiler_queues() {
    /* v160 P9.3 regression test:
     * Verify that enqueue_graphics_async()'s zero-alloc std::swap preserves
     * prep.tiler_va and prep.consume_tiler so csf_vulkend_hook_cb() ALWAYS consumes
     * the submitted tiler queue across alternating multi-tiler passes (DX11 pattern).
     * On v159, std::swap clobbered prep.tiler_va with 0 (or an older ring slot's tiler_va),
     * leaking unconsumed draws into subsequent frames and causing [BDA_FAULT]s. */
    using namespace nterp;
    FakeGuestMem mem;
    const uint64_t kTilerVa1  = 0x80000ULL;
    const uint64_t kTilerVa2  = 0x80800ULL;
    const uint64_t kFbdVa1    = 0x81000ULL;
    const uint64_t kFbdVa2    = 0x81400ULL;
    const uint64_t kPosSpdVa  = 0x82000ULL;
    const uint64_t kFragSpdVa = 0x82100ULL;
    const uint64_t kPosVa     = 0x83000ULL;
    const uint64_t kFragVa    = 0x83100ULL;
    const uint64_t kPosFauVa  = 0x83200ULL;
    const uint64_t kVbVa      = 0x83400ULL;
    const uint64_t kFbVa1     = 0x84000ULL;
    const uint64_t kFbVa2     = 0x85000ULL;
    const uint32_t kW = 8u, kH = 8u;

    const float verts[12] = {
        -1.0f, -1.0f, 0.0f, 1.0f,
         3.0f, -1.0f, 0.0f, 1.0f,
        -1.0f,  3.0f, 0.0f, 1.0f,
    };
    mem.write(kVbVa, verts, sizeof(verts));

    const uint32_t pos_fau[4] = {
        static_cast<uint32_t>(kVbVa & 0xFFFFFFFFu),
        static_cast<uint32_t>(kVbVa >> 32),
        static_cast<uint32_t>(0x00FF000000000000ULL & 0xFFFFFFFFu),
        static_cast<uint32_t>(0x00FF000000000000ULL >> 32),
    };
    mem.write(kPosFauVa, pos_fau, sizeof(pos_fau));

    const uint64_t pos_insns[] = {
        0x00a0440000003c3cULL,
        0x00a0440000000404ULL,
        0x00a0440000000404ULL,
        0x00a0440000000404ULL,
        0x01a3c60000008004ULL,
        0x0060800218000006ULL,
        0x0060810218000406ULL,
        0x0060820218000806ULL,
        0x0060830218000c06ULL,
        0x0091ca000000003bULL,
        0x01a3c8000000820aULL,
        0x0061400218000008ULL,
        0x0061410218000408ULL,
        0x0061420218000808ULL,
        0x4061430218000c08ULL,
    };
    mem.write(kPosVa, pos_insns, sizeof(pos_insns));

    const uint64_t frag_insns[] = {
        0x0091c000000000d0ULL,
        0x0091c100000000c0ULL,
        0x0091c200000000d0ULL,
        0x4891c300000000d0ULL,
        0x787f4008327c0084ULL,
    };
    mem.write(kFragVa, frag_insns, sizeof(frag_insns));

    uint32_t pos_spd[4] = {};
    pos_spd[2] = static_cast<uint32_t>(kPosVa & 0xFFFFFFFFu);
    pos_spd[3] = static_cast<uint32_t>(kPosVa >> 32);
    mem.write(kPosSpdVa, pos_spd, sizeof(pos_spd));

    uint32_t frag_spd[4] = {};
    frag_spd[2] = static_cast<uint32_t>(kFragVa & 0xFFFFFFFFu);
    frag_spd[3] = static_cast<uint32_t>(kFragVa >> 32);
    mem.write(kFragSpdVa, frag_spd, sizeof(frag_spd));

    auto write_fbd = [&](uint64_t fbd_va, uint64_t tiler_va, uint64_t fb_va) {
        uint32_t fbd_and_rtd[48] = {};
        fbd_and_rtd[8]  = (kW - 1u) | ((kH - 1u) << 16);
        fbd_and_rtd[10] = (kW - 1u) | ((kH - 1u) << 16);
        fbd_and_rtd[14] = static_cast<uint32_t>(tiler_va & 0xFFFFFFFFu);
        fbd_and_rtd[15] = static_cast<uint32_t>(tiler_va >> 32);
        uint32_t *rtd = &fbd_and_rtd[32];
        rtd[0]  = (1u << 26);
        rtd[1]  = (1u << 0) | (19u << 3) | (2u << 8) | (0x688u << 16) | (1u << 31);
        rtd[8]  = static_cast<uint32_t>(fb_va & 0xFFFFFFFFu);
        rtd[9]  = static_cast<uint32_t>(fb_va >> 32);
        rtd[10] = kW * 4u;
        mem.write(fbd_va, fbd_and_rtd, sizeof(fbd_and_rtd));
    };
    std::vector<uint8_t> zeros(kW * kH * 4u, 0u);
    mem.write(kFbVa1, zeros.data(), zeros.size());
    mem.write(kFbVa2, zeros.data(), zeros.size());
    write_fbd(kFbdVa1, kTilerVa1, kFbVa1);
    write_fbd(kFbdVa2, kTilerVa2, kFbVa2);

    vulkend_mem_ops_t mops{};
    mops.lookup_page = [](void *u, uint32_t, uint64_t vpn, vulkend_page_info_t *out) -> bool {
        auto *m = static_cast<FakeGuestMem *>(u);
        void *p = FakeGuestMem::translate_cb(vpn << 12, 4096u, m);
        if (!p) return false;
        out->host_ptr = p;
        out->phys_addr = vpn << 12;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        out->valid = true;
        return true;
    };
    struct vulkend_mem *vmem = vulkend_mem_create(&mops, &mem);
    CHECK(vmem != nullptr);

    nterp_csf_gfx_clear_queues();
    nterp_csf_bridge_reset_stats();
    nterp_csf_bridge_install("valhall2spirv");

    const uint64_t tilers[2] = {kTilerVa1, kTilerVa2};
    const uint64_t fbds[2]   = {kFbdVa1,   kFbdVa2};

    for (int step = 0; step < 6; ++step) {
        const uint64_t tiler_va = tilers[step & 1];
        const uint64_t fbd_va   = fbds[step & 1];

        struct csffw_emu_state st{};
        st.translate_va_fn = FakeGuestMem::translate_cb;
        st.translate_va_user = &mem;
        const uint64_t pos_fau_desc = kPosFauVa | (2ULL << 56);
        st.cshwif_regs[8]  = static_cast<uint32_t>(pos_fau_desc & 0xFFFFFFFFu);
        st.cshwif_regs[9]  = static_cast<uint32_t>(pos_fau_desc >> 32);
        st.cshwif_regs[16] = static_cast<uint32_t>(kPosSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[17] = static_cast<uint32_t>(kPosSpdVa >> 32);
        st.cshwif_regs[20] = static_cast<uint32_t>(kFragSpdVa & 0xFFFFFFFFu);
        st.cshwif_regs[21] = static_cast<uint32_t>(kFragSpdVa >> 32);
        st.cshwif_regs[32] = 0u;
        st.cshwif_regs[33] = 3u;
        st.cshwif_regs[34] = 1u;
        st.cshwif_regs[40] = static_cast<uint32_t>(tiler_va & 0xFFFFFFFFu);
        st.cshwif_regs[41] = static_cast<uint32_t>(tiler_va >> 32);
        st.cshwif_regs[42] = 0u;
        st.cshwif_regs[43] = (kW - 1u) | ((kH - 1u) << 16);
        st.cshwif_regs[44] = 0x00000000u;
        st.cshwif_regs[45] = 0x3f800000u;
        st.cshwif_regs[56] = 8u;

        MaliCsfGpuRunInfo idvs_info{};
        idvs_info.opcode = 0x06u;
        CHECK(valhall_exec_on_gpu_run(&st, &idvs_info, nullptr) == 0);

        MaliCsfGpuRunInfo frag_info{};
        frag_info.opcode = 0x07u;
        frag_info.fbd_va = fbd_va | 3u;
        CHECK(valhall_exec_on_gpu_run(&st, &frag_info, nullptr) == 0);

        /* Immediately after RUN_FRAGMENT returns, tiler_va's draw queue MUST be empty! */
        PreparedVulkendGfxPass check_prep{};
        (void)nterp_csf_gfx_prepare_vulkend(vmem, 0u, fbd_va | 3u, &check_prep, 0);
        CHECK(!check_prep.has_draws);
        CHECK(check_prep.passes.empty());
    }

    nterp_csf_bridge_flush_pending();
    nterp_csf_bridge_stats_t stats{};
    nterp_csf_bridge_get_stats(&stats);
    CHECK(stats.graphics_vulkend_routed == 6u);
    CHECK(stats.graphics_fallbacks == 0u);

    uint8_t px1[4] = {}, px2[4] = {};
    mem.read(kFbVa1, px1, 4u);
    mem.read(kFbVa2, px2, 4u);
    CHECK(px1[0] == 255u && px1[1] == 0u && px1[2] == 255u && px1[3] == 255u);
    CHECK(px2[0] == 255u && px2[1] == 0u && px2[2] == 255u && px2[3] == 255u);

    vulkend_mem_destroy(vmem);
    return 0;
}

static int test_v170_s8_uint_stencil_only_fbd_format() {
    FakeGuestMem mem;
    const uint64_t fbd_va = 0x50000ULL;
    const uint64_t s_va = 0x60000ULL;
    mem.map_page(fbd_va);
    mem.map_page(s_va);

    vulkend_mem_ops_t ops{};
    ops.lookup_page = [](void *ctx, uint32_t /*as_nr*/, uint64_t page_va,
                         vulkend_page_info_t *out) -> bool {
        auto *m = static_cast<FakeGuestMem *>(ctx);
        const uint64_t va = page_va << 12;
        auto it = m->pages.find(va);
        if (it == m->pages.end()) return false;
        out->host_ptr = it->second.data();
        out->phys_addr = va;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
        out->cache_attr = 1u;
        out->valid = true;
        out->fault_level = 0u;
        return true;
    };
    vulkend_mem *vmem = vulkend_mem_create(&ops, &mem);
    CHECK(vmem != nullptr);

    /* Stencil-only FBD (clear-only): 64x64, has_zs_ext=1, s_write_en=1, z_write_en=0, zs_fmt=0. */
    uint32_t fbp[32] = {};
    fbp[8]  = (63u) | (63u << 16);        /* width-1 | (height-1)<<16 */
    fbp[9]  = (0u)  | (0u  << 16);        /* min_x | min_y<<16 */
    fbp[10] = (63u) | (63u << 16);        /* max_x | max_y<<16 */
    fbp[12] = (1u << 8) | (1u << 21);     /* s_write_en (bit 8) | has_zs_ext (bit 21) */
    CHECK(vulkend_mem_write(vmem, 0u, fbd_va, fbp, sizeof(fbp)).ok);

    /* ZS extension at fbd_va + 128: zs_fmt=0, zs_blk_fmt=0, s_fmt=1, s_blk_fmt=2 (linear). */
    uint32_t zse[16] = {};
    zse[0]  = (1u << 16) | (2u << 20);
    zse[12] = static_cast<uint32_t>(s_va & 0xFFFFFFFFu);
    zse[13] = static_cast<uint32_t>(s_va >> 32);
    zse[14] = 64u;                        /* stencil row stride */
    CHECK(vulkend_mem_write(vmem, 0u, fbd_va + 128ULL, zse, sizeof(zse)).ok);

    nterp::PreparedVulkendGfxPass prep{};
    bool is_noop = true;
    bool ok = nterp::nterp_csf_gfx_prepare_vulkend_clear_only(vmem, 0u, fbd_va | 3u, &prep, &is_noop, 0);
    CHECK(ok);
    CHECK(!is_noop);
    CHECK(prep.passes.size() == 1u);
    CHECK(prep.passes[0].ds.enabled);
    CHECK(prep.passes[0].ds.mali_format == 93u);
    CHECK(prep.passes[0].ds.guest_va == s_va);

    vulkend_format_info_t fi{};
    CHECK(vulkend_lookup_mali_format(93u, false, &fi) == VULKEND_FAULT_NONE);
    CHECK(fi.vk_format == VK_FORMAT_S8_UINT);
    CHECK(fi.bytes_per_block == 1u);

    vulkend_mem_destroy(vmem);
    std::printf("[PASS] v170/v171 Cluster E3: stencil-only FBD maps to mali_zs=93u (VK_FORMAT_S8_UINT, bpp=1)\n");
    return 0;
}

int main() {
    if (test_decoder_dst_and_swizzle_fields() != 0) return 1;
    if (test_live_csf_compute_fau_and_iadd64() != 0) return 1;
    if (test_live_csf_2d_srt_and_lea_pka() != 0) return 1;
    if (test_budget_guard_and_off_fallback() != 0) return 1;
    if (test_csf_tlb_remap_aba_invalidation() != 0) return 1;
    if (test_live_csf_graphics_vulkend_routing_and_rollback() != 0) return 1;
    if (test_v85_rt_formats_swizzle_and_opt_in_fallback() != 0) return 1;
    if (test_v132_multi_as_propagation() != 0) return 1;
    if (test_v153_gfx_dispatch_fastpath() != 0) return 1;
    if (test_v155_scan_gfx_shader_cache() != 0) return 1;
    if (test_v170_s8_uint_stencil_only_fbd_format() != 0) return 1;
    if (test_v159_shader_cache_4way_and_chunked_reads() != 0) return 1;
    if (test_v160_async_swap_consumes_multi_tiler_queues() != 0) return 1;
    std::printf("test_nterp_csf_live_bridge: PASS (12/12)\n");

    /* v190 Gap 2: Mali CSF float internal formats (RG11F_B10F int=20/wb=20, RGBA16F int=18/wb=19) */
    {
        struct FloatWbMem {
            uint64_t base = 0x10000ULL;
            std::vector<uint8_t> mem = std::vector<uint8_t>(64u * 1024u, 0u);
            static bool lookup_page(void *ctx, uint32_t, uint64_t vpn, vulkend_page_info_t *out) {
                auto *s = static_cast<FloatWbMem *>(ctx);
                uint64_t va = vpn << 12;
                if (va < s->base || va + 4096u > s->base + s->mem.size()) return false;
                out->host_ptr = s->mem.data() + (va - s->base);
                out->phys_addr = va;
                out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
                out->cache_attr = 1u;
                out->valid = true;
                return true;
            }
        } fwm;
        vulkend_mem_ops_t fops{};
        fops.lookup_page = FloatWbMem::lookup_page;
        struct vulkend_mem *fmem = vulkend_mem_create(&fops, &fwm);
        assert(fmem != nullptr);

        const uint64_t fbd_va = fwm.base + 0x1000ULL;
        const uint64_t rt_va = fwm.base + 0x2000ULL;
        uint32_t fbd[32] = {};
        fbd[8] = 3u | (3u << 16);
        fbd[10] = 3u | (3u << 16);
        assert(vulkend_mem_write(fmem, 0, fbd_va, fbd, sizeof(fbd)).ok);

        const uint32_t kExpectedRg11b10 = 0x72DCBB97u;
        uint32_t rtd[16] = {};
        rtd[0] = (20u << 26);
        rtd[1] = 1u | (20u << 3) | (2u << 8) | (0x688u << 16) | (1u << 31);
        rtd[8] = static_cast<uint32_t>(rt_va & 0xFFFFFFFFu);
        rtd[9] = static_cast<uint32_t>(rt_va >> 32);
        rtd[10] = 4u * 4u;
        rtd[12] = kExpectedRg11b10;
        assert(vulkend_mem_write(fmem, 0, fbd_va + 128ULL, rtd, sizeof(rtd)).ok);
        assert(nterp::nterp_csf_gfx_exec_fragment(fmem, 0u, fbd_va, 0));
        uint32_t out_px[16] = {};
        assert(vulkend_mem_read(fmem, 0, rt_va, out_px, sizeof(out_px), VULKEND_ACCESS_READ).ok);
        for (int i = 0; i < 16; ++i) assert(out_px[i] == kExpectedRg11b10);

        const uint64_t rt16_va = fwm.base + 0x3000ULL;
        const uint32_t clr16[2] = { 0x40003E00u, 0x3C003800u };
        std::memset(rtd, 0, sizeof(rtd));
        rtd[0] = (18u << 26);
        rtd[1] = 1u | (19u << 3) | (2u << 8) | (0x688u << 16) | (1u << 31);
        rtd[8] = static_cast<uint32_t>(rt16_va & 0xFFFFFFFFu);
        rtd[9] = static_cast<uint32_t>(rt16_va >> 32);
        rtd[10] = 4u * 8u;
        rtd[12] = clr16[0];
        rtd[13] = clr16[1];
        assert(vulkend_mem_write(fmem, 0, fbd_va + 128ULL, rtd, sizeof(rtd)).ok);
        assert(nterp::nterp_csf_gfx_exec_fragment(fmem, 0u, fbd_va, 0));
        uint32_t out16[32] = {};
        assert(vulkend_mem_read(fmem, 0, rt16_va, out16, sizeof(out16), VULKEND_ACCESS_READ).ok);
        for (int i = 0; i < 16; ++i) {
            assert(out16[i * 2] == clr16[0]);
            assert(out16[i * 2 + 1] == clr16[1]);
        }
        vulkend_mem_destroy(fmem);
        std::printf("[PASS] v190 Gap 2: RG11F_B10F (int=20/wb=20) & RGBA16F (int=18/wb=19) writeback exact\n");
    }

    {
        /* v211: Verify small-thread, large-IR compute routing heuristic & env overrides. */
        unsetenv("PANTHOR_EXEC_BACKEND");
        unsetenv("PANTHOR_NTERP_SMALL_COMPUTE_MAX_THREADS");
        unsetenv("PANTHOR_NTERP_SMALL_COMPUTE_MIN_BYTES");
        assert(nterp_csf_bridge_should_route_small_large_compute(1u, 10880u) == 1);
        assert(nterp_csf_bridge_should_route_small_large_compute(4u, 1024u) == 1);
        assert(nterp_csf_bridge_should_route_small_large_compute(5u, 10880u) == 0);
        assert(nterp_csf_bridge_should_route_small_large_compute(1u, 1023u) == 0);
        assert(nterp_csf_bridge_should_route_small_large_compute(0u, 4096u) == 0);
        assert(nterp_csf_bridge_should_route_small_large_compute(1u, 0u) == 0);

        setenv("PANTHOR_NTERP_SMALL_COMPUTE_MAX_THREADS", "0", 1);
        assert(nterp_csf_bridge_should_route_small_large_compute(1u, 10880u) == 0);

        setenv("PANTHOR_NTERP_SMALL_COMPUTE_MAX_THREADS", "8", 1);
        setenv("PANTHOR_NTERP_SMALL_COMPUTE_MIN_BYTES", "512", 1);
        assert(nterp_csf_bridge_should_route_small_large_compute(8u, 512u) == 1);
        assert(nterp_csf_bridge_should_route_small_large_compute(9u, 512u) == 0);

        setenv("PANTHOR_EXEC_BACKEND", "valhall2spirv_strict", 1);
        assert(nterp_csf_bridge_should_route_small_large_compute(1u, 10880u) == 0);

        unsetenv("PANTHOR_EXEC_BACKEND");
        unsetenv("PANTHOR_NTERP_SMALL_COMPUTE_MAX_THREADS");
        unsetenv("PANTHOR_NTERP_SMALL_COMPUTE_MIN_BYTES");
        std::printf("[PASS] v211 small-thread/large-IR compute nterp routing heuristic & env overrides\n");
    }

    {
        /* v212 Workstream 1: Verify NterpVulkendAdapter page-coalesced dirty-range tracking
         * and overflow handling, plus safe vulkend_invalidate_guest_ranges(NULL, ...) handling. */
        nterp::NterpVulkendAdapter ad{};
        ad.record_dirty_range(0x100040ULL, 16u);
        ad.record_dirty_range(0x100800ULL, 64u); /* same 4 KiB page -> coalesced */
        ad.record_dirty_range(0x101000ULL, 32u); /* contiguous next page -> coalesced */
        assert(!ad.dirty_ranges_overflowed);
        assert(ad.dirty_ranges.size() == 1u);
        assert(ad.dirty_ranges[0].va_start == 0x100000ULL);
        assert(ad.dirty_ranges[0].va_end == 0x102000ULL);

        ad.record_dirty_range(0x200000ULL, 4u); /* disjoint page */
        assert(ad.dirty_ranges.size() == 2u);
        assert(ad.dirty_ranges[1].va_start == 0x200000ULL);
        assert(ad.dirty_ranges[1].va_end == 0x201000ULL);

        /* Overflow cap (>64 disjoint pages) switches cleanly to full-AS invalidation. */
        for (uint64_t i = 0; i < 70u; ++i) {
            ad.record_dirty_range(0x400000ULL + i * 0x2000ULL, 4u);
        }
        assert(ad.dirty_ranges_overflowed);

        /* Null-safe API contract check. */
        vulkend_guest_range_t gr{0x100000ULL, 0x102000ULL};
        vulkend_invalidate_guest_ranges(nullptr, 0u, &gr, 1u);
        vulkend_invalidate_guest_ranges(nullptr, UINT32_MAX, nullptr, 0u);
        std::printf("[PASS] v212 nterp dirty-range coalescing/overflow & vulkend_invalidate_guest_ranges API\n");
    }

    return 0;
}
