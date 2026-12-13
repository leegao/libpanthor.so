#include "nterp/nterp.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "nterp_eval_gen.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

namespace {

static uint32_t f32_bits(float f) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4u);
    return b;
}

static float bits_f32(uint32_t b) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &b, 4u);
    return f;
}

static uint16_t find_opcode(const char *name, const char *variant, uint8_t arch = 11u) noexcept {
    for (uint32_t i = 0; i < nterp::kNterpTotalSpecs; ++i) {
        const nterp::NterpOpMeta &m = nterp::kNterpOpMeta[i];
        if (m.since <= arch && arch <= m.until &&
            std::strcmp(m.name, name) == 0 &&
            std::strcmp(m.variant, variant) == 0) {
            return static_cast<uint16_t>(i);
        }
    }
    std::fprintf(stderr, "Opcode not found: %s.%s (arch v%u)\n", name, variant, arch);
    std::exit(1);
}

static uint64_t encode_from_meta(uint16_t opcode,
                                 uint8_t dst,
                                 uint8_t s0,
                                 uint8_t s1,
                                 uint8_t s2,
                                 uint8_t flow,
                                 uint8_t slot = 0u,
                                 uint32_t imm = 0u) noexcept {
    const nterp::NterpOpMeta &m = nterp::kNterpOpMeta[opcode];
    uint64_t raw = m.value;
    if (m.dst_pos < 64u) {
        uint64_t mask = ((1ULL << m.dst_w) - 1ULL) << m.dst_pos;
        raw = (raw & ~mask) | ((static_cast<uint64_t>(dst) << m.dst_pos) & mask);
    }
    const uint8_t srcs[3] = {s0, s1, s2};
    for (int i = 0; i < 3; ++i) {
        if (m.src_pos[i] < 64u) {
            uint64_t mask = 0xFFULL << m.src_pos[i];
            raw = (raw & ~mask) | ((static_cast<uint64_t>(srcs[i]) << m.src_pos[i]) & mask);
        }
    }
    if (m.flow_pos < 64u) {
        uint64_t mask = 0xFULL << m.flow_pos;
        raw = (raw & ~mask) | ((static_cast<uint64_t>(flow & 0xFu) << m.flow_pos) & mask);
    }
    if (m.slot_pos < 64u) {
        uint64_t mask = 0x7ULL << m.slot_pos;
        raw = (raw & ~mask) | ((static_cast<uint64_t>(slot & 0x7u) << m.slot_pos) & mask);
    }
    if (m.imm_pos < 64u && m.imm_w > 0u) {
        uint64_t mask = ((m.imm_w >= 64u) ? ~0ULL : ((1ULL << m.imm_w) - 1ULL)) << m.imm_pos;
        raw = (raw & ~mask) | ((static_cast<uint64_t>(imm) << m.imm_pos) & mask);
    }
    if (m.dest_width_pos < 64u && m.dest_width_w > 0u) {
        uint64_t mask = ((1ULL << m.dest_width_w) - 1ULL) << m.dest_width_pos;
        raw = (raw & ~mask) | ((3ULL << m.dest_width_pos) & mask);
    }
    return raw;
}

static nterp::NterpInsn make_alu_insn(uint16_t opcode, uint8_t dst,
                                      uint8_t s0, uint8_t s1 = 0xFFu, uint8_t s2 = 0xFFu,
                                      uint8_t dest_width = 3u, uint32_t imm = 0u) noexcept {
    const nterp::NterpOpMeta &m = nterp::kNterpOpMeta[opcode];
    nterp::NterpInsn insn{};
    insn.opcode = opcode;
    insn.sem_class = m.sem_class;
    insn.dest_kind = m.dest_kind;
    insn.dest_width = dest_width;
    insn.dst = dst;
    insn.src[0] = s0;
    insn.src[1] = s1;
    insn.src[2] = s2;
    insn.src[3] = 0xFFu;
    insn.num_srcs = (s2 != 0xFFu) ? 3u : ((s1 != 0xFFu) ? 2u : ((s0 != 0xFFu) ? 1u : 0u));
    insn.imm32 = imm;
    insn.raw = encode_from_meta(opcode, dst, s0, s1, s2, 0u, 0u, imm);
    return insn;
}

struct MockPage {
    uint64_t vpn;
    std::vector<uint8_t> data;
    uint32_t perms;
};

struct MockMmu {
    std::vector<MockPage> pages;
};

static bool mock_lookup(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
    auto *m = static_cast<MockMmu *>(ctx);
    for (auto &pg : m->pages) {
        if (pg.vpn == vpn) {
            out->host_ptr = pg.data.data();
            out->phys_addr = vpn << 12;
            out->perm_flags = pg.perms;
            out->valid = true;
            return true;
        }
    }
    return false;
}

static void test_eval_table_and_flow_masks() {
    static_assert(sizeof(nterp::NterpEvalRule) == 16, "NterpEvalRule size invariant");
    uint32_t alu32_cnt = 0, alu64_cnt = 0;
    for (uint32_t i = 0; i < nterp::kNterpTotalSpecs; ++i) {
        const nterp::NterpEvalRule &r = nterp::kNterpEvalRules[i];
        CHECK(r.dispatch <= nterp::NTERP_EDISP_RT_GEOM);
        CHECK(r.lanes == 1u || r.lanes == 2u || r.lanes == 4u);
        if (r.dispatch == nterp::NTERP_EDISP_ALU32) ++alu32_cnt;
        if (r.dispatch == nterp::NTERP_EDISP_ALU64) ++alu64_cnt;
    }
    CHECK(alu32_cnt >= 350u);
    CHECK(alu64_cnt >= 50u);

    CHECK(nterp::nterp_flow_to_wait_mask(0u) == 0x00u);
    for (uint8_t f = 1u; f <= 7u; ++f) {
        CHECK(nterp::nterp_flow_to_wait_mask(f) == f);
    }
    CHECK(nterp::nterp_flow_to_wait_mask(8u) == 0x47u);
    CHECK(nterp::nterp_flow_to_wait_mask(9u) == 0xFFu);
    CHECK(nterp::nterp_flow_to_wait_mask(10u) == 0x00u);
    CHECK(nterp::nterp_flow_to_wait_mask(12u) == 0xFFu);
    CHECK(nterp::nterp_flow_to_wait_mask(13u) == 0x00u);
    CHECK(nterp::nterp_flow_to_wait_mask(15u) == 0xFFu);
    std::printf("  [OK] kNterpEvalRules[639] & flow_control_m wait masks verified (alu32=%u alu64=%u)\n",
                alu32_cnt, alu64_cnt);
}

static void test_generated_alu_evaluator() {
    nterp::NterpWarpState w{};
    w.init(11u, 16u);
    w.active_mask = 0x000Fu;

    for (uint8_t l = 0; l < 4u; ++l) {
        w.gpr[l][0] = 10u + l;
        w.gpr[l][1] = 20u + l * 2u;
        w.gpr[l][2] = 0x0000FFFFu;
        w.gpr[l][3] = 0x00000001u;
        w.gpr[l][4] = f32_bits(1.5f + static_cast<float>(l));
        w.gpr[l][5] = f32_bits(2.0f);
        w.gpr[l][6] = f32_bits(0.5f);
    }

    // 32-bit integer add
    uint16_t op_iadd = find_opcode("IADD", "u32");
    CHECK(nterp::nterp_eval_alu_warp(w, make_alu_insn(op_iadd, 10u, 0u, 1u)));
    for (uint8_t l = 0; l < 4u; ++l) {
        CHECK(w.gpr[l][10] == (10u + l) + (20u + l * 2u));
    }

    // 64-bit integer add across register pair
    w.gpr[0][20] = 0xFFFFFFFFu;
    w.gpr[0][21] = 0x00000001u;
    w.gpr[0][22] = 0x00000002u;
    w.gpr[0][23] = 0x00000000u;
    uint16_t op_iadd64 = find_opcode("IADD", "u64");
    CHECK(nterp::nterp_eval_alu_warp(w, make_alu_insn(op_iadd64, 24u, 20u, 22u)));
    CHECK(w.gpr[0][24] == 0x00000001u);
    CHECK(w.gpr[0][25] == 0x00000002u);

    // SWAR v2s16 lane isolation (no carry from low halfword into high halfword)
    uint16_t op_swar16 = find_opcode("IADD", "v2s16");
    CHECK(nterp::nterp_eval_alu_warp(w, make_alu_insn(op_swar16, 11u, 2u, 3u)));
    CHECK(w.gpr[0][11] == 0x00000000u);

    // SWAR v4u8 lane isolation (no carry from byte 0 into byte 1)
    w.gpr[0][2] = 0x000000FFu;
    w.gpr[0][3] = 0x00000001u;
    uint16_t op_swar8 = find_opcode("IADD", "v4u8", 10u);
    CHECK(nterp::nterp_eval_alu_warp(w, make_alu_insn(op_swar8, 12u, 2u, 3u)));
    CHECK(w.gpr[0][12] == 0x00000000u);

    // FP32 FMA + F32_TO_S32 + S32_TO_F32
    uint16_t op_fma = find_opcode("FMA", "f32");
    CHECK(nterp::nterp_eval_alu_warp(w, make_alu_insn(op_fma, 13u, 4u, 5u, 6u)));
    for (uint8_t l = 0; l < 4u; ++l) {
        float expected = (1.5f + static_cast<float>(l)) * 2.0f + 0.5f;
        CHECK(std::fabs(bits_f32(w.gpr[l][13]) - expected) < 1e-6f);
    }

    // Stage C NEW-1 write-mask distinction: packed_v2_mask.h1 (FADD.v2f16) vs scalar_h1.h1 (F32_TO_F16)
    // 1.0h = 0x3C00, 2.0h = 0x4000, 3.0h = 0x4200
    uint16_t op_fadd_v2f16 = find_opcode("FADD", "v2f16");
    uint16_t op_f32_to_f16 = find_opcode("F32_TO_F16", "");
    w.gpr[0][14] = 0xAABBCCDDu;
    w.gpr[0][2] = (0x4000u << 16) | 0x3C00u; // {1.0h, 2.0h}
    w.gpr[0][3] = (0x3C00u << 16) | 0x3C00u; // {1.0h, 1.0h} -> sum {2.0h, 3.0h} = 0x42004000
    auto insn_packed = make_alu_insn(op_fadd_v2f16, 14u, 2u, 3u, 0xFFu, /*h1*/ 2u);
    insn_packed.swz[0] = 2u; insn_packed.swz[1] = 2u; // h01 identity swizzle
    CHECK(nterp::nterp_eval_alu_warp(w, insn_packed));
    // packed_v2_mask.h1 writes result[31:16]=0x4200 in-place and preserves dst[15:0]=0xCCDD
    CHECK(w.gpr[0][14] == 0x4200CCDDu);

    w.gpr[0][15] = 0xAABBCCDDu;
    w.gpr[0][2] = f32_bits(3.0f);
    auto insn_scalar = make_alu_insn(op_f32_to_f16, 15u, 2u, 0xFFu, 0xFFu, /*h1*/ 2u);
    CHECK(nterp::nterp_eval_alu_warp(w, insn_scalar));
    // scalar_h1.h1 shifts scalar result[15:0]=0x4200 into dst[31:16] and preserves dst[15:0]=0xCCDD
    CHECK(w.gpr[0][15] == 0x4200CCDDu);

    // Single-lane fast path equivalence
    nterp::NterpWarpState w2 = w;
    w.gpr[2][16] = 0u;
    w2.gpr[2][16] = 0u;
    w.active_mask = (1u << 2u);
    CHECK(nterp::nterp_eval_alu_warp(w, make_alu_insn(op_iadd, 16u, 0u, 1u)));
    CHECK(nterp::nterp_eval_alu_single_lane(w2, make_alu_insn(op_iadd, 16u, 0u, 1u), 2u));
    CHECK(w.gpr[2][16] == w2.gpr[2][16]);

    std::printf("  [OK] Generated Layer-2 evaluator (ALU32/ALU64/SWAR/FP/StageC/single-lane) verified\n");
}

static void test_live_shader_scoreboard_fuzz_20_seeds() {
    // Build a 6-instruction Valhall compute shader:
    //   0: LOAD.i32.slot0  r10, [r0 + 0]    (flow=0: async issue on slot 0)
    //   1: LOAD.i32.slot1  r11, [r0 + 4]    (flow=0: async issue on slot 1)
    //   2: NOP.wait01                       (flow=3: wait slots 0 & 1 -> seeded cross-slot retirement)
    //   3: IADD.u32        r12, r10, r11    (flow=0)
    //   4: STORE.i32       r12, [r0 + 16]   (flow=15: end)
    const uint16_t op_load  = find_opcode("LOAD", "i32", 11u);
    const uint16_t op_nop   = find_opcode("NOP", "", 11u);
    const uint16_t op_iadd  = find_opcode("IADD", "u32", 11u);
    const uint16_t op_store = find_opcode("STORE", "i32", 11u);

    const uint64_t prog[5] = {
        encode_from_meta(op_load,  10u, 0u, 0xFFu, 0xFFu, /*flow*/ 0u, /*slot*/ 0u, /*off*/ 0u) | (1ULL << 33),
        encode_from_meta(op_load,  11u, 0u, 0xFFu, 0xFFu, /*flow*/ 0u, /*slot*/ 1u, /*off*/ 4u) | (1ULL << 33),
        encode_from_meta(op_nop,   0xFFu, 0xFFu, 0xFFu, 0xFFu, /*flow=wait01*/ 3u, 0u, 0u),
        encode_from_meta(op_iadd,  12u, 10u, 11u, 0xFFu, /*flow*/ 0u, 0u, 0u),
        encode_from_meta(op_store, 12u, 0u, 0xFFu, 0xFFu, /*flow=end*/ 15u, 0u, /*off*/ 16u),
    };

    // Verify all 5 instructions decode cleanly
    for (int i = 0; i < 5; ++i) {
        nterp::NterpInsn dec{};
        CHECK(nterp::nterp_decode(prog[i], 11u, &dec) == nterp::NTERP_FAULT_NONE);
    }

    MockMmu mmu{};
    MockPage pg{};
    pg.vpn = 0x1000ULL;
    pg.data.assign(4096u, 0u);
    pg.perms = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    uint32_t v0 = 0x12340000u, v1 = 0x00005678u;
    std::memcpy(pg.data.data() + 0u, &v0, 4u);
    std::memcpy(pg.data.data() + 4u, &v1, 4u);
    mmu.pages.push_back(std::move(pg));

    vulkend_mem_ops_t ops{};
    ops.lookup_page = mock_lookup;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &mmu);
    CHECK(mem != nullptr);

    vulkend_dispatch_ctx_t disp{};
    disp.mem = mem;
    disp.as_nr = 0u;
    disp.gpu_arch = 11u;
    disp.code = reinterpret_cast<const uint8_t *>(prog);
    disp.code_bytes = sizeof(prog);
    disp.wg_count[0] = disp.wg_count[1] = disp.wg_count[2] = 1u;
    disp.wg_size[0] = disp.wg_size[1] = disp.wg_size[2] = 1u;
    disp.ssbo_count = 1u;
    disp.ssbo_vas[0] = 0x1000ULL << 12;

    // Baseline seed=0
    uint32_t baseline_out = 0u;
    {
        nterp::NterpVulkendAdapter adapter{};
        adapter.scoreboard_fuzz_seed = 0u;
        CHECK(adapter.execute_dispatch(&disp) == 0);
        CHECK(adapter.scoreboard_retirements == 0u);
        std::memcpy(&baseline_out, mmu.pages[0].data.data() + 16u, 4u);
        CHECK(baseline_out == (v0 + v1));
    }

    // Sweep seeds 1..20 (1..10 via adapter field, 11..20 via NTERP_FUZZ_SCOREBOARD_SEED env var)
    for (uint64_t seed = 1u; seed <= 20u; ++seed) {
        uint32_t zero = 0u;
        std::memcpy(mmu.pages[0].data.data() + 16u, &zero, 4u);

        nterp::NterpVulkendAdapter adapter{};
        if (seed <= 10u) {
            unsetenv("NTERP_FUZZ_SCOREBOARD_SEED");
            adapter.scoreboard_fuzz_seed = seed;
        } else {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(seed));
            setenv("NTERP_FUZZ_SCOREBOARD_SEED", buf, 1);
            adapter.scoreboard_fuzz_seed = 0u;
        }

        CHECK(adapter.execute_dispatch(&disp) == 0);
        CHECK(adapter.scoreboard_retirements >= 2u);
        uint32_t got = 0u;
        std::memcpy(&got, mmu.pages[0].data.data() + 16u, 4u);
        CHECK(got == baseline_out);
    }
    unsetenv("NTERP_FUZZ_SCOREBOARD_SEED");

    // Verify deferral is genuine: omitting NOP.wait01 leaves r10/r11 uncommitted at IADD under seed=1.
    const uint64_t prog_no_wait[4] = {
        encode_from_meta(op_load,  10u, 0u, 0xFFu, 0xFFu, /*flow*/ 0u, /*slot*/ 0u, /*off*/ 0u) | (1ULL << 33),
        encode_from_meta(op_load,  11u, 0u, 0xFFu, 0xFFu, /*flow*/ 0u, /*slot*/ 1u, /*off*/ 4u) | (1ULL << 33),
        encode_from_meta(op_iadd,  12u, 10u, 11u, 0xFFu, /*flow*/ 0u, 0u, 0u),
        encode_from_meta(op_store, 12u, 0u, 0xFFu, 0xFFu, /*flow=end*/ 15u, 0u, /*off*/ 16u),
    };
    disp.code = reinterpret_cast<const uint8_t *>(prog_no_wait);
    disp.code_bytes = sizeof(prog_no_wait);
    {
        uint32_t zero = 0u;
        std::memcpy(mmu.pages[0].data.data() + 16u, &zero, 4u);
        nterp::NterpVulkendAdapter adapter{};
        adapter.scoreboard_fuzz_seed = 1u;
        CHECK(adapter.execute_dispatch(&disp) == 0);
        uint32_t got = 0xDEADBEEFu;
        std::memcpy(&got, mmu.pages[0].data.data() + 16u, 4u);
        // Because r10/r11 were deferred in slots 0 and 1 and never waited before IADD, IADD saw 0 + 0 == 0.
        CHECK(got == 0u);
        CHECK(adapter.scoreboard_retirements == 2u);
    }

    vulkend_mem_destroy(mem);
    std::printf("  [OK] Live multi-slot shader NTERP_FUZZ_SCOREBOARD_SEED=1..20 & deferred-write hazard verified\n");
}


static void test_v56_wave5_semantic_regressions() {
    nterp::NterpWarpState w{};
    w.init(11u, 16u);
    w.active_mask = 0x0001u;

    // 1. apply_int_swz32: Valhall integer swizzle codes (h0=2, h1=3, b0..b3=4..7).
    // Reference: specs/valhall_v9_v14/isa-v9-v14.xml int_swz_m.
    w.gpr[0][0] = 0x8002FF04u;
    w.gpr[0][1] = 0x00000000u;
    const uint16_t op_iadd_u32 = find_opcode("IADD", "u32");
    const uint16_t op_iadd_s32 = find_opcode("IADD", "s32");

    auto insn_h0_u = make_alu_insn(op_iadd_u32, 10u, 0u, 1u);
    insn_h0_u.swz[0] = 2u; // h0 zero-extended
    CHECK(nterp::nterp_eval_alu_warp(w, insn_h0_u));
    CHECK(w.gpr[0][10] == 0x0000FF04u);

    auto insn_h1_u = make_alu_insn(op_iadd_u32, 10u, 0u, 1u);
    insn_h1_u.swz[0] = 3u; // h1 zero-extended
    CHECK(nterp::nterp_eval_alu_warp(w, insn_h1_u));
    CHECK(w.gpr[0][10] == 0x00008002u);

    auto insn_h1_s = make_alu_insn(op_iadd_s32, 10u, 0u, 1u);
    insn_h1_s.swz[0] = 3u; // h1 sign-extended
    CHECK(nterp::nterp_eval_alu_warp(w, insn_h1_s));
    CHECK(w.gpr[0][10] == 0xFFFF8002u);

    auto insn_b2_u = make_alu_insn(op_iadd_u32, 10u, 0u, 1u);
    insn_b2_u.swz[0] = 6u; // b2 zero-extended
    CHECK(nterp::nterp_eval_alu_warp(w, insn_b2_u));
    CHECK(w.gpr[0][10] == 0x00000002u);

    // 2. read_src64_widened: Valhall 64-bit integer widen swizzle (w0=8, w1=9).
    // Reference: PanVK / libGLES_mali.so 64-bit SSBO address arithmetic (IADD.u64 rX, rBase, rIdx.w0).
    w.gpr[0][20] = 0x00001000u;
    w.gpr[0][21] = 0x00000005u;
    w.gpr[0][22] = 0x00000040u;
    w.gpr[0][23] = 0x00000080u;
    const uint16_t op_iadd_u64 = find_opcode("IADD", "u64");
    auto insn_w0 = make_alu_insn(op_iadd_u64, 24u, 20u, 22u);
    insn_w0.swz[1] = 8u; // w0 -> zero-extend low 32-bit word of src1 (0x40)
    CHECK(nterp::nterp_eval_alu_warp(w, insn_w0));
    CHECK(w.gpr[0][24] == 0x00001040u && w.gpr[0][25] == 0x00000005u);

    auto insn_w1 = make_alu_insn(op_iadd_u64, 24u, 20u, 22u);
    insn_w1.swz[1] = 9u; // w1 -> zero-extend high 32-bit word of src1 (0x80)
    CHECK(nterp::nterp_eval_alu_warp(w, insn_w1));
    CHECK(w.gpr[0][24] == 0x00001080u && w.gpr[0][25] == 0x00000005u);

    // 3. RSHIFT.v2i16 scalar byte shift broadcast (swz[1] >= 4 replicates byte to both 16-bit lanes).
    // Reference: ARM DDK r54p3 dEQP-VK.subgroups.basic.compute.subgroupelect insn 00b5be1011c0c977
    // (RSHIFT.v2i16 dst, r55, 0x04.b0, 0) where both lx (h0) and ly (h1) must shift right by 4.
    const uint16_t op_rshift_v2 = find_opcode("RSHIFT", "v2i16");
    w.gpr[0][2] = (0x0030u << 16) | 0x0020u; // {lx=0x20, ly=0x30}
    w.gpr[0][3] = 0x00000004u;               // b0 = 4
    w.gpr[0][4] = 0x00000000u;
    auto insn_rsh = make_alu_insn(op_rshift_v2, 11u, 2u, 3u, 4u);
    insn_rsh.swz[0] = 2u; // h01
    insn_rsh.swz[1] = 4u; // b0 -> broadcast {4, 4}
    CHECK(nterp::nterp_eval_alu_warp(w, insn_rsh));
    CHECK(w.gpr[0][11] == ((0x0003u << 16) | 0x0002u));

    // 4. ICMP.v2u16 2-lane 16-bit unsigned compare with v2i16 swizzle.
    const uint16_t op_icmp_v2 = find_opcode("ICMP", "v2u16");
    w.gpr[0][2] = (0x0005u << 16) | 0x0003u; // {3, 5}
    w.gpr[0][3] = (0x0005u << 16) | 0x0009u; // {9, 5}
    auto insn_icmp = make_alu_insn(op_icmp_v2, 12u, 2u, 3u);
    insn_icmp.swz[0] = 2u; // h01
    insn_icmp.swz[1] = 2u; // h01
    insn_icmp.cmpf_muxf = 0u; // EQ
    insn_icmp.raw = (insn_icmp.raw & ~(3ULL << 30)) | (2ULL << 30); // result_type=m1 (0xFFFF)
    CHECK(nterp::nterp_eval_alu_warp(w, insn_icmp));
    // Lane 0: 3 == 9 (false -> 0x0000); Lane 1: 5 == 5 (true -> 0xFFFF)
    CHECK(w.gpr[0][12] == 0xFFFF0000u);

    // 5. BITREV.i32 .h1 write mask (mov_imm_v2 policy: preserves low halfword, writes high halfword).
    const uint16_t op_bitrev = find_opcode("BITREV", "i32");
    w.gpr[0][13] = 0x11112222u;
    w.gpr[0][2]  = 0x00008000u; // bitrev32(0x00008000) == 0x00010000 (h1=0x0001)
    auto insn_brev = make_alu_insn(op_bitrev, 13u, 2u, 0xFFu, 0xFFu, /*h1*/ 2u);
    CHECK(nterp::nterp_eval_alu_warp(w, insn_brev));
    CHECK(w.gpr[0][13] == 0x00012222u);

    // 6. Compute preload r55 = (ly << 16) | lx, r56 = lz, plus BRANCH combine (h0=1, h1=2).
    // Shader stores r55 at [r0+0], r56 at [r0+4], then branches on r55.h1 != 0 (skipping poison store).
    const uint16_t op_store  = find_opcode("STORE", "i32", 11u);
    const uint16_t op_branch = find_opcode("BRANCH", "", 11u);
    const uint16_t op_movimm = find_opcode("MOV_IMM", "i32", 11u);
    const uint16_t op_nop    = find_opcode("NOP", "", 11u);

    // Branch offset = +1 (skips 1 insn because BRANCH rel_from_pc = raw_off + 1 -> +2 insns from PC)
    uint64_t br_h1_nz = encode_from_meta(op_branch, 0xFFu, 55u, 0xFFu, 0xFFu, /*flow*/ 0u, 0u, /*off*/ 1u);
    br_h1_nz &= ~(7ULL << 37);
    br_h1_nz |= (2ULL << 37); // branch_combine_m = 2 (h1)
    br_h1_nz &= ~(1ULL << 36); // branch_negate_m = 0 (NZ: branch if r55.h1 != 0)

    const uint64_t prog_preload[6] = {
        encode_from_meta(op_store,  55u, 0u, 0xFFu, 0xFFu, /*flow*/ 0u, 0u, /*off*/ 0u),
        encode_from_meta(op_store,  56u, 0u, 0xFFu, 0xFFu, /*flow*/ 0u, 0u, /*off*/ 4u),
        br_h1_nz,
        encode_from_meta(op_movimm, 14u, 0xFFu, 0xFFu, 0xFFu, /*flow*/ 0u, 0u, 0xBAD0BEEFu),
        encode_from_meta(op_store,  14u, 0u, 0xFFu, 0xFFu, /*flow*/ 0u, 0u, /*off*/ 8u),
        encode_from_meta(op_nop,    0xFFu, 0xFFu, 0xFFu, 0xFFu, /*flow=end*/ 15u, 0u, 0u),
    };
    // Verify branch target skips insn 3 (MOV_IMM) and lands on insn 4 (STORE r14=0 -> 0 at [r0+8])
    // Wait: if raw_off = 1, rel_from_pc = 2 -> PC(2) + 2 = 4 (stores r14=0, skipping poison MOV_IMM at 3).
    MockMmu mmu{};
    MockPage pg{};
    pg.vpn = 0x2000ULL;
    pg.data.assign(4096u, 0u);
    pg.perms = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.pages.push_back(std::move(pg));

    vulkend_mem_ops_t ops{};
    ops.lookup_page = mock_lookup;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &mmu);
    CHECK(mem != nullptr);

    vulkend_dispatch_ctx_t disp{};
    disp.mem = mem;
    disp.as_nr = 0u;
    disp.gpu_arch = 11u;
    disp.code = reinterpret_cast<const uint8_t *>(prog_preload);
    disp.code_bytes = sizeof(prog_preload);
    disp.wg_count[0] = disp.wg_count[1] = disp.wg_count[2] = 1u;
    // Dispatch 1x3x2 workgroup so last lane has lx=0, ly=2, lz=1 (r55=0x00020000, r56=1).
    disp.wg_size[0] = 1u;
    disp.wg_size[1] = 3u;
    disp.wg_size[2] = 2u;
    disp.ssbo_count = 1u;
    disp.ssbo_vas[0] = 0x2000ULL << 12;

    nterp::NterpVulkendAdapter adapter{};
    CHECK(adapter.execute_dispatch(&disp) == 0);
    uint32_t got_r55 = 0, got_r56 = 0, got_flag = 0xFFFFFFFFu;
    std::memcpy(&got_r55,  mmu.pages[0].data.data() + 0u, 4u);
    std::memcpy(&got_r56,  mmu.pages[0].data.data() + 4u, 4u);
    std::memcpy(&got_flag, mmu.pages[0].data.data() + 8u, 4u);
    // Final lane executed (lx=0, ly=2, lz=1): r55 = (2 << 16) | 0, r56 = 1.
    CHECK(got_r55 == ((2u << 16) | 0u));
    CHECK(got_r56 == 1u);
    // For lane (lx=0, ly=2, lz=1), r55.h1 == 2 != 0 -> branch taken -> skipped poison 0xBAD0BEEF.
    CHECK(got_flag == 0u);

    vulkend_mem_destroy(mem);
    std::printf("  [OK] Wave-5 semantic regressions (swz32/widen64/RSHIFT.v2i16/ICMP.v2u16/BITREV.h1/r55-r56/BRANCH.h1) verified\n");
}

} // namespace

int main() {
    test_eval_table_and_flow_masks();
    test_generated_alu_evaluator();
    test_live_shader_scoreboard_fuzz_20_seeds();
    test_v56_wave5_semantic_regressions();
    std::printf("[PASS] test_nterp_v56_dsl_scoreboard\n");
    return 0;
}
