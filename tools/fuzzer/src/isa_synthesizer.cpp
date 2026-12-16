#include "fuzzer/isa_synthesizer.h"

#include "nterp/nterp.h"
#include "nterp_isa_tables_gen.h"

#include <algorithm>
#include <cstring>
#include <unordered_set>
#include <vector>

namespace panthor::fuzzer {

namespace {

constexpr uint64_t kNopEnd = 0x0000c00000000000ULL | (15ULL << 59);
constexpr uint8_t kFlowEnd = 15u;

uint64_t enc_mov_i32(uint8_t dst, uint8_t src0, uint8_t flow = 0u) {
    return 0x0091c00000000000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (static_cast<uint64_t>(dst & 0x3Fu) << 40) | src0;
}

uint64_t enc_iadd_u32(uint8_t dst, uint8_t src0, uint8_t src1, uint8_t flow = 0u) {
    return 0x00a0c00000000000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (static_cast<uint64_t>(dst & 0x3Fu) << 40) |
           (static_cast<uint64_t>(src1) << 8) | src0;
}

uint64_t enc_iadd_imm_i32(uint8_t dst, uint8_t src0, int32_t imm32, uint8_t flow = 0u) {
    return 0x0110c00000000000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (static_cast<uint64_t>(dst & 0x3Fu) << 40) |
           (static_cast<uint64_t>(static_cast<uint32_t>(imm32)) << 8) | src0;
}

uint64_t enc_icmp_s32(uint8_t dst, uint8_t src0, uint8_t src1, uint8_t cmpf, uint8_t flow = 0u) {
    return 0x00f8c00000c00000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (static_cast<uint64_t>(dst & 0x3Fu) << 40) |
           (static_cast<uint64_t>(cmpf & 7u) << 32) |
           (static_cast<uint64_t>(src1) << 8) | src0;
}

uint64_t enc_branch(uint8_t src0, int32_t rel_from_next, bool is_z,
                    uint8_t comb = 0u, uint8_t flow = 0u) {
    return 0x001fc00000000000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (static_cast<uint64_t>(comb & 7u) << 37) |
           (static_cast<uint64_t>(is_z ? 1u : 0u) << 36) |
           ((static_cast<uint64_t>(rel_from_next) & 0x07FFFFFFULL) << 8) |
           static_cast<uint64_t>(src0);
}

uint64_t enc_jmp(int32_t rel_from_next, uint8_t flow = 0u) {
    return enc_branch(0xC0u, rel_from_next, true, 0u, flow);
}

void set_flow_end(std::vector<uint64_t> &words) {
    if (!words.empty()) {
        words.back() = (words.back() & ~(0xFULL << 59)) | (static_cast<uint64_t>(kFlowEnd) << 59);
    }
}

uint32_t rand_int_u32(std::mt19937_64 &rng) {
    static constexpr uint32_t kEdges[] = {
        0u, 1u, 2u, 0x0000FFFFu, 0xFFFF0000u, 0x7FFFFFFFu,
        0x80000000u, 0xFFFFFFFFu, 0x00FF00FFu, 0x12345678u, 0xDEADBEEFu,
    };
    if ((rng() % 4u) == 0u) {
        return kEdges[rng() % (sizeof(kEdges) / sizeof(kEdges[0]))];
    }
    return static_cast<uint32_t>(rng());
}

/**
 * Synthesizes a legal 64-bit Valhall instruction word for `spec_id` on `io_arch`
 * using the exact field metadata in `nterp::kNterpOpMeta`, including ~20% `^rN`
 * register-discard bit (`0x40`) toggling on GPR reads and full restrict-rule
 * enforcement.
 */
bool synth_spec_word(uint32_t spec_id,
                     uint8_t &io_arch,
                     uint8_t dst_reg,
                     const std::vector<uint8_t> &read_regs,
                     std::mt19937_64 &rng,
                     uint8_t flow,
                     bool allow_discard_toggle,
                     uint64_t &out_word) {
    if (spec_id >= nterp::kNterpTotalSpecs) return false;
    const nterp::NterpOpMeta &m = nterp::kNterpOpMeta[spec_id];
    uint8_t arch = io_arch;
    if (arch < m.since || arch > m.until) {
        arch = (m.since <= 11u && 11u <= m.until) ? 11u : m.since;
    }

    const uint64_t mask = m.mask | m.reserved_zero | m.reserved_one;
    uint64_t word = m.value | m.reserved_one;
    uint64_t dyn = 0ULL;

    if (m.dst_pos != 255u && m.dst_w > 0u) {
        const uint64_t dmask = (1ULL << m.dst_w) - 1ULL;
        dyn |= (static_cast<uint64_t>(dst_reg) & dmask) << m.dst_pos;
    }

    for (int s = 0; s < 4; ++s) {
        const uint8_t pos = m.src_pos[s];
        if (pos == 255u) continue;
        uint8_t r = read_regs.empty()
                        ? static_cast<uint8_t>(rng() % 8u)
                        : read_regs[rng() % read_regs.size()];
        // Toggle Valhall register-discard bit (^rN, 0x40..0x7F) on ~20% of GPR reads.
        if (allow_discard_toggle && r < 64u && (rng() % 5u) == 0u) {
            r |= 0x40u;
        }
        dyn |= static_cast<uint64_t>(r) << pos;
    }

    if (m.imm_pos != 255u && m.imm_w > 0u) {
        const int32_t imm_s = static_cast<int32_t>(rng() % 1025u) - 512;
        const uint64_t imask = (m.imm_w >= 64u) ? ~0ULL : ((1ULL << m.imm_w) - 1ULL);
        dyn |= (static_cast<uint64_t>(static_cast<uint32_t>(imm_s)) & imask) << m.imm_pos;
    }

    if (m.cmpf_pos != 255u && m.cmpf_w > 0u) {
        dyn |= static_cast<uint64_t>(rng() % 6u) << m.cmpf_pos;
        if (std::strcmp(m.name, "CSEL") != 0) {
            static constexpr uint64_t kResTypes[3] = {0ULL, 1ULL, 2ULL};
            dyn |= kResTypes[rng() % 3u] << 30;
        }
    }

    if (m.muxf_pos != 255u) {
        dyn |= static_cast<uint64_t>(rng() % 4u) << m.muxf_pos;
    }

    word = (word & mask) | (dyn & ~mask);

    // Randomize valid lane swizzles for v2* instructions.
    const bool is_v2 = (m.variant && std::strncmp(m.variant, "v2", 2) == 0);
    if (is_v2) {
        for (int s = 0; s < 2; ++s) {
            if (m.swz_pos[s] != 255u && m.swz_w[s] >= 2u) {
                const uint64_t sm = ((1ULL << m.swz_w[s]) - 1ULL) << m.swz_pos[s];
                if ((mask & sm) == 0ULL) {
                    word = (word & ~sm) | (static_cast<uint64_t>(rng() % 4u) << m.swz_pos[s]);
                }
            }
        }
    }

    // Randomize Stage C dest_width on packed_v2_mask / scalar_h1 ops; keep 3 on full32 f32 ops
    // to avoid implementation-defined f32->f16 NaN payload narrowing diffs.
    if (m.dest_width_pos != 255u && m.dest_width_w >= 2u) {
        const uint64_t dw_mask = ((1ULL << m.dest_width_w) - 1ULL) << m.dest_width_pos;
        if ((mask & dw_mask) == 0ULL) {
            const bool is_f32_full =
                (m.dest_kind == nterp::NTERP_DEST_FULL32 &&
                 m.variant && std::strcmp(m.variant, "f32") == 0);
            const uint64_t dw = is_f32_full ? 3ULL : (1ULL + (rng() % 3u));
            word = (word & ~dw_mask) | (dw << m.dest_width_pos);
        }
    }

    // Randomize abs/neg modifiers on ~25% of eligible operands.
    for (int s = 0; s < 2; ++s) {
        if (m.abs_pos[s] != 255u && (mask & (1ULL << m.abs_pos[s])) == 0ULL && (rng() % 4u) == 0u) {
            word |= (1ULL << m.abs_pos[s]);
        }
        if (m.neg_pos[s] != 255u && (mask & (1ULL << m.neg_pos[s])) == 0ULL && (rng() % 4u) == 0u) {
            word |= (1ULL << m.neg_pos[s]);
        }
    }

    // Enforce all spec restrict rules.
    for (uint8_t r = 0; r < m.restrict_count; ++r) {
        const auto &rule = nterp::kNterpRestrictRules[m.restrict_start + r];
        const uint64_t fmask = (rule.width >= 64u) ? ~0ULL : ((1ULL << rule.width) - 1ULL);
        const uint64_t cur = (word >> rule.pos) & fmask;
        if (cur >= 64u || (((rule.allowed_mask >> cur) & 1ULL) == 0ULL && rule.allowed_mask != 0ULL)) {
            uint64_t cands[64];
            uint32_t ncand = 0;
            uint32_t lim = (rule.width < 6u) ? (1u << rule.width) : 64u;
            for (uint32_t c = 0; c < lim; ++c) {
                if ((rule.allowed_mask >> c) & 1ULL) cands[ncand++] = c;
            }
            if (ncand > 0u) {
                const uint64_t pick = cands[rng() % ncand];
                word = (word & ~(fmask << rule.pos)) | ((pick & fmask) << rule.pos);
            }
        }
    }

    if ((mask & (0xFULL << 59)) == 0ULL) {
        word = (word & ~(0xFULL << 59)) | (static_cast<uint64_t>(flow & 0xFu) << 59);
    }

    auto try_decode = [&](uint64_t cand) -> bool {
        nterp::NterpInsn dec{};
        return nterp::nterp_decode(cand, arch, &dec) == nterp::NTERP_FAULT_NONE &&
               dec.opcode == spec_id;
    };

    if (try_decode(word)) {
        io_arch = arch;
        out_word = word;
        return true;
    }

    // Fall back to canonical restricted base + flow.
    uint64_t base = (m.value | m.reserved_one) & ~m.reserved_zero;
    for (uint8_t r = 0; r < m.restrict_count; ++r) {
        const auto &rule = nterp::kNterpRestrictRules[m.restrict_start + r];
        const uint64_t fmask = (rule.width >= 64u) ? ~0ULL : ((1ULL << rule.width) - 1ULL);
        const uint64_t cur = (base >> rule.pos) & fmask;
        if (cur >= 64u || (((rule.allowed_mask >> cur) & 1ULL) == 0ULL && rule.allowed_mask != 0ULL)) {
            const uint64_t best = static_cast<uint64_t>(__builtin_ctzll(rule.allowed_mask));
            base = (base & ~(fmask << rule.pos)) | ((best & fmask) << rule.pos);
        }
    }
    if ((mask & (0xFULL << 59)) == 0ULL) {
        base = (base & ~(0xFULL << 59)) | (static_cast<uint64_t>(flow & 0xFu) << 59);
    }
    if (try_decode(base)) {
        io_arch = arch;
        out_word = base;
        return true;
    }
    return false;
}

struct A1SpecPool {
    std::vector<uint32_t> alu32;
    std::vector<uint32_t> alu64;
};

const A1SpecPool &get_a1_spec_pool(uint8_t gpu_arch) {
    static A1SpecPool cached[16];
    static bool built[16] = {};
    const uint8_t idx = (gpu_arch < 16u) ? gpu_arch : 11u;
    if (built[idx]) return cached[idx];

    static const std::unordered_set<std::string> kSafeAlu32Names = {
        "IADD", "IADD_IMM", "ISUB", "IMUL", "IABS", "HADD", "SHADD", "IDPADD",
        "AND", "OR", "XOR", "AND_IMM", "OR_IMM", "XOR_IMM", "NOT",
        "MOV", "MOV_IMM", "SWZ", "MKVEC",
        "LSHIFT", "LSHIFT_OR", "LSHIFT_AND", "LSHIFT_XOR",
        "RSHIFT", "RSHIFT_OR", "RSHIFT_AND", "RSHIFT_XOR",
        "ARSHIFT", "ARSHIFT_OR", "ARSHIFT_AND", "ARSHIFT_XOR",
        "LROT", "LROT_OR", "LROT_AND", "LROT_XOR",
        "RROT", "RROT_OR", "RROT_AND", "RROT_XOR",
        "CLZ", "POPCOUNT", "BITREV",
        "ICMP", "CSEL", "MUX",
        "S8_TO_S32", "U8_TO_U32", "S16_TO_S32", "U16_TO_U32",
        "V2S8_TO_V2S16", "V2U8_TO_V2U16",
        "FABS", "FNEG",
    };
    static const std::unordered_set<std::string> kSafeAlu64Names = {
        "IADD", "ISUB", "IMUL", "AND", "OR", "XOR", "NOT", "MOV",
        "LSHIFT", "LSHIFT_OR", "LSHIFT_AND", "LSHIFT_XOR",
        "RSHIFT", "RSHIFT_OR", "RSHIFT_AND", "RSHIFT_XOR",
        "ARSHIFT", "ARSHIFT_OR", "ARSHIFT_AND", "ARSHIFT_XOR",
        "LROT", "LROT_OR", "LROT_AND", "LROT_XOR",
        "RROT", "RROT_OR", "RROT_AND", "RROT_XOR",
    };

    A1SpecPool &pool = cached[idx];
    for (uint32_t id = 0; id < nterp::kNterpTotalSpecs; ++id) {
        const auto &m = nterp::kNterpOpMeta[id];
        if (idx < m.since || idx > m.until) continue;
        if (!m.name) continue;
        const std::string name = m.name;
        const std::string var = m.variant ? m.variant : "";
        const bool is_64 = (m.dest_kind == nterp::NTERP_DEST_FULL64 ||
                            var == "i64" || var == "u64" || var == "s64");
        if (is_64) {
            if (kSafeAlu64Names.count(name) > 0u) {
                pool.alu64.push_back(id);
            }
            continue;
        }
        if (kSafeAlu32Names.count(name) == 0u) continue;
        if (name == "CSEL" && (var == "f32" || var == "v2f16" || var == "f16")) continue;
        pool.alu32.push_back(id);
    }
    built[idx] = true;
    return pool;
}

std::vector<uint32_t> find_specs_matching(const std::vector<std::string> &prefixes,
                                          uint8_t gpu_arch) {
    std::vector<uint32_t> out;
    for (uint32_t id = 0; id < nterp::kNterpTotalSpecs; ++id) {
        const auto &m = nterp::kNterpOpMeta[id];
        if (gpu_arch < m.since || gpu_arch > m.until) continue;
        std::string full = m.name;
        if (m.variant && m.variant[0]) {
            full.push_back('.');
            full.append(m.variant);
        }
        for (const auto &p : prefixes) {
            if (full == p ||
                (!p.empty() && p.back() == '*' && full.rfind(p.substr(0, p.size() - 1), 0) == 0)) {
                out.push_back(id);
                break;
            }
        }
    }
    return out;
}

void init_ieee_fp_edge_regs(std::array<uint32_t, 64> &regs, std::mt19937_64 &rng) {
    static constexpr uint32_t kFpEdges[] = {
        0x00000000u,  // +0.0f
        0x80000000u,  // -0.0f
        0x00000001u,  // smallest positive subnormal
        0x80000001u,  // smallest negative subnormal
        0x007FFFFFu,  // largest positive subnormal
        0x3F800000u,  // +1.0f
        0xBF800000u,  // -1.0f
        0x3F000000u,  // +0.5f
        0x40490FDBu,  // pi
        0x4EFFFFFFu,  // largest f32 < INT32_MAX
        0x7F800000u,  // +Inf
        0xFF800000u,  // -Inf
        0x7FC00000u,  // qNaN
        0x7F800001u,  // sNaN
        0x3C00BC00u,  // v2f16(+1.0h, -1.0h)
        0x7C00FC00u,  // v2f16(+Inf_h, -Inf_h)
        0x00018000u,  // v2f16(subnorm_h, -0.0h)
        0x7E003800u,  // v2f16(qNaN_h, +0.5h)
    };
    constexpr size_t kNumEdges = sizeof(kFpEdges) / sizeof(kFpEdges[0]);
    for (uint32_t i = 0; i < 8u; ++i) {
        if ((rng() % 5u) == 0u) {
            regs[i] = static_cast<uint32_t>(rng());
        } else {
            regs[i] = kFpEdges[rng() % kNumEdges];
        }
    }
}

std::vector<uint64_t> gen_alu_seq(const std::vector<uint32_t> &pool,
                                  uint8_t gpu_arch,
                                  uint32_t count,
                                  const std::vector<uint8_t> &write_regs,
                                  const std::vector<uint8_t> &read_regs,
                                  std::mt19937_64 &rng) {
    std::vector<uint64_t> seq;
    seq.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t dst = write_regs[rng() % write_regs.size()];
        uint64_t w = 0;
        uint8_t arch = gpu_arch;
        if (!pool.empty() &&
            synth_spec_word(pool[rng() % pool.size()], arch, dst, read_regs, rng, 0u, true, w)) {
            seq.push_back(w);
        } else {
            seq.push_back(enc_iadd_u32(dst, read_regs[rng() % read_regs.size()],
                                       read_regs[rng() % read_regs.size()], 0u));
        }
    }
    return seq;
}

/**
 * Profile A1: Full 183+ spec bit-exact integer/SWAR/bitwise/shift/ALU64/SHADD
 * synthesis embedded across all 9 Valhall CFG topologies (matching v72 parity).
 */
FuzzCase synth_a1_int_alu(uint64_t seed_id, std::mt19937_64 &rng, uint8_t gpu_arch,
                          bool validate_spirv, bool execute_lockstep) {
    FuzzCase fc{};
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneA_IsaSynth;
    fc.gpu_arch = gpu_arch;
    fc.stage = ShaderStage::Compute;
    fc.compare_mode = CompareMode::ExactBits;
    fc.exec_path = V2sExecPath::ProbeTest;
    fc.validate_spirv = validate_spirv;
    fc.execute_lockstep = execute_lockstep;

    const A1SpecPool &pool = get_a1_spec_pool(gpu_arch);
    for (uint32_t i = 0; i < 8u; ++i) {
        fc.initial_regs[i] = rand_int_u32(rng);
    }

    const uint32_t topo = static_cast<uint32_t>(seed_id % 9u);
    auto &words = fc.valhall_words;

    if (topo == 0u) {
        // straight_ssa
        const uint32_t n = 3u + static_cast<uint32_t>(rng() % 10u);
        words = gen_alu_seq(pool.alu32, gpu_arch, n, {3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}, rng);
        words.push_back(enc_iadd_u32(7, 5, 6, kFlowEnd));
    } else if (topo == 1u) {
        // diamond
        const uint8_t comb = static_cast<uint8_t>(rng() % 5u);
        const bool is_z = (rng() & 1u) != 0u;
        auto then_b = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 4u),
                                  {3, 4, 5}, {0, 1, 2, 3, 4, 5, 6}, rng);
        auto else_b = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 4u),
                                  {3, 4, 5}, {0, 1, 2, 3, 4, 5, 6}, rng);
        auto tail = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 2u),
                                {4, 5, 6}, {1, 2, 3, 4, 5, 6}, rng);
        set_flow_end(tail);
        words.push_back(enc_branch(0, static_cast<int32_t>(then_b.size() + 1u), is_z, comb));
        words.insert(words.end(), then_b.begin(), then_b.end());
        words.push_back(enc_jmp(static_cast<int32_t>(else_b.size())));
        words.insert(words.end(), else_b.begin(), else_b.end());
        words.insert(words.end(), tail.begin(), tail.end());
        static constexpr uint32_t kConds[] = {0u, 1u, 0x00010000u, 0x00010001u};
        fc.initial_regs[0] = kConds[rng() % 4u];
    } else if (topo == 2u) {
        // nested_diamond
        auto inner_a = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 3u),
                                   {4, 5}, {0, 1, 2, 3, 4, 5}, rng);
        auto inner_b = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 3u),
                                   {4, 5}, {0, 1, 2, 3, 4, 5}, rng);
        auto outer_e = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 3u),
                                   {4, 5}, {0, 1, 2, 3, 4, 5}, rng);
        auto tail = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 2u),
                                {5, 6}, {2, 3, 4, 5, 6}, rng);
        set_flow_end(tail);
        std::vector<uint64_t> inner;
        inner.push_back(enc_branch(1, static_cast<int32_t>(inner_a.size() + 1u),
                                   (rng() & 1u) != 0u, static_cast<uint8_t>(rng() % 5u)));
        inner.insert(inner.end(), inner_a.begin(), inner_a.end());
        inner.push_back(enc_jmp(static_cast<int32_t>(inner_b.size())));
        inner.insert(inner.end(), inner_b.begin(), inner_b.end());
        words.push_back(enc_branch(0, static_cast<int32_t>(inner.size() + 1u),
                                   (rng() & 1u) != 0u, static_cast<uint8_t>(rng() % 5u)));
        words.insert(words.end(), inner.begin(), inner.end());
        words.push_back(enc_jmp(static_cast<int32_t>(outer_e.size())));
        words.insert(words.end(), outer_e.begin(), outer_e.end());
        words.insert(words.end(), tail.begin(), tail.end());
        fc.initial_regs[0] = static_cast<uint32_t>(rng() % 3u);
        fc.initial_regs[1] = static_cast<uint32_t>(rng() % 3u);
    } else if (topo == 3u) {
        // natural_loop
        auto body = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 4u),
                                {1, 2, 3}, {0, 1, 2, 3, 4}, rng);
        words.push_back(enc_branch(0, static_cast<int32_t>(body.size() + 2u), true, 0u));
        words.insert(words.end(), body.begin(), body.end());
        words.push_back(enc_iadd_imm_i32(0, 0, -1));
        words.push_back(enc_jmp(-static_cast<int32_t>(body.size() + 3u)));
        words.push_back(enc_iadd_u32(5, 1, 2, kFlowEnd));
        fc.initial_regs[0] = static_cast<uint32_t>(rng() % 9u);
    } else if (topo == 4u) {
        // nested_loop
        auto inner_b = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 3u),
                                   {3, 4}, {0, 2, 3, 4}, rng);
        const int32_t ilen = static_cast<int32_t>(inner_b.size());
        words.push_back(enc_branch(0, 4 + ilen + 2, true, 0u));
        words.push_back(enc_mov_i32(2, 1));
        words.push_back(enc_branch(2, ilen + 2, true, 0u));
        words.insert(words.end(), inner_b.begin(), inner_b.end());
        words.push_back(enc_iadd_imm_i32(2, 2, -1));
        words.push_back(enc_jmp(-(ilen + 3)));
        words.push_back(enc_iadd_imm_i32(0, 0, -1));
        words.push_back(enc_jmp(-(4 + ilen + 3)));
        words.push_back(enc_iadd_u32(5, 3, 4, kFlowEnd));
        fc.initial_regs[0] = static_cast<uint32_t>(rng() % 5u);
        fc.initial_regs[1] = static_cast<uint32_t>(rng() % 4u);
        fc.initial_regs[2] = 0u;
    } else if (topo == 5u) {
        // loop_break_continue
        auto body = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 3u),
                                {1, 5}, {0, 1, 3, 4, 5}, rng);
        const int32_t exit_pc = 6 + static_cast<int32_t>(body.size()) + 1;
        words.push_back(enc_branch(0, exit_pc - 1, true, 0u));
        words.push_back(enc_iadd_imm_i32(0, 0, -1));
        words.push_back(enc_icmp_s32(2, 0, 3, 0));
        words.push_back(enc_branch(2, exit_pc - 4, false, 0u));
        words.push_back(enc_icmp_s32(2, 0, 4, 0));
        words.push_back(enc_branch(2, -6, false, 0u));
        words.insert(words.end(), body.begin(), body.end());
        const int32_t jmp_pc = static_cast<int32_t>(words.size());
        words.push_back(enc_jmp(-jmp_pc - 1));
        words.push_back(enc_iadd_u32(5, 1, 0, kFlowEnd));
        fc.initial_regs[0] = static_cast<uint32_t>(rng() % 9u);
        fc.initial_regs[2] = 0u;
        fc.initial_regs[3] = static_cast<uint32_t>(rng() % 10u);
        fc.initial_regs[4] = static_cast<uint32_t>(rng() % 10u);
    } else if (topo == 6u) {
        // early_flow_end
        auto body = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 3u),
                                {1, 4}, {0, 1, 4}, rng);
        const int32_t exit_pc = 1 + static_cast<int32_t>(body.size()) + 5;
        words.push_back(enc_branch(0, exit_pc - 1, true, 0u));
        words.insert(words.end(), body.begin(), body.end());
        words.push_back(enc_icmp_s32(2, 0, 3, 0));
        words.push_back(enc_branch(2, 1, true, 0u));
        words.push_back(enc_iadd_imm_i32(4, 1, static_cast<int32_t>(10 + (rng() % 400u)), kFlowEnd));
        words.push_back(enc_iadd_imm_i32(0, 0, -1));
        const int32_t jmp_pc = static_cast<int32_t>(words.size());
        words.push_back(enc_jmp(-jmp_pc - 1));
        words.push_back(enc_iadd_imm_i32(4, 1, static_cast<int32_t>(1 + (rng() % 50u)), kFlowEnd));
        fc.initial_regs[0] = static_cast<uint32_t>(rng() % 8u);
        fc.initial_regs[2] = 0u;
        fc.initial_regs[3] = static_cast<uint32_t>(rng() % 10u);
    } else if (topo == 7u) {
        // irreducible_2entry
        auto alu1 = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 3u),
                                {1, 3}, {0, 1, 2, 3}, rng);
        auto alu2 = gen_alu_seq(pool.alu32, gpu_arch, 1u + static_cast<uint32_t>(rng() % 3u),
                                {1, 3}, {0, 1, 2, 3}, rng);
        const int32_t b1_pc = 1;
        const int32_t b2_pc = b1_pc + static_cast<int32_t>(alu1.size()) + 2;
        const int32_t b3_pc = b2_pc + static_cast<int32_t>(alu2.size()) + 2;
        words.push_back(enc_branch(0, b2_pc - 1, false, 0u));
        words.insert(words.end(), alu1.begin(), alu1.end());
        words.push_back(enc_iadd_imm_i32(2, 2, -1));
        const int32_t b1_br_pc = static_cast<int32_t>(words.size());
        words.push_back(enc_branch(2, b3_pc - b1_br_pc - 1, true, 0u));
        words.insert(words.end(), alu2.begin(), alu2.end());
        words.push_back(enc_iadd_imm_i32(2, 2, -1));
        const int32_t b2_br_pc = static_cast<int32_t>(words.size());
        words.push_back(enc_branch(2, b1_pc - b2_br_pc - 1, false, 0u));
        words.push_back(enc_iadd_u32(4, 1, 3, kFlowEnd));
        fc.initial_regs[0] = static_cast<uint32_t>(rng() & 1u);
        fc.initial_regs[2] = 1u + static_cast<uint32_t>(rng() % 8u);
    } else {
        // alu64_diamond_loop
        const auto &p64 = pool.alu64.empty() ? pool.alu32 : pool.alu64;
        auto then_b = gen_alu_seq(p64, gpu_arch, 1u + static_cast<uint32_t>(rng() % 3u),
                                  {2, 4}, {2, 4, 6}, rng);
        auto else_b = gen_alu_seq(p64, gpu_arch, 1u + static_cast<uint32_t>(rng() % 3u),
                                  {2, 4}, {2, 4, 6}, rng);
        const int32_t exit_pc = 2 + static_cast<int32_t>(then_b.size()) + 1 +
                                static_cast<int32_t>(else_b.size()) + 2;
        words.push_back(enc_branch(0, exit_pc - 1, true, 0u));
        words.push_back(enc_branch(1, static_cast<int32_t>(then_b.size() + 1u), true, 0u));
        words.insert(words.end(), then_b.begin(), then_b.end());
        words.push_back(enc_jmp(static_cast<int32_t>(else_b.size())));
        words.insert(words.end(), else_b.begin(), else_b.end());
        words.push_back(enc_iadd_imm_i32(0, 0, -1));
        const int32_t jmp_pc = static_cast<int32_t>(words.size());
        words.push_back(enc_jmp(-jmp_pc - 1));
        words.push_back(enc_iadd_u32(7, 2, 4, kFlowEnd));
        fc.initial_regs[0] = static_cast<uint32_t>(rng() % 6u);
        fc.initial_regs[1] = static_cast<uint32_t>(rng() & 1u);
    }

    return fc;
}

/**
 * Profile A2: IEEE-754 f32 / v2f16 edge-case synthesis.
 * Splits exact IEEE operations (`CompareMode::FpExactNanCanon`) from
 * transcendental SFU approximations (`CompareMode::FpNanCanon1Ulp`).
 */
FuzzCase synth_a2_fp_float16(uint64_t seed_id, std::mt19937_64 &rng, uint8_t gpu_arch,
                             bool validate_spirv, bool execute_lockstep) {
    FuzzCase fc{};
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneA_IsaSynth;
    fc.gpu_arch = gpu_arch;
    fc.stage = ShaderStage::Compute;
    fc.exec_path = V2sExecPath::ProbeTest;
    fc.validate_spirv = validate_spirv;
    fc.execute_lockstep = execute_lockstep;

    init_ieee_fp_edge_regs(fc.initial_regs, rng);

    const bool transcendental = (seed_id % 4u) == 3u;
    fc.compare_mode = transcendental ? CompareMode::FpNanCanon1Ulp : CompareMode::FpExactNanCanon;

    static const std::vector<std::string> kExactFpSpecs = {
        "FADD.f32", "FMUL.f32", "FMIN.f32", "FMAX.f32",
        "FADD.v2f16", "FMUL.v2f16", "FMA.v2f16", "FMIN.v2f16", "FMAX.v2f16",
        "FCMP.f32", "FCMP.v2f16",
        "FROUND.f32", "FROUND.v2f16",
        "LDEXP.f32", "LDEXP.v2f16",
        "FREXPE.f32", "FREXPM.f32", "FPCLASS.f32",
        "F32_TO_S32", "F32_TO_U32", "S32_TO_F32", "U32_TO_F32",
        "F16_TO_F32", "F32_TO_F16",
    };
    /* Transcendental SFU approximations plus FMA.f32 (non-FMA3 host Lavapipe
     * evaluates GLSL.std.450 Fma as unfused fmul+fadd within 1 ULP). */
    static const std::vector<std::string> kTransFpSpecs = {
        "FMA.f32",
        "FRCP.f32", "FRSQ.f32", "FRCP.f16", "FRSQ.f16",
        "FLOG2.f32", "FEXP2.f32",
    };
    const auto specs = find_specs_matching(transcendental ? kTransFpSpecs : kExactFpSpecs, gpu_arch);

    const std::vector<uint8_t> regs = {0, 1, 2, 3, 4, 5, 6, 7};
    const uint32_t num_insns = 2u + static_cast<uint32_t>(rng() % 4u);
    for (uint32_t i = 0; i < num_insns; ++i) {
        const uint8_t flow = (i + 1u == num_insns) ? kFlowEnd : 0u;
        uint64_t w = 0;
        uint8_t a = gpu_arch;
        const uint8_t dst = static_cast<uint8_t>(rng() % 8u);
        if (!specs.empty() &&
            synth_spec_word(specs[rng() % specs.size()], a, dst, regs, rng, flow, true, w)) {
            fc.valhall_words.push_back(w);
        }
    }
    if (fc.valhall_words.empty()) {
        fc.valhall_words.push_back(kNopEnd);
    } else {
        set_flow_end(fc.valhall_words);
    }
    return fc;
}

/**
 * Profile A3: 48-bit BDA sparse page table (4 mapped pages + unmapped guard page),
 * atomics, and workgroup barriers executed live via libvulkend lockstep diff
 * on a 4x2x1 workgroup.
 */
FuzzCase synth_a3_mem_bda_atomic(uint64_t seed_id, std::mt19937_64 &rng, uint8_t gpu_arch,
                                 bool validate_spirv, bool execute_lockstep) {
    FuzzCase fc{};
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneA_IsaSynth;
    fc.gpu_arch = gpu_arch;
    fc.stage = ShaderStage::Compute;
    fc.compare_mode = CompareMode::ExactBits;
    fc.exec_path = V2sExecPath::VulkendCompute;
    fc.validate_spirv = validate_spirv;
    fc.execute_lockstep = execute_lockstep;
    fc.wg_size = {4u, 2u, 1u};
    fc.wg_count = {1u, 1u, 1u};

    // 4-page sparse 48-bit guest VA table; 0x0000DEAD0000ULL is intentionally unmapped (guard page).
    static constexpr uint64_t kMappedVas[4] = {
        0x000010000000ULL,  // Page 0 (BDA hash slot 0 wrap-around)
        0x00000FFF0000ULL,  // Page 1 (BDA hash slot 4095 collision)
        0x000020004000ULL,  // Page 2 (sparse high VA)
        0x00007F000000ULL,  // Page 3 (48-bit upper range)
    };
    fc.ssbo_snapshots.reserve(4);
    fc.fau_words.reserve(10);
    for (uint32_t p = 0; p < 4u; ++p) {
        SsboSnapshot snap;
        snap.guest_va = kMappedVas[p];
        snap.data.resize(4096u, 0u);
        for (uint32_t off = 0; off < 64u; off += 4u) {
            uint32_t v = static_cast<uint32_t>(rng());
            std::memcpy(snap.data.data() + off, &v, 4u);
        }
        fc.ssbo_snapshots.push_back(std::move(snap));
        fc.fau_words.push_back(static_cast<uint32_t>(kMappedVas[p] & 0xFFFFFFFFULL));
        fc.fau_words.push_back(static_cast<uint32_t>((kMappedVas[p] >> 32) & 0xFFFFFFFFULL));
        fc.initial_regs[p * 2u + 0u] = static_cast<uint32_t>(kMappedVas[p] & 0xFFFFFFFFULL);
        fc.initial_regs[p * 2u + 1u] = static_cast<uint32_t>((kMappedVas[p] >> 32) & 0xFFFFFFFFULL);
    }
    // Unmapped guard VA in FAU[8..9].
    static constexpr uint64_t kGuardVa = 0x0000DEAD0000ULL;
    fc.fau_words.push_back(static_cast<uint32_t>(kGuardVa & 0xFFFFFFFFULL));
    fc.fau_words.push_back(static_cast<uint32_t>((kGuardVa >> 32) & 0xFFFFFFFFULL));

    // Even seeds emit structured live BDA load -> ALU -> barrier -> store/atomic sequences
    // targeting mapped page 0 (FAU u0:u1 = 0x80/0x81) so lockstep diffs real memory writes.
    // Odd seeds synthesize randomized LOAD/STORE/ATOM/LD_BUFFER/BARRIER spec combinations.
    if ((seed_id & 1u) == 0u) {
        const uint32_t imm_add = 1u + static_cast<uint32_t>(rng() % 63u);
        // MOV r0, u0 (lo); MOV r1, u1 (hi)
        fc.valhall_words.push_back(enc_mov_i32(0, 0x80u, 0u));
        fc.valhall_words.push_back(enc_mov_i32(1, 0x81u, 0u));
        // LOAD.i32 @r2, r0 (offset 0, unsigned_offset)
        const auto ld_specs = find_specs_matching({"LOAD.i32"}, gpu_arch);
        const auto st_specs = find_specs_matching({"STORE.i32"}, gpu_arch);
        const auto bar_specs = find_specs_matching({"BARRIER"}, gpu_arch);
        uint64_t w = 0;
        uint8_t a = gpu_arch;
        auto clear_imm = [&](uint32_t sid, uint64_t &word) {
            const auto &mm = nterp::kNterpOpMeta[sid];
            if (mm.imm_pos != 255u && mm.imm_w > 0u && mm.imm_w < 64u) {
                const uint64_t im = ((1ULL << mm.imm_w) - 1ULL) << mm.imm_pos;
                if (((mm.mask | mm.reserved_one | mm.reserved_zero) & im) == 0ULL) {
                    word &= ~im;
                }
            }
        };
        if (!ld_specs.empty() &&
            synth_spec_word(ld_specs[0], a, 2, {0}, rng, 0u, false, w)) {
            clear_imm(ld_specs[0], w);
            fc.valhall_words.push_back(w);
        }
        fc.valhall_words.push_back(enc_iadd_imm_i32(2, 2, static_cast<int32_t>(imm_add), 0u));
        // Always synchronize all 8 workgroup threads (4x2x1) between LOAD and STORE
        // so multi-thread visibility is exercised deterministically under lockstep.
        if (!bar_specs.empty() &&
            synth_spec_word(bar_specs[0], a, 0, {0}, rng, 0u, false, w)) {
            fc.valhall_words.push_back(w);
        }
        if (!st_specs.empty() &&
            synth_spec_word(st_specs[0], a, 2, {0}, rng, kFlowEnd, false, w)) {
            clear_imm(st_specs[0], w);
            fc.valhall_words.push_back(w);
        } else {
            fc.valhall_words.push_back(kNopEnd);
        }
    } else {
        // Initialize r0:r1..r6:r7 from FAU u0..u7 (or guard VA u8:u9) so both
        // valhall2spirv and src/nterp see identical 48-bit guest pointers.
        const bool use_guard = ((seed_id % 5u) == 3u);
        const uint8_t fau_lo = use_guard ? 0x88u : 0x80u;
        const uint8_t fau_hi = use_guard ? 0x89u : 0x81u;
        fc.valhall_words.push_back(enc_mov_i32(0, fau_lo, 0u));
        fc.valhall_words.push_back(enc_mov_i32(1, fau_hi, 0u));
        fc.valhall_words.push_back(enc_mov_i32(2, 0x82u, 0u));
        fc.valhall_words.push_back(enc_mov_i32(3, 0x83u, 0u));
        fc.valhall_words.push_back(enc_mov_i32(4, 0x84u, 0u));
        fc.valhall_words.push_back(enc_mov_i32(5, 0x85u, 0u));
        fc.valhall_words.push_back(enc_mov_i32(6, 0x86u, 0u));
        fc.valhall_words.push_back(enc_mov_i32(7, 0x87u, 0u));
        // Deterministic payload registers r8..r11 for STORE/ATOM so all 8 threads
        // in the 4x2x1 workgroup write/atomically-modify consistent values.
        fc.valhall_words.push_back(enc_mov_i32(8, 0x80u, 0u));
        fc.valhall_words.push_back(enc_mov_i32(9, 0x82u, 0u));
        fc.valhall_words.push_back(enc_mov_i32(10, 0x84u, 0u));
        fc.valhall_words.push_back(enc_mov_i32(11, 0x86u, 0u));

        static const std::vector<std::string> kMemSpecs = {
            "LOAD.i32", "STORE.i32", "ATOM.i32", "ATOM1.i32", "ATOM_RETURN.i32",
            "BARRIER",
        };
        const auto specs = find_specs_matching(kMemSpecs, gpu_arch);
        const auto bar_specs = find_specs_matching({"BARRIER"}, gpu_arch);
        // Restrict base pointer source registers to even 64-bit pairs {0, 2, 4, 6}
        // and clear large signed offsets so accesses stay within mapped pages (or
        // cleanly hit the unmapped guard page when use_guard is true).
        const std::vector<uint8_t> ptr_regs = {0, 2, 4, 6};
        const uint32_t num_insns = 2u + static_cast<uint32_t>(rng() % 3u);
        for (uint32_t i = 0; i < num_insns; ++i) {
            uint64_t w = 0;
            uint8_t a = gpu_arch;
            if (!specs.empty()) {
                const uint32_t sp = specs[rng() % specs.size()];
                const auto &mm = nterp::kNterpOpMeta[sp];
                const bool is_reader = (std::string_view(mm.name).find("LOAD") != std::string_view::npos) ||
                                       (std::string_view(mm.name).find("RETURN") != std::string_view::npos);
                // Keep LOAD/ATOM_RETURN destinations in r12..r15 separate from STORE/ATOM
                // payload registers r8..r11 so 4x2x1 threads never race on returned values.
                const uint8_t sr_reg = is_reader ? static_cast<uint8_t>(12u + (rng() % 4u))
                                                 : static_cast<uint8_t>(8u + (rng() % 4u));
                if (synth_spec_word(sp, a, sr_reg, ptr_regs, rng, 0u, false, w)) {
                    if (mm.imm_pos != 255u && mm.imm_w > 0u && mm.imm_w < 64u) {
                        const uint64_t im = ((1ULL << mm.imm_w) - 1ULL) << mm.imm_pos;
                        if (((mm.mask | mm.reserved_one | mm.reserved_zero) & im) == 0ULL) {
                            w &= ~im;
                            const uint64_t small_off = (static_cast<uint64_t>(rng() % 8u) * 4u) << mm.imm_pos;
                            w |= (small_off & im);
                        }
                    }
                    fc.valhall_words.push_back(w);
                    uint64_t bw = 0;
                    if (i + 1u < num_insns && !bar_specs.empty() &&
                        synth_spec_word(bar_specs[0], a, 0, {0}, rng, 0u, false, bw)) {
                        fc.valhall_words.push_back(bw);
                    }
                }
            }
        }
        fc.valhall_words.push_back(kNopEnd);
    }
    return fc;
}

/**
 * Profile A4: Subgroup, vector packing, raytracing, and geometry instructions
 * executed on an 8x1x1 workgroup via libvulkend lockstep diff.
 */
FuzzCase synth_a4_subgroup_rt_geom(uint64_t seed_id, std::mt19937_64 &rng, uint8_t gpu_arch,
                                   bool validate_spirv, bool execute_lockstep) {
    FuzzCase fc{};
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneA_IsaSynth;
    fc.gpu_arch = gpu_arch;
    fc.stage = ShaderStage::Compute;
    fc.compare_mode = CompareMode::ExactBits;
    fc.exec_path = V2sExecPath::VulkendCompute;
    fc.validate_spirv = validate_spirv;
    fc.execute_lockstep = execute_lockstep;
    fc.wg_size = {8u, 1u, 1u};
    fc.wg_count = {1u, 1u, 1u};

    for (uint32_t i = 0; i < 8u; ++i) {
        fc.initial_regs[i] = rand_int_u32(rng);
    }

    static const std::vector<std::string> kSubgRtSpecs = {
        "CLPER*", "BALLOT*", "SHUFFLE*", "RT_RAY_*", "VIEWPORT_TRANSFORM*",
        "MKVEC*", "CLZ.u32", "POPCOUNT*",
    };
    const auto specs = find_specs_matching(kSubgRtSpecs, gpu_arch);
    const std::vector<uint8_t> regs = {0, 1, 2, 3, 4, 5, 6, 7};
    const uint32_t num_insns = 2u + static_cast<uint32_t>(rng() % 4u);
    for (uint32_t i = 0; i < num_insns; ++i) {
        uint64_t w = 0;
        uint8_t a = gpu_arch;
        if (!specs.empty() &&
            synth_spec_word(specs[rng() % specs.size()], a, static_cast<uint8_t>(rng() % 8u),
                            regs, rng, 0u, false, w)) {
            fc.valhall_words.push_back(w);
        }
    }
    fc.valhall_words.push_back(kNopEnd);
    return fc;
}

/**
 * Profile A5: Paired Vertex + Fragment (+ Blend) graphics stage fuzzing.
 * Even seeds run a paired VS + FS through live `vulkend_exec_graphics()`
 * lockstep diff; odd seeds stress standalone Fragment/Blend/Vertex opcodes.
 */
FuzzCase synth_a5_graphics_stage(uint64_t seed_id, std::mt19937_64 &rng, uint8_t gpu_arch,
                                 bool validate_spirv, bool execute_lockstep) {
    FuzzCase fc{};
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneA_IsaSynth;
    fc.gpu_arch = gpu_arch;
    fc.compare_mode = CompareMode::ExactBits;
    fc.validate_spirv = validate_spirv;

    auto enc_v11_ld_attr_imm_v4 = [](uint8_t sr_reg, uint32_t attr_idx, uint8_t flow) -> uint64_t {
        return (static_cast<uint64_t>(flow & 0xFu) << 59) |
               (6ULL << 52) | (6ULL << 48) | (2ULL << 46) |
               (static_cast<uint64_t>(sr_reg & 0x3Fu) << 40) |
               (4ULL << 33) | (3ULL << 28) | (2ULL << 24) |
               (static_cast<uint64_t>(attr_idx & 0xFu) << 20) |
               (0xC0ULL << 8) | 0xC0ULL;
    };
    auto enc_v11_tile_op = [](bool is_st, uint8_t sr_reg, uint8_t src2_cvt, uint8_t flow) -> uint64_t {
        const uint64_t op1 = is_st ? 9ULL : 8ULL;
        const uint64_t sr_ctl = is_st ? 1ULL : 2ULL;
        return (static_cast<uint64_t>(flow & 0xFu) << 59) |
               (7ULL << 52) | (op1 << 48) | (sr_ctl << 46) |
               (static_cast<uint64_t>(sr_reg & 0x3Fu) << 40) |
               (4ULL << 33) | (3ULL << 28) | (2ULL << 24) |
               (static_cast<uint64_t>(src2_cvt) << 16) |
               (0xC0ULL << 8) | 0xC0ULL;
    };
    auto enc_v11_fadd_f32 = [](uint8_t dst, uint8_t s0, uint8_t s1, uint8_t flow) -> uint64_t {
        return (static_cast<uint64_t>(flow & 0xFu) << 59) |
               (10ULL << 52) | (4ULL << 48) | (3ULL << 46) |
               (static_cast<uint64_t>(dst & 0x3Fu) << 40) |
               (static_cast<uint64_t>(s1) << 8) | static_cast<uint64_t>(s0);
    };
    auto enc_v11_blend = [](uint8_t sr_reg, uint8_t rt, uint8_t flow) -> uint64_t {
        return (static_cast<uint64_t>(flow & 0xFu) << 59) |
               0x007f400030000000ULL |
               (static_cast<uint64_t>(sr_reg & 0x3Fu) << 40) |
               (4ULL << 33) | (0x3CULL << 16) |
               (static_cast<uint64_t>(rt & 7u) << 8);
    };
    auto enc_v11_zs_emit = [](uint8_t z_src_reg, uint8_t flow) -> uint64_t {
        return (static_cast<uint64_t>(flow & 0xFu) << 59) |
               0x007e800200000000ULL |
               (1ULL << 24) | static_cast<uint64_t>(z_src_reg);
    };

    const uint32_t sub = static_cast<uint32_t>(seed_id % 3u);
    if (sub == 0u && execute_lockstep) {
        // Paired VS + FS (+ optional programmable BLEND / depth attachment) executed
        // via libvulkend vulkend_exec_graphics() lockstep diff.
        fc.stage = ShaderStage::Vertex;
        fc.exec_path = V2sExecPath::VulkendGraphics;
        fc.execute_lockstep = true;

        static constexpr uint32_t kColorDeltas[4] = {
            0x3E800000u,  // 0.25f
            0x3E000000u,  // 0.125f
            0x3EC00000u,  // 0.375f
            0x3F000000u,  // 0.50f
        };
        fc.fau_words = {
            0x00000000u,  // RT0 conversion descriptor (0 << 4)
            kColorDeltas[rng() % 4u],
            0x3F000000u,  // 0.5f
            0x3F800000u,  // 1.0f
        };

        // Valid non-degenerate fullscreen triangle VS:
        //   attr 0 -> r0..r3 (clip-space gl_Position covering the 16x16 RT)
        //   attr 1 -> r4..r7 (per-vertex varying payload)
        fc.valhall_words.push_back(enc_v11_ld_attr_imm_v4(0u, 0u, 0u));
        fc.valhall_words.push_back(enc_v11_ld_attr_imm_v4(4u, 1u, 15u));

        const uint32_t gfx_variant = static_cast<uint32_t>((seed_id / 3u) % 3u);
        const uint8_t ch = static_cast<uint8_t>(rng() % 3u);
        if (gfx_variant == 0u) {
            // Live fullscreen color tile RMW: LD_TILE r0..r3 -> FADD.f32 r[ch], u1 -> ST_TILE r0..r3.
            fc.secondary_words.push_back(enc_v11_tile_op(false, 0u, 0x80u, 0u));
            fc.secondary_words.push_back(enc_v11_fadd_f32(ch, ch, 0x81u, 0u));
            fc.secondary_words.push_back(enc_v11_tile_op(true, 0u, 0x80u, 15u));
        } else if (gfx_variant == 1u) {
            // Paired FS + chained programmable BLEND ALU epilogue:
            //   FS loads tile r0..r3, adds u1 to r[ch], and hands off via BLEND to rt0;
            //   Blend shader modifies r[(ch+1)%3] with FADD.f32 u2 and commits via ST_TILE.
            const uint8_t ch2 = static_cast<uint8_t>((ch + 1u) % 3u);
            fc.secondary_words.push_back(enc_v11_tile_op(false, 0u, 0x80u, 0u));
            fc.secondary_words.push_back(enc_v11_fadd_f32(ch, ch, 0x81u, 0u));
            fc.secondary_words.push_back(enc_v11_blend(0u, 0u, 15u));
            fc.blend_words.push_back(enc_v11_fadd_f32(ch2, ch2, 0x82u, 0u));
            fc.blend_words.push_back(enc_v11_tile_op(true, 0u, 0x80u, 15u));
        } else {
            // Paired FS with D32_SFLOAT depth attachment + real ZS_EMIT (emit_z=1) writing
            // gl_FragDepth = u2 (0.5f, distinct from clear_depth=1.0f and vertex z=0.25f).
            fc.enable_depth_attachment = true;
            fc.secondary_words.push_back(enc_v11_tile_op(false, 0u, 0x80u, 0u));
            fc.secondary_words.push_back(enc_v11_fadd_f32(ch, ch, 0x81u, 0u));
            fc.secondary_words.push_back(enc_mov_i32(4u, 0x82u, 0u));
            fc.secondary_words.push_back(enc_v11_zs_emit(4u, 0u));
            fc.secondary_words.push_back(enc_v11_tile_op(true, 0u, 0x80u, 15u));
        }
        return fc;
    }

    // Standalone Fragment / Blend / Vertex opcode stress (translation + spirv-val).
    fc.exec_path = V2sExecPath::ProbeTest;
    fc.execute_lockstep = false;
    std::vector<std::string> patterns;
    if (sub == 0u) {
        fc.stage = ShaderStage::Vertex;
        patterns = {"LD_ATTR*", "ST_CVT*", "FADD.f32", "FMUL.f32"};
    } else if (sub == 1u) {
        fc.stage = ShaderStage::Fragment;
        patterns = {"LD_VAR*", "ATEST", "DISCARD*", "ZS_EMIT", "LD_TILE*", "ST_TILE*"};
    } else {
        fc.stage = ShaderStage::Blend;
        patterns = {"BLEND", "LD_TILE*", "ST_TILE*", "FADD.f32"};
    }

    const auto specs = find_specs_matching(patterns, gpu_arch);
    const std::vector<uint8_t> regs = {0, 1, 2, 3, 4, 5, 6, 7};
    const uint32_t num_insns = 2u + static_cast<uint32_t>(rng() % 4u);
    for (uint32_t i = 0; i < num_insns; ++i) {
        uint64_t w = 0;
        uint8_t a = gpu_arch;
        if (!specs.empty() &&
            synth_spec_word(specs[rng() % specs.size()], a, static_cast<uint8_t>(rng() % 8u),
                            regs, rng, 0u, false, w)) {
            fc.valhall_words.push_back(w);
        }
    }
    fc.valhall_words.push_back(kNopEnd);
    return fc;
}

}  // namespace

IsaProfile parse_isa_profile(const std::string &name) {
    if (name == "a1" || name == "A1" || name == "int") return IsaProfile::A1_IntAlu;
    if (name == "a2" || name == "A2" || name == "fp") return IsaProfile::A2_FpFloat16;
    if (name == "a3" || name == "A3" || name == "mem") return IsaProfile::A3_MemBdaAtomic;
    if (name == "a4" || name == "A4" || name == "subgroup") return IsaProfile::A4_SubgroupRtGeom;
    if (name == "a5" || name == "A5" || name == "graphics") return IsaProfile::A5_GraphicsStage;
    return IsaProfile::All;
}

const char *isa_profile_name(IsaProfile profile) noexcept {
    switch (profile) {
        case IsaProfile::A1_IntAlu: return "a1_int";
        case IsaProfile::A2_FpFloat16: return "a2_fp16";
        case IsaProfile::A3_MemBdaAtomic: return "a3_mem_bda";
        case IsaProfile::A4_SubgroupRtGeom: return "a4_subg_rt";
        case IsaProfile::A5_GraphicsStage: return "a5_graphics";
        case IsaProfile::All: return "all";
    }
    return "all";
}

FuzzCase synthesize_isa_case(IsaProfile profile,
                             uint64_t seed_id,
                             std::mt19937_64 &rng,
                             uint8_t gpu_arch,
                             bool validate_spirv,
                             bool execute_lockstep) {
    IsaProfile effective = profile;
    if (effective == IsaProfile::All) {
        static constexpr IsaProfile kCycle[5] = {
            IsaProfile::A1_IntAlu,
            IsaProfile::A2_FpFloat16,
            IsaProfile::A3_MemBdaAtomic,
            IsaProfile::A4_SubgroupRtGeom,
            IsaProfile::A5_GraphicsStage,
        };
        effective = kCycle[seed_id % 5u];
    }

    switch (effective) {
        case IsaProfile::A1_IntAlu:
            return synth_a1_int_alu(seed_id, rng, gpu_arch, validate_spirv, execute_lockstep);
        case IsaProfile::A2_FpFloat16:
            return synth_a2_fp_float16(seed_id, rng, gpu_arch, validate_spirv, execute_lockstep);
        case IsaProfile::A3_MemBdaAtomic:
            return synth_a3_mem_bda_atomic(seed_id, rng, gpu_arch, validate_spirv, execute_lockstep);
        case IsaProfile::A4_SubgroupRtGeom:
            return synth_a4_subgroup_rt_geom(seed_id, rng, gpu_arch, validate_spirv, execute_lockstep);
        case IsaProfile::A5_GraphicsStage:
            return synth_a5_graphics_stage(seed_id, rng, gpu_arch, validate_spirv, execute_lockstep);
        case IsaProfile::All:
            break;
    }
    return synth_a1_int_alu(seed_id, rng, gpu_arch, validate_spirv, execute_lockstep);
}

}  // namespace panthor::fuzzer
