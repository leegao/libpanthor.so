#include "fuzzer/isa_synthesizer.h"

#include "nterp/nterp.h"
#include "nterp_isa_tables_gen.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace panthor::fuzzer {

namespace {

constexpr uint64_t kNopEnd = 0x0000c00000000000ULL | (15ULL << 59);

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

/**
 * Synthesizes a valid 64-bit Valhall instruction word for spec `spec_id` on
 * `gpu_arch`, applying all fixed/reserved/restrict constraints and optionally
 * placing randomized low register indices (r0..r7) in unmasked operand slots.
 */
bool encode_from_spec_meta(uint32_t spec_id,
                           uint8_t &io_arch,
                           std::mt19937_64 &rng,
                           uint8_t flow,
                           uint64_t &out_word) {
    if (spec_id >= nterp::kNterpTotalSpecs) return false;
    const nterp::NterpOpMeta &m = nterp::kNterpOpMeta[spec_id];
    uint8_t arch = io_arch;
    if (arch < m.since || arch > m.until) {
        arch = (m.since <= 11u && 11u <= m.until) ? 11u : m.since;
    }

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

    const uint64_t locked = m.mask | m.reserved_one | m.reserved_zero;
    auto try_word = [&](uint64_t cand) -> bool {
        nterp::NterpInsn dec{};
        return nterp::nterp_decode(cand, arch, &dec) == nterp::NTERP_FAULT_NONE &&
               dec.opcode == spec_id;
    };

    // Attempt to populate dst (40..45), src0 (0..5), src1 (8..13), and flow (59..62)
    // when those bitfields are unconstrained by the opcode mask.
    uint64_t cand = base;
    const uint64_t dst_mask = 0x3FULL << 40;
    const uint64_t src0_mask = 0x3FULL;
    const uint64_t src1_mask = 0x3FULL << 8;
    const uint64_t flow_mask = 0xFULL << 59;

    if ((locked & dst_mask) == 0ULL) {
        cand = (cand & ~dst_mask) | (static_cast<uint64_t>(rng() % 8u) << 40);
    }
    if ((locked & src0_mask) == 0ULL) {
        cand = (cand & ~src0_mask) | static_cast<uint64_t>(rng() % 8u);
    }
    if ((locked & src1_mask) == 0ULL) {
        cand = (cand & ~src1_mask) | (static_cast<uint64_t>(rng() % 8u) << 8);
    }
    if ((locked & flow_mask) == 0ULL) {
        cand = (cand & ~flow_mask) | (static_cast<uint64_t>(flow & 0xFu) << 59);
    }

    if (try_word(cand)) {
        io_arch = arch;
        out_word = cand;
        return true;
    }

    // Fall back to base with flow only, then pure base.
    uint64_t base_flow = ((locked & flow_mask) == 0ULL)
                             ? ((base & ~flow_mask) | (static_cast<uint64_t>(flow & 0xFu) << 59))
                             : base;
    if (try_word(base_flow)) {
        io_arch = arch;
        out_word = base_flow;
        return true;
    }
    if (try_word(base)) {
        io_arch = arch;
        out_word = base;
        return true;
    }
    return false;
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
            if (full == p || (p.back() == '*' && full.rfind(p.substr(0, p.size() - 1), 0) == 0)) {
                out.push_back(id);
                break;
            }
        }
    }
    return out;
}

void init_ieee_fp_edge_regs(std::array<uint32_t, 64> &regs, std::mt19937_64 &rng) {
    // IEEE-754 f32 edge cases + packed v2f16 edge cases.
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
        0x4EFFFFFFu,  // 2147483520.0f (largest f32 < INT32_MAX)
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

FuzzCase synth_a1_int_alu(uint64_t seed_id, std::mt19937_64 &rng, uint8_t gpu_arch,
                          bool validate_spirv, bool execute_lockstep) {
    FuzzCase fc{};
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneA_IsaSynth;
    fc.gpu_arch = gpu_arch;
    fc.stage = ShaderStage::Compute;
    fc.compare_mode = CompareMode::ExactBits;
    fc.validate_spirv = validate_spirv;
    fc.execute_lockstep = execute_lockstep;

    static constexpr uint32_t kIntEdges[] = {
        0u, 1u, 0xFFFFFFFFu, 0x7FFFFFFFu, 0x80000000u, 0x0000FFFFu, 0x12345678u,
    };
    for (uint32_t i = 0; i < 8u; ++i) {
        fc.initial_regs[i] =
            ((rng() % 3u) == 0u) ? kIntEdges[rng() % 7u] : static_cast<uint32_t>(rng());
    }

    const uint32_t num_insns = 2u + static_cast<uint32_t>(rng() % 6u);
    fc.valhall_words.reserve(num_insns);
    for (uint32_t i = 0; i < num_insns; ++i) {
        const uint8_t flow = (i + 1u == num_insns) ? 15u : 0u;
        const uint8_t dst = static_cast<uint8_t>(rng() % 8u);
        const uint8_t src0 = static_cast<uint8_t>(rng() % 8u);
        const uint8_t src1 = static_cast<uint8_t>(rng() % 8u);
        uint64_t w = 0;
        switch (rng() % 4u) {
            case 0:
                w = enc_iadd_u32(dst, src0, src1, flow);
                break;
            case 1:
                w = enc_iadd_imm_i32(dst, src0, static_cast<int32_t>(rng() % 201u) - 100, flow);
                break;
            case 2:
                w = enc_mov_i32(dst, src0, flow);
                break;
            default:
                w = enc_icmp_s32(dst, src0, src1, static_cast<uint8_t>(rng() % 6u), flow);
                break;
        }
        fc.valhall_words.push_back(w);
    }
    return fc;
}

FuzzCase synth_a2_fp_float16(uint64_t seed_id, std::mt19937_64 &rng, uint8_t gpu_arch,
                             bool validate_spirv, bool execute_lockstep) {
    FuzzCase fc{};
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneA_IsaSynth;
    fc.gpu_arch = gpu_arch;
    fc.stage = ShaderStage::Compute;
    fc.compare_mode = CompareMode::FpNanCanon1Ulp;
    fc.validate_spirv = validate_spirv;
    fc.execute_lockstep = execute_lockstep;

    init_ieee_fp_edge_regs(fc.initial_regs, rng);

    static const std::vector<std::string> kFpSpecs = {
        "FADD.f32", "FMUL.f32", "FMA.f32", "FMIN.f32", "FMAX.f32",
        "FADD.v2f16", "FMUL.v2f16", "FRCP.f32", "FRSQ.f32",
    };
    const auto specs = find_specs_matching(kFpSpecs, gpu_arch);

    const uint32_t num_insns = 2u + static_cast<uint32_t>(rng() % 4u);
    for (uint32_t i = 0; i < num_insns; ++i) {
        const uint8_t flow = (i + 1u == num_insns) ? 15u : 0u;
        uint64_t w = 0;
        uint8_t a = gpu_arch;
        if (!specs.empty() && encode_from_spec_meta(specs[rng() % specs.size()], a, rng, flow, w)) {
            fc.valhall_words.push_back(w);
        }
    }
    if (fc.valhall_words.empty()) {
        fc.valhall_words.push_back(kNopEnd);
    }
    return fc;
}

FuzzCase synth_a3_mem_bda_atomic(uint64_t seed_id, std::mt19937_64 &rng, uint8_t gpu_arch,
                                 bool validate_spirv) {
    FuzzCase fc{};
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneA_IsaSynth;
    fc.gpu_arch = gpu_arch;
    fc.stage = ShaderStage::Compute;
    fc.compare_mode = CompareMode::ExactBits;
    fc.validate_spirv = validate_spirv;
    // A3 exercises 48-bit BDA sparse page table, guard page, and atomic/barrier translation.
    fc.execute_lockstep = false;

    // 4-page sparse 48-bit guest VA table + unmapped guard page + BDA hash-table wrap-around.
    static constexpr uint64_t kSparseVas[6] = {
        0x000010000000ULL,  // Page 0 (BDA hash slot 0 wrap-around)
        0x00000FFF0000ULL,  // Page 1 (BDA hash slot 4095 collision)
        0x000020004000ULL,  // Page 2 (sparse high VA)
        0x00007F000000ULL,  // Page 3 (48-bit upper range)
        0x0000DEAD0000ULL,  // Unmapped guard page
        0x000030001000ULL,  // WLS / TLS scratch base
    };
    for (uint32_t p = 0; p < 6u; ++p) {
        fc.initial_regs[p * 2u + 0u] = static_cast<uint32_t>(kSparseVas[p] & 0xFFFFFFFFULL);
        fc.initial_regs[p * 2u + 1u] = static_cast<uint32_t>((kSparseVas[p] >> 32) & 0xFFFFFFFFULL);
    }

    static const std::vector<std::string> kMemSpecs = {
        "LOAD.i32", "STORE.i32", "ATOM.i32", "ATOM1.i32", "ATOM_RETURN.i32",
        "LD_BUFFER.i32", "BARRIER",
    };
    const auto specs = find_specs_matching(kMemSpecs, gpu_arch);
    const uint32_t num_insns = 2u + static_cast<uint32_t>(rng() % 4u);
    for (uint32_t i = 0; i < num_insns; ++i) {
        uint64_t w = 0;
        uint8_t a = gpu_arch;
        if (!specs.empty() && encode_from_spec_meta(specs[rng() % specs.size()], a, rng, 0u, w)) {
            fc.valhall_words.push_back(w);
        }
    }
    fc.valhall_words.push_back(kNopEnd);
    return fc;
}

FuzzCase synth_a4_subgroup_rt_geom(uint64_t seed_id, std::mt19937_64 &rng, uint8_t gpu_arch,
                                   bool validate_spirv) {
    FuzzCase fc{};
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneA_IsaSynth;
    fc.gpu_arch = gpu_arch;
    fc.stage = ShaderStage::Compute;
    fc.compare_mode = CompareMode::ExactBits;
    fc.validate_spirv = validate_spirv;
    fc.execute_lockstep = false;

    static const std::vector<std::string> kSubgRtSpecs = {
        "CLPER*", "BALLOT*", "SHUFFLE*", "RT_RAY_*", "VIEWPORT_TRANSFORM*",
        "MKVEC*", "CLZ.u32",
    };
    const auto specs = find_specs_matching(kSubgRtSpecs, gpu_arch);
    const uint32_t num_insns = 2u + static_cast<uint32_t>(rng() % 4u);
    for (uint32_t i = 0; i < num_insns; ++i) {
        uint64_t w = 0;
        uint8_t a = gpu_arch;
        if (!specs.empty() && encode_from_spec_meta(specs[rng() % specs.size()], a, rng, 0u, w)) {
            fc.valhall_words.push_back(w);
        }
    }
    fc.valhall_words.push_back(kNopEnd);
    return fc;
}

FuzzCase synth_a5_graphics_stage(uint64_t seed_id, std::mt19937_64 &rng, uint8_t gpu_arch,
                                 bool validate_spirv) {
    FuzzCase fc{};
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneA_IsaSynth;
    fc.gpu_arch = gpu_arch;
    fc.compare_mode = CompareMode::ExactBits;
    fc.validate_spirv = validate_spirv;
    fc.execute_lockstep = false;

    // Rotate across Vertex, Fragment, and Blend stages.
    const uint32_t sub = static_cast<uint32_t>(seed_id % 3u);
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
    const uint32_t num_insns = 2u + static_cast<uint32_t>(rng() % 4u);
    for (uint32_t i = 0; i < num_insns; ++i) {
        uint64_t w = 0;
        uint8_t a = gpu_arch;
        if (!specs.empty() && encode_from_spec_meta(specs[rng() % specs.size()], a, rng, 0u, w)) {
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
            return synth_a3_mem_bda_atomic(seed_id, rng, gpu_arch, validate_spirv);
        case IsaProfile::A4_SubgroupRtGeom:
            return synth_a4_subgroup_rt_geom(seed_id, rng, gpu_arch, validate_spirv);
        case IsaProfile::A5_GraphicsStage:
            return synth_a5_graphics_stage(seed_id, rng, gpu_arch, validate_spirv);
        case IsaProfile::All:
            break;
    }
    return synth_a1_int_alu(seed_id, rng, gpu_arch, validate_spirv, execute_lockstep);
}

}  // namespace panthor::fuzzer
