#include "fuzzer/valhall_mutator.h"

#include "nterp/nterp.h"
#include "nterp_isa_tables_gen.h"

#include <algorithm>

namespace panthor::fuzzer {

namespace {

constexpr uint64_t kFlowMask = 0xFULL << 59;
constexpr uint64_t kFlowEnd = 15ULL << 59;

bool is_valid_same_arch(uint64_t word, uint8_t arch) {
    nterp::NterpInsn dec{};
    return nterp::nterp_decode(word, arch, &dec) == nterp::NTERP_FAULT_NONE;
}

void apply_structured_mutation(FuzzCase &fc, std::mt19937_64 &rng) {
    if (fc.valhall_words.empty()) return;

    const bool had_flow_end = ((fc.valhall_words.back() & kFlowMask) == kFlowEnd);
    const uint32_t num_edits = 1u + static_cast<uint32_t>(rng() % 3u);

    for (uint32_t e = 0; e < num_edits; ++e) {
        const size_t idx = static_cast<size_t>(rng() % fc.valhall_words.size());
        const uint64_t orig = fc.valhall_words[idx];

        nterp::NterpInsn dec{};
        if (nterp::nterp_decode(orig, fc.gpu_arch, &dec) != nterp::NTERP_FAULT_NONE) {
            continue;
        }
        const uint32_t spec_id = dec.opcode;
        const uint64_t locked = (spec_id < nterp::kNterpTotalSpecs)
                                    ? (nterp::kNterpOpMeta[spec_id].mask |
                                       nterp::kNterpOpMeta[spec_id].reserved_one |
                                       nterp::kNterpOpMeta[spec_id].reserved_zero)
                                    : ~0ULL;

        uint64_t cand = orig;
        const uint32_t op_kind = static_cast<uint32_t>(rng() % 5u);
        switch (op_kind) {
            case 0: {
                // Register renaming on dst (40..45), src0 (0..5), or src1 (8..13).
                static constexpr uint32_t kShifts[3] = {40u, 0u, 8u};
                const uint32_t sh = kShifts[rng() % 3u];
                const uint64_t fmask = 0x3FULL << sh;
                if ((locked & fmask) == 0ULL) {
                    const uint64_t new_reg =
                        fc.execute_lockstep ? (rng() % 8u) : (rng() % 64u);
                    cand = (orig & ~fmask) | (new_reg << sh);
                }
                break;
            }
            case 1: {
                // ^rN discard/staging flag toggle on src0 (bit 6) or src1 (bit 14).
                const uint32_t bit = ((rng() & 1u) == 0u) ? 6u : 14u;
                if ((locked & (1ULL << bit)) == 0ULL) {
                    cand = orig ^ (1ULL << bit);
                }
                break;
            }
            case 2: {
                // Modifier toggles (.abs/.neg/.h0/.h1/clamp/round in bits 24..39).
                const uint32_t bit = 24u + static_cast<uint32_t>(rng() % 16u);
                if ((locked & (1ULL << bit)) == 0ULL) {
                    cand = orig ^ (1ULL << bit);
                }
                break;
            }
            case 3: {
                // Constant/immediate perturbation in bits 8..39 when unlocked.
                const uint32_t bit = 8u + static_cast<uint32_t>(rng() % 24u);
                if ((locked & (1ULL << bit)) == 0ULL) {
                    cand = orig ^ (1ULL << bit);
                }
                break;
            }
            default: {
                // Perturb initial register state for live-executable seeds.
                const uint32_t r = static_cast<uint32_t>(rng() % 8u);
                fc.initial_regs[r] ^= (1u << (rng() % 32u));
                continue;
            }
        }

        if (cand != orig && is_valid_same_arch(cand, fc.gpu_arch)) {
            fc.valhall_words[idx] = cand;
        }
    }

    if (had_flow_end && !fc.valhall_words.empty()) {
        const uint64_t last_with_end = (fc.valhall_words.back() & ~kFlowMask) | kFlowEnd;
        if (is_valid_same_arch(last_with_end, fc.gpu_arch)) {
            fc.valhall_words.back() = last_with_end;
        }
    }
}

void apply_bitflip_mutation(FuzzCase &fc, std::mt19937_64 &rng) {
    // Bitflip/garbage robustness mode tests translator hardening (0 crashes, 0 ErrInternal).
    fc.execute_lockstep = false;
    if (fc.valhall_words.empty()) {
        fc.valhall_words.push_back(rng());
        return;
    }

    const uint32_t strategy = static_cast<uint32_t>(rng() % 4u);
    if (strategy == 0u) {
        // Flip 1..4 random bits across the instruction stream.
        const uint32_t flips = 1u + static_cast<uint32_t>(rng() % 4u);
        for (uint32_t i = 0; i < flips; ++i) {
            const size_t idx = static_cast<size_t>(rng() % fc.valhall_words.size());
            fc.valhall_words[idx] ^= (1ULL << (rng() % 64u));
        }
    } else if (strategy == 1u) {
        // Overwrite a random byte in an instruction word.
        const size_t idx = static_cast<size_t>(rng() % fc.valhall_words.size());
        const uint32_t shift = static_cast<uint32_t>((rng() % 8u) * 8u);
        fc.valhall_words[idx] =
            (fc.valhall_words[idx] & ~(0xFFULL << shift)) | ((rng() & 0xFFULL) << shift);
    } else if (strategy == 2u && fc.valhall_words.size() < 64u) {
        // Duplicate an instruction or insert a random 64-bit word.
        const size_t pos = static_cast<size_t>(rng() % (fc.valhall_words.size() + 1u));
        const uint64_t val = ((rng() & 1u) == 0u)
                                 ? fc.valhall_words[rng() % fc.valhall_words.size()]
                                 : rng();
        fc.valhall_words.insert(fc.valhall_words.begin() + static_cast<ptrdiff_t>(pos), val);
    } else if (fc.valhall_words.size() > 1u) {
        // Delete a random instruction word.
        const size_t pos = static_cast<size_t>(rng() % fc.valhall_words.size());
        fc.valhall_words.erase(fc.valhall_words.begin() + static_cast<ptrdiff_t>(pos));
    }
}

}  // namespace

MutateKind parse_mutate_kind(const std::string &name) {
    if (name == "bitflip" || name == "garbage" || name == "raw") return MutateKind::Bitflip;
    if (name == "mixed") return MutateKind::Mixed;
    return MutateKind::Structured;
}

const char *mutate_kind_name(MutateKind kind) noexcept {
    switch (kind) {
        case MutateKind::Structured: return "structured";
        case MutateKind::Bitflip: return "bitflip";
        case MutateKind::Mixed: return "mixed";
    }
    return "structured";
}

FuzzCase mutate_valhall_case(const FuzzCase &base,
                             MutateKind kind,
                             uint64_t new_seed_id,
                             std::mt19937_64 &rng) {
    FuzzCase out = base;
    out.seed_id = new_seed_id;
    out.lane = FuzzLane::LaneB_CorpusMut;

    MutateKind eff = kind;
    if (eff == MutateKind::Mixed) {
        eff = ((rng() % 4u) == 0u) ? MutateKind::Bitflip : MutateKind::Structured;
    }

    if (eff == MutateKind::Structured) {
        apply_structured_mutation(out, rng);
    } else {
        apply_bitflip_mutation(out, rng);
    }
    return out;
}

}  // namespace panthor::fuzzer
