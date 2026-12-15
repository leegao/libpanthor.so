#include "fuzzer/valhall_mutator.h"

#include "nterp/nterp.h"
#include "nterp_isa_tables_gen.h"

#include <algorithm>

namespace panthor::fuzzer {

namespace {

constexpr uint64_t kFlowMask = 0xFULL << 59;
constexpr uint64_t kFlowEnd = 15ULL << 59;
constexpr size_t kMaxMutatedWords = 96u;

bool is_valid_same_arch(uint64_t word, uint8_t arch) {
    nterp::NterpInsn dec{};
    return nterp::nterp_decode(word, arch, &dec) == nterp::NTERP_FAULT_NONE;
}

uint64_t enc_branch(uint8_t src0, int32_t rel_from_next, bool is_z,
                    uint8_t comb = 0u, uint8_t flow = 0u) {
    return 0x001fc00000000000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (static_cast<uint64_t>(comb & 7u) << 37) |
           (static_cast<uint64_t>(is_z ? 1u : 0u) << 36) |
           ((static_cast<uint64_t>(rel_from_next) & 0x07FFFFFFULL) << 8) |
           static_cast<uint64_t>(src0);
}

uint64_t enc_nop(uint8_t flow = 0u) {
    return 0x0000c00000000000ULL | (static_cast<uint64_t>(flow & 0xFu) << 59);
}

bool is_branch_word(uint64_t word, uint8_t arch) {
    nterp::NterpInsn dec{};
    if (nterp::nterp_decode(word, arch, &dec) != nterp::NTERP_FAULT_NONE) return false;
    if (dec.opcode >= nterp::kNterpTotalSpecs) return false;
    return nterp::kNterpOpMeta[dec.opcode].sem_class == nterp::NTERP_SEM_CONTROL_FLOW;
}

/**
 * Inserts a dead basic block guarded by an unconditional forward jump (`JMP +2`)
 * so the CFG structurizer exercises unreachable-block pruning and block renumbering.
 */
void insert_dead_block(FuzzCase &fc, std::mt19937_64 &rng) {
    if (fc.valhall_words.size() + 3u > kMaxMutatedWords) return;
    // Skip insertion when shader already contains relative branches to avoid invalidating offsets.
    for (uint64_t w : fc.valhall_words) {
        if (is_branch_word(w, fc.gpu_arch)) return;
    }
    const size_t pos = static_cast<size_t>(rng() % fc.valhall_words.size());
    const uint64_t jmp_over = enc_branch(0xC0u, 2, true, 0u, 0u);
    const uint64_t dead0 = enc_nop(0u);
    const uint64_t dead1 = enc_nop(0u);
    fc.valhall_words.insert(fc.valhall_words.begin() + static_cast<ptrdiff_t>(pos),
                            {jmp_over, dead0, dead1});
}

/**
 * Mutates a branch instruction's relative target offset to a valid in-bounds forward
 * target or flips its Z/NZ polarity, stressing structurizer selection/merge logic.
 */
void mutate_cfg_branch_target(FuzzCase &fc, std::mt19937_64 &rng) {
    std::vector<size_t> br_indices;
    for (size_t i = 0; i < fc.valhall_words.size(); ++i) {
        if (is_branch_word(fc.valhall_words[i], fc.gpu_arch)) {
            br_indices.push_back(i);
        }
    }
    if (br_indices.empty()) return;
    const size_t idx = br_indices[rng() % br_indices.size()];
    const uint64_t orig = fc.valhall_words[idx];
    uint64_t cand = orig;
    if ((rng() & 1u) == 0u) {
        // Flip Z/NZ bit (bit 36) on BRANCHZ/BRANCHNZ.
        cand = orig ^ (1ULL << 36);
    } else if (idx + 1u < fc.valhall_words.size()) {
        // Retarget forward within [0 .. remaining-1] so loops cannot become infinite.
        const int32_t max_fwd = static_cast<int32_t>(fc.valhall_words.size() - idx - 1u);
        const int32_t new_rel = static_cast<int32_t>(rng() % static_cast<uint32_t>(max_fwd + 1));
        cand = (orig & ~(0x07FFFFFFULL << 8)) |
               ((static_cast<uint64_t>(new_rel) & 0x07FFFFFFULL) << 8);
    }
    if (cand != orig && is_valid_same_arch(cand, fc.gpu_arch)) {
        fc.valhall_words[idx] = cand;
    }
}

/**
 * Splices a short non-branch instruction slice from `donor` into `fc`, preserving
 * FLOW_END on the final word and keeping total length bounded.
 */
void splice_from_donor(FuzzCase &fc, const FuzzCase &donor, std::mt19937_64 &rng) {
    if (donor.valhall_words.empty() || fc.valhall_words.size() >= kMaxMutatedWords) return;
    // Collect non-branch donor instructions that decode cleanly on fc.gpu_arch.
    std::vector<uint64_t> slice;
    const size_t start = static_cast<size_t>(rng() % donor.valhall_words.size());
    const size_t want = 1u + static_cast<size_t>(rng() % 3u);
    for (size_t k = 0; k < want && (start + k) < donor.valhall_words.size(); ++k) {
        uint64_t w = donor.valhall_words[start + k] & ~kFlowMask;
        if (is_valid_same_arch(w, fc.gpu_arch) && !is_branch_word(w, fc.gpu_arch)) {
            slice.push_back(w);
        }
    }
    if (slice.empty()) return;
    // Avoid breaking relative branch targets if fc already has branches.
    for (uint64_t w : fc.valhall_words) {
        if (is_branch_word(w, fc.gpu_arch)) return;
    }
    const size_t pos = static_cast<size_t>(rng() % fc.valhall_words.size());
    fc.valhall_words.insert(fc.valhall_words.begin() + static_cast<ptrdiff_t>(pos),
                            slice.begin(), slice.end());
    if (fc.valhall_words.size() > kMaxMutatedWords) {
        fc.valhall_words.resize(kMaxMutatedWords);
    }
}

void apply_structured_mutation(FuzzCase &fc, const FuzzCase *donor, std::mt19937_64 &rng) {
    if (fc.valhall_words.empty()) return;

    const bool had_flow_end = ((fc.valhall_words.back() & kFlowMask) == kFlowEnd);
    const uint32_t num_edits = 1u + static_cast<uint32_t>(rng() % 3u);

    for (uint32_t e = 0; e < num_edits; ++e) {
        const uint32_t op_kind = static_cast<uint32_t>(rng() % 8u);
        if (op_kind == 5u && donor != nullptr) {
            splice_from_donor(fc, *donor, rng);
            continue;
        }
        if (op_kind == 6u) {
            insert_dead_block(fc, rng);
            continue;
        }
        if (op_kind == 7u) {
            mutate_cfg_branch_target(fc, rng);
            continue;
        }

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
        switch (op_kind % 5u) {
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
        const uint32_t flips = 1u + static_cast<uint32_t>(rng() % 4u);
        for (uint32_t i = 0; i < flips; ++i) {
            const size_t idx = static_cast<size_t>(rng() % fc.valhall_words.size());
            fc.valhall_words[idx] ^= (1ULL << (rng() % 64u));
        }
    } else if (strategy == 1u) {
        const size_t idx = static_cast<size_t>(rng() % fc.valhall_words.size());
        const uint32_t shift = static_cast<uint32_t>((rng() % 8u) * 8u);
        fc.valhall_words[idx] =
            (fc.valhall_words[idx] & ~(0xFFULL << shift)) | ((rng() & 0xFFULL) << shift);
    } else if (strategy == 2u && fc.valhall_words.size() < 64u) {
        const size_t pos = static_cast<size_t>(rng() % (fc.valhall_words.size() + 1u));
        const uint64_t val = ((rng() & 1u) == 0u)
                                 ? fc.valhall_words[rng() % fc.valhall_words.size()]
                                 : rng();
        fc.valhall_words.insert(fc.valhall_words.begin() + static_cast<ptrdiff_t>(pos), val);
    } else if (fc.valhall_words.size() > 1u) {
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
                             std::mt19937_64 &rng,
                             const FuzzCase *donor) {
    FuzzCase out = base;
    out.seed_id = new_seed_id;
    out.lane = FuzzLane::LaneB_CorpusMut;

    MutateKind eff = kind;
    if (eff == MutateKind::Mixed) {
        eff = ((rng() % 4u) == 0u) ? MutateKind::Bitflip : MutateKind::Structured;
    }

    if (eff == MutateKind::Structured) {
        apply_structured_mutation(out, donor, rng);
    } else {
        apply_bitflip_mutation(out, rng);
    }
    return out;
}

}  // namespace panthor::fuzzer
