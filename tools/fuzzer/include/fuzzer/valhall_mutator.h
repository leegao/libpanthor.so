#pragma once

#include "fuzzer/oracle_runner.h"

#include <cstdint>
#include <random>
#include <string>

namespace panthor::fuzzer {

enum class MutateKind : uint8_t {
    Structured = 0,  // Legality-preserving register, discard, modifier, constant, CFG, and splice mutations
    Bitflip = 1,     // Raw bit/byte flips, word insertion/deletion (crash/ErrInternal robustness)
    Mixed = 2,       // 75% Structured, 25% Bitflip
};

MutateKind parse_mutate_kind(const std::string &name);
const char *mutate_kind_name(MutateKind kind) noexcept;

/**
 * Mutates `base` and returns a mutated copy according to `kind`.
 * In Structured mode, every mutated 64-bit Valhall instruction is validated
 * against nterp::nterp_decode() before acceptance and FLOW_END is preserved.
 * When `donor` is non-null, Structured mode may also perform cross-shader
 * instruction-window splicing from `donor`.
 */
FuzzCase mutate_valhall_case(const FuzzCase &base,
                             MutateKind kind,
                             uint64_t new_seed_id,
                             std::mt19937_64 &rng,
                             const FuzzCase *donor = nullptr);

}  // namespace panthor::fuzzer
