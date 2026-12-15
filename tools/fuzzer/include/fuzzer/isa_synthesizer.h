#pragma once

#include "fuzzer/oracle_runner.h"

#include <cstdint>
#include <random>
#include <string>

namespace panthor::fuzzer {

/**
 * Lane A synthetic Valhall ISA profiles (Milestone F4.1):
 *   A1_IntAlu         : Integer ALU / bitwise / shift / compare (lockstep ExactBits)
 *   A2_FpFloat16      : FP32 / Float16 IEEE edge cases (lockstep FpNanCanon1Ulp)
 *   A3_MemBdaAtomic   : 4-page sparse 48-bit VA + guard page + BDA collision + atomics/barriers
 *   A4_SubgroupRtGeom : Subgroup (CLPER/BALLOT) & RT_GEOM (RT_RAY_BOX/TRI, VIEWPORT)
 *   A5_GraphicsStage  : Graphics VS/FS/Blend (LD_ATTR, LD_VAR, ATEST, DISCARD, ZS_EMIT, TILE, BLEND)
 *   All               : Cycles across A1..A5 evenly
 */
enum class IsaProfile : uint8_t {
    A1_IntAlu = 1,
    A2_FpFloat16 = 2,
    A3_MemBdaAtomic = 3,
    A4_SubgroupRtGeom = 4,
    A5_GraphicsStage = 5,
    All = 0,
};

IsaProfile parse_isa_profile(const std::string &name);
const char *isa_profile_name(IsaProfile profile) noexcept;

/**
 * Synthesizes a valid Valhall FuzzCase for the requested profile.
 * Every emitted instruction word is verified against nterp::nterp_decode().
 */
FuzzCase synthesize_isa_case(IsaProfile profile,
                             uint64_t seed_id,
                             std::mt19937_64 &rng,
                             uint8_t gpu_arch,
                             bool validate_spirv,
                             bool execute_lockstep);

}  // namespace panthor::fuzzer
