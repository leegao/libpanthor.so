#pragma once

#include "analysis/vh_dom.h"
#include "analysis/vh_liveness.h"
#include "frontend/vh_cfg.h"
#include "ir/spv_module.h"

#include <cstdint>
#include <vector>

namespace v2s {

struct VhCfgTranslateOptions {
    uint8_t gpu_arch = 11u;
    uint64_t spd_preload_mask = 0xFFULL;  // Registers preloaded from Set 0 Binding 0 [0..63]
    uint64_t output_reg_mask = 0xFFULL;   // Registers written to Set 0 Binding 1 at shader exit
    uint32_t fuzzer_trip_guard = 0u;      // 0 = disabled (normal/debug); >0 = opt-in fuzzer loop cap
    bool debug_symbols = false;
    bool validate_spirv = false;
    bool force_state_machine = false;     // Testing knob: bypass reducible fast path
};

struct VhCfgTranslateStats {
    uint32_t num_blocks = 0u;
    uint32_t num_natural_loops = 0u;
    uint32_t num_synthetic_latches = 0u;
    uint32_t num_reducible_selections = 0u;
    uint32_t num_reducible_loops = 0u;
    uint32_t num_irreducible_fallbacks = 0u;
    uint32_t num_func_vars = 0u;
    uint32_t num_ssa_forwards = 0u;
    uint32_t num_loads = 0u;
    uint32_t num_stores = 0u;
    uint64_t cross_mask = 0ULL;
    bool is_irreducible = false;
};

/**
 * End-to-end Pass 1 -> Pass 2 -> Pass 3 -> Pass 4 -> Pass 5 -> Pass 6
 * translator for multi-instruction Valhall compute programs with arbitrary
 * control flow (if/else diamonds, nested loops, break/continue, early
 * FLOW_END, and irreducible 2-entry loops).
 *
 * SSBO layout (matches M2/M3 compute lockstep harness):
 *   Set 0 Binding 0 (in_buf, u32[]):  [0..63] = initial GPRs r0..r63, [64..127] = FAU u0..u63
 *   Set 0 Binding 1 (out_buf, u32[]): packed output registers in ascending bit order of output_reg_mask
 */
VhCfgStatus vh_translate_compute_cfg(const uint64_t *words,
                                     size_t word_count,
                                     const VhCfgTranslateOptions &opts,
                                     std::vector<uint32_t> &out_spirv,
                                     VhCfgTranslateStats *out_stats = nullptr,
                                     VhCfgDiag *out_diag = nullptr);

}  // namespace v2s
