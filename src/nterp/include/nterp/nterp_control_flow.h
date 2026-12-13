#pragma once
#include "nterp/nterp_warp.h"
#include <cstdint>
#include <functional>

namespace nterp {

inline constexpr uint32_t kNterpMaxReconvDepth = 64u;
inline constexpr uint32_t kNterpMaxWorkgroupWarps = 64u;

/** Outcome of stepping a single control-flow instruction on a warp. */
enum class NterpCfStatus : uint8_t {
    CONTINUE = 0,
    END_WARP = 1,
    BARRIER_WAIT = 2,
    FAULT = 3,
};

/** Branch condition mode for Valhall BRANCHZ / BRANCHZI / BRANCH.and / BRANCH.or. */
enum class NterpBranchMode : uint8_t {
    BRANCHZ = 0,     // Take if per-lane src == 0
    BRANCHNZ = 1,    // Take if per-lane src != 0
    BRANCH_AND = 2,  // Uniform/divergent AND reduction over active lanes (src != 0)
    BRANCH_OR = 3,   // Uniform/divergent OR reduction over active lanes (src != 0)
};

/** Cross-lane permute addressing mode for Valhall CLPER / CLPER_OR. */
enum class NterpClperMode : uint8_t {
    DIRECT = 0,         // source_lane = lane_arg & (num_lanes - 1)
    XOR = 1,            // source_lane = lane ^ (lane_arg & (num_lanes - 1))  (dFdx=1, dFdy=2)
    QUAD_BROADCAST = 2, // source_lane = (lane & ~3u) | (lane_arg & 3u)
    CLUSTER_OFFSET = 3, // source_lane = (lane & ~7u) | ((lane + lane_arg) & 7u)
};

/** Single entry on the warp reconvergence stack. */
struct NterpReconvFrame {
    uint64_t reconv_pc = 0;    // Post-dominator PC where paths merge
    uint64_t pending_pc = 0;   // Start PC of deferred (else/fallthrough) path
    uint32_t pending_mask = 0; // Lanes waiting to run deferred path (or already at reconv_pc)
    bool     has_deferred = false; // True while deferred path has not yet executed
};

/** Fixed-capacity reconvergence stack (zero heap allocations). */
struct NterpReconvStack {
    NterpReconvFrame frames[kNterpMaxReconvDepth] = {};
    uint32_t depth = 0;
    bool min_pc_mode = false;

    void reset() noexcept { depth = 0; min_pc_mode = false; }
    bool empty() const noexcept { return depth == 0; }
};

/**
 * Returns the full lane mask for a warp (0xFFFF for 16-lane v9-v13, 0xFFFFFFFF for 32-lane v14).
 */
inline uint32_t nterp_full_lane_mask(uint8_t num_lanes) noexcept {
    return (num_lanes >= 32u) ? 0xFFFFFFFFu : ((1u << num_lanes) - 1u);
}

/**
 * Returns the bitmask of active, non-helper lanes (lanes permitted to commit side effects
 * such as STORE, ATOM, ACMPXCHG, and BLEND).
 */
inline uint32_t nterp_non_helper_mask(const NterpWarpState& warp) noexcept {
    return warp.active_mask & ~warp.discard_mask;
}

/**
 * Executes a conditional branch (BRANCHZ / BRANCHNZ / BRANCH.and / BRANCH.or).
 *
 * - `offset_insns`: signed branch displacement in 8-byte Valhall instruction units.
 * - `reconv_pc`: post-dominator PC where divergent paths reconverge (if 0, defaults to
 *   `max(fallthrough_pc, target_pc)` for forward if/else diamonds).
 * - `cond_vals`: per-lane 32-bit condition register values (indexed by lane 0..num_lanes-1).
 */
NterpCfStatus nterp_exec_branch(NterpWarpState& warp,
                                NterpReconvStack& stack,
                                NterpBranchMode mode,
                                int32_t offset_insns,
                                uint64_t reconv_pc,
                                const uint32_t* cond_vals,
                                NterpFault* out_fault = nullptr) noexcept;

/**
 * Executes an unconditional relative JUMP (in 8-byte instruction units).
 */
NterpCfStatus nterp_exec_jump(NterpWarpState& warp,
                              int32_t offset_insns,
                              NterpFault* out_fault = nullptr) noexcept;

/**
 * Executes an indirect JUMP_EX to a 64-bit target PC (must be 8-byte aligned).
 * Traps with NTERP_FAULT_INSTR_INVALID_PC on misalignment.
 */
NterpCfStatus nterp_exec_jump_ex(NterpWarpState& warp,
                                 uint64_t target_pc,
                                 NterpFault* out_fault = nullptr) noexcept;

/**
 * Checks whether `warp.pc` has reached the top reconvergence point on `stack`.
 * If a deferred branch path is pending, switches `warp.pc` and `warp.active_mask`
 * to execute it; otherwise pops the frame and merges the active masks.
 * Returns true if the stack changed `warp.pc` or `warp.active_mask`.
 */
bool nterp_check_reconverge(NterpWarpState& warp, NterpReconvStack& stack) noexcept;

/**
 * Executes fragment DISCARD on `kill_mask`.
 * Marks lanes in `warp.discard_mask`, keeping discarded lanes active as helper lanes
 * whenever any sibling in their 2x2 pixel quad remains non-discarded (preserving exact
 * CLPER / dFdx / dFdy derivatives). Retires any 2x2 quad whose lanes are all discarded
 * or inactive from `warp.active_mask`.
 */
NterpCfStatus nterp_exec_discard(NterpWarpState& warp, uint32_t kill_mask) noexcept;

/**
 * Terminates the warp (END / flow=end). Clears active_mask and returns END_WARP.
 */
NterpCfStatus nterp_exec_end(NterpWarpState& warp) noexcept;

/**
 * Executes Valhall KABOOM trap instruction (always returns FAULT with NTERP_FAULT_KABOOM).
 */
NterpCfStatus nterp_exec_kaboom(NterpFault* out_fault) noexcept;

/**
 * Executes WMASK (subgroup ballot).
 * Computes the bitmask of active lanes (excluding helper lanes if `exclude_helpers` is true)
 * where `pred_vals[lane] != 0`, and writes the resulting 32-bit mask to `dst_reg` on all
 * active lanes.
 */
uint32_t nterp_exec_wmask(NterpWarpState& warp,
                          uint8_t dst_reg,
                          const uint32_t* pred_vals,
                          bool exclude_helpers = false) noexcept;

/**
 * Executes CLPER / CLPER_OR cross-lane permute.
 * Helper lanes that remain in `warp.active_mask` participate so 2x2 quad derivatives
 * (XOR 1 = dFdx, XOR 2 = dFdy) remain exact even after partial-quad DISCARD.
 *
 * - `src0_vals`: per-lane values to permute.
 * - `lane_args`: per-lane index / XOR mask operand.
 * - `or_vals`: if non-null (CLPER_OR), bitwise-ORed with the permuted value.
 * - `inactive_all_ones`: if true, reading an inactive source lane yields 0xFFFFFFFFu (else 0).
 */
void nterp_exec_clper(NterpWarpState& warp,
                      uint8_t dst_reg,
                      NterpClperMode mode,
                      const uint32_t* src0_vals,
                      const uint32_t* lane_args,
                      const uint32_t* or_vals = nullptr,
                      bool inactive_all_ones = false) noexcept;

/**
 * Cooperative multi-warp workgroup scheduler supporting BARRIER synchronization
 * over shared Workgroup Local Storage (WLS).
 */
struct NterpWorkgroup {
    uint32_t num_warps = 0;
    NterpWarpState* warps[kNterpMaxWorkgroupWarps] = {};
    NterpReconvStack* stacks[kNterpMaxWorkgroupWarps] = {};
    uint64_t arrived_mask = 0;
    uint64_t exited_mask = 0;
    uint32_t barrier_epochs = 0;

    void init(uint32_t count, NterpWarpState* warp_arr, NterpReconvStack* stack_arr) noexcept;

    /**
     * Runs all warps cooperatively until every warp returns END_WARP or a fault occurs.
     * `step_fn(warp_idx, warp, stack, &fault)` executes one instruction on `warp` and returns
     * its NterpCfStatus (returning BARRIER_WAIT when hitting a BARRIER instruction).
     */
    NterpFault run(const std::function<NterpCfStatus(uint32_t, NterpWarpState&,
                                                     NterpReconvStack&, NterpFault*)>& step_fn,
                   uint32_t max_steps_per_warp = 100000u) noexcept;
};

} // namespace nterp
