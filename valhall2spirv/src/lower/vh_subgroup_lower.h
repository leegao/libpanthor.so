#pragma once

#include "frontend/vh_cfg.h"
#include "ir/spv_module.h"
#include "lower/vh_combinators.h"

#include <vector>

namespace v2s {

struct VhSubgroupScanResult {
    bool uses_subgroup = false;
    bool uses_ballot = false;
    bool uses_shuffle = false;
    bool uses_quad = false;
};

/** Scans `cfg` to determine required GroupNonUniform capabilities and built-ins. */
VhSubgroupScanResult vh_scan_subgroup_usage(const VhCfg &cfg) noexcept;

/** Returns true if `insn` is a Milestone 5 subgroup instruction (`WMASK`, `CLPER`, `CLPER_OR`). */
bool vh_is_supported_subgroup(const VhInsn &insn) noexcept;

/**
 * Lowers Valhall subgroup instructions (`WMASK`, `CLPER`, `CLPER_OR`) to SPIR-V.
 *
 * In Compute shaders where the instruction lies in a uniform block (post-dominates entry
 * and outside loops) and `total_wg_threads <= 1024`, `WMASK` and `CLPER` are emulated over
 * Valhall's architectural 16-lane `LocalInvocationIndex` warps using a Workgroup shared array
 * and `OpControlBarrier`. Otherwise, they lower to native `OpGroupNonUniform*` operations.
 */
class VhSubgroupLower {
public:
    VhSubgroupLower(SpvModule &mod, const VhSubgroupScanResult &scan, bool debug_symbols,
                    bool is_fragment_stage = false, SpvId compute_local_idx = SpvId{0u},
                    uint32_t total_wg_threads = 0u);

    /** Declares `SubgroupLocalInvocationId` (and Workgroup scratch array for compute) in `out_interface`. */
    void declare_builtins(std::vector<SpvId> &out_interface);

    /** Lowers a single `VH_LDISP_SUBGROUP` instruction. */
    bool lower_insn(VhLowerCtx &ctx, const VhInsn &insn, bool block_is_uniform = false);

    /** Returns the declared `SubgroupLocalInvocationId` Input variable (or invalid if unused). */
    SpvId gl_subgroup_local_id() const noexcept { return gl_subgroup_local_id_; }

    /** Returns true if lockstep workgroup-uniform 16-lane emulation is available for this compute shader. */
    bool can_use_lockstep_wg_emul() const noexcept;

    /** Initializes the 4-slot wg_min_bb ring buffer before entering the lockstep loop (no barrier). */
    void emit_lockstep_init(SpvId iter_slot_var);

    /** Emits a single workgroup control+memory barrier (shared by all lockstep micro-states). */
    void emit_wg_barrier();

    /** Proposes `cur_state_val` into wg_min_bb_ring_[slot] and resets slot^2 (no barrier). */
    void emit_lockstep_propose_bb(SpvId cur_state_val, SpvId iter_slot_var);

    /** Reads the workgroup-uniform min BB from wg_min_bb_ring_[slot] and advances `iter_slot_var`. */
    SpvId emit_lockstep_read_min_bb(SpvId iter_slot_var);

    /** Active-lane WMASK predicate eval (called inside `act_then`); stores 0/1 to `tmp_u32_var`. */
    bool emit_wmask_lockstep_eval_active(VhLowerCtx &ctx, const VhInsn &insn, SpvId tmp_u32_var);

    /** Active-lane CLPER eval (called inside `act_then`); stores s0/src_lane/oob to tmp vars. */
    bool emit_clper_lockstep_eval_active(VhLowerCtx &ctx, const VhInsn &insn,
                                         SpvId tmp_s0_var, SpvId tmp_src_var, SpvId tmp_oob_var);

    /** Shared pre-barrier publish (emitted once in sm_sw_merge) for WMASK (pop 1/2) & CLPER (pop 3/4). */
    void emit_lockstep_publish_shared(SpvId pop_val, SpvId is_active, SpvId tmp_val_var);

    /** Shared post-barrier WMASK gather (emitted once in sm_disp); stores ballot to `out_res_var`. */
    void emit_wmask_lockstep_gather_shared(SpvId use_arr1_bool, SpvId sg_size_val,
                                           SpvId out_res_var, SpvId loop_k_var);

    /** Shared post-barrier CLPER read (emitted once in sm_disp); stores result to `out_res_var`. */
    void emit_clper_lockstep_read_shared(SpvId use_arr1_bool, SpvId tmp_src_var,
                                         SpvId tmp_oob_var, SpvId inactive_val,
                                         SpvId out_res_var);

    /** Returns the inactive-lane constant for a CLPER instruction's inactive_mode bits. */
    static uint32_t clper_inactive_const(const VhInsn &insn) noexcept;

private:
    bool can_use_wg_emul(bool block_is_uniform, uint32_t sg_size) const noexcept;
    bool lower_wmask(VhLowerCtx &ctx, const VhInsn &insn, bool block_is_uniform);
    bool lower_clper(VhLowerCtx &ctx, const VhInsn &insn, bool block_is_uniform);
    SpvId load_subgroup_local_id();

    SpvModule &mod_;
    VhSubgroupScanResult scan_;
    bool debug_symbols_ = false;
    bool is_fragment_stage_ = false;
    SpvId gl_subgroup_local_id_{0u};
    SpvId gl_compute_local_idx_{0u};
    uint32_t total_wg_threads_ = 0u;
    SpvId sg_shared_arr_{0u};
    SpvId sg_shared_arr1_{0u};
    SpvId sg_active_arr_{0u};
    SpvId sg_active_arr1_{0u};
    SpvId wg_min_bb_ring_{0u};
    SpvTypeId t_ptr_wg_u32_{0u};
};

}  // namespace v2s
