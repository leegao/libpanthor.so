#include "nterp/nterp_control_flow.h"
#include <algorithm>
#include <cstring>

namespace nterp {

NterpCfStatus nterp_exec_branch(NterpWarpState& warp,
                                NterpReconvStack& stack,
                                NterpBranchMode mode,
                                int32_t offset_insns,
                                uint64_t reconv_pc,
                                const uint32_t* cond_vals,
                                NterpFault* out_fault) noexcept {
    if (out_fault) *out_fault = NTERP_FAULT_NONE;
    const uint64_t fallthrough_pc = warp.pc + 8ull;
    const int64_t disp_bytes = static_cast<int64_t>(offset_insns) * 8ll;
    if (disp_bytes < 0 && static_cast<uint64_t>(-disp_bytes) > warp.pc) {
        if (out_fault) *out_fault = NTERP_FAULT_INSTR_INVALID_PC;
        return NterpCfStatus::FAULT;
    }
    const uint64_t target_pc = static_cast<uint64_t>(static_cast<int64_t>(warp.pc) + disp_bytes);
    const uint32_t active = warp.active_mask & nterp_full_lane_mask(warp.num_lanes);

    if (active == 0) {
        warp.pc = fallthrough_pc;
        return NterpCfStatus::END_WARP;
    }

    uint32_t taken_mask = 0;
    if (mode == NterpBranchMode::BRANCH_AND) {
        bool all_true = true;
        for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
            if ((active & (1u << lane)) && cond_vals[lane] == 0) {
                all_true = false;
                break;
            }
        }
        taken_mask = all_true ? active : 0u;
    } else if (mode == NterpBranchMode::BRANCH_OR) {
        bool any_true = false;
        for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
            if ((active & (1u << lane)) && cond_vals[lane] != 0) {
                any_true = true;
                break;
            }
        }
        taken_mask = any_true ? active : 0u;
    } else {
        for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
            if (!(active & (1u << lane))) continue;
            bool take = (mode == NterpBranchMode::BRANCHZ) ? (cond_vals[lane] == 0)
                                                           : (cond_vals[lane] != 0);
            if (take) taken_mask |= (1u << lane);
        }
    }

    const uint32_t fall_mask = active & ~taken_mask;

    // Uniform taken
    if (fall_mask == 0) {
        warp.pc = target_pc;
        return NterpCfStatus::CONTINUE;
    }
    // Uniform fallthrough
    if (taken_mask == 0) {
        warp.pc = fallthrough_pc;
        return NterpCfStatus::CONTINUE;
    }

    // When no static post-dominator reconv_pc is provided (standard Valhall ISA),
    // use lowest-PC-first (min-PC) SIMT scheduling so arbitrary waterfall loops,
    // break/continue, and nested diamonds reconverge at the true post-dominator.
    if (reconv_pc == 0 || stack.min_pc_mode) {
        stack.min_pc_mode = true;
        auto add_bucket = [&](uint64_t bpc, uint32_t bmask) -> bool {
            if (bmask == 0) return true;
            for (uint32_t i = 0; i < stack.depth; ++i) {
                if (stack.frames[i].pending_pc == bpc) {
                    stack.frames[i].pending_mask |= bmask;
                    return true;
                }
            }
            if (stack.depth >= kNterpMaxReconvDepth) return false;
            NterpReconvFrame& nf = stack.frames[stack.depth++];
            nf.reconv_pc = bpc;
            nf.pending_pc = bpc;
            nf.pending_mask = bmask;
            nf.has_deferred = true;
            return true;
        };
        if (!add_bucket(fallthrough_pc, fall_mask) || !add_bucket(target_pc, taken_mask)) {
            if (out_fault) *out_fault = NTERP_FAULT_DATA_INVALID;
            return NterpCfStatus::FAULT;
        }
        uint32_t best = 0;
        for (uint32_t i = 1; i < stack.depth; ++i) {
            if (stack.frames[i].pending_pc < stack.frames[best].pending_pc) best = i;
        }
        warp.pc = stack.frames[best].pending_pc;
        warp.active_mask = stack.frames[best].pending_mask;
        stack.frames[best] = stack.frames[--stack.depth];
        return NterpCfStatus::CONTINUE;
    }

    // Explicit structured reconv_pc mode (used by unit tests with static post-dominators).
    if (stack.depth >= kNterpMaxReconvDepth) {
        if (out_fault) *out_fault = NTERP_FAULT_DATA_INVALID;
        return NterpCfStatus::FAULT;
    }

    uint64_t merge_pc = reconv_pc;
    NterpReconvFrame& f = stack.frames[stack.depth++];
    f.reconv_pc = merge_pc;
    if (target_pc <= warp.pc) {
        f.pending_pc = fallthrough_pc;
        f.pending_mask = fall_mask;
        f.has_deferred = (fallthrough_pc != merge_pc);
        warp.active_mask = taken_mask;
        warp.pc = target_pc;
    } else {
        f.pending_pc = target_pc;
        f.pending_mask = taken_mask;
        f.has_deferred = (target_pc != merge_pc);
        warp.active_mask = fall_mask;
        warp.pc = fallthrough_pc;
    }
    return NterpCfStatus::CONTINUE;
}

NterpCfStatus nterp_exec_jump(NterpWarpState& warp,
                              int32_t offset_insns,
                              NterpFault* out_fault) noexcept {
    if (out_fault) *out_fault = NTERP_FAULT_NONE;
    const int64_t disp_bytes = static_cast<int64_t>(offset_insns) * 8ll;
    if (disp_bytes < 0 && static_cast<uint64_t>(-disp_bytes) > warp.pc) {
        if (out_fault) *out_fault = NTERP_FAULT_INSTR_INVALID_PC;
        return NterpCfStatus::FAULT;
    }
    warp.pc = static_cast<uint64_t>(static_cast<int64_t>(warp.pc) + disp_bytes);
    return NterpCfStatus::CONTINUE;
}

NterpCfStatus nterp_exec_jump_ex(NterpWarpState& warp,
                                 uint64_t target_pc,
                                 NterpFault* out_fault) noexcept {
    if (out_fault) *out_fault = NTERP_FAULT_NONE;
    if ((target_pc & 7ull) != 0) {
        if (out_fault) *out_fault = NTERP_FAULT_INSTR_INVALID_PC;
        return NterpCfStatus::FAULT;
    }
    warp.pc = target_pc;
    return NterpCfStatus::CONTINUE;
}

bool nterp_check_reconverge(NterpWarpState& warp, NterpReconvStack& stack) noexcept {
    if (stack.depth == 0) {
        stack.min_pc_mode = false;
        return false;
    }
    if (stack.min_pc_mode) {
        bool changed = false;
        if (warp.active_mask != 0) {
            for (uint32_t i = 0; i < stack.depth; ++i) {
                if (stack.frames[i].pending_pc == warp.pc) {
                    warp.active_mask |= stack.frames[i].pending_mask;
                    stack.frames[i] = stack.frames[--stack.depth];
                    changed = true;
                    break;
                }
            }
        }
        if (stack.depth == 0) {
            stack.min_pc_mode = false;
            return changed;
        }
        uint32_t best = 0;
        for (uint32_t i = 1; i < stack.depth; ++i) {
            if (stack.frames[i].pending_pc < stack.frames[best].pending_pc) best = i;
        }
        if (warp.active_mask == 0) {
            warp.pc = stack.frames[best].pending_pc;
            warp.active_mask = stack.frames[best].pending_mask;
            stack.frames[best] = stack.frames[--stack.depth];
            if (stack.depth == 0) stack.min_pc_mode = false;
            return true;
        }
        if (stack.frames[best].pending_pc < warp.pc) {
            const uint64_t next_pc = stack.frames[best].pending_pc;
            const uint32_t next_mask = stack.frames[best].pending_mask;
            stack.frames[best].reconv_pc = warp.pc;
            stack.frames[best].pending_pc = warp.pc;
            stack.frames[best].pending_mask = warp.active_mask;
            stack.frames[best].has_deferred = true;
            warp.pc = next_pc;
            warp.active_mask = next_mask;
            return true;
        }
        return changed;
    }
    bool changed = false;
    while (stack.depth > 0) {
        NterpReconvFrame& top = stack.frames[stack.depth - 1];
        if (warp.pc != top.reconv_pc) break;

        if (top.has_deferred && top.pending_mask != 0) {
            // Current path finished at reconv_pc; switch to deferred path and save arrived lanes.
            const uint32_t arrived = warp.active_mask;
            warp.active_mask = top.pending_mask;
            warp.pc = top.pending_pc;
            top.pending_mask = arrived;
            top.has_deferred = false;
            return true;
        }
        // Both paths have arrived at reconv_pc: merge masks and pop frame.
        warp.active_mask |= top.pending_mask;
        --stack.depth;
        changed = true;
    }
    return changed;
}

NterpCfStatus nterp_exec_discard(NterpWarpState& warp, uint32_t kill_mask) noexcept {
    const uint32_t full = nterp_full_lane_mask(warp.num_lanes);
    warp.discard_mask |= (kill_mask & warp.active_mask & full);

    // Evaluate each 2x2 pixel quad (lanes 4q..4q+3):
    // retire the quad only when every lane in the quad is either discarded or inactive.
    for (uint32_t base = 0; base < warp.num_lanes; base += 4u) {
        const uint32_t qmask = 0xFu << base;
        const uint32_t live_non_helper = (warp.active_mask & qmask) & ~warp.discard_mask;
        if (live_non_helper == 0) {
            warp.active_mask &= ~qmask;
        }
    }

    warp.pc += 8ull;
    return (warp.active_mask == 0) ? NterpCfStatus::END_WARP : NterpCfStatus::CONTINUE;
}

NterpCfStatus nterp_exec_end(NterpWarpState& warp) noexcept {
    warp.active_mask = 0;
    return NterpCfStatus::END_WARP;
}

NterpCfStatus nterp_exec_kaboom(NterpFault* out_fault) noexcept {
    if (out_fault) *out_fault = NTERP_FAULT_KABOOM;
    return NterpCfStatus::FAULT;
}

uint32_t nterp_exec_wmask(NterpWarpState& warp,
                          uint8_t dst_reg,
                          const uint32_t* pred_vals,
                          bool exclude_helpers) noexcept {
    const uint32_t full = nterp_full_lane_mask(warp.num_lanes);
    const uint32_t eligible = exclude_helpers ? (warp.active_mask & ~warp.discard_mask & full)
                                              : (warp.active_mask & full);
    uint32_t ballot = 0;
    for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
        if ((eligible & (1u << lane)) && pred_vals[lane] != 0) {
            ballot |= (1u << lane);
        }
    }
    if (dst_reg < kNterpNumGprs) {
        for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
            if (warp.active_mask & (1u << lane)) {
                warp.gpr[lane][dst_reg] = ballot;
            }
        }
    }
    return ballot;
}

void nterp_exec_clper(NterpWarpState& warp,
                      uint8_t dst_reg,
                      NterpClperMode mode,
                      const uint32_t* src0_vals,
                      const uint32_t* lane_args,
                      const uint32_t* or_vals,
                      bool inactive_all_ones) noexcept {
    if (dst_reg >= kNterpNumGprs) return;
    const uint32_t lane_mask = static_cast<uint32_t>(warp.num_lanes - 1u);
    const uint32_t inactive_val = inactive_all_ones ? 0xFFFFFFFFu : 0u;

    uint32_t results[kNterpMaxLanes] = {};
    for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
        if (!(warp.active_mask & (1u << lane))) continue;
        uint32_t arg = lane_args[lane];
        uint32_t src_lane = 0;
        switch (mode) {
            case NterpClperMode::DIRECT:
                src_lane = arg & lane_mask;
                break;
            case NterpClperMode::XOR:
                src_lane = (static_cast<uint32_t>(lane) ^ arg) & lane_mask;
                break;
            case NterpClperMode::QUAD_BROADCAST:
                src_lane = (static_cast<uint32_t>(lane) & ~3u) | (arg & 3u);
                break;
            case NterpClperMode::CLUSTER_OFFSET:
                src_lane = (static_cast<uint32_t>(lane) & ~7u) |
                           ((static_cast<uint32_t>(lane) + arg) & 7u);
                break;
        }
        uint32_t val = (warp.active_mask & (1u << src_lane)) ? src0_vals[src_lane] : inactive_val;
        if (or_vals) {
            val |= or_vals[lane];
        }
        results[lane] = val;
    }

    for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
        if (warp.active_mask & (1u << lane)) {
            warp.gpr[lane][dst_reg] = results[lane];
        }
    }
}

void NterpWorkgroup::init(uint32_t count,
                          NterpWarpState* warp_arr,
                          NterpReconvStack* stack_arr) noexcept {
    num_warps = std::min(count, kNterpMaxWorkgroupWarps);
    arrived_mask = 0;
    exited_mask = 0;
    barrier_epochs = 0;
    for (uint32_t i = 0; i < num_warps; ++i) {
        warps[i] = &warp_arr[i];
        stacks[i] = &stack_arr[i];
    }
}

NterpFault NterpWorkgroup::run(
    const std::function<NterpCfStatus(uint32_t, NterpWarpState&,
                                      NterpReconvStack&, NterpFault*)>& step_fn,
    uint32_t max_steps_per_warp) noexcept {
    if (num_warps == 0) return NTERP_FAULT_NONE;
    const uint64_t all_mask = (num_warps >= 64u) ? ~0ULL : ((1ULL << num_warps) - 1ULL);
    uint32_t steps[kNterpMaxWorkgroupWarps] = {};

    while (exited_mask != all_mask) {
        bool made_progress = false;
        for (uint32_t w = 0; w < num_warps; ++w) {
            const uint64_t bit = 1ULL << w;
            if ((exited_mask & bit) || (arrived_mask & bit)) continue;
            if (steps[w] >= max_steps_per_warp) return NTERP_FAULT_DATA_INVALID;

            nterp_check_reconverge(*warps[w], *stacks[w]);
            NterpFault fault = NTERP_FAULT_NONE;
            NterpCfStatus st = step_fn(w, *warps[w], *stacks[w], &fault);
            ++steps[w];
            made_progress = true;

            if (st == NterpCfStatus::FAULT) {
                return (fault != NTERP_FAULT_NONE) ? fault : NTERP_FAULT_DATA_INVALID;
            }
            if (st == NterpCfStatus::END_WARP) {
                exited_mask |= bit;
            } else if (st == NterpCfStatus::BARRIER_WAIT) {
                arrived_mask |= bit;
            }
        }

        // Release barrier once all live warps have arrived (or exited)
        if (arrived_mask != 0 && ((arrived_mask | exited_mask) == all_mask)) {
            arrived_mask = 0;
            ++barrier_epochs;
            made_progress = true;
        }

        if (!made_progress && exited_mask != all_mask) {
            return NTERP_FAULT_DATA_INVALID; // Deadlock
        }
    }
    return NTERP_FAULT_NONE;
}

} // namespace nterp
