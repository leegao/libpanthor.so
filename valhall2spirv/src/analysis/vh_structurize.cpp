#include "analysis/vh_structurize.h"

#include "ir/spv_validate.h"
#include "lower/vh_combinators.h"
#include "lower/vh_mem_lower.h"
#include <cstdlib>
#include <cstring>
#include "valhall_spirv_lower_gen.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <unordered_map>

namespace v2s {

namespace {

void set_diag(VhCfgDiag *diag, uint32_t pc, uint16_t op, const char *msg) {
    if (!diag) return;
    diag->fault_pc = pc;
    diag->fault_opcode = op;
    diag->message = msg ? msg : "";
}

/**
 * Lowers a Valhall BRANCH condition (including bits [39:37] combine mode and
 * bit [36] BRANCHZ/BRANCHNZ polarity) to a SPIR-V boolean matching
 * src/nterp/src/nterp_vulkend_adapter.cpp:exec_branch_insn() bit-for-bit.
 */
SpvId emit_branch_cond_bool(VhLowerCtx &ctx, const VhBranchCond &cond) {
    SpvModule &m = ctx.mod();
    const SpvTypeId t_u32 = ctx.t_u32();
    const SpvTypeId t_bool = ctx.t_bool();
    const SpvId c0 = m.const_u32(0u);

    SpvId cv = ctx.decode_src32(cond.src_enc, cond.fau_page);
    switch (cond.combine_mode) {
        case 1u:
            cv = m.emit_bitwise_and(t_u32, cv, m.const_u32(0xFFFFu));
            break;
        case 2u:
            cv = m.emit_shift_right_logical(t_u32, cv, m.const_u32(16u));
            break;
        case 3u: {
            const SpvId lo = m.emit_bitwise_and(t_u32, cv, m.const_u32(0xFFFFu));
            const SpvId hi = m.emit_shift_right_logical(t_u32, cv, m.const_u32(16u));
            const SpvId lo_nz = m.emit_i_not_equal(t_bool, lo, c0);
            const SpvId hi_nz = m.emit_i_not_equal(t_bool, hi, c0);
            const SpvId both = m.emit_logical_and(t_bool, lo_nz, hi_nz);
            cv = m.emit_select(t_u32, both, m.const_u32(1u), c0);
            break;
        }
        case 4u:
            cv = m.emit_bitwise_and(t_u32, cv, m.const_u32(0x00010001u));
            break;
        default:
            break;
    }

    return cond.branch_if_zero ? m.emit_i_equal(t_bool, cv, c0)
                               : m.emit_i_not_equal(t_bool, cv, c0);
}

/**
 * Pre-validates that every reachable non-branch instruction in `cfg` has a
 * registered lowering entry (ALU32/ALU64/NOP/CF_NOOP). Returns
 * ErrUnsupportedOp on any unimplemented opcode so callers fall back cleanly.
 */
VhCfgStatus validate_supported_ops(const VhCfg &cfg, VhCfgDiag *out_diag) {
    for (const auto &bb : cfg.blocks) {
        const uint32_t body_end = bb.term_is_branch_insn ? (bb.end_pc - 1u) : bb.end_pc;
        for (uint32_t pc = bb.start_pc; pc < body_end; ++pc) {
            const VhInsn &insn = cfg.insns[pc];
            if (insn.opcode >= kVhTotalSpecs) {
                set_diag(out_diag, pc, insn.opcode, "invalid decoded opcode");
                return VhCfgStatus::ErrIllegalEncoding;
            }
            const VhLowerRule &rule = kVhLowerRules[insn.opcode];
            if (rule.op == VH_LOP_NOP || rule.op == VH_LOP_CF_NOOP || rule.op == VH_LOP_JUMP) {
                continue;
            }
            if (valhall_spirv_lower_table[insn.opcode] == nullptr &&
                !vh_is_supported_mem_atomic_sync(insn)) {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "unsupported opcode '%s.%s' (id=%u) at PC %u",
                              kVhOpMeta[insn.opcode].name, kVhOpMeta[insn.opcode].variant,
                              static_cast<unsigned>(insn.opcode), pc);
                set_diag(out_diag, pc, insn.opcode, buf);
                return VhCfgStatus::ErrUnsupportedOp;
            }
        }
    }
    return VhCfgStatus::Ok;
}

/**
 * Dry-run structural checker verifying that the reducible fast path can emit
 * `cfg` with 0 block duplication, single-exit natural loops, single-level
 * break/continue, and strictly nested OpSelectionMerge/OpLoopMerge regions.
 */
class ReducibleDryRun {
public:
    ReducibleDryRun(const VhCfg &cfg, const VhDomInfo &dom)
        : cfg_(cfg), dom_(dom), visited_(cfg.blocks.size(), 0u) {
        for (uint32_t i = 0u; i < dom_.loops.size(); ++i) {
            // Multiple loops can share a header in degenerate cases; record outermost first.
            if (header_to_loop_.find(dom_.loops[i].header) == header_to_loop_.end()) {
                header_to_loop_[dom_.loops[i].header] = i;
            } else {
                shared_header_ = true;
            }
        }
    }

    bool check() {
        if (dom_.is_irreducible || shared_header_) return false;
        for (const auto &loop : dom_.loops) {
            if (loop.latches.size() != 1u || loop.exits.size() > 1u) {
                return false;
            }
        }
        return walk(0u, UINT32_MAX, -1, 0u);
    }

    int32_t loop_for_header(uint32_t h) const noexcept {
        auto it = header_to_loop_.find(h);
        return (it != header_to_loop_.end()) ? static_cast<int32_t>(it->second) : -1;
    }

private:
    bool walk(uint32_t curr, uint32_t stop_blk, int32_t active_loop, uint32_t depth) {
        if (depth > kVhMaxCfNesting) return false;
        while (curr != stop_blk && curr != UINT32_MAX) {
            if (active_loop >= 0) {
                const auto &L = dom_.loops[static_cast<uint32_t>(active_loop)];
                if (curr == L.header) {
                    // Valid continue back-edge to enclosing loop header.
                    return true;
                }
                if (!dom_.in_loop(curr, static_cast<uint32_t>(active_loop))) {
                    // Must target the enclosing loop's unique exit (single-level break).
                    return (!L.exits.empty() && curr == L.exits[0]);
                }
            }

            // Entering a nested natural loop?
            const int32_t new_loop = loop_for_header(curr);
            if (new_loop >= 0 && new_loop != active_loop) {
                const auto &L = dom_.loops[static_cast<uint32_t>(new_loop)];
                const uint32_t exit_blk = L.exits.empty() ? UINT32_MAX : L.exits[0];
                if (!walk_loop_header(curr, exit_blk, new_loop, depth + 1u)) {
                    return false;
                }
                curr = exit_blk;
                continue;
            }

            if (visited_[curr]) {
                return false;  // Unstructured DAG join; fall back to state machine.
            }
            visited_[curr] = 1u;

            const auto &bb = cfg_.blocks[curr];
            if (bb.term_kind == VhTermKind::End) {
                return true;
            }
            if (bb.term_kind == VhTermKind::Fallthrough || bb.term_kind == VhTermKind::UncondBranch) {
                curr = bb.succ[0];
                continue;
            }

            // CondBranch
            const uint32_t t = bb.succ[0];
            const uint32_t f = bb.succ[1];
            uint32_t merge = (dom_.ipdom[curr] >= 0 &&
                              static_cast<uint32_t>(dom_.ipdom[curr]) < dom_.num_blocks)
                                 ? static_cast<uint32_t>(dom_.ipdom[curr])
                                 : UINT32_MAX;

            // If merge is outside the active loop, clamp selection stop to loop exit (or none).
            bool merge_inside = true;
            if (merge == UINT32_MAX || merge == stop_blk) {
                merge_inside = false;
            } else if (active_loop >= 0 && !dom_.in_loop(merge, static_cast<uint32_t>(active_loop))) {
                merge_inside = false;
            }

            const uint32_t arm_stop = merge_inside ? merge : stop_blk;
            if (!walk(t, arm_stop, active_loop, depth + 1u)) return false;
            if (!walk(f, arm_stop, active_loop, depth + 1u)) return false;
            if (!merge_inside) return true;
            curr = merge;
        }
        return true;
    }

    bool walk_loop_header(uint32_t hdr, uint32_t exit_blk, int32_t loop_idx, uint32_t depth) {
        if (depth > kVhMaxCfNesting) return false;
        if (visited_[hdr]) return false;
        visited_[hdr] = 1u;

        const auto &bb = cfg_.blocks[hdr];
        if (bb.term_kind == VhTermKind::End) return true;
        if (bb.term_kind == VhTermKind::Fallthrough || bb.term_kind == VhTermKind::UncondBranch) {
            return walk(bb.succ[0], exit_blk, loop_idx, depth + 1u);
        }
        const uint32_t t = bb.succ[0];
        const uint32_t f = bb.succ[1];
        uint32_t merge = (dom_.ipdom[hdr] >= 0 &&
                          static_cast<uint32_t>(dom_.ipdom[hdr]) < dom_.num_blocks)
                             ? static_cast<uint32_t>(dom_.ipdom[hdr])
                             : UINT32_MAX;
        const bool merge_inside = (merge != UINT32_MAX && merge != exit_blk &&
                                   dom_.in_loop(merge, static_cast<uint32_t>(loop_idx)));
        const uint32_t arm_stop = merge_inside ? merge : exit_blk;
        if (!walk(t, arm_stop, loop_idx, depth + 1u)) return false;
        if (!walk(f, arm_stop, loop_idx, depth + 1u)) return false;
        if (merge_inside) {
            return walk(merge, exit_blk, loop_idx, depth + 1u);
        }
        return true;
    }

    const VhCfg &cfg_;
    const VhDomInfo &dom_;
    std::vector<uint8_t> visited_;
    std::unordered_map<uint32_t, uint32_t> header_to_loop_;
    bool shared_header_ = false;
};

/**
 * Shared SPIR-V code generator for both the Reducible Fast Path and the
 * Irreducible/General State-Machine fallback.
 */
class CfgSpirvEmitter {
public:
    CfgSpirvEmitter(SpvModule &mod,
                    const VhCfg &cfg,
                    const VhDomInfo &dom,
                    const VhLivenessInfo &live,
                    VhHybridRegFile &regs,
                    const VhCfgTranslateOptions &opts,
                    SpvId out_buf,
                    SpvTypeId t_ptr_ssbo_u32,
                    VhMemLower *mem_lower,
                    VhCfgTranslateStats &stats)
        : mod_(mod),
          cfg_(cfg),
          dom_(dom),
          live_(live),
          regs_(regs),
          ctx_(mod, regs, opts.gpu_arch),
          opts_(opts),
          out_buf_(out_buf),
          t_ptr_ssbo_u32_(t_ptr_ssbo_u32),
          mem_lower_(mem_lower),
          stats_(stats) {
        for (uint32_t i = 0u; i < dom_.loops.size(); ++i) {
            if (header_to_loop_.find(dom_.loops[i].header) == header_to_loop_.end()) {
                header_to_loop_[dom_.loops[i].header] = i;
            }
        }
    }

    /** Emits output_reg_mask registers to Set 0 Binding 1 and returns. */
    void emit_epilogue_and_return(bool from_cross_vars_only) {
        if (!out_buf_.valid() || opts_.abi_mode == VhComputeAbiMode::VulkendReconciled) {
            mod_.emit_return();
            return;
        }
        const SpvId c0 = mod_.const_u32(0u);
        uint64_t om = opts_.output_reg_mask;
        uint32_t out_slot = 0u;
        while (om != 0ULL) {
            const uint32_t r = static_cast<uint32_t>(__builtin_ctzll(om));
            om &= (om - 1ULL);
            const SpvId val = from_cross_vars_only
                                  ? regs_.read_gpr32(static_cast<uint8_t>(r))
                                  : regs_.read_gpr32(static_cast<uint8_t>(r));
            const SpvId idxs[2] = {c0, mod_.const_u32(out_slot++)};
            const SpvId ptr = mod_.emit_access_chain(t_ptr_ssbo_u32_, out_buf_, idxs);
            mod_.emit_store(ptr, val);
        }
        mod_.emit_return();
    }

    /** Lowers all non-branch instructions of basic block `bb_idx`. */
    bool lower_block_body(uint32_t bb_idx) {
        const auto &bb = cfg_.blocks[bb_idx];
        regs_.begin_block(bb_idx);
        if (mem_lower_) mem_lower_->begin_block();
        const uint32_t body_end = bb.term_is_branch_insn ? (bb.end_pc - 1u) : bb.end_pc;
        for (uint32_t pc = bb.start_pc; pc < body_end; ++pc) {
            if (opts_.debug_symbols) {
                mod_.debug_valhall_pc(pc);
            }
            const VhInsn &insn = cfg_.insns[pc];
            const VhLowerRule &rule = kVhLowerRules[insn.opcode];
            if (rule.op == VH_LOP_NOP || rule.op == VH_LOP_CF_NOOP || rule.op == VH_LOP_JUMP) {
                continue;
            }
            if (vh_is_supported_mem_atomic_sync(insn)) {
                if (!mem_lower_ || !mem_lower_->lower_insn(ctx_, insn, pc)) {
                    return false;
                }
                continue;
            }
            if (!vh_lower_alu_insn(ctx_, insn)) {
                return false;
            }
            if (mem_lower_) {
                const VhOpMeta &meta = kVhOpMeta[insn.opcode];
                if (meta.dest_kind != VH_DEST_NONE && meta.dst_w > 0u) {
                    const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                         : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    mem_lower_->invalidate_reg(dst);
                    if (meta.dest_kind == VH_DEST_FULL64 && dst + 1u < 64u) {
                        mem_lower_->invalidate_reg(static_cast<uint8_t>(dst + 1u));
                    }
                }
            }
        }
        return !mod_.oom();
    }

    // -----------------------------------------------------------------------
    // Path A: Reducible Fast Path (OpSelectionMerge + OpLoopMerge)
    // -----------------------------------------------------------------------
    struct LoopScope {
        int32_t loop_idx = -1;
        uint32_t header = UINT32_MAX;
        uint32_t exit_blk = UINT32_MAX;
        SpvLabelId cont_lbl{0u};
        SpvLabelId merge_lbl{0u};
        bool *exit_reachable = nullptr;
    };

    bool emit_reducible(SpvId trip_var) {
        trip_var_ = trip_var;
        bool dummy_reach = false;
        const LoopScope no_loop{};
        return emit_region(0u, UINT32_MAX, SpvLabelId{0u}, dummy_reach, no_loop, true);
    }

    // -----------------------------------------------------------------------
    // Path B: Irreducible / General State-Machine (OpLoopMerge + OpSwitch)
    // -----------------------------------------------------------------------
    bool emit_state_machine(SpvId state_var, SpvId trip_var) {
        ++stats_.num_irreducible_fallbacks;
        const uint32_t n = static_cast<uint32_t>(cfg_.blocks.size());
        const SpvTypeId t_u32 = ctx_.t_u32();
        const SpvTypeId t_bool = ctx_.t_bool();
        const SpvId c0 = mod_.const_u32(0u);

        mod_.emit_store(state_var, c0);
        if (trip_var.valid()) {
            mod_.emit_store(trip_var, c0);
        }

        const SpvLabelId sm_hdr = mod_.alloc_label_id();
        const SpvLabelId sm_disp = mod_.alloc_label_id();
        const SpvLabelId sm_sw_merge = mod_.alloc_label_id();
        const SpvLabelId sm_default = mod_.alloc_label_id();
        const SpvLabelId sm_cont = mod_.alloc_label_id();
        const SpvLabelId sm_exit = mod_.alloc_label_id();

        std::vector<SpvLabelId> blk_lbls(n);
        std::vector<SpvPairLitId> sw_cases(n);
        for (uint32_t b = 0u; b < n; ++b) {
            blk_lbls[b] = mod_.alloc_label_id();
            sw_cases[b] = SpvPairLitId{b, blk_lbls[b].as_id()};
            if (opts_.debug_symbols) {
                char nm[32];
                std::snprintf(nm, sizeof(nm), "sm_bb%u_pc%u", b, cfg_.blocks[b].start_pc);
                mod_.debug_name(blk_lbls[b].as_id(), nm);
            }
        }

        mod_.emit_branch(sm_hdr.as_id());

        // Loop header
        mod_.emit_label_id(sm_hdr);
        mod_.emit_loop_merge(sm_exit.as_id(), sm_cont.as_id(), spv::LoopControlMask::None);
        mod_.emit_branch(sm_disp.as_id());

        // Dispatch block
        mod_.emit_label_id(sm_disp);
        if (trip_var.valid() && opts_.fuzzer_trip_guard > 0u) {
            const SpvLabelId trip_ok_lbl = mod_.alloc_label_id();
            const SpvId cur_t = mod_.emit_load(t_u32, trip_var);
            const SpvId ok = mod_.emit_u_less_than(t_bool, cur_t, mod_.const_u32(opts_.fuzzer_trip_guard));
            mod_.emit_store(trip_var, mod_.emit_i_add(t_u32, cur_t, mod_.const_u32(1u)));
            mod_.emit_selection_merge(trip_ok_lbl.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(ok, trip_ok_lbl.as_id(), sm_exit.as_id());
            mod_.emit_label_id(trip_ok_lbl);
        }

        const SpvId st_val = mod_.emit_load(t_u32, state_var);
        mod_.emit_selection_merge(sm_sw_merge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_switch(st_val, sm_default.as_id(), sw_cases);

        for (uint32_t b = 0u; b < n; ++b) {
            mod_.emit_label_id(blk_lbls[b]);
            if (!lower_block_body(b)) return false;

            const auto &bb = cfg_.blocks[b];
            if (bb.term_kind == VhTermKind::End) {
                emit_epilogue_and_return(false);
            } else if (bb.term_kind == VhTermKind::Fallthrough ||
                       bb.term_kind == VhTermKind::UncondBranch) {
                regs_.flush_block(live_.live_out[b]);
                mod_.emit_store(state_var, mod_.const_u32(bb.succ[0]));
                mod_.emit_branch(sm_sw_merge.as_id());
            } else {
                const SpvId cond_b = emit_branch_cond_bool(ctx_, bb.cond);
                regs_.flush_block(live_.live_out[b]);
                const SpvId nxt = mod_.emit_select(
                    t_u32, cond_b, mod_.const_u32(bb.succ[0]), mod_.const_u32(bb.succ[1]));
                mod_.emit_store(state_var, nxt);
                mod_.emit_branch(sm_sw_merge.as_id());
            }
        }

        mod_.emit_label_id(sm_default);
        mod_.emit_branch(sm_exit.as_id());

        mod_.emit_label_id(sm_sw_merge);
        mod_.emit_branch(sm_cont.as_id());

        mod_.emit_label_id(sm_cont);
        mod_.emit_branch(sm_hdr.as_id());

        mod_.emit_label_id(sm_exit);
        regs_.begin_block(UINT32_MAX);
        emit_epilogue_and_return(true);
        return !mod_.oom();
    }

private:
    bool emit_region(uint32_t curr,
                     uint32_t stop_blk,
                     SpvLabelId stop_lbl,
                     bool &stop_reached,
                     const LoopScope &loop,
                     bool already_in_entry_block) {
        while (true) {
            if (curr == stop_blk) {
                if (stop_lbl.valid()) {
                    mod_.emit_branch(stop_lbl.as_id());
                    stop_reached = true;
                }
                return true;
            }

            if (loop.loop_idx >= 0) {
                if (curr == loop.header) {
                    mod_.emit_branch(loop.cont_lbl.as_id());
                    return true;
                }
                if (!dom_.in_loop(curr, static_cast<uint32_t>(loop.loop_idx))) {
                    mod_.emit_branch(loop.merge_lbl.as_id());
                    if (loop.exit_reachable) *loop.exit_reachable = true;
                    return true;
                }
            }

            // Entering a natural loop?
            auto it = header_to_loop_.find(curr);
            if (it != header_to_loop_.end() &&
                static_cast<int32_t>(it->second) != loop.loop_idx) {
                const uint32_t l_idx = it->second;
                const auto &L = dom_.loops[l_idx];
                const uint32_t exit_blk = L.exits.empty() ? UINT32_MAX : L.exits[0];
                ++stats_.num_reducible_loops;

                const SpvLabelId hdr_lbl = mod_.alloc_label_id();
                const SpvLabelId body_lbl = mod_.alloc_label_id();
                const SpvLabelId cont_lbl = mod_.alloc_label_id();
                const SpvLabelId merge_lbl = mod_.alloc_label_id();
                if (opts_.debug_symbols) {
                    char nm[32];
                    std::snprintf(nm, sizeof(nm), "loop_hdr_bb%u", curr);
                    mod_.debug_name(hdr_lbl.as_id(), nm);
                }

                mod_.emit_branch(hdr_lbl.as_id());
                mod_.emit_label_id(hdr_lbl);
                mod_.emit_loop_merge(merge_lbl.as_id(), cont_lbl.as_id(), spv::LoopControlMask::None);
                mod_.emit_branch(body_lbl.as_id());

                mod_.emit_label_id(body_lbl);
                bool exit_reached = false;
                if (trip_var_.valid() && opts_.fuzzer_trip_guard > 0u) {
                    const SpvLabelId trip_ok = mod_.alloc_label_id();
                    const SpvId cur_t = mod_.emit_load(ctx_.t_u32(), trip_var_);
                    const SpvId ok = mod_.emit_u_less_than(
                        ctx_.t_bool(), cur_t, mod_.const_u32(opts_.fuzzer_trip_guard));
                    mod_.emit_store(trip_var_, mod_.emit_i_add(ctx_.t_u32(), cur_t, mod_.const_u32(1u)));
                    mod_.emit_selection_merge(trip_ok.as_id(), spv::SelectionControlMask::None);
                    mod_.emit_branch_conditional(ok, trip_ok.as_id(), merge_lbl.as_id());
                    exit_reached = true;
                    mod_.emit_label_id(trip_ok);
                }

                LoopScope inner{};
                inner.loop_idx = static_cast<int32_t>(l_idx);
                inner.header = curr;
                inner.exit_blk = exit_blk;
                inner.cont_lbl = cont_lbl;
                inner.merge_lbl = merge_lbl;
                inner.exit_reachable = &exit_reached;

                if (!emit_block_and_continue(curr, exit_blk, merge_lbl, exit_reached, inner)) {
                    return false;
                }

                mod_.emit_label_id(cont_lbl);
                mod_.emit_branch(hdr_lbl.as_id());

                mod_.emit_label_id(merge_lbl);
                if (!exit_reached || exit_blk == UINT32_MAX) {
                    if (exit_reached) {
                        // Trip guard broke out of an exitless loop -> dump epilogue and return.
                        regs_.begin_block(UINT32_MAX);
                        emit_epilogue_and_return(true);
                    } else {
                        mod_.emit_unreachable();
                    }
                    return true;
                }

                curr = exit_blk;
                already_in_entry_block = true;
                continue;
            }

            if (!already_in_entry_block) {
                const SpvLabelId blk_lbl = mod_.alloc_label_id();
                mod_.emit_branch(blk_lbl.as_id());
                mod_.emit_label_id(blk_lbl);
            }
            return emit_block_and_continue(curr, stop_blk, stop_lbl, stop_reached, loop);
        }
    }

    bool emit_block_and_continue(uint32_t curr,
                                 uint32_t stop_blk,
                                 SpvLabelId stop_lbl,
                                 bool &stop_reached,
                                 const LoopScope &loop) {
        if (!lower_block_body(curr)) return false;
        const auto &bb = cfg_.blocks[curr];

        if (bb.term_kind == VhTermKind::End) {
            emit_epilogue_and_return(false);
            return true;
        }
        if (bb.term_kind == VhTermKind::Fallthrough || bb.term_kind == VhTermKind::UncondBranch) {
            regs_.flush_block(live_.live_out[curr]);
            return emit_region(bb.succ[0], stop_blk, stop_lbl, stop_reached, loop, false);
        }

        // CondBranch -> OpSelectionMerge
        ++stats_.num_reducible_selections;
        const SpvId cond_b = emit_branch_cond_bool(ctx_, bb.cond);
        regs_.flush_block(live_.live_out[curr]);

        const uint32_t t = bb.succ[0];
        const uint32_t f = bb.succ[1];
        uint32_t merge = (dom_.ipdom[curr] >= 0 &&
                          static_cast<uint32_t>(dom_.ipdom[curr]) < dom_.num_blocks)
                             ? static_cast<uint32_t>(dom_.ipdom[curr])
                             : UINT32_MAX;

        bool merge_inside = true;
        if (merge == UINT32_MAX || merge == stop_blk) {
            merge_inside = false;
        } else if (loop.loop_idx >= 0 && !dom_.in_loop(merge, static_cast<uint32_t>(loop.loop_idx))) {
            merge_inside = false;
        }

        const SpvLabelId sel_merge_lbl = mod_.alloc_label_id();
        const uint32_t arm_stop = merge_inside ? merge : stop_blk;
        // Always target this selection's OWN merge block (SPIR-V §2.11.1 forbids
        // jumping directly from an inner selection to an enclosing selection's merge).
        const SpvLabelId arm_stop_lbl = sel_merge_lbl;

        bool sel_merge_reached = false;
        bool &arm_stop_reached = sel_merge_reached;

        auto resolve_direct_target = [&](uint32_t tgt, SpvLabelId &direct_lbl) -> bool {
            if (tgt == arm_stop && arm_stop_lbl.valid()) {
                direct_lbl = arm_stop_lbl;
                arm_stop_reached = true;
                return true;
            }
            if (loop.loop_idx >= 0) {
                if (tgt == loop.header) {
                    direct_lbl = loop.cont_lbl;
                    return true;
                }
                if (!dom_.in_loop(tgt, static_cast<uint32_t>(loop.loop_idx))) {
                    direct_lbl = loop.merge_lbl;
                    if (loop.exit_reachable) *loop.exit_reachable = true;
                    return true;
                }
            }
            return false;
        };

        SpvLabelId then_direct{0u};
        SpvLabelId else_direct{0u};
        const bool then_is_direct = resolve_direct_target(t, then_direct);
        const bool else_is_direct = resolve_direct_target(f, else_direct);

        const SpvLabelId then_lbl = then_is_direct ? then_direct : mod_.alloc_label_id();
        const SpvLabelId else_lbl = else_is_direct ? else_direct : mod_.alloc_label_id();

        mod_.emit_selection_merge(sel_merge_lbl.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(cond_b, then_lbl.as_id(), else_lbl.as_id());

        if (!then_is_direct) {
            mod_.emit_label_id(then_lbl);
            if (!emit_region(t, arm_stop, arm_stop_lbl, arm_stop_reached, loop, true)) {
                return false;
            }
        }
        if (!else_is_direct) {
            mod_.emit_label_id(else_lbl);
            if (!emit_region(f, arm_stop, arm_stop_lbl, arm_stop_reached, loop, true)) {
                return false;
            }
        }

        mod_.emit_label_id(sel_merge_lbl);
        if (!sel_merge_reached) {
            mod_.emit_unreachable();
            return true;
        }
        if (!merge_inside) {
            if (stop_lbl.valid()) {
                mod_.emit_branch(stop_lbl.as_id());
                stop_reached = true;
            } else {
                mod_.emit_unreachable();
            }
            return true;
        }
        return emit_region(merge, stop_blk, stop_lbl, stop_reached, loop, true);
    }

    SpvModule &mod_;
    const VhCfg &cfg_;
    const VhDomInfo &dom_;
    const VhLivenessInfo &live_;
    VhHybridRegFile &regs_;
    VhLowerCtx ctx_;
    const VhCfgTranslateOptions &opts_;
    SpvId out_buf_{0u};
    SpvTypeId t_ptr_ssbo_u32_{0u};
    VhMemLower *mem_lower_ = nullptr;
    VhCfgTranslateStats &stats_;
    SpvId trip_var_{0u};
    std::unordered_map<uint32_t, uint32_t> header_to_loop_;
};

}  // namespace

VhCfgStatus vh_translate_compute_cfg(const uint64_t *words,
                                     size_t word_count,
                                     const VhCfgTranslateOptions &opts,
                                     std::vector<uint32_t> &out_spirv,
                                     VhCfgTranslateStats *out_stats,
                                     VhCfgDiag *out_diag) {
    out_spirv.clear();
    VhCfgTranslateStats stats{};

    // Pass 1: Decode & CFG discovery
    VhCfg cfg{};
    const VhCfgStatus p1 = vh_build_cfg(words, word_count, opts.gpu_arch, cfg, out_diag);
    if (p1 != VhCfgStatus::Ok) {
        return p1;
    }

    const VhCfgStatus op_st = validate_supported_ops(cfg, out_diag);
    if (op_st != VhCfgStatus::Ok) {
        return op_st;
    }

    // Pass 2A: Cooper-Harvey-Kennedy Dom/PostDom + Natural Loops + Synthetic Latches
    VhDomInfo dom{};
    vh_compute_dom_info(cfg, dom);
    vh_insert_synthetic_latches(cfg, dom);

    stats.num_blocks = static_cast<uint32_t>(cfg.blocks.size());
    stats.num_natural_loops = static_cast<uint32_t>(dom.loops.size());
    stats.num_synthetic_latches = dom.synthetic_latches_inserted;
    stats.is_irreducible = dom.is_irreducible;

    const bool is_reconciled = (opts.abi_mode == VhComputeAbiMode::VulkendReconciled);

    // Pass 3: 64-bit bitmask liveness
    VhLivenessInfo live{};
    const uint64_t out_mask = is_reconciled ? 0ULL : opts.output_reg_mask;
    const uint64_t pre_mask = is_reconciled ? 0ULL : opts.spd_preload_mask;
    vh_compute_liveness(cfg, out_mask, pre_mask, live);
    stats.cross_mask = live.cross_mask;

    // Decide Reducible Fast Path vs Irreducible/General State Machine
    ReducibleDryRun dry(cfg, dom);
    const bool use_reducible = !opts.force_state_machine && dry.check();

    // Pre-scan memory/BDA/WLS/TLS usage when emitting the reconciled Set 0..3 ABI
    VhMemScanResult mem_scan{};
    if (is_reconciled) {
        mem_scan = vh_scan_mem_usage(cfg, opts.srt_ssbo_count, opts.wls_size_bytes,
                                     opts.tls_size_bytes, opts.enable_bda_xlate_hook);
    }

    // Pass 5: Module preamble & descriptor interface
    SpvModule mod(spv::kVersion1_6);
    mod.set_debug_symbols(opts.debug_symbols);
    mod.require_capability(spv::Capability::Shader);
    if (is_reconciled && mem_scan.uses_bda) {
        mod.require_capability(spv::Capability::PhysicalStorageBufferAddresses);
        mod.require_capability(spv::Capability::Int64);
        mod.emit_memory_model(spv::AddressingModel::PhysicalStorageBuffer64,
                              spv::MemoryModel::GLSL450);
    } else {
        mod.emit_memory_model(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);
    }

    const SpvTypeId t_void = mod.type_void();
    const SpvTypeId t_fn = mod.type_function(t_void);
    const SpvTypeId t_u32 = mod.type_int(32u, false);
    const SpvTypeId t_ptr_fn_u32 = mod.type_pointer(spv::StorageClass::Function, t_u32);

    SpvId in_buf{0u};
    SpvId out_buf{0u};
    SpvTypeId t_ptr_ssbo_u32{0u};
    std::vector<SpvId> iface;
    std::unique_ptr<VhMemLower> mem_lower;

    if (is_reconciled) {
        const bool synth_short = (cfg.insns.size() <= 3u && opts.srt_ssbo_count > 0u);
        mem_lower = std::make_unique<VhMemLower>(
            mod, opts.descriptor_layout, mem_scan, opts.srt_ssbo_count,
            opts.wls_size_bytes, opts.tls_size_bytes, synth_short, opts.debug_symbols);
        mem_lower->declare_descriptors_and_builtins(iface);
        mem_lower->emit_bda_translate_helper();
        in_buf = mem_lower->fau_buf();
        t_ptr_ssbo_u32 = mem_lower->t_ptr_ssbo_u32();
    } else {
        const SpvTypeId t_arr = mod.type_runtime_array(t_u32);
        mod.decorate_u32(t_arr.as_id(), spv::Decoration::ArrayStride, 4u);

        const SpvTypeId members[1] = {t_arr};
        const SpvTypeId t_blk = mod.type_struct(members, 1u);
        mod.decorate(t_blk.as_id(), spv::Decoration::Block);
        mod.member_decorate_u32(t_blk, 0u, spv::Decoration::Offset, 0u);

        const SpvTypeId t_ptr_blk = mod.type_pointer(spv::StorageClass::StorageBuffer, t_blk);
        t_ptr_ssbo_u32 = mod.type_pointer(spv::StorageClass::StorageBuffer, t_u32);

        in_buf = mod.emit_global_variable(t_ptr_blk, spv::StorageClass::StorageBuffer);
        mod.decorate_u32(in_buf, spv::Decoration::DescriptorSet, 0u);
        mod.decorate_u32(in_buf, spv::Decoration::Binding, 0u);

        out_buf = mod.emit_global_variable(t_ptr_blk, spv::StorageClass::StorageBuffer);
        mod.decorate_u32(out_buf, spv::Decoration::DescriptorSet, 0u);
        mod.decorate_u32(out_buf, spv::Decoration::Binding, 1u);

        iface.push_back(in_buf);
        iface.push_back(out_buf);
        if (opts.debug_symbols) {
            mod.debug_name(in_buf, "in_buf");
            mod.debug_name(out_buf, "out_buf");
        }
    }

    const SpvId main_fn = mod.emit_function(t_void, spv::FunctionControlMask::None, t_fn.as_id());
    mod.emit_entry_point(spv::ExecutionModel::GLCompute, main_fn, "main", iface);
    const uint32_t ls[3] = {
        opts.workgroup_size[0] ? opts.workgroup_size[0] : 1u,
        opts.workgroup_size[1] ? opts.workgroup_size[1] : 1u,
        opts.workgroup_size[2] ? opts.workgroup_size[2] : 1u,
    };
    mod.emit_execution_mode(main_fn, spv::ExecutionMode::LocalSize, ls);
    if (opts.debug_symbols) mod.debug_name(main_fn, "main");

    // Entry block: all OpVariable Function declarations MUST come first (§2.16.1).
    (void)mod.emit_label();

    SpvId state_var{0u};
    if (!use_reducible) {
        state_var = mod.emit_function_variable(t_ptr_fn_u32);
        if (opts.debug_symbols) mod.debug_name(state_var, "cfg_state");
    }
    SpvId trip_var{0u};
    if (opts.fuzzer_trip_guard > 0u && (!use_reducible || !dom.loops.empty())) {
        trip_var = mod.emit_function_variable(t_ptr_fn_u32);
        if (opts.debug_symbols) mod.debug_name(trip_var, "fuzzer_trip_cnt");
    }

    VhHybridRegFile regs(mod, in_buf, t_u32, t_ptr_ssbo_u32, live.cross_mask, pre_mask,
                         is_reconciled ? 0u : 64u, is_reconciled ? 255u : 63u);
    regs.emit_function_vars(opts.debug_symbols);
    regs.emit_entry_preload(live.live_in[0]);
    if (mem_lower) {
        std::array<SpvId, 8> bi;
        mem_lower->emit_compute_builtin_preloads(bi);
        for (uint32_t i = 0u; i < 8u; ++i) {
            regs.set_builtin_preload(static_cast<uint8_t>(55u + i), bi[i]);
        }
    }
    if (trip_var.valid() && use_reducible) {
        mod.emit_store(trip_var, mod.const_u32(0u));
    }

    // Pass 2B + Pass 4: Emit structured CFG + lowered Valhall blocks
    CfgSpirvEmitter emitter(mod, cfg, dom, live, regs, opts, out_buf, t_ptr_ssbo_u32,
                            mem_lower.get(), stats);
    const bool ok = use_reducible ? emitter.emit_reducible(trip_var)
                                  : emitter.emit_state_machine(state_var, trip_var);
    if (!ok) {
        set_diag(out_diag, 0u, VH_OP_INVALID, "SPIR-V CFG emission failed (OOM or lowering error)");
        return VhCfgStatus::ErrInternal;
    }

    mod.emit_function_end();

    // Pass 6: Finalize & optional out-of-process spirv-val
    if (!mod.finalize(out_spirv)) {
        set_diag(out_diag, 0u, VH_OP_INVALID, "SpvModule::finalize exceeded arena or 16 MB limit");
        return VhCfgStatus::ErrLimitExceeded;
    }

    stats.num_func_vars = regs.num_func_vars();
    stats.num_ssa_forwards = regs.num_ssa_forwards();
    stats.num_loads = regs.num_loads_emitted();
    stats.num_stores = regs.num_stores_emitted();
    if (mem_lower) {
        stats.uses_bda = mem_lower->uses_bda();
        stats.uses_wls = mem_lower->uses_wls();
        stats.used_ssbo_mask = mem_lower->used_ssbo_mask();
    }
    if (out_stats) *out_stats = stats;

    if (opts.validate_spirv) {
        SpvValidateReport vr = validate_spirv_out_of_process(
            out_spirv.data(), out_spirv.size(), nullptr, mod.last_valhall_pc_bytes());
        if (vr.status == SpvValidateStatus::InvalidSpirv ||
            vr.status == SpvValidateStatus::SpawnError) {
            std::string msg = vr.validator_stderr;
            if (!vr.disassembly.empty()) {
                msg += "\n--- spirv-dis ---\n" + vr.disassembly;
            }
            set_diag(out_diag, 0u, VH_OP_INVALID, msg.c_str());
            return VhCfgStatus::ErrInternal;
        }
    }

    return VhCfgStatus::Ok;
}

}  // namespace v2s

extern "C" int vh_translate_vulkend_compute_c(const vulkend_shader_request_t *req,
                                              vulkend_spirv_output_t *out) {
    if (!req || !out || !req->code || req->code_bytes == 0u || (req->code_bytes % 8u) != 0u) {
        return -1;
    }
    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = static_cast<uint8_t>((req->gpu_arch >= 9u && req->gpu_arch <= 14u) ? req->gpu_arch : 11u);
    opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts.descriptor_layout = req->descriptor_layout.layout_valid
                                 ? req->descriptor_layout
                                 : vulkend_default_descriptor_layout();
    opts.workgroup_size[0] = req->workgroup_size[0] ? req->workgroup_size[0] : 1u;
    opts.workgroup_size[1] = req->workgroup_size[1] ? req->workgroup_size[1] : 1u;
    opts.workgroup_size[2] = req->workgroup_size[2] ? req->workgroup_size[2] : 1u;
    opts.srt_ssbo_count = req->max_srt_tables ? req->max_srt_tables : 2u;
    opts.wls_size_bytes = req->wls_size_bytes;
    opts.tls_size_bytes = req->tls_size_bytes;
    opts.enable_bda_xlate_hook = req->enable_bda_xlate_hook;

    std::vector<uint32_t> spv;
    v2s::VhCfgTranslateStats stats{};
    v2s::VhCfgDiag diag{};
    const v2s::VhCfgStatus st = v2s::vh_translate_compute_cfg(
        reinterpret_cast<const uint64_t *>(req->code), req->code_bytes / 8u,
        opts, spv, &stats, &diag);
    if (st != v2s::VhCfgStatus::Ok || spv.empty()) {
        out->fault_pc_offset = diag.fault_pc * 8u;
        out->unsupported_opcode = diag.fault_opcode;
        switch (st) {
            case v2s::VhCfgStatus::ErrUnsupportedOp:
                out->status = VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP;
                return -2;
            case v2s::VhCfgStatus::ErrIllegalEncoding:
                out->status = VULKEND_TRANSLATE_ERR_ILLEGAL_ENC;
                out->illegal_encoding = true;
                return -3;
            case v2s::VhCfgStatus::ErrLimitExceeded:
                out->status = VULKEND_TRANSLATE_ERR_OUT_OF_MEMORY;
                return -4;
            default:
                out->status = VULKEND_TRANSLATE_ERR_INTERNAL;
                return -1;
        }
    }

    uint32_t *buf = static_cast<uint32_t *>(std::malloc(spv.size() * sizeof(uint32_t)));
    if (!buf) {
        out->status = VULKEND_TRANSLATE_ERR_OUT_OF_MEMORY;
        return -4;
    }
    std::memcpy(buf, spv.data(), spv.size() * sizeof(uint32_t));
    out->status = VULKEND_TRANSLATE_OK;
    out->words = buf;
    out->word_count = spv.size();
    out->used_fau_words = req->fau_word_count;
    out->used_ssbo_mask = stats.used_ssbo_mask;
    out->uses_bda = stats.uses_bda;
    out->uses_wls = stats.uses_wls;
    return 0;
}
