#include "lower/vh_subgroup_lower.h"

#include "valhall_spirv_lower_gen.h"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace v2s {

namespace {

constexpr uint32_t kMaxWgSubgroupThreads = 1024u;
constexpr uint32_t kSpvScopeWorkgroup = 2u;
constexpr uint32_t kSpvMemSemAcqRelWorkgroup = 0x0108u;  // AcquireRelease (0x8) | WorkgroupMemory (0x100)

uint32_t clper_inactive_val(uint8_t inactive_mode) noexcept {
    switch (inactive_mode & 0xFu) {
        case 0:  return 0x00000000u;
        case 1:  return 0xFFFFFFFFu;
        case 2:  return 0x00000001u;
        case 3:  return 0x00010001u;
        case 4:  return 0x80000000u;
        case 5:  return 0x7FFFFFFFu;
        case 6:  return 0x80008000u;
        case 7:  return 0x7FFF7FFFu;
        case 8:  return 0x80808080u;
        case 9:  return 0x7F7F7F7Fu;
        case 10: return 0x3F800000u;
        case 11: return 0x3C003C00u;
        case 12: return 0xFF800000u;
        case 13: return 0x7F800000u;
        case 14: return 0xFC00FC00u;
        case 15: return 0x7C007C00u;
        default: return 0x00000000u;
    }
}

}  // namespace

VhSubgroupScanResult vh_scan_subgroup_usage(const VhCfg &cfg) noexcept {
    VhSubgroupScanResult res{};
    for (const auto &insn : cfg.insns) {
        if (insn.opcode >= kVhTotalSpecs) continue;
        if (insn.fau_page == 3u) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint8_t se = insn.src[i];
                if (se == 0xE2u || se == 0xE3u) {
                    res.uses_subgroup = true;
                }
            }
        }
        const VhLowerRule &rule = kVhLowerRules[insn.opcode];
        if (rule.dispatch != VH_LDISP_SUBGROUP) continue;
        res.uses_subgroup = true;
        if (rule.op == VH_LOP_WMASK) {
            res.uses_ballot = true;
        } else if (rule.op == VH_LOP_CLPER) {
            res.uses_shuffle = true;
            res.uses_ballot = true;
            const uint32_t sg_size = 2u << (static_cast<uint32_t>((insn.raw >> 36) & 3u));
            if (sg_size == 4u) {
                res.uses_quad = true;
            }
        }
    }
    return res;
}

bool vh_is_supported_subgroup(const VhInsn &insn) noexcept {
    if (insn.opcode >= kVhTotalSpecs) return false;
    const VhLowerRule &rule = kVhLowerRules[insn.opcode];
    if (rule.dispatch != VH_LDISP_SUBGROUP) return false;
    return rule.op == VH_LOP_WMASK || rule.op == VH_LOP_CLPER;
}

VhSubgroupLower::VhSubgroupLower(SpvModule &mod,
                                 const VhSubgroupScanResult &scan,
                                 bool debug_symbols,
                                 bool is_fragment_stage,
                                 SpvId compute_local_idx,
                                 uint32_t total_wg_threads)
    : mod_(mod), scan_(scan), debug_symbols_(debug_symbols),
      is_fragment_stage_(is_fragment_stage),
      gl_compute_local_idx_(compute_local_idx),
      total_wg_threads_(total_wg_threads) {}

void VhSubgroupLower::declare_builtins(std::vector<SpvId> &out_interface) {
    if (!scan_.uses_subgroup) return;
    mod_.require_capability(spv::Capability::GroupNonUniform);
    if (scan_.uses_ballot) {
        mod_.require_capability(spv::Capability::GroupNonUniformBallot);
    }
    if (scan_.uses_shuffle) {
        mod_.require_capability(spv::Capability::GroupNonUniformShuffle);
    }
    if (is_fragment_stage_ && scan_.uses_quad) {
        mod_.require_capability(spv::Capability::GroupNonUniformQuad);
    }
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_ptr_in_u32 = mod_.type_pointer(spv::StorageClass::Input, t_u32);
    gl_subgroup_local_id_ = mod_.emit_global_variable(t_ptr_in_u32, spv::StorageClass::Input);
    mod_.decorate_u32(gl_subgroup_local_id_, spv::Decoration::BuiltIn,
                      static_cast<uint32_t>(spv::BuiltIn::SubgroupLocalInvocationId));
    if (is_fragment_stage_) {
        mod_.decorate(gl_subgroup_local_id_, spv::Decoration::Flat);
    }
    if (debug_symbols_) mod_.debug_name(gl_subgroup_local_id_, "gl_SubgroupInvocationID");
    out_interface.push_back(gl_subgroup_local_id_);

    if (!is_fragment_stage_ && gl_compute_local_idx_.valid() &&
        total_wg_threads_ > 1u && total_wg_threads_ <= kMaxWgSubgroupThreads &&
        (scan_.uses_ballot || scan_.uses_shuffle)) {
        const SpvTypeId t_wg_arr = mod_.type_array(t_u32, mod_.const_u32(total_wg_threads_));
        const SpvTypeId t_ptr_wg_arr = mod_.type_pointer(spv::StorageClass::Workgroup, t_wg_arr);
        t_ptr_wg_u32_ = mod_.type_pointer(spv::StorageClass::Workgroup, t_u32);
        sg_shared_arr_ = mod_.emit_global_variable(t_ptr_wg_arr, spv::StorageClass::Workgroup);
        if (debug_symbols_) mod_.debug_name(sg_shared_arr_, "vh_sg16_shared0");
        out_interface.push_back(sg_shared_arr_);

        sg_shared_arr1_ = mod_.emit_global_variable(t_ptr_wg_arr, spv::StorageClass::Workgroup);
        if (debug_symbols_) mod_.debug_name(sg_shared_arr1_, "vh_sg16_shared1");
        out_interface.push_back(sg_shared_arr1_);

        sg_active_arr_ = mod_.emit_global_variable(t_ptr_wg_arr, spv::StorageClass::Workgroup);
        if (debug_symbols_) mod_.debug_name(sg_active_arr_, "vh_sg16_active0");
        out_interface.push_back(sg_active_arr_);

        sg_active_arr1_ = mod_.emit_global_variable(t_ptr_wg_arr, spv::StorageClass::Workgroup);
        if (debug_symbols_) mod_.debug_name(sg_active_arr1_, "vh_sg16_active1");
        out_interface.push_back(sg_active_arr1_);

        const SpvTypeId t_ring4 = mod_.type_array(t_u32, mod_.const_u32(4u));
        const SpvTypeId t_ptr_ring4 = mod_.type_pointer(spv::StorageClass::Workgroup, t_ring4);
        wg_min_bb_ring_ = mod_.emit_global_variable(t_ptr_ring4, spv::StorageClass::Workgroup);
        if (debug_symbols_) mod_.debug_name(wg_min_bb_ring_, "vh_wg_min_bb_ring");
        out_interface.push_back(wg_min_bb_ring_);
    }
}

bool VhSubgroupLower::can_use_lockstep_wg_emul() const noexcept {
    return !is_fragment_stage_ && sg_shared_arr_.valid() && sg_shared_arr1_.valid() &&
           sg_active_arr_.valid() && sg_active_arr1_.valid() && wg_min_bb_ring_.valid() &&
           gl_compute_local_idx_.valid() &&
           total_wg_threads_ > 1u && total_wg_threads_ <= kMaxWgSubgroupThreads;
}

void VhSubgroupLower::emit_lockstep_init(SpvId iter_slot_var) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_bool = mod_.type_bool();
    mod_.emit_store(iter_slot_var, mod_.const_u32(0u));
    const SpvId lidx = mod_.emit_load(t_u32, gl_compute_local_idx_);
    const SpvId is_t0 = mod_.emit_i_equal(t_bool, lidx, mod_.const_u32(0u));
    const SpvLabelId then_lbl = mod_.alloc_label_id();
    const SpvLabelId merge_lbl = mod_.alloc_label_id();
    mod_.emit_selection_merge(merge_lbl.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_t0, then_lbl.as_id(), merge_lbl.as_id());
    mod_.emit_label_id(then_lbl);
    for (uint32_t k = 0u; k < 4u; ++k) {
        const SpvId idxs[1] = {mod_.const_u32(k)};
        const SpvId ptr = mod_.emit_access_chain(t_ptr_wg_u32_, wg_min_bb_ring_, idxs);
        mod_.emit_store(ptr, mod_.const_u32(0xFFFFFFFFu));
    }
    mod_.emit_branch(merge_lbl.as_id());
    mod_.emit_label_id(merge_lbl);
}

void VhSubgroupLower::emit_lockstep_propose_bb(SpvId cur_state_val, SpvId iter_slot_var) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_bool = mod_.type_bool();
    const SpvId cur_slot = mod_.emit_load(t_u32, iter_slot_var);
    const SpvId reset_slot = mod_.emit_bitwise_xor(t_u32, cur_slot, mod_.const_u32(2u));

    const SpvId lidx = mod_.emit_load(t_u32, gl_compute_local_idx_);
    const SpvId is_t0 = mod_.emit_i_equal(t_bool, lidx, mod_.const_u32(0u));
    const SpvLabelId then_lbl = mod_.alloc_label_id();
    const SpvLabelId merge_lbl = mod_.alloc_label_id();
    mod_.emit_selection_merge(merge_lbl.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_t0, then_lbl.as_id(), merge_lbl.as_id());
    mod_.emit_label_id(then_lbl);
    {
        const SpvId r_idxs[1] = {reset_slot};
        const SpvId r_ptr = mod_.emit_access_chain(t_ptr_wg_u32_, wg_min_bb_ring_, r_idxs);
        mod_.emit_store(r_ptr, mod_.const_u32(0xFFFFFFFFu));
    }
    mod_.emit_branch(merge_lbl.as_id());
    mod_.emit_label_id(merge_lbl);

    const SpvId c_idxs[1] = {cur_slot};
    const SpvId c_ptr = mod_.emit_access_chain(t_ptr_wg_u32_, wg_min_bb_ring_, c_idxs);
    (void)mod_.emit_atomic_u_min(t_u32, c_ptr,
                                 mod_.const_u32(kSpvScopeWorkgroup),
                                 mod_.const_u32(kSpvMemSemAcqRelWorkgroup),
                                 cur_state_val);
}

SpvId VhSubgroupLower::emit_lockstep_read_min_bb(SpvId iter_slot_var) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvId cur_slot = mod_.emit_load(t_u32, iter_slot_var);
    const SpvId nxt_slot = mod_.emit_bitwise_and(
        t_u32, mod_.emit_i_add(t_u32, cur_slot, mod_.const_u32(1u)), mod_.const_u32(3u));
    mod_.emit_store(iter_slot_var, nxt_slot);
    const SpvId c_idxs[1] = {cur_slot};
    const SpvId c_ptr = mod_.emit_access_chain(t_ptr_wg_u32_, wg_min_bb_ring_, c_idxs);
    return mod_.emit_load(t_u32, c_ptr);
}

bool VhSubgroupLower::emit_wmask_lockstep_eval_active(VhLowerCtx &ctx, const VhInsn &insn,
                                                      SpvId tmp_u32_var) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_bool = mod_.type_bool();
    const bool is_const_true = (insn.num_srcs == 0u || insn.src[0] == 0xFFu || insn.src[0] == 0xC1u);
    if (is_const_true) {
        mod_.emit_store(tmp_u32_var, mod_.const_u32(1u));
    } else {
        const SpvId pred_u = ctx.decode_src32(insn.src[0], insn.fau_page);
        const SpvId pred_b = mod_.emit_i_not_equal(t_bool, pred_u, mod_.const_u32(0u));
        mod_.emit_store(tmp_u32_var, mod_.emit_select(t_u32, pred_b, mod_.const_u32(1u), mod_.const_u32(0u)));
    }
    return !mod_.oom();
}

void VhSubgroupLower::emit_lockstep_publish_shared(SpvId pop_val, SpvId is_active, SpvId tmp_val_var) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_bool = mod_.type_bool();
    const SpvId lidx = mod_.emit_load(t_u32, gl_compute_local_idx_);
    const SpvId val = mod_.emit_load(t_u32, tmp_val_var);
    const SpvId use1 = mod_.emit_logical_or(
        t_bool,
        mod_.emit_i_equal(t_bool, pop_val, mod_.const_u32(2u)),
        mod_.emit_i_equal(t_bool, pop_val, mod_.const_u32(4u)));
    const SpvId is_clper = mod_.emit_u_greater_than_equal(t_bool, pop_val, mod_.const_u32(3u));
    const SpvId act_u = mod_.emit_select(t_u32, is_active, mod_.const_u32(1u), mod_.const_u32(0u));
    const SpvId idxs[1] = {lidx};

    const SpvLabelId arr1_lbl = mod_.alloc_label_id();
    const SpvLabelId arr0_lbl = mod_.alloc_label_id();
    const SpvLabelId merge_lbl = mod_.alloc_label_id();
    mod_.emit_selection_merge(merge_lbl.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(use1, arr1_lbl.as_id(), arr0_lbl.as_id());

    mod_.emit_label_id(arr1_lbl);
    mod_.emit_store(mod_.emit_access_chain(t_ptr_wg_u32_, sg_shared_arr1_, idxs), val);
    {
        const SpvLabelId cl_then = mod_.alloc_label_id();
        const SpvLabelId cl_merge = mod_.alloc_label_id();
        mod_.emit_selection_merge(cl_merge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_clper, cl_then.as_id(), cl_merge.as_id());
        mod_.emit_label_id(cl_then);
        mod_.emit_store(mod_.emit_access_chain(t_ptr_wg_u32_, sg_active_arr1_, idxs), act_u);
        mod_.emit_branch(cl_merge.as_id());
        mod_.emit_label_id(cl_merge);
    }
    mod_.emit_branch(merge_lbl.as_id());

    mod_.emit_label_id(arr0_lbl);
    mod_.emit_store(mod_.emit_access_chain(t_ptr_wg_u32_, sg_shared_arr_, idxs), val);
    {
        const SpvLabelId cl_then = mod_.alloc_label_id();
        const SpvLabelId cl_merge = mod_.alloc_label_id();
        mod_.emit_selection_merge(cl_merge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_clper, cl_then.as_id(), cl_merge.as_id());
        mod_.emit_label_id(cl_then);
        mod_.emit_store(mod_.emit_access_chain(t_ptr_wg_u32_, sg_active_arr_, idxs), act_u);
        mod_.emit_branch(cl_merge.as_id());
        mod_.emit_label_id(cl_merge);
    }
    mod_.emit_branch(merge_lbl.as_id());

    mod_.emit_label_id(merge_lbl);
}

void VhSubgroupLower::emit_wmask_lockstep_gather_shared(SpvId use_arr1_bool, SpvId sg_size_val,
                                                        SpvId out_res_var, SpvId /*loop_k_var*/) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_bool = mod_.type_bool();
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId c_total = mod_.const_u32(total_wg_threads_);

    const SpvId lidx = mod_.emit_load(t_u32, gl_compute_local_idx_);
    const SpvId sg_mask = mod_.emit_i_sub(t_u32, sg_size_val, c1);
    const SpvId inv_mask = mod_.emit_not(t_u32, sg_mask);
    const SpvId sg_base = mod_.emit_bitwise_and(t_u32, lidx, inv_mask);

    SpvId ballot = c0;
    for (uint32_t k = 0u; k < 16u; ++k) {
        const SpvId ck = mod_.const_u32(k);
        const SpvId in_sg = mod_.emit_u_less_than(t_bool, ck, sg_size_val);
        const SpvId peer_idx = (k == 0u) ? sg_base : mod_.emit_i_add(t_u32, sg_base, ck);
        const SpvId in_wg = mod_.emit_u_less_than(t_bool, peer_idx, c_total);
        const SpvId valid = mod_.emit_logical_and(t_bool, in_sg, in_wg);
        const SpvId safe_idx = mod_.emit_select(t_u32, valid, peer_idx, lidx);
        const SpvId idxs[1] = {safe_idx};
        const SpvId p0 = mod_.emit_access_chain(t_ptr_wg_u32_, sg_shared_arr_, idxs);
        const SpvId p1 = mod_.emit_access_chain(t_ptr_wg_u32_, sg_shared_arr1_, idxs);
        const SpvId raw_bit = mod_.emit_select(t_u32, use_arr1_bool,
                                               mod_.emit_load(t_u32, p1),
                                               mod_.emit_load(t_u32, p0));
        const SpvId peer_bit = mod_.emit_select(t_u32, valid, raw_bit, c0);
        const SpvId shifted = (k == 0u) ? peer_bit : mod_.emit_shift_left_logical(t_u32, peer_bit, ck);
        ballot = (k == 0u) ? shifted : mod_.emit_bitwise_or(t_u32, ballot, shifted);
    }
    mod_.emit_store(out_res_var, ballot);
}

bool VhSubgroupLower::emit_clper_lockstep_eval_active(VhLowerCtx &ctx, const VhInsn &insn,
                                                      SpvId tmp_s0_var, SpvId tmp_src_var,
                                                      SpvId tmp_oob_var) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    const SpvTypeId t_bool = mod_.type_bool();

    const uint8_t lanes1 = static_cast<uint8_t>((insn.raw >> 26) & 0xFu);
    const uint8_t lane_op = static_cast<uint8_t>((insn.raw >> 32) & 0xFu);
    const uint8_t sg_enc = static_cast<uint8_t>((insn.raw >> 36) & 0xFu);
    const uint32_t sg_size = 2u << (sg_enc & 3u);
    const uint32_t sg_mask = sg_size - 1u;

    const SpvId lidx = mod_.emit_load(t_u32, gl_compute_local_idx_);
    const SpvId s0 = ctx.decode_src32(insn.src[0], insn.fau_page);
    const SpvId raw_s1 = (insn.num_srcs >= 2u && insn.src[1] != 0xFFu)
                             ? ctx.decode_src32(insn.src[1], insn.fau_page)
                             : mod_.const_u32(0u);
    const uint32_t byte_idx = (lanes1 >= 4u && lanes1 <= 7u) ? (lanes1 - 4u) : (lanes1 & 3u);
    SpvId arg = raw_s1;
    if (byte_idx > 0u) {
        arg = mod_.emit_shift_right_logical(t_u32, arg, mod_.const_u32(byte_idx * 8u));
    }
    arg = mod_.emit_bitwise_and(t_u32, arg, mod_.const_u32(0xFFu));

    const SpvId sg_base = mod_.emit_bitwise_and(t_u32, lidx, mod_.const_u32(~sg_mask));
    const SpvId sg_off = mod_.emit_bitwise_and(t_u32, lidx, mod_.const_u32(sg_mask));

    SpvId src_off_u = mod_.const_u32(0u);
    SpvId oob = mod_.const_bool(false);
    switch (lane_op) {
        case 0u:
            src_off_u = mod_.emit_bitwise_and(t_u32, arg, mod_.const_u32(sg_mask));
            oob = mod_.emit_u_greater_than_equal(t_bool, arg, mod_.const_u32(sg_size));
            break;
        case 1u:
            src_off_u = mod_.emit_bitwise_xor(t_u32, sg_off,
                                              mod_.emit_bitwise_and(t_u32, arg, mod_.const_u32(sg_mask)));
            break;
        case 2u: {
            const SpvId sum = mod_.emit_i_add(t_u32, sg_off, arg);
            oob = mod_.emit_u_greater_than_equal(t_bool, sum, mod_.const_u32(sg_size));
            src_off_u = mod_.emit_select(t_u32, oob, sg_off, sum);
            break;
        }
        case 3u: {
            const SpvId diff_s = mod_.emit_i_sub(t_i32, mod_.emit_bitcast(t_i32, sg_off),
                                                 mod_.emit_bitcast(t_i32, arg));
            const SpvId neg = mod_.emit_s_less_than(t_bool, diff_s, mod_.const_i32(0));
            const SpvId diff_u = mod_.emit_bitcast(t_u32, diff_s);
            const SpvId ge = mod_.emit_u_greater_than_equal(t_bool, diff_u, mod_.const_u32(sg_size));
            oob = mod_.emit_logical_or(t_bool, neg, ge);
            src_off_u = mod_.emit_select(t_u32, oob, sg_off, diff_u);
            break;
        }
        case 4u:
            src_off_u = mod_.emit_bitwise_and(t_u32, mod_.emit_i_add(t_u32, sg_off, arg),
                                              mod_.const_u32(sg_mask));
            break;
        default:
            src_off_u = mod_.emit_bitwise_and(t_u32, arg, mod_.const_u32(sg_mask));
            break;
    }
    const SpvId src_lane = mod_.emit_i_add(t_u32, sg_base, src_off_u);
    mod_.emit_store(tmp_s0_var, s0);
    mod_.emit_store(tmp_src_var, src_lane);
    mod_.emit_store(tmp_oob_var, mod_.emit_select(t_u32, oob, mod_.const_u32(1u), mod_.const_u32(0u)));
    return !mod_.oom();
}

void VhSubgroupLower::emit_clper_lockstep_read_shared(SpvId use_arr1_bool, SpvId tmp_src_var,
                                                      SpvId tmp_oob_var, SpvId inactive_val,
                                                      SpvId out_res_var) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_bool = mod_.type_bool();
    const SpvId lidx = mod_.emit_load(t_u32, gl_compute_local_idx_);
    const SpvId src_lane_v = mod_.emit_load(t_u32, tmp_src_var);
    const SpvId in_wg = mod_.emit_u_less_than(t_bool, src_lane_v, mod_.const_u32(total_wg_threads_));
    const SpvId safe_src = mod_.emit_select(t_u32, in_wg, src_lane_v, lidx);
    const SpvId src_idxs[1] = {safe_src};
    const SpvId vp0 = mod_.emit_access_chain(t_ptr_wg_u32_, sg_shared_arr_, src_idxs);
    const SpvId vp1 = mod_.emit_access_chain(t_ptr_wg_u32_, sg_shared_arr1_, src_idxs);
    const SpvId ap0 = mod_.emit_access_chain(t_ptr_wg_u32_, sg_active_arr_, src_idxs);
    const SpvId ap1 = mod_.emit_access_chain(t_ptr_wg_u32_, sg_active_arr1_, src_idxs);
    const SpvId shuffled = mod_.emit_select(t_u32, use_arr1_bool,
                                            mod_.emit_load(t_u32, vp1),
                                            mod_.emit_load(t_u32, vp0));
    const SpvId peer_act = mod_.emit_select(t_u32, use_arr1_bool,
                                            mod_.emit_load(t_u32, ap1),
                                            mod_.emit_load(t_u32, ap0));
    const SpvId oob_v = mod_.emit_i_not_equal(t_bool, mod_.emit_load(t_u32, tmp_oob_var), mod_.const_u32(0u));
    const SpvId peer_ok = mod_.emit_i_not_equal(t_bool, peer_act, mod_.const_u32(0u));
    const SpvId valid = mod_.emit_logical_and(
        t_bool, mod_.emit_logical_and(t_bool, mod_.emit_logical_not(t_bool, oob_v), in_wg), peer_ok);
    mod_.emit_store(out_res_var, mod_.emit_select(t_u32, valid, shuffled, inactive_val));
}

uint32_t VhSubgroupLower::clper_inactive_const(const VhInsn &insn) noexcept {
    const uint8_t inactive_mode = static_cast<uint8_t>((insn.raw >> 22) & 0xFu);
    return clper_inactive_val(inactive_mode);
}

bool VhSubgroupLower::can_use_wg_emul(bool block_is_uniform, uint32_t sg_size) const noexcept {
    return block_is_uniform && !is_fragment_stage_ && sg_shared_arr_.valid() &&
           gl_compute_local_idx_.valid() && total_wg_threads_ > 0u &&
           total_wg_threads_ <= kMaxWgSubgroupThreads && sg_size <= 16u;
}

void VhSubgroupLower::emit_wg_barrier() {
    mod_.emit_control_barrier(mod_.const_u32(kSpvScopeWorkgroup),
                              mod_.const_u32(kSpvScopeWorkgroup),
                              mod_.const_u32(kSpvMemSemAcqRelWorkgroup));
}

SpvId VhSubgroupLower::load_subgroup_local_id() {
    return mod_.emit_load(mod_.type_int(32u, false), gl_subgroup_local_id_);
}

bool VhSubgroupLower::lower_insn(VhLowerCtx &ctx, const VhInsn &insn, bool block_is_uniform) {
    if (insn.opcode >= kVhTotalSpecs) return false;
    const VhLowerRule &rule = kVhLowerRules[insn.opcode];
    if (rule.op == VH_LOP_WMASK) return lower_wmask(ctx, insn, block_is_uniform);
    if (rule.op == VH_LOP_CLPER) return lower_clper(ctx, insn, block_is_uniform);
    return false;
}

bool VhSubgroupLower::lower_wmask(VhLowerCtx &ctx, const VhInsn &insn, bool block_is_uniform) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_bool = mod_.type_bool();
    const SpvTypeId t_v4u32 = mod_.type_vector(t_u32, 4u);
    const SpvId scope_sg = mod_.const_u32(static_cast<uint32_t>(spv::Scope::Subgroup));

    SpvId pred_b{0u};
    if (insn.num_srcs >= 1u && insn.src[0] != 0xFFu) {
        const SpvId pred_u = ctx.decode_src32(insn.src[0], insn.fau_page);
        pred_b = mod_.emit_i_not_equal(t_bool, pred_u, mod_.const_u32(0u));
    } else {
        pred_b = mod_.const_bool(true);
    }

    const uint8_t sg_enc = static_cast<uint8_t>((insn.raw >> 36) & 0xFu);
    const uint32_t sg_size = 2u << (sg_enc & 3u);
    const bool is_const_true = (insn.num_srcs == 0u || insn.src[0] == 0xFFu || insn.src[0] == 0xC1u);
    if (const char *de = std::getenv("PANTHOR_EXEC_DEBUG"); de && std::atoi(de) >= 2) {
        std::fprintf(stderr, "[vh_subgroup] WMASK sg=%u const_true=%d uniform=%d wg_emul=%d total_wg=%u\n",
                     sg_size, (int)is_const_true, (int)block_is_uniform,
                     (int)can_use_wg_emul(block_is_uniform, sg_size), total_wg_threads_);
    }
    SpvId ballot{0u};

    if (!is_fragment_stage_ && total_wg_threads_ == 1u) {
        ballot = is_const_true
                     ? mod_.const_u32(1u)
                     : mod_.emit_select(t_u32, pred_b, mod_.const_u32(1u), mod_.const_u32(0u));
    } else if (!is_fragment_stage_ && gl_compute_local_idx_.valid() && total_wg_threads_ > 0u && is_const_true) {
        /* Emulate Valhall's architectural 16-lane linear LocalInvocationIndex warp mask so
         * non-power-of-two LocalSize workgroups match Mali hardware on 4/8-wide host subgroups. */
        const SpvId lidx = mod_.emit_load(t_u32, gl_compute_local_idx_);
        const SpvId warp_base = mod_.emit_bitwise_and(t_u32, lidx, mod_.const_u32(~(sg_size - 1u)));
        const SpvId rem = mod_.emit_i_sub(t_u32, mod_.const_u32(total_wg_threads_), warp_base);
        const SpvId less = mod_.emit_u_less_than(t_bool, rem, mod_.const_u32(sg_size));
        const SpvId active_lanes = mod_.emit_select(t_u32, less, rem, mod_.const_u32(sg_size));
        if (sg_size >= 32u) {
            const SpvId is_full = mod_.emit_u_greater_than_equal(t_bool, active_lanes, mod_.const_u32(32u));
            const SpvId partial = mod_.emit_i_sub(
                t_u32, mod_.emit_shift_left_logical(t_u32, mod_.const_u32(1u), active_lanes), mod_.const_u32(1u));
            ballot = mod_.emit_select(t_u32, is_full, mod_.const_u32(0xFFFFFFFFu), partial);
        } else {
            ballot = mod_.emit_i_sub(
                t_u32, mod_.emit_shift_left_logical(t_u32, mod_.const_u32(1u), active_lanes), mod_.const_u32(1u));
        }
    } else if (can_use_wg_emul(block_is_uniform, sg_size)) {
        /* Uniform-block dynamic predicate ballot over Valhall's 16-lane LocalInvocationIndex warps. */
        const SpvId lidx = mod_.emit_load(t_u32, gl_compute_local_idx_);
        const SpvId pred_u = mod_.emit_select(t_u32, pred_b, mod_.const_u32(1u), mod_.const_u32(0u));
        const SpvId self_idxs[1] = {lidx};
        const SpvId self_ptr = mod_.emit_access_chain(t_ptr_wg_u32_, sg_shared_arr_, self_idxs);
        mod_.emit_store(self_ptr, pred_u);
        emit_wg_barrier();

        const SpvId sg_base = mod_.emit_bitwise_and(t_u32, lidx, mod_.const_u32(~(sg_size - 1u)));
        const SpvId c_total = mod_.const_u32(total_wg_threads_);
        const SpvId c_zero = mod_.const_u32(0u);
        ballot = c_zero;
        for (uint32_t k = 0u; k < sg_size; ++k) {
            const SpvId peer_idx = (k == 0u) ? sg_base : mod_.emit_i_add(t_u32, sg_base, mod_.const_u32(k));
            const SpvId in_wg = mod_.emit_u_less_than(t_bool, peer_idx, c_total);
            const SpvId safe_idx = mod_.emit_select(t_u32, in_wg, peer_idx, lidx);
            const SpvId peer_idxs[1] = {safe_idx};
            const SpvId peer_ptr = mod_.emit_access_chain(t_ptr_wg_u32_, sg_shared_arr_, peer_idxs);
            const SpvId peer_bit = mod_.emit_select(t_u32, in_wg, mod_.emit_load(t_u32, peer_ptr), c_zero);
            const SpvId shifted = (k == 0u) ? peer_bit : mod_.emit_shift_left_logical(t_u32, peer_bit, mod_.const_u32(k));
            ballot = (k == 0u) ? shifted : mod_.emit_bitwise_or(t_u32, ballot, shifted);
        }
        emit_wg_barrier();
    } else {
        const SpvId ballot_v4 = mod_.emit_group_non_uniform_ballot(t_v4u32, scope_sg, pred_b);
        const uint32_t idx0[1] = {0u};
        ballot = mod_.emit_composite_extract(t_u32, ballot_v4, idx0);
        if (sg_size < 32u) {
            const SpvId lid = load_subgroup_local_id();
            const SpvId sg_base = mod_.emit_bitwise_and(t_u32, lid, mod_.const_u32(~(sg_size - 1u)));
            const SpvId shifted = mod_.emit_shift_right_logical(t_u32, ballot, sg_base);
            ballot = mod_.emit_bitwise_and(t_u32, shifted, mod_.const_u32((1u << sg_size) - 1u));
            if (is_fragment_stage_) {
                /* In SPIR-V, OpGroupNonUniformBallot excludes helper invocations, so a helper-only
                 * iteration in a fragment waterfall loop sees ballot == 0. On Valhall hardware,
                 * executing helper invocations still see their own bit in WMASK. */
                const SpvId is_zero = mod_.emit_i_equal(t_bool, ballot, mod_.const_u32(0u));
                const SpvId self_bit = mod_.emit_shift_left_logical(
                    t_u32, mod_.const_u32(1u), mod_.emit_bitwise_and(t_u32, lid, mod_.const_u32(sg_size - 1u)));
                const SpvId fallback_bit = mod_.emit_select(t_u32, pred_b, self_bit, mod_.const_u32(0u));
                ballot = mod_.emit_select(t_u32, is_zero, fallback_bit, ballot);
            }
        }
    }

    const uint8_t dst_reg = (insn.dst < 64u)
                                ? insn.dst
                                : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    if (dst_reg < 64u) {
        ctx.regs().write_gpr32(dst_reg, ballot);
    }
    return !mod_.oom();
}

bool VhSubgroupLower::lower_clper(VhLowerCtx &ctx, const VhInsn &insn, bool block_is_uniform) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    const SpvTypeId t_bool = mod_.type_bool();
    const SpvTypeId t_v4u32 = mod_.type_vector(t_u32, 4u);
    const SpvId scope_sg = mod_.const_u32(static_cast<uint32_t>(spv::Scope::Subgroup));

    const uint8_t dst_reg = (insn.dst < 64u)
                                ? insn.dst
                                : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint8_t inactive_mode = static_cast<uint8_t>((insn.raw >> 22) & 0xFu);
    const uint8_t lanes1 = static_cast<uint8_t>((insn.raw >> 26) & 0xFu);
    const uint8_t lane_op = static_cast<uint8_t>((insn.raw >> 32) & 0xFu);
    const uint8_t sg_enc = static_cast<uint8_t>((insn.raw >> 36) & 0xFu);
    const uint32_t sg_size = 2u << (sg_enc & 3u);
    const uint32_t sg_mask = sg_size - 1u;

    const SpvId s0 = ctx.decode_src32(insn.src[0], insn.fau_page);
    const SpvId raw_s1 = (insn.num_srcs >= 2u && insn.src[1] != 0xFFu)
                             ? ctx.decode_src32(insn.src[1], insn.fau_page)
                             : mod_.const_u32(0u);
    const uint32_t byte_idx = (lanes1 >= 4u && lanes1 <= 7u) ? (lanes1 - 4u) : (lanes1 & 3u);
    SpvId arg = raw_s1;
    if (byte_idx > 0u) {
        arg = mod_.emit_shift_right_logical(t_u32, arg, mod_.const_u32(byte_idx * 8u));
    }
    arg = mod_.emit_bitwise_and(t_u32, arg, mod_.const_u32(0xFFu));

    const bool use_wg_emul = can_use_wg_emul(block_is_uniform, sg_size);
    if (const char *de = std::getenv("PANTHOR_EXEC_DEBUG"); de && std::atoi(de) >= 2) {
        std::fprintf(stderr, "[vh_subgroup] CLPER sg=%u op=%u uniform=%d wg_emul=%d total_wg=%u arr=%u lidx=%u\n",
                     sg_size, lane_op, (int)block_is_uniform, (int)use_wg_emul, total_wg_threads_,
                     (unsigned)sg_shared_arr_.valid(), (unsigned)gl_compute_local_idx_.valid());
    }
    const bool single_thread_wg = (!is_fragment_stage_ && total_wg_threads_ == 1u);
    const SpvId lid = single_thread_wg
                          ? mod_.const_u32(0u)
                          : (use_wg_emul ? mod_.emit_load(t_u32, gl_compute_local_idx_) : load_subgroup_local_id());
    const SpvId sg_base = mod_.emit_bitwise_and(t_u32, lid, mod_.const_u32(~sg_mask));
    const SpvId sg_off = mod_.emit_bitwise_and(t_u32, lid, mod_.const_u32(sg_mask));

    SpvId src_off_u = mod_.const_u32(0u);
    SpvId oob = mod_.const_bool(false);
    switch (lane_op) {
        case 0u: {
            src_off_u = mod_.emit_bitwise_and(t_u32, arg, mod_.const_u32(sg_mask));
            oob = mod_.emit_u_greater_than_equal(t_bool, arg, mod_.const_u32(sg_size));
            break;
        }
        case 1u: {
            const SpvId masked = mod_.emit_bitwise_and(t_u32, arg, mod_.const_u32(sg_mask));
            src_off_u = mod_.emit_bitwise_xor(t_u32, sg_off, masked);
            break;
        }
        case 2u: {
            const SpvId sum = mod_.emit_i_add(t_u32, sg_off, arg);
            oob = mod_.emit_u_greater_than_equal(t_bool, sum, mod_.const_u32(sg_size));
            src_off_u = mod_.emit_select(t_u32, oob, sg_off, sum);
            break;
        }
        case 3u: {
            const SpvId diff_s = mod_.emit_i_sub(t_i32, mod_.emit_bitcast(t_i32, sg_off),
                                                 mod_.emit_bitcast(t_i32, arg));
            const SpvId neg = mod_.emit_s_less_than(t_bool, diff_s, mod_.const_i32(0));
            const SpvId diff_u = mod_.emit_bitcast(t_u32, diff_s);
            const SpvId ge = mod_.emit_u_greater_than_equal(t_bool, diff_u, mod_.const_u32(sg_size));
            oob = mod_.emit_logical_or(t_bool, neg, ge);
            src_off_u = mod_.emit_select(t_u32, oob, sg_off, diff_u);
            break;
        }
        case 4u: {
            const SpvId sum = mod_.emit_i_add(t_u32, sg_off, arg);
            src_off_u = mod_.emit_bitwise_and(t_u32, sum, mod_.const_u32(sg_mask));
            break;
        }
        default: {
            src_off_u = mod_.emit_bitwise_and(t_u32, arg, mod_.const_u32(sg_mask));
            break;
        }
    }

    const SpvId src_lane = mod_.emit_i_add(t_u32, sg_base, src_off_u);
    const SpvId inactive_c = mod_.const_u32(clper_inactive_val(inactive_mode));
    SpvId out_v{0u};

    if (single_thread_wg) {
        const SpvId is_lane0 = mod_.emit_i_equal(t_bool, src_lane, mod_.const_u32(0u));
        const SpvId valid = mod_.emit_logical_and(t_bool, mod_.emit_logical_not(t_bool, oob), is_lane0);
        out_v = mod_.emit_select(t_u32, valid, s0, inactive_c);
    } else if (use_wg_emul) {
        const SpvId in_wg = mod_.emit_u_less_than(t_bool, src_lane, mod_.const_u32(total_wg_threads_));
        const SpvId valid = mod_.emit_logical_and(t_bool, mod_.emit_logical_not(t_bool, oob), in_wg);
        const SpvId self_idxs[1] = {lid};
        const SpvId self_ptr = mod_.emit_access_chain(t_ptr_wg_u32_, sg_shared_arr_, self_idxs);
        mod_.emit_store(self_ptr, s0);
        emit_wg_barrier();

        const SpvId safe_src = mod_.emit_select(t_u32, valid, src_lane, lid);
        const SpvId src_idxs[1] = {safe_src};
        const SpvId src_ptr = mod_.emit_access_chain(t_ptr_wg_u32_, sg_shared_arr_, src_idxs);
        const SpvId shuffled = mod_.emit_load(t_u32, src_ptr);
        emit_wg_barrier();

        out_v = mod_.emit_select(t_u32, valid, shuffled, inactive_c);
    } else if (is_fragment_stage_ && sg_size == 4u) {
        // Use QuadSwap / QuadBroadcast for 2x2 fragment quads so helper invocations
        // participate in quad-scope derivatives (dFdx/dFdy) without returning 0.
        SpvId shuffled{0u};
        if (lane_op == 1u) {
            const SpvId masked = mod_.emit_bitwise_and(t_u32, arg, mod_.const_u32(sg_mask));
            const SpvId q_h = mod_.emit_group_non_uniform_quad_swap(
                t_u32, scope_sg, s0, mod_.const_u32(0u));
            const SpvId q_v = mod_.emit_group_non_uniform_quad_swap(
                t_u32, scope_sg, s0, mod_.const_u32(1u));
            const SpvId q_d = mod_.emit_group_non_uniform_quad_swap(
                t_u32, scope_sg, s0, mod_.const_u32(2u));
            shuffled = mod_.emit_select(t_u32, mod_.emit_i_equal(t_bool, masked, mod_.const_u32(1u)), q_h, s0);
            shuffled = mod_.emit_select(t_u32, mod_.emit_i_equal(t_bool, masked, mod_.const_u32(2u)), q_v, shuffled);
            shuffled = mod_.emit_select(t_u32, mod_.emit_i_equal(t_bool, masked, mod_.const_u32(3u)), q_d, shuffled);
        } else {
            SpvId qb[4];
            for (uint32_t k = 0u; k < 4u; ++k) {
                qb[k] = mod_.emit_group_non_uniform_quad_broadcast(
                    t_u32, scope_sg, s0, mod_.const_u32(k));
            }
            shuffled = qb[0];
            for (uint32_t k = 1u; k < 4u; ++k) {
                shuffled = mod_.emit_select(
                    t_u32, mod_.emit_i_equal(t_bool, src_off_u, mod_.const_u32(k)), qb[k], shuffled);
            }
        }
        out_v = mod_.emit_select(t_u32, mod_.emit_logical_not(t_bool, oob), shuffled, inactive_c);
    } else {
        const SpvId shuffled = mod_.emit_group_non_uniform_shuffle(t_u32, scope_sg, s0, src_lane);

        SpvId valid = mod_.emit_logical_not(t_bool, oob);
        const SpvId active_v4 = mod_.emit_group_non_uniform_ballot(t_v4u32, scope_sg, mod_.const_bool(true));
        const uint32_t idx0[1] = {0u};
        SpvId active_mask = mod_.emit_composite_extract(t_u32, active_v4, idx0);
        if (is_fragment_stage_) {
            const SpvId self_bit = mod_.emit_shift_left_logical(
                t_u32, mod_.const_u32(1u), mod_.emit_bitwise_and(t_u32, lid, mod_.const_u32(31u)));
            active_mask = mod_.emit_bitwise_or(t_u32, active_mask, self_bit);
        }
        const SpvId lane_bit = mod_.emit_shift_left_logical(t_u32, mod_.const_u32(1u),
                                                            mod_.emit_bitwise_and(t_u32, src_lane, mod_.const_u32(31u)));
        const SpvId lane_active = mod_.emit_i_not_equal(t_bool,
                                                        mod_.emit_bitwise_and(t_u32, active_mask, lane_bit),
                                                        mod_.const_u32(0u));
        valid = mod_.emit_logical_and(t_bool, valid, lane_active);
        out_v = mod_.emit_select(t_u32, valid, shuffled, inactive_c);
    }

    if (dst_reg < 64u) {
        ctx.regs().write_gpr32(dst_reg, out_v);
    }
    return !mod_.oom();
}

}  // namespace v2s
