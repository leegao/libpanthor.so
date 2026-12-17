#include "lower/vh_subgroup_lower.h"

#include "valhall_spirv_lower_gen.h"

#include <array>

namespace v2s {

namespace {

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
}

SpvId VhSubgroupLower::load_subgroup_local_id() {
    return mod_.emit_load(mod_.type_int(32u, false), gl_subgroup_local_id_);
}

bool VhSubgroupLower::lower_insn(VhLowerCtx &ctx, const VhInsn &insn) {
    if (insn.opcode >= kVhTotalSpecs) return false;
    const VhLowerRule &rule = kVhLowerRules[insn.opcode];
    if (rule.op == VH_LOP_WMASK) return lower_wmask(ctx, insn);
    if (rule.op == VH_LOP_CLPER) return lower_clper(ctx, insn);
    return false;
}

bool VhSubgroupLower::lower_wmask(VhLowerCtx &ctx, const VhInsn &insn) {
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

    const SpvId ballot_v4 = mod_.emit_group_non_uniform_ballot(t_v4u32, scope_sg, pred_b);
    const uint32_t idx0[1] = {0u};
    SpvId ballot = mod_.emit_composite_extract(t_u32, ballot_v4, idx0);

    const uint8_t sg_enc = static_cast<uint8_t>((insn.raw >> 36) & 0xFu);
    const uint32_t sg_size = 2u << (sg_enc & 3u);
    const bool is_const_true = (insn.num_srcs == 0u || insn.src[0] == 0xFFu || insn.src[0] == 0xC1u);
    if (!is_fragment_stage_ && gl_compute_local_idx_.valid() && total_wg_threads_ > 0u && is_const_true) {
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
    } else if (sg_size < 32u) {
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

    const uint8_t dst_reg = (insn.dst < 64u)
                                ? insn.dst
                                : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    if (dst_reg < 64u) {
        ctx.regs().write_gpr32(dst_reg, ballot);
    }
    return !mod_.oom();
}

bool VhSubgroupLower::lower_clper(VhLowerCtx &ctx, const VhInsn &insn) {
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

    const SpvId lid = load_subgroup_local_id();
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
    const SpvId shuffled = mod_.emit_group_non_uniform_shuffle(t_u32, scope_sg, s0, src_lane);

    // In Fragment stage, 2x2 quad CLPER (sg_size == 4) is used for screen-space derivatives
    // (dFdx/dFdy) where helper invocations must remain readable. OpGroupNonUniformBallot excludes
    // helper invocations in SPIR-V, so only mask by ballot outside Fragment 2x2 quad shuffles.
    SpvId valid = mod_.emit_logical_not(t_bool, oob);
    if (!(is_fragment_stage_ && sg_size == 4u)) {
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
    }
    const SpvId inactive_c = mod_.const_u32(clper_inactive_val(inactive_mode));
    const SpvId out_v = mod_.emit_select(t_u32, valid, shuffled, inactive_c);

    if (dst_reg < 64u) {
        ctx.regs().write_gpr32(dst_reg, out_v);
    }
    return !mod_.oom();
}

}  // namespace v2s
