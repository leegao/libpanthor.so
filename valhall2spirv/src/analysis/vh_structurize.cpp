#include "analysis/vh_structurize.h"

#include "ir/spv_validate.h"
#include "lower/vh_combinators.h"
#include "lower/vh_gfx_lower.h"
#include "lower/vh_rt_geom_lower.h"
#include "lower/vh_mem_lower.h"
#include "lower/vh_subgroup_lower.h"
#include "lower/vh_tex_lower.h"
#include "valhall_spirv_lower_gen.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

enum class EpilogueMode : uint8_t {
    ComputeProbe = 0,
    BareReturn = 1,
    VertexExit = 2,
    FragmentPrepareBlend = 3,
    FragmentExit = 4,
    BlendExit = 5,
};

enum class PreloadMode : uint8_t {
    Compute = 0,
    Vertex = 1,
    Fragment = 2,
    BlendChained = 3,
};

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
 * registered lowering entry (ALU32/ALU64/MEM/ATOMIC/SYNC/SUBGROUP/TEX/GFX/NOP).
 * Returns ErrUnsupportedOp on any unimplemented opcode so callers fall back cleanly.
 */
VhCfgStatus validate_supported_ops(const VhCfg &cfg, VhShaderStage stage, bool strict_compute_gfx, bool allow_mem_ops, VhCfgDiag *out_diag) {
    for (const auto &bb : cfg.blocks) {
        const uint32_t body_end = bb.term_is_branch_insn ? (bb.end_pc - 1u) : bb.end_pc;
        for (uint32_t pc = bb.start_pc; pc < body_end; ++pc) {
            const VhInsn &insn = cfg.insns[pc];
            if (insn.opcode >= kVhTotalSpecs) {
                set_diag(out_diag, pc, insn.opcode, "invalid decoded opcode");
                return VhCfgStatus::ErrIllegalEncoding;
            }
            const VhLowerRule &rule = kVhLowerRules[insn.opcode];
            if (rule.op == VH_LOP_KABOOM) {
                const char *strict_env = std::getenv("PANTHOR_STRICT_EMU");
                if (strict_env && strict_env[0] == '1') {
                    std::fprintf(stderr,
                                 "[EMU_FAIL_LOUD] [VALHALL_KABOOM] shader contains KABOOM trap at PC %u\n",
                                 pc);
                    set_diag(out_diag, pc, insn.opcode, "KABOOM trap instruction rejected in PANTHOR_STRICT_EMU=1");
                    return VhCfgStatus::ErrUnsupportedOp;
                }
                continue;
            }
            if (rule.op == VH_LOP_NOP || rule.op == VH_LOP_CF_NOOP || rule.op == VH_LOP_JUMP) {
                continue;
            }
            const bool is_compute_bda_tex_cvt =
                allow_mem_ops &&
                ((rule.dispatch == VH_LDISP_TEX &&
                  (rule.op == VH_LOP_TEX_FETCH || rule.op == VH_LOP_TEX_SINGLE || rule.op == VH_LOP_TEX_OTHER)) ||
                 (rule.dispatch == VH_LDISP_MEM &&
                  (rule.op == VH_LOP_LEA_TEX || rule.op == VH_LOP_LD_TEX ||
                   rule.op == VH_LOP_LEA_ATTR || rule.op == VH_LOP_LD_ATTR ||
                   rule.op == VH_LOP_ST_CVT || rule.op == VH_LOP_LD_CVT)));
            if (stage == VhShaderStage::Compute && strict_compute_gfx && !is_compute_bda_tex_cvt &&
                (vh_is_supported_gfx(insn) || vh_is_supported_tex(insn))) {
                char buf[128];
                std::snprintf(buf, sizeof(buf),
                              "gfx/attribute opcode '%s.%s' (id=%u) unsupported in compute stage at PC %u",
                              kVhOpMeta[insn.opcode].name, kVhOpMeta[insn.opcode].variant,
                              static_cast<unsigned>(insn.opcode), pc);
                set_diag(out_diag, pc, insn.opcode, buf);
                return VhCfgStatus::ErrUnsupportedOp;
            }
            if (!allow_mem_ops && vh_is_supported_mem_atomic_sync(insn)) {
                char buf[160];
                std::snprintf(buf, sizeof(buf),
                              "memory/atomic/sync opcode '%s.%s' (id=%u) requires ComputeRuntime or graphics ABI at PC %u",
                              kVhOpMeta[insn.opcode].name, kVhOpMeta[insn.opcode].variant,
                              static_cast<unsigned>(insn.opcode), pc);
                set_diag(out_diag, pc, insn.opcode, buf);
                return VhCfgStatus::ErrUnsupportedOp;
            }
            if (valhall_spirv_lower_table[insn.opcode] == nullptr &&
                !vh_is_supported_subgroup(insn) &&
                !vh_is_supported_tex(insn) &&
                !vh_is_supported_gfx(insn) &&
                !vh_is_supported_mem_atomic_sync(insn) &&
                !vh_is_supported_rt_geom(insn)) {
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

void merge_mem_scan(VhMemScanResult &dst, const VhMemScanResult &src) noexcept {
    dst.uses_bda = dst.uses_bda || src.uses_bda;
    dst.uses_bda_store = dst.uses_bda_store || src.uses_bda_store;
    dst.uses_wls = dst.uses_wls || src.uses_wls;
    dst.uses_tls = dst.uses_tls || src.uses_tls;
    dst.uses_barrier = dst.uses_barrier || src.uses_barrier;
    dst.uses_atomics_i64 = dst.uses_atomics_i64 || src.uses_atomics_i64;
    dst.uses_subword_bda_store = dst.uses_subword_bda_store || src.uses_subword_bda_store;
    dst.uses_bda_tex = dst.uses_bda_tex || src.uses_bda_tex;
    dst.uses_bda_tex_single = dst.uses_bda_tex_single || src.uses_bda_tex_single;
    dst.uses_bda_tex_samp = dst.uses_bda_tex_samp || src.uses_bda_tex_samp;
    dst.uses_tex_dir_lookup = dst.uses_tex_dir_lookup || src.uses_tex_dir_lookup;
    dst.uses_ld_tex_unpack = dst.uses_ld_tex_unpack || src.uses_ld_tex_unpack;
    dst.uses_st_cvt = dst.uses_st_cvt || src.uses_st_cvt;
    dst.uses_srt_dir_ea = dst.uses_srt_dir_ea || src.uses_srt_dir_ea;
    dst.used_ssbo_mask |= src.used_ssbo_mask;
    dst.insn_count += src.insn_count;
    dst.bda_op_count += src.bda_op_count;
}

void merge_subgroup_scan(VhSubgroupScanResult &dst, const VhSubgroupScanResult &src) noexcept {
    dst.uses_subgroup = dst.uses_subgroup || src.uses_subgroup;
    dst.uses_ballot = dst.uses_ballot || src.uses_ballot;
    dst.uses_shuffle = dst.uses_shuffle || src.uses_shuffle;
}

void merge_tex_scan(VhTexScanResult &dst, const VhTexScanResult &src) noexcept {
    dst.has_tex_ops = dst.has_tex_ops || src.has_tex_ops;
    dst.uses_tex = dst.uses_tex || src.uses_tex;
    dst.uses_sampler = dst.uses_sampler || src.uses_sampler;
    dst.uses_storage_img = dst.uses_storage_img || src.uses_storage_img;
    dst.dim_mask |= src.dim_mask;
    dst.storage_img_mask |= src.storage_img_mask;
    dst.var_tex_loc_mask |= src.var_tex_loc_mask;
}

/**
 * If all exit blocks of `loop` are single-target Fallthrough/UncondBranch stubs
 * converging to the same post-loop block, returns that common target block.
 * Otherwise returns UINT32_MAX.
 */
static uint32_t find_common_multi_exit_target(const VhCfg &cfg, const VhNaturalLoop &loop) {
    if (loop.exits.size() <= 1u) return UINT32_MAX;
    uint32_t common = UINT32_MAX;
    for (uint32_t eb : loop.exits) {
        if (eb >= cfg.blocks.size()) return UINT32_MAX;
        const auto &ebb = cfg.blocks[eb];
        if (ebb.term_kind != VhTermKind::Fallthrough &&
            ebb.term_kind != VhTermKind::UncondBranch) {
            return UINT32_MAX;
        }
        if (ebb.num_succs < 1u) return UINT32_MAX;
        const uint32_t tgt = ebb.succ[0];
        if (tgt == eb) return UINT32_MAX;
        if (common == UINT32_MAX) {
            common = tgt;
        } else if (common != tgt) {
            return UINT32_MAX;
        }
    }
    return common;
}

static bool is_tiny_loop_tail(const VhCfg &cfg,
                              const VhDomInfo &dom,
                              uint32_t curr,
                              int32_t active_loop) {
    if (active_loop < 0 || curr >= cfg.blocks.size()) return false;
    const uint32_t l_idx = static_cast<uint32_t>(active_loop);
    if (!dom.in_loop(curr, l_idx)) return false;
    const auto &L = dom.loops[l_idx];
    if (curr == L.header) return false;
    const auto &bb = cfg.blocks[curr];
    if (bb.end_pc <= bb.start_pc || (bb.end_pc - bb.start_pc) > 8u) return false;
    for (uint8_t s = 0u; s < bb.num_succs; ++s) {
        const uint32_t sb = bb.succ[s];
        if (sb == L.header || !dom.in_loop(sb, l_idx)) continue;
        const auto &sbb = cfg.blocks[sb];
        if ((sbb.term_kind != VhTermKind::Fallthrough &&
             sbb.term_kind != VhTermKind::UncondBranch) ||
            (sbb.end_pc - sbb.start_pc) > 4u || sbb.num_succs < 1u) {
            return false;
        }
        const uint32_t s2 = sbb.succ[0];
        if (s2 != L.header && dom.in_loop(s2, l_idx)) return false;
    }
    return true;
}

/**
 * Dry-run structural checker verifying that the reducible fast path can emit
 * `cfg` with 0 block duplication, single-exit natural loops (or multi-exit
 * loops whose exit stubs converge to a single common block), single-level
 * break/continue, and strictly nested OpSelectionMerge/OpLoopMerge regions.
 */
class ReducibleDryRun {
public:
    ReducibleDryRun(const VhCfg &cfg, const VhDomInfo &dom)
        : cfg_(cfg), dom_(dom), visited_(cfg.blocks.size(), 0u) {
        for (uint32_t i = 0u; i < dom_.loops.size(); ++i) {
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
            if (loop.latches.size() != 1u) return false;
            if (loop.exits.size() > 1u &&
                find_common_multi_exit_target(cfg_, loop) == UINT32_MAX) {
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
                    return true;
                }
                if (!dom_.in_loop(curr, static_cast<uint32_t>(active_loop))) {
                    for (uint32_t eb : L.exits) {
                        if (curr == eb) return true;
                    }
                    return false;
                }
            }

            const int32_t new_loop = loop_for_header(curr);
            if (new_loop >= 0 && new_loop != active_loop) {
                const auto &L = dom_.loops[static_cast<uint32_t>(new_loop)];
                const bool is_multi_exit = (L.exits.size() > 1u);
                const uint32_t exit_blk = is_multi_exit
                                              ? find_common_multi_exit_target(cfg_, L)
                                              : (L.exits.empty() ? UINT32_MAX : L.exits[0]);
                if (!walk_loop_header(curr, exit_blk, new_loop, depth + 1u)) {
                    return false;
                }
                if (is_multi_exit) {
                    for (uint32_t eb : L.exits) {
                        if (visited_[eb]) return false;
                        visited_[eb] = 1u;
                    }
                }
                curr = exit_blk;
                continue;
            }

            if (visited_[curr]) {
                if (is_tiny_loop_tail(cfg_, dom_, curr, active_loop)) {
                    return true;
                }
                return false;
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

            const uint32_t t = bb.succ[0];
            const uint32_t f = bb.succ[1];
            uint32_t merge = (dom_.ipdom[curr] >= 0 &&
                              static_cast<uint32_t>(dom_.ipdom[curr]) < dom_.num_blocks)
                                 ? static_cast<uint32_t>(dom_.ipdom[curr])
                                 : UINT32_MAX;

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
                    EpilogueMode epilogue_mode,
                    SpvId out_buf,
                    SpvTypeId t_ptr_ssbo_u32,
                    VhMemLower *mem_lower,
                    VhSubgroupLower *subgroup_lower,
                    VhTexLower *tex_lower,
                    VhGfxLower *gfx_lower,
                    VhCfgTranslateStats &stats)
        : mod_(mod),
          cfg_(cfg),
          dom_(dom),
          live_(live),
          regs_(regs),
          ctx_(mod, regs, opts.gpu_arch),
          opts_(opts),
          epilogue_mode_(epilogue_mode),
          out_buf_(out_buf),
          t_ptr_ssbo_u32_(t_ptr_ssbo_u32),
          mem_lower_(mem_lower),
          subgroup_lower_(subgroup_lower),
          tex_lower_(tex_lower),
          gfx_lower_(gfx_lower),
          stats_(stats) {
        for (uint32_t i = 0u; i < dom_.loops.size(); ++i) {
            if (header_to_loop_.find(dom_.loops[i].header) == header_to_loop_.end()) {
                header_to_loop_[dom_.loops[i].header] = i;
            }
        }
    }

    /** Emits stage-appropriate shader exit / epilogue and OpReturn. */
    void emit_epilogue_and_return(bool /*from_cross_vars_only*/) {
        switch (epilogue_mode_) {
            case EpilogueMode::ComputeProbe: {
                if (out_buf_.valid()) {
                    const SpvId c0 = mod_.const_u32(0u);
                    uint64_t om = opts_.output_reg_mask;
                    uint32_t out_slot = 0u;
                    while (om != 0ULL) {
                        const uint32_t r = static_cast<uint32_t>(__builtin_ctzll(om));
                        om &= (om - 1ULL);
                        const SpvId val = regs_.read_gpr32(static_cast<uint8_t>(r));
                        const SpvId idxs[2] = {c0, mod_.const_u32(out_slot++)};
                        const SpvId ptr = mod_.emit_access_chain(t_ptr_ssbo_u32_, out_buf_, idxs);
                        mod_.emit_store(ptr, val);
                    }
                }
                mod_.emit_return();
                return;
            }
            case EpilogueMode::VertexExit: {
                if (gfx_lower_) {
                    gfx_lower_->emit_vertex_vary_flush();
                    gfx_lower_->emit_vertex_exit(regs_.read_gpr32(0u), regs_.read_gpr32(1u),
                                                 regs_.read_gpr32(2u), regs_.read_gpr32(3u));
                }
                mod_.emit_return();
                return;
            }
            case EpilogueMode::FragmentPrepareBlend: {
                if (gfx_lower_) {
                    (void)gfx_lower_->prepare_blend_epilogue_inputs(
                        regs_.read_gpr32(0u), regs_.read_gpr32(1u),
                        regs_.read_gpr32(2u), regs_.read_gpr32(3u));
                }
                mod_.emit_return();
                return;
            }
            case EpilogueMode::FragmentExit: {
                if (gfx_lower_) {
                    gfx_lower_->emit_fragment_exit(regs_.read_gpr32(0u), regs_.read_gpr32(1u),
                                                   regs_.read_gpr32(2u), regs_.read_gpr32(3u),
                                                   false);
                }
                mod_.emit_return();
                return;
            }
            case EpilogueMode::BlendExit: {
                if (gfx_lower_) {
                    gfx_lower_->emit_fragment_exit(regs_.read_gpr32(0u), regs_.read_gpr32(1u),
                                                   regs_.read_gpr32(2u), regs_.read_gpr32(3u),
                                                   true);
                }
                mod_.emit_return();
                return;
            }
            case EpilogueMode::BareReturn:
            default:
                mod_.emit_return();
                return;
        }
    }

    /** Lowers all non-branch instructions of basic block `bb_idx`. */
    bool lower_block_body(uint32_t bb_idx) {
        const auto &bb = cfg_.blocks[bb_idx];
        regs_.begin_block(bb_idx);
        if (mem_lower_) mem_lower_->begin_block();
        const uint32_t body_end = bb.term_is_branch_insn ? (bb.end_pc - 1u) : bb.end_pc;
        for (uint32_t pc = bb.start_pc; pc < body_end; ++pc) {
            regs_.set_cur_pc_bytes(pc * 8u);
            if (opts_.debug_symbols) {
                mod_.debug_valhall_pc(pc);
            }
            const VhInsn &insn = cfg_.insns[pc];
            const VhLowerRule &rule = kVhLowerRules[insn.opcode];
            if (rule.op == VH_LOP_NOP || rule.op == VH_LOP_KABOOM || rule.op == VH_LOP_CF_NOOP || rule.op == VH_LOP_JUMP) {
                continue;
            }
            if (vh_is_supported_subgroup(insn)) {
                const bool block_is_uniform =
                    (bb_idx < dom_.num_blocks) &&
                    dom_.post_dominates(bb_idx, 0u) &&
                    (bb_idx < dom_.block_loop.size() && dom_.block_loop[bb_idx] < 0);
                if (!subgroup_lower_ || !subgroup_lower_->lower_insn(ctx_, insn, block_is_uniform)) {
                    std::fprintf(stderr, "[vh_cfg] fail=subgroup pc=0x%x op=0x%x raw=0x%016llx\n",
                                 pc, (unsigned)rule.op, (unsigned long long)insn.raw);
                    return false;
                }
                invalidate_dest_regs(insn);
                continue;
            }
            if (mem_lower_ && mem_lower_->uses_bda() &&
                ((mem_lower_->allow_bda_tex() &&
                  ((rule.dispatch == VH_LDISP_TEX &&
                    (rule.op == VH_LOP_TEX_FETCH || rule.op == VH_LOP_TEX_SINGLE || rule.op == VH_LOP_TEX_OTHER)) ||
                   (rule.dispatch == VH_LDISP_MEM &&
                    (rule.op == VH_LOP_LEA_TEX || rule.op == VH_LOP_LD_TEX)))) ||
                 (mem_lower_->allow_bda_attr() && rule.dispatch == VH_LDISP_MEM &&
                  (rule.op == VH_LOP_LEA_ATTR || rule.op == VH_LOP_LD_ATTR)) ||
                 (rule.dispatch == VH_LDISP_MEM && rule.op == VH_LOP_LD_CVT) ||
                 (mem_lower_->is_compute_stage() && rule.dispatch == VH_LDISP_MEM &&
                  (rule.op == VH_LOP_LEA_TEX || rule.op == VH_LOP_LD_TEX ||
                   rule.op == VH_LOP_LEA_ATTR || rule.op == VH_LOP_LD_ATTR ||
                   rule.op == VH_LOP_ST_CVT)))) {
                if (!mem_lower_->lower_insn(ctx_, insn, pc)) {
                    std::fprintf(stderr, "[vh_cfg] fail=mem_bda pc=0x%x op=0x%x raw=0x%016llx\n",
                                 pc, (unsigned)rule.op, (unsigned long long)insn.raw);
                    return false;
                }
                invalidate_staging_regs(insn);
                continue;
            }
            if (vh_is_supported_tex(insn)) {
                if (!tex_lower_ || !tex_lower_->lower_insn(ctx_, insn)) {
                    std::fprintf(stderr, "[vh_cfg] fail=tex pc=0x%x op=0x%x raw=0x%016llx\n",
                                 pc, (unsigned)rule.op, (unsigned long long)insn.raw);
                    return false;
                }
                invalidate_staging_regs(insn);
                continue;
            }
            if (vh_is_supported_gfx(insn)) {
                if (!gfx_lower_ || !gfx_lower_->lower_insn(ctx_, insn)) {
                    std::fprintf(stderr, "[vh_cfg] fail=%s pc=0x%x op=0x%x raw=0x%016llx\n",
                                 gfx_lower_ ? "gfx" : "gfx_no_lowerer",
                                 pc, (unsigned)rule.op, (unsigned long long)insn.raw);
                    return false;
                }
                invalidate_staging_regs(insn);
                continue;
            }
            if (vh_is_supported_rt_geom(insn)) {
                VhRtGeomLower rt_geom(mod_);
                if (!rt_geom.lower_insn(ctx_, insn)) {
                    std::fprintf(stderr, "[vh_cfg] fail=rt_geom pc=0x%x op=0x%x raw=0x%016llx\n",
                                 pc, (unsigned)rule.op, (unsigned long long)insn.raw);
                    return false;
                }
                invalidate_staging_regs(insn);
                continue;
            }
            if (vh_is_supported_mem_atomic_sync(insn)) {
                if (!mem_lower_ || !mem_lower_->lower_insn(ctx_, insn, pc)) {
                    std::fprintf(stderr, "[vh_cfg] fail=mem pc=0x%x op=0x%x raw=0x%016llx\n",
                                 pc, (unsigned)rule.op, (unsigned long long)insn.raw);
                    return false;
                }
                continue;
            }
            if (!vh_lower_alu_insn(ctx_, insn)) {
                std::fprintf(stderr, "[vh_cfg] fail=alu pc=0x%x op=0x%x raw=0x%016llx\n",
                             pc, (unsigned)rule.op, (unsigned long long)insn.raw);
                return false;
            }
            invalidate_dest_regs(insn);
        }
        return !mod_.oom();
    }

    struct LoopScope {
        int32_t loop_idx = -1;
        uint32_t header = UINT32_MAX;
        uint32_t exit_blk = UINT32_MAX;
        SpvLabelId cont_lbl{0u};
        SpvLabelId merge_lbl{0u};
        bool *exit_reachable = nullptr;
        SpvId exit_id_var{0u};
        const std::vector<uint32_t> *exits = nullptr;
    };

    bool emit_reducible(SpvId trip_var, SpvId loop_exit_var = SpvId{0u}) {
        trip_var_ = trip_var;
        loop_exit_var_ = loop_exit_var;
        bool dummy_reach = false;
        const LoopScope no_loop{};
        return emit_region(0u, UINT32_MAX, SpvLabelId{0u}, dummy_reach, no_loop, true);
    }

    bool emit_dag_topo(SpvId state_var, const std::vector<uint32_t> &topo) {
        const SpvTypeId t_u32 = ctx_.t_u32();
        const SpvTypeId t_bool = ctx_.t_bool();
        const size_t k = topo.size();
        for (size_t idx = 0u; idx < k; ++idx) {
            const uint32_t b = topo[idx];
            if (idx == 0u) {
                if (!lower_block_body(b)) return false;
                const auto &bb = cfg_.blocks[b];
                if (bb.term_kind == VhTermKind::End) {
                    emit_epilogue_and_return(false);
                    return !mod_.oom();
                } else if (bb.term_kind == VhTermKind::Fallthrough ||
                           bb.term_kind == VhTermKind::UncondBranch) {
                    regs_.flush_block(live_.live_out[b]);
                    mod_.emit_store(state_var, mod_.const_u32(bb.succ[0]));
                } else {
                    const SpvId cond_b = emit_branch_cond_bool(ctx_, bb.cond);
                    regs_.flush_block(live_.live_out[b]);
                    const SpvId nxt = mod_.emit_select(
                        t_u32, cond_b, mod_.const_u32(bb.succ[0]), mod_.const_u32(bb.succ[1]));
                    mod_.emit_store(state_var, nxt);
                }
            } else {
                const SpvLabelId body_lbl = mod_.alloc_label_id();
                const SpvLabelId merge_lbl = mod_.alloc_label_id();
                if (opts_.debug_symbols) {
                    char nm[32];
                    std::snprintf(nm, sizeof(nm), "dag_bb%u_pc%u", b, cfg_.blocks[b].start_pc);
                    mod_.debug_name(body_lbl.as_id(), nm);
                }
                const SpvId st_val = mod_.emit_load(t_u32, state_var);
                const SpvId is_b = mod_.emit_i_equal(t_bool, st_val, mod_.const_u32(b));
                mod_.emit_selection_merge(merge_lbl.as_id(), spv::SelectionControlMask::None);
                mod_.emit_branch_conditional(is_b, body_lbl.as_id(), merge_lbl.as_id());

                mod_.emit_label_id(body_lbl);
                if (!lower_block_body(b)) return false;
                const auto &bb = cfg_.blocks[b];
                if (bb.term_kind == VhTermKind::End) {
                    emit_epilogue_and_return(false);
                } else if (bb.term_kind == VhTermKind::Fallthrough ||
                           bb.term_kind == VhTermKind::UncondBranch) {
                    regs_.flush_block(live_.live_out[b]);
                    mod_.emit_store(state_var, mod_.const_u32(bb.succ[0]));
                    mod_.emit_branch(merge_lbl.as_id());
                } else {
                    const SpvId cond_b = emit_branch_cond_bool(ctx_, bb.cond);
                    regs_.flush_block(live_.live_out[b]);
                    const SpvId nxt = mod_.emit_select(
                        t_u32, cond_b, mod_.const_u32(bb.succ[0]), mod_.const_u32(bb.succ[1]));
                    mod_.emit_store(state_var, nxt);
                    mod_.emit_branch(merge_lbl.as_id());
                }
                mod_.emit_label_id(merge_lbl);
                ++stats_.num_reducible_selections;
            }
        }
        regs_.begin_block(UINT32_MAX);
        emit_epilogue_and_return(true);
        return !mod_.oom();
    }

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

        mod_.emit_label_id(sm_hdr);
        mod_.emit_loop_merge(sm_exit.as_id(), sm_cont.as_id(), spv::LoopControlMask::None);
        mod_.emit_branch(sm_disp.as_id());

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

    bool emit_subgroup_lockstep_state_machine(SpvId state_var, SpvId trip_var,
                                              SpvId iter_slot_var,
                                              SpvId cur_bb_var, SpvId phase_var,
                                              SpvId sg_post_op_var, SpvId sg_param_var,
                                              SpvId sg_res_var, SpvId sg_loop_k_var,
                                              SpvId sg_tmp0, SpvId sg_tmp1, SpvId sg_tmp2) {
        ++stats_.num_irreducible_fallbacks;
        const uint32_t n = static_cast<uint32_t>(cfg_.blocks.size());
        const SpvTypeId t_u32 = ctx_.t_u32();
        const SpvTypeId t_bool = ctx_.t_bool();
        const SpvId c0 = mod_.const_u32(0u);
        constexpr uint32_t kPhaseSelect = 0xFFFFFFFEu;

        enum class SyncKind : uint8_t { None, Wmask, Clper, Barrier, Term };
        struct MicroState {
            uint32_t bb = 0u;
            uint32_t seg_start = 0u;
            uint32_t seg_end = 0u;
            SyncKind pre_kind = SyncKind::None;
            uint32_t pre_pc = 0u;
            SyncKind post_kind = SyncKind::Term;
            uint32_t post_pc = 0u;
            uint32_t post_ping = 0u;
            uint32_t next_state = kPhaseSelect;
        };

        std::vector<std::vector<std::pair<uint32_t, SyncKind>>> bb_syncs(n);
        std::vector<uint32_t> bb_body_end(n, 0u);
        std::vector<bool> has_sync(n, false);
        for (uint32_t b = 0u; b < n; ++b) {
            const auto &bb = cfg_.blocks[b];
            const uint32_t body_end = bb.term_is_branch_insn ? (bb.end_pc - 1u) : bb.end_pc;
            bb_body_end[b] = body_end;
            for (uint32_t pc = bb.start_pc; pc < body_end; ++pc) {
                const VhInsn &insn = cfg_.insns[pc];
                const VhLowerRule &rule = kVhLowerRules[insn.opcode];
                if (vh_is_supported_subgroup(insn)) {
                    bb_syncs[b].push_back({pc, (rule.op == VH_LOP_WMASK) ? SyncKind::Wmask : SyncKind::Clper});
                } else if (vh_is_supported_mem_atomic_sync(insn) && rule.op == VH_LOP_BARRIER) {
                    bb_syncs[b].push_back({pc, SyncKind::Barrier});
                }
            }
            has_sync[b] = !bb_syncs[b].empty();
        }

        // Collapse empty unconditional trampoline BBs (e.g. waterfall loop edge BBs).
        std::vector<uint32_t> canon_bb(n);
        for (uint32_t b = 0u; b < n; ++b) {
            uint32_t cur = b;
            for (uint32_t steps = 0u; steps < n; ++steps) {
                if (cur == 0u || has_sync[cur]) break;
                const auto &cbb = cfg_.blocks[cur];
                if (cbb.start_pc != bb_body_end[cur]) break;
                if (cbb.term_kind != VhTermKind::Fallthrough &&
                    cbb.term_kind != VhTermKind::UncondBranch) {
                    break;
                }
                if (cbb.succ[0] >= n || cbb.succ[0] == cur) break;
                cur = cbb.succ[0];
            }
            canon_bb[b] = cur;
        }

        std::vector<uint32_t> pred_count(n, 0u);
        pred_count[0] = 1u;
        for (uint32_t b = 0u; b < n; ++b) {
            if (canon_bb[b] != b) continue;
            const auto &bb = cfg_.blocks[b];
            if (bb.term_kind == VhTermKind::Fallthrough ||
                bb.term_kind == VhTermKind::UncondBranch) {
                if (bb.succ[0] < n) ++pred_count[canon_bb[bb.succ[0]]];
            } else if (bb.term_kind == VhTermKind::CondBranch) {
                if (bb.succ[0] < n) ++pred_count[canon_bb[bb.succ[0]]];
                if (bb.succ[1] < n) ++pred_count[canon_bb[bb.succ[1]]];
            }
        }

        // Plan inline non-sync straight-line chains and SESE diamonds so pure non-subgroup
        // regions (e.g. unrolled ballot-bit loops) do not inflate the lockstep OpSwitch.
        enum class TailStepKind : uint8_t { InlineChain, InlineDiamond, ExitTerm };
        struct TailStep {
            TailStepKind kind = TailStepKind::ExitTerm;
            uint32_t bb = 0u;
            uint32_t then_bb = UINT32_MAX;
            uint32_t else_bb = UINT32_MAX;
            uint32_t join_bb = UINT32_MAX;
            bool inline_join = false;
        };
        std::vector<bool> absorbed(n, false);
        std::vector<std::vector<TailStep>> tail_plans(n);
        for (uint32_t b = 0u; b < n; ++b) {
            if (canon_bb[b] != b || absorbed[b]) continue;
            uint32_t cur = b;
            for (;;) {
                const auto &bb = cfg_.blocks[cur];
                if (bb.term_kind == VhTermKind::Fallthrough ||
                    bb.term_kind == VhTermKind::UncondBranch) {
                    const uint32_t nxt = (bb.succ[0] < n) ? canon_bb[bb.succ[0]] : UINT32_MAX;
                    if (nxt < n && nxt > cur && !has_sync[nxt] &&
                        pred_count[nxt] == 1u && !absorbed[nxt]) {
                        absorbed[nxt] = true;
                        TailStep st{};
                        st.kind = TailStepKind::InlineChain;
                        st.bb = nxt;
                        tail_plans[b].push_back(st);
                        cur = nxt;
                        continue;
                    }
                    TailStep st{};
                    st.kind = TailStepKind::ExitTerm;
                    st.bb = cur;
                    tail_plans[b].push_back(st);
                    break;
                }
                if (bb.term_kind == VhTermKind::CondBranch && bb.succ[0] < n && bb.succ[1] < n) {
                    const uint32_t t = canon_bb[bb.succ[0]];
                    const uint32_t f = canon_bb[bb.succ[1]];
                    auto is_uncond_to = [&](uint32_t u, uint32_t &out_j) -> bool {
                        if (u >= n || u <= cur || has_sync[u] || pred_count[u] != 1u || absorbed[u]) {
                            return false;
                        }
                        const auto &ubb = cfg_.blocks[u];
                        if (ubb.term_kind != VhTermKind::Fallthrough &&
                            ubb.term_kind != VhTermKind::UncondBranch) {
                            return false;
                        }
                        if (ubb.succ[0] >= n) return false;
                        out_j = canon_bb[ubb.succ[0]];
                        return out_j != u;
                    };
                    uint32_t jt = UINT32_MAX, jf = UINT32_MAX;
                    const bool t_ok = is_uncond_to(t, jt);
                    const bool f_ok = is_uncond_to(f, jf);
                    if (t != f && t_ok && f_ok && jt == jf) {
                        absorbed[t] = true;
                        absorbed[f] = true;
                        const bool can_j = (jt < n && jt > t && jt > f && !has_sync[jt] &&
                                            pred_count[jt] == 2u && !absorbed[jt]);
                        if (can_j) absorbed[jt] = true;
                        TailStep st{};
                        st.kind = TailStepKind::InlineDiamond;
                        st.bb = cur;
                        st.then_bb = t;
                        st.else_bb = f;
                        st.join_bb = jt;
                        st.inline_join = can_j;
                        tail_plans[b].push_back(st);
                        if (can_j) {
                            cur = jt;
                            continue;
                        }
                        break;
                    }
                    if (t != f && t_ok && jt == f) {
                        absorbed[t] = true;
                        const bool can_j = (f < n && f > cur && f > t && !has_sync[f] &&
                                            pred_count[f] == 2u && !absorbed[f]);
                        if (can_j) absorbed[f] = true;
                        TailStep st{};
                        st.kind = TailStepKind::InlineDiamond;
                        st.bb = cur;
                        st.then_bb = t;
                        st.else_bb = UINT32_MAX;
                        st.join_bb = f;
                        st.inline_join = can_j;
                        tail_plans[b].push_back(st);
                        if (can_j) {
                            cur = f;
                            continue;
                        }
                        break;
                    }
                    if (t != f && f_ok && jf == t) {
                        absorbed[f] = true;
                        const bool can_j = (t < n && t > cur && t > f && !has_sync[t] &&
                                            pred_count[t] == 2u && !absorbed[t]);
                        if (can_j) absorbed[t] = true;
                        TailStep st{};
                        st.kind = TailStepKind::InlineDiamond;
                        st.bb = cur;
                        st.then_bb = UINT32_MAX;
                        st.else_bb = f;
                        st.join_bb = t;
                        st.inline_join = can_j;
                        tail_plans[b].push_back(st);
                        if (can_j) {
                            cur = t;
                            continue;
                        }
                        break;
                    }
                }
                TailStep st{};
                st.kind = TailStepKind::ExitTerm;
                st.bb = cur;
                tail_plans[b].push_back(st);
                break;
            }
        }

        std::vector<MicroState> states(n);
        std::vector<bool> state_active(n, false);
        for (uint32_t b = 0u; b < n; ++b) {
            if (canon_bb[b] != b || absorbed[b]) continue;
            const auto &bb = cfg_.blocks[b];
            const uint32_t body_end = bb_body_end[b];
            const auto &syncs = bb_syncs[b];
            uint32_t cur_sid = b;
            state_active[cur_sid] = true;
            states[cur_sid].bb = b;
            states[cur_sid].seg_start = bb.start_pc;
            states[cur_sid].pre_kind = SyncKind::None;
            uint32_t ping = 0u;
            for (size_t i = 0u; i < syncs.size(); ++i) {
                const uint32_t spc = syncs[i].first;
                const SyncKind sk = syncs[i].second;
                const uint32_t cont_sid = static_cast<uint32_t>(states.size());
                const uint32_t my_ping = ping;
                if (sk == SyncKind::Wmask || sk == SyncKind::Clper) ++ping;
                states[cur_sid].seg_end = spc;
                states[cur_sid].post_kind = sk;
                states[cur_sid].post_pc = spc;
                states[cur_sid].post_ping = my_ping;
                states[cur_sid].next_state = cont_sid;

                MicroState cont{};
                cont.bb = b;
                cont.seg_start = spc + 1u;
                cont.pre_kind = sk;
                cont.pre_pc = spc;
                states.push_back(cont);
                state_active.push_back(true);
                cur_sid = cont_sid;
            }
            states[cur_sid].seg_end = body_end;
            states[cur_sid].post_kind = SyncKind::Term;
            states[cur_sid].next_state = kPhaseSelect;
        }

        const uint32_t num_states = static_cast<uint32_t>(states.size());
        mod_.emit_store(state_var, c0);
        mod_.emit_store(cur_bb_var, c0);
        mod_.emit_store(phase_var, c0);
        mod_.emit_store(sg_post_op_var, c0);
        mod_.emit_store(sg_param_var, c0);
        mod_.emit_store(sg_res_var, c0);
        if (trip_var.valid()) {
            mod_.emit_store(trip_var, c0);
        }
        subgroup_lower_->emit_lockstep_init(iter_slot_var);

        const SpvLabelId sm_hdr = mod_.alloc_label_id();
        const SpvLabelId sm_disp = mod_.alloc_label_id();
        const SpvLabelId sm_sw_merge = mod_.alloc_label_id();
        const SpvLabelId sm_default = mod_.alloc_label_id();
        const SpvLabelId sm_cont = mod_.alloc_label_id();
        const SpvLabelId sm_exit = mod_.alloc_label_id();

        std::vector<SpvLabelId> st_lbls(num_states);
        std::vector<SpvPairLitId> sw_cases;
        sw_cases.reserve(num_states);
        for (uint32_t s = 0u; s < num_states; ++s) {
            if (!state_active[s]) continue;
            st_lbls[s] = mod_.alloc_label_id();
            sw_cases.push_back(SpvPairLitId{s, st_lbls[s].as_id()});
            if (opts_.debug_symbols) {
                char nm[40];
                std::snprintf(nm, sizeof(nm), "ls_st%u_bb%u", s, states[s].bb);
                mod_.debug_name(st_lbls[s].as_id(), nm);
            }
        }

        mod_.emit_branch(sm_hdr.as_id());

        mod_.emit_label_id(sm_hdr);
        mod_.emit_loop_merge(sm_exit.as_id(), sm_cont.as_id(), spv::LoopControlMask::None);
        mod_.emit_branch(sm_disp.as_id());

        mod_.emit_label_id(sm_disp);
        subgroup_lower_->emit_wg_barrier();

        if (trip_var.valid() && opts_.fuzzer_trip_guard > 0u) {
            const SpvLabelId trip_ok_lbl = mod_.alloc_label_id();
            const SpvId cur_t = mod_.emit_load(t_u32, trip_var);
            const SpvId ok = mod_.emit_u_less_than(t_bool, cur_t, mod_.const_u32(opts_.fuzzer_trip_guard));
            mod_.emit_store(trip_var, mod_.emit_i_add(t_u32, cur_t, mod_.const_u32(1u)));
            mod_.emit_selection_merge(trip_ok_lbl.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(ok, trip_ok_lbl.as_id(), sm_exit.as_id());
            mod_.emit_label_id(trip_ok_lbl);
        }

        // Shared BB-selection read (emitted once).
        {
            const SpvId p_in = mod_.emit_load(t_u32, phase_var);
            const SpvId need_sel = mod_.emit_i_equal(t_bool, p_in, mod_.const_u32(kPhaseSelect));
            const SpvLabelId sel_then = mod_.alloc_label_id();
            const SpvLabelId sel_merge = mod_.alloc_label_id();
            mod_.emit_selection_merge(sel_merge.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(need_sel, sel_then.as_id(), sel_merge.as_id());
            mod_.emit_label_id(sel_then);
            const SpvId step_bb = subgroup_lower_->emit_lockstep_read_min_bb(iter_slot_var);
            mod_.emit_store(cur_bb_var, step_bb);
            mod_.emit_store(phase_var, step_bb);
            mod_.emit_branch(sel_merge.as_id());
            mod_.emit_label_id(sel_merge);
        }

        // Shared post-barrier WMASK gather / CLPER read (each emitted once for the entire shader).
        {
            const SpvId pop = mod_.emit_load(t_u32, sg_post_op_var);
            const SpvId has_pop = mod_.emit_i_not_equal(t_bool, pop, c0);
            const SpvLabelId pop_then = mod_.alloc_label_id();
            const SpvLabelId pop_merge = mod_.alloc_label_id();
            mod_.emit_selection_merge(pop_merge.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(has_pop, pop_then.as_id(), pop_merge.as_id());
            mod_.emit_label_id(pop_then);
            mod_.emit_store(sg_post_op_var, c0);
            const SpvId is_wmask = mod_.emit_u_less_than_equal(t_bool, pop, mod_.const_u32(2u));
            const SpvId param_v = mod_.emit_load(t_u32, sg_param_var);
            const SpvLabelId wm_lbl = mod_.alloc_label_id();
            const SpvLabelId cl_lbl = mod_.alloc_label_id();
            const SpvLabelId inner_merge = mod_.alloc_label_id();
            mod_.emit_selection_merge(inner_merge.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(is_wmask, wm_lbl.as_id(), cl_lbl.as_id());
            mod_.emit_label_id(wm_lbl);
            {
                const SpvId use1 = mod_.emit_i_equal(t_bool, pop, mod_.const_u32(2u));
                subgroup_lower_->emit_wmask_lockstep_gather_shared(use1, param_v, sg_res_var, sg_loop_k_var);
            }
            mod_.emit_branch(inner_merge.as_id());
            mod_.emit_label_id(cl_lbl);
            {
                const SpvId use1 = mod_.emit_i_equal(t_bool, pop, mod_.const_u32(4u));
                subgroup_lower_->emit_clper_lockstep_read_shared(use1, sg_tmp1, sg_tmp2, param_v, sg_res_var);
            }
            mod_.emit_branch(inner_merge.as_id());
            mod_.emit_label_id(inner_merge);
            mod_.emit_branch(pop_merge.as_id());
            mod_.emit_label_id(pop_merge);
        }

        const SpvId disp_phase = mod_.emit_load(t_u32, phase_var);
        const SpvId cur_bb_val = mod_.emit_load(t_u32, cur_bb_var);
        const SpvId cur_st = mod_.emit_load(t_u32, state_var);
        const SpvId is_active = mod_.emit_i_equal(t_bool, cur_st, cur_bb_val);
        mod_.emit_store(sg_tmp0, c0);
        mod_.emit_store(sg_tmp1, c0);
        mod_.emit_store(sg_tmp2, mod_.const_u32(1u));

        mod_.emit_selection_merge(sm_sw_merge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_switch(disp_phase, sm_default.as_id(), sw_cases);

        auto lower_one_regular = [&](uint32_t pc) -> bool {
            regs_.set_cur_pc_bytes(pc * 8u);
            if (opts_.debug_symbols) mod_.debug_valhall_pc(pc);
            const VhInsn &insn = cfg_.insns[pc];
            const VhLowerRule &rule = kVhLowerRules[insn.opcode];
            if (rule.op == VH_LOP_NOP || rule.op == VH_LOP_KABOOM ||
                rule.op == VH_LOP_CF_NOOP || rule.op == VH_LOP_JUMP) {
                return true;
            }
            if (mem_lower_ && mem_lower_->uses_bda() &&
                ((mem_lower_->allow_bda_tex() &&
                  ((rule.dispatch == VH_LDISP_TEX &&
                    (rule.op == VH_LOP_TEX_FETCH || rule.op == VH_LOP_TEX_SINGLE || rule.op == VH_LOP_TEX_OTHER)) ||
                   (rule.dispatch == VH_LDISP_MEM &&
                    (rule.op == VH_LOP_LEA_TEX || rule.op == VH_LOP_LD_TEX)))) ||
                 (mem_lower_->allow_bda_attr() && rule.dispatch == VH_LDISP_MEM &&
                  (rule.op == VH_LOP_LEA_ATTR || rule.op == VH_LOP_LD_ATTR)) ||
                 (rule.dispatch == VH_LDISP_MEM && rule.op == VH_LOP_LD_CVT) ||
                 (mem_lower_->is_compute_stage() && rule.dispatch == VH_LDISP_MEM &&
                  (rule.op == VH_LOP_LEA_TEX || rule.op == VH_LOP_LD_TEX ||
                   rule.op == VH_LOP_LEA_ATTR || rule.op == VH_LOP_LD_ATTR ||
                   rule.op == VH_LOP_ST_CVT)))) {
                if (!mem_lower_->lower_insn(ctx_, insn, pc)) return false;
                invalidate_staging_regs(insn);
                return true;
            }
            if (vh_is_supported_tex(insn)) {
                if (!tex_lower_ || !tex_lower_->lower_insn(ctx_, insn)) return false;
                invalidate_staging_regs(insn);
                return true;
            }
            if (vh_is_supported_gfx(insn)) {
                if (!gfx_lower_ || !gfx_lower_->lower_insn(ctx_, insn)) {
                    std::fprintf(stderr, "[vh_cfg] fail=%s pc=0x%x op=0x%x raw=0x%016llx\n",
                                 gfx_lower_ ? "gfx_irr" : "gfx_irr_no_lowerer",
                                 pc, (unsigned)rule.op, (unsigned long long)insn.raw);
                    return false;
                }
                invalidate_staging_regs(insn);
                return true;
            }
            if (vh_is_supported_rt_geom(insn)) {
                VhRtGeomLower rt_geom(mod_);
                if (!rt_geom.lower_insn(ctx_, insn)) return false;
                invalidate_staging_regs(insn);
                return true;
            }
            if (vh_is_supported_mem_atomic_sync(insn)) {
                if (!mem_lower_ || !mem_lower_->lower_insn(ctx_, insn, pc)) return false;
                return true;
            }
            if (!vh_lower_alu_insn(ctx_, insn)) return false;
            invalidate_dest_regs(insn);
            return true;
        };

        for (uint32_t s = 0u; s < num_states; ++s) {
            if (!state_active[s]) continue;
            const MicroState &ms = states[s];
            mod_.emit_label_id(st_lbls[s]);

            const bool has_pre_wr = (ms.pre_kind == SyncKind::Wmask || ms.pre_kind == SyncKind::Clper);
            const bool has_post_eval = (ms.post_kind == SyncKind::Wmask || ms.post_kind == SyncKind::Clper);
            const bool need_active_blk = has_pre_wr || has_post_eval ||
                                         (ms.seg_start < ms.seg_end) || (ms.post_kind == SyncKind::Term);
            if (need_active_blk) {
                const SpvLabelId act_then = mod_.alloc_label_id();
                const SpvLabelId act_merge = mod_.alloc_label_id();
                mod_.emit_selection_merge(act_merge.as_id(), spv::SelectionControlMask::None);
                mod_.emit_branch_conditional(is_active, act_then.as_id(), act_merge.as_id());
                mod_.emit_label_id(act_then);
                regs_.begin_block(UINT32_MAX);
                if (has_pre_wr) {
                    const VhInsn &pre_insn = cfg_.insns[ms.pre_pc];
                    const uint8_t dst_reg = (pre_insn.dst < 64u)
                                                ? pre_insn.dst
                                                : static_cast<uint8_t>((pre_insn.raw >> 40) & 0x3Fu);
                    if (dst_reg < 64u) {
                        regs_.write_gpr32(dst_reg, mod_.emit_load(t_u32, sg_res_var));
                    }
                    invalidate_dest_regs(pre_insn);
                }
                for (uint32_t pc = ms.seg_start; pc < ms.seg_end; ++pc) {
                    if (!lower_one_regular(pc)) return false;
                }
                if (ms.post_kind == SyncKind::Term) {
                    const auto &plan = tail_plans[ms.bb];
                    for (const auto &step : plan) {
                        if (step.kind == TailStepKind::InlineChain) {
                            const auto &nbb = cfg_.blocks[step.bb];
                            for (uint32_t pc = nbb.start_pc; pc < bb_body_end[step.bb]; ++pc) {
                                if (!lower_one_regular(pc)) return false;
                            }
                        } else if (step.kind == TailStepKind::InlineDiamond) {
                            const auto &cbb = cfg_.blocks[step.bb];
                            const SpvId cond_b = emit_branch_cond_bool(ctx_, cbb.cond);
                            regs_.flush_block(~0ULL);
                            const SpvLabelId d_merge = mod_.alloc_label_id();
                            const SpvLabelId d_then = (step.then_bb != UINT32_MAX)
                                                          ? mod_.alloc_label_id()
                                                          : d_merge;
                            const SpvLabelId d_else = (step.else_bb != UINT32_MAX)
                                                          ? mod_.alloc_label_id()
                                                          : d_merge;
                            mod_.emit_selection_merge(d_merge.as_id(), spv::SelectionControlMask::None);
                            mod_.emit_branch_conditional(cond_b, d_then.as_id(), d_else.as_id());
                            if (step.then_bb != UINT32_MAX) {
                                mod_.emit_label_id(d_then);
                                regs_.begin_block(UINT32_MAX);
                                const auto &tbb = cfg_.blocks[step.then_bb];
                                for (uint32_t pc = tbb.start_pc; pc < bb_body_end[step.then_bb]; ++pc) {
                                    if (!lower_one_regular(pc)) return false;
                                }
                                regs_.flush_block(~0ULL);
                                mod_.emit_branch(d_merge.as_id());
                            }
                            if (step.else_bb != UINT32_MAX) {
                                mod_.emit_label_id(d_else);
                                regs_.begin_block(UINT32_MAX);
                                const auto &ebb = cfg_.blocks[step.else_bb];
                                for (uint32_t pc = ebb.start_pc; pc < bb_body_end[step.else_bb]; ++pc) {
                                    if (!lower_one_regular(pc)) return false;
                                }
                                regs_.flush_block(~0ULL);
                                mod_.emit_branch(d_merge.as_id());
                            }
                            mod_.emit_label_id(d_merge);
                            regs_.begin_block(UINT32_MAX);
                            if (step.inline_join) {
                                const auto &jbb = cfg_.blocks[step.join_bb];
                                for (uint32_t pc = jbb.start_pc; pc < bb_body_end[step.join_bb]; ++pc) {
                                    if (!lower_one_regular(pc)) return false;
                                }
                            } else {
                                mod_.emit_store(state_var, mod_.const_u32(step.join_bb));
                            }
                        } else {
                            const auto &bb = cfg_.blocks[step.bb];
                            if (bb.term_kind == VhTermKind::End) {
                                regs_.flush_block(~0ULL);
                                mod_.emit_store(state_var, mod_.const_u32(0xFFFFFFFFu));
                            } else if (bb.term_kind == VhTermKind::Fallthrough ||
                                       bb.term_kind == VhTermKind::UncondBranch) {
                                regs_.flush_block(~0ULL);
                                const uint32_t nxt = (bb.succ[0] < n) ? canon_bb[bb.succ[0]] : 0xFFFFFFFFu;
                                mod_.emit_store(state_var, mod_.const_u32(nxt));
                            } else {
                                const SpvId cond_b = emit_branch_cond_bool(ctx_, bb.cond);
                                regs_.flush_block(~0ULL);
                                const uint32_t t = (bb.succ[0] < n) ? canon_bb[bb.succ[0]] : 0xFFFFFFFFu;
                                const uint32_t f = (bb.succ[1] < n) ? canon_bb[bb.succ[1]] : 0xFFFFFFFFu;
                                const SpvId nxt = mod_.emit_select(
                                    t_u32, cond_b, mod_.const_u32(t), mod_.const_u32(f));
                                mod_.emit_store(state_var, nxt);
                            }
                        }
                    }
                } else {
                    if (has_post_eval) {
                        const VhInsn &insn = cfg_.insns[ms.post_pc];
                        regs_.set_cur_pc_bytes(ms.post_pc * 8u);
                        if (opts_.debug_symbols) mod_.debug_valhall_pc(ms.post_pc);
                        if (ms.post_kind == SyncKind::Wmask) {
                            if (!subgroup_lower_->emit_wmask_lockstep_eval_active(ctx_, insn, sg_tmp0)) {
                                return false;
                            }
                        } else if (ms.post_kind == SyncKind::Clper) {
                            if (!subgroup_lower_->emit_clper_lockstep_eval_active(ctx_, insn,
                                                                                  sg_tmp0, sg_tmp1, sg_tmp2)) {
                                return false;
                            }
                        }
                    }
                    regs_.flush_block(~0ULL);
                }
                mod_.emit_branch(act_merge.as_id());
                mod_.emit_label_id(act_merge);
            }

            if (ms.post_kind == SyncKind::Term) {
                mod_.emit_store(phase_var, mod_.const_u32(kPhaseSelect));
            } else {
                const VhInsn &insn = cfg_.insns[ms.post_pc];
                if (ms.post_kind == SyncKind::Wmask) {
                    const uint32_t sg_size = 2u << (static_cast<uint8_t>((insn.raw >> 36) & 0xFu) & 3u);
                    mod_.emit_store(sg_param_var, mod_.const_u32(sg_size));
                    mod_.emit_store(sg_post_op_var, mod_.const_u32(1u + (ms.post_ping & 1u)));
                } else if (ms.post_kind == SyncKind::Clper) {
                    mod_.emit_store(sg_param_var, mod_.const_u32(VhSubgroupLower::clper_inactive_const(insn)));
                    mod_.emit_store(sg_post_op_var, mod_.const_u32(3u + (ms.post_ping & 1u)));
                }
                mod_.emit_store(phase_var, mod_.const_u32(ms.next_state));
            }

            mod_.emit_branch(sm_sw_merge.as_id());
        }

        mod_.emit_label_id(sm_default);
        mod_.emit_branch(sm_exit.as_id());

        // Shared pre-barrier publish (WMASK/CLPER) & BB-proposal (emitted once for the entire shader).
        mod_.emit_label_id(sm_sw_merge);
        {
            const SpvId pop_out = mod_.emit_load(t_u32, sg_post_op_var);
            const SpvId need_pub = mod_.emit_i_not_equal(t_bool, pop_out, c0);
            const SpvLabelId pub_then = mod_.alloc_label_id();
            const SpvLabelId pub_else = mod_.alloc_label_id();
            const SpvLabelId pub_merge = mod_.alloc_label_id();
            mod_.emit_selection_merge(pub_merge.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(need_pub, pub_then.as_id(), pub_else.as_id());

            mod_.emit_label_id(pub_then);
            subgroup_lower_->emit_lockstep_publish_shared(pop_out, is_active, sg_tmp0);
            mod_.emit_branch(pub_merge.as_id());

            mod_.emit_label_id(pub_else);
            {
                const SpvId p_out = mod_.emit_load(t_u32, phase_var);
                const SpvId need_prop = mod_.emit_i_equal(t_bool, p_out, mod_.const_u32(kPhaseSelect));
                const SpvLabelId prop_then = mod_.alloc_label_id();
                const SpvLabelId prop_merge = mod_.alloc_label_id();
                mod_.emit_selection_merge(prop_merge.as_id(), spv::SelectionControlMask::None);
                mod_.emit_branch_conditional(need_prop, prop_then.as_id(), prop_merge.as_id());
                mod_.emit_label_id(prop_then);
                subgroup_lower_->emit_lockstep_propose_bb(mod_.emit_load(t_u32, state_var), iter_slot_var);
                mod_.emit_branch(prop_merge.as_id());
                mod_.emit_label_id(prop_merge);
            }
            mod_.emit_branch(pub_merge.as_id());
            mod_.emit_label_id(pub_merge);
        }
        mod_.emit_branch(sm_cont.as_id());

        mod_.emit_label_id(sm_cont);
        mod_.emit_branch(sm_hdr.as_id());

        mod_.emit_label_id(sm_exit);
        regs_.begin_block(UINT32_MAX);
        emit_epilogue_and_return(true);
        return !mod_.oom();
    }

private:
    void invalidate_dest_regs(const VhInsn &insn) noexcept {
        if (!mem_lower_) return;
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

    void invalidate_staging_regs(const VhInsn &insn) noexcept {
        if (!mem_lower_) return;
        const uint8_t sr = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        for (uint32_t i = 0u; i < 4u && sr + i < 64u; ++i) {
            mem_lower_->invalidate_reg(static_cast<uint8_t>(sr + i));
        }
    }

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
                    if (loop.exit_id_var.valid() && loop.exits) {
                        for (uint32_t k = 0u; k < loop.exits->size(); ++k) {
                            if ((*loop.exits)[k] == curr) {
                                mod_.emit_store(loop.exit_id_var, mod_.const_u32(k));
                                break;
                            }
                        }
                    }
                    mod_.emit_branch(loop.merge_lbl.as_id());
                    if (loop.exit_reachable) *loop.exit_reachable = true;
                    return true;
                }
            }

            auto it = header_to_loop_.find(curr);
            if (it != header_to_loop_.end() &&
                static_cast<int32_t>(it->second) != loop.loop_idx) {
                const uint32_t l_idx = it->second;
                const auto &L = dom_.loops[l_idx];
                const bool is_multi_exit = (L.exits.size() > 1u);
                const uint32_t exit_blk = is_multi_exit
                                              ? find_common_multi_exit_target(cfg_, L)
                                              : (L.exits.empty() ? UINT32_MAX : L.exits[0]);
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
                if (is_multi_exit) {
                    inner.exit_id_var = loop_exit_var_;
                    inner.exits = &L.exits;
                }

                if (!emit_block_and_continue(curr, exit_blk, merge_lbl, exit_reached, inner)) {
                    return false;
                }

                mod_.emit_label_id(cont_lbl);
                mod_.emit_branch(hdr_lbl.as_id());

                mod_.emit_label_id(merge_lbl);
                if (!exit_reached || exit_blk == UINT32_MAX) {
                    if (exit_reached) {
                        regs_.begin_block(UINT32_MAX);
                        emit_epilogue_and_return(true);
                    } else {
                        mod_.emit_unreachable();
                    }
                    return true;
                }

                if (is_multi_exit) {
                    const SpvLabelId after_exits_lbl = mod_.alloc_label_id();
                    const SpvLabelId default_exit_lbl = mod_.alloc_label_id();
                    const SpvId exit_id = mod_.emit_load(ctx_.t_u32(), loop_exit_var_);
                    std::vector<SpvLabelId> stub_lbls(L.exits.size());
                    std::vector<SpvPairLitId> sw_cases(L.exits.size());
                    for (uint32_t k = 0u; k < L.exits.size(); ++k) {
                        stub_lbls[k] = mod_.alloc_label_id();
                        sw_cases[k] = SpvPairLitId{k, stub_lbls[k].as_id()};
                    }
                    mod_.emit_selection_merge(after_exits_lbl.as_id(), spv::SelectionControlMask::None);
                    mod_.emit_switch(exit_id, default_exit_lbl.as_id(), sw_cases);
                    for (uint32_t k = 0u; k < L.exits.size(); ++k) {
                        mod_.emit_label_id(stub_lbls[k]);
                        const uint32_t eb = L.exits[k];
                        if (!lower_block_body(eb)) return false;
                        regs_.flush_block(live_.live_out[eb]);
                        mod_.emit_branch(after_exits_lbl.as_id());
                    }
                    mod_.emit_label_id(default_exit_lbl);
                    mod_.emit_branch(after_exits_lbl.as_id());
                    mod_.emit_label_id(after_exits_lbl);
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
                    if (loop.exit_id_var.valid()) {
                        return false;
                    }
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
    EpilogueMode epilogue_mode_;
    SpvId out_buf_{0u};
    SpvTypeId t_ptr_ssbo_u32_{0u};
    VhMemLower *mem_lower_ = nullptr;
    VhSubgroupLower *subgroup_lower_ = nullptr;
    VhTexLower *tex_lower_ = nullptr;
    VhGfxLower *gfx_lower_ = nullptr;
    VhCfgTranslateStats &stats_;
    SpvId trip_var_{0u};
    SpvId loop_exit_var_{0u};
    std::unordered_map<uint32_t, uint32_t> header_to_loop_;
};

/**
 * Emits the body of a single Valhall CFG inside an already-opened SPIR-V
 * function (`OpFunction` already emitted; caller emits `OpFunctionEnd`).
 */
static bool try_build_dag_topo(const VhCfg &cfg, std::vector<uint32_t> &out_topo) {
    out_topo.clear();
    const uint32_t n = static_cast<uint32_t>(cfg.blocks.size());
    if (n == 0u) return false;
    std::vector<uint8_t> reachable(n, 0u);
    std::vector<uint32_t> stack;
    stack.push_back(0u);
    reachable[0u] = 1u;
    uint32_t num_reach = 0u;
    while (!stack.empty()) {
        const uint32_t u = stack.back();
        stack.pop_back();
        ++num_reach;
        const auto &bb = cfg.blocks[u];
        if (bb.term_kind == VhTermKind::Fallthrough || bb.term_kind == VhTermKind::UncondBranch) {
            const uint32_t v = bb.succ[0];
            if (v < n && !reachable[v]) {
                reachable[v] = 1u;
                stack.push_back(v);
            }
        } else if (bb.term_kind == VhTermKind::CondBranch) {
            for (uint32_t k = 0u; k < 2u; ++k) {
                const uint32_t v = bb.succ[k];
                if (v < n && !reachable[v]) {
                    reachable[v] = 1u;
                    stack.push_back(v);
                }
            }
        }
    }
    std::vector<uint32_t> indeg(n, 0u);
    for (uint32_t u = 0u; u < n; ++u) {
        if (!reachable[u]) continue;
        const auto &bb = cfg.blocks[u];
        if (bb.term_kind == VhTermKind::Fallthrough || bb.term_kind == VhTermKind::UncondBranch) {
            const uint32_t v = bb.succ[0];
            if (v < n) ++indeg[v];
        } else if (bb.term_kind == VhTermKind::CondBranch) {
            const uint32_t v0 = bb.succ[0];
            const uint32_t v1 = bb.succ[1];
            if (v0 < n) ++indeg[v0];
            if (v1 < n && v1 != v0) ++indeg[v1];
        }
    }
    if (indeg[0u] != 0u) return false;
    std::vector<uint32_t> ready;
    ready.reserve(num_reach);
    ready.push_back(0u);
    out_topo.reserve(num_reach);
    size_t head = 0u;
    while (head < ready.size()) {
        const uint32_t u = ready[head++];
        out_topo.push_back(u);
        const auto &bb = cfg.blocks[u];
        if (bb.term_kind == VhTermKind::Fallthrough || bb.term_kind == VhTermKind::UncondBranch) {
            const uint32_t v = bb.succ[0];
            if (v < n && --indeg[v] == 0u) ready.push_back(v);
        } else if (bb.term_kind == VhTermKind::CondBranch) {
            const uint32_t v0 = bb.succ[0];
            const uint32_t v1 = bb.succ[1];
            if (v0 < n && --indeg[v0] == 0u) ready.push_back(v0);
            if (v1 < n && v1 != v0 && --indeg[v1] == 0u) ready.push_back(v1);
        }
    }
    return out_topo.size() == num_reach && !out_topo.empty() && out_topo[0] == 0u;
}

bool emit_cfg_function_body(SpvModule &mod,
                            const VhCfg &cfg,
                            const VhDomInfo &dom,
                            const VhLivenessInfo &live,
                            bool use_reducible,
                            bool init_gfx_state_here,
                            PreloadMode preload_mode,
                            EpilogueMode epilogue_mode,
                            uint64_t pre_mask,
                            bool is_reconciled,
                            SpvId in_buf,
                            SpvId out_buf,
                            SpvTypeId t_u32,
                            SpvTypeId t_ptr_fn_u32,
                            SpvTypeId t_ptr_ssbo_u32,
                            const VhCfgTranslateOptions &opts,
                            VhMemLower *mem_lower,
                            VhSubgroupLower *subgroup_lower,
                            VhTexLower *tex_lower,
                            VhGfxLower *gfx_lower,
                            VhCfgTranslateStats &stats,
                            uint32_t fau_base_override = 0u,
                            uint32_t shader_base_va_word = 0u) {
    (void)mod.emit_label();

    bool use_subgroup_lockstep = false;
    if (opts.stage == VhShaderStage::Compute &&
        subgroup_lower && subgroup_lower->can_use_lockstep_wg_emul() &&
        cfg.blocks.size() > 1u) {
        use_subgroup_lockstep = true;
    }
    std::vector<uint32_t> dag_topo;
    const bool use_dag_topo = !use_reducible && !use_subgroup_lockstep &&
                              !opts.force_state_machine &&
                              dom.loops.empty() && !dom.is_irreducible &&
                              try_build_dag_topo(cfg, dag_topo);

    SpvId state_var{0u};
    SpvId iter_slot_var{0u};
    SpvId cur_bb_var{0u};
    SpvId phase_var{0u};
    SpvId sg_post_op_var{0u}, sg_param_var{0u}, sg_res_var{0u}, sg_loop_k_var{0u};
    SpvId sg_tmp0{0u}, sg_tmp1{0u}, sg_tmp2{0u};
    if (!use_reducible || use_subgroup_lockstep) {
        state_var = mod.emit_function_variable(t_ptr_fn_u32);
        if (opts.debug_symbols) mod.debug_name(state_var, "cfg_state");
    }
    if (use_subgroup_lockstep) {
        iter_slot_var = mod.emit_function_variable(t_ptr_fn_u32);
        cur_bb_var = mod.emit_function_variable(t_ptr_fn_u32);
        phase_var = mod.emit_function_variable(t_ptr_fn_u32);
        sg_post_op_var = mod.emit_function_variable(t_ptr_fn_u32);
        sg_param_var = mod.emit_function_variable(t_ptr_fn_u32);
        sg_res_var = mod.emit_function_variable(t_ptr_fn_u32);
        sg_loop_k_var = mod.emit_function_variable(t_ptr_fn_u32);
        sg_tmp0 = mod.emit_function_variable(t_ptr_fn_u32);
        sg_tmp1 = mod.emit_function_variable(t_ptr_fn_u32);
        sg_tmp2 = mod.emit_function_variable(t_ptr_fn_u32);
    }
    SpvId trip_var{0u};
    if (opts.fuzzer_trip_guard > 0u && ((!use_reducible && !use_dag_topo) || use_subgroup_lockstep || !dom.loops.empty())) {
        trip_var = mod.emit_function_variable(t_ptr_fn_u32);
        if (opts.debug_symbols) mod.debug_name(trip_var, "fuzzer_trip_cnt");
    }
    SpvId loop_exit_var{0u};
    if (use_reducible && !use_subgroup_lockstep) {
        for (const auto &loop : dom.loops) {
            if (loop.exits.size() > 1u) {
                loop_exit_var = mod.emit_function_variable(t_ptr_fn_u32);
                if (opts.debug_symbols) mod.debug_name(loop_exit_var, "loop_exit_id");
                break;
            }
        }
    }

    auto hw_preload_allows = [&](uint8_t reg) noexcept -> bool {
        if (opts.spd_hw_preload_mask == 0u || reg < 48u || reg > 63u) return true;
        return ((opts.spd_hw_preload_mask >> (reg - 48u)) & 1u) != 0u;
    };

    if (opts.stage == VhShaderStage::Fragment || opts.stage == VhShaderStage::Blend) {
        pre_mask |= (1ULL << 59) | (1ULL << 60) | (1ULL << 61);
    } else if (preload_mode == PreloadMode::Vertex) {
        pre_mask |= (1ULL << 59) | (1ULL << 60) | (1ULL << 61) | (1ULL << 62);
    } else if (preload_mode == PreloadMode::Compute) {
        pre_mask |= (0x1FFULL << 55);
    }
    uint64_t effective_cross_mask = live.cross_mask;
    if (use_subgroup_lockstep) {
        effective_cross_mask |= pre_mask;
        for (const auto &insn : cfg.insns) {
            if (insn.dst < 64u) {
                effective_cross_mask |= (1ULL << insn.dst);
                if (insn.dst + 1u < 64u) effective_cross_mask |= (1ULL << (insn.dst + 1u));
            }
            const uint8_t sr = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
            for (uint32_t k = 0u; k < 4u && (sr + k) < 64u; ++k) {
                effective_cross_mask |= (1ULL << (sr + k));
            }
            for (uint32_t i = 0u; i < insn.num_srcs && i < 4u; ++i) {
                if (insn.src[i] < 64u) {
                    effective_cross_mask |= (1ULL << insn.src[i]);
                    if (insn.src[i] + 1u < 64u) effective_cross_mask |= (1ULL << (insn.src[i] + 1u));
                }
            }
        }
    }
    VhHybridRegFile regs(mod, in_buf, t_u32, t_ptr_ssbo_u32, effective_cross_mask, pre_mask,
                         is_reconciled ? fau_base_override : 64u, is_reconciled ? 255u : 63u);
    if (subgroup_lower && subgroup_lower->gl_subgroup_local_id().valid()) {
        regs.set_subgroup_local_id(subgroup_lower->gl_subgroup_local_id());
    }
    if (opts.stage == VhShaderStage::Compute && mem_lower && mem_lower->local_invoc_idx_var().valid()) {
        regs.set_compute_local_idx(mem_lower->local_invoc_idx_var());
    }
    if (shader_base_va_word != 0u) {
        regs.set_shader_base_va_word(shader_base_va_word);
    }
    regs.emit_function_vars(opts.debug_symbols);

    if (mem_lower && (init_gfx_state_here || preload_mode == PreloadMode::Compute)) {
        mem_lower->emit_bda_mode_init();
    }
    if (init_gfx_state_here && gfx_lower) {
        gfx_lower->init_function_state();
    }

    regs.emit_entry_preload(live.live_in[0]);

    if (preload_mode == PreloadMode::Compute && mem_lower) {
        std::array<SpvId, 8> bi;
        mem_lower->emit_compute_builtin_preloads(bi);
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint8_t reg = static_cast<uint8_t>(55u + i);
            if (hw_preload_allows(reg)) {
                regs.set_builtin_preload(reg, bi[i]);
            }
        }
        /* Mali Valhall v11/v12 Vertex-stage shader dispatched via QUEUE_COMPUTE
         * (SPD Stage == 3) preloads r59 with global_invocation_id.x. */
        if (opts.compute_vertex_stage && hw_preload_allows(59u)) {
            regs.set_builtin_preload(59u, bi[5]);
        }
        /* Valhall compute does not assign a builtin to r63; zero it deterministically. */
        if (hw_preload_allows(63u)) {
            regs.set_builtin_preload(63u, mod.const_u32(0u));
        }
    } else if (preload_mode == PreloadMode::Vertex && gfx_lower) {
        SpvId vi{0u};
        SpvId ii{0u};
        gfx_lower->emit_vertex_builtin_preloads(vi, ii);
        /* Note: in Vulkan-hosted IDVS position/varying lowering, r59 holds the
         * per-invocation position/varying buffer offset (0), while r60/r62 carry
         * VertexIndex and r61 carries InstanceIndex. */
        if (hw_preload_allows(59u)) regs.set_builtin_preload(59u, mod.const_u32(0u));
        if (hw_preload_allows(60u)) regs.set_builtin_preload(60u, vi);
        if (hw_preload_allows(61u)) regs.set_builtin_preload(61u, ii);
        if (hw_preload_allows(62u)) regs.set_builtin_preload(62u, vi);
    } else if (preload_mode == PreloadMode::BlendChained && gfx_lower) {
        const auto rt0 = gfx_lower->load_rt0_u32x4();
        for (uint32_t c = 0u; c < 4u; ++c) {
            regs.set_builtin_preload(static_cast<uint8_t>(c), rt0[c]);
        }
        const SpvId cov = gfx_lower->has_sample_mask()
                              ? gfx_lower->emit_frag_sample_mask_u32()
                              : mod.const_u32(0x0000FFFFu);
        if (hw_preload_allows(60u)) regs.set_builtin_preload(60u, cov);
        if (hw_preload_allows(61u)) regs.set_builtin_preload(61u, cov);
    } else if (opts.stage == VhShaderStage::Fragment || opts.stage == VhShaderStage::Blend) {
        /* Mali Valhall v9/v10/v11 fragment entry preloads (verified against Mesa kraid/bifrost):
         *   r57: PrimitiveId (gl_PrimitiveID)
         *   r58: PrimitiveFlags (bit 0 == 0 for front-facing, 1 for back-facing)
         *   r59: PositionXY ((uint16(y) << 16) | uint16(x))
         *   r60: CumulativeCoverage (16-bit coverage mask)
         *   r61: RasterizerCoverage (bits [0:15]) | SampleCentroidId (bits [16:20])
         *   r62..r63: FrameArg (64-bit FBD frame_argument) */
        if (gfx_lower && gfx_lower->has_primitive_id() && hw_preload_allows(57u)) {
            regs.set_builtin_preload(57u, gfx_lower->emit_frag_primitive_id_u32());
        }
        if (gfx_lower && gfx_lower->has_front_facing() && hw_preload_allows(58u)) {
            regs.set_builtin_preload(58u, gfx_lower->emit_frag_front_facing_u32());
        }
        if (gfx_lower && gfx_lower->has_frag_coord() && hw_preload_allows(59u)) {
            regs.set_builtin_preload(59u, gfx_lower->emit_frag_pos_xy_u32());
        }
        const SpvId cov = (gfx_lower && gfx_lower->has_sample_mask())
                              ? gfx_lower->emit_frag_sample_mask_u32()
                              : mod.const_u32(0x0000FFFFu);
        if (hw_preload_allows(60u)) regs.set_builtin_preload(60u, cov);
        if (hw_preload_allows(61u)) regs.set_builtin_preload(61u, cov);
        /* Mali Valhall fragment entry preloads r62-r63 with FBD 64-bit frame_argument
         * (used by PanVK for gl_Layer / cubemap face & array slice index). */
        if (opts.fs_frame_arg_fau_offset_words != 0u && in_buf.valid()) {
            const uint64_t need6263 = live.live_in[0] | effective_cross_mask;
            if (((need6263 >> 62) & 1ULL) && hw_preload_allows(62u)) {
                const SpvId idxs[2] = {mod.const_u32(0u), mod.const_u32(opts.fs_frame_arg_fau_offset_words + 0u)};
                const SpvId ptr = mod.emit_access_chain(t_ptr_ssbo_u32, in_buf, idxs);
                regs.set_builtin_preload(62u, mod.emit_load(t_u32, ptr));
            }
            if (((need6263 >> 63) & 1ULL) && hw_preload_allows(63u)) {
                const SpvId idxs[2] = {mod.const_u32(0u), mod.const_u32(opts.fs_frame_arg_fau_offset_words + 1u)};
                const SpvId ptr = mod.emit_access_chain(t_ptr_ssbo_u32, in_buf, idxs);
                regs.set_builtin_preload(63u, mod.emit_load(t_u32, ptr));
            }
        }
    }

    if (trip_var.valid() && use_reducible && !use_subgroup_lockstep) {
        mod.emit_store(trip_var, mod.const_u32(0u));
    }

    CfgSpirvEmitter emitter(mod, cfg, dom, live, regs, opts, epilogue_mode, out_buf,
                            t_ptr_ssbo_u32, mem_lower, subgroup_lower, tex_lower, gfx_lower,
                            stats);
    const bool ok = use_subgroup_lockstep
                        ? emitter.emit_subgroup_lockstep_state_machine(state_var, trip_var,
                                                                       iter_slot_var,
                                                                       cur_bb_var, phase_var,
                                                                       sg_post_op_var, sg_param_var,
                                                                       sg_res_var, sg_loop_k_var,
                                                                       sg_tmp0, sg_tmp1, sg_tmp2)
                        : (use_reducible ? emitter.emit_reducible(trip_var, loop_exit_var)
                                         : (use_dag_topo ? emitter.emit_dag_topo(state_var, dag_topo)
                                                         : emitter.emit_state_machine(state_var, trip_var)));
    if (!ok) return false;

    stats.num_func_vars += regs.num_func_vars();
    stats.num_ssa_forwards += regs.num_ssa_forwards();
    stats.num_loads += regs.num_loads_emitted();
    stats.num_stores += regs.num_stores_emitted();
    return true;
}

}  // namespace

VhCfgStatus vh_translate_shader_cfg(const uint64_t *words,
                                    size_t word_count,
                                    const VhCfgTranslateOptions &opts,
                                    std::vector<uint32_t> &out_spirv,
                                    VhCfgTranslateStats *out_stats,
                                    VhCfgDiag *out_diag) {
    out_spirv.clear();
    VhCfgTranslateStats stats{};

    const bool is_compute = (opts.stage == VhShaderStage::Compute);
    const bool is_reconciled = !is_compute || (opts.abi_mode == VhComputeAbiMode::VulkendReconciled);
    const bool has_secondary = (opts.secondary_words != nullptr && opts.secondary_word_count > 0u &&
                                (opts.stage == VhShaderStage::Vertex ||
                                 opts.stage == VhShaderStage::Fragment));

    // Pass 1: Decode & CFG discovery (primary + optional IDVS varying or blend epilogue)
    VhCfg primary_cfg{};
    const VhCfgStatus p1 = vh_build_cfg(words, word_count, opts.gpu_arch, primary_cfg, out_diag);
    if (p1 != VhCfgStatus::Ok) {
        return p1;
    }
    const bool strict_compute_gfx = (opts.abi_mode != VhComputeAbiMode::ProbeTest && opts.enable_bda_xlate_hook);
    const bool allow_mem_ops = (opts.stage != VhShaderStage::Compute) || (opts.abi_mode != VhComputeAbiMode::ProbeTest);
    const VhCfgStatus op_st = validate_supported_ops(primary_cfg, opts.stage, strict_compute_gfx, allow_mem_ops, out_diag);
    if (op_st != VhCfgStatus::Ok) {
        return op_st;
    }

    VhCfg secondary_cfg{};
    const VhCfg *sec_cfg_ptr = nullptr;
    if (has_secondary) {
        const VhCfgStatus p1s = vh_build_cfg(
            opts.secondary_words, opts.secondary_word_count, opts.gpu_arch, secondary_cfg, out_diag);
        if (p1s != VhCfgStatus::Ok) {
            return p1s;
        }
        const VhCfgStatus op_sts = validate_supported_ops(secondary_cfg, opts.stage, strict_compute_gfx, allow_mem_ops, out_diag);
        if (op_sts != VhCfgStatus::Ok) {
            return op_sts;
        }
        sec_cfg_ptr = &secondary_cfg;
    }

    // Pass 2A: Cooper-Harvey-Kennedy Dom/PostDom + Natural Loops + Synthetic Latches
    VhDomInfo primary_dom{};
    vh_compute_dom_info(primary_cfg, primary_dom);
    vh_insert_synthetic_latches(primary_cfg, primary_dom);

    VhDomInfo secondary_dom{};
    if (has_secondary) {
        vh_compute_dom_info(secondary_cfg, secondary_dom);
        vh_insert_synthetic_latches(secondary_cfg, secondary_dom);
    }

    stats.num_blocks = static_cast<uint32_t>(primary_cfg.blocks.size() +
                                             (has_secondary ? secondary_cfg.blocks.size() : 0u));
    stats.num_natural_loops = static_cast<uint32_t>(primary_dom.loops.size() +
                                                    (has_secondary ? secondary_dom.loops.size() : 0u));
    stats.num_synthetic_latches = primary_dom.synthetic_latches_inserted +
                                  (has_secondary ? secondary_dom.synthetic_latches_inserted : 0u);
    stats.is_irreducible = primary_dom.is_irreducible ||
                           (has_secondary && secondary_dom.is_irreducible);

    // Pass 3: 64-bit bitmask liveness
    VhLivenessInfo primary_live{};
    uint64_t primary_out_mask = 0ULL;
    uint64_t primary_pre_mask = 0ULL;
    if (is_compute) {
        primary_out_mask = is_reconciled ? 0ULL : opts.output_reg_mask;
        primary_pre_mask = is_reconciled ? 0ULL : opts.spd_preload_mask;
    } else if (opts.stage == VhShaderStage::Vertex) {
        primary_out_mask = 0xFULL;
        primary_pre_mask = (1ULL << 59u) | (1ULL << 60u) | (1ULL << 61u) | (1ULL << 62u);
    } else {
        primary_out_mask = 0xFULL;
        primary_pre_mask = 0ULL;
    }
    vh_compute_liveness(primary_cfg, primary_out_mask, primary_pre_mask, primary_live);
    stats.cross_mask = primary_live.cross_mask;

    VhLivenessInfo secondary_live{};
    uint64_t secondary_pre_mask = 0ULL;
    if (has_secondary) {
        const uint64_t sec_out_mask = (opts.stage == VhShaderStage::Fragment) ? 0xFULL : 0ULL;
        secondary_pre_mask = (opts.stage == VhShaderStage::Vertex)
                                 ? ((1ULL << 59u) | (1ULL << 60u) | (1ULL << 61u) | (1ULL << 62u))
                                 : (0xFULL | (1ULL << 60u) | (1ULL << 61u));
        vh_compute_liveness(secondary_cfg, sec_out_mask, secondary_pre_mask, secondary_live);
        stats.cross_mask |= secondary_live.cross_mask;
    }

    ReducibleDryRun dry_primary(primary_cfg, primary_dom);
    const bool primary_reducible = !opts.force_state_machine && dry_primary.check();
    bool secondary_reducible = true;
    if (has_secondary) {
        ReducibleDryRun dry_secondary(secondary_cfg, secondary_dom);
        secondary_reducible = !opts.force_state_machine && dry_secondary.check();
    }

    // Optional fast-pass pre-check: avoid BDA emulation when resources map directly to Vulkan descriptors
    const bool use_direct_fastpath = is_reconciled && opts.enable_direct_desc_fastpath;
    VhDirectDescPlan direct_plan{};
    if (use_direct_fastpath) {
        const uint32_t base_b = opts.descriptor_layout.srt_ssbo_base_binding;
        const uint32_t avail = (base_b < 16u) ? (16u - base_b) : 0u;
        const uint32_t req_cap = opts.descriptor_layout.srt_ssbo_count
                                     ? opts.descriptor_layout.srt_ssbo_count
                                     : opts.srt_ssbo_count;
        const uint32_t max_ssbos = std::min<uint32_t>(req_cap, avail);
        const uint32_t sec_fau_off = (opts.stage == VhShaderStage::Vertex)
                                         ? opts.idvs_vary_fau_offset_words
                                         : 0u;
        direct_plan = vh_run_direct_desc_precheck(primary_cfg, sec_cfg_ptr, opts.stage,
                                                  max_ssbos, sec_fau_off);
    }
    VhTexScanResult tex_scan = vh_scan_tex_usage(primary_cfg, opts.tex_msaa_mask);
    if (has_secondary) {
        merge_tex_scan(tex_scan, vh_scan_tex_usage(secondary_cfg, opts.tex_msaa_mask));
    }
    const bool eff_frag_use_bda_tex = opts.frag_use_bda_tex && tex_scan.has_tex_ops;
    const bool eff_vs_use_bda_attr = opts.vs_use_bda_attr && (opts.stage == VhShaderStage::Vertex);
    const bool direct_zero_bda = use_direct_fastpath && !direct_plan.needs_bda &&
                                 !eff_frag_use_bda_tex && !eff_vs_use_bda_attr;
    const bool eff_enable_bda_hook = opts.enable_bda_xlate_hook && !direct_zero_bda;
    const bool eff_enable_gpu_desc_walk = opts.enable_gpu_desc_walk && !direct_zero_bda && !opts.mmu_mode_relaxed;

    // Pre-scan memory, subgroup, texture, and graphics interface usage
    const bool is_vertex_stage = (opts.stage == VhShaderStage::Vertex);
    VhMemScanResult mem_scan{};
    if (is_reconciled) {
        mem_scan = vh_scan_mem_usage(primary_cfg, opts.srt_ssbo_count, opts.wls_size_bytes,
                                     opts.tls_size_bytes, eff_enable_bda_hook,
                                     is_compute, is_vertex_stage,
                                     eff_frag_use_bda_tex, eff_vs_use_bda_attr);
        if (has_secondary) {
            merge_mem_scan(mem_scan,
                           vh_scan_mem_usage(secondary_cfg, opts.srt_ssbo_count, 0u, 0u,
                                             eff_enable_bda_hook,
                                             is_compute, is_vertex_stage,
                                             eff_frag_use_bda_tex, eff_vs_use_bda_attr));
        }
        if (use_direct_fastpath) {
            mem_scan.used_ssbo_mask |= direct_plan.used_direct_ssbo_mask;
            if (direct_zero_bda) {
                mem_scan.uses_bda = false;
                mem_scan.uses_bda_store = false;
                mem_scan.uses_bda_tex = false;
                mem_scan.uses_bda_tex_single = false;
                mem_scan.uses_bda_tex_samp = false;
                mem_scan.uses_tex_dir_lookup = false;
                mem_scan.uses_ld_tex_unpack = false;
                mem_scan.uses_st_cvt = false;
                mem_scan.uses_srt_dir_ea = false;
                mem_scan.uses_subword_bda_store = false;
            }
        }
    }

    VhSubgroupScanResult subgroup_scan = vh_scan_subgroup_usage(primary_cfg);
    if (has_secondary) {
        merge_subgroup_scan(subgroup_scan, vh_scan_subgroup_usage(secondary_cfg));
    }



    VhGfxScanResult gfx_scan{};
    if (!is_compute) {
        gfx_scan = vh_scan_gfx_usage(primary_cfg, sec_cfg_ptr, opts.stage, opts.gpu_arch,
                                     tex_scan.var_tex_loc_mask, eff_vs_use_bda_attr);
        // P6.1 (v220): vh_scan_mem_usage is now stage- and mode-aware, so only
        // shaders that actually execute BDA texture/attribute/memory ops set uses_bda.
        if (eff_frag_use_bda_tex && tex_scan.has_tex_ops) {
            mem_scan.uses_bda = true;
        }
    }
    if (is_reconciled && eff_enable_gpu_desc_walk && eff_enable_bda_hook &&
        (mem_scan.uses_bda || mem_scan.used_ssbo_mask != 0u ||
         mem_scan.uses_bda_store || mem_scan.uses_bda_tex ||
         mem_scan.bda_op_count > 0u)) {
        mem_scan.uses_bda = true;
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
    std::unique_ptr<VhSubgroupLower> subgroup_lower;
    std::unique_ptr<VhTexLower> tex_lower;
    std::unique_ptr<VhGfxLower> gfx_lower;

    if (is_reconciled) {
        const bool synth_short = is_compute && (!opts.enable_bda_xlate_hook && primary_cfg.insns.size() <= 16u && opts.srt_ssbo_count > 0u);
        const uint32_t fau_override = is_compute
                                          ? 0xFFFFFFFFu
                                          : ((opts.stage == VhShaderStage::Fragment ||
                                              opts.stage == VhShaderStage::Blend)
                                                 ? 1u
                                                 : 0u);
        const uint32_t eff_ssbo_cnt = use_direct_fastpath
                                          ? std::max<uint32_t>(opts.srt_ssbo_count, static_cast<uint32_t>(direct_plan.pka_slots.size()))
                                          : opts.srt_ssbo_count;
        mem_lower = std::make_unique<VhMemLower>(
            mod, opts.descriptor_layout, mem_scan, eff_ssbo_cnt,
            is_compute ? opts.wls_size_bytes : 0u,
            is_compute ? opts.tls_size_bytes : 0u,
            synth_short, opts.debug_symbols, is_compute, fau_override,
            eff_frag_use_bda_tex, eff_vs_use_bda_attr,
            eff_enable_gpu_desc_walk && eff_enable_bda_hook,
            opts.enable_bda_tlb && eff_enable_bda_hook,
            /* P7.2a (v157): allow subgroup BDA broadcast in Compute and Vertex stages (no helper invocations). */
            opts.enable_bda_tlb_subgroup && eff_enable_bda_hook &&
                (is_compute || opts.stage == VhShaderStage::Vertex),
            use_direct_fastpath ? &direct_plan : nullptr,
            opts.mmu_mode_relaxed);
        if (is_compute) {
            const uint32_t total_wg =
                (opts.workgroup_size[0] ? opts.workgroup_size[0] : 1u) *
                (opts.workgroup_size[1] ? opts.workgroup_size[1] : 1u) *
                (opts.workgroup_size[2] ? opts.workgroup_size[2] : 1u);
            mem_lower->set_single_thread_wg(total_wg == 1u);
        }
        if (use_direct_fastpath && opts.direct_pka_aligned4 && !direct_plan.pka_off_fau_overflow) {
            mem_lower->set_direct_pka_aligned4(true);
        }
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

    if (subgroup_scan.uses_subgroup) {
        const SpvId comp_lidx = (is_compute && mem_lower) ? mem_lower->local_invoc_idx_var() : SpvId{0u};
        const uint32_t total_wg = is_compute
            ? ((opts.workgroup_size[0] ? opts.workgroup_size[0] : 1u) *
               (opts.workgroup_size[1] ? opts.workgroup_size[1] : 1u) *
               (opts.workgroup_size[2] ? opts.workgroup_size[2] : 1u))
            : 0u;
        subgroup_lower = std::make_unique<VhSubgroupLower>(
            mod, subgroup_scan, opts.debug_symbols,
            opts.stage == VhShaderStage::Fragment || opts.stage == VhShaderStage::Blend,
            comp_lidx, total_wg);
        subgroup_lower->declare_builtins(iface);
    }

    const bool bda_handles_compute_tex = is_compute && is_reconciled && mem_scan.uses_bda;
    const bool bda_handles_frag_tex = !is_compute && is_reconciled && eff_frag_use_bda_tex;
    if (!bda_handles_frag_tex &&
        ((tex_scan.uses_tex && (!bda_handles_compute_tex || tex_scan.uses_sampler)) ||
         (!bda_handles_compute_tex && (tex_scan.has_tex_ops || tex_scan.uses_storage_img)))) {
        const bool is_frag = (opts.stage == VhShaderStage::Fragment ||
                              opts.stage == VhShaderStage::Blend);
        tex_lower = std::make_unique<VhTexLower>(
            mod, opts.descriptor_layout, tex_scan, is_frag, opts.debug_symbols,
            opts.tex_msaa_mask, opts.tex_msaa_log2, opts.tex_uint_mask);
        tex_lower->declare_descriptors(iface);
    }

    if (!is_compute) {
        gfx_lower = std::make_unique<VhGfxLower>(
            mod, opts.stage, opts.gpu_arch, opts.rt_count, gfx_scan, opts.debug_symbols,
            opts.early_fragment_tests, opts.idvs_screen_space_pos,
            opts.idvs_depth_clamp_enable, opts.idvs_meta_fau_offset_words,
            opts.idvs_frag_var_f16_mask, opts.idvs_frag_var_mixed_flat_mask, in_buf, t_ptr_ssbo_u32, opts.frag_rt_uint_mask,
            opts.frag_rt_swizzle);
        gfx_lower->declare_stage_interface(iface);
        if (mem_lower) {
            VhGfxLower *gl_ptr = gfx_lower.get();
            mem_lower->set_var_in_loader([gl_ptr](uint32_t loc) {
                return gl_ptr->load_varying_vec4(loc);
            });
        }
        if (tex_lower && (opts.stage == VhShaderStage::Fragment ||
                          opts.stage == VhShaderStage::Blend)) {
            VhGfxLower *gfx_raw = gfx_lower.get();
            tex_lower->set_varying_fetcher(
                [gfx_raw](uint32_t loc, bool) -> SpvId { return gfx_raw->load_varying_vec4(loc); });
        }
        if (mem_lower && opts.stage == VhShaderStage::Vertex) {
            VhGfxLower *gfx_raw = gfx_lower.get();
            mem_lower->set_idvs_output_writer(
                [gfx_raw](bool is_pos_buf, uint32_t byte_off, uint32_t xfer_bytes, const SpvId words[4]) {
                    gfx_raw->emit_idvs_buf_store(is_pos_buf, byte_off, xfer_bytes, words);
                });
        }
    }

    // Emit functions (single-pass inside %main, or chained helpers %fn_pos+%fn_var / %fn_frag+%fn_blend)
    SpvId main_fn{0u};
    if (has_secondary) {
        const bool is_vs = (opts.stage == VhShaderStage::Vertex);
        const SpvId fn_primary = mod.emit_function(t_void, spv::FunctionControlMask::None, t_fn.as_id());
        if (opts.debug_symbols) mod.debug_name(fn_primary, is_vs ? "fn_pos" : "fn_frag");
        if (gfx_lower) gfx_lower->set_in_varying_pass(false);
        if (mem_lower && is_vs) mem_lower->set_srt_dir_offset(VhMemLower::kVsSrtDirOffset);
        const bool ok1 = emit_cfg_function_body(
            mod, primary_cfg, primary_dom, primary_live, primary_reducible, false,
            is_vs ? PreloadMode::Vertex : PreloadMode::Fragment,
            is_vs ? EpilogueMode::VertexExit : EpilogueMode::FragmentPrepareBlend,
            primary_pre_mask, is_reconciled, in_buf, out_buf, t_u32, t_ptr_fn_u32, t_ptr_ssbo_u32,
            opts, mem_lower.get(), subgroup_lower.get(), tex_lower.get(), gfx_lower.get(), stats,
            0u, (is_vs && opts.idvs_meta_fau_offset_words != 0u) ? (opts.idvs_meta_fau_offset_words + 2u) : 0u);
        if (!ok1) {
            set_diag(out_diag, 0u, VH_OP_INVALID, "SPIR-V primary helper emission failed");
            return VhCfgStatus::ErrInternal;
        }
        mod.emit_function_end();

        const SpvId fn_secondary = mod.emit_function(t_void, spv::FunctionControlMask::None, t_fn.as_id());
        if (opts.debug_symbols) mod.debug_name(fn_secondary, is_vs ? "fn_var" : "fn_blend");
        if (gfx_lower) gfx_lower->set_in_varying_pass(is_vs);
        if (mem_lower && is_vs) {
            mem_lower->set_srt_dir_offset(VhMemLower::kVarySrtDirOffset);
            mem_lower->set_fau_word_offset(opts.idvs_vary_fau_offset_words);
        }
        const bool ok2 = emit_cfg_function_body(
            mod, secondary_cfg, secondary_dom, secondary_live, secondary_reducible, false,
            is_vs ? PreloadMode::Vertex : PreloadMode::BlendChained,
            is_vs ? EpilogueMode::BareReturn : EpilogueMode::BlendExit,
            secondary_pre_mask, is_reconciled, in_buf, out_buf, t_u32, t_ptr_fn_u32, t_ptr_ssbo_u32,
            opts, mem_lower.get(), subgroup_lower.get(), tex_lower.get(), gfx_lower.get(), stats,
            is_vs ? opts.idvs_vary_fau_offset_words : 0u,
            (is_vs && opts.idvs_meta_fau_offset_words != 0u) ? (opts.idvs_meta_fau_offset_words + 4u) : 0u);
        if (!ok2) {
            set_diag(out_diag, 0u, VH_OP_INVALID, "SPIR-V secondary helper emission failed");
            return VhCfgStatus::ErrInternal;
        }
        mod.emit_function_end();

        main_fn = mod.emit_function(t_void, spv::FunctionControlMask::None, t_fn.as_id());
        if (opts.debug_symbols) mod.debug_name(main_fn, "main");
        (void)mod.emit_label();
        if (mem_lower) mem_lower->emit_bda_mode_init();
        if (gfx_lower) gfx_lower->init_function_state();
        (void)mod.emit_function_call(t_void, fn_primary, {});
        (void)mod.emit_function_call(t_void, fn_secondary, {});
        if (is_vs && gfx_lower) gfx_lower->emit_vertex_vary_flush();
        mod.emit_return();
        mod.emit_function_end();
    } else {
        main_fn = mod.emit_function(t_void, spv::FunctionControlMask::None, t_fn.as_id());
        if (opts.debug_symbols) mod.debug_name(main_fn, "main");
        PreloadMode pmode = PreloadMode::Compute;
        EpilogueMode emode = is_reconciled ? EpilogueMode::BareReturn : EpilogueMode::ComputeProbe;
        if (opts.stage == VhShaderStage::Vertex) {
            pmode = PreloadMode::Vertex;
            emode = EpilogueMode::VertexExit;
            if (gfx_lower && opts.is_varying_only) {
                gfx_lower->set_in_varying_pass(true);
            }
            if (mem_lower) {
                mem_lower->set_srt_dir_offset(opts.is_varying_only ? VhMemLower::kVarySrtDirOffset
                                                                   : VhMemLower::kVsSrtDirOffset);
            }
        } else if (opts.stage == VhShaderStage::Fragment) {
            pmode = PreloadMode::Fragment;
            emode = EpilogueMode::FragmentExit;
        } else if (opts.stage == VhShaderStage::Blend) {
            pmode = PreloadMode::Fragment;
            emode = EpilogueMode::BlendExit;
        }
        const uint32_t single_base_va_word =
            ((opts.stage == VhShaderStage::Vertex || opts.stage == VhShaderStage::Compute) &&
             opts.idvs_meta_fau_offset_words != 0u)
                ? (opts.idvs_meta_fau_offset_words + (opts.is_varying_only ? 4u : 2u))
                : 0u;
        const bool ok = emit_cfg_function_body(
            mod, primary_cfg, primary_dom, primary_live, primary_reducible, !is_compute,
            pmode, emode, primary_pre_mask, is_reconciled, in_buf, out_buf, t_u32, t_ptr_fn_u32,
            t_ptr_ssbo_u32, opts, mem_lower.get(), subgroup_lower.get(), tex_lower.get(),
            gfx_lower.get(), stats, 0u, single_base_va_word);
        if (!ok) {
            set_diag(out_diag, 0u, VH_OP_INVALID, "SPIR-V CFG emission failed (OOM or lowering error)");
            return VhCfgStatus::ErrInternal;
        }
        mod.emit_function_end();
    }

    // Entry point & stage execution modes
    spv::ExecutionModel exec_model = spv::ExecutionModel::GLCompute;
    if (opts.stage == VhShaderStage::Vertex) {
        exec_model = spv::ExecutionModel::Vertex;
    } else if (opts.stage == VhShaderStage::Fragment || opts.stage == VhShaderStage::Blend) {
        exec_model = spv::ExecutionModel::Fragment;
    }
    mod.emit_entry_point(exec_model, main_fn, "main", iface);
    if (is_compute) {
        const uint32_t ls[3] = {
            opts.workgroup_size[0] ? opts.workgroup_size[0] : 1u,
            opts.workgroup_size[1] ? opts.workgroup_size[1] : 1u,
            opts.workgroup_size[2] ? opts.workgroup_size[2] : 1u,
        };
        mod.emit_execution_mode(main_fn, spv::ExecutionMode::LocalSize, ls);
    } else if (gfx_lower) {
        gfx_lower->emit_execution_modes(main_fn);
    }
    if (opts.emit_float_controls) {
        const uint32_t w32[1] = {32u};
        if (opts.spd_ftz_mode != 0u) {
            mod.require_capability(spv::Capability::DenormFlushToZero);
            mod.emit_execution_mode(main_fn, spv::ExecutionMode::DenormFlushToZero, w32);
        } else {
            mod.require_capability(spv::Capability::DenormPreserve);
            mod.emit_execution_mode(main_fn, spv::ExecutionMode::DenormPreserve, w32);
        }
        if (!opts.spd_suppress_nan && !opts.spd_suppress_inf) {
            mod.require_capability(spv::Capability::SignedZeroInfNanPreserve);
            mod.emit_execution_mode(main_fn, spv::ExecutionMode::SignedZeroInfNanPreserve, w32);
        }
    }

    // Pass 6: Finalize & optional out-of-process spirv-val
    if (!mod.finalize(out_spirv)) {
        set_diag(out_diag, 0u, VH_OP_INVALID, "SpvModule::finalize exceeded arena or 16 MB limit");
        return VhCfgStatus::ErrLimitExceeded;
    }

    if (mem_lower) {
        stats.uses_bda = mem_lower->uses_bda();
        stats.uses_bda_store = mem_lower->uses_bda_store();
        stats.uses_wls = mem_lower->uses_wls();
        stats.uses_tls = mem_lower->uses_tls();
        stats.used_ssbo_mask = mem_lower->used_ssbo_mask();
    }
    if (tex_lower) {
        stats.used_texture_mask = tex_lower->used_texture_mask();
        stats.used_sampler_mask = tex_lower->used_sampler_mask();
        stats.used_storage_img_mask = tex_lower->used_storage_img_mask();
    }
    if (gfx_lower) {
        stats.uses_discard = gfx_lower->uses_discard();
        stats.writes_frag_depth = gfx_lower->writes_frag_depth();
        stats.skips_color_outputs = gfx_lower->skips_color_outputs();
        stats.frag_written_rt_mask = gfx_lower->frag_written_rt_mask();
    }
    if (use_direct_fastpath) {
        stats.direct_desc_tier = direct_plan.tier;
        if (direct_plan.eligible_direct_pka) {
            stats.direct_pka_slot_count = static_cast<uint8_t>(std::min<size_t>(direct_plan.pka_slots.size(), 16u));
            for (uint32_t i = 0u; i < stats.direct_pka_slot_count; ++i) {
                stats.direct_pka_fau_words[i] = direct_plan.pka_slots[i].fau_word_idx;
            }
            if (opts.direct_pka_aligned4 && !direct_plan.pka_off_fau_overflow) {
                stats.direct_pka_off_count = static_cast<uint8_t>(std::min<size_t>(direct_plan.pka_off_fau_words.size(), 32u));
                for (uint32_t i = 0u; i < stats.direct_pka_off_count; ++i) {
                    stats.direct_pka_off_fau_words[i] = direct_plan.pka_off_fau_words[i];
                }
            }
        }
    }
    if (out_stats) *out_stats = stats;

    if (opts.validate_spirv) {
        if (const char *inj = std::getenv("VALHALL2SPIRV_TEST_INJECT_VAL_FAILURE")) {
            if (inj[0] == '1' && out_spirv.size() >= 6u && out_spirv.back() == 0x00010038u) {
                // Inject a duplicate OpReturn right before OpFunctionEnd so spirv-dis succeeds
                // while spirv-val rejects the module with a real validation diagnostic.
                out_spirv.back() = 0x000100FDu;
                out_spirv.push_back(0x00010038u);
            }
        }
        SpvValidateReport vr = validate_spirv_out_of_process(
            out_spirv.data(), out_spirv.size(), opts.diag_sink, mod.last_valhall_pc_bytes());
        if (vr.status == SpvValidateStatus::SkippedNotFound) {
            const char *strict_env = std::getenv("PANTHOR_STRICT_EMU");
            const char *req_env = std::getenv("VALHALL2SPIRV_REQUIRE_SPIRV_VAL");
            const bool require_val =
                (strict_env && strict_env[0] == '1') || (req_env && req_env[0] == '1');
            if (require_val) {
                std::fprintf(stderr,
                             "[EMU_FAIL_LOUD] [SPIRV_VAL_MISSING] spirv-val not found in PATH or build_env\n");
                set_diag(out_diag, 0u, VH_OP_INVALID,
                         "spirv-val not found in PATH or build_env (required in strict/test mode)");
                return VhCfgStatus::ErrInternal;
            }
            static bool warned_missing_spv_val = false;
            if (!warned_missing_spv_val) {
                warned_missing_spv_val = true;
                std::fprintf(stderr,
                             "[valhall2spirv] WARNING: spirv-val not found in PATH or build_env; skipping debug SPIR-V validation\n");
            }
        } else if (vr.status == SpvValidateStatus::InvalidSpirv ||
                   vr.status == SpvValidateStatus::SpawnError) {
            std::string msg = vr.validator_stderr;
            if (!vr.disassembly.empty()) {
                msg += "\n--- spirv-dis ---\n" + vr.disassembly;
            }
            set_diag(out_diag, 0u, VH_OP_INVALID, msg.c_str());
            return VhCfgStatus::ErrInternal;
        }
    }

    if (opts.diag_sink && opts.diag_sink->emit) {
        char info_buf[256];
        std::snprintf(info_buf, sizeof(info_buf),
                      "valhall2spirv: structurization stats: blocks=%u natural_loops=%u "
                      "reducible_selections=%u reducible_loops=%u irreducible_fallbacks=%u "
                      "ssa_forwards=%u func_vars=%u spirv_words=%zu",
                      stats.num_blocks, stats.num_natural_loops,
                      stats.num_reducible_selections, stats.num_reducible_loops,
                      stats.num_irreducible_fallbacks, stats.num_ssa_forwards,
                      stats.num_func_vars, out_spirv.size());
        opts.diag_sink->emit(opts.diag_sink->user_data, VULKEND_DIAG_INFO, 0u, info_buf);
    }

    return VhCfgStatus::Ok;
}

VhCfgStatus vh_translate_compute_cfg(const uint64_t *words,
                                     size_t word_count,
                                     const VhCfgTranslateOptions &opts,
                                     std::vector<uint32_t> &out_spirv,
                                     VhCfgTranslateStats *out_stats,
                                     VhCfgDiag *out_diag) {
    VhCfgTranslateOptions copts = opts;
    copts.stage = VhShaderStage::Compute;
    return vh_translate_shader_cfg(words, word_count, copts, out_spirv, out_stats, out_diag);
}

}  // namespace v2s

extern "C" int vh_translate_vulkend_shader_c(const vulkend_shader_request_t *req,
                                             vulkend_spirv_output_t *out) {
    if (!req || !out || !req->code || req->code_bytes == 0u || (req->code_bytes % 8u) != 0u) {
        return -1;
    }
    if (req->secondary_code && req->secondary_bytes > 0u && (req->secondary_bytes % 8u) != 0u) {
        out->status = VULKEND_TRANSLATE_ERR_ILLEGAL_ENC;
        out->illegal_encoding = true;
        return -3;
    }

    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = static_cast<uint8_t>((req->gpu_arch >= 9u && req->gpu_arch <= 14u) ? req->gpu_arch : 11u);
    switch (req->stage) {
        case VULKEND_STAGE_COMPUTE:
        case VULKEND_STAGE_PILOT:
            opts.stage = v2s::VhShaderStage::Compute;
            break;
        case VULKEND_STAGE_VERTEX:
            opts.stage = v2s::VhShaderStage::Vertex;
            break;
        case VULKEND_STAGE_VARYING:
            opts.stage = v2s::VhShaderStage::Vertex;
            opts.is_varying_only = true;
            break;
        case VULKEND_STAGE_FRAGMENT:
            opts.stage = v2s::VhShaderStage::Fragment;
            break;
        case VULKEND_STAGE_BLEND:
            opts.stage = v2s::VhShaderStage::Blend;
            break;
        default:
            out->status = VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP;
            return -2;
    }
    opts.rt_count = req->rt_count ? req->rt_count : 1u;
    if (req->secondary_code && req->secondary_bytes > 0u) {
        opts.secondary_words = reinterpret_cast<const uint64_t *>(req->secondary_code);
        opts.secondary_word_count = req->secondary_bytes / 8u;
    }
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
    opts.early_fragment_tests = req->early_fragment_tests;
    opts.idvs_screen_space_pos = req->idvs_screen_space_pos;
    opts.idvs_depth_clamp_enable = req->idvs_depth_clamp_enable;
    opts.idvs_vary_fau_offset_words = req->idvs_vary_fau_offset_words;
    opts.idvs_meta_fau_offset_words = req->idvs_meta_fau_offset_words;
    opts.fs_frame_arg_fau_offset_words = req->fs_frame_arg_fau_offset_words;
    opts.idvs_frag_var_f16_mask = req->idvs_frag_var_f16_mask;
    opts.idvs_frag_var_mixed_flat_mask = req->idvs_frag_var_mixed_flat_mask;
    opts.frag_rt_uint_mask = req->frag_rt_uint_mask;
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint16_t s = req->frag_rt_swizzle[i];
        opts.frag_rt_swizzle[i] = s ? static_cast<uint16_t>(s & 0xFFFu) : 0x688u;
    }
    opts.frag_use_bda_tex = req->frag_use_bda_tex;
    opts.tex_msaa_mask = req->tex_msaa_mask;
    std::memcpy(opts.tex_msaa_log2.data(), req->tex_msaa_log2, sizeof(opts.tex_msaa_log2));
    opts.tex_uint_mask = req->tex_uint_mask;
    opts.vs_use_bda_attr = req->vs_use_bda_attr;
    opts.compute_vertex_stage = req->compute_vertex_stage;
    opts.spd_hw_preload_mask = static_cast<uint16_t>(req->spd_preload_mask & 0xFFFFu);
    opts.spd_ftz_mode = static_cast<uint8_t>(req->spd_ftz_mode & 3u);
    opts.spd_suppress_nan = req->spd_suppress_nan;
    opts.spd_suppress_inf = req->spd_suppress_inf;
    opts.emit_float_controls = req->emit_float_controls;
    opts.enable_gpu_desc_walk = req->enable_gpu_desc_walk;
    opts.enable_bda_tlb = req->enable_bda_tlb;
    opts.enable_bda_tlb_subgroup = req->enable_bda_tlb_subgroup;
    opts.enable_direct_desc_fastpath = req->enable_direct_desc_fastpath;
    if (const char *ddenv = std::getenv("VULKEND_DIRECT_DESC_FASTPATH")) {
        if (ddenv[0] == '0') opts.enable_direct_desc_fastpath = false;
    }
    opts.direct_pka_aligned4 = req->direct_pka_aligned4 && opts.enable_direct_desc_fastpath;
    if (const char *aenv = std::getenv("VULKEND_DIRECT_PKA_ALIGNED4")) {
        if (aenv[0] == '0') opts.direct_pka_aligned4 = false;
    }
    opts.mmu_mode_relaxed = req->mmu_mode_relaxed;
    opts.diag_sink = req->diag_sink;
    if (const char *venv = std::getenv("VALHALL2SPIRV_VALIDATE_SPIRV")) {
        if (venv[0] == '1') opts.validate_spirv = true;
        else if (venv[0] == '0') opts.validate_spirv = false;
    }

    std::vector<uint32_t> spv;
    v2s::VhCfgTranslateStats stats{};
    v2s::VhCfgDiag diag{};
    const v2s::VhCfgStatus st = v2s::vh_translate_shader_cfg(
        reinterpret_cast<const uint64_t *>(req->code), req->code_bytes / 8u,
        opts, spv, &stats, &diag);
    if (st != v2s::VhCfgStatus::Ok || spv.empty()) {
        out->fault_pc_offset = diag.fault_pc * 8u;
        out->unsupported_opcode = diag.fault_opcode;
        if (req->diag_sink && req->diag_sink->emit && !diag.message.empty()) {
            // Note: spirv-val failures were already emitted directly by validate_spirv_out_of_process.
            const bool already_emitted_val =
                (st == v2s::VhCfgStatus::ErrInternal &&
                 diag.message.find("--- spirv-dis ---") != std::string::npos);
            if (!already_emitted_val) {
                const vulkend_diag_severity_t sev =
                    (st == v2s::VhCfgStatus::ErrUnsupportedOp) ? VULKEND_DIAG_WARNING
                                                               : VULKEND_DIAG_ERROR;
                req->diag_sink->emit(req->diag_sink->user_data, sev,
                                     out->fault_pc_offset, diag.message.c_str());
            }
        }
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
    out->used_texture_mask = stats.used_texture_mask;
    out->used_sampler_mask = stats.used_sampler_mask;
    out->used_storage_img_mask = stats.used_storage_img_mask;
    out->uses_bda = stats.uses_bda;
    out->uses_bda_store = stats.uses_bda_store;
    out->uses_wls = stats.uses_wls;
    out->uses_tls = stats.uses_tls;
    out->uses_discard = stats.uses_discard;
    out->writes_frag_depth = stats.writes_frag_depth;
    out->skips_color_outputs = stats.skips_color_outputs;
    out->frag_written_rt_mask = stats.frag_written_rt_mask;
    out->direct_desc_tier = static_cast<uint8_t>(stats.direct_desc_tier);
    out->direct_pka_slot_count = stats.direct_pka_slot_count;
    for (uint32_t i = 0u; i < 16u; ++i) {
        out->direct_pka_fau_words[i] = stats.direct_pka_fau_words[i];
    }
    out->direct_pka_off_count = stats.direct_pka_off_count;
    for (uint32_t i = 0u; i < 32u; ++i) {
        out->direct_pka_off_fau_words[i] = stats.direct_pka_off_fau_words[i];
    }
    return 0;
}

extern "C" int vh_translate_vulkend_compute_c(const vulkend_shader_request_t *req,
                                              vulkend_spirv_output_t *out) {
    return vh_translate_vulkend_shader_c(req, out);
}
