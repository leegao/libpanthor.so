#include "frontend/vh_cfg.h"

#include "lower/vh_combinators.h"
#include "valhall_spirv_lower_gen.h"

#include <algorithm>
#include <cstdio>

namespace v2s {

namespace {

void set_diag(VhCfgDiag *diag, uint32_t pc, uint16_t op, const char *msg) {
    if (!diag) return;
    diag->fault_pc = pc;
    diag->fault_opcode = op;
    diag->message = msg ? msg : "";
}

bool eval_const_branch(const VhBranchCond &cond, uint8_t gpu_arch, bool &always_take) noexcept {
    if (cond.src_enc < 0xC0u || cond.src_enc > 0xDFu) {
        return false;
    }
    const uint32_t raw = VhLowerCtx::small_constant_bits(static_cast<uint8_t>(cond.src_enc - 0xC0u), gpu_arch);
    const uint32_t cv = vh_apply_branch_combine_const(raw, cond.combine_mode);
    always_take = cond.branch_if_zero ? (cv == 0u) : (cv != 0u);
    return true;
}

}  // namespace

int32_t vh_branch_rel_insns(const VhInsn &insn) noexcept {
    int32_t raw_off = static_cast<int32_t>(insn.imm32 & 0x07FFFFFFu);
    if (raw_off & 0x04000000) {
        raw_off |= ~0x07FFFFFF;
    }
    const uint16_t flags = (insn.opcode < kVhTotalSpecs) ? kVhLowerRules[insn.opcode].op_flags : 0u;
    return (flags & 4u) ? (raw_off + 1) : raw_off;
}

uint32_t vh_apply_branch_combine_const(uint32_t val, uint8_t combine_mode) noexcept {
    switch (combine_mode) {
        case 1u: return val & 0xFFFFu;
        case 2u: return val >> 16;
        case 3u: return ((val & 0xFFFFu) != 0u && (val >> 16) != 0u) ? 1u : 0u;
        case 4u: return val & 0x00010001u;
        default: return val;
    }
}

VhCfgStatus vh_build_cfg(const uint64_t *words,
                         size_t word_count,
                         uint8_t gpu_arch,
                         VhCfg &out_cfg,
                         VhCfgDiag *out_diag) {
    out_cfg = VhCfg{};
    out_cfg.gpu_arch = gpu_arch;

    if (!words || word_count == 0u) {
        set_diag(out_diag, 0u, VH_OP_INVALID, "empty Valhall shader input");
        return VhCfgStatus::ErrIllegalEncoding;
    }
    if (word_count > kVhMaxShaderWords) {
        set_diag(out_diag, 0u, VH_OP_INVALID, "Valhall shader exceeds 1 MB (131072 insns) limit");
        return VhCfgStatus::ErrLimitExceeded;
    }

    const uint32_t n = static_cast<uint32_t>(word_count);
    out_cfg.word_count = n;
    out_cfg.insns.resize(n);
    out_cfg.reachable_pc.assign(n, 0u);
    out_cfg.pc_to_block.assign(n, -1);

    std::vector<uint8_t> is_leader(n, 0u);
    std::vector<uint32_t> worklist;
    worklist.reserve(64u);

    auto mark_reachable = [&](uint32_t pc, bool leader) {
        if (leader) is_leader[pc] = 1u;
        if (!out_cfg.reachable_pc[pc]) {
            out_cfg.reachable_pc[pc] = 1u;
            worklist.push_back(pc);
        }
    };

    mark_reachable(0u, true);

    while (!worklist.empty()) {
        const uint32_t pc = worklist.back();
        worklist.pop_back();

        VhInsn &insn = out_cfg.insns[pc];
        if (vh_decode(words[pc], gpu_arch, &insn) != VH_DEC_OK) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "illegal Valhall encoding at PC %u (0x%016llx)",
                          pc, static_cast<unsigned long long>(words[pc]));
            set_diag(out_diag, pc, VH_OP_INVALID, buf);
            return VhCfgStatus::ErrIllegalEncoding;
        }

        const VhLowerRule &rule = kVhLowerRules[insn.opcode];
        if (rule.op == VH_LOP_DISCARD) {
            out_cfg.has_discard = true;
        }

        const bool is_flow_end = (insn.flow == static_cast<uint8_t>(VhFlowCtrl::End));

        if (rule.op == VH_LOP_BRANCH) {
            const int32_t rel = vh_branch_rel_insns(insn);
            const int64_t target = static_cast<int64_t>(pc) + static_cast<int64_t>(rel);
            if (target < 0 || target >= static_cast<int64_t>(n)) {
                char buf[160];
                std::snprintf(buf, sizeof(buf),
                              "out-of-bounds BRANCH target %lld from PC %u (shader len %u)",
                              static_cast<long long>(target), pc, n);
                set_diag(out_diag, pc, insn.opcode, buf);
                return VhCfgStatus::ErrIllegalEncoding;
            }

            if (is_flow_end) {
                // Valhall executes the branch then terminates immediately on FLOW_END.
                continue;
            }

            VhBranchCond cond{};
            cond.src_enc = insn.src[0];
            cond.fau_page = insn.fau_page;
            cond.combine_mode = static_cast<uint8_t>((insn.raw >> 37) & 7u);
            cond.branch_if_zero = (rule.op_flags & 1u) ? true :
                                  ((rule.op_flags & 2u) ? false : (((insn.raw >> 36) & 1u) != 0u));

            bool always_take = false;
            if (eval_const_branch(cond, gpu_arch, always_take)) {
                if (always_take) {
                    mark_reachable(static_cast<uint32_t>(target), true);
                } else if (pc + 1u < n) {
                    mark_reachable(pc + 1u, true);
                }
            } else {
                mark_reachable(static_cast<uint32_t>(target), true);
                if (pc + 1u < n) {
                    mark_reachable(pc + 1u, true);
                }
            }
            continue;
        }

        if (is_flow_end) {
            continue;
        }

        if (pc + 1u < n) {
            mark_reachable(pc + 1u, false);
        }
    }

    // Build contiguous basic blocks in ascending PC order (block 0 always starts at PC 0).
    uint32_t pc = 0u;
    while (pc < n) {
        if (!out_cfg.reachable_pc[pc]) {
            ++pc;
            continue;
        }
        if (out_cfg.blocks.size() >= kVhMaxBasicBlocks) {
            set_diag(out_diag, pc, out_cfg.insns[pc].opcode,
                     "CFG exceeds maximum basic block limit (16384)");
            return VhCfgStatus::ErrLimitExceeded;
        }

        VhBasicBlock bb{};
        bb.id = static_cast<uint32_t>(out_cfg.blocks.size());
        bb.start_pc = pc;

        uint32_t cur = pc;
        while (cur < n && out_cfg.reachable_pc[cur]) {
            if (cur > pc && is_leader[cur]) {
                break;
            }
            out_cfg.pc_to_block[cur] = static_cast<int32_t>(bb.id);
            const VhInsn &insn = out_cfg.insns[cur];
            const VhLowerRule &rule = kVhLowerRules[insn.opcode];
            const bool is_flow_end = (insn.flow == static_cast<uint8_t>(VhFlowCtrl::End));
            ++cur;
            if (rule.op == VH_LOP_BRANCH || is_flow_end) {
                break;
            }
        }
        bb.end_pc = cur;
        out_cfg.blocks.push_back(std::move(bb));
        pc = cur;
    }

    // Populate terminators and successor edges; synthesize an explicit End block
    // if a conditional branch on the final instruction can fall off the end of the shader.
    uint32_t implicit_end_blk = UINT32_MAX;
    auto get_implicit_end_block = [&]() -> uint32_t {
        if (implicit_end_blk == UINT32_MAX) {
            VhBasicBlock eb{};
            eb.id = static_cast<uint32_t>(out_cfg.blocks.size());
            eb.start_pc = n;
            eb.end_pc = n;
            eb.term_kind = VhTermKind::End;
            eb.is_synthetic = true;
            implicit_end_blk = eb.id;
            out_cfg.blocks.push_back(std::move(eb));
        }
        return implicit_end_blk;
    };

    const uint32_t orig_blocks = static_cast<uint32_t>(out_cfg.blocks.size());
    for (uint32_t b = 0u; b < orig_blocks; ++b) {
        const uint32_t last_pc = out_cfg.blocks[b].end_pc - 1u;
        const VhInsn &last = out_cfg.insns[last_pc];
        const VhLowerRule &rule = kVhLowerRules[last.opcode];
        const bool is_flow_end = (last.flow == static_cast<uint8_t>(VhFlowCtrl::End));

        if (rule.op == VH_LOP_BRANCH) {
            out_cfg.blocks[b].term_is_branch_insn = true;
            if (is_flow_end) {
                out_cfg.blocks[b].term_kind = VhTermKind::End;
                out_cfg.blocks[b].term_has_flow_end = true;
                out_cfg.blocks[b].num_succs = 0u;
                continue;
            }

            const uint32_t target_pc = static_cast<uint32_t>(
                static_cast<int64_t>(last_pc) + static_cast<int64_t>(vh_branch_rel_insns(last)));
            const uint32_t target_blk = static_cast<uint32_t>(out_cfg.pc_to_block[target_pc]);

            VhBranchCond cond{};
            cond.src_enc = last.src[0];
            cond.fau_page = last.fau_page;
            cond.combine_mode = static_cast<uint8_t>((last.raw >> 37) & 7u);
            cond.branch_if_zero = (rule.op_flags & 1u) ? true :
                                  ((rule.op_flags & 2u) ? false : (((last.raw >> 36) & 1u) != 0u));

            bool always_take = false;
            if (eval_const_branch(cond, gpu_arch, always_take)) {
                if (always_take) {
                    out_cfg.blocks[b].term_kind = VhTermKind::UncondBranch;
                    out_cfg.blocks[b].succ[0] = target_blk;
                    out_cfg.blocks[b].num_succs = 1u;
                } else if (last_pc + 1u < n) {
                    out_cfg.blocks[b].term_kind = VhTermKind::Fallthrough;
                    out_cfg.blocks[b].succ[0] = static_cast<uint32_t>(out_cfg.pc_to_block[last_pc + 1u]);
                    out_cfg.blocks[b].num_succs = 1u;
                } else {
                    out_cfg.blocks[b].term_kind = VhTermKind::End;
                    out_cfg.blocks[b].num_succs = 0u;
                }
            } else {
                const uint32_t fall_blk = (last_pc + 1u < n)
                                              ? static_cast<uint32_t>(out_cfg.pc_to_block[last_pc + 1u])
                                              : get_implicit_end_block();
                if (target_blk == fall_blk) {
                    out_cfg.blocks[b].term_kind = VhTermKind::UncondBranch;
                    out_cfg.blocks[b].succ[0] = target_blk;
                    out_cfg.blocks[b].num_succs = 1u;
                } else {
                    out_cfg.blocks[b].term_kind = VhTermKind::CondBranch;
                    out_cfg.blocks[b].cond = cond;
                    out_cfg.blocks[b].succ[0] = target_blk;
                    out_cfg.blocks[b].succ[1] = fall_blk;
                    out_cfg.blocks[b].num_succs = 2u;
                }
            }
        } else if (is_flow_end || last_pc + 1u >= n) {
            out_cfg.blocks[b].term_kind = VhTermKind::End;
            out_cfg.blocks[b].term_has_flow_end = is_flow_end;
            out_cfg.blocks[b].num_succs = 0u;
        } else {
            out_cfg.blocks[b].term_kind = VhTermKind::Fallthrough;
            out_cfg.blocks[b].succ[0] = static_cast<uint32_t>(out_cfg.pc_to_block[last_pc + 1u]);
            out_cfg.blocks[b].num_succs = 1u;
        }
    }

    if (out_cfg.blocks.size() > kVhMaxBasicBlocks) {
        set_diag(out_diag, 0u, VH_OP_INVALID, "CFG exceeds maximum basic block limit (16384)");
        return VhCfgStatus::ErrLimitExceeded;
    }

    // Populate predecessor lists.
    for (uint32_t b = 0u; b < out_cfg.blocks.size(); ++b) {
        const auto &bb = out_cfg.blocks[b];
        for (uint8_t s = 0u; s < bb.num_succs; ++s) {
            auto &preds = out_cfg.blocks[bb.succ[s]].preds;
            if (std::find(preds.begin(), preds.end(), b) == preds.end()) {
                preds.push_back(b);
            }
        }
    }

    return VhCfgStatus::Ok;
}

}  // namespace v2s
