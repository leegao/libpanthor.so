#include "analysis/vh_direct_desc_precheck.h"

#include "valhall_spirv_lower_gen.h"

#include <algorithm>
#include <array>

namespace v2s {

namespace {

uint32_t decode_lea_buf_table_precheck(uint64_t raw) noexcept {
    uint32_t tbl = static_cast<uint32_t>((raw >> 8) & 0xFu);
    if ((tbl & 12u) == 12u) tbl |= 60u;
    return tbl;
}

uint16_t resolve_fau_word_index(uint8_t fau_page, uint8_t src) noexcept {
    const uint32_t local_idx = static_cast<uint32_t>(src - 0x80u);
    return static_cast<uint16_t>((static_cast<uint32_t>(fau_page & 3u) << 6) | (local_idx & 0x3Fu));
}

void scan_cfg_direct_desc(const VhCfg &cfg,
                          VhShaderStage stage,
                          uint32_t fau_word_offset,
                          VhDirectDescPlan &plan) noexcept {
    const bool is_vertex = (stage == VhShaderStage::Vertex);
    const size_t nblocks = cfg.blocks.size();
    std::vector<std::array<bool, 64>> in_idvs(nblocks);
    std::vector<std::array<bool, 64>> out_idvs(nblocks);
    std::vector<bool> visited(nblocks, false);
    for (auto &a : in_idvs) a.fill(false);
    for (auto &a : out_idvs) a.fill(false);

    // Sound forward intersection dataflow for IDVS (table 60/61 in VS) and WLS/TLS (table 62/63) base regs.
    bool changed = true;
    for (uint32_t iter = 0u; changed && iter < 8u; ++iter) {
        changed = false;
        for (size_t bi = 0; bi < nblocks; ++bi) {
            const auto &bb = cfg.blocks[bi];
            std::array<bool, 64> cur{};
            if (bi == 0 || bb.preds.empty()) {
                cur.fill(false);
            } else {
                cur.fill(true);
                bool any_pred = false;
                for (uint32_t pred : bb.preds) {
                    if (pred < nblocks && visited[pred]) {
                        any_pred = true;
                        for (size_t r = 0; r < 64; ++r) {
                            cur[r] = cur[r] && out_idvs[pred][r];
                        }
                    }
                }
                if (!any_pred) cur.fill(false);
            }
            in_idvs[bi] = cur;
            const uint32_t body_end = bb.term_is_branch_insn ? (bb.end_pc - 1u) : bb.end_pc;
            for (uint32_t pc = bb.start_pc; pc < body_end; ++pc) {
                const VhInsn &insn = cfg.insns[pc];
                if (insn.opcode >= kVhTotalSpecs) continue;
                const VhLowerRule &rule = kVhLowerRules[insn.opcode];
                if (rule.dispatch == VH_LDISP_MEM && rule.op == VH_LOP_LEA_BUF) {
                    const uint32_t tbl = decode_lea_buf_table_precheck(insn.raw);
                    const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                         : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    if (dst < 64u) {
                        const bool ok = ((tbl == 60u || tbl == 61u) && is_vertex) || (tbl == 62u || tbl == 63u);
                        cur[dst] = ok;
                        if (dst + 1u < 64u) cur[dst + 1u] = false;
                    }
                    continue;
                }
                const VhOpMeta &meta = kVhOpMeta[insn.opcode];
                if (meta.dest_kind != VH_DEST_NONE && meta.dst_w > 0u) {
                    const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                         : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    if (dst < 64u) {
                        cur[dst] = false;
                        if (meta.dest_kind == VH_DEST_FULL64 && dst + 1u < 64u) {
                            cur[dst + 1u] = false;
                        }
                    }
                }
            }
            if (!visited[bi] || cur != out_idvs[bi]) {
                out_idvs[bi] = cur;
                visited[bi] = true;
                changed = true;
            }
        }
    }

    for (size_t bi = 0; bi < nblocks; ++bi) {
        const auto &bb = cfg.blocks[bi];
        std::array<bool, 64> reg_is_idvs_or_local = in_idvs[bi];
        const uint32_t body_end = bb.term_is_branch_insn ? (bb.end_pc - 1u) : bb.end_pc;
        for (uint32_t pc = bb.start_pc; pc < body_end; ++pc) {
            const VhInsn &insn = cfg.insns[pc];
            if (insn.opcode >= kVhTotalSpecs) continue;
            const VhLowerRule &rule = kVhLowerRules[insn.opcode];

            if (rule.dispatch == VH_LDISP_MEM && rule.op == VH_LOP_LD_PKA) {
                ++plan.pka_total;
                const bool pkt_is_fau = (insn.num_srcs >= 2u && insn.src[1] >= 0x80u && insn.src[1] <= 0xBFu);
                if (pkt_is_fau) {
                    ++plan.pka_fau;
                    const uint8_t page = static_cast<uint8_t>(insn.fau_page & 3u);
                    const uint8_t src1 = insn.src[1];
                    const uint16_t abs_word = static_cast<uint16_t>(
                        fau_word_offset + resolve_fau_word_index(page, src1));
                    bool found = false;
                    for (auto &slot : plan.pka_slots) {
                        if (slot.fau_word_idx == abs_word) {
                            ++slot.load_count;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        VhDirectPkaSlot slot{};
                        slot.fau_page = page;
                        slot.fau_src = src1;
                        slot.fau_word_idx = abs_word;
                        slot.load_count = 1u;
                        plan.pka_slots.push_back(slot);
                    }
                    const uint32_t xfer_bytes = rule.mem_bytes ? static_cast<uint32_t>(rule.mem_bytes) : 4u;
                    const bool off_is_fau = (insn.num_srcs >= 1u && insn.src[0] >= 0x80u && insn.src[0] <= 0xBFu);
                    if (off_is_fau && xfer_bytes >= 4u && (xfer_bytes & 3u) == 0u && !plan.pka_off_fau_overflow) {
                        const uint16_t off_word = static_cast<uint16_t>(
                            fau_word_offset + resolve_fau_word_index(page, insn.src[0]));
                        if (std::find(plan.pka_off_fau_words.begin(), plan.pka_off_fau_words.end(), off_word) ==
                            plan.pka_off_fau_words.end()) {
                            if (plan.pka_off_fau_words.size() < 32u) {
                                plan.pka_off_fau_words.push_back(off_word);
                            } else {
                                plan.pka_off_fau_overflow = true;
                            }
                        }
                    }
                } else {
                    ++plan.pka_dynamic;
                }
                continue;
            }

            if (rule.dispatch == VH_LDISP_MEM && rule.op == VH_LOP_LEA_PKA) {
                ++plan.pka_total;
                ++plan.pka_dynamic;
                continue;
            }

            if (rule.dispatch == VH_LDISP_MEM && rule.op == VH_LOP_LEA_BUF) {
                const uint32_t tbl = decode_lea_buf_table_precheck(insn.raw);
                const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                     : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                if ((tbl == 60u || tbl == 61u) && is_vertex) {
                    ++plan.idvs_buf_ops;
                    if (dst < 64u) reg_is_idvs_or_local[dst] = true;
                } else if (tbl == 62u || tbl == 63u) {
                    if (dst < 64u) reg_is_idvs_or_local[dst] = true;
                } else {
                    ++plan.raw_load_ops;
                }
                continue;
            }

            if (rule.dispatch == VH_LDISP_TEX &&
                (rule.op == VH_LOP_TEX_SINGLE || rule.op == VH_LOP_TEX_FETCH ||
                 rule.op == VH_LOP_TEX_GATHER || rule.op == VH_LOP_TEX_OTHER)) {
                ++plan.tex_direct_ops;
                continue;
            }

            if (rule.dispatch == VH_LDISP_MEM &&
                (rule.op == VH_LOP_LEA_TEX || rule.op == VH_LOP_LD_TEX ||
                 rule.op == VH_LOP_ST_CVT || rule.op == VH_LOP_LD_CVT)) {
                if (rule.op == VH_LOP_LD_TEX && stage == VhShaderStage::Fragment &&
                    ((rule.op_flags & 1u) != 0u)) {
                    ++plan.tex_direct_ops;
                    continue;
                }
                ++plan.tex_bda_only_ops;
                continue;
            }

            if (rule.dispatch == VH_LDISP_MEM &&
                (rule.op == VH_LOP_LD_ATTR || rule.op == VH_LOP_LEA_ATTR)) {
                const bool is_imm = (rule.op == VH_LOP_LD_ATTR) && ((rule.op_flags & 1u) != 0u);
                if (is_imm) {
                    ++plan.attr_imm_ops;
                } else {
                    ++plan.attr_dyn_ops;
                }
                continue;
            }

            if (rule.dispatch == VH_LDISP_MEM && rule.op == VH_LOP_LOAD) {
                const bool has_src0 = (insn.num_srcs > 0u && insn.src[0] != 0xFFu);
                const uint8_t s0 = (has_src0 && insn.src[0] < 128u)
                                       ? static_cast<uint8_t>(insn.src[0] & 0x3Fu)
                                       : 0xFFu;
                if (!(has_src0 && s0 < 64u && reg_is_idvs_or_local[s0])) {
                    ++plan.raw_load_ops;
                }
                continue;
            }

            if (rule.dispatch == VH_LDISP_MEM && rule.op == VH_LOP_STORE) {
                const bool has_src0 = (insn.num_srcs > 0u && insn.src[0] != 0xFFu);
                const uint8_t s0 = (has_src0 && insn.src[0] < 128u)
                                       ? static_cast<uint8_t>(insn.src[0] & 0x3Fu)
                                       : 0xFFu;
                const bool is_idvs_store = (has_src0 && s0 < 64u && reg_is_idvs_or_local[s0]);
                if (!is_idvs_store) {
                    ++plan.raw_store_ops;
                }
                continue;
            }

            if (rule.dispatch == VH_LDISP_ATOMIC) {
                ++plan.atomic_ops;
                continue;
            }

            const VhOpMeta &meta = kVhOpMeta[insn.opcode];
            if (meta.dest_kind != VH_DEST_NONE && meta.dst_w > 0u) {
                const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                     : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                if (dst < 64u) {
                    reg_is_idvs_or_local[dst] = false;
                    if (meta.dest_kind == VH_DEST_FULL64 && dst + 1u < 64u) {
                        reg_is_idvs_or_local[dst + 1u] = false;
                    }
                }
            }
        }
    }
}

}  // namespace

int32_t VhDirectDescPlan::find_pka_binding(uint8_t fau_page, uint8_t fau_src,
                                           uint32_t fau_word_offset) const noexcept {
    if (!eligible_direct_pka) return -1;
    const uint16_t abs_word = static_cast<uint16_t>(
        fau_word_offset + resolve_fau_word_index(static_cast<uint8_t>(fau_page & 3u), fau_src));
    for (const auto &slot : pka_slots) {
        if (slot.fau_word_idx == abs_word) {
            return static_cast<int32_t>(slot.ssbo_binding);
        }
    }
    return -1;
}

VhDirectDescPlan vh_run_direct_desc_precheck(const VhCfg &primary_cfg,
                                             const VhCfg *secondary_cfg,
                                             VhShaderStage stage,
                                             uint32_t max_direct_ssbos,
                                             uint32_t secondary_fau_offset) noexcept {
    VhDirectDescPlan plan{};
    const uint32_t cap = std::min<uint32_t>(max_direct_ssbos, 16u);

    scan_cfg_direct_desc(primary_cfg, stage, 0u, plan);
    if (secondary_cfg) {
        scan_cfg_direct_desc(*secondary_cfg, stage, secondary_fau_offset, plan);
    }

    std::sort(plan.pka_slots.begin(), plan.pka_slots.end(),
              [](const VhDirectPkaSlot &a, const VhDirectPkaSlot &b) {
                  return a.fau_word_idx < b.fau_word_idx;
              });

    const bool pka_fits = (plan.pka_dynamic == 0u) && (plan.pka_slots.size() <= cap);
    if (pka_fits && !plan.pka_slots.empty()) {
        plan.eligible_direct_pka = true;
        for (uint32_t i = 0u; i < static_cast<uint32_t>(plan.pka_slots.size()); ++i) {
            plan.pka_slots[i].ssbo_binding = i;
            plan.used_direct_ssbo_mask |= (1u << i);
        }
    }

    plan.eligible_direct_tex = (plan.tex_direct_ops > 0u && plan.tex_bda_only_ops == 0u);
    plan.eligible_direct_attr = (plan.attr_imm_ops > 0u && plan.attr_dyn_ops == 0u);

    const bool has_any_resource =
        (plan.pka_total > 0u) || (plan.tex_direct_ops > 0u) || (plan.tex_bda_only_ops > 0u) ||
        (plan.attr_imm_ops > 0u) || (plan.attr_dyn_ops > 0u) ||
        (plan.raw_load_ops > 0u) || (plan.raw_store_ops > 0u) || (plan.atomic_ops > 0u);

    const bool has_unavoidable_bda =
        (plan.raw_load_ops > 0u) || (plan.raw_store_ops > 0u) || (plan.atomic_ops > 0u) ||
        (plan.tex_bda_only_ops > 0u) || (plan.attr_dyn_ops > 0u) ||
        (plan.pka_total > 0u && !pka_fits);

    if (!has_any_resource) {
        plan.tier = VhDirectDescTier::PureAluNoMem;
        plan.needs_bda = false;
    } else if (!has_unavoidable_bda) {
        plan.tier = VhDirectDescTier::ZeroBdaDirect;
        plan.needs_bda = false;
    } else if (plan.eligible_direct_pka || plan.eligible_direct_tex || plan.eligible_direct_attr) {
        plan.tier = VhDirectDescTier::HybridDirect;
        plan.needs_bda = true;
    } else {
        plan.tier = VhDirectDescTier::FullBdaFallback;
        plan.needs_bda = true;
    }

    return plan;
}

}  // namespace v2s
