#include "analysis/vh_liveness.h"

#include "valhall_spirv_lower_gen.h"

#include <cstdio>
#include <cstring>

namespace v2s {

namespace {

// In Valhall ISA, source encodings 0x00..0x3F are GPRs r0..r63 (keep) and
// 0x40..0x7F are GPRs r0..r63 with the register-discard bit (^rN, bit 6) set.
// Liveness must treat both ranges as reading GPR (enc & 0x3F).
inline bool is_gpr_src(uint8_t enc) noexcept { return enc < 0x80u; }
inline uint8_t gpr_src_idx(uint8_t enc) noexcept { return static_cast<uint8_t>(enc & 0x3Fu); }

void collect_insn_rw(const VhInsn &insn, uint64_t &reads, uint64_t &writes) noexcept {
    reads = 0ULL;
    writes = 0ULL;
    if (insn.opcode >= kVhTotalSpecs) return;

    const VhOpMeta &meta = kVhOpMeta[insn.opcode];
    const VhLowerRule &rule = kVhLowerRules[insn.opcode];

    if (rule.op == VH_LOP_BRANCH) {
        if (is_gpr_src(insn.src[0])) {
            reads |= (1ULL << gpr_src_idx(insn.src[0]));
        }
        return;
    }

    if (rule.dispatch == VH_LDISP_MEM) {
        if (rule.op == VH_LOP_LEA_BUF) {
            if (insn.num_srcs >= 1u && is_gpr_src(insn.src[0])) {
                reads |= (1ULL << gpr_src_idx(insn.src[0]));
            }
            const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                 : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
            if (dst < 64u) {
                writes |= (1ULL << dst);
                if (dst + 1u < 64u) writes |= (1ULL << (dst + 1u));
            }
            return;
        }
        if (rule.op == VH_LOP_LOAD || rule.op == VH_LOP_STORE) {
            const uint32_t xfer = rule.mem_bytes ? static_cast<uint32_t>(rule.mem_bytes) : 4u;
            const uint32_t nregs = (xfer + 3u) / 4u;
            if (insn.num_srcs >= 1u && is_gpr_src(insn.src[0])) {
                const uint8_t r0 = gpr_src_idx(insn.src[0]);
                reads |= (1ULL << r0);
                if (r0 + 1u < 64u) reads |= (1ULL << (r0 + 1u));
            }
            const uint8_t sr = (insn.dst < 64u) ? insn.dst
                                                : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
            for (uint32_t r = 0u; r < nregs && r < 4u && sr + r < 64u; ++r) {
                if (rule.op == VH_LOP_STORE) reads |= (1ULL << (sr + r));
                else writes |= (1ULL << (sr + r));
            }
            return;
        }
        if (rule.op == VH_LOP_LD_ATTR || rule.op == VH_LOP_LEA_ATTR ||
            rule.op == VH_LOP_LD_TEX || rule.op == VH_LOP_LEA_TEX ||
            rule.op == VH_LOP_LD_CVT || rule.op == VH_LOP_ST_CVT ||
            rule.op == VH_LOP_LD_PKA || rule.op == VH_LOP_LEA_PKA) {
            for (uint8_t i = 0u; i < insn.num_srcs && i < 4u; ++i) {
                if (is_gpr_src(insn.src[i])) {
                    const uint8_t r0 = gpr_src_idx(insn.src[i]);
                    reads |= (1ULL << r0);
                    const bool is_va64_src0 =
                        (i == 0u) &&
                        (rule.op == VH_LOP_LD_CVT || rule.op == VH_LOP_ST_CVT ||
                         rule.op == VH_LOP_LD_PKA || rule.op == VH_LOP_LEA_PKA);
                    if (is_va64_src0 && r0 + 1u < 64u) {
                        reads |= (1ULL << (r0 + 1u));
                    }
                }
            }
            const uint8_t sr = (insn.dst < 64u) ? insn.dst
                                                : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
            uint32_t cnt = 1u;
            if (rule.op == VH_LOP_LEA_ATTR || rule.op == VH_LOP_LEA_TEX) {
                cnt = 3u;
            } else if (rule.op == VH_LOP_LEA_PKA) {
                cnt = 2u;
            } else if (rule.op == VH_LOP_LD_PKA) {
                const uint32_t xfer = rule.mem_bytes ? static_cast<uint32_t>(rule.mem_bytes) : 0u;
                cnt = xfer ? ((xfer + 3u) / 4u)
                           : static_cast<uint32_t>(((insn.raw >> 33) & 7u) + 1u);
                if (cnt > 4u) cnt = 4u;
            } else {
                const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
                const uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
                const bool is_16 = (reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u);
                cnt = std::min<uint32_t>(is_16 ? ((vecsize + 1u) / 2u) : vecsize, 4u);
            }
            for (uint32_t r = 0u; r < cnt && sr + r < 64u; ++r) {
                if (rule.op == VH_LOP_ST_CVT) reads |= (1ULL << (sr + r));
                else writes |= (1ULL << (sr + r));
            }
            return;
        }
    }

    if (rule.dispatch == VH_LDISP_TEX) {
        for (uint8_t i = 0u; i < insn.num_srcs && i < 4u; ++i) {
            if (is_gpr_src(insn.src[i])) {
                const uint8_t r = gpr_src_idx(insn.src[i]);
                reads |= (1ULL << r);
                if (i == 0u && r + 1u < 64u) reads |= (1ULL << (r + 1u));
            }
        }
        const uint32_t iclass = static_cast<uint32_t>((insn.raw >> 52) & 0x1Fu);
        const bool is_var_tex = (iclass == 0x13u);
        const char *op_nm = (insn.opcode < kVhTotalSpecs) ? kVhOpMeta[insn.opcode].name : nullptr;
        const bool is_dual = (op_nm != nullptr && std::strstr(op_nm, "DUAL") != nullptr);
        const uint8_t sr_in = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        const uint8_t sr_out = is_var_tex ? sr_in : static_cast<uint8_t>((insn.raw >> 16) & 0x3Fu);
        if (!is_var_tex) {
            for (uint32_t r = 0u; r < 6u && sr_in + r < 64u; ++r) {
                reads |= (1ULL << (sr_in + r));
            }
        }
        uint32_t write_cnt = 0u;
        if (is_dual || is_var_tex) {
            write_cnt = static_cast<uint32_t>(((insn.raw >> 36) & 7u) + 1u);
        } else {
            const uint32_t wmask = static_cast<uint32_t>((insn.raw >> 22) & 0xFu);
            const bool w32 = ((insn.raw >> 46) & 1u) != 0u;
            const uint32_t ncomp = static_cast<uint32_t>(__builtin_popcount(wmask));
            write_cnt = (ncomp == 0u) ? 0u : (w32 ? ncomp : ((ncomp + 1u) / 2u));
        }
        for (uint32_t r = 0u; r < write_cnt && sr_out + r < 64u; ++r) {
            writes |= (1ULL << (sr_out + r));
        }
        return;
    }

    if (rule.dispatch == VH_LDISP_GFX) {
        for (uint8_t i = 0u; i < insn.num_srcs && i < 4u; ++i) {
            if (is_gpr_src(insn.src[i])) reads |= (1ULL << gpr_src_idx(insn.src[i]));
        }
        const uint8_t sr = (insn.dst < 64u) ? insn.dst
                                            : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        if (rule.op == VH_LOP_BLEND || rule.op == VH_LOP_ST_TILE) {
            for (uint32_t r = 0u; r < 4u && sr + r < 64u; ++r) reads |= (1ULL << (sr + r));
            if (rule.op == VH_LOP_BLEND) reads |= (1ULL << 60u);
        } else if (rule.op == VH_LOP_LD_VAR) {
            const bool is_f16 = (rule.op_flags & 8u) != 0u;
            const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
            const uint32_t cnt = is_f16 ? ((vecsize + 1u) / 2u) : vecsize;
            for (uint32_t r = 0u; r < cnt && sr + r < 64u; ++r) writes |= (1ULL << (sr + r));
        } else if (rule.op == VH_LOP_LD_VAR_SPECIAL) {
            const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
            for (uint32_t r = 0u; r < vecsize && sr + r < 64u; ++r) writes |= (1ULL << (sr + r));
        } else if (rule.op == VH_LOP_LD_TILE) {
            const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
            const uint32_t sr_cnt = static_cast<uint32_t>((insn.raw >> 33) & 7u);
            const uint32_t regfmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
            const uint32_t cnt = (sr_cnt == 2u || regfmt == 3u) ? 2u : vecsize;
            for (uint32_t r = 0u; r < cnt && sr + r < 64u; ++r) writes |= (1ULL << (sr + r));
        } else if (rule.op == VH_LOP_ATEST) {
            if (sr < 64u) writes |= (1ULL << sr);
        }
        return;
    }

    if (rule.dispatch == VH_LDISP_RT_GEOM) {
        const uint8_t sr = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        const uint8_t s0 = (insn.num_srcs >= 1u && is_gpr_src(insn.src[0])) ? gpr_src_idx(insn.src[0]) : 0u;
        const uint8_t s1 = (insn.num_srcs >= 2u && is_gpr_src(insn.src[1])) ? gpr_src_idx(insn.src[1]) : 4u;
        if (rule.op == VH_LOP_RT_RAY_BOX || rule.op == VH_LOP_RT_RAY_TRI || rule.op == VH_LOP_RT_RAY_TRI_CO) {
            for (uint32_t r = 0u; r < 6u && sr + r < 64u; ++r) reads |= (1ULL << (sr + r));
            if (rule.op == VH_LOP_RT_RAY_BOX) {
                for (uint32_t r = 0u; r < 6u && s0 + r < 64u; ++r) reads |= (1ULL << (s0 + r));
            } else {
                for (uint32_t r = 0u; r < 3u && s0 + r < 64u; ++r) reads |= (1ULL << (s0 + r));
                for (uint32_t r = 0u; r < 6u && s1 + r < 64u; ++r) reads |= (1ULL << (s1 + r));
            }
            const uint32_t wcnt = (rule.op == VH_LOP_RT_RAY_BOX) ? 3u : 4u;
            for (uint32_t r = 0u; r < wcnt && sr + r < 64u; ++r) writes |= (1ULL << (sr + r));
        } else {
            const uint8_t dst = (insn.dst < 64u) ? insn.dst : s0;
            for (uint32_t r = 0u; r < 4u && s0 + r < 64u; ++r) reads |= (1ULL << (s0 + r));
            for (uint32_t r = 0u; r < 4u && dst + r < 64u; ++r) writes |= (1ULL << (dst + r));
        }
        return;
    }

    if (rule.dispatch == VH_LDISP_SUBGROUP) {
        for (uint8_t i = 0u; i < insn.num_srcs && i < 4u; ++i) {
            if (is_gpr_src(insn.src[i])) reads |= (1ULL << gpr_src_idx(insn.src[i]));
        }
        const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                             : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        if (dst < 64u) writes |= (1ULL << dst);
        return;
    }

    if (rule.dispatch == VH_LDISP_CF && rule.op == VH_LOP_DISCARD) {
        for (uint8_t i = 0u; i < insn.num_srcs && i < 2u; ++i) {
            if (is_gpr_src(insn.src[i])) reads |= (1ULL << gpr_src_idx(insn.src[i]));
        }
        return;
    }

    if (rule.dispatch == VH_LDISP_ATOMIC) {
        const bool is_i64 = (rule.mem_bytes >= 8u);
        if (insn.num_srcs >= 1u && is_gpr_src(insn.src[0])) {
            const uint8_t r0 = gpr_src_idx(insn.src[0]);
            reads |= (1ULL << r0);
            if (r0 + 1u < 64u) reads |= (1ULL << (r0 + 1u));
        }
        const uint8_t sr_in = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        const uint8_t sr_out = static_cast<uint8_t>((insn.raw >> 16) & 0x3Fu);
        if (rule.op != VH_LOP_ATOM1) {
            if (sr_in < 64u) reads |= (1ULL << sr_in);
            if (is_i64 && sr_in + 1u < 64u) reads |= (1ULL << (sr_in + 1u));
            if (rule.op == VH_LOP_ACMPXCHG) {
                const uint8_t cmp_r = static_cast<uint8_t>(sr_in + (is_i64 ? 2u : 1u));
                if (cmp_r < 64u) reads |= (1ULL << cmp_r);
                if (is_i64 && cmp_r + 1u < 64u) reads |= (1ULL << (cmp_r + 1u));
            }
        }
        const bool do_ret = (rule.op == VH_LOP_ACMPXCHG || rule.op == VH_LOP_AXCHG ||
                             (rule.op_flags & 1u) != 0u);
        if (do_ret) {
            const uint8_t ret_r = (rule.op == VH_LOP_ATOM1) ? sr_in : sr_out;
            if (ret_r < 64u) writes |= (1ULL << ret_r);
            if (is_i64 && ret_r + 1u < 64u) writes |= (1ULL << (ret_r + 1u));
        }
        return;
    }

    const bool is_alu64 = (rule.dispatch == VH_LDISP_ALU64);
    for (uint8_t i = 0u; i < insn.num_srcs && i < 4u; ++i) {
        const uint8_t s = insn.src[i];
        if (is_gpr_src(s)) {
            const uint8_t r = gpr_src_idx(s);
            reads |= (1ULL << r);
            if (is_alu64 && r + 1u < 64u) {
                const uint8_t swz_i = (i < 3u) ? insn.swz[i] : 0u;
                // decode_src64_widened reads both r and r+1 unless swz is 2..7 (8/16-bit widen from r).
                if (!(swz_i >= 2u && swz_i <= 7u)) {
                    reads |= (1ULL << (r + 1u));
                }
            }
        }
    }

    // DDK RSCALE and CSEL instructions encode an extra GPR source in bits [31:24].
    if (rule.op == VH_LOP_FMUL_RSCALE || rule.op == VH_LOP_FMA_RSCALE ||
        rule.op == VH_LOP_FADD_RSCALE || rule.op == VH_LOP_CSEL) {
        const uint8_t s3 = static_cast<uint8_t>((insn.raw >> 24) & 0xFFu);
        if (is_gpr_src(s3)) {
            reads |= (1ULL << gpr_src_idx(s3));
        }
    }

    if (meta.dest_kind != VH_DEST_NONE && meta.dst_w > 0u) {
        const uint8_t dst = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        if (dst < 64u) {
            writes |= (1ULL << dst);
            if (meta.dest_kind == VH_DEST_FULL64 && dst + 1u < 64u) {
                writes |= (1ULL << (dst + 1u));
            } else if (meta.dest_kind == VH_DEST_PACKED_V2_MASK || meta.dest_kind == VH_DEST_SCALAR_H1 ||
                       (meta.dest_kind == VH_DEST_FULL32 && meta.dest_width_w > 0u && insn.dest_width != 3u &&
                        rule.dw_policy != VH_DWPOL_FORCE_FULL32)) {
                // Stage C reads previous dst to preserve the unmodified 16-bit half.
                reads |= (1ULL << dst);
            }
        }
    }
}

}  // namespace

void vh_compute_liveness(const VhCfg &cfg,
                         uint64_t output_reg_mask,
                         uint64_t spd_preload_mask,
                         VhLivenessInfo &out) {
    out = VhLivenessInfo{};
    const uint32_t n = static_cast<uint32_t>(cfg.blocks.size());
    if (n == 0u) return;

    out.gen.assign(n, 0ULL);
    out.kill.assign(n, 0ULL);
    out.live_in.assign(n, 0ULL);
    out.live_out.assign(n, 0ULL);

    for (uint32_t b = 0u; b < n; ++b) {
        const auto &bb = cfg.blocks[b];
        uint64_t g = 0ULL;
        uint64_t k = 0ULL;
        for (uint32_t pc = bb.start_pc; pc < bb.end_pc; ++pc) {
            uint64_t r = 0ULL;
            uint64_t w = 0ULL;
            collect_insn_rw(cfg.insns[pc], r, w);
            g |= (r & ~k);
            k |= w;
            out.used_mask |= (r | w);
        }
        out.gen[b] = g;
        out.kill[b] = k;
    }

    // Iterative backward liveness fixed-point over 64-bit bitmasks.
    bool changed = true;
    while (changed) {
        changed = false;
        for (int32_t b = static_cast<int32_t>(n) - 1; b >= 0; --b) {
            const auto &bb = cfg.blocks[static_cast<uint32_t>(b)];
            uint64_t lo = (bb.term_kind == VhTermKind::End) ? output_reg_mask : 0ULL;
            for (uint8_t s = 0u; s < bb.num_succs; ++s) {
                lo |= out.live_in[bb.succ[s]];
            }
            const uint64_t li = out.gen[static_cast<uint32_t>(b)] |
                                (lo & ~out.kill[static_cast<uint32_t>(b)]);
            if (lo != out.live_out[static_cast<uint32_t>(b)] ||
                li != out.live_in[static_cast<uint32_t>(b)]) {
                out.live_out[static_cast<uint32_t>(b)] = lo;
                out.live_in[static_cast<uint32_t>(b)] = li;
                changed = true;
            }
        }
    }

    // A register needs an OpVariable Function slot iff it is live across at least one CFG edge.
    uint64_t cross = 0ULL;
    for (uint32_t b = 0u; b < n; ++b) {
        const auto &bb = cfg.blocks[b];
        for (uint8_t s = 0u; s < bb.num_succs; ++s) {
            cross |= (out.live_out[b] & out.live_in[bb.succ[s]]);
        }
    }
    // If any preloaded register is live into a non-entry block, it is already in `cross`.
    (void)spd_preload_mask;
    out.cross_mask = cross;
}

VhHybridRegFile::VhHybridRegFile(SpvModule &mod,
                                 SpvId in_buf,
                                 SpvTypeId t_u32,
                                 SpvTypeId t_ptr_ssbo_u32,
                                 uint64_t cross_mask,
                                 uint64_t spd_preload_mask,
                                 uint32_t fau_base_word,
                                 uint32_t fau_word_mask)
    : mod_(mod),
      in_buf_(in_buf),
      t_u32_(t_u32),
      t_ptr_ssbo_u32_(t_ptr_ssbo_u32),
      t_ptr_fn_u32_(mod.type_pointer(spv::StorageClass::Function, t_u32)),
      cross_mask_(cross_mask),
      spd_preload_mask_(spd_preload_mask),
      fau_base_word_(fau_base_word),
      fau_word_mask_(fau_word_mask) {
    for (uint32_t r = 0u; r < 64u; ++r) {
        var_id_[r] = SpvId{0u};
        preload_val_[r] = SpvId{0u};
        local_val_[r] = SpvId{0u};
    }
}

void VhHybridRegFile::emit_function_vars(bool debug_symbols) {
    uint64_t m = cross_mask_;
    while (m != 0ULL) {
        const uint32_t r = static_cast<uint32_t>(__builtin_ctzll(m));
        m &= (m - 1ULL);
        var_id_[r] = mod_.emit_function_variable(t_ptr_fn_u32_);
        ++num_func_vars_;
        if (debug_symbols) {
            char name[16];
            std::snprintf(name, sizeof(name), "r%u_var", r);
            mod_.debug_name(var_id_[r], name);
        }
    }
}

SpvId VhHybridRegFile::load_in_buf_word(uint32_t word_index) {
    const SpvId idxs[2] = {mod_.const_u32(0u), mod_.const_u32(word_index)};
    const SpvId ptr = mod_.emit_access_chain(t_ptr_ssbo_u32_, in_buf_, idxs);
    return mod_.emit_load(t_u32_, ptr);
}

void VhHybridRegFile::emit_entry_preload(uint64_t entry_live_in) {
    const SpvId c0 = mod_.const_u32(0u);
    const uint64_t need_preload = spd_preload_mask_ & (entry_live_in | cross_mask_);
    uint64_t pm = need_preload;
    while (pm != 0ULL) {
        const uint32_t r = static_cast<uint32_t>(__builtin_ctzll(pm));
        pm &= (pm - 1ULL);
        preload_val_[r] = load_in_buf_word(r);
    }

    // Initialize every cross_mask OpVariable Function slot cleanly at function entry.
    uint64_t cm = cross_mask_;
    while (cm != 0ULL) {
        const uint32_t r = static_cast<uint32_t>(__builtin_ctzll(cm));
        cm &= (cm - 1ULL);
        const SpvId init_v = preload_val_[r].valid() ? preload_val_[r] : c0;
        mod_.emit_store(var_id_[r], init_v);
        ++num_stores_;
    }
}

void VhHybridRegFile::set_builtin_preload(uint8_t reg, SpvId val_u32) {
    const uint8_t r = reg & 63u;
    preload_val_[r] = val_u32;
    if ((cross_mask_ >> r) & 1ULL) {
        mod_.emit_store(var_id_[r], val_u32);
        ++num_stores_;
    }
}

void VhHybridRegFile::begin_block(uint32_t bb_idx) noexcept {
    cur_bb_ = bb_idx;
    dirty_mask_ = 0ULL;
    local_fau_.clear();
    for (uint32_t r = 0u; r < 64u; ++r) {
        local_val_[r] = SpvId{0u};
    }
    if (bb_idx == 0u) {
        for (uint32_t r = 0u; r < 64u; ++r) {
            if (preload_val_[r].valid() && ((cross_mask_ >> r) & 1ULL) == 0ULL) {
                local_val_[r] = preload_val_[r];
            }
        }
    }
}

void VhHybridRegFile::flush_block(uint64_t live_out_mask) {
    uint64_t to_flush = dirty_mask_ & live_out_mask & cross_mask_;
    while (to_flush != 0ULL) {
        const uint32_t r = static_cast<uint32_t>(__builtin_ctzll(to_flush));
        to_flush &= (to_flush - 1ULL);
        mod_.emit_store(var_id_[r], local_val_[r]);
        ++num_stores_;
    }
    dirty_mask_ = 0ULL;
}

SpvId VhHybridRegFile::read_gpr32(uint8_t reg) {
    const uint8_t r = reg & 63u;
    if (local_val_[r].valid()) {
        ++num_ssa_forwards_;
        return local_val_[r];
    }
    if ((cross_mask_ >> r) & 1ULL) {
        const SpvId v = mod_.emit_load(t_u32_, var_id_[r]);
        ++num_loads_;
        local_val_[r] = v;
        return v;
    }
    if (cur_bb_ == 0u && preload_val_[r].valid()) {
        local_val_[r] = preload_val_[r];
        return preload_val_[r];
    }
    if (cur_bb_ != 0u && preload_val_[r].valid()) {
        std::fprintf(stderr,
                     "[EMU_FAIL_LOUD] [vh_liveness] preloaded r%u read in bb=%u without cross_mask_ bit (0x%016llx)\n",
                     static_cast<unsigned>(r), static_cast<unsigned>(cur_bb_),
                     static_cast<unsigned long long>(cross_mask_));
    }
    return mod_.const_u32(0u);
}

void VhHybridRegFile::write_gpr32(uint8_t reg, SpvId val_u32) {
    const uint8_t r = reg & 63u;
    local_val_[r] = val_u32;
    dirty_mask_ |= (1ULL << r);
}

SpvId VhHybridRegFile::read_fau32(uint8_t fau_page, uint8_t index) {
    const uint32_t flat = fau_base_word_ +
                          ((static_cast<uint32_t>(fau_page) * 64u + static_cast<uint32_t>(index)) & fau_word_mask_);
    if (auto it = local_fau_.find(flat); it != local_fau_.end()) {
        return it->second;
    }
    const SpvId v = load_in_buf_word(flat);
    local_fau_[flat] = v;
    return v;
}

SpvId VhHybridRegFile::read_special64(uint8_t fau_page, uint8_t spec_idx) {
    if (fau_page == 1u) {
        if (spec_idx == 3u) {
            return mod_.const_u64(0x8000000000000000ULL);
        }
        if (spec_idx == 1u) {
            return mod_.const_u64(0x4000000000000000ULL);
        }
    }
    if (fau_page == 3u && spec_idx == 1u) {
        if (gl_compute_local_idx_.valid()) {
            const SpvId lidx = mod_.emit_load(t_u32_, gl_compute_local_idx_);
            const SpvId lane16 = mod_.emit_bitwise_and(t_u32_, lidx, mod_.const_u32(15u));
            return mod_.emit_u_convert(mod_.type_int(64u, false), lane16);
        }
        if (gl_subgroup_local_id_.valid()) {
            const SpvId lid32 = mod_.emit_load(t_u32_, gl_subgroup_local_id_);
            return mod_.emit_u_convert(mod_.type_int(64u, false), lid32);
        }
    }
    if (fau_page == 3u && spec_idx == 15u) {
        const SpvTypeId t_u64 = mod_.type_int(64u, false);
        const SpvId next_pc_off = mod_.const_u64(static_cast<uint64_t>(cur_pc_bytes_) + 8ULL);
        if (shader_base_va_word_ != 0u && in_buf_.valid()) {
            const SpvId lo32 = load_in_buf_word(shader_base_va_word_);
            const SpvId hi32 = load_in_buf_word(shader_base_va_word_ + 1u);
            const SpvId lo64 = mod_.emit_u_convert(t_u64, lo32);
            const SpvId hi64 = mod_.emit_shift_left_logical(
                t_u64, mod_.emit_u_convert(t_u64, hi32), mod_.const_u64(32ULL));
            const SpvId base_va = mod_.emit_bitwise_or(t_u64, lo64, hi64);
            return mod_.emit_i_add(t_u64, base_va, next_pc_off);
        }
        return next_pc_off;
    }
    return mod_.const_u64(0ULL);
}

}  // namespace v2s
