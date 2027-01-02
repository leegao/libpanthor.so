#include "lower/vh_mem_lower.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace v2s {

namespace {

constexpr uint32_t kStructTagSsboU32 = 10u;
constexpr uint32_t kStructTagBdaSlot = 11u;
constexpr uint32_t kStructTagBdaTable = 12u;
constexpr uint32_t kStructTagTexDirLookup = 13u;

// SPIR-V Scope & MemorySemantics constants (Vulkan 1.3)
constexpr uint32_t kSpvScopeDevice = 1u;
constexpr uint32_t kSpvScopeWorkgroup = 2u;
constexpr uint32_t kSpvMemSemNone = 0x0000u;
constexpr uint32_t kSpvMemSemAcquireUniform = 0x0042u;       // Acquire (0x2) | UniformMemory (0x40)
constexpr uint32_t kSpvMemSemAcqRelUniform = 0x0048u;        // AcquireRelease (0x8) | UniformMemory (0x40)
constexpr uint32_t kSpvMemSemAcquireWorkgroup = 0x0102u;     // Acquire (0x2) | WorkgroupMemory (0x100)
constexpr uint32_t kSpvMemSemAcqRelWorkgroup = 0x0108u;      // AcquireRelease (0x8) | WorkgroupMemory (0x100)
constexpr uint32_t kVhPtrTagWlsHi = 0x80000000u;             // Bit 63: Workgroup Local Storage (WLS) tagged offset
constexpr uint32_t kVhPtrTagTlsHi = 0x40000000u;             // Bit 62: Thread Local Storage (TLS) tagged offset
constexpr uint32_t kVhPtrTagIdvsPosHi = 0x20000000u;         // Bit 61: IDVS position output buffer tagged offset
constexpr uint32_t kVhPtrTagIdvsVaryHi = 0x10000000u;        // Bit 60: IDVS varying output buffer tagged offset
constexpr uint32_t kSpvMemSemAcqRelDeviceAll = 0x0148u;      // AcquireRelease | UniformMemory | WorkgroupMemory

uint32_t decode_lea_buf_table(uint64_t raw) noexcept {
    uint32_t tbl = static_cast<uint32_t>((raw >> 8) & 0xFu);
    if ((tbl & 12u) == 12u) tbl |= 60u;
    return tbl;
}

uint32_t decode_lea_buf_index(uint64_t raw) noexcept {
    return static_cast<uint32_t>((raw >> 12) & 0xFFu);
}

}  // namespace

bool vh_is_supported_mem_atomic_sync(const VhInsn &insn) noexcept {
    if (insn.opcode >= kVhTotalSpecs) return false;
    const VhLowerRule &rule = kVhLowerRules[insn.opcode];
    switch (rule.dispatch) {
        case VH_LDISP_MEM:
            return rule.op == VH_LOP_LEA_BUF ||
                   rule.op == VH_LOP_LEA_PKA ||
                   rule.op == VH_LOP_LD_PKA ||
                   rule.op == VH_LOP_LOAD ||
                   rule.op == VH_LOP_STORE ||
                   rule.op == VH_LOP_MEM_NOOP;
        case VH_LDISP_ATOMIC:
            return rule.op == VH_LOP_ATOM ||
                   rule.op == VH_LOP_ATOM1 ||
                   rule.op == VH_LOP_AXCHG ||
                   rule.op == VH_LOP_ACMPXCHG;
        case VH_LDISP_SYNC:
            return rule.op == VH_LOP_BARRIER ||
                   rule.op == VH_LOP_FENCE ||
                   rule.op == VH_LOP_FLUSH;
        default:
            return false;
    }
}

VhMemScanResult vh_scan_mem_usage(const VhCfg &cfg,
                                  uint32_t srt_ssbo_count,
                                  uint32_t wls_size_bytes,
                                  uint32_t tls_size_bytes,
                                  bool force_bda_hook,
                                  bool is_compute_stage,
                                  bool is_vertex_stage,
                                  bool allow_bda_tex,
                                  bool allow_bda_attr) {
    VhMemScanResult res{};
    res.uses_wls = (wls_size_bytes > 0u);
    res.uses_tls = (tls_size_bytes > 0u);
    res.insn_count = static_cast<uint32_t>(cfg.insns.size());
    const bool eff_bda_tex = is_compute_stage || allow_bda_tex;
    const bool eff_bda_attr = is_compute_stage || allow_bda_attr;

    const bool short_synth = (!force_bda_hook && cfg.insns.size() <= 16u && srt_ssbo_count > 0u);
    std::array<VhAddrSpace, 64> reg_space{};
    reg_space.fill(VhAddrSpace::GenericBda);
    std::array<uint32_t, 64> reg_bind{};
    reg_bind.fill(0u);
    uint64_t written_regs = 0ULL;

    for (const auto &bb : cfg.blocks) {
        reg_space.fill(VhAddrSpace::GenericBda);
        reg_bind.fill(0u);
        const uint32_t body_end = bb.term_is_branch_insn ? (bb.end_pc - 1u) : bb.end_pc;
        for (uint32_t pc = bb.start_pc; pc < body_end; ++pc) {
            const VhInsn &insn = cfg.insns[pc];
            if (insn.opcode >= kVhTotalSpecs) continue;
            if ((insn.fau_page & 3u) == 1u) {
                for (uint8_t si = 0u; si < insn.num_srcs && si < 4u; ++si) {
                    const uint8_t sv = insn.src[si];
                    if ((sv & 0xFEu) == 0xE6u) res.uses_wls = true;
                    else if ((sv & 0xFEu) == 0xE2u) res.uses_tls = true;
                }
            }
            const VhLowerRule &rule = kVhLowerRules[insn.opcode];

            if (rule.dispatch == VH_LDISP_SYNC) {
                if (rule.op == VH_LOP_BARRIER) {
                    res.uses_barrier = true;
                }
                continue;
            }

            if (rule.dispatch == VH_LDISP_MEM && rule.op == VH_LOP_LEA_BUF) {
                const uint32_t tbl = decode_lea_buf_table(insn.raw);
                const uint32_t idx = decode_lea_buf_index(insn.raw);
                const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                     : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                if (dst < 64u) {
                    written_regs |= (1ULL << dst);
                    if (dst + 1u < 64u) written_regs |= (1ULL << (dst + 1u));
                    if (is_vertex_stage && tbl == 61u && idx == 0u) {
                        reg_space[dst] = VhAddrSpace::IdvsPosOut;
                    } else if (is_vertex_stage && (tbl == 60u || (tbl == 61u && idx == 1u))) {
                        reg_space[dst] = VhAddrSpace::IdvsVaryOut;
                    } else if (tbl == 62u) {
                        reg_space[dst] = VhAddrSpace::Wls;
                        res.uses_wls = true;
                    } else if (tbl == 63u) {
                        reg_space[dst] = VhAddrSpace::Tls;
                        res.uses_tls = true;
                    } else if (tbl == 0u && idx < srt_ssbo_count && idx < 16u) {
                        reg_space[dst] = VhAddrSpace::SrtSsbo;
                        reg_bind[dst] = idx;
                        res.used_ssbo_mask |= (1u << idx);
                        res.uses_srt_dir_ea = true;
                    } else {
                        reg_space[dst] = VhAddrSpace::GenericBda;
                        res.uses_bda = true;
                        res.uses_srt_dir_ea = true;
                        ++res.bda_op_count;
                    }
                }
                continue;
            }

            const bool is_tex_op =
                (rule.dispatch == VH_LDISP_TEX &&
                 (rule.op == VH_LOP_TEX_FETCH || rule.op == VH_LOP_TEX_SINGLE ||
                  rule.op == VH_LOP_TEX_OTHER || rule.op == VH_LOP_TEX_GATHER));
            const bool is_mem_tex_op =
                (rule.dispatch == VH_LDISP_MEM &&
                 (rule.op == VH_LOP_LEA_TEX || rule.op == VH_LOP_LD_TEX));
            const bool is_mem_attr_op =
                (rule.dispatch == VH_LDISP_MEM &&
                 (rule.op == VH_LOP_LEA_ATTR || rule.op == VH_LOP_LD_ATTR));
            const bool is_mem_cvt_op =
                (rule.dispatch == VH_LDISP_MEM &&
                 (rule.op == VH_LOP_ST_CVT || rule.op == VH_LOP_LD_CVT));
            if (is_tex_op || is_mem_tex_op || is_mem_attr_op || is_mem_cvt_op) {
                if (is_tex_op && eff_bda_tex) {
                    res.uses_bda = true;
                    res.uses_bda_tex = true;
                    ++res.bda_op_count;
                    if (rule.op == VH_LOP_TEX_SINGLE || rule.op == VH_LOP_TEX_OTHER) {
                        res.uses_bda_tex_single = true;
                        res.uses_bda_tex_samp = true;
                    } else if (rule.op == VH_LOP_TEX_GATHER) {
                        res.uses_bda_tex_samp = true;
                    }
                } else if (is_mem_tex_op && eff_bda_tex) {
                    res.uses_bda = true;
                    ++res.bda_op_count;
                    res.uses_tex_dir_lookup = true;
                    if (rule.op == VH_LOP_LD_TEX) {
                        res.uses_ld_tex_unpack = true;
                    }
                } else if (is_mem_attr_op && eff_bda_attr) {
                    res.uses_bda = true;
                    ++res.bda_op_count;
                    res.uses_tex_dir_lookup = true;
                    if (rule.op == VH_LOP_LD_ATTR) {
                        res.uses_ld_tex_unpack = true;
                    }
                } else if (is_mem_cvt_op) {
                    if (rule.op == VH_LOP_LD_CVT) {
                        res.uses_bda = true;
                        ++res.bda_op_count;
                    } else if (rule.op == VH_LOP_ST_CVT && is_compute_stage) {
                        res.uses_bda = true;
                        ++res.bda_op_count;
                        res.uses_subword_bda_store = true;
                        res.uses_bda_store = true;
                        res.uses_st_cvt = true;
                    }
                }
                const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                     : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                const uint32_t cnt = (rule.op == VH_LOP_LEA_TEX || rule.op == VH_LOP_LEA_ATTR) ? 3u : 4u;
                if (rule.op != VH_LOP_ST_CVT) {
                    for (uint32_t r = 0u; r < cnt && dst + r < 64u; ++r) {
                        written_regs |= (1ULL << (dst + r));
                        reg_space[dst + r] = VhAddrSpace::GenericBda;
                    }
                }
                continue;
            }

            if (rule.dispatch == VH_LDISP_MEM &&
                (rule.op == VH_LOP_LEA_PKA || rule.op == VH_LOP_LD_PKA)) {
                res.uses_bda = true;
                res.uses_srt_dir_ea = true;
                ++res.bda_op_count;
                const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                     : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                const uint32_t cnt = (rule.op == VH_LOP_LEA_PKA)
                                         ? 2u
                                         : std::min<uint32_t>(((rule.mem_bytes ? static_cast<uint32_t>(rule.mem_bytes) : 4u) + 3u) / 4u, 4u);
                for (uint32_t r = 0u; r < cnt && dst + r < 64u; ++r) {
                    written_regs |= (1ULL << (dst + r));
                    reg_space[dst + r] = VhAddrSpace::GenericBda;
                }
                continue;
            }

            if (rule.dispatch == VH_LDISP_MEM &&
                (rule.op == VH_LOP_LOAD || rule.op == VH_LOP_STORE)) {
                const bool has_src0 = (insn.num_srcs > 0u && insn.src[0] != 0xFFu);
                const uint8_t s0 = (has_src0 && insn.src[0] < 128u) ? static_cast<uint8_t>(insn.src[0] & 0x3Fu) : 0xFFu;
                if (short_synth && (!has_src0 || (s0 == 0u && ((written_regs & 1ULL) == 0ULL)))) {
                    res.used_ssbo_mask |= 1u;
                    continue;
                }
                if (has_src0 && s0 < 64u && reg_space[s0] != VhAddrSpace::GenericBda) {
                    if (reg_space[s0] == VhAddrSpace::SrtSsbo) {
                        res.used_ssbo_mask |= (1u << reg_bind[s0]);
                        if (rule.op == VH_LOP_STORE) {
                            res.uses_bda_store = true;
                        }
                    }
                    continue;
                }
                res.uses_bda = true;
                ++res.bda_op_count;
                if (rule.op == VH_LOP_STORE) {
                    res.uses_bda_store = true;
                    if (rule.mem_bytes > 0u && rule.mem_bytes < 4u) {
                        res.uses_subword_bda_store = true;
                    }
                }
                continue;
            }

            if (rule.dispatch == VH_LDISP_ATOMIC) {
                res.uses_bda = true;
                ++res.bda_op_count;
                res.uses_bda_store = true;
                if (rule.mem_bytes >= 8u) {
                    res.uses_atomics_i64 = true;
                }
                continue;
            }

            // Non-LEA instruction writing a GPR invalidates its static address provenance.
            const VhOpMeta &meta = kVhOpMeta[insn.opcode];
            if (meta.dest_kind != VH_DEST_NONE && meta.dst_w > 0u) {
                const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                     : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                if (dst < 64u) {
                    written_regs |= (1ULL << dst);
                    reg_space[dst] = VhAddrSpace::GenericBda;
                    if (meta.dest_kind == VH_DEST_FULL64 && dst + 1u < 64u) {
                        written_regs |= (1ULL << (dst + 1u));
                        reg_space[dst + 1u] = VhAddrSpace::GenericBda;
                    }
                }
            }
        }
    }

    return res;
}

VhMemLower::VhMemLower(SpvModule &mod,
                       const vulkend_descriptor_layout_t &layout,
                       const VhMemScanResult &scan,
                       uint32_t srt_ssbo_count,
                       uint32_t wls_size_bytes,
                       uint32_t tls_size_bytes,
                       bool synthetic_short_ssbo0,
                       bool debug_symbols,
                       bool is_compute_stage,
                       uint32_t fau_binding_override,
                       bool allow_bda_tex,
                       bool allow_bda_attr,
                       bool enable_gpu_desc_walk,
                       bool enable_bda_tlb,
                       bool enable_bda_tlb_subgroup,
                       const VhDirectDescPlan *direct_desc_plan,
                       bool mmu_mode_relaxed)
    : mod_(mod),
      layout_(layout.layout_valid ? layout : vulkend_default_descriptor_layout()),
      scan_(scan),
      srt_ssbo_count_(std::min<uint32_t>(srt_ssbo_count, 16u)),
      wls_words_(std::max<uint32_t>((wls_size_bytes + 3u) / 4u, scan.uses_wls ? 256u : 0u)),
      tls_words_(std::max<uint32_t>((tls_size_bytes + 3u) / 4u, scan.uses_tls ? 64u : 0u)),
      synthetic_short_ssbo0_(synthetic_short_ssbo0),
      debug_symbols_(debug_symbols),
      is_compute_stage_(is_compute_stage),
      allow_bda_tex_(is_compute_stage || allow_bda_tex),
      allow_bda_attr_(is_compute_stage || allow_bda_attr),
      enable_gpu_desc_walk_(enable_gpu_desc_walk && !mmu_mode_relaxed),
      mmu_mode_relaxed_(mmu_mode_relaxed),
      enable_bda_tlb_(enable_bda_tlb),
      enable_bda_tlb_subgroup_(enable_bda_tlb_subgroup),
      fau_binding_(fau_binding_override == 0xFFFFFFFFu ? layout_.fau_binding : fau_binding_override),
      used_ssbo_mask_(scan.used_ssbo_mask),
      direct_desc_plan_(direct_desc_plan) {
    srt_ssbos_.fill(SpvId{0u});
    addr_origin_.fill(VhStaticAddrOrigin{});
}

void VhMemLower::declare_descriptors_and_builtins(std::vector<SpvId> &out_interface) {
    t_void_ = mod_.type_void();
    t_bool_ = mod_.type_bool();
    t_u32_ = mod_.type_int(32u, false);
    t_v3u32_ = mod_.type_vector(t_u32_, 3u);

    const SpvTypeId t_rt_u32 = mod_.type_runtime_array(t_u32_);
    mod_.decorate_u32(t_rt_u32.as_id(), spv::Decoration::ArrayStride, 4u);

    const SpvTypeId ssbo_members[1] = {t_rt_u32};
    const SpvTypeId t_ssbo_blk = mod_.type_struct(ssbo_members, kStructTagSsboU32);
    mod_.decorate(t_ssbo_blk.as_id(), spv::Decoration::Block);
    mod_.member_decorate_u32(t_ssbo_blk, 0u, spv::Decoration::Offset, 0u);

    const SpvTypeId t_ptr_ssbo_blk = mod_.type_pointer(spv::StorageClass::StorageBuffer, t_ssbo_blk);
    t_ptr_ssbo_u32_ = mod_.type_pointer(spv::StorageClass::StorageBuffer, t_u32_);

    // Set 0 Binding 0: FAU SSBO
    fau_buf_ = mod_.emit_global_variable(t_ptr_ssbo_blk, spv::StorageClass::StorageBuffer);
    mod_.decorate_u32(fau_buf_, spv::Decoration::DescriptorSet, layout_.fau_set);
    mod_.decorate_u32(fau_buf_, spv::Decoration::Binding, fau_binding_);
    mod_.decorate(fau_buf_, spv::Decoration::NonWritable);
    out_interface.push_back(fau_buf_);
    if (debug_symbols_) mod_.debug_name(fau_buf_, "fau_buf");

    // Set 0 Binding 14 & Binding 15: 4,096-slot BDA Hash Table + Fault Feedback SSBO
    if (scan_.uses_bda) {
        t_u64_ = mod_.type_int(64u, false);
        t_ptr_ssbo_u64_ = mod_.type_pointer(spv::StorageClass::StorageBuffer, t_u64_);
        t_ptr_psb_u32_ = mod_.type_pointer(spv::StorageClass::PhysicalStorageBuffer, t_u32_);
        t_ptr_psb_u64_ = mod_.type_pointer(spv::StorageClass::PhysicalStorageBuffer, t_u64_);

        const SpvTypeId slot_members[2] = {t_u64_, t_u64_};
        const SpvTypeId t_slot = mod_.type_struct(slot_members, kStructTagBdaSlot);
        mod_.member_decorate_u32(t_slot, 0u, spv::Decoration::Offset, 0u);
        mod_.member_decorate_u32(t_slot, 1u, spv::Decoration::Offset, 8u);

        const SpvTypeId t_slot_arr = mod_.type_runtime_array(t_slot);
        mod_.decorate_u32(t_slot_arr.as_id(), spv::Decoration::ArrayStride, 16u);

        const SpvTypeId tbl_members[1] = {t_slot_arr};
        const SpvTypeId t_tbl_blk = mod_.type_struct(tbl_members, kStructTagBdaTable);
        mod_.decorate(t_tbl_blk.as_id(), spv::Decoration::Block);
        mod_.member_decorate_u32(t_tbl_blk, 0u, spv::Decoration::Offset, 0u);

        const SpvTypeId t_ptr_tbl = mod_.type_pointer(spv::StorageClass::StorageBuffer, t_tbl_blk);
        bda_table_buf_ = mod_.emit_global_variable(t_ptr_tbl, spv::StorageClass::StorageBuffer);
        mod_.decorate_u32(bda_table_buf_, spv::Decoration::DescriptorSet, layout_.bda_table_set);
        mod_.decorate_u32(bda_table_buf_, spv::Decoration::Binding, layout_.bda_table_binding);
        mod_.decorate(bda_table_buf_, spv::Decoration::NonWritable);
        out_interface.push_back(bda_table_buf_);

        fault_fb_buf_ = mod_.emit_global_variable(t_ptr_ssbo_blk, spv::StorageClass::StorageBuffer);
        mod_.decorate_u32(fault_fb_buf_, spv::Decoration::DescriptorSet, layout_.fault_fb_set);
        mod_.decorate_u32(fault_fb_buf_, spv::Decoration::Binding, layout_.fault_fb_binding);
        out_interface.push_back(fault_fb_buf_);

        const SpvTypeId t_ptr_priv_bool = mod_.type_pointer(spv::StorageClass::Private, t_bool_);
        bda_is_radix_var_ = mod_.emit_global_variable(t_ptr_priv_bool, spv::StorageClass::Private);
        out_interface.push_back(bda_is_radix_var_);
        if (enable_gpu_desc_walk_) {
            const SpvTypeId t_ptr_priv_u32 = mod_.type_pointer(spv::StorageClass::Private, t_u32_);
            const SpvTypeId t_ptr_priv_u64 = mod_.type_pointer(spv::StorageClass::Private, t_u64_);
            bda_mode_var_ = mod_.emit_global_variable(t_ptr_priv_u32, spv::StorageClass::Private);
            pt_l1_mask_var_ = mod_.emit_global_variable(t_ptr_priv_u32, spv::StorageClass::Private);
            pt_l1_bda_var_ = mod_.emit_global_variable(t_ptr_priv_u64, spv::StorageClass::Private);
            scratch_bda_var_ = mod_.emit_global_variable(t_ptr_priv_u64, spv::StorageClass::Private);
            out_interface.push_back(bda_mode_var_);
            out_interface.push_back(pt_l1_mask_var_);
            out_interface.push_back(pt_l1_bda_var_);
            out_interface.push_back(scratch_bda_var_);
        }

        if (enable_bda_tlb_) {
            const SpvTypeId t_ptr_priv_u64 = mod_.type_pointer(spv::StorageClass::Private, t_u64_);
            tlb_tag0_var_ = mod_.emit_global_variable(t_ptr_priv_u64, spv::StorageClass::Private);
            tlb_base0_var_ = mod_.emit_global_variable(t_ptr_priv_u64, spv::StorageClass::Private);
            tlb_tag1_var_ = mod_.emit_global_variable(t_ptr_priv_u64, spv::StorageClass::Private);
            tlb_base1_var_ = mod_.emit_global_variable(t_ptr_priv_u64, spv::StorageClass::Private);
            out_interface.push_back(tlb_tag0_var_);
            out_interface.push_back(tlb_base0_var_);
            out_interface.push_back(tlb_tag1_var_);
            out_interface.push_back(tlb_base1_var_);
            if (enable_bda_tlb_subgroup_) {
                mod_.require_capability(spv::Capability::GroupNonUniform);
                mod_.require_capability(spv::Capability::GroupNonUniformVote);
                mod_.require_capability(spv::Capability::GroupNonUniformBallot);
            }
            if (debug_symbols_) {
                mod_.debug_name(tlb_tag0_var_, "bda_tlb_tag0");
                mod_.debug_name(tlb_base0_var_, "bda_tlb_base0");
                mod_.debug_name(tlb_tag1_var_, "bda_tlb_tag1");
                mod_.debug_name(tlb_base1_var_, "bda_tlb_base1");
            }
        }
        if (debug_symbols_) {
            mod_.debug_name(bda_table_buf_, "bda_hash_table");
            mod_.debug_name(fault_fb_buf_, "fault_feedback");
        }
    }

    // Set 1 Binding 0..N-1: SRT SSBOs
    const uint32_t ssbo_cnt = std::min<uint32_t>(srt_ssbo_count_, layout_.srt_ssbo_count);
    for (uint32_t i = 0u; i < ssbo_cnt; ++i) {
        if ((scan_.used_ssbo_mask & (1u << i)) == 0u && !synthetic_short_ssbo0_) {
            continue;
        }
        srt_ssbos_[i] = mod_.emit_global_variable(t_ptr_ssbo_blk, spv::StorageClass::StorageBuffer);
        mod_.decorate_u32(srt_ssbos_[i], spv::Decoration::DescriptorSet, layout_.srt_ssbo_set);
        mod_.decorate_u32(srt_ssbos_[i], spv::Decoration::Binding, layout_.srt_ssbo_base_binding + i);
        out_interface.push_back(srt_ssbos_[i]);
        if (debug_symbols_) {
            char nm[24];
            std::snprintf(nm, sizeof(nm), "srt_ssbo_%u", i);
            mod_.debug_name(srt_ssbos_[i], nm);
        }
    }

    // Set 3 Binding 8 (WLS) + Workgroup shared array
    if (scan_.uses_wls && wls_words_ > 0u) {
        const SpvTypeId t_wg_arr = mod_.type_array(t_u32_, mod_.const_u32(wls_words_));
        const SpvTypeId t_ptr_wg_arr = mod_.type_pointer(spv::StorageClass::Workgroup, t_wg_arr);
        t_ptr_wg_u32_ = mod_.type_pointer(spv::StorageClass::Workgroup, t_u32_);
        wls_wg_arr_ = mod_.emit_global_variable(t_ptr_wg_arr, spv::StorageClass::Workgroup);
        out_interface.push_back(wls_wg_arr_);

        wls_ssbo_ = mod_.emit_global_variable(t_ptr_ssbo_blk, spv::StorageClass::StorageBuffer);
        mod_.decorate_u32(wls_ssbo_, spv::Decoration::DescriptorSet, layout_.storage_img_set);
        mod_.decorate_u32(wls_ssbo_, spv::Decoration::Binding, 8u);
        out_interface.push_back(wls_ssbo_);
        if (debug_symbols_) {
            mod_.debug_name(wls_wg_arr_, "wls_shared");
            mod_.debug_name(wls_ssbo_, "wls_ssbo");
        }
    }

    // Set 3 Binding 9 (TLS) + Private scratch array
    if (scan_.uses_tls && tls_words_ > 0u) {
        const SpvTypeId t_priv_arr = mod_.type_array(t_u32_, mod_.const_u32(tls_words_));
        const SpvTypeId t_ptr_priv_arr = mod_.type_pointer(spv::StorageClass::Private, t_priv_arr);
        t_ptr_priv_u32_ = mod_.type_pointer(spv::StorageClass::Private, t_u32_);
        tls_priv_arr_ = mod_.emit_global_variable(t_ptr_priv_arr, spv::StorageClass::Private);
        out_interface.push_back(tls_priv_arr_);

        tls_ssbo_ = mod_.emit_global_variable(t_ptr_ssbo_blk, spv::StorageClass::StorageBuffer);
        mod_.decorate_u32(tls_ssbo_, spv::Decoration::DescriptorSet, layout_.storage_img_set);
        mod_.decorate_u32(tls_ssbo_, spv::Decoration::Binding, 9u);
        out_interface.push_back(tls_ssbo_);
        if (debug_symbols_) {
            mod_.debug_name(tls_priv_arr_, "tls_private");
            mod_.debug_name(tls_ssbo_, "tls_ssbo");
        }
    }

    if (!is_compute_stage_) return;

    // Compute Built-ins: GlobalInvocationId, LocalInvocationId, WorkgroupId, LocalInvocationIndex
    const SpvTypeId t_ptr_in_v3u32 = mod_.type_pointer(spv::StorageClass::Input, t_v3u32_);
    const SpvTypeId t_ptr_in_u32 = mod_.type_pointer(spv::StorageClass::Input, t_u32_);

    gl_global_invoc_id_ = mod_.emit_global_variable(t_ptr_in_v3u32, spv::StorageClass::Input);
    mod_.decorate_u32(gl_global_invoc_id_, spv::Decoration::BuiltIn,
                      static_cast<uint32_t>(spv::BuiltIn::GlobalInvocationId));
    out_interface.push_back(gl_global_invoc_id_);

    gl_local_invoc_id_ = mod_.emit_global_variable(t_ptr_in_v3u32, spv::StorageClass::Input);
    mod_.decorate_u32(gl_local_invoc_id_, spv::Decoration::BuiltIn,
                      static_cast<uint32_t>(spv::BuiltIn::LocalInvocationId));
    out_interface.push_back(gl_local_invoc_id_);

    gl_workgroup_id_ = mod_.emit_global_variable(t_ptr_in_v3u32, spv::StorageClass::Input);
    mod_.decorate_u32(gl_workgroup_id_, spv::Decoration::BuiltIn,
                      static_cast<uint32_t>(spv::BuiltIn::WorkgroupId));
    out_interface.push_back(gl_workgroup_id_);

    gl_local_invoc_idx_ = mod_.emit_global_variable(t_ptr_in_u32, spv::StorageClass::Input);
    mod_.decorate_u32(gl_local_invoc_idx_, spv::Decoration::BuiltIn,
                      static_cast<uint32_t>(spv::BuiltIn::LocalInvocationIndex));
    out_interface.push_back(gl_local_invoc_idx_);

    if (debug_symbols_) {
        mod_.debug_name(gl_global_invoc_id_, "gl_GlobalInvocationID");
        mod_.debug_name(gl_local_invoc_id_, "gl_LocalInvocationID");
        mod_.debug_name(gl_workgroup_id_, "gl_WorkGroupID");
        mod_.debug_name(gl_local_invoc_idx_, "gl_LocalInvocationIndex");
    }
}

void VhMemLower::emit_bda_mode_init() {
    if (!scan_.uses_bda || !bda_is_radix_var_.valid() || !fault_fb_buf_.valid()) return;
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId fb6_idxs[2] = {c0, mod_.const_u32(6u)};
    const SpvId mode_word = mod_.emit_load(
        t_u32_, mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb6_idxs));
    const SpvId is_radix = mod_.emit_i_not_equal(t_bool_, mode_word, c0);
    mod_.emit_store(bda_is_radix_var_, is_radix);
    if (enable_gpu_desc_walk_ && bda_mode_var_.valid()) {
        mod_.emit_store(bda_mode_var_, mode_word);
        auto load_fb_u32 = [&](uint32_t idx) {
            const SpvId idxs[2] = {c0, mod_.const_u32(idx)};
            return mod_.emit_load(
                t_u32_, mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, idxs));
        };
        auto load_fb_u64 = [&](uint32_t lo_idx) {
            const SpvId lo = mod_.emit_u_convert(t_u64_, load_fb_u32(lo_idx));
            const SpvId hi = mod_.emit_u_convert(t_u64_, load_fb_u32(lo_idx + 1u));
            return mod_.emit_bitwise_or(
                t_u64_, lo, mod_.emit_shift_left_logical(t_u64_, hi, mod_.const_u64(32ULL)));
        };
        mod_.emit_store(pt_l1_mask_var_, load_fb_u32(7u));
        mod_.emit_store(pt_l1_bda_var_, load_fb_u64(8u));
        mod_.emit_store(scratch_bda_var_, load_fb_u64(10u));
    }
    if (enable_bda_tlb_ && tlb_tag0_var_.valid()) {
        const SpvId c_empty_tag = mod_.const_u64(~0ULL);
        const SpvId c0_u64 = mod_.const_u64(0ULL);
        mod_.emit_store(tlb_tag0_var_, c_empty_tag);
        mod_.emit_store(tlb_base0_var_, c0_u64);
        mod_.emit_store(tlb_tag1_var_, c_empty_tag);
        mod_.emit_store(tlb_base1_var_, c0_u64);
    }
}

void VhMemLower::emit_bda_walk_page_helper() {
    if (!scan_.uses_bda || fn_bda_walk_page_.valid()) return;

    const SpvTypeId params[2] = {t_u64_, t_u32_};
    const SpvTypeId t_fn = mod_.type_function(t_u64_, params);
    const SpvTypeId t_ptr_fn_u32 = mod_.type_pointer(spv::StorageClass::Function, t_u32_);
    const SpvTypeId t_ptr_fn_u64 = mod_.type_pointer(spv::StorageClass::Function, t_u64_);

    fn_bda_walk_page_ = mod_.emit_function(t_u64_, spv::FunctionControlMask::DontInline, t_fn.as_id());
    const SpvId p_vpn = mod_.emit_function_parameter(t_u64_);
    const SpvId p_fault_access = mod_.emit_function_parameter(t_u32_);

    if (debug_symbols_) {
        mod_.debug_name(fn_bda_walk_page_, "fn_bda_walk_page");
        mod_.debug_name(p_vpn, "vpn");
        mod_.debug_name(p_fault_access, "fault_access");
    }

    const SpvId c0_u32 = mod_.const_u32(0u);
    const SpvId c1_u32 = mod_.const_u32(1u);
    const SpvId c2_u32 = mod_.const_u32(2u);
    const SpvId c_slots = mod_.const_u32(kBdaHashSlots);
    const SpvId c_mask = mod_.const_u32(kBdaHashMask);
    const SpvId c0_u64 = mod_.const_u64(0ULL);
    const SpvId c1_u64 = mod_.const_u64(1ULL);
    const SpvId c_mult = mod_.const_u64(kBdaHashMult);
    const SpvId c_shift_u64 = mod_.const_u64(kBdaHashShift);
    const uint32_t align8[1] = {8u};

    (void)mod_.emit_label();
    const SpvId probe_var = mod_.emit_function_variable(t_ptr_fn_u32);
    const SpvId res_var = mod_.emit_function_variable(t_ptr_fn_u64);
    mod_.emit_store(probe_var, c0_u32);
    mod_.emit_store(res_var, c0_u64);

    const SpvId is_radix = mod_.emit_load(t_bool_, bda_is_radix_var_);
    const SpvId l1_chunk = mod_.emit_shift_right_logical(t_u64_, p_vpn, mod_.const_u64(10ULL));
    const SpvId l1_key = mod_.emit_bitwise_or(t_u64_, l1_chunk, mod_.const_u64(1ULL << 63));

    const SpvLabelId lbl_ret = mod_.alloc_label_id();

    if (enable_gpu_desc_walk_ && bda_mode_var_.valid()) {
        const SpvId bda_mode = mod_.emit_load(t_u32_, bda_mode_var_);
        const SpvId is_persistent = mod_.emit_i_equal(t_bool_, bda_mode, c2_u32);

        const SpvLabelId lbl_pt_entry = mod_.alloc_label_id();
        const SpvLabelId lbl_legacy_entry = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_ret.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_persistent, lbl_pt_entry.as_id(), lbl_legacy_entry.as_id());

        // Persistent 2-level GPU PT walk via PhysicalStorageBuffer (bda_mode == 2)
        mod_.emit_label_id(lbl_pt_entry);
        const SpvId pt_mask = mod_.emit_load(t_u32_, pt_l1_mask_var_);
        const SpvId pt_slots = mod_.emit_i_add(t_u32_, pt_mask, c1_u32);
        const SpvId pt_l1_bda = mod_.emit_load(t_u64_, pt_l1_bda_var_);
        const SpvId pt_prod = mod_.emit_i_mul(t_u64_, l1_key, c_mult);
        const SpvId pt_hash = mod_.emit_shift_right_logical(t_u64_, pt_prod, c_shift_u64);
        const SpvId pt_start = mod_.emit_bitwise_and(t_u32_, mod_.emit_u_convert(t_u32_, pt_hash), pt_mask);

        const SpvLabelId lbl_pt_hdr = mod_.alloc_label_id();
        const SpvLabelId lbl_pt_body = mod_.alloc_label_id();
        const SpvLabelId lbl_pt_cont = mod_.alloc_label_id();
        const SpvLabelId lbl_pt_merge = mod_.alloc_label_id();

        mod_.emit_branch(lbl_pt_hdr.as_id());

        mod_.emit_label_id(lbl_pt_hdr);
        const SpvId pt_probe = mod_.emit_load(t_u32_, probe_var);
        const SpvId pt_in_range = mod_.emit_u_less_than(t_bool_, pt_probe, pt_slots);
        mod_.emit_loop_merge(lbl_pt_merge.as_id(), lbl_pt_cont.as_id(), spv::LoopControlMask::None);
        mod_.emit_branch_conditional(pt_in_range, lbl_pt_body.as_id(), lbl_pt_merge.as_id());

        mod_.emit_label_id(lbl_pt_body);
        const SpvId pt_slot = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_i_add(t_u32_, pt_start, pt_probe), pt_mask);
        const SpvId pt_slot_va = mod_.emit_i_add(
            t_u64_, pt_l1_bda,
            mod_.emit_shift_left_logical(t_u64_, mod_.emit_u_convert(t_u64_, pt_slot), mod_.const_u64(4ULL)));
        const SpvId pt_host_bda = mod_.emit_load(
            t_u64_,
            mod_.emit_convert_u_to_ptr(t_ptr_psb_u64_, mod_.emit_i_add(t_u64_, pt_slot_va, mod_.const_u64(8ULL))),
            spv::MemoryAccessMask::Aligned, align8);
        const SpvId pt_slot_key = mod_.emit_load(
            t_u64_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u64_, pt_slot_va),
            spv::MemoryAccessMask::Aligned, align8);
        const SpvId pt_empty = mod_.emit_i_equal(t_bool_, pt_host_bda, c0_u64);
        const SpvId pt_match = mod_.emit_i_equal(t_bool_, pt_slot_key, l1_key);
        const SpvId pt_done = mod_.emit_logical_or(t_bool_, pt_empty, pt_match);
        mod_.emit_store(res_var, mod_.emit_select(t_u64_, pt_match, pt_host_bda, c0_u64));
        mod_.emit_branch_conditional(pt_done, lbl_pt_merge.as_id(), lbl_pt_cont.as_id());

        mod_.emit_label_id(lbl_pt_cont);
        mod_.emit_store(probe_var, mod_.emit_i_add(t_u32_, pt_probe, c1_u32));
        mod_.emit_branch(lbl_pt_hdr.as_id());

        mod_.emit_label_id(lbl_pt_merge);
        const SpvId pt_raw_l1 = mod_.emit_load(t_u64_, res_var);
        const SpvId pt_l1_ok = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u64_, pt_raw_l1, c1_u64), c0_u64);
        const SpvLabelId lbl_pt_l2 = mod_.alloc_label_id();
        const SpvLabelId lbl_pt_miss = mod_.alloc_label_id();
        const SpvLabelId lbl_pt_done = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_pt_done.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(pt_l1_ok, lbl_pt_l2.as_id(), lbl_pt_miss.as_id());

        mod_.emit_label_id(lbl_pt_l2);
        const SpvId pt_l2_base = mod_.emit_bitwise_and(t_u64_, pt_raw_l1, mod_.const_u64(~1ULL));
        const SpvId pt_l2_idx = mod_.emit_bitwise_and(t_u64_, p_vpn, mod_.const_u64(0x3FFULL));
        const SpvId pt_pte_va = mod_.emit_i_add(
            t_u64_, pt_l2_base, mod_.emit_shift_left_logical(t_u64_, pt_l2_idx, mod_.const_u64(3ULL)));
        const SpvId pte = mod_.emit_load(
            t_u64_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u64_, pt_pte_va),
            spv::MemoryAccessMask::Aligned, align8);
        const SpvId is_write_acc = mod_.emit_i_equal(t_bool_, p_fault_access, c2_u32);
        const SpvId need_perm = mod_.emit_select(t_u64_, is_write_acc, mod_.const_u64(5ULL), mod_.const_u64(3ULL));
        const SpvId perm_ok = mod_.emit_i_equal(
            t_bool_, mod_.emit_bitwise_and(t_u64_, pte, need_perm), need_perm);
        const SpvId pte_valid = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u64_, pte, c1_u64), c0_u64);
        const SpvId pte_addr = mod_.emit_bitwise_and(t_u64_, pte, mod_.const_u64(~0xFFFULL));
        // Sentinel encoding: 0ULL = translation fault, 1ULL = permission fault, >=2ULL = 4 KiB page base.
        const SpvId fault_sentinel = mod_.emit_select(t_u64_, pte_valid, c1_u64, c0_u64);
        const SpvId pt_final = mod_.emit_select(t_u64_, perm_ok, pte_addr, fault_sentinel);
        mod_.emit_store(res_var, pt_final);
        mod_.emit_branch(lbl_pt_done.as_id());

        mod_.emit_label_id(lbl_pt_miss);
        mod_.emit_store(res_var, c0_u64);
        mod_.emit_branch(lbl_pt_done.as_id());

        mod_.emit_label_id(lbl_pt_done);
        mod_.emit_branch(lbl_ret.as_id());

        mod_.emit_label_id(lbl_legacy_entry);
    }

    const SpvId lookup_key = mod_.emit_select(t_u64_, is_radix, l1_key, p_vpn);
    const SpvId prod = mod_.emit_i_mul(t_u64_, lookup_key, c_mult);
    const SpvId hash_u64 = mod_.emit_shift_right_logical(t_u64_, prod, c_shift_u64);
    const SpvId start_slot = mod_.emit_bitwise_and(t_u32_, mod_.emit_u_convert(t_u32_, hash_u64), c_mask);

    const SpvLabelId lbl_hdr = mod_.alloc_label_id();
    const SpvLabelId lbl_body = mod_.alloc_label_id();
    const SpvLabelId lbl_cont = mod_.alloc_label_id();
    const SpvLabelId lbl_merge = mod_.alloc_label_id();

    mod_.emit_branch(lbl_hdr.as_id());

    mod_.emit_label_id(lbl_hdr);
    const SpvId probe = mod_.emit_load(t_u32_, probe_var);
    const SpvId in_range = mod_.emit_u_less_than(t_bool_, probe, c_slots);
    mod_.emit_loop_merge(lbl_merge.as_id(), lbl_cont.as_id(), spv::LoopControlMask::None);
    mod_.emit_branch_conditional(in_range, lbl_body.as_id(), lbl_merge.as_id());

    mod_.emit_label_id(lbl_body);
    const SpvId slot_idx = mod_.emit_bitwise_and(t_u32_, mod_.emit_i_add(t_u32_, start_slot, probe), c_mask);
    const SpvId bda_idxs[3] = {c0_u32, slot_idx, c1_u32};
    const SpvId bda_ptr = mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, bda_idxs);
    const SpvId host_bda = mod_.emit_load(t_u64_, bda_ptr);
    const SpvId vpn_idxs[3] = {c0_u32, slot_idx, c0_u32};
    const SpvId vpn_ptr = mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, vpn_idxs);
    const SpvId slot_vpn = mod_.emit_load(t_u64_, vpn_ptr);
    const SpvId is_empty = mod_.emit_i_equal(t_bool_, host_bda, c0_u64);
    const SpvId is_match = mod_.emit_i_equal(t_bool_, slot_vpn, lookup_key);
    const SpvId done = mod_.emit_logical_or(t_bool_, is_empty, is_match);
    mod_.emit_store(res_var, mod_.emit_select(t_u64_, is_match, host_bda, c0_u64));
    mod_.emit_branch_conditional(done, lbl_merge.as_id(), lbl_cont.as_id());

    mod_.emit_label_id(lbl_cont);
    mod_.emit_store(probe_var, mod_.emit_i_add(t_u32_, probe, c1_u32));
    mod_.emit_branch(lbl_hdr.as_id());

    mod_.emit_label_id(lbl_merge);
    const SpvId raw_hit = mod_.emit_load(t_u64_, res_var);
    const SpvId raw_l1_bit = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u64_, raw_hit, c1_u64), c0_u64);
    const SpvId hit_is_l1 = mod_.emit_logical_and(t_bool_, is_radix, raw_l1_bit);

    const SpvLabelId lbl_l2 = mod_.alloc_label_id();
    const SpvLabelId lbl_direct = mod_.alloc_label_id();
    const SpvLabelId lbl_leg_done = mod_.alloc_label_id();
    mod_.emit_selection_merge(lbl_leg_done.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(hit_is_l1, lbl_l2.as_id(), lbl_direct.as_id());

    mod_.emit_label_id(lbl_l2);
    const SpvId l2_base = mod_.emit_bitwise_and(t_u64_, raw_hit, mod_.const_u64(~1ULL));
    const SpvId l2_idx = mod_.emit_bitwise_and(t_u64_, p_vpn, mod_.const_u64(0x3FFULL));
    const SpvId l2_entry_va = mod_.emit_i_add(
        t_u64_, l2_base, mod_.emit_shift_left_logical(t_u64_, l2_idx, mod_.const_u64(3ULL)));
    const SpvId leaf_bda = mod_.emit_load(
        t_u64_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u64_, l2_entry_va),
        spv::MemoryAccessMask::Aligned, align8);
    mod_.emit_store(res_var, leaf_bda);
    mod_.emit_branch(lbl_leg_done.as_id());

    mod_.emit_label_id(lbl_direct);
    mod_.emit_store(res_var, raw_hit);
    mod_.emit_branch(lbl_leg_done.as_id());

    mod_.emit_label_id(lbl_leg_done);
    mod_.emit_branch(lbl_ret.as_id());

    mod_.emit_label_id(lbl_ret);
    mod_.emit_return_value(mod_.emit_load(t_u64_, res_var));
    mod_.emit_function_end();
}

void VhMemLower::emit_bda_translate_helper() {
    if (!scan_.uses_bda || fn_bda_translate_.valid()) return;
    const bool use_bda_tlb = enable_bda_tlb_ && tlb_tag0_var_.valid();
    const bool use_sg_bcast = use_bda_tlb && enable_bda_tlb_subgroup_;
    if (use_bda_tlb) {
        emit_bda_walk_page_helper();
    }

    const SpvTypeId params[3] = {t_u64_, t_u32_, t_u32_};
    const SpvTypeId t_fn = mod_.type_function(t_u64_, params);
    const SpvTypeId t_ptr_fn_u32 = mod_.type_pointer(spv::StorageClass::Function, t_u32_);
    const SpvTypeId t_ptr_fn_u64 = mod_.type_pointer(spv::StorageClass::Function, t_u64_);

    /* P7.2a (v157) + v199 outlining gate: Keep fn_bda_translate_ Inline on small/medium shaders
     * so RADV ACO hoists wavefront-uniform BDA addresses into SGPRs, but switch to DontInline on
     * large BDA-dense shaders (e.g. >256 insns or >32 BDA ops like going_under 0x2662a90fb7e0302e
     * with 326 calls) to prevent Lavapipe LLVM MCJIT IR explosion and 240s+ compile timeouts. */
    const bool large_bda_shader = (scan_.insn_count > 256u || scan_.bda_op_count > 8u || (!is_compute_stage_ && allow_bda_attr_));
    const spv::FunctionControlMask xlate_fc =
        (use_bda_tlb && !large_bda_shader) ? spv::FunctionControlMask::Inline
                                           : spv::FunctionControlMask::DontInline;
    fn_bda_translate_ = mod_.emit_function(t_u64_, xlate_fc, t_fn.as_id());
    const SpvId p_guest_va = mod_.emit_function_parameter(t_u64_);
    const SpvId p_fault_pc = mod_.emit_function_parameter(t_u32_);
    const SpvId p_fault_access = mod_.emit_function_parameter(t_u32_);

    if (debug_symbols_) {
        mod_.debug_name(fn_bda_translate_, "fn_bda_translate");
        mod_.debug_name(p_guest_va, "guest_va");
        mod_.debug_name(p_fault_pc, "fault_pc");
        mod_.debug_name(p_fault_access, "fault_access");
    }

    const SpvId c0_u32 = mod_.const_u32(0u);
    const SpvId c1_u32 = mod_.const_u32(1u);
    const SpvId c2_u32 = mod_.const_u32(2u);
    const SpvId c3_u32 = mod_.const_u32(3u);
    const SpvId c4_u32 = mod_.const_u32(4u);
    const SpvId c5_u32 = mod_.const_u32(5u);
    const SpvId c_slots = mod_.const_u32(kBdaHashSlots);
    const SpvId c_mask = mod_.const_u32(kBdaHashMask);
    const SpvId c0_u64 = mod_.const_u64(0ULL);
    const SpvId c_va_mask = mod_.const_u64(kGuestVaMask);
    const SpvId c_12_u64 = mod_.const_u64(12ULL);
    const SpvId c_off_mask = mod_.const_u64(0xFFFULL);
    const SpvId c_mult = mod_.const_u64(kBdaHashMult);
    const SpvId c_shift_u64 = mod_.const_u64(kBdaHashShift);
    const SpvId c_32_u64 = mod_.const_u64(32ULL);

    // Entry block: declare Function variables first (§2.16.1)
    (void)mod_.emit_label();
    const SpvId probe_var = mod_.emit_function_variable(t_ptr_fn_u32);
    const SpvId res_var = mod_.emit_function_variable(t_ptr_fn_u64);
    const SpvId ftype_var = mod_.emit_function_variable(t_ptr_fn_u32);
    if (use_bda_tlb) {
        const SpvId walk_res_var = mod_.emit_function_variable(t_ptr_fn_u64);
        const SpvId elected_var = mod_.emit_function_variable(t_ptr_fn_u64);
        mod_.emit_store(probe_var, c0_u32);
        mod_.emit_store(res_var, c0_u64);
        mod_.emit_store(ftype_var, mod_.const_u32(kFaultTypeTranslation));
        mod_.emit_store(walk_res_var, c0_u64);
        mod_.emit_store(elected_var, c0_u64);

        const SpvId masked_va = mod_.emit_bitwise_and(t_u64_, p_guest_va, c_va_mask);
        const SpvId vpn = mod_.emit_shift_right_logical(t_u64_, masked_va, c_12_u64);
        const SpvId page_off = mod_.emit_bitwise_and(t_u64_, masked_va, c_off_mask);
        const SpvId is_write_acc = mod_.emit_i_equal(t_bool_, p_fault_access, c2_u32);
        const SpvId tlb_tag = mod_.emit_bitwise_or(
            t_u64_, vpn,
            mod_.emit_select(t_u64_, is_write_acc, mod_.const_u64(1ULL << 62), c0_u64));

        const SpvLabelId lbl_resolved = mod_.alloc_label_id();
        const SpvLabelId lbl_hit0 = mod_.alloc_label_id();
        const SpvLabelId lbl_chk1 = mod_.alloc_label_id();
        const SpvLabelId lbl_hit1 = mod_.alloc_label_id();
        const SpvLabelId lbl_tlb_miss = mod_.alloc_label_id();
        const SpvLabelId lbl_chk1_merge = mod_.alloc_label_id();

        const SpvId tag0 = mod_.emit_load(t_u64_, tlb_tag0_var_);
        const SpvId hit0 = mod_.emit_i_equal(t_bool_, tag0, tlb_tag);
        mod_.emit_selection_merge(lbl_resolved.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(hit0, lbl_hit0.as_id(), lbl_chk1.as_id());

        mod_.emit_label_id(lbl_hit0);
        mod_.emit_store(res_var, mod_.emit_i_add(t_u64_, mod_.emit_load(t_u64_, tlb_base0_var_), page_off));
        mod_.emit_branch(lbl_resolved.as_id());

        mod_.emit_label_id(lbl_chk1);
        const SpvId tag1 = mod_.emit_load(t_u64_, tlb_tag1_var_);
        const SpvId hit1 = mod_.emit_i_equal(t_bool_, tag1, tlb_tag);
        mod_.emit_selection_merge(lbl_chk1_merge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(hit1, lbl_hit1.as_id(), lbl_tlb_miss.as_id());

        mod_.emit_label_id(lbl_hit1);
        mod_.emit_store(res_var, mod_.emit_i_add(t_u64_, mod_.emit_load(t_u64_, tlb_base1_var_), page_off));
        mod_.emit_branch(lbl_chk1_merge.as_id());

        mod_.emit_label_id(lbl_tlb_miss);
        if (use_sg_bcast) {
            const SpvId c_sg_scope = mod_.const_u32(3u); /* spv::Scope::Subgroup */
            const SpvId first_vpn = mod_.emit_group_non_uniform_broadcast_first(t_u64_, c_sg_scope, vpn);
            const SpvId first_acc = mod_.emit_group_non_uniform_broadcast_first(t_u32_, c_sg_scope, p_fault_access);
            const SpvId same_vpn = mod_.emit_i_equal(t_bool_, vpn, first_vpn);
            const SpvId same_acc = mod_.emit_i_equal(t_bool_, p_fault_access, first_acc);
            const SpvId all_same = mod_.emit_group_non_uniform_all(
                t_bool_, c_sg_scope, mod_.emit_logical_and(t_bool_, same_vpn, same_acc));

            const SpvLabelId lbl_sg_uniform = mod_.alloc_label_id();
            const SpvLabelId lbl_sg_divergent = mod_.alloc_label_id();
            const SpvLabelId lbl_walk_done = mod_.alloc_label_id();
            mod_.emit_selection_merge(lbl_walk_done.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(all_same, lbl_sg_uniform.as_id(), lbl_sg_divergent.as_id());

            mod_.emit_label_id(lbl_sg_uniform);
            mod_.emit_store(elected_var, c0_u64);
            const SpvId is_elected = mod_.emit_group_non_uniform_elect(t_bool_, c_sg_scope);
            const SpvLabelId lbl_sg_elected = mod_.alloc_label_id();
            const SpvLabelId lbl_sg_elect_done = mod_.alloc_label_id();
            mod_.emit_selection_merge(lbl_sg_elect_done.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(is_elected, lbl_sg_elected.as_id(), lbl_sg_elect_done.as_id());

            mod_.emit_label_id(lbl_sg_elected);
            const SpvId u_args[2] = {first_vpn, first_acc};
            mod_.emit_store(elected_var, mod_.emit_function_call(t_u64_, fn_bda_walk_page_, u_args));
            mod_.emit_branch(lbl_sg_elect_done.as_id());

            mod_.emit_label_id(lbl_sg_elect_done);
            const SpvId bcast_res = mod_.emit_group_non_uniform_broadcast_first(
                t_u64_, c_sg_scope, mod_.emit_load(t_u64_, elected_var));
            mod_.emit_store(walk_res_var, bcast_res);
            mod_.emit_branch(lbl_walk_done.as_id());

            mod_.emit_label_id(lbl_sg_divergent);
            const SpvId d_args[2] = {vpn, p_fault_access};
            mod_.emit_store(walk_res_var, mod_.emit_function_call(t_u64_, fn_bda_walk_page_, d_args));
            mod_.emit_branch(lbl_walk_done.as_id());

            mod_.emit_label_id(lbl_walk_done);
        } else {
            const SpvId w_args[2] = {vpn, p_fault_access};
            mod_.emit_store(walk_res_var, mod_.emit_function_call(t_u64_, fn_bda_walk_page_, w_args));
        }

        const SpvId wres = mod_.emit_load(t_u64_, walk_res_var);
        const SpvId walk_ok = mod_.emit_u_greater_than(t_bool_, wres, mod_.const_u64(1ULL));
        const SpvLabelId lbl_tlb_fill = mod_.alloc_label_id();
        const SpvLabelId lbl_tlb_fault = mod_.alloc_label_id();
        const SpvLabelId lbl_miss_done = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_miss_done.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(walk_ok, lbl_tlb_fill.as_id(), lbl_tlb_fault.as_id());

        mod_.emit_label_id(lbl_tlb_fill);
        mod_.emit_store(tlb_tag1_var_, tag0);
        mod_.emit_store(tlb_base1_var_, mod_.emit_load(t_u64_, tlb_base0_var_));
        mod_.emit_store(tlb_tag0_var_, tlb_tag);
        mod_.emit_store(tlb_base0_var_, wres);
        mod_.emit_store(res_var, mod_.emit_i_add(t_u64_, wres, page_off));
        mod_.emit_branch(lbl_miss_done.as_id());

        mod_.emit_label_id(lbl_tlb_fault);
        const SpvId is_perm_f = mod_.emit_i_equal(t_bool_, wres, mod_.const_u64(1ULL));
        mod_.emit_store(ftype_var, mod_.emit_select(
            t_u32_, is_perm_f, mod_.const_u32(kFaultTypePermission), mod_.const_u32(kFaultTypeTranslation)));
        mod_.emit_store(res_var, c0_u64);
        mod_.emit_branch(lbl_miss_done.as_id());

        mod_.emit_label_id(lbl_miss_done);
        mod_.emit_branch(lbl_chk1_merge.as_id());

        mod_.emit_label_id(lbl_chk1_merge);
        mod_.emit_branch(lbl_resolved.as_id());

        mod_.emit_label_id(lbl_resolved);
        const SpvId res = mod_.emit_load(t_u64_, res_var);
        const char *fault_log_env = std::getenv("VULKEND_BDA_FAULT_LOG");
        const bool emit_fault_log = mmu_mode_relaxed_
            ? (fault_log_env && fault_log_env[0] == '1')
            : !(fault_log_env && fault_log_env[0] == '0');
        if (emit_fault_log) {
            const SpvId is_unmapped = mod_.emit_i_equal(t_bool_, res, c0_u64);

            const SpvLabelId lbl_fault = mod_.alloc_label_id();
            const SpvLabelId lbl_record = mod_.alloc_label_id();
            const SpvLabelId lbl_fault_done = mod_.alloc_label_id();
            const SpvLabelId lbl_ret = mod_.alloc_label_id();

            // ARM Valhall bit-63 null/discard sentinel (0x8000000000000000 + small offset):
            // DDK uses this for unbound XFB/storage buffers; return 0 without logging a BDA fault.
            const SpvId is_null_discard = mod_.emit_i_equal(
                t_bool_,
                mod_.emit_bitwise_and(t_u64_, p_guest_va, mod_.const_u64(0xFFFFFFFFFFFF0000ULL)),
                mod_.const_u64(0x8000000000000000ULL));
            const SpvId should_fault = mod_.emit_logical_and(
                t_bool_, is_unmapped, mod_.emit_logical_not(t_bool_, is_null_discard));

            mod_.emit_selection_merge(lbl_ret.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(should_fault, lbl_fault.as_id(), lbl_ret.as_id());

            mod_.emit_label_id(lbl_fault);
            const SpvId fb0_idxs[2] = {c0_u32, c0_u32};
            const SpvId fb0_ptr = mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb0_idxs);
            const SpvId prev_cnt = mod_.emit_atomic_i_add(
                t_u32_, fb0_ptr, mod_.const_u32(kSpvScopeDevice), mod_.const_u32(kSpvMemSemNone), c1_u32);
            const SpvId first_fault = mod_.emit_i_equal(t_bool_, prev_cnt, c0_u32);

            mod_.emit_selection_merge(lbl_fault_done.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(first_fault, lbl_record.as_id(), lbl_fault_done.as_id());

            mod_.emit_label_id(lbl_record);
            const SpvId fb1_idxs[2] = {c0_u32, c1_u32};
            const SpvId fb2_idxs[2] = {c0_u32, c2_u32};
            const SpvId fb3_idxs[2] = {c0_u32, c3_u32};
            const SpvId fb4_idxs[2] = {c0_u32, c4_u32};
            const SpvId fb5_idxs[2] = {c0_u32, c5_u32};
            const SpvId va_lo = mod_.emit_u_convert(t_u32_, p_guest_va);
            const SpvId va_hi = mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, p_guest_va, c_32_u64));
            mod_.emit_store(mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb1_idxs),
                            mod_.emit_load(t_u32_, ftype_var));
            mod_.emit_store(mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb2_idxs), va_lo);
            mod_.emit_store(mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb3_idxs), va_hi);
            mod_.emit_store(mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb4_idxs), p_fault_pc);
            mod_.emit_store(mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb5_idxs), p_fault_access);
            mod_.emit_branch(lbl_fault_done.as_id());

            mod_.emit_label_id(lbl_fault_done);
            if (enable_gpu_desc_walk_ && bda_mode_var_.valid() && scratch_bda_var_.valid()) {
                const SpvId is_pers = mod_.emit_i_equal(t_bool_, mod_.emit_load(t_u32_, bda_mode_var_), c2_u32);
                const SpvId sb = mod_.emit_load(t_u64_, scratch_bda_var_);
                const SpvId sb_ok = mod_.emit_logical_and(
                    t_bool_, is_pers, mod_.emit_i_not_equal(t_bool_, sb, c0_u64));
                const SpvId safe_res = mod_.emit_select(
                    t_u64_, sb_ok, mod_.emit_i_add(t_u64_, sb, page_off), c0_u64);
                mod_.emit_store(res_var, safe_res);
            }
            mod_.emit_branch(lbl_ret.as_id());

            mod_.emit_label_id(lbl_ret);
            mod_.emit_return_value(mod_.emit_load(t_u64_, res_var));
        } else {
            SpvId final_res = res;
            if (enable_gpu_desc_walk_ && bda_mode_var_.valid() && scratch_bda_var_.valid()) {
                const SpvId is_unmapped = mod_.emit_i_equal(t_bool_, res, c0_u64);
                const SpvId is_pers = mod_.emit_i_equal(t_bool_, mod_.emit_load(t_u32_, bda_mode_var_), c2_u32);
                const SpvId sb = mod_.emit_load(t_u64_, scratch_bda_var_);
                const SpvId sb_ok = mod_.emit_logical_and(
                    t_bool_, is_pers, mod_.emit_i_not_equal(t_bool_, sb, c0_u64));
                const SpvId safe_res = mod_.emit_select(
                    t_u64_, sb_ok, mod_.emit_i_add(t_u64_, sb, page_off), c0_u64);
                final_res = mod_.emit_select(t_u64_, is_unmapped, safe_res, res);
            }
            mod_.emit_return_value(final_res);
        }
        mod_.emit_function_end();

        if (scan_.uses_srt_dir_ea) {
            emit_srt_dir_ea_helper();
        }
    } else {
    mod_.emit_store(probe_var, c0_u32);
    mod_.emit_store(res_var, c0_u64);
    mod_.emit_store(ftype_var, mod_.const_u32(kFaultTypeTranslation));

    const SpvId masked_va = mod_.emit_bitwise_and(t_u64_, p_guest_va, c_va_mask);
    const SpvId vpn = mod_.emit_shift_right_logical(t_u64_, masked_va, c_12_u64);
    const SpvId page_off = mod_.emit_bitwise_and(t_u64_, masked_va, c_off_mask);

    const SpvId is_radix = mod_.emit_load(t_bool_, bda_is_radix_var_);
    const SpvId l1_chunk = mod_.emit_shift_right_logical(t_u64_, vpn, mod_.const_u64(10ULL));
    const SpvId l1_key = mod_.emit_bitwise_or(t_u64_, l1_chunk, mod_.const_u64(1ULL << 63));
    const uint32_t align8[1] = {8u};

    const SpvLabelId lbl_resolved = mod_.alloc_label_id();
    SpvId is_persistent{0u};

    if (enable_gpu_desc_walk_ && bda_mode_var_.valid()) {
        const SpvId bda_mode = mod_.emit_load(t_u32_, bda_mode_var_);
        is_persistent = mod_.emit_i_equal(t_bool_, bda_mode, c2_u32);

        const SpvLabelId lbl_pt_entry = mod_.alloc_label_id();
        const SpvLabelId lbl_legacy_entry = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_resolved.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_persistent, lbl_pt_entry.as_id(), lbl_legacy_entry.as_id());

        // Persistent 2-level GPU PT walk via PhysicalStorageBuffer (bda_mode == 2)
        mod_.emit_label_id(lbl_pt_entry);
        const SpvId pt_mask = mod_.emit_load(t_u32_, pt_l1_mask_var_);
        const SpvId pt_slots = mod_.emit_i_add(t_u32_, pt_mask, c1_u32);
        const SpvId pt_l1_bda = mod_.emit_load(t_u64_, pt_l1_bda_var_);
        const SpvId pt_prod = mod_.emit_i_mul(t_u64_, l1_key, c_mult);
        const SpvId pt_hash = mod_.emit_shift_right_logical(t_u64_, pt_prod, c_shift_u64);
        const SpvId pt_start = mod_.emit_bitwise_and(t_u32_, mod_.emit_u_convert(t_u32_, pt_hash), pt_mask);

        const SpvLabelId lbl_pt_hdr = mod_.alloc_label_id();
        const SpvLabelId lbl_pt_body = mod_.alloc_label_id();
        const SpvLabelId lbl_pt_cont = mod_.alloc_label_id();
        const SpvLabelId lbl_pt_merge = mod_.alloc_label_id();

        mod_.emit_branch(lbl_pt_hdr.as_id());

        mod_.emit_label_id(lbl_pt_hdr);
        const SpvId pt_probe = mod_.emit_load(t_u32_, probe_var);
        const SpvId pt_in_range = mod_.emit_u_less_than(t_bool_, pt_probe, pt_slots);
        mod_.emit_loop_merge(lbl_pt_merge.as_id(), lbl_pt_cont.as_id(), spv::LoopControlMask::None);
        mod_.emit_branch_conditional(pt_in_range, lbl_pt_body.as_id(), lbl_pt_merge.as_id());

        mod_.emit_label_id(lbl_pt_body);
        const SpvId pt_slot = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_i_add(t_u32_, pt_start, pt_probe), pt_mask);
        const SpvId pt_slot_va = mod_.emit_i_add(
            t_u64_, pt_l1_bda,
            mod_.emit_shift_left_logical(t_u64_, mod_.emit_u_convert(t_u64_, pt_slot), mod_.const_u64(4ULL)));
        const SpvId pt_host_bda = mod_.emit_load(
            t_u64_,
            mod_.emit_convert_u_to_ptr(t_ptr_psb_u64_, mod_.emit_i_add(t_u64_, pt_slot_va, mod_.const_u64(8ULL))),
            spv::MemoryAccessMask::Aligned, align8);
        const SpvId pt_slot_key = mod_.emit_load(
            t_u64_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u64_, pt_slot_va),
            spv::MemoryAccessMask::Aligned, align8);
        const SpvId pt_empty = mod_.emit_i_equal(t_bool_, pt_host_bda, c0_u64);
        const SpvId pt_match = mod_.emit_i_equal(t_bool_, pt_slot_key, l1_key);
        const SpvId pt_done = mod_.emit_logical_or(t_bool_, pt_empty, pt_match);
        mod_.emit_store(res_var, mod_.emit_select(t_u64_, pt_match, pt_host_bda, c0_u64));
        mod_.emit_branch_conditional(pt_done, lbl_pt_merge.as_id(), lbl_pt_cont.as_id());

        mod_.emit_label_id(lbl_pt_cont);
        mod_.emit_store(probe_var, mod_.emit_i_add(t_u32_, pt_probe, c1_u32));
        mod_.emit_branch(lbl_pt_hdr.as_id());

        mod_.emit_label_id(lbl_pt_merge);
        const SpvId pt_raw_l1 = mod_.emit_load(t_u64_, res_var);
        const SpvId pt_l1_ok = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u64_, pt_raw_l1, mod_.const_u64(1ULL)), c0_u64);
        const SpvLabelId lbl_pt_l2 = mod_.alloc_label_id();
        const SpvLabelId lbl_pt_miss = mod_.alloc_label_id();
        const SpvLabelId lbl_pt_done = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_pt_done.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(pt_l1_ok, lbl_pt_l2.as_id(), lbl_pt_miss.as_id());

        mod_.emit_label_id(lbl_pt_l2);
        const SpvId pt_l2_base = mod_.emit_bitwise_and(t_u64_, pt_raw_l1, mod_.const_u64(~1ULL));
        const SpvId pt_l2_idx = mod_.emit_bitwise_and(t_u64_, vpn, mod_.const_u64(0x3FFULL));
        const SpvId pt_pte_va = mod_.emit_i_add(
            t_u64_, pt_l2_base, mod_.emit_shift_left_logical(t_u64_, pt_l2_idx, mod_.const_u64(3ULL)));
        const SpvId pte = mod_.emit_load(
            t_u64_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u64_, pt_pte_va),
            spv::MemoryAccessMask::Aligned, align8);
        const SpvId is_write_acc = mod_.emit_i_equal(t_bool_, p_fault_access, c2_u32);
        const SpvId need_perm = mod_.emit_select(t_u64_, is_write_acc, mod_.const_u64(5ULL), mod_.const_u64(3ULL));
        const SpvId perm_ok = mod_.emit_i_equal(
            t_bool_, mod_.emit_bitwise_and(t_u64_, pte, need_perm), need_perm);
        const SpvId pte_valid = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u64_, pte, mod_.const_u64(1ULL)), c0_u64);
        const SpvId pte_addr = mod_.emit_bitwise_and(t_u64_, pte, mod_.const_u64(~0xFFFULL));
        const SpvId pt_final = mod_.emit_select(
            t_u64_, perm_ok, mod_.emit_i_add(t_u64_, pte_addr, page_off), c0_u64);
        mod_.emit_store(res_var, pt_final);
        const SpvId perm_fault_type = mod_.emit_select(
            t_u32_, pte_valid, mod_.const_u32(kFaultTypePermission), mod_.const_u32(kFaultTypeTranslation));
        mod_.emit_store(ftype_var, perm_fault_type);
        mod_.emit_branch(lbl_pt_done.as_id());

        mod_.emit_label_id(lbl_pt_miss);
        mod_.emit_store(res_var, c0_u64);
        mod_.emit_branch(lbl_pt_done.as_id());

        mod_.emit_label_id(lbl_pt_done);
        mod_.emit_branch(lbl_resolved.as_id());

        mod_.emit_label_id(lbl_legacy_entry);
    }

    const SpvId lookup_key = mod_.emit_select(t_u64_, is_radix, l1_key, vpn);
    const SpvId prod = mod_.emit_i_mul(t_u64_, lookup_key, c_mult);
    const SpvId hash_u64 = mod_.emit_shift_right_logical(t_u64_, prod, c_shift_u64);
    const SpvId start_slot = mod_.emit_bitwise_and(t_u32_, mod_.emit_u_convert(t_u32_, hash_u64), c_mask);

    const SpvLabelId lbl_hdr = mod_.alloc_label_id();
    const SpvLabelId lbl_body = mod_.alloc_label_id();
    const SpvLabelId lbl_check_vpn = mod_.alloc_label_id();
    const SpvLabelId lbl_found = mod_.alloc_label_id();
    const SpvLabelId lbl_after_match = mod_.alloc_label_id();
    const SpvLabelId lbl_after_empty = mod_.alloc_label_id();
    const SpvLabelId lbl_cont = mod_.alloc_label_id();
    const SpvLabelId lbl_merge = mod_.alloc_label_id();

    mod_.emit_branch(lbl_hdr.as_id());

    // Single linear-probe loop over bda_table_buf_[0..16383]
    mod_.emit_label_id(lbl_hdr);
    const SpvId probe = mod_.emit_load(t_u32_, probe_var);
    const SpvId in_range = mod_.emit_u_less_than(t_bool_, probe, c_slots);
    mod_.emit_loop_merge(lbl_merge.as_id(), lbl_cont.as_id(), spv::LoopControlMask::None);
    mod_.emit_branch_conditional(in_range, lbl_body.as_id(), lbl_merge.as_id());

    mod_.emit_label_id(lbl_body);
    const SpvId slot_idx = mod_.emit_bitwise_and(t_u32_, mod_.emit_i_add(t_u32_, start_slot, probe), c_mask);
    const SpvId bda_idxs[3] = {c0_u32, slot_idx, c1_u32};
    const SpvId bda_ptr = mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, bda_idxs);
    const SpvId host_bda = mod_.emit_load(t_u64_, bda_ptr);
    const SpvId is_empty = mod_.emit_i_equal(t_bool_, host_bda, c0_u64);

    mod_.emit_selection_merge(lbl_after_empty.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_empty, lbl_merge.as_id(), lbl_check_vpn.as_id());

    mod_.emit_label_id(lbl_check_vpn);
    const SpvId vpn_idxs[3] = {c0_u32, slot_idx, c0_u32};
    const SpvId vpn_ptr = mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, vpn_idxs);
    const SpvId slot_vpn = mod_.emit_load(t_u64_, vpn_ptr);
    const SpvId is_match = mod_.emit_i_equal(t_bool_, slot_vpn, lookup_key);

    mod_.emit_selection_merge(lbl_after_match.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_match, lbl_found.as_id(), lbl_after_match.as_id());

    mod_.emit_label_id(lbl_found);
    mod_.emit_store(res_var, host_bda);
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_after_match);
    mod_.emit_branch(lbl_after_empty.as_id());

    mod_.emit_label_id(lbl_after_empty);
    mod_.emit_branch(lbl_cont.as_id());

    mod_.emit_label_id(lbl_cont);
    const SpvId next_probe = mod_.emit_i_add(t_u32_, probe, c1_u32);
    mod_.emit_store(probe_var, next_probe);
    mod_.emit_branch(lbl_hdr.as_id());

    // Resolve either L2 leaf pointer (bit 0 == 1) or direct 4 KiB page BDA (bit 0 == 0).
    mod_.emit_label_id(lbl_merge);
    const SpvId raw_hit = mod_.emit_load(t_u64_, res_var);
    const SpvId hit_nonzero = mod_.emit_i_not_equal(t_bool_, raw_hit, c0_u64);
    const SpvId raw_l1_bit = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u64_, raw_hit, mod_.const_u64(1ULL)), c0_u64);
    const SpvId hit_is_l1 = mod_.emit_logical_and(t_bool_, is_radix, raw_l1_bit);

    const SpvLabelId lbl_l2 = mod_.alloc_label_id();
    const SpvLabelId lbl_direct = mod_.alloc_label_id();
    const SpvLabelId lbl_leg_done = mod_.alloc_label_id();
    mod_.emit_selection_merge(lbl_leg_done.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(hit_is_l1, lbl_l2.as_id(), lbl_direct.as_id());

    mod_.emit_label_id(lbl_l2);
    const SpvId l2_base = mod_.emit_bitwise_and(t_u64_, raw_hit, mod_.const_u64(~1ULL));
    const SpvId l2_idx = mod_.emit_bitwise_and(t_u64_, vpn, mod_.const_u64(0x3FFULL));
    const SpvId l2_entry_va = mod_.emit_i_add(
        t_u64_, l2_base, mod_.emit_shift_left_logical(t_u64_, l2_idx, mod_.const_u64(3ULL)));
    const SpvId leaf_bda = mod_.emit_load(
        t_u64_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u64_, l2_entry_va),
        spv::MemoryAccessMask::Aligned, align8);
    const SpvId leaf_ok = mod_.emit_i_not_equal(t_bool_, leaf_bda, c0_u64);
    const SpvId l2_res = mod_.emit_select(t_u64_, leaf_ok, mod_.emit_i_add(t_u64_, leaf_bda, page_off), c0_u64);
    mod_.emit_store(res_var, l2_res);
    mod_.emit_branch(lbl_leg_done.as_id());

    mod_.emit_label_id(lbl_direct);
    const SpvId dir_res = mod_.emit_select(t_u64_, hit_nonzero, mod_.emit_i_add(t_u64_, raw_hit, page_off), c0_u64);
    mod_.emit_store(res_var, dir_res);
    mod_.emit_branch(lbl_leg_done.as_id());

    mod_.emit_label_id(lbl_leg_done);
    mod_.emit_branch(lbl_resolved.as_id());

    mod_.emit_label_id(lbl_resolved);
    const SpvId res = mod_.emit_load(t_u64_, res_var);
    const char *fault_log_env_nt = std::getenv("VULKEND_BDA_FAULT_LOG");
    const bool emit_fault_log_nt = mmu_mode_relaxed_
        ? (fault_log_env_nt && fault_log_env_nt[0] == '1')
        : !(fault_log_env_nt && fault_log_env_nt[0] == '0');
    if (emit_fault_log_nt) {
        const SpvId is_unmapped = mod_.emit_i_equal(t_bool_, res, c0_u64);

        const SpvLabelId lbl_fault = mod_.alloc_label_id();
        const SpvLabelId lbl_record = mod_.alloc_label_id();
        const SpvLabelId lbl_fault_done = mod_.alloc_label_id();
        const SpvLabelId lbl_ret = mod_.alloc_label_id();

        const SpvId is_null_discard = mod_.emit_i_equal(
            t_bool_,
            mod_.emit_bitwise_and(t_u64_, p_guest_va, mod_.const_u64(0xFFFFFFFFFFFF0000ULL)),
            mod_.const_u64(0x8000000000000000ULL));
        const SpvId should_fault = mod_.emit_logical_and(
            t_bool_, is_unmapped, mod_.emit_logical_not(t_bool_, is_null_discard));

        mod_.emit_selection_merge(lbl_ret.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(should_fault, lbl_fault.as_id(), lbl_ret.as_id());

        mod_.emit_label_id(lbl_fault);
        const SpvId fb0_idxs[2] = {c0_u32, c0_u32};
        const SpvId fb0_ptr = mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb0_idxs);
        const SpvId prev_cnt = mod_.emit_atomic_i_add(
            t_u32_, fb0_ptr, mod_.const_u32(kSpvScopeDevice), mod_.const_u32(kSpvMemSemNone), c1_u32);
        const SpvId first_fault = mod_.emit_i_equal(t_bool_, prev_cnt, c0_u32);

        mod_.emit_selection_merge(lbl_fault_done.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(first_fault, lbl_record.as_id(), lbl_fault_done.as_id());

        mod_.emit_label_id(lbl_record);
        const SpvId fb1_idxs[2] = {c0_u32, c1_u32};
        const SpvId fb2_idxs[2] = {c0_u32, c2_u32};
        const SpvId fb3_idxs[2] = {c0_u32, c3_u32};
        const SpvId fb4_idxs[2] = {c0_u32, c4_u32};
        const SpvId fb5_idxs[2] = {c0_u32, c5_u32};
        const SpvId va_lo = mod_.emit_u_convert(t_u32_, p_guest_va);
        const SpvId va_hi = mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, p_guest_va, c_32_u64));
        mod_.emit_store(mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb1_idxs),
                        mod_.emit_load(t_u32_, ftype_var));
        mod_.emit_store(mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb2_idxs), va_lo);
        mod_.emit_store(mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb3_idxs), va_hi);
        mod_.emit_store(mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb4_idxs), p_fault_pc);
        mod_.emit_store(mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, fb5_idxs), p_fault_access);
        mod_.emit_branch(lbl_fault_done.as_id());

        mod_.emit_label_id(lbl_fault_done);
        if (enable_gpu_desc_walk_ && scratch_bda_var_.valid()) {
            const SpvId sb = mod_.emit_load(t_u64_, scratch_bda_var_);
            const SpvId sb_ok = mod_.emit_logical_and(
                t_bool_, is_persistent, mod_.emit_i_not_equal(t_bool_, sb, c0_u64));
            const SpvId safe_res = mod_.emit_select(
                t_u64_, sb_ok, mod_.emit_i_add(t_u64_, sb, page_off), c0_u64);
            mod_.emit_store(res_var, safe_res);
        }
        mod_.emit_branch(lbl_ret.as_id());

        mod_.emit_label_id(lbl_ret);
        mod_.emit_return_value(mod_.emit_load(t_u64_, res_var));
    } else {
        mod_.emit_return_value(res);
    }
    mod_.emit_function_end();

    if (scan_.uses_srt_dir_ea) {
        emit_srt_dir_ea_helper();
    }
    }

    // Emit %fn_tex_dir_find_slot(u32 key30) -> u32 (matched base slot or 0) only when needed
    const bool need_tex_dir_find =
        (allow_bda_tex_ && scan_.uses_bda_tex) ||
        ((allow_bda_tex_ || allow_bda_attr_) && scan_.uses_tex_dir_lookup);
    if (need_tex_dir_find && bda_table_buf_.valid() && !fn_tex_dir_find_slot_.valid()) {
        const SpvTypeId tex_params[1] = {t_u32_};
        const SpvTypeId t_tex_fn = mod_.type_function(t_u32_, tex_params);
        fn_tex_dir_find_slot_ = mod_.emit_function(t_u32_, spv::FunctionControlMask::DontInline, t_tex_fn.as_id());
        const SpvId p_key30 = mod_.emit_function_parameter(t_u32_);
        if (debug_symbols_) {
            mod_.debug_name(fn_tex_dir_find_slot_, "fn_tex_dir_find_slot");
            mod_.debug_name(p_key30, "key30");
        }

        (void)mod_.emit_label();
        const SpvId p_var = mod_.emit_function_variable(t_ptr_fn_u32);
        const SpvId r_var = mod_.emit_function_variable(t_ptr_fn_u32);
        mod_.emit_store(p_var, c0_u32);
        mod_.emit_store(r_var, c0_u32);

        const SpvId target_key = mod_.emit_bitwise_or(
            t_u64_, mod_.const_u64(1ULL << 63), mod_.emit_u_convert(t_u64_, p_key30));
        const SpvId key_mask = mod_.const_u64(0x80000000FFFFFFFFULL);
        const SpvId h0 = mod_.emit_shift_right_logical(
            t_u32_, mod_.emit_i_mul(t_u32_, p_key30, mod_.const_u32(kDirFibHashMult)),
            mod_.const_u32(kTexDirHashShift));
        const SpvId c_steps = mod_.const_u32(kTexDirProbeSteps);
        const SpvId c_hmask = mod_.const_u32(kTexDirHashMask);
        SpvId c_base = mod_.const_u32(kTexDirOffset);
        if (enable_gpu_desc_walk_ && bda_mode_var_.valid()) {
            const SpvId is_pt = mod_.emit_i_equal(
                t_bool_, mod_.emit_load(t_u32_, bda_mode_var_), mod_.const_u32(2u));
            c_base = mod_.emit_select(
                t_u32_, is_pt, mod_.const_u32(kCompactTexDirOffset), c_base);
        }

        const SpvLabelId l_hdr = mod_.alloc_label_id();
        const SpvLabelId l_body = mod_.alloc_label_id();
        const SpvLabelId l_cont = mod_.alloc_label_id();
        const SpvLabelId l_merge = mod_.alloc_label_id();

        mod_.emit_branch(l_hdr.as_id());

        mod_.emit_label_id(l_hdr);
        const SpvId pv = mod_.emit_load(t_u32_, p_var);
        const SpvId in_rng = mod_.emit_u_less_than(t_bool_, pv, c_steps);
        mod_.emit_loop_merge(l_merge.as_id(), l_cont.as_id(), spv::LoopControlMask::None);
        mod_.emit_branch_conditional(in_rng, l_body.as_id(), l_merge.as_id());

        mod_.emit_label_id(l_body);
        const SpvId bucket = mod_.emit_bitwise_and(t_u32_, mod_.emit_i_add(t_u32_, h0, pv), c_hmask);
        const SpvId s0 = mod_.emit_i_add(t_u32_, c_base, mod_.emit_i_mul(t_u32_, bucket, c3_u32));
        const SpvId idx00[3] = {c0_u32, s0, c0_u32};
        const SpvId cur_w0 = mod_.emit_load(t_u64_, mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, idx00));
        const SpvId is_emp = mod_.emit_i_equal(t_bool_, cur_w0, c0_u64);
        const SpvId is_hit = mod_.emit_i_equal(t_bool_, mod_.emit_bitwise_and(t_u64_, cur_w0, key_mask), target_key);
        const SpvId is_done = mod_.emit_logical_or(t_bool_, is_emp, is_hit);
        mod_.emit_store(r_var, mod_.emit_select(t_u32_, is_hit, s0, c0_u32));
        mod_.emit_branch_conditional(is_done, l_merge.as_id(), l_cont.as_id());

        mod_.emit_label_id(l_cont);
        mod_.emit_store(p_var, mod_.emit_i_add(t_u32_, pv, c1_u32));
        mod_.emit_branch(l_hdr.as_id());

        mod_.emit_label_id(l_merge);
        mod_.emit_return_value(mod_.emit_load(t_u32_, r_var));
        mod_.emit_function_end();
    }

    // Emit %fn_samp_dir_lookup(u32 key30) -> u64 (matched sampler word0 or 0) only when needed
    if (allow_bda_tex_ && scan_.uses_bda_tex_samp && bda_table_buf_.valid() && !fn_samp_dir_lookup_.valid()) {
        const SpvTypeId smp_params[1] = {t_u32_};
        const SpvTypeId t_smp_fn = mod_.type_function(t_u64_, smp_params);
        fn_samp_dir_lookup_ = mod_.emit_function(t_u64_, spv::FunctionControlMask::None, t_smp_fn.as_id());
        const SpvId p_key30 = mod_.emit_function_parameter(t_u32_);
        if (debug_symbols_) {
            mod_.debug_name(fn_samp_dir_lookup_, "fn_samp_dir_lookup");
            mod_.debug_name(p_key30, "key30");
        }

        (void)mod_.emit_label();
        const SpvId p_var = mod_.emit_function_variable(t_ptr_fn_u32);
        const SpvId r_var = mod_.emit_function_variable(t_ptr_fn_u64);
        mod_.emit_store(p_var, c0_u32);
        mod_.emit_store(r_var, c0_u64);

        const SpvId target_key = mod_.emit_bitwise_or(
            t_u64_, mod_.const_u64(1ULL << 63), mod_.emit_u_convert(t_u64_, p_key30));
        const SpvId key_mask = mod_.const_u64(0x800000003FFFFFFFULL);
        const SpvId h0 = mod_.emit_shift_right_logical(
            t_u32_, mod_.emit_i_mul(t_u32_, p_key30, mod_.const_u32(kDirFibHashMult)),
            mod_.const_u32(kSampDirHashShift));
        const SpvId c_steps = mod_.const_u32(kSampDirProbeSteps);
        const SpvId c_hmask = mod_.const_u32(kSampDirHashMask);
        SpvId c_base = mod_.const_u32(kSampDirOffset);
        if (enable_gpu_desc_walk_ && bda_mode_var_.valid()) {
            const SpvId is_pt = mod_.emit_i_equal(
                t_bool_, mod_.emit_load(t_u32_, bda_mode_var_), mod_.const_u32(2u));
            c_base = mod_.emit_select(
                t_u32_, is_pt, mod_.const_u32(kCompactSampDirOffset), c_base);
        }

        const SpvLabelId l_hdr = mod_.alloc_label_id();
        const SpvLabelId l_body = mod_.alloc_label_id();
        const SpvLabelId l_cont = mod_.alloc_label_id();
        const SpvLabelId l_merge = mod_.alloc_label_id();

        mod_.emit_branch(l_hdr.as_id());

        mod_.emit_label_id(l_hdr);
        const SpvId pv = mod_.emit_load(t_u32_, p_var);
        const SpvId in_rng = mod_.emit_u_less_than(t_bool_, pv, c_steps);
        mod_.emit_loop_merge(l_merge.as_id(), l_cont.as_id(), spv::LoopControlMask::None);
        mod_.emit_branch_conditional(in_rng, l_body.as_id(), l_merge.as_id());

        mod_.emit_label_id(l_body);
        const SpvId bucket = mod_.emit_bitwise_and(t_u32_, mod_.emit_i_add(t_u32_, h0, pv), c_hmask);
        const SpvId s0 = mod_.emit_i_add(t_u32_, c_base, bucket);
        const SpvId idx00[3] = {c0_u32, s0, c0_u32};
        const SpvId cur_w0 = mod_.emit_load(t_u64_, mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, idx00));
        const SpvId is_emp = mod_.emit_i_equal(t_bool_, cur_w0, c0_u64);
        const SpvId is_hit = mod_.emit_i_equal(t_bool_, mod_.emit_bitwise_and(t_u64_, cur_w0, key_mask), target_key);
        const SpvId is_done = mod_.emit_logical_or(t_bool_, is_emp, is_hit);
        mod_.emit_store(r_var, mod_.emit_select(t_u64_, is_hit, cur_w0, c0_u64));
        mod_.emit_branch_conditional(is_done, l_merge.as_id(), l_cont.as_id());

        mod_.emit_label_id(l_cont);
        mod_.emit_store(p_var, mod_.emit_i_add(t_u32_, pv, c1_u32));
        mod_.emit_branch(l_hdr.as_id());

        mod_.emit_label_id(l_merge);
        mod_.emit_return_value(mod_.emit_load(t_u64_, r_var));
        mod_.emit_function_end();
    }

    if (allow_bda_tex_ && scan_.uses_bda_tex && !fn_sample_texel_bda_.valid()) {
        const SpvTypeId t_v4u32 = mod_.type_vector(t_u32_, 4u);
        const SpvTypeId st_params[12] = {
            t_u64_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_,
            t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_,
        };
        const SpvTypeId t_st_fn = mod_.type_function(t_v4u32, st_params);
        fn_sample_texel_bda_ = mod_.emit_function(t_v4u32, spv::FunctionControlMask::DontInline, t_st_fn.as_id());
        if (debug_symbols_) {
            mod_.debug_name(fn_sample_texel_bda_, "fn_sample_texel_bda");
        }
        TexDirEntry ent{};
        ent.plane_va = mod_.emit_function_parameter(t_u64_);
        ent.width = mod_.emit_function_parameter(t_u32_);
        ent.height = mod_.emit_function_parameter(t_u32_);
        ent.max_z = mod_.emit_function_parameter(t_u32_);
        ent.row_stride = mod_.emit_function_parameter(t_u32_);
        ent.slice_stride = mod_.emit_function_parameter(t_u32_);
        ent.bpp = mod_.emit_function_parameter(t_u32_);
        ent.flags = mod_.emit_function_parameter(t_u32_);
        const SpvId p_x = mod_.emit_function_parameter(t_u32_);
        const SpvId p_y = mod_.emit_function_parameter(t_u32_);
        const SpvId p_z = mod_.emit_function_parameter(t_u32_);
        const SpvId p_pc = mod_.emit_function_parameter(t_u32_);
        (void)mod_.emit_label();
        ent.valid_va = mod_.emit_i_not_equal(t_bool_, ent.plane_va, mod_.const_u64(0ULL));
        const auto vals = emit_sample_texel_bda(ent, p_x, p_y, p_z, p_pc, nullptr);
        mod_.emit_return_value(mod_.emit_composite_construct(t_v4u32, vals));
        mod_.emit_function_end();
    }

    if (allow_bda_tex_ && scan_.uses_bda_tex_single && !fn_tex_single_bda_.valid()) {
        const SpvTypeId t_v4u32 = mod_.type_vector(t_u32_, 4u);
        // Outlined %fn_tex_single_bda(tbl, idx, smp_tbl, smp_idx, x_bits, y_bits, z_bits, dim_flags, pc_bytes, lod_bits, texel_off, dref_bits) -> v4u32
        const SpvTypeId ts_params[12] = {
            t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_,
        };
        const SpvTypeId t_ts_fn = mod_.type_function(t_v4u32, ts_params);
        fn_tex_single_bda_ = mod_.emit_function(t_v4u32, spv::FunctionControlMask::DontInline, t_ts_fn.as_id());
        if (debug_symbols_) {
            mod_.debug_name(fn_tex_single_bda_, "fn_tex_single_bda");
        }
        const SpvId p_tbl = mod_.emit_function_parameter(t_u32_);
        const SpvId p_idx = mod_.emit_function_parameter(t_u32_);
        const SpvId p_stbl = mod_.emit_function_parameter(t_u32_);
        const SpvId p_sidx = mod_.emit_function_parameter(t_u32_);
        const SpvId p_xb = mod_.emit_function_parameter(t_u32_);
        const SpvId p_yb = mod_.emit_function_parameter(t_u32_);
        const SpvId p_zb = mod_.emit_function_parameter(t_u32_);
        const SpvId p_dflags = mod_.emit_function_parameter(t_u32_);
        const SpvId p_ts_pc = mod_.emit_function_parameter(t_u32_);
        const SpvId p_lod_bits = mod_.emit_function_parameter(t_u32_);
        const SpvId p_texel_off = mod_.emit_function_parameter(t_u32_);
        const SpvId p_dref_bits = mod_.emit_function_parameter(t_u32_);
        (void)mod_.emit_label();

        const SpvId c0 = mod_.const_u32(0u);
        const SpvTypeId t_f32 = mod_.type_float(32u);
        const SpvTypeId t_s32 = mod_.type_int(32u, true);
        const SpvId zero_f = mod_.const_f32(0.0f);
        const SpvTypeId t_ptr_fn_u32 = mod_.type_pointer(spv::StorageClass::Function, t_u32_);
        const SpvTypeId t_ptr_fn_f32 = mod_.type_pointer(spv::StorageClass::Function, t_f32);
        const SpvId tap_i_var = mod_.emit_variable(t_ptr_fn_u32, spv::StorageClass::Function);
        SpvId acc_var[4] = {SpvId{0u}, SpvId{0u}, SpvId{0u}, SpvId{0u}};
        SpvId raw_var[4] = {SpvId{0u}, SpvId{0u}, SpvId{0u}, SpvId{0u}};
        for (uint32_t c = 0u; c < 4u; ++c) {
            acc_var[c] = mod_.emit_variable(t_ptr_fn_f32, spv::StorageClass::Function);
            raw_var[c] = mod_.emit_variable(t_ptr_fn_u32, spv::StorageClass::Function);
        }
        auto extract_s4 = [&](SpvId word, uint32_t shift) -> SpvId {
            const SpvId shl_v = mod_.emit_shift_left_logical(t_u32_, word, mod_.const_u32(28u - shift));
            return mod_.emit_shift_right_arithmetic(t_s32, mod_.emit_bitcast(t_s32, shl_v), mod_.const_u32(28u));
        };
        const SpvId off_x_s = extract_s4(p_texel_off, 0u);
        const SpvId off_y_s = extract_s4(p_texel_off, 8u);
        const SpvId off_z_s = extract_s4(p_texel_off, 16u);
        const SpvId dim_u32 = mod_.emit_bitwise_and(t_u32_, p_dflags, mod_.const_u32(3u));
        const SpvId is_dim0 = mod_.emit_i_equal(t_bool_, dim_u32, c0);
        const SpvId is_dim2 = mod_.emit_i_equal(t_bool_, dim_u32, mod_.const_u32(2u));
        const SpvId is_array = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u32_, p_dflags, mod_.const_u32(4u)), c0);
        const SpvId is_compare = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u32_, p_dflags, mod_.const_u32(8u)), c0);
        const SpvId dref_f = mod_.emit_bitcast(t_f32, p_dref_bits);

        const SpvId lod_f = mod_.emit_bitcast(t_f32, p_lod_bits);
        const SpvId lod_plus_half[1] = {mod_.emit_f_add(t_f32, lod_f, mod_.const_f32(0.5f))};
        const SpvId mip_s32 = mod_.emit_convert_f_to_s(
            t_s32, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, lod_plus_half));
        TexDirEntry ts_ent = emit_tex_dir_entry(p_tbl, p_idx, 0u, mip_s32);
        const SampDirEntry smp = emit_samp_dir_lookup(p_stbl, p_sidx);
        ts_ent.flags = mod_.emit_select(
            t_u32_, smp.srgb_override,
            mod_.emit_bitwise_and(t_u32_, ts_ent.flags, mod_.const_u32(~0x80u)),
            ts_ent.flags);
        const SpvId uf = mod_.emit_bitcast(t_f32, p_xb);
        const SpvId vf = mod_.emit_bitcast(t_f32, p_yb);
        const SpvId wf = mod_.emit_convert_u_to_f(t_f32, ts_ent.width);
        const SpvId hf = mod_.emit_convert_u_to_f(t_f32, ts_ent.height);
        const SpvId su = mod_.emit_f_add(
            t_f32,
            mod_.emit_select(t_f32, smp.normalized, mod_.emit_f_mul(t_f32, uf, wf), uf),
            mod_.emit_convert_s_to_f(t_f32, off_x_s));
        const SpvId sv_raw = mod_.emit_f_add(
            t_f32,
            mod_.emit_select(t_f32, smp.normalized, mod_.emit_f_mul(t_f32, vf, hf), vf),
            mod_.emit_convert_s_to_f(t_f32, off_y_s));
        const SpvId sv = mod_.emit_select(t_f32, is_dim0, mod_.const_f32(0.0f), sv_raw);

        const SpvId zf = mod_.emit_bitcast(t_f32, p_zb);
        const SpvId df = mod_.emit_convert_u_to_f(t_f32, ts_ent.max_z);
        const SpvId sz = mod_.emit_f_add(
            t_f32,
            mod_.emit_select(t_f32, smp.normalized, mod_.emit_f_mul(t_f32, zf, df), zf),
            mod_.emit_convert_s_to_f(t_f32, off_z_s));
        const SpvId sz_arg[1] = {sz};
        const SpvId iz_3d = emit_wrap_coord_s32(
            mod_.emit_convert_f_to_s(t_s32, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, sz_arg)),
            ts_ent.max_z, smp.wrap_r);
        const SpvId za_arg[1] = {mod_.emit_f_add(t_f32, zf, mod_.const_f32(0.5f))};
        const SpvId iz_arr = emit_wrap_coord_s32(
            mod_.emit_convert_f_to_s(t_s32, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, za_arg)),
            ts_ent.max_z, mod_.const_u32(9u));
        const SpvId iz = mod_.emit_select(t_u32_, is_dim2, iz_3d,
                                          mod_.emit_select(t_u32_, is_array, iz_arr, c0));

        const SpvLabelId lbl_lin = mod_.alloc_label_id();
        const SpvLabelId lbl_near = mod_.alloc_label_id();
        const SpvLabelId lbl_fmerge = mod_.alloc_label_id();
        const SpvId one_f = mod_.const_f32(1.0f);
        mod_.emit_selection_merge(lbl_fmerge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(smp.linear_filter, lbl_lin.as_id(), lbl_near.as_id());

        mod_.emit_label_id(lbl_lin);
        const SpvId half_f = mod_.const_f32(0.5f);
        const SpvId one_s = mod_.const_i32(1);
        const SpvId fx = mod_.emit_f_sub(t_f32, su, half_f);
        const SpvId fx_arg[1] = {fx};
        const SpvId fx_fl = mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, fx_arg);
        const SpvId x0_s = mod_.emit_convert_f_to_s(t_s32, fx_fl);
        const SpvId ax = mod_.emit_f_sub(t_f32, fx, fx_fl);
        const SpvId inv_ax = mod_.emit_f_sub(t_f32, one_f, ax);
        const SpvId wx0 = emit_wrap_coord_s32(x0_s, ts_ent.width, smp.wrap_s);
        const SpvId wx1 = emit_wrap_coord_s32(mod_.emit_i_add(t_s32, x0_s, one_s), ts_ent.width, smp.wrap_s);

        const SpvId fy = mod_.emit_f_sub(t_f32, sv, half_f);
        const SpvId fy_arg[1] = {fy};
        const SpvId fy_fl = mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, fy_arg);
        const SpvId y0_s = mod_.emit_convert_f_to_s(t_s32, fy_fl);
        const SpvId ay_raw = mod_.emit_f_sub(t_f32, fy, fy_fl);
        const SpvId ay = mod_.emit_select(t_f32, is_dim0, zero_f, ay_raw);
        const SpvId inv_ay = mod_.emit_f_sub(t_f32, one_f, ay);
        const SpvId wy0 = mod_.emit_select(t_u32_, is_dim0, c0, emit_wrap_coord_s32(y0_s, ts_ent.height, smp.wrap_t));
        const SpvId wy1 = mod_.emit_select(t_u32_, is_dim0, c0, emit_wrap_coord_s32(mod_.emit_i_add(t_s32, y0_s, one_s), ts_ent.height, smp.wrap_t));
        mod_.emit_branch(lbl_fmerge.as_id());

        mod_.emit_label_id(lbl_near);
        const SpvId su_arg[1] = {su};
        const SpvId sv_arg[1] = {sv};
        const SpvId ix_s = mod_.emit_convert_f_to_s(t_s32, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, su_arg));
        const SpvId ix = emit_wrap_coord_s32(ix_s, ts_ent.width, smp.wrap_s);
        const SpvId iy_raw = emit_wrap_coord_s32(
            mod_.emit_convert_f_to_s(t_s32, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, sv_arg)),
            ts_ent.height, smp.wrap_t);
        const SpvId iy = mod_.emit_select(t_u32_, is_dim0, c0, iy_raw);
        mod_.emit_branch(lbl_fmerge.as_id());

        mod_.emit_label_id(lbl_fmerge);
        auto sel_phi_u32 = [&](SpvId lv, SpvId nv) -> SpvId {
            const SpvPairIdId ops[2] = {{lv, lbl_lin.as_id()}, {nv, lbl_near.as_id()}};
            return mod_.emit_phi(t_u32_, ops);
        };
        auto sel_phi_f32 = [&](SpvId lv, SpvId nv) -> SpvId {
            const SpvPairIdId ops[2] = {{lv, lbl_lin.as_id()}, {nv, lbl_near.as_id()}};
            return mod_.emit_phi(t_f32, ops);
        };
        const SpvId p_wx0 = sel_phi_u32(wx0, ix);
        const SpvId p_wx1 = sel_phi_u32(wx1, ix);
        const SpvId p_wy0 = sel_phi_u32(wy0, iy);
        const SpvId p_wy1 = sel_phi_u32(wy1, iy);
        const SpvId p_ax = sel_phi_f32(ax, zero_f);
        const SpvId p_inv_ax = sel_phi_f32(inv_ax, one_f);
        const SpvId p_ay = sel_phi_f32(ay, zero_f);
        const SpvId p_inv_ay = sel_phi_f32(inv_ay, one_f);
        const SpvId tap_count = mod_.emit_select(t_u32_, smp.linear_filter, mod_.const_u32(4u), mod_.const_u32(1u));

        // Single-call tap loop (1 tap for nearest, 4 taps for bilinear) avoids 5x inlining
        // of fn_sample_texel_bda_ in drivers like RADV/NIR that ignore DontInline.
        mod_.emit_store(tap_i_var, c0);
        for (uint32_t c = 0u; c < 4u; ++c) {
            mod_.emit_store(acc_var[c], zero_f);
            mod_.emit_store(raw_var[c], c0);
        }
        const SpvLabelId lbl_tap_hdr = mod_.alloc_label_id();
        const SpvLabelId lbl_tap_body = mod_.alloc_label_id();
        const SpvLabelId lbl_tap_cont = mod_.alloc_label_id();
        const SpvLabelId lbl_tap_merge = mod_.alloc_label_id();
        mod_.emit_branch(lbl_tap_hdr.as_id());

        mod_.emit_label_id(lbl_tap_hdr);
        const SpvId tap_i = mod_.emit_load(t_u32_, tap_i_var);
        const SpvId has_more = mod_.emit_u_less_than(t_bool_, tap_i, tap_count);
        mod_.emit_loop_merge(lbl_tap_merge.as_id(), lbl_tap_cont.as_id(), spv::LoopControlMask::DontUnroll);
        mod_.emit_branch_conditional(has_more, lbl_tap_body.as_id(), lbl_tap_merge.as_id());

        mod_.emit_label_id(lbl_tap_body);
        const SpvId is_right = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u32_, tap_i, mod_.const_u32(1u)), c0);
        const SpvId is_bot = mod_.emit_u_greater_than_equal(t_bool_, tap_i, mod_.const_u32(2u));
        const SpvId tx = mod_.emit_select(t_u32_, is_right, p_wx1, p_wx0);
        const SpvId ty = mod_.emit_select(t_u32_, is_bot, p_wy1, p_wy0);
        const SpvId wx = mod_.emit_select(t_f32, is_right, p_ax, p_inv_ax);
        const SpvId wy = mod_.emit_select(t_f32, is_bot, p_ay, p_inv_ay);
        const SpvId w = mod_.emit_f_mul(t_f32, wx, wy);
        const auto tap_vals = call_sample_texel_bda(ts_ent, tx, ty, iz, p_ts_pc);
        // Guard shadow compare behind if (is_compare): dim_flags bit 3 is a compile-time
        // constant at every call site, so NIR deletes the entire block for non-shadow taps.
        const SpvLabelId lbl_cmp_then = mod_.alloc_label_id();
        const SpvLabelId lbl_cmp_else = mod_.alloc_label_id();
        const SpvLabelId lbl_cmp_merge = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_cmp_merge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_compare, lbl_cmp_then.as_id(), lbl_cmp_else.as_id());

        mod_.emit_label_id(lbl_cmp_then);
        // Mali Valhall MALI_SAMPLER compare_function evaluates (texel_depth <cmp> dref)
        // (opposite operand order to SPIR-V OpImageSampleDref*'s Dref <cmp> Ds),
        // encoded as bit 0 (<), bit 1 (==), bit 2 (>).
        const SpvId tap_d_f = mod_.emit_bitcast(t_f32, tap_vals[0]);
        const SpvId bit_lt = mod_.emit_select(
            t_u32_, mod_.emit_f_ord_less_than(t_bool_, tap_d_f, dref_f), mod_.const_u32(1u), c0);
        const SpvId bit_eq = mod_.emit_select(
            t_u32_, mod_.emit_f_ord_equal(t_bool_, tap_d_f, dref_f), mod_.const_u32(2u), c0);
        const SpvId bit_gt = mod_.emit_select(
            t_u32_, mod_.emit_f_ord_greater_than(t_bool_, tap_d_f, dref_f), mod_.const_u32(4u), c0);
        const SpvId cmp_bits = mod_.emit_bitwise_or(t_u32_, mod_.emit_bitwise_or(t_u32_, bit_lt, bit_eq), bit_gt);
        const SpvId cmp_pass = mod_.emit_logical_or(
            t_bool_,
            mod_.emit_i_not_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, cmp_bits, smp.compare_func), c0),
            mod_.emit_i_equal(t_bool_, smp.compare_func, mod_.const_u32(7u)));
        const SpvId cmp_res_u = mod_.emit_bitcast(t_u32_, mod_.emit_select(t_f32, cmp_pass, one_f, zero_f));
        const SpvId one_f_u = mod_.emit_bitcast(t_u32_, one_f);
        for (uint32_t c = 0u; c < 4u; ++c) {
            const SpvId cmp_ch_u = (c < 3u) ? cmp_res_u : one_f_u;
            const SpvId cur_acc = mod_.emit_load(t_f32, acc_var[c]);
            const SpvId contrib = mod_.emit_f_mul(t_f32, mod_.emit_bitcast(t_f32, cmp_ch_u), w);
            mod_.emit_store(acc_var[c], mod_.emit_f_add(t_f32, cur_acc, contrib));
            mod_.emit_store(raw_var[c], cmp_ch_u);
        }
        mod_.emit_branch(lbl_cmp_merge.as_id());

        mod_.emit_label_id(lbl_cmp_else);
        for (uint32_t c = 0u; c < 4u; ++c) {
            const SpvId cur_acc = mod_.emit_load(t_f32, acc_var[c]);
            const SpvId contrib = mod_.emit_f_mul(t_f32, mod_.emit_bitcast(t_f32, tap_vals[c]), w);
            mod_.emit_store(acc_var[c], mod_.emit_f_add(t_f32, cur_acc, contrib));
            mod_.emit_store(raw_var[c], tap_vals[c]);
        }
        mod_.emit_branch(lbl_cmp_merge.as_id());

        mod_.emit_label_id(lbl_cmp_merge);
        mod_.emit_branch(lbl_tap_cont.as_id());

        mod_.emit_label_id(lbl_tap_cont);
        mod_.emit_store(tap_i_var, mod_.emit_i_add(t_u32_, tap_i, mod_.const_u32(1u)));
        mod_.emit_branch(lbl_tap_hdr.as_id());

        mod_.emit_label_id(lbl_tap_merge);
        std::array<SpvId, 4> out_vals = {c0, c0, c0, c0};
        for (uint32_t c = 0u; c < 4u; ++c) {
            out_vals[c] = mod_.emit_select(
                t_u32_, smp.linear_filter,
                mod_.emit_bitcast(t_u32_, mod_.emit_load(t_f32, acc_var[c])),
                mod_.emit_load(t_u32_, raw_var[c]));
        }
        mod_.emit_return_value(mod_.emit_composite_construct(t_v4u32, out_vals));
        mod_.emit_function_end();
    }

    // v199: Outlined DontInline %fn_tex_dir_lookup(tbl, idx, xy, zw, key_ns, flags_in) -> {u64, u32, u32, u32}
    if ((allow_bda_tex_ || allow_bda_attr_) && scan_.uses_tex_dir_lookup &&
        bda_table_buf_.valid() && !fn_tex_dir_lookup_.valid()) {
        const SpvTypeId ret_members[4] = {t_u64_, t_u32_, t_u32_, t_u32_};
        t_tex_dir_lookup_ret_ = mod_.type_struct(ret_members, kStructTagTexDirLookup);
        const SpvTypeId lk_params[6] = {t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_};
        const SpvTypeId t_lk_fn = mod_.type_function(t_tex_dir_lookup_ret_, lk_params);
        fn_tex_dir_lookup_ = mod_.emit_function(
            t_tex_dir_lookup_ret_, spv::FunctionControlMask::DontInline, t_lk_fn.as_id());
        if (debug_symbols_) {
            mod_.debug_name(fn_tex_dir_lookup_, "fn_tex_dir_lookup");
        }
        const SpvId p_tbl = mod_.emit_function_parameter(t_u32_);
        const SpvId p_idx = mod_.emit_function_parameter(t_u32_);
        const SpvId p_xy = mod_.emit_function_parameter(t_u32_);
        const SpvId p_zw = mod_.emit_function_parameter(t_u32_);
        const SpvId p_key_ns = mod_.emit_function_parameter(t_u32_);
        const SpvId p_flags_in = mod_.emit_function_parameter(t_u32_);
        (void)mod_.emit_label();
        const SpvId is_attr_b = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u32_, p_flags_in, mod_.const_u32(1u)), mod_.const_u32(0u));
        const SpvId has_zw_b = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u32_, p_flags_in, mod_.const_u32(2u)), mod_.const_u32(0u));
        const TexDirLookup lk = emit_tex_dir_lookup_body(p_tbl, p_idx, p_xy, p_zw, p_key_ns, is_attr_b, has_zw_b);
        const SpvId ret_vals[4] = {lk.guest_va, lk.cvt_desc, lk.bpp, lk.flags};
        mod_.emit_return_value(mod_.emit_composite_construct(t_tex_dir_lookup_ret_, ret_vals));
        mod_.emit_function_end();
    }

    // v199: Outlined DontInline %fn_unpack_ld_tex_bda(w0, w1, w2, w3, flags, bpp, fill_attr_w) -> v4u32
    if ((allow_bda_tex_ || allow_bda_attr_) && scan_.uses_ld_tex_unpack &&
        bda_table_buf_.valid() && !fn_unpack_ld_tex_bda_.valid()) {
        const SpvTypeId t_v4u32 = mod_.type_vector(t_u32_, 4u);
        const SpvTypeId up_params[7] = {t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_};
        const SpvTypeId t_up_fn = mod_.type_function(t_v4u32, up_params);
        fn_unpack_ld_tex_bda_ = mod_.emit_function(
            t_v4u32, spv::FunctionControlMask::DontInline, t_up_fn.as_id());
        if (debug_symbols_) {
            mod_.debug_name(fn_unpack_ld_tex_bda_, "fn_unpack_ld_tex_bda");
        }
        const SpvId p_w[4] = {
            mod_.emit_function_parameter(t_u32_),
            mod_.emit_function_parameter(t_u32_),
            mod_.emit_function_parameter(t_u32_),
            mod_.emit_function_parameter(t_u32_),
        };
        const SpvId p_flags = mod_.emit_function_parameter(t_u32_);
        const SpvId p_bpp = mod_.emit_function_parameter(t_u32_);
        const SpvId p_fill_w = mod_.emit_function_parameter(t_u32_);
        (void)mod_.emit_label();
        const SpvId fill_w_b = mod_.emit_i_not_equal(t_bool_, p_fill_w, mod_.const_u32(0u));
        const auto unpacked = emit_unpack_ld_tex_bda_body(p_w, p_flags, p_bpp, fill_w_b);
        mod_.emit_return_value(mod_.emit_composite_construct(t_v4u32, unpacked));
        mod_.emit_function_end();
    }

    // v199: Outlined DontInline %fn_st_cvt_bda(lane_va, cvt, w0, w1, w2, w3, def_bpp, pc_bytes) -> void
    if (scan_.uses_st_cvt && bda_table_buf_.valid() && !fn_st_cvt_bda_.valid()) {
        const SpvTypeId t_void = mod_.type_void();
        const SpvTypeId sc_params[8] = {t_u64_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_, t_u32_};
        const SpvTypeId t_sc_fn = mod_.type_function(t_void, sc_params);
        fn_st_cvt_bda_ = mod_.emit_function(
            t_void, spv::FunctionControlMask::DontInline, t_sc_fn.as_id());
        if (debug_symbols_) {
            mod_.debug_name(fn_st_cvt_bda_, "fn_st_cvt_bda");
        }
        const SpvId p_va = mod_.emit_function_parameter(t_u64_);
        const SpvId p_cvt = mod_.emit_function_parameter(t_u32_);
        const SpvId p_w[4] = {
            mod_.emit_function_parameter(t_u32_),
            mod_.emit_function_parameter(t_u32_),
            mod_.emit_function_parameter(t_u32_),
            mod_.emit_function_parameter(t_u32_),
        };
        const SpvId p_def_bpp = mod_.emit_function_parameter(t_u32_);
        const SpvId p_pc = mod_.emit_function_parameter(t_u32_);
        (void)mod_.emit_label();
        emit_st_cvt_bda_body(p_va, p_cvt, p_w, p_def_bpp, p_pc);
        mod_.emit_return();
        mod_.emit_function_end();
    }
}

void VhMemLower::begin_block() noexcept {
    addr_origin_.fill(VhStaticAddrOrigin{});
    srt_pka_cache_.clear();
}

void VhMemLower::invalidate_reg(uint8_t reg) noexcept {
    if (reg < 64u) {
        addr_origin_[reg] = VhStaticAddrOrigin{};
    }
}

void VhMemLower::emit_compute_builtin_preloads(std::array<SpvId, 8> &out_r55_to_r62) {
    const SpvId lid_v = mod_.emit_load(t_v3u32_, gl_local_invoc_id_);
    const SpvId wg_v = mod_.emit_load(t_v3u32_, gl_workgroup_id_);
    const SpvId gid_v = mod_.emit_load(t_v3u32_, gl_global_invoc_id_);

    const uint32_t idx0[1] = {0u};
    const uint32_t idx1[1] = {1u};
    const uint32_t idx2[1] = {2u};

    const SpvId lx = mod_.emit_composite_extract(t_u32_, lid_v, idx0);
    const SpvId ly = mod_.emit_composite_extract(t_u32_, lid_v, idx1);
    const SpvId lz = mod_.emit_composite_extract(t_u32_, lid_v, idx2);

    out_r55_to_r62[0] = mod_.emit_bitwise_or(
        t_u32_,
        mod_.emit_bitwise_and(t_u32_, lx, mod_.const_u32(0xFFFFu)),
        mod_.emit_shift_left_logical(t_u32_,
                                     mod_.emit_bitwise_and(t_u32_, ly, mod_.const_u32(0xFFFFu)),
                                     mod_.const_u32(16u)));
    out_r55_to_r62[1] = mod_.emit_bitwise_and(t_u32_, lz, mod_.const_u32(0xFFFFu));
    out_r55_to_r62[2] = mod_.emit_composite_extract(t_u32_, wg_v, idx0);
    out_r55_to_r62[3] = mod_.emit_composite_extract(t_u32_, wg_v, idx1);
    out_r55_to_r62[4] = mod_.emit_composite_extract(t_u32_, wg_v, idx2);
    out_r55_to_r62[5] = mod_.emit_composite_extract(t_u32_, gid_v, idx0);
    out_r55_to_r62[6] = mod_.emit_composite_extract(t_u32_, gid_v, idx1);
    out_r55_to_r62[7] = mod_.emit_composite_extract(t_u32_, gid_v, idx2);
}

SpvId VhMemLower::load_gid_x() {
    const SpvId gid_v = mod_.emit_load(t_v3u32_, gl_global_invoc_id_);
    const uint32_t idx0[1] = {0u};
    return mod_.emit_composite_extract(t_u32_, gid_v, idx0);
}

SpvId VhMemLower::read_base_va64(VhLowerCtx &ctx, const VhInsn &insn) {
    if (!t_u64_.valid()) t_u64_ = mod_.type_int(64u, false);
    if (insn.num_srcs == 0u || insn.src[0] == 0xFFu) {
        return mod_.const_u64(0ULL);
    }
    const uint8_t s0 = insn.src[0];
    if (s0 >= 0xE0u) {
        return ctx.regs().read_special64(insn.fau_page & 3u, static_cast<uint8_t>((s0 - 0xE0u) >> 1));
    }
    SpvId lo = ctx.decode_src32(s0, insn.fau_page);
    SpvId hi = mod_.const_u32(0u);
    if (s0 < 128u) {
        const uint8_t gpr = static_cast<uint8_t>(s0 & 0x3Fu);
        if (gpr < 63u) {
            hi = ctx.decode_src32(static_cast<uint8_t>(gpr + 1u), insn.fau_page);
        }
    } else if (s0 >= 128u && s0 < 191u) {
        hi = ctx.decode_src32(static_cast<uint8_t>(s0 + 1u), insn.fau_page);
    }
    const SpvId lo64 = mod_.emit_u_convert(t_u64_, lo);
    const SpvId hi64 = mod_.emit_shift_left_logical(t_u64_, mod_.emit_u_convert(t_u64_, hi),
                                                    mod_.const_u64(32ULL));
    return mod_.emit_bitwise_or(t_u64_, lo64, hi64);
}

SpvId VhMemLower::call_bda_translate(SpvId guest_va_u64, uint32_t pc_bytes, uint32_t fault_access) {
    const SpvId args[3] = {guest_va_u64, mod_.const_u32(pc_bytes), mod_.const_u32(fault_access)};
    return mod_.emit_function_call(t_u64_, fn_bda_translate_, args);
}

SpvId VhMemLower::call_bda_translate_dyn(SpvId guest_va_u64, SpvId pc_bytes_u32, uint32_t fault_access) {
    const SpvId args[3] = {guest_va_u64, pc_bytes_u32, mod_.const_u32(fault_access)};
    return mod_.emit_function_call(t_u64_, fn_bda_translate_, args);
}

SpvId VhMemLower::emit_array_load_u32(SpvId arr_var, spv::StorageClass sc,
                                      uint32_t arr_words, SpvId word_idx) {
    const SpvId max_idx = mod_.const_u32(arr_words > 0u ? arr_words - 1u : 0u);
    const SpvId in_b = mod_.emit_u_less_than(t_bool_, word_idx, mod_.const_u32(arr_words));
    const SpvId safe_idx = mod_.emit_select(t_u32_, in_b, word_idx, max_idx);
    const SpvTypeId ptr_t = (sc == spv::StorageClass::Workgroup) ? t_ptr_wg_u32_ : t_ptr_priv_u32_;
    const SpvId idxs[1] = {safe_idx};
    const SpvId ptr = mod_.emit_access_chain(ptr_t, arr_var, idxs);
    return mod_.emit_load(t_u32_, ptr);
}

void VhMemLower::emit_array_store_u32(SpvId arr_var, spv::StorageClass sc,
                                      uint32_t arr_words, SpvId word_idx, SpvId val_u32) {
    const SpvId in_b = mod_.emit_u_less_than(t_bool_, word_idx, mod_.const_u32(arr_words));
    const SpvLabelId lbl_st = mod_.alloc_label_id();
    const SpvLabelId lbl_m = mod_.alloc_label_id();
    mod_.emit_selection_merge(lbl_m.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(in_b, lbl_st.as_id(), lbl_m.as_id());

    mod_.emit_label_id(lbl_st);
    const SpvTypeId ptr_t = (sc == spv::StorageClass::Workgroup) ? t_ptr_wg_u32_ : t_ptr_priv_u32_;
    const SpvId idxs[1] = {word_idx};
    const SpvId ptr = mod_.emit_access_chain(ptr_t, arr_var, idxs);
    mod_.emit_store(ptr, val_u32);
    mod_.emit_branch(lbl_m.as_id());

    mod_.emit_label_id(lbl_m);
}

void VhMemLower::emit_ssbo_load_vec(SpvId ssbo_var, SpvId byte_off_u32,
                                    uint32_t xfer_bytes, bool sign_ext,
                                    uint32_t nregs, SpvId *out_words,
                                    bool assume_align4) {
    if (nregs == 0u) return;
    if (nregs > 4u) nregs = 4u;

    auto apply_subword_mask = [&](SpvId val) -> SpvId {
        if (xfer_bytes == 1u) {
            val = mod_.emit_bitwise_and(t_u32_, val, mod_.const_u32(0xFFu));
            if (sign_ext) {
                val = mod_.emit_shift_right_arithmetic(
                    t_u32_, mod_.emit_shift_left_logical(t_u32_, val, mod_.const_u32(24u)),
                    mod_.const_u32(24u));
            }
        } else if (xfer_bytes == 2u) {
            val = mod_.emit_bitwise_and(t_u32_, val, mod_.const_u32(0xFFFFu));
            if (sign_ext) {
                val = mod_.emit_shift_right_arithmetic(
                    t_u32_, mod_.emit_shift_left_logical(t_u32_, val, mod_.const_u32(16u)),
                    mod_.const_u32(16u));
            }
        } else if (xfer_bytes == 3u) {
            val = mod_.emit_bitwise_and(t_u32_, val, mod_.const_u32(0x00FFFFFFu));
            if (sign_ext) {
                val = mod_.emit_shift_right_arithmetic(
                    t_u32_, mod_.emit_shift_left_logical(t_u32_, val, mod_.const_u32(8u)),
                    mod_.const_u32(8u));
            }
        }
        return val;
    };

    auto load_word = [&](SpvId w_idx) -> SpvId {
        const SpvId idxs[2] = {mod_.const_u32(0u), w_idx};
        const SpvId ptr = mod_.emit_access_chain(t_ptr_ssbo_u32_, ssbo_var, idxs);
        return mod_.emit_load(t_u32_, ptr);
    };

    // Compile-time constant byte offset fast path: eliminates cross-word w1 loads,
    // runtime alignment checks, and OpSelect on statically aligned offsets.
    uint32_t const_off = 0u;
    if (mod_.try_get_const_u32(byte_off_u32, &const_off)) {
        const uint32_t base_w = const_off >> 2u;
        const uint32_t rem = const_off & 3u;
        const uint32_t sh = rem * 8u;
        if (rem == 0u) {
            for (uint32_t r = 0u; r < nregs; ++r) {
                SpvId w = load_word(mod_.const_u32(base_w + r));
                out_words[r] = (xfer_bytes < 4u && r == 0u) ? apply_subword_mask(w) : w;
            }
            return;
        }
        if (xfer_bytes < 4u && rem + xfer_bytes <= 4u) {
            SpvId w = load_word(mod_.const_u32(base_w));
            w = mod_.emit_shift_right_logical(t_u32_, w, mod_.const_u32(sh));
            out_words[0] = apply_subword_mask(w);
            return;
        }
        SpvId raw[5];
        for (uint32_t r = 0u; r <= nregs; ++r) {
            raw[r] = load_word(mod_.const_u32(base_w + r));
        }
        const SpvId c_sh = mod_.const_u32(sh);
        const SpvId c_inv = mod_.const_u32(32u - sh);
        for (uint32_t r = 0u; r < nregs; ++r) {
            SpvId lo = mod_.emit_shift_right_logical(t_u32_, raw[r], c_sh);
            SpvId hi = mod_.emit_shift_left_logical(t_u32_, raw[r + 1u], c_inv);
            SpvId val = mod_.emit_bitwise_or(t_u32_, lo, hi);
            out_words[r] = (xfer_bytes < 4u && r == 0u) ? apply_subword_mask(val) : val;
        }
        return;
    }

    // Aligned dynamic byte offset fast path: statically proven 4-byte alignment
    // (SpvModule::is_known_align4_u32) or runtime-guarded FAU alignment (direct_pka_aligned4)
    // eliminates the 31-36 insn unaligned funnel-shift ladder and extra (nregs+1)th SSBO load.
    if (xfer_bytes >= 4u && (xfer_bytes & 3u) == 0u &&
        (assume_align4 || mod_.is_known_align4_u32(byte_off_u32))) {
        const SpvId w_base = mod_.emit_shift_right_logical(t_u32_, byte_off_u32, mod_.const_u32(2u));
        for (uint32_t r = 0u; r < nregs; ++r) {
            const SpvId w_idx = (r == 0u) ? w_base : mod_.emit_i_add(t_u32_, w_base, mod_.const_u32(r));
            out_words[r] = load_word(w_idx);
        }
        return;
    }

    // Dynamic byte offset path: hoist shift/mask/select setup once and share
    // adjacent 32-bit SSBO loads across multi-word transfers (nregs + 1 loads total).
    const SpvId w_base = mod_.emit_shift_right_logical(t_u32_, byte_off_u32, mod_.const_u32(2u));
    const SpvId rem = mod_.emit_bitwise_and(t_u32_, byte_off_u32, mod_.const_u32(3u));
    const SpvId sh = mod_.emit_shift_left_logical(t_u32_, rem, mod_.const_u32(3u));

    if (xfer_bytes == 1u) {
        const SpvId w0 = load_word(w_base);
        const SpvId shifted = mod_.emit_shift_right_logical(t_u32_, w0, sh);
        out_words[0] = apply_subword_mask(shifted);
        return;
    }

    SpvId raw[5];
    raw[0] = load_word(w_base);
    for (uint32_t r = 1u; r <= nregs; ++r) {
        const SpvId w_idx = mod_.emit_i_add(t_u32_, w_base, mod_.const_u32(r));
        raw[r] = load_word(w_idx);
    }

    const SpvId is_unaligned = mod_.emit_i_not_equal(t_bool_, rem, mod_.const_u32(0u));
    const SpvId inv_sh = mod_.emit_i_sub(t_u32_, mod_.const_u32(32u), sh);
    const SpvId safe_inv_sh = mod_.emit_select(t_u32_, is_unaligned, inv_sh, mod_.const_u32(0u));
    for (uint32_t r = 0u; r < nregs; ++r) {
        const SpvId lo = mod_.emit_shift_right_logical(t_u32_, raw[r], sh);
        const SpvId hi = mod_.emit_select(t_u32_, is_unaligned,
                                          mod_.emit_shift_left_logical(t_u32_, raw[r + 1u], safe_inv_sh),
                                          mod_.const_u32(0u));
        SpvId val = mod_.emit_bitwise_or(t_u32_, lo, hi);
        out_words[r] = (xfer_bytes < 4u && r == 0u) ? apply_subword_mask(val) : val;
    }
}

SpvId VhMemLower::emit_ssbo_load_bytes(SpvId ssbo_var, SpvId byte_off_u32,
                                       uint32_t xfer_bytes, bool sign_ext, uint32_t word_idx) {
    SpvId eff_off = (word_idx == 0u)
                        ? byte_off_u32
                        : mod_.emit_i_add(t_u32_, byte_off_u32, mod_.const_u32(word_idx * 4u));
    SpvId out[1];
    emit_ssbo_load_vec(ssbo_var, eff_off, xfer_bytes, sign_ext, 1u, out);
    return out[0];
}

void VhMemLower::emit_ssbo_store_bytes(SpvId ssbo_var, SpvId byte_off_u32,
                                       uint32_t xfer_bytes, const SpvId *words, uint32_t nregs) {
    emitted_bda_store_ = true;
    const SpvId base_w = mod_.emit_shift_right_logical(t_u32_, byte_off_u32, mod_.const_u32(2u));
    if (xfer_bytes < 4u) {
        const SpvId idxs[2] = {mod_.const_u32(0u), base_w};
        const SpvId ptr = mod_.emit_access_chain(t_ptr_ssbo_u32_, ssbo_var, idxs);
        const SpvId old_w = mod_.emit_load(t_u32_, ptr);
        const uint32_t raw_mask = (xfer_bytes == 1u) ? 0xFFu : (xfer_bytes == 2u ? 0xFFFFu : 0xFFFFFFu);
        const SpvId sh = mod_.emit_shift_left_logical(
            t_u32_, mod_.emit_bitwise_and(t_u32_, byte_off_u32, mod_.const_u32(3u)),
            mod_.const_u32(3u));
        const SpvId mask = mod_.emit_shift_left_logical(t_u32_, mod_.const_u32(raw_mask), sh);
        const SpvId inv_mask = mod_.emit_not(t_u32_, mask);
        const SpvId ins = mod_.emit_shift_left_logical(
            t_u32_, mod_.emit_bitwise_and(t_u32_, words[0], mod_.const_u32(raw_mask)), sh);
        const SpvId merged = mod_.emit_bitwise_or(t_u32_, mod_.emit_bitwise_and(t_u32_, old_w, inv_mask), ins);
        mod_.emit_store(ptr, merged);
        return;
    }
    for (uint32_t r = 0u; r < nregs; ++r) {
        const SpvId w_idx = (r == 0u) ? base_w : mod_.emit_i_add(t_u32_, base_w, mod_.const_u32(r));
        const SpvId idxs[2] = {mod_.const_u32(0u), w_idx};
        const SpvId ptr = mod_.emit_access_chain(t_ptr_ssbo_u32_, ssbo_var, idxs);
        mod_.emit_store(ptr, words[r]);
    }
}

bool VhMemLower::lower_lea_buf(VhLowerCtx &ctx, const VhInsn &insn) {
    const uint32_t tbl = decode_lea_buf_table(insn.raw);
    const uint32_t idx = decode_lea_buf_index(insn.raw);
    const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                         : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const SpvId byte_off = (insn.num_srcs >= 1u && insn.src[0] != 0xFFu)
                               ? ctx.decode_src32(insn.src[0], insn.fau_page)
                               : mod_.const_u32(0u);

    if (dst < 64u) {
        VhStaticAddrOrigin orig{};
        orig.byte_offset_u32 = byte_off;
        if (idvs_output_writer_ && tbl == 61u && idx == 0u) {
            orig.space = (srt_dir_offset_ == kVarySrtDirOffset)
                             ? VhAddrSpace::IdvsVaryOut
                             : VhAddrSpace::IdvsPosOut;
            orig.byte_offset_u32 = mod_.const_u32(0u);
        } else if (idvs_output_writer_ && (tbl == 60u || (tbl == 61u && idx == 1u))) {
            orig.space = VhAddrSpace::IdvsVaryOut;
            orig.byte_offset_u32 = mod_.const_u32(0u);
        } else if (tbl == 62u && wls_wg_arr_.valid()) {
            orig.space = VhAddrSpace::Wls;
        } else if (tbl == 63u && tls_priv_arr_.valid()) {
            orig.space = VhAddrSpace::Tls;
        } else if (!enable_gpu_desc_walk_ &&
                   !(direct_desc_plan_ && direct_desc_plan_->eligible_direct_pka) &&
                   tbl == 0u && idx < srt_ssbo_count_ && srt_ssbos_[idx].valid()) {
            orig.space = VhAddrSpace::SrtSsbo;
            orig.binding_index = idx;
            used_ssbo_mask_ |= (1u << idx);
        } else {
            orig.space = VhAddrSpace::GenericBda;
        }
        addr_origin_[dst] = orig;
        if (dst + 1u < 64u) {
            addr_origin_[dst + 1u] = VhStaticAddrOrigin{};
        }
        if (orig.space == VhAddrSpace::Wls) {
            ctx.regs().write_gpr32(dst, byte_off);
            if (dst + 1u < 64u) {
                ctx.regs().write_gpr32(static_cast<uint8_t>(dst + 1u), mod_.const_u32(kVhPtrTagWlsHi));
            }
        } else if (orig.space == VhAddrSpace::Tls) {
            ctx.regs().write_gpr32(dst, byte_off);
            if (dst + 1u < 64u) {
                ctx.regs().write_gpr32(static_cast<uint8_t>(dst + 1u), mod_.const_u32(kVhPtrTagTlsHi));
            }
        } else if (orig.space == VhAddrSpace::IdvsPosOut) {
            ctx.regs().write_gpr32(dst, byte_off);
            if (dst + 1u < 64u) {
                ctx.regs().write_gpr32(static_cast<uint8_t>(dst + 1u), mod_.const_u32(kVhPtrTagIdvsPosHi));
            }
        } else if (orig.space == VhAddrSpace::IdvsVaryOut) {
            ctx.regs().write_gpr32(dst, byte_off);
            if (dst + 1u < 64u) {
                ctx.regs().write_gpr32(static_cast<uint8_t>(dst + 1u), mod_.const_u32(kVhPtrTagIdvsVaryHi));
            }
        } else if ((orig.space == VhAddrSpace::GenericBda || orig.space == VhAddrSpace::SrtSsbo) &&
                   bda_table_buf_.valid()) {
            const uint32_t pkt_imm = ((tbl & 0x3Fu) << 24) | (idx & 0xFFFFFFu);
            const SpvId ea64 = emit_srt_dir_ea(byte_off, mod_.const_u32(pkt_imm));
            const SpvId lo = mod_.emit_u_convert(t_u32_, ea64);
            const SpvId hi = mod_.emit_u_convert(
                t_u32_, mod_.emit_shift_right_logical(t_u64_, ea64, mod_.const_u64(32ULL)));
            ctx.regs().write_gpr32(dst, lo);
            if (dst + 1u < 64u) {
                ctx.regs().write_gpr32(static_cast<uint8_t>(dst + 1u), hi);
            }
        } else {
            ctx.regs().write_gpr32(dst, byte_off);
            if (dst + 1u < 64u) {
                ctx.regs().write_gpr32(static_cast<uint8_t>(dst + 1u), mod_.const_u32(0u));
            }
        }
    }
    return true;
}

bool VhMemLower::lower_load(VhLowerCtx &ctx, const VhInsn &insn,
                            const VhLowerRule &rule, uint32_t pc_index) {
    const uint32_t xfer_bytes = rule.mem_bytes ? static_cast<uint32_t>(rule.mem_bytes) : 4u;
    const uint32_t nregs = std::min<uint32_t>((xfer_bytes + 3u) / 4u, 4u);
    const bool sign_ext = ((insn.raw >> 39) & 1u) != 0u;
    const int32_t imm_off = static_cast<int32_t>(static_cast<int16_t>(insn.imm32 & 0xFFFFu));
    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst
                                            : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const bool has_src0 = (insn.num_srcs > 0u && insn.src[0] != 0xFFu);
    const uint8_t s0 = (has_src0 && insn.src[0] < 128u) ? static_cast<uint8_t>(insn.src[0] & 0x3Fu) : 0xFFu;

    // Fast path 1: Synthetic short compute shader referencing SSBO0[gid]
    if (synthetic_short_ssbo0_ && srt_ssbos_[0].valid() &&
        (!has_src0 || (s0 == 0u && addr_origin_[0].space == VhAddrSpace::GenericBda && !scan_.uses_bda))) {
        const SpvId gid_x = load_gid_x();
        const SpvId byte_off = mod_.emit_i_add(
            t_u32_,
            mod_.emit_i_mul(t_u32_, gid_x, mod_.const_u32(xfer_bytes)),
            mod_.const_u32(static_cast<uint32_t>(imm_off)));
        for (uint32_t r = 0u; r < nregs && sr_reg + r < 64u; ++r) {
            const SpvId w = emit_ssbo_load_bytes(srt_ssbos_[0], byte_off, xfer_bytes, sign_ext, r);
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + r), w);
            invalidate_reg(static_cast<uint8_t>(sr_reg + r));
        }
        used_ssbo_mask_ |= 1u;
        return true;
    }

    // Fast path 2: Static SRT SSBO / WLS / TLS provenance from LEA_BUF_IMM (zero BDA overhead)
    if (has_src0 && s0 < 64u && addr_origin_[s0].space != VhAddrSpace::GenericBda) {
        const VhStaticAddrOrigin &orig = addr_origin_[s0];
        const SpvId byte_off = (imm_off == 0)
                                   ? orig.byte_offset_u32
                                   : mod_.emit_i_add(t_u32_, orig.byte_offset_u32,
                                                     mod_.const_u32(static_cast<uint32_t>(imm_off)));
        if (orig.space == VhAddrSpace::SrtSsbo && srt_ssbos_[orig.binding_index].valid()) {
            const SpvId ssbo = srt_ssbos_[orig.binding_index];
            SpvId words[4];
            emit_ssbo_load_vec(ssbo, byte_off, xfer_bytes, sign_ext, nregs, words);
            for (uint32_t r = 0u; r < nregs && sr_reg + r < 64u; ++r) {
                ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + r), words[r]);
                invalidate_reg(static_cast<uint8_t>(sr_reg + r));
            }
            return true;
        }
        if (orig.space == VhAddrSpace::Wls && wls_wg_arr_.valid()) {
            const SpvId base_w = mod_.emit_shift_right_logical(t_u32_, byte_off, mod_.const_u32(2u));
            for (uint32_t r = 0u; r < nregs && sr_reg + r < 64u; ++r) {
                const SpvId w_idx = (r == 0u) ? base_w : mod_.emit_i_add(t_u32_, base_w, mod_.const_u32(r));
                const SpvId w = emit_array_load_u32(wls_wg_arr_, spv::StorageClass::Workgroup,
                                                    wls_words_, w_idx);
                ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + r), w);
                invalidate_reg(static_cast<uint8_t>(sr_reg + r));
            }
            return true;
        }
        if (orig.space == VhAddrSpace::Tls && tls_priv_arr_.valid()) {
            const SpvId base_w = mod_.emit_shift_right_logical(t_u32_, byte_off, mod_.const_u32(2u));
            for (uint32_t r = 0u; r < nregs && sr_reg + r < 64u; ++r) {
                const SpvId w_idx = (r == 0u) ? base_w : mod_.emit_i_add(t_u32_, base_w, mod_.const_u32(r));
                const SpvId w = emit_array_load_u32(tls_priv_arr_, spv::StorageClass::Private,
                                                    tls_words_, w_idx);
                ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + r), w);
                invalidate_reg(static_cast<uint8_t>(sr_reg + r));
            }
            return true;
        }
    }

    // General path: 48-bit sparse BDA hash table translation via %fn_bda_translate
    SpvId guest_va = read_base_va64(ctx, insn);
    if (imm_off != 0) {
        const uint64_t sext_off = static_cast<uint64_t>(static_cast<int64_t>(imm_off));
        guest_va = mod_.emit_i_add(t_u64_, guest_va, mod_.const_u64(sext_off));
    }
    if ((scan_.uses_wls && wls_wg_arr_.valid()) || (scan_.uses_tls && tls_priv_arr_.valid())) {
        const SpvId tag_bits = mod_.emit_u_convert(
            t_u32_, mod_.emit_shift_right_logical(t_u64_, guest_va, mod_.const_u64(62ULL)));
        const SpvId is_wls = (scan_.uses_wls && wls_wg_arr_.valid())
                                 ? mod_.emit_i_equal(t_bool_, tag_bits, mod_.const_u32(2u))
                                 : mod_.const_bool(false);
        const SpvId is_tls = (scan_.uses_tls && tls_priv_arr_.valid())
                                 ? mod_.emit_i_equal(t_bool_, tag_bits, mod_.const_u32(1u))
                                 : mod_.const_bool(false);
        const SpvId is_local = mod_.emit_logical_or(t_bool_, is_wls, is_tls);
        const SpvLabelId lbl_local = mod_.alloc_label_id();
        const SpvLabelId lbl_bda = mod_.alloc_label_id();
        const SpvLabelId lbl_done = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_done.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_local, lbl_local.as_id(), lbl_bda.as_id());

        mod_.emit_label_id(lbl_local);
        const SpvId off32 = mod_.emit_u_convert(t_u32_, guest_va);
        const SpvId base_w = mod_.emit_shift_right_logical(t_u32_, off32, mod_.const_u32(2u));
        SpvId local_vals[4] = {mod_.const_u32(0u), mod_.const_u32(0u),
                               mod_.const_u32(0u), mod_.const_u32(0u)};
        for (uint32_t r = 0u; r < nregs && sr_reg + r < 64u; ++r) {
            const SpvId w_idx = (r == 0u) ? base_w : mod_.emit_i_add(t_u32_, base_w, mod_.const_u32(r));
            SpvId w = mod_.const_u32(0u);
            if (scan_.uses_wls && wls_wg_arr_.valid() && scan_.uses_tls && tls_priv_arr_.valid()) {
                const SpvId w_wls = emit_array_load_u32(wls_wg_arr_, spv::StorageClass::Workgroup, wls_words_, w_idx);
                const SpvId w_tls = emit_array_load_u32(tls_priv_arr_, spv::StorageClass::Private, tls_words_, w_idx);
                w = mod_.emit_select(t_u32_, is_wls, w_wls, w_tls);
            } else if (scan_.uses_wls && wls_wg_arr_.valid()) {
                w = emit_array_load_u32(wls_wg_arr_, spv::StorageClass::Workgroup, wls_words_, w_idx);
            } else {
                w = emit_array_load_u32(tls_priv_arr_, spv::StorageClass::Private, tls_words_, w_idx);
            }
            local_vals[r] = w;
        }
        mod_.emit_branch(lbl_done.as_id());

        mod_.emit_label_id(lbl_bda);
        SpvId bda_vals[4] = {mod_.const_u32(0u), mod_.const_u32(0u),
                             mod_.const_u32(0u), mod_.const_u32(0u)};
        SpvLabelId bda_merge_lbl = lbl_bda;
        emit_bda_load_at_guest_va(ctx, guest_va, sr_reg, xfer_bytes, sign_ext, pc_index,
                                  bda_vals, &bda_merge_lbl);
        mod_.emit_branch(lbl_done.as_id());

        mod_.emit_label_id(lbl_done);
        for (uint32_t r = 0u; r < nregs && sr_reg + r < 64u; ++r) {
            const SpvPairIdId phi_ops[2] = {
                {local_vals[r], lbl_local.as_id()},
                {bda_vals[r], bda_merge_lbl.as_id()},
            };
            const SpvId merged = mod_.emit_phi(t_u32_, phi_ops);
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + r), merged);
            invalidate_reg(static_cast<uint8_t>(sr_reg + r));
        }
        return true;
    }
    return emit_bda_load_at_guest_va(ctx, guest_va, sr_reg, xfer_bytes, sign_ext, pc_index);
}

void VhMemLower::emit_srt_dir_ea_helper() {
    if (!bda_table_buf_.valid() || fn_srt_dir_ea_.valid()) return;

    const SpvTypeId params[3] = {t_u32_, t_u32_, t_u32_};
    const SpvTypeId t_fn = mod_.type_function(t_u64_, params);
    const SpvTypeId t_ptr_fn_u32 = mod_.type_pointer(spv::StorageClass::Function, t_u32_);
    const SpvTypeId t_ptr_fn_u64 = mod_.type_pointer(spv::StorageClass::Function, t_u64_);

    fn_srt_dir_ea_ = mod_.emit_function(t_u64_, spv::FunctionControlMask::None, t_fn.as_id());
    const SpvId p_byte_off = mod_.emit_function_parameter(t_u32_);
    const SpvId p_pkt = mod_.emit_function_parameter(t_u32_);
    const SpvId p_dir_off = mod_.emit_function_parameter(t_u32_);
    if (debug_symbols_) {
        mod_.debug_name(fn_srt_dir_ea_, "fn_srt_dir_ea");
    }

    (void)mod_.emit_label();
    const SpvId probe_var = mod_.emit_function_variable(t_ptr_fn_u32);
    const SpvId va_var = mod_.emit_function_variable(t_ptr_fn_u64);
    const SpvId stride_var = mod_.emit_function_variable(t_ptr_fn_u64);
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId c8 = mod_.const_u32(8u);
    const SpvId c0_u64 = mod_.const_u64(0ULL);
    const SpvId c1_u64 = mod_.const_u64(1ULL);
    mod_.emit_store(probe_var, c0);
    mod_.emit_store(va_var, c0_u64);
    mod_.emit_store(stride_var, c1_u64);

    const SpvId key30 = mod_.emit_bitwise_and(t_u32_, p_pkt, mod_.const_u32(0x3FFFFFFFu));
    const SpvId tbl = mod_.emit_shift_right_logical(t_u32_, key30, mod_.const_u32(24u));
    const SpvId idx = mod_.emit_bitwise_and(t_u32_, key30, mod_.const_u32(0x00FFFFFFu));

    const SpvLabelId lbl_srt_final = mod_.alloc_label_id();
    if (enable_gpu_desc_walk_ && bda_mode_var_.valid() && fn_bda_translate_.valid() && fault_fb_buf_.valid()) {
        const SpvId is_vs_dir = mod_.emit_i_equal(t_bool_, p_dir_off, mod_.const_u32(kVsSrtDirOffset));
        const SpvId is_vary_dir = mod_.emit_i_equal(t_bool_, p_dir_off, mod_.const_u32(kVarySrtDirOffset));
        const SpvId fb_base = mod_.emit_select(
            t_u32_, is_vary_dir, mod_.const_u32(16u),
            mod_.emit_select(t_u32_, is_vs_dir, mod_.const_u32(14u), mod_.const_u32(12u)));
        const SpvId lo_idxs[2] = {c0, fb_base};
        const SpvId hi_idxs[2] = {c0, mod_.emit_i_add(t_u32_, fb_base, c1)};
        const SpvId srdt_lo = mod_.emit_u_convert(
            t_u64_, mod_.emit_load(t_u32_, mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, lo_idxs)));
        const SpvId srdt_hi = mod_.emit_u_convert(
            t_u64_, mod_.emit_load(t_u32_, mod_.emit_access_chain(t_ptr_ssbo_u32_, fault_fb_buf_, hi_idxs)));
        const SpvId srdt_va = mod_.emit_bitwise_or(
            t_u64_, srdt_lo, mod_.emit_shift_left_logical(t_u64_, srdt_hi, mod_.const_u64(32ULL)));
        const SpvId use_gpu_srdt = mod_.emit_logical_and(
            t_bool_,
            mod_.emit_i_equal(t_bool_, mod_.emit_load(t_u32_, bda_mode_var_), mod_.const_u32(2u)),
            mod_.emit_i_not_equal(t_bool_, srdt_va, c0_u64));

        const SpvLabelId lbl_gpu_srdt = mod_.alloc_label_id();
        const SpvLabelId lbl_cpu_srt = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_srt_final.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(use_gpu_srdt, lbl_gpu_srdt.as_id(), lbl_cpu_srt.as_id());

        mod_.emit_label_id(lbl_gpu_srdt);
        const uint32_t align4[1] = {4u};
        const uint32_t align8[1] = {8u};
        const SpvId is_tbl62 = mod_.emit_i_equal(t_bool_, tbl, mod_.const_u32(62u));
        const SpvId srdt_entry_idx = mod_.emit_select(t_u32_, is_tbl62, idx, tbl);
        const SpvId res_va = mod_.emit_i_add(
            t_u64_, srdt_va,
            mod_.emit_shift_left_logical(t_u64_, mod_.emit_u_convert(t_u64_, srdt_entry_idx), mod_.const_u64(4ULL)));
        const SpvId xl_res_args[3] = {res_va, c0, c1};
        const SpvId res_bda = mod_.emit_function_call(t_u64_, fn_bda_translate_, xl_res_args);
        const SpvId res_bda_ok = mod_.emit_i_not_equal(t_bool_, res_bda, c0_u64);

        const SpvLabelId lbl_res_ok = mod_.alloc_label_id();
        const SpvLabelId lbl_res_done = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_res_done.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(res_bda_ok, lbl_res_ok.as_id(), lbl_res_done.as_id());

        mod_.emit_label_id(lbl_res_ok);
        const SpvId res_w0 = mod_.emit_load(
            t_u64_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u64_, res_bda),
            spv::MemoryAccessMask::Aligned, align8);
        const SpvId res_w1 = mod_.emit_load(
            t_u64_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u64_, mod_.emit_i_add(t_u64_, res_bda, mod_.const_u64(8ULL))),
            spv::MemoryAccessMask::Aligned, align8);
        const SpvId tbl_va = mod_.emit_bitwise_and(t_u64_, res_w0, mod_.const_u64(0x00FFFFFFFFFFFFFFULL));

        const SpvLabelId lbl_t62 = mod_.alloc_label_id();
        const SpvLabelId lbl_buf_desc = mod_.alloc_label_id();
        const SpvLabelId lbl_tbl_done = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_tbl_done.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_tbl62, lbl_t62.as_id(), lbl_buf_desc.as_id());

        mod_.emit_label_id(lbl_t62);
        mod_.emit_store(va_var, tbl_va);
        mod_.emit_store(stride_var, c1_u64);
        mod_.emit_branch(lbl_tbl_done.as_id());

        mod_.emit_label_id(lbl_buf_desc);
        const SpvId desc_off = mod_.emit_shift_left_logical(
            t_u64_, mod_.emit_u_convert(t_u64_, idx), mod_.const_u64(5ULL));
        const SpvId desc_end = mod_.emit_i_add(t_u64_, desc_off, mod_.const_u64(32ULL));
        const SpvId in_bounds = mod_.emit_logical_and(
            t_bool_,
            mod_.emit_i_not_equal(t_bool_, tbl_va, c0_u64),
            mod_.emit_u_less_than_equal(t_bool_, desc_end, res_w1));
        const SpvLabelId lbl_desc_load = mod_.alloc_label_id();
        const SpvLabelId lbl_desc_done = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_desc_done.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(in_bounds, lbl_desc_load.as_id(), lbl_desc_done.as_id());

        mod_.emit_label_id(lbl_desc_load);
        const SpvId desc_va = mod_.emit_i_add(t_u64_, tbl_va, desc_off);
        const SpvId xl_desc_args[3] = {desc_va, c0, c1};
        const SpvId desc_bda = mod_.emit_function_call(t_u64_, fn_bda_translate_, xl_desc_args);
        const SpvId desc_bda_ok = mod_.emit_i_not_equal(t_bool_, desc_bda, c0_u64);
        const SpvLabelId lbl_desc_read = mod_.alloc_label_id();
        const SpvLabelId lbl_desc_rd_done = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_desc_rd_done.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(desc_bda_ok, lbl_desc_read.as_id(), lbl_desc_rd_done.as_id());

        mod_.emit_label_id(lbl_desc_read);
        const SpvId d0 = mod_.emit_load(
            t_u32_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, desc_bda),
            spv::MemoryAccessMask::Aligned, align4);
        const SpvId dtype = mod_.emit_bitwise_and(t_u32_, d0, mod_.const_u32(0xFu));
        const SpvId is_buf = mod_.emit_logical_or(
            t_bool_,
            mod_.emit_i_equal(t_bool_, dtype, c8),
            mod_.emit_i_equal(t_bool_, dtype, mod_.const_u32(9u)));
        const SpvId buf_va = mod_.emit_load(
            t_u64_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u64_, mod_.emit_i_add(t_u64_, desc_bda, mod_.const_u64(8ULL))),
            spv::MemoryAccessMask::Aligned, align8);
        const SpvId raw_stride = mod_.emit_load(
            t_u32_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, mod_.emit_i_add(t_u64_, desc_bda, mod_.const_u64(16ULL))),
            spv::MemoryAccessMask::Aligned, align4);
        const SpvId stride_nz = mod_.emit_i_not_equal(t_bool_, raw_stride, c0);
        const SpvId eff_stride = mod_.emit_select(t_u64_, stride_nz, mod_.emit_u_convert(t_u64_, raw_stride), c1_u64);
        mod_.emit_store(va_var, mod_.emit_select(t_u64_, is_buf, buf_va, c0_u64));
        mod_.emit_store(stride_var, mod_.emit_select(t_u64_, is_buf, eff_stride, c1_u64));
        mod_.emit_branch(lbl_desc_rd_done.as_id());

        mod_.emit_label_id(lbl_desc_rd_done);
        mod_.emit_branch(lbl_desc_done.as_id());

        mod_.emit_label_id(lbl_desc_done);
        mod_.emit_branch(lbl_tbl_done.as_id());

        mod_.emit_label_id(lbl_tbl_done);
        mod_.emit_branch(lbl_res_done.as_id());

        mod_.emit_label_id(lbl_res_done);
        mod_.emit_branch(lbl_srt_final.as_id());

        mod_.emit_label_id(lbl_cpu_srt);
    }
    const SpvId h0 = mod_.emit_bitwise_and(
        t_u32_,
        mod_.emit_bitwise_xor(t_u32_, mod_.emit_i_mul(t_u32_, tbl, mod_.const_u32(31u)), idx),
        mod_.const_u32(kSrtDirMask));
    const SpvId target_key = mod_.emit_bitwise_or(
        t_u64_, mod_.const_u64(1ULL << 63), mod_.emit_u_convert(t_u64_, key30));
    const SpvId key_mask = mod_.const_u64(0x800000003FFFFFFFULL);

    /* Loop-free 4-way linear probe using straight-line OpSelect (no OpLoopMerge):
     * Mesa NIR/LLVM inlines fn_srt_dir_ea_ at every call site (45-68x per shader in
     * going_under); keeping an OpLoopMerge inside it creates 50+ loops per shader
     * and causes a ~2.8x compile-time slowdown on Lavapipe. */
    SpvId cur_va = c0_u64;
    SpvId cur_stride = c1_u64;
    SpvId found = mod_.const_bool(false);
    for (uint32_t p = 0u; p < 4u; ++p) {
        const SpvId slot_off = (p == 0u)
                                   ? h0
                                   : mod_.emit_bitwise_and(
                                         t_u32_, mod_.emit_i_add(t_u32_, h0, mod_.const_u32(p)),
                                         mod_.const_u32(kSrtDirMask));
        const SpvId abs_slot = mod_.emit_i_add(t_u32_, p_dir_off, slot_off);
        const SpvId idx_a[3] = {c0, abs_slot, c0};
        const SpvId slot_a = mod_.emit_load(
            t_u64_, mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, idx_a));
        const SpvId masked = mod_.emit_bitwise_and(t_u64_, slot_a, key_mask);
        const SpvId raw_match = mod_.emit_i_equal(t_bool_, masked, target_key);
        const SpvId is_match = (p == 0u)
                                   ? raw_match
                                   : mod_.emit_logical_and(
                                         t_bool_, mod_.emit_logical_not(t_bool_, found), raw_match);
        const SpvId idx_b[3] = {c0, abs_slot, c1};
        const SpvId slot_b = mod_.emit_load(
            t_u64_, mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, idx_b));
        const SpvId stride64 = mod_.emit_bitwise_and(
            t_u64_, mod_.emit_shift_right_logical(t_u64_, slot_a, mod_.const_u64(32ULL)),
            mod_.const_u64(0x7FFFFFFFULL));
        cur_va = mod_.emit_select(t_u64_, is_match, slot_b, cur_va);
        cur_stride = mod_.emit_select(t_u64_, is_match, stride64, cur_stride);
        found = (p == 0u) ? raw_match : mod_.emit_logical_or(t_bool_, found, is_match);
    }
    mod_.emit_store(va_var, cur_va);
    mod_.emit_store(stride_var, cur_stride);
    mod_.emit_branch(lbl_srt_final.as_id());

    mod_.emit_label_id(lbl_srt_final);
    const SpvId found_va = mod_.emit_load(t_u64_, va_var);
    const SpvId found_stride = mod_.emit_load(t_u64_, stride_var);
    const SpvId off64 = mod_.emit_u_convert(t_u64_, p_byte_off);
    const SpvId scaled = mod_.emit_i_mul(t_u64_, off64, found_stride);
    const SpvId ea = mod_.emit_i_add(t_u64_, found_va, scaled);
    mod_.emit_return_value(ea);
    mod_.emit_function_end();
}

SpvId VhMemLower::emit_srt_dir_ea(SpvId byte_off_u32, SpvId pkt_u32) {
    if (!bda_table_buf_.valid() || !fn_srt_dir_ea_.valid()) {
        return mod_.emit_u_convert(t_u64_, byte_off_u32);
    }
    const SpvId args[3] = {byte_off_u32, pkt_u32, mod_.const_u32(srt_dir_offset_)};
    return mod_.emit_function_call(t_u64_, fn_srt_dir_ea_, args);
}

bool VhMemLower::lower_lea_pka(VhLowerCtx &ctx, const VhInsn &insn) {
    if (!bda_table_buf_.valid()) {
        const uint8_t dst = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        for (uint32_t c = 0u; c < 2u && dst + c < 64u; ++c)
            ctx.regs().write_gpr32(static_cast<uint8_t>(dst + c), mod_.const_u32(0u));
        return !mod_.oom();
    }
    const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                         : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const SpvId byte_off = (insn.num_srcs >= 1u && insn.src[0] != 0xFFu)
                               ? ctx.decode_src32(insn.src[0], insn.fau_page)
                               : mod_.const_u32(0u);
    const SpvId pkt = (insn.num_srcs >= 2u && insn.src[1] != 0xFFu)
                          ? ctx.decode_src32(insn.src[1], insn.fau_page)
                          : mod_.const_u32(0u);
    const SpvId ea64 = emit_srt_dir_ea(byte_off, pkt);
    if (dst < 64u) {
        addr_origin_[dst] = VhStaticAddrOrigin{};
        if (dst + 1u < 64u) addr_origin_[dst + 1u] = VhStaticAddrOrigin{};
        const SpvId lo = mod_.emit_u_convert(t_u32_, ea64);
        const SpvId hi = mod_.emit_u_convert(
            t_u32_, mod_.emit_shift_right_logical(t_u64_, ea64, mod_.const_u64(32ULL)));
        ctx.regs().write_gpr32(dst, lo);
        if (dst + 1u < 64u) {
            ctx.regs().write_gpr32(static_cast<uint8_t>(dst + 1u), hi);
        }
    }
    return !mod_.oom();
}

bool VhMemLower::lower_ld_pka(VhLowerCtx &ctx, const VhInsn &insn,
                              const VhLowerRule &rule, uint32_t pc_index) {
    const uint32_t xfer_bytes = rule.mem_bytes ? static_cast<uint32_t>(rule.mem_bytes) : 4u;
    const bool sign_ext = ((insn.raw >> 39) & 1u) != 0u;
    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst
                                            : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const SpvId byte_off = (insn.num_srcs >= 1u && insn.src[0] != 0xFFu)
                               ? ctx.decode_src32(insn.src[0], insn.fau_page)
                               : mod_.const_u32(0u);
    if (direct_desc_plan_ && direct_desc_plan_->eligible_direct_pka &&
        insn.num_srcs >= 2u && insn.src[1] >= 0x80u && insn.src[1] <= 0xBFu) {
        const int32_t bind = direct_desc_plan_->find_pka_binding(insn.fau_page, insn.src[1], fau_word_offset_);
        if (bind >= 0 && static_cast<uint32_t>(bind) < srt_ssbos_.size() &&
            srt_ssbos_[static_cast<uint32_t>(bind)].valid()) {
            const SpvId ssbo = srt_ssbos_[static_cast<uint32_t>(bind)];
            const uint32_t nregs = std::min<uint32_t>((xfer_bytes + 3u) / 4u, 4u);
            const bool off_is_fau = (insn.num_srcs >= 1u && insn.src[0] >= 0x80u && insn.src[0] <= 0xBFu);
            const bool assume_align4 =
                direct_pka_aligned4_ && off_is_fau && xfer_bytes >= 4u && (xfer_bytes & 3u) == 0u &&
                !direct_desc_plan_->pka_off_fau_overflow;
            SpvId words[4];
            emit_ssbo_load_vec(ssbo, byte_off, xfer_bytes, sign_ext, nregs, words, assume_align4);
            for (uint32_t r = 0u; r < nregs && sr_reg + r < 64u; ++r) {
                ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + r), words[r]);
                invalidate_reg(static_cast<uint8_t>(sr_reg + r));
            }
            used_ssbo_mask_ |= (1u << static_cast<uint32_t>(bind));
            return !mod_.oom();
        }
    }
    if (!bda_table_buf_.valid()) {
        if (sr_reg < 64u) ctx.regs().write_gpr32(sr_reg, mod_.const_u32(0u));
        return !mod_.oom();
    }
    const SpvId pkt = (insn.num_srcs >= 2u && insn.src[1] != 0xFFu)
                          ? ctx.decode_src32(insn.src[1], insn.fau_page)
                          : mod_.const_u32(0u);

    static const bool use_srt_bda_cache = []() {
        const char *e = std::getenv("VULKEND_SRT_BDA_CACHE");
        return !(e && e[0] == '0');
    }();
    const bool pkt_is_fau = (insn.num_srcs >= 2u && insn.src[1] >= 0x80u && insn.src[1] <= 0xBFu);
    if (use_srt_bda_cache && pkt_is_fau && fn_srt_dir_ea_.valid()) {
        const uint64_t cache_key =
            (static_cast<uint64_t>(srt_dir_offset_) << 32) |
            (static_cast<uint64_t>(insn.fau_page) << 8) |
            static_cast<uint64_t>(insn.src[1]);
        auto it = srt_pka_cache_.find(cache_key);
        if (it == srt_pka_cache_.end()) {
            const SpvId base_va = emit_srt_dir_ea(mod_.const_u32(0u), pkt);
            const SpvId host_base_va = call_bda_translate(base_va, pc_index * 8u, kFaultAccessRead);
            it = srt_pka_cache_.emplace(cache_key, SrtPkaCacheEntry{base_va, mod_.const_u64(1ULL), host_base_va}).first;
        }
        const SpvId off64 = mod_.emit_u_convert(t_u64_, byte_off);
        const SpvId host_va = mod_.emit_i_add(t_u64_, it->second.host_base_va, off64);
        const SpvId host_ok = mod_.emit_i_not_equal(t_bool_, it->second.host_base_va, mod_.const_u64(0ULL));
        const SpvId eff_host_va = mod_.emit_select(t_u64_, host_ok, host_va, mod_.const_u64(0ULL));
        return emit_bda_load_at_host_va(ctx, eff_host_va, sr_reg, xfer_bytes, sign_ext);
    }

    const SpvId guest_va = emit_srt_dir_ea(byte_off, pkt);
    return emit_bda_load_at_guest_va(ctx, guest_va, sr_reg, xfer_bytes, sign_ext, pc_index);
}

bool VhMemLower::emit_bda_load_at_guest_va(VhLowerCtx &ctx, SpvId guest_va, uint8_t sr_reg,
                                           uint32_t xfer_bytes, bool sign_ext, uint32_t pc_index,
                                           SpvId *out_merged_words,
                                           SpvLabelId *out_merge_lbl) {
    const SpvId host_va = call_bda_translate(guest_va, pc_index * 8u, kFaultAccessRead);
    return emit_bda_load_at_host_va(ctx, host_va, sr_reg, xfer_bytes, sign_ext,
                                    out_merged_words, out_merge_lbl);
}

bool VhMemLower::emit_bda_load_at_host_va(VhLowerCtx &ctx, SpvId host_va, uint8_t sr_reg,
                                          uint32_t xfer_bytes, bool sign_ext,
                                          SpvId *out_merged_words,
                                          SpvLabelId *out_merge_lbl) {
    const uint32_t nregs = std::min<uint32_t>((xfer_bytes + 3u) / 4u, 4u);
    const SpvId is_mapped = mod_.emit_i_not_equal(t_bool_, host_va, mod_.const_u64(0ULL));

    const SpvLabelId lbl_mapped = mod_.alloc_label_id();
    const SpvLabelId lbl_unmapped = mod_.alloc_label_id();
    const SpvLabelId lbl_merge = mod_.alloc_label_id();

    mod_.emit_selection_merge(lbl_merge.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_mapped, lbl_mapped.as_id(), lbl_unmapped.as_id());

    mod_.emit_label_id(lbl_mapped);
    SpvId loaded_words[4] = {mod_.const_u32(0u), mod_.const_u32(0u),
                             mod_.const_u32(0u), mod_.const_u32(0u)};
    const uint32_t align4[1] = {4u};
    if (xfer_bytes < 4u) {
        const SpvId aligned_va = mod_.emit_bitwise_and(t_u64_, host_va, mod_.const_u64(~3ULL));
        const SpvId sub_byte = mod_.emit_u_convert(
            t_u32_, mod_.emit_bitwise_and(t_u64_, host_va, mod_.const_u64(3ULL)));
        const SpvId sh = mod_.emit_shift_left_logical(t_u32_, sub_byte, mod_.const_u32(3u));
        const SpvId ptr = mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, aligned_va);
        SpvId w = mod_.emit_load(t_u32_, ptr, spv::MemoryAccessMask::Aligned, align4);
        w = mod_.emit_shift_right_logical(t_u32_, w, sh);
        if (xfer_bytes == 1u) {
            w = mod_.emit_bitwise_and(t_u32_, w, mod_.const_u32(0xFFu));
            if (sign_ext) {
                w = mod_.emit_shift_right_arithmetic(
                    t_u32_, mod_.emit_shift_left_logical(t_u32_, w, mod_.const_u32(24u)),
                    mod_.const_u32(24u));
            }
        } else if (xfer_bytes == 2u) {
            w = mod_.emit_bitwise_and(t_u32_, w, mod_.const_u32(0xFFFFu));
            if (sign_ext) {
                w = mod_.emit_shift_right_arithmetic(
                    t_u32_, mod_.emit_shift_left_logical(t_u32_, w, mod_.const_u32(16u)),
                    mod_.const_u32(16u));
            }
        } else {
            w = mod_.emit_bitwise_and(t_u32_, w, mod_.const_u32(0x00FFFFFFu));
        }
        loaded_words[0] = w;
    } else {
        for (uint32_t r = 0u; r < nregs; ++r) {
            const SpvId elem_va = (r == 0u)
                                      ? host_va
                                      : mod_.emit_i_add(t_u64_, host_va, mod_.const_u64(r * 4ULL));
            const SpvId ptr = mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, elem_va);
            SpvId w = mod_.emit_load(t_u32_, ptr, spv::MemoryAccessMask::Aligned, align4);
            if (xfer_bytes == 6u && r == 1u) {
                w = mod_.emit_bitwise_and(t_u32_, w, mod_.const_u32(0xFFFFu));
            }
            loaded_words[r] = w;
        }
    }
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_unmapped);
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_merge);
    if (out_merge_lbl) *out_merge_lbl = lbl_merge;
    const SpvId c0 = mod_.const_u32(0u);
    for (uint32_t r = 0u; r < nregs && sr_reg + r < 64u; ++r) {
        const SpvPairIdId phi_ops[2] = {
            {loaded_words[r], lbl_mapped.as_id()},
            {c0, lbl_unmapped.as_id()},
        };
        const SpvId merged = mod_.emit_phi(t_u32_, phi_ops);
        if (out_merged_words) {
            out_merged_words[r] = merged;
        } else {
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + r), merged);
            invalidate_reg(static_cast<uint8_t>(sr_reg + r));
        }
    }
    return true;
}

bool VhMemLower::lower_store(VhLowerCtx &ctx, const VhInsn &insn,
                             const VhLowerRule &rule, uint32_t pc_index) {
    const uint32_t xfer_bytes = rule.mem_bytes ? static_cast<uint32_t>(rule.mem_bytes) : 4u;
    const uint32_t nregs = std::min<uint32_t>((xfer_bytes + 3u) / 4u, 4u);
    const int32_t imm_off = static_cast<int32_t>(static_cast<int16_t>(insn.imm32 & 0xFFFFu));
    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst
                                            : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const bool has_src0 = (insn.num_srcs > 0u && insn.src[0] != 0xFFu);
    const uint8_t s0 = (has_src0 && insn.src[0] < 128u) ? static_cast<uint8_t>(insn.src[0] & 0x3Fu) : 0xFFu;

    SpvId words[4] = {mod_.const_u32(0u), mod_.const_u32(0u),
                      mod_.const_u32(0u), mod_.const_u32(0u)};
    for (uint32_t r = 0u; r < nregs; ++r) {
        words[r] = (sr_reg + r < 64u) ? ctx.regs().read_gpr32(static_cast<uint8_t>(sr_reg + r))
                                      : mod_.const_u32(0u);
    }

    // Fast path 1: Synthetic short compute shader referencing SSBO0[gid]
    if (synthetic_short_ssbo0_ && srt_ssbos_[0].valid() &&
        (!has_src0 || (s0 == 0u && addr_origin_[0].space == VhAddrSpace::GenericBda && !scan_.uses_bda))) {
        const SpvId gid_x = load_gid_x();
        const SpvId byte_off = mod_.emit_i_add(
            t_u32_,
            mod_.emit_i_mul(t_u32_, gid_x, mod_.const_u32(xfer_bytes)),
            mod_.const_u32(static_cast<uint32_t>(imm_off)));
        emit_ssbo_store_bytes(srt_ssbos_[0], byte_off, xfer_bytes, words, nregs);
        used_ssbo_mask_ |= 1u;
        return true;
    }

    // Fast path 2: Static SRT SSBO / WLS / TLS provenance from LEA_BUF_IMM
    if (has_src0 && s0 < 64u && addr_origin_[s0].space != VhAddrSpace::GenericBda) {
        const VhStaticAddrOrigin &orig = addr_origin_[s0];
        const SpvId byte_off = (imm_off == 0)
                                   ? orig.byte_offset_u32
                                   : mod_.emit_i_add(t_u32_, orig.byte_offset_u32,
                                                     mod_.const_u32(static_cast<uint32_t>(imm_off)));
        if ((orig.space == VhAddrSpace::IdvsPosOut || orig.space == VhAddrSpace::IdvsVaryOut) &&
            idvs_output_writer_) {
            const uint32_t out_off = (imm_off >= 0) ? static_cast<uint32_t>(imm_off) : 0u;
            idvs_output_writer_(orig.space == VhAddrSpace::IdvsPosOut, out_off, xfer_bytes, words);
            return !mod_.oom();
        }
        if (orig.space == VhAddrSpace::SrtSsbo && srt_ssbos_[orig.binding_index].valid()) {
            emit_ssbo_store_bytes(srt_ssbos_[orig.binding_index], byte_off, xfer_bytes, words, nregs);
            return true;
        }
        if (orig.space == VhAddrSpace::Wls && wls_wg_arr_.valid()) {
            const SpvId base_w = mod_.emit_shift_right_logical(t_u32_, byte_off, mod_.const_u32(2u));
            for (uint32_t r = 0u; r < nregs; ++r) {
                const SpvId w_idx = (r == 0u) ? base_w : mod_.emit_i_add(t_u32_, base_w, mod_.const_u32(r));
                emit_array_store_u32(wls_wg_arr_, spv::StorageClass::Workgroup,
                                     wls_words_, w_idx, words[r]);
            }
            return true;
        }
        if (orig.space == VhAddrSpace::Tls && tls_priv_arr_.valid()) {
            const SpvId base_w = mod_.emit_shift_right_logical(t_u32_, byte_off, mod_.const_u32(2u));
            for (uint32_t r = 0u; r < nregs; ++r) {
                const SpvId w_idx = (r == 0u) ? base_w : mod_.emit_i_add(t_u32_, base_w, mod_.const_u32(r));
                emit_array_store_u32(tls_priv_arr_, spv::StorageClass::Private,
                                     tls_words_, w_idx, words[r]);
            }
            return true;
        }
    }

    // General path: 48-bit sparse BDA hash table translation via %fn_bda_translate;
    // unmapped page suppresses the store completely.
    SpvId guest_va = read_base_va64(ctx, insn);
    if (imm_off != 0) {
        const uint64_t sext_off = static_cast<uint64_t>(static_cast<int64_t>(imm_off));
        guest_va = mod_.emit_i_add(t_u64_, guest_va, mod_.const_u64(sext_off));
    }

    const bool has_idvs_tag = static_cast<bool>(idvs_output_writer_);
    SpvLabelId lbl_idvs_done{0u};
    if (has_idvs_tag) {
        const SpvId idvs_tag = mod_.emit_bitwise_and(
            t_u32_,
            mod_.emit_u_convert(
                t_u32_, mod_.emit_shift_right_logical(t_u64_, guest_va, mod_.const_u64(60ULL))),
            mod_.const_u32(3u));
        const SpvId is_idvs_pos = mod_.emit_i_equal(t_bool_, idvs_tag, mod_.const_u32(2u));
        const SpvId is_idvs_vary = mod_.emit_i_equal(t_bool_, idvs_tag, mod_.const_u32(1u));
        const SpvId is_idvs = mod_.emit_logical_or(t_bool_, is_idvs_pos, is_idvs_vary);
        const SpvLabelId lbl_idvs = mod_.alloc_label_id();
        const SpvLabelId lbl_non_idvs = mod_.alloc_label_id();
        lbl_idvs_done = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_idvs_done.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_idvs, lbl_idvs.as_id(), lbl_non_idvs.as_id());

        mod_.emit_label_id(lbl_idvs);
        const uint32_t out_off = (imm_off >= 0) ? static_cast<uint32_t>(imm_off) : 0u;
        const SpvLabelId lbl_pos = mod_.alloc_label_id();
        const SpvLabelId lbl_vary = mod_.alloc_label_id();
        const SpvLabelId lbl_idvs_m = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_idvs_m.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_idvs_pos, lbl_pos.as_id(), lbl_vary.as_id());
        mod_.emit_label_id(lbl_pos);
        idvs_output_writer_(true, out_off, xfer_bytes, words);
        mod_.emit_branch(lbl_idvs_m.as_id());
        mod_.emit_label_id(lbl_vary);
        idvs_output_writer_(false, out_off, xfer_bytes, words);
        mod_.emit_branch(lbl_idvs_m.as_id());
        mod_.emit_label_id(lbl_idvs_m);
        mod_.emit_branch(lbl_idvs_done.as_id());

        mod_.emit_label_id(lbl_non_idvs);
    }

    const bool has_local_tag = (scan_.uses_wls && wls_wg_arr_.valid()) || (scan_.uses_tls && tls_priv_arr_.valid());
    SpvLabelId lbl_store_done{0u};
    if (has_local_tag) {
        const SpvId tag_bits = mod_.emit_u_convert(
            t_u32_, mod_.emit_shift_right_logical(t_u64_, guest_va, mod_.const_u64(62ULL)));
        const SpvId is_wls = (scan_.uses_wls && wls_wg_arr_.valid())
                                 ? mod_.emit_i_equal(t_bool_, tag_bits, mod_.const_u32(2u))
                                 : mod_.const_bool(false);
        const SpvId is_tls = (scan_.uses_tls && tls_priv_arr_.valid())
                                 ? mod_.emit_i_equal(t_bool_, tag_bits, mod_.const_u32(1u))
                                 : mod_.const_bool(false);
        const SpvId is_local = mod_.emit_logical_or(t_bool_, is_wls, is_tls);
        const SpvLabelId lbl_local = mod_.alloc_label_id();
        const SpvLabelId lbl_bda = mod_.alloc_label_id();
        lbl_store_done = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_store_done.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_local, lbl_local.as_id(), lbl_bda.as_id());

        mod_.emit_label_id(lbl_local);
        const SpvId off32 = mod_.emit_u_convert(t_u32_, guest_va);
        const SpvId base_w = mod_.emit_shift_right_logical(t_u32_, off32, mod_.const_u32(2u));
        if (scan_.uses_wls && wls_wg_arr_.valid() && scan_.uses_tls && tls_priv_arr_.valid()) {
            const SpvLabelId lbl_wls = mod_.alloc_label_id();
            const SpvLabelId lbl_tls = mod_.alloc_label_id();
            const SpvLabelId lbl_loc_m = mod_.alloc_label_id();
            mod_.emit_selection_merge(lbl_loc_m.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(is_wls, lbl_wls.as_id(), lbl_tls.as_id());
            mod_.emit_label_id(lbl_wls);
            for (uint32_t r = 0u; r < nregs; ++r) {
                const SpvId w_idx = (r == 0u) ? base_w : mod_.emit_i_add(t_u32_, base_w, mod_.const_u32(r));
                emit_array_store_u32(wls_wg_arr_, spv::StorageClass::Workgroup, wls_words_, w_idx, words[r]);
            }
            mod_.emit_branch(lbl_loc_m.as_id());
            mod_.emit_label_id(lbl_tls);
            for (uint32_t r = 0u; r < nregs; ++r) {
                const SpvId w_idx = (r == 0u) ? base_w : mod_.emit_i_add(t_u32_, base_w, mod_.const_u32(r));
                emit_array_store_u32(tls_priv_arr_, spv::StorageClass::Private, tls_words_, w_idx, words[r]);
            }
            mod_.emit_branch(lbl_loc_m.as_id());
            mod_.emit_label_id(lbl_loc_m);
        } else if (scan_.uses_wls && wls_wg_arr_.valid()) {
            for (uint32_t r = 0u; r < nregs; ++r) {
                const SpvId w_idx = (r == 0u) ? base_w : mod_.emit_i_add(t_u32_, base_w, mod_.const_u32(r));
                emit_array_store_u32(wls_wg_arr_, spv::StorageClass::Workgroup, wls_words_, w_idx, words[r]);
            }
        } else {
            for (uint32_t r = 0u; r < nregs; ++r) {
                const SpvId w_idx = (r == 0u) ? base_w : mod_.emit_i_add(t_u32_, base_w, mod_.const_u32(r));
                emit_array_store_u32(tls_priv_arr_, spv::StorageClass::Private, tls_words_, w_idx, words[r]);
            }
        }
        mod_.emit_branch(lbl_store_done.as_id());

        mod_.emit_label_id(lbl_bda);
    }

    if (!scan_.uses_bda || !fn_bda_translate_.valid() || !t_ptr_psb_u32_.valid()) {
        if (has_local_tag) {
            mod_.emit_branch(lbl_store_done.as_id());
            mod_.emit_label_id(lbl_store_done);
        }
        if (has_idvs_tag) {
            mod_.emit_branch(lbl_idvs_done.as_id());
            mod_.emit_label_id(lbl_idvs_done);
        }
        return true;
    }

    emitted_bda_store_ = true;
    const SpvId host_va = call_bda_translate(guest_va, pc_index * 8u, kFaultAccessWrite);
    const SpvId is_mapped = mod_.emit_i_not_equal(t_bool_, host_va, mod_.const_u64(0ULL));

    const SpvLabelId lbl_mapped = mod_.alloc_label_id();
    const SpvLabelId lbl_merge = mod_.alloc_label_id();

    mod_.emit_selection_merge(lbl_merge.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_mapped, lbl_mapped.as_id(), lbl_merge.as_id());

    mod_.emit_label_id(lbl_mapped);
    if (xfer_bytes == 1u) {
        const SpvTypeId t_u8 = mod_.type_int(8u, false);
        if (!t_ptr_psb_u8_.valid()) {
            t_ptr_psb_u8_ = mod_.type_pointer(spv::StorageClass::PhysicalStorageBuffer, t_u8);
        }
        const uint32_t align1[1] = {1u};
        const SpvId ptr = mod_.emit_convert_u_to_ptr(t_ptr_psb_u8_, host_va);
        mod_.emit_store(ptr, mod_.emit_u_convert(t_u8, words[0]),
                        spv::MemoryAccessMask::Aligned, align1);
    } else if (xfer_bytes == 2u) {
        const SpvTypeId t_u16 = mod_.type_int(16u, false);
        if (!t_ptr_psb_u16_.valid()) {
            t_ptr_psb_u16_ = mod_.type_pointer(spv::StorageClass::PhysicalStorageBuffer, t_u16);
        }
        const uint32_t align2[1] = {2u};
        const SpvId ptr = mod_.emit_convert_u_to_ptr(t_ptr_psb_u16_, host_va);
        mod_.emit_store(ptr, mod_.emit_u_convert(t_u16, words[0]),
                        spv::MemoryAccessMask::Aligned, align2);
    } else if (xfer_bytes == 3u) {
        const SpvTypeId t_u8 = mod_.type_int(8u, false);
        if (!t_ptr_psb_u8_.valid()) {
            t_ptr_psb_u8_ = mod_.type_pointer(spv::StorageClass::PhysicalStorageBuffer, t_u8);
        }
        const uint32_t align1[1] = {1u};
        for (uint32_t b = 0u; b < 3u; ++b) {
            const SpvId bva = (b == 0u) ? host_va : mod_.emit_i_add(t_u64_, host_va, mod_.const_u64(b));
            const SpvId sh_v = (b == 0u) ? words[0]
                                         : mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(b * 8u));
            const SpvId ptr = mod_.emit_convert_u_to_ptr(t_ptr_psb_u8_, bva);
            mod_.emit_store(ptr, mod_.emit_u_convert(t_u8, sh_v),
                            spv::MemoryAccessMask::Aligned, align1);
        }
    } else {
        const uint32_t align4[1] = {4u};
        for (uint32_t r = 0u; r < nregs; ++r) {
            const SpvId elem_va = (r == 0u)
                                      ? host_va
                                      : mod_.emit_i_add(t_u64_, host_va, mod_.const_u64(r * 4ULL));
            if (xfer_bytes == 6u && r == 1u) {
                const SpvTypeId t_u16 = mod_.type_int(16u, false);
                if (!t_ptr_psb_u16_.valid()) {
                    t_ptr_psb_u16_ = mod_.type_pointer(spv::StorageClass::PhysicalStorageBuffer, t_u16);
                }
                const uint32_t align2[1] = {2u};
                const SpvId ptr = mod_.emit_convert_u_to_ptr(t_ptr_psb_u16_, elem_va);
                mod_.emit_store(ptr, mod_.emit_u_convert(t_u16, words[1]),
                                spv::MemoryAccessMask::Aligned, align2);
            } else {
                const SpvId ptr = mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, elem_va);
                mod_.emit_store(ptr, words[r], spv::MemoryAccessMask::Aligned, align4);
            }
        }
    }
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_merge);
    if (has_local_tag) {
        mod_.emit_branch(lbl_store_done.as_id());
        mod_.emit_label_id(lbl_store_done);
    }
    if (has_idvs_tag) {
        mod_.emit_branch(lbl_idvs_done.as_id());
        mod_.emit_label_id(lbl_idvs_done);
    }
    return true;
}

bool VhMemLower::lower_atomic(VhLowerCtx &ctx, const VhInsn &insn,
                              const VhLowerRule &rule, uint32_t pc_index) {
    const bool is_i64 = (rule.mem_bytes >= 8u);
    if (is_i64) {
        mod_.require_capability(spv::Capability::Int64Atomics);
    }
    const SpvTypeId t_atom = is_i64 ? t_u64_ : t_u32_;
    const SpvTypeId t_ptr_atom = is_i64 ? t_ptr_psb_u64_ : t_ptr_psb_u32_;

    const uint32_t byte_off = static_cast<uint32_t>((insn.raw >> 8) & 0xFFu);
    const uint8_t sr_in = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint8_t sr_out = static_cast<uint8_t>((insn.raw >> 16) & 0x3Fu);

    auto read_reg_atom = [&](uint8_t r) -> SpvId {
        const SpvId lo = (r < 64u) ? ctx.regs().read_gpr32(r) : mod_.const_u32(0u);
        if (!is_i64) return lo;
        const SpvId hi = (r + 1u < 64u) ? ctx.regs().read_gpr32(static_cast<uint8_t>(r + 1u))
                                        : mod_.const_u32(0u);
        return mod_.emit_bitwise_or(
            t_u64_, mod_.emit_u_convert(t_u64_, lo),
            mod_.emit_shift_left_logical(t_u64_, mod_.emit_u_convert(t_u64_, hi),
                                         mod_.const_u64(32ULL)));
    };

    SpvId guest_va = read_base_va64(ctx, insn);
    if (byte_off != 0u) {
        guest_va = mod_.emit_i_add(t_u64_, guest_va, mod_.const_u64(byte_off));
    }

    const SpvId arg = read_reg_atom(sr_in);
    SpvId cmp_val = is_i64 ? mod_.const_u64(0ULL) : mod_.const_u32(0u);
    if (rule.op == VH_LOP_ACMPXCHG) {
        cmp_val = read_reg_atom(static_cast<uint8_t>(sr_in + (is_i64 ? 2u : 1u)));
    }

    const bool do_return = (rule.op == VH_LOP_ACMPXCHG || rule.op == VH_LOP_AXCHG ||
                            (rule.op_flags & 1u) != 0u);
    const uint8_t ret_reg = (rule.op == VH_LOP_ATOM1) ? sr_in : sr_out;
    const SpvId c1_atom = is_i64 ? mod_.const_u64(1ULL) : mod_.const_u32(1u);

    auto emit_atomic_at_ptr = [&](SpvId ptr, SpvId scope, SpvId sem_ar, SpvId sem_a) -> SpvId {
        if (rule.op == VH_LOP_ATOM1) {
            const uint32_t atom1_opc = static_cast<uint32_t>((insn.raw >> 22) & 0x7u);
            switch (atom1_opc) {
                case 0u: return mod_.emit_atomic_i_add(t_atom, ptr, scope, sem_ar, c1_atom);
                case 1u: return mod_.emit_atomic_i_sub(t_atom, ptr, scope, sem_ar, c1_atom);
                case 2u: return mod_.emit_atomic_u_max(t_atom, ptr, scope, sem_ar, c1_atom);
                case 3u: return mod_.emit_atomic_s_max(t_atom, ptr, scope, sem_ar, c1_atom);
                case 4u: return mod_.emit_atomic_or(t_atom, ptr, scope, sem_ar, c1_atom);
                default: return mod_.emit_atomic_i_add(t_atom, ptr, scope, sem_ar, c1_atom);
            }
        }
        if (rule.op == VH_LOP_ACMPXCHG) {
            return mod_.emit_atomic_compare_exchange(t_atom, ptr, scope, sem_ar, sem_a, arg, cmp_val);
        }
        if (rule.op == VH_LOP_AXCHG) {
            return mod_.emit_atomic_exchange(t_atom, ptr, scope, sem_ar, arg);
        }
        const uint32_t atom_opc = static_cast<uint32_t>((insn.raw >> 22) & 0xFu);
        switch (atom_opc) {
            case 0u:
            case 1u:
            case 2u:  return mod_.emit_atomic_i_add(t_atom, ptr, scope, sem_ar, arg);
            case 8u:  return mod_.emit_atomic_s_min(t_atom, ptr, scope, sem_ar, arg);
            case 9u:  return mod_.emit_atomic_s_max(t_atom, ptr, scope, sem_ar, arg);
            case 10u: return mod_.emit_atomic_u_min(t_atom, ptr, scope, sem_ar, arg);
            case 11u: return mod_.emit_atomic_u_max(t_atom, ptr, scope, sem_ar, arg);
            case 12u: return mod_.emit_atomic_and(t_atom, ptr, scope, sem_ar, arg);
            case 13u: return mod_.emit_atomic_or(t_atom, ptr, scope, sem_ar, arg);
            case 14u: return mod_.emit_atomic_xor(t_atom, ptr, scope, sem_ar, arg);
            case 15u: return mod_.emit_atomic_exchange(t_atom, ptr, scope, sem_ar, arg);
            default:  return mod_.emit_atomic_i_add(t_atom, ptr, scope, sem_ar, arg);
        }
    };

    auto write_ret_atom = [&](SpvId val) {
        if (!do_return || ret_reg >= 64u) return;
        if (is_i64) {
            const SpvId lo = mod_.emit_u_convert(t_u32_, val);
            const SpvId hi = mod_.emit_u_convert(
                t_u32_, mod_.emit_shift_right_logical(t_u64_, val, mod_.const_u64(32ULL)));
            ctx.regs().write_gpr32(ret_reg, lo);
            invalidate_reg(ret_reg);
            if (ret_reg + 1u < 64u) {
                ctx.regs().write_gpr32(static_cast<uint8_t>(ret_reg + 1u), hi);
                invalidate_reg(static_cast<uint8_t>(ret_reg + 1u));
            }
        } else {
            ctx.regs().write_gpr32(ret_reg, val);
            invalidate_reg(ret_reg);
        }
    };

    // Fast path: static intra-block WLS provenance for 32-bit Workgroup atomics
    const bool has_s0 = (insn.num_srcs > 0u && insn.src[0] != 0xFFu && insn.src[0] < 128u);
    const uint8_t s0 = has_s0 ? static_cast<uint8_t>(insn.src[0] & 0x3Fu) : 0xFFu;
    if (!is_i64 && has_s0 && s0 < 64u && addr_origin_[s0].space == VhAddrSpace::Wls && wls_wg_arr_.valid()) {
        const SpvId boff = (byte_off == 0u)
                               ? addr_origin_[s0].byte_offset_u32
                               : mod_.emit_i_add(t_u32_, addr_origin_[s0].byte_offset_u32, mod_.const_u32(byte_off));
        const SpvId w_idx = mod_.emit_shift_right_logical(t_u32_, boff, mod_.const_u32(2u));
        const SpvId safe_idx = mod_.emit_select(t_u32_, mod_.emit_u_less_than(t_bool_, w_idx, mod_.const_u32(wls_words_)), w_idx, mod_.const_u32(wls_words_ - 1u));
        const SpvId idxs[1] = {safe_idx};
        const SpvId wptr = mod_.emit_access_chain(t_ptr_wg_u32_, wls_wg_arr_, idxs);
        const SpvId wold = emit_atomic_at_ptr(wptr, mod_.const_u32(kSpvScopeWorkgroup),
                                              mod_.const_u32(kSpvMemSemAcqRelWorkgroup),
                                              mod_.const_u32(kSpvMemSemAcquireWorkgroup));
        write_ret_atom(wold);
        return true;
    }

    // Dynamic WLS tagged-pointer check when shader uses WLS across basic blocks
    const bool check_wls_tag = (!is_i64 && scan_.uses_wls && wls_wg_arr_.valid());
    SpvLabelId lbl_wls{0u}, lbl_bda_path{0u}, lbl_outer_merge{0u};
    SpvId wls_old_val{0u};
    if (check_wls_tag) {
        const SpvId tag_bits = mod_.emit_u_convert(
            t_u32_, mod_.emit_shift_right_logical(t_u64_, guest_va, mod_.const_u64(62ULL)));
        const SpvId is_wls = mod_.emit_i_equal(t_bool_, tag_bits, mod_.const_u32(2u));
        lbl_wls = mod_.alloc_label_id();
        lbl_bda_path = mod_.alloc_label_id();
        lbl_outer_merge = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_outer_merge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_wls, lbl_wls.as_id(), lbl_bda_path.as_id());

        mod_.emit_label_id(lbl_wls);
        const SpvId boff = mod_.emit_u_convert(t_u32_, guest_va);
        const SpvId w_idx = mod_.emit_shift_right_logical(t_u32_, boff, mod_.const_u32(2u));
        const SpvId safe_idx = mod_.emit_select(t_u32_, mod_.emit_u_less_than(t_bool_, w_idx, mod_.const_u32(wls_words_)), w_idx, mod_.const_u32(wls_words_ - 1u));
        const SpvId idxs[1] = {safe_idx};
        const SpvId wptr = mod_.emit_access_chain(t_ptr_wg_u32_, wls_wg_arr_, idxs);
        wls_old_val = emit_atomic_at_ptr(wptr, mod_.const_u32(kSpvScopeWorkgroup),
                                         mod_.const_u32(kSpvMemSemAcqRelWorkgroup),
                                         mod_.const_u32(kSpvMemSemAcquireWorkgroup));
        mod_.emit_branch(lbl_outer_merge.as_id());

        mod_.emit_label_id(lbl_bda_path);
    }

    const SpvId host_va = call_bda_translate(guest_va, pc_index * 8u, kFaultAccessRead);
    const SpvId is_mapped = mod_.emit_i_not_equal(t_bool_, host_va, mod_.const_u64(0ULL));

    const SpvLabelId lbl_mapped = mod_.alloc_label_id();
    const SpvLabelId lbl_unmapped = mod_.alloc_label_id();
    const SpvLabelId lbl_merge = mod_.alloc_label_id();

    mod_.emit_selection_merge(lbl_merge.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_mapped, lbl_mapped.as_id(), lbl_unmapped.as_id());

    mod_.emit_label_id(lbl_mapped);
    const SpvId ptr = mod_.emit_convert_u_to_ptr(t_ptr_atom, host_va);
    const SpvId old_val = emit_atomic_at_ptr(ptr, mod_.const_u32(kSpvScopeDevice),
                                             mod_.const_u32(kSpvMemSemAcqRelUniform),
                                             mod_.const_u32(kSpvMemSemAcquireUniform));
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_unmapped);
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_merge);
    SpvId bda_merged{0u};
    if (do_return && ret_reg < 64u) {
        const SpvId zero_atom = is_i64 ? mod_.const_u64(0ULL) : mod_.const_u32(0u);
        const SpvPairIdId phi_ops[2] = {
            {old_val, lbl_mapped.as_id()},
            {zero_atom, lbl_unmapped.as_id()},
        };
        bda_merged = mod_.emit_phi(t_atom, phi_ops);
    }

    if (check_wls_tag) {
        mod_.emit_branch(lbl_outer_merge.as_id());
        mod_.emit_label_id(lbl_outer_merge);
        if (do_return && ret_reg < 64u) {
            const SpvPairIdId outer_phi[2] = {
                {wls_old_val, lbl_wls.as_id()},
                {bda_merged, lbl_merge.as_id()},
            };
            write_ret_atom(mod_.emit_phi(t_atom, outer_phi));
        }
    } else if (do_return && ret_reg < 64u) {
        write_ret_atom(bda_merged);
    }
    return true;
}

bool VhMemLower::lower_barrier(const VhLowerRule &rule) {
    if (rule.op == VH_LOP_BARRIER) {
        if (single_thread_wg_) {
            mod_.emit_memory_barrier(mod_.const_u32(kSpvScopeWorkgroup),
                                     mod_.const_u32(kSpvMemSemAcqRelWorkgroup));
            return true;
        }
        mod_.emit_control_barrier(mod_.const_u32(kSpvScopeWorkgroup),
                                  mod_.const_u32(kSpvScopeWorkgroup),
                                  mod_.const_u32(kSpvMemSemAcqRelWorkgroup));
        return true;
    }
    mod_.emit_memory_barrier(mod_.const_u32(kSpvScopeDevice),
                             mod_.const_u32(kSpvMemSemAcqRelDeviceAll));
    return true;
}


VhMemLower::TexDirLookup VhMemLower::emit_tex_dir_lookup_body(
    SpvId tbl_u32, SpvId idx_u32, SpvId xy_u32, SpvId zw_u32,
    SpvId key_ns_id, SpvId is_attr_b, SpvId has_zw_b) {
    TexDirLookup out{};
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId c0_64 = mod_.const_u64(0ULL);

    const TexDirEntry ent = emit_tex_dir_entry(tbl_u32, idx_u32, 0u, SpvId{0u}, key_ns_id);
    const SpvId plane_va = ent.plane_va;
    const SpvId valid_va = ent.valid_va;
    const SpvId bpp_u32 = ent.bpp;
    const SpvId flags_u32 = ent.flags;
    const SpvId width = ent.width;
    const SpvId height = ent.height;
    const SpvId row_stride = ent.row_stride;
    const SpvId cvt_desc = ent.cvt_desc;

    const SpvId x = mod_.emit_bitwise_and(t_u32_, xy_u32, mod_.const_u32(0xFFFFu));
    const SpvId y = mod_.emit_shift_right_logical(t_u32_, xy_u32, mod_.const_u32(16u));

    const SpvId def_lin_stride = mod_.emit_i_mul(t_u32_, width, bpp_u32);
    const SpvId has_stride = mod_.emit_i_not_equal(t_bool_, row_stride, c0);
    const SpvId lin_stride = mod_.emit_select(t_u32_, has_stride, row_stride, def_lin_stride);
    const SpvId lin_off = mod_.emit_i_add(
        t_u64_,
        mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, y), mod_.emit_u_convert(t_u64_, lin_stride)),
        mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, x), mod_.emit_u_convert(t_u64_, bpp_u32)));

    const SpvId lx = mod_.emit_bitwise_and(t_u32_, x, mod_.const_u32(15u));
    const SpvId ly = mod_.emit_bitwise_and(t_u32_, y, mod_.const_u32(15u));
    const SpvId yx = mod_.emit_bitwise_xor(t_u32_, ly, lx);
    const SpvId b0 = mod_.emit_bitwise_and(t_u32_, ly, c1);
    const SpvId b1 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, c1), c1);
    const SpvId b2 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, ly, mod_.const_u32(2u)), c1);
    const SpvId b3 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, mod_.const_u32(2u)), mod_.const_u32(2u));
    const SpvId b4 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, ly, mod_.const_u32(4u)), mod_.const_u32(2u));
    const SpvId b5 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, mod_.const_u32(4u)), mod_.const_u32(3u));
    const SpvId b6 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, ly, mod_.const_u32(8u)), mod_.const_u32(3u));
    const SpvId b7 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, mod_.const_u32(8u)), mod_.const_u32(4u));
    SpvId u_idx = mod_.emit_bitwise_or(t_u32_, b0, b1);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b2);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b3);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b4);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b5);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b6);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b7);

    const SpvId tile_bytes = mod_.emit_i_mul(t_u32_, mod_.const_u32(256u), bpp_u32);
    const SpvId tiles_w = mod_.emit_shift_right_logical(
        t_u32_, mod_.emit_i_add(t_u32_, width, mod_.const_u32(15u)), mod_.const_u32(4u));
    const SpvId def_t_stride = mod_.emit_i_mul(t_u32_, tiles_w, tile_bytes);
    const SpvId t_stride = mod_.emit_select(t_u32_, has_stride, row_stride, def_t_stride);
    const SpvId ty = mod_.emit_shift_right_logical(t_u32_, y, mod_.const_u32(4u));
    const SpvId tx = mod_.emit_shift_right_logical(t_u32_, x, mod_.const_u32(4u));
    const SpvId u_off = mod_.emit_i_add(
        t_u64_,
        mod_.emit_i_add(
            t_u64_,
            mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, ty), mod_.emit_u_convert(t_u64_, t_stride)),
            mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, tx), mod_.emit_u_convert(t_u64_, tile_bytes))),
        mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, u_idx), mod_.emit_u_convert(t_u64_, bpp_u32)));

    const SpvId tex_dim_u32 = ent.tex_dim;
    const SpvId slice_stride = ent.slice_stride;
    const SpvId max_z = ent.max_z;
    const SpvId is_3d = mod_.emit_i_equal(t_bool_, tex_dim_u32, mod_.const_u32(3u));
    const SpvId z_3d = mod_.emit_bitwise_and(t_u32_, zw_u32, mod_.const_u32(0xFFFFu));
    const SpvId z_arr = mod_.emit_shift_right_logical(t_u32_, zw_u32, mod_.const_u32(16u));
    const SpvId z_base = mod_.emit_select(t_u32_, is_3d, z_3d, z_arr);
    const SpvId is_ms = mod_.emit_logical_and(
        t_bool_, mod_.emit_logical_not(t_bool_, is_3d),
        mod_.emit_i_not_equal(t_bool_, ent.log2_samples, c0));
    const SpvId ms_slice = mod_.emit_i_add(
        t_u32_, mod_.emit_shift_left_logical(t_u32_, z_arr, ent.log2_samples), z_3d);
    const SpvId z_raw = mod_.emit_select(t_u32_, is_ms, ms_slice, z_base);
    const SpvId use_tex_z = mod_.emit_logical_and(t_bool_, mod_.emit_logical_not(t_bool_, is_attr_b), has_zw_b);
    const SpvId z = mod_.emit_select(t_u32_, use_tex_z, z_raw, c0);
    const SpvId slice_off = mod_.emit_i_mul(
        t_u64_, mod_.emit_u_convert(t_u64_, z), mod_.emit_u_convert(t_u64_, slice_stride));

    const SpvId attr_freq = mod_.emit_bitwise_and(t_u32_, width, mod_.const_u32(3u));
    const SpvId is_inst = mod_.emit_i_equal(t_bool_, attr_freq, c1);
    const SpvId div_r = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_shift_right_logical(t_u32_, width, mod_.const_u32(8u)),
        mod_.const_u32(0x1Fu));
    const SpvId div_e = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_shift_right_logical(t_u32_, width, mod_.const_u32(16u)), c1);
    const SpvId div_d = height;
    const SpvId has_d = mod_.emit_i_not_equal(t_bool_, div_d, c0);
    const SpvId prod64 = mod_.emit_i_mul(
        t_u64_, mod_.emit_u_convert(t_u64_, zw_u32), mod_.emit_u_convert(t_u64_, div_d));
    const SpvId hi32 = mod_.emit_u_convert(
        t_u32_, mod_.emit_shift_right_logical(t_u64_, prod64, mod_.const_u64(32ULL)));
    const SpvId inst_mul = mod_.emit_shift_right_logical(t_u32_, hi32, div_r);
    const SpvId use_shr = mod_.emit_logical_and(
        t_bool_, mod_.emit_i_not_equal(t_bool_, div_r, c0), mod_.emit_i_equal(t_bool_, div_e, c0));
    const SpvId inst_shr = mod_.emit_shift_right_logical(t_u32_, zw_u32, div_r);
    const SpvId inst_div = mod_.emit_select(
        t_u32_, has_d, inst_mul, mod_.emit_select(t_u32_, use_shr, inst_shr, zw_u32));
    const SpvId use_inst_div = mod_.emit_logical_and(
        t_bool_, mod_.emit_logical_and(t_bool_, is_attr_b, has_zw_b), is_inst);
    const SpvId attr_elem_idx = mod_.emit_select(t_u32_, use_inst_div, inst_div, xy_u32);
    const SpvId attr_off = mod_.emit_i_mul(
        t_u64_, mod_.emit_u_convert(t_u64_, attr_elem_idx), mod_.emit_u_convert(t_u64_, row_stride));

    const SpvId is_u = mod_.emit_i_not_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, flags_u32, c1), c0);
    const SpvId is_64k = mod_.emit_i_not_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, flags_u32, mod_.const_u32(1u << 21)), c0);
    const SpvId off_64k = emit_interleaved_64k_offset(x, y, width, row_stride, bpp_u32);
    const SpvId tex_2d_off = mod_.emit_select(t_u64_, is_64k, off_64k, mod_.emit_select(t_u64_, is_u, u_off, lin_off));
    const SpvId tex_off = mod_.emit_select(t_u64_, is_attr_b, attr_off, mod_.emit_i_add(t_u64_, slice_off, tex_2d_off));

    const SpvId in_x = mod_.emit_u_less_than(t_bool_, x, width);
    const SpvId in_y = mod_.emit_u_less_than(t_bool_, y, height);
    const SpvId in_z = mod_.emit_u_less_than(t_bool_, z, max_z);
    const SpvId in_xy = mod_.emit_logical_and(t_bool_, in_x, in_y);
    const SpvId in_xyz = mod_.emit_logical_and(t_bool_, in_xy, in_z);
    const SpvId is_synth_b = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u32_, flags_u32, mod_.const_u32(1u << 22)), c0);
    const SpvId in_bounds = mod_.emit_select(t_bool_, is_attr_b, valid_va, mod_.emit_logical_and(t_bool_, valid_va, in_xyz));
    const SpvId raw_va = mod_.emit_i_add(t_u64_, plane_va, tex_off);
    const SpvId synth_idx_u64 = mod_.emit_i_add(
        t_u64_, mod_.emit_u_convert(t_u64_, mod_.emit_u_convert(t_u32_, plane_va)), attr_off);
    const SpvId final_va = mod_.emit_select(
        t_u64_, is_synth_b, synth_idx_u64, mod_.emit_select(t_u64_, in_bounds, raw_va, c0_64));
    const SpvId keep_meta = mod_.emit_logical_or(t_bool_, valid_va, is_synth_b);

    out.guest_va = final_va;
    out.cvt_desc = mod_.emit_select(t_u32_, keep_meta, cvt_desc, c0);
    out.bpp = mod_.emit_select(t_u32_, keep_meta, bpp_u32, c0);
    out.flags = mod_.emit_select(t_u32_, keep_meta, flags_u32, c0);
    return out;
}

VhMemLower::TexDirLookup VhMemLower::emit_tex_dir_lookup(SpvId tbl_u32, SpvId idx_u32, SpvId xy_u32, SpvId zw_u32, bool is_attr, bool is_tex_single, SpvId u_bits, SpvId v_bits, bool z_is_direct, bool z_is_norm_f32, bool z_is_array_f32) {
    TexDirLookup out{};
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId c0_64 = mod_.const_u64(0ULL);
    if (!bda_table_buf_.valid()) {
        out.guest_va = c0_64;
        out.cvt_desc = c0;
        out.bpp = mod_.const_u32(4u);
        out.flags = c0;
        return out;
    }

    const uint32_t key_ns = (is_attr && !is_compute_stage_)
                                ? ((srt_dir_offset_ == kVarySrtDirOffset) ? 0x80000000u : 0x40000000u)
                                : 0u;
    if (fn_tex_dir_lookup_.valid() && !is_tex_single && !z_is_direct && !z_is_norm_f32 && !z_is_array_f32) {
        const uint32_t flags_in = (is_attr ? 1u : 0u) | (zw_u32.valid() ? 2u : 0u);
        const SpvId call_args[6] = {
            tbl_u32, idx_u32, xy_u32, zw_u32.valid() ? zw_u32 : c0,
            mod_.const_u32(key_ns), mod_.const_u32(flags_in),
        };
        const SpvId ret = mod_.emit_function_call(t_tex_dir_lookup_ret_, fn_tex_dir_lookup_, call_args);
        const uint32_t i0[1] = {0u}, i1[1] = {1u}, i2[1] = {2u}, i3[1] = {3u};
        out.guest_va = mod_.emit_composite_extract(t_u64_, ret, i0);
        out.cvt_desc = mod_.emit_composite_extract(t_u32_, ret, i1);
        out.bpp = mod_.emit_composite_extract(t_u32_, ret, i2);
        out.flags = mod_.emit_composite_extract(t_u32_, ret, i3);
        return out;
    }
    const TexDirEntry ent = emit_tex_dir_entry(tbl_u32, idx_u32, key_ns);
    const SpvId plane_va = ent.plane_va;
    const SpvId valid_va = ent.valid_va;
    const SpvId bpp_u32 = ent.bpp;
    const SpvId flags_u32 = ent.flags;
    const SpvId width = ent.width;
    const SpvId height = ent.height;
    const SpvId row_stride = ent.row_stride;
    const SpvId cvt_desc = ent.cvt_desc;

    SpvId x = mod_.emit_bitwise_and(t_u32_, xy_u32, mod_.const_u32(0xFFFFu));
    SpvId y = mod_.emit_shift_right_logical(t_u32_, xy_u32, mod_.const_u32(16u));
    if (is_tex_single && u_bits.valid() && v_bits.valid()) {
        const SpvTypeId t_f32 = mod_.type_float(32u);
        const SpvTypeId t_s32 = mod_.type_int(32u, true);
        const SpvId uf = mod_.emit_bitcast(t_f32, u_bits);
        const SpvId vf = mod_.emit_bitcast(t_f32, v_bits);
        const SpvId wf = mod_.emit_convert_u_to_f(t_f32, width);
        const SpvId hf = mod_.emit_convert_u_to_f(t_f32, height);
        const SpvId u_scaled[1] = {mod_.emit_f_mul(t_f32, uf, wf)};
        const SpvId v_scaled[1] = {mod_.emit_f_mul(t_f32, vf, hf)};
        const SpvId xs = mod_.emit_convert_f_to_s(t_s32, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, u_scaled));
        const SpvId ys = mod_.emit_convert_f_to_s(t_s32, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, v_scaled));
        const SpvId one_s = mod_.emit_bitcast(t_s32, c1);
        const SpvId zero_s = mod_.emit_bitcast(t_s32, c0);
        const SpvId w_m1 = mod_.emit_i_sub(t_s32, mod_.emit_bitcast(t_s32, width), one_s);
        const SpvId h_m1 = mod_.emit_i_sub(t_s32, mod_.emit_bitcast(t_s32, height), one_s);
        const SpvId w_max_ops[2] = {w_m1, zero_s};
        const SpvId h_max_ops[2] = {h_m1, zero_s};
        const SpvId x_clamp_ops[3] = {xs, zero_s, mod_.emit_glsl_ext(t_s32, spv::GLSLstd450::SMax, w_max_ops)};
        const SpvId y_clamp_ops[3] = {ys, zero_s, mod_.emit_glsl_ext(t_s32, spv::GLSLstd450::SMax, h_max_ops)};
        const SpvId xc = mod_.emit_glsl_ext(t_s32, spv::GLSLstd450::SClamp, x_clamp_ops);
        const SpvId yc = mod_.emit_glsl_ext(t_s32, spv::GLSLstd450::SClamp, y_clamp_ops);
        x = mod_.emit_bitcast(t_u32_, xc);
        y = mod_.emit_bitcast(t_u32_, yc);
    }

    // Linear offset: y * (row_stride ? row_stride : width * bpp) + x * bpp
    const SpvId def_lin_stride = mod_.emit_i_mul(t_u32_, width, bpp_u32);
    const SpvId has_stride = mod_.emit_i_not_equal(t_bool_, row_stride, c0);
    const SpvId lin_stride = mod_.emit_select(t_u32_, has_stride, row_stride, def_lin_stride);
    const SpvId lin_off = mod_.emit_i_add(
        t_u64_,
        mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, y), mod_.emit_u_convert(t_u64_, lin_stride)),
        mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, x), mod_.emit_u_convert(t_u64_, bpp_u32)));

    // 16x16 U-interleaved Morton offset matching nterp_tex_fmt.cpp
    const SpvId lx = mod_.emit_bitwise_and(t_u32_, x, mod_.const_u32(15u));
    const SpvId ly = mod_.emit_bitwise_and(t_u32_, y, mod_.const_u32(15u));
    const SpvId yx = mod_.emit_bitwise_xor(t_u32_, ly, lx);
    const SpvId b0 = mod_.emit_bitwise_and(t_u32_, ly, c1);
    const SpvId b1 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, c1), c1);
    const SpvId b2 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, ly, mod_.const_u32(2u)), c1);
    const SpvId b3 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, mod_.const_u32(2u)), mod_.const_u32(2u));
    const SpvId b4 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, ly, mod_.const_u32(4u)), mod_.const_u32(2u));
    const SpvId b5 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, mod_.const_u32(4u)), mod_.const_u32(3u));
    const SpvId b6 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, ly, mod_.const_u32(8u)), mod_.const_u32(3u));
    const SpvId b7 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, mod_.const_u32(8u)), mod_.const_u32(4u));
    SpvId u_idx = mod_.emit_bitwise_or(t_u32_, b0, b1);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b2);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b3);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b4);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b5);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b6);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b7);

    const SpvId tile_bytes = mod_.emit_i_mul(t_u32_, mod_.const_u32(256u), bpp_u32);
    const SpvId tiles_w = mod_.emit_shift_right_logical(
        t_u32_, mod_.emit_i_add(t_u32_, width, mod_.const_u32(15u)), mod_.const_u32(4u));
    const SpvId def_t_stride = mod_.emit_i_mul(t_u32_, tiles_w, tile_bytes);
    const SpvId t_stride = mod_.emit_select(t_u32_, has_stride, row_stride, def_t_stride);
    const SpvId ty = mod_.emit_shift_right_logical(t_u32_, y, mod_.const_u32(4u));
    const SpvId tx = mod_.emit_shift_right_logical(t_u32_, x, mod_.const_u32(4u));
    const SpvId u_off = mod_.emit_i_add(
        t_u64_,
        mod_.emit_i_add(
            t_u64_,
            mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, ty), mod_.emit_u_convert(t_u64_, t_stride)),
            mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, tx), mod_.emit_u_convert(t_u64_, tile_bytes))),
        mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, u_idx), mod_.emit_u_convert(t_u64_, bpp_u32)));

    const SpvId tex_dim_u32 = ent.tex_dim;
    const SpvId slice_stride = ent.slice_stride;
    const SpvId max_z = ent.max_z;
    SpvId z = c0;
    if (!is_attr && zw_u32.valid()) {
        if (z_is_norm_f32 || z_is_array_f32) {
            const SpvTypeId t_f32 = mod_.type_float(32u);
            const SpvTypeId t_s32 = mod_.type_int(32u, true);
            const SpvId wf = mod_.emit_bitcast(t_f32, zw_u32);
            const SpvId z_pre = z_is_norm_f32
                                    ? mod_.emit_f_mul(t_f32, wf, mod_.emit_convert_u_to_f(t_f32, max_z))
                                    : mod_.emit_f_add(t_f32, wf, mod_.const_f32(0.5f));
            const SpvId z_arg[1] = {z_pre};
            const SpvId zs = mod_.emit_convert_f_to_s(t_s32, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, z_arg));
            const SpvId one_s = mod_.emit_bitcast(t_s32, c1);
            const SpvId zero_s = mod_.emit_bitcast(t_s32, c0);
            const SpvId d_m1 = mod_.emit_i_sub(t_s32, mod_.emit_bitcast(t_s32, max_z), one_s);
            const SpvId d_max_ops[2] = {d_m1, zero_s};
            const SpvId z_clamp_ops[3] = {zs, zero_s, mod_.emit_glsl_ext(t_s32, spv::GLSLstd450::SMax, d_max_ops)};
            z = mod_.emit_bitcast(t_u32_, mod_.emit_glsl_ext(t_s32, spv::GLSLstd450::SClamp, z_clamp_ops));
        } else if (z_is_direct) {
            z = zw_u32;
        } else {
            const SpvId is_3d = mod_.emit_i_equal(t_bool_, tex_dim_u32, mod_.const_u32(3u));
            const SpvId z_3d = mod_.emit_bitwise_and(t_u32_, zw_u32, mod_.const_u32(0xFFFFu));
            const SpvId z_arr = mod_.emit_shift_right_logical(t_u32_, zw_u32, mod_.const_u32(16u));
            const SpvId z_base = mod_.emit_select(t_u32_, is_3d, z_3d, z_arr);
            const SpvId is_ms = mod_.emit_logical_and(
                t_bool_, mod_.emit_logical_not(t_bool_, is_3d),
                mod_.emit_i_not_equal(t_bool_, ent.log2_samples, c0));
            const SpvId ms_slice = mod_.emit_i_add(
                t_u32_, mod_.emit_shift_left_logical(t_u32_, z_arr, ent.log2_samples), z_3d);
            z = mod_.emit_select(t_u32_, is_ms, ms_slice, z_base);
        }
    }
    const SpvId slice_off = mod_.emit_i_mul(
        t_u64_, mod_.emit_u_convert(t_u64_, z), mod_.emit_u_convert(t_u64_, slice_stride));

    SpvId attr_elem_idx = xy_u32;
    if (is_attr && zw_u32.valid()) {
        const SpvId attr_freq = mod_.emit_bitwise_and(t_u32_, width, mod_.const_u32(3u));
        const SpvId is_inst = mod_.emit_i_equal(t_bool_, attr_freq, c1);
        const SpvId div_r = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, width, mod_.const_u32(8u)),
            mod_.const_u32(0x1Fu));
        const SpvId div_e = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, width, mod_.const_u32(16u)), c1);
        const SpvId div_d = height;
        const SpvId has_d = mod_.emit_i_not_equal(t_bool_, div_d, c0);
        const SpvId prod64 = mod_.emit_i_mul(
            t_u64_, mod_.emit_u_convert(t_u64_, zw_u32), mod_.emit_u_convert(t_u64_, div_d));
        const SpvId hi32 = mod_.emit_u_convert(
            t_u32_, mod_.emit_shift_right_logical(t_u64_, prod64, mod_.const_u64(32ULL)));
        const SpvId inst_mul = mod_.emit_shift_right_logical(t_u32_, hi32, div_r);
        const SpvId use_shr = mod_.emit_logical_and(
            t_bool_, mod_.emit_i_not_equal(t_bool_, div_r, c0), mod_.emit_i_equal(t_bool_, div_e, c0));
        const SpvId inst_shr = mod_.emit_shift_right_logical(t_u32_, zw_u32, div_r);
        const SpvId inst_div = mod_.emit_select(
            t_u32_, has_d, inst_mul, mod_.emit_select(t_u32_, use_shr, inst_shr, zw_u32));
        attr_elem_idx = mod_.emit_select(t_u32_, is_inst, inst_div, xy_u32);
    }
    const SpvId attr_off = mod_.emit_i_mul(
        t_u64_, mod_.emit_u_convert(t_u64_, attr_elem_idx), mod_.emit_u_convert(t_u64_, row_stride));
    const SpvId is_u = mod_.emit_i_not_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, flags_u32, c1), c0);
    const SpvId is_64k = mod_.emit_i_not_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, flags_u32, mod_.const_u32(1u << 21)), c0);
    const SpvId off_64k = emit_interleaved_64k_offset(x, y, width, row_stride, bpp_u32);
    const SpvId tex_2d_off = mod_.emit_select(t_u64_, is_64k, off_64k, mod_.emit_select(t_u64_, is_u, u_off, lin_off));
    const SpvId tex_off = is_attr ? attr_off : mod_.emit_i_add(t_u64_, slice_off, tex_2d_off);
    const SpvId in_x = mod_.emit_u_less_than(t_bool_, x, width);
    const SpvId in_y = mod_.emit_u_less_than(t_bool_, y, height);
    const SpvId in_z = mod_.emit_u_less_than(t_bool_, z, max_z);
    const SpvId in_xy = mod_.emit_logical_and(t_bool_, in_x, in_y);
    const SpvId in_xyz = mod_.emit_logical_and(t_bool_, in_xy, in_z);
    const SpvId is_synth_b = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u32_, flags_u32, mod_.const_u32(1u << 22)), c0);
    const SpvId in_bounds = is_attr ? valid_va : mod_.emit_logical_and(t_bool_, valid_va, in_xyz);
    const SpvId raw_va = mod_.emit_i_add(t_u64_, plane_va, tex_off);
    const SpvId synth_idx_u64 = mod_.emit_i_add(
        t_u64_, mod_.emit_u_convert(t_u64_, mod_.emit_u_convert(t_u32_, plane_va)), attr_off);
    const SpvId final_va = mod_.emit_select(
        t_u64_, is_synth_b, synth_idx_u64, mod_.emit_select(t_u64_, in_bounds, raw_va, c0_64));
    const SpvId keep_meta = mod_.emit_logical_or(t_bool_, valid_va, is_synth_b);

    out.guest_va = final_va;
    out.cvt_desc = mod_.emit_select(t_u32_, keep_meta, cvt_desc, c0);
    out.bpp = mod_.emit_select(t_u32_, keep_meta, bpp_u32, c0);
    out.flags = mod_.emit_select(t_u32_, keep_meta, flags_u32, c0);
    return out;
}

bool VhMemLower::lower_lea_tex_bda(VhLowerCtx &ctx, const VhInsn &insn, bool is_imm, bool is_attr) {
    const uint8_t sr = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const SpvId xy = (insn.num_srcs >= 1u && insn.src[0] != 0xFFu)
                         ? ctx.decode_src32(insn.src[0], insn.fau_page)
                         : mod_.const_u32(0u);
    SpvId tbl_u32{0u};
    SpvId idx_u32{0u};
    if (is_imm) {
        uint32_t tbl = static_cast<uint32_t>((insn.raw >> 16) & 0xFu);
        if ((tbl & 12u) == 12u) tbl |= 60u;
        const uint32_t idx = static_cast<uint32_t>((insn.raw >> 20) & 0xFu);
        tbl_u32 = mod_.const_u32(tbl);
        idx_u32 = mod_.const_u32(idx);
    } else {
        const SpvId pkt = (insn.num_srcs >= 3u && insn.src[2] != 0xFFu)
                              ? ctx.decode_src32(insn.src[2], insn.fau_page)
                              : mod_.const_u32(0u);
        tbl_u32 = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, pkt, mod_.const_u32(24u)), mod_.const_u32(0x3Fu));
        idx_u32 = mod_.emit_bitwise_and(t_u32_, pkt, mod_.const_u32(0x00FFFFFFu));
    }

    const SpvId zw = (insn.num_srcs >= 2u && insn.src[1] != 0xFFu)
                         ? ctx.decode_src32(insn.src[1], insn.fau_page)
                         : mod_.const_u32(0u);
    const TexDirLookup lk = emit_tex_dir_lookup(tbl_u32, idx_u32, xy, zw, is_attr);
    const SpvId lo = mod_.emit_u_convert(t_u32_, lk.guest_va);
    const SpvId hi = mod_.emit_u_convert(
        t_u32_, mod_.emit_shift_right_logical(t_u64_, lk.guest_va, mod_.const_u64(32ULL)));
    if (sr + 2u < 64u) {
        ctx.regs().write_gpr32(sr, lo);
        ctx.regs().write_gpr32(static_cast<uint8_t>(sr + 1u), hi);
        ctx.regs().write_gpr32(static_cast<uint8_t>(sr + 2u), lk.cvt_desc);
        invalidate_reg(sr);
        invalidate_reg(static_cast<uint8_t>(sr + 1u));
        invalidate_reg(static_cast<uint8_t>(sr + 2u));
    }
    return !mod_.oom();
}

std::array<SpvId, 4> VhMemLower::emit_unpack_ld_tex_bda_body(
    const SpvId words[4], SpvId flags, SpvId bpp, SpvId fill_attr_w_b) {
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId unpack_mode = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_shift_right_logical(t_u32_, flags, mod_.const_u32(2u)),
        mod_.const_u32(0xFu));
    const SpvId is_unorm8  = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(1u));
    const SpvId is_uint8   = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(2u));
    const SpvId is_uint16  = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(3u));
    const SpvId is_fp16    = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(4u));
    const SpvId is_snorm8  = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(5u));
    const SpvId is_unorm16 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(6u));
    const SpvId is_snorm16 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(7u));
    const SpvId is_sint8       = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(8u));
    const SpvId is_sint16      = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(9u));
    const SpvId is_r11g11b10   = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(10u));
    const SpvId is_a2b10_unorm = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(11u));
    const SpvId is_a2b10_uint  = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(12u));
    const SpvId is_rgb9e5      = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(13u));
    const SpvId is_r5g6b5      = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(14u));
    const SpvId is_r4g4b4a4    = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(15u));
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_s32 = mod_.type_int(32u, true);
    const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);
    const SpvId inv255 = mod_.const_f32(1.0f / 255.0f);
    const SpvId inv127 = mod_.const_f32(1.0f / 127.0f);
    const SpvId inv65535 = mod_.const_f32(1.0f / 65535.0f);
    const SpvId inv32767 = mod_.const_f32(1.0f / 32767.0f);
    const SpvId neg1_f = mod_.const_f32(-1.0f);
    const SpvId one_f_bits = mod_.const_u32(0x3F800000u);
    const SpvId fp16_lo = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                             std::array<SpvId, 1>{words[0]});
    const SpvId fp16_hi = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                             std::array<SpvId, 1>{words[1]});

    /* Packed float/unorm/uint formats (unpack_mode 10..15), matching emit_unpack_channels_bda. */
    auto unpack_r11 = [&](SpvId shift, uint32_t mask, uint32_t lshift) -> SpvId {
        const SpvId raw16 = mod_.emit_shift_left_logical(
            t_u32_,
            mod_.emit_bitwise_and(
                t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], shift), mod_.const_u32(mask)),
            mod_.const_u32(lshift));
        const SpvId v2 = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                            std::array<SpvId, 1>{raw16});
        const uint32_t e0[1] = {0u};
        return mod_.emit_bitcast(t_u32_, mod_.emit_composite_extract(t_f32, v2, e0));
    };
    const SpvId r11_vals[4] = {
        unpack_r11(c0, 0x7FFu, 4u),
        unpack_r11(mod_.const_u32(11u), 0x7FFu, 4u),
        unpack_r11(mod_.const_u32(22u), 0x3FFu, 5u),
        one_f_bits,
    };

    const SpvId a2_0 = mod_.emit_bitwise_and(t_u32_, words[0], mod_.const_u32(0x3FFu));
    const SpvId a2_1 = mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(10u)), mod_.const_u32(0x3FFu));
    const SpvId a2_2 = mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(20u)), mod_.const_u32(0x3FFu));
    const SpvId a2_3 = mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(30u)), mod_.const_u32(0x3u));
    const SpvId a2_uint[4] = {a2_0, a2_1, a2_2, a2_3};
    const SpvId a2_unorm[4] = {
        mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, a2_0), mod_.const_f32(1.0f / 1023.0f))),
        mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, a2_1), mod_.const_f32(1.0f / 1023.0f))),
        mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, a2_2), mod_.const_f32(1.0f / 1023.0f))),
        mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, a2_3), mod_.const_f32(1.0f / 3.0f))),
    };

    const SpvId e5_exp = mod_.emit_i_sub(
        t_s32,
        mod_.emit_bitcast(t_s32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(27u)), mod_.const_u32(0x1Fu))),
        mod_.const_i32(24));
    const SpvId e5_scale = mod_.emit_glsl_ext(
        t_f32, spv::GLSLstd450::Ldexp, std::array<SpvId, 2>{mod_.const_f32(1.0f), e5_exp});
    auto e5_ch = [&](uint32_t shift) -> SpvId {
        const SpvId m = mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(shift)), mod_.const_u32(0x1FFu));
        return mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, m), e5_scale));
    };
    const SpvId e5_vals[4] = {e5_ch(0u), e5_ch(9u), e5_ch(18u), one_f_bits};

    const SpvId r565_vals[4] = {
        mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, words[0], mod_.const_u32(0x1Fu))), mod_.const_f32(1.0f / 31.0f))),
        mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(5u)), mod_.const_u32(0x3Fu))), mod_.const_f32(1.0f / 63.0f))),
        mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(11u)), mod_.const_u32(0x1Fu))), mod_.const_f32(1.0f / 31.0f))),
        one_f_bits,
    };
    const SpvId r4444_vals[4] = {
        mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, words[0], mod_.const_u32(0xFu))), mod_.const_f32(1.0f / 15.0f))),
        mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(4u)), mod_.const_u32(0xFu))), mod_.const_f32(1.0f / 15.0f))),
        mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(8u)), mod_.const_u32(0xFu))), mod_.const_f32(1.0f / 15.0f))),
        mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(12u)), mod_.const_u32(0xFu))), mod_.const_f32(1.0f / 15.0f))),
    };

    std::array<SpvId, 4> unpacked = {words[0], words[1], words[2], words[3]};
    for (uint32_t c = 0u; c < 4u; ++c) {
        const SpvId byte_c = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(c * 8u)),
            mod_.const_u32(0xFFu));
        SpvId unorm_bits = mod_.emit_bitcast(
            t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, byte_c), inv255));
        if (c == 3u) {
            const SpvId no_alpha = mod_.emit_u_less_than(t_bool_, bpp, mod_.const_u32(4u));
            unorm_bits = mod_.emit_select(t_u32_, no_alpha, one_f_bits, unorm_bits);
        }
        const SpvId s8_s32 = mod_.emit_shift_right_arithmetic(
            t_s32, mod_.emit_shift_left_logical(t_s32, mod_.emit_bitcast(t_s32, byte_c), mod_.const_u32(24u)),
            mod_.const_u32(24u));
        const SpvId s8_u32 = mod_.emit_bitcast(t_u32_, s8_s32);
        const SpvId sn8_raw = mod_.emit_f_mul(t_f32, mod_.emit_convert_s_to_f(t_f32, s8_s32), inv127);
        const SpvId sn8_ops[2] = {sn8_raw, neg1_f};
        const SpvId snorm8_bits = mod_.emit_bitcast(
            t_u32_, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::FMax, sn8_ops));

        const SpvId src_w16 = (c < 2u) ? words[0] : words[1];
        const SpvId u16_c = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, src_w16, mod_.const_u32((c & 1u) * 16u)),
            mod_.const_u32(0xFFFFu));
        const SpvId s16_s32 = mod_.emit_shift_right_arithmetic(
            t_s32, mod_.emit_shift_left_logical(t_s32, mod_.emit_bitcast(t_s32, u16_c), mod_.const_u32(16u)),
            mod_.const_u32(16u));
        const SpvId s16_u32 = mod_.emit_bitcast(t_u32_, s16_s32);
        const SpvId unorm16_bits = mod_.emit_bitcast(
            t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, u16_c), inv65535));
        const SpvId sn16_raw = mod_.emit_f_mul(t_f32, mod_.emit_convert_s_to_f(t_f32, s16_s32), inv32767);
        const SpvId sn16_ops[2] = {sn16_raw, neg1_f};
        const SpvId snorm16_bits = mod_.emit_bitcast(
            t_u32_, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::FMax, sn16_ops));

        const uint32_t hc[1] = {c & 1u};
        const SpvId fp16_bits = mod_.emit_bitcast(
            t_u32_, mod_.emit_composite_extract(t_f32, (c < 2u) ? fp16_lo : fp16_hi, hc));

        SpvId v = words[c];
        v = mod_.emit_select(t_u32_, is_unorm8, unorm_bits, v);
        v = mod_.emit_select(t_u32_, is_uint8, byte_c, v);
        v = mod_.emit_select(t_u32_, is_uint16, u16_c, v);
        v = mod_.emit_select(t_u32_, is_fp16, fp16_bits, v);
        v = mod_.emit_select(t_u32_, is_snorm8, snorm8_bits, v);
        v = mod_.emit_select(t_u32_, is_unorm16, unorm16_bits, v);
        v = mod_.emit_select(t_u32_, is_snorm16, snorm16_bits, v);
        v = mod_.emit_select(t_u32_, is_sint8, s8_u32, v);
        v = mod_.emit_select(t_u32_, is_sint16, s16_u32, v);
        v = mod_.emit_select(t_u32_, is_r11g11b10, r11_vals[c], v);
        v = mod_.emit_select(t_u32_, is_a2b10_unorm, a2_unorm[c], v);
        v = mod_.emit_select(t_u32_, is_a2b10_uint, a2_uint[c], v);
        v = mod_.emit_select(t_u32_, is_rgb9e5, e5_vals[c], v);
        v = mod_.emit_select(t_u32_, is_r5g6b5, r565_vals[c], v);
        v = mod_.emit_select(t_u32_, is_r4g4b4a4, r4444_vals[c], v);
        unpacked[c] = v;
    }
    const SpvId is_int = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u32_, flags, mod_.const_u32(0x40u)), c0);
    const SpvId const1 = mod_.emit_select(t_u32_, is_int, mod_.const_u32(1u), one_f_bits);
    const SpvId is_8b = mod_.emit_logical_or(
        t_bool_, mod_.emit_logical_or(t_bool_, is_unorm8, is_uint8),
        mod_.emit_logical_or(t_bool_, is_snorm8, is_sint8));
    const SpvId is_16b = mod_.emit_logical_or(
        t_bool_, mod_.emit_logical_or(t_bool_, is_uint16, is_fp16),
        mod_.emit_logical_or(t_bool_, is_unorm16,
                             mod_.emit_logical_or(t_bool_, is_snorm16, is_sint16)));
    const SpvId is_packed32 = mod_.emit_logical_or(
        t_bool_, mod_.emit_logical_or(t_bool_, is_r11g11b10, is_a2b10_unorm),
        mod_.emit_logical_or(t_bool_, is_a2b10_uint, is_rgb9e5));
    const SpvId is_packed16 = mod_.emit_logical_or(t_bool_, is_r5g6b5, is_r4g4b4a4);
    SpvId w_req_bpp = mod_.const_u32(16u);
    w_req_bpp = mod_.emit_select(t_u32_, is_16b, mod_.const_u32(8u), w_req_bpp);
    w_req_bpp = mod_.emit_select(t_u32_, mod_.emit_logical_or(t_bool_, is_8b, is_packed32),
                                 mod_.const_u32(4u), w_req_bpp);
    w_req_bpp = mod_.emit_select(t_u32_, is_packed16, mod_.const_u32(2u), w_req_bpp);
    const SpvId missing_w = mod_.emit_logical_and(
        t_bool_, fill_attr_w_b, mod_.emit_u_less_than(t_bool_, bpp, w_req_bpp));
    unpacked[3] = mod_.emit_select(t_u32_, missing_w, const1, unpacked[3]);
    return unpacked;
}

bool VhMemLower::lower_ld_tex_bda(VhLowerCtx &ctx, const VhInsn &insn, bool is_imm, uint32_t pc_index, bool is_attr) {
    const uint8_t sr = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
    const uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
    const uint32_t max_regs = std::min<uint32_t>(
        (reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u) ? ((vecsize + 1u) / 2u) : vecsize, 4u);

    const SpvId xy = (insn.num_srcs >= 1u && insn.src[0] != 0xFFu)
                         ? ctx.decode_src32(insn.src[0], insn.fau_page)
                         : mod_.const_u32(0u);
    SpvId tbl_u32{0u};
    SpvId idx_u32{0u};
    if (is_imm) {
        uint32_t tbl = static_cast<uint32_t>((insn.raw >> 16) & 0xFu);
        if ((tbl & 12u) == 12u) tbl |= 60u;
        const uint32_t idx = static_cast<uint32_t>((insn.raw >> 20) & 0xFu);
        tbl_u32 = mod_.const_u32(tbl);
        idx_u32 = mod_.const_u32(idx);
    } else {
        const SpvId pkt = (insn.num_srcs >= 3u && insn.src[2] != 0xFFu)
                              ? ctx.decode_src32(insn.src[2], insn.fau_page)
                              : mod_.const_u32(0u);
        tbl_u32 = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, pkt, mod_.const_u32(24u)), mod_.const_u32(0x3Fu));
        idx_u32 = mod_.emit_bitwise_and(t_u32_, pkt, mod_.const_u32(0x00FFFFFFu));
    }

    const SpvId zw = (insn.num_srcs >= 2u && insn.src[1] != 0xFFu)
                         ? ctx.decode_src32(insn.src[1], insn.fau_page)
                         : mod_.const_u32(0u);
    const TexDirLookup lk = emit_tex_dir_lookup(tbl_u32, idx_u32, xy, zw, is_attr);
    const SpvId c0 = mod_.const_u32(0u);
    if (is_attr) {
        const SpvId is_synth = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u32_, lk.flags, mod_.const_u32(1u << 22)), c0);
        const SpvLabelId lbl_synth = mod_.alloc_label_id();
        const SpvLabelId lbl_nosynth = mod_.alloc_label_id();
        const SpvLabelId lbl_synth_merge = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_synth_merge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_synth, lbl_synth.as_id(), lbl_nosynth.as_id());

        mod_.emit_label_id(lbl_synth);
        const SpvId synth_val = mod_.emit_u_convert(t_u32_, lk.guest_va);
        mod_.emit_branch(lbl_synth_merge.as_id());

        mod_.emit_label_id(lbl_nosynth);
        const SpvId host_va = call_bda_translate(lk.guest_va, pc_index * 8u, kFaultAccessRead);
        const SpvId is_mapped = mod_.emit_i_not_equal(t_bool_, host_va, mod_.const_u64(0ULL));

        const SpvLabelId lbl_mapped = mod_.alloc_label_id();
        const SpvLabelId lbl_unmapped = mod_.alloc_label_id();
        const SpvLabelId lbl_merge = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_merge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_mapped, lbl_mapped.as_id(), lbl_unmapped.as_id());

        mod_.emit_label_id(lbl_mapped);
        SpvId words[4] = {c0, c0, c0, c0};
        const uint32_t align4[1] = {4u};

        const SpvId aligned_va0 = mod_.emit_bitwise_and(t_u64_, host_va, mod_.const_u64(~3ULL));
        const SpvId sub_byte0 = mod_.emit_u_convert(
            t_u32_, mod_.emit_bitwise_and(t_u64_, host_va, mod_.const_u64(3ULL)));
        const SpvId sh0 = mod_.emit_shift_left_logical(t_u32_, sub_byte0, mod_.const_u32(3u));
        const SpvId raw_w0 = mod_.emit_shift_right_logical(
            t_u32_,
            mod_.emit_load(t_u32_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, aligned_va0),
                           spv::MemoryAccessMask::Aligned, align4),
            sh0);
        const SpvId is_b1 = mod_.emit_i_equal(t_bool_, lk.bpp, mod_.const_u32(1u));
        const SpvId is_b2 = mod_.emit_i_equal(t_bool_, lk.bpp, mod_.const_u32(2u));
        const SpvId is_b3 = mod_.emit_i_equal(t_bool_, lk.bpp, mod_.const_u32(3u));
        SpvId w0 = mod_.emit_select(t_u32_, is_b1, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFu)), raw_w0);
        w0 = mod_.emit_select(t_u32_, is_b2, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFFFu)), w0);
        w0 = mod_.emit_select(t_u32_, is_b3, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFFFFFu)), w0);
        words[0] = w0;

        SpvLabelId lbl_mapped_end = lbl_mapped;
        for (uint32_t r = 1u; r < max_regs; ++r) {
            const SpvId need_r = mod_.emit_u_greater_than(t_bool_, lk.bpp, mod_.const_u32(r * 4u));
            const SpvLabelId lr_do = mod_.alloc_label_id();
            const SpvLabelId lr_skip = mod_.alloc_label_id();
            const SpvLabelId lr_m = mod_.alloc_label_id();
            mod_.emit_selection_merge(lr_m.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(need_r, lr_do.as_id(), lr_skip.as_id());

            mod_.emit_label_id(lr_do);
            const SpvId va_r = mod_.emit_i_add(t_u64_, host_va, mod_.const_u64(r * 4ULL));
            const SpvId aligned_var = mod_.emit_bitwise_and(t_u64_, va_r, mod_.const_u64(~3ULL));
            const SpvId sub_byter = mod_.emit_u_convert(
                t_u32_, mod_.emit_bitwise_and(t_u64_, va_r, mod_.const_u64(3ULL)));
            const SpvId shr = mod_.emit_shift_left_logical(t_u32_, sub_byter, mod_.const_u32(3u));
            const SpvId lo_w = mod_.emit_shift_right_logical(
                t_u32_,
                mod_.emit_load(t_u32_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, aligned_var),
                               spv::MemoryAccessMask::Aligned, align4),
                shr);
            const SpvId need_hi = mod_.emit_i_not_equal(t_bool_, sub_byter, c0);
            const SpvLabelId lrd_hi = mod_.alloc_label_id();
            const SpvLabelId lrd_skip = mod_.alloc_label_id();
            const SpvLabelId lrd_m = mod_.alloc_label_id();
            mod_.emit_selection_merge(lrd_m.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(need_hi, lrd_hi.as_id(), lrd_skip.as_id());

            mod_.emit_label_id(lrd_hi);
            const SpvId hi_va = mod_.emit_i_add(t_u64_, aligned_var, mod_.const_u64(4ULL));
            const SpvId hi_raw = mod_.emit_load(
                t_u32_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, hi_va),
                spv::MemoryAccessMask::Aligned, align4);
            const SpvId hi_sh = mod_.emit_i_sub(t_u32_, mod_.const_u32(32u), shr);
            const SpvId hi_merged = mod_.emit_bitwise_or(
                t_u32_, lo_w, mod_.emit_shift_left_logical(t_u32_, hi_raw, hi_sh));
            mod_.emit_branch(lrd_m.as_id());

            mod_.emit_label_id(lrd_skip);
            mod_.emit_branch(lrd_m.as_id());

            mod_.emit_label_id(lrd_m);
            const SpvPairIdId rw_ops[2] = {{hi_merged, lrd_hi.as_id()}, {lo_w, lrd_skip.as_id()}};
            const SpvId rw = mod_.emit_phi(t_u32_, rw_ops);
            mod_.emit_branch(lr_m.as_id());

            mod_.emit_label_id(lr_skip);
            mod_.emit_branch(lr_m.as_id());

            mod_.emit_label_id(lr_m);
            const SpvPairIdId r_ops[2] = {{rw, lrd_m.as_id()}, {c0, lr_skip.as_id()}};
            words[r] = mod_.emit_phi(t_u32_, r_ops);
            lbl_mapped_end = lr_m;
        }

        SpvId unpacked[4] = {words[0], words[1], words[2], words[3]};
        if (!(reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u)) {
            const bool fill_attr_w = !is_compute_stage_;
            if (fn_unpack_ld_tex_bda_.valid()) {
                const SpvTypeId t_v4u32 = mod_.type_vector(t_u32_, 4u);
                const SpvId up_args[7] = {
                    words[0], words[1], words[2], words[3],
                    lk.flags, lk.bpp, mod_.const_u32(fill_attr_w ? 1u : 0u),
                };
                const SpvId up_vec = mod_.emit_function_call(t_v4u32, fn_unpack_ld_tex_bda_, up_args);
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const uint32_t ci[1] = {c};
                    unpacked[c] = mod_.emit_composite_extract(t_u32_, up_vec, ci);
                }
            } else {
                const auto up_arr = emit_unpack_ld_tex_bda_body(
                    words, lk.flags, lk.bpp, mod_.const_bool(fill_attr_w));
                for (uint32_t c = 0u; c < 4u; ++c) unpacked[c] = up_arr[c];
            }
        }
        mod_.emit_branch(lbl_merge.as_id());

        mod_.emit_label_id(lbl_unmapped);
        mod_.emit_branch(lbl_merge.as_id());

        mod_.emit_label_id(lbl_merge);
        SpvId loaded_regs[4] = {c0, c0, c0, c0};
        for (uint32_t r = 0u; r < max_regs && sr + r < 64u; ++r) {
            const SpvPairIdId phi_ops[2] = {{unpacked[r], lbl_mapped_end.as_id()}, {c0, lbl_unmapped.as_id()}};
            loaded_regs[r] = mod_.emit_phi(t_u32_, phi_ops);
        }
        mod_.emit_branch(lbl_synth_merge.as_id());

        mod_.emit_label_id(lbl_synth_merge);
        for (uint32_t r = 0u; r < max_regs && sr + r < 64u; ++r) {
            const SpvPairIdId sm_ops[2] = {{(r == 0u) ? synth_val : c0, lbl_synth.as_id()},
                                           {loaded_regs[r], lbl_merge.as_id()}};
            const SpvId merged = mod_.emit_phi(t_u32_, sm_ops);
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr + r), merged);
            invalidate_reg(static_cast<uint8_t>(sr + r));
        }
        return !mod_.oom();
    }
    const SpvId host_va = call_bda_translate(lk.guest_va, pc_index * 8u, kFaultAccessRead);
    const SpvId is_mapped = mod_.emit_i_not_equal(t_bool_, host_va, mod_.const_u64(0ULL));

    const SpvLabelId lbl_mapped = mod_.alloc_label_id();
    const SpvLabelId lbl_unmapped = mod_.alloc_label_id();
    const SpvLabelId lbl_merge = mod_.alloc_label_id();
    mod_.emit_selection_merge(lbl_merge.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_mapped, lbl_mapped.as_id(), lbl_unmapped.as_id());

    mod_.emit_label_id(lbl_mapped);
    SpvId words[4] = {c0, c0, c0, c0};
    const uint32_t align4[1] = {4u};

    // Word 0 handles bpp < 4 (aligned 32-bit load + shift/mask) as well as bpp >= 4.
    const SpvId aligned_va0 = mod_.emit_bitwise_and(t_u64_, host_va, mod_.const_u64(~3ULL));
    const SpvId sub_byte0 = mod_.emit_u_convert(
        t_u32_, mod_.emit_bitwise_and(t_u64_, host_va, mod_.const_u64(3ULL)));
    const SpvId sh0 = mod_.emit_shift_left_logical(t_u32_, sub_byte0, mod_.const_u32(3u));
    const SpvId raw_w0 = mod_.emit_shift_right_logical(
        t_u32_,
        mod_.emit_load(t_u32_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, aligned_va0),
                       spv::MemoryAccessMask::Aligned, align4),
        sh0);
    const SpvId is_b1 = mod_.emit_i_equal(t_bool_, lk.bpp, mod_.const_u32(1u));
    const SpvId is_b2 = mod_.emit_i_equal(t_bool_, lk.bpp, mod_.const_u32(2u));
    const SpvId is_b3 = mod_.emit_i_equal(t_bool_, lk.bpp, mod_.const_u32(3u));
    SpvId w0 = mod_.emit_select(t_u32_, is_b1, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFu)), raw_w0);
    w0 = mod_.emit_select(t_u32_, is_b2, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFFFu)), w0);
    w0 = mod_.emit_select(t_u32_, is_b3, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFFFFFu)), w0);
    words[0] = w0;

    SpvLabelId lbl_mapped_end = lbl_mapped;
    for (uint32_t r = 1u; r < max_regs; ++r) {
        const SpvId need_r = mod_.emit_u_greater_than(t_bool_, lk.bpp, mod_.const_u32(r * 4u));
        const SpvLabelId lr_do = mod_.alloc_label_id();
        const SpvLabelId lr_skip = mod_.alloc_label_id();
        const SpvLabelId lr_m = mod_.alloc_label_id();
        mod_.emit_selection_merge(lr_m.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(need_r, lr_do.as_id(), lr_skip.as_id());

        mod_.emit_label_id(lr_do);
        const SpvId gva_r = mod_.emit_i_add(t_u64_, lk.guest_va, mod_.const_u64(r * 4ULL));
        const SpvId same_pg = mod_.emit_i_equal(
            t_bool_,
            mod_.emit_shift_right_logical(t_u64_, lk.guest_va, mod_.const_u64(12ULL)),
            mod_.emit_shift_right_logical(t_u64_, gva_r, mod_.const_u64(12ULL)));
        const SpvLabelId lpg_fast = mod_.alloc_label_id();
        const SpvLabelId lpg_slow = mod_.alloc_label_id();
        const SpvLabelId lpg_m = mod_.alloc_label_id();
        mod_.emit_selection_merge(lpg_m.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(same_pg, lpg_fast.as_id(), lpg_slow.as_id());
        mod_.emit_label_id(lpg_fast);
        const SpvId eva_fast = mod_.emit_i_add(t_u64_, host_va, mod_.const_u64(r * 4ULL));
        mod_.emit_branch(lpg_m.as_id());
        mod_.emit_label_id(lpg_slow);
        const SpvId eva_slow = call_bda_translate(gva_r, pc_index * 8u, kFaultAccessRead);
        mod_.emit_branch(lpg_m.as_id());
        mod_.emit_label_id(lpg_m);
        const SpvPairIdId eva_ops[2] = {{eva_fast, lpg_fast.as_id()}, {eva_slow, lpg_slow.as_id()}};
        const SpvId eva = mod_.emit_phi(t_u64_, eva_ops);
        const SpvId eva_ok = mod_.emit_i_not_equal(t_bool_, eva, mod_.const_u64(0ULL));
        const SpvLabelId lrd_ok = mod_.alloc_label_id();
        const SpvLabelId lrd_zero = mod_.alloc_label_id();
        const SpvLabelId lrd_m = mod_.alloc_label_id();
        mod_.emit_selection_merge(lrd_m.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(eva_ok, lrd_ok.as_id(), lrd_zero.as_id());
        mod_.emit_label_id(lrd_ok);
        const SpvId rw_mem = mod_.emit_load(t_u32_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, eva),
                                            spv::MemoryAccessMask::Aligned, align4);
        mod_.emit_branch(lrd_m.as_id());
        mod_.emit_label_id(lrd_zero);
        mod_.emit_branch(lrd_m.as_id());
        mod_.emit_label_id(lrd_m);
        const SpvPairIdId rw_ops[2] = {{rw_mem, lrd_ok.as_id()}, {c0, lrd_zero.as_id()}};
        const SpvId rw = mod_.emit_phi(t_u32_, rw_ops);
        mod_.emit_branch(lr_m.as_id());

        mod_.emit_label_id(lr_skip);
        mod_.emit_branch(lr_m.as_id());

        mod_.emit_label_id(lr_m);
        const SpvPairIdId r_ops[2] = {{rw, lrd_m.as_id()}, {c0, lr_skip.as_id()}};
        words[r] = mod_.emit_phi(t_u32_, r_ops);
        lbl_mapped_end = lr_m;
    }

    // Unpack packed pixel/vertex formats from TexDir flags[5:2] (modes 0..9) and
    // fill missing W channels for 1/2/3-component vertex attributes.
    SpvId unpacked[4] = {words[0], words[1], words[2], words[3]};
    if (!(reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u)) {
        const bool fill_attr_w = (is_attr && !is_compute_stage_);
        if (fn_unpack_ld_tex_bda_.valid()) {
            const SpvTypeId t_v4u32 = mod_.type_vector(t_u32_, 4u);
            const SpvId up_args[7] = {
                words[0], words[1], words[2], words[3],
                lk.flags, lk.bpp, mod_.const_u32(fill_attr_w ? 1u : 0u),
            };
            const SpvId up_vec = mod_.emit_function_call(t_v4u32, fn_unpack_ld_tex_bda_, up_args);
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t ci[1] = {c};
                unpacked[c] = mod_.emit_composite_extract(t_u32_, up_vec, ci);
            }
        } else {
            const auto up_arr = emit_unpack_ld_tex_bda_body(
                words, lk.flags, lk.bpp, mod_.const_bool(fill_attr_w));
            for (uint32_t c = 0u; c < 4u; ++c) unpacked[c] = up_arr[c];
        }
    }
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_unmapped);
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_merge);
    for (uint32_t r = 0u; r < max_regs && sr + r < 64u; ++r) {
        const SpvPairIdId phi_ops[2] = {{unpacked[r], lbl_mapped_end.as_id()}, {c0, lbl_unmapped.as_id()}};
        const SpvId merged = mod_.emit_phi(t_u32_, phi_ops);
        ctx.regs().write_gpr32(static_cast<uint8_t>(sr + r), merged);
        invalidate_reg(static_cast<uint8_t>(sr + r));
    }
    return !mod_.oom();
}

VhMemLower::MaliCvtInfo VhMemLower::emit_decode_mali_cvt(SpvId cvt_u32, uint32_t def_bpp) {
    return emit_decode_mali_cvt(cvt_u32, mod_.const_u32(def_bpp));
}

VhMemLower::MaliCvtInfo VhMemLower::emit_decode_mali_cvt(SpvId cvt_u32, SpvId def_bpp_u32) {
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId is_synth = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u32_, cvt_u32, mod_.const_u32(1u << 23)), c0);
    const SpvId synth_bpp = mod_.emit_i_add(
        t_u32_,
        mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, cvt_u32, mod_.const_u32(24u)), mod_.const_u32(0xFu)),
        mod_.const_u32(1u));
    const SpvId synth_mode = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_shift_right_logical(t_u32_, cvt_u32, mod_.const_u32(28u)), mod_.const_u32(0xFu));
    const SpvId raw_bit = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u32_, cvt_u32, mod_.const_u32(1u << 22)), c0);
    const SpvId mali_fmt = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_shift_right_logical(t_u32_, cvt_u32, mod_.const_u32(12u)), mod_.const_u32(0xFFu));
    const SpvId srgb_bit = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u32_, cvt_u32, mod_.const_u32(1u << 20)), c0);

    const SpvId is_raw_code = mod_.emit_logical_or(
        t_bool_,
        mod_.emit_u_less_than_equal(t_bool_, mali_fmt, mod_.const_u32(4u)),
        mod_.emit_logical_or(
            t_bool_, mod_.emit_i_equal(t_bool_, mali_fmt, mod_.const_u32(8u)),
            mod_.emit_logical_or(
                t_bool_, mod_.emit_i_equal(t_bool_, mali_fmt, mod_.const_u32(9u)),
                mod_.emit_i_equal(t_bool_, mali_fmt, mod_.const_u32(10u)))));
    const SpvId g_is_raw = mod_.emit_logical_or(t_bool_, raw_bit, is_raw_code);
    const SpvId g_is_const = mod_.emit_logical_and(
        t_bool_, mod_.emit_logical_not(t_bool_, g_is_raw),
        mod_.emit_i_equal(t_bool_, mali_fmt, mod_.const_u32(95u)));

    SpvId g_bpp = def_bpp_u32;
    SpvId g_mode = c0;
    SpvId g_int = mod_.const_bool(false);

    auto match_fmt = [&](uint32_t code, uint32_t bpp_v, uint32_t mode_v, bool int_v) {
        const SpvId eq = mod_.emit_i_equal(t_bool_, mali_fmt, mod_.const_u32(code));
        g_bpp = mod_.emit_select(t_u32_, eq, mod_.const_u32(bpp_v), g_bpp);
        g_mode = mod_.emit_select(t_u32_, eq, mod_.const_u32(mode_v), g_mode);
        if (int_v) g_int = mod_.emit_logical_or(t_bool_, g_int, eq);
    };
    // Raw pixel formats (RAW8..RAW128, RAW24, RAW48, RAW96).
    match_fmt(0u, 1u, 0u, false);
    match_fmt(1u, 2u, 0u, false);
    match_fmt(2u, 4u, 0u, false);
    match_fmt(3u, 8u, 0u, false);
    match_fmt(4u, 16u, 0u, false);
    match_fmt(8u, 3u, 0u, false);
    match_fmt(9u, 6u, 0u, false);
    match_fmt(10u, 12u, 0u, false);
    // Packed formats matching vulkend_format_tile.cpp.
    match_fmt(64u, 2u, 14u, false);  // R5G6B5_UNORM
    match_fmt(67u, 4u, 11u, false);  // A2B10G10R10_UNORM
    match_fmt(68u, 4u, 11u, false);  // A2R10G10B10_UNORM
    match_fmt(71u, 4u, 12u, true);   // A2B10G10R10_UINT
    match_fmt(72u, 4u, 12u, true);   // A2R10G10B10_UINT
    match_fmt(75u, 2u, 6u, false);   // D16_UNORM
    match_fmt(76u, 4u, 0u, false);   // D32_SFLOAT
    match_fmt(89u, 4u, 10u, false);  // B10G11R11_UFLOAT
    match_fmt(90u, 4u, 10u, false);  // B10F_G11F_R11F
    match_fmt(91u, 4u, 13u, false);  // E5B9G9R9_UFLOAT
    match_fmt(92u, 4u, 13u, false);  // E5F_B9F_G9F_R9F
    match_fmt(93u, 1u, 2u, true);    // S8_UINT
    match_fmt(186u, 2u, 15u, false); // R4G4B4A4_UNORM
    // SNORM 8/16.
    match_fmt(99u, 1u, 5u, false);
    match_fmt(107u, 2u, 5u, false);
    match_fmt(115u, 3u, 5u, false);
    match_fmt(123u, 4u, 5u, false);
    match_fmt(100u, 2u, 7u, false);
    match_fmt(108u, 4u, 7u, false);
    match_fmt(116u, 6u, 7u, false);
    match_fmt(124u, 8u, 7u, false);
    // UINT 8/16/32.
    match_fmt(131u, 1u, 2u, true);
    match_fmt(139u, 2u, 2u, true);
    match_fmt(147u, 3u, 2u, true);
    match_fmt(155u, 4u, 2u, true);
    match_fmt(132u, 2u, 3u, true);
    match_fmt(140u, 4u, 3u, true);
    match_fmt(148u, 6u, 3u, true);
    match_fmt(156u, 8u, 3u, true);
    match_fmt(133u, 4u, 0u, true);
    match_fmt(141u, 8u, 0u, true);
    match_fmt(149u, 12u, 0u, true);
    match_fmt(157u, 16u, 0u, true);
    // UNORM 8/16 and F32.
    match_fmt(163u, 1u, 1u, false);
    match_fmt(171u, 2u, 1u, false);
    match_fmt(179u, 3u, 1u, false);
    match_fmt(187u, 4u, 1u, false);
    match_fmt(237u, 4u, 1u, false); // RGBA8_TB
    match_fmt(164u, 2u, 6u, false);
    match_fmt(172u, 4u, 6u, false);
    match_fmt(180u, 6u, 6u, false);
    match_fmt(188u, 8u, 6u, false);
    match_fmt(167u, 4u, 0u, false);
    match_fmt(175u, 8u, 0u, false);
    match_fmt(183u, 12u, 0u, false);
    match_fmt(191u, 16u, 0u, false);
    match_fmt(231u, 4u, 0u, false); // R32F_RTZ
    match_fmt(239u, 8u, 0u, false); // RG32F_RTZ
    match_fmt(247u, 12u, 0u, false);// RGB32F_RTZ
    match_fmt(255u, 16u, 0u, false);// RGBA32F_RTZ
    // SINT 8/16/32 and F16.
    match_fmt(195u, 1u, 8u, true);
    match_fmt(203u, 2u, 8u, true);
    match_fmt(211u, 3u, 8u, true);
    match_fmt(219u, 4u, 8u, true);
    match_fmt(196u, 2u, 9u, true);
    match_fmt(204u, 4u, 9u, true);
    match_fmt(212u, 6u, 9u, true);
    match_fmt(220u, 8u, 9u, true);
    match_fmt(197u, 4u, 0u, true);
    match_fmt(205u, 8u, 0u, true);
    match_fmt(213u, 12u, 0u, true);
    match_fmt(221u, 16u, 0u, true);
    match_fmt(199u, 2u, 4u, false);
    match_fmt(207u, 4u, 4u, false);
    match_fmt(215u, 6u, 4u, false);
    match_fmt(223u, 8u, 4u, false);
    match_fmt(238u, 4u, 11u, false); // RGB10_A2_TB

    const SpvId synth_is_int = mod_.emit_logical_or(
        t_bool_, mod_.emit_i_equal(t_bool_, synth_mode, mod_.const_u32(2u)),
        mod_.emit_logical_or(
            t_bool_, mod_.emit_i_equal(t_bool_, synth_mode, mod_.const_u32(3u)),
            mod_.emit_logical_or(
                t_bool_, mod_.emit_i_equal(t_bool_, synth_mode, mod_.const_u32(8u)),
                mod_.emit_logical_or(
                    t_bool_, mod_.emit_i_equal(t_bool_, synth_mode, mod_.const_u32(9u)),
                    mod_.emit_i_equal(t_bool_, synth_mode, mod_.const_u32(12u))))));

    MaliCvtInfo info{};
    info.bpp = mod_.emit_select(t_u32_, is_synth, synth_bpp, g_bpp);
    info.unpack_mode = mod_.emit_select(t_u32_, is_synth, synth_mode, g_mode);
    info.is_raw = mod_.emit_select(t_bool_, is_synth, raw_bit, g_is_raw);
    info.is_const = mod_.emit_logical_and(t_bool_, mod_.emit_logical_not(t_bool_, is_synth), g_is_const);
    info.is_int = mod_.emit_select(t_bool_, is_synth, mod_.emit_logical_or(t_bool_, synth_is_int, g_int), g_int);
    info.is_srgb = mod_.emit_logical_and(t_bool_, mod_.emit_logical_not(t_bool_, info.is_raw), srgb_bit);
    return info;
}

SpvId VhMemLower::emit_mali_rgb_order_to_swz12(SpvId order_u32) {
    // Maps Mali Pixel Format RGB Component Order (specs/csf/v11.xml) to a
    // 12-bit 4x3-bit Component Swizzle (R=0, G=1, B=2, A=3, ZERO=4, ONE=5).
    auto swz4 = [](uint32_t r, uint32_t g, uint32_t b, uint32_t a) -> uint32_t {
        return r | (g << 3u) | (b << 6u) | (a << 9u);
    };
    const SpvId order = mod_.emit_bitwise_and(t_u32_, order_u32, mod_.const_u32(0xFFu));
    SpvId swz = mod_.const_u32(swz4(0u, 1u, 2u, 3u)); // RGBA default (0x688)
    auto map_ord = [&](uint32_t ord, uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
        swz = mod_.emit_select(
            t_u32_, mod_.emit_i_equal(t_bool_, order, mod_.const_u32(ord)),
            mod_.const_u32(swz4(r, g, b, a)), swz);
    };
    map_ord(2u,   1u, 0u, 2u, 3u); // GRBA
    map_ord(4u,   2u, 1u, 0u, 3u); // BGRA
    map_ord(8u,   3u, 0u, 1u, 2u); // ARGB
    map_ord(10u,  3u, 1u, 0u, 2u); // AGRB
    map_ord(12u,  3u, 2u, 1u, 0u); // ABGR
    map_ord(16u,  0u, 1u, 2u, 5u); // RGB1
    map_ord(18u,  1u, 0u, 2u, 5u); // GRB1
    map_ord(20u,  2u, 1u, 0u, 5u); // BGR1
    map_ord(24u,  5u, 0u, 1u, 2u); // 1RGB
    map_ord(26u,  5u, 1u, 0u, 2u); // 1GRB
    map_ord(28u,  5u, 2u, 1u, 0u); // 1BGR
    map_ord(226u, 0u, 0u, 0u, 0u); // RRRR
    map_ord(227u, 0u, 0u, 0u, 5u); // RRR1
    map_ord(228u, 0u, 0u, 0u, 3u); // RRRA
    map_ord(229u, 4u, 4u, 4u, 3u); // 000A
    map_ord(230u, 4u, 4u, 4u, 5u); // 0001
    map_ord(231u, 4u, 4u, 4u, 4u); // 0000
    map_ord(240u, 0u, 4u, 4u, 4u); // R000
    map_ord(242u, 0u, 2u, 1u, 3u); // RBGA
    return swz;
}

SpvId VhMemLower::emit_srgb_to_linear_u32(SpvId bits_u32) {
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvId v = mod_.emit_bitcast(t_f32, bits_u32);
    const SpvId is_lo = mod_.emit_f_ord_less_than_equal(t_bool_, v, mod_.const_f32(0.04045f));
    const SpvId lo = mod_.emit_f_mul(t_f32, v, mod_.const_f32(1.0f / 12.92f));
    const SpvId shifted = mod_.emit_f_mul(
        t_f32, mod_.emit_f_add(t_f32, v, mod_.const_f32(0.055f)), mod_.const_f32(1.0f / 1.055f));
    const SpvId clamped_ops[2] = {shifted, mod_.const_f32(0.0f)};
    const SpvId base = mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::FMax, clamped_ops);
    const SpvId hi = mod_.emit_glsl_ext(
        t_f32, spv::GLSLstd450::Pow, std::array<SpvId, 2>{base, mod_.const_f32(2.4f)});
    return mod_.emit_bitcast(t_u32_, mod_.emit_select(t_f32, is_lo, lo, hi));
}

std::array<SpvId, 4> VhMemLower::emit_unpack_channels_bda(const SpvId words[4], SpvId bpp,
                                                          SpvId unpack_mode, SpvId is_int_fmt,
                                                          SpvId is_raw_fmt, SpvId is_srgb,
                                                          SpvId swz12, SpvId apply_swz,
                                                          SpvLabelId *out_end_lbl) {
    const SpvId c0 = mod_.const_u32(0u);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);

    const SpvId is_unorm8 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(1u));
    const SpvId is_uint8 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(2u));
    const SpvId is_uint16 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(3u));
    const SpvId is_fp16 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(4u));
    const SpvId is_snorm8 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(5u));
    const SpvId is_unorm16 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(6u));
    const SpvId is_snorm16 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(7u));
    const SpvId is_sint8 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(8u));
    const SpvId is_sint16 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(9u));
    const SpvId is_r11g11b10 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(10u));
    const SpvId is_a2b10_unorm = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(11u));
    const SpvId is_a2b10_uint = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(12u));
    const SpvId is_rgb9e5 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(13u));
    const SpvId is_r5g6b5 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(14u));
    const SpvId is_r4g4b4a4 = mod_.emit_i_equal(t_bool_, unpack_mode, mod_.const_u32(15u));

    const SpvId one_f_bits = mod_.const_u32(0x3F800000u);
    const SpvId one_bits = mod_.emit_select(t_u32_, is_int_fmt, mod_.const_u32(1u), one_f_bits);
    const SpvId inv255 = mod_.const_f32(1.0f / 255.0f);
    const SpvId inv127 = mod_.const_f32(1.0f / 127.0f);
    const SpvId inv65535 = mod_.const_f32(1.0f / 65535.0f);
    const SpvId inv32767 = mod_.const_f32(1.0f / 32767.0f);
    const SpvId fp16_lo = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                             std::array<SpvId, 1>{words[0]});
    const SpvId fp16_hi = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                             std::array<SpvId, 1>{words[1]});

    std::array<SpvId, 4> unpacked = {words[0], words[1], words[2], words[3]};
    for (uint32_t c = 0u; c < 4u; ++c) {
        const SpvId byte_c = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(c * 8u)), mod_.const_u32(0xFFu));
        const SpvId unorm_bits = mod_.emit_bitcast(
            t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, byte_c), inv255));
        const SpvId s8_bits = mod_.emit_shift_right_arithmetic(
            t_i32,
            mod_.emit_bitcast(t_i32, mod_.emit_shift_left_logical(t_u32_, byte_c, mod_.const_u32(24u))),
            mod_.const_u32(24u));
        const SpvId sint8_bits = mod_.emit_bitcast(t_u32_, s8_bits);
        const SpvId snorm8_f = mod_.emit_glsl_ext(
            t_f32, spv::GLSLstd450::FClamp,
            std::array<SpvId, 3>{
                mod_.emit_f_mul(t_f32, mod_.emit_convert_s_to_f(t_f32, s8_bits), inv127),
                mod_.const_f32(-1.0f), mod_.const_f32(1.0f)});
        const SpvId snorm8_bits = mod_.emit_bitcast(t_u32_, snorm8_f);
        const SpvId src_w16 = (c < 2u) ? words[0] : words[1];
        const SpvId u16_c = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, src_w16, mod_.const_u32((c & 1u) * 16u)),
            mod_.const_u32(0xFFFFu));
        const SpvId unorm16_bits = mod_.emit_bitcast(
            t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, u16_c), inv65535));
        const SpvId s16_bits = mod_.emit_shift_right_arithmetic(
            t_i32,
            mod_.emit_bitcast(t_i32, mod_.emit_shift_left_logical(t_u32_, u16_c, mod_.const_u32(16u))),
            mod_.const_u32(16u));
        const SpvId sint16_bits = mod_.emit_bitcast(t_u32_, s16_bits);
        const SpvId snorm16_f = mod_.emit_glsl_ext(
            t_f32, spv::GLSLstd450::FClamp,
            std::array<SpvId, 3>{
                mod_.emit_f_mul(t_f32, mod_.emit_convert_s_to_f(t_f32, s16_bits), inv32767),
                mod_.const_f32(-1.0f), mod_.const_f32(1.0f)});
        const SpvId snorm16_bits = mod_.emit_bitcast(t_u32_, snorm16_f);
        const uint32_t hidx[1] = {c & 1u};
        const SpvId fp16_bits = mod_.emit_bitcast(
            t_u32_, mod_.emit_composite_extract(t_f32, (c < 2u) ? fp16_lo : fp16_hi, hidx));
        SpvId v = words[c];
        v = mod_.emit_select(t_u32_, is_unorm8, unorm_bits, v);
        v = mod_.emit_select(t_u32_, is_uint8, byte_c, v);
        v = mod_.emit_select(t_u32_, is_uint16, u16_c, v);
        v = mod_.emit_select(t_u32_, is_fp16, fp16_bits, v);
        v = mod_.emit_select(t_u32_, is_snorm8, snorm8_bits, v);
        v = mod_.emit_select(t_u32_, is_unorm16, unorm16_bits, v);
        v = mod_.emit_select(t_u32_, is_snorm16, snorm16_bits, v);
        v = mod_.emit_select(t_u32_, is_sint8, sint8_bits, v);
        v = mod_.emit_select(t_u32_, is_sint16, sint16_bits, v);
        unpacked[c] = v;
    }

    // Branch-guard packed formats (unpack_mode 10..15) so modes 0..9 skip decoding them.
    const SpvId is_packed_mode = mod_.emit_u_greater_than_equal(t_bool_, unpack_mode, mod_.const_u32(10u));
    {
        const SpvLabelId lbl_pk = mod_.alloc_label_id();
        const SpvLabelId lbl_pk_skip = mod_.alloc_label_id();
        const SpvLabelId lbl_pk_merge = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_pk_merge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_packed_mode, lbl_pk.as_id(), lbl_pk_skip.as_id());

        mod_.emit_label_id(lbl_pk);
        auto unpack_r11 = [&](SpvId shift, uint32_t mask, uint32_t lshift) -> SpvId {
            const SpvId raw16 = mod_.emit_shift_left_logical(
                t_u32_,
                mod_.emit_bitwise_and(
                    t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], shift), mod_.const_u32(mask)),
                mod_.const_u32(lshift));
            const SpvId v2 = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                                std::array<SpvId, 1>{raw16});
            const uint32_t e0[1] = {0u};
            return mod_.emit_bitcast(t_u32_, mod_.emit_composite_extract(t_f32, v2, e0));
        };
        const SpvId r11_vals[4] = {
            unpack_r11(c0, 0x7FFu, 4u),
            unpack_r11(mod_.const_u32(11u), 0x7FFu, 4u),
            unpack_r11(mod_.const_u32(22u), 0x3FFu, 5u),
            one_f_bits,
        };

        const SpvId a2_0 = mod_.emit_bitwise_and(t_u32_, words[0], mod_.const_u32(0x3FFu));
        const SpvId a2_1 = mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(10u)), mod_.const_u32(0x3FFu));
        const SpvId a2_2 = mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(20u)), mod_.const_u32(0x3FFu));
        const SpvId a2_3 = mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(30u)), mod_.const_u32(0x3u));
        const SpvId a2_uint[4] = {a2_0, a2_1, a2_2, a2_3};
        const SpvId a2_unorm[4] = {
            mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, a2_0), mod_.const_f32(1.0f / 1023.0f))),
            mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, a2_1), mod_.const_f32(1.0f / 1023.0f))),
            mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, a2_2), mod_.const_f32(1.0f / 1023.0f))),
            mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, a2_3), mod_.const_f32(1.0f / 3.0f))),
        };

        const SpvId e5_exp = mod_.emit_i_sub(
            t_i32,
            mod_.emit_bitcast(t_i32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(27u)), mod_.const_u32(0x1Fu))),
            mod_.const_i32(24));
        const SpvId e5_scale = mod_.emit_glsl_ext(
            t_f32, spv::GLSLstd450::Ldexp, std::array<SpvId, 2>{mod_.const_f32(1.0f), e5_exp});
        auto e5_ch = [&](uint32_t shift) -> SpvId {
            const SpvId m = mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(shift)), mod_.const_u32(0x1FFu));
            return mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, m), e5_scale));
        };
        const SpvId e5_vals[4] = {e5_ch(0u), e5_ch(9u), e5_ch(18u), one_f_bits};

        const SpvId r565_vals[4] = {
            mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, words[0], mod_.const_u32(0x1Fu))), mod_.const_f32(1.0f / 31.0f))),
            mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(5u)), mod_.const_u32(0x3Fu))), mod_.const_f32(1.0f / 63.0f))),
            mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(11u)), mod_.const_u32(0x1Fu))), mod_.const_f32(1.0f / 31.0f))),
            one_f_bits,
        };
        const SpvId r4444_vals[4] = {
            mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, words[0], mod_.const_u32(0xFu))), mod_.const_f32(1.0f / 15.0f))),
            mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(4u)), mod_.const_u32(0xFu))), mod_.const_f32(1.0f / 15.0f))),
            mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(8u)), mod_.const_u32(0xFu))), mod_.const_f32(1.0f / 15.0f))),
            mod_.emit_bitcast(t_u32_, mod_.emit_f_mul(t_f32, mod_.emit_convert_u_to_f(t_f32, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(12u)), mod_.const_u32(0xFu))), mod_.const_f32(1.0f / 15.0f))),
        };
        SpvId pk_out[4] = {unpacked[0], unpacked[1], unpacked[2], unpacked[3]};
        for (uint32_t c = 0u; c < 4u; ++c) {
            SpvId v = unpacked[c];
            v = mod_.emit_select(t_u32_, is_r11g11b10, r11_vals[c], v);
            v = mod_.emit_select(t_u32_, is_a2b10_unorm, a2_unorm[c], v);
            v = mod_.emit_select(t_u32_, is_a2b10_uint, a2_uint[c], v);
            v = mod_.emit_select(t_u32_, is_rgb9e5, e5_vals[c], v);
            v = mod_.emit_select(t_u32_, is_r5g6b5, r565_vals[c], v);
            v = mod_.emit_select(t_u32_, is_r4g4b4a4, r4444_vals[c], v);
            pk_out[c] = v;
        }
        mod_.emit_branch(lbl_pk_merge.as_id());

        mod_.emit_label_id(lbl_pk_skip);
        mod_.emit_branch(lbl_pk_merge.as_id());

        mod_.emit_label_id(lbl_pk_merge);
        for (uint32_t c = 0u; c < 4u; ++c) {
            const SpvPairIdId ops[2] = {{pk_out[c], lbl_pk.as_id()}, {unpacked[c], lbl_pk_skip.as_id()}};
            unpacked[c] = mod_.emit_phi(t_u32_, ops);
        }
    }

    // Fill missing channels for non-raw, non-packed <4-channel formats (G/B=0, A=1.0f or 1u).
    const SpvId is_8b = mod_.emit_logical_or(
        t_bool_, mod_.emit_logical_or(t_bool_, is_unorm8, is_uint8),
        mod_.emit_logical_or(t_bool_, is_snorm8, is_sint8));
    const SpvId is_16b = mod_.emit_logical_or(
        t_bool_, mod_.emit_logical_or(t_bool_, is_uint16, is_fp16),
        mod_.emit_logical_or(t_bool_, is_unorm16,
                             mod_.emit_logical_or(t_bool_, is_snorm16, is_sint16)));
    const SpvId is_32b_nonraw = mod_.emit_logical_and(
        t_bool_, mod_.emit_i_equal(t_bool_, unpack_mode, c0),
        mod_.emit_logical_not(t_bool_, is_raw_fmt));
    const SpvId ch_bytes = mod_.emit_select(
        t_u32_, is_8b, mod_.const_u32(1u),
        mod_.emit_select(t_u32_, is_16b, mod_.const_u32(2u), mod_.const_u32(4u)));
    const SpvId has_per_ch_width = mod_.emit_logical_or(
        t_bool_, mod_.emit_logical_or(t_bool_, is_8b, is_16b), is_32b_nonraw);
    for (uint32_t c = 1u; c < 4u; ++c) {
        const SpvId req_bpp = mod_.emit_i_mul(t_u32_, mod_.const_u32(c), ch_bytes);
        const SpvId missing = mod_.emit_logical_and(
            t_bool_, has_per_ch_width, mod_.emit_u_less_than_equal(t_bool_, bpp, req_bpp));
        unpacked[c] = mod_.emit_select(t_u32_, missing, (c == 3u) ? one_bits : c0, unpacked[c]);
    }

    // Apply IEC 61966-2-1 sRGB -> linear on RGB before channel swizzle for float formats.
    const SpvId do_srgb = mod_.emit_logical_and(t_bool_, is_srgb, mod_.emit_logical_not(t_bool_, is_int_fmt));
    {
        const SpvLabelId lbl_srgb = mod_.alloc_label_id();
        const SpvLabelId lbl_srgb_skip = mod_.alloc_label_id();
        const SpvLabelId lbl_srgb_merge = mod_.alloc_label_id();
        mod_.emit_selection_merge(lbl_srgb_merge.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(do_srgb, lbl_srgb.as_id(), lbl_srgb_skip.as_id());
        mod_.emit_label_id(lbl_srgb);
        SpvId lin_rgb[3] = {unpacked[0], unpacked[1], unpacked[2]};
        for (uint32_t c = 0u; c < 3u; ++c) {
            lin_rgb[c] = emit_srgb_to_linear_u32(unpacked[c]);
        }
        mod_.emit_branch(lbl_srgb_merge.as_id());
        mod_.emit_label_id(lbl_srgb_skip);
        mod_.emit_branch(lbl_srgb_merge.as_id());
        mod_.emit_label_id(lbl_srgb_merge);
        for (uint32_t c = 0u; c < 3u; ++c) {
            const SpvPairIdId ops[2] = {{lin_rgb[c], lbl_srgb.as_id()}, {unpacked[c], lbl_srgb_skip.as_id()}};
            unpacked[c] = mod_.emit_phi(t_u32_, ops);
        }
        if (out_end_lbl) *out_end_lbl = lbl_srgb_merge;
    }

    std::array<SpvId, 4> swz_out = unpacked;
    for (uint32_t c = 0u; c < 4u; ++c) {
        const SpvId sel = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, swz12, mod_.const_u32(c * 3u)), mod_.const_u32(7u));
        SpvId sv = unpacked[c];
        sv = mod_.emit_select(t_u32_, mod_.emit_i_equal(t_bool_, sel, mod_.const_u32(0u)), unpacked[0], sv);
        sv = mod_.emit_select(t_u32_, mod_.emit_i_equal(t_bool_, sel, mod_.const_u32(1u)), unpacked[1], sv);
        sv = mod_.emit_select(t_u32_, mod_.emit_i_equal(t_bool_, sel, mod_.const_u32(2u)), unpacked[2], sv);
        sv = mod_.emit_select(t_u32_, mod_.emit_i_equal(t_bool_, sel, mod_.const_u32(3u)), unpacked[3], sv);
        sv = mod_.emit_select(t_u32_, mod_.emit_i_equal(t_bool_, sel, mod_.const_u32(4u)), c0, sv);
        sv = mod_.emit_select(t_u32_, mod_.emit_i_equal(t_bool_, sel, mod_.const_u32(5u)), one_bits, sv);
        swz_out[c] = mod_.emit_select(t_u32_, apply_swz, sv, unpacked[c]);
    }
    return swz_out;
}

void VhMemLower::emit_st_cvt_bda_body(SpvId lane_va, SpvId cvt, const SpvId words_in[4],
                                      SpvId def_bpp_u32, SpvId pc_bytes_u32) {
    const SpvId c0 = mod_.const_u32(0u);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);
    SpvId words[4] = {words_in[0], words_in[1], words_in[2], words_in[3]};
    // v224 P8.3: Dispatch-time specialization constants for ST_CVT packing mode & bpp.
    // Defaults (SpecId 10=0xFFFFFFFF, 11=0, 12=0xFFFFFFFF) keep 100% dynamic behavior.
    // When specialized by vulkend's compute PSO cache, Mesa NIR constant-folds away
    // unused packing pipelines and store loops before LLVM lowering (zero CFG blowup).
    const SpvId spec_pmode_mask = mod_.spec_const_u32(10u, 0xFFFFFFFFu);
    const SpvId spec_fixed_bpp = mod_.spec_const_u32(11u, 0u);
    const SpvId spec_fixed_pmode = mod_.spec_const_u32(12u, 0xFFFFFFFFu);

    const MaliCvtInfo ci = emit_decode_mali_cvt(cvt, def_bpp_u32);
    const SpvId bpp_bad = mod_.emit_logical_or(
        t_bool_, mod_.emit_i_equal(t_bool_, ci.bpp, c0),
        mod_.emit_u_greater_than(t_bool_, ci.bpp, mod_.const_u32(16u)));
    const SpvId dyn_bpp = mod_.emit_select(t_u32_, bpp_bad, def_bpp_u32, ci.bpp);
    const SpvId has_fixed_bpp = mod_.emit_i_not_equal(t_bool_, spec_fixed_bpp, c0);
    const SpvId bpp = mod_.emit_select(t_u32_, has_fixed_bpp, spec_fixed_bpp, dyn_bpp);

    const SpvId has_fixed_pmode = mod_.emit_i_not_equal(t_bool_, spec_fixed_pmode, mod_.const_u32(0xFFFFFFFFu));
    const SpvId pmode = mod_.emit_select(t_u32_, has_fixed_pmode, spec_fixed_pmode, ci.unpack_mode);

    auto pack_f_unorm = [&](SpvId fbits, float scale) -> SpvId {
        const SpvId fv = mod_.emit_bitcast(t_f32, fbits);
        const SpvId cl = mod_.emit_glsl_ext(
            t_f32, spv::GLSLstd450::FClamp, std::array<SpvId, 3>{fv, mod_.const_f32(0.0f), mod_.const_f32(1.0f)});
        return mod_.emit_convert_f_to_u(
            t_u32_, mod_.emit_f_add(t_f32, mod_.emit_f_mul(t_f32, cl, mod_.const_f32(scale)), mod_.const_f32(0.5f)));
    };
    auto pack_f_snorm = [&](SpvId fbits, float scale, uint32_t mask) -> SpvId {
        const SpvId fv = mod_.emit_bitcast(t_f32, fbits);
        const SpvId cl = mod_.emit_glsl_ext(
            t_f32, spv::GLSLstd450::FClamp, std::array<SpvId, 3>{fv, mod_.const_f32(-1.0f), mod_.const_f32(1.0f)});
        const SpvId si = mod_.emit_convert_f_to_s(t_i32, mod_.emit_f_mul(t_f32, cl, mod_.const_f32(scale)));
        return mod_.emit_bitwise_and(t_u32_, mod_.emit_bitcast(t_u32_, si), mod_.const_u32(mask));
    };

    SpvId p8_unorm = c0, p8_snorm = c0, p8_int = c0;
    for (uint32_t c = 0u; c < 4u; ++c) {
        const SpvId bu = mod_.emit_bitwise_and(t_u32_, pack_f_unorm(words[c], 255.0f), mod_.const_u32(0xFFu));
        const SpvId bs = pack_f_snorm(words[c], 127.0f, 0xFFu);
        const SpvId bi = mod_.emit_bitwise_and(t_u32_, words[c], mod_.const_u32(0xFFu));
        const SpvId sh = mod_.const_u32(c * 8u);
        p8_unorm = mod_.emit_bitwise_or(t_u32_, p8_unorm, (c == 0u) ? bu : mod_.emit_shift_left_logical(t_u32_, bu, sh));
        p8_snorm = mod_.emit_bitwise_or(t_u32_, p8_snorm, (c == 0u) ? bs : mod_.emit_shift_left_logical(t_u32_, bs, sh));
        p8_int = mod_.emit_bitwise_or(t_u32_, p8_int, (c == 0u) ? bi : mod_.emit_shift_left_logical(t_u32_, bi, sh));
    }
    const SpvId p16_u_0 = mod_.emit_bitwise_or(
        t_u32_, mod_.emit_bitwise_and(t_u32_, words[0], mod_.const_u32(0xFFFFu)),
        mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, words[1], mod_.const_u32(0xFFFFu)), mod_.const_u32(16u)));
    const SpvId p16_u_1 = mod_.emit_bitwise_or(
        t_u32_, mod_.emit_bitwise_and(t_u32_, words[2], mod_.const_u32(0xFFFFu)),
        mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, words[3], mod_.const_u32(0xFFFFu)), mod_.const_u32(16u)));
    const SpvId p16_unorm_0 = mod_.emit_bitwise_or(
        t_u32_, pack_f_unorm(words[0], 65535.0f),
        mod_.emit_shift_left_logical(t_u32_, pack_f_unorm(words[1], 65535.0f), mod_.const_u32(16u)));
    const SpvId p16_unorm_1 = mod_.emit_bitwise_or(
        t_u32_, pack_f_unorm(words[2], 65535.0f),
        mod_.emit_shift_left_logical(t_u32_, pack_f_unorm(words[3], 65535.0f), mod_.const_u32(16u)));
    const SpvId p16_snorm_0 = mod_.emit_bitwise_or(
        t_u32_, pack_f_snorm(words[0], 32767.0f, 0xFFFFu),
        mod_.emit_shift_left_logical(t_u32_, pack_f_snorm(words[1], 32767.0f, 0xFFFFu), mod_.const_u32(16u)));
    const SpvId p16_snorm_1 = mod_.emit_bitwise_or(
        t_u32_, pack_f_snorm(words[2], 32767.0f, 0xFFFFu),
        mod_.emit_shift_left_logical(t_u32_, pack_f_snorm(words[3], 32767.0f, 0xFFFFu), mod_.const_u32(16u)));
    const SpvId p16_f_0 = mod_.emit_glsl_ext(
        t_u32_, spv::GLSLstd450::PackHalf2x16,
        std::array<SpvId, 1>{mod_.emit_composite_construct(
            t_v2f32, std::array<SpvId, 2>{mod_.emit_bitcast(t_f32, words[0]), mod_.emit_bitcast(t_f32, words[1])})});
    const SpvId p16_f_1 = mod_.emit_glsl_ext(
        t_u32_, spv::GLSLstd450::PackHalf2x16,
        std::array<SpvId, 1>{mod_.emit_composite_construct(
            t_v2f32, std::array<SpvId, 2>{mod_.emit_bitcast(t_f32, words[2]), mod_.emit_bitcast(t_f32, words[3])})});
    auto pack_r11 = [&](SpvId fbits, uint32_t rshift, uint32_t mask, uint32_t lshift) -> SpvId {
        const SpvId fv = mod_.emit_bitcast(t_f32, fbits);
        const SpvId nn = mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::FMax, std::array<SpvId, 2>{fv, mod_.const_f32(0.0f)});
        const SpvId h = mod_.emit_glsl_ext(
            t_u32_, spv::GLSLstd450::PackHalf2x16,
            std::array<SpvId, 1>{mod_.emit_composite_construct(t_v2f32, std::array<SpvId, 2>{nn, mod_.const_f32(0.0f)})});
        const SpvId field = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, h, mod_.const_u32(rshift)), mod_.const_u32(mask));
        return lshift ? mod_.emit_shift_left_logical(t_u32_, field, mod_.const_u32(lshift)) : field;
    };
    const SpvId p_r11 = mod_.emit_bitwise_or(
        t_u32_, pack_r11(words[0], 4u, 0x7FFu, 0u),
        mod_.emit_bitwise_or(t_u32_, pack_r11(words[1], 4u, 0x7FFu, 11u), pack_r11(words[2], 5u, 0x3FFu, 22u)));

    auto emit_is_pm = [&](uint32_t m) -> SpvId {
        const SpvId allowed = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u32_, spec_pmode_mask, mod_.const_u32(1u << m)), c0);
        return mod_.emit_logical_and(t_bool_, allowed, mod_.emit_i_equal(t_bool_, pmode, mod_.const_u32(m)));
    };
    const SpvId is_pm1 = emit_is_pm(1u);
    const SpvId is_pm2 = emit_is_pm(2u);
    const SpvId is_pm3 = emit_is_pm(3u);
    const SpvId is_pm4 = emit_is_pm(4u);
    const SpvId is_pm5 = emit_is_pm(5u);
    const SpvId is_pm6 = emit_is_pm(6u);
    const SpvId is_pm7 = emit_is_pm(7u);
    const SpvId is_pm8 = emit_is_pm(8u);
    const SpvId is_pm9 = emit_is_pm(9u);
    const SpvId is_pm10 = emit_is_pm(10u);
    SpvId out_w0 = words[0];
    out_w0 = mod_.emit_select(t_u32_, is_pm1, p8_unorm, out_w0);
    out_w0 = mod_.emit_select(t_u32_, mod_.emit_logical_or(t_bool_, is_pm2, is_pm8), p8_int, out_w0);
    out_w0 = mod_.emit_select(t_u32_, mod_.emit_logical_or(t_bool_, is_pm3, is_pm9), p16_u_0, out_w0);
    out_w0 = mod_.emit_select(t_u32_, is_pm4, p16_f_0, out_w0);
    out_w0 = mod_.emit_select(t_u32_, is_pm5, p8_snorm, out_w0);
    out_w0 = mod_.emit_select(t_u32_, is_pm6, p16_unorm_0, out_w0);
    out_w0 = mod_.emit_select(t_u32_, is_pm7, p16_snorm_0, out_w0);
    out_w0 = mod_.emit_select(t_u32_, is_pm10, p_r11, out_w0);
    SpvId out_w1 = words[1];
    out_w1 = mod_.emit_select(t_u32_, mod_.emit_logical_or(t_bool_, is_pm3, is_pm9), p16_u_1, out_w1);
    out_w1 = mod_.emit_select(t_u32_, is_pm4, p16_f_1, out_w1);
    out_w1 = mod_.emit_select(t_u32_, is_pm6, p16_unorm_1, out_w1);
    out_w1 = mod_.emit_select(t_u32_, is_pm7, p16_snorm_1, out_w1);
    words[0] = out_w0;
    words[1] = out_w1;

    const SpvId host_va = call_bda_translate_dyn(lane_va, pc_bytes_u32, kFaultAccessWrite);
    const SpvId is_mapped = mod_.emit_i_not_equal(t_bool_, host_va, mod_.const_u64(0ULL));

    const SpvLabelId lbl_mapped = mod_.alloc_label_id();
    const SpvLabelId lbl_merge = mod_.alloc_label_id();
    mod_.emit_selection_merge(lbl_merge.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_mapped, lbl_mapped.as_id(), lbl_merge.as_id());

    mod_.emit_label_id(lbl_mapped);
    const SpvId is_sub4 = mod_.emit_u_less_than(t_bool_, bpp, mod_.const_u32(4u));
    const SpvTypeId t_u8 = mod_.type_int(8u, false);
    if (!t_ptr_psb_u8_.valid()) {
        t_ptr_psb_u8_ = mod_.type_pointer(spv::StorageClass::PhysicalStorageBuffer, t_u8);
    }
    const uint32_t align1[1] = {1u};
    const uint32_t align4[1] = {4u};
    const SpvLabelId l_sub = mod_.alloc_label_id();
    const SpvLabelId l_w = mod_.alloc_label_id();
    const SpvLabelId l_end = mod_.alloc_label_id();
    mod_.emit_selection_merge(l_end.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_sub4, l_sub.as_id(), l_w.as_id());

    mod_.emit_label_id(l_sub);
    for (uint32_t b = 0u; b < 3u; ++b) {
        const SpvId need_b = mod_.emit_u_greater_than(t_bool_, bpp, mod_.const_u32(b));
        const SpvLabelId lb_do = mod_.alloc_label_id();
        const SpvLabelId lb_m = mod_.alloc_label_id();
        mod_.emit_selection_merge(lb_m.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(need_b, lb_do.as_id(), lb_m.as_id());
        mod_.emit_label_id(lb_do);
        const SpvId bva = (b == 0u) ? host_va : mod_.emit_i_add(t_u64_, host_va, mod_.const_u64(b));
        const SpvId bv = (b == 0u) ? words[0] : mod_.emit_shift_right_logical(t_u32_, words[0], mod_.const_u32(b * 8u));
        mod_.emit_store(mod_.emit_convert_u_to_ptr(t_ptr_psb_u8_, bva),
                        mod_.emit_u_convert(t_u8, bv), spv::MemoryAccessMask::Aligned, align1);
        mod_.emit_branch(lb_m.as_id());
        mod_.emit_label_id(lb_m);
    }
    mod_.emit_branch(l_end.as_id());

    mod_.emit_label_id(l_w);
    const SpvId is_b6 = mod_.emit_i_equal(t_bool_, bpp, mod_.const_u32(6u));
    for (uint32_t r = 0u; r < 4u; ++r) {
        const SpvId need_full = mod_.emit_u_greater_than_equal(t_bool_, bpp, mod_.const_u32((r + 1u) * 4u));
        const SpvLabelId lr_do = mod_.alloc_label_id();
        const SpvLabelId lr_m = mod_.alloc_label_id();
        mod_.emit_selection_merge(lr_m.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(need_full, lr_do.as_id(), lr_m.as_id());
        mod_.emit_label_id(lr_do);
        const SpvId eva = (r == 0u) ? host_va : mod_.emit_i_add(t_u64_, host_va, mod_.const_u64(r * 4ULL));
        mod_.emit_store(mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, eva),
                        words[r], spv::MemoryAccessMask::Aligned, align4);
        mod_.emit_branch(lr_m.as_id());
        mod_.emit_label_id(lr_m);
    }
    // Store the trailing 2 bytes for 6-byte formats (e.g. RGB16F/RGB16_UNORM) without overwriting neighbor texels.
    const SpvLabelId l_b6 = mod_.alloc_label_id();
    const SpvLabelId l_b6_m = mod_.alloc_label_id();
    mod_.emit_selection_merge(l_b6_m.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_b6, l_b6.as_id(), l_b6_m.as_id());
    mod_.emit_label_id(l_b6);
    mod_.emit_store(mod_.emit_convert_u_to_ptr(t_ptr_psb_u8_, mod_.emit_i_add(t_u64_, host_va, mod_.const_u64(4ULL))),
                    mod_.emit_u_convert(t_u8, words[1]), spv::MemoryAccessMask::Aligned, align1);
    mod_.emit_store(mod_.emit_convert_u_to_ptr(t_ptr_psb_u8_, mod_.emit_i_add(t_u64_, host_va, mod_.const_u64(5ULL))),
                    mod_.emit_u_convert(t_u8, mod_.emit_shift_right_logical(t_u32_, words[1], mod_.const_u32(8u))),
                    spv::MemoryAccessMask::Aligned, align1);
    mod_.emit_branch(l_b6_m.as_id());
    mod_.emit_label_id(l_b6_m);
    mod_.emit_branch(l_end.as_id());

    mod_.emit_label_id(l_end);
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_merge);
}

bool VhMemLower::lower_st_cvt_bda(VhLowerCtx &ctx, const VhInsn &insn, uint32_t pc_index) {
    emitted_bda_store_ = true;
    const uint8_t sr = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint32_t byte_off = static_cast<uint32_t>((insn.raw >> 8) & 0xFFu);
    const uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
    const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
    const bool is_reg16 = (reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u);
    const uint32_t def_bpp = std::min<uint32_t>(vecsize * (is_reg16 ? 2u : 4u), 16u);
    const SpvId c0 = mod_.const_u32(0u);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);

    SpvId words[4] = {c0, c0, c0, c0};
    if (is_reg16) {
        const SpvId r0 = (sr < 64u) ? ctx.regs().read_gpr32(sr) : c0;
        const SpvId r1 = (sr + 1u < 64u) ? ctx.regs().read_gpr32(static_cast<uint8_t>(sr + 1u)) : c0;
        if (reg_fmt == 3u) {
            const SpvId lo = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16, std::array<SpvId, 1>{r0});
            const SpvId hi = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16, std::array<SpvId, 1>{r1});
            const uint32_t e0[1] = {0u}, e1[1] = {1u};
            words[0] = mod_.emit_bitcast(t_u32_, mod_.emit_composite_extract(t_f32, lo, e0));
            words[1] = mod_.emit_bitcast(t_u32_, mod_.emit_composite_extract(t_f32, lo, e1));
            words[2] = mod_.emit_bitcast(t_u32_, mod_.emit_composite_extract(t_f32, hi, e0));
            words[3] = mod_.emit_bitcast(t_u32_, mod_.emit_composite_extract(t_f32, hi, e1));
        } else {
            for (uint32_t c = 0u; c < 4u; ++c) {
                const SpvId srcw = (c < 2u) ? r0 : r1;
                const SpvId u16 = mod_.emit_bitwise_and(
                    t_u32_, mod_.emit_shift_right_logical(t_u32_, srcw, mod_.const_u32((c & 1u) * 16u)),
                    mod_.const_u32(0xFFFFu));
                if (reg_fmt == 5u) {
                    words[c] = mod_.emit_bitcast(
                        t_u32_,
                        mod_.emit_shift_right_arithmetic(
                            t_i32, mod_.emit_bitcast(t_i32, mod_.emit_shift_left_logical(t_u32_, u16, mod_.const_u32(16u))),
                            mod_.const_u32(16u)));
                } else {
                    words[c] = u16;
                }
            }
        }
    } else {
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (sr + r < 64u) words[r] = ctx.regs().read_gpr32(static_cast<uint8_t>(sr + r));
        }
    }

    const SpvId base_va = read_base_va64(ctx, insn);
    const SpvId lane_va = (byte_off == 0u) ? base_va : mod_.emit_i_add(t_u64_, base_va, mod_.const_u64(byte_off));
    const SpvId cvt = (insn.num_srcs >= 3u && insn.src[2] != 0xFFu)
                          ? ctx.decode_src32(insn.src[2], insn.fau_page)
                          : c0;
    if (fn_st_cvt_bda_.valid()) {
        const SpvId sc_args[8] = {
            lane_va, cvt, words[0], words[1], words[2], words[3],
            mod_.const_u32(def_bpp), mod_.const_u32(pc_index * 8u),
        };
        (void)mod_.emit_function_call(mod_.type_void(), fn_st_cvt_bda_, sc_args);
    } else {
        emit_st_cvt_bda_body(lane_va, cvt, words, mod_.const_u32(def_bpp), mod_.const_u32(pc_index * 8u));
    }
    return !mod_.oom();
}

bool VhMemLower::lower_ld_cvt_bda(VhLowerCtx &ctx, const VhInsn &insn, uint32_t pc_index) {
    const uint8_t sr = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint32_t byte_off = static_cast<uint32_t>((insn.raw >> 8) & 0xFFu);
    const uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
    const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
    const bool is_reg16 = (reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u);
    const uint32_t max_dst_regs = std::min<uint32_t>(is_reg16 ? ((vecsize + 1u) / 2u) : vecsize, 4u);
    const uint32_t def_bpp = std::min<uint32_t>(vecsize * (is_reg16 ? 2u : 4u), 16u);
    const SpvId c0 = mod_.const_u32(0u);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);

    const SpvId base_va = read_base_va64(ctx, insn);
    const SpvId lane_va = (byte_off == 0u) ? base_va : mod_.emit_i_add(t_u64_, base_va, mod_.const_u64(byte_off));
    const SpvId cvt = (insn.num_srcs >= 3u && insn.src[2] != 0xFFu)
                          ? ctx.decode_src32(insn.src[2], insn.fau_page)
                          : c0;
    const MaliCvtInfo ci = emit_decode_mali_cvt(cvt, def_bpp);
    const SpvId bpp_bad = mod_.emit_logical_or(
        t_bool_, mod_.emit_i_equal(t_bool_, ci.bpp, c0),
        mod_.emit_u_greater_than(t_bool_, ci.bpp, mod_.const_u32(16u)));
    const SpvId bpp = mod_.emit_select(t_u32_, bpp_bad, mod_.const_u32(def_bpp), ci.bpp);
    const SpvId is_synth = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u32_, cvt, mod_.const_u32(1u << 23)), c0);
    const SpvId swz12 = emit_mali_rgb_order_to_swz12(cvt);
    const SpvId apply_swz = mod_.emit_logical_and(
        t_bool_,
        mod_.emit_logical_and(t_bool_, mod_.emit_logical_not(t_bool_, is_synth),
                              mod_.emit_logical_not(t_bool_, ci.is_raw)),
        mod_.emit_i_not_equal(t_bool_, swz12, mod_.const_u32(0x688u)));
    const SpvId reg_one_bits = (reg_fmt >= 4u) ? mod_.const_u32(1u) : mod_.const_u32(0x3F800000u);

    const SpvLabelId lbl_const = mod_.alloc_label_id();
    const SpvLabelId lbl_load_check = mod_.alloc_label_id();
    const SpvLabelId lbl_mapped = mod_.alloc_label_id();
    const SpvLabelId lbl_unmapped = mod_.alloc_label_id();
    const SpvLabelId lbl_merge = mod_.alloc_label_id();
    mod_.emit_selection_merge(lbl_merge.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(ci.is_const, lbl_const.as_id(), lbl_load_check.as_id());

    mod_.emit_label_id(lbl_const);
    std::array<SpvId, 4> const_ch = {c0, c0, c0, c0};
    for (uint32_t c = 0u; c < 4u; ++c) {
        const SpvId sel = mod_.emit_bitwise_and(
            t_u32_,
            (c == 0u) ? swz12 : mod_.emit_shift_right_logical(t_u32_, swz12, mod_.const_u32(c * 3u)),
            mod_.const_u32(7u));
        const_ch[c] = mod_.emit_select(
            t_u32_, mod_.emit_i_equal(t_bool_, sel, mod_.const_u32(5u)), reg_one_bits, c0);
    }
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_load_check);
    const SpvId host_va = call_bda_translate(lane_va, pc_index * 8u, kFaultAccessRead);
    const SpvId is_mapped = mod_.emit_i_not_equal(t_bool_, host_va, mod_.const_u64(0ULL));
    const SpvLabelId lbl_inner_merge = mod_.alloc_label_id();
    mod_.emit_selection_merge(lbl_inner_merge.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_mapped, lbl_mapped.as_id(), lbl_unmapped.as_id());

    mod_.emit_label_id(lbl_mapped);
    SpvId words[4] = {c0, c0, c0, c0};
    const uint32_t align4[1] = {4u};

    const SpvId aligned_va0 = mod_.emit_bitwise_and(t_u64_, host_va, mod_.const_u64(~3ULL));
    const SpvId sub_byte0 = mod_.emit_u_convert(
        t_u32_, mod_.emit_bitwise_and(t_u64_, host_va, mod_.const_u64(3ULL)));
    const SpvId sh0 = mod_.emit_shift_left_logical(t_u32_, sub_byte0, mod_.const_u32(3u));
    const SpvId is_unaligned = mod_.emit_i_not_equal(t_bool_, sub_byte0, c0);
    const SpvId rsh_inv = mod_.emit_i_sub(t_u32_, mod_.const_u32(32u), sh0);

    auto load_unaligned_u32 = [&](SpvId base_aligned, uint32_t word_idx, SpvId bytes_needed_before,
                                  SpvLabelId *out_end_lbl = nullptr) -> SpvId {
        const SpvId eva = (word_idx == 0u)
                              ? base_aligned
                              : mod_.emit_i_add(t_u64_, base_aligned, mod_.const_u64(word_idx * 4ULL));
        const SpvId w_lo = mod_.emit_load(t_u32_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, eva),
                                          spv::MemoryAccessMask::Aligned, align4);
        const SpvId shifted_lo = mod_.emit_shift_right_logical(t_u32_, w_lo, sh0);
        const SpvId avail_in_lo = mod_.emit_i_sub(t_u32_, mod_.const_u32(4u), sub_byte0);
        const SpvId rem_bytes = mod_.emit_i_sub(t_u32_, bpp, bytes_needed_before);
        const SpvId need_hi = mod_.emit_logical_and(
            t_bool_, is_unaligned, mod_.emit_u_greater_than(t_bool_, rem_bytes, avail_in_lo));
        const SpvLabelId lh_do = mod_.alloc_label_id();
        const SpvLabelId lh_skip = mod_.alloc_label_id();
        const SpvLabelId lh_m = mod_.alloc_label_id();
        mod_.emit_selection_merge(lh_m.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(need_hi, lh_do.as_id(), lh_skip.as_id());
        mod_.emit_label_id(lh_do);
        const SpvId eva_hi = mod_.emit_i_add(t_u64_, base_aligned, mod_.const_u64((word_idx + 1u) * 4ULL));
        const SpvId w_hi = mod_.emit_load(t_u32_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, eva_hi),
                                          spv::MemoryAccessMask::Aligned, align4);
        const SpvId combined = mod_.emit_bitwise_or(
            t_u32_, shifted_lo, mod_.emit_shift_left_logical(t_u32_, w_hi, rsh_inv));
        mod_.emit_branch(lh_m.as_id());
        mod_.emit_label_id(lh_skip);
        mod_.emit_branch(lh_m.as_id());
        mod_.emit_label_id(lh_m);
        const SpvPairIdId h_ops[2] = {{combined, lh_do.as_id()}, {shifted_lo, lh_skip.as_id()}};
        if (out_end_lbl) *out_end_lbl = lh_m;
        return mod_.emit_phi(t_u32_, h_ops);
    };

    SpvLabelId lbl_mapped_end = lbl_mapped;
    const SpvId raw_w0 = load_unaligned_u32(aligned_va0, 0u, c0, &lbl_mapped_end);
    const SpvId is_b1 = mod_.emit_i_equal(t_bool_, bpp, mod_.const_u32(1u));
    const SpvId is_b2 = mod_.emit_i_equal(t_bool_, bpp, mod_.const_u32(2u));
    const SpvId is_b3 = mod_.emit_i_equal(t_bool_, bpp, mod_.const_u32(3u));
    SpvId w0 = mod_.emit_select(t_u32_, is_b1, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFu)), raw_w0);
    w0 = mod_.emit_select(t_u32_, is_b2, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFFFu)), w0);
    w0 = mod_.emit_select(t_u32_, is_b3, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFFFFFu)), w0);
    words[0] = w0;

    // Load up to 4 memory words based on decoded bpp, independent of destination register width (e.g. RGBA32F -> f16x4).
    for (uint32_t r = 1u; r < 4u; ++r) {
        const SpvId need_r = mod_.emit_u_greater_than(t_bool_, bpp, mod_.const_u32(r * 4u));
        const SpvLabelId lr_do = mod_.alloc_label_id();
        const SpvLabelId lr_skip = mod_.alloc_label_id();
        const SpvLabelId lr_m = mod_.alloc_label_id();
        mod_.emit_selection_merge(lr_m.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(need_r, lr_do.as_id(), lr_skip.as_id());
        mod_.emit_label_id(lr_do);
        SpvLabelId do_end = lr_do;
        const SpvId rw = load_unaligned_u32(aligned_va0, r, mod_.const_u32(r * 4u), &do_end);
        mod_.emit_branch(lr_m.as_id());
        mod_.emit_label_id(lr_skip);
        mod_.emit_branch(lr_m.as_id());
        mod_.emit_label_id(lr_m);
        const SpvPairIdId r_ops[2] = {{rw, do_end.as_id()}, {c0, lr_skip.as_id()}};
        words[r] = mod_.emit_phi(t_u32_, r_ops);
        lbl_mapped_end = lr_m;
    }
    const auto unpacked = emit_unpack_channels_bda(
        words, bpp, ci.unpack_mode, ci.is_int, ci.is_raw, ci.is_srgb, swz12, apply_swz,
        &lbl_mapped_end);
    mod_.emit_branch(lbl_inner_merge.as_id());

    mod_.emit_label_id(lbl_unmapped);
    mod_.emit_branch(lbl_inner_merge.as_id());

    mod_.emit_label_id(lbl_inner_merge);
    std::array<SpvId, 4> inner_ch = {c0, c0, c0, c0};
    for (uint32_t c = 0u; c < 4u; ++c) {
        const SpvPairIdId iops[2] = {{unpacked[c], lbl_mapped_end.as_id()}, {c0, lbl_unmapped.as_id()}};
        inner_ch[c] = mod_.emit_phi(t_u32_, iops);
    }
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_merge);
    std::array<SpvId, 4> ch = {c0, c0, c0, c0};
    for (uint32_t c = 0u; c < 4u; ++c) {
        const SpvPairIdId ops[2] = {{const_ch[c], lbl_const.as_id()}, {inner_ch[c], lbl_inner_merge.as_id()}};
        ch[c] = mod_.emit_phi(t_u32_, ops);
    }

    if (is_reg16) {
        for (uint32_t r = 0u; r < max_dst_regs && sr + r < 64u; ++r) {
            SpvId packed = c0;
            if (reg_fmt == 3u) {
                const SpvId lo = mod_.emit_bitcast(t_f32, ch[r * 2u]);
                const SpvId hi = (r * 2u + 1u < vecsize) ? mod_.emit_bitcast(t_f32, ch[r * 2u + 1u]) : mod_.const_f32(0.0f);
                packed = mod_.emit_glsl_ext(
                    t_u32_, spv::GLSLstd450::PackHalf2x16,
                    std::array<SpvId, 1>{mod_.emit_composite_construct(t_v2f32, std::array<SpvId, 2>{lo, hi})});
            } else {
                const SpvId lo = mod_.emit_bitwise_and(t_u32_, ch[r * 2u], mod_.const_u32(0xFFFFu));
                const SpvId hi = (r * 2u + 1u < vecsize)
                                     ? mod_.emit_shift_left_logical(
                                           t_u32_, mod_.emit_bitwise_and(t_u32_, ch[r * 2u + 1u], mod_.const_u32(0xFFFFu)),
                                           mod_.const_u32(16u))
                                     : c0;
                packed = mod_.emit_bitwise_or(t_u32_, lo, hi);
            }
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr + r), packed);
            invalidate_reg(static_cast<uint8_t>(sr + r));
        }
    } else {
        for (uint32_t r = 0u; r < max_dst_regs && sr + r < 64u; ++r) {
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr + r), ch[r]);
            invalidate_reg(static_cast<uint8_t>(sr + r));
        }
    }
    return !mod_.oom();
}


VhMemLower::TexDirEntry VhMemLower::emit_tex_dir_entry(SpvId tbl_u32, SpvId idx_u32, uint32_t key_ns_bits, SpvId mip_s32, SpvId key_ns_id) {
    TexDirEntry ent{};
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId c0_64 = mod_.const_u64(0ULL);
    if (!bda_table_buf_.valid()) {
        ent.plane_va = c0_64;
        ent.valid_va = mod_.const_bool(false);
        ent.bpp = mod_.const_u32(4u);
        ent.flags = c0;
        ent.tex_dim = c0;
        ent.width = c1;
        ent.height = c1;
        ent.row_stride = c0;
        ent.cvt_desc = c0;
        ent.slice_stride = c0;
        ent.max_z = c1;
        return ent;
    }

    SpvId key32 = mod_.emit_bitwise_or(
        t_u32_,
        mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, tbl_u32, mod_.const_u32(0x3Fu)),
                                     mod_.const_u32(24u)),
        mod_.emit_bitwise_and(t_u32_, idx_u32, mod_.const_u32(0x00FFFFFFu)));
    if (key_ns_id.valid()) {
        key32 = mod_.emit_bitwise_or(
            t_u32_, key32, mod_.emit_bitwise_and(t_u32_, key_ns_id, mod_.const_u32(0xC0000000u)));
    } else if (key_ns_bits != 0u) {
        key32 = mod_.emit_bitwise_or(t_u32_, key32, mod_.const_u32(key_ns_bits & 0xC0000000u));
    }
    const SpvId tex_args[1] = {key32};
    const SpvId s0_base = mod_.emit_function_call(t_u32_, fn_tex_dir_find_slot_, tex_args);
    const SpvId c2 = mod_.const_u32(2u);
    SpvId s0 = s0_base;
    if (mip_s32.valid()) {
        const SpvId s2_base = mod_.emit_i_add(t_u32_, s0_base, c2);
        const SpvId idx21[3] = {c0, s2_base, c1};
        const SpvId raw_ml = mod_.emit_load(t_u64_, mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, idx21));
        const SpvId ml_u32 = mod_.emit_bitwise_and(t_u32_, mod_.emit_u_convert(t_u32_, raw_ml), mod_.const_u32(0x1Fu));
        const SpvId has_mips = mod_.emit_u_greater_than(t_bool_, ml_u32, c1);
        const SpvTypeId t_s32 = mod_.type_int(32u, true);
        const SpvId max_mip_s = mod_.emit_bitcast(
            t_s32, mod_.emit_select(t_u32_, has_mips, mod_.emit_i_sub(t_u32_, ml_u32, c1), c0));
        const SpvId clamp_ops[3] = {mip_s32, mod_.const_i32(0), max_mip_s};
        const SpvId eff_mip = mod_.emit_bitcast(
            t_u32_, mod_.emit_glsl_ext(t_s32, spv::GLSLstd450::SClamp, clamp_ops));
        const SpvId want_mip = mod_.emit_logical_and(
            t_bool_,
            mod_.emit_i_not_equal(t_bool_, s0_base, c0),
            mod_.emit_i_not_equal(t_bool_, eff_mip, c0));
        const SpvId key32_mip = mod_.emit_bitwise_or(
            t_u32_,
            mod_.emit_bitwise_and(t_u32_, key32, mod_.const_u32(0xFF0FFFFFu)),
            mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, eff_mip, mod_.const_u32(0xFu)),
                                         mod_.const_u32(20u)));
        const SpvId mip_args[1] = {key32_mip};
        const SpvId s0_mip = mod_.emit_function_call(t_u32_, fn_tex_dir_find_slot_, mip_args);
        const SpvId use_mip = mod_.emit_logical_and(
            t_bool_, want_mip, mod_.emit_i_not_equal(t_bool_, s0_mip, c0));
        s0 = mod_.emit_select(t_u32_, use_mip, s0_mip, s0_base);
    }
    const SpvId found = mod_.emit_i_not_equal(t_bool_, s0, c0);
    const SpvId s1 = mod_.emit_i_add(t_u32_, s0, c1);
    const SpvId s2 = mod_.emit_i_add(t_u32_, s0, c2);
    const SpvId idx00[3] = {c0, s0, c0};
    const SpvId idx01[3] = {c0, s0, c1};
    const SpvId idx10[3] = {c0, s1, c0};
    const SpvId idx11[3] = {c0, s1, c1};
    const SpvId idx20[3] = {c0, s2, c0};
    const SpvId idx21[3] = {c0, s2, c1};
    const SpvId raw_w0 = mod_.emit_load(t_u64_, mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, idx00));
    const SpvId raw_va = mod_.emit_load(t_u64_, mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, idx01));
    const SpvId raw_wh = mod_.emit_load(t_u64_, mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, idx10));
    const SpvId raw_cs = mod_.emit_load(t_u64_, mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, idx11));
    const SpvId raw_zs = mod_.emit_load(t_u64_, mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, idx20));
    const SpvId raw_ms = mod_.emit_load(t_u64_, mod_.emit_access_chain(t_ptr_ssbo_u64_, bda_table_buf_, idx21));
    const SpvId phi_w0 = mod_.emit_select(t_u64_, found, raw_w0, c0_64);
    const SpvId phi_va = mod_.emit_select(t_u64_, found, raw_va, c0_64);
    const SpvId phi_wh = mod_.emit_select(t_u64_, found, raw_wh, c0_64);
    const SpvId phi_cs = mod_.emit_select(t_u64_, found, raw_cs, c0_64);
    const SpvId phi_zs = mod_.emit_select(t_u64_, found, raw_zs, c0_64);
    const SpvId phi_ms = mod_.emit_select(t_u64_, found, raw_ms, c0_64);

    ent.plane_va = phi_va;
    ent.valid_va = mod_.emit_i_not_equal(t_bool_, phi_va, c0_64);
    ent.bpp = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_w0, mod_.const_u64(48ULL))),
        mod_.const_u32(0xFFu));
    const SpvId base_flags = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_w0, mod_.const_u64(56ULL))),
        mod_.const_u32(0x7Fu));
    const SpvId is_srgb_bit = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_ms, mod_.const_u64(5ULL))),
        mod_.const_u32(1u));
    const SpvId swz12 = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_ms, mod_.const_u64(8ULL))),
        mod_.const_u32(0xFFFu));
    const SpvId swz_valid = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_ms, mod_.const_u64(6ULL))),
        mod_.const_u32(1u));
    const SpvId is_64k_bit = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_ms, mod_.const_u64(7ULL))),
        mod_.const_u32(1u));
    const SpvId is_synth_bit = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_ms, mod_.const_u64(20ULL))),
        mod_.const_u32(1u));
    ent.flags = mod_.emit_bitwise_or(
        t_u32_,
        mod_.emit_bitwise_or(
            t_u32_,
            mod_.emit_bitwise_or(t_u32_, base_flags, mod_.emit_shift_left_logical(t_u32_, is_srgb_bit, mod_.const_u32(7u))),
            mod_.emit_bitwise_or(
                t_u32_, mod_.emit_shift_left_logical(t_u32_, is_64k_bit, mod_.const_u32(21u)),
                mod_.emit_shift_left_logical(t_u32_, is_synth_bit, mod_.const_u32(22u)))),
        mod_.emit_bitwise_or(
            t_u32_, mod_.emit_shift_left_logical(t_u32_, swz12, mod_.const_u32(8u)),
            mod_.emit_shift_left_logical(t_u32_, swz_valid, mod_.const_u32(20u))));
    ent.tex_dim = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_w0, mod_.const_u64(40ULL))),
        mod_.const_u32(7u));
    ent.log2_samples = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_w0, mod_.const_u64(43ULL))),
        mod_.const_u32(7u));
    ent.width = mod_.emit_u_convert(t_u32_, phi_wh);
    ent.height = mod_.emit_u_convert(
        t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_wh, mod_.const_u64(32ULL)));
    ent.row_stride = mod_.emit_u_convert(t_u32_, phi_cs);
    ent.cvt_desc = mod_.emit_u_convert(
        t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_cs, mod_.const_u64(32ULL)));
    ent.slice_stride = mod_.emit_u_convert(t_u32_, phi_zs);
    const SpvId raw_max_z = mod_.emit_u_convert(
        t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_zs, mod_.const_u64(32ULL)));
    ent.max_z = mod_.emit_select(t_u32_, mod_.emit_i_not_equal(t_bool_, raw_max_z, c0), raw_max_z, c1);
    return ent;
}

VhMemLower::SampDirEntry VhMemLower::emit_samp_dir_lookup(SpvId smp_tbl_u32, SpvId smp_idx_u32) {
    SampDirEntry out{};
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c0_64 = mod_.const_u64(0ULL);
    if (!bda_table_buf_.valid()) {
        out.wrap_s = mod_.const_u32(9u);
        out.wrap_t = mod_.const_u32(9u);
        out.wrap_r = mod_.const_u32(9u);
        out.normalized = mod_.const_bool(true);
        out.linear_filter = mod_.const_bool(false);
        out.srgb_override = mod_.const_bool(false);
        out.compare_func = c0;
        return out;
    }

    const SpvId is_t62 = mod_.emit_i_equal(t_bool_, smp_tbl_u32, mod_.const_u32(62u));
    const SpvId eff_tbl = mod_.emit_select(t_u32_, is_t62, smp_idx_u32, smp_tbl_u32);
    const SpvId eff_idx = mod_.emit_select(t_u32_, is_t62, c0, smp_idx_u32);
    const SpvId key30 = mod_.emit_bitwise_or(
        t_u32_,
        mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, eff_tbl, mod_.const_u32(0x3Fu)),
                                     mod_.const_u32(24u)),
        mod_.emit_bitwise_and(t_u32_, eff_idx, mod_.const_u32(0x00FFFFFFu)));
    const SpvId smp_args[1] = {key30};
    const SpvId phi_w0 = mod_.emit_function_call(t_u64_, fn_samp_dir_lookup_, smp_args);

    const SpvId found = mod_.emit_i_not_equal(t_bool_, phi_w0, c0_64);
    const SpvId raw_ws = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_w0, mod_.const_u64(30ULL))),
        mod_.const_u32(0xFu));
    const SpvId raw_wt = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_w0, mod_.const_u64(34ULL))),
        mod_.const_u32(0xFu));
    const SpvId raw_wr = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_w0, mod_.const_u64(38ULL))),
        mod_.const_u32(0xFu));
    const SpvId raw_norm = mod_.emit_i_not_equal(
        t_bool_,
        mod_.emit_bitwise_and(
            t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_w0, mod_.const_u64(42ULL))),
            mod_.const_u32(1u)),
        c0);
    const SpvId raw_lin = mod_.emit_i_not_equal(
        t_bool_,
        mod_.emit_bitwise_and(
            t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_w0, mod_.const_u64(43ULL))),
            mod_.const_u32(1u)),
        c0);
    const SpvId raw_srgb_ovr = mod_.emit_i_not_equal(
        t_bool_,
        mod_.emit_bitwise_and(
            t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_w0, mod_.const_u64(44ULL))),
            mod_.const_u32(1u)),
        c0);
    const SpvId raw_cmp_func = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, phi_w0, mod_.const_u64(45ULL))),
        mod_.const_u32(7u));

    const SpvId def_wrap = mod_.const_u32(9u);
    out.wrap_s = mod_.emit_select(t_u32_, found, raw_ws, def_wrap);
    out.wrap_t = mod_.emit_select(t_u32_, found, raw_wt, def_wrap);
    out.wrap_r = mod_.emit_select(t_u32_, found, raw_wr, def_wrap);
    out.normalized = mod_.emit_select(t_bool_, found, raw_norm, mod_.const_bool(true));
    out.linear_filter = mod_.emit_select(t_bool_, found, raw_lin, mod_.const_bool(false));
    out.srgb_override = mod_.emit_select(t_bool_, found, raw_srgb_ovr, mod_.const_bool(false));
    out.compare_func = mod_.emit_select(t_u32_, found, raw_cmp_func, c0);
    return out;
}

SpvId VhMemLower::emit_wrap_coord_s32(SpvId coord_s32, SpvId dim_u32, SpvId wrap_mode_u32) {
    const SpvTypeId t_s32 = mod_.type_int(32u, true);
    const SpvId zero_s = mod_.const_i32(0);
    const SpvId one_s = mod_.const_i32(1);
    const SpvId dim_s = mod_.emit_bitcast(t_s32, dim_u32);
    const SpvId n_max_ops[2] = {dim_s, one_s};
    const SpvId n_s = mod_.emit_glsl_ext(t_s32, spv::GLSLstd450::SMax, n_max_ops);
    const SpvId n_m1 = mod_.emit_i_sub(t_s32, n_s, one_s);

    const SpvId clamp_ops[3] = {coord_s32, zero_s, n_m1};
    const SpvId clamped = mod_.emit_glsl_ext(t_s32, spv::GLSLstd450::SClamp, clamp_ops);

    /* Valhall wrap_mode 8 = Repeat: explicit non-negative remainder via OpSRem. */
    const SpvId rep_rem = mod_.emit_s_rem(t_s32, coord_s32, n_s);
    const SpvId rep = mod_.emit_select(
        t_s32, mod_.emit_s_less_than(t_bool_, rep_rem, zero_s),
        mod_.emit_i_add(t_s32, rep_rem, n_s), rep_rem);

    /* Valhall wrap_mode 12 = Mirrored Repeat over period = 2 * n_s. */
    const SpvId period = mod_.emit_i_add(t_s32, n_s, n_s);
    const SpvId mir_rem = mod_.emit_s_rem(t_s32, coord_s32, period);
    const SpvId m_mir = mod_.emit_select(
        t_s32, mod_.emit_s_less_than(t_bool_, mir_rem, zero_s),
        mod_.emit_i_add(t_s32, mir_rem, period), mir_rem);
    const SpvId period_m1 = mod_.emit_i_sub(t_s32, period, one_s);
    const SpvId mir_flip = mod_.emit_i_sub(t_s32, period_m1, m_mir);
    const SpvId mir = mod_.emit_select(t_s32, mod_.emit_s_greater_than_equal(t_bool_, m_mir, n_s), mir_flip, m_mir);

    /* Valhall wrap_mode 13 = Mirrored Clamp to Edge: mirror negatives, then clamp. */
    const SpvId neg_flip = mod_.emit_i_sub(t_s32, mod_.const_i32(-1), coord_s32);
    const SpvId mce_in = mod_.emit_select(t_s32, mod_.emit_s_less_than(t_bool_, coord_s32, zero_s), neg_flip, coord_s32);
    const SpvId mce_ops[3] = {mce_in, zero_s, n_m1};
    const SpvId mce = mod_.emit_glsl_ext(t_s32, spv::GLSLstd450::SClamp, mce_ops);

    SpvId res = clamped;
    res = mod_.emit_select(t_s32, mod_.emit_i_equal(t_bool_, wrap_mode_u32, mod_.const_u32(8u)), rep, res);
    res = mod_.emit_select(t_s32, mod_.emit_i_equal(t_bool_, wrap_mode_u32, mod_.const_u32(12u)), mir, res);
    res = mod_.emit_select(t_s32, mod_.emit_i_equal(t_bool_, wrap_mode_u32, mod_.const_u32(13u)), mce, res);
    return mod_.emit_bitcast(t_u32_, res);
}

SpvId VhMemLower::emit_interleaved_64k_offset(SpvId x_u32, SpvId y_u32, SpvId width_u32, SpvId row_stride_u32, SpvId bpp_u32) {
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId is_b1 = mod_.emit_i_equal(t_bool_, bpp_u32, c1);
    const SpvId is_b2 = mod_.emit_i_equal(t_bool_, bpp_u32, mod_.const_u32(2u));
    const SpvId is_b4 = mod_.emit_i_equal(t_bool_, bpp_u32, mod_.const_u32(4u));
    const SpvId is_b8 = mod_.emit_i_equal(t_bool_, bpp_u32, mod_.const_u32(8u));
    const SpvId wx = mod_.emit_select(
        t_u32_, mod_.emit_logical_or(t_bool_, is_b1, is_b2), mod_.const_u32(8u),
        mod_.emit_select(t_u32_, mod_.emit_logical_or(t_bool_, is_b4, is_b8), mod_.const_u32(7u), mod_.const_u32(6u)));
    const SpvId hy = mod_.emit_select(
        t_u32_, is_b1, mod_.const_u32(8u),
        mod_.emit_select(t_u32_, mod_.emit_logical_or(t_bool_, is_b2, is_b4), mod_.const_u32(7u), mod_.const_u32(6u)));
    const SpvId tw = mod_.emit_shift_left_logical(t_u32_, c1, wx);
    const SpvId th = mod_.emit_shift_left_logical(t_u32_, c1, hy);
    const SpvId lx = mod_.emit_bitwise_and(t_u32_, x_u32, mod_.emit_i_sub(t_u32_, tw, c1));
    const SpvId ly = mod_.emit_bitwise_and(t_u32_, y_u32, mod_.emit_i_sub(t_u32_, th, c1));
    const SpvId yx = mod_.emit_bitwise_xor(t_u32_, ly, lx);

    SpvId m = c0;
    for (uint32_t i = 0u; i < 6u; ++i) {
        const SpvId bi = mod_.const_u32(1u << i);
        const SpvId py_bit = mod_.emit_shift_left_logical(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, ly, bi), mod_.const_u32(i)),
            mod_.const_u32(2u * i));
        const SpvId px_bit = mod_.emit_shift_left_logical(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, bi), mod_.const_u32(i)),
            mod_.const_u32(2u * i + 1u));
        m = mod_.emit_bitwise_or(t_u32_, m, mod_.emit_bitwise_or(t_u32_, py_bit, px_bit));
    }
    const SpvId hy_ge7 = mod_.emit_u_greater_than_equal(t_bool_, hy, mod_.const_u32(7u));
    const SpvId pair6 = mod_.emit_bitwise_or(
        t_u32_,
        mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, ly, mod_.const_u32(6u)), c1), mod_.const_u32(12u)),
        mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, yx, mod_.const_u32(6u)), c1), mod_.const_u32(13u)));
    m = mod_.emit_bitwise_or(t_u32_, m, mod_.emit_select(t_u32_, hy_ge7, pair6, c0));
    const SpvId hy_ge8 = mod_.emit_i_equal(t_bool_, hy, mod_.const_u32(8u));
    const SpvId pair7 = mod_.emit_bitwise_or(
        t_u32_,
        mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, ly, mod_.const_u32(7u)), c1), mod_.const_u32(14u)),
        mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, yx, mod_.const_u32(7u)), c1), mod_.const_u32(15u)));
    m = mod_.emit_bitwise_or(t_u32_, m, mod_.emit_select(t_u32_, hy_ge8, pair7, c0));
    const SpvId wx_gt_hy = mod_.emit_u_greater_than(t_bool_, wx, hy);
    const SpvId extra_x = mod_.emit_shift_left_logical(
        t_u32_, mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, lx, hy), c1),
        mod_.emit_shift_left_logical(t_u32_, hy, c1));
    m = mod_.emit_bitwise_or(t_u32_, m, mod_.emit_select(t_u32_, wx_gt_hy, extra_x, c0));

    const SpvId tx = mod_.emit_shift_right_logical(t_u32_, x_u32, wx);
    const SpvId ty = mod_.emit_shift_right_logical(t_u32_, y_u32, hy);
    const SpvId tiles_w = mod_.emit_shift_right_logical(
        t_u32_, mod_.emit_i_add(t_u32_, width_u32, mod_.emit_i_sub(t_u32_, tw, c1)), wx);
    const SpvId def_stride = mod_.emit_shift_left_logical(t_u32_, tiles_w, mod_.const_u32(16u));
    const SpvId has_stride = mod_.emit_i_not_equal(t_bool_, row_stride_u32, c0);
    const SpvId stride_64k = mod_.emit_select(t_u32_, has_stride, row_stride_u32, def_stride);
    return mod_.emit_i_add(
        t_u64_,
        mod_.emit_i_add(
            t_u64_,
            mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, ty), mod_.emit_u_convert(t_u64_, stride_64k)),
            mod_.emit_shift_left_logical(t_u64_, mod_.emit_u_convert(t_u64_, tx), mod_.const_u64(16ULL))),
        mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, m), mod_.emit_u_convert(t_u64_, bpp_u32)));
}

SpvId VhMemLower::emit_tex_addr_from_entry(const TexDirEntry &ent, SpvId x_u32, SpvId y_u32, SpvId z_u32) {
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId c0_64 = mod_.const_u64(0ULL);

    const SpvId def_lin_stride = mod_.emit_i_mul(t_u32_, ent.width, ent.bpp);
    const SpvId has_stride = mod_.emit_i_not_equal(t_bool_, ent.row_stride, c0);
    const SpvId lin_stride = mod_.emit_select(t_u32_, has_stride, ent.row_stride, def_lin_stride);
    const SpvId lin_off = mod_.emit_i_add(
        t_u64_,
        mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, y_u32), mod_.emit_u_convert(t_u64_, lin_stride)),
        mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, x_u32), mod_.emit_u_convert(t_u64_, ent.bpp)));

    const SpvId lx = mod_.emit_bitwise_and(t_u32_, x_u32, mod_.const_u32(15u));
    const SpvId ly = mod_.emit_bitwise_and(t_u32_, y_u32, mod_.const_u32(15u));
    const SpvId yx = mod_.emit_bitwise_xor(t_u32_, ly, lx);
    const SpvId b0 = mod_.emit_bitwise_and(t_u32_, ly, c1);
    const SpvId b1 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, c1), c1);
    const SpvId b2 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, ly, mod_.const_u32(2u)), c1);
    const SpvId b3 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, mod_.const_u32(2u)), mod_.const_u32(2u));
    const SpvId b4 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, ly, mod_.const_u32(4u)), mod_.const_u32(2u));
    const SpvId b5 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, mod_.const_u32(4u)), mod_.const_u32(3u));
    const SpvId b6 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, ly, mod_.const_u32(8u)), mod_.const_u32(3u));
    const SpvId b7 = mod_.emit_shift_left_logical(t_u32_, mod_.emit_bitwise_and(t_u32_, yx, mod_.const_u32(8u)), mod_.const_u32(4u));
    SpvId u_idx = mod_.emit_bitwise_or(t_u32_, b0, b1);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b2);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b3);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b4);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b5);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b6);
    u_idx = mod_.emit_bitwise_or(t_u32_, u_idx, b7);

    const SpvId tile_bytes = mod_.emit_i_mul(t_u32_, mod_.const_u32(256u), ent.bpp);
    const SpvId tiles_w = mod_.emit_shift_right_logical(
        t_u32_, mod_.emit_i_add(t_u32_, ent.width, mod_.const_u32(15u)), mod_.const_u32(4u));
    const SpvId def_t_stride = mod_.emit_i_mul(t_u32_, tiles_w, tile_bytes);
    const SpvId t_stride = mod_.emit_select(t_u32_, has_stride, ent.row_stride, def_t_stride);
    const SpvId ty = mod_.emit_shift_right_logical(t_u32_, y_u32, mod_.const_u32(4u));
    const SpvId tx = mod_.emit_shift_right_logical(t_u32_, x_u32, mod_.const_u32(4u));
    const SpvId u_off = mod_.emit_i_add(
        t_u64_,
        mod_.emit_i_add(
            t_u64_,
            mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, ty), mod_.emit_u_convert(t_u64_, t_stride)),
            mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, tx), mod_.emit_u_convert(t_u64_, tile_bytes))),
        mod_.emit_i_mul(t_u64_, mod_.emit_u_convert(t_u64_, u_idx), mod_.emit_u_convert(t_u64_, ent.bpp)));

    const SpvId slice_off = mod_.emit_i_mul(
        t_u64_, mod_.emit_u_convert(t_u64_, z_u32), mod_.emit_u_convert(t_u64_, ent.slice_stride));
    const SpvId is_u = mod_.emit_i_not_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, ent.flags, c1), c0);
    const SpvId is_64k = mod_.emit_i_not_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, ent.flags, mod_.const_u32(1u << 21)), c0);
    const SpvId off_64k = emit_interleaved_64k_offset(x_u32, y_u32, ent.width, ent.row_stride, ent.bpp);
    const SpvId tex_2d_off = mod_.emit_select(t_u64_, is_64k, off_64k, mod_.emit_select(t_u64_, is_u, u_off, lin_off));
    const SpvId tex_off = mod_.emit_i_add(t_u64_, slice_off, tex_2d_off);
    const SpvId in_x = mod_.emit_u_less_than(t_bool_, x_u32, ent.width);
    const SpvId in_y = mod_.emit_u_less_than(t_bool_, y_u32, ent.height);
    const SpvId in_z = mod_.emit_u_less_than(t_bool_, z_u32, ent.max_z);
    const SpvId in_xy = mod_.emit_logical_and(t_bool_, in_x, in_y);
    const SpvId in_xyz = mod_.emit_logical_and(t_bool_, in_xy, in_z);
    const SpvId in_bounds = mod_.emit_logical_and(t_bool_, ent.valid_va, in_xyz);
    const SpvId raw_va = mod_.emit_i_add(t_u64_, ent.plane_va, tex_off);
    return mod_.emit_select(t_u64_, in_bounds, raw_va, c0_64);
}

std::array<SpvId, 4> VhMemLower::call_sample_texel_bda(const TexDirEntry &ent, SpvId x_u32, SpvId y_u32,
                                                       SpvId z_u32, SpvId pc_bytes_u32) {
    if (!fn_sample_texel_bda_.valid()) {
        return emit_sample_texel_bda(ent, x_u32, y_u32, z_u32, pc_bytes_u32, nullptr);
    }
    const SpvTypeId t_v4u32 = mod_.type_vector(t_u32_, 4u);
    const SpvId args[12] = {
        ent.plane_va, ent.width, ent.height, ent.max_z, ent.row_stride, ent.slice_stride,
        ent.bpp, ent.flags, x_u32, y_u32, z_u32, pc_bytes_u32,
    };
    const SpvId v = mod_.emit_function_call(t_v4u32, fn_sample_texel_bda_, args);
    std::array<SpvId, 4> out = {SpvId{0u}, SpvId{0u}, SpvId{0u}, SpvId{0u}};
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t idx[1] = {c};
        out[c] = mod_.emit_composite_extract(t_u32_, v, idx);
    }
    return out;
}

std::array<SpvId, 4> VhMemLower::emit_sample_texel_bda(const TexDirEntry &ent, SpvId x_u32, SpvId y_u32,
                                                       SpvId z_u32, SpvId pc_bytes_u32,
                                                       SpvLabelId *out_end_lbl) {
    const SpvId c0 = mod_.const_u32(0u);
    const SpvLabelId lbl_valid_desc = mod_.alloc_label_id();
    const SpvLabelId lbl_mapped = mod_.alloc_label_id();
    const SpvLabelId lbl_inner_unmapped = mod_.alloc_label_id();
    const SpvLabelId lbl_inner_merge = mod_.alloc_label_id();
    const SpvLabelId lbl_unmapped = mod_.alloc_label_id();
    const SpvLabelId lbl_merge = mod_.alloc_label_id();

    // Unbound sparse descriptor slots (plane_va == 0) and out-of-bounds texel fetches
    // (emit_tex_addr_from_entry returns 0 when x >= width, y >= height, or z >= max_z)
    // return {0,0,0,0} without recording a strict-mode BDA translation fault.
    // In-bounds non-zero unmapped addresses still trap normally.
    const SpvId guest_va = emit_tex_addr_from_entry(ent, x_u32, y_u32, z_u32);
    const SpvId valid_va = mod_.emit_i_not_equal(t_bool_, guest_va, mod_.const_u64(0ULL));
    mod_.emit_selection_merge(lbl_merge.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(valid_va, lbl_valid_desc.as_id(), lbl_unmapped.as_id());

    mod_.emit_label_id(lbl_valid_desc);
    const SpvId host_va = call_bda_translate_dyn(guest_va, pc_bytes_u32, kFaultAccessRead);
    const SpvId is_mapped = mod_.emit_i_not_equal(t_bool_, host_va, mod_.const_u64(0ULL));

    mod_.emit_selection_merge(lbl_inner_merge.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(is_mapped, lbl_mapped.as_id(), lbl_inner_unmapped.as_id());

    mod_.emit_label_id(lbl_mapped);
    SpvId words[4] = {c0, c0, c0, c0};
    const uint32_t align4[1] = {4u};

    const SpvId aligned_va0 = mod_.emit_bitwise_and(t_u64_, host_va, mod_.const_u64(~3ULL));
    const SpvId sub_byte0 = mod_.emit_u_convert(
        t_u32_, mod_.emit_bitwise_and(t_u64_, host_va, mod_.const_u64(3ULL)));
    const SpvId sh0 = mod_.emit_shift_left_logical(t_u32_, sub_byte0, mod_.const_u32(3u));
    const SpvId is_unaligned = mod_.emit_i_not_equal(t_bool_, sub_byte0, c0);
    const SpvId rsh_inv = mod_.emit_i_sub(t_u32_, mod_.const_u32(32u), sh0);
    const SpvId avail_in_lo = mod_.emit_i_sub(t_u32_, mod_.const_u32(4u), sub_byte0);

    auto load_texel_word = [&](uint32_t word_idx, SpvId bytes_before,
                               SpvLabelId *out_end_lbl = nullptr) -> SpvId {
        const SpvId eva = (word_idx == 0u)
                              ? aligned_va0
                              : mod_.emit_i_add(t_u64_, aligned_va0, mod_.const_u64(word_idx * 4ULL));
        const SpvId w_lo = mod_.emit_load(t_u32_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, eva),
                                          spv::MemoryAccessMask::Aligned, align4);
        const SpvId shifted_lo = mod_.emit_shift_right_logical(t_u32_, w_lo, sh0);
        const SpvId rem_bytes = mod_.emit_i_sub(t_u32_, ent.bpp, bytes_before);
        const SpvId need_hi = mod_.emit_logical_and(
            t_bool_, is_unaligned, mod_.emit_u_greater_than(t_bool_, rem_bytes, avail_in_lo));
        const SpvLabelId lh_do = mod_.alloc_label_id();
        const SpvLabelId lh_skip = mod_.alloc_label_id();
        const SpvLabelId lh_m = mod_.alloc_label_id();
        mod_.emit_selection_merge(lh_m.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(need_hi, lh_do.as_id(), lh_skip.as_id());
        mod_.emit_label_id(lh_do);
        const SpvId eva_hi = mod_.emit_i_add(t_u64_, aligned_va0, mod_.const_u64((word_idx + 1u) * 4ULL));
        const SpvId w_hi = mod_.emit_load(t_u32_, mod_.emit_convert_u_to_ptr(t_ptr_psb_u32_, eva_hi),
                                          spv::MemoryAccessMask::Aligned, align4);
        const SpvId combined = mod_.emit_bitwise_or(
            t_u32_, shifted_lo, mod_.emit_shift_left_logical(t_u32_, w_hi, rsh_inv));
        mod_.emit_branch(lh_m.as_id());
        mod_.emit_label_id(lh_skip);
        mod_.emit_branch(lh_m.as_id());
        mod_.emit_label_id(lh_m);
        const SpvPairIdId h_ops[2] = {{combined, lh_do.as_id()}, {shifted_lo, lh_skip.as_id()}};
        if (out_end_lbl) *out_end_lbl = lh_m;
        return mod_.emit_phi(t_u32_, h_ops);
    };

    SpvLabelId lbl_mapped_end = lbl_mapped;
    const SpvId raw_w0 = load_texel_word(0u, c0, &lbl_mapped_end);
    const SpvId is_b1 = mod_.emit_i_equal(t_bool_, ent.bpp, mod_.const_u32(1u));
    const SpvId is_b2 = mod_.emit_i_equal(t_bool_, ent.bpp, mod_.const_u32(2u));
    const SpvId is_b3 = mod_.emit_i_equal(t_bool_, ent.bpp, mod_.const_u32(3u));
    words[0] = mod_.emit_select(
        t_u32_, is_b1, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFu)),
        mod_.emit_select(t_u32_, is_b2, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFFFu)),
                         mod_.emit_select(t_u32_, is_b3, mod_.emit_bitwise_and(t_u32_, raw_w0, mod_.const_u32(0xFFFFFFu)),
                                          raw_w0)));

    for (uint32_t r = 1u; r < 4u; ++r) {
        const SpvId need_r = mod_.emit_u_greater_than(t_bool_, ent.bpp, mod_.const_u32(r * 4u));
        const SpvLabelId lr_do = mod_.alloc_label_id();
        const SpvLabelId lr_skip = mod_.alloc_label_id();
        const SpvLabelId lr_m = mod_.alloc_label_id();
        mod_.emit_selection_merge(lr_m.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(need_r, lr_do.as_id(), lr_skip.as_id());
        mod_.emit_label_id(lr_do);
        SpvLabelId do_end = lr_do;
        const SpvId wr = load_texel_word(r, mod_.const_u32(r * 4u), &do_end);
        mod_.emit_branch(lr_m.as_id());
        mod_.emit_label_id(lr_skip);
        mod_.emit_branch(lr_m.as_id());
        mod_.emit_label_id(lr_m);
        const SpvPairIdId rops[2] = {{wr, do_end.as_id()}, {c0, lr_skip.as_id()}};
        words[r] = mod_.emit_phi(t_u32_, rops);
        lbl_mapped_end = lr_m;
    }

    const SpvId is_raw_fmt = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u32_, ent.flags, mod_.const_u32(2u)), c0);
    const SpvId unpack_mode = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_shift_right_logical(t_u32_, ent.flags, mod_.const_u32(2u)), mod_.const_u32(0xFu));
    const SpvId is_int_fmt = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u32_, ent.flags, mod_.const_u32(0x40u)), c0);
    const SpvId is_srgb = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u32_, ent.flags, mod_.const_u32(0x80u)), c0);
    const SpvId swz_all = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_shift_right_logical(t_u32_, ent.flags, mod_.const_u32(8u)), mod_.const_u32(0xFFFu));
    const SpvId swz_valid = mod_.emit_i_not_equal(
        t_bool_, mod_.emit_bitwise_and(t_u32_, ent.flags, mod_.const_u32(1u << 20)), c0);
    const SpvId has_swz = mod_.emit_logical_or(
        t_bool_, swz_valid, mod_.emit_i_not_equal(t_bool_, swz_all, c0));
    const auto unpacked = emit_unpack_channels_bda(
        words, ent.bpp, unpack_mode, is_int_fmt, is_raw_fmt, is_srgb, swz_all, has_swz,
        &lbl_mapped_end);
    mod_.emit_branch(lbl_inner_merge.as_id());

    mod_.emit_label_id(lbl_inner_unmapped);
    mod_.emit_branch(lbl_inner_merge.as_id());

    mod_.emit_label_id(lbl_inner_merge);
    SpvId inner_vals[4] = {c0, c0, c0, c0};
    for (uint32_t c = 0u; c < 4u; ++c) {
        const SpvPairIdId iops[2] = {{unpacked[c], lbl_mapped_end.as_id()}, {c0, lbl_inner_unmapped.as_id()}};
        inner_vals[c] = mod_.emit_phi(t_u32_, iops);
    }
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_unmapped);
    mod_.emit_branch(lbl_merge.as_id());

    mod_.emit_label_id(lbl_merge);
    std::array<SpvId, 4> out_vals = {c0, c0, c0, c0};
    for (uint32_t c = 0u; c < 4u; ++c) {
        const SpvPairIdId ops[2] = {{inner_vals[c], lbl_inner_merge.as_id()}, {c0, lbl_unmapped.as_id()}};
        out_vals[c] = mod_.emit_phi(t_u32_, ops);
    }
    if (out_end_lbl) *out_end_lbl = lbl_merge;
    return out_vals;
}

bool VhMemLower::lower_tex_fetch_bda(VhLowerCtx &ctx, const VhInsn &insn, uint32_t pc_index,
                                     bool is_tex_single, bool is_gather) {
    const uint32_t iclass = static_cast<uint32_t>((insn.raw >> 52) & 0x1Fu);
    const bool is_var_tex = (is_tex_single || is_gather) && (iclass == 0x13u);
    const char *op_name = (insn.opcode < kVhTotalSpecs) ? kVhOpMeta[insn.opcode].name : nullptr;
    const bool is_dual = (op_name != nullptr && std::strstr(op_name, "DUAL") != nullptr);
    const uint8_t sr_in = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint8_t sr_out = is_var_tex ? sr_in : static_cast<uint8_t>((insn.raw >> 16) & 0x3Fu);
    const bool pri_w32 = is_var_tex ? (((insn.raw >> 24) & 1u) != 0u)
                                    : (((insn.raw >> 46) & 1u) != 0u);
    const bool sec_w32 = is_var_tex ? (((insn.raw >> 25) & 1u) != 0u)
                                    : (((insn.raw >> 47) & 1u) != 0u);
    uint32_t pri_wmask = static_cast<uint32_t>((insn.raw >> 22) & 0xFu);
    uint32_t pri_regs = 0u;
    uint32_t sec_wmask = 0u;
    if (is_dual) {
        const uint32_t total_regs = static_cast<uint32_t>(((insn.raw >> 36) & 7u) + 1u);
        if (is_var_tex) {
            pri_wmask = 0xFu;
            pri_regs = pri_w32 ? 4u : 2u;
        } else {
            const uint32_t pri_pop = static_cast<uint32_t>(__builtin_popcount(pri_wmask));
            pri_regs = pri_pop ? (((pri_pop - 1u) >> (pri_w32 ? 0u : 1u)) + 1u) : 0u;
        }
        const uint32_t sec_regs = (total_regs > pri_regs) ? (total_regs - pri_regs) : 0u;
        const uint32_t sec_chans = std::min<uint32_t>(4u, sec_regs << (sec_w32 ? 0u : 1u));
        sec_wmask = sec_chans ? ((1u << sec_chans) - 1u) : 0u;
    } else if (is_var_tex) {
        const uint32_t nregs = static_cast<uint32_t>(((insn.raw >> 36) & 7u) + 1u);
        const uint32_t ncomps = std::min<uint32_t>(4u, nregs << (pri_w32 ? 0u : 1u));
        pri_wmask = (1u << ncomps) - 1u;
    }
    const uint32_t dim = static_cast<uint32_t>((insn.raw >> 28) & 3u);
    const bool array_en = ((insn.raw >> 10) & 1u) != 0u;
    const bool wide = !is_dual && (((insn.raw >> 8) & 1u) != 0u);
    const SpvId c0 = mod_.const_u32(0u);

    const SpvId handle = read_base_va64(ctx, insn);
    auto decode_compact_handle = [&](SpvId h32, SpvId &out_tbl, SpvId &out_idx,
                                     SpvId &out_stbl, SpvId &out_sidx) {
        out_tbl = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, h32, mod_.const_u32(27u)), mod_.const_u32(0x1Fu));
        out_idx = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, h32, mod_.const_u32(16u)), mod_.const_u32(0x7FFu));
        out_stbl = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, h32, mod_.const_u32(11u)), mod_.const_u32(0x1Fu));
        out_sidx = mod_.emit_bitwise_and(t_u32_, h32, mod_.const_u32(0x7FFu));
    };
    SpvId tbl_u32{0u}, idx_u32{0u}, smp_tbl_u32{0u}, smp_idx_u32{0u};
    SpvId sec_tbl_u32{0u}, sec_idx_u32{0u}, sec_smp_tbl_u32{0u}, sec_smp_idx_u32{0u};
    const SpvId h_lo = mod_.emit_u_convert(t_u32_, handle);
    const SpvId h_hi = mod_.emit_u_convert(
        t_u32_, mod_.emit_shift_right_logical(t_u64_, handle, mod_.const_u64(32ULL)));
    if (wide) {
        tbl_u32 = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, h_hi, mod_.const_u32(24u)), mod_.const_u32(0x3Fu));
        idx_u32 = mod_.emit_bitwise_and(t_u32_, h_hi, mod_.const_u32(0x00FFFFFFu));
        smp_tbl_u32 = mod_.emit_bitwise_and(
            t_u32_, mod_.emit_shift_right_logical(t_u32_, h_lo, mod_.const_u32(24u)), mod_.const_u32(0x3Fu));
        smp_idx_u32 = mod_.emit_bitwise_and(t_u32_, h_lo, mod_.const_u32(0x00FFFFFFu));
    } else {
        decode_compact_handle(h_lo, tbl_u32, idx_u32, smp_tbl_u32, smp_idx_u32);
        if (is_dual) {
            decode_compact_handle(h_hi, sec_tbl_u32, sec_idx_u32, sec_smp_tbl_u32, sec_smp_idx_u32);
        }
    }

    SpvId x_val = c0;
    SpvId y_val = c0;
    SpvId z_val = c0;
    if (is_var_tex && var_in_loader_) {
        const bool is_var_buf = (((insn.raw >> 48) & 8u) == 0u);
        SpvId var_v4{};
        if (insn.num_srcs >= 3u && insn.src[2] >= 0xC0u && insn.src[2] < 0xE0u) {
            const uint32_t raw_off = VhLowerCtx::small_constant_bits(
                insn.src[2] & 0x1Fu, ctx.gpu_arch());
            const uint32_t loc = is_var_buf
                                     ? (((raw_off & 15u) != 0u) ? (16u + ((raw_off / 16u) & 15u))
                                                                : ((raw_off / 16u) & 15u))
                                     : (raw_off & 0xFu);
            var_v4 = var_in_loader_(loc);
        } else if (insn.num_srcs >= 3u && insn.src[2] != 0xFFu) {
            const SpvId raw_off = ctx.decode_src32(insn.src[2], insn.fau_page);
            SpvId loc_id = mod_.emit_bitwise_and(t_u32_, raw_off, mod_.const_u32(0xFu));
            if (is_var_buf) {
                const SpvId has_sub = mod_.emit_i_not_equal(
                    t_bool_, mod_.emit_bitwise_and(t_u32_, raw_off, mod_.const_u32(15u)), c0);
                const SpvId base_loc = mod_.emit_bitwise_and(
                    t_u32_, mod_.emit_shift_right_logical(t_u32_, raw_off, mod_.const_u32(4u)),
                    mod_.const_u32(15u));
                const SpvId hi_loc = mod_.emit_i_add(t_u32_, base_loc, mod_.const_u32(16u));
                loc_id = mod_.emit_select(t_u32_, has_sub, hi_loc, base_loc);
            }
            const SpvTypeId t_v4f32 = mod_.type_vector(mod_.type_float(32u), 4u);
            var_v4 = var_in_loader_(0u);
            for (uint32_t cand = 1u; cand < 32u; ++cand) {
                const SpvId cand_v4 = var_in_loader_(cand);
                const SpvId is_cand = mod_.emit_i_equal(t_bool_, loc_id, mod_.const_u32(cand));
                var_v4 = mod_.emit_select(t_v4f32, is_cand, cand_v4, var_v4);
            }
        } else {
            var_v4 = var_in_loader_(0u);
        }
        const SpvTypeId t_f32 = mod_.type_float(32u);
        const uint32_t c0i[1] = {0u}, c1i[1] = {1u}, c2i[1] = {2u}, c3i[1] = {3u};
        SpvId xf = mod_.emit_composite_extract(t_f32, var_v4, c0i);
        SpvId yf = (dim >= 1u) ? mod_.emit_composite_extract(t_f32, var_v4, c1i) : mod_.const_f32(0.0f);
        SpvId zf = (dim == 2u || array_en) ? mod_.emit_composite_extract(t_f32, var_v4, c2i) : mod_.const_f32(0.0f);
        const bool var_proj_en = (((insn.raw >> 9) & 1u) != 0u) && (dim != 3u);
        if (var_proj_en) {
            const uint32_t ncoords_v = (dim == 0u) ? 1u : ((dim == 1u) ? 2u : 3u);
            const uint32_t p_idx = std::min<uint32_t>(ncoords_v + (array_en ? 1u : 0u), 3u);
            const uint32_t pi[1] = {p_idx};
            const SpvId pw = mod_.emit_composite_extract(t_f32, var_v4, pi);
            const SpvId inv_p = mod_.emit_f_div(t_f32, mod_.const_f32(1.0f), pw);
            xf = mod_.emit_f_mul(t_f32, xf, inv_p);
            if (dim >= 1u) yf = mod_.emit_f_mul(t_f32, yf, inv_p);
            if (dim == 2u) zf = mod_.emit_f_mul(t_f32, zf, inv_p);
            (void)c3i;
        }
        x_val = mod_.emit_bitcast(t_u32_, xf);
        y_val = mod_.emit_bitcast(t_u32_, yf);
        z_val = mod_.emit_bitcast(t_u32_, zf);
    } else {
        x_val = (sr_in < 64u) ? ctx.regs().read_gpr32(sr_in) : c0;
        y_val = (dim >= 1u && sr_in + 1u < 64u)
                    ? ctx.regs().read_gpr32(static_cast<uint8_t>(sr_in + 1u))
                    : c0;
        if (dim == 2u || array_en) {
            const uint32_t z_reg = sr_in + ((dim == 0u) ? 1u : 2u);
            if (z_reg < 64u) {
                z_val = ctx.regs().read_gpr32(static_cast<uint8_t>(z_reg));
            }
        }
    }

    std::array<SpvId, 4> out_vals = {c0, c0, c0, c0};
    std::array<SpvId, 4> sec_out_vals = {c0, c0, c0, c0};
    SpvId fetch_is_int = mod_.const_bool(false);
    const SpvId pc_bytes = mod_.const_u32(pc_index * 8u);

    const uint32_t lod_mode = is_var_tex ? 1u : static_cast<uint32_t>((insn.raw >> 13) & 7u);
    const uint32_t ncoords = (dim == 0u) ? 1u : ((dim == 1u) ? 2u : 3u);
    const bool texel_off = !is_var_tex && (((insn.raw >> 11) & 1u) != 0u);
    const uint8_t s0 = (insn.num_srcs >= 1u) ? insn.src[0] : 0xFFu;
    const bool s0_even_pair = ((s0 & 1u) == 0u) && (s0 < 63u || (s0 >= 0x80u && s0 < 0xBFu));
    if (!is_tex_single && !is_gather) {
        SpvId sample_val = c0;
        uint32_t sr_cur = static_cast<uint32_t>(sr_in) + ncoords + (array_en ? 1u : 0u);
        if (texel_off) {
            if (sr_cur < 64u) {
                sample_val = mod_.emit_bitwise_and(
                    t_u32_,
                    mod_.emit_shift_right_logical(t_u32_, ctx.regs().read_gpr32(static_cast<uint8_t>(sr_cur)),
                                                  mod_.const_u32(16u)),
                    mod_.const_u32(0xFFu));
            }
            ++sr_cur;
        } else if (!wide) {
            sample_val = mod_.emit_bitwise_and(
                t_u32_,
                mod_.emit_u_convert(t_u32_, mod_.emit_shift_right_logical(t_u64_, handle, mod_.const_u64(40ULL))),
                mod_.const_u32(0xFFu));
        }
        SpvId mip_s32{0u};
        if (lod_mode == 4u && sr_cur < 64u) {
            const SpvTypeId t_s32 = mod_.type_int(32u, true);
            mip_s32 = mod_.emit_bitcast(t_s32, ctx.regs().read_gpr32(static_cast<uint8_t>(sr_cur)));
        }
        const TexDirEntry ent = emit_tex_dir_entry(tbl_u32, idx_u32, 0u, mip_s32);
        fetch_is_int = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u32_, ent.flags, mod_.const_u32(0x40u)), c0);
        const SpvId is_ms = mod_.emit_i_not_equal(t_bool_, ent.log2_samples, c0);
        const SpvId ms_z = mod_.emit_i_add(
            t_u32_, mod_.emit_shift_left_logical(t_u32_, z_val, ent.log2_samples), sample_val);
        const SpvId eff_z = mod_.emit_select(t_u32_, is_ms, ms_z, z_val);
        out_vals = call_sample_texel_bda(ent, x_val, y_val, eff_z, pc_bytes);
    } else if (is_gather) {
        const SpvTypeId t_f32 = mod_.type_float(32u);
        const SpvTypeId t_s32 = mod_.type_int(32u, true);
        const uint32_t gather_comp = static_cast<uint32_t>((insn.raw >> 14) & 3u);
        TexDirEntry gent = emit_tex_dir_entry(tbl_u32, idx_u32, 0u, mod_.const_i32(0));
        fetch_is_int = mod_.emit_i_not_equal(
            t_bool_, mod_.emit_bitwise_and(t_u32_, gent.flags, mod_.const_u32(0x40u)), c0);
        const SampDirEntry gsmp = emit_samp_dir_lookup(smp_tbl_u32, smp_idx_u32);
        gent.flags = mod_.emit_select(
            t_u32_, gsmp.srgb_override,
            mod_.emit_bitwise_and(t_u32_, gent.flags, mod_.const_u32(~0x80u)),
            gent.flags);
        const SpvId uf = mod_.emit_bitcast(t_f32, x_val);
        const SpvId vf = mod_.emit_bitcast(t_f32, y_val);
        const SpvId wf = mod_.emit_convert_u_to_f(t_f32, gent.width);
        const SpvId hf = mod_.emit_convert_u_to_f(t_f32, gent.height);
        const SpvId su = mod_.emit_select(t_f32, gsmp.normalized, mod_.emit_f_mul(t_f32, uf, wf), uf);
        const SpvId sv = mod_.emit_select(t_f32, gsmp.normalized, mod_.emit_f_mul(t_f32, vf, hf), vf);
        SpvId i0_s = mod_.emit_convert_f_to_s(
            t_s32, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, std::array<SpvId, 1>{mod_.emit_f_sub(t_f32, su, mod_.const_f32(0.5f))}));
        SpvId j0_s = mod_.emit_convert_f_to_s(
            t_s32, mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::Floor, std::array<SpvId, 1>{mod_.emit_f_sub(t_f32, sv, mod_.const_f32(0.5f))}));
        auto extract_s4_g = [&](SpvId word, uint32_t bit_shift) -> SpvId {
            const SpvId shl_v = mod_.emit_shift_left_logical(t_u32_, word, mod_.const_u32(28u - bit_shift));
            return mod_.emit_shift_right_arithmetic(t_s32, mod_.emit_bitcast(t_s32, shl_v), mod_.const_u32(28u));
        };
        const uint32_t g_off_reg = static_cast<uint32_t>(sr_in) + ncoords + (array_en ? 1u : 0u);
        if (texel_off && g_off_reg < 64u) {
            const SpvId ow = ctx.regs().read_gpr32(static_cast<uint8_t>(g_off_reg));
            i0_s = mod_.emit_i_add(t_s32, i0_s, extract_s4_g(ow, 0u));
            j0_s = mod_.emit_i_add(t_s32, j0_s, extract_s4_g(ow, 8u));
        } else if (!texel_off && !wide && !is_dual && s0_even_pair) {
            const SpvId raw_hi = mod_.emit_u_convert(
                t_u32_, mod_.emit_shift_right_logical(t_u64_, handle, mod_.const_u64(32ULL)));
            const SpvId hi_zero = mod_.emit_i_equal(
                t_bool_, mod_.emit_bitwise_and(t_u32_, raw_hi, mod_.const_u32(0xFFFFF000u)), c0);
            const SpvId safe_hi = mod_.emit_select(t_u32_, hi_zero, raw_hi, c0);
            i0_s = mod_.emit_i_add(t_s32, i0_s, extract_s4_g(safe_hi, 0u));
            j0_s = mod_.emit_i_add(t_s32, j0_s, extract_s4_g(safe_hi, 4u));
        }
        const SpvId wx0 = emit_wrap_coord_s32(i0_s, gent.width, gsmp.wrap_s);
        const SpvId wx1 = emit_wrap_coord_s32(mod_.emit_i_add(t_s32, i0_s, mod_.const_i32(1)), gent.width, gsmp.wrap_s);
        const SpvId wy0 = emit_wrap_coord_s32(j0_s, gent.height, gsmp.wrap_t);
        const SpvId wy1 = emit_wrap_coord_s32(mod_.emit_i_add(t_s32, j0_s, mod_.const_i32(1)), gent.height, gsmp.wrap_t);
        const SpvId z_arg = array_en ? emit_wrap_coord_s32(mod_.emit_bitcast(t_s32, z_val), gent.max_z, mod_.const_u32(9u)) : c0;
        const auto t00 = call_sample_texel_bda(gent, wx0, wy0, z_arg, pc_bytes);
        const auto t10 = call_sample_texel_bda(gent, wx1, wy0, z_arg, pc_bytes);
        const auto t11 = call_sample_texel_bda(gent, wx1, wy1, z_arg, pc_bytes);
        const auto t01 = call_sample_texel_bda(gent, wx0, wy1, z_arg, pc_bytes);
        out_vals = {t01[gather_comp], t11[gather_comp], t10[gather_comp], t00[gather_comp]};
    } else {
        const SpvTypeId t_v4u32 = mod_.type_vector(t_u32_, 4u);
        const bool compare_en = !is_var_tex && (((insn.raw >> 12) & 1u) != 0u);
        const uint32_t dim_flags = (dim & 3u) | (array_en ? 4u : 0u) | (compare_en ? 8u : 0u);
        uint32_t sr_cur = static_cast<uint32_t>(sr_in) + ncoords + (array_en ? 1u : 0u);
        SpvId dref_bits = c0;
        if (compare_en) {
            if (sr_cur < 64u) dref_bits = ctx.regs().read_gpr32(static_cast<uint8_t>(sr_cur));
            ++sr_cur;
        }
        SpvId texel_off_word = c0;
        if (texel_off) {
            if (sr_cur < 64u) texel_off_word = ctx.regs().read_gpr32(static_cast<uint8_t>(sr_cur));
            ++sr_cur;
        } else if (!is_var_tex && !wide && !is_dual && s0_even_pair) {
            // Compact src0[63:32] (even-aligned pair, bits[31:12] == 0) packs signed 4-bit
            // (dx, dy, dz) in [3:0], [7:4], [11:8]; repack to fn_tex_single_bda's 8-bit-spaced
            // layout ([3:0], [11:8], [19:16]).
            const SpvId raw_hi = mod_.emit_u_convert(
                t_u32_, mod_.emit_shift_right_logical(t_u64_, handle, mod_.const_u64(32ULL)));
            const SpvId hi_zero = mod_.emit_i_equal(
                t_bool_, mod_.emit_bitwise_and(t_u32_, raw_hi, mod_.const_u32(0xFFFFF000u)), c0);
            const SpvId safe_hi = mod_.emit_select(t_u32_, hi_zero, raw_hi, c0);
            const SpvId dx_n = mod_.emit_bitwise_and(t_u32_, safe_hi, mod_.const_u32(0xFu));
            const SpvId dy_n = mod_.emit_shift_left_logical(
                t_u32_,
                mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, safe_hi, mod_.const_u32(4u)), mod_.const_u32(0xFu)),
                mod_.const_u32(8u));
            const SpvId dz_n = mod_.emit_shift_left_logical(
                t_u32_,
                mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, safe_hi, mod_.const_u32(8u)), mod_.const_u32(0xFu)),
                mod_.const_u32(16u));
            texel_off_word = mod_.emit_bitwise_or(t_u32_, mod_.emit_bitwise_or(t_u32_, dx_n, dy_n), dz_n);
        }
        SpvId lod_bits = c0;
        if (!is_var_tex && (lod_mode == 4u || lod_mode == 5u || lod_mode == 7u) && sr_cur < 64u) {
            const SpvId raw_lod = ctx.regs().read_gpr32(static_cast<uint8_t>(sr_cur));
            if (lod_mode == 7u) {
                /* Valhall lod_mode=7 carries signed 8.8 fixed-point in low 16 bits (s16 / 256.0f). */
                const SpvTypeId t_f32 = mod_.type_float(32u);
                const SpvTypeId t_s32 = mod_.type_int(32u, true);
                const SpvId raw_s32 = mod_.emit_bitcast(t_s32, raw_lod);
                const SpvId shl16 = mod_.emit_shift_left_logical(t_s32, raw_s32, mod_.const_u32(16u));
                const SpvId s16 = mod_.emit_shift_right_arithmetic(t_s32, shl16, mod_.const_u32(16u));
                const SpvId lod_f = mod_.emit_f_mul(
                    t_f32, mod_.emit_convert_s_to_f(t_f32, s16), mod_.const_f32(1.0f / 256.0f));
                lod_bits = mod_.emit_bitcast(t_u32_, lod_f);
            } else {
                lod_bits = raw_lod;
            }
        }
        const SpvId args[12] = {
            tbl_u32, idx_u32, smp_tbl_u32, smp_idx_u32,
            x_val, y_val, z_val, mod_.const_u32(dim_flags), pc_bytes, lod_bits, texel_off_word, dref_bits,
        };
        const SpvId v = mod_.emit_function_call(t_v4u32, fn_tex_single_bda_, args);
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t ci[1] = {c};
            out_vals[c] = mod_.emit_composite_extract(t_u32_, v, ci);
        }
        if (is_dual && sec_wmask != 0u) {
            const SpvId sec_args[12] = {
                sec_tbl_u32, sec_idx_u32, sec_smp_tbl_u32, sec_smp_idx_u32,
                x_val, y_val, z_val, mod_.const_u32(dim_flags), pc_bytes, lod_bits, texel_off_word, dref_bits,
            };
            const SpvId sv = mod_.emit_function_call(t_v4u32, fn_tex_single_bda_, sec_args);
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t ci[1] = {c};
                sec_out_vals[c] = mod_.emit_composite_extract(t_u32_, sv, ci);
            }
        }
    }

    auto write_bda_tex_out = [&](uint8_t dst_sr, uint32_t wmask, bool w32,
                                 const std::array<SpvId, 4> &vals, SpvId is_int) {
        if (w32) {
            uint32_t dst_off = 0u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (((wmask >> c) & 1u) != 0u) {
                    if (dst_sr + dst_off < 64u) {
                        ctx.regs().write_gpr32(static_cast<uint8_t>(dst_sr + dst_off), vals[c]);
                        invalidate_reg(static_cast<uint8_t>(dst_sr + dst_off));
                    }
                    ++dst_off;
                }
            }
        } else {
            SpvId hvals[4] = {c0, c0, c0, c0};
            uint32_t cnt = 0u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (((wmask >> c) & 1u) != 0u) {
                    const SpvId f16 = ctx.emit_f32_bits_to_f16_bits(vals[c]);
                    const SpvId i16 = mod_.emit_bitwise_and(t_u32_, vals[c], mod_.const_u32(0xFFFFu));
                    hvals[cnt++] = mod_.emit_select(t_u32_, is_int, i16, f16);
                }
            }
            for (uint32_t r = 0u; r * 2u < cnt && dst_sr + r < 64u; ++r) {
                const SpvId lo = hvals[r * 2u];
                const SpvId hi = (r * 2u + 1u < cnt)
                                     ? mod_.emit_shift_left_logical(t_u32_, hvals[r * 2u + 1u], mod_.const_u32(16u))
                                     : c0;
                ctx.regs().write_gpr32(static_cast<uint8_t>(dst_sr + r), mod_.emit_bitwise_or(t_u32_, lo, hi));
                invalidate_reg(static_cast<uint8_t>(dst_sr + r));
            }
        }
    };
    write_bda_tex_out(sr_out, pri_wmask, pri_w32, out_vals, fetch_is_int);
    if (is_dual && sec_wmask != 0u && sr_out + pri_regs < 64u) {
        write_bda_tex_out(static_cast<uint8_t>(sr_out + pri_regs), sec_wmask, sec_w32,
                          sec_out_vals, mod_.const_bool(false));
    }
    return !mod_.oom();
}

bool VhMemLower::lower_insn(VhLowerCtx &ctx, const VhInsn &insn, uint32_t pc_index) {
    if (insn.opcode >= kVhTotalSpecs) return false;
    const VhLowerRule &rule = kVhLowerRules[insn.opcode];
    switch (rule.dispatch) {
        case VH_LDISP_MEM:
            if (rule.op == VH_LOP_LEA_BUF) return lower_lea_buf(ctx, insn);
            if (rule.op == VH_LOP_LEA_PKA) return lower_lea_pka(ctx, insn);
            if (rule.op == VH_LOP_LD_PKA) return lower_ld_pka(ctx, insn, rule, pc_index);
            if (rule.op == VH_LOP_LD_CVT && bda_table_buf_.valid()) {
                return lower_ld_cvt_bda(ctx, insn, pc_index);
            }
            if (rule.op == VH_LOP_ST_CVT && bda_table_buf_.valid()) {
                return lower_st_cvt_bda(ctx, insn, pc_index);
            }
            if (allow_bda_attr_ && bda_table_buf_.valid()) {
                if (rule.op == VH_LOP_LEA_ATTR) return lower_lea_tex_bda(ctx, insn, (rule.op_flags & 1u) != 0u, true);
                if (rule.op == VH_LOP_LD_ATTR) return lower_ld_tex_bda(ctx, insn, (rule.op_flags & 1u) != 0u, pc_index, true);
            }
            if ((is_compute_stage_ || allow_bda_tex_) && bda_table_buf_.valid()) {
                if (rule.op == VH_LOP_LEA_TEX) return lower_lea_tex_bda(ctx, insn, (rule.op_flags & 1u) != 0u, false);
                if (rule.op == VH_LOP_LD_TEX) return lower_ld_tex_bda(ctx, insn, (rule.op_flags & 1u) != 0u, pc_index, false);
                if (is_compute_stage_) {
                    if (rule.op == VH_LOP_ST_CVT) return lower_st_cvt_bda(ctx, insn, pc_index);
                    if (rule.op == VH_LOP_LD_CVT) return lower_ld_cvt_bda(ctx, insn, pc_index);
                }
            }
            if (rule.op == VH_LOP_LOAD) return lower_load(ctx, insn, rule, pc_index);
            if (rule.op == VH_LOP_STORE) return lower_store(ctx, insn, rule, pc_index);
            if (rule.op == VH_LOP_MEM_NOOP) return true;
            return false;
        case VH_LDISP_TEX:
            if (allow_bda_tex_ && bda_table_buf_.valid() &&
                (rule.op == VH_LOP_TEX_FETCH || rule.op == VH_LOP_TEX_SINGLE ||
                 rule.op == VH_LOP_TEX_OTHER || rule.op == VH_LOP_TEX_GATHER)) {
                return lower_tex_fetch_bda(ctx, insn, pc_index,
                                           rule.op == VH_LOP_TEX_SINGLE || rule.op == VH_LOP_TEX_OTHER,
                                           rule.op == VH_LOP_TEX_GATHER);
            }
            return false;
        case VH_LDISP_ATOMIC:
            return lower_atomic(ctx, insn, rule, pc_index);
        case VH_LDISP_SYNC:
            return lower_barrier(rule);
        default:
            return false;
    }
}

}  // namespace v2s
