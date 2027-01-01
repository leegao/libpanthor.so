#include "lower/vh_gfx_lower.h"

#include "valhall_spirv_lower_gen.h"

#include <algorithm>
#include <cstdio>

namespace v2s {

namespace {

uint32_t decode_ld_var_byte_off(const VhInsn &insn, const VhLowerRule &rule, uint8_t gpu_arch) noexcept {
    if ((rule.op_flags & 16u) != 0u) {
        return (gpu_arch >= 11u) ? static_cast<uint32_t>((insn.raw >> 8) & 0x7FFu)
                                 : static_cast<uint32_t>((insn.raw >> 16) & 0xFFu);
    } else if ((rule.op_flags & 4u) != 0u) {
        return static_cast<uint32_t>(((insn.raw >> 16) & 0xFu) * 16u);
    }
    return 0u;
}

uint32_t decode_ld_var_loc(const VhInsn &insn, const VhLowerRule &rule, uint8_t gpu_arch) noexcept {
    const uint32_t byte_off = decode_ld_var_byte_off(insn, rule, gpu_arch);
    return ((byte_off & 15u) != 0u) ? (16u + ((byte_off / 16u) & 15u)) : ((byte_off / 16u) & 15u);
}

bool decode_ld_var_is_flat(const VhInsn &insn, const VhLowerRule &rule) noexcept {
    const bool is_buf = (rule.op_flags & 1u) != 0u;
    const uint32_t src_fmt = is_buf ? static_cast<uint32_t>((insn.raw >> 24) & 3u) : 2u;
    return ((rule.op_flags & 2u) != 0u) || (is_buf && (src_fmt == 0u || src_fmt == 1u));
}

void scan_cfg_gfx(const VhCfg &cfg,
                  bool is_secondary,
                  VhShaderStage stage,
                  uint8_t gpu_arch,
                  bool vs_use_bda_attr,
                  VhGfxScanResult &res) noexcept {
    uint64_t idvs_pos_regs = 0ULL;
    uint64_t idvs_vary_regs = 0ULL;
    uint64_t written_regs = 0ULL;
    for (const auto &insn : cfg.insns) {
        if (insn.opcode >= kVhTotalSpecs) continue;
        const VhLowerRule &rule = kVhLowerRules[insn.opcode];
        if (rule.dispatch == VH_LDISP_MEM) {
            if (rule.op == VH_LOP_LD_ATTR) {
                if (!vs_use_bda_attr) {
                    const bool is_imm = (rule.op_flags & 1u) != 0u;
                    const uint32_t idx = is_imm ? (static_cast<uint32_t>((insn.raw >> 20) & 0xFu)) : 0u;
                    res.attr_in_loc_mask |= (1u << (idx & 0xFu));
                }
            } else if (rule.op == VH_LOP_LEA_BUF && stage == VhShaderStage::Vertex) {
                uint32_t tbl = static_cast<uint32_t>((insn.raw >> 8) & 0xFu);
                if ((tbl & 12u) == 12u) tbl |= 60u;
                const uint32_t idx = static_cast<uint32_t>((insn.raw >> 12) & 0xFu);
                const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                     : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                if (dst < 64u) {
                    idvs_pos_regs &= ~(1ULL << dst);
                    idvs_vary_regs &= ~(1ULL << dst);
                    if (tbl == 61u && idx == 0u) {
                        if (is_secondary) idvs_vary_regs |= (1ULL << dst);
                        else idvs_pos_regs |= (1ULL << dst);
                    } else if (tbl == 60u || (tbl == 61u && idx == 1u)) {
                        idvs_vary_regs |= (1ULL << dst);
                    }
                }
            } else if (rule.op == VH_LOP_STORE && stage == VhShaderStage::Vertex) {
                const bool has_s0 = (insn.num_srcs > 0u && insn.src[0] != 0xFFu && insn.src[0] < 128u);
                const uint8_t s0 = has_s0 ? static_cast<uint8_t>(insn.src[0] & 0x3Fu) : 0xFFu;
                const int32_t imm_off = static_cast<int32_t>(static_cast<int16_t>(insn.imm32 & 0xFFFFu));
                const uint32_t xfer = rule.mem_bytes ? static_cast<uint32_t>(rule.mem_bytes) : 4u;
                if (s0 < 64u && ((idvs_pos_regs >> s0) & 1ULL) != 0ULL) {
                    res.uses_st_cvt = true;
                    if (imm_off == 16 || imm_off == 64 || xfer <= 4u) {
                        res.writes_point_size = true;
                    }
                } else if (s0 < 64u && ((idvs_vary_regs >> s0) & 1ULL) != 0ULL && imm_off >= 0) {
                    res.uses_idvs_vary_buf_store = true;
                    const uint32_t boff = static_cast<uint32_t>(imm_off);
                    const uint32_t end_off = boff + xfer;
                    // Mark every full-slot (0..15, [s*16, s*16+16)) and half-slot
                    // (16..31, [s*16+8, s*16+24)) output Location whose byte interval
                    // overlaps [boff, boff + xfer). A half-slot store crossing a 16-byte
                    // boundary (e.g. STORE.i128 at imm_off=8 covering [8, 24)) feeds both
                    // half-slot Location 16 and full-slot Location 1.
                    for (uint32_t s = 0u; s < 16u; ++s) {
                        const uint32_t full_lo = s * 16u;
                        if (boff < full_lo + 16u && end_off > full_lo) {
                            res.var_out_loc_mask |= (1u << s);
                        }
                        const uint32_t half_lo = full_lo + 8u;
                        if (boff < half_lo + 16u && end_off > half_lo) {
                            res.var_out_loc_mask |= (1u << (16u + s));
                        }
                    }
                }
            } else if (rule.op == VH_LOP_ST_CVT) {
                res.uses_st_cvt = true;
                if (stage == VhShaderStage::Vertex) {
                    const uint32_t byte_off = static_cast<uint32_t>((insn.raw >> 8) & 0xFFu);
                    if (is_secondary) {
                        const uint32_t loc = ((byte_off & 15u) != 0u) ? (16u + ((byte_off / 16u) & 15u))
                                                                      : ((byte_off / 16u) & 15u);
                        res.var_out_loc_mask |= (1u << loc);
                    } else if (byte_off == 16u || byte_off == 64u) {
                        res.writes_point_size = true;
                    }
                }
            } else if (stage == VhShaderStage::Vertex && rule.op != VH_LOP_STORE) {
                const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                     : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                if (dst < 64u) {
                    uint32_t nregs = 1u;
                    if (rule.op == VH_LOP_LD_PKA || rule.op == VH_LOP_LOAD) {
                        const uint32_t sr_cnt = static_cast<uint32_t>((insn.raw >> 33) & 7u);
                        if (sr_cnt >= 1u && sr_cnt <= 4u) {
                            nregs = sr_cnt;
                        } else if (rule.mem_bytes > 0u) {
                            nregs = std::min<uint32_t>((static_cast<uint32_t>(rule.mem_bytes) + 3u) / 4u, 4u);
                        } else {
                            nregs = 4u;
                        }
                    } else if (rule.op == VH_LOP_LD_ATTR || rule.op == VH_LOP_LD_CVT ||
                               rule.op == VH_LOP_LD_TEX) {
                        const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
                        const uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
                        const bool is_16 = (reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u);
                        nregs = std::min<uint32_t>(is_16 ? ((vecsize + 1u) / 2u) : vecsize, 4u);
                    } else if (rule.op == VH_LOP_LEA_ATTR || rule.op == VH_LOP_LEA_TEX) {
                        nregs = 3u;
                    } else if (rule.op == VH_LOP_LEA_PKA) {
                        nregs = 2u;
                    }
                    for (uint32_t r = 0u; r < nregs && static_cast<uint32_t>(dst) + r < 64u; ++r) {
                        idvs_pos_regs &= ~(1ULL << (dst + r));
                        idvs_vary_regs &= ~(1ULL << (dst + r));
                    }
                }
            }
            continue;
        }
        for (uint8_t si = 0u; si < insn.num_srcs && si < 4u; ++si) {
            if (insn.src[si] < 0x80u) {
                const uint8_t reg = insn.src[si] & 0x3Fu;
                if (reg == 57u && ((written_regs >> 57) & 1ULL) == 0ULL) res.uses_primitive_id = true;
                if (reg == 58u && ((written_regs >> 58) & 1ULL) == 0ULL) res.uses_front_facing = true;
                if (reg == 59u) res.uses_frag_coord = true;
                if ((reg == 60u || reg == 61u) && ((written_regs >> reg) & 1ULL) == 0ULL) res.uses_sample_mask = true;
            }
        }
        if (insn.dst < 64u) {
            written_regs |= (1ULL << insn.dst);
            idvs_pos_regs &= ~(1ULL << insn.dst);
            idvs_vary_regs &= ~(1ULL << insn.dst);
        }
        if (rule.dispatch == VH_LDISP_CF && rule.op == VH_LOP_DISCARD) {
            res.uses_discard = true;
            continue;
        }
        if (rule.dispatch != VH_LDISP_GFX) continue;
        switch (rule.op) {
            case VH_LOP_LD_VAR: {
                const uint32_t byte_off = decode_ld_var_byte_off(insn, rule, gpu_arch);
                const bool is_buf_imm = (rule.op_flags & 16u) != 0u;
                const bool is_flat = decode_ld_var_is_flat(insn, rule);
                const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
                const bool is_f16 = (rule.op_flags & 8u) != 0u;
                const uint32_t nwords = is_f16 ? ((vecsize + 1u) / 2u) : vecsize;
                if (is_buf_imm && (byte_off & 7u) == 4u) {
                    for (uint32_t c = 0u; c < nwords; ++c) {
                        const uint32_t w = (byte_off / 4u) + c;
                        const uint32_t loc = (w / 4u) & 15u;
                        const uint8_t comp_bit = static_cast<uint8_t>(1u << (w & 3u));
                        res.var_in_loc_mask |= (1u << loc);
                        if (is_flat) {
                            res.var_in_flat_mask |= (1u << loc);
                            res.var_in_comp_flat_mask[loc] |= comp_bit;
                        } else {
                            res.var_in_comp_smooth_mask[loc] |= comp_bit;
                        }
                    }
                } else {
                    const uint32_t loc = decode_ld_var_loc(insn, rule, gpu_arch);
                    res.var_in_loc_mask |= (1u << loc);
                    const uint32_t clamped = std::min<uint32_t>(nwords, 4u);
                    const uint8_t comp_mask = static_cast<uint8_t>((1u << clamped) - 1u);
                    if (is_flat) {
                        res.var_in_flat_mask |= (1u << loc);
                        res.var_in_comp_flat_mask[loc] |= comp_mask;
                    } else {
                        res.var_in_comp_smooth_mask[loc] |= comp_mask;
                    }
                }
                break;
            }
            case VH_LOP_LD_VAR_SPECIAL:
                res.uses_frag_coord = true;
                break;
            case VH_LOP_ATEST:
                res.uses_atest = true;
                break;
            case VH_LOP_ZS_EMIT:
                if (((insn.raw >> 24) & 1u) != 0u) {
                    res.uses_frag_depth = true;
                }
                if (((insn.raw >> 25) & 1u) != 0u) {
                    res.uses_frag_stencil = true;
                }
                break;
            case VH_LOP_BLEND: {
                res.uses_blend_op = true;
                const uint32_t rt = static_cast<uint32_t>((insn.raw >> 8) & 0x7u);
                if (rt < 8u) {
                    res.blend_rt_mask |= static_cast<uint8_t>(1u << rt);
                }
                break;
            }
            case VH_LOP_ST_TILE:
                res.uses_st_tile = true;
                break;
            case VH_LOP_LD_TILE:
                res.uses_ld_tile = true;
                break;
            default:
                break;
        }
    }
}

}  // namespace

VhGfxScanResult vh_scan_gfx_usage(const VhCfg &primary_cfg,
                                  const VhCfg *secondary_cfg,
                                  VhShaderStage stage,
                                  uint8_t gpu_arch,
                                  uint32_t extra_var_in_loc_mask,
                                  bool vs_use_bda_attr) noexcept {
    VhGfxScanResult res{};
    res.var_in_loc_mask = extra_var_in_loc_mask;
    for (uint32_t loc = 0u; loc < 32u; ++loc) {
        if (((extra_var_in_loc_mask >> loc) & 1u) != 0u) {
            res.var_in_comp_smooth_mask[loc] |= 0xFu;
        }
    }
    scan_cfg_gfx(primary_cfg, false, stage, gpu_arch, vs_use_bda_attr, res);
    if (secondary_cfg) {
        scan_cfg_gfx(*secondary_cfg, true, stage, gpu_arch, vs_use_bda_attr, res);
    }
    return res;
}

bool vh_is_supported_gfx(const VhInsn &insn) noexcept {
    if (insn.opcode >= kVhTotalSpecs) return false;
    const VhLowerRule &rule = kVhLowerRules[insn.opcode];
    if (rule.dispatch == VH_LDISP_GFX) {
        return rule.op == VH_LOP_ATEST || rule.op == VH_LOP_BLEND ||
               rule.op == VH_LOP_LD_TILE || rule.op == VH_LOP_ST_TILE ||
               rule.op == VH_LOP_LD_VAR || rule.op == VH_LOP_LD_VAR_SPECIAL ||
               rule.op == VH_LOP_ZS_EMIT;
    }
    if (rule.dispatch == VH_LDISP_CF && rule.op == VH_LOP_DISCARD) {
        return true;
    }
    if (rule.dispatch == VH_LDISP_MEM) {
        return rule.op == VH_LOP_LD_ATTR || rule.op == VH_LOP_LEA_ATTR ||
               rule.op == VH_LOP_LD_CVT || rule.op == VH_LOP_ST_CVT;
    }
    return false;
}

VhGfxLower::VhGfxLower(SpvModule &mod,
                       VhShaderStage stage,
                       uint8_t gpu_arch,
                       uint32_t rt_count,
                       const VhGfxScanResult &scan,
                       bool debug_symbols,
                       bool early_fragment_tests,
                       bool idvs_screen_space_pos,
                       bool idvs_depth_clamp_enable,
                       uint32_t idvs_meta_fau_offset_words,
                       uint32_t idvs_frag_var_f16_mask,
                       uint32_t idvs_frag_var_mixed_flat_mask,
                       SpvId fau_buf,
                       SpvTypeId t_ptr_ssbo_u32,
                       uint8_t frag_rt_uint_mask,
                       const std::array<uint16_t, kMaxColorRts> &frag_rt_swizzle)
    : mod_(mod),
      stage_(stage),
      gpu_arch_(gpu_arch),
      rt_count_(std::clamp(rt_count ? rt_count : 1u, 1u, kMaxColorRts)),
      scan_(scan),
      debug_symbols_(debug_symbols),
      early_fragment_tests_(early_fragment_tests),
      idvs_screen_space_pos_(idvs_screen_space_pos),
      idvs_depth_clamp_enable_(idvs_depth_clamp_enable),
      idvs_meta_fau_offset_words_(idvs_meta_fau_offset_words),
      idvs_frag_var_f16_mask_(idvs_frag_var_f16_mask),
      idvs_frag_var_mixed_flat_mask_(idvs_frag_var_mixed_flat_mask),
      frag_rt_uint_mask_(frag_rt_uint_mask),
      frag_rt_swizzle_(frag_rt_swizzle),
      fau_buf_(fau_buf),
      t_ptr_ssbo_u32_(t_ptr_ssbo_u32) {}

void VhGfxLower::declare_stage_interface(std::vector<SpvId> &out_interface) {
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
    const SpvTypeId t_ptr_in_v4f = mod_.type_pointer(spv::StorageClass::Input, t_v4f32);
    const SpvTypeId t_ptr_out_v4f = mod_.type_pointer(spv::StorageClass::Output, t_v4f32);

    if (stage_ == VhShaderStage::Vertex) {
        SpvTypeId t_per_vert{0u};
        if (scan_.writes_point_size) {
            const SpvTypeId members[2] = {t_v4f32, t_f32};
            t_per_vert = mod_.type_struct(members, 0x56455255u);
            mod_.decorate(t_per_vert.as_id(), spv::Decoration::Block);
            mod_.member_decorate_u32(t_per_vert, 0u, spv::Decoration::BuiltIn,
                                     static_cast<uint32_t>(spv::BuiltIn::Position));
            mod_.member_decorate_u32(t_per_vert, 1u, spv::Decoration::BuiltIn,
                                     static_cast<uint32_t>(spv::BuiltIn::PointSize));
        } else {
            const SpvTypeId members[1] = {t_v4f32};
            t_per_vert = mod_.type_struct(members, 0x56455254u);
            mod_.decorate(t_per_vert.as_id(), spv::Decoration::Block);
            mod_.member_decorate_u32(t_per_vert, 0u, spv::Decoration::BuiltIn,
                                     static_cast<uint32_t>(spv::BuiltIn::Position));
        }
        const SpvTypeId t_ptr_out_pv = mod_.type_pointer(spv::StorageClass::Output, t_per_vert);
        gl_per_vertex_out_ = mod_.emit_global_variable(t_ptr_out_pv, spv::StorageClass::Output);
        if (debug_symbols_) mod_.debug_name(gl_per_vertex_out_, "gl_PerVertex");
        out_interface.push_back(gl_per_vertex_out_);

        const SpvTypeId t_ptr_in_i32 = mod_.type_pointer(spv::StorageClass::Input, t_i32);
        gl_vertex_index_in_ = mod_.emit_global_variable(t_ptr_in_i32, spv::StorageClass::Input);
        mod_.decorate_u32(gl_vertex_index_in_, spv::Decoration::BuiltIn,
                          static_cast<uint32_t>(spv::BuiltIn::VertexIndex));
        if (debug_symbols_) mod_.debug_name(gl_vertex_index_in_, "gl_VertexIndex");
        out_interface.push_back(gl_vertex_index_in_);

        gl_instance_index_in_ = mod_.emit_global_variable(t_ptr_in_i32, spv::StorageClass::Input);
        mod_.decorate_u32(gl_instance_index_in_, spv::Decoration::BuiltIn,
                          static_cast<uint32_t>(spv::BuiltIn::InstanceIndex));
        if (debug_symbols_) mod_.debug_name(gl_instance_index_in_, "gl_InstanceIndex");
        out_interface.push_back(gl_instance_index_in_);

        uint32_t eff_var_out_mask = scan_.var_out_loc_mask;
        for (uint32_t loc = 0u; loc < 16u; ++loc) {
            if (((scan_.var_out_loc_mask >> loc) & 1u) != 0u &&
                ((idvs_frag_var_mixed_flat_mask_ >> loc) & 1u) != 0u &&
                ((scan_.var_out_loc_mask >> (31u - loc)) & 1u) == 0u) {
                eff_var_out_mask |= (1u << (31u - loc));
            }
        }
        for (uint32_t loc = 0u; loc < kMaxLocations; ++loc) {
            if (((scan_.attr_in_loc_mask >> loc) & 1u) != 0u) {
                attr_in_vars_[loc] = mod_.emit_global_variable(t_ptr_in_v4f, spv::StorageClass::Input);
                mod_.decorate_u32(attr_in_vars_[loc], spv::Decoration::Location, loc);
                if (debug_symbols_) {
                    char nm[24];
                    std::snprintf(nm, sizeof(nm), "v_in_loc%u", loc);
                    mod_.debug_name(attr_in_vars_[loc], nm);
                }
                out_interface.push_back(attr_in_vars_[loc]);
            }
            if (((eff_var_out_mask >> loc) & 1u) != 0u) {
                var_out_vars_[loc] = mod_.emit_global_variable(t_ptr_out_v4f, spv::StorageClass::Output);
                mod_.decorate_u32(var_out_vars_[loc], spv::Decoration::Location, loc);
                if (debug_symbols_) {
                    char nm[24];
                    std::snprintf(nm, sizeof(nm), "v_out_loc%u", loc);
                    mod_.debug_name(var_out_vars_[loc], nm);
                }
                out_interface.push_back(var_out_vars_[loc]);
            }
        }
        if (scan_.uses_st_cvt) {
            const SpvTypeId t_ptr_priv_bool = mod_.type_pointer(spv::StorageClass::Private, mod_.type_bool());
            pos_written_var_ = mod_.emit_global_variable(t_ptr_priv_bool, spv::StorageClass::Private);
            if (debug_symbols_) mod_.debug_name(pos_written_var_, "pos_written");
            out_interface.push_back(pos_written_var_);
        }
        if (scan_.uses_idvs_vary_buf_store) {
            const SpvTypeId t_u32 = mod_.type_int(32u, false);
            const SpvTypeId t_ptr_priv_u32 = mod_.type_pointer(spv::StorageClass::Private, t_u32);
            for (uint32_t wi = 0u; wi < 64u; ++wi) {
                vary_priv_words_[wi] = mod_.emit_global_variable(t_ptr_priv_u32, spv::StorageClass::Private);
                out_interface.push_back(vary_priv_words_[wi]);
            }
        }
        return;
    }

    if (stage_ == VhShaderStage::Fragment || stage_ == VhShaderStage::Blend) {
        if (scan_.uses_frag_coord) {
            gl_frag_coord_in_ = mod_.emit_global_variable(t_ptr_in_v4f, spv::StorageClass::Input);
            mod_.decorate_u32(gl_frag_coord_in_, spv::Decoration::BuiltIn,
                              static_cast<uint32_t>(spv::BuiltIn::FragCoord));
            if (debug_symbols_) mod_.debug_name(gl_frag_coord_in_, "gl_FragCoord");
            out_interface.push_back(gl_frag_coord_in_);
        }
        if (scan_.uses_primitive_id) {
            mod_.require_capability(spv::Capability::Geometry);
            const SpvTypeId t_ptr_in_i32 = mod_.type_pointer(spv::StorageClass::Input, t_i32);
            gl_primitive_id_in_ = mod_.emit_global_variable(t_ptr_in_i32, spv::StorageClass::Input);
            mod_.decorate_u32(gl_primitive_id_in_, spv::Decoration::BuiltIn,
                              static_cast<uint32_t>(spv::BuiltIn::PrimitiveId));
            mod_.decorate(gl_primitive_id_in_, spv::Decoration::Flat);
            if (debug_symbols_) mod_.debug_name(gl_primitive_id_in_, "gl_PrimitiveID");
            out_interface.push_back(gl_primitive_id_in_);
        }
        if (scan_.uses_front_facing) {
            const SpvTypeId t_ptr_in_bool = mod_.type_pointer(spv::StorageClass::Input, mod_.type_bool());
            gl_front_facing_in_ = mod_.emit_global_variable(t_ptr_in_bool, spv::StorageClass::Input);
            mod_.decorate_u32(gl_front_facing_in_, spv::Decoration::BuiltIn,
                              static_cast<uint32_t>(spv::BuiltIn::FrontFacing));
            if (debug_symbols_) mod_.debug_name(gl_front_facing_in_, "gl_FrontFacing");
            out_interface.push_back(gl_front_facing_in_);
        }
        if (scan_.uses_sample_mask) {
            const SpvTypeId t_u32_sm = mod_.type_int(32u, false);
            const SpvTypeId t_arr1_i32 = mod_.type_array(t_i32, mod_.const_u32(1u));
            (void)t_u32_sm;
            const SpvTypeId t_ptr_in_arr1_i32 = mod_.type_pointer(spv::StorageClass::Input, t_arr1_i32);
            gl_sample_mask_in_ = mod_.emit_global_variable(t_ptr_in_arr1_i32, spv::StorageClass::Input);
            mod_.decorate_u32(gl_sample_mask_in_, spv::Decoration::BuiltIn,
                              static_cast<uint32_t>(spv::BuiltIn::SampleMask));
            if (debug_symbols_) mod_.debug_name(gl_sample_mask_in_, "gl_SampleMaskIn");
            out_interface.push_back(gl_sample_mask_in_);
        }
        for (uint32_t loc = 0u; loc < kMaxLocations; ++loc) {
            if (((scan_.var_in_loc_mask >> loc) & 1u) == 0u) continue;
            const uint8_t flat_m = scan_.var_in_comp_flat_mask[loc];
            const uint8_t smooth_m = scan_.var_in_comp_smooth_mask[loc];
            const bool split_shadow =
                (flat_m != 0u && smooth_m != 0u && loc < 16u &&
                 ((scan_.var_in_loc_mask >> (31u - loc)) & 1u) == 0u);
            var_in_vars_[loc] = mod_.emit_global_variable(t_ptr_in_v4f, spv::StorageClass::Input);
            mod_.decorate_u32(var_in_vars_[loc], spv::Decoration::Location, loc);
            if (flat_m != 0u && !split_shadow) {
                mod_.decorate(var_in_vars_[loc], spv::Decoration::Flat);
            }
            if (debug_symbols_) {
                char nm[24];
                std::snprintf(nm, sizeof(nm), "f_in_loc%u", loc);
                mod_.debug_name(var_in_vars_[loc], nm);
            }
            out_interface.push_back(var_in_vars_[loc]);
            if (split_shadow) {
                // Mirror flat components onto unused shadow Location (31 - loc) with Flat
                // decoration so smooth components on Location loc remain perspective-interpolated
                // without violating Vulkan's per-Location uniform interpolation rule.
                const SpvId sv = mod_.emit_global_variable(t_ptr_in_v4f, spv::StorageClass::Input);
                mod_.decorate_u32(sv, spv::Decoration::Location, 31u - loc);
                mod_.decorate(sv, spv::Decoration::Flat);
                if (debug_symbols_) {
                    char nm[28];
                    std::snprintf(nm, sizeof(nm), "f_in_loc%u_flat", loc);
                    mod_.debug_name(sv, nm);
                }
                var_in_flat_shadow_vars_[loc] = sv;
                out_interface.push_back(sv);
            }
        }
        const SpvTypeId t_v4u32 = mod_.type_vector(mod_.type_int(32u, false), 4u);
        const SpvTypeId t_ptr_out_v4u = mod_.type_pointer(spv::StorageClass::Output, t_v4u32);
        const bool skip_color_outs = skips_color_outputs();
        for (uint32_t rt = 0u; !skip_color_outs && rt < rt_count_; ++rt) {
            if (!rt_may_be_written(rt)) continue;
            const bool is_uint_rt = ((frag_rt_uint_mask_ >> rt) & 1u) != 0u;
            color_out_vars_[rt] = mod_.emit_global_variable(
                is_uint_rt ? t_ptr_out_v4u : t_ptr_out_v4f, spv::StorageClass::Output);
            mod_.decorate_u32(color_out_vars_[rt], spv::Decoration::Location, rt);
            if (debug_symbols_) {
                char nm[24];
                std::snprintf(nm, sizeof(nm), "f_out_rt%u", rt);
                mod_.debug_name(color_out_vars_[rt], nm);
            }
            out_interface.push_back(color_out_vars_[rt]);
        }
        if (scan_.uses_ld_tile) {
            mod_.require_capability(spv::Capability::InputAttachment);
            t_subpass_img_ = mod_.type_image(t_f32, spv::Dim::SubpassData,
                                             0u, 0u, 0u, 2u, spv::ImageFormat::Unknown);
            const SpvTypeId t_ptr_uc_subpass =
                mod_.type_pointer(spv::StorageClass::UniformConstant, t_subpass_img_);
            for (uint32_t rt = 0u; rt < rt_count_; ++rt) {
                subpass_input_vars_[rt] =
                    mod_.emit_global_variable(t_ptr_uc_subpass, spv::StorageClass::UniformConstant);
                mod_.decorate_u32(subpass_input_vars_[rt], spv::Decoration::DescriptorSet, 3u);
                mod_.decorate_u32(subpass_input_vars_[rt], spv::Decoration::Binding, 10u + rt);
                mod_.decorate_u32(subpass_input_vars_[rt], spv::Decoration::InputAttachmentIndex, rt);
                if (debug_symbols_) {
                    char nm[28];
                    std::snprintf(nm, sizeof(nm), "f_subpass_rt%u", rt);
                    mod_.debug_name(subpass_input_vars_[rt], nm);
                }
                out_interface.push_back(subpass_input_vars_[rt]);
            }
        }
        if (scan_.uses_frag_depth) {
            const SpvTypeId t_ptr_out_f32 = mod_.type_pointer(spv::StorageClass::Output, t_f32);
            gl_frag_depth_out_ = mod_.emit_global_variable(t_ptr_out_f32, spv::StorageClass::Output);
            mod_.decorate_u32(gl_frag_depth_out_, spv::Decoration::BuiltIn,
                              static_cast<uint32_t>(spv::BuiltIn::FragDepth));
            if (debug_symbols_) mod_.debug_name(gl_frag_depth_out_, "gl_FragDepth");
            out_interface.push_back(gl_frag_depth_out_);
        }
        if (scan_.uses_frag_stencil) {
            mod_.require_extension("SPV_EXT_shader_stencil_export");
            mod_.require_capability(spv::Capability::StencilExportEXT);
            const SpvTypeId t_u32_out = mod_.type_int(32u, false);
            const SpvTypeId t_ptr_out_u32 = mod_.type_pointer(spv::StorageClass::Output, t_u32_out);
            gl_frag_stencil_out_ = mod_.emit_global_variable(t_ptr_out_u32, spv::StorageClass::Output);
            mod_.decorate_u32(gl_frag_stencil_out_, spv::Decoration::BuiltIn,
                              static_cast<uint32_t>(spv::BuiltIn::FragStencilRefEXT));
            if (debug_symbols_) mod_.debug_name(gl_frag_stencil_out_, "gl_FragStencilRefEXT");
            out_interface.push_back(gl_frag_stencil_out_);
        }
        const SpvTypeId t_ptr_priv_bool = mod_.type_pointer(spv::StorageClass::Private, mod_.type_bool());
        const SpvTypeId t_ptr_priv_v4f = mod_.type_pointer(spv::StorageClass::Private, t_v4f32);
        for (uint32_t rt = 0u; rt < rt_count_; ++rt) {
            rt_color_vars_[rt] = mod_.emit_global_variable(t_ptr_priv_v4f, spv::StorageClass::Private);
            rt_written_vars_[rt] = mod_.emit_global_variable(t_ptr_priv_bool, spv::StorageClass::Private);
            if (debug_symbols_) {
                char nm[24];
                std::snprintf(nm, sizeof(nm), "rt_color_%u", rt);
                mod_.debug_name(rt_color_vars_[rt], nm);
            }
            out_interface.push_back(rt_color_vars_[rt]);
            out_interface.push_back(rt_written_vars_[rt]);
        }
        if (scan_.uses_discard || scan_.uses_atest) {
            discarded_var_ = mod_.emit_global_variable(t_ptr_priv_bool, spv::StorageClass::Private);
            if (debug_symbols_) mod_.debug_name(discarded_var_, "frag_discarded");
            out_interface.push_back(discarded_var_);
        }
    }
}

void VhGfxLower::emit_execution_modes(SpvId main_fn) {
    if (stage_ == VhShaderStage::Fragment || stage_ == VhShaderStage::Blend) {
        mod_.emit_execution_mode(main_fn, spv::ExecutionMode::OriginUpperLeft);
        if (scan_.uses_frag_depth) {
            mod_.emit_execution_mode(main_fn, spv::ExecutionMode::DepthReplacing);
        }
        if (scan_.uses_frag_stencil) {
            mod_.emit_execution_mode(main_fn, spv::ExecutionMode::StencilRefReplacingEXT);
        }
        if (!scan_.uses_frag_depth && !scan_.uses_frag_stencil && early_fragment_tests_) {
            mod_.emit_execution_mode(main_fn, spv::ExecutionMode::EarlyFragmentTests);
        }
    }
}

void VhGfxLower::emit_function_vars() {}

void VhGfxLower::init_function_state() {
    if (pos_written_var_.valid()) {
        mod_.emit_store(pos_written_var_, mod_.const_bool(false));
    }
    if (scan_.uses_idvs_vary_buf_store) {
        const SpvId c0 = mod_.const_u32(0u);
        const SpvId c1f = mod_.const_u32(0x3F800000u);
        for (uint32_t wi = 0u; wi < 64u; ++wi) {
            if (vary_priv_words_[wi].valid()) {
                mod_.emit_store(vary_priv_words_[wi], ((wi & 3u) == 3u) ? c1f : c0);
            }
        }
    }
    if (stage_ == VhShaderStage::Fragment || stage_ == VhShaderStage::Blend) {
        const SpvTypeId t_f32 = mod_.type_float(32u);
        const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
        const SpvId f0 = mod_.const_f32(0.0f);
        const SpvId f1 = mod_.const_f32(1.0f);
        const SpvId def_color = mod_.const_composite(t_v4f32, std::array<SpvId, 4>{f0, f0, f0, f1});
        for (uint32_t rt = 0u; rt < rt_count_; ++rt) {
            mod_.emit_store(rt_color_vars_[rt], def_color);
            mod_.emit_store(rt_written_vars_[rt], mod_.const_bool(false));
        }
        if (discarded_var_.valid()) {
            mod_.emit_store(discarded_var_, mod_.const_bool(false));
        }
    }
}

SpvId VhGfxLower::emit_frag_pos_xy_u32() {
    if (!gl_frag_coord_in_.valid()) return mod_.const_u32(0u);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
    const SpvId fc = mod_.emit_load(t_v4f32, gl_frag_coord_in_);
    const uint32_t c0[1] = {0u};
    const uint32_t c1[1] = {1u};
    const SpvId fx = mod_.emit_composite_extract(t_f32, fc, c0);
    const SpvId fy = mod_.emit_composite_extract(t_f32, fc, c1);
    const SpvId ux = mod_.emit_convert_f_to_u(t_u32, fx);
    const SpvId uy = mod_.emit_convert_f_to_u(t_u32, fy);
    const SpvId mask16 = mod_.const_u32(0xFFFFu);
    const SpvId lx = mod_.emit_bitwise_and(t_u32, ux, mask16);
    const SpvId ly = mod_.emit_bitwise_and(t_u32, uy, mask16);
    const SpvId ly_hi = mod_.emit_shift_left_logical(t_u32, ly, mod_.const_u32(16u));
    return mod_.emit_bitwise_or(t_u32, lx, ly_hi);
}

SpvId VhGfxLower::emit_frag_primitive_id_u32() {
    if (!gl_primitive_id_in_.valid()) return mod_.const_u32(0u);
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvId pid = mod_.emit_load(t_i32, gl_primitive_id_in_);
    return mod_.emit_bitcast(t_u32, pid);
}

SpvId VhGfxLower::emit_frag_front_facing_u32() {
    /* Valhall v9/v10/v11 PrimitiveFlags (r58): bit 0 == 0 means front-facing, 1 means back-facing. */
    if (!gl_front_facing_in_.valid()) return mod_.const_u32(0u);
    const SpvTypeId t_bool = mod_.type_bool();
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvId ff = mod_.emit_load(t_bool, gl_front_facing_in_);
    return mod_.emit_select(t_u32, ff, mod_.const_u32(0u), mod_.const_u32(1u));
}

SpvId VhGfxLower::emit_frag_sample_mask_u32() {
    if (!gl_sample_mask_in_.valid()) return mod_.const_u32(0x0000FFFFu);
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_ptr_in_i32 = mod_.type_pointer(spv::StorageClass::Input, t_i32);
    const SpvId idx[1] = {mod_.const_u32(0u)};
    const SpvId ptr = mod_.emit_access_chain(t_ptr_in_i32, gl_sample_mask_in_, idx);
    const SpvId sm = mod_.emit_bitcast(t_u32, mod_.emit_load(t_i32, ptr));
    return mod_.emit_bitwise_and(t_u32, sm, mod_.const_u32(0xFFFFu));
}

void VhGfxLower::emit_vertex_builtin_preloads(SpvId &out_vertex_index_u32,
                                              SpvId &out_instance_index_u32) {
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvId vi = mod_.emit_load(t_i32, gl_vertex_index_in_);
    const SpvId ii = mod_.emit_load(t_i32, gl_instance_index_in_);
    out_vertex_index_u32 = mod_.emit_bitcast(t_u32, vi);
    out_instance_index_u32 = mod_.emit_bitcast(t_u32, ii);
}

SpvId VhGfxLower::load_varying_vec4(uint32_t loc) {
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
    const uint32_t idx = loc & 0x1Fu;
    if (var_in_vars_[idx].valid()) {
        const SpvId smooth_v4 = mod_.emit_load(t_v4f32, var_in_vars_[idx]);
        if (idx < 16u && var_in_flat_shadow_vars_[idx].valid()) {
            const SpvId flat_v4 = mod_.emit_load(t_v4f32, var_in_flat_shadow_vars_[idx]);
            const uint8_t flat_m = scan_.var_in_comp_flat_mask[idx];
            std::array<SpvId, 4> cvals;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t ci[1] = {c};
                const SpvId src = (((flat_m >> c) & 1u) != 0u) ? flat_v4 : smooth_v4;
                cvals[c] = mod_.emit_composite_extract(t_f32, src, ci);
            }
            return mod_.emit_composite_construct(t_v4f32, cvals);
        }
        return smooth_v4;
    }
    const SpvId f0 = mod_.const_f32(0.0f);
    return mod_.const_composite(t_v4f32, std::array<SpvId, 4>{f0, f0, f0, mod_.const_f32(1.0f)});
}

SpvId VhGfxLower::pack_u32x4_to_v4f32(SpvId w0, SpvId w1, SpvId w2, SpvId w3) {
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
    const SpvId f0 = mod_.emit_bitcast(t_f32, w0);
    const SpvId f1 = mod_.emit_bitcast(t_f32, w1);
    const SpvId f2 = mod_.emit_bitcast(t_f32, w2);
    const SpvId f3 = mod_.emit_bitcast(t_f32, w3);
    return mod_.emit_composite_construct(t_v4f32, std::array<SpvId, 4>{f0, f1, f2, f3});
}

void VhGfxLower::store_gl_position(SpvId v4f32) {
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
    const SpvTypeId t_ptr_out_v4f = mod_.type_pointer(spv::StorageClass::Output, t_v4f32);
    const SpvId idx0[1] = {mod_.const_i32(0)};
    const SpvId pos_ptr = mod_.emit_access_chain(t_ptr_out_v4f, gl_per_vertex_out_, idx0);
    mod_.emit_store(pos_ptr, v4f32);
}

void VhGfxLower::store_gl_point_size(SpvId f32_val) {
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_ptr_out_f32 = mod_.type_pointer(spv::StorageClass::Output, t_f32);
    const SpvId idx1[1] = {mod_.const_i32(1)};
    const SpvId ps_ptr = mod_.emit_access_chain(t_ptr_out_f32, gl_per_vertex_out_, idx1);
    mod_.emit_store(ps_ptr, f32_val);
}

bool VhGfxLower::lower_insn(VhLowerCtx &ctx, const VhInsn &insn) {
    if (insn.opcode >= kVhTotalSpecs) return false;
    const VhLowerRule &rule = kVhLowerRules[insn.opcode];

    if (rule.dispatch == VH_LDISP_CF && rule.op == VH_LOP_DISCARD) {
        return lower_discard(ctx, insn);
    }
    if (rule.dispatch == VH_LDISP_MEM) {
        const bool is_imm = (rule.op_flags & 1u) != 0u;
        switch (rule.op) {
            case VH_LOP_LD_ATTR:  return lower_ld_attr(ctx, insn, false, is_imm);
            case VH_LOP_LEA_ATTR: return lower_ld_attr(ctx, insn, true, is_imm);
            case VH_LOP_ST_CVT:   return lower_st_cvt(ctx, insn);
            case VH_LOP_LD_CVT:   return lower_ld_cvt(ctx, insn);
            default:              return false;
        }
    }
    if (rule.dispatch == VH_LDISP_GFX) {
        switch (rule.op) {
            case VH_LOP_LD_VAR:         return lower_ld_var(ctx, insn, rule);
            case VH_LOP_LD_VAR_SPECIAL: return lower_ld_var_special(ctx, insn);
            case VH_LOP_ATEST:          return lower_atest(ctx, insn);
            case VH_LOP_ZS_EMIT:        return lower_zs_emit(ctx, insn);
            case VH_LOP_BLEND:          return lower_blend(ctx, insn);
            case VH_LOP_LD_TILE:        return lower_ld_tile(ctx, insn);
            case VH_LOP_ST_TILE:        return lower_st_tile(ctx, insn);
            default:                    return false;
        }
    }
    return false;
}

bool VhGfxLower::lower_ld_attr(VhLowerCtx &ctx, const VhInsn &insn, bool is_lea, bool is_imm) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    if (is_lea) {
        if (sr_reg + 2u < 64u) {
            ctx.regs().write_gpr32(sr_reg + 0u, mod_.const_u32(0u));
            ctx.regs().write_gpr32(sr_reg + 1u, mod_.const_u32(0u));
            ctx.regs().write_gpr32(sr_reg + 2u, mod_.const_u32(0u));
        }
        return !mod_.oom();
    }
    const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
    const uint32_t idx = is_imm ? (static_cast<uint32_t>((insn.raw >> 20) & 0xFu)) : 0u;
    const uint32_t loc = idx & 0xFu;
    if (stage_ == VhShaderStage::Vertex && attr_in_vars_[loc].valid()) {
        const SpvId attr_v4 = mod_.emit_load(t_v4f32, attr_in_vars_[loc]);
        for (uint32_t c = 0u; c < vecsize && sr_reg + c < 64u; ++c) {
            const uint32_t ci[1] = {c};
            const SpvId cf = mod_.emit_composite_extract(t_f32, attr_v4, ci);
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + c), mod_.emit_bitcast(t_u32, cf));
        }
    } else {
        for (uint32_t c = 0u; c < vecsize && sr_reg + c < 64u; ++c) {
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + c), mod_.const_u32(0u));
        }
    }
    return !mod_.oom();
}

bool VhGfxLower::lower_st_cvt(VhLowerCtx &ctx, const VhInsn &insn) {
    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint32_t byte_off = static_cast<uint32_t>((insn.raw >> 8) & 0xFFu);
    const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);

    SpvId w[4] = {
        (vecsize >= 1u && sr_reg + 0u < 64u) ? ctx.regs().read_gpr32(sr_reg + 0u) : mod_.const_u32(0u),
        (vecsize >= 2u && sr_reg + 1u < 64u) ? ctx.regs().read_gpr32(sr_reg + 1u) : mod_.const_u32(0u),
        (vecsize >= 3u && sr_reg + 2u < 64u) ? ctx.regs().read_gpr32(sr_reg + 2u) : mod_.const_u32(0u),
        (vecsize >= 4u && sr_reg + 3u < 64u) ? ctx.regs().read_gpr32(sr_reg + 3u) : mod_.const_u32(0x3F800000u),
    };
    const SpvId v4 = pack_u32x4_to_v4f32(w[0], w[1], w[2], w[3]);

    if (stage_ == VhShaderStage::Vertex) {
        const SpvTypeId t_f32 = mod_.type_float(32u);
        const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);
        const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
        if (in_varying_pass_) {
            const uint32_t loc = ((byte_off & 15u) != 0u) ? (16u + ((byte_off / 16u) & 15u)) : ((byte_off / 16u) & 15u);
            if (var_out_vars_[loc].valid()) {
                SpvId out_v4 = v4;
                if (((idvs_frag_var_f16_mask_ >> loc) & 1u) != 0u) {
                    const SpvId lo = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                                        std::array<SpvId, 1>{w[0]});
                    const SpvId hi = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                                        std::array<SpvId, 1>{w[1]});
                    const uint32_t c0[1] = {0u};
                    const uint32_t c1[1] = {1u};
                    out_v4 = mod_.emit_composite_construct(
                        t_v4f32, std::array<SpvId, 4>{
                                     mod_.emit_composite_extract(t_f32, lo, c0),
                                     mod_.emit_composite_extract(t_f32, lo, c1),
                                     mod_.emit_composite_extract(t_f32, hi, c0),
                                     mod_.emit_composite_extract(t_f32, hi, c1)});
                }
                mod_.emit_store(var_out_vars_[loc], out_v4);
                if (loc < 16u && ((idvs_frag_var_mixed_flat_mask_ >> loc) & 1u) != 0u &&
                    var_out_vars_[31u - loc].valid() &&
                    ((scan_.var_out_loc_mask >> (31u - loc)) & 1u) == 0u) {
                    mod_.emit_store(var_out_vars_[31u - loc], out_v4);
                }
            }
        } else if ((byte_off == 16u || byte_off == 64u) && scan_.writes_point_size) {
            if (idvs_screen_space_pos_) {
                const SpvId lo = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                                    std::array<SpvId, 1>{w[0]});
                const uint32_t c0[1] = {0u};
                store_gl_point_size(mod_.emit_composite_extract(t_f32, lo, c0));
            } else {
                store_gl_point_size(mod_.emit_bitcast(t_f32, w[0]));
            }
        } else {
            emit_idvs_position_write(w);
        }
    }
    return !mod_.oom();
}

void VhGfxLower::emit_idvs_position_write(const SpvId w[4]) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
    const SpvTypeId t_bool = mod_.type_bool();
    SpvId pos_v4 = pack_u32x4_to_v4f32(w[0], w[1], w[2], w[3]);
    if (idvs_screen_space_pos_ && fau_buf_.valid() && t_ptr_ssbo_u32_.valid()) {
        auto load_meta_f32 = [&](uint32_t idx) -> SpvId {
            const SpvId idxs[2] = {mod_.const_u32(0u), mod_.const_u32(idvs_meta_fau_offset_words_ + idx)};
            const SpvId ptr = mod_.emit_access_chain(t_ptr_ssbo_u32_, fau_buf_, idxs);
            return mod_.emit_bitcast(t_f32, mod_.emit_load(t_u32, ptr));
        };
        const SpvId inv_fb_w = load_meta_f32(0u);
        const SpvId inv_fb_h = load_meta_f32(1u);
        const SpvId sx = mod_.emit_bitcast(t_f32, w[0]);
        const SpvId sy = mod_.emit_bitcast(t_f32, w[1]);
        SpvId sz = mod_.emit_bitcast(t_f32, w[2]);
        const SpvId inv_w = mod_.emit_bitcast(t_f32, w[3]);
        const SpvId clip_w = mod_.emit_f_div(t_f32, mod_.const_f32(1.0f), inv_w);
        const SpvId ndc_x = mod_.emit_f_sub(
            t_f32, mod_.emit_f_mul(t_f32, mod_.emit_f_mul(t_f32, sx, inv_fb_w), mod_.const_f32(2.0f)),
            mod_.const_f32(1.0f));
        const SpvId ndc_y = mod_.emit_f_sub(
            t_f32, mod_.emit_f_mul(t_f32, mod_.emit_f_mul(t_f32, sy, inv_fb_h), mod_.const_f32(2.0f)),
            mod_.const_f32(1.0f));
        if (!idvs_depth_clamp_enable_) {
            const SpvId lt0 = mod_.emit_f_ord_less_than(t_bool, sz, mod_.const_f32(0.0f));
            const SpvId ge_eps = mod_.emit_f_ord_greater_than_equal(t_bool, sz, mod_.const_f32(-1e-3f));
            sz = mod_.emit_select(t_f32, mod_.emit_logical_and(t_bool, lt0, ge_eps), mod_.const_f32(0.0f), sz);
            const SpvId gt1 = mod_.emit_f_ord_greater_than(t_bool, sz, mod_.const_f32(1.0f));
            const SpvId le_eps = mod_.emit_f_ord_less_than_equal(t_bool, sz, mod_.const_f32(1.001f));
            sz = mod_.emit_select(t_f32, mod_.emit_logical_and(t_bool, gt1, le_eps), mod_.const_f32(1.0f), sz);
        }
        pos_v4 = mod_.emit_composite_construct(
            t_v4f32, std::array<SpvId, 4>{
                         mod_.emit_f_mul(t_f32, ndc_x, clip_w),
                         mod_.emit_f_mul(t_f32, ndc_y, clip_w),
                         mod_.emit_f_mul(t_f32, sz, clip_w),
                         clip_w});
    }
    store_gl_position(pos_v4);
    if (pos_written_var_.valid()) {
        mod_.emit_store(pos_written_var_, mod_.const_bool(true));
    }
}

void VhGfxLower::emit_idvs_buf_store(bool is_pos_buf, uint32_t byte_off, uint32_t xfer_bytes, const SpvId words[4]) {
    if (stage_ != VhShaderStage::Vertex) return;
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);
    if (is_pos_buf) {
        if ((byte_off == 16u || byte_off == 64u || xfer_bytes <= 4u) && scan_.writes_point_size) {
            if (idvs_screen_space_pos_ || xfer_bytes == 2u) {
                const SpvId lo = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                                    std::array<SpvId, 1>{words[0]});
                const uint32_t c0[1] = {0u};
                store_gl_point_size(mod_.emit_composite_extract(t_f32, lo, c0));
            } else {
                store_gl_point_size(mod_.emit_bitcast(t_f32, words[0]));
            }
        } else if (byte_off == 0u && xfer_bytes >= 12u) {
            emit_idvs_position_write(words);
        }
        return;
    }
    if (!scan_.uses_idvs_vary_buf_store) return;
    const uint32_t nwords = std::min<uint32_t>((xfer_bytes + 3u) / 4u, 4u);
    const uint32_t base_w = byte_off / 4u;
    for (uint32_t w = 0u; w < nwords; ++w) {
        const uint32_t idx = base_w + w;
        if (idx < 64u && vary_priv_words_[idx].valid()) {
            mod_.emit_store(vary_priv_words_[idx], words[w]);
        }
    }
}

void VhGfxLower::emit_vertex_vary_flush() {
    if (stage_ != VhShaderStage::Vertex || !scan_.uses_idvs_vary_buf_store) return;
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
    for (uint32_t loc = 0u; loc < kMaxLocations; ++loc) {
        if (!var_out_vars_[loc].valid()) continue;
        // Skip flat-shadow output slots allocated solely as mirrors for (31 - loc);
        // otherwise the loop clobbers the mirrored Location (31 - loc) with uninitialized words.
        if (((scan_.var_out_loc_mask >> loc) & 1u) == 0u) continue;
        const uint32_t base_w = (loc < 16u) ? (loc * 4u) : ((loc - 16u) * 4u + 2u);
        SpvId w[4] = {mod_.const_u32(0u), mod_.const_u32(0u), mod_.const_u32(0u), mod_.const_u32(0x3F800000u)};
        // Half-slot varyings (loc >= 16, starting at byte_off = 8, 24, ...) can carry
        // vec3/vec4 values that cross a 16-byte boundary (e.g., DDK vkcube STORE.i96
        // imm_off=8 -> words 2, 3, 4). Always load up to 4 words clamped to the 64-word
        // varying shadow array so components past byte_off + 8 are never zero-truncated.
        const uint32_t cnt = 4u;
        for (uint32_t c = 0u; c < cnt; ++c) {
            if (base_w + c < 64u && vary_priv_words_[base_w + c].valid()) {
                w[c] = mod_.emit_load(t_u32, vary_priv_words_[base_w + c]);
            }
        }
        SpvId out_v4 = pack_u32x4_to_v4f32(w[0], w[1], w[2], w[3]);
        if (((idvs_frag_var_f16_mask_ >> loc) & 1u) != 0u) {
            const SpvId lo = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                                std::array<SpvId, 1>{w[0]});
            const SpvId hi = mod_.emit_glsl_ext(t_v2f32, spv::GLSLstd450::UnpackHalf2x16,
                                                std::array<SpvId, 1>{w[1]});
            const uint32_t c0[1] = {0u};
            const uint32_t c1[1] = {1u};
            out_v4 = mod_.emit_composite_construct(
                t_v4f32, std::array<SpvId, 4>{
                             mod_.emit_composite_extract(t_f32, lo, c0),
                             mod_.emit_composite_extract(t_f32, lo, c1),
                             mod_.emit_composite_extract(t_f32, hi, c0),
                             mod_.emit_composite_extract(t_f32, hi, c1)});
        }
        mod_.emit_store(var_out_vars_[loc], out_v4);
        if (loc < 16u && ((idvs_frag_var_mixed_flat_mask_ >> loc) & 1u) != 0u &&
            var_out_vars_[31u - loc].valid() &&
            ((scan_.var_out_loc_mask >> (31u - loc)) & 1u) == 0u) {
            mod_.emit_store(var_out_vars_[31u - loc], out_v4);
        }
    }
}

bool VhGfxLower::lower_ld_cvt(VhLowerCtx &ctx, const VhInsn &insn) {
    std::fprintf(stderr, "[vh_gfx] WARN: SILENT ZERO STUB lower_ld_cvt raw=0x%016llx opcode=%u\n",
                 static_cast<unsigned long long>(insn.raw), static_cast<unsigned>(insn.opcode));
    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
    for (uint32_t c = 0u; c < vecsize && sr_reg + c < 64u; ++c) {
        ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + c), mod_.const_u32(0u));
    }
    return !mod_.oom();
}

bool VhGfxLower::lower_ld_pka(VhLowerCtx &ctx, const VhInsn &insn, bool is_lea) {
    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint32_t nregs = is_lea ? 2u : 1u;
    for (uint32_t c = 0u; c < nregs && sr_reg + c < 64u; ++c) {
        ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + c), mod_.const_u32(0u));
    }
    return !mod_.oom();
}

bool VhGfxLower::lower_ld_var(VhLowerCtx &ctx, const VhInsn &insn, const VhLowerRule &rule) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);

    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const bool is_f16 = (rule.op_flags & 8u) != 0u;
    const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
    const uint32_t byte_off = decode_ld_var_byte_off(insn, rule, gpu_arch_);
    const bool is_buf_imm = (rule.op_flags & 16u) != 0u;
    if (is_buf_imm && (byte_off & 7u) == 4u && !is_f16) {
        for (uint32_t c = 0u; c < vecsize && sr_reg + c < 64u; ++c) {
            const uint32_t w = (byte_off / 4u) + c;
            const uint32_t loc = (w / 4u) & 15u;
            const uint32_t ci[1] = {w & 3u};
            const SpvId v4 = load_varying_vec4(loc);
            const SpvId cf_c = mod_.emit_composite_extract(t_f32, v4, ci);
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + c), mod_.emit_bitcast(t_u32, cf_c));
        }
        return !mod_.oom();
    }
    const uint32_t loc = decode_ld_var_loc(insn, rule, gpu_arch_);

    const SpvId v4 = load_varying_vec4(loc);
    std::array<SpvId, 4> cf;
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t ci[1] = {c};
        cf[c] = mod_.emit_composite_extract(t_f32, v4, ci);
    }

    if (is_f16) {
        const uint32_t nregs = (vecsize + 1u) / 2u;
        for (uint32_t r = 0u; r < nregs && sr_reg + r < 64u; ++r) {
            const SpvId lo = cf[r * 2u];
            const SpvId hi = (r * 2u + 1u < vecsize) ? cf[r * 2u + 1u] : mod_.const_f32(0.0f);
            const SpvId pair = mod_.emit_composite_construct(t_v2f32, std::array<SpvId, 2>{lo, hi});
            const SpvId packed = mod_.emit_glsl_ext(t_u32, spv::GLSLstd450::PackHalf2x16,
                                                    std::array<SpvId, 1>{pair});
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + r), packed);
        }
    } else {
        for (uint32_t c = 0u; c < vecsize && sr_reg + c < 64u; ++c) {
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + c), mod_.emit_bitcast(t_u32, cf[c]));
        }
    }
    return !mod_.oom();
}

bool VhGfxLower::lower_ld_var_special(VhLowerCtx &ctx, const VhInsn &insn) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);

    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint32_t var_kind = static_cast<uint32_t>((insn.raw >> 12) & 0xFu);
    const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);

    std::array<SpvId, 4> vals = {
        mod_.const_f32(0.0f), mod_.const_f32(0.0f),
        mod_.const_f32(0.0f), mod_.const_f32(1.0f),
    };
    if ((var_kind == 0u || var_kind == 2u) && gl_frag_coord_in_.valid()) {
        const SpvId fc = mod_.emit_load(t_v4f32, gl_frag_coord_in_);
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t ci[1] = {c};
            vals[c] = mod_.emit_composite_extract(t_f32, fc, ci);
        }
    } else if (var_kind == 1u) {
        vals[0] = mod_.const_f32(0.5f);
        vals[1] = mod_.const_f32(0.5f);
    } else if (var_kind == 3u && gl_frag_coord_in_.valid()) {
        const SpvId fc = mod_.emit_load(t_v4f32, gl_frag_coord_in_);
        const uint32_t ci[1] = {2u};
        vals[0] = mod_.emit_composite_extract(t_f32, fc, ci);
    }
    for (uint32_t c = 0u; c < vecsize && sr_reg + c < 64u; ++c) {
        ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + c), mod_.emit_bitcast(t_u32, vals[c]));
    }
    return !mod_.oom();
}

bool VhGfxLower::lower_discard(VhLowerCtx &ctx, const VhInsn &insn) {
    if (stage_ != VhShaderStage::Fragment && stage_ != VhShaderStage::Blend) {
        return true;
    }
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_bool = mod_.type_bool();

    SpvId a_u = ctx.decode_src32(insn.src[0], insn.fau_page);
    SpvId b_u = ctx.decode_src32(insn.src[1], insn.fau_page);
    if ((insn.abs_mask & 1u) != 0u) a_u = mod_.emit_bitwise_and(t_u32, a_u, mod_.const_u32(0x7FFFFFFFu));
    if ((insn.neg_mask & 1u) != 0u) a_u = mod_.emit_bitwise_xor(t_u32, a_u, mod_.const_u32(0x80000000u));
    if ((insn.abs_mask & 2u) != 0u) b_u = mod_.emit_bitwise_and(t_u32, b_u, mod_.const_u32(0x7FFFFFFFu));
    if ((insn.neg_mask & 2u) != 0u) b_u = mod_.emit_bitwise_xor(t_u32, b_u, mod_.const_u32(0x80000000u));
    const SpvId a = mod_.emit_bitcast(t_f32, a_u);
    const SpvId b = mod_.emit_bitcast(t_f32, b_u);

    const uint8_t cmpf = static_cast<uint8_t>((insn.raw >> 32) & 7u);
    SpvId cond = mod_.const_bool(false);
    switch (cmpf) {
        case 0u: cond = mod_.emit_f_ord_equal(t_bool, a, b); break;
        case 1u: cond = mod_.emit_f_ord_greater_than(t_bool, a, b); break;
        case 2u: cond = mod_.emit_f_ord_greater_than_equal(t_bool, a, b); break;
        case 3u: cond = mod_.emit_f_unord_not_equal(t_bool, a, b); break;
        case 4u: cond = mod_.emit_f_ord_less_than(t_bool, a, b); break;
        case 5u: cond = mod_.emit_f_ord_less_than_equal(t_bool, a, b); break;
        default: cond = mod_.const_bool(false); break;
    }

    const SpvLabelId kill_bb = mod_.alloc_label_id();
    const SpvLabelId merge_bb = mod_.alloc_label_id();
    mod_.emit_selection_merge(merge_bb.as_id(), spv::SelectionControlMask::None);
    mod_.emit_branch_conditional(cond, kill_bb.as_id(), merge_bb.as_id());

    mod_.emit_label_id(kill_bb);
    if (discarded_var_.valid()) {
        mod_.emit_store(discarded_var_, mod_.const_bool(true));
    }
    mod_.emit_demote_to_helper_invocation();
    mod_.emit_branch(merge_bb.as_id());

    mod_.emit_label_id(merge_bb);
    return !mod_.oom();
}

bool VhGfxLower::lower_atest(VhLowerCtx &ctx, const VhInsn &insn) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_bool = mod_.type_bool();

    const uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    SpvId cov = (insn.num_srcs >= 1u && insn.src[0] != 0xFFu)
                    ? ctx.decode_src32(insn.src[0], insn.fau_page)
                    : mod_.const_u32(0xFFFFu);
    if (discarded_var_.valid()) {
        const SpvId disc = mod_.emit_load(t_bool, discarded_var_);
        cov = mod_.emit_select(t_u32, disc, mod_.const_u32(0u), cov);
    }
    if (dst_reg < 64u) {
        ctx.regs().write_gpr32(dst_reg, cov);
    }

    if (stage_ == VhShaderStage::Fragment || stage_ == VhShaderStage::Blend) {
        const SpvId is_zero = mod_.emit_i_equal(t_bool,
                                                mod_.emit_bitwise_and(t_u32, cov, mod_.const_u32(0xFFFFu)),
                                                mod_.const_u32(0u));
        const SpvLabelId kill_bb = mod_.alloc_label_id();
        const SpvLabelId merge_bb = mod_.alloc_label_id();
        mod_.emit_selection_merge(merge_bb.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(is_zero, kill_bb.as_id(), merge_bb.as_id());

        mod_.emit_label_id(kill_bb);
        if (discarded_var_.valid()) {
            mod_.emit_store(discarded_var_, mod_.const_bool(true));
        }
        mod_.emit_demote_to_helper_invocation();
        mod_.emit_branch(merge_bb.as_id());

        mod_.emit_label_id(merge_bb);
    }
    return !mod_.oom();
}

bool VhGfxLower::lower_zs_emit(VhLowerCtx &ctx, const VhInsn &insn) {
    const bool emit_z = ((insn.raw >> 24) & 1u) != 0u;
    const bool emit_s = ((insn.raw >> 25) & 1u) != 0u;
    if (emit_z && gl_frag_depth_out_.valid() && insn.num_srcs >= 1u && insn.src[0] != 0xFFu) {
        const SpvTypeId t_f32 = mod_.type_float(32u);
        const SpvId z_u = ctx.decode_src32(insn.src[0], insn.fau_page);
        mod_.emit_store(gl_frag_depth_out_, mod_.emit_bitcast(t_f32, z_u));
    }
    if (emit_s && gl_frag_stencil_out_.valid() && insn.num_srcs >= 2u && insn.src[1] != 0xFFu) {
        const SpvTypeId t_u32 = mod_.type_int(32u, false);
        const SpvId s_u = mod_.emit_bitwise_and(
            t_u32, ctx.decode_src32(insn.src[1], insn.fau_page), mod_.const_u32(0xFFu));
        mod_.emit_store(gl_frag_stencil_out_, s_u);
    }
    return !mod_.oom();
}

bool VhGfxLower::lower_blend(VhLowerCtx &ctx, const VhInsn &insn) {
    if (stage_ != VhShaderStage::Fragment && stage_ != VhShaderStage::Blend) {
        return true;
    }
    /* Manual IEEE-754 binary16 unpack via emit_f16_bits_to_f32_bits avoids
     * Mesa 22.3 Lavapipe constant-folding bugs on GLSLstd450::UnpackHalf2x16
     * (which dropped the high 16-bit lane on immediate 0x3c003c00). */

    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint32_t rt = static_cast<uint32_t>((insn.raw >> 8) & 0x7u);
    const uint32_t sr_cnt = static_cast<uint32_t>((insn.raw >> 33) & 0x7u);
    if (rt >= rt_count_) return true;

    const bool is_uint_rt = ((frag_rt_uint_mask_ >> rt) & 1u) != 0u;
    SpvId color{0u};
    if (sr_cnt == 2u && !is_uint_rt) {
        const SpvTypeId t_u32 = mod_.type_int(32u, false);
        const SpvId w0 = (sr_reg + 0u < 64u) ? ctx.regs().read_gpr32(sr_reg + 0u) : mod_.const_u32(0u);
        const SpvId w1 = (sr_reg + 1u < 64u) ? ctx.regs().read_gpr32(sr_reg + 1u) : mod_.const_u32(0u);
        const SpvId mask16 = mod_.const_u32(0xFFFFu);
        const SpvId sh16 = mod_.const_u32(16u);
        const SpvId r_u = ctx.emit_f16_bits_to_f32_bits(mod_.emit_bitwise_and(t_u32, w0, mask16));
        const SpvId g_u = ctx.emit_f16_bits_to_f32_bits(mod_.emit_shift_right_logical(t_u32, w0, sh16));
        const SpvId b_u = ctx.emit_f16_bits_to_f32_bits(mod_.emit_bitwise_and(t_u32, w1, mask16));
        const SpvId a_u = ctx.emit_f16_bits_to_f32_bits(mod_.emit_shift_right_logical(t_u32, w1, sh16));
        color = pack_u32x4_to_v4f32(r_u, g_u, b_u, a_u);
    } else {
        const SpvId w0 = (sr_reg + 0u < 64u) ? ctx.regs().read_gpr32(sr_reg + 0u) : mod_.const_u32(0u);
        const SpvId w1 = ((sr_cnt == 0u || sr_cnt >= 2u || !is_uint_rt) && sr_reg + 1u < 64u)
                             ? ctx.regs().read_gpr32(sr_reg + 1u) : mod_.const_u32(0u);
        const SpvId w2 = ((sr_cnt == 0u || sr_cnt >= 3u || !is_uint_rt) && sr_reg + 2u < 64u)
                             ? ctx.regs().read_gpr32(sr_reg + 2u) : mod_.const_u32(0u);
        const SpvId w3 = ((sr_cnt == 0u || sr_cnt >= 4u || !is_uint_rt) && sr_reg + 3u < 64u)
                             ? ctx.regs().read_gpr32(sr_reg + 3u)
                             : mod_.const_u32(is_uint_rt ? 0u : 0x3F800000u);
        color = pack_u32x4_to_v4f32(w0, w1, w2, w3);
    }

    mod_.emit_store(rt_color_vars_[rt], color);
    mod_.emit_store(rt_written_vars_[rt], mod_.const_bool(true));
    return !mod_.oom();
}

SpvId VhGfxLower::decode_tile_rt_u32(VhLowerCtx &ctx, const VhInsn &insn) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    if (insn.num_srcs >= 3u && insn.src[2] != 0xFFu) {
        const SpvId cvt = ctx.decode_src32(insn.src[2], insn.fau_page);
        const SpvId shifted = mod_.emit_shift_right_logical(t_u32, cvt, mod_.const_u32(4u));
        return mod_.emit_bitwise_and(t_u32, shifted, mod_.const_u32(7u));
    }
    return mod_.const_u32(0u);
}

SpvId VhGfxLower::load_subpass_input_v4f32(uint32_t rt) {
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
    if (rt < rt_count_ && subpass_input_vars_[rt].valid() && t_subpass_img_.valid()) {
        const SpvTypeId t_i32 = mod_.type_int(32u, true);
        const SpvTypeId t_v2i32 = mod_.type_vector(t_i32, 2u);
        const SpvId zero = mod_.const_i32(0);
        const SpvId coord = mod_.const_composite(t_v2i32, std::array<SpvId, 2>{zero, zero});
        const SpvId img = mod_.emit_load(t_subpass_img_, subpass_input_vars_[rt]);
        return mod_.emit_image_read(t_v4f32, img, coord);
    }
    const SpvId f0 = mod_.const_f32(0.0f);
    return mod_.const_composite(t_v4f32, std::array<SpvId, 4>{f0, f0, f0, mod_.const_f32(1.0f)});
}

bool VhGfxLower::lower_ld_tile(VhLowerCtx &ctx, const VhInsn &insn) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_bool = mod_.type_bool();
    const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);

    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
    const uint32_t sr_cnt = static_cast<uint32_t>((insn.raw >> 33) & 0x7u);
    const uint32_t regfmt = static_cast<uint32_t>((insn.raw >> 24) & 0x7u);

    const SpvId f0 = mod_.const_f32(0.0f);
    SpvId v4 = mod_.const_composite(t_v4f32, std::array<SpvId, 4>{f0, f0, f0, mod_.const_f32(1.0f)});
    if (stage_ == VhShaderStage::Fragment || stage_ == VhShaderStage::Blend) {
        const SpvId rt_id = decode_tile_rt_u32(ctx, insn);
        for (uint32_t rt = 0u; rt < rt_count_; ++rt) {
            if (!rt_color_vars_[rt].valid()) continue;
            const SpvId stored = mod_.emit_load(t_v4f32, rt_color_vars_[rt]);
            const SpvId written = mod_.emit_load(t_bool, rt_written_vars_[rt]);
            const SpvId subpass_c = load_subpass_input_v4f32(rt);
            const SpvId rt_val = mod_.emit_select(t_v4f32, written, stored, subpass_c);
            const SpvId is_rt = mod_.emit_i_equal(t_bool, rt_id, mod_.const_u32(rt));
            v4 = mod_.emit_select(t_v4f32, is_rt, rt_val, v4);
        }
    }

    std::array<SpvId, 4> cf;
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t ci[1] = {c};
        cf[c] = mod_.emit_composite_extract(t_f32, v4, ci);
    }
    if (sr_cnt == 2u || regfmt == 3u) {
        const SpvId p0 = mod_.emit_composite_construct(t_v2f32, std::array<SpvId, 2>{cf[0], cf[1]});
        const SpvId p1 = mod_.emit_composite_construct(t_v2f32, std::array<SpvId, 2>{cf[2], cf[3]});
        if (sr_reg + 0u < 64u) {
            ctx.regs().write_gpr32(sr_reg + 0u, mod_.emit_glsl_ext(t_u32, spv::GLSLstd450::PackHalf2x16,
                                                            std::array<SpvId, 1>{p0}));
        }
        if (sr_reg + 1u < 64u) {
            ctx.regs().write_gpr32(sr_reg + 1u, mod_.emit_glsl_ext(t_u32, spv::GLSLstd450::PackHalf2x16,
                                                            std::array<SpvId, 1>{p1}));
        }
    } else {
        for (uint32_t c = 0u; c < vecsize && sr_reg + c < 64u; ++c) {
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr_reg + c), mod_.emit_bitcast(t_u32, cf[c]));
        }
    }
    return !mod_.oom();
}

bool VhGfxLower::lower_st_tile(VhLowerCtx &ctx, const VhInsn &insn) {
    if (stage_ != VhShaderStage::Fragment && stage_ != VhShaderStage::Blend) {
        return true;
    }
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_bool = mod_.type_bool();
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
    const uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const SpvId w0 = (sr_reg + 0u < 64u) ? ctx.regs().read_gpr32(sr_reg + 0u) : mod_.const_u32(0u);
    const SpvId w1 = (sr_reg + 1u < 64u) ? ctx.regs().read_gpr32(sr_reg + 1u) : mod_.const_u32(0u);
    const SpvId w2 = (sr_reg + 2u < 64u) ? ctx.regs().read_gpr32(sr_reg + 2u) : mod_.const_u32(0u);
    const SpvId w3 = (sr_reg + 3u < 64u) ? ctx.regs().read_gpr32(sr_reg + 3u) : mod_.const_u32(0x3F800000u);
    const SpvId new_color = pack_u32x4_to_v4f32(w0, w1, w2, w3);
    const SpvId rt_id = decode_tile_rt_u32(ctx, insn);

    for (uint32_t rt = 0u; rt < rt_count_; ++rt) {
        const SpvId is_rt = mod_.emit_i_equal(t_bool, rt_id, mod_.const_u32(rt));
        const SpvId cur_c = mod_.emit_load(t_v4f32, rt_color_vars_[rt]);
        const SpvId cur_w = mod_.emit_load(t_bool, rt_written_vars_[rt]);
        mod_.emit_store(rt_color_vars_[rt], mod_.emit_select(t_v4f32, is_rt, new_color, cur_c));
        mod_.emit_store(rt_written_vars_[rt], mod_.emit_select(t_bool, is_rt, mod_.const_bool(true), cur_w));
    }
    return !mod_.oom();
}

void VhGfxLower::emit_vertex_exit(SpvId r0, SpvId r1, SpvId r2, SpvId r3) {
    if (stage_ != VhShaderStage::Vertex) return;
    if (pos_written_var_.valid()) {
        const SpvTypeId t_bool = mod_.type_bool();
        const SpvId written = mod_.emit_load(t_bool, pos_written_var_);
        const SpvLabelId fallback_bb = mod_.alloc_label_id();
        const SpvLabelId merge_bb = mod_.alloc_label_id();
        mod_.emit_selection_merge(merge_bb.as_id(), spv::SelectionControlMask::None);
        mod_.emit_branch_conditional(written, merge_bb.as_id(), fallback_bb.as_id());

        mod_.emit_label_id(fallback_bb);
        store_gl_position(pack_u32x4_to_v4f32(r0, r1, r2, r3));
        mod_.emit_branch(merge_bb.as_id());

        mod_.emit_label_id(merge_bb);
    } else {
        store_gl_position(pack_u32x4_to_v4f32(r0, r1, r2, r3));
    }
}

std::array<SpvId, 4> VhGfxLower::prepare_blend_epilogue_inputs(SpvId r0, SpvId r1, SpvId r2, SpvId r3) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_bool = mod_.type_bool();
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);

    const SpvId fallback_v4 = pack_u32x4_to_v4f32(r0, r1, r2, r3);
    const SpvId stored_v4 = mod_.emit_load(t_v4f32, rt_color_vars_[0]);
    const SpvId written = mod_.emit_load(t_bool, rt_written_vars_[0]);
    const SpvId cur_v4 = mod_.emit_select(t_v4f32, written, stored_v4, fallback_v4);
    mod_.emit_store(rt_color_vars_[0], cur_v4);
    mod_.emit_store(rt_written_vars_[0], mod_.const_bool(false));

    std::array<SpvId, 4> out;
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t ci[1] = {c};
        const SpvId fc = mod_.emit_composite_extract(t_f32, cur_v4, ci);
        out[c] = mod_.emit_bitcast(t_u32, fc);
    }
    return out;
}


std::array<SpvId, 4> VhGfxLower::load_rt0_u32x4() {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);
    const SpvId cur_v4 = mod_.emit_load(t_v4f32, rt_color_vars_[0]);
    std::array<SpvId, 4> out;
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t ci[1] = {c};
        const SpvId fc = mod_.emit_composite_extract(t_f32, cur_v4, ci);
        out[c] = mod_.emit_bitcast(t_u32, fc);
    }
    return out;
}

void VhGfxLower::emit_fragment_exit(SpvId r0, SpvId r1, SpvId r2, SpvId r3, bool after_blend_epilogue) {
    if (stage_ != VhShaderStage::Fragment && stage_ != VhShaderStage::Blend) return;
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_bool = mod_.type_bool();
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);

    const SpvId fallback_v4 = pack_u32x4_to_v4f32(r0, r1, r2, r3);
    for (uint32_t rt = 0u; rt < rt_count_; ++rt) {
        if (!color_out_vars_[rt].valid()) continue;
        const SpvId stored = mod_.emit_load(t_v4f32, rt_color_vars_[rt]);
        const SpvId written = mod_.emit_load(t_bool, rt_written_vars_[rt]);
        SpvId final_c = stored;
        if (rt == 0u) {
            final_c = mod_.emit_select(t_v4f32, written, stored, fallback_v4);
            (void)after_blend_epilogue;
        } else if (subpass_input_vars_[rt].valid()) {
            const SpvId subpass_c = load_subpass_input_v4f32(rt);
            final_c = mod_.emit_select(t_v4f32, written, stored, subpass_c);
        }
        const bool is_uint_rt = ((frag_rt_uint_mask_ >> rt) & 1u) != 0u;
        const uint16_t rt_swz = (rt < kMaxColorRts && frag_rt_swizzle_[rt] != 0u)
                                    ? static_cast<uint16_t>(frag_rt_swizzle_[rt] & 0xFFFu)
                                    : 0x688u;
        if (is_uint_rt) {
            const SpvTypeId t_u32 = mod_.type_int(32u, false);
            const SpvTypeId t_v4u32 = mod_.type_vector(t_u32, 4u);
            SpvId out_u4 = mod_.emit_bitcast(t_v4u32, final_c);
            if (rt_swz != 0x688u) {
                SpvId lanes[4];
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const uint32_t sel = (rt_swz >> (c * 3u)) & 7u;
                    if (sel < 4u) {
                        const uint32_t ci[1] = {sel};
                        lanes[c] = mod_.emit_composite_extract(t_u32, out_u4, ci);
                    } else if (sel == 5u) {
                        lanes[c] = mod_.const_u32(1u);
                    } else {
                        lanes[c] = mod_.const_u32(0u);
                    }
                }
                out_u4 = mod_.emit_composite_construct(t_v4u32, lanes);
            }
            mod_.emit_store(color_out_vars_[rt], out_u4);
        } else {
            SpvId out_f4 = final_c;
            if (rt_swz != 0x688u) {
                SpvId lanes[4];
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const uint32_t sel = (rt_swz >> (c * 3u)) & 7u;
                    if (sel < 4u) {
                        const uint32_t ci[1] = {sel};
                        lanes[c] = mod_.emit_composite_extract(t_f32, out_f4, ci);
                    } else if (sel == 5u) {
                        lanes[c] = mod_.const_f32(1.0f);
                    } else {
                        lanes[c] = mod_.const_f32(0.0f);
                    }
                }
                out_f4 = mod_.emit_composite_construct(t_v4f32, lanes);
            }
            mod_.emit_store(color_out_vars_[rt], out_f4);
        }
    }
}

}  // namespace v2s
