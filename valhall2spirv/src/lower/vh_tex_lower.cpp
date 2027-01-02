#include "lower/vh_tex_lower.h"

#include "valhall_spirv_lower_gen.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace v2s {

namespace {

VhTexDimKey decode_tex_dim_key(const VhInsn &insn, uint16_t lop) noexcept {
    const uint32_t dim = static_cast<uint32_t>((insn.raw >> 28) & 3u);
    const bool array_en = ((insn.raw >> 10) & 1u) != 0;

    // SPIR-V constraints: OpImageFetch disallows Cube; OpImageGather requires 2D/Cube/Rect.
    if (lop == VH_LOP_TEX_FETCH) {
        if (dim == 3u) return VhTexDimKey::Dim2DArray;
        if (dim == 2u) return VhTexDimKey::Dim3D;
        if (dim == 0u) return array_en ? VhTexDimKey::Dim1DArray : VhTexDimKey::Dim1D;
        return array_en ? VhTexDimKey::Dim2DArray : VhTexDimKey::Dim2D;
    }
    if (lop == VH_LOP_TEX_GATHER) {
        if (dim == 3u) return array_en ? VhTexDimKey::DimCubeArray : VhTexDimKey::DimCube;
        return array_en ? VhTexDimKey::Dim2DArray : VhTexDimKey::Dim2D;
    }
    switch (dim) {
        case 0u: return array_en ? VhTexDimKey::Dim1DArray : VhTexDimKey::Dim1D;
        case 1u: return array_en ? VhTexDimKey::Dim2DArray : VhTexDimKey::Dim2D;
        case 2u: return VhTexDimKey::Dim3D;
        case 3u: return array_en ? VhTexDimKey::DimCubeArray : VhTexDimKey::DimCube;
        default: return VhTexDimKey::Dim2D;
    }
}

void dim_key_to_spv(VhTexDimKey key, spv::Dim &out_dim, uint32_t &out_arrayed) noexcept {
    switch (key) {
        case VhTexDimKey::Dim1D:        out_dim = spv::Dim::Dim1D; out_arrayed = 0u; break;
        case VhTexDimKey::Dim2D:        out_dim = spv::Dim::Dim2D; out_arrayed = 0u; break;
        case VhTexDimKey::Dim3D:        out_dim = spv::Dim::Dim3D; out_arrayed = 0u; break;
        case VhTexDimKey::DimCube:      out_dim = spv::Dim::Cube;  out_arrayed = 0u; break;
        case VhTexDimKey::Dim1DArray:   out_dim = spv::Dim::Dim1D; out_arrayed = 1u; break;
        case VhTexDimKey::Dim2DArray:   out_dim = spv::Dim::Dim2D; out_arrayed = 1u; break;
        case VhTexDimKey::DimCubeArray: out_dim = spv::Dim::Cube;  out_arrayed = 1u; break;
        default:                        out_dim = spv::Dim::Dim2D; out_arrayed = 0u; break;
    }
}

uint32_t grad_vec_width(VhTexDimKey key) noexcept {
    switch (key) {
        case VhTexDimKey::Dim1D:
        case VhTexDimKey::Dim1DArray:   return 1u;
        case VhTexDimKey::Dim2D:
        case VhTexDimKey::Dim2DArray:   return 2u;
        case VhTexDimKey::Dim3D:
        case VhTexDimKey::DimCube:
        case VhTexDimKey::DimCubeArray: return 3u;
        default:                        return 2u;
    }
}

uint32_t var_tex_off_to_loc(uint32_t raw_off, bool is_var_buf) noexcept {
    if (!is_var_buf) {
        return raw_off & 0xFu;
    }
    return ((raw_off & 15u) != 0u) ? (16u + ((raw_off / 16u) & 15u)) : ((raw_off / 16u) & 15u);
}

}  // namespace

VhTexScanResult vh_scan_tex_usage(const VhCfg &cfg, uint32_t tex_msaa_mask) noexcept {
    VhTexScanResult res{};
    for (const auto &insn : cfg.insns) {
        if (insn.opcode >= kVhTotalSpecs) continue;
        const VhLowerRule &rule = kVhLowerRules[insn.opcode];
        if (rule.dispatch == VH_LDISP_TEX) {
            res.has_tex_ops = true;
        res.uses_tex = true;
            const VhTexDimKey dk = decode_tex_dim_key(insn, rule.op);
            res.dim_mask |= (1u << static_cast<uint32_t>(dk));
            if (tex_msaa_mask != 0u && rule.op == VH_LOP_TEX_FETCH && dk == VhTexDimKey::Dim2D) {
                res.dim_mask |= (1u << static_cast<uint32_t>(VhTexDimKey::Dim2DArray));
            }
            if (rule.op != VH_LOP_TEX_FETCH) {
                res.uses_sampler = true;
            }
            const uint32_t iclass = static_cast<uint32_t>((insn.raw >> 52) & 0x1Fu);
            if (iclass == 0x13u) {
                const bool is_var_buf = (((insn.raw >> 48) & 8u) == 0u);
                if (insn.num_srcs >= 3u && insn.src[2] >= 0xC0u && insn.src[2] < 0xE0u) {
                    const uint32_t raw_off = VhLowerCtx::small_constant_bits(insn.src[2] & 0x1Fu, 11u);
                    const uint32_t loc = var_tex_off_to_loc(raw_off, is_var_buf);
                    res.var_tex_loc_mask |= (1u << loc);
                } else if (insn.num_srcs >= 3u && insn.src[2] != 0xFFu) {
                    // FAU/GPR varying offset: any location 0..15 may be referenced at runtime.
                    res.var_tex_loc_mask |= 0xFFFFu;
                } else {
                    res.var_tex_loc_mask |= 1u;
                }
            }
        } else if (rule.dispatch == VH_LDISP_MEM && rule.op == VH_LOP_LEA_TEX) {
            res.has_tex_ops = true;
        } else if (rule.dispatch == VH_LDISP_MEM && rule.op == VH_LOP_LD_TEX) {
            res.has_tex_ops = true;
            const bool is_imm = (rule.op_flags & 1u) != 0u;
            if (is_imm) {
                res.uses_tex = true;
                res.dim_mask |= (1u << static_cast<uint32_t>(VhTexDimKey::Dim2D));
            }
            res.uses_storage_img = true;
            const uint32_t idx = is_imm ? (static_cast<uint32_t>((insn.raw >> 20) & 0xFu) & 7u) : 0u;
            res.storage_img_mask |= (1u << idx);
        }
    }
    return res;
}

bool vh_is_supported_tex(const VhInsn &insn) noexcept {
    if (insn.opcode >= kVhTotalSpecs) return false;
    const VhLowerRule &rule = kVhLowerRules[insn.opcode];
    if (rule.dispatch == VH_LDISP_TEX) {
        return rule.op == VH_LOP_TEX_SINGLE || rule.op == VH_LOP_TEX_FETCH ||
               rule.op == VH_LOP_TEX_GATHER || rule.op == VH_LOP_TEX_OTHER;
    }
    if (rule.dispatch == VH_LDISP_MEM) {
        return rule.op == VH_LOP_LD_TEX || rule.op == VH_LOP_LEA_TEX;
    }
    return false;
}

VhTexLower::VhTexLower(SpvModule &mod,
                       const vulkend_descriptor_layout_t &layout,
                       const VhTexScanResult &scan,
                       bool is_fragment_stage,
                       bool debug_symbols,
                       uint32_t tex_msaa_mask,
                       const std::array<uint8_t, 32> &tex_msaa_log2,
                       uint32_t tex_uint_mask)
    : mod_(mod),
      layout_(layout),
      scan_(scan),
      is_fragment_stage_(is_fragment_stage),
      debug_symbols_(debug_symbols),
      tex_msaa_mask_(tex_msaa_mask),
      tex_msaa_log2_(tex_msaa_log2),
      tex_uint_mask_(tex_uint_mask) {}

void VhTexLower::declare_descriptors(std::vector<SpvId> &out_interface) {
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvId c_tex_n = mod_.const_u32(kMaxTextures);
    const SpvId c_samp_n = mod_.const_u32(kMaxSamplers);

    if (scan_.uses_tex) {
        mod_.require_capability(spv::Capability::SampledImageArrayDynamicIndexing);
        for (uint32_t k = 0u; k < static_cast<uint32_t>(VhTexDimKey::Count); ++k) {
            if (((scan_.dim_mask >> k) & 1u) == 0u) continue;
            spv::Dim dim = spv::Dim::Dim2D;
            uint32_t arrayed = 0u;
            dim_key_to_spv(static_cast<VhTexDimKey>(k), dim, arrayed);

            img_types_[k] = mod_.type_image(t_f32, dim, 0u, arrayed, 0u, 1u, spv::ImageFormat::Unknown);
            ptr_img_types_[k] = mod_.type_pointer(spv::StorageClass::UniformConstant, img_types_[k]);
            const SpvTypeId t_arr = mod_.type_array(img_types_[k], c_tex_n);
            const SpvTypeId t_ptr_arr = mod_.type_pointer(spv::StorageClass::UniformConstant, t_arr);
            tex_arr_vars_[k] = mod_.emit_global_variable(t_ptr_arr, spv::StorageClass::UniformConstant);
            mod_.decorate_u32(tex_arr_vars_[k], spv::Decoration::DescriptorSet, layout_.tex_set);
            mod_.decorate_u32(tex_arr_vars_[k], spv::Decoration::Binding, 0u);
            if (debug_symbols_) {
                char nm[32];
                std::snprintf(nm, sizeof(nm), "tex_s2_b0_dim%u", k);
                mod_.debug_name(tex_arr_vars_[k], nm);
            }
            out_interface.push_back(tex_arr_vars_[k]);
            if (tex_uint_mask_ != 0u) {
                const SpvTypeId t_u32 = mod_.type_int(32u, false);
                uint_img_types_[k] = mod_.type_image(t_u32, dim, 0u, arrayed, 0u, 1u, spv::ImageFormat::Unknown);
                ptr_uint_img_types_[k] = mod_.type_pointer(spv::StorageClass::UniformConstant, uint_img_types_[k]);
                const SpvTypeId t_uarr = mod_.type_array(uint_img_types_[k], c_tex_n);
                const SpvTypeId t_ptr_uarr = mod_.type_pointer(spv::StorageClass::UniformConstant, t_uarr);
                tex_uint_arr_vars_[k] = mod_.emit_global_variable(t_ptr_uarr, spv::StorageClass::UniformConstant);
                mod_.decorate_u32(tex_uint_arr_vars_[k], spv::Decoration::DescriptorSet, layout_.tex_set);
                mod_.decorate_u32(tex_uint_arr_vars_[k], spv::Decoration::Binding, 0u);
                if (debug_symbols_) {
                    char nm[40];
                    std::snprintf(nm, sizeof(nm), "tex_s2_b0_uint_dim%u", k);
                    mod_.debug_name(tex_uint_arr_vars_[k], nm);
                }
                out_interface.push_back(tex_uint_arr_vars_[k]);
            }
        }
    }

    if (scan_.uses_sampler) {
        t_sampler_ = mod_.type_sampler();
        t_ptr_sampler_ = mod_.type_pointer(spv::StorageClass::UniformConstant, t_sampler_);
        const SpvTypeId t_sarr = mod_.type_array(t_sampler_, c_samp_n);
        const SpvTypeId t_ptr_sarr = mod_.type_pointer(spv::StorageClass::UniformConstant, t_sarr);
        samp_arr_var_ = mod_.emit_global_variable(t_ptr_sarr, spv::StorageClass::UniformConstant);
        mod_.decorate_u32(samp_arr_var_, spv::Decoration::DescriptorSet, layout_.tex_set);
        mod_.decorate_u32(samp_arr_var_, spv::Decoration::Binding, 1u);
        if (debug_symbols_) mod_.debug_name(samp_arr_var_, "samp_s2_b1");
        out_interface.push_back(samp_arr_var_);
    }

    if (scan_.uses_storage_img) {
        t_simg_2d_ = mod_.type_image(t_f32, spv::Dim::Dim2D, 0u, 0u, 0u, 2u, spv::ImageFormat::Rgba32f);
        const SpvTypeId t_ptr_simg = mod_.type_pointer(spv::StorageClass::UniformConstant, t_simg_2d_);
        for (uint32_t i = 0u; i < kMaxStorageImages; ++i) {
            if (((scan_.storage_img_mask >> i) & 1u) == 0u) continue;
            simg_vars_[i] = mod_.emit_global_variable(t_ptr_simg, spv::StorageClass::UniformConstant);
            mod_.decorate_u32(simg_vars_[i], spv::Decoration::DescriptorSet, layout_.storage_img_set);
            mod_.decorate_u32(simg_vars_[i], spv::Decoration::Binding, i);
            if (debug_symbols_) {
                char nm[32];
                std::snprintf(nm, sizeof(nm), "simg_s3_b%u", i);
                mod_.debug_name(simg_vars_[i], nm);
            }
            out_interface.push_back(simg_vars_[i]);
        }
    }
}

SpvId VhTexLower::load_sampled_image(VhTexDimKey key, SpvId tex_idx_u32) {
    const uint32_t k = static_cast<uint32_t>(key);
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvId clamped = mod_.emit_bitwise_and(t_u32, tex_idx_u32, mod_.const_u32(kMaxTextures - 1u));
    const SpvId idx_arr[1] = {clamped};
    const SpvId ptr = mod_.emit_access_chain(ptr_img_types_[k], tex_arr_vars_[k], idx_arr);
    used_tex_mask_ |= 1u;
    return mod_.emit_load(img_types_[k], ptr);
}

SpvId VhTexLower::load_sampled_uint_image(VhTexDimKey key, SpvId tex_idx_u32) {
    const uint32_t k = static_cast<uint32_t>(key);
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvId clamped = mod_.emit_bitwise_and(t_u32, tex_idx_u32, mod_.const_u32(kMaxTextures - 1u));
    const SpvId idx_arr[1] = {clamped};
    const SpvId ptr = mod_.emit_access_chain(ptr_uint_img_types_[k], tex_uint_arr_vars_[k], idx_arr);
    used_tex_mask_ |= 1u;
    return mod_.emit_load(uint_img_types_[k], ptr);
}

SpvId VhTexLower::load_sampler(SpvId samp_idx_u32) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvId clamped = mod_.emit_bitwise_and(t_u32, samp_idx_u32, mod_.const_u32(kMaxSamplers - 1u));
    const SpvId idx_arr[1] = {clamped};
    const SpvId ptr = mod_.emit_access_chain(t_ptr_sampler_, samp_arr_var_, idx_arr);
    used_samp_mask_ |= 1u;
    return mod_.emit_load(t_sampler_, ptr);
}

SpvId VhTexLower::build_float_coords(VhTexDimKey key, const std::array<SpvId, 4> &c) {
    const SpvTypeId t_f32 = mod_.type_float(32u);
    switch (key) {
        case VhTexDimKey::Dim1D:
            return c[0];
        case VhTexDimKey::Dim2D:
        case VhTexDimKey::Dim1DArray:
            return mod_.emit_composite_construct(mod_.type_vector(t_f32, 2u),
                                                 std::array<SpvId, 2>{c[0], c[1]});
        case VhTexDimKey::Dim3D:
        case VhTexDimKey::DimCube:
        case VhTexDimKey::Dim2DArray:
            return mod_.emit_composite_construct(mod_.type_vector(t_f32, 3u),
                                                 std::array<SpvId, 3>{c[0], c[1], c[2]});
        case VhTexDimKey::DimCubeArray:
            return mod_.emit_composite_construct(mod_.type_vector(t_f32, 4u),
                                                 std::array<SpvId, 4>{c[0], c[1], c[2], c[3]});
        default:
            return mod_.emit_composite_construct(mod_.type_vector(t_f32, 2u),
                                                 std::array<SpvId, 2>{c[0], c[1]});
    }
}

SpvId VhTexLower::build_int_coords(VhTexDimKey key, const std::array<SpvId, 4> &c) {
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    switch (key) {
        case VhTexDimKey::Dim1D:
            return c[0];
        case VhTexDimKey::Dim2D:
        case VhTexDimKey::Dim1DArray:
            return mod_.emit_composite_construct(mod_.type_vector(t_i32, 2u),
                                                 std::array<SpvId, 2>{c[0], c[1]});
        case VhTexDimKey::Dim3D:
        case VhTexDimKey::Dim2DArray:
            return mod_.emit_composite_construct(mod_.type_vector(t_i32, 3u),
                                                 std::array<SpvId, 3>{c[0], c[1], c[2]});
        default:
            return mod_.emit_composite_construct(mod_.type_vector(t_i32, 2u),
                                                 std::array<SpvId, 2>{c[0], c[1]});
    }
}

void VhTexLower::write_tex_result(VhLowerCtx &ctx, uint8_t sr_out, SpvId rgba_v4f32,
                                  uint32_t write_mask, bool reg_w32) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);

    std::array<SpvId, 4> comps;
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx[1] = {i};
        comps[i] = mod_.emit_composite_extract(t_f32, rgba_v4f32, idx);
    }

    if (reg_w32) {
        uint8_t dst_off = 0u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            if (((write_mask >> c) & 1u) == 0u) continue;
            if (sr_out + dst_off < 64u) {
                ctx.regs().write_gpr32(static_cast<uint8_t>(sr_out + dst_off),
                                mod_.emit_bitcast(t_u32, comps[c]));
            }
            ++dst_off;
        }
    } else {
        // Packed FP16 output (v2f16 per 32-bit register via GLSL.std.450 PackHalf2x16).
        std::array<SpvId, 4> active_f;
        uint32_t n = 0u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            if (((write_mask >> c) & 1u) != 0u) {
                active_f[n++] = comps[c];
            }
        }
        const uint32_t nregs = (n + 1u) / 2u;
        for (uint32_t r = 0u; r < nregs && sr_out + r < 64u; ++r) {
            const SpvId lo = active_f[r * 2u];
            const SpvId hi = (r * 2u + 1u < n) ? active_f[r * 2u + 1u] : mod_.const_f32(0.0f);
            const SpvId pair = mod_.emit_composite_construct(t_v2f32, std::array<SpvId, 2>{lo, hi});
            const SpvId packed = mod_.emit_glsl_ext(t_u32, spv::GLSLstd450::PackHalf2x16,
                                                    std::array<SpvId, 1>{pair});
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr_out + r), packed);
        }
    }
}

bool VhTexLower::lower_insn(VhLowerCtx &ctx, const VhInsn &insn) {
    if (insn.opcode >= kVhTotalSpecs) return false;
    const VhLowerRule &rule = kVhLowerRules[insn.opcode];
    if (rule.dispatch == VH_LDISP_TEX) {
        return lower_tex_op(ctx, insn, rule.op);
    }
    if (rule.dispatch == VH_LDISP_MEM) {
        const bool is_imm = (rule.op_flags & 1u) != 0u;
        if (rule.op == VH_LOP_LD_TEX) return lower_ld_tex(ctx, insn, is_imm);
        if (rule.op == VH_LOP_LEA_TEX) return lower_lea_tex(ctx, insn, is_imm);
    }
    return false;
}

bool VhTexLower::lower_tex_op(VhLowerCtx &ctx, const VhInsn &insn, uint16_t lop) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);

    const uint32_t iclass = static_cast<uint32_t>((insn.raw >> 52) & 0x1Fu);
    const bool is_var_tex = (iclass == 0x13u);
    const char *op_name = (insn.opcode < kVhTotalSpecs) ? kVhOpMeta[insn.opcode].name : nullptr;
    const bool is_dual = (op_name != nullptr && std::strstr(op_name, "DUAL") != nullptr);
    const uint8_t sr_in = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint8_t sr_out = is_var_tex ? sr_in : static_cast<uint8_t>((insn.raw >> 16) & 0x3Fu);
    const bool reg_w32 = is_var_tex ? (((insn.raw >> 24) & 1u) != 0u)
                                    : (((insn.raw >> 46) & 1u) != 0u);
    const bool sec_w32 = is_var_tex ? (((insn.raw >> 25) & 1u) != 0u)
                                    : (((insn.raw >> 47) & 1u) != 0u);
    uint32_t write_mask = static_cast<uint32_t>((insn.raw >> 22) & 0xFu);
    uint32_t pri_regs = 0u;
    uint32_t sec_write_mask = 0u;
    if (is_dual) {
        const uint32_t total_regs = static_cast<uint32_t>(((insn.raw >> 36) & 7u) + 1u);
        if (is_var_tex) {
            write_mask = 0xFu;
            pri_regs = reg_w32 ? 4u : 2u;
        } else {
            if (write_mask == 0u) write_mask = 0xFu;
            const uint32_t pri_pop = static_cast<uint32_t>(__builtin_popcount(write_mask));
            pri_regs = pri_pop ? (((pri_pop - 1u) >> (reg_w32 ? 0u : 1u)) + 1u) : 0u;
        }
        const uint32_t sec_regs = (total_regs > pri_regs) ? (total_regs - pri_regs) : 0u;
        const uint32_t sec_chans = std::min<uint32_t>(4u, sec_regs << (sec_w32 ? 0u : 1u));
        sec_write_mask = sec_chans ? ((1u << sec_chans) - 1u) : 0u;
    } else if (is_var_tex) {
        const uint32_t nregs = static_cast<uint32_t>(((insn.raw >> 36) & 7u) + 1u);
        const uint32_t ncomps = std::min<uint32_t>(4u, nregs << (reg_w32 ? 0u : 1u));
        write_mask = (1u << ncomps) - 1u;
    }
    if (write_mask == 0u) write_mask = 0xFu;

    const VhTexDimKey dk = decode_tex_dim_key(insn, lop);

    // Extract texture & sampler indices from compact/wide Valhall handle in src[0].
    // Compact (wide=0): bits [26:16] = tex_idx, bits [10:0] = samp_idx.
    // Wide    (wide=1): hi32 [23:0]  = tex_idx, lo32 [23:0] = samp_idx.
    // TEX_DUAL / VAR_TEX_*_DUAL always pack two compact 32-bit handles: lo32=primary, hi32=secondary.
    SpvId tex_idx = mod_.const_u32(0u);
    SpvId samp_idx = mod_.const_u32(0u);
    SpvId sec_tex_idx = mod_.const_u32(0u);
    SpvId sec_samp_idx = mod_.const_u32(0u);
    const bool is_wide = !is_dual && (((insn.raw >> 8) & 1u) != 0u);
    SpvId inline_off_word{0u};
    if (insn.num_srcs >= 1u && insn.src[0] != 0xFFu) {
        const SpvId h_lo = ctx.decode_src32(insn.src[0], insn.fau_page);
        const uint8_t s0 = insn.src[0];
        const bool is_gpr = (s0 < 0x80u);
        const uint8_t reg_idx = static_cast<uint8_t>(s0 & 0x3Fu);
        const bool has_hi_pair = ((is_gpr && reg_idx < 63u) || (s0 >= 0x80u && s0 < 0xBFu));
        const uint8_t hi_src = is_gpr ? static_cast<uint8_t>(reg_idx + 1u)
                                      : static_cast<uint8_t>(s0 + 1u);
        const bool has_even_hi_pair = (((is_gpr ? reg_idx : s0) & 1u) == 0u) && has_hi_pair;
        if (is_wide || is_dual) {
            SpvId h_hi = mod_.const_u32(0u);
            if (has_hi_pair) {
                h_hi = ctx.decode_src32(hi_src, insn.fau_page);
            }
            if (is_dual) {
                tex_idx = mod_.emit_bitwise_and(t_u32,
                                                mod_.emit_shift_right_logical(t_u32, h_lo, mod_.const_u32(16u)),
                                                mod_.const_u32(0x7FFu));
                samp_idx = mod_.emit_bitwise_and(t_u32, h_lo, mod_.const_u32(0x7FFu));
                sec_tex_idx = mod_.emit_bitwise_and(t_u32,
                                                    mod_.emit_shift_right_logical(t_u32, h_hi, mod_.const_u32(16u)),
                                                    mod_.const_u32(0x7FFu));
                sec_samp_idx = mod_.emit_bitwise_and(t_u32, h_hi, mod_.const_u32(0x7FFu));
            } else {
                samp_idx = mod_.emit_bitwise_and(t_u32, h_lo, mod_.const_u32(0xFFFFFFu));
                tex_idx = mod_.emit_bitwise_and(t_u32, h_hi, mod_.const_u32(0xFFFFFFu));
            }
        } else {
            tex_idx = mod_.emit_bitwise_and(t_u32,
                                            mod_.emit_shift_right_logical(t_u32, h_lo, mod_.const_u32(16u)),
                                            mod_.const_u32(0x7FFu));
            samp_idx = mod_.emit_bitwise_and(t_u32, h_lo, mod_.const_u32(0x7FFu));
            // Compact Valhall TEX_SINGLE/GATHER src0[63:32] (even-aligned 64-bit pair) packs inline
            // 4-bit signed (dx, dy, dz) in [3:0], [7:4], [11:8] with upper bits [31:12] == 0.
            // TEX_FETCH uses compact src0[47:40] for MSAA sample index rather than inline offsets.
            if (!is_var_tex && has_even_hi_pair) {
                const SpvId cand_hi = ctx.decode_src32(hi_src, insn.fau_page);
                if (cand_hi.raw() != mod_.const_u32(0u).raw()) {
                    inline_off_word = cand_hi;
                }
            }
        }
    }

    const uint32_t raw_dim = static_cast<uint32_t>((insn.raw >> 28) & 3u);
    const bool array_en = ((insn.raw >> 10) & 1u) != 0u;
    const bool texel_off_en = !is_var_tex && (((insn.raw >> 11) & 1u) != 0u);
    const bool compare_en = !is_var_tex && (((insn.raw >> 12) & 1u) != 0u);
    const uint32_t lod_mode = is_var_tex ? 1u : static_cast<uint32_t>((insn.raw >> 13) & 7u);
    const uint32_t ncoords = (raw_dim == 0u) ? 1u : (raw_dim == 1u ? 2u : 3u);

    auto extract_s4 = [&](SpvId word, uint32_t bit_shift) -> SpvId {
        const SpvId shl_v = mod_.emit_shift_left_logical(t_u32, word, mod_.const_u32(28u - bit_shift));
        return mod_.emit_shift_right_arithmetic(t_i32, mod_.emit_bitcast(t_i32, shl_v), mod_.const_u32(28u));
    };

    if (lop == VH_LOP_TEX_FETCH) {
        std::array<SpvId, 4> ci;
        for (uint32_t i = 0u; i < 4u; ++i) {
            const SpvId ru = (sr_in + i < 64u) ? ctx.regs().read_gpr32(static_cast<uint8_t>(sr_in + i))
                                               : mod_.const_u32(0u);
            ci[i] = mod_.emit_bitcast(t_i32, ru);
        }
        SpvId sample_i32 = mod_.const_i32(0);
        uint32_t sr_cur = static_cast<uint32_t>(sr_in) + ncoords + (array_en ? 1u : 0u);
        if (texel_off_en && sr_cur < 64u) {
            const SpvId off_w = ctx.regs().read_gpr32(static_cast<uint8_t>(sr_cur));
            ci[0] = mod_.emit_i_add(t_i32, ci[0], extract_s4(off_w, 0u));
            if (ncoords >= 2u) ci[1] = mod_.emit_i_add(t_i32, ci[1], extract_s4(off_w, 8u));
            if (ncoords >= 3u) ci[2] = mod_.emit_i_add(t_i32, ci[2], extract_s4(off_w, 16u));
            sample_i32 = mod_.emit_bitcast(
                t_i32,
                mod_.emit_bitwise_and(t_u32, mod_.emit_shift_right_logical(t_u32, off_w, mod_.const_u32(16u)),
                                      mod_.const_u32(0xFFu)));
            ++sr_cur;
        } else if (inline_off_word.valid()) {
            // Valhall compact TEX_FETCH packs MSAA sample index in src0[47:40] (hi_word[15:8]).
            sample_i32 = mod_.emit_bitcast(
                t_i32,
                mod_.emit_bitwise_and(t_u32,
                                      mod_.emit_shift_right_logical(t_u32, inline_off_word, mod_.const_u32(8u)),
                                      mod_.const_u32(0xFFu)));
        }
        SpvId lod_i32 = mod_.const_i32(0);
        if (lod_mode == 4u && sr_cur < 64u) {
            lod_i32 = mod_.emit_bitcast(t_i32, ctx.regs().read_gpr32(static_cast<uint8_t>(sr_cur)));
        }
        const SpvTypeId t_v4u32 = mod_.type_vector(t_u32, 4u);
        const SpvTypeId t_bool = mod_.type_bool();
        const SpvId slot_u32 = mod_.emit_bitwise_and(t_u32, tex_idx, mod_.const_u32(kMaxTextures - 1u));

        auto emit_typed_fetch = [&](VhTexDimKey fdk, const std::array<SpvId, 4> &fci, SpvId flod,
                                    SpvLabelId cur_blk) -> std::pair<SpvId, SpvLabelId> {
            const SpvId fcoord = build_int_coords(fdk, fci);
            const uint32_t flod_w[1] = {flod.raw()};
            if (tex_uint_mask_ == 0u) {
                const SpvId fimg = load_sampled_image(fdk, tex_idx);
                return {mod_.emit_image_fetch(t_v4f32, fimg, fcoord, spv::ImageOperandsMask::Lod, flod_w),
                        cur_blk};
            }
            const SpvId ubit = mod_.emit_bitwise_and(
                t_u32, mod_.emit_shift_right_logical(t_u32, mod_.const_u32(tex_uint_mask_), slot_u32),
                mod_.const_u32(1u));
            const SpvId is_u = mod_.emit_i_not_equal(t_bool, ubit, mod_.const_u32(0u));
            const SpvLabelId l_u = mod_.alloc_label_id();
            const SpvLabelId l_f = mod_.alloc_label_id();
            const SpvLabelId l_m = mod_.alloc_label_id();
            mod_.emit_selection_merge(l_m.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(is_u, l_u.as_id(), l_f.as_id());
            mod_.emit_label_id(l_u);
            const SpvId uimg = load_sampled_uint_image(fdk, tex_idx);
            const SpvId ures = mod_.emit_image_fetch(t_v4u32, uimg, fcoord, spv::ImageOperandsMask::Lod, flod_w);
            const SpvId u_as_f = mod_.emit_bitcast(t_v4f32, ures);
            mod_.emit_branch(l_m.as_id());
            mod_.emit_label_id(l_f);
            const SpvId fimg = load_sampled_image(fdk, tex_idx);
            const SpvId fres = mod_.emit_image_fetch(t_v4f32, fimg, fcoord, spv::ImageOperandsMask::Lod, flod_w);
            mod_.emit_branch(l_m.as_id());
            mod_.emit_label_id(l_m);
            const std::array<SpvPairIdId, 2> phi_in = {{{u_as_f, l_u.as_id()}, {fres, l_f.as_id()}}};
            return {mod_.emit_phi(t_v4f32, phi_in), l_m};
        };

        SpvId texel{0u};
        if (tex_msaa_mask_ != 0u && (dk == VhTexDimKey::Dim2D || dk == VhTexDimKey::Dim2DArray)) {
            const SpvId mbit = mod_.emit_bitwise_and(
                t_u32, mod_.emit_shift_right_logical(t_u32, mod_.const_u32(tex_msaa_mask_), slot_u32),
                mod_.const_u32(1u));
            const SpvId is_ms = mod_.emit_i_not_equal(t_bool, mbit, mod_.const_u32(0u));
            SpvId log2_i32 = mod_.const_i32(0);
            uint8_t uniform_log2 = 0u;
            bool all_same_log2 = true;
            for (uint32_t s = 0u; s < 32u; ++s) {
                if (((tex_msaa_mask_ >> s) & 1u) == 0u) continue;
                if (uniform_log2 == 0u) uniform_log2 = tex_msaa_log2_[s];
                else if (tex_msaa_log2_[s] != uniform_log2) all_same_log2 = false;
            }
            if (all_same_log2) {
                log2_i32 = mod_.const_i32(static_cast<int32_t>(uniform_log2));
            } else {
                for (uint32_t s = 0u; s < 32u; ++s) {
                    if (((tex_msaa_mask_ >> s) & 1u) == 0u) continue;
                    const SpvId eq_s = mod_.emit_i_equal(t_bool, slot_u32, mod_.const_u32(s));
                    log2_i32 = mod_.emit_select(t_i32, eq_s, mod_.const_i32(static_cast<int32_t>(tex_msaa_log2_[s])), log2_i32);
                }
            }
            std::array<SpvId, 4> ms_ci = ci;
            ms_ci[2] = array_en
                           ? mod_.emit_i_add(t_i32, mod_.emit_shift_left_logical(t_i32, ci[2], log2_i32), sample_i32)
                           : sample_i32;
            const SpvLabelId l_ms = mod_.alloc_label_id();
            const SpvLabelId l_1x = mod_.alloc_label_id();
            const SpvLabelId l_mm = mod_.alloc_label_id();
            mod_.emit_selection_merge(l_mm.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(is_ms, l_ms.as_id(), l_1x.as_id());
            mod_.emit_label_id(l_ms);
            const auto ms_pair = emit_typed_fetch(VhTexDimKey::Dim2DArray, ms_ci, mod_.const_i32(0), l_ms);
            mod_.emit_branch(l_mm.as_id());
            mod_.emit_label_id(l_1x);
            const auto s1_pair = emit_typed_fetch(dk, ci, lod_i32, l_1x);
            mod_.emit_branch(l_mm.as_id());
            mod_.emit_label_id(l_mm);
            const std::array<SpvPairIdId, 2> mphi = {{{ms_pair.first, ms_pair.second.as_id()}, {s1_pair.first, s1_pair.second.as_id()}}};
            texel = mod_.emit_phi(t_v4f32, mphi);
        } else {
            texel = emit_typed_fetch(dk, ci, lod_i32, SpvLabelId{0u}).first;
        }
        write_tex_result(ctx, sr_out, texel, write_mask, reg_w32);
        return !mod_.oom();
    }

    const SpvId img = load_sampled_image(dk, tex_idx);

    // Gather float coordinates from either fused varying Input (VAR_TEX*) or staging regs sr_in..sr_in+3.
    std::array<SpvId, 4> cf;
    if (is_var_tex && varying_fetch_) {
        const bool is_var_buf = (((insn.raw >> 48) & 8u) == 0u);
        SpvId v4{};
        if (insn.num_srcs >= 3u && insn.src[2] >= 0xC0u && insn.src[2] < 0xE0u) {
            const uint32_t raw_off = VhLowerCtx::small_constant_bits(
                insn.src[2] & 0x1Fu, ctx.gpu_arch());
            const uint32_t loc = var_tex_off_to_loc(raw_off, is_var_buf);
            v4 = varying_fetch_(loc, false);
        } else if (insn.num_srcs >= 3u && insn.src[2] != 0xFFu) {
            const SpvId raw_off = ctx.decode_src32(insn.src[2], insn.fau_page);
            SpvId loc_id = mod_.emit_bitwise_and(t_u32, raw_off, mod_.const_u32(0xFu));
            if (is_var_buf) {
                const SpvTypeId t_bool = mod_.type_bool();
                const SpvId has_sub = mod_.emit_i_not_equal(
                    t_bool, mod_.emit_bitwise_and(t_u32, raw_off, mod_.const_u32(15u)),
                    mod_.const_u32(0u));
                const SpvId base_loc = mod_.emit_bitwise_and(
                    t_u32,
                    mod_.emit_shift_right_logical(t_u32, raw_off, mod_.const_u32(4u)),
                    mod_.const_u32(15u));
                const SpvId hi_loc = mod_.emit_i_add(t_u32, base_loc, mod_.const_u32(16u));
                loc_id = mod_.emit_select(t_u32, has_sub, hi_loc, base_loc);
            }
            v4 = varying_fetch_(0u, false);
            const SpvTypeId t_bool = mod_.type_bool();
            for (uint32_t cand = 1u; cand < 32u; ++cand) {
                const SpvId cand_v4 = varying_fetch_(cand, false);
                const SpvId is_cand = mod_.emit_i_equal(t_bool, loc_id, mod_.const_u32(cand));
                v4 = mod_.emit_select(t_v4f32, is_cand, cand_v4, v4);
            }
        } else {
            v4 = varying_fetch_(0u, false);
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t idx[1] = {i};
            cf[i] = mod_.emit_composite_extract(t_f32, v4, idx);
        }
        const bool var_proj_en = (((insn.raw >> 9) & 1u) != 0u) && (((insn.raw >> 28) & 3u) != 3u);
        if (var_proj_en) {
            const SpvId inv_w = mod_.emit_f_div(t_f32, mod_.const_f32(1.0f), cf[2]);
            cf[0] = mod_.emit_f_mul(t_f32, cf[0], inv_w);
            cf[1] = mod_.emit_f_mul(t_f32, cf[1], inv_w);
        }
    } else {
        for (uint32_t i = 0u; i < 4u; ++i) {
            const SpvId ru = (sr_in + i < 64u) ? ctx.regs().read_gpr32(static_cast<uint8_t>(sr_in + i))
                                               : mod_.const_u32(0u);
            cf[i] = mod_.emit_bitcast(t_f32, ru);
        }
    }

    uint32_t sr_cur = static_cast<uint32_t>(sr_in) + ncoords + (array_en ? 1u : 0u);
    SpvId dref_f32 = mod_.const_f32(0.0f);
    if (compare_en && sr_cur < 64u) {
        dref_f32 = mod_.emit_bitcast(t_f32, ctx.regs().read_gpr32(static_cast<uint8_t>(sr_cur)));
        ++sr_cur;
    }
    const bool use_reg_off = texel_off_en && sr_cur < 64u;
    const bool use_inline_off = !texel_off_en && inline_off_word.valid();
    if ((use_reg_off || use_inline_off) &&
        dk != VhTexDimKey::DimCube && dk != VhTexDimKey::DimCubeArray) {
        SpvId off_w = use_reg_off ? ctx.regs().read_gpr32(static_cast<uint8_t>(sr_cur)) : inline_off_word;
        if (!use_reg_off) {
            // Guard against packed adjacent 32-bit FAU/GPR values (e.g. a second compact texture
            // handle) in s0+1: valid inline offsets only populate bits [11:0].
            const SpvTypeId t_bool = mod_.type_bool();
            const SpvId hi_zero = mod_.emit_i_equal(
                t_bool,
                mod_.emit_bitwise_and(t_u32, inline_off_word, mod_.const_u32(0xFFFFF000u)),
                mod_.const_u32(0u));
            off_w = mod_.emit_select(t_u32, hi_zero, inline_off_word, mod_.const_u32(0u));
        }
        const uint32_t axis_stride = use_reg_off ? 8u : 4u;
        if (use_reg_off) ++sr_cur;
        // Apply signed 4-bit (-8..7) texel offsets in normalized UV space via OpImageQuerySizeLod.
        mod_.require_capability(spv::Capability::ImageQuery);
        const uint32_t qdim = (dk == VhTexDimKey::Dim1D) ? 1u
                            : (dk == VhTexDimKey::Dim2D || dk == VhTexDimKey::Dim1DArray) ? 2u : 3u;
        const SpvTypeId t_qres = (qdim == 1u) ? t_u32 : mod_.type_vector(t_u32, qdim);
        const SpvId qsz = mod_.emit_image_query_size_lod(t_qres, img, mod_.const_i32(0));
        const uint32_t spatial = (dk == VhTexDimKey::Dim1D || dk == VhTexDimKey::Dim1DArray) ? 1u
                               : (dk == VhTexDimKey::Dim2D || dk == VhTexDimKey::Dim2DArray) ? 2u : 3u;
        for (uint32_t axis = 0u; axis < spatial; ++axis) {
            const uint32_t eidx[1] = {axis};
            const SpvId dim_u = (qdim == 1u) ? qsz : mod_.emit_composite_extract(t_u32, qsz, eidx);
            const SpvId dim_f = mod_.emit_convert_u_to_f(t_f32, dim_u);
            const SpvId off_i = extract_s4(off_w, axis * axis_stride);
            const SpvId off_f = mod_.emit_convert_s_to_f(t_f32, off_i);
            const SpvId duv = mod_.emit_f_div(t_f32, off_f, dim_f);
            cf[axis] = mod_.emit_f_add(t_f32, cf[axis], duv);
        }
    }
    const bool has_lod_reg = !is_var_tex && (lod_mode == 4u || lod_mode == 5u || lod_mode == 7u);
    SpvId lod_or_bias_f32 = mod_.const_f32(0.0f);
    if (has_lod_reg && sr_cur < 64u) {
        const SpvId raw_lod = ctx.regs().read_gpr32(static_cast<uint8_t>(sr_cur));
        if (lod_mode == 7u) {
            /* Valhall lod_mode=7 carries signed 8.8 fixed-point in low 16 bits (s16 / 256.0f). */
            const SpvTypeId t_s32 = mod_.type_int(32u, true);
            const SpvId raw_s32 = mod_.emit_bitcast(t_s32, raw_lod);
            const SpvId shl16 = mod_.emit_shift_left_logical(t_s32, raw_s32, mod_.const_u32(16u));
            const SpvId s16 = mod_.emit_shift_right_arithmetic(t_s32, shl16, mod_.const_u32(16u));
            lod_or_bias_f32 = mod_.emit_f_mul(
                t_f32, mod_.emit_convert_s_to_f(t_f32, s16), mod_.const_f32(1.0f / 256.0f));
        } else {
            lod_or_bias_f32 = mod_.emit_bitcast(t_f32, raw_lod);
        }
        ++sr_cur;
    }

    const SpvId samp = load_sampler(samp_idx);
    const SpvTypeId t_simg = mod_.type_sampled_image(img_types_[static_cast<uint32_t>(dk)]);
    const SpvId sampled = mod_.emit_sampled_image(t_simg, img, samp);
    const SpvId coord = build_float_coords(dk, cf);

    auto emit_dref_sample = [&](bool explicit_lod, spv::ImageOperandsMask mask, SpvId extra) -> SpvId {
        const spv::Op op = explicit_lod ? spv::Op::OpImageSampleDrefExplicitLod
                                        : spv::Op::OpImageSampleDrefImplicitLod;
        mod_.require_op_caps(op);
        constexpr SpvSection sec = SpvSection::Functions;
        const SpvId res = mod_.alloc_id();
        const uint32_t start = mod_.begin_insn(sec);
        mod_.push_word(sec, t_f32.raw());
        mod_.push_word(sec, res.raw());
        mod_.push_word(sec, sampled.raw());
        mod_.push_word(sec, coord.raw());
        mod_.push_word(sec, dref_f32.raw());
        if (mask != static_cast<spv::ImageOperandsMask>(0u)) {
            mod_.push_word(sec, static_cast<uint32_t>(mask));
            if (extra.valid()) mod_.push_word(sec, extra.raw());
        }
        mod_.end_insn(sec, start, op);
        return mod_.emit_composite_construct(
            t_v4f32, std::array<SpvId, 4>{res, res, res, mod_.const_f32(1.0f)});
    };

    SpvId texel{0u};
    SpvId sec_texel{0u};
    if (lop == VH_LOP_TEX_GATHER) {
        if (compare_en) {
            texel = mod_.emit_image_dref_gather(t_v4f32, sampled, coord, dref_f32);
        } else {
            const uint32_t comp = static_cast<uint32_t>((insn.raw >> 14) & 3u);
            texel = mod_.emit_image_gather(t_v4f32, sampled, coord, mod_.const_u32(comp));
        }
    } else if (lop == VH_LOP_TEX_OTHER) {
        // Distinguish TEX_GRADIENT / VAR_TEX_*_GRADIENT vs TEX_DUAL / TEX_WEIGHTS via opcode metadata.
        const bool is_grad = (op_name && std::strstr(op_name, "GRADIENT") != nullptr);
        if (is_grad) {
            const uint32_t gw = grad_vec_width(dk);
            SpvId dpdx = mod_.const_f32(0.0f);
            SpvId dpdy = mod_.const_f32(0.0f);
            if (gw == 2u) {
                const SpvTypeId t_v2f32 = mod_.type_vector(t_f32, 2u);
                const SpvId dx0 = (sr_in + 2u < 64u) ? mod_.emit_bitcast(t_f32, ctx.regs().read_gpr32(static_cast<uint8_t>(sr_in + 2u))) : mod_.const_f32(0.0f);
                const SpvId dx1 = (sr_in + 3u < 64u) ? mod_.emit_bitcast(t_f32, ctx.regs().read_gpr32(static_cast<uint8_t>(sr_in + 3u))) : mod_.const_f32(0.0f);
                const SpvId dy0 = (sr_in + 4u < 64u) ? mod_.emit_bitcast(t_f32, ctx.regs().read_gpr32(static_cast<uint8_t>(sr_in + 4u))) : mod_.const_f32(0.0f);
                const SpvId dy1 = (sr_in + 5u < 64u) ? mod_.emit_bitcast(t_f32, ctx.regs().read_gpr32(static_cast<uint8_t>(sr_in + 5u))) : mod_.const_f32(0.0f);
                dpdx = mod_.emit_composite_construct(t_v2f32, std::array<SpvId, 2>{dx0, dx1});
                dpdy = mod_.emit_composite_construct(t_v2f32, std::array<SpvId, 2>{dy0, dy1});
            } else if (gw == 3u) {
                const SpvTypeId t_v3f32 = mod_.type_vector(t_f32, 3u);
                const SpvId f0 = mod_.const_f32(0.0f);
                dpdx = mod_.emit_composite_construct(t_v3f32, std::array<SpvId, 3>{f0, f0, f0});
                dpdy = dpdx;
            }
            const uint32_t grad_w[2] = {dpdx.raw(), dpdy.raw()};
            texel = mod_.emit_image_sample_explicit_lod(t_v4f32, sampled, coord,
                                                        spv::ImageOperandsMask::Grad, grad_w);
        } else {
            auto sample_with_lod = [&](SpvId s_img) -> SpvId {
                if (lod_mode == 4u) {
                    const uint32_t lod_w[1] = {lod_or_bias_f32.raw()};
                    return mod_.emit_image_sample_explicit_lod(t_v4f32, s_img, coord,
                                                               spv::ImageOperandsMask::Lod, lod_w);
                }
                if (lod_mode == 0u || !is_fragment_stage_) {
                    const uint32_t lod_w[1] = {mod_.const_f32(0.0f).raw()};
                    return mod_.emit_image_sample_explicit_lod(t_v4f32, s_img, coord,
                                                               spv::ImageOperandsMask::Lod, lod_w);
                }
                if (lod_mode == 5u || lod_mode == 7u) {
                    const uint32_t bias_w[1] = {lod_or_bias_f32.raw()};
                    return mod_.emit_image_sample_implicit_lod(t_v4f32, s_img, coord,
                                                               spv::ImageOperandsMask::Bias, bias_w);
                }
                return mod_.emit_image_sample_implicit_lod(t_v4f32, s_img, coord);
            };
            texel = sample_with_lod(sampled);
            if (is_dual && sec_write_mask != 0u) {
                const SpvId sec_img = load_sampled_image(dk, sec_tex_idx);
                const SpvId sec_samp = load_sampler(sec_samp_idx);
                const SpvId sec_sampled = mod_.emit_sampled_image(t_simg, sec_img, sec_samp);
                sec_texel = sample_with_lod(sec_sampled);
            }
        }
    } else if (compare_en) {
        if (lod_mode == 4u) {
            texel = emit_dref_sample(true, spv::ImageOperandsMask::Lod, lod_or_bias_f32);
        } else if (lod_mode == 0u || !is_fragment_stage_) {
            texel = emit_dref_sample(true, spv::ImageOperandsMask::Lod, mod_.const_f32(0.0f));
        } else if (lod_mode == 5u || lod_mode == 7u) {
            texel = emit_dref_sample(false, spv::ImageOperandsMask::Bias, lod_or_bias_f32);
        } else {
            texel = emit_dref_sample(false, static_cast<spv::ImageOperandsMask>(0u), SpvId{0u});
        }
    } else {
        // TEX_SINGLE / VAR_TEX_*_SINGLE
        auto emit_float_sample = [&](SpvId s_img) -> SpvId {
            if (lod_mode == 4u) {
                const uint32_t lod_w[1] = {lod_or_bias_f32.raw()};
                return mod_.emit_image_sample_explicit_lod(t_v4f32, s_img, coord,
                                                           spv::ImageOperandsMask::Lod, lod_w);
            } else if (lod_mode == 0u || !is_fragment_stage_) {
                const uint32_t lod_w[1] = {mod_.const_f32(0.0f).raw()};
                return mod_.emit_image_sample_explicit_lod(t_v4f32, s_img, coord,
                                                           spv::ImageOperandsMask::Lod, lod_w);
            } else if (lod_mode == 5u || lod_mode == 7u) {
                const uint32_t bias_w[1] = {lod_or_bias_f32.raw()};
                return mod_.emit_image_sample_implicit_lod(t_v4f32, s_img, coord,
                                                           spv::ImageOperandsMask::Bias, bias_w);
            }
            return mod_.emit_image_sample_implicit_lod(t_v4f32, s_img, coord);
        };
        if (tex_uint_mask_ != 0u && dk == VhTexDimKey::Dim2D) {
            /* v224 P6.2/P8.1-C: Native 2D S8_UINT (R8_UINT) sampling via OpImageQuerySizeLod +
             * nearest-texel OpImageFetch on tex_2d_uint_, avoiding invalid OpImageSample on uint images. */
            const SpvTypeId t_bool = mod_.type_bool();
            const SpvTypeId t_v2u32 = mod_.type_vector(t_u32, 2u);
            const SpvTypeId t_v2i32 = mod_.type_vector(t_i32, 2u);
            const SpvTypeId t_v4u32 = mod_.type_vector(t_u32, 4u);
            const SpvId slot_u32 = mod_.emit_bitwise_and(t_u32, tex_idx, mod_.const_u32(kMaxTextures - 1u));
            const SpvId ubit = mod_.emit_bitwise_and(
                t_u32, mod_.emit_shift_right_logical(t_u32, mod_.const_u32(tex_uint_mask_), slot_u32),
                mod_.const_u32(1u));
            const SpvId is_u = mod_.emit_i_not_equal(t_bool, ubit, mod_.const_u32(0u));
            const SpvLabelId l_u = mod_.alloc_label_id();
            const SpvLabelId l_f = mod_.alloc_label_id();
            const SpvLabelId l_m = mod_.alloc_label_id();
            mod_.emit_selection_merge(l_m.as_id(), spv::SelectionControlMask::None);
            mod_.emit_branch_conditional(is_u, l_u.as_id(), l_f.as_id());
            mod_.emit_label_id(l_u);
            mod_.require_capability(spv::Capability::ImageQuery);
            const SpvId uimg = load_sampled_uint_image(VhTexDimKey::Dim2D, tex_idx);
            const SpvId qsz = mod_.emit_image_query_size_lod(t_v2u32, uimg, mod_.const_i32(0));
            const uint32_t ix0[1] = {0u};
            const uint32_t ix1[1] = {1u};
            const SpvId w_u = mod_.emit_composite_extract(t_u32, qsz, ix0);
            const SpvId h_u = mod_.emit_composite_extract(t_u32, qsz, ix1);
            const SpvId w_f = mod_.emit_convert_u_to_f(t_f32, w_u);
            const SpvId h_f = mod_.emit_convert_u_to_f(t_f32, h_u);
            const SpvId w_i = mod_.emit_bitcast(t_i32, w_u);
            const SpvId h_i = mod_.emit_bitcast(t_i32, h_u);
            const SpvId max_x = mod_.emit_i_sub(t_i32, w_i, mod_.const_i32(1));
            const SpvId max_y = mod_.emit_i_sub(t_i32, h_i, mod_.const_i32(1));
            auto uv_to_texel = [&](SpvId uv, SpvId dim_f, SpvId max_c) -> SpvId {
                const SpvId scaled = mod_.emit_f_mul(t_f32, uv, dim_f);
                const SpvId neg = mod_.emit_f_ord_less_than(t_bool, scaled, mod_.const_f32(0.0f));
                const SpvId clamped_lo = mod_.emit_select(t_f32, neg, mod_.const_f32(0.0f), scaled);
                const SpvId ci_raw = mod_.emit_convert_f_to_s(t_i32, clamped_lo);
                const SpvId hi = mod_.emit_s_greater_than(t_bool, ci_raw, max_c);
                return mod_.emit_select(t_i32, hi, max_c, ci_raw);
            };
            const SpvId tx = uv_to_texel(cf[0], w_f, max_x);
            const SpvId ty = uv_to_texel(cf[1], h_f, max_y);
            const SpvId ucoord = mod_.emit_composite_construct(t_v2i32, std::array<SpvId, 2>{tx, ty});
            const uint32_t ulod_w[1] = {mod_.const_i32(0).raw()};
            const SpvId ures = mod_.emit_image_fetch(t_v4u32, uimg, ucoord,
                                                     spv::ImageOperandsMask::Lod, ulod_w);
            const SpvId u_as_f = mod_.emit_bitcast(t_v4f32, ures);
            mod_.emit_branch(l_m.as_id());
            mod_.emit_label_id(l_f);
            const SpvId f_sampled = mod_.emit_sampled_image(t_simg, img, samp);
            const SpvId f_texel = emit_float_sample(f_sampled);
            mod_.emit_branch(l_m.as_id());
            mod_.emit_label_id(l_m);
            const std::array<SpvPairIdId, 2> uphi = {{{u_as_f, l_u.as_id()}, {f_texel, l_f.as_id()}}};
            texel = mod_.emit_phi(t_v4f32, uphi);
        } else {
            texel = emit_float_sample(sampled);
        }
    }

    write_tex_result(ctx, sr_out, texel, write_mask, reg_w32);
    if (is_dual && sec_write_mask != 0u && sec_texel.valid() && sr_out + pri_regs < 64u) {
        write_tex_result(ctx, static_cast<uint8_t>(sr_out + pri_regs), sec_texel, sec_write_mask, sec_w32);
    }
    return !mod_.oom();
}

bool VhTexLower::lower_ld_tex(VhLowerCtx &ctx, const VhInsn &insn, bool is_imm) {
    const SpvTypeId t_u32 = mod_.type_int(32u, false);
    const SpvTypeId t_i32 = mod_.type_int(32u, true);
    const SpvTypeId t_f32 = mod_.type_float(32u);
    const SpvTypeId t_v2i32 = mod_.type_vector(t_i32, 2u);
    const SpvTypeId t_v4f32 = mod_.type_vector(t_f32, 4u);

    const uint8_t sr_out = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint32_t idx_full = is_imm ? static_cast<uint32_t>((insn.raw >> 20) & 0xFu) : 0u;
    const uint32_t idx = idx_full & 7u;
    const SpvId xy = (insn.num_srcs >= 1u && insn.src[0] != 0xFFu)
                         ? ctx.decode_src32(insn.src[0], insn.fau_page)
                         : mod_.const_u32(0u);
    const SpvId x_i = mod_.emit_bitcast(t_i32, mod_.emit_bitwise_and(t_u32, xy, mod_.const_u32(0xFFFFu)));
    const SpvId y_i = mod_.emit_bitcast(t_i32, mod_.emit_shift_right_logical(t_u32, xy, mod_.const_u32(16u)));
    const SpvId coord = mod_.emit_composite_construct(t_v2i32, std::array<SpvId, 2>{x_i, y_i});
    const uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
    const uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
    const bool reg_w32 = !(reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u);

    if (is_fragment_stage_ && is_imm && tex_arr_vars_[static_cast<uint32_t>(VhTexDimKey::Dim2D)].valid()) {
        const SpvId img = load_sampled_image(VhTexDimKey::Dim2D, mod_.const_u32(idx_full));
        const uint32_t lod_w[1] = {mod_.const_i32(0).raw()};
        const SpvId texel = mod_.emit_image_fetch(t_v4f32, img, coord,
                                                  spv::ImageOperandsMask::Lod, lod_w);
        write_tex_result(ctx, sr_out, texel, (1u << vecsize) - 1u, reg_w32);
    } else if (idx < kMaxStorageImages && simg_vars_[idx].valid()) {
        const SpvId img = mod_.emit_load(t_simg_2d_, simg_vars_[idx]);
        const SpvId texel = mod_.emit_image_read(t_v4f32, img, coord);
        used_simg_mask_ |= (1u << idx);
        write_tex_result(ctx, sr_out, texel, (1u << vecsize) - 1u, reg_w32);
    } else {
        for (uint32_t c = 0u; c < 4u && sr_out + c < 64u; ++c) {
            ctx.regs().write_gpr32(static_cast<uint8_t>(sr_out + c), mod_.const_u32(0u));
        }
    }
    return !mod_.oom();
}

bool VhTexLower::lower_lea_tex(VhLowerCtx &ctx, const VhInsn &insn, bool is_imm) {
    (void)is_imm;
    const uint8_t sr_out = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    if (sr_out + 2u < 64u) {
        ctx.regs().write_gpr32(sr_out + 0u, mod_.const_u32(0u));
        ctx.regs().write_gpr32(sr_out + 1u, mod_.const_u32(0u));
        ctx.regs().write_gpr32(sr_out + 2u, mod_.const_u32(0u));
    }
    return !mod_.oom();
}

}  // namespace v2s
