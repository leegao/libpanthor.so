#pragma once

#include "frontend/vh_cfg.h"
#include "ir/spv_module.h"
#include "lower/vh_combinators.h"
#include "vulkend/vulkend_shader_provider.h"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace v2s {

/**
 * Image dimension/array key for Set 2 Binding 0 sampled image arrays.
 * Matches Valhall `dim` (0=1D, 1=2D, 2=3D, 3=Cube) x `array_en` (0/1).
 */
enum class VhTexDimKey : uint8_t {
    Dim1D = 0,
    Dim2D = 1,
    Dim3D = 2,
    DimCube = 3,
    Dim1DArray = 4,
    Dim2DArray = 5,
    DimCubeArray = 6,
    Count = 7,
};

struct VhTexScanResult {
    bool has_tex_ops = false;
    bool uses_tex = false;
    bool uses_sampler = false;
    bool uses_storage_img = false;
    uint32_t dim_mask = 0u;           // Bitmask of (1u << VhTexDimKey)
    uint32_t storage_img_mask = 0u;   // Bitmask of Set 3 storage image bindings 0..7
    uint32_t var_tex_loc_mask = 0u;   // Bitmask of varying Input locations referenced by VAR_TEX*
};

/** Scans `cfg` to determine Set 2 / Set 3 texture & storage-image descriptors needed. */
VhTexScanResult vh_scan_tex_usage(const VhCfg &cfg, uint32_t tex_msaa_mask = 0u) noexcept;

/** Returns true if `insn` is a Milestone 5 texture or storage-image op supported by VhTexLower. */
bool vh_is_supported_tex(const VhInsn &insn) noexcept;

/**
 * Milestone 5 lowering context for all 35 `VH_LDISP_TEX` specs (`TEX_SINGLE`, `TEX_FETCH`,
 * `TEX_GATHER`, `TEX_GRADIENT`, `TEX_DUAL`, `TEX_WEIGHTS`, and fused `VAR_TEX*`) plus
 * `LD_TEX`/`LD_TEX_IMM` and `LEA_TEX`/`LEA_TEX_IMM`.
 *
 * Targets the reconciled ABI:
 *  - Set 2 Binding 0: `VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE` array [16] (`VULKEND_MAX_GFX_TEXTURES`)
 *  - Set 2 Binding 1: `VK_DESCRIPTOR_TYPE_SAMPLER` array [16] (`VULKEND_MAX_GFX_SAMPLERS`)
 *  - Set 3 Binding 0..7: `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` (`LD_TEX`/`LD_TEX_IMM`)
 */
class VhTexLower {
public:
    static constexpr uint32_t kMaxTextures = 32u;
    static constexpr uint32_t kMaxSamplers = 32u;
    static constexpr uint32_t kMaxStorageImages = 8u;

    /** Optional callback supplied by VhGfxLower to fetch a varying `vec4` for fused VAR_TEX*. */
    using VaryingFetchFn = std::function<SpvId(uint32_t loc, bool is_flat)>;

    VhTexLower(SpvModule &mod,
               const vulkend_descriptor_layout_t &layout,
               const VhTexScanResult &scan,
               bool is_fragment_stage,
               bool debug_symbols,
               uint32_t tex_msaa_mask = 0u,
               const std::array<uint8_t, 32> &tex_msaa_log2 = {},
               uint32_t tex_uint_mask = 0u);

    /** Declares Set 2 sampled-image/sampler arrays and Set 3 storage images. */
    void declare_descriptors(std::vector<SpvId> &out_interface);

    /** Sets the varying-input loader used by fused `VAR_TEX_*` instructions in Fragment stage. */
    void set_varying_fetcher(VaryingFetchFn fn) { varying_fetch_ = std::move(fn); }

    /** Lowers a single `VH_LDISP_TEX`, `VH_LOP_LD_TEX`, or `VH_LOP_LEA_TEX` instruction. */
    bool lower_insn(VhLowerCtx &ctx, const VhInsn &insn);

    uint32_t used_texture_mask() const noexcept { return used_tex_mask_; }
    uint32_t used_sampler_mask() const noexcept { return used_samp_mask_; }
    uint32_t used_storage_img_mask() const noexcept { return used_simg_mask_; }

private:
    bool lower_tex_op(VhLowerCtx &ctx, const VhInsn &insn, uint16_t lop);
    bool lower_ld_tex(VhLowerCtx &ctx, const VhInsn &insn, bool is_imm);
    bool lower_lea_tex(VhLowerCtx &ctx, const VhInsn &insn, bool is_imm);

    SpvId load_sampled_image(VhTexDimKey key, SpvId tex_idx_u32);
    SpvId load_sampled_uint_image(VhTexDimKey key, SpvId tex_idx_u32);
    SpvId load_sampler(SpvId samp_idx_u32);
    SpvId build_float_coords(VhTexDimKey key, const std::array<SpvId, 4> &c_f32);
    SpvId build_int_coords(VhTexDimKey key, const std::array<SpvId, 4> &c_i32);
    void write_tex_result(VhLowerCtx &ctx, uint8_t sr_out, SpvId rgba_v4f32,
                          uint32_t write_mask, bool reg_w32);

    SpvModule &mod_;
    vulkend_descriptor_layout_t layout_;
    VhTexScanResult scan_;
    bool is_fragment_stage_ = false;
    bool debug_symbols_ = false;
    uint32_t tex_msaa_mask_ = 0u;
    std::array<uint8_t, 32> tex_msaa_log2_{};
    uint32_t tex_uint_mask_ = 0u;
    VaryingFetchFn varying_fetch_;

    std::array<SpvTypeId, static_cast<size_t>(VhTexDimKey::Count)> img_types_;
    std::array<SpvTypeId, static_cast<size_t>(VhTexDimKey::Count)> ptr_img_types_;
    std::array<SpvId, static_cast<size_t>(VhTexDimKey::Count)> tex_arr_vars_;
    std::array<SpvTypeId, static_cast<size_t>(VhTexDimKey::Count)> uint_img_types_;
    std::array<SpvTypeId, static_cast<size_t>(VhTexDimKey::Count)> ptr_uint_img_types_;
    std::array<SpvId, static_cast<size_t>(VhTexDimKey::Count)> tex_uint_arr_vars_;

    SpvTypeId t_sampler_{0u};
    SpvTypeId t_ptr_sampler_{0u};
    SpvId samp_arr_var_{0u};

    SpvTypeId t_simg_2d_{0u};
    std::array<SpvId, kMaxStorageImages> simg_vars_;

    uint32_t used_tex_mask_ = 0u;
    uint32_t used_samp_mask_ = 0u;
    uint32_t used_simg_mask_ = 0u;
};

}  // namespace v2s
