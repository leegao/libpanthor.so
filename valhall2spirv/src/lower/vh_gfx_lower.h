#pragma once

#include "frontend/vh_cfg.h"
#include "ir/spv_module.h"
#include "lower/vh_combinators.h"

#include <array>
#include <cstdint>
#include <vector>

namespace v2s {

enum class VhShaderStage : uint8_t {
    Compute = 0,
    Vertex = 1,
    Fragment = 2,
    Blend = 3,
};

struct VhGfxScanResult {
    uint32_t attr_in_loc_mask = 0u;   // Vertex Input Locations 0..15 read by LD_ATTR*
    uint32_t var_out_loc_mask = 0u;   // Vertex Output Locations 0..15 written by ST_CVT (IDVS varying)
    uint32_t var_in_loc_mask = 0u;    // Fragment Input Locations 0..15 read by LD_VAR* or VAR_TEX*
    uint32_t var_in_flat_mask = 0u;   // Subset of var_in_loc_mask with any Flat component
    std::array<uint8_t, 32> var_in_comp_flat_mask{};    // Per-location 4-bit Flat component mask
    std::array<uint8_t, 32> var_in_comp_smooth_mask{};  // Per-location 4-bit Smooth component mask
    bool uses_frag_coord = false;
    bool uses_front_facing = false;
    bool uses_primitive_id = false;
    bool uses_sample_mask = false;
    bool uses_frag_depth = false;
    bool uses_frag_stencil = false;
    bool uses_discard = false;
    bool uses_atest = false;
    bool uses_blend_op = false;
    uint8_t blend_rt_mask = 0u;
    bool uses_st_tile = false;
    bool uses_ld_tile = false;
    bool uses_st_cvt = false;
    bool uses_idvs_vary_buf_store = false;
    bool writes_point_size = false;
};

/**
 * Scans primary (and optional IDVS varying / blend secondary) CFGs to determine
 * Vertex/Fragment input/output locations, built-ins, and execution modes.
 */
VhGfxScanResult vh_scan_gfx_usage(const VhCfg &primary_cfg,
                                  const VhCfg *secondary_cfg,
                                  VhShaderStage stage,
                                  uint8_t gpu_arch,
                                  uint32_t extra_var_in_loc_mask,
                                  bool vs_use_bda_attr = false) noexcept;

/** Returns true if `insn` is a Milestone 5 graphics or vertex-attribute/convert op. */
bool vh_is_supported_gfx(const VhInsn &insn) noexcept;

/**
 * Milestone 5 lowering context for Vertex, IDVS Varying, Fragment, and Programmable Blend
 * stages, covering all 27 `VH_LDISP_GFX` specs plus `DISCARD`, `LD_ATTR`/`LEA_ATTR`,
 * `LD_CVT`/`ST_CVT`, and `LD_PKA`/`LEA_PKA`.
 */
class VhGfxLower {
public:
    static constexpr uint32_t kMaxLocations = 32u;
    static constexpr uint32_t kMaxColorRts = 8u;

    VhGfxLower(SpvModule &mod,
               VhShaderStage stage,
               uint8_t gpu_arch,
               uint32_t rt_count,
               const VhGfxScanResult &scan,
               bool debug_symbols,
               bool early_fragment_tests = false,
               bool idvs_screen_space_pos = false,
               bool idvs_depth_clamp_enable = false,
               uint32_t idvs_meta_fau_offset_words = 0u,
               uint32_t idvs_frag_var_f16_mask = 0u,
               uint32_t idvs_frag_var_mixed_flat_mask = 0u,
               SpvId fau_buf = SpvId{0u},
               SpvTypeId t_ptr_ssbo_u32 = SpvTypeId{0u},
               uint8_t frag_rt_uint_mask = 0u,
               const std::array<uint16_t, kMaxColorRts> &frag_rt_swizzle = {
                   0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u});

    /** Declares stage Input/Output variables and built-ins; appends them to `out_interface`. */
    void declare_stage_interface(std::vector<SpvId> &out_interface);

    /** Emits stage-specific ExecutionModes (`OriginUpperLeft`, `DepthReplacing`) on `main_fn`. */
    void emit_execution_modes(SpvId main_fn);

    /** Emits function-scope state variables (`rt_color`, `rt_written`, `discarded`, `pos_written`). */
    void emit_function_vars();

    /** Initializes function-scope state variables at entry block start (after all OpVariables). */
    void init_function_state();

    /** Loads `VertexIndex` (u32) and `InstanceIndex` (u32) for Vertex stage preloading. */
    void emit_vertex_builtin_preloads(SpvId &out_vertex_index_u32, SpvId &out_instance_index_u32);

    /** Returns true if `gl_FragCoord` input built-in was declared for this fragment shader. */
    bool has_frag_coord() const noexcept { return gl_frag_coord_in_.valid(); }

    /** Computes Mali Valhall fragment `r59` preload: `((uint(gl_FragCoord.y) & 0xFFFF) << 16) | (uint(gl_FragCoord.x) & 0xFFFF)`. */
    SpvId emit_frag_pos_xy_u32();

    /** Returns true if `gl_PrimitiveID` input built-in was declared for this fragment shader. */
    bool has_primitive_id() const noexcept { return gl_primitive_id_in_.valid(); }

    /** Loads Mali Valhall fragment `r57` preload: `uint(gl_PrimitiveID)`. */
    SpvId emit_frag_primitive_id_u32();

    /** Returns true if `gl_FrontFacing` input built-in was declared for this fragment shader. */
    bool has_front_facing() const noexcept { return gl_front_facing_in_.valid(); }

    /** Computes Mali Valhall fragment `r58` (PrimitiveFlags) preload: `gl_FrontFacing ? 0u : 1u`
     *  (per Valhall v9/v10/v11 hardware ABI: bit 0 == 0 means front-facing). */
    SpvId emit_frag_front_facing_u32();

    /** Returns true if `gl_SampleMaskIn` input built-in was declared for this fragment shader. */
    bool has_sample_mask() const noexcept { return gl_sample_mask_in_.valid(); }

    /** Loads Mali Valhall fragment `r60`/`r61` coverage mask preload from `gl_SampleMaskIn[0] & 0xFFFFu`. */
    SpvId emit_frag_sample_mask_u32();

    /** Sets whether `ST_CVT` is currently lowering the IDVS varying shader (`secondary_code`). */
    void set_in_varying_pass(bool v) noexcept { in_varying_pass_ = v; }

    /** Loads Fragment Input Location `loc` as `vec4<float>` (also used by VhTexLower for VAR_TEX*). */
    SpvId load_varying_vec4(uint32_t loc);

    /** Lowers a single `VH_LDISP_GFX`, `VH_LOP_DISCARD`, or vertex/attribute/cvt memory op. */
    bool lower_insn(VhLowerCtx &ctx, const VhInsn &insn);

    /** Writes `gl_Position` at Vertex shader exit (using r0..r3 if ST_CVT did not write it). */
    void emit_vertex_exit(SpvId r0, SpvId r1, SpvId r2, SpvId r3);

    /** Handles PanVK IDVS LEA_BUF_IMM(tbl=61/60) + STORE position/varying writes. */
    void emit_idvs_buf_store(bool is_pos_buf, uint32_t byte_off, uint32_t xfer_bytes, const SpvId words[4]);

    /** Flushes Private IDVS varying shadow words to Location 0..15 Output variables. */
    void emit_vertex_vary_flush();

    /**
     * Captures primary Fragment output into `rt_color_vars_[0]` (falling back to r0..r3 when
     * no `BLEND`/`ST_TILE` executed) and returns the 4 `u32` words to seed a blend epilogue.
     */
    std::array<SpvId, 4> prepare_blend_epilogue_inputs(SpvId r0, SpvId r1, SpvId r2, SpvId r3);

    /** Loads `rt_color_vars_[0]` as 4 `u32` words to seed a chained blend epilogue. */
    std::array<SpvId, 4> load_rt0_u32x4();

    /** Stores final color outputs `Location 0..rt_count-1` at Fragment shader exit. */
    void emit_fragment_exit(SpvId r0, SpvId r1, SpvId r2, SpvId r3, bool after_blend_epilogue);

    bool uses_discard() const noexcept { return scan_.uses_discard || scan_.uses_atest; }
    bool writes_frag_depth() const noexcept { return scan_.uses_frag_depth; }
    bool skips_color_outputs() const noexcept {
        return (scan_.uses_frag_depth || scan_.uses_frag_stencil) && !scan_.uses_blend_op;
    }
    bool rt_may_be_written(uint32_t rt) const noexcept {
        if (skips_color_outputs()) return false;
        if (rt == 0u) return true;
        if (scan_.uses_st_tile) return true;
        return ((scan_.blend_rt_mask >> rt) & 1u) != 0u;
    }
    uint8_t frag_written_rt_mask() const noexcept {
        if (skips_color_outputs()) return 0u;
        if (scan_.uses_st_tile) return 0xFFu;
        return static_cast<uint8_t>(scan_.blend_rt_mask | 1u);
    }
    bool writes_frag_stencil() const noexcept { return scan_.uses_frag_stencil; }

private:
    bool lower_ld_attr(VhLowerCtx &ctx, const VhInsn &insn, bool is_lea, bool is_imm);
    bool lower_st_cvt(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_ld_cvt(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_ld_pka(VhLowerCtx &ctx, const VhInsn &insn, bool is_lea);
    bool lower_ld_var(VhLowerCtx &ctx, const VhInsn &insn, const VhLowerRule &rule);
    bool lower_ld_var_special(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_discard(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_atest(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_zs_emit(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_blend(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_ld_tile(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_st_tile(VhLowerCtx &ctx, const VhInsn &insn);

    SpvId pack_u32x4_to_v4f32(SpvId w0, SpvId w1, SpvId w2, SpvId w3);
    SpvId decode_tile_rt_u32(VhLowerCtx &ctx, const VhInsn &insn);
    SpvId load_subpass_input_v4f32(uint32_t rt);
    void store_gl_position(SpvId v4f32);
    void emit_idvs_position_write(const SpvId w[4]);
    void store_gl_point_size(SpvId f32_val);

    SpvModule &mod_;
    VhShaderStage stage_;
    uint8_t gpu_arch_ = 11u;
    uint32_t rt_count_ = 1u;
    VhGfxScanResult scan_;
    bool debug_symbols_ = false;
    bool early_fragment_tests_ = false;
    bool idvs_screen_space_pos_ = false;
    bool idvs_depth_clamp_enable_ = false;
    uint32_t idvs_meta_fau_offset_words_ = 0u;
    uint32_t idvs_frag_var_f16_mask_ = 0u;
    uint32_t idvs_frag_var_mixed_flat_mask_ = 0u;
    uint8_t frag_rt_uint_mask_ = 0u;
    std::array<uint16_t, kMaxColorRts> frag_rt_swizzle_ = {
        0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u};
    SpvId fau_buf_{0u};
    SpvTypeId t_ptr_ssbo_u32_{0u};
    bool in_varying_pass_ = false;

    // Vertex stage interface
    SpvId gl_per_vertex_out_{0u};
    SpvId gl_vertex_index_in_{0u};
    SpvId gl_instance_index_in_{0u};
    std::array<SpvId, kMaxLocations> attr_in_vars_;
    std::array<SpvId, kMaxLocations> var_out_vars_;
    SpvId pos_written_var_{0u};
    std::array<SpvId, 64> vary_priv_words_;

    // Fragment stage interface
    SpvId gl_frag_coord_in_{0u};
    SpvId gl_front_facing_in_{0u};
    SpvId gl_primitive_id_in_{0u};
    SpvId gl_sample_mask_in_{0u};
    SpvId gl_frag_depth_out_{0u};
    SpvId gl_frag_stencil_out_{0u};
    std::array<SpvId, kMaxLocations> var_in_vars_;
    std::array<SpvId, 16> var_in_flat_shadow_vars_;
    std::array<SpvId, kMaxColorRts> color_out_vars_;
    SpvTypeId t_subpass_img_{0u};
    std::array<SpvId, kMaxColorRts> subpass_input_vars_;

    // Function-local fragment state
    std::array<SpvId, kMaxColorRts> rt_color_vars_;
    std::array<SpvId, kMaxColorRts> rt_written_vars_;
    SpvId discarded_var_{0u};
};

}  // namespace v2s
