#pragma once

#include "analysis/vh_direct_desc_precheck.h"
#include "analysis/vh_dom.h"
#include "analysis/vh_liveness.h"
#include "frontend/vh_cfg.h"
#include "ir/spv_module.h"
#include "lower/vh_gfx_lower.h"
#include "lower/vh_mem_lower.h"

#include <cstdint>
#include <vector>

namespace v2s {

struct VhCfgTranslateOptions {
    uint8_t gpu_arch = 11u;
    VhShaderStage stage = VhShaderStage::Compute;
    uint32_t rt_count = 1u;
    const uint64_t *secondary_words = nullptr;
    size_t secondary_word_count = 0u;
    uint64_t spd_preload_mask = 0xFFULL;  // ProbeTest: registers preloaded from Set 0 Binding 0 [0..63]
    uint16_t spd_hw_preload_mask = 0u;    // VulkendReconciled: 16-bit hardware SPD Preload mask (R48..R63); 0 = preload all builtins
    uint8_t spd_ftz_mode = 0u;            // SPD flush_to_zero_mode (0=Preserve,1=DX11,2=Always,3=Abrupt)
    bool spd_suppress_nan = false;        // SPD suppress_nan bit
    bool spd_suppress_inf = false;        // SPD suppress_inf bit
    bool emit_float_controls = false;     // Emit SPIR-V Denorm/SignedZeroInfNanPreserve ExecutionModes when host supports them
    uint64_t output_reg_mask = 0xFFULL;   // Registers written to Set 0 Binding 1 at shader exit
    uint32_t fuzzer_trip_guard = 0u;      // 0 = disabled (normal/debug); >0 = opt-in fuzzer loop cap
    bool debug_symbols = false;
#ifndef NDEBUG
    bool validate_spirv = true;
#else
    bool validate_spirv = false;
#endif
    bool is_varying_only = false;
    bool force_state_machine = false;     // Testing knob: bypass reducible fast path
    VhComputeAbiMode abi_mode = VhComputeAbiMode::ProbeTest;
    vulkend_descriptor_layout_t descriptor_layout = vulkend_default_descriptor_layout();
    uint32_t workgroup_size[3] = {1u, 1u, 1u};
    uint32_t srt_ssbo_count = 0u;
    uint32_t wls_size_bytes = 0u;
    uint32_t tls_size_bytes = 0u;
    bool enable_bda_xlate_hook = false;
    bool early_fragment_tests = false;
    bool idvs_screen_space_pos = false;
    bool idvs_depth_clamp_enable = false;
    uint32_t idvs_vary_fau_offset_words = 0u;
    uint32_t idvs_meta_fau_offset_words = 0u;
    uint32_t fs_frame_arg_fau_offset_words = 0u;
    uint32_t idvs_frag_var_f16_mask = 0u;
    uint32_t idvs_frag_var_mixed_flat_mask = 0u;
    uint8_t frag_rt_uint_mask = 0u;
    std::array<uint16_t, 8> frag_rt_swizzle = {
        0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u};
    bool frag_use_bda_tex = false;
    uint32_t tex_msaa_mask = 0u;
    std::array<uint8_t, 32> tex_msaa_log2{};
    uint32_t tex_uint_mask = 0u;
    bool vs_use_bda_attr = false;
    bool compute_vertex_stage = false;
    bool enable_gpu_desc_walk = false;
    bool enable_bda_tlb = false;
    bool enable_bda_tlb_subgroup = false;
    bool enable_direct_desc_fastpath = false;
    bool direct_pka_aligned4 = false;
    bool mmu_mode_relaxed = false;
    const vulkend_diagnostics_sink_t *diag_sink = nullptr;
};

struct VhCfgTranslateStats {
    uint32_t num_blocks = 0u;
    uint32_t num_natural_loops = 0u;
    uint32_t num_synthetic_latches = 0u;
    uint32_t num_reducible_selections = 0u;
    uint32_t num_reducible_loops = 0u;
    uint32_t num_irreducible_fallbacks = 0u;
    uint32_t num_func_vars = 0u;
    uint32_t num_ssa_forwards = 0u;
    uint32_t num_loads = 0u;
    uint32_t num_stores = 0u;
    uint64_t cross_mask = 0ULL;
    bool is_irreducible = false;
    bool uses_bda = false;
    bool uses_bda_store = false;
    bool uses_wls = false;
    bool uses_tls = false;
    uint32_t used_ssbo_mask = 0u;
    uint32_t used_texture_mask = 0u;
    uint32_t used_sampler_mask = 0u;
    uint32_t used_storage_img_mask = 0u;
    bool uses_discard = false;
    bool writes_frag_depth = false;
    bool skips_color_outputs = false;
    uint8_t frag_written_rt_mask = 0xFFu;
    VhDirectDescTier direct_desc_tier = VhDirectDescTier::FullBdaFallback;
    uint8_t direct_pka_slot_count = 0u;
    std::array<uint16_t, 16> direct_pka_fau_words{};
    uint8_t direct_pka_off_count = 0u;
    std::array<uint16_t, 32> direct_pka_off_fau_words{};
};

/**
 * End-to-end Pass 1 -> Pass 2 -> Pass 3 -> Pass 4 -> Pass 5 -> Pass 6
 * translator for Valhall Compute, Vertex (+ optional IDVS varying), Fragment
 * (+ optional programmable Blend epilogue), and standalone Blend shaders.
 */
VhCfgStatus vh_translate_shader_cfg(const uint64_t *words,
                                    size_t word_count,
                                    const VhCfgTranslateOptions &opts,
                                    std::vector<uint32_t> &out_spirv,
                                    VhCfgTranslateStats *out_stats = nullptr,
                                    VhCfgDiag *out_diag = nullptr);

/**
 * Compute-stage convenience wrapper delegating to `vh_translate_shader_cfg`.
 *
 * ProbeTest SSBO layout (matches M2/M3 compute lockstep harness):
 *   Set 0 Binding 0 (in_buf, u32[]):  [0..63] = initial GPRs r0..r63, [64..127] = FAU u0..u63
 *   Set 0 Binding 1 (out_buf, u32[]): packed output registers in ascending bit order of output_reg_mask
 */
VhCfgStatus vh_translate_compute_cfg(const uint64_t *words,
                                     size_t word_count,
                                     const VhCfgTranslateOptions &opts,
                                     std::vector<uint32_t> &out_spirv,
                                     VhCfgTranslateStats *out_stats = nullptr,
                                     VhCfgDiag *out_diag = nullptr);

}  // namespace v2s
