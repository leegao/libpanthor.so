/* SPDX-License-Identifier: MIT */
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace spv_legalize {

struct LegalizeOptions {
    /* Strip OpCapability StencilExportEXT + SPV_EXT_shader_stencil_export +
     * StencilRefReplacingEXT + FragStencilRefEXT output variable/stores when
     * the target VkDevice does not enable VK_EXT_shader_stencil_export. */
    bool strip_stencil_export = false;
    /* Strip OpCapability ShaderViewportIndexLayerEXT +
     * SPV_EXT_shader_viewport_index_layer + non-Geometry Output Layer /
     * ViewportIndex variables/stores when the target VkDevice does not enable
     * VK_EXT_shader_viewport_index_layer or Vulkan 1.2 shaderOutputLayer/ViewportIndex. */
    bool strip_viewport_index_layer = false;
    /* Lower single-stream OpCapability GeometryStreams (54) modules by
     * stripping GeometryStreams and Stream 0 decorations, rewriting
     * OpEmitStreamVertex/OpEndStreamPrimitive for stream 0 to
     * OpEmitVertex/OpEndPrimitive, and dropping non-zero constant stream emits. */
    bool lower_geometry_streams = false;
};

struct LegalizeResult {
    uint32_t promoted_composites = 0;
    uint32_t stripped_capabilities = 0;
    uint32_t stripped_instructions = 0;
    uint32_t lowered_stream_ops = 0;
    bool modified = false;
};

struct InterfaceLegalizeResult {
    uint32_t widened_outputs = 0;
    bool modified = false;
};

/**
 * Legalizes SPIR-V modules that illegally emit OpConstantComposite (opcode 44)
 * with specialization-constant operands (an upstream DXVK bug rejected by strict
 * Vulkan drivers such as Arm Mali DDK r54p3).
 *
 * Any OpConstantComposite referencing a specialization constant (directly or
 * transitively through another promoted OpConstantComposite) is rewritten in-place
 * to OpSpecConstantComposite (opcode 51), which shares the exact binary word layout.
 *
 * Zero-copy fast path: if no instructions require promotion, `out_words` is left
 * untouched and `result.modified == false`.
 */
LegalizeResult legalize_spec_const_composites(const uint32_t *words,
                                              size_t word_count,
                                              std::vector<uint32_t> &out_words);

/**
 * Runs all enabled SPIR-V legalization passes (spec-constant composite promotion
 * and optional unsupported capability/extension stripping).
 *
 * Zero-copy fast path: if no pass modifies the module, `out_words` is left
 * untouched and `result.modified == false`.
 */
LegalizeResult legalize_spirv_module(const uint32_t *words,
                                     size_t word_count,
                                     const LegalizeOptions &opts,
                                     std::vector<uint32_t> &out_words);

/**
 * Widens Vertex Shader Output variables at Location N whose vector width is
 * strictly narrower than the matching Fragment Shader Input variable at
 * Location N (for matching scalar element types f32/i32/u32 and Component 0).
 *
 * DXVK can emit e.g. VS Output float at Location 9 paired with FS Input vec2
 * at Location 9. Strict drivers such as Arm Mali DDK r54p3 reject narrower-VS
 * to wider-FS Location mismatches with VK_ERROR_INITIALIZATION_FAILED.
 *
 * Extra trailing lanes are zero-padded with OpConstantNull of the scalar
 * element type. Output variables referenced by instructions other than OpStore
 * inside function bodies (e.g. OpLoad, OpAccessChain) are skipped to preserve
 * pointer-type invariants.
 *
 * Zero-copy fast path: if no Location requires widening, `out_vs_words` is
 * left untouched and `result.modified == false`.
 */
InterfaceLegalizeResult legalize_vs_fs_location_widths(const uint32_t *vs_words,
                                                       size_t vs_word_count,
                                                       const uint32_t *fs_words,
                                                       size_t fs_word_count,
                                                       std::vector<uint32_t> &out_vs_words);

}  // namespace spv_legalize
