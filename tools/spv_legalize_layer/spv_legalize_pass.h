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
};

struct LegalizeResult {
    uint32_t promoted_composites = 0;
    uint32_t stripped_capabilities = 0;
    uint32_t stripped_instructions = 0;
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

}  // namespace spv_legalize
