/* SPDX-License-Identifier: MIT */
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace spv_legalize {

struct LegalizeResult {
    uint32_t promoted_composites = 0;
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

}  // namespace spv_legalize
