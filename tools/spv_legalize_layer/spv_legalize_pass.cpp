/* SPDX-License-Identifier: MIT */
#include "spv_legalize_pass.h"

#include <algorithm>
#include <cstring>

namespace spv_legalize {

namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint16_t kOpConstantComposite = 44u;
constexpr uint16_t kOpSpecConstantTrue = 48u;
constexpr uint16_t kOpSpecConstantFalse = 49u;
constexpr uint16_t kOpSpecConstant = 50u;
constexpr uint16_t kOpSpecConstantComposite = 51u;
constexpr uint16_t kOpSpecConstantOp = 52u;
constexpr uint16_t kOpFunction = 54u;

/* Hard cap on SPIR-V ID bound to avoid unbounded allocation on corrupt headers. */
constexpr uint32_t kMaxSafeBound = 16u * 1024u * 1024u;

inline bool is_spec_const_opcode(uint16_t op) noexcept {
    return op == kOpSpecConstantTrue || op == kOpSpecConstantFalse ||
           op == kOpSpecConstant || op == kOpSpecConstantComposite ||
           op == kOpSpecConstantOp;
}

}  // namespace

LegalizeResult legalize_spec_const_composites(const uint32_t *words,
                                              size_t word_count,
                                              std::vector<uint32_t> &out_words) {
    LegalizeResult res{};
    if (!words || word_count < 5u || words[0] != kSpirvMagic) {
        return res;
    }

    const uint32_t bound = words[3];
    if (bound == 0u || bound > kMaxSafeBound) {
        return res;
    }

    std::vector<uint8_t> is_spec_id(bound, 0u);
    std::vector<size_t> rewrite_offsets;

    size_t pos = 5u;
    while (pos < word_count) {
        const uint32_t hdr = words[pos];
        const uint32_t wc = hdr >> 16;
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (wc == 0u || pos + wc > word_count) {
            break;
        }
        /* All global type and constant declarations precede OpFunction in SPIR-V. */
        if (op == kOpFunction) {
            break;
        }

        if (is_spec_const_opcode(op) && wc >= 3u) {
            const uint32_t result_id = words[pos + 2u];
            if (result_id < bound) {
                is_spec_id[result_id] = 1u;
            }
        } else if (op == kOpConstantComposite && wc >= 4u) {
            bool has_spec_operand = false;
            for (uint32_t k = 3u; k < wc; ++k) {
                const uint32_t op_id = words[pos + k];
                if (op_id < bound && is_spec_id[op_id] != 0u) {
                    has_spec_operand = true;
                    break;
                }
            }
            if (has_spec_operand) {
                rewrite_offsets.push_back(pos);
                const uint32_t result_id = words[pos + 2u];
                if (result_id < bound) {
                    is_spec_id[result_id] = 1u;
                }
            }
        }
        pos += wc;
    }

    if (rewrite_offsets.empty()) {
        return res;
    }

    out_words.resize(word_count);
    std::memcpy(out_words.data(), words, word_count * sizeof(uint32_t));
    for (size_t off : rewrite_offsets) {
        out_words[off] = (out_words[off] & 0xFFFF0000u) | static_cast<uint32_t>(kOpSpecConstantComposite);
    }

    res.promoted_composites = static_cast<uint32_t>(rewrite_offsets.size());
    res.modified = true;
    return res;
}

}  // namespace spv_legalize
