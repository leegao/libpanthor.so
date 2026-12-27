/* SPDX-License-Identifier: MIT */
#include "spv_legalize_pass.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace spv_legalize {

namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;

/* SPIR-V opcodes */
constexpr uint16_t kOpName = 5u;
constexpr uint16_t kOpExtension = 10u;
constexpr uint16_t kOpEntryPoint = 15u;
constexpr uint16_t kOpExecutionMode = 16u;
constexpr uint16_t kOpCapability = 17u;
constexpr uint16_t kOpConstantComposite = 44u;
constexpr uint16_t kOpSpecConstantTrue = 48u;
constexpr uint16_t kOpSpecConstantFalse = 49u;
constexpr uint16_t kOpSpecConstant = 50u;
constexpr uint16_t kOpSpecConstantComposite = 51u;
constexpr uint16_t kOpSpecConstantOp = 52u;
constexpr uint16_t kOpFunction = 54u;
constexpr uint16_t kOpVariable = 59u;
constexpr uint16_t kOpStore = 62u;
constexpr uint16_t kOpAccessChain = 65u;
constexpr uint16_t kOpInBoundsAccessChain = 66u;
constexpr uint16_t kOpDecorate = 71u;

/* SPIR-V capabilities */
constexpr uint32_t kCapStencilExportEXT = 5013u;
constexpr uint32_t kCapShaderViewportIndexLayerEXT = 5254u;

/* SPIR-V execution models / modes */
constexpr uint32_t kExecModelGeometry = 3u;
constexpr uint32_t kExecModeStencilRefReplacingEXT = 5027u;

/* SPIR-V decorations / built-ins / storage classes */
constexpr uint32_t kDecorationBuiltIn = 11u;
constexpr uint32_t kBuiltInLayer = 9u;
constexpr uint32_t kBuiltInViewportIndex = 10u;
constexpr uint32_t kBuiltInFragStencilRefEXT = 5014u;
constexpr uint32_t kStorageClassOutput = 3u;

/* Hard cap on SPIR-V ID bound to avoid unbounded allocation on corrupt headers. */
constexpr uint32_t kMaxSafeBound = 16u * 1024u * 1024u;

inline bool is_spec_const_opcode(uint16_t op) noexcept {
    return op == kOpSpecConstantTrue || op == kOpSpecConstantFalse ||
           op == kOpSpecConstant || op == kOpSpecConstantComposite ||
           op == kOpSpecConstantOp;
}

std::string decode_spv_string(const uint32_t *words, size_t max_words, size_t *words_consumed) {
    std::string out;
    size_t w = 0u;
    for (; w < max_words; ++w) {
        const uint32_t val = words[w];
        for (int b = 0; b < 4; ++b) {
            const char c = static_cast<char>((val >> (b * 8)) & 0xFFu);
            if (c == '\0') {
                if (words_consumed) *words_consumed = w + 1u;
                return out;
            }
            out.push_back(c);
        }
    }
    if (words_consumed) *words_consumed = w;
    return out;
}

bool strip_unsupported_capabilities(const uint32_t *words,
                                    size_t word_count,
                                    const LegalizeOptions &opts,
                                    std::vector<uint32_t> &out_words,
                                    LegalizeResult &res) {
    if (!opts.strip_stencil_export && !opts.strip_viewport_index_layer) {
        return false;
    }
    if (!words || word_count < 5u || words[0] != kSpirvMagic) {
        return false;
    }
    const uint32_t bound = words[3];
    if (bound == 0u || bound > kMaxSafeBound) {
        return false;
    }

    /* Fast pre-scan: check whether any targeted capability or extension is present. */
    bool found_stencil_export = false;
    bool found_vp_layer = false;
    bool has_geometry_entry = false;

    size_t pos = 5u;
    while (pos < word_count) {
        const uint32_t hdr = words[pos];
        const uint32_t wc = hdr >> 16;
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (wc == 0u || pos + wc > word_count) break;
        if (op == kOpFunction) break;

        if (op == kOpCapability && wc >= 2u) {
            const uint32_t cap = words[pos + 1u];
            if (opts.strip_stencil_export && cap == kCapStencilExportEXT) {
                found_stencil_export = true;
            } else if (opts.strip_viewport_index_layer && cap == kCapShaderViewportIndexLayerEXT) {
                found_vp_layer = true;
            }
        } else if (op == kOpExtension && wc >= 2u) {
            const std::string ext = decode_spv_string(words + pos + 1u, wc - 1u, nullptr);
            if (opts.strip_stencil_export && ext == "SPV_EXT_shader_stencil_export") {
                found_stencil_export = true;
            } else if (opts.strip_viewport_index_layer && ext == "SPV_EXT_shader_viewport_index_layer") {
                found_vp_layer = true;
            }
        } else if (op == kOpEntryPoint && wc >= 4u) {
            if (words[pos + 1u] == kExecModelGeometry) {
                has_geometry_entry = true;
            }
        }
        pos += wc;
    }

    if (!found_stencil_export && !found_vp_layer) {
        return false;
    }

    /* Pass 1: Identify BuiltIn Output variables (and derived access-chain pointers) to strip. */
    std::vector<uint8_t> is_stencil_builtin(bound, 0u);
    std::vector<uint8_t> is_vplayer_builtin(bound, 0u);
    std::vector<uint8_t> stripped_vars(bound, 0u);
    std::vector<uint8_t> stripped_ptrs(bound, 0u);

    pos = 5u;
    while (pos < word_count) {
        const uint32_t hdr = words[pos];
        const uint32_t wc = hdr >> 16;
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (wc == 0u || pos + wc > word_count) break;

        if (op == kOpDecorate && wc >= 4u && words[pos + 2u] == kDecorationBuiltIn) {
            const uint32_t target = words[pos + 1u];
            const uint32_t bi = words[pos + 3u];
            if (target < bound) {
                if (found_stencil_export && bi == kBuiltInFragStencilRefEXT) {
                    is_stencil_builtin[target] = 1u;
                } else if (found_vp_layer && !has_geometry_entry &&
                           (bi == kBuiltInLayer || bi == kBuiltInViewportIndex)) {
                    is_vplayer_builtin[target] = 1u;
                }
            }
        } else if (op == kOpVariable && wc >= 4u) {
            const uint32_t id = words[pos + 2u];
            const uint32_t storage = words[pos + 3u];
            if (id < bound && storage == kStorageClassOutput) {
                if (is_stencil_builtin[id] || is_vplayer_builtin[id]) {
                    stripped_vars[id] = 1u;
                }
            }
        } else if ((op == kOpAccessChain || op == kOpInBoundsAccessChain) && wc >= 4u) {
            const uint32_t res_id = words[pos + 2u];
            const uint32_t base_id = words[pos + 3u];
            if (res_id < bound && base_id < bound &&
                (stripped_vars[base_id] || stripped_ptrs[base_id])) {
                stripped_ptrs[res_id] = 1u;
            }
        }
        pos += wc;
    }

    /* Pass 2: Emit filtered SPIR-V stream. */
    std::vector<uint32_t> emitted;
    emitted.reserve(word_count);
    emitted.insert(emitted.end(), words, words + 5u);

    pos = 5u;
    while (pos < word_count) {
        const uint32_t hdr = words[pos];
        const uint32_t wc = hdr >> 16;
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (wc == 0u || pos + wc > word_count) {
            emitted.insert(emitted.end(), words + pos, words + word_count);
            break;
        }

        bool drop = false;
        if (op == kOpCapability && wc >= 2u) {
            const uint32_t cap = words[pos + 1u];
            if ((found_stencil_export && cap == kCapStencilExportEXT) ||
                (found_vp_layer && cap == kCapShaderViewportIndexLayerEXT)) {
                drop = true;
                ++res.stripped_capabilities;
            }
        } else if (op == kOpExtension && wc >= 2u) {
            const std::string ext = decode_spv_string(words + pos + 1u, wc - 1u, nullptr);
            if ((found_stencil_export && ext == "SPV_EXT_shader_stencil_export") ||
                (found_vp_layer && ext == "SPV_EXT_shader_viewport_index_layer")) {
                drop = true;
            }
        } else if (op == kOpExecutionMode && wc >= 3u) {
            if (found_stencil_export && words[pos + 2u] == kExecModeStencilRefReplacingEXT) {
                drop = true;
            }
        } else if (op == kOpName && wc >= 2u) {
            const uint32_t target = words[pos + 1u];
            if (target < bound && stripped_vars[target]) {
                drop = true;
            }
        } else if (op == kOpDecorate && wc >= 2u) {
            const uint32_t target = words[pos + 1u];
            if (target < bound && stripped_vars[target]) {
                drop = true;
            }
        } else if (op == kOpVariable && wc >= 3u) {
            const uint32_t id = words[pos + 2u];
            if (id < bound && stripped_vars[id]) {
                drop = true;
            }
        } else if ((op == kOpAccessChain || op == kOpInBoundsAccessChain) && wc >= 3u) {
            const uint32_t res_id = words[pos + 2u];
            if (res_id < bound && stripped_ptrs[res_id]) {
                drop = true;
            }
        } else if (op == kOpStore && wc >= 2u) {
            const uint32_t ptr_id = words[pos + 1u];
            if (ptr_id < bound && (stripped_vars[ptr_id] || stripped_ptrs[ptr_id])) {
                drop = true;
            }
        } else if (op == kOpEntryPoint && wc >= 4u) {
            /* OpEntryPoint: [hdr] [exec_model] [entry_id] [name_words...] [interface_ids...] */
            size_t name_words = 0u;
            (void)decode_spv_string(words + pos + 3u, wc - 3u, &name_words);
            const size_t iface_start = 3u + name_words;
            if (iface_start <= wc) {
                std::vector<uint32_t> ep;
                ep.reserve(wc);
                ep.push_back(0u); /* placeholder header */
                for (size_t k = 1u; k < iface_start; ++k) {
                    ep.push_back(words[pos + k]);
                }
                for (size_t k = iface_start; k < wc; ++k) {
                    const uint32_t iface_id = words[pos + k];
                    if (iface_id < bound && stripped_vars[iface_id]) {
                        continue;
                    }
                    ep.push_back(iface_id);
                }
                ep[0] = (static_cast<uint32_t>(ep.size()) << 16) | static_cast<uint32_t>(kOpEntryPoint);
                emitted.insert(emitted.end(), ep.begin(), ep.end());
                pos += wc;
                continue;
            }
        }

        if (drop) {
            ++res.stripped_instructions;
        } else {
            emitted.insert(emitted.end(), words + pos, words + pos + wc);
        }
        pos += wc;
    }

    out_words = std::move(emitted);
    res.modified = true;
    return true;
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

LegalizeResult legalize_spirv_module(const uint32_t *words,
                                     size_t word_count,
                                     const LegalizeOptions &opts,
                                     std::vector<uint32_t> &out_words) {
    LegalizeResult res = legalize_spec_const_composites(words, word_count, out_words);

    const uint32_t *src_words = res.modified ? out_words.data() : words;
    const size_t src_count = res.modified ? out_words.size() : word_count;

    std::vector<uint32_t> cap_out;
    if (strip_unsupported_capabilities(src_words, src_count, opts, cap_out, res)) {
        out_words = std::move(cap_out);
    }
    return res;
}

}  // namespace spv_legalize
