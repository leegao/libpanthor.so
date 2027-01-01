/* SPDX-License-Identifier: MIT */
#include "spv_legalize_pass.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>

namespace spv_legalize {

namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;

/* SPIR-V opcodes */
constexpr uint16_t kOpName = 5u;
constexpr uint16_t kOpExtension = 10u;
constexpr uint16_t kOpEntryPoint = 15u;
constexpr uint16_t kOpExecutionMode = 16u;
constexpr uint16_t kOpCapability = 17u;
constexpr uint16_t kOpTypeInt = 21u;
constexpr uint16_t kOpTypeFloat = 22u;
constexpr uint16_t kOpTypeVector = 23u;
constexpr uint16_t kOpTypePointer = 32u;
constexpr uint16_t kOpConstant = 43u;
constexpr uint16_t kOpConstantComposite = 44u;
constexpr uint16_t kOpConstantNull = 46u;
constexpr uint16_t kOpSpecConstantTrue = 48u;
constexpr uint16_t kOpSpecConstantFalse = 49u;
constexpr uint16_t kOpSpecConstant = 50u;
constexpr uint16_t kOpSpecConstantComposite = 51u;
constexpr uint16_t kOpSpecConstantOp = 52u;
constexpr uint16_t kOpFunction = 54u;
constexpr uint16_t kOpFunctionCall = 57u;
constexpr uint16_t kOpVariable = 59u;
constexpr uint16_t kOpLoad = 61u;
constexpr uint16_t kOpStore = 62u;
constexpr uint16_t kOpCopyMemory = 63u;
constexpr uint16_t kOpCopyMemorySized = 64u;
constexpr uint16_t kOpAccessChain = 65u;
constexpr uint16_t kOpInBoundsAccessChain = 66u;
constexpr uint16_t kOpPtrAccessChain = 67u;
constexpr uint16_t kOpInBoundsPtrAccessChain = 70u;
constexpr uint16_t kOpDecorate = 71u;
constexpr uint16_t kOpMemberDecorate = 72u;
constexpr uint16_t kOpCompositeConstruct = 80u;
constexpr uint16_t kOpCopyObject = 83u;
constexpr uint16_t kOpSelect = 169u;
constexpr uint16_t kOpEmitVertex = 218u;
constexpr uint16_t kOpEndPrimitive = 219u;
constexpr uint16_t kOpEmitStreamVertex = 220u;
constexpr uint16_t kOpEndStreamPrimitive = 221u;
constexpr uint16_t kOpPhi = 245u;

/* SPIR-V capabilities */
constexpr uint32_t kCapGeometryStreams = 54u;
constexpr uint32_t kCapStencilExportEXT = 5013u;
constexpr uint32_t kCapShaderViewportIndexLayerEXT = 5254u;

/* SPIR-V execution models / modes */
constexpr uint32_t kExecModelGeometry = 3u;
constexpr uint32_t kExecModeStencilRefReplacingEXT = 5027u;

/* SPIR-V decorations / built-ins / storage classes */
constexpr uint32_t kDecorationBuiltIn = 11u;
constexpr uint32_t kDecorationLocation = 30u;
constexpr uint32_t kDecorationComponent = 31u;
constexpr uint32_t kDecorationStream = 29u;
constexpr uint32_t kBuiltInLayer = 9u;
constexpr uint32_t kBuiltInViewportIndex = 10u;
constexpr uint32_t kBuiltInFragStencilRefEXT = 5014u;
constexpr uint32_t kStorageClassInput = 1u;
constexpr uint32_t kStorageClassOutput = 3u;

/* Hard cap on SPIR-V ID bound to avoid unbounded allocation on corrupt headers. */
constexpr uint32_t kMaxSafeBound = 16u * 1024u * 1024u;

inline uint32_t make_op_word(uint16_t op, uint32_t wc) noexcept {
    return (wc << 16) | static_cast<uint32_t>(op);
}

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

bool lower_geometry_streams_pass(const uint32_t *words,
                                 size_t word_count,
                                 const LegalizeOptions &opts,
                                 std::vector<uint32_t> &out_words,
                                 LegalizeResult &res) {
    if (!opts.lower_geometry_streams) {
        return false;
    }
    if (!words || word_count < 5u || words[0] != kSpirvMagic) {
        return false;
    }
    const uint32_t bound = words[3];
    if (bound == 0u || bound > kMaxSafeBound) {
        return false;
    }

    /* Fast pre-scan: require OpCapability GeometryStreams (54). */
    bool found_geom_streams_cap = false;
    size_t pos = 5u;
    while (pos < word_count) {
        const uint32_t hdr = words[pos];
        const uint32_t wc = hdr >> 16;
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (wc == 0u || pos + wc > word_count) break;
        if (op == kOpFunction) break;
        if (op == kOpCapability && wc >= 2u && words[pos + 1u] == kCapGeometryStreams) {
            found_geom_streams_cap = true;
            break;
        }
        pos += wc;
    }
    if (!found_geom_streams_cap) {
        return false;
    }

    /* Collect integer constant values so stream operand IDs can be resolved. */
    std::unordered_map<uint32_t, uint32_t> int_type_widths;
    std::unordered_map<uint32_t, uint64_t> int_consts;
    pos = 5u;
    while (pos < word_count) {
        const uint32_t hdr = words[pos];
        const uint32_t wc = hdr >> 16;
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (wc == 0u || pos + wc > word_count) break;
        if (op == kOpFunction) break;

        if (op == kOpTypeInt && wc >= 4u) {
            int_type_widths[words[pos + 1u]] = words[pos + 2u];
        } else if (op == kOpConstant && wc >= 4u) {
            const uint32_t type_id = words[pos + 1u];
            const uint32_t res_id = words[pos + 2u];
            auto tit = int_type_widths.find(type_id);
            if (tit != int_type_widths.end()) {
                uint64_t val = static_cast<uint64_t>(words[pos + 3u]);
                if (tit->second == 64u && wc >= 5u) {
                    val |= (static_cast<uint64_t>(words[pos + 4u]) << 32);
                }
                int_consts[res_id] = val;
            }
        } else if (op == kOpConstantNull && wc == 3u) {
            const uint32_t type_id = words[pos + 1u];
            const uint32_t res_id = words[pos + 2u];
            if (int_type_widths.find(type_id) != int_type_widths.end()) {
                int_consts[res_id] = 0u;
            }
        }
        pos += wc;
    }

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

        if (op == kOpCapability && wc >= 2u && words[pos + 1u] == kCapGeometryStreams) {
            ++res.stripped_capabilities;
            ++res.stripped_instructions;
            pos += wc;
            continue;
        }
        if (op == kOpDecorate && wc >= 4u &&
            words[pos + 2u] == kDecorationStream && words[pos + 3u] == 0u) {
            ++res.stripped_instructions;
            pos += wc;
            continue;
        }
        if (op == kOpMemberDecorate && wc >= 5u &&
            words[pos + 3u] == kDecorationStream && words[pos + 4u] == 0u) {
            ++res.stripped_instructions;
            pos += wc;
            continue;
        }
        if ((op == kOpEmitStreamVertex || op == kOpEndStreamPrimitive) && wc == 2u) {
            const uint32_t stream_id = words[pos + 1u];
            auto cit = int_consts.find(stream_id);
            if (cit != int_consts.end()) {
                if (cit->second == 0u) {
                    const uint16_t new_op =
                        (op == kOpEmitStreamVertex) ? kOpEmitVertex : kOpEndPrimitive;
                    emitted.push_back(make_op_word(new_op, 1u));
                    ++res.lowered_stream_ops;
                } else {
                    ++res.stripped_instructions;
                }
                pos += wc;
                continue;
            }
        }

        emitted.insert(emitted.end(), words + pos, words + pos + wc);
        pos += wc;
    }

    out_words = std::move(emitted);
    res.modified = true;
    return true;
}

enum class ScalarKind : uint8_t {
    kNone = 0,
    kFloat = 1,
    kInt = 2,
};

struct ScalarTypeDesc {
    ScalarKind kind = ScalarKind::kNone;
    uint32_t bit_width = 0;
    uint32_t signedness = 0;

    bool operator==(const ScalarTypeDesc &o) const noexcept {
        return kind == o.kind && bit_width == o.bit_width && signedness == o.signedness;
    }
};

struct VectorTypeDesc {
    uint32_t elem_type_id = 0;
    uint32_t count = 0;
};

struct PointerTypeDesc {
    uint32_t storage_class = 0;
    uint32_t pointee_type_id = 0;
};

struct LocationVarInfo {
    uint32_t var_id = 0;
    uint32_t location = 0;
    uint32_t elem_type_id = 0;
    ScalarTypeDesc scalar{};
    uint32_t width = 0;
    bool has_initializer = false;
};

struct ModuleInterfaceScan {
    uint32_t bound = 0;
    size_t first_func_pos = 0;
    std::unordered_map<uint32_t, LocationVarInfo> loc_vars;
    /* Key: (uint64_t(elem_type_id) << 32) | count -> existing OpTypeVector ID */
    std::unordered_map<uint64_t, uint32_t> existing_vec_types;
    /* Key: pointee_type_id -> existing OpTypePointer Output ID */
    std::unordered_map<uint32_t, uint32_t> existing_ptr_out_types;
    /* Key: elem_type_id -> existing OpConstantNull ID */
    std::unordered_map<uint32_t, uint32_t> existing_null_consts;
};

inline uint64_t vec_type_key(uint32_t elem_type_id, uint32_t count) noexcept {
    return (static_cast<uint64_t>(elem_type_id) << 32) | static_cast<uint64_t>(count);
}

bool scan_module_interface(const uint32_t *words,
                           size_t word_count,
                           uint32_t target_storage_class,
                           ModuleInterfaceScan &out) {
    if (!words || word_count < 5u || words[0] != kSpirvMagic) {
        return false;
    }
    const uint32_t bound = words[3];
    if (bound == 0u || bound > kMaxSafeBound) {
        return false;
    }
    out.bound = bound;
    out.first_func_pos = word_count;

    std::unordered_map<uint32_t, uint32_t> var_location;
    std::unordered_map<uint32_t, uint32_t> var_component;
    std::unordered_map<uint32_t, ScalarTypeDesc> scalar_types;
    std::unordered_map<uint32_t, VectorTypeDesc> vector_types;
    std::unordered_map<uint32_t, PointerTypeDesc> pointer_types;

    size_t pos = 5u;
    while (pos < word_count) {
        const uint32_t hdr = words[pos];
        const uint32_t wc = hdr >> 16;
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (wc == 0u || pos + wc > word_count) break;
        if (op == kOpFunction) {
            out.first_func_pos = pos;
            break;
        }

        if (op == kOpDecorate && wc >= 4u) {
            const uint32_t target = words[pos + 1u];
            const uint32_t dec = words[pos + 2u];
            if (dec == kDecorationLocation) {
                var_location[target] = words[pos + 3u];
            } else if (dec == kDecorationComponent) {
                var_component[target] = words[pos + 3u];
            }
        } else if (op == kOpTypeFloat && wc >= 3u) {
            const uint32_t id = words[pos + 1u];
            const uint32_t bits = words[pos + 2u];
            if (bits == 32u) {
                scalar_types[id] = ScalarTypeDesc{ScalarKind::kFloat, bits, 0u};
            }
        } else if (op == kOpTypeInt && wc >= 4u) {
            const uint32_t id = words[pos + 1u];
            const uint32_t bits = words[pos + 2u];
            const uint32_t sign = words[pos + 3u];
            if (bits == 32u) {
                scalar_types[id] = ScalarTypeDesc{ScalarKind::kInt, bits, sign};
            }
        } else if (op == kOpTypeVector && wc >= 4u) {
            const uint32_t id = words[pos + 1u];
            const uint32_t elem = words[pos + 2u];
            const uint32_t cnt = words[pos + 3u];
            vector_types[id] = VectorTypeDesc{elem, cnt};
            out.existing_vec_types[vec_type_key(elem, cnt)] = id;
        } else if (op == kOpTypePointer && wc >= 4u) {
            const uint32_t id = words[pos + 1u];
            const uint32_t sc = words[pos + 2u];
            const uint32_t pointee = words[pos + 3u];
            pointer_types[id] = PointerTypeDesc{sc, pointee};
            if (sc == kStorageClassOutput) {
                out.existing_ptr_out_types[pointee] = id;
            }
        } else if (op == kOpConstantNull && wc == 3u) {
            const uint32_t type_id = words[pos + 1u];
            const uint32_t const_id = words[pos + 2u];
            out.existing_null_consts[type_id] = const_id;
        } else if (op == kOpVariable && wc >= 4u) {
            const uint32_t ptr_id = words[pos + 1u];
            const uint32_t var_id = words[pos + 2u];
            const uint32_t sc = words[pos + 3u];
            if (sc != target_storage_class) {
                pos += wc;
                continue;
            }
            auto loc_it = var_location.find(var_id);
            if (loc_it == var_location.end()) {
                pos += wc;
                continue;
            }
            /* Skip non-zero Component packing: sub-location slices have distinct semantics. */
            auto comp_it = var_component.find(var_id);
            if (comp_it != var_component.end() && comp_it->second != 0u) {
                pos += wc;
                continue;
            }
            auto ptr_it = pointer_types.find(ptr_id);
            if (ptr_it == pointer_types.end() || ptr_it->second.storage_class != target_storage_class) {
                pos += wc;
                continue;
            }
            const uint32_t pointee = ptr_it->second.pointee_type_id;
            LocationVarInfo info{};
            info.var_id = var_id;
            info.location = loc_it->second;
            info.has_initializer = (wc > 4u);

            auto sc_it = scalar_types.find(pointee);
            if (sc_it != scalar_types.end()) {
                info.elem_type_id = pointee;
                info.scalar = sc_it->second;
                info.width = 1u;
            } else {
                auto vec_it = vector_types.find(pointee);
                if (vec_it != vector_types.end() && vec_it->second.count >= 2u && vec_it->second.count <= 4u) {
                    auto elem_it = scalar_types.find(vec_it->second.elem_type_id);
                    if (elem_it != scalar_types.end()) {
                        info.elem_type_id = vec_it->second.elem_type_id;
                        info.scalar = elem_it->second;
                        info.width = vec_it->second.count;
                    }
                }
            }
            if (info.width > 0u) {
                /* If two variables share a location (e.g. component-packed), mark invalid by width=0. */
                auto existing = out.loc_vars.find(info.location);
                if (existing != out.loc_vars.end()) {
                    existing->second.width = 0u;
                } else {
                    out.loc_vars[info.location] = info;
                }
            }
        }
        pos += wc;
    }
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
    size_t src_count = res.modified ? out_words.size() : word_count;

    std::vector<uint32_t> cap_out;
    if (strip_unsupported_capabilities(src_words, src_count, opts, cap_out, res)) {
        out_words = std::move(cap_out);
        src_words = out_words.data();
        src_count = out_words.size();
    }

    std::vector<uint32_t> gs_out;
    if (lower_geometry_streams_pass(src_words, src_count, opts, gs_out, res)) {
        out_words = std::move(gs_out);
    }
    return res;
}

InterfaceLegalizeResult legalize_vs_fs_location_widths(const uint32_t *vs_words,
                                                       size_t vs_word_count,
                                                       const uint32_t *fs_words,
                                                       size_t fs_word_count,
                                                       std::vector<uint32_t> &out_vs_words) {
    InterfaceLegalizeResult res{};
    ModuleInterfaceScan vs_scan{};
    ModuleInterfaceScan fs_scan{};
    if (!scan_module_interface(vs_words, vs_word_count, kStorageClassOutput, vs_scan) ||
        !scan_module_interface(fs_words, fs_word_count, kStorageClassInput, fs_scan)) {
        return res;
    }
    if (vs_scan.first_func_pos >= vs_word_count) {
        return res;
    }

    struct WidenPlan {
        uint32_t var_id = 0;
        uint32_t elem_type_id = 0;
        uint32_t old_width = 0;
        uint32_t target_width = 0;
        uint32_t vec_type_id = 0;
        uint32_t ptr_type_id = 0;
        uint32_t null_const_id = 0;
        bool unsafe_use = false;
    };

    std::unordered_map<uint32_t, WidenPlan> plans_by_var;
    for (const auto &kv : fs_scan.loc_vars) {
        const uint32_t loc = kv.first;
        const LocationVarInfo &fs_var = kv.second;
        if (fs_var.width < 2u || fs_var.width > 4u) continue;

        auto vs_it = vs_scan.loc_vars.find(loc);
        if (vs_it == vs_scan.loc_vars.end()) continue;
        const LocationVarInfo &vs_var = vs_it->second;
        if (vs_var.width == 0u || vs_var.width >= fs_var.width || vs_var.has_initializer) continue;
        if (!(vs_var.scalar == fs_var.scalar)) continue;

        WidenPlan plan{};
        plan.var_id = vs_var.var_id;
        plan.elem_type_id = vs_var.elem_type_id;
        plan.old_width = vs_var.width;
        plan.target_width = fs_var.width;
        plans_by_var[vs_var.var_id] = plan;
    }

    if (plans_by_var.empty()) {
        return res;
    }

    /* Verify candidate VS Output variables are only referenced as OpStore pointers in functions. */
    auto mark_unsafe = [&](uint32_t id) {
        auto it = plans_by_var.find(id);
        if (it != plans_by_var.end()) {
            it->second.unsafe_use = true;
        }
    };

    size_t pos = vs_scan.first_func_pos;
    while (pos < vs_word_count) {
        const uint32_t hdr = vs_words[pos];
        const uint32_t wc = hdr >> 16;
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (wc == 0u || pos + wc > vs_word_count) break;

        if (op == kOpStore && wc >= 3u) {
            mark_unsafe(vs_words[pos + 2u]);
        } else if (op == kOpLoad && wc >= 4u) {
            mark_unsafe(vs_words[pos + 3u]);
        } else if ((op == kOpAccessChain || op == kOpInBoundsAccessChain ||
                    op == kOpPtrAccessChain || op == kOpInBoundsPtrAccessChain) &&
                   wc >= 4u) {
            mark_unsafe(vs_words[pos + 3u]);
        } else if ((op == kOpCopyMemory || op == kOpCopyMemorySized) && wc >= 3u) {
            mark_unsafe(vs_words[pos + 1u]);
            mark_unsafe(vs_words[pos + 2u]);
        } else if (op == kOpFunctionCall && wc >= 5u) {
            for (uint32_t k = 4u; k < wc; ++k) mark_unsafe(vs_words[pos + k]);
        } else if (op == kOpCopyObject && wc >= 4u) {
            mark_unsafe(vs_words[pos + 3u]);
        } else if (op == kOpSelect && wc >= 6u) {
            mark_unsafe(vs_words[pos + 4u]);
            mark_unsafe(vs_words[pos + 5u]);
        } else if (op == kOpPhi && wc >= 5u) {
            for (uint32_t k = 3u; k + 1u < wc; k += 2u) mark_unsafe(vs_words[pos + k]);
        }
        pos += wc;
    }

    for (auto it = plans_by_var.begin(); it != plans_by_var.end();) {
        if (it->second.unsafe_use) {
            it = plans_by_var.erase(it);
        } else {
            ++it;
        }
    }

    if (plans_by_var.empty()) {
        return res;
    }

    /* Allocate or reuse OpTypeVector, OpTypePointer(Output), and OpConstantNull IDs.
     * New declarations and rewritten OpVariable instructions are emitted right before
     * the first OpFunction so reused types/constants never create forward references
     * and non-aggregate OpTypeVector declarations are never duplicated. */
    uint32_t next_id = vs_scan.bound;
    std::vector<uint32_t> appended_decls;

    for (auto &kv : plans_by_var) {
        WidenPlan &p = kv.second;

        const uint64_t vkey = vec_type_key(p.elem_type_id, p.target_width);
        auto vit = vs_scan.existing_vec_types.find(vkey);
        if (vit != vs_scan.existing_vec_types.end()) {
            p.vec_type_id = vit->second;
        } else {
            p.vec_type_id = next_id++;
            vs_scan.existing_vec_types[vkey] = p.vec_type_id;
            appended_decls.push_back(make_op_word(kOpTypeVector, 4u));
            appended_decls.push_back(p.vec_type_id);
            appended_decls.push_back(p.elem_type_id);
            appended_decls.push_back(p.target_width);
        }

        auto pit = vs_scan.existing_ptr_out_types.find(p.vec_type_id);
        if (pit != vs_scan.existing_ptr_out_types.end()) {
            p.ptr_type_id = pit->second;
        } else {
            p.ptr_type_id = next_id++;
            vs_scan.existing_ptr_out_types[p.vec_type_id] = p.ptr_type_id;
            appended_decls.push_back(make_op_word(kOpTypePointer, 4u));
            appended_decls.push_back(p.ptr_type_id);
            appended_decls.push_back(kStorageClassOutput);
            appended_decls.push_back(p.vec_type_id);
        }

        auto nit = vs_scan.existing_null_consts.find(p.elem_type_id);
        if (nit != vs_scan.existing_null_consts.end()) {
            p.null_const_id = nit->second;
        } else {
            p.null_const_id = next_id++;
            vs_scan.existing_null_consts[p.elem_type_id] = p.null_const_id;
            appended_decls.push_back(make_op_word(kOpConstantNull, 3u));
            appended_decls.push_back(p.elem_type_id);
            appended_decls.push_back(p.null_const_id);
        }
    }

    std::vector<uint32_t> emitted;
    emitted.reserve(vs_word_count + appended_decls.size() + plans_by_var.size() * 12u);
    emitted.insert(emitted.end(), vs_words, vs_words + 5u);

    std::vector<uint32_t> hoisted_vars;
    hoisted_vars.reserve(plans_by_var.size() * 4u);

    /* Emit global section, deferring rewritten OpVariable instructions until right before OpFunction. */
    pos = 5u;
    while (pos < vs_scan.first_func_pos) {
        const uint32_t hdr = vs_words[pos];
        const uint32_t wc = hdr >> 16;
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (wc == 0u || pos + wc > vs_scan.first_func_pos) {
            emitted.insert(emitted.end(), vs_words + pos, vs_words + vs_scan.first_func_pos);
            break;
        }
        if (op == kOpVariable && wc == 4u) {
            const uint32_t var_id = vs_words[pos + 2u];
            auto pit = plans_by_var.find(var_id);
            if (pit != plans_by_var.end()) {
                hoisted_vars.push_back(hdr);
                hoisted_vars.push_back(pit->second.ptr_type_id);
                hoisted_vars.push_back(var_id);
                hoisted_vars.push_back(kStorageClassOutput);
                pos += wc;
                continue;
            }
        }
        emitted.insert(emitted.end(), vs_words + pos, vs_words + pos + wc);
        pos += wc;
    }

    emitted.insert(emitted.end(), appended_decls.begin(), appended_decls.end());
    emitted.insert(emitted.end(), hoisted_vars.begin(), hoisted_vars.end());

    /* Emit function bodies, widening OpStore values to target_width with trailing OpConstantNull lanes. */
    pos = vs_scan.first_func_pos;
    while (pos < vs_word_count) {
        const uint32_t hdr = vs_words[pos];
        const uint32_t wc = hdr >> 16;
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (wc == 0u || pos + wc > vs_word_count) {
            emitted.insert(emitted.end(), vs_words + pos, vs_words + vs_word_count);
            break;
        }
        if (op == kOpStore && wc >= 3u) {
            const uint32_t ptr_id = vs_words[pos + 1u];
            auto pit = plans_by_var.find(ptr_id);
            if (pit != plans_by_var.end()) {
                const WidenPlan &p = pit->second;
                const uint32_t val_id = vs_words[pos + 2u];
                const uint32_t pad_lanes = p.target_width - p.old_width;
                const uint32_t comp_id = next_id++;

                emitted.push_back(make_op_word(kOpCompositeConstruct, 4u + pad_lanes));
                emitted.push_back(p.vec_type_id);
                emitted.push_back(comp_id);
                emitted.push_back(val_id);
                for (uint32_t k = 0u; k < pad_lanes; ++k) {
                    emitted.push_back(p.null_const_id);
                }

                emitted.push_back(hdr);
                emitted.push_back(ptr_id);
                emitted.push_back(comp_id);
                for (uint32_t k = 3u; k < wc; ++k) {
                    emitted.push_back(vs_words[pos + k]);
                }
                pos += wc;
                continue;
            }
        }
        emitted.insert(emitted.end(), vs_words + pos, vs_words + pos + wc);
        pos += wc;
    }

    emitted[3] = next_id;
    out_vs_words = std::move(emitted);
    res.widened_outputs = static_cast<uint32_t>(plans_by_var.size());
    res.modified = true;
    return res;
}

}  // namespace spv_legalize
