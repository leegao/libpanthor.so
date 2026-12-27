/* SPDX-License-Identifier: MIT */
#include "spv_legalize_pass.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint16_t kOpName = 5u;
constexpr uint16_t kOpExtension = 10u;
constexpr uint16_t kOpEntryPoint = 15u;
constexpr uint16_t kOpExecutionMode = 16u;
constexpr uint16_t kOpCapability = 17u;
constexpr uint16_t kOpConstantTrue = 41u;
constexpr uint16_t kOpConstantComposite = 44u;
constexpr uint16_t kOpSpecConstantTrue = 48u;
constexpr uint16_t kOpSpecConstantComposite = 51u;
constexpr uint16_t kOpFunction = 54u;
constexpr uint16_t kOpVariable = 59u;
constexpr uint16_t kOpStore = 62u;
constexpr uint16_t kOpDecorate = 71u;

constexpr uint32_t kCapShader = 1u;
constexpr uint32_t kCapGeometry = 2u;
constexpr uint32_t kCapStencilExportEXT = 5013u;
constexpr uint32_t kCapShaderViewportIndexLayerEXT = 5254u;

constexpr uint32_t kExecModelVertex = 0u;
constexpr uint32_t kExecModelGeometry = 3u;
constexpr uint32_t kExecModelFragment = 4u;
constexpr uint32_t kExecModeOriginUpperLeft = 7u;
constexpr uint32_t kExecModeStencilRefReplacingEXT = 5027u;

constexpr uint32_t kDecorationBuiltIn = 11u;
constexpr uint32_t kBuiltInLayer = 9u;
constexpr uint32_t kBuiltInFragStencilRefEXT = 5014u;
constexpr uint32_t kStorageClassInput = 1u;
constexpr uint32_t kStorageClassOutput = 3u;

inline uint32_t op_word(uint16_t op, uint16_t wc) {
    return (static_cast<uint32_t>(wc) << 16) | static_cast<uint32_t>(op);
}

std::vector<uint32_t> make_header(uint32_t bound) {
    return {kSpirvMagic, 0x00010300u, 0u, bound, 0u};
}

void push_string_words(std::vector<uint32_t> &spv, const char *s) {
    const size_t len = std::strlen(s) + 1u;
    const size_t nwords = (len + 3u) / 4u;
    for (size_t w = 0; w < nwords; ++w) {
        uint32_t word = 0u;
        for (size_t b = 0; b < 4u; ++b) {
            const size_t idx = w * 4u + b;
            if (idx < len) {
                word |= static_cast<uint32_t>(static_cast<uint8_t>(s[idx])) << (b * 8u);
            }
        }
        spv.push_back(word);
    }
}

void push_extension(std::vector<uint32_t> &spv, const char *ext_name) {
    const size_t start = spv.size();
    spv.push_back(0u);
    push_string_words(spv, ext_name);
    spv[start] = op_word(kOpExtension, static_cast<uint16_t>(spv.size() - start));
}

bool has_opcode_with_arg(const std::vector<uint32_t> &spv, uint16_t target_op, uint32_t arg1) {
    size_t pos = 5u;
    while (pos < spv.size()) {
        const uint32_t wc = spv[pos] >> 16;
        const uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
        if (wc == 0u || pos + wc > spv.size()) break;
        if (op == target_op && wc >= 2u && spv[pos + 1u] == arg1) return true;
        pos += wc;
    }
    return false;
}

bool has_opcode(const std::vector<uint32_t> &spv, uint16_t target_op) {
    size_t pos = 5u;
    while (pos < spv.size()) {
        const uint32_t wc = spv[pos] >> 16;
        const uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
        if (wc == 0u || pos + wc > spv.size()) break;
        if (op == target_op) return true;
        pos += wc;
    }
    return false;
}

}  // namespace

int main() {
    /* Direct DXVK pattern: OpConstantComposite %v4bool %t0_bound x4 -> promoted to OpSpecConstantComposite. */
    {
        auto spv = make_header(16u);
        spv.push_back(op_word(kOpSpecConstantTrue, 3u));
        spv.push_back(2u); /* bool type */
        spv.push_back(5u); /* %t0_bound */

        const size_t comp_off = spv.size();
        spv.push_back(op_word(kOpConstantComposite, 7u));
        spv.push_back(3u); /* v4bool type */
        spv.push_back(6u); /* result */
        spv.push_back(5u);
        spv.push_back(5u);
        spv.push_back(5u);
        spv.push_back(5u);

        spv.push_back(op_word(kOpFunction, 5u));
        spv.push_back(1u);
        spv.push_back(7u);
        spv.push_back(0u);
        spv.push_back(4u);

        std::vector<uint32_t> out;
        auto lr = spv_legalize::legalize_spec_const_composites(spv.data(), spv.size(), out);
        CHECK(lr.modified);
        CHECK(lr.promoted_composites == 1u);
        CHECK(out.size() == spv.size());
        CHECK((out[comp_off] & 0xFFFFu) == kOpSpecConstantComposite);
        CHECK((out[comp_off] >> 16) == 7u);
        for (size_t i = 0; i < spv.size(); ++i) {
            if (i != comp_off) CHECK(out[i] == spv[i]);
        }
    }

    /* Transitive chain: OpConstantComposite #2 references promoted OpConstantComposite #1. */
    {
        auto spv = make_header(16u);
        spv.push_back(op_word(kOpSpecConstantTrue, 3u));
        spv.push_back(2u);
        spv.push_back(5u);

        const size_t c1_off = spv.size();
        spv.push_back(op_word(kOpConstantComposite, 5u));
        spv.push_back(3u);
        spv.push_back(6u);
        spv.push_back(5u);
        spv.push_back(5u);

        const size_t c2_off = spv.size();
        spv.push_back(op_word(kOpConstantComposite, 5u));
        spv.push_back(4u);
        spv.push_back(7u);
        spv.push_back(6u);
        spv.push_back(6u);

        std::vector<uint32_t> out;
        auto lr = spv_legalize::legalize_spec_const_composites(spv.data(), spv.size(), out);
        CHECK(lr.modified);
        CHECK(lr.promoted_composites == 2u);
        CHECK((out[c1_off] & 0xFFFFu) == kOpSpecConstantComposite);
        CHECK((out[c2_off] & 0xFFFFu) == kOpSpecConstantComposite);
    }

    /* Pure non-spec OpConstantComposite -> zero-copy no-op. */
    {
        auto spv = make_header(16u);
        spv.push_back(op_word(kOpConstantTrue, 3u));
        spv.push_back(2u);
        spv.push_back(5u);
        spv.push_back(op_word(kOpConstantComposite, 5u));
        spv.push_back(3u);
        spv.push_back(6u);
        spv.push_back(5u);
        spv.push_back(5u);

        std::vector<uint32_t> out;
        auto lr = spv_legalize::legalize_spec_const_composites(spv.data(), spv.size(), out);
        CHECK(!lr.modified);
        CHECK(lr.promoted_composites == 0u);
        CHECK(out.empty());
    }

    /* Strip StencilExportEXT + SPV_EXT_shader_stencil_export + FragStencilRefEXT var/store while keeping Input Layer. */
    {
        auto spv = make_header(20u);
        spv.push_back(op_word(kOpCapability, 2u)); spv.push_back(kCapShader);
        spv.push_back(op_word(kOpCapability, 2u)); spv.push_back(kCapGeometry);
        spv.push_back(op_word(kOpCapability, 2u)); spv.push_back(kCapStencilExportEXT);
        push_extension(spv, "SPV_EXT_shader_stencil_export");

        /* OpEntryPoint Fragment %1 "main" %10 (%gl_Layer Input) %11 (%gl_FragStencilRefEXT Output) */
        const size_t ep_off = spv.size();
        spv.push_back(0u);
        spv.push_back(kExecModelFragment);
        spv.push_back(1u);
        push_string_words(spv, "main");
        spv.push_back(10u);
        spv.push_back(11u);
        spv[ep_off] = op_word(kOpEntryPoint, static_cast<uint16_t>(spv.size() - ep_off));

        spv.push_back(op_word(kOpExecutionMode, 3u)); spv.push_back(1u); spv.push_back(kExecModeOriginUpperLeft);
        spv.push_back(op_word(kOpExecutionMode, 3u)); spv.push_back(1u); spv.push_back(kExecModeStencilRefReplacingEXT);

        /* OpName %11 "gl_FragStencilRefARB" */
        const size_t nm_off = spv.size();
        spv.push_back(0u);
        spv.push_back(11u);
        push_string_words(spv, "gl_FragStencilRefARB");
        spv[nm_off] = op_word(kOpName, static_cast<uint16_t>(spv.size() - nm_off));

        spv.push_back(op_word(kOpDecorate, 4u)); spv.push_back(10u); spv.push_back(kDecorationBuiltIn); spv.push_back(kBuiltInLayer);
        spv.push_back(op_word(kOpDecorate, 4u)); spv.push_back(11u); spv.push_back(kDecorationBuiltIn); spv.push_back(kBuiltInFragStencilRefEXT);

        spv.push_back(op_word(kOpVariable, 4u)); spv.push_back(4u); spv.push_back(10u); spv.push_back(kStorageClassInput);
        spv.push_back(op_word(kOpVariable, 4u)); spv.push_back(5u); spv.push_back(11u); spv.push_back(kStorageClassOutput);

        spv.push_back(op_word(kOpFunction, 5u)); spv.push_back(2u); spv.push_back(1u); spv.push_back(0u); spv.push_back(3u);
        spv.push_back(op_word(kOpStore, 3u)); spv.push_back(11u); spv.push_back(12u);

        spv_legalize::LegalizeOptions opts{};
        opts.strip_stencil_export = true;
        opts.strip_viewport_index_layer = true;

        std::vector<uint32_t> out;
        auto lr = spv_legalize::legalize_spirv_module(spv.data(), spv.size(), opts, out);
        CHECK(lr.modified);
        CHECK(lr.stripped_capabilities == 1u);
        CHECK(!has_opcode_with_arg(out, kOpCapability, kCapStencilExportEXT));
        CHECK(has_opcode_with_arg(out, kOpCapability, kCapGeometry));
        CHECK(!has_opcode(out, kOpExtension));
        CHECK(!has_opcode(out, kOpStore));
        CHECK(!has_opcode_with_arg(out, kOpName, 11u));
        CHECK(has_opcode_with_arg(out, kOpDecorate, 10u));
        CHECK(!has_opcode_with_arg(out, kOpDecorate, 11u));

        /* When options are disabled, zero-copy no-op. */
        std::vector<uint32_t> noop_out;
        spv_legalize::LegalizeOptions disabled_opts{};
        auto lr2 = spv_legalize::legalize_spirv_module(spv.data(), spv.size(), disabled_opts, noop_out);
        CHECK(!lr2.modified);
        CHECK(noop_out.empty());
    }

    /* Strip ShaderViewportIndexLayerEXT in Vertex shader, including Output BuiltIn Layer. */
    {
        auto spv = make_header(20u);
        spv.push_back(op_word(kOpCapability, 2u)); spv.push_back(kCapShader);
        spv.push_back(op_word(kOpCapability, 2u)); spv.push_back(kCapShaderViewportIndexLayerEXT);
        push_extension(spv, "SPV_EXT_shader_viewport_index_layer");

        const size_t ep_off = spv.size();
        spv.push_back(0u);
        spv.push_back(kExecModelVertex);
        spv.push_back(1u);
        push_string_words(spv, "main");
        spv.push_back(10u); /* Output gl_Layer */
        spv.push_back(12u); /* Other output */
        spv[ep_off] = op_word(kOpEntryPoint, static_cast<uint16_t>(spv.size() - ep_off));

        spv.push_back(op_word(kOpDecorate, 4u)); spv.push_back(10u); spv.push_back(kDecorationBuiltIn); spv.push_back(kBuiltInLayer);
        spv.push_back(op_word(kOpVariable, 4u)); spv.push_back(5u); spv.push_back(10u); spv.push_back(kStorageClassOutput);
        spv.push_back(op_word(kOpVariable, 4u)); spv.push_back(5u); spv.push_back(12u); spv.push_back(kStorageClassOutput);
        spv.push_back(op_word(kOpFunction, 5u)); spv.push_back(2u); spv.push_back(1u); spv.push_back(0u); spv.push_back(3u);
        spv.push_back(op_word(kOpStore, 3u)); spv.push_back(10u); spv.push_back(13u);
        spv.push_back(op_word(kOpStore, 3u)); spv.push_back(12u); spv.push_back(14u);

        spv_legalize::LegalizeOptions opts{};
        opts.strip_viewport_index_layer = true;
        std::vector<uint32_t> out;
        auto lr = spv_legalize::legalize_spirv_module(spv.data(), spv.size(), opts, out);
        CHECK(lr.modified);
        CHECK(lr.stripped_capabilities == 1u);
        CHECK(!has_opcode_with_arg(out, kOpCapability, kCapShaderViewportIndexLayerEXT));
        CHECK(!has_opcode(out, kOpExtension));
        CHECK(!has_opcode_with_arg(out, kOpDecorate, 10u));
        CHECK(!has_opcode_with_arg(out, kOpStore, 10u));
        CHECK(has_opcode_with_arg(out, kOpStore, 12u));
    }

    /* Geometry shader Output BuiltIn Layer must NOT be stripped even if strip_viewport_index_layer is true. */
    {
        auto spv = make_header(20u);
        spv.push_back(op_word(kOpCapability, 2u)); spv.push_back(kCapGeometry);
        spv.push_back(op_word(kOpCapability, 2u)); spv.push_back(kCapShaderViewportIndexLayerEXT);
        const size_t ep_off = spv.size();
        spv.push_back(0u);
        spv.push_back(kExecModelGeometry);
        spv.push_back(1u);
        push_string_words(spv, "main");
        spv.push_back(10u);
        spv[ep_off] = op_word(kOpEntryPoint, static_cast<uint16_t>(spv.size() - ep_off));
        spv.push_back(op_word(kOpDecorate, 4u)); spv.push_back(10u); spv.push_back(kDecorationBuiltIn); spv.push_back(kBuiltInLayer);
        spv.push_back(op_word(kOpVariable, 4u)); spv.push_back(5u); spv.push_back(10u); spv.push_back(kStorageClassOutput);
        spv.push_back(op_word(kOpFunction, 5u)); spv.push_back(2u); spv.push_back(1u); spv.push_back(0u); spv.push_back(3u);
        spv.push_back(op_word(kOpStore, 3u)); spv.push_back(10u); spv.push_back(13u);

        spv_legalize::LegalizeOptions opts{};
        opts.strip_viewport_index_layer = true;
        std::vector<uint32_t> out;
        auto lr = spv_legalize::legalize_spirv_module(spv.data(), spv.size(), opts, out);
        CHECK(lr.modified);
        CHECK(has_opcode_with_arg(out, kOpDecorate, 10u));
        CHECK(has_opcode_with_arg(out, kOpStore, 10u));
    }

    /* Invalid / truncated / non-SPIR-V buffers -> safe no-op. */
    {
        uint32_t bad[4] = {0xDEADBEEFu, 0u, 0u, 0u};
        std::vector<uint32_t> out;
        CHECK(!spv_legalize::legalize_spec_const_composites(bad, 4u, out).modified);
        CHECK(!spv_legalize::legalize_spec_const_composites(nullptr, 0u, out).modified);
    }

    std::printf("ALL test_spv_legalize_layer PASSED\n");
    return 0;
}
