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
constexpr uint16_t kOpTypeInt = 21u;
constexpr uint16_t kOpTypeFloat = 22u;
constexpr uint16_t kOpTypeVector = 23u;
constexpr uint16_t kOpTypePointer = 32u;
constexpr uint16_t kOpConstantTrue = 41u;
constexpr uint16_t kOpConstant = 43u;
constexpr uint16_t kOpConstantComposite = 44u;
constexpr uint16_t kOpConstantNull = 46u;
constexpr uint16_t kOpSpecConstantTrue = 48u;
constexpr uint16_t kOpSpecConstantComposite = 51u;
constexpr uint16_t kOpFunction = 54u;
constexpr uint16_t kOpVariable = 59u;
constexpr uint16_t kOpLoad = 61u;
constexpr uint16_t kOpStore = 62u;
constexpr uint16_t kOpDecorate = 71u;
constexpr uint16_t kOpCompositeConstruct = 80u;
constexpr uint16_t kOpEmitVertex = 218u;
constexpr uint16_t kOpEndPrimitive = 219u;
constexpr uint16_t kOpEmitStreamVertex = 220u;
constexpr uint16_t kOpEndStreamPrimitive = 221u;

constexpr uint32_t kCapShader = 1u;
constexpr uint32_t kCapGeometry = 2u;
constexpr uint32_t kCapGeometryStreams = 54u;
constexpr uint32_t kCapStencilExportEXT = 5013u;
constexpr uint32_t kCapShaderViewportIndexLayerEXT = 5254u;

constexpr uint32_t kExecModelVertex = 0u;
constexpr uint32_t kExecModelGeometry = 3u;
constexpr uint32_t kExecModelFragment = 4u;
constexpr uint32_t kExecModeOriginUpperLeft = 7u;
constexpr uint32_t kExecModeStencilRefReplacingEXT = 5027u;

constexpr uint32_t kDecorationBuiltIn = 11u;
constexpr uint32_t kDecorationLocation = 30u;
constexpr uint32_t kDecorationStream = 29u;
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

uint32_t count_opcode(const std::vector<uint32_t> &spv, uint16_t target_op) {
    uint32_t count = 0u;
    size_t pos = 5u;
    while (pos < spv.size()) {
        const uint32_t wc = spv[pos] >> 16;
        const uint16_t op = static_cast<uint16_t>(spv[pos] & 0xFFFFu);
        if (wc == 0u || pos + wc > spv.size()) break;
        if (op == target_op) ++count;
        pos += wc;
    }
    return count;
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

    /* VS Output scalar float at Location 9 paired with FS Input v2float at Location 9 -> widen VS to v2float. */
    {
        auto vs = make_header(20u);
        vs.push_back(op_word(kOpDecorate, 4u)); vs.push_back(10u); vs.push_back(kDecorationLocation); vs.push_back(9u);
        vs.push_back(op_word(kOpTypeFloat, 3u)); vs.push_back(2u); vs.push_back(32u);
        vs.push_back(op_word(kOpTypePointer, 4u)); vs.push_back(3u); vs.push_back(kStorageClassOutput); vs.push_back(2u);
        vs.push_back(op_word(kOpVariable, 4u)); vs.push_back(3u); vs.push_back(10u); vs.push_back(kStorageClassOutput);
        vs.push_back(op_word(kOpFunction, 5u)); vs.push_back(1u); vs.push_back(4u); vs.push_back(0u); vs.push_back(5u);
        vs.push_back(op_word(kOpStore, 3u)); vs.push_back(10u); vs.push_back(11u);

        auto fs = make_header(20u);
        fs.push_back(op_word(kOpDecorate, 4u)); fs.push_back(12u); fs.push_back(kDecorationLocation); fs.push_back(9u);
        fs.push_back(op_word(kOpTypeFloat, 3u)); fs.push_back(2u); fs.push_back(32u);
        fs.push_back(op_word(kOpTypeVector, 4u)); fs.push_back(3u); fs.push_back(2u); fs.push_back(2u);
        fs.push_back(op_word(kOpTypePointer, 4u)); fs.push_back(4u); fs.push_back(kStorageClassInput); fs.push_back(3u);
        fs.push_back(op_word(kOpVariable, 4u)); fs.push_back(4u); fs.push_back(12u); fs.push_back(kStorageClassInput);
        fs.push_back(op_word(kOpFunction, 5u)); fs.push_back(1u); fs.push_back(5u); fs.push_back(0u); fs.push_back(6u);

        std::vector<uint32_t> out;
        auto ir = spv_legalize::legalize_vs_fs_location_widths(
            vs.data(), vs.size(), fs.data(), fs.size(), out);
        CHECK(ir.modified);
        CHECK(ir.widened_outputs == 1u);
        CHECK(out[3] > vs[3]);
        CHECK(count_opcode(out, kOpTypeVector) == 1u);
        CHECK(count_opcode(out, kOpConstantNull) == 1u);
        CHECK(count_opcode(out, kOpCompositeConstruct) == 1u);

        /* Re-running on already widened VS must be a zero-copy no-op. */
        std::vector<uint32_t> out2;
        auto ir2 = spv_legalize::legalize_vs_fs_location_widths(
            out.data(), out.size(), fs.data(), fs.size(), out2);
        CHECK(!ir2.modified);
        CHECK(out2.empty());
    }

    /* VS Output v2int -> FS Input v4int with pre-existing v4int type in VS (must reuse, not duplicate). */
    {
        auto vs = make_header(20u);
        vs.push_back(op_word(kOpDecorate, 4u)); vs.push_back(10u); vs.push_back(kDecorationLocation); vs.push_back(2u);
        vs.push_back(op_word(kOpTypeInt, 4u)); vs.push_back(2u); vs.push_back(32u); vs.push_back(1u);
        vs.push_back(op_word(kOpTypeVector, 4u)); vs.push_back(3u); vs.push_back(2u); vs.push_back(2u);
        vs.push_back(op_word(kOpTypePointer, 4u)); vs.push_back(4u); vs.push_back(kStorageClassOutput); vs.push_back(3u);
        vs.push_back(op_word(kOpVariable, 4u)); vs.push_back(4u); vs.push_back(10u); vs.push_back(kStorageClassOutput);
        /* Declare v4int AFTER OpVariable to verify hoisting avoids forward-references & duplicates. */
        vs.push_back(op_word(kOpTypeVector, 4u)); vs.push_back(6u); vs.push_back(2u); vs.push_back(4u);
        vs.push_back(op_word(kOpFunction, 5u)); vs.push_back(1u); vs.push_back(7u); vs.push_back(0u); vs.push_back(8u);
        vs.push_back(op_word(kOpStore, 3u)); vs.push_back(10u); vs.push_back(11u);

        auto fs = make_header(20u);
        fs.push_back(op_word(kOpDecorate, 4u)); fs.push_back(12u); fs.push_back(kDecorationLocation); fs.push_back(2u);
        fs.push_back(op_word(kOpTypeInt, 4u)); fs.push_back(2u); fs.push_back(32u); fs.push_back(1u);
        fs.push_back(op_word(kOpTypeVector, 4u)); fs.push_back(3u); fs.push_back(2u); fs.push_back(4u);
        fs.push_back(op_word(kOpTypePointer, 4u)); fs.push_back(4u); fs.push_back(kStorageClassInput); fs.push_back(3u);
        fs.push_back(op_word(kOpVariable, 4u)); fs.push_back(4u); fs.push_back(12u); fs.push_back(kStorageClassInput);
        fs.push_back(op_word(kOpFunction, 5u)); fs.push_back(1u); fs.push_back(5u); fs.push_back(0u); fs.push_back(6u);

        std::vector<uint32_t> out;
        auto ir = spv_legalize::legalize_vs_fs_location_widths(
            vs.data(), vs.size(), fs.data(), fs.size(), out);
        CHECK(ir.modified);
        CHECK(ir.widened_outputs == 1u);
        /* Must still have exactly 2 OpTypeVector instructions (v2int + reused v4int). */
        CHECK(count_opcode(out, kOpTypeVector) == 2u);
        CHECK(count_opcode(out, kOpCompositeConstruct) == 1u);
    }

    /* VS Output referenced by OpLoad in function body must NOT be widened. */
    {
        auto vs = make_header(20u);
        vs.push_back(op_word(kOpDecorate, 4u)); vs.push_back(10u); vs.push_back(kDecorationLocation); vs.push_back(9u);
        vs.push_back(op_word(kOpTypeFloat, 3u)); vs.push_back(2u); vs.push_back(32u);
        vs.push_back(op_word(kOpTypePointer, 4u)); vs.push_back(3u); vs.push_back(kStorageClassOutput); vs.push_back(2u);
        vs.push_back(op_word(kOpVariable, 4u)); vs.push_back(3u); vs.push_back(10u); vs.push_back(kStorageClassOutput);
        vs.push_back(op_word(kOpFunction, 5u)); vs.push_back(1u); vs.push_back(4u); vs.push_back(0u); vs.push_back(5u);
        vs.push_back(op_word(kOpStore, 3u)); vs.push_back(10u); vs.push_back(11u);
        vs.push_back(op_word(kOpLoad, 4u)); vs.push_back(2u); vs.push_back(12u); vs.push_back(10u);

        auto fs = make_header(20u);
        fs.push_back(op_word(kOpDecorate, 4u)); fs.push_back(12u); fs.push_back(kDecorationLocation); fs.push_back(9u);
        fs.push_back(op_word(kOpTypeFloat, 3u)); fs.push_back(2u); fs.push_back(32u);
        fs.push_back(op_word(kOpTypeVector, 4u)); fs.push_back(3u); fs.push_back(2u); fs.push_back(2u);
        fs.push_back(op_word(kOpTypePointer, 4u)); fs.push_back(4u); fs.push_back(kStorageClassInput); fs.push_back(3u);
        fs.push_back(op_word(kOpVariable, 4u)); fs.push_back(4u); fs.push_back(12u); fs.push_back(kStorageClassInput);
        fs.push_back(op_word(kOpFunction, 5u)); fs.push_back(1u); fs.push_back(5u); fs.push_back(0u); fs.push_back(6u);

        std::vector<uint32_t> out;
        auto ir = spv_legalize::legalize_vs_fs_location_widths(
            vs.data(), vs.size(), fs.data(), fs.size(), out);
        CHECK(!ir.modified);
        CHECK(out.empty());
    }

    /* lower_geometry_streams: strips GeometryStreams + Stream 0, lowers stream-0 emits/ends, drops stream-1 emits. */
    {
        auto spv = make_header(20u);
        spv.push_back(op_word(kOpCapability, 2u)); spv.push_back(kCapGeometry);
        spv.push_back(op_word(kOpCapability, 2u)); spv.push_back(kCapGeometryStreams);
        spv.push_back(op_word(kOpDecorate, 4u)); spv.push_back(10u); spv.push_back(kDecorationStream); spv.push_back(0u);
        spv.push_back(op_word(kOpDecorate, 4u)); spv.push_back(11u); spv.push_back(kDecorationStream); spv.push_back(1u);
        spv.push_back(op_word(kOpTypeInt, 4u)); spv.push_back(2u); spv.push_back(32u); spv.push_back(0u);
        spv.push_back(op_word(kOpConstant, 4u)); spv.push_back(2u); spv.push_back(3u); spv.push_back(0u); /* %uint_0 */
        spv.push_back(op_word(kOpConstant, 4u)); spv.push_back(2u); spv.push_back(4u); spv.push_back(1u); /* %uint_1 */
        spv.push_back(op_word(kOpFunction, 5u)); spv.push_back(1u); spv.push_back(5u); spv.push_back(0u); spv.push_back(6u);
        spv.push_back(op_word(kOpEmitStreamVertex, 2u)); spv.push_back(3u);
        spv.push_back(op_word(kOpEndStreamPrimitive, 2u)); spv.push_back(3u);
        spv.push_back(op_word(kOpEmitStreamVertex, 2u)); spv.push_back(4u);
        spv.push_back(op_word(kOpEndStreamPrimitive, 2u)); spv.push_back(4u);

        spv_legalize::LegalizeOptions opts{};
        opts.lower_geometry_streams = true;
        std::vector<uint32_t> out;
        auto lr = spv_legalize::legalize_spirv_module(spv.data(), spv.size(), opts, out);
        CHECK(lr.modified);
        CHECK(lr.stripped_capabilities == 1u);
        CHECK(lr.lowered_stream_ops == 2u);
        CHECK(lr.stripped_instructions == 4u); /* cap + Stream 0 decorate + 2 non-zero stream ops */
        CHECK(count_opcode(out, kOpCapability) == 1u);
        CHECK(count_opcode(out, kOpDecorate) == 1u);
        CHECK(count_opcode(out, kOpEmitVertex) == 1u);
        CHECK(count_opcode(out, kOpEndPrimitive) == 1u);
        CHECK(count_opcode(out, kOpEmitStreamVertex) == 0u);
        CHECK(count_opcode(out, kOpEndStreamPrimitive) == 0u);

        /* Re-running must be a zero-copy no-op. */
        std::vector<uint32_t> out2;
        auto lr2 = spv_legalize::legalize_spirv_module(out.data(), out.size(), opts, out2);
        CHECK(!lr2.modified);
        CHECK(out2.empty());
    }

    /* Invalid / truncated / non-SPIR-V buffers -> safe no-op. */
    {
        uint32_t bad[4] = {0xDEADBEEFu, 0u, 0u, 0u};
        std::vector<uint32_t> out;
        CHECK(!spv_legalize::legalize_spec_const_composites(bad, 4u, out).modified);
        CHECK(!spv_legalize::legalize_spec_const_composites(nullptr, 0u, out).modified);
        CHECK(!spv_legalize::legalize_vs_fs_location_widths(bad, 4u, bad, 4u, out).modified);
    }

    std::printf("ALL test_spv_legalize_layer PASSED\n");
    return 0;
}
