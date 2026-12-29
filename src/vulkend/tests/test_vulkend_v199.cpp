/*
 * Checkpoint v199 regression tests:
 *   1. `valhall2spirv` function outlining for large compute shaders (going_under
 *      `0x2662a90fb7e0302e` LLVM SLPVectorizer / RegisterCoalescer compile-time fix):
 *      - `LD_TEX_IMM` + `ST_CVT` shader emits `DontInline` helper functions:
 *        `fn_tex_dir_find_slot`, `fn_tex_dir_lookup`, `fn_unpack_ld_tex_bda`,
 *        and `fn_st_cvt_bda`, and calls them via `OpFunctionCall` instead of
 *        duplicating bodies inline at every call site.
 *      - Word-count scaling: doubling `LD_TEX_IMM` + `ST_CVT` count from 8 to 16
 *        adds < 400 SPIR-V words per pair (O(1) call-site overhead vs >2,500
 *        words/pair when inlined).
 *   2. Adaptive `fn_bda_translate` `FunctionControlMask`:
 *      - Small shader (<= 256 insns AND <= 32 BDA ops) keeps `fn_bda_translate`
 *        marked `Inline` (0x1) to preserve SGPR TLB hoisting on small shaders.
 *      - Large shader (> 32 BDA ops) switches `fn_bda_translate` to `DontInline`
 *        (0x2) to avoid combinatorial CFG/SSA blowup in host LLVM backends.
 */
#include "analysis/vh_structurize.h"
#include "ir/spv_validate.h"
#include "vh_decode_gen.h"
#include "vulkend/vulkend.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

uint16_t find_op_by_name(const char *name) {
    for (uint16_t i = 0; i < v2s::kVhTotalSpecs; ++i) {
        if (std::strcmp(v2s::kVhOpMeta[i].name, name) == 0) {
            return i;
        }
    }
    std::fprintf(stderr, "Opcode not found: %s\n", name);
    std::abort();
}

uint64_t encode_vh_op(uint16_t op_id,
                      uint8_t dst_or_sr,
                      uint8_t src0,
                      uint8_t src1,
                      uint8_t src2,
                      uint8_t flow_ctrl) {
    const auto &dm = v2s::kVhOpMeta[op_id];
    uint64_t raw = 0ULL;
    if (dm.src_pos[0] != 255u) raw |= static_cast<uint64_t>(src0 & 0xFFu) << dm.src_pos[0];
    if (dm.src_pos[1] != 255u) raw |= static_cast<uint64_t>(src1 & 0xFFu) << dm.src_pos[1];
    if (dm.src_pos[2] != 255u) raw |= static_cast<uint64_t>(src2 & 0xFFu) << dm.src_pos[2];
    if (dm.dst_pos != 255u) raw |= static_cast<uint64_t>(dst_or_sr & 0x3Fu) << dm.dst_pos;
    raw |= static_cast<uint64_t>(flow_ctrl & 0xFu) << 59;
    raw = (raw & ~dm.mask) | dm.value;
    raw = (raw | dm.reserved_one) & ~dm.reserved_zero;

    for (uint16_t ri = 0; ri < dm.restrict_count; ++ri) {
        const auto &rule = v2s::kVhRestrictRules[dm.restrict_start + ri];
        const uint64_t fmask = (1ULL << rule.width) - 1ULL;
        const uint32_t cur = static_cast<uint32_t>((raw >> rule.pos) & fmask);
        if (((rule.allowed_mask >> cur) & 1ULL) == 0ULL && rule.allowed_mask != 0ULL) {
            const uint32_t first_ok = static_cast<uint32_t>(__builtin_ctzll(rule.allowed_mask));
            raw = (raw & ~(fmask << rule.pos)) | (static_cast<uint64_t>(first_ok) << rule.pos);
        }
    }
    return raw;
}

struct SpvFunctionInfo {
    uint32_t id = 0u;
    uint32_t control = 0u;
    uint32_t call_count = 0u;
};

struct SpvAudit {
    std::unordered_map<std::string, uint32_t> name_to_id;
    std::unordered_map<uint32_t, SpvFunctionInfo> funcs;
};

SpvAudit audit_spirv(const uint32_t *words, size_t count) {
    SpvAudit out;
    for (size_t i = 5; i < count; ) {
        const uint32_t w0 = words[i];
        const uint32_t len = w0 >> 16;
        const uint32_t op = w0 & 0xFFFFu;
        if (len == 0u || i + len > count) break;
        if (op == 5u && len >= 3u) {
            const uint32_t target = words[i + 1u];
            const char *s = reinterpret_cast<const char *>(&words[i + 2u]);
            const size_t max_chars = (len - 2u) * 4u;
            size_t slen = 0u;
            while (slen < max_chars && s[slen] != '\0') ++slen;
            out.name_to_id[std::string(s, slen)] = target;
        } else if (op == 54u && len == 5u) {
            SpvFunctionInfo fi{};
            fi.id = words[i + 2u];
            fi.control = words[i + 3u];
            out.funcs[fi.id] = fi;
        } else if (op == 57u && len >= 4u) {
            const uint32_t callee = words[i + 3u];
            auto it = out.funcs.find(callee);
            if (it != out.funcs.end()) {
                it->second.call_count++;
            }
        }
        i += len;
    }
    return out;
}

std::vector<uint32_t> compile_compute(const std::vector<uint64_t> &code) {
    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = 11u;
    opts.stage = v2s::VhShaderStage::Compute;
    opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts.workgroup_size[0] = 8u;
    opts.workgroup_size[1] = 8u;
    opts.workgroup_size[2] = 1u;
    opts.validate_spirv = true;
    opts.enable_bda_xlate_hook = true;
    opts.enable_bda_tlb = true;
    opts.debug_symbols = true;

    std::vector<uint32_t> spv;
    v2s::VhCfgDiag diag{};
    const auto st = v2s::vh_translate_shader_cfg(code.data(), code.size(), opts, spv, nullptr, &diag);
    if (st != v2s::VhCfgStatus::Ok) {
        std::fprintf(stderr, "vh_translate_shader_cfg failed: %s\n", diag.message.c_str());
    }
    CHECK(st == v2s::VhCfgStatus::Ok);
    CHECK(spv.size() > 5u);
    return spv;
}

void test_v199_outlined_helpers_and_scaling() {
    const uint16_t op_ld_tex_imm = find_op_by_name("LD_TEX_IMM");
    const uint16_t op_st_cvt = find_op_by_name("ST_CVT");
    const uint16_t op_nop = find_op_by_name("NOP");

    auto build_shader = [&](uint32_t pairs) {
        std::vector<uint64_t> code;
        for (uint32_t i = 0; i < pairs; ++i) {
            code.push_back(encode_vh_op(op_ld_tex_imm, 4u, 0u, 1u, 0u, 0u));
            code.push_back(encode_vh_op(op_st_cvt, 4u, 2u, 0u, 8u, 0u));
        }
        code.push_back(encode_vh_op(op_nop, 0u, 0u, 0u, 0u, 8u));
        return code;
    };

    const auto spv8 = compile_compute(build_shader(8u));
    const auto spv16 = compile_compute(build_shader(16u));

    const SpvAudit a8 = audit_spirv(spv8.data(), spv8.size());
    const SpvAudit a16 = audit_spirv(spv16.data(), spv16.size());

    auto check_dont_inline = [](const SpvAudit &a, const char *name, uint32_t min_calls) {
        auto it = a.name_to_id.find(name);
        if (it == a.name_to_id.end()) {
            std::fprintf(stderr, "Missing function name: %s\n", name);
        }
        CHECK(it != a.name_to_id.end());
        auto fit = a.funcs.find(it->second);
        CHECK(fit != a.funcs.end());
        CHECK((fit->second.control & 0x2u) != 0u);  // DontInline
        CHECK(fit->second.call_count >= min_calls);
    };

    check_dont_inline(a8, "fn_tex_dir_find_slot", 1u);
    check_dont_inline(a8, "fn_tex_dir_lookup", 8u);
    check_dont_inline(a8, "fn_unpack_ld_tex_bda", 8u);
    check_dont_inline(a8, "fn_st_cvt_bda", 8u);

    check_dont_inline(a16, "fn_tex_dir_lookup", 16u);
    check_dont_inline(a16, "fn_unpack_ld_tex_bda", 16u);
    check_dont_inline(a16, "fn_st_cvt_bda", 16u);

    CHECK(spv16.size() > spv8.size());
    const size_t delta_words = spv16.size() - spv8.size();
    const double words_per_pair = static_cast<double>(delta_words) / 8.0;
    std::printf("[INFO] spv8=%zu words, spv16=%zu words, delta=%zu words (%.1f words/pair)\n",
                spv8.size(), spv16.size(), delta_words, words_per_pair);
    CHECK(words_per_pair < 400.0);

    std::printf("[PASS] test_v199_outlined_helpers_and_scaling\n");
}

void test_v199_adaptive_bda_translate_inline_control() {
    const uint16_t op_st_cvt = find_op_by_name("ST_CVT");
    const uint16_t op_nop = find_op_by_name("NOP");

    // Small shader: 2 ST_CVT ops (bda_op_count=2 <= 32, insn_count=3 <= 256) -> Inline (0x1)
    std::vector<uint64_t> small_code = {
        encode_vh_op(op_st_cvt, 4u, 0u, 0u, 2u, 0u),
        encode_vh_op(op_st_cvt, 4u, 0u, 0u, 2u, 0u),
        encode_vh_op(op_nop, 0u, 0u, 0u, 0u, 8u),
    };
    const auto spv_small = compile_compute(small_code);
    const SpvAudit a_small = audit_spirv(spv_small.data(), spv_small.size());
    auto it_s = a_small.name_to_id.find("fn_bda_translate");
    CHECK(it_s != a_small.name_to_id.end());
    auto fit_s = a_small.funcs.find(it_s->second);
    CHECK(fit_s != a_small.funcs.end());
    CHECK((fit_s->second.control & 0x1u) != 0u);  // Inline
    CHECK((fit_s->second.control & 0x2u) == 0u);  // not DontInline

    // Large shader: 36 ST_CVT ops (bda_op_count=36 > 32) -> DontInline (0x2)
    std::vector<uint64_t> large_code;
    for (uint32_t i = 0; i < 36u; ++i) {
        large_code.push_back(encode_vh_op(op_st_cvt, 4u, 0u, 0u, 2u, 0u));
    }
    large_code.push_back(encode_vh_op(op_nop, 0u, 0u, 0u, 0u, 8u));
    const auto spv_large = compile_compute(large_code);
    const SpvAudit a_large = audit_spirv(spv_large.data(), spv_large.size());
    auto it_l = a_large.name_to_id.find("fn_bda_translate");
    CHECK(it_l != a_large.name_to_id.end());
    auto fit_l = a_large.funcs.find(it_l->second);
    CHECK(fit_l != a_large.funcs.end());
    CHECK((fit_l->second.control & 0x2u) != 0u);  // DontInline
    CHECK((fit_l->second.control & 0x1u) == 0u);  // not Inline

    std::printf("[PASS] test_v199_adaptive_bda_translate_inline_control (small=%zu words, large=%zu words)\n",
                spv_small.size(), spv_large.size());
}

}  // namespace

int main() {
    test_v199_outlined_helpers_and_scaling();
    test_v199_adaptive_bda_translate_inline_control();
    std::printf("ALL test_vulkend_v199 PASSED\n");
    return 0;
}
