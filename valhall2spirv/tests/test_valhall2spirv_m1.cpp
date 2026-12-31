#include "ir/spv_module.h"
#include "ir/spv_validate.h"
#include "valhall_to_spirv.h"
#include "valhall_to_spirv_vulkend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond);   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

struct CapturedDiag {
    vulkend_diag_severity_t severity;
    uint32_t pc_bytes;
    std::string message;
};

void capture_diag_cb(void *user_data,
                     vulkend_diag_severity_t severity,
                     uint32_t pc_bytes,
                     const char *message) {
    auto *vec = static_cast<std::vector<CapturedDiag> *>(user_data);
    vec->push_back({severity, pc_bytes, message ? message : ""});
}

void assert_spirv_valid(const std::vector<uint32_t> &words, const char *label) {
    std::vector<CapturedDiag> diags;
    vulkend_diagnostics_sink_t sink{capture_diag_cb, &diags};
    const auto rep = v2s::validate_spirv_out_of_process(words.data(), words.size(), &sink, 0u);
    if (rep.status == v2s::SpvValidateStatus::InvalidSpirv) {
        std::fprintf(stderr, "[FAIL] spirv-val failed for %s:\n%s\n%s\n",
                     label, rep.validator_stderr.c_str(), rep.disassembly.c_str());
        std::exit(1);
    }
    CHECK(rep.status == v2s::SpvValidateStatus::Ok);
}

void test_compute_module_over_256_consts_and_debug_symbols() {
    v2s::SpvModule mod(v2s::spv::kVersion1_6);
    mod.set_debug_symbols(true);
    mod.set_debug_source_name("compute_300_consts.vh");
    mod.require_capability(v2s::spv::Capability::Shader);
    mod.emit_memory_model(v2s::spv::AddressingModel::Logical, v2s::spv::MemoryModel::GLSL450);

    const v2s::SpvTypeId t_void = mod.type_void();
    const v2s::SpvTypeId t_fn = mod.type_function(t_void);
    const v2s::SpvTypeId t_u32 = mod.type_int(32u, false);
    const v2s::SpvTypeId t_arr = mod.type_runtime_array(t_u32);
    mod.decorate_u32(t_arr.as_id(), v2s::spv::Decoration::ArrayStride, 4u);

    const v2s::SpvTypeId members[1] = {t_arr};
    const v2s::SpvTypeId t_blk = mod.type_struct(members, 1u);
    mod.decorate(t_blk.as_id(), v2s::spv::Decoration::Block);
    mod.member_decorate_u32(t_blk, 0u, v2s::spv::Decoration::Offset, 0u);
    mod.debug_member_name(t_blk, 0u, "data");

    const v2s::SpvTypeId t_ptr_blk = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_blk);
    const v2s::SpvTypeId t_ptr_u32 = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_u32);
    const v2s::SpvId out_buf = mod.emit_global_variable(t_ptr_blk, v2s::spv::StorageClass::StorageBuffer);
    mod.decorate_u32(out_buf, v2s::spv::Decoration::DescriptorSet, 1u);
    mod.decorate_u32(out_buf, v2s::spv::Decoration::Binding, 0u);
    mod.debug_name(out_buf, "srt_ssbo_0");

    const v2s::SpvId main_fn = mod.emit_function(t_void, v2s::spv::FunctionControlMask::None, t_fn.as_id());
    mod.debug_name(main_fn, "main");
    const v2s::SpvId iface[1] = {out_buf};
    mod.emit_entry_point(v2s::spv::ExecutionModel::GLCompute, main_fn, "main", iface);
    const uint32_t ls[3] = {1u, 1u, 1u};
    mod.emit_execution_mode(main_fn, v2s::spv::ExecutionMode::LocalSize, ls);

    (void)mod.emit_label();

    // Intern 300 unique u32 constants (> legacy MAX_DYN_CONSTS 64U) and verify deduplication.
    v2s::SpvId acc = mod.const_u32(0u);
    for (uint32_t i = 1u; i <= 300u; ++i) {
        mod.debug_valhall_pc(i);
        const v2s::SpvId c = mod.const_u32(0x10000u + i);
        const v2s::SpvId dup = mod.const_u32(0x10000u + i);
        CHECK(c == dup);
        acc = mod.emit_i_add(t_u32, acc, c);
    }
    CHECK(mod.interned_const_count() >= 301u);
    CHECK(mod.last_valhall_pc_bytes() == 300u * 8u);

    const v2s::SpvId c0 = mod.const_u32(0u);
    const v2s::SpvId idxs[2] = {c0, c0};
    const v2s::SpvId dst_ptr = mod.emit_access_chain(t_ptr_u32, out_buf, idxs);
    mod.emit_store(dst_ptr, acc);
    mod.emit_return();
    mod.emit_function_end();

    std::vector<uint32_t> words;
    CHECK(mod.finalize(words));
    CHECK(words.size() > 100u);
    CHECK(words[0] == v2s::spv::kMagicNumber);
    CHECK(words[1] == v2s::spv::kVersion1_6);

    // Verify OpString, OpName, and OpLine are present in the emitted stream.
    bool saw_string = false, saw_name = false, saw_line = false;
    for (size_t off = 5u; off < words.size();) {
        const uint32_t wc = words[off] >> 16u;
        const uint32_t op = words[off] & 0xFFFFu;
        CHECK(wc > 0u && off + wc <= words.size());
        if (op == static_cast<uint32_t>(v2s::spv::Op::OpString)) saw_string = true;
        if (op == static_cast<uint32_t>(v2s::spv::Op::OpName)) saw_name = true;
        if (op == static_cast<uint32_t>(v2s::spv::Op::OpLine)) {
            saw_line = true;
            // Line number must be a multiple of 8 (pc * 8).
            CHECK((words[off + 2u] % 8u) == 0u);
        }
        off += wc;
    }
    CHECK(saw_string && saw_name && saw_line);

    assert_spirv_valid(words, "compute_300_consts");
    std::printf("[PASS] compute module (>256 consts + OpString/OpName/OpLine + spirv-val)\n");
}

void test_vertex_module() {
    v2s::SpvModule mod(v2s::spv::kVersion1_6);
    mod.require_capability(v2s::spv::Capability::Shader);
    mod.emit_memory_model(v2s::spv::AddressingModel::Logical, v2s::spv::MemoryModel::GLSL450);

    const v2s::SpvTypeId t_void = mod.type_void();
    const v2s::SpvTypeId t_fn = mod.type_function(t_void);
    const v2s::SpvTypeId t_i32 = mod.type_int(32u, true);
    const v2s::SpvTypeId t_f32 = mod.type_float(32u);
    const v2s::SpvTypeId t_v4f = mod.type_vector(t_f32, 4u);

    const v2s::SpvTypeId pv_members[1] = {t_v4f};
    const v2s::SpvTypeId t_pv = mod.type_struct(pv_members, 1u);
    mod.decorate(t_pv.as_id(), v2s::spv::Decoration::Block);
    mod.member_decorate_u32(t_pv, 0u, v2s::spv::Decoration::BuiltIn,
                            static_cast<uint32_t>(v2s::spv::BuiltIn::Position));

    const v2s::SpvTypeId t_ptr_in_i32 = mod.type_pointer(v2s::spv::StorageClass::Input, t_i32);
    const v2s::SpvTypeId t_ptr_out_pv = mod.type_pointer(v2s::spv::StorageClass::Output, t_pv);
    const v2s::SpvTypeId t_ptr_out_v4f = mod.type_pointer(v2s::spv::StorageClass::Output, t_v4f);

    const v2s::SpvId vtx_idx = mod.emit_global_variable(t_ptr_in_i32, v2s::spv::StorageClass::Input);
    mod.decorate_u32(vtx_idx, v2s::spv::Decoration::BuiltIn,
                     static_cast<uint32_t>(v2s::spv::BuiltIn::VertexIndex));

    const v2s::SpvId per_vtx = mod.emit_global_variable(t_ptr_out_pv, v2s::spv::StorageClass::Output);

    const v2s::SpvId main_fn = mod.emit_function(t_void, v2s::spv::FunctionControlMask::None, t_fn.as_id());
    const v2s::SpvId iface[2] = {vtx_idx, per_vtx};
    mod.emit_entry_point(v2s::spv::ExecutionModel::Vertex, main_fn, "main", iface);

    (void)mod.emit_label();
    const v2s::SpvId vi = mod.emit_load(t_i32, vtx_idx);
    const v2s::SpvId vf = mod.emit_convert_s_to_f(t_f32, vi);
    const v2s::SpvId f0 = mod.const_f32(0.0f);
    const v2s::SpvId f1 = mod.const_f32(1.0f);
    const v2s::SpvId comps[4] = {vf, f0, f0, f1};
    const v2s::SpvId pos = mod.emit_composite_construct(t_v4f, comps);
    const v2s::SpvId i0[1] = {mod.const_i32(0)};
    const v2s::SpvId pos_ptr = mod.emit_access_chain(t_ptr_out_v4f, per_vtx, i0);
    mod.emit_store(pos_ptr, pos);
    mod.emit_return();
    mod.emit_function_end();

    std::vector<uint32_t> words;
    CHECK(mod.finalize(words));
    assert_spirv_valid(words, "vertex_module");
    std::printf("[PASS] vertex module (SpvModule + spirv-val)\n");
}

void test_fragment_module_with_fp16_and_glsl_fma() {
    v2s::SpvModule mod(v2s::spv::kVersion1_6);
    mod.require_capability(v2s::spv::Capability::Shader);
    mod.emit_memory_model(v2s::spv::AddressingModel::Logical, v2s::spv::MemoryModel::GLSL450);

    const v2s::SpvTypeId t_void = mod.type_void();
    const v2s::SpvTypeId t_fn = mod.type_function(t_void);
    const v2s::SpvTypeId t_f16 = mod.type_float(16u);  // Auto-enables Capability::Float16
    const v2s::SpvTypeId t_f32 = mod.type_float(32u);
    const v2s::SpvTypeId t_v4f = mod.type_vector(t_f32, 4u);
    const v2s::SpvTypeId t_ptr_out_v4f = mod.type_pointer(v2s::spv::StorageClass::Output, t_v4f);

    const v2s::SpvId out_color = mod.emit_global_variable(t_ptr_out_v4f, v2s::spv::StorageClass::Output);
    mod.decorate_u32(out_color, v2s::spv::Decoration::Location, 0u);

    const v2s::SpvId main_fn = mod.emit_function(t_void, v2s::spv::FunctionControlMask::None, t_fn.as_id());
    const v2s::SpvId iface[1] = {out_color};
    mod.emit_entry_point(v2s::spv::ExecutionModel::Fragment, main_fn, "main", iface);
    mod.emit_execution_mode(main_fn, v2s::spv::ExecutionMode::OriginUpperLeft);

    (void)mod.emit_label();
    const v2s::SpvId h_half = mod.const_f16_bits(0x3800u);  // 0.5h
    const v2s::SpvId h_one = mod.const_f16_bits(0x3C00u);   // 1.0h
    const v2s::SpvId h_sum = mod.emit_f_add(t_f16, h_half, h_one);
    const v2s::SpvId f_from_h = mod.emit_f_convert(t_f32, h_sum);
    const v2s::SpvId fma_args[3] = {f_from_h, mod.const_f32(0.5f), mod.const_f32(0.25f)};
    const v2s::SpvId r = mod.emit_glsl_ext(t_f32, v2s::spv::GLSLstd450::Fma, fma_args);
    const v2s::SpvId comps[4] = {r, mod.const_f32(0.25f), mod.const_f32(0.5f), mod.const_f32(1.0f)};
    const v2s::SpvId color = mod.emit_composite_construct(t_v4f, comps);
    mod.emit_store(out_color, color);
    mod.emit_return();
    mod.emit_function_end();

    std::vector<uint32_t> words;
    CHECK(mod.finalize(words));
    assert_spirv_valid(words, "fragment_module_fp16_fma");
    std::printf("[PASS] fragment module (Float16 auto-cap + GLSL.std.450 Fma + spirv-val)\n");
}

void test_out_of_process_validator_catches_bad_spirv() {
    // Deliberately malformed SPIR-V: valid header, invalid OpFunction without OpFunctionEnd.
    const uint32_t bad_words[] = {
        v2s::spv::kMagicNumber, v2s::spv::kVersion1_6, 0u, 4u, 0u,
        (2u << 16u) | static_cast<uint32_t>(v2s::spv::Op::OpCapability),
        static_cast<uint32_t>(v2s::spv::Capability::Shader),
        (3u << 16u) | static_cast<uint32_t>(v2s::spv::Op::OpMemoryModel),
        static_cast<uint32_t>(v2s::spv::AddressingModel::Logical),
        static_cast<uint32_t>(v2s::spv::MemoryModel::GLSL450),
        (2u << 16u) | static_cast<uint32_t>(v2s::spv::Op::OpTypeVoid), 1u,
        (3u << 16u) | static_cast<uint32_t>(v2s::spv::Op::OpTypeFunction), 2u, 1u,
        (5u << 16u) | static_cast<uint32_t>(v2s::spv::Op::OpFunction), 1u, 3u, 0u, 2u,
    };

    std::vector<CapturedDiag> diags;
    vulkend_diagnostics_sink_t sink{capture_diag_cb, &diags};
    const auto rep = v2s::validate_spirv_out_of_process(
        bad_words, sizeof(bad_words) / sizeof(bad_words[0]), &sink, 0x0040u);
    CHECK(rep.status == v2s::SpvValidateStatus::InvalidSpirv);
    CHECK(!rep.validator_stderr.empty());
    CHECK(!diags.empty());
    CHECK(diags[0].severity == VULKEND_DIAG_ERROR);
    CHECK(diags[0].pc_bytes == 0x0040u);
    std::printf("[PASS] out-of-process spirv-val catches invalid SPIR-V + reports PC=0x0040\n");
}

void test_arena_oom_guard() {
    v2s::SpvModule mod(v2s::spv::kVersion1_6, /*max_arena_bytes=*/4096u);
    for (uint32_t i = 0u; i < 4000u; ++i) {
        (void)mod.const_u32(i);
    }
    CHECK(mod.oom());
    std::vector<uint32_t> words;
    CHECK(!mod.finalize(words));
    std::printf("[PASS] SpvArena hard cap cleanly triggers OOM without crash\n");
}

void test_abi_v2_and_telemetry() {
    CHECK(VULKEND_SHADER_PROVIDER_ABI_VERSION == 3U);

    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();
    valhall_to_spirv_vulkend_ctx_t ctx{};
    std::vector<CapturedDiag> diags;
    vulkend_diagnostics_sink_t sink{capture_diag_cb, &diags};

    // 1. ABI v1 request must be rejected cleanly with ILLEGAL_ENC.
    // Real Valhall v11 compute kernel: LOAD.i32 r0; IADD_IMM.i32 r1, r0, #7; STORE.i32 r1 (FLOW_END).
    uint64_t simple_cs[3] = {
        0x0060800218000000ULL,
        0x0110C00100000700ULL,
        0x7861410218000000ULL,
    };
    vulkend_shader_request_t bad_abi{};
    bad_abi.abi_version = 1U;
    bad_abi.stage = VULKEND_STAGE_COMPUTE;
    bad_abi.code = reinterpret_cast<const uint8_t *>(simple_cs);
    bad_abi.code_bytes = sizeof(simple_cs);
    bad_abi.diag_sink = &sink;

    vulkend_spirv_output_t out{};
    CHECK(ops.translate_to_spirv(&ctx, &bad_abi, &out) != 0);
    CHECK(out.status == VULKEND_TRANSLATE_ERR_ILLEGAL_ENC);
    CHECK(out.illegal_encoding);
    CHECK(ctx.translate_illegal_encs == 1u);

    // 2. ABI v2 with custom descriptor_layout (srt_ssbo_set = 3) emits Set 3 directly (no binary patching).
    vulkend_shader_request_t req{};
    req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    req.stage = VULKEND_STAGE_COMPUTE;
    req.code = reinterpret_cast<const uint8_t *>(simple_cs);
    req.code_bytes = sizeof(simple_cs);
    req.max_srt_tables = 2u;
    req.descriptor_layout = vulkend_default_descriptor_layout();
    req.descriptor_layout.srt_ssbo_set = 3u;
    req.diag_sink = &sink;

    CHECK(ops.translate_to_spirv(&ctx, &req, &out) == 0);
    CHECK(out.status == VULKEND_TRANSLATE_OK);
    CHECK(out.words != nullptr && out.word_count > 5u);

    int set3_count = 0;
    for (size_t off = 5u; off < out.word_count;) {
        const uint32_t wc = out.words[off] >> 16u;
        const uint32_t op = out.words[off] & 0xFFFFu;
        if (op == 71u && wc == 4u && out.words[off + 2u] == 34u && out.words[off + 3u] == 3u) {
            set3_count++;
        }
        off += wc;
    }
    CHECK(set3_count >= 1);
    ops.free_spirv(&ctx, &out);

    // 3. Illegal opcode (0x1AB) is rejected with ILLEGAL_ENC, unsupported stage with UNSUPPORTED_OP.
    uint64_t bad_op_cs[1] = {
        (0xFULL << 59u) | (0x1ABULL << 48u),
    };
    vulkend_shader_request_t breq{};
    breq.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    breq.stage = VULKEND_STAGE_COMPUTE;
    breq.code = reinterpret_cast<const uint8_t *>(bad_op_cs);
    breq.code_bytes = sizeof(bad_op_cs);
    breq.descriptor_layout = vulkend_default_descriptor_layout();
    breq.diag_sink = &sink;

    diags.clear();
    CHECK(ops.translate_to_spirv(&ctx, &breq, &out) != 0);
    CHECK(out.status == VULKEND_TRANSLATE_ERR_ILLEGAL_ENC);
    CHECK(out.illegal_encoding);
    CHECK(!diags.empty() && diags[0].severity == VULKEND_DIAG_ERROR);

    vulkend_shader_request_t ureq = req;
    ureq.stage = static_cast<vulkend_shader_stage_t>(99);
    diags.clear();
    CHECK(ops.translate_to_spirv(&ctx, &ureq, &out) != 0);
    CHECK(out.status == VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP);
    CHECK(!diags.empty() && diags[0].severity == VULKEND_DIAG_WARNING);

    valhall_to_spirv_record_unsupported_op(&ctx, 0x1ABu);
    CHECK(ctx.unsupported_op_counts[0x1ABu] == 1u);
    CHECK(valhall_to_spirv_total_unsupported_ops(&ctx) == 1u);
    std::printf("[PASS] ABI v2 descriptor_layout, status codes, and unsupported-op histogram\n");
}


void test_v207_bitcast_folding_and_dce() {
    v2s::SpvModule mod(v2s::spv::kVersion1_6);
    mod.require_capability(v2s::spv::Capability::Shader);
    mod.emit_memory_model(v2s::spv::AddressingModel::Logical, v2s::spv::MemoryModel::GLSL450);

    const v2s::SpvTypeId t_void = mod.type_void();
    const v2s::SpvTypeId t_u32 = mod.type_int(32u, false);
    const v2s::SpvTypeId t_i32 = mod.type_int(32u, true);
    const v2s::SpvTypeId t_f32 = mod.type_float(32u);
    const v2s::SpvTypeId t_fn = mod.type_function(t_void);

    const v2s::SpvTypeId t_arr = mod.type_runtime_array(t_u32);
    mod.decorate_u32(t_arr.as_id(), v2s::spv::Decoration::ArrayStride, 4u);
    const v2s::SpvTypeId members[1] = {t_arr};
    const v2s::SpvTypeId t_blk = mod.type_struct(members, 1u);
    mod.decorate(t_blk.as_id(), v2s::spv::Decoration::Block);
    mod.member_decorate_u32(t_blk, 0u, v2s::spv::Decoration::Offset, 0u);
    const v2s::SpvTypeId t_ptr_blk = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_blk);
    const v2s::SpvTypeId t_ptr_u32 = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_u32);
    const v2s::SpvId ssbo = mod.emit_global_variable(t_ptr_blk, v2s::spv::StorageClass::StorageBuffer);
    mod.decorate_u32(ssbo, v2s::spv::Decoration::DescriptorSet, 0u);
    mod.decorate_u32(ssbo, v2s::spv::Decoration::Binding, 0u);

    const v2s::SpvId fn = mod.emit_function(t_void, v2s::spv::FunctionControlMask::None, t_fn.as_id());
    const v2s::SpvId iface[1] = {ssbo};
    mod.emit_entry_point(v2s::spv::ExecutionModel::GLCompute, fn, "main", iface);
    const uint32_t ls[3] = {1u, 1u, 1u};
    mod.emit_execution_mode(fn, v2s::spv::ExecutionMode::LocalSize, ls);

    const v2s::SpvLabelId lbl0 = mod.alloc_label_id();
    const v2s::SpvLabelId lbl1 = mod.alloc_label_id();
    mod.emit_label_id(lbl0);

    // 1. Constant bitcast folding (u32 -> f32 -> i32 -> u32): emits 0 OpBitcast.
    const v2s::SpvId c_u_one = mod.const_u32(0x3F800000u);
    const v2s::SpvId c_f_one = mod.emit_bitcast(t_f32, c_u_one);
    CHECK(c_f_one == mod.const_f32(1.0f));
    const v2s::SpvId c_i_one = mod.emit_bitcast(t_i32, c_f_one);
    CHECK(c_i_one == mod.const_i32(0x3F800000));
    const v2s::SpvId c_u_back = mod.emit_bitcast(t_u32, c_i_one);
    CHECK(c_u_back == c_u_one);

    // Load a dynamic u32 from SSBO[0].
    const v2s::SpvId c0 = mod.const_u32(0u);
    const v2s::SpvId c1 = mod.const_u32(1u);
    const v2s::SpvId idx0[2] = {c0, c0};
    const v2s::SpvId ptr0 = mod.emit_access_chain(t_ptr_u32, ssbo, idx0);
    const v2s::SpvId dyn_u = mod.emit_load(t_u32, ptr0);

    // 2. Identity bitcast: emits 0 OpBitcast.
    CHECK(mod.emit_bitcast(t_u32, dyn_u) == dyn_u);

    // 3. Round-trip cancellation + dead producer DCE: f_dead is unused after u_rt cancels back to dyn_u.
    const v2s::SpvId f_dead = mod.emit_bitcast(t_f32, dyn_u);
    const v2s::SpvId u_rt = mod.emit_bitcast(t_u32, f_dead);
    CHECK(u_rt == dyn_u);

    // 4. Same-block CSE: two live bitcasts of dyn_u -> i32 share one SSA ID.
    const v2s::SpvId i_a = mod.emit_bitcast(t_i32, dyn_u);
    const v2s::SpvId i_b = mod.emit_bitcast(t_i32, dyn_u);
    CHECK(i_a == i_b);
    const v2s::SpvId i_sum = mod.emit_i_add(t_i32, i_a, i_b);

    mod.emit_branch(lbl1.as_id());
    mod.emit_label_id(lbl1);

    // 5. Cross-block CSE resets on new label so non-dominating sibling blocks stay valid.
    const v2s::SpvId i_after = mod.emit_bitcast(t_i32, dyn_u);
    CHECK(i_after != i_a);
    const v2s::SpvId i_tot = mod.emit_i_add(t_i32, i_sum, i_after);
    const v2s::SpvId u_out = mod.emit_bitcast(t_u32, i_tot);

    const v2s::SpvId idx1[2] = {c0, c1};
    const v2s::SpvId ptr1 = mod.emit_access_chain(t_ptr_u32, ssbo, idx1);
    mod.emit_store(ptr1, u_out);
    mod.emit_return();
    mod.emit_function_end();

    std::vector<uint32_t> words;
    CHECK(mod.finalize(words));

    // Only 3 live OpBitcast ops should survive: i_a, i_after, u_out (f_dead stripped by DCE,
    // constants folded, identity and i_b eliminated).
    int bitcast_count = 0;
    for (size_t off = 5u; off < words.size();) {
        const uint32_t wc = words[off] >> 16u;
        const uint32_t op = words[off] & 0xFFFFu;
        if (op == static_cast<uint32_t>(v2s::spv::Op::OpBitcast)) bitcast_count++;
        off += wc;
    }
    CHECK(bitcast_count == 3);

    assert_spirv_valid(words, "v207_bitcast_folding_and_dce");
    std::printf("[PASS] v207 SpvModule OpBitcast folding, round-trip cancellation, CSE, and DCE (%d live)\n",
                bitcast_count);
}
}  // namespace

int main() {
    test_compute_module_over_256_consts_and_debug_symbols();
    test_vertex_module();
    test_fragment_module_with_fp16_and_glsl_fma();
    test_out_of_process_validator_catches_bad_spirv();
    test_arena_oom_guard();
    test_abi_v2_and_telemetry();
    test_v207_bitcast_folding_and_dce();
    std::printf("[PASS] ALL Milestone 1 valhall2spirv tests passed!\n");
    return 0;
}
