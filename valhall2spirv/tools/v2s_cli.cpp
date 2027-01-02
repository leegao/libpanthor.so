#include "ir/spv_module.h"
#include "ir/spv_validate.h"
#include "analysis/vh_structurize.h"
#include "lower/vh_combinators.h"
#include "valhall_to_spirv.h"
#include "vh_decode_gen.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

/**
 * Emits a self-contained compute shader using SpvModule for the Tier-2 Z3
 * lifter golden smoke suite (swar_add, fma, selection_diamond, or buggy_add).
 *
 * All smoke shaders read inputs from Set 0 Binding 0 (u32[] in_buf: [0]=a,
 * [1]=b, [2]=c, [3]=cond) and write the 32-bit result to Set 0 Binding 1
 * (u32[] out_buf: [0]=result).
 */
bool build_smoke_shader(std::string_view kind, std::vector<uint32_t> &out_words) {
    v2s::SpvModule mod(v2s::spv::kVersion1_6);
    mod.require_capability(v2s::spv::Capability::Shader);
    mod.emit_memory_model(v2s::spv::AddressingModel::Logical, v2s::spv::MemoryModel::GLSL450);

    const v2s::SpvTypeId t_void = mod.type_void();
    const v2s::SpvTypeId t_fn = mod.type_function(t_void);
    const v2s::SpvTypeId t_u32 = mod.type_int(32u, false);
    const v2s::SpvTypeId t_f32 = mod.type_float(32u);
    const v2s::SpvTypeId t_bool = mod.type_bool();
    const v2s::SpvTypeId t_arr = mod.type_runtime_array(t_u32);
    mod.decorate_u32(t_arr.as_id(), v2s::spv::Decoration::ArrayStride, 4u);

    const v2s::SpvTypeId members[1] = {t_arr};
    const v2s::SpvTypeId t_blk = mod.type_struct(members, 1u);
    mod.decorate(t_blk.as_id(), v2s::spv::Decoration::Block);
    mod.member_decorate_u32(t_blk, 0u, v2s::spv::Decoration::Offset, 0u);

    const v2s::SpvTypeId t_ptr_blk = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_blk);
    const v2s::SpvTypeId t_ptr_u32 = mod.type_pointer(v2s::spv::StorageClass::StorageBuffer, t_u32);

    const v2s::SpvId in_buf = mod.emit_global_variable(t_ptr_blk, v2s::spv::StorageClass::StorageBuffer);
    mod.decorate_u32(in_buf, v2s::spv::Decoration::DescriptorSet, 0u);
    mod.decorate_u32(in_buf, v2s::spv::Decoration::Binding, 0u);

    const v2s::SpvId out_buf = mod.emit_global_variable(t_ptr_blk, v2s::spv::StorageClass::StorageBuffer);
    mod.decorate_u32(out_buf, v2s::spv::Decoration::DescriptorSet, 0u);
    mod.decorate_u32(out_buf, v2s::spv::Decoration::Binding, 1u);

    const v2s::SpvId c0 = mod.const_u32(0u);
    const v2s::SpvId c1 = mod.const_u32(1u);
    const v2s::SpvId c2 = mod.const_u32(2u);
    const v2s::SpvId c3 = mod.const_u32(3u);

    const v2s::SpvId main_fn = mod.emit_function(t_void, v2s::spv::FunctionControlMask::None, t_fn.as_id());
    const v2s::SpvId iface[2] = {in_buf, out_buf};
    mod.emit_entry_point(v2s::spv::ExecutionModel::GLCompute, main_fn, "main", iface);
    const uint32_t ls[3] = {1u, 1u, 1u};
    mod.emit_execution_mode(main_fn, v2s::spv::ExecutionMode::LocalSize, ls);

    (void)mod.emit_label();

    auto load_in = [&](v2s::SpvId idx) -> v2s::SpvId {
        const v2s::SpvId idxs[2] = {c0, idx};
        const v2s::SpvId p = mod.emit_access_chain(t_ptr_u32, in_buf, idxs);
        return mod.emit_load(t_u32, p);
    };

    const v2s::SpvId a = load_in(c0);
    const v2s::SpvId b = load_in(c1);
    v2s::SpvId result{0u};

    if (kind == "swar_add") {
        // Lane-isolated v2i16 add: low 16-bit add wraps without carrying into high 16-bit lane.
        const v2s::SpvId mask16 = mod.const_u32(0xFFFFu);
        const v2s::SpvId sh16 = mod.const_u32(16u);
        const v2s::SpvId a_lo = mod.emit_bitwise_and(t_u32, a, mask16);
        const v2s::SpvId b_lo = mod.emit_bitwise_and(t_u32, b, mask16);
        const v2s::SpvId sum_lo = mod.emit_bitwise_and(t_u32, mod.emit_i_add(t_u32, a_lo, b_lo), mask16);
        const v2s::SpvId a_hi = mod.emit_shift_right_logical(t_u32, a, sh16);
        const v2s::SpvId b_hi = mod.emit_shift_right_logical(t_u32, b, sh16);
        const v2s::SpvId sum_hi = mod.emit_shift_left_logical(
            t_u32, mod.emit_bitwise_and(t_u32, mod.emit_i_add(t_u32, a_hi, b_hi), mask16), sh16);
        result = mod.emit_bitwise_or(t_u32, sum_lo, sum_hi);
    } else if (kind == "fma") {
        const v2s::SpvId c = load_in(c2);
        const v2s::SpvId fa = mod.emit_bitcast(t_f32, a);
        const v2s::SpvId fb = mod.emit_bitcast(t_f32, b);
        const v2s::SpvId fc = mod.emit_bitcast(t_f32, c);
        const v2s::SpvId fma_args[3] = {fa, fb, fc};
        const v2s::SpvId fma_res = mod.emit_glsl_ext(t_f32, v2s::spv::GLSLstd450::Fma, fma_args);
        result = mod.emit_bitcast(t_u32, fma_res);
    } else if (kind == "selection_diamond") {
        const v2s::SpvId cond_u = load_in(c3);
        const v2s::SpvId cond_b = mod.emit_i_not_equal(t_bool, cond_u, c0);
        const v2s::SpvLabelId lbl_then = mod.alloc_label_id();
        const v2s::SpvLabelId lbl_else = mod.alloc_label_id();
        const v2s::SpvLabelId lbl_merge = mod.alloc_label_id();

        mod.emit_selection_merge(lbl_merge.as_id(), v2s::spv::SelectionControlMask::None);
        mod.emit_branch_conditional(cond_b, lbl_then.as_id(), lbl_else.as_id());

        // Then block: a + b
        {
            const uint32_t s = mod.begin_insn(v2s::SpvSection::Functions);
            mod.push_word(v2s::SpvSection::Functions, lbl_then.raw());
            mod.end_insn(v2s::SpvSection::Functions, s, v2s::spv::Op::OpLabel);
        }
        const v2s::SpvId v_then = mod.emit_i_add(t_u32, a, b);
        mod.emit_branch(lbl_merge.as_id());

        // Else block: a - b
        {
            const uint32_t s = mod.begin_insn(v2s::SpvSection::Functions);
            mod.push_word(v2s::SpvSection::Functions, lbl_else.raw());
            mod.end_insn(v2s::SpvSection::Functions, s, v2s::spv::Op::OpLabel);
        }
        const v2s::SpvId v_else = mod.emit_i_sub(t_u32, a, b);
        mod.emit_branch(lbl_merge.as_id());

        // Merge block: OpPhi
        {
            const uint32_t s = mod.begin_insn(v2s::SpvSection::Functions);
            mod.push_word(v2s::SpvSection::Functions, lbl_merge.raw());
            mod.end_insn(v2s::SpvSection::Functions, s, v2s::spv::Op::OpLabel);
        }
        const v2s::SpvPairIdId phi_pairs[2] = {
            {v_then, lbl_then.as_id()},
            {v_else, lbl_else.as_id()},
        };
        result = mod.emit_phi(t_u32, phi_pairs);
    } else if (kind == "buggy_swar_add") {
        // Deliberately buggy: plain 32-bit OpIAdd leaks carry from bit 15 into bit 16!
        result = mod.emit_i_add(t_u32, a, b);
    } else {
        return false;
    }

    const v2s::SpvId out_idxs[2] = {c0, c0};
    const v2s::SpvId out_ptr = mod.emit_access_chain(t_ptr_u32, out_buf, out_idxs);
    mod.emit_store(out_ptr, result);
    mod.emit_return();
    mod.emit_function_end();
    return mod.finalize(out_words);
}

bool parse_hex_words(std::string_view csv, std::vector<uint64_t> &out) {
    size_t pos = 0;
    while (pos < csv.size()) {
        size_t comma = csv.find(',', pos);
        std::string token(csv.substr(pos, comma == std::string_view::npos ? csv.size() - pos : comma - pos));
        if (!token.empty()) {
            char *end = nullptr;
            uint64_t v = std::strtoull(token.c_str(), &end, 0);
            if (!end || *end != '\0') return false;
            out.push_back(v);
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return !out.empty();
}

bool json_find_value(const std::string &json, std::string_view key, size_t &val_pos) {
    std::string needle = "\"";
    needle.append(key);
    needle.push_back('"');
    size_t pos = 0;
    while ((pos = json.find(needle, pos)) != std::string::npos) {
        size_t after = pos + needle.size();
        while (after < json.size() && (json[after] == ' ' || json[after] == '\t' || json[after] == '\r' || json[after] == '\n')) ++after;
        if (after < json.size() && json[after] == ':') {
            ++after;
            while (after < json.size() && (json[after] == ' ' || json[after] == '\t' || json[after] == '\r' || json[after] == '\n')) ++after;
            val_pos = after;
            return true;
        }
        pos = after;
    }
    return false;
}

bool json_get_bool(const std::string &json, std::string_view key, bool &out) {
    size_t p = 0;
    if (!json_find_value(json, key, p)) return false;
    if (json.compare(p, 4, "true") == 0) { out = true; return true; }
    if (json.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

bool json_get_u64(const std::string &json, std::string_view key, uint64_t &out) {
    size_t p = 0;
    if (!json_find_value(json, key, p)) return false;
    if (json[p] == '"') {
        ++p;
        size_t end = json.find('"', p);
        if (end == std::string::npos) return false;
        std::string s = json.substr(p, end - p);
        char *ep = nullptr;
        out = std::strtoull(s.c_str(), &ep, 0);
        return ep && *ep == '\0';
    }
    char *ep = nullptr;
    out = std::strtoull(json.c_str() + p, &ep, 0);
    return ep && ep != json.c_str() + p;
}

bool json_get_str(const std::string &json, std::string_view key, std::string &out) {
    size_t p = 0;
    if (!json_find_value(json, key, p) || p >= json.size() || json[p] != '"') return false;
    ++p;
    size_t end = json.find('"', p);
    if (end == std::string::npos) return false;
    out = json.substr(p, end - p);
    return true;
}

bool json_get_u64_array(const std::string &json, std::string_view key, std::vector<uint64_t> &out) {
    size_t p = 0;
    if (!json_find_value(json, key, p) || p >= json.size() || json[p] != '[') return false;
    ++p;
    size_t close = json.find(']', p);
    if (close == std::string::npos) return false;
    out.clear();
    const char *cur = json.c_str() + p;
    const char *lim = json.c_str() + close;
    while (cur < lim) {
        while (cur < lim && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n' || *cur == ',')) ++cur;
        if (cur >= lim) break;
        char *ep = nullptr;
        uint64_t v = std::strtoull(cur, &ep, 0);
        if (!ep || ep == cur) return false;
        out.push_back(v);
        cur = ep;
    }
    return true;
}

bool load_lift_opts_json(const std::string &path, v2s::VhCfgTranslateOptions &opts) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string json((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (json.empty()) return false;

    opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts.descriptor_layout = vulkend_default_descriptor_layout();

    std::string stage_str;
    if (json_get_str(json, "stage", stage_str)) {
        if (stage_str == "vertex") opts.stage = v2s::VhShaderStage::Vertex;
        else if (stage_str == "varying") { opts.stage = v2s::VhShaderStage::Vertex; opts.is_varying_only = true; }
        else if (stage_str == "fragment") opts.stage = v2s::VhShaderStage::Fragment;
        else if (stage_str == "blend") opts.stage = v2s::VhShaderStage::Blend;
        else opts.stage = v2s::VhShaderStage::Compute;
    }
    uint64_t u = 0;
    bool b = false;
    std::vector<uint64_t> arr;
    if (json_get_bool(json, "is_varying_only", b)) opts.is_varying_only = b;
    if (json_get_u64(json, "gpu_arch", u)) opts.gpu_arch = static_cast<uint8_t>(u);
    if (json_get_u64(json, "rt_count", u)) opts.rt_count = static_cast<uint32_t>(u);
    if (json_get_u64(json, "srt_ssbo_count", u)) opts.srt_ssbo_count = static_cast<uint32_t>(u);
    if (json_get_u64_array(json, "workgroup_size", arr) && arr.size() >= 3u) {
        opts.workgroup_size[0] = static_cast<uint32_t>(arr[0]);
        opts.workgroup_size[1] = static_cast<uint32_t>(arr[1]);
        opts.workgroup_size[2] = static_cast<uint32_t>(arr[2]);
    }
    if (json_get_u64(json, "wls_size_bytes", u)) opts.wls_size_bytes = static_cast<uint32_t>(u);
    if (json_get_u64(json, "tls_size_bytes", u)) opts.tls_size_bytes = static_cast<uint32_t>(u);
    if (json_get_bool(json, "enable_bda_xlate_hook", b)) opts.enable_bda_xlate_hook = b;
    if (json_get_bool(json, "early_fragment_tests", b)) opts.early_fragment_tests = b;
    if (json_get_bool(json, "idvs_screen_space_pos", b)) opts.idvs_screen_space_pos = b;
    if (json_get_bool(json, "idvs_depth_clamp_enable", b)) opts.idvs_depth_clamp_enable = b;
    if (json_get_u64(json, "idvs_vary_fau_offset_words", u)) opts.idvs_vary_fau_offset_words = static_cast<uint32_t>(u);
    if (json_get_u64(json, "idvs_meta_fau_offset_words", u)) opts.idvs_meta_fau_offset_words = static_cast<uint32_t>(u);
    if (json_get_u64(json, "fs_frame_arg_fau_offset_words", u)) opts.fs_frame_arg_fau_offset_words = static_cast<uint32_t>(u);
    if (json_get_u64(json, "idvs_frag_var_f16_mask", u)) opts.idvs_frag_var_f16_mask = static_cast<uint32_t>(u);
    if (json_get_u64(json, "idvs_frag_var_mixed_flat_mask", u)) opts.idvs_frag_var_mixed_flat_mask = static_cast<uint32_t>(u);
    if (json_get_u64(json, "frag_rt_uint_mask", u)) opts.frag_rt_uint_mask = static_cast<uint8_t>(u);
    if (json_get_u64_array(json, "frag_rt_swizzle", arr)) {
        for (size_t i = 0; i < arr.size() && i < 8u; ++i) {
            opts.frag_rt_swizzle[i] = static_cast<uint16_t>(arr[i] & 0xFFFu);
        }
    }
    if (json_get_bool(json, "frag_use_bda_tex", b)) opts.frag_use_bda_tex = b;
    if (json_get_u64(json, "tex_msaa_mask", u)) opts.tex_msaa_mask = static_cast<uint32_t>(u);
    if (json_get_u64(json, "tex_uint_mask", u)) opts.tex_uint_mask = static_cast<uint32_t>(u);
    if (json_get_u64_array(json, "tex_msaa_log2", arr)) {
        for (size_t i = 0; i < arr.size() && i < 32u; ++i) {
            opts.tex_msaa_log2[i] = static_cast<uint8_t>(arr[i]);
        }
    }
    if (json_get_bool(json, "vs_use_bda_attr", b)) opts.vs_use_bda_attr = b;
    if (json_get_bool(json, "compute_vertex_stage", b)) opts.compute_vertex_stage = b;
    if (json_get_u64(json, "spd_hw_preload_mask", u)) opts.spd_hw_preload_mask = static_cast<uint16_t>(u & 0xFFFFu);
    if (json_get_u64(json, "spd_ftz_mode", u)) opts.spd_ftz_mode = static_cast<uint8_t>(u & 3u);
    if (json_get_bool(json, "spd_suppress_nan", b)) opts.spd_suppress_nan = b;
    if (json_get_bool(json, "spd_suppress_inf", b)) opts.spd_suppress_inf = b;
    if (json_get_bool(json, "emit_float_controls", b)) opts.emit_float_controls = b;
    if (json_get_bool(json, "enable_gpu_desc_walk", b)) opts.enable_gpu_desc_walk = b;
    if (json_get_bool(json, "enable_bda_tlb", b)) opts.enable_bda_tlb = b;
    if (json_get_bool(json, "enable_bda_tlb_subgroup", b)) opts.enable_bda_tlb_subgroup = b;
    if (json_get_bool(json, "enable_direct_desc_fastpath", b)) opts.enable_direct_desc_fastpath = b;
    if (json_get_bool(json, "direct_pka_aligned4", b)) opts.direct_pka_aligned4 = b;
    if (json_get_u64(json, "fau_set", u)) opts.descriptor_layout.fau_set = static_cast<uint32_t>(u);
    if (json_get_u64(json, "fau_binding", u)) opts.descriptor_layout.fau_binding = static_cast<uint32_t>(u);
    if (json_get_u64(json, "bda_table_set", u)) opts.descriptor_layout.bda_table_set = static_cast<uint32_t>(u);
    if (json_get_u64(json, "bda_table_binding", u)) opts.descriptor_layout.bda_table_binding = static_cast<uint32_t>(u);
    if (json_get_u64(json, "fault_fb_set", u)) opts.descriptor_layout.fault_fb_set = static_cast<uint32_t>(u);
    if (json_get_u64(json, "fault_fb_binding", u)) opts.descriptor_layout.fault_fb_binding = static_cast<uint32_t>(u);
    if (json_get_u64(json, "srt_ssbo_set", u)) opts.descriptor_layout.srt_ssbo_set = static_cast<uint32_t>(u);
    if (json_get_u64(json, "srt_ssbo_base_binding", u)) opts.descriptor_layout.srt_ssbo_base_binding = static_cast<uint32_t>(u);
    if (json_get_u64(json, "tex_set", u)) opts.descriptor_layout.tex_set = static_cast<uint32_t>(u);
    if (json_get_u64(json, "storage_img_set", u)) opts.descriptor_layout.storage_img_set = static_cast<uint32_t>(u);
    opts.descriptor_layout.layout_valid = true;
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    std::string words_csv;
    std::string in_path;
    std::string out_path;
    std::string opts_path;
    std::string smoke_kind;
    uint32_t stage = VH_STAGE_COMPUTE;
    uint32_t num_buffers = 2u;
    uint32_t srt_set = 0u;
    uint8_t gpu_arch = 11u;
    bool probe_alu = false;
    bool translate_cfg = false;
    bool disasm = false;
    bool force_sm = false;
    bool print_stats = false;
    bool vulkend_bda = false;
    bool direct_desc = false;
    uint64_t preload_mask = 0xFFULL;
    uint64_t output_mask = 0xFFULL;
    uint32_t trip_guard = 0u;
    bool debug_symbols = false;
    bool do_validate = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--words" && i + 1 < argc) {
            words_csv = argv[++i];
        } else if (arg == "--in" && i + 1 < argc) {
            in_path = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--opts" && i + 1 < argc) {
            opts_path = argv[++i];
            translate_cfg = true;
        } else if (arg == "--smoke-spv" && i + 1 < argc) {
            smoke_kind = argv[++i];
        } else if (arg == "--probe-alu") {
            probe_alu = true;
        } else if (arg == "--translate-cfg") {
            translate_cfg = true;
        } else if (arg == "--disasm") {
            disasm = true;
        } else if (arg == "--force-sm") {
            force_sm = true;
        } else if (arg == "--stats") {
            print_stats = true;
        } else if (arg == "--vulkend-bda") {
            vulkend_bda = true;
            translate_cfg = true;
        } else if (arg == "--direct-desc") {
            direct_desc = true;
            vulkend_bda = true;
            translate_cfg = true;
        } else if (arg == "--preload-mask" && i + 1 < argc) {
            preload_mask = std::strtoull(argv[++i], nullptr, 0);
        } else if (arg == "--output-mask" && i + 1 < argc) {
            output_mask = std::strtoull(argv[++i], nullptr, 0);
        } else if (arg == "--trip-guard" && i + 1 < argc) {
            trip_guard = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (arg == "--arch" && i + 1 < argc) {
            gpu_arch = static_cast<uint8_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (arg == "--debug-symbols") {
            debug_symbols = true;
        } else if (arg == "--buffers" && i + 1 < argc) {
            num_buffers = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (arg == "--srt-set" && i + 1 < argc) {
            srt_set = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (arg == "--validate") {
            do_validate = true;
        } else if (arg == "--stage" && i + 1 < argc) {
            const std::string_view st(argv[++i]);
            if (st == "compute") stage = VH_STAGE_COMPUTE;
            else if (st == "vertex") stage = VH_STAGE_VERTEX;
            else if (st == "fragment") stage = VH_STAGE_FRAGMENT;
            else if (st == "blend") stage = VH_STAGE_BLEND;
            else {
                std::fprintf(stderr, "v2s_cli: unknown stage '%s'\n", argv[i]);
                return 2;
            }
        } else {
            std::fprintf(stderr, "Usage: v2s_cli (--words HEX,... | --in FILE | --smoke-spv KIND) [--opts lift_opts.json] [--probe-alu] [--arch N] [--debug-symbols] [--out FILE] [--stage S] [--buffers N] [--srt-set N] [--validate]\n");
            return 2;
        }
    }

    if (disasm) {
        std::vector<uint8_t> code_bytes;
        if (!words_csv.empty()) {
            std::vector<uint64_t> w64;
            if (!parse_hex_words(words_csv, w64)) {
                std::fprintf(stderr, "v2s_cli: failed to parse --words\n");
                return 2;
            }
            code_bytes.resize(w64.size() * sizeof(uint64_t));
            std::memcpy(code_bytes.data(), w64.data(), code_bytes.size());
        } else if (!in_path.empty()) {
            std::ifstream ifs(in_path, std::ios::binary);
            if (!ifs) {
                std::fprintf(stderr, "v2s_cli: cannot open %s\n", in_path.c_str());
                return 1;
            }
            code_bytes.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        } else {
            std::fprintf(stderr, "v2s_cli: --disasm requires --in or --words\n");
            return 2;
        }
        FILE *outf = stdout;
        if (!out_path.empty()) {
            outf = std::fopen(out_path.c_str(), "w");
            if (!outf) {
                std::fprintf(stderr, "v2s_cli: cannot write %s\n", out_path.c_str());
                return 1;
            }
        }
        const size_t nwords = code_bytes.size() / 8u;
        char buf[256];
        for (size_t i = 0; i < nwords; ++i) {
            uint64_t w = 0u;
            std::memcpy(&w, code_bytes.data() + i * 8u, 8u);
            v2s::VhInsn insn{};
            (void)v2s::vh_decode(w, gpu_arch, &insn);
            buf[0] = '\0';
            (void)v2s::vh_disasm(&insn, buf, sizeof(buf));
            std::fprintf(outf, "0x%04zx: %016llx  %s\n",
                         i * 8u, static_cast<unsigned long long>(w), buf);
        }
        if (outf != stdout) std::fclose(outf);
        return 0;
    }

    std::vector<uint32_t> spv_words;
    if (!smoke_kind.empty()) {
        if (!build_smoke_shader(smoke_kind, spv_words)) {
            std::fprintf(stderr, "v2s_cli: failed to build smoke shader '%s'\n", smoke_kind.c_str());
            return 1;
        }
    } else if (translate_cfg) {
        std::vector<uint64_t> w64;
        if (!words_csv.empty()) {
            if (!parse_hex_words(words_csv, w64)) {
                std::fprintf(stderr, "v2s_cli: failed to parse --words\n");
                return 2;
            }
        } else if (!in_path.empty()) {
            std::ifstream ifs(in_path, std::ios::binary);
            if (!ifs) {
                std::fprintf(stderr, "v2s_cli: failed to open '%s'\n", in_path.c_str());
                return 2;
            }
            std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)),
                                     std::istreambuf_iterator<char>());
            if (raw.empty() || (raw.size() % 8u) != 0u) {
                std::fprintf(stderr, "v2s_cli: input file must be non-empty multiple of 8 bytes\n");
                return 2;
            }
            w64.resize(raw.size() / 8u);
            std::memcpy(w64.data(), raw.data(), raw.size());
        } else {
            std::fprintf(stderr, "v2s_cli: --translate-cfg requires --words or --in\n");
            return 2;
        }
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = gpu_arch;
        opts.spd_preload_mask = preload_mask;
        opts.output_reg_mask = output_mask;
        opts.fuzzer_trip_guard = trip_guard;
        opts.debug_symbols = debug_symbols;
        opts.validate_spirv = false;
        opts.force_state_machine = force_sm;
        if (stage == VH_STAGE_VERTEX) opts.stage = v2s::VhShaderStage::Vertex;
        else if (stage == VH_STAGE_FRAGMENT) opts.stage = v2s::VhShaderStage::Fragment;
        else if (stage == VH_STAGE_BLEND) opts.stage = v2s::VhShaderStage::Blend;
        else opts.stage = v2s::VhShaderStage::Compute;
        if (!opts_path.empty()) {
            if (!load_lift_opts_json(opts_path, opts)) {
                std::fprintf(stderr, "v2s_cli: failed to load --opts '%s'\n", opts_path.c_str());
                return 2;
            }
            opts.debug_symbols = debug_symbols;
            opts.force_state_machine = force_sm;
            opts.fuzzer_trip_guard = trip_guard;
        } else if (vulkend_bda) {
            opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
            opts.descriptor_layout = vulkend_default_descriptor_layout();
            opts.srt_ssbo_count = num_buffers ? num_buffers : 16u;
            opts.enable_bda_xlate_hook = true;
            opts.enable_gpu_desc_walk = true;
            opts.enable_bda_tlb = true;
            opts.frag_use_bda_tex = (opts.stage == v2s::VhShaderStage::Fragment || opts.stage == v2s::VhShaderStage::Blend);
            opts.vs_use_bda_attr = (opts.stage == v2s::VhShaderStage::Vertex);
            opts.enable_direct_desc_fastpath = direct_desc;
        }
        v2s::VhCfgTranslateStats stats{};
        v2s::VhCfgDiag diag{};
        const v2s::VhCfgStatus st = v2s::vh_translate_shader_cfg(
            w64.data(), w64.size(), opts, spv_words, &stats, &diag);
        if (st != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "v2s_cli: --translate-cfg failed status=%u pc=%u: %s\n",
                         static_cast<unsigned>(st), diag.fault_pc, diag.message.c_str());
            return 1;
        }
        if (print_stats) {
            std::fprintf(stderr,
                         "v2s_cfg_stats: blocks=%u loops=%u synth_latches=%u sel=%u red_loops=%u irred=%u vars=%u fwd=%u loads=%u stores=%u cross=0x%llx uses_bda=%u direct_tier=%u pka_slots=%u\n",
                         stats.num_blocks, stats.num_natural_loops, stats.num_synthetic_latches,
                         stats.num_reducible_selections, stats.num_reducible_loops,
                         stats.num_irreducible_fallbacks, stats.num_func_vars,
                         stats.num_ssa_forwards, stats.num_loads, stats.num_stores,
                         static_cast<unsigned long long>(stats.cross_mask),
                         stats.uses_bda ? 1u : 0u,
                         static_cast<unsigned>(stats.direct_desc_tier),
                         static_cast<unsigned>(stats.direct_pka_slot_count));
        }
    } else if (probe_alu) {
        std::vector<uint64_t> w64;
        if (words_csv.empty() || !parse_hex_words(words_csv, w64) || w64.size() != 1u) {
            std::fprintf(stderr, "v2s_cli: --probe-alu requires a single 64-bit --words HEX value\n");
            return 2;
        }
        uint16_t opcode = 0u;
        if (!v2s::build_alu_probe_module(w64[0], gpu_arch, spv_words, &opcode, debug_symbols)) {
            std::fprintf(stderr, "v2s_cli: --probe-alu failed for word=0x%016llx arch=v%u (opcode=0x%03x)\n",
                         static_cast<unsigned long long>(w64[0]), static_cast<unsigned>(gpu_arch),
                         static_cast<unsigned>(opcode));
            return 1;
        }
    } else {
        std::vector<uint8_t> code_bytes;
        if (!words_csv.empty()) {
            std::vector<uint64_t> w64;
            if (!parse_hex_words(words_csv, w64)) {
                std::fprintf(stderr, "v2s_cli: failed to parse --words\n");
                return 2;
            }
            code_bytes.resize(w64.size() * sizeof(uint64_t));
            std::memcpy(code_bytes.data(), w64.data(), code_bytes.size());
        } else if (!in_path.empty()) {
            std::ifstream ifs(in_path, std::ios::binary);
            if (!ifs) {
                std::fprintf(stderr, "v2s_cli: cannot open %s\n", in_path.c_str());
                return 1;
            }
            code_bytes.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        } else {
            std::fprintf(stderr, "v2s_cli: specify --words, --in, or --smoke-spv\n");
            return 2;
        }

        struct valhall_to_spirv_options opts{};
        opts.stage = stage;
        opts.num_buffers = num_buffers;
        opts.srt_descriptor_set = srt_set;

        struct valhall_to_spirv_result res{};
        const int rc = valhall_to_spirv_translate_ex(code_bytes.data(), code_bytes.size(), &opts, &res);
        if (rc != 0 || !res.words || res.word_count == 0u) {
            std::fprintf(stderr, "v2s_cli: translation failed (rc=%d, unsupported_op=0x%03x, pc=0x%04x)\n",
                         rc, res.first_unsupported_op, res.fault_pc_offset);
            valhall_to_spirv_free(&res);
            return 1;
        }
        spv_words.assign(res.words, res.words + res.word_count);
        valhall_to_spirv_free(&res);
    }

    if (do_validate) {
        const auto rep = v2s::validate_spirv_out_of_process(spv_words.data(), spv_words.size());
        if (rep.status == v2s::SpvValidateStatus::InvalidSpirv ||
            rep.status == v2s::SpvValidateStatus::SpawnError) {
            std::fprintf(stderr, "v2s_cli: spirv-val failed:\n%s\n%s\n",
                         rep.validator_stderr.c_str(), rep.disassembly.c_str());
            return 1;
        }
    }

    if (!out_path.empty()) {
        std::ofstream ofs(out_path, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "v2s_cli: cannot write %s\n", out_path.c_str());
            return 1;
        }
        ofs.write(reinterpret_cast<const char *>(spv_words.data()),
                  static_cast<std::streamsize>(spv_words.size() * sizeof(uint32_t)));
    } else {
        std::fwrite(spv_words.data(), sizeof(uint32_t), spv_words.size(), stdout);
    }
    return 0;
}
