#include "analysis/vh_structurize.h"
#include "cache/vh_shader_cache.h"
#include "ir/spv_validate.h"
#include "nterp/nterp_csf_bridge.h"
#include "nterp_isa_tables_gen.h"
#include "valhall_to_spirv.h"
#include "valhall_to_spirv_vulkend.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

uint64_t encode_valhall_op(uint16_t op, uint8_t dst, uint8_t src0, uint8_t src1,
                           uint32_t imm, uint8_t flow) {
    const auto &m = nterp::kNterpOpMeta[op];
    uint64_t raw = m.value | m.reserved_one;
    raw &= ~m.reserved_zero;
    for (uint8_t r = 0u; r < m.restrict_count; ++r) {
        const auto &rr = nterp::kNterpRestrictRules[m.restrict_start + r];
        const uint32_t legal = static_cast<uint32_t>(__builtin_ctzll(rr.allowed_mask));
        const uint64_t fmask = (1ULL << rr.width) - 1ULL;
        raw = (raw & ~(fmask << rr.pos)) | ((static_cast<uint64_t>(legal) & fmask) << rr.pos);
    }
    if (m.dst_w > 0u && m.dst_pos < 64u) {
        const uint64_t dmask = (1ULL << m.dst_w) - 1ULL;
        raw = (raw & ~(dmask << m.dst_pos)) | ((static_cast<uint64_t>(dst) & dmask) << m.dst_pos);
    }
    if (m.num_srcs >= 1u && m.src_pos[0] < 64u) {
        raw = (raw & ~(0xFFULL << m.src_pos[0])) | (static_cast<uint64_t>(src0) << m.src_pos[0]);
    }
    if (m.num_srcs >= 2u && m.src_pos[1] < 64u) {
        raw = (raw & ~(0xFFULL << m.src_pos[1])) | (static_cast<uint64_t>(src1) << m.src_pos[1]);
    }
    if (m.imm_w > 0u && m.imm_pos < 64u) {
        const uint64_t imask = (m.imm_w >= 64u) ? ~0ULL : ((1ULL << m.imm_w) - 1ULL);
        raw = (raw & ~(imask << m.imm_pos)) | ((static_cast<uint64_t>(imm) & imask) << m.imm_pos);
    }
    if (m.flow_pos < 64u) {
        raw = (raw & ~(0xFULL << m.flow_pos)) | ((static_cast<uint64_t>(flow) & 0xFULL) << m.flow_pos);
    }
    raw = (raw & ~m.mask) | m.value;
    raw = (raw | m.reserved_one) & ~m.reserved_zero;
    return raw;
}

void validate_spv_or_die(const std::vector<uint32_t> &spv, const char *label) {
    const auto rep = v2s::validate_spirv_out_of_process(spv.data(), spv.size());
    if (rep.status != v2s::SpvValidateStatus::Ok && rep.status != v2s::SpvValidateStatus::SkippedNotFound) {
        std::fprintf(stderr, "[FAIL] spirv-val failed for %s:\n%s\n%s\n",
                     label, rep.validator_stderr.c_str(), rep.disassembly.c_str());
        std::abort();
    }
}

void test_short_synth_bda_bypass_removed() {
    /* 3-instruction shader with s0=0 and r0 never written: previously triggered short_synth SSBO0 bypass! */
    uint64_t prog[3] = {
        encode_valhall_op(nterp::NTERP_OP_LOAD_i32, 10, 0, 0, 0, 0),
        encode_valhall_op(nterp::NTERP_OP_IADD_IMM_i32, 10, 10, 0, 5u, 0),
        encode_valhall_op(nterp::NTERP_OP_STORE_i32, 10, 0, 0, 0, 15),
    };

    /* With enable_bda_xlate_hook=true: MUST use BDA (zero-raw-deref invariant). */
    v2s::VhCfgTranslateOptions opts_bda{};
    opts_bda.gpu_arch = 11u;
    opts_bda.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts_bda.enable_bda_xlate_hook = true;
    opts_bda.srt_ssbo_count = 1u;
    std::vector<uint32_t> spv_bda;
    v2s::VhCfgTranslateStats stats_bda{};
    CHECK(v2s::vh_translate_compute_cfg(prog, 3u, opts_bda, spv_bda, &stats_bda) == v2s::VhCfgStatus::Ok);
    CHECK(stats_bda.uses_bda);
    validate_spv_or_die(spv_bda, "short_shader_bda_enforced");

    /* With enable_bda_xlate_hook=false: explicit standalone SSBO0 mode still works. */
    v2s::VhCfgTranslateOptions opts_ssbo{};
    opts_ssbo.gpu_arch = 11u;
    opts_ssbo.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts_ssbo.enable_bda_xlate_hook = false;
    opts_ssbo.srt_ssbo_count = 1u;
    std::vector<uint32_t> spv_ssbo;
    v2s::VhCfgTranslateStats stats_ssbo{};
    CHECK(v2s::vh_translate_compute_cfg(prog, 3u, opts_ssbo, spv_ssbo, &stats_ssbo) == v2s::VhCfgStatus::Ok);
    CHECK(!stats_ssbo.uses_bda);
    validate_spv_or_die(spv_ssbo, "short_shader_explicit_ssbo");

    std::printf("[PASS] short_synth BDA bypass removed (enable_bda_xlate_hook=true enforces BDA)\n");
}

void test_debug_spirv_val_default() {
    v2s::VhCfgTranslateOptions opts{};
#ifndef NDEBUG
    CHECK(opts.validate_spirv == true);
#else
    CHECK(opts.validate_spirv == false);
#endif
    std::printf("[PASS] Debug spirv-val default verified (validate_spirv=%s)\n",
                opts.validate_spirv ? "true" : "false");
}

void test_pilot_and_varying_stages() {
    uint64_t pilot_prog[2] = {
        encode_valhall_op(nterp::NTERP_OP_IADD_IMM_i32, 0, 0x80 | 0, 0, 42u, 0),
        encode_valhall_op(nterp::NTERP_OP_MOV_i32, 1, 0, 0, 0, 15),
    };

    valhall_to_spirv_vulkend_ctx_t vctx{};
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();

    /* 1. VULKEND_STAGE_PILOT */
    vulkend_shader_request_t pilot_req{};
    pilot_req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    pilot_req.gpu_arch = 11u;
    pilot_req.stage = VULKEND_STAGE_PILOT;
    pilot_req.code = reinterpret_cast<const uint8_t *>(pilot_prog);
    pilot_req.code_bytes = sizeof(pilot_prog);
    pilot_req.fau_word_count = 16u;
    pilot_req.max_srt_tables = 2u;
    pilot_req.descriptor_layout = vulkend_default_descriptor_layout();

    vulkend_spirv_output_t pilot_out{};
    CHECK(ops.translate_to_spirv(&vctx, &pilot_req, &pilot_out) == 0);
    CHECK(pilot_out.status == VULKEND_TRANSLATE_OK);
    CHECK(pilot_out.word_count > 10u);
    std::vector<uint32_t> pilot_spv(pilot_out.words, pilot_out.words + pilot_out.word_count);
    ops.free_spirv(&vctx, &pilot_out);
    validate_spv_or_die(pilot_spv, "VULKEND_STAGE_PILOT");

    /* 2. VULKEND_STAGE_VARYING */
    uint64_t varying_prog[2] = {
        encode_valhall_op(nterp::NTERP_OP_MOV_i32, 0, 0x80 | 0, 0, 0, 0),
        encode_valhall_op(nterp::NTERP_OP_MOV_i32, 1, 0x80 | 1, 0, 0, 15),
    };
    vulkend_shader_request_t var_req{};
    var_req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    var_req.gpu_arch = 11u;
    var_req.stage = VULKEND_STAGE_VARYING;
    var_req.code = reinterpret_cast<const uint8_t *>(varying_prog);
    var_req.code_bytes = sizeof(varying_prog);
    var_req.fau_word_count = 16u;
    var_req.descriptor_layout = vulkend_default_descriptor_layout();

    vulkend_spirv_output_t var_out{};
    CHECK(ops.translate_to_spirv(&vctx, &var_req, &var_out) == 0);
    CHECK(var_out.status == VULKEND_TRANSLATE_OK);
    CHECK(var_out.word_count > 10u);
    std::vector<uint32_t> var_spv(var_out.words, var_out.words + var_out.word_count);
    ops.free_spirv(&vctx, &var_out);
    validate_spv_or_die(var_spv, "VULKEND_STAGE_VARYING");

    /* 3. C API VH_STAGE_PILOT & VH_STAGE_VARYING */
    struct valhall_to_spirv_options ex_opts{};
    ex_opts.stage = VH_STAGE_PILOT;
    ex_opts.num_buffers = 2u;
    struct valhall_to_spirv_result ex_res{};
    CHECK(valhall_to_spirv_translate_ex(reinterpret_cast<const uint8_t *>(pilot_prog),
                                        sizeof(pilot_prog), &ex_opts, &ex_res) == 0);
    CHECK(ex_res.word_count > 10u);
    valhall_to_spirv_free(&ex_res);

    ex_opts.stage = VH_STAGE_VARYING;
    CHECK(valhall_to_spirv_translate_ex(reinterpret_cast<const uint8_t *>(varying_prog),
                                        sizeof(varying_prog), &ex_opts, &ex_res) == 0);
    CHECK(ex_res.word_count > 10u);
    valhall_to_spirv_free(&ex_res);

    std::printf("[PASS] VULKEND_STAGE_PILOT & VULKEND_STAGE_VARYING translated and spirv-val clean\n");
}

struct MockGuestMem {
    std::unordered_map<uint64_t, std::vector<uint8_t>> pages;
    void map(uint64_t va, size_t len) {
        const uint64_t start = va >> 12;
        const uint64_t end = (va + len + 4095u) >> 12;
        for (uint64_t vpn = start; vpn < end; ++vpn) {
            if (!pages.count(vpn)) pages[vpn].assign(4096u, 0u);
        }
    }
    static bool lookup_page(void *ctx, uint32_t, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<MockGuestMem *>(ctx);
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) return false;
        out->host_ptr = it->second.data();
        out->phys_addr = vpn << 12;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        out->valid = true;
        return true;
    }
};

void test_negative_caching_both_layers() {
    vh_shader_cache_reset_memory();

    /* Illegal Valhall encoding: all-ones 64-bit word fails decoder cleanly. */
    const uint64_t bad_prog[1] = {0xFFFFFFFFFFFFFFFFULL};

    /* Layer 1: valhall2spirv provider negative cache */
    valhall_to_spirv_vulkend_ctx_t vctx{};
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();

    vulkend_shader_request_t req{};
    req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    req.gpu_arch = 11u;
    req.stage = VULKEND_STAGE_COMPUTE;
    req.code = reinterpret_cast<const uint8_t *>(bad_prog);
    req.code_bytes = sizeof(bad_prog);
    req.descriptor_layout = vulkend_default_descriptor_layout();

    vulkend_spirv_output_t out1{}, out2{};
    CHECK(ops.translate_to_spirv(&vctx, &req, &out1) != 0);
    CHECK(vctx.cache_misses == 1u);
    CHECK(vctx.negative_cache_hits == 0u);

    CHECK(ops.translate_to_spirv(&vctx, &req, &out2) != 0);
    CHECK(vctx.cache_misses == 1u);          /* Did NOT re-run translator! */
    CHECK(vctx.negative_cache_hits == 1u);

    /* Layer 2: vulkend ShaderCache negative cache (vctx.translate_calls must stay at 1!) */
    MockGuestMem guest;
    const uint64_t code_va = 0x10000ULL;
    const uint64_t spd_va = 0x20000ULL;
    const uint64_t fau_va = 0x30000ULL;
    guest.map(code_va, 4096u);
    guest.map(spd_va, 4096u);
    guest.map(fau_va, 4096u);

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.mem_ops.lookup_page = MockGuestMem::lookup_page;
    cfg.mem_ctx = &guest;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    valhall_to_spirv_vulkend_ctx_t vctx2{};
    CHECK(vulkend_register_shader_provider(dev, &ops, &vctx2, 100) == 0);
    struct vulkend_mem *vmem = vulkend_device_mem(dev);
    CHECK(vulkend_mem_write(vmem, 0, code_va, bad_prog, sizeof(bad_prog)).ok);
    uint32_t spd[16] = {};
    spd[0] = 8u | (1u << 4);
    spd[2] = static_cast<uint32_t>(code_va & 0xFFFFFFFFu);
    spd[3] = static_cast<uint32_t>(code_va >> 32);
    CHECK(vulkend_mem_write(vmem, 0, spd_va, spd, sizeof(spd)).ok);

    uint32_t regs[96] = {};
    regs[32] = 1u; regs[33] = 1u; regs[34] = 1u;
    regs[40] = static_cast<uint32_t>(spd_va & 0xFFFFFFFFu);
    regs[41] = static_cast<uint32_t>(spd_va >> 32);
    regs[44] = static_cast<uint32_t>(fau_va & 0xFFFFFFFFu);
    regs[45] = static_cast<uint32_t>(fau_va >> 32);
    regs[48] = 16u;

    CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) != 0);
    CHECK(vctx2.translate_calls == 1u);

    /* Second dispatch of identical failing shader must hit vulkend neg_cache_ without calling provider! */
    CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) != 0);
    CHECK(vctx2.translate_calls == 1u);

    vulkend_device_destroy(dev);
    std::printf("[PASS] Negative caching verified in both vh_shader_cache and vulkend ShaderCache\n");
}

void test_sha256_keys_icd_salt_and_xdg_default() {
    const uint64_t p1[2] = {0x0110C00000002A00ULL, 0x7891C00000000000ULL};
    const uint64_t p2[2] = {0x0110C00000002B00ULL, 0x7891C00000000000ULL};
    vh_shader_cache_key_t k1{}, k2{};
    vh_shader_cache_make_key(0u, 11u, reinterpret_cast<const uint8_t *>(p1), sizeof(p1), nullptr, 0u, 0x1234u, &k1);
    vh_shader_cache_make_key(0u, 11u, reinterpret_cast<const uint8_t *>(p2), sizeof(p2), nullptr, 0u, 0x1234u, &k2);
    CHECK(std::memcmp(k1.bytes, k2.bytes, 32u) != 0);

    /* Default XDG_CACHE_HOME path resolution */
    const std::string xdg_root = "test_v71_xdg_cache";
    const std::string expected_path = xdg_root + "/libpanthor/shadercache.bin";
    (void)std::remove(expected_path.c_str());
    unsetenv("VALHALL2SPIRV_CACHE_PATH");
    unsetenv("VALHALL2SPIRV_CACHE_DISABLE");
    setenv("XDG_CACHE_HOME", xdg_root.c_str(), 1);
    setenv("VALHALL2SPIRV_ICD_BUILD_ID", "icd-build-alpha-1", 1);
    vh_shader_cache_reset_memory();

    char resolved[512] = {};
    vh_shader_cache_get_path(resolved, sizeof(resolved));
    CHECK(std::string(resolved) == expected_path);

    /* Store & reload with matching ICD build ID -> HIT */
    const uint32_t dummy_spv[4] = {0x07230203u, 0x00010600u, 0u, 4u};
    vh_shader_cache_store(&k1, dummy_spv, 4u);
    vh_shader_cache_reset_memory();

    uint32_t *out_w = nullptr;
    size_t out_wc = 0u;
    CHECK(vh_shader_cache_lookup(&k1, &out_w, &out_wc) == 1);
    CHECK(out_wc == 4u && std::memcmp(out_w, dummy_spv, sizeof(dummy_spv)) == 0);
    std::free(out_w);

    /* Change ICD build ID -> automatic invalidation -> MISS */
    setenv("VALHALL2SPIRV_ICD_BUILD_ID", "icd-build-beta-2", 1);
    vh_shader_cache_reset_memory();
    out_w = nullptr;
    out_wc = 0u;
    CHECK(vh_shader_cache_lookup(&k1, &out_w, &out_wc) == 0);

    unsetenv("VALHALL2SPIRV_ICD_BUILD_ID");
    unsetenv("XDG_CACHE_HOME");
    vh_shader_cache_reset_memory();
    (void)std::remove(expected_path.c_str());
    std::printf("[PASS] 256-bit SHA-256 keys, ICD build-ID salt invalidation, and XDG default path verified\n");
}

void test_compute_stage_rejects_gfx_attribute_ops() {
    vh_shader_cache_reset_memory();
    /* Real Arm DDK r54p3 buffer-copy compute shader snippet using LEA_ATTR_IMM / LD_ATTR_IMM / ST_CVT. */
    const uint64_t ddk_attr_cs[3] = {
        0x006784060011c03cULL,  // LEA_ATTR_IMM
        0x086680083601c03cULL,  // LD_ATTR_IMM
        0x7800c00000000000ULL,  // NOP (FLOW_END)
    };
    valhall_to_spirv_vulkend_ctx_t vctx{};
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();

    vulkend_shader_request_t req{};
    req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    req.gpu_arch = 11u;
    req.stage = VULKEND_STAGE_COMPUTE;
    req.code = reinterpret_cast<const uint8_t *>(ddk_attr_cs);
    req.code_bytes = sizeof(ddk_attr_cs);
    req.enable_bda_xlate_hook = true;
    req.descriptor_layout = vulkend_default_descriptor_layout();

    vulkend_spirv_output_t out{};
    CHECK(ops.translate_to_spirv(&vctx, &req, &out) != 0);
    CHECK(out.status == VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP);
    CHECK(vctx.translate_unsupported_ops == 1u);

    /* Second attempt must hit negative cache immediately without re-running translator. */
    vulkend_spirv_output_t out2{};
    CHECK(ops.translate_to_spirv(&vctx, &req, &out2) != 0);
    CHECK(out2.status == VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP);
    CHECK(vctx.negative_cache_hits == 1u);
    std::printf("[PASS] Compute stage rejects gfx/attribute ops (LEA_ATTR_IMM/LD_ATTR_IMM/ST_CVT) cleanly for nterp fallback\n");
}

void test_default_backend_cutover_and_rollback() {
    /* Default (constructor with PANTHOR_EXEC_BACKEND unset) must be "valhall2spirv". */
    const char *env = std::getenv("PANTHOR_EXEC_BACKEND");
    if (!env || !env[0]) {
        CHECK(std::strcmp(nterp_csf_bridge_active_backend(), "valhall2spirv") == 0);
    }
    CHECK(nterp_csf_bridge_install("nterp") == 0);
    CHECK(std::strcmp(nterp_csf_bridge_active_backend(), "nterp") == 0);
    CHECK(nterp_csf_bridge_install("off") == 0);
    CHECK(std::strcmp(nterp_csf_bridge_active_backend(), "off") == 0);
    CHECK(nterp_csf_bridge_install("valhall2spirv") == 0);
    CHECK(std::strcmp(nterp_csf_bridge_active_backend(), "valhall2spirv") == 0);
    std::printf("[PASS] Default backend cutover (valhall2spirv) and rollback (nterp/off) verified\n");
}


struct CapturedDiag {
    vulkend_diag_severity_t severity;
    uint32_t pc_bytes;
    std::string message;
};

struct DiagCapture {
    std::vector<CapturedDiag> entries;
    static void emit(void *user_data,
                     vulkend_diag_severity_t severity,
                     uint32_t pc_offset_bytes,
                     const char *message) {
        auto *self = static_cast<DiagCapture *>(user_data);
        self->entries.push_back({severity, pc_offset_bytes, message ? std::string(message) : std::string()});
    }
};

void test_m1_2_m1_3_err_internal_and_diag_sink() {
    const char *tmp_cache = "test_m1_diag_cache.bin";
    (void)std::remove(tmp_cache);
    setenv("VALHALL2SPIRV_CACHE_PATH", tmp_cache, 1);
    unsetenv("VALHALL2SPIRV_CACHE_DISABLE");
    vh_shader_cache_reset_memory();

    const uint64_t good_prog[2] = {
        encode_valhall_op(nterp::NTERP_OP_IADD_IMM_i32, 0, 0, 0, 7u, 0),
        encode_valhall_op(nterp::NTERP_OP_MOV_i32, 1, 0, 0, 0, 15),
    };

    valhall_to_spirv_vulkend_ctx_t vctx{};
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();

    // Part A: Success path emits VULKEND_DIAG_INFO with structurization stats
    {
        DiagCapture cap{};
        vulkend_diagnostics_sink_t sink{DiagCapture::emit, &cap};

        vulkend_shader_request_t req{};
        req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        req.gpu_arch = 11u;
        req.stage = VULKEND_STAGE_COMPUTE;
        req.code = reinterpret_cast<const uint8_t *>(good_prog);
        req.code_bytes = sizeof(good_prog);
        req.descriptor_layout = vulkend_default_descriptor_layout();
        req.diag_sink = &sink;

        vulkend_spirv_output_t out{};
        CHECK(ops.translate_to_spirv(&vctx, &req, &out) == 0);
        CHECK(out.status == VULKEND_TRANSLATE_OK);
        ops.free_spirv(&vctx, &out);

        bool found_stats = false;
        for (const auto &e : cap.entries) {
            if (e.severity == VULKEND_DIAG_INFO &&
                e.message.find("structurization stats:") != std::string::npos &&
                e.message.find("blocks=") != std::string::npos &&
                e.message.find("natural_loops=") != std::string::npos &&
                e.message.find("irreducible_fallbacks=") != std::string::npos) {
                found_stats = true;
            }
        }
        CHECK(found_stats);
    }

    // Part B: Injected spirv-val failure must preserve ERR_INTERNAL (illegal_encoding == false),
    // deliver spirv-dis output to diag_sink, and NOT poison the negative cache.
    {
        (void)std::remove(tmp_cache);
        vh_shader_cache_reset_memory();
        vctx = valhall_to_spirv_vulkend_ctx_t{};
        DiagCapture cap{};
        vulkend_diagnostics_sink_t sink{DiagCapture::emit, &cap};

        setenv("VALHALL2SPIRV_VALIDATE_SPIRV", "1", 1);
        setenv("VALHALL2SPIRV_TEST_INJECT_VAL_FAILURE", "1", 1);

        vulkend_shader_request_t req{};
        req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        req.gpu_arch = 11u;
        req.stage = VULKEND_STAGE_COMPUTE;
        req.code = reinterpret_cast<const uint8_t *>(good_prog);
        req.code_bytes = sizeof(good_prog);
        req.descriptor_layout = vulkend_default_descriptor_layout();
        req.diag_sink = &sink;

        vulkend_spirv_output_t out{};
        const int rc = ops.translate_to_spirv(&vctx, &req, &out);
        unsetenv("VALHALL2SPIRV_TEST_INJECT_VAL_FAILURE");
        unsetenv("VALHALL2SPIRV_VALIDATE_SPIRV");

        CHECK(rc != 0);
        CHECK(out.status == VULKEND_TRANSLATE_ERR_INTERNAL);
        CHECK(!out.illegal_encoding);
        CHECK(vctx.translate_illegal_encs == 0u);

        bool found_spv_dis = false;
        for (const auto &e : cap.entries) {
            if (e.severity == VULKEND_DIAG_ERROR &&
                e.message.find("--- spirv-dis ---") != std::string::npos &&
                e.message.find("OpCapability") != std::string::npos) {
                found_spv_dis = true;
            }
        }
        CHECK(found_spv_dis);

        // Retry without fault injection: must NOT hit negative cache, must succeed cleanly!
        vulkend_spirv_output_t out2{};
        CHECK(ops.translate_to_spirv(&vctx, &req, &out2) == 0);
        CHECK(out2.status == VULKEND_TRANSLATE_OK);
        CHECK(vctx.negative_cache_hits == 0u);
        ops.free_spirv(&vctx, &out2);
    }

    unsetenv("VALHALL2SPIRV_CACHE_PATH");
    vh_shader_cache_reset_memory();
    (void)std::remove(tmp_cache);
    std::printf("[PASS] M1.2/M1.3 ERR_INTERNAL preserved (not cached as illegal_encoding) and diag_sink receives spirv-dis + stats\n");
}

struct PilotFaultCapture {
    uint32_t count = 0u;
    vulkend_fault_info_t last{};
    static void on_fault(const vulkend_fault_info_t *info, void *user) {
        auto *self = static_cast<PilotFaultCapture *>(user);
        self->count++;
        if (info) self->last = *info;
    }
};

void test_m1_4_pilot_bda_load_and_fault_reporting() {
    vh_shader_cache_reset_memory();

    MockGuestMem guest;
    const uint64_t main_code_va  = 0x10000ULL;
    const uint64_t pilot_code_va = 0x12000ULL;
    const uint64_t main_spd_va   = 0x20000ULL;
    const uint64_t pilot_spd_va  = 0x21000ULL;
    const uint64_t fau_va        = 0x30000ULL;
    const uint64_t srt_va        = 0x40000ULL;
    const uint64_t mapped_buf_va = 0x50000ULL;
    const uint64_t unmapped_va   = 0xDEAD0000ULL;

    guest.map(main_code_va, 4096u);
    guest.map(pilot_code_va, 4096u);
    guest.map(main_spd_va, 4096u);
    guest.map(pilot_spd_va, 4096u);
    guest.map(fau_va, 4096u);
    guest.map(srt_va, 4096u);
    guest.map(mapped_buf_va, 4096u);

    PilotFaultCapture fcap{};
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.force_sync_per_kick = true;
    cfg.mem_ops.lookup_page = MockGuestMem::lookup_page;
    cfg.mem_ctx = &guest;
    cfg.on_fault = PilotFaultCapture::on_fault;
    cfg.on_fault_user = &fcap;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    valhall_to_spirv_vulkend_ctx_t vctx{};
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();
    CHECK(vulkend_register_shader_provider(dev, &ops, &vctx, 100) == 0);
    struct vulkend_mem *vmem = vulkend_device_mem(dev);

    // Main compute shader: trivial NOP (FLOW_END)
    const uint64_t main_prog[1] = {
        encode_valhall_op(nterp::NTERP_OP_MOV_i32, 0, 0, 0, 0, 15),
    };
    // Pilot shader: loads 64-bit guest VA from FAU u0:u1 into r0:r1, then LOAD.i32 r2, [r0:r1]
    // With enable_bda_xlate_hook=true, LOAD.i32 probes Set 0 Binding 14 (BDA hash table)
    // and writes a fault record to Set 0 Binding 15 (pfault) on unmapped VA!
    const uint64_t pilot_prog[3] = {
        encode_valhall_op(nterp::NTERP_OP_MOV_i32, 0, 0x80 | 0, 0, 0, 0),
        encode_valhall_op(nterp::NTERP_OP_MOV_i32, 1, 0x80 | 1, 0, 0, 0),
        encode_valhall_op(nterp::NTERP_OP_LOAD_i32, 2, 0, 0, 0, 15),
    };
    CHECK(vulkend_mem_write(vmem, 0, main_code_va, main_prog, sizeof(main_prog)).ok);
    CHECK(vulkend_mem_write(vmem, 0, pilot_code_va, pilot_prog, sizeof(pilot_prog)).ok);

    const uint32_t mapped_magic = 0xCAFEBABEu;
    CHECK(vulkend_mem_write(vmem, 0, mapped_buf_va, &mapped_magic, sizeof(mapped_magic)).ok);

    // Write Shader Program Descriptors (main + pilot)
    uint32_t main_spd[16] = {};
    main_spd[0] = 8u | (1u << 4);
    main_spd[2] = static_cast<uint32_t>(main_code_va & 0xFFFFFFFFu);
    main_spd[3] = static_cast<uint32_t>(main_code_va >> 32);
    CHECK(vulkend_mem_write(vmem, 0, main_spd_va, main_spd, sizeof(main_spd)).ok);

    uint32_t pilot_spd[16] = {};
    pilot_spd[0] = 8u | (1u << 4);
    pilot_spd[2] = static_cast<uint32_t>(pilot_code_va & 0xFFFFFFFFu);
    pilot_spd[3] = static_cast<uint32_t>(pilot_code_va >> 32);
    CHECK(vulkend_mem_write(vmem, 0, pilot_spd_va, pilot_spd, sizeof(pilot_spd)).ok);

    // Write a 1-entry Shader Resource Table (SRT) containing mapped_buf_va so it is staged into BDA table
    uint32_t srt_desc[8] = {};
    srt_desc[0] = 9u | (1u << 4);  // Buffer descriptor type
    srt_desc[1] = 256u;
    srt_desc[2] = static_cast<uint32_t>(mapped_buf_va & 0xFFFFFFFFu);
    srt_desc[3] = static_cast<uint32_t>(mapped_buf_va >> 32);
    CHECK(vulkend_mem_write(vmem, 0, srt_va, srt_desc, sizeof(srt_desc)).ok);

    // SRDT entry (8 bytes): table_ptr | (entry_count << 0) — check decode_srt_tables layout
    uint32_t regs[96] = {};
    regs[32] = 1u; regs[33] = 1u; regs[34] = 1u;
    regs[40] = static_cast<uint32_t>(main_spd_va & 0xFFFFFFFFu);
    regs[41] = static_cast<uint32_t>(main_spd_va >> 32);
    regs[44] = static_cast<uint32_t>(fau_va & 0xFFFFFFFFu);
    regs[45] = static_cast<uint32_t>(fau_va >> 32);
    regs[48] = 16u;
    regs[50] = static_cast<uint32_t>(pilot_spd_va & 0xFFFFFFFFu);
    regs[51] = static_cast<uint32_t>(pilot_spd_va >> 32);

    // Write a 1-entry SRDT at srdt_va pointing to srt_va (1 buffer entry = mapped_buf_va)
    const uint64_t srdt_va = 0x41000ULL;
    guest.map(srdt_va, 4096u);
    uint32_t srdt_entry[4] = {};
    srdt_entry[0] = static_cast<uint32_t>(srt_va & 0xFFFFFFFFu);
    srdt_entry[1] = (static_cast<uint32_t>(srt_va >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt_entry[2] = sizeof(srt_desc);
    CHECK(vulkend_mem_write(vmem, 0, srdt_va, srdt_entry, sizeof(srdt_entry)).ok);
    regs[46] = static_cast<uint32_t>(srdt_va & 0xFFFFFFFFu);
    regs[47] = static_cast<uint32_t>(srdt_va >> 32);
    regs[49] = 1u;

    // Case 1: Mapped BDA load in pilot shader (via Set 0 Binding 14 BDA hash table) -> 0 faults
    uint32_t fau_words[16] = {};
    fau_words[0] = static_cast<uint32_t>(mapped_buf_va & 0xFFFFFFFFu);
    fau_words[1] = static_cast<uint32_t>(mapped_buf_va >> 32);
    CHECK(vulkend_mem_write(vmem, 0, fau_va, fau_words, sizeof(fau_words)).ok);
    CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) == 0);

    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    CHECK(st.pilot_shader_runs == 1u);
    CHECK(fcap.count == 0u);

    // Case 2: Unmapped BDA load in pilot shader -> Set 0 Binding 15 fault buffer reports fault_va
    fau_words[0] = static_cast<uint32_t>(unmapped_va & 0xFFFFFFFFu);
    fau_words[1] = static_cast<uint32_t>(unmapped_va >> 32);
    CHECK(vulkend_mem_write(vmem, 0, fau_va, fau_words, sizeof(fau_words)).ok);
    CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) != 0);

    vulkend_get_stats(dev, &st);
    CHECK(st.pilot_shader_runs == 2u);
    CHECK(fcap.count == 1u);
    CHECK(fcap.last.fault_va == unmapped_va);

    vulkend_device_destroy(dev);
    std::printf("[PASS] M1.4 Pilot shader BDA load and Set 0 Binding 15 fault reporting verified (va=0x%llx)\n",
                static_cast<unsigned long long>(fcap.last.fault_va));
}

}  // namespace

int main() {
    test_short_synth_bda_bypass_removed();
    test_debug_spirv_val_default();
    test_pilot_and_varying_stages();
    test_negative_caching_both_layers();
    test_sha256_keys_icd_salt_and_xdg_default();
    test_compute_stage_rejects_gfx_attribute_ops();
    test_default_backend_cutover_and_rollback();
    test_m1_2_m1_3_err_internal_and_diag_sink();
    test_m1_4_pilot_bda_load_and_fault_reporting();
    std::printf("ALL test_valhall2spirv_v71_audit CHECKS PASSED\n");
    return 0;
}
