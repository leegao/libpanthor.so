#include "fuzzer/oracle_runner.h"

#include "nterp/nterp_vulkend_adapter.h"
#include "nterp/nterp_warp.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"

#include <cstring>

namespace panthor::fuzzer {

const char *oracle_status_name(OracleStatus s) noexcept {
    switch (s) {
        case OracleStatus::Ok: return "OK";
        case OracleStatus::TranslateExpectedReject: return "TRANSLATE_EXPECTED_REJECT";
        case OracleStatus::TranslateInternalErr: return "TRANSLATE_INTERNAL_ERR";
        case OracleStatus::SpirvValFail: return "SPIRV_VAL_FAIL";
        case OracleStatus::ExecError: return "EXEC_ERROR";
        case OracleStatus::DiffMismatch: return "DIFF_MISMATCH";
        case OracleStatus::WorkerCrash: return "WORKER_CRASH";
        case OracleStatus::WorkerTimeout: return "WORKER_TIMEOUT";
    }
    return "UNKNOWN";
}

const char *fuzz_lane_name(FuzzLane l) noexcept {
    switch (l) {
        case FuzzLane::LaneA_IsaSynth: return "lane_a_isa";
        case FuzzLane::LaneB_CorpusMut: return "lane_b_corpus";
        case FuzzLane::LaneC_SpvDiff: return "lane_c_spv";
    }
    return "unknown";
}

const char *shader_stage_name(ShaderStage st) noexcept {
    switch (st) {
        case ShaderStage::Compute: return "compute";
        case ShaderStage::Vertex: return "vertex";
        case ShaderStage::Varying: return "varying";
        case ShaderStage::Fragment: return "fragment";
        case ShaderStage::Pilot: return "pilot";
        case ShaderStage::Blend: return "blend";
    }
    return "unknown";
}

bool OracleNterp::execute_probe(const FuzzCase &fc,
                                std::array<uint32_t, 64> &out_regs,
                                std::string &out_err) const {
    if (fc.valhall_words.empty()) {
        out_err = "empty valhall shader";
        return false;
    }

    nterp::NterpVulkendAdapter adapter{};
    nterp::NterpDecodedShader shader{};
    if (adapter.decode_shader(reinterpret_cast<const uint8_t *>(fc.valhall_words.data()),
                              fc.valhall_words.size() * sizeof(uint64_t),
                              fc.gpu_arch,
                              &shader) != 0) {
        out_err = "nterp decode_shader failed";
        return false;
    }

    nterp::NterpWarpState warp{};
    warp.init(fc.gpu_arch, 1u);
    warp.active_mask = 1u;
    for (uint32_t r = 0; r < 64u; ++r) {
        warp.gpr[0][r] = fc.initial_regs[r];
    }
    if (!fc.fau_words.empty()) {
        const size_t n = std::min<size_t>(fc.fau_words.size(), nterp::kNterpFauWords);
        std::memcpy(warp.fau_uniforms, fc.fau_words.data(), n * sizeof(uint32_t));
    }

    static thread_local struct vulkend_mem *tl_empty_mem = vulkend_mem_create(nullptr, nullptr);
    vulkend_dispatch_ctx_t dctx{};
    dctx.mem = tl_empty_mem;
    dctx.gpu_arch = fc.gpu_arch;
    dctx.code = reinterpret_cast<const uint8_t *>(fc.valhall_words.data());
    dctx.code_bytes = fc.valhall_words.size() * sizeof(uint64_t);
    dctx.fau_words = fc.fau_words.empty() ? nullptr : fc.fau_words.data();
    dctx.fau_word_count = static_cast<uint32_t>(fc.fau_words.size());

    if (adapter.execute_graphics_warp(&dctx, shader, warp, nullptr) != 0) {
        out_err = "nterp execute_warp failed";
        return false;
    }

    for (uint32_t r = 0; r < 64u; ++r) {
        out_regs[r] = warp.gpr[0][r];
    }
    return true;
}

}  // namespace panthor::fuzzer
