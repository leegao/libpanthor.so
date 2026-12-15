#pragma once

#include "fuzzer/corpus_db.h"
#include "fuzzer/coverage_map.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace panthor::fuzzer {

enum class FuzzLane : uint8_t {
    LaneA_IsaSynth = 0,
    LaneB_CorpusMut = 1,
    LaneC_SpvDiff = 2,
};

enum class CompareMode : uint8_t {
    ExactBits = 0,
    FpExactNanCanon = 1,
    FpNanCanon1Ulp = 2,
};

enum class V2sExecPath : uint8_t {
    ProbeTest = 0,
    VulkendCompute = 1,
    VulkendGraphics = 2,
};

enum class FaultInjection : uint8_t {
    None = 0,
    Sigsegv = 1,
    InfiniteLoop = 2,
};

enum class OracleStatus : uint8_t {
    Ok = 0,
    TranslateExpectedReject = 1,
    TranslateInternalErr = 2,
    SpirvValFail = 3,
    ExecError = 4,
    DiffMismatch = 5,
    WorkerCrash = 6,
    WorkerTimeout = 7,
};

const char *oracle_status_name(OracleStatus s) noexcept;
const char *fuzz_lane_name(FuzzLane l) noexcept;
const char *shader_stage_name(ShaderStage st) noexcept;

/** Self-contained test case payload dispatched across the fork-server IPC ring. */
struct FuzzCase {
    uint64_t seed_id = 0;
    FuzzLane lane = FuzzLane::LaneA_IsaSynth;
    uint8_t gpu_arch = 11;
    ShaderStage stage = ShaderStage::Compute;
    CompareMode compare_mode = CompareMode::ExactBits;
    V2sExecPath exec_path = V2sExecPath::ProbeTest;
    bool execute_lockstep = true;
    bool validate_spirv = true;
    FaultInjection inject_fault = FaultInjection::None;
    std::array<uint32_t, 3> wg_size = {1u, 1u, 1u};
    std::array<uint32_t, 3> wg_count = {1u, 1u, 1u};
    bool enable_depth_attachment = false;
    std::vector<uint64_t> valhall_words;
    std::vector<uint64_t> secondary_words;
    std::vector<uint64_t> blend_words;
    std::array<uint32_t, 64> initial_regs{};
    std::vector<uint32_t> fau_words;
    std::vector<SsboSnapshot> ssbo_snapshots;
};

struct OracleResult {
    OracleStatus status = OracleStatus::Ok;
    int signal_num = 0;
    uint16_t failing_opcode = 0;
    uint32_t failing_pc = 0;
    uint32_t diff_reg = 0;
    uint32_t nterp_val = 0;
    uint32_t vulkend_val = 0;
    std::string detail;
    std::vector<uint32_t> translated_spv;
    CoverageMap coverage;
};

/** Golden CPU reference oracle backed directly by `libnterp`. */
class OracleNterp {
public:
    bool execute_probe(const FuzzCase &fc,
                       std::array<uint32_t, 64> &out_regs,
                       std::string &out_err) const;
};

/**
 * Persistent host Vulkan + `libvalhall2spirv` + `libvulkend` oracle.
 * Initializes Lavapipe / host Vulkan ICD once per worker process and reuses
 * staging buffers across thousands of cases, supporting ProbeTest,
 * VulkendReconciled compute (BDA/atomics/subgroups/SSBOs), and VulkendGraphics
 * (paired VS+FS+Blend lockstep).
 */
class OracleV2s {
public:
    OracleV2s();
    ~OracleV2s();
    OracleV2s(const OracleV2s &) = delete;
    OracleV2s &operator=(const OracleV2s &) = delete;

    bool init(std::string &out_err);
    void shutdown();

    /** Translates, optionally validates with `spirv-val`, and runs lockstep vs `nterp`. */
    OracleResult run_case(const FuzzCase &fc, const OracleNterp &nterp);

private:
    struct Impl;
    Impl *impl_ = nullptr;
};

}  // namespace panthor::fuzzer
