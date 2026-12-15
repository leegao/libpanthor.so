#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace panthor::fuzzer {

enum class GuestIcd : uint8_t {
    PanVK = 0,
    DdkR54p3 = 1,
};

enum class E2eVerdict : uint8_t {
    Match = 0,
    V2sBug = 1,             // Direct == Nterp != V2S
    IcdOrEmuBug = 2,        // Direct != Nterp == V2S
    TripleDiverge = 3,      // Direct != Nterp != V2S (all 3 differ)
    HostOrFuzzBug = 4,      // Direct(S0) != Direct(S1)
    DirectExecError = 5,
    GuestExecError = 6,
    Timeout = 7,
    Crash = 8,
};

const char *e2e_verdict_name(E2eVerdict v) noexcept;
const char *guest_icd_name(GuestIcd icd) noexcept;

struct SpvE2eConfig {
    std::string repo_root;
    std::string build_dir;
    std::string prebuilts_dir;
    std::string host_icd_json;  // Default: auto-detected Lavapipe JSON
    std::string scratch_dir;    // Directory for temporary harness outputs
    uint32_t timeout_ms = 8000;
    uint32_t buf_bytes = 256;
    uint32_t wg_x = 1;
    uint32_t wg_y = 1;
    uint32_t wg_z = 1;
    uint8_t pixel_tolerance = 0;  // For graphics RGBA8 comparison
    bool ubo_tex = false;         // Enable Set 0 Binding 0 UBO + Binding 1 sampler in graphics harness
};

struct SpvE2eResult {
    GuestIcd icd = GuestIcd::PanVK;
    E2eVerdict verdict = E2eVerdict::Match;
    int direct_rc = 0;
    int v2s_rc = 0;
    int nterp_rc = 0;
    int crash_signal = 0;
    bool nterp_replayed = false;
    size_t first_diff_offset = 0;
    uint8_t direct_byte = 0;
    uint8_t v2s_byte = 0;
    uint8_t nterp_byte = 0;
    std::string detail;
    std::string tap_dir;  // Isolated per-case PANTHOR_FUZZ_TAP_DIR (populated on failure)
};

/**
 * Three-way End-to-End SPIR-V Differential Oracle (Milestone F3.2).
 *
 * Compares:
 *   (1) Direct Host Vulkan (Lavapipe or HW ICD)
 *   (2) Guest ICD (PanVK or Arm DDK r54p3) -> panthor_emu/kbase_emu -> valhall2spirv
 *   (3) On divergence, automatically replays on PANTHOR_EXEC_BACKEND=nterp to
 *       isolate V2S_BUG vs ICD_OR_EMU_BUG vs TRIPLE_DIVERGE vs HOST_OR_FUZZ_BUG.
 */
class OracleSpvE2e {
public:
    explicit OracleSpvE2e(SpvE2eConfig cfg);

    /** Runs a 2-SSBO compute SPIR-V shader (with optional metamorphic reference S0). */
    SpvE2eResult run_compute(const std::string &spv_path,
                             GuestIcd icd,
                             const std::string &ref_spv_path = "") const;

    /** Runs a VS+FS graphics SPIR-V pair on the 64x64 RGBA8 offscreen harness. */
    SpvE2eResult run_graphics(const std::string &vs_spv_path,
                              const std::string &fs_spv_path,
                              GuestIcd icd) const;

    /** Auto-detects the host Lavapipe ICD JSON if not set. */
    static std::string detect_host_icd();

private:
    struct SubprocResult {
        int exit_code = -1;
        int signal_num = 0;
        bool timed_out = false;
        std::string stderr_tail;
    };

    SubprocResult run_harness(const std::string &binary_path,
                              const std::vector<std::string> &args,
                              const std::vector<std::pair<std::string, std::string>> &env_overrides,
                              const std::vector<std::string> &env_unset) const;

    void build_guest_env(GuestIcd icd,
                         const char *exec_backend,
                         std::vector<std::pair<std::string, std::string>> &overrides,
                         std::vector<std::string> &unset_keys) const;

    SpvE2eConfig cfg_;
};

}  // namespace panthor::fuzzer
