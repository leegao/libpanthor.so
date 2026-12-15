/* SPDX-License-Identifier: MIT */
/*
 * Milestone F3 Exit Gate Self-Test (test_fuzzer_lane_c_e2e).
 *
 * Verifies:
 *   1. Clean 2-SSBO compute SPIR-V passes 3-way Direct == PanVK(V2S) == DDK(V2S).
 *   2. Opt-in VK_LAYER_PANTHOR_spv_tap captures raw .spv donors on vkCreateShaderModule.
 *   3. Injected V2S-only divergence is classified as V2S_BUG (Direct == Nterp != V2S).
 *   4. spirv-fuzz expands the seed to >500 SPIR-V words, and shrink_failure.py
 *      (spirv-reduce) shrinks it to <80 words while preserving V2S_BUG.
 */

#include "fuzzer/oracle_spv_e2e.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

using namespace panthor::fuzzer;

const char *kComputeSeedAsm = R"(; SPIR-V
; Version: 1.3
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %arr ArrayStride 4
               OpMemberDecorate %buf 0 Offset 0
               OpDecorate %buf Block
               OpDecorate %in_buf DescriptorSet 0
               OpDecorate %in_buf Binding 0
               OpDecorate %out_buf DescriptorSet 0
               OpDecorate %out_buf Binding 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %arr = OpTypeRuntimeArray %uint
        %buf = OpTypeStruct %arr
    %ptr_buf = OpTypePointer StorageBuffer %buf
     %ptr_u  = OpTypePointer StorageBuffer %uint
     %in_buf = OpVariable %ptr_buf StorageBuffer
    %out_buf = OpVariable %ptr_buf StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
       %k123 = OpConstant %uint 123
       %main = OpFunction %void None %fn
      %entry = OpLabel
      %p_in0 = OpAccessChain %ptr_u %in_buf %u0 %u0
      %p_in1 = OpAccessChain %ptr_u %in_buf %u0 %u1
        %v0  = OpLoad %uint %p_in0
        %v1  = OpLoad %uint %p_in1
       %sum  = OpIAdd %uint %v0 %v1
       %xor  = OpBitwiseXor %uint %sum %k123
      %p_out = OpAccessChain %ptr_u %out_buf %u0 %u0
               OpStore %p_out %xor
               OpReturn
               OpFunctionEnd
)";

int run_shell(const std::string &cmd) {
    int st = std::system(cmd.c_str());
    if (st == -1) return -1;
    if (WIFEXITED(st)) return WEXITSTATUS(st);
    return -1;
}

size_t file_size(const std::string &path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return 0;
    return static_cast<size_t>(st.st_size);
}

void write_text(const std::string &path, const std::string &content) {
    std::ofstream ofs(path, std::ios::trunc);
    CHECK(ofs.is_open());
    ofs << content;
}

size_t count_spv_files(const std::string &dir_path) {
    DIR *d = ::opendir(dir_path.c_str());
    if (!d) return 0;
    size_t count = 0;
    while (struct dirent *ent = ::readdir(d)) {
        std::string name = ent->d_name;
        if (name.size() > 4 && name.substr(name.size() - 4) == ".spv") {
            count++;
        }
    }
    ::closedir(d);
    return count;
}

}  // namespace

int main() {
    const std::string repo_root = PANTHOR_REPO_ROOT;
    const std::string build_dir = PANTHOR_BUILD_DIR;
    const std::string scratch = std::string(PANTHOR_FUZZER_TEST_SCRATCH) + "/lane_c_test_work";
    const std::string spv_bin_dir = repo_root + "/third_party/prebuilts/spirv-tools/bin";

    CHECK(run_shell("rm -rf \"" + scratch + "\" && mkdir -p \"" + scratch + "\"") == 0);

    const std::string seed_asm = scratch + "/seed.spvasm";
    const std::string seed_spv = scratch + "/seed.spv";
    write_text(seed_asm, kComputeSeedAsm);
    CHECK(run_shell("\"" + spv_bin_dir + "/spirv-as\" --target-env vulkan1.1 \"" + seed_asm +
                    "\" -o \"" + seed_spv + "\"") == 0);
    CHECK(run_shell("\"" + spv_bin_dir + "/spirv-val\" --target-env vulkan1.1 \"" + seed_spv +
                    "\"") == 0);

    SpvE2eConfig cfg;
    cfg.repo_root = repo_root;
    cfg.build_dir = build_dir;
    cfg.scratch_dir = scratch + "/e2e";
    cfg.timeout_ms = 10000;
    OracleSpvE2e oracle(cfg);

    // 1. Clean dual-ICD 3-way MATCH check (PanVK + Arm DDK r54p3).
    SpvE2eResult r_panvk = oracle.run_compute(seed_spv, GuestIcd::PanVK);
    if (r_panvk.verdict != E2eVerdict::Match) {
        std::fprintf(stderr, "PanVK clean compute failed: %s (%s)\n",
                     e2e_verdict_name(r_panvk.verdict), r_panvk.detail.c_str());
    }
    CHECK(r_panvk.verdict == E2eVerdict::Match);

    SpvE2eResult r_ddk = oracle.run_compute(seed_spv, GuestIcd::DdkR54p3);
    if (r_ddk.verdict != E2eVerdict::Match) {
        std::fprintf(stderr, "DDK r54p3 clean compute failed: %s (%s)\n",
                     e2e_verdict_name(r_ddk.verdict), r_ddk.detail.c_str());
    }
    CHECK(r_ddk.verdict == E2eVerdict::Match);
    std::printf("[PASS] Clean 2-SSBO compute 3-way MATCH on PanVK & Arm DDK r54p3\n");

    // 2. Verify VK_LAYER_PANTHOR_spv_tap captures raw .spv donors on vkCreateShaderModule.
    const std::string tap_dir = scratch + "/tap_out";
    const std::string host_icd = OracleSpvE2e::detect_host_icd();
    std::string tap_cmd =
        "VK_ICD_FILENAMES=\"" + host_icd + "\" "
        "VK_LAYER_PATH=\"" + build_dir + "/tools/fuzzer\" "
        "VK_INSTANCE_LAYERS=\"VK_LAYER_PANTHOR_spv_tap\" "
        "PANTHOR_FUZZ_TAP_DIR=\"" + tap_dir + "\" "
        "\"" + build_dir + "/tools/fuzzer/spv_compute_harness\" "
        "--spv=\"" + seed_spv + "\" --compile-only";
    CHECK(run_shell(tap_cmd) == 0);
    CHECK(count_spv_files(tap_dir + "/spv") >= 1);
    std::printf("[PASS] VK_LAYER_PANTHOR_spv_tap captured %zu SPIR-V donor(s)\n",
                count_spv_files(tap_dir + "/spv"));

    // 3. Inject V2S-only fault on OpBitwiseXor (opcode 198) -> verify V2S_BUG classification.
    ::setenv("PANTHOR_FUZZ_TEST_INJECT_V2S_OP", "198", 1);
    SpvE2eResult r_fault = oracle.run_compute(seed_spv, GuestIcd::PanVK);
    ::unsetenv("PANTHOR_FUZZ_TEST_INJECT_V2S_OP");
    if (r_fault.verdict != E2eVerdict::V2sBug || !r_fault.nterp_replayed) {
        std::fprintf(stderr, "Expected V2S_BUG with nterp replay, got %s (replayed=%d, %s)\n",
                     e2e_verdict_name(r_fault.verdict), r_fault.nterp_replayed ? 1 : 0,
                     r_fault.detail.c_str());
    }
    CHECK(r_fault.verdict == E2eVerdict::V2sBug);
    CHECK(r_fault.nterp_replayed);
    std::printf("[PASS] Injected V2S-only fault classified as V2S_BUG (Direct == Nterp != V2S)\n");

    // 4. Expand seed with spirv-fuzz to >500 words, then shrink with shrink_failure.py to <80 words.
    const std::string donors_txt = scratch + "/donors.txt";
    write_text(donors_txt, seed_spv + "\n");
    std::string bloated_spv = scratch + "/bloated.spv";
    std::string cur_in = seed_spv;
    for (int round = 0; round < 6; ++round) {
        std::string next_out = scratch + "/bloated_r" + std::to_string(round) + ".spv";
        std::string fuzz_cmd =
            "\"" + spv_bin_dir + "/spirv-fuzz\" --donors=\"" + donors_txt + "\" "
            "--seed=" + std::to_string(100 + round * 37) + " "
            "--shrinker-step-limit=0 \"" + cur_in + "\" -o \"" + next_out + "\" >/dev/null 2>&1";
        if (run_shell(fuzz_cmd) == 0 && file_size(next_out) > file_size(cur_in)) {
            cur_in = next_out;
        }
        if (file_size(cur_in) / 4 > 500) break;
    }
    size_t bloated_words = file_size(cur_in) / 4;
    std::printf("[INFO] spirv-fuzz expanded shader to %zu words\n", bloated_words);
    CHECK(bloated_words > 500);

    const std::string shrink_out = scratch + "/shrunk";
    std::string shrink_cmd =
        "python3 \"" + repo_root + "/tools/fuzzer/py/shrink_failure.py\" "
        "--spv=\"" + cur_in + "\" "
        "--out-dir=\"" + shrink_out + "\" "
        "--verdict=V2S_BUG --icd=panvk "
        "--fuzzer=\"" + build_dir + "/tools/fuzzer/panthor_fuzzer\" "
        "--extra-env=PANTHOR_FUZZ_TEST_INJECT_V2S_OP=198";
    CHECK(run_shell(shrink_cmd) == 0);

    size_t shrunk_words = file_size(shrink_out + "/reduced.spv") / 4;
    std::printf("[PASS] spirv-reduce shrunk %zu words -> %zu words (< 80 target)\n",
                bloated_words, shrunk_words);
    CHECK(shrunk_words > 0 && shrunk_words < 80);
    CHECK(file_size(shrink_out + "/reduced.spvasm") > 0);
    CHECK(file_size(shrink_out + "/repro.sh") > 0);

    std::printf("ALL test_fuzzer_lane_c_e2e CHECKS PASSED\n");
    return 0;
}
