#include "fuzzer/coverage_map.h"
#include "fuzzer/isa_synthesizer.h"
#include "fuzzer/oracle_runner.h"
#include "fuzzer/oracle_spv_e2e.h"
#include "fuzzer/valhall_mutator.h"
#include "fuzzer/worker_ipc.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

int main() {
    using namespace panthor::fuzzer;

    std::mt19937_64 rng(20261215ULL);

    // 1. Lane A: Profiles A1..A5 (A1 & A2 live lockstep vs nterp; A3..A5 translate + spirv-val).
    WorkerPoolConfig wcfg;
    wcfg.num_workers = 2;
    wcfg.case_timeout_ms = 5000;
    wcfg.init_vulkan = true;
    WorkerPool pool(wcfg);
    std::string err;
    CHECK(pool.start(err));

    std::vector<FuzzCase> lane_a_cases;
    const IsaProfile profiles[5] = {
        IsaProfile::A1_IntAlu,
        IsaProfile::A2_FpFloat16,
        IsaProfile::A3_MemBdaAtomic,
        IsaProfile::A4_SubgroupRtGeom,
        IsaProfile::A5_GraphicsStage,
    };
    uint64_t sid = 0;
    for (IsaProfile prof : profiles) {
        for (int k = 0; k < 6; ++k) {
            lane_a_cases.push_back(synthesize_isa_case(prof, sid++, rng, 11u, true, true));
        }
    }

    CoverageMap lane_a_cov;
    uint32_t lane_a_ok = 0;
    uint32_t lane_a_bad = 0;
    pool.run_batch(lane_a_cases, [&](size_t, const FuzzCase &fc, const OracleResult &res) {
        lane_a_cov.merge(res.coverage);
        if (res.status == OracleStatus::Ok) {
            ++lane_a_ok;
        } else if (res.status != OracleStatus::TranslateExpectedReject) {
            std::fprintf(stderr, "Lane A unexpected sid=%llu status=%s detail=%s diff_r%u(nterp=0x%08x,v2s=0x%08x)\n",
                         static_cast<unsigned long long>(fc.seed_id),
                         oracle_status_name(res.status), res.detail.c_str(),
                         res.diff_reg, res.nterp_val, res.vulkend_val);
            for (size_t wi = 0; wi < fc.valhall_words.size(); ++wi) std::fprintf(stderr, "  w[%zu]=0x%016llx\n", wi, static_cast<unsigned long long>(fc.valhall_words[wi]));
            ++lane_a_bad;
        }
    });
    CHECK(lane_a_bad == 0);
    CHECK(lane_a_ok == lane_a_cases.size());
    CHECK(lane_a_cov.spec_count() >= 20u);
    CHECK(pool.respawn_count() == 0);
    std::printf("[PASS] Lane A Profiles A1-A5: %u/%zu ok, specs=%u/639, spv_ops=%u\n",
                lane_a_ok, lane_a_cases.size(), lane_a_cov.spec_count(), lane_a_cov.spv_op_count());

    // 2. Lane B: Structured + Bitflip mutator + CoverageQueue power-scheduling.
    CoverageQueue queue;
    for (size_t i = 0; i < 10 && i < lane_a_cases.size(); ++i) {
        queue.add_initial_seed(lane_a_cases[i]);
    }
    uint32_t mut_bad = 0;
    for (uint32_t i = 0; i < 30; ++i) {
        const size_t qidx = queue.select_seed(rng);
        FuzzCase base = queue.materialize_case(qidx, sid++, true);
        const MutateKind mk = (i < 20) ? MutateKind::Structured : MutateKind::Bitflip;
        if (mk == MutateKind::Structured) base.execute_lockstep = false;
        FuzzCase mut = mutate_valhall_case(base, mk, sid++, rng);
        OracleResult res = pool.run_on_worker(i % wcfg.num_workers, mut);
        queue.record_result(mut, res.coverage);
        if (res.status != OracleStatus::Ok &&
            res.status != OracleStatus::TranslateExpectedReject) {
            std::fprintf(stderr, "Lane B unexpected status=%s detail=%s\n",
                         oracle_status_name(res.status), res.detail.c_str());
            ++mut_bad;
        }
    }
    pool.stop();
    CHECK(mut_bad == 0);
    CHECK(pool.respawn_count() == 0);
    CHECK(queue.promotions() > 0);
    std::printf("[PASS] Lane B Mutator + CoverageQueue: 30 cases, 0 bad, promotions=%llu\n",
                static_cast<unsigned long long>(queue.promotions()));

    // 3. Lane C: Dual-ICD E2E check on sweep-200 sample compute_01.spvasm.
    const std::string repo_root = PANTHOR_REPO_ROOT;
    const std::string build_dir = PANTHOR_BUILD_DIR;
    const std::string scratch = std::string(PANTHOR_FUZZER_TEST_SCRATCH) + "/smoke_spv";
    std::filesystem::create_directories(scratch);
    const std::string spv_out = scratch + "/compute_01.spv";
    const std::string as_cmd =
        repo_root + "/third_party/prebuilts/spirv-tools/bin/spirv-as --target-env vulkan1.1 " +
        repo_root + "/tools/fuzzer/samples/compute_01.spvasm -o " + spv_out;
    CHECK(std::system(as_cmd.c_str()) == 0);

    SpvE2eConfig e2e_cfg;
    e2e_cfg.repo_root = repo_root;
    e2e_cfg.build_dir = build_dir;
    e2e_cfg.timeout_ms = 10000;
    OracleSpvE2e e2e(e2e_cfg);

    SpvE2eResult r_panvk = e2e.run_compute(spv_out, GuestIcd::PanVK);
    CHECK(r_panvk.verdict == E2eVerdict::Match);
    SpvE2eResult r_ddk = e2e.run_compute(spv_out, GuestIcd::DdkR54p3);
    CHECK(r_ddk.verdict == E2eVerdict::Match);
    std::printf("[PASS] Lane C Dual-ICD E2E (compute_01): PanVK=MATCH, DDK_r54p3=MATCH\n");

    return 0;
}
