#include "fuzzer/corpus_db.h"
#include "fuzzer/oracle_runner.h"
#include "fuzzer/triage.h"
#include "fuzzer/worker_ipc.h"

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

using namespace panthor::fuzzer;
namespace fs = std::filesystem;

FuzzCase make_valid_iadd_case(uint64_t seed_id, uint32_t a, uint32_t b) {
    FuzzCase fc;
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneA_IsaSynth;
    fc.gpu_arch = 11;
    fc.stage = ShaderStage::Compute;
    fc.validate_spirv = true;
    fc.execute_lockstep = true;
    fc.initial_regs[0] = a;
    fc.initial_regs[1] = b;
    // IADD.u32 r2, r0, r1 with FLOW_END (flow=15)
    uint64_t iadd_end = 0x00a0c00000000000ULL | (15ULL << 59) | (2ULL << 40) | (1ULL << 8) | 0ULL;
    fc.valhall_words = {iadd_end};
    return fc;
}

void test_nvh2_roundtrip_and_v1_import(const std::string &scratch_dir) {
    std::string v1_path = std::string(PANTHOR_REPO_ROOT) +
                          "/src/nterp/tests/fixtures/valhall_corpus_v10_v12.bin";
    CorpusDb db;
    CHECK(db.import_nvh1(v1_path, SourceCompiler::Hardware));
    CHECK(db.size() == 57);

    // Importing again must deduplicate all 57 entries via SHA-256.
    CHECK(db.import_nvh1(v1_path, SourceCompiler::Hardware));
    CHECK(db.size() == 57);

    uint32_t specs = popcount_spec_bitmap(db.merged_spec_bitmap());
    CHECK(specs > 20);

    std::string v2_path = scratch_dir + "/test_roundtrip.nvh2";
    CHECK(db.save_nvh2(v2_path));

    CorpusDb reloaded;
    CHECK(reloaded.load_nvh2(v2_path));
    CHECK(reloaded.size() == 57);
    CHECK(reloaded.entries()[0].sha256 == db.entries()[0].sha256);
    CHECK(reloaded.entries()[0].valhall_bytes == db.entries()[0].valhall_bytes);
    CHECK(reloaded.entries()[0].spec_id_bitmap == db.entries()[0].spec_id_bitmap);
    CHECK(popcount_spec_bitmap(reloaded.merged_spec_bitmap()) == specs);
    std::printf("[PASS] test_nvh2_roundtrip_and_v1_import (entries=%zu, specs=%u)\n",
                reloaded.size(), specs);
}

void test_worker_pool_isolation_and_respawn(const std::string &scratch_dir) {
    WorkerPoolConfig cfg;
    cfg.num_workers = 2;
    cfg.case_timeout_ms = 500;
    cfg.init_vulkan = true;

    WorkerPool pool(cfg);
    std::string err;
    CHECK(pool.start(err));

    std::string triage_dir = scratch_dir + "/triage";
    TriageStore triage(triage_dir, "panthor_fuzzer");

    // 1. Valid lockstep shader succeeds cleanly on worker 0.
    FuzzCase valid1 = make_valid_iadd_case(1, 0x10, 0x25);
    OracleResult r1 = pool.run_on_worker(0, valid1);
    CHECK(r1.status == OracleStatus::Ok);
    CHECK(!r1.translated_spv.empty());
    CHECK(r1.coverage.spec_count() >= 1);
    CHECK(pool.respawn_count() == 0);

    // 2. Deliberate SIGSEGV is isolated to worker 0 and triggers respawn.
    FuzzCase crash_case = make_valid_iadd_case(2, 1, 2);
    crash_case.inject_fault = FaultInjection::Sigsegv;
    OracleResult r2 = pool.run_on_worker(0, crash_case);
    CHECK(r2.status == OracleStatus::WorkerCrash);
    CHECK(r2.signal_num == SIGSEGV);
    CHECK(pool.respawn_count() == 1);
    CHECK(triage.record(crash_case, r2));
    CHECK(triage.unique_buckets() == 1);

    // 3. Post-crash valid shader on the same worker 0 succeeds cleanly.
    FuzzCase valid2 = make_valid_iadd_case(3, 0x100, 0x200);
    OracleResult r3 = pool.run_on_worker(0, valid2);
    CHECK(r3.status == OracleStatus::Ok);
    CHECK(pool.respawn_count() == 1);

    // 4. Deliberate infinite loop hits watchdog timeout on worker 1 and respawns.
    FuzzCase hang_case = make_valid_iadd_case(4, 7, 8);
    hang_case.inject_fault = FaultInjection::InfiniteLoop;
    OracleResult r4 = pool.run_on_worker(1, hang_case);
    CHECK(r4.status == OracleStatus::WorkerTimeout);
    CHECK(pool.respawn_count() == 2);
    CHECK(triage.record(hang_case, r4));
    CHECK(triage.unique_buckets() == 2);

    // 5. Post-timeout valid shader on worker 1 succeeds cleanly.
    FuzzCase valid3 = make_valid_iadd_case(5, 0x55, 0xAA);
    OracleResult r5 = pool.run_on_worker(1, valid3);
    CHECK(r5.status == OracleStatus::Ok);
    CHECK(pool.respawn_count() == 2);

    // 6. Duplicate crash bucket deduplicates (no new bucket, hit_count increments).
    OracleResult r6 = pool.run_on_worker(0, crash_case);
    CHECK(r6.status == OracleStatus::WorkerCrash);
    CHECK(pool.respawn_count() == 3);
    CHECK(!triage.record(crash_case, r6));
    CHECK(triage.unique_buckets() == 2);

    // Verify triage bundle artifacts exist on disk.
    for (const auto &kv : triage.buckets()) {
        const std::string &bdir = kv.second.bundle_dir;
        CHECK(fs::exists(bdir + "/summary.json"));
        CHECK(fs::exists(bdir + "/guest_valhall.bin"));
        CHECK(fs::exists(bdir + "/initial_state.bin"));
        CHECK(fs::exists(bdir + "/diff_report.txt"));
        CHECK(fs::exists(bdir + "/repro.sh"));
    }

    pool.stop();
    std::printf("[PASS] test_worker_pool_isolation_and_respawn (respawns=%llu, buckets=%zu)\n",
                static_cast<unsigned long long>(pool.respawn_count()), triage.unique_buckets());
}

}  // namespace

int main() {
    std::string scratch = std::string(PANTHOR_FUZZER_TEST_SCRATCH) + "/fuzzer_isolation_test";
    std::error_code ec;
    fs::remove_all(scratch, ec);
    fs::create_directories(scratch, ec);

    test_nvh2_roundtrip_and_v1_import(scratch);
    test_worker_pool_isolation_and_respawn(scratch);

    fs::remove_all(scratch, ec);
    return 0;
}
