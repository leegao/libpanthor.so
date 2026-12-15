#include "fuzzer/corpus_db.h"
#include "fuzzer/oracle_runner.h"
#include "fuzzer/triage.h"
#include "fuzzer/worker_ipc.h"

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

void test_tap_dir_ssbo_and_sidecar_ingest(const std::string &scratch_dir) {
    const std::string tap_dir = scratch_dir + "/tap_sidecars";
    fs::create_directories(tap_dir);

    const uint64_t iadd_end = 0x00a0c00000000000ULL | (15ULL << 59) | (2ULL << 40) | (1ULL << 8) | 0ULL;
    const uint64_t nop_end = 0x0000c00000000000ULL | (15ULL << 59);
    const std::string base = tap_dir + "/compute_a11_deadbeef";

    {
        std::ofstream os(base + ".bin", std::ios::binary);
        os.write(reinterpret_cast<const char *>(&iadd_end), 8);
    }
    {
        std::ofstream os(base + ".sec.bin", std::ios::binary);
        os.write(reinterpret_cast<const char *>(&nop_end), 8);
    }
    {
        std::ofstream os(base + ".spv", std::ios::binary);
        const uint32_t spv_magic = 0x07230203u;
        os.write(reinterpret_cast<const char *>(&spv_magic), 4);
    }
    {
        std::ofstream os(base + ".ssbo0.bin", std::ios::binary);
        uint32_t vals[4] = {11u, 22u, 33u, 44u};
        os.write(reinterpret_cast<const char *>(vals), sizeof(vals));
    }
    {
        std::ofstream mf(base + ".meta");
        mf << "stage=compute\n"
           << "gpu_arch=11\n"
           << "fau_hex=10000000,00000000\n"
           << "wg_size=4,2,1\n"
           << "wg_count=1,1,1\n"
           << "ssbo_va_0=0000000010000000\n";
    }

    CorpusDb db;
    CHECK(db.ingest_tap_dir(tap_dir, SourceCompiler::PanVK) == 1u);
    CHECK(db.size() == 1u);
    const CorpusEntry &e = db.entries()[0];
    CHECK(e.secondary_bytes.size() == 8u);
    CHECK(e.source_spirv_bytes.size() == 4u);
    CHECK(e.exec_snapshot.wg_size[0] == 4u && e.exec_snapshot.wg_size[1] == 2u);
    CHECK(e.exec_snapshot.ssbos.size() == 1u);
    CHECK(e.exec_snapshot.ssbos[0].guest_va == 0x10000000ULL);
    CHECK(e.exec_snapshot.ssbos[0].data.size() == 16u);

    const std::string v2_path = scratch_dir + "/tap_sidecars.nvh2";
    CHECK(db.save_nvh2(v2_path));
    CorpusDb reloaded;
    CHECK(reloaded.load_nvh2(v2_path));
    CHECK(reloaded.size() == 1u);
    CHECK(reloaded.entries()[0].exec_snapshot.ssbos.size() == 1u);
    CHECK(reloaded.entries()[0].secondary_bytes.size() == 8u);
    CHECK(reloaded.entries()[0].source_spirv_bytes.size() == 4u);
    std::printf("[PASS] test_tap_dir_ssbo_and_sidecar_ingest\n");
}

void test_triage_repro_spvasm_and_disk_cap(const std::string &scratch_dir) {
    const std::string fuzzer_bin = std::string(PANTHOR_FUZZER_TEST_SCRATCH) + "/panthor_fuzzer";
    const std::string triage_dir = scratch_dir + "/triage_v81";
    TriageStore triage(triage_dir, fuzzer_bin, /*max_disk_mb=*/16);

    // Run a valid shader to obtain a real translated SPIR-V module, then synthesize a
    // failure result carrying that SPIR-V + secondary shader words to verify bundle output.
    FuzzCase fc = make_valid_iadd_case(42, 0x10, 0x20);
    fc.secondary_words = {0x0000c00000000000ULL | (15ULL << 59)};
    OracleV2s v2s;
    OracleNterp nterp;
    OracleResult ok_res = v2s.run_case(fc, nterp);
    CHECK(!ok_res.translated_spv.empty());

    OracleResult fake_diff = ok_res;
    fake_diff.status = OracleStatus::DiffMismatch;
    fake_diff.diff_reg = 2u;
    fake_diff.nterp_val = 0x30u;
    fake_diff.vulkend_val = 0x31u;
    fake_diff.detail = "synthetic diff for triage test";
    CHECK(triage.record(fc, fake_diff));
    CHECK(triage.unique_buckets() == 1u);

    const std::string bdir = triage.buckets().begin()->second.bundle_dir;
    CHECK(fs::exists(bdir + "/translated.spv"));
    CHECK(fs::exists(bdir + "/translated.spvasm"));
    CHECK(fs::exists(bdir + "/secondary.bin"));
    CHECK(fs::exists(bdir + "/repro.sh"));

    // Verify repro.sh uses --state= (not broken --init-regs=) and executes cleanly.
    std::ifstream rfs(bdir + "/repro.sh");
    std::string rtxt((std::istreambuf_iterator<char>(rfs)), std::istreambuf_iterator<char>());
    CHECK(rtxt.find("--state=") != std::string::npos);
    CHECK(rtxt.find("--init-regs=") == std::string::npos);
    if (fs::exists(fuzzer_bin)) {
        const std::string cmd = "bash \"" + bdir + "/repro.sh\" >/dev/null 2>&1";
        CHECK(std::system(cmd.c_str()) == 0);
    }

    // Verify Lane C record_spv_e2e() writes a structured bundle.
    const std::string spv_src = bdir + "/translated.spv";
    CHECK(triage.record_spv_e2e(spv_src, "", "panvk", "DIFF", true, "synthetic lane C diff"));
    CHECK(triage.unique_buckets() == 2u);

    // Verify max_disk_mb = 1 enforces the 1 MiB cap cleanly when a bundle exceeds budget.
    TriageStore capped(scratch_dir + "/triage_capped", fuzzer_bin, /*max_disk_mb=*/1);
    OracleResult huge_diff = fake_diff;
    huge_diff.translated_spv.resize(300000u, 0x07230203u);  // ~1.2 MiB > 1 MiB cap
    (void)capped.record(fc, huge_diff);
    CHECK(capped.disk_cap_reached());
    CHECK(capped.bytes_written() == 0u);
    std::printf("[PASS] test_triage_repro_spvasm_and_disk_cap\n");
}

void test_worker_pool_parallel_dispatch() {
    WorkerPoolConfig cfg;
    cfg.num_workers = 2;
    cfg.case_timeout_ms = 300;
    cfg.init_vulkan = false;

    WorkerPool pool(cfg);
    std::string err;
    CHECK(pool.start(err));

    // Dispatch 2 infinite-loop cases concurrently across 2 workers.
    // Serial dispatch would take >= 600ms; concurrent poll() dispatch takes ~300ms.
    std::vector<FuzzCase> batch(2);
    for (int i = 0; i < 2; ++i) {
        batch[i] = make_valid_iadd_case(100 + i, 1, 2);
        batch[i].execute_lockstep = false;
        batch[i].inject_fault = FaultInjection::InfiniteLoop;
    }
    uint32_t timeouts = 0;
    auto t0 = std::chrono::steady_clock::now();
    pool.run_batch(batch, [&](size_t, const FuzzCase &, const OracleResult &res) {
        if (res.status == OracleStatus::WorkerTimeout) ++timeouts;
    });
    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    pool.stop();

    CHECK(timeouts == 2u);
    CHECK(elapsed_ms < 550);
    std::printf("[PASS] test_worker_pool_parallel_dispatch (2x300ms timeouts in %lldms)\n",
                static_cast<long long>(elapsed_ms));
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

    // Valid lockstep shader succeeds cleanly on worker 0.
    FuzzCase valid1 = make_valid_iadd_case(1, 0x10, 0x25);
    OracleResult r1 = pool.run_on_worker(0, valid1);
    CHECK(r1.status == OracleStatus::Ok);
    CHECK(!r1.translated_spv.empty());
    CHECK(r1.coverage.spec_count() >= 1);
    CHECK(pool.respawn_count() == 0);

    // Deliberate SIGSEGV is isolated to worker 0 and triggers respawn.
    FuzzCase crash_case = make_valid_iadd_case(2, 1, 2);
    crash_case.inject_fault = FaultInjection::Sigsegv;
    OracleResult r2 = pool.run_on_worker(0, crash_case);
    CHECK(r2.status == OracleStatus::WorkerCrash);
    CHECK(r2.signal_num == SIGSEGV);
    CHECK(pool.respawn_count() == 1);
    CHECK(triage.record(crash_case, r2));
    CHECK(triage.unique_buckets() == 1);

    // Post-crash valid shader on the same worker 0 succeeds cleanly.
    FuzzCase valid2 = make_valid_iadd_case(3, 0x100, 0x200);
    OracleResult r3 = pool.run_on_worker(0, valid2);
    CHECK(r3.status == OracleStatus::Ok);
    CHECK(pool.respawn_count() == 1);

    // Deliberate infinite loop hits watchdog timeout on worker 1 and respawns.
    FuzzCase hang_case = make_valid_iadd_case(4, 7, 8);
    hang_case.inject_fault = FaultInjection::InfiniteLoop;
    OracleResult r4 = pool.run_on_worker(1, hang_case);
    CHECK(r4.status == OracleStatus::WorkerTimeout);
    CHECK(pool.respawn_count() == 2);
    CHECK(triage.record(hang_case, r4));
    CHECK(triage.unique_buckets() == 2);

    // Post-timeout valid shader on worker 1 succeeds cleanly.
    FuzzCase valid3 = make_valid_iadd_case(5, 0x55, 0xAA);
    OracleResult r5 = pool.run_on_worker(1, valid3);
    CHECK(r5.status == OracleStatus::Ok);
    CHECK(pool.respawn_count() == 2);

    // Duplicate crash bucket deduplicates (no new bucket, hit_count increments).
    OracleResult r6 = pool.run_on_worker(0, crash_case);
    CHECK(r6.status == OracleStatus::WorkerCrash);
    CHECK(pool.respawn_count() == 3);
    CHECK(!triage.record(crash_case, r6));
    CHECK(triage.unique_buckets() == 2);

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
    test_tap_dir_ssbo_and_sidecar_ingest(scratch);
    test_triage_repro_spvasm_and_disk_cap(scratch);
    test_worker_pool_parallel_dispatch();
    test_worker_pool_isolation_and_respawn(scratch);

    fs::remove_all(scratch, ec);
    return 0;
}
