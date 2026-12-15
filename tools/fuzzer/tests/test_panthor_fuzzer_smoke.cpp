#include "fuzzer/coverage_map.h"
#include "fuzzer/isa_synthesizer.h"
#include "fuzzer/oracle_runner.h"
#include "fuzzer/oracle_spv_e2e.h"
#include "fuzzer/triage.h"
#include "fuzzer/valhall_mutator.h"
#include "fuzzer/worker_ipc.h"
#include "nterp/nterp.h"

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

    // 3. Lane C: Dual-ICD E2E check on sweep-200 sample compute_01.spvasm (when kernel emulators are built).
    const std::string repo_root = PANTHOR_REPO_ROOT;
    const std::string build_dir = PANTHOR_BUILD_DIR;
    const std::string panthor_so = build_dir + "/libpanthor_emu.so";
    const std::string kbase_so = build_dir + "/mali_kbase_ko/libmali_kbase_emu.so";
    const std::string spirv_as = repo_root + "/third_party/prebuilts/spirv-tools/spirv-as";
    if (std::filesystem::exists(panthor_so) && std::filesystem::exists(kbase_so) &&
        std::filesystem::exists(spirv_as)) {
        const std::string scratch = std::string(PANTHOR_FUZZER_TEST_SCRATCH) + "/smoke_spv";
        std::filesystem::create_directories(scratch);
        const std::string spv_out = scratch + "/compute_01.spv";
        const std::string as_cmd =
            spirv_as + " --target-env vulkan1.1 " +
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
    } else {
        std::printf("[SKIP] Lane C Dual-ICD E2E (standalone fuzzer build without kernel emulators/prebuilts)\n");
    }

    // 4. Phase 1.1: A3 BDA guard-page fault differential check (0x0000DEAD0000ULL).
    {
        auto encode_op = [](nterp::NterpOpcode op, uint8_t dst, uint8_t s0, uint8_t s1,
                            uint32_t imm32, uint8_t flow) -> uint64_t {
            const nterp::NterpOpMeta &m = nterp::kNterpOpMeta[op];
            uint64_t raw = (m.value | m.reserved_one) & ~m.reserved_zero;
            for (uint8_t r = 0; r < m.restrict_count; ++r) {
                const auto &rr = nterp::kNterpRestrictRules[m.restrict_start + r];
                uint32_t legal = static_cast<uint32_t>(__builtin_ctzll(rr.allowed_mask));
                uint64_t fmask = (1ULL << rr.width) - 1ULL;
                raw = (raw & ~(fmask << rr.pos)) | ((static_cast<uint64_t>(legal) & fmask) << rr.pos);
            }
            uint8_t dpos = (m.dst_w > 0 && m.dst_pos < 64u) ? m.dst_pos : 40u;
            uint8_t dw = (m.dst_w > 0 && m.dst_pos < 64u) ? m.dst_w : 6u;
            uint64_t dmask = (1ULL << dw) - 1ULL;
            raw = (raw & ~(dmask << dpos)) | ((static_cast<uint64_t>(dst) & dmask) << dpos);
            if (m.num_srcs >= 1u && m.src_pos[0] < 64u) {
                raw = (raw & ~(0xFFULL << m.src_pos[0])) | (static_cast<uint64_t>(s0) << m.src_pos[0]);
            }
            if (m.num_srcs >= 2u && m.src_pos[1] < 64u) {
                raw = (raw & ~(0xFFULL << m.src_pos[1])) | (static_cast<uint64_t>(s1) << m.src_pos[1]);
            }
            if (m.imm_w > 0 && m.imm_pos < 64u) {
                uint64_t mask = (m.imm_w == 64u) ? ~0ULL : ((1ULL << m.imm_w) - 1ULL);
                raw = (raw & ~(mask << m.imm_pos)) | ((static_cast<uint64_t>(imm32) & mask) << m.imm_pos);
            }
            if (m.flow_pos < 64u) {
                raw = (raw & ~(0xFULL << m.flow_pos)) | ((static_cast<uint64_t>(flow) & 0xFULL) << m.flow_pos);
            }
            return ((raw & ~m.mask) | m.value | m.reserved_one) & ~m.reserved_zero;
        };

        FuzzCase fault_fc{};
        fault_fc.seed_id = 9001ULL;
        fault_fc.lane = FuzzLane::LaneA_IsaSynth;
        fault_fc.gpu_arch = 11u;
        fault_fc.stage = ShaderStage::Compute;
        fault_fc.exec_path = V2sExecPath::VulkendCompute;
        fault_fc.execute_lockstep = true;
        fault_fc.validate_spirv = true;
        fault_fc.wg_size = {1u, 1u, 1u};
        fault_fc.wg_count = {1u, 1u, 1u};
        // FAU u0:u1 = unmapped guard-page VA 0x0000DEAD0000ULL.
        fault_fc.fau_words = {0xDEAD0000u, 0x00000000u, 0x00040000u, 0x00000000u};
        fault_fc.valhall_words = {
            encode_op(nterp::NTERP_OP_MOV_i32, 4, 0x80u | 0u, 0, 0, 0),
            encode_op(nterp::NTERP_OP_MOV_i32, 5, 0x80u | 1u, 0, 0, 0),
            encode_op(nterp::NTERP_OP_LOAD_i32, 10, 4, 0, 0, 0),
            encode_op(nterp::NTERP_OP_MOV_i32, 6, 0x80u | 2u, 0, 0, 0),
            encode_op(nterp::NTERP_OP_MOV_i32, 7, 0x80u | 3u, 0, 0, 0),
            encode_op(nterp::NTERP_OP_STORE_i32, 10, 6, 0, 0, 15),
        };

        OracleNterp nterp_oracle;
        OracleV2s v2s_oracle;
        std::string oerr;
        CHECK(v2s_oracle.init(oerr));
        OracleResult fres = v2s_oracle.run_case(fault_fc, nterp_oracle);
        if (fres.status != OracleStatus::Ok ||
            fres.detail.find("BDA fault matched") == std::string::npos ||
            fres.detail.find("access=1") == std::string::npos ||
            fres.detail.find("0x0000dead0000") == std::string::npos) {
            std::fprintf(stderr, "Guard-page BDA READ fault diff check failed: status=%s detail=%s\n",
                         oracle_status_name(fres.status), fres.detail.c_str());
            return 1;
        }
        std::printf("[PASS] A3 BDA guard-page READ fault differential check: %s\n", fres.detail.c_str());

        // Also verify unmapped STORE raises matching WRITE fault (access=2) on both backends.
        FuzzCase wfault_fc = fault_fc;
        wfault_fc.seed_id = 9002ULL;
        wfault_fc.valhall_words = {
            encode_op(nterp::NTERP_OP_MOV_i32, 4, 0x80u | 0u, 0, 0, 0),
            encode_op(nterp::NTERP_OP_MOV_i32, 5, 0x80u | 1u, 0, 0, 0),
            encode_op(nterp::NTERP_OP_MOV_i32, 10, 0x80u | 2u, 0, 0, 0),
            encode_op(nterp::NTERP_OP_STORE_i32, 10, 4, 0, 0, 15),
        };
        OracleResult wfres = v2s_oracle.run_case(wfault_fc, nterp_oracle);
        if (wfres.status != OracleStatus::Ok ||
            wfres.detail.find("BDA fault matched") == std::string::npos ||
            wfres.detail.find("access=2") == std::string::npos ||
            wfres.detail.find("0x0000dead0000") == std::string::npos) {
            std::fprintf(stderr, "Guard-page BDA WRITE fault diff check failed: status=%s detail=%s\n",
                         oracle_status_name(wfres.status), wfres.detail.c_str());
            return 1;
        }
        std::printf("[PASS] A3 BDA guard-page WRITE fault differential check: %s\n", wfres.detail.c_str());

        // Verify A3 4x2x1 multi-thread workgroup synthesis & deterministic BARRIER lockstep.
        FuzzCase a3_mt = synthesize_isa_case(IsaProfile::A3_MemBdaAtomic, 42u, rng, 11u, true, true);
        CHECK(a3_mt.wg_size[0] == 4u && a3_mt.wg_size[1] == 2u && a3_mt.wg_size[2] == 1u);
        OracleResult mtres = v2s_oracle.run_case(a3_mt, nterp_oracle);
        CHECK(mtres.status == OracleStatus::Ok);
        std::printf("[PASS] A3 4x2x1 multi-thread BARRIER lockstep: %s\n", oracle_status_name(mtres.status));

        // 5. Phase 1.2: A5 paired VS + FS + real BLEND ALU + real ZS_EMIT D32F verification.
        for (uint64_t variant = 0; variant < 3u; ++variant) {
            FuzzCase gfx_fc = synthesize_isa_case(IsaProfile::A5_GraphicsStage,
                                                  variant * 3u, rng, 11u, true, true);
            CHECK(gfx_fc.exec_path == V2sExecPath::VulkendGraphics);
            if (variant == 1u) CHECK(gfx_fc.blend_words.size() >= 2u);
            if (variant == 2u) CHECK(gfx_fc.enable_depth_attachment);
            OracleResult gres = v2s_oracle.run_case(gfx_fc, nterp_oracle);
            if (gres.status != OracleStatus::Ok ||
                gres.detail.find("modified_pixels=256") == std::string::npos ||
                (variant == 1u && gres.detail.find("blend=1") == std::string::npos) ||
                (variant == 2u && gres.detail.find("modified_depth_pixels=256") == std::string::npos)) {
                std::fprintf(stderr, "A5 graphics lockstep variant %llu failed: status=%s detail=%s\n",
                             static_cast<unsigned long long>(variant),
                             oracle_status_name(gres.status), gres.detail.c_str());
                return 1;
            }
            std::printf("[PASS] A5 graphics lockstep variant %llu: %s\n",
                        static_cast<unsigned long long>(variant), gres.detail.c_str());
        }
    }

    // 6. Phase 3.1: Lane C normalized failure-signature bucketing.
    {
        TriageStore ts("", "panthor_fuzzer", 64);
        CHECK(ts.record_spv_e2e("a.spv", "fs.spv", "panvk", "V2S_BUG", true,
                                "V2S_BUG (Direct == Nterp != V2S): panvk pixel[0].R (byte[0]): direct=0x11 v2s=0x22 nterp=0x11"));
        // Same failure class with different hex bytes/offsets must deduplicate into bucket 1.
        CHECK(!ts.record_spv_e2e("b.spv", "fs.spv", "panvk", "V2S_BUG", true,
                                 "V2S_BUG (Direct == Nterp != V2S): panvk pixel[42].R (byte[168]): direct=0xaa v2s=0xbb nterp=0xaa"));
        // Different channel / failure class must open a distinct bucket.
        CHECK(ts.record_spv_e2e("c.spv", "fs.spv", "panvk", "V2S_BUG", true,
                                "V2S_BUG (Direct == Nterp != V2S): panvk pixel[0].G (byte[1]): direct=0x11 v2s=0x22 nterp=0x11"));
        CHECK(ts.unique_buckets() == 2u);
        std::printf("[PASS] Lane C normalized triage bucketing: 3 failures -> %zu unique buckets\n",
                    ts.unique_buckets());
    }

    // 7. Phase 3.2: CoverageQueue SanCov edge rarity weighting.
    {
        CoverageQueue q;
        FuzzCase c_common{}, c_rare{};
        c_common.gpu_arch = 11u;
        c_rare.gpu_arch = 11u;
        CoverageMap cov_common{}, cov_rare{};
        cov_common.edge_bits[0] = 0x01u;
        cov_rare.edge_bits[10] = 0x01u;
        CHECK(q.record_result(c_common, cov_common));
        // Flood the common edge so its global frequency is high.
        for (int k = 0; k < 50; ++k) {
            q.record_result(c_common, cov_common);
        }
        CHECK(q.record_result(c_rare, cov_rare));
        std::mt19937_64 rrng(42);
        size_t rare_picks = 0;
        for (int k = 0; k < 40; ++k) {
            if (q.select_seed(rrng) == 1u) ++rare_picks;
        }
        CHECK(rare_picks > 15u);
        std::printf("[PASS] CoverageQueue SanCov edge rarity scheduling: rare_picks=%zu/40\n",
                    rare_picks);
    }

    // 8. v83: CorpusDb upgrade-on-collision prefers entries with SSBO snapshots.
    {
        CorpusDb mdb;
        CorpusEntry bare{};
        bare.gpu_arch = 11u;
        bare.stage = ShaderStage::Compute;
        bare.compiler = SourceCompiler::Synth;
        bare.valhall_bytes = {0xC0, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x91, 0x78};
        CHECK(mdb.add(bare));
        CHECK(mdb.entries()[0].exec_snapshot.ssbos.empty());

        CorpusEntry rich = bare;
        rich.compiler = SourceCompiler::PanVK;
        SsboSnapshot snap{};
        snap.guest_va = 0x100000ULL;
        snap.data = {1, 2, 3, 4};
        rich.exec_snapshot.ssbos.push_back(snap);
        CHECK(!mdb.add(rich));  // Deduplicated, upgraded in place
        CHECK(mdb.size() == 1u);
        CHECK(mdb.entries()[0].exec_snapshot.ssbos.size() == 1u);
        CHECK(mdb.entries()[0].compiler == SourceCompiler::PanVK);
        std::printf("[PASS] CorpusDb upgrade-on-collision prefers richer SSBO snapshot entry\n");
    }

    
    // Checkpoint v84 regression: FADD_RSCALE.f32 (src0 + src2, src1=0xd0, scale=src3),
    // FABS.v2f16 / FNEG.v2f16 sNaN preservation, FMA.v2f16 fused rounding, FRSQ.f32 accuracy.
    {
        OracleNterp nterp_v84;
        OracleV2s v2s_v84;
        std::string init_err;
        if (v2s_v84.init(init_err)) {
            auto run_exact = [&](const char *label, uint8_t arch, uint64_t word,
                                 const std::array<uint32_t, 64> &init_r,
                                 const std::vector<uint32_t> &fau,
                                 uint32_t check_reg, uint32_t want_val) {
                FuzzCase fc{};
                fc.seed_id = 84000u;
                fc.lane = FuzzLane::LaneA_IsaSynth;
                fc.gpu_arch = arch;
                fc.stage = ShaderStage::Compute;
                fc.compare_mode = CompareMode::ExactBits;
                fc.validate_spirv = true;
                fc.execute_lockstep = true;
                fc.valhall_words = {word | (15ULL << 59)};
                fc.initial_regs = init_r;
                fc.fau_words = fau;
                OracleResult r = v2s_v84.run_case(fc, nterp_v84);
                if (r.status != OracleStatus::Ok) {
                    std::fprintf(stderr, "FAIL v84 %s: status=%d reg=r%u nterp=0x%08x vk=0x%08x (%s)\n",
                                 label, static_cast<int>(r.status), r.diff_reg,
                                 r.nterp_val, r.vulkend_val, r.detail.c_str());
                    std::exit(1);
                }
                std::array<uint32_t, 64> out_r{};
                std::string nerr;
                if (!nterp_v84.execute_probe(fc, out_r, nerr) || out_r[check_reg] != want_val) {
                    std::fprintf(stderr, "FAIL v84 %s value: r%u=0x%08x want=0x%08x\n",
                                 label, check_reg, out_r[check_reg], want_val);
                    std::exit(1);
                }
            };

            // (a) FADD_RSCALE.f32 r0, r0, 0xd0 (+1.0f), r1, r2 (scale=-2): (1.5 + 0.5) * 2^-2 = 0.5f (0x3f000000)
            std::array<uint32_t, 64> r_rscale{};
            r_rscale[0] = 0x3fc00000u; // 1.5f
            r_rscale[1] = 0x3f000000u; // 0.5f
            r_rscale[2] = 0xfffffffeu; // -2
            const uint64_t w_fadd_rscale =
                0x0160c0000000d000ULL | (2ULL << 24) | (1ULL << 16) | 0ULL;
            run_exact("FADD_RSCALE.f32", 11u, w_fadd_rscale, r_rscale, {}, 0u, 0x3f000000u);

            // (b) FMA.v2f16 fused rounding: a=0x30bd, b=0x4835, c=0xbc00 -> 0x33de (not unfused 0x33e0)
            std::array<uint32_t, 64> r_fma{};
            r_fma[0] = 0x30bd30bdu;
            r_fma[1] = 0x48354835u;
            r_fma[2] = 0xbc00bc00u;
            // FMA.v2f16 r0, r0, r1, r2 (op=0xb3, dst=r0, dw=3)
            const uint64_t w_fma_v2f16 =
                0x00b3c00000020100ULL;
            run_exact("FMA.v2f16_fused", 11u, w_fma_v2f16, r_fma, {}, 0u, 0x33de33deu);

            // (c) FRSQ.f32 r0, r6 (0x703cf6eb) -> 0x2714fbeb (exact 1.0f/sqrtf)
            std::array<uint32_t, 64> r_frsq{};
            r_frsq[6] = 0x703cf6ebu;
            const uint64_t w_frsq = 0x009cc00000030006ULL;
            run_exact("FRSQ.f32_exact", 11u, w_frsq, r_frsq, {}, 0u, 0x2714fbebu);

            v2s_v84.shutdown();
            std::printf("[PASS] Checkpoint v84 lockstep regressions (FADD_RSCALE, FMA.v2f16, FRSQ.f32)\n");
        }
    }
return 0;
}
