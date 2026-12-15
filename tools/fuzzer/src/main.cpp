#include "fuzzer/corpus_db.h"
#include "fuzzer/coverage_map.h"
#include "fuzzer/isa_synthesizer.h"
#include "fuzzer/oracle_runner.h"
#include "fuzzer/valhall_mutator.h"
#include "fuzzer/oracle_spv_e2e.h"
#include "fuzzer/triage.h"
#include "fuzzer/worker_ipc.h"

#include "nterp/nterp.h"
#include "nterp_decode_gen.h"
#include "nterp_isa_tables_gen.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace panthor::fuzzer;

bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    ifs.seekg(0, std::ios::end);
    std::streamoff sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0) {
        ifs.read(reinterpret_cast<char *>(out.data()), sz);
    }
    return ifs.good() || ifs.eof();
}

ShaderStage parse_stage(const std::string &s) {
    if (s == "vertex") return ShaderStage::Vertex;
    if (s == "varying") return ShaderStage::Varying;
    if (s == "fragment") return ShaderStage::Fragment;
    if (s == "pilot") return ShaderStage::Pilot;
    if (s == "blend") return ShaderStage::Blend;
    return ShaderStage::Compute;
}

void print_usage(const char *argv0) {
    std::fprintf(stderr,
                 "Usage: %s [options]\n"
                 "  --mode=isa|corpus|mutate|replay-single|convert-v1|corpus-info|ingest-tap|fill-specs|spv-e2e\n"
                 "  --profile=a1|a2|a3|a4|a5|all  ISA profile for --mode=isa (default: all)\n"
                 "  --mutate-kind=structured|bitflip|mixed  Mutation strategy for --mode=mutate (default: structured)\n"
                 "  --guided             Enable coverage-guided power-scheduled queue in --mode=mutate\n"
                 "  --workers=N          Worker processes (default: 1)\n"
                 "  --timeout-ms=MS      Per-case watchdog timeout in ms (default: 2000; 8000 for spv-e2e)\n"
                 "  --cases=N            Number of ISA cases to run (default: 50)\n"
                 "  --seed=N             PRNG seed (default: 1337)\n"
                 "  --arch=N             Valhall GPU arch 9..14 (default: 11)\n"
                 "  --corpus=PATH        NVHC v1 or v2 corpus file\n"
                 "  --out=PATH           Output NVHC v2 path (for convert-v1/ingest-tap/fill-specs)\n"
                 "  --out-dir=DIR        Triage reproducer directory (default: fuzzer_out)\n"
                 "  --max-disk-mb=N      Max triage bundle storage in MiB (default: 512)\n"
                 "  --json-report=PATH   Optional JSON summary output path\n"
                 "  --input=PATH         Raw Valhall binary (for --mode=replay-single)\n"
                 "  --state=PATH         Initial 64xu32 register binary (for --mode=replay-single)\n"
                 "  --secondary=PATH     Optional secondary Valhall binary (FS for paired graphics replay)\n"
                 "  --spv=PATH           Compute or Vertex SPIR-V path (for --mode=spv-e2e)\n"
                 "  --fs=PATH            Fragment SPIR-V path (for graphics --mode=spv-e2e)\n"
                 "  --ref-spv=PATH       Optional metamorphic reference S0 SPIR-V (for --mode=spv-e2e)\n"
                 "  --icd=panvk|ddk|both Guest ICD for --mode=spv-e2e (default: both)\n"
                 "  --stage=STAGE        Shader stage: compute|vertex|fragment|graphics (default: compute)\n"
                 "  --no-validate        Skip spirv-val validation\n"
                 "  --no-exec            Skip Lavapipe lockstep execution\n",
                 argv0);
}

bool load_any_corpus(const std::string &path, CorpusDb &db) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    char magic[4] = {};
    uint32_t ver = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char *>(&ver), 4);
    ifs.close();
    if (std::memcmp(magic, "NVH2", 4) == 0 && ver == 2) return db.load_nvh2(path);
    if (std::memcmp(magic, "NVHC", 4) == 0 && ver == 1)
        return db.import_nvh1(path, SourceCompiler::Hardware);
    return false;
}

FuzzCase corpus_entry_to_case(const CorpusEntry &entry, uint64_t seed_id,
                              bool validate_spirv, bool execute_lockstep) {
    FuzzCase fc{};
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneB_CorpusMut;
    fc.gpu_arch = entry.gpu_arch;
    fc.stage = entry.stage;
    fc.validate_spirv = validate_spirv;
    fc.valhall_words.resize(entry.valhall_bytes.size() / 8u);
    std::memcpy(fc.valhall_words.data(), entry.valhall_bytes.data(), entry.valhall_bytes.size());
    if (!entry.secondary_bytes.empty() && (entry.secondary_bytes.size() % 8u) == 0u) {
        fc.secondary_words.resize(entry.secondary_bytes.size() / 8u);
        std::memcpy(fc.secondary_words.data(), entry.secondary_bytes.data(),
                    entry.secondary_bytes.size());
    }
    fc.fau_words = entry.exec_snapshot.fau_words;
    fc.wg_size = {entry.exec_snapshot.wg_size[0], entry.exec_snapshot.wg_size[1], entry.exec_snapshot.wg_size[2]};
    fc.wg_count = {entry.exec_snapshot.wg_count[0], entry.exec_snapshot.wg_count[1], entry.exec_snapshot.wg_count[2]};
    fc.ssbo_snapshots.reserve(entry.exec_snapshot.ssbos.size());
    for (const auto &sb : entry.exec_snapshot.ssbos) {
        SsboSnapshot snap;
        snap.guest_va = sb.guest_va;
        snap.data = sb.data;
        fc.ssbo_snapshots.push_back(std::move(snap));
    }
    if (execute_lockstep && !fc.ssbo_snapshots.empty() && entry.stage == ShaderStage::Compute) {
        fc.execute_lockstep = true;
        fc.exec_path = V2sExecPath::VulkendCompute;
    } else if (execute_lockstep && !fc.secondary_words.empty() &&
               entry.stage == ShaderStage::Vertex) {
        fc.execute_lockstep = true;
        fc.exec_path = V2sExecPath::VulkendGraphics;
    } else {
        fc.execute_lockstep = false;
        fc.exec_path = V2sExecPath::ProbeTest;
    }
    return fc;
}

}  // namespace

int main(int argc, char **argv) {
    std::string mode = "isa";
    uint32_t workers = 1;
    uint32_t timeout_ms = 0;
    uint32_t cases = 50;
    uint64_t seed = 1337;
    uint8_t gpu_arch = 11;
    uint64_t max_disk_mb = 512;
    std::string corpus_path;
    std::string tap_dir;
    std::string compiler_str = "panvk";
    std::string out_path;
    std::string out_dir = "fuzzer_out";
    std::string json_report_path;
    std::string input_path;
    std::string state_path;
    std::string secondary_path;
    std::string spv_path;
    std::string fs_spv_path;
    std::string ref_spv_path;
    std::string icd_str = "both";
    std::string stage_str = "compute";
    std::string repo_root = PANTHOR_REPO_ROOT;
    std::string build_dir = PANTHOR_BUILD_DIR;
    ShaderStage stage = ShaderStage::Compute;
    std::string profile_str = "all";
    std::string mutate_kind_str = "structured";
    bool guided = false;
    bool validate_spirv = true;
    bool execute_lockstep = true;
    bool ubo_tex = false;
    int pixel_tolerance_override = -1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto starts = [&](const char *prefix) {
            return arg.rfind(prefix, 0) == 0;
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (starts("--mode=")) {
            mode = arg.substr(7);
        } else if (starts("--workers=")) {
            workers = static_cast<uint32_t>(std::strtoul(arg.substr(10).c_str(), nullptr, 10));
        } else if (starts("--timeout-ms=")) {
            timeout_ms = static_cast<uint32_t>(std::strtoul(arg.substr(13).c_str(), nullptr, 10));
        } else if (starts("--cases=")) {
            cases = static_cast<uint32_t>(std::strtoul(arg.substr(8).c_str(), nullptr, 10));
        } else if (starts("--seed=")) {
            seed = std::strtoull(arg.substr(7).c_str(), nullptr, 10);
        } else if (starts("--arch=")) {
            gpu_arch = static_cast<uint8_t>(std::strtoul(arg.substr(7).c_str(), nullptr, 10));
        } else if (starts("--max-disk-mb=")) {
            max_disk_mb = std::strtoull(arg.substr(14).c_str(), nullptr, 10);
        } else if (starts("--tap-dir=")) {
            tap_dir = arg.substr(10);
        } else if (starts("--compiler=")) {
            compiler_str = arg.substr(11);
        } else if (starts("--corpus=")) {
            corpus_path = arg.substr(9);
        } else if (starts("--out=")) {
            out_path = arg.substr(6);
        } else if (starts("--out-dir=")) {
            out_dir = arg.substr(10);
        } else if (starts("--json-report=")) {
            json_report_path = arg.substr(14);
        } else if (starts("--input=")) {
            input_path = arg.substr(8);
        } else if (starts("--state=")) {
            state_path = arg.substr(8);
        } else if (starts("--secondary=")) {
            secondary_path = arg.substr(12);
        } else if (starts("--spv=")) {
            spv_path = arg.substr(6);
        } else if (starts("--fs=")) {
            fs_spv_path = arg.substr(5);
        } else if (starts("--ref-spv=")) {
            ref_spv_path = arg.substr(10);
        } else if (starts("--icd=")) {
            icd_str = arg.substr(6);
        } else if (starts("--repo-root=")) {
            repo_root = arg.substr(12);
        } else if (starts("--build-dir=")) {
            build_dir = arg.substr(12);
        } else if (starts("--stage=")) {
            stage_str = arg.substr(8);
            stage = parse_stage(stage_str);
        } else if (starts("--profile=")) {
            profile_str = arg.substr(10);
        } else if (starts("--mutate-kind=")) {
            mutate_kind_str = arg.substr(14);
        } else if (arg == "--guided") {
            guided = true;
        } else if (arg == "--no-validate") {
            validate_spirv = false;
        } else if (arg == "--no-exec") {
            execute_lockstep = false;
        } else if (arg == "--ubo-tex") {
            ubo_tex = true;
        } else if (starts("--pixel-tolerance=")) {
            pixel_tolerance_override = std::atoi(arg.substr(18).c_str());
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (mode == "spv-e2e") {
        if (spv_path.empty()) {
            std::fprintf(stderr, "--mode=spv-e2e requires --spv=<shader.spv>\n");
            return 2;
        }
        SpvE2eConfig cfg;
        cfg.repo_root = repo_root;
        cfg.build_dir = build_dir;
        cfg.timeout_ms = timeout_ms > 0 ? timeout_ms : 8000;
        cfg.ubo_tex = ubo_tex;
        if (pixel_tolerance_override >= 0) {
            cfg.pixel_tolerance = static_cast<uint8_t>(std::min(pixel_tolerance_override, 255));
        } else if (stage_str == "graphics" && ubo_tex) {
            // Allow 1-LSB UNORM8 rounding tolerance for textured graphics readback.
            cfg.pixel_tolerance = 1;
        }
        OracleSpvE2e oracle(cfg);
        TriageStore triage(out_dir, argv[0], max_disk_mb);

        std::vector<GuestIcd> icds;
        if (icd_str == "panvk") icds.push_back(GuestIcd::PanVK);
        else if (icd_str == "ddk" || icd_str == "ddk_r54p3") icds.push_back(GuestIcd::DdkR54p3);
        else {
            icds.push_back(GuestIcd::PanVK);
            icds.push_back(GuestIcd::DdkR54p3);
        }

        bool all_match = true;
        for (GuestIcd icd : icds) {
            SpvE2eResult res = (stage_str == "graphics" && !fs_spv_path.empty())
                                   ? oracle.run_graphics(spv_path, fs_spv_path, icd)
                                   : oracle.run_compute(spv_path, icd, ref_spv_path);
            std::printf("SPV_E2E icd=%s verdict=%s nterp_replayed=%d",
                        guest_icd_name(icd), e2e_verdict_name(res.verdict),
                        res.nterp_replayed ? 1 : 0);
            if (!res.detail.empty()) {
                std::printf(" detail=%s", res.detail.c_str());
            }
            if (res.verdict != E2eVerdict::Match) {
                all_match = false;
                if (triage.record_spv_e2e(
                        spv_path, fs_spv_path, guest_icd_name(icd),
                        e2e_verdict_name(res.verdict), res.nterp_replayed, res.detail, ubo_tex,
                        res.tap_dir)) {
                    std::printf(" triage_buckets=%zu", triage.unique_buckets());
                }
                if (!res.tap_dir.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(res.tap_dir, ec);
                }
            }
            std::printf("\n");
        }
        return all_match ? 0 : 1;
    }

    if (timeout_ms == 0) timeout_ms = 2000;

    if (mode == "merge") {
        if (corpus_path.empty() || out_path.empty()) {
            std::fprintf(stderr, "error: --mode=merge requires --corpus=a.nvh2,b.nvh2,... and --out=merged.nvh2\n");
            return 2;
        }
        CorpusDb db;
        size_t start = 0;
        size_t files_loaded = 0;
        while (start < corpus_path.size()) {
            size_t comma = corpus_path.find(',', start);
            std::string part = (comma == std::string::npos)
                                   ? corpus_path.substr(start)
                                   : corpus_path.substr(start, comma - start);
            if (!part.empty()) {
                if (!db.load_nvh2(part)) {
                    std::fprintf(stderr, "error: failed to load %s\n", part.c_str());
                    return 2;
                }
                ++files_loaded;
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        if (!db.save_nvh2(out_path)) {
            std::fprintf(stderr, "error: failed to save %s\n", out_path.c_str());
            return 2;
        }
        size_t with_ssbo = 0, with_sec = 0;
        for (const auto &e : db.entries()) {
            if (!e.exec_snapshot.ssbos.empty()) ++with_ssbo;
            if (!e.secondary_bytes.empty()) ++with_sec;
        }
        std::printf("Merged %zu files -> %zu unique shaders (%u/639 specs, with_ssbo=%zu, with_sec=%zu) into %s\n",
                    files_loaded, db.size(), popcount_spec_bitmap(db.merged_spec_bitmap()), with_ssbo, with_sec, out_path.c_str());
        return 0;
    }

    if (mode == "dump-spec-names") {
        for (uint32_t id = 0; id < nterp::kNterpTotalSpecs; ++id) {
            const auto &m = nterp::kNterpOpMeta[id];
            std::printf("%u\t%s%s%s\t%u\t%u\n", id, m.name,
                        (m.variant && m.variant[0]) ? "." : "",
                        (m.variant && m.variant[0]) ? m.variant : "",
                        static_cast<unsigned>(m.since), static_cast<unsigned>(m.until));
        }
        return 0;
    }

    if (mode == "dump-spec-dw") {
        if (corpus_path.empty()) {
            std::fprintf(stderr, "--mode=dump-spec-dw requires --corpus=<file.nvh2>\n");
            return 2;
        }
        CorpusDb db;
        if (!load_any_corpus(corpus_path, db)) {
            std::fprintf(stderr, "Failed to load corpus: %s\n", corpus_path.c_str());
            return 2;
        }
        // Accumulate exact per-instruction (spec_id, dw) counts using nterp_decode
        // and kNterpOpMeta[spec_id].dest_width_pos / dest_width_w.
        std::vector<std::array<uint64_t, 4>> counts(nterp::kNterpTotalSpecs, {0, 0, 0, 0});
        for (const auto &entry : db.entries()) {
            auto scan_bytes = [&](const std::vector<uint8_t> &bytes) {
                const size_t nwords = bytes.size() / 8u;
                for (size_t i = 0; i < nwords; ++i) {
                    uint64_t raw = 0;
                    std::memcpy(&raw, bytes.data() + i * 8u, 8u);
                    nterp::NterpInsn insn{};
                    if (nterp::nterp_decode(raw, entry.gpu_arch, &insn) == nterp::NTERP_FAULT_NONE &&
                        insn.opcode < nterp::kNterpTotalSpecs) {
                        const auto &meta = nterp::kNterpOpMeta[insn.opcode];
                        uint32_t dw = 0u;
                        if (meta.dest_width_w > 0u && meta.dest_width_pos < 64u) {
                            const uint32_t mask = (1u << meta.dest_width_w) - 1u;
                            dw = static_cast<uint32_t>((raw >> meta.dest_width_pos) & mask) & 3u;
                        }
                        counts[insn.opcode][dw]++;
                    }
                }
            };
            scan_bytes(entry.valhall_bytes);
            if (!entry.secondary_bytes.empty()) {
                scan_bytes(entry.secondary_bytes);
            }
        }
        for (uint32_t id = 0; id < nterp::kNterpTotalSpecs; ++id) {
            const auto &c = counts[id];
            if ((c[0] | c[1] | c[2] | c[3]) == 0u) continue;
            const auto &m = nterp::kNterpOpMeta[id];
            std::printf("%u\t%u\t%llu\t%llu\t%llu\t%llu\n",
                        id,
                        static_cast<unsigned>(m.dest_width_w),
                        static_cast<unsigned long long>(c[0]),
                        static_cast<unsigned long long>(c[1]),
                        static_cast<unsigned long long>(c[2]),
                        static_cast<unsigned long long>(c[3]));
        }
        return 0;
    }

    if (mode == "ingest-tap") {
        if (tap_dir.empty() || out_path.empty()) {
            std::fprintf(stderr, "--mode=ingest-tap requires --tap-dir=<dir> and --out=<out.nvh2>\n");
            return 2;
        }
        CorpusDb db;
        if (!corpus_path.empty()) {
            load_any_corpus(corpus_path, db);
        }
        SourceCompiler comp = SourceCompiler::PanVK;
        if (compiler_str == "ddk") comp = SourceCompiler::DdkR54p3;
        else if (compiler_str == "synth") comp = SourceCompiler::Synth;
        else if (compiler_str == "hw") comp = SourceCompiler::Hardware;
        size_t added = db.ingest_tap_dir(tap_dir, comp);
        if (!db.save_nvh2(out_path)) {
            std::fprintf(stderr, "Failed to write NVHC v2 corpus: %s\n", out_path.c_str());
            return 1;
        }
        std::printf("Ingested %zu new shaders from %s -> %s (total=%zu, unique_specs=%u/639)\n",
                    added, tap_dir.c_str(), out_path.c_str(), db.size(),
                    popcount_spec_bitmap(db.merged_spec_bitmap()));
        return 0;
    }

    if (mode == "fill-specs") {
        if (out_path.empty()) {
            std::fprintf(stderr, "--mode=fill-specs requires --out=<out.nvh2> (optional --corpus=<in.nvh2>)\n");
            return 2;
        }
        CorpusDb db;
        if (!corpus_path.empty()) {
            load_any_corpus(corpus_path, db);
        }
        uint32_t before = popcount_spec_bitmap(db.merged_spec_bitmap());
        size_t added = db.fill_missing_specs();
        uint32_t after = popcount_spec_bitmap(db.merged_spec_bitmap());
        if (!db.save_nvh2(out_path)) {
            std::fprintf(stderr, "Failed to write NVHC v2 corpus: %s\n", out_path.c_str());
            return 1;
        }
        std::printf("Filled %zu missing specs -> %s (total=%zu, unique_specs: %u -> %u/639)\n",
                    added, out_path.c_str(), db.size(), before, after);
        return 0;
    }

    if (mode == "convert-v1") {
        if (corpus_path.empty() || out_path.empty()) {
            std::fprintf(stderr, "--mode=convert-v1 requires --corpus=<v1.bin> and --out=<v2.nvh2>\n");
            return 2;
        }
        CorpusDb db;
        if (!db.import_nvh1(corpus_path, SourceCompiler::Hardware)) {
            std::fprintf(stderr, "Failed to import NVHC v1 corpus: %s\n", corpus_path.c_str());
            return 1;
        }
        if (!db.save_nvh2(out_path)) {
            std::fprintf(stderr, "Failed to write NVHC v2 corpus: %s\n", out_path.c_str());
            return 1;
        }
        auto merged = db.merged_spec_bitmap();
        std::printf("Converted %zu shaders from %s -> %s (unique Valhall specs: %u/639)\n",
                    db.size(), corpus_path.c_str(), out_path.c_str(),
                    popcount_spec_bitmap(merged));
        return 0;
    }

    if (mode == "corpus-info") {
        if (corpus_path.empty()) {
            std::fprintf(stderr, "--mode=corpus-info requires --corpus=<path>\n");
            return 2;
        }
        CorpusDb db;
        if (!load_any_corpus(corpus_path, db)) {
            std::fprintf(stderr, "Failed to load corpus: %s\n", corpus_path.c_str());
            return 1;
        }
        auto merged = db.merged_spec_bitmap();
        size_t with_ssbo = 0;
        for (const auto &e : db.entries()) {
            if (!e.exec_snapshot.ssbos.empty()) ++with_ssbo;
        }
        std::printf("Corpus: %s\nEntries: %zu (with_ssbo=%zu)\nUnique Valhall specs covered: %u/639\n",
                    corpus_path.c_str(), db.size(), with_ssbo, popcount_spec_bitmap(merged));
        return 0;
    }

    if (mode == "replay-single") {
        if (input_path.empty()) {
            std::fprintf(stderr, "--mode=replay-single requires --input=<guest_valhall.bin>\n");
            return 2;
        }
        std::vector<uint8_t> raw;
        if (!read_file_bytes(input_path, raw) || (raw.size() % 8) != 0 || raw.empty()) {
            std::fprintf(stderr, "Failed to read valid Valhall binary: %s\n", input_path.c_str());
            return 1;
        }
        FuzzCase fc;
        fc.seed_id = 0;
        fc.lane = FuzzLane::LaneB_CorpusMut;
        fc.gpu_arch = gpu_arch;
        fc.stage = stage;
        fc.validate_spirv = validate_spirv;
        fc.execute_lockstep = execute_lockstep;
        fc.valhall_words.resize(raw.size() / 8);
        std::memcpy(fc.valhall_words.data(), raw.data(), raw.size());
        if (!state_path.empty()) {
            std::vector<uint8_t> st;
            if (read_file_bytes(state_path, st) && st.size() >= fc.initial_regs.size() * 4) {
                std::memcpy(fc.initial_regs.data(), st.data(), fc.initial_regs.size() * 4);
            }
        }
        if (!secondary_path.empty()) {
            std::vector<uint8_t> sec_raw;
            if (!read_file_bytes(secondary_path, sec_raw) || (sec_raw.size() % 8) != 0 || sec_raw.empty()) {
                std::fprintf(stderr, "Failed to read valid secondary Valhall binary: %s\n",
                             secondary_path.c_str());
                return 1;
            }
            fc.secondary_words.resize(sec_raw.size() / 8);
            std::memcpy(fc.secondary_words.data(), sec_raw.data(), sec_raw.size());
            if (fc.stage == ShaderStage::Vertex && execute_lockstep) {
                fc.exec_path = V2sExecPath::VulkendGraphics;
            }
        }
        OracleV2s v2s;
        std::string err;
        if (execute_lockstep && !v2s.init(err)) {
            std::fprintf(stderr, "OracleV2s init failed: %s\n", err.c_str());
            return 1;
        }
        OracleNterp nterp;
        OracleResult res = v2s.run_case(fc, nterp);
        std::printf("Replay status: %s (spv_words=%zu, spec_bits=%u, structurizer_paths=%u)\n",
                    oracle_status_name(res.status), res.translated_spv.size(),
                    res.coverage.spec_count(), res.coverage.structurizer_path_count());
        if (!res.detail.empty()) {
            std::printf("Detail: %s\n", res.detail.c_str());
        }
        if (res.diff_reg >= 0) {
            std::printf("Diff: r%d nterp=0x%08x vulkend=0x%08x (failing_op=%u pc=0x%x)\n",
                        res.diff_reg, res.nterp_val, res.vulkend_val,
                        res.failing_opcode, res.failing_pc);
        }
        return (res.status == OracleStatus::Ok || res.status == OracleStatus::TranslateExpectedReject)
                   ? 0
                   : 1;
    }

    if (mode == "mutate") {
        std::mt19937_64 rng(seed);
        const MutateKind mkind = parse_mutate_kind(mutate_kind_str);
        std::vector<FuzzCase> seeds;
        bool any_exec_seed = false;
        if (!corpus_path.empty()) {
            CorpusDb db;
            if (!load_any_corpus(corpus_path, db)) {
                std::fprintf(stderr, "Failed to load corpus: %s\n", corpus_path.c_str());
                return 1;
            }
            uint64_t idx = 0;
            for (const auto &entry : db.entries()) {
                if (entry.valhall_bytes.empty() || (entry.valhall_bytes.size() % 8u) != 0u) continue;
                FuzzCase fc = corpus_entry_to_case(entry, idx++, validate_spirv, execute_lockstep);
                if (fc.execute_lockstep) any_exec_seed = true;
                seeds.push_back(std::move(fc));
            }
        }
        if (seeds.empty()) {
            for (uint32_t s = 0; s < 15u; ++s) {
                FuzzCase fc = synthesize_isa_case(IsaProfile::All, s, rng, gpu_arch,
                                                  validate_spirv, execute_lockstep);
                if (fc.execute_lockstep) any_exec_seed = true;
                seeds.push_back(std::move(fc));
            }
        }

        WorkerPoolConfig wcfg;
        wcfg.num_workers = workers > 0 ? workers : 1;
        wcfg.case_timeout_ms = timeout_ms > 0 ? timeout_ms : 2000;
        wcfg.init_vulkan = any_exec_seed && (mkind != MutateKind::Bitflip);
        WorkerPool pool(wcfg);
        std::string start_err;
        if (!pool.start(start_err)) {
            std::fprintf(stderr, "Failed to start WorkerPool: %s\n", start_err.c_str());
            return 1;
        }

        TriageStore triage(out_dir, argv[0], max_disk_mb);
        CoverageQueue queue;
        for (const auto &s : seeds) queue.add_initial_seed(s);
        CoverageMap total_cov;
        uint64_t counts[8] = {};
        auto t0 = std::chrono::steady_clock::now();

        pool.run_stream(
            cases,
            [&](size_t idx) -> FuzzCase {
                FuzzCase base_fc{};
                if (guided) {
                    const size_t qidx = queue.select_seed(rng);
                    base_fc = queue.materialize_case(qidx, idx, validate_spirv);
                } else {
                    base_fc = seeds[rng() % seeds.size()];
                }
                const FuzzCase *donor =
                    seeds.size() > 1u ? &seeds[rng() % seeds.size()] : nullptr;
                return mutate_valhall_case(base_fc, mkind, idx, rng, donor);
            },
            [&](size_t /*idx*/, const FuzzCase &mut, const OracleResult &res) {
                counts[static_cast<uint8_t>(res.status)]++;
                total_cov.merge(res.coverage);
                if (guided) {
                    queue.record_result(mut, res.coverage);
                }
                if (res.status != OracleStatus::Ok &&
                    res.status != OracleStatus::TranslateExpectedReject) {
                    triage.record(mut, res);
                }
            });

        auto t1 = std::chrono::steady_clock::now();
        pool.stop();
        double elapsed_sec = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
        double cps = elapsed_sec > 0.0 ? (static_cast<double>(cases) / elapsed_sec) : 0.0;
        std::printf("panthor_fuzzer [mutate/%s%s]: %u cases in %.3fs (%.1f cases/sec, workers=%u, respawns=%llu, queue=%zu, promotions=%llu)\n",
                    mutate_kind_name(mkind), guided ? "+guided" : "+uniform",
                    cases, elapsed_sec, cps, wcfg.num_workers,
                    static_cast<unsigned long long>(pool.respawn_count()),
                    queue.size(), static_cast<unsigned long long>(queue.promotions()));
        std::printf("  ok=%llu expected_reject=%llu internal_err=%llu spv_val_fail=%llu "
                    "exec_err=%llu diff=%llu crash=%llu timeout=%llu\n",
                    static_cast<unsigned long long>(counts[0]),
                    static_cast<unsigned long long>(counts[1]),
                    static_cast<unsigned long long>(counts[2]),
                    static_cast<unsigned long long>(counts[3]),
                    static_cast<unsigned long long>(counts[4]),
                    static_cast<unsigned long long>(counts[5]),
                    static_cast<unsigned long long>(counts[6]),
                    static_cast<unsigned long long>(counts[7]));
        std::printf("  coverage: specs=%u/639 mod_buckets=%u spv_opcodes=%u structurizer_paths=%u/12 sancov_edges=%u unique_failure_buckets=%zu\n",
                    total_cov.spec_count(), total_cov.mod_bucket_count(), total_cov.spv_op_count(),
                    total_cov.structurizer_path_count(), total_cov.edge_count(),
                    triage.unique_buckets());
        if (!json_report_path.empty()) {
            std::ofstream jfs(json_report_path);
            if (jfs.is_open()) {
                jfs << "{\n"
                    << "  \"mode\": \"mutate\",\n"
                    << "  \"mutate_kind\": \"" << mutate_kind_name(mkind) << "\",\n"
                    << "  \"guided\": " << (guided ? "true" : "false") << ",\n"
                    << "  \"cases\": " << cases << ",\n"
                    << "  \"elapsed_sec\": " << elapsed_sec << ",\n"
                    << "  \"specs_covered\": " << total_cov.spec_count() << ",\n"
                    << "  \"mod_buckets\": " << total_cov.mod_bucket_count() << ",\n"
                    << "  \"spv_opcodes\": " << total_cov.spv_op_count() << ",\n"
                    << "  \"structurizer_paths\": " << total_cov.structurizer_path_count() << ",\n"
                    << "  \"sancov_edges\": " << total_cov.edge_count() << ",\n"
                    << "  \"queue_size\": " << queue.size() << ",\n"
                    << "  \"promotions\": " << queue.promotions() << ",\n"
                    << "  \"unique_failure_buckets\": " << triage.unique_buckets() << "\n"
                    << "}\n";
            }
        }
        return triage.unique_buckets() == 0 ? 0 : 1;
    }

    std::vector<FuzzCase> batch;
    bool any_exec = false;
    if (mode == "isa") {
        std::mt19937_64 rng(seed);
        const IsaProfile prof = parse_isa_profile(profile_str);
        batch.reserve(cases);
        for (uint32_t i = 0; i < cases; ++i) {
            FuzzCase fc = synthesize_isa_case(prof, i, rng, gpu_arch, validate_spirv, execute_lockstep);
            if (fc.execute_lockstep) any_exec = true;
            batch.push_back(std::move(fc));
        }
    } else if (mode == "corpus") {
        if (corpus_path.empty()) {
            std::fprintf(stderr, "--mode=corpus requires --corpus=<path>\n");
            return 2;
        }
        CorpusDb db;
        if (!load_any_corpus(corpus_path, db)) {
            std::fprintf(stderr, "Failed to load corpus: %s\n", corpus_path.c_str());
            return 1;
        }
        batch.reserve(db.size());
        uint64_t idx = 0;
        for (const auto &entry : db.entries()) {
            if (entry.valhall_bytes.empty() || (entry.valhall_bytes.size() % 8) != 0) continue;
            FuzzCase fc = corpus_entry_to_case(entry, idx++, validate_spirv, execute_lockstep);
            if (fc.execute_lockstep) any_exec = true;
            batch.push_back(std::move(fc));
        }
    } else {
        std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        print_usage(argv[0]);
        return 2;
    }

    WorkerPoolConfig wcfg;
    wcfg.num_workers = workers > 0 ? workers : 1;
    wcfg.case_timeout_ms = timeout_ms > 0 ? timeout_ms : 2000;
    wcfg.init_vulkan = any_exec;

    WorkerPool pool(wcfg);
    std::string start_err;
    if (!pool.start(start_err)) {
        std::fprintf(stderr, "Failed to start WorkerPool: %s\n", start_err.c_str());
        return 1;
    }

    TriageStore triage(out_dir, argv[0], max_disk_mb);
    CoverageMap total_cov;
    uint64_t counts[8] = {};

    auto t0 = std::chrono::steady_clock::now();
    pool.run_batch(batch, [&](size_t /*idx*/, const FuzzCase &fc, const OracleResult &res) {
        counts[static_cast<uint8_t>(res.status)]++;
        total_cov.merge(res.coverage);
        if (res.status != OracleStatus::Ok &&
            res.status != OracleStatus::TranslateExpectedReject) {
            triage.record(fc, res);
        }
    });
    auto t1 = std::chrono::steady_clock::now();
    pool.stop();

    double elapsed_sec =
        std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
    double cases_per_sec = elapsed_sec > 0.0 ? (static_cast<double>(batch.size()) / elapsed_sec) : 0.0;

    std::printf("panthor_fuzzer [%s]: %zu cases in %.3fs (%.1f cases/sec, workers=%u, respawns=%llu)\n",
                mode.c_str(), batch.size(), elapsed_sec, cases_per_sec, wcfg.num_workers,
                static_cast<unsigned long long>(pool.respawn_count()));
    std::printf("  ok=%llu expected_reject=%llu internal_err=%llu spv_val_fail=%llu "
                "exec_err=%llu diff=%llu crash=%llu timeout=%llu\n",
                static_cast<unsigned long long>(counts[0]),
                static_cast<unsigned long long>(counts[1]),
                static_cast<unsigned long long>(counts[2]),
                static_cast<unsigned long long>(counts[3]),
                static_cast<unsigned long long>(counts[4]),
                static_cast<unsigned long long>(counts[5]),
                static_cast<unsigned long long>(counts[6]),
                static_cast<unsigned long long>(counts[7]));
    std::printf("  coverage: specs=%u/639 mod_buckets=%u spv_opcodes=%u structurizer_paths=%u/12 sancov_edges=%u unique_failure_buckets=%zu\n",
                total_cov.spec_count(), total_cov.mod_bucket_count(), total_cov.spv_op_count(),
                total_cov.structurizer_path_count(), total_cov.edge_count(),
                triage.unique_buckets());

    if (!json_report_path.empty()) {
        std::ofstream jfs(json_report_path);
        if (jfs.is_open()) {
            jfs << "{\n"
                << "  \"mode\": \"" << mode << "\",\n"
                << "  \"cases\": " << batch.size() << ",\n"
                << "  \"elapsed_sec\": " << elapsed_sec << ",\n"
                << "  \"cases_per_sec\": " << cases_per_sec << ",\n"
                << "  \"workers\": " << wcfg.num_workers << ",\n"
                << "  \"respawns\": " << pool.respawn_count() << ",\n"
                << "  \"ok\": " << counts[0] << ",\n"
                << "  \"expected_reject\": " << counts[1] << ",\n"
                << "  \"internal_err\": " << counts[2] << ",\n"
                << "  \"spv_val_fail\": " << counts[3] << ",\n"
                << "  \"exec_err\": " << counts[4] << ",\n"
                << "  \"diff\": " << counts[5] << ",\n"
                << "  \"crash\": " << counts[6] << ",\n"
                << "  \"timeout\": " << counts[7] << ",\n"
                << "  \"specs_covered\": " << total_cov.spec_count() << ",\n"
                << "  \"mod_buckets\": " << total_cov.mod_bucket_count() << ",\n"
                << "  \"spv_opcodes\": " << total_cov.spv_op_count() << ",\n"
                << "  \"structurizer_paths\": " << total_cov.structurizer_path_count() << ",\n"
                << "  \"sancov_edges\": " << total_cov.edge_count() << ",\n"
                << "  \"unique_failure_buckets\": " << triage.unique_buckets() << "\n"
                << "}\n";
        }
    }

    return triage.unique_buckets() == 0 ? 0 : 1;
}
