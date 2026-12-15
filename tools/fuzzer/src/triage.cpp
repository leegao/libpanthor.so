#include "fuzzer/triage.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>

namespace panthor::fuzzer {

uint64_t FailureBucketKey::hash() const noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(lane));
    mix(static_cast<uint64_t>(stage));
    mix(static_cast<uint64_t>(status));
    mix(static_cast<uint64_t>(failing_opcode));
    mix(static_cast<uint64_t>(signal_num));
    return h;
}

TriageStore::TriageStore(std::string out_dir, std::string fuzzer_exe_path)
    : out_dir_(std::move(out_dir)), fuzzer_exe_path_(std::move(fuzzer_exe_path)) {}

bool TriageStore::record(const FuzzCase &fc, const OracleResult &res) {
    ++total_failures_;

    FailureBucketKey key{};
    key.lane = fc.lane;
    key.stage = fc.stage;
    key.status = res.status;
    key.failing_opcode = res.failing_opcode;
    key.signal_num = res.signal_num;
    const uint64_t h = key.hash();

    auto it = buckets_.find(h);
    if (it == buckets_.end()) {
        char name_buf[64];
        std::snprintf(name_buf, sizeof(name_buf), "bucket_%016llx",
                      static_cast<unsigned long long>(h));
        std::string bdir = out_dir_.empty()
                               ? std::string(name_buf)
                               : (std::filesystem::path(out_dir_) / name_buf).string();
        FailureBucket b{};
        b.key = key;
        b.bucket_hash = h;
        b.hit_count = 1;
        b.smallest_words = fc.valhall_words.size();
        b.bundle_dir = bdir;
        buckets_.emplace(h, b);
        if (!out_dir_.empty()) {
            write_bundle(bdir, h, fc, res);
        }
        return true;
    }

    it->second.hit_count++;
    if (fc.valhall_words.size() < it->second.smallest_words) {
        it->second.smallest_words = fc.valhall_words.size();
        if (!out_dir_.empty()) {
            write_bundle(it->second.bundle_dir, h, fc, res);
        }
        return true;
    }
    return false;
}

void TriageStore::write_bundle(const std::string &dir,
                               uint64_t bucket_hash,
                               const FuzzCase &fc,
                               const OracleResult &res) const {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir, ec);

    {
        std::ofstream os(fs::path(dir) / "guest_valhall.bin", std::ios::binary | std::ios::trunc);
        if (os.is_open() && !fc.valhall_words.empty()) {
            os.write(reinterpret_cast<const char *>(fc.valhall_words.data()),
                     static_cast<std::streamsize>(fc.valhall_words.size() * sizeof(uint64_t)));
        }
    }

    if (!res.translated_spv.empty()) {
        std::ofstream os(fs::path(dir) / "translated.spv", std::ios::binary | std::ios::trunc);
        if (os.is_open()) {
            os.write(reinterpret_cast<const char *>(res.translated_spv.data()),
                     static_cast<std::streamsize>(res.translated_spv.size() * sizeof(uint32_t)));
        }
    }

    {
        std::ofstream os(fs::path(dir) / "initial_state.bin", std::ios::binary | std::ios::trunc);
        if (os.is_open()) {
            os.write(reinterpret_cast<const char *>(fc.initial_regs.data()),
                     static_cast<std::streamsize>(fc.initial_regs.size() * sizeof(uint32_t)));
        }
    }

    {
        std::ofstream os(fs::path(dir) / "diff_report.txt", std::ios::trunc);
        if (os.is_open()) {
            os << "bucket_hash: 0x" << std::hex << bucket_hash << std::dec << "\n";
            os << "lane: " << fuzz_lane_name(fc.lane) << "\n";
            os << "stage: " << shader_stage_name(fc.stage) << "\n";
            os << "gpu_arch: " << static_cast<unsigned>(fc.gpu_arch) << "\n";
            os << "seed_id: " << fc.seed_id << "\n";
            os << "status: " << oracle_status_name(res.status) << "\n";
            os << "signal_num: " << res.signal_num << "\n";
            os << "failing_opcode: " << res.failing_opcode << "\n";
            os << "failing_pc: " << res.failing_pc << "\n";
            if (res.status == OracleStatus::DiffMismatch) {
                os << "diff_reg: r" << res.diff_reg
                   << " nterp=0x" << std::hex << res.nterp_val
                   << " vulkend=0x" << res.vulkend_val << std::dec << "\n";
            }
            os << "detail: " << res.detail << "\n";
        }
    }

    {
        std::ofstream os(fs::path(dir) / "summary.json", std::ios::trunc);
        if (os.is_open()) {
            char hbuf[32];
            std::snprintf(hbuf, sizeof(hbuf), "%016llx",
                          static_cast<unsigned long long>(bucket_hash));
            os << "{\n"
               << "  \"bucket_id\": \"" << hbuf << "\",\n"
               << "  \"lane\": \"" << fuzz_lane_name(fc.lane) << "\",\n"
               << "  \"stage\": \"" << shader_stage_name(fc.stage) << "\",\n"
               << "  \"gpu_arch\": " << static_cast<unsigned>(fc.gpu_arch) << ",\n"
               << "  \"seed_id\": " << fc.seed_id << ",\n"
               << "  \"status\": \"" << oracle_status_name(res.status) << "\",\n"
               << "  \"signal_num\": " << res.signal_num << ",\n"
               << "  \"failing_opcode\": " << res.failing_opcode << ",\n"
               << "  \"failing_pc\": " << res.failing_pc << ",\n"
               << "  \"word_count\": " << fc.valhall_words.size() << "\n"
               << "}\n";
        }
    }

    {
        const fs::path repro_path = fs::path(dir) / "repro.sh";
        std::ofstream os(repro_path, std::ios::trunc);
        if (os.is_open()) {
            os << "#!/usr/bin/env bash\n"
               << "set -euo pipefail\n"
               << "DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
               << "exec \"" << fuzzer_exe_path_ << "\" --mode=replay-single "
               << "--arch=" << static_cast<unsigned>(fc.gpu_arch) << " "
               << "--input=\"$DIR/guest_valhall.bin\" "
               << "--init-regs=\"$DIR/initial_state.bin\"\n";
        }
        ::chmod(repro_path.c_str(), 0755);
    }
}

}  // namespace panthor::fuzzer
