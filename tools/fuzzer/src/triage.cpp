#include "fuzzer/triage.h"

#include "ir/spv_validate.h"

#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace panthor::fuzzer {

namespace {

uint64_t fnv1a_str(const std::string &s, uint64_t seed = 14695981039346656037ULL) noexcept {
    uint64_t h = seed;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

std::string find_spirv_dis() {
    std::string p = v2s::find_spirv_tool("spirv-dis");
    if (!p.empty()) return p;
    return {};
}

bool run_spirv_dis(const std::string &spv_path, const std::string &asm_path) {
    const std::string tool = find_spirv_dis();
    if (tool.empty()) return false;
    const pid_t pid = ::fork();
    if (pid < 0) return false;
    if (pid == 0) {
        ::execlp(tool.c_str(), tool.c_str(), spv_path.c_str(), "-o", asm_path.c_str(),
                 static_cast<char *>(nullptr));
        ::_exit(127);
    }
    int st = 0;
    while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

}  // namespace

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

TriageStore::TriageStore(std::string out_dir, std::string fuzzer_exe_path, uint64_t max_disk_mb)
    : out_dir_(std::move(out_dir)),
      fuzzer_exe_path_(std::move(fuzzer_exe_path)),
      max_disk_bytes_(max_disk_mb * 1024ULL * 1024ULL) {}

bool TriageStore::check_disk_budget(uint64_t additional_bytes) {
    if (max_disk_bytes_ == 0ULL) return true;
    if (bytes_written_ + additional_bytes > max_disk_bytes_) {
        disk_cap_reached_ = true;
        return false;
    }
    return true;
}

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

bool TriageStore::write_bundle(const std::string &dir,
                               uint64_t bucket_hash,
                               const FuzzCase &fc,
                               const OracleResult &res) {
    namespace fs = std::filesystem;
    const uint64_t est_bytes = fc.valhall_words.size() * 8ULL +
                               fc.secondary_words.size() * 8ULL +
                               res.translated_spv.size() * 12ULL + 4096ULL;
    if (!check_disk_budget(est_bytes)) {
        return false;
    }

    std::error_code ec;
    fs::create_directories(dir, ec);

    auto track_file = [&](const fs::path &p) {
        std::error_code sz_ec;
        auto sz = fs::file_size(p, sz_ec);
        if (!sz_ec) bytes_written_ += static_cast<uint64_t>(sz);
    };

    {
        const fs::path p = fs::path(dir) / "guest_valhall.bin";
        std::ofstream os(p, std::ios::binary | std::ios::trunc);
        if (os.is_open() && !fc.valhall_words.empty()) {
            os.write(reinterpret_cast<const char *>(fc.valhall_words.data()),
                     static_cast<std::streamsize>(fc.valhall_words.size() * sizeof(uint64_t)));
        }
        os.close();
        track_file(p);
    }

    if (!fc.secondary_words.empty()) {
        const fs::path p = fs::path(dir) / "secondary.bin";
        std::ofstream os(p, std::ios::binary | std::ios::trunc);
        if (os.is_open()) {
            os.write(reinterpret_cast<const char *>(fc.secondary_words.data()),
                     static_cast<std::streamsize>(fc.secondary_words.size() * sizeof(uint64_t)));
        }
        os.close();
        track_file(p);
    }

    if (!res.translated_spv.empty()) {
        const fs::path spv_p = fs::path(dir) / "translated.spv";
        std::ofstream os(spv_p, std::ios::binary | std::ios::trunc);
        if (os.is_open()) {
            os.write(reinterpret_cast<const char *>(res.translated_spv.data()),
                     static_cast<std::streamsize>(res.translated_spv.size() * sizeof(uint32_t)));
        }
        os.close();
        track_file(spv_p);

        const fs::path asm_p = fs::path(dir) / "translated.spvasm";
        if (run_spirv_dis(spv_p.string(), asm_p.string())) {
            track_file(asm_p);
        }
    }

    {
        const fs::path p = fs::path(dir) / "initial_state.bin";
        std::ofstream os(p, std::ios::binary | std::ios::trunc);
        if (os.is_open()) {
            os.write(reinterpret_cast<const char *>(fc.initial_regs.data()),
                     static_cast<std::streamsize>(fc.initial_regs.size() * sizeof(uint32_t)));
        }
        os.close();
        track_file(p);
    }

    {
        const fs::path p = fs::path(dir) / "diff_report.txt";
        std::ofstream os(p, std::ios::trunc);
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
        os.close();
        track_file(p);
    }

    {
        const fs::path p = fs::path(dir) / "summary.json";
        std::ofstream os(p, std::ios::trunc);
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
        os.close();
        track_file(p);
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
               << "--stage=" << shader_stage_name(fc.stage) << " "
               << "--input=\"$DIR/guest_valhall.bin\" "
               << "--state=\"$DIR/initial_state.bin\"";
            if (!fc.secondary_words.empty()) {
                os << " --secondary=\"$DIR/secondary.bin\"";
            }
            os << "\n";
        }
        os.close();
        ::chmod(repro_path.c_str(), 0755);
        track_file(repro_path);
    }
    return true;
}

namespace {

std::string normalize_spv_detail_signature(const std::string &detail) {
    if (detail.empty()) return {};
    // Strip volatile hex values (0x...) and numeric indices/addresses so distinct
    // failure classes bucket separately while identical bugs deduplicate.
    std::string out;
    out.reserve(detail.size());
    size_t i = 0;
    while (i < detail.size() && out.size() < 160u) {
        if (i + 1 < detail.size() && detail[i] == '0' && (detail[i + 1] == 'x' || detail[i + 1] == 'X')) {
            out += "0x*";
            i += 2;
            while (i < detail.size() && std::isxdigit(static_cast<unsigned char>(detail[i]))) ++i;
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(detail[i]))) {
            out += '#';
            while (i < detail.size() && std::isdigit(static_cast<unsigned char>(detail[i]))) ++i;
            continue;
        }
        if (detail[i] == '\n' || detail[i] == '\r') {
            out += ' ';
            ++i;
            continue;
        }
        out += detail[i++];
    }
    return out;
}

std::string find_newest_tap_file(const std::filesystem::path &tap_dir, const std::string &ext) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(tap_dir, ec)) return {};
    fs::path best;
    fs::file_time_type best_time{};
    for (const auto &ent : fs::directory_iterator(tap_dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const std::string fname = ent.path().filename().string();
        if (fname.size() < ext.size() || fname.compare(fname.size() - ext.size(), ext.size(), ext) != 0) {
            continue;
        }
        // Skip secondary/state files when looking for primary Valhall .bin
        if (ext == ".bin" && (fname.find(".sec.bin") != std::string::npos ||
                              fname.find(".state.bin") != std::string::npos ||
                              fname.find(".ssbo") != std::string::npos)) {
            continue;
        }
        auto t = ent.last_write_time(ec);
        if (!ec && (best.empty() || t > best_time)) {
            best = ent.path();
            best_time = t;
        }
    }
    return best.string();
}

}  // namespace

bool TriageStore::record_spv_e2e(const std::string &spv_path,
                                 const std::string &fs_spv_path,
                                 const std::string &icd_name,
                                 const std::string &verdict_name,
                                 bool nterp_replayed,
                                 const std::string &detail,
                                 bool ubo_tex,
                                 const std::string &tap_dir_override) {
    namespace fs = std::filesystem;
    ++total_failures_;

    const std::string norm_sig = normalize_spv_detail_signature(detail);
    uint64_t h = fnv1a_str(icd_name);
    h = fnv1a_str(verdict_name, h);
    h = fnv1a_str(fs_spv_path.empty() ? "compute" : "graphics", h);
    if (!norm_sig.empty()) {
        h = fnv1a_str(norm_sig, h);
    }

    auto it = buckets_.find(h);
    if (it != buckets_.end()) {
        it->second.hit_count++;
        return false;
    }

    char name_buf[64];
    std::snprintf(name_buf, sizeof(name_buf), "bucket_spv_%016llx",
                  static_cast<unsigned long long>(h));
    const std::string bdir = out_dir_.empty()
                                 ? std::string(name_buf)
                                 : (fs::path(out_dir_) / name_buf).string();
    FailureBucket b{};
    b.key.lane = FuzzLane::LaneC_SpvDiff;
    b.key.stage = fs_spv_path.empty() ? ShaderStage::Compute : ShaderStage::Fragment;
    b.key.status = OracleStatus::DiffMismatch;
    b.bucket_hash = h;
    b.hit_count = 1;
    b.bundle_dir = bdir;
    buckets_.emplace(h, b);

    if (out_dir_.empty() || !check_disk_budget(65536ULL)) {
        return true;
    }

    std::error_code ec;
    fs::create_directories(bdir, ec);
    const fs::path dst_spv = fs::path(bdir) / "guest.spv";
    fs::copy_file(spv_path, dst_spv, fs::copy_options::overwrite_existing, ec);
    if (!ec) {
        bytes_written_ += static_cast<uint64_t>(fs::file_size(dst_spv, ec));
        const fs::path dst_asm = fs::path(bdir) / "guest.spvasm";
        if (run_spirv_dis(dst_spv.string(), dst_asm.string())) {
            bytes_written_ += static_cast<uint64_t>(fs::file_size(dst_asm, ec));
        }
    }

    if (!fs_spv_path.empty()) {
        const fs::path dst_fs = fs::path(bdir) / "guest_fs.spv";
        fs::copy_file(fs_spv_path, dst_fs, fs::copy_options::overwrite_existing, ec);
        if (!ec) {
            bytes_written_ += static_cast<uint64_t>(fs::file_size(dst_fs, ec));
            const fs::path dst_fs_asm = fs::path(bdir) / "guest_fs.spvasm";
            if (run_spirv_dis(dst_fs.string(), dst_fs_asm.string())) {
                bytes_written_ += static_cast<uint64_t>(fs::file_size(dst_fs_asm, ec));
            }
        }
    }

    // Prefer per-case isolated tap_dir_override (race-free under parallel execution);
    // fall back to PANTHOR_FUZZ_TAP_DIR only if no per-case dir was supplied.
    std::string resolved_tap = tap_dir_override;
    if (resolved_tap.empty()) {
        if (const char *tap_env = std::getenv("PANTHOR_FUZZ_TAP_DIR"); tap_env && tap_env[0] != '\0') {
            resolved_tap = tap_env;
        }
    }
    if (!resolved_tap.empty()) {
        const fs::path tap_dir(resolved_tap);
        const std::string tap_vh = find_newest_tap_file(tap_dir, ".bin");
        if (!tap_vh.empty()) {
            const fs::path dst_vh = fs::path(bdir) / "guest_valhall.bin";
            fs::copy_file(tap_vh, dst_vh, fs::copy_options::overwrite_existing, ec);
            if (!ec) bytes_written_ += static_cast<uint64_t>(fs::file_size(dst_vh, ec));
        }
        const std::string tap_spv = find_newest_tap_file(tap_dir, ".spv");
        if (!tap_spv.empty()) {
            const fs::path dst_tspv = fs::path(bdir) / "translated.spv";
            fs::copy_file(tap_spv, dst_tspv, fs::copy_options::overwrite_existing, ec);
            if (!ec) {
                bytes_written_ += static_cast<uint64_t>(fs::file_size(dst_tspv, ec));
                const fs::path dst_tasm = fs::path(bdir) / "translated.spvasm";
                if (run_spirv_dis(dst_tspv.string(), dst_tasm.string())) {
                    bytes_written_ += static_cast<uint64_t>(fs::file_size(dst_tasm, ec));
                }
            }
        }
    }

    {
        std::ofstream os(fs::path(bdir) / "diff_report.txt", std::ios::trunc);
        if (os.is_open()) {
            os << "bucket_hash: 0x" << std::hex << h << std::dec << "\n"
               << "lane: lane_c_spv\n"
               << "icd: " << icd_name << "\n"
               << "verdict: " << verdict_name << "\n"
               << "nterp_replayed: " << (nterp_replayed ? 1 : 0) << "\n"
               << "detail: " << detail << "\n";
        }
    }

    {
        std::ofstream os(fs::path(bdir) / "summary.json", std::ios::trunc);
        if (os.is_open()) {
            char hbuf[32];
            std::snprintf(hbuf, sizeof(hbuf), "%016llx", static_cast<unsigned long long>(h));
            os << "{\n"
               << "  \"bucket_id\": \"" << hbuf << "\",\n"
               << "  \"lane\": \"lane_c_spv\",\n"
               << "  \"icd\": \"" << icd_name << "\",\n"
               << "  \"verdict\": \"" << verdict_name << "\",\n"
               << "  \"nterp_replayed\": " << (nterp_replayed ? "true" : "false") << "\n"
               << "}\n";
        }
    }

    {
        const fs::path repro_path = fs::path(bdir) / "repro.sh";
        std::ofstream os(repro_path, std::ios::trunc);
        if (os.is_open()) {
            os << "#!/usr/bin/env bash\n"
               << "set -euo pipefail\n"
               << "DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
               << "exec \"" << fuzzer_exe_path_ << "\" --mode=spv-e2e "
               << "--icd=\"" << icd_name << "\" "
               << "--spv=\"$DIR/guest.spv\"";
            if (!fs_spv_path.empty()) {
                os << " --stage=graphics --fs=\"$DIR/guest_fs.spv\"";
                if (ubo_tex) {
                    os << " --ubo-tex";
                }
            }
            os << "\n";
        }
        ::chmod(repro_path.c_str(), 0755);
    }
    return true;
}

}  // namespace panthor::fuzzer
