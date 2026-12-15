#pragma once

#include "fuzzer/oracle_runner.h"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace panthor::fuzzer {

struct FailureBucketKey {
    FuzzLane lane = FuzzLane::LaneA_IsaSynth;
    ShaderStage stage = ShaderStage::Compute;
    OracleStatus status = OracleStatus::Ok;
    uint16_t failing_opcode = 0;
    int signal_num = 0;

    uint64_t hash() const noexcept;
};

struct FailureBucket {
    FailureBucketKey key{};
    uint64_t bucket_hash = 0;
    uint64_t hit_count = 0;
    size_t smallest_words = 0;
    std::string bundle_dir;
};

/**
 * Deduplicates fuzzer failures by `(lane, stage, status, failing_opcode, signal_num)`
 * and writes self-contained 1-command reproducer bundles under `out_dir/bucket_<hash>/`.
 *
 * Enforces an optional disk budget (`max_disk_mb`; 0 = unlimited) so long soak
 * campaigns cannot exhaust host storage.
 */
class TriageStore {
public:
    explicit TriageStore(std::string out_dir,
                         std::string fuzzer_exe_path = "panthor_fuzzer",
                         uint64_t max_disk_mb = 512);

    /**
     * Records a Lane A/B failure. Returns `true` if this is a brand-new unique
     * bucket or a strictly smaller reproducer for an existing bucket.
     */
    bool record(const FuzzCase &fc, const OracleResult &res);

    /**
     * Records a Lane C (`--mode=spv-e2e`) divergence or crash into the same
     * deduplicated bucket store with `guest.spv`, optional `guest_fs.spv`,
     * `diff_report.txt`, `summary.json`, and 1-command `repro.sh`.
     */
    bool record_spv_e2e(const std::string &spv_path,
                        const std::string &fs_spv_path,
                        const std::string &icd_name,
                        const std::string &verdict_name,
                        bool nterp_replayed,
                        const std::string &detail,
                        bool ubo_tex = false,
                        const std::string &tap_dir_override = "");

    size_t unique_buckets() const noexcept { return buckets_.size(); }
    uint64_t total_failures() const noexcept { return total_failures_; }
    uint64_t bytes_written() const noexcept { return bytes_written_; }
    bool disk_cap_reached() const noexcept { return disk_cap_reached_; }
    const std::unordered_map<uint64_t, FailureBucket> &buckets() const noexcept { return buckets_; }

private:
    bool write_bundle(const std::string &dir,
                      uint64_t bucket_hash,
                      const FuzzCase &fc,
                      const OracleResult &res);
    bool check_disk_budget(uint64_t additional_bytes);

    std::string out_dir_;
    std::string fuzzer_exe_path_;
    uint64_t max_disk_bytes_ = 512ULL * 1024ULL * 1024ULL;
    uint64_t bytes_written_ = 0;
    bool disk_cap_reached_ = false;
    uint64_t total_failures_ = 0;
    std::unordered_map<uint64_t, FailureBucket> buckets_;
};

}  // namespace panthor::fuzzer
