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
 */
class TriageStore {
public:
    explicit TriageStore(std::string out_dir, std::string fuzzer_exe_path = "panthor_fuzzer");

    /**
     * Records a failure. Returns `true` if this is a brand-new unique bucket or a
     * strictly smaller reproducer for an existing bucket (and writes the bundle).
     */
    bool record(const FuzzCase &fc, const OracleResult &res);

    size_t unique_buckets() const noexcept { return buckets_.size(); }
    uint64_t total_failures() const noexcept { return total_failures_; }
    const std::unordered_map<uint64_t, FailureBucket> &buckets() const noexcept { return buckets_; }

private:
    void write_bundle(const std::string &dir,
                      uint64_t bucket_hash,
                      const FuzzCase &fc,
                      const OracleResult &res) const;

    std::string out_dir_;
    std::string fuzzer_exe_path_;
    uint64_t total_failures_ = 0;
    std::unordered_map<uint64_t, FailureBucket> buckets_;
};

}  // namespace panthor::fuzzer
