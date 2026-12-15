#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace panthor::fuzzer {

struct FuzzCase;
struct OracleResult;

/**
 * Multi-signal coverage state tracked per case and merged across a fuzz run:
 *   1. Valhall spec ID bitmap (639 specs -> 80 bytes).
 *   2. (spec_id, stage_a_mod_hash, stage_c_dw) cross-product hash table (16 KB).
 *   3. Emitted SPIR-V opcode bitmap (1024 opcodes -> 128 bytes).
 *   4. CFG structurizer path bitmask (16 bits: reducible/irreducible/loops/BDA/WLS).
 *   5. Optional SanitizerCoverage edge bitmap (64 KB = 524,288 PC edges).
 */
struct CoverageMap {
    static constexpr size_t kSpecBytes = 80;
    static constexpr size_t kModTableBytes = 16384;
    static constexpr size_t kSpvOpBytes = 128;
    static constexpr size_t kEdgeBytes = 65536;

    static constexpr uint16_t kStructMultiBlock          = 1u << 0;
    static constexpr uint16_t kStructReducibleSel        = 1u << 1;
    static constexpr uint16_t kStructReducibleLoop       = 1u << 2;
    static constexpr uint16_t kStructIrreducibleFallback = 1u << 3;
    static constexpr uint16_t kStructNaturalLoop         = 1u << 4;
    static constexpr uint16_t kStructSyntheticLatch      = 1u << 5;
    static constexpr uint16_t kStructUsesBda             = 1u << 6;
    static constexpr uint16_t kStructUsesWls             = 1u << 7;
    static constexpr uint16_t kStructUsesDiscard         = 1u << 8;
    static constexpr uint16_t kStructWritesDepth         = 1u << 9;
    static constexpr uint16_t kStructHasSsaForwards      = 1u << 10;
    static constexpr uint16_t kStructHasFuncVars         = 1u << 11;

    std::array<uint8_t, kSpecBytes> spec_bits{};
    std::array<uint8_t, kModTableBytes> mod_table{};
    std::array<uint8_t, kSpvOpBytes> spv_op_bits{};
    std::array<uint8_t, kEdgeBytes> edge_bits{};
    uint16_t structurizer_flags = 0u;

    void clear() noexcept {
        spec_bits.fill(0);
        mod_table.fill(0);
        spv_op_bits.fill(0);
        edge_bits.fill(0);
        structurizer_flags = 0u;
    }

    void record_valhall_insn(uint16_t spec_id, uint32_t stage_a_mod, uint8_t dw) noexcept {
        if (spec_id < 640u) {
            spec_bits[spec_id >> 3] |= static_cast<uint8_t>(1u << (spec_id & 7u));
        }
        uint32_t h = static_cast<uint32_t>(spec_id) * 2654435761u;
        h ^= (stage_a_mod + 0x9e3779b9u + (h << 6) + (h >> 2));
        h ^= (static_cast<uint32_t>(dw) * 0x85ebca6bu);
        const uint32_t idx = h & (kModTableBytes - 1u);
        if (mod_table[idx] < 255u) {
            ++mod_table[idx];
        }
    }

    void record_spirv_module(const uint32_t *words, size_t word_count) noexcept {
        if (!words || word_count < 5 || words[0] != 0x07230203u) return;
        size_t i = 5;
        while (i < word_count) {
            const uint32_t w = words[i];
            const uint32_t wc = w >> 16;
            const uint16_t op = static_cast<uint16_t>(w & 0xFFFFu);
            if (wc == 0 || i + wc > word_count) break;
            if (op < 1024u) {
                spv_op_bits[op >> 3] |= static_cast<uint8_t>(1u << (op & 7u));
            }
            i += wc;
        }
    }

    /** Merges `other` into this map; returns true if any new coverage bit was discovered. */
    bool merge(const CoverageMap &other) noexcept {
        bool novel = false;
        if ((other.structurizer_flags & ~structurizer_flags) != 0u) {
            structurizer_flags |= other.structurizer_flags;
            novel = true;
        }
        for (size_t i = 0; i < kSpecBytes; ++i) {
            const uint8_t diff = static_cast<uint8_t>(other.spec_bits[i] & ~spec_bits[i]);
            if (diff) {
                spec_bits[i] |= diff;
                novel = true;
            }
        }
        for (size_t i = 0; i < kModTableBytes; ++i) {
            if (other.mod_table[i] != 0u && mod_table[i] == 0u) {
                novel = true;
            }
            const uint32_t sum = static_cast<uint32_t>(mod_table[i]) + other.mod_table[i];
            mod_table[i] = static_cast<uint8_t>(sum > 255u ? 255u : sum);
        }
        for (size_t i = 0; i < kSpvOpBytes; ++i) {
            const uint8_t diff = static_cast<uint8_t>(other.spv_op_bits[i] & ~spv_op_bits[i]);
            if (diff) {
                spv_op_bits[i] |= diff;
                novel = true;
            }
        }
        for (size_t i = 0; i < kEdgeBytes; ++i) {
            const uint8_t diff = static_cast<uint8_t>(other.edge_bits[i] & ~edge_bits[i]);
            if (diff) {
                edge_bits[i] |= diff;
                novel = true;
            }
        }
        return novel;
    }

    uint32_t spec_count() const noexcept {
        uint32_t c = 0;
        for (uint8_t b : spec_bits) c += static_cast<uint32_t>(__builtin_popcount(b));
        return c;
    }

    uint32_t mod_bucket_count() const noexcept {
        uint32_t c = 0;
        for (uint8_t b : mod_table) {
            if (b != 0u) ++c;
        }
        return c;
    }

    uint32_t spv_op_count() const noexcept {
        uint32_t c = 0;
        for (uint8_t b : spv_op_bits) c += static_cast<uint32_t>(__builtin_popcount(b));
        return c;
    }

    uint32_t edge_count() const noexcept {
        uint32_t c = 0;
        for (uint8_t b : edge_bits) c += static_cast<uint32_t>(__builtin_popcount(b));
        return c;
    }

    uint32_t structurizer_path_count() const noexcept {
        return static_cast<uint32_t>(__builtin_popcount(structurizer_flags));
    }
};

/** Resets thread-local SanitizerCoverage edge trace before a single case run. */
void sancov_reset_run() noexcept;

/** Copies edges hit since sancov_reset_run() into `cov.edge_bits`. */
void sancov_capture(CoverageMap &cov) noexcept;

/** Returns true if this binary was compiled with -DPANTHOR_FUZZER_SANCOV=ON. */
bool sancov_enabled() noexcept;

/**
 * Power-scheduled coverage-guided seed queue (Milestone F5.1).
 *
 * Tracks global hit frequencies across all 639 Valhall specs, 16,384
 * (spec_id, mod, dw) buckets, 1,024 SPIR-V opcodes, 12 structurizer path
 * classes, and 64 KB SanCov edges. Seeds covering rare buckets receive higher
 * selection energy, decayed by (1 + times_selected).
 */
class CoverageQueue {
public:
    struct QueueEntry {
        std::vector<uint64_t> valhall_words;
        std::vector<uint64_t> secondary_words;
        std::array<uint32_t, 64> initial_regs{};
        std::vector<uint32_t> fau_words;
        std::vector<std::pair<uint64_t, std::vector<uint8_t>>> ssbo_snapshots;
        std::array<uint32_t, 3> wg_size{1, 1, 1};
        std::array<uint32_t, 3> wg_count{1, 1, 1};
        uint8_t gpu_arch = 11;
        uint8_t stage = 0;
        uint8_t exec_path = 0;
        bool execute_lockstep = false;
        CoverageMap cov{};
        uint32_t times_selected = 0;
        double base_score = 1.0;
    };

    /** Seeds the queue with an initial FuzzCase (before any execution). */
    void add_initial_seed(const FuzzCase &fc);

    /**
     * Records an executed case and its coverage. If the case discovers any new
     * spec bit, (spec_id, mod, dw) bucket, SPIR-V opcode, structurizer path, or
     * SanCov edge, it is promoted into the queue and returns true.
     */
    bool record_result(const FuzzCase &fc, const CoverageMap &cov);

    /** Selects the next seed index using AFLFast-style rarity power scheduling. */
    size_t select_seed(std::mt19937_64 &rng);

    /** Materializes queue entry `idx` into a FuzzCase template for mutation. */
    FuzzCase materialize_case(size_t idx, uint64_t seed_id, bool validate_spirv) const;

    size_t size() const noexcept { return entries_.size(); }
    uint64_t promotions() const noexcept { return promotions_; }
    const CoverageMap &global_coverage() const noexcept { return global_cov_; }

private:
    double compute_entry_energy(const QueueEntry &e) const noexcept;

    std::vector<QueueEntry> entries_;
    CoverageMap global_cov_{};
    std::array<uint32_t, 640> spec_freq_{};
    std::array<uint32_t, CoverageMap::kModTableBytes> mod_freq_{};
    std::array<uint32_t, 1024> spv_freq_{};
    std::array<uint32_t, 16> struct_freq_{};
    // Tracks per-byte SanCov edge frequency across the 64 KB edge bitmap (kEdgeBytes * 8 edges
    // folded into kEdgeFreqBuckets buckets to keep O(1) scheduling memory overhead).
    static constexpr size_t kEdgeFreqBuckets = 4096;
    std::array<uint32_t, kEdgeFreqBuckets> edge_freq_{};
    uint64_t promotions_ = 0;
};

}  // namespace panthor::fuzzer
