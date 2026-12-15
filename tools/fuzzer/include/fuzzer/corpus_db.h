#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace panthor::fuzzer {

enum class ShaderStage : uint8_t {
    Compute = 0,
    Vertex = 1,
    Varying = 2,
    Fragment = 3,
    Pilot = 4,
    Blend = 5,
};

enum class SourceCompiler : uint8_t {
    Unknown = 0,
    PanVK = 1,
    DdkR54p3 = 2,
    Synth = 3,
    Hardware = 4,
};

struct SsboSnapshot {
    uint64_t guest_va = 0;
    std::vector<uint8_t> data;
};

struct ExecSnapshot {
    uint32_t wg_size[3] = {1, 1, 1};
    uint32_t wg_count[3] = {1, 1, 1};
    std::vector<uint32_t> fau_words;
    std::vector<SsboSnapshot> ssbos;

    bool empty() const noexcept {
        return fau_words.empty() && ssbos.empty();
    }
};

struct CorpusEntry {
    std::array<uint8_t, 32> sha256{};
    uint8_t gpu_arch = 11;
    ShaderStage stage = ShaderStage::Compute;
    SourceCompiler compiler = SourceCompiler::Unknown;
    std::string name;
    std::vector<uint8_t> valhall_bytes;
    std::vector<uint8_t> secondary_bytes;
    std::vector<uint8_t> source_spirv_bytes;
    ExecSnapshot exec_snapshot;
    std::array<uint8_t, 80> spec_id_bitmap{};
};

/** Computes a self-contained SHA-256 digest (no OpenSSL dependency). */
std::array<uint8_t, 32> sha256_bytes(const uint8_t *data, size_t len) noexcept;

/** Computes the canonical deduplication key over (valhall_bytes, stage, gpu_arch). */
std::array<uint8_t, 32> compute_entry_sha256(const CorpusEntry &entry) noexcept;

/** Formats a 32-byte SHA-256 digest as a 64-character lowercase hex string. */
std::string sha256_hex(const std::array<uint8_t, 32> &digest);

/**
 * Decodes all 64-bit Valhall words in `valhall_bytes` using `nterp_decode()` and
 * populates the 640-bit `spec_id_bitmap` (one bit per Valhall spec ID 0..638).
 * Returns the number of successfully decoded instructions.
 */
uint32_t compute_spec_bitmap(const std::vector<uint8_t> &valhall_bytes,
                             uint8_t gpu_arch,
                             std::array<uint8_t, 80> &out_bitmap) noexcept;

/** Counts the number of set bits in a 640-bit spec ID bitmap. */
uint32_t popcount_spec_bitmap(const std::array<uint8_t, 80> &bitmap) noexcept;

/**
 * Indexed NVHC v2 corpus container with SHA-256 deduplication and backward-compatible
 * NVHC v1 import (for `src/nterp/tests/fixtures/valhall_corpus_v10_v12.bin`).
 */
class CorpusDb {
public:
    /** Inserts `entry` if its SHA-256 is not already present. Populates sha256 & spec bitmap. */
    bool add(CorpusEntry entry);

    /** Saves all entries in NVHC v2 binary format with trailing index table. */
    bool save_nvh2(const std::string &path) const;

    /** Loads entries from an NVHC v2 file, deduplicating against existing entries. */
    bool load_nvh2(const std::string &path);

    /** Imports entries from a legacy NVHC v1 file (e.g. valhall_corpus_v10_v12.bin). */
    bool import_nvh1(const std::string &path,
                     SourceCompiler default_compiler = SourceCompiler::Hardware);

    /** Ingests all `*.bin` (+ optional `*.meta`) shaders dumped by PANTHOR_FUZZ_TAP_DIR. */
    size_t ingest_tap_dir(const std::string &dir_path, SourceCompiler compiler);

    /**
     * Synthesizes minimal legal 2-word Valhall probes for every 0-hit spec ID in 0..638
     * (using kNterpOpMeta + kNterpRestrictRules) and inserts them into the DB.
     * Returns the number of newly added gap-filler entries.
     */
    size_t fill_missing_specs();

    /** Returns the bitwise OR of all entry spec_id_bitmaps. */
    std::array<uint8_t, 80> merged_spec_bitmap() const noexcept;

    size_t size() const noexcept { return entries_.size(); }
    const std::vector<CorpusEntry> &entries() const noexcept { return entries_; }

private:
    struct Sha256Hash {
        size_t operator()(const std::array<uint8_t, 32> &k) const noexcept;
    };

    std::vector<CorpusEntry> entries_;
    std::unordered_map<std::array<uint8_t, 32>, size_t, Sha256Hash> seen_;
};

}  // namespace panthor::fuzzer
