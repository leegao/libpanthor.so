#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace panthor::fuzzer {

/**
 * Compact multi-signal coverage map updated after every fuzzer execution:
 *  - 640-bit Valhall spec ID bitmap (specs 0..638)
 *  - 16 KiB modifier cross-product table: (spec_id, stage_a_flags, dest_width)
 *  - 1,024-bit emitted SPIR-V opcode bitmap
 */
struct CoverageMap {
    static constexpr size_t kSpecBytes = 80;
    static constexpr size_t kModTableBytes = 16384;
    static constexpr size_t kSpvOpBytes = 128;

    std::array<uint8_t, kSpecBytes> spec_bits{};
    std::array<uint8_t, kModTableBytes> mod_table{};
    std::array<uint8_t, kSpvOpBytes> spv_op_bits{};

    void clear() noexcept {
        spec_bits.fill(0);
        mod_table.fill(0);
        spv_op_bits.fill(0);
    }

    void record_valhall_insn(uint16_t spec_id, uint32_t stage_a_flags, uint8_t dest_width) noexcept {
        if (spec_id < kSpecBytes * 8u) {
            spec_bits[spec_id >> 3] |= static_cast<uint8_t>(1u << (spec_id & 7u));
        }
        uint32_t h = static_cast<uint32_t>(spec_id) * 2654435761u;
        h ^= (stage_a_flags * 2246822519u);
        h ^= (static_cast<uint32_t>(dest_width) * 3266489917u);
        const uint32_t idx = h & (kModTableBytes - 1u);
        if (mod_table[idx] < 255u) {
            ++mod_table[idx];
        }
    }

    void record_spirv_module(const uint32_t *words, size_t word_count) noexcept {
        if (!words || word_count <= 5u) return;
        size_t pos = 5u;
        while (pos < word_count) {
            const uint32_t hdr = words[pos];
            const uint32_t wc = hdr >> 16;
            const uint32_t op = hdr & 0xFFFFu;
            if (wc == 0u || pos + wc > word_count) break;
            if (op < kSpvOpBytes * 8u) {
                spv_op_bits[op >> 3] |= static_cast<uint8_t>(1u << (op & 7u));
            }
            pos += wc;
        }
    }

    /** Merges `other` into `*this`. Returns the number of newly discovered coverage points. */
    uint32_t merge(const CoverageMap &other) noexcept {
        uint32_t newly_covered = 0u;
        for (size_t i = 0; i < kSpecBytes; ++i) {
            const uint8_t diff = static_cast<uint8_t>(other.spec_bits[i] & ~spec_bits[i]);
            if (diff) {
                newly_covered += static_cast<uint32_t>(__builtin_popcount(diff));
                spec_bits[i] |= diff;
            }
        }
        for (size_t i = 0; i < kModTableBytes; ++i) {
            if (other.mod_table[i] != 0u && mod_table[i] == 0u) {
                ++newly_covered;
            }
            if (other.mod_table[i] > mod_table[i]) {
                mod_table[i] = other.mod_table[i];
            }
        }
        for (size_t i = 0; i < kSpvOpBytes; ++i) {
            const uint8_t diff = static_cast<uint8_t>(other.spv_op_bits[i] & ~spv_op_bits[i]);
            if (diff) {
                newly_covered += static_cast<uint32_t>(__builtin_popcount(diff));
                spv_op_bits[i] |= diff;
            }
        }
        return newly_covered;
    }

    uint32_t spec_count() const noexcept {
        uint32_t c = 0u;
        for (uint8_t b : spec_bits) c += static_cast<uint32_t>(__builtin_popcount(b));
        return c;
    }

    uint32_t mod_bucket_count() const noexcept {
        uint32_t c = 0u;
        for (uint8_t b : mod_table) {
            if (b != 0u) ++c;
        }
        return c;
    }

    uint32_t spv_op_count() const noexcept {
        uint32_t c = 0u;
        for (uint8_t b : spv_op_bits) c += static_cast<uint32_t>(__builtin_popcount(b));
        return c;
    }
};

}  // namespace panthor::fuzzer
