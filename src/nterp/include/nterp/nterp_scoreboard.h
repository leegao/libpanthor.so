#pragma once
#include "nterp/nterp_warp.h"
#include <cstdint>
#include <functional>

namespace nterp {

inline constexpr uint32_t kNterpNumScoreboardSlots = 8u;
inline constexpr uint32_t kNterpMaxOpsPerSlot = 16u;

/** Specific register/memory hazard detected by the 8-slot scoreboard verifier. */
enum class NterpHazardKind : uint8_t {
    NONE = 0,
    RAW = 1, // Consumer reads a GPR with a pending async write
    WAR = 2, // Consumer writes a GPR with a pending async read
    WAW = 3, // Consumer writes a GPR with a pending async write
};

/** Detailed diagnostic returned on scoreboard hazard detection. */
struct NterpScoreboardStatus {
    bool ok = true;
    NterpHazardKind hazard = NterpHazardKind::NONE;
    uint8_t slot = 0;
    uint8_t reg = 0;
    uint64_t producer_pc = 0;
    uint64_t consumer_pc = 0;
};

/** Pending asynchronous operation tracked in a Valhall scoreboard slot (0..7). */
struct NterpScoreboardOp {
    uint64_t read_regs_mask = 0;   // Bit i = GPR i read by this async op
    uint64_t write_regs_mask = 0;  // Bit i = GPR i written by this async op
    uint64_t producer_pc = 0;
    std::function<void()> on_retire; // Optional deferred commit executed at WAIT
};

/**
 * Valhall 8-slot asynchronous dependency scoreboard with RAW/WAR/WAW hazard detection
 * and deterministic multi-seed cross-slot retirement reordering for fuzz testing.
 */
struct NterpScoreboard {
    NterpScoreboardOp queues[kNterpNumScoreboardSlots][kNterpMaxOpsPerSlot];
    uint32_t counts[kNterpNumScoreboardSlots] = {};
    uint64_t reorder_seed = 0; // 0 = strict slot-order FIFO; non-zero = deterministic xorshift64* reorder
    uint64_t retired_ops = 0;

    void reset(uint64_t seed = 0) noexcept;

    /** Bitmask of slots (bits 0..7) that currently have >= 1 pending async op. */
    uint8_t pending_mask() const noexcept;

    /**
     * Checks whether an instruction reading `read_mask` and writing `write_mask`
     * conflicts with any un-waited async op across all 8 slots.
     */
    NterpScoreboardStatus check_hazard(uint64_t read_mask,
                                       uint64_t write_mask,
                                       uint64_t consumer_pc) const noexcept;

    /**
     * Enqueues an async op onto `slot` (0..7) and updates `warp.scoreboard_pending`.
     * Returns false if `slot >= 8` or the slot queue is full.
     */
    bool issue(NterpWarpState& warp, uint8_t slot, NterpScoreboardOp op) noexcept;

    /**
     * Retires all pending ops in the slots selected by `wait_mask` (bits 0..7).
     * Preserves FIFO order within each individual slot; when `reorder_seed != 0`,
     * interleaves retirements across different slots deterministically.
     */
    void wait(NterpWarpState& warp, uint8_t wait_mask) noexcept;
};

} // namespace nterp
