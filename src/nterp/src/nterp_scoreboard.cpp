#include "nterp/nterp_scoreboard.h"

namespace nterp {

namespace {

uint64_t xorshift64star(uint64_t& state) noexcept {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545F4914F6CDD1DULL;
}

uint8_t first_set_bit(uint64_t mask) noexcept {
    return static_cast<uint8_t>(__builtin_ctzll(mask));
}

} // namespace

void NterpScoreboard::reset(uint64_t seed) noexcept {
    for (uint32_t s = 0; s < kNterpNumScoreboardSlots; ++s) {
        for (uint32_t i = 0; i < counts[s]; ++i) {
            queues[s][i] = {};
        }
        counts[s] = 0;
    }
    reorder_seed = seed;
    retired_ops = 0;
}

uint8_t NterpScoreboard::pending_mask() const noexcept {
    uint8_t mask = 0;
    for (uint32_t s = 0; s < kNterpNumScoreboardSlots; ++s) {
        if (counts[s] > 0) mask |= static_cast<uint8_t>(1u << s);
    }
    return mask;
}

NterpScoreboardStatus NterpScoreboard::check_hazard(uint64_t read_mask,
                                                    uint64_t write_mask,
                                                    uint64_t consumer_pc) const noexcept {
    for (uint32_t s = 0; s < kNterpNumScoreboardSlots; ++s) {
        for (uint32_t i = 0; i < counts[s]; ++i) {
            const NterpScoreboardOp& op = queues[s][i];
            const uint64_t raw = op.write_regs_mask & read_mask;
            if (raw != 0) {
                return {false, NterpHazardKind::RAW, static_cast<uint8_t>(s),
                        first_set_bit(raw), op.producer_pc, consumer_pc};
            }
            const uint64_t war = op.read_regs_mask & write_mask;
            if (war != 0) {
                return {false, NterpHazardKind::WAR, static_cast<uint8_t>(s),
                        first_set_bit(war), op.producer_pc, consumer_pc};
            }
            const uint64_t waw = op.write_regs_mask & write_mask;
            if (waw != 0) {
                return {false, NterpHazardKind::WAW, static_cast<uint8_t>(s),
                        first_set_bit(waw), op.producer_pc, consumer_pc};
            }
        }
    }
    return {};
}

bool NterpScoreboard::issue(NterpWarpState& warp, uint8_t slot, NterpScoreboardOp op) noexcept {
    if (slot >= kNterpNumScoreboardSlots || counts[slot] >= kNterpMaxOpsPerSlot) {
        return false;
    }
    queues[slot][counts[slot]++] = std::move(op);
    warp.scoreboard_pending |= (1u << slot);
    return true;
}

void NterpScoreboard::wait(NterpWarpState& warp, uint8_t wait_mask) noexcept {
    auto pop_slot = [&](uint32_t s) {
        NterpScoreboardOp op = std::move(queues[s][0]);
        for (uint32_t i = 1; i < counts[s]; ++i) {
            queues[s][i - 1] = std::move(queues[s][i]);
        }
        queues[s][counts[s] - 1] = {};
        --counts[s];
        if (counts[s] == 0) {
            warp.scoreboard_pending &= ~(1u << s);
        }
        if (op.on_retire) {
            op.on_retire();
        }
        ++retired_ops;
    };

    if (reorder_seed == 0) {
        // Strict deterministic slot-order FIFO
        for (uint32_t s = 0; s < kNterpNumScoreboardSlots; ++s) {
            if (!(wait_mask & (1u << s))) continue;
            while (counts[s] > 0) {
                pop_slot(s);
            }
        }
        return;
    }

    // Reorder fuzz mode: randomly interleave across distinct slots while keeping each slot FIFO
    for (;;) {
        uint32_t ready[kNterpNumScoreboardSlots];
        uint32_t n_ready = 0;
        for (uint32_t s = 0; s < kNterpNumScoreboardSlots; ++s) {
            if ((wait_mask & (1u << s)) && counts[s] > 0) {
                ready[n_ready++] = s;
            }
        }
        if (n_ready == 0) break;
        uint32_t pick = static_cast<uint32_t>(xorshift64star(reorder_seed) % n_ready);
        pop_slot(ready[pick]);
    }
}

} // namespace nterp
