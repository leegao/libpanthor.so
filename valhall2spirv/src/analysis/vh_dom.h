#pragma once

#include "frontend/vh_cfg.h"

#include <cstdint>
#include <vector>

namespace v2s {

struct VhNaturalLoop {
    uint32_t header = 0u;
    std::vector<uint32_t> latches;
    std::vector<uint32_t> body;   // Sorted ascending block IDs
    std::vector<uint32_t> exits;  // Sorted unique block IDs outside `body` targeted from inside `body`
    uint32_t parent_loop = UINT32_MAX;
    uint32_t depth = 0u;
};

/**
 * Pass 2A analysis results: Cooper-Harvey-Kennedy Dominator Tree,
 * Post-Dominator Tree, Natural Loops, and Irreducibility detection.
 */
struct VhDomInfo {
    uint32_t num_blocks = 0u;
    uint32_t virtual_exit = 0u;  // Sentinel ID == num_blocks

    std::vector<uint32_t> rpo_order;
    std::vector<int32_t> rpo_index;

    std::vector<int32_t> idom;
    std::vector<std::vector<uint32_t>> dom_children;
    std::vector<uint32_t> dom_tin;
    std::vector<uint32_t> dom_tout;

    std::vector<int32_t> ipdom;  // Size num_blocks + 1 (index virtual_exit == virtual_exit)
    std::vector<std::vector<uint32_t>> pdom_children;
    std::vector<uint32_t> pdom_tin;
    std::vector<uint32_t> pdom_tout;

    std::vector<VhNaturalLoop> loops;
    std::vector<int32_t> block_loop;  // Innermost loop index for each block, or -1
    bool is_irreducible = false;
    uint32_t synthetic_latches_inserted = 0u;

    /** Returns true iff block `a` dominates block `b` (reflexive: a == b is true). */
    bool dominates(uint32_t a, uint32_t b) const noexcept {
        if (a >= num_blocks || b >= num_blocks) return false;
        return dom_tin[a] <= dom_tin[b] && dom_tout[b] <= dom_tout[a];
    }

    /** Returns true iff block `a` post-dominates block `b` (a, b may be virtual_exit). */
    bool post_dominates(uint32_t a, uint32_t b) const noexcept {
        if (a > num_blocks || b > num_blocks) return false;
        return pdom_tin[a] <= pdom_tin[b] && pdom_tout[b] <= pdom_tout[a];
    }

    /** Returns true iff block `b` belongs to natural loop `loop_idx`. */
    bool in_loop(uint32_t b, uint32_t loop_idx) const noexcept;
};

/**
 * Computes Dominator Tree, Post-Dominator Tree (Cooper-Harvey-Kennedy),
 * Natural Loops, and Irreducibility status for `cfg`.
 */
void vh_compute_dom_info(const VhCfg &cfg, VhDomInfo &out);

/**
 * For any natural loop with more than one back-edge latch, inserts a synthetic
 * single-latch block so SPIR-V OpLoopMerge has a unique continue target, then
 * refreshes `dom`. Returns the number of synthetic latches inserted.
 */
uint32_t vh_insert_synthetic_latches(VhCfg &cfg, VhDomInfo &dom);

}  // namespace v2s
