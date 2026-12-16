#pragma once

#include "frontend/vh_cfg.h"
#include "ir/spv_module.h"
#include "lower/vh_combinators.h"

#include <vector>

namespace v2s {

struct VhSubgroupScanResult {
    bool uses_subgroup = false;
    bool uses_ballot = false;
    bool uses_shuffle = false;
};

/** Scans `cfg` to determine required GroupNonUniform capabilities and built-ins. */
VhSubgroupScanResult vh_scan_subgroup_usage(const VhCfg &cfg) noexcept;

/** Returns true if `insn` is a Milestone 5 subgroup instruction (`WMASK`, `CLPER`, `CLPER_OR`). */
bool vh_is_supported_subgroup(const VhInsn &insn) noexcept;

/**
 * Lowers Valhall subgroup instructions (`WMASK`, `CLPER`, `CLPER_OR`) to SPIR-V
 * GroupNonUniform operations (`OpGroupNonUniformBallot`, `OpGroupNonUniformShuffle`).
 */
class VhSubgroupLower {
public:
    VhSubgroupLower(SpvModule &mod, const VhSubgroupScanResult &scan, bool debug_symbols, bool is_fragment_stage = false, SpvId compute_local_idx = SpvId{0u}, uint32_t total_wg_threads = 0u);

    /** Declares `SubgroupLocalInvocationId` Input built-in and appends it to `out_interface`. */
    void declare_builtins(std::vector<SpvId> &out_interface);

    /** Lowers a single `VH_LDISP_SUBGROUP` instruction. */
    bool lower_insn(VhLowerCtx &ctx, const VhInsn &insn);

    /** Returns the declared `SubgroupLocalInvocationId` Input variable (or invalid if unused). */
    SpvId gl_subgroup_local_id() const noexcept { return gl_subgroup_local_id_; }

private:
    bool lower_wmask(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_clper(VhLowerCtx &ctx, const VhInsn &insn);
    SpvId load_subgroup_local_id();

    SpvModule &mod_;
    VhSubgroupScanResult scan_;
    bool debug_symbols_ = false;
    bool is_fragment_stage_ = false;
    SpvId gl_subgroup_local_id_{0u};
    SpvId gl_compute_local_idx_{0u};
    uint32_t total_wg_threads_ = 0u;
};

}  // namespace v2s
