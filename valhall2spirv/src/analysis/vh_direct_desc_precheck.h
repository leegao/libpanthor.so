#pragma once

#include "frontend/vh_cfg.h"
#include "lower/vh_gfx_lower.h"

#include <cstdint>
#include <vector>

namespace v2s {

/**
 * Classification returned by the fast-pass direct-descriptor pre-check.
 *
 * Determines whether a decoded Valhall shader can bypass PhysicalStorageBuffer64
 * BDA emulation entirely and lower directly onto native Vulkan descriptors
 * (Set 1 StorageBuffers for FAU-keyed LD_PKA buffers, Set 2 SampledImage/Sampler
 * arrays for TEX_SINGLE/DUAL/FETCH, and native Input locations for LD_ATTR_IMM).
 */
enum class VhDirectDescTier : uint8_t {
    FullBdaFallback = 0u,
    HybridDirect = 1u,
    ZeroBdaDirect = 2u,
    PureAluNoMem = 3u,
};

/**
 * Maps a single compile-time FAU-keyed LD_PKA resource handle `(fau_page, fau_src)`
 * to a deterministic Set 1 StorageBuffer binding slot.
 */
struct VhDirectPkaSlot {
    uint8_t fau_page = 0u;
    uint8_t fau_src = 0u;
    uint16_t fau_word_idx = 0u;
    uint32_t ssbo_binding = 0u;
    uint32_t load_count = 0u;
};

/**
 * Result of the O(N) fast-pass pre-check over a shader's primary (and optional
 * secondary) decoded Valhall CFG.
 */
struct VhDirectDescPlan {
    VhDirectDescTier tier = VhDirectDescTier::FullBdaFallback;
    bool eligible_direct_pka = false;
    bool eligible_direct_tex = false;
    bool eligible_direct_attr = false;
    bool needs_bda = true;
    uint32_t used_direct_ssbo_mask = 0u;
    std::vector<VhDirectPkaSlot> pka_slots;
    std::vector<uint16_t> pka_off_fau_words;
    bool pka_off_fau_overflow = false;

    uint32_t pka_total = 0u;
    uint32_t pka_fau = 0u;
    uint32_t pka_dynamic = 0u;
    uint32_t tex_direct_ops = 0u;
    uint32_t tex_bda_only_ops = 0u;
    uint32_t attr_imm_ops = 0u;
    uint32_t attr_dyn_ops = 0u;
    uint32_t idvs_buf_ops = 0u;
    uint32_t raw_load_ops = 0u;
    uint32_t raw_store_ops = 0u;
    uint32_t atomic_ops = 0u;

    /** Looks up the assigned Set 1 binding for `(fau_page, fau_src, fau_word_offset)`, or -1 if unmapped. */
    int32_t find_pka_binding(uint8_t fau_page, uint8_t fau_src,
                             uint32_t fau_word_offset = 0u) const noexcept;
};

/**
 * Runs a single-pass O(N) static pre-check over `primary_cfg` (and optional
 * `secondary_cfg`) to determine whether BDA emulation can be avoided in favor
 * of direct Vulkan descriptor lowering.
 *
 * `max_direct_ssbos` caps the number of Set 1 StorageBuffer bindings available
 * for FAU-keyed LD_PKA handles (clamped to [0, 16]).
 * `secondary_fau_offset` is the FAU word base offset applied to `secondary_cfg`
 * (e.g. `idvs_vary_fau_offset_words` for stitched IDVS vertex varying shaders).
 */
VhDirectDescPlan vh_run_direct_desc_precheck(const VhCfg &primary_cfg,
                                             const VhCfg *secondary_cfg,
                                             VhShaderStage stage,
                                             uint32_t max_direct_ssbos,
                                             uint32_t secondary_fau_offset = 0u) noexcept;

}  // namespace v2s
