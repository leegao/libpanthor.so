#pragma once
#include "nterp/nterp.h"
#include "nterp/nterp_gfx.h"
#include "vulkend/vulkend.h"
#include <cstdint>
#include <vector>

namespace nterp {

inline constexpr uint64_t kNterpGfxPosBufVaBase  = 0x00FF000000000000ULL;
inline constexpr uint64_t kNterpGfxVaryBufVaBase = 0x00FE000000000000ULL;
inline constexpr uint64_t kNterpGfxBufVaRange    = 0x0000000004000000ULL; /* 64 MiB */

/**
 * Per-stage graphics execution context passed into NterpVulkendAdapter::execute_graphics_warp().
 * Decouples Valhall graphics instruction execution (LD_ATTR, LEA_BUF_IMM, LD_VAR_BUF_IMM,
 * LD_VAR_SPECIAL, ATEST, BLEND, LD_TILE, ST_TILE, DISCARD, ZS_EMIT) from CSF queue state.
 */
struct NterpGfxStageCtx {
    enum class Stage : uint8_t {
        POSITION = 0,
        VARYING = 1,
        FRAGMENT = 2,
    };

    Stage stage = Stage::POSITION;

    /* Synthetic host-backed vertex output buffers for hardware virtual tables 60/61. */
    std::vector<uint8_t> *pos_buf = nullptr;
    std::vector<uint8_t> *vary_buf = nullptr;
    uint32_t vary_stride = 0;

    /* Fragment 2x2 quad state (lanes 0..3). */
    const NterpQuadContext *quad = nullptr;
    uint32_t tri_vidx[3] = {0, 0, 0};
    bool front_facing = true;
    uint32_t sample_mask = 0xFFFFu;
    bool alpha_to_coverage = false;

    /* Render target color/blend state (up to 8 RTs, 4 lanes per quad). */
    uint32_t rt_count = 1;
    uint32_t rt_internal_fmt[8] = {};
    NterpBlendState rt_blend[8] = {};
    const struct NterpDecodedShader *rt_blend_shader[8] = {};
    uint64_t rt_blend_shader_va[8] = {};
    bool in_blend_shader = false;
    NterpVec4 rt_color[8][4] = {};
    uint32_t rt_raw[8][4][4] = {};
    uint8_t rt_written[8] = {};
    uint8_t rt_is_raw[8] = {};

    /* Fragment Z/S and discard outputs (lanes 0..3). */
    float frag_depth[4] = {};
    uint8_t frag_stencil[4] = {};
    uint8_t frag_zs_emitted = 0;
    uint8_t discard_mask = 0;
};

/** Pre-decoded Valhall shader binary to avoid re-decoding per vertex/quad. */
struct NterpDecodedShader {
    uint8_t arch = 11u;
    std::vector<NterpInsn> insns;
};

/**
 * Direct software execution adapter bridging src/nterp into src/vulkend's
 * vulkend_shader_provider_ops_t::execute_direct callback and the live CSF
 * graphics pipeline (RUN_IDVS / RUN_FULLSCREEN -> RUN_FRAGMENT).
 */
struct NterpDirtyRange {
    uint64_t va_start = 0;
    uint64_t va_end = 0; /* exclusive, page-aligned */
};

struct NterpVulkendAdapter {
    uint64_t dispatches_executed = 0;
    uint64_t warps_executed = 0;
    uint64_t instructions_executed = 0;
    NterpFault last_fault = NTERP_FAULT_NONE;
    uint64_t last_fault_pc = 0;
    uint64_t last_fault_va = 0;
    uint64_t wls_base_va = 0;
    uint64_t tls_base_va = 0;
    uint32_t tls_stride_bytes = 0;
    uint64_t scoreboard_fuzz_seed = 0;
    uint64_t scoreboard_retirements = 0;
    std::vector<NterpDirtyRange> dirty_ranges;
    bool dirty_ranges_overflowed = false;

    void record_dirty_range(uint64_t va, size_t len) noexcept;

    int execute_dispatch(const vulkend_dispatch_ctx_t *dispatch) noexcept;

    /** Decodes a Valhall shader once for reuse across many vertices or fragment quads. */
    int decode_shader(const uint8_t *code, size_t code_bytes, uint8_t arch,
                      NterpDecodedShader *out_shader) noexcept;

    /** Executes one pre-initialized graphics warp (position, varying, or fragment quad). */
    int execute_graphics_warp(const vulkend_dispatch_ctx_t *dispatch,
                              const NterpDecodedShader &shader,
                              NterpWarpState &warp,
                              NterpGfxStageCtx *gfx_ctx) noexcept;

    /** Invalidates thread-local SRT, texture, and sampler descriptor caches across draws/dispatches. */
    static void invalidate_descriptor_caches() noexcept;

    /** Executes a vulkend_graphics_pass_t directly in software for interpreter/lockstep modes. */
    int execute_graphics_pass(struct vulkend_mem *mem,
                              const struct vulkend_graphics_pass *pass) noexcept;
};

/** Returns a vulkend_shader_provider_ops_t bound to NterpVulkendAdapter::execute_dispatch. */
vulkend_shader_provider_ops_t nterp_make_vulkend_provider_ops() noexcept;

} // namespace nterp
