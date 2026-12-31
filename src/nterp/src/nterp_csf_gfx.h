#pragma once

#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"
#include "valhall_exec.h"

#include <array>
#include <cstdint>
#include <vector>

namespace nterp {

/**
 * Queues a CSF RUN_IDVS (0x06) draw command keyed by its tiler context VA (r40:r41).
 * Captures shader binaries, FAU, SRT, TSD, blend/depth-stencil descriptors, and draw parameters.
 */
bool nterp_csf_gfx_queue_idvs(const struct csffw_emu_state *st,
                              const MaliCsfGpuRunInfo *info,
                              const struct valhall_decoded_dispatch *dec,
                              struct vulkend_mem *mem,
                              int debug_log) noexcept;

/**
 * Queues a CSF RUN_FULLSCREEN (0x08) draw command keyed by its tiler context VA (r40:r41).
 */
bool nterp_csf_gfx_queue_fullscreen(const struct csffw_emu_state *st,
                                    const MaliCsfGpuRunInfo *info,
                                    const struct valhall_decoded_dispatch *dec,
                                    struct vulkend_mem *mem,
                                    int debug_log) noexcept;

/**
 * Executes a CSF RUN_FRAGMENT (0x07) render pass for the Framebuffer Descriptor at fbd_va.
 * Replays all draws queued against fbp.tiler_va, rasterizing triangles/fullscreen quads via
 * NterpVulkendAdapter, and writes back active color and depth/stencil targets to guest memory.
 * Falls back to fast-path RTD clear when no draws were queued for fbp.tiler_va.
 */
bool nterp_csf_gfx_exec_fragment(struct vulkend_mem *mem,
                                 uint32_t as_nr,
                                 uint64_t fbd_va,
                                 int debug_log) noexcept;

/**
 * Fast path for zero-draw, shader-free linear clear / load-only no-op fragment passes.
 * Returns true if the pass was completely handled without invoking software nterp.
 */
bool nterp_csf_gfx_try_fast_clear(struct vulkend_mem *mem,
                                  uint32_t as_nr,
                                  uint64_t fbd_va) noexcept;

struct PreparedVulkendGfxPass {
    uint64_t tiler_va = 0;
    bool has_draws = false;
    bool consume_tiler = true;
    std::vector<vulkend_graphics_pass_t> passes;
    std::vector<std::vector<uint8_t>> vs_codes;
    std::vector<std::vector<uint8_t>> vary_codes;
    std::vector<std::vector<uint8_t>> fs_codes;
    std::vector<std::array<std::vector<uint8_t>, 8>> blend_codes;
    std::vector<std::array<uint32_t, 256>> vs_faus;
    std::vector<std::array<uint32_t, 256>> vs_vary_faus;
    std::vector<std::array<uint32_t, 256>> fs_faus;
    std::vector<std::vector<float>> host_vbs;
    std::vector<vulkend_vertex_binding_t> vbinds;
    std::vector<std::vector<vulkend_vertex_binding_t>> multi_vbinds;
    std::vector<std::vector<vulkend_vertex_attr_t>> vattrs;
    std::vector<std::vector<vulkend_texture_desc_t>> tex_descs;
    std::vector<std::vector<vulkend_sampler_desc_t>> samp_descs;
};

/**
 * Translates queued RUN_IDVS / RUN_FULLSCREEN draws and FBD/RTD state at fbd_va
 * into canonical vulkend_graphics_pass_t records without consuming the tiler queue.
 * Returns true if at least one draw was prepared for vulkend_exec_graphics().
 */
bool nterp_csf_gfx_prepare_vulkend(struct vulkend_mem *mem,
                                   uint32_t as_nr,
                                   uint64_t fbd_va,
                                   PreparedVulkendGfxPass *out,
                                   int debug_log) noexcept;

/**
 * Prepares a zero-draw FBD clear pass (color and/or depth/stencil, linear/U-interleaved/AFBC)
 * as a `clear_only` vulkend_graphics_pass_t. Sets `*out_is_noop = true` if no attachment clears.
 */
bool nterp_csf_gfx_prepare_vulkend_clear_only(struct vulkend_mem *mem,
                                              uint32_t as_nr,
                                              uint64_t fbd_va,
                                              PreparedVulkendGfxPass *out,
                                              bool *out_is_noop,
                                              int debug_log) noexcept;

/**
 * RAII thread-local quad stride guard for strided graphics lockstep verification.
 * When stride > 1, nterp_csf_gfx_exec_fragment() only rasterizes 2x2 quads where
 * ((qx >> 1) % stride == 0) && ((qy >> 1) % stride == 0), preserving exact 2x2
 * quad derivatives (dFdx/dFdy) while bounding software rasterization cost.
 */
class ScopedLockstepQuadStride {
public:
    explicit ScopedLockstepQuadStride(uint32_t stride) noexcept;
    ~ScopedLockstepQuadStride() noexcept;
    ScopedLockstepQuadStride(const ScopedLockstepQuadStride &) = delete;
    ScopedLockstepQuadStride &operator=(const ScopedLockstepQuadStride &) = delete;
private:
    uint32_t prev_stride_;
};

/** Consumes queued draws for tiler_va after vulkend_exec_graphics() succeeds. */
void nterp_csf_gfx_consume_tiler_queue(uint64_t tiler_va) noexcept;

/** Discards any pending queued draws (used by unit tests between isolated runs). */
void nterp_csf_gfx_clear_queues() noexcept;

/** P8.1: Guest shader byte cache diagnostics and test helpers. */
void nterp_gfx_shader_cache_stats(uint64_t *out_hits, uint64_t *out_misses) noexcept;
void nterp_gfx_shader_cache_reset() noexcept;
size_t nterp_scan_gfx_shader_cached(struct vulkend_mem *mem, uint32_t as_nr, uint64_t shader_va,
                                    std::vector<uint8_t> &out_code, uint64_t *out_hash = nullptr) noexcept;


/** Opt-in shader tap when PANTHOR_FUZZ_TAP_DIR is set (zero-overhead no-op otherwise). */
void nterp_fuzz_tap_dump_shader(const char *stage,
                                uint8_t gpu_arch,
                                const uint8_t *code,
                                size_t code_bytes,
                                const uint32_t *fau_words,
                                uint32_t fau_count) noexcept;

void nterp_fuzz_tap_dump_graphics_pair(uint8_t gpu_arch,
                                       const uint8_t *vs_code,
                                       size_t vs_bytes,
                                       const uint8_t *fs_code,
                                       size_t fs_bytes) noexcept;

} // namespace nterp
