#pragma once

#include "vulkend/vulkend_mem.h"
#include "valhall_exec.h"

#include <cstdint>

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

/** Discards any pending queued draws (used by unit tests between isolated runs). */
void nterp_csf_gfx_clear_queues() noexcept;

} // namespace nterp
