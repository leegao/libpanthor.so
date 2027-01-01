#pragma once
#include "nterp/nterp.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "nterp/nterp_warp.h"
#include "vulkend/vulkend.h"
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace nterp {

struct SrtCache {
    static constexpr size_t kCap = 16u;
    uint32_t keys[kCap];
    uint64_t vals[kCap];
    uint32_t strides[kCap];
    uint8_t  valid[kCap];
    SrtCache() noexcept { std::memset(valid, 0, sizeof(valid)); }
};

/** Returns the current thread-local descriptor cache invalidation epoch. */
uint64_t nterp_desc_cache_epoch() noexcept;

/** Bumps the thread-local descriptor cache epoch to invalidate SRT/tex/sampler caches. */
void nterp_bump_desc_cache_epoch() noexcept;

/** Resolves a Mali Shader Resource Table (SRT) buffer descriptor virtual address and optional stride.
 *  For Buffer Type == 3 (Structure, Type == 9), *out_stride receives desc[4] (element stride in bytes);
 *  for Simple buffers (Buffer Type == 1) and direct table-62 lookups, *out_stride is 1. */
uint64_t resolve_srt_buffer_va(const vulkend_dispatch_ctx_t *dispatch,
                               SrtCache *cache,
                               uint32_t table_idx,
                               uint32_t entry_idx,
                               uint32_t *out_stride = nullptr) noexcept;

/** Returns bytes-per-pixel for a 22-bit Mali pixel format code. */
uint32_t mali_pixel_fmt_bpp(uint32_t fmt22, uint32_t stride_hint) noexcept;

/** Unpacks a raw Mali pixel payload into 4x 32-bit RGBA staging registers. */
void unpack_mali_pixel(uint32_t fmt22, const uint8_t *in_buf, uint32_t bpp,
                       uint32_t out_rgba[4], bool *out_is_float) noexcept;

/** Packs 4x 32-bit RGBA staging registers into a raw Mali pixel payload. */
void pack_mali_pixel(uint32_t fmt22, uint32_t reg_fmt, const uint32_t in_rgba[4],
                     uint32_t bpp, uint8_t out_buf[16]) noexcept;

/** Resolves LEA_TEX / LEA_TEX_IMM texel byte address and format conversion descriptor. */
bool resolve_lea_tex_addr(const vulkend_dispatch_ctx_t *dispatch,
                          uint32_t table_idx, uint32_t tex_idx,
                          uint32_t coord_x, uint32_t coord_y, uint32_t coord_zw,
                          uint64_t *out_va, uint32_t *out_cvt) noexcept;

/** Executes TEX_FETCH, TEX_SINGLE, or TEX_GATHER across all active lanes of a warp. */
bool exec_tex_op(NterpWarpState &warp,
                 const NterpInsn &insn,
                 uint16_t eval_op,
                 const vulkend_dispatch_ctx_t *dispatch,
                 const NterpGfxStageCtx *gfx_ctx = nullptr) noexcept;

/** Executes LD_TEX / LD_TEX_IMM across all active lanes of a warp. */
bool exec_ld_tex_op(NterpWarpState &warp,
                    const NterpInsn &insn,
                    bool is_imm,
                    const vulkend_dispatch_ctx_t *dispatch,
                    NterpFault *out_fault,
                    uint64_t *out_fault_va) noexcept;

/** Writes into synthetic graphics position/varying host buffers when VA matches virtual tables 60/61. */
bool gfx_buf_try_write(NterpGfxStageCtx *gfx_ctx,
                       uint64_t va,
                       const void *data,
                       size_t size) noexcept;

/** Reads from synthetic graphics position/varying host buffers when VA matches virtual tables 60/61. */
bool gfx_buf_try_read(const NterpGfxStageCtx *gfx_ctx,
                      uint64_t va,
                      void *out,
                      size_t size) noexcept;

/** Resolves a vertex attribute descriptor VA, 22-bit format conversion word, and BPP. */
bool resolve_attr_addr(const vulkend_dispatch_ctx_t *dispatch,
                       SrtCache *srt_cache,
                       uint32_t attr_tbl, uint32_t attr_idx,
                       uint32_t vert_idx, uint32_t inst_idx,
                       uint64_t *out_va, uint32_t *out_cvt,
                       uint32_t *out_bpp,
                       bool *out_is_synth = nullptr,
                       uint32_t *out_synth_val = nullptr) noexcept;

} // namespace nterp
