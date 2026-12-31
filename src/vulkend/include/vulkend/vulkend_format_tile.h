#ifndef VULKEND_FORMAT_TILE_H
#define VULKEND_FORMAT_TILE_H

#include "vulkend/vulkend_faults.h"

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES 1
#endif
#include <vulkan/vulkan.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Mali CSF v10+ Block Format (specs/csf/v10.xml :: Block Format). */
typedef enum vulkend_block_format {
    VULKEND_BLOCK_NO_WRITE = 0,
    VULKEND_BLOCK_TILED_U_INTERLEAVED = 1,
    VULKEND_BLOCK_LINEAR = 2,
    VULKEND_BLOCK_INTERLEAVED_64K = 8,
    VULKEND_BLOCK_AFBC = 12,
    VULKEND_BLOCK_AFBC_TILED = 13,
} vulkend_block_format_t;

/** AFBC superblock geometry (specs/csf/v10.xml :: AFBC Superblock Size). */
typedef enum vulkend_afbc_sb_size {
    VULKEND_AFBC_SB_16X16 = 0,
    VULKEND_AFBC_SB_32X8  = 1,
    VULKEND_AFBC_SB_64X4  = 2,
} vulkend_afbc_sb_size_t;

/** AFRC paging tile byte size (specs/csf/v10.xml :: AFRC Block Size). */
typedef enum vulkend_afrc_block_size {
    VULKEND_AFRC_BS_16 = 4,
    VULKEND_AFRC_BS_24 = 5,
    VULKEND_AFRC_BS_32 = 6,
} vulkend_afrc_block_size_t;

typedef struct vulkend_format_info {
    uint16_t mali_format;      /* specs/csf/v10.xml :: Format value */
    VkFormat vk_format;        /* Exact Vulkan format (never silent RGBA8 fallback) */
    uint8_t  bytes_per_block;  /* Bytes per pixel (uncompressed) or compressed block */
    uint8_t  block_w;          /* 1 for uncompressed; 4/5/6/8/10/12 for compressed */
    uint8_t  block_h;
    bool     is_compressed;
    bool     is_depth;
    bool     is_stencil;
    bool     is_srgb;
    const char *name;
} vulkend_format_info_t;

/**
 * Maps a Mali CSF hardware Format enum (specs/csf/v10.xml) + optional sRGB flag
 * to exact Vulkan format and block metadata.
 * Returns VULKEND_FAULT_NONE on success or VULKEND_FAULT_DATA_INVALID if unmapped.
 */
vulkend_fault_kind_t vulkend_lookup_mali_format(uint16_t mali_format,
                                                bool srgb,
                                                vulkend_format_info_t *out);

/** Returns the total number of distinct Mali format codes supported by the table. */
size_t vulkend_supported_format_count(void);

/**
 * Returns the 0..255 byte-element index inside a Mali 16x16 U-interleaved (Morton) tile
 * for local pixel coordinates (lx, ly) in [0..15]x[0..15].
 */
uint32_t vulkend_morton_16x16_index(uint32_t lx, uint32_t ly);

/**
 * Parameterized Mali 16x16 U-interleaved (Morton) detile & retile for 1, 2, 4, 8, 16 Bpp.
 * Supports non-PoT width/height and arbitrary linear_row_stride >= width * bpp.
 */
vulkend_fault_kind_t vulkend_morton_detile(const uint8_t *tiled_src,
                                           size_t tiled_size,
                                           uint8_t *linear_dst,
                                           size_t linear_size,
                                           uint32_t width,
                                           uint32_t height,
                                           uint32_t bpp,
                                           uint32_t linear_row_stride);

vulkend_fault_kind_t vulkend_morton_retile(const uint8_t *linear_src,
                                           size_t linear_size,
                                           uint8_t *tiled_dst,
                                           size_t tiled_size,
                                           uint32_t width,
                                           uint32_t height,
                                           uint32_t bpp,
                                           uint32_t linear_row_stride);

/**
 * Strided 16x16 U-interleaved (Morton) detile/retile supporting padded tile-row strides
 * (guest_row_stride >= tiles_x * 256 * bpp; falls back to packed tiles_x * 256 * bpp when 0
 * or smaller than the packed row pitch).
 */
vulkend_fault_kind_t vulkend_morton_detile_strided(const uint8_t *tiled_src,
                                                   size_t tiled_size,
                                                   uint8_t *linear_dst,
                                                   size_t linear_size,
                                                   uint32_t width,
                                                   uint32_t height,
                                                   uint32_t bpp,
                                                   uint32_t tiled_row_stride,
                                                   uint32_t linear_row_stride);

vulkend_fault_kind_t vulkend_morton_retile_strided(const uint8_t *linear_src,
                                                   size_t linear_size,
                                                   uint8_t *tiled_dst,
                                                   size_t tiled_size,
                                                   uint32_t width,
                                                   uint32_t height,
                                                   uint32_t bpp,
                                                   uint32_t linear_row_stride,
                                                   uint32_t tiled_row_stride);

/**
 * Mali Valhall Interleaved 64k (clump_ord == 8) tile dimensions and pixel addressing.
 * Returns true for supported power-of-two bpp (1, 2, 4, 8, 16) with 64 KiB tiles:
 *   bpp=1: 256x256, bpp=2: 256x128, bpp=4: 128x128, bpp=8: 128x64, bpp=16: 64x64.
 */
bool vulkend_interleaved_64k_tile_dims(uint32_t bpp, uint32_t *out_w, uint32_t *out_h);
uint32_t vulkend_interleaved_64k_pixel_index(uint32_t lx, uint32_t ly, uint32_t bpp);

vulkend_fault_kind_t vulkend_interleaved_64k_detile(const uint8_t *tiled_src,
                                                    size_t tiled_size,
                                                    uint8_t *linear_dst,
                                                    size_t linear_size,
                                                    uint32_t width,
                                                    uint32_t height,
                                                    uint32_t bpp,
                                                    uint32_t tiled_row_stride,
                                                    uint32_t linear_row_stride);

vulkend_fault_kind_t vulkend_interleaved_64k_retile(const uint8_t *linear_src,
                                                    size_t linear_size,
                                                    uint8_t *tiled_dst,
                                                    size_t tiled_size,
                                                    uint32_t width,
                                                    uint32_t height,
                                                    uint32_t bpp,
                                                    uint32_t linear_row_stride,
                                                    uint32_t tiled_row_stride);

/** AFBC v1.0-v1.3 configuration flags. */
typedef struct vulkend_afbc_desc {
    uint32_t width;
    uint32_t height;
    uint32_t bpp;                      /* 1, 2, 3, 4, 8, or 16 bytes per pixel */
    vulkend_afbc_sb_size_t sb_size;    /* 16x16, 32x8, or 64x4 */
    bool ytr;                          /* YUV-like reversible color transform (Y=G, U=R-G, V=B-G) */
    bool split_block;                  /* Split-block mode */
    bool tiled_headers;                /* 8x8 tiled superblock header layout */
} vulkend_afbc_desc_t;

/** Diagnostic summary from pre-flight AFBC header validation. */
typedef struct vulkend_afbc_hdr_diag {
    uint32_t first_bad_sbx;
    uint32_t first_bad_sby;
    uint32_t first_bad_poff;
    uint32_t first_bad_sb_bytes;
    size_t body_off;
    size_t bound_bytes;
    uint32_t reason; /* 0=ok, 1=invalid_desc_or_hdr, 2=poff_below_body, 3=poff_exceeds_bound */
} vulkend_afbc_hdr_diag_t;

/**
 * Unified guest surface layout descriptor for byte-size calculation and tile/detile helpers.
 */
typedef struct vulkend_surface_layout {
    vulkend_block_format_t block_format;
    uint32_t width;
    uint32_t height;
    uint32_t bpp;
    uint32_t guest_row_stride; /* Linear row stride, tiled tile-row stride, or AFBC body offset */
    vulkend_afbc_desc_t afbc;  /* Populated when block_format is AFBC or AFBC_TILED */
} vulkend_surface_layout_t;

/** Computes the guest byte footprint required for a surface with the given layout. */
size_t vulkend_surface_guest_byte_size(const vulkend_surface_layout_t *layout);

/** Computes header byte size and total buffer byte size for an uncompressed AFBC surface. */
vulkend_fault_kind_t vulkend_afbc_calc_layout(const vulkend_afbc_desc_t *desc,
                                              size_t *out_header_bytes,
                                              size_t *out_body_offset,
                                              size_t *out_total_bytes);

/**
 * Validates all superblock headers in an AFBC header buffer against an authoritative
 * surface size bound (e.g., Valhall AFBC Plane word 1 `Size` or mapped guest VA extent)
 * before allocating or reading the body. Computes the exact minimum byte length
 * (`out_required_bytes >= body_off`) needed to decode every referenced superblock payload.
 */
vulkend_fault_kind_t vulkend_afbc_validate_headers(const vulkend_afbc_desc_t *desc,
                                                   const uint8_t *hdr_buf,
                                                   size_t hdr_size,
                                                   size_t max_surface_bytes,
                                                   size_t *out_required_bytes,
                                                   vulkend_afbc_hdr_diag_t *out_diag);

/**
 * Encodes linear pixels into an AFBC v1.2+ buffer (solid-color superblocks when uniform,
 * uncompressed 4x4 subblocks otherwise, with optional YTR and 8x8 tiled headers).
 */
vulkend_fault_kind_t vulkend_afbc_encode(const vulkend_afbc_desc_t *desc,
                                         const uint8_t *linear_src,
                                         uint32_t linear_row_stride,
                                         uint8_t *afbc_dst,
                                         size_t afbc_dst_size);

/* Same as vulkend_afbc_encode(), with explicit control over fast (uncompressed/constant-only)
 * subblock encoding regardless of VULKEND_AFBC_FAST_ENCODE. */
vulkend_fault_kind_t vulkend_afbc_encode_ex(const vulkend_afbc_desc_t *desc,
                                            const uint8_t *linear_src,
                                            uint32_t linear_row_stride,
                                            uint8_t *afbc_dst,
                                            size_t afbc_dst_size,
                                            bool allow_fast);

/**
 * Budget-aware AFBC encoder: delta-compresses subblocks only until the output fits
 * within max_total_bytes (saving the required delta vs worst-case uncompressed size),
 * then emits fast uncompressed (sz_code=1) subblocks for the remainder of the surface.
 * Respects VULKEND_AFBC_FAST_ENCODE=0 to force full delta compression.
 */
vulkend_fault_kind_t vulkend_afbc_encode_bounded(const vulkend_afbc_desc_t *desc,
                                                 const uint8_t *linear_src,
                                                 uint32_t linear_row_stride,
                                                 uint8_t *afbc_dst,
                                                 size_t afbc_dst_size,
                                                 size_t max_total_bytes);

/**
 * Decodes an AFBC v1.0-v1.3 buffer (solid-color, uncompressed, and delta-compressed subblocks,
 * with optional YTR and 8x8 tiled headers) into a linear buffer.
 * Returns VULKEND_FAULT_DATA_INVALID on corrupt/out-of-bounds superblock headers or payloads.
 */
vulkend_fault_kind_t vulkend_afbc_decode(const vulkend_afbc_desc_t *desc,
                                         const uint8_t *afbc_src,
                                         size_t afbc_src_size,
                                         uint8_t *linear_dst,
                                         uint32_t linear_row_stride);

/** Returns the 16-byte superblock header slot index for (sbx, sby) with optional 8x8 tiled headers. */
uint32_t vulkend_afbc_header_index(uint32_t sbx,
                                   uint32_t sby,
                                   uint32_t sb_cols,
                                   bool tiled_headers);

/**
 * Queries a 4x4 subblock's size code, byte offset within the superblock body, and stored byte length
 * from a 16-byte AFBC superblock header.
 */
vulkend_fault_kind_t vulkend_afbc_subblock_info(const uint8_t hdr[16],
                                                uint32_t sub_idx,
                                                uint32_t bpp,
                                                uint32_t *out_sz_code,
                                                uint32_t *out_sub_offset,
                                                uint32_t *out_sub_bytes);

/**
 * Decodes a single AFBC 4x4 subblock (zero, uncompressed, or delta-compressed) into 16 row-major
 * pixels in out_4x4 (must hold at least 16 * bpp bytes), applying inverse YTR when requested.
 */
vulkend_fault_kind_t vulkend_afbc_decode_subblock(uint32_t sz_code,
                                                  const uint8_t *sub_data,
                                                  size_t sub_size,
                                                  uint32_t bpp,
                                                  bool ytr,
                                                  uint8_t *out_4x4);

/** AFRC layout descriptor (specs/csf/v10.xml :: AFRC Format / AFRC Block Size). */
typedef struct vulkend_afrc_desc {
    uint32_t width;
    uint32_t height;
    uint8_t  afrc_format;                  /* specs/csf/v10.xml :: AFRC Format */
    vulkend_afrc_block_size_t block_size;  /* 16, 24, or 32 bytes per 4x4 coding unit */
} vulkend_afrc_desc_t;

vulkend_fault_kind_t vulkend_afrc_calc_layout(const vulkend_afrc_desc_t *desc,
                                              uint32_t *out_cu_bytes,
                                              uint32_t *out_tiles_x,
                                              uint32_t *out_tiles_y,
                                              size_t *out_total_bytes);

vulkend_fault_kind_t vulkend_afrc_decode(const vulkend_afrc_desc_t *desc,
                                         const uint8_t *afrc_src,
                                         size_t afrc_src_size,
                                         uint8_t *linear_dst,
                                         uint32_t linear_row_stride);


/** YCbCr multi-planar layout for vulkend_ycbcr_to_rgba8. */
typedef enum vulkend_ycbcr_layout {
    VULKEND_YCBCR_NV12 = 0, /* 2-plane 4:2:0: Y plane + interleaved UV plane */
    VULKEND_YCBCR_I420 = 1, /* 3-plane 4:2:0: Y plane + U plane + V plane */
} vulkend_ycbcr_layout_t;

/**
 * Decodes an ETC2 RGB8 (8 bytes/block) or ETC2 RGBA8 (16 bytes/block, EAC alpha + ETC2 RGB8)
 * 4x4 block-compressed texture into linear RGBA8 pixels (width * 4 bytes per row).
 */
vulkend_fault_kind_t vulkend_decode_etc2_rgba8(const uint8_t *etc2_src,
                                               size_t etc2_size,
                                               uint32_t width,
                                               uint32_t height,
                                               bool has_alpha,
                                               uint8_t *rgba_dst,
                                               uint32_t dst_row_stride);

/**
 * Converts a multi-planar 4:2:0 YCbCr surface (NV12 or I420) into linear RGBA8 pixels.
 * bt709 selects BT.709 matrix (false = BT.601); full_range selects [0..255] vs [16..235/240].
 */
vulkend_fault_kind_t vulkend_ycbcr_to_rgba8(vulkend_ycbcr_layout_t layout,
                                            uint32_t width,
                                            uint32_t height,
                                            const uint8_t *y_plane,
                                            uint32_t y_stride,
                                            const uint8_t *u_or_uv_plane,
                                            uint32_t uv_stride,
                                            const uint8_t *v_plane,
                                            uint32_t v_stride,
                                            bool bt709,
                                            bool full_range,
                                            uint8_t *rgba_dst,
                                            uint32_t dst_row_stride);

#ifdef __cplusplus
}
#endif

#endif /* VULKEND_FORMAT_TILE_H */
