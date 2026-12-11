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

/** AFBC v1.0-v1.3 configuration flags. */
typedef struct vulkend_afbc_desc {
    uint32_t width;
    uint32_t height;
    uint32_t bpp;                      /* 1, 2, 3, or 4 bytes per pixel */
    vulkend_afbc_sb_size_t sb_size;    /* 16x16, 32x8, or 64x4 */
    bool ytr;                          /* YUV-like reversible color transform (Y=G, U=R-G, V=B-G) */
    bool split_block;                  /* Split-block mode */
    bool tiled_headers;                /* 8x8 tiled superblock header layout */
} vulkend_afbc_desc_t;

/** Computes header byte size and total buffer byte size for an uncompressed AFBC surface. */
vulkend_fault_kind_t vulkend_afbc_calc_layout(const vulkend_afbc_desc_t *desc,
                                              size_t *out_header_bytes,
                                              size_t *out_body_offset,
                                              size_t *out_total_bytes);

/**
 * Encodes linear pixels into an AFBC v1.2+ buffer (solid-color superblocks when uniform,
 * uncompressed 4x4 subblocks otherwise, with optional YTR and 8x8 tiled headers).
 */
vulkend_fault_kind_t vulkend_afbc_encode(const vulkend_afbc_desc_t *desc,
                                         const uint8_t *linear_src,
                                         uint32_t linear_row_stride,
                                         uint8_t *afbc_dst,
                                         size_t afbc_dst_size);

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

#ifdef __cplusplus
}
#endif

#endif /* VULKEND_FORMAT_TILE_H */
