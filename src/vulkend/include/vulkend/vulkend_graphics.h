#ifndef VULKEND_GRAPHICS_H
#define VULKEND_GRAPHICS_H

#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_faults.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VULKEND_MAX_COLOR_RTS        8U
#define VULKEND_MAX_GFX_TEXTURES    16U
#define VULKEND_MAX_GFX_SAMPLERS    16U
#define VULKEND_MAX_VERTEX_BINDINGS  8U
#define VULKEND_MAX_VERTEX_ATTRS    16U
#define VULKEND_MAX_STAGE_FAU_WORDS 256U

/** Per-RT color attachment + fixed-function blend description. */
typedef struct vulkend_color_rt {
    uint16_t mali_format;              /* specs/csf/v10.xml :: Format */
    bool srgb;
    vulkend_block_format_t block_format;
    vulkend_afbc_desc_t afbc_desc;     /* Used when block_format is AFBC / AFBC_TILED */
    uint64_t guest_va;                 /* Guest LPAE VA for load/store writeback */
    uint32_t row_stride;               /* Linear row stride in bytes (0 -> tight width * bpp) */

    VkAttachmentLoadOp load_op;
    VkAttachmentStoreOp store_op;
    float clear_color[4];

    /* Fixed-function blend state */
    bool blend_enable;
    VkColorComponentFlags write_mask;  /* 0 -> default RGBA (0xF) */
    VkBlendFactor src_color_factor;
    VkBlendFactor dst_color_factor;
    VkBlendOp color_blend_op;
    VkBlendFactor src_alpha_factor;
    VkBlendFactor dst_alpha_factor;
    VkBlendOp alpha_blend_op;
} vulkend_color_rt_t;

/** Stencil test/op state for front or back faces. */
typedef struct vulkend_stencil_op_state {
    VkStencilOp fail_op;
    VkStencilOp pass_op;
    VkStencilOp depth_fail_op;
    VkCompareOp compare_op;
    uint32_t compare_mask;
    uint32_t write_mask;
    uint32_t reference;
} vulkend_stencil_op_state_t;

/** Depth/Stencil attachment and ZSD pipeline state. */
typedef struct vulkend_depth_stencil {
    bool enabled;
    uint16_t mali_format;              /* e.g. D16(75), D32F(76), D24S8(78), S8(79) */
    vulkend_block_format_t block_format;
    uint64_t guest_va;                 /* Optional guest VA for depth/stencil load/store */
    uint32_t row_stride;

    VkAttachmentLoadOp depth_load_op;
    VkAttachmentStoreOp depth_store_op;
    VkAttachmentLoadOp stencil_load_op;
    VkAttachmentStoreOp stencil_store_op;
    float clear_depth;
    uint32_t clear_stencil;

    bool depth_test_enable;
    bool depth_write_enable;
    VkCompareOp depth_compare_op;
    bool depth_bias_enable;
    float depth_bias_constant;
    float depth_bias_slope;

    bool stencil_test_enable;
    vulkend_stencil_op_state_t front;
    vulkend_stencil_op_state_t back;
} vulkend_depth_stencil_t;

/** Sampled texture descriptor bound into Set 2, Binding 0 (sampled image array). */
typedef struct vulkend_texture_desc {
    uint32_t slot;                     /* 0..VULKEND_MAX_GFX_TEXTURES-1 */
    VkImageViewType view_type;         /* 1D, 2D, 3D, CUBE, 2D_ARRAY */
    uint16_t mali_format;
    bool srgb;
    vulkend_block_format_t block_format;
    vulkend_afbc_desc_t afbc_desc;
    uint32_t width;
    uint32_t height;
    uint32_t depth;                    /* >= 1 */
    uint32_t mip_levels;               /* >= 1 */
    uint32_t array_layers;             /* >= 1 */
    uint64_t guest_va;
    uint32_t row_stride;               /* 0 -> tight width * bpp */
    VkComponentMapping swizzle;
} vulkend_texture_desc_t;

/** Sampler descriptor bound into Set 2, Binding 1 (sampler array). */
typedef struct vulkend_sampler_desc {
    uint32_t slot;                     /* 0..VULKEND_MAX_GFX_SAMPLERS-1 */
    VkFilter min_filter;
    VkFilter mag_filter;
    VkSamplerMipmapMode mip_mode;
    VkSamplerAddressMode address_u;
    VkSamplerAddressMode address_v;
    VkSamplerAddressMode address_w;
    bool compare_enable;
    VkCompareOp compare_op;
    float min_lod;
    float max_lod;
    float lod_bias;
} vulkend_sampler_desc_t;

/** Vertex buffer binding from guest memory. */
typedef struct vulkend_vertex_binding {
    uint32_t binding;
    uint64_t guest_va;
    uint32_t size_bytes;
    uint32_t stride;
    VkVertexInputRate input_rate;
} vulkend_vertex_binding_t;

/** Vertex attribute layout. */
typedef struct vulkend_vertex_attr {
    uint32_t location;
    uint32_t binding;
    VkFormat format;
    uint32_t offset;
} vulkend_vertex_attr_t;

/**
 * Complete canonical graphics draw pass executed via VK_KHR_dynamic_rendering.
 * Supports up to 8 MRT color attachments, Depth/Stencil, multi-texture/sampler Set 2,
 * independent Vertex and Fragment 256-word FAU blocks, and Morton/AFBC upload & readback.
 */
typedef struct vulkend_graphics_pass {
    uint32_t as_nr;
    uint32_t width;
    uint32_t height;

    /* Attachments */
    uint32_t rt_count;                 /* 1..VULKEND_MAX_COLOR_RTS */
    vulkend_color_rt_t rts[VULKEND_MAX_COLOR_RTS];
    vulkend_depth_stencil_t ds;

    /* Rasterizer, viewport, scissor & blend constants */
    VkViewport viewport;               /* width==0 -> default {0,0,width,height,0,1} */
    VkRect2D scissor;                  /* extent.width==0 -> default {0,0,width,height} */
    VkPrimitiveTopology topology;
    VkCullModeFlags cull_mode;
    VkFrontFace front_face;
    float blend_constants[4];

    /* Shader hashes (resolved via vulkend_shader_provider / SPIR-V override) */
    uint64_t vs_code_hash;
    uint64_t fs_code_hash;
    const uint8_t *vs_code;
    size_t vs_code_bytes;
    const uint8_t *fs_code;
    size_t fs_code_bytes;

    /* Independent per-stage FAU (Pages 0..3, up to 256 words each; fixes P0-03 & P0-07) */
    const uint32_t *vs_fau_words;
    uint32_t vs_fau_word_count;
    const uint32_t *fs_fau_words;
    uint32_t fs_fau_word_count;

    /* Multi-texture & sampler bindings (Set 2; fixes P0-05) */
    const vulkend_texture_desc_t *textures;
    uint32_t texture_count;
    const vulkend_sampler_desc_t *samplers;
    uint32_t sampler_count;

    /* Vertex / Index inputs */
    const vulkend_vertex_binding_t *vertex_bindings;
    uint32_t vertex_binding_count;
    const vulkend_vertex_attr_t *vertex_attrs;
    uint32_t vertex_attr_count;

    bool indexed;
    uint64_t index_buffer_va;
    uint32_t index_buffer_bytes;
    VkIndexType index_type;

    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t instance_count;           /* 0 -> treated as 1 */
    uint32_t first_vertex;
    uint32_t first_index;
    int32_t vertex_offset;
    uint32_t first_instance;
} vulkend_graphics_pass_t;

struct vulkend_device;

/**
 * Executes a core graphics pass via VK_KHR_dynamic_rendering with MRT, Depth/Stencil,
 * multi-texture/sampler Set 2, and LPAE + Morton/AFBC upload & writeback.
 * Returns 0 on success, negative on error or fault.
 */
int vulkend_exec_graphics(struct vulkend_device *dev,
                          const vulkend_graphics_pass_t *pass);

#ifdef __cplusplus
}
#endif

#endif /* VULKEND_GRAPHICS_H */
