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
#define VULKEND_MAX_GFX_TEXTURES    32U
#define VULKEND_MAX_GFX_SAMPLERS    32U
#define VULKEND_MAX_VERTEX_BINDINGS 32U
#define VULKEND_MAX_VERTEX_ATTRS    32U
#define VULKEND_MAX_STAGE_FAU_WORDS 256U

/** Per-RT color attachment, fixed-function blend, and optional programmable blend shader. */
typedef struct vulkend_color_rt {
    uint16_t mali_format;              /* specs/csf/v10.xml :: Format */
    uint16_t swizzle;                  /* 0 or 0x688 = RGBA identity; 0x60a = BGRA */
    bool srgb;
    vulkend_block_format_t block_format;
    vulkend_afbc_desc_t afbc_desc;     /* Used when block_format is AFBC / AFBC_TILED */
    uint64_t guest_va;                 /* Guest LPAE VA for load/store writeback */
    uint32_t row_stride;               /* Linear row stride in bytes (0 -> tight width * bpp) */
    bool msaa_layered;                 /* Mali RTD wb_msaa == 3: write all sample planes */
    uint32_t surface_stride;           /* Byte stride between MSAA sample planes (RTD word 11) */
    bool has_resolve_alias;            /* Separate Mali RTD aliasing same tile buffer with wb_msaa == 1 */
    uint64_t resolve_guest_va;         /* Guest VA for 1x averaged MSAA resolve writeback */
    uint32_t resolve_row_stride;       /* Linear row stride (or AFBC body offset) for resolve_guest_va */
    vulkend_block_format_t resolve_block_format;
    vulkend_afbc_desc_t resolve_afbc_desc;

    VkAttachmentLoadOp load_op;
    VkAttachmentStoreOp store_op;
    float clear_color[4];

    /* Fixed-function blend state */
    bool blend_enable;
    bool write_disable;
    VkColorComponentFlags write_mask;  /* 0 -> default RGBA (0xF) */
    VkBlendFactor src_color_factor;
    VkBlendFactor dst_color_factor;
    VkBlendOp color_blend_op;
    VkBlendFactor src_alpha_factor;
    VkBlendFactor dst_alpha_factor;
    VkBlendOp alpha_blend_op;

    /* Programmable blend shader chaining (passed via secondary_code to shader provider) */
    uint64_t blend_shader_hash;        /* Non-zero -> chained blend shader keyed into PSO */
    const uint8_t *blend_shader_code;  /* Optional Valhall blend shader binary */
    size_t blend_shader_bytes;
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
    vulkend_afbc_desc_t afbc_desc;

    VkAttachmentLoadOp depth_load_op;
    VkAttachmentStoreOp depth_store_op;
    VkAttachmentLoadOp stencil_load_op;
    VkAttachmentStoreOp stencil_store_op;
    float clear_depth;
    uint32_t clear_stencil;

    bool depth_test_enable;
    bool depth_write_enable;
    VkCompareOp depth_compare_op;
    bool depth_clamp_enable;
    bool depth_clip_disable;
    bool depth_bias_enable;
    float depth_bias_constant;
    float depth_bias_slope;
    float depth_bias_clamp;

    bool stencil_test_enable;
    vulkend_stencil_op_state_t front;
    vulkend_stencil_op_state_t back;

    /* MSAA depth/stencil resolve modes (VK_KHR_depth_stencil_resolve: NONE, SAMPLE_ZERO, AVERAGE, MIN, MAX). */
    VkResolveModeFlagBits depth_resolve_mode;
    VkResolveModeFlagBits stencil_resolve_mode;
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
    uint64_t surfaces_va;              /* Optional Mali surfaces plane array VA for multi-mip/layer textures */
    uint32_t row_stride;               /* 0 -> tight width * bpp */
    uint32_t slice_stride;             /* 0 -> tight layer/slice size */
    VkComponentMapping swizzle;
    bool has_paired_sampler;           /* true when paired_sampler_slot holds the sampler slot paired with this texture */
    uint32_t paired_sampler_slot;      /* Sampler slot (0..VULKEND_MAX_GFX_SAMPLERS-1) paired with this texture */
    uint8_t log2_samples;              /* 0 = 1x; 1..4 = 2x/4x/8x/16x MSAA layered 2D array (slices = arr * 2^log2) */
    bool is_uint_tex;                  /* true for unsigned-integer / S8_UINT stencil textures sampled via OpTypeImage %uint */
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
    bool non_seamless_cube_map;
    bool anisotropy_enable;
    float max_anisotropy;
    VkBorderColor border_color;
    bool use_custom_border_color;
    uint32_t custom_border_rgba[4];
    VkSamplerReductionMode reduction_mode;
    bool unnormalized_coordinates;
} vulkend_sampler_desc_t;

/** Vertex buffer binding from guest memory, with optional instanced divisor. */
typedef struct vulkend_vertex_binding {
    uint32_t binding;
    uint64_t guest_va;
    uint32_t size_bytes;
    uint32_t stride;
    VkVertexInputRate input_rate;
    uint32_t divisor;                  /* 0 -> default (1); >1 -> VK_EXT_vertex_attribute_divisor */
    bool divisor_zero;                 /* true -> explicit divisor 0 (all instances read element 0) */
    const void *host_data;             /* Optional host-staged vertex buffer (bypasses guest_va read) */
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
 * Supports up to 8 MRT color attachments, Depth/Stencil, MSAA (2x-16x + resolve),
 * programmable blend shader chaining, instanced vertex divisors, uint8 indices +
 * primitive restart, indirect draws, occlusion/timestamp queries, multi-texture Set 2,
 * independent Vertex/Fragment 256-word FAU blocks, and Morton/AFBC upload & readback.
 */
typedef struct vulkend_graphics_pass {
    uint32_t as_nr;
    uint64_t fbd_va;                   /* Optional FBD VA for same-FBD pass coalescing */
    uint32_t width;
    uint32_t height;

    /* Attachments */
    uint32_t rt_count;                 /* 1..VULKEND_MAX_COLOR_RTS */
    vulkend_color_rt_t rts[VULKEND_MAX_COLOR_RTS];
    vulkend_depth_stencil_t ds;

    /* MSAA & sample mask */
    uint32_t sample_count;             /* 0 or 1 -> 1x; 2, 4, 8, 16 -> MSAA + average resolve */
    uint32_t sample_mask;              /* 0 -> all samples enabled (0xFFFFFFFFu) */
    bool alpha_to_coverage;
    bool alpha_to_one;

    /* Rasterizer, viewport, scissor & blend constants */
    VkViewport viewport;               /* width==0 -> default {0,0,width,height,0,1} */
    VkRect2D scissor;                  /* extent.width==0 -> default {0,0,width,height} */
    VkPrimitiveTopology topology;
    bool primitive_restart_enable;     /* Enables 0xFF / 0xFFFF / 0xFFFFFFFF restart index */
    VkCullModeFlags cull_mode;
    VkFrontFace front_face;
    float blend_constants[4];
    bool early_fragment_tests;         /* Emit EarlyFragmentTests when DCD force-early ZS is set */
    bool logic_op_enable;              /* VkPipelineColorBlendStateCreateInfo::logicOpEnable */
    VkLogicOp logic_op;                /* VkPipelineColorBlendStateCreateInfo::logicOp */
    bool sample_shading_enable;        /* VkPipelineMultisampleStateCreateInfo::sampleShadingEnable */
    float min_sample_shading;          /* VkPipelineMultisampleStateCreateInfo::minSampleShading */
    float line_width;                  /* 0.0f -> 1.0f; >1.0f uses wideLines */
    bool provoking_vertex_last;        /* VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT */
    uint32_t view_mask;                /* Non-zero -> VK_KHR_multiview viewMask (up to 8 views) */
    uint32_t layer_count;              /* 0 or 1 -> single layer; >1 -> layered rendering */

    /* Shader hashes (resolved via vulkend_shader_provider / SPIR-V override) */
    uint64_t vs_code_hash;
    uint64_t fs_code_hash;
    uint64_t frame_argument;
    const uint8_t *vs_code;
    size_t vs_code_bytes;
    const uint8_t *vs_secondary_code;  /* Optional IDVS varying shader binary */
    size_t vs_secondary_bytes;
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

    /* Indirect draw parameters (VkDrawIndirectCommand / VkDrawIndexedIndirectCommand) */
    bool indirect_draw;
    uint64_t indirect_buffer_va;
    uint32_t indirect_draw_count;
    uint32_t indirect_stride;          /* 0 -> tight sizeof(VkDraw[Indexed]IndirectCommand) */
    uint64_t indirect_count_va;        /* Non-zero -> drawIndirectCount guest uint32_t VA */
    bool conditional_rendering_enable; /* VK_EXT_conditional_rendering predicate check */
    uint64_t conditional_buffer_va;    /* Guest uint32_t predicate VA */
    bool conditional_inverted;         /* True -> draw when predicate == 0 */

    /* Occlusion & timestamp queries written back to guest memory via vulkend_mem_write */
    uint64_t occlusion_query_va;       /* Non-zero -> writes uint64_t passed-samples count */
    bool occlusion_query_precise;      /* VK_QUERY_CONTROL_PRECISE_BIT when supported */
    uint64_t timestamp_begin_va;       /* Non-zero -> writes uint64_t begin GPU timestamp */
    uint64_t timestamp_end_va;         /* Non-zero -> writes uint64_t end GPU timestamp */

    /* Optional fragment-stage Shader Resource Table (SRDT) for BDA/LD_PKA/LEA_PKA reads */
    uint64_t fs_srdt_va;               /* 0 -> no fragment SRT staging */
    uint32_t fs_srt_table_count;       /* Number of 16-byte resource table entries (0..64) */

    /* Optional vertex/varying-stage SRDT & native GPU IDVS lowering metadata */
    uint64_t vs_srdt_va;               /* 0 -> no vertex position SRT staging */
    uint32_t vs_srt_table_count;       /* Number of 16-byte resource table entries (0..64) */
    uint64_t vs_vary_srdt_va;          /* 0 -> reuse vs_srdt_va */
    uint32_t vs_vary_srt_table_count;
    const uint32_t *vs_vary_fau_words; /* Optional separate FAU words for IDVS varying shader */
    uint32_t vs_vary_fau_word_count;
    bool idvs_screen_space_pos;        /* Position shader ST_CVT outputs Mali screen-space (sx, sy, z, 1/w) */
    uint32_t idvs_frag_var_f16_mask;   /* Bitmask of varying locations packed as f16x4 in vary_code ST_CVT */
    uint32_t idvs_frag_var_mixed_flat_mask; /* Bitmask of loc 0..15 with mixed flat+smooth components in FS */

    /* Optional sub-rectangle render area (extent == {0,0} defaults to full {width, height}) */
    VkRect2D render_area;
    bool frag_use_bda_tex;             /* Route fragment TEX_SINGLE/TEX_FETCH through BDA tex_dir + samp_dir */
    uint32_t fs_tex_msaa_mask;         /* Bitmask of fragment texture slots (0..31) staged as layered MSAA 2D arrays */
    uint8_t fs_tex_msaa_log2[VULKEND_MAX_GFX_TEXTURES]; /* Per-slot log2(samples) (1..4) when bit set in fs_tex_msaa_mask */
    uint32_t fs_tex_uint_mask;         /* Bitmask of fragment texture slots (0..31) requiring OpTypeImage %uint */
    bool vs_use_bda_attr;
    bool vs_use_bda_tex;              /* Route vertex LD_ATTR/LEA_ATTR through BDA tex_dir attribute entries */
    uint64_t vs_code_va;               /* Guest VA of position VS binary (for ADR PC-relative constant tables) */
    uint64_t vs_vary_code_va;          /* Guest VA of varying VS binary (for ADR PC-relative constant tables) */
    bool has_pre_frame_shader;         /* True when FBD Pre Frame 0/1 preload DCD is active (real LOAD_OP_LOAD) */
    bool clear_only;                   /* Zero-draw attachment clear pass (skips shaders/pipeline/draws) */
} vulkend_graphics_pass_t;

struct vulkend_device;

/**
 * Executes a core graphics pass via VK_KHR_dynamic_rendering with MRT, Depth/Stencil,
 * MSAA + resolve, blend shader chaining, vertex divisors, uint8 indices + restart,
 * indirect draws, occlusion/timestamp queries, multi-texture Set 2, and LPAE + Morton/AFBC.
 * Returns 0 on success, negative on error or fault.
 */
int vulkend_exec_graphics(struct vulkend_device *dev,
                          const vulkend_graphics_pass_t *pass);

/**
 * Executes a sequence of graphics draws, coalescing consecutive draws that share
 * the same non-zero `fbd_va` and compatible attachment layout into a single render pass.
 */
int vulkend_exec_graphics_batch(struct vulkend_device *dev,
                                const vulkend_graphics_pass_t *passes,
                                uint32_t pass_count);

/**
 * Returns a static diagnostic string describing why the most recent
 * `vulkend_exec_graphics` / `vulkend_exec_graphics_batch` call failed on `dev`,
 * or NULL if the most recent call succeeded.
 */
const char *vulkend_last_gfx_reject_reason(const struct vulkend_device *dev);

/**
 * Computes the effective 12-bit fragment-shader RT writeback swizzle for `rt`,
 * normalizing unused trailing lanes on narrow (<4-channel) formats back to
 * identity and preserving lane 3 (Alpha) whenever alpha-dependent color
 * blending is enabled. Returns 0x688 (identity) when handled by VkFormat.
 */
uint16_t vulkend_effective_shader_rt_swizzle(const vulkend_color_rt_t *rt);

#ifdef __cplusplus
}
#endif

#endif /* VULKEND_GRAPHICS_H */
