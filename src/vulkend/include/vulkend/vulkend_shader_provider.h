#ifndef VULKEND_SHADER_PROVIDER_H
#define VULKEND_SHADER_PROVIDER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VULKEND_SHADER_PROVIDER_ABI_VERSION 4U

typedef enum vulkend_shader_stage {
    VULKEND_STAGE_COMPUTE  = 0,
    VULKEND_STAGE_VERTEX   = 1,
    VULKEND_STAGE_VARYING  = 2,
    VULKEND_STAGE_FRAGMENT = 3,
    VULKEND_STAGE_PILOT    = 4,
    VULKEND_STAGE_BLEND    = 5,
} vulkend_shader_stage_t;

typedef enum vulkend_translate_status {
    VULKEND_TRANSLATE_OK                  =  0,
    VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP  = -1,
    VULKEND_TRANSLATE_ERR_ILLEGAL_ENC     = -2,
    VULKEND_TRANSLATE_ERR_CFG_IRREDUCIBLE = -3,
    VULKEND_TRANSLATE_ERR_OUT_OF_MEMORY   = -4,
    VULKEND_TRANSLATE_ERR_INTERNAL        = -5,
} vulkend_translate_status_t;

typedef enum vulkend_diag_severity {
    VULKEND_DIAG_INFO    = 0,
    VULKEND_DIAG_WARNING = 1,
    VULKEND_DIAG_ERROR   = 2,
} vulkend_diag_severity_t;

/**
 * Optional diagnostics sink passed from src/vulkend (or test harnesses) into
 * shader providers to capture warnings, spirv-val failures, and PC traces.
 */
typedef struct vulkend_diagnostics_sink {
    void (*emit)(void *user_data,
                 vulkend_diag_severity_t severity,
                 uint32_t pc_offset_bytes,
                 const char *message);
    void *user_data;
} vulkend_diagnostics_sink_t;

/**
 * Explicit reconciled Descriptor Set 0..3 ABI layout passed in ABI v2 requests,
 * eliminating post-hoc SPIR-V OpDecorate binary patching.
 */
typedef struct vulkend_descriptor_layout {
    bool layout_valid;
    uint32_t fau_set;
    uint32_t fau_binding;
    uint32_t bda_table_set;
    uint32_t bda_table_binding;
    uint32_t fault_fb_set;
    uint32_t fault_fb_binding;
    uint32_t srt_ssbo_set;
    uint32_t srt_ssbo_base_binding;
    uint32_t srt_ssbo_count;
    uint32_t tex_set;
    uint32_t storage_img_set;
} vulkend_descriptor_layout_t;

static inline vulkend_descriptor_layout_t vulkend_default_descriptor_layout(void) {
    vulkend_descriptor_layout_t layout;
    layout.layout_valid = true;
    layout.fau_set = 0U;
    layout.fau_binding = 0U;
    layout.bda_table_set = 0U;
    layout.bda_table_binding = 14U;
    layout.fault_fb_set = 0U;
    layout.fault_fb_binding = 15U;
    layout.srt_ssbo_set = 1U;
    layout.srt_ssbo_base_binding = 0U;
    layout.srt_ssbo_count = 16U;
    layout.tex_set = 2U;
    layout.storage_img_set = 3U;
    return layout;
}

/**
 * Self-contained shader translation request passed from src/vulkend to any
 * external translator (e.g. valhall2spirv), pre-registered SPIR-V cache, or
 * software interpreter (src/nterp).
 */
typedef struct vulkend_shader_request {
    uint32_t abi_version;
    uint32_t gpu_arch;              /* 10..14 */
    vulkend_shader_stage_t stage;
    const uint8_t *code;            /* LPAE-validated Valhall binary */
    size_t code_bytes;
    uint64_t code_hash;             /* 64-bit FNV-1a hash of code[0..code_bytes) */
    const uint8_t *secondary_code;  /* Optional IDVS varying or blend shader */
    size_t secondary_bytes;
    uint32_t spd_preload_mask;
    uint8_t spd_ftz_mode;              /* SPD flush_to_zero_mode (0=Preserve,1=DX11,2=Always,3=Abrupt) */
    bool spd_suppress_nan;             /* SPD suppress_nan bit */
    bool spd_suppress_inf;             /* SPD suppress_inf bit */
    bool emit_float_controls;          /* Emit SPIR-V Denorm/SignedZeroInfNanPreserve ExecutionModes when supported */
    uint32_t workgroup_size[3];
    uint32_t fau_word_count;        /* Up to 256 words (Pages 0..3) */
    uint32_t wls_size_bytes;
    uint32_t tls_size_bytes;
    uint32_t rt_count;
    const uint32_t *rt_vk_formats;
    uint32_t max_srt_tables;
    bool enable_bda_xlate_hook;
    bool early_fragment_tests;
    bool idvs_screen_space_pos;
    bool idvs_depth_clamp_enable;
    uint32_t idvs_vary_fau_offset_words;
    uint32_t idvs_meta_fau_offset_words;
    uint32_t fs_frame_arg_fau_offset_words;
    uint32_t idvs_frag_var_f16_mask;
    uint32_t idvs_frag_var_mixed_flat_mask;
    uint8_t frag_rt_uint_mask;
    /* 12-bit Mali writeback swizzle per RT (4x3-bit lanes: 0..3=R..A, 4=0, 5=1); 0 or 0x688 = identity. */
    uint16_t frag_rt_swizzle[8];
    bool frag_use_bda_tex;
    uint32_t tex_msaa_mask;            /* Bitmask of Set 2 texture slots staged as layered MSAA 2D arrays */
    uint8_t tex_msaa_log2[32];         /* Per-slot log2(samples) (1..4) when bit set in tex_msaa_mask */
    uint32_t tex_uint_mask;            /* Bitmask of Set 2 texture slots requiring OpTypeImage %uint */
    bool vs_use_bda_attr;
    bool compute_vertex_stage;
    bool enable_gpu_desc_walk;      /* Phase 2 (v128): persistent GPU PT + GPU-side SRDT SSBO walk */
    bool enable_bda_tlb;            /* P3.4 (v149): 2-slot per-invocation BDA software TLB */
    bool enable_bda_tlb_subgroup;   /* P3.4 (v149): wavefront-uniform subgroup broadcast BDA walk */
    bool enable_direct_desc_fastpath; /* Fast-pass pre-check: lower eligible resources to native descriptors */
    bool direct_pka_aligned4;         /* Assume FAU-sourced direct LD_PKA byte offsets are 4-byte aligned (runtime-guarded) */
    bool mmu_mode_relaxed;            /* S4.5 (v231): PANTHOR_MMU_MODE=relaxed lowering & cache-key isolation */
    vulkend_descriptor_layout_t descriptor_layout;
    const vulkend_diagnostics_sink_t *diag_sink;
} vulkend_shader_request_t;

typedef struct vulkend_spirv_output {
    uint32_t *words;
    size_t word_count;
    vulkend_translate_status_t status;
    uint32_t unsupported_opcode;
    uint32_t used_fau_words;
    uint32_t used_ssbo_mask;
    uint32_t used_texture_mask;
    uint32_t used_sampler_mask;
    uint32_t used_storage_img_mask;
    bool uses_bda;
    bool uses_wls;
    bool uses_tls;
    bool uses_bda_store;
    bool uses_discard;
    bool writes_frag_depth;
    bool skips_color_outputs;
    uint8_t frag_written_rt_mask;
    bool illegal_encoding;
    uint32_t fault_pc_offset;
    uint8_t direct_desc_tier;
    uint8_t direct_pka_slot_count;
    uint16_t direct_pka_fau_words[16];
    uint8_t direct_pka_off_count;
    uint16_t direct_pka_off_fau_words[32];
} vulkend_spirv_output_t;

struct vulkend_dispatch_ctx;
struct vulkend_mem;
struct vulkend_graphics_pass;

typedef struct vulkend_shader_provider_ops {
    const char *name;
    int (*translate_to_spirv)(void *ctx,
                              const vulkend_shader_request_t *req,
                              vulkend_spirv_output_t *out);
    void (*free_spirv)(void *ctx, vulkend_spirv_output_t *out);
    int (*execute_direct)(void *ctx,
                          const struct vulkend_dispatch_ctx *dispatch);
    int (*execute_graphics_direct)(void *ctx,
                                   struct vulkend_mem *mem,
                                   const struct vulkend_graphics_pass *pass);
    /* Optional compiler build fingerprint (0 if unset); mixed into spv_cache_v1 disk keys
     * and verified in DiskSpvHeader so translator edits invalidate stale .spvc files. */
    uint64_t compiler_build_hash;
} vulkend_shader_provider_ops_t;

#ifdef __cplusplus
}
#endif

#endif /* VULKEND_SHADER_PROVIDER_H */
