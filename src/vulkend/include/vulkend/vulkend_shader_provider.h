#ifndef VULKEND_SHADER_PROVIDER_H
#define VULKEND_SHADER_PROVIDER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VULKEND_SHADER_PROVIDER_ABI_VERSION 1U

typedef enum vulkend_shader_stage {
    VULKEND_STAGE_COMPUTE  = 0,
    VULKEND_STAGE_VERTEX   = 1,
    VULKEND_STAGE_VARYING  = 2,
    VULKEND_STAGE_FRAGMENT = 3,
    VULKEND_STAGE_PILOT    = 4,
    VULKEND_STAGE_BLEND    = 5,
} vulkend_shader_stage_t;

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
    uint32_t workgroup_size[3];
    uint32_t fau_word_count;        /* Up to 256 words (Pages 0..3) */
    uint32_t wls_size_bytes;
    uint32_t tls_size_bytes;
    uint32_t rt_count;
    const uint32_t *rt_vk_formats;
    uint32_t max_srt_tables;
    bool enable_bda_xlate_hook;
} vulkend_shader_request_t;

typedef struct vulkend_spirv_output {
    uint32_t *words;
    size_t word_count;
    uint32_t used_fau_words;
    uint32_t used_ssbo_mask;
    uint32_t used_texture_mask;
    uint32_t used_sampler_mask;
    uint32_t used_storage_img_mask;
    bool uses_bda;
    bool uses_wls;
    bool uses_discard;
    bool writes_frag_depth;
    bool illegal_encoding;
    uint32_t fault_pc_offset;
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
} vulkend_shader_provider_ops_t;

#ifdef __cplusplus
}
#endif

#endif /* VULKEND_SHADER_PROVIDER_H */
