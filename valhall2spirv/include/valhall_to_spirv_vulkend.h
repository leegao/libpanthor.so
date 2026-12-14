#ifndef VALHALL_TO_SPIRV_VULKEND_H
#define VALHALL_TO_SPIRV_VULKEND_H

#include "valhall_to_spirv.h"
#include "vulkend/vulkend_shader_provider.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VALHALL2SPIRV_OPCODE_HISTOGRAM_SIZE 512U

/**
 * Optional configuration and telemetry context for the valhall2spirv vulkend
 * shader provider. Pass NULL to vulkend_register_shader_provider() to use defaults.
 */
typedef struct valhall_to_spirv_vulkend_ctx {
    uint32_t default_num_buffers;       /* Fallback SSBO count if req->max_srt_tables == 0 (default: 2) */
    uint64_t translate_calls;           /* Incremented on each translate_to_spirv() invocation */
    uint64_t translate_successes;       /* Incremented on each VULKEND_TRANSLATE_OK result */
    uint64_t translate_unsupported_ops; /* Incremented on each VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP */
    uint64_t translate_illegal_encs;    /* Incremented on each VULKEND_TRANSLATE_ERR_ILLEGAL_ENC */
    uint64_t cache_hits;                /* Incremented on shadercache.bin hit */
    uint64_t cache_misses;              /* Incremented on shadercache.bin miss */
    uint64_t negative_cache_hits;       /* Incremented on negative-cache hit (skipped re-translation) */
    uint64_t unsupported_op_counts[VALHALL2SPIRV_OPCODE_HISTOGRAM_SIZE];
} valhall_to_spirv_vulkend_ctx_t;

/**
 * Returns a vulkend_shader_provider_ops_t vtable backed by the spec-driven
 * valhall2spirv translator (`vh_translate_vulkend_shader_c`).
 */
vulkend_shader_provider_ops_t valhall_to_spirv_make_vulkend_provider_ops(void);

/**
 * Records an unsupported 9-bit Valhall opcode into `ctx->unsupported_op_counts`.
 */
void valhall_to_spirv_record_unsupported_op(valhall_to_spirv_vulkend_ctx_t *ctx,
                                            uint32_t opcode_9bit);

/**
 * Returns the total number of unsupported opcode events recorded in `ctx`.
 */
uint64_t valhall_to_spirv_total_unsupported_ops(const valhall_to_spirv_vulkend_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* VALHALL_TO_SPIRV_VULKEND_H */
