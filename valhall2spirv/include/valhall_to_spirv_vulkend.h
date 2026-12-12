#ifndef VALHALL_TO_SPIRV_VULKEND_H
#define VALHALL_TO_SPIRV_VULKEND_H

#include "valhall_to_spirv.h"
#include "vulkend/vulkend_shader_provider.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Optional configuration context for the valhall2spirv vulkend shader provider.
 * Pass NULL to vulkend_register_shader_provider() to use defaults.
 */
typedef struct valhall_to_spirv_vulkend_ctx {
    uint32_t default_num_buffers; /* Fallback SSBO count if req->max_srt_tables == 0 (default: 2) */
    uint64_t translate_calls;     /* Counter incremented on each translate_to_spirv() invocation */
    uint64_t translate_successes; /* Counter incremented on each successful translation */
} valhall_to_spirv_vulkend_ctx_t;

/**
 * Returns a vulkend_shader_provider_ops_t vtable backed by valhall2spirv
 * (valhall_to_spirv_translate / valhall_to_spirv_free).
 */
vulkend_shader_provider_ops_t valhall_to_spirv_make_vulkend_provider_ops(void);

#ifdef __cplusplus
}
#endif

#endif /* VALHALL_TO_SPIRV_VULKEND_H */
