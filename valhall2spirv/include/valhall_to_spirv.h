#ifndef VALHALL_TO_SPIRV_H
#define VALHALL_TO_SPIRV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VALHALL2SPIRV_ABI_VERSION 2U

/** Shader stage selector for valhall_to_spirv_translate_ex(). */
enum valhall_spirv_stage {
	VH_STAGE_COMPUTE  = 0U,
	VH_STAGE_VERTEX   = 1U,
	VH_STAGE_FRAGMENT = 2U,
	VH_STAGE_BLEND    = 3U,
	VH_STAGE_VARYING  = 4U,
	VH_STAGE_PILOT    = 5U,
};

/** Extended translation options for compute, vertex, fragment, blend, and BDA hooks. */
struct valhall_to_spirv_options {
	uint32_t stage;                 /* enum valhall_spirv_stage */
	uint32_t num_buffers;           /* Compute SRT SSBO count (1..16) */
	const uint8_t *secondary_code;  /* Optional chained IDVS varying or blend shader */
	size_t secondary_bytes;
	bool enable_bda_xlate_hook;     /* Emit Set 0 Binding 14 BDA radix + Binding 15 fault SSBO */
	bool early_fragment_tests;      /* Emit OpExecutionMode EarlyFragmentTests on fragment shader */
	uint32_t fau_word_count;
	uint32_t srt_descriptor_set;    /* DescriptorSet for SRT SSBOs (0 standalone, 1 vulkend ABI v2) */
	uint32_t bda_descriptor_set;    /* DescriptorSet for BDA/fault SSBOs (default 0) */
	uint32_t bda_radix_binding;     /* Binding for BDA radix SSBO (0 -> default 14) */
	uint32_t fault_fb_binding;      /* Binding for Fault Feedback SSBO (0 -> default 15) */
};

struct valhall_to_spirv_result {
	uint32_t *words;
	size_t word_count;
	uint32_t translated_insns;
	bool saw_store;
	bool uses_bda;
	bool chained_secondary;
	uint32_t first_unsupported_op;
	uint32_t fault_pc_offset;
};

/*
 * Pluggable backend callback signature so an external valhall2spirv project
 * can override translation either at CMake configure time (-DVALHALL2SPIRV_DIR)
 * or dynamically at runtime via valhall_to_spirv_set_backend().
 */
typedef int (*valhall_to_spirv_translate_fn)(const uint8_t *valhall_code,
					     size_t max_bytes,
					     uint32_t num_buffers,
					     struct valhall_to_spirv_result *out);

void valhall_to_spirv_set_backend(valhall_to_spirv_translate_fn fn);
const char *valhall_to_spirv_backend_name(void);

int valhall_to_spirv_translate(const uint8_t *valhall_code,
			       size_t max_bytes,
			       uint32_t num_buffers,
			       struct valhall_to_spirv_result *out);

/** Stage-aware translator supporting compute, vertex, fragment, blend, and BDA hooks. */
int valhall_to_spirv_translate_ex(const uint8_t *valhall_code,
				  size_t max_bytes,
				  const struct valhall_to_spirv_options *opts,
				  struct valhall_to_spirv_result *out);

void valhall_to_spirv_free(struct valhall_to_spirv_result *res);

#ifdef __cplusplus
}
#endif

#endif /* VALHALL_TO_SPIRV_H */
