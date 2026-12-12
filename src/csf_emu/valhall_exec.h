#ifndef VALHALL_EXEC_H
#define VALHALL_EXEC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lifted_csffw.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VALHALL_EXEC_MAX_BUFFERS 16U

struct valhall_buffer_desc {
	uint64_t gpu_va;
	void *host_va;
	uint32_t size;
	uint32_t desc_type;
};

struct valhall_insn_profile {
	uint32_t total_insns;
	uint32_t byte_size;
	uint32_t fma_cvt_insns;
	uint32_t load_store_insns;
	uint32_t branch_flow_insns;
	uint32_t barrier_sync_insns;
	uint32_t tex_attrib_insns;
	bool has_end_flow;
};

struct valhall_decoded_dispatch {
	uint32_t opcode;
	uint64_t spd_va;
	uint64_t shader_va;
	uint64_t srt_va;
	uint64_t fau_va;
	uint32_t fau_count;
	uint32_t wg_x;
	uint32_t wg_y;
	uint32_t wg_z;
	uint64_t shader_hash;
	struct valhall_insn_profile profile;
	uint64_t vary_spd_va;
	uint64_t vary_shader_va;
	struct valhall_insn_profile vary_profile;
	uint64_t frag_spd_va;
	uint64_t frag_shader_va;
	struct valhall_insn_profile frag_profile;
	uint64_t fbd_va;
	uint32_t num_buffers;
	struct valhall_buffer_desc buffers[VALHALL_EXEC_MAX_BUFFERS];
};

struct valhall_exec_stats {
	uint64_t dispatches_decoded;
	uint64_t compute_dispatches;
	uint64_t graphics_dispatches;
	uint64_t total_valhall_insns;
	uint64_t total_buffers_resolved;
	uint64_t lavapipe_runs;
	uint64_t lavapipe_errors;
	uint64_t jit_translations;
	uint64_t jit_cache_hits;
	uint64_t vulkend_runs;
};

/*
 * Optional V8 ecosystem cutover hook: when registered, valhall_exec_on_gpu_run()
 * delegates decoded CSF dispatches to libvulkend (Vulkan / nterp / lockstep)
 * instead of the legacy inline Lavapipe stub. Return 0 if handled.
 */
typedef int (*valhall_exec_vulkend_fn)(void *user,
				       const struct csffw_emu_state *st,
				       const MaliCsfGpuRunInfo *info,
				       const struct valhall_decoded_dispatch *dec);
void valhall_exec_set_vulkend_hook(valhall_exec_vulkend_fn fn, void *user);

/*
 * Decode a Mali Valhall GPU dispatch (RUN_COMPUTE / RUN_IDVS / RUN_FRAGMENT)
 * directly from live guest memory via st->va_translate.
 */
int valhall_decode_dispatch(const struct csffw_emu_state *st,
			    const MaliCsfGpuRunInfo *info,
			    struct valhall_decoded_dispatch *out);

/*
 * Compute a 64-bit FNV-1a hash of a Valhall shader binary and classify its
 * 64-bit instructions (stopping at the Valhall END flow marker).
 */
uint64_t valhall_analyze_binary(const uint8_t *code, size_t max_bytes,
				struct valhall_insn_profile *out_profile);

/*
 * Register a SPIR-V compute binary for a given Valhall shader hash (or
 * hash == 0 as a wildcard fallback). When valhall_exec_on_gpu_run() sees a
 * matching RUN_COMPUTE dispatch with resolved SSBO buffers, it runs the SPIR-V
 * shader on Lavapipe (libvulkan_lvp.so) and writes results back into guest
 * memory.
 */
int valhall_exec_register_spv(uint64_t shader_hash,
			      const uint32_t *spv_words,
			      size_t spv_bytes);
void valhall_exec_clear_spv_registry(void);

/*
 * Execute a SPIR-V compute shader directly on Lavapipe (loaded via dlopen on
 * libvulkan_lvp.so, bypassing LD_PRELOAD / VK_ICD_FILENAMES) against host
 * SSBO buffers. Copies inputs in, dispatches (wg_x, wg_y, wg_z), and copies
 * computed outputs back into host_ptrs[i].
 *
 * Returns 0 on success, -ENOENT if libvulkan_lvp.so is unavailable, or a
 * negative errno on failure.
 */
int valhall_exec_lavapipe_compute(const uint32_t *spv_words,
				  size_t spv_bytes,
				  void *const *host_ptrs,
				  const size_t *sizes,
				  uint32_t num_buffers,
				  uint32_t wg_x, uint32_t wg_y, uint32_t wg_z);

/*
 * Shared Domain-4 hook invoked by both panthor_vgpu.c and
 * kbase_ko_host_abi_default.c on every CSF GPU_RUN dispatch.
 */

/*
 * Execute a graphics draw (vertex + fragment SPIR-V) offscreen on Lavapipe
 * (libvulkan_lvp.so) into a width x height RGBA8 framebuffer and read back
 * width * height * 4 bytes into out_rgba8.
 */
int valhall_exec_lavapipe_graphics_render(const uint32_t *vert_spv,
					  size_t vert_bytes,
					  const uint32_t *frag_spv,
					  size_t frag_bytes,
					  uint32_t width,
					  uint32_t height,
					  uint32_t vertex_count,
					  uint8_t *out_rgba8);

int valhall_exec_on_gpu_run(const struct csffw_emu_state *st,
			    const MaliCsfGpuRunInfo *info,
			    struct valhall_decoded_dispatch *out_decoded);

void valhall_exec_get_stats(struct valhall_exec_stats *out);
void valhall_exec_reset_stats(void);

#ifdef __cplusplus
}
#endif

#endif /* VALHALL_EXEC_H */
