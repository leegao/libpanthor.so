#ifndef NTERP_CSF_BRIDGE_H
#define NTERP_CSF_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nterp_csf_bridge_stats {
    uint64_t compute_dispatches;
    uint64_t compute_executed_ok;
    uint64_t compute_fallbacks;
    uint64_t graphics_skipped;
    uint64_t compute_budget_skipped;
    uint64_t compute_vulkend_routed;
    uint64_t graphics_vulkend_routed;
    uint64_t graphics_fallbacks;
    uint64_t graphics_lockstep_checks;
    uint64_t graphics_lockstep_diffs;
} nterp_csf_bridge_stats_t;

/*
 * Installs the live CSF -> libvulkend / src/nterp execution hook into
 * valhall_exec_set_vulkend_hook().
 *
 * `mode`:
 *   "valhall2spirv" / "auto" / NULL -> default: execute via valhall2spirv/libvulkend (fail early on reject unless PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=1)
 *   "nterp"                         -> rollback: execute RUN_COMPUTE and RUN_FRAGMENT on src/nterp (vulkend only > max_threads)
 *   "off" / "legacy" / "0"          -> uninstall hook
 *
 * Returns 0 on success.
 */
int nterp_csf_bridge_install(const char *mode);
void nterp_csf_bridge_uninstall(void);
const char *nterp_csf_bridge_active_backend(void);
void nterp_csf_bridge_get_stats(nterp_csf_bridge_stats_t *out);
void nterp_csf_bridge_reset_stats(void);
void nterp_csf_bridge_invalidate_tlb(void);
void nterp_csf_bridge_flush_pending(void);
void nterp_csf_bridge_flush_va_range(uint64_t guest_va, size_t size_bytes);
void nterp_csf_bridge_flush_va_range_up_to_tl(uint64_t guest_va, size_t size_bytes,
                                              uint64_t max_tl_cap);
int nterp_csf_bridge_export_wsi_dmabuf(uint64_t guest_va, int *out_dmabuf_fd,
                                       int *out_sync_fd, uint64_t *out_modifier,
                                       uint32_t *out_stride);
uint64_t nterp_csf_bridge_host_present_create(uint32_t kind, uint32_t width, uint32_t height,
                                              uint32_t vk_format, uint32_t present_mode,
                                              uint32_t min_image_count,
                                              void *native_display, uint64_t native_window,
                                              uint32_t *out_image_count);
int nterp_csf_bridge_host_present_register_image(uint64_t swapchain_handle, uint32_t img_idx,
                                                 uint64_t guest_va, uint32_t width,
                                                 uint32_t height, uint32_t vk_format);
int nterp_csf_bridge_host_present_acquire(uint64_t swapchain_handle, uint64_t timeout_ns,
                                          uint32_t *out_host_idx);
int nterp_csf_bridge_host_present_submit(uint64_t swapchain_handle, uint32_t guest_img_idx);
void nterp_csf_bridge_host_present_destroy(uint64_t swapchain_handle);
void nterp_csf_bridge_report_mmu_stats(uint64_t tlb_hits, uint64_t tlb_misses, uint64_t lpae_walks);
void nterp_csf_bridge_set_allow_nterp_fallback(int allow);
int nterp_csf_bridge_get_allow_nterp_fallback(void);
/** Returns non-zero if a tiny-thread, large-IR compute dispatch should bypass
 *  valhall2spirv/Lavapipe CoroSplitPass compilation and run directly on nterp. */
int nterp_csf_bridge_should_route_small_large_compute(uint64_t total_threads,
                                                      size_t code_bytes);

#ifdef __cplusplus
}
#endif

#endif /* NTERP_CSF_BRIDGE_H */
