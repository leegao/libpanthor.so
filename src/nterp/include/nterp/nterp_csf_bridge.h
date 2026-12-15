#ifndef NTERP_CSF_BRIDGE_H
#define NTERP_CSF_BRIDGE_H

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
 *   "valhall2spirv" / "auto" / NULL -> default: try valhall2spirv via libvulkend first, fallback to src/nterp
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

#ifdef __cplusplus
}
#endif

#endif /* NTERP_CSF_BRIDGE_H */
