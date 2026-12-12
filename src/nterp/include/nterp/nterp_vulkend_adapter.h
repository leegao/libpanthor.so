#pragma once
#include "nterp/nterp.h"
#include "vulkend/vulkend.h"
#include <cstdint>

namespace nterp {

/**
 * Direct software execution adapter bridging src/nterp into src/vulkend's
 * vulkend_shader_provider_ops_t::execute_direct callback.
 *
 * Decodes guest Valhall v9-v14 binaries via nterp_decode(), executes warps
 * across the full compute grid using Stage A/B/C + nterp_softfloat + nterp_alu
 * + nterp_control_flow + nterp_scoreboard, and performs all guest memory
 * accesses through vulkend_mem_read() / vulkend_mem_write() (LPAE validated).
 */
struct NterpVulkendAdapter {
    uint64_t dispatches_executed = 0;
    uint64_t warps_executed = 0;
    uint64_t instructions_executed = 0;
    NterpFault last_fault = NTERP_FAULT_NONE;
    uint64_t last_fault_pc = 0;
    uint64_t last_fault_va = 0;
    uint64_t wls_base_va = 0;
    uint64_t tls_base_va = 0;

    int execute_dispatch(const vulkend_dispatch_ctx_t *dispatch) noexcept;
};

/** Returns a vulkend_shader_provider_ops_t bound to NterpVulkendAdapter::execute_dispatch. */
vulkend_shader_provider_ops_t nterp_make_vulkend_provider_ops() noexcept;

} // namespace nterp
