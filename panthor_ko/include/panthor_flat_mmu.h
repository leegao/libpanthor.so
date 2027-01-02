/* SPDX-License-Identifier: MIT */
/*
 * Relaxed ("API-Directed") Flat BO-Interval MMU (`panthor_flat_mmu`).
 *
 * Replaces 4-level ARMv8 LPAE Stage-1 page tables with a copy-on-write sorted
 * interval snapshot per address space / VM plus a 4-entry per-thread MRU span
 * cache. Plugs into both `panthor_mmu_backend_ops` and Linux `io_pgtable_ops`.
 */
#ifndef PANTHOR_FLAT_MMU_H
#define PANTHOR_FLAT_MMU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "panthor_mmu_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Synthetic 4 KiB-aligned TTBR tag stored in AS_TRANSTAB when relaxed mode
 * allocates a flat VM table via alloc_io_pgtable_ops(ARM_64_LPAE_S1).
 * Bits [47:44] = 0xF are well outside ukshim_phys_arena GPAs (< 1 TiB) and
 * survive Panthor's 48-bit AS_TRANSTAB mask (0x0000FFFFFFFFF000ULL).
 */
#define PANTHOR_FLAT_TTBR_MASK 0x0000F00000000000ULL
#define PANTHOR_FLAT_TTBR_TAG  0x0000F00000000000ULL

static inline bool panthor_is_flat_ttbr(uint64_t transtab)
{
	return ((transtab & PANTHOR_FLAT_TTBR_MASK) == PANTHOR_FLAT_TTBR_TAG);
}

struct panthor_flat_mmu;
struct panthor_lpae_walk_result;

/* Standalone Flat MMU backend (implements panthor_mmu_backend_ops). */
struct panthor_flat_mmu *panthor_flat_mmu_create(void);
void panthor_flat_mmu_destroy(struct panthor_flat_mmu *mmu);
const struct panthor_mmu_backend_ops *panthor_flat_mmu_get_ops(void);

/*
 * TTBR-indexed translation & replay hooks used by panthor_vgpu.c when
 * AS_TRANSTAB holds a flat-MMU TTBR (PANTHOR_MMU_MODE_RELAXED).
 */
bool panthor_flat_ttbr_translate(uint64_t transtab, uint64_t gpu_va,
				 struct panthor_lpae_walk_result *out);

typedef void (*panthor_flat_replay_cb)(uint32_t as_nr, uint64_t va_start,
				       void *host_ptr, size_t size_bytes,
				       uint32_t perm_flags, void *user_data);

void panthor_flat_ttbr_replay(uint64_t transtab, uint32_t as_nr,
			      panthor_flat_replay_cb cb, void *user_data);

/* Global flat-TTBR stats snapshot (for vgpu/vulkend telemetry). */
void panthor_flat_ttbr_get_stats(struct panthor_mmu_backend_stats *out);

#ifdef __cplusplus
}
#endif

#endif /* PANTHOR_FLAT_MMU_H */
