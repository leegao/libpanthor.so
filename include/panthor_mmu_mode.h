/* SPDX-License-Identifier: MIT */
/*
 * Dual-mode MMU selector (`strict` ARMv8 4-level LPAE vs `relaxed` API-directed
 * flat BO-interval table).
 */
#ifndef PANTHOR_MMU_MODE_H
#define PANTHOR_MMU_MODE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum panthor_mmu_mode {
	/* Full-fidelity ARMv8 4-level 4 KiB LPAE Stage-1 page tables via unmodified
	 * Linux io-pgtable-arm.c + panthor_mmu.c + AS_COMMAND + exact Mali fault
	 * injection. Reference oracle for ICD bring-up and kernel contract tests. */
	PANTHOR_MMU_MODE_STRICT = 0,

	/* API-directed flat BO-interval translation bypassing 4-level LPAE page
	 * tables and SW TLB refill storms. */
	PANTHOR_MMU_MODE_RELAXED = 1,
};

/*
 * Resolves the process-wide MMU mode from environment variables:
 *   PANTHOR_MMU_MODE=strict|relaxed
 *   VULKEND_MMU_MODE=strict|relaxed (alias; must match if both are set)
 *
 * Fails loudly (stderr + abort) on invalid values or conflicting env vars.
 * Default (Checkpoint v236+): PANTHOR_MMU_MODE_RELAXED.
 * Set PANTHOR_MMU_MODE=strict for the ARMv8 4-level LPAE reference oracle.
 */
enum panthor_mmu_mode panthor_get_mmu_mode(void);

/* Explicit override for unit tests (must be called before creating a vgpu/VM). */
void panthor_set_mmu_mode_for_test(enum panthor_mmu_mode mode);

const char *panthor_mmu_mode_name(enum panthor_mmu_mode mode);

#ifdef __cplusplus
}
#endif

#endif /* PANTHOR_MMU_MODE_H */
