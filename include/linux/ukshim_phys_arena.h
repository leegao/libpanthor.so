/* SPDX-License-Identifier: MIT */
/*
 * Userspace Guest-Physical Address Arena (`ukshim_phys_arena`).
 *
 * Maps 4 KiB-aligned guest physical addresses strictly below 2^36 (< 64 GiB)
 * to host x86-64 virtual addresses so unmodified `drivers/iommu/io-pgtable-arm.c`
 * passes `paddr >> cfg->oas` checks (even for PA_BITS=36 or 40) and
 * `__va(__pa(p)) == p` holds in O(1) for both LPAE page tables and GEM BOs.
 */
#ifndef UKSHIM_PHYS_ARENA_H
#define UKSHIM_PHYS_ARENA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UKSHIM_PAGE_SHIFT 12U
#define UKSHIM_PAGE_SIZE  (1UL << UKSHIM_PAGE_SHIFT)
#define UKSHIM_PAGE_MASK  (~(UKSHIM_PAGE_SIZE - 1UL))

/* Base guest-physical address (starts at 16 MiB so 0 is always invalid). */
#define UKSHIM_GPA_BASE   0x01000000ULL

void ukshim_phys_arena_init(void);
void ukshim_phys_arena_reset(void);

/* Allocate `nr_pages` contiguous 4 KiB pages with a < 36-bit guest PA. */
void *ukshim_phys_alloc_pages(size_t nr_pages, uint64_t *out_gpa);
void  ukshim_phys_free_pages(void *host_va, size_t nr_pages);

/*
 * Register an externally mapped region (e.g., memfd-backed GEM BO) into the
 * guest-physical address space so `virt_to_phys` and `phys_to_virt` resolve it.
 */
uint64_t ukshim_phys_register_external(void *host_va, size_t size);
void     ukshim_phys_unregister_external(uint64_t gpa, size_t size);

uint64_t ukshim_virt_to_phys(const void *host_va);
void    *ukshim_phys_to_virt(uint64_t gpa);

/* Returns the backing memfd and byte offset for a slab GPA, or -1 if unavailable. */
int ukshim_phys_arena_get_slab_fd(uint64_t gpa, off_t *out_offset);
bool ukshim_phys_is_in_slab(const void *host_va);

typedef struct ukshim_phys_slab_info {
	void *host_base;
	uint64_t phys_base;
	size_t size_bytes;
	int memfd;
} ukshim_phys_slab_info_t;

bool ukshim_phys_arena_get_slab(ukshim_phys_slab_info_t *out_info);

#ifdef __cplusplus
}
#endif

#endif /* UKSHIM_PHYS_ARENA_H */
