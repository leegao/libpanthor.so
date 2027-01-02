/* SPDX-License-Identifier: MIT */
/*
 * Unified MMU Backend Vtable (`struct panthor_mmu_backend_ops`) separating
 * strict ARMv8 LPAE emulation from relaxed API-directed flat BO intervals.
 */
#ifndef PANTHOR_MMU_BACKEND_H
#define PANTHOR_MMU_BACKEND_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "panthor_mmu_mode.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Access permission bits (aligned with VULKEND_ACCESS_*) */
#define PANTHOR_MMU_ACCESS_READ  (1U << 0)
#define PANTHOR_MMU_ACCESS_WRITE (1U << 1)
#define PANTHOR_MMU_ACCESS_EXEC  (1U << 2)

/* Span flags */
#define PANTHOR_SPAN_F_NONE       0U
#define PANTHOR_SPAN_F_UMA_DIRECT (1U << 0)
#define PANTHOR_SPAN_F_NO_MMAP    (1U << 1)
#define PANTHOR_SPAN_F_ALIAS      (1U << 2)

struct panthor_mmu_span {
	void     *host_ptr;         /* Host virtual address corresponding to `gpu_va` */
	uint64_t  gpa;              /* Guest-physical address corresponding to `gpu_va` */
	uint64_t  contiguous_len;   /* Guaranteed contiguous bytes from `gpu_va` */
	uint64_t  bo_id;            /* Monotonic BO identifier (0 if anonymous) */
	uint64_t  bo_offset;        /* Byte offset inside BO */
	uint64_t  bo_gen;           /* Monotonic CPU-write generation */
	uint64_t  vk_bda;           /* Direct host VkDeviceAddress (0 if unattached) */
	void     *vk_buffer_handle; /* Opaque VkBuffer handle (NULL if unattached) */
	uint32_t  perm_flags;       /* PANTHOR_MMU_ACCESS_* */
	uint32_t  flags;            /* PANTHOR_SPAN_F_* */
};

struct panthor_mmu_backend_stats {
	uint64_t mru_hits;
	uint64_t bsearch_hits;
	uint64_t translate_faults;
	uint64_t map_ops;
	uint64_t unmap_ops;
	uint64_t split_ops;
	uint64_t coalesce_ops;
	uint64_t deferred_reclaims;
};

struct panthor_mmu_backend_ops {
	enum panthor_mmu_mode mode;

	void (*destroy)(void *ctx);

	int (*map_bo_range)(void *ctx, uint32_t as_nr, uint64_t gpu_va, uint64_t size,
			    uint64_t bo_id, uint64_t bo_offset, uint64_t gpa,
			    void *host_ptr, uint32_t perm_flags, uint32_t span_flags);

	int (*unmap_range)(void *ctx, uint32_t as_nr, uint64_t gpu_va, uint64_t size,
			   uint64_t retire_timeline_val);

	void (*unmap_as_all)(void *ctx, uint32_t as_nr, uint64_t retire_timeline_val);

	bool (*translate_span)(void *ctx, uint32_t as_nr, uint64_t gpu_va,
			       uint64_t min_len, uint32_t access_mask,
			       struct panthor_mmu_span *out_span);

	bool (*read_guest)(void *ctx, uint32_t as_nr, uint64_t gpu_va,
			   void *dst, size_t len, uint32_t access_mask);

	bool (*write_guest)(void *ctx, uint32_t as_nr, uint64_t gpu_va,
			    const void *src, size_t len);

	int (*attach_vk_backing)(void *ctx, uint64_t bo_id, void *vk_buffer,
				 uint64_t vk_bda, uint64_t size);

	void (*reclaim_retired)(void *ctx, uint64_t completed_timeline_val);

	void (*get_stats)(void *ctx, struct panthor_mmu_backend_stats *out);
};

#ifdef __cplusplus
}
#endif

#endif /* PANTHOR_MMU_BACKEND_H */
