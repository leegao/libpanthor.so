/* SPDX-License-Identifier: MIT */
/*
 * Faithful thread-safe userspace XArray shim matching Linux `XA_FLAGS_ALLOC`
 * and `XA_FLAGS_ALLOC1` (1-based ID allocation required by `panthor_mmu.c`).
 */
#ifndef _UKSHIM_LINUX_XARRAY_H
#define _UKSHIM_LINUX_XARRAY_H

#include "linux/ukshim_base.h"

#define XA_FLAGS_ALLOC   (1U << 0)
#define XA_FLAGS_ALLOC1  (1U << 1)
#define XA_FLAGS_LOCK_IRQ (1U << 2)

struct xa_limit {
	u32 max;
	u32 min;
};

#define XA_LIMIT(_min, _max) (struct xa_limit){ .min = (_min), .max = (_max) }
#define xa_limit_32b XA_LIMIT(0, U32_MAX)

#define UKSHIM_XA_INITIAL_CAP 64

struct xarray {
	spinlock_t xa_lock;
	unsigned int xa_flags;
	void **slots;
	size_t cap;
};

void xa_init_flags(struct xarray *xa, gfp_t flags);
void xa_destroy(struct xarray *xa);
bool xa_empty(const struct xarray *xa);
void *xa_load(struct xarray *xa, unsigned long index);
void *xa_erase(struct xarray *xa, unsigned long index);
void *xa_store(struct xarray *xa, unsigned long index, void *entry, gfp_t gfp);
int xa_alloc(struct xarray *xa, u32 *id, void *entry, struct xa_limit limit, gfp_t gfp);
void *xa_find(struct xarray *xa, unsigned long *index, unsigned long max, unsigned int filter);
void *xa_find_after(struct xarray *xa, unsigned long *index, unsigned long max, unsigned int filter);

static inline void xa_lock(struct xarray *xa) { spin_lock(&xa->xa_lock); }
static inline void xa_unlock(struct xarray *xa) { spin_unlock(&xa->xa_lock); }
static inline void xa_lock_irq(struct xarray *xa) { spin_lock(&xa->xa_lock); }
static inline void xa_unlock_irq(struct xarray *xa) { spin_unlock(&xa->xa_lock); }

#define XA_PRESENT 0U

#define xa_for_each(xa, index, entry) \
	for ((index) = 0, (entry) = xa_find((xa), &(index), ULONG_MAX, XA_PRESENT); \
	     (entry) != NULL; \
	     (entry) = xa_find_after((xa), &(index), ULONG_MAX, XA_PRESENT))

#endif /* _UKSHIM_LINUX_XARRAY_H */
