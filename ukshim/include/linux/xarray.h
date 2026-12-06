/* SPDX-License-Identifier: MIT */
/*
 * Thread-safe userspace XArray shim matching Linux `XA_FLAGS_ALLOC`,
 * `XA_FLAGS_ALLOC1`, and 3-bit per-slot search marks (`XA_MARK_0..2`).
 */
#ifndef _UKSHIM_LINUX_XARRAY_H
#define _UKSHIM_LINUX_XARRAY_H

#include "linux/ukshim_base.h"

#define XA_FLAGS_ALLOC    (1U << 0)
#define XA_FLAGS_ALLOC1   (1U << 1)
#define XA_FLAGS_LOCK_IRQ (1U << 2)

typedef unsigned int xa_mark_t;
#define XA_MARK_0         ((xa_mark_t)0U)
#define XA_MARK_1         ((xa_mark_t)1U)
#define XA_MARK_2         ((xa_mark_t)2U)
#define XA_PRESENT        ((xa_mark_t)8U)

struct xa_limit {
	u32 max;
	u32 min;
};

#define XA_LIMIT(_min, _max) (struct xa_limit){ .min = (_min), .max = (_max) }
#define xa_limit_32b XA_LIMIT(0, U32_MAX)

#define UKSHIM_XA_INITIAL_CAP 64

struct xarray {
	spinlock_t xa_lock;
	spinlock_t slot_lock;
	unsigned int xa_flags;
	void **slots;
	u8 *marks;
	size_t cap;
};

void xa_init_flags(struct xarray *xa, gfp_t flags);
static inline void xa_init(struct xarray *xa) { xa_init_flags(xa, 0); }
void xa_destroy(struct xarray *xa);
bool xa_empty(struct xarray *xa);
void *xa_load(struct xarray *xa, unsigned long index);
void *xa_erase(struct xarray *xa, unsigned long index);
void *__xa_erase(struct xarray *xa, unsigned long index);
void *xa_store(struct xarray *xa, unsigned long index, void *entry, gfp_t gfp);
void *__xa_store(struct xarray *xa, unsigned long index, void *entry, gfp_t gfp);
int xa_alloc(struct xarray *xa, u32 *id, void *entry, struct xa_limit limit, gfp_t gfp);
int __xa_alloc(struct xarray *xa, u32 *id, void *entry, struct xa_limit limit, gfp_t gfp);
void xa_set_mark(struct xarray *xa, unsigned long index, xa_mark_t mark);
void __xa_set_mark(struct xarray *xa, unsigned long index, xa_mark_t mark);
void xa_clear_mark(struct xarray *xa, unsigned long index, xa_mark_t mark);
void __xa_clear_mark(struct xarray *xa, unsigned long index, xa_mark_t mark);
bool xa_get_mark(struct xarray *xa, unsigned long index, xa_mark_t mark);
void *xa_find(struct xarray *xa, unsigned long *index, unsigned long max, xa_mark_t filter);
void *xa_find_after(struct xarray *xa, unsigned long *index, unsigned long max, xa_mark_t filter);

static inline void xa_lock(struct xarray *xa) { spin_lock(&xa->xa_lock); }
static inline void xa_unlock(struct xarray *xa) { spin_unlock(&xa->xa_lock); }
static inline void xa_lock_irq(struct xarray *xa) { spin_lock(&xa->xa_lock); }
static inline void xa_unlock_irq(struct xarray *xa) { spin_unlock(&xa->xa_lock); }
static inline void xa_lock_bh(struct xarray *xa) { spin_lock(&xa->xa_lock); }
static inline void xa_unlock_bh(struct xarray *xa) { spin_unlock(&xa->xa_lock); }

#define xa_for_each(xa, index, entry) \
	for ((index) = 0, (entry) = xa_find((xa), &(index), ULONG_MAX, XA_PRESENT); \
	     (entry) != NULL; \
	     (entry) = xa_find_after((xa), &(index), ULONG_MAX, XA_PRESENT))

#define xa_for_each_marked(xa, index, entry, filter) \
	for ((index) = 0, (entry) = xa_find((xa), &(index), ULONG_MAX, (filter)); \
	     (entry) != NULL; \
	     (entry) = xa_find_after((xa), &(index), ULONG_MAX, (filter)))

#endif /* _UKSHIM_LINUX_XARRAY_H */
