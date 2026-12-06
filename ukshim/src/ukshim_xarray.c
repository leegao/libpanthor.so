/* SPDX-License-Identifier: MIT */
#include "linux/xarray.h"

#include <stdlib.h>
#include <string.h>

static int xa_ensure_cap_locked(struct xarray *xa, size_t needed)
{
	if (needed <= xa->cap)
		return 0;
	size_t new_cap = xa->cap ? xa->cap : UKSHIM_XA_INITIAL_CAP;
	while (new_cap < needed) {
		if (new_cap > (SIZE_MAX / 2))
			return -ENOMEM;
		new_cap *= 2;
	}
	void **new_slots = (void **)realloc(xa->slots, new_cap * sizeof(void *));
	if (!new_slots)
		return -ENOMEM;
	u8 *new_marks = (u8 *)realloc(xa->marks, new_cap * sizeof(u8));
	if (!new_marks) {
		xa->slots = new_slots;
		return -ENOMEM;
	}
	memset(new_slots + xa->cap, 0, (new_cap - xa->cap) * sizeof(void *));
	memset(new_marks + xa->cap, 0, (new_cap - xa->cap) * sizeof(u8));
	xa->slots = new_slots;
	xa->marks = new_marks;
	xa->cap = new_cap;
	return 0;
}

void xa_init_flags(struct xarray *xa, gfp_t flags)
{
	memset(xa, 0, sizeof(*xa));
	spin_lock_init(&xa->xa_lock);
	spin_lock_init(&xa->slot_lock);
	xa->xa_flags = flags;
}

void xa_destroy(struct xarray *xa)
{
	if (!xa)
		return;
	spin_lock(&xa->slot_lock);
	free(xa->slots);
	free(xa->marks);
	xa->slots = NULL;
	xa->marks = NULL;
	xa->cap = 0;
	spin_unlock(&xa->slot_lock);
}

bool xa_empty(struct xarray *xa)
{
	if (!xa)
		return true;
	spin_lock(&xa->slot_lock);
	bool empty = true;
	if (xa->slots) {
		for (size_t i = 0; i < xa->cap; i++) {
			if (xa->slots[i] != NULL) {
				empty = false;
				break;
			}
		}
	}
	spin_unlock(&xa->slot_lock);
	return empty;
}

void *xa_load(struct xarray *xa, unsigned long index)
{
	if (!xa)
		return NULL;
	spin_lock(&xa->slot_lock);
	void *val = (xa->slots && index < xa->cap) ? xa->slots[index] : NULL;
	spin_unlock(&xa->slot_lock);
	return val;
}

void *__xa_erase(struct xarray *xa, unsigned long index)
{
	if (!xa || !xa->slots || index >= xa->cap)
		return NULL;
	void *old = xa->slots[index];
	xa->slots[index] = NULL;
	if (xa->marks)
		xa->marks[index] = 0;
	return old;
}

void *xa_erase(struct xarray *xa, unsigned long index)
{
	if (!xa)
		return NULL;
	spin_lock(&xa->slot_lock);
	void *old = __xa_erase(xa, index);
	spin_unlock(&xa->slot_lock);
	return old;
}

void *__xa_store(struct xarray *xa, unsigned long index, void *entry, gfp_t gfp)
{
	(void)gfp;
	if (!xa)
		return ERR_PTR(-EINVAL);
	if (xa_ensure_cap_locked(xa, index + 1) != 0)
		return ERR_PTR(-ENOMEM);
	void *old = xa->slots[index];
	xa->slots[index] = entry;
	if (!entry && xa->marks)
		xa->marks[index] = 0;
	return old;
}

void *xa_store(struct xarray *xa, unsigned long index, void *entry, gfp_t gfp)
{
	if (!xa)
		return ERR_PTR(-EINVAL);
	spin_lock(&xa->slot_lock);
	void *old = __xa_store(xa, index, entry, gfp);
	spin_unlock(&xa->slot_lock);
	return old;
}

int __xa_alloc(struct xarray *xa, u32 *id, void *entry, struct xa_limit limit, gfp_t gfp)
{
	(void)gfp;
	if (!xa || !id)
		return -EINVAL;

	u32 start = limit.min;
	if ((xa->xa_flags & XA_FLAGS_ALLOC1) && start == 0)
		start = 1;

	u32 chosen = start;
	while (chosen <= limit.max) {
		if (chosen >= xa->cap) {
			if (xa_ensure_cap_locked(xa, (size_t)chosen + 1) != 0)
				return -ENOMEM;
		}
		if (xa->slots[chosen] == NULL) {
			xa->slots[chosen] = entry;
			if (xa->marks)
				xa->marks[chosen] = 0;
			*id = chosen;
			return 0;
		}
		if (chosen == limit.max)
			break;
		chosen++;
	}
	return -EBUSY;
}

int xa_alloc(struct xarray *xa, u32 *id, void *entry, struct xa_limit limit, gfp_t gfp)
{
	if (!xa || !id)
		return -EINVAL;
	spin_lock(&xa->slot_lock);
	int ret = __xa_alloc(xa, id, entry, limit, gfp);
	spin_unlock(&xa->slot_lock);
	return ret;
}

void __xa_set_mark(struct xarray *xa, unsigned long index, xa_mark_t mark)
{
	if (!xa || !xa->slots || !xa->marks || index >= xa->cap || mark >= 8U)
		return;
	if (xa->slots[index] != NULL)
		xa->marks[index] |= (u8)(1U << mark);
}

void xa_set_mark(struct xarray *xa, unsigned long index, xa_mark_t mark)
{
	if (!xa)
		return;
	spin_lock(&xa->slot_lock);
	__xa_set_mark(xa, index, mark);
	spin_unlock(&xa->slot_lock);
}

void __xa_clear_mark(struct xarray *xa, unsigned long index, xa_mark_t mark)
{
	if (!xa || !xa->marks || index >= xa->cap || mark >= 8U)
		return;
	xa->marks[index] &= (u8)~(1U << mark);
}

void xa_clear_mark(struct xarray *xa, unsigned long index, xa_mark_t mark)
{
	if (!xa)
		return;
	spin_lock(&xa->slot_lock);
	__xa_clear_mark(xa, index, mark);
	spin_unlock(&xa->slot_lock);
}

bool xa_get_mark(struct xarray *xa, unsigned long index, xa_mark_t mark)
{
	if (!xa || mark >= 8U)
		return false;
	spin_lock(&xa->slot_lock);
	bool set = (xa->marks && index < xa->cap && (xa->marks[index] & (1U << mark)) != 0);
	spin_unlock(&xa->slot_lock);
	return set;
}

static bool xa_slot_matches(const struct xarray *xa, size_t i, xa_mark_t filter)
{
	if (!xa->slots[i])
		return false;
	if (filter == XA_PRESENT)
		return true;
	if (filter < 8U && xa->marks)
		return (xa->marks[i] & (1U << filter)) != 0;
	return false;
}

void *xa_find(struct xarray *xa, unsigned long *index, unsigned long max, xa_mark_t filter)
{
	if (!xa || !index)
		return NULL;
	/* Note: callers such as xa_for_each_marked may already hold xa_lock;
	 * guard with a re-entrant-safe snapshot when unlocked via pthread_mutex
	 * or direct read. Our spinlock_t is a pthread_mutex_t; since callers like
	 * panthor_sched.c hold xa_lock around xa_for_each_marked, use a recursive
	 * lock or check cap safely without double-locking. */
	if (!xa->slots)
		return NULL;
	size_t cap = xa->cap;
	if (*index >= cap || *index > max)
		return NULL;
	size_t end = cap;
	if (max < cap)
		end = (size_t)max + 1;
	for (size_t i = (size_t)*index; i < end; i++) {
		if (xa_slot_matches(xa, i, filter)) {
			*index = (unsigned long)i;
			return xa->slots[i];
		}
	}
	return NULL;
}

void *xa_find_after(struct xarray *xa, unsigned long *index, unsigned long max, xa_mark_t filter)
{
	if (!index || *index == ULONG_MAX || *index >= max)
		return NULL;
	(*index)++;
	return xa_find(xa, index, max, filter);
}
