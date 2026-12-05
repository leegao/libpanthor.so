/* SPDX-License-Identifier: MIT */
#include "linux/xarray.h"

#include <stdlib.h>
#include <string.h>

static int xa_ensure_cap(struct xarray *xa, size_t needed)
{
	if (needed <= xa->cap)
		return 0;
	size_t new_cap = xa->cap ? xa->cap : UKSHIM_XA_INITIAL_CAP;
	while (new_cap < needed)
		new_cap *= 2;
	void **new_slots = (void **)realloc(xa->slots, new_cap * sizeof(void *));
	if (!new_slots)
		return -ENOMEM;
	memset(new_slots + xa->cap, 0, (new_cap - xa->cap) * sizeof(void *));
	xa->slots = new_slots;
	xa->cap = new_cap;
	return 0;
}

void xa_init_flags(struct xarray *xa, gfp_t flags)
{
	memset(xa, 0, sizeof(*xa));
	spin_lock_init(&xa->xa_lock);
	xa->xa_flags = flags;
}

void xa_destroy(struct xarray *xa)
{
	if (!xa)
		return;
	free(xa->slots);
	xa->slots = NULL;
	xa->cap = 0;
}

bool xa_empty(const struct xarray *xa)
{
	if (!xa || !xa->slots)
		return true;
	for (size_t i = 0; i < xa->cap; i++) {
		if (xa->slots[i] != NULL)
			return false;
	}
	return true;
}

void *xa_load(struct xarray *xa, unsigned long index)
{
	if (!xa || !xa->slots || index >= xa->cap)
		return NULL;
	return xa->slots[index];
}

void *xa_erase(struct xarray *xa, unsigned long index)
{
	if (!xa)
		return NULL;
	void *old = NULL;
	spin_lock(&xa->xa_lock);
	if (xa->slots && index < xa->cap) {
		old = xa->slots[index];
		xa->slots[index] = NULL;
	}
	spin_unlock(&xa->xa_lock);
	return old;
}

void *xa_store(struct xarray *xa, unsigned long index, void *entry, gfp_t gfp)
{
	(void)gfp;
	if (!xa)
		return ERR_PTR(-EINVAL);
	spin_lock(&xa->xa_lock);
	if (xa_ensure_cap(xa, index + 1) != 0) {
		spin_unlock(&xa->xa_lock);
		return ERR_PTR(-ENOMEM);
	}
	void *old = xa->slots[index];
	xa->slots[index] = entry;
	spin_unlock(&xa->xa_lock);
	return old;
}

int xa_alloc(struct xarray *xa, u32 *id, void *entry, struct xa_limit limit, gfp_t gfp)
{
	(void)gfp;
	if (!xa || !id)
		return -EINVAL;

	u32 start = limit.min;
	if ((xa->xa_flags & XA_FLAGS_ALLOC1) && start == 0)
		start = 1;

	spin_lock(&xa->xa_lock);
	u32 chosen = start;
	while (chosen <= limit.max) {
		if (chosen >= xa->cap) {
			if (xa_ensure_cap(xa, (size_t)chosen + 1) != 0) {
				spin_unlock(&xa->xa_lock);
				return -ENOMEM;
			}
		}
		if (xa->slots[chosen] == NULL) {
			xa->slots[chosen] = entry;
			*id = chosen;
			spin_unlock(&xa->xa_lock);
			return 0;
		}
		if (chosen == limit.max)
			break;
		chosen++;
	}
	spin_unlock(&xa->xa_lock);
	return -EBUSY;
}

void *xa_find(struct xarray *xa, unsigned long *index, unsigned long max, unsigned int filter)
{
	(void)filter;
	if (!xa || !index || !xa->slots)
		return NULL;
	unsigned long end = xa->cap;
	if (max < end)
		end = max + 1;
	for (unsigned long i = *index; i < end; i++) {
		if (xa->slots[i] != NULL) {
			*index = i;
			return xa->slots[i];
		}
	}
	return NULL;
}

void *xa_find_after(struct xarray *xa, unsigned long *index, unsigned long max, unsigned int filter)
{
	if (!index)
		return NULL;
	(*index)++;
	return xa_find(xa, index, max, filter);
}
