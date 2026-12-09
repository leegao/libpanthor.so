/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_SHRINKER_H
#define _UKSHIM_LINUX_SHRINKER_H

#include "linux/ukshim_base.h"

#define SHRINK_STOP (~0UL)
#define SHRINK_EMPTY (~0UL - 1)

struct shrink_control {
	gfp_t gfp_mask;
	unsigned long nr_to_scan;
	unsigned long nr_scanned;
	int nid;
};

struct shrinker {
	unsigned long (*count_objects)(struct shrinker *, struct shrink_control *sc);
	unsigned long (*scan_objects)(struct shrinker *, struct shrink_control *sc);
	long batch;
	int seeks;
	unsigned int flags;
	void *private_data;
};

static inline struct shrinker *shrinker_alloc(unsigned int flags, const char *fmt, ...)
{
	struct shrinker *s = (struct shrinker *)kzalloc(sizeof(*s), GFP_KERNEL);
	(void)fmt;
	if (s)
		s->flags = flags;
	return s;
}

static inline void shrinker_register(struct shrinker *shrinker)
{
	(void)shrinker;
}

static inline void shrinker_free(struct shrinker *shrinker)
{
	kfree(shrinker);
}

static inline void fs_reclaim_acquire(gfp_t gfp_mask) { (void)gfp_mask; }
static inline void fs_reclaim_release(gfp_t gfp_mask) { (void)gfp_mask; }
static inline void might_lock(void *lock) { (void)lock; }
static inline bool current_is_kswapd(void) { return false; }
static inline long get_nr_swap_pages(void) { return 0; }

#endif /* _UKSHIM_LINUX_SHRINKER_H */
