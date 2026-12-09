/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_WW_MUTEX_H
#define _UKSHIM_LINUX_WW_MUTEX_H
#include "linux/ukshim_base.h"

#ifndef DEFINE_WW_CLASS
#ifndef DEFINE_WD_CLASS
#define DEFINE_WD_CLASS(classname) struct ww_class classname = { .name = #classname }
#endif
#define DEFINE_WW_CLASS(classname) struct ww_class classname = { .name = #classname }
#endif

static inline void ww_mutex_init(struct ww_mutex *lock, struct ww_class *ww_class)
{
	(void)ww_class;
	mutex_init(&lock->base);
	lock->ctx = NULL;
}

static inline void ww_mutex_destroy(struct ww_mutex *lock)
{
	mutex_destroy(&lock->base);
}

static inline int ww_mutex_lock(struct ww_mutex *lock, struct ww_acquire_ctx *ctx)
{
	if (ctx && lock->ctx == ctx)
		return -EALREADY;
	mutex_lock(&lock->base);
	lock->ctx = ctx;
	return 0;
}

static inline int ww_mutex_lock_interruptible(struct ww_mutex *lock, struct ww_acquire_ctx *ctx)
{
	return ww_mutex_lock(lock, ctx);
}

static inline void ww_mutex_lock_slow(struct ww_mutex *lock, struct ww_acquire_ctx *ctx)
{
	(void)ww_mutex_lock(lock, ctx);
}

static inline int ww_mutex_lock_slow_interruptible(struct ww_mutex *lock, struct ww_acquire_ctx *ctx)
{
	return ww_mutex_lock(lock, ctx);
}

static inline bool __must_check ww_mutex_trylock(struct ww_mutex *lock, struct ww_acquire_ctx *ctx)
{
	if (ctx && lock->ctx == ctx)
		return false;
	if (!mutex_trylock(&lock->base))
		return false;
	lock->ctx = ctx;
	return true;
}

static inline void ww_mutex_unlock(struct ww_mutex *lock)
{
	lock->ctx = NULL;
	mutex_unlock(&lock->base);
}

static inline bool ww_mutex_is_locked(struct ww_mutex *lock)
{
	(void)lock;
	return true;
}

#endif
