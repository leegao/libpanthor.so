/* SPDX_License_Identifier: MIT */
/*
 * Linux 6.12+ `guard(...)` / `scoped_guard(...)` implemented via GCC/Clang
 * `__attribute__((__cleanup__))` for unmodified Panthor sources.
 */
#ifndef _LINUX_CLEANUP_H
#define _LINUX_CLEANUP_H

#include "linux/ukshim_base.h"

#define __PASTE(a, b) a##b
#define ___PASTE(a, b) __PASTE(a, b)
#define __UNIQUE_ID(prefix) ___PASTE(___PASTE(__UNIQUE_ID_, prefix), __COUNTER__)

#define __cleanup(func) __attribute__((__cleanup__(func)))

/* spinlock_irqsave guard */
typedef spinlock_t *ukshim_guard_spinlock_irqsave_t;
static inline ukshim_guard_spinlock_irqsave_t
ukshim_guard_spinlock_irqsave_init(spinlock_t *l)
{
	spin_lock(l);
	return l;
}
static inline void
ukshim_guard_spinlock_irqsave_exit(ukshim_guard_spinlock_irqsave_t *lp)
{
	if (*lp)
		spin_unlock(*lp);
}

/* spinlock guard */
typedef spinlock_t *ukshim_guard_spinlock_t;
static inline ukshim_guard_spinlock_t ukshim_guard_spinlock_init(spinlock_t *l)
{
	spin_lock(l);
	return l;
}
static inline void ukshim_guard_spinlock_exit(ukshim_guard_spinlock_t *lp)
{
	if (*lp)
		spin_unlock(*lp);
}

/* mutex guard */
typedef struct mutex *ukshim_guard_mutex_t;
static inline ukshim_guard_mutex_t ukshim_guard_mutex_init(struct mutex *m)
{
	mutex_lock(m);
	return m;
}
static inline void ukshim_guard_mutex_exit(ukshim_guard_mutex_t *mp)
{
	if (*mp)
		mutex_unlock(*mp);
}

/* pm_runtime_active guard */
typedef struct device *ukshim_guard_pm_runtime_active_t;
static inline ukshim_guard_pm_runtime_active_t
ukshim_guard_pm_runtime_active_init(struct device *dev)
{
	pm_runtime_resume_and_get(dev);
	return dev;
}
static inline void
ukshim_guard_pm_runtime_active_exit(ukshim_guard_pm_runtime_active_t *dp)
{
	if (*dp)
		pm_runtime_put(*dp);
}

#define guard(_name) \
	ukshim_guard_##_name##_t __UNIQUE_ID(guard) \
		__cleanup(ukshim_guard_##_name##_exit) = \
		ukshim_guard_##_name##_init

#define scoped_guard(_name, args...) \
	for (ukshim_guard_##_name##_t scope \
		__cleanup(ukshim_guard_##_name##_exit) = \
		ukshim_guard_##_name##_init(args), \
	     *done = NULL; !done; done = (void *)1)


#define DEFINE_CLASS(_name, _type, _exit, _init, _init_args...) \
	typedef _type class_##_name##_t; \
	static inline void class_##_name##_destructor(_type *p) { _type _T = *p; _exit; } \
	static inline _type class_##_name##_constructor(_init_args) { _type t = _init; return t; }

#define CLASS(_name, var) \
	class_##_name##_t var __cleanup(class_##_name##_destructor) = class_##_name##_constructor

#endif /* _LINUX_CLEANUP_H */
