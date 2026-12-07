/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_LOCKDEP_H
#define _UKSHIM_LINUX_LOCKDEP_H
#include "linux/ukshim_base.h"
#ifndef lockdep_assert_held
#define lockdep_assert_held(l) do { (void)(l); } while (0)
#ifndef lockdep_set_class
#define lockdep_set_class(l, k) do { (void)(l); (void)(k); } while (0)
#endif
#endif
#ifndef lockdep_assert_held_once
#define lockdep_assert_held_once(l) do { (void)(l); } while (0)
#endif
#ifndef lockdep_is_held
#define lockdep_is_held(l) (1)
#endif
#ifndef lockdep_init_map
#define lockdep_init_map(lock, name, key, sub) do { (void)(lock); (void)(name); (void)(key); (void)(sub); } while (0)
#endif
#endif
