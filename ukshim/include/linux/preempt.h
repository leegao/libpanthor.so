/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_PREEMPT_H
#define _UKSHIM_LINUX_PREEMPT_H
#include "linux/ukshim_base.h"
#define preempt_disable() do {} while (0)
#define preempt_enable() do {} while (0)
#define in_atomic() (false)
#define in_task() (true)
#endif
