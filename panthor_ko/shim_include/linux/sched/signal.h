/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_SCHED_SIGNAL_H
#define _UKSHIM_LINUX_SCHED_SIGNAL_H
#include "linux/ukshim_base.h"
static inline int signal_pending_state(unsigned int state, struct task_struct *p)
{
	(void)state; (void)p;
	return 0;
}
static inline int signal_pending(struct task_struct *p)
{
	(void)p;
	return 0;
}
#endif
