/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_KTHREAD_H
#define _UKSHIM_LINUX_KTHREAD_H

#include <linux/ukshim_base.h>

struct kthread_worker {
	int unused;
};

struct kthread_work {
	int unused;
};

#define kthread_run(threadfn, data, namefmt, ...) ((struct task_struct *)NULL)
#define kthread_stop(k) (0)
#define kthread_should_stop() (false)

#endif
