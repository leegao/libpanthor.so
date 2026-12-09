/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_IRQ_WORK_H
#define _UKSHIM_LINUX_IRQ_WORK_H
#include "linux/ukshim_base.h"
struct irq_work {
	void (*func)(struct irq_work *);
};
static inline void init_irq_work(struct irq_work *work, void (*func)(struct irq_work *))
{
	work->func = func;
}
static inline bool irq_work_queue(struct irq_work *work)
{
	if (work && work->func)
		work->func(work);
	return true;
}
static inline void irq_work_sync(struct irq_work *work)
{
	(void)work;
}
#endif
