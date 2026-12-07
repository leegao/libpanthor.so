/* SPDX_License_Identifier: MIT */
#ifndef _UKSHIM_LINUX_DMA_RESV_H
#define _UKSHIM_LINUX_DMA_RESV_H
#include "linux/ukshim_base.h"

static inline bool dma_resv_trylock(struct dma_resv *obj)
{
	(void)obj;
	return true;
}
static inline long dma_resv_wait_timeout(struct dma_resv *obj,
					 enum dma_resv_usage usage,
					 bool intr, unsigned long timeout)
{
	(void)obj; (void)usage; (void)intr;
	return timeout ? (long)timeout : 1;
}
#endif
