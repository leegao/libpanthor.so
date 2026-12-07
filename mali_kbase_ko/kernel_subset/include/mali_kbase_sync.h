#ifndef _KBASE_UKSHIM_SYNC_H_
#define _KBASE_UKSHIM_SYNC_H_

#include <mali_kbase_fence.h>

struct kbase_sync_fence_info {
	struct dma_fence *fence;
	char name[64];
	int status;
};

void kbase_sync_fence_info_get(struct dma_fence *fence, struct kbase_sync_fence_info *info);

#endif /* _KBASE_UKSHIM_SYNC_H_ */
