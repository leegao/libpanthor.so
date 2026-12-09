#ifndef _KBASE_UKSHIM_SYNC_H_
#define _KBASE_UKSHIM_SYNC_H_

#include <mali_kbase.h>
#include <mali_kbase_fence.h>

struct kbase_sync_fence_info {
	struct dma_fence *fence;
	char name[64];
	int status;
};

const char *kbase_sync_status_string(int status);
int kbase_sync_fence_stream_create(const char *name, int *const out_fd);
int kbase_sync_fence_validate(int fd);
void kbase_sync_fence_info_get(struct dma_fence *fence, struct kbase_sync_fence_info *info);

#endif /* _KBASE_UKSHIM_SYNC_H_ */
