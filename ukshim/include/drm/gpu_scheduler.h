/* SPDX-License-Identifier: MIT */
/*
 * Faithful `drm_gpu_scheduler` shim for unmodified `panthor_mmu.c` and
 * `panthor_sched.c` with proper fence refcounting, error propagation, and
 * dynamic dependency arrays.
 */
#ifndef _UKSHIM_DRM_GPU_SCHEDULER_H
#define _UKSHIM_DRM_GPU_SCHEDULER_H

#include "drm/ukshim_drm_base.h"
#include "linux/dma-fence.h"

enum drm_sched_priority {
	DRM_SCHED_PRIORITY_KERNEL = 0,
	DRM_SCHED_PRIORITY_HIGH = 1,
	DRM_SCHED_PRIORITY_NORMAL = 2,
	DRM_SCHED_PRIORITY_LOW = 3,
	DRM_SCHED_PRIORITY_COUNT = 4,
};

enum drm_gpu_sched_stat {
	DRM_GPU_SCHED_STAT_NONE = 0,
	DRM_GPU_SCHED_STAT_RESET = 1,
	DRM_GPU_SCHED_STAT_ENODEV = 2,
	DRM_GPU_SCHED_STAT_NO_HANG = 3,
};

struct drm_gpu_scheduler;
struct drm_sched_job;
struct drm_sched_entity;

struct drm_sched_fence {
	struct dma_fence scheduled;
	struct dma_fence finished;
	struct dma_fence *parent;
	spinlock_t lock;
	atomic_t ref_pair;
};

struct drm_sched_job {
	struct list_head list;
	struct drm_gpu_scheduler *sched;
	struct drm_sched_fence *s_fence;
	struct drm_sched_entity *entity;
	u32 credits;
	struct dma_fence **deps;
	unsigned int num_deps;
	unsigned int cap_deps;
};

struct drm_sched_backend_ops {
	struct dma_fence *(*prepare_job)(struct drm_sched_job *sched_job,
					 struct drm_sched_entity *s_entity);
	struct dma_fence *(*run_job)(struct drm_sched_job *sched_job);
	enum drm_gpu_sched_stat (*timedout_job)(struct drm_sched_job *sched_job);
	void (*free_job)(struct drm_sched_job *sched_job);
	void (*cancel_job)(struct drm_sched_job *sched_job);
};

struct drm_sched_init_args {
	const struct drm_sched_backend_ops *ops;
	struct workqueue_struct *submit_wq;
	struct workqueue_struct *timeout_wq;
	u32 num_rqs;
	u32 credit_limit;
	unsigned int hang_limit;
	long timeout;
	atomic_t *score;
	const char *name;
	struct device *dev;
};

struct drm_gpu_scheduler {
	const struct drm_sched_backend_ops *ops;
	struct workqueue_struct *submit_wq;
	struct workqueue_struct *timeout_wq;
	u32 credit_limit;
	long timeout;
	const char *name;
	struct device *dev;
	struct list_head pending_list;
	spinlock_t job_list_lock;
	struct delayed_work work_tdr;
	bool stopped;
};

struct drm_sched_entity {
	struct drm_gpu_scheduler **sched_list;
	unsigned int num_sched_list;
	enum drm_sched_priority priority;
	struct drm_gpu_scheduler *sched;
	u64 fence_context;
	atomic_t fence_seq;
	bool stopped;
};

int drm_sched_init(struct drm_gpu_scheduler *sched,
		   const struct drm_sched_init_args *args);
void drm_sched_fini(struct drm_gpu_scheduler *sched);
int drm_sched_entity_init(struct drm_sched_entity *entity,
			  enum drm_sched_priority priority,
			  struct drm_gpu_scheduler **sched_list,
			  unsigned int num_sched_list,
			  atomic_t *guilty);
void drm_sched_entity_fini(struct drm_sched_entity *entity);
void drm_sched_entity_destroy(struct drm_sched_entity *entity);
long drm_sched_entity_flush(struct drm_sched_entity *entity, long timeout);
void drm_sched_entity_set_priority(struct drm_sched_entity *entity,
				   enum drm_sched_priority priority);
int drm_sched_job_init(struct drm_sched_job *job,
		       struct drm_sched_entity *entity,
		       u32 credits, void *owner, u64 drm_client_id);
void drm_sched_job_arm(struct drm_sched_job *job);
int drm_sched_job_add_dependency(struct drm_sched_job *job,
				 struct dma_fence *fence);
void drm_sched_job_cleanup(struct drm_sched_job *job);
void drm_sched_entity_push_job(struct drm_sched_job *sched_job);
void drm_sched_stop(struct drm_gpu_scheduler *sched, struct drm_sched_job *bad);
void drm_sched_start(struct drm_gpu_scheduler *sched, int errno_val);
void drm_sched_resubmit_jobs(struct drm_gpu_scheduler *sched);
void drm_sched_wqueue_stop(struct drm_gpu_scheduler *sched);
void drm_sched_wqueue_start(struct drm_gpu_scheduler *sched);
bool drm_sched_wqueue_ready(struct drm_gpu_scheduler *sched);
void drm_sched_fault(struct drm_gpu_scheduler *sched);
void drm_sched_increase_karma(struct drm_sched_job *bad);
void drm_sched_tdr_queue_imm(struct drm_gpu_scheduler *sched);

#endif /* _UKSHIM_DRM_GPU_SCHEDULER_H */
