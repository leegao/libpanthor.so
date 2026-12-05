/* SPDX-License-Identifier: MIT */
#include "drm/gpu_scheduler.h"

static const char *sched_fence_drv_name(struct dma_fence *f) { (void)f; return "drm_sched"; }
static const char *sched_fence_tl_name(struct dma_fence *f) { (void)f; return "drm_sched"; }
static void sched_fence_release(struct dma_fence *f) { (void)f; }

static const struct dma_fence_ops g_sched_fence_ops = {
	.get_driver_name = sched_fence_drv_name,
	.get_timeline_name = sched_fence_tl_name,
	.release = sched_fence_release,
};

int drm_sched_init(struct drm_gpu_scheduler *sched,
		   const struct drm_sched_init_args *args)
{
	if (!sched || !args)
		return -EINVAL;
	memset(sched, 0, sizeof(*sched));
	sched->ops = args->ops;
	sched->credit_limit = args->credit_limit;
	sched->timeout = args->timeout;
	sched->name = args->name;
	sched->dev = args->dev;
	INIT_LIST_HEAD(&sched->pending_list);
	spin_lock_init(&sched->job_list_lock);
	sched->stopped = false;
	return 0;
}

void drm_sched_fini(struct drm_gpu_scheduler *sched)
{
	if (sched)
		sched->stopped = true;
}

int drm_sched_entity_init(struct drm_sched_entity *entity,
			  enum drm_sched_priority priority,
			  struct drm_gpu_scheduler **sched_list,
			  unsigned int num_sched_list,
			  atomic_t *guilty)
{
	(void)guilty;
	if (!entity)
		return -EINVAL;
	memset(entity, 0, sizeof(*entity));
	entity->priority = priority;
	entity->sched_list = sched_list;
	entity->num_sched_list = num_sched_list;
	entity->sched = (sched_list && num_sched_list > 0) ? sched_list[0] : NULL;
	return 0;
}

void drm_sched_entity_fini(struct drm_sched_entity *entity)
{
	if (entity)
		entity->stopped = true;
}

void drm_sched_entity_destroy(struct drm_sched_entity *entity)
{
	drm_sched_entity_fini(entity);
}

void drm_sched_entity_flush(struct drm_sched_entity *entity, long timeout)
{
	(void)entity; (void)timeout;
}

int drm_sched_job_init(struct drm_sched_job *job,
		       struct drm_sched_entity *entity,
		       u32 credits, void *owner, u64 drm_client_id)
{
	(void)owner; (void)drm_client_id;
	if (!job || !entity)
		return -EINVAL;
	memset(job, 0, sizeof(*job));
	job->entity = entity;
	job->sched = entity->sched;
	job->credits = credits ? credits : 1;
	job->s_fence = (struct drm_sched_fence *)kzalloc(sizeof(*job->s_fence), GFP_KERNEL);
	if (!job->s_fence)
		return -ENOMEM;
	spin_lock_init(&job->s_fence->lock);
	u64 ctx = dma_fence_context_alloc(2);
	dma_fence_init(&job->s_fence->scheduled, &g_sched_fence_ops, &job->s_fence->lock, ctx, 1);
	dma_fence_init(&job->s_fence->finished, &g_sched_fence_ops, &job->s_fence->lock, ctx + 1, 1);
	return 0;
}

void drm_sched_job_arm(struct drm_sched_job *job)
{
	(void)job;
}

int drm_sched_job_add_dependency(struct drm_sched_job *job,
				 struct dma_fence *fence)
{
	if (!job || !fence)
		return 0;
	if (job->num_deps < ARRAY_SIZE(job->deps))
		job->deps[job->num_deps++] = fence;
	return 0;
}

void drm_sched_job_cleanup(struct drm_sched_job *job)
{
	if (!job)
		return;
	for (unsigned int i = 0; i < job->num_deps; i++)
		dma_fence_put(job->deps[i]);
	job->num_deps = 0;
}

static void sched_hw_fence_cb(struct dma_fence *hw_fence, struct dma_fence_cb *cb)
{
	(void)hw_fence;
	struct drm_sched_job *job = (struct drm_sched_job *)cb;
	(void)job;
}

void drm_sched_entity_push_job(struct drm_sched_job *sched_job)
{
	if (!sched_job || !sched_job->sched || !sched_job->sched->ops)
		return;

	for (unsigned int i = 0; i < sched_job->num_deps; i++) {
		if (sched_job->deps[i])
			dma_fence_wait_timeout(sched_job->deps[i], false, 2000);
	}

	dma_fence_signal(&sched_job->s_fence->scheduled);
	struct dma_fence *hw_fence = NULL;
	if (sched_job->sched->ops->run_job)
		hw_fence = sched_job->sched->ops->run_job(sched_job);

	if (IS_ERR(hw_fence)) {
		dma_fence_set_error(&sched_job->s_fence->finished, (int)PTR_ERR(hw_fence));
		dma_fence_signal(&sched_job->s_fence->finished);
	} else if (hw_fence) {
		dma_fence_wait_timeout(hw_fence, false, 2000);
		dma_fence_signal(&sched_job->s_fence->finished);
		dma_fence_put(hw_fence);
	} else {
		dma_fence_signal(&sched_job->s_fence->finished);
	}

	if (sched_job->sched->ops->free_job)
		sched_job->sched->ops->free_job(sched_job);
}

void drm_sched_stop(struct drm_gpu_scheduler *sched, struct drm_sched_job *bad)
{
	(void)bad;
	if (sched)
		sched->stopped = true;
}

void drm_sched_start(struct drm_gpu_scheduler *sched, int errno_val)
{
	(void)errno_val;
	if (sched)
		sched->stopped = false;
}

void drm_sched_resubmit_jobs(struct drm_gpu_scheduler *sched) { (void)sched; }
void drm_sched_wqueue_stop(struct drm_gpu_scheduler *sched) { if (sched) sched->stopped = true; }
void drm_sched_wqueue_start(struct drm_gpu_scheduler *sched) { if (sched) sched->stopped = false; }
bool drm_sched_wqueue_ready(struct drm_gpu_scheduler *sched) { return sched && !sched->stopped; }
void drm_sched_fault(struct drm_gpu_scheduler *sched) { (void)sched; }
