/* SPDX-License-Identifier: MIT */
#include "drm/gpu_scheduler.h"

#include <stdlib.h>

static const char *sched_fence_drv_name(struct dma_fence *f) { (void)f; return "drm_sched"; }
static const char *sched_fence_tl_name(struct dma_fence *f) { (void)f; return "drm_sched"; }

static void sched_fence_scheduled_release(struct dma_fence *f)
{
	struct drm_sched_fence *sf = container_of(f, struct drm_sched_fence, scheduled);
	if (atomic_dec_and_test(&sf->ref_pair)) {
		if (sf->parent)
			dma_fence_put(sf->parent);
		kfree(sf);
	}
}

static void sched_fence_finished_release(struct dma_fence *f)
{
	struct drm_sched_fence *sf = container_of(f, struct drm_sched_fence, finished);
	if (atomic_dec_and_test(&sf->ref_pair)) {
		if (sf->parent)
			dma_fence_put(sf->parent);
		kfree(sf);
	}
}

static const struct dma_fence_ops g_sched_scheduled_ops = {
	.get_driver_name = sched_fence_drv_name,
	.get_timeline_name = sched_fence_tl_name,
	.release = sched_fence_scheduled_release,
};

static const struct dma_fence_ops g_sched_finished_ops = {
	.get_driver_name = sched_fence_drv_name,
	.get_timeline_name = sched_fence_tl_name,
	.release = sched_fence_finished_release,
};

int drm_sched_init(struct drm_gpu_scheduler *sched,
		   const struct drm_sched_init_args *args)
{
	if (!sched || !args)
		return -EINVAL;
	memset(sched, 0, sizeof(*sched));
	sched->ops = args->ops;
	sched->submit_wq = args->submit_wq;
	sched->timeout_wq = args->timeout_wq;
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
	entity->fence_context = dma_fence_context_alloc(2);
	atomic_set(&entity->fence_seq, 0);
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

long drm_sched_entity_flush(struct drm_sched_entity *entity, long timeout)
{
	(void)entity;
	return timeout;
}

void drm_sched_entity_set_priority(struct drm_sched_entity *entity,
				   enum drm_sched_priority priority)
{
	if (entity)
		entity->priority = priority;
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
	atomic_set(&job->s_fence->ref_pair, 2);
	u64 ctx = entity->fence_context ? entity->fence_context : dma_fence_context_alloc(2);
	u64 seq = (u64)atomic_inc_return(&entity->fence_seq);
	dma_fence_init(&job->s_fence->scheduled, &g_sched_scheduled_ops,
		       &job->s_fence->lock, ctx, seq, 0);
	dma_fence_init(&job->s_fence->finished, &g_sched_finished_ops,
		       &job->s_fence->lock, ctx + 1, seq, 0);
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
	if (job->num_deps >= job->cap_deps) {
		unsigned int new_cap = job->cap_deps ? job->cap_deps * 2 : 16;
		struct dma_fence **nd = (struct dma_fence **)realloc(
			job->deps, new_cap * sizeof(struct dma_fence *));
		if (!nd)
			return -ENOMEM;
		job->deps = nd;
		job->cap_deps = new_cap;
	}
	job->deps[job->num_deps++] = fence;
	return 0;
}

void drm_sched_job_cleanup(struct drm_sched_job *job)
{
	if (!job)
		return;
	for (unsigned int i = 0; i < job->num_deps; i++)
		dma_fence_put(job->deps[i]);
	free(job->deps);
	job->deps = NULL;
	job->num_deps = 0;
	job->cap_deps = 0;
	if (job->s_fence) {
		dma_fence_put(&job->s_fence->scheduled);
		dma_fence_put(&job->s_fence->finished);
		job->s_fence = NULL;
	}
}

struct sched_hw_cb_ctx {
	struct dma_fence_cb cb;
	struct work_struct free_work;
	struct drm_sched_job *job;
	struct drm_gpu_scheduler *sched;
	struct dma_fence *hw_fence;
};

static void sched_free_job_work(struct work_struct *w)
{
	struct sched_hw_cb_ctx *ctx = container_of(w, struct sched_hw_cb_ctx, free_work);
	if (ctx->sched && ctx->sched->ops && ctx->sched->ops->free_job)
		ctx->sched->ops->free_job(ctx->job);
	dma_fence_put(ctx->hw_fence);
	kfree(ctx);
}

static void sched_hw_fence_done_cb(struct dma_fence *hw_fence, struct dma_fence_cb *cb)
{
	struct sched_hw_cb_ctx *ctx = container_of(cb, struct sched_hw_cb_ctx, cb);
	if (hw_fence && hw_fence->error)
		dma_fence_set_error(&ctx->job->s_fence->finished, hw_fence->error);
	dma_fence_signal(&ctx->job->s_fence->finished);
	INIT_WORK(&ctx->free_work, sched_free_job_work);
	queue_work(NULL, &ctx->free_work);
}

void drm_sched_entity_push_job(struct drm_sched_job *sched_job)
{
	if (!sched_job || !sched_job->sched || !sched_job->sched->ops)
		return;

	for (unsigned int i = 0; i < sched_job->num_deps; i++) {
		if (sched_job->deps[i])
			dma_fence_wait_timeout(sched_job->deps[i], false, 200);
	}

	dma_fence_signal(&sched_job->s_fence->scheduled);
	struct dma_fence *hw_fence = NULL;
	if (sched_job->sched->ops->run_job)
		hw_fence = sched_job->sched->ops->run_job(sched_job);

	if (IS_ERR(hw_fence)) {
		dma_fence_set_error(&sched_job->s_fence->finished, (int)PTR_ERR(hw_fence));
		dma_fence_signal(&sched_job->s_fence->finished);
		if (sched_job->sched->ops->free_job)
			sched_job->sched->ops->free_job(sched_job);
	} else if (hw_fence) {
		sched_job->s_fence->parent = dma_fence_get(hw_fence);
		struct sched_hw_cb_ctx *ctx = (struct sched_hw_cb_ctx *)kzalloc(sizeof(*ctx), GFP_KERNEL);
		if (ctx) {
			ctx->job = sched_job;
			ctx->sched = sched_job->sched;
			ctx->hw_fence = hw_fence;
			if (dma_fence_add_callback(hw_fence, &ctx->cb, sched_hw_fence_done_cb) != 0) {
				if (hw_fence->error)
					dma_fence_set_error(&sched_job->s_fence->finished, hw_fence->error);
				dma_fence_signal(&sched_job->s_fence->finished);
				if (sched_job->sched->ops->free_job)
					sched_job->sched->ops->free_job(sched_job);
				dma_fence_put(hw_fence);
				kfree(ctx);
			}
		} else {
			dma_fence_signal(&sched_job->s_fence->finished);
			dma_fence_put(hw_fence);
		}
	} else {
		dma_fence_signal(&sched_job->s_fence->finished);
		if (sched_job->sched->ops->free_job)
			sched_job->sched->ops->free_job(sched_job);
	}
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
void drm_sched_increase_karma(struct drm_sched_job *bad) { (void)bad; }
void drm_sched_tdr_queue_imm(struct drm_gpu_scheduler *sched) { (void)sched; }
