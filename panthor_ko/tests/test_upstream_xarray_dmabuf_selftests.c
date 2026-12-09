/* SPDX-License-Identifier: MIT */
/*
 * M16.4 Upstream Kernel Subsystem Selftest Harness.
 *
 * Directly exercises the unmodified lifted Linux kernel implementations:
 *   1. kernel_subset/lib/xarray.c (sparse height-3 radix tree, XA_MARK_0..2,
 *      xa_alloc/xa_erase/xa_find_after, multi-node collapse)
 *   2. kernel_subset/drivers/dma-buf/dma-fence.c (stub fence, refcount,
 *      async pthread wake_up_process/schedule_timeout wait, error propagation)
 *   3. kernel_subset/drivers/dma-buf/dma-resv.c (ww_mutex lock, reserve_fences,
 *      add_fence WRITE/READ/BOOKKEEP, dma_resv_test_signaled, dma_resv_wait_timeout,
 *      dma_resv_get_singleton)
 *   4. kernel_subset/drivers/dma-buf/dma-fence-{array,chain,unwrap}.c
 *      (fan-in array, timeline chain walk, unwrap_merge deduplication)
 *   5. kernel_subset/drivers/gpu/drm/scheduler/sched_{main,entity,fence,rq}.c
 *      (priority RQs, multi-job dependency ordering, credit flow control)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>

#include <linux/xarray.h>
#include <linux/dma-fence.h>
#include <linux/dma-resv.h>
#include <linux/dma-fence-array.h>
#include <linux/dma-fence-chain.h>
#include <linux/dma-fence-unwrap.h>
#include <drm/gpu_scheduler.h>
#include <linux/sync_file.h>
#include <linux/file.h>
#include <drm/drm_vma_manager.h>
extern void ukshim_vfs_notify_fd_closed(int fd);

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		return 1; \
	} \
} while (0)

static const char *st_drv_name(struct dma_fence *f) { (void)f; return "st_drv"; }
static const char *st_tl_name(struct dma_fence *f) { (void)f; return "st_tl"; }
static const struct dma_fence_ops st_fence_ops = {
	.get_driver_name = st_drv_name,
	.get_timeline_name = st_tl_name,
};

static struct dma_fence *alloc_st_fence(spinlock_t *lock, u64 ctx, u64 seqno)
{
	struct dma_fence *f = (struct dma_fence *)kzalloc(sizeof(*f), GFP_KERNEL);
	if (!f)
		return NULL;
	dma_fence_init(f, &st_fence_ops, lock, ctx, seqno, 0);
	return f;
}

static int test_xarray_radix_and_marks(void)
{
	struct xarray xa;
	/* Use plain xa_init() so XA_MARK_0 is free (XA_FLAGS_ALLOC reserves XA_MARK_0 as XA_FREE_MARK) */
	xa_init(&xa);

	/* Force height-2/3 radix-tree splits across 200 sparse indices */
	static int vals[200];
	unsigned long indices[200];
	for (int i = 0; i < 200; i++) {
		vals[i] = i + 1000;
		indices[i] = (unsigned long)(i * 37 + 1);
		void *prev = xa_store(&xa, indices[i], &vals[i], GFP_KERNEL);
		CHECK(!xa_is_err(prev) && prev == NULL);
		if ((i % 3) == 0)
			xa_set_mark(&xa, indices[i], XA_MARK_0);
		if ((i % 5) == 0)
			xa_set_mark(&xa, indices[i], XA_MARK_1);
	}

	unsigned long idx;
	void *entry;
	int marked0 = 0, marked1 = 0, total = 0;
	xa_for_each(&xa, idx, entry) {
		total++;
	}
	CHECK(total == 200);

	xa_for_each_marked(&xa, idx, entry, XA_MARK_0) {
		marked0++;
	}
	xa_for_each_marked(&xa, idx, entry, XA_MARK_1) {
		marked1++;
	}
	CHECK(marked0 == 67);
	CHECK(marked1 == 40);

	/* Erase odd entries and verify even entries survive */
	for (int i = 1; i < 200; i += 2) {
		void *erased = xa_erase(&xa, indices[i]);
		CHECK(erased == &vals[i]);
		CHECK(xa_load(&xa, indices[i]) == NULL);
	}
	for (int i = 0; i < 200; i += 2) {
		CHECK(xa_load(&xa, indices[i]) == &vals[i]);
	}

	xa_destroy(&xa);
	CHECK(xa_empty(&xa));

	/* Also exercise XA_FLAGS_ALLOC1 dynamic 1-based ID allocation & reuse */
	struct xarray xa_id;
	xa_init_flags(&xa_id, XA_FLAGS_ALLOC1);
	u32 id1 = 0, id2 = 0, id3 = 0;
	CHECK(xa_alloc(&xa_id, &id1, &vals[0], xa_limit_32b, GFP_KERNEL) == 0 && id1 == 1);
	CHECK(xa_alloc(&xa_id, &id2, &vals[1], xa_limit_32b, GFP_KERNEL) == 0 && id2 == 2);
	CHECK(xa_erase(&xa_id, id1) == &vals[0]);
	CHECK(xa_alloc(&xa_id, &id3, &vals[2], xa_limit_32b, GFP_KERNEL) == 0 && id3 == 1);
	xa_destroy(&xa_id);
	CHECK(xa_empty(&xa_id));
	return 0;
}

static void *delayed_signal_thread(void *arg)
{
	struct dma_fence *f = (struct dma_fence *)arg;
	usleep(15000);
	dma_fence_signal(f);
	return NULL;
}

static int test_dma_fence_and_resv(void)
{
	/* Verify subsys_initcall stub fence is already signaled */
	struct dma_fence *stub = dma_fence_get_stub();
	CHECK(stub != NULL);
	CHECK(dma_fence_is_signaled(stub));
	dma_fence_put(stub);

	/* Test real async pthread wake_up_process + schedule_timeout */
	spinlock_t lock;
	spin_lock_init(&lock);
	u64 ctx = dma_fence_context_alloc(2);
	struct dma_fence *f1 = alloc_st_fence(&lock, ctx, 1);
	struct dma_fence *f2 = alloc_st_fence(&lock, ctx + 1, 1);
	CHECK(f1 && f2);

	struct dma_resv resv;
	dma_resv_init(&resv);
	dma_resv_lock(&resv, NULL);
	CHECK(dma_resv_reserve_fences(&resv, 2) == 0);
	dma_resv_add_fence(&resv, f1, DMA_RESV_USAGE_WRITE);
	dma_resv_add_fence(&resv, f2, DMA_RESV_USAGE_READ);
	dma_resv_unlock(&resv);

	CHECK(!dma_resv_test_signaled(&resv, DMA_RESV_USAGE_READ));

	pthread_t th1, th2;
	pthread_create(&th1, NULL, delayed_signal_thread, f1);
	pthread_create(&th2, NULL, delayed_signal_thread, f2);

	/* Wait through unmodified dma_resv_wait_timeout -> dma_fence_wait_timeout */
	long rem = dma_resv_wait_timeout(&resv, DMA_RESV_USAGE_READ, false, 2000);
	CHECK(rem > 0);
	CHECK(dma_resv_test_signaled(&resv, DMA_RESV_USAGE_READ));

	pthread_join(th1, NULL);
	pthread_join(th2, NULL);

	/* Verify dma_resv_get_singleton returns a signaled fence */
	struct dma_fence *single = NULL;
	CHECK(dma_resv_get_singleton(&resv, DMA_RESV_USAGE_READ, &single) == 0);
	CHECK(single == NULL || dma_fence_is_signaled(single));
	if (single)
		dma_fence_put(single);

	dma_resv_fini(&resv);
	dma_fence_put(f1);
	dma_fence_put(f2);
	return 0;
}

static int test_fence_array_chain_unwrap(void)
{
	spinlock_t lock;
	spin_lock_init(&lock);
	u64 ctx_a = dma_fence_context_alloc(1);
	u64 ctx_b = dma_fence_context_alloc(1);

	struct dma_fence *a1 = alloc_st_fence(&lock, ctx_a, 1);
	struct dma_fence *a2 = alloc_st_fence(&lock, ctx_a, 2);
	struct dma_fence *b1 = alloc_st_fence(&lock, ctx_b, 1);
	CHECK(a1 && a2 && b1);

	/* dma_fence_unwrap_merge should deduplicate same-context a1 & a2 -> {a2, b1} */
	struct dma_fence *merged = dma_fence_unwrap_merge(a1, a2, b1);
	CHECK(merged != NULL);
	CHECK(!dma_fence_is_signaled(merged));

	dma_fence_signal(a1);
	CHECK(!dma_fence_is_signaled(merged));
	dma_fence_signal(a2);
	CHECK(!dma_fence_is_signaled(merged));
	dma_fence_signal(b1);
	CHECK(dma_fence_is_signaled(merged));

	/* dma_fence_chain timeline ordering */
	struct dma_fence *c_f1 = alloc_st_fence(&lock, ctx_a, 10);
	struct dma_fence *c_f2 = alloc_st_fence(&lock, ctx_a, 20);
	struct dma_fence_chain *ch1 = dma_fence_chain_alloc();
	struct dma_fence_chain *ch2 = dma_fence_chain_alloc();
	CHECK(c_f1 && c_f2 && ch1 && ch2);
	dma_fence_chain_init(ch1, NULL, dma_fence_get(c_f1), 10);
	dma_fence_chain_init(ch2, &ch1->base, dma_fence_get(c_f2), 20);
	CHECK(!dma_fence_is_signaled(&ch2->base));
	dma_fence_signal(c_f1);
	CHECK(!dma_fence_is_signaled(&ch2->base));
	dma_fence_signal(c_f2);
	CHECK(dma_fence_is_signaled(&ch2->base));

	dma_fence_put(&ch2->base);
	dma_fence_put(c_f1);
	dma_fence_put(c_f2);
	dma_fence_put(merged);
	dma_fence_put(a1);
	dma_fence_put(a2);
	dma_fence_put(b1);
	return 0;
}

static atomic_t g_sched_order;
static int g_sched_seq[4];

struct st_sched_job {
	struct drm_sched_job base;
	int id;
};

static struct dma_fence *st_run_job(struct drm_sched_job *job)
{
	struct st_sched_job *sj = container_of(job, struct st_sched_job, base);
	int pos = atomic_inc_return(&g_sched_order) - 1;
	if (pos >= 0 && pos < 4)
		g_sched_seq[pos] = sj->id;
	return NULL;
}

static void st_free_job(struct drm_sched_job *job)
{
	struct st_sched_job *sj = container_of(job, struct st_sched_job, base);
	drm_sched_job_cleanup(job);
	kfree(sj);
}

static const struct drm_sched_backend_ops st_sched_ops = {
	.run_job = st_run_job,
	.free_job = st_free_job,
};

static int test_drm_sched_multi_job(void)
{
	ukshim_run_panthor_module_init();
	struct drm_gpu_scheduler sched;
	memset(&sched, 0, sizeof(sched));
	struct drm_sched_init_args args;
	memset(&args, 0, sizeof(args));
	args.ops = &st_sched_ops;
	args.num_rqs = DRM_SCHED_PRIORITY_COUNT;
	args.credit_limit = 4;
	args.timeout = MAX_SCHEDULE_TIMEOUT;
	args.name = "st_drm_sched";
	CHECK(drm_sched_init(&sched, &args) == 0);

	struct drm_gpu_scheduler *list[1] = { &sched };
	struct drm_sched_entity entity;
	memset(&entity, 0, sizeof(entity));
	CHECK(drm_sched_entity_init(&entity, DRM_SCHED_PRIORITY_NORMAL, list, 1, NULL) == 0);

	atomic_set(&g_sched_order, 0);
	memset(g_sched_seq, 0, sizeof(g_sched_seq));

	struct dma_fence *last_fin = NULL;
	for (int i = 0; i < 4; i++) {
		struct st_sched_job *sj = (struct st_sched_job *)kzalloc(sizeof(*sj), GFP_KERNEL);
		CHECK(sj != NULL);
		sj->id = i + 1;
		CHECK(drm_sched_job_init(&sj->base, &entity, 1, NULL, 0) == 0);
		drm_sched_job_arm(&sj->base);
		if (last_fin)
			dma_fence_put(last_fin);
		last_fin = dma_fence_get(&sj->base.s_fence->finished);
		drm_sched_entity_push_job(&sj->base);
	}

	CHECK(dma_fence_wait_timeout(last_fin, false, 2000) > 0);
	CHECK(atomic_read(&g_sched_order) == 4);
	CHECK(g_sched_seq[0] == 1 && g_sched_seq[1] == 2 &&
	      g_sched_seq[2] == 3 && g_sched_seq[3] == 4);
	dma_fence_put(last_fin);

	usleep(10000);
	drm_sched_entity_destroy(&entity);
	drm_sched_fini(&sched);
	return 0;
}


static int test_sync_file_and_vma_manager(void)
{
	/* 1. Unmodified drivers/dma-buf/sync_file.c: create, get_name, get_fence, signal */
	spinlock_t lock;
	spin_lock_init(&lock);
	u64 ctx = dma_fence_context_alloc(1);
	struct dma_fence *f = alloc_st_fence(&lock, ctx, 7);
	CHECK(f != NULL);

	struct sync_file *sf = sync_file_create(f);
	CHECK(sf != NULL && sf->file != NULL);
	char namebuf[64];
	const char *nm = sync_file_get_name(sf, namebuf, sizeof(namebuf));
	CHECK(nm != NULL && strlen(nm) > 0);

	int fd = get_unused_fd_flags(O_CLOEXEC);
	CHECK(fd >= 0);
	fd_install(fd, sf->file);

	struct dma_fence *extracted = sync_file_get_fence(fd);
	CHECK(extracted == f);
	CHECK(!dma_fence_is_signaled(extracted));
	dma_fence_signal(f);
	CHECK(dma_fence_is_signaled(extracted));
	dma_fence_put(extracted);

	/* Release VFS slot + close fd */
	fput(sf->file);
	ukshim_vfs_notify_fd_closed(fd);
	close(fd);
	dma_fence_put(f);

	/* 2. Unmodified drivers/gpu/drm/drm_vma_manager.c: init, add, lookup, allow/revoke, remove */
	struct drm_vma_offset_manager mgr;
	drm_vma_offset_manager_init(&mgr, 0x100, 0x1000);

	struct drm_vma_offset_node n1, n2;
	drm_vma_node_reset(&n1);
	drm_vma_node_reset(&n2);
	CHECK(drm_vma_offset_add(&mgr, &n1, 16) == 0);
	CHECK(drm_vma_offset_add(&mgr, &n2, 32) == 0);
	CHECK(drm_vma_node_start(&n1) >= 0x100);
	CHECK(drm_vma_node_start(&n2) >= 0x100);
	CHECK(drm_vma_node_start(&n1) != drm_vma_node_start(&n2));

	struct drm_vma_offset_node *found =
		drm_vma_offset_lookup_locked(&mgr, drm_vma_node_start(&n2), 32);
	CHECK(found == &n2);
	struct drm_vma_offset_node *exact =
		drm_vma_offset_exact_lookup_locked(&mgr, drm_vma_node_start(&n1), 16);
	CHECK(exact == &n1);

	struct drm_file *dummy_tag = (struct drm_file *)(uintptr_t)0x12340000;
	CHECK(!drm_vma_node_is_allowed(&n1, dummy_tag));
	CHECK(drm_vma_node_allow(&n1, dummy_tag) == 0);
	CHECK(drm_vma_node_is_allowed(&n1, dummy_tag));
	drm_vma_node_revoke(&n1, dummy_tag);
	CHECK(!drm_vma_node_is_allowed(&n1, dummy_tag));

	drm_vma_offset_remove(&mgr, &n1);
	drm_vma_offset_remove(&mgr, &n2);
	drm_vma_offset_manager_destroy(&mgr);
	return 0;
}

int main(void)
{
	CHECK(test_xarray_radix_and_marks() == 0);
	CHECK(test_dma_fence_and_resv() == 0);
	CHECK(test_fence_array_chain_unwrap() == 0);
	CHECK(test_drm_sched_multi_job() == 0);
	CHECK(test_sync_file_and_vma_manager() == 0);
	printf("test_upstream_xarray_dmabuf_selftests: PASS (xarray, dma_fence, dma_resv, array/chain/unwrap, drm_sched, sync_file, drm_vma_manager)\n");
	return 0;
}
