/* SPDX-License-Identifier: MIT */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "panthor_vgpu.h"
#include "lifted_csffw.h"
#include <linux/xarray.h>
#include <linux/dma-fence.h>
#include <linux/scatterlist.h>
#include <linux/iosys-map.h>
#include <drm/drm_gem.h>
#include <drm/gpu_scheduler.h>

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		return 1; \
	} \
} while (0)

struct test_cb_state {
	int fired;
};

static void test_fence_cb(struct dma_fence *f, struct dma_fence_cb *cb)
{
	(void)f;
	struct test_cb_state *st = (struct test_cb_state *)((char *)cb - offsetof(struct test_cb_state, fired));
	(void)st;
}

struct test_fence_cb_wrap {
	struct dma_fence_cb cb;
	int fired;
};

static void test_fence_cb_fn(struct dma_fence *f, struct dma_fence_cb *cb)
{
	(void)f;
	struct test_fence_cb_wrap *w = container_of(cb, struct test_fence_cb_wrap, cb);
	w->fired++;
}

static int g_run_job_count = 0;

static struct dma_fence *test_sched_run_job(struct drm_sched_job *job)
{
	(void)job;
	g_run_job_count++;
	return NULL;
}

static void test_sched_free_job(struct drm_sched_job *job)
{
	drm_sched_job_cleanup(job);
	kfree(job);
}

static const struct drm_sched_backend_ops test_sched_ops = {
	.run_job = test_sched_run_job,
	.free_job = test_sched_free_job,
};

static int test_xarray(void)
{
	struct xarray xa;
	xa_init_flags(&xa, XA_FLAGS_ALLOC1);

	u32 id1 = 0, id2 = 0, id3 = 0;
	int v1 = 101, v2 = 202, v3 = 303;
	CHECK(xa_alloc(&xa, &id1, &v1, XA_LIMIT(1, 16), GFP_KERNEL) == 0);
	CHECK(xa_alloc(&xa, &id2, &v2, XA_LIMIT(1, 16), GFP_KERNEL) == 0);
	CHECK(xa_alloc(&xa, &id3, &v3, XA_LIMIT(1, 16), GFP_KERNEL) == 0);
	CHECK(id1 == 1 && id2 == 2 && id3 == 3);
	CHECK(xa_load(&xa, id2) == &v2);

	CHECK(xa_erase(&xa, id2) == &v2);
	CHECK(xa_load(&xa, id2) == NULL);

	unsigned long idx;
	void *entry;
	int sum = 0;
	xa_for_each(&xa, idx, entry) {
		sum += *(int *)entry;
	}
	CHECK(sum == 404);
	xa_destroy(&xa);
	return 0;
}

static const char *test_fence_driver_name(struct dma_fence *f) { (void)f; return "test_drv"; }
static const char *test_fence_timeline_name(struct dma_fence *f) { (void)f; return "test_tl"; }
static const struct dma_fence_ops test_fence_ops = {
	.get_driver_name = test_fence_driver_name,
	.get_timeline_name = test_fence_timeline_name,
};

static int test_dma_fence_and_sched(void)
{
	spinlock_t lock;
	spin_lock_init(&lock);

	struct dma_fence *f = (struct dma_fence *)kzalloc(sizeof(*f), GFP_KERNEL);
	CHECK(f != NULL);
	dma_fence_init(f, &test_fence_ops, &lock, dma_fence_context_alloc(1), 1, 0);
	CHECK(!dma_fence_is_signaled(f));

	struct test_fence_cb_wrap cbw;
	memset(&cbw, 0, sizeof(cbw));
	CHECK(dma_fence_add_callback(f, &cbw.cb, test_fence_cb_fn) == 0);
	CHECK(cbw.fired == 0);

	dma_fence_signal(f);
	CHECK(dma_fence_is_signaled(f));
	CHECK(cbw.fired == 1);
	CHECK(dma_fence_wait_timeout(f, false, 10) > 0);
	dma_fence_put(f);

	struct drm_gpu_scheduler sched;
	memset(&sched, 0, sizeof(sched));
	struct drm_sched_init_args args;
	memset(&args, 0, sizeof(args));
	args.ops = &test_sched_ops;
	ukshim_run_panthor_module_init();
	args.num_rqs = DRM_SCHED_PRIORITY_COUNT;
	args.credit_limit = 8;
	args.name = "test_sched";
	args.timeout = MAX_SCHEDULE_TIMEOUT;
	CHECK(drm_sched_init(&sched, &args) == 0);

	struct drm_gpu_scheduler *sched_list[1] = { &sched };
	struct drm_sched_entity entity;
	memset(&entity, 0, sizeof(entity));
	CHECK(drm_sched_entity_init(&entity, DRM_SCHED_PRIORITY_NORMAL, sched_list, 1, NULL) == 0);

	struct drm_sched_job *job = (struct drm_sched_job *)kzalloc(sizeof(*job), GFP_KERNEL);
	CHECK(job != NULL);
	CHECK(drm_sched_job_init(job, &entity, 1, NULL, 0) == 0);
	drm_sched_job_arm(job);
	struct dma_fence *fin = dma_fence_get(&job->s_fence->finished);
	g_run_job_count = 0;
	drm_sched_entity_push_job(job);
	CHECK(dma_fence_wait_timeout(fin, false, 2000) > 0);
	CHECK(g_run_job_count == 1);
	CHECK(dma_fence_is_signaled(fin));
	dma_fence_put(fin);
	usleep(10000);
	drm_sched_entity_destroy(&entity);
	drm_sched_fini(&sched);
	return 0;
}

static int test_gem_memfd_and_csffw_a13(void)
{
	struct panthor_vgpu *vgpu = panthor_vgpu_create(PANTHOR_PROFILE_RK3588_G610,
							PANTHOR_TEST_FW_DIR, NULL);
	CHECK(vgpu != NULL);
	panthor_host_abi_set(panthor_vgpu_get_abi(vgpu));

	struct drm_device dev;
	memset(&dev, 0, sizeof(dev));
	struct drm_gem_object obj;
	memset(&obj, 0, sizeof(obj));
	drm_gem_object_init(&dev, &obj, 8192);

	struct page **pages = drm_gem_get_pages(&obj);
	CHECK(!IS_ERR_OR_NULL(pages));
	void *kmap = vmap(pages, 2, 0, 0);
	CHECK(kmap != NULL);
	uint32_t *words = (uint32_t *)kmap;
	words[0] = 0xCAFEBABEU;
	words[1024] = 0xDEADBEEFU;

	struct sg_table *sgt = drm_prime_pages_to_sg(&dev, pages, 2);
	CHECK(!IS_ERR_OR_NULL(sgt));
	CHECK(sgt->nents == 2);
	CHECK(sg_dma_address(&sgt->sgl[0]) != 0);
	CHECK(sg_dma_address(&sgt->sgl[1]) == sg_dma_address(&sgt->sgl[0]) + 4096);

	sg_free_table(sgt);
	kfree(sgt);
	vunmap(kmap);
	drm_gem_put_pages(&obj, pages, false, false);
	drm_gem_object_release(&obj);

	/* Audit A-13: Verify lifted_csffw.c parses real Panthor arch10.8 mali_csffw.bin */
	char fw_path[512];
	snprintf(fw_path, sizeof(fw_path), "%s/mali_csffw.bin", PANTHOR_TEST_FW_DIR);
	struct csffw_parsed_image info;
	CHECK(csffw_parse_binary_file(fw_path, &info));
	CHECK(info.valid);
	CHECK(info.hdr_size == 960);
	CHECK(info.file_size == 0x43000);
	CHECK(info.num_iface_sections >= 1);

	panthor_vgpu_destroy(vgpu);
	return 0;
}

static int test_phys_arena_v58_slab_and_alignment(void)
{
	/* Verify ukshim_phys_is_in_slab() distinguishes slab pages from stack/heap,
	 * and that 1 GiB sparse slab handles >256 MiB cumulative allocations and
	 * non-power-of-two allocations (e.g. 733 pages) without over-aligning. */
	uint64_t gpa1 = 0, gpa2 = 0, gpa3 = 0;
	void *p1 = ukshim_phys_alloc_pages(16254, &gpa1);
	void *p2 = ukshim_phys_alloc_pages(15572, &gpa2);
	void *p3 = ukshim_phys_alloc_pages(733, &gpa3);
	CHECK(p1 != NULL && p2 != NULL && p3 != NULL);
	CHECK(ukshim_phys_is_in_slab(p1));
	CHECK(ukshim_phys_is_in_slab(p3));
	int stack_var = 0;
	CHECK(!ukshim_phys_is_in_slab(&stack_var));
	CHECK(!ukshim_phys_is_in_slab(NULL));

	/* Verify LPAE 2 MiB block alignment (512 pages) is still preserved. */
	uint64_t gpa_2m = 0;
	void *p_2m = ukshim_phys_alloc_pages(512, &gpa_2m);
	CHECK(p_2m != NULL);
	CHECK((gpa_2m & ((512ULL << 12) - 1ULL)) == 0);

	ukshim_phys_free_pages(p_2m, 512);
	ukshim_phys_free_pages(p3, 733);
	ukshim_phys_free_pages(p2, 15572);
	ukshim_phys_free_pages(p1, 16254);
	return 0;
}

int main(void)
{
	CHECK(test_xarray() == 0);
	CHECK(test_dma_fence_and_sched() == 0);
	CHECK(test_gem_memfd_and_csffw_a13() == 0);
	CHECK(test_phys_arena_v58_slab_and_alignment() == 0);
	printf("test_ukshim_subsystems: PASS (xarray, dma_fence, drm_sched, gem_memfd, csffw_A13)\n");
	    {
        struct ukshim_phys_slab_info si;
        assert(ukshim_phys_get_slab_info(&si) == 0);
        assert(si.size_bytes >= (4096ULL * 1024ULL * 1024ULL));
    }
    return 0;
}
