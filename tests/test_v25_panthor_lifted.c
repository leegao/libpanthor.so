/*
 * Checkpoint v25 unit tests for newly lifted panthor_ko upstream sources:
 *   - kernel_subset/drivers/iommu/io-pgtable.c
 *   - kernel_subset/drivers/gpu/drm/drm_managed.c
 *   - kernel_subset/drivers/gpu/drm/drm_cache.c
 */

#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>

#include <linux/io-pgtable.h>
#include <linux/iosys-map.h>
#include <drm/drm_device.h>
#include <drm/drm_managed.h>
#include <drm/drm_cache.h>

static int g_tlb_flush_all_count = 0;

static void test_tlb_flush_all(void *cookie)
{
	int *counter = (int *)cookie;
	(*counter)++;
}

static void test_tlb_flush_walk(unsigned long iova, size_t size,
				size_t granule, void *cookie)
{
	(void)iova;
	(void)size;
	(void)granule;
	(void)cookie;
}

static void test_tlb_add_page(struct iommu_iotlb_gather *gather,
			      unsigned long iova, size_t granule,
			      void *cookie)
{
	(void)gather;
	(void)iova;
	(void)granule;
	(void)cookie;
}

static const struct iommu_flush_ops g_test_tlb_ops = {
	.tlb_flush_all = test_tlb_flush_all,
	.tlb_flush_walk = test_tlb_flush_walk,
	.tlb_add_page = test_tlb_add_page,
};

static void *dummy_custom_alloc(void *cookie, size_t size, gfp_t gfp)
{
	(void)cookie;
	(void)size;
	(void)gfp;
	return NULL;
}

static void test_lifted_io_pgtable(void)
{
	struct io_pgtable_cfg cfg;
	struct io_pgtable_ops *ops;

	/* Verify upstream check_custom_allocator() rejects partial alloc/free pair. */
	memset(&cfg, 0, sizeof(cfg));
	cfg.pgsize_bitmap = SZ_4K | SZ_2M;
	cfg.ias = 48;
	cfg.oas = 48;
	cfg.coherent_walk = true;
	cfg.tlb = &g_test_tlb_ops;
	cfg.alloc = dummy_custom_alloc;
	cfg.free = NULL;

	ops = alloc_io_pgtable_ops(ARM_64_LPAE_S1, &cfg, &g_tlb_flush_all_count);
	assert(ops == NULL);

	/* Verify valid ARM_64_LPAE_S1 allocation and TLB flush on free_io_pgtable_ops(). */
	cfg.alloc = NULL;
	g_tlb_flush_all_count = 0;
	ops = alloc_io_pgtable_ops(ARM_64_LPAE_S1, &cfg, &g_tlb_flush_all_count);
	assert(ops != NULL);
	assert(ops->map_pages != NULL);
	assert(ops->unmap_pages != NULL);
	assert(ops->iova_to_phys != NULL);
	assert(cfg.arm_lpae_s1_cfg.ttbr != 0);

	free_io_pgtable_ops(ops);
	assert(g_tlb_flush_all_count == 1);
	printf("  [PASS] lifted io-pgtable.c (custom allocator guard + TLB flush on free)\n");
}

static int g_release_log[4];
static int g_release_log_len = 0;

static void record_release_action(struct drm_device *dev, void *res)
{
	int tag = (int)(intptr_t)res;
	(void)dev;
	assert(g_release_log_len < 4);
	g_release_log[g_release_log_len++] = tag;
}

static void test_lifted_drm_managed(void)
{
	struct drm_device dev;
	void *p1;
	char *dup;
	int ret;

	memset(&dev, 0, sizeof(dev));
	INIT_LIST_HEAD(&dev.managed.resources);
	spin_lock_init(&dev.managed.lock);

	p1 = drmm_kzalloc(&dev, 64, GFP_KERNEL);
	assert(p1 != NULL);
	assert(((const unsigned char *)p1)[0] == 0);
	assert(((const unsigned char *)p1)[63] == 0);

	dup = drmm_kstrdup(&dev, "panthor-v25", GFP_KERNEL);
	assert(dup != NULL);
	assert(strcmp(dup, "panthor-v25") == 0);

	g_release_log_len = 0;
	ret = drmm_add_action_or_reset(&dev, record_release_action, (void *)(intptr_t)1);
	assert(ret == 0);
	ret = drmm_add_action_or_reset(&dev, record_release_action, (void *)(intptr_t)2);
	assert(ret == 0);
	ret = drmm_add_action_or_reset(&dev, record_release_action, (void *)(intptr_t)3);
	assert(ret == 0);

	/* Early release of action #2 must invoke it immediately and unlink it. */
	drmm_release_action(&dev, record_release_action, (void *)(intptr_t)2);
	assert(g_release_log_len == 1);
	assert(g_release_log[0] == 2);

	/* Final managed release must run remaining actions in LIFO order (3, then 1). */
	drm_managed_release(&dev);
	assert(g_release_log_len == 3);
	assert(g_release_log[1] == 3);
	assert(g_release_log[2] == 1);
	assert(list_empty(&dev.managed.resources));
	printf("  [PASS] lifted drm_managed.c (drmm_kzalloc, drmm_kstrdup, early release, LIFO unwind)\n");
}

static void test_lifted_drm_cache(void)
{
	unsigned char src_buf[128];
	unsigned char dst_buf[128];
	struct iosys_map src_map;
	struct iosys_map dst_map;
	size_t i;

	for (i = 0; i < sizeof(src_buf); i++)
		src_buf[i] = (unsigned char)((i * 37U) ^ 0x5AU);
	memset(dst_buf, 0, sizeof(dst_buf));

	iosys_map_set_vaddr(&src_map, src_buf);
	iosys_map_set_vaddr(&dst_map, dst_buf);

	drm_memcpy_from_wc(&dst_map, &src_map, sizeof(src_buf));
	assert(memcmp(src_buf, dst_buf, sizeof(src_buf)) == 0);

	drm_clflush_virt_range(dst_buf, sizeof(dst_buf));
	(void)drm_need_swiotlb(32);
	(void)drm_need_swiotlb(48);

	printf("  [PASS] lifted drm_cache.c (drm_memcpy_from_wc, drm_clflush_virt_range, drm_need_swiotlb)\n");
}

int main(void)
{
	printf("=== Checkpoint v25 panthor_ko lifted-source tests ===\n");
	test_lifted_io_pgtable();
	test_lifted_drm_managed();
	test_lifted_drm_cache();
	printf("ALL v25 panthor_ko lifted-source tests PASSED.\n");
	return 0;
}
