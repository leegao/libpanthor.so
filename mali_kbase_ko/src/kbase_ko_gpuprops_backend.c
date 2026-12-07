#include <mali_kbase.h>
#include <mali_kbase_gpuprops.h>
#include <mali_kbase_mem.h>
#include <mali_kbase_mem_pool_group.h>
#include <mali_kbase_gpuprops_private_types.h>
#include <mali_kbase_hwaccess_gpuprops.h>

/*
 * Hardware register dump backend for unmodified upstream mali_kbase_gpuprops.c.
 * Supplies the Mali-G715 MC7 (arch 11.8.0, product_id 0xb802) register profile
 * matching panthor_vgpu.c so both Panthor and mali_kbase report identical HW.
 */
int kbase_backend_gpuprops_get(struct kbase_device *kbdev,
			       struct kbasep_gpuprops_regdump *regdump)
{
	(void)kbdev;
	if (!regdump)
		return -EINVAL;
	memset(regdump, 0, sizeof(*regdump));
	regdump->gpu_id = 0xb8020000U;
	regdump->l2_features = 0x07130206U;
	regdump->core_features = 0x00000000U;
	regdump->tiler_features = 0x00000809U;
	regdump->mem_features = 0x00000001U;
	regdump->mmu_features = 0x00002830U;
	regdump->as_present = 0x000000ffU;
	regdump->js_present = 0x00000000U;
	regdump->thread_max_threads = 2048U;
	regdump->thread_max_workgroup_size = 1024U;
	regdump->thread_max_barrier_size = 1024U;
	regdump->thread_features = 0x0a040400U;
	regdump->thread_tls_alloc = 2048U;
	regdump->texture_features[0] = 0x00fe001eU;
	regdump->texture_features[1] = 0x0000ffffU;
	regdump->texture_features[2] = 0x9f81ffffU;
	regdump->texture_features[3] = 0x00000000U;
	regdump->shader_present = 0x0000007fULL;
	regdump->tiler_present = 0x00000001ULL;
	regdump->l2_present = 0x00000001ULL;
	regdump->stack_present = 0x0000007fULL;
	regdump->coherency_features = 0x00000001U;
	regdump->gpu_features = 0x00000000ULL;
	return 0;
}

int kbase_backend_gpuprops_get_curr_config(struct kbase_device *kbdev,
					   struct kbase_current_config_regdump *curr_config_regdump)
{
	(void)kbdev;
	if (!curr_config_regdump)
		return -EINVAL;
	memset(curr_config_regdump, 0, sizeof(*curr_config_regdump));
	curr_config_regdump->mem_features = 0x00000001U;
	curr_config_regdump->l2_features = 0x07130206U;
	curr_config_regdump->shader_present = 0x0000007fULL;
	curr_config_regdump->l2_present = 0x00000001ULL;
	return 0;
}

int kbase_backend_gpuprops_get_l2_features(struct kbase_device *kbdev,
					   struct kbasep_gpuprops_regdump *regdump)
{
	(void)kbdev;
	if (!regdump)
		return -EINVAL;
	regdump->l2_features = 0x07130206U;
	return 0;
}

int kbase_backend_gpuprops_get_features(struct kbase_device *kbdev,
					struct kbasep_gpuprops_regdump *regdump)
{
	(void)kbdev;
	if (!regdump)
		return -EINVAL;
	regdump->coherency_features = 0x00000001U;
	regdump->gpu_features = 0x00000000ULL;
	return 0;
}

/*
 * Opaque bridge invoked by kbase_ko_device.c so kbase_ko_device.c stays free
 * of kernel shim headers while executing unmodified upstream mali_kbase_gpuprops.c
 * and mali_kbase_disjoint_events.c.
 */
void *kbase_ko_kbdev_create(void)
{
	struct kbase_device *kbdev = (struct kbase_device *)calloc(1, sizeof(*kbdev));
	if (!kbdev)
		return NULL;
	kbdev->dev = &kbdev->dev_storage;
	kbdev->system_coherency = COHERENCY_NONE;
	kbdev->current_gpu_coherency_mode = COHERENCY_NONE;
	atomic_set(&kbdev->pm.active_count, 1);

	kbase_disjoint_init(kbdev);
	if (kbase_gpuprops_init(kbdev) != 0) {
		free(kbdev);
		return NULL;
	}
	kbase_gpuprops_parse_gpu_id(&kbdev->gpu_props.gpu_id, 0xb8020000ULL);
	kbase_hw_set_features_mask(kbdev);
	(void)kbase_hw_set_issues_mask(kbdev);
	if (kbase_gpuprops_populate_user_buffer(kbdev) != 0) {
		kbase_gpuprops_term(kbdev);
		free(kbdev);
		return NULL;
	}
	kbdev->gpu_props_init_done = true;
	return kbdev;
}

void kbase_ko_kbdev_destroy(void *kbdev_opaque)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev)
		return;
	kbase_gpuprops_free_user_buffer(kbdev);
	kbase_gpuprops_term(kbdev);
	free(kbdev);
}

const void *kbase_ko_kbdev_get_gpuprops_buf(void *kbdev_opaque, size_t *out_size)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev) {
		if (out_size) *out_size = 0;
		return NULL;
	}
	if (out_size)
		*out_size = (size_t)kbdev->gpu_props.prop_buffer_size;
	return kbdev->gpu_props.prop_buffer;
}

uint32_t kbase_ko_kbdev_get_disjoint_count(void *kbdev_opaque)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev)
		return 0;
	return (uint32_t)kbase_disjoint_event_get(kbdev);
}

void kbase_ko_kbdev_signal_disjoint(void *kbdev_opaque)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev)
		return;
	kbase_disjoint_event(kbdev);
}

void kbase_ko_kbdev_get_hw_mask_counts(void *kbdev_opaque,
				       uint32_t *out_feature_bits,
				       uint32_t *out_issue_bits)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	uint32_t fc = 0, ic = 0;
	if (kbdev) {
		for (size_t i = 0; i < ARRAY_SIZE(kbdev->hw_features_mask); i++)
			fc += (uint32_t)__builtin_popcountll((unsigned long long)kbdev->hw_features_mask[i]);
		for (size_t i = 0; i < ARRAY_SIZE(kbdev->hw_issues_mask); i++)
			ic += (uint32_t)__builtin_popcountll((unsigned long long)kbdev->hw_issues_mask[i]);
	}
	if (out_feature_bits) *out_feature_bits = fc;
	if (out_issue_bits) *out_issue_bits = ic;
}

/* Userspace backing ops for unmodified upstream mali_kbase_mem_pool.c & mali_kbase_mem_pool_group.c */
#define KBASE_KO_MAX_TRACKED_PAGES 4096U
static struct page *g_tracked_pages[KBASE_KO_MAX_TRACKED_PAGES];
static pthread_mutex_t g_page_tbl_lock = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_next_page_slot = 1U;

phys_addr_t page_to_phys(struct page *p)
{
	return p ? p->phys_addr : 0;
}

struct page *phys_to_page(phys_addr_t phys)
{
	if (phys < 0x10000000ULL)
		return NULL;
	uint32_t slot = (uint32_t)((phys - 0x10000000ULL) >> PAGE_SHIFT);
	if (slot >= KBASE_KO_MAX_TRACKED_PAGES)
		return NULL;
	return g_tracked_pages[slot];
}

static struct page *kbase_ko_mgm_alloc_page(struct memory_group_manager_device *mgm_dev,
					    unsigned int group_id, unsigned int gfp_mask,
					    unsigned int order)
{
	(void)mgm_dev; (void)group_id; (void)gfp_mask;
	size_t npages = (size_t)1U << order;
	struct page *p = (struct page *)calloc(npages, sizeof(*p));
	if (!p)
		return NULL;
	void *mem = calloc(npages, PAGE_SIZE);
	if (!mem) {
		free(p);
		return NULL;
	}
	pthread_mutex_lock(&g_page_tbl_lock);
	uint32_t slot = 0;
	for (uint32_t tries = 0; tries < KBASE_KO_MAX_TRACKED_PAGES; tries++) {
		uint32_t cand = (g_next_page_slot + tries) % KBASE_KO_MAX_TRACKED_PAGES;
		if (cand == 0) continue;
		if (cand + npages <= KBASE_KO_MAX_TRACKED_PAGES) {
			bool free_ok = true;
			for (size_t k = 0; k < npages; k++) {
				if (g_tracked_pages[cand + k] != NULL) { free_ok = false; break; }
			}
			if (free_ok) { slot = cand; g_next_page_slot = (uint32_t)((cand + npages) % KBASE_KO_MAX_TRACKED_PAGES); break; }
		}
	}
	if (slot == 0) {
		pthread_mutex_unlock(&g_page_tbl_lock);
		free(mem);
		free(p);
		return NULL;
	}
	for (size_t k = 0; k < npages; k++) {
		INIT_LIST_HEAD(&p[k].lru);
		p[k].va = (uint8_t *)mem + k * PAGE_SIZE;
		p[k].phys_addr = 0x10000000ULL + ((phys_addr_t)(slot + k) << PAGE_SHIFT);
		p[k].order = order;
		p[k].refcount = 1;
		g_tracked_pages[slot + k] = &p[k];
	}
	pthread_mutex_unlock(&g_page_tbl_lock);
	return p;
}

static void kbase_ko_mgm_free_page(struct memory_group_manager_device *mgm_dev,
				   unsigned int group_id, struct page *p,
				   unsigned int order)
{
	(void)mgm_dev; (void)group_id;
	if (!p)
		return;
	size_t npages = (size_t)1U << order;
	pthread_mutex_lock(&g_page_tbl_lock);
	if (p->phys_addr >= 0x10000000ULL) {
		uint32_t slot = (uint32_t)((p->phys_addr - 0x10000000ULL) >> PAGE_SHIFT);
		for (size_t k = 0; k < npages && slot + k < KBASE_KO_MAX_TRACKED_PAGES; k++)
			g_tracked_pages[slot + k] = NULL;
	}
	pthread_mutex_unlock(&g_page_tbl_lock);
	free(p->va);
	free(p);
}

int kbase_alloc_page_metadata(struct kbase_device *kbdev, struct page *p, dma_addr_t dma_addr,
			      u8 group_id)
{
	if (!p) return -EINVAL;
	struct kbase_page_metadata *md = (struct kbase_page_metadata *)calloc(1, sizeof(*md));
	if (!md) return -ENOMEM;
	md->kbdev = kbdev;
	md->dma_addr = dma_addr;
	md->group_id = group_id;
	spin_lock_init(&md->migrate_lock);
	p->private_data = md;
	return 0;
}

void kbase_free_page_later(struct kbase_device *kbdev, struct page *p)
{
	(void)kbdev;
	if (p && p->private_data) {
		free(p->private_data);
		p->private_data = NULL;
	}
}

void kbase_csf_scheduler_pages_defer_ctrl_add_pool(struct kbase_mem_pool *pool) { (void)pool; }
void kbase_csf_scheduler_pages_defer_ctrl_drop_pool(struct kbase_mem_pool *pool, bool from_defer_ctrl) { (void)pool; (void)from_defer_ctrl; }
u32 kbase_csf_scheduler_get_protm_seq_num(struct kbase_device *kbdev) { (void)kbdev; return 0; }
bool is_csf_scheduler_protm_seq_completed(struct kbase_device *kbdev, u32 seq_num) { (void)kbdev; (void)seq_num; return true; }
bool kbase_mem_is_pmode_deferral_required(struct kbase_device *kbdev) { (void)kbdev; return false; }
unsigned int kbase_get_timeout_ms(struct kbase_device *kbdev, int selector) { (void)kbdev; (void)selector; return 1000U; }

static void ensure_mgm_init(struct kbase_device *kbdev)
{
	if (!kbdev->mgm_dev) {
		kbdev->default_mgm_dev.ops.mgm_alloc_page = kbase_ko_mgm_alloc_page;
		kbdev->default_mgm_dev.ops.mgm_free_page = kbase_ko_mgm_free_page;
		kbdev->mgm_dev = &kbdev->default_mgm_dev;
	}
}

int kbase_ko_kbdev_verify_mem_pool_group(void *kbdev_opaque,
					 uint32_t *out_small_inited,
					 uint32_t *out_large_inited)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev)
		return -EINVAL;
	ensure_mgm_init(kbdev);
	struct kbase_mem_pool_group grp;
	memset(&grp, 0, sizeof(grp));
	int err = kbase_mem_pool_group_init(&grp, kbdev, 4096U, 64U, NULL);
	if (err != 0)
		return err;
	uint32_t si = 0, li = 0;
	for (int i = 0; i < MEMORY_GROUP_MANAGER_NR_GROUPS; i++) {
		if (grp.small[i].kbdev == kbdev && grp.small[i].max_size == 4096U) si++;
		if (grp.large[i].kbdev == kbdev && grp.large[i].max_size == 64U) li++;
	}
	/* Exercise real unmodified mali_kbase_mem_pool.c grow, alloc_pages, free_pages, trim */
	struct tagged_addr pages[4];
	memset(pages, 0, sizeof(pages));
	if (kbase_mem_pool_grow(&grp.small[0], 4, NULL) != 0) {
		kbase_mem_pool_group_term(&grp);
		return -ENOMEM;
	}
	if (kbase_mem_pool_size(&grp.small[0]) != 4U) {
		kbase_mem_pool_group_term(&grp);
		return -EIO;
	}
	if (kbase_mem_pool_alloc_pages(&grp.small[0], 4, pages, false, NULL) != 4) {
		kbase_mem_pool_group_term(&grp);
		return -EIO;
	}
	if (kbase_mem_pool_size(&grp.small[0]) != 0U) {
		kbase_mem_pool_group_term(&grp);
		return -EIO;
	}
	kbase_mem_pool_free_pages(&grp.small[0], 4, pages, false, false);
	if (kbase_mem_pool_size(&grp.small[0]) != 4U) {
		kbase_mem_pool_group_term(&grp);
		return -EIO;
	}
	kbase_mem_pool_trim(&grp.small[0], 1);
	if (kbase_mem_pool_size(&grp.small[0]) != 1U) {
		kbase_mem_pool_group_term(&grp);
		return -EIO;
	}
	kbase_mem_pool_group_mark_dying(&grp);
	for (int i = 0; i < MEMORY_GROUP_MANAGER_NR_GROUPS; i++) {
		if (!grp.small[i].dying || !grp.large[i].dying)
			return -EIO;
	}
	kbase_mem_pool_group_term(&grp);
	if (out_small_inited) *out_small_inited = si;
	if (out_large_inited) *out_large_inited = li;
	return 0;
}

/* Backing ops for unmodified mali_kbase_fence_ops.c & csf/mali_kbase_csf_sync.c */
#include <mali_kbase_fence.h>
#include <mali_kbase_sync.h>
#include <mali_kbase_csf_util.h>
#include <mali_kbase_csf_sync.h>

long dma_fence_default_wait(struct dma_fence *fence, bool intr, long timeout)
{
	(void)intr;
	if (!fence)
		return -EINVAL;
	return fence->status != 0 ? (timeout > 0 ? timeout : 1) : 0;
}

void kbase_sync_fence_info_get(struct dma_fence *fence, struct kbase_sync_fence_info *info)
{
	if (!info)
		return;
	memset(info, 0, sizeof(*info));
	info->fence = fence;
	if (!fence)
		return;
	info->status = fence->status;
	if (fence->ops && fence->ops->get_timeline_name)
		snprintf(info->name, sizeof(info->name), "%s",
			 fence->ops->get_timeline_name(fence));
}

void *kbase_phy_alloc_mapping_get(struct kbase_context *kctx, u64 gpu_addr,
				  struct kbase_vmap_struct **mapping)
{
	if (!kctx || !mapping)
		return NULL;
	*mapping = NULL;
	for (size_t i = 0; i < kctx->cqs_map_count; i++) {
		if (kctx->cqs_maps[i].gpu_va == gpu_addr) {
			*mapping = (struct kbase_vmap_struct *)kctx->cqs_maps[i].host_va;
			return kctx->cqs_maps[i].host_va;
		}
	}
	return NULL;
}

void kbase_phy_alloc_mapping_put(struct kbase_context *kctx,
				 struct kbase_vmap_struct *mapping)
{
	(void)kctx;
	(void)mapping;
}

int kbase_ko_kbdev_verify_fence_and_csf_sync(void *kbdev_opaque,
					     char *kcpu_dump_out, size_t kcpu_dump_cap,
					     char *gpu_dump_out, size_t gpu_dump_cap)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev)
		return -EINVAL;

	/* 1. Exercise unmodified mali_kbase_fence_ops.c */
	struct module dummy_mod = { .refcnt = 1 };
	struct kbase_kcpu_dma_fence_meta *meta =
		(struct kbase_kcpu_dma_fence_meta *)kzalloc(sizeof(*meta), GFP_KERNEL);
	struct kbase_kcpu_dma_fence *kf =
		(struct kbase_kcpu_dma_fence *)kzalloc(sizeof(*kf), GFP_KERNEL);
	if (!meta || !kf) {
		kfree(meta);
		kfree(kf);
		return -ENOMEM;
	}
	kbase_refcount_set(&meta->refcount, 1);
	meta->kbdev = kbdev;
	meta->kctx_id = 7;
	snprintf(meta->timeline_name, sizeof(meta->timeline_name), "mali-kcpu-0-7");
	atomic_inc(&kbdev->live_fence_metadata);

	kf->base.ops = &kbase_fence_ops;
	kf->base.context = 0x1001ULL;
	kf->base.seqno = 42ULL;
	atomic_set(&kf->base.refcount, 1);
	kf->base.status = 1;
	kf->metadata = meta;
	kf->module = &dummy_mod;

	if (strcmp(kbase_fence_ops.get_driver_name(&kf->base), KBASE_DRV_NAME) != 0)
		return -EIO;
	if (strcmp(kbase_fence_ops.get_timeline_name(&kf->base), "mali-kcpu-0-7") != 0)
		return -EIO;
	if (!kbase_fence_ops.enable_signaling(&kf->base))
		return -EIO;
	char seq_buf[32];
	memset(seq_buf, 0, sizeof(seq_buf));
	kbase_fence_ops.fence_value_str(&kf->base, seq_buf, (int)sizeof(seq_buf));
	if (strcmp(seq_buf, "42") != 0)
		return -EIO;
	if (kbase_kcpu_dma_fence_get(&kf->base) != kf)
		return -EIO;

	/* 2. Exercise unmodified csf/mali_kbase_csf_sync.c KCPU dump */
	struct kbase_context kctx;
	memset(&kctx, 0, sizeof(kctx));
	kctx.kbdev = kbdev;
	kctx.id = 7;
	kctx.tgid = 1234;

	u32 cqs32_live = 0x00000005U;
	u64 cqs64_live = 0x1122334455667788ULL;
	kctx.cqs_maps[0].gpu_va = 0x20001000ULL;
	kctx.cqs_maps[0].host_va = &cqs32_live;
	kctx.cqs_maps[1].gpu_va = 0x20002000ULL;
	kctx.cqs_maps[1].host_va = &cqs64_live;
	kctx.cqs_map_count = 2;

	struct kbase_kcpu_command_queue kq;
	memset(&kq, 0, sizeof(kq));
	kq.id = 1;
	kq.start_offset = 0;
	kq.num_pending_cmds = 4;
	kq.command_started = true;

	kq.commands[0].type = BASE_KCPU_COMMAND_TYPE_FENCE_SIGNAL;
	kq.commands[0].info.fence.fence = &kf->base;
	kq.commands[0].info.fence.force_signaled = false;

	struct base_cqs_wait_info cqs_wait_obj = { .addr = 0x20001000ULL, .val = 7U };
	kq.commands[1].type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT;
	kq.commands[1].info.cqs_wait.objs = &cqs_wait_obj;
	kq.commands[1].info.cqs_wait.nr_objs = 1;

	struct base_cqs_set_operation_info cqs_set_op = {
		.addr = 0x20002000ULL, .val = 0x10ULL,
		.operation = BASEP_CQS_SET_OPERATION_ADD,
		.data_type = BASEP_CQS_DATA_TYPE_U64,
	};
	kq.commands[2].type = BASE_KCPU_COMMAND_TYPE_CQS_SET_OPERATION;
	kq.commands[2].info.cqs_set_operation.objs = &cqs_set_op;
	kq.commands[2].info.cqs_set_operation.nr_objs = 1;

	struct base_cqs_wait_operation_info cqs_wait_op = {
		.addr = 0x20002000ULL, .val = 0x99ULL,
		.operation = BASEP_CQS_WAIT_OPERATION_GT,
		.data_type = BASEP_CQS_DATA_TYPE_U64,
	};
	kq.commands[3].type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT_OPERATION;
	kq.commands[3].info.cqs_wait_operation.objs = &cqs_wait_op;
	kq.commands[3].info.cqs_wait_operation.nr_objs = 1;

	set_bit(1, kctx.csf.kcpu_queues.in_use);
	kctx.csf.kcpu_queues.array[1] = &kq;

	struct kbasep_printer kcpu_pr = {
		.buf = kcpu_dump_out, .cap = kcpu_dump_cap, .len = 0
	};
	if (kcpu_dump_out && kcpu_dump_cap > 0)
		kcpu_dump_out[0] = '\0';
	int rc = kbasep_csf_sync_kcpu_dump_print(&kctx, &kcpu_pr);
	if (rc != 0)
		return rc;

	/* 3. Exercise unmodified csf/mali_kbase_csf_sync.c GPU ringbuffer dump */
	u64 ring_words[512];
	memset(ring_words, 0, sizeof(ring_words));
	/* MOVE r0, 0x20002000 (opcode 0x01, dest=0, imm48=0x20002000) */
	ring_words[0] = ((u64)0x01ULL << 56) | ((u64)0ULL << 48) | 0x20002000ULL;
	/* MOVE32 r2, 0x0000002a (opcode 0x02, dest=2, imm32=0x2a) */
	ring_words[1] = ((u64)0x02ULL << 56) | ((u64)2ULL << 48) | 0x0000002aULL;
	/* MOVE32 r3, 0x00000001 (opcode 0x02, dest=3, imm32=0x01) */
	ring_words[2] = ((u64)0x02ULL << 56) | ((u64)3ULL << 48) | 0x00000001ULL;
	/* SYNC_WAIT64 [r0], r2, GT (opcode 0x35, src0=0, src1=2, cond=1 GT) */
	ring_words[3] = ((u64)0x35ULL << 56) | ((u64)0ULL << 40) | ((u64)2ULL << 32) | ((u64)1ULL << 28);

	struct page ring_page = { .va = ring_words };
	struct tagged_addr ring_pages[1] = { { .tagged_addr = (uintptr_t)&ring_page } };
	struct kbase_mem_phy_alloc phy_alloc = { .pages = ring_pages };
	struct kbase_va_region va_reg = { .gpu_alloc = &phy_alloc };

	u64 user_io_buf[(2 * PAGE_SIZE) / sizeof(u64)];
	memset(user_io_buf, 0, sizeof(user_io_buf));
	user_io_buf[0] = 32ULL; /* CS_INSERT = 4 instructions = 32 bytes */
	user_io_buf[PAGE_SIZE / sizeof(u64)] = 0ULL; /* CS_EXTRACT = 0 */

	struct kbase_queue_group grp;
	memset(&grp, 0, sizeof(grp));
	grp.kctx = &kctx;
	grp.handle = 3;
	grp.csg_nr = 0;

	struct kbase_queue gq;
	memset(&gq, 0, sizeof(gq));
	gq.kctx = &kctx;
	gq.group = &grp;
	gq.queue_reg = &va_reg;
	gq.user_io_addr = user_io_buf;
	gq.size = 4096U;
	gq.csi_index = 2;
	gq.enabled = true;
	grp.bound_queues[0] = &gq;

	kbdev->csf.global_iface.group_num = 1;
	kbdev->csf.scheduler.csg_slots[0].resident_group = &grp;

	struct kbasep_printer gpu_pr = {
		.buf = gpu_dump_out, .cap = gpu_dump_cap, .len = 0
	};
	if (gpu_dump_out && gpu_dump_cap > 0)
		gpu_dump_out[0] = '\0';
	rc = kbasep_csf_sync_gpu_dump_print(&kctx, &gpu_pr);
	kbdev->csf.scheduler.csg_slots[0].resident_group = NULL;
	kbdev->csf.global_iface.group_num = 0;
	if (rc != 0)
		return rc;

	/* 4. Release fence via unmodified kbase_fence_release() */
	dma_fence_put(&kf->base);
	if (dummy_mod.refcnt != 0)
		return -EIO;
	if (atomic_read(&kbdev->live_fence_metadata) != 0)
		return -EIO;

	return 0;
}
