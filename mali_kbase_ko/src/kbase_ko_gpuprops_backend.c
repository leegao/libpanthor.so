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

/* Lightweight backing ops for unmodified upstream mali_kbase_mem_pool_group.c */
int kbase_mem_pool_init(struct kbase_mem_pool *pool, size_t max_size,
			size_t order, int group_id, struct kbase_device *kbdev)
{
	if (!pool || !kbdev)
		return -EINVAL;
	memset(pool, 0, sizeof(*pool));
	pool->kbdev = kbdev;
	pool->max_size = max_size;
	pool->order = (uint8_t)order;
	pool->group_id = (uint8_t)group_id;
	pool->initialized = true;
	return 0;
}

void kbase_mem_pool_mark_dying(struct kbase_mem_pool *pool)
{
	if (pool)
		pool->dying = true;
}

void kbase_mem_pool_term(struct kbase_mem_pool *pool)
{
	if (pool)
		pool->initialized = false;
}

int kbase_ko_kbdev_verify_mem_pool_group(void *kbdev_opaque,
					 uint32_t *out_small_inited,
					 uint32_t *out_large_inited)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev)
		return -EINVAL;
	struct kbase_mem_pool_group grp;
	memset(&grp, 0, sizeof(grp));
	int err = kbase_mem_pool_group_init(&grp, kbdev, 4096U, 64U, NULL);
	if (err != 0)
		return err;
	uint32_t si = 0, li = 0;
	for (int i = 0; i < MEMORY_GROUP_MANAGER_NR_GROUPS; i++) {
		if (grp.small[i].initialized && grp.small[i].max_size == 4096U) si++;
		if (grp.large[i].initialized && grp.large[i].max_size == 64U) li++;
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
