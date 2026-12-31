#include <linux/seq_file.h>
#include <mali_kbase.h>
#include <linux/ukshim_phys_arena.h>
#include <mali_kbase_reset_gpu.h>
#include <mali_kbase_gpuprops.h>
#include <mali_kbase_mem.h>
extern struct memory_group_manager_device kbase_native_mgm_dev;
#include <mali_kbase_mem_pool_group.h>
#include <mali_kbase_gpuprops_private_types.h>
#include <mali_kbase_hwaccess_gpuprops.h>
#include <backend/gpu/mali_kbase_cache_policy_backend.h>
#include <backend/gpu/mali_kbase_l2_mmu_config.h>
#include <csf/mali_kbase_csf_protected_memory.h>
#include <csf/mali_kbase_csf_timeout.h>
#include <mali_kbase_csf_firmware.h>
extern void kbase_device_list_term(struct kbase_device *kbdev);

/*
 * kbase_backend_gpuprops_get(), kbase_backend_gpuprops_get_curr_config(), and
 * kbase_backend_gpuprops_get_l2_features() are now provided by unmodified
 * upstream backend/gpu/mali_kbase_gpuprops_backend.c reading from kbdev->reg
 * through hw_access/mali_kbase_hw_access.c, mali_kbase_hw_access_real_hw.c,
 * and hw_access/regmap/mali_kbase_regmap_csf.c.
 */
static void kbase_ko_mmio_write32_raw(u8 *base, u32 off, u32 val)
{
	memcpy(base + off, &val, sizeof(val));
}

static void kbase_ko_mmio_write64_raw(u8 *base, u32 off, u64 val)
{
	memcpy(base + off, &val, sizeof(val));
}

static void kbase_ko_populate_g715_mmio(u8 *reg)
{
	kbase_ko_mmio_write32_raw(reg, 0x000, 0xb8020000U); /* GPU_ID: Mali-G715 arch 11.8.0 */
	kbase_ko_mmio_write32_raw(reg, 0x004, 0x07130206U); /* L2_FEATURES */
	kbase_ko_mmio_write32_raw(reg, 0x008, 0x00000000U); /* CORE_FEATURES */
	kbase_ko_mmio_write32_raw(reg, 0x00c, 0x00000809U); /* TILER_FEATURES */
	kbase_ko_mmio_write32_raw(reg, 0x010, 0x00000001U); /* MEM_FEATURES */
	kbase_ko_mmio_write32_raw(reg, 0x014, 0x00002830U); /* MMU_FEATURES */
	kbase_ko_mmio_write32_raw(reg, 0x018, 0x000000ffU); /* AS_PRESENT */
	kbase_ko_mmio_write64_raw(reg, 0x060, 0x00000000ULL); /* GPU_FEATURES */
	kbase_ko_mmio_write32_raw(reg, 0x0a0, 2048U);       /* THREAD_MAX_THREADS */
	kbase_ko_mmio_write32_raw(reg, 0x0a4, 1024U);       /* THREAD_MAX_WORKGROUP_SIZE */
	kbase_ko_mmio_write32_raw(reg, 0x0a8, 1024U);       /* THREAD_MAX_BARRIER_SIZE */
	kbase_ko_mmio_write32_raw(reg, 0x0ac, 0x0a040400U); /* THREAD_FEATURES */
	kbase_ko_mmio_write32_raw(reg, 0x0b0, 0x00fe001eU); /* TEXTURE_FEATURES_0 */
	kbase_ko_mmio_write32_raw(reg, 0x0b4, 0x0000ffffU); /* TEXTURE_FEATURES_1 */
	kbase_ko_mmio_write32_raw(reg, 0x0b8, 0x9f81ffffU); /* TEXTURE_FEATURES_2 */
	kbase_ko_mmio_write32_raw(reg, 0x0bc, 0x00000000U); /* TEXTURE_FEATURES_3 */
	kbase_ko_mmio_write64_raw(reg, 0x100, 0x0000007fULL); /* SHADER_PRESENT */
	kbase_ko_mmio_write64_raw(reg, 0x110, 0x00000001ULL); /* TILER_PRESENT */
	kbase_ko_mmio_write64_raw(reg, 0x120, 0x00000001ULL); /* L2_PRESENT */
	kbase_ko_mmio_write32_raw(reg, 0x300, 0x00000001U); /* COHERENCY_FEATURES */
	kbase_ko_mmio_write64_raw(reg, 0xe00, 0x0000007fULL); /* STACK_PRESENT */
}

extern void kbase_ko_register_mmio_window(void *base, size_t size);
extern void kbase_ko_register_active_kbdev(struct kbase_device *kbdev);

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
static int kbase_ko_native_protm_enable(struct protected_mode_device *pdev)
{
	struct kbase_device *kbdev = pdev ? (struct kbase_device *)pdev->data : NULL;
	if (kbdev)
		kbdev->protected_mode = true;
	return 0;
}

static int kbase_ko_native_protm_disable(struct protected_mode_device *pdev)
{
	struct kbase_device *kbdev = pdev ? (struct kbase_device *)pdev->data : NULL;
	if (kbdev) {
		kbdev->protected_mode = false;
		kbdev->pm.backend.reset_done = true;
	}
	return 0;
}

static const struct protected_mode_ops g_kbase_ko_protected_ops = {
	.protected_mode_enable = kbase_ko_native_protm_enable,
	.protected_mode_disable = kbase_ko_native_protm_disable,
};

static struct protected_mode_device g_kbase_ko_protected_dev;

void *kbase_ko_kbdev_create(void)
{
	struct kbase_device *kbdev = (struct kbase_device *)calloc(1, sizeof(*kbdev));
	if (!kbdev)
		return NULL;
	kbdev->dev = &kbdev->dev_storage;
#ifdef MALI_KBASE_VARIANT_VX504X08X
	kbdev->model = kbdev;
#endif
	spin_lock_init(&kbdev->hwaccess_lock);
	spin_lock_init(&kbdev->mmu_mask_change);
	for (u32 as_i = 0; as_i < BASE_MAX_NR_AS; as_i++)
		kbdev->as[as_i].number = (u8)as_i;
	kbdev->system_coherency = COHERENCY_NONE;
	kbdev->current_gpu_coherency_mode = COHERENCY_NONE;
#ifdef MALI_KBASE_VARIANT_VX504X08X
	kbdev->pm.active_count = 1;
	kbdev->pm.backend.gpu_powered = true;
#else
	atomic_set(&kbdev->pm.active_count, 1);
#endif
	kbdev->pm.backend.l2_state = KBASE_L2_ON;

	u8 *mmio_reg = (u8 *)calloc(1, KBASE_DEVICE_REG_SIZE);
	if (!mmio_reg) {
		free(kbdev);
		return NULL;
	}
	kbase_ko_populate_g715_mmio(mmio_reg);
	kbdev->reg = mmio_reg;
	kbdev->reg_size = KBASE_DEVICE_REG_SIZE;
	kbdev->as_free = (1U << BASE_MAX_NR_AS) - 1U;
	kbdev->lowest_gpu_freq_khz = 100000U;
	kbase_ko_register_mmio_window(mmio_reg, KBASE_DEVICE_REG_SIZE);
	kbase_ko_register_active_kbdev(kbdev);

#ifndef MALI_KBASE_VARIANT_VX504X08X
	if (kbase_io_init(kbdev) != 0) {
		free(mmio_reg);
		free(kbdev);
		return NULL;
	}
	kbase_io_clear_status(kbdev->io, KBASE_IO_STATUS_GPU_OFF);
#endif

	kbase_gpuprops_parse_gpu_id(&kbdev->gpu_props.gpu_id, kbase_reg_get_gpu_id(kbdev));
	if (kbase_regmap_init(kbdev) != 0) {
#ifndef MALI_KBASE_VARIANT_VX504X08X
	#ifndef MALI_KBASE_VARIANT_VX504X08X
	kbase_io_term(kbdev);
#endif
#endif
		free(mmio_reg);
		free(kbdev);
		return NULL;
	}
	kbase_hw_set_features_mask(kbdev);
	(void)kbase_hw_set_issues_mask(kbdev);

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
	kbdev->va_region_slab = kmem_cache_create("kbase_va_region",
						  sizeof(struct kbase_va_region),
						  0, 0, NULL);
	if (!kbdev->va_region_slab) {
		kbase_gpuprops_free_user_buffer(kbdev);
		kbase_gpuprops_term(kbdev);
		free(kbdev);
		return NULL;
	}
	kbase_cache_set_coherency_mode(kbdev, COHERENCY_NONE);
	kbase_mmu_hw_enable_fault(kbdev, &kbdev->as[0], KBASE_MMU_FAULT_TYPE_PAGE);
	(void)kbase_set_mmu_quirks(kbdev);
	(void)kbase_backend_time_init(kbdev);
#ifndef MALI_KBASE_VARIANT_VX504X08X
	kbase_io_clear_status(kbdev->io, KBASE_IO_STATUS_GPU_OFF);
#endif
	(void)kbase_csf_timeout_init(kbdev);
	(void)kbase_csf_protected_memory_init(kbdev);
	kbdev->mmu_mode = kbase_mmu_mode_get_aarch64();
	g_kbase_ko_protected_dev.data = kbdev;
	kbdev->protected_dev = &g_kbase_ko_protected_dev;
	kbdev->protected_ops = &g_kbase_ko_protected_ops;
	if (!kbdev->mgm_dev) {
		kbdev->mgm_dev = &kbase_native_mgm_dev;
	}
	init_rwsem(&kbdev->csf.mmu_sync_sem);
	mutex_init(&kbdev->csf.reg_lock);
	mutex_init(&kbdev->dma_buf_lock);
	mutex_init(&kbdev->kctx_list_lock);
	INIT_LIST_HEAD(&kbdev->kctx_list);
	INIT_LIST_HEAD(&kbdev->entry);
	kbdev->process_root = RB_ROOT;
	kbdev->as_free = (1UL << BASE_MAX_NR_AS) - 1UL;
	kbdev->nr_hw_address_spaces = BASE_MAX_NR_AS;
	INIT_LIST_HEAD(&kbdev->csf.user_reg.list);
#ifdef MALI_KBASE_VARIANT_VX504X08X
	{
		struct kbase_mem_pool_config pgd_cfg = { .max_size = 64 };
		struct kbase_mem_pool_config fw_small_cfg = { .max_size = 64 };
		struct kbase_mem_pool_config fw_large_cfg = { .max_size = 16 };
		kbase_mem_pool_group_config_set_max_size(&kbdev->mem_pool_defaults, 4096U);
		(void)kbase_mem_pool_init(&kbdev->pgd_mem_pool, &pgd_cfg, 0, 0, kbdev, NULL);
		(void)kbase_mem_pool_group_init(&kbdev->mem_pools, kbdev, &kbdev->mem_pool_defaults, NULL);
		(void)kbase_mem_pool_init(&kbdev->fw_mem_pools.small, &fw_small_cfg, 0, 0, kbdev, NULL);
		(void)kbase_mem_pool_init(&kbdev->fw_mem_pools.large, &fw_large_cfg, 9, 0, kbdev, NULL);
	}
#else
	(void)kbase_mem_pool_init(&kbdev->pgd_mem_pool, 64, 0, 0, kbdev);
	(void)kbase_mem_pool_group_init(&kbdev->mem_pools, kbdev, 4096U, 64U, NULL);
	(void)kbase_mem_pool_init(&kbdev->fw_mem_pools.small, 64, 0, 0, kbdev);
	(void)kbase_mem_pool_init(&kbdev->fw_mem_pools.large, 16, 9, 0, kbdev);
#endif
	if (kbdev->gpu_props.curr_config.l2_present == 0)
		kbdev->gpu_props.curr_config.l2_present = kbdev->gpu_props.l2_present ? kbdev->gpu_props.l2_present : 0x1ULL;
	if (kbdev->gpu_props.curr_config.shader_present == 0)
		kbdev->gpu_props.curr_config.shader_present = kbdev->gpu_props.shader_present ? kbdev->gpu_props.shader_present : 0x7fULL;
	mutex_init(&kbdev->fw_load_lock);
	mutex_init(&kbdev->mmu_hw_mutex);
	kbdev->csf.scheduler.csg_slots = kbdev->csf.scheduler.csg_slots_storage;
	(void)kbase_csf_firmware_early_init(kbdev);
	(void)kbase_csf_firmware_late_init(kbdev);
	(void)kbase_csf_scheduler_early_init(kbdev);
	(void)kbase_sysfs_init(kbdev);
	(void)kbase_reset_gpu_init(kbdev);
	/* Configure 3 standard Mali IRQ lines (JOB=32, MMU=33, GPU=34) and install upstream ISRs
	 * BEFORE booting CSF firmware so MCU_CONTROL=AUTO raises the real JOB_IRQ_GLOBAL_IF ISR. */
	kbdev->nr_irqs = 3U;
	kbdev->irqs[0].irq = 32U;
	kbdev->irqs[1].irq = 33U;
	kbdev->irqs[2].irq = 34U;
	{
		extern int kbase_install_interrupts(struct kbase_device *kbdev);
		(void)kbase_install_interrupts(kbdev);
	}
	if (kbdev->reg) {
		u32 all_mask = 0xFFFFFFFFU;
		memcpy((u8 *)kbdev->reg + 0x28U, &all_mask, sizeof(all_mask));   /* GPU_IRQ_MASK */
		memcpy((u8 *)kbdev->reg + 0x1008U, &all_mask, sizeof(all_mask)); /* JOB_IRQ_MASK */
		memcpy((u8 *)kbdev->reg + 0x2008U, &all_mask, sizeof(all_mask)); /* MMU_IRQ_MASK */
	}
	mutex_lock(&kbdev->fw_load_lock);
	if (kbase_csf_firmware_load_init(kbdev) == 0) {
		kbdev->csf.firmware_inited = true;
		kbdev->pm.backend.mcu_desired = true;
		kbdev->pm.backend.l2_desired = true;
		kbdev->pm.backend.mcu_state = KBASE_MCU_ON;
	}
	mutex_unlock(&kbdev->fw_load_lock);
	kbdev->gpu_props_init_done = true;
	return kbdev;
}

void kbase_ko_kbdev_destroy(void *kbdev_opaque)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev)
		return;
	if (kbdev->va_region_slab) {
		kmem_cache_destroy(kbdev->va_region_slab);
		kbdev->va_region_slab = NULL;
	}
	extern void kbase_ko_lifted_unregister_kbdev(struct kbase_device *kbdev);
	kbase_ko_lifted_unregister_kbdev(kbdev);
	{
		extern void kbase_release_interrupts(struct kbase_device *kbdev);
		kbase_release_interrupts(kbdev);
	}
	kbase_sysfs_term(kbdev);
	kbase_reset_gpu_term(kbdev);
	if (kbdev->csf.firmware_inited) {
		unsigned long flags;
		spin_lock_irqsave(&kbdev->hwaccess_lock, flags);
		kbdev->pm.backend.mcu_desired = false;
		kbdev->pm.backend.l2_desired = false;
		kbdev->pm.backend.mcu_state = KBASE_MCU_OFF;
		kbdev->pm.backend.l2_state = KBASE_L2_OFF;
		spin_unlock_irqrestore(&kbdev->hwaccess_lock, flags);
		kbase_csf_firmware_unload_term(kbdev);
		kbdev->csf.firmware_inited = false;
	}
	kbase_csf_firmware_early_term(kbdev);
	kbase_ko_async_quiesce_range(kbdev, sizeof(*kbdev));
	kbase_mem_pool_term(&kbdev->fw_mem_pools.large);
	kbase_mem_pool_term(&kbdev->fw_mem_pools.small);
	kbase_mem_pool_group_term(&kbdev->mem_pools);
	kbase_mem_pool_term(&kbdev->pgd_mem_pool);
	kbase_csf_protected_memory_term(kbdev);
	kbase_csf_timeout_term(kbdev);
	kbase_gpuprops_free_user_buffer(kbdev);
	kbase_gpuprops_term(kbdev);
	kbase_regmap_term(kbdev);
#ifndef MALI_KBASE_VARIANT_VX504X08X
	kbase_io_term(kbdev);
#endif
	kbase_ko_register_active_kbdev(NULL);
	kbase_ko_register_mmio_window(NULL, 0);
	free((void *)kbdev->reg);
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
#define KBASE_KO_MAX_TRACKED_PAGES 1048576U
static struct page *g_tracked_pages[KBASE_KO_MAX_TRACKED_PAGES];
static pthread_mutex_t g_page_tbl_lock = PTHREAD_MUTEX_INITIALIZER;

struct kbase_ko_ext_page_region {
	uint64_t gpa;
	size_t nr_pages;
	struct page *pages;
};

static struct kbase_ko_ext_page_region *g_ext_page_regions = NULL;
static size_t g_ext_page_region_count = 0;
static size_t g_ext_page_region_cap = 0;

phys_addr_t page_to_phys(struct page *p)
{
	return p ? p->phys_addr : 0;
}

struct page *phys_to_page(phys_addr_t phys)
{
	/* Mask out upper AArch64 LPAE attribute bits [63:48] and sub-page offset [11:0]. */
	phys &= 0x0000FFFFFFFFF000ULL;
	if (phys < UKSHIM_GPA_BASE)
		return NULL;
	uint64_t slot = (uint64_t)((phys - UKSHIM_GPA_BASE) >> PAGE_SHIFT);
	if (slot < KBASE_KO_MAX_TRACKED_PAGES)
		return g_tracked_pages[slot];
	pthread_mutex_lock(&g_page_tbl_lock);
	for (size_t i = 0; i < g_ext_page_region_count; i++) {
		struct kbase_ko_ext_page_region *r = &g_ext_page_regions[i];
		uint64_t end = r->gpa + ((uint64_t)r->nr_pages << PAGE_SHIFT);
		if (phys >= r->gpa && phys < end) {
			struct page *res = &r->pages[(phys - r->gpa) >> PAGE_SHIFT];
			pthread_mutex_unlock(&g_page_tbl_lock);
			return res;
		}
	}
	pthread_mutex_unlock(&g_page_tbl_lock);
	return NULL;
}

struct page *kbase_ko_register_external_pages(void *host_va, size_t size, uint64_t *out_gpa)
{
	if (!host_va || size == 0)
		return NULL;
	size_t aligned = (size + PAGE_SIZE - 1) & ~(size_t)(PAGE_SIZE - 1);
	size_t nr_pages = aligned >> PAGE_SHIFT;
	uint64_t gpa = ukshim_phys_register_external(host_va, aligned);
	if (!gpa)
		return NULL;
	struct page *p = (struct page *)calloc(nr_pages, sizeof(*p));
	if (!p) {
		ukshim_phys_unregister_external(gpa, aligned);
		return NULL;
	}
	for (size_t k = 0; k < nr_pages; k++) {
		INIT_LIST_HEAD(&p[k].lru);
		p[k].va = (uint8_t *)host_va + k * PAGE_SIZE;
		p[k].phys_addr = gpa + ((phys_addr_t)k << PAGE_SHIFT);
		p[k].order = 0;
		p[k].refcount = 1;
		atomic_set(&p[k]._refcount, 1);
		p[k].is_external = true;
	}
	pthread_mutex_lock(&g_page_tbl_lock);
	if (g_ext_page_region_count == g_ext_page_region_cap) {
		size_t new_cap = g_ext_page_region_cap ? g_ext_page_region_cap * 2 : 64;
		struct kbase_ko_ext_page_region *grown = (struct kbase_ko_ext_page_region *)realloc(
			g_ext_page_regions, new_cap * sizeof(*grown));
		if (!grown) {
			pthread_mutex_unlock(&g_page_tbl_lock);
			ukshim_phys_unregister_external(gpa, aligned);
			free(p);
			return NULL;
		}
		g_ext_page_regions = grown;
		g_ext_page_region_cap = new_cap;
	}
	g_ext_page_regions[g_ext_page_region_count].gpa = gpa;
	g_ext_page_regions[g_ext_page_region_count].nr_pages = nr_pages;
	g_ext_page_regions[g_ext_page_region_count].pages = p;
	g_ext_page_region_count++;
	pthread_mutex_unlock(&g_page_tbl_lock);
	if (out_gpa)
		*out_gpa = gpa;
	return p;
}

void kbase_ko_unregister_external_pages(struct page *pages, size_t nr_pages)
{
	if (!pages || nr_pages == 0)
		return;
	uint64_t gpa = pages[0].phys_addr;
	pthread_mutex_lock(&g_page_tbl_lock);
	for (size_t i = 0; i < g_ext_page_region_count; i++) {
		if (g_ext_page_regions[i].pages == pages) {
			g_ext_page_regions[i] = g_ext_page_regions[g_ext_page_region_count - 1];
			g_ext_page_region_count--;
			break;
		}
	}
	pthread_mutex_unlock(&g_page_tbl_lock);
	ukshim_phys_unregister_external(gpa, nr_pages << PAGE_SHIFT);
	free(pages);
}

struct page *alloc_pages(gfp_t gfp_mask, unsigned int order)
{
	(void)gfp_mask;
	size_t npages = (size_t)1U << order;
	struct page *p = (struct page *)calloc(npages, sizeof(*p));
	if (!p)
		return NULL;
	uint64_t gpa = 0;
	void *mem = ukshim_phys_alloc_pages(npages, &gpa);
	if (!mem || gpa < UKSHIM_GPA_BASE) {
		if (mem)
			ukshim_phys_free_pages(mem, npages);
		free(p);
		return NULL;
	}
	uint32_t slot = (uint32_t)((gpa - UKSHIM_GPA_BASE) >> PAGE_SHIFT);
	if (slot + npages > KBASE_KO_MAX_TRACKED_PAGES) {
		ukshim_phys_free_pages(mem, npages);
		free(p);
		return NULL;
	}
	memset(mem, 0, npages * PAGE_SIZE);
	pthread_mutex_lock(&g_page_tbl_lock);
	for (size_t k = 0; k < npages; k++) {
		INIT_LIST_HEAD(&p[k].lru);
		p[k].va = (uint8_t *)mem + k * PAGE_SIZE;
		p[k].phys_addr = gpa + ((phys_addr_t)k << PAGE_SHIFT);
		p[k].order = order;
		p[k].refcount = 1;
		g_tracked_pages[slot + k] = &p[k];
	}
	pthread_mutex_unlock(&g_page_tbl_lock);
	return p;
}

void __free_pages(struct page *p, unsigned int order)
{
	if (!p)
		return;
	size_t npages = (size_t)1U << order;
	pthread_mutex_lock(&g_page_tbl_lock);
	if (p->phys_addr >= UKSHIM_GPA_BASE) {
		uint32_t slot = (uint32_t)((p->phys_addr - UKSHIM_GPA_BASE) >> PAGE_SHIFT);
		for (size_t k = 0; k < npages && slot + k < KBASE_KO_MAX_TRACKED_PAGES; k++)
			g_tracked_pages[slot + k] = NULL;
	}
	pthread_mutex_unlock(&g_page_tbl_lock);
	if (p->va)
		ukshim_phys_free_pages(p->va, npages);
	free(p);
}


/* M4b: kbase_csf_scheduler_pages_defer_ctrl_add/drop_pool now provided by lifted csf/mali_kbase_csf_scheduler.c. */
u32 kbase_csf_scheduler_get_protm_seq_num(struct kbase_device *kbdev) { (void)kbdev; return 0; }
bool is_csf_scheduler_protm_seq_completed(struct kbase_device *kbdev, u32 seq_num) { (void)kbdev; (void)seq_num; return true; }
bool kbase_mem_is_pmode_deferral_required(struct kbase_device *kbdev) { (void)kbdev; return false; }
/* kbase_get_timeout_ms now provided by unmodified backend/gpu/mali_kbase_time.c */

extern struct memory_group_manager_device kbase_native_mgm_dev;

static void ensure_mgm_init(struct kbase_device *kbdev)
{
	if (!kbdev->mgm_dev) {
		kbdev->mgm_dev = &kbase_native_mgm_dev;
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
#ifdef MALI_KBASE_VARIANT_VX504X08X
	struct kbase_mem_pool_group_config cfg;
	kbase_mem_pool_group_config_set_max_size(&cfg, 4096U);
	int err = kbase_mem_pool_group_init(&grp, kbdev, &cfg, NULL);
	if (err != 0)
		return err;
	uint32_t si = 0, li = 0;
	for (int i = 0; i < MEMORY_GROUP_MANAGER_NR_GROUPS; i++) {
		if (grp.small[i].kbdev == kbdev && grp.small[i].max_size == 4096U) si++;
		if (grp.large[i].kbdev == kbdev && grp.large[i].max_size > 0U) li++;
	}
#else
	int err = kbase_mem_pool_group_init(&grp, kbdev, 4096U, 64U, NULL);
	if (err != 0)
		return err;
	uint32_t si = 0, li = 0;
	for (int i = 0; i < MEMORY_GROUP_MANAGER_NR_GROUPS; i++) {
		if (grp.small[i].kbdev == kbdev && grp.small[i].max_size == 4096U) si++;
		if (grp.large[i].kbdev == kbdev && grp.large[i].max_size == 64U) li++;
	}
#endif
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

__attribute__((weak)) long dma_fence_default_wait(struct dma_fence *fence, bool intr, long timeout)
{
	(void)intr;
	if (!fence)
		return -EINVAL;
	return fence->status != 0 ? (timeout > 0 ? timeout : 1) : 0;
}

/* kbase_sync_fence_info_get now provided by unmodified mali_kbase_sync_file.c */

/* kbase_phy_alloc_mapping_get/put are now provided by lifted mali_kbase_mem_linux.c */

int kbase_ko_kbdev_verify_fence_and_csf_sync(void *kbdev_opaque,
					     char *kcpu_dump_out, size_t kcpu_dump_cap,
					     char *gpu_dump_out, size_t gpu_dump_cap)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev)
		return -EINVAL;

	/* 1. Exercise unmodified mali_kbase_fence_ops.c */
#ifndef MALI_KBASE_VARIANT_VX504X08X
	struct module dummy_mod = { .refcnt = 1 };
#endif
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
#ifndef MALI_KBASE_VARIANT_VX504X08X
	kf->module = &dummy_mod;
#endif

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
	mutex_init(&kctx.reg_lock);
	INIT_LIST_HEAD(&kctx.csf.event_pages_head);
	(void)kbase_region_tracker_init(&kctx);

	struct page *cqs_p0 = alloc_pages(GFP_KERNEL, 0);
	struct page *cqs_p1 = alloc_pages(GFP_KERNEL, 0);
	if (!cqs_p0 || !cqs_p1)
		return -ENOMEM;
	*(u32 *)cqs_p0->va = 0x00000005U;
	*(u64 *)cqs_p1->va = 0x1122334455667788ULL;

	struct kbase_va_region *cqs_r0 = kbase_alloc_free_region(&kctx.reg_zone[SAME_VA_ZONE],
								 0x20001000ULL >> PAGE_SHIFT, 1);
	struct kbase_va_region *cqs_r1 = kbase_alloc_free_region(&kctx.reg_zone[SAME_VA_ZONE],
								 0x20002000ULL >> PAGE_SHIFT, 1);
	if (!cqs_r0 || !cqs_r1)
		return -ENOMEM;
	cqs_r0->flags = ((unsigned long)SAME_VA_ZONE << KBASE_REG_ZONE_SHIFT) | KBASE_REG_CPU_RD | KBASE_REG_CPU_WR | KBASE_REG_GPU_RD | KBASE_REG_GPU_WR;
	cqs_r1->flags = ((unsigned long)SAME_VA_ZONE << KBASE_REG_ZONE_SHIFT) | KBASE_REG_CPU_RD | KBASE_REG_CPU_WR | KBASE_REG_GPU_RD | KBASE_REG_GPU_WR;
	(void)kbase_reg_prepare_native(cqs_r0, &kctx, 0);
	(void)kbase_reg_prepare_native(cqs_r1, &kctx, 0);
	cqs_r0->gpu_alloc->pages[0] = as_tagged(page_to_phys(cqs_p0));
	cqs_r0->gpu_alloc->nents = 1;
	cqs_r1->gpu_alloc->pages[0] = as_tagged(page_to_phys(cqs_p1));
	cqs_r1->gpu_alloc->nents = 1;
	(void)kbase_add_va_region(&kctx, cqs_r0, 0x20001000ULL, 1, 1);
	(void)kbase_add_va_region(&kctx, cqs_r1, 0x20002000ULL, 1, 1);
	struct kbase_vmap_struct cqs_vm0 = {
		.addr = cqs_p0->va, .size = PAGE_SIZE,
		.cpu_alloc = cqs_r0->cpu_alloc, .gpu_alloc = cqs_r0->gpu_alloc,
	};
	struct kbase_vmap_struct cqs_vm1 = {
		.addr = cqs_p1->va, .size = PAGE_SIZE,
		.cpu_alloc = cqs_r1->cpu_alloc, .gpu_alloc = cqs_r1->gpu_alloc,
	};
	cqs_r0->cpu_alloc->permanent_map = &cqs_vm0;
	cqs_r1->cpu_alloc->permanent_map = &cqs_vm1;

	struct kbase_kcpu_command_queue kq;
	memset(&kq, 0, sizeof(kq));
	kq.id = 1;
	kq.start_offset = 0;
	kq.num_pending_cmds = 4;
	kq.command_started = true;

	kq.commands[0].type = BASE_KCPU_COMMAND_TYPE_FENCE_SIGNAL;
	kq.commands[0].info.fence.fence = &kf->base;
	kq.commands[0].info.fence.fence_has_force_signaled = false;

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

	struct seq_file kcpu_sf = {
		.private = NULL, .buf = kcpu_dump_out, .size = kcpu_dump_cap, .count = 0
	};
	if (kcpu_dump_out && kcpu_dump_cap > 0)
		kcpu_dump_out[0] = '\0';
	struct kbasep_printer *kcpu_pr = kbasep_printer_file_init(&kcpu_sf);
	int rc = kcpu_pr ? kbasep_csf_sync_kcpu_dump_print(&kctx, kcpu_pr) : -ENOMEM;
	if (kcpu_pr)
		kbasep_printer_term(kcpu_pr);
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

	struct page *ring_p = alloc_pages(GFP_KERNEL, 0);
	if (!ring_p)
		return -ENOMEM;
	memcpy(ring_p->va, ring_words, sizeof(ring_words));
	struct tagged_addr ring_pages[1] = { as_tagged(page_to_phys(ring_p)) };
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

	struct seq_file gpu_sf = {
		.private = NULL, .buf = gpu_dump_out, .size = gpu_dump_cap, .count = 0
	};
	if (gpu_dump_out && gpu_dump_cap > 0)
		gpu_dump_out[0] = '\0';
	struct kbasep_printer *gpu_pr = kbasep_printer_file_init(&gpu_sf);
	rc = gpu_pr ? kbasep_csf_sync_gpu_dump_print(&kctx, gpu_pr) : -ENOMEM;
	if (gpu_pr)
		kbasep_printer_term(gpu_pr);
	kbdev->csf.scheduler.csg_slots[0].resident_group = NULL;
	kbdev->csf.global_iface.group_num = 0;
	if (rc != 0)
		return rc;

	/* 4. Release fence via unmodified kbase_fence_release() */
	dma_fence_put(&kf->base);
#ifndef MALI_KBASE_VARIANT_VX504X08X
	if (dummy_mod.refcnt != 0)
		return -EIO;
#endif
	if (atomic_read(&kbdev->live_fence_metadata) != 0)
		return -EIO;

	return 0;
}
