/* SPDX-License-Identifier: MIT */
/*
 * Userspace kernel-shim runtime backing unmodified upstream mali_kbase r54p3
 * sources in mali_kbase_ko/kernel_subset/:
 *   - alloc_pages / __free_pages (backing mali_kbase_native_mgm.c & mem_pool.c)
 *   - anon_inode_getfd / sync_file_get_fence (backing mali_kbase_sync_file.c)
 *   - kbase_mmu_get_as_setup / kbase_mmu_hw_configure (backing mmu_mode_aarch64.c)
 *   - kbase_csf_ring_doorbell (backing mali_kbase_csf_event.c)
 */
#include <mali_kbase.h>
#include <mmu/mali_kbase_mmu.h>
#include <asm/arch_timer.h>
void *ukshim_phys_alloc_pages(size_t nr_pages, uint64_t *out_gpa);
void ukshim_phys_free_pages(void *va, size_t nr_pages);

#include <sys/eventfd.h>
#include <sys/stat.h>

static uint64_t g_kbase_doorbell_count = 0;

/* alloc_pages / __free_pages are provided by kbase_ko_gpuprops_backend.c with g_tracked_pages[] registration. */

int anon_inode_getfd(const char *name, const struct file_operations *fops,
		     void *priv, int flags)
{
	(void)name;
	(void)fops;
	(void)priv;
	int efd_flags = EFD_NONBLOCK;
	if (flags & O_CLOEXEC)
		efd_flags |= EFD_CLOEXEC;
	return eventfd(0, efd_flags);
}

__attribute__((weak)) struct dma_fence *sync_file_get_fence(int fd)
{
	if (fd < 0)
		return NULL;
	struct stat st;
	if (fstat(fd, &st) != 0)
		return NULL;
	/* Wrap valid fd in a lightweight signaled dma_fence for validation */
	struct dma_fence *f = (struct dma_fence *)calloc(1, sizeof(*f));
	if (!f)
		return NULL;
	atomic_set(&f->refcount, 1);
	f->status = 1;
	return f;
}

/* kbase_mmu_get_as_setup() is provided by unmodified mmu/backend/mali_kbase_mmu_csf.c */

/* kbase_mmu_hw_configure() is provided by lifted mmu/mali_kbase_mmu_hw_direct.c */

/* kbase_csf_ring_doorbell() is provided by lifted csf/mali_kbase_csf_firmware_no_mali.c */
void gpu_model_glb_request_job_irq(void *model)
{
	(void)model;
	__atomic_add_fetch(&g_kbase_doorbell_count, 1ULL, __ATOMIC_SEQ_CST);
}

void gpu_model_prfcnt_dump_request(u32 *sample_buf, struct gpu_model_prfcnt_en enable_maps)
{
	(void)enable_maps;
	if (sample_buf)
		memset(sample_buf, 0, KBASE_DUMMY_MODEL_MAX_SAMPLE_SIZE);
}

/* kbase_csf_glb_fatal_worker() is provided by lifted csf/mali_kbase_csf.c */

uint64_t kbase_ko_shim_doorbell_count(void)
{
	return __atomic_load_n(&g_kbase_doorbell_count, __ATOMIC_SEQ_CST);
}

static u64 g_kbase_timestamp_offset = 0;
static u8 *g_kbase_mmio_base = NULL;
static size_t g_kbase_mmio_size = 0;
static struct kbase_device *g_kbase_active_kbdev = NULL;

void kbase_ko_register_mmio_window(void *base, size_t size)
{
	g_kbase_mmio_base = (u8 *)base;
	g_kbase_mmio_size = size;
}

void kbase_ko_register_active_kbdev(struct kbase_device *kbdev)
{
	g_kbase_active_kbdev = kbdev;
}

static bool kbase_ko_mmio_offset(const volatile void __iomem *addr, u32 *out_off)
{
	if (!g_kbase_mmio_base || !addr)
		return false;
	uintptr_t p = (uintptr_t)addr;
	uintptr_t b = (uintptr_t)g_kbase_mmio_base;
	if (p >= b && (p - b) < g_kbase_mmio_size) {
		*out_off = (u32)(p - b);
		return true;
	}
	return false;
}

u32 mali_readl(const volatile void __iomem *addr)
{
	u32 off = 0;
	if (kbase_ko_mmio_offset(addr, &off)) {
		if (off == 0x90U || off == 0x94U) {
			u64 cc = (ktime_get_raw_ns() / 1000ULL) * 800ULL;
			return (off == 0x90U) ? (u32)cc : (u32)(cc >> 32);
		}
		if (off == 0x98U || off == 0x9cU) {
			u64 ts = arch_timer_read_counter() + g_kbase_timestamp_offset;
			return (off == 0x98U) ? (u32)ts : (u32)(ts >> 32);
		}
		if (off == 0x88U || off == 0x8cU)
			return (off == 0x88U) ? (u32)g_kbase_timestamp_offset
					      : (u32)(g_kbase_timestamp_offset >> 32);
	}
	u32 val = 0;
	if (addr)
		memcpy(&val, (const void *)addr, sizeof(val));
	return val;
}

u64 mali_readq(const volatile void __iomem *addr)
{
	u32 off = 0;
	if (kbase_ko_mmio_offset(addr, &off)) {
		if (off == 0x90U)
			return (ktime_get_raw_ns() / 1000ULL) * 800ULL;
		if (off == 0x98U)
			return arch_timer_read_counter() + g_kbase_timestamp_offset;
		if (off == 0x88U)
			return g_kbase_timestamp_offset;
	}
	u64 val = 0;
	if (addr)
		memcpy(&val, (const void *)addr, sizeof(val));
	return val;
}

static u32 mmio_read32_raw(u32 off)
{
	u32 v = 0;
	if (g_kbase_mmio_base && off + 4U <= g_kbase_mmio_size)
		memcpy(&v, g_kbase_mmio_base + off, sizeof(v));
	return v;
}

static void mmio_write32_raw(u32 off, u32 v)
{
	if (g_kbase_mmio_base && off + 4U <= g_kbase_mmio_size)
		memcpy(g_kbase_mmio_base + off, &v, sizeof(v));
}

void mali_writel(u32 val, volatile void __iomem *addr)
{
	if (!addr)
		return;
	u32 off = 0;
	if (kbase_ko_mmio_offset(addr, &off)) {
		if (off == 0x88U)
			g_kbase_timestamp_offset = (g_kbase_timestamp_offset & 0xFFFFFFFF00000000ULL) | val;
		else if (off == 0x8cU)
			g_kbase_timestamp_offset = (g_kbase_timestamp_offset & 0x00000000FFFFFFFFULL) | ((u64)val << 32);
		else if (off == 0x20U) { /* GPU_IRQ_RAWSTAT */
			mmio_write32_raw(0x20U, val);
			mmio_write32_raw(0x2CU, val & mmio_read32_raw(0x28U));
			return;
		} else if (off == 0x24U) { /* GPU_IRQ_CLEAR (W1C) */
			u32 raw = mmio_read32_raw(0x20U) & ~val;
			mmio_write32_raw(0x20U, raw);
			mmio_write32_raw(0x2CU, raw & mmio_read32_raw(0x28U));
			return;
		} else if (off == 0x28U) { /* GPU_IRQ_MASK */
			mmio_write32_raw(0x28U, val);
			mmio_write32_raw(0x2CU, mmio_read32_raw(0x20U) & val);
			return;
		} else if (off == 0x30U) { /* GPU_COMMAND */
			u32 cmd = val & 0xFFU;
			mmio_write32_raw(0x30U, val);
			if (cmd == GPU_COMMAND_CODE_FLUSH_CACHES) {
				u32 raw = mmio_read32_raw(0x20U) | CLEAN_CACHES_COMPLETED;
				mmio_write32_raw(0x20U, raw);
				mmio_write32_raw(0x2CU, raw & mmio_read32_raw(0x28U));
			} else if (cmd == GPU_COMMAND_CODE_FLUSH_PA_RANGE) {
				u32 raw = mmio_read32_raw(0x20U) | FLUSH_PA_RANGE_COMPLETED;
				mmio_write32_raw(0x20U, raw);
				mmio_write32_raw(0x2CU, raw & mmio_read32_raw(0x28U));
			}
			return;
		} else if (off == 0x180U || off == 0x184U) { /* SHADER_PWRON LO/HI */
			u32 r_off = (off == 0x180U) ? 0x140U : 0x144U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) | val);
			return;
		} else if (off == 0x190U || off == 0x194U) { /* TILER_PWRON LO/HI */
			u32 r_off = (off == 0x190U) ? 0x150U : 0x154U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) | val);
			if (off == 0x190U && val != 0U)
				mmio_write32_raw(0x160U, mmio_read32_raw(0x160U) | 0x1U);
			return;
		
		} else if (off == 0x1A0U || off == 0x1A4U) { /* L2_PWRON LO/HI */
			u32 r_off = (off == 0x1A0U) ? 0x160U : 0x164U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) | val);
			return;
		} else if (off == 0x1C0U || off == 0x1C4U) { /* SHADER_PWROFF LO/HI */
			u32 r_off = (off == 0x1C0U) ? 0x140U : 0x144U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) & ~val);
			return;
		} else if (off == 0x1D0U || off == 0x1D4U) { /* TILER_PWROFF LO/HI */
			u32 r_off = (off == 0x1D0U) ? 0x150U : 0x154U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) & ~val);
			return;
		} else if (off == 0x1E0U || off == 0x1E4U) { /* L2_PWROFF LO/HI */
			u32 r_off = (off == 0x1E0U) ? 0x160U : 0x164U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) & ~val);
			return;
		} else if (off == 0x2000U) { /* MMU_CONTROL_IRQ_RAWSTAT */
			mmio_write32_raw(0x2000U, val);
			mmio_write32_raw(0x200CU, val & mmio_read32_raw(0x2008U));
			return;
		} else if (off == 0x2004U) { /* MMU_CONTROL_IRQ_CLEAR (W1C) */
			u32 raw = mmio_read32_raw(0x2000U) & ~val;
			mmio_write32_raw(0x2000U, raw);
			mmio_write32_raw(0x200CU, raw & mmio_read32_raw(0x2008U));
			return;
		} else if (off == 0x2008U) { /* MMU_CONTROL_IRQ_MASK */
			mmio_write32_raw(0x2008U, val);
			mmio_write32_raw(0x200CU, mmio_read32_raw(0x2000U) & val);
			return;
		}
	}
	if (addr)
		memcpy((void *)addr, &val, sizeof(val));
}

void kbase_ko_mmio_inject_mmu_fault(struct kbase_device *kbdev, u32 as_nr,
				  u64 fault_addr, u32 fault_status)
{
	if (!kbdev || !kbdev->reg || as_nr >= BASE_MAX_NR_AS)
		return;
	u32 as_base = 0x2400U + as_nr * 0x40U;
	mmio_write32_raw(as_base + 0x1CU, fault_status);
	mmio_write32_raw(as_base + 0x20U, (u32)fault_addr);
	mmio_write32_raw(as_base + 0x24U, (u32)(fault_addr >> 32));
	u32 raw = mmio_read32_raw(0x2000U) | MMU_PAGE_FAULT(as_nr);
	mmio_write32_raw(0x2000U, raw);
	mmio_write32_raw(0x200CU, raw & mmio_read32_raw(0x2008U));
}

void kbase_ko_mmio_clear_mmu_fault(struct kbase_device *kbdev, u32 as_nr)
{
	if (!kbdev || !kbdev->reg || as_nr >= BASE_MAX_NR_AS)
		return;
	kbase_mmu_hw_clear_fault(kbdev, &kbdev->as[as_nr], KBASE_MMU_FAULT_TYPE_PAGE);
	u32 as_base = 0x2400U + as_nr * 0x40U;
	mmio_write32_raw(as_base + 0x1CU, 0U);
	mmio_write32_raw(as_base + 0x20U, 0U);
	mmio_write32_raw(as_base + 0x24U, 0U);
}

void mali_writeq(u64 val, volatile void __iomem *addr)
{
	if (!addr)
		return;
	mali_writel((u32)(val & 0xFFFFFFFFULL), addr);
	mali_writel((u32)(val >> 32), (volatile void __iomem *)((volatile u8 *)addr + 4));
}


/* kbase_mem_alloc, kbase_mem_free_region, kbase_vmap_prot, kbase_vunmap are now provided by lifted mali_kbase_mem.c & mali_kbase_mem_linux.c */

#include <mali_kbase_hwaccess_time.h>

void kbase_ko_get_cpu_gpu_timeinfo_from_upstream(void *kbdev_opaque,
						 uint64_t *out_cycle_counter,
						 uint64_t *out_timestamp,
						 uint64_t *out_sec,
						 uint32_t *out_nsec)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	u64 cc = 0, ts_gpu = 0;
	struct timespec64 ts_cpu = { 0, 0 };
	if (kbdev)
		kbase_backend_get_gpu_time_norequest(kbdev, &cc, &ts_gpu, &ts_cpu);
	if (out_cycle_counter) *out_cycle_counter = cc;
	if (out_timestamp) *out_timestamp = ts_gpu;
	if (out_sec) *out_sec = (uint64_t)ts_cpu.tv_sec;
	if (out_nsec) *out_nsec = (uint32_t)ts_cpu.tv_nsec;
}

#include <linux/seq_file.h>
#include <mali_kbase_reg_track.h>
#include <mali_kbase_csf_cpu_queue.h>
#include <mali_kbase_csf_util.h>

struct kbase_ko_regtrack_state {
	struct kbase_context kctx;
	uint32_t live_regions;
};

void *kbase_ko_regtrack_create(void *kbdev_opaque)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev)
		return NULL;
	struct kbase_ko_regtrack_state *st =
		(struct kbase_ko_regtrack_state *)calloc(1, sizeof(*st));
	if (!st)
		return NULL;
	st->kctx.kbdev = kbdev;
	st->kctx.as_nr = KBASEP_AS_NR_INVALID;
	st->kctx.gpu_va_end = (1ULL << 48) >> PAGE_SHIFT;
	mutex_init(&st->kctx.reg_lock);
	INIT_LIST_HEAD(&st->kctx.csf.event_pages_head);
	kbase_csf_cpu_queue_init(&st->kctx);
	kbase_csf_event_init(&st->kctx);
	(void)kbase_csf_kcpu_queue_context_init(&st->kctx);
	int init_rc = kbase_region_tracker_init(&st->kctx);
	if (init_rc != 0) {
		fprintf(stderr, "[mali_kbase_ko] kbase_region_tracker_init failed: %d (va_region_slab=%p, va_bits=%u)\n",
			init_rc, (void *)kbdev->va_region_slab,
			(unsigned)kbdev->gpu_props.mmu.va_bits);
		free(st);
		return NULL;
	}
	return st;
}

void kbase_ko_regtrack_destroy(void *rt_opaque)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st)
		return;
	if (st->kctx.csf.cpu_queue.buffer) {
		kfree(st->kctx.csf.cpu_queue.buffer);
		st->kctx.csf.cpu_queue.buffer = NULL;
		st->kctx.csf.cpu_queue.buffer_size = 0;
	}
	/* Remove any still-live wrapper regions before kbase_region_tracker_term()
	 * so upstream kbase_free_alloced_region() only sees KBASE_REG_FREE nodes
	 * and never dereferences our opaque cookie_ptr stored in cpu_alloc. */
	{
		struct kbase_reg_zone *zone = kbase_ctx_reg_zone_get(&st->kctx, SAME_VA_ZONE);
		if (zone) {
			bool removed;
			do {
				removed = false;
				struct rb_node *n = rb_first(&zone->reg_rbtree);
				while (n) {
					struct kbase_va_region *reg =
						rb_entry(n, struct kbase_va_region, rblink);
					n = rb_next(n);
					if (!(reg->flags & KBASE_REG_FREE)) {
						kbase_remove_va_region(st->kctx.kbdev, reg);
						kfree(reg);
						removed = true;
						break;
					}
				}
			} while (removed);
		}
	}
	kbase_csf_kcpu_queue_context_term(&st->kctx);
	kbase_csf_event_term(&st->kctx);
	kbase_region_tracker_term(&st->kctx);
	free(st);
}

int kbase_ko_regtrack_register_region(void *rt_opaque, uint64_t gpu_va,
				      size_t va_pages, void *cookie_ptr)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st || gpu_va == 0 || va_pages == 0)
		return -EINVAL;
	struct kbase_va_region *reg =
		(struct kbase_va_region *)kzalloc(sizeof(*reg), GFP_KERNEL);
	if (!reg)
		return -ENOMEM;
	struct kbase_reg_zone *zone = kbase_ctx_reg_zone_get(&st->kctx, SAME_VA_ZONE);
	if (!zone) {
		kfree(reg);
		return -EINVAL;
	}
	reg->rbtree = &zone->reg_rbtree;
	reg->flags = ((unsigned long)SAME_VA_ZONE << KBASE_REG_ZONE_SHIFT);
	reg->initial_commit = va_pages;
	kbase_refcount_set(&reg->va_refcnt, 1);
	/* Store opaque kbase_mem_region pointer in cpu_alloc slot for O(log N) lookup */
	reg->cpu_alloc = (struct kbase_mem_phy_alloc *)cookie_ptr;
	int rc = kbase_add_va_region(&st->kctx, reg, gpu_va, va_pages, 1);
	if (rc != 0) {
		kfree(reg);
		return rc;
	}
	st->live_regions++;
	return 0;
}

void kbase_ko_regtrack_unregister_region(void *rt_opaque, uint64_t gpu_va)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st || gpu_va == 0)
		return;
	struct kbase_va_region *reg =
		kbase_region_tracker_find_region_enclosing_address(&st->kctx, gpu_va);
	if (!reg || (reg->flags & KBASE_REG_FREE))
		return;
	kbase_remove_va_region(st->kctx.kbdev, reg);
	kfree(reg);
	if (st->live_regions > 0)
		st->live_regions--;
}

void *kbase_ko_regtrack_find_enclosing(void *rt_opaque, uint64_t gpu_va)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st || gpu_va == 0)
		return NULL;
	struct kbase_va_region *reg =
		kbase_region_tracker_find_region_enclosing_address(&st->kctx, gpu_va);
	if (!reg || (reg->flags & KBASE_REG_FREE))
		return NULL;
	return (void *)reg->cpu_alloc;
}

int kbase_ko_cpu_queue_dump(void *rt_opaque, uint64_t buffer, uint64_t size,
			    char *formatted_out, size_t formatted_cap)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st)
		return -EINVAL;
	if (size > (1ULL << 20))
		return -EINVAL;
	if (size > 0 && buffer == 0)
		return -EINVAL;

	/* Reset prior dump buffer if any so repeated calls succeed cleanly */
	if (st->kctx.csf.cpu_queue.buffer) {
		kfree(st->kctx.csf.cpu_queue.buffer);
		st->kctx.csf.cpu_queue.buffer = NULL;
		st->kctx.csf.cpu_queue.buffer_size = 0;
	}

	int rc = 0;
	if (size > 0) {
		atomic_set(&st->kctx.csf.cpu_queue.dump_req_status,
			   BASE_CSF_CPU_QUEUE_DUMP_PENDING);
		init_completion(&st->kctx.csf.cpu_queue.dump_cmp);
		rc = kbase_csf_cpu_queue_dump_buffer(&st->kctx, buffer, (size_t)size);
		if (rc != 0)
			return rc;
	}

	/* Format through unmodified lifted csf/mali_kbase_csf_util.c (kbasep_printer) */
	if (formatted_out && formatted_cap > 0) {
		formatted_out[0] = '\0';
		struct seq_file sf = {
			.private = NULL,
			.buf = formatted_out,
			.size = formatted_cap,
			.count = 0,
		};
		struct kbasep_printer *pr = kbasep_printer_file_init(&sf);
		if (pr) {
			kbasep_puts(pr, "CPU_QUEUE_DUMP: ");
			if (st->kctx.csf.cpu_queue.buffer && st->kctx.csf.cpu_queue.buffer_size > 0) {
				size_t copy_n = st->kctx.csf.cpu_queue.buffer_size;
				if (copy_n > 256) copy_n = 256;
				char tmp[260];
				memcpy(tmp, st->kctx.csf.cpu_queue.buffer, copy_n);
				tmp[copy_n] = '\0';
				kbasep_puts(pr, tmp);
			} else {
				kbasep_puts(pr, "(empty)");
			}
			kbasep_printer_term(pr);
		}
	}
	return 0;
}

int kbase_ko_kcpu_queue_new(void *rt_opaque, void *newq_ioctl)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st || !newq_ioctl)
		return -EINVAL;
	return kbase_csf_kcpu_queue_new(&st->kctx,
					(struct kbase_ioctl_kcpu_queue_new *)newq_ioctl);
}

int kbase_ko_kcpu_queue_delete(void *rt_opaque, void *del_ioctl)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st || !del_ioctl)
		return -EINVAL;
	return kbase_csf_kcpu_queue_delete(&st->kctx,
					   (struct kbase_ioctl_kcpu_queue_delete *)del_ioctl);
}

int kbase_ko_kcpu_queue_validate_enqueue(void *rt_opaque, const void *enq_ioctl)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	const struct kbase_ioctl_kcpu_queue_enqueue *enq =
		(const struct kbase_ioctl_kcpu_queue_enqueue *)enq_ioctl;
	if (!st || !enq)
		return -EINVAL;
	if (enq->id >= KBASEP_MAX_KCPU_QUEUES)
		return -EINVAL;
	struct kbase_kcpu_command_queue *q = st->kctx.csf.kcpu_queues.array[enq->id];
	if (!q)
		return -EINVAL;
	if (enq->nr_commands > KBASEP_KCPU_QUEUE_SIZE)
		return -EINVAL;
	if (enq->nr_commands > 0 && enq->addr == 0)
		return -EINVAL;
	return 0;
}

void kbase_ko_mmio_record_va_fault(uint64_t gpu_va, uint32_t fault_status)
{
	if (g_kbase_active_kbdev)
		kbase_ko_mmio_inject_mmu_fault(g_kbase_active_kbdev, 0U, gpu_va, fault_status);
}

#include <linux/platform_device.h>

struct kbase_clk_rate_trace_op_conf arb_clk_rate_trace_ops;

struct platform_device *platform_device_alloc(const char *name, int id)
{
	struct platform_device *pdev = (struct platform_device *)calloc(1, sizeof(*pdev));
	if (!pdev)
		return NULL;
	pdev->name = name;
	pdev->id = id;
	return pdev;
}

int platform_device_add_resources(struct platform_device *pdev,
				  const struct resource *res, unsigned int num)
{
	if (!pdev)
		return -EINVAL;
	if (!res || num == 0)
		return 0;
	struct resource *copy = (struct resource *)calloc(num, sizeof(*copy));
	if (!copy)
		return -ENOMEM;
	memcpy(copy, res, num * sizeof(*copy));
	free(pdev->resource);
	pdev->resource = copy;
	pdev->num_resources = num;
	return 0;
}

int platform_device_add_data(struct platform_device *pdev,
			     const void *data, size_t size)
{
	(void)pdev;
	(void)data;
	(void)size;
	return 0;
}

int platform_device_add(struct platform_device *pdev)
{
	return pdev ? 0 : -EINVAL;
}

void platform_device_put(struct platform_device *pdev)
{
	if (!pdev)
		return;
	free(pdev->resource);
	free(pdev);
}

void platform_device_unregister(struct platform_device *pdev)
{
	platform_device_put(pdev);
}

/* Virtual-MMIO-backed PM driver hooks for lifted mali_kbase_pm*.c (M2). */

/* 23 PM driver stubs retired in v29: now provided by lifted backend/gpu/mali_kbase_pm_driver.c */
int kbase_pm_driver_init(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_pm_driver_term(struct kbase_device *kbdev) { (void)kbdev; }
static struct kbase_io_resources g_kbase_fake_io_resources = {
	.job_irq_number = 32,
	.mmu_irq_number = 33,
	.gpu_irq_number = 34,
	.io_memory_region = {
		.start = 0x10000000ULL,
		.end = 0x1000FFFFULL,
	},
};

static struct kbase_platform_config g_kbase_fake_platform_config = {
	.io_resources = &g_kbase_fake_io_resources,
};

struct kbase_platform_config *kbase_get_platform_config(void)
{
	return &g_kbase_fake_platform_config;
}

/*
 * M3.1 Linux mm/VMA shims & M3.2 dma-buf UMM shims backed by ukshim_phys_arena + memfd
 */
#include <linux/mm.h>
#include <linux/dma-buf.h>

#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fcntl.h>

static uint64_t g_kbase_vma_pfn_inserts = 0;

struct page *pfn_to_page(unsigned long pfn)
{
	return phys_to_page(PFN_PHYS(pfn));
}

unsigned long page_to_pfn(struct page *p)
{
	return p ? PFN_DOWN(page_to_phys(p)) : 0;
}

vm_fault_t vmf_insert_pfn_prot(struct vm_area_struct *vma, unsigned long addr,
			       unsigned long pfn, pgprot_t pgprot)
{
	(void)pgprot;
	if (!vma || addr < vma->vm_start || addr >= vma->vm_end)
		return VM_FAULT_SIGBUS;
	(void)pfn;
	__atomic_add_fetch(&g_kbase_vma_pfn_inserts, 1, __ATOMIC_RELAXED);
	return VM_FAULT_NOPAGE;
}

vm_fault_t vmf_insert_pfn(struct vm_area_struct *vma, unsigned long addr,
			  unsigned long pfn)
{
	return vmf_insert_pfn_prot(vma, addr, pfn, vma ? vma->vm_page_prot : PAGE_SHARED);
}

int vm_insert_pfn(struct vm_area_struct *vma, unsigned long addr, unsigned long pfn)
{
	vm_fault_t r = vmf_insert_pfn(vma, addr, pfn);
	return (r == VM_FAULT_NOPAGE) ? 0 : -EFAULT;
}

int remap_pfn_range(struct vm_area_struct *vma, unsigned long addr,
		    unsigned long pfn, unsigned long size, pgprot_t prot)
{
	(void)prot;
	if (!vma || addr < vma->vm_start || (addr + size) > vma->vm_end)
		return -EINVAL;
	__atomic_add_fetch(&g_kbase_vma_pfn_inserts, (size + PAGE_SIZE - 1) >> PAGE_SHIFT,
			   __ATOMIC_RELAXED);
	(void)pfn;
	return 0;
}

void zap_vma_ptes(struct vm_area_struct *vma, unsigned long address, unsigned long size)
{
	(void)vma; (void)address; (void)size;
}

void unmap_mapping_range(struct address_space *mapping, loff_t const holebegin,
			 loff_t const holelen, int even_cows)
{
	(void)mapping; (void)holebegin; (void)holelen; (void)even_cows;
}

struct vm_area_struct *find_vma(struct mm_struct *mm, unsigned long addr)
{
	(void)mm; (void)addr;
	return NULL;
}

struct vm_area_struct *vma_lookup(struct mm_struct *mm, unsigned long addr)
{
	return find_vma(mm, addr);
}

struct vm_area_struct *find_vma_intersection(struct mm_struct *mm,
					     unsigned long start_addr,
					     unsigned long end_addr)
{
	(void)mm; (void)start_addr; (void)end_addr;
	return NULL;
}

/* vmap/vunmap defined earlier in this file */

static long kbase_ko_pin_user_pages_common(unsigned long start, unsigned long nr_pages,
					   unsigned int gup_flags, struct page **pages)
{
	(void)gup_flags;
	if (!pages || nr_pages == 0)
		return 0;
	for (unsigned long i = 0; i < nr_pages; i++) {
		struct page *p = alloc_pages(GFP_KERNEL, 0);
		if (!p)
			return (long)i;
		if (start != 0 && p->va)
			memcpy(p->va, (const void *)(uintptr_t)(start + i * PAGE_SIZE), PAGE_SIZE);
		atomic_set(&p->_refcount, 1);
		pages[i] = p;
	}
	return (long)nr_pages;
}

long get_user_pages_fast(unsigned long start, int nr_pages, unsigned int gup_flags,
			 struct page **pages)
{
	if (nr_pages <= 0)
		return 0;
	return kbase_ko_pin_user_pages_common(start, (unsigned long)nr_pages, gup_flags, pages);
}

long pin_user_pages_fast(unsigned long start, int nr_pages, unsigned int gup_flags,
			 struct page **pages)
{
	return get_user_pages_fast(start, nr_pages, gup_flags, pages);
}

long get_user_pages_remote(struct mm_struct *mm, unsigned long start, unsigned long nr_pages,
			   unsigned int gup_flags, struct page **pages, int *locked)
{
	(void)mm; (void)locked;
	return kbase_ko_pin_user_pages_common(start, nr_pages, gup_flags, pages);
}

long pin_user_pages_remote(struct mm_struct *mm, unsigned long start, unsigned long nr_pages,
			   unsigned int gup_flags, struct page **pages, int *locked)
{
	return get_user_pages_remote(mm, start, nr_pages, gup_flags, pages, locked);
}

long get_user_pages(unsigned long start, unsigned long nr_pages, unsigned int gup_flags,
		    struct page **pages)
{
	return kbase_ko_pin_user_pages_common(start, nr_pages, gup_flags, pages);
}

long pin_user_pages(unsigned long start, unsigned long nr_pages, unsigned int gup_flags,
		    struct page **pages)
{
	return kbase_ko_pin_user_pages_common(start, nr_pages, gup_flags, pages);
}

long kbase_get_user_pages(unsigned long start, unsigned long nr_pages, unsigned int gup_flags,
			  struct page **pages, struct vm_area_struct **vmas)
{
	(void)vmas;
	if (!pages)
		return (long)nr_pages;
	return kbase_ko_pin_user_pages_common(start, nr_pages, gup_flags, pages);
}

long kbase_pin_user_pages_remote(struct task_struct *tsk, struct mm_struct *mm, unsigned long start,
				 unsigned long nr_pages, unsigned int gup_flags, struct page **pages,
				 struct vm_area_struct **vmas, int *locked)
{
	(void)tsk; (void)vmas;
	return pin_user_pages_remote(mm, start, nr_pages, gup_flags, pages, locked);
}

void kbase_unpin_user_buf_page(struct page *page)
{
	if (!page)
		return;
	if (atomic_dec_return(&page->_refcount) <= 0)
		__free_pages(page, 0);
}

/* Scatterlist & DMA mapping */
int sg_alloc_table(struct sg_table *table, unsigned int nents, gfp_t gfp_mask)
{
	(void)gfp_mask;
	if (!table || nents == 0)
		return -EINVAL;
	table->sgl = (struct scatterlist *)calloc(nents, sizeof(*table->sgl));
	if (!table->sgl)
		return -ENOMEM;
	table->nents = nents;
	table->orig_nents = nents;
	return 0;
}

int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages,
			      unsigned int n_pages, unsigned int offset,
			      unsigned long size, gfp_t gfp_mask)
{
	int err = sg_alloc_table(sgt, n_pages, gfp_mask);
	if (err)
		return err;
	unsigned long rem = size;
	for (unsigned int i = 0; i < n_pages; i++) {
		unsigned int seg_off = (i == 0) ? offset : 0;
		unsigned int seg_len = PAGE_SIZE - seg_off;
		if (rem < seg_len)
			seg_len = (unsigned int)rem;
		sg_set_page(&sgt->sgl[i], pages[i], seg_len, seg_off);
		rem = (rem > seg_len) ? (rem - seg_len) : 0;
	}
	return 0;
}

__attribute__((weak)) void sg_free_table(struct sg_table *table)
{
	if (!table)
		return;
	free(table->sgl);
	table->sgl = NULL;
	table->nents = 0;
	table->orig_nents = 0;
}

__attribute__((weak)) int dma_map_sgtable(struct device *dev, struct sg_table *sgt,
		    enum dma_data_direction dir, unsigned long attrs)
{
	(void)dev; (void)dir; (void)attrs;
	if (!sgt || !sgt->sgl)
		return -EINVAL;
	for (unsigned int i = 0; i < sgt->orig_nents; i++) {
		if (sgt->sgl[i].page_ptr && sgt->sgl[i].dma_address == 0)
			sgt->sgl[i].dma_address = (dma_addr_t)page_to_phys(sgt->sgl[i].page_ptr) + sgt->sgl[i].offset;
		if (sgt->sgl[i].dma_length == 0)
			sgt->sgl[i].dma_length = sgt->sgl[i].length;
	}
	sgt->nents = sgt->orig_nents;
	return 0;
}

__attribute__((weak)) void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt,
		       enum dma_data_direction dir, unsigned long attrs)
{
	(void)dev; (void)sgt; (void)dir; (void)attrs;
}

dma_addr_t dma_map_page_attrs(struct device *dev, struct page *page, size_t offset, size_t size,
			      enum dma_data_direction dir, unsigned long attrs)
{
	(void)dev; (void)size; (void)dir; (void)attrs;
	return page ? (dma_addr_t)(page_to_phys(page) + offset) : 0;
}

void dma_unmap_page_attrs(struct device *dev, dma_addr_t addr, size_t size,
			  enum dma_data_direction dir, unsigned long attrs)
{
	(void)dev; (void)addr; (void)size; (void)dir; (void)attrs;
}

/* M3.2 dma-buf UMM shims backed by ukshim_phys_arena + memfd */
#define KBASE_KO_MAX_DMABUFS 256
static struct dma_buf *g_kbase_dmabufs[KBASE_KO_MAX_DMABUFS];
static pthread_mutex_t g_kbase_dmabuf_lock = PTHREAD_MUTEX_INITIALIZER;

static struct dma_buf *kbase_ko_dmabuf_alloc_internal(int fd, size_t size)
{
	size_t aligned = PAGE_ALIGN(size ? size : PAGE_SIZE);
	size_t nr_pages = aligned >> PAGE_SHIFT;
	struct dma_buf *db = (struct dma_buf *)calloc(1, sizeof(*db));
	if (!db)
		return NULL;
	db->size = aligned;
	db->fd = fd;
	db->memfd = fd;
	db->nr_pages = nr_pages;
	db->pages = (struct page **)calloc(nr_pages, sizeof(struct page *));
	if (!db->pages) {
		free(db);
		return NULL;
	}
	for (size_t i = 0; i < nr_pages; i++) {
		db->pages[i] = alloc_pages(GFP_KERNEL, 0);
		if (!db->pages[i]) {
			for (size_t j = 0; j < i; j++)
				__free_pages(db->pages[j], 0);
			free(db->pages);
			free(db);
			return NULL;
		}
	}
	void *mapped = mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (mapped != MAP_FAILED)
		db->virt_base = mapped;
	atomic_set(&db->refcount, 1);
	return db;
}

int kbase_ko_dmabuf_create_memfd(size_t size)
{
	size_t aligned = PAGE_ALIGN(size ? size : PAGE_SIZE);
	int fd = (int)syscall(SYS_memfd_create, "kbase_umm_dmabuf", 0U);
	if (fd < 0)
		return -errno;
	if (ftruncate(fd, (off_t)aligned) != 0) {
		close(fd);
		return -errno;
	}
	struct dma_buf *db = kbase_ko_dmabuf_alloc_internal(fd, aligned);
	if (!db) {
		close(fd);
		return -ENOMEM;
	}
	pthread_mutex_lock(&g_kbase_dmabuf_lock);
	for (int i = 0; i < KBASE_KO_MAX_DMABUFS; i++) {
		if (!g_kbase_dmabufs[i]) {
			g_kbase_dmabufs[i] = db;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_dmabuf_lock);
	return fd;
}

struct dma_buf *dma_buf_get(int fd)
{
	if (fd < 0)
		return ERR_PTR(-EBADF);
	pthread_mutex_lock(&g_kbase_dmabuf_lock);
	for (int i = 0; i < KBASE_KO_MAX_DMABUFS; i++) {
		if (g_kbase_dmabufs[i] && g_kbase_dmabufs[i]->fd == fd) {
			struct dma_buf *db = g_kbase_dmabufs[i];
			atomic_inc(&db->refcount);
			pthread_mutex_unlock(&g_kbase_dmabuf_lock);
			return db;
		}
	}
	pthread_mutex_unlock(&g_kbase_dmabuf_lock);

	/* Transparently adopt any valid Linux memfd/file fd via fstat */
	struct stat st;
	if (fstat(fd, &st) != 0 || st.st_size <= 0)
		return ERR_PTR(-EINVAL);
	struct dma_buf *db = kbase_ko_dmabuf_alloc_internal(fd, (size_t)st.st_size);
	if (!db)
		return ERR_PTR(-ENOMEM);
	atomic_inc(&db->refcount);
	pthread_mutex_lock(&g_kbase_dmabuf_lock);
	for (int i = 0; i < KBASE_KO_MAX_DMABUFS; i++) {
		if (!g_kbase_dmabufs[i]) {
			g_kbase_dmabufs[i] = db;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_dmabuf_lock);
	return db;
}

void get_dma_buf(struct dma_buf *dmabuf)
{
	if (dmabuf)
		atomic_inc(&dmabuf->refcount);
}

void dma_buf_put(struct dma_buf *dmabuf)
{
	if (!dmabuf)
		return;
	if (atomic_dec_return(&dmabuf->refcount) > 0)
		return;
	pthread_mutex_lock(&g_kbase_dmabuf_lock);
	for (int i = 0; i < KBASE_KO_MAX_DMABUFS; i++) {
		if (g_kbase_dmabufs[i] == dmabuf) {
			g_kbase_dmabufs[i] = NULL;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_dmabuf_lock);
	if (dmabuf->virt_base)
		munmap(dmabuf->virt_base, dmabuf->size);
	if (dmabuf->pages) {
		for (size_t i = 0; i < dmabuf->nr_pages; i++) {
			if (dmabuf->pages[i])
				__free_pages(dmabuf->pages[i], 0);
		}
		free(dmabuf->pages);
	}
	free(dmabuf);
}

struct dma_buf_attachment *dma_buf_attach(struct dma_buf *dmabuf, struct device *dev)
{
	if (!dmabuf)
		return ERR_PTR(-EINVAL);
	struct dma_buf_attachment *att = (struct dma_buf_attachment *)calloc(1, sizeof(*att));
	if (!att)
		return ERR_PTR(-ENOMEM);
	att->dmabuf = dmabuf;
	att->dev = dev;
	return att;
}

void dma_buf_detach(struct dma_buf *dmabuf, struct dma_buf_attachment *attach)
{
	(void)dmabuf;
	if (!attach)
		return;
	if (attach->sgt) {
		sg_free_table(attach->sgt);
		free(attach->sgt);
	}
	free(attach);
}

struct sg_table *dma_buf_map_attachment(struct dma_buf_attachment *attach,
					enum dma_data_direction direction)
{
	if (!attach || !attach->dmabuf)
		return ERR_PTR(-EINVAL);
	struct dma_buf *db = attach->dmabuf;
	struct sg_table *sgt = (struct sg_table *)calloc(1, sizeof(*sgt));
	if (!sgt)
		return ERR_PTR(-ENOMEM);
	int err = sg_alloc_table_from_pages(sgt, db->pages, (unsigned int)db->nr_pages,
					    0, db->size, GFP_KERNEL);
	if (err) {
		free(sgt);
		return ERR_PTR(err);
	}
	dma_map_sgtable(attach->dev, sgt, direction, 0);
	/* Sync memfd contents into backing pages for GPU visibility */
	if (db->virt_base) {
		for (size_t i = 0; i < db->nr_pages; i++) {
			if (db->pages[i] && db->pages[i]->va)
				memcpy(db->pages[i]->va,
				       (const uint8_t *)db->virt_base + (i * PAGE_SIZE),
				       PAGE_SIZE);
		}
	}
	attach->sgt = sgt;
	attach->dir = direction;
	return sgt;
}

void dma_buf_unmap_attachment(struct dma_buf_attachment *attach,
			      struct sg_table *sg_table,
			      enum dma_data_direction direction)
{
	(void)direction;
	if (!attach)
		return;
	struct dma_buf *db = attach->dmabuf;
	if (db && db->virt_base) {
		for (size_t i = 0; i < db->nr_pages; i++) {
			if (db->pages[i] && db->pages[i]->va)
				memcpy((uint8_t *)db->virt_base + (i * PAGE_SIZE),
				       db->pages[i]->va, PAGE_SIZE);
		}
	}
	if (sg_table) {
		sg_free_table(sg_table);
		free(sg_table);
		if (attach->sgt == sg_table)
			attach->sgt = NULL;
	}
}

int dma_buf_begin_cpu_access(struct dma_buf *dmabuf, enum dma_data_direction direction)
{
	(void)dmabuf; (void)direction;
	return 0;
}

int dma_buf_end_cpu_access(struct dma_buf *dmabuf, enum dma_data_direction direction)
{
	(void)dmabuf; (void)direction;
	return 0;
}

int dma_buf_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma, unsigned long pgoff)
{
	if (!dmabuf || !vma)
		return -EINVAL;
	if ((pgoff << PAGE_SHIFT) >= dmabuf->size)
		return -EINVAL;
	return 0;
}

/* Core kbase_mem_phy_alloc & region helpers for lifted mali_kbase_mem[_linux].c */
struct kbase_mem_phy_alloc *kbase_alloc_create(struct kbase_context *kctx, size_t nr_pages,
					       enum kbase_memory_type type, int group_id)
{
	struct kbase_mem_phy_alloc *alloc = (struct kbase_mem_phy_alloc *)calloc(1, sizeof(*alloc));
	if (!alloc)
		return ERR_PTR(-ENOMEM);
	if (nr_pages > 0) {
		alloc->pages = (struct tagged_addr *)calloc(nr_pages, sizeof(struct tagged_addr));
		if (!alloc->pages) {
			free(alloc);
			return ERR_PTR(-ENOMEM);
		}
	}
	atomic_set(&alloc->kref, 1);
	INIT_LIST_HEAD(&alloc->mappings);
	INIT_LIST_HEAD(&alloc->evict_node);
	INIT_LIST_HEAD(&alloc->delegate_hook);
	alloc->type = type;
	alloc->group_id = (u8)group_id;
	if (type == KBASE_MEM_TYPE_NATIVE)
		alloc->imported.native.kctx = kctx;
	return alloc;
}

int kbase_reg_prepare_native(struct kbase_va_region *reg, struct kbase_context *kctx, int group_id)
{
	if (!reg || !kctx)
		return -EINVAL;
	struct kbase_mem_phy_alloc *alloc = kbase_alloc_create(kctx, reg->nr_pages,
							       KBASE_MEM_TYPE_NATIVE, group_id);
	if (IS_ERR(alloc))
		return (int)PTR_ERR(alloc);
	reg->cpu_alloc = alloc;
	reg->gpu_alloc = kbase_mem_phy_alloc_get(alloc);
	alloc->reg = reg;
	return 0;
}

void kbase_add_dma_buf_usage(struct kbase_context *kctx, struct kbase_mem_phy_alloc *alloc)
{
	(void)kctx; (void)alloc;
}

void kbase_remove_dma_buf_usage(struct kbase_context *kctx, struct kbase_mem_phy_alloc *alloc)
{
	(void)kctx; (void)alloc;
}

/* M4b: kbase_csf_scheduler_delegate_imported_buf_alloc_free, kbase_csf_alloc_command_stream_user_pages, kbase_csf_queue_unbind, kbase_csf_queue_unbind_stopped now provided by lifted csf/mali_kbase_csf.c and csf/mali_kbase_csf_scheduler.c. */

void kbase_link_event_mem_page(struct kbase_context *kctx, struct kbase_va_region *reg)
{
	if (kctx && reg)
		list_add(&reg->link, &kctx->csf.event_pages_head);
}

/* M4b runtime support for lifted csf/mali_kbase_csf.c and csf/mali_kbase_csf_scheduler.c. */
extern const u8 kbasep_csf_relative_to_queue_group_priority[];
extern const u8 kbasep_csf_queue_group_priority_to_relative[];

u8 kbase_csf_priority_relative_to_queue_group_priority(u8 priority)
{
	if (priority >= KBASE_QUEUE_GROUP_PRIORITY_COUNT)
		priority = KBASE_QUEUE_GROUP_PRIORITY_LOW;
	return kbasep_csf_relative_to_queue_group_priority[priority];
}

u8 kbase_csf_priority_queue_group_priority_to_relative(u8 priority)
{
	if (priority >= BASE_QUEUE_GROUP_PRIORITY_COUNT)
		priority = BASE_QUEUE_GROUP_PRIORITY_LOW;
	return kbasep_csf_queue_group_priority_to_relative[priority];
}

bool kbase_csf_firmware_mcu_halted(struct kbase_device *kbdev)
{
	(void)kbdev;
	return true;
}

u32 kbase_csf_interface_version(u32 major, u32 minor, u32 patch)
{
	return ((major << 24) | (minor << 16) | (patch << 0));
}

bool kbase_csf_scheduler_timer_is_enabled(struct kbase_device *kbdev)
{
	return kbdev ? (atomic_read(&kbdev->csf.scheduler.timer_enabled) != 0) : false;
}

bool kbase_csf_scheduler_protected_mode_in_use(struct kbase_device *kbdev)
{
	return kbdev ? (kbdev->csf.scheduler.active_protm_grp != NULL) : false;
}

bool bitmap_equal(const unsigned long *src1, const unsigned long *src2, unsigned int nbits)
{
	unsigned int k, lim = nbits / BITS_PER_LONG;
	for (k = 0; k < lim; k++) {
		if (src1[k] != src2[k])
			return false;
	}
	if (nbits % BITS_PER_LONG) {
		unsigned long mask = (1UL << (nbits % BITS_PER_LONG)) - 1UL;
		if ((src1[lim] ^ src2[lim]) & mask)
			return false;
	}
	return true;
}

bool kbase_csf_scheduler_all_csgs_idle(struct kbase_device *kbdev)
{
	if (!kbdev)
		return true;
	return bitmap_equal(kbdev->csf.scheduler.csg_slots_idle_mask,
			    kbdev->csf.scheduler.csg_inuse_bitmap,
			    kbdev->csf.global_iface.group_num);
}

void kbase_csf_scheduler_invoke_tick(struct kbase_device *kbdev)
{
	if (!kbdev)
		return;
	if (atomic_cmpxchg(&kbdev->csf.scheduler.pending_tick_work, 0, 1) == 0)
		complete(&kbdev->csf.scheduler.kthread_signal);
}

void kbase_csf_scheduler_invoke_tock(struct kbase_device *kbdev)
{
	if (!kbdev)
		return;
	if (atomic_cmpxchg(&kbdev->csf.scheduler.pending_tock_work, 0, 1) == 0)
		complete(&kbdev->csf.scheduler.kthread_signal);
}

void kbase_csf_scheduler_append_protm_flag(struct kbase_device *kbdev, u8 flag)
{
	if (!kbdev)
		return;
	int id = atomic_read(&kbdev->csf.scheduler.pages_defer_ctrl.protm_event_id);
	atomic_set(&kbdev->csf.scheduler.pages_defer_ctrl.protm_event_id, id | (flag & 0x3));
}

void kbase_csf_scheduler_complete_protm_event(struct kbase_device *kbdev)
{
	if (!kbdev)
		return;
	int id = atomic_read(&kbdev->csf.scheduler.pages_defer_ctrl.protm_event_id);
	int seq = ((id >> 2) + 1) & 0x3FFFFFFF;
	atomic_set(&kbdev->csf.scheduler.pages_defer_ctrl.protm_event_id, seq << 2);
}

void bitmap_fill(unsigned long *dst, unsigned int nbits)
{
	unsigned int len = BITS_TO_LONGS(nbits) * sizeof(unsigned long);
	memset(dst, 0xff, len);
}

void bitmap_or(unsigned long *dst, const unsigned long *src1,
	       const unsigned long *src2, unsigned int nbits)
{
	unsigned int k, lim = BITS_TO_LONGS(nbits);
	for (k = 0; k < lim; k++)
		dst[k] = src1[k] | src2[k];
}

void bitmap_complement(unsigned long *dst, const unsigned long *src,
		       unsigned int nbits)
{
	unsigned int k, lim = BITS_TO_LONGS(nbits);
	for (k = 0; k < lim; k++)
		dst[k] = ~src[k];
}

int fls(unsigned int x)
{
	return x ? (32 - __builtin_clz(x)) : 0;
}

unsigned int jiffies_to_msecs(const unsigned long j)
{
	return (unsigned int)j;
}

s64 ktime_ms_delta(const ktime_t later, const ktime_t earlier)
{
	return (s64)((later - earlier) / 1000000LL);
}

void reinit_completion(struct completion *x)
{
	if (x)
		x->done = 0;
}

int wait_for_completion_interruptible(struct completion *x)
{
	(void)x;
	return 0;
}

bool queue_delayed_work(struct workqueue_struct *wq, struct delayed_work *dwork,
			unsigned long delay)
{
	(void)wq;
	(void)dwork;
	(void)delay;
	return true;
}

struct task_struct *kthread_run(int (*threadfn)(void *data), void *data,
				const char *namefmt, ...)
{
	(void)threadfn;
	(void)data;
	(void)namefmt;
	static struct task_struct dummy_kthread;
	return &dummy_kthread;
}

int kthread_stop(struct task_struct *k)
{
	(void)k;
	return 0;
}

struct file *shmem_file_setup(const char *name, loff_t size, unsigned long flags)
{
	(void)name;
	(void)size;
	(void)flags;
	struct file *f = (struct file *)calloc(1, sizeof(*f));
	return f ? f : ERR_PTR(-ENOMEM);
}

void KBASE_TLSTREAM_TL_KBASE_DEVICE_CSG_IDLE(struct kbase_device *kbdev, u32 id, u32 csg_nr) { (void)kbdev; (void)id; (void)csg_nr; }
void KBASE_TLSTREAM_TL_KBASE_DEVICE_DEPROGRAM_CSG(struct kbase_device *kbdev, u32 id, u32 slot) { (void)kbdev; (void)id; (void)slot; }
void KBASE_TLSTREAM_TL_KBASE_DEVICE_HALTING_CSG(struct kbase_device *kbdev, u32 id, u32 slot, u32 suspend) { (void)kbdev; (void)id; (void)slot; (void)suspend; }
void KBASE_TLSTREAM_TL_KBASE_DEVICE_PROGRAM_CSG(struct kbase_device *kbdev, u32 id, u32 ctx_id, u32 grp_handle, u32 slot, u32 resume) { (void)kbdev; (void)id; (void)ctx_id; (void)grp_handle; (void)slot; (void)resume; }
void KBASE_TLSTREAM_TL_KBASE_DEVICE_PROTM_ENTER_CSG(struct kbase_device *kbdev, u32 id, u32 csg_nr) { (void)kbdev; (void)id; (void)csg_nr; }
void KBASE_TLSTREAM_TL_KBASE_DEVICE_SUSPEND_CSG(struct kbase_device *kbdev, u32 id, u32 csg_nr) { (void)kbdev; (void)id; (void)csg_nr; }
void KBASE_TLSTREAM_TL_KBASE_GPUCMDQUEUE_KICK(struct kbase_device *kbdev, u32 ctx_id, u64 gpu_addr) { (void)kbdev; (void)ctx_id; (void)gpu_addr; }

void kbase_hwcnt_backend_csf_on_prfcnt_disable(void *info) { (void)info; }
void kbase_hwcnt_backend_csf_on_prfcnt_enable(void *info) { (void)info; }
void kbase_hwcnt_backend_csf_on_prfcnt_overflow(void *info) { (void)info; }
void kbase_hwcnt_backend_csf_on_prfcnt_sample(void *info) { (void)info; }
void kbase_hwcnt_backend_csf_on_prfcnt_threshold(void *info) { (void)info; }
void kbase_hwcnt_backend_csf_protm_entered(void *info) { (void)info; }
void kbase_ipa_control_protm_entered(struct kbase_device *kbdev) { (void)kbdev; }
void kbase_ipa_protection_mode_switch_event(struct kbase_device *kbdev) { (void)kbdev; }

/* M5 runtime support for lifted device/mali_kbase_device.c, device/backend/mali_kbase_device_csf.c, and mali_kbase_core_linux.c. */

u64 DMA_BIT_MASK(int n) { return (n >= 64) ? ~0ULL : ((1ULL << n) - 1ULL); }
int dma_set_max_seg_size(struct device *dev, unsigned int size) { (void)dev; (void)size; return 0; }
bool __clk_is_enabled(struct clk *clk) { (void)clk; return true; }
void clk_put(struct clk *clk) { (void)clk; }
const char *dev_name(const struct device *dev) { (void)dev; return "mali0"; }
struct device *get_device(struct device *dev) { return dev; }
void put_device(struct device *dev) { (void)dev; }
unsigned int iminor(const struct inode *inode) { (void)inode; return 0; }
void *irq_get_irq_data(unsigned int irq) { (void)irq; return NULL; }
u32 irqd_get_trigger_type(void *d) { (void)d; return 0; }
void sema_init(struct semaphore *sem, int val) { (void)sem; (void)val; }
void down(struct semaphore *sem) { (void)sem; }
void up(struct semaphore *sem) { (void)sem; }
void poll_wait(struct file *filp, wait_queue_head_t *wait_address, poll_table *p) { (void)filp; (void)wait_address; (void)p; }
int register_oom_notifier(struct notifier_block *nb) { (void)nb; return 0; }
int unregister_oom_notifier(struct notifier_block *nb) { (void)nb; return 0; }
int sysfs_create_group(void *kobj, const struct attribute_group *grp) { (void)kobj; (void)grp; return 0; }
void sysfs_remove_group(void *kobj, const struct attribute_group *grp) { (void)kobj; (void)grp; }
struct platform_device *to_platform_device(struct device *dev) { (void)dev; return NULL; }
struct resource *platform_get_resource(struct platform_device *pdev, unsigned int type, unsigned int num) { (void)pdev; (void)type; (void)num; return NULL; }
u64 resource_size(const struct resource *res) { return res ? (res->end - res->start + 1ULL) : 0ULL; }
void *request_mem_region(u64 start, u64 n, const char *name) { (void)start; (void)n; (void)name; return (void *)1; }
void release_mem_region(u64 start, u64 n) { (void)start; (void)n; }
void *mali_ioremap(u64 offset, size_t size) { (void)offset; (void)size; return NULL; }
void mali_iounmap(void *addr) { (void)addr; }

void kbase_arbiter_pm_early_term(struct kbase_device *kbdev) { (void)kbdev; }
unsigned long kbase_context_get_unmapped_area(struct kbase_context *kctx, unsigned long addr, unsigned long len, unsigned long pgoff, unsigned long flags)
{
	(void)kctx; (void)addr; (void)len; (void)pgoff; (void)flags;
	return 0;
}
int kbase_csf_debugfs_init(struct kbase_device *kbdev) { (void)kbdev; return 0; }
int kbase_csf_fence_timer_debugfs_init(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_csf_fence_timer_debugfs_term(struct kbase_device *kbdev) { (void)kbdev; }
void kbase_debug_assert_register_hook(kbase_debug_assert_hook *func, void *param) { (void)func; (void)param; }
int kbase_device_debugfs_init(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_device_debugfs_term(struct kbase_device *kbdev) { (void)kbdev; }
int kbase_gpu_device_create(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_gpu_device_destroy(struct kbase_device *kbdev) { (void)kbdev; }

int kbase_hwcnt_backend_csf_create(void *if_fw, u32 ring_buf_cnt, void *watchdog, void *out, u32 timer_interval) { (void)if_fw; (void)ring_buf_cnt; (void)watchdog; (void)out; (void)timer_interval; return 0; }
void kbase_hwcnt_backend_csf_destroy(void *iface) { (void)iface; }
int kbase_hwcnt_backend_csf_if_fw_create(struct kbase_device *kbdev, void *out) { (void)kbdev; (void)out; return 0; }
void kbase_hwcnt_backend_csf_if_fw_destroy(void *if_fw) { (void)if_fw; }
int kbase_hwcnt_backend_csf_metadata_init(void *iface) { (void)iface; return 0; }
void kbase_hwcnt_backend_csf_metadata_term(void *iface) { (void)iface; }
void kbase_hwcnt_backend_csf_ring_buf_term(void *iface) { (void)iface; }
int kbase_hwcnt_context_init(void *iface, struct kbase_hwcnt_context **out) { (void)iface; if (out) *out = NULL; return 0; }
void kbase_hwcnt_context_term(void *hctx) { (void)hctx; }
int kbase_hwcnt_virtualizer_init(void *hctx, u64 threshold_ns, void **out) { (void)hctx; (void)threshold_ns; if (out) *out = NULL; return 0; }
void kbase_hwcnt_virtualizer_term(void *hvirt) { (void)hvirt; }
int kbase_hwcnt_watchdog_if_timer_create(void *out) { (void)out; return 0; }
void kbase_hwcnt_watchdog_if_timer_destroy(void *w) { (void)w; }

int kbase_install_interrupts(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_release_interrupts(struct kbase_device *kbdev) { (void)kbdev; }
int kbase_ipa_control_init(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_ipa_control_term(struct kbase_device *kbdev) { (void)kbdev; }
int kbase_kinstr_prfcnt_enum_info(void *ctx, void *enum_info) { (void)ctx; (void)enum_info; return -EINVAL; }
int kbase_kinstr_prfcnt_init(void *hvirt, struct kbase_kinstr_prfcnt_context **out) { (void)hvirt; if (out) *out = NULL; return 0; }
int kbase_kinstr_prfcnt_setup(void *ctx, void *setup) { (void)ctx; (void)setup; return -EINVAL; }
void kbase_kinstr_prfcnt_term(void *ctx) { (void)ctx; }
int kbase_ktrace_init(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_ktrace_term(struct kbase_device *kbdev) { (void)kbdev; }
int kbase_timeline_init(void **timeline, void *flags) { if (timeline) *timeline = NULL; (void)flags; return 0; }
void kbase_timeline_term(void *timeline) { (void)timeline; }
int kbase_timeline_io_acquire(struct kbase_device *kbdev, u32 flags) { (void)kbdev; (void)flags; return -EINVAL; }
void kbase_timeline_io_debugfs_init(struct kbase_device *kbdev) { (void)kbdev; }
void kbase_timeline_streams_flush(void *timeline) { (void)timeline; }
int kbasep_mem_profile_debugfs_insert(struct kbase_context *kctx, char *data, size_t size) { (void)kctx; (void)data; (void)size; return 0; }

__attribute__((weak)) int platform_get_irq_byname(struct platform_device *pdev, const char *name) { (void)pdev; (void)name; return -ENXIO; }
__attribute__((weak)) int platform_get_irq_byname_optional(struct platform_device *pdev, const char *name) { (void)pdev; (void)name; return -ENXIO; }

/* Debug (-O0) completeness helpers for lifted M4b + M5 cold/sysfs paths. */
void KBASE_KTRACE_RBUF_DUMP(struct kbase_device *kbdev) { (void)kbdev; }
void mali_kbase_print_cs_experimental(void) {}
int kbase_param_set_uint_minmax(const char *val, const void *kp, unsigned int min, unsigned int max)
{
	(void)val; (void)kp; (void)min; (void)max;
	return 0;
}
__attribute__((weak)) char *kstrdup(const char *s, gfp_t gfp)
{
	(void)gfp;
	return s ? strdup(s) : NULL;
}
__attribute__((weak)) int kstrtoull(const char *s, unsigned int base, unsigned long long *res)
{
	if (!s || !res) return -EINVAL;
	char *end = NULL;
	*res = strtoull(s, &end, (int)base);
	return (end == s) ? -EINVAL : 0;
}
__attribute__((weak)) int kstrtou32(const char *s, unsigned int base, u32 *res)
{
	unsigned long long v = 0;
	int r = kstrtoull(s, base, &v);
	if (r == 0 && res) *res = (u32)v;
	return r;
}
__attribute__((weak)) int kstrtouint(const char *s, unsigned int base, unsigned int *res)
{
	unsigned long long v = 0;
	int r = kstrtoull(s, base, &v);
	if (r == 0 && res) *res = (unsigned int)v;
	return r;
}
__attribute__((weak)) int platform_driver_register(struct platform_driver *drv) { (void)drv; return 0; }
__attribute__((weak)) void platform_driver_unregister(struct platform_driver *drv) { (void)drv; }
