/* SPDX-License-Identifier: MIT */
#include "linux/ukshim_base.h"
#include <linux/io-pgtable.h>
#include "io-pgtable-arm.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Synthetic MMIO virtual base address assigned to `ptdev->iomem`. */
#define UKSHIM_MMIO_BASE_ADDR 0x100000000000ULL

static const struct panthor_host_abi *g_active_abi = NULL;
struct bus_type platform_bus_type = { .name = "platform" };

void panthor_host_abi_set(const struct panthor_host_abi *abi)
{
	g_active_abi = abi;
}

const struct panthor_host_abi *panthor_host_abi_get(void)
{
	return g_active_abi;
}

void *ukshim_get_mmio_base(void)
{
	return (void *)(uintptr_t)UKSHIM_MMIO_BASE_ADDR;
}

void *ukshim_kmalloc(size_t size, gfp_t flags)
{
	void *p = NULL;
	if (g_active_abi && g_active_abi->os_kmalloc)
		p = g_active_abi->os_kmalloc(g_active_abi->backend_ctx, size, flags);
	else
		p = malloc(size ? size : 1);
	if (p && (flags & __GFP_ZERO))
		memset(p, 0, size);
	return p;
}

void *ukshim_kzalloc(size_t size, gfp_t flags)
{
	return ukshim_kmalloc(size, flags | __GFP_ZERO);
}

void ukshim_kfree(const void *ptr)
{
	if (!ptr)
		return;
	if (g_active_abi && g_active_abi->os_kfree)
		g_active_abi->os_kfree(g_active_abi->backend_ctx, (void *)ptr);
	else
		free((void *)ptr);
}

struct page *ukshim_alloc_pages(gfp_t gfp, unsigned int order)
{
	size_t nr_pages = 1UL << order;
	uint64_t gpa = 0;
	void *va = NULL;

	if (g_active_abi && g_active_abi->os_alloc_phys_pages)
		va = g_active_abi->os_alloc_phys_pages(g_active_abi->backend_ctx,
						       nr_pages, &gpa);
	else
		va = ukshim_phys_alloc_pages(nr_pages, &gpa);

	if (!va)
		return NULL;
	if (gfp & __GFP_ZERO)
		memset(va, 0, nr_pages << PAGE_SHIFT);

	struct page *pg = (struct page *)calloc(1, sizeof(*pg));
	if (!pg) {
		if (g_active_abi && g_active_abi->os_free_phys_pages)
			g_active_abi->os_free_phys_pages(g_active_abi->backend_ctx,
							 va, nr_pages);
		else
			ukshim_phys_free_pages(va, nr_pages);
		return NULL;
	}
	pg->host_va = va;
	pg->gpa = gpa;
	pg->order = order;
	return pg;
}

void ukshim_free_pages(struct page *page, unsigned int order)
{
	if (!page)
		return;
	size_t nr_pages = 1UL << order;
	if (g_active_abi && g_active_abi->os_free_phys_pages)
		g_active_abi->os_free_phys_pages(g_active_abi->backend_ctx,
						 page->host_va, nr_pages);
	else
		ukshim_phys_free_pages(page->host_va, nr_pages);
	free(page);
}

u64 ukshim_ktime_get_ns(void)
{
	if (g_active_abi && g_active_abi->os_ktime_get_ns)
		return g_active_abi->os_ktime_get_ns(g_active_abi->backend_ctx);
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (u64)ts.tv_sec * 1000000000ULL + (u64)ts.tv_nsec;
}

u32 ukshim_mmio_read32(const volatile void __iomem *addr)
{
	uintptr_t raw = (uintptr_t)addr;
	if (raw >= UKSHIM_MMIO_BASE_ADDR && g_active_abi && g_active_abi->hw_mmio_read32) {
		uint32_t offset = (uint32_t)(raw - UKSHIM_MMIO_BASE_ADDR);
		return g_active_abi->hw_mmio_read32(g_active_abi->backend_ctx, offset);
	}
	return *(const volatile u32 *)addr;
}

void ukshim_mmio_write32(u32 val, volatile void __iomem *addr)
{
	uintptr_t raw = (uintptr_t)addr;
	if (raw >= UKSHIM_MMIO_BASE_ADDR && g_active_abi && g_active_abi->hw_mmio_write32) {
		uint32_t offset = (uint32_t)(raw - UKSHIM_MMIO_BASE_ADDR);
		g_active_abi->hw_mmio_write32(g_active_abi->backend_ctx, offset, val);
		return;
	}
	*(volatile u32 *)addr = val;
}

int platform_get_irq_byname(struct platform_device *pdev, const char *name)
{
	(void)pdev;
	if (!name)
		return -ENODEV;
	if (strcmp(name, "gpu") == 0)
		return PANTHOR_IRQ_GPU + 1;
	if (strcmp(name, "mmu") == 0)
		return PANTHOR_IRQ_MMU + 1;
	if (strcmp(name, "job") == 0)
		return PANTHOR_IRQ_JOB + 1;
	if (strcmp(name, "pwr") == 0)
		return PANTHOR_IRQ_PWR + 1;
	return -ENODEV;
}

int platform_get_irq_byname_optional(struct platform_device *pdev, const char *name)
{
	return platform_get_irq_byname(pdev, name);
}

int devm_request_threaded_irq(struct device *dev, unsigned int irq,
			      irq_handler_t handler, irq_handler_t thread_fn,
			      unsigned long irqflags, const char *devname,
			      void *dev_id)
{
	(void)dev; (void)handler; (void)irqflags; (void)devname;
	if (irq == 0 || irq > PANTHOR_IRQ_COUNT)
		return -EINVAL;
	if (g_active_abi && g_active_abi->hw_irq_register) {
		return g_active_abi->hw_irq_register(
			g_active_abi->backend_ctx,
			(enum panthor_irq_line)(irq - 1),
			(panthor_irq_handler_fn)thread_fn,
			dev_id);
	}
	return 0;
}

void synchronize_irq(unsigned int irq)
{
	(void)irq;
}

struct device_driver *driver_find(const char *name, const struct bus_type *bus)
{
	(void)name; (void)bus;
	return NULL;
}

int driver_for_each_device(struct device_driver *drv, struct device *start,
			   void *data, int (*fn)(struct device *dev, void *data))
{
	(void)drv; (void)start; (void)data; (void)fn;
	return 0;
}

/*
 * Wire `alloc_io_pgtable_ops` / `free_io_pgtable_ops` directly to unmodified
 * `drivers/iommu/io-pgtable-arm.c` (`io_pgtable_arm_64_lpae_s1_init_fns`).
 */
struct io_pgtable_ops *alloc_io_pgtable_ops(enum io_pgtable_fmt fmt,
					    struct io_pgtable_cfg *cfg,
					    void *cookie)
{
	struct io_pgtable *iop = NULL;
	if (fmt == ARM_64_LPAE_S1)
		iop = io_pgtable_arm_64_lpae_s1_init_fns.alloc(cfg, cookie);
	else if (fmt == ARM_MALI_LPAE)
		iop = io_pgtable_arm_mali_lpae_init_fns.alloc(cfg, cookie);
	if (!iop)
		return NULL;
	iop->fmt = fmt;
	iop->cookie = cookie;
	iop->cfg = *cfg;
	return &iop->ops;
}

void free_io_pgtable_ops(struct io_pgtable_ops *ops)
{
	if (!ops)
		return;
	struct io_pgtable *iop = io_pgtable_ops_to_pgtable(ops);
	if (iop->fmt == ARM_64_LPAE_S1)
		io_pgtable_arm_64_lpae_s1_init_fns.free(iop);
	else if (iop->fmt == ARM_MALI_LPAE)
		io_pgtable_arm_mali_lpae_init_fns.free(iop);
}

/* Weak fallbacks overridden by unmodified panthor_device.c */
struct panthor_device;
__attribute__((weak))
void panthor_device_schedule_reset(struct panthor_device *ptdev)
{
	(void)ptdev;
}

__attribute__((weak))
const char *panthor_exception_name(struct panthor_device *ptdev, u32 code)
{
	(void)ptdev; (void)code;
	return "PANTHOR_EXCEPTION";
}


#include "drm/ukshim_drm_base.h"
void ukshim_drm_gem_object_free(struct kref *kref)
{
	struct drm_gem_object *obj = container_of(kref, struct drm_gem_object, refcount);
	if (obj->funcs && obj->funcs->free)
		obj->funcs->free(obj);
}

/* Linux 6.13+ iommu-pages.h backing routed through ukshim_phys_arena (fixes Audit S-08) */
#define UKSHIM_IOMMU_MULTI_MAX 256
static struct { void *va; size_t nr_pages; } g_iommu_multi[UKSHIM_IOMMU_MULTI_MAX];
static pthread_mutex_t g_iommu_multi_lock = PTHREAD_MUTEX_INITIALIZER;

void *iommu_alloc_pages_node_sz(int nid, gfp_t gfp, size_t size)
{
	(void)nid;
	size_t nr = (size + PAGE_SIZE - 1) >> PAGE_SHIFT;
	if (nr == 0)
		nr = 1;
	uint64_t gpa = 0;
	void *va = ukshim_phys_alloc_pages(nr, &gpa);
	if (va && (gfp & __GFP_ZERO))
		memset(va, 0, nr << PAGE_SHIFT);
	if (va && nr > 1) {
		pthread_mutex_lock(&g_iommu_multi_lock);
		for (size_t i = 0; i < UKSHIM_IOMMU_MULTI_MAX; i++) {
			if (!g_iommu_multi[i].va) {
				g_iommu_multi[i].va = va;
				g_iommu_multi[i].nr_pages = nr;
				break;
			}
		}
		pthread_mutex_unlock(&g_iommu_multi_lock);
	}
	return va;
}

void iommu_free_pages(void *virt)
{
	if (!virt)
		return;
	size_t nr = 1;
	pthread_mutex_lock(&g_iommu_multi_lock);
	for (size_t i = 0; i < UKSHIM_IOMMU_MULTI_MAX; i++) {
		if (g_iommu_multi[i].va == virt) {
			nr = g_iommu_multi[i].nr_pages;
			g_iommu_multi[i].va = NULL;
			g_iommu_multi[i].nr_pages = 0;
			break;
		}
	}
	pthread_mutex_unlock(&g_iommu_multi_lock);
	ukshim_phys_free_pages(virt, nr);
}

int iommu_pages_start_incoherent(void *virt, struct device *dev)
{
	(void)virt; (void)dev;
	return 0;
}

void iommu_pages_free_incoherent(void *virt, struct device *dev)
{
	(void)dev;
	iommu_free_pages(virt);
}

#define UKSHIM_MAX_MOD_INITS 16
static int (*g_panthor_mod_inits[UKSHIM_MAX_MOD_INITS])(void);
static size_t g_panthor_mod_init_count = 0;
static struct platform_driver *g_registered_pdrv = NULL;
static bool g_panthor_mod_inited = false;

void ukshim_set_panthor_module_init(int (*fn)(void))
{
	if (!fn)
		return;
	for (size_t i = 0; i < g_panthor_mod_init_count; i++) {
		if (g_panthor_mod_inits[i] == fn)
			return;
	}
	if (g_panthor_mod_init_count < UKSHIM_MAX_MOD_INITS)
		g_panthor_mod_inits[g_panthor_mod_init_count++] = fn;
}

int ukshim_run_panthor_module_init(void)
{
	if (g_panthor_mod_inited)
		return 0;
	if (g_panthor_mod_init_count == 0)
		return -ENODEV;
	for (size_t i = 0; i < g_panthor_mod_init_count; i++) {
		int ret = g_panthor_mod_inits[i]();
		if (ret != 0)
			return ret;
	}
	g_panthor_mod_inited = true;
	return 0;
}

int platform_driver_register(struct platform_driver *drv)
{
	g_registered_pdrv = drv;
	return 0;
}

struct platform_driver *ukshim_get_registered_platform_driver(void)
{
	return g_registered_pdrv;
}

/* Real asynchronous workqueue thread so panthor_sched.c tick_work & sync_upd_work
 * execute without deadlocking on caller-held locks. */
#define UKSHIM_WQ_RING_CAP 256
static pthread_mutex_t g_wq_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_wq_cond = PTHREAD_COND_INITIALIZER;
static struct work_struct *g_wq_ring[UKSHIM_WQ_RING_CAP];
static size_t g_wq_head = 0, g_wq_tail = 0;
static bool g_wq_started = false;
static pthread_t g_wq_thread;

static void *ukshim_wq_worker(void *arg)
{
	(void)arg;
	pthread_mutex_lock(&g_wq_lock);
	for (;;) {
		while (g_wq_head == g_wq_tail)
			pthread_cond_wait(&g_wq_cond, &g_wq_lock);
		struct work_struct *w = g_wq_ring[g_wq_head];
		g_wq_head = (g_wq_head + 1) % UKSHIM_WQ_RING_CAP;
		work_func_t fn = (w && !w->disabled) ? w->func : NULL;
		pthread_mutex_unlock(&g_wq_lock);
		if (fn)
			fn(w);
		pthread_mutex_lock(&g_wq_lock);
	}
	pthread_mutex_unlock(&g_wq_lock);
	return NULL;
}

bool ukshim_queue_work(struct workqueue_struct *wq, struct work_struct *w)
{
	(void)wq;
	if (!w || !w->func || w->disabled)
		return false;
	pthread_mutex_lock(&g_wq_lock);
	if (!g_wq_started) {
		g_wq_started = true;
		pthread_create(&g_wq_thread, NULL, ukshim_wq_worker, NULL);
		pthread_detach(g_wq_thread);
	}
	/* Deduplicate already-queued work_struct */
	for (size_t i = g_wq_head; i != g_wq_tail; i = (i + 1) % UKSHIM_WQ_RING_CAP) {
		if (g_wq_ring[i] == w) {
			pthread_mutex_unlock(&g_wq_lock);
			return false;
		}
	}
	size_t next = (g_wq_tail + 1) % UKSHIM_WQ_RING_CAP;
	if (next != g_wq_head) {
		g_wq_ring[g_wq_tail] = w;
		g_wq_tail = next;
		pthread_cond_signal(&g_wq_cond);
	}
	pthread_mutex_unlock(&g_wq_lock);
	return true;
}


#include <linux/xarray.h>

struct kmem_cache *radix_tree_node_cachep = NULL;

__attribute__((constructor))
static void ukshim_radix_tree_cache_init(void)
{
	if (!radix_tree_node_cachep) {
		radix_tree_node_cachep = kmem_cache_create(
			"radix_tree_node", (unsigned int)sizeof(struct xa_node),
			0, 0, NULL);
	}
}

void radix_tree_node_rcu_free(struct rcu_head *head)
{
	struct xa_node *node = container_of(head, struct xa_node, rcu_head);
	kmem_cache_free(radix_tree_node_cachep, node);
}


struct task_struct *ukshim_current(void)
{
	static __thread struct task_struct t = {
		.comm = "panthor_emu",
		.pid = 1,
		.tgid = 1,
		.group_leader = NULL,
		.state = TASK_RUNNING,
		.woken = 0,
		.initialized = 0,
	};
	if (!t.initialized) {
		pthread_mutex_init(&t.sched_mtx, NULL);
		pthread_cond_init(&t.sched_cv, NULL);
		t.group_leader = &t;
		t.initialized = 1;
	}
	return &t;
}

void ukshim_set_current_state(unsigned int state)
{
	struct task_struct *t = ukshim_current();
	pthread_mutex_lock(&t->sched_mtx);
	t->state = state;
	if (state == TASK_RUNNING)
		t->woken = 0;
	pthread_mutex_unlock(&t->sched_mtx);
}

int wake_up_process(struct task_struct *tsk)
{
	if (!tsk)
		return 0;
	pthread_mutex_lock(&tsk->sched_mtx);
	tsk->woken = 1;
	tsk->state = TASK_RUNNING;
	pthread_cond_signal(&tsk->sched_cv);
	pthread_mutex_unlock(&tsk->sched_mtx);
	return 1;
}

int wake_up_state(struct task_struct *tsk, unsigned int state)
{
	(void)state;
	return wake_up_process(tsk);
}

long schedule_timeout(long timeout)
{
	struct task_struct *t = ukshim_current();
	if (timeout <= 0) {
		ukshim_set_current_state(TASK_RUNNING);
		return 0;
	}
	pthread_mutex_lock(&t->sched_mtx);
	if (t->woken || t->state == TASK_RUNNING) {
		t->woken = 0;
		t->state = TASK_RUNNING;
		pthread_mutex_unlock(&t->sched_mtx);
		return timeout;
	}
	if (timeout == MAX_SCHEDULE_TIMEOUT) {
		while (!t->woken && t->state != TASK_RUNNING)
			pthread_cond_wait(&t->sched_cv, &t->sched_mtx);
		t->woken = 0;
		t->state = TASK_RUNNING;
		pthread_mutex_unlock(&t->sched_mtx);
		return MAX_SCHEDULE_TIMEOUT;
	}
	struct timespec now, end;
	clock_gettime(CLOCK_REALTIME, &now);
	uint64_t ns = (uint64_t)timeout * (1000000000ULL / (uint64_t)HZ);
	end.tv_sec = now.tv_sec + (time_t)(ns / 1000000000ULL);
	end.tv_nsec = now.tv_nsec + (long)(ns % 1000000000ULL);
	if (end.tv_nsec >= 1000000000L) {
		end.tv_sec += 1;
		end.tv_nsec -= 1000000000L;
	}
	int rc = 0;
	while (!t->woken && t->state != TASK_RUNNING && rc != ETIMEDOUT)
		rc = pthread_cond_timedwait(&t->sched_cv, &t->sched_mtx, &end);
	bool was_woken = t->woken || t->state == TASK_RUNNING;
	t->woken = 0;
	t->state = TASK_RUNNING;
	pthread_mutex_unlock(&t->sched_mtx);
	if (!was_woken && rc == ETIMEDOUT)
		return 0;
	struct timespec after;
	clock_gettime(CLOCK_REALTIME, &after);
	int64_t rem_ns = ((int64_t)end.tv_sec - (int64_t)after.tv_sec) * 1000000000LL +
			 ((int64_t)end.tv_nsec - (int64_t)after.tv_nsec);
	if (rem_ns <= 0)
		return 1;
	long rem_jiffies = (long)((uint64_t)rem_ns / (1000000000ULL / (uint64_t)HZ));
	return rem_jiffies > 0 ? rem_jiffies : 1;
}

static struct workqueue_struct g_ukshim_system_wq;
struct workqueue_struct *system_wq = &g_ukshim_system_wq;
