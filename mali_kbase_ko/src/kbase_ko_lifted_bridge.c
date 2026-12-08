#define _GNU_SOURCE
#include "kbase_ko_lifted_bridge.h"

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

#include <mali_kbase.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <mali_kbase_mem.h>
#include <mali_kbase_reg_track.h>
#include <mali_kbase_csf_firmware.h>
#include <mali_kbase_csf_scheduler.h>
#include <device/mali_kbase_device.h>
#include <linux/seq_file.h>
#include <mali_kbase_csf_cpu_queue.h>
#include <mali_kbase_csf_util.h>

extern void kbase_ko_shim_set_doorbell_hook(void (*fn)(void *model));
extern void kbase_csf_ring_cs_user_doorbell(struct kbase_device *kbdev, struct kbase_queue *queue);
extern int kbase_device_list_init(struct kbase_device *kbdev);

#define KBASE_KO_LIFTED_MAX_QUEUES 64U
#define KBASE_KO_LIFTED_MAX_REGIONS 8192U

struct kbase_ko_queue_sidecar {
	bool active;
	struct kbase_queue *queue;
	uint64_t buffer_gpu_va;
	uint32_t buffer_size;
	uint8_t group_handle;
	uint8_t csi_index;
	int doorbell_nr;
	void *user_io_pages;
	void *cs_state;
	bool blocked;
	uint64_t pending_extract;
};

struct kbase_ko_region_sidecar {
	bool active;
	bool direct_rb;
	uint64_t gpu_va;
	void *cookie_ptr;
	struct kbase_va_region *reg;
	struct kbase_mem_phy_alloc *alloc;
};

static int direct_rb_insert_region(struct rb_root *rbtree, struct kbase_va_region *new_reg)
{
	struct rb_node **link = &rbtree->rb_node;
	struct rb_node *parent = NULL;
	while (*link) {
		parent = *link;
		struct kbase_va_region *cur = rb_entry(parent, struct kbase_va_region, rblink);
		if (new_reg->start_pfn < cur->start_pfn)
			link = &(*link)->rb_left;
		else if (new_reg->start_pfn > cur->start_pfn)
			link = &(*link)->rb_right;
		else
			return -EEXIST;
	}
	new_reg->rbtree = rbtree;
	rb_link_node(&new_reg->rblink, parent, link);
	rb_insert_color(&new_reg->rblink, rbtree);
	return 0;
}

struct kbase_ko_lifted_ctx {
	struct kbase_device *kbdev;
	struct inode inode;
	struct file filp;
	void *owner_ctx;
	kbase_ko_csf_drain_fn drain_cb;
	kbase_ko_csf_queue_release_fn release_cb;
	bool explicit_flags_set;
	int next_doorbell_nr;
	struct kbase_ko_queue_sidecar queues[KBASE_KO_LIFTED_MAX_QUEUES];
	struct kbase_ko_region_sidecar regions[KBASE_KO_LIFTED_MAX_REGIONS];
};

static uint64_t g_lifted_user_doorbell_count = 0;
static uint64_t g_lifted_ioctl_delegated_count = 0;
static int g_next_dev_minor = 10;
static pthread_mutex_t g_dev_reg_lock = PTHREAD_MUTEX_INITIALIZER;
#define KBASE_KO_MAX_REG_KBDEVS 64U
static struct kbase_device *g_registered_kbdevs[KBASE_KO_MAX_REG_KBDEVS];
extern void kbase_device_list_term(struct kbase_device *kbdev);

void kbase_ko_lifted_unregister_kbdev(struct kbase_device *kbdev)
{
	if (!kbdev)
		return;
	pthread_mutex_lock(&g_dev_reg_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_REG_KBDEVS; i++) {
		if (g_registered_kbdevs[i] == kbdev) {
			g_registered_kbdevs[i] = NULL;
			kbase_device_list_term(kbdev);
			break;
		}
	}
	pthread_mutex_unlock(&g_dev_reg_lock);
}

static struct kbase_ko_lifted_ctx *g_active_event_lctx = NULL;

static void lifted_kernel_doorbell_hook(void *model)
{
	(void)model;
	struct kbase_ko_lifted_ctx *lctx = g_active_event_lctx;
	if (lctx && lctx->drain_cb)
		lctx->drain_cb(lctx->owner_ctx);
}

static struct kbase_file *lctx_get_kfile(struct kbase_ko_lifted_ctx *lctx)
{
	return lctx ? (struct kbase_file *)lctx->filp.private_data : NULL;
}

static struct kbase_context *lctx_get_kctx(struct kbase_ko_lifted_ctx *lctx)
{
	struct kbase_file *kfile = lctx_get_kfile(lctx);
	if (!kfile)
		return NULL;
	if (atomic_read(&kfile->setup_state) != KBASE_FILE_COMPLETE)
		return NULL;
	return kfile->kctx;
}

static void release_queue_sidecar(struct kbase_ko_lifted_ctx *lctx,
				  struct kbase_ko_queue_sidecar *sc)
{
	if (!sc || !sc->active)
		return;
	if (sc->queue) {
		/* Clear user_io_addr and user doorbell before lifted teardown. */
		sc->queue->user_io_addr = NULL;
		sc->queue->doorbell_nr = KBASEP_USER_DB_NR_INVALID;
		sc->queue->handle = BASEP_MEM_INVALID_HANDLE;
	}
	if (lctx->release_cb)
		lctx->release_cb(lctx->owner_ctx, sc->user_io_pages, sc->cs_state);
	memset(sc, 0, sizeof(*sc));
}

void *kbase_ko_lifted_open(void *kbdev_opaque,
			   void *owner_ctx,
			   kbase_ko_csf_drain_fn drain_cb,
			   kbase_ko_csf_queue_release_fn release_cb)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev || !kbdev->mdev.fops || !kbdev->mdev.fops->open)
		return NULL;

	pthread_mutex_lock(&g_dev_reg_lock);
	bool already_reg = false;
	for (uint32_t i = 0; i < KBASE_KO_MAX_REG_KBDEVS; i++) {
		if (g_registered_kbdevs[i] == kbdev) { already_reg = true; break; }
	}
	if (!already_reg) {
		kbdev->mdev.minor = g_next_dev_minor++;
		INIT_LIST_HEAD(&kbdev->entry);
		(void)kbase_device_list_init(kbdev);
		for (uint32_t i = 0; i < KBASE_KO_MAX_REG_KBDEVS; i++) {
			if (!g_registered_kbdevs[i]) { g_registered_kbdevs[i] = kbdev; break; }
		}
	}
	kbdev->csf.firmware_inited = true;
	int minor = kbdev->mdev.minor;
	pthread_mutex_unlock(&g_dev_reg_lock);

	struct kbase_ko_lifted_ctx *lctx =
		(struct kbase_ko_lifted_ctx *)calloc(1, sizeof(*lctx));
	if (!lctx)
		return NULL;

	lctx->kbdev = kbdev;
	lctx->owner_ctx = owner_ctx;
	lctx->drain_cb = drain_cb;
	lctx->release_cb = release_cb;
	lctx->inode.i_rdev = (unsigned int)minor;
	lctx->next_doorbell_nr = 1;

	/* Lifted kbase_open() in mali_kbase_core_linux.c creates struct kbase_file. */
	int err = kbdev->mdev.fops->open(&lctx->inode, &lctx->filp);
	if (err != 0) {
		free(lctx);
		return NULL;
	}
	return lctx;
}

void kbase_ko_lifted_close(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx)
		return;

	/* Release host-owned CSF sidecars before lifted kbase_destroy_context(). */
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (lctx->queues[i].active)
			release_queue_sidecar(lctx, &lctx->queues[i]);
	}

	/*
	 * Run lifted kbase_release() -> kbase_destroy_context() BEFORE freeing
	 * region allocs: kbase_csf_ctx_term() accesses queue->queue_reg and then
	 * kbase_region_tracker_term() frees all struct kbase_va_region nodes.
	 */
	if (lctx->kbdev && lctx->kbdev->mdev.fops && lctx->kbdev->mdev.fops->release)
		(void)lctx->kbdev->mdev.fops->release(&lctx->inode, &lctx->filp);

	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_REGIONS; i++) {
		if (lctx->regions[i].active && lctx->regions[i].alloc) {
			kfree(lctx->regions[i].alloc);
			lctx->regions[i].alloc = NULL;
		}
		lctx->regions[i].active = false;
		lctx->regions[i].reg = NULL;
	}

	free(lctx);
}

int kbase_ko_lifted_ioctl(void *lctx_opaque, unsigned int cmd, void *arg)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !lctx->kbdev || !lctx->kbdev->mdev.fops ||
	    !lctx->kbdev->mdev.fops->unlocked_ioctl)
		return -EBADF;

	struct kbase_file *kfile = lctx_get_kfile(lctx);
	if (!kfile)
		return -EBADF;

	unsigned int nr = _IOC_NR(cmd);

	/* Allow repeated VERSION_CHECK probes prior to SET_FLAGS (e.g. test_v32). */
	if (nr == _IOC_NR(KBASE_IOCTL_VERSION_CHECK)) {
		if (!arg)
			return -EINVAL;
		if (atomic_read(&kfile->setup_state) == KBASE_FILE_NEED_CTX)
			atomic_set(&kfile->setup_state, KBASE_FILE_NEED_VSN);
	}

	/*
	 * Legacy tests may call SET_FLAGS without an explicit VERSION_CHECK first.
	 * Run a default 1.38 handshake through lifted kbase_ioctl() so the
	 * upstream kbase_file state machine advances cleanly to KBASE_FILE_NEED_CTX.
	 */
	if (nr == _IOC_NR(KBASE_IOCTL_SET_FLAGS)) {
		if (!arg)
			return -EINVAL;
		if (lctx->explicit_flags_set)
			return -EINVAL;
		if (atomic_read(&kfile->setup_state) == KBASE_FILE_NEED_VSN) {
			struct kbase_ioctl_version_check vc = {
				.major = BASE_UK_VERSION_MAJOR,
				.minor = BASE_UK_VERSION_MINOR,
			};
			long verr = lctx->kbdev->mdev.fops->unlocked_ioctl(
				&lctx->filp, KBASE_IOCTL_VERSION_CHECK, (unsigned long)&vc);
			if (verr < 0)
				return (int)verr;
		}
		if (atomic_read(&kfile->setup_state) == KBASE_FILE_COMPLETE) {
			/* Context was lazily created earlier; validate flags & record explicit set. */
			struct kbase_ioctl_set_flags *sf = (struct kbase_ioctl_set_flags *)arg;
			if (sf->create_flags != (sf->create_flags & BASEP_CONTEXT_CREATE_KERNEL_FLAGS))
				return -EINVAL;
			lctx->explicit_flags_set = true;
			return 0;
		}
	}

	__atomic_add_fetch(&g_lifted_ioctl_delegated_count, 1ULL, __ATOMIC_RELAXED);
	long ret = lctx->kbdev->mdev.fops->unlocked_ioctl(&lctx->filp, cmd, (unsigned long)arg);

	if (nr == _IOC_NR(KBASE_IOCTL_SET_FLAGS)) {
		if (ret == 0)
			lctx->explicit_flags_set = true;
		else if (ret == -EPERM && atomic_read(&kfile->setup_state) == KBASE_FILE_COMPLETE)
			ret = -EINVAL;
	}
	return (int)ret;
}

int kbase_ko_lifted_ensure_kctx(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx)
		return -EBADF;
	struct kbase_file *kfile = lctx_get_kfile(lctx);
	if (!kfile)
		return -EBADF;
	if (atomic_read(&kfile->setup_state) == KBASE_FILE_COMPLETE && kfile->kctx)
		return 0;

	if (atomic_read(&kfile->setup_state) == KBASE_FILE_NEED_VSN) {
		struct kbase_ioctl_version_check vc = {
			.major = BASE_UK_VERSION_MAJOR,
			.minor = BASE_UK_VERSION_MINOR,
		};
		long err = lctx->kbdev->mdev.fops->unlocked_ioctl(
			&lctx->filp, KBASE_IOCTL_VERSION_CHECK, (unsigned long)&vc);
		if (err < 0)
			return (int)err;
	}
	if (atomic_read(&kfile->setup_state) == KBASE_FILE_NEED_CTX) {
		struct kbase_ioctl_set_flags sf = { .create_flags = 0 };
		long err = lctx->kbdev->mdev.fops->unlocked_ioctl(
			&lctx->filp, KBASE_IOCTL_SET_FLAGS, (unsigned long)&sf);
		if (err < 0)
			return (int)err;
	}
	return lctx_get_kctx(lctx) ? 0 : -EPERM;
}

bool kbase_ko_lifted_is_flags_set(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	return lctx ? lctx->explicit_flags_set : false;
}

uint32_t kbase_ko_lifted_get_ctx_id(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	return kctx ? (uint32_t)kctx->id : 0U;
}

int kbase_ko_lifted_register_region(void *lctx_opaque,
				    uint64_t gpu_va,
				    size_t va_pages,
				    void *host_va,
				    uint64_t flags,
				    void *cookie_ptr)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || gpu_va == 0 || va_pages == 0)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx)
		return -EINVAL;

	int slot = -1;
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_REGIONS; i++) {
		if (!lctx->regions[i].active) {
			slot = (int)i;
			break;
		}
	}
	if (slot < 0)
		return -ENOMEM;

	u64 gpu_pfn = gpu_va >> PAGE_SHIFT;
	enum kbase_memory_zone zidx = SAME_VA_ZONE;
	struct kbase_reg_zone *zone = NULL;
	kbase_gpu_vm_lock(kctx);
	for (enum kbase_memory_zone z = 0; z < CONTEXT_ZONE_MAX; z++) {
		struct kbase_reg_zone *cand = &kctx->reg_zone[z];
		if (gpu_pfn >= cand->base_pfn && gpu_pfn + va_pages <= kbase_reg_zone_end_pfn(cand)) {
			zidx = z;
			zone = cand;
			break;
		}
	}
	if (!zone) {
		zidx = SAME_VA_ZONE;
		zone = &kctx->reg_zone[SAME_VA_ZONE];
		if (zone->va_size_pages == 0 || gpu_pfn < zone->base_pfn)
			zone->base_pfn = 0;
		u64 needed_end = gpu_pfn + va_pages + 16ULL;
		if (needed_end > kbase_reg_zone_end_pfn(zone))
			zone->va_size_pages = needed_end - zone->base_pfn;
	}

	struct kbase_va_region *reg =
		kbase_alloc_free_region(zone, gpu_pfn, va_pages);
	if (!reg) {
		kbase_gpu_vm_unlock(kctx);
		return -ENOMEM;
	}

	struct kbase_mem_phy_alloc *alloc =
		(struct kbase_mem_phy_alloc *)kzalloc(sizeof(*alloc), GFP_KERNEL);
	if (!alloc) {
		kmem_cache_free(kctx->kbdev->va_region_slab, reg);
		kbase_gpu_vm_unlock(kctx);
		return -ENOMEM;
	}
	alloc->type = KBASE_MEM_TYPE_NATIVE;
	alloc->nents = va_pages;
	alloc->imported.native.kctx = kctx;

	unsigned long rflags = ((unsigned long)zidx << KBASE_REG_ZONE_SHIFT) |
			       KBASE_REG_CPU_RD | KBASE_REG_CPU_WR |
			       KBASE_REG_GPU_RD | KBASE_REG_GPU_WR;
	(void)flags;
	(void)host_va;
	reg->flags = rflags;
	reg->gpu_alloc = alloc;
	reg->cpu_alloc = alloc;
	reg->user_data = NULL;
	reg->rbtree = &zone->reg_rbtree;

	bool direct_rb = false;
	int err = kbase_add_va_region_rbtree(kctx->kbdev, reg, gpu_va, va_pages, 1);
	if (err != 0) {
		/*
		 * On x86_64 hosts, mmap() returns 47-bit VAs (~0x7f...) above
		 * KBASE_REG_ZONE_EXEC_VA_BASE_64. Insert directly into the
		 * SAME_VA_ZONE RB-tree and extend its end PFN so lifted
		 * kbase_region_tracker_find_region_enclosing_address() finds it.
		 */
		zone = &kctx->reg_zone[SAME_VA_ZONE];
		u64 needed_end = gpu_pfn + va_pages + 16ULL;
		if (needed_end > kbase_reg_zone_end_pfn(zone))
			zone->va_size_pages = needed_end - zone->base_pfn;
		reg->flags = ((unsigned long)SAME_VA_ZONE << KBASE_REG_ZONE_SHIFT) |
			     KBASE_REG_CPU_RD | KBASE_REG_CPU_WR |
			     KBASE_REG_GPU_RD | KBASE_REG_GPU_WR;
		reg->start_pfn = gpu_pfn;
		reg->nr_pages = va_pages;
		err = direct_rb_insert_region(&zone->reg_rbtree, reg);
		direct_rb = (err == 0);
	}
	kbase_gpu_vm_unlock(kctx);
	if (err != 0) {
		kfree(alloc);
		kmem_cache_free(kctx->kbdev->va_region_slab, reg);
		return err;
	}

	lctx->regions[slot].active = true;
	lctx->regions[slot].direct_rb = direct_rb;
	lctx->regions[slot].gpu_va = gpu_va;
	lctx->regions[slot].cookie_ptr = cookie_ptr;
	lctx->regions[slot].reg = reg;
	lctx->regions[slot].alloc = alloc;
	return 0;
}

void kbase_ko_lifted_unregister_region(void *lctx_opaque, uint64_t gpu_va)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx || gpu_va == 0)
		return;

	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_REGIONS; i++) {
		if (lctx->regions[i].active && lctx->regions[i].gpu_va == gpu_va) {
			struct kbase_va_region *reg = lctx->regions[i].reg;
			if (reg) {
				kbase_gpu_vm_lock(kctx);
				reg->user_data = NULL;
				if (lctx->regions[i].direct_rb)
					rb_erase(&reg->rblink, reg->rbtree);
				else
					kbase_remove_va_region(kctx->kbdev, reg);
				kbase_gpu_vm_unlock(kctx);
				if (reg->gpu_alloc) {
					kfree(reg->gpu_alloc);
					reg->gpu_alloc = NULL;
					reg->cpu_alloc = NULL;
				}
				kmem_cache_free(kctx->kbdev->va_region_slab, reg);
			}
			lctx->regions[i].active = false;
			lctx->regions[i].reg = NULL;
			lctx->regions[i].alloc = NULL;
			lctx->regions[i].cookie_ptr = NULL;
			return;
		}
	}
}

void *kbase_ko_lifted_find_region_cookie(void *lctx_opaque, uint64_t gpu_va)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx || gpu_va == 0)
		return NULL;

	kbase_gpu_vm_lock(kctx);
	struct kbase_va_region *reg =
		kbase_region_tracker_find_region_enclosing_address(kctx, gpu_va);
	kbase_gpu_vm_unlock(kctx);
	if (!reg)
		return NULL;

	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_REGIONS; i++) {
		if (lctx->regions[i].active && lctx->regions[i].reg == reg)
			return lctx->regions[i].cookie_ptr;
	}
	return NULL;
}

int kbase_ko_lifted_csf_complete_bind_mmap(void *lctx_opaque,
					   uint64_t mmap_offset,
					   void *(*alloc_user_io)(void *owner_ctx),
					   void *(*create_cs_state)(void *owner_ctx),
					   void **out_user_io_pages)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx)
		return 0;

	uint64_t base_off = (uint64_t)BASEP_MEM_CSF_USER_IO_PAGES_HANDLE;
	uint64_t end_off = base_off + (uint64_t)KBASE_CSF_NUM_USER_IO_PAGES_HANDLE * PAGE_SIZE;
	if (mmap_offset < base_off || mmap_offset >= end_off)
		return 0;

	unsigned long cookie_nr = (unsigned long)((mmap_offset - base_off) >> PAGE_SHIFT);
	mutex_lock(&kctx->csf.lock);
	struct kbase_queue *queue = kctx->csf.user_pages_info[cookie_nr];
	if (!queue) {
		mutex_unlock(&kctx->csf.lock);
		return -EINVAL;
	}

	/* Check if already bound with a sidecar. */
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (lctx->queues[i].active && lctx->queues[i].queue == queue) {
			if (out_user_io_pages)
				*out_user_io_pages = lctx->queues[i].user_io_pages;
			mutex_unlock(&kctx->csf.lock);
			return 1;
		}
	}

	int slot = -1;
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (!lctx->queues[i].active) {
			slot = (int)i;
			break;
		}
	}
	if (slot < 0) {
		mutex_unlock(&kctx->csf.lock);
		return -ENOMEM;
	}

	void *user_io_pages = alloc_user_io ? alloc_user_io(lctx->owner_ctx) : NULL;
	if (!user_io_pages) {
		mutex_unlock(&kctx->csf.lock);
		return -ENOMEM;
	}
	void *cs_state = create_cs_state ? create_cs_state(lctx->owner_ctx) : NULL;

	/* Assign a valid user doorbell number (1 .. num_doorbells-1). */
	int db_nr = lctx->next_doorbell_nr++;
	if (db_nr >= (int)lctx->kbdev->csf.num_doorbells) {
		lctx->next_doorbell_nr = 1;
		db_nr = lctx->next_doorbell_nr++;
	}

	queue->user_io_addr = (u64 *)((uint8_t *)user_io_pages + PAGE_SIZE);
	queue->doorbell_nr = db_nr;
	queue->bind_state = KBASE_CSF_QUEUE_BOUND;
	queue->enabled = true;

	/* Release cookie slot after bind completes, matching upstream mmap_user_io_pages(). */
	kctx->csf.user_pages_info[cookie_nr] = NULL;
	bitmap_set(kctx->csf.cookies, cookie_nr, 1);

	struct kbase_ko_queue_sidecar *sc = &lctx->queues[slot];
	memset(sc, 0, sizeof(*sc));
	sc->active = true;
	sc->queue = queue;
	sc->buffer_gpu_va = queue->base_addr;
	sc->buffer_size = queue->size;
	sc->group_handle = queue->group ? queue->group->handle : 0U;
	sc->csi_index = (queue->csi_index >= 0) ? (uint8_t)queue->csi_index : 0U;
	sc->doorbell_nr = db_nr;
	sc->user_io_pages = user_io_pages;
	sc->cs_state = cs_state;

	mutex_unlock(&kctx->csf.lock);

	if (out_user_io_pages)
		*out_user_io_pages = user_io_pages;
	return 1;
}

bool kbase_ko_lifted_csf_owns_user_io(void *lctx_opaque, void *addr)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !addr)
		return false;
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (lctx->queues[i].active && lctx->queues[i].user_io_pages == addr)
			return true;
	}
	return false;
}

int kbase_ko_lifted_csf_queue_kick(void *lctx_opaque, void *kick_ioctl)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !kick_ioctl)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;

	/* 1. Delegate through unmodified mali_kbase_core_linux.c -> kbase_csf_queue_kick(). */
	int ret = kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_CS_QUEUE_KICK, kick_ioctl);
	if (ret != 0)
		return ret;

	/*
	 * 2. Synchronously drain kbdev->csf.pending_gpuq_kick_queues[] (in place of
	 *    the async kbase_csf_scheduler_kthread) and ring lifted
	 *    kbase_csf_ring_cs_user_doorbell(kbdev, queue) -> csf_emu.
	 */
	struct kbase_device *kbdev = lctx->kbdev;
	bool rang_any = false;
	for (unsigned int prio = 0; prio < KBASE_QUEUE_GROUP_PRIORITY_COUNT; prio++) {
		for (;;) {
			struct kbase_queue *q = NULL;
			spin_lock(&kbdev->csf.pending_gpuq_kick_queues_lock);
			if (!list_empty(&kbdev->csf.pending_gpuq_kick_queues[prio])) {
				q = list_first_entry(&kbdev->csf.pending_gpuq_kick_queues[prio],
						     struct kbase_queue, pending_kick_link);
				list_del_init(&q->pending_kick_link);
			}
			spin_unlock(&kbdev->csf.pending_gpuq_kick_queues_lock);
			if (!q)
				break;

			kbase_csf_ring_cs_user_doorbell(kbdev, q);
			__atomic_add_fetch(&g_lifted_user_doorbell_count, 1ULL, __ATOMIC_SEQ_CST);
			if (atomic_read(&q->pending_kick) > 0)
				atomic_dec(&q->pending_kick);
			rang_any = true;
		}
	}
	atomic_set(&kbdev->csf.pending_gpuq_kicks, false);

	if (lctx->drain_cb)
		lctx->drain_cb(lctx->owner_ctx);
	(void)rang_any;
	return 0;
}

int kbase_ko_lifted_csf_queue_terminate(void *lctx_opaque, void *term_ioctl)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !term_ioctl)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;

	const struct kbase_ioctl_cs_queue_terminate *qt =
		(const struct kbase_ioctl_cs_queue_terminate *)term_ioctl;
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (lctx->queues[i].active &&
		    lctx->queues[i].buffer_gpu_va == qt->buffer_gpu_addr) {
			release_queue_sidecar(lctx, &lctx->queues[i]);
			break;
		}
	}
	return kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_CS_QUEUE_TERMINATE, term_ioctl);
}

int kbase_ko_lifted_csf_group_terminate(void *lctx_opaque, void *term_ioctl)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !term_ioctl)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;

	const struct kbase_ioctl_cs_queue_group_term *gt =
		(const struct kbase_ioctl_cs_queue_group_term *)term_ioctl;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx ||
	    !kctx->csf.queue_groups[gt->group_handle])
		return -EINVAL;

	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (lctx->queues[i].active && lctx->queues[i].group_handle == gt->group_handle)
			release_queue_sidecar(lctx, &lctx->queues[i]);
	}
	return kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, term_ioctl);
}

int kbase_ko_lifted_csf_event_signal(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;

	/*
	 * Hook gpu_model_glb_request_job_irq() so lifted kbase_csf_event_signal() ->
	 * kbase_csf_ring_doorbell(CSF_KERNEL_DOORBELL_NR) invokes drain_cb().
	 */
	g_active_event_lctx = lctx;
	kbase_ko_shim_set_doorbell_hook(lifted_kernel_doorbell_hook);
	int ret = kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_CS_EVENT_SIGNAL, NULL);
	kbase_ko_shim_set_doorbell_hook(NULL);
	g_active_event_lctx = NULL;
	return ret;
}

void kbase_ko_lifted_csf_foreach_bound_queue(void *lctx_opaque,
					     kbase_ko_bound_queue_iter_fn fn,
					     void *user)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !fn)
		return;
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		struct kbase_ko_queue_sidecar *sc = &lctx->queues[i];
		if (!sc->active)
			continue;
		fn(user, i, sc->buffer_gpu_va, sc->buffer_size,
		   sc->group_handle, sc->csi_index,
		   sc->user_io_pages, sc->cs_state,
		   &sc->blocked, &sc->pending_extract, sc->doorbell_nr);
	}
}

uint64_t kbase_ko_lifted_get_user_doorbell_count(void)
{
	return __atomic_load_n(&g_lifted_user_doorbell_count, __ATOMIC_SEQ_CST);
}

uint64_t kbase_ko_lifted_get_ioctl_delegated_count(void)
{
	return __atomic_load_n(&g_lifted_ioctl_delegated_count, __ATOMIC_SEQ_CST);
}

int kbase_ko_lifted_kcpu_validate_enqueue(void *lctx_opaque, const void *enq_ioctl)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	const struct kbase_ioctl_kcpu_queue_enqueue *enq =
		(const struct kbase_ioctl_kcpu_queue_enqueue *)enq_ioctl;
	if (!lctx || !enq)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx || enq->id >= KBASEP_MAX_KCPU_QUEUES)
		return -EINVAL;
	if (!kctx->csf.kcpu_queues.array[enq->id])
		return -EINVAL;
	if (enq->nr_commands > KBASEP_KCPU_QUEUE_SIZE)
		return -EINVAL;
	if (enq->nr_commands > 0 && enq->addr == 0)
		return -EINVAL;
	return 0;
}

int kbase_ko_lifted_cpu_queue_dump(void *lctx_opaque, uint64_t buffer, uint64_t size,
				   char *formatted_out, size_t formatted_cap)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx)
		return -EINVAL;
	if (size > (1ULL << 20))
		return -EINVAL;
	if (size > 0 && buffer == 0)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx)
		return -EINVAL;

	if (kctx->csf.cpu_queue.buffer) {
		kfree(kctx->csf.cpu_queue.buffer);
		kctx->csf.cpu_queue.buffer = NULL;
		kctx->csf.cpu_queue.buffer_size = 0;
	}
	int rc = 0;
	if (size > 0) {
		atomic_set(&kctx->csf.cpu_queue.dump_req_status,
			   BASE_CSF_CPU_QUEUE_DUMP_PENDING);
		init_completion(&kctx->csf.cpu_queue.dump_cmp);
		rc = kbase_csf_cpu_queue_dump_buffer(kctx, buffer, (size_t)size);
		if (rc != 0)
			return rc;
	}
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
			if (kctx->csf.cpu_queue.buffer) {
				kbasep_print(pr, "CPU_QUEUE_DUMP[%zu]: %.*s\n",
					     kctx->csf.cpu_queue.buffer_size,
					     (int)kctx->csf.cpu_queue.buffer_size,
					     kctx->csf.cpu_queue.buffer);
			} else {
				kbasep_print(pr, "CPU_QUEUE_DUMP[0]: <empty>\n");
			}
			kbasep_printer_term(pr);
		}
	}
	return 0;
}
