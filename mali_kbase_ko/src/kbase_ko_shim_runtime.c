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
#include <linux/firmware.h>
#include <mali_kbase_csf_firmware.h>
#include <csf/mali_kbase_csf_tl_reader.h>
void *ukshim_phys_alloc_pages(size_t nr_pages, uint64_t *out_gpa);
void ukshim_phys_free_pages(void *va, size_t nr_pages);

#include <sys/eventfd.h>
#include <linux/sync_file.h>
#include <sys/stat.h>
#include <signal.h>
#include <ucontext.h>
#include <execinfo.h>
#include <sys/syscall.h>

static uint64_t g_kbase_doorbell_count = 0;

/* alloc_pages / __free_pages are provided by kbase_ko_gpuprops_backend.c with g_tracked_pages[] registration. */

void kbase_ko_sync_file_notify_close(int fd);

int anon_inode_getfd(const char *name, const struct file_operations *fops,
		     void *priv, int flags)
{
	(void)name;
	(void)fops;
	(void)priv;
	int efd_flags = EFD_NONBLOCK;
	if (flags & O_CLOEXEC)
		efd_flags |= EFD_CLOEXEC;
	int fd = eventfd(0, efd_flags);
	if (fd >= 0)
		kbase_ko_sync_file_notify_close(fd);
	return fd;
}

struct kbase_ko_sync_file_slot {
	int active;
	int fd;
	dev_t st_dev;
	ino_t st_ino;
	struct sync_file *sf;
	char name[32];
	uint32_t num_fences;
	uint32_t fences_cap;
	struct dma_fence **fences;
};
static pthread_mutex_t g_kbase_sync_file_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_kbase_fence_cb_lock = PTHREAD_MUTEX_INITIALIZER;
static struct kbase_ko_sync_file_slot *g_kbase_sync_files = NULL;
static size_t g_kbase_sync_file_cap = 0;

static void kbase_ko_fence_ensure_cb_list_locked(struct dma_fence *f)
{
	if (f && (!f->cb_list.next || !f->cb_list.prev))
		INIT_LIST_HEAD(&f->cb_list);
}

int kbase_ko_dma_fence_add_callback(struct dma_fence *f, struct dma_fence_cb *cb,
				    void (*func)(struct dma_fence *, struct dma_fence_cb *))
{
	if (!f || !cb || !func)
		return -EINVAL;
	pthread_mutex_lock(&g_kbase_fence_cb_lock);
	if (f->status != 0) {
		pthread_mutex_unlock(&g_kbase_fence_cb_lock);
		return -ENOENT;
	}
	kbase_ko_fence_ensure_cb_list_locked(f);
	cb->func = func;
	INIT_LIST_HEAD(&cb->node);
	list_add_tail(&cb->node, &f->cb_list);
	pthread_mutex_unlock(&g_kbase_fence_cb_lock);
	return 0;
}

bool kbase_ko_dma_fence_remove_callback(struct dma_fence *f, struct dma_fence_cb *cb)
{
	if (!f || !cb)
		return false;
	bool removed = false;
	pthread_mutex_lock(&g_kbase_fence_cb_lock);
	kbase_ko_fence_ensure_cb_list_locked(f);
	struct dma_fence_cb *cur, *tmp;
	list_for_each_entry_safe(cur, tmp, &f->cb_list, node) {
		if (cur == cb) {
			list_del_init(&cur->node);
			removed = true;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_fence_cb_lock);
	return removed;
}

static void kbase_ko_sync_slot_clear_locked(struct kbase_ko_sync_file_slot *slot)
{
	if (!slot || !slot->active)
		return;
	for (uint32_t j = 0; j < slot->num_fences; j++) {
		if (slot->fences && slot->fences[j])
			dma_fence_put(slot->fences[j]);
	}
	free(slot->fences);
	slot->fences = NULL;
	slot->fences_cap = 0;
	slot->num_fences = 0;
	if (slot->sf) {
		if (slot->sf->fence)
			dma_fence_put(slot->sf->fence);
		free(slot->sf->file);
		free(slot->sf);
	}
	memset(slot, 0, sizeof(*slot));
}

static bool kbase_ko_sync_slot_set_fences_locked(struct kbase_ko_sync_file_slot *slot,
						 struct dma_fence *const *list,
						 uint32_t count)
{
	if (count == 0) {
		slot->num_fences = 0;
		return true;
	}
	struct dma_fence **arr = (struct dma_fence **)calloc(count, sizeof(*arr));
	if (!arr)
		return false;
	for (uint32_t j = 0; j < count; j++)
		arr[j] = list[j] ? dma_fence_get(list[j]) : NULL;
	free(slot->fences);
	slot->fences = arr;
	slot->fences_cap = count;
	slot->num_fences = count;
	return true;
}

static int kbase_ko_sync_slot_all_signaled_locked(const struct kbase_ko_sync_file_slot *slot)
{
	if (!slot || !slot->active)
		return 0;
	if (slot->num_fences > 0) {
		for (uint32_t j = 0; j < slot->num_fences; j++) {
			if (!slot->fences[j] || slot->fences[j]->status == 0)
				return 0;
		}
		return 1;
	}
	return (slot->sf && slot->sf->fence && slot->sf->fence->status != 0) ? 1 : 0;
}

static int kbase_ko_sync_slot_find_locked(int fd)
{
	for (size_t i = 0; i < g_kbase_sync_file_cap; i++) {
		if (g_kbase_sync_files[i].active && g_kbase_sync_files[i].fd == fd)
			return (int)i;
	}
	return -1;
}

static int kbase_ko_sync_slot_alloc_locked(int fd)
{
	int slot = -1;
	for (size_t i = 0; i < g_kbase_sync_file_cap; i++) {
		if (g_kbase_sync_files[i].active && g_kbase_sync_files[i].fd == fd) {
			slot = (int)i;
			break;
		}
		if (slot < 0 && !g_kbase_sync_files[i].active)
			slot = (int)i;
	}
	if (slot < 0) {
		for (size_t i = 0; i < g_kbase_sync_file_cap; i++) {
			struct stat st;
			if (fstat(g_kbase_sync_files[i].fd, &st) != 0) {
				slot = (int)i;
				break;
			}
		}
	}
	if (slot < 0) {
		size_t new_cap = g_kbase_sync_file_cap ? g_kbase_sync_file_cap * 2 : 64;
		struct kbase_ko_sync_file_slot *grown = (struct kbase_ko_sync_file_slot *)realloc(
			g_kbase_sync_files, new_cap * sizeof(*grown));
		if (!grown)
			return -1;
		memset(grown + g_kbase_sync_file_cap, 0,
		       (new_cap - g_kbase_sync_file_cap) * sizeof(*grown));
		slot = (int)g_kbase_sync_file_cap;
		g_kbase_sync_files = grown;
		g_kbase_sync_file_cap = new_cap;
	}
	if (slot >= 0 && g_kbase_sync_files[slot].active)
		kbase_ko_sync_slot_clear_locked(&g_kbase_sync_files[slot]);
	return slot;
}

struct sync_file *kbase_ko_sync_file_create(struct dma_fence *f)
{
	if (!f)
		return NULL;
	struct sync_file *sf = (struct sync_file *)calloc(1, sizeof(*sf));
	struct file *filp = (struct file *)calloc(1, sizeof(*filp));
	if (!sf || !filp) {
		free(sf);
		free(filp);
		return NULL;
	}
	sf->fence = dma_fence_get(f);
	sf->file = filp;
	filp->private_data = sf;
	return sf;
}

int kbase_ko_get_unused_fd_flags(unsigned int flags)
{
	int efd_flags = EFD_NONBLOCK;
	if (flags & O_CLOEXEC)
		efd_flags |= EFD_CLOEXEC;
	int fd = eventfd(0, efd_flags);
	if (fd < 0)
		return -errno;
	return fd;
}

void kbase_ko_fd_install(unsigned int fd, struct file *f)
{
	if (!f || !f->private_data)
		return;
	struct sync_file *sf = (struct sync_file *)f->private_data;
	int already_signaled = 0;

	/*
	 * Check fence signaled state strictly under g_kbase_sync_file_lock AFTER
	 * registering the slot. Checking sf->fence->status before locking creates
	 * a TOCTOU lost-wakeup race with kbase_ko_dma_fence_signal() on the async
	 * CSF/KCPU worker: the worker can signal the fence and scan the table
	 * before fd is registered, leaving eventfd unreadably stuck at 0.
	 */
	pthread_mutex_lock(&g_kbase_sync_file_lock);
	int slot = kbase_ko_sync_slot_alloc_locked((int)fd);
	if (slot >= 0) {
		struct stat fd_st;
		g_kbase_sync_files[slot].active = 1;
		g_kbase_sync_files[slot].fd = (int)fd;
		if (fstat((int)fd, &fd_st) == 0) {
			g_kbase_sync_files[slot].st_dev = fd_st.st_dev;
			g_kbase_sync_files[slot].st_ino = fd_st.st_ino;
		}
		g_kbase_sync_files[slot].sf = sf;
		snprintf(g_kbase_sync_files[slot].name, sizeof(g_kbase_sync_files[slot].name),
			 "mali_kbase_fence");
		if (sf->fence)
			(void)kbase_ko_sync_slot_set_fences_locked(&g_kbase_sync_files[slot],
								   &sf->fence, 1);
		already_signaled = kbase_ko_sync_slot_all_signaled_locked(&g_kbase_sync_files[slot]);
	} else {
		already_signaled = (sf->fence && __atomic_load_n(&sf->fence->status, __ATOMIC_ACQUIRE) != 0);
	}
	pthread_mutex_unlock(&g_kbase_sync_file_lock);

	if (already_signaled) {
		uint64_t one = 1ULL;
		ssize_t r = write((int)fd, &one, sizeof(one));
		(void)r;
	}
}

void kbase_ko_put_unused_fd(unsigned int fd)
{
	close((int)fd);
}

void kbase_ko_sync_file_notify_close(int fd)
{
	if (fd < 0)
		return;
	pthread_mutex_lock(&g_kbase_sync_file_lock);
	int idx = kbase_ko_sync_slot_find_locked(fd);
	if (idx >= 0)
		kbase_ko_sync_slot_clear_locked(&g_kbase_sync_files[idx]);
	pthread_mutex_unlock(&g_kbase_sync_file_lock);
}

void kbase_ko_sync_file_notify_dup(int oldfd, int newfd)
{
	if (oldfd < 0 || newfd < 0 || oldfd == newfd)
		return;
	pthread_mutex_lock(&g_kbase_sync_file_lock);
	int src = kbase_ko_sync_slot_find_locked(oldfd);
	if (src < 0 || !g_kbase_sync_files[src].sf || !g_kbase_sync_files[src].sf->fence) {
		pthread_mutex_unlock(&g_kbase_sync_file_lock);
		return;
	}
	struct sync_file *dup_sf = kbase_ko_sync_file_create(g_kbase_sync_files[src].sf->fence);
	if (!dup_sf) {
		pthread_mutex_unlock(&g_kbase_sync_file_lock);
		return;
	}
	int dst = kbase_ko_sync_slot_alloc_locked(newfd);
	if (dst < 0) {
		dma_fence_put(dup_sf->fence);
		free(dup_sf->file);
		free(dup_sf);
		pthread_mutex_unlock(&g_kbase_sync_file_lock);
		return;
	}
	struct stat dup_st;
	g_kbase_sync_files[dst].active = 1;
	g_kbase_sync_files[dst].fd = newfd;
	if (fstat(newfd, &dup_st) == 0) {
		g_kbase_sync_files[dst].st_dev = dup_st.st_dev;
		g_kbase_sync_files[dst].st_ino = dup_st.st_ino;
	}
	g_kbase_sync_files[dst].sf = dup_sf;
	memcpy(g_kbase_sync_files[dst].name, g_kbase_sync_files[src].name,
	       sizeof(g_kbase_sync_files[dst].name));
	(void)kbase_ko_sync_slot_set_fences_locked(&g_kbase_sync_files[dst],
						   g_kbase_sync_files[src].fences,
						   g_kbase_sync_files[src].num_fences);
	pthread_mutex_unlock(&g_kbase_sync_file_lock);
}

static void kbase_ko_dma_fence_fire_callbacks(struct dma_fence *f)
{
	if (!f)
		return;
	struct list_head local_cbs;
	INIT_LIST_HEAD(&local_cbs);

	pthread_mutex_lock(&g_kbase_fence_cb_lock);
	if (f->status == 0)
		f->status = 1;
	kbase_ko_fence_ensure_cb_list_locked(f);
	while (!list_empty(&f->cb_list)) {
		struct list_head *n = f->cb_list.next;
		list_del_init(n);
		list_add_tail(n, &local_cbs);
	}
	pthread_mutex_unlock(&g_kbase_fence_cb_lock);

	struct dma_fence_cb *cb, *tmp;
	list_for_each_entry_safe(cb, tmp, &local_cbs, node) {
		list_del_init(&cb->node);
		if (cb->func)
			cb->func(f, cb);
	}
}

int kbase_ko_dma_fence_signal(struct dma_fence *f)
{
	if (!f)
		return -EINVAL;
	kbase_ko_dma_fence_fire_callbacks(f);

	struct dma_fence **composites = NULL;
	size_t comp_count = 0;
	size_t comp_cap = 0;

	pthread_mutex_lock(&g_kbase_sync_file_lock);
	for (size_t i = 0; i < g_kbase_sync_file_cap; i++) {
		struct kbase_ko_sync_file_slot *slot = &g_kbase_sync_files[i];
		if (!slot->active || !slot->sf)
			continue;
		int matches = (slot->sf->fence == f);
		if (!matches) {
			for (uint32_t j = 0; j < slot->num_fences; j++) {
				if (slot->fences[j] == f) {
					matches = 1;
					break;
				}
			}
		}
		if (matches && kbase_ko_sync_slot_all_signaled_locked(slot)) {
			if (slot->sf->fence && slot->sf->fence != f && slot->sf->fence->status == 0) {
				if (comp_count == comp_cap) {
					size_t nc = comp_cap ? comp_cap * 2 : 8;
					struct dma_fence **g = (struct dma_fence **)realloc(
						composites, nc * sizeof(*g));
					if (g) {
						composites = g;
						comp_cap = nc;
					}
				}
				if (comp_count < comp_cap)
					composites[comp_count++] = dma_fence_get(slot->sf->fence);
			}
			uint64_t one = 1ULL;
			ssize_t r = write(slot->fd, &one, sizeof(one));
			(void)r;
		}
	}
	pthread_mutex_unlock(&g_kbase_sync_file_lock);

	for (size_t i = 0; i < comp_count; i++) {
		kbase_ko_dma_fence_fire_callbacks(composites[i]);
		dma_fence_put(composites[i]);
	}
	free(composites);
	return 0;
}

struct dma_fence *kbase_ko_sync_file_get_fence(int fd)
{
	if (fd < 0)
		return NULL;
	struct stat st;
	if (fstat(fd, &st) != 0)
		return NULL;

	pthread_mutex_lock(&g_kbase_sync_file_lock);
	int idx = kbase_ko_sync_slot_find_locked(fd);
	if (idx >= 0 && g_kbase_sync_files[idx].sf && g_kbase_sync_files[idx].sf->fence) {
		if (g_kbase_sync_files[idx].st_ino != 0 &&
		    (st.st_dev != g_kbase_sync_files[idx].st_dev ||
		     st.st_ino != g_kbase_sync_files[idx].st_ino)) {
			kbase_ko_sync_slot_clear_locked(&g_kbase_sync_files[idx]);
			pthread_mutex_unlock(&g_kbase_sync_file_lock);
			return NULL;
		}
		struct dma_fence *f = dma_fence_get(g_kbase_sync_files[idx].sf->fence);
		pthread_mutex_unlock(&g_kbase_sync_file_lock);
		return f;
	}
	pthread_mutex_unlock(&g_kbase_sync_file_lock);
	return NULL;
}

int kbase_ko_sync_file_ioctl(int fd, unsigned long request, void *arg)
{
	if (fd < 0)
		return -ENOTTY;

	if (request == SYNC_IOC_FILE_INFO) {
		struct sync_file_info *info = (struct sync_file_info *)arg;
		if (!info)
			return -EFAULT;
		pthread_mutex_lock(&g_kbase_sync_file_lock);
		int idx = kbase_ko_sync_slot_find_locked(fd);
		if (idx < 0) {
			pthread_mutex_unlock(&g_kbase_sync_file_lock);
			return -ENOTTY;
		}
		struct kbase_ko_sync_file_slot *slot = &g_kbase_sync_files[idx];
		memset(info->name, 0, sizeof(info->name));
		strncpy(info->name, slot->name, sizeof(info->name) - 1);
		info->flags = 0;
		info->status = kbase_ko_sync_slot_all_signaled_locked(slot) ? 1 : 0;
		uint32_t total = slot->num_fences;
		if (info->num_fences == 0) {
			info->num_fences = total;
			pthread_mutex_unlock(&g_kbase_sync_file_lock);
			return 0;
		}
		if (!info->sync_fence_info) {
			pthread_mutex_unlock(&g_kbase_sync_file_lock);
			return -EFAULT;
		}
		struct sync_fence_info *out =
			(struct sync_fence_info *)(uintptr_t)info->sync_fence_info;
		uint32_t to_copy = (info->num_fences < total) ? info->num_fences : total;
		for (uint32_t j = 0; j < to_copy; j++) {
			memset(&out[j], 0, sizeof(out[j]));
			snprintf(out[j].obj_name, sizeof(out[j].obj_name), "%s", slot->name);
			snprintf(out[j].driver_name, sizeof(out[j].driver_name), "mali_kbase");
			out[j].status = (slot->fences[j] && slot->fences[j]->status != 0) ? 1 : 0;
			out[j].flags = 0;
			out[j].timestamp_ns = 0;
		}
		info->num_fences = to_copy;
		pthread_mutex_unlock(&g_kbase_sync_file_lock);
		return 0;
	}

	if (request == SYNC_IOC_MERGE) {
		struct sync_merge_data *merge = (struct sync_merge_data *)arg;
		if (!merge)
			return -EFAULT;
		pthread_mutex_lock(&g_kbase_sync_file_lock);
		int idx1 = kbase_ko_sync_slot_find_locked(fd);
		if (idx1 < 0) {
			pthread_mutex_unlock(&g_kbase_sync_file_lock);
			return -ENOTTY;
		}
		int idx2 = kbase_ko_sync_slot_find_locked(merge->fd2);
		if (idx2 < 0) {
			pthread_mutex_unlock(&g_kbase_sync_file_lock);
			return -EINVAL;
		}

		uint32_t max_merged = g_kbase_sync_files[idx1].num_fences +
				      g_kbase_sync_files[idx2].num_fences;
		struct dma_fence **merged_list = max_merged
			? (struct dma_fence **)calloc(max_merged, sizeof(*merged_list))
			: NULL;
		if (max_merged && !merged_list) {
			pthread_mutex_unlock(&g_kbase_sync_file_lock);
			return -ENOMEM;
		}
		uint32_t merged_count = 0;
		const int src_indices[2] = { idx1, idx2 };
		for (int s = 0; s < 2; s++) {
			struct kbase_ko_sync_file_slot *src = &g_kbase_sync_files[src_indices[s]];
			for (uint32_t j = 0; j < src->num_fences; j++) {
				struct dma_fence *cand = src->fences[j];
				if (!cand)
					continue;
				int dup = 0;
				for (uint32_t k = 0; k < merged_count; k++) {
					if (merged_list[k] == cand) {
						dup = 1;
						break;
					}
				}
				if (!dup)
					merged_list[merged_count++] = cand;
			}
		}

		struct dma_fence *composite = (struct dma_fence *)calloc(1, sizeof(*composite));
		if (!composite) {
			free(merged_list);
			pthread_mutex_unlock(&g_kbase_sync_file_lock);
			return -ENOMEM;
		}
		atomic_set(&composite->refcount, 1);
		INIT_LIST_HEAD(&composite->cb_list);
		int all_sig = 1;
		for (uint32_t k = 0; k < merged_count; k++) {
			if (merged_list[k]->status == 0)
				all_sig = 0;
		}
		composite->status = all_sig ? 1 : 0;

		struct sync_file *sf = kbase_ko_sync_file_create(composite);
		dma_fence_put(composite);
		if (!sf) {
			free(merged_list);
			pthread_mutex_unlock(&g_kbase_sync_file_lock);
			return -ENOMEM;
		}
		int new_fd = kbase_ko_get_unused_fd_flags(O_CLOEXEC);
		if (new_fd < 0) {
			free(merged_list);
			dma_fence_put(sf->fence);
			free(sf->file);
			free(sf);
			pthread_mutex_unlock(&g_kbase_sync_file_lock);
			return new_fd;
		}
		int dst = kbase_ko_sync_slot_alloc_locked(new_fd);
		if (dst < 0) {
			free(merged_list);
			close(new_fd);
			dma_fence_put(sf->fence);
			free(sf->file);
			free(sf);
			pthread_mutex_unlock(&g_kbase_sync_file_lock);
			return -ENOMEM;
		}
		struct stat mst;
		g_kbase_sync_files[dst].active = 1;
		g_kbase_sync_files[dst].fd = new_fd;
		if (fstat(new_fd, &mst) == 0) {
			g_kbase_sync_files[dst].st_dev = mst.st_dev;
			g_kbase_sync_files[dst].st_ino = mst.st_ino;
		}
		g_kbase_sync_files[dst].sf = sf;
		memset(g_kbase_sync_files[dst].name, 0, sizeof(g_kbase_sync_files[dst].name));
		snprintf(g_kbase_sync_files[dst].name, sizeof(g_kbase_sync_files[dst].name),
			 "%.31s", merge->name[0] ? merge->name : "mali_merged");
		(void)kbase_ko_sync_slot_set_fences_locked(&g_kbase_sync_files[dst],
							   merged_list, merged_count);
		free(merged_list);
		pthread_mutex_unlock(&g_kbase_sync_file_lock);

		if (all_sig) {
			uint64_t one = 1ULL;
			ssize_t r = write(new_fd, &one, sizeof(one));
			(void)r;
		}
		merge->fence = new_fd;
		return 0;
	}

	return -ENOTTY;
}

/* kbase_mmu_get_as_setup() is provided by unmodified mmu/backend/mali_kbase_mmu_csf.c */

/* kbase_mmu_hw_configure() is provided by lifted mmu/mali_kbase_mmu_hw_direct.c */

/* kbase_csf_ring_doorbell() is provided by lifted csf/mali_kbase_csf_firmware_no_mali.c */
static __thread void (*g_kbase_doorbell_hook)(void *model) = NULL;
static void (*g_kbase_user_doorbell_hook)(void *kbdev, int doorbell_nr);
static uint64_t g_kbase_user_doorbell_mmio_count = 0;

void kbase_ko_register_user_doorbell_hook(void (*fn)(void *kbdev, int doorbell_nr))
{
	g_kbase_user_doorbell_hook = fn;
}

uint64_t kbase_ko_get_user_doorbell_mmio_count(void)
{
	return __atomic_load_n(&g_kbase_user_doorbell_mmio_count, __ATOMIC_SEQ_CST);
}

void kbase_ko_shim_set_doorbell_hook(void (*fn)(void *model))
{
	g_kbase_doorbell_hook = fn;
}

void gpu_model_glb_request_job_irq(void *model)
{
	__atomic_add_fetch(&g_kbase_doorbell_count, 1ULL, __ATOMIC_SEQ_CST);
#ifdef MALI_KBASE_VARIANT_VX504X08X
	if (model) {
		struct kbase_device *kbdev = (struct kbase_device *)model;
		if (kbdev->csf.global_iface.input && kbdev->csf.global_iface.output) {
			u32 req = *(volatile u32 *)((u8 *)kbdev->csf.global_iface.input + 0x0000);
			*(volatile u32 *)((u8 *)kbdev->csf.global_iface.output + 0x0000) = req;
		}
	}
#endif
	if (g_kbase_doorbell_hook)
		g_kbase_doorbell_hook(model);
	else if (g_kbase_user_doorbell_hook)
		g_kbase_user_doorbell_hook(model, 0);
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
#define KBASE_KO_MAX_MMIO_WINDOWS 8
struct kbase_ko_mmio_win {
	u8 *base;
	size_t size;
	struct kbase_device *kbdev;
};
static struct kbase_ko_mmio_win g_kbase_mmio_wins[KBASE_KO_MAX_MMIO_WINDOWS];
static u8 *g_kbase_mmio_base = NULL;
static size_t g_kbase_mmio_size = 0;
static struct kbase_device *g_kbase_active_kbdev = NULL;

void kbase_ko_register_mmio_window(void *base, size_t size)
{
	if (!base || size == 0) {
		/* Unregister the most recently registered active window if cleared. */
		for (int i = KBASE_KO_MAX_MMIO_WINDOWS - 1; i >= 0; i--) {
			if (g_kbase_mmio_wins[i].base == g_kbase_mmio_base) {
				g_kbase_mmio_wins[i].base = NULL;
				g_kbase_mmio_wins[i].size = 0;
				g_kbase_mmio_wins[i].kbdev = NULL;
				break;
			}
		}
		g_kbase_mmio_base = NULL;
		g_kbase_mmio_size = 0;
		for (int i = KBASE_KO_MAX_MMIO_WINDOWS - 1; i >= 0; i--) {
			if (g_kbase_mmio_wins[i].base) {
				g_kbase_mmio_base = g_kbase_mmio_wins[i].base;
				g_kbase_mmio_size = g_kbase_mmio_wins[i].size;
				break;
			}
		}
		return;
	}
	for (int i = 0; i < KBASE_KO_MAX_MMIO_WINDOWS; i++) {
		if (!g_kbase_mmio_wins[i].base || g_kbase_mmio_wins[i].base == (u8 *)base) {
			g_kbase_mmio_wins[i].base = (u8 *)base;
			g_kbase_mmio_wins[i].size = size;
			break;
		}
	}
	g_kbase_mmio_base = (u8 *)base;
	g_kbase_mmio_size = size;
}

void kbase_ko_register_active_kbdev(struct kbase_device *kbdev)
{
	if (!kbdev) {
		for (int i = KBASE_KO_MAX_MMIO_WINDOWS - 1; i >= 0; i--) {
			if (g_kbase_mmio_wins[i].kbdev == g_kbase_active_kbdev)
				g_kbase_mmio_wins[i].kbdev = NULL;
		}
		g_kbase_active_kbdev = NULL;
		for (int i = KBASE_KO_MAX_MMIO_WINDOWS - 1; i >= 0; i--) {
			if (g_kbase_mmio_wins[i].kbdev) {
				g_kbase_active_kbdev = g_kbase_mmio_wins[i].kbdev;
				break;
			}
		}
		return;
	}
	for (int i = 0; i < KBASE_KO_MAX_MMIO_WINDOWS; i++) {
		if (g_kbase_mmio_wins[i].base == (u8 *)kbdev->reg) {
			g_kbase_mmio_wins[i].kbdev = kbdev;
			break;
		}
	}
	g_kbase_active_kbdev = kbdev;
}

static bool kbase_ko_mmio_lookup(const volatile void __iomem *addr, u32 *out_off,
				 struct kbase_device **out_kbdev)
{
	if (!addr)
		return false;
	uintptr_t p = (uintptr_t)addr;
	for (int i = KBASE_KO_MAX_MMIO_WINDOWS - 1; i >= 0; i--) {
		if (!g_kbase_mmio_wins[i].base)
			continue;
		uintptr_t b = (uintptr_t)g_kbase_mmio_wins[i].base;
		if (p >= b && (p - b) < g_kbase_mmio_wins[i].size) {
			*out_off = (u32)(p - b);
			if (out_kbdev)
				*out_kbdev = g_kbase_mmio_wins[i].kbdev ? g_kbase_mmio_wins[i].kbdev
									: g_kbase_active_kbdev;
			return true;
		}
	}
	return false;
}

static bool kbase_ko_mmio_offset(const volatile void __iomem *addr, u32 *out_off)
{
	return kbase_ko_mmio_lookup(addr, out_off, NULL);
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


#define KBASE_VMCU_GLB_INPUT_OFF   0x2000U
#define KBASE_VMCU_GLB_OUTPUT_OFF  0x2100U
#define KBASE_VMCU_CSG_CTRL_OFF    0x1000U
#define KBASE_VMCU_CSG_STRIDE      0x0100U
#define KBASE_VMCU_CSG_COUNT       4U
#define KBASE_VMCU_CSG_IO_BASE     0x3000U
#define KBASE_VMCU_CS_CTRL_OFF     0x0040U
#define KBASE_VMCU_CS_STRIDE       0x0010U
#define KBASE_VMCU_CS_PER_CSG      8U
#define KBASE_VMCU_CS_IO_BASE      0x4000U

static void vmcu_write32(u8 *base, size_t max_bytes, u32 off, u32 val)
{
	if (base && (size_t)off + 4U <= max_bytes)
		memcpy(base + off, &val, sizeof(val));
}

static u32 vmcu_read32(const u8 *base, size_t max_bytes, u32 off)
{
	u32 val = 0;
	if (base && (size_t)off + 4U <= max_bytes)
		memcpy(&val, base + off, sizeof(val));
	return val;
}

static void kbase_ko_vmcu_init_shared_iface(struct kbase_device *kbdev)
{
	if (!kbdev || !kbdev->csf.shared_interface)
		return;
	struct kbase_csf_firmware_interface *iface =
		(struct kbase_csf_firmware_interface *)kbdev->csf.shared_interface;
	if (!iface->kernel_map || iface->num_pages == 0U)
		return;
	u8 *map = (u8 *)iface->kernel_map;
	size_t bytes = (size_t)iface->num_pages * PAGE_SIZE;
	u32 va_base = iface->virtual;

	/* Global capabilities (GLB_VERSION 1.1.0, 4 CSGs x 8 CSs) */
	vmcu_write32(map, bytes, 0x00U, kbase_csf_interface_version(1, 1, 0));
	vmcu_write32(map, bytes, 0x04U, 0U);
	vmcu_write32(map, bytes, 0x08U, va_base + KBASE_VMCU_GLB_INPUT_OFF);
	vmcu_write32(map, bytes, 0x0CU, va_base + KBASE_VMCU_GLB_OUTPUT_OFF);
	vmcu_write32(map, bytes, 0x10U, KBASE_VMCU_CSG_COUNT);
	vmcu_write32(map, bytes, 0x14U, KBASE_VMCU_CSG_STRIDE);
	vmcu_write32(map, bytes, 0x18U, 0x1000U);
	vmcu_write32(map, bytes, 0x1CU, 0U);
	vmcu_write32(map, bytes, 0x20U, 0U);

	/* Reset GLB_OUTPUT ACK state */
	vmcu_write32(map, bytes, KBASE_VMCU_GLB_OUTPUT_OFF + 0x00U, 0U);
	vmcu_write32(map, bytes, KBASE_VMCU_GLB_OUTPUT_OFF + 0x08U, 0U);
	vmcu_write32(map, bytes, KBASE_VMCU_GLB_OUTPUT_OFF + 0x10U, 0U);

	for (u32 g = 0; g < KBASE_VMCU_CSG_COUNT; g++) {
		u32 csg_ctrl = KBASE_VMCU_CSG_CTRL_OFF + g * KBASE_VMCU_CSG_STRIDE;
		u32 csg_in   = KBASE_VMCU_CSG_IO_BASE + g * 0x200U;
		u32 csg_out  = csg_in + 0x100U;
		vmcu_write32(map, bytes, csg_ctrl + 0x00U, 0U);
		vmcu_write32(map, bytes, csg_ctrl + 0x04U, va_base + csg_in);
		vmcu_write32(map, bytes, csg_ctrl + 0x08U, va_base + csg_out);
		vmcu_write32(map, bytes, csg_ctrl + 0x0CU, PAGE_SIZE);
		vmcu_write32(map, bytes, csg_ctrl + 0x10U, PAGE_SIZE);
		vmcu_write32(map, bytes, csg_ctrl + 0x14U, KBASE_VMCU_CS_PER_CSG);
		vmcu_write32(map, bytes, csg_ctrl + 0x18U, KBASE_VMCU_CS_STRIDE);

		for (u32 s = 0; s < KBASE_VMCU_CS_PER_CSG; s++) {
			u32 cs_ctrl = csg_ctrl + KBASE_VMCU_CS_CTRL_OFF + s * KBASE_VMCU_CS_STRIDE;
			u32 cs_in   = KBASE_VMCU_CS_IO_BASE + (g * KBASE_VMCU_CS_PER_CSG + s) * 0x200U;
			u32 cs_out  = cs_in + 0x100U;
			u32 cs_feat = 96U | (8U << 8) | (1U << 16) | (1U << 17) | (1U << 18);
			vmcu_write32(map, bytes, cs_ctrl + 0x00U, cs_feat);
			vmcu_write32(map, bytes, cs_ctrl + 0x04U, va_base + cs_in);
			vmcu_write32(map, bytes, cs_ctrl + 0x08U, va_base + cs_out);
		}
	}
}

static bool g_kbase_vmcu_ack_suppress = false;

void kbase_ko_vmcu_set_ack_suppress(bool suppress)
{
	g_kbase_vmcu_ack_suppress = suppress;
}

static void kbase_ko_vmcu_handle_doorbell0(struct kbase_device *kbdev)
{
	if (!kbdev || !kbdev->csf.shared_interface)
		return;
	if (g_kbase_vmcu_ack_suppress)
		return;
	struct kbase_csf_firmware_interface *iface =
		(struct kbase_csf_firmware_interface *)kbdev->csf.shared_interface;
	if (!iface->kernel_map || iface->num_pages == 0U)
		return;
	u8 *map = (u8 *)iface->kernel_map;
	size_t bytes = (size_t)iface->num_pages * PAGE_SIZE;

	u32 glb_req = vmcu_read32(map, bytes, KBASE_VMCU_GLB_INPUT_OFF + 0x00U);
	u32 glb_db  = vmcu_read32(map, bytes, KBASE_VMCU_GLB_INPUT_OFF + 0x08U);
	vmcu_write32(map, bytes, KBASE_VMCU_GLB_OUTPUT_OFF + 0x00U, glb_req);
	vmcu_write32(map, bytes, KBASE_VMCU_GLB_OUTPUT_OFF + 0x08U, glb_db);

	u32 glb_state = glb_req & 0x7U;
	if (glb_state == 1U /* HALT */)
		mmio_write32_raw(0x704U, 2U /* MCU_STATUS_HALT */);
	else if (glb_state == 2U /* SLEEP */)
		mmio_write32_raw(0x704U, 3U /* MCU_STATUS_SLEEP */);

	for (u32 g = 0; g < KBASE_VMCU_CSG_COUNT; g++) {
		u32 csg_in  = KBASE_VMCU_CSG_IO_BASE + g * 0x200U;
		u32 csg_out = csg_in + 0x100U;
		u32 csg_req = vmcu_read32(map, bytes, csg_in + 0x00U);
		u32 csg_db  = vmcu_read32(map, bytes, csg_in + 0x08U);
		vmcu_write32(map, bytes, csg_out + 0x00U, csg_req);
		vmcu_write32(map, bytes, csg_out + 0x08U, csg_db);
		for (u32 s = 0; s < KBASE_VMCU_CS_PER_CSG; s++) {
			u32 cs_in  = KBASE_VMCU_CS_IO_BASE + (g * KBASE_VMCU_CS_PER_CSG + s) * 0x200U;
			u32 cs_out = cs_in + 0x100U;
			u32 cs_req = vmcu_read32(map, bytes, cs_in + 0x00U);
			vmcu_write32(map, bytes, cs_out + 0x00U, cs_req);
		}
	}

	u32 raw = mmio_read32_raw(0x1000U) | (1U << 31);
	mmio_write32_raw(0x1000U, raw);
	mmio_write32_raw(0x100CU, raw & mmio_read32_raw(0x1008U));
	wake_up_all(&kbdev->csf.event_wait);
}

int kbase_ko_irq_raise(unsigned int irq);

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
		} else if (off == 0x1000U) { /* JOB_IRQ_RAWSTAT */
			mmio_write32_raw(0x1000U, val);
			mmio_write32_raw(0x100CU, val & mmio_read32_raw(0x1008U));
			return;
		} else if (off == 0x1004U) { /* JOB_IRQ_CLEAR (W1C) */
			u32 raw = mmio_read32_raw(0x1000U) & ~val;
			mmio_write32_raw(0x1000U, raw);
			mmio_write32_raw(0x100CU, raw & mmio_read32_raw(0x1008U));
			return;
		} else if (off == 0x1008U) { /* JOB_IRQ_MASK */
			mmio_write32_raw(0x1008U, val);
			mmio_write32_raw(0x100CU, mmio_read32_raw(0x1000U) & val);
			return;
		} else if (off == 0x700U) { /* MCU_CONTROL */
			mmio_write32_raw(0x700U, val);
			u32 req = val & 0x3U;
			if (req == 2U /* AUTO */ || req == 1U /* ENABLE */) {
				if (g_kbase_active_kbdev)
					kbase_ko_vmcu_init_shared_iface(g_kbase_active_kbdev);
				mmio_write32_raw(0x704U, 1U /* MCU_STATUS_ENABLED */);
				u32 raw = mmio_read32_raw(0x1000U) | (1U << 31);
				mmio_write32_raw(0x1000U, raw);
				mmio_write32_raw(0x100CU, raw & mmio_read32_raw(0x1008U));
				if (g_kbase_active_kbdev) {
					if (pthread_mutex_trylock(&g_kbase_active_kbdev->hwaccess_lock.m) == 0) {
						pthread_mutex_unlock(&g_kbase_active_kbdev->hwaccess_lock.m);
						kbase_ko_irq_raise(32U);
					} else {
						g_kbase_active_kbdev->csf.interrupt_received = true;
						wake_up_all(&g_kbase_active_kbdev->csf.event_wait);
					}
				} else {
					kbase_ko_irq_raise(32U);
				}
			} else if (req == 0U /* DISABLE */) {
				mmio_write32_raw(0x704U, 0U /* MCU_STATUS_DISABLED */);
			}
			return;
		} else if (off == 0x80000U) { /* DOORBELL_BLOCK_0__DOORBELL */
			struct kbase_device *win_kbdev = g_kbase_active_kbdev;
			u32 tmp_off = 0;
			(void)kbase_ko_mmio_lookup(addr, &tmp_off, &win_kbdev);
			mmio_write32_raw(0x80000U, val);
			__atomic_add_fetch(&g_kbase_doorbell_count, 1ULL, __ATOMIC_SEQ_CST);
			if (win_kbdev)
				kbase_ko_vmcu_handle_doorbell0(win_kbdev);
			if (g_kbase_doorbell_hook) {
				g_kbase_doorbell_hook(win_kbdev);
			} else if (g_kbase_user_doorbell_hook) {
				/* v222 P5.2: Async KCPU workers (CQS_SET -> kbase_csf_event_signal_notify_gpu)
				 * ring DOORBELL_BLOCK_0 without the thread-local CS_EVENT_SIGNAL hook.
				 * Wake the CSF worker so blocked SYNC_WAIT queues resume immediately. */
				g_kbase_user_doorbell_hook(win_kbdev, 0);
			}
			return;
		} else if (off >= 0x90000U && off < KBASE_DEVICE_REG_SIZE &&
			   ((off - 0x80000U) & 0xFFFFU) == 0U) { /* DOORBELL_BLOCK_n__DOORBELL (n >= 1) */
			int db_nr = (int)((off - 0x80000U) >> 16);
			struct kbase_device *win_kbdev = g_kbase_active_kbdev;
			u32 tmp_off = 0;
			(void)kbase_ko_mmio_lookup(addr, &tmp_off, &win_kbdev);
			mmio_write32_raw(off, val);
			__atomic_add_fetch(&g_kbase_user_doorbell_mmio_count, 1ULL, __ATOMIC_SEQ_CST);
			if (g_kbase_user_doorbell_hook)
				g_kbase_user_doorbell_hook(win_kbdev, db_nr);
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

void kbase_ko_mmio_inject_gpu_fault(struct kbase_device *kbdev,
				    u64 fault_addr, u32 fault_status)
{
	if (!kbdev || !kbdev->reg)
		return;
	mmio_write32_raw(0x3CU, fault_status);
	mmio_write32_raw(0x40U, (u32)fault_addr);
	mmio_write32_raw(0x44U, (u32)(fault_addr >> 32));
	u32 raw = mmio_read32_raw(0x20U) | GPU_FAULT;
	mmio_write32_raw(0x20U, raw);
	mmio_write32_raw(0x2CU, raw & mmio_read32_raw(0x28U));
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

/* Shadow kbase_ko_regtrack_state retired in M5.5d; replaced by kbase_ko_lifted_bridge.c. */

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

/* PM driver functions are provided by lifted backend/gpu/mali_kbase_pm_driver.c */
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
#include <linux/ukshim_phys_arena.h>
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

static int vma_host_prot(const struct vm_area_struct *vma)
{
	int prot = 0;
	if (vma->vm_flags & VM_READ)
		prot |= PROT_READ;
	if (vma->vm_flags & VM_WRITE)
		prot |= PROT_WRITE;
	if (prot == 0)
		prot = PROT_READ | PROT_WRITE;
	return prot;
}

vm_fault_t vmf_insert_pfn_prot(struct vm_area_struct *vma, unsigned long addr,
			       unsigned long pfn, pgprot_t pgprot)
{
	(void)pgprot;
	if (!vma || addr < vma->vm_start || addr >= vma->vm_end)
		return VM_FAULT_SIGBUS;
	if (vma->host_mmap_active) {
		uint64_t gpa = (uint64_t)pfn << PAGE_SHIFT;
		off_t slab_off = 0;
		int slab_fd = ukshim_phys_arena_get_slab_fd(gpa, &slab_off);
		if (slab_fd >= 0) {
			void *dst = (void *)(addr & ~(unsigned long)(PAGE_SIZE - 1));
			void *m = mmap(dst, PAGE_SIZE, vma_host_prot(vma),
				       MAP_SHARED | MAP_FIXED, slab_fd, slab_off);
			if (m == MAP_FAILED)
				return VM_FAULT_SIGBUS;
		}
	}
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
	if (vma->host_mmap_active && size > 0) {
		uint64_t gpa = (uint64_t)pfn << PAGE_SHIFT;
		off_t slab_off = 0;
		int slab_fd = ukshim_phys_arena_get_slab_fd(gpa, &slab_off);
		if (slab_fd >= 0) {
			void *m = mmap((void *)addr, size, vma_host_prot(vma),
				       MAP_SHARED | MAP_FIXED, slab_fd, slab_off);
			if (m == MAP_FAILED)
				return -EFAULT;
		}
	}
	__atomic_add_fetch(&g_kbase_vma_pfn_inserts, (size + PAGE_SIZE - 1) >> PAGE_SHIFT,
			   __ATOMIC_RELAXED);
	return 0;
}

static uint64_t g_kbase_vma_pte_zaps = 0;

uint64_t kbase_ko_get_vma_pte_zaps(void)
{
	return __atomic_load_n(&g_kbase_vma_pte_zaps, __ATOMIC_RELAXED);
}

void zap_vma_ptes(struct vm_area_struct *vma, unsigned long address, unsigned long size)
{
	if (!vma || !vma->host_mmap_active || size == 0)
		return;
	unsigned long start = address & ~(unsigned long)(PAGE_SIZE - 1);
	unsigned long end = (address + size + PAGE_SIZE - 1) & ~(unsigned long)(PAGE_SIZE - 1);
	if (start < vma->vm_start)
		start = vma->vm_start;
	if (end > vma->vm_end)
		end = vma->vm_end;
	if (end <= start)
		return;
	/* Replace unmapped/shrunk slab pages with PROT_NONE guard pages so stale CPU accesses fault. */
	(void)mmap((void *)start, end - start, PROT_NONE,
		   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
	__atomic_add_fetch(&g_kbase_vma_pte_zaps, (end - start) >> PAGE_SHIFT,
			   __ATOMIC_RELAXED);
}

static void kbase_ko_unmap_mapping_range_impl(struct address_space *mapping,
					      loff_t holebegin, loff_t holelen);

void unmap_mapping_range(struct address_space *mapping, loff_t const holebegin,
			 loff_t const holelen, int even_cows)
{
	(void)even_cows;
	kbase_ko_unmap_mapping_range_impl(mapping, holebegin, holelen);
}

void kbase_va_region_alloc_put(struct kbase_context *kctx, struct kbase_va_region *reg)
{
	if (!reg)
		return;
	if (atomic_dec_return(&reg->va_refcnt) <= 0) {
		if (kctx && kctx->kbdev && reg->rbtree)
			kbase_remove_va_region(kctx->kbdev, reg);
	}
}

struct task_struct *kbase_ukshim_current(void)
{
	static struct mm_struct cur_mm;
	static struct task_struct cur = { .flags = 0, .pid = 1, .comm = "mali_app" };
	cur.pid = getpid();
	if (!cur.mm) {
		atomic_set(&cur_mm.mm_users, 1);
		cur_mm.mmap_base = 0x00000F0000000000UL;
		cur.mm = &cur_mm;
	}
	return &cur;
}

#define KBASE_KO_MAX_VMAS 4096U
static struct vm_area_struct *g_kbase_vmas[KBASE_KO_MAX_VMAS];
static pthread_mutex_t g_kbase_vma_lock = PTHREAD_MUTEX_INITIALIZER;

void kbase_ko_shim_register_vma(struct vm_area_struct *vma)
{
	if (!vma)
		return;
	pthread_mutex_lock(&g_kbase_vma_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_VMAS; i++) {
		if (!g_kbase_vmas[i]) {
			g_kbase_vmas[i] = vma;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_vma_lock);
}

void kbase_ko_shim_unregister_vma(struct vm_area_struct *vma)
{
	if (!vma)
		return;
	pthread_mutex_lock(&g_kbase_vma_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_VMAS; i++) {
		if (g_kbase_vmas[i] == vma) {
			g_kbase_vmas[i] = NULL;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_vma_lock);
}

/*
 * Validates and updates tracked mali_kbase VMA protections on userspace mprotect().
 * Returns 1 if [addr, addr + len) does not overlap any tracked kbase VMA,
 * 0 if allowed (VMA flags updated), or -errno (e.g. -EACCES, -EINVAL) on violation.
 */
int kbase_ko_vma_mprotect(void *addr, size_t len, int prot)
{
	unsigned long start = (unsigned long)(uintptr_t)addr;
	if ((start & (PAGE_SIZE - 1UL)) != 0UL)
		return -EINVAL;
	if (len == 0)
		return 1;
	unsigned long aligned_len = (len + PAGE_SIZE - 1UL) & ~(unsigned long)(PAGE_SIZE - 1UL);
	unsigned long end = start + aligned_len;
	if (end < start)
		return -EINVAL;

	bool demand_handled = false;
	pthread_mutex_lock(&g_kbase_vma_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_VMAS; i++) {
		struct vm_area_struct *vma = g_kbase_vmas[i];
		if (!vma)
			continue;
		if (end <= vma->vm_start || start >= vma->vm_end)
			continue;
		if ((prot & PROT_WRITE) && !(vma->vm_flags & VM_MAYWRITE)) {
			pthread_mutex_unlock(&g_kbase_vma_lock);
			return -EACCES;
		}
		if ((prot & PROT_READ) && !(vma->vm_flags & VM_MAYREAD)) {
			pthread_mutex_unlock(&g_kbase_vma_lock);
			return -EACCES;
		}
		if (start <= vma->vm_start && end >= vma->vm_end) {
			vma->vm_flags &= ~(unsigned long)(VM_READ | VM_WRITE | VM_EXEC);
			if (prot & PROT_READ)
				vma->vm_flags |= VM_READ;
			if (prot & PROT_WRITE)
				vma->vm_flags |= VM_WRITE;
			if (prot & PROT_EXEC)
				vma->vm_flags |= VM_EXEC;
		}
		if (vma->host_mmap_active && vma->vm_ops && vma->vm_ops->fault) {
			unsigned long ov_start = (start > vma->vm_start) ? start : vma->vm_start;
			unsigned long ov_end = (end < vma->vm_end) ? end : vma->vm_end;
			if (ov_end > ov_start)
				zap_vma_ptes(vma, ov_start, ov_end - ov_start);
			demand_handled = true;
		}
	}
	pthread_mutex_unlock(&g_kbase_vma_lock);
	return demand_handled ? 0 : 1;
}

static void kbase_ko_unmap_mapping_range_impl(struct address_space *mapping,
					      loff_t holebegin, loff_t holelen)
{
	if (!mapping || holebegin < 0)
		return;
	unsigned long hole_start = (unsigned long)(holebegin >> PAGE_SHIFT);
	unsigned long hole_end = (holelen == 0)
		? ~0UL
		: hole_start + (unsigned long)((holelen + PAGE_SIZE - 1) >> PAGE_SHIFT);

	pthread_mutex_lock(&g_kbase_vma_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_VMAS; i++) {
		struct vm_area_struct *vma = g_kbase_vmas[i];
		if (!vma || !vma->host_mmap_active || !vma->vm_file ||
		    !vma->vm_file->f_inode || vma->vm_file->f_inode->i_mapping != mapping)
			continue;
		unsigned long vma_pages = (vma->vm_end - vma->vm_start) >> PAGE_SHIFT;
		unsigned long vma_pgoff_start = vma->vm_pgoff;
		unsigned long vma_pgoff_end = vma_pgoff_start + vma_pages;
		unsigned long ov_start = (hole_start > vma_pgoff_start) ? hole_start : vma_pgoff_start;
		unsigned long ov_end = (hole_end < vma_pgoff_end) ? hole_end : vma_pgoff_end;
		if (ov_end > ov_start) {
			unsigned long zap_addr =
				vma->vm_start + ((ov_start - vma_pgoff_start) << PAGE_SHIFT);
			unsigned long zap_size = (ov_end - ov_start) << PAGE_SHIFT;
			zap_vma_ptes(vma, zap_addr, zap_size);
		}
	}
	pthread_mutex_unlock(&g_kbase_vma_lock);
}

struct vm_area_struct *find_vma(struct mm_struct *mm, unsigned long addr)
{
	struct vm_area_struct *best = NULL;
	pthread_mutex_lock(&g_kbase_vma_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_VMAS; i++) {
		struct vm_area_struct *v = g_kbase_vmas[i];
		if (!v)
			continue;
		if (mm && v->vm_mm && v->vm_mm != mm)
			continue;
		if (v->vm_end > addr) {
			if (!best || v->vm_start < best->vm_start)
				best = v;
		}
	}
	pthread_mutex_unlock(&g_kbase_vma_lock);
	return best;
}

struct vm_area_struct *vma_lookup(struct mm_struct *mm, unsigned long addr)
{
	struct vm_area_struct *v = find_vma(mm, addr);
	return (v && addr >= v->vm_start && addr < v->vm_end) ? v : NULL;
}

static uint64_t g_kbase_demand_faults = 0;
static pthread_mutex_t g_sigsegv_install_lock = PTHREAD_MUTEX_INITIALIZER;
static struct sigaction g_prev_sigsegv_sa;
static bool g_sigsegv_has_prev = false;
static __thread int t_in_kbase_fault_handler = 0;

uint64_t kbase_ko_get_demand_fault_count(void)
{
	return __atomic_load_n(&g_kbase_demand_faults, __ATOMIC_RELAXED);
}

/*
 * Dispatch a host CPU page fault against lifted mali_kbase VMA metadata.
 * Returns 0 if upstream vma->vm_ops->fault() populated the faulting page,
 * or -EFAULT if the fault must propagate as SIGSEGV (unmapped tail,
 * KBASE_REG_DONT_NEED, write-to-RO violation, or non-kbase address).
 */
int kbase_ko_handle_cpu_fault(void *fault_addr, bool is_write)
{
	unsigned long addr = (unsigned long)(uintptr_t)fault_addr;
	struct vm_area_struct *vma = vma_lookup(current ? current->mm : NULL, addr);
	if (!vma || !vma->host_mmap_active || !vma->vm_ops || !vma->vm_ops->fault)
		return -EFAULT;
	if (is_write && !(vma->vm_flags & VM_WRITE))
		return -EFAULT;
	if (!is_write && !(vma->vm_flags & (VM_READ | VM_WRITE | VM_EXEC)))
		return -EFAULT;

	unsigned long page_addr = addr & ~(unsigned long)(PAGE_SIZE - 1UL);
	struct vm_fault vmf;
	memset(&vmf, 0, sizeof(vmf));
	vmf.vma = vma;
	vmf.address = page_addr;
	vmf.pgoff = vma->vm_pgoff + ((page_addr - vma->vm_start) >> PAGE_SHIFT);
	vmf.flags = is_write ? 0x1U : 0U;

	uint64_t inserts_before = __atomic_load_n(&g_kbase_vma_pfn_inserts, __ATOMIC_RELAXED);
	vm_fault_t ret = vma->vm_ops->fault(&vmf);
	uint64_t inserts_after = __atomic_load_n(&g_kbase_vma_pfn_inserts, __ATOMIC_RELAXED);
	if (ret != VM_FAULT_NOPAGE || inserts_after == inserts_before)
		return -EFAULT;

	extern void kbase_bo_gen_notify_cpu_touch(uint64_t va) __attribute__((weak));
	if ((vma->vm_flags & VM_WRITE) && kbase_bo_gen_notify_cpu_touch)
		kbase_bo_gen_notify_cpu_touch((uint64_t)page_addr);
	__atomic_add_fetch(&g_kbase_demand_faults, 1, __ATOMIC_RELAXED);
	return 0;
}

static void kbase_ko_sigsegv_handler(int sig, siginfo_t *si, void *ucontext)
{
	if (!t_in_kbase_fault_handler && si && si->si_addr) {
		bool is_write = false;
#if defined(__x86_64__)
		if (ucontext) {
			const ucontext_t *uc = (const ucontext_t *)ucontext;
			#ifdef REG_ERR
			is_write = ((uc->uc_mcontext.gregs[REG_ERR] & 0x2) != 0);
#else
			/* x86_64 glibc mcontext_t.gregs[19] is REG_ERR (bit 1 = write fault). */
			is_write = ((uc->uc_mcontext.gregs[19] & 0x2) != 0);
#endif
		}
#endif
		t_in_kbase_fault_handler = 1;
		int rc = kbase_ko_handle_cpu_fault(si->si_addr, is_write);
		t_in_kbase_fault_handler = 0;
		if (rc == 0)
			return;
		if (getenv("KBASE_EMU_DEBUG_FAULT")) {
			struct vm_area_struct *fv = vma_lookup(current ? current->mm : NULL,
							       (unsigned long)(uintptr_t)si->si_addr);
			void *rip = NULL;
#if defined(__x86_64__)
			if (ucontext) {
				const ucontext_t *uc = (const ucontext_t *)ucontext;
#ifdef REG_RIP
				rip = (void *)(uintptr_t)uc->uc_mcontext.gregs[REG_RIP];
#else
				rip = (void *)(uintptr_t)uc->uc_mcontext.gregs[16];
#endif
			}
#endif
			fprintf(stderr, "[kbase_fault] unhandled SIGSEGV tid=%ld rip=%p addr=%p write=%d rc=%d vma=%p pgoff=0x%lx flags=0x%lx ops=%p fault=%p\n",
				(long)syscall(SYS_gettid), rip,
				si->si_addr, is_write ? 1 : 0, rc, (void *)fv,
				fv ? fv->vm_pgoff : 0UL, fv ? fv->vm_flags : 0UL,
				fv ? (const void *)fv->vm_ops : NULL,
				(fv && fv->vm_ops) ? (const void *)fv->vm_ops->fault : NULL);
			if (rip)
				backtrace_symbols_fd(&rip, 1, 2);
#if defined(__x86_64__)
			if (ucontext && (uintptr_t)rip < 0x10000UL) {
				const ucontext_t *uc = (const ucontext_t *)ucontext;
#ifdef REG_RSP
				uintptr_t rsp = (uintptr_t)uc->uc_mcontext.gregs[REG_RSP];
#else
				uintptr_t rsp = (uintptr_t)uc->uc_mcontext.gregs[15];
#endif
				void *stack_addrs[8];
				for (int si_i = 0; si_i < 8; si_i++)
					stack_addrs[si_i] = ((void **)rsp)[si_i];
				fprintf(stderr, "[kbase_fault] rsp=%p top-of-stack symbols:\n", (void *)rsp);
				backtrace_symbols_fd(stack_addrs, 8, 2);
			}
#endif
			void *bt[16];
			int nbt = backtrace(bt, 16);
			backtrace_symbols_fd(bt, nbt, 2);
		}
	}

	if (g_sigsegv_has_prev) {
		if ((g_prev_sigsegv_sa.sa_flags & SA_SIGINFO) && g_prev_sigsegv_sa.sa_sigaction &&
		    g_prev_sigsegv_sa.sa_sigaction != kbase_ko_sigsegv_handler) {
			g_prev_sigsegv_sa.sa_sigaction(sig, si, ucontext);
			return;
		}
		if (!(g_prev_sigsegv_sa.sa_flags & SA_SIGINFO) &&
		    g_prev_sigsegv_sa.sa_handler != SIG_DFL &&
		    g_prev_sigsegv_sa.sa_handler != SIG_IGN &&
		    g_prev_sigsegv_sa.sa_handler != NULL) {
			g_prev_sigsegv_sa.sa_handler(sig);
			return;
		}
	}

	struct sigaction dfl;
	memset(&dfl, 0, sizeof(dfl));
	dfl.sa_handler = SIG_DFL;
	sigemptyset(&dfl.sa_mask);
	sigaction(SIGSEGV, &dfl, NULL);
}

void kbase_ko_install_sigsegv_handler(void)
{
	pthread_mutex_lock(&g_sigsegv_install_lock);
	struct sigaction cur;
	memset(&cur, 0, sizeof(cur));
	if (sigaction(SIGSEGV, NULL, &cur) == 0 &&
	    (!(cur.sa_flags & SA_SIGINFO) || cur.sa_sigaction != kbase_ko_sigsegv_handler)) {
		struct sigaction sa;
		memset(&sa, 0, sizeof(sa));
		sa.sa_sigaction = kbase_ko_sigsegv_handler;
		sa.sa_flags = SA_SIGINFO;
		sigemptyset(&sa.sa_mask);
		if (sigaction(SIGSEGV, &sa, &g_prev_sigsegv_sa) == 0)
			g_sigsegv_has_prev = true;
	}
	pthread_mutex_unlock(&g_sigsegv_install_lock);
}

struct kbase_vma_span {
	unsigned long start;
	unsigned long end;
};

static int kbase_vma_span_cmp(const void *a, const void *b)
{
	const struct kbase_vma_span *sa = (const struct kbase_vma_span *)a;
	const struct kbase_vma_span *sb = (const struct kbase_vma_span *)b;
	if (sa->start < sb->start)
		return -1;
	if (sa->start > sb->start)
		return 1;
	if (sa->end < sb->end)
		return -1;
	if (sa->end > sb->end)
		return 1;
	return 0;
}

/* Top-down free gap search over registered VMAs for lifted thirdparty/mali_kbase_mmap.c. */
int mas_empty_area_rev(struct ma_state *mas, unsigned long min,
		       unsigned long max, unsigned long size)
{
	if (!mas || size == 0 || max < min)
		return -EBUSY;
	unsigned long range_end = (max == ~0UL) ? ~0UL : (max + 1UL);
	if (range_end <= min || (range_end - min) < size)
		return -EBUSY;

	struct kbase_vma_span spans[KBASE_KO_MAX_VMAS];
	size_t count = 0;

	pthread_mutex_lock(&g_kbase_vma_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_VMAS; i++) {
		struct vm_area_struct *v = g_kbase_vmas[i];
		if (!v || v->vm_end <= min || v->vm_start >= range_end)
			continue;
		spans[count].start = v->vm_start;
		spans[count].end = v->vm_end;
		count++;
	}
	pthread_mutex_unlock(&g_kbase_vma_lock);

	if (count > 1)
		qsort(spans, count, sizeof(spans[0]), kbase_vma_span_cmp);

	unsigned long hi = range_end;
	for (size_t i = count; i > 0; i--) {
		unsigned long v_start = spans[i - 1].start;
		unsigned long v_end = spans[i - 1].end;
		if (hi > v_end) {
			unsigned long lo = (v_end > min) ? v_end : min;
			if (hi > lo && (hi - lo) >= size) {
				mas->index = lo;
				mas->last = hi - 1UL;
				return 0;
			}
		}
		if (v_start < hi)
			hi = v_start;
		if (hi <= min)
			break;
	}

	if (hi > min && (hi - min) >= size) {
		mas->index = min;
		mas->last = hi - 1UL;
		return 0;
	}
	return -EBUSY;
}

struct vm_area_struct *find_vma_intersection(struct mm_struct *mm,
					     unsigned long start_addr,
					     unsigned long end_addr)
{
	struct vm_area_struct *v = find_vma(mm, start_addr);
	if (v && end_addr <= v->vm_start)
		return NULL;
	return v;
}

/* vmap/vunmap defined earlier in this file */

extern struct page *kbase_ko_register_external_pages(void *host_va, size_t size,
						      uint64_t *out_gpa);
extern void kbase_ko_unregister_external_pages(struct page *pages, size_t nr_pages);

static long kbase_ko_pin_user_pages_common(unsigned long start, unsigned long nr_pages,
					   unsigned int gup_flags, struct page **pages)
{
	(void)gup_flags;
	if (!pages || nr_pages == 0)
		return 0;
	bool page_aligned_va = (start != 0 && (start & (PAGE_SIZE - 1UL)) == 0);
	for (unsigned long i = 0; i < nr_pages; i++) {
		struct page *p = NULL;
		if (page_aligned_va) {
			void *host_va = (void *)(uintptr_t)(start + i * PAGE_SIZE);
			p = kbase_ko_register_external_pages(host_va, PAGE_SIZE, NULL);
		}
		if (!p) {
			p = alloc_pages(GFP_KERNEL, 0);
			if (!p)
				return (long)i;
			if (start != 0 && p->va)
				memcpy(p->va, (const void *)(uintptr_t)(start + i * PAGE_SIZE), PAGE_SIZE);
			atomic_set(&p->_refcount, 1);
		}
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
	if (atomic_dec_return(&page->_refcount) <= 0) {
		if (page->is_external)
			kbase_ko_unregister_external_pages(page, 1);
		else
			__free_pages(page, 0);
	}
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

/* Zero-copy dma-buf UMM runtime backed directly by MAP_SHARED memfd + ukshim_phys_arena external pages */
extern struct page *kbase_ko_register_external_pages(void *host_va, size_t size, uint64_t *out_gpa);
extern void kbase_ko_unregister_external_pages(struct page *pages, size_t nr_pages);

static struct dma_buf **g_kbase_dmabufs = NULL;
static size_t g_kbase_dmabuf_cap = 0;
static pthread_mutex_t g_kbase_dmabuf_lock = PTHREAD_MUTEX_INITIALIZER;

static int kbase_ko_dmabuf_insert_locked(struct dma_buf *db)
{
	for (size_t i = 0; i < g_kbase_dmabuf_cap; i++) {
		if (!g_kbase_dmabufs[i]) {
			g_kbase_dmabufs[i] = db;
			return 0;
		}
	}
	size_t new_cap = g_kbase_dmabuf_cap ? g_kbase_dmabuf_cap * 2 : 256;
	struct dma_buf **grown = (struct dma_buf **)realloc(g_kbase_dmabufs, new_cap * sizeof(*grown));
	if (!grown)
		return -ENOMEM;
	memset(grown + g_kbase_dmabuf_cap, 0, (new_cap - g_kbase_dmabuf_cap) * sizeof(*grown));
	g_kbase_dmabufs = grown;
	g_kbase_dmabufs[g_kbase_dmabuf_cap] = db;
	g_kbase_dmabuf_cap = new_cap;
	return 0;
}

static struct dma_buf *kbase_ko_dmabuf_alloc_internal(int fd, size_t size, const struct stat *st)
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
	if (st) {
		db->st_dev = (unsigned long)st->st_dev;
		db->st_ino = (unsigned long)st->st_ino;
	}
	db->pages = (struct page **)calloc(nr_pages, sizeof(struct page *));
	if (!db->pages) {
		free(db);
		return NULL;
	}
	void *mapped = mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (mapped != MAP_FAILED) {
		db->virt_base = mapped;
		uint64_t ext_gpa = 0;
		struct page *ext_pages = kbase_ko_register_external_pages(mapped, aligned, &ext_gpa);
		if (ext_pages) {
			db->ext_pages = ext_pages;
			db->ext_gpa = ext_gpa;
			for (size_t i = 0; i < nr_pages; i++)
				db->pages[i] = &ext_pages[i];
			atomic_set(&db->refcount, 1);
			return db;
		}
	}
	for (size_t i = 0; i < nr_pages; i++) {
		db->pages[i] = alloc_pages(GFP_KERNEL, 0);
		if (!db->pages[i]) {
			for (size_t j = 0; j < i; j++)
				__free_pages(db->pages[j], 0);
			if (db->virt_base)
				syscall(SYS_munmap, db->virt_base, aligned);
			free(db->pages);
			free(db);
			return NULL;
		}
	}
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
	struct stat st;
	const struct stat *stp = (fstat(fd, &st) == 0) ? &st : NULL;
	struct dma_buf *db = kbase_ko_dmabuf_alloc_internal(fd, aligned, stp);
	if (!db) {
		close(fd);
		return -ENOMEM;
	}
	pthread_mutex_lock(&g_kbase_dmabuf_lock);
	(void)kbase_ko_dmabuf_insert_locked(db);
	pthread_mutex_unlock(&g_kbase_dmabuf_lock);
	return fd;
}

void kbase_ko_dmabuf_notify_close(int fd)
{
	if (fd < 0)
		return;
	pthread_mutex_lock(&g_kbase_dmabuf_lock);
	for (size_t i = 0; i < g_kbase_dmabuf_cap; i++) {
		if (g_kbase_dmabufs[i] && g_kbase_dmabufs[i]->fd == fd)
			g_kbase_dmabufs[i]->fd = -1;
	}
	pthread_mutex_unlock(&g_kbase_dmabuf_lock);
}

struct dma_buf *dma_buf_get(int fd)
{
	if (fd < 0)
		return ERR_PTR(-EBADF);
	struct stat st;
	if (fstat(fd, &st) != 0)
		return ERR_PTR(-EBADF);

	pthread_mutex_lock(&g_kbase_dmabuf_lock);
	for (size_t i = 0; i < g_kbase_dmabuf_cap; i++) {
		struct dma_buf *db = g_kbase_dmabufs[i];
		if (!db)
			continue;
		if (db->fd == fd &&
		    db->st_dev == (unsigned long)st.st_dev &&
		    db->st_ino == (unsigned long)st.st_ino) {
			atomic_inc(&db->refcount);
			pthread_mutex_unlock(&g_kbase_dmabuf_lock);
			return db;
		}
		if (db->fd == fd)
			db->fd = -1;
	}
	pthread_mutex_unlock(&g_kbase_dmabuf_lock);

	if (!S_ISREG(st.st_mode) || st.st_size <= 0)
		return ERR_PTR(-EINVAL);
	struct dma_buf *db = kbase_ko_dmabuf_alloc_internal(fd, (size_t)st.st_size, &st);
	if (!db)
		return ERR_PTR(-ENOMEM);
	atomic_inc(&db->refcount);
	pthread_mutex_lock(&g_kbase_dmabuf_lock);
	(void)kbase_ko_dmabuf_insert_locked(db);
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
	for (size_t i = 0; i < g_kbase_dmabuf_cap; i++) {
		if (g_kbase_dmabufs[i] == dmabuf) {
			g_kbase_dmabufs[i] = NULL;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_dmabuf_lock);
	if (dmabuf->ext_pages) {
		kbase_ko_unregister_external_pages(dmabuf->ext_pages, dmabuf->nr_pages);
		dmabuf->ext_pages = NULL;
	} else if (dmabuf->pages) {
		for (size_t i = 0; i < dmabuf->nr_pages; i++) {
			if (dmabuf->pages[i])
				__free_pages(dmabuf->pages[i], 0);
		}
	}
	free(dmabuf->pages);
	if (dmabuf->virt_base)
		syscall(SYS_munmap, dmabuf->virt_base, dmabuf->size);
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
	/* Zero-copy external pages already share the memfd backing directly. */
	if (!db->ext_pages && db->virt_base) {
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
	if (db && !db->ext_pages && db->virt_base) {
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

struct kbase_ko_dma_buf_sync_uapi {
	uint64_t flags;
};

int kbase_ko_dmabuf_ioctl(int fd, unsigned long req, void *arg)
{
	if (_IOC_TYPE(req) != 'b' || _IOC_NR(req) != 0)
		return -ENOTTY;
	if (!arg)
		return -EFAULT;
	struct dma_buf *db = dma_buf_get(fd);
	if (IS_ERR(db))
		return (int)PTR_ERR(db);
	const struct kbase_ko_dma_buf_sync_uapi *sync =
		(const struct kbase_ko_dma_buf_sync_uapi *)arg;
	uint64_t valid_mask = (uint64_t)(DMA_BUF_SYNC_RW | DMA_BUF_SYNC_END);
	if ((sync->flags & ~valid_mask) != 0ULL || (sync->flags & DMA_BUF_SYNC_RW) == 0ULL) {
		dma_buf_put(db);
		return -EINVAL;
	}
	enum dma_data_direction dir = DMA_BIDIRECTIONAL;
	if ((sync->flags & DMA_BUF_SYNC_RW) == DMA_BUF_SYNC_READ)
		dir = DMA_FROM_DEVICE;
	else if ((sync->flags & DMA_BUF_SYNC_RW) == DMA_BUF_SYNC_WRITE)
		dir = DMA_TO_DEVICE;
	int ret = (sync->flags & DMA_BUF_SYNC_END)
		? dma_buf_end_cpu_access(db, dir)
		: dma_buf_begin_cpu_access(db, dir);
	if (ret == 0) {
		__atomic_add_fetch(&db->sync_count, 1, __ATOMIC_RELAXED);
		__sync_synchronize();
	}
	dma_buf_put(db);
	return ret;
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
	if (vma->host_mmap_active && dmabuf->fd >= 0) {
		size_t len = vma->vm_end - vma->vm_start;
		void *m = mmap((void *)vma->vm_start, len, vma_host_prot(vma),
			       MAP_SHARED | MAP_FIXED, dmabuf->fd, (off_t)(pgoff << PAGE_SHIFT));
		if (m != MAP_FAILED)
			return 0;
	}
	if (vma->host_mmap_active && dmabuf->pages) {
		size_t npages = (vma->vm_end - vma->vm_start) >> PAGE_SHIFT;
		for (size_t i = 0; i < npages && (pgoff + i) < dmabuf->nr_pages; i++) {
			struct page *pg = dmabuf->pages[pgoff + i];
			if (!pg)
				continue;
			if (vmf_insert_pfn_prot(vma, vma->vm_start + (i << PAGE_SHIFT),
						(unsigned long)(page_to_phys(pg) >> PAGE_SHIFT),
						vma->vm_page_prot) != VM_FAULT_NOPAGE)
				return -EFAULT;
		}
	}
	return 0;
}

/* Core kbase_mem_phy_alloc & region helpers for lifted mali_kbase_mem[_linux].c */
struct kbase_mem_phy_alloc *kbase_alloc_create(struct kbase_context *kctx, size_t nr_pages,
					       enum kbase_memory_type type, int group_id)
{
	size_t base_sz = (sizeof(struct kbase_mem_phy_alloc) + 7u) & ~(size_t)7u;
	size_t pages_sz = nr_pages * sizeof(struct tagged_addr);
	size_t dma_sz = (type == KBASE_MEM_TYPE_IMPORTED_USER_BUF) ? (nr_pages * sizeof(dma_addr_t)) : 0;
	struct kbase_mem_phy_alloc *alloc =
		(struct kbase_mem_phy_alloc *)calloc(1, base_sz + pages_sz + dma_sz);
	if (!alloc)
		return ERR_PTR(-ENOMEM);
	if (nr_pages > 0)
		alloc->pages = (struct tagged_addr *)((uint8_t *)alloc + base_sz);
	atomic_set(&alloc->kref, 1);
	INIT_LIST_HEAD(&alloc->mappings);
	INIT_LIST_HEAD(&alloc->evict_node);
	INIT_LIST_HEAD(&alloc->delegate_hook);
	alloc->type = type;
	alloc->group_id = (u8)group_id;
	if (type == KBASE_MEM_TYPE_NATIVE)
		alloc->imported.native.kctx = kctx;
	else if (type == KBASE_MEM_TYPE_IMPORTED_USER_BUF && nr_pages > 0)
		alloc->imported.user_buf.dma_addrs =
			(dma_addr_t *)((uint8_t *)alloc + base_sz + pages_sz);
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
	reg->flags &= ~KBASE_REG_FREE;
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

/* ============================================================================
 * Phase G5.1: Real pthread-backed completion, kthread, timer_list, hrtimer,
 * and delayed_work runtime with deterministic teardown.
 * ============================================================================ */

#include <limits.h>
#include <sched.h>
#include <stdarg.h>

static uint64_t kbase_ko_monotonic_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void kbase_ko_ns_to_timespec(uint64_t ns, struct timespec *ts)
{
	ts->tv_sec = (time_t)(ns / 1000000000ULL);
	ts->tv_nsec = (long)(ns % 1000000000ULL);
}

/* Hashed completion wait buckets (zero-init safe, no per-completion heap leak). */
#define KBASE_KO_COMP_BUCKETS 32
struct kbase_ko_comp_bucket {
	pthread_mutex_t mtx;
	pthread_cond_t cond;
	uint64_t wq_seq;
};
static struct kbase_ko_comp_bucket g_comp_buckets[KBASE_KO_COMP_BUCKETS];
static pthread_once_t g_comp_once = PTHREAD_ONCE_INIT;

static void kbase_ko_comp_init_buckets(void)
{
	pthread_condattr_t cattr;
	pthread_condattr_init(&cattr);
	pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
	for (int i = 0; i < KBASE_KO_COMP_BUCKETS; i++) {
		pthread_mutex_init(&g_comp_buckets[i].mtx, NULL);
		pthread_cond_init(&g_comp_buckets[i].cond, &cattr);
	}
	pthread_condattr_destroy(&cattr);
}

static struct kbase_ko_comp_bucket *kbase_ko_comp_bucket_for(const void *x)
{
	pthread_once(&g_comp_once, kbase_ko_comp_init_buckets);
	uintptr_t h = ((uintptr_t)x >> 4) ^ ((uintptr_t)x >> 11);
	return &g_comp_buckets[h & (KBASE_KO_COMP_BUCKETS - 1)];
}

uint64_t kbase_ko_wq_seq(const void *wq)
{
	struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(wq);
	pthread_mutex_lock(&b->mtx);
	uint64_t seq = b->wq_seq;
	pthread_mutex_unlock(&b->mtx);
	return seq;
}

#define KBASE_KO_WQ_EVENTFD_MAX 64U
struct kbase_ko_wq_eventfd_entry {
	const void *wq;
	int event_fd;
};
static pthread_mutex_t g_wq_eventfd_lock = PTHREAD_MUTEX_INITIALIZER;
static struct kbase_ko_wq_eventfd_entry g_wq_eventfds[KBASE_KO_WQ_EVENTFD_MAX];

/*
 * Binds a wait_queue_head_t address (such as &kctx->event_queue) to a host
 * eventfd so that asynchronous wake_up_interruptible() calls from worker
 * threads (e.g. kcpu_wq after CQS_SET) wake userspace poll() just like Linux's
 * poll_wait() -> pollwake() callback.
 */
void kbase_ko_wq_bind_eventfd(const void *wq, int event_fd)
{
	if (!wq || event_fd < 0)
		return;
	pthread_mutex_lock(&g_wq_eventfd_lock);
	int free_slot = -1;
	for (size_t i = 0; i < KBASE_KO_WQ_EVENTFD_MAX; i++) {
		if (g_wq_eventfds[i].wq == wq) {
			g_wq_eventfds[i].event_fd = event_fd;
			pthread_mutex_unlock(&g_wq_eventfd_lock);
			return;
		}
		if (free_slot < 0 && !g_wq_eventfds[i].wq)
			free_slot = (int)i;
	}
	if (free_slot >= 0) {
		g_wq_eventfds[free_slot].wq = wq;
		g_wq_eventfds[free_slot].event_fd = event_fd;
	}
	pthread_mutex_unlock(&g_wq_eventfd_lock);
}

void kbase_ko_wq_unbind_eventfd(const void *wq)
{
	if (!wq)
		return;
	pthread_mutex_lock(&g_wq_eventfd_lock);
	for (size_t i = 0; i < KBASE_KO_WQ_EVENTFD_MAX; i++) {
		if (g_wq_eventfds[i].wq == wq) {
			g_wq_eventfds[i].wq = NULL;
			g_wq_eventfds[i].event_fd = -1;
			break;
		}
	}
	pthread_mutex_unlock(&g_wq_eventfd_lock);
}

void kbase_ko_wq_wake(const void *wq)
{
	struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(wq);
	pthread_mutex_lock(&b->mtx);
	b->wq_seq++;
	pthread_cond_broadcast(&b->cond);
	pthread_mutex_unlock(&b->mtx);

	int wake_fd = -1;
	pthread_mutex_lock(&g_wq_eventfd_lock);
	for (size_t i = 0; i < KBASE_KO_WQ_EVENTFD_MAX; i++) {
		if (g_wq_eventfds[i].wq == wq) {
			wake_fd = g_wq_eventfds[i].event_fd;
			break;
		}
	}
	pthread_mutex_unlock(&g_wq_eventfd_lock);
	if (wake_fd >= 0) {
		uint64_t one = 1ULL;
		ssize_t r = write(wake_fd, &one, sizeof(one));
		(void)r;
	}
}

void kbase_ko_wq_wait_seq(const void *wq, uint64_t seq, unsigned int timeout_ms)
{
	struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(wq);
	struct timespec ts;
	kbase_ko_ns_to_timespec(kbase_ko_monotonic_ns() +
				(uint64_t)timeout_ms * 1000000ULL, &ts);
	pthread_mutex_lock(&b->mtx);
	if (b->wq_seq == seq)
		pthread_cond_timedwait(&b->cond, &b->mtx, &ts);
	pthread_mutex_unlock(&b->mtx);
}

void init_completion(struct completion *x)
{
	if (!x)
		return;
	struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(x);
	pthread_mutex_lock(&b->mtx);
	x->done = 0U;
	pthread_mutex_unlock(&b->mtx);
}

void reinit_completion(struct completion *x)
{
	init_completion(x);
}

void complete(struct completion *x)
{
	if (!x)
		return;
	struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(x);
	pthread_mutex_lock(&b->mtx);
	if (x->done != UINT_MAX)
		x->done++;
	pthread_cond_broadcast(&b->cond);
	pthread_mutex_unlock(&b->mtx);
}

void complete_all(struct completion *x)
{
	if (!x)
		return;
	struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(x);
	pthread_mutex_lock(&b->mtx);
	x->done = UINT_MAX;
	pthread_cond_broadcast(&b->cond);
	pthread_mutex_unlock(&b->mtx);
}

void wait_for_completion(struct completion *x)
{
	if (!x)
		return;
	struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(x);
	pthread_mutex_lock(&b->mtx);
	while (x->done == 0U)
		pthread_cond_wait(&b->cond, &b->mtx);
	if (x->done != UINT_MAX)
		x->done--;
	pthread_mutex_unlock(&b->mtx);
}

static bool kbase_ko_kthread_stopping_self(void);
static void kbase_ko_kthread_set_wait_comp(struct completion *c);

int wait_for_completion_interruptible(struct completion *x)
{
	if (!x)
		return 0;
	struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(x);
	pthread_mutex_lock(&b->mtx);
	kbase_ko_kthread_set_wait_comp(x);
	while (x->done == 0U && !kbase_ko_kthread_stopping_self())
		pthread_cond_wait(&b->cond, &b->mtx);
	kbase_ko_kthread_set_wait_comp(NULL);
	if (x->done == 0U) {
		pthread_mutex_unlock(&b->mtx);
		return -EINTR;
	}
	if (x->done != UINT_MAX)
		x->done--;
	pthread_mutex_unlock(&b->mtx);
	return 0;
}

int wait_for_completion_killable(struct completion *x)
{
	wait_for_completion(x);
	return 0;
}

unsigned long wait_for_completion_timeout(struct completion *x, unsigned long timeout)
{
	if (!x)
		return 0UL;
	struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(x);
	uint64_t start_ns = kbase_ko_monotonic_ns();
	uint64_t deadline_ns = start_ns + (uint64_t)timeout * 1000000ULL;
	struct timespec ts;
	kbase_ko_ns_to_timespec(deadline_ns, &ts);

	pthread_mutex_lock(&b->mtx);
	while (x->done == 0U) {
		if (timeout == 0UL) {
			pthread_mutex_unlock(&b->mtx);
			return 0UL;
		}
		int rc = pthread_cond_timedwait(&b->cond, &b->mtx, &ts);
		if (rc == ETIMEDOUT)
			break;
	}
	if (x->done == 0U) {
		pthread_mutex_unlock(&b->mtx);
		return 0UL;
	}
	if (x->done != UINT_MAX)
		x->done--;
	pthread_mutex_unlock(&b->mtx);

	uint64_t now_ns = kbase_ko_monotonic_ns();
	if (now_ns >= deadline_ns)
		return 1UL;
	unsigned long rem = (unsigned long)((deadline_ns - now_ns) / 1000000ULL);
	return rem > 0UL ? rem : 1UL;
}

long wait_for_completion_interruptible_timeout(struct completion *x, unsigned long timeout)
{
	return (long)wait_for_completion_timeout(x, timeout);
}

bool try_wait_for_completion(struct completion *x)
{
	if (!x)
		return false;
	struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(x);
	bool got = false;
	pthread_mutex_lock(&b->mtx);
	if (x->done > 0U) {
		if (x->done != UINT_MAX)
			x->done--;
		got = true;
	}
	pthread_mutex_unlock(&b->mtx);
	return got;
}

bool completion_done(struct completion *x)
{
	if (!x)
		return true;
	struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(x);
	pthread_mutex_lock(&b->mtx);
	bool done = (x->done > 0U);
	pthread_mutex_unlock(&b->mtx);
	return done;
}

/* Real pthread-backed kthread_run / kthread_stop / kthread_should_stop. */
struct kbase_ko_kthread {
	struct task_struct task;
	pthread_t tid;
	int (*threadfn)(void *data);
	void *data;
	int exit_code;
	int should_stop;
	struct completion *waiting_comp;
	struct kbase_ko_kthread *next;
};

static pthread_mutex_t g_kthread_mtx = PTHREAD_MUTEX_INITIALIZER;
static struct kbase_ko_kthread *g_kthread_list = NULL;
static __thread struct kbase_ko_kthread *t_current_kthread = NULL;

static bool kbase_ko_kthread_stopping_self(void)
{
	struct kbase_ko_kthread *kt = t_current_kthread;
	return kt && (__atomic_load_n(&kt->should_stop, __ATOMIC_SEQ_CST) != 0);
}

static void kbase_ko_kthread_set_wait_comp(struct completion *c)
{
	struct kbase_ko_kthread *kt = t_current_kthread;
	if (kt)
		__atomic_store_n(&kt->waiting_comp, c, __ATOMIC_SEQ_CST);
}

static void *kbase_ko_kthread_trampoline(void *arg)
{
	struct kbase_ko_kthread *kt = (struct kbase_ko_kthread *)arg;
	t_current_kthread = kt;
	if (kt && kt->threadfn)
		kt->exit_code = kt->threadfn(kt->data);
	t_current_kthread = NULL;
	return NULL;
}

bool kthread_should_stop(void)
{
	struct kbase_ko_kthread *kt = t_current_kthread;
	if (!kt)
		return false;
	if (__atomic_load_n(&kt->should_stop, __ATOMIC_SEQ_CST) != 0)
		return true;
	sched_yield();
	return false;
}

struct task_struct *kthread_run(int (*threadfn)(void *data), void *data,
				const char *namefmt, ...)
{
	if (!threadfn)
		return ERR_PTR(-EINVAL);
	struct kbase_ko_kthread *kt = (struct kbase_ko_kthread *)calloc(1, sizeof(*kt));
	if (!kt)
		return ERR_PTR(-ENOMEM);
	kt->threadfn = threadfn;
	kt->data = data;
	kt->task.pid = (int)getpid();
	kt->task.tgid = kt->task.pid;
	if (namefmt) {
		va_list ap;
		va_start(ap, namefmt);
		vsnprintf(kt->task.comm, sizeof(kt->task.comm), namefmt, ap);
		va_end(ap);
	}
	pthread_mutex_lock(&g_kthread_mtx);
	kt->next = g_kthread_list;
	g_kthread_list = kt;
	pthread_mutex_unlock(&g_kthread_mtx);

	int rc = pthread_create(&kt->tid, NULL, kbase_ko_kthread_trampoline, kt);
	if (rc != 0) {
		pthread_mutex_lock(&g_kthread_mtx);
		struct kbase_ko_kthread **pp = &g_kthread_list;
		while (*pp) {
			if (*pp == kt) {
				*pp = kt->next;
				break;
			}
			pp = &(*pp)->next;
		}
		pthread_mutex_unlock(&g_kthread_mtx);
		free(kt);
		return ERR_PTR(-rc);
	}
	return &kt->task;
}

int kthread_stop(struct task_struct *k)
{
	if (!k || IS_ERR(k))
		return 0;
	struct kbase_ko_kthread *kt = NULL;
	pthread_mutex_lock(&g_kthread_mtx);
	struct kbase_ko_kthread **pp = &g_kthread_list;
	while (*pp) {
		if (&(*pp)->task == k) {
			kt = *pp;
			*pp = kt->next;
			break;
		}
		pp = &(*pp)->next;
	}
	pthread_mutex_unlock(&g_kthread_mtx);
	if (!kt)
		return 0;
	__atomic_store_n(&kt->should_stop, 1, __ATOMIC_SEQ_CST);
	struct completion *wc = __atomic_load_n(&kt->waiting_comp, __ATOMIC_SEQ_CST);
	if (wc) {
		struct kbase_ko_comp_bucket *b = kbase_ko_comp_bucket_for(wc);
		pthread_mutex_lock(&b->mtx);
		pthread_cond_broadcast(&b->cond);
		pthread_mutex_unlock(&b->mtx);
	}
	pthread_join(kt->tid, NULL);
	int ret = kt->exit_code;
	free(kt);
	return ret;
}

/* Unified pthread timer_list / hrtimer / delayed_work reactor thread. */
enum kbase_ko_timer_kind {
	KBASE_TIMER_NONE = 0,
	KBASE_TIMER_LIST = 1,
	KBASE_TIMER_HRTIMER = 2,
	KBASE_TIMER_DELAYED_WORK = 3,
};

struct kbase_ko_timer_entry {
	enum kbase_ko_timer_kind kind;
	void *ptr;
	struct workqueue_struct *wq;
	uint64_t deadline_ns;
};

#define KBASE_KO_MAX_TIMERS 256
static pthread_mutex_t g_timer_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_timer_cond;
static pthread_cond_t g_timer_done_cond;
static bool g_timer_cond_inited = false;
static bool g_timer_thread_running = false;
static bool g_timer_thread_stop = false;
static pthread_t g_timer_tid;
static struct kbase_ko_timer_entry g_timers[KBASE_KO_MAX_TIMERS];
static int g_timer_count = 0;
static void *g_timer_running_ptr = NULL;
static struct workqueue_struct *g_timer_running_wq = NULL;
static bool g_timer_running_canceled = false;

static void *kbase_ko_timer_thread_fn(void *arg)
{
	(void)arg;
	pthread_mutex_lock(&g_timer_mtx);
	while (!g_timer_thread_stop) {
		if (g_timer_count == 0) {
			pthread_cond_wait(&g_timer_cond, &g_timer_mtx);
			continue;
		}
		int best = 0;
		for (int i = 1; i < g_timer_count; i++) {
			if (g_timers[i].deadline_ns < g_timers[best].deadline_ns)
				best = i;
		}
		uint64_t now_ns = kbase_ko_monotonic_ns();
		if (g_timers[best].deadline_ns > now_ns) {
			struct timespec ts;
			kbase_ko_ns_to_timespec(g_timers[best].deadline_ns, &ts);
			pthread_cond_timedwait(&g_timer_cond, &g_timer_mtx, &ts);
			continue;
		}

		struct kbase_ko_timer_entry ev = g_timers[best];
		g_timers[best] = g_timers[--g_timer_count];
		g_timer_running_ptr = ev.ptr;
		g_timer_running_wq = ev.wq;
		g_timer_running_canceled = false;
		pthread_mutex_unlock(&g_timer_mtx);

		enum hrtimer_restart hr_ret = HRTIMER_NORESTART;
		if (ev.kind == KBASE_TIMER_LIST) {
			struct timer_list *t = (struct timer_list *)ev.ptr;
			if (t && t->function)
				t->function(t);
		} else if (ev.kind == KBASE_TIMER_HRTIMER) {
			struct hrtimer *h = (struct hrtimer *)ev.ptr;
			if (h && h->function)
				hr_ret = h->function(h);
		} else if (ev.kind == KBASE_TIMER_DELAYED_WORK) {
			struct delayed_work *dw = (struct delayed_work *)ev.ptr;
			if (dw && dw->work.func)
				kbase_ko_queue_work(&dw->work);
		}

		pthread_mutex_lock(&g_timer_mtx);
		if (ev.kind == KBASE_TIMER_HRTIMER && hr_ret == HRTIMER_RESTART &&
		    !g_timer_running_canceled && !g_timer_thread_stop &&
		    g_timer_count < KBASE_KO_MAX_TIMERS) {
			struct hrtimer *h = (struct hrtimer *)ev.ptr;
			int64_t delta = (int64_t)(h->expires - (ktime_t)ktime_get_raw_ns());
			uint64_t next_ns = kbase_ko_monotonic_ns() +
					   (delta > 0 ? (uint64_t)delta : 1000000ULL);
			bool exists = false;
			for (int i = 0; i < g_timer_count; i++) {
				if (g_timers[i].ptr == ev.ptr) {
					g_timers[i].deadline_ns = next_ns;
					exists = true;
					break;
				}
			}
			if (!exists) {
				g_timers[g_timer_count].kind = KBASE_TIMER_HRTIMER;
				g_timers[g_timer_count].ptr = ev.ptr;
				g_timers[g_timer_count].wq = NULL;
				g_timers[g_timer_count].deadline_ns = next_ns;
				g_timer_count++;
			}
		}
		g_timer_running_ptr = NULL;
		g_timer_running_wq = NULL;
		g_timer_running_canceled = false;
		pthread_cond_broadcast(&g_timer_done_cond);
	}
	pthread_mutex_unlock(&g_timer_mtx);
	return NULL;
}

static void kbase_ko_timer_ensure_started_locked(void)
{
	if (!g_timer_cond_inited) {
		pthread_condattr_t cattr;
		pthread_condattr_init(&cattr);
		pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
		pthread_cond_init(&g_timer_cond, &cattr);
		pthread_cond_init(&g_timer_done_cond, &cattr);
		pthread_condattr_destroy(&cattr);
		g_timer_cond_inited = true;
	}
	if (!g_timer_thread_running) {
		g_timer_thread_stop = false;
		if (pthread_create(&g_timer_tid, NULL, kbase_ko_timer_thread_fn, NULL) == 0) {
			g_timer_thread_running = true;

		}
	}
}

static int kbase_ko_timer_upsert(enum kbase_ko_timer_kind kind, void *ptr,
				 struct workqueue_struct *wq, uint64_t deadline_ns,
				 bool replace_existing)
{
	if (!ptr)
		return 0;
	pthread_mutex_lock(&g_timer_mtx);
	kbase_ko_timer_ensure_started_locked();
	for (int i = 0; i < g_timer_count; i++) {
		if (g_timers[i].ptr == ptr) {
			if (!replace_existing) {
				pthread_mutex_unlock(&g_timer_mtx);
				return 1;
			}
			g_timers[i].kind = kind;
			g_timers[i].wq = wq;
			g_timers[i].deadline_ns = deadline_ns;
			pthread_cond_signal(&g_timer_cond);
			pthread_mutex_unlock(&g_timer_mtx);
			return 1;
		}
	}
	if (g_timer_count < KBASE_KO_MAX_TIMERS) {
		g_timers[g_timer_count].kind = kind;
		g_timers[g_timer_count].ptr = ptr;
		g_timers[g_timer_count].wq = wq;
		g_timers[g_timer_count].deadline_ns = deadline_ns;
		g_timer_count++;
		pthread_cond_signal(&g_timer_cond);
	}
	pthread_mutex_unlock(&g_timer_mtx);
	return 0;
}

static int kbase_ko_timer_remove(void *ptr, bool wait_sync)
{
	if (!ptr)
		return 0;
	int removed = 0;
	pthread_mutex_lock(&g_timer_mtx);
	for (int i = 0; i < g_timer_count; i++) {
		if (g_timers[i].ptr == ptr) {
			g_timers[i] = g_timers[--g_timer_count];
			removed = 1;
			break;
		}
	}
	if (g_timer_running_ptr == ptr) {
		g_timer_running_canceled = true;
		if (wait_sync && g_timer_thread_running && !pthread_equal(pthread_self(), g_timer_tid)) {
			while (g_timer_running_ptr == ptr)
				pthread_cond_wait(&g_timer_done_cond, &g_timer_mtx);
		}
	}
	pthread_mutex_unlock(&g_timer_mtx);
	return removed;
}

int mod_timer(struct timer_list *t, unsigned long expires)
{
	if (!t)
		return 0;
	t->expires = expires;
	unsigned long now_j = jiffies;
	long diff_ms = (long)(expires - now_j);
	uint64_t deadline_ns = kbase_ko_monotonic_ns() +
			       (diff_ms > 0 ? (uint64_t)diff_ms * 1000000ULL : 0ULL);
	return kbase_ko_timer_upsert(KBASE_TIMER_LIST, t, NULL, deadline_ns, true);
}

int del_timer(struct timer_list *t)
{
	return kbase_ko_timer_remove(t, false);
}

int del_timer_sync(struct timer_list *t)
{
	return kbase_ko_timer_remove(t, true);
}

int timer_pending(const struct timer_list *t)
{
	if (!t)
		return 0;
	int found = 0;
	pthread_mutex_lock(&g_timer_mtx);
	for (int i = 0; i < g_timer_count; i++) {
		if (g_timers[i].ptr == (const void *)t) {
			found = 1;
			break;
		}
	}
	pthread_mutex_unlock(&g_timer_mtx);
	return found;
}

void hrtimer_init(struct hrtimer *t, int clock_id, enum hrtimer_mode mode)
{
	(void)clock_id;
	(void)mode;
	if (t)
		memset(t, 0, sizeof(*t));
}

void hrtimer_start(struct hrtimer *t, ktime_t tim, enum hrtimer_mode mode)
{
	if (!t)
		return;
	uint64_t delta_ns = 0;
	if (mode == HRTIMER_MODE_REL) {
		delta_ns = (tim > 0) ? (uint64_t)tim : 0ULL;
		t->expires = (ktime_t)ktime_get_raw_ns() + (ktime_t)delta_ns;
	} else {
		t->expires = tim;
		int64_t d = (int64_t)(tim - (ktime_t)ktime_get_raw_ns());
		delta_ns = (d > 0) ? (uint64_t)d : 0ULL;
	}
	uint64_t deadline_ns = kbase_ko_monotonic_ns() + delta_ns;
	(void)kbase_ko_timer_upsert(KBASE_TIMER_HRTIMER, t, NULL, deadline_ns, true);
}

int hrtimer_cancel(struct hrtimer *t)
{
	return kbase_ko_timer_remove(t, true);
}

int hrtimer_try_to_cancel(struct hrtimer *t)
{
	if (!t)
		return 0;
	pthread_mutex_lock(&g_timer_mtx);
	if (g_timer_running_ptr == t) {
		pthread_mutex_unlock(&g_timer_mtx);
		return -1;
	}
	int removed = 0;
	for (int i = 0; i < g_timer_count; i++) {
		if (g_timers[i].ptr == t) {
			g_timers[i] = g_timers[--g_timer_count];
			removed = 1;
			break;
		}
	}
	pthread_mutex_unlock(&g_timer_mtx);
	return removed;
}

bool hrtimer_active(const struct hrtimer *t)
{
	if (!t)
		return false;
	bool active = false;
	pthread_mutex_lock(&g_timer_mtx);
	if (g_timer_running_ptr == (const void *)t)
		active = true;
	for (int i = 0; !active && i < g_timer_count; i++) {
		if (g_timers[i].ptr == (const void *)t)
			active = true;
	}
	pthread_mutex_unlock(&g_timer_mtx);
	return active;
}

bool hrtimer_is_queued(struct hrtimer *t)
{
	if (!t)
		return false;
	bool queued = false;
	pthread_mutex_lock(&g_timer_mtx);
	for (int i = 0; i < g_timer_count; i++) {
		if (g_timers[i].ptr == t) {
			queued = true;
			break;
		}
	}
	pthread_mutex_unlock(&g_timer_mtx);
	return queued;
}

u64 hrtimer_forward_now(struct hrtimer *t, ktime_t interval)
{
	if (!t)
		return 0;
	t->expires = (ktime_t)ktime_get_raw_ns() + interval;
	return 1;
}

bool queue_delayed_work(struct workqueue_struct *wq, struct delayed_work *dwork,
			unsigned long delay)
{
	if (!dwork || !dwork->work.func)
		return false;
	dwork->wq = wq;
	uint64_t deadline_ns = kbase_ko_monotonic_ns() + (uint64_t)delay * 1000000ULL;
	int already = kbase_ko_timer_upsert(KBASE_TIMER_DELAYED_WORK, dwork, wq, deadline_ns, false);
	return already == 0;
}

bool mod_delayed_work(struct workqueue_struct *wq, struct delayed_work *dwork,
		      unsigned long delay)
{
	if (!dwork || !dwork->work.func)
		return false;
	dwork->wq = wq;
	uint64_t deadline_ns = kbase_ko_monotonic_ns() + (uint64_t)delay * 1000000ULL;
	int already = kbase_ko_timer_upsert(KBASE_TIMER_DELAYED_WORK, dwork, wq, deadline_ns, true);
	return already != 0;
}

bool cancel_delayed_work(struct delayed_work *dwork)
{
	if (!dwork)
		return false;
	bool r1 = kbase_ko_timer_remove(dwork, false) != 0;
	bool r2 = kbase_ko_cancel_work_sync(&dwork->work);
	return r1 || r2;
}

bool cancel_delayed_work_sync(struct delayed_work *dwork)
{
	if (!dwork)
		return false;
	bool r1 = kbase_ko_timer_remove(dwork, true) != 0;
	bool r2 = kbase_ko_cancel_work_sync(&dwork->work);
	return r1 || r2;
}

bool flush_delayed_work(struct delayed_work *dwork)
{
	if (!dwork)
		return false;
	bool pending = false;
	pthread_mutex_lock(&g_timer_mtx);
	for (int i = 0; i < g_timer_count; i++) {
		if (g_timers[i].ptr == dwork) {
			g_timers[i] = g_timers[--g_timer_count];
			pending = true;
			break;
		}
	}
	if (!pending && g_timer_running_ptr == dwork && g_timer_thread_running &&
	    !pthread_equal(pthread_self(), g_timer_tid)) {
		while (g_timer_running_ptr == dwork)
			pthread_cond_wait(&g_timer_done_cond, &g_timer_mtx);
	}
	pthread_mutex_unlock(&g_timer_mtx);
	if (pending && dwork->work.func) {
		kbase_ko_queue_work(&dwork->work);
		return true;
	}
	return false;
}

static void kbase_ko_wq_flush_pool(struct workqueue_struct *wq);

void flush_workqueue(struct workqueue_struct *wq)
{
	if (wq) {
		pthread_mutex_lock(&g_timer_mtx);
		if (g_timer_running_wq == wq && g_timer_thread_running &&
		    !pthread_equal(pthread_self(), g_timer_tid)) {
			while (g_timer_running_wq == wq)
				pthread_cond_wait(&g_timer_done_cond, &g_timer_mtx);
		}
		pthread_mutex_unlock(&g_timer_mtx);
	}
	kbase_ko_wq_flush_pool(wq);
}

static void kbase_ko_wq_flush_pool(struct workqueue_struct *wq);
static void kbase_ko_wq_quiesce_range(const void *base, size_t len);

void destroy_workqueue(struct workqueue_struct *wq)
{
	if (!wq || wq == system_wq || wq == system_long_wq)
		return;
	kbase_ko_wq_flush_pool(wq);
	pthread_mutex_lock(&g_timer_mtx);
	for (int i = 0; i < g_timer_count; ) {
		if (g_timers[i].wq == wq) {
			g_timers[i] = g_timers[--g_timer_count];
		} else {
			i++;
		}
	}
	if (g_timer_running_wq == wq && g_timer_thread_running &&
	    !pthread_equal(pthread_self(), g_timer_tid)) {
		while (g_timer_running_wq == wq)
			pthread_cond_wait(&g_timer_done_cond, &g_timer_mtx);
	}
	pthread_mutex_unlock(&g_timer_mtx);
	free(wq);
}

void kbase_ko_async_quiesce_range(const void *base, size_t len)
{
	if (!base || len == 0)
		return;
	uintptr_t lo = (uintptr_t)base;
	uintptr_t hi = lo + len;
	pthread_mutex_lock(&g_timer_mtx);
	for (int i = 0; i < g_timer_count; ) {
		uintptr_t p = (uintptr_t)g_timers[i].ptr;
		if (p >= lo && p < hi) {
			g_timers[i] = g_timers[--g_timer_count];
		} else {
			i++;
		}
	}
	uintptr_t rp = (uintptr_t)g_timer_running_ptr;
	if (rp >= lo && rp < hi) {
		g_timer_running_canceled = true;
		if (g_timer_thread_running && !pthread_equal(pthread_self(), g_timer_tid)) {
			while ((uintptr_t)g_timer_running_ptr >= lo &&
			       (uintptr_t)g_timer_running_ptr < hi) {
				pthread_cond_wait(&g_timer_done_cond, &g_timer_mtx);
			}
		}
	}
	pthread_mutex_unlock(&g_timer_mtx);
	kbase_ko_wq_quiesce_range(base, len);
}

void kbase_ko_async_shutdown(void)
{
	pthread_mutex_lock(&g_timer_mtx);
	g_timer_count = 0;
	if (!g_timer_thread_running) {
		pthread_mutex_unlock(&g_timer_mtx);
		return;
	}
	g_timer_thread_stop = true;
	pthread_cond_broadcast(&g_timer_cond);
	pthread_t tid = g_timer_tid;
	g_timer_thread_running = false;
	pthread_mutex_unlock(&g_timer_mtx);
	if (!pthread_equal(pthread_self(), tid))
		pthread_join(tid, NULL);
}

__attribute__((destructor(101)))
static void kbase_ko_async_dtor(void)
{
	kbase_ko_async_shutdown();
}

static struct address_space g_kbase_shmem_as;
static struct inode g_kbase_shmem_inode = { .i_mapping = &g_kbase_shmem_as, .i_rdev = 0 };

struct file *shmem_file_setup(const char *name, loff_t size, unsigned long flags)
{
	(void)name;
	(void)size;
	(void)flags;
	struct file *f = (struct file *)calloc(1, sizeof(*f));
	if (!f)
		return ERR_PTR(-ENOMEM);
	f->f_inode = &g_kbase_shmem_inode;
	return f;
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
unsigned int iminor(const struct inode *inode) { return inode ? inode->i_rdev : 0U; }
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
/* kbase_context_get_unmapped_area is now provided by lifted thirdparty/mali_kbase_mmap.c */
int kbase_csf_debugfs_init(struct kbase_device *kbdev) { (void)kbdev; return 0; }
int kbase_csf_fence_timer_debugfs_init(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_csf_fence_timer_debugfs_term(struct kbase_device *kbdev) { (void)kbdev; }
void kbase_debug_assert_register_hook(kbase_debug_assert_hook *func, void *param) { (void)func; (void)param; }
int kbase_device_debugfs_init(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_device_debugfs_term(struct kbase_device *kbdev) { (void)kbdev; }
int kbase_gpu_device_create(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_gpu_device_destroy(struct kbase_device *kbdev) { (void)kbdev; }

#ifdef MALI_KBASE_VARIANT_VX504X08X
int kbase_hwcnt_backend_csf_create(void *if_fw, u32 ring_buf_cnt, void *watchdog, void *out) { (void)if_fw; (void)ring_buf_cnt; (void)watchdog; (void)out; return 0; }
#else
int kbase_hwcnt_backend_csf_create(void *if_fw, u32 ring_buf_cnt, void *watchdog, void *out, u32 timer_interval) { (void)if_fw; (void)ring_buf_cnt; (void)watchdog; (void)out; (void)timer_interval; return 0; }
#endif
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

/* kbase_install_interrupts / kbase_release_interrupts / kbase_synchronize_irqs are now provided by lifted backend/gpu/mali_kbase_irq_linux.c */
#include <linux/interrupt.h>

#define KBASE_KO_MAX_IRQ_HANDLERS 64U

struct kbase_ko_irq_entry {
	bool active;
	unsigned int irq;
	irq_handler_t handler;
	void *dev_id;
	unsigned long flags;
	unsigned long count;
	char name[64];
};

static struct kbase_ko_irq_entry g_kbase_irqs[KBASE_KO_MAX_IRQ_HANDLERS];
static pthread_mutex_t g_kbase_irq_lock = PTHREAD_MUTEX_INITIALIZER;

int request_irq(unsigned int irq, irq_handler_t handler, unsigned long flags,
		const char *name, void *dev)
{
	if (!handler || irq == 0U)
		return -EINVAL;
	pthread_mutex_lock(&g_kbase_irq_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_IRQ_HANDLERS; i++) {
		if (!g_kbase_irqs[i].active) {
			g_kbase_irqs[i].active = true;
			g_kbase_irqs[i].irq = irq;
			g_kbase_irqs[i].handler = handler;
			g_kbase_irqs[i].dev_id = dev;
			g_kbase_irqs[i].flags = flags;
			g_kbase_irqs[i].count = 0;
			snprintf(g_kbase_irqs[i].name, sizeof(g_kbase_irqs[i].name),
				 "%s", name ? name : "mali");
			pthread_mutex_unlock(&g_kbase_irq_lock);
			return 0;
		}
	}
	pthread_mutex_unlock(&g_kbase_irq_lock);
	return -ENOSPC;
}

void free_irq(unsigned int irq, void *dev_id)
{
	pthread_mutex_lock(&g_kbase_irq_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_IRQ_HANDLERS; i++) {
		if (g_kbase_irqs[i].active && g_kbase_irqs[i].irq == irq &&
		    g_kbase_irqs[i].dev_id == dev_id) {
			g_kbase_irqs[i].active = false;
			g_kbase_irqs[i].handler = NULL;
			g_kbase_irqs[i].dev_id = NULL;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_irq_lock);
}

__attribute__((weak)) void synchronize_irq(unsigned int irq)
{
	(void)irq;
	pthread_mutex_lock(&g_kbase_irq_lock);
	pthread_mutex_unlock(&g_kbase_irq_lock);
}

int kbase_ko_irq_raise(unsigned int irq)
{
	irq_handler_t handlers[8];
	void *dev_ids[8];
	uint32_t n = 0;
	pthread_mutex_lock(&g_kbase_irq_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_IRQ_HANDLERS && n < 8U; i++) {
		if (g_kbase_irqs[i].active && g_kbase_irqs[i].irq == irq &&
		    g_kbase_irqs[i].handler) {
			handlers[n] = g_kbase_irqs[i].handler;
			dev_ids[n] = g_kbase_irqs[i].dev_id;
			g_kbase_irqs[i].count++;
			n++;
		}
	}
	pthread_mutex_unlock(&g_kbase_irq_lock);

	int handled = IRQ_NONE;
	for (uint32_t i = 0; i < n; i++) {
		if (handlers[i]((int)irq, dev_ids[i]) == IRQ_HANDLED)
			handled = IRQ_HANDLED;
	}
	return handled;
}

int kbase_ko_irq_is_registered(unsigned int irq)
{
	int found = 0;
	pthread_mutex_lock(&g_kbase_irq_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_IRQ_HANDLERS; i++) {
		if (g_kbase_irqs[i].active && g_kbase_irqs[i].irq == irq) {
			found = 1;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_irq_lock);
	return found;
}

unsigned long kbase_ko_irq_get_count(unsigned int irq)
{
	unsigned long total = 0;
	pthread_mutex_lock(&g_kbase_irq_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_IRQ_HANDLERS; i++) {
		if (g_kbase_irqs[i].active && g_kbase_irqs[i].irq == irq)
			total += g_kbase_irqs[i].count;
	}
	pthread_mutex_unlock(&g_kbase_irq_lock);
	return total;
}
int kbase_ipa_control_init(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_ipa_control_term(struct kbase_device *kbdev) { (void)kbdev; }
int kbase_kinstr_prfcnt_enum_info(void *ctx, void *enum_info) { (void)ctx; (void)enum_info; return -EINVAL; }
int kbase_kinstr_prfcnt_init(void *hvirt, struct kbase_kinstr_prfcnt_context **out) { (void)hvirt; if (out) *out = NULL; return 0; }
int kbase_kinstr_prfcnt_setup(void *ctx, void *setup) { (void)ctx; (void)setup; return -EINVAL; }
void kbase_kinstr_prfcnt_term(void *ctx) { (void)ctx; }
int kbase_ktrace_init(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_ktrace_term(struct kbase_device *kbdev) { (void)kbdev; }
int kbase_timeline_init(struct kbase_timeline **timeline, void *flags) { if (timeline) *timeline = NULL; (void)flags; return 0; }
void kbase_timeline_term(struct kbase_timeline *timeline) { (void)timeline; }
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

/* Multi-page vmap/vunmap backing for lifted CSF user_io / suspend buffers. */
#define KBASE_KO_MAX_VMAPS 1024U
struct kbase_ko_vmap_entry {
	void *va;
	unsigned int count;
	bool is_mmap;
};
static struct kbase_ko_vmap_entry g_kbase_vmaps[KBASE_KO_MAX_VMAPS];
static pthread_mutex_t g_kbase_vmap_lock = PTHREAD_MUTEX_INITIALIZER;

void *kbase_ko_vmap(struct page **pages, unsigned int count,
	   unsigned long flags, unsigned long prot)
{
	(void)flags;
	(void)prot;
	if (!pages || count == 0 || !pages[0])
		return NULL;
	if (count == 1U)
		return pages[0]->va;
	/* Try zero-copy contiguous mmap aliasing into the shared memfd slab. */
	void *buf = NULL;
	bool is_mmap = false;
	void *base = mmap(NULL, (size_t)count * PAGE_SIZE, PROT_NONE,
			  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (base != MAP_FAILED) {
		bool all_ok = true;
		for (unsigned int i = 0; i < count; i++) {
			off_t slab_off = 0;
			int slab_fd = pages[i] ? ukshim_phys_arena_get_slab_fd(pages[i]->phys_addr, &slab_off) : -1;
			if (slab_fd < 0) {
				all_ok = false;
				break;
			}
			void *m = mmap((uint8_t *)base + (size_t)i * PAGE_SIZE, PAGE_SIZE,
				       PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
				       slab_fd, slab_off);
			if (m == MAP_FAILED) {
				all_ok = false;
				break;
			}
		}
		if (all_ok) {
			buf = base;
			is_mmap = true;
		} else {
			syscall(SYS_munmap, base, (size_t)count * PAGE_SIZE);
		}
	}
	if (!buf) {
		buf = calloc((size_t)count, PAGE_SIZE);
		if (!buf)
			return NULL;
		for (unsigned int i = 0; i < count; i++) {
			if (pages[i] && pages[i]->va)
				memcpy((uint8_t *)buf + (size_t)i * PAGE_SIZE, pages[i]->va, PAGE_SIZE);
		}
	}
	pthread_mutex_lock(&g_kbase_vmap_lock);
	for (unsigned int i = 0; i < KBASE_KO_MAX_VMAPS; i++) {
		if (!g_kbase_vmaps[i].va) {
			g_kbase_vmaps[i].va = buf;
			g_kbase_vmaps[i].count = count;
			g_kbase_vmaps[i].is_mmap = is_mmap;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_vmap_lock);
	return buf;
}

void kbase_ko_vunmap(const void *addr)
{
	if (!addr)
		return;
	void *to_free = NULL;
	unsigned int count = 0;
	bool is_mmap = false;
	pthread_mutex_lock(&g_kbase_vmap_lock);
	for (unsigned int i = 0; i < KBASE_KO_MAX_VMAPS; i++) {
		if (g_kbase_vmaps[i].va == addr) {
			to_free = g_kbase_vmaps[i].va;
			count = g_kbase_vmaps[i].count;
			is_mmap = g_kbase_vmaps[i].is_mmap;
			g_kbase_vmaps[i].va = NULL;
			g_kbase_vmaps[i].count = 0;
			g_kbase_vmaps[i].is_mmap = false;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_vmap_lock);
	if (to_free) {
		if (is_mmap)
			syscall(SYS_munmap, to_free, (size_t)count * PAGE_SIZE);
		else
			free(to_free);
	}
}

int kbase_ko_kern_log_enabled(void)
{
	static int cached = -1;
	if (cached < 0) {
		const char *e = getenv("KBASE_EMU_KERN_LOG");
		cached = (e && e[0] && e[0] != '0') ? 1 : 0;
	}
	return cached;
}

void kbase_ko_kern_log(const char *lvl, const char *func, int line, const char *fmt, ...)
{
	va_list ap;
	fprintf(stderr, "[kbase_kern %s] %s:%d: ", lvl ? lvl : "LOG", func ? func : "?", line);
	va_start(ap, fmt);
	vfprintf(stderr, fmt, ap);
	va_end(ap);
	fputc('\n', stderr);
}

/*
 * Thread-local deferred workqueue shim.
 *
 * Linux kernel code frequently calls queue_work() while holding a spinlock
 * (for example kbase_csf_event_signal() holding kctx->csf.event.lock ->
 * event_cqs_callback() -> enqueue_kcpuq_work()). Running work->func()
 * synchronously under a spinlock deadlocks when the worker re-acquires the
 * same lock or mutates a list being iterated. Deferring work until the
 * outermost spin_unlock() exits preserves deterministic synchronous completion
 * before ioctl() returns while avoiding spinlock self-deadlock.
 */
/*
 * Real asynchronous pthread workqueue_struct worker pool (Phase G8).
 * Executing queued work items on dedicated worker threads eliminates spinlock
 * self-deadlock naturally and surfaces real asynchronous races between
 * producer ioctls and background kbase workers.
 */
#define KBASE_KO_WQ_THREADS 2
struct kbase_ko_wq_item {
	struct workqueue_struct *wq;
	struct work_struct *w;
};
struct kbase_ko_wq_worker_state {
	pthread_t tid;
	struct workqueue_struct *running_wq;
	struct work_struct *running_w;
	bool active;
};

static pthread_mutex_t g_wq_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_wq_cond = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_wq_done_cond = PTHREAD_COND_INITIALIZER;
static struct kbase_ko_wq_item *g_wq_items = NULL;
static size_t g_wq_count = 0;
static size_t g_wq_cap = 0;
static struct kbase_ko_wq_worker_state g_wq_workers[KBASE_KO_WQ_THREADS];
static bool g_wq_started = false;
static bool g_wq_stop = false;
static uint64_t g_wq_executed_count = 0;

uint64_t kbase_ko_get_wq_executed_count(void)
{
	return __atomic_load_n(&g_wq_executed_count, __ATOMIC_RELAXED);
}

size_t kbase_ko_get_wq_pending_count(void)
{
	if (pthread_mutex_trylock(&g_wq_mtx) != 0)
		return (size_t)-1;
	size_t n = g_wq_count;
	pthread_mutex_unlock(&g_wq_mtx);
	return n;
}

static bool kbase_ko_wq_item_busy_locked(const struct kbase_ko_wq_item *cand)
{
	for (int i = 0; i < KBASE_KO_WQ_THREADS; i++) {
		if (!g_wq_workers[i].active || !g_wq_workers[i].running_w)
			continue;
		/* Linux workqueue invariant: a work_struct never runs concurrently with itself. */
		if (g_wq_workers[i].running_w == cand->w)
			return true;
		/* Dedicated driver workqueues (kcpu_wq, fw_error_workq, etc.) are ordered. */
		if (cand->wq && cand->wq != system_wq && cand->wq != system_long_wq &&
		    g_wq_workers[i].running_wq == cand->wq)
			return true;
	}
	return false;
}

static void *kbase_ko_wq_worker_fn(void *arg)
{
	int slot = (int)(intptr_t)arg;
	for (;;) {
		pthread_mutex_lock(&g_wq_mtx);
		size_t pick = (size_t)-1;
		while (!g_wq_stop) {
			for (size_t i = 0; i < g_wq_count; i++) {
				if (!kbase_ko_wq_item_busy_locked(&g_wq_items[i])) {
					pick = i;
					break;
				}
			}
			if (pick != (size_t)-1)
				break;
			pthread_cond_wait(&g_wq_cond, &g_wq_mtx);
		}
		if (g_wq_stop) {
			pthread_mutex_unlock(&g_wq_mtx);
			break;
		}
		struct kbase_ko_wq_item item = g_wq_items[pick];
		g_wq_count--;
		if (pick < g_wq_count) {
			memmove(&g_wq_items[pick], &g_wq_items[pick + 1],
				(g_wq_count - pick) * sizeof(g_wq_items[0]));
		}
		void (*fn)(struct work_struct *) = item.w ? item.w->func : NULL;
		g_wq_workers[slot].running_wq = item.wq;
		g_wq_workers[slot].running_w = item.w;
		pthread_mutex_unlock(&g_wq_mtx);

		if (item.w && fn)
			fn(item.w);
		__atomic_add_fetch(&g_wq_executed_count, 1, __ATOMIC_RELAXED);

		pthread_mutex_lock(&g_wq_mtx);
		g_wq_workers[slot].running_wq = NULL;
		g_wq_workers[slot].running_w = NULL;
		pthread_cond_broadcast(&g_wq_done_cond);
		pthread_cond_broadcast(&g_wq_cond);
		pthread_mutex_unlock(&g_wq_mtx);
	}
	return NULL;
}

static void kbase_ko_wq_ensure_started_locked(void)
{
	if (g_wq_started || g_wq_stop)
		return;
	g_wq_started = true;
	for (int i = 0; i < KBASE_KO_WQ_THREADS; i++) {
		g_wq_workers[i].running_wq = NULL;
		g_wq_workers[i].running_w = NULL;
		if (pthread_create(&g_wq_workers[i].tid, NULL, kbase_ko_wq_worker_fn,
				   (void *)(intptr_t)i) == 0) {
			g_wq_workers[i].active = true;
		}
	}
}

__attribute__((destructor)) static void kbase_ko_wq_pool_fini(void)
{
	pthread_t tids[KBASE_KO_WQ_THREADS];
	bool active[KBASE_KO_WQ_THREADS];
	pthread_mutex_lock(&g_wq_mtx);
	g_wq_stop = true;
	for (int i = 0; i < KBASE_KO_WQ_THREADS; i++) {
		tids[i] = g_wq_workers[i].tid;
		active[i] = g_wq_workers[i].active;
		g_wq_workers[i].active = false;
	}
	pthread_cond_broadcast(&g_wq_cond);
	pthread_mutex_unlock(&g_wq_mtx);

	for (int i = 0; i < KBASE_KO_WQ_THREADS; i++) {
		if (active[i])
			pthread_join(tids[i], NULL);
	}
	pthread_mutex_lock(&g_wq_mtx);
	free(g_wq_items);
	g_wq_items = NULL;
	g_wq_count = 0;
	g_wq_cap = 0;
	pthread_mutex_unlock(&g_wq_mtx);
}

static bool kbase_ko_wq_has_work_locked(struct workqueue_struct *wq, pthread_t self)
{
	for (size_t i = 0; i < g_wq_count; i++) {
		if (!wq || g_wq_items[i].wq == wq)
			return true;
	}
	for (int i = 0; i < KBASE_KO_WQ_THREADS; i++) {
		if (!g_wq_workers[i].active || !g_wq_workers[i].running_w)
			continue;
		if (pthread_equal(g_wq_workers[i].tid, self))
			continue;
		if (!wq || g_wq_workers[i].running_wq == wq)
			return true;
	}
	return false;
}

static void kbase_ko_wq_flush_pool(struct workqueue_struct *wq)
{
	pthread_t self = pthread_self();
	pthread_mutex_lock(&g_wq_mtx);
	while (g_wq_started && !g_wq_stop && kbase_ko_wq_has_work_locked(wq, self))
		pthread_cond_wait(&g_wq_done_cond, &g_wq_mtx);
	pthread_mutex_unlock(&g_wq_mtx);
}

static void kbase_ko_wq_quiesce_range(const void *base, size_t len)
{
	if (!base || len == 0)
		return;
	uintptr_t lo = (uintptr_t)base;
	uintptr_t hi = lo + len;
	pthread_t self = pthread_self();
	pthread_mutex_lock(&g_wq_mtx);
	for (size_t i = 0; i < g_wq_count; ) {
		uintptr_t p = (uintptr_t)g_wq_items[i].w;
		if (p >= lo && p < hi) {
			g_wq_count--;
			if (i < g_wq_count) {
				memmove(&g_wq_items[i], &g_wq_items[i + 1],
					(g_wq_count - i) * sizeof(g_wq_items[0]));
			}
		} else {
			i++;
		}
	}
	for (;;) {
		bool running_in_range = false;
		for (int i = 0; i < KBASE_KO_WQ_THREADS; i++) {
			if (!g_wq_workers[i].active || !g_wq_workers[i].running_w)
				continue;
			if (pthread_equal(g_wq_workers[i].tid, self))
				continue;
			uintptr_t rp = (uintptr_t)g_wq_workers[i].running_w;
			if (rp >= lo && rp < hi) {
				running_in_range = true;
				break;
			}
		}
		if (!running_in_range)
			break;
		pthread_cond_wait(&g_wq_done_cond, &g_wq_mtx);
	}
	pthread_mutex_unlock(&g_wq_mtx);
}

void kbase_ko_spinlock_enter(void)
{
}

void kbase_ko_spinlock_exit(void)
{
}

bool kbase_ko_queue_work_on(struct workqueue_struct *wq, struct work_struct *w)
{
	if (!w || !w->func)
		return false;
	pthread_mutex_lock(&g_wq_mtx);
	if (g_wq_stop) {
		pthread_mutex_unlock(&g_wq_mtx);
		return false;
	}
	kbase_ko_wq_ensure_started_locked();
	for (size_t i = 0; i < g_wq_count; i++) {
		if (g_wq_items[i].w == w) {
			pthread_mutex_unlock(&g_wq_mtx);
			return false;
		}
	}
	if (g_wq_count == g_wq_cap) {
		size_t new_cap = g_wq_cap ? g_wq_cap * 2 : 64;
		struct kbase_ko_wq_item *grown = (struct kbase_ko_wq_item *)realloc(
			g_wq_items, new_cap * sizeof(*grown));
		if (!grown) {
			pthread_mutex_unlock(&g_wq_mtx);
			return false;
		}
		g_wq_items = grown;
		g_wq_cap = new_cap;
	}
	g_wq_items[g_wq_count].wq = wq;
	g_wq_items[g_wq_count].w = w;
	g_wq_count++;
	pthread_cond_signal(&g_wq_cond);
	pthread_mutex_unlock(&g_wq_mtx);
	return true;
}

bool kbase_ko_queue_work(struct work_struct *w)
{
	return kbase_ko_queue_work_on(system_wq, w);
}

bool kbase_ko_flush_work(struct work_struct *w)
{
	if (!w)
		return false;
	pthread_t self = pthread_self();
	bool waited = false;
	pthread_mutex_lock(&g_wq_mtx);
	for (;;) {
		bool found = false;
		for (size_t i = 0; i < g_wq_count; i++) {
			if (g_wq_items[i].w == w) {
				found = true;
				break;
			}
		}
		if (!found) {
			for (int i = 0; i < KBASE_KO_WQ_THREADS; i++) {
				if (g_wq_workers[i].active &&
				    g_wq_workers[i].running_w == w &&
				    !pthread_equal(g_wq_workers[i].tid, self)) {
					found = true;
					break;
				}
			}
		}
		if (!found || g_wq_stop)
			break;
		waited = true;
		pthread_cond_wait(&g_wq_done_cond, &g_wq_mtx);
	}
	pthread_mutex_unlock(&g_wq_mtx);
	return waited;
}

bool kbase_ko_cancel_work_sync(struct work_struct *w)
{
	if (!w)
		return false;
	pthread_t self = pthread_self();
	bool was_pending = false;
	pthread_mutex_lock(&g_wq_mtx);
	for (size_t i = 0; i < g_wq_count; i++) {
		if (g_wq_items[i].w == w) {
			g_wq_count--;
			if (i < g_wq_count) {
				memmove(&g_wq_items[i], &g_wq_items[i + 1],
					(g_wq_count - i) * sizeof(g_wq_items[0]));
			}
			was_pending = true;
			break;
		}
	}
	for (;;) {
		bool running = false;
		for (int i = 0; i < KBASE_KO_WQ_THREADS; i++) {
			if (g_wq_workers[i].active &&
			    g_wq_workers[i].running_w == w &&
			    !pthread_equal(g_wq_workers[i].tid, self)) {
				running = true;
				break;
			}
		}
		if (!running || g_wq_stop)
			break;
		pthread_cond_wait(&g_wq_done_cond, &g_wq_mtx);
	}
	pthread_mutex_unlock(&g_wq_mtx);
	return was_pending;
}

void kbase_csf_tl_reader_reset(struct kbase_csf_tl_reader *self)
{
	(void)self;
}

static FILE *kbase_ko_open_fw_file(const char *name)
{
	if (!name || !name[0])
		return NULL;
	char path[1024];
	const char *env_dirs[] = {
		getenv("KBASE_EMU_FW_DIR"),
		getenv("PANTHOR_EMU_FW_DIR"),
	};
	for (size_t i = 0; i < sizeof(env_dirs) / sizeof(env_dirs[0]); i++) {
		if (env_dirs[i] && env_dirs[i][0]) {
			snprintf(path, sizeof(path), "%s/%s", env_dirs[i], name);
			FILE *fp = fopen(path, "rb");
			if (fp)
				return fp;
		}
	}
	const char *rel_dirs[] = {
		"firmware",
		"../firmware",
		"../../firmware",
		"../../../firmware",
		"../../../../firmware",
	};
	for (size_t i = 0; i < sizeof(rel_dirs) / sizeof(rel_dirs[0]); i++) {
		snprintf(path, sizeof(path), "%s/%s", rel_dirs[i], name);
		FILE *fp = fopen(path, "rb");
		if (fp)
			return fp;
	}
	/* Source-tree-relative fallback derived from __FILE__ (mali_kbase_ko/src/...) */
	const char *src_file = __FILE__;
	const char *marker = strstr(src_file, "/mali_kbase_ko/");
	if (marker) {
		size_t root_len = (size_t)(marker - src_file);
		if (root_len + strlen(name) + 16U < sizeof(path)) {
			memcpy(path, src_file, root_len);
			snprintf(path + root_len, sizeof(path) - root_len, "/firmware/%s", name);
			FILE *fp = fopen(path, "rb");
			if (fp)
				return fp;
		}
	}
	return NULL;
}

int request_firmware(const struct firmware **fw_out, const char *name, struct device *dev)
{
	(void)dev;
	if (!fw_out || !name)
		return -EINVAL;
	*fw_out = NULL;
	FILE *fp = kbase_ko_open_fw_file(name);
	if (!fp)
		return -ENOENT;
	if (fseek(fp, 0, SEEK_END) != 0) {
		fclose(fp);
		return -EIO;
	}
	long fsz = ftell(fp);
	if (fsz <= 0 || fseek(fp, 0, SEEK_SET) != 0) {
		fclose(fp);
		return -EIO;
	}
	u8 *buf = (u8 *)malloc((size_t)fsz);
	if (!buf) {
		fclose(fp);
		return -ENOMEM;
	}
	if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
		free(buf);
		fclose(fp);
		return -EIO;
	}
	fclose(fp);
	struct firmware *fw = (struct firmware *)calloc(1, sizeof(*fw));
	if (!fw) {
		free(buf);
		return -ENOMEM;
	}
	fw->size = (size_t)fsz;
	fw->data = buf;
	*fw_out = fw;
	return 0;
}

void release_firmware(const struct firmware *fw)
{
	if (!fw)
		return;
	free((void *)fw->data);
	free((void *)fw);
}

/* kbase_csf_firmware_core_dump_{entry_parse,init} are lifted from upstream csf/mali_kbase_csf_firmware_core_dump.c. */

#ifndef MALI_KBASE_VARIANT_VX504X08X
void kbase_csf_fw_io_mock_fw_global_write(struct kbase_csf_fw_io *fw_io, u32 offset, u32 value)
{
	if (fw_io && fw_io->pages.output)
		*(volatile u32 *)((u8 *)fw_io->pages.output + offset) = value;
}

void kbase_csf_fw_io_mock_fw_group_write(struct kbase_csf_fw_io *fw_io, u32 group, u32 offset, u32 value)
{
	if (fw_io && fw_io->pages.groups_pages && fw_io->pages.groups_pages[group].output)
		*(volatile u32 *)((u8 *)fw_io->pages.groups_pages[group].output + offset) = value;
}

void kbase_csf_fw_io_mock_fw_stream_write(struct kbase_csf_fw_io *fw_io, u32 group, u32 stream, u32 offset, u32 value)
{
	if (fw_io && fw_io->pages.groups_pages && fw_io->pages.groups_pages[group].streams_pages &&
	    fw_io->pages.groups_pages[group].streams_pages[stream].output)
		*(volatile u32 *)((u8 *)fw_io->pages.groups_pages[group].streams_pages[stream].output + offset) = value;
}
#endif
