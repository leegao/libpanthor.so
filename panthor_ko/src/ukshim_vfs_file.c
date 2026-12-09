/* SPDX-License-Identifier: MIT */
/*
 * Minimal userspace VFS struct file / anon_inode / fd-table backing
 * unmodified upstream drivers/dma-buf/sync_file.c and drivers/gpu/drm/drm_syncobj.c.
 */
#include <linux/file.h>
#include <linux/anon_inodes.h>
#include <linux/sync_file.h>
#include <linux/dma-fence.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <unistd.h>

#define UKSHIM_VFS_MAX_FDS 512U

struct ukshim_vfs_slot {
	bool active;
	int fd;
	struct file *file;
	bool is_sync_file;
};

static pthread_mutex_t g_vfs_lock = PTHREAD_MUTEX_INITIALIZER;
static struct ukshim_vfs_slot g_vfs_slots[UKSHIM_VFS_MAX_FDS];

struct ukshim_vfs_syncfile_cb {
	struct dma_fence_cb cb;
	int dup_fd;
};

static void ukshim_vfs_syncfile_signal_cb(struct dma_fence *fence, struct dma_fence_cb *cb)
{
	(void)fence;
	struct ukshim_vfs_syncfile_cb *scb = container_of(cb, struct ukshim_vfs_syncfile_cb, cb);
	if (scb->dup_fd >= 0) {
		uint64_t one = 1;
		ssize_t r = write(scb->dup_fd, &one, sizeof(one));
		(void)r;
		(void)syscall(SYS_close, scb->dup_fd);
	}
	free(scb);
}

struct file *anon_inode_getfile(const char *name,
				const struct file_operations *fops,
				void *priv, int flags)
{
	(void)name;
	(void)flags;
	struct file *filp = (struct file *)calloc(1, sizeof(*filp));
	if (!filp)
		return ERR_PTR(-ENOMEM);
	filp->f_op = fops;
	filp->private_data = priv;
	atomic_set(&filp->f_count, 1);
	filp->ukshim_fd = -1;
	return filp;
}

int get_unused_fd_flags(unsigned int flags)
{
	int eflags = EFD_NONBLOCK;
	if (flags & O_CLOEXEC)
		eflags |= EFD_CLOEXEC;
	int fd = eventfd(0, eflags);
	if (fd < 0)
		return -errno;
	return fd;
}

void fd_install(unsigned int fd, struct file *file)
{
	if (!file)
		return;
	pthread_mutex_lock(&g_vfs_lock);
	int slot = -1;
	for (u32 i = 0; i < UKSHIM_VFS_MAX_FDS; i++) {
		if (g_vfs_slots[i].active && g_vfs_slots[i].fd == (int)fd) {
			slot = (int)i;
			break;
		}
		if (slot < 0 && !g_vfs_slots[i].active)
			slot = (int)i;
	}
	if (slot >= 0) {
		g_vfs_slots[slot].active = true;
		g_vfs_slots[slot].fd = (int)fd;
		g_vfs_slots[slot].file = file;
		g_vfs_slots[slot].is_sync_file = false;
		file->ukshim_fd = (int)fd;
	}
	pthread_mutex_unlock(&g_vfs_lock);

	/* If this fd backs a lifted sync_file, wire its dma_fence to signal the eventfd
	 * so standard POSIX poll(fd, POLLIN) wakes up when the GPU fence completes. */
	struct dma_fence *sf_fence = sync_file_get_fence((int)fd);
	if (sf_fence) {
		pthread_mutex_lock(&g_vfs_lock);
		if (slot >= 0 && g_vfs_slots[slot].active && g_vfs_slots[slot].fd == (int)fd)
			g_vfs_slots[slot].is_sync_file = true;
		pthread_mutex_unlock(&g_vfs_lock);

		if (dma_fence_is_signaled(sf_fence)) {
			uint64_t one = 1;
			ssize_t r = write((int)fd, &one, sizeof(one));
			(void)r;
		} else {
			int dfd = (int)syscall(SYS_dup, (int)fd);
			if (dfd >= 0) {
				struct ukshim_vfs_syncfile_cb *scb =
					(struct ukshim_vfs_syncfile_cb *)calloc(1, sizeof(*scb));
				if (scb) {
					scb->dup_fd = dfd;
					if (dma_fence_add_callback(sf_fence, &scb->cb,
								   ukshim_vfs_syncfile_signal_cb) != 0) {
						uint64_t one = 1;
						ssize_t r = write(dfd, &one, sizeof(one));
						(void)r;
						(void)syscall(SYS_close, dfd);
						free(scb);
					}
				} else {
					(void)syscall(SYS_close, dfd);
				}
			}
		}
		dma_fence_put(sf_fence);
	}
}

void put_unused_fd(unsigned int fd)
{
	close((int)fd);
}

struct file *fget(unsigned int fd)
{
	struct file *out = NULL;
	pthread_mutex_lock(&g_vfs_lock);
	for (u32 i = 0; i < UKSHIM_VFS_MAX_FDS; i++) {
		if (g_vfs_slots[i].active && g_vfs_slots[i].fd == (int)fd && g_vfs_slots[i].file) {
			out = g_vfs_slots[i].file;
			atomic_inc(&out->f_count);
			break;
		}
	}
	pthread_mutex_unlock(&g_vfs_lock);
	return out;
}

void fput(struct file *file)
{
	if (!file)
		return;
	if (atomic_dec_and_test(&file->f_count)) {
		if (file->f_op && file->f_op->release) {
			struct inode dummy = { 0 };
			file->f_op->release(&dummy, file);
		}
		free(file);
	}
}

bool ukshim_vfs_is_sync_file_fd(int fd)
{
	if (fd < 0)
		return false;
	bool found = false;
	pthread_mutex_lock(&g_vfs_lock);
	for (u32 i = 0; i < UKSHIM_VFS_MAX_FDS; i++) {
		if (g_vfs_slots[i].active && g_vfs_slots[i].fd == fd && g_vfs_slots[i].is_sync_file) {
			found = true;
			break;
		}
	}
	pthread_mutex_unlock(&g_vfs_lock);
	return found;
}

void ukshim_vfs_notify_fd_closed(int fd)
{
	if (fd < 0)
		return;
	struct file *filp = NULL;
	pthread_mutex_lock(&g_vfs_lock);
	for (u32 i = 0; i < UKSHIM_VFS_MAX_FDS; i++) {
		if (g_vfs_slots[i].active && g_vfs_slots[i].fd == fd) {
			filp = g_vfs_slots[i].file;
			g_vfs_slots[i].active = false;
			g_vfs_slots[i].file = NULL;
			g_vfs_slots[i].is_sync_file = false;
			break;
		}
	}
	pthread_mutex_unlock(&g_vfs_lock);
	if (filp)
		fput(filp);
}

void ukshim_vfs_notify_fd_dup(int oldfd, int newfd)
{
	if (oldfd < 0 || newfd < 0 || oldfd == newfd)
		return;
	struct file *replaced = NULL;
	pthread_mutex_lock(&g_vfs_lock);
	int src_idx = -1;
	int dst_idx = -1;
	int free_idx = -1;
	for (u32 i = 0; i < UKSHIM_VFS_MAX_FDS; i++) {
		if (g_vfs_slots[i].active) {
			if (g_vfs_slots[i].fd == oldfd)
				src_idx = (int)i;
			if (g_vfs_slots[i].fd == newfd)
				dst_idx = (int)i;
		} else if (free_idx < 0) {
			free_idx = (int)i;
		}
	}
	if (dst_idx >= 0) {
		replaced = g_vfs_slots[dst_idx].file;
		g_vfs_slots[dst_idx].active = false;
		g_vfs_slots[dst_idx].file = NULL;
		g_vfs_slots[dst_idx].is_sync_file = false;
		if (free_idx < 0)
			free_idx = dst_idx;
	}
	if (src_idx >= 0 && g_vfs_slots[src_idx].file && free_idx >= 0) {
		struct file *filp = g_vfs_slots[src_idx].file;
		atomic_inc(&filp->f_count);
		g_vfs_slots[free_idx].active = true;
		g_vfs_slots[free_idx].fd = newfd;
		g_vfs_slots[free_idx].file = filp;
		g_vfs_slots[free_idx].is_sync_file = g_vfs_slots[src_idx].is_sync_file;
	}
	pthread_mutex_unlock(&g_vfs_lock);
	if (replaced)
		fput(replaced);
}
