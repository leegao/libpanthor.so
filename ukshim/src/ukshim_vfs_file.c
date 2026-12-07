/* SPDX-License-Identifier: MIT */
/*
 * Minimal userspace VFS struct file / anon_inode / fd-table backing
 * unmodified upstream drivers/dma-buf/sync_file.c (and future DRM core files).
 */
#include <linux/file.h>
#include <linux/anon_inodes.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>

#define UKSHIM_VFS_MAX_FDS 512U

struct ukshim_vfs_slot {
	bool active;
	int fd;
	struct file *file;
};

static pthread_mutex_t g_vfs_lock = PTHREAD_MUTEX_INITIALIZER;
static struct ukshim_vfs_slot g_vfs_slots[UKSHIM_VFS_MAX_FDS];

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
	for (u32 i = 0; i < UKSHIM_VFS_MAX_FDS; i++) {
		if (!g_vfs_slots[i].active) {
			g_vfs_slots[i].active = true;
			g_vfs_slots[i].fd = (int)fd;
			g_vfs_slots[i].file = file;
			file->ukshim_fd = (int)fd;
			break;
		}
	}
	pthread_mutex_unlock(&g_vfs_lock);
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
			break;
		}
	}
	pthread_mutex_unlock(&g_vfs_lock);
	if (filp)
		fput(filp);
}
