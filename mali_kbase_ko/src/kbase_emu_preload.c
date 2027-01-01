#define _GNU_SOURCE
#include "kbase_ko_host_abi.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/ioctl.h>
#include <linux/sync_file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <dirent.h>
#include <execinfo.h>
#include <signal.h>
#include <stdatomic.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define KBASE_FD_BASE 10000
#define KBASE_MAX_FDS 64

extern void ukshim_vfs_notify_fd_closed(int fd) __attribute__((weak));
extern void ukshim_vfs_notify_fd_dup(int oldfd, int newfd) __attribute__((weak));
extern int kbase_ko_dmabuf_ioctl(int fd, unsigned long req, void *arg);
extern void kbase_ko_install_sigsegv_handler(void);
extern bool ukshim_phys_is_in_slab(const void *host_va);

struct kbase_fd_ref {
	struct kbase_ko_context *ctx;
	int refcount;
};

static pthread_mutex_t g_preload_lock = PTHREAD_MUTEX_INITIALIZER;
static struct kbase_ko_device *g_dev = NULL;
static struct kbase_fd_ref *g_fds[KBASE_MAX_FDS];
static _Atomic uint64_t g_kbase_ioctl_count = 0;
static void kbase_hang_watchdog_maybe_start_locked(void);

static bool is_mali_path(const char *path)
{
	if (!path)
		return false;
	return strcmp(path, "/dev/mali0") == 0 || strcmp(path, "/dev/mali") == 0;
}

static bool is_mali_fd_num(int fd)
{
	return fd >= KBASE_FD_BASE && fd < KBASE_FD_BASE + KBASE_MAX_FDS;
}

static struct kbase_ko_context *fd_to_ctx(int fd)
{
	if (!is_mali_fd_num(fd))
		return NULL;
	pthread_mutex_lock(&g_preload_lock);
	struct kbase_fd_ref *r = g_fds[fd - KBASE_FD_BASE];
	struct kbase_ko_context *c = r ? r->ctx : NULL;
	pthread_mutex_unlock(&g_preload_lock);
	return c;
}

static int alloc_mali_fd(void)
{
	pthread_mutex_lock(&g_preload_lock);
	if (!g_dev)
		g_dev = kbase_ko_device_create(NULL);
	if (g_dev)
		kbase_hang_watchdog_maybe_start_locked();
	int slot = -1;
	for (int i = 0; i < KBASE_MAX_FDS; i++) {
		if (!g_fds[i]) {
			slot = i;
			break;
		}
	}
	if (slot < 0 || !g_dev) {
		pthread_mutex_unlock(&g_preload_lock);
		errno = EMFILE;
		return -1;
	}
	struct kbase_ko_context *ctx = kbase_ko_open(g_dev);
	struct kbase_fd_ref *ref = ctx ? (struct kbase_fd_ref *)calloc(1, sizeof(*ref)) : NULL;
	if (!ctx || !ref) {
		if (ctx)
			kbase_ko_close(ctx);
		free(ref);
		pthread_mutex_unlock(&g_preload_lock);
		errno = ENOMEM;
		return -1;
	}
	ref->ctx = ctx;
	ref->refcount = 1;
	g_fds[slot] = ref;
	pthread_mutex_unlock(&g_preload_lock);
	if (getenv("KBASE_EMU_DEBUG"))
		fprintf(stderr, "[mali_kbase_emu] open(/dev/mali0) -> %d\n", KBASE_FD_BASE + slot);
	return KBASE_FD_BASE + slot;
}

static int dup_mali_fd(int oldfd, int target_fd)
{
	if (!is_mali_fd_num(oldfd)) {
		errno = EBADF;
		return -1;
	}
	struct kbase_ko_context *to_close = NULL;
	pthread_mutex_lock(&g_preload_lock);
	struct kbase_fd_ref *src = g_fds[oldfd - KBASE_FD_BASE];
	if (!src) {
		pthread_mutex_unlock(&g_preload_lock);
		errno = EBADF;
		return -1;
	}
	if (target_fd == oldfd) {
		pthread_mutex_unlock(&g_preload_lock);
		return target_fd;
	}
	int dst_slot = -1;
	if (target_fd >= 0) {
		if (!is_mali_fd_num(target_fd)) {
			pthread_mutex_unlock(&g_preload_lock);
			errno = EBADF;
			return -1;
		}
		dst_slot = target_fd - KBASE_FD_BASE;
		struct kbase_fd_ref *old_dst = g_fds[dst_slot];
		if (old_dst) {
			old_dst->refcount--;
			if (old_dst->refcount <= 0) {
				to_close = old_dst->ctx;
				free(old_dst);
			}
			g_fds[dst_slot] = NULL;
		}
	} else {
		for (int i = 0; i < KBASE_MAX_FDS; i++) {
			if (!g_fds[i]) {
				dst_slot = i;
				break;
			}
		}
		if (dst_slot < 0) {
			pthread_mutex_unlock(&g_preload_lock);
			errno = EMFILE;
			return -1;
		}
	}
	src->refcount++;
	g_fds[dst_slot] = src;
	pthread_mutex_unlock(&g_preload_lock);
	if (to_close)
		kbase_ko_close(to_close);
	return KBASE_FD_BASE + dst_slot;
}

int open(const char *pathname, int flags, ...)
{
	mode_t mode = 0;
	if (flags & O_CREAT) {
		va_list ap;
		va_start(ap, flags);
		mode = (mode_t)va_arg(ap, int);
		va_end(ap);
	}
	if (is_mali_path(pathname))
		return alloc_mali_fd();
	static int (*real_open)(const char *, int, ...) = NULL;
	if (!real_open)
		real_open = (int (*)(const char *, int, ...))dlsym(RTLD_NEXT, "open");
	return (flags & O_CREAT) ? real_open(pathname, flags, mode) : real_open(pathname, flags);
}

int open64(const char *pathname, int flags, ...)
{
	mode_t mode = 0;
	if (flags & O_CREAT) {
		va_list ap;
		va_start(ap, flags);
		mode = (mode_t)va_arg(ap, int);
		va_end(ap);
	}
	if (is_mali_path(pathname))
		return alloc_mali_fd();
	static int (*real_open64)(const char *, int, ...) = NULL;
	if (!real_open64)
		real_open64 = (int (*)(const char *, int, ...))dlsym(RTLD_NEXT, "open64");
	return (flags & O_CREAT) ? real_open64(pathname, flags, mode) : real_open64(pathname, flags);
}

int openat(int dirfd, const char *pathname, int flags, ...)
{
	mode_t mode = 0;
	if (flags & O_CREAT) {
		va_list ap;
		va_start(ap, flags);
		mode = (mode_t)va_arg(ap, int);
		va_end(ap);
	}
	if (is_mali_path(pathname))
		return alloc_mali_fd();
	static int (*real_openat)(int, const char *, int, ...) = NULL;
	if (!real_openat)
		real_openat = (int (*)(int, const char *, int, ...))dlsym(RTLD_NEXT, "openat");
	return (flags & O_CREAT) ? real_openat(dirfd, pathname, flags, mode)
				 : real_openat(dirfd, pathname, flags);
}

int openat64(int dirfd, const char *pathname, int flags, ...)
{
	mode_t mode = 0;
	if (flags & O_CREAT) {
		va_list ap;
		va_start(ap, flags);
		mode = (mode_t)va_arg(ap, int);
		va_end(ap);
	}
	if (is_mali_path(pathname))
		return alloc_mali_fd();
	static int (*real_openat64)(int, const char *, int, ...) = NULL;
	if (!real_openat64)
		real_openat64 = (int (*)(int, const char *, int, ...))dlsym(RTLD_NEXT, "openat64");
	if (!real_openat64)
		real_openat64 = (int (*)(int, const char *, int, ...))dlsym(RTLD_NEXT, "openat");
	return (flags & O_CREAT) ? real_openat64(dirfd, pathname, flags, mode)
				 : real_openat64(dirfd, pathname, flags);
}

int close(int fd)
{
	if (is_mali_fd_num(fd)) {
		struct kbase_ko_context *to_close = NULL;
		pthread_mutex_lock(&g_preload_lock);
		struct kbase_fd_ref *ref = g_fds[fd - KBASE_FD_BASE];
		g_fds[fd - KBASE_FD_BASE] = NULL;
		if (ref) {
			ref->refcount--;
			if (ref->refcount <= 0) {
				to_close = ref->ctx;
				free(ref);
			}
		}
		pthread_mutex_unlock(&g_preload_lock);
		if (to_close)
			kbase_ko_close(to_close);
		return 0;
	}
	kbase_ko_sync_file_notify_close(fd);
	if (ukshim_vfs_notify_fd_closed)
		ukshim_vfs_notify_fd_closed(fd);
	static int (*real_close)(int) = NULL;
	if (!real_close)
		real_close = (int (*)(int))dlsym(RTLD_NEXT, "close");
	return real_close(fd);
}

int dup(int oldfd)
{
	if (is_mali_fd_num(oldfd))
		return dup_mali_fd(oldfd, -1);
	static int (*real_dup)(int) = NULL;
	if (!real_dup)
		real_dup = (int (*)(int))dlsym(RTLD_NEXT, "dup");
	int newfd = real_dup(oldfd);
	if (newfd >= 0) {
		kbase_ko_sync_file_notify_dup(oldfd, newfd);
		if (ukshim_vfs_notify_fd_dup)
			ukshim_vfs_notify_fd_dup(oldfd, newfd);
	}
	return newfd;
}

int dup2(int oldfd, int newfd)
{
	if (is_mali_fd_num(oldfd))
		return dup_mali_fd(oldfd, newfd);
	static int (*real_dup2)(int, int) = NULL;
	if (!real_dup2)
		real_dup2 = (int (*)(int, int))dlsym(RTLD_NEXT, "dup2");
	int r = real_dup2(oldfd, newfd);
	if (r >= 0 && oldfd != r) {
		kbase_ko_sync_file_notify_dup(oldfd, r);
		if (ukshim_vfs_notify_fd_dup)
			ukshim_vfs_notify_fd_dup(oldfd, r);
	}
	return r;
}

int dup3(int oldfd, int newfd, int flags)
{
	if (is_mali_fd_num(oldfd)) {
		if (oldfd == newfd) {
			errno = EINVAL;
			return -1;
		}
		return dup_mali_fd(oldfd, newfd);
	}
	static int (*real_dup3)(int, int, int) = NULL;
	if (!real_dup3)
		real_dup3 = (int (*)(int, int, int))dlsym(RTLD_NEXT, "dup3");
	int r = real_dup3 ? real_dup3(oldfd, newfd, flags) : -1;
	if (r >= 0 && oldfd != r) {
		kbase_ko_sync_file_notify_dup(oldfd, r);
		if (ukshim_vfs_notify_fd_dup)
			ukshim_vfs_notify_fd_dup(oldfd, r);
	}
	return r;
}

int fcntl(int fd, int cmd, ...)
{
	va_list ap;
	va_start(ap, cmd);
	unsigned long arg = va_arg(ap, unsigned long);
	va_end(ap);
	if (is_mali_fd_num(fd)) {
		if (cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC)
			return dup_mali_fd(fd, -1);
		if (cmd == F_GETFD || cmd == F_GETFL)
			return 0;
		return 0;
	}
	static int (*real_fcntl)(int, int, ...) = NULL;
	if (!real_fcntl)
		real_fcntl = (int (*)(int, int, ...))dlsym(RTLD_NEXT, "fcntl");
	int r = real_fcntl(fd, cmd, arg);
	if ((cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) && r >= 0) {
		kbase_ko_sync_file_notify_dup(fd, r);
		if (ukshim_vfs_notify_fd_dup)
			ukshim_vfs_notify_fd_dup(fd, r);
	}
	return r;
}

int fcntl64(int fd, int cmd, ...)
{
	va_list ap;
	va_start(ap, cmd);
	unsigned long arg = va_arg(ap, unsigned long);
	va_end(ap);
	if (is_mali_fd_num(fd)) {
		if (cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC)
			return dup_mali_fd(fd, -1);
		if (cmd == F_GETFD || cmd == F_GETFL)
			return 0;
		return 0;
	}
	static int (*real_fcntl64)(int, int, ...) = NULL;
	if (!real_fcntl64)
		real_fcntl64 = (int (*)(int, int, ...))dlsym(RTLD_NEXT, "fcntl64");
	if (!real_fcntl64)
		real_fcntl64 = (int (*)(int, int, ...))dlsym(RTLD_NEXT, "fcntl");
	int r = real_fcntl64(fd, cmd, arg);
	if ((cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) && r >= 0) {
		kbase_ko_sync_file_notify_dup(fd, r);
		if (ukshim_vfs_notify_fd_dup)
			ukshim_vfs_notify_fd_dup(fd, r);
	}
	return r;
}

int ioctl(int fd, unsigned long request, ...)
{
	va_list ap;
	va_start(ap, request);
	void *arg = va_arg(ap, void *);
	va_end(ap);

	struct kbase_ko_context *c = fd_to_ctx(fd);
	if (c) {
		atomic_fetch_add(&g_kbase_ioctl_count, 1);
		int rc = kbase_ko_ioctl(c, request, arg);
		if (getenv("KBASE_EMU_DEBUG"))
			fprintf(stderr, "[mali_kbase_emu] ioctl(fd=%d, req=0x%lx) -> %d\n", fd, request, rc);
		if (rc < 0) {
			errno = -rc;
			return -1;
		}
		return rc;
	}
	if (_IOC_TYPE(request) == SYNC_IOC_MAGIC) {
		int src = kbase_ko_sync_file_ioctl(fd, request, arg);
		if (src != -ENOTTY) {
			if (src < 0) {
				errno = -src;
				return -1;
			}
			return src;
		}
	}
	if (_IOC_TYPE(request) == 'b') {
		int drc = kbase_ko_dmabuf_ioctl(fd, request, arg);
		if (drc != -ENOTTY) {
			if (drc < 0) {
				errno = -drc;
				return -1;
			}
			return drc;
		}
	}
	static int (*real_ioctl)(int, unsigned long, ...) = NULL;
	if (!real_ioctl)
		real_ioctl = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
	int r = real_ioctl(fd, request, arg);
	if (r < 0 && _IOC_TYPE(request) == 'b' && _IOC_NR(request) == 0 &&
	    (errno == ENOTTY || errno == EINVAL)) {
		struct stat st_buf;
		if (fstat(fd, &st_buf) == 0 && S_ISREG(st_buf.st_mode)) {
			errno = 0;
			return 0;
		}
	}
	return r;
}

void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset)
{
	struct kbase_ko_context *c = fd_to_ctx(fd);
	if (c) {
		void *r = kbase_ko_mmap(c, addr, length, prot, flags, offset);
		if (getenv("KBASE_EMU_DEBUG")) fprintf(stderr, "[mali_kbase_emu] mmap(fd=%d, len=%zu, off=0x%lx) -> %p\n", fd, length, (unsigned long)offset, r);
		return r;
	}
	static void *(*real_mmap)(void *, size_t, int, int, int, off_t) = NULL;
	if (!real_mmap)
		real_mmap = (void *(*)(void *, size_t, int, int, int, off_t))dlsym(RTLD_NEXT, "mmap");
	return real_mmap(addr, length, prot, flags, fd, offset);
}

void *mmap64(void *addr, size_t length, int prot, int flags, int fd, off64_t offset)
{
	struct kbase_ko_context *c = fd_to_ctx(fd);
	if (c)
		return kbase_ko_mmap(c, addr, length, prot, flags, (off_t)offset);
	static void *(*real_mmap64)(void *, size_t, int, int, int, off64_t) = NULL;
	if (!real_mmap64)
		real_mmap64 = (void *(*)(void *, size_t, int, int, int, off64_t))dlsym(RTLD_NEXT, "mmap64");
	return real_mmap64(addr, length, prot, flags, fd, offset);
}

int munmap(void *addr, size_t length)
{
	/* Fast path: only consult kbase_ko_munmap (which acquires kctx->lock) for
	 * addresses actually returned by kbase_ko_mmap(). Unrelated host unmaps
	 * from glibc free(), Lavapipe/RADV/LLVM worker threads, or WSI bypass
	 * kctx->lock completely to avoid self-deadlocks and AB-BA deadlocks. */
	struct kbase_ko_context *owner_ctx = NULL;
	if (kbase_ko_is_tracked_vma(addr, &owner_ctx)) {
		if (owner_ctx) {
			if (kbase_ko_munmap(owner_ctx, addr, length) == 0)
				return 0;
		} else {
			pthread_mutex_lock(&g_preload_lock);
			for (int i = 0; i < KBASE_MAX_FDS; i++) {
				if (g_fds[i] && g_fds[i]->ctx) {
					struct kbase_ko_context *c = g_fds[i]->ctx;
					pthread_mutex_unlock(&g_preload_lock);
					if (kbase_ko_munmap(c, addr, length) == 0)
						return 0;
					pthread_mutex_lock(&g_preload_lock);
				}
			}
			pthread_mutex_unlock(&g_preload_lock);
		}
	}
	if (ukshim_phys_is_in_slab(addr))
		return 0;
	static int (*real_munmap)(void *, size_t) = NULL;
	if (!real_munmap)
		real_munmap = (int (*)(void *, size_t))dlsym(RTLD_NEXT, "munmap");
	return real_munmap(addr, length);
}

int poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
	static int (*real_poll)(struct pollfd *, nfds_t, int) = NULL;
	if (!real_poll)
		real_poll = (int (*)(struct pollfd *, nfds_t, int))dlsym(RTLD_NEXT, "poll");
	if (fds && nfds > 0 && nfds <= 32) {
		struct pollfd tmp[32];
		bool has_mali = false;
		for (nfds_t i = 0; i < nfds; i++) {
			tmp[i] = fds[i];
			struct kbase_ko_context *c = fd_to_ctx(fds[i].fd);
			if (c) {
				int efd = kbase_ko_get_event_fd(c);
				if (efd >= 0) {
					tmp[i].fd = efd;
					has_mali = true;
				}
			}
		}
		if (has_mali) {
			int r = real_poll(tmp, nfds, timeout);
			for (nfds_t i = 0; i < nfds; i++)
				fds[i].revents = tmp[i].revents;
			return r;
		}
	}
	return real_poll(fds, nfds, timeout);
}

int epoll_ctl(int epfd, int op, int fd, struct epoll_event *event)
{
	static int (*real_epoll_ctl)(int, int, int, struct epoll_event *) = NULL;
	if (!real_epoll_ctl)
		real_epoll_ctl = (int (*)(int, int, int, struct epoll_event *))dlsym(RTLD_NEXT, "epoll_ctl");
	if (is_mali_fd_num(fd)) {
		struct kbase_ko_context *c = fd_to_ctx(fd);
		if (!c) {
			errno = EBADF;
			return -1;
		}
		int efd = kbase_ko_get_event_fd(c);
		if (efd < 0) {
			errno = EBADF;
			return -1;
		}
		return real_epoll_ctl(epfd, op, efd, event);
	}
	return real_epoll_ctl(epfd, op, fd, event);
}

int epoll_wait(int epfd, struct epoll_event *events, int maxevents, int timeout)
{
	static int (*real_epoll_wait)(int, struct epoll_event *, int, int) = NULL;
	if (!real_epoll_wait)
		real_epoll_wait = (int (*)(int, struct epoll_event *, int, int))dlsym(RTLD_NEXT, "epoll_wait");
	return real_epoll_wait(epfd, events, maxevents, timeout);
}

int epoll_pwait(int epfd, struct epoll_event *events, int maxevents, int timeout,
		const sigset_t *sigmask)
{
	static int (*real_epoll_pwait)(int, struct epoll_event *, int, int, const sigset_t *) = NULL;
	if (!real_epoll_pwait)
		real_epoll_pwait = (int (*)(int, struct epoll_event *, int, int, const sigset_t *))dlsym(RTLD_NEXT, "epoll_pwait");
	return real_epoll_pwait(epfd, events, maxevents, timeout, sigmask);
}

int mprotect(void *addr, size_t len, int prot)
{
	static int (*real_mprotect)(void *, size_t, int) = NULL;
	if (!real_mprotect)
		real_mprotect = (int (*)(void *, size_t, int))dlsym(RTLD_NEXT, "mprotect");
	int vrc = kbase_ko_vma_mprotect(addr, len, prot);
	if (vrc < 0) {
		errno = -vrc;
		return -1;
	}
	if (vrc == 0)
		return 0;
	return real_mprotect(addr, len, prot);
}

ssize_t read(int fd, void *buf, size_t count)
{
	struct kbase_ko_context *c = fd_to_ctx(fd);
	if (c)
		return kbase_ko_read_event(c, buf, count);
	static ssize_t (*real_read)(int, void *, size_t) = NULL;
	if (!real_read)
		real_read = (ssize_t (*)(int, void *, size_t))dlsym(RTLD_NEXT, "read");
	return real_read(fd, buf, count);
}

int fstat(int fd, struct stat *st)
{
	if (fd_to_ctx(fd)) {
		memset(st, 0, sizeof(*st));
		st->st_mode = S_IFCHR | 0666;
		st->st_rdev = makedev(10, 128);
		st->st_nlink = 1;
		return 0;
	}
	static int (*real_fstat)(int, struct stat *) = NULL;
	if (!real_fstat)
		real_fstat = (int (*)(int, struct stat *))dlsym(RTLD_NEXT, "fstat");
	return real_fstat(fd, st);
}

int fstat64(int fd, struct stat64 *st)
{
	if (fd_to_ctx(fd)) {
		memset(st, 0, sizeof(*st));
		st->st_mode = S_IFCHR | 0666;
		st->st_rdev = makedev(10, 128);
		st->st_nlink = 1;
		return 0;
	}
	static int (*real_fstat64)(int, struct stat64 *) = NULL;
	if (!real_fstat64)
		real_fstat64 = (int (*)(int, struct stat64 *))dlsym(RTLD_NEXT, "fstat64");
	if (!real_fstat64)
		real_fstat64 = (int (*)(int, struct stat64 *))dlsym(RTLD_NEXT, "fstat");
	return real_fstat64(fd, st);
}

int stat(const char *pathname, struct stat *st)
{
	if (is_mali_path(pathname)) {
		memset(st, 0, sizeof(*st));
		st->st_mode = S_IFCHR | 0666;
		st->st_rdev = makedev(10, 128);
		st->st_nlink = 1;
		return 0;
	}
	static int (*real_stat)(const char *, struct stat *) = NULL;
	if (!real_stat)
		real_stat = (int (*)(const char *, struct stat *))dlsym(RTLD_NEXT, "stat");
	return real_stat(pathname, st);
}

int stat64(const char *pathname, struct stat64 *st)
{
	if (is_mali_path(pathname)) {
		memset(st, 0, sizeof(*st));
		st->st_mode = S_IFCHR | 0666;
		st->st_rdev = makedev(10, 128);
		st->st_nlink = 1;
		return 0;
	}
	static int (*real_stat64)(const char *, struct stat64 *) = NULL;
	if (!real_stat64)
		real_stat64 = (int (*)(const char *, struct stat64 *))dlsym(RTLD_NEXT, "stat64");
	if (!real_stat64)
		real_stat64 = (int (*)(const char *, struct stat64 *))dlsym(RTLD_NEXT, "stat");
	return real_stat64(pathname, st);
}

int access(const char *pathname, int mode)
{
	if (is_mali_path(pathname))
		return 0;
	static int (*real_access)(const char *, int) = NULL;
	if (!real_access)
		real_access = (int (*)(const char *, int))dlsym(RTLD_NEXT, "access");
	return real_access(pathname, mode);
}

/*
 * ABI-compatible MaliKbaseBackendOps table (abi_version = 1, 160 bytes) for
 * ARM DDK r54p3 kbase_direct Vulkan ICD (`libmali_google_r54p3_vulkan_icd_kbase_direct.so`).
 * Exporting `mali_kbase_backend_default_ops` allows LD_PRELOAD=libmali_kbase_emu.so
 * to route all lifted ARM64 libGLES_mali.so /dev/mali0 syscalls directly into our
 * source-lifted r54p3 mali_kbase.ko driver instead of libmali_kbase_emu_stub.so.
 */
struct mali_kbase_backend_ops_abi_v1 {
	unsigned int abi_version;
	unsigned int pad;
	const char *name;
	int (*open_mali)(const char *path, int flags, unsigned int mode);
	int (*close_mali)(int fd);
	int (*ioctl_mali)(int fd, unsigned long req, void *arg);
	void *(*mmap_mali)(void *addr, size_t len, int prot, int flags, int fd, off_t off);
	int (*munmap_mali)(void *addr, size_t len);
	int (*poll_mali)(struct pollfd *fds, nfds_t nfds, int timeout);
	ssize_t (*read_mali)(int fd, void *buf, size_t count);
	void *dmabuf_create;
	void *dmabuf_alloc;
	void *sync_wait;
	void *sync_merge;
	void *get_stats;
	void *reset_stats;
	int (*is_mali_fd)(int fd);
	int (*fstat_mali)(int fd, struct stat *st);
	int (*stat_mali)(const char *path, struct stat *st);
	int (*access_mali)(const char *path, int mode);
	void *reserved;
};

static int kbase_backend_open_cb(const char *path, int flags, unsigned int mode)
{
	(void)flags;
	(void)mode;
	if (!is_mali_path(path))
		return open(path, flags, mode);
	return alloc_mali_fd();
}

static int kbase_backend_close_cb(int fd)
{
	return close(fd);
}

static int kbase_backend_ioctl_cb(int fd, unsigned long req, void *arg)
{
	return ioctl(fd, req, arg);
}

static void *kbase_backend_mmap_cb(void *addr, size_t len, int prot, int flags, int fd, off_t off)
{
	return mmap(addr, len, prot, flags, fd, off);
}

static int kbase_backend_munmap_cb(void *addr, size_t len)
{
	return munmap(addr, len);
}

static int kbase_backend_poll_cb(struct pollfd *fds, nfds_t nfds, int timeout)
{
	return poll(fds, nfds, timeout);
}

static ssize_t kbase_backend_read_cb(int fd, void *buf, size_t count)
{
	return read(fd, buf, count);
}

static int kbase_backend_is_mali_fd_cb(int fd)
{
	return fd_to_ctx(fd) != NULL ? 1 : 0;
}

static int kbase_backend_access_cb(const char *path, int mode)
{
	if (is_mali_path(path))
		return 0;
	return access(path, mode);
}

static const struct mali_kbase_backend_ops_abi_v1 g_kbase_emu_backend_ops = {
	.abi_version = 1U,
	.pad = 0U,
	.name = "libmali_kbase_emu-lifted-r54p3",
	.open_mali = kbase_backend_open_cb,
	.close_mali = kbase_backend_close_cb,
	.ioctl_mali = kbase_backend_ioctl_cb,
	.mmap_mali = kbase_backend_mmap_cb,
	.munmap_mali = kbase_backend_munmap_cb,
	.poll_mali = kbase_backend_poll_cb,
	.read_mali = kbase_backend_read_cb,
	.dmabuf_create = NULL,
	.dmabuf_alloc = NULL,
	.sync_wait = NULL,
	.sync_merge = NULL,
	.get_stats = NULL,
	.reset_stats = NULL,
	.is_mali_fd = kbase_backend_is_mali_fd_cb,
	/* Keep fstat_mali/stat_mali NULL: lifted AArch64 libGLES_mali.so passes a
	 * 128-byte AArch64 struct stat (st_mode at +16) rather than x86-64's 144-byte
	 * struct stat (st_mode at +24); leaving these NULL lets the ICD runtime use
	 * its AArch64-layout stat marshaller while POSIX stat/fstat stay x86-64 ABI. */
	.fstat_mali = NULL,
	.stat_mali = NULL,
	.access_mali = kbase_backend_access_cb,
	.reserved = NULL,
};

const void *mali_kbase_backend_default_ops(void)
{
	return &g_kbase_emu_backend_ops;
}

int mali_kbase_backend_open(const char *path, int flags, unsigned int mode)
{
	return kbase_backend_open_cb(path, flags, mode);
}

int mali_kbase_backend_close(int fd)
{
	return kbase_backend_close_cb(fd);
}

int mali_kbase_backend_ioctl(int fd, unsigned long req, void *arg)
{
	return kbase_backend_ioctl_cb(fd, req, arg);
}

void *mali_kbase_backend_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off)
{
	return kbase_backend_mmap_cb(addr, len, prot, flags, fd, off);
}

int mali_kbase_backend_munmap(void *addr, size_t len)
{
	return kbase_backend_munmap_cb(addr, len);
}

int mali_kbase_backend_poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
	return kbase_backend_poll_cb(fds, nfds, timeout);
}

ssize_t mali_kbase_backend_read(int fd, void *buf, size_t count)
{
	return kbase_backend_read_cb(fd, buf, count);
}

/* v219 P5.1: Opt-in in-process hang watchdog & SIGUSR1 backtrace dumper.
 * Works even on CI runners with kernel.yama.ptrace_scope=1 where external gdb cannot attach. */
static _Atomic bool g_hang_wd_stop = false;
static bool g_hang_wd_started = false;
static pthread_t g_hang_wd_thread;
static int g_hang_wd_sec = 0;
static bool g_hang_wd_abort = true;

static void kbase_write_str_raw(const char *s)
{
	if (!s)
		return;
	size_t n = 0;
	while (s[n])
		n++;
	if (n > 0) {
		ssize_t r = write(STDERR_FILENO, s, n);
		(void)r;
	}
}

static void kbase_write_u64_raw(unsigned long long v)
{
	char buf[32];
	int i = 0;
	if (v == 0) {
		buf[i++] = '0';
	} else {
		char tmp[32];
		int j = 0;
		while (v > 0 && j < 30) {
			tmp[j++] = (char)('0' + (v % 10ULL));
			v /= 10ULL;
		}
		while (j > 0)
			buf[i++] = tmp[--j];
	}
	ssize_t r = write(STDERR_FILENO, buf, (size_t)i);
	(void)r;
}

static void kbase_sigusr1_dump_handler(int sig)
{
	(void)sig;
	long tid = syscall(SYS_gettid);
	kbase_write_str_raw("\n[mali_kbase_emu:hang_dump] tid=");
	kbase_write_u64_raw((unsigned long long)(tid > 0 ? tid : 0));
	kbase_write_str_raw(" backtrace:\n");
	void *frames[64];
	int n = backtrace(frames, 64);
	if (n > 0)
		backtrace_symbols_fd(frames, n, STDERR_FILENO);
	kbase_write_str_raw("[mali_kbase_emu:hang_dump] end tid=");
	kbase_write_u64_raw((unsigned long long)(tid > 0 ? tid : 0));
	kbase_write_str_raw("\n");
}

static void kbase_dump_all_threads_sigusr1(void)
{
	pid_t pid = getpid();
	long self_tid = syscall(SYS_gettid);
	DIR *d = opendir("/proc/self/task");
	if (!d)
		return;
	struct dirent *de;
	while ((de = readdir(d)) != NULL) {
		if (de->d_name[0] < '0' || de->d_name[0] > '9')
			continue;
		long tid = strtol(de->d_name, NULL, 10);
		if (tid <= 0 || tid == self_tid)
			continue;
		syscall(SYS_tgkill, pid, tid, SIGUSR1);
		usleep(20000);
	}
	closedir(d);
}

extern uint64_t kbase_ko_shim_doorbell_count(void);
extern uint64_t kbase_ko_get_user_doorbell_mmio_count(void);
extern uint64_t kbase_ko_get_wq_executed_count(void);
extern void kbase_ko_dump_hang_state(void);

static void *kbase_hang_watchdog_main(void *arg)
{
	(void)arg;
	int elapsed = 0;
	int idle_sec = 0;
	uint64_t last_progress = atomic_load(&g_kbase_ioctl_count) +
				 kbase_ko_shim_doorbell_count() +
				 kbase_ko_get_user_doorbell_mmio_count() +
				 kbase_ko_get_wq_executed_count();
	while (!atomic_load(&g_hang_wd_stop)) {
		sleep(1);
		if (atomic_load(&g_hang_wd_stop))
			break;
		elapsed++;
		uint64_t cur_ioctls = atomic_load(&g_kbase_ioctl_count);
		uint64_t cur_progress = cur_ioctls +
					kbase_ko_shim_doorbell_count() +
					kbase_ko_get_user_doorbell_mmio_count() +
					kbase_ko_get_wq_executed_count();
		if (cur_progress != last_progress) {
			last_progress = cur_progress;
			idle_sec = 0;
		} else {
			idle_sec++;
		}
		/* v222 P5.2: Trigger on true idle stall (no ioctl/doorbell/wq progress for
		 * g_hang_wd_sec seconds) rather than wall time so slow active runs never false-abort. */
		if (idle_sec >= g_hang_wd_sec) {
			fprintf(stderr,
				"[mali_kbase_emu:watchdog] idle_timeout=%ds reached (pid=%d, elapsed=%ds, ioctls=%llu); dumping CSF/CQS state and all thread stacks\n",
				g_hang_wd_sec, (int)getpid(), elapsed, (unsigned long long)cur_ioctls);
			fflush(stderr);
			kbase_ko_dump_hang_state();
			kbase_dump_all_threads_sigusr1();
			if (g_hang_wd_abort) {
				fprintf(stderr, "[mali_kbase_emu:watchdog] KBASE_HANG_WATCHDOG_ABORT=1 -> aborting\n");
				fflush(stderr);
				abort();
			}
			idle_sec = 0;
		}
	}
	return NULL;
}

/* v221 P7.1: Arm watchdog lazily on first /dev/mali0 open (g_preload_lock held) so
 * non-GPU wrapper processes (bash/python) inheriting LD_PRELOAD never spawn a watchdog. */
static void kbase_hang_watchdog_maybe_start_locked(void)
{
	if (g_hang_wd_sec <= 0 || g_hang_wd_started)
		return;
	atomic_store(&g_hang_wd_stop, false);
	if (pthread_create(&g_hang_wd_thread, NULL, kbase_hang_watchdog_main, NULL) == 0)
		g_hang_wd_started = true;
}

__attribute__((constructor)) static void kbase_emu_preload_init(void)
{
	kbase_ko_install_sigsegv_handler();
	const char *wd_env = getenv("KBASE_HANG_WATCHDOG_SEC");
	const char *sig_env = getenv("KBASE_HANG_DUMP_SIGUSR1");
	int wd_sec = (wd_env && wd_env[0]) ? atoi(wd_env) : 0;
	bool want_sig = (wd_sec > 0) || (sig_env && sig_env[0] && sig_env[0] != '0');
	if (want_sig) {
		struct sigaction sa;
		memset(&sa, 0, sizeof(sa));
		sa.sa_handler = kbase_sigusr1_dump_handler;
		sigemptyset(&sa.sa_mask);
		sa.sa_flags = SA_RESTART;
		sigaction(SIGUSR1, &sa, NULL);
	}
	if (wd_sec > 0) {
		g_hang_wd_sec = wd_sec;
		/* v221 P7.1: Default to aborting after stack dump so CI fails fast instead of
		 * looping forever until job timeout; set KBASE_HANG_WATCHDOG_ABORT=0 for gdb. */
		const char *ab_env = getenv("KBASE_HANG_WATCHDOG_ABORT");
		g_hang_wd_abort = !(ab_env && ab_env[0] == '0' && ab_env[1] == '\0');
	}
}

__attribute__((destructor)) static void kbase_emu_preload_fini(void)
{
	if (g_hang_wd_started) {
		atomic_store(&g_hang_wd_stop, true);
		pthread_join(g_hang_wd_thread, NULL);
		g_hang_wd_started = false;
	}
	pthread_mutex_lock(&g_preload_lock);
	struct kbase_ko_device *dev = g_dev;
	g_dev = NULL;
	pthread_mutex_unlock(&g_preload_lock);
	if (dev)
		kbase_ko_device_destroy(dev);
}
