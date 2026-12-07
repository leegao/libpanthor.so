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
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#define KBASE_FD_BASE 10000
#define KBASE_MAX_FDS 64

static pthread_mutex_t g_preload_lock = PTHREAD_MUTEX_INITIALIZER;
static struct kbase_ko_device *g_dev = NULL;
static struct kbase_ko_context *g_fds[KBASE_MAX_FDS];

static bool is_mali_path(const char *path)
{
	if (!path)
		return false;
	return strcmp(path, "/dev/mali0") == 0 || strcmp(path, "/dev/mali") == 0;
}

static struct kbase_ko_context *fd_to_ctx(int fd)
{
	if (fd < KBASE_FD_BASE || fd >= KBASE_FD_BASE + KBASE_MAX_FDS)
		return NULL;
	pthread_mutex_lock(&g_preload_lock);
	struct kbase_ko_context *c = g_fds[fd - KBASE_FD_BASE];
	pthread_mutex_unlock(&g_preload_lock);
	return c;
}

static int alloc_mali_fd(void)
{
	pthread_mutex_lock(&g_preload_lock);
	if (!g_dev)
		g_dev = kbase_ko_device_create(NULL);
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
	g_fds[slot] = kbase_ko_open(g_dev);
	pthread_mutex_unlock(&g_preload_lock);
	if (!g_fds[slot]) {
		errno = ENOMEM;
		return -1;
	}
	if (getenv("KBASE_EMU_DEBUG"))
		fprintf(stderr, "[mali_kbase_emu] open(/dev/mali0) -> %d\n", KBASE_FD_BASE + slot);
	return KBASE_FD_BASE + slot;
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

int close(int fd)
{
	if (fd >= KBASE_FD_BASE && fd < KBASE_FD_BASE + KBASE_MAX_FDS) {
		pthread_mutex_lock(&g_preload_lock);
		struct kbase_ko_context *c = g_fds[fd - KBASE_FD_BASE];
		g_fds[fd - KBASE_FD_BASE] = NULL;
		pthread_mutex_unlock(&g_preload_lock);
		if (c)
			kbase_ko_close(c);
		return 0;
	}
	static int (*real_close)(int) = NULL;
	if (!real_close)
		real_close = (int (*)(int))dlsym(RTLD_NEXT, "close");
	return real_close(fd);
}

int ioctl(int fd, unsigned long request, ...)
{
	va_list ap;
	va_start(ap, request);
	void *arg = va_arg(ap, void *);
	va_end(ap);

	struct kbase_ko_context *c = fd_to_ctx(fd);
	if (c) {
		int rc = kbase_ko_ioctl(c, request, arg);
		if (getenv("KBASE_EMU_DEBUG"))
			fprintf(stderr, "[mali_kbase_emu] ioctl(fd=%d, req=0x%lx) -> %d\n", fd, request, rc);
		if (rc < 0) {
			errno = -rc;
			return -1;
		}
		return rc;
	}
	static int (*real_ioctl)(int, unsigned long, ...) = NULL;
	if (!real_ioctl)
		real_ioctl = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
	return real_ioctl(fd, request, arg);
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
	pthread_mutex_lock(&g_preload_lock);
	for (int i = 0; i < KBASE_MAX_FDS; i++) {
		if (g_fds[i]) {
			struct kbase_ko_context *c = g_fds[i];
			pthread_mutex_unlock(&g_preload_lock);
			if (kbase_ko_munmap(c, addr, length) == 0)
				return 0;
			pthread_mutex_lock(&g_preload_lock);
		}
	}
	pthread_mutex_unlock(&g_preload_lock);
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
		return 0;
	}
	static int (*real_fstat)(int, struct stat *) = NULL;
	if (!real_fstat)
		real_fstat = (int (*)(int, struct stat *))dlsym(RTLD_NEXT, "fstat");
	return real_fstat(fd, st);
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
