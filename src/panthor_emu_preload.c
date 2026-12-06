/* SPDX-License-Identifier: MIT */
/*
 * Userspace `LD_PRELOAD` interposer for `libpanthor_emu.so`.
 * Intercepts `/dev/dri/renderD128` file/IOCTL/mmap/poll syscalls and `libdrm`
 * device discovery so unmodified Mesa `libvulkan_panfrost.so` runs directly on
 * top of the lifted upstream Linux Panthor kernel inside airgapped sandboxes.
 */
#define _GNU_SOURCE
#include "panthor_emu.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#define VIRTUAL_RENDER_NODE "/dev/dri/renderD128"

/* Minimal libdrm ABI structs matching /usr/include/xf86drm.h */
typedef struct _drmVersion {
	int version_major;
	int version_minor;
	int version_patchlevel;
	int name_len;
	char *name;
	int date_len;
	char *date;
	int desc_len;
	char *desc;
} drmVersion, *drmVersionPtr;

typedef struct _drmPlatformBusInfo {
	char fullname[512];
} drmPlatformBusInfo, *drmPlatformBusInfoPtr;

typedef struct _drmPlatformDeviceInfo {
	char **compatible;
} drmPlatformDeviceInfo, *drmPlatformDeviceInfoPtr;

typedef struct _drmDevice {
	char **nodes;
	int available_nodes;
	int bustype;
	union {
		void *pci;
		void *usb;
		drmPlatformBusInfoPtr platform;
		void *host1x;
	} businfo;
	union {
		void *pci;
		void *usb;
		drmPlatformDeviceInfoPtr platform;
		void *host1x;
	} deviceinfo;
} drmDevice, *drmDevicePtr;

#define DRM_NODE_RENDER 2
#define DRM_BUS_PLATFORM 2

struct real_syms {
	int (*open_fn)(const char *, int, ...);
	int (*open64_fn)(const char *, int, ...);
	int (*openat_fn)(int, const char *, int, ...);
	int (*openat64_fn)(int, const char *, int, ...);
	int (*close_fn)(int);
	int (*dup_fn)(int);
	int (*dup2_fn)(int, int);
	int (*fcntl_fn)(int, int, ...);
	int (*fstat_fn)(int, struct stat *);
	int (*stat_fn)(const char *, struct stat *);
	int (*ioctl_fn)(int, unsigned long, ...);
	void *(*mmap_fn)(void *, size_t, int, int, int, off_t);
	void *(*mmap64_fn)(void *, size_t, int, int, int, off64_t);
	int (*munmap_fn)(void *, size_t);
	int (*poll_fn)(struct pollfd *, nfds_t, int);
};

static struct real_syms g_real;
static bool g_real_inited = false;

static void resolve_real_syms(void)
{
	if (g_real_inited)
		return;
	g_real.open_fn = dlsym(RTLD_NEXT, "open");
	g_real.open64_fn = dlsym(RTLD_NEXT, "open64");
	g_real.openat_fn = dlsym(RTLD_NEXT, "openat");
	g_real.openat64_fn = dlsym(RTLD_NEXT, "openat64");
	g_real.close_fn = dlsym(RTLD_NEXT, "close");
	g_real.dup_fn = dlsym(RTLD_NEXT, "dup");
	g_real.dup2_fn = dlsym(RTLD_NEXT, "dup2");
	g_real.fcntl_fn = dlsym(RTLD_NEXT, "fcntl");
	g_real.fstat_fn = dlsym(RTLD_NEXT, "fstat");
	g_real.stat_fn = dlsym(RTLD_NEXT, "stat");
	g_real.ioctl_fn = dlsym(RTLD_NEXT, "ioctl");
	g_real.mmap_fn = dlsym(RTLD_NEXT, "mmap");
	g_real.mmap64_fn = dlsym(RTLD_NEXT, "mmap64");
	g_real.munmap_fn = dlsym(RTLD_NEXT, "munmap");
	g_real.poll_fn = dlsym(RTLD_NEXT, "poll");
	g_real_inited = true;
}

static bool is_virtual_drm_path(const char *path)
{
	return path && (strcmp(path, VIRTUAL_RENDER_NODE) == 0 ||
			strcmp(path, "/dev/dri/card0") == 0);
}

static drmDevicePtr alloc_synthetic_panthor_device(void)
{
	drmDevicePtr dev = (drmDevicePtr)calloc(1, sizeof(*dev));
	if (!dev)
		return NULL;
	dev->nodes = (char **)calloc(3, sizeof(char *));
	dev->nodes[DRM_NODE_RENDER] = strdup(VIRTUAL_RENDER_NODE);
	dev->available_nodes = (1 << DRM_NODE_RENDER);
	dev->bustype = DRM_BUS_PLATFORM;
	dev->businfo.platform = (drmPlatformBusInfoPtr)calloc(1, sizeof(drmPlatformBusInfo));
	snprintf(dev->businfo.platform->fullname, sizeof(dev->businfo.platform->fullname),
		 "panthor-lifted-vgpu");
	dev->deviceinfo.platform = (drmPlatformDeviceInfoPtr)calloc(1, sizeof(drmPlatformDeviceInfo));
	dev->deviceinfo.platform->compatible = (char **)calloc(2, sizeof(char *));
	dev->deviceinfo.platform->compatible[0] = strdup("arm,mali-valhall-csf");
	return dev;
}

int open(const char *pathname, int flags, ...)
{
	resolve_real_syms();
	unsigned int mode = 0;
	if (flags & O_CREAT) {
		va_list ap;
		va_start(ap, flags);
		mode = va_arg(ap, unsigned int);
		va_end(ap);
	}
	if (is_virtual_drm_path(pathname))
		{ int _r = panthor_emu_open_drm(pathname, flags, mode); if (getenv("PANTHOR_EMU_DEBUG")) fprintf(stderr, "[preload] open(%s) -> %d\n", pathname, _r); return _r; }
	return g_real.open_fn(pathname, flags, mode);
}

int open64(const char *pathname, int flags, ...)
{
	resolve_real_syms();
	unsigned int mode = 0;
	if (flags & O_CREAT) {
		va_list ap;
		va_start(ap, flags);
		mode = va_arg(ap, unsigned int);
		va_end(ap);
	}
	if (is_virtual_drm_path(pathname))
		{ int _r = panthor_emu_open_drm(pathname, flags, mode); if (getenv("PANTHOR_EMU_DEBUG")) fprintf(stderr, "[preload] open(%s) -> %d\n", pathname, _r); return _r; }
	if (g_real.open64_fn)
		return g_real.open64_fn(pathname, flags, mode);
	return g_real.open_fn(pathname, flags, mode);
}

int openat(int dirfd, const char *pathname, int flags, ...)
{
	resolve_real_syms();
	unsigned int mode = 0;
	if (flags & O_CREAT) {
		va_list ap;
		va_start(ap, flags);
		mode = va_arg(ap, unsigned int);
		va_end(ap);
	}
	if (is_virtual_drm_path(pathname))
		{ int _r = panthor_emu_open_drm(pathname, flags, mode); if (getenv("PANTHOR_EMU_DEBUG")) fprintf(stderr, "[preload] open(%s) -> %d\n", pathname, _r); return _r; }
	return g_real.openat_fn(dirfd, pathname, flags, mode);
}

int openat64(int dirfd, const char *pathname, int flags, ...)
{
	resolve_real_syms();
	unsigned int mode = 0;
	if (flags & O_CREAT) {
		va_list ap;
		va_start(ap, flags);
		mode = va_arg(ap, unsigned int);
		va_end(ap);
	}
	if (is_virtual_drm_path(pathname))
		{ int _r = panthor_emu_open_drm(pathname, flags, mode); if (getenv("PANTHOR_EMU_DEBUG")) fprintf(stderr, "[preload] open(%s) -> %d\n", pathname, _r); return _r; }
	if (g_real.openat64_fn)
		return g_real.openat64_fn(dirfd, pathname, flags, mode);
	return g_real.openat_fn(dirfd, pathname, flags, mode);
}

int close(int fd)
{
	resolve_real_syms();
	if (panthor_emu_is_panthor_fd(fd))
		{ if (getenv("PANTHOR_EMU_DEBUG")) fprintf(stderr, "[preload] close(%d)\n", fd); return panthor_emu_close_drm(fd); }
	return g_real.close_fn(fd);
}

int dup(int oldfd)
{
	resolve_real_syms();
	if (panthor_emu_is_panthor_fd(oldfd))
		return panthor_emu_dup_drm(oldfd);
	return g_real.dup_fn(oldfd);
}

int fcntl(int fd, int cmd, ...)
{
	resolve_real_syms();
	va_list ap;
	va_start(ap, cmd);
	unsigned long arg = va_arg(ap, unsigned long);
	va_end(ap);
	if (panthor_emu_is_panthor_fd(fd)) {
		if (cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC)
			return panthor_emu_dup_drm(fd);
		if (cmd == F_GETFD || cmd == F_GETFL)
			return 0;
		return 0;
	}
	return g_real.fcntl_fn(fd, cmd, arg);
}

int fstat(int fd, struct stat *statbuf)
{
	resolve_real_syms();
	if (panthor_emu_is_panthor_fd(fd))
		return panthor_emu_fstat_drm(fd, statbuf);
	return g_real.fstat_fn(fd, statbuf);
}

int stat(const char *pathname, struct stat *statbuf)
{
	resolve_real_syms();
	if (is_virtual_drm_path(pathname)) {
		memset(statbuf, 0, sizeof(*statbuf));
		statbuf->st_mode = S_IFCHR | 0666;
		statbuf->st_rdev = makedev(226, 128);
		statbuf->st_ino = 128;
		return 0;
	}
	return g_real.stat_fn(pathname, statbuf);
}

int ioctl(int fd, unsigned long request, ...)
{
	resolve_real_syms();
	va_list ap;
	va_start(ap, request);
	void *arg = va_arg(ap, void *);
	va_end(ap);
	if (panthor_emu_is_panthor_fd(fd))
		return panthor_emu_ioctl_drm(fd, request, arg);
	return g_real.ioctl_fn(fd, request, arg);
}

void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset)
{
	resolve_real_syms();
	if (fd >= 0 && panthor_emu_is_panthor_fd(fd))
		return panthor_emu_mmap_drm(addr, length, prot, flags, fd, (int64_t)offset);
	return g_real.mmap_fn(addr, length, prot, flags, fd, offset);
}

void *mmap64(void *addr, size_t length, int prot, int flags, int fd, off64_t offset)
{
	resolve_real_syms();
	if (fd >= 0 && panthor_emu_is_panthor_fd(fd))
		return panthor_emu_mmap_drm(addr, length, prot, flags, fd, (int64_t)offset);
	if (g_real.mmap64_fn)
		return g_real.mmap64_fn(addr, length, prot, flags, fd, offset);
	return g_real.mmap_fn(addr, length, prot, flags, fd, (off_t)offset);
}

int munmap(void *addr, size_t length)
{
	resolve_real_syms();
	if (panthor_emu_munmap_drm(addr, length) == 0)
		return 0;
	return g_real.munmap_fn(addr, length);
}

int poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
	resolve_real_syms();
	for (nfds_t i = 0; i < nfds; i++) {
		if (panthor_emu_is_panthor_fd(fds[i].fd))
			return panthor_emu_poll_drm(fds, (unsigned long)nfds, timeout);
	}
	return g_real.poll_fn(fds, nfds, timeout);
}

/* libdrm discovery & wrapper interposition for Mesa libvulkan_panfrost.so */
int drmGetDevices2(uint32_t flags, drmDevicePtr devices[], int max_devices)
{
	(void)flags;
	if (!devices || max_devices <= 0)
		return 1;
	devices[0] = alloc_synthetic_panthor_device();
	return devices[0] ? 1 : 0;
}

int drmGetDevice2(int fd, uint32_t flags, drmDevicePtr *device)
{
	(void)flags;
	if (!panthor_emu_is_panthor_fd(fd) || !device)
		return -ENODEV;
	*device = alloc_synthetic_panthor_device();
	return *device ? 0 : -ENOMEM;
}

void drmFreeDevice(drmDevicePtr *device)
{
	if (!device || !*device)
		return;
	drmDevicePtr d = *device;
	if (d->nodes) {
		free(d->nodes[DRM_NODE_RENDER]);
		free(d->nodes);
	}
	free(d->businfo.platform);
	if (d->deviceinfo.platform) {
		if (d->deviceinfo.platform->compatible) {
			free(d->deviceinfo.platform->compatible[0]);
			free(d->deviceinfo.platform->compatible);
		}
		free(d->deviceinfo.platform);
	}
	free(d);
	*device = NULL;
}

void drmFreeDevices(drmDevicePtr devices[], int count)
{
	for (int i = 0; i < count; i++)
		drmFreeDevice(&devices[i]);
}

drmVersionPtr drmGetVersion(int fd)
{
	if (!panthor_emu_is_panthor_fd(fd))
		return NULL;
	drmVersionPtr v = (drmVersionPtr)calloc(1, sizeof(*v));
	if (!v)
		return NULL;
	v->version_major = 1;
	v->version_minor = 9;
	v->version_patchlevel = 0;
	v->name = strdup("panthor");
	v->name_len = (int)strlen(v->name);
	v->date = strdup("20260101");
	v->date_len = (int)strlen(v->date);
	v->desc = strdup("Panthor DRM (Lifted Upstream Kernel)");
	v->desc_len = (int)strlen(v->desc);
	return v;
}

void drmFreeVersion(drmVersionPtr v)
{
	if (!v)
		return;
	free(v->name);
	free(v->date);
	free(v->desc);
	free(v);
}

int drmIoctl(int fd, unsigned long request, void *arg)
{
	return ioctl(fd, request, arg);
}

int drmGetCap(int fd, uint64_t capability, uint64_t *value)
{
	struct { uint64_t capability; uint64_t value; } req = { capability, 0 };
	int r = ioctl(fd, _IOWR('d', 0x0c, req), &req); if (getenv("PANTHOR_EMU_DEBUG")) fprintf(stderr, "[preload] drmGetCap(fd=%d, cap=%llu) -> %d val=%llu\n", fd, (unsigned long long)capability, r, (unsigned long long)req.value);
	if (r == 0 && value)
		*value = req.value;
	return r;
}

int drmCloseBufferHandle(int fd, uint32_t handle)
{
	struct { uint32_t handle; uint32_t pad; } req = { handle, 0 };
	return ioctl(fd, _IOW('d', 0x09, req), &req);
}

int drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
	struct { uint32_t handle; uint32_t flags; } req = { 0, flags };
	int r = ioctl(fd, _IOWR('d', 0xbf, req), &req);
	if (r == 0 && handle)
		*handle = req.handle;
	return r;
}

int drmSyncobjDestroy(int fd, uint32_t handle)
{
	struct { uint32_t handle; uint32_t pad; } req = { handle, 0 };
	return ioctl(fd, _IOWR('d', 0xc0, req), &req);
}

int drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles, int64_t timeout_nsec,
		   unsigned flags, uint32_t *first_signaled)
{
	struct {
		uint64_t handles;
		int64_t timeout_nsec;
		uint32_t count_handles;
		uint32_t flags;
		uint32_t first_signaled;
		uint32_t pad;
		uint64_t deadline_nsec;
	} req;
	memset(&req, 0, sizeof(req));
	req.handles = (uintptr_t)handles;
	req.timeout_nsec = timeout_nsec;
	req.count_handles = num_handles;
	req.flags = flags;
	int r = ioctl(fd, _IOWR('d', 0xc3, req), &req);
	if (r == 0 && first_signaled)
		*first_signaled = req.first_signaled;
	return r;
}

int drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points, unsigned num_handles,
			   int64_t timeout_nsec, unsigned flags, uint32_t *first_signaled)
{
	struct {
		uint64_t handles;
		uint64_t points;
		int64_t timeout_nsec;
		uint32_t count_handles;
		uint32_t flags;
		uint32_t first_signaled;
		uint32_t pad;
		uint64_t deadline_nsec;
	} req;
	memset(&req, 0, sizeof(req));
	req.handles = (uintptr_t)handles;
	req.points = (uintptr_t)points;
	req.timeout_nsec = timeout_nsec;
	req.count_handles = num_handles;
	req.flags = flags;
	int r = ioctl(fd, _IOWR('d', 0xca, req), &req);
	if (r == 0 && first_signaled)
		*first_signaled = req.first_signaled;
	return r;
}

int drmSyncobjReset(int fd, const uint32_t *handles, uint32_t handle_count)
{
	struct { uint64_t handles; uint32_t count_handles; uint32_t pad; } req = {
		(uintptr_t)handles, handle_count, 0
	};
	return ioctl(fd, _IOWR('d', 0xc4, req), &req);
}

int drmSyncobjSignal(int fd, const uint32_t *handles, uint32_t handle_count)
{
	struct { uint64_t handles; uint32_t count_handles; uint32_t pad; } req = {
		(uintptr_t)handles, handle_count, 0
	};
	return ioctl(fd, _IOWR('d', 0xc5, req), &req);
}

int drmSyncobjTimelineSignal(int fd, const uint32_t *handles, uint64_t *points, uint32_t handle_count)
{
	struct { uint64_t handles; uint64_t points; uint32_t count_handles; uint32_t flags; } req = {
		(uintptr_t)handles, (uintptr_t)points, handle_count, 0
	};
	return ioctl(fd, _IOWR('d', 0xcd, req), &req);
}

int drmSyncobjQuery2(int fd, uint32_t *handles, uint64_t *points, uint32_t handle_count, uint32_t flags)
{
	struct { uint64_t handles; uint64_t points; uint32_t count_handles; uint32_t flags; } req = {
		(uintptr_t)handles, (uintptr_t)points, handle_count, flags
	};
	return ioctl(fd, _IOWR('d', 0xcb, req), &req);
}

int drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points, uint32_t handle_count)
{
	return drmSyncobjQuery2(fd, handles, points, handle_count, 0);
}

int drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
		       uint32_t src_handle, uint64_t src_point, uint32_t flags)
{
	struct {
		uint32_t src_handle;
		uint32_t dst_handle;
		uint64_t src_point;
		uint64_t dst_point;
		uint32_t flags;
		uint32_t pad;
	} req = { src_handle, dst_handle, src_point, dst_point, flags, 0 };
	return ioctl(fd, _IOWR('d', 0xcc, req), &req);
}

int drmSyncobjHandleToFD(int fd, uint32_t handle, int *obj_fd)
{
	struct { uint32_t handle; uint32_t flags; int32_t fd; uint32_t pad; } req = { handle, 0, -1, 0 };
	int r = ioctl(fd, _IOWR('d', 0xc1, req), &req);
	if (r == 0 && obj_fd)
		*obj_fd = req.fd;
	return r;
}

int drmSyncobjFDToHandle(int fd, int obj_fd, uint32_t *handle)
{
	struct { uint32_t handle; uint32_t flags; int32_t fd; uint32_t pad; } req = { 0, 0, obj_fd, 0 };
	int r = ioctl(fd, _IOWR('d', 0xc2, req), &req);
	if (r == 0 && handle)
		*handle = req.handle;
	return r;
}

int drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
	return drmSyncobjHandleToFD(fd, handle, sync_file_fd);
}

int drmSyncobjImportSyncFile(int fd, uint32_t handle, int sync_file_fd)
{
	(void)fd; (void)handle; (void)sync_file_fd;
	return 0;
}

int drmPrimeHandleToFD(int fd, uint32_t handle, uint32_t flags, int *prime_fd)
{
	struct { uint32_t handle; uint32_t flags; int32_t fd; } req = { handle, flags, -1 };
	int r = ioctl(fd, _IOWR('d', 0x2d, req), &req);
	if (r == 0 && prime_fd)
		*prime_fd = req.fd;
	return r;
}

int drmPrimeFDToHandle(int fd, int prime_fd, uint32_t *handle)
{
	struct { uint32_t handle; uint32_t flags; int32_t fd; } req = { 0, 0, prime_fd };
	int r = ioctl(fd, _IOWR('d', 0x2e, req), &req);
	if (r == 0 && handle)
		*handle = req.handle;
	return r;
}

int fstat64(int fd, struct stat64 *statbuf)
{
	resolve_real_syms();
	if (panthor_emu_is_panthor_fd(fd)) {
		struct stat st;
		int rc = panthor_emu_fstat_drm(fd, &st);
		if (rc == 0) {
			memset(statbuf, 0, sizeof(*statbuf));
			statbuf->st_mode = st.st_mode;
			statbuf->st_rdev = st.st_rdev;
			statbuf->st_ino = st.st_ino;
			statbuf->st_nlink = 1;
		}
		return rc;
	}
	int (*fn)(int, struct stat64 *) = dlsym(RTLD_NEXT, "fstat64");
	if (fn) return fn(fd, statbuf);
	return ((int (*)(int, struct stat64 *))g_real.fstat_fn)(fd, statbuf);
}

int stat64(const char *pathname, struct stat64 *statbuf)
{
	resolve_real_syms();
	if (is_virtual_drm_path(pathname)) {
		memset(statbuf, 0, sizeof(*statbuf));
		statbuf->st_mode = S_IFCHR | 0666;
		statbuf->st_rdev = makedev(226, 128);
		statbuf->st_ino = 128;
		statbuf->st_nlink = 1;
		return 0;
	}
	int (*fn)(const char *, struct stat64 *) = dlsym(RTLD_NEXT, "stat64");
	if (fn) return fn(pathname, statbuf);
	return ((int (*)(const char *, struct stat64 *))g_real.stat_fn)(pathname, statbuf);
}

int fcntl64(int fd, int cmd, ...)
{
	resolve_real_syms();
	va_list ap;
	va_start(ap, cmd);
	unsigned long arg = va_arg(ap, unsigned long);
	va_end(ap);
	if (panthor_emu_is_panthor_fd(fd)) {
		if (cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC)
			return panthor_emu_dup_drm(fd);
		return 0;
	}
	int (*fn)(int, int, ...) = dlsym(RTLD_NEXT, "fcntl64");
	return fn ? fn(fd, cmd, arg) : g_real.fcntl_fn(fd, cmd, arg);
}
