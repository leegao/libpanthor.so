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
#include <sys/eventfd.h>
extern bool ukshim_syncobj_is_emulated_sync_fd(int fd);
extern void ukshim_syncobj_notify_fd_closed(int fd);
extern void ukshim_syncobj_notify_fd_dup(int oldfd, int newfd);
extern void ukshim_vfs_notify_fd_closed(int fd);
#include <sys/ioctl.h>
#include "generated/panthor_uapi_ioctls_gen.h"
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
	int (*dup3_fn)(int, int, int);
	int (*fcntl_fn)(int, int, ...);
	int (*fstat_fn)(int, struct stat *);
	int (*stat_fn)(const char *, struct stat *);
	int (*access_fn)(const char *, int);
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
	g_real.dup3_fn = dlsym(RTLD_NEXT, "dup3");
	g_real.fcntl_fn = dlsym(RTLD_NEXT, "fcntl");
	g_real.fstat_fn = dlsym(RTLD_NEXT, "fstat");
	g_real.stat_fn = dlsym(RTLD_NEXT, "stat");
	g_real.access_fn = dlsym(RTLD_NEXT, "access");
	g_real.ioctl_fn = dlsym(RTLD_NEXT, "ioctl");
	g_real.mmap_fn = dlsym(RTLD_NEXT, "mmap");
	g_real.mmap64_fn = dlsym(RTLD_NEXT, "mmap64");
	g_real.munmap_fn = dlsym(RTLD_NEXT, "munmap");
	g_real.poll_fn = dlsym(RTLD_NEXT, "poll");
	g_real_inited = true;
}

/*
 * Thread-local host DRM passthrough depth. When > 0 (entered by vulkend while
 * initializing a real hardware host Vulkan ICD such as RADV/ANV in the same
 * LD_PRELOAD process), virtual Panthor DRM discovery and /dev/dri/renderD128
 * path interception are temporarily bypassed on the calling thread so the host
 * ICD can enumerate and open real PCI DRM render nodes directly.
 */
static __thread int g_host_drm_passthrough_depth = 0;

void panthor_emu_push_host_drm_passthrough(void)
{
	++g_host_drm_passthrough_depth;
}

void panthor_emu_pop_host_drm_passthrough(void)
{
	if (g_host_drm_passthrough_depth > 0)
		--g_host_drm_passthrough_depth;
}

static bool is_virtual_drm_path(const char *path)
{
	if (g_host_drm_passthrough_depth > 0)
		return false;
	return path && (strcmp(path, VIRTUAL_RENDER_NODE) == 0 ||
			strcmp(path, "/dev/dri/card0") == 0);
}

#include <pthread.h>

struct synthetic_drm_dev {
	drmDevice dev;
	char *nodes[3];
	char node_path[64];
	drmPlatformBusInfo businfo;
	drmPlatformDeviceInfo devinfo;
	char *compat_list[2];
	char compat0[64];
};

#define MAX_SYNTH_PTRS 256
static pthread_mutex_t g_synth_mu = PTHREAD_MUTEX_INITIALIZER;
static void *g_synth_devs[MAX_SYNTH_PTRS];
static void *g_synth_vers[MAX_SYNTH_PTRS];

static void synth_track(void **tbl, void *ptr)
{
	pthread_mutex_lock(&g_synth_mu);
	for (int i = 0; i < MAX_SYNTH_PTRS; i++) {
		if (!tbl[i]) { tbl[i] = ptr; break; }
	}
	pthread_mutex_unlock(&g_synth_mu);
}

static bool synth_untrack(void **tbl, void *ptr)
{
	bool found = false;
	pthread_mutex_lock(&g_synth_mu);
	for (int i = 0; i < MAX_SYNTH_PTRS; i++) {
		if (tbl[i] == ptr) { tbl[i] = NULL; found = true; break; }
	}
	pthread_mutex_unlock(&g_synth_mu);
	return found;
}

static drmDevicePtr alloc_synthetic_panthor_device(void)
{
	struct synthetic_drm_dev *s = (struct synthetic_drm_dev *)calloc(1, sizeof(*s));
	if (!s)
		return NULL;
	snprintf(s->node_path, sizeof(s->node_path), "%s", VIRTUAL_RENDER_NODE);
	snprintf(s->businfo.fullname, sizeof(s->businfo.fullname), "/soc/gpu@fb000000");
	snprintf(s->compat0, sizeof(s->compat0), "arm,mali-valhall-csf");
	s->nodes[DRM_NODE_RENDER] = s->node_path;
	s->compat_list[0] = s->compat0;
	s->compat_list[1] = NULL;
	s->devinfo.compatible = s->compat_list;
	s->dev.nodes = s->nodes;
	s->dev.available_nodes = (1 << DRM_NODE_RENDER);
	s->dev.bustype = DRM_BUS_PLATFORM;
	s->dev.businfo.platform = &s->businfo;
	s->dev.deviceinfo.platform = &s->devinfo;
	synth_track(g_synth_devs, &s->dev);
	return &s->dev;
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
	ukshim_syncobj_notify_fd_closed(fd);
	ukshim_vfs_notify_fd_closed(fd);
	return g_real.close_fn(fd);
}

int dup(int oldfd)
{
	resolve_real_syms();
	if (panthor_emu_is_panthor_fd(oldfd))
		return panthor_emu_dup_drm(oldfd);
	int newfd = g_real.dup_fn(oldfd);
	if (newfd >= 0)
		ukshim_syncobj_notify_fd_dup(oldfd, newfd);
	return newfd;
}

int dup2(int oldfd, int newfd)
{
	resolve_real_syms();
	if (panthor_emu_is_panthor_fd(oldfd)) {
		if (oldfd == newfd)
			return newfd;
		errno = EBADF;
		return -1;
	}
	int r = g_real.dup2_fn(oldfd, newfd);
	if (r >= 0 && oldfd != r)
		ukshim_syncobj_notify_fd_dup(oldfd, r);
	return r;
}

int dup3(int oldfd, int newfd, int flags)
{
	resolve_real_syms();
	if (panthor_emu_is_panthor_fd(oldfd)) {
		errno = (oldfd == newfd) ? EINVAL : EBADF;
		return -1;
	}
	int r = g_real.dup3_fn ? g_real.dup3_fn(oldfd, newfd, flags) : -1;
	if (r >= 0 && oldfd != r)
		ukshim_syncobj_notify_fd_dup(oldfd, r);
	return r;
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
	int r = g_real.fcntl_fn(fd, cmd, arg);
	if ((cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) && r >= 0)
		ukshim_syncobj_notify_fd_dup(fd, r);
	return r;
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

int access(const char *pathname, int mode)
{
	resolve_real_syms();
	if (is_virtual_drm_path(pathname))
		return 0;
	return g_real.access_fn(pathname, mode);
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
	int r = g_real.ioctl_fn(fd, request, arg);
	/* memfd fallback FDs are host-coherent; emulate DMA_BUF_IOCTL_SYNC and
	 * DMA_BUF_IOCTL_{EXPORT,IMPORT}_SYNC_FILE when host rejects memfd or emulated sync_file FDs. */
	if (r < 0 && _IOC_TYPE(request) == DMABUF_UAPI_IOCTL_BASE && _IOC_NR(request) == DMABUF_IOCTL_NR_SYNC &&
	    (errno == ENOTTY || errno == EINVAL)) {
		struct stat st_buf;
		if (fstat(fd, &st_buf) == 0 && S_ISREG(st_buf.st_mode)) {
			errno = 0;
			return 0;
		}
	}
	if (r < 0 && (request == 0xc0303e03UL /* SYNC_IOC_MERGE */ ||
		      request == 0xc0383e04UL /* SYNC_IOC_FILE_INFO */) &&
	    arg != NULL && ukshim_syncobj_is_emulated_sync_fd(fd)) {
		int sret = panthor_emu_sync_file_ioctl(fd, request, arg);
		if (sret < 0) {
			errno = -sret;
			return -1;
		}
		errno = 0;
		return 0;
	}
	if (r < 0 && request == 0xc0086202UL /* DMA_BUF_IOCTL_EXPORT_SYNC_FILE */ &&
	    arg != NULL && (errno == ENOTTY || errno == EINVAL)) {
		struct { uint32_t flags; int32_t fd; } *esf = arg;
		int out_fd = -1;
		int sret = panthor_emu_dmabuf_export_sync_file(fd, esf->flags, &out_fd);
		if (sret == 0 && out_fd >= 0) {
			esf->fd = out_fd;
			errno = 0;
			return 0;
		}
		errno = sret < 0 ? -sret : EINVAL;
		return -1;
	}
	if (r < 0 && _IOC_TYPE(request) == DMABUF_UAPI_IOCTL_BASE && _IOC_NR(request) == DMABUF_IOCTL_NR_IMPORT_SYNC_FILE &&
	    arg != NULL && (errno == ENOTTY || errno == EINVAL)) {
		const struct { uint32_t flags; int32_t fd; } *isf = arg;
		int sret = panthor_emu_dmabuf_import_sync_file(fd, isf->flags, isf->fd);
		if (sret == 0) {
			errno = 0;
			return 0;
		}
		errno = -sret;
		return -1;
	}
	return r;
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

/*
 * Resolve a real libdrm.so.2 symbol bypassing libpanthor_emu.so's interposition.
 *
 * When a host Vulkan ICD (e.g. RADV libvulkan_radeon.so) is loaded via
 * dlopen(..., RTLD_LOCAL), its DT_NEEDED libdrm.so.2 resides only in that
 * local symbol scope and is NOT visible to dlsym(RTLD_NEXT, ...). Falling back
 * to dlopen("libdrm.so.2", RTLD_LAZY | RTLD_LOCAL [| RTLD_NOLOAD]) queries
 * libdrm's own symbol table directly.
 */
static void *g_libdrm_handle = NULL;
static bool g_libdrm_probed = false;

static void *resolve_real_libdrm_sym(const char *name)
{
	void *sym = dlsym(RTLD_NEXT, name);
	if (sym)
		return sym;
	pthread_mutex_lock(&g_synth_mu);
	if (!g_libdrm_probed) {
		g_libdrm_probed = true;
		g_libdrm_handle = dlopen("libdrm.so.2", RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
		if (!g_libdrm_handle)
			g_libdrm_handle = dlopen("libdrm.so.2", RTLD_LAZY | RTLD_LOCAL);
	}
	void *handle = g_libdrm_handle;
	pthread_mutex_unlock(&g_synth_mu);
	sym = handle ? dlsym(handle, name) : NULL;
	if (!sym && (getenv("PANTHOR_EMU_DEBUG") || getenv("VULKEND_DEBUG"))) {
		fprintf(stderr, "[preload] WARNING: failed to resolve real libdrm symbol '%s' (libdrm_handle=%p)\n",
			name, handle);
	}
	return sym;
}

/* libdrm discovery & wrapper interposition for Mesa libvulkan_panfrost.so */
int drmGetDevices2(uint32_t flags, drmDevicePtr devices[], int max_devices)
{
	if (g_host_drm_passthrough_depth > 0) {
		int (*real_fn)(uint32_t, drmDevicePtr *, int) = resolve_real_libdrm_sym("drmGetDevices2");
		return real_fn ? real_fn(flags, devices, max_devices) : 0;
	}
	(void)flags;
	if (!devices || max_devices <= 0)
		return 1;
	devices[0] = alloc_synthetic_panthor_device();
	return devices[0] ? 1 : 0;
}

int drmGetDevice2(int fd, uint32_t flags, drmDevicePtr *device)
{
	(void)flags;
	if (!panthor_emu_is_panthor_fd(fd)) {
		int (*real_fn)(int, uint32_t, drmDevicePtr *) = resolve_real_libdrm_sym("drmGetDevice2");
		return real_fn ? real_fn(fd, flags, device) : -ENODEV;
	}
	if (!device)
		return -EINVAL;
	*device = alloc_synthetic_panthor_device();
	return *device ? 0 : -ENOMEM;
}

int drmGetDeviceFromDevId(dev_t dev_id, uint32_t flags, drmDevicePtr *device)
{
	if (g_host_drm_passthrough_depth == 0 && dev_id == makedev(226, 128) && device) {
		*device = alloc_synthetic_panthor_device();
		return *device ? 0 : -ENOMEM;
	}
	int (*real_fn)(dev_t, uint32_t, drmDevicePtr *) = resolve_real_libdrm_sym("drmGetDeviceFromDevId");
	return real_fn ? real_fn(dev_id, flags, device) : -ENODEV;
}

void drmFreeDevice(drmDevicePtr *device)
{
	if (!device || !*device)
		return;
	if (synth_untrack(g_synth_devs, *device)) {
		free(*device);
		*device = NULL;
		return;
	}
	void (*real_free)(drmDevicePtr *) = resolve_real_libdrm_sym("drmFreeDevice");
	if (real_free)
		real_free(device);
}

void drmFreeDevices(drmDevicePtr devices[], int count)
{
	for (int i = 0; i < count; i++)
		drmFreeDevice(&devices[i]);
}

drmVersionPtr drmGetVersion(int fd)
{
	if (!panthor_emu_is_panthor_fd(fd)) {
		drmVersionPtr (*real_fn)(int) = resolve_real_libdrm_sym("drmGetVersion");
		return real_fn ? real_fn(fd) : NULL;
	}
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
	synth_track(g_synth_vers, v);
	return v;
}

void drmFreeVersion(drmVersionPtr v)
{
	if (!v)
		return;
	if (synth_untrack(g_synth_vers, v)) {
		free(v->name);
		free(v->date);
		free(v->desc);
		free(v);
		return;
	}
	void (*real_free)(drmVersionPtr) = resolve_real_libdrm_sym("drmFreeVersion");
	if (real_free)
		real_free(v);
}

int drmIoctl(int fd, unsigned long request, void *arg)
{
	if (!panthor_emu_is_panthor_fd(fd)) {
		int (*real_fn)(int, unsigned long, void *) = resolve_real_libdrm_sym("drmIoctl");
		if (real_fn)
			return real_fn(fd, request, arg);
		int ret;
		do {
			ret = ioctl(fd, request, arg);
		} while (ret == -1 && (errno == EINTR || errno == EAGAIN));
		return ret;
	}
	return ioctl(fd, request, arg);
}

int drmGetCap(int fd, uint64_t capability, uint64_t *value)
{
	struct { uint64_t capability; uint64_t value; } req = { capability, 0 };
	int r = ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_GET_CAP, req), &req); if (getenv("PANTHOR_EMU_DEBUG")) fprintf(stderr, "[preload] drmGetCap(fd=%d, cap=%llu) -> %d val=%llu\n", fd, (unsigned long long)capability, r, (unsigned long long)req.value);
	if (r == 0 && value)
		*value = req.value;
	return r;
}

int drmCloseBufferHandle(int fd, uint32_t handle)
{
	struct { uint32_t handle; uint32_t pad; } req = { handle, 0 };
	return ioctl(fd, _IOW('d', DRM_CORE_IOCTL_NR_GEM_CLOSE, req), &req);
}

int drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
	struct { uint32_t handle; uint32_t flags; } req = { 0, flags };
	int r = ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_CREATE, req), &req);
	if (r == 0 && handle)
		*handle = req.handle;
	return r;
}

int drmSyncobjDestroy(int fd, uint32_t handle)
{
	struct { uint32_t handle; uint32_t pad; } req = { handle, 0 };
	return ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_DESTROY, req), &req);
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
	int r = ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_WAIT, req), &req);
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
	int r = ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_TIMELINE_WAIT, req), &req);
	if (r == 0 && first_signaled)
		*first_signaled = req.first_signaled;
	return r;
}

int drmSyncobjReset(int fd, const uint32_t *handles, uint32_t handle_count)
{
	struct { uint64_t handles; uint32_t count_handles; uint32_t pad; } req = {
		(uintptr_t)handles, handle_count, 0
	};
	return ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_RESET, req), &req);
}

int drmSyncobjSignal(int fd, const uint32_t *handles, uint32_t handle_count)
{
	struct { uint64_t handles; uint32_t count_handles; uint32_t pad; } req = {
		(uintptr_t)handles, handle_count, 0
	};
	return ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_SIGNAL, req), &req);
}

int drmSyncobjTimelineSignal(int fd, const uint32_t *handles, uint64_t *points, uint32_t handle_count)
{
	struct { uint64_t handles; uint64_t points; uint32_t count_handles; uint32_t flags; } req = {
		(uintptr_t)handles, (uintptr_t)points, handle_count, 0
	};
	return ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_TIMELINE_SIGNAL, req), &req);
}

int drmSyncobjQuery2(int fd, uint32_t *handles, uint64_t *points, uint32_t handle_count, uint32_t flags)
{
	struct { uint64_t handles; uint64_t points; uint32_t count_handles; uint32_t flags; } req = {
		(uintptr_t)handles, (uintptr_t)points, handle_count, flags
	};
	return ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_QUERY, req), &req);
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
	return ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_TRANSFER, req), &req);
}

int drmSyncobjHandleToFD(int fd, uint32_t handle, int *obj_fd)
{
	struct { uint32_t handle; uint32_t flags; int32_t fd; uint32_t pad; } req = { handle, 0, -1, 0 };
	int r = ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_HANDLE_TO_FD, req), &req);
	if (r == 0 && obj_fd)
		*obj_fd = req.fd;
	return r;
}

int drmSyncobjFDToHandle(int fd, int obj_fd, uint32_t *handle)
{
	struct { uint32_t handle; uint32_t flags; int32_t fd; uint32_t pad; } req = { 0, 0, obj_fd, 0 };
	int r = ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_FD_TO_HANDLE, req), &req);
	if (r == 0 && handle)
		*handle = req.handle;
	return r;
}

int drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
	struct { uint32_t handle; uint32_t flags; int32_t fd; uint32_t pad; } req = {
		handle, 1U /* DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE */, -1, 0
	};
	int r = ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_HANDLE_TO_FD, req), &req);
	if (r == 0 && sync_file_fd)
		*sync_file_fd = req.fd;
	return r;
}

int drmSyncobjImportSyncFile(int fd, uint32_t handle, int sync_file_fd)
{
	struct { uint32_t handle; uint32_t flags; int32_t fd; uint32_t pad; } req = {
		handle, 1U /* DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE */, sync_file_fd, 0
	};
	return ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_SYNCOBJ_FD_TO_HANDLE, req), &req);
}

int drmPrimeHandleToFD(int fd, uint32_t handle, uint32_t flags, int *prime_fd)
{
	struct { uint32_t handle; uint32_t flags; int32_t fd; } req = { handle, flags, -1 };
	int r = ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_PRIME_HANDLE_TO_FD, req), &req);
	if (r == 0 && prime_fd)
		*prime_fd = req.fd;
	return r;
}

int drmPrimeFDToHandle(int fd, int prime_fd, uint32_t *handle)
{
	struct { uint32_t handle; uint32_t flags; int32_t fd; } req = { 0, 0, prime_fd };
	int r = ioctl(fd, _IOWR('d', DRM_CORE_IOCTL_NR_PRIME_FD_TO_HANDLE, req), &req);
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
		if (cmd == F_GETFD || cmd == F_GETFL)
			return 0;
		return 0;
	}
	int (*fn)(int, int, ...) = dlsym(RTLD_NEXT, "fcntl64");
	int r = fn ? fn(fd, cmd, arg) : g_real.fcntl_fn(fd, cmd, arg);
	if ((cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) && r >= 0)
		ukshim_syncobj_notify_fd_dup(fd, r);
	return r;
}
