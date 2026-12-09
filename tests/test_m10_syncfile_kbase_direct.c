/* SPDX-License-Identifier: MIT */
/*
 * Milestone 10 regression suite:
 *   1. Panthor WSI implicit-sync sync_file export/import round-trip (vkcube freeze fix).
 *   2. ARM DDK r54p3 kbase_direct UAPI fixes: MEM_JIT_INIT, STREAM_CREATE,
 *      BASE_MEM_CSF_EVENT SAME_VA promotion, per-CSI user_io_pages +0x10*csi
 *      slot indexing, 64-byte BASE_CSF_NOTIFICATION_EVENT read_event, and
 *      KBASE_IOCTL_MEM_ALLOC_EX logger name.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "drm/drm_syncobj.h"
#include "kbase_ko_host_abi.h"
#include "mali_emu_log.h"
#include "panthor_emu.h"
#include <uapi/drm/drm.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>

static int g_checks = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		g_checks++;                                                                        \
		if (!(cond)) {                                                                     \
			fprintf(stderr, "FAIL %s:%d: %s (errno=%d)\n", __FILE__, __LINE__, #cond,  \
				errno);                                                            \
			exit(1);                                                                   \
		}                                                                                  \
	} while (0)

static void test_panthor_syncfile_import_unblocks_timeline_wait(void)
{
	int fd = panthor_emu_open_drm("/dev/dri/renderD128", 0, 0);
	CHECK(fd >= 0);

	/* Create an unsignaled binary syncobj (mirrors vkAcquireNextImageKHR h=14). */
	struct drm_syncobj_create sc_dst = { .handle = 0, .flags = 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc_dst) == 0);
	CHECK(sc_dst.handle != 0);

	/* Before sync_file import, TIMELINE_WAIT(pt=0, WAIT_ALL|WAIT_FOR_SUBMIT|WAIT_AVAILABLE, timeout=0)
	 * must return -1/ETIME (this is what caused vkcube to offload to the submit thread and deadlock). */
	uint32_t h_wait = sc_dst.handle;
	uint64_t pt_wait = 0;
	struct drm_syncobj_timeline_wait tw;
	memset(&tw, 0, sizeof(tw));
	tw.handles = (uintptr_t)&h_wait;
	tw.points = (uintptr_t)&pt_wait;
	tw.timeout_nsec = 0;
	tw.count_handles = 1;
	tw.flags = 0x7U; /* WAIT_ALL | WAIT_FOR_SUBMIT | WAIT_AVAILABLE */
	errno = 0;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == -1);
	CHECK(errno == ETIME);

	/* Export a sync_file from a signaled syncobj using EXPORT_SYNC_FILE (flags=1). */
	struct drm_syncobj_create sc_src = { .handle = 0, .flags = 1U /* CREATE_SIGNALED */ };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc_src) == 0);

	struct drm_syncobj_handle exp = {
		.handle = sc_src.handle,
		.flags = 1U, /* DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE */
		.fd = -1,
		.pad = 0,
	};
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &exp) == 0);
	CHECK(exp.fd >= 0);
	CHECK(ukshim_syncobj_is_emulated_sync_fd(exp.fd));

	/* Import that sync_file into sc_dst via IMPORT_SYNC_FILE (flags=1). */
	struct drm_syncobj_handle imp = {
		.handle = sc_dst.handle,
		.flags = 1U, /* DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE */
		.fd = exp.fd,
		.pad = 0,
	};
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imp) == 0);

	/* Now TIMELINE_WAIT(pt=0, flags=0x7, timeout=0) MUST succeed immediately. */
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == 0);

	ukshim_syncobj_notify_fd_closed(exp.fd);
	close(exp.fd);

	/* Also verify importing an untracked external signaled fd (e.g. host udmabuf sync_file). */
	struct drm_syncobj_create sc_ext = { .handle = 0, .flags = 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc_ext) == 0);
	int ext_fd = eventfd(1U, EFD_NONBLOCK | EFD_CLOEXEC);
	CHECK(ext_fd >= 0);
	CHECK(!ukshim_syncobj_is_emulated_sync_fd(ext_fd));

	struct drm_syncobj_handle imp_ext = {
		.handle = sc_ext.handle,
		.flags = 1U,
		.fd = ext_fd,
		.pad = 0,
	};
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imp_ext) == 0);
	h_wait = sc_ext.handle;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == 0);
	close(ext_fd);

	panthor_emu_close_drm(fd);
	printf("  [PASS] test_panthor_syncfile_import_unblocks_timeline_wait\n");
}

static void test_kbase_direct_uapi_and_per_csi_user_io(void)
{
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	CHECK(dev != NULL);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	CHECK(kctx != NULL);

	/* 1. KBASE_IOCTL_MEM_JIT_INIT (nr=0x0e) */
	CHECK(kbase_ko_ioctl(kctx, _IOW(0x80, 0x0e, uint64_t), NULL) == -EINVAL);
	struct kbase_ioctl_mem_jit_init jit_req;
	memset(&jit_req, 0, sizeof(jit_req));
	jit_req.va_pages = 4096;
	jit_req.max_allocations = 16;
	jit_req.phys_pages = 4096;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_JIT_INIT, &jit_req) == 0);

	/* 2. KBASE_IOCTL_STREAM_CREATE (nr=0x18) */
	CHECK(kbase_ko_ioctl(kctx, _IOW(0x80, 0x18, uint64_t), NULL) == -EINVAL);
	char stream_name[32] = "vk_sync_stream";
	int sfd = kbase_ko_ioctl(kctx, _IOW(0x80, 0x18, stream_name), stream_name);
	CHECK(sfd >= 0);
	close(sfd);

	/* 3. BASE_MEM_CSF_EVENT (1<<19) implies BASE_MEM_SAME_VA (returns cookie < 0x100000) */
	union kbase_ioctl_mem_alloc_ex ma_ev;
	memset(&ma_ev, 0, sizeof(ma_ev));
	ma_ev.in.va_pages = 1;
	ma_ev.in.commit_pages = 1;
	ma_ev.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			 BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			 (1ULL << 19); /* BASE_MEM_CSF_EVENT */
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC_EX, &ma_ev) == 0);
	CHECK(ma_ev.out.gpu_va >= 0x40000ULL && ma_ev.out.gpu_va < 0x100000ULL);
	CHECK((ma_ev.out.flags & BASE_MEM_SAME_VA) != 0);
	void *ev_ptr = kbase_ko_mmap(kctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
				     (off_t)ma_ev.out.gpu_va);
	CHECK(ev_ptr != NULL && ev_ptr != MAP_FAILED);
	uint64_t sync_va = (uint64_t)(uintptr_t)ev_ptr + 0x100ULL;
	*(volatile uint32_t *)(uintptr_t)sync_va = 0;

	/* 4. Per-CSI 16-byte user_io_pages slot indexing (csi=0, 1, 2) + 64-byte event notification */
	union kbase_ioctl_cs_queue_group_create_1_6 gc;
	memset(&gc, 0, sizeof(gc));
	gc.in.cs_min = 4;
	gc.in.priority = 1;
	gc.in.tiler_mask = 1;
	gc.in.fragment_mask = 1;
	gc.in.compute_mask = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6, &gc) == 0);

	/* Allocate ring buffer for csi=2 (non-zero CSI!) and bind it */
	union kbase_ioctl_mem_alloc_ex ma_rb;
	memset(&ma_rb, 0, sizeof(ma_rb));
	ma_rb.in.va_pages = 16;
	ma_rb.in.commit_pages = 16;
	ma_rb.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			 BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC_EX, &ma_rb) == 0);
	void *rb_ptr = kbase_ko_mmap(kctx, NULL, 65536, PROT_READ | PROT_WRITE, MAP_SHARED,
				     (off_t)ma_rb.out.gpu_va);
	CHECK(rb_ptr != NULL && rb_ptr != MAP_FAILED);
	uint64_t rb_va = (uint64_t)(uintptr_t)rb_ptr;

	struct kbase_ioctl_cs_queue_register qr;
	memset(&qr, 0, sizeof(qr));
	qr.buffer_gpu_addr = rb_va;
	qr.buffer_size = 65536;
	qr.priority = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qr) == 0);

	union kbase_ioctl_cs_queue_bind qb;
	memset(&qb, 0, sizeof(qb));
	qb.in.buffer_gpu_addr = rb_va;
	qb.in.group_handle = gc.out.group_handle;
	qb.in.csi_index = 2;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &qb) == 0);
	void *uio = kbase_ko_mmap(kctx, NULL, 3 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
				  (off_t)qb.out.mmap_handle);
	CHECK(uio != NULL && uio != MAP_FAILED);

	/* Emit MOVE48 r[0x48]=sync_va, MOVE32 r[0x4a]=7, SYNC_ADD32 r[0x48], r[0x4a] */
	uint64_t *ring = (uint64_t *)rb_ptr;
	ring[0] = (0x01ULL << 56) | (0x48ULL << 48) | (sync_va & 0x0000ffffffffffffULL);
	ring[1] = (0x02ULL << 56) | (0x4aULL << 48) | 7ULL;
	ring[2] = (0x25ULL << 56) | (0x10ULL << 48) | (0x48ULL << 40) | (0x4aULL << 32) | 1ULL;

	/* Write CS_INSERT at csi=2 slot (+0x1000 + 2*16 = +0x1020) and kick */
	*(volatile uint64_t *)((uint8_t *)uio + 0x1000 + 2 * 16) = 24ULL;
	struct kbase_ioctl_cs_queue_kick qk = { .buffer_gpu_addr = rb_va };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_KICK, &qk) == 0);

	/* Wait for async user-doorbell GPU worker to update CS_EXTRACT at +0x2020 */
	for (int w = 0; w < 500 && *(volatile uint64_t *)((uint8_t *)uio + 0x2000 + 2 * 16) != 24ULL; w++)
		usleep(1000);
	CHECK(*(volatile uint64_t *)((uint8_t *)uio + 0x2000 + 2 * 16) == 24ULL);
	CHECK(*(volatile uint32_t *)(uintptr_t)sync_va == 7U);

	/* Verify event_fd is pollable and read_event returns 64 zero bytes then EAGAIN */
	int efd = kbase_ko_get_event_fd(kctx);
	CHECK(efd >= 0);
	struct pollfd pfd = { .fd = efd, .events = POLLIN, .revents = 0 };
	CHECK(poll(&pfd, 1, 0) == 1 && (pfd.revents & POLLIN));

	uint8_t notif[64];
	memset(notif, 0xaa, sizeof(notif));
	CHECK(kbase_ko_read_event(kctx, notif, sizeof(notif)) == 64);
	CHECK(notif[0] == 0 && notif[63] == 0);
	errno = 0;
	CHECK(kbase_ko_read_event(kctx, notif, sizeof(notif)) == -1);
	CHECK(errno == EAGAIN);

	/* Verify logger ioctl name fix for nr=0x3b */
	CHECK(strcmp(mali_emu_kbase_ioctl_name(0x3b),
		     "KBASE_IOCTL_MEM_ALLOC_EX") == 0);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
	printf("  [PASS] test_kbase_direct_uapi_and_per_csi_user_io\n");
}

int main(void)
{
	printf("=== M10 Regression Suite: SyncFile Import + Kbase Direct ===\n");
	test_panthor_syncfile_import_unblocks_timeline_wait();
	test_kbase_direct_uapi_and_per_csi_user_io();
	printf("ALL M10 CHECKS PASSED (%d checks)\n", g_checks);
	return 0;
}
