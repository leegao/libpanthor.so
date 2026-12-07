#include "panthor_cts_common.hpp"
#include <pthread.h>
#include <time.h>

using namespace panthor_cts;

/*
 * Panthor CTS (M17):
 *   1. vkmark_freeze.txt Wayland explicit-sync regression:
 *      - 4 swapchain image acquire/release syncobj pairs
 *      - HANDLE_TO_FD(flags=0) -> FD_TO_HANDLE(flags=0) preserves shared syncobj identity
 *      - Already-signaled binary syncobj TRANSFER(src@0 -> acquire[i]@1, @2) advances
 *        both original and re-imported timeline handles immediately
 *      - TIMELINE_WAIT(count=4, pt=2, flags=WAIT_AVAILABLE, timeout=0) returns -ETIME
 *        before point 2 is submitted, and unblocks immediately when a background thread
 *        signals point 2 on one of the 4 release handles
 *      - Exporting & closing 300 sync_file FDs verifies g_syncfds[] slot reclamation
 *   2. Synthetic CS fault injection -> DRM_PANTHOR_GROUP_STATE_FATAL_FAULT:
 *      - Submit an invalid Valhall CS instruction (opcode 0xFF) to queue 0
 *      - Verify panthor_vgpu raises CS_FATAL -> panthor_sched.c sets group->fatal_queues
 *      - Verify DRM_IOCTL_PANTHOR_GROUP_GET_STATE reports DRM_PANTHOR_GROUP_STATE_FATAL_FAULT
 *        and fatal_queues == 0x1
 */

struct ReleaseThreadArgs {
	int fd;
	uint32_t handle;
	uint64_t point;
};

static void *delayed_release_signal(void *arg)
{
	auto *a = static_cast<ReleaseThreadArgs *>(arg);
	usleep(15000);
	struct drm_syncobj_timeline_array ta {};
	ta.handles = reinterpret_cast<uintptr_t>(&a->handle);
	ta.points = reinterpret_cast<uintptr_t>(&a->point);
	ta.count_handles = 1;
	(void)panthor_emu_ioctl_drm(a->fd, DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &ta);
	return nullptr;
}

static int64_t monotonic_ns_plus(int64_t delta_ns)
{
	struct timespec ts {};
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec + delta_ns;
}

int main()
{
	PanthorClient sess;
	CTS_CHECK(sess.valid());

	/* 1. vkmark 4-image Wayland explicit-sync lifecycle */
	uint32_t acq_orig[4] {}, acq_imp[4] {};
	uint32_t rel_orig[4] {}, rel_imp[4] {};

	for (int i = 0; i < 4; i++) {
		struct drm_syncobj_create sc {};
		CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_CREATE, &sc) == 0);
		acq_orig[i] = sc.handle;

		struct drm_syncobj_handle sh {};
		sh.handle = acq_orig[i];
		sh.flags = 0;
		sh.fd = -1;
		CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sh) == 0);
		CTS_CHECK(sh.fd >= 0);

		struct drm_syncobj_handle imp {};
		imp.fd = sh.fd;
		imp.flags = 0;
		CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imp) == 0);
		acq_imp[i] = imp.handle;
		CTS_CHECK(acq_imp[i] != 0 && acq_imp[i] != acq_orig[i]);
		close(sh.fd);

		sc = {};
		CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_CREATE, &sc) == 0);
		rel_orig[i] = sc.handle;

		sh = {};
		sh.handle = rel_orig[i];
		sh.flags = 0;
		sh.fd = -1;
		CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sh) == 0);
		CTS_CHECK(sh.fd >= 0);

		imp = {};
		imp.fd = sh.fd;
		imp.flags = 0;
		CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imp) == 0);
		rel_imp[i] = imp.handle;
		CTS_CHECK(rel_imp[i] != 0 && rel_imp[i] != rel_orig[i]);
		close(sh.fd);
	}

	/* Transfer already-signaled binary syncobj to acq_orig[i]@1 and @2; verify acq_imp[i] sees it */
	struct drm_syncobj_create bin_sc {};
	bin_sc.flags = DRM_SYNCOBJ_CREATE_SIGNALED;
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_CREATE, &bin_sc) == 0);

	for (int i = 0; i < 4; i++) {
		for (uint64_t pt = 1; pt <= 2; pt++) {
			struct drm_syncobj_transfer tr {};
			tr.src_handle = bin_sc.handle;
			tr.src_point = 0;
			tr.dst_handle = acq_orig[i];
			tr.dst_point = pt;
			CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_TRANSFER, &tr) == 0);
		}
		uint64_t qpt = 0;
		struct drm_syncobj_timeline_array qa {};
		qa.handles = reinterpret_cast<uintptr_t>(&acq_imp[i]);
		qa.points = reinterpret_cast<uintptr_t>(&qpt);
		qa.count_handles = 1;
		CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_QUERY, &qa) == 0);
		CTS_CHECK(qpt == 2);
	}

	/* Wait for point 2 on all 4 re-imported release handles (WAIT_AVAILABLE) */
	uint64_t pts[4] = { 2, 2, 2, 2 };
	struct drm_syncobj_timeline_wait tw {};
	tw.handles = reinterpret_cast<uintptr_t>(rel_imp);
	tw.points = reinterpret_cast<uintptr_t>(pts);
	tw.count_handles = 4;
	tw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE;
	tw.timeout_nsec = 0;
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == -1 && errno == ETIME);

	/* Background thread signals rel_orig[2] at point 2; rel_imp[2] must unblock TIMELINE_WAIT */
	ReleaseThreadArgs rta { sess.fd(), rel_orig[2], 2 };
	pthread_t th;
	CTS_CHECK(pthread_create(&th, nullptr, delayed_release_signal, &rta) == 0);

	tw.timeout_nsec = monotonic_ns_plus(2000000000LL);
	tw.first_signaled = 99;
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == 0);
	CTS_CHECK(tw.first_signaled == 2);
	pthread_join(th, nullptr);

	/* 2. Export & close 300 sync_file FDs to verify no g_syncfds[256] leak */
	for (int i = 0; i < 300; i++) {
		struct drm_syncobj_handle sf {};
		sf.handle = bin_sc.handle;
		sf.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
		sf.fd = -1;
		CTS_CHECK(sess.ioctl_call(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sf) == 0);
		CTS_CHECK(sf.fd >= 0);
		close(sf.fd);
	}

	/* 3. Synthetic CS fault injection -> DRM_PANTHOR_GROUP_STATE_FATAL_FAULT */
	struct drm_panthor_vm_create vmc {};
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_PANTHOR_VM_CREATE, &vmc) == 0);
	uint32_t vm_id = vmc.id;

	/* Create a 4 KiB command buffer BO containing an invalid Valhall CS opcode (0xFF) */
	struct drm_panthor_bo_create boc {};
	boc.size = 4096;
	boc.exclusive_vm_id = vm_id;
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_PANTHOR_BO_CREATE, &boc) == 0);

	struct drm_panthor_bo_mmap_offset mmo {};
	mmo.handle = boc.handle;
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &mmo) == 0);
	void *cpu = panthor_emu_mmap_drm(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, sess.fd(), mmo.offset);
	CTS_CHECK(cpu != MAP_FAILED && cpu != nullptr);
	uint64_t *cmds = static_cast<uint64_t *>(cpu);
	cmds[0] = 0xFF00000000000000ULL; /* Illegal opcode 0xFF -> CS_INVALID_INSTRUCTION */

	uint64_t cmd_va = 0x10000000ULL;
	struct drm_panthor_vm_bind_op bop {};
	bop.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP;
	bop.bo_handle = boc.handle;
	bop.va = cmd_va;
	bop.size = 4096;
	struct drm_panthor_vm_bind vb {};
	vb.vm_id = vm_id;
	vb.ops = DRM_PANTHOR_OBJ_ARRAY(1, &bop);
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_PANTHOR_VM_BIND, &vb) == 0);

	struct drm_panthor_queue_create qc {};
	qc.priority = 1;
	qc.ringbuf_size = 4096;
	struct drm_panthor_group_create gc {};
	gc.queues = DRM_PANTHOR_OBJ_ARRAY(1, &qc);
	gc.max_compute_cores = 1;
	gc.max_fragment_cores = 1;
	gc.max_tiler_cores = 1;
	gc.priority = PANTHOR_GROUP_PRIORITY_MEDIUM;
	gc.compute_core_mask = 1;
	gc.fragment_core_mask = 1;
	gc.tiler_core_mask = 1;
	gc.vm_id = vm_id;
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_CREATE, &gc) == 0);

	struct drm_panthor_queue_submit qs {};
	qs.queue_index = 0;
	qs.stream_size = 8;
	qs.stream_addr = cmd_va;
	qs.latest_flush = 0;
	struct drm_panthor_group_submit gs {};
	gs.group_handle = gc.group_handle;
	gs.queue_submits = DRM_PANTHOR_OBJ_ARRAY(1, &qs);
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs) == 0);

	/* Poll DRM_IOCTL_PANTHOR_GROUP_GET_STATE until FATAL_FAULT propagates from vgpu -> panthor_sched */
	struct drm_panthor_group_get_state ggs {};
	bool saw_fatal = false;
	for (int attempt = 0; attempt < 200; attempt++) {
		ggs = {};
		ggs.group_handle = gc.group_handle;
		CTS_CHECK(sess.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_GET_STATE, &ggs) == 0);
		if ((ggs.state & DRM_PANTHOR_GROUP_STATE_FATAL_FAULT) != 0) {
			saw_fatal = true;
			break;
		}
		usleep(5000);
	}
	CTS_CHECK(saw_fatal);
	CTS_CHECK((ggs.fatal_queues & 1U) != 0);

	/* Clean up */
	struct drm_panthor_group_destroy gd { gc.group_handle, 0 };
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_DESTROY, &gd) == 0);
	panthor_emu_munmap_drm(cpu, 4096);
	struct drm_gem_close gcl { boc.handle, 0 };
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_GEM_CLOSE, &gcl) == 0);
	struct drm_panthor_vm_destroy vmd { vm_id, 0 };
	CTS_CHECK(sess.ioctl_call(DRM_IOCTL_PANTHOR_VM_DESTROY, &vmd) == 0);

	for (int i = 0; i < 4; i++) {
		struct drm_syncobj_destroy sd {};
		sd.handle = acq_orig[i]; sess.ioctl_call(DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
		sd.handle = acq_imp[i];  sess.ioctl_call(DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
		sd.handle = rel_orig[i]; sess.ioctl_call(DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
		sd.handle = rel_imp[i];  sess.ioctl_call(DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
	}
	struct drm_syncobj_destroy sd { bin_sc.handle, 0 };
	sess.ioctl_call(DRM_IOCTL_SYNCOBJ_DESTROY, &sd);

	return summary("panthor_cts:vkmark_sync_and_fault");
}
