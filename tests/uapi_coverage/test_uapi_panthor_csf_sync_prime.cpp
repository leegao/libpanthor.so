// SPDX-License-Identifier: MIT
// E2E Panthor UAPI Coverage: Tiler Heap + Group + Submit + PRIME + All 12 Syncobj IOCTLs
#include <cerrno>
#include <ctime>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef __user
#define __user
#endif
#include <drm/drm.h>
#include <drm/panthor_drm.h>

#include "panthor_emu.h"

static int g_checks = 0;
#define CHECK(cond) do { \
	g_checks++; \
	if (!(cond)) { \
		std::fprintf(stderr, "FAIL [%s:%d]: %s (errno=%d)\n", __FILE__, __LINE__, #cond, errno); \
		std::exit(1); \
	} \
} while (0)


static int64_t monotonic_ns_plus_ms(int64_t ms)
{
	struct timespec ts {};
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec + ms * 1000000LL;
}

static uint64_t enc_move48(uint8_t dst, uint64_t imm48)
{
	return (0x01ULL << 56) | (static_cast<uint64_t>(dst) << 48) | (imm48 & 0xFFFFFFFFFFFFULL);
}

static uint64_t enc_sync_add64(uint8_t addr_reg, uint8_t data_reg)
{
	return (0x28ULL << 56) | (static_cast<uint64_t>(addr_reg) << 40) | (static_cast<uint64_t>(data_reg) << 32) | 1ULL;
}

int main()
{
	panthor_emu_reset_all();
	const char *fw = std::getenv("PANTHOR_EMU_FW_DIR");
	panthor_emu_set_firmware_dir((fw && fw[0]) ? fw : "../firmware");

	int fd = panthor_emu_open_drm("/dev/dri/renderD128", O_RDWR | O_CLOEXEC, 0);
	CHECK(fd >= 0);

	/* 1. Create VM + CS ringbuffer BO + sync BO */
	struct drm_panthor_vm_create vm_c {};
	vm_c.user_va_range = 1ULL << 40;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_CREATE, &vm_c) == 0);

	struct drm_panthor_bo_create bo_c {};
	bo_c.size = 8192;
	bo_c.exclusive_vm_id = vm_c.id;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_CREATE, &bo_c) == 0);

	struct drm_panthor_bo_mmap_offset bo_mo {};
	bo_mo.handle = bo_c.handle;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &bo_mo) == 0);

	void *bo_ptr = panthor_emu_mmap_drm(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, fd, static_cast<int64_t>(bo_mo.offset));
	CHECK(bo_ptr != MAP_FAILED && bo_ptr != nullptr);
	std::memset(bo_ptr, 0, 8192);

	const uint64_t gpu_va = 0x20000000ULL;
	struct drm_panthor_vm_bind_op bind_op {};
	bind_op.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP;
	bind_op.bo_handle = bo_c.handle;
	bind_op.va = gpu_va;
	bind_op.size = 8192;
	struct drm_panthor_vm_bind vb {};
	vb.vm_id = vm_c.id;
	vb.ops = DRM_PANTHOR_OBJ_ARRAY(1, &bind_op);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_BIND, &vb) == 0);

	/* 2. PRIME_HANDLE_TO_FD + PRIME_FD_TO_HANDLE round-trip (WSI swapchain image export) */
	struct drm_prime_handle ph_exp {};
	ph_exp.handle = bo_c.handle;
	ph_exp.flags = DRM_CLOEXEC | DRM_RDWR;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ph_exp) == 0);
	CHECK(ph_exp.fd >= 0);

	struct drm_prime_handle ph_imp {};
	ph_imp.fd = ph_exp.fd;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph_imp) == 0);
	CHECK(ph_imp.handle != 0);
	close(ph_exp.fd);

	/* 3. TILER_HEAP_CREATE + GROUP_CREATE + GROUP_GET_STATE */
	struct drm_panthor_tiler_heap_create th_c {};
	th_c.vm_id = vm_c.id;
	th_c.initial_chunk_count = 2;
	th_c.chunk_size = 256 * 1024;
	th_c.target_in_flight = 4;
	th_c.max_chunks = 8;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_TILER_HEAP_CREATE, &th_c) == 0);
	CHECK(th_c.handle != 0);

	struct drm_panthor_queue_create q_c {};
	q_c.priority = 1;
	q_c.ringbuf_size = 4096;
	struct drm_panthor_group_create grp_c {};
	grp_c.vm_id = vm_c.id;
	grp_c.max_compute_cores = 7;
	grp_c.max_fragment_cores = 7;
	grp_c.max_tiler_cores = 1;
	grp_c.priority = PANTHOR_GROUP_PRIORITY_MEDIUM;
	grp_c.compute_core_mask = 0x7f;
	grp_c.fragment_core_mask = 0x7f;
	grp_c.tiler_core_mask = 0x1;
	grp_c.queues = DRM_PANTHOR_OBJ_ARRAY(1, &q_c);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_CREATE, &grp_c) == 0);
	CHECK(grp_c.group_handle != 0);

	struct drm_panthor_group_get_state grp_st {};
	grp_st.group_handle = grp_c.group_handle;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_GET_STATE, &grp_st) == 0);
	CHECK(grp_st.state == 0);

	/* 4. Create Syncobjs & exercise GROUP_SUBMIT with timeline signal */
	struct drm_syncobj_create sc_bin {}, sc_tl {}, sc_dst {};
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc_bin) == 0);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc_tl) == 0);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc_dst) == 0);

	uint64_t *ring = static_cast<uint64_t *>(bo_ptr);
	ring[0] = enc_move48(0x10, gpu_va + 4096);
	ring[1] = enc_move48(0x12, 1);
	ring[2] = enc_sync_add64(0x10, 0x12);

	struct drm_panthor_sync_op s_out {};
	s_out.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
	s_out.handle = sc_tl.handle;
	s_out.timeline_value = 1;

	struct drm_panthor_queue_submit q_sub {};
	q_sub.queue_index = 0;
	q_sub.stream_size = 3 * 8;
	q_sub.stream_addr = gpu_va;
	q_sub.latest_flush = 1;
	q_sub.syncs = DRM_PANTHOR_OBJ_ARRAY(1, &s_out);

	struct drm_panthor_group_submit g_sub {};
	g_sub.group_handle = grp_c.group_handle;
	g_sub.queue_submits = DRM_PANTHOR_OBJ_ARRAY(1, &q_sub);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &g_sub) == 0);

	/* 5. Exercise all Syncobj IOCTLs: TIMELINE_WAIT, QUERY, TRANSFER, SIGNAL, WAIT, RESET, TIMELINE_SIGNAL, HANDLE_TO_FD, FD_TO_HANDLE, EVENTFD, DESTROY */
	uint64_t pt1 = 1, q_pt = 0;
	struct drm_syncobj_timeline_wait tw {};
	tw.handles = reinterpret_cast<uint64_t>(&sc_tl.handle);
	tw.points = reinterpret_cast<uint64_t>(&pt1);
	tw.count_handles = 1;
	tw.timeout_nsec = monotonic_ns_plus_ms(2000);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == 0);

	struct drm_syncobj_timeline_array tq {};
	tq.handles = reinterpret_cast<uint64_t>(&sc_tl.handle);
	tq.points = reinterpret_cast<uint64_t>(&q_pt);
	tq.count_handles = 1;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_QUERY, &tq) == 0);
	CHECK(q_pt >= 1);

	struct drm_syncobj_transfer tr {};
	tr.src_handle = sc_tl.handle;
	tr.src_point = 1;
	tr.dst_handle = sc_dst.handle;
	tr.dst_point = 2;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TRANSFER, &tr) == 0);

	uint64_t pt3 = 3;
	struct drm_syncobj_timeline_array ts {};
	ts.handles = reinterpret_cast<uint64_t>(&sc_tl.handle);
	ts.points = reinterpret_cast<uint64_t>(&pt3);
	ts.count_handles = 1;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &ts) == 0);

	int evfd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
	CHECK(evfd >= 0);
	struct drm_syncobj_eventfd_local {
		uint32_t handle;
		uint32_t flags;
		uint64_t point;
		int32_t fd;
		uint32_t pad;
	} sev { sc_tl.handle, 0, 3, evfd, 0 };
	CHECK(panthor_emu_ioctl_drm(fd, 0xC01864CFUL /* DRM_IOCTL_SYNCOBJ_EVENTFD */, &sev) == 0);
	struct pollfd pfd { evfd, POLLIN, 0 };
	CHECK(poll(&pfd, 1, 100) == 1 && (pfd.revents & POLLIN));
	close(evfd);

	struct drm_syncobj_array sa {};
	sa.handles = reinterpret_cast<uint64_t>(&sc_bin.handle);
	sa.count_handles = 1;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_SIGNAL, &sa) == 0);

	struct drm_syncobj_wait sw {};
	sw.handles = reinterpret_cast<uint64_t>(&sc_bin.handle);
	sw.count_handles = 1;
	sw.timeout_nsec = monotonic_ns_plus_ms(1000);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_WAIT, &sw) == 0);

	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_RESET, &sa) == 0);

	struct drm_syncobj_handle sh_exp {};
	sh_exp.handle = sc_tl.handle;
	sh_exp.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sh_exp) == 0);
	CHECK(sh_exp.fd >= 0);

	struct drm_syncobj_handle sh_imp {};
	sh_imp.handle = sc_bin.handle;
	sh_imp.flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE;
	sh_imp.fd = sh_exp.fd;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &sh_imp) == 0);
	close(sh_exp.fd);

	/* 6. Cleanup */
	uint32_t destroy_handles[3] = { sc_bin.handle, sc_tl.handle, sc_dst.handle };
	for (uint32_t h : destroy_handles) {
		struct drm_syncobj_destroy sd { h, 0 };
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == 0);
	}

	struct drm_panthor_group_destroy grp_d { grp_c.group_handle, 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_DESTROY, &grp_d) == 0);
	struct drm_panthor_tiler_heap_destroy th_d { th_c.handle, 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_TILER_HEAP_DESTROY, &th_d) == 0);

	CHECK(panthor_emu_munmap_drm(bo_ptr, 8192) == 0);
	struct drm_gem_close gc1 { bo_c.handle, 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_GEM_CLOSE, &gc1) == 0);
	struct drm_panthor_vm_destroy vm_d { vm_c.id, 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_DESTROY, &vm_d) == 0);
	CHECK(panthor_emu_close_drm(fd) == 0);

	std::printf("[PASS] test_uapi_panthor_csf_sync_prime (%d checks)\n", g_checks);
	return 0;
}
