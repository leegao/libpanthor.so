/* SPDX-License-Identifier: MIT */
/*
 * End-to-end UAPI test exercising unmodified `panthor_drv.c`, `panthor_device.c`,
 * `panthor_mmu.c`, `panthor_fw.c`, `panthor_heap.c`, `panthor_sched.c`, and
 * `ukshim_drm_syncobj.c` through `panthor_emu_kernel_bridge.c`:
 *
 *   open -> DEV_QUERY -> VM_CREATE -> BO_CREATE -> BO_MMAP_OFFSET -> mmap ->
 *   VM_BIND -> TILER_HEAP_CREATE -> SYNCOBJ_CREATE -> GROUP_CREATE ->
 *   GROUP_SUBMIT (CSF RUN_COMPUTE) -> SYNCOBJ_WAIT -> stats & teardown.
 */
#define _GNU_SOURCE
#include "panthor_emu.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); abort(); } } while (0)
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>

#ifndef __user
#define __user
#endif
#include <linux/types.h>
#include <drm/drm.h>
#include <drm/panthor_drm.h>

static uint32_t g_shader_hits = 0;

static void on_shader_exec(const struct panthor_emu_shader_event *ev, void *ud)
{
	(void)ud;
	g_shader_hits++;
	printf("  [shader_hook] opcode=0x%02x shader_va=0x%llx wg=(%u,%u,%u)\n",
	       ev->opcode, (unsigned long long)ev->shader_va,
	       ev->workgroup_x, ev->workgroup_y, ev->workgroup_z);
}

static int64_t monotonic_ns_plus_ms(int64_t add_ms)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec + add_ms * 1000000LL;
}

int main(void)
{
	printf("=== test_panthor_group_submit (M2 Phase P3 E2E UAPI) ===\n");
	panthor_emu_set_firmware_dir(PANTHOR_TEST_FW_DIR);
	panthor_emu_set_shader_hook(on_shader_exec, NULL);

	int fd = panthor_emu_open_drm("/dev/dri/renderD128", O_RDWR, 0);
	CHECK(fd >= 0);
	CHECK(panthor_emu_is_panthor_fd(fd) == 1);

	/* 1. DEV_QUERY: GPU_INFO & CSIF_INFO */
	struct drm_panthor_gpu_info gpu_info;
	memset(&gpu_info, 0, sizeof(gpu_info));
	struct drm_panthor_dev_query q;
	memset(&q, 0, sizeof(q));
	q.type = DRM_PANTHOR_DEV_QUERY_GPU_INFO;
	q.size = sizeof(gpu_info);
	q.pointer = (uintptr_t)&gpu_info;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	printf("  GPU_INFO: gpu_id=0x%08x l2=0x%08x csf_id=0x%08x tex0=0x%08x\n",
	       gpu_info.gpu_id, gpu_info.l2_features, gpu_info.csf_id, gpu_info.texture_features[0]);
	CHECK(gpu_info.gpu_id != 0);
	CHECK(gpu_info.l2_features == 0x07130206U);
	CHECK(gpu_info.texture_features[0] == 0xC1FE001EU);

	struct drm_panthor_csif_info csif_info;
	memset(&csif_info, 0, sizeof(csif_info));
	memset(&q, 0, sizeof(q));
	q.type = DRM_PANTHOR_DEV_QUERY_CSIF_INFO;
	q.size = sizeof(csif_info);
	q.pointer = (uintptr_t)&csif_info;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	printf("  CSIF_INFO: csgs=%u cs=%u regs=%u sb=%u\n",
	       csif_info.csg_slot_count, csif_info.cs_slot_count,
	       csif_info.cs_reg_count, csif_info.scoreboard_slot_count);
	CHECK(csif_info.csg_slot_count >= 4);
	CHECK(csif_info.cs_slot_count >= 8);

	/* 2. VM_CREATE */
	struct drm_panthor_vm_create vmc;
	memset(&vmc, 0, sizeof(vmc));
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_CREATE, &vmc) == 0);
	CHECK(vmc.id > 0);
	printf("  VM_CREATE: vm_id=%u user_va_range=0x%llx\n",
	       vmc.id, (unsigned long long)vmc.user_va_range);

	/* 3. BO_CREATE + BO_MMAP_OFFSET + mmap */
	struct drm_panthor_bo_create boc;
	memset(&boc, 0, sizeof(boc));
	boc.size = 4096;
	boc.flags = 0;
	boc.exclusive_vm_id = vmc.id;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_CREATE, &boc) == 0);
	CHECK(boc.handle > 0);

	struct drm_panthor_bo_mmap_offset bmo;
	memset(&bmo, 0, sizeof(bmo));
	bmo.handle = boc.handle;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &bmo) == 0);
	CHECK(bmo.offset != 0); /* Audit S-02 regression check */
	printf("  BO_CREATE: handle=%u mmap_offset=0x%llx\n",
	       boc.handle, (unsigned long long)bmo.offset);

	void *cs_cpu = panthor_emu_mmap_drm(NULL, 4096, PROT_READ | PROT_WRITE,
					    MAP_SHARED, fd, (int64_t)bmo.offset);
	CHECK(cs_cpu != MAP_FAILED);

	/* Emit real CSF instructions into the mapped memfd BO:
	 *   MOVE48 r40, 0x00010000 (SRDT/SPD VA)
	 *   MOVE32 r44, 4 (wg_x)
	 *   MOVE32 r45, 2 (wg_y)
	 *   MOVE32 r46, 1 (wg_z)
	 *   RUN_COMPUTE (opcode 0x07)
	 */
	uint64_t *insns = (uint64_t *)cs_cpu;
	insns[0] = (0x01ULL << 56) | (40ULL << 48) | 0x00010000ULL;
	insns[1] = (0x02ULL << 56) | (44ULL << 48) | 4ULL;
	insns[2] = (0x02ULL << 56) | (45ULL << 48) | 2ULL;
	insns[3] = (0x02ULL << 56) | (46ULL << 48) | 1ULL;
	insns[4] = (0x07ULL << 56) | (0ULL << 48);

	/* 4. VM_BIND */
	uint64_t cs_gpu_va = 0x0000000010000000ULL;
	struct drm_panthor_vm_bind_op bind_op;
	memset(&bind_op, 0, sizeof(bind_op));
	bind_op.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP;
	bind_op.bo_handle = boc.handle;
	bind_op.bo_offset = 0;
	bind_op.va = cs_gpu_va;
	bind_op.size = 4096;

	struct drm_panthor_vm_bind vmb;
	memset(&vmb, 0, sizeof(vmb));
	vmb.vm_id = vmc.id;
	vmb.flags = 0; /* Synchronous VM_BIND */
	vmb.ops.stride = sizeof(bind_op);
	vmb.ops.count = 1;
	vmb.ops.array = (uintptr_t)&bind_op;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_BIND, &vmb) == 0);
	printf("  VM_BIND: mapped handle=%u at gpu_va=0x%llx\n",
	       boc.handle, (unsigned long long)cs_gpu_va);

	/* 5. TILER_HEAP_CREATE */
	struct drm_panthor_tiler_heap_create thc;
	memset(&thc, 0, sizeof(thc));
	thc.vm_id = vmc.id;
	thc.initial_chunk_count = 2;
	thc.chunk_size = 128 * 1024;
	thc.max_chunks = 8;
	thc.target_in_flight = 1;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_TILER_HEAP_CREATE, &thc) == 0);
	CHECK(thc.handle > 0);
	printf("  TILER_HEAP_CREATE: handle=%u ctx_va=0x%llx\n",
	       thc.handle, (unsigned long long)thc.tiler_heap_ctx_gpu_va);

	/* 6. SYNCOBJ_CREATE */
	struct drm_syncobj_create soc;
	memset(&soc, 0, sizeof(soc));
	soc.flags = 0;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &soc) == 0);
	CHECK(soc.handle > 0);

	/* 7. GROUP_CREATE */
	struct drm_panthor_queue_create qc;
	memset(&qc, 0, sizeof(qc));
	qc.priority = 1;
	qc.ringbuf_size = 4096;

	struct drm_panthor_group_create gc;
	memset(&gc, 0, sizeof(gc));
	gc.queues.stride = sizeof(qc);
	gc.queues.count = 1;
	gc.queues.array = (uintptr_t)&qc;
	gc.max_compute_cores = 4;
	gc.max_fragment_cores = 4;
	gc.max_tiler_cores = 1;
	gc.priority = PANTHOR_GROUP_PRIORITY_MEDIUM;
	gc.compute_core_mask = gpu_info.shader_present;
	gc.fragment_core_mask = gpu_info.shader_present;
	gc.tiler_core_mask = gpu_info.tiler_present;
	gc.vm_id = vmc.id;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_CREATE, &gc) == 0);
	CHECK(gc.group_handle > 0);
	printf("  GROUP_CREATE: group_handle=%u\n", gc.group_handle);

	/* 8. GROUP_SUBMIT with SIGNAL syncop */
	struct drm_panthor_sync_op sync_op;
	memset(&sync_op, 0, sizeof(sync_op));
	sync_op.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
	sync_op.handle = soc.handle;

	struct drm_panthor_queue_submit qs;
	memset(&qs, 0, sizeof(qs));
	qs.queue_index = 0;
	qs.stream_size = 5 * sizeof(uint64_t);
	qs.stream_addr = cs_gpu_va;
	qs.latest_flush = 1;
	qs.syncs.stride = sizeof(sync_op);
	qs.syncs.count = 1;
	qs.syncs.array = (uintptr_t)&sync_op;

	struct drm_panthor_group_submit gs;
	memset(&gs, 0, sizeof(gs));
	gs.group_handle = gc.group_handle;
	gs.queue_submits.stride = sizeof(qs);
	gs.queue_submits.count = 1;
	gs.queue_submits.array = (uintptr_t)&qs;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs) == 0);
	printf("  GROUP_SUBMIT: submitted 40B CSF stream to group=%u\n", gc.group_handle);

	/* 9. SYNCOBJ_WAIT: verify hardware ring execution signaled completion fence! */
	struct drm_syncobj_wait sw;
	memset(&sw, 0, sizeof(sw));
	sw.handles = (uintptr_t)&soc.handle;
	sw.count_handles = 1;
	sw.timeout_nsec = monotonic_ns_plus_ms(2000);
	sw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
	int wret = panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_WAIT, &sw);
	CHECK(wret == 0);
	printf("  SYNCOBJ_WAIT: signaled! shader_hits=%u\n", g_shader_hits);

	struct panthor_emu_stats st;
	panthor_emu_get_stats(&st);
	printf("  STATS: vm_creates=%llu bo_creates=%llu vm_binds=%llu group_creates=%llu "
	       "group_submits=%llu csf_rings=%llu shaders=%llu sync_ops=%llu\n",
	       (unsigned long long)st.vm_creates,
	       (unsigned long long)st.bo_creates,
	       (unsigned long long)st.vm_binds,
	       (unsigned long long)st.group_creates,
	       (unsigned long long)st.group_submits,
	       (unsigned long long)st.csf_rings_executed,
	       (unsigned long long)st.shaders_executed,
	       (unsigned long long)st.csf_sync_ops);
	CHECK(st.vm_creates >= 1);
	CHECK(st.bo_creates >= 1);
	CHECK(st.vm_binds >= 1);
	CHECK(st.group_creates >= 1);
	CHECK(st.group_submits >= 1);
	CHECK(st.csf_rings_executed >= 1);
	CHECK(st.shaders_executed >= 1);
	CHECK(g_shader_hits >= 1);

	/* 10. Teardown */
	struct drm_panthor_group_destroy gd = { .group_handle = gc.group_handle };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_DESTROY, &gd) == 0);

	struct drm_panthor_tiler_heap_destroy thd = { .handle = thc.handle };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_TILER_HEAP_DESTROY, &thd) == 0);

	panthor_emu_munmap_drm(cs_cpu, 4096);

	struct drm_gem_close gcl = { .handle = boc.handle };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_GEM_CLOSE, &gcl) == 0);

	struct drm_panthor_vm_destroy vmd = { .id = vmc.id };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_DESTROY, &vmd) == 0);

	struct drm_syncobj_destroy sod = { .handle = soc.handle };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sod) == 0);

	CHECK(panthor_emu_close_drm(fd) == 0);
	printf("PASS: test_panthor_group_submit\n");
	return 0;
}
