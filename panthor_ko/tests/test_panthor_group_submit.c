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
static uint64_t g_shader_order[16];
static uint32_t g_shader_order_count = 0;

static void on_shader_exec(const struct panthor_emu_shader_event *ev, void *ud)
{
	(void)ud;
	g_shader_hits++;
	if (g_shader_order_count < 16)
		g_shader_order[g_shader_order_count++] = ev->workgroup_x;
	printf("  [shader_hook] opcode=0x%02x shader_va=0x%llx wg=(%u,%u,%u)\n",
	       ev->opcode, (unsigned long long)ev->shader_va,
	       ev->workgroup_x, ev->workgroup_y, ev->workgroup_z);
	fflush(stdout);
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

	/* v173 Target B regression: verify fair per-job round-robin scheduling across
	 * concurrent CS slots in a multi-queue group. Both queue 0 and queue 1 start
	 * blocked on a shared gate sync word while queue 0 has two follow-up jobs
	 * (0x11110000, 0x22220000) and queue 1 has one follow-up job (0x33330000).
	 * Once unblocked, queue 1's job 0x33330000 must run before queue 0's second
	 * job 0x22220000. */
	{
		struct drm_panthor_vm_create vmc2;
		memset(&vmc2, 0, sizeof(vmc2));
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_CREATE, &vmc2) == 0);

		struct drm_panthor_bo_create boc2;
		memset(&boc2, 0, sizeof(boc2));
		boc2.size = 4096;
		boc2.flags = 0;
		boc2.exclusive_vm_id = vmc2.id;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_CREATE, &boc2) == 0);

		struct drm_panthor_bo_mmap_offset bmo2;
		memset(&bmo2, 0, sizeof(bmo2));
		bmo2.handle = boc2.handle;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &bmo2) == 0);

		uint8_t *bo2_cpu = (uint8_t *)panthor_emu_mmap_drm(NULL, 4096, PROT_READ | PROT_WRITE,
								   MAP_SHARED, fd, (int64_t)bmo2.offset);
		CHECK(bo2_cpu != MAP_FAILED);
		memset(bo2_cpu, 0, 4096);

		uint64_t bo2_va = 0x0000000020000000ULL;
		struct drm_panthor_vm_bind_op bind2;
		memset(&bind2, 0, sizeof(bind2));
		bind2.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP;
		bind2.bo_handle = boc2.handle;
		bind2.va = bo2_va;
		bind2.size = 4096;
		struct drm_panthor_vm_bind vmb2;
		memset(&vmb2, 0, sizeof(vmb2));
		vmb2.vm_id = vmc2.id;
		vmb2.ops.stride = sizeof(bind2);
		vmb2.ops.count = 1;
		vmb2.ops.array = (uintptr_t)&bind2;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_BIND, &vmb2) == 0);

		/* Gate sync word at bo2_va + 0x000.
		 * Stream 0 (+0x040, 24B): SYNC_WAIT64(gate > 0)
		 * Stream 1 (+0x080, 40B): RUN_COMPUTE shader_va=0x11110000
		 * Stream 2 (+0x0c0, 40B): RUN_COMPUTE shader_va=0x22220000
		 * Stream 3 (+0x100, 40B): RUN_COMPUTE shader_va=0x33330000
		 * Stream 4 (+0x140, 8B):  NOP (kick) */
		uint64_t *s_wait = (uint64_t *)(bo2_cpu + 0x040);
		s_wait[0] = (0x01ULL << 56) | (40ULL << 48) | (bo2_va + 0x000ULL);
		s_wait[1] = (0x01ULL << 56) | (42ULL << 48) | 0ULL;
		s_wait[2] = (0x35ULL << 56) | (40ULL << 40) | (42ULL << 32) | (1ULL << 28); /* SYNC_WAIT64 GT */

		uint64_t tags[3] = { 11ULL, 22ULL, 33ULL };
		for (int t = 0; t < 3; t++) {
			uint64_t *sc = (uint64_t *)(bo2_cpu + 0x080 + t * 0x040);
			sc[0] = (0x02ULL << 56) | (37ULL << 48) | tags[t]; /* wg_x (r37) */
			sc[1] = (0x02ULL << 56) | (38ULL << 48) | 1ULL;    /* wg_y (r38) */
			sc[2] = (0x02ULL << 56) | (39ULL << 48) | 1ULL;    /* wg_z (r39) */
			sc[3] = (0x02ULL << 56) | (33ULL << 48) | 1ULL;    /* task axis (r33) */
			sc[4] = (0x04ULL << 56); /* RUN_COMPUTE */
		}

		struct drm_panthor_queue_create qcs[2];
		memset(qcs, 0, sizeof(qcs));
		qcs[0].priority = 1; qcs[0].ringbuf_size = 4096;
		qcs[1].priority = 1; qcs[1].ringbuf_size = 4096;

		struct drm_panthor_group_create gc2;
		memset(&gc2, 0, sizeof(gc2));
		gc2.queues.stride = sizeof(qcs[0]);
		gc2.queues.count = 2;
		gc2.queues.array = (uintptr_t)qcs;
		gc2.max_compute_cores = 4;
		gc2.max_fragment_cores = 4;
		gc2.max_tiler_cores = 1;
		gc2.priority = PANTHOR_GROUP_PRIORITY_MEDIUM;
		gc2.compute_core_mask = gpu_info.shader_present;
		gc2.fragment_core_mask = gpu_info.shader_present;
		gc2.tiler_core_mask = gpu_info.tiler_present;
		gc2.vm_id = vmc2.id;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_CREATE, &gc2) == 0);

		struct drm_syncobj_create soc_q0 = {0}, soc_q1 = {0};
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &soc_q0) == 0);
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &soc_q1) == 0);

		struct drm_panthor_sync_op sig_q0 = {0}, sig_q1 = {0};
		sig_q0.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
		sig_q0.handle = soc_q0.handle;
		sig_q1.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
		sig_q1.handle = soc_q1.handle;

		g_shader_order_count = 0;

		struct drm_panthor_queue_submit qsub[5];
		memset(qsub, 0, sizeof(qsub));
		qsub[0].queue_index = 0; qsub[0].stream_size = 24; qsub[0].stream_addr = bo2_va + 0x040;
		qsub[1].queue_index = 0; qsub[1].stream_size = 40; qsub[1].stream_addr = bo2_va + 0x080;
		qsub[2].queue_index = 0; qsub[2].stream_size = 40; qsub[2].stream_addr = bo2_va + 0x0c0;
		qsub[2].syncs.stride = sizeof(sig_q0); qsub[2].syncs.count = 1; qsub[2].syncs.array = (uintptr_t)&sig_q0;
		qsub[3].queue_index = 1; qsub[3].stream_size = 24; qsub[3].stream_addr = bo2_va + 0x040;
		qsub[4].queue_index = 1; qsub[4].stream_size = 40; qsub[4].stream_addr = bo2_va + 0x100;
		qsub[4].syncs.stride = sizeof(sig_q1); qsub[4].syncs.count = 1; qsub[4].syncs.array = (uintptr_t)&sig_q1;

		struct drm_panthor_group_submit gs2;
		memset(&gs2, 0, sizeof(gs2));
		gs2.group_handle = gc2.group_handle;
		gs2.queue_submits.stride = sizeof(qsub[0]);
		gs2.queue_submits.count = 5;
		gs2.queue_submits.array = (uintptr_t)qsub;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs2) == 0);

		/* Release gate and send a kick so both blocked queues resume with their follow-up
		 * jobs already queued in both ring buffers. */
		struct timespec sl = { .tv_sec = 0, .tv_nsec = 10000000L };
		nanosleep(&sl, NULL);
		__atomic_store_n((uint64_t *)(bo2_cpu + 0x000), 1ULL, __ATOMIC_RELEASE);

		struct drm_panthor_queue_submit qkick;
		memset(&qkick, 0, sizeof(qkick));
		qkick.queue_index = 0; qkick.stream_size = 8; qkick.stream_addr = bo2_va + 0x140;
		struct drm_panthor_group_submit gs_kick;
		memset(&gs_kick, 0, sizeof(gs_kick));
		gs_kick.group_handle = gc2.group_handle;
		gs_kick.queue_submits.stride = sizeof(qkick);
		gs_kick.queue_submits.count = 1;
		gs_kick.queue_submits.array = (uintptr_t)&qkick;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs_kick) == 0);

		uint32_t handles[2] = { soc_q0.handle, soc_q1.handle };
		struct drm_syncobj_wait sw2;
		memset(&sw2, 0, sizeof(sw2));
		sw2.handles = (uintptr_t)handles;
		sw2.count_handles = 2;
		sw2.timeout_nsec = monotonic_ns_plus_ms(2000);
		sw2.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_WAIT, &sw2) == 0);

		CHECK(g_shader_order_count == 3);
		CHECK(g_shader_order[0] == 11ULL);
		CHECK(g_shader_order[1] == 33ULL);
		CHECK(g_shader_order[2] == 22ULL);
		printf("  [PASS] v173 Target B: multi-queue round-robin order = 0x%llx -> 0x%llx -> 0x%llx\n",
		       (unsigned long long)g_shader_order[0],
		       (unsigned long long)g_shader_order[1],
		       (unsigned long long)g_shader_order[2]);

		struct drm_panthor_group_destroy gd2 = { .group_handle = gc2.group_handle };
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_DESTROY, &gd2) == 0);
		panthor_emu_munmap_drm(bo2_cpu, 4096);
		struct drm_gem_close gcl2 = { .handle = boc2.handle };
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_GEM_CLOSE, &gcl2) == 0);
		struct drm_panthor_vm_destroy vmd2 = { .id = vmc2.id };
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_DESTROY, &vmd2) == 0);
		struct drm_syncobj_destroy sod0 = { .handle = soc_q0.handle };
		struct drm_syncobj_destroy sod1 = { .handle = soc_q1.handle };
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sod0) == 0);
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sod1) == 0);
	}

	CHECK(panthor_emu_close_drm(fd) == 0);
	printf("PASS: test_panthor_group_submit\n");
	return 0;
}
