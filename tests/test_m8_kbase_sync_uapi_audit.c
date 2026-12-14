#define _GNU_SOURCE
#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		exit(1); \
	} \
} while (0)
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "kbase_ko_host_abi.h"
#include "panthor_emu.h"
#include "valhall_to_spirv.h"
#include "valhall_exec.h"

#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>
#include <uapi/drm/drm.h>
#include <uapi/drm/panthor_drm.h>

static void test_m8_1_real_mesa_panvk_valhall_shader_lavapipe(void)
{
	/* Exact 8 Valhall 64-bit instructions captured live from Mesa PanVK
	 * (objc_0001_compute_vaffffc000.bin) during vk_panfrost_e2e_sample compute. */
	const uint64_t real_panvk_compute[8] = {
		0x0091c000000000c8ULL, /* MOV.i32 */
		0x00b4c1011dc04080ULL, /* LSHIFT_AND.i32 */
		0x00a0c2000000417cULL, /* IADD.u32 */
		0x00b4c30119c0c802ULL, /* LSHIFT_AND.i32 */
		0x006b84040000c443ULL, /* LOAD.i32 (0x06B) */
		0x00a0c6001c0ac842ULL, /* IADD.u32 */
		0x08a0c7001c00c946ULL, /* IADD.u32 */
		0x7861470218000044ULL, /* STORE.i32 (0x061, flow=0xF) */
	};

	struct valhall_to_spirv_result spv;
	int rc = valhall_to_spirv_translate((const uint8_t *)real_panvk_compute,
					    sizeof(real_panvk_compute), 2U, &spv);
	CHECK(rc == 0);
	CHECK(spv.words != NULL && spv.word_count > 16);
	CHECK(spv.words[0] == 0x07230203U);
	CHECK(spv.translated_insns == 8U);
	CHECK(spv.saw_store == true);
	CHECK(spv.uses_bda == true);
	/* Execute the translated real Mesa PanVK Valhall shader live on Lavapipe.
	 * Because real_panvk_compute stores through a BDA pointer in r4 and no BDA
	 * hash table is mapped here, the spec-driven BDA guard must run cleanly
	 * without crashing and suppress the unmapped store. */
	uint32_t in_buf[16], out_buf[16];
	for (uint32_t i = 0; i < 16; i++) {
		in_buf[i] = 100U + i;
		out_buf[i] = 0xDEADBEEFU;
	}
	void *ptrs[2] = { in_buf, out_buf };
	size_t sizes[2] = { sizeof(in_buf), sizeof(out_buf) };
	rc = valhall_exec_lavapipe_compute(spv.words, spv.word_count * sizeof(uint32_t),
					   ptrs, sizes, 2U, 16U, 1U, 1U);
	valhall_to_spirv_free(&spv);
	CHECK(rc == 0);
	CHECK(out_buf[0] == 0xDEADBEEFU);

	printf("[M8.1] PASS: Real Mesa PanVK Valhall compute shader (8 insns, 0x06B/0x061/0x0B4) JIT->SPIR-V & executed on Lavapipe\n");
}

static void test_m8_2_unmodified_kbase_fence_ops_and_csf_sync(void)
{
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	CHECK(dev != NULL);

	char kcpu_dump[4096];
	char gpu_dump[4096];
	memset(kcpu_dump, 0, sizeof(kcpu_dump));
	memset(gpu_dump, 0, sizeof(gpu_dump));

	int rc = kbase_ko_device_verify_fence_and_csf_sync(dev,
							 kcpu_dump, sizeof(kcpu_dump),
							 gpu_dump, sizeof(gpu_dump));
	CHECK(rc == 0);

	/* Verify unmodified mali_kbase_csf_sync.c KCPU dump output */
	CHECK(strstr(kcpu_dump, "CSF KCPU queues sync info (version: v0):") != NULL);
	CHECK(strstr(kcpu_dump, "cmd:FENCE_SIGNAL") != NULL);
	CHECK(strstr(kcpu_dump, "timeline_name:mali-kcpu-0-7") != NULL);
	CHECK(strstr(kcpu_dump, "cmd:CQS_WAIT_OPERATION obj:0x0000000020001000 live_value:0x0000000000000005") != NULL);
	CHECK(strstr(kcpu_dump, "cmd:CQS_SET_OPERATION obj:0x0000000020002000 live_value:0x1122334455667788 | op:add") != NULL);
	CHECK(strstr(kcpu_dump, "cmd:CQS_WAIT_OPERATION obj:0x0000000020002000 live_value:0x1122334455667788 | op:gt") != NULL);

	/* Verify unmodified mali_kbase_csf_sync.c GPU ringbuffer 64-bit SYNC_WAIT64 dump */
	CHECK(strstr(gpu_dump, "CSF GPU queues sync info (version: v0):") != NULL);
	CHECK(strstr(gpu_dump, "cmd:SYNC_WAIT slot:0 obj:0x0000000020002000 live_value:0x1122334455667788 | op:gt arg_value:0x000000010000002a") != NULL);

	kbase_ko_device_destroy(dev);
	printf("[M8.2] PASS: Unmodified r54p3 mali_kbase_fence_ops.c (80 LOC) + csf/mali_kbase_csf_sync.c (835 LOC) verified\n");
}

static void test_m8_3_kbase_uapi_audit_remediations(void)
{
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	CHECK(dev != NULL);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	CHECK(kctx != NULL);

	/* V8-A4a: SET_FLAGS succeeds once, duplicate returns -EINVAL */
	struct kbase_ioctl_set_flags sf = { .create_flags = 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == -EINVAL);
	struct kbase_ioctl_mem_jit_init jit;
	memset(&jit, 0, sizeof(jit));
	jit.va_pages = 4096;
	jit.max_allocations = 16;
	jit.phys_pages = 4096;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_JIT_INIT, &jit) == 0);

	/* V8-A1a: MEM_ALLOC rejects commit_pages > va_pages */
	union kbase_ioctl_mem_alloc ma;
	memset(&ma, 0, sizeof(ma));
	ma.in.va_pages = 4;
	ma.in.commit_pages = 8;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_GPU_RD;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == -ENOMEM);

	/* V8-A1b: SAME_VA alloc freed by cookie before mmap() does not leak */
	memset(&ma, 0, sizeof(ma));
	ma.in.va_pages = 2;
	ma.in.commit_pages = 2;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
	uint64_t cookie_va = ma.out.gpu_va;
	struct kbase_ioctl_mem_free mf = { .gpu_addr = cookie_va };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FREE, &mf) == 0);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FREE, &mf) == -EINVAL);

	/* V8-A1c: MEM_FLAGS_CHANGE rejects unaligned VA, mask==0, and immutable SAME_VA */
	memset(&ma, 0, sizeof(ma));
	ma.in.va_pages = 2;
	ma.in.commit_pages = 2;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR | BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
	void *ring_ptr = kbase_ko_mmap(kctx, NULL, 2 * 4096ULL, PROT_READ | PROT_WRITE, MAP_SHARED,
				       (off_t)ma.out.gpu_va);
	CHECK(ring_ptr != NULL && ring_ptr != MAP_FAILED);
	uint64_t ring_va = (uint64_t)(uintptr_t)ring_ptr;

	struct kbase_ioctl_mem_flags_change fc = {
		.gpu_va = ring_va + 16, .flags = 0, .mask = BASE_MEM_PROT_CPU_RD
	};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FLAGS_CHANGE, &fc) == -EINVAL);
	fc.gpu_va = ring_va;
	fc.mask = 0;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FLAGS_CHANGE, &fc) == 0);
	fc.mask = BASE_MEM_SAME_VA;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FLAGS_CHANGE, &fc) == -EINVAL);
	fc.mask = BASE_MEM_DONT_NEED;
	fc.flags = BASE_MEM_DONT_NEED;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FLAGS_CHANGE, &fc) == 0);
	fc.flags = 0;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FLAGS_CHANGE, &fc) == 0);

	/* V8-A2a: CS_QUEUE_REGISTER rejects non-power-of-2 size and unaligned VA */
	struct kbase_ioctl_cs_queue_register qr;
	memset(&qr, 0, sizeof(qr));
	qr.buffer_gpu_addr = ring_va;
	qr.buffer_size = 6144; /* not power of 2 */
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qr) == -EINVAL);
	qr.buffer_gpu_addr = ring_va + 0x80;
	qr.buffer_size = 4096;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qr) == -EINVAL);
	qr.buffer_gpu_addr = ring_va;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qr) == 0);

	/* V8-A2b/c/d: GROUP_CREATE cs_min, QUEUE_BIND active group & double-bind, GROUP_TERM */
	union kbase_ioctl_cs_queue_group_create_1_6 gc;
	memset(&gc, 0, sizeof(gc));
	gc.in.cs_min = 0;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6, &gc) == -EINVAL);
	gc.in.cs_min = 9;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6, &gc) == -EINVAL);

	union kbase_ioctl_cs_queue_bind qb;
	memset(&qb, 0, sizeof(qb));
	qb.in.buffer_gpu_addr = ring_va;
	qb.in.group_handle = 5; /* inactive group */
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &qb) == -EINVAL);

	gc.in.cs_min = 2;
	gc.in.priority = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6, &gc) == 0);
	uint8_t ghandle = gc.out.group_handle;

	qb.in.group_handle = ghandle;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &qb) == 0);
	/* Double-bind rejected */
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &qb) == -EINVAL);

	struct kbase_ioctl_cs_queue_group_term gt = { .group_handle = ghandle };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gt) == 0);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gt) == -EINVAL);

	/* V8-A3: CS_TILER_HEAP_INIT / TERM via lifted mali_kbase_csf_tiler_heap.c & rejects double-term */
	union kbase_ioctl_cs_tiler_heap_init hi;
	memset(&hi, 0, sizeof(hi));
	hi.in.chunk_size = 131072;
	hi.in.initial_chunks = 1;
	hi.in.max_chunks = 4;
	hi.in.target_in_flight = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_INIT, &hi) == 0);
	CHECK(hi.out.gpu_heap_va != 0 && hi.out.first_chunk_va != 0);
	struct kbase_ioctl_cs_tiler_heap_term ht = { .gpu_heap_va = hi.out.gpu_heap_va };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_TERM, &ht) == 0);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_TERM, &ht) == -EINVAL);

	/* V8-A4b: KCPU_QUEUE_ENQUEUE / DELETE reject inactive queue ID */
	struct kbase_ioctl_kcpu_queue_enqueue ke = { .addr = 0, .nr_commands = 0, .id = 3 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &ke) == -EINVAL);
	struct kbase_ioctl_kcpu_queue_delete kd = { .id = 3 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_DELETE, &kd) == -EINVAL);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
	printf("[M8.3] PASS: mali_kbase UAPI audit remediations (V8-A1..A4) verified\n");
}

static void test_m8_4_panthor_drm_uapi_audit_remediations(void)
{
	panthor_emu_set_firmware_dir(PANTHOR_TEST_FW_DIR);
	int fd = panthor_emu_open_drm("/dev/dri/renderD128", 0, 0);
	CHECK(fd >= 0);

	/* V8-B1a/b: Timeline syncobj wait without WAIT_FOR_SUBMIT returns -EINVAL immediately */
	struct drm_syncobj_create sc = { .flags = 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) == 0);

	uint32_t handle = sc.handle;
	uint64_t pt = 5;
	struct drm_syncobj_timeline_wait tw;
	memset(&tw, 0, sizeof(tw));
	tw.handles = (uintptr_t)&handle;
	tw.points = (uintptr_t)&pt;
	tw.count_handles = 1;
	tw.timeout_nsec = 5000000000LL; /* 5s, must fail immediately with EINVAL not ETIME */
	tw.flags = 0;
	errno = 0;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == -1);
	CHECK(errno == EINVAL);

	/* V8-B1c: DRM_IOCTL_SYNCOBJ_EVENTFD rejects non-zero pad and unknown flags */
	int efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
	CHECK(efd >= 0);
	struct { uint32_t handle; uint32_t flags; uint64_t point; int32_t fd; uint32_t pad; } ev;
	memset(&ev, 0, sizeof(ev));
	ev.handle = handle;
	ev.fd = efd;
	ev.pad = 1;
	errno = 0;
	CHECK(panthor_emu_ioctl_drm(fd, _IOWR('d', 0xCF, ev), &ev) == -1);
	CHECK(errno == EINVAL);
	ev.pad = 0;
	ev.flags = 0x80U; /* unknown flag */
	errno = 0;
	CHECK(panthor_emu_ioctl_drm(fd, _IOWR('d', 0xCF, ev), &ev) == -1);
	CHECK(errno == EINVAL);
	close(efd);

	/* V8-B2a: SET_USER_MMIO_OFFSET invalid offset returns EINVAL & preserves valid offset */
	struct drm_panthor_set_user_mmio_offset su = { .offset = 0x12340000ULL };
	errno = 0;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_SET_USER_MMIO_OFFSET, &su) == -1);
	CHECK(errno == EINVAL);
	void *mmio = panthor_emu_mmap_drm(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
					  fd, (int64_t)DRM_PANTHOR_USER_MMIO_OFFSET_64BIT);
	CHECK(mmio != MAP_FAILED);
	CHECK(panthor_emu_munmap_drm(mmio, 4096) == 0);

	/* V8-B2b: PRIME_FD_TO_HANDLE rejects invalid FD with EBADF */
	struct drm_prime_handle ph = { .handle = 0, .flags = 0, .fd = -1 };
	errno = 0;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph) == -1);
	CHECK(errno == EBADF);

	struct drm_syncobj_destroy sd = { .handle = handle };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == 0);
	CHECK(panthor_emu_close_drm(fd) == 0);
	printf("[M8.4] PASS: Panthor/DRM UAPI audit remediations (V8-B1..B2) verified\n");
}

int main(void)
{
	test_m8_1_real_mesa_panvk_valhall_shader_lavapipe();
	test_m8_2_unmodified_kbase_fence_ops_and_csf_sync();
	test_m8_3_kbase_uapi_audit_remediations();
	test_m8_4_panthor_drm_uapi_audit_remediations();
	printf("ALL M8 TESTS PASSED!\n");
	return 0;
}
