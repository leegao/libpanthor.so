/* SPDX-License-Identifier: MIT */
/*
 * Checkpoint v41 (Phases G6, G7, G8) end-to-end verification test:
 *   - G6.1: Unmodified lifted csf/mali_kbase_csf_firmware_core_dump.c parsing
 *   - G6.2: Async pthread CSF worker woken by DOORBELL_BLOCK_n MMIO writes
 *   - G7.1: Demand-paged SIGSEGV CPU fault handler (grow/shrink/write-to-RO)
 *   - G7.2: Zero-copy USER_BUF via external page registration + LPAE walk
 *   - G8.1: Unlimited sync_file fds (>256), >8 merged fences, dma_fence callbacks
 *   - G8.2: Real async pthread workqueue_struct pool + flush_workqueue/cancel_work_sync
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/sync_file.h>
#include <poll.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <mali_kbase.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <csf/mali_kbase_csf_firmware_core_dump.h>
#include "kbase_ko_host_abi.h"
#include "../src/kbase_ko_lifted_bridge.h"

extern void *kbase_ko_kbdev_create(void);
extern void kbase_ko_kbdev_destroy(void *ptr);
extern uint64_t kbase_ko_csf_worker_get_async_drains(struct kbase_ko_device *dev);
extern uint64_t kbase_ko_get_demand_fault_count(void);
extern uint64_t kbase_ko_get_wq_executed_count(void);
extern void kbase_ko_install_sigsegv_handler(void);
extern void gpu_model_glb_request_job_irq(void *model);
extern void kbase_ko_dump_hang_state(void);

#define V41_CHECK(cond)                                                               \
	do {                                                                          \
		if (!(cond)) {                                                        \
			fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
				#cond);                                               \
			return 1;                                                     \
		}                                                                     \
	} while (0)

static sigjmp_buf g_v41_jmp;
static volatile sig_atomic_t g_v41_segv_caught = 0;
static volatile sig_atomic_t g_v41_trap_armed = 0;
static struct sigaction g_v41_prev_sa;

static void v41_segv_trap(int sig, siginfo_t *si, void *uc)
{
	(void)sig;
	(void)uc;
	if (g_v41_trap_armed) {
		g_v41_segv_caught = 1;
		siglongjmp(g_v41_jmp, 1);
	}
	fprintf(stderr, "UNEXPECTED SIGSEGV at addr=%p\n", si ? si->si_addr : NULL);
	signal(SIGSEGV, SIG_DFL);
	raise(SIGSEGV);
}

/*
 * Probe whether a read or write at `addr` propagates SIGSEGV AFTER the lifted
 * demand-fault handler has had a chance to handle it (installed as prev handler
 * so our demand handler runs first and chains to v41_segv_trap on refusal).
 */
static bool probe_access_raises_segv(volatile uint32_t *addr, bool is_write)
{
	struct sigaction sa;
	memset(&sa, 0, sizeof(sa));
	sa.sa_sigaction = v41_segv_trap;
	sa.sa_flags = SA_SIGINFO;
	sigemptyset(&sa.sa_mask);
	if (sigaction(SIGSEGV, &sa, &g_v41_prev_sa) != 0)
		return false;
	/* Re-install lifted demand handler on top so it handles valid faults and chains refusals. */
	kbase_ko_install_sigsegv_handler();

	g_v41_segv_caught = 0;
	g_v41_trap_armed = 1;
	if (sigsetjmp(g_v41_jmp, 1) == 0) {
		if (is_write) {
			*addr = 0xDEADBEEFU;
		} else {
			volatile uint32_t v = *addr;
			(void)v;
		}
	}
	g_v41_trap_armed = 0;
	sigaction(SIGSEGV, &g_v41_prev_sa, NULL);
	kbase_ko_install_sigsegv_handler();
	return g_v41_segv_caught != 0;
}

static int kbase_handshake(struct kbase_ko_context *ctx)
{
	struct kbase_ioctl_version_check vc;
	memset(&vc, 0, sizeof(vc));
	vc.major = 1;
	vc.minor = 30;
	if (kbase_ko_ioctl(ctx, KBASE_IOCTL_VERSION_CHECK_RESERVED, &vc) != 0)
		return -1;
	struct kbase_ioctl_set_flags sf;
	memset(&sf, 0, sizeof(sf));
	if (kbase_ko_ioctl(ctx, KBASE_IOCTL_SET_FLAGS, &sf) != 0)
		return -1;
	return 0;
}

static int test_g6_coredump_and_async_doorbell(struct kbase_ko_device *dev,
					       struct kbase_ko_context *ctx)
{
	/* G6.1: Verify lifted core_dump entry parser handles a minimal valid entry. */
	void *kbdev_raw = kbase_ko_kbdev_create();
	V41_CHECK(kbdev_raw != NULL);
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_raw;
	u32 bad_entry[2] = { 99U, 0x20000U };
	V41_CHECK(kbase_csf_firmware_core_dump_entry_parse(kbdev, bad_entry) == -EPERM);
	u32 cd_entry[2] = { 1U, 0x20000U }; /* FW_CORE_DUMP_DATA_VERSION=1, mcu_regs_addr */
	V41_CHECK(kbase_csf_firmware_core_dump_entry_parse(kbdev, cd_entry) == 0);
	V41_CHECK(kbdev->csf.fw_core_dump.available == true);
	V41_CHECK(kbdev->csf.fw_core_dump.mcu_regs_addr == 0x20000U);
	kbase_ko_kbdev_destroy(kbdev_raw);
	printf("  [PASS] G6.1 lifted mali_kbase_csf_firmware_core_dump.c entry parse\n");

	/* G6.2: Register + bind a CSF queue and verify async DOORBELL_BLOCK_n drain. */
	union kbase_ioctl_mem_alloc ma_ring;
	memset(&ma_ring, 0, sizeof(ma_ring));
	ma_ring.in.va_pages = 1;
	ma_ring.in.commit_pages = 1;
	ma_ring.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			   BASE_MEM_PROT_GPU_RD | BASE_MEM_SAME_VA;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_MEM_ALLOC, &ma_ring) == 0);
	uint64_t *ring_cpu = (uint64_t *)kbase_ko_mmap(
		ctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)ma_ring.out.gpu_va);
	V41_CHECK(ring_cpu != MAP_FAILED);

	union kbase_ioctl_mem_alloc ma_dst;
	memset(&ma_dst, 0, sizeof(ma_dst));
	ma_dst.in.va_pages = 1;
	ma_dst.in.commit_pages = 1;
	ma_dst.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			  BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_MEM_ALLOC, &ma_dst) == 0);
	volatile uint32_t *dst_cpu = (volatile uint32_t *)kbase_ko_mmap(
		ctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)ma_dst.out.gpu_va);
	V41_CHECK(dst_cpu != MAP_FAILED);
	dst_cpu[0] = 0U;

	union kbase_ioctl_cs_queue_group_create grp;
	memset(&grp, 0, sizeof(grp));
	grp.in.tiler_mask = 1;
	grp.in.fragment_mask = 1;
	grp.in.compute_mask = 1;
	grp.in.cs_min = 1;
	grp.in.priority = 1;
	grp.in.tiler_max = 1;
	grp.in.fragment_max = 1;
	grp.in.compute_max = 1;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &grp) == 0);

	struct kbase_ioctl_cs_queue_register qreg;
	memset(&qreg, 0, sizeof(qreg));
	qreg.buffer_gpu_addr = (uint64_t)(uintptr_t)ring_cpu;
	qreg.buffer_size = 4096;
	qreg.priority = 1;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qreg) == 0);

	union kbase_ioctl_cs_queue_bind qbind;
	memset(&qbind, 0, sizeof(qbind));
	qbind.in.buffer_gpu_addr = (uint64_t)(uintptr_t)ring_cpu;
	qbind.in.group_handle = grp.out.group_handle;
	qbind.in.csi_index = 0;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_CS_QUEUE_BIND, &qbind) == 0);

	void *uio = kbase_ko_mmap(ctx, NULL, 3 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
				  (off_t)qbind.out.mmap_handle);
	V41_CHECK(uio != MAP_FAILED);

	/* Emit MOVE48(r0, dst_va), MOVE48(r2, 0x4141BEEF), SYNC_ADD64([r0], r2). */
	uint64_t dst_gpu_va = (uint64_t)(uintptr_t)dst_cpu;
	ring_cpu[0] = (1ULL << 56) | (0ULL << 48) | (dst_gpu_va & 0xFFFFFFFFFFFFULL);
	ring_cpu[1] = (1ULL << 56) | (2ULL << 48) | 0x4141BEEFULL;
	ring_cpu[2] = (0x33ULL << 56) | (0ULL << 40) | (2ULL << 32) | 1ULL;
	ring_cpu[3] = 0ULL;

	uint64_t *input_page = (uint64_t *)((uint8_t *)uio + 4096);
	uint64_t *output_page = (uint64_t *)((uint8_t *)uio + 2 * 4096);
	input_page[0] = 4U * 8U; /* CS_INSERT = 32 bytes */

	uint64_t drains_before = kbase_ko_csf_worker_get_async_drains(dev);
	struct kbase_ioctl_cs_queue_kick kick;
	memset(&kick, 0, sizeof(kick));
	kick.buffer_gpu_addr = (uint64_t)(uintptr_t)ring_cpu;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_CS_QUEUE_KICK, &kick) == 0);

	bool done = false;
	for (int i = 0; i < 500; i++) {
		if (__atomic_load_n(&output_page[0], __ATOMIC_ACQUIRE) >= 32U &&
		    __atomic_load_n(&dst_cpu[0], __ATOMIC_ACQUIRE) == 0x4141BEEFU) {
			done = true;
			break;
		}
		usleep(1000);
	}
	V41_CHECK(done);
	V41_CHECK(kbase_ko_csf_worker_get_async_drains(dev) > drains_before);

	V41_CHECK(kbase_ko_munmap(ctx, uio, 3 * 4096) == 0);

	struct kbase_ioctl_cs_queue_terminate qterm;
	memset(&qterm, 0, sizeof(qterm));
	qterm.buffer_gpu_addr = (uint64_t)(uintptr_t)ring_cpu;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_CS_QUEUE_TERMINATE, &qterm) == 0);

	struct kbase_ioctl_cs_queue_group_term gterm;
	memset(&gterm, 0, sizeof(gterm));
	gterm.group_handle = grp.out.group_handle;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gterm) == 0);
	V41_CHECK(kbase_ko_munmap(ctx, (void *)dst_cpu, 4096) == 0);
	V41_CHECK(kbase_ko_munmap(ctx, ring_cpu, 4096) == 0);
	printf("  [PASS] G6.2 async DOORBELL_BLOCK_n worker drained queue + clean terminate\n");
	return 0;
}

static int test_g7_demand_fault_and_user_buf(struct kbase_ko_context *ctx)
{
	/* G7.1: Demand-paged SIGSEGV CPU faults (grow, shrink, write-to-RO). */
	union kbase_ioctl_mem_alloc ma;
	memset(&ma, 0, sizeof(ma));
	ma.in.va_pages = 4;
	ma.in.commit_pages = 2;
	ma.in.extension = 1;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
		      BASE_MEM_GROW_ON_GPF | BASE_MEM_SAME_VA;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);

	uint64_t faults_before = kbase_ko_get_demand_fault_count();
	volatile uint32_t *ptr = (volatile uint32_t *)kbase_ko_mmap(
		ctx, NULL, 4 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)ma.out.gpu_va);
	V41_CHECK(ptr != MAP_FAILED);
	/* mmap() must NOT eagerly fault page 0. */
	V41_CHECK(kbase_ko_get_demand_fault_count() == faults_before);

	/* Touching committed pages 0 and 1 must demand-fault them in cleanly. */
	ptr[0] = 0x11110001U;
	ptr[1024] = 0x11110002U;
	V41_CHECK(kbase_ko_get_demand_fault_count() > faults_before);
	V41_CHECK(ptr[0] == 0x11110001U);
	V41_CHECK(ptr[1024] == 0x11110002U);

	/* Uncommitted page 2 must raise real SIGSEGV via VM_FAULT_SIGBUS. */
	V41_CHECK(probe_access_raises_segv(&ptr[2 * 1024], false) == true);

	/* Grow commit to 4 pages: page 2 and page 3 must now demand-fault cleanly. */
	struct kbase_ioctl_mem_commit commit_req;
	memset(&commit_req, 0, sizeof(commit_req));
	commit_req.gpu_addr = (uint64_t)(uintptr_t)ptr;
	commit_req.pages = 4;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_MEM_COMMIT, &commit_req) == 0);
	ptr[2 * 1024] = 0x22220003U;
	ptr[3 * 1024] = 0x22220004U;
	V41_CHECK(ptr[2 * 1024] == 0x22220003U);
	V41_CHECK(ptr[3 * 1024] == 0x22220004U);

	/* Shrink back to 2 pages: page 2 must raise SIGSEGV again. */
	commit_req.pages = 2;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_MEM_COMMIT, &commit_req) == 0);
	V41_CHECK(probe_access_raises_segv(&ptr[2 * 1024], false) == true);
	V41_CHECK(kbase_ko_munmap(ctx, (void *)ptr, 4 * 4096) == 0);

	/* RO allocation: CPU read demand-faults cleanly; CPU write raises SIGSEGV. */
	union kbase_ioctl_mem_alloc ma_ro;
	memset(&ma_ro, 0, sizeof(ma_ro));
	ma_ro.in.va_pages = 1;
	ma_ro.in.commit_pages = 1;
	ma_ro.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_MEM_ALLOC, &ma_ro) == 0);
	volatile uint32_t *ro_ptr = (volatile uint32_t *)kbase_ko_mmap(
		ctx, NULL, 4096, PROT_READ, MAP_SHARED, (off_t)ma_ro.out.gpu_va);
	V41_CHECK(ro_ptr != MAP_FAILED);
	V41_CHECK(probe_access_raises_segv(ro_ptr, false) == false);
	V41_CHECK(probe_access_raises_segv(ro_ptr, true) == true);
	V41_CHECK(kbase_ko_munmap(ctx, (void *)ro_ptr, 4096) == 0);
	printf("  [PASS] G7.1 demand-paged SIGSEGV CPU faults (grow/shrink/write-to-RO)\n");

	/* G7.2: Zero-copy USER_BUF via external page registration + LPAE walk. */
	void *kbdev = kbase_ko_kbdev_create();
	V41_CHECK(kbdev != NULL);
	void *lctx = kbase_ko_lifted_open(kbdev, NULL, NULL, NULL, NULL, NULL);
	V41_CHECK(lctx != NULL);
	V41_CHECK(kbase_ko_lifted_ensure_kctx(lctx) == 0);

	void *host_buf = NULL;
	V41_CHECK(posix_memalign(&host_buf, 4096, 4096) == 0 && host_buf != NULL);
	volatile uint32_t *host_words = (volatile uint32_t *)host_buf;
	host_words[0] = 0xCAFE4101U;

	struct base_mem_import_user_buffer ub;
	memset(&ub, 0, sizeof(ub));
	ub.ptr = (uint64_t)(uintptr_t)host_buf;
	ub.length = 4096;

	union kbase_ioctl_mem_import imp;
	memset(&imp, 0, sizeof(imp));
	imp.in.phandle = (uint64_t)(uintptr_t)&ub;
	imp.in.type = BASE_MEM_IMPORT_TYPE_USER_BUFFER;
	imp.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		       BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_CACHED_CPU;
	V41_CHECK(kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_MEM_IMPORT, &imp) == 0);
	V41_CHECK(imp.out.gpu_va != 0);

	void *ub_mapped = NULL;
	V41_CHECK(kbase_ko_lifted_mmap(lctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
				       (off_t)imp.out.gpu_va, &ub_mapped) == 0);
	V41_CHECK(ub_mapped != NULL);
	uint64_t ub_gpu_va = (uint64_t)(uintptr_t)ub_mapped;

	struct kbase_ioctl_sticky_resource_map srm;
	memset(&srm, 0, sizeof(srm));
	srm.count = 1;
	srm.address = (uint64_t)(uintptr_t)&ub_gpu_va;
	V41_CHECK(kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_STICKY_RESOURCE_MAP, &srm) == 0);

	/* Mutate host_buf AFTER import+pin and verify GPU LPAE resolves the exact host page. */
	host_words[0] = 0xBEEF4102U;
	struct kbase_ko_lpae_result lres;
	V41_CHECK(kbase_ko_lpae_translate(lctx, ub_gpu_va, true, &lres) == 0);
	V41_CHECK(lres.host_ptr == host_buf);
	V41_CHECK(*(volatile uint32_t *)lres.host_ptr == 0xBEEF4102U);

	struct kbase_ioctl_sticky_resource_unmap sru;
	memset(&sru, 0, sizeof(sru));
	sru.count = 1;
	sru.address = (uint64_t)(uintptr_t)&ub_gpu_va;
	V41_CHECK(kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_STICKY_RESOURCE_UNMAP, &sru) == 0);
	/* SAME_VA USER_BUF is freed when its CPU mapping is unmapped via kbase_cpu_vm_close. */
	V41_CHECK(kbase_ko_lifted_munmap(lctx, ub_mapped, 4096) == 0);
	kbase_ko_lifted_close(lctx);
	kbase_ko_kbdev_destroy(kbdev);
	free(host_buf);
	printf("  [PASS] G7.2 zero-copy USER_BUF shares exact host pages with GPU LPAE\n");
	return 0;
}

struct v41_cb_state {
	struct dma_fence_cb cb;
	int fired;
	struct dma_fence *seen_fence;
};

static void v41_fence_cb(struct dma_fence *f, struct dma_fence_cb *cb)
{
	struct v41_cb_state *st = container_of(cb, struct v41_cb_state, cb);
	st->fired++;
	st->seen_fence = f;
}

struct v41_wq_item {
	struct work_struct work;
	pthread_t main_tid;
	int ran_on_worker;
	int executed;
};

static void v41_wq_fn(struct work_struct *w)
{
	struct v41_wq_item *it = container_of(w, struct v41_wq_item, work);
	if (!pthread_equal(pthread_self(), it->main_tid))
		it->ran_on_worker = 1;
	__atomic_add_fetch(&it->executed, 1, __ATOMIC_RELEASE);
}

static int test_g8_sync_file_callbacks_and_wq(void)
{
	/* G8.1a: >256 concurrent live sync_file fds (300 fds). */
	const int N_FDS = 300;
	int fds[300];
	struct dma_fence *fences[300];
	for (int i = 0; i < N_FDS; i++) {
		fences[i] = (struct dma_fence *)calloc(1, sizeof(*fences[i]));
		V41_CHECK(fences[i] != NULL);
		dma_fence_init(fences[i], NULL, NULL, 1, (u64)i);
		struct sync_file *sf = kbase_ko_sync_file_create(fences[i]);
		V41_CHECK(sf != NULL);
		fds[i] = kbase_ko_get_unused_fd_flags(O_CLOEXEC);
		V41_CHECK(fds[i] >= 0);
		kbase_ko_fd_install((unsigned int)fds[i], sf->file);
	}
	struct sync_file_info info;
	memset(&info, 0, sizeof(info));
	V41_CHECK(kbase_ko_sync_file_ioctl(fds[0], SYNC_IOC_FILE_INFO, &info) == 0);
	V41_CHECK(info.num_fences == 1 && info.status == 0);
	memset(&info, 0, sizeof(info));
	V41_CHECK(kbase_ko_sync_file_ioctl(fds[N_FDS - 1], SYNC_IOC_FILE_INFO, &info) == 0);
	V41_CHECK(info.num_fences == 1 && info.status == 0);

	/* G8.1b: Merge 12 fences (>8 cap) and verify composite callback fires on last signal. */
	int merged_fd = fds[0];
	bool merged_owned = false;
	for (int i = 1; i < 12; i++) {
		struct sync_merge_data md;
		memset(&md, 0, sizeof(md));
		snprintf(md.name, sizeof(md.name), "v41_merge_%d", i);
		md.fd2 = fds[i];
		V41_CHECK(kbase_ko_sync_file_ioctl(merged_fd, SYNC_IOC_MERGE, &md) == 0);
		if (merged_owned) {
			kbase_ko_sync_file_notify_close(merged_fd);
			close(merged_fd);
		}
		merged_fd = md.fence;
		merged_owned = true;
	}
	memset(&info, 0, sizeof(info));
	V41_CHECK(kbase_ko_sync_file_ioctl(merged_fd, SYNC_IOC_FILE_INFO, &info) == 0);
	V41_CHECK(info.num_fences == 12 && info.status == 0);

	struct dma_fence *comp_f = kbase_ko_sync_file_get_fence(merged_fd);
	V41_CHECK(comp_f != NULL);
	struct v41_cb_state comp_cb;
	memset(&comp_cb, 0, sizeof(comp_cb));
	V41_CHECK(dma_fence_add_callback(comp_f, &comp_cb.cb, v41_fence_cb) == 0);

	/* G8.1c: Direct dma_fence_add_callback + dma_fence_remove_callback. */
	struct v41_cb_state cb_keep, cb_cancel;
	memset(&cb_keep, 0, sizeof(cb_keep));
	memset(&cb_cancel, 0, sizeof(cb_cancel));
	V41_CHECK(dma_fence_add_callback(fences[0], &cb_keep.cb, v41_fence_cb) == 0);
	V41_CHECK(dma_fence_add_callback(fences[0], &cb_cancel.cb, v41_fence_cb) == 0);
	V41_CHECK(dma_fence_remove_callback(fences[0], &cb_cancel.cb) == true);

	for (int i = 0; i < 11; i++)
		V41_CHECK(kbase_ko_dma_fence_signal(fences[i]) == 0);
	V41_CHECK(cb_keep.fired == 1 && cb_keep.seen_fence == fences[0]);
	V41_CHECK(cb_cancel.fired == 0);
	V41_CHECK(comp_cb.fired == 0);

	/* Signaling the 12th fence must fire the composite callback. */
	V41_CHECK(kbase_ko_dma_fence_signal(fences[11]) == 0);
	V41_CHECK(comp_cb.fired == 1 && comp_cb.seen_fence == comp_f);
	dma_fence_put(comp_f);

	if (merged_owned) {
		kbase_ko_sync_file_notify_close(merged_fd);
		close(merged_fd);
	}
	for (int i = 0; i < N_FDS; i++) {
		kbase_ko_sync_file_notify_close(fds[i]);
		close(fds[i]);
		dma_fence_put(fences[i]);
	}
	printf("  [PASS] G8.1 unlimited sync_file (300 fds, 12-fence merge) + dma_fence callbacks\n");

	/* G8.2: Real async pthread workqueue_struct worker pool. */
	uint64_t wq_before = kbase_ko_get_wq_executed_count();
	struct v41_wq_item items[16];
	pthread_t self = pthread_self();
	for (int i = 0; i < 16; i++) {
		memset(&items[i], 0, sizeof(items[i]));
		items[i].main_tid = self;
		INIT_WORK(&items[i].work, v41_wq_fn);
		V41_CHECK(queue_work(system_wq, &items[i].work) == true);
	}
	flush_workqueue(system_wq);
	for (int i = 0; i < 16; i++) {
		V41_CHECK(__atomic_load_n(&items[i].executed, __ATOMIC_ACQUIRE) == 1);
		V41_CHECK(items[i].ran_on_worker == 1);
	}
	V41_CHECK(kbase_ko_get_wq_executed_count() >= wq_before + 16ULL);
	printf("  [PASS] G8.2 real async pthread workqueue_struct pool (16/16 ran on worker threads)\n");
	return 0;
}

extern void kbase_ko_wq_bind_eventfd(const void *wq, int event_fd);
extern void kbase_ko_wq_unbind_eventfd(const void *wq);
extern void kbase_ko_wq_wake(const void *wq);

struct v60_async_wake_work {
	struct work_struct work;
	const void *wq_key;
};

static void v60_async_wake_fn(struct work_struct *w)
{
	struct v60_async_wake_work *item = container_of(w, struct v60_async_wake_work, work);
	kbase_ko_wq_wake(item->wq_key);
}

struct v60_fence_signal_work {
	struct work_struct work;
	struct dma_fence *fence;
};

static void v60_fence_signal_fn(struct work_struct *w)
{
	struct v60_fence_signal_work *item = container_of(w, struct v60_fence_signal_work, work);
	kbase_ko_dma_fence_signal(item->fence);
}

/*
 * Regression tests for Checkpoint v60 concurrency fixes:
 * (1) Async wake_up_interruptible() on a bound wait_queue_head_t wakes host eventfd.
 * (2) Concurrent dma_fence_signal() vs kbase_ko_fd_install() never loses an eventfd wakeup.
 */
static int test_v60_wq_eventfd_and_fd_install_race(void)
{
	uint64_t fake_wq = 0;
	int efd = kbase_ko_get_unused_fd_flags(O_CLOEXEC);
	V41_CHECK(efd >= 0);

	kbase_ko_wq_bind_eventfd(&fake_wq, efd);
	struct v60_async_wake_work ww;
	memset(&ww, 0, sizeof(ww));
	ww.wq_key = &fake_wq;
	INIT_WORK(&ww.work, v60_async_wake_fn);
	V41_CHECK(queue_work(system_wq, &ww.work) == true);

	struct pollfd pfd = { .fd = efd, .events = POLLIN, .revents = 0 };
	V41_CHECK(poll(&pfd, 1, 1000) == 1 && (pfd.revents & POLLIN) != 0);
	uint64_t val = 0;
	V41_CHECK(read(efd, &val, sizeof(val)) == (ssize_t)sizeof(val) && val >= 1ULL);

	kbase_ko_wq_unbind_eventfd(&fake_wq);
	kbase_ko_wq_wake(&fake_wq);
	pfd.revents = 0;
	V41_CHECK(poll(&pfd, 1, 0) == 0);
	close(efd);

	for (int i = 0; i < 64; i++) {
		struct dma_fence *f = (struct dma_fence *)calloc(1, sizeof(*f));
		V41_CHECK(f != NULL);
		dma_fence_init(f, NULL, NULL, 0x60ULL, (u64)(i + 1));
		struct sync_file *sf = kbase_ko_sync_file_create(f);
		V41_CHECK(sf != NULL);
		int sfd = kbase_ko_get_unused_fd_flags(O_CLOEXEC);
		V41_CHECK(sfd >= 0);

		struct v60_fence_signal_work sw;
		memset(&sw, 0, sizeof(sw));
		sw.fence = f;
		INIT_WORK(&sw.work, v60_fence_signal_fn);
		V41_CHECK(queue_work(system_wq, &sw.work) == true);
		kbase_ko_fd_install((unsigned int)sfd, sf->file);

		struct pollfd spfd = { .fd = sfd, .events = POLLIN, .revents = 0 };
		V41_CHECK(poll(&spfd, 1, 1000) == 1 && (spfd.revents & POLLIN) != 0);

		flush_workqueue(system_wq);
		kbase_ko_sync_file_notify_close(sfd);
		close(sfd);
		dma_fence_put(f);
	}
	printf("  [PASS] v60 async wq->eventfd wake bridge + 64x fd_install/dma_fence_signal TOCTOU stress\n");
	return 0;
}

struct rr_visit_state {
	uint32_t count;
	uint8_t first_csi;
	uint32_t seen_mask;
};

static void rr_visit_cb(void *user, uint32_t slot, uint64_t buf_va, uint32_t buf_sz,
			uint8_t grp_handle, uint8_t csi_index, void *uio,
			void *cs_state, bool *blocked, uint64_t *pending_extract,
			int32_t doorbell_nr)
{
	(void)slot; (void)buf_va; (void)buf_sz; (void)grp_handle;
	(void)uio; (void)cs_state; (void)blocked; (void)pending_extract; (void)doorbell_nr;
	struct rr_visit_state *st = (struct rr_visit_state *)user;
	if (st->count == 0)
		st->first_csi = csi_index;
	st->count++;
	if (csi_index < 32)
		st->seen_mask |= (1u << csi_index);
}

static int test_v177_round_robin_csi_visit_order(struct kbase_ko_context *ctx)
{
	/* Bind two queues (csi=0 and csi=1) and verify kbase_ko_lifted_csf_foreach_bound_queue
	 * rotates the starting index across calls so higher-numbered CSIs are never starved. */
	union kbase_ioctl_mem_alloc ma0, ma1;
	memset(&ma0, 0, sizeof(ma0));
	ma0.in.va_pages = 1;
	ma0.in.commit_pages = 1;
	ma0.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		       BASE_MEM_PROT_GPU_RD | BASE_MEM_SAME_VA;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_MEM_ALLOC, &ma0) == 0);
	void *ring0 = kbase_ko_mmap(ctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
				    (off_t)ma0.out.gpu_va);
	V41_CHECK(ring0 != MAP_FAILED);

	memset(&ma1, 0, sizeof(ma1));
	ma1.in.va_pages = 1;
	ma1.in.commit_pages = 1;
	ma1.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		       BASE_MEM_PROT_GPU_RD | BASE_MEM_SAME_VA;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_MEM_ALLOC, &ma1) == 0);
	void *ring1 = kbase_ko_mmap(ctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
				    (off_t)ma1.out.gpu_va);
	V41_CHECK(ring1 != MAP_FAILED);

	union kbase_ioctl_cs_queue_group_create grp;
	memset(&grp, 0, sizeof(grp));
	grp.in.tiler_mask = 1;
	grp.in.fragment_mask = 1;
	grp.in.compute_mask = 1;
	grp.in.cs_min = 2;
	grp.in.priority = 1;
	grp.in.tiler_max = 1;
	grp.in.fragment_max = 1;
	grp.in.compute_max = 1;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &grp) == 0);

	struct kbase_ioctl_cs_queue_register qreg0, qreg1;
	memset(&qreg0, 0, sizeof(qreg0));
	qreg0.buffer_gpu_addr = (uint64_t)(uintptr_t)ring0;
	qreg0.buffer_size = 4096;
	qreg0.priority = 1;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qreg0) == 0);

	memset(&qreg1, 0, sizeof(qreg1));
	qreg1.buffer_gpu_addr = (uint64_t)(uintptr_t)ring1;
	qreg1.buffer_size = 4096;
	qreg1.priority = 1;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qreg1) == 0);

	union kbase_ioctl_cs_queue_bind qb0, qb1;
	memset(&qb0, 0, sizeof(qb0));
	qb0.in.buffer_gpu_addr = (uint64_t)(uintptr_t)ring0;
	qb0.in.group_handle = grp.out.group_handle;
	qb0.in.csi_index = 0;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_CS_QUEUE_BIND, &qb0) == 0);
	void *uio0 = kbase_ko_mmap(ctx, NULL, 3 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
				   (off_t)qb0.out.mmap_handle);
	V41_CHECK(uio0 != MAP_FAILED);

	memset(&qb1, 0, sizeof(qb1));
	qb1.in.buffer_gpu_addr = (uint64_t)(uintptr_t)ring1;
	qb1.in.group_handle = grp.out.group_handle;
	qb1.in.csi_index = 1;
	V41_CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_CS_QUEUE_BIND, &qb1) == 0);
	void *uio1 = kbase_ko_mmap(ctx, NULL, 3 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
				   (off_t)qb1.out.mmap_handle);
	V41_CHECK(uio1 != MAP_FAILED);

	uint32_t first_seen_mask = 0;
	for (int iter = 0; iter < 64; iter++) {
		struct rr_visit_state st;
		memset(&st, 0, sizeof(st));
		kbase_ko_lifted_csf_foreach_bound_queue(kbase_ko_context_get_lifted(ctx), rr_visit_cb, &st);
		V41_CHECK(st.count >= 2);
		V41_CHECK((st.seen_mask & 0x3u) == 0x3u);
		if (st.first_csi < 32)
			first_seen_mask |= (1u << st.first_csi);
	}
	V41_CHECK((first_seen_mask & 0x3u) == 0x3u);

	V41_CHECK(kbase_ko_munmap(ctx, uio1, 3 * 4096) == 0);
	V41_CHECK(kbase_ko_munmap(ctx, uio0, 3 * 4096) == 0);
	V41_CHECK(kbase_ko_munmap(ctx, ring1, 4096) == 0);
	V41_CHECK(kbase_ko_munmap(ctx, ring0, 4096) == 0);
	printf("  [PASS] v177 round-robin CSI visit-order rotation (both csi=0 and csi=1 lead)\n");
	return 0;
}


/* v222 P5.2: Verify ringing kernel doorbell (gpu_model_glb_request_job_irq) when the calling
 * thread has no TLS g_kbase_doorbell_hook (as on async KCPU CQS_SET workqueue threads) still
 * wakes the CSF worker and drains pending queues, and kbase_ko_dump_hang_state() runs cleanly. */
static int test_v222_async_kernel_doorbell_wakeup(struct kbase_ko_device *dev)
{
	uint64_t drains_before = kbase_ko_csf_worker_get_async_drains(dev);
	/* Simulate async KCPU worker calling kbase_csf_event_signal_notify_gpu() ->
	 * gpu_model_glb_request_job_irq() with TLS g_kbase_doorbell_hook == NULL. */
	gpu_model_glb_request_job_irq(NULL);
	bool woke = false;
	for (int i = 0; i < 200; i++) {
		if (kbase_ko_csf_worker_get_async_drains(dev) > drains_before) {
			woke = true;
			break;
		}
		usleep(1000);
	}
	V41_CHECK(woke);
	kbase_ko_dump_hang_state();
	printf("  [PASS] v222 async kernel doorbell wakeup (drains %llu -> %llu) + hang state dump\n",
	       (unsigned long long)drains_before,
	       (unsigned long long)kbase_ko_csf_worker_get_async_drains(dev));
	return 0;
}

int main(void)
{
	printf("=== Checkpoint v41: Phases G6 / G7 / G8 Verification ===\n");
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	V41_CHECK(dev != NULL);
	struct kbase_ko_context *ctx = kbase_ko_open(dev);
	V41_CHECK(ctx != NULL);
	V41_CHECK(kbase_handshake(ctx) == 0);

	if (test_g6_coredump_and_async_doorbell(dev, ctx) != 0)
		return 1;
	if (test_g7_demand_fault_and_user_buf(ctx) != 0)
		return 1;
	if (test_g8_sync_file_callbacks_and_wq() != 0)
		return 1;
	if (test_v60_wq_eventfd_and_fd_install_race() != 0)
		return 1;
	if (test_v177_round_robin_csi_visit_order(ctx) != 0)
		return 1;
	if (test_v222_async_kernel_doorbell_wakeup(dev) != 0)
		return 1;

	kbase_ko_close(ctx);
	kbase_ko_device_destroy(dev);
	printf("=== Checkpoint v41 PASSED ===\n");
	return 0;
}
