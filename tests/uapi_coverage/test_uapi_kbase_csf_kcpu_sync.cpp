// SPDX-License-Identifier: MIT
// E2E Mali kbase UAPI Coverage: CSF Global/Group/Queue/Heap + KCPU CQS & Fence Sync
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <unistd.h>

#include "kbase_ko_host_abi.h"
#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <gpu/arm/midgard/csf/mali_base_csf_kernel.h>

static int g_checks = 0;
#define CHECK(cond) do { \
	g_checks++; \
	if (!(cond)) { \
		std::fprintf(stderr, "FAIL [%s:%d]: %s (errno=%d)\n", __FILE__, __LINE__, #cond, errno); \
		std::exit(1); \
	} \
} while (0)

static uint64_t enc_move48(uint8_t dst, uint64_t imm48)
{
	return (0x01ULL << 56) | (static_cast<uint64_t>(dst) << 48) | (imm48 & 0xFFFFFFFFFFFFULL);
}
static uint64_t enc_move32(uint8_t dst, uint32_t imm)
{
	return (0x02ULL << 56) | (static_cast<uint64_t>(dst) << 48) | imm;
}
static uint64_t enc_sync_add32(uint8_t addr_reg, uint8_t data_reg)
{
	return (0x25ULL << 56) | (static_cast<uint64_t>(addr_reg) << 40) | (static_cast<uint64_t>(data_reg) << 32) | 1ULL;
}

int main()
{
	struct kbase_ko_host_abi abi = kbase_ko_host_abi_default();
	struct kbase_ko_device *kdev = kbase_ko_device_create(&abi);
	CHECK(kdev != nullptr);
	struct kbase_ko_context *kctx = kbase_ko_open(kdev);
	CHECK(kctx != nullptr);

	struct kbase_ioctl_version_check vc { 1, 35 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK, &vc) == 0);
	struct kbase_ioctl_set_flags sf {};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);
	struct kbase_ioctl_mem_jit_init jit_init {};
	jit_init.va_pages = 4096;
	jit_init.max_allocations = 16;
	jit_init.phys_pages = 4096;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_JIT_INIT, &jit_init) == 0);

	/* 1. CS_GET_GLB_IFACE */
	union kbase_ioctl_cs_get_glb_iface glb {};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_GET_GLB_IFACE, &glb) == 0);
	CHECK(glb.out.group_num > 0 && glb.out.total_stream_num > 0);

	/* 2. Allocate SAME_VA CS ringbuffer + CQS page */
	union kbase_ioctl_mem_alloc ma {};
	ma.in.va_pages = 2;
	ma.in.commit_pages = 2;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA |
		      BASE_MEM_CSF_EVENT;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
	void *host_buf = kbase_ko_mmap(kctx, nullptr, 2 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, static_cast<off_t>(ma.out.gpu_va));
	CHECK(host_buf != nullptr);
	uint64_t buf_va = reinterpret_cast<uint64_t>(host_buf);

	/* 3. CS_QUEUE_GROUP_CREATE + CS_QUEUE_REGISTER + CS_QUEUE_BIND + CS_QUEUE_KICK + CS_EVENT_SIGNAL */
	union kbase_ioctl_cs_queue_group_create gc {};
	gc.in.cs_min = 1;
	gc.in.priority = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &gc) == 0);

	struct kbase_ioctl_cs_queue_register qr {};
	qr.buffer_gpu_addr = buf_va;
	qr.buffer_size = 4096;
	qr.priority = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qr) == 0);

	union kbase_ioctl_cs_queue_bind qb {};
	qb.in.buffer_gpu_addr = buf_va;
	qb.in.group_handle = gc.out.group_handle;
	qb.in.csi_index = 0;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &qb) == 0);

	void *user_io = kbase_ko_mmap(kctx, nullptr, 3 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, static_cast<off_t>(qb.out.mmap_handle));
	CHECK(user_io != nullptr);
	auto *cs_insert = reinterpret_cast<volatile uint64_t *>(static_cast<uint8_t *>(user_io) + 0x1000);
	auto *cs_extract = reinterpret_cast<volatile uint64_t *>(static_cast<uint8_t *>(user_io) + 0x2000);

	auto *ring = static_cast<uint64_t *>(host_buf);
	auto *cqs32 = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(host_buf) + 4096);
	*cqs32 = 0;
	ring[0] = enc_move48(0x48, buf_va + 4096);
	ring[1] = enc_move32(0x4a, 1);
	ring[2] = enc_sync_add32(0x48, 0x4a);
	*cs_insert = 3 * 8;

	struct kbase_ioctl_cs_queue_kick qk { buf_va };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_KICK, &qk) == 0);
	for (int w = 0; w < 500 && (*cs_extract != 24 || *cqs32 != 1); w++)
		usleep(1000);
	CHECK(*cs_extract == 24 && *cqs32 == 1);

	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_EVENT_SIGNAL, nullptr) == 0);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_CPU_QUEUE_DUMP, nullptr) == 0);

	uint64_t cf_queues[1] = { buf_va };
	struct kbase_ioctl_queue_group_clear_faults cf {};
	cf.addr = reinterpret_cast<uint64_t>(cf_queues);
	cf.nr_queues = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_QUEUE_GROUP_CLEAR_FAULTS, &cf) == 0);

	/* 4. MEM_JIT_INIT + CS_TILER_HEAP_INIT + CS_TILER_HEAP_SIZE + CS_TILER_HEAP_TERM */

	union kbase_ioctl_cs_tiler_heap_init thi {};
	thi.in.chunk_size = 128 * 1024;
	thi.in.initial_chunks = 2;
	thi.in.max_chunks = 8;
	thi.in.target_in_flight = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_INIT, &thi) == 0);

#ifdef KBASE_IOCTL_CS_TILER_HEAP_SIZE
	union kbase_ioctl_cs_tiler_heap_size ths {};
	ths.in.heap_ptr = thi.out.gpu_heap_va;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_SIZE, &ths) == 0);
	CHECK(ths.out.size == 2 * 128 * 1024);
#endif

	struct kbase_ioctl_cs_tiler_heap_term tht { thi.out.gpu_heap_va };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_TERM, &tht) == 0);

	/* 5. STREAM_CREATE + FENCE_VALIDATE + KCPU_QUEUE_{CREATE, ENQUEUE, DELETE} */
	struct kbase_ioctl_stream_create sc {};
	std::snprintf(sc.name, sizeof(sc.name), "uapi_stream");
	int sfd = kbase_ko_ioctl(kctx, KBASE_IOCTL_STREAM_CREATE, &sc);
	CHECK(sfd >= 0);

	struct kbase_ioctl_fence_validate fv { sfd };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_FENCE_VALIDATE, &fv) == -EINVAL);

	struct kbase_ioctl_kcpu_queue_new kn {};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_CREATE, &kn) == 0);

	struct base_cqs_set cqs_set { buf_va + 4096 };
	struct base_cqs_wait_info cqs_wait { buf_va + 4096, 1, 0 };
	struct base_fence bf { { sfd, sfd } };

	struct base_kcpu_command cmds[3] {};
	cmds[0].type = BASE_KCPU_COMMAND_TYPE_CQS_SET;
	cmds[0].info.cqs_set.objs = reinterpret_cast<uint64_t>(&cqs_set);
	cmds[0].info.cqs_set.nr_objs = 1;
	cmds[1].type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT;
	cmds[1].info.cqs_wait.objs = reinterpret_cast<uint64_t>(&cqs_wait);
	cmds[1].info.cqs_wait.nr_objs = 1;
	cmds[2].type = BASE_KCPU_COMMAND_TYPE_FENCE_SIGNAL;
	cmds[2].info.fence.fence = reinterpret_cast<uint64_t>(&bf);

	for (int ci = 0; ci < 3; ci++) {
		struct kbase_ioctl_kcpu_queue_enqueue ke {};
		ke.addr = reinterpret_cast<uint64_t>(&cmds[ci]);
		ke.nr_commands = 1;
		ke.id = kn.id;
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &ke) == 0);
	}
	CHECK(*cqs32 == 2);

	CHECK(bf.basep.fd >= 0);
	struct pollfd pfd { bf.basep.fd, POLLIN, 0 };
	CHECK(poll(&pfd, 1, 10) == 1 && (pfd.revents & POLLIN));
	if (bf.basep.fd >= 0 && bf.basep.fd != sfd)
		close(bf.basep.fd);
	close(sfd);

	struct kbase_ioctl_kcpu_queue_delete kd { kn.id, {} };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_DELETE, &kd) == 0);

	/* 6. CS_QUEUE_TERMINATE + CS_QUEUE_GROUP_TERMINATE */
	struct kbase_ioctl_cs_queue_terminate qt { buf_va };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_TERMINATE, &qt) == 0);
	struct kbase_ioctl_cs_queue_group_term gt { gc.out.group_handle, {} };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gt) == 0);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(kdev);
	std::printf("[PASS] test_uapi_kbase_csf_kcpu_sync (%d checks)\n", g_checks);
	return 0;
}
