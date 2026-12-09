#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include "lifted_csffw.h"
#include <sys/mman.h>
#include "mali_emu_log.h"
#include "mali_uapi_recorder.h"
#include "kbase_ko_host_abi.h"
#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <gpu/arm/midgard/csf/mali_base_csf_kernel.h>

static int g_checks = 0;
#define CHECK(cond) do { \
	g_checks++; \
	if (!(cond)) { \
		fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
		exit(1); \
	} \
} while (0)

static uint64_t enc_move32(uint8_t dst, uint32_t imm)
{
	return (0x02ULL << 56) | ((uint64_t)dst << 48) | (uint64_t)imm;
}

static uint64_t enc_move48(uint8_t dst, uint64_t imm48)
{
	return (0x01ULL << 56) | ((uint64_t)dst << 48) | (imm48 & 0xFFFFFFFFFFFFULL);
}

static uint64_t enc_logic_op32(uint8_t dst, uint8_t s0, uint8_t s1, uint8_t mode, uint8_t index)
{
	return (0x13ULL << 56) | ((uint64_t)dst << 48) | ((uint64_t)s0 << 40) |
	       ((uint64_t)s1 << 32) | ((uint64_t)(index & 1U) << 4) | (uint64_t)(mode & 0xFU);
}

static uint64_t enc_load_multiple(uint8_t base_reg, uint8_t addr_reg, uint16_t mask, int16_t off)
{
	return (0x14ULL << 56) | ((uint64_t)base_reg << 48) | ((uint64_t)addr_reg << 40) |
	       ((uint64_t)mask << 16) | (uint16_t)off;
}

static uint64_t enc_sync_wait32_gt(uint8_t addr_reg, uint8_t data_reg)
{
	/* op=0x27 (SYNC_WAIT32), cond=GT (1 << 28) */
	return (0x27ULL << 56) | ((uint64_t)addr_reg << 40) | ((uint64_t)data_reg << 32) | (1ULL << 28);
}

static uint64_t enc_sync_add32(uint8_t addr_reg, uint8_t data_reg)
{
	return (0x25ULL << 56) | ((uint64_t)addr_reg << 40) | ((uint64_t)data_reg << 32) | 1ULL;
}

struct mock_mem {
	uint64_t base_va;
	uint8_t buf[4096];
};

static void *mock_xlate(uint64_t va, size_t len, void *user)
{
	struct mock_mem *m = (struct mock_mem *)user;
	if (va < m->base_va || va + len > m->base_va + sizeof(m->buf))
		return NULL;
	return m->buf + (va - m->base_va);
}

static void test_csf_logic_op32_and_panthor_stream1(void)
{
	struct mock_mem mem;
	memset(&mem, 0, sizeof(mem));
	/* Exact VA from vkcube_panthor.txt Stream-1 fault: r40=0xffe00200, r41=0x00007fff */
	mem.base_va = 0x00007fffffe00200ULL;
	uint32_t expected_word = 0xCAFEBABEU;
	memcpy(mem.buf + 0x88, &expected_word, sizeof(expected_word));

	struct csffw_emu_state st;
	csffw_emu_state_init(&st);
	csffw_emu_set_va_translator(&st, mock_xlate, &mem);

	uint32_t a = 0xF0F00F0FU;
	uint32_t b = 0xFF00AA55U;
	uint64_t stream[32];
	int n = 0;

	/* Test ROP2 truth-table modes */
	stream[n++] = enc_move32(10, a);
	stream[n++] = enc_move32(11, b);
	stream[n++] = enc_logic_op32(20, 10, 11, 0x0, 0); /* CLEAR = 0 */
	stream[n++] = enc_logic_op32(21, 10, 11, 0x1, 0); /* AND32 = a & b */
	stream[n++] = enc_logic_op32(22, 10, 11, 0x2, 0); /* BIT_CLEAR32 = a & ~b */
	stream[n++] = enc_logic_op32(23, 10, 11, 0x3, 0); /* MOVE_REG32 = a */
	stream[n++] = enc_logic_op32(24, 10, 11, 0x6, 0); /* XOR32 = a ^ b */
	stream[n++] = enc_logic_op32(25, 10, 11, 0x7, 0); /* OR32 = a | b */
	stream[n++] = enc_logic_op32(26, 10, 11, 0xC, 0); /* NOT32 = ~a */
	stream[n++] = enc_logic_op32(27, 10, 11, 0xF, 0); /* SET = ~0 */

	/* Test index=1 (bit index mode: b = 1u << (src1 & 31)) */
	stream[n++] = enc_move32(12, 0x00000005U); /* bit 5 -> 0x20 */
	stream[n++] = enc_move32(13, 0x00000001U);
	stream[n++] = enc_logic_op32(28, 13, 12, 0x7, 1); /* BIT_SET32: 0x1 | (1<<5) = 0x21 */
	stream[n++] = enc_logic_op32(29, 28, 12, 0x2, 1); /* BIT_CLEAR32: 0x21 & ~(1<<5) = 0x1 */

	/* Replay exact vkcube_panthor.txt Stream-1 sequence that previously faulted */
	stream[n++] = enc_move48(40, mem.base_va);
	stream[n++] = enc_logic_op32(66, 40, 0, 0x3, 0); /* 0x1342280000000003: r66 = r40 */
	stream[n++] = enc_logic_op32(67, 41, 0, 0x3, 0); /* 0x1343290000000003: r67 = r41 */
	stream[n++] = enc_load_multiple(72, 66, 0x0001, 0x88); /* 0x1448420000010088 */

	memcpy(mem.buf + 0x200, stream, (size_t)n * 8U);
	csffw_emu_execute_ring(&st, mem.base_va + 0x200ULL, (size_t)n * 8U, 256U);
	CHECK(st.cshwif_pc == mem.base_va + 0x200ULL + (uint64_t)n * 8ULL);
	CHECK(st.stats.fault_ops == 0);
	CHECK(st.cshwif_regs[20] == 0U);
	CHECK(st.cshwif_regs[21] == (a & b));
	CHECK(st.cshwif_regs[22] == (a & ~b));
	CHECK(st.cshwif_regs[23] == a);
	CHECK(st.cshwif_regs[24] == (a ^ b));
	CHECK(st.cshwif_regs[25] == (a | b));
	CHECK(st.cshwif_regs[26] == ~a);
	CHECK(st.cshwif_regs[27] == 0xFFFFFFFFU);
	CHECK(st.cshwif_regs[28] == 0x21U);
	CHECK(st.cshwif_regs[29] == 0x01U);
	CHECK(st.cshwif_regs[66] == 0xFFE00200U);
	CHECK(st.cshwif_regs[67] == 0x00007FFFU);
	CHECK(st.cshwif_regs[72] == expected_word);
	printf("[PASS] test_csf_logic_op32_and_panthor_stream1\n");
}

static void test_kbase_cs_event_signal_and_kcpu_wait(void)
{
	CHECK(strcmp(mali_emu_kbase_ioctl_name(60), "KBASE_IOCTL_READ_USER_PAGE") == 0);

	struct kbase_ko_host_abi abi = kbase_ko_host_abi_default();
	struct kbase_ko_device *kdev = kbase_ko_device_create(&abi);
	CHECK(kdev != NULL);
	struct kbase_ko_context *kctx = kbase_ko_open(kdev);
	CHECK(kctx != NULL);

	/* Version check + set flags */
	struct kbase_ioctl_version_check vc = { .major = 1, .minor = 35 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK, &vc) == 0);
	struct kbase_ioctl_set_flags sf = { .create_flags = 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	/* Allocate 2-page SAME_VA buffer: page 0 = CS ringbuffer, page 1 = CQS sync objects */
	union kbase_ioctl_mem_alloc ma;
	memset(&ma, 0, sizeof(ma));
	ma.in.va_pages = 2;
	ma.in.commit_pages = 2;
	ma.in.extension = 0;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA |
		      BASE_MEM_CSF_EVENT;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
	uint64_t mmap_cookie = ma.out.gpu_va;
	void *host_buf = kbase_ko_mmap(kctx, NULL, 2 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)mmap_cookie);
	CHECK(host_buf != NULL);
	uint64_t buf_va = (uint64_t)(uintptr_t)host_buf;

	uint64_t *ring = (uint64_t *)host_buf;
	uint32_t *sync_wait_obj = (uint32_t *)((uint8_t *)host_buf + 4096 + 0x00);
	uint32_t *sync_done_obj = (uint32_t *)((uint8_t *)host_buf + 4096 + 0x10);
	uint64_t *cqs64_obj     = (uint64_t *)((uint8_t *)host_buf + 4096 + 0x20);
	*sync_wait_obj = 0;
	*sync_done_obj = 0;
	*cqs64_obj = 0;

	/* Create CS group, register & bind queue */
	union kbase_ioctl_cs_queue_group_create gc;
	memset(&gc, 0, sizeof(gc));
	gc.in.cs_min = 1;
	gc.in.priority = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &gc) == 0);

	struct kbase_ioctl_cs_queue_register qr;
	memset(&qr, 0, sizeof(qr));
	qr.buffer_gpu_addr = buf_va;
	qr.buffer_size = 4096;
	qr.priority = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qr) == 0);

	union kbase_ioctl_cs_queue_bind qb;
	memset(&qb, 0, sizeof(qb));
	qb.in.buffer_gpu_addr = buf_va;
	qb.in.group_handle = gc.out.group_handle;
	qb.in.csi_index = 0;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &qb) == 0);

	void *user_io = kbase_ko_mmap(kctx, NULL, 3 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)qb.out.mmap_handle);
	CHECK(user_io != NULL);
	uint64_t *cs_insert = (uint64_t *)((uint8_t *)user_io + 0x1000);
	uint64_t *cs_extract = (uint64_t *)((uint8_t *)user_io + 0x2000);

	/* Emit stream matching vkcube_ddk.txt frame-100 pattern:
	 *   SYNC_WAIT32(sync_wait_obj, GT, 0)
	 *   SYNC_ADD32(sync_done_obj, +1)
	 */
	int n = 0;
	ring[n++] = enc_move48(0x48, buf_va + 4096 + 0x00);
	ring[n++] = enc_move32(0x4a, 0);
	ring[n++] = enc_sync_wait32_gt(0x48, 0x4a);
	ring[n++] = enc_move48(0x48, buf_va + 4096 + 0x10);
	ring[n++] = enc_move32(0x4a, 1);
	ring[n++] = enc_sync_add32(0x48, 0x4a);
	*cs_insert = (uint64_t)n * 8ULL;

	struct kbase_ioctl_cs_queue_kick qk = { .buffer_gpu_addr = buf_va };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_KICK, &qk) == 0);
	/* Must be blocked on SYNC_WAIT32 */
	CHECK(*sync_done_obj == 0U);
	CHECK(*cs_extract < *cs_insert);

	/* Now userspace thread signals sync_wait_obj and calls KBASE_IOCTL_CS_EVENT_SIGNAL */
	__atomic_store_n(sync_wait_obj, 1U, __ATOMIC_RELEASE);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_EVENT_SIGNAL, NULL) == 0);

	/* Queue MUST have woken up, drained completely, and incremented sync_done_obj! */
	CHECK(*cs_extract == *cs_insert);
	CHECK(*sync_done_obj == 1U);

	/* Verify event_fd is readable (signaled) */
	int evfd = kbase_ko_get_event_fd(kctx);
	CHECK(evfd >= 0);
	struct pollfd pfd = { .fd = evfd, .events = POLLIN, .revents = 0 };
	CHECK(poll(&pfd, 1, 10) == 1 && (pfd.revents & POLLIN));

	/* Test KCPU_QUEUE_ENQUEUE CQS_SET_OPERATION + CQS_WAIT_OPERATION (U64 GT) */
	struct kbase_ioctl_kcpu_queue_new kn = {0};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_CREATE, &kn) == 0);

	struct base_cqs_set_operation_info set_op = {
		.addr = buf_va + 4096 + 0x20,
		.val = 7ULL,
		.operation = BASEP_CQS_SET_OPERATION_SET,
		.data_type = BASEP_CQS_DATA_TYPE_U64,
	};
	struct base_cqs_wait_operation_info wait_op = {
		.addr = buf_va + 4096 + 0x20,
		.val = 5ULL,
		.operation = BASEP_CQS_WAIT_OPERATION_GT,
		.data_type = BASEP_CQS_DATA_TYPE_U64,
	};
	struct base_kcpu_command cmds[2];
	memset(cmds, 0, sizeof(cmds));
	cmds[0].type = BASE_KCPU_COMMAND_TYPE_CQS_SET_OPERATION;
	cmds[0].info.cqs_set_operation.objs = (uint64_t)(uintptr_t)&set_op;
	cmds[0].info.cqs_set_operation.nr_objs = 1;
	cmds[1].type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT_OPERATION;
	cmds[1].info.cqs_wait_operation.objs = (uint64_t)(uintptr_t)&wait_op;
	cmds[1].info.cqs_wait_operation.nr_objs = 1;

	for (int ci = 0; ci < 2; ci++) {
		struct kbase_ioctl_kcpu_queue_enqueue ke = {
			.addr = (uint64_t)(uintptr_t)&cmds[ci],
			.nr_commands = 1,
			.id = kn.id,
		};
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &ke) == 0);
	}
	CHECK(*cqs64_obj == 7ULL);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(kdev);
	printf("[PASS] test_kbase_cs_event_signal_and_kcpu_wait\n");
}

static void test_flight_recorder_and_replay(void)
{
	const char *pfx = "/tmp/test_m11_fr_capture";
	mali_uapi_recorder_configure(128, pfx);
	CHECK(mali_uapi_recorder_enabled());

	struct kbase_ko_host_abi abi = kbase_ko_host_abi_default();
	struct kbase_ko_device *kdev = kbase_ko_device_create(&abi);
	struct kbase_ko_context *kctx = kbase_ko_open(kdev);
	CHECK(kdev && kctx);

	struct kbase_ioctl_version_check vc = { .major = 1, .minor = 35 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK, &vc) == 0);
	struct kbase_ioctl_set_flags sf = { .create_flags = 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);
	union kbase_ioctl_read_user_page rp = {0};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_READ_USER_PAGE, &rp) == 0);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_EVENT_SIGNAL, NULL) == 0);

	/* Also record a KCPU_QUEUE_ENQUEUE with deep pointer-chased CQS objs */
	struct kbase_ioctl_kcpu_queue_new kn = {0};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_CREATE, &kn) == 0);
	struct base_cqs_set cqs = { .addr = 0x10000000ULL };
	struct base_kcpu_command cmd;
	memset(&cmd, 0, sizeof(cmd));
	cmd.type = BASE_KCPU_COMMAND_TYPE_CQS_SET;
	cmd.info.cqs_set.objs = (uint64_t)(uintptr_t)&cqs;
	cmd.info.cqs_set.nr_objs = 1;
	struct kbase_ioctl_kcpu_queue_enqueue ke = {
		.addr = (uint64_t)(uintptr_t)&cmd,
		.nr_commands = 1,
		.id = kn.id,
	};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &ke) == 0);

	CHECK(mali_uapi_recorder_total_count() >= 6U);
	CHECK(mali_uapi_recorder_dump(pfx) == 0);
	mali_uapi_recorder_configure(0, NULL);

	/* Verify MFR1 binary header + deep-chased TLV record */
	FILE *f = fopen("/tmp/test_m11_fr_capture.bin", "rb");
	CHECK(f != NULL);
	struct mali_uapi_fr_header hdr;
	CHECK(fread(&hdr, sizeof(hdr), 1, f) == 1);
	CHECK(memcmp(hdr.magic, "MFR1", 4) == 0);
	CHECK(hdr.version == 1U);
	CHECK(hdr.record_count >= 6U);
	CHECK(hdr.arena_bytes > 0U);
	fclose(f);

	/* Verify standalone uapi_replay CLI replays deterministically with 0 divergences */
	const char *replay_bin = (access("./uapi_replay", X_OK) == 0) ? "./uapi_replay" : "./build/uapi_replay";
	char cmd_buf[256];
	snprintf(cmd_buf, sizeof(cmd_buf), "%s --summary --replay /tmp/test_m11_fr_capture.bin > /tmp/test_m11_replay_out.txt", replay_bin);
	int rc = system(cmd_buf);
	CHECK(rc == 0);
	FILE *fo = fopen("/tmp/test_m11_replay_out.txt", "r");
	CHECK(fo != NULL);
	char buf[1024];
	size_t nr = fread(buf, 1, sizeof(buf) - 1, fo);
	buf[nr] = '\0';
	fclose(fo);
	CHECK(strstr(buf, "deep_chased_records=1") != NULL);
	CHECK(strstr(buf, "diverged=0") != NULL);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(kdev);
	printf("[PASS] test_flight_recorder_and_replay\n");
}

int main(void)
{
	test_csf_logic_op32_and_panthor_stream1();
	test_kbase_cs_event_signal_and_kcpu_wait();
	test_flight_recorder_and_replay();
	printf("ALL M11 CHECKS PASSED (%d checks)\n", g_checks);
	return 0;
}
