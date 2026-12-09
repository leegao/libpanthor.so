/* SPDX-License-Identifier: MIT */
/*
 * Checkpoint v19 unit test for MALI_EMU_WATCH_VA CQS watchpoint logging.
 *
 * Verifies:
 *   1. MALI_EMU_WATCH_VA env parsing (comma-separated hex/dec VAs) and fast-path.
 *   2. Panthor CSF lifted_csffw SYNC_SET32, SYNC_ADD64, SYNC_WAIT32 (BLOCKED &
 *      SATISFIED) emit [WVA][csf    ] WATCH_VA records for watched VAs even
 *      when MALI_EMU_LOG_LEVEL is OFF, and emit nothing for unwatched VAs.
 *   3. mali_kbase_ko KCPU CQS_SET, CQS_SET_OPERATION (ADD64/SET64), CQS_WAIT,
 *      and CQS_WAIT_OPERATION (GT64) emit [WVA][kcpu   ] WATCH_VA records for
 *      watched VAs and nothing for unwatched VAs.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>

extern "C" {
#include "mali_emu_log.h"
#include "lifted_csffw.h"
}
#include "kbase_cts_common.hpp"

#define CHECK(expr) do { \
	if (!(expr)) { \
		fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
		abort(); \
	} \
} while (0)

static std::string read_tmpfile(FILE *f)
{
	fflush(f);
	rewind(f);
	std::string out;
	char buf[1024];
	size_t n;
	while ((n = fread(buf, 1, sizeof(buf), f)) > 0)
		out.append(buf, n);
	return out;
}

static uint64_t enc_sync_op(uint8_t opcode, uint8_t addr_reg, uint8_t data_reg, uint8_t sb)
{
	return ((uint64_t)opcode << 56) |
	       ((uint64_t)(sb & 0xFU) << 48) |
	       ((uint64_t)addr_reg << 40) |
	       ((uint64_t)data_reg << 32);
}

static uint64_t enc_sync_wait(uint8_t opcode, uint8_t addr_reg, uint8_t data_reg, uint8_t cond)
{
	return ((uint64_t)opcode << 56) |
	       ((uint64_t)addr_reg << 40) |
	       ((uint64_t)data_reg << 32) |
	       ((uint64_t)(cond & 0xFU) << 28);
}

struct flat_va_mem {
	uint64_t base_va;
	uint8_t *buf;
	size_t size;
};

static void *flat_va_translate(uint64_t gpu_va, size_t len, void *user_data)
{
	flat_va_mem *m = (flat_va_mem *)user_data;
	if (gpu_va < m->base_va || (gpu_va - m->base_va) + len > m->size)
		return nullptr;
	return m->buf + (gpu_va - m->base_va);
}

static void test_env_parsing(void)
{
	setenv("MALI_EMU_WATCH_VA", "0x7ffffffdc2c0, 0x800000002000; 4096", 1);
	mali_emu_log_init_from_env();
	CHECK(mali_emu_watch_va_count() == 3);
	CHECK(mali_emu_watch_va_match(0x7ffffffdc2c0ULL));
	CHECK(mali_emu_watch_va_match(0x800000002000ULL));
	CHECK(mali_emu_watch_va_match(4096ULL));
	CHECK(!mali_emu_watch_va_match(0x12340000ULL));

	mali_emu_watch_va_clear();
	CHECK(mali_emu_watch_va_count() == 0);
	CHECK(!mali_emu_watch_va_match(0x7ffffffdc2c0ULL));
	unsetenv("MALI_EMU_WATCH_VA");
	printf("[PASS] MALI_EMU_WATCH_VA env parsing & clear\n");
}

static void test_panthor_csf_watch_va(void)
{
	FILE *logf = tmpfile();
	CHECK(logf != nullptr);

	mali_emu_log_set_level(MALI_EMU_LOG_OFF);
	mali_emu_log_set_stream(logf);
	mali_emu_watch_va_clear();

	constexpr uint64_t kBaseVa = 0x10000000ULL;
	constexpr uint64_t kRingVa = kBaseVa + 0x0000ULL;
	constexpr uint64_t kWatchedVa = kBaseVa + 0x1000ULL;
	constexpr uint64_t kUnwatchedVa = kBaseVa + 0x1040ULL;

	uint8_t mem[0x2000];
	memset(mem, 0, sizeof(mem));
	flat_va_mem mapper{ kBaseVa, mem, sizeof(mem) };

	CHECK(mali_emu_watch_va_add(kWatchedVa));

	/* Build CSF ring:
	 *   r0:r1 = kWatchedVa, r2 = 7, r4:r5 = 10, r6:r7 = kUnwatchedVa
	 *   1) SYNC_SET32  [r0:r1] = r2 (7)          -> watched
	 *   2) SYNC_SET32  [r6:r7] = r2 (7)          -> unwatched (must NOT log)
	 *   3) SYNC_ADD64  [r0:r1] += r4:r5 (10->17) -> watched
	 *   4) SYNC_WAIT32 [r0:r1] > r8 (20)         -> watched, BLOCKED
	 */
	uint64_t *ring = (uint64_t *)(mem + (kRingVa - kBaseVa));
	ring[0] = enc_sync_op(38 /* SYNC_SET32 */, 0, 2, 0);
	ring[1] = enc_sync_op(38 /* SYNC_SET32 */, 6, 2, 0);
	ring[2] = enc_sync_op(51 /* SYNC_ADD64 */, 0, 4, 0);
	ring[3] = enc_sync_wait(39 /* SYNC_WAIT32 */, 0, 8, 1 /* GT */);

	struct csffw_emu_state st;
	csffw_emu_state_init(&st);
	csffw_emu_set_va_translator(&st, flat_va_translate, &mapper);
	st.dump_group_id = 2;
	st.dump_slot_id = 1;
	st.cshwif_regs[0] = (uint32_t)(kWatchedVa & 0xFFFFFFFFULL);
	st.cshwif_regs[1] = (uint32_t)(kWatchedVa >> 32);
	st.cshwif_regs[2] = 7U;
	st.cshwif_regs[4] = 10U;
	st.cshwif_regs[5] = 0U;
	st.cshwif_regs[6] = (uint32_t)(kUnwatchedVa & 0xFFFFFFFFULL);
	st.cshwif_regs[7] = (uint32_t)(kUnwatchedVa >> 32);
	st.cshwif_regs[8] = 20U;

	csffw_emu_execute_ring(&st, kRingVa, 4 * sizeof(uint64_t), 64);
	CHECK(st.csi_state == CSFFW_CSI_BLOCKED_SYNC_WAIT);

	/* Satisfy the wait externally and resume -> must log SATISFIED */
	*(uint32_t *)(mem + (kWatchedVa - kBaseVa)) = 25U;
	csffw_emu_resume_ring(&st, 0, 64);
	CHECK(st.csi_state == CSFFW_CSI_RUNNABLE);

	std::string log = read_tmpfile(logf);
	CHECK(log.find("[WVA][csf    ] WATCH_VA va=0x10001000 op=SYNC_SET32 before=0 val=7 after=7") != std::string::npos);
	CHECK(log.find("[WVA][csf    ] WATCH_VA va=0x10001000 op=SYNC_ADD64 before=7 val=10 after=17") != std::string::npos);
	CHECK(log.find("[WVA][csf    ] WATCH_VA va=0x10001000 op=SYNC_WAIT32 cur=17 ref=20 cond=1 result=BLOCKED") != std::string::npos);
	CHECK(log.find("[WVA][csf    ] WATCH_VA va=0x10001000 op=SYNC_WAIT32 cur=25 ref=20 cond=1 result=SATISFIED") != std::string::npos);
	CHECK(log.find("10001040") == std::string::npos);

	mali_emu_log_set_stream(stderr);
	mali_emu_watch_va_clear();
	fclose(logf);
	printf("[PASS] Panthor CSF SYNC_SET32/SYNC_ADD64/SYNC_WAIT32 watchpoint logs verified\n");
}

static void test_kbase_kcpu_watch_va(void)
{
	FILE *logf = tmpfile();
	CHECK(logf != nullptr);

	kbase_cts::KbaseSession sess;
	mali_emu_log_set_level(MALI_EMU_LOG_OFF);
	mali_emu_log_set_stream(logf);
	mali_emu_watch_va_clear();
	CHECK(sess.valid());
	CHECK(sess.handshake_and_set_flags());
	struct kbase_ko_context *kctx = sess.ctx();

	/* Allocate 1 SAME_VA page for CQS objects */
	uint64_t watched_va = 0;
	void *cqs_mem = sess.alloc_same_va(
		1, BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		   BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_CSF_EVENT,
		&watched_va);
	CHECK(cqs_mem != nullptr && watched_va != 0);
	memset(cqs_mem, 0, 4096);
	uint64_t unwatched_va = watched_va + 0x40ULL;

	CHECK(mali_emu_watch_va_add(watched_va));

	struct kbase_ioctl_kcpu_queue_new kn{};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_CREATE, &kn) == 0);

	struct base_cqs_set set_objs[2] = { { watched_va }, { unwatched_va } };
	struct base_cqs_set_operation_info set_op_obj{};
	set_op_obj.addr = watched_va;
	set_op_obj.val = 100ULL;
	set_op_obj.operation = BASEP_CQS_SET_OPERATION_ADD;
	set_op_obj.data_type = BASEP_CQS_DATA_TYPE_U64;

	struct base_cqs_wait_info wait_obj{};
	wait_obj.addr = watched_va;
	wait_obj.val = 100U;

	struct base_cqs_wait_operation_info wait_op_obj{};
	wait_op_obj.addr = watched_va;
	wait_op_obj.val = 50ULL;
	wait_op_obj.operation = BASEP_CQS_WAIT_OPERATION_GT;
	wait_op_obj.data_type = BASEP_CQS_DATA_TYPE_U64;

	struct base_kcpu_command cmds[4];
	memset(cmds, 0, sizeof(cmds));
	cmds[0].type = BASE_KCPU_COMMAND_TYPE_CQS_SET;
	cmds[0].info.cqs_set.objs = (uintptr_t)set_objs;
	cmds[0].info.cqs_set.nr_objs = 2;

	cmds[1].type = BASE_KCPU_COMMAND_TYPE_CQS_SET_OPERATION;
	cmds[1].info.cqs_set_operation.objs = (uintptr_t)&set_op_obj;
	cmds[1].info.cqs_set_operation.nr_objs = 1;

	cmds[2].type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT;
	cmds[2].info.cqs_wait.objs = (uintptr_t)&wait_obj;
	cmds[2].info.cqs_wait.nr_objs = 1;

	cmds[3].type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT_OPERATION;
	cmds[3].info.cqs_wait_operation.objs = (uintptr_t)&wait_op_obj;
	cmds[3].info.cqs_wait_operation.nr_objs = 1;

	for (int ci = 0; ci < 4; ci++) {
		struct kbase_ioctl_kcpu_queue_enqueue enq{};
		enq.addr = (uintptr_t)&cmds[ci];
		enq.nr_commands = 1;
		enq.id = kn.id;
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == 0);
	}

	std::string log = read_tmpfile(logf);
	char unwatched_hex[32];
	snprintf(unwatched_hex, sizeof(unwatched_hex), "0x%llx", (unsigned long long)unwatched_va);

	CHECK(log.find("[WVA][kcpu   ]") != std::string::npos);
	CHECK(log.find("op=KCPU_CQS_SET before=0 after=1") != std::string::npos);
	CHECK(log.find("op=KCPU_CQS_ADD64 before=1 val=100 after=101") != std::string::npos);
	CHECK(log.find("op=KCPU_CQS_WAIT cur=101 ref=100 result=SATISFIED") != std::string::npos);
	CHECK(log.find("op=KCPU_CQS_WAIT_GT64 cur=101 ref=50 result=SATISFIED") != std::string::npos);
	CHECK(log.find(unwatched_hex) == std::string::npos);

		mali_emu_log_set_stream(stderr);
	mali_emu_watch_va_clear();
	fclose(logf);
	printf("[PASS] mali_kbase KCPU CQS_SET/ADD64/WAIT/WAIT_GT64 watchpoint logs verified\n");
}

int main(void)
{
	test_env_parsing();
	test_panthor_csf_watch_va();
	test_kbase_kcpu_watch_va();
	return 0;
}
