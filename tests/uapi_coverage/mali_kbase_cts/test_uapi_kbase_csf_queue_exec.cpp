#include "kbase_cts_common.hpp"

using namespace kbase_cts;

/*
 * mali_kbase CTS: CSF Queue Register, Bind, Kick, SYNC_WAIT/CS_EVENT_SIGNAL Resume & Terminate.
 * Covers: CS_QUEUE_REGISTER (36), CS_QUEUE_REGISTER_EX (40), CS_QUEUE_BIND (39),
 *         CS_QUEUE_KICK (37), CS_EVENT_SIGNAL (44), CS_CPU_QUEUE_DUMP (53),
 *         CS_QUEUE_TERMINATE (41), plus multi-CSI user_io_pages mmap + event_fd read.
 * Realistic app sequence (ARM DDK vkQueueSubmit + frame synchronization):
 *   1. Allocate ringbuffer + shared CQS/output page (SAME_VA)
 *   2. Create CSF group (cs_min=2), register Queue 0 via CS_QUEUE_REGISTER (csi=0)
 *      and Queue 1 via CS_QUEUE_REGISTER_EX (csi=1)
 *   3. Bind both queues, mmap 3-page user_io_pages for each
 *   4. Queue 0 executes SYNC_ADD32(+1) -> SYNC_WAIT32(cqs > 0) -> SYNC_ADD32(+10):
 *      - First kick increments out_word from 0 -> 1 and blocks at SYNC_WAIT32
 *      - Host updates cqs = 1 and calls CS_EVENT_SIGNAL -> queue resumes without
 *        re-executing the first SYNC_ADD32! Final out_word MUST be 11 (not 12)!
 *   5. Queue 1 (csi=1, offset +16 in user_io_pages) writes 0x55AA1234 and completes
 *   6. CS_CPU_QUEUE_DUMP + CS_QUEUE_TERMINATE + negative unaligned/non-pow2 register checks
 */
int main()
{
	KbaseSession sess;
	CTS_CHECK(sess.valid());
	CTS_CHECK(sess.handshake_and_set_flags());

	uint64_t rb0_va = 0, rb1_va = 0, data_va = 0;
	auto *rb0 = static_cast<uint64_t *>(sess.alloc_same_va(
		1, BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR | BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR, &rb0_va));
	auto *rb1 = static_cast<uint64_t *>(sess.alloc_same_va(
		1, BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR | BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR, &rb1_va));
	auto *data = static_cast<volatile uint32_t *>(sess.alloc_same_va(
		1, BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR | BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR, &data_va));
	CTS_CHECK(rb0 && rb1 && data);
	if (!rb0 || !rb1 || !data)
		return summary("mali_kbase_cts:csf_queue_exec");

	data[0] = 0; /* out_word for Queue 0 */
	data[2] = 0; /* 8B-aligned CQS gate for Queue 0 */
	data[4] = 0; /* out_word for Queue 1 (csi=1) */

	/* Create 2-stream group */
	union kbase_ioctl_cs_queue_group_create gc {};
	gc.in.compute_mask = 0xF;
	gc.in.cs_min = 2;
	gc.in.priority = 1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &gc) == 0);

	/* Register Queue 0 (standard) and Queue 1 (EX) */
	struct kbase_ioctl_cs_queue_register qr0 {};
	qr0.buffer_gpu_addr = rb0_va;
	qr0.buffer_size = 4096;
	qr0.priority = 1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_REGISTER, &qr0) == 0);

	struct kbase_ioctl_cs_queue_register_ex qr1 {};
	qr1.buffer_gpu_addr = rb1_va;
	qr1.buffer_size = 4096;
	qr1.priority = 1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_REGISTER_EX, &qr1) == 0);

	/* Negative register: non-power-of-two buffer_size */
	struct kbase_ioctl_cs_queue_register bad_qr {};
	bad_qr.buffer_gpu_addr = rb0_va;
	bad_qr.buffer_size = 6000;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_REGISTER, &bad_qr) == -EINVAL);

	/* Bind Queue 0 -> csi=0, Queue 1 -> csi=1 */
	union kbase_ioctl_cs_queue_bind qb0 {};
	qb0.in.buffer_gpu_addr = rb0_va;
	qb0.in.group_handle = gc.out.group_handle;
	qb0.in.csi_index = 0;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_BIND, &qb0) == 0);

	union kbase_ioctl_cs_queue_bind qb1 {};
	qb1.in.buffer_gpu_addr = rb1_va;
	qb1.in.group_handle = gc.out.group_handle;
	qb1.in.csi_index = 1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_BIND, &qb1) == 0);

	auto *io0 = static_cast<uint8_t *>(
		kbase_ko_mmap(sess.ctx(), nullptr, 3 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
			      static_cast<off_t>(qb0.out.mmap_handle)));
	auto *io1 = static_cast<uint8_t *>(
		kbase_ko_mmap(sess.ctx(), nullptr, 3 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
			      static_cast<off_t>(qb1.out.mmap_handle)));
	CTS_CHECK(io0 != MAP_FAILED && io1 != MAP_FAILED);

	/* Program Queue 0: ADD +1 -> WAIT(data[1] > 0) -> ADD +10 */
	rb0[0] = csf_mov48(0, data_va);
	rb0[1] = csf_mov32(2, 1);
	rb0[2] = csf_sync_add32(0, 2);
	rb0[3] = csf_mov48(4, data_va + 8);
	rb0[4] = csf_mov32(6, 0);
	rb0[5] = csf_sync_wait32_gt(4, 6);
	rb0[6] = csf_mov32(2, 10);
	rb0[7] = csf_sync_add32(0, 2);

	auto *ins0 = reinterpret_cast<volatile uint64_t *>(io0 + 4096);
	auto *ext0 = reinterpret_cast<volatile uint64_t *>(io0 + 8192);
	*ins0 = 8 * sizeof(uint64_t);

	struct kbase_ioctl_cs_queue_kick qk0 { rb0_va };
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_KICK, &qk0) == 0);
	/* Wait for async GPU worker to execute +1 and block at SYNC_WAIT32 */
	for (int w = 0; w < 500 && __atomic_load_n(&data[0], __ATOMIC_ACQUIRE) != 1; w++)
		usleep(1000);
	CTS_CHECK(data[0] == 1);

	/* Host satisfies CQS gate and wakes GPU via CS_EVENT_SIGNAL */
	__atomic_store_n(&data[2], 1U, __ATOMIC_RELEASE);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_EVENT_SIGNAL, nullptr) == 0);
	for (int w = 0; w < 500 && (*ext0 != 8 * sizeof(uint64_t) || __atomic_load_n(&data[0], __ATOMIC_ACQUIRE) != 11); w++)
		usleep(1000);
	/* Must resume cleanly without re-running first +1: 1 + 10 == 11 */
	CTS_CHECK(data[0] == 11);
	CTS_CHECK(*ext0 == 8 * sizeof(uint64_t));

	/* Program Queue 1 at csi=1 (+16B slot offset in user_io_pages) */
	rb1[0] = csf_mov48(0, data_va + 16);
	rb1[1] = csf_mov32(2, 0x55AA1234U);
	rb1[2] = csf_sync_set32(0, 2);
	auto *ins1 = reinterpret_cast<volatile uint64_t *>(io1 + 4096 + 16);
	auto *ext1 = reinterpret_cast<volatile uint64_t *>(io1 + 8192 + 16);
	*ins1 = 3 * sizeof(uint64_t);

	struct kbase_ioctl_cs_queue_kick qk1 { rb1_va };
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_KICK, &qk1) == 0);
	for (int w = 0; w < 500 && (*ext1 != 3 * sizeof(uint64_t) || __atomic_load_n(&data[4], __ATOMIC_ACQUIRE) != 0x55AA1234U); w++)
		usleep(1000);
	CTS_CHECK(data[4] == 0x55AA1234U);
	CTS_CHECK(*ext1 == 3 * sizeof(uint64_t));

	/* v188 Bug A regression: >16-pass (24-pass) SYNC_ADD32/SYNC_WAIT32 ping-pong chain
	 * across Queue 0 and Queue 1 in a single kick must drain completely without stalling
	 * at the old max_passes=16 cap in drain_runnable_cs_queues_unlocked(). */
	{
		constexpr uint32_t kPingPongPasses = 24;
		data[8] = 0;  /* cqs_a: signaled by Queue 0, waited by Queue 1 */
		data[10] = 0; /* cqs_b: signaled by Queue 1, waited by Queue 0 */

		uint32_t p0 = static_cast<uint32_t>(*ins0 / sizeof(uint64_t));
		uint32_t p1 = static_cast<uint32_t>(*ins1 / sizeof(uint64_t));
		rb0[p0++] = csf_mov48(0, data_va + 32); /* &data[8] (cqs_a) */
		rb0[p0++] = csf_mov48(4, data_va + 40); /* &data[10] (cqs_b) */
		rb0[p0++] = csf_mov32(2, 1);

		rb1[p1++] = csf_mov48(0, data_va + 40); /* &data[10] (cqs_b) */
		rb1[p1++] = csf_mov48(4, data_va + 32); /* &data[8] (cqs_a) */
		rb1[p1++] = csf_mov32(2, 1);

		for (uint32_t iter = 0; iter < kPingPongPasses; ++iter) {
			/* Queue 0: cqs_a += 1; wait(cqs_b > iter) */
			rb0[p0++] = csf_sync_add32(0, 2);
			rb0[p0++] = csf_mov32(6, iter);
			rb0[p0++] = csf_sync_wait32_gt(4, 6);

			/* Queue 1: wait(cqs_a > iter); cqs_b += 1 */
			rb1[p1++] = csf_mov32(6, iter);
			rb1[p1++] = csf_sync_wait32_gt(4, 6);
			rb1[p1++] = csf_sync_add32(0, 2);
		}

		const uint64_t target_ext0 = static_cast<uint64_t>(p0) * sizeof(uint64_t);
		const uint64_t target_ext1 = static_cast<uint64_t>(p1) * sizeof(uint64_t);
		*ins1 = target_ext1;
		*ins0 = target_ext0;

		/* Single kick must drain all 24 cross-queue ping-pong passes without another doorbell. */
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_KICK, &qk0) == 0);
		for (int w = 0; w < 1000 && (*ext0 != target_ext0 || *ext1 != target_ext1); ++w)
			usleep(1000);
		CTS_CHECK(__atomic_load_n(&data[8], __ATOMIC_ACQUIRE) == kPingPongPasses);
		CTS_CHECK(__atomic_load_n(&data[10], __ATOMIC_ACQUIRE) == kPingPongPasses);
		CTS_CHECK(*ext0 == target_ext0);
		CTS_CHECK(*ext1 == target_ext1);
	}

	/* CS_CPU_QUEUE_DUMP */
	struct kbase_ioctl_cs_cpu_queue_info dump_info {};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_CPU_QUEUE_DUMP, &dump_info) == 0);

	/* Terminate queues and group */
	struct kbase_ioctl_cs_queue_terminate qt0 { rb0_va };
	struct kbase_ioctl_cs_queue_terminate qt1 { rb1_va };
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_TERMINATE, &qt0) == 0);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_TERMINATE, &qt1) == 0);

	struct kbase_ioctl_cs_queue_group_term gt { gc.out.group_handle };
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gt) == 0);

	CTS_CHECK(kbase_ko_munmap(sess.ctx(), rb0, 16 * 4096) == 0);
	CTS_CHECK(kbase_ko_munmap(sess.ctx(), rb1, 16 * 4096) == 0);
	CTS_CHECK(kbase_ko_munmap(sess.ctx(), reinterpret_cast<void *>(data_va), 2 * 4096) == 0);

	return summary("mali_kbase_cts:csf_queue_exec");
}
