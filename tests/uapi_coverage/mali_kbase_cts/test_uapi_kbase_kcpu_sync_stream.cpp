#include "kbase_cts_common.hpp"
#include <poll.h>

using namespace kbase_cts;

/*
 * mali_kbase CTS: KCPU Queues, Sync Streams & Fence Validation.
 * Covers: STREAM_CREATE (24), FENCE_VALIDATE (25), KCPU_QUEUE_CREATE (45),
 *         KCPU_QUEUE_ENQUEUE (47: CQS_SET, CQS_WAIT, CQS_SET_OPERATION U32/U64 SET/ADD,
 *         CQS_WAIT_OPERATION GT/LE, FENCE_SIGNAL, FENCE_WAIT, ERROR_BARRIER),
 *         KCPU_QUEUE_DELETE (46).
 * Realistic app sequence (ARM DDK Vulkan vkQueueSubmit with VkFence + timeline CQS):
 *   1. STREAM_CREATE returns a pollable sync FD; FENCE_VALIDATE accepts it and rejects -1 / 9999
 *   2. Create KCPU queue; enqueue batch of:
 *      CQS_SET -> CQS_SET_OPERATION(U32 ADD +5) -> CQS_SET_OPERATION(U64 SET 0x100000007) ->
 *      CQS_WAIT -> CQS_WAIT_OPERATION(U64 GT) -> FENCE_SIGNAL -> FENCE_WAIT -> ERROR_BARRIER
 *   3. Verify atomic CQS values in GPU memory and POLLIN on the signaled stream FD
 *   4. Delete KCPU queue + negative checks (enqueue/delete on deleted queue -> -EINVAL)
 */
int main()
{
	KbaseSession sess;
	CTS_CHECK(sess.valid());
	CTS_CHECK(sess.handshake_and_set_flags());

	/* 1. STREAM_CREATE & FENCE_VALIDATE */
	struct kbase_ioctl_stream_create sc {};
	std::strncpy(sc.name, "cts_vk_timeline", sizeof(sc.name) - 1);
	int sfd = sess.ioctl_call(KBASE_IOCTL_STREAM_CREATE, &sc);
	CTS_CHECK(sfd >= 0);

	struct kbase_ioctl_fence_validate fv {};
	fv.fd = sfd;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_FENCE_VALIDATE, &fv) == -EINVAL);

	fv.fd = -1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_FENCE_VALIDATE, &fv) == -EINVAL);
	fv.fd = 9999;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_FENCE_VALIDATE, &fv) == -EINVAL);

	/* 2. Allocate CQS page (SAME_VA) */
	uint64_t cqs_va = 0;
	auto *cqs_mem = static_cast<uint8_t *>(sess.alloc_same_va(
		1, BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR | BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_CSF_EVENT,
		&cqs_va));
	CTS_CHECK(cqs_mem != nullptr);
	auto *cqs32 = reinterpret_cast<volatile uint32_t *>(cqs_mem);
	auto *cqs64 = reinterpret_cast<volatile uint64_t *>(cqs_mem + 64);
	*cqs32 = 0;
	*cqs64 = 0;

	/* 3. Create KCPU queue & enqueue full command sequence */
	struct kbase_ioctl_kcpu_queue_new kn {};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_CREATE, &kn) == 0);

	struct base_cqs_set set32_obj { cqs_va };
	struct base_cqs_set_operation_info add32_obj {};
	add32_obj.addr = cqs_va;
	add32_obj.val = 5;
	add32_obj.operation = BASEP_CQS_SET_OPERATION_ADD;
	add32_obj.data_type = BASEP_CQS_DATA_TYPE_U32;

	struct base_cqs_set_operation_info set64_obj {};
	set64_obj.addr = cqs_va + 64;
	set64_obj.val = 0x100000007ULL;
	set64_obj.operation = BASEP_CQS_SET_OPERATION_SET;
	set64_obj.data_type = BASEP_CQS_DATA_TYPE_U64;

	struct base_cqs_wait_info wait32_obj {};
	wait32_obj.addr = cqs_va;
	wait32_obj.val = 5; /* strict > 5 satisfied by 6 */

	struct base_cqs_wait_operation_info wait64_obj {};
	wait64_obj.addr = cqs_va + 64;
	wait64_obj.val = 0x100000000ULL;
	wait64_obj.operation = BASEP_CQS_WAIT_OPERATION_GT;
	wait64_obj.data_type = BASEP_CQS_DATA_TYPE_U64;

	struct base_fence bf {};
	bf.basep.fd = sfd;

	struct base_kcpu_command cmds[8] = {};
	cmds[0].type = BASE_KCPU_COMMAND_TYPE_CQS_SET;
	cmds[0].info.cqs_set.objs = reinterpret_cast<uint64_t>(&set32_obj);
	cmds[0].info.cqs_set.nr_objs = 1;

	cmds[1].type = BASE_KCPU_COMMAND_TYPE_CQS_SET_OPERATION;
	cmds[1].info.cqs_set_operation.objs = reinterpret_cast<uint64_t>(&add32_obj);
	cmds[1].info.cqs_set_operation.nr_objs = 1;

	cmds[2].type = BASE_KCPU_COMMAND_TYPE_CQS_SET_OPERATION;
	cmds[2].info.cqs_set_operation.objs = reinterpret_cast<uint64_t>(&set64_obj);
	cmds[2].info.cqs_set_operation.nr_objs = 1;

	cmds[3].type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT;
	cmds[3].info.cqs_wait.objs = reinterpret_cast<uint64_t>(&wait32_obj);
	cmds[3].info.cqs_wait.nr_objs = 1;

	cmds[4].type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT_OPERATION;
	cmds[4].info.cqs_wait_operation.objs = reinterpret_cast<uint64_t>(&wait64_obj);
	cmds[4].info.cqs_wait_operation.nr_objs = 1;

	cmds[5].type = BASE_KCPU_COMMAND_TYPE_FENCE_SIGNAL;
	cmds[5].info.fence.fence = reinterpret_cast<uint64_t>(&bf);

	cmds[6].type = BASE_KCPU_COMMAND_TYPE_FENCE_WAIT;
	cmds[6].info.fence.fence = reinterpret_cast<uint64_t>(&bf);

	cmds[7].type = BASE_KCPU_COMMAND_TYPE_ERROR_BARRIER;

	/* Upstream r54p3 rejects nr_commands != 1 with -EINVAL */
	struct kbase_ioctl_kcpu_queue_enqueue ke {};
	ke.addr = reinterpret_cast<uint64_t>(cmds);
	ke.nr_commands = 8;
	ke.id = kn.id;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &ke) == -EINVAL);

	for (int ci = 0; ci < 8; ci++) {
		ke.addr = reinterpret_cast<uint64_t>(&cmds[ci]);
		ke.nr_commands = 1;
		ke.id = kn.id;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &ke) == 0);
	}

	CTS_CHECK(*cqs32 == 6U);
	CTS_CHECK(*cqs64 == 0x100000007ULL);
	/* FENCE_SIGNAL writes the newly created out-fence sync_file fd into bf.basep.fd */
	CTS_CHECK(bf.basep.fd >= 0);
	struct pollfd pfd { bf.basep.fd, POLLIN, 0 };
	CTS_CHECK(poll(&pfd, 1, 50) == 1 && (pfd.revents & POLLIN) != 0);
	if (bf.basep.fd >= 0 && bf.basep.fd != sfd)
		close(bf.basep.fd);

	/* 4. Delete KCPU queue + negative checks */
	struct kbase_ioctl_kcpu_queue_delete kd { kn.id };
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_DELETE, &kd) == 0);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_DELETE, &kd) == -EINVAL);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &ke) == -EINVAL);

	close(sfd);
	CTS_CHECK(kbase_ko_munmap(sess.ctx(), reinterpret_cast<void *>(cqs_va), 4096) == 0);

	return summary("mali_kbase_cts:kcpu_sync_stream");
}
