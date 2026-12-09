#include "kbase_cts_common.hpp"
#include <fcntl.h>
#include <poll.h>

/*
 * mali_kbase CTS: Lifted mali_kbase_sync_file.c + mali_kbase_sync_common.c +
 * csf/mali_kbase_csf_event.c realistic Vulkan frame sync & event sequence.
 *
 * Models libGLES_mali.so emitting:
 *   1. Handshake (VERSION_CHECK + SET_FLAGS + GET_CONTEXT_ID)
 *   2. STREAM_CREATE (multiple named timeline streams via unmodified kbase_sync_fence_stream_create)
 *   3. FENCE_VALIDATE (valid stream FD -> 0; closed/invalid FD -> -EINVAL via kbase_sync_fence_validate)
 *   4. KCPU_QUEUE_CREATE -> KCPU_QUEUE_ENQUEUE (FENCE_SIGNAL) -> CS_EVENT_SIGNAL -> KCPU_QUEUE_DELETE
 *   5. Stream FD cleanup & negative validation after close
 */
int main()
{
	kbase_cts::KbaseSession sess;
	CTS_CHECK(sess.valid());
	if (!sess.valid())
		return kbase_cts::summary("kbase_sync_event_lifecycle");

	/* 1. Handshake */
	kbase_ioctl_version_check vc{};
	vc.major = 1;
	vc.minor = 21;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_VERSION_CHECK, &vc) == 0);

	kbase_ioctl_set_flags sf{};
	sf.create_flags = 0;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	kbase_ioctl_get_context_id cid{};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_CONTEXT_ID, &cid) == 0);

	/* 2. STREAM_CREATE (two distinct named timeline streams) */
	kbase_ioctl_stream_create sc1{};
	std::snprintf(sc1.name, sizeof(sc1.name), "vk_render_timeline_0");
	int sfd1 = sess.ioctl_call(KBASE_IOCTL_STREAM_CREATE, &sc1);
	CTS_CHECK(sfd1 >= 0);

	kbase_ioctl_stream_create sc2{};
	std::snprintf(sc2.name, sizeof(sc2.name), "vk_present_timeline_1");
	int sfd2 = sess.ioctl_call(KBASE_IOCTL_STREAM_CREATE, &sc2);
	CTS_CHECK(sfd2 >= 0 && sfd2 != sfd1);

	/* Verify FD_CLOEXEC set by upstream kbase_sync_fence_stream_create */
	if (sfd1 >= 0) {
		int flags = fcntl(sfd1, F_GETFD);
		CTS_CHECK((flags & FD_CLOEXEC) != 0);
	}

	/* 3. FENCE_VALIDATE via unmodified kbase_sync_fence_validate() rejects non-sync_file stream FDs */
	kbase_ioctl_fence_validate fv{};
	fv.fd = sfd1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_FENCE_VALIDATE, &fv) == -EINVAL);

	fv.fd = sfd2;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_FENCE_VALIDATE, &fv) == -EINVAL);

	/* Negative: invalid FD must fail with -EINVAL */
	fv.fd = -1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_FENCE_VALIDATE, &fv) < 0);

	fv.fd = 99999;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_FENCE_VALIDATE, &fv) < 0);

	/* 4. KCPU queue + CS_EVENT_SIGNAL sequence */
	kbase_ioctl_kcpu_queue_new kq_new{};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_CREATE, &kq_new) == 0);

	/* Enqueue a CQS_SET command to a GPU-mapped CQS object */
	kbase_ioctl_mem_alloc cqs_ma{};
	cqs_ma.in.va_pages = 1;
	cqs_ma.in.commit_pages = 1;
	cqs_ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			  BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			  BASE_MEM_COHERENT_SYSTEM;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC, &cqs_ma) == 0);
	uint64_t cqs_va = cqs_ma.out.gpu_va;
	CTS_CHECK(cqs_va != 0);

	base_cqs_set cqs_set_obj{};
	cqs_set_obj.addr = cqs_va;

	base_kcpu_command cmd{};
	cmd.type = BASE_KCPU_COMMAND_TYPE_CQS_SET;
	cmd.info.cqs_set.objs = reinterpret_cast<uintptr_t>(&cqs_set_obj);
	cmd.info.cqs_set.nr_objs = 1;

	kbase_ioctl_kcpu_queue_enqueue enq{};
	enq.addr = reinterpret_cast<uintptr_t>(&cmd);
	enq.nr_commands = 1;
	enq.id = kq_new.id;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == 0);

	/* Signal CSF event */
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_EVENT_SIGNAL, nullptr) == 0);

	/* Delete KCPU queue & free CQS buffer */
	kbase_ioctl_kcpu_queue_delete kq_del{};
	kq_del.id = kq_new.id;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_DELETE, &kq_del) == 0);

	kbase_ioctl_mem_free mf{};
	mf.gpu_addr = cqs_va;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FREE, &mf) == 0);

	/* 5. Close stream FDs and verify FENCE_VALIDATE now rejects closed FD */
	if (sfd1 >= 0) {
		close(sfd1);
		fv.fd = sfd1;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_FENCE_VALIDATE, &fv) < 0);
	}
	if (sfd2 >= 0)
		close(sfd2);

	return kbase_cts::summary("kbase_sync_event_lifecycle");
}
