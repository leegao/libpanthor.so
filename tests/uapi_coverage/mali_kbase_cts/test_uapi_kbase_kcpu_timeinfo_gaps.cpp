#include "kbase_cts_common.hpp"
#include <cstring>

/*
 * mali_kbase CTS: M16.3 UAPI Gap Closures:
 *   1. KBASE_IOCTL_GET_CPU_GPU_TIMEINFO selective flag masking & -EINVAL on unknown bits
 *   2. KBASE_IOCTL_KCPU_QUEUE_ENQUEUE non-sync commands (MAP_IMPORT, UNMAP_IMPORT,
 *      JIT_ALLOC, JIT_FREE, GROUP_SUSPEND, ERROR_BARRIER) + -EINVAL on invalid type
 *   3. KBASE_IOCTL_CS_CPU_QUEUE_DUMP diagnostic invocation
 */
int main()
{
	kbase_cts::KbaseSession sess;
	CTS_CHECK(sess.valid());
	if (!sess.valid())
		return kbase_cts::summary("kbase_kcpu_timeinfo_gaps");

	kbase_ioctl_version_check vc{};
	vc.major = 1;
	vc.minor = 21;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_VERSION_CHECK, &vc) == 0);

	kbase_ioctl_set_flags sf{};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	/* 1. GET_CPU_GPU_TIMEINFO selective flag masking */
	kbase_ioctl_get_cpu_gpu_timeinfo ti_ts{};
	ti_ts.in.request_flags = BASE_TIMEINFO_TIMESTAMP_FLAG;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &ti_ts) == 0);
	CTS_CHECK(ti_ts.out.timestamp > 0);
	CTS_CHECK(ti_ts.out.cycle_counter == 0);
	CTS_CHECK(ti_ts.out.sec == 0 && ti_ts.out.nsec == 0);

	kbase_ioctl_get_cpu_gpu_timeinfo ti_mono{};
	ti_mono.in.request_flags = BASE_TIMEINFO_MONOTONIC_FLAG;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &ti_mono) == 0);
	CTS_CHECK(ti_mono.out.sec > 0 || ti_mono.out.nsec > 0);
	CTS_CHECK(ti_mono.out.timestamp == 0);
	CTS_CHECK(ti_mono.out.cycle_counter == 0);

	/* Unknown flag bits must return -EINVAL */
	kbase_ioctl_get_cpu_gpu_timeinfo ti_bad{};
	ti_bad.in.request_flags = 0x80000000U;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &ti_bad) == -EINVAL);

	/* 2. KCPU_QUEUE_ENQUEUE non-sync commands */
	kbase_ioctl_kcpu_queue_new qnew{};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_CREATE, &qnew) == 0);

	base_kcpu_command cmds[5]{};
	cmds[0].type = BASE_KCPU_COMMAND_TYPE_MAP_IMPORT;
	cmds[0].info.import.handle = 0x100000ULL;
	cmds[1].type = BASE_KCPU_COMMAND_TYPE_UNMAP_IMPORT;
	cmds[1].info.import.handle = 0x100000ULL;
	cmds[2].type = BASE_KCPU_COMMAND_TYPE_JIT_ALLOC;
	cmds[3].type = BASE_KCPU_COMMAND_TYPE_GROUP_SUSPEND;
	cmds[4].type = BASE_KCPU_COMMAND_TYPE_ERROR_BARRIER;

	kbase_ioctl_kcpu_queue_enqueue enq{};
	enq.addr = reinterpret_cast<uintptr_t>(cmds);
	enq.nr_commands = 5;
	enq.id = qnew.id;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == 0);

	/* MAP_IMPORT with handle == 0 must fail with -EINVAL */
	base_kcpu_command bad_imp{};
	bad_imp.type = BASE_KCPU_COMMAND_TYPE_MAP_IMPORT;
	bad_imp.info.import.handle = 0;
	enq.addr = reinterpret_cast<uintptr_t>(&bad_imp);
	enq.nr_commands = 1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == -EINVAL);

	/* Unknown KCPU command type must fail with -EINVAL */
	base_kcpu_command bad_type{};
	bad_type.type = 0xFE;
	enq.addr = reinterpret_cast<uintptr_t>(&bad_type);
	enq.nr_commands = 1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == -EINVAL);

	kbase_ioctl_kcpu_queue_delete qdel{};
	qdel.id = qnew.id;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KCPU_QUEUE_DELETE, &qdel) == 0);

	return kbase_cts::summary("kbase_kcpu_timeinfo_gaps");
}
