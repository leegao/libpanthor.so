#include "kbase_cts_common.hpp"
#include <vector>

using namespace kbase_cts;

/*
 * mali_kbase CTS: CSF Global Interface & Queue Group Versioning / Lifecycle.
 * Covers: CS_GET_GLB_IFACE (51), CS_QUEUE_GROUP_CREATE (63),
 *         CS_QUEUE_GROUP_CREATE_1_6 (42), CS_QUEUE_GROUP_CREATE_1_18 (58),
 *         CS_QUEUE_GROUP_CREATE_1_35 (58), QUEUE_GROUP_CLEAR_FAULTS (61),
 *         CS_QUEUE_GROUP_TERMINATE (43).
 * Realistic app sequence:
 *   1. CS_GET_GLB_IFACE two-phase query (probe group_num/total_stream_num, then read arrays)
 *   2. Create CSF queue groups across ALL 4 ABI versions (current, 1_6, 1_18, 1_35) ->
 *      verify unique group handles & UIDs
 *   3. QUEUE_GROUP_CLEAR_FAULTS on active group
 *   4. Terminate all groups + negative checks (double-terminate, cs_min=0, cs_min=9)
 */
int main()
{
	KbaseSession sess;
	CTS_CHECK(sess.valid());
	CTS_CHECK(sess.handshake_and_set_flags());

	/* 1. CS_GET_GLB_IFACE two-phase probe */
	union kbase_ioctl_cs_get_glb_iface gi {};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_GET_GLB_IFACE, &gi) == 0);
	CTS_CHECK(gi.out.glb_version > 0);
	CTS_CHECK(gi.out.group_num > 0 && gi.out.total_stream_num > 0);

	std::vector<struct basep_cs_group_control> g_arr(gi.out.group_num);
	std::vector<struct basep_cs_stream_control> s_arr(gi.out.total_stream_num);
	union kbase_ioctl_cs_get_glb_iface gi2 {};
	gi2.in.max_group_num = static_cast<uint32_t>(g_arr.size());
	gi2.in.max_total_stream_num = static_cast<uint32_t>(s_arr.size());
	gi2.in.groups_ptr = reinterpret_cast<uint64_t>(g_arr.data());
	gi2.in.streams_ptr = reinterpret_cast<uint64_t>(s_arr.data());
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_GET_GLB_IFACE, &gi2) == 0);
	CTS_CHECK(g_arr[0].stream_num > 0 && g_arr[0].suspend_size > 0);
	CTS_CHECK((s_arr[0].features & 0xFFU) >= 64); /* >= 64 work registers */

	/* 2. Create groups across all 4 ABI versions */
	union kbase_ioctl_cs_queue_group_create gc_cur {};
	gc_cur.in.tiler_mask = 1;
	gc_cur.in.fragment_mask = 0xF;
	gc_cur.in.compute_mask = 0xF;
	gc_cur.in.cs_min = 2;
	gc_cur.in.priority = 1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &gc_cur) == 0);

	union kbase_ioctl_cs_queue_group_create_1_6 gc_16 {};
	gc_16.in.compute_mask = 0xF;
	gc_16.in.cs_min = 1;
	gc_16.in.priority = 1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6, &gc_16) == 0);

	union kbase_ioctl_cs_queue_group_create_1_18 gc_118 {};
	gc_118.in.compute_mask = 0xF;
	gc_118.in.cs_min = 1;
	gc_118.in.priority = 1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_18, &gc_118) == 0);

#ifdef KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_35
	union kbase_ioctl_cs_queue_group_create_1_35 gc_135 {};
	gc_135.in.compute_mask = 0xF;
	gc_135.in.cs_min = 1;
	gc_135.in.priority = 1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_35, &gc_135) == 0);
	CTS_CHECK(gc_118.out.group_uid != gc_135.out.group_uid);
#endif

	CTS_CHECK(gc_cur.out.group_uid != gc_16.out.group_uid);

	/* 3. QUEUE_GROUP_CLEAR_FAULTS */
	uint64_t dummy_q_va = 0x100000ULL;
	struct kbase_ioctl_queue_group_clear_faults cf {};
	cf.addr = reinterpret_cast<uint64_t>(&dummy_q_va);
	cf.nr_queues = 1;
	/* Upstream kbase_csf_queue_group_clear_faults rejects unregistered queue VA with -EFAULT */
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_QUEUE_GROUP_CLEAR_FAULTS, &cf) == -EFAULT);

	/* 4. Terminate all 4 groups + double-terminate check */
	uint8_t handles[] = {
		gc_cur.out.group_handle, gc_16.out.group_handle,
		gc_118.out.group_handle,
#ifdef KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_35
		gc_135.out.group_handle,
#endif
	};
	for (uint8_t h : handles) {
		struct kbase_ioctl_cs_queue_group_term gt {};
		gt.group_handle = h;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gt) == 0);
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gt) == -EINVAL);
	}

	/* Negative cs_min checks */
	union kbase_ioctl_cs_queue_group_create bad_gc {};
	bad_gc.in.cs_min = 0;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &bad_gc) == -EINVAL);
	bad_gc.in.cs_min = 9;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &bad_gc) == -EINVAL);

	return summary("mali_kbase_cts:csf_glb_group");
}
