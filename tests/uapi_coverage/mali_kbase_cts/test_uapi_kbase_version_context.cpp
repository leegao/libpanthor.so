#include "kbase_cts_common.hpp"
#include <vector>

using namespace kbase_cts;

/*
 * mali_kbase CTS: Handshake, Context Properties, Disjoint, Priority & Timestamps.
 * Covers: VERSION_CHECK_RESERVED (0), VERSION_CHECK (52), SET_FLAGS (1), GET_GPUPROPS (3),
 *         GET_DDK_VERSION (13), GET_CONTEXT_ID (17), DISJOINT_QUERY (12),
 *         CONTEXT_PRIORITY_CHECK (54), SET_LIMITED_CORE_COUNT (55),
 *         GET_CPU_GPU_TIMEINFO (50), READ_USER_PAGE (60).
 * Realistic app sequence (ARM DDK base_context_init + vkEnumeratePhysicalDevices):
 *   1. Probe legacy VERSION_CHECK_RESERVED -> 0.0 -> probe CSF VERSION_CHECK -> 1.35
 *   2. SET_FLAGS once (second call rejected with -EINVAL)
 *   3. GET_DDK_VERSION size probe -> -EOVERFLOW on tiny buffer -> full readback
 *   4. GET_GPUPROPS size probe -> -EINVAL on tiny buffer -> full TLV stream parse
 *   5. GET_CONTEXT_ID unique across two contexts, DISJOINT_QUERY increments on signal,
 *      CONTEXT_PRIORITY_CHECK, SET_LIMITED_CORE_COUNT (valid & 0 -> -EINVAL),
 *      GET_CPU_GPU_TIMEINFO & READ_USER_PAGE monotonicity
 */
int main()
{
	KbaseSession sess;
	CTS_CHECK(sess.valid());

	/* 1. Legacy reserved handshake returns 0.0; CSF handshake returns 1.35 */
	struct kbase_ioctl_version_check vc {};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_VERSION_CHECK_RESERVED, &vc) == 0);
	CTS_CHECK(vc.major == 0 && vc.minor == 0);

	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_VERSION_CHECK, &vc) == 0);
	CTS_CHECK(vc.major == 1 && vc.minor >= 21);

	/* 2. SET_FLAGS succeeds once, rejects duplicate call */
	struct kbase_ioctl_set_flags sf {};
	sf.create_flags = 0;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_SET_FLAGS, &sf) == 0);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_SET_FLAGS, &sf) == -EINVAL);

	/* 3. GET_DDK_VERSION: size probe (buf=0), -EOVERFLOW, and full readback */
	struct kbase_ioctl_get_ddk_version dv {};
	int ver_len = sess.ioctl_call(KBASE_IOCTL_GET_DDK_VERSION, &dv);
	CTS_CHECK(ver_len > 5);

	char tiny[4] = {};
	dv.version_buffer = reinterpret_cast<uint64_t>(tiny);
	dv.size = sizeof(tiny);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_DDK_VERSION, &dv) == -EOVERFLOW);

	char ver_buf[64] = {};
	dv.version_buffer = reinterpret_cast<uint64_t>(ver_buf);
	dv.size = sizeof(ver_buf);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_DDK_VERSION, &dv) == ver_len);
	CTS_CHECK(std::strstr(ver_buf, "r54p3") != nullptr);

	/* 4. GET_GPUPROPS: size probe -> tiny buffer -EINVAL -> full TLV buffer */
	struct kbase_ioctl_get_gpuprops gp {};
	int prop_sz = sess.ioctl_call(KBASE_IOCTL_GET_GPUPROPS, &gp);
	CTS_CHECK(prop_sz > 100);

	std::vector<uint8_t> small_buf(16);
	gp.size = static_cast<uint32_t>(small_buf.size());
	gp.buffer = reinterpret_cast<uint64_t>(small_buf.data());
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_GPUPROPS, &gp) == -EINVAL);

	std::vector<uint8_t> full_buf(static_cast<size_t>(prop_sz));
	gp.size = static_cast<uint32_t>(full_buf.size());
	gp.buffer = reinterpret_cast<uint64_t>(full_buf.data());
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_GPUPROPS, &gp) == prop_sz);

	/* 5. GET_CONTEXT_ID unique across two open contexts on the same device */
	struct kbase_ioctl_get_context_id cid1 {}, cid2 {};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_CONTEXT_ID, &cid1) == 0);
	struct kbase_ko_context *ctx2 = kbase_ko_open(sess.dev());
	CTS_CHECK(ctx2 != nullptr);
	if (ctx2) {
		CTS_CHECK(kbase_ko_ioctl(ctx2, KBASE_IOCTL_GET_CONTEXT_ID, &cid2) == 0);
		CTS_CHECK(cid2.id != cid1.id);
		kbase_ko_close(ctx2);
	}

	/* 6. DISJOINT_QUERY tracks disjoint event signals */
	struct kbase_ioctl_disjoint_query dq1 {}, dq2 {};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_DISJOINT_QUERY, &dq1) == 0);
	kbase_ko_device_signal_disjoint(sess.dev());
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_DISJOINT_QUERY, &dq2) == 0);
	CTS_CHECK(dq2.counter == dq1.counter + 1U);

	/* 7. CONTEXT_PRIORITY_CHECK & SET_LIMITED_CORE_COUNT */
	struct kbase_ioctl_context_priority_check pc {};
	pc.priority = 2;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CONTEXT_PRIORITY_CHECK, &pc) == 0);

	struct kbase_ioctl_set_limited_core_count lc {};
	lc.max_core_count = 4;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_SET_LIMITED_CORE_COUNT, &lc) == 0);
	lc.max_core_count = 0;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_SET_LIMITED_CORE_COUNT, &lc) == -EINVAL);

	/* 8. GET_CPU_GPU_TIMEINFO & READ_USER_PAGE monotonicity */
	union kbase_ioctl_get_cpu_gpu_timeinfo ti1 {}, ti2 {};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &ti1) == 0);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &ti2) == 0);
	CTS_CHECK(ti2.out.timestamp >= ti1.out.timestamp);
	CTS_CHECK(ti2.out.cycle_counter >= ti1.out.cycle_counter);

	/* Upstream mali_kbase_core_linux.c: READ_USER_PAGE only permits offset==LATEST_FLUSH (0)
	 * with padding==0 and returns LATEST_FLUSH (POWER_DOWN_LATEST_FLUSH_VALUE=1) in val_lo, 0 in val_hi. */
	union kbase_ioctl_read_user_page rp1 {}, rp2 {};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_READ_USER_PAGE, &rp1) == 0);
	CTS_CHECK(rp1.out.val_lo == 1u && rp1.out.val_hi == 0u);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_READ_USER_PAGE, &rp2) == 0);
	uint64_t r1 = (static_cast<uint64_t>(rp1.out.val_hi) << 32) | rp1.out.val_lo;
	uint64_t r2 = (static_cast<uint64_t>(rp2.out.val_hi) << 32) | rp2.out.val_lo;
	CTS_CHECK(r2 >= r1);

	union kbase_ioctl_read_user_page rp_bad_off {};
	rp_bad_off.in.offset = 4u;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_READ_USER_PAGE, &rp_bad_off) == -EINVAL);

	union kbase_ioctl_read_user_page rp_bad_pad {};
	rp_bad_pad.in.offset = 0u;
	rp_bad_pad.in.padding = 1u;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_READ_USER_PAGE, &rp_bad_pad) == -EINVAL);

	return summary("mali_kbase_cts:version_context");
}
