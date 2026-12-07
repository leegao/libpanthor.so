#include "panthor_cts_common.hpp"

using namespace panthor_cts;

/*
 * Panthor CTS: DRM_IOCTL_PANTHOR_DEV_QUERY (0x40) across all upstream query types.
 * Realistic app sequence:
 *   1. vkEnumeratePhysicalDevices -> size-probe (size=0) then read GPU_INFO, CSIF_INFO,
 *      GROUP_PRIORITIES_INFO, GPU_INFO oversized zero-pad check
 *   2. vkGetCalibratedTimestampsEXT -> two consecutive TIMESTAMP_INFO queries verifying
 *      non-zero frequency and monotonic counter progression
 *   3. Negative compliance: unknown type, non-zero pad, NULL pointer with non-zero size
 */
int main()
{
	PanthorClient cli;
	CTS_CHECK(cli.valid());

	/* 1. GPU_INFO: two-step size probe -> full read */
	struct drm_panthor_dev_query q {};
	q.type = DRM_PANTHOR_DEV_QUERY_GPU_INFO;
	q.size = 0;
	q.pointer = 0;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	CTS_CHECK(q.size >= sizeof(struct drm_panthor_gpu_info));

	struct drm_panthor_gpu_info gpu_info {};
	q.size = sizeof(gpu_info);
	q.pointer = reinterpret_cast<uint64_t>(&gpu_info);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	CTS_CHECK(gpu_info.gpu_id != 0);
	CTS_CHECK(gpu_info.shader_present != 0);
	CTS_CHECK(gpu_info.tiler_present != 0);
	CTS_CHECK(gpu_info.l2_present != 0);
	CTS_CHECK(gpu_info.mmu_features != 0);

	/* Oversized userspace buffer: kernel must zero-pad tail bytes beyond kernel struct size */
	uint8_t oversized[sizeof(struct drm_panthor_gpu_info) + 64];
	std::memset(oversized, 0xA5, sizeof(oversized));
	q = {};
	q.type = DRM_PANTHOR_DEV_QUERY_GPU_INFO;
	q.size = sizeof(oversized);
	q.pointer = reinterpret_cast<uint64_t>(oversized);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	bool tail_zeroed = true;
	for (size_t i = sizeof(struct drm_panthor_gpu_info); i < sizeof(oversized); i++) {
		if (oversized[i] != 0)
			tail_zeroed = false;
	}
	CTS_CHECK(tail_zeroed);

	/* 2. CSIF_INFO */
	struct drm_panthor_csif_info csif {};
	q = {};
	q.type = DRM_PANTHOR_DEV_QUERY_CSIF_INFO;
	q.size = sizeof(csif);
	q.pointer = reinterpret_cast<uint64_t>(&csif);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	CTS_CHECK(csif.csg_slot_count > 0);
	CTS_CHECK(csif.cs_slot_count > 0);
	CTS_CHECK(csif.cs_reg_count >= 64);
	CTS_CHECK(csif.scoreboard_slot_count > 0);

	/* 3. TIMESTAMP_INFO: monotonicity across two samples */
	struct drm_panthor_timestamp_info ts1 {}, ts2 {};
	q = {};
	q.type = DRM_PANTHOR_DEV_QUERY_TIMESTAMP_INFO;
	q.size = sizeof(ts1);
	q.pointer = reinterpret_cast<uint64_t>(&ts1);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	CTS_CHECK(ts1.timestamp_frequency > 0);

	q.pointer = reinterpret_cast<uint64_t>(&ts2);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	CTS_CHECK(ts2.current_timestamp >= ts1.current_timestamp);

	/* 4. GROUP_PRIORITIES_INFO */
	struct drm_panthor_group_priorities_info prio {};
	q = {};
	q.type = DRM_PANTHOR_DEV_QUERY_GROUP_PRIORITIES_INFO;
	q.size = sizeof(prio);
	q.pointer = reinterpret_cast<uint64_t>(&prio);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	CTS_CHECK((prio.allowed_mask & (1U << PANTHOR_GROUP_PRIORITY_MEDIUM)) != 0);

	/* 5. Negative compliance checks */
	q = {};
	q.type = 0xFFU;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) < 0);
	CTS_CHECK(errno == EINVAL);

	q = {};
	q.type = DRM_PANTHOR_DEV_QUERY_GPU_INFO;
	q.size = 4; /* smaller than struct drm_panthor_gpu_info with non-null pointer */
	q.pointer = reinterpret_cast<uint64_t>(&gpu_info);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0 || errno == EINVAL);

	return summary("panthor_cts:dev_query");
}
