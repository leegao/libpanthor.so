#include "panthor_cts_common.hpp"

using namespace panthor_cts;

/*
 * Panthor CTS: DRM Core Capabilities, Version, GEM Close & User MMIO Offset.
 * Realistic app sequence:
 *   1. Mesa PanVK startup probe: DRM_IOCTL_VERSION -> DRM_IOCTL_GET_CAP (all DRM caps)
 *   2. FEX / 32-bit-on-64-bit UMD startup: SET_USER_MMIO_OFFSET(32-bit & 64-bit) + mmap(flush_id)
 *   3. GEM object lifecycle + negative checks (double GEM_CLOSE, invalid handle, invalid MMIO offset)
 */
int main()
{
	PanthorClient cli;
	CTS_CHECK(cli.valid());

	/* Sequence 1: DRM_IOCTL_VERSION two-phase probe (sizes first, then strings) */
	struct drm_version ver {};
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_VERSION, &ver) == 0);
	CTS_CHECK(ver.version_major >= 1);
	CTS_CHECK(ver.name_len > 0);

	char name[64] = {}, date[64] = {}, desc[128] = {};
	ver.name = name;
	ver.name_len = sizeof(name);
	ver.date = date;
	ver.date_len = sizeof(date);
	ver.desc = desc;
	ver.desc_len = sizeof(desc);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_VERSION, &ver) == 0);
	CTS_CHECK(std::strcmp(name, "panthor") == 0);

	/* Sequence 2: DRM_IOCTL_GET_CAP across all Panthor-relevant DRM capabilities */
	struct drm_get_cap cap {};
	cap.capability = DRM_CAP_PRIME;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_GET_CAP, &cap) == 0);
	CTS_CHECK((cap.value & (DRM_PRIME_CAP_IMPORT | DRM_PRIME_CAP_EXPORT)) != 0);

	cap = {};
	cap.capability = DRM_CAP_SYNCOBJ;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_GET_CAP, &cap) == 0);
	CTS_CHECK(cap.value == 1);

	cap = {};
	cap.capability = DRM_CAP_SYNCOBJ_TIMELINE;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_GET_CAP, &cap) == 0);
	CTS_CHECK(cap.value == 1);

	cap = {};
	cap.capability = DRM_CAP_TIMESTAMP_MONOTONIC;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_GET_CAP, &cap) == 0);
	CTS_CHECK(cap.value == 1);

	cap = {};
	cap.capability = DRM_CAP_DUMB_BUFFER;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_GET_CAP, &cap) == 0);
	CTS_CHECK(cap.value <= 1);

	/* Sequence 3: DRM_IOCTL_PANTHOR_SET_USER_MMIO_OFFSET + mmap flush_id page */
	struct drm_panthor_set_user_mmio_offset mmio_off {};
	mmio_off.offset = DRM_PANTHOR_USER_MMIO_OFFSET_64BIT;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_SET_USER_MMIO_OFFSET, &mmio_off) == 0);

	void *flush_page = cli.mmap_bo(DRM_PANTHOR_USER_MMIO_OFFSET_64BIT, 4096, PROT_READ);
	CTS_CHECK(flush_page != MAP_FAILED);
	if (flush_page != MAP_FAILED) {
		uint32_t flush_id = *static_cast<const volatile uint32_t *>(flush_page);
		CTS_CHECK(flush_id >= 1U);
		CTS_CHECK(cli.munmap_bo(flush_page, 4096) == 0);
	}

	/* 32-bit emulator mode offset switch (e.g. FEX running 32-bit Vulkan ICD) */
	mmio_off.offset = DRM_PANTHOR_USER_MMIO_OFFSET_32BIT;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_SET_USER_MMIO_OFFSET, &mmio_off) == 0);

	void *flush_page32 = cli.mmap_bo(DRM_PANTHOR_USER_MMIO_OFFSET_32BIT, 4096, PROT_READ);
	CTS_CHECK(flush_page32 != MAP_FAILED);
	if (flush_page32 != MAP_FAILED)
		CTS_CHECK(cli.munmap_bo(flush_page32, 4096) == 0);

	/* Invalid MMIO offset must fail with -EINVAL */
	mmio_off.offset = 0x12340000ULL;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_SET_USER_MMIO_OFFSET, &mmio_off) < 0);
	CTS_CHECK(errno == EINVAL);

	/* Sequence 4: DRM_IOCTL_GEM_CLOSE valid + double-close error */
	uint32_t bo = cli.create_bo(4096);
	CTS_CHECK(bo > 0);
	CTS_CHECK(cli.close_gem(bo) == 0);
	CTS_CHECK(cli.close_gem(bo) < 0);

	/* Invalid GEM handle */
	CTS_CHECK(cli.close_gem(0xFFFFU) < 0);

	return summary("panthor_cts:drm_core_caps");
}
