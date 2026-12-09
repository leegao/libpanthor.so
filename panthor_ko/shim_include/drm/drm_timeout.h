/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_DRM_DRM_TIMEOUT_H
#define _UKSHIM_DRM_DRM_TIMEOUT_H

#include "linux/ukshim_base.h"
#include <limits.h>

/*
 * Convert an absolute CLOCK_MONOTONIC nanosecond timeout (as used by DRM
 * syncobj wait ioctls) into a relative jiffies timeout for schedule_timeout().
 */
static inline signed long drm_timeout_abs_to_jiffies(int64_t timeout_nsec)
{
	if (timeout_nsec <= 0)
		return 0;
	if (timeout_nsec >= INT64_MAX - 1000000LL)
		return MAX_SCHEDULE_TIMEOUT;
	int64_t now = (int64_t)ukshim_ktime_get_ns();
	if (timeout_nsec <= now)
		return 0;
	uint64_t diff_ns = (uint64_t)(timeout_nsec - now);
	uint64_t ns_per_jiffy = 1000000000ULL / (uint64_t)HZ;
	uint64_t j = (diff_ns + ns_per_jiffy - 1ULL) / ns_per_jiffy;
	if (j == 0)
		j = 1;
	if (j >= (uint64_t)MAX_SCHEDULE_TIMEOUT)
		return MAX_SCHEDULE_TIMEOUT - 1;
	return (signed long)j;
}

#endif /* _UKSHIM_DRM_DRM_TIMEOUT_H */
