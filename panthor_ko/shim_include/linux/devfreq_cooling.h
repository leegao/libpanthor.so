/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_DEVFREQ_COOLING_H
#define _UKSHIM_LINUX_DEVFREQ_COOLING_H

#include "linux/ukshim_base.h"

struct devfreq;
struct devfreq_cooling_power;
struct thermal_cooling_device {
	int unused;
};

static inline struct thermal_cooling_device *devfreq_cooling_em_register(
	struct devfreq *df, struct devfreq_cooling_power *dfc_power)
{
	static struct thermal_cooling_device dummy_cooling;
	(void)df;
	(void)dfc_power;
	return &dummy_cooling;
}

#endif /* _UKSHIM_LINUX_DEVFREQ_COOLING_H */
