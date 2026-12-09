/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_PM_OPP_H
#define _UKSHIM_LINUX_PM_OPP_H

#include "linux/ukshim_base.h"

struct opp_table {
	int unused;
};

struct dev_pm_opp {
	unsigned long rate;
};

static inline struct opp_table *dev_pm_opp_get_opp_table(struct device *dev)
{
	(void)dev;
	return ERR_PTR(-ENODEV);
}

static inline void dev_pm_opp_put_opp_table(struct opp_table *opp_table)
{
	(void)opp_table;
}

static inline int devm_pm_opp_set_regulators(struct device *dev,
					     const char *const names[])
{
	(void)dev;
	(void)names;
	return -ENODEV;
}

static inline int devm_pm_opp_of_add_table(struct device *dev)
{
	(void)dev;
	return 0;
}

static inline struct dev_pm_opp *devfreq_recommended_opp(struct device *dev,
							 unsigned long *freq,
							 u32 flags)
{
	static struct dev_pm_opp default_opp = { .rate = 800000000UL };
	(void)dev;
	(void)flags;
	if (freq && *freq == 0)
		*freq = default_opp.rate;
	return &default_opp;
}

static inline struct dev_pm_opp *dev_pm_opp_find_freq_floor(struct device *dev,
							    unsigned long *freq)
{
	static struct dev_pm_opp max_opp = { .rate = 800000000UL };
	(void)dev;
	if (freq)
		*freq = max_opp.rate;
	return &max_opp;
}

static inline void dev_pm_opp_put(struct dev_pm_opp *opp)
{
	(void)opp;
}

static inline int dev_pm_opp_set_rate(struct device *dev, unsigned long target_freq)
{
	(void)dev;
	(void)target_freq;
	return 0;
}

static inline int dev_pm_opp_set_opp(struct device *dev, struct dev_pm_opp *opp)
{
	(void)dev;
	(void)opp;
	return 0;
}

static inline int devm_regulator_get_enable_optional(struct device *dev, const char *id)
{
	(void)dev;
	(void)id;
	return -ENODEV;
}

#endif /* _UKSHIM_LINUX_PM_OPP_H */
