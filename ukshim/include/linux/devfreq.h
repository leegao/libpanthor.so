/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_DEVFREQ_H
#define _UKSHIM_LINUX_DEVFREQ_H

#include "linux/ukshim_base.h"

#define DEVFREQ_GOV_SIMPLE_ONDEMAND "simple_ondemand"

enum devfreq_timer {
	DEVFREQ_TIMER_DEFERRABLE = 0,
	DEVFREQ_TIMER_DELAYED,
};

struct devfreq_simple_ondemand_data {
	unsigned int upthreshold;
	unsigned int downdifferential;
};

struct devfreq_dev_status {
	unsigned long total_time;
	unsigned long busy_time;
	unsigned long current_frequency;
	void *private_data;
};

struct devfreq_dev_profile {
	unsigned long initial_freq;
	unsigned int polling_ms;
	enum devfreq_timer timer;
	int (*target)(struct device *dev, unsigned long *freq, u32 flags);
	int (*get_dev_status)(struct device *dev, struct devfreq_dev_status *stat);
	int (*get_cur_freq)(struct device *dev, unsigned long *freq);
	void (*exit)(struct device *dev);
};

struct devfreq {
	struct device dev;
	struct devfreq_dev_profile *profile;
	void *data;
	unsigned long previous_freq;
};

static inline struct devfreq *devm_devfreq_add_device(
	struct device *dev,
	struct devfreq_dev_profile *profile,
	const char *governor_name,
	void *data)
{
	struct devfreq *df;

	(void)governor_name;
	df = (struct devfreq *)kzalloc(sizeof(*df), GFP_KERNEL);
	if (!df)
		return ERR_PTR(-ENOMEM);
	df->profile = profile;
	df->data = data;
	df->previous_freq = profile ? profile->initial_freq : 0;
	return df;
}

static inline int devfreq_resume_device(struct devfreq *devfreq)
{
	(void)devfreq;
	return 0;
}

static inline int devfreq_suspend_device(struct devfreq *devfreq)
{
	(void)devfreq;
	return 0;
}

#endif /* _UKSHIM_LINUX_DEVFREQ_H */
