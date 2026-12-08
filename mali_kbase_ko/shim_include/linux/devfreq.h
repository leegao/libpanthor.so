#ifndef _KBASE_SHIM_LINUX_DEVFREQ_H_
#define _KBASE_SHIM_LINUX_DEVFREQ_H_
#include <mali_kbase.h>
#include <linux/device.h>
struct devfreq_dev_status {
	unsigned long total_time;
	unsigned long busy_time;
	unsigned long current_frequency;
	void *private_data;
};
struct devfreq_dev_profile {
	unsigned long initial_freq;
	unsigned int polling_ms;
	int (*target)(struct device *dev, unsigned long *freq, u32 flags);
	int (*get_dev_status)(struct device *dev, struct devfreq_dev_status *stat);
	void (*exit)(struct device *dev);
	int (*get_cur_freq)(struct device *dev, unsigned long *freq);
	unsigned long *freq_table;
	unsigned int max_state;
};
struct devfreq {
	struct device dev;
	struct devfreq_dev_profile *profile;
	unsigned long previous_freq;
	struct mutex lock;
};
struct devfreq_simple_ondemand_data {
	unsigned int upthreshold;
	unsigned int downdifferential;
};
static inline struct devfreq *devfreq_add_device(struct device *dev, struct devfreq_dev_profile *profile, const char *governor_name, void *data) { (void)dev; (void)profile; (void)governor_name; (void)data; return NULL; }
static inline int devfreq_remove_device(struct devfreq *devfreq) { (void)devfreq; return 0; }
static inline int devfreq_suspend_device(struct devfreq *df) { (void)df; return 0; }
static inline int devfreq_resume_device(struct devfreq *df) { (void)df; return 0; }
static inline int devfreq_register_opp_notifier(struct device *dev, struct devfreq *devfreq) { (void)dev; (void)devfreq; return 0; }
static inline int devfreq_unregister_opp_notifier(struct device *dev, struct devfreq *devfreq) { (void)dev; (void)devfreq; return 0; }
static inline struct dev_pm_opp *devfreq_recommended_opp(struct device *dev, unsigned long *freq, u32 flags)
{
	(void)dev; (void)freq; (void)flags;
	return (struct dev_pm_opp *)(intptr_t)(-ENODEV);
}
#endif
