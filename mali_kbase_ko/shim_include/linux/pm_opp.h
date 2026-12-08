#ifndef _KBASE_SHIM_LINUX_PM_OPP_H_
#define _KBASE_SHIM_LINUX_PM_OPP_H_
#include <mali_kbase.h>
struct dev_pm_opp { unsigned long freq; unsigned long volt; };
static inline struct dev_pm_opp *dev_pm_opp_find_freq_ceil(struct device *dev, unsigned long *freq) { (void)dev; (void)freq; return (struct dev_pm_opp *)(long)(-ENODEV); }
static inline struct dev_pm_opp *dev_pm_opp_find_freq_floor(struct device *dev, unsigned long *freq) { (void)dev; (void)freq; return (struct dev_pm_opp *)(long)(-ENODEV); }
static inline void dev_pm_opp_put(struct dev_pm_opp *opp) { (void)opp; }
static inline unsigned long dev_pm_opp_get_voltage(struct dev_pm_opp *opp) { return opp ? opp->volt : 800000UL; }
static inline unsigned long dev_pm_opp_get_freq(struct dev_pm_opp *opp) { return opp ? opp->freq : 850000000UL; }
static inline int dev_pm_opp_get_opp_count(struct device *dev) { (void)dev; return 0; }
static inline struct dev_pm_opp *dev_pm_opp_find_freq_exact(struct device *dev, unsigned long freq, bool available) { (void)dev; (void)freq; (void)available; return (struct dev_pm_opp *)(intptr_t)(-ENODEV); }
#endif
