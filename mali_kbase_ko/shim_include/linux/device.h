#ifndef _KBASE_SHIM_LINUX_DEVICE_H_
#define _KBASE_SHIM_LINUX_DEVICE_H_
#include <mali_kbase.h>
static inline void dev_set_drvdata(struct device *dev, void *data) { if (dev) dev->driver_data = data; }
#ifndef dev_get_drvdata
static inline void *dev_get_drvdata(const struct device *dev) { return dev ? dev->driver_data : NULL; }
#endif
#endif
