#ifndef _KBASE_SHIM_LINUX_PLATFORM_DEVICE_H_
#define _KBASE_SHIM_LINUX_PLATFORM_DEVICE_H_
#include <mali_kbase.h>
#include <linux/ioport.h>
struct platform_device {
	const char *name;
	int id;
	struct device dev;
	u32 num_resources;
	struct resource *resource;
};
struct platform_driver {
	int (*probe)(struct platform_device *);
	int (*remove)(struct platform_device *);
	struct {
		const char *name;
		const void *pm;
		const void *of_match_table;
		int probe_type;
	} driver;
};
struct platform_device *platform_device_alloc(const char *name, int id);
int platform_device_add_resources(struct platform_device *pdev, const struct resource *res, unsigned int num);
int platform_device_add_data(struct platform_device *pdev, const void *data, size_t size);
int platform_device_add(struct platform_device *pdev);
void platform_device_put(struct platform_device *pdev);
void platform_device_unregister(struct platform_device *pdev);
static inline void *platform_get_drvdata(const struct platform_device *pdev) { return pdev ? pdev->dev.driver_data : NULL; }
static inline void platform_set_drvdata(struct platform_device *pdev, void *data) { if (pdev) pdev->dev.driver_data = data; }
#endif
