#ifndef _KBASE_SHIM_MISCDEVICE_H_
#define _KBASE_SHIM_MISCDEVICE_H_
#include <linux/types.h>
#include <linux/fs.h>
#include <linux/device.h>
#ifndef MISC_DYNAMIC_MINOR
#define MISC_DYNAMIC_MINOR 255
#endif
#ifndef _KBASE_SHIM_MISCDEVICE_DEFINED_
#define _KBASE_SHIM_MISCDEVICE_DEFINED_
struct miscdevice {
	int minor;
	const char *name;
	const struct file_operations *fops;
	struct device *parent;
	struct device *this_device;
	unsigned short mode;
};
static inline int misc_register(struct miscdevice *misc) { (void)misc; return 0; }
static inline void misc_deregister(struct miscdevice *misc) { (void)misc; }
#endif
#endif
