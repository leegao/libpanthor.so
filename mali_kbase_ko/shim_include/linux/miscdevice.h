#ifndef _KBASE_SHIM_LINUX_MISCDEVICE_H_
#define _KBASE_SHIM_LINUX_MISCDEVICE_H_
#include <mali_kbase.h>
struct miscdevice { int minor; const char *name; const struct file_operations *fops; struct device *this_device; };
#endif
