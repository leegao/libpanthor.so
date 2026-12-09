#ifndef _KBASE_SHIM_LINUX_OF_H_
#define _KBASE_SHIM_LINUX_OF_H_
#include <mali_kbase.h>
static inline int of_property_read_u64(const struct device_node *np, const char *propname, u64 *out_value) { (void)np; (void)propname; if (out_value) *out_value = 0; return -EINVAL; }
#endif
