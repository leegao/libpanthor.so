#ifndef _KBASE_LINUX_OF_PLATFORM_SHIM_H_
#define _KBASE_LINUX_OF_PLATFORM_SHIM_H_
struct device_node;
static inline int of_property_read_u32(const struct device_node *np, const char *propname, unsigned int *out_value)
{ (void)np; (void)propname; (void)out_value; return -1; }
static inline int of_property_read_u32_array(const struct device_node *np, const char *propname, unsigned int *out_values, size_t sz)
{ (void)np; (void)propname; (void)out_values; (void)sz; return -1; }
#endif
