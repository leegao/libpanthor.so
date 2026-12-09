#ifndef _KBASE_SHIM_LINUX_KCONFIG_H_
#define _KBASE_SHIM_LINUX_KCONFIG_H_
#ifndef CONFIG_64BIT
#define CONFIG_64BIT 1
#endif
#ifndef CONFIG_SYSFS
#define CONFIG_SYSFS 1
#endif
#ifndef IS_ENABLED
#define __ukshim_arg_placeholder_1 0,
#define __ukshim_take_second_arg(__ignored, val, ...) val
#define __ukshim_is_defined3(x) __ukshim_take_second_arg(x 1, 0)
#define __ukshim_is_defined2(x) __ukshim_is_defined3(__ukshim_arg_placeholder_##x)
#define __ukshim_is_defined(x) __ukshim_is_defined2(x)
#define IS_ENABLED(option) __ukshim_is_defined(option)
#endif
#endif
