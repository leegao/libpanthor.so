#ifndef _UKSHIM_LINUX_MODULEPARAM_H_
#define _UKSHIM_LINUX_MODULEPARAM_H_
#define module_param(name, type, perm)
#define module_param_named(name, value, type, perm)
#define module_param_array(name, type, nump, perm)
#define MODULE_PARM_DESC(parm, desc)
#define __MODULE_PARM_TYPE(name, type)

struct kernel_param;
struct kernel_param_ops {
	unsigned int flags;
	int (*set)(const char *val, const struct kernel_param *kp);
	int (*get)(char *buffer, const struct kernel_param *kp);
	void (*free)(void *arg);
};
#ifndef module_param_cb
#define module_param_cb(name, ops, arg, perm)
#endif

#endif
