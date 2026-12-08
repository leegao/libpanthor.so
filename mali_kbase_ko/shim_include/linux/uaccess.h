#ifndef _KBASE_SHIM_LINUX_UACCESS_H_
#define _KBASE_SHIM_LINUX_UACCESS_H_

#include <mali_kbase.h>

static inline unsigned long copy_from_user(void *to, const void __user *from, unsigned long n)
{
	if (n == 0)
		return 0;
	if (!to || !from)
		return n;
	memcpy(to, from, n);
	return 0;
}

static inline unsigned long copy_to_user(void __user *to, const void *from, unsigned long n)
{
	if (n == 0)
		return 0;
	if (!to || !from)
		return n;
	memcpy(to, from, n);
	return 0;
}

#ifndef access_ok
#define access_ok(addr, size) ((addr) != NULL)
#endif

#ifndef get_user
#define get_user(x, ptr) ({ (x) = *(ptr); 0; })
#endif

#ifndef put_user
#define put_user(x, ptr) ({ *(ptr) = (x); 0; })
#endif

#endif /* _KBASE_SHIM_LINUX_UACCESS_H_ */
