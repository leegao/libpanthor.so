#ifndef _UKSHIM_LINUX_IOPOLL_H
#define _UKSHIM_LINUX_IOPOLL_H
#include "linux/ukshim_base.h"

#define read_poll_timeout(op, val, cond, sleep_us, timeout_us, sleep_before_read, args...) ({ \
	u64 __timeout = ktime_get_ns() + (u64)(timeout_us) * 1000ULL; \
	int __ret = 0; \
	if (sleep_before_read && (sleep_us)) \
		usleep_range((sleep_us), (sleep_us)); \
	for (;;) { \
		(val) = op(args); \
		if (cond) \
			break; \
		if ((timeout_us) && ktime_get_ns() > __timeout) { \
			(val) = op(args); \
			__ret = (cond) ? 0 : -ETIMEDOUT; \
			break; \
		} \
		if (sleep_us) \
			usleep_range((sleep_us), (sleep_us)); \
	} \
	__ret; \
})

#define read_poll_timeout_atomic(op, val, cond, delay_us, timeout_us, delay_before_read, args...) \
	read_poll_timeout(op, val, cond, delay_us, timeout_us, delay_before_read, args)

#endif
