/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_FS_H
#define _UKSHIM_LINUX_FS_H

#include <fcntl.h>
#include <linux/ukshim_base.h>

#ifndef EPOLLIN
#define EPOLLIN 0x0001
#endif
#ifndef EPOLLERR
#define EPOLLERR 0x0008
#endif
#ifndef EPOLLNVAL
#define EPOLLNVAL 0x0020
#endif

static inline void poll_wait(struct file *filp, wait_queue_head_t *wait_address,
			     poll_table *p)
{
	(void)filp;
	(void)wait_address;
	(void)p;
}

#ifndef compat_ptr_ioctl
#define compat_ptr_ioctl NULL
#endif

#endif
