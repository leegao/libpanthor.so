/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_CC_PLATFORM_H
#define _UKSHIM_LINUX_CC_PLATFORM_H
#include "linux/ukshim_base.h"
enum cc_attr { CC_ATTR_MEM_ENCRYPT = 0, CC_ATTR_GUEST_MEM_ENCRYPT = 1 };
static inline bool cc_platform_has(enum cc_attr attr) { (void)attr; return false; }
#endif
