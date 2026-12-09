/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_INIT_H
#define _UKSHIM_LINUX_INIT_H
#include "linux/ukshim_base.h"
#ifndef __init
#define __init
#endif
#ifndef __exit
#define __exit
#endif
#ifndef subsys_initcall
#define subsys_initcall(fn) \
	__attribute__((constructor)) static void __ukshim_subsys_init_##fn(void) { (void)fn(); }
#endif
#endif
