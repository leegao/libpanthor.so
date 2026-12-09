/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_KCONFIG_H
#define _UKSHIM_LINUX_KCONFIG_H
#include "linux/ukshim_base.h"
#ifndef IS_BUILTIN
#define IS_BUILTIN(opt) IS_ENABLED(opt)
#endif
#ifndef IS_MODULE
#define IS_MODULE(opt) 0
#endif
#endif
