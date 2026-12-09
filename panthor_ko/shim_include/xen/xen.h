/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_XEN_XEN_H
#define _UKSHIM_XEN_XEN_H
#include "linux/ukshim_base.h"
static inline bool xen_pv_domain(void) { return false; }
#endif
