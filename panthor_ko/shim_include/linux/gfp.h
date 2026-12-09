/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_GFP_H
#define _UKSHIM_LINUX_GFP_H
#include "linux/ukshim_base.h"
#ifndef GFP_NOWAIT
#define GFP_NOWAIT GFP_ATOMIC
#ifndef __GFP_BITS_SHIFT
#define __GFP_BITS_SHIFT 27
#endif
#endif
#ifndef __GFP_ACCOUNT
#define __GFP_ACCOUNT 0U
#endif
#ifndef __GFP_RECLAIM
#define __GFP_RECLAIM (__GFP_DIRECT_RECLAIM | __GFP_KSWAPD_RECLAIM)
#endif
#ifndef gfpflags_allow_blocking
static inline bool gfpflags_allow_blocking(const gfp_t gfp_flags)
{
	return (gfp_flags & __GFP_DIRECT_RECLAIM) != 0;
}
#endif
#endif
