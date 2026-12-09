/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_ASM_DIV64_H
#define _UKSHIM_ASM_DIV64_H
#include <stdint.h>
#define do_div(n, base) ({ \
	uint32_t __base = (base); \
	uint32_t __rem = (uint32_t)((uint64_t)(n) % __base); \
	(n) = (uint64_t)(n) / __base; \
	__rem; \
})
#endif
