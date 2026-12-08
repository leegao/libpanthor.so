#ifndef _KBASE_SHIM_ASM_DIV64_H_
#define _KBASE_SHIM_ASM_DIV64_H_
#include <linux/math64.h>
#ifndef do_div
#define do_div(n, base) ({ u32 __rem = (u32)((u64)(n) % (u32)(base)); (n) = (u64)(n) / (u32)(base); __rem; })
#endif
#endif
