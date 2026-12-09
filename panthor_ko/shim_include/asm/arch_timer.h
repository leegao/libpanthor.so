#ifndef _UKSHIM_ASM_ARCH_TIMER_H
#define _UKSHIM_ASM_ARCH_TIMER_H
#include "linux/ukshim_base.h"
static inline u32 arch_timer_get_cntfrq(void) { return 24000000U; }
#endif
