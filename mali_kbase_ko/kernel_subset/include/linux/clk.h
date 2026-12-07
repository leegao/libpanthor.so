#ifndef _KBASE_LINUX_CLK_SHIM_H_
#define _KBASE_LINUX_CLK_SHIM_H_
struct clk;
static inline unsigned long clk_get_rate(struct clk *c) { (void)c; return 850000000UL; }
#endif
