#ifndef _KBASE_LINUX_CLK_SHIM_H_
#define _KBASE_LINUX_CLK_SHIM_H_
#include <mali_kbase.h>
struct clk;
#ifndef PRE_RATE_CHANGE
#define PRE_RATE_CHANGE BIT(0)
extern struct kbase_clk_rate_trace_op_conf arb_clk_rate_trace_ops;
#endif
#ifndef POST_RATE_CHANGE
#define POST_RATE_CHANGE BIT(1)
extern struct kbase_clk_rate_trace_op_conf arb_clk_rate_trace_ops;
#endif
#ifndef ABORT_RATE_CHANGE
#define ABORT_RATE_CHANGE BIT(2)
extern struct kbase_clk_rate_trace_op_conf arb_clk_rate_trace_ops;
#endif
#ifndef NOTIFY_DONE
#define NOTIFY_DONE 0x0000
#define NOTIFY_OK   0x0001
#define NOTIFY_BAD  0x8002
extern struct kbase_clk_rate_trace_op_conf arb_clk_rate_trace_ops;
#endif
static inline unsigned long clk_get_rate(struct clk *c) { (void)c; return 850000000UL; }
static inline int clk_set_rate(struct clk *c, unsigned long rate) { (void)c; (void)rate; return 0; }
static inline int clk_prepare_enable(struct clk *c) { (void)c; return 0; }
static inline void clk_disable_unprepare(struct clk *c) { (void)c; }
extern struct kbase_clk_rate_trace_op_conf arb_clk_rate_trace_ops;
#endif
