#ifndef _UKSHIM_LINUX_TRACEPOINT_H
#define _UKSHIM_LINUX_TRACEPOINT_H
#include "linux/ukshim_base.h"
#define tracepoint_enabled(name) false
#define TRACE_EVENT(name, proto, args, tstruct, assign, print) \
	static inline void trace_##name(proto) { (void)0; }
#define TRACE_EVENT_FN(name, proto, args, tstruct, assign, print, reg, unreg) \
	static inline void trace_##name(proto) { (void)0; }
#define TP_PROTO(args...) args
#define TP_ARGS(args...) args
#define TP_STRUCT__entry(args...)
#define TP_fast_assign(args...)
#define TP_printk(fmt, args...)
#endif
