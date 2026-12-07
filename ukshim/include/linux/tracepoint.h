/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_TRACEPOINT_H
#define _UKSHIM_LINUX_TRACEPOINT_H
#include "linux/ukshim_base.h"
#define tracepoint_enabled(name) false
#define TRACE_EVENT(name, proto, args, tstruct, assign, print) \
	static inline void trace_##name(proto) { (void)0; } \
	static inline bool trace_##name##_enabled(void) { return false; }
#define TRACE_EVENT_FN(name, proto, args, tstruct, assign, print, reg, unreg) \
	static inline void trace_##name(proto) { (void)0; } \
	static inline bool trace_##name##_enabled(void) { return false; }
#define DECLARE_EVENT_CLASS(name, proto, args, tstruct, assign, print)
#define DEFINE_EVENT(template, name, proto, args) \
	static inline void trace_##name(proto) { (void)0; } \
	static inline bool trace_##name##_enabled(void) { return false; }
#define DEFINE_EVENT_PRINT(template, name, proto, args, print) \
	static inline void trace_##name(proto) { (void)0; } \
	static inline bool trace_##name##_enabled(void) { return false; }
#define TP_PROTO(args...) args
#define TP_ARGS(args...) args
#define TP_STRUCT__entry(args...)
#define TP_fast_assign(args...)
#define TP_printk(fmt, args...)
#endif
