#ifndef _KBASE_SHIM_HWCNT_MALI_KBASE_HWCNT_CONTEXT_H_
#define _KBASE_SHIM_HWCNT_MALI_KBASE_HWCNT_CONTEXT_H_
#include <mali_kbase.h>
struct kbase_hwcnt_context;
static inline void kbase_hwcnt_context_enable(struct kbase_hwcnt_context *hctx) { (void)hctx; return true; }
static inline void kbase_hwcnt_context_disable(struct kbase_hwcnt_context *hctx) { (void)hctx; return true; }
static inline bool kbase_hwcnt_context_disable_atomic(struct kbase_hwcnt_context *hctx) { (void)hctx; return true; }
static inline bool kbase_hwcnt_context_queue_work(struct kbase_hwcnt_context *hctx, struct work_struct *work) { (void)hctx; (void)work; return false; }
#endif
