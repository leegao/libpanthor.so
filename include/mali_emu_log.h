/* SPDX-License-Identifier: MIT */
#ifndef MALI_EMU_LOG_H
#define MALI_EMU_LOG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum mali_emu_log_level {
	MALI_EMU_LOG_OFF     = 0,
	MALI_EMU_LOG_ERROR   = 1,
	MALI_EMU_LOG_INFO    = 2,
	MALI_EMU_LOG_DEBUG   = 3,
	MALI_EMU_LOG_VERBOSE = 4,
	MALI_EMU_LOG_TRACE   = 5,
};

/* Bitmask categories for selective backtraces (MALI_EMU_BACKTRACE=...) */
enum mali_emu_log_cat {
	MALI_EMU_CAT_NONE    = 0U,
	MALI_EMU_CAT_CSF     = (1U << 0),
	MALI_EMU_CAT_PANTHOR = (1U << 1),
	MALI_EMU_CAT_KBASE   = (1U << 2),
	MALI_EMU_CAT_DRM     = (1U << 3),
	MALI_EMU_CAT_MMU     = (1U << 4),
	MALI_EMU_CAT_BO      = (1U << 5),
	MALI_EMU_CAT_ATOMIC  = (1U << 6),
	MALI_EMU_CAT_SYNCOBJ = (1U << 7),
	MALI_EMU_CAT_KCPU    = (1U << 8),
	MALI_EMU_CAT_VGPU    = (1U << 9),
	MALI_EMU_CAT_OTHER   = (1U << 10),
	MALI_EMU_CAT_ALL     = 0x7FFU,
};

/*
 * Initialize or refresh logger configuration from environment variables:
 *   MALI_EMU_LOG_LEVEL=off|error|info|debug|verbose|trace
 *   PANTHOR_EMU_DEBUG=1 / KBASE_EMU_DEBUG=1 (alias for debug)
 *   PANTHOR_EMU_VERBOSE=1 / KBASE_EMU_VERBOSE=1 (alias for verbose)
 *   PANTHOR_EMU_TRACE=1 / KBASE_EMU_TRACE=1 (alias for trace)
 *   MALI_EMU_BACKTRACE=csf,panthor,kbase,drm,mmu,bo,atomic,syncobj,kcpu,vgpu,other,all
 *   MALI_EMU_UNWIND_ON_ERROR=1
 *   MALI_EMU_LOG_FILE=/path/to/log
 */
void mali_emu_log_init_from_env(void);

/* Programmatic overrides (useful for unit tests and tools) */
void mali_emu_log_set_level(enum mali_emu_log_level level);
enum mali_emu_log_level mali_emu_log_get_level(void);
void mali_emu_log_set_backtrace_mask(uint32_t cat_mask);
uint32_t mali_emu_log_get_backtrace_mask(void);
void mali_emu_log_set_unwind_on_error(bool enable);
bool mali_emu_log_get_unwind_on_error(void);
void mali_emu_log_set_stream(void *file_stream);

/* Thread-local call-chain indentation depth control */
void mali_emu_log_push_depth(void);
void mali_emu_log_pop_depth(void);
int  mali_emu_log_get_depth(void);

/* Core formatted logging with thread-local indentation */
void mali_emu_log_printf(enum mali_emu_log_level level,
			 enum mali_emu_log_cat cat,
			 const char *fmt, ...)
	__attribute__((format(printf, 3, 4)));

/* Emit a symbolized stack backtrace if cat matches MALI_EMU_BACKTRACE or force=true */
void mali_emu_log_backtrace(enum mali_emu_log_cat cat, const char *reason, bool force);

/* Log an IOCTL entry (pushes indent depth) and exit (pops indent depth, unwinds on error) */
void mali_emu_log_ioctl_enter(enum mali_emu_log_cat cat,
			      int fd,
			      unsigned int nr,
			      const char *name,
			      const char *params_fmt, ...)
	__attribute__((format(printf, 5, 6)));

void mali_emu_log_ioctl_exit(enum mali_emu_log_cat cat,
			     int fd,
			     unsigned int nr,
			     const char *name,
			     long ret,
			     int err_no,
			     const char *out_fmt, ...)
	__attribute__((format(printf, 7, 8)));

/* Hex-dump helper for full trace mode (touched memory / CSF buffers) */
void mali_emu_log_hexdump(enum mali_emu_log_level level,
			  enum mali_emu_log_cat cat,
			  const char *label,
			  uint64_t gpu_va,
			  const void *data,
			  size_t bytes);

/* Helper to parse a comma-separated category string into a bitmask */
uint32_t mali_emu_log_parse_categories(const char *spec);

/*
 * CQS / CSF GPU VA watchpoint logging (MALI_EMU_WATCH_VA=0xva1,0xva2,...).
 * Logs every CSF SYNC_ADD/SET/WAIT and mali_kbase KCPU CQS_SET/WAIT touching
 * a watched GPU VA even when MALI_EMU_LOG_LEVEL is OFF.
 */
void mali_emu_watch_va_clear(void);
bool mali_emu_watch_va_add(uint64_t gpu_va);
size_t mali_emu_watch_va_count(void);
bool mali_emu_watch_va_match(uint64_t gpu_va);
void mali_emu_watch_va_log(enum mali_emu_log_cat cat,
			   const char *op,
			   uint64_t gpu_va,
			   const char *detail_fmt, ...)
	__attribute__((format(printf, 4, 5)));

/* Symbolic IOCTL name lookups for DRM core, Panthor, and mali_kbase */
const char *mali_emu_drm_ioctl_name(unsigned int nr);
const char *mali_emu_kbase_ioctl_name(unsigned int nr);

#ifdef __cplusplus
}
#endif

#endif /* MALI_EMU_LOG_H */
