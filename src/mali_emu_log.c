/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "mali_emu_log.h"

#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#define MAX_INDENT_DEPTH 16
#define MAX_BT_FRAMES    32

static pthread_mutex_t g_log_lock = PTHREAD_MUTEX_INITIALIZER;
static bool g_log_inited = false;
static enum mali_emu_log_level g_log_level = MALI_EMU_LOG_OFF;
static uint32_t g_bt_mask = MALI_EMU_CAT_NONE;
static bool g_unwind_on_error = false;
static FILE *g_log_fp = NULL;
static bool g_log_fp_owned = false;

#define MAX_WATCH_VAS 32
static uint64_t g_watch_vas[MAX_WATCH_VAS];
static size_t g_watch_va_count = 0;

static __thread int tl_indent_depth = 0;

static long current_tid(void)
{
	return (long)syscall(SYS_gettid);
}

static const char *level_str(enum mali_emu_log_level lv)
{
	switch (lv) {
	case MALI_EMU_LOG_ERROR:   return "ERR";
	case MALI_EMU_LOG_INFO:    return "INF";
	case MALI_EMU_LOG_DEBUG:   return "DBG";
	case MALI_EMU_LOG_VERBOSE: return "VRB";
	case MALI_EMU_LOG_TRACE:   return "TRC";
	default:                   return "OFF";
	}
}

static const char *cat_str(enum mali_emu_log_cat cat)
{
	switch (cat) {
	case MALI_EMU_CAT_CSF:     return "csf";
	case MALI_EMU_CAT_PANTHOR: return "panthor";
	case MALI_EMU_CAT_KBASE:   return "kbase";
	case MALI_EMU_CAT_DRM:     return "drm";
	case MALI_EMU_CAT_MMU:     return "mmu";
	case MALI_EMU_CAT_BO:      return "bo";
	case MALI_EMU_CAT_ATOMIC:  return "atomic";
	case MALI_EMU_CAT_SYNCOBJ: return "syncobj";
	case MALI_EMU_CAT_KCPU:    return "kcpu";
	case MALI_EMU_CAT_VGPU:    return "vgpu";
	case MALI_EMU_CAT_OTHER:   return "other";
	default:                   return "emu";
	}
}

uint32_t mali_emu_log_parse_categories(const char *spec)
{
	if (!spec || !spec[0])
		return MALI_EMU_CAT_NONE;
	uint32_t mask = 0;
	char buf[256];
	snprintf(buf, sizeof(buf), "%s", spec);
	char *save = NULL;
	for (char *tok = strtok_r(buf, ",; ", &save); tok; tok = strtok_r(NULL, ",; ", &save)) {
		if (strcmp(tok, "all") == 0 || strcmp(tok, "1") == 0)
			mask |= MALI_EMU_CAT_ALL;
		else if (strcmp(tok, "csf") == 0)
			mask |= MALI_EMU_CAT_CSF;
		else if (strcmp(tok, "panthor") == 0)
			mask |= MALI_EMU_CAT_PANTHOR;
		else if (strcmp(tok, "kbase") == 0)
			mask |= MALI_EMU_CAT_KBASE;
		else if (strcmp(tok, "drm") == 0)
			mask |= MALI_EMU_CAT_DRM;
		else if (strcmp(tok, "mmu") == 0)
			mask |= MALI_EMU_CAT_MMU;
		else if (strcmp(tok, "bo") == 0)
			mask |= MALI_EMU_CAT_BO;
		else if (strcmp(tok, "atomic") == 0)
			mask |= MALI_EMU_CAT_ATOMIC;
		else if (strcmp(tok, "syncobj") == 0)
			mask |= MALI_EMU_CAT_SYNCOBJ;
		else if (strcmp(tok, "kcpu") == 0)
			mask |= MALI_EMU_CAT_KCPU;
		else if (strcmp(tok, "vgpu") == 0)
			mask |= MALI_EMU_CAT_VGPU;
		else if (strcmp(tok, "other") == 0 || strcmp(tok, "others") == 0)
			mask |= MALI_EMU_CAT_OTHER;
	}
	return mask;
}

static void ensure_inited_locked(void)
{
	if (g_log_inited)
		return;
	g_log_inited = true;

	enum mali_emu_log_level lv = MALI_EMU_LOG_OFF;
	const char *env_lv = getenv("MALI_EMU_LOG_LEVEL");
	if (env_lv && env_lv[0]) {
		if (strcmp(env_lv, "error") == 0)        lv = MALI_EMU_LOG_ERROR;
		else if (strcmp(env_lv, "info") == 0)    lv = MALI_EMU_LOG_INFO;
		else if (strcmp(env_lv, "debug") == 0)   lv = MALI_EMU_LOG_DEBUG;
		else if (strcmp(env_lv, "verbose") == 0) lv = MALI_EMU_LOG_VERBOSE;
		else if (strcmp(env_lv, "trace") == 0)   lv = MALI_EMU_LOG_TRACE;
		else if (strcmp(env_lv, "off") == 0)     lv = MALI_EMU_LOG_OFF;
		else                                     lv = (enum mali_emu_log_level)atoi(env_lv);
	}
	if (getenv("PANTHOR_EMU_DEBUG") || getenv("KBASE_EMU_DEBUG")) {
		if (lv < MALI_EMU_LOG_DEBUG)
			lv = MALI_EMU_LOG_DEBUG;
	}
	if (getenv("PANTHOR_EMU_VERBOSE") || getenv("KBASE_EMU_VERBOSE")) {
		if (lv < MALI_EMU_LOG_VERBOSE)
			lv = MALI_EMU_LOG_VERBOSE;
	}
	if (getenv("PANTHOR_EMU_TRACE") || getenv("KBASE_EMU_TRACE")) {
		if (lv < MALI_EMU_LOG_TRACE)
			lv = MALI_EMU_LOG_TRACE;
	}
	g_log_level = lv;

	const char *bt = getenv("MALI_EMU_BACKTRACE");
	if (bt && bt[0])
		g_bt_mask = mali_emu_log_parse_categories(bt);

	const char *unw = getenv("MALI_EMU_UNWIND_ON_ERROR");
	if ((unw && unw[0] && strcmp(unw, "0") != 0) || lv >= MALI_EMU_LOG_TRACE)
		g_unwind_on_error = true;

	const char *path = getenv("MALI_EMU_LOG_FILE");
	if (path && path[0]) {
		FILE *f = fopen(path, "a");
		if (f) {
			g_log_fp = f;
			g_log_fp_owned = true;
		}
	}
	if (!g_log_fp)
		g_log_fp = stderr;

	g_watch_va_count = 0;
	const char *wva = getenv("MALI_EMU_WATCH_VA");
	if (wva && wva[0]) {
		char wbuf[512];
		snprintf(wbuf, sizeof(wbuf), "%s", wva);
		char *save = NULL;
		for (char *tok = strtok_r(wbuf, ",; ", &save);
		     tok && g_watch_va_count < MAX_WATCH_VAS;
		     tok = strtok_r(NULL, ",; ", &save)) {
			char *end = NULL;
			unsigned long long va = strtoull(tok, &end, 0);
			if (end != tok && va != 0ULL)
				g_watch_vas[g_watch_va_count++] = (uint64_t)va;
		}
	}
}

void mali_emu_log_init_from_env(void)
{
	pthread_mutex_lock(&g_log_lock);
	g_log_inited = false;
	ensure_inited_locked();
	pthread_mutex_unlock(&g_log_lock);
}

void mali_emu_log_set_level(enum mali_emu_log_level level)
{
	pthread_mutex_lock(&g_log_lock);
	ensure_inited_locked();
	g_log_level = level;
	pthread_mutex_unlock(&g_log_lock);
}

enum mali_emu_log_level mali_emu_log_get_level(void)
{
	if (!g_log_inited) {
		pthread_mutex_lock(&g_log_lock);
		ensure_inited_locked();
		pthread_mutex_unlock(&g_log_lock);
	}
	return g_log_level;
}

void mali_emu_log_set_backtrace_mask(uint32_t cat_mask)
{
	pthread_mutex_lock(&g_log_lock);
	ensure_inited_locked();
	g_bt_mask = cat_mask;
	pthread_mutex_unlock(&g_log_lock);
}

uint32_t mali_emu_log_get_backtrace_mask(void)
{
	if (!g_log_inited) {
		pthread_mutex_lock(&g_log_lock);
		ensure_inited_locked();
		pthread_mutex_unlock(&g_log_lock);
	}
	return g_bt_mask;
}

void mali_emu_log_set_unwind_on_error(bool enable)
{
	pthread_mutex_lock(&g_log_lock);
	ensure_inited_locked();
	g_unwind_on_error = enable;
	pthread_mutex_unlock(&g_log_lock);
}

bool mali_emu_log_get_unwind_on_error(void)
{
	if (!g_log_inited) {
		pthread_mutex_lock(&g_log_lock);
		ensure_inited_locked();
		pthread_mutex_unlock(&g_log_lock);
	}
	return g_unwind_on_error;
}

void mali_emu_log_set_stream(void *file_stream)
{
	pthread_mutex_lock(&g_log_lock);
	ensure_inited_locked();
	if (g_log_fp && g_log_fp_owned) {
		fclose(g_log_fp);
		g_log_fp_owned = false;
	}
	g_log_fp = file_stream ? (FILE *)file_stream : stderr;
	pthread_mutex_unlock(&g_log_lock);
}

void mali_emu_log_push_depth(void)
{
	if (tl_indent_depth < MAX_INDENT_DEPTH)
		tl_indent_depth++;
}

void mali_emu_log_pop_depth(void)
{
	if (tl_indent_depth > 0)
		tl_indent_depth--;
}

int mali_emu_log_get_depth(void)
{
	return tl_indent_depth;
}

static void write_indent_locked(FILE *fp, int depth)
{
	if (depth < 0) depth = 0;
	if (depth > MAX_INDENT_DEPTH) depth = MAX_INDENT_DEPTH;
	for (int i = 0; i < depth; i++)
		fputs("  ", fp);
}

void mali_emu_log_printf(enum mali_emu_log_level level,
			 enum mali_emu_log_cat cat,
			 const char *fmt, ...)
{
	if (mali_emu_log_get_level() < level)
		return;
	char msg[1024];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(msg, sizeof(msg), fmt, ap);
	va_end(ap);

	pthread_mutex_lock(&g_log_lock);
	ensure_inited_locked();
	FILE *fp = g_log_fp ? g_log_fp : stderr;
	fprintf(fp, "[t%ld][%s][%-7s] ", current_tid(), level_str(level), cat_str(cat));
	write_indent_locked(fp, tl_indent_depth);
	fputs(msg, fp);
	if (msg[0] == '\0' || msg[strlen(msg) - 1] != '\n')
		fputc('\n', fp);
	fflush(fp);
	pthread_mutex_unlock(&g_log_lock);
}

void mali_emu_log_backtrace(enum mali_emu_log_cat cat, const char *reason, bool force)
{
	uint32_t mask = mali_emu_log_get_backtrace_mask();
	if (!force && (mask & (uint32_t)cat) == 0U)
		return;

	void *frames[MAX_BT_FRAMES];
	int n = backtrace(frames, MAX_BT_FRAMES);

	pthread_mutex_lock(&g_log_lock);
	ensure_inited_locked();
	FILE *fp = g_log_fp ? g_log_fp : stderr;
	fprintf(fp, "[t%ld][BT ][%-7s] ", current_tid(), cat_str(cat));
	write_indent_locked(fp, tl_indent_depth);
	fprintf(fp, "backtrace (%s, %d frames):\n", reason ? reason : "trace", n);
	for (int i = 1; i < n; i++) {
		Dl_info di;
		memset(&di, 0, sizeof(di));
		fprintf(fp, "[t%ld][BT ][%-7s] ", current_tid(), cat_str(cat));
		write_indent_locked(fp, tl_indent_depth + 1);
		if (dladdr(frames[i], &di) && di.dli_fname) {
			const char *base = strrchr(di.dli_fname, '/');
			base = base ? base + 1 : di.dli_fname;
			uintptr_t foff = (uintptr_t)frames[i] - (uintptr_t)di.dli_fbase;
			if (di.dli_sname) {
				uintptr_t soff = (uintptr_t)frames[i] - (uintptr_t)di.dli_saddr;
				fprintf(fp, "#%-2d %p %s+0x%lx (%s+0x%lx)\n",
					i - 1, frames[i], base, (unsigned long)foff,
					di.dli_sname, (unsigned long)soff);
			} else {
				fprintf(fp, "#%-2d %p %s+0x%lx\n",
					i - 1, frames[i], base, (unsigned long)foff);
			}
		} else {
			fprintf(fp, "#%-2d %p <unknown>\n", i - 1, frames[i]);
		}
	}
	fflush(fp);
	pthread_mutex_unlock(&g_log_lock);
}

void mali_emu_log_ioctl_enter(enum mali_emu_log_cat cat,
			      int fd,
			      unsigned int nr,
			      const char *name,
			      const char *params_fmt, ...)
{
	enum mali_emu_log_level lv = mali_emu_log_get_level();
	uint32_t bt = mali_emu_log_get_backtrace_mask();
	if (lv >= MALI_EMU_LOG_DEBUG) {
		char pbuf[512];
		pbuf[0] = '\0';
		if (params_fmt && params_fmt[0]) {
			va_list ap;
			va_start(ap, params_fmt);
			vsnprintf(pbuf, sizeof(pbuf), params_fmt, ap);
			va_end(ap);
		}
		mali_emu_log_printf(MALI_EMU_LOG_DEBUG, cat,
				    "ioctl_enter fd=%d nr=0x%02x (%s)%s%s",
				    fd, nr, name ? name : "UNKNOWN",
				    pbuf[0] ? " " : "", pbuf);
	}
	if ((bt & (uint32_t)cat) != 0U)
		mali_emu_log_backtrace(cat, name ? name : "ioctl", false);
	mali_emu_log_push_depth();
}

void mali_emu_log_ioctl_exit(enum mali_emu_log_cat cat,
			     int fd,
			     unsigned int nr,
			     const char *name,
			     long ret,
			     int err_no,
			     const char *out_fmt, ...)
{
	mali_emu_log_pop_depth();
	bool is_err = (ret < 0);
	enum mali_emu_log_level lv = mali_emu_log_get_level();
	if (lv >= MALI_EMU_LOG_DEBUG || (is_err && lv >= MALI_EMU_LOG_ERROR)) {
		char obuf[512];
		obuf[0] = '\0';
		if (out_fmt && out_fmt[0]) {
			va_list ap;
			va_start(ap, out_fmt);
			vsnprintf(obuf, sizeof(obuf), out_fmt, ap);
			va_end(ap);
		}
		if (is_err) {
			int e = err_no > 0 ? err_no : (int)(-ret);
			mali_emu_log_printf(MALI_EMU_LOG_ERROR, cat,
					    "ioctl_exit  fd=%d nr=0x%02x (%s) -> ERR ret=%ld errno=%d (%s)%s%s",
					    fd, nr, name ? name : "UNKNOWN",
					    ret, e, strerror(e),
					    obuf[0] ? " " : "", obuf);
		} else {
			mali_emu_log_printf(MALI_EMU_LOG_DEBUG, cat,
					    "ioctl_exit  fd=%d nr=0x%02x (%s) -> OK ret=%ld%s%s",
					    fd, nr, name ? name : "UNKNOWN",
					    ret, obuf[0] ? " " : "", obuf);
		}
	}
	if (is_err && mali_emu_log_get_unwind_on_error())
		mali_emu_log_backtrace(cat, name ? name : "ioctl_error", true);
}

void mali_emu_log_hexdump(enum mali_emu_log_level level,
			  enum mali_emu_log_cat cat,
			  const char *label,
			  uint64_t gpu_va,
			  const void *data,
			  size_t bytes)
{
	if (mali_emu_log_get_level() < level || !data || bytes == 0)
		return;
	const uint8_t *p = (const uint8_t *)data;
	size_t capped = bytes > 128U ? 128U : bytes;
	mali_emu_log_printf(level, cat, "hexdump %s va=0x%llx (%zu/%zu bytes):",
			    label ? label : "mem", (unsigned long long)gpu_va, capped, bytes);
	for (size_t off = 0; off < capped; off += 16U) {
		char line[128];
		int pos = snprintf(line, sizeof(line), "  +0x%03zx:", off);
		for (size_t j = 0; j < 16U && (off + j) < capped; j++)
			pos += snprintf(line + pos, sizeof(line) - (size_t)pos, " %02x", p[off + j]);
		mali_emu_log_printf(level, cat, "%s", line);
	}
}

void mali_emu_watch_va_clear(void)
{
	pthread_mutex_lock(&g_log_lock);
	ensure_inited_locked();
	g_watch_va_count = 0;
	pthread_mutex_unlock(&g_log_lock);
}

bool mali_emu_watch_va_add(uint64_t gpu_va)
{
	if (gpu_va == 0ULL)
		return false;
	pthread_mutex_lock(&g_log_lock);
	ensure_inited_locked();
	for (size_t i = 0; i < g_watch_va_count; i++) {
		if (g_watch_vas[i] == gpu_va) {
			pthread_mutex_unlock(&g_log_lock);
			return true;
		}
	}
	if (g_watch_va_count >= MAX_WATCH_VAS) {
		pthread_mutex_unlock(&g_log_lock);
		return false;
	}
	g_watch_vas[g_watch_va_count++] = gpu_va;
	pthread_mutex_unlock(&g_log_lock);
	return true;
}

size_t mali_emu_watch_va_count(void)
{
	if (!g_log_inited) {
		pthread_mutex_lock(&g_log_lock);
		ensure_inited_locked();
		pthread_mutex_unlock(&g_log_lock);
	}
	return __atomic_load_n(&g_watch_va_count, __ATOMIC_ACQUIRE);
}

bool mali_emu_watch_va_match(uint64_t gpu_va)
{
	if (!g_log_inited) {
		pthread_mutex_lock(&g_log_lock);
		ensure_inited_locked();
		pthread_mutex_unlock(&g_log_lock);
	}
	if (__atomic_load_n(&g_watch_va_count, __ATOMIC_ACQUIRE) == 0U)
		return false;
	pthread_mutex_lock(&g_log_lock);
	bool hit = false;
	for (size_t i = 0; i < g_watch_va_count; i++) {
		if (g_watch_vas[i] == gpu_va) {
			hit = true;
			break;
		}
	}
	pthread_mutex_unlock(&g_log_lock);
	return hit;
}

void mali_emu_watch_va_log(enum mali_emu_log_cat cat,
			   const char *op,
			   uint64_t gpu_va,
			   const char *detail_fmt, ...)
{
	char detail[512];
	detail[0] = '\0';
	if (detail_fmt && detail_fmt[0]) {
		va_list ap;
		va_start(ap, detail_fmt);
		vsnprintf(detail, sizeof(detail), detail_fmt, ap);
		va_end(ap);
	}

	pthread_mutex_lock(&g_log_lock);
	ensure_inited_locked();
	FILE *fp = g_log_fp ? g_log_fp : stderr;
	fprintf(fp, "[t%ld][WVA][%-7s] ", current_tid(), cat_str(cat));
	write_indent_locked(fp, tl_indent_depth);
	fprintf(fp, "WATCH_VA va=0x%llx op=%s%s%s\n",
		(unsigned long long)gpu_va,
		op ? op : "UNKNOWN",
		detail[0] ? " " : "",
		detail);
	fflush(fp);
	pthread_mutex_unlock(&g_log_lock);

	if ((mali_emu_log_get_backtrace_mask() & (uint32_t)cat) != 0U)
		mali_emu_log_backtrace(cat, op ? op : "watch_va", false);
}

const char *mali_emu_drm_ioctl_name(unsigned int nr)
{
	switch (nr) {
	case 0x00: return "DRM_IOCTL_VERSION";
	case 0x09: return "DRM_IOCTL_GEM_CLOSE";
	case 0x0C: return "DRM_IOCTL_GET_CAP";
	case 0x2D: return "DRM_IOCTL_PRIME_HANDLE_TO_FD";
	case 0x2E: return "DRM_IOCTL_PRIME_FD_TO_HANDLE";
	case 0x40: return "DRM_IOCTL_PANTHOR_DEV_QUERY";
	case 0x41: return "DRM_IOCTL_PANTHOR_VM_CREATE";
	case 0x42: return "DRM_IOCTL_PANTHOR_VM_DESTROY";
	case 0x43: return "DRM_IOCTL_PANTHOR_VM_BIND";
	case 0x44: return "DRM_IOCTL_PANTHOR_VM_GET_STATE";
	case 0x45: return "DRM_IOCTL_PANTHOR_BO_CREATE";
	case 0x46: return "DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET";
	case 0x47: return "DRM_IOCTL_PANTHOR_GROUP_CREATE";
	case 0x48: return "DRM_IOCTL_PANTHOR_GROUP_DESTROY";
	case 0x49: return "DRM_IOCTL_PANTHOR_GROUP_SUBMIT";
	case 0x4A: return "DRM_IOCTL_PANTHOR_GROUP_GET_STATE";
	case 0x4B: return "DRM_IOCTL_PANTHOR_TILER_HEAP_CREATE";
	case 0x4C: return "DRM_IOCTL_PANTHOR_TILER_HEAP_DESTROY";
	case 0x4D: return "DRM_IOCTL_PANTHOR_BO_SET_LABEL";
	case 0x4E: return "DRM_IOCTL_PANTHOR_SET_USER_MMIO_OFFSET";
	case 0x4F: return "DRM_IOCTL_PANTHOR_BO_SYNC";
	case 0x50: return "DRM_IOCTL_PANTHOR_BO_QUERY_INFO";
	case 0xBF: return "DRM_IOCTL_SYNCOBJ_CREATE";
	case 0xC0: return "DRM_IOCTL_SYNCOBJ_DESTROY";
	case 0xC1: return "DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD";
	case 0xC2: return "DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE";
	case 0xC3: return "DRM_IOCTL_SYNCOBJ_WAIT";
	case 0xC4: return "DRM_IOCTL_SYNCOBJ_RESET";
	case 0xC5: return "DRM_IOCTL_SYNCOBJ_SIGNAL";
	case 0xCA: return "DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT";
	case 0xCB: return "DRM_IOCTL_SYNCOBJ_QUERY";
	case 0xCC: return "DRM_IOCTL_SYNCOBJ_TRANSFER";
	case 0xCD: return "DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL";
	case 0xCF: return "DRM_IOCTL_SYNCOBJ_EVENTFD";
	default:   return "DRM_IOCTL_UNKNOWN";
	}
}

const char *mali_emu_kbase_ioctl_name(unsigned int nr)
{
	switch (nr) {
	case 0:  return "KBASE_IOCTL_VERSION_CHECK_RESERVED";
	case 1:  return "KBASE_IOCTL_SET_FLAGS";
	case 3:  return "KBASE_IOCTL_GET_GPUPROPS";
	case 5:  return "KBASE_IOCTL_MEM_ALLOC";
	case 6:  return "KBASE_IOCTL_MEM_QUERY";
	case 7:  return "KBASE_IOCTL_MEM_FREE";
	case 12: return "KBASE_IOCTL_DISJOINT_QUERY";
	case 13: return "KBASE_IOCTL_GET_DDK_VERSION";
	case 14: return "KBASE_IOCTL_MEM_JIT_INIT";
	case 15: return "KBASE_IOCTL_MEM_SYNC";
	case 16: return "KBASE_IOCTL_MEM_FIND_CPU_OFFSET";
	case 17: return "KBASE_IOCTL_GET_CONTEXT_ID";
	case 20: return "KBASE_IOCTL_MEM_COMMIT";
	case 21: return "KBASE_IOCTL_MEM_ALIAS";
	case 22: return "KBASE_IOCTL_MEM_IMPORT";
	case 23: return "KBASE_IOCTL_MEM_FLAGS_CHANGE";
	case 24: return "KBASE_IOCTL_STREAM_CREATE";
	case 18: return "KBASE_IOCTL_TLSTREAM_ACQUIRE";
	case 19: return "KBASE_IOCTL_TLSTREAM_FLUSH";
	case 25: return "KBASE_IOCTL_FENCE_VALIDATE";
	case 27: return "KBASE_IOCTL_MEM_PROFILE_ADD";
	case 29: return "KBASE_IOCTL_STICKY_RESOURCE_MAP";
	case 30: return "KBASE_IOCTL_STICKY_RESOURCE_UNMAP";
	case 31: return "KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET";
	case 36: return "KBASE_IOCTL_CS_QUEUE_REGISTER";
	case 37: return "KBASE_IOCTL_CS_QUEUE_KICK";
	case 38: return "KBASE_IOCTL_MEM_EXEC_INIT";
	case 39: return "KBASE_IOCTL_CS_QUEUE_BIND";
	case 40: return "KBASE_IOCTL_CS_QUEUE_REGISTER_EX";
	case 41: return "KBASE_IOCTL_CS_QUEUE_TERMINATE";
	case 42: return "KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6";
	case 43: return "KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE";
	case 44: return "KBASE_IOCTL_CS_EVENT_SIGNAL";
	case 45: return "KBASE_IOCTL_KCPU_QUEUE_CREATE";
	case 46: return "KBASE_IOCTL_KCPU_QUEUE_DELETE";
	case 47: return "KBASE_IOCTL_KCPU_QUEUE_ENQUEUE";
	case 48: return "KBASE_IOCTL_CS_TILER_HEAP_INIT";
	case 49: return "KBASE_IOCTL_CS_TILER_HEAP_TERM";
	case 50: return "KBASE_IOCTL_GET_CPU_GPU_TIMEINFO";
	case 51: return "KBASE_IOCTL_CS_GET_GLB_IFACE";
	case 52: return "KBASE_IOCTL_VERSION_CHECK";
	case 53: return "KBASE_IOCTL_CS_CPU_QUEUE_DUMP";
	case 54: return "KBASE_IOCTL_CONTEXT_PRIORITY_CHECK";
	case 56: return "KBASE_IOCTL_KINSTR_PRFCNT_ENUM_INFO";
	case 57: return "KBASE_IOCTL_KINSTR_PRFCNT_SETUP";
	case 58: return "KBASE_IOCTL_CS_QUEUE_GROUP_CREATE";
	case 59: return "KBASE_IOCTL_MEM_ALLOC_EX";
	case 55: return "KBASE_IOCTL_SET_LIMITED_CORE_COUNT";
	case 61: return "KBASE_IOCTL_QUEUE_GROUP_CLEAR_FAULTS";
	case 62: return "KBASE_IOCTL_CS_TILER_HEAP_SIZE";
	case 63: return "KBASE_IOCTL_CS_QUEUE_GROUP_CREATE";
	case 60: return "KBASE_IOCTL_READ_USER_PAGE";
	default: return "KBASE_IOCTL_UNKNOWN";
	}
}
