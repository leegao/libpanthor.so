#ifndef _KBASE_UKSHIM_CSF_UTIL_H_
#define _KBASE_UKSHIM_CSF_UTIL_H_

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>

struct kbasep_printer {
	char *buf;
	size_t cap;
	size_t len;
};

static inline void kbasep_print(struct kbasep_printer *kbpr, const char *fmt, ...)
{
	if (!kbpr || !kbpr->buf || kbpr->len >= kbpr->cap)
		return;
	va_list ap;
	va_start(ap, fmt);
	int n = vsnprintf(kbpr->buf + kbpr->len, kbpr->cap - kbpr->len, fmt, ap);
	va_end(ap);
	if (n > 0) {
		size_t avail = kbpr->cap - kbpr->len - 1U;
		kbpr->len += ((size_t)n < avail) ? (size_t)n : avail;
	}
}

#endif /* _KBASE_UKSHIM_CSF_UTIL_H_ */
