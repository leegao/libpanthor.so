#ifndef _KBASE_SHIM_LINUX_SEQ_FILE_H_
#define _KBASE_SHIM_LINUX_SEQ_FILE_H_
#include <mali_kbase.h>
struct seq_file {
	void *private;
	char *buf;
	size_t size;
	size_t count;
};
static inline void seq_puts(struct seq_file *m, const char *s)
{
	if (!m || !m->buf || !s || m->count >= m->size)
		return;
	size_t n = strlen(s);
	size_t avail = m->size - m->count - 1;
	if (n > avail)
		n = avail;
	memcpy(m->buf + m->count, s, n);
	m->count += n;
	m->buf[m->count] = '\0';
}
static inline void seq_vprintf(struct seq_file *m, const char *fmt, va_list args)
{
	if (!m || !m->buf || !fmt || m->count >= m->size)
		return;
	int n = vsnprintf(m->buf + m->count, m->size - m->count, fmt, args);
	if (n > 0) {
		size_t added = (size_t)n;
		if (m->count + added >= m->size)
			m->count = m->size - 1;
		else
			m->count += added;
	}
}
static inline void seq_printf(struct seq_file *m, const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	seq_vprintf(m, fmt, ap);
	va_end(ap);
}
#endif
