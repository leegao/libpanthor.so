#ifndef _KBASE_SHIM_LINUX_SEQ_FILE_H_
#define _KBASE_SHIM_LINUX_SEQ_FILE_H_
#include <mali_kbase.h>
#ifndef SEQ_START_TOKEN
#define SEQ_START_TOKEN ((void *)1)
#endif
struct seq_file {
	void *private;
	char *buf;
	size_t size;
	size_t count;
};
struct seq_operations {
	void *(*start)(struct seq_file *m, loff_t *pos);
	void (*stop)(struct seq_file *m, void *v);
	void *(*next)(struct seq_file *m, void *v, loff_t *pos);
	int (*show)(struct seq_file *m, void *v);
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
static inline int seq_write(struct seq_file *m, const void *data, size_t len)
{
	if (!m || !data)
		return -EINVAL;
	if (!m->buf || m->count + len > m->size)
		return -1;
	memcpy(m->buf + m->count, data, len);
	m->count += len;
	return 0;
}
static inline int seq_open(struct file *file, const struct seq_operations *op)
{
	(void)op;
	if (!file)
		return -EINVAL;
	struct seq_file *m = (struct seq_file *)calloc(1, sizeof(*m));
	if (!m)
		return -ENOMEM;
	file->private_data = m;
	return 0;
}
static inline int seq_release(struct inode *inode, struct file *file)
{
	(void)inode;
	if (file && file->private_data) {
		free(file->private_data);
		file->private_data = NULL;
	}
	return 0;
}
static inline ssize_t seq_read(struct file *file, char __user *buf, size_t size, loff_t *ppos)
{
	(void)file; (void)buf; (void)size; (void)ppos;
	return 0;
}
static inline loff_t seq_lseek(struct file *file, loff_t offset, int whence)
{
	(void)file; (void)offset; (void)whence;
	return 0;
}
#endif
