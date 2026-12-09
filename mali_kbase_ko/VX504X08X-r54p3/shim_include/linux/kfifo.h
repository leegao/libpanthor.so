#ifndef _KBASE_SHIM_LINUX_KFIFO_H_
#define _KBASE_SHIM_LINUX_KFIFO_H_

#include <mali_kbase.h>

#define DECLARE_KFIFO_PTR(name, type) struct kfifo name
struct kfifo {
	unsigned char *buf;
	unsigned int size;
	unsigned int in;
	unsigned int out;
};

static inline int kfifo_alloc(struct kfifo *fifo, unsigned int size, gfp_t gfp)
{
	(void)gfp;
	if (!fifo || size == 0)
		return -EINVAL;
	fifo->buf = (unsigned char *)calloc(1, size);
	if (!fifo->buf)
		return -ENOMEM;
	fifo->size = size;
	fifo->in = 0;
	fifo->out = 0;
	return 0;
}

static inline void kfifo_free(struct kfifo *fifo)
{
	if (fifo) {
		free(fifo->buf);
		fifo->buf = NULL;
		fifo->size = fifo->in = fifo->out = 0;
	}
}

static inline bool kfifo_is_empty(const struct kfifo *fifo)
{
	return !fifo || fifo->in == fifo->out;
}

static inline unsigned int kfifo_len(const struct kfifo *fifo)
{
	return fifo ? (fifo->in - fifo->out) : 0;
}

static inline unsigned int kfifo_avail(const struct kfifo *fifo)
{
	return fifo ? (fifo->size - (fifo->in - fifo->out)) : 0;
}

static inline unsigned int kfifo_in(struct kfifo *fifo, const void *from, unsigned int len)
{
	if (!fifo || !fifo->buf || !from)
		return 0;
	unsigned int avail = kfifo_avail(fifo);
	if (len > avail)
		len = avail;
	for (unsigned int i = 0; i < len; i++)
		fifo->buf[(fifo->in + i) % fifo->size] = ((const unsigned char *)from)[i];
	fifo->in += len;
	return len;
}

static inline unsigned int kfifo_out_peek(const struct kfifo *fifo, void *to, unsigned int len)
{
	if (!fifo || !fifo->buf || !to)
		return 0;
	unsigned int avail = kfifo_len(fifo);
	if (len > avail)
		len = avail;
	for (unsigned int i = 0; i < len; i++)
		((unsigned char *)to)[i] = fifo->buf[(fifo->out + i) % fifo->size];
	return len;
}

static inline unsigned int kfifo_out(struct kfifo *fifo, void *to, unsigned int len)
{
	unsigned int n = kfifo_out_peek(fifo, to, len);
	if (fifo)
		fifo->out += n;
	return n;
}

static inline void kfifo_skip(struct kfifo *fifo)
{
	if (fifo && fifo->out < fifo->in)
		fifo->out++;
}

static inline void kfifo_skip_count(struct kfifo *fifo, unsigned int count)
{
	if (!fifo)
		return;
	unsigned int avail = kfifo_len(fifo);
	if (count > avail)
		count = avail;
	fifo->out += count;
}

static inline bool kfifo_initialized(const struct kfifo *fifo)
{
	return fifo && fifo->buf != NULL;
}
#endif
