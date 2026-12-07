/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_SEQLOCK_H
#define _UKSHIM_LINUX_SEQLOCK_H

#include "linux/ukshim_base.h"

typedef struct seqcount {
	unsigned int sequence;
} seqcount_t;

typedef struct seqcount_ww_mutex {
	seqcount_t seqcount;
} seqcount_ww_mutex_t;

#define seqcount_init(s) do { (s)->sequence = 0; } while (0)
#define seqcount_ww_mutex_init(s, lock) do { (void)(lock); (s)->seqcount.sequence = 0; } while (0)

static inline unsigned int __ukshim_seq_read_begin(const seqcount_t *s)
{
	unsigned int seq;
	for (;;) {
		seq = __atomic_load_n(&s->sequence, __ATOMIC_ACQUIRE);
		if (!(seq & 1U))
			return seq;
	}
}

static inline bool __ukshim_seq_read_retry(const seqcount_t *s, unsigned int start)
{
	__atomic_thread_fence(__ATOMIC_ACQUIRE);
	return __atomic_load_n(&s->sequence, __ATOMIC_RELAXED) != start;
}

static inline void __ukshim_seq_write_begin(seqcount_t *s)
{
	__atomic_store_n(&s->sequence, s->sequence + 1U, __ATOMIC_RELAXED);
	__atomic_thread_fence(__ATOMIC_RELEASE);
}

static inline void __ukshim_seq_write_end(seqcount_t *s)
{
	__atomic_store_n(&s->sequence, s->sequence + 1U, __ATOMIC_RELEASE);
}

#define read_seqcount_begin(s) __ukshim_seq_read_begin(&(s)->seqcount)
#define read_seqcount_retry(s, start) __ukshim_seq_read_retry(&(s)->seqcount, (start))
#define write_seqcount_begin(s) __ukshim_seq_write_begin(&(s)->seqcount)
#define write_seqcount_end(s) __ukshim_seq_write_end(&(s)->seqcount)
#define raw_read_seqcount(s) __atomic_load_n(&(s)->seqcount.sequence, __ATOMIC_RELAXED)
#define raw_write_seqcount_begin(s) __ukshim_seq_write_begin(&(s)->seqcount)
#define raw_write_seqcount_end(s) __ukshim_seq_write_end(&(s)->seqcount)
#define write_seqcount_invalidate(s) do { __atomic_add_fetch(&(s)->seqcount.sequence, 2U, __ATOMIC_RELEASE); } while (0)

#endif /* _UKSHIM_LINUX_SEQLOCK_H */
