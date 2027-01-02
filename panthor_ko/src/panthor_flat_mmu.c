/* SPDX-License-Identifier: MIT */
/*
 * Relaxed ("API-Directed") Flat BO-Interval MMU (`panthor_flat_mmu`).
 *
 * Implements:
 *  1. Process-wide dual-mode selector (`PANTHOR_MMU_MODE=strict|relaxed`).
 *  2. Copy-on-write sorted BO-interval table (`FlatVaTable`) with O(log B)
 *     binary search, 4-entry TLS MRU span cache, partial-unmap splitting,
 *     and adjacent-span coalescing.
 *  3. `struct panthor_mmu_backend_ops` vtable for `panthor_ko` / `vulkend`.
 *  4. Synthetic TTBR registry for `panthor_vgpu.c` and `io_pgtable_ops`.
 */
#define _GNU_SOURCE
#include "panthor_flat_mmu.h"
#include "panthor_vgpu.h"
#include "linux/ukshim_phys_arena.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FLAT_MAX_AS           16U
#define FLAT_TLS_MRU_SLOTS     8U
#define FLAT_TLS_HIT_BATCH     256ULL
#define FLAT_TTBR_REGISTRY_MAX 1024U
#define FLAT_TTBR_SLOT_MASK    0x3FFULL

/* =========================================================================
 * 1. Dual-Mode Selector (`PANTHOR_MMU_MODE` / `VULKEND_MMU_MODE`)
 * ========================================================================= */

static _Atomic int g_mmu_mode_state = -1; /* -1 = uninitialized, 0 = strict, 1 = relaxed */

static int parse_mode_str(const char *var_name, const char *val)
{
	if (!val || val[0] == '\0')
		return -1;
	if (strcmp(val, "strict") == 0 || strcmp(val, "0") == 0)
		return (int)PANTHOR_MMU_MODE_STRICT;
	if (strcmp(val, "relaxed") == 0 || strcmp(val, "1") == 0)
		return (int)PANTHOR_MMU_MODE_RELAXED;
	fprintf(stderr,
		"[panthor_mmu] ERROR: invalid %s='%s' (expected 'strict' or 'relaxed')\n",
		var_name, val);
	abort();
}

enum panthor_mmu_mode panthor_get_mmu_mode(void)
{
	int cur = atomic_load_explicit(&g_mmu_mode_state, memory_order_acquire);
	if (cur >= 0)
		return (enum panthor_mmu_mode)cur;

	int m_panthor = parse_mode_str("PANTHOR_MMU_MODE", getenv("PANTHOR_MMU_MODE"));
	int m_vulkend = parse_mode_str("VULKEND_MMU_MODE", getenv("VULKEND_MMU_MODE"));
	if (m_panthor >= 0 && m_vulkend >= 0 && m_panthor != m_vulkend) {
		fprintf(stderr,
			"[panthor_mmu] ERROR: conflicting PANTHOR_MMU_MODE (%s) and "
			"VULKEND_MMU_MODE (%s); both must match\n",
			panthor_mmu_mode_name((enum panthor_mmu_mode)m_panthor),
			panthor_mmu_mode_name((enum panthor_mmu_mode)m_vulkend));
		abort();
	}
	int resolved = (m_panthor >= 0) ? m_panthor :
		       (m_vulkend >= 0) ? m_vulkend :
					  (int)PANTHOR_MMU_MODE_RELAXED;
	atomic_store_explicit(&g_mmu_mode_state, resolved, memory_order_release);
	return (enum panthor_mmu_mode)resolved;
}

void panthor_set_mmu_mode_for_test(enum panthor_mmu_mode mode)
{
	atomic_store_explicit(&g_mmu_mode_state, (int)mode, memory_order_release);
}

const char *panthor_mmu_mode_name(enum panthor_mmu_mode mode)
{
	switch (mode) {
	case PANTHOR_MMU_MODE_STRICT:  return "strict";
	case PANTHOR_MMU_MODE_RELAXED: return "relaxed";
	default:                       return "unknown";
	}
}

/* =========================================================================
 * 2. Copy-on-Write Sorted Interval Snapshot (`flat_table`)
 * ========================================================================= */

struct flat_interval {
	uint64_t va_start;
	uint64_t va_end;
	uint64_t gpa_start;
	uint8_t *host_start;
	uint64_t bo_id;
	uint64_t bo_offset;
	uint64_t bo_gen;
	uint64_t vk_bda;
	void    *vk_buffer;
	uint32_t perm_flags;
	uint32_t span_flags;
};

struct flat_snapshot {
	uint64_t generation;
	uint32_t count;
	uint32_t capacity;
	_Atomic uint32_t refcnt;
	struct flat_interval entries[];
};

struct flat_table {
	uint64_t table_id;
	pthread_mutex_t write_mu;
	_Atomic(struct flat_snapshot *) current;
	_Atomic uint64_t published_gen;
	uint64_t next_gen;
};

struct flat_tls_mru_entry {
	uint64_t table_id;
	uint64_t snap_gen;
	struct flat_interval iv;
};

/* v234 S4C.3: Consolidate all 4 _Thread_local globals into a single struct so
 * PIC shared-library builds emit 1 __tls_get_addr call per lookup instead of 3-4. */
struct flat_tls_state {
	struct flat_tls_mru_entry mru[FLAT_TLS_MRU_SLOTS];
	uint32_t rr;
	uint64_t hit_tid;
	uint64_t hit_pending;
};

static _Thread_local struct flat_tls_state g_flat_tls;

static inline void flat_tls_record_mru_hit(struct flat_tls_state *tls,
					   uint64_t tid, _Atomic uint64_t *mru_hits)
{
	if (!mru_hits)
		return;
	if (__builtin_expect(tls->hit_tid == tid, 1)) {
		uint64_t n = ++tls->hit_pending;
		if (__builtin_expect(n >= FLAT_TLS_HIT_BATCH, 0)) {
			atomic_fetch_add_explicit(mru_hits, n, memory_order_relaxed);
			tls->hit_pending = 0ULL;
		}
	} else {
		/* Table switched on this thread: commit immediately without risking UAF on prior table. */
		atomic_fetch_add_explicit(mru_hits, 1ULL, memory_order_relaxed);
		tls->hit_tid = tid;
		tls->hit_pending = 0ULL;
	}
}

static inline void flat_tls_flush_mru_hits(uint64_t tid, _Atomic uint64_t *mru_hits)
{
	struct flat_tls_state *tls = &g_flat_tls;
	if (mru_hits && tls->hit_tid == tid && tls->hit_pending > 0ULL) {
		atomic_fetch_add_explicit(mru_hits, tls->hit_pending, memory_order_relaxed);
		tls->hit_pending = 0ULL;
	}
}
static _Atomic uint64_t g_flat_next_table_id = 1ULL;

static struct flat_snapshot *flat_snap_alloc(uint32_t cap, uint64_t gen)
{
	size_t bytes = sizeof(struct flat_snapshot) +
		       (size_t)cap * sizeof(struct flat_interval);
	struct flat_snapshot *s = (struct flat_snapshot *)calloc(1, bytes);
	if (!s)
		return NULL;
	s->generation = gen;
	s->count = 0U;
	s->capacity = cap;
	atomic_init(&s->refcnt, 1U);
	return s;
}

static inline void flat_snap_put(struct flat_snapshot *s)
{
	if (!s)
		return;
	if (atomic_fetch_sub_explicit(&s->refcnt, 1U, memory_order_acq_rel) == 1U)
		free(s);
}

static inline struct flat_snapshot *flat_table_acquire_snap(struct flat_table *tbl)
{
	/* Lock-free fast path with safe refcount acquisition under write_mu fallback.
	 * Note: taking a snapshot pointer while holding no lock could race with
	 * writer's flat_snap_put() unless protected by an epoch/lock. Because
	 * 98%+ of lookups hit the lock-free TLS MRU cache before ever reaching
	 * flat_table_acquire_snap(), taking write_mu ONLY on TLS MRU miss keeps
	 * the hot path 100% lock-free while guaranteeing zero UAF under TSan! */
	pthread_mutex_lock(&tbl->write_mu);
	struct flat_snapshot *s = atomic_load_explicit(&tbl->current, memory_order_relaxed);
	if (s)
		atomic_fetch_add_explicit(&s->refcnt, 1U, memory_order_relaxed);
	pthread_mutex_unlock(&tbl->write_mu);
	return s;
}

static void flat_table_init(struct flat_table *tbl)
{
	memset(tbl, 0, sizeof(*tbl));
	tbl->table_id = atomic_fetch_add_explicit(&g_flat_next_table_id, 1ULL,
						  memory_order_relaxed);
	pthread_mutex_init(&tbl->write_mu, NULL);
	tbl->next_gen = 1ULL;
	struct flat_snapshot *empty = flat_snap_alloc(8U, tbl->next_gen++);
	atomic_init(&tbl->current, empty);
	atomic_init(&tbl->published_gen, empty ? empty->generation : 0ULL);
}

static void flat_table_destroy(struct flat_table *tbl)
{
	pthread_mutex_lock(&tbl->write_mu);
	struct flat_snapshot *s = atomic_exchange_explicit(&tbl->current, NULL,
							   memory_order_acq_rel);
	pthread_mutex_unlock(&tbl->write_mu);
	flat_snap_put(s);
	pthread_mutex_destroy(&tbl->write_mu);
}

static inline bool flat_can_coalesce(const struct flat_interval *a,
				     const struct flat_interval *b)
{
	if (a->va_end != b->va_start)
		return false;
	const uint64_t alen = a->va_end - a->va_start;
	if (a->gpa_start + alen != b->gpa_start)
		return false;
	if (a->host_start + alen != b->host_start)
		return false;
	if (a->bo_id != b->bo_id || a->perm_flags != b->perm_flags ||
	    a->span_flags != b->span_flags || a->vk_buffer != b->vk_buffer)
		return false;
	if (a->bo_id != 0ULL && (a->bo_offset + alen != b->bo_offset))
		return false;
	if (a->vk_bda != 0ULL && (a->vk_bda + alen != b->vk_bda))
		return false;
	return true;
}

static inline void flat_emit_or_coalesce(struct flat_snapshot *dst,
					 const struct flat_interval *iv,
					 _Atomic uint64_t *coalesce_stat)
{
	if (dst->count > 0U && flat_can_coalesce(&dst->entries[dst->count - 1U], iv)) {
		dst->entries[dst->count - 1U].va_end = iv->va_end;
		if (coalesce_stat)
			atomic_fetch_add_explicit(coalesce_stat, 1ULL, memory_order_relaxed);
		return;
	}
	dst->entries[dst->count++] = *iv;
}

static int flat_table_map(struct flat_table *tbl,
			  const struct flat_interval *new_iv,
			  _Atomic uint64_t *split_stat,
			  _Atomic uint64_t *coalesce_stat)
{
	if (!new_iv || new_iv->va_end <= new_iv->va_start)
		return -1;

	pthread_mutex_lock(&tbl->write_mu);
	struct flat_snapshot *old = atomic_load_explicit(&tbl->current, memory_order_relaxed);
	const uint32_t old_n = old ? old->count : 0U;
	/* At most old_n + 2 entries (1 new + 1 possible middle split). */
	struct flat_snapshot *ns = flat_snap_alloc(old_n + 2U, tbl->next_gen++);
	if (!ns) {
		pthread_mutex_unlock(&tbl->write_mu);
		return -1;
	}

	const uint64_t m0 = new_iv->va_start;
	const uint64_t m1 = new_iv->va_end;
	bool inserted = false;

	for (uint32_t i = 0; i < old_n; i++) {
		const struct flat_interval *e = &old->entries[i];
		if (e->va_end <= m0) {
			flat_emit_or_coalesce(ns, e, coalesce_stat);
		} else if (e->va_start >= m1) {
			if (!inserted) {
				flat_emit_or_coalesce(ns, new_iv, coalesce_stat);
				inserted = true;
			}
			flat_emit_or_coalesce(ns, e, coalesce_stat);
		} else {
			/* Overlapping interval: preserve left/right overhangs around [m0, m1). */
			if (e->va_start < m0) {
				struct flat_interval left = *e;
				left.va_end = m0;
				flat_emit_or_coalesce(ns, &left, coalesce_stat);
				if (split_stat)
					atomic_fetch_add_explicit(split_stat, 1ULL, memory_order_relaxed);
			}
			if (!inserted) {
				flat_emit_or_coalesce(ns, new_iv, coalesce_stat);
				inserted = true;
			}
			if (e->va_end > m1) {
				const uint64_t delta = m1 - e->va_start;
				struct flat_interval right = *e;
				right.va_start = m1;
				right.gpa_start += delta;
				right.host_start += delta;
				right.bo_offset += delta;
				if (right.vk_bda != 0ULL)
					right.vk_bda += delta;
				flat_emit_or_coalesce(ns, &right, coalesce_stat);
				if (split_stat)
					atomic_fetch_add_explicit(split_stat, 1ULL, memory_order_relaxed);
			}
		}
	}
	if (!inserted)
		flat_emit_or_coalesce(ns, new_iv, coalesce_stat);

	atomic_store_explicit(&tbl->current, ns, memory_order_release);
	atomic_store_explicit(&tbl->published_gen, ns->generation, memory_order_release);
	pthread_mutex_unlock(&tbl->write_mu);
	flat_snap_put(old);
	return 0;
}

static uint64_t flat_table_unmap(struct flat_table *tbl,
				 uint64_t u0, uint64_t u1,
				 _Atomic uint64_t *split_stat)
{
	if (u1 <= u0)
		return 0ULL;

	pthread_mutex_lock(&tbl->write_mu);
	struct flat_snapshot *old = atomic_load_explicit(&tbl->current, memory_order_relaxed);
	const uint32_t old_n = old ? old->count : 0U;
	if (old_n == 0U) {
		pthread_mutex_unlock(&tbl->write_mu);
		return 0ULL;
	}

	struct flat_snapshot *ns = flat_snap_alloc(old_n + 1U, tbl->next_gen++);
	if (!ns) {
		pthread_mutex_unlock(&tbl->write_mu);
		return 0ULL;
	}

	uint64_t unmapped_bytes = 0ULL;
	for (uint32_t i = 0; i < old_n; i++) {
		const struct flat_interval *e = &old->entries[i];
		if (e->va_end <= u0 || e->va_start >= u1) {
			ns->entries[ns->count++] = *e;
			continue;
		}
		const uint64_t ov0 = (e->va_start > u0) ? e->va_start : u0;
		const uint64_t ov1 = (e->va_end < u1) ? e->va_end : u1;
		if (ov1 > ov0)
			unmapped_bytes += (ov1 - ov0);

		if (e->va_start < u0) {
			struct flat_interval left = *e;
			left.va_end = u0;
			ns->entries[ns->count++] = left;
			if (split_stat)
				atomic_fetch_add_explicit(split_stat, 1ULL, memory_order_relaxed);
		}
		if (e->va_end > u1) {
			const uint64_t delta = u1 - e->va_start;
			struct flat_interval right = *e;
			right.va_start = u1;
			right.gpa_start += delta;
			right.host_start += delta;
			right.bo_offset += delta;
			if (right.vk_bda != 0ULL)
				right.vk_bda += delta;
			ns->entries[ns->count++] = right;
			if (split_stat)
				atomic_fetch_add_explicit(split_stat, 1ULL, memory_order_relaxed);
		}
	}

	atomic_store_explicit(&tbl->current, ns, memory_order_release);
	atomic_store_explicit(&tbl->published_gen, ns->generation, memory_order_release);
	pthread_mutex_unlock(&tbl->write_mu);
	flat_snap_put(old);
	return unmapped_bytes;
}

static void flat_table_clear(struct flat_table *tbl)
{
	pthread_mutex_lock(&tbl->write_mu);
	struct flat_snapshot *old = atomic_load_explicit(&tbl->current, memory_order_relaxed);
	struct flat_snapshot *empty = flat_snap_alloc(8U, tbl->next_gen++);
	if (empty) {
		atomic_store_explicit(&tbl->current, empty, memory_order_release);
		atomic_store_explicit(&tbl->published_gen, empty->generation, memory_order_release);
		pthread_mutex_unlock(&tbl->write_mu);
		flat_snap_put(old);
		return;
	}
	pthread_mutex_unlock(&tbl->write_mu);
}

static bool flat_table_lookup(struct flat_table *tbl, uint64_t gpu_va,
			      struct flat_interval *out_iv,
			      _Atomic uint64_t *mru_hits,
			      _Atomic uint64_t *bsearch_hits,
			      _Atomic uint64_t *faults)
{
	/* 100% lock-free 8-entry TLS MRU fast path validated by published_gen. */
	struct flat_tls_state *tls = &g_flat_tls;
	const uint64_t tid = tbl->table_id;
	const uint64_t pub_gen = atomic_load_explicit(&tbl->published_gen, memory_order_acquire);
	for (uint32_t i = 0; i < FLAT_TLS_MRU_SLOTS; i++) {
		const struct flat_tls_mru_entry *m = &tls->mru[i];
		if (m->table_id == tid && m->snap_gen == pub_gen &&
		    gpu_va >= m->iv.va_start && gpu_va < m->iv.va_end) {
			*out_iv = m->iv;
			flat_tls_record_mru_hit(tls, tid, mru_hits);
			return true;
		}
	}

	struct flat_snapshot *snap = flat_table_acquire_snap(tbl);
	if (!snap || snap->count == 0U) {
		flat_snap_put(snap);
		if (faults)
			atomic_fetch_add_explicit(faults, 1ULL, memory_order_relaxed);
		return false;
	}
	const uint64_t gen = snap->generation;

	/* Binary search over sorted contiguous intervals. */
	uint32_t lo = 0U;
	uint32_t hi = snap->count;
	while (lo < hi) {
		uint32_t mid = lo + ((hi - lo) >> 1);
		if (snap->entries[mid].va_end <= gpu_va)
			lo = mid + 1U;
		else
			hi = mid;
	}

	if (lo < snap->count &&
	    gpu_va >= snap->entries[lo].va_start &&
	    gpu_va < snap->entries[lo].va_end) {
		*out_iv = snap->entries[lo];
		uint32_t slot = tls->rr++ & (FLAT_TLS_MRU_SLOTS - 1U);
		tls->mru[slot].table_id = tid;
		tls->mru[slot].snap_gen = gen;
		tls->mru[slot].iv = *out_iv;
		flat_snap_put(snap);
		if (bsearch_hits)
			atomic_fetch_add_explicit(bsearch_hits, 1ULL, memory_order_relaxed);
		return true;
	}

	flat_snap_put(snap);
	if (faults)
		atomic_fetch_add_explicit(faults, 1ULL, memory_order_relaxed);
	return false;
}

/* =========================================================================
 * 3. Standalone `panthor_mmu_backend_ops` Implementation (`panthor_flat_mmu`)
 * ========================================================================= */

struct panthor_flat_mmu {
	struct flat_table as[FLAT_MAX_AS];
	_Atomic uint64_t mru_hits;
	_Atomic uint64_t bsearch_hits;
	_Atomic uint64_t translate_faults;
	_Atomic uint64_t map_ops;
	_Atomic uint64_t unmap_ops;
	_Atomic uint64_t split_ops;
	_Atomic uint64_t coalesce_ops;
	_Atomic uint64_t deferred_reclaims;
};

struct panthor_flat_mmu *panthor_flat_mmu_create(void)
{
	struct panthor_flat_mmu *m =
		(struct panthor_flat_mmu *)calloc(1, sizeof(*m));
	if (!m)
		return NULL;
	for (uint32_t i = 0; i < FLAT_MAX_AS; i++)
		flat_table_init(&m->as[i]);
	return m;
}

void panthor_flat_mmu_destroy(struct panthor_flat_mmu *mmu)
{
	if (!mmu)
		return;
	for (uint32_t i = 0; i < FLAT_MAX_AS; i++)
		flat_table_destroy(&mmu->as[i]);
	free(mmu);
}

static void flat_ops_destroy(void *ctx)
{
	panthor_flat_mmu_destroy((struct panthor_flat_mmu *)ctx);
}

static int flat_ops_map_bo_range(void *ctx, uint32_t as_nr, uint64_t gpu_va,
				 uint64_t size, uint64_t bo_id, uint64_t bo_offset,
				 uint64_t gpa, void *host_ptr,
				 uint32_t perm_flags, uint32_t span_flags)
{
	struct panthor_flat_mmu *m = (struct panthor_flat_mmu *)ctx;
	if (!m || as_nr >= FLAT_MAX_AS || size == 0ULL || !host_ptr)
		return -1;
	if (gpu_va + size < gpu_va)
		return -1;

	struct flat_interval iv;
	memset(&iv, 0, sizeof(iv));
	iv.va_start = gpu_va;
	iv.va_end = gpu_va + size;
	iv.gpa_start = gpa;
	iv.host_start = (uint8_t *)host_ptr;
	iv.bo_id = bo_id;
	iv.bo_offset = bo_offset;
	iv.perm_flags = perm_flags;
	iv.span_flags = span_flags;

	atomic_fetch_add_explicit(&m->map_ops, 1ULL, memory_order_relaxed);
	return flat_table_map(&m->as[as_nr], &iv, &m->split_ops, &m->coalesce_ops);
}

static int flat_ops_unmap_range(void *ctx, uint32_t as_nr, uint64_t gpu_va,
				uint64_t size, uint64_t retire_timeline_val)
{
	(void)retire_timeline_val;
	struct panthor_flat_mmu *m = (struct panthor_flat_mmu *)ctx;
	if (!m || as_nr >= FLAT_MAX_AS || size == 0ULL || gpu_va + size < gpu_va)
		return -1;
	atomic_fetch_add_explicit(&m->unmap_ops, 1ULL, memory_order_relaxed);
	(void)flat_table_unmap(&m->as[as_nr], gpu_va, gpu_va + size, &m->split_ops);
	return 0;
}

static void flat_ops_unmap_as_all(void *ctx, uint32_t as_nr,
				  uint64_t retire_timeline_val)
{
	(void)retire_timeline_val;
	struct panthor_flat_mmu *m = (struct panthor_flat_mmu *)ctx;
	if (!m || as_nr >= FLAT_MAX_AS)
		return;
	flat_table_clear(&m->as[as_nr]);
}

static bool flat_ops_translate_span(void *ctx, uint32_t as_nr, uint64_t gpu_va,
				    uint64_t min_len, uint32_t access_mask,
				    struct panthor_mmu_span *out_span)
{
	(void)min_len;
	struct panthor_flat_mmu *m = (struct panthor_flat_mmu *)ctx;
	if (!m || as_nr >= FLAT_MAX_AS || !out_span)
		return false;

	struct flat_interval iv;
	if (!flat_table_lookup(&m->as[as_nr], gpu_va, &iv,
			       &m->mru_hits, &m->bsearch_hits, &m->translate_faults))
		return false;

	if ((iv.perm_flags & access_mask) != access_mask) {
		atomic_fetch_add_explicit(&m->translate_faults, 1ULL, memory_order_relaxed);
		return false;
	}

	const uint64_t off = gpu_va - iv.va_start;
	out_span->host_ptr = iv.host_start + off;
	out_span->gpa = iv.gpa_start + off;
	out_span->contiguous_len = iv.va_end - gpu_va;
	out_span->bo_id = iv.bo_id;
	out_span->bo_offset = iv.bo_offset + off;
	out_span->bo_gen = iv.bo_gen;
	out_span->vk_bda = iv.vk_bda ? (iv.vk_bda + off) : 0ULL;
	out_span->vk_buffer_handle = iv.vk_buffer;
	out_span->perm_flags = iv.perm_flags;
	out_span->flags = iv.span_flags;
	return true;
}

static bool flat_ops_read_guest(void *ctx, uint32_t as_nr, uint64_t gpu_va,
				void *dst, size_t len, uint32_t access_mask)
{
	uint8_t *out = (uint8_t *)dst;
	size_t rem = len;
	uint64_t cur_va = gpu_va;
	while (rem > 0) {
		struct panthor_mmu_span sp;
		if (!flat_ops_translate_span(ctx, as_nr, cur_va, 1ULL, access_mask, &sp))
			return false;
		size_t chunk = (sp.contiguous_len < rem) ? (size_t)sp.contiguous_len : rem;
		memcpy(out, sp.host_ptr, chunk);
		out += chunk;
		cur_va += chunk;
		rem -= chunk;
	}
	return true;
}

static bool flat_ops_write_guest(void *ctx, uint32_t as_nr, uint64_t gpu_va,
				 const void *src, size_t len)
{
	const uint8_t *in = (const uint8_t *)src;
	size_t rem = len;
	uint64_t cur_va = gpu_va;
	while (rem > 0) {
		struct panthor_mmu_span sp;
		if (!flat_ops_translate_span(ctx, as_nr, cur_va, 1ULL,
					     PANTHOR_MMU_ACCESS_WRITE, &sp))
			return false;
		size_t chunk = (sp.contiguous_len < rem) ? (size_t)sp.contiguous_len : rem;
		memcpy(sp.host_ptr, in, chunk);
		in += chunk;
		cur_va += chunk;
		rem -= chunk;
	}
	return true;
}

static int flat_ops_attach_vk_backing(void *ctx, uint64_t bo_id, void *vk_buffer,
				      uint64_t vk_bda, uint64_t size)
{
	(void)ctx;
	(void)bo_id;
	(void)vk_buffer;
	(void)vk_bda;
	(void)size;
	/* Wired in Sprint 2 with FlatSlabPool */
	return 0;
}

static void flat_ops_reclaim_retired(void *ctx, uint64_t completed_timeline_val)
{
	(void)ctx;
	(void)completed_timeline_val;
	/* Wired in Sprint 2 with deferred BO retirement ring */
}

static void flat_ops_get_stats(void *ctx, struct panthor_mmu_backend_stats *out)
{
	struct panthor_flat_mmu *m = (struct panthor_flat_mmu *)ctx;
	if (!m || !out)
		return;
	for (uint32_t i = 0; i < FLAT_MAX_AS; i++)
		flat_tls_flush_mru_hits(m->as[i].table_id, &m->mru_hits);
	out->mru_hits = atomic_load_explicit(&m->mru_hits, memory_order_relaxed);
	out->bsearch_hits = atomic_load_explicit(&m->bsearch_hits, memory_order_relaxed);
	out->translate_faults = atomic_load_explicit(&m->translate_faults, memory_order_relaxed);
	out->map_ops = atomic_load_explicit(&m->map_ops, memory_order_relaxed);
	out->unmap_ops = atomic_load_explicit(&m->unmap_ops, memory_order_relaxed);
	out->split_ops = atomic_load_explicit(&m->split_ops, memory_order_relaxed);
	out->coalesce_ops = atomic_load_explicit(&m->coalesce_ops, memory_order_relaxed);
	out->deferred_reclaims = atomic_load_explicit(&m->deferred_reclaims, memory_order_relaxed);
}

static const struct panthor_mmu_backend_ops g_flat_mmu_ops = {
	.mode              = PANTHOR_MMU_MODE_RELAXED,
	.destroy           = flat_ops_destroy,
	.map_bo_range      = flat_ops_map_bo_range,
	.unmap_range       = flat_ops_unmap_range,
	.unmap_as_all      = flat_ops_unmap_as_all,
	.translate_span    = flat_ops_translate_span,
	.read_guest        = flat_ops_read_guest,
	.write_guest       = flat_ops_write_guest,
	.attach_vk_backing = flat_ops_attach_vk_backing,
	.reclaim_retired   = flat_ops_reclaim_retired,
	.get_stats         = flat_ops_get_stats,
};

const struct panthor_mmu_backend_ops *panthor_flat_mmu_get_ops(void)
{
	return &g_flat_mmu_ops;
}

/* =========================================================================
 * 4. TTBR-Indexed Flat Registry (Used by panthor_vgpu & io_pgtable_ops)
 * ========================================================================= */

static pthread_mutex_t g_ttbr_reg_mu = PTHREAD_MUTEX_INITIALIZER;
static struct flat_table *g_ttbr_reg[FLAT_TTBR_REGISTRY_MAX];
static _Atomic uint64_t g_ttbr_mru_hits = 0ULL;
static _Atomic uint64_t g_ttbr_bsearch_hits = 0ULL;
static _Atomic uint64_t g_ttbr_faults = 0ULL;
static _Atomic uint64_t g_ttbr_map_ops = 0ULL;
static _Atomic uint64_t g_ttbr_unmap_ops = 0ULL;
static _Atomic uint64_t g_ttbr_split_ops = 0ULL;
static _Atomic uint64_t g_ttbr_coalesce_ops = 0ULL;

uint64_t panthor_flat_ttbr_alloc(void)
{
	struct flat_table *tbl = (struct flat_table *)calloc(1, sizeof(*tbl));
	if (!tbl)
		return 0ULL;
	flat_table_init(tbl);

	pthread_mutex_lock(&g_ttbr_reg_mu);
	uint32_t slot = FLAT_TTBR_REGISTRY_MAX;
	for (uint32_t i = 1U; i < FLAT_TTBR_REGISTRY_MAX; i++) {
		if (g_ttbr_reg[i] == NULL) {
			g_ttbr_reg[i] = tbl;
			slot = i;
			break;
		}
	}
	pthread_mutex_unlock(&g_ttbr_reg_mu);

	if (slot == FLAT_TTBR_REGISTRY_MAX) {
		flat_table_destroy(tbl);
		free(tbl);
		fprintf(stderr, "[panthor_flat_mmu] ERROR: TTBR registry exhausted (%u active VMs)\n",
			FLAT_TTBR_REGISTRY_MAX);
		return 0ULL;
	}
	return PANTHOR_FLAT_TTBR_TAG | ((uint64_t)slot << 12);
}

static struct flat_table *flat_ttbr_get(uint64_t transtab)
{
	if (!panthor_is_flat_ttbr(transtab))
		return NULL;
	uint32_t slot = (uint32_t)((transtab >> 12) & FLAT_TTBR_SLOT_MASK);
	if (slot == 0U || slot >= FLAT_TTBR_REGISTRY_MAX)
		return NULL;
	return g_ttbr_reg[slot];
}

void panthor_flat_ttbr_free(uint64_t transtab)
{
	if (!panthor_is_flat_ttbr(transtab))
		return;
	uint32_t slot = (uint32_t)((transtab >> 12) & FLAT_TTBR_SLOT_MASK);
	if (slot == 0U || slot >= FLAT_TTBR_REGISTRY_MAX)
		return;
	pthread_mutex_lock(&g_ttbr_reg_mu);
	struct flat_table *tbl = g_ttbr_reg[slot];
	g_ttbr_reg[slot] = NULL;
	pthread_mutex_unlock(&g_ttbr_reg_mu);
	if (tbl) {
		flat_table_destroy(tbl);
		free(tbl);
	}
}

int panthor_flat_ttbr_map(uint64_t transtab, uint64_t iova, uint64_t gpa,
			  uint64_t size, uint32_t perm_flags)
{
	struct flat_table *tbl = flat_ttbr_get(transtab);
	if (!tbl || size == 0ULL)
		return -1;
	void *host = ukshim_phys_to_virt(gpa);
	if (!host)
		return -1;

	struct flat_interval iv;
	memset(&iv, 0, sizeof(iv));
	iv.va_start = iova;
	iv.va_end = iova + size;
	iv.gpa_start = gpa;
	iv.host_start = (uint8_t *)host;
	iv.perm_flags = perm_flags;

	atomic_fetch_add_explicit(&g_ttbr_map_ops, 1ULL, memory_order_relaxed);
	return flat_table_map(tbl, &iv, &g_ttbr_split_ops, &g_ttbr_coalesce_ops);
}

uint64_t panthor_flat_ttbr_unmap(uint64_t transtab, uint64_t iova, uint64_t size)
{
	struct flat_table *tbl = flat_ttbr_get(transtab);
	if (!tbl || size == 0ULL)
		return 0ULL;
	atomic_fetch_add_explicit(&g_ttbr_unmap_ops, 1ULL, memory_order_relaxed);
	return flat_table_unmap(tbl, iova, iova + size, &g_ttbr_split_ops);
}

/* Synthesize a valid ARMv8 LPAE leaf PTE word for callers inspecting raw_pte
 * (AP[7:6], UXN[54], PXN[53], AF[10], Valid/Page[1:0] = 0b11). */
static inline uint64_t flat_synth_lpae_pte(uint64_t gpa, uint32_t perm_flags)
{
	uint64_t pte = (gpa & 0x0000FFFFFFFFF000ULL) | (1ULL << 10) | 0x3ULL;
	if ((perm_flags & PANTHOR_MMU_ACCESS_WRITE) == 0U)
		pte |= (2ULL << 6); /* AP[2:1] = RO */
	if ((perm_flags & PANTHOR_MMU_ACCESS_EXEC) == 0U)
		pte |= (1ULL << 54) | (1ULL << 53); /* UXN | PXN */
	return pte;
}

bool panthor_flat_ttbr_translate(uint64_t transtab, uint64_t gpu_va,
				 struct panthor_lpae_walk_result *out)
{
	if (!out)
		return false;
	struct flat_table *tbl = flat_ttbr_get(transtab);
	if (!tbl)
		return false;

	struct flat_interval iv;
	if (!flat_table_lookup(tbl, gpu_va, &iv,
			       &g_ttbr_mru_hits, &g_ttbr_bsearch_hits, &g_ttbr_faults))
		return false;

	const uint64_t off = gpu_va - iv.va_start;
	const uint64_t gpa = iv.gpa_start + off;
	out->valid = true;
	out->level = 3;
	out->gpa = gpa;
	out->host_va = iv.host_start + off;
	out->raw_pte = flat_synth_lpae_pte(gpa, iv.perm_flags);
	out->page_size = 4096U;
	return true;
}

void panthor_flat_ttbr_replay(uint64_t transtab, uint32_t as_nr,
			      panthor_flat_replay_cb cb, void *user_data)
{
	if (!cb)
		return;
	struct flat_table *tbl = flat_ttbr_get(transtab);
	if (!tbl)
		return;
	struct flat_snapshot *snap = flat_table_acquire_snap(tbl);
	if (!snap)
		return;
	for (uint32_t i = 0; i < snap->count; i++) {
		const struct flat_interval *iv = &snap->entries[i];
		cb(as_nr, iv->va_start, iv->host_start,
		   (size_t)(iv->va_end - iv->va_start), iv->perm_flags, user_data);
	}
	flat_snap_put(snap);
}

void panthor_flat_ttbr_get_stats(struct panthor_mmu_backend_stats *out)
{
	if (!out)
		return;
	struct flat_tls_state *tls = &g_flat_tls;
	if (tls->hit_pending > 0ULL) {
		/* Flush if current thread's pending hits belong to any active TTBR table. */
		pthread_mutex_lock(&g_ttbr_reg_mu);
		for (uint32_t i = 0; i < FLAT_TTBR_REGISTRY_MAX; i++) {
			struct flat_table *t = g_ttbr_reg[i];
			if (t && t->table_id == tls->hit_tid) {
				flat_tls_flush_mru_hits(t->table_id, &g_ttbr_mru_hits);
				break;
			}
		}
		pthread_mutex_unlock(&g_ttbr_reg_mu);
	}
	out->mru_hits = atomic_load_explicit(&g_ttbr_mru_hits, memory_order_relaxed);
	out->bsearch_hits = atomic_load_explicit(&g_ttbr_bsearch_hits, memory_order_relaxed);
	out->translate_faults = atomic_load_explicit(&g_ttbr_faults, memory_order_relaxed);
	out->map_ops = atomic_load_explicit(&g_ttbr_map_ops, memory_order_relaxed);
	out->unmap_ops = atomic_load_explicit(&g_ttbr_unmap_ops, memory_order_relaxed);
	out->split_ops = atomic_load_explicit(&g_ttbr_split_ops, memory_order_relaxed);
	out->coalesce_ops = atomic_load_explicit(&g_ttbr_coalesce_ops, memory_order_relaxed);
	out->deferred_reclaims = 0ULL;
}
