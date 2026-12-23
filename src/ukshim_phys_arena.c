/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "linux/ukshim_phys_arena.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/*
 * Two-tier Guest-Physical Arena:
 *  1. A contiguous 256 MiB anonymous reservation for fast O(1) page-table and
 *     kernel page allocations (`gpa = UKSHIM_GPA_BASE + (va - arena_base)`).
 *  2. An external mapping table for memfd-backed GEM BOs whose host VA lives
 *     outside the slab arena, assigned non-overlapping GPAs above the slab.
 */
#define SLAB_ARENA_BYTES (1024ULL * 1024ULL * 1024ULL)
#define SLAB_ARENA_PAGES (SLAB_ARENA_BYTES >> UKSHIM_PAGE_SHIFT)
#define MAX_EXT_REGIONS  4096

struct ext_region {
	bool in_use;
	uint64_t gpa;
	uint8_t *host_va;
	size_t size;
};

static pthread_mutex_t g_arena_lock = PTHREAD_MUTEX_INITIALIZER;
static uint8_t *g_slab_base = NULL;
static int g_slab_fd = -1;
#define SLAB_BITMAP_WORDS (SLAB_ARENA_PAGES / 64)
static uint64_t g_slab_bitmap[SLAB_BITMAP_WORDS];
/* v145 P4.5b: Tracks pages ever allocated since arena creation; virgin pages
 * from Linux memfd_create/MAP_ANONYMOUS are guaranteed zero and skip memset. */
static uint64_t g_slab_ever_used[SLAB_BITMAP_WORDS];
static size_t g_next_free_word = 0;
static uint64_t g_next_ext_gpa = UKSHIM_GPA_BASE + SLAB_ARENA_BYTES;
static struct ext_region g_ext_regions[MAX_EXT_REGIONS];

static inline bool bitmap_test(size_t bit)
{
	return (g_slab_bitmap[bit >> 6] & (1ULL << (bit & 63))) != 0;
}

static inline void bitmap_set(size_t bit)
{
	g_slab_bitmap[bit >> 6] |= (1ULL << (bit & 63));
}

static inline void bitmap_clear(size_t bit)
{
	g_slab_bitmap[bit >> 6] &= ~(1ULL << (bit & 63));
}

static inline void bitmap_set_range(size_t start, size_t count)
{
	size_t i = start;
	size_t end = start + count;
	while (i < end && (i & 63) != 0) {
		bitmap_set(i++);
	}
	while (i + 64 <= end) {
		g_slab_bitmap[i >> 6] = ~0ULL;
		i += 64;
	}
	while (i < end) {
		bitmap_set(i++);
	}
}

static inline void bitmap_clear_range(size_t start, size_t count)
{
	size_t i = start;
	size_t end = start + count;
	while (i < end && (i & 63) != 0) {
		bitmap_clear(i++);
	}
	while (i + 64 <= end) {
		g_slab_bitmap[i >> 6] = 0ULL;
		i += 64;
	}
	while (i < end) {
		bitmap_clear(i++);
	}
}

static void ensure_init_locked(void)
{
	if (g_slab_base)
		return;
	int mfd = memfd_create("ukshim_phys_arena", MFD_CLOEXEC | MFD_ALLOW_SEALING);
	if (mfd < 0)
		mfd = memfd_create("ukshim_phys_arena", MFD_CLOEXEC);
	if (mfd >= 0 && ftruncate(mfd, (off_t)SLAB_ARENA_BYTES) == 0) {
		/* Seal against shrink: udmabuf_create on current kernels rejects
		 * unsealed memfds with EINVAL (it pins the exported pages), which
		 * would break PRIME_HANDLE_TO_FD export of slab-backed BOs to
		 * headed compositors. The slab size is fixed here and never
		 * truncated down afterwards, so F_SEAL_SHRINK is safe. */
		(void)fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK);
		void *p = mmap(NULL, SLAB_ARENA_BYTES, PROT_READ | PROT_WRITE,
			       MAP_SHARED, mfd, 0);
		if (p != MAP_FAILED) {
			g_slab_fd = mfd;
			g_slab_base = (uint8_t *)p;
			return;
		}
		close(mfd);
	} else if (mfd >= 0) {
		close(mfd);
	}
	void *p = mmap(NULL, SLAB_ARENA_BYTES, PROT_READ | PROT_WRITE,
		       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (p != MAP_FAILED)
		g_slab_base = (uint8_t *)p;
}

void ukshim_phys_arena_init(void)
{
	pthread_mutex_lock(&g_arena_lock);
	ensure_init_locked();
	pthread_mutex_unlock(&g_arena_lock);
}

void ukshim_phys_arena_reset(void)
{
	pthread_mutex_lock(&g_arena_lock);
	memset(g_slab_bitmap, 0, sizeof(g_slab_bitmap));
	g_next_free_word = 0;
	memset(g_ext_regions, 0, sizeof(g_ext_regions));
	g_next_ext_gpa = UKSHIM_GPA_BASE + SLAB_ARENA_BYTES;
	pthread_mutex_unlock(&g_arena_lock);
}

void *ukshim_phys_alloc_pages(size_t nr_pages, uint64_t *out_gpa)
{
	if (nr_pages == 0)
		return NULL;

	pthread_mutex_lock(&g_arena_lock);
	ensure_init_locked();
	if (!g_slab_base) {
		pthread_mutex_unlock(&g_arena_lock);
		return NULL;
	}

	/* Align power-of-two LPAE block allocations (up to 2 MiB) to their natural boundary. */
	size_t align = 1;
	if (nr_pages > 1 && nr_pages <= 512 && (nr_pages & (nr_pages - 1)) == 0)
		align = nr_pages;

	size_t found = SLAB_ARENA_PAGES;
	if (nr_pages == 1) {
		size_t start_w = g_next_free_word < SLAB_BITMAP_WORDS ? g_next_free_word : 0;
		for (size_t step = 0; step < SLAB_BITMAP_WORDS; step++) {
			size_t w = start_w + step;
			if (w >= SLAB_BITMAP_WORDS)
				w -= SLAB_BITMAP_WORDS;
			uint64_t inv = ~g_slab_bitmap[w];
			if (inv == 0ULL)
				continue;
			unsigned bit = (unsigned)__builtin_ctzll(inv);
			g_slab_bitmap[w] |= (1ULL << bit);
			g_next_free_word = (g_slab_bitmap[w] == ~0ULL) ? ((w + 1) % SLAB_BITMAP_WORDS) : w;
			found = (w << 6) | bit;
			break;
		}
	} else {
		size_t start_page = (g_next_free_word << 6);
		if (align > 1)
			start_page = (start_page + align - 1) & ~(align - 1);
		for (int pass = 0; pass < 2 && found == SLAB_ARENA_PAGES; pass++) {
			size_t lo = (pass == 0) ? start_page : 0;
			size_t hi = (pass == 0) ? SLAB_ARENA_PAGES : start_page;
			for (size_t i = lo; i + nr_pages <= hi; ) {
				/* Fast word-skip when the current 64-page word is completely full. */
				if (g_slab_bitmap[i >> 6] == ~0ULL) {
					size_t next = ((i >> 6) + 1) << 6;
					if (align > 1)
						next = (next + align - 1) & ~(align - 1);
					i = next;
					continue;
				}
				bool ok = true;
				size_t j = 0;
				while (j < nr_pages) {
					size_t cur = i + j;
					if ((cur & 63) == 0 && (nr_pages - j) >= 64) {
						if (g_slab_bitmap[cur >> 6] != 0ULL) {
							ok = false;
							break;
						}
						j += 64;
					} else {
						if (bitmap_test(cur)) {
							ok = false;
							break;
						}
						j++;
					}
				}
				if (ok) {
					bitmap_set_range(i, nr_pages);
					g_next_free_word = ((i + nr_pages) >> 6) % SLAB_BITMAP_WORDS;
					found = i;
					break;
				}
				i += align;
			}
		}
	}

	if (found == SLAB_ARENA_PAGES) {
		pthread_mutex_unlock(&g_arena_lock);
		return NULL;
	}

	uint64_t offset = (uint64_t)found << UKSHIM_PAGE_SHIFT;
	uint8_t *va = g_slab_base + offset;
	if (out_gpa)
		*out_gpa = UKSHIM_GPA_BASE + offset;

	/* v146 P4.8: Collect only the specific contiguous dirty sub-runs where
	 * g_slab_ever_used was non-zero, while marking [found, found + nr_pages) used.
	 * Virgin pages in a fresh memfd/mmap are guaranteed zero by the OS kernel;
	 * zeroing only previously-used sub-runs avoids faulting untouched virgin pages
	 * when a multi-MiB BO overlaps even a single recycled page. */
	struct dirty_run {
		size_t rel_page;
		size_t count;
	};
	struct dirty_run runs[64];
	size_t nruns = 0;
	bool overflow = false;
	size_t min_dirty = nr_pages;
	size_t max_dirty = 0;
	{
		size_t i = found;
		size_t end = found + nr_pages;
		size_t run_start = 0;
		bool in_run = false;
		while (i < end) {
			if ((i & 63) == 0 && i + 64 <= end) {
				uint64_t prev = g_slab_ever_used[i >> 6];
				g_slab_ever_used[i >> 6] = ~0ULL;
				if (prev == 0ULL) {
					if (in_run) {
						size_t rel = run_start - found;
						size_t cnt = i - run_start;
						if (rel < min_dirty) min_dirty = rel;
						if (rel + cnt > max_dirty) max_dirty = rel + cnt;
						if (nruns < 64) {
							runs[nruns].rel_page = rel;
							runs[nruns].count = cnt;
							nruns++;
						} else {
							overflow = true;
						}
						in_run = false;
					}
					i += 64;
					continue;
				}
				if (prev == ~0ULL) {
					if (!in_run) {
						run_start = i;
						in_run = true;
					}
					i += 64;
					continue;
				}
				/* Mixed 64-page word: scan bit-by-bit so untouched pages stay unfaulted. */
				for (size_t b = 0; b < 64; b++) {
					bool dirty = (prev & (1ULL << b)) != 0ULL;
					if (dirty && !in_run) {
						run_start = i + b;
						in_run = true;
					} else if (!dirty && in_run) {
						size_t rel = run_start - found;
						size_t cnt = (i + b) - run_start;
						if (rel < min_dirty) min_dirty = rel;
						if (rel + cnt > max_dirty) max_dirty = rel + cnt;
						if (nruns < 64) {
							runs[nruns].rel_page = rel;
							runs[nruns].count = cnt;
							nruns++;
						} else {
							overflow = true;
						}
						in_run = false;
					}
				}
				i += 64;
			} else {
				uint64_t mask = 1ULL << (i & 63);
				bool dirty = (g_slab_ever_used[i >> 6] & mask) != 0ULL;
				g_slab_ever_used[i >> 6] |= mask;
				if (dirty && !in_run) {
					run_start = i;
					in_run = true;
				} else if (!dirty && in_run) {
					size_t rel = run_start - found;
					size_t cnt = i - run_start;
					if (rel < min_dirty) min_dirty = rel;
					if (rel + cnt > max_dirty) max_dirty = rel + cnt;
					if (nruns < 64) {
						runs[nruns].rel_page = rel;
						runs[nruns].count = cnt;
						nruns++;
					} else {
						overflow = true;
					}
					in_run = false;
				}
				i++;
			}
		}
		if (in_run) {
			size_t rel = run_start - found;
			size_t cnt = end - run_start;
			if (rel < min_dirty) min_dirty = rel;
			if (rel + cnt > max_dirty) max_dirty = rel + cnt;
			if (nruns < 64) {
				runs[nruns].rel_page = rel;
				runs[nruns].count = cnt;
				nruns++;
			} else {
				overflow = true;
			}
		}
	}

	/* Phase 6E: Zero recycled pages outside g_arena_lock so multi-MiB BO
	 * allocations never stall other threads waiting on the arena mutex. */
	pthread_mutex_unlock(&g_arena_lock);
	if (overflow) {
		memset(va + (min_dirty << UKSHIM_PAGE_SHIFT), 0,
		       (max_dirty - min_dirty) << UKSHIM_PAGE_SHIFT);
	} else {
		for (size_t r = 0; r < nruns; r++) {
			memset(va + (runs[r].rel_page << UKSHIM_PAGE_SHIFT), 0,
			       runs[r].count << UKSHIM_PAGE_SHIFT);
		}
	}
	return va;
}

void ukshim_phys_free_pages(void *host_va, size_t nr_pages)
{
	if (!host_va || nr_pages == 0)
		return;

	pthread_mutex_lock(&g_arena_lock);
	if (g_slab_base) {
		uintptr_t addr = (uintptr_t)host_va;
		uintptr_t base = (uintptr_t)g_slab_base;
		if (addr >= base && addr < base + SLAB_ARENA_BYTES) {
			size_t first = (addr - base) >> UKSHIM_PAGE_SHIFT;
			size_t cnt = nr_pages;
			if (first + cnt > SLAB_ARENA_PAGES)
				cnt = SLAB_ARENA_PAGES - first;
			bitmap_clear_range(first, cnt);
			if ((first >> 6) < g_next_free_word)
				g_next_free_word = first >> 6;
		}
	}
	pthread_mutex_unlock(&g_arena_lock);
}

uint64_t ukshim_phys_register_external(void *host_va, size_t size)
{
	if (!host_va || size == 0)
		return 0;

	size_t aligned_sz = (size + UKSHIM_PAGE_SIZE - 1) & UKSHIM_PAGE_MASK;

	pthread_mutex_lock(&g_arena_lock);
	for (size_t i = 0; i < MAX_EXT_REGIONS; i++) {
		if (!g_ext_regions[i].in_use) {
			uint64_t gpa = g_next_ext_gpa;
			g_next_ext_gpa += aligned_sz;
			g_ext_regions[i].in_use = true;
			g_ext_regions[i].gpa = gpa;
			g_ext_regions[i].host_va = (uint8_t *)host_va;
			g_ext_regions[i].size = aligned_sz;
			pthread_mutex_unlock(&g_arena_lock);
			return gpa;
		}
	}
	pthread_mutex_unlock(&g_arena_lock);
	return 0;
}

void ukshim_phys_unregister_external(uint64_t gpa, size_t size)
{
	(void)size;
	pthread_mutex_lock(&g_arena_lock);
	for (size_t i = 0; i < MAX_EXT_REGIONS; i++) {
		if (g_ext_regions[i].in_use && g_ext_regions[i].gpa == gpa) {
			g_ext_regions[i].in_use = false;
			break;
		}
	}
	pthread_mutex_unlock(&g_arena_lock);
}

uint64_t ukshim_virt_to_phys(const void *host_va)
{
	if (!host_va)
		return 0;

	uintptr_t addr = (uintptr_t)host_va;

	pthread_mutex_lock(&g_arena_lock);
	if (g_slab_base) {
		uintptr_t base = (uintptr_t)g_slab_base;
		if (addr >= base && addr < base + SLAB_ARENA_BYTES) {
			uint64_t gpa = UKSHIM_GPA_BASE + (uint64_t)(addr - base);
			pthread_mutex_unlock(&g_arena_lock);
			return gpa;
		}
	}
	for (size_t i = 0; i < MAX_EXT_REGIONS; i++) {
		if (!g_ext_regions[i].in_use)
			continue;
		uintptr_t rbase = (uintptr_t)g_ext_regions[i].host_va;
		if (addr >= rbase && addr < rbase + g_ext_regions[i].size) {
			uint64_t gpa = g_ext_regions[i].gpa + (uint64_t)(addr - rbase);
			pthread_mutex_unlock(&g_arena_lock);
			return gpa;
		}
	}
	pthread_mutex_unlock(&g_arena_lock);
	return 0;
}

void *ukshim_phys_to_virt(uint64_t gpa)
{
	if (gpa < UKSHIM_GPA_BASE)
		return NULL;

	uint8_t *slab = __atomic_load_n(&g_slab_base, __ATOMIC_ACQUIRE);
	if (slab && gpa < UKSHIM_GPA_BASE + SLAB_ARENA_BYTES)
		return slab + (gpa - UKSHIM_GPA_BASE);

	pthread_mutex_lock(&g_arena_lock);
	for (size_t i = 0; i < MAX_EXT_REGIONS; i++) {
		if (!g_ext_regions[i].in_use)
			continue;
		if (gpa >= g_ext_regions[i].gpa &&
		    gpa < g_ext_regions[i].gpa + g_ext_regions[i].size) {
			void *va = g_ext_regions[i].host_va +
				   (gpa - g_ext_regions[i].gpa);
			pthread_mutex_unlock(&g_arena_lock);
			return va;
		}
	}
	pthread_mutex_unlock(&g_arena_lock);
	return NULL;
}

int ukshim_phys_arena_get_slab_fd(uint64_t gpa, off_t *out_offset)
{
	if (g_slab_fd < 0 || gpa < UKSHIM_GPA_BASE ||
	    gpa >= UKSHIM_GPA_BASE + SLAB_ARENA_BYTES)
		return -1;
	if (out_offset)
		*out_offset = (off_t)(gpa - UKSHIM_GPA_BASE);
	return g_slab_fd;
}

bool ukshim_phys_is_in_slab(const void *host_va)
{
	if (!host_va)
		return false;
	uintptr_t addr = (uintptr_t)host_va;
	pthread_mutex_lock(&g_arena_lock);
	bool in_slab = (g_slab_base != NULL &&
			addr >= (uintptr_t)g_slab_base &&
			addr < (uintptr_t)g_slab_base + SLAB_ARENA_BYTES);
	pthread_mutex_unlock(&g_arena_lock);
	return in_slab;
}

bool ukshim_phys_arena_get_slab(ukshim_phys_slab_info_t *out_info)
{
	if (!out_info)
		return false;
	pthread_mutex_lock(&g_arena_lock);
	ensure_init_locked();
	if (!g_slab_base) {
		pthread_mutex_unlock(&g_arena_lock);
		return false;
	}
	out_info->host_base = g_slab_base;
	out_info->phys_base = UKSHIM_GPA_BASE;
	out_info->size_bytes = SLAB_ARENA_BYTES;
	out_info->memfd = g_slab_fd;
	pthread_mutex_unlock(&g_arena_lock);
	return true;
}
