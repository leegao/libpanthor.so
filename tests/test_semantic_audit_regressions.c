#define _GNU_SOURCE
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <linux/xarray.h>
#include <linux/dma-fence.h>
#include <drm/drm_syncobj.h>
#include <drm/drm_file.h>

#include "lifted_csffw.h"
#include <linux/ukshim_phys_arena.h>

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		exit(1); \
	} \
} while (0)

/* M3.3 + Audit V3-03: CSF LOAD_MULTIPLE, STORE_MULTIPLE, LOGIC_OP32, and SYNC_WAIT resume */
struct mem_ctx {
	uint64_t base_va;
	uint8_t *buf;
	size_t size;
};

static void *test_va_xlate(uint64_t gpu_va, size_t bytes, void *user)
{
	struct mem_ctx *m = (struct mem_ctx *)user;
	if (gpu_va < m->base_va || gpu_va + bytes > m->base_va + m->size)
		return NULL;
	return m->buf + (gpu_va - m->base_va);
}

static uint64_t enc_move48(uint8_t dst, uint64_t imm48)
{
	return (1ULL << 56) | ((uint64_t)dst << 48) | (imm48 & 0xFFFFFFFFFFFFULL);
}

static uint64_t enc_move32(uint8_t dst, uint32_t imm32)
{
	return (2ULL << 56) | ((uint64_t)dst << 48) | (uint64_t)imm32;
}

static uint64_t enc_logic_op32(uint8_t dst, uint8_t s0, uint8_t s1, uint8_t mode)
{
	return (0x13ULL << 56) | ((uint64_t)dst << 48) | ((uint64_t)s0 << 40) |
	       ((uint64_t)s1 << 32) | (uint64_t)(mode & 0xfU);
}

static uint64_t enc_load_multiple(uint8_t base_reg, uint8_t addr_reg, uint16_t mask, int16_t off)
{
	return (0x14ULL << 56) | ((uint64_t)base_reg << 48) | ((uint64_t)addr_reg << 40) |
	       ((uint64_t)mask << 16) | (uint16_t)off;
}

static uint64_t enc_store_multiple(uint8_t base_reg, uint8_t addr_reg, uint16_t mask, int16_t off)
{
	return (0x15ULL << 56) | ((uint64_t)base_reg << 48) | ((uint64_t)addr_reg << 40) |
	       ((uint64_t)mask << 16) | (uint16_t)off;
}

static uint64_t enc_sync_add64(uint8_t addr_reg, uint8_t val_reg)
{
	return (0x33ULL << 56) | ((uint64_t)addr_reg << 40) | ((uint64_t)val_reg << 32) | 1ULL;
}

static uint64_t enc_sync_wait64_ge(uint8_t addr_reg, uint8_t val_reg)
{
	return (53ULL << 56) | ((uint64_t)addr_reg << 40) | ((uint64_t)val_reg << 32) | (5ULL << 28);
}

static void test_v3_03_and_m3_1_csf_regressions(void)
{
	uint8_t arena[8192];
	memset(arena, 0, sizeof(arena));
	struct mem_ctx m = { .base_va = 0x100000ULL, .buf = arena, .size = sizeof(arena) };

	/* Layout:
	 *  +0x000: ring A (consumer waiting on sync0 >= 1, then LOAD_MULTIPLE + LOGIC_OP32 + STORE_MULTIPLE + SYNC_ADD64 sync1)
	 *  +0x100: ring B (producer signaling sync0 += 1)
	 *  +0x200: indirect pointer table: [0] = 0x100300 (sync1 addr)
	 *  +0x280: sync0 (u64)
	 *  +0x300: sync1 (u64)
	 *  +0x380: scratch output (u32)
	 */
	uint64_t *ring_a = (uint64_t *)(arena + 0x000);
	uint64_t *ring_b = (uint64_t *)(arena + 0x100);
	uint64_t *ptr_tbl = (uint64_t *)(arena + 0x200);
	uint64_t *sync0 = (uint64_t *)(arena + 0x280);
	uint64_t *sync1 = (uint64_t *)(arena + 0x300);
	uint32_t *scratch = (uint32_t *)(arena + 0x380);
	ptr_tbl[0] = m.base_va + 0x300ULL;

	int na = 0;
	ring_a[na++] = enc_move48(0x10, m.base_va + 0x280ULL);
	ring_a[na++] = enc_move48(0x12, 1ULL);
	ring_a[na++] = enc_sync_wait64_ge(0x10, 0x12);
	/* V3-03: clobber r0x43 = 0xf8 just like panvk compute, then LOAD_MULTIPLE r0x42..r0x43 */
	ring_a[na++] = enc_move32(0x43, 0xf8U);
	ring_a[na++] = enc_move48(0x5a, m.base_va + 0x200ULL);
	ring_a[na++] = enc_load_multiple(0x42, 0x5a, 0x0003, 0);
	ring_a[na++] = enc_move48(0x44, 5ULL);
	ring_a[na++] = enc_sync_add64(0x42, 0x44);
	/* LOGIC_OP32 (AND = mode 0x1 per ARM Mali CSF ROP2): 0xF0 & 0x3C == 0x30, STORE_MULTIPLE to +0x380 */
	ring_a[na++] = enc_move32(0x20, 0xF0U);
	ring_a[na++] = enc_move32(0x21, 0x3CU);
	ring_a[na++] = enc_logic_op32(0x22, 0x20, 0x21, 0x1);
	ring_a[na++] = enc_move48(0x24, m.base_va + 0x380ULL);
	ring_a[na++] = enc_store_multiple(0x22, 0x24, 0x0001, 0);

	int nb = 0;
	ring_b[nb++] = enc_move48(0x10, m.base_va + 0x280ULL);
	ring_b[nb++] = enc_move48(0x12, 1ULL);
	ring_b[nb++] = enc_sync_add64(0x10, 0x12);

	struct csffw_emu_state emu_a, emu_b;
	csffw_emu_state_init(&emu_a);
	csffw_emu_state_init(&emu_b);
	csffw_emu_set_va_translator(&emu_a, test_va_xlate, &m);
	csffw_emu_set_va_translator(&emu_b, test_va_xlate, &m);

	/* Step 1: Consumer A blocks on SYNC_WAIT64 */
	csffw_emu_execute_ring(&emu_a, m.base_va + 0x000ULL, (size_t)na * 8U, 4096);
	CHECK(emu_a.csi_state == CSFFW_CSI_BLOCKED_SYNC_WAIT);
	CHECK(*sync1 == 0ULL);

	/* Step 2: Producer B signals sync0 */
	csffw_emu_execute_ring(&emu_b, m.base_va + 0x100ULL, (size_t)nb * 8U, 4096);
	CHECK(*sync0 == 1ULL);

	/* Step 3: Resume consumer A -> LOAD_MULTIPLE + SYNC_ADD64 + LOGIC_OP32 + STORE_MULTIPLE */
	csffw_emu_resume_ring(&emu_a, 0, 4096);
	CHECK(emu_a.csi_state != CSFFW_CSI_BLOCKED_SYNC_WAIT);
	CHECK(emu_a.stats.fault_ops == 0);
	CHECK(*sync1 == 5ULL);
	CHECK(*scratch == 0x30U);
}

/* Multi-threaded xarray stress test (Audit S-04 / M3.3) */
struct xa_worker_arg {
	struct xarray *xa;
	uint32_t tid;
};

static void *xa_worker(void *p)
{
	struct xa_worker_arg *a = (struct xa_worker_arg *)p;
	for (uint32_t i = 0; i < 64; i++) {
		u32 id = 0;
		void *val = (void *)(uintptr_t)((a->tid << 16) | (i + 1U));
		int rc = xa_alloc(a->xa, &id, val, XA_LIMIT(1, 4095), GFP_KERNEL);
		CHECK(rc == 0);
		CHECK(xa_load(a->xa, id) == val);
		void *erased = xa_erase(a->xa, id);
		CHECK(erased == val);
	}
	return NULL;
}

static void test_mt_xarray_stress(void)
{
	struct xarray xa;
	xa_init_flags(&xa, XA_FLAGS_ALLOC1);
	pthread_t th[4];
	struct xa_worker_arg args[4];
	for (uint32_t t = 0; t < 4; t++) {
		args[t].xa = &xa;
		args[t].tid = t + 1U;
		CHECK(pthread_create(&th[t], NULL, xa_worker, &args[t]) == 0);
	}
	for (uint32_t t = 0; t < 4; t++)
		pthread_join(th[t], NULL);
	xa_destroy(&xa);
}

/* Multi-threaded dma_fence & drm_syncobj stress test (Audit S-01..S-03, S-18 / M3.3) */
static const char *dummy_driver_name(struct dma_fence *f) { (void)f; return "audit_test"; }
static const char *dummy_timeline_name(struct dma_fence *f) { (void)f; return "audit_tl"; }
static const struct dma_fence_ops g_audit_fence_ops = {
	.get_driver_name = dummy_driver_name,
	.get_timeline_name = dummy_timeline_name,
};

struct sync_sig_arg {
	struct dma_fence *f;
};

static void *fence_signaler(void *p)
{
	struct sync_sig_arg *a = (struct sync_sig_arg *)p;
	struct timespec ts = { .tv_sec = 0, .tv_nsec = 2000000L }; /* 2 ms */
	nanosleep(&ts, NULL);
	dma_fence_signal(a->f);
	return NULL;
}

static void test_mt_fence_syncobj_stress(void)
{
	struct drm_file filp;
	memset(&filp, 0, sizeof(filp));
	xa_init_flags(&filp.syncobj_idr, XA_FLAGS_ALLOC1);

	for (int iter = 0; iter < 8; iter++) {
		struct drm_syncobj *so = NULL;
		u32 handle = 0;
		CHECK(drm_syncobj_create(&so, 0, NULL) == 0);
		CHECK(drm_syncobj_get_handle(&filp, so, &handle) == 0);

		struct dma_fence *f = (struct dma_fence *)calloc(1, sizeof(*f));
		CHECK(f != NULL);
		spinlock_t flock;
		spin_lock_init(&flock);
		dma_fence_init(f, &g_audit_fence_ops, &flock, 1, (u64)(iter + 1), 0);
		drm_syncobj_replace_fence(so, f);

		pthread_t th;
		struct sync_sig_arg arg = { .f = f };
		CHECK(pthread_create(&th, NULL, fence_signaler, &arg) == 0);

		u32 first = 99;
		/* Wait up to 2s in absolute CLOCK_MONOTONIC ns */
		struct timespec now;
		clock_gettime(CLOCK_MONOTONIC, &now);
		s64 deadline = (s64)now.tv_sec * 1000000000LL + (s64)now.tv_nsec + 2000000000LL;
		int rc = ukshim_syncobj_wait(&filp, &handle, NULL, 1, deadline, 0, &first);
		CHECK(rc == 0);
		CHECK(first == 0);

		pthread_join(th, NULL);
		drm_syncobj_put(so);
		CHECK(drm_syncobj_destroy_handle(&filp, handle) == 0);
		dma_fence_put(f);
	}
}

/* Audit S-16 / S-19: Physical arena alignment and round-trip virt<->phys */
static void test_phys_arena_regressions(void)
{
	uint64_t p1 = 0, p2 = 0;
	void *v1 = ukshim_phys_alloc_pages(1, &p1);
	void *v2 = ukshim_phys_alloc_pages(2, &p2);
	CHECK(v1 != NULL && v2 != NULL);
	CHECK((p1 & 4095ULL) == 0 && (p2 & 4095ULL) == 0);
	CHECK(ukshim_virt_to_phys(v1) == p1);
	CHECK(ukshim_phys_to_virt(p1) == v1);
	CHECK(ukshim_virt_to_phys((uint8_t *)v2 + 4096) == p2 + 4096ULL);
	ukshim_phys_free_pages(v1, 1);
	ukshim_phys_free_pages(v2, 2);
}

int main(void)
{
	test_v3_03_and_m3_1_csf_regressions();
	test_mt_xarray_stress();
	test_mt_fence_syncobj_stress();
	test_phys_arena_regressions();
	printf("PASS: test_semantic_audit_regressions (M3.1/V3-03 CSF, MT xarray/fence/syncobj, phys arena)\n");
	return 0;
}
