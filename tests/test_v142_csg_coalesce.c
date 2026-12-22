#include "lifted_csffw.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);      \
            abort();                                                                        \
        }                                                                                   \
    } while (0)

/* Minimal 64-bit Valhall CSF instruction: opcode in bits [63:56], RUN_COMPUTE = 0x04. */
static uint64_t make_run_compute_cmd(void) {
    return (0x04ULL << 56);
}

struct TestRing {
    uint64_t base_va;
    uint64_t cmds[4];
    int gpu_runs;
    int flushes;
};

static void *test_translate_va(uint64_t gpu_va, size_t size, void *user) {
    struct TestRing *r = (struct TestRing *)user;
    if (gpu_va < r->base_va || gpu_va + size > r->base_va + sizeof(r->cmds))
        return NULL;
    return ((uint8_t *)r->cmds) + (gpu_va - r->base_va);
}

static void test_gpu_run_hook(struct csffw_emu_state *st,
                              const MaliCsfGpuRunInfo *info,
                              void *user) {
    (void)st;
    (void)info;
    struct TestRing *r = (struct TestRing *)user;
    r->gpu_runs++;
}

static void test_flush_hook(struct csffw_emu_state *st, uint64_t sync_va, void *user) {
    (void)st;
    (void)sync_va;
    struct TestRing *r = (struct TestRing *)user;
    r->flushes++;
}

int main(void) {
    struct TestRing ring;
    memset(&ring, 0, sizeof(ring));
    ring.base_va = 0x100000ULL;
    ring.cmds[0] = make_run_compute_cmd();
    ring.cmds[1] = 0ULL;

    struct csffw_emu_state slot0, slot1;
    csffw_emu_state_init(&slot0);
    csffw_emu_state_init(&slot1);
    csffw_emu_set_va_translator(&slot0, test_translate_va, &ring);
    csffw_emu_set_va_translator(&slot1, test_translate_va, &ring);
    csffw_emu_set_gpu_run_hook(&slot0, test_gpu_run_hook, &ring);
    csffw_emu_set_gpu_run_hook(&slot1, test_gpu_run_hook, &ring);
    csffw_emu_set_flush_hook(&slot0, test_flush_hook, &ring);
    csffw_emu_set_flush_hook(&slot1, test_flush_hook, &ring);

    /* Mode 1: defer_ring_end_flush = false (legacy) -> 2 rings trigger 2 flushes. */
    slot0.defer_ring_end_flush = false;
    slot1.defer_ring_end_flush = false;
    csffw_emu_execute_ring(&slot0, ring.base_va, sizeof(uint64_t), 64U);
    csffw_emu_execute_ring(&slot1, ring.base_va, sizeof(uint64_t), 64U);
    CHECK(ring.gpu_runs == 2);
    CHECK(ring.flushes == 2);

    /* Mode 2: defer_ring_end_flush = true (P2.2) -> 2 rings trigger 0 flushes until csffw_emu_flush_deferred(). */
    ring.gpu_runs = 0;
    ring.flushes = 0;
    slot0.defer_ring_end_flush = true;
    slot1.defer_ring_end_flush = true;
    csffw_emu_execute_ring(&slot0, ring.base_va, sizeof(uint64_t), 64U);
    CHECK(ring.gpu_runs == 1);
    CHECK(ring.flushes == 0);
    csffw_emu_execute_ring(&slot1, ring.base_va, sizeof(uint64_t), 64U);
    CHECK(ring.gpu_runs == 2);
    CHECK(ring.flushes == 0);

    csffw_emu_flush_deferred(&slot1);
    CHECK(ring.flushes == 1);

    printf("PASS: test_v142_csg_coalesce (legacy_flushes=2 coalesced_flushes=1)\n");
    return 0;
}
