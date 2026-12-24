/* SPDX-License-Identifier: MIT */
/*
 * Checkpoint v162 regression test for P9.1c: panthor_emu_drain_csf_cpu().
 *
 * Verifies:
 *   - Empty pending drain set returns 0 immediately.
 *   - Relative-to-absolute CLOCK_MONOTONIC deadline conversion: submitting a
 *      blocked CSF job and calling panthor_emu_drain_csf_cpu(30ms) genuinely
 *      waits >= 20ms and returns -ETIME (instead of v161's instant ~5us timeout).
 *   - Multi-subqueue drain set: submitting queue 0 (slow, gated) and queue 1
 *      (fast, completes immediately) in a single GROUP_SUBMIT makes
 *      panthor_emu_drain_csf_cpu() wait for BOTH signal syncobjs, not just the
 *      last-recorded queue 1 syncobj.
 *   - DRM_IOCTL_SYNCOBJ_DESTROY prunes destroyed handles cleanly so subsequent
 *      drains never fail with -ENOENT.
 */
#define _GNU_SOURCE
#include "panthor_emu.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifndef __user
#define __user
#endif
#include <linux/types.h>
#include <drm/drm.h>
#include <drm/panthor_drm.h>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s (errno=%d)\n",                       \
                    __FILE__, __LINE__, #cond, errno);                           \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

static uint64_t now_mono_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint32_t create_syncobj(int fd, uint32_t flags)
{
    struct drm_syncobj_create sc;
    memset(&sc, 0, sizeof(sc));
    sc.flags = flags;
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) == 0);
    CHECK(sc.handle > 0);
    return sc.handle;
}

static void destroy_syncobj(int fd, uint32_t handle)
{
    struct drm_syncobj_destroy sd;
    memset(&sd, 0, sizeof(sd));
    sd.handle = handle;
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == 0);
}

#define SLOW_SHADER_VA 0x00010000ULL
#define FAST_SHADER_VA 0x00020000ULL

static pthread_mutex_t g_gate_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_gate_cv = PTHREAD_COND_INITIALIZER;
static int g_gate_open = 1;
static int g_slow_hits = 0;
static int g_fast_hits = 0;

static void on_shader_exec(const struct panthor_emu_shader_event *ev, void *ud)
{
    (void)ev;
    (void)ud;
    pthread_mutex_lock(&g_gate_mu);
    g_slow_hits++;
    while (!g_gate_open) {
        pthread_cond_wait(&g_gate_cv, &g_gate_mu);
    }
    pthread_mutex_unlock(&g_gate_mu);
}

static void set_gate(int open)
{
    pthread_mutex_lock(&g_gate_mu);
    g_gate_open = open;
    if (open) {
        pthread_cond_broadcast(&g_gate_cv);
    }
    pthread_mutex_unlock(&g_gate_mu);
}

static void *delayed_open_gate_thread(void *arg)
{
    uint32_t delay_ms = (uint32_t)(uintptr_t)arg;
    usleep(delay_ms * 1000u);
    set_gate(1);
    return NULL;
}

static void emit_compute_stream(uint64_t *insns, uint64_t shader_va)
{
    insns[0] = (0x01ULL << 56) | (40ULL << 48) | shader_va;
    insns[1] = (0x02ULL << 56) | (44ULL << 48) | 1ULL;
    insns[2] = (0x02ULL << 56) | (45ULL << 48) | 1ULL;
    insns[3] = (0x02ULL << 56) | (46ULL << 48) | 1ULL;
    insns[4] = (0x07ULL << 56) | (0ULL << 48);
}

int main(void)
{
    panthor_emu_set_firmware_dir(PANTHOR_TEST_FW_DIR);
    panthor_emu_set_shader_hook(on_shader_exec, NULL);

    int fd = panthor_emu_open_drm("/dev/dri/renderD128", O_RDWR, 0);
    CHECK(fd >= 0);

    /* Empty pending drain set returns 0 immediately. */
    uint64_t t0 = now_mono_ns();
    CHECK(panthor_emu_drain_csf_cpu(50000000ULL) == 0);
    CHECK((now_mono_ns() - t0) < 20000000ULL);

    /* Create VM + BO with two 40B CSF streams + 2-queue group. */
    struct drm_panthor_vm_create vc;
    memset(&vc, 0, sizeof(vc));
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_CREATE, &vc) == 0);

    struct drm_panthor_bo_create bc;
    memset(&bc, 0, sizeof(bc));
    bc.size = 4096u;
    bc.flags = 0u;
    bc.exclusive_vm_id = vc.id;
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_CREATE, &bc) == 0);

    struct drm_panthor_bo_mmap_offset bmo;
    memset(&bmo, 0, sizeof(bmo));
    bmo.handle = bc.handle;
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &bmo) == 0);

    void *cs_cpu = panthor_emu_mmap_drm(NULL, 4096u, PROT_READ | PROT_WRITE,
                                        MAP_SHARED, fd, (int64_t)bmo.offset);
    CHECK(cs_cpu != MAP_FAILED);
    emit_compute_stream((uint64_t *)cs_cpu, SLOW_SHADER_VA);
    memset((uint8_t *)cs_cpu + 64u, 0, 5u * sizeof(uint64_t)); /* NOP stream */

    const uint64_t slow_cs_va = 0x10000000ULL;
    const uint64_t fast_cs_va = 0x10000040ULL;

    struct drm_panthor_vm_bind_op vop;
    memset(&vop, 0, sizeof(vop));
    vop.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP;
    vop.bo_handle = bc.handle;
    vop.va = slow_cs_va;
    vop.size = 4096u;
    struct drm_panthor_vm_bind vb;
    memset(&vb, 0, sizeof(vb));
    vb.vm_id = vc.id;
    vb.flags = 0u;
    vb.ops.array = (uintptr_t)&vop;
    vb.ops.count = 1u;
    vb.ops.stride = sizeof(vop);
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_BIND, &vb) == 0);

    struct drm_panthor_queue_create qc[2];
    memset(qc, 0, sizeof(qc));
    for (int i = 0; i < 2; ++i) {
        qc[i].priority = 1u;
        qc[i].ringbuf_size = 4096u;
    }
    struct drm_panthor_group_create gc;
    memset(&gc, 0, sizeof(gc));
    gc.vm_id = vc.id;
    gc.queues.array = (uintptr_t)qc;
    gc.queues.count = 2u;
    gc.queues.stride = sizeof(qc[0]);
    gc.max_compute_cores = 1u;
    gc.max_fragment_cores = 1u;
    gc.max_tiler_cores = 1u;
    gc.priority = PANTHOR_GROUP_PRIORITY_MEDIUM;
    gc.compute_core_mask = 1ULL;
    gc.fragment_core_mask = 1ULL;
    gc.tiler_core_mask = 1ULL;
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_CREATE, &gc) == 0);

    /* Relative-to-absolute deadline check:
     *    Close gate -> submit slow CSF job -> drain(30ms) MUST genuinely wait
     *    >= 20ms and return -ETIME. Then open gate -> drain(2s) returns 0. */
    set_gate(0);
    uint32_t sig_slow = create_syncobj(fd, 0u);
    struct drm_panthor_sync_op op_slow;
    memset(&op_slow, 0, sizeof(op_slow));
    op_slow.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    op_slow.handle = sig_slow;

    struct drm_panthor_queue_submit qs1;
    memset(&qs1, 0, sizeof(qs1));
    qs1.queue_index = 0u;
    qs1.stream_size = 5u * sizeof(uint64_t);
    qs1.stream_addr = slow_cs_va;
    qs1.latest_flush = 1u;
    qs1.syncs.array = (uintptr_t)&op_slow;
    qs1.syncs.count = 1u;
    qs1.syncs.stride = sizeof(op_slow);

    struct drm_panthor_group_submit gs1;
    memset(&gs1, 0, sizeof(gs1));
    gs1.group_handle = gc.group_handle;
    gs1.queue_submits.array = (uintptr_t)&qs1;
    gs1.queue_submits.count = 1u;
    gs1.queue_submits.stride = sizeof(qs1);
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs1) == 0);

    t0 = now_mono_ns();
    int rc_timeout = panthor_emu_drain_csf_cpu(30000000ULL);
    uint64_t elapsed_ms = (now_mono_ns() - t0) / 1000000ULL;
    CHECK(rc_timeout == -ETIME);
    CHECK(elapsed_ms >= 20ULL);

    set_gate(1);
    CHECK(panthor_emu_drain_csf_cpu(2000000000ULL) == 0);

    /* Multi-subqueue drain check:
     *    Close gate -> submit queue 0 (slow, signals sig_q0) AND queue 1 (fast,
     *    signals sig_q1 timeline point 7). Even though sig_q1 is recorded LAST
     *    and completes immediately, drain MUST wait for sig_q0 as well. */
    set_gate(0);
    uint32_t sig_q0 = create_syncobj(fd, 0u);
    uint32_t sig_q1 = create_syncobj(fd, 0u);

    struct drm_panthor_sync_op q0_op;
    memset(&q0_op, 0, sizeof(q0_op));
    q0_op.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    q0_op.handle = sig_q0;

    struct drm_panthor_sync_op q1_op;
    memset(&q1_op, 0, sizeof(q1_op));
    q1_op.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
    q1_op.handle = sig_q1;
    q1_op.timeline_value = 7ULL;

    struct drm_panthor_queue_submit qs2[2];
    memset(qs2, 0, sizeof(qs2));
    qs2[0].queue_index = 0u;
    qs2[0].stream_size = 5u * sizeof(uint64_t);
    qs2[0].stream_addr = slow_cs_va;
    qs2[0].latest_flush = 1u;
    qs2[0].syncs.array = (uintptr_t)&q0_op;
    qs2[0].syncs.count = 1u;
    qs2[0].syncs.stride = sizeof(q0_op);
    qs2[1].queue_index = 1u;
    qs2[1].stream_size = 5u * sizeof(uint64_t);
    qs2[1].stream_addr = fast_cs_va;
    qs2[1].latest_flush = 1u;
    qs2[1].syncs.array = (uintptr_t)&q1_op;
    qs2[1].syncs.count = 1u;
    qs2[1].syncs.stride = sizeof(q1_op);

    struct drm_panthor_group_submit gs2;
    memset(&gs2, 0, sizeof(gs2));
    gs2.group_handle = gc.group_handle;
    gs2.queue_submits.array = (uintptr_t)qs2;
    gs2.queue_submits.count = 2u;
    gs2.queue_submits.stride = sizeof(qs2[0]);
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs2) == 0);

    pthread_t th;
    CHECK(pthread_create(&th, NULL, delayed_open_gate_thread, (void *)(uintptr_t)30u) == 0);

    t0 = now_mono_ns();
    int rc_multi = panthor_emu_drain_csf_cpu(2000000000ULL);
    uint64_t multi_ms = (now_mono_ns() - t0) / 1000000ULL;
    pthread_join(th, NULL);
    CHECK(rc_multi == 0);
    CHECK(multi_ms >= 20ULL);

    /* P9.1d regression (v163): Resetting a consumed binary semaphore (e.g., PanVK
     * acq_sem / render_sem via DRM_IOCTL_SYNCOBJ_RESET) while another queue's signal
     * syncobj is still in-flight must NOT cause panthor_emu_drain_csf_cpu() to abort
     * early with -EINVAL; it must still block until the active syncobj completes. */
    set_gate(0);
    uint32_t sig_reset_bin = create_syncobj(fd, 0u);
    uint32_t sig_active_bin = create_syncobj(fd, 0u);

    struct drm_panthor_sync_op r_op;
    memset(&r_op, 0, sizeof(r_op));
    r_op.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    r_op.handle = sig_reset_bin;

    struct drm_panthor_sync_op a_op;
    memset(&a_op, 0, sizeof(a_op));
    a_op.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    a_op.handle = sig_active_bin;

    struct drm_panthor_queue_submit qs_rst[2];
    memset(qs_rst, 0, sizeof(qs_rst));
    qs_rst[0].queue_index = 1u;
    qs_rst[0].stream_size = 5u * sizeof(uint64_t);
    qs_rst[0].stream_addr = fast_cs_va;
    qs_rst[0].latest_flush = 1u;
    qs_rst[0].syncs.array = (uintptr_t)&r_op;
    qs_rst[0].syncs.count = 1u;
    qs_rst[0].syncs.stride = sizeof(r_op);
    qs_rst[1].queue_index = 0u;
    qs_rst[1].stream_size = 5u * sizeof(uint64_t);
    qs_rst[1].stream_addr = slow_cs_va;
    qs_rst[1].latest_flush = 1u;
    qs_rst[1].syncs.array = (uintptr_t)&a_op;
    qs_rst[1].syncs.count = 1u;
    qs_rst[1].syncs.stride = sizeof(a_op);

    struct drm_panthor_group_submit gs_rst;
    memset(&gs_rst, 0, sizeof(gs_rst));
    gs_rst.group_handle = gc.group_handle;
    gs_rst.queue_submits.array = (uintptr_t)qs_rst;
    gs_rst.queue_submits.count = 2u;
    gs_rst.queue_submits.stride = sizeof(qs_rst[0]);
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs_rst) == 0);

    /* Consume/reset the fast binary semaphore before calling drain, matching PanVK WSI. */
    struct drm_syncobj_array reset_arr;
    memset(&reset_arr, 0, sizeof(reset_arr));
    reset_arr.handles = (uintptr_t)&sig_reset_bin;
    reset_arr.count_handles = 1u;
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_RESET, &reset_arr) == 0);

    pthread_t th_rst;
    CHECK(pthread_create(&th_rst, NULL, delayed_open_gate_thread, (void *)(uintptr_t)30u) == 0);
    t0 = now_mono_ns();
    int rc_rst = panthor_emu_drain_csf_cpu(2000000000ULL);
    uint64_t rst_ms = (now_mono_ns() - t0) / 1000000ULL;
    pthread_join(th_rst, NULL);
    CHECK(rc_rst == 0);
    CHECK(rst_ms >= 20ULL);

    /* P9.4b regression (v164): Pure signal-only GROUP_SUBMIT (stream_size == 0 and
     * zero wait syncops, e.g., WSI acquire semaphore signaling) must NOT pollute
     * g_pending_drain_syncs[] or block behind an unrelated slow queue; meanwhile a
     * stream_size == 0 submit that DOES wait on a slow job's signal syncobj MUST
     * still be tracked by drain_csf_cpu. */
    set_gate(0);
    uint32_t sig_pure = create_syncobj(fd, 0u);
    uint32_t sig_slow2 = create_syncobj(fd, 0u);
    uint32_t sig_dep = create_syncobj(fd, 0u);

    struct drm_panthor_sync_op pure_op;
    memset(&pure_op, 0, sizeof(pure_op));
    pure_op.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    pure_op.handle = sig_pure;

    struct drm_panthor_queue_submit qs_pure;
    memset(&qs_pure, 0, sizeof(qs_pure));
    qs_pure.queue_index = 1u;
    qs_pure.stream_size = 0u;
    qs_pure.stream_addr = 0ULL;
    qs_pure.latest_flush = 1u;
    qs_pure.syncs.array = (uintptr_t)&pure_op;
    qs_pure.syncs.count = 1u;
    qs_pure.syncs.stride = sizeof(pure_op);

    struct drm_panthor_group_submit gs_pure;
    memset(&gs_pure, 0, sizeof(gs_pure));
    gs_pure.group_handle = gc.group_handle;
    gs_pure.queue_submits.array = (uintptr_t)&qs_pure;
    gs_pure.queue_submits.count = 1u;
    gs_pure.queue_submits.stride = sizeof(qs_pure);
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs_pure) == 0);

    /* Pure signal-only submit must not add to pending drain set. */
    t0 = now_mono_ns();
    CHECK(panthor_emu_drain_csf_cpu(50000000ULL) == 0);
    CHECK((now_mono_ns() - t0) < 20000000ULL);

    /* Now submit a slow job on queue 0 + a wait+signal sync-only submit on queue 1. */
    struct drm_panthor_sync_op s2_op;
    memset(&s2_op, 0, sizeof(s2_op));
    s2_op.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    s2_op.handle = sig_slow2;

    struct drm_panthor_queue_submit qs_s2;
    memset(&qs_s2, 0, sizeof(qs_s2));
    qs_s2.queue_index = 0u;
    qs_s2.stream_size = 5u * sizeof(uint64_t);
    qs_s2.stream_addr = slow_cs_va;
    qs_s2.latest_flush = 1u;
    qs_s2.syncs.array = (uintptr_t)&s2_op;
    qs_s2.syncs.count = 1u;
    qs_s2.syncs.stride = sizeof(s2_op);

    struct drm_panthor_group_submit gs_s2;
    memset(&gs_s2, 0, sizeof(gs_s2));
    gs_s2.group_handle = gc.group_handle;
    gs_s2.queue_submits.array = (uintptr_t)&qs_s2;
    gs_s2.queue_submits.count = 1u;
    gs_s2.queue_submits.stride = sizeof(qs_s2);
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs_s2) == 0);

    struct drm_panthor_sync_op dep_ops[2];
    memset(dep_ops, 0, sizeof(dep_ops));
    dep_ops[0].flags = DRM_PANTHOR_SYNC_OP_WAIT | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    dep_ops[0].handle = sig_slow2;
    dep_ops[1].flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    dep_ops[1].handle = sig_dep;

    struct drm_panthor_queue_submit qs_dep;
    memset(&qs_dep, 0, sizeof(qs_dep));
    qs_dep.queue_index = 1u;
    qs_dep.stream_size = 0u;
    qs_dep.stream_addr = 0ULL;
    qs_dep.latest_flush = 1u;
    qs_dep.syncs.array = (uintptr_t)dep_ops;
    qs_dep.syncs.count = 2u;
    qs_dep.syncs.stride = sizeof(dep_ops[0]);

    struct drm_panthor_group_submit gs_dep;
    memset(&gs_dep, 0, sizeof(gs_dep));
    gs_dep.group_handle = gc.group_handle;
    gs_dep.queue_submits.array = (uintptr_t)&qs_dep;
    gs_dep.queue_submits.count = 1u;
    gs_dep.queue_submits.stride = sizeof(qs_dep);
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs_dep) == 0);

    pthread_t th_dep;
    CHECK(pthread_create(&th_dep, NULL, delayed_open_gate_thread, (void *)(uintptr_t)30u) == 0);
    t0 = now_mono_ns();
    int rc_dep = panthor_emu_drain_csf_cpu(2000000000ULL);
    uint64_t dep_ms = (now_mono_ns() - t0) / 1000000ULL;
    pthread_join(th_dep, NULL);
    CHECK(rc_dep == 0);
    CHECK(dep_ms >= 20ULL);

    destroy_syncobj(fd, sig_pure);
    destroy_syncobj(fd, sig_slow2);
    destroy_syncobj(fd, sig_dep);

    /* P9.1f regression (v165): Exact PanVK staging timeline syncobj pattern.
     * PanVK signals a single reusable internal timeline syncobj (points 1..N),
     * transfers it to the output semaphore/fence via DRM_IOCTL_SYNCOBJ_TRANSFER,
     * and IMMEDIATELY calls DRM_IOCTL_SYNCOBJ_RESET on the staging handle (and
     * WSI present later resets the binary render_sem). Because drain_csf_cpu
     * tracks refcounted dma_fence* objects directly, resetting BOTH the staging
     * timeline syncobj and the transferred binary semaphore must NOT prevent
     * panthor_emu_drain_csf_cpu() from blocking until the slow CSF job completes. */
    set_gate(0);
    uint32_t sig_staging_tl = create_syncobj(fd, 0u);
    uint32_t sig_render_sem = create_syncobj(fd, 0u);

    struct drm_panthor_sync_op stg_op;
    memset(&stg_op, 0, sizeof(stg_op));
    stg_op.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
    stg_op.handle = sig_staging_tl;
    stg_op.timeline_value = 3u;

    struct drm_panthor_queue_submit qs_stg;
    memset(&qs_stg, 0, sizeof(qs_stg));
    qs_stg.queue_index = 0u;
    qs_stg.stream_size = 5u * sizeof(uint64_t);
    qs_stg.stream_addr = slow_cs_va;
    qs_stg.latest_flush = 1u;
    qs_stg.syncs.array = (uintptr_t)&stg_op;
    qs_stg.syncs.count = 1u;
    qs_stg.syncs.stride = sizeof(stg_op);

    struct drm_panthor_group_submit gs_stg;
    memset(&gs_stg, 0, sizeof(gs_stg));
    gs_stg.group_handle = gc.group_handle;
    gs_stg.queue_submits.array = (uintptr_t)&qs_stg;
    gs_stg.queue_submits.count = 1u;
    gs_stg.queue_submits.stride = sizeof(qs_stg);
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs_stg) == 0);

    struct drm_syncobj_transfer xfer;
    memset(&xfer, 0, sizeof(xfer));
    xfer.src_handle = sig_staging_tl;
    xfer.src_point = 3u;
    xfer.dst_handle = sig_render_sem;
    xfer.dst_point = 0u;
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TRANSFER, &xfer) == 0);

    /* Immediately reset BOTH the staging timeline handle and the transferred binary handle. */
    uint32_t both_reset[2] = { sig_staging_tl, sig_render_sem };
    struct drm_syncobj_array reset_both;
    memset(&reset_both, 0, sizeof(reset_both));
    reset_both.handles = (uintptr_t)both_reset;
    reset_both.count_handles = 2u;
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_RESET, &reset_both) == 0);

    pthread_t th_stg;
    CHECK(pthread_create(&th_stg, NULL, delayed_open_gate_thread, (void *)(uintptr_t)30u) == 0);
    t0 = now_mono_ns();
    int rc_stg = panthor_emu_drain_csf_cpu(2000000000ULL);
    uint64_t stg_ms = (now_mono_ns() - t0) / 1000000ULL;
    pthread_join(th_stg, NULL);
    CHECK(rc_stg == 0);
    CHECK(stg_ms >= 20ULL);

    destroy_syncobj(fd, sig_staging_tl);
    destroy_syncobj(fd, sig_render_sem);

    /* P9.1g-3 regression (v166): panthor_emu_pending_csf_submit_count() tracks
     * distinct unsignaled CS-bearing GROUP_SUBMIT generations and ignores
     * !has_cs_work wait-only submits (e.g. WSI present render_sem barrier). */
    CHECK(panthor_emu_pending_csf_submit_count() == 0u);
    set_gate(0);
    uint32_t sig_g1_q0 = create_syncobj(fd, 0u);
    uint32_t sig_g1_q1 = create_syncobj(fd, 0u);
    uint32_t sig_g2 = create_syncobj(fd, 0u);
    uint32_t sig_wsi_only = create_syncobj(fd, 0u);

    struct drm_panthor_sync_op g1_ops[2];
    memset(g1_ops, 0, sizeof(g1_ops));
    g1_ops[0].flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    g1_ops[0].handle = sig_g1_q0;
    g1_ops[1].flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    g1_ops[1].handle = sig_g1_q1;

    struct drm_panthor_queue_submit qs_g1[2];
    memset(qs_g1, 0, sizeof(qs_g1));
    qs_g1[0].queue_index = 0u;
    qs_g1[0].stream_size = 5u * sizeof(uint64_t);
    qs_g1[0].stream_addr = slow_cs_va;
    qs_g1[0].latest_flush = 1u;
    qs_g1[0].syncs.array = (uintptr_t)&g1_ops[0];
    qs_g1[0].syncs.count = 1u;
    qs_g1[0].syncs.stride = sizeof(g1_ops[0]);
    qs_g1[1].queue_index = 1u;
    qs_g1[1].stream_size = 5u * sizeof(uint64_t);
    qs_g1[1].stream_addr = slow_cs_va;
    qs_g1[1].latest_flush = 1u;
    qs_g1[1].syncs.array = (uintptr_t)&g1_ops[1];
    qs_g1[1].syncs.count = 1u;
    qs_g1[1].syncs.stride = sizeof(g1_ops[1]);

    struct drm_panthor_group_submit gs_g1;
    memset(&gs_g1, 0, sizeof(gs_g1));
    gs_g1.group_handle = gc.group_handle;
    gs_g1.queue_submits.array = (uintptr_t)qs_g1;
    gs_g1.queue_submits.count = 2u;
    gs_g1.queue_submits.stride = sizeof(qs_g1[0]);
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs_g1) == 0);
    /* 2 queues in 1 GROUP_SUBMIT => 1 distinct CS submit generation. */
    CHECK(panthor_emu_pending_csf_submit_count() == 1u);

    /* Wait-only !has_cs_work submit (WSI render_sem barrier) must NOT add a CS generation. */
    struct drm_panthor_sync_op wsi_ops[2];
    memset(wsi_ops, 0, sizeof(wsi_ops));
    wsi_ops[0].flags = DRM_PANTHOR_SYNC_OP_WAIT | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    wsi_ops[0].handle = sig_g1_q0;
    wsi_ops[1].flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    wsi_ops[1].handle = sig_wsi_only;

    struct drm_panthor_queue_submit qs_wsi;
    memset(&qs_wsi, 0, sizeof(qs_wsi));
    qs_wsi.queue_index = 0u;
    qs_wsi.stream_size = 0u;
    qs_wsi.stream_addr = 0u;
    qs_wsi.latest_flush = 1u;
    qs_wsi.syncs.array = (uintptr_t)wsi_ops;
    qs_wsi.syncs.count = 2u;
    qs_wsi.syncs.stride = sizeof(wsi_ops[0]);

    struct drm_panthor_group_submit gs_wsi;
    memset(&gs_wsi, 0, sizeof(gs_wsi));
    gs_wsi.group_handle = gc.group_handle;
    gs_wsi.queue_submits.array = (uintptr_t)&qs_wsi;
    gs_wsi.queue_submits.count = 1u;
    gs_wsi.queue_submits.stride = sizeof(qs_wsi);
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs_wsi) == 0);
    CHECK(panthor_emu_pending_csf_submit_count() == 1u);

    /* 2nd CS-bearing GROUP_SUBMIT increments distinct pending CS count to 2. */
    struct drm_panthor_sync_op g2_op;
    memset(&g2_op, 0, sizeof(g2_op));
    g2_op.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
    g2_op.handle = sig_g2;
    struct drm_panthor_queue_submit qs_g2;
    memset(&qs_g2, 0, sizeof(qs_g2));
    qs_g2.queue_index = 0u;
    qs_g2.stream_size = 5u * sizeof(uint64_t);
    qs_g2.stream_addr = slow_cs_va;
    qs_g2.latest_flush = 1u;
    qs_g2.syncs.array = (uintptr_t)&g2_op;
    qs_g2.syncs.count = 1u;
    qs_g2.syncs.stride = sizeof(g2_op);
    struct drm_panthor_group_submit gs_g2;
    memset(&gs_g2, 0, sizeof(gs_g2));
    gs_g2.group_handle = gc.group_handle;
    gs_g2.queue_submits.array = (uintptr_t)&qs_g2;
    gs_g2.queue_submits.count = 1u;
    gs_g2.queue_submits.stride = sizeof(qs_g2);
    CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gs_g2) == 0);
    CHECK(panthor_emu_pending_csf_submit_count() == 2u);

    set_gate(1);
    CHECK(panthor_emu_drain_csf_cpu(2000000000ULL) == 0);
    CHECK(panthor_emu_pending_csf_submit_count() == 0u);

    destroy_syncobj(fd, sig_g1_q0);
    destroy_syncobj(fd, sig_g1_q1);
    destroy_syncobj(fd, sig_g2);
    destroy_syncobj(fd, sig_wsi_only);

    /* Syncobj destroy pruning: destroying recorded handles must not cause -ENOENT. */
    destroy_syncobj(fd, sig_slow);
    destroy_syncobj(fd, sig_q0);
    destroy_syncobj(fd, sig_q1);
    destroy_syncobj(fd, sig_reset_bin);
    destroy_syncobj(fd, sig_active_bin);
    CHECK(panthor_emu_drain_csf_cpu(50000000ULL) == 0);

    panthor_emu_close_drm(fd);
    printf("PASS: test_v162_drain_csf_cpu (timeout_ms=%llu multi_ms=%llu reset_ms=%llu staging_ms=%llu slow_hits=%d fast_hits=%d)\n",
           (unsigned long long)elapsed_ms,
           (unsigned long long)multi_ms,
           (unsigned long long)rst_ms,
           (unsigned long long)stg_ms,
           g_slow_hits, g_fast_hits);
    return 0;
}
