/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "panthor_vgpu.h"
#include "panthor_flat_mmu.h"
#include "mali_emu_log.h"
#include "lifted_csffw.h"
#include "valhall_exec.h"
#include "linux/ukshim_phys_arena.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern void nterp_csf_bridge_invalidate_tlb(void) __attribute__((weak));
extern void nterp_csf_bridge_notify_va_map(uint32_t as_nr, uint64_t guest_va, void *host_ptr,
					   size_t size_bytes, uint32_t perm_flags) __attribute__((weak));
extern int nterp_csf_bridge_flat_bo_alloc(size_t size_bytes, uint64_t *out_bo_id,
					  void **out_host_ptr, int *out_memfd,
					  size_t *out_memfd_offset,
					  uint64_t *out_vk_bda) __attribute__((weak));
extern int nterp_csf_bridge_flat_bo_retire(uint64_t bo_id) __attribute__((weak));
extern void nterp_csf_bridge_notify_va_unmap(uint32_t as_nr, uint64_t guest_va,
					     size_t size_bytes) __attribute__((weak));
extern uint64_t nterp_csf_bridge_trace_now_us(void) __attribute__((weak));
extern void nterp_csf_bridge_trace_slice(const char *name, const char *cat, uint32_t tid,
					   uint64_t ts_us, uint64_t dur_us,
					   const char *k0, uint64_t v0,
					   const char *k1, uint64_t v1) __attribute__((weak));
extern void nterp_csf_bridge_report_mmu_stats(uint64_t tlb_hits, uint64_t tlb_misses,
					      uint64_t lpae_walks) __attribute__((weak));
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Hardware register offsets (audited against panthor_gpu_regs.h, panthor_mmu_regs.h, panthor_fw_regs.h). */
#define REG_GPU_ID                0x0000U
#define REG_GPU_L2_FEATURES       0x0004U
#define REG_GPU_CORE_FEATURES     0x0008U
#define REG_GPU_TILER_FEATURES    0x000CU
#define REG_GPU_MEM_FEATURES      0x0010U
#define REG_GPU_MMU_FEATURES      0x0014U
#define REG_GPU_AS_PRESENT        0x0018U
#define REG_GPU_CSF_ID            0x001CU
#define REG_GPU_INT_RAWSTAT       0x0020U
#define REG_GPU_INT_CLEAR         0x0024U
#define REG_GPU_INT_MASK          0x0028U
#define REG_GPU_INT_STAT          0x002CU
#define REG_GPU_CMD               0x0030U
#define REG_GPU_STATUS            0x0034U
#define REG_GPU_FEATURES_LO       0x0060U
#define REG_GPU_FEATURES_HI       0x0064U
#define REG_GPU_COHERENCY_FEAT    0x0300U
#define REG_GPU_COHERENCY_ENABLE  0x0304U
#define REG_GPU_TIMESTAMP_LO      0x0090U
#define REG_GPU_TIMESTAMP_HI      0x0094U
#define REG_GPU_THREAD_MAX_TH     0x00A0U
#define REG_GPU_THREAD_MAX_WG     0x00A4U
#define REG_GPU_THREAD_MAX_BAR    0x00A8U
#define REG_GPU_THREAD_FEATURES   0x00ACU
#define REG_GPU_TEXTURE_FEAT0     0x00B0U
#define REG_GPU_TEXTURE_FEAT1     0x00B4U
#define REG_GPU_TEXTURE_FEAT2     0x00B8U
#define REG_GPU_TEXTURE_FEAT3     0x00BCU
#define REG_GPU_REVID             0x0280U
#define REG_GPU_SHADER_PRESENT_LO 0x0100U
#define REG_GPU_SHADER_PRESENT_HI 0x0104U
#define REG_GPU_TILER_PRESENT_LO  0x0110U
#define REG_GPU_TILER_PRESENT_HI  0x0114U
#define REG_GPU_L2_PRESENT_LO     0x0120U
#define REG_GPU_L2_PRESENT_HI     0x0124U
#define REG_SHADER_READY_LO       0x0140U
#define REG_TILER_READY_LO        0x0150U
#define REG_L2_READY_LO           0x0160U
#define REG_L2_READY_HI           0x0164U
#define REG_L2_PWRON_LO           0x01A0U
#define REG_L2_PWROFF_LO          0x01E0U
#define REG_L2_PWRTRANS_LO        0x0220U

#define REG_MCU_CONTROL           0x0700U
#define REG_MCU_STATUS            0x0704U
#define REG_JOB_INT_RAWSTAT       0x1000U
#define REG_JOB_INT_CLEAR         0x1004U
#define REG_JOB_INT_MASK          0x1008U
#define REG_JOB_INT_STAT          0x100CU
#define REG_MMU_INT_RAWSTAT       0x2000U
#define REG_MMU_INT_CLEAR         0x2004U
#define REG_MMU_INT_MASK          0x2008U
#define REG_MMU_INT_STAT          0x200CU
#define REG_MMU_AS_BASE           0x2400U
#define REG_MMU_AS_END            0x2800U
#define REG_CSF_LATEST_FLUSH_ID   0x10000U
#define REG_CSF_DOORBELL_BASE     0x80000U

#define GPU_IRQ_RESET_COMPLETED   (1U << 8)
#define GPU_IRQ_POWER_CHANGED_ALL (1U << 10)
#define GPU_IRQ_CLEAN_CACHES_DONE (1U << 17)
#define GPU_CMD_SOFT_RESET        (1U | (1U << 8))
#define GPU_CMD_HARD_RESET        (1U | (2U << 8))

struct vgpu_as_state {
	uint64_t transtab;
	uint64_t memattr;
	uint64_t lockaddr;
	uint64_t transcfg;
	uint32_t status;
	uint32_t faultstatus;
	uint64_t faultaddress;
	uint64_t synced_transtab;
	bool synced_mapped;
	bool region_locked;
	uint64_t locked_lockaddr;
	uint64_t tlb_gen;
};

struct vgpu_cs_ring {
	bool attached;
	uint32_t as_nr;
	uint64_t ring_gpu_va;
	size_t ring_bytes;
};

struct vgpu_irq_slot {
	panthor_irq_handler_fn handler;
	void *data;
	uint32_t rawstat;
	uint32_t mask;
};

struct panthor_vgpu {
	pthread_mutex_t lock;
	pthread_cond_t irq_cond;
	pthread_t irq_thread;
	bool irq_thread_started;
	bool irq_stop;
	uint32_t irq_pending_lines;
	pthread_cond_t mcu_cond;
	pthread_t mcu_thread;
	bool mcu_thread_started;
	bool mcu_stop;
	uint32_t mcu_pending_dbs;
	bool mcu_busy;
	struct vgpu_cs_ring cs_rings[PANTHOR_VGPU_MAX_DOORBELLS];
	struct csffw_emu_state cs_emu[4][8];
	bool cs_blocked[4][8];
	uint64_t cs_pending_extract[4][8];
	enum panthor_hw_profile profile;
	char firmware_dir[512];
	const struct mali_equiv_sink *equiv;
	uint64_t equiv_seq;

	uint64_t vgpu_id;
	struct panthor_host_abi abi;
	struct panthor_vgpu_stats stats;

	uint32_t gpu_id;
	uint32_t l2_features;
	uint32_t tiler_features;
	uint32_t mem_features;
	uint32_t mmu_features;
	uint32_t as_present;
	uint32_t csf_id;
	uint64_t gpu_features;
	uint64_t shader_present;
	uint64_t tiler_present;
	uint64_t l2_present;
	uint64_t l2_ready;
	uint32_t coherency_features;
	uint32_t coherency_enable;
	uint32_t mcu_control;
	uint32_t mcu_status;
	uint32_t latest_flush_id;

	struct vgpu_as_state as[PANTHOR_VGPU_MAX_AS];
	struct vgpu_irq_slot irqs[PANTHOR_IRQ_COUNT];

	/* v158 P8.4a: Cached AS0 MCU shared-interface & CS ring host pointers,
	 * invalidated in O(1) whenever vgpu->as[0].tlb_gen changes. */
	uint64_t as0_cache_gen;
	volatile uint32_t *as0_csg_in[4];
	volatile uint32_t *as0_csg_out[4];
	volatile uint32_t *as0_cs_in[4][8];
	uint64_t as0_rb_in_va[4][8];
	uint64_t as0_rb_out_va[4][8];
	volatile uint64_t *as0_p_insert[4][8];
	volatile uint64_t *as0_p_extract[4][8];
};

static uint64_t now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void emit_equiv(struct panthor_vgpu *vgpu, enum mali_equiv_event_kind kind,
		       uint32_t vm_or_as_id, uint64_t a0, uint64_t a1,
		       uint64_t a2, uint64_t a3)
{
	if (!vgpu->equiv || !vgpu->equiv->emit)
		return;
	struct mali_equiv_event ev;
	memset(&ev, 0, sizeof(ev));
	ev.seq = ++vgpu->equiv_seq;
	ev.timestamp_ns = now_ns();
	ev.kind = kind;
	ev.vm_or_as_id = vm_or_as_id;
	ev.arg0 = a0;
	ev.arg1 = a1;
	ev.arg2 = a2;
	ev.arg3 = a3;
	vgpu->equiv->emit(vgpu->equiv->ctx, &ev);
}

static void *vgpu_irq_thread_fn(void *arg)
{
	struct panthor_vgpu *vgpu = (struct panthor_vgpu *)arg;
	pthread_mutex_lock(&vgpu->lock);
	while (!vgpu->irq_stop) {
		while (!vgpu->irq_stop && vgpu->irq_pending_lines == 0)
			pthread_cond_wait(&vgpu->irq_cond, &vgpu->lock);
		if (vgpu->irq_stop)
			break;
		uint32_t lines = vgpu->irq_pending_lines;
		vgpu->irq_pending_lines = 0;
		for (int i = 0; i < PANTHOR_IRQ_COUNT; i++) {
			if (!(lines & (1U << i)))
				continue;
			if (!(vgpu->irqs[i].rawstat & vgpu->irqs[i].mask))
				continue;
			panthor_irq_handler_fn fn = vgpu->irqs[i].handler;
			void *data = vgpu->irqs[i].data;
			if (fn) {
				pthread_mutex_unlock(&vgpu->lock);
				fn(i + 1, data);
				pthread_mutex_lock(&vgpu->lock);
			}
		}
	}
	pthread_mutex_unlock(&vgpu->lock);
	return NULL;
}

static void raise_irq_unlocked(struct panthor_vgpu *vgpu,
			       enum panthor_irq_line line, uint32_t bits)
{
	vgpu->irqs[line].rawstat |= bits;
	uint32_t pending = vgpu->irqs[line].rawstat & vgpu->irqs[line].mask;
	if (!pending)
		return;
	vgpu->stats.irqs_raised++;
	vgpu->irq_pending_lines |= (1U << (uint32_t)line);
	pthread_cond_signal(&vgpu->irq_cond);
}


struct vgpu_csf_ctx {
	struct panthor_vgpu *vgpu;
	uint32_t as_nr;
	uint32_t db_id;
};

static void *vgpu_csf_translate_va_cb(uint64_t gpu_va, size_t len, void *user_data)
{
	(void)len;
	struct vgpu_csf_ctx *c = (struct vgpu_csf_ctx *)user_data;
	struct panthor_lpae_walk_result w;
	if (!panthor_vgpu_translate_as(c->vgpu, c->as_nr, gpu_va, &w))
		return NULL;
	return w.host_va;
}

static bool vgpu_csf_lookup_page_cb(uint64_t gpu_va, MaliCsfPageInfo *out_info, void *user_data)
{
	struct vgpu_csf_ctx *c = (struct vgpu_csf_ctx *)user_data;
	struct panthor_lpae_walk_result w;
	if (!c || !out_info || !panthor_vgpu_translate_as(c->vgpu, c->as_nr, gpu_va & ~0xFFFULL, &w))
		return false;
	/* ARMv8 Stage-1 LPAE attributes: AP[2] (bit 7) = 1 -> read-only; UXN (bit 54) = 1 -> non-exec. */
	uint32_t perms = CSFFW_PERM_READ;
	if ((w.raw_pte & (1ULL << 7)) == 0)
		perms |= CSFFW_PERM_WRITE;
	if ((w.raw_pte & (1ULL << 54)) == 0)
		perms |= CSFFW_PERM_EXEC;
	out_info->host_ptr = w.host_va;
	out_info->phys_addr = w.gpa;
	out_info->perm_flags = perms;
	out_info->valid = true;
	return true;
}

static void vgpu_csf_inject_mmu_fault_cb(uint64_t fault_va, uint32_t access_flags,
					 bool is_permission_fault, void *user_data)
{
	struct vgpu_csf_ctx *c = (struct vgpu_csf_ctx *)user_data;
	if (!c || !c->vgpu || c->as_nr >= 16U)
		return;
	/* Record fault status (0xC3 = permission fault, 0xC1 = translation fault) and address. */
	uint32_t fault_code = is_permission_fault ? 0xC3U : 0xC1U;
	uint32_t access_type = (access_flags & CSFFW_PERM_WRITE) ? 3U :
	                       ((access_flags & CSFFW_PERM_EXEC) ? 1U : 2U);
	uint32_t status = (access_type << 8) | fault_code;
	pthread_mutex_lock(&c->vgpu->lock);
	c->vgpu->as[c->as_nr].faultstatus = status;
	c->vgpu->as[c->as_nr].faultaddress = fault_va;
	raise_irq_unlocked(c->vgpu, PANTHOR_IRQ_MMU, (1U << c->as_nr));
	pthread_mutex_unlock(&c->vgpu->lock);
}

static void vgpu_csf_gpu_run_hook(struct csffw_emu_state *st,
				  const MaliCsfGpuRunInfo *info,
				  void *user_data)
{
	(void)st;
	struct vgpu_csf_ctx *c = (struct vgpu_csf_ctx *)user_data;
	struct panthor_vgpu *vgpu = c->vgpu;
	struct valhall_shader_desc spd;
	memset(&spd, 0, sizeof(spd));
	spd.shader_va = info->spd_va;
	spd.resources_va = info->srdt_va;
	spd.workgroup_x = info->wg_x;
	spd.workgroup_y = info->wg_y;
	spd.workgroup_z = info->wg_z;
	spd.flags = info->opcode;

	const uint64_t t_hook0 = nterp_csf_bridge_trace_now_us ? nterp_csf_bridge_trace_now_us() : 0ULL;
	(void)valhall_exec_on_gpu_run(st, info, NULL);
	const uint64_t t_hook1 = t_hook0 ? nterp_csf_bridge_trace_now_us() : 0ULL;
	if (vgpu->abi.isa2spirv_execute_shader)
		vgpu->abi.isa2spirv_execute_shader(&spd);
	const uint64_t t_hook2 = t_hook0 ? nterp_csf_bridge_trace_now_us() : 0ULL;
	if (t_hook0 && nterp_csf_bridge_trace_slice) {
		if (t_hook2 >= t_hook0 && (t_hook2 - t_hook0) >= 20ULL) {
			nterp_csf_bridge_trace_slice("vgpu_gpu_run", "vgpu.csf", 3u,
						     t_hook0, t_hook2 - t_hook0,
						     "valhall_us", t_hook1 - t_hook0,
						     "opcode", info->opcode);
		}
	}

	pthread_mutex_lock(&vgpu->lock);
	vgpu->stats.shaders_executed++;
	emit_equiv(vgpu, MALI_EQ_SHADER_EXEC, c->as_nr, info->opcode,
		   info->srdt_va, info->wg_x, info->wg_y);
	pthread_mutex_unlock(&vgpu->lock);
}


static bool vgpu_as0_write32_unlocked(struct panthor_vgpu *vgpu, uint32_t mcu_va, uint32_t val);
static bool vgpu_as0_read32_unlocked(struct panthor_vgpu *vgpu, uint32_t mcu_va, uint32_t *out);
/*
 * Return the byte length of the next single ring job packet in [cur, insert_val)
 * without crossing ring wrap-around.  panthor_sched terminates every kernel job
 * packet with ERROR_BARRIER (opcode 0x2f) followed by optional zero-word padding.
 * Stepping one packet per CS slot per pass keeps concurrent queues (e.g. PanVK
 * VERTEX_TILER, FRAGMENT, and COMPUTE) progressing fairly in lockstep instead of
 * letting slot 0 drain multiple queued submits ahead of slot 2.
 */
static uint64_t vgpu_csf_next_job_chunk_len(struct panthor_vgpu *vgpu,
					    uint32_t as_nr,
					    uint64_t rb_base,
					    uint32_t rb_size,
					    uint64_t cur,
					    uint64_t insert_val)
{
	uint64_t ring_off = cur % rb_size;
	uint64_t rem = insert_val - cur;
	uint64_t to_wrap = rb_size - ring_off;
	uint64_t max_chunk = rem < to_wrap ? rem : to_wrap;
	if (max_chunk <= 8ULL)
		return max_chunk;

	uint64_t scan_off = 0;
	bool saw_barrier = false;
	while (scan_off + 8ULL <= max_chunk) {
		struct panthor_lpae_walk_result w;
		if (!panthor_vgpu_translate_as(vgpu, as_nr, rb_base + ring_off + scan_off, &w))
			return max_chunk;
		uint64_t page_rem = w.page_size - (uint64_t)((rb_base + ring_off + scan_off) & (w.page_size - 1ULL));
		uint64_t slice = max_chunk - scan_off;
		if (slice > page_rem)
			slice = page_rem;
		uint64_t words = slice / 8ULL;
		if (words == 0)
			return max_chunk;
		const uint64_t *p = (const uint64_t *)w.host_va;
		for (uint64_t i = 0; i < words; i++) {
			uint64_t insn = p[i];
			if (!saw_barrier) {
				if ((insn >> 56) == 0x2fULL /* CS_OPCODE_ERROR_BARRIER */)
					saw_barrier = true;
			} else if (insn != 0ULL) {
				return scan_off + i * 8ULL;
			}
		}
		scan_off += words * 8ULL;
	}
	return max_chunk;
}

static void vgpu_mcu_execute_active_csgs_unlocked(struct panthor_vgpu *vgpu, uint32_t filter_db)
{
	if (!vgpu->as[0].transtab)
		return;
	const uint64_t as0_gen = __atomic_load_n(&vgpu->as[0].tlb_gen, __ATOMIC_ACQUIRE);
	if (as0_gen == 0ULL || vgpu->as0_cache_gen != as0_gen) {
		memset(vgpu->as0_csg_in, 0, sizeof(vgpu->as0_csg_in));
		memset(vgpu->as0_csg_out, 0, sizeof(vgpu->as0_csg_out));
		memset(vgpu->as0_cs_in, 0, sizeof(vgpu->as0_cs_in));
		memset(vgpu->as0_rb_in_va, 0, sizeof(vgpu->as0_rb_in_va));
		memset(vgpu->as0_rb_out_va, 0, sizeof(vgpu->as0_rb_out_va));
		memset(vgpu->as0_p_insert, 0, sizeof(vgpu->as0_p_insert));
		memset(vgpu->as0_p_extract, 0, sizeof(vgpu->as0_p_extract));
		vgpu->as0_cache_gen = as0_gen;
	}
	uint32_t base = 0x04000000U;
	for (uint32_t g = 0; g < 4U; g++) {
		volatile uint32_t *csg_in_p  = vgpu->as0_csg_in[g];
		volatile uint32_t *csg_out_p = vgpu->as0_csg_out[g];
		if (!csg_in_p || !csg_out_p) {
			uint32_t csg_in  = base + 0x2000U + g * 0x200U;
			uint32_t csg_out = csg_in + 0x100U;
			struct panthor_lpae_walk_result w_in, w_out;
			if (!panthor_vgpu_translate_as(vgpu, 0, csg_in, &w_in) ||
			    !panthor_vgpu_translate_as(vgpu, 0, csg_out, &w_out))
				continue;
			csg_in_p  = (volatile uint32_t *)w_in.host_va;
			csg_out_p = (volatile uint32_t *)w_out.host_va;
			if (as0_gen != 0ULL) {
				vgpu->as0_csg_in[g] = csg_in_p;
				vgpu->as0_csg_out[g] = csg_out_p;
			}
		}
		uint32_t csg_req = csg_in_p[0];
		if ((csg_req & 7U) != 1U /* CSG_STATE_START */)
			continue;
		uint32_t as_nr = csg_in_p[0x50 / 4] & 0xFFU;
		if (as_nr >= PANTHOR_VGPU_MAX_AS)
			continue;

		static int s_coalesce_csg_flush = -1;
		if (s_coalesce_csg_flush < 0) {
			const char *e = getenv("VULKEND_COALESCE_CSG_FLUSH");
			s_coalesce_csg_flush = (e && e[0] == '0') ? 0 : 1;
		}
		static int s_defer_csg_flush = -1;
		if (s_defer_csg_flush < 0) {
			const char *dd = getenv("VULKEND_DEMAND_D2H");
			const char *as = getenv("VULKEND_ASYNC_SYNC");
			const char *df = getenv("PANTHOR_DEFER_CSG_FLUSH");
			const bool demand_on = (dd && dd[0] == '1');
			const bool async_on = !(as && as[0] == '0');
			/* v145: Default OFF — deferring CSG flush until syncobj_wait destroys CPU-GPU
			 * pipelining on RADV Renoir (+300 us/fr VK, +200 us/fr DX11). Opt-in via =1. */
			const bool defer_on = (df && df[0] == '1');
			s_defer_csg_flush = (demand_on && async_on && defer_on) ? 1 : 0;
		}
		const bool coalesce_csg_flush = (s_coalesce_csg_flush != 0);
		const bool defer_csg_flush = (s_defer_csg_flush != 0);
		bool csg_had_work = false;
		bool csg_had_gpu_ops = false;
		uint32_t last_gpu_slot = 0;
		for (int pass = 0; pass < 256; pass++) {
			bool pass_progress = false;
			for (uint32_t s = 0; s < 8U; s++) {
				uint32_t cs_in = base + 0x3000U + (g * 8U + s) * 0x200U;
				volatile uint32_t *cs_in_p = vgpu->as0_cs_in[g][s];
				if (!cs_in_p) {
					struct panthor_lpae_walk_result w_cs;
					if (!panthor_vgpu_translate_as(vgpu, 0, cs_in, &w_cs))
						continue;
					cs_in_p = (volatile uint32_t *)w_cs.host_va;
					if (as0_gen != 0ULL)
						vgpu->as0_cs_in[g][s] = cs_in_p;
				}
				uint32_t cs_req = cs_in_p[0];
				if ((cs_req & 7U) != 1U /* CS_STATE_START */)
					continue;
				uint32_t cs_db = (cs_in_p[1] >> 8) & 0xFFU;
				if (pass == 0 && !vgpu->cs_blocked[g][s] &&
				    filter_db != 0 && cs_db != 0 && cs_db != filter_db)
					continue;

				/* cs_in is 0x200-aligned inside a single 4 KiB page; read 64-bit ring fields directly. */
				uint32_t rb_size = cs_in_p[0x18 / 4];
				uint64_t rb_base   = *(const volatile uint64_t *)((const volatile uint8_t *)cs_in_p + 0x10U);
				uint64_t rb_in_va  = *(const volatile uint64_t *)((const volatile uint8_t *)cs_in_p + 0x30U);
				uint64_t rb_out_va = *(const volatile uint64_t *)((const volatile uint8_t *)cs_in_p + 0x38U);
				if (!rb_base || !rb_size || !rb_in_va || !rb_out_va)
					continue;

				/* ringbuf_input & ringbuf_output live in MCU FW VM (AS 0); ringbuf_base lives in user VM (AS as_nr). */
				volatile uint64_t *p_insert  = (vgpu->as0_rb_in_va[g][s] == rb_in_va) ? vgpu->as0_p_insert[g][s] : NULL;
				volatile uint64_t *p_extract = (vgpu->as0_rb_out_va[g][s] == rb_out_va) ? vgpu->as0_p_extract[g][s] : NULL;
				if (!p_insert || !p_extract) {
					struct panthor_lpae_walk_result w_rbin, w_rbout;
					if (!panthor_vgpu_translate_as(vgpu, 0, rb_in_va, &w_rbin) ||
					    !panthor_vgpu_translate_as(vgpu, 0, rb_out_va, &w_rbout))
						continue;
					p_insert  = (volatile uint64_t *)w_rbin.host_va;
					p_extract = (volatile uint64_t *)w_rbout.host_va;
					if (as0_gen != 0ULL) {
						vgpu->as0_rb_in_va[g][s] = rb_in_va;
						vgpu->as0_rb_out_va[g][s] = rb_out_va;
						vgpu->as0_p_insert[g][s] = p_insert;
						vgpu->as0_p_extract[g][s] = p_extract;
					}
				}
				uint64_t insert_val = *p_insert;
				uint64_t extract_val = *p_extract;
				bool was_blocked = vgpu->cs_blocked[g][s];
				if (!was_blocked && insert_val <= extract_val)
					continue;

				uint64_t cur = was_blocked ? vgpu->cs_pending_extract[g][s] : extract_val;
				uint64_t total_syncs = 0;
				bool still_blocked = false;
				pthread_mutex_unlock(&vgpu->lock);

				struct vgpu_csf_ctx ctx = { .vgpu = vgpu, .as_nr = as_nr, .db_id = cs_db };
				struct csffw_emu_state *emu = &vgpu->cs_emu[g][s];
				uint64_t prev_syncs = emu->stats.sync_ops;
				uint64_t prev_faults = emu->stats.fault_ops;
				uint64_t prev_gpu_ops = emu->stats.run_compute_ops +
							emu->stats.run_fragment_ops +
							emu->stats.run_tiler_idvs_ops +
							emu->stats.run_fullscreen_ops +
							emu->stats.run_compute_indirect_ops;
				emu->defer_ring_end_flush = coalesce_csg_flush;
				csffw_emu_set_va_translator(emu, vgpu_csf_translate_va_cb, &ctx);
				csffw_emu_set_page_lookup(emu, vgpu_csf_lookup_page_cb, &ctx);
				csffw_emu_set_mmu_fault_injector(emu, vgpu_csf_inject_mmu_fault_cb, &ctx);
				csffw_emu_set_gpu_run_hook(emu, vgpu_csf_gpu_run_hook, &ctx);
				static int s_csf_trace_env = -1;
				if (s_csf_trace_env < 0)
					s_csf_trace_env = (getenv("PANTHOR_EMU_CSF_TRACE") != NULL) ? 1 : 0;
				emu->trace_enabled = (mali_emu_log_get_level() >= MALI_EMU_LOG_VERBOSE ||
						      s_csf_trace_env != 0);
				emu->dump_group_id = g;
				emu->dump_slot_id = s;
				emu->as_nr = as_nr;
				mali_emu_log_printf(MALI_EMU_LOG_VERBOSE, MALI_EMU_CAT_CSF,
					"csf_kick kicker=panthor_vgpu g=%u s=%u as=%u rb=0x%llx size=%u extract=%llu insert=%llu",
					g, s, as_nr, (unsigned long long)rb_base, rb_size,
					(unsigned long long)extract_val, (unsigned long long)insert_val);
				mali_emu_log_backtrace(MALI_EMU_CAT_CSF, "panthor_vgpu_csf_kick", false);
				mali_emu_log_push_depth();

				const uint64_t t_csf0 = nterp_csf_bridge_trace_now_us ? nterp_csf_bridge_trace_now_us() : 0ULL;
				if (was_blocked) {
					csffw_emu_resume_ring(emu, 0, 262144U);
					if (emu->csi_state == CSFFW_CSI_BLOCKED_SYNC_WAIT) {
						still_blocked = true;
					} else {
						*p_extract = cur;
					}
				}

				if (!was_blocked && !still_blocked && cur < insert_val) {
					uint64_t ring_off = cur % rb_size;
					pthread_mutex_lock(&vgpu->lock);
					uint64_t chunk = vgpu_csf_next_job_chunk_len(vgpu, as_nr, rb_base, rb_size, cur, insert_val);
					pthread_mutex_unlock(&vgpu->lock);
					csffw_emu_execute_ring(emu, rb_base + ring_off, (size_t)chunk, 262144U);
					cur += chunk;
					if (emu->csi_state == CSFFW_CSI_BLOCKED_SYNC_WAIT) {
						still_blocked = true;
					} else {
						*p_extract = cur;
					}
				}
				const uint64_t t_csf1 = t_csf0 ? nterp_csf_bridge_trace_now_us() : 0ULL;
				if (t_csf0 && nterp_csf_bridge_trace_slice && t_csf1 >= t_csf0 && (t_csf1 - t_csf0) >= 20ULL) {
					nterp_csf_bridge_trace_slice("vgpu_csf_exec", "vgpu.csf", 3u,
								     t_csf0, t_csf1 - t_csf0,
								     "slot", (uint64_t)s,
								     "blocked", (uint64_t)(still_blocked ? 1 : 0));
				}

				emu->defer_ring_end_flush = false;
				uint64_t cur_gpu_ops = emu->stats.run_compute_ops +
						       emu->stats.run_fragment_ops +
						       emu->stats.run_tiler_idvs_ops +
						       emu->stats.run_fullscreen_ops +
						       emu->stats.run_compute_indirect_ops;
				if (cur_gpu_ops != prev_gpu_ops) {
					csg_had_gpu_ops = true;
					last_gpu_slot = s;
				}
				total_syncs = emu->stats.sync_ops - prev_syncs;
				uint64_t delta_faults = emu->stats.fault_ops - prev_faults;
				if (mali_emu_log_get_level() >= MALI_EMU_LOG_TRACE) {
					csffw_emu_dump_state(emu, "post_exec_trace");
					void *rb_host = vgpu_csf_translate_va_cb(rb_base + (extract_val % rb_size), 64, &ctx);
					if (rb_host)
						mali_emu_log_hexdump(MALI_EMU_LOG_TRACE, MALI_EMU_CAT_CSF,
							"csf_ring_slice", rb_base + (extract_val % rb_size), rb_host, 64);
				}
				mali_emu_log_pop_depth();
				mali_emu_log_printf(delta_faults ? MALI_EMU_LOG_ERROR : MALI_EMU_LOG_DEBUG,
					MALI_EMU_CAT_VGPU,
					"vgpu_csf g=%u s=%u extract=%llu->%llu syncs=%llu faults=%llu blocked=%d",
					g, s, (unsigned long long)extract_val, (unsigned long long)*p_extract,
					(unsigned long long)total_syncs, (unsigned long long)delta_faults,
					(int)still_blocked);

				pthread_mutex_lock(&vgpu->lock);
				vgpu->cs_blocked[g][s] = still_blocked;
				vgpu->cs_pending_extract[g][s] = cur;
				if (delta_faults > 0) {
					uint32_t cs_out = cs_in + 0x100U;
					uint32_t old_cs_ack = 0;
					vgpu_as0_read32_unlocked(vgpu, cs_out + 0x00, &old_cs_ack);
					vgpu_as0_write32_unlocked(vgpu, cs_out + 0x84, emu->fault_code ? emu->fault_code : 0x49U);
					vgpu_as0_write32_unlocked(vgpu, cs_out + 0x90, (uint32_t)(emu->fault_pc & 0xFFFFFFFFULL));
					vgpu_as0_write32_unlocked(vgpu, cs_out + 0x94, (uint32_t)(emu->fault_pc >> 32));
					vgpu_as0_write32_unlocked(vgpu, cs_out + 0x00, old_cs_ack ^ (1U << 30)); /* CS_FATAL */
					if (((csg_in_p[3] ^ csg_out_p[3]) & (1U << s)) == 0U)
						csg_out_p[3] ^= (1U << s); /* cs_irq_req */
					csg_had_work = true;
				}
				if (!still_blocked || total_syncs > 0) {
					vgpu->stats.csf_rings_executed++;
					vgpu->stats.csf_sync_ops += total_syncs;
					emit_equiv(vgpu, MALI_EQ_SYNC_SIGNAL, as_nr, g, s, *p_extract, total_syncs);
					csg_had_work = true;
					pass_progress = true;
				}
			}
			if (!pass_progress)
				break;
		}

		if (coalesce_csg_flush && csg_had_gpu_ops && !defer_csg_flush) {
			/* Flush all coalesced CS slots in this CSG pass as a single host VkCommandBuffer
			 * before raising CSG_SYNC_UPDATE IRQ to panthor_sched. */
			struct csffw_emu_state *flush_emu = &vgpu->cs_emu[g][last_gpu_slot];
			pthread_mutex_unlock(&vgpu->lock);
			struct vgpu_csf_ctx flush_ctx = { .vgpu = vgpu, .as_nr = as_nr, .db_id = 0 };
			csffw_emu_set_va_translator(flush_emu, vgpu_csf_translate_va_cb, &flush_ctx);
			csffw_emu_set_page_lookup(flush_emu, vgpu_csf_lookup_page_cb, &flush_ctx);
			csffw_emu_flush_deferred(flush_emu);
			pthread_mutex_lock(&vgpu->lock);
		}

		if (csg_had_work) {
			/*
			 * Toggle CSG_SYNC_UPDATE (BIT(28)) in csg_output->ack only when
			 * not already pending (req ^ ack == 0); a second toggle before
			 * panthor_sched acknowledges the first would XOR-cancel the IRQ.
			 */
			if (((csg_in_p[0] ^ csg_out_p[0]) & (1U << 28)) == 0U)
				csg_out_p[0] ^= (1U << 28);
			raise_irq_unlocked(vgpu, PANTHOR_IRQ_JOB, (1U << g));
		}
	}
}

static void panthor_sw_tlb_flush_hits_for_vgpu(const struct panthor_vgpu *vgpu);

static void *vgpu_mcu_thread_fn(void *arg)
{
	struct panthor_vgpu *vgpu = (struct panthor_vgpu *)arg;
	pthread_mutex_lock(&vgpu->lock);
	while (!vgpu->mcu_stop) {
		while (!vgpu->mcu_stop && vgpu->mcu_pending_dbs == 0)
			pthread_cond_wait(&vgpu->mcu_cond, &vgpu->lock);
		if (vgpu->mcu_stop)
			break;
		uint32_t dbs = vgpu->mcu_pending_dbs;
		vgpu->mcu_pending_dbs = 0;
		vgpu->mcu_busy = true;

		if (dbs & 1U) {
			vgpu_mcu_execute_active_csgs_unlocked(vgpu, 0);
		}
		for (uint32_t db = 1; db < PANTHOR_VGPU_MAX_DOORBELLS; db++) {
			if (!(dbs & (1U << db)))
				continue;
			if (!vgpu->cs_rings[db].attached) {
				vgpu_mcu_execute_active_csgs_unlocked(vgpu, db);
				continue;
			}
			struct vgpu_cs_ring ring = vgpu->cs_rings[db];
			pthread_mutex_unlock(&vgpu->lock);

			struct vgpu_csf_ctx ctx = { .vgpu = vgpu, .as_nr = ring.as_nr, .db_id = db };
			struct csffw_emu_state emu;
			csffw_emu_state_init(&emu);
			emu.as_nr = ring.as_nr;
			csffw_emu_set_va_translator(&emu, vgpu_csf_translate_va_cb, &ctx);
			csffw_emu_set_gpu_run_hook(&emu, vgpu_csf_gpu_run_hook, &ctx);
			csffw_emu_execute_ring(&emu, ring.ring_gpu_va, ring.ring_bytes, 262144U);

			pthread_mutex_lock(&vgpu->lock);
			vgpu->stats.csf_rings_executed++;
			vgpu->stats.csf_sync_ops += emu.stats.sync_ops;
			raise_irq_unlocked(vgpu, PANTHOR_IRQ_JOB, (1U << (db - 1)));
		}

		panthor_sw_tlb_flush_hits_for_vgpu(vgpu);
		uint64_t mmu_hits = __atomic_load_n(&vgpu->stats.tlb_hits, __ATOMIC_RELAXED);
		uint64_t mmu_misses = __atomic_load_n(&vgpu->stats.tlb_misses, __ATOMIC_RELAXED);
		uint64_t mmu_walks = __atomic_load_n(&vgpu->stats.lpae_walks, __ATOMIC_RELAXED);
		vgpu->mcu_busy = false;
		pthread_cond_broadcast(&vgpu->mcu_cond);
		if (nterp_csf_bridge_report_mmu_stats && (mmu_hits | mmu_misses | mmu_walks) != 0ULL) {
			pthread_mutex_unlock(&vgpu->lock);
			nterp_csf_bridge_report_mmu_stats(mmu_hits, mmu_misses, mmu_walks);
			pthread_mutex_lock(&vgpu->lock);
		}
	}
	pthread_mutex_unlock(&vgpu->lock);
	return NULL;
}

/* Domain 1 implementations */
static uint64_t vgpu_copy_from_user(void *dst, const void *src, size_t n)
{
	memcpy(dst, src, n);
	return 0;
}

static uint64_t vgpu_copy_to_user(void *dst, const void *src, size_t n)
{
	memcpy(dst, src, n);
	return 0;
}

static void *vgpu_kmalloc(void *ctx, size_t size, uint32_t gfp_flags)
{
	(void)ctx;
	void *p = malloc(size ? size : 1);
	if (p && (gfp_flags & 0x100U))
		memset(p, 0, size);
	return p;
}

static void vgpu_kfree(void *ctx, void *ptr)
{
	(void)ctx;
	free(ptr);
}

static void *vgpu_alloc_phys_pages(void *ctx, size_t nr_pages, uint64_t *out_gpa)
{
	(void)ctx;
	return ukshim_phys_alloc_pages(nr_pages, out_gpa);
}

static void vgpu_free_phys_pages(void *ctx, void *host_va, size_t nr_pages)
{
	(void)ctx;
	ukshim_phys_free_pages(host_va, nr_pages);
}

static uint64_t vgpu_ktime_get_ns(void *ctx)
{
	(void)ctx;
	return now_ns();
}

static int vgpu_request_firmware(void *ctx, const char *name,
				 const uint8_t **out_data, size_t *out_size)
{
	struct panthor_vgpu *vgpu = (struct panthor_vgpu *)ctx;
	char path[1024];
	const char *base = strrchr(name, '/');
	base = base ? base + 1 : name;
	snprintf(path, sizeof(path), "%s/%s", vgpu->firmware_dir, base);

	int fd = open(path, O_RDONLY);
	if (fd < 0)
		return -ENOENT;
	struct stat st;
	if (fstat(fd, &st) < 0 || st.st_size <= 0) {
		close(fd);
		return -EIO;
	}
	uint8_t *buf = (uint8_t *)malloc((size_t)st.st_size);
	if (!buf) {
		close(fd);
		return -ENOMEM;
	}
	ssize_t n = read(fd, buf, (size_t)st.st_size);
	close(fd);
	if (n != st.st_size) {
		free(buf);
		return -EIO;
	}
	*out_data = buf;
	*out_size = (size_t)st.st_size;
	return 0;
}

static void vgpu_release_firmware(void *ctx, const uint8_t *data)
{
	(void)ctx;
	free((void *)data);
}

/* Sprint 2 S2.2: Track BOs allocated from vulkend's unified FlatSlabPool
 * so vgpu_mem_bo_free() retires them via FIFO timeline-epoch deferred reclamation. */
struct vgpu_flat_bo_rec {
	void *host_va;
	uint64_t bo_id;
	uint64_t gpa;
	size_t size;
	struct vgpu_flat_bo_rec *next;
};
static pthread_mutex_t g_vgpu_flat_bo_mu = PTHREAD_MUTEX_INITIALIZER;
static struct vgpu_flat_bo_rec *g_vgpu_flat_bo_head = NULL;

static void vgpu_flat_bo_track(void *host_va, uint64_t bo_id, uint64_t gpa, size_t size)
{
	struct vgpu_flat_bo_rec *r = (struct vgpu_flat_bo_rec *)malloc(sizeof(*r));
	if (!r) return;
	r->host_va = host_va;
	r->bo_id = bo_id;
	r->gpa = gpa;
	r->size = size;
	pthread_mutex_lock(&g_vgpu_flat_bo_mu);
	r->next = g_vgpu_flat_bo_head;
	g_vgpu_flat_bo_head = r;
	pthread_mutex_unlock(&g_vgpu_flat_bo_mu);
}

static bool vgpu_flat_bo_untrack(void *host_va, uint64_t *out_bo_id, uint64_t *out_gpa, size_t *out_sz)
{
	pthread_mutex_lock(&g_vgpu_flat_bo_mu);
	struct vgpu_flat_bo_rec **pp = &g_vgpu_flat_bo_head;
	while (*pp) {
		if ((*pp)->host_va == host_va) {
			struct vgpu_flat_bo_rec *hit = *pp;
			*pp = hit->next;
			pthread_mutex_unlock(&g_vgpu_flat_bo_mu);
			if (out_bo_id) *out_bo_id = hit->bo_id;
			if (out_gpa) *out_gpa = hit->gpa;
			if (out_sz) *out_sz = hit->size;
			free(hit);
			return true;
		}
		pp = &(*pp)->next;
	}
	pthread_mutex_unlock(&g_vgpu_flat_bo_mu);
	return false;
}

/* Domain 2 implementations */
static int vgpu_mem_bo_alloc(void *ctx, size_t size, uint32_t flags,
			     int *out_memfd, void **out_host_va,
			     uint64_t *out_gpa)
{
	(void)ctx; (void)flags;
	size_t aligned = (size + UKSHIM_PAGE_SIZE - 1) & UKSHIM_PAGE_MASK;
	size_t nr_pages = aligned >> UKSHIM_PAGE_SHIFT;

	/* Prefer the shared ukshim_phys_arena slab so BO allocations do not consume
	 * one process file descriptor per BO (avoiding EMFILE under ulimit -n 1024). */
	uint64_t slab_gpa = 0;
	void *slab_va = ukshim_phys_alloc_pages(nr_pages, &slab_gpa);
	if (slab_va && slab_gpa) {
		*out_memfd = -1;
		*out_host_va = slab_va;
		*out_gpa = slab_gpa;
		return 0;
	}

	/* Sprint 2 S2.2: In Relaxed MMU mode, allocate overflow BOs from vulkend's
	 * unified 64 MiB memfd + Vulkan FlatSlabPool so guest mmap() and host
	 * VkBuffer share identical physical pages with zero H2D staging copies. */
	if (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED &&
	    nterp_csf_bridge_flat_bo_alloc) {
		uint64_t fbo_id = 0ULL;
		void *fva = NULL;
		int fmemfd = -1;
		size_t foff = 0;
		uint64_t fbda = 0ULL;
		if (nterp_csf_bridge_flat_bo_alloc(aligned, &fbo_id, &fva, &fmemfd, &foff, &fbda) == 0 && fva) {
			uint64_t fgpa = ukshim_phys_register_external(fva, aligned);
			if (fgpa) {
				vgpu_flat_bo_track(fva, fbo_id, fgpa, aligned);
				*out_memfd = -1;
				*out_host_va = fva;
				*out_gpa = fgpa;
				return 0;
			}
			if (nterp_csf_bridge_flat_bo_retire)
				(void)nterp_csf_bridge_flat_bo_retire(fbo_id);
		}
	}

	int fd = memfd_create("panthor_bo", MFD_CLOEXEC | MFD_ALLOW_SEALING);
	if (fd < 0)
		fd = memfd_create("panthor_bo", MFD_CLOEXEC);
	if (fd < 0)
		return -errno;
	if (ftruncate(fd, (off_t)aligned) < 0) {
		int err = -errno;
		close(fd);
		return err;
	}
	(void)fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK);
	void *va = mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (va == MAP_FAILED) {
		int err = -errno;
		close(fd);
		return err;
	}
	uint64_t gpa = ukshim_phys_register_external(va, aligned);
	if (!gpa) {
		munmap(va, aligned);
		close(fd);
		return -ENOMEM;
	}
	*out_memfd = fd;
	*out_host_va = va;
	*out_gpa = gpa;
	return 0;
}

static void vgpu_mem_bo_free(void *ctx, int memfd, void *host_va, size_t size)
{
	(void)ctx;
	size_t aligned = (size + UKSHIM_PAGE_SIZE - 1) & UKSHIM_PAGE_MASK;
	if (memfd < 0) {
		if (host_va) {
			uint64_t fbo_id = 0ULL, fgpa = 0ULL;
			size_t fsz = 0;
			if (vgpu_flat_bo_untrack(host_va, &fbo_id, &fgpa, &fsz)) {
				if (fgpa)
					ukshim_phys_unregister_external(fgpa, fsz);
				if (nterp_csf_bridge_flat_bo_retire)
					(void)nterp_csf_bridge_flat_bo_retire(fbo_id);
				return;
			}
			ukshim_phys_free_pages(host_va, aligned >> UKSHIM_PAGE_SHIFT);
		}
		return;
	}
	if (host_va) {
		uint64_t gpa = ukshim_virt_to_phys(host_va);
		if (gpa)
			ukshim_phys_unregister_external(gpa, aligned);
		munmap(host_va, aligned);
	}
	close(memfd);
}

struct vgpu_lpae_replay_run {
	uint32_t as_nr;
	uint64_t va;
	uint8_t *host_ptr;
	size_t size;
	uint32_t perms;
};

static void vgpu_lpae_replay_flush(struct vgpu_lpae_replay_run *run)
{
	if (run->size == 0 || !run->host_ptr)
		return;
	if (nterp_csf_bridge_notify_va_map) {
		nterp_csf_bridge_notify_va_map(run->as_nr, run->va, run->host_ptr,
					       run->size, run->perms);
	}
	run->size = 0;
	run->host_ptr = NULL;
}

static void vgpu_lpae_replay_emit_leaf(struct vgpu_lpae_replay_run *run,
				       uint64_t iova, uint64_t oa,
				       size_t leaf_size, uint64_t pte)
{
	uint8_t *host_va = (uint8_t *)ukshim_phys_to_virt(oa);
	if (!host_va)
		return;
	uint32_t perms = 1U; /* VULKEND_ACCESS_READ */
	if ((pte & (1ULL << 7)) == 0)
		perms |= 2U; /* VULKEND_ACCESS_WRITE */
	if ((pte & (1ULL << 54)) == 0)
		perms |= 4U; /* VULKEND_ACCESS_EXEC */

	if (run->size > 0 &&
	    iova == run->va + (uint64_t)run->size &&
	    host_va == run->host_ptr + run->size &&
	    perms == run->perms) {
		run->size += leaf_size;
		return;
	}
	vgpu_lpae_replay_flush(run);
	run->va = iova;
	run->host_ptr = host_va;
	run->size = leaf_size;
	run->perms = perms;
}

static void vgpu_lpae_replay_walk_level(struct vgpu_lpae_replay_run *run,
					uint64_t table_gpa, int level,
					uint64_t base_iova)
{
	uint64_t *table = (uint64_t *)ukshim_phys_to_virt(table_gpa);
	if (!table)
		return;
	const int shift = 39 - (level * 9);
	const uint64_t stride = 1ULL << shift;
	for (uint64_t idx = 0; idx < 512ULL; idx++) {
		uint64_t pte = table[idx];
		if ((pte & 0x1ULL) == 0)
			continue;
		uint64_t type = pte & 0x3ULL;
		uint64_t iova = base_iova | (idx << shift);
		if (level < 3 && type == 0x3ULL) {
			uint64_t next_gpa = pte & 0x0000FFFFFFFFF000ULL;
			if (next_gpa)
				vgpu_lpae_replay_walk_level(run, next_gpa, level + 1, iova);
		} else if (level < 3 && type == 0x1ULL) {
			uint64_t block_mask = ~(stride - 1ULL);
			uint64_t oa = pte & 0x0000FFFFFFFFF000ULL & block_mask;
			vgpu_lpae_replay_emit_leaf(run, iova, oa, (size_t)stride, pte);
		} else if (level == 3 && type == 0x3ULL) {
			uint64_t oa = pte & 0x0000FFFFFFFFF000ULL;
			vgpu_lpae_replay_emit_leaf(run, iova, oa, 4096U, pte);
		}
	}
}

static void vgpu_flat_replay_cb(uint32_t as_nr, uint64_t va_start,
				void *host_ptr, size_t size_bytes,
				uint32_t perm_flags, void *user_data)
{
	(void)user_data;
	if (nterp_csf_bridge_notify_va_map && host_ptr && size_bytes > 0U)
		nterp_csf_bridge_notify_va_map(as_nr, va_start, host_ptr, size_bytes, perm_flags);
}

static void vgpu_replay_lpae_to_gpu_pt(uint32_t as_nr, uint64_t pgd_gpa)
{
	if (!nterp_csf_bridge_notify_va_map || pgd_gpa == 0ULL)
		return;
	if (panthor_is_flat_ttbr(pgd_gpa)) {
		panthor_flat_ttbr_replay(pgd_gpa, as_nr, vgpu_flat_replay_cb, NULL);
		return;
	}
	struct vgpu_lpae_replay_run run;
	memset(&run, 0, sizeof(run));
	run.as_nr = as_nr;
	vgpu_lpae_replay_walk_level(&run, pgd_gpa & 0x0000FFFFFFFFF000ULL, 0, 0ULL);
	vgpu_lpae_replay_flush(&run);
}

static void vgpu_mmu_as_notify(void *ctx, uint32_t as_nr,
			       enum panthor_mmu_as_op op,
			       uint64_t transtab, uint64_t transcfg,
			       uint64_t memattr, uint64_t lockaddr)
{
	struct panthor_vgpu *vgpu = (struct panthor_vgpu *)ctx;
	if (op == PANTHOR_MMU_AS_UPDATE)
		vgpu->stats.as_updates++;
	else if (op == PANTHOR_MMU_AS_FLUSH_PT || op == PANTHOR_MMU_AS_FLUSH_MEM)
		vgpu->stats.as_flushes++;
	if (nterp_csf_bridge_invalidate_tlb)
		nterp_csf_bridge_invalidate_tlb();
	emit_equiv(vgpu, MALI_EQ_AS_UPDATE, as_nr, (uint64_t)op,
		   transtab, transcfg, lockaddr);
	(void)memattr;
}

/* Domain 3: MMIO read/write & IRQ registration */
static uint32_t vgpu_mmio_read32(void *ctx, uint32_t reg)
{
	struct panthor_vgpu *vgpu = (struct panthor_vgpu *)ctx;
	uint32_t val = 0;

	pthread_mutex_lock(&vgpu->lock);
	vgpu->stats.mmio_reads++;

	if (reg >= REG_MMU_AS_BASE && reg < REG_MMU_AS_END) {
		uint32_t as = (reg - REG_MMU_AS_BASE) >> 6;
		uint32_t off = (reg - REG_MMU_AS_BASE) & 0x3FU;
		if (as < PANTHOR_VGPU_MAX_AS) {
			switch (off) {
			case 0x00: val = (uint32_t)vgpu->as[as].transtab; break;
			case 0x04: val = (uint32_t)(vgpu->as[as].transtab >> 32); break;
			case 0x08: val = (uint32_t)vgpu->as[as].memattr; break;
			case 0x0C: val = (uint32_t)(vgpu->as[as].memattr >> 32); break;
			case 0x10: val = (uint32_t)vgpu->as[as].lockaddr; break;
			case 0x14: val = (uint32_t)(vgpu->as[as].lockaddr >> 32); break;
			case 0x28: val = vgpu->as[as].status; break;
			case 0x30: val = (uint32_t)vgpu->as[as].transcfg; break;
			case 0x34: val = (uint32_t)(vgpu->as[as].transcfg >> 32); break;
			default: val = 0; break;
			}
		}
		pthread_mutex_unlock(&vgpu->lock);
		return val;
	}

	switch (reg) {
	case REG_GPU_ID:                val = vgpu->gpu_id; break;
	case REG_GPU_L2_FEATURES:       val = vgpu->l2_features; break;
	case REG_GPU_CORE_FEATURES:     val = 4U; break;
	case REG_GPU_REVID:             val = 0U; break;
	case REG_GPU_TEXTURE_FEAT0:     val = 0xC1FE001EU; break;
	case REG_GPU_TEXTURE_FEAT1:     val = 0x00000003U; break;
	case REG_GPU_TEXTURE_FEAT2:     val = 0x9F81FFFFU; break;
	case REG_GPU_TEXTURE_FEAT3:     val = 0U; break;
	case REG_GPU_TILER_FEATURES:    val = vgpu->tiler_features; break;
	case REG_GPU_MEM_FEATURES:      val = vgpu->mem_features; break;
	case REG_GPU_MMU_FEATURES:      val = vgpu->mmu_features; break;
	case REG_GPU_AS_PRESENT:        val = vgpu->as_present; break;
	case REG_GPU_CSF_ID:            val = vgpu->csf_id; break;
	case REG_GPU_FEATURES_LO:       val = (uint32_t)vgpu->gpu_features; break;
	case REG_GPU_FEATURES_HI:       val = (uint32_t)(vgpu->gpu_features >> 32); break;
	case REG_GPU_TIMESTAMP_LO:      val = (uint32_t)((now_ns() / 1000ULL) * 26ULL); break;
	case REG_GPU_TIMESTAMP_HI:      val = (uint32_t)(((now_ns() / 1000ULL) * 26ULL) >> 32); break;
	case REG_GPU_THREAD_MAX_TH:     val = 2048U; break;
	case REG_GPU_THREAD_MAX_WG:     val = 1024U; break;
	case REG_GPU_THREAD_MAX_BAR:    val = 1024U; break;
	case REG_GPU_THREAD_FEATURES:   val = 0x0A040400U; break;
	case REG_GPU_SHADER_PRESENT_LO: val = (uint32_t)vgpu->shader_present; break;
	case REG_GPU_SHADER_PRESENT_HI: val = (uint32_t)(vgpu->shader_present >> 32); break;
	case REG_GPU_TILER_PRESENT_LO:  val = (uint32_t)vgpu->tiler_present; break;
	case REG_GPU_TILER_PRESENT_HI:  val = (uint32_t)(vgpu->tiler_present >> 32); break;
	case REG_GPU_L2_PRESENT_LO:     val = (uint32_t)vgpu->l2_present; break;
	case REG_GPU_L2_PRESENT_HI:     val = (uint32_t)(vgpu->l2_present >> 32); break;
	case REG_SHADER_READY_LO:       val = (uint32_t)vgpu->shader_present; break;
	case REG_TILER_READY_LO:        val = (uint32_t)vgpu->tiler_present; break;
	case REG_L2_READY_LO:           val = (uint32_t)vgpu->l2_ready; break;
	case REG_L2_READY_HI:           val = (uint32_t)(vgpu->l2_ready >> 32); break;
	case REG_L2_PWRTRANS_LO:        val = 0; break;
	case REG_GPU_COHERENCY_FEAT:    val = vgpu->coherency_features; break;
	case REG_GPU_COHERENCY_ENABLE:  val = vgpu->coherency_enable; break;
	case REG_GPU_INT_RAWSTAT:       val = vgpu->irqs[PANTHOR_IRQ_GPU].rawstat; break;
	case REG_GPU_INT_MASK:          val = vgpu->irqs[PANTHOR_IRQ_GPU].mask; break;
	case REG_GPU_INT_STAT:          val = vgpu->irqs[PANTHOR_IRQ_GPU].rawstat & vgpu->irqs[PANTHOR_IRQ_GPU].mask; break;
	case REG_JOB_INT_RAWSTAT:       val = vgpu->irqs[PANTHOR_IRQ_JOB].rawstat; break;
	case REG_JOB_INT_MASK:          val = vgpu->irqs[PANTHOR_IRQ_JOB].mask; break;
	case REG_JOB_INT_STAT:          val = vgpu->irqs[PANTHOR_IRQ_JOB].rawstat & vgpu->irqs[PANTHOR_IRQ_JOB].mask; break;
	case REG_MMU_INT_RAWSTAT:       val = vgpu->irqs[PANTHOR_IRQ_MMU].rawstat; break;
	case REG_MMU_INT_MASK:          val = vgpu->irqs[PANTHOR_IRQ_MMU].mask; break;
	case REG_MMU_INT_STAT:          val = vgpu->irqs[PANTHOR_IRQ_MMU].rawstat & vgpu->irqs[PANTHOR_IRQ_MMU].mask; break;
	case REG_MCU_CONTROL:           val = vgpu->mcu_control; break;
	case REG_MCU_STATUS:            val = vgpu->mcu_status; break;
	case REG_CSF_LATEST_FLUSH_ID:   val = vgpu->latest_flush_id; break;
	default:                        val = 0; break;
	}

	pthread_mutex_unlock(&vgpu->lock);
	return val;
}


/* Virtual CSF MCU shared-section layout inside AS 0 (0x04000000..0x0400C000). */
#define VGPU_FW_SHARED_VA         0x04000000U
#define VGPU_FW_GLB_INPUT_OFF     0x0200U
#define VGPU_FW_GLB_OUTPUT_OFF    0x0400U
#define VGPU_FW_CSG_CTRL_OFF      0x1000U
#define VGPU_FW_CSG_STRIDE        0x0400U
#define VGPU_FW_CSG_COUNT         4U
#define VGPU_FW_CS_CTRL_OFF       0x0040U
#define VGPU_FW_CS_STRIDE         0x0040U
#define VGPU_FW_CS_PER_CSG        8U
#define VGPU_FW_CSG_IO_BASE       0x2000U
#define VGPU_FW_CS_IO_BASE        0x3000U
#define VGPU_FW_IFACE_VER_1_1_0   ((1U << 24) | (1U << 16) | 0U)

static bool vgpu_as0_write32_unlocked(struct panthor_vgpu *vgpu, uint32_t mcu_va, uint32_t val)
{
	struct panthor_lpae_walk_result w;
	if (!panthor_vgpu_translate_as(vgpu, 0, (uint64_t)mcu_va, &w))
		return false;
	*(volatile uint32_t *)w.host_va = val;
	return true;
}

static bool vgpu_as0_read32_unlocked(struct panthor_vgpu *vgpu, uint32_t mcu_va, uint32_t *out)
{
	struct panthor_lpae_walk_result w;
	if (!panthor_vgpu_translate_as(vgpu, 0, (uint64_t)mcu_va, &w))
		return false;
	*out = *(volatile uint32_t *)w.host_va;
	return true;
}

/*
 * Populate panthor_fw_global_control_iface, csg_control_iface[0..3], and
 * cs_control_iface[0..3][0..7] directly through AS 0's real 4-level LPAE
 * page tables mapped by unmodified panthor_fw.c + panthor_mmu.c.
 */
static void vgpu_mcu_init_shared_ifaces_unlocked(struct panthor_vgpu *vgpu)
{
	if (!vgpu->as[0].transtab)
		return;

	uint32_t base = VGPU_FW_SHARED_VA;
	/* Global control interface at offset 0x0000 */
	if (!vgpu_as0_write32_unlocked(vgpu, base + 0x00, VGPU_FW_IFACE_VER_1_1_0))
		return;
	vgpu_as0_write32_unlocked(vgpu, base + 0x04, 0U); /* features */
	vgpu_as0_write32_unlocked(vgpu, base + 0x08, base + VGPU_FW_GLB_INPUT_OFF);
	vgpu_as0_write32_unlocked(vgpu, base + 0x0C, base + VGPU_FW_GLB_OUTPUT_OFF);
	vgpu_as0_write32_unlocked(vgpu, base + 0x10, VGPU_FW_CSG_COUNT);
	vgpu_as0_write32_unlocked(vgpu, base + 0x14, VGPU_FW_CSG_STRIDE);
	vgpu_as0_write32_unlocked(vgpu, base + 0x18, 0x1000U); /* perfcnt_size */
	vgpu_as0_write32_unlocked(vgpu, base + 0x1C, 0U);      /* instr_features */

	/* Reset global input/output ack state */
	vgpu_as0_write32_unlocked(vgpu, base + VGPU_FW_GLB_OUTPUT_OFF + 0x00, 0U);
	vgpu_as0_write32_unlocked(vgpu, base + VGPU_FW_GLB_OUTPUT_OFF + 0x08, 0U);
	vgpu_as0_write32_unlocked(vgpu, base + VGPU_FW_GLB_OUTPUT_OFF + 0x10, 0U);

	for (uint32_t g = 0; g < VGPU_FW_CSG_COUNT; g++) {
		uint32_t csg_ctrl = base + VGPU_FW_CSG_CTRL_OFF + g * VGPU_FW_CSG_STRIDE;
		uint32_t csg_in   = base + VGPU_FW_CSG_IO_BASE + g * 0x200U;
		uint32_t csg_out  = csg_in + 0x100U;
		vgpu_as0_write32_unlocked(vgpu, csg_ctrl + 0x00, 0U); /* features */
		vgpu_as0_write32_unlocked(vgpu, csg_ctrl + 0x04, csg_in);
		vgpu_as0_write32_unlocked(vgpu, csg_ctrl + 0x08, csg_out);
		vgpu_as0_write32_unlocked(vgpu, csg_ctrl + 0x0C, 4096U); /* suspend_size */
		vgpu_as0_write32_unlocked(vgpu, csg_ctrl + 0x10, 4096U); /* protm_suspend_size */
		vgpu_as0_write32_unlocked(vgpu, csg_ctrl + 0x14, VGPU_FW_CS_PER_CSG);
		vgpu_as0_write32_unlocked(vgpu, csg_ctrl + 0x18, VGPU_FW_CS_STRIDE);

		for (uint32_t s = 0; s < VGPU_FW_CS_PER_CSG; s++) {
			uint32_t cs_ctrl = csg_ctrl + VGPU_FW_CS_CTRL_OFF + s * VGPU_FW_CS_STRIDE;
			uint32_t cs_in   = base + VGPU_FW_CS_IO_BASE + (g * VGPU_FW_CS_PER_CSG + s) * 0x200U;
			uint32_t cs_out  = cs_in + 0x100U;
			/* 96 work regs (95), 8 scoreboards, COMPUTE|FRAGMENT|TILER */
			uint32_t cs_feat = 95U | (8U << 8) | (1U << 16) | (1U << 17) | (1U << 18);
			vgpu_as0_write32_unlocked(vgpu, cs_ctrl + 0x00, cs_feat);
			vgpu_as0_write32_unlocked(vgpu, cs_ctrl + 0x04, cs_in);
			vgpu_as0_write32_unlocked(vgpu, cs_ctrl + 0x08, cs_out);
		}
	}
}

static void vgpu_mcu_handle_glb_doorbell_unlocked(struct panthor_vgpu *vgpu)
{
	if (!vgpu->as[0].transtab)
		return;
	uint32_t base = VGPU_FW_SHARED_VA;
	uint32_t req = 0, db_req = 0;
	if (!vgpu_as0_read32_unlocked(vgpu, base + VGPU_FW_GLB_INPUT_OFF + 0x00, &req))
		return;
	vgpu_as0_read32_unlocked(vgpu, base + VGPU_FW_GLB_INPUT_OFF + 0x08, &db_req);

	/* Acknowledge global requests (GLB_CFG_ALLOC_EN, timers, GLB_PING, GLB_HALT, GLB_IDLE_EN). */
	vgpu_as0_write32_unlocked(vgpu, base + VGPU_FW_GLB_OUTPUT_OFF + 0x00, req);
	vgpu_as0_write32_unlocked(vgpu, base + VGPU_FW_GLB_OUTPUT_OFF + 0x08, db_req);

	if (req & 1U /* GLB_HALT */) {
		vgpu_as0_write32_unlocked(vgpu, base + VGPU_FW_GLB_OUTPUT_OFF + 0x10, 0U);
		vgpu->mcu_status = 2U; /* MCU_STATUS_HALT */
	}

	/* Acknowledge any pending CSG/CS requests across all virtual CSG slots. */
	for (uint32_t g = 0; g < VGPU_FW_CSG_COUNT; g++) {
		uint32_t csg_in  = base + VGPU_FW_CSG_IO_BASE + g * 0x200U;
		uint32_t csg_out = csg_in + 0x100U;
		uint32_t csg_req = 0, csg_db = 0;
		if (vgpu_as0_read32_unlocked(vgpu, csg_in + 0x00, &csg_req)) {
			uint32_t old_ack = 0;
			vgpu_as0_read32_unlocked(vgpu, csg_out + 0x00, &old_ack);
			vgpu_as0_write32_unlocked(vgpu, csg_out + 0x00, (old_ack & 0xF0000000U) | (csg_req & 0x0FFFFFFFU));
		}
		if (vgpu_as0_read32_unlocked(vgpu, csg_in + 0x08, &csg_db)) {
			vgpu_as0_write32_unlocked(vgpu, csg_out + 0x08, csg_db);
		}
		for (uint32_t s = 0; s < VGPU_FW_CS_PER_CSG; s++) {
			uint32_t cs_in  = base + VGPU_FW_CS_IO_BASE + (g * VGPU_FW_CS_PER_CSG + s) * 0x200U;
			uint32_t cs_out = cs_in + 0x100U;
			uint32_t cs_req = 0;
			if (vgpu_as0_read32_unlocked(vgpu, cs_in + 0x00, &cs_req)) {
				uint32_t old_cs_ack = 0;
				vgpu_as0_read32_unlocked(vgpu, cs_out + 0x00, &old_cs_ack);
				vgpu_as0_write32_unlocked(vgpu, cs_out + 0x00, (old_cs_ack & 0xFC000000U) | (cs_req & 0x03FFFFFFU));
			}
		}
	}

	vgpu->mcu_pending_dbs |= 1U;
	pthread_cond_signal(&vgpu->mcu_cond);
	emit_equiv(vgpu, MALI_EQ_CSG_CONFIG, 0, req, db_req, 0, 0);
	raise_irq_unlocked(vgpu, PANTHOR_IRQ_JOB, (1U << 31));
}

enum vgpu_as_tlb_action {
	VGPU_TLB_NO_FLUSH = 0,
	VGPU_TLB_FLUSH_AS = 1,
};

/*
 * Explicit Mali Valhall/CSF MMU AS_COMMAND state machine.
 *
 * Every legal AS_COMMAND value (0..5) is handled explicitly rather than via
 * negated magic-number checks, and unknown/reserved commands or LOCK/UNLOCK
 * protocol violations fail loudly (stderr + stats counter; abort() when
 * PANTHOR_STRICT_AS_CONTRACT=1).
 *
 * Hardware contract reference:
 *   - panfrost_regs.h:295 / panthor_mmu.c:1806-1835:
 *     Drivers update live page tables using:
 *       AS_LOCKADDR -> AS_COMMAND_LOCK -> modify PTEs -> AS_COMMAND_UNLOCK
 *     AS_COMMAND_UNLOCK atomically unlocks the region AND issues a flush-region
 *     command to all MMUs; skipping TLB invalidation on UNLOCK leaves stale PTEs!
 */
static bool vgpu_handle_as_command_locked(struct panthor_vgpu *vgpu,
					  uint32_t as,
					  uint32_t raw_cmd,
					  bool *need_unmap_all,
					  bool *need_replay,
					  uint64_t *replay_pgd)
{
	enum vgpu_as_tlb_action tlb_action = VGPU_TLB_FLUSH_AS;
	bool notify_abi = false;
	const char *strict_env = getenv("PANTHOR_STRICT_AS_CONTRACT");
	const bool strict_contract = (strict_env && strict_env[0] == '1');

	vgpu->as[as].status = 0; /* Synchronous completion */

	switch ((enum panthor_mmu_as_op)raw_cmd) {
	case PANTHOR_MMU_AS_NOP:
		tlb_action = VGPU_TLB_NO_FLUSH;
		notify_abi = false;
		break;

	case PANTHOR_MMU_AS_LOCK:
		if (vgpu->as[as].region_locked) {
			vgpu->stats.as_cmd_contract_warnings++;
			fprintf(stderr,
				"[panthor_vgpu] WARNING: AS %u received nested AS_COMMAND_LOCK "
				"(prev lockaddr=0x%llx, new lockaddr=0x%llx)\n",
				as,
				(unsigned long long)vgpu->as[as].locked_lockaddr,
				(unsigned long long)vgpu->as[as].lockaddr);
			if (strict_contract)
				abort();
		}
		vgpu->as[as].region_locked = true;
		vgpu->as[as].locked_lockaddr = vgpu->as[as].lockaddr;
		tlb_action = VGPU_TLB_NO_FLUSH;
		notify_abi = true;
		break;

	case PANTHOR_MMU_AS_UNLOCK:
		if (!vgpu->as[as].region_locked) {
			vgpu->stats.as_cmd_contract_warnings++;
			fprintf(stderr,
				"[panthor_vgpu] WARNING: AS %u received AS_COMMAND_UNLOCK without "
				"prior AS_COMMAND_LOCK (lockaddr=0x%llx)\n",
				as, (unsigned long long)vgpu->as[as].lockaddr);
			if (strict_contract)
				abort();
		}
		vgpu->as[as].region_locked = false;
		vgpu->as[as].locked_lockaddr = 0ULL;
		/* Mali hardware contract: UNLOCK atomically issues a region flush. */
		tlb_action = VGPU_TLB_FLUSH_AS;
		notify_abi = true;
		break;

	case PANTHOR_MMU_AS_UPDATE: {
		vgpu->as[as].region_locked = false;
		vgpu->as[as].locked_lockaddr = 0ULL;
		tlb_action = VGPU_TLB_FLUSH_AS;
		notify_abi = true;
		if (as > 0U) {
			const uint64_t pgd = vgpu->as[as].transtab & 0x0000FFFFFFFFF000ULL;
			const bool now_mapped =
				((vgpu->as[as].transcfg & 0xFULL) != 1ULL) && (pgd != 0ULL);
			if (now_mapped != vgpu->as[as].synced_mapped ||
			    (now_mapped && pgd != vgpu->as[as].synced_transtab)) {
				*need_unmap_all = vgpu->as[as].synced_mapped;
				*need_replay = now_mapped;
				*replay_pgd = pgd;
				vgpu->as[as].synced_mapped = now_mapped;
				vgpu->as[as].synced_transtab = now_mapped ? pgd : 0ULL;
			}
		}
		break;
	}

	case PANTHOR_MMU_AS_FLUSH_PT:
	case PANTHOR_MMU_AS_FLUSH_MEM:
		tlb_action = VGPU_TLB_FLUSH_AS;
		notify_abi = true;
		break;

	default:
		vgpu->stats.as_cmd_invalid++;
		fprintf(stderr,
			"[panthor_vgpu] ERROR: AS %u received invalid/unknown AS_COMMAND=0x%x "
			"(expected 0..5); defensively invalidating TLB\n",
			as, raw_cmd);
		/* Fail-safe: defensively invalidate TLB; fail-loud in strict mode. */
		tlb_action = VGPU_TLB_FLUSH_AS;
		notify_abi = false;
		if (strict_contract)
			abort();
		break;
	}

	if (tlb_action == VGPU_TLB_FLUSH_AS)
		__atomic_fetch_add(&vgpu->as[as].tlb_gen, 1ULL, __ATOMIC_RELEASE);

	return notify_abi;
}

static void vgpu_mmio_write32(void *ctx, uint32_t reg, uint32_t val)
{
	struct panthor_vgpu *vgpu = (struct panthor_vgpu *)ctx;

	pthread_mutex_lock(&vgpu->lock);
	vgpu->stats.mmio_writes++;

	if (reg >= REG_MMU_AS_BASE && reg < REG_MMU_AS_END) {
		uint32_t as = (reg - REG_MMU_AS_BASE) >> 6;
		uint32_t off = (reg - REG_MMU_AS_BASE) & 0x3FU;
		if (as < PANTHOR_VGPU_MAX_AS) {
			switch (off) {
			case 0x00:
				vgpu->as[as].transtab = (vgpu->as[as].transtab & 0xFFFFFFFF00000000ULL) | val;
				__atomic_fetch_add(&vgpu->as[as].tlb_gen, 1ULL, __ATOMIC_RELEASE);
				break;
			case 0x04:
				vgpu->as[as].transtab = (vgpu->as[as].transtab & 0x00000000FFFFFFFFULL) | ((uint64_t)val << 32);
				__atomic_fetch_add(&vgpu->as[as].tlb_gen, 1ULL, __ATOMIC_RELEASE);
				break;
			case 0x08:
				vgpu->as[as].memattr = (vgpu->as[as].memattr & 0xFFFFFFFF00000000ULL) | val;
				break;
			case 0x0C:
				vgpu->as[as].memattr = (vgpu->as[as].memattr & 0x00000000FFFFFFFFULL) | ((uint64_t)val << 32);
				break;
			case 0x10:
				vgpu->as[as].lockaddr = (vgpu->as[as].lockaddr & 0xFFFFFFFF00000000ULL) | val;
				break;
			case 0x14:
				vgpu->as[as].lockaddr = (vgpu->as[as].lockaddr & 0x00000000FFFFFFFFULL) | ((uint64_t)val << 32);
				break;
			case 0x30:
				vgpu->as[as].transcfg = (vgpu->as[as].transcfg & 0xFFFFFFFF00000000ULL) | val;
				__atomic_fetch_add(&vgpu->as[as].tlb_gen, 1ULL, __ATOMIC_RELEASE);
				break;
			case 0x34:
				vgpu->as[as].transcfg = (vgpu->as[as].transcfg & 0x00000000FFFFFFFFULL) | ((uint64_t)val << 32);
				__atomic_fetch_add(&vgpu->as[as].tlb_gen, 1ULL, __ATOMIC_RELEASE);
				break;
			case 0x18: /* AS_COMMAND */ {
				bool need_unmap_all = false;
				bool need_replay = false;
				uint64_t replay_pgd = 0ULL;
				const bool notify_abi = vgpu_handle_as_command_locked(
					vgpu, as, val, &need_unmap_all, &need_replay, &replay_pgd);
				if (notify_abi && vgpu->abi.mmu_as_notify) {
					vgpu->abi.mmu_as_notify(vgpu, as,
								(enum panthor_mmu_as_op)val,
								vgpu->as[as].transtab,
								vgpu->as[as].transcfg,
								vgpu->as[as].memattr,
								vgpu->as[as].lockaddr);
				}
				pthread_mutex_unlock(&vgpu->lock);
				/* Replay outside vgpu->lock to preserve lock order
				 * (vulkend/bridge mutex -> vgpu->lock on fault injection). */
				if (need_unmap_all && nterp_csf_bridge_notify_va_unmap)
					nterp_csf_bridge_notify_va_unmap(as, 0ULL, SIZE_MAX);
				if (need_replay && nterp_csf_bridge_notify_va_map)
					vgpu_replay_lpae_to_gpu_pt(as, replay_pgd);
				return;
			}
			default:
				break;
			}
		}
		pthread_mutex_unlock(&vgpu->lock);
		return;
	}

	if (reg >= REG_CSF_DOORBELL_BASE) {
		uint32_t db_id = (reg - REG_CSF_DOORBELL_BASE) >> 16;
		vgpu->stats.doorbells_rung++;
		emit_equiv(vgpu, MALI_EQ_CS_KICK, db_id, val, 0, 0, 0);
		if (db_id == 0) {
			vgpu_mcu_handle_glb_doorbell_unlocked(vgpu);
		} else if (db_id >= 1 && db_id < PANTHOR_VGPU_MAX_DOORBELLS) {
			vgpu->mcu_pending_dbs |= (1U << db_id);
			pthread_cond_signal(&vgpu->mcu_cond);
		}
		pthread_mutex_unlock(&vgpu->lock);
		return;
	}

	switch (reg) {
	case REG_GPU_INT_CLEAR:
		vgpu->irqs[PANTHOR_IRQ_GPU].rawstat &= ~val;
		break;
	case REG_GPU_INT_MASK:
		vgpu->irqs[PANTHOR_IRQ_GPU].mask = val;
		if (vgpu->irqs[PANTHOR_IRQ_GPU].rawstat & val) {
			vgpu->irq_pending_lines |= (1U << PANTHOR_IRQ_GPU);
			pthread_cond_signal(&vgpu->irq_cond);
		}
		break;
	case REG_JOB_INT_CLEAR:
		vgpu->irqs[PANTHOR_IRQ_JOB].rawstat &= ~val;
		break;
	case REG_JOB_INT_MASK:
		vgpu->irqs[PANTHOR_IRQ_JOB].mask = val;
		if (vgpu->irqs[PANTHOR_IRQ_JOB].rawstat & val) {
			vgpu->irq_pending_lines |= (1U << PANTHOR_IRQ_JOB);
			pthread_cond_signal(&vgpu->irq_cond);
		}
		break;
	case REG_MMU_INT_CLEAR:
		vgpu->irqs[PANTHOR_IRQ_MMU].rawstat &= ~val;
		break;
	case REG_MMU_INT_MASK:
		vgpu->irqs[PANTHOR_IRQ_MMU].mask = val;
		if (vgpu->irqs[PANTHOR_IRQ_MMU].rawstat & val) {
			vgpu->irq_pending_lines |= (1U << PANTHOR_IRQ_MMU);
			pthread_cond_signal(&vgpu->irq_cond);
		}
		break;
	case REG_GPU_COHERENCY_ENABLE:
		vgpu->coherency_enable = val;
		break;
	case REG_L2_PWRON_LO:
		vgpu->l2_ready |= ((uint64_t)val & vgpu->l2_present);
		vgpu->stats.l2_power_ons++;
		emit_equiv(vgpu, MALI_EQ_L2_POWER, 0, 1, vgpu->l2_ready, 0, 0);
		raise_irq_unlocked(vgpu, PANTHOR_IRQ_GPU, GPU_IRQ_POWER_CHANGED_ALL);
		break;
	case REG_L2_PWROFF_LO:
		vgpu->l2_ready &= ~(uint64_t)val;
		vgpu->stats.l2_power_offs++;
		emit_equiv(vgpu, MALI_EQ_L2_POWER, 0, 0, vgpu->l2_ready, 0, 0);
		raise_irq_unlocked(vgpu, PANTHOR_IRQ_GPU, GPU_IRQ_POWER_CHANGED_ALL);
		break;
	case REG_GPU_CMD:
		if (val == GPU_CMD_SOFT_RESET || val == GPU_CMD_HARD_RESET) {
			for (uint32_t _a = 0; _a < PANTHOR_VGPU_MAX_AS; _a++)
				__atomic_fetch_add(&vgpu->as[_a].tlb_gen, 1ULL, __ATOMIC_RELEASE);
			vgpu->stats.soft_resets++;
			vgpu->latest_flush_id++;
			emit_equiv(vgpu, MALI_EQ_HW_RESET, 0, val, 0, 0, 0);
			raise_irq_unlocked(vgpu, PANTHOR_IRQ_GPU, GPU_IRQ_RESET_COMPLETED);
		} else if ((val & 0xFFU) == 4U) {
			vgpu->latest_flush_id++;
			raise_irq_unlocked(vgpu, PANTHOR_IRQ_GPU, GPU_IRQ_CLEAN_CACHES_DONE);
		}
		break;
	case REG_MCU_CONTROL:
		vgpu->mcu_control = val;
		if (val == 2U /* MCU_CONTROL_AUTO */ || val == 1U) {
			vgpu_mcu_init_shared_ifaces_unlocked(vgpu);
			vgpu->mcu_status = 1U; /* MCU_STATUS_ENABLED */
			vgpu->stats.mcu_boots++;
			raise_irq_unlocked(vgpu, PANTHOR_IRQ_JOB, (1U << 31));
		} else if (val == 0U) {
			vgpu->mcu_status = 0U; /* MCU_STATUS_DISABLED */
		}
		break;
	default:
		break;
	}

	pthread_mutex_unlock(&vgpu->lock);
}

static int vgpu_irq_register(void *ctx, enum panthor_irq_line line,
			     panthor_irq_handler_fn handler, void *irq_data)
{
	struct panthor_vgpu *vgpu = (struct panthor_vgpu *)ctx;
	if (line >= PANTHOR_IRQ_COUNT)
		return -EINVAL;
	pthread_mutex_lock(&vgpu->lock);
	vgpu->irqs[line].handler = handler;
	vgpu->irqs[line].data = irq_data;
	pthread_mutex_unlock(&vgpu->lock);
	return 0;
}

static void vgpu_execute_shader_default(const struct valhall_shader_desc *spd)
{
	(void)spd;
}

struct panthor_vgpu *panthor_vgpu_create(enum panthor_hw_profile profile,
					 const char *firmware_dir,
					 const struct mali_equiv_sink *equiv)
{
	struct panthor_vgpu *vgpu = (struct panthor_vgpu *)calloc(1, sizeof(*vgpu));
	if (!vgpu)
		return NULL;

	pthread_mutex_init(&vgpu->lock, NULL);
	pthread_cond_init(&vgpu->irq_cond, NULL);
	if (pthread_create(&vgpu->irq_thread, NULL, vgpu_irq_thread_fn, vgpu) == 0)
		vgpu->irq_thread_started = true;
	pthread_cond_init(&vgpu->mcu_cond, NULL);
	if (pthread_create(&vgpu->mcu_thread, NULL, vgpu_mcu_thread_fn, vgpu) == 0)
		vgpu->mcu_thread_started = true;
	vgpu->profile = profile;
	vgpu->equiv = equiv;
	vgpu->latest_flush_id = 1;
	for (uint32_t _a = 0; _a < PANTHOR_VGPU_MAX_AS; _a++)
		vgpu->as[_a].tlb_gen = 1ULL;
	const uint8_t csf_max_regs =
		(profile == PANTHOR_PROFILE_G720_V12 || profile == PANTHOR_PROFILE_G725_V13)
			? CSFFW_MAX_REGS_MAX : CSFFW_MAX_REGS_DEFAULT;
	for (uint32_t g = 0; g < 4; g++) {
		for (uint32_t sc = 0; sc < 8; sc++) {
			csffw_emu_state_init(&vgpu->cs_emu[g][sc]);
			vgpu->cs_emu[g][sc].max_regs = csf_max_regs;
		}
	}
	static uint64_t g_next_vgpu_id = 0;
	vgpu->vgpu_id = __atomic_add_fetch(&g_next_vgpu_id, 1ULL, __ATOMIC_RELAXED);
	if (firmware_dir)
		snprintf(vgpu->firmware_dir, sizeof(vgpu->firmware_dir), "%s", firmware_dir);

	switch (profile) {
	case PANTHOR_PROFILE_RK3588_G610:
		/* Arch 10.8, prod_major=7 (Mali-G610 MC4) */
		vgpu->gpu_id = (10U << 28) | (8U << 24) | (7U << 16);
		vgpu->shader_present = 0x0FULL;
		break;
	case PANTHOR_PROFILE_G720_V12:
		/* Arch 12.8, prod_major=0 (Mali-G720 MC7) */
		vgpu->gpu_id = (12U << 28) | (8U << 24) | (0U << 16);
		vgpu->shader_present = 0x7FULL;
		break;
	case PANTHOR_PROFILE_G725_V13:
		/* Arch 13.8, prod_major=0 (Mali-G725 MC7) */
		vgpu->gpu_id = (13U << 28) | (8U << 24) | (0U << 16);
		vgpu->shader_present = 0x7FULL;
		break;
	case PANTHOR_PROFILE_HUSKY_G715:
	default:
		/* Arch 11.8, prod_major=2 (Mali-G715 MC7, Husky) */
		vgpu->gpu_id = (11U << 28) | (8U << 24) | (2U << 16);
		vgpu->shader_present = 0x7FULL;
		break;
	}
	vgpu->l2_present = 0x1ULL;
	vgpu->tiler_present = 0x1ULL;
	vgpu->gpu_features = 0;

	vgpu->l2_features = 0x07130206U;       /* 64B line, 4-way, 512KiB L2, 128-bit bus (Audit S-11) */
	vgpu->tiler_features = 0x00000809U;    /* 512B hierarchy, 8 levels */
	vgpu->mem_features = 0x1U;             /* GROUPS_L2_COHERENT */
	vgpu->mmu_features = (40U << 8) | 48U; /* PA_BITS=40, VA_BITS=48 */
	vgpu->as_present = 0xFFU;              /* 8 address spaces (AS 0..7) */
	vgpu->csf_id = (1U << 24) | (3U << 16) | (8U << 8) | 8U;
	vgpu->coherency_features = 0x1U;

	vgpu->abi.backend_ctx = vgpu;
	vgpu->abi.backing_mode = PANTHOR_BACKING_MEMFD;
	vgpu->abi.companion_drm_fd = -1;
	vgpu->abi.equiv = equiv;
	vgpu->abi.os_copy_from_user = vgpu_copy_from_user;
	vgpu->abi.os_copy_to_user = vgpu_copy_to_user;
	vgpu->abi.os_kmalloc = vgpu_kmalloc;
	vgpu->abi.os_kfree = vgpu_kfree;
	vgpu->abi.os_alloc_phys_pages = vgpu_alloc_phys_pages;
	vgpu->abi.os_free_phys_pages = vgpu_free_phys_pages;
	vgpu->abi.os_ktime_get_ns = vgpu_ktime_get_ns;
	vgpu->abi.os_request_firmware = vgpu_request_firmware;
	vgpu->abi.os_release_firmware = vgpu_release_firmware;
	vgpu->abi.mem_bo_alloc = vgpu_mem_bo_alloc;
	vgpu->abi.mem_bo_free = vgpu_mem_bo_free;
	vgpu->abi.mmu_as_notify = vgpu_mmu_as_notify;
	vgpu->abi.hw_mmio_read32 = vgpu_mmio_read32;
	vgpu->abi.hw_mmio_write32 = vgpu_mmio_write32;
	vgpu->abi.hw_irq_register = vgpu_irq_register;
	vgpu->abi.isa2spirv_execute_shader = vgpu_execute_shader_default;

	ukshim_phys_arena_init();
	emit_equiv(vgpu, MALI_EQ_HW_INIT, 0, vgpu->gpu_id, vgpu->mmu_features,
		   vgpu->shader_present, vgpu->as_present);
	return vgpu;
}

void panthor_vgpu_destroy(struct panthor_vgpu *vgpu)
{
	if (!vgpu)
		return;
	if (vgpu->mcu_thread_started) {
		pthread_mutex_lock(&vgpu->lock);
		vgpu->mcu_stop = true;
		pthread_cond_broadcast(&vgpu->mcu_cond);
		pthread_mutex_unlock(&vgpu->lock);
		pthread_join(vgpu->mcu_thread, NULL);
	}
	pthread_cond_destroy(&vgpu->mcu_cond);
	if (vgpu->irq_thread_started) {
		pthread_mutex_lock(&vgpu->lock);
		vgpu->irq_stop = true;
		pthread_cond_broadcast(&vgpu->irq_cond);
		pthread_mutex_unlock(&vgpu->lock);
		pthread_join(vgpu->irq_thread, NULL);
	}
	pthread_cond_destroy(&vgpu->irq_cond);
	pthread_mutex_destroy(&vgpu->lock);
	free(vgpu);
}

const struct panthor_host_abi *panthor_vgpu_get_abi(struct panthor_vgpu *vgpu)
{
	return vgpu ? &vgpu->abi : NULL;
}

void panthor_vgpu_get_stats(const struct panthor_vgpu *vgpu,
			    struct panthor_vgpu_stats *out)
{
	if (!vgpu || !out)
		return;
	panthor_sw_tlb_flush_hits_for_vgpu(vgpu);
	*out = vgpu->stats;
	out->tlb_hits = __atomic_load_n(&vgpu->stats.tlb_hits, __ATOMIC_RELAXED);
	out->tlb_misses = __atomic_load_n(&vgpu->stats.tlb_misses, __ATOMIC_RELAXED);
	out->lpae_walks = __atomic_load_n(&vgpu->stats.lpae_walks, __ATOMIC_RELAXED);
}

/*
 * Genuine 4-level ARMv8 4 KiB LPAE Stage-1 page-table walker.
 * Walks the exact raw PTEs emitted by unmodified `drivers/iommu/io-pgtable-arm.c`.
 */
bool panthor_vgpu_walk_lpae_48bit(uint64_t pgd_gpa, uint64_t iova,
				  struct panthor_lpae_walk_result *out)
{
	if (!out)
		return false;
	memset(out, 0, sizeof(*out));

	uint64_t table_gpa = pgd_gpa & 0x0000FFFFFFFFF000ULL;
	if (!table_gpa)
		return false;

	for (int level = 0; level < 4; level++) {
		uint64_t *table = (uint64_t *)ukshim_phys_to_virt(table_gpa);
		if (!table)
			return false;

		int shift = 39 - (level * 9);
		uint64_t idx = (iova >> shift) & 0x1FFULL;
		uint64_t pte = table[idx];
		uint64_t type = pte & 0x3ULL;

		if ((pte & 0x1ULL) == 0)
			return false;

		if (level < 3 && type == 0x3ULL) {
			/* Table descriptor -> descend to next level. */
			table_gpa = pte & 0x0000FFFFFFFFF000ULL;
			continue;
		}

		if (level < 3 && type == 0x1ULL) {
			/* Block descriptor (L1 = 1 GiB, L2 = 2 MiB). */
			uint64_t block_size = 1ULL << shift;
			uint64_t block_mask = ~(block_size - 1ULL);
			uint64_t oa = (pte & 0x0000FFFFFFFFF000ULL & block_mask) |
				      (iova & (block_size - 1ULL));
			out->valid = true;
			out->level = level;
			out->gpa = oa;
			out->host_va = ukshim_phys_to_virt(oa);
			out->raw_pte = pte;
			out->page_size = (uint32_t)block_size;
			return out->host_va != NULL;
		}

		if (level == 3 && type == 0x3ULL) {
			/* L3 4 KiB page descriptor. */
			uint64_t oa = (pte & 0x0000FFFFFFFFF000ULL) | (iova & 0xFFFULL);
			out->valid = true;
			out->level = 3;
			out->gpa = oa;
			out->host_va = ukshim_phys_to_virt(oa);
			out->raw_pte = pte;
			out->page_size = 4096U;
			return out->host_va != NULL;
		}
		return false;
	}
	return false;
}

/* v226 P8.8: Multi-level, huge-page-aware, heap-allocated per-thread software TLB
 * for panthor_vgpu_translate_as().
 *
 * Hierarchy (allocated lazily on the heap per thread via pthread_key_create to keep
 * static TLS at 8 bytes for LD_PRELOAD/dlopen safety):
 *  - L0: 1-entry MRU translation cache supporting arbitrary power-of-two page_size
 *        (4 KiB, 2 MiB, 1 GiB) with zero hashing on sequential/clustered accesses.
 *  - L1-2M: 16-entry fully-associative 2 MiB L2 block TLB (32 MiB coverage) so a
 *        single 2 MiB block never causes 512 separate 4 KiB LPAE walks.
 *  - L1-4K: 4096-set x 4-way set-associative 4 KiB TLB (16,384 entries = 64 MiB
 *        working set), eliminating the 4 MiB direct-mapped thrashing seen in v225.
 *
 * Keyed by (vgpu_id, as_nr, tlb_gen, aligned_va); invalidated in O(1) whenever
 * AS_COMMAND, AS_TRANSTAB, AS_TRANSCFG, or GPU soft/hard reset bumps
 * vgpu->as[as_nr].tlb_gen. Only positive (valid) translations are cached.
 * Hit accounting is batched per thread (flushed every 64 hits, on miss, on
 * panthor_vgpu_get_stats(), and at CSF doorbell completion) without storing any
 * raw panthor_vgpu pointer in TLS. */
#define PANTHOR_SW_TLB_4K_SETS   4096U
#define PANTHOR_SW_TLB_4K_WAYS   4U
#define PANTHOR_SW_TLB_2M_ENTRIES 16U
#define PANTHOR_SW_TLB_2M_SIZE   0x200000U
#define PANTHOR_SW_TLB_2M_MASK   (~((uint64_t)PANTHOR_SW_TLB_2M_SIZE - 1ULL))
#define PANTHOR_SW_TLB_HIT_BATCH 64ULL

struct panthor_sw_tlb_entry {
	uint64_t vgpu_id;
	uint64_t tlb_gen;
	uint64_t page_va;
	uint64_t page_mask;
	uint64_t gpa_page;
	uint8_t *host_page;
	uint64_t raw_pte;
	uint32_t as_nr;
	uint32_t page_size;
	int level;
};

struct panthor_sw_tlb_state {
	struct panthor_sw_tlb_entry l0;
	struct panthor_sw_tlb_entry l1_2m[PANTHOR_SW_TLB_2M_ENTRIES];
	struct panthor_sw_tlb_entry l1_4k[PANTHOR_SW_TLB_4K_SETS][PANTHOR_SW_TLB_4K_WAYS];
	uint8_t rr_4k[PANTHOR_SW_TLB_4K_SETS];
	uint32_t rr_2m;
	uint64_t pending_vgpu_id;
	uint64_t pending_hits;
};

static pthread_key_t g_sw_tlb_key;
static pthread_once_t g_sw_tlb_key_once = PTHREAD_ONCE_INIT;
static _Thread_local struct panthor_sw_tlb_state *g_sw_tlb_tls = NULL;

static void panthor_sw_tlb_tls_destroy(void *ptr)
{
	free(ptr);
}

static void panthor_sw_tlb_init_key(void)
{
	pthread_key_create(&g_sw_tlb_key, panthor_sw_tlb_tls_destroy);
}

static inline struct panthor_sw_tlb_state *panthor_sw_tlb_get_tls(void)
{
	struct panthor_sw_tlb_state *tls = g_sw_tlb_tls;
	if (__builtin_expect(tls != NULL, 1))
		return tls;
	pthread_once(&g_sw_tlb_key_once, panthor_sw_tlb_init_key);
	tls = (struct panthor_sw_tlb_state *)calloc(1, sizeof(*tls));
	if (!tls)
		return NULL;
	g_sw_tlb_tls = tls;
	pthread_setspecific(g_sw_tlb_key, tls);
	return tls;
}

static void panthor_sw_tlb_flush_hits_for_vgpu(const struct panthor_vgpu *vgpu)
{
	struct panthor_sw_tlb_state *tls = g_sw_tlb_tls;
	if (!tls || !vgpu || tls->pending_hits == 0ULL)
		return;
	if (tls->pending_vgpu_id == vgpu->vgpu_id) {
		__atomic_fetch_add(&((struct panthor_vgpu *)vgpu)->stats.tlb_hits,
				   tls->pending_hits, __ATOMIC_RELAXED);
		tls->pending_hits = 0ULL;
	}
}

static inline void panthor_sw_tlb_record_hit(struct panthor_sw_tlb_state *tls,
					     const struct panthor_vgpu *vgpu)
{
	if (__builtin_expect(tls->pending_vgpu_id == vgpu->vgpu_id, 1)) {
		uint64_t n = ++tls->pending_hits;
		if (__builtin_expect(n >= PANTHOR_SW_TLB_HIT_BATCH, 0)) {
			__atomic_fetch_add(&((struct panthor_vgpu *)vgpu)->stats.tlb_hits,
					   n, __ATOMIC_RELAXED);
			tls->pending_hits = 0ULL;
		}
	} else {
		/* Different vgpu on this thread: commit immediately without risking UAF on prior vgpu. */
		__atomic_fetch_add(&((struct panthor_vgpu *)vgpu)->stats.tlb_hits,
				   1ULL, __ATOMIC_RELAXED);
		if (tls->pending_hits == 0ULL)
			tls->pending_vgpu_id = vgpu->vgpu_id;
	}
}

static inline uint32_t panthor_sw_tlb_4k_set(uint64_t page_va, uint32_t as_nr)
{
	uint64_t pfn = page_va >> 12;
	uint64_t h = pfn ^ ((pfn >> 12) * 0x9E3779B9ULL) ^ ((uint64_t)as_nr * 37ULL);
	return (uint32_t)(h & (PANTHOR_SW_TLB_4K_SETS - 1U));
}

bool panthor_vgpu_translate_as(const struct panthor_vgpu *vgpu, uint32_t as_nr,
			       uint64_t gpu_va,
			       struct panthor_lpae_walk_result *out)
{
	if (!vgpu || as_nr >= PANTHOR_VGPU_MAX_AS || !out)
		return false;
	/* Reject unmapped address space (AS_TRANSCFG_ADRMODE_UNMAPPED == 1, Audit S-16). */
	if ((vgpu->as[as_nr].transcfg & 0xFULL) == 1ULL)
		return false;

	/* Relaxed ("API-Directed") MMU fast path: bypass 4-level LPAE & SW TLB! */
	if (panthor_is_flat_ttbr(vgpu->as[as_nr].transtab)) {
		const bool ok = panthor_flat_ttbr_translate(vgpu->as[as_nr].transtab, gpu_va, out);
		if (ok) {
			struct panthor_sw_tlb_state *tls = panthor_sw_tlb_get_tls();
			if (__builtin_expect(tls != NULL, 1))
				panthor_sw_tlb_record_hit(tls, vgpu);
			else
				__atomic_fetch_add(&((struct panthor_vgpu *)vgpu)->stats.tlb_hits, 1ULL, __ATOMIC_RELAXED);
		} else {
			__atomic_fetch_add(&((struct panthor_vgpu *)vgpu)->stats.tlb_misses, 1ULL, __ATOMIC_RELAXED);
		}
		return ok;
	}

	const uint64_t gen = __atomic_load_n(&vgpu->as[as_nr].tlb_gen, __ATOMIC_ACQUIRE);
	const uint64_t vid = vgpu->vgpu_id;
	struct panthor_sw_tlb_state *tls = panthor_sw_tlb_get_tls();

	if (__builtin_expect(tls != NULL && gen != 0ULL, 1)) {
		/* 1. L0 1-entry MRU hit check (handles 4 KiB, 2 MiB, and 1 GiB blocks). */
		struct panthor_sw_tlb_entry *l0 = &tls->l0;
		if (l0->tlb_gen == gen && l0->vgpu_id == vid && l0->as_nr == as_nr &&
		    (gpu_va & l0->page_mask) == l0->page_va) {
			const uint64_t off = gpu_va & ~l0->page_mask;
			out->valid = true;
			out->level = l0->level;
			out->gpa = l0->gpa_page + off;
			out->host_va = l0->host_page + off;
			out->raw_pte = l0->raw_pte;
			out->page_size = l0->page_size;
			panthor_sw_tlb_record_hit(tls, vgpu);
			return true;
		}

		/* 2. L1 4 KiB 4-way set-associative lookup (64 MiB coverage). */
		const uint64_t page_va = gpu_va & ~0xFFFULL;
		const uint64_t page_off = gpu_va & 0xFFFULL;
		const uint32_t set_idx = panthor_sw_tlb_4k_set(page_va, as_nr);
		struct panthor_sw_tlb_entry *ways = tls->l1_4k[set_idx];
		for (uint32_t w = 0; w < PANTHOR_SW_TLB_4K_WAYS; w++) {
			struct panthor_sw_tlb_entry *e = &ways[w];
			if (e->tlb_gen == gen && e->vgpu_id == vid &&
			    e->as_nr == as_nr && e->page_va == page_va) {
				out->valid = true;
				out->level = e->level;
				out->gpa = e->gpa_page + page_off;
				out->host_va = e->host_page + page_off;
				out->raw_pte = e->raw_pte;
				out->page_size = e->page_size;
				*l0 = *e;
				panthor_sw_tlb_record_hit(tls, vgpu);
				return true;
			}
		}

		/* 3. L1 2 MiB fully-associative huge-page lookup (32 MiB coverage). */
		const uint64_t va_2m = gpu_va & PANTHOR_SW_TLB_2M_MASK;
		for (uint32_t i = 0; i < PANTHOR_SW_TLB_2M_ENTRIES; i++) {
			struct panthor_sw_tlb_entry *e = &tls->l1_2m[i];
			if (e->tlb_gen == gen && e->vgpu_id == vid &&
			    e->as_nr == as_nr && e->page_va == va_2m) {
				const uint64_t off_2m = gpu_va & ~PANTHOR_SW_TLB_2M_MASK;
				out->valid = true;
				out->level = e->level;
				out->gpa = e->gpa_page + off_2m;
				out->host_va = e->host_page + off_2m;
				out->raw_pte = e->raw_pte;
				out->page_size = e->page_size;
				*l0 = *e;
				panthor_sw_tlb_record_hit(tls, vgpu);
				return true;
			}
		}

		panthor_sw_tlb_flush_hits_for_vgpu(vgpu);
	}

	__atomic_fetch_add(&((struct panthor_vgpu *)vgpu)->stats.tlb_misses, 1ULL, __ATOMIC_RELAXED);
	__atomic_fetch_add(&((struct panthor_vgpu *)vgpu)->stats.lpae_walks, 1ULL, __ATOMIC_RELAXED);
	if (!panthor_vgpu_walk_lpae_48bit(vgpu->as[as_nr].transtab, gpu_va, out))
		return false;

	if (tls && gen != 0ULL && out->valid && out->host_va != NULL && out->page_size >= 4096U) {
		const uint64_t pmask = ~((uint64_t)out->page_size - 1ULL);
		const uint64_t poff = gpu_va & ~pmask;
		struct panthor_sw_tlb_entry filled;
		filled.vgpu_id = vid;
		filled.tlb_gen = gen;
		filled.page_va = gpu_va & pmask;
		filled.page_mask = pmask;
		filled.gpa_page = out->gpa - poff;
		filled.host_page = (uint8_t *)out->host_va - poff;
		filled.raw_pte = out->raw_pte;
		filled.as_nr = as_nr;
		filled.page_size = out->page_size;
		filled.level = out->level;

		tls->l0 = filled;
		if (out->page_size == PANTHOR_SW_TLB_2M_SIZE) {
			uint32_t victim = tls->rr_2m++ & (PANTHOR_SW_TLB_2M_ENTRIES - 1U);
			for (uint32_t i = 0; i < PANTHOR_SW_TLB_2M_ENTRIES; i++) {
				struct panthor_sw_tlb_entry *e = &tls->l1_2m[i];
				if (e->tlb_gen != gen || e->vgpu_id != vid || e->as_nr != as_nr) {
					victim = i;
					break;
				}
			}
			tls->l1_2m[victim] = filled;
		} else if (out->page_size == 4096U) {
			const uint32_t set_idx = panthor_sw_tlb_4k_set(filled.page_va, as_nr);
			struct panthor_sw_tlb_entry *ways = tls->l1_4k[set_idx];
			uint32_t victim = (uint32_t)(tls->rr_4k[set_idx]++ & (PANTHOR_SW_TLB_4K_WAYS - 1U));
			for (uint32_t w = 0; w < PANTHOR_SW_TLB_4K_WAYS; w++) {
				struct panthor_sw_tlb_entry *e = &ways[w];
				if (e->tlb_gen != gen || e->vgpu_id != vid || e->as_nr != as_nr) {
					victim = w;
					break;
				}
			}
			ways[victim] = filled;
		}
	}
	return true;
}

/* Canonical JSONL equivalence recorder */
struct mali_equiv_recorder {
	FILE *fp;
	size_t count;
	struct mali_equiv_sink sink;
};

static const char *equiv_kind_name(enum mali_equiv_event_kind kind)
{
	switch (kind) {
	case MALI_EQ_HW_INIT:     return "HW_INIT";
	case MALI_EQ_HW_RESET:    return "HW_RESET";
	case MALI_EQ_L2_POWER:    return "L2_POWER";
	case MALI_EQ_VM_MAP:      return "VM_MAP";
	case MALI_EQ_VM_UNMAP:    return "VM_UNMAP";
	case MALI_EQ_AS_UPDATE:   return "AS_UPDATE";
	case MALI_EQ_CSG_CONFIG:  return "CSG_CONFIG";
	case MALI_EQ_CS_KICK:     return "CS_KICK";
	case MALI_EQ_SHADER_EXEC: return "SHADER_EXEC";
	case MALI_EQ_TILER_HEAP:  return "TILER_HEAP";
	case MALI_EQ_SYNC_SIGNAL: return "SYNC_SIGNAL";
	default:                  return "UNKNOWN";
	}
}

static void recorder_emit(void *ctx, const struct mali_equiv_event *ev)
{
	struct mali_equiv_recorder *rec = (struct mali_equiv_recorder *)ctx;
	rec->count++;
	if (rec->fp) {
		fprintf(rec->fp,
			"{\"seq\":%llu,\"kind\":\"%s\",\"as\":%u,"
			"\"arg0\":%llu,\"arg1\":%llu,\"arg2\":%llu,\"arg3\":%llu}\n",
			(unsigned long long)ev->seq, equiv_kind_name(ev->kind),
			ev->vm_or_as_id,
			(unsigned long long)ev->arg0, (unsigned long long)ev->arg1,
			(unsigned long long)ev->arg2, (unsigned long long)ev->arg3);
		fflush(rec->fp);
	}
}

struct mali_equiv_recorder *mali_equiv_recorder_create(const char *jsonl_path)
{
	struct mali_equiv_recorder *rec =
		(struct mali_equiv_recorder *)calloc(1, sizeof(*rec));
	if (!rec)
		return NULL;
	if (jsonl_path)
		rec->fp = fopen(jsonl_path, "w");
	rec->sink.ctx = rec;
	rec->sink.emit = recorder_emit;
	return rec;
}

void mali_equiv_recorder_destroy(struct mali_equiv_recorder *rec)
{
	if (!rec)
		return;
	if (rec->fp)
		fclose(rec->fp);
	free(rec);
}

const struct mali_equiv_sink *mali_equiv_recorder_sink(
	struct mali_equiv_recorder *rec)
{
	return rec ? &rec->sink : NULL;
}

size_t mali_equiv_recorder_count(const struct mali_equiv_recorder *rec)
{
	return rec ? rec->count : 0;
}

void panthor_vgpu_set_shader_executor(
	struct panthor_vgpu *vgpu,
	void (*fn)(const struct valhall_shader_desc *spd))
{
	if (!vgpu)
		return;
	pthread_mutex_lock(&vgpu->lock);
	vgpu->abi.isa2spirv_execute_shader = fn ? fn : vgpu_execute_shader_default;
	pthread_mutex_unlock(&vgpu->lock);
}

int panthor_vgpu_attach_cs_ring(struct panthor_vgpu *vgpu, uint32_t db_id,
				uint32_t as_nr, uint64_t ring_gpu_va,
				size_t ring_bytes)
{
	if (!vgpu || db_id == 0 || db_id >= PANTHOR_VGPU_MAX_DOORBELLS ||
	    as_nr >= PANTHOR_VGPU_MAX_AS)
		return -EINVAL;
	pthread_mutex_lock(&vgpu->lock);
	vgpu->cs_rings[db_id].attached = true;
	vgpu->cs_rings[db_id].as_nr = as_nr;
	vgpu->cs_rings[db_id].ring_gpu_va = ring_gpu_va;
	vgpu->cs_rings[db_id].ring_bytes = ring_bytes;
	pthread_mutex_unlock(&vgpu->lock);
	return 0;
}

bool panthor_vgpu_wait_mcu_idle(struct panthor_vgpu *vgpu, uint32_t timeout_ms)
{
	if (!vgpu)
		return false;
	struct timespec ts;
	clock_gettime(CLOCK_REALTIME, &ts);
	ts.tv_sec += timeout_ms / 1000;
	ts.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
	if (ts.tv_nsec >= 1000000000L) {
		ts.tv_sec++;
		ts.tv_nsec -= 1000000000L;
	}
	pthread_mutex_lock(&vgpu->lock);
	bool idle = true;
	while (vgpu->mcu_pending_dbs != 0 || vgpu->mcu_busy) {
		if (pthread_cond_timedwait(&vgpu->mcu_cond, &vgpu->lock, &ts) == ETIMEDOUT) {
			idle = (vgpu->mcu_pending_dbs == 0 && !vgpu->mcu_busy);
			break;
		}
	}
	pthread_mutex_unlock(&vgpu->lock);
	return idle;
}
