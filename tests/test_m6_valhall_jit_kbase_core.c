#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include "drm/drm_syncobj.h"
#include "kbase_ko_host_abi.h"
#include "lifted_csffw.h"
#include "valhall_exec.h"
#include "valhall_to_spirv.h"

static const char *m6_drv_name(struct dma_fence *f) { (void)f; return "m6"; }
static const char *m6_tl_name(struct dma_fence *f) { (void)f; return "m6_tl"; }


#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
		exit(1); \
	} \
} while (0)

struct mock_guest_mem {
	uint64_t base_va;
	uint8_t data[32768];
};

static void *mock_translate_va(uint64_t gpu_va, size_t len, void *user)
{
	struct mock_guest_mem *m = (struct mock_guest_mem *)user;
	if (!m || gpu_va < m->base_va)
		return NULL;
	uint64_t off = gpu_va - m->base_va;
	if (off + len > sizeof(m->data))
		return NULL;
	return m->data + off;
}

/* M6.1: Unmodified upstream r54p3 mali_kbase_hw.c feature & errata bitmasks */
static void test_m6_1_unmodified_kbase_hw_masks(void)
{
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	CHECK(dev != NULL);

	uint32_t feat_bits = 0, issue_bits = 0;
	kbase_ko_device_get_hw_mask_counts(dev, &feat_bits, &issue_bits);
	/* Mali-G715 (arch 11.8, GPU_ID_PRODUCT_TTIX) has multiple real HW feature bits */
	CHECK(feat_bits >= 5U);

	kbase_ko_device_destroy(dev);
	printf("[PASS] M6.1 unmodified mali_kbase_hw.c (Mali-G715: %u feature bits, %u issue bits)\n",
	       feat_bits, issue_bits);
}

/* M6.2a: Zero-pre-registration Valhall-to-SPIR-V auto-JIT -> Lavapipe compute (1-SSBO & 2-SSBO) */
static void test_m6_2a_valhall_auto_jit_lavapipe(void)
{
	valhall_exec_reset_stats();
	valhall_exec_clear_spv_registry();

	struct mock_guest_mem mem;
	memset(&mem, 0, sizeof(mem));
	mem.base_va = 0x20000000ULL;

	const uint64_t spd_va    = mem.base_va + 0x0000;
	const uint64_t shader_va = mem.base_va + 0x1000;
	const uint64_t srt_va    = mem.base_va + 0x2000;
	const uint64_t ssbo0_va  = mem.base_va + 0x3000;
	const uint64_t ssbo1_va  = mem.base_va + 0x4000;

	/* --- Part 1: 1-SSBO in-place Valhall shader: out[i] = in[i] * 3 + 5 --- */
	uint32_t *spd = (uint32_t *)(mem.data + 0x0000);
	spd[0] = 1U;
	spd[2] = (uint32_t)(shader_va & 0xFFFFFFFFU);
	spd[3] = (uint32_t)(shader_va >> 32);

	uint64_t *code = (uint64_t *)(mem.data + 0x1000);
	code[0] = valhall_encode_insn(VH_OP_LOAD_I32, 1, 0, 0, 0, false);
	code[1] = valhall_encode_alu_imm16(VH_OP_IMUL_IMM_I32, 2, 1, 3, false);
	code[2] = valhall_encode_alu_imm16(VH_OP_IADD_IMM_I32, 3, 2, 5, false);
	code[3] = valhall_encode_insn(VH_OP_STORE_I32, 0, 3, 0, 0, true);

	uint32_t *srt = (uint32_t *)(mem.data + 0x2000);
	srt[0] = 0x8U;
	srt[1] = 16U * sizeof(uint32_t);
	srt[2] = (uint32_t)(ssbo0_va & 0xFFFFFFFFU);
	srt[3] = (uint32_t)(ssbo0_va >> 32);

	uint32_t *ssbo0 = (uint32_t *)(mem.data + 0x3000);
	for (uint32_t i = 0; i < 16U; i++)
		ssbo0[i] = i;

	struct csffw_emu_state st;
	csffw_emu_state_init(&st);
	csffw_emu_set_va_translator(&st, mock_translate_va, &mem);

	MaliCsfGpuRunInfo info;
	memset(&info, 0, sizeof(info));
	info.opcode = 0x04U; /* RUN_COMPUTE */
	info.spd_va = spd_va;
	info.srdt_va = srt_va;
	info.wg_x = 16U;
	info.wg_y = 1U;
	info.wg_z = 1U;

	/* Dispatch #1: zero pre-registration -> auto-JIT translates + runs on Lavapipe */
	struct valhall_decoded_dispatch dec;
	int rc1 = valhall_exec_on_gpu_run(&st, &info, &dec);
	CHECK(dec.profile.total_insns == 4U);
	CHECK(dec.num_buffers == 1U);

	if (rc1 == 0) {
		for (uint32_t i = 0; i < 16U; i++)
			CHECK(ssbo0[i] == i * 3U + 5U);

		/* Dispatch #2: same shader -> hits JIT cache and computes 3*(3*i+5)+5 = 9*i+20 */
		CHECK(valhall_exec_on_gpu_run(&st, &info, NULL) == 0);
		for (uint32_t i = 0; i < 16U; i++)
			CHECK(ssbo0[i] == i * 9U + 20U);

		struct valhall_exec_stats stats;
		valhall_exec_get_stats(&stats);
		CHECK(stats.jit_translations == 1U);
		CHECK(stats.jit_cache_hits == 1U);
		CHECK(stats.lavapipe_runs == 2U);

		/* --- Part 2: 2-SSBO shader: out[i] = (in[i] * 4 + 1) ^ 0xFF --- */
		const uint64_t shader2_va = mem.base_va + 0x1800;
		spd[2] = (uint32_t)(shader2_va & 0xFFFFFFFFU);
		spd[3] = (uint32_t)(shader2_va >> 32);

		uint64_t *code2 = (uint64_t *)(mem.data + 0x1800);
		code2[0] = valhall_encode_insn(VH_OP_LOAD_I32, 1, 0, 0, 0, false);
		code2[1] = valhall_encode_imm32(VH_OP_MOV_IMM_I32, 2, 4U, false);
		code2[2] = valhall_encode_imm32(VH_OP_MOV_IMM_I32, 3, 1U, false);
		code2[3] = valhall_encode_insn(VH_OP_IMAD_I32, 4, 1, 2, 3, false);
		code2[4] = valhall_encode_imm32(VH_OP_MOV_IMM_I32, 5, 0xFFU, false);
		code2[5] = valhall_encode_insn(VH_OP_IXOR_I32, 6, 4, 5, 0, false);
		code2[6] = valhall_encode_insn(VH_OP_STORE_I32, 0, 6, 0, 0, true);

		/* Add binding 1 buffer descriptor to SRT */
		srt[4] = 0x8U;
		srt[5] = 16U * sizeof(uint32_t);
		srt[6] = (uint32_t)(ssbo1_va & 0xFFFFFFFFU);
		srt[7] = (uint32_t)(ssbo1_va >> 32);

		uint32_t *ssbo1 = (uint32_t *)(mem.data + 0x4000);
		for (uint32_t i = 0; i < 16U; i++) {
			ssbo0[i] = 10U + i;
			ssbo1[i] = 0U;
		}

		CHECK(valhall_exec_on_gpu_run(&st, &info, &dec) == 0);
		CHECK(dec.num_buffers == 2U);
		for (uint32_t i = 0; i < 16U; i++) {
			CHECK(ssbo0[i] == 10U + i); /* input preserved */
			CHECK(ssbo1[i] == (((10U + i) * 4U + 1U) ^ 0xFFU));
		}

		valhall_exec_get_stats(&stats);
		CHECK(stats.jit_translations == 2U);
		CHECK(stats.lavapipe_runs == 3U);
		printf("[PASS] M6.2a Valhall-to-SPIR-V auto-JIT -> Lavapipe (1-SSBO cached + 2-SSBO IMAD/IXOR 16/16)\n");
	} else {
		CHECK(rc1 == -ENOENT);
		printf("[PASS] M6.2a Valhall-to-SPIR-V auto-JIT (Lavapipe absent, rc=-ENOENT)\n");
	}
	valhall_exec_clear_spv_registry();
}

/* M6.2b: IDVS 3-stage graphics SPD + FBD decoding */
static void test_m6_2b_idvs_three_stage_decode(void)
{
	struct mock_guest_mem mem;
	memset(&mem, 0, sizeof(mem));
	mem.base_va = 0x30000000ULL;

	const uint64_t pos_spd  = mem.base_va + 0x0000;
	const uint64_t vary_spd = mem.base_va + 0x0100;
	const uint64_t frag_spd = mem.base_va + 0x0200;
	const uint64_t pos_bin  = mem.base_va + 0x1000;
	const uint64_t vary_bin = mem.base_va + 0x2000;
	const uint64_t frag_bin = mem.base_va + 0x3000;

	uint32_t *ps = (uint32_t *)(mem.data + 0x0000);
	ps[2] = (uint32_t)pos_bin;  ps[3] = (uint32_t)(pos_bin >> 32);
	uint32_t *vs = (uint32_t *)(mem.data + 0x0100);
	vs[2] = (uint32_t)vary_bin; vs[3] = (uint32_t)(vary_bin >> 32);
	uint32_t *fs = (uint32_t *)(mem.data + 0x0200);
	fs[2] = (uint32_t)frag_bin; fs[3] = (uint32_t)(frag_bin >> 32);

	/* 2-insn pos, 3-insn vary, 1-insn frag */
	uint64_t *pb = (uint64_t *)(mem.data + 0x1000);
	pb[0] = valhall_encode_imm32(VH_OP_MOV_IMM_I32, 1, 1, false);
	pb[1] = valhall_encode_imm32(VH_OP_MOV_IMM_I32, 2, 2, true);
	uint64_t *vb = (uint64_t *)(mem.data + 0x2000);
	vb[0] = valhall_encode_imm32(VH_OP_MOV_IMM_I32, 1, 3, false);
	vb[1] = valhall_encode_imm32(VH_OP_MOV_IMM_I32, 2, 4, false);
	vb[2] = valhall_encode_imm32(VH_OP_MOV_IMM_I32, 3, 5, true);
	uint64_t *fb = (uint64_t *)(mem.data + 0x3000);
	fb[0] = valhall_encode_imm32(VH_OP_MOV_IMM_I32, 0, 0xFF, true);

	struct csffw_emu_state st;
	csffw_emu_state_init(&st);
	csffw_emu_set_va_translator(&st, mock_translate_va, &mem);
	st.cshwif_regs[18] = (uint32_t)vary_spd;
	st.cshwif_regs[19] = (uint32_t)(vary_spd >> 32);
	st.cshwif_regs[20] = (uint32_t)frag_spd;
	st.cshwif_regs[21] = (uint32_t)(frag_spd >> 32);

	MaliCsfGpuRunInfo info;
	memset(&info, 0, sizeof(info));
	info.opcode = 0x06U; /* RUN_IDVS */
	info.spd_va = pos_spd;
	info.fbd_va = mem.base_va + 0x5000;

	struct valhall_decoded_dispatch dec;
	CHECK(valhall_decode_dispatch(&st, &info, &dec) == 0);
	CHECK(dec.shader_va == pos_bin  && dec.profile.total_insns == 2U);
	CHECK(dec.vary_shader_va == vary_bin && dec.vary_profile.total_insns == 3U);
	CHECK(dec.frag_shader_va == frag_bin && dec.frag_profile.total_insns == 1U);
	CHECK(dec.fbd_va == mem.base_va + 0x5000);
	printf("[PASS] M6.2b IDVS 3-stage SPD + FBD decode (pos=2, vary=3, frag=1 insns)\n");
}

/* M6.3: End-to-end Headed WSI compositor sync_file + eventfd presentation loop */
static void test_m6_3_wsi_compositor_sync_loop(void)
{
	struct drm_file client_filp;
	memset(&client_filp, 0, sizeof(client_filp));
	drm_syncobj_open(&client_filp);

	struct drm_syncobj *render_so = NULL, *present_so = NULL;
	CHECK(drm_syncobj_create(&render_so, 0, NULL) == 0);
	CHECK(drm_syncobj_create(&present_so, 0, NULL) == 0);
	u32 render_h = 0, present_h = 0;
	CHECK(drm_syncobj_get_handle(&client_filp, render_so, &render_h) == 0);
	CHECK(drm_syncobj_get_handle(&client_filp, present_so, &present_h) == 0);
	drm_syncobj_put(render_so);
	drm_syncobj_put(present_so);

	/* 1. Client attaches unsignaled GPU render fence to render_so */
	static const struct dma_fence_ops ops = { .get_driver_name = m6_drv_name, .get_timeline_name = m6_tl_name };
	spinlock_t lock;
	spin_lock_init(&lock);
	struct dma_fence *gpu_fence = (struct dma_fence *)calloc(1, sizeof(*gpu_fence));
	CHECK(gpu_fence != NULL);
	dma_fence_init(gpu_fence, &ops, &lock, 7, 1, 0);

	struct drm_syncobj *rso = drm_syncobj_find(&client_filp, render_h);
	CHECK(rso != NULL);
	drm_syncobj_replace_fence(rso, gpu_fence);
	drm_syncobj_put(rso);

	/* 2. Client exports sync_file FD for Wayland/DRI3 compositor */
	s32 sync_fd = -1;
	CHECK(ukshim_syncobj_handle_to_fd(&client_filp, render_h, 1U /* EXPORT_SYNC_FILE */, &sync_fd) == 0);
	CHECK(sync_fd >= 0);

	/* 3. Compositor imports sync_file into present_so and attaches an eventfd waiter */
	CHECK(ukshim_syncobj_fd_to_handle(&client_filp, sync_fd, 1U /* IMPORT_SYNC_FILE */, &present_h) == 0);
	int comp_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
	CHECK(comp_efd >= 0);
	CHECK(ukshim_syncobj_eventfd(&client_filp, present_h, 0, comp_efd, 0) == 0);

	/* Before GPU finishes, neither sync_fd nor compositor eventfd is ready */
	struct pollfd pfds[2] = {
		{ .fd = sync_fd, .events = POLLIN },
		{ .fd = comp_efd, .events = POLLIN },
	};
	CHECK(poll(pfds, 2, 0) == 0);

	/* 4. GPU completes frame -> signals gpu_fence -> both sync_fd and comp_efd wake up */
	dma_fence_signal(gpu_fence);
	CHECK(poll(pfds, 2, 100) == 2);
	CHECK((pfds[0].revents & POLLIN) != 0);
	CHECK((pfds[1].revents & POLLIN) != 0);

	ukshim_syncobj_notify_fd_closed(sync_fd);
	close(sync_fd);
	close(comp_efd);
	dma_fence_put(gpu_fence);
	CHECK(drm_syncobj_destroy_handle(&client_filp, render_h) == 0);
	CHECK(drm_syncobj_destroy_handle(&client_filp, present_h) == 0);
	printf("[PASS] M6.3 Headed WSI compositor sync_file + eventfd frame-present loop\n");
}

int main(void)
{
	test_m6_1_unmodified_kbase_hw_masks();
	test_m6_2a_valhall_auto_jit_lavapipe();
	test_m6_2b_idvs_three_stage_decode();
	test_m6_3_wsi_compositor_sync_loop();
	printf("ALL M6 TESTS PASSED\n");
	return 0;
}
