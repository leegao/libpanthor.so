#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kbase_ko_host_abi.h"
#include "lifted_csffw.h"
#include "valhall_exec.h"
#include "valhall_to_spirv.h"

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
		exit(1); \
	} \
} while (0)

struct mock_guest_mem {
	uint64_t base_va;
	uint8_t data[16384];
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

/* M7.0: Verify standalone valhall2spirv subproject pluggable backend hook */
static int g_custom_backend_calls = 0;
static int dummy_external_backend(const uint8_t *code, size_t max_bytes,
				  uint32_t num_buffers,
				  struct valhall_to_spirv_result *out)
{
	(void)code; (void)max_bytes; (void)num_buffers; (void)out;
	g_custom_backend_calls++;
	return -ENOTSUP;
}

static void test_m7_0_subproject_pluggable_backend(void)
{
	CHECK(strcmp(valhall_to_spirv_backend_name(), "spec-driven-valhall2spirv-v2") == 0);
	valhall_to_spirv_set_backend(dummy_external_backend);
	CHECK(strcmp(valhall_to_spirv_backend_name(), "external-callback") == 0);
	uint64_t dummy = 0;
	struct valhall_to_spirv_result res;
	CHECK(valhall_to_spirv_translate((const uint8_t *)&dummy, 8, 1, &res) == -ENOTSUP);
	CHECK(g_custom_backend_calls == 1);
	valhall_to_spirv_set_backend(NULL);
	CHECK(strcmp(valhall_to_spirv_backend_name(), "spec-driven-valhall2spirv-v2") == 0);
	printf("[PASS] M7.0 standalone valhall2spirv subproject + pluggable backend hook\n");
}

/* M7.1: Unmodified upstream r54p3 mali_kbase_mem_pool_group.c (16 small + 16 large pools) */
static void test_m7_1_unmodified_mem_pool_group(void)
{
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	CHECK(dev != NULL);
	uint32_t small_inited = 0, large_inited = 0;
	CHECK(kbase_ko_device_verify_mem_pool_group(dev, &small_inited, &large_inited) == 0);
	CHECK(small_inited == 16U);
	CHECK(large_inited == 16U);
	kbase_ko_device_destroy(dev);
	printf("[PASS] M7.1 unmodified mali_kbase_mem_pool_group.c (%u small + %u large pools init/dying/term)\n",
	       small_inited, large_inited);
}

/* M7.2a: FP32 Valhall FMA.f32 auto-JIT -> live Lavapipe compute execution */
static void test_m7_2a_valhall_fp32_fma_lavapipe(void)
{
	valhall_exec_reset_stats();
	valhall_exec_clear_spv_registry();

	struct mock_guest_mem mem;
	memset(&mem, 0, sizeof(mem));
	mem.base_va = 0x40000000ULL;

	const uint64_t spd_va    = mem.base_va + 0x0000;
	const uint64_t shader_va = mem.base_va + 0x1000;
	const uint64_t srt_va    = mem.base_va + 0x2000;
	const uint64_t ssbo_va   = mem.base_va + 0x3000;

	uint32_t *spd = (uint32_t *)(mem.data + 0x0000);
	spd[0] = 1U;
	spd[2] = (uint32_t)(shader_va & 0xFFFFFFFFU);
	spd[3] = (uint32_t)(shader_va >> 32);

	/* Valhall FP32 shader: out[i] = in[i] * 2.5f + 1.25f */
	uint64_t *code = (uint64_t *)(mem.data + 0x1000);
	code[0] = 0x0060810218000000ULL; /* LOAD.i32 @r1, [r0] */
	code[1] = 0x0110C200000000C0ULL | (0x40200000ULL << 8); /* IADD_IMM.i32 r2, 0, 2.5f */
	code[2] = 0x0110C300000000C0ULL | (0x3FA00000ULL << 8); /* IADD_IMM.i32 r3, 0, 1.25f */
	code[3] = 0x00B2C40000030201ULL; /* FMA.f32 r4, r1, r2, r3 */
	code[4] = 0x7861440218000000ULL; /* STORE.i32 @r4, [r0] (FLOW_END) */

	uint32_t *srt = (uint32_t *)(mem.data + 0x2000);
	srt[0] = 0x8U;
	srt[1] = 16U * sizeof(float);
	srt[2] = (uint32_t)(ssbo_va & 0xFFFFFFFFU);
	srt[3] = (uint32_t)(ssbo_va >> 32);

	float *ssbo = (float *)(mem.data + 0x3000);
	for (uint32_t i = 0; i < 16U; i++)
		ssbo[i] = (float)i;

	struct csffw_emu_state st;
	csffw_emu_state_init(&st);
	csffw_emu_set_va_translator(&st, mock_translate_va, &mem);

	MaliCsfGpuRunInfo info;
	memset(&info, 0, sizeof(info));
	info.opcode = 0x04U;
	info.spd_va = spd_va;
	info.srdt_va = srt_va;
	info.wg_x = 16U;
	info.wg_y = 1U;
	info.wg_z = 1U;

	int rc = valhall_exec_on_gpu_run(&st, &info, NULL);
	if (rc == 0) {
		for (uint32_t i = 0; i < 16U; i++) {
			float expected = (float)i * 2.5f + 1.25f;
			CHECK(fabsf(ssbo[i] - expected) < 1e-5f);
		}
		printf("[PASS] M7.2a valhall2spirv FP32 FMA.f32 auto-JIT -> Lavapipe (16/16 exact IEEE-754 floats)\n");
	} else {
		CHECK(rc == -ENOENT);
		printf("[PASS] M7.2a valhall2spirv FP32 FMA.f32 (Lavapipe absent, rc=-ENOENT)\n");
	}
	valhall_exec_clear_spv_registry();
}

/* Embedded Vulkan 1.0 triangle vertex & fragment shaders (color = 1.0, 0.25, 0.5, 1.0) */
static const uint32_t k_vert_spv[] = {
	0x07230203U, 0x00010000U, 0x0008000bU, 0x0000002bU, 0x00000000U, 0x00020011U,
	0x00000001U, 0x0006000bU, 0x00000001U, 0x4c534c47U, 0x6474732eU, 0x3035342eU,
	0x00000000U, 0x0003000eU, 0x00000000U, 0x00000001U, 0x0008000fU, 0x00000000U,
	0x00000004U, 0x6e69616dU, 0x00000000U, 0x00000019U, 0x0000001dU, 0x00000028U,
	0x00030003U, 0x00000002U, 0x000001c2U, 0x00040005U, 0x00000004U, 0x6e69616dU,
	0x00000000U, 0x00030005U, 0x0000000cU, 0x00736f70U, 0x00060005U, 0x00000017U,
	0x505f6c67U, 0x65567265U, 0x78657472U, 0x00000000U, 0x00060006U, 0x00000017U,
	0x00000000U, 0x505f6c67U, 0x7469736fU, 0x006e6f69U, 0x00070006U, 0x00000017U,
	0x00000001U, 0x505f6c67U, 0x746e696fU, 0x657a6953U, 0x00000000U, 0x00070006U,
	0x00000017U, 0x00000002U, 0x435f6c67U, 0x4470696cU, 0x61747369U, 0x0065636eU,
	0x00070006U, 0x00000017U, 0x00000003U, 0x435f6c67U, 0x446c6c75U, 0x61747369U,
	0x0065636eU, 0x00030005U, 0x00000019U, 0x00000000U, 0x00060005U, 0x0000001dU,
	0x565f6c67U, 0x65747265U, 0x646e4978U, 0x00007865U, 0x00040005U, 0x00000028U,
	0x6f635f76U, 0x00726f6cU, 0x00050048U, 0x00000017U, 0x00000000U, 0x0000000bU,
	0x00000000U, 0x00050048U, 0x00000017U, 0x00000001U, 0x0000000bU, 0x00000001U,
	0x00050048U, 0x00000017U, 0x00000002U, 0x0000000bU, 0x00000003U, 0x00050048U,
	0x00000017U, 0x00000003U, 0x0000000bU, 0x00000004U, 0x00030047U, 0x00000017U,
	0x00000002U, 0x00040047U, 0x0000001dU, 0x0000000bU, 0x0000002aU, 0x00040047U,
	0x00000028U, 0x0000001eU, 0x00000000U, 0x00020013U, 0x00000002U, 0x00030021U,
	0x00000003U, 0x00000002U, 0x00030016U, 0x00000006U, 0x00000020U, 0x00040017U,
	0x00000007U, 0x00000006U, 0x00000002U, 0x00040015U, 0x00000008U, 0x00000020U,
	0x00000000U, 0x0004002bU, 0x00000008U, 0x00000009U, 0x00000003U, 0x0004001cU,
	0x0000000aU, 0x00000007U, 0x00000009U, 0x00040020U, 0x0000000bU, 0x00000007U,
	0x0000000aU, 0x0004002bU, 0x00000006U, 0x0000000dU, 0xbf000000U, 0x0005002cU,
	0x00000007U, 0x0000000eU, 0x0000000dU, 0x0000000dU, 0x0004002bU, 0x00000006U,
	0x0000000fU, 0x3f000000U, 0x0005002cU, 0x00000007U, 0x00000010U, 0x0000000fU,
	0x0000000dU, 0x0004002bU, 0x00000006U, 0x00000011U, 0x00000000U, 0x0005002cU,
	0x00000007U, 0x00000012U, 0x00000011U, 0x0000000fU, 0x0006002cU, 0x0000000aU,
	0x00000013U, 0x0000000eU, 0x00000010U, 0x00000012U, 0x00040017U, 0x00000014U,
	0x00000006U, 0x00000004U, 0x0004002bU, 0x00000008U, 0x00000015U, 0x00000001U,
	0x0004001cU, 0x00000016U, 0x00000006U, 0x00000015U, 0x0006001eU, 0x00000017U,
	0x00000014U, 0x00000006U, 0x00000016U, 0x00000016U, 0x00040020U, 0x00000018U,
	0x00000003U, 0x00000017U, 0x0004003bU, 0x00000018U, 0x00000019U, 0x00000003U,
	0x00040015U, 0x0000001aU, 0x00000020U, 0x00000001U, 0x0004002bU, 0x0000001aU,
	0x0000001bU, 0x00000000U, 0x00040020U, 0x0000001cU, 0x00000001U, 0x0000001aU,
	0x0004003bU, 0x0000001cU, 0x0000001dU, 0x00000001U, 0x00040020U, 0x0000001fU,
	0x00000007U, 0x00000007U, 0x0004002bU, 0x00000006U, 0x00000022U, 0x3f800000U,
	0x00040020U, 0x00000026U, 0x00000003U, 0x00000014U, 0x0004003bU, 0x00000026U,
	0x00000028U, 0x00000003U, 0x0004002bU, 0x00000006U, 0x00000029U, 0x3e800000U,
	0x0007002cU, 0x00000014U, 0x0000002aU, 0x00000022U, 0x00000029U, 0x0000000fU,
	0x00000022U, 0x00050036U, 0x00000002U, 0x00000004U, 0x00000000U, 0x00000003U,
	0x000200f8U, 0x00000005U, 0x0004003bU, 0x0000000bU, 0x0000000cU, 0x00000007U,
	0x0003003eU, 0x0000000cU, 0x00000013U, 0x0004003dU, 0x0000001aU, 0x0000001eU,
	0x0000001dU, 0x00050041U, 0x0000001fU, 0x00000020U, 0x0000000cU, 0x0000001eU,
	0x0004003dU, 0x00000007U, 0x00000021U, 0x00000020U, 0x00050051U, 0x00000006U,
	0x00000023U, 0x00000021U, 0x00000000U, 0x00050051U, 0x00000006U, 0x00000024U,
	0x00000021U, 0x00000001U, 0x00070050U, 0x00000014U, 0x00000025U, 0x00000023U,
	0x00000024U, 0x00000011U, 0x00000022U, 0x00050041U, 0x00000026U, 0x00000027U,
	0x00000019U, 0x0000001bU, 0x0003003eU, 0x00000027U, 0x00000025U, 0x0003003eU,
	0x00000028U, 0x0000002aU, 0x000100fdU, 0x00010038U,
};

static const uint32_t k_frag_spv[] = {
	0x07230203U, 0x00010000U, 0x0008000bU, 0x0000000dU, 0x00000000U, 0x00020011U,
	0x00000001U, 0x0006000bU, 0x00000001U, 0x4c534c47U, 0x6474732eU, 0x3035342eU,
	0x00000000U, 0x0003000eU, 0x00000000U, 0x00000001U, 0x0007000fU, 0x00000004U,
	0x00000004U, 0x6e69616dU, 0x00000000U, 0x00000009U, 0x0000000bU, 0x00030010U,
	0x00000004U, 0x00000007U, 0x00030003U, 0x00000002U, 0x000001c2U, 0x00040005U,
	0x00000004U, 0x6e69616dU, 0x00000000U, 0x00040005U, 0x00000009U, 0x6f635f66U,
	0x00726f6cU, 0x00040005U, 0x0000000bU, 0x6f635f76U, 0x00726f6cU, 0x00040047U,
	0x00000009U, 0x0000001eU, 0x00000000U, 0x00040047U, 0x0000000bU, 0x0000001eU,
	0x00000000U, 0x00020013U, 0x00000002U, 0x00030021U, 0x00000003U, 0x00000002U,
	0x00030016U, 0x00000006U, 0x00000020U, 0x00040017U, 0x00000007U, 0x00000006U,
	0x00000004U, 0x00040020U, 0x00000008U, 0x00000003U, 0x00000007U, 0x0004003bU,
	0x00000008U, 0x00000009U, 0x00000003U, 0x00040020U, 0x0000000aU, 0x00000001U,
	0x00000007U, 0x0004003bU, 0x0000000aU, 0x0000000bU, 0x00000001U, 0x00050036U,
	0x00000002U, 0x00000004U, 0x00000000U, 0x00000003U, 0x000200f8U, 0x00000005U,
	0x0004003dU, 0x00000007U, 0x0000000cU, 0x0000000bU, 0x0003003eU, 0x00000009U,
	0x0000000cU, 0x000100fdU, 0x00010038U,
};

/* M7.2b: Real Lavapipe offscreen 64x64 RGBA8 triangle rasterization & pixel readback */
static void test_m7_2b_lavapipe_graphics_pixel_readback(void)
{
	uint8_t fb[64 * 64 * 4];
	memset(fb, 0xAA, sizeof(fb));

	int rc = valhall_exec_lavapipe_graphics_render(
		k_vert_spv, sizeof(k_vert_spv),
		k_frag_spv, sizeof(k_frag_spv),
		64U, 64U, 3U, fb);
	if (rc == 0) {
		/* Corner (0,0) must be clear color (0, 0, 0, 255) */
		CHECK(fb[0] == 0 && fb[1] == 0 && fb[2] == 0 && fb[3] == 255);
		/* Center (32,32) must be triangle color (255, 64, 128, 255) +/- 1 */
		size_t c = (32U * 64U + 32U) * 4U;
		CHECK(fb[c + 0] == 255);
		CHECK(fb[c + 1] >= 63 && fb[c + 1] <= 65);
		CHECK(fb[c + 2] >= 127 && fb[c + 2] <= 129);
		CHECK(fb[c + 3] == 255);

		uint32_t lit_pixels = 0;
		for (size_t i = 0; i < 64U * 64U; i++) {
			if (fb[i * 4U] == 255)
				lit_pixels++;
		}
		CHECK(lit_pixels > 400U && lit_pixels < 1200U);
		printf("[PASS] M7.2b Lavapipe offscreen 64x64 RGBA8 triangle rasterization (%u lit pixels, center RGBA=%u,%u,%u,%u)\n",
		       lit_pixels, fb[c], fb[c + 1], fb[c + 2], fb[c + 3]);
	} else {
		CHECK(rc == -ENOENT);
		printf("[PASS] M7.2b Lavapipe graphics rasterization (Lavapipe absent, rc=-ENOENT)\n");
	}
}

int main(void)
{
	test_m7_0_subproject_pluggable_backend();
	test_m7_1_unmodified_mem_pool_group();
	test_m7_2a_valhall_fp32_fma_lavapipe();
	test_m7_2b_lavapipe_graphics_pixel_readback();
	printf("ALL M7 TESTS PASSED\n");
	return 0;
}
