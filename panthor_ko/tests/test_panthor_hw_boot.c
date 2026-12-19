/* SPDX-License-Identifier: MIT */
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "panthor_device.h"
#include "panthor_gpu.h"
#include "panthor_hw.h"
#include "panthor_pwr.h"
#include "panthor_vgpu.h"

extern void *ukshim_get_mmio_base(void);

static int test_profile(enum panthor_hw_profile profile,
			 uint32_t expected_arch_major,
			 uint64_t expected_shader_present,
			 const char *trace_path)
{
	struct mali_equiv_recorder *rec = mali_equiv_recorder_create(trace_path);
	CHECK(rec != NULL);

	struct panthor_vgpu *vgpu = panthor_vgpu_create(
		profile, NULL, mali_equiv_recorder_sink(rec));
	CHECK(vgpu != NULL);
	panthor_host_abi_set(panthor_vgpu_get_abi(vgpu));

	struct platform_device pdev;
	memset(&pdev, 0, sizeof(pdev));
	pdev.name = "panthor";
	pdev.dev.name = "panthor-lifted";

	struct panthor_device ptdev;
	memset(&ptdev, 0, sizeof(ptdev));
	INIT_LIST_HEAD(&ptdev.base.managed.resources);
	spin_lock_init(&ptdev.base.managed.lock);
	ptdev.base.dev = &pdev.dev;
	ptdev.iomem = ukshim_get_mmio_base();
	platform_set_drvdata(&pdev, &ptdev);

	/* Execute UNMODIFIED upstream panthor_hw_init(), panthor_pwr_init(), panthor_gpu_init()! */
	CHECK(panthor_hw_init(&ptdev) == 0);
	CHECK(ptdev.hw != NULL);
	CHECK(GPU_ARCH_MAJOR(ptdev.gpu_info.gpu_id) == expected_arch_major);
	CHECK(ptdev.gpu_info.shader_present == expected_shader_present);
	CHECK(ptdev.gpu_info.as_present == 0xFFU);

	CHECK(panthor_pwr_init(&ptdev) == 0);
	CHECK(panthor_gpu_init(&ptdev) == 0);
	CHECK(ptdev.gpu != NULL);

	/* Execute UNMODIFIED L2 power-on, soft reset, and L2 power-off via real IRQs! */
	CHECK(panthor_hw_l2_power_on(&ptdev) == 0);
	CHECK(panthor_hw_soft_reset(&ptdev) == 0);
	panthor_hw_l2_power_off(&ptdev);

	struct panthor_vgpu_stats st;
	panthor_vgpu_get_stats(vgpu, &st);
	printf("test_panthor_hw_boot(profile=%d): gpu_id=0x%08x mmio_r=%llu mmio_w=%llu "
	       "l2_on=%llu l2_off=%llu resets=%llu irqs=%llu equiv_events=%zu\n",
	       (int)profile, ptdev.gpu_info.gpu_id,
	       (unsigned long long)st.mmio_reads,
	       (unsigned long long)st.mmio_writes,
	       (unsigned long long)st.l2_power_ons,
	       (unsigned long long)st.l2_power_offs,
	       (unsigned long long)st.soft_resets,
	       (unsigned long long)st.irqs_raised,
	       mali_equiv_recorder_count(rec));

	CHECK(st.mmio_reads > 10);
	CHECK(st.mmio_writes > 5);
	CHECK(st.l2_power_ons >= 1);
	CHECK(st.l2_power_offs >= 1);
	CHECK(st.soft_resets >= 1);
	CHECK(st.irqs_raised >= 1);
	CHECK(mali_equiv_recorder_count(rec) >= 4);

	panthor_gpu_unplug(&ptdev);
	panthor_vgpu_destroy(vgpu);
	mali_equiv_recorder_destroy(rec);
	return 0;
}

int main(void)
{
	CHECK(test_profile(PANTHOR_PROFILE_HUSKY_G715, 11, 0x7FULL, "equiv_trace_g715.jsonl") == 0);
	CHECK(test_profile(PANTHOR_PROFILE_RK3588_G610, 10, 0x0FULL, "equiv_trace_g610.jsonl") == 0);
	CHECK(test_profile(PANTHOR_PROFILE_G720_V12, 12, 0x7FULL, "equiv_trace_g720.jsonl") == 0);
	CHECK(test_profile(PANTHOR_PROFILE_G725_V13, 13, 0x7FULL, "equiv_trace_g725.jsonl") == 0);
	printf("test_panthor_hw_boot: PASS\n");
	return 0;
}
