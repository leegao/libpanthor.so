#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kbase_ko_host_abi.h"
#include <sys/ioctl.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include "mali_kbase.h"

#define V32_CHECK(cond, msg)                                                           \
	do {                                                                           \
		if (!(cond)) {                                                         \
			fprintf(stderr, "FAIL [v32]: %s (%s:%d)\n", (msg), __FILE__,   \
				__LINE__);                                             \
			exit(1);                                                       \
		}                                                                      \
	} while (0)

static void test_struct_layouts_and_types(void)
{
	struct kbase_va_region reg;
	memset(&reg, 0, sizeof(reg));
	uintptr_t sentinel = (uintptr_t)0x123456789abcdef0ULL;
	reg.user_data = (void *)sentinel;
	V32_CHECK((uintptr_t)reg.user_data == sentinel,
		  "kbase_va_region.user_data preserves full 64-bit pointer");

	struct kbase_context kctx;
	memset(&kctx, 0, sizeof(kctx));
	atomic64_inc(&kctx.num_fixed_allocs);
	atomic64_inc(&kctx.num_fixable_allocs);
	V32_CHECK(atomic64_read(&kctx.num_fixed_allocs) == 1,
		  "kbase_context.num_fixed_allocs atomic64_t");
	V32_CHECK(atomic64_read(&kctx.num_fixable_allocs) == 1,
		  "kbase_context.num_fixable_allocs atomic64_t");

	struct kbase_queue_group grp;
	memset(&grp, 0, sizeof(grp));
	struct kbase_csf_notification *notif = &grp.error_fatal;
	V32_CHECK((void *)notif == (void *)&grp.error_fatal,
		  "kbase_queue_group.error_fatal uses struct kbase_csf_notification");

	struct kbase_device kbdev;
	memset(&kbdev, 0, sizeof(kbdev));
	struct kbase_mem_pool *small_p = &kbdev.fw_mem_pools.small;
	struct kbase_mem_pool *large_p = &kbdev.fw_mem_pools.large;
	V32_CHECK(small_p != large_p,
		  "kbase_device.fw_mem_pools.{small,large} are distinct structs");

	struct kbase_page_metadata pm;
	memset(&pm, 0, sizeof(pm));
	sema_init(&pm.cpu_map_lock, 1);
	down(&pm.cpu_map_lock);
	up(&pm.cpu_map_lock);
}

static void test_uapi_audit_closures(void)
{
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	V32_CHECK(dev != NULL, "kbase_ko_device_create");
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	V32_CHECK(kctx != NULL, "kbase_ko_open");

	/* VERSION_CHECK: clamp minor when major == 1, else return 1.38 */
	struct kbase_ioctl_version_check vc = { .major = 1, .minor = 20 };
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK, &vc) == 0,
		  "VERSION_CHECK major=1 minor=20");
	V32_CHECK(vc.major == 1 && vc.minor == 20,
		  "VERSION_CHECK preserves lower minor=20");

	vc.major = 1;
	vc.minor = 99;
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK, &vc) == 0,
		  "VERSION_CHECK major=1 minor=99");
	V32_CHECK(vc.major == BASE_UK_VERSION_MAJOR && vc.minor == BASE_UK_VERSION_MINOR,
		  "VERSION_CHECK clamps minor=99 to BASE_UK_VERSION_MINOR");

	vc.major = 2;
	vc.minor = 5;
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK, &vc) == 0,
		  "VERSION_CHECK major=2");
	V32_CHECK(vc.major == BASE_UK_VERSION_MAJOR && vc.minor == BASE_UK_VERSION_MINOR,
		  "VERSION_CHECK resets unsupported major to 1.38");

	/* SET_FLAGS: reject invalid create_flags bits */
	struct kbase_ioctl_set_flags sf = { .create_flags = 0x80000000U };
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == -EINVAL,
		  "SET_FLAGS rejects unknown create_flags with -EINVAL");

	sf.create_flags = 0;
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0,
		  "SET_FLAGS accepts valid flags=0");

	/* GET_GPUPROPS: reject non-zero flags and NULL buffer */
	struct kbase_ioctl_get_gpuprops gp = { .flags = 1 };
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_GPUPROPS, &gp) == -EINVAL,
		  "GET_GPUPROPS rejects non-zero flags with -EINVAL");

	memset(&gp, 0, sizeof(gp));
	int prop_sz = kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_GPUPROPS, &gp);
	V32_CHECK(prop_sz > 0, "GET_GPUPROPS size probe returns > 0");

	gp.size = (uint32_t)prop_sz;
	gp.buffer = 0;
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_GPUPROPS, &gp) == -EFAULT,
		  "GET_GPUPROPS rejects NULL buffer with -EFAULT");

#ifdef KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_35
	/* CS_QUEUE_GROUP_CREATE_1_35 */
	union kbase_ioctl_cs_queue_group_create_1_35 gc35;
	memset(&gc35, 0, sizeof(gc35));
	gc35.in.tiler_mask = 1;
	gc35.in.fragment_mask = 1;
	gc35.in.compute_mask = 1;
	gc35.in.cs_min = 1;
	gc35.in.tiler_max = 1;
	gc35.in.fragment_max = 1;
	gc35.in.compute_max = 1;
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_35, &gc35) == 0,
		  "CS_QUEUE_GROUP_CREATE_1_35 succeeds");
	V32_CHECK(gc35.out.group_uid != 0, "CS_QUEUE_GROUP_CREATE_1_35 assigns group_uid");

	struct kbase_ioctl_cs_queue_group_term gt = { .group_handle = gc35.out.group_handle };
#else
	/* CS_QUEUE_GROUP_CREATE_1_18 (VX504X08X UAPI 1.30) */
	union kbase_ioctl_cs_queue_group_create_1_18 gc18;
	memset(&gc18, 0, sizeof(gc18));
	gc18.in.tiler_mask = 1;
	gc18.in.fragment_mask = 1;
	gc18.in.compute_mask = 1;
	gc18.in.cs_min = 1;
	gc18.in.tiler_max = 1;
	gc18.in.fragment_max = 1;
	gc18.in.compute_max = 1;
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_18, &gc18) == 0,
		  "CS_QUEUE_GROUP_CREATE_1_18 succeeds");
	V32_CHECK(gc18.out.group_uid != 0, "CS_QUEUE_GROUP_CREATE_1_18 assigns group_uid");

	struct kbase_ioctl_cs_queue_group_term gt = { .group_handle = gc18.out.group_handle };
#endif
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gt) == 0,
		  "CS_QUEUE_GROUP_TERMINATE succeeds");

	/* CS_TILER_HEAP_INIT_1_13 */
	struct kbase_ioctl_mem_jit_init jit;
	memset(&jit, 0, sizeof(jit));
	jit.va_pages = 4096;
	jit.max_allocations = 255;
	jit.phys_pages = 4096;
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_JIT_INIT, &jit) == 0, "MEM_JIT_INIT succeeds");

	union kbase_ioctl_cs_tiler_heap_init_1_13 hi13;
	memset(&hi13, 0, sizeof(hi13));
	hi13.in.chunk_size = 131072U;
	hi13.in.initial_chunks = 1U;
	hi13.in.max_chunks = 4U;
	hi13.in.target_in_flight = 1U;
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_INIT_1_13, &hi13) == 0,
		  "CS_TILER_HEAP_INIT_1_13 succeeds");
	V32_CHECK(hi13.out.gpu_heap_va != 0, "CS_TILER_HEAP_INIT_1_13 returns gpu_heap_va");

	struct kbase_ioctl_cs_tiler_heap_term ht = { .gpu_heap_va = hi13.out.gpu_heap_va };
	V32_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_TERM, &ht) == 0,
		  "CS_TILER_HEAP_TERM succeeds");

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
}

int main(void)
{
	test_struct_layouts_and_types();
	test_uapi_audit_closures();
	printf("PASS: test_v32_gcc14_and_uapi_audit (all checks passed)\n");
	return 0;
}
