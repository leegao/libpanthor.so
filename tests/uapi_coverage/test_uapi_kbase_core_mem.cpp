// SPDX-License-Identifier: MIT
// E2E Mali kbase UAPI Coverage: Context Init, Properties, Time & All Memory Lifecycle IOCTLs
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

#include "kbase_ko_host_abi.h"
#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>

static int g_checks = 0;
#define CHECK(cond) do { \
	g_checks++; \
	if (!(cond)) { \
		std::fprintf(stderr, "FAIL [%s:%d]: %s (errno=%d)\n", __FILE__, __LINE__, #cond, errno); \
		std::exit(1); \
	} \
} while (0)

int main()
{
	struct kbase_ko_host_abi abi = kbase_ko_host_abi_default();
	struct kbase_ko_device *kdev = kbase_ko_device_create(&abi);
	CHECK(kdev != nullptr);
	struct kbase_ko_context *kctx = kbase_ko_open(kdev);
	CHECK(kctx != nullptr);

	/* 1. Version handshake, flags, context ID, DDK version, core count, disjoint, priority, time */
	struct kbase_ioctl_version_check vc {};
	vc.major = 1;
	vc.minor = 35;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK, &vc) == 0);
	CHECK(vc.major == 1);

	struct kbase_ioctl_set_flags sf {};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	char ddk_ver[64] = {};
	struct kbase_ioctl_get_ddk_version dv {};
	dv.version_buffer = reinterpret_cast<uint64_t>(ddk_ver);
	dv.size = sizeof(ddk_ver);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_DDK_VERSION, &dv) > 0);
	CHECK(std::strstr(ddk_ver, "r54p3") != nullptr);

	uint8_t props_buf[2048] = {};
	struct kbase_ioctl_get_gpuprops gp {};
	gp.size = sizeof(props_buf);
	gp.buffer = reinterpret_cast<uint64_t>(props_buf);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_GPUPROPS, &gp) > 0);

	struct kbase_ioctl_get_context_id cid {};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_CONTEXT_ID, &cid) == 0);

	struct kbase_ioctl_disjoint_query dq {};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_DISJOINT_QUERY, &dq) == 0);

	struct kbase_ioctl_context_priority_check pc {};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CONTEXT_PRIORITY_CHECK, &pc) == 0);

	struct kbase_ioctl_set_limited_core_count lc {};
	lc.max_core_count = 4;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_LIMITED_CORE_COUNT, &lc) == 0);

	union kbase_ioctl_get_cpu_gpu_timeinfo ti {};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &ti) == 0);
	CHECK(ti.out.timestamp > 0);

	union kbase_ioctl_read_user_page rup {};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_READ_USER_PAGE, &rup) == 0);

	/* 2. Memory zone init: MEM_JIT_INIT + MEM_EXEC_INIT */
	struct kbase_ioctl_mem_jit_init jit {};
	jit.va_pages = 256;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_JIT_INIT, &jit) == 0);

	struct kbase_ioctl_mem_exec_init ei {};
	ei.va_pages = 256;
#if BASE_UK_VERSION_MINOR >= 31
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_EXEC_INIT, &ei) == 0);
#else
	/* VX504X08X (UAPI 1.30) pre-initializes EXEC_VA_ZONE on CSF and returns -EPERM. */
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_EXEC_INIT, &ei) == -EPERM);
#endif

	/* 3. MEM_ALLOC + mmap + MEM_QUERY + MEM_COMMIT + MEM_FLAGS_CHANGE + MEM_SYNC + FIND_GPU_START_AND_OFFSET */
	union kbase_ioctl_mem_alloc ma {};
	ma.in.va_pages = 4;
	ma.in.commit_pages = 2;
	ma.in.extension = 2;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA | BASE_MEM_GROW_ON_GPF;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
	void *host_va = kbase_ko_mmap(kctx, nullptr, 4 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, static_cast<off_t>(ma.out.gpu_va));
	CHECK(host_va != nullptr);
	uint64_t gpu_va = reinterpret_cast<uint64_t>(host_va);

	union kbase_ioctl_mem_query mq {};
	mq.in.gpu_addr = gpu_va;
	mq.in.query = KBASE_MEM_QUERY_COMMIT_SIZE;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_QUERY, &mq) == 0);
	CHECK(mq.out.value == 2);

	struct kbase_ioctl_mem_commit mc {};
	mc.gpu_addr = gpu_va;
	mc.pages = 4;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_COMMIT, &mc) == 0);
	mq = {};
	mq.in.gpu_addr = gpu_va;
	mq.in.query = KBASE_MEM_QUERY_COMMIT_SIZE;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_QUERY, &mq) == 0);
	CHECK(mq.out.value == 4);

	struct kbase_ioctl_mem_flags_change fc {};
	fc.gpu_va = gpu_va;
	fc.flags = BASE_MEM_DONT_NEED;
	fc.mask = BASE_MEM_DONT_NEED;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FLAGS_CHANGE, &fc) == 0);
	fc.flags = 0;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FLAGS_CHANGE, &fc) == 0);

	struct kbase_ioctl_mem_sync ms {};
#if BASE_UK_VERSION_MINOR >= 31
	ms.gpu_va = gpu_va;
#else
	ms.handle = gpu_va;
#endif
	ms.user_addr = gpu_va;
	ms.size = 4096;
	ms.type = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_SYNC, &ms) == 0);

	union kbase_ioctl_mem_find_gpu_start_and_offset fo {};
	fo.in.gpu_addr = gpu_va + 0x240;
	fo.in.size = 64;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET, &fo) == 0);
	CHECK(fo.out.start == gpu_va && fo.out.offset == 0x240);

	/* 4. MEM_ALLOC_EX + MEM_IMPORT (memfd UMM) + MEM_ALIAS + MEM_FREE */
	union kbase_ioctl_mem_alloc_ex mae {};
	mae.in.va_pages = 2;
	mae.in.commit_pages = 2;
	mae.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR | BASE_MEM_PROT_GPU_RD | BASE_MEM_SAME_VA;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC_EX, &mae) == 0);

	int mfd = memfd_create("kbase_umm_test", MFD_CLOEXEC);
	CHECK(mfd >= 0);
	CHECK(ftruncate(mfd, 8192) == 0);
	union kbase_ioctl_mem_import mi {};
	mi.in.flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_CPU_RD;
	mi.in.phandle = reinterpret_cast<uint64_t>(&mfd);
	mi.in.type = BASE_MEM_IMPORT_TYPE_UMM;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_IMPORT, &mi) == 0);
	CHECK(mi.out.va_pages == 2);
	close(mfd);

	struct base_mem_aliasing_info ainfo {};
#if BASE_UK_VERSION_MINOR >= 31
	ainfo.gpu_va = gpu_va;
#else
	ainfo.handle.basep.handle = gpu_va;
#endif
	ainfo.offset = 0;
	ainfo.length = 2;
	union kbase_ioctl_mem_alias mal {};
	mal.in.flags = BASE_MEM_PROT_GPU_RD;
	mal.in.stride = 2;
	mal.in.nents = 1;
	mal.in.aliasing_info = reinterpret_cast<uint64_t>(&ainfo);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALIAS, &mal) == 0);
	CHECK(mal.out.va_pages == 2);

	CHECK(kbase_ko_munmap(kctx, host_va, 4 * 4096) == 0);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(kdev);
	std::printf("[PASS] test_uapi_kbase_core_mem (%d checks)\n", g_checks);
	return 0;
}
