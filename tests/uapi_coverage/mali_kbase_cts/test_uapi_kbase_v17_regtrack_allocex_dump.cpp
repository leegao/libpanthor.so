#include "kbase_cts_common.hpp"
#include <cstring>

int main()
{
	using namespace kbase_cts;
	KbaseSession sess;
	CTS_CHECK(sess.valid());

	/* 1. Live mali_kbase_reg_track.c RB-tree VA tracking across 16 allocations + interior lookups */
	uint64_t vas[16] = {};
	for (int i = 0; i < 16; i++) {
		union kbase_ioctl_mem_alloc ma {};
		ma.in.va_pages = 4;
		ma.in.commit_pages = 4;
		ma.in.flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			      BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
		void *mp = kbase_ko_mmap(sess.ctx(), nullptr, 4 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, static_cast<off_t>(ma.out.gpu_va));
		CTS_CHECK(mp != MAP_FAILED);
		vas[i] = reinterpret_cast<uint64_t>(mp);
		CTS_CHECK(vas[i] != 0);
	}
	for (int i = 0; i < 16; i++) {
		union kbase_ioctl_mem_find_gpu_start_and_offset fgo {};
		fgo.in.gpu_addr = vas[i] + 2 * 4096ULL + 0x123;
		fgo.in.size = 64;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET, &fgo) == 0);
		CTS_CHECK(fgo.out.start == vas[i]);
		CTS_CHECK(fgo.out.offset == 2 * 4096ULL + 0x123);
	}
	for (int i = 0; i < 16; i++) {
		CTS_CHECK(kbase_ko_munmap(sess.ctx(), reinterpret_cast<void *>(vas[i]), 4 * 4096) == 0);
	}

	/* 2. KBASE_IOCTL_MEM_ALLOC_EX r54p3 validation */
#if BASE_UK_VERSION_MINOR >= 31
	/* 2a. Non-zero extra[] rejected with -EINVAL (AX r54p3 UAPI 1.38+) */
	{
		union kbase_ioctl_mem_alloc_ex ex {};
		ex.in.va_pages = 1;
		ex.in.commit_pages = 1;
		ex.in.flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR;
		ex.in.extra[0] = 0xDEADBEEFULL;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC_EX, &ex) == -EINVAL);
	}
#endif
	/* 2b. fixed_address != 0 without BASE_MEM_FIXED rejected with -EINVAL */
	{
		union kbase_ioctl_mem_alloc_ex ex {};
		ex.in.va_pages = 1;
		ex.in.commit_pages = 1;
		ex.in.flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR;
		ex.in.fixed_address = 0x800300000000ULL;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC_EX, &ex) == -EINVAL);
	}
	/* 2c. BASE_MEM_FIXED with unaligned or zero fixed_address rejected with -EINVAL */
	{
		union kbase_ioctl_mem_alloc_ex ex {};
		ex.in.va_pages = 1;
		ex.in.commit_pages = 1;
		ex.in.flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_FIXED;
		ex.in.fixed_address = 0x300000123ULL;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC_EX, &ex) == -EINVAL);
		ex.in.fixed_address = 0;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC_EX, &ex) == -EINVAL);
	}
	/* 2d. BASE_MEM_FIXED and BASE_MEM_FIXABLE mutual exclusion per context */
	{
		union kbase_ioctl_mem_alloc_ex ex_fixed {};
		ex_fixed.in.va_pages = 2;
		ex_fixed.in.commit_pages = 2;
		ex_fixed.in.flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_FIXED;
		ex_fixed.in.fixed_address = 0x800300000000ULL;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC_EX, &ex_fixed) == 0);
		CTS_CHECK(ex_fixed.out.gpu_va == 0x800300000000ULL);

		union kbase_ioctl_mem_alloc_ex ex_fixable {};
		ex_fixable.in.va_pages = 2;
		ex_fixable.in.commit_pages = 2;
		ex_fixable.in.flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_FIXABLE;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC_EX, &ex_fixable) == -EINVAL);

		/* After freeing FIXED, FIXABLE succeeds */
		CTS_CHECK(sess.free_va(ex_fixed.out.gpu_va) == 0);
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC_EX, &ex_fixable) == 0);
		CTS_CHECK(sess.free_va(ex_fixable.out.gpu_va) == 0);
	}
	/* 2e. BASE_MEM_CSF_EVENT + BASE_MEM_FIXED rejected with -ENOMEM */
	{
		union kbase_ioctl_mem_alloc_ex ex {};
		ex.in.va_pages = 1;
		ex.in.commit_pages = 1;
		ex.in.flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_CSF_EVENT | BASE_MEM_FIXED;
		ex.in.fixed_address = 0x310000000ULL;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC_EX, &ex) == -ENOMEM);
	}

	/* 3. KBASE_IOCTL_CS_CPU_QUEUE_DUMP routed through lifted csf_cpu_queue.c + csf_util.c */
	{
		const char *msg = "CPUQ: pending=0 state=READY";
		struct kbase_ioctl_cs_cpu_queue_info ci {};
		ci.buffer = reinterpret_cast<uintptr_t>(msg);
		ci.size = strlen(msg);
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_CPU_QUEUE_DUMP, &ci) == 0);

		/* Invalid: size > 0 with NULL buffer */
		struct kbase_ioctl_cs_cpu_queue_info bad {};
		bad.buffer = 0;
		bad.size = 64;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_CPU_QUEUE_DUMP, &bad) == -EINVAL);

		/* Invalid: oversized (> 1 MiB) */
		bad.buffer = reinterpret_cast<uintptr_t>(msg);
		bad.size = (2ULL << 20);
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_CPU_QUEUE_DUMP, &bad) == -EINVAL);
	}

	return summary("mali_kbase_cts:v17_regtrack_allocex_dump");
}
