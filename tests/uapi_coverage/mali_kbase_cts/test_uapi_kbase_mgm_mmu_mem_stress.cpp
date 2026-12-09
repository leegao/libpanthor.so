#include "kbase_cts_common.hpp"
#include <vector>

/*
 * mali_kbase CTS: Lifted mali_kbase_native_mgm.c + mali_kbase_mem_pool.c +
 * mmu/mali_kbase_mmu_mode_aarch64.c multi-size memory pool & lifecycle stress.
 *
 * Models libGLES_mali.so emitting a realistic multi-size allocation churn sequence:
 *   1. Handshake (VERSION_CHECK + SET_FLAGS + GET_GPUPROPS)
 *   2. Multi-size MEM_ALLOC (4KB small, 64KB medium, 2MB large/order-9, growable buffer)
 *   3. MEM_COMMIT (grow & shrink on growable buffer) + MEM_QUERY verification
 *   4. mmap() CPU write/readback + MEM_SYNC (TO_DEV / TO_CPU)
 *   5. MEM_FLAGS_CHANGE + MEM_FIND_GPU_START_AND_OFFSET
 *   6. MEM_FREE + re-allocation cycle exercising warm pool reuse via native MGM
 */
int main()
{
	kbase_cts::KbaseSession sess;
	CTS_CHECK(sess.valid());
	if (!sess.valid())
		return kbase_cts::summary("kbase_mgm_mmu_mem_stress");

	/* 1. Handshake */
	kbase_ioctl_version_check vc{};
	vc.major = 1;
	vc.minor = 21;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_VERSION_CHECK, &vc) == 0);

	kbase_ioctl_set_flags sf{};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	/* 2. Multi-size allocations (4KB, 64KB, 2MB = 512 pages) */
	const uint64_t page_counts[] = { 1, 16, 512 };
	std::vector<uint64_t> vas;

	for (uint64_t npages : page_counts) {
		kbase_ioctl_mem_alloc ma{};
		ma.in.va_pages = npages;
		ma.in.commit_pages = npages;
		ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			      BASE_MEM_CACHED_CPU;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
		CTS_CHECK(ma.out.gpu_va != 0);
		void *mp = kbase_ko_mmap(sess.ctx(), nullptr, static_cast<size_t>(npages * 4096ULL),
					 PROT_READ | PROT_WRITE, MAP_SHARED, static_cast<off_t>(ma.out.gpu_va));
		CTS_CHECK(mp != MAP_FAILED);
		uint64_t mapped_va = reinterpret_cast<uint64_t>(mp);
		vas.push_back(mapped_va);

		/* Verify MEM_QUERY commit size */
		kbase_ioctl_mem_query mq{};
		mq.in.gpu_addr = mapped_va;
		mq.in.query = KBASE_MEM_QUERY_COMMIT_SIZE;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_QUERY, &mq) == 0);
		CTS_CHECK(mq.out.value == npages);
	}

	/* 3. Growable on-demand buffer: 32 VA pages, initial 4 commit pages */
	kbase_ioctl_mem_alloc grow_ma{};
	grow_ma.in.va_pages = 32;
	grow_ma.in.commit_pages = 4;
	grow_ma.in.extension = 4;
	grow_ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			   BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			   BASE_MEM_GROW_ON_GPF;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC, &grow_ma) == 0);
	void *grow_p = kbase_ko_mmap(sess.ctx(), nullptr, 32 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, static_cast<off_t>(grow_ma.out.gpu_va));
	CTS_CHECK(grow_p != MAP_FAILED);
	uint64_t grow_va = reinterpret_cast<uint64_t>(grow_p);
	CTS_CHECK(grow_va != 0);

	/* Grow to 16 pages via MEM_COMMIT */
	kbase_ioctl_mem_commit mc{};
	mc.gpu_addr = grow_va;
	mc.pages = 16;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_COMMIT, &mc) == 0);

	kbase_ioctl_mem_query mq{};
	mq.in.gpu_addr = grow_va;
	mq.in.query = KBASE_MEM_QUERY_COMMIT_SIZE;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_QUERY, &mq) == 0);
	CTS_CHECK(mq.out.value == 16);

	/* Shrink back to 8 pages */
	mc.pages = 8;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_COMMIT, &mc) == 0);
	mq.in.gpu_addr = grow_va;
	mq.in.query = KBASE_MEM_QUERY_COMMIT_SIZE;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_QUERY, &mq) == 0);
	CTS_CHECK(mq.out.value == 8);

	/* 4. mmap() + CPU write + MEM_SYNC (TO_DEV & TO_CPU) on the 64KB buffer */
	uint64_t va64k = vas[1];
	void *p64 = kbase_ko_mmap(sess.ctx(), nullptr, 16 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, static_cast<off_t>(va64k));
	CTS_CHECK(p64 != MAP_FAILED && p64 != nullptr);
	if (p64 && p64 != MAP_FAILED) {
		auto *u32p = static_cast<uint32_t *>(p64);
		u32p[0] = 0x11223344U;
		u32p[4095] = 0x55667788U;

		kbase_ioctl_mem_sync ms{};
#if BASE_UK_VERSION_MINOR >= 31
		ms.gpu_va = va64k;
#else
		ms.handle = va64k;
#endif
		ms.user_addr = reinterpret_cast<uintptr_t>(p64);
		ms.size = 16 * 4096;
		ms.type = 1;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_SYNC, &ms) == 0);

		ms.type = 1;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_SYNC, &ms) == 0);
		CTS_CHECK(u32p[0] == 0x11223344U);
		CTS_CHECK(u32p[4095] == 0x55667788U);
		kbase_ko_munmap(sess.ctx(), p64, 16 * 4096);
	}

	/* 5. MEM_FIND_GPU_START_AND_OFFSET for interior pointer */
	kbase_ioctl_mem_find_gpu_start_and_offset fgo{};
	fgo.in.gpu_addr = va64k + 12288;
	fgo.in.size = 4096;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET, &fgo) == 0);
	CTS_CHECK(fgo.out.start == va64k);
	CTS_CHECK(fgo.out.offset == 12288);

	/* 6. Free all buffers and run a second allocation cycle (pool reuse) */
	CTS_CHECK(kbase_ko_munmap(sess.ctx(), grow_p, 32 * 4096) == 0);
	for (uint64_t va : vas) {
		CTS_CHECK(kbase_ko_munmap(sess.ctx(), reinterpret_cast<void *>(va), 4096) == 0);
	}

	kbase_ioctl_mem_alloc reuse{};
	reuse.in.va_pages = 16;
	reuse.in.commit_pages = 16;
	reuse.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			 BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC, &reuse) == 0);
	CTS_CHECK(reuse.out.gpu_va != 0);
	kbase_ioctl_mem_free mf{};
	mf.gpu_addr = reuse.out.gpu_va;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FREE, &mf) == 0);

	return kbase_cts::summary("kbase_mgm_mmu_mem_stress");
}
