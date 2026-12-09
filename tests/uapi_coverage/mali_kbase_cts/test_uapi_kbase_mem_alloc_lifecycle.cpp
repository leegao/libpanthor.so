#include "kbase_cts_common.hpp"

using namespace kbase_cts;

/*
 * mali_kbase CTS: Core Memory Allocation Lifecycle.
 * Covers: MEM_ALLOC (5), MEM_ALLOC_EX (59), MEM_QUERY (6), MEM_COMMIT (20),
 *         MEM_FLAGS_CHANGE (23), MEM_SYNC (15), MEM_FREE (7), + mmap/munmap.
 * Realistic app sequences:
 *   1. Growable SAME_VA uniform buffer: MEM_ALLOC(va=8, commit=2) -> mmap -> write ->
 *      MEM_QUERY(COMMIT_SIZE, VA_SIZE, FLAGS) -> MEM_COMMIT(grow to 6, shrink to 4,
 *      over-commit 9 -> -EINVAL) -> MEM_FLAGS_CHANGE(mutable vs immutable SAME_VA) ->
 *      MEM_SYNC(valid & invalid VA) -> munmap -> MEM_FREE (+ double-free -EINVAL)
 *   2. BASE_MEM_CSF_EVENT auto-SAME_VA promotion check
 *   3. MEM_ALLOC_EX with explicit fixed_address (FIXED_VA descriptor pool)
 */
int main()
{
	KbaseSession sess;
	CTS_CHECK(sess.valid());
	CTS_CHECK(sess.handshake_and_set_flags());

	/* Sequence 1: Growable SAME_VA buffer lifecycle */
	union kbase_ioctl_mem_alloc ma {};
	ma.in.va_pages = 8;
	ma.in.commit_pages = 2;
	ma.in.extension = 2;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
		      BASE_MEM_SAME_VA | BASE_MEM_GROW_ON_GPF;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
	CTS_CHECK(ma.out.gpu_va != 0);

	auto *ptr = static_cast<uint32_t *>(
		kbase_ko_mmap(sess.ctx(), nullptr, 8 * 4096, PROT_READ | PROT_WRITE,
			      MAP_SHARED, static_cast<off_t>(ma.out.gpu_va)));
	CTS_CHECK(ptr != MAP_FAILED);
	uint64_t gpu_va = reinterpret_cast<uint64_t>(ptr);
	ptr[0] = 0x12345678U;
	ptr[1023] = 0x87654321U;

	/* MEM_QUERY: COMMIT_SIZE, VA_SIZE, FLAGS, invalid query */
	union kbase_ioctl_mem_query mq {};
	mq.in.gpu_addr = gpu_va;
	mq.in.query = KBASE_MEM_QUERY_COMMIT_SIZE;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_QUERY, &mq) == 0);
	CTS_CHECK(mq.out.value == 2);

	mq = {};
	mq.in.gpu_addr = gpu_va;
	mq.in.query = KBASE_MEM_QUERY_VA_SIZE;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_QUERY, &mq) == 0);
	CTS_CHECK(mq.out.value == 8);

	mq = {};
	mq.in.gpu_addr = gpu_va;
	mq.in.query = KBASE_MEM_QUERY_FLAGS;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_QUERY, &mq) == 0);
	CTS_CHECK((mq.out.value & BASE_MEM_SAME_VA) != 0);

	mq = {};
	mq.in.gpu_addr = gpu_va;
	mq.in.query = 0xDEADU;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_QUERY, &mq) == -EINVAL);

	/* MEM_COMMIT: grow to 6, shrink to 4, over-commit 9 -> -EINVAL */
	struct kbase_ioctl_mem_commit mc {};
	mc.gpu_addr = gpu_va;
	mc.pages = 6;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_COMMIT, &mc) == 0);

	mc.pages = 4;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_COMMIT, &mc) == 0);

	mc.pages = 9;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_COMMIT, &mc) == -EINVAL);

	mq = {};
	mq.in.gpu_addr = gpu_va;
	mq.in.query = KBASE_MEM_QUERY_COMMIT_SIZE;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_QUERY, &mq) == 0);
	CTS_CHECK(mq.out.value == 4);

	/* MEM_FLAGS_CHANGE: valid mutable flag vs immutable SAME_VA rejection */
	struct kbase_ioctl_mem_flags_change fc {};
	fc.gpu_va = gpu_va;
	fc.flags = BASE_MEM_DONT_NEED;
	fc.mask = BASE_MEM_DONT_NEED;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FLAGS_CHANGE, &fc) == 0);

	fc.mask = BASE_MEM_SAME_VA;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FLAGS_CHANGE, &fc) == -EINVAL);

	fc.gpu_va = gpu_va + 128; /* unaligned */
	fc.mask = BASE_MEM_DONT_NEED;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FLAGS_CHANGE, &fc) == -EINVAL);

	/* MEM_SYNC: valid & unknown VA rejection */
	struct kbase_ioctl_mem_sync ms {};
#if BASE_UK_VERSION_MINOR >= 31
	ms.gpu_va = gpu_va;
#else
	ms.handle = gpu_va;
#endif
	ms.user_addr = gpu_va;
	ms.size = 4096;
	ms.type = 1;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_SYNC, &ms) == 0);

#if BASE_UK_VERSION_MINOR >= 31
	ms.gpu_va = 0xDEADBEEF000ULL;
#else
	ms.handle = 0xDEADBEEF000ULL;
#endif
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_SYNC, &ms) == -EINVAL);

	CTS_CHECK(kbase_ko_munmap(sess.ctx(), ptr, 8 * 4096) == 0);
	CTS_CHECK(sess.free_va(gpu_va) == -EINVAL); /* munmap already freed SAME_VA */

	/* Sequence 2: BASE_MEM_CSF_EVENT (1<<19) auto-promotes to SAME_VA */
	union kbase_ioctl_mem_alloc ev_ma {};
	ev_ma.in.va_pages = 1;
	ev_ma.in.commit_pages = 1;
	ev_ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			 BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | (1ULL << 19);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC, &ev_ma) == 0);
	CTS_CHECK((ev_ma.out.flags & BASE_MEM_SAME_VA) != 0);
	CTS_CHECK(sess.free_va(ev_ma.out.gpu_va) == 0);

	/* Sequence 3: MEM_ALLOC_EX with explicit fixed_address */
	union kbase_ioctl_mem_alloc_ex mae {};
	mae.in.va_pages = 2;
	mae.in.commit_pages = 2;
	mae.in.flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_FIXED;
	mae.in.fixed_address = 0x800300000000ULL;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC_EX, &mae) == 0);
	CTS_CHECK(mae.out.gpu_va == 0x800300000000ULL);
	CTS_CHECK(sess.free_va(mae.out.gpu_va) == 0);

	return summary("mali_kbase_cts:mem_alloc_lifecycle");
}
