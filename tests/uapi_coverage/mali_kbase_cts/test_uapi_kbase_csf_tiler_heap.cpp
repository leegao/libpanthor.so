#include "kbase_cts_common.hpp"

using namespace kbase_cts;

/*
 * mali_kbase CTS: CSF Tiler Heap Lifecycle & ABI Versioning.
 * Covers: CS_TILER_HEAP_INIT (48), CS_TILER_HEAP_INIT_1_13 (48 legacy ABI),
 *         CS_TILER_HEAP_SIZE (62), CS_TILER_HEAP_TERM (49).
 * Realistic app sequence (ARM DDK graphics renderpass tiler heap):
 *   1. CS_TILER_HEAP_INIT (chunk_size=64 KiB, initial=3, max=8) -> verify gpu_heap_va &
 *      first_chunk_va are non-zero and distinct -> CS_TILER_HEAP_SIZE returns 192 KiB
 *   2. CS_TILER_HEAP_INIT_1_13 (legacy ABI) -> CS_TILER_HEAP_SIZE returns 64 KiB
 *   3. CS_TILER_HEAP_TERM both heaps + verify double-term returns -EINVAL
 *   4. Negative compliance: chunk_size=0, initial_chunks=0, max_chunks < initial_chunks,
 *      CS_TILER_HEAP_SIZE on terminated heap -> -EINVAL
 */
int main()
{
	KbaseSession sess;
	CTS_CHECK(sess.valid());
	CTS_CHECK(sess.handshake_and_set_flags());

	struct kbase_ioctl_mem_jit_init jit {};
	jit.va_pages = 4096;
	jit.max_allocations = 255;
	jit.phys_pages = 4096;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_JIT_INIT, &jit) == 0);

	/* 1. Current CS_TILER_HEAP_INIT + CS_TILER_HEAP_SIZE */
	union kbase_ioctl_cs_tiler_heap_init hi {};
	hi.in.chunk_size = 64 * 1024;
	hi.in.initial_chunks = 3;
	hi.in.max_chunks = 8;
	hi.in.target_in_flight = 4;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_TILER_HEAP_INIT, &hi) == 0);
	CTS_CHECK(hi.out.gpu_heap_va != 0 && hi.out.first_chunk_va != 0);
	CTS_CHECK(hi.out.gpu_heap_va != hi.out.first_chunk_va);

#ifdef KBASE_IOCTL_CS_TILER_HEAP_SIZE
	union kbase_ioctl_cs_tiler_heap_size hs {};
	hs.in.heap_ptr = hi.out.gpu_heap_va;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_TILER_HEAP_SIZE, &hs) == 0);
	CTS_CHECK(hs.out.size == 3ULL * 64ULL * 1024ULL);
	CTS_CHECK(hs.out.peak_size >= hs.out.size);
#endif

	/* 2. Legacy CS_TILER_HEAP_INIT_1_13 */
	union kbase_ioctl_cs_tiler_heap_init_1_13 hi13 {};
	hi13.in.chunk_size = 64 * 1024;
	hi13.in.initial_chunks = 1;
	hi13.in.max_chunks = 4;
	hi13.in.target_in_flight = 2;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_TILER_HEAP_INIT_1_13, &hi13) == 0);
	CTS_CHECK(hi13.out.gpu_heap_va != 0 && hi13.out.gpu_heap_va != hi.out.gpu_heap_va);

#ifdef KBASE_IOCTL_CS_TILER_HEAP_SIZE
	hs = {};
	hs.in.heap_ptr = hi13.out.gpu_heap_va;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_TILER_HEAP_SIZE, &hs) == 0);
	CTS_CHECK(hs.out.size == 64ULL * 1024ULL);
#endif

	/* 3. Terminate both heaps + double-term & post-term size check */
	struct kbase_ioctl_cs_tiler_heap_term ht { hi.out.gpu_heap_va };
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_TILER_HEAP_TERM, &ht) == 0);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_TILER_HEAP_TERM, &ht) == -EINVAL);

#ifdef KBASE_IOCTL_CS_TILER_HEAP_SIZE
	hs = {};
	hs.in.heap_ptr = hi.out.gpu_heap_va;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_TILER_HEAP_SIZE, &hs) == -EINVAL);
#endif

	ht.gpu_heap_va = hi13.out.gpu_heap_va;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_TILER_HEAP_TERM, &ht) == 0);

	/* 4. Negative parameter validation */
	union kbase_ioctl_cs_tiler_heap_init bad {};
	bad.in.chunk_size = 0;
	bad.in.initial_chunks = 1;
	bad.in.max_chunks = 4;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_TILER_HEAP_INIT, &bad) == -EINVAL);

	bad.in.chunk_size = 64 * 1024;
	bad.in.initial_chunks = 0;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_TILER_HEAP_INIT, &bad) == -EINVAL);

	bad.in.initial_chunks = 8;
	bad.in.max_chunks = 4;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_CS_TILER_HEAP_INIT, &bad) == -EINVAL);

	return summary("mali_kbase_cts:csf_tiler_heap");
}
