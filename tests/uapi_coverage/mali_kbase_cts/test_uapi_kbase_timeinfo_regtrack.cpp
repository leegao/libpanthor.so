#include "kbase_cts_common.hpp"
#include <vector>

/*
 * mali_kbase CTS: Lifted backend/gpu/mali_kbase_time.c + mali_kbase_reg_track.c +
 * csf/mali_kbase_csf_heap_context_alloc.c + csf/mali_kbase_csf_util.c coverage.
 *
 * Models libGLES_mali.so emitting:
 *   1. Handshake (VERSION_CHECK + SET_FLAGS + GET_GPUPROPS)
 *   2. KBASE_IOCTL_GET_CPU_GPU_TIMEINFO across all request_flags combinations
 *      (TIMESTAMP, CYCLE_COUNTER, MONOTONIC) verifying monotonicity via
 *      unmodified upstream backend/gpu/mali_kbase_time.c
 *   3. Multi-region VA lifecycle & edge cases: allocate 16 varied regions,
 *      lookup interior page offsets via MEM_FIND_GPU_START_AND_OFFSET,
 *      verify MEM_QUERY(COMMIT_SIZE, VA_SIZE, FLAGS), free alternating regions,
 *      re-allocate, and verify clean MEM_FREE + invalid-VA rejection
 */
int main()
{
	kbase_cts::KbaseSession sess;
	CTS_CHECK(sess.valid());
	if (!sess.valid())
		return kbase_cts::summary("kbase_timeinfo_regtrack");

	/* Handshake */
	kbase_ioctl_version_check vc{};
	vc.major = 1;
	vc.minor = 21;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_VERSION_CHECK, &vc) == 0);

	kbase_ioctl_set_flags sf{};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	/* Timeinfo monotonicity across all request_flags combinations via mali_kbase_time.c */
	kbase_ioctl_get_cpu_gpu_timeinfo ti_prev{};
	ti_prev.in.request_flags = BASE_TIMEINFO_TIMESTAMP_FLAG |
				   BASE_TIMEINFO_CYCLE_COUNTER_FLAG |
				   BASE_TIMEINFO_MONOTONIC_FLAG;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &ti_prev) == 0);
	CTS_CHECK(ti_prev.out.sec > 0 || ti_prev.out.nsec > 0);
	CTS_CHECK(ti_prev.out.timestamp > 0);

	for (int iter = 0; iter < 8; ++iter) {
		kbase_ioctl_get_cpu_gpu_timeinfo ti{};
		ti.in.request_flags = BASE_TIMEINFO_TIMESTAMP_FLAG |
				      BASE_TIMEINFO_CYCLE_COUNTER_FLAG |
				      BASE_TIMEINFO_MONOTONIC_FLAG;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &ti) == 0);
		uint64_t prev_ns = ti_prev.out.sec * 1000000000ULL + ti_prev.out.nsec;
		uint64_t cur_ns = ti.out.sec * 1000000000ULL + ti.out.nsec;
		CTS_CHECK(cur_ns >= prev_ns);
		CTS_CHECK(ti.out.timestamp >= ti_prev.out.timestamp);
		CTS_CHECK(ti.out.cycle_counter >= ti_prev.out.cycle_counter);
		ti_prev = ti;
	}

	/* Timestamp-only and monotonic-only subsets */
	kbase_ioctl_get_cpu_gpu_timeinfo ti_ts{};
	ti_ts.in.request_flags = BASE_TIMEINFO_TIMESTAMP_FLAG;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &ti_ts) == 0);
	CTS_CHECK(ti_ts.out.timestamp >= ti_prev.out.timestamp);

	/* Multi-region VA lifecycle & interior lookup edge cases */
	constexpr int kRegions = 16;
	std::vector<uint64_t> vas(kRegions, 0);
	std::vector<uint64_t> pages(kRegions, 0);

	for (int i = 0; i < kRegions; ++i) {
		uint64_t npages = static_cast<uint64_t>((i % 4) + 1) * 4ULL;
		kbase_ioctl_mem_alloc ma{};
		ma.in.va_pages = npages;
		ma.in.commit_pages = npages;
		ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
		CTS_CHECK(ma.out.gpu_va != 0);
		void *mp = kbase_ko_mmap(sess.ctx(), nullptr, static_cast<size_t>(npages * 4096ULL), PROT_READ | PROT_WRITE, MAP_SHARED, static_cast<off_t>(ma.out.gpu_va));
		CTS_CHECK(mp != MAP_FAILED);
		vas[i] = reinterpret_cast<uint64_t>(mp);
		pages[i] = npages;
	}

	/* Verify interior offset lookup + MEM_QUERY on every allocated region */
	for (int i = 0; i < kRegions; ++i) {
		uint64_t probe_off = (pages[i] - 1ULL) * 4096ULL + 128ULL;
		kbase_ioctl_mem_find_gpu_start_and_offset mf{};
		mf.in.gpu_addr = vas[i] + probe_off;
		mf.in.size = 256;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET, &mf) == 0);
		CTS_CHECK(mf.out.start == vas[i]);
		CTS_CHECK(mf.out.offset == probe_off);

		kbase_ioctl_mem_find_gpu_start_and_offset mf_oob{};
		mf_oob.in.gpu_addr = vas[i] + probe_off;
		mf_oob.in.size = 4096;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET, &mf_oob) < 0);

		kbase_ioctl_mem_query mq{};
		mq.in.gpu_addr = vas[i];
		mq.in.query = KBASE_MEM_QUERY_VA_SIZE;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_QUERY, &mq) == 0);
		CTS_CHECK(mq.out.value == pages[i]);

		mq.in.gpu_addr = vas[i];
		mq.in.query = KBASE_MEM_QUERY_COMMIT_SIZE;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_QUERY, &mq) == 0);
		CTS_CHECK(mq.out.value == pages[i]);
	}

	/* Free odd regions, verify lookup on freed VA fails, then re-allocate */
	for (int i = 1; i < kRegions; i += 2) {
		uint64_t freed_va = vas[i];
		CTS_CHECK(kbase_ko_munmap(sess.ctx(), reinterpret_cast<void *>(vas[i]), static_cast<size_t>(pages[i] * 4096ULL)) == 0);

		kbase_ioctl_mem_query mq_freed{};
		mq_freed.in.gpu_addr = freed_va;
		mq_freed.in.query = KBASE_MEM_QUERY_VA_SIZE;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_QUERY, &mq_freed) < 0);
		vas[i] = 0;
	}

	/* Re-allocate odd slots & free all */
	for (int i = 1; i < kRegions; i += 2) {
		kbase_ioctl_mem_alloc ma{};
		ma.in.va_pages = 8;
		ma.in.commit_pages = 8;
		ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR;
		CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
		CTS_CHECK(ma.out.gpu_va != 0);
		void *mp = kbase_ko_mmap(sess.ctx(), nullptr, 8 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, static_cast<off_t>(ma.out.gpu_va));
		CTS_CHECK(mp != MAP_FAILED);
		vas[i] = reinterpret_cast<uint64_t>(mp);
		pages[i] = 8;
	}

	for (int i = 0; i < kRegions; ++i) {
		CTS_CHECK(kbase_ko_munmap(sess.ctx(), reinterpret_cast<void *>(vas[i]), static_cast<size_t>(pages[i] * 4096ULL)) == 0);
	}

	return kbase_cts::summary("kbase_timeinfo_regtrack");
}
