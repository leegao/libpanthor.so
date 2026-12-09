#include "kbase_cts_common.hpp"
#include <vector>

using namespace kbase_cts;

/*
 * mali_kbase CTS: Memory Zone Initialization & Debug Memory Profiling.
 * Covers: MEM_JIT_INIT (14), MEM_EXEC_INIT (38), MEM_PROFILE_ADD (27).
 * Realistic app sequence (ARM DDK context init + debug memory profile dump):
 *   1. MEM_JIT_INIT configures JIT VA pool (1024 pages, max 255 allocs)
 *   2. MEM_EXEC_INIT configures executable shader VA zone (valid & va_pages=0 -> -EINVAL)
 *   3. MEM_PROFILE_ADD uploads text profile snapshot -> replaces snapshot ->
 *      negative compliance: len=0 (-ENOMEM), len > 64 KiB (-EINVAL), buffer=0 (-EFAULT)
 */
int main()
{
	KbaseSession sess;
	CTS_CHECK(sess.valid());
	CTS_CHECK(sess.handshake_and_set_flags());

	/* 1. MEM_JIT_INIT */
	struct kbase_ioctl_mem_jit_init jit {};
	jit.va_pages = 1024;
	jit.max_allocations = 64;
	jit.trim_level = 20;
	jit.group_id = 0;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_JIT_INIT, &jit) == 0);

	/* 2. MEM_EXEC_INIT (valid & zero-pages rejection) */
	struct kbase_ioctl_mem_exec_init ei {};
	ei.va_pages = 512;
#if BASE_UK_VERSION_MINOR >= 31
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_EXEC_INIT, &ei) == 0);
#else
	/* VX504X08X (UAPI 1.30) pre-initializes EXEC_VA_ZONE on CSF and returns -EPERM. */
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_EXEC_INIT, &ei) == -EPERM);
#endif

	ei.va_pages = 0;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_EXEC_INIT, &ei) == -EINVAL);

	/* 3. MEM_PROFILE_ADD */
	const char *snap1 = "channel=vk_device total_bytes=1048576\n";
	struct kbase_ioctl_mem_profile_add mp {};
	mp.buffer = reinterpret_cast<uint64_t>(snap1);
	mp.len = static_cast<uint32_t>(std::strlen(snap1));
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_PROFILE_ADD, &mp) == 0);

	const char *snap2 = "channel=vk_device total_bytes=2097152\n";
	mp.buffer = reinterpret_cast<uint64_t>(snap2);
	mp.len = static_cast<uint32_t>(std::strlen(snap2));
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_PROFILE_ADD, &mp) == 0);

	/* Negative compliance matching upstream kbase_api_mem_profile_add */
	mp.len = 0;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_PROFILE_ADD, &mp) == -ENOMEM);

	std::vector<char> huge(320000, 'A'); /* > upstream KBASE_MEM_PROFILE_MAX_BUF_SIZE (311560) */
	mp.buffer = reinterpret_cast<uint64_t>(huge.data());
	mp.len = static_cast<uint32_t>(huge.size());
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_PROFILE_ADD, &mp) == -EINVAL);

	mp.buffer = 0;
	mp.len = 16;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_PROFILE_ADD, &mp) == -EFAULT);

	return summary("mali_kbase_cts:mem_jit_exec_profile");
}
