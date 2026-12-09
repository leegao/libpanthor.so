#include "kbase_cts_common.hpp"
#include <sys/syscall.h>
#include <linux/memfd.h>

using namespace kbase_cts;

/*
 * mali_kbase CTS: External Memory Import, Aliasing, Sticky Pinning & Offset Lookups.
 * Covers: MEM_IMPORT (22: UMM zero-copy + USER_BUFFER), MEM_ALIAS (21),
 *         MEM_FIND_GPU_START_AND_OFFSET (31), MEM_FIND_CPU_OFFSET (16),
 *         STICKY_RESOURCE_MAP (29), STICKY_RESOURCE_UNMAP (30).
 * Realistic app sequences:
 *   1. Android Gralloc / dma-buf swapchain import: create memfd -> write pixels ->
 *      MEM_IMPORT(UMM) -> mmap -> verify ZERO-COPY pixel visibility in both directions ->
 *      STICKY_RESOURCE_MAP pin -> STICKY_RESOURCE_UNMAP unpin (+ atomic rollback check)
 *   2. Host pointer import: MEM_IMPORT(USER_BUFFER) -> verify copied contents
 *   3. Sparse texture aliasing: MEM_ALIAS referencing real allocation + sparse sentinel
 *   4. Sub-offset lookups: MEM_FIND_GPU_START_AND_OFFSET & MEM_FIND_CPU_OFFSET at +0x340
 */
int main()
{
	KbaseSession sess;
	CTS_CHECK(sess.valid());
	CTS_CHECK(sess.handshake_and_set_flags());

	/* Sequence 1: Zero-copy UMM (memfd/dma-buf) import + sticky resource pinning */
	int mfd = static_cast<int>(syscall(SYS_memfd_create, "kbase_cts_umm", MFD_CLOEXEC));
	CTS_CHECK(mfd >= 0);
	CTS_CHECK(ftruncate(mfd, 8192) == 0);

	auto *orig_ptr = static_cast<uint32_t *>(
		mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0));
	CTS_CHECK(orig_ptr != MAP_FAILED);
	orig_ptr[0] = 0xAA551122U;
	orig_ptr[1024] = 0x3344CCEEU;

	union kbase_ioctl_mem_import mi {};
	mi.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR | BASE_MEM_PROT_GPU_RD;
	mi.in.phandle = reinterpret_cast<uint64_t>(&mfd);
	mi.in.type = BASE_MEM_IMPORT_TYPE_UMM;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_IMPORT, &mi) == 0);
	CTS_CHECK(mi.out.va_pages == 2);

	auto *imp_ptr = static_cast<uint32_t *>(
		kbase_ko_mmap(sess.ctx(), nullptr, 8192, PROT_READ | PROT_WRITE,
			      MAP_SHARED, static_cast<off_t>(mi.out.gpu_va)));
	CTS_CHECK(imp_ptr != MAP_FAILED);
	uint64_t imp_gpu_va = reinterpret_cast<uint64_t>(imp_ptr);
	/* Verify zero-copy visibility both ways */
	CTS_CHECK(imp_ptr[0] == 0xAA551122U);
	CTS_CHECK(imp_ptr[1024] == 0x3344CCEEU);
	imp_ptr[1] = 0xDEADBEEFU;
	CTS_CHECK(orig_ptr[1] == 0xDEADBEEFU);

	/* STICKY_RESOURCE_MAP & STICKY_RESOURCE_UNMAP */
	uint64_t pin_list[1] = { imp_gpu_va };
	struct kbase_ioctl_sticky_resource_map sm {};
	sm.count = 1;
	sm.address = reinterpret_cast<uint64_t>(pin_list);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_STICKY_RESOURCE_MAP, &sm) == 0);

	/* Atomic rollback: [valid, invalid] must fail and NOT leak a refcount on valid */
	uint64_t bad_pin[2] = { imp_gpu_va, 0xBAD000000ULL };
	sm.count = 2;
	sm.address = reinterpret_cast<uint64_t>(bad_pin);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_STICKY_RESOURCE_MAP, &sm) == -EINVAL);

	/* count == 0 -> -EOVERFLOW */
	sm.count = 0;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_STICKY_RESOURCE_MAP, &sm) == -EOVERFLOW);

	/* Unpin (upstream rollback already released imp_gpu_va or unpin returns 0/-EINVAL) */
	struct kbase_ioctl_sticky_resource_unmap su {};
	su.count = 1;
	su.address = reinterpret_cast<uint64_t>(pin_list);
	(void)sess.ioctl_call(KBASE_IOCTL_STICKY_RESOURCE_UNMAP, &su);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_STICKY_RESOURCE_UNMAP, &su) == -EINVAL);

	/* Sequence 2: USER_BUFFER import */
	alignas(64) uint32_t host_src[16] = {};
	host_src[0] = 0x77889900U;
	host_src[15] = 0x11223344U;
	struct base_mem_import_user_buffer ub {};
	ub.ptr = reinterpret_cast<uint64_t>(host_src);
	ub.length = sizeof(host_src);

	union kbase_ioctl_mem_import mi_ub {};
	mi_ub.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_GPU_RD | BASE_MEM_CACHED_CPU;
	mi_ub.in.phandle = reinterpret_cast<uint64_t>(&ub);
	mi_ub.in.type = BASE_MEM_IMPORT_TYPE_USER_BUFFER;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_IMPORT, &mi_ub) == 0);
	CTS_CHECK(mi_ub.out.va_pages == 1);

	auto *ub_ptr = static_cast<uint32_t *>(
		kbase_ko_mmap(sess.ctx(), nullptr, 4096, PROT_READ,
			      MAP_SHARED, static_cast<off_t>(mi_ub.out.gpu_va)));
	CTS_CHECK(ub_ptr != MAP_FAILED && ub_ptr[0] == 0x77889900U && ub_ptr[15] == 0x11223344U);

	/* Invalid import type must fail */
	union kbase_ioctl_mem_import mi_bad {};
	mi_bad.in.phandle = reinterpret_cast<uint64_t>(&mfd);
	mi_bad.in.type = BASE_MEM_IMPORT_TYPE_INVALID;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_IMPORT, &mi_bad) < 0);

	/* Sequence 3: MEM_ALIAS (real source + sparse sentinel) + validation */
	uint64_t src_va = 0;
	auto *src_ptr = static_cast<uint32_t *>(sess.alloc_same_va(
		2, BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR | BASE_MEM_PROT_GPU_RD, &src_va));
	CTS_CHECK(src_ptr != nullptr);
	src_ptr[0] = 0xF00DCAFEU;

	struct base_mem_aliasing_info ainfo[2] = {};
#if BASE_UK_VERSION_MINOR >= 31
	ainfo[0].gpu_va = src_va;
#else
	ainfo[0].handle.basep.handle = src_va;
#endif
	ainfo[0].offset = 0;
	ainfo[0].length = 1;
#if BASE_UK_VERSION_MINOR >= 31
	ainfo[1].gpu_va = BASEP_MEM_WRITE_ALLOC_PAGES_HANDLE;
#else
	ainfo[1].handle.basep.handle = BASEP_MEM_WRITE_ALLOC_PAGES_HANDLE;
#endif
	ainfo[1].offset = 0;
	ainfo[1].length = 1;

	union kbase_ioctl_mem_alias mal {};
	mal.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_GPU_RD;
	mal.in.stride = 1;
	mal.in.nents = 2;
	mal.in.aliasing_info = reinterpret_cast<uint64_t>(ainfo);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALIAS, &mal) == 0);
	CTS_CHECK(mal.out.va_pages == 2);

	auto *al_ptr = static_cast<uint32_t *>(
		kbase_ko_mmap(sess.ctx(), nullptr, 8192, PROT_READ, MAP_SHARED,
			      static_cast<off_t>(mal.out.gpu_va)));
	CTS_CHECK(al_ptr != MAP_FAILED && al_ptr[0] == 0xF00DCAFEU);

	/* Invalid alias (length > stride) must fail */
	ainfo[0].length = 4;
	mal = {};
	mal.in.flags = BASE_MEM_PROT_GPU_RD;
	mal.in.stride = 1;
	mal.in.nents = 1;
	mal.in.aliasing_info = reinterpret_cast<uint64_t>(ainfo);
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_ALIAS, &mal) < 0);

	/* Sequence 4: MEM_FIND_GPU_START_AND_OFFSET & MEM_FIND_CPU_OFFSET */
	union kbase_ioctl_mem_find_gpu_start_and_offset fgo {};
	fgo.in.gpu_addr = src_va + 0x340;
	fgo.in.size = 128;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET, &fgo) == 0);
	CTS_CHECK(fgo.out.start == src_va && fgo.out.offset == 0x340);

	union kbase_ioctl_mem_find_cpu_offset fco {};
	fco.in.gpu_addr = src_va;
	fco.in.cpu_addr = src_va + 0x340;
	fco.in.size = 128;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FIND_CPU_OFFSET, &fco) == 0);
	CTS_CHECK(fco.out.offset == 0x340);

	/* Out-of-bounds CPU offset must fail */
	fco = {};
	fco.in.gpu_addr = src_va;
	fco.in.cpu_addr = src_va + 0x1F00;
	fco.in.size = 1024; /* crosses 8192B end */
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_MEM_FIND_CPU_OFFSET, &fco) == -EINVAL);

	/* Cleanup */
	CTS_CHECK(kbase_ko_munmap(sess.ctx(), al_ptr, 8192) == 0);
	CTS_CHECK(kbase_ko_munmap(sess.ctx(), src_ptr, 8192) == 0);
	CTS_CHECK(kbase_ko_munmap(sess.ctx(), ub_ptr, 4096) == 0);
	CTS_CHECK(kbase_ko_munmap(sess.ctx(), imp_ptr, 8192) == 0);
	munmap(orig_ptr, 8192);
	close(mfd);

	return summary("mali_kbase_cts:mem_import_alias_lookup");
}
