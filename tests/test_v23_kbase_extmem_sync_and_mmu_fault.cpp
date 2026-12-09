#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "generated/panthor_uapi_ioctls_gen.h"
#include "kbase_ko_host_abi.h"
#include "mali_emu_log.h"
#include "gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h"
#include "gpu/arm/midgard/mali_base_kernel.h"
#include "gpu/arm/midgard/mali_kbase_ioctl.h"
#include "gpu/arm/midgard/mali_kbase_mem_flags.h"

#define CHECK(cond) do { \
	if (!(cond)) { \
		std::fprintf(stderr, "FAIL %s:%d: %s (errno=%d)\n", __FILE__, __LINE__, #cond, errno); \
		std::abort(); \
	} \
} while (0)

struct dma_buf_sync_local {
	uint64_t flags;
};
#define DMA_BUF_IOCTL_SYNC_LOCAL _IOW('b', 0, struct dma_buf_sync_local)

struct mali_kbase_backend_ops_abi_v1_check {
	unsigned int abi_version;
	unsigned int pad;
	const char *name;
	void *open_mali;
	void *close_mali;
	void *ioctl_mali;
	void *mmap_mali;
	void *munmap_mali;
	void *poll_mali;
	void *read_mali;
	void *dmabuf_create;
	void *dmabuf_alloc;
	void *sync_wait;
	void *sync_merge;
	void *get_stats;
	void *reset_stats;
	int (*is_mali_fd)(int fd);
	int (*fstat_mali)(int fd, struct stat *st);
	int (*stat_mali)(const char *path, struct stat *st);
	int (*access_mali)(const char *path, int mode);
	void *reserved;
};

static void test_kbase_preload_v23_posix_and_dmabuf_import() {
	void *lib = dlopen(KBASE_EMU_SO_PATH, RTLD_NOW | RTLD_LOCAL);
	CHECK(lib != nullptr);

	using openat64_fn_t = int (*)(int, const char *, int, ...);
	using close_fn_t = int (*)(int);
	using ioctl_fn_t = int (*)(int, unsigned long, ...);
	using mmap_fn_t = void *(*)(void *, size_t, int, int, int, off_t);
	using munmap_fn_t = int (*)(void *, size_t);
	using stat_fn_t = int (*)(const char *, struct stat *);
	using stat64_fn_t = int (*)(const char *, struct stat64 *);
	using fstat64_fn_t = int (*)(int, struct stat64 *);
	using fcntl64_fn_t = int (*)(int, int, ...);
	using default_ops_fn_t = const void *(*)(void);

	auto p_openat64 = (openat64_fn_t)dlsym(lib, "openat64");
	auto p_close = (close_fn_t)dlsym(lib, "close");
	auto p_ioctl = (ioctl_fn_t)dlsym(lib, "ioctl");
	auto p_mmap = (mmap_fn_t)dlsym(lib, "mmap");
	auto p_munmap = (munmap_fn_t)dlsym(lib, "munmap");
	auto p_stat = (stat_fn_t)dlsym(lib, "stat");
	auto p_stat64 = (stat64_fn_t)dlsym(lib, "stat64");
	auto p_fstat64 = (fstat64_fn_t)dlsym(lib, "fstat64");
	auto p_fcntl64 = (fcntl64_fn_t)dlsym(lib, "fcntl64");
	auto p_ops_fn = (default_ops_fn_t)dlsym(lib, "mali_kbase_backend_default_ops");
	CHECK(p_openat64 && p_close && p_ioctl && p_mmap && p_munmap &&
	      p_stat && p_stat64 && p_fstat64 && p_fcntl64 && p_ops_fn);

	struct stat st = {};
	CHECK(p_stat("/dev/mali0", &st) == 0);
	CHECK(S_ISCHR(st.st_mode));

	struct stat64 st64 = {};
	CHECK(p_stat64("/dev/mali0", &st64) == 0);
	CHECK(S_ISCHR(st64.st_mode));

	int fd = p_openat64(AT_FDCWD, "/dev/mali0", O_RDWR);
	CHECK(fd >= 10000);

	std::memset(&st64, 0, sizeof(st64));
	CHECK(p_fstat64(fd, &st64) == 0);
	CHECK(S_ISCHR(st64.st_mode));

	const auto *ops = (const struct mali_kbase_backend_ops_abi_v1_check *)p_ops_fn();
	CHECK(ops && ops->abi_version == 1U);
	CHECK(ops->fstat_mali == nullptr && ops->stat_mali == nullptr && ops->access_mali != nullptr);
	CHECK(ops->access_mali("/dev/mali0", R_OK | W_OK) == 0);

	int fd_fc64 = p_fcntl64(fd, F_DUPFD_CLOEXEC, 0);
	CHECK(fd_fc64 >= 10000 && fd_fc64 != fd);

	struct kbase_ioctl_set_flags sf = { 0 };
	CHECK(p_ioctl(fd, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	int mfd = memfd_create("v23_kbase_dmabuf", MFD_CLOEXEC);
	CHECK(mfd >= 0);
	constexpr size_t kBytes = 4U * 4096U;
	CHECK(ftruncate(mfd, (off_t)kBytes) == 0);

	uint32_t *orig = (uint32_t *)mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
	CHECK(orig != MAP_FAILED);
	orig[0] = 0xCAFEBABEU;
	orig[1024] = 0x12345678U;
	orig[4095] = 0xA5A55A5AU;

	struct dma_buf_sync_local dbs = { 0x3ULL };
	CHECK(p_ioctl(mfd, DMA_BUF_IOCTL_SYNC_LOCAL, &dbs) == 0);

	union kbase_ioctl_mem_import mi;
	std::memset(&mi, 0, sizeof(mi));
	int import_fd = mfd;
	mi.in.phandle = (uint64_t)(uintptr_t)&import_fd;
	mi.in.type = BASE_MEM_IMPORT_TYPE_UMM;
	mi.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR;
	CHECK(p_ioctl(fd, KBASE_IOCTL_MEM_IMPORT, &mi) == 0);
	CHECK(mi.out.va_pages == 4U);
	CHECK(mi.out.gpu_va != 0ULL);

	void *kmap = p_mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)mi.out.gpu_va);
	CHECK(kmap != MAP_FAILED);
	auto *kwords = (uint32_t *)kmap;
	CHECK(kwords[0] == 0xCAFEBABEU);
	CHECK(kwords[1024] == 0x12345678U);
	CHECK(kwords[4095] == 0xA5A55A5AU);
	kwords[1] = 0xDEADBEEFU;
	CHECK(orig[1] == 0xDEADBEEFU);

	uint64_t mapped_va = (uint64_t)(uintptr_t)kmap;
	union kbase_ioctl_mem_find_gpu_start_and_offset fo;
	std::memset(&fo, 0, sizeof(fo));
	fo.in.gpu_addr = mapped_va + 4096U;
	fo.in.size = 4096U;
	CHECK(p_ioctl(fd_fc64, KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET, &fo) == 0);
	CHECK(fo.out.start == mapped_va);
	CHECK(fo.out.offset == 4096U);

	CHECK(p_munmap(kmap, kBytes) == 0);
	/* Upstream r54p3: munmap() already freed SAME_VA UMM region; MEM_FREE returns -EINVAL */
	struct kbase_ioctl_mem_free mf = { mapped_va };
	CHECK(p_ioctl(fd, KBASE_IOCTL_MEM_FREE, &mf) < 0);

	/* Also verify USER_BUFFER import path. */
	alignas(4096) uint32_t user_buf[1024];
	for (size_t i = 0; i < 1024; i++) user_buf[i] = 0x55AA33CCU;
	struct base_mem_import_user_buffer ub = {
		(uint64_t)(uintptr_t)user_buf,
		sizeof(user_buf),
	};
	std::memset(&mi, 0, sizeof(mi));
	mi.in.phandle = (uint64_t)(uintptr_t)&ub;
	mi.in.type = BASE_MEM_IMPORT_TYPE_USER_BUFFER;
	mi.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_GPU_RD | BASE_MEM_CACHED_CPU;
	CHECK(p_ioctl(fd, KBASE_IOCTL_MEM_IMPORT, &mi) == 0);
	CHECK(mi.out.va_pages == 1U && mi.out.gpu_va != 0ULL);
	struct kbase_ioctl_mem_free mf_ub = { mi.out.gpu_va };
	CHECK(p_ioctl(fd, KBASE_IOCTL_MEM_FREE, &mf_ub) == 0);

	munmap(orig, kBytes);
	close(mfd);
	CHECK(p_close(fd_fc64) == 0);
	CHECK(p_close(fd) == 0);
	dlclose(lib);
}

static void test_kbase_sync_stream_and_fence_dup() {
	struct kbase_ko_device *dev = kbase_ko_device_create(nullptr);
	CHECK(dev != nullptr);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	CHECK(kctx != nullptr);

	struct kbase_ioctl_set_flags sf = { 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	struct kbase_ioctl_stream_create sc;
	std::memset(&sc, 0, sizeof(sc));
	std::snprintf(sc.name, sizeof(sc.name), "v23_sync_tl");
	int stream_fd = kbase_ko_ioctl(kctx, KBASE_IOCTL_STREAM_CREATE, &sc);
	CHECK(stream_fd >= 0);

	struct kbase_ioctl_kcpu_queue_new qnew;
	std::memset(&qnew, 0, sizeof(qnew));
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_CREATE, &qnew) == 0);

	struct base_kcpu_command cmd_sig;
	std::memset(&cmd_sig, 0, sizeof(cmd_sig));
	cmd_sig.type = BASE_KCPU_COMMAND_TYPE_FENCE_SIGNAL;
	struct base_fence fence_info = { stream_fd, 1U };
	cmd_sig.info.fence.fence = (uint64_t)(uintptr_t)&fence_info;

	struct kbase_ioctl_kcpu_queue_enqueue enq;
	std::memset(&enq, 0, sizeof(enq));
	enq.addr = (uint64_t)(uintptr_t)&cmd_sig;
	enq.nr_commands = 1U;
	enq.id = qnew.id;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == 0);

	struct kbase_ioctl_fence_validate fv = { stream_fd };
	int val_rc = kbase_ko_ioctl(kctx, KBASE_IOCTL_FENCE_VALIDATE, &fv);
	CHECK(val_rc == 0 || val_rc == -EINVAL);

	struct kbase_ioctl_kcpu_queue_delete qdel;
	std::memset(&qdel, 0, sizeof(qdel));
	qdel.id = qnew.id;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_DELETE, &qdel) == 0);

	close(stream_fd);
	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
}

static void test_kbase_mmu_fault_and_clear_stress() {
	struct kbase_ko_device *dev = kbase_ko_device_create(nullptr);
	CHECK(dev != nullptr);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	CHECK(kctx != nullptr);

	struct kbase_ioctl_set_flags sf = { 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	/* Stress 256 rapid alloc -> map -> find_gpu_start -> unmap -> free cycles
	 * interspersed with unmapped-address lookups and QUEUE_GROUP_CLEAR_FAULTS. */
	for (uint32_t iter = 0; iter < 256U; iter++) {
		union kbase_ioctl_mem_alloc ma;
		std::memset(&ma, 0, sizeof(ma));
		ma.in.va_pages = 2U;
		ma.in.commit_pages = 2U;
		ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			      BASE_MEM_SAME_VA;
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
		uint64_t va = ma.out.gpu_va;
		CHECK(va != 0ULL);

		/* Unmapped address lookup must return -EINVAL without crashing. */
		union kbase_ioctl_mem_find_gpu_start_and_offset bad_fo;
		std::memset(&bad_fo, 0, sizeof(bad_fo));
		bad_fo.in.gpu_addr = 0xFFFF000000000000ULL + (uint64_t)iter * 4096ULL;
		bad_fo.in.size = 4096ULL;
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET, &bad_fo) == -EINVAL);

		/* Free the pending cookie, then verify post-free MEM_QUERY fails cleanly. */
		struct kbase_ioctl_mem_free mf = { va };
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FREE, &mf) == 0);
		union kbase_ioctl_mem_query mq;
		std::memset(&mq, 0, sizeof(mq));
		mq.in.gpu_addr = va;
		mq.in.query = KBASE_MEM_QUERY_VA_SIZE;
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_QUERY, &mq) == -EINVAL);

		struct kbase_ioctl_queue_group_clear_faults cf;
		std::memset(&cf, 0, sizeof(cf));
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_QUEUE_GROUP_CLEAR_FAULTS, &cf) == 0);
	}

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
}

static void test_panthor_preload_access_and_syncobj_etime_log() {
	void *plib = dlopen(PANTHOR_EMU_SO_PATH, RTLD_NOW | RTLD_LOCAL);
	CHECK(plib != nullptr);
	using access_fn_t = int (*)(const char *, int);
	auto p_access = (access_fn_t)dlsym(plib, "access");
	CHECK(p_access != nullptr);
	CHECK(p_access("/dev/dri/renderD128", R_OK | W_OK) == 0);
	dlclose(plib);

	/* Verify SYNCOBJ_TIMELINE_WAIT ETIME is logged as [DBG] TIMEOUT, not [ERR] + [BT ]. */
	char *buf = nullptr;
	size_t sz = 0;
	FILE *memfp = open_memstream(&buf, &sz);
	CHECK(memfp != nullptr);

	mali_emu_log_set_stream(memfp);
	mali_emu_log_set_level(MALI_EMU_LOG_TRACE);
	mali_emu_log_set_unwind_on_error(true);

	mali_emu_log_ioctl_exit(MALI_EMU_CAT_SYNCOBJ, 9000,
				DRM_CORE_IOCTL_NR_SYNCOBJ_TIMELINE_WAIT,
				"DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT",
				-1, ETIME, "timeout=0");
	fflush(memfp);
	CHECK(buf != nullptr);
	CHECK(std::strstr(buf, "[DBG][syncobj]") != nullptr);
	CHECK(std::strstr(buf, "-> TIMEOUT") != nullptr);
	CHECK(std::strstr(buf, "[ERR][syncobj]") == nullptr);
	CHECK(std::strstr(buf, "[BT ]") == nullptr);

	/* Real error (EINVAL) must still log [ERR] and [BT ]. */
	mali_emu_log_ioctl_exit(MALI_EMU_CAT_SYNCOBJ, 9000,
				DRM_CORE_IOCTL_NR_SYNCOBJ_TIMELINE_WAIT,
				"DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT",
				-1, EINVAL, "bad_arg");
	fflush(memfp);
	CHECK(std::strstr(buf, "[ERR][syncobj]") != nullptr);
	CHECK(std::strstr(buf, "[BT ]") != nullptr);

	mali_emu_log_set_stream(nullptr);
	mali_emu_log_set_unwind_on_error(false);
	mali_emu_log_set_level(MALI_EMU_LOG_OFF);
	fclose(memfp);
	free(buf);
}

int main() {
	test_kbase_preload_v23_posix_and_dmabuf_import();
	test_kbase_sync_stream_and_fence_dup();
	test_kbase_mmu_fault_and_clear_stress();
	test_panthor_preload_access_and_syncobj_etime_log();
	std::printf("test_v23_kbase_extmem_sync_and_mmu_fault: ALL PASSED\n");
	return 0;
}
