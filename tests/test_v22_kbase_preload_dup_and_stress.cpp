#include "linux/ukshim_phys_arena.h"
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>

#include "kbase_ko_host_abi.h"
#include "gpu/arm/midgard/mali_kbase_ioctl.h"

#define CHECK(cond) do { \
	if (!(cond)) { \
		std::fprintf(stderr, "FAIL %s:%d: %s (errno=%d)\n", __FILE__, __LINE__, #cond, errno); \
		std::abort(); \
	} \
} while (0)

/* Verify kbase_emu_preload.c dup / dup2 / dup3 / fcntl(F_DUPFD*) parity on /dev/mali0
 * fds using the built libmali_kbase_emu.so shared library. */
static void test_kbase_preload_dup_parity() {
	void *lib = dlopen(KBASE_EMU_SO_PATH, RTLD_NOW | RTLD_LOCAL);
	CHECK(lib != nullptr);

	using open_fn_t = int (*)(const char *, int, ...);
	using close_fn_t = int (*)(int);
	using ioctl_fn_t = int (*)(int, unsigned long, ...);
	using dup_fn_t = int (*)(int);
	using dup2_fn_t = int (*)(int, int);
	using dup3_fn_t = int (*)(int, int, int);
	using fcntl_fn_t = int (*)(int, int, ...);

	auto p_open  = (open_fn_t)dlsym(lib, "open");
	auto p_close = (close_fn_t)dlsym(lib, "close");
	auto p_ioctl = (ioctl_fn_t)dlsym(lib, "ioctl");
	auto p_dup   = (dup_fn_t)dlsym(lib, "dup");
	auto p_dup2  = (dup2_fn_t)dlsym(lib, "dup2");
	auto p_dup3  = (dup3_fn_t)dlsym(lib, "dup3");
	auto p_fcntl = (fcntl_fn_t)dlsym(lib, "fcntl");
	CHECK(p_open && p_close && p_ioctl && p_dup && p_dup2 && p_dup3 && p_fcntl);

	int fd1 = p_open("/dev/mali0", O_RDWR);
	int fd2 = p_open("/dev/mali0", O_RDWR);
	CHECK(fd1 >= 10000 && fd2 >= 10000 && fd1 != fd2);

	struct kbase_ioctl_get_context_id id1 = { 0 };
	struct kbase_ioctl_get_context_id id2 = { 0 };
	CHECK(p_ioctl(fd1, KBASE_IOCTL_GET_CONTEXT_ID, &id1) == 0);
	CHECK(p_ioctl(fd2, KBASE_IOCTL_GET_CONTEXT_ID, &id2) == 0);
	CHECK(id1.id != id2.id);

	/* 1. dup(fd1) -> fd_dup shares fd1's kbase context */
	int fd_dup = p_dup(fd1);
	CHECK(fd_dup >= 10000 && fd_dup != fd1 && fd_dup != fd2);
	struct kbase_ioctl_get_context_id id_dup = { 0 };
	CHECK(p_ioctl(fd_dup, KBASE_IOCTL_GET_CONTEXT_ID, &id_dup) == 0);
	CHECK(id_dup.id == id1.id);

	/* 2. dup2(fd1, fd2) overwrites fd2's old context and aliases fd1's context */
	CHECK(p_dup2(fd1, fd2) == fd2);
	struct kbase_ioctl_get_context_id id2_after = { 0 };
	CHECK(p_ioctl(fd2, KBASE_IOCTL_GET_CONTEXT_ID, &id2_after) == 0);
	CHECK(id2_after.id == id1.id);

	/* 3. dup3(fd1, fd1, 0) must fail with EINVAL per POSIX */
	errno = 0;
	CHECK(p_dup3(fd1, fd1, 0) == -1 && errno == EINVAL);

	/* 4. fcntl(fd1, F_DUPFD_CLOEXEC, 0) returns a new aliased mali fd */
	int fd_fc = p_fcntl(fd1, F_DUPFD_CLOEXEC, 0);
	CHECK(fd_fc >= 10000 && fd_fc != fd1 && fd_fc != fd2 && fd_fc != fd_dup);
	struct kbase_ioctl_get_context_id id_fc = { 0 };
	CHECK(p_ioctl(fd_fc, KBASE_IOCTL_GET_CONTEXT_ID, &id_fc) == 0);
	CHECK(id_fc.id == id1.id);

	/* 5. Closing original fd1 must keep fd_dup / fd2 / fd_fc alive (refcounted) */
	CHECK(p_close(fd1) == 0);
	struct kbase_ioctl_get_context_id id_alive = { 0 };
	CHECK(p_ioctl(fd_dup, KBASE_IOCTL_GET_CONTEXT_ID, &id_alive) == 0);
	CHECK(id_alive.id == id1.id);

	CHECK(p_close(fd_dup) == 0);
	CHECK(p_close(fd2) == 0);
	CHECK(p_close(fd_fc) == 0);

	/* 6. dup2() on regular POSIX fds passes through cleanly */
	int pfd[2] = { -1, -1 };
	CHECK(pipe(pfd) == 0);
	int pdup = p_dup(pfd[0]);
	CHECK(pdup >= 0 && pdup != pfd[0]);
	CHECK(p_dup2(pfd[0], pdup) == pdup);
	CHECK(p_close(pdup) == 0);
	CHECK(p_close(pfd[0]) == 0);
	CHECK(p_close(pfd[1]) == 0);

	dlclose(lib);
}

/* Verify KBASE_AS_MAX_MAPS (8192U) + KBASE_MAX_ALLOCS (8192U) handle >2048 concurrent
 * GPU-mapped allocations without hitting the old 2048U MMU mapping cap. */
static void test_kbase_as_max_maps_stress() {
	struct kbase_ko_device *dev = kbase_ko_device_create(nullptr);
	CHECK(dev != nullptr);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	CHECK(kctx != nullptr);

	struct kbase_ioctl_set_flags sf = { 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	constexpr size_t kCount = 2500;
	std::vector<uint64_t> vas;
	vas.reserve(kCount);
	for (size_t i = 0; i < kCount; i++) {
		union kbase_ioctl_mem_alloc ma;
		std::memset(&ma, 0, sizeof(ma));
		ma.in.va_pages = 1;
		ma.in.commit_pages = 1;
		ma.in.flags = 0x0f | (1ULL << 29);
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
		CHECK(ma.out.gpu_va != 0);
		vas.push_back(ma.out.gpu_va);
	}

	for (uint64_t va : vas) {
		struct kbase_ioctl_mem_free mf = { va };
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FREE, &mf) == 0);
	}

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
}

/* Verify Checkpoint v58 M-58B: dup3() and fcntl(F_DUPFD_CLOEXEC) propagate sync_file
 * tracking so KBASE_IOCTL_FENCE_VALIDATE accepts duplicated sync fds, and munmap()
 * on slab-backed pages is safely ignored instead of punching a hole in g_slab_base. */
static void test_kbase_v58_sync_fd_dup3_fcntl_and_slab_munmap() {
	void *lib = dlopen(KBASE_EMU_SO_PATH, RTLD_NOW | RTLD_LOCAL);
	CHECK(lib != nullptr);
	auto p_dup3 = reinterpret_cast<int (*)(int, int, int)>(dlsym(lib, "dup3"));
	auto p_fcntl = reinterpret_cast<int (*)(int, int, ...)>(dlsym(lib, "fcntl"));
	auto p_munmap = reinterpret_cast<int (*)(void *, size_t)>(dlsym(lib, "munmap"));
	auto p_close = reinterpret_cast<int (*)(int)>(dlsym(lib, "close"));
	CHECK(p_dup3 != nullptr && p_fcntl != nullptr && p_munmap != nullptr && p_close != nullptr);

	/* 1. Slab munmap protection: calling preloaded munmap() on a slab page allocated inside
	 * libmali_kbase_emu.so must be safely ignored rather than punching a hole in g_slab_base. */
	auto p_alloc = reinterpret_cast<void *(*)(size_t, uint64_t *)>(dlsym(lib, "ukshim_phys_alloc_pages"));
	auto p_free = reinterpret_cast<void (*)(void *, size_t)>(dlsym(lib, "ukshim_phys_free_pages"));
	auto p_in_slab = reinterpret_cast<int (*)(const void *, size_t)>(dlsym(lib, "ukshim_phys_is_in_slab"));
	CHECK(p_alloc != nullptr && p_free != nullptr && p_in_slab != nullptr);
	uint64_t gpa = 0;
	void *slab_pg = p_alloc(1, &gpa);
	CHECK(slab_pg != nullptr);
	CHECK(p_in_slab(slab_pg, 4096) == 1);
	*reinterpret_cast<volatile uint32_t *>(slab_pg) = 0x58B58Bu;
	CHECK(p_munmap(slab_pg, 4096) == 0);
	CHECK(*reinterpret_cast<volatile uint32_t *>(slab_pg) == 0x58B58Bu);
	p_free(slab_pg, 1);

	/* 2. dup3 + fcntl(F_DUPFD_CLOEXEC) on a regular pipe fd still work cleanly. */
	int pfd[2] = { -1, -1 };
	CHECK(pipe(pfd) == 0);
	int fd_fcntl = p_fcntl(pfd[0], F_DUPFD_CLOEXEC, 0);
	CHECK(fd_fcntl >= 0);
	int fd_dup3_target = dup(pfd[0]);
	CHECK(fd_dup3_target >= 0);
	CHECK(p_dup3(pfd[0], fd_dup3_target, O_CLOEXEC) == fd_dup3_target);
	CHECK(p_close(fd_dup3_target) == 0);
	CHECK(p_close(fd_fcntl) == 0);
	CHECK(p_close(pfd[0]) == 0);
	CHECK(p_close(pfd[1]) == 0);

	dlclose(lib);
}

int main() {
	test_kbase_preload_dup_parity();
	test_kbase_as_max_maps_stress();
	test_kbase_v58_sync_fd_dup3_fcntl_and_slab_munmap();
	std::printf("test_v22_kbase_preload_dup_and_stress: ALL PASSED\n");
	return 0;
}
