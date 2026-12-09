/* SPDX-License-Identifier: MIT */
/*
 * Checkpoint v40 (Phase G5.2 + G4.2 preload) verification test:
 *   - epoll_ctl / epoll_wait / epoll_pwait on virtual /dev/mali0 fd via libmali_kbase_emu.so
 *   - mprotect() enforcement against lifted VMA permissions (RO vs RW)
 *   - DMA_BUF_IOCTL_SYNC valid/invalid flag validation via preload ioctl()
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef MALI_USE_CSF
#define MALI_USE_CSF 1
#endif
#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>

static int g_checks = 0;

#define V40P_CHECK(cond)                                                           \
	do {                                                                       \
		g_checks++;                                                        \
		if (!(cond)) {                                                     \
			fprintf(stderr, "FAIL [%s:%d]: %s (errno=%d)\n",           \
				__FILE__, __LINE__, #cond, errno);                 \
			exit(1);                                                   \
		}                                                                  \
	} while (0)

typedef int (*open_fn_t)(const char *, int, ...);
typedef int (*close_fn_t)(int);
typedef int (*ioctl_fn_t)(int, unsigned long, ...);
typedef void *(*mmap_fn_t)(void *, size_t, int, int, int, off_t);
typedef int (*munmap_fn_t)(void *, size_t);
typedef ssize_t (*read_fn_t)(int, void *, size_t);
typedef int (*epoll_ctl_fn_t)(int, int, int, struct epoll_event *);
typedef int (*epoll_wait_fn_t)(int, struct epoll_event *, int, int);
typedef int (*epoll_pwait_fn_t)(int, struct epoll_event *, int, int, const sigset_t *);
typedef int (*mprotect_fn_t)(void *, size_t, int);

int main(void)
{
	printf("=== Checkpoint v40: Preload epoll + mprotect + DMA_BUF_IOCTL_SYNC ===\n");

	void *h = dlopen(KBASE_EMU_SO_PATH, RTLD_NOW | RTLD_LOCAL);
	V40P_CHECK(h != NULL);

	open_fn_t p_open = (open_fn_t)dlsym(h, "open");
	close_fn_t p_close = (close_fn_t)dlsym(h, "close");
	ioctl_fn_t p_ioctl = (ioctl_fn_t)dlsym(h, "ioctl");
	mmap_fn_t p_mmap = (mmap_fn_t)dlsym(h, "mmap");
	munmap_fn_t p_munmap = (munmap_fn_t)dlsym(h, "munmap");
	read_fn_t p_read = (read_fn_t)dlsym(h, "read");
	epoll_ctl_fn_t p_epoll_ctl = (epoll_ctl_fn_t)dlsym(h, "epoll_ctl");
	epoll_wait_fn_t p_epoll_wait = (epoll_wait_fn_t)dlsym(h, "epoll_wait");
	epoll_pwait_fn_t p_epoll_pwait = (epoll_pwait_fn_t)dlsym(h, "epoll_pwait");
	mprotect_fn_t p_mprotect = (mprotect_fn_t)dlsym(h, "mprotect");

	V40P_CHECK(p_open && p_close && p_ioctl && p_mmap && p_munmap && p_read);
	V40P_CHECK(p_epoll_ctl && p_epoll_wait && p_epoll_pwait && p_mprotect);

	int fd = p_open("/dev/mali0", O_RDWR);
	V40P_CHECK(fd >= 0);

	struct kbase_ioctl_version_check ver = { 1, 30 };
	V40P_CHECK(p_ioctl(fd, KBASE_IOCTL_VERSION_CHECK_RESERVED, &ver) == 0);
	struct kbase_ioctl_set_flags sf = { 0 };
	V40P_CHECK(p_ioctl(fd, KBASE_IOCTL_SET_FLAGS, &sf) == 0);
	void *track = p_mmap(NULL, 4096, PROT_NONE, MAP_SHARED, fd, (off_t)BASE_MEM_MAP_TRACKING_HANDLE);
	V40P_CHECK(track != MAP_FAILED);

	/* 1. epoll_ctl / epoll_wait / epoll_pwait on virtual /dev/mali0 fd */
	int epfd = epoll_create1(EPOLL_CLOEXEC);
	V40P_CHECK(epfd >= 0);

	struct epoll_event ev;
	memset(&ev, 0, sizeof(ev));
	ev.events = EPOLLIN;
	ev.data.u64 = 0x563430ULL;
	V40P_CHECK(p_epoll_ctl(epfd, EPOLL_CTL_ADD, fd, &ev) == 0);

	struct epoll_event out_ev;
	memset(&out_ev, 0, sizeof(out_ev));
	/* Idle: epoll_wait and epoll_pwait must time out with 0 events. */
	V40P_CHECK(p_epoll_wait(epfd, &out_ev, 1, 5) == 0);
	V40P_CHECK(p_epoll_pwait(epfd, &out_ev, 1, 5, NULL) == 0);

	/* Trigger a real CSF event via KBASE_IOCTL_CS_EVENT_SIGNAL. */
	V40P_CHECK(p_ioctl(fd, KBASE_IOCTL_CS_EVENT_SIGNAL) == 0);

	int n = p_epoll_wait(epfd, &out_ev, 1, 100);
	V40P_CHECK(n == 1);
	V40P_CHECK((out_ev.events & EPOLLIN) != 0);
	V40P_CHECK(out_ev.data.u64 == 0x563430ULL);

	/* Drain the 64-byte event notification via preload read(). */
	uint8_t ev_buf[64];
	ssize_t rd = p_read(fd, ev_buf, sizeof(ev_buf));
	V40P_CHECK(rd == 64);
	V40P_CHECK(p_epoll_pwait(epfd, &out_ev, 1, 5, NULL) == 0);

	V40P_CHECK(p_epoll_ctl(epfd, EPOLL_CTL_DEL, fd, NULL) == 0);
	close(epfd);
	printf("  [PASS] G5.2 epoll_ctl/epoll_wait/epoll_pwait on virtual /dev/mali0 fd\n");

	/* 2. mprotect() enforcement on lifted /dev/mali0 VMA */
	union kbase_ioctl_mem_alloc ma_ro;
	memset(&ma_ro, 0, sizeof(ma_ro));
	ma_ro.in.va_pages = 2;
	ma_ro.in.commit_pages = 2;
	ma_ro.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA;
	V40P_CHECK(p_ioctl(fd, KBASE_IOCTL_MEM_ALLOC, &ma_ro) == 0);

	void *ro_ptr = p_mmap(NULL, 2 * 4096, PROT_READ, MAP_SHARED, fd, (off_t)ma_ro.out.gpu_va);
	V40P_CHECK(ro_ptr != MAP_FAILED);

	/* Keeping PROT_READ is allowed; escalating to PROT_WRITE on a RO VMA must fail (-EACCES). */
	V40P_CHECK(p_mprotect(ro_ptr, 4096, PROT_READ) == 0);
	errno = 0;
	V40P_CHECK(p_mprotect(ro_ptr, 4096, PROT_READ | PROT_WRITE) == -1);
	V40P_CHECK(errno == EACCES);
	V40P_CHECK(p_munmap(ro_ptr, 2 * 4096) == 0);

	/* RW allocation allows toggling PROT_READ <-> PROT_READ|PROT_WRITE. */
	union kbase_ioctl_mem_alloc ma_rw;
	memset(&ma_rw, 0, sizeof(ma_rw));
	ma_rw.in.va_pages = 1;
	ma_rw.in.commit_pages = 1;
	ma_rw.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			 BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA;
	V40P_CHECK(p_ioctl(fd, KBASE_IOCTL_MEM_ALLOC, &ma_rw) == 0);
	void *rw_ptr = p_mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)ma_rw.out.gpu_va);
	V40P_CHECK(rw_ptr != MAP_FAILED);
	V40P_CHECK(p_mprotect(rw_ptr, 4096, PROT_READ) == 0);
	V40P_CHECK(p_mprotect(rw_ptr, 4096, PROT_READ | PROT_WRITE) == 0);
	V40P_CHECK(p_munmap(rw_ptr, 4096) == 0);
	printf("  [PASS] G5.2 mprotect() enforces lifted VMA permissions (RO->RW rejected with EACCES)\n");

	/* 3. DMA_BUF_IOCTL_SYNC valid and invalid flags via preload ioctl() */
	int mfd = (int)syscall(SYS_memfd_create, "v40_sync_test", 0U);
	V40P_CHECK(mfd >= 0);
	V40P_CHECK(ftruncate(mfd, 4096) == 0);

	struct dma_buf_sync dbs;
	dbs.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW;
	V40P_CHECK(p_ioctl(mfd, DMA_BUF_IOCTL_SYNC, &dbs) == 0);
	dbs.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW;
	V40P_CHECK(p_ioctl(mfd, DMA_BUF_IOCTL_SYNC, &dbs) == 0);
	dbs.flags = ~DMA_BUF_SYNC_VALID_FLAGS_MASK;
	errno = 0;
	V40P_CHECK(p_ioctl(mfd, DMA_BUF_IOCTL_SYNC, &dbs) == -1);
	V40P_CHECK(errno == EINVAL);
	close(mfd);
	printf("  [PASS] G4.2 DMA_BUF_IOCTL_SYNC valid/invalid flags via preload ioctl()\n");

	V40P_CHECK(p_munmap(track, 4096) == 0);
	V40P_CHECK(p_close(fd) == 0);
	V40P_CHECK(dlclose(h) == 0);

	printf("=== ALL v40 PRELOAD TESTS PASSED (%d checks) ===\n", g_checks);
	return 0;
}
