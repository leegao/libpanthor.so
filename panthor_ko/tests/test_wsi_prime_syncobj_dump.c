#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#ifndef __user
#define __user
#endif
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <drm/drm.h>
#include <drm/panthor_drm.h>

#include "panthor_emu.h"
#include "lifted_csffw.h"
#include "csffw_dump.h"

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: %s (errno=%d)\n", __FILE__, __LINE__, #cond, errno); \
		exit(1); \
	} \
} while (0)

struct dump_mem_ctx {
	uint64_t base_va;
	uint8_t *buf;
	size_t size;
};

static void *dump_va_xlate(uint64_t gpu_va, size_t bytes, void *user)
{
	struct dump_mem_ctx *m = (struct dump_mem_ctx *)user;
	if (gpu_va < m->base_va || gpu_va + bytes > m->base_va + m->size)
		return NULL;
	return m->buf + (gpu_va - m->base_va);
}

static uint64_t enc_move48(uint8_t dst, uint64_t imm48)
{
	return (1ULL << 56) | ((uint64_t)dst << 48) | (imm48 & 0xFFFFFFFFFFFFULL);
}

static uint64_t enc_move32(uint8_t dst, uint32_t imm32)
{
	return (2ULL << 56) | ((uint64_t)dst << 48) | (uint64_t)imm32;
}

static uint64_t enc_run_compute(void)
{
	return (4ULL << 56) | 2ULL;
}

/* Test V4-01 (SYNCOBJ_HANDLE_TO_FD / FD_TO_HANDLE + IMPORT_SYNC_FILE + eventfd poll),
 * V4-02 (zero-copy PRIME_HANDLE_TO_FD / PRIME_FD_TO_HANDLE),
 * V4-03 (empty SYNCOBJ_WAIT without WAIT_FOR_SUBMIT returns -EINVAL instead of hanging). */
static void test_prime_and_syncobj_ioctls(void)
{
	setenv("PANTHOR_EMU_FW_DIR", PANTHOR_TEST_FW_DIR, 1);
	int fd = panthor_emu_open_drm("/dev/dri/renderD128", O_RDWR, 0);
	CHECK(fd >= 0);

	/* V4-03: Empty binary syncobj + SYNCOBJ_WAIT without WAIT_FOR_SUBMIT -> EINVAL */
	struct drm_syncobj_create sc_empty = { .handle = 0, .flags = 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc_empty) == 0);
	CHECK(sc_empty.handle != 0);

	uint32_t h_arr[1] = { sc_empty.handle };
	struct drm_syncobj_wait sw;
	memset(&sw, 0, sizeof(sw));
	sw.handles = (uintptr_t)h_arr;
	sw.count_handles = 1;
	sw.timeout_nsec = 0x7fffffffffffffffLL;
	sw.flags = 0; /* no WAIT_FOR_SUBMIT */
	errno = 0;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_WAIT, &sw) == -1);
	CHECK(errno == EINVAL);

	/* V4-01: Signaled syncobj -> EXPORT_SYNC_FILE -> poll(POLLIN) -> IMPORT_SYNC_FILE into sc_empty */
	struct drm_syncobj_create sc_sig = { .handle = 0, .flags = DRM_SYNCOBJ_CREATE_SIGNALED };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc_sig) == 0);

	struct drm_syncobj_handle sh_exp;
	memset(&sh_exp, 0, sizeof(sh_exp));
	sh_exp.handle = sc_sig.handle;
	sh_exp.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sh_exp) == 0);
	CHECK(sh_exp.fd >= 0);

	struct pollfd pfd = { .fd = sh_exp.fd, .events = POLLIN, .revents = 0 };
	CHECK(poll(&pfd, 1, 100) == 1);
	CHECK((pfd.revents & POLLIN) != 0);

	/* IMPORT_SYNC_FILE must replace fence on existing input handle sc_empty.handle! */
	struct drm_syncobj_handle sh_imp;
	memset(&sh_imp, 0, sizeof(sh_imp));
	sh_imp.handle = sc_empty.handle;
	sh_imp.flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE;
	sh_imp.fd = sh_exp.fd;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &sh_imp) == 0);
	CHECK(sh_imp.handle == sc_empty.handle);

	/* Now waiting on sc_empty.handle must succeed immediately! */
	sw.timeout_nsec = 0;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_WAIT, &sw) == 0);

	panthor_emu_notify_fd_closed(sh_exp.fd);
	close(sh_exp.fd);

	/* V4-02: Zero-copy PRIME_HANDLE_TO_FD -> PRIME_FD_TO_HANDLE shares physical pages */
	struct drm_panthor_bo_create bo_req;
	memset(&bo_req, 0, sizeof(bo_req));
	bo_req.size = 4096;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_CREATE, &bo_req) == 0);
	CHECK(bo_req.handle != 0);

	struct drm_panthor_bo_mmap_offset mmo1 = { .handle = bo_req.handle, .offset = 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &mmo1) == 0);
	uint32_t *p1 = (uint32_t *)panthor_emu_mmap_drm(
		NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)mmo1.offset);
	CHECK(p1 != MAP_FAILED);
	p1[0] = 0xDEADBEEFU;
	p1[1] = 0x12345678U;

	struct drm_prime_handle ph_exp = { .handle = bo_req.handle, .flags = DRM_CLOEXEC, .fd = -1 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ph_exp) == 0);
	CHECK(ph_exp.fd >= 0);

	struct drm_prime_handle ph_imp = { .handle = 0, .flags = 0, .fd = ph_exp.fd };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph_imp) == 0);
	CHECK(ph_imp.handle != 0 && ph_imp.handle != bo_req.handle);

	struct drm_panthor_bo_mmap_offset mmo2 = { .handle = ph_imp.handle, .offset = 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &mmo2) == 0);
	uint32_t *p2 = (uint32_t *)panthor_emu_mmap_drm(
		NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)mmo2.offset);
	CHECK(p2 != MAP_FAILED);
	CHECK(p2[0] == 0xDEADBEEFU && p2[1] == 0x12345678U);
	p2[2] = 0xCAFEBABEU;
	CHECK(p1[2] == 0xCAFEBABEU);

	close(ph_exp.fd);
	panthor_emu_munmap_drm(p1, 4096);
	panthor_emu_munmap_drm(p2, 4096);
	panthor_emu_close_drm(fd);
}

/* Test unified csffw_dump: CSF (.txt/.bin), entry/exit regs (.json), Valhall shader objc (.bin/.json) */
static void test_csffw_dump_infra(void)
{
	char dump_root[256];
	snprintf(dump_root, sizeof(dump_root), "test_csffw_dump_out_%d", (int)getpid());

	uint8_t arena[8192];
	memset(arena, 0, sizeof(arena));
	struct dump_mem_ctx m = { .base_va = 0x100000ULL, .buf = arena, .size = sizeof(arena) };

	/* +0x000: CSF ring
	 * +0x200: 32-byte Valhall SPD pointing to +0x400
	 * +0x400: 24-byte (3-insn) Valhall shader ending with flow=0xf (END) */
	uint32_t *spd = (uint32_t *)(arena + 0x200);
	spd[0] = 0x80000018U;
	spd[1] = 0x00007000U;
	spd[2] = (uint32_t)((m.base_va + 0x400ULL) & 0xFFFFFFFFULL);
	spd[3] = (uint32_t)((m.base_va + 0x400ULL) >> 32);

	uint64_t *shader = (uint64_t *)(arena + 0x400);
	shader[0] = 0x0091c000000000c8ULL;
	shader[1] = 0x00b4c1011dc04080ULL;
	shader[2] = 0x7861470218000044ULL; /* flow=0xf (END) */

	uint64_t *ring = (uint64_t *)(arena + 0x000);
	ring[0] = enc_move48(16, m.base_va + 0x200ULL); /* r16:r17 = SPD */
	ring[1] = enc_move32(37, 4U);
	ring[2] = enc_move32(38, 2U);
	ring[3] = enc_move32(39, 1U);
	ring[4] = enc_run_compute();

	struct csffw_emu_state emu;
	csffw_emu_state_init(&emu);
	csffw_emu_set_va_translator(&emu, dump_va_xlate, &m);
	csffw_emu_set_dump_config(&emu, dump_root, CSFFW_DUMP_ALL, 0, 2);

	csffw_emu_execute_ring(&emu, m.base_va, 5 * 8U, 1024);

	char path[512];
	struct stat st;
	snprintf(path, sizeof(path), "%s/csf/sub_0001_g0_s2_csf.txt", dump_root);
	CHECK(stat(path, &st) == 0 && st.st_size > 0);
	snprintf(path, sizeof(path), "%s/csf/sub_0001_g0_s2_ring.bin", dump_root);
	CHECK(stat(path, &st) == 0 && st.st_size == 40);
	snprintf(path, sizeof(path), "%s/regs/sub_0001_g0_s2_regs.json", dump_root);
	CHECK(stat(path, &st) == 0 && st.st_size > 100);
	snprintf(path, sizeof(path), "%s/valhall_objc/objc_0001_compute_va100400.bin", dump_root);
	CHECK(stat(path, &st) == 0 && st.st_size == 24);
	snprintf(path, sizeof(path), "%s/valhall_objc/objc_0001_compute_va100400.json", dump_root);
	CHECK(stat(path, &st) == 0 && st.st_size > 50);

	/* Clean up temp test directory */
	char cmd[320];
	snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dump_root);
	(void)system(cmd);
}

int main(void)
{
	test_prime_and_syncobj_ioctls();
	test_csffw_dump_infra();
	printf("PASS: test_wsi_prime_syncobj_dump (V4-01 syncobj FD, V4-02 zero-copy PRIME, V4-03 wait EINVAL, csffw_dump)\n");
	return 0;
}
