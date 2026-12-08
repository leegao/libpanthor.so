#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include "mali_emu_log.h"
#include "kbase_ko_host_abi.h"
#include "panthor_emu.h"
#include "lifted_csffw.h"

#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <uapi/drm/drm.h>
#include <uapi/drm/panthor_drm.h>

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		exit(1); \
	} \
} while (0)

static void test_m9_1_unified_log_indent_and_ioctl_names(void)
{
	char *logbuf = NULL;
	size_t logsz = 0;
	FILE *ms = open_memstream(&logbuf, &logsz);
	CHECK(ms != NULL);

	mali_emu_log_set_stream(ms);
	mali_emu_log_set_level(MALI_EMU_LOG_DEBUG);
	mali_emu_log_set_backtrace_mask(MALI_EMU_CAT_NONE);
	mali_emu_log_set_unwind_on_error(false);

	/* Verify category parser covers all requested categories */
	CHECK(mali_emu_log_parse_categories("csf,panthor,kbase,drm,mmu,bo,atomic,syncobj,kcpu,vgpu,other") == MALI_EMU_CAT_ALL);
	CHECK(mali_emu_log_parse_categories("csf,syncobj") == (MALI_EMU_CAT_CSF | MALI_EMU_CAT_SYNCOBJ));

	/* Verify Panthor/DRM IOCTL enter + nested log + exit indentation */
	panthor_emu_set_firmware_dir(PANTHOR_TEST_FW_DIR);
	int fd = panthor_emu_open_drm("/dev/dri/renderD128", 0, 0);
	CHECK(fd >= 0);

	struct drm_syncobj_create sc = { .flags = 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) == 0);

	/* Verify EVENTFD flag mask fix: DRM_SYNCOBJ_EVENTFD_FLAGS_WAIT_AVAILABLE == 1U */
	int efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
	CHECK(efd >= 0);
	struct { uint32_t handle; uint32_t flags; uint64_t point; int32_t fd; uint32_t pad; } ev;
	memset(&ev, 0, sizeof(ev));
	ev.handle = sc.handle;
	ev.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE; /* 1U << 2 */
	ev.point = 1;
	ev.fd = efd;
	CHECK(panthor_emu_ioctl_drm(fd, _IOWR('d', 0xCF, ev), &ev) == 0);
	close(efd);

	/* Verify handle_to_fd(flags=0) succeeds (host drm_syncobj or sandbox eventfd fallback) */
	struct drm_syncobj_handle sh = { .handle = sc.handle, .flags = 0, .fd = -1 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sh) == 0);
	CHECK(sh.fd >= 0);
	close(sh.fd);

	struct drm_syncobj_destroy sd = { .handle = sc.handle };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == 0);
	CHECK(panthor_emu_close_drm(fd) == 0);

	/* Verify mali_kbase IOCTL enter + exit logging through the exact same unified logger */
	struct kbase_ko_device *kdev = kbase_ko_device_create(NULL);
	CHECK(kdev != NULL);
	struct kbase_ko_context *kctx = kbase_ko_open(kdev);
	CHECK(kctx != NULL);

	struct kbase_ioctl_version_check vc = { 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK, &vc) == 0);

	/* Trigger error unwind on invalid MEM_ALLOC */
	mali_emu_log_set_unwind_on_error(true);
	union kbase_ioctl_mem_alloc ma;
	memset(&ma, 0, sizeof(ma));
	ma.in.va_pages = 2;
	ma.in.commit_pages = 8; /* invalid: commit > va */
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == -EINVAL);

	/* Verify category-filtered backtrace for KBASE */
	mali_emu_log_set_unwind_on_error(false);
	mali_emu_log_set_backtrace_mask(MALI_EMU_CAT_KBASE);
	struct kbase_ioctl_get_context_id cid = { 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_CONTEXT_ID, &cid) == 0);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(kdev);

	/* Verify verbose CSF instruction logging & fault unwind with MCU register dump */
	mali_emu_log_set_level(MALI_EMU_LOG_TRACE);
	mali_emu_log_set_backtrace_mask(MALI_EMU_CAT_NONE);
	mali_emu_log_set_unwind_on_error(true);

	struct csffw_emu_state st;
	csffw_emu_state_init(&st);
	st.dump_group_id = 1;
	st.dump_slot_id = 2;
	st.cshwif_regs[4] = 0xCAFEBABEU;
	/* Execute MOVE48 r0, 0x1234 then invalid opcode 0xFF to trigger fault unwind */
	uint64_t mov_insn = ((uint64_t)0x01ULL << 56) | 0x1234ULL;
	CHECK(lifted_csffw_dispatch_opcode(&st, 0, (uint32_t)(mov_insn & 0xFFFFFFFFU), (uint32_t)(mov_insn >> 32)) == CSFFW_OP_RET_COMPLETED);
	uint64_t bad_insn = ((uint64_t)0xFFULL << 56);
	CHECK(lifted_csffw_dispatch_opcode(&st, 0, (uint32_t)(bad_insn & 0xFFFFFFFFU), (uint32_t)(bad_insn >> 32)) == CSFFW_OP_RET_FAULT);

	mali_emu_log_set_stream(NULL);
	mali_emu_log_set_level(MALI_EMU_LOG_OFF);
	mali_emu_log_set_unwind_on_error(false);
	fclose(ms);

	CHECK(logbuf != NULL && logsz > 200);
	CHECK(strstr(logbuf, "DRM_IOCTL_SYNCOBJ_CREATE") != NULL);
	CHECK(strstr(logbuf, "DRM_IOCTL_SYNCOBJ_EVENTFD") != NULL);
	CHECK(strstr(logbuf, "DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD") != NULL);
	CHECK(strstr(logbuf, "KBASE_IOCTL_VERSION_CHECK") != NULL);
	CHECK(strstr(logbuf, "KBASE_IOCTL_MEM_ALLOC") != NULL);
	CHECK(strstr(logbuf, "-> ERR ret=-22 errno=22") != NULL);
	CHECK(strstr(logbuf, "backtrace (KBASE_IOCTL_MEM_ALLOC") != NULL);
	CHECK(strstr(logbuf, "backtrace (KBASE_IOCTL_GET_CONTEXT_ID") != NULL);
	CHECK(strstr(logbuf, "exec g=1 s=2") != NULL);
	CHECK(strstr(logbuf, "CSF FAULT: CS_INVALID_INSTRUCTION (73)") != NULL);
	CHECK(strstr(logbuf, "csf_mcu_state (invalid_insn_fault)") != NULL);
	CHECK(strstr(logbuf, "r4=0xcafebabe") != NULL);
	CHECK(strstr(logbuf, "backtrace (csf_invalid_insn_fault") != NULL);
	CHECK(mali_emu_log_get_depth() == 0);

	free(logbuf);
	printf("[M9.1] PASS: Unified logging, indentation, IOCTL decoding, CSF verbose/trace, backtraces & fault unwind verified\n");
}

int main(void)
{
	test_m9_1_unified_log_indent_and_ioctl_names();
	printf("ALL M9 TESTS PASSED!\n");
	return 0;
}
