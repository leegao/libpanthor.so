#ifdef MALI_KBASE_VARIANT_VX504X08X
/*
 * Checkpoint v30 (Milestone M4a) verification test (VX504X08X-r54p3):
 * Exercises the lifted unmodified upstream CSF firmware/reset/diagnostics files:
 *   1. csf/mali_kbase_csf_firmware_no_mali.c (direct global_iface/groups/streams)
 *   2. csf/mali_kbase_csf_reset_gpu.c
 *   3. csf/mali_kbase_csf_mcu_shared_reg.c
 *   4. csf/mali_kbase_csf_firmware_log.c
 *   5. csf/mali_kbase_csf_trace_buffer.c
 *   6. csf/mali_kbase_debug_csf_fault.c
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mali_kbase.h>
#include <mali_kbase_csf_firmware.h>
#include <mali_kbase_reset_gpu.h>
#include <csf/mali_kbase_csf_firmware_log.h>
#include <csf/mali_kbase_csf_trace_buffer.h>
#include <csf/mali_kbase_csf_mcu_shared_reg.h>
#include <csf/mali_kbase_debug_csf_fault.h>
#include <csf/mali_kbase_csf_registers.h>

extern void *kbase_ko_kbdev_create(void);
extern void kbase_ko_kbdev_destroy(void *kbdev_opaque);
extern uint64_t kbase_ko_shim_doorbell_count(void);

static int g_failures = 0;

#define V30_CHECK(cond, msg)                                                   \
	do {                                                                   \
		if (!(cond)) {                                                 \
			fprintf(stderr, "FAIL [line %d]: %s\n", __LINE__,      \
				(msg));                                        \
			g_failures++;                                          \
		}                                                              \
	} while (0)

static void write_output32(void *output, u32 offset, u32 value)
{
	*(volatile u32 *)((u8 *)output + offset) = value;
}

static bool vx_global_request_complete(struct kbase_device *kbdev, u32 mask)
{
	struct kbase_csf_global_iface *glb = &kbdev->csf.global_iface;
	return (kbase_csf_firmware_global_input_read(glb, GLB_REQ) & mask) ==
	       (kbase_csf_firmware_global_output(glb, GLB_ACK) & mask);
}

static void test_fw_io_no_mali(struct kbase_device *kbdev)
{
	struct kbase_csf_global_iface *glb = &kbdev->csf.global_iface;
	struct kbase_csf_cmd_stream_group_info *grp = &glb->groups[1];
	struct kbase_csf_cmd_stream_info *stm = &grp->streams[3];

	/* Global input/output read & write_mask */
	kbase_csf_firmware_global_input(glb, GLB_REQ, 0x00001234U);
	V30_CHECK(kbase_csf_firmware_global_input_read(glb, GLB_REQ) == 0x00001234U,
		  "global_input_read returns written GLB_REQ");
	kbase_csf_firmware_global_input_mask(glb, GLB_REQ, 0x000000A0U, 0x000000F0U);
	V30_CHECK(kbase_csf_firmware_global_input_read(glb, GLB_REQ) == 0x000012A4U,
		  "global_input_mask updates masked bits only");
	write_output32(glb->output, GLB_ACK, 0x000012A4U);
	V30_CHECK(kbase_csf_firmware_global_output(glb, GLB_ACK) == 0x000012A4U,
		  "global_output observes written GLB_ACK");

	/* Group 32-bit input/output read/write */
	kbase_csf_firmware_csg_input(grp, CSG_REQ, 0x00000055U);
	V30_CHECK(kbase_csf_firmware_csg_input_read(grp, CSG_REQ) == 0x00000055U,
		  "csg_input_read returns written CSG_REQ");
	kbase_csf_firmware_csg_input_mask(grp, CSG_REQ, 0x0000000AU, 0x0000000FU);
	V30_CHECK(kbase_csf_firmware_csg_input_read(grp, CSG_REQ) == 0x0000005AU,
		  "csg_input_mask updates masked bits only");
	write_output32(grp->output, CSG_ACK, 0x0000005AU);
	V30_CHECK(kbase_csf_firmware_csg_output(grp, CSG_ACK) == 0x0000005AU,
		  "csg_output observes written CSG_ACK");

	/* Stream input/output read/write */
	kbase_csf_firmware_cs_input(stm, CS_REQ, 0x00000003U);
	V30_CHECK(kbase_csf_firmware_cs_input_read(stm, CS_REQ) == 0x00000003U,
		  "cs_input_read returns written CS_REQ");
	write_output32(stm->output, CS_ACK, 0x00000003U);
	V30_CHECK(kbase_csf_firmware_cs_output(stm, CS_ACK) == 0x00000003U,
		  "cs_output observes written CS_ACK");
}

static void test_firmware_no_mali(struct kbase_device *kbdev)
{
	struct kbase_csf_global_iface *glb = &kbdev->csf.global_iface;

	/* Reset GLB_REQ / GLB_ACK to 0 and test global_request_complete + doorbell ACK */
	kbase_csf_firmware_global_input(glb, GLB_REQ, 0);
	write_output32(glb->output, GLB_ACK, 0);
	V30_CHECK(vx_global_request_complete(kbdev, GLB_REQ_PRFCNT_ENABLE_MASK),
		  "global_request_complete true when REQ==ACK");

	kbase_csf_firmware_global_input_mask(glb, GLB_REQ, GLB_REQ_PRFCNT_ENABLE_MASK,
					     GLB_REQ_PRFCNT_ENABLE_MASK);
	V30_CHECK(!vx_global_request_complete(kbdev, GLB_REQ_PRFCNT_ENABLE_MASK),
		  "global_request_complete false while PRFCNT_ENABLE pending");

	uint64_t db_before = kbase_ko_shim_doorbell_count();
	kbase_csf_ring_doorbell(kbdev, CSF_KERNEL_DOORBELL_NR);
	uint64_t db_after = kbase_ko_shim_doorbell_count();
	V30_CHECK(db_after == db_before + 1ULL,
		  "kbase_csf_ring_doorbell(KERNEL_DB) triggers gpu_model_glb_request_job_irq");
	V30_CHECK(vx_global_request_complete(kbdev, GLB_REQ_PRFCNT_ENABLE_MASK),
		  "no_mali doorbell handler auto-ACKs GLB_REQ_PRFCNT_ENABLE_MASK in GLB_ACK");

	/* Test firmware timeout helper */
	int rc = kbase_csf_firmware_set_timeout(kbdev, 65536ULL);
	V30_CHECK(rc == 0, "kbase_csf_firmware_set_timeout returns 0");
	V30_CHECK(kbase_csf_firmware_global_input_read(glb, GLB_PROGRESS_TIMER) ==
			  (u32)(65536ULL / GLB_PROGRESS_TIMER_TIMEOUT_SCALE),
		  "GLB_PROGRESS_TIMER updated with scaled timeout");

	/* Test MCU core pwroff and GPU idle hysteresis getters/setters */
	(void)kbase_csf_firmware_reset_mcu_core_pwroff_time(kbdev);
	V30_CHECK(kbase_csf_firmware_get_mcu_core_pwroff_time(kbdev) ==
			  DEFAULT_GLB_PWROFF_TIMEOUT_NS,
		  "reset_mcu_core_pwroff_time restores DEFAULT_GLB_PWROFF_TIMEOUT_NS");
	(void)kbase_csf_firmware_set_gpu_idle_hysteresis_time(kbdev, 20000000ULL);
	V30_CHECK(kbase_csf_firmware_get_gpu_idle_hysteresis_time(kbdev) == 20000000ULL,
		  "gpu_idle_hysteresis_time round-trips via lifted firmware_no_mali");

	/* Test global_reinit */
	kbase_csf_firmware_global_input(glb, GLB_REQ, 0);
	write_output32(glb->output, GLB_ACK, 0);
	kbase_csf_firmware_global_reinit(kbdev, 0x7fULL);
	V30_CHECK(kbase_csf_firmware_global_input_read(glb, GLB_ALLOC_EN_LO) == 0x7fU,
		  "firmware_global_reinit writes GLB_ALLOC_EN_LO core mask");
}

static void test_reset_gpu_state_machine(struct kbase_device *kbdev)
{
	V30_CHECK(kbase_reset_gpu_is_not_pending(kbdev),
		  "reset_gpu starts NOT_PENDING");
	V30_CHECK(!kbase_reset_gpu_is_active(kbdev),
		  "reset_gpu is not active initially");

	/* Prevent / allow cycle */
	V30_CHECK(kbase_reset_gpu_try_prevent(kbdev) == 0,
		  "kbase_reset_gpu_try_prevent succeeds when NOT_PENDING");
	kbase_reset_gpu_assert_prevented(kbdev);
	kbase_reset_gpu_allow(kbdev);

	V30_CHECK(kbase_reset_gpu_prevent_and_wait(kbdev) == 0,
		  "kbase_reset_gpu_prevent_and_wait succeeds when NOT_PENDING");
	kbase_reset_gpu_assert_failed_or_prevented(kbdev);
	kbase_reset_gpu_allow(kbdev);

	/* Prepare to reset transition: NOT_PENDING -> PREPARED */
	V30_CHECK(kbase_prepare_to_reset_gpu(kbdev, RESET_FLAGS_NONE),
		  "first kbase_prepare_to_reset_gpu succeeds");
	V30_CHECK(!kbase_reset_gpu_is_not_pending(kbdev),
		  "reset_gpu is pending after prepare");
	V30_CHECK(!kbase_prepare_to_reset_gpu(kbdev, RESET_FLAGS_NONE),
		  "second kbase_prepare_to_reset_gpu returns false while already PREPARED");

	/* Restore to NOT_PENDING for subsequent tests */
	atomic_set(&kbdev->csf.reset.state, KBASE_CSF_RESET_GPU_NOT_PENDING);
	V30_CHECK(kbase_reset_gpu_is_not_pending(kbdev),
		  "reset_gpu restored to NOT_PENDING");
}

static void test_fw_log_trace_fault(struct kbase_device *kbdev)
{
	/* Firmware log init/term */
	int rc = kbase_csf_firmware_log_init(kbdev);
	V30_CHECK(rc == 0, "kbase_csf_firmware_log_init succeeds");
	V30_CHECK(kbdev->csf.fw_log.mode == KBASE_CSF_FIRMWARE_LOG_MODE_MANUAL,
		  "fw_log defaults to MANUAL mode");
	V30_CHECK(atomic_read(&kbdev->csf.fw_log.poll_period_ms) ==
			  KBASE_CSF_FIRMWARE_LOG_POLL_PERIOD_MS_DEFAULT,
		  "fw_log poll_period_ms defaults to 25ms");
	kbase_csf_firmware_log_term(kbdev);

	/* Trace buffers init/term */
	rc = kbase_csf_firmware_trace_buffers_init(kbdev);
	V30_CHECK(rc == 0, "kbase_csf_firmware_trace_buffers_init succeeds");
	kbase_csf_firmware_trace_buffers_term(kbdev);

	/* Debug CSF fault init/term */
	kbase_debug_csf_fault_init(kbdev);
	kbase_debug_csf_fault_term(kbdev);
}

int main(void)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbase_ko_kbdev_create();
	V30_CHECK(kbdev != NULL, "kbase_ko_kbdev_create succeeds");
	if (!kbdev)
		return 1;

	test_fw_io_no_mali(kbdev);
	test_firmware_no_mali(kbdev);
	test_reset_gpu_state_machine(kbdev);
	test_fw_log_trace_fault(kbdev);

	kbase_ko_kbdev_destroy(kbdev);

	if (g_failures == 0) {
		printf("[v30 M4a VX] PASS: all lifted CSF firmware_no_mali, "
		       "reset_gpu, fw_log, trace_buffer, debug_csf_fault checks passed\n");
		return 0;
	}
	fprintf(stderr, "[v30 M4a VX] FAIL: %d checks failed\n", g_failures);
	return 1;
}
#else
/*
 * Checkpoint v30 (Milestone M4a) verification test:
 * Exercises the 7 newly lifted unmodified upstream CSF firmware/reset/diagnostics
 * files (+5,190 LOC):
 *   1. csf/mali_kbase_csf_fw_io_no_mali.c
 *   2. csf/mali_kbase_csf_firmware_no_mali.c
 *   3. csf/mali_kbase_csf_reset_gpu.c
 *   4. csf/mali_kbase_csf_mcu_shared_reg.c
 *   5. csf/mali_kbase_csf_firmware_log.c
 *   6. csf/mali_kbase_csf_trace_buffer.c
 *   7. csf/mali_kbase_debug_csf_fault.c
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mali_kbase.h>
#include <mali_kbase_csf_firmware.h>
#include <mali_kbase_reset_gpu.h>
#include <csf/mali_kbase_csf_firmware_log.h>
#include <csf/mali_kbase_csf_trace_buffer.h>
#include <csf/mali_kbase_csf_mcu_shared_reg.h>
#include <csf/mali_kbase_debug_csf_fault.h>
#include <csf/mali_kbase_csf_registers.h>

extern void *kbase_ko_kbdev_create(void);
extern void kbase_ko_kbdev_destroy(void *kbdev_opaque);
extern uint64_t kbase_ko_shim_doorbell_count(void);
extern void kbase_csf_fw_io_mock_fw_global_write(struct kbase_csf_fw_io *fw_io, u32 offset, u32 value);
extern void kbase_csf_fw_io_mock_fw_group_write(struct kbase_csf_fw_io *fw_io, u32 group, u32 offset, u32 value);
extern void kbase_csf_fw_io_mock_fw_stream_write(struct kbase_csf_fw_io *fw_io, u32 group, u32 stream, u32 offset, u32 value);

static int g_failures = 0;

#define V30_CHECK(cond, msg)                                                   \
	do {                                                                   \
		if (!(cond)) {                                                 \
			fprintf(stderr, "FAIL [line %d]: %s\n", __LINE__,      \
				(msg));                                        \
			g_failures++;                                          \
		}                                                              \
	} while (0)

static void test_fw_io_no_mali(struct kbase_device *kbdev)
{
	struct kbase_csf_fw_io *fw_io = &kbdev->csf.fw_io;
	unsigned long flags = 0;

	V30_CHECK(!kbase_csf_fw_io_check_status_gpu_suspended(fw_io),
		  "fw_io should not start suspended");
	V30_CHECK(kbase_csf_fw_io_open(fw_io, &flags) == 0,
		  "fw_io_open succeeds when GPU is active");

	/* Global input/output read & write_mask */
	kbase_csf_fw_io_global_write(fw_io, GLB_REQ, 0x00001234U);
	V30_CHECK(kbase_csf_fw_io_global_input_read(fw_io, GLB_REQ) == 0x00001234U,
		  "global_input_read returns written GLB_REQ");
	kbase_csf_fw_io_global_write_mask(fw_io, GLB_REQ, 0x000000A0U, 0x000000F0U);
	V30_CHECK(kbase_csf_fw_io_global_input_read(fw_io, GLB_REQ) == 0x000012A4U,
		  "global_write_mask updates masked bits only");
	kbase_csf_fw_io_mock_fw_global_write(fw_io, GLB_ACK, 0x000012A4U);
	V30_CHECK(kbase_csf_fw_io_global_read(fw_io, GLB_ACK) == 0x000012A4U,
		  "global_read observes mock_fw_global_write GLB_ACK");

	/* Group 32-bit and 64-bit input/output read/write */
	kbase_csf_fw_io_group_write(fw_io, 1, CSG_REQ, 0x00000055U);
	V30_CHECK(kbase_csf_fw_io_group_input_read(fw_io, 1, CSG_REQ) == 0x00000055U,
		  "group_input_read returns written CSG_REQ");
	kbase_csf_fw_io_group_write_mask(fw_io, 1, CSG_REQ, 0x0000000AU, 0x0000000FU);
	V30_CHECK(kbase_csf_fw_io_group_input_read(fw_io, 1, CSG_REQ) == 0x0000005AU,
		  "group_write_mask updates masked bits only");
	kbase_csf_fw_io_group_write64(fw_io, 1, CSG_SUSPEND_BUF_LO, 0x0000CAFE12340000ULL);
	V30_CHECK(kbase_csf_fw_io_group_input64_read(fw_io, 1, CSG_SUSPEND_BUF_LO) ==
			  0x0000CAFE12340000ULL,
		  "group_input64_read returns written 64-bit CSG_SUSPEND_BUF");
	kbase_csf_fw_io_mock_fw_group_write(fw_io, 1, CSG_ACK, 0x0000005AU);
	V30_CHECK(kbase_csf_fw_io_group_read(fw_io, 1, CSG_ACK) == 0x0000005AU,
		  "group_read observes mock_fw_group_write CSG_ACK");

	/* Stream input/output read/write */
	kbase_csf_fw_io_stream_write(fw_io, 1, 3, CS_REQ, 0x00000003U);
	V30_CHECK(kbase_csf_fw_io_stream_input_read(fw_io, 1, 3, CS_REQ) == 0x00000003U,
		  "stream_input_read returns written CS_REQ");
	kbase_csf_fw_io_mock_fw_stream_write(fw_io, 1, 3, CS_ACK, 0x00000003U);
	V30_CHECK(kbase_csf_fw_io_stream_read(fw_io, 1, 3, CS_ACK) == 0x00000003U,
		  "stream_read observes mock_fw_stream_write CS_ACK");

	kbase_csf_fw_io_close(fw_io, flags);

	/* Suspended GPU gate: open returns -EPERM, open_force still succeeds */
	kbase_csf_fw_io_set_status_gpu_suspended(fw_io);
	V30_CHECK(kbase_csf_fw_io_check_status_gpu_suspended(fw_io),
		  "fw_io reports GPU suspended after set_status");
	V30_CHECK(kbase_csf_fw_io_open(fw_io, &flags) == -EPERM,
		  "fw_io_open rejects with -EPERM while GPU suspended");
	kbase_csf_fw_io_open_force(fw_io, &flags);
	kbase_csf_fw_io_close(fw_io, flags);
	kbase_csf_fw_io_clear_status_gpu_suspended(fw_io);
	V30_CHECK(!kbase_csf_fw_io_check_status_gpu_suspended(fw_io),
		  "fw_io clears GPU suspended status");
}

static void test_firmware_no_mali(struct kbase_device *kbdev)
{
	struct kbase_csf_fw_io *fw_io = &kbdev->csf.fw_io;

	/* Reset GLB_REQ / GLB_ACK to 0 and test global_request_complete + doorbell ACK */
	kbase_csf_fw_io_global_write(fw_io, GLB_REQ, 0);
	kbase_csf_fw_io_mock_fw_global_write(fw_io, GLB_ACK, 0);
	V30_CHECK(kbase_csf_global_request_complete(kbdev, GLB_REQ_PRFCNT_ENABLE_MASK),
		  "global_request_complete true when REQ==ACK");

	kbase_csf_fw_io_global_write_mask(fw_io, GLB_REQ, GLB_REQ_PRFCNT_ENABLE_MASK,
					  GLB_REQ_PRFCNT_ENABLE_MASK);
	V30_CHECK(!kbase_csf_global_request_complete(kbdev, GLB_REQ_PRFCNT_ENABLE_MASK),
		  "global_request_complete false while PRFCNT_ENABLE pending");

	uint64_t db_before = kbase_ko_shim_doorbell_count();
	kbase_csf_ring_doorbell(kbdev, CSF_KERNEL_DOORBELL_NR);
	uint64_t db_after = kbase_ko_shim_doorbell_count();
	V30_CHECK(db_after == db_before + 1ULL,
		  "kbase_csf_ring_doorbell(KERNEL_DB) triggers gpu_model_glb_request_job_irq");
	V30_CHECK(kbase_csf_global_request_complete(kbdev, GLB_REQ_PRFCNT_ENABLE_MASK),
		  "no_mali doorbell handler auto-ACKs GLB_REQ_PRFCNT_ENABLE_MASK in GLB_ACK");

	/* Test firmware timeout helper */
	int rc = kbase_csf_firmware_set_timeout(kbdev, 65536ULL);
	V30_CHECK(rc == 0, "kbase_csf_firmware_set_timeout returns 0");
	V30_CHECK(kbase_csf_fw_io_global_input_read(fw_io, GLB_PROGRESS_TIMER) ==
			  (u32)(65536ULL / GLB_PROGRESS_TIMER_TIMEOUT_SCALE),
		  "GLB_PROGRESS_TIMER updated with scaled timeout");

	/* Test MCU core pwroff and GPU idle hysteresis getters/setters */
	(void)kbase_csf_firmware_reset_mcu_core_pwroff_time(kbdev);
	V30_CHECK(kbase_csf_firmware_get_mcu_core_pwroff_time(kbdev) ==
			  DEFAULT_GLB_PWROFF_TIMEOUT_NS,
		  "reset_mcu_core_pwroff_time restores DEFAULT_GLB_PWROFF_TIMEOUT_NS");
	(void)kbase_csf_firmware_set_gpu_idle_hysteresis_time(kbdev, 20000000ULL);
	V30_CHECK(kbase_csf_firmware_get_gpu_idle_hysteresis_time(kbdev) == 20000000ULL,
		  "gpu_idle_hysteresis_time round-trips via lifted firmware_no_mali");

	/* Test global_reinit + global_reinit_complete */
	kbase_csf_fw_io_global_write(fw_io, GLB_REQ, 0);
	kbase_csf_fw_io_mock_fw_global_write(fw_io, GLB_ACK, 0);
	kbase_csf_firmware_global_reinit(kbdev, 0x7fULL);
	V30_CHECK(kbase_csf_fw_io_global_input_read(fw_io, GLB_ALLOC_EN_LO) == 0x7fU,
		  "firmware_global_reinit writes GLB_ALLOC_EN_LO core mask");
}

static void test_reset_gpu_state_machine(struct kbase_device *kbdev)
{
	V30_CHECK(kbase_reset_gpu_is_not_pending(kbdev),
		  "reset_gpu starts NOT_PENDING");
	V30_CHECK(!kbase_reset_gpu_is_active(kbdev),
		  "reset_gpu is not active initially");

	/* Prevent / allow cycle */
	V30_CHECK(kbase_reset_gpu_try_prevent(kbdev) == 0,
		  "kbase_reset_gpu_try_prevent succeeds when NOT_PENDING");
	kbase_reset_gpu_assert_prevented(kbdev);
	kbase_reset_gpu_allow(kbdev);

	V30_CHECK(kbase_reset_gpu_prevent_and_wait(kbdev) == 0,
		  "kbase_reset_gpu_prevent_and_wait succeeds when NOT_PENDING");
	kbase_reset_gpu_assert_failed_or_prevented(kbdev);
	kbase_reset_gpu_allow(kbdev);

	/* Prepare to reset transition: NOT_PENDING -> PREPARED */
	V30_CHECK(kbase_prepare_to_reset_gpu(kbdev, RESET_FLAGS_NONE),
		  "first kbase_prepare_to_reset_gpu succeeds");
	V30_CHECK(!kbase_reset_gpu_is_not_pending(kbdev),
		  "reset_gpu is pending after prepare");
	V30_CHECK(!kbase_prepare_to_reset_gpu(kbdev, RESET_FLAGS_NONE),
		  "second kbase_prepare_to_reset_gpu returns false while already PREPARED");

	/* Restore to NOT_PENDING for subsequent tests */
	atomic_set(&kbdev->csf.reset.state, KBASE_CSF_RESET_GPU_NOT_PENDING);
	V30_CHECK(kbase_reset_gpu_is_not_pending(kbdev),
		  "reset_gpu restored to NOT_PENDING");
}

static void test_fw_log_trace_fault(struct kbase_device *kbdev)
{
	/* Firmware log init/term */
	int rc = kbase_csf_firmware_log_init(kbdev);
	V30_CHECK(rc == 0, "kbase_csf_firmware_log_init succeeds");
	V30_CHECK(kbdev->csf.fw_log.mode == KBASE_CSF_FIRMWARE_LOG_MODE_MANUAL,
		  "fw_log defaults to MANUAL mode");
	V30_CHECK(atomic_read(&kbdev->csf.fw_log.poll_period_ms) ==
			  KBASE_CSF_FIRMWARE_LOG_POLL_PERIOD_MS_DEFAULT,
		  "fw_log poll_period_ms defaults to 25ms");
	kbase_csf_firmware_log_term(kbdev);

	/* Trace buffers init/term */
	rc = kbase_csf_firmware_trace_buffers_init(kbdev);
	V30_CHECK(rc == 0, "kbase_csf_firmware_trace_buffers_init succeeds");
	kbase_csf_firmware_trace_buffers_term(kbdev);

	/* Debug CSF fault init/term */
	kbase_debug_csf_fault_init(kbdev);
	kbase_debug_csf_fault_term(kbdev);
}

int main(void)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbase_ko_kbdev_create();
	V30_CHECK(kbdev != NULL, "kbase_ko_kbdev_create succeeds");
	if (!kbdev)
		return 1;

	test_fw_io_no_mali(kbdev);
	test_firmware_no_mali(kbdev);
	test_reset_gpu_state_machine(kbdev);
	test_fw_log_trace_fault(kbdev);

	kbase_ko_kbdev_destroy(kbdev);

	if (g_failures == 0) {
		printf("[v30 M4a] PASS: all lifted CSF fw_io_no_mali, firmware_no_mali, "
		       "reset_gpu, fw_log, trace_buffer, debug_csf_fault checks passed\n");
		return 0;
	}
	fprintf(stderr, "[v30 M4a] FAIL: %d checks failed\n", g_failures);
	return 1;
}
#endif
