/* SPDX-License-Identifier: MIT */
/*
 * Minimal Panthor weak-hook glue.
 * All 11/11 upstream drivers/gpu/drm/panthor .c files (including panthor_gem.c
 * and panthor_devfreq.c) are now compiled unmodified directly from kernel_subset/.
 */
#include "drm/ukshim_drm_base.h"
#include "panthor_device.h"

__attribute__((weak))
void panthor_sched_report_fw_events(struct panthor_device *ptdev, u32 events)
{
	(void)ptdev;
	(void)events;
}

__attribute__((weak))
void panthor_sched_report_mmu_fault(struct panthor_device *ptdev)
{
	(void)ptdev;
}

__attribute__((weak))
void panthor_sched_prepare_for_vm_destruction(struct panthor_device *ptdev)
{
	(void)ptdev;
}
