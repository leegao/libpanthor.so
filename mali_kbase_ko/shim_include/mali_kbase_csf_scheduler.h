#ifndef _KBASE_UKSHIM_CSF_SCHEDULER_H_
#define _KBASE_UKSHIM_CSF_SCHEDULER_H_

#include <mali_kbase.h>
#include <mali_kbase_csf_registers.h>

#ifndef KBASEP_CSG_NR_INVALID
#define KBASEP_CSG_NR_INVALID ((s8)-1)
#endif
#ifndef KBASEP_IF_NR_INVALID
#define KBASEP_IF_NR_INVALID ((s8)-1)
#endif
#ifndef MAX_QUEUE_GROUP_NUM
#define MAX_QUEUE_GROUP_NUM 256U
#endif
#ifndef KBASEP_USER_DB_NR_INVALID
#define KBASEP_USER_DB_NR_INVALID ((s8)-1)
#endif

static inline void kbase_csf_scheduler_lock(struct kbase_device *kbdev) { if (kbdev) mutex_lock(&kbdev->csf.scheduler.lock); }
static inline void kbase_csf_scheduler_unlock(struct kbase_device *kbdev) { if (kbdev) mutex_unlock(&kbdev->csf.scheduler.lock); }
static inline u32 kbase_csf_fw_io_group_input_read(struct kbase_csf_fw_io *fw_io, u32 csg_nr, u32 reg) { (void)fw_io; (void)csg_nr; (void)reg; return 0; }
static inline u32 kbase_csf_fw_io_group_read(struct kbase_csf_fw_io *fw_io, u32 csg_nr, u32 reg) { (void)fw_io; (void)csg_nr; (void)reg; return 0; }
static inline void kbase_csf_fw_io_group_write_mask(struct kbase_csf_fw_io *fw_io, u32 csg_nr, u32 reg, u32 val, u32 mask) { (void)fw_io; (void)csg_nr; (void)reg; (void)val; (void)mask; }
static inline u32 kbase_csf_fw_io_stream_input_read(struct kbase_csf_fw_io *fw_io, u32 csg_nr, u32 csi_nr, u32 reg) { (void)fw_io; (void)csg_nr; (void)csi_nr; (void)reg; return 0; }
static inline u32 kbase_csf_fw_io_stream_read(struct kbase_csf_fw_io *fw_io, u32 csg_nr, u32 csi_nr, u32 reg) { (void)fw_io; (void)csg_nr; (void)csi_nr; (void)reg; return 0; }
static inline u64 kbase_csf_fw_io_stream_read64(struct kbase_csf_fw_io *fw_io, u32 csg_nr, u32 csi_nr, u32 reg) { (void)fw_io; (void)csg_nr; (void)csi_nr; (void)reg; return 0; }
static inline void kbase_csf_ring_csg_doorbell(struct kbase_device *kbdev, int slot) { (void)kbdev; (void)slot; }
static inline void kbase_csf_scheduler_pm_active(struct kbase_device *kbdev) { (void)kbdev; }
static inline void kbase_csf_scheduler_pm_idle(struct kbase_device *kbdev) { (void)kbdev; }
static inline int kbase_csf_scheduler_wait_mcu_active(struct kbase_device *kbdev) { (void)kbdev; return 0; }
static inline const char *kbase_csf_queue_group_state_str(u32 state) { (void)state; return "ACTIVE"; }


static inline long kbase_csf_timeout_in_jiffies(unsigned int timeout_ms) { return (long)timeout_ms; }
static inline void bitmap_zero(unsigned long *dst, unsigned int nbits) { memset(dst, 0, BITS_TO_LONGS(nbits) * sizeof(unsigned long)); }
static inline bool bitmap_empty(const unsigned long *src, unsigned int nbits)
{
	return find_first_bit(src, nbits) >= nbits;
}
static inline s8 kbase_csf_scheduler_group_get_slot(struct kbase_queue_group *group)
{
	return group ? group->csg_nr : KBASEP_CSG_NR_INVALID;
}
static inline bool kbase_csf_scheduler_queue_has_trace(struct kbase_queue *queue)
{
	(void)queue;
	return false;
}
static inline void kbase_csf_scheduler_spin_lock(struct kbase_device *kbdev, unsigned long *flags)
{
	(void)kbdev;
	if (flags) *flags = 0;
}
static inline void kbase_csf_scheduler_spin_unlock(struct kbase_device *kbdev, unsigned long flags)
{
	(void)kbdev; (void)flags;
}
static inline int kbase_csf_fw_io_open(struct kbase_csf_fw_io *fw_io, unsigned long *flags)
{
	(void)fw_io;
	if (flags) *flags = 0;
	return 0;
}
static inline void kbase_csf_fw_io_close(struct kbase_csf_fw_io *fw_io, unsigned long flags)
{
	(void)fw_io; (void)flags;
}
static inline void kbase_csf_ring_csg_slots_doorbell(struct kbase_device *kbdev, u32 slot_bitmap)
{
	(void)kbdev; (void)slot_bitmap;
}

#endif /* _KBASE_UKSHIM_CSF_SCHEDULER_H_ */
