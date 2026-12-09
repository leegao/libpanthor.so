#ifndef _KBASE_SHIM_MALI_KBASE_CSF_FIRMWARE_H_
#define _KBASE_SHIM_MALI_KBASE_CSF_FIRMWARE_H_

#include <mali_kbase.h>
#include <linux/device.h>

#ifndef CSF_FIRMWARE_ENTRY_READ
#define CSF_FIRMWARE_ENTRY_READ       (1ul << 0)
#define CSF_FIRMWARE_ENTRY_WRITE      (1ul << 1)
#define CSF_FIRMWARE_ENTRY_EXECUTE    (1ul << 2)
#define CSF_FIRMWARE_ENTRY_CACHE_MODE (3ul << 3)
#define CSF_FIRMWARE_ENTRY_PROTECTED  (1ul << 5)
#define CSF_FIRMWARE_ENTRY_SHARED     (1ul << 30)
#define CSF_FIRMWARE_ENTRY_ZERO       (1ul << 31)
#endif


#ifndef GLB_PROGRESS_TIMER_TIMEOUT_MAX
#define GLB_PROGRESS_TIMER_TIMEOUT_MAX 0xFFFFFFFFULL
#endif

/* kbase_device_set_timeout now provided by lifted device/mali_kbase_device.c */

int kbase_csf_scheduler_killable_wait_mcu_active(struct kbase_device *kbdev);

/* Provided by lifted csf/mali_kbase_csf_firmware_no_mali.c */
void kbase_csf_read_firmware_memory(struct kbase_device *kbdev, u32 gpu_addr, u32 *value);
void kbase_csf_update_firmware_memory(struct kbase_device *kbdev, u32 gpu_addr, u32 value);
void kbase_csf_read_firmware_memory_exe(struct kbase_device *kbdev, u32 gpu_addr, u32 *value);
void kbase_csf_update_firmware_memory_exe(struct kbase_device *kbdev, u32 gpu_addr, u32 value);
void kbase_csf_ring_doorbell(struct kbase_device *kbdev, int doorbell_nr);
bool kbase_csf_global_request_complete(struct kbase_device *kbdev, u32 const req_mask);
int kbase_csf_firmware_req_core_dump(struct kbase_device * const kbdev);
void kbase_csf_firmware_global_reinit(struct kbase_device *kbdev, u64 core_mask);
bool kbase_csf_firmware_global_reinit_complete(struct kbase_device *kbdev);
void kbase_csf_firmware_update_core_attr(struct kbase_device *kbdev,
					 bool update_core_pwroff_timer,
					 bool update_core_mask, u64 core_mask);
bool kbase_csf_firmware_core_attr_updated(struct kbase_device *kbdev);
void kbase_csf_firmware_trigger_reload(struct kbase_device *kbdev);
void kbase_csf_firmware_reload_completed(struct kbase_device *kbdev);
u64 kbase_csf_firmware_get_gpu_idle_hysteresis_time(struct kbase_device *kbdev);
u32 kbase_csf_firmware_set_gpu_idle_hysteresis_time(struct kbase_device *kbdev, u64 dur);
u64 kbase_csf_firmware_get_mcu_core_pwroff_time(struct kbase_device *kbdev);
u32 kbase_csf_firmware_set_mcu_core_pwroff_time(struct kbase_device *kbdev, u64 dur);
u32 kbase_csf_firmware_reset_mcu_core_pwroff_time(struct kbase_device *kbdev);
int kbase_csf_firmware_early_init(struct kbase_device *kbdev);
void kbase_csf_firmware_early_term(struct kbase_device *kbdev);
int kbase_csf_firmware_late_init(struct kbase_device *kbdev);
int kbase_csf_firmware_load_init(struct kbase_device *kbdev);
void kbase_csf_firmware_unload_term(struct kbase_device *kbdev);
void kbase_csf_firmware_enable_gpu_idle_timer(struct kbase_device *kbdev);
void kbase_csf_firmware_disable_gpu_idle_timer(struct kbase_device *kbdev);
void kbase_csf_firmware_ping(struct kbase_device *kbdev);
int kbase_csf_firmware_ping_wait(struct kbase_device *kbdev, unsigned int wait_timeout_ms);
void kbase_csf_firmware_trigger_gpu_suspend(struct kbase_device *kbdev);
int kbase_csf_firmware_wait_for_gpu_suspend(struct kbase_device *kbdev);
int kbase_csf_firmware_set_timeout(struct kbase_device *kbdev, u64 timeout);
void kbase_csf_enter_protected_mode(struct kbase_device *kbdev);
int kbase_csf_wait_protected_mode_enter(struct kbase_device *kbdev);
void kbase_csf_firmware_trigger_mcu_halt(struct kbase_device *kbdev);
void kbase_csf_firmware_enable_mcu(struct kbase_device *kbdev);
void kbase_csf_firmware_trigger_mcu_sleep(struct kbase_device *kbdev);
bool kbase_csf_firmware_is_mcu_in_sleep(struct kbase_device *kbdev);
bool kbase_csf_firmware_mcu_halt_req_complete(struct kbase_device *kbdev);
void kbase_csf_firmware_set_glb_state_active(struct kbase_device *kbdev);
int kbase_csf_trigger_firmware_config_update(struct kbase_device *kbdev);
u32 kbase_csf_firmware_get_glb_iface(struct kbase_device *kbdev,
				     struct basep_cs_group_control *const groups,
				     const u32 max_group_num,
				     struct basep_cs_stream_control *const streams,
				     const u32 max_total_stream_num,
				     u32 *const glb_version, u32 *const features,
				     u32 *const group_num, u32 *const prfcnt_size,
				     u32 *const instr_features);
void kbase_csf_firmware_disable_mcu(struct kbase_device *kbdev);
void kbase_csf_stop_firmware_and_wait(struct kbase_device *kbdev);
void kbase_csf_firmware_disable_mcu_wait(struct kbase_device *kbdev);
int kbase_csf_firmware_mcu_shared_mapping_init(
	struct kbase_device *kbdev, unsigned int num_pages,
	unsigned long cpu_map_properties, unsigned long gpu_map_properties,
	struct kbase_csf_mapping *csf_mapping);
void kbase_csf_firmware_mcu_shared_mapping_term(
	struct kbase_device *kbdev, struct kbase_csf_mapping *csf_mapping);
void kbase_csf_firmware_soi_update(struct kbase_device *kbdev);
void kbase_csf_firmware_glb_idle_timer_update(struct kbase_device *kbdev);
int kbase_csf_firmware_soi_disable_on_scheduler_suspend(struct kbase_device *kbdev);

u32 kbase_csf_interface_version(u32 major, u32 minor, u32 patch);
bool kbase_csf_firmware_mcu_halted(struct kbase_device *kbdev);

void kbase_csf_firmware_cs_input(const struct kbase_csf_cmd_stream_info *const info, u32 offset, u32 value);
u32 kbase_csf_firmware_cs_input_read(const struct kbase_csf_cmd_stream_info *const info, u32 offset);
void kbase_csf_firmware_cs_input_mask(const struct kbase_csf_cmd_stream_info *const info, u32 offset, u32 value, u32 mask);
u32 kbase_csf_firmware_cs_output(const struct kbase_csf_cmd_stream_info *const info, u32 offset);
void kbase_csf_firmware_csg_input(const struct kbase_csf_cmd_stream_group_info *const info, u32 offset, u32 value);
u32 kbase_csf_firmware_csg_input_read(const struct kbase_csf_cmd_stream_group_info *const info, u32 offset);
void kbase_csf_firmware_csg_input_mask(const struct kbase_csf_cmd_stream_group_info *const info, u32 offset, u32 value, u32 mask);
u32 kbase_csf_firmware_csg_output(const struct kbase_csf_cmd_stream_group_info *const info, u32 offset);
void kbase_csf_firmware_global_input(const struct kbase_csf_global_iface *const iface, u32 offset, u32 value);
void kbase_csf_firmware_global_input_mask(const struct kbase_csf_global_iface *const iface, u32 offset, u32 value, u32 mask);
u32 kbase_csf_firmware_global_input_read(const struct kbase_csf_global_iface *const iface, u32 offset);
u32 kbase_csf_firmware_global_output(const struct kbase_csf_global_iface *const iface, u32 offset);


#ifndef MIN_SUPPORTED_STREAMS_PER_GROUP
#define MIN_SUPPORTED_STREAMS_PER_GROUP 1U
#endif
#ifndef MIN_SUPPORTED_CSGS
#define MIN_SUPPORTED_CSGS 1U
#endif
#endif /* _KBASE_SHIM_MALI_KBASE_CSF_FIRMWARE_H_ */
