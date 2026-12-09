#ifndef _KBASE_SHIM_CSF_IPA_CONTROL_MALI_KBASE_CSF_IPA_CONTROL_H_
#define _KBASE_SHIM_CSF_IPA_CONTROL_MALI_KBASE_CSF_IPA_CONTROL_H_
#include <mali_kbase.h>
enum kbase_ipa_core_type {
	KBASE_IPA_CORE_TYPE_CSHW = 0,
	KBASE_IPA_CORE_TYPE_MEMSYS,
	KBASE_IPA_CORE_TYPE_TILER,
	KBASE_IPA_CORE_TYPE_SHADER,
	KBASE_IPA_CORE_TYPE_NUM
};
#ifndef GPU_ACTIVE_CNT_IDX
#define GPU_ACTIVE_CNT_IDX 4
#endif
struct kbase_ipa_control_perf_counter {
	u64 scaling_factor;
	bool gpu_norm;
	enum kbase_ipa_core_type type;
	u8 idx;
};
struct kbase_ipa_control { int dummy; };
static inline int kbase_ipa_control_register(struct kbase_device *kbdev, const struct kbase_ipa_control_perf_counter *perf_counters, size_t num_counters, void **client) { (void)kbdev; (void)perf_counters; (void)num_counters; if (client) *client = NULL; return 0; }
static inline int kbase_ipa_control_unregister(struct kbase_device *kbdev, void *client) { (void)kbdev; (void)client; return 0; }
static inline int kbase_ipa_control_query(struct kbase_device *kbdev, void *client, u64 *values, size_t num_values, u64 *protected_time) { (void)kbdev; (void)client; if (values) memset(values, 0, num_values * sizeof(u64)); if (protected_time) *protected_time = 0; return 0; }
static inline void kbase_ipa_control_handle_gpu_power_off(struct kbase_device *kbdev) { (void)kbdev; }
static inline void kbase_ipa_control_handle_gpu_power_on(struct kbase_device *kbdev) { (void)kbdev; }
static inline void kbase_ipa_control_handle_gpu_reset_pre(struct kbase_device *kbdev) { (void)kbdev; }
static inline void kbase_ipa_control_handle_gpu_reset_post(struct kbase_device *kbdev) { (void)kbdev; }
static inline int kbase_ipa_control_rate_change_notify(struct kbase_device *kbdev, u32 clk_index, u32 gpu_rate) { (void)kbdev; (void)clk_index; (void)gpu_rate; return 0; }
#endif
