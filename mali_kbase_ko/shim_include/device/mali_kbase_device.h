#ifndef _KBASE_SHIM_DEVICE_H_
#define _KBASE_SHIM_DEVICE_H_
#include <mali_kbase.h>
struct kbase_device;

int kbase_gpu_cache_flush_pa_range_and_busy_wait(struct kbase_device *kbdev, phys_addr_t phys,
						 size_t nr_bytes, u32 flush_op);
int kbase_gpu_cache_flush_and_busy_wait(struct kbase_device *kbdev, u32 flush_op);
void kbase_gpu_start_cache_clean_nolock(struct kbase_device *kbdev, u32 flush_op);
void kbase_gpu_start_cache_clean(struct kbase_device *kbdev, u32 flush_op);
void kbase_gpu_cache_clean_wait_complete(struct kbase_device *kbdev);
void kbase_clean_caches_done(struct kbase_device *kbdev);
void kbase_gpu_wait_cache_clean(struct kbase_device *kbdev);
int kbase_gpu_wait_cache_clean_timeout(struct kbase_device *kbdev, unsigned int wait_timeout_ms);

void kbase_gpu_interrupt(struct kbase_device *kbdev, u32 val);
void kbase_pwr_interrupt(struct kbase_device *kbdev, u32 val);
void kbase_csf_interrupt(struct kbase_device *kbdev, u32 val);
int kbase_get_irqs(struct kbase_device *kbdev);
int registers_map(struct kbase_device *kbdev);
void registers_unmap(struct kbase_device *kbdev);
#endif
