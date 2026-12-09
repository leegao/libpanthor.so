#ifndef _KBASE_SHIM_LINUX_INTERRUPT_H_
#define _KBASE_SHIM_LINUX_INTERRUPT_H_

#include <mali_kbase.h>

#ifndef IRQ_NONE
#define IRQ_NONE 0
#endif
#ifndef IRQ_HANDLED
#define IRQ_HANDLED 1
#endif
#ifndef IRQ_WAKE_THREAD
#define IRQ_WAKE_THREAD 2
#endif

#ifndef IRQF_SHARED
#define IRQF_SHARED 0x00000080UL
#endif
#ifndef IRQF_TRIGGER_HIGH
#define IRQF_TRIGGER_HIGH 0x00000004UL
#endif
#ifndef IRQF_TRIGGER_LOW
#define IRQF_TRIGGER_LOW 0x00000008UL
#endif
#ifndef IRQF_ONESHOT
#define IRQF_ONESHOT 0x00002000UL
#endif

typedef int irqreturn_t;
typedef irqreturn_t (*irq_handler_t)(int, void *);

int request_irq(unsigned int irq, irq_handler_t handler, unsigned long flags,
		const char *name, void *dev);
void free_irq(unsigned int irq, void *dev_id);
void synchronize_irq(unsigned int irq);

/* Host-test IRQ dispatch & inspection helpers (implemented in kbase_ko_shim_runtime.c). */
int kbase_ko_irq_raise(unsigned int irq);
int kbase_ko_irq_is_registered(unsigned int irq);
unsigned long kbase_ko_irq_get_count(unsigned int irq);
void kbase_ko_mmio_inject_gpu_fault(struct kbase_device *kbdev,
				    u64 fault_addr, u32 fault_status);

#endif
