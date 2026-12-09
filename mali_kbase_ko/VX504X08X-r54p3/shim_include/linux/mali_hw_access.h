#ifndef _KBASE_SHIM_LINUX_MALI_HW_ACCESS_H_
#define _KBASE_SHIM_LINUX_MALI_HW_ACCESS_H_
#include <mali_kbase.h>

u32 mali_readl(const volatile void __iomem *addr);
u64 mali_readq(const volatile void __iomem *addr);
void mali_writel(u32 val, volatile void __iomem *addr);
void mali_writeq(u64 val, volatile void __iomem *addr);
static inline u32 mali_readl_relaxed(const volatile void __iomem *addr) { return mali_readl(addr); }
static inline void mali_writel_relaxed(u32 val, volatile void __iomem *addr) { mali_writel(val, addr); }
static inline u64 mali_readq_coherent(const volatile void __iomem *addr) { return mali_readq(addr); }
#endif
