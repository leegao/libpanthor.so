#ifndef _KBASE_SHIM_LINUX_IOPORT_H_
#define _KBASE_SHIM_LINUX_IOPORT_H_
#include <mali_kbase.h>
#ifndef IORESOURCE_MEM
#define IORESOURCE_MEM 0x00000200U
#endif
#ifndef IORESOURCE_IRQ
#define IORESOURCE_IRQ 0x00000400U
#endif
#ifndef IORESOURCE_IRQ_HIGHLEVEL
#define IORESOURCE_IRQ_HIGHLEVEL 0x00000004U
#endif
struct resource { u64 start; u64 end; const char *name; unsigned long flags; };
#endif
