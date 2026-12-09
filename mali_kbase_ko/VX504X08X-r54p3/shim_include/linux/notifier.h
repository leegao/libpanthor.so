#ifndef _KBASE_SHIM_LINUX_NOTIFIER_H_
#define _KBASE_SHIM_LINUX_NOTIFIER_H_

#include <linux/types.h>

#ifndef NOTIFY_DONE
#define NOTIFY_DONE 0x0000
#define NOTIFY_OK   0x0001
#define NOTIFY_STOP_MASK 0x8000
#define NOTIFY_BAD  (NOTIFY_STOP_MASK | 0x0002)
#endif

#endif
