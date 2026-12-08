#ifndef _KBASE_SHIM_MALI_LINUX_TRACE_H_
#define _KBASE_SHIM_MALI_LINUX_TRACE_H_
#include <mali_kbase.h>
#define trace_mali_pm_status(dev_id, evt, val) do { (void)(dev_id); (void)(evt); (void)(val); } while (0)
#define trace_mali_pm_power_on(dev_id, evt, val) do { (void)(dev_id); (void)(evt); (void)(val); } while (0)
#define trace_mali_pm_power_off(dev_id, evt, val) do { (void)(dev_id); (void)(evt); (void)(val); } while (0)
#define trace_mali_sysjs_slot(dev_id, slot, val) do { (void)(dev_id); (void)(slot); (void)(val); } while (0)
#endif
