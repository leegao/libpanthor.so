#ifndef _KBASE_SHIM_TL_MALI_KBASE_TIMELINE_PRIV_H_
#define _KBASE_SHIM_TL_MALI_KBASE_TIMELINE_PRIV_H_

#include <tl/mali_kbase_timeline.h>
#include <csf/mali_kbase_csf_tl_reader.h>

struct kbase_timeline {
	struct kbase_csf_tl_reader csf_tl_reader;
};

#endif
