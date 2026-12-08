/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_DRM_DRM_VBLANK_H
#define _UKSHIM_DRM_DRM_VBLANK_H

#include "drm/ukshim_drm_base.h"

struct drm_crtc;
struct drm_encoder;
struct drm_vblank_crtc {
	void *worker;
};

static inline void kthread_flush_worker(void *worker) { (void)worker; }
static inline void kthread_destroy_worker(void *worker) { (void)worker; }

#endif /* _UKSHIM_DRM_DRM_VBLANK_H */
