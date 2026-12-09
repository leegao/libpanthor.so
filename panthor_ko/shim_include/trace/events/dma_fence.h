/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_TRACE_EVENTS_DMA_FENCE_H
#define _UKSHIM_TRACE_EVENTS_DMA_FENCE_H
#define trace_dma_fence_init(f) do { (void)(f); } while (0)
#define trace_dma_fence_destroy(f) do { (void)(f); } while (0)
#define trace_dma_fence_enable_signal(f) do { (void)(f); } while (0)
#define trace_dma_fence_signaled(f) do { (void)(f); } while (0)
#define trace_dma_fence_wait_start(f) do { (void)(f); } while (0)
#define trace_dma_fence_wait_end(f) do { (void)(f); } while (0)
#define trace_dma_fence_wait_start_enabled() (0)
#define trace_dma_fence_wait_end_enabled() (0)
#endif
