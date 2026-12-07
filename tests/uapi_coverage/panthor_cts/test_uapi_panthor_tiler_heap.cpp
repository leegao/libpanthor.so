#include "panthor_cts_common.hpp"

using namespace panthor_cts;

/*
 * Panthor CTS: Tiler Heap Lifecycle (TILER_HEAP_CREATE, TILER_HEAP_DESTROY).
 * Realistic app sequences:
 *   1. Vulkan graphics context allocates primary (128 KiB chunks) and secondary (256 KiB chunks)
 *      tiler heaps on a VM, verifies non-zero distinct GPU VAs, and destroys both cleanly.
 *   2. Negative compliance against panthor_heap.c:
 *      - chunk_size < 128 KiB (SZ_128K) -> -EINVAL
 *      - non-power-of-two chunk_size -> -EINVAL
 *      - initial_chunks == 0 or max_chunks < initial_chunks -> -EINVAL
 *      - invalid vm_id -> -EINVAL
 *      - double TILER_HEAP_DESTROY -> -EINVAL
 */
int main()
{
	PanthorClient cli;
	CTS_CHECK(cli.valid());

	uint32_t vm_id = cli.create_vm();
	CTS_CHECK(vm_id > 0);

	/* Heap 1: 128 KiB chunk size, 2 initial, 8 max */
	struct drm_panthor_tiler_heap_create hc1 {};
	hc1.vm_id = vm_id;
	hc1.initial_chunk_count = 2;
	hc1.chunk_size = 128 * 1024;
	hc1.max_chunks = 8;
	hc1.target_in_flight = 4;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_TILER_HEAP_CREATE, &hc1) == 0);
	CTS_CHECK(hc1.handle > 0);
	CTS_CHECK(hc1.tiler_heap_ctx_gpu_va != 0);
	CTS_CHECK(hc1.first_heap_chunk_gpu_va != 0);
	CTS_CHECK(hc1.tiler_heap_ctx_gpu_va != hc1.first_heap_chunk_gpu_va);

	/* Heap 2: 256 KiB chunk size, 1 initial, 4 max */
	struct drm_panthor_tiler_heap_create hc2 {};
	hc2.vm_id = vm_id;
	hc2.initial_chunk_count = 1;
	hc2.chunk_size = 256 * 1024;
	hc2.max_chunks = 4;
	hc2.target_in_flight = 2;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_TILER_HEAP_CREATE, &hc2) == 0);
	CTS_CHECK(hc2.handle > 0 && hc2.handle != hc1.handle);
	CTS_CHECK(hc2.tiler_heap_ctx_gpu_va != hc1.tiler_heap_ctx_gpu_va);

	/* Negative: chunk_size < 128 KiB */
	struct drm_panthor_tiler_heap_create bad {};
	bad.vm_id = vm_id;
	bad.initial_chunk_count = 1;
	bad.chunk_size = 64 * 1024;
	bad.max_chunks = 4;
	bad.target_in_flight = 2;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_TILER_HEAP_CREATE, &bad) < 0);
	CTS_CHECK(errno == EINVAL);

	/* Negative: non-page-aligned chunk_size */
	bad.chunk_size = 128 * 1024 + 512;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_TILER_HEAP_CREATE, &bad) < 0);
	CTS_CHECK(errno == EINVAL);

	/* Negative: initial_chunk_count == 0 */
	bad.chunk_size = 128 * 1024;
	bad.initial_chunk_count = 0;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_TILER_HEAP_CREATE, &bad) < 0);
	CTS_CHECK(errno == EINVAL);

	/* Negative: max_chunks < initial_chunk_count */
	bad.initial_chunk_count = 4;
	bad.max_chunks = 2;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_TILER_HEAP_CREATE, &bad) < 0);
	CTS_CHECK(errno == EINVAL);

	/* Negative: invalid vm_id */
	bad.vm_id = 9999;
	bad.initial_chunk_count = 1;
	bad.max_chunks = 4;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_TILER_HEAP_CREATE, &bad) < 0);

	/* Clean destroy + double-destroy rejection */
	struct drm_panthor_tiler_heap_destroy hd {};
	hd.handle = hc1.handle;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_TILER_HEAP_DESTROY, &hd) == 0);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_TILER_HEAP_DESTROY, &hd) < 0);

	hd.handle = hc2.handle;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_TILER_HEAP_DESTROY, &hd) == 0);

	CTS_CHECK(cli.destroy_vm(vm_id) == 0);

	return summary("panthor_cts:tiler_heap");
}
