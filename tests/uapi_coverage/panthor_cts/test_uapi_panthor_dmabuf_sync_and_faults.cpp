#include "panthor_cts_common.hpp"
#include <poll.h>
#include <unistd.h>

namespace {
struct cts_sync_merge_data {
	char name[32];
	int32_t fd2;
	int32_t fence;
	uint32_t flags;
	uint32_t pad;
};
struct cts_sync_fence_info {
	char obj_name[32];
	char driver_name[32];
	int32_t status;
	uint32_t flags;
	uint64_t timestamp_ns;
};
struct cts_sync_file_info {
	char name[32];
	int32_t status;
	uint32_t flags;
	uint32_t num_fences;
	uint32_t pad;
	uint64_t sync_fence_info;
};
} // namespace

/*
 * Panthor CTS: M16.2 UAPI Gap Closures:
 *   1. DMA_BUF_IOCTL_{IMPORT,EXPORT}_SYNC_FILE wired to lifted dma-resv.c
 *   2. SYNC_IOC_MERGE (via lifted dma-fence-unwrap.c) & SYNC_IOC_FILE_INFO
 *   3. DRM_PANTHOR_BO_NO_MMAP strict rejection on BO_MMAP_OFFSET
 *   4. DRM_PANTHOR_GROUP_GET_STATE validation
 */
int main()
{
	panthor_cts::PanthorClient cli;
	CTS_CHECK(cli.valid());
	if (!cli.valid())
		return panthor_cts::summary("panthor_dmabuf_sync_and_faults");

	/* 1. Create BO + export PRIME dma_buf FD */
	uint32_t bo = cli.create_bo(65536, 0, 0);
	CTS_CHECK(bo > 0);
	drm_prime_handle ph{};
	ph.handle = bo;
	ph.flags = DRM_CLOEXEC | DRM_RDWR;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PRIME_HANDLE_TO_FD, &ph) == 0);
	CTS_CHECK(ph.fd >= 0);

	/* Export two signaled sync_file FDs from syncobjs and test SYNC_IOC_MERGE + SYNC_IOC_FILE_INFO */
	uint32_t so1 = cli.create_syncobj(DRM_SYNCOBJ_CREATE_SIGNALED);
	uint32_t so2 = cli.create_syncobj(DRM_SYNCOBJ_CREATE_SIGNALED);
	CTS_CHECK(so1 > 0 && so2 > 0);

	drm_syncobj_handle h2f1{};
	h2f1.handle = so1;
	h2f1.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &h2f1) == 0);
	CTS_CHECK(h2f1.fd >= 0);

	drm_syncobj_handle h2f2{};
	h2f2.handle = so2;
	h2f2.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &h2f2) == 0);
	CTS_CHECK(h2f2.fd >= 0);

	/* SYNC_IOC_MERGE via lifted dma_fence_unwrap_merge */
	cts_sync_merge_data md{};
	std::snprintf(md.name, sizeof(md.name), "cts_merge");
	md.fd2 = h2f2.fd;
	CTS_CHECK(panthor_emu_sync_file_ioctl(h2f1.fd, 0xc0303e03UL, &md) == 0);
	CTS_CHECK(md.fence >= 0);

	/* SYNC_IOC_FILE_INFO (two-step: query count, then fetch fence info) */
	cts_sync_file_info info{};
	CTS_CHECK(panthor_emu_sync_file_ioctl(md.fence, 0xc0383e04UL, &info) == 0);
	CTS_CHECK(info.num_fences >= 1);
	CTS_CHECK(info.status == 1);

	cts_sync_fence_info finfo{};
	info.num_fences = 1;
	info.sync_fence_info = reinterpret_cast<uint64_t>(&finfo);
	CTS_CHECK(panthor_emu_sync_file_ioctl(md.fence, 0xc0383e04UL, &info) == 0);
	CTS_CHECK(finfo.status == 1);
	CTS_CHECK(finfo.driver_name[0] != '\0');

	/* Import merged sync_file into BO's lifted dma_resv (WRITE), then export singleton sync_file */
	CTS_CHECK(panthor_emu_dmabuf_import_sync_file(ph.fd, 2U /* WRITE */, md.fence) == 0);
	int exported_sfd = -1;
	CTS_CHECK(panthor_emu_dmabuf_export_sync_file(ph.fd, 1U /* READ */, &exported_sfd) == 0);
	CTS_CHECK(exported_sfd >= 0);

	/* Verify invalid flags are rejected with -EINVAL */
	CTS_CHECK(panthor_emu_dmabuf_import_sync_file(ph.fd, 0U, md.fence) == -EINVAL);
	int bad_fd = -1;
	CTS_CHECK(panthor_emu_dmabuf_export_sync_file(ph.fd, 0xFFU, &bad_fd) == -EINVAL);

	struct pollfd pfd{};
	pfd.fd = exported_sfd;
	pfd.events = POLLIN;
	CTS_CHECK(poll(&pfd, 1, 50) == 1 && (pfd.revents & POLLIN) != 0);

	close(exported_sfd);
	close(md.fence);
	close(h2f1.fd);
	close(h2f2.fd);
	close(ph.fd);
	CTS_CHECK(cli.destroy_syncobj(so1) == 0);
	CTS_CHECK(cli.destroy_syncobj(so2) == 0);
	CTS_CHECK(cli.close_gem(bo) == 0);

	/* 3. DRM_PANTHOR_BO_NO_MMAP strict rejection on BO_MMAP_OFFSET */
	uint32_t no_mmap_bo = cli.create_bo(4096, DRM_PANTHOR_BO_NO_MMAP, 0);
	CTS_CHECK(no_mmap_bo > 0);
	drm_panthor_bo_mmap_offset mo{};
	mo.handle = no_mmap_bo;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &mo) < 0);
	CTS_CHECK(cli.close_gem(no_mmap_bo) == 0);

	/* 4. DRM_PANTHOR_GROUP_GET_STATE clean state validation */
	uint32_t vm_id = cli.create_vm();
	CTS_CHECK(vm_id > 0);
	drm_panthor_queue_create qc{};
	qc.priority = 1;
	qc.ringbuf_size = 4096;
	drm_panthor_group_create gc{};
	gc.queues = DRM_PANTHOR_OBJ_ARRAY(1, &qc);
	gc.max_compute_cores = 1;
	gc.max_fragment_cores = 1;
	gc.max_tiler_cores = 1;
	gc.priority = PANTHOR_GROUP_PRIORITY_MEDIUM;
	gc.compute_core_mask = 0x1;
	gc.fragment_core_mask = 0x1;
	gc.tiler_core_mask = 0x1;
	gc.vm_id = vm_id;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_CREATE, &gc) == 0);
	CTS_CHECK(gc.group_handle > 0);

	drm_panthor_group_get_state gs{};
	gs.group_handle = gc.group_handle;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_GET_STATE, &gs) == 0);
	CTS_CHECK(gs.state == 0);

	drm_panthor_group_destroy gd{};
	gd.group_handle = gc.group_handle;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_DESTROY, &gd) == 0);
	CTS_CHECK(cli.destroy_vm(vm_id) == 0);

	return panthor_cts::summary("panthor_dmabuf_sync_and_faults");
}
