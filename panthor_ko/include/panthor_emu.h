/* SPDX-License-Identifier: MIT */
/*
 * Public C ABI for `libpanthor_emu.so` — userspace `/dev/dri/renderD128`
 * FD/IOCTL/mmap/poll router backed by unmodified lifted Linux Panthor kernel
 * sources (`panthor_drv.c`, `panthor_device.c`, `panthor_mmu.c`,
 * `panthor_fw.c`, `panthor_heap.c`, `panthor_sched.c`).
 *
 * Strictly isolated from kernel_subset headers so both standalone userspace
 * programs (`LD_PRELOAD`) and `basedpan` adapters can include it directly.
 */
#ifndef PANTHOR_EMU_H
#define PANTHOR_EMU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PANTHOR_LIFTED_EMU_ABI_VERSION 1U

struct panthor_emu_stats {
	uint64_t open_calls;
	uint64_t close_calls;
	uint64_t dup_calls;
	uint64_t ioctl_calls;
	uint64_t mmap_calls;
	uint64_t munmap_calls;
	uint64_t vm_creates;
	uint64_t vm_binds;
	uint64_t bo_creates;
	uint64_t tiler_heap_creates;
	uint64_t group_creates;
	uint64_t group_submits;
	uint64_t syncobj_waits;
	uint64_t syncobj_signals;
	uint64_t csf_rings_executed;
	uint64_t shaders_executed;
	uint64_t csf_sync_ops;
};

struct panthor_emu_shader_event {
	uint32_t as_nr;
	uint32_t opcode;
	uint64_t shader_va;
	uint64_t resources_va;
	uint32_t workgroup_x;
	uint32_t workgroup_y;
	uint32_t workgroup_z;
};

typedef void (*panthor_emu_shader_hook_fn)(const struct panthor_emu_shader_event *ev,
					   void *user_data);

void panthor_emu_set_firmware_dir(const char *dir);
void panthor_emu_set_trace_path(const char *jsonl_path);
void panthor_emu_set_shader_hook(panthor_emu_shader_hook_fn fn, void *user_data);

int panthor_emu_open_drm(const char *path, int flags, unsigned int mode);
void panthor_emu_notify_fd_closed(int fd);
int panthor_emu_close_drm(int fd);
int panthor_emu_dup_drm(int fd);
int panthor_emu_fstat_drm(int fd, void *statbuf);
int panthor_emu_ioctl_drm(int fd, unsigned long req, void *arg);
void *panthor_emu_mmap_drm(void *addr, size_t len, int prot, int flags, int fd, int64_t off);
int panthor_emu_munmap_drm(void *addr, size_t len);
int panthor_emu_poll_drm(void *fds, unsigned long nfds, int timeout_ms);
int panthor_emu_is_panthor_fd(int fd);

void panthor_emu_get_stats(struct panthor_emu_stats *out_stats);
void panthor_emu_reset_stats(void);
void panthor_emu_reset_all(void);


int panthor_emu_dmabuf_export_sync_file(int dmabuf_fd, uint32_t flags, int *out_sync_fd);
int panthor_emu_dmabuf_import_sync_file(int dmabuf_fd, uint32_t flags, int sync_fd);
int panthor_emu_drain_csf_cpu(uint64_t timeout_ns);
uint32_t panthor_emu_pending_csf_submit_count(void);

int panthor_emu_sync_file_ioctl(int fd, unsigned long request, void *arg);

#ifdef __cplusplus
}
#endif

#endif /* PANTHOR_EMU_H */
