/* SPDX-License-Identifier: MIT */
/*
 * Minimal Core Exit ABI (`struct panthor_host_abi`) for Source-Lifted Panthor
 * and Canonical Equivalence Sink (`struct mali_equiv_sink`) shared with
 * `mali_kbase_emu` (`struct kbase_ko_host_abi`).
 */
#ifndef PANTHOR_HOST_ABI_H
#define PANTHOR_HOST_ABI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * struct valhall_shader_desc - Simplified 64-byte Valhall Shader Program
 * Descriptor shared verbatim with `mali_kbase_emu.h` (Domain 4).
 */
struct valhall_shader_desc {
	uint64_t shader_va;
	uint32_t shader_size;
	uint32_t nr_registers;
	uint64_t fau_va;
	uint64_t resources_va;
	uint64_t output_va;
	uint32_t workgroup_x;
	uint32_t workgroup_y;
	uint32_t workgroup_z;
	uint32_t flags;
};

/**
 * enum panthor_backing_mode - Memory and synchronization backing mode for
 * Domain 2 of the Exit ABI.
 */
enum panthor_backing_mode {
	/* Pure userspace memfd + eventfd backing (airgapped gVisor / CI). */
	PANTHOR_BACKING_MEMFD = 0,
	/* Delegate dma-buf / syncobj FDs to a host companion DRM/vgem node. */
	PANTHOR_BACKING_COMPANION_DRM = 1,
};

/**
 * enum panthor_hw_profile - Emulated Mali CSF hardware profile.
 */
enum panthor_hw_profile {
	/* Pixel 8 Pro Mali-G715 MC7 (Arch 11.8, VA=48, PA=40, 7 shader cores). */
	PANTHOR_PROFILE_HUSKY_G715 = 0,
	/* RK3588 Mali-G610 MC4 (Arch 10.8, VA=48, PA=40, 4 shader cores). */
	PANTHOR_PROFILE_RK3588_G610 = 1,
	/* Mali-G720 MC7 (Arch 12.8, VA=48, PA=40, 7 shader cores). */
	PANTHOR_PROFILE_G720_V12 = 2,
	/* Mali-G725 MC7 (Arch 13.8, VA=48, PA=40, 7 shader cores). */
	PANTHOR_PROFILE_G725_V13 = 3,
};

/**
 * enum panthor_mmu_as_op - Address Space MMU operation observed on real
 * `AS_COMMAND` register writes by unmodified `panthor_mmu.c`.
 */
enum panthor_mmu_as_op {
	PANTHOR_MMU_AS_NOP = 0,
	PANTHOR_MMU_AS_UPDATE = 1,
	PANTHOR_MMU_AS_LOCK = 2,
	PANTHOR_MMU_AS_UNLOCK = 3,
	PANTHOR_MMU_AS_FLUSH_PT = 4,
	PANTHOR_MMU_AS_FLUSH_MEM = 5,
};

/**
 * enum panthor_irq_line - Hardware IRQ lines exposed to Panthor.
 */
enum panthor_irq_line {
	PANTHOR_IRQ_GPU = 0,
	PANTHOR_IRQ_MMU = 1,
	PANTHOR_IRQ_JOB = 2,
	PANTHOR_IRQ_PWR = 3,
	PANTHOR_IRQ_COUNT = 4,
};

typedef int (*panthor_irq_handler_fn)(int irq, void *data);

/**
 * enum mali_equiv_event_kind - Canonicalized GPU state-transition events
 * emitted identically by `panthor_host_abi` and `kbase_ko_host_abi` for
 * differential functional equivalence checking.
 */
enum mali_equiv_event_kind {
	MALI_EQ_HW_INIT = 1,
	MALI_EQ_HW_RESET = 2,
	MALI_EQ_L2_POWER = 3,
	MALI_EQ_VM_MAP = 4,
	MALI_EQ_VM_UNMAP = 5,
	MALI_EQ_AS_UPDATE = 6,
	MALI_EQ_CSG_CONFIG = 7,
	MALI_EQ_CS_KICK = 8,
	MALI_EQ_SHADER_EXEC = 9,
	MALI_EQ_TILER_HEAP = 10,
	MALI_EQ_SYNC_SIGNAL = 11,
};

/**
 * struct mali_equiv_event - Fixed-layout canonical equivalence event record.
 */
struct mali_equiv_event {
	uint64_t seq;
	uint64_t timestamp_ns;
	enum mali_equiv_event_kind kind;
	uint32_t vm_or_as_id;
	uint64_t arg0;
	uint64_t arg1;
	uint64_t arg2;
	uint64_t arg3;
	uint64_t payload_hash;
};

/**
 * struct mali_equiv_sink - Observer interface attached to either lifted
 * Panthor or lifted mali_kbase to stream canonical events for diffing.
 */
struct mali_equiv_sink {
	void *ctx;
	void (*emit)(void *ctx, const struct mali_equiv_event *ev);
};

/**
 * struct panthor_host_abi - Minimal 4-Domain Core Exit ABI between the
 * source-lifted Panthor kernel (`libpanthor_lifted.a`) and the host userspace
 * runtime / virtual GPU backend.
 *
 * Designed for maximal conceptual and equivalence compatibility with
 * `struct kbase_ko_host_abi`:
 *   - Domain 1: OS primitives (copy_from/to_user, heap/phys-page alloc, time, fw)
 *   - Domain 2: Backing memory, companion DRM/dma-buf shortcut, MMU AS notify
 *   - Domain 3: GPU MMIO register space, IRQ lines, and Virtual CSF MCU
 *   - Domain 4: Valhall 64-bit ISA -> SPIR-V / Lavapipe shader execution
 */
struct panthor_host_abi {
	void *backend_ctx;
	enum panthor_backing_mode backing_mode;
	int companion_drm_fd; /* >= 0 when backing_mode == COMPANION_DRM */
	const struct mali_equiv_sink *equiv;

	/* Domain 1: Linux Kernel OS Primitives */
	uint64_t (*os_copy_from_user)(void *dst, const void *user_src, size_t n);
	uint64_t (*os_copy_to_user)(void *user_dst, const void *src, size_t n);
	void    *(*os_kmalloc)(void *ctx, size_t size, uint32_t gfp_flags);
	void     (*os_kfree)(void *ctx, void *ptr);
	void    *(*os_alloc_phys_pages)(void *ctx, size_t nr_pages,
					uint64_t *out_gpa);
	void     (*os_free_phys_pages)(void *ctx, void *host_va,
				       size_t nr_pages);
	uint64_t (*os_ktime_get_ns)(void *ctx);
	int      (*os_request_firmware)(void *ctx, const char *name,
					const uint8_t **out_data,
					size_t *out_size);
	void     (*os_release_firmware)(void *ctx, const uint8_t *data);

	/* Domain 2: Backing Memory, Companion DRM & MMU Address Space Backend */
	int      (*mem_bo_alloc)(void *ctx, size_t size, uint32_t flags,
				 int *out_memfd, void **out_host_va,
				 uint64_t *out_gpa);
	void     (*mem_bo_free)(void *ctx, int memfd, void *host_va,
				size_t size);
	int      (*mem_dmabuf_export)(void *ctx, int memfd, size_t size,
				      int *out_dmabuf_fd);
	int      (*mem_dmabuf_import)(void *ctx, int dmabuf_fd,
				      void **out_host_va, uint64_t *out_gpa,
				      size_t *out_size);
	void     (*mmu_as_notify)(void *ctx, uint32_t as_nr,
				  enum panthor_mmu_as_op op,
				  uint64_t transtab, uint64_t transcfg,
				  uint64_t memattr, uint64_t lockaddr);

	/* Domain 3: GPU MMIO, IRQ & Virtual CSF MCU Backend */
	uint32_t (*hw_mmio_read32)(void *ctx, uint32_t reg_offset);
	void     (*hw_mmio_write32)(void *ctx, uint32_t reg_offset,
				    uint32_t value);
	int      (*hw_irq_register)(void *ctx, enum panthor_irq_line line,
				    panthor_irq_handler_fn handler,
				    void *irq_data);

	/* Domain 4: Valhall 64-bit ISA -> SPIR-V / Lavapipe Shader Executor */
	void     (*isa2spirv_execute_shader)(
				const struct valhall_shader_desc *spd);
};

/* Bind the active host ABI table used by ukshim and lifted Panthor. */
void panthor_host_abi_set(const struct panthor_host_abi *abi);
const struct panthor_host_abi *panthor_host_abi_get(void);

#ifdef __cplusplus
}
#endif

#endif /* PANTHOR_HOST_ABI_H */
