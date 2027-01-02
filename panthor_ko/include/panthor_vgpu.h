/* SPDX-License-Identifier: MIT */
/*
 * Virtual Mali CSF GPU, ARM64 LPAE Page-Table Walker & Async CSF MCU
 * (`panthor_vgpu`) implementing `struct panthor_host_abi`.
 */
#ifndef PANTHOR_VGPU_H
#define PANTHOR_VGPU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "panthor_host_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PANTHOR_VGPU_MAX_AS 16
#define PANTHOR_VGPU_MAX_DOORBELLS 16

struct panthor_vgpu;

/**
 * struct panthor_lpae_walk_result - Result of walking a real 4-level ARMv8
 * 4 KiB LPAE Stage-1 page table created by unmodified `io-pgtable-arm.c`.
 */
struct panthor_lpae_walk_result {
	bool valid;
	int level;          /* 1 = 1 GiB block, 2 = 2 MiB block, 3 = 4 KiB page */
	uint64_t gpa;       /* Translated guest-physical address */
	void *host_va;      /* Corresponding host virtual address */
	uint64_t raw_pte;   /* Leaf PTE bits (AP, SH, AttrIndx, UXN, PXN, AF) */
	uint32_t page_size; /* Granule size matched (4096 or 2 MiB) */
};

/**
 * struct panthor_vgpu_stats - Telemetry counters for verification and diffing.
 */
struct panthor_vgpu_stats {
	uint64_t mmio_reads;
	uint64_t mmio_writes;
	uint64_t soft_resets;
	uint64_t l2_power_ons;
	uint64_t l2_power_offs;
	uint64_t as_updates;
	uint64_t as_flushes;
	uint64_t mcu_boots;
	uint64_t doorbells_rung;
	uint64_t irqs_raised;
	uint64_t csf_rings_executed;
	uint64_t csf_sync_ops;
	uint64_t shaders_executed;
	uint64_t tlb_hits;
	uint64_t tlb_misses;
	uint64_t lpae_walks;
	uint64_t as_cmd_invalid;
	uint64_t as_cmd_contract_warnings;
};

struct panthor_vgpu *panthor_vgpu_create(enum panthor_hw_profile profile,
					 const char *firmware_dir,
					 const struct mali_equiv_sink *equiv);
void panthor_vgpu_destroy(struct panthor_vgpu *vgpu);

const struct panthor_host_abi *panthor_vgpu_get_abi(struct panthor_vgpu *vgpu);
void panthor_vgpu_get_stats(const struct panthor_vgpu *vgpu,
			    struct panthor_vgpu_stats *out);

/* Install a Domain 4 Valhall shader execution callback (e.g. Lavapipe bridge). */
void panthor_vgpu_set_shader_executor(
	struct panthor_vgpu *vgpu,
	void (*fn)(const struct valhall_shader_desc *spd));

/*
 * Attach a CSF command-stream ringbuffer to doorbell `db_id` (>= 1) bound to
 * MMU Address Space `as_nr`. Ringing `CSF_DOORBELL(db_id)` executes the ring
 * asynchronously on the Virtual MCU thread through `lifted_csffw.c` using
 * real 4-level LPAE VA translation.
 */
int panthor_vgpu_attach_cs_ring(struct panthor_vgpu *vgpu, uint32_t db_id,
				uint32_t as_nr, uint64_t ring_gpu_va,
				size_t ring_bytes);

/* Wait until all queued async MCU doorbell kicks have finished executing. */
bool panthor_vgpu_wait_mcu_idle(struct panthor_vgpu *vgpu, uint32_t timeout_ms);

/*
 * Walk a real ARMv8 64-bit 4 KiB LPAE Stage-1 page table rooted at `pgd_gpa`
 * (as programmed in `AS_TRANSTAB` or `io_pgtable_cfg.arm_lpae_s1_cfg.ttbr`)
 * for a 48-bit input address (`ias = 48`).
 */
bool panthor_vgpu_walk_lpae_48bit(uint64_t pgd_gpa, uint64_t iova,
				  struct panthor_lpae_walk_result *out);

/* Walk the currently programmed AS slot `as_nr` in the virtual GPU. */
bool panthor_vgpu_translate_as(const struct panthor_vgpu *vgpu, uint32_t as_nr,
			       uint64_t gpu_va,
			       struct panthor_lpae_walk_result *out);

/* JSONL equivalence recorder helper implementing `struct mali_equiv_sink`. */
struct mali_equiv_recorder;
struct mali_equiv_recorder *mali_equiv_recorder_create(const char *jsonl_path);
void mali_equiv_recorder_destroy(struct mali_equiv_recorder *rec);
const struct mali_equiv_sink *mali_equiv_recorder_sink(
				struct mali_equiv_recorder *rec);
size_t mali_equiv_recorder_count(const struct mali_equiv_recorder *rec);

#ifdef __cplusplus
}
#endif

#endif /* PANTHOR_VGPU_H */
