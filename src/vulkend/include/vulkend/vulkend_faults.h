#ifndef VULKEND_FAULTS_H
#define VULKEND_FAULTS_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Canonical Mali Valhall architectural fault categories raised by src/vulkend
 * back into the lifted kernel drivers (mali_kbase_ko or panthor_ko).
 */
typedef enum vulkend_fault_kind {
    VULKEND_FAULT_NONE = 0,
    VULKEND_FAULT_MMU_TRANSLATION = 1, /* AS_FAULTSTATUS 0xC0..0xC3 */
    VULKEND_FAULT_MMU_PERMISSION = 2,  /* AS_FAULTSTATUS 0xC8..0xCB */
    VULKEND_FAULT_DATA_INVALID = 3,    /* Misaligned/corrupt descriptor (0x58) */
    VULKEND_FAULT_INSTR_INVALID_ENC = 4, /* Illegal Valhall opcode/ModInfo (0x50) */
    VULKEND_FAULT_CS_INVALID = 5,      /* Illegal CS command / parameter (0x49) */
    VULKEND_FAULT_TILER_OOM = 6,       /* Tiler heap chunk exhausted (0x60) */
    VULKEND_FAULT_GPU_INTERNAL = 7,    /* Host Vulkan device lost / OOM (0x68) */
} vulkend_fault_kind_t;

/** Access direction encoded in Mali AS_FAULTSTATUS[9:8]. */
typedef enum vulkend_fault_access {
    VULKEND_FAULT_ACCESS_READ = 1,
    VULKEND_FAULT_ACCESS_WRITE = 2,
    VULKEND_FAULT_ACCESS_EXEC = 3,
} vulkend_fault_access_t;

/**
 * Structured fault report delivered to the host kernel-driver bridge.
 *
 * `as_faultstatus` matches ARM Mali LPAE AS_FAULTSTATUS encoding:
 *   bits [7:0] = exception type (0xC0|level or 0xC8|level)
 *   bits [9:8] = access type (1=read, 2=write, 3=exec)
 */
typedef struct vulkend_fault_info {
    vulkend_fault_kind_t kind;
    vulkend_fault_access_t access;
    uint32_t as_nr;
    uint32_t as_faultstatus;
    uint64_t fault_va;
    uint32_t csi_slot;
    uint32_t pc_offset;
    const char *detail;
} vulkend_fault_info_t;

typedef void (*vulkend_fault_cb_t)(const vulkend_fault_info_t *fault, void *user_data);

/** Computes canonical Mali AS_FAULTSTATUS word for MMU translation/permission faults. */
uint32_t vulkend_encode_as_faultstatus(vulkend_fault_kind_t kind,
                                       uint32_t lpae_level,
                                       vulkend_fault_access_t access);

#ifdef __cplusplus
}
#endif

#endif /* VULKEND_FAULTS_H */
