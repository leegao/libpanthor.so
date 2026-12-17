#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Returns true when strict fail-loud emulation mode is enabled via
 * PANTHOR_STRICT_EMU=1. Checked dynamically so tests can toggle it in-process.
 */
bool vulkend_strict_emu_enabled(void);

/**
 * Describes a single unhandled non-zero CSF descriptor field detected by the
 * strict descriptor-bit validator (specs/csf/v10..v14.xml).
 */
typedef struct vulkend_desc_audit_finding {
    char desc_name[32];
    char field_name[48];
    uint32_t word_index;
    uint32_t bit_start;
    uint32_t bit_size;
    uint64_t value;
} vulkend_desc_audit_finding_t;

/**
 * Logs an unhandled descriptor-bit finding in the standardized
 * `[EMU_FAIL_LOUD] [UNHANDLED_DESC_BIT]` format to stderr.
 */
void vulkend_desc_audit_log(const vulkend_desc_audit_finding_t *finding,
                            const char *stage_tag);

/**
 * Validates Framebuffer Parameters words against the subset honored by vulkend.
 * Returns true if an unhandled non-zero feature bit is found (populating out_finding).
 */
bool vulkend_audit_fbd_words(const uint32_t *words,
                             uint32_t word_count,
                             vulkend_desc_audit_finding_t *out_finding);

/**
 * Validates RGB/YUV Render Target words against the subset honored by vulkend.
 * Returns true if an unhandled non-zero feature bit is found.
 */
bool vulkend_audit_rt_words(const uint32_t *words,
                            uint32_t word_count,
                            vulkend_desc_audit_finding_t *out_finding);

/**
 * Validates Depth/Stencil (ZSD) descriptor words against the subset honored by vulkend.
 * Returns true if an unhandled non-zero feature bit is found.
 */
bool vulkend_audit_zsd_words(const uint32_t *words,
                             uint32_t word_count,
                             vulkend_desc_audit_finding_t *out_finding);

/**
 * Validates Blend (BD) descriptor words against the subset honored by vulkend.
 * Returns true if an unhandled non-zero feature bit is found.
 */
bool vulkend_audit_bd_words(const uint32_t *words,
                            uint32_t word_count,
                            vulkend_desc_audit_finding_t *out_finding);

/**
 * Validates DCD Flags 0 word against the subset honored by vulkend.
 * Returns true if an unhandled non-zero feature bit is found.
 */
bool vulkend_audit_dcd_flags0(uint32_t flags0,
                              vulkend_desc_audit_finding_t *out_finding);

/**
 * Validates Sampler descriptor words (v10..v14) against the subset honored by vulkend.
 * Returns true if an unhandled non-zero feature bit is found.
 */
bool vulkend_audit_sampler_words(const uint32_t *words,
                                 uint32_t word_count,
                                 vulkend_desc_audit_finding_t *out_finding);

/**
 * Validates Texture descriptor words (v10..v14) against the subset honored by vulkend.
 * Returns true if an unhandled non-zero feature bit is found.
 */
bool vulkend_audit_texture_words(const uint32_t *words,
                                 uint32_t word_count,
                                 vulkend_desc_audit_finding_t *out_finding);

#ifdef __cplusplus
}
#endif
