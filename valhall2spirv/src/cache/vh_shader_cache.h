#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Full 256-bit SHA-256 shader cache key (collision-resistant across large corpora). */
typedef struct vh_shader_cache_key {
    uint8_t bytes[32];
} vh_shader_cache_key_t;

/**
 * Returns the deterministic 256-bit spec fingerprint derived from the compiled
 * Valhall lowering tables (`kVhLowerRules`, `kVhOpMeta`) and cache format version.
 * Any spec or codegen update automatically invalidates stale `shadercache.bin` entries.
 */
void vh_shader_cache_spec_sha256(uint8_t out_digest[32]);

/**
 * Returns the 256-bit ICD backend build-ID salt derived from ELF NT_GNU_BUILD_ID
 * notes of loaded Vulkan ICD libraries via `dl_iterate_phdr()` (or overridden via
 * `VALHALL2SPIRV_ICD_BUILD_ID`). Any ICD update automatically invalidates stale
 * `shadercache.bin` entries.
 */
void vh_shader_cache_icd_build_id_sha256(uint8_t out_digest[32]);

/**
 * Computes a full 256-bit SHA-256 cache key combining stage, gpu_arch, primary/secondary
 * shader code bytes, and descriptor layout hash.
 */
void vh_shader_cache_make_key(uint32_t stage,
                              uint32_t gpu_arch,
                              const uint8_t *code,
                              size_t code_bytes,
                              const uint8_t *secondary_code,
                              size_t secondary_bytes,
                              uint32_t layout_hash,
                              vh_shader_cache_key_t *out_key);

/**
 * Looks up a cached SPIR-V binary by `key` under the current `spec_sha256` and
 * `icd_build_id_sha256`. On hit, allocates `*out_words` via `malloc()` and returns 1.
 * On miss (or if disk caching is disabled), returns 0.
 */
int vh_shader_cache_lookup(const vh_shader_cache_key_t *key,
                           uint32_t **out_words,
                           size_t *out_word_count);

/**
 * Inserts a translated SPIR-V binary into the in-memory cache and flushes
 * atomically to `shadercache.bin` (default: `$XDG_CACHE_HOME/libpanthor/shadercache.bin`
 * or `$HOME/.cache/libpanthor/shadercache.bin`; overridable via `VALHALL2SPIRV_CACHE_PATH`;
 * disable disk persistence via `VALHALL2SPIRV_CACHE_DISABLE=1`).
 */
void vh_shader_cache_store(const vh_shader_cache_key_t *key,
                           const uint32_t *words,
                           size_t word_count);

/**
 * Looks up a negatively cached failed translation by `key`. On hit, populates the
 * output status/opcode/PC fields and returns 1 so callers can skip re-running the
 * translator on repeated unsupported or illegal shaders. Returns 0 on miss.
 */
int vh_shader_cache_lookup_negative(const vh_shader_cache_key_t *key,
                                    int32_t *out_status,
                                    uint32_t *out_unsupported_op,
                                    uint32_t *out_fault_pc);

/** Records a failed translation key in the in-memory negative cache. */
void vh_shader_cache_store_negative(const vh_shader_cache_key_t *key,
                                    int32_t status,
                                    uint32_t unsupported_op,
                                    uint32_t fault_pc);

/** Returns the resolved default or configured disk cache path into `out_buf`. */
size_t vh_shader_cache_get_path(char *out_buf, size_t out_cap);

/** Clears the in-memory positive and negative caches (forces disk reload on next lookup). */
void vh_shader_cache_reset_memory(void);

#ifdef __cplusplus
}
#endif
