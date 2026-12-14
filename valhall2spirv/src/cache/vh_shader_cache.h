#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Returns the deterministic 64-bit spec fingerprint (SHA-256 folded to 64 bits
 * plus full 32-byte digest) derived from the compiled Valhall lowering tables
 * (`kVhLowerRules`, `kVhOpMeta`) and translator ABI version. Any spec or
 * codegen update automatically invalidates stale `shadercache.bin` entries.
 */
void vh_shader_cache_spec_sha256(uint8_t out_digest[32]);

/**
 * Computes a 64-bit cache key combining stage, gpu_arch, primary/secondary
 * shader code hashes, and descriptor layout parameters.
 */
uint64_t vh_shader_cache_make_key(uint32_t stage,
                                  uint32_t gpu_arch,
                                  const uint8_t *code,
                                  size_t code_bytes,
                                  const uint8_t *secondary_code,
                                  size_t secondary_bytes,
                                  uint32_t layout_hash);

/**
 * Looks up a cached SPIR-V binary by `key` under the current `spec_sha256`.
 * On hit, allocates `*out_words` via `malloc()` and returns 1.
 * On miss (or if disk caching is disabled), returns 0.
 */
int vh_shader_cache_lookup(uint64_t key, uint32_t **out_words, size_t *out_word_count);

/**
 * Inserts a translated SPIR-V binary into the in-memory cache and flushes
 * atomically to `shadercache.bin` (path overridable via `VALHALL2SPIRV_CACHE_PATH`;
 * disable via `VALHALL2SPIRV_CACHE_DISABLE=1`).
 */
void vh_shader_cache_store(uint64_t key, const uint32_t *words, size_t word_count);

/** Clears the in-memory cache (used by tests to force a disk reload). */
void vh_shader_cache_reset_memory(void);

#ifdef __cplusplus
}
#endif
