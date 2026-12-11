#pragma once

#include "vulkend/vulkend.h"
#include "vulkend/vulkend_faults.h"
#include "vulkend/vulkend_mem.h"

#include <cstdint>
#include <vector>

namespace vulkend::gpu {

static constexpr uint32_t kMaxSrtTables = 16u;
static constexpr uint32_t kMaxFauWords = 256u;

struct SrtBufferDesc {
    uint32_t table_idx = 0;
    uint32_t entry_idx = 0;
    uint32_t descriptor_type = 0;
    uint32_t buffer_type = 0;
    uint64_t address = 0;
    uint64_t size_bytes = 0;
    uint32_t stride = 0;
};

struct SrtTable {
    uint32_t table_idx = 0;
    uint64_t address = 0;
    uint64_t size_bytes = 0;
    bool contains_descriptors = false;
    std::vector<SrtBufferDesc> buffers;
};

struct FauBlock {
    uint64_t gpu_va = 0;
    uint32_t word_count = 0;
    uint32_t words[kMaxFauWords] = {};
};

struct DecodedShaderProgram {
    uint64_t spd_va = 0;
    uint64_t binary_va = 0;
    uint32_t stage = 0;
    uint32_t preload_mask = 0;
    uint32_t ftz_mode = 0;
    bool suppress_nan = false;
    bool suppress_inf = false;
    std::vector<uint8_t> code;
    uint64_t code_hash = 0;
};

struct DecodedThreadStorage {
    uint64_t tsd_va = 0;
    uint32_t tls_size_bytes = 0;
    uint32_t wls_size_bytes = 0;
    uint64_t tls_alloc_va = 0;
    uint64_t wls_alloc_va = 0;
};

struct DecodedComputeJob {
    uint32_t gpu_arch = 11;
    uint32_t as_nr = 0;
    bool is_indirect = false;
    uint32_t wg_count[3] = {1, 1, 1};
    uint32_t wg_size[3] = {1, 1, 1};
    uint32_t task_axis = 0;
    uint32_t task_increment = 0;
    DecodedShaderProgram spd;
    DecodedThreadStorage tsd;
    FauBlock fau;
    std::vector<SrtTable> srt_tables;
};

void raise_fault(struct vulkend_mem *mem,
                 vulkend_fault_cb_t cb,
                 void *cb_user,
                 vulkend_fault_kind_t kind,
                 vulkend_fault_access_t access,
                 uint32_t as_nr,
                 uint32_t lpae_level,
                 uint64_t fault_va,
                 uint32_t csi_slot,
                 uint32_t pc_offset,
                 const char *detail);

/**
 * Unpacks a CSF RUN_COMPUTE (0x04) or RUN_COMPUTE_INDIRECT (0x2C) staging
 * register file across Valhall v10..v14, validating 64B descriptor alignment,
 * scanning the shader binary up to its terminal END flow marker through LPAE,
 * and populating 2D SRT tables and up to 256 words of FAU (Pages 0..3).
 */
bool decode_compute_job(struct vulkend_mem *mem,
                        uint32_t gpu_arch,
                        uint32_t as_nr,
                        uint8_t opcode,
                        const uint32_t *regs,
                        uint32_t reg_count,
                        DecodedComputeJob *out_job,
                        vulkend_fault_cb_t fault_cb,
                        void *fault_user);

/**
 * Unpacks 2D SRT resource tables starting at `srdt_va` (`table_count` entries)
 * while preserving `(table_idx, entry_idx)` rather than flattening tables.
 */
bool decode_srt_tables(struct vulkend_mem *mem,
                       uint32_t gpu_arch,
                       uint32_t as_nr,
                       uint64_t srdt_va,
                       uint32_t table_count,
                       std::vector<SrtTable> *out_tables,
                       vulkend_fault_cb_t fault_cb,
                       void *fault_user);

/** Reads up to 256 32-bit FAU words (Pages 0..3) from `fau_va`. */
bool decode_fau_block(struct vulkend_mem *mem,
                      uint32_t as_nr,
                      uint64_t fau_va,
                      uint32_t requested_words,
                      FauBlock *out_fau,
                      vulkend_fault_cb_t fault_cb,
                      void *fault_user);

/** Scans a Valhall shader binary via LPAE EXEC checks up to its terminal END flow. */
bool scan_valhall_shader_binary(struct vulkend_mem *mem,
                                uint32_t gpu_arch,
                                uint32_t as_nr,
                                uint64_t binary_va,
                                size_t max_scan_bytes,
                                std::vector<uint8_t> *out_code,
                                vulkend_fault_cb_t fault_cb,
                                void *fault_user);

} // namespace vulkend::gpu
