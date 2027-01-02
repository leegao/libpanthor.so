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

struct SrtTextureMip {
    uint64_t plane_va = 0;
    uint64_t surfaces_va = 0;
    uint64_t surface_bytes = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t row_stride = 0;
    uint32_t slice_stride = 0;
    bool is_u_interleaved = false;
    bool is_interleaved_64k = false;
    bool is_afbc = false;
    uint8_t afbc_sb_size = 0;
    bool afbc_ytr = false;
    bool afbc_split_block = false;
    bool afbc_tiled_hdr = false;
    uint32_t afbc_plane_size = 0;
};

struct SrtTextureDesc {
    uint32_t table_idx = 0;
    uint32_t entry_idx = 0;
    uint64_t plane_va = 0;
    uint64_t surfaces_va = 0;
    uint64_t surface_bytes = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t row_stride = 0;
    uint32_t slice_stride = 0;
    uint32_t bpp = 4;
    uint32_t fmt22 = 0;
    uint32_t cvt_desc = 0;
    uint16_t swizzle = 0x688u;
    bool is_u_interleaved = false;
    bool is_interleaved_64k = false;
    bool is_afbc = false;
    uint8_t afbc_sb_size = 0;
    bool afbc_ytr = false;
    bool afbc_split_block = false;
    bool afbc_tiled_hdr = false;
    uint32_t afbc_plane_size = 0;
    uint32_t tex_dim = 2;
    uint32_t array_size = 1;
    uint32_t depth = 1;
    uint8_t log2_samples = 0;
    bool is_attr = false;
    bool is_synth_prim_idx = false;
    uint8_t attr_freq = 0;
    uint8_t attr_div_r = 0;
    uint8_t attr_div_e = 0;
    uint32_t attr_div_d = 0;
    uint32_t mip_levels = 1;
    std::vector<SrtTextureMip> extra_mips;
    bool unsupported_tex = false;
};

struct SrtSamplerDesc {
    uint32_t table_idx = 0;
    uint32_t entry_idx = 0;
    uint32_t wrap_s = 9u;
    uint32_t wrap_t = 9u;
    uint32_t wrap_r = 9u;
    bool normalized = true;
    bool min_nearest = true;
    bool mag_nearest = true;
    bool srgb_override = false;
    uint32_t compare_func = 0u;
    uint32_t border_rgba[4] = {0u, 0u, 0u, 0x3F800000u};
};

struct SrtTable {
    uint32_t table_idx = 0;
    uint64_t address = 0;
    uint64_t size_bytes = 0;
    bool contains_descriptors = false;
    std::vector<SrtBufferDesc> buffers;
    std::vector<SrtTextureDesc> textures;
    std::vector<SrtSamplerDesc> samplers;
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
    bool has_pilot = false;
    DecodedShaderProgram pilot_spd;
    DecodedThreadStorage tsd;
    FauBlock fau;
    uint64_t srdt_va = 0;
    std::vector<SrtTable> srt_tables;
};

struct DecodedIdvs2Job {
    uint32_t gpu_arch = 12;
    uint32_t as_nr = 0;
    uint32_t vertex_count = 0;
    uint32_t instance_count = 1;
    uint64_t fbd_va = 0;
    DecodedShaderProgram pos_spd;
    DecodedShaderProgram vary_spd;
    DecodedShaderProgram frag_spd;
};

struct DecodedFragment2Job {
    uint32_t gpu_arch = 14;
    uint32_t as_nr = 0;
    uint64_t fbd_va = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t bound_min_x = 0;
    uint32_t bound_min_y = 0;
    uint32_t bound_max_x = 0;
    uint32_t bound_max_y = 0;
    uint32_t render_target_count = 0;
    bool has_zs_crc_ext = false;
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
 * Optional per-table decode cache callbacks passed into `decode_srt_tables_ex`.
 * Allows callers to reuse already-decoded static SRT tables (e.g. texture/sampler
 * tables) when another table in the same SRDT directory rotates per frame.
 */
struct SrtTableCacheLookup {
    bool (*try_reuse)(void *user,
                      uint32_t as_nr,
                      uint32_t table_idx,
                      const uint32_t res_words[4],
                      uint64_t tbl_addr,
                      size_t tbl_bytes,
                      const uint32_t *table_ptr,
                      SrtTable *out_tbl) = nullptr;
    void (*store)(void *user,
                  uint32_t as_nr,
                  uint32_t table_idx,
                  const uint32_t res_words[4],
                  uint64_t tbl_addr,
                  size_t tbl_bytes,
                  const uint32_t *table_ptr,
                  const SrtTable &tbl) = nullptr;
    void *user = nullptr;
    bool tex_samp_only = false;
    uint64_t *out_attr_buf_tables_mask = nullptr;
    /* Sorted unique (buf_table << 16) | buf_index keys referenced by Attribute descriptors. */
    std::vector<uint32_t> *out_attr_buf_entries = nullptr;
};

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

/**
 * Extended SRDT unpacker accepting an explicit `strict_emu` flag (avoiding hot-path
 * getenv() calls) and an optional per-table cache (`table_cache`).
 */
bool decode_srt_tables_ex(struct vulkend_mem *mem,
                          uint32_t gpu_arch,
                          uint32_t as_nr,
                          uint64_t srdt_va,
                          uint32_t table_count,
                          bool strict_emu,
                          const SrtTableCacheLookup *table_cache,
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

/** Decodes a v12+ RUN_IDVS2 (0x0A) draw command into position/varying/fragment SPDs and FBD VA. */
bool decode_idvs2_job(struct vulkend_mem *mem,
                      uint32_t gpu_arch,
                      uint32_t as_nr,
                      const uint32_t *regs,
                      uint32_t reg_count,
                      DecodedIdvs2Job *out_job,
                      vulkend_fault_cb_t fault_cb,
                      void *fault_user);

/** Decodes a v14+ RUN_FRAGMENT2 (0x0B) command and its FramebufferParameters descriptor. */
bool decode_fragment2_job(struct vulkend_mem *mem,
                          uint32_t gpu_arch,
                          uint32_t as_nr,
                          const uint32_t *regs,
                          uint32_t reg_count,
                          DecodedFragment2Job *out_job,
                          vulkend_fault_cb_t fault_cb,
                          void *fault_user);


void fill_tex_directory(vulkend_bda_hash_slot_t *tex_slots,
                        const std::vector<SrtTable> &tables);
uint32_t compute_tex_unpack_mode(const SrtTextureDesc &td,
                                 bool *out_is_raw = nullptr,
                                 bool *out_is_int_fmt = nullptr);

void fill_tex_directory_ns(vulkend_bda_hash_slot_t *tex_slots,
                           const std::vector<SrtTable> &tables,
                           uint32_t key_ns_bits,
                           bool clear_first,
                           bool attrs_only);
void fill_samp_directory(vulkend_bda_hash_slot_t *samp_slots,
                         const std::vector<SrtTable> &tables);

} // namespace vulkend::gpu
