#pragma once

#include "analysis/vh_direct_desc_precheck.h"
#include "frontend/vh_cfg.h"
#include "ir/spv_module.h"
#include "lower/vh_combinators.h"
#include "valhall_spirv_lower_gen.h"
#include "vulkend/vulkend_shader_provider.h"

#include <array>
#include <functional>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace v2s {

/**
 * Compute ABI mode for Pass 5 SPIR-V emission:
 *  - ProbeTest: M2/M3 lockstep harness ABI (Set 0 Binding 0 = in_buf, Binding 1 = out_buf).
 *  - VulkendReconciled: Production reconciled Set 0..3 ABI driven by vulkend_descriptor_layout_t.
 */
enum class VhComputeAbiMode : uint8_t {
    ProbeTest = 0,
    VulkendReconciled = 1,
};

/**
 * Compile-time provenance tag for a 64-bit register pair written by LEA_BUF_IMM,
 * enabling zero-overhead Set 1 SRT SSBO / WLS / TLS lowering without BDA hashing.
 */
enum class VhAddrSpace : uint8_t {
    GenericBda = 0,
    SrtSsbo = 1,
    Wls = 2,
    Tls = 3,
    IdvsPosOut = 4,
    IdvsVaryOut = 5,
};

struct VhStaticAddrOrigin {
    VhAddrSpace space = VhAddrSpace::GenericBda;
    uint32_t binding_index = 0u;
    SpvId byte_offset_u32{0u};
};

/**
 * Pre-pass memory/sync usage summary collected across a decoded Valhall CFG.
 */
struct VhMemScanResult {
    bool uses_bda = false;
    bool uses_bda_store = false;
    bool uses_wls = false;
    bool uses_tls = false;
    bool uses_barrier = false;
    bool uses_atomics_i64 = false;
    bool uses_subword_bda_store = false;
    bool uses_bda_tex = false;
    bool uses_bda_tex_single = false;
    bool uses_bda_tex_samp = false;
    bool uses_tex_dir_lookup = false;
    bool uses_ld_tex_unpack = false;
    bool uses_st_cvt = false;
    bool uses_srt_dir_ea = false;
    uint32_t used_ssbo_mask = 0u;
    uint32_t insn_count = 0u;
    uint32_t bda_op_count = 0u;
};

/**
 * Scans `cfg` to determine whether the shader requires PhysicalStorageBuffer64
 * (`%fn_bda_translate`), specific BDA helper functions, Workgroup/WLS, Private/TLS,
 * or 64-bit atomic capabilities. Stage- and mode-aware so native Set 2 textures,
 * native VS attributes, graphics ST_CVT, and IDVS outputs do not force BDA.
 */
VhMemScanResult vh_scan_mem_usage(const VhCfg &cfg,
                                  uint32_t srt_ssbo_count,
                                  uint32_t wls_size_bytes,
                                  uint32_t tls_size_bytes,
                                  bool force_bda_hook,
                                  bool is_compute_stage = true,
                                  bool is_vertex_stage = false,
                                  bool allow_bda_tex = false,
                                  bool allow_bda_attr = false);

/** Returns true if `insn` is a Milestone 4 memory, atomic, or sync op supported by VhMemLower. */
bool vh_is_supported_mem_atomic_sync(const VhInsn &insn) noexcept;

/**
 * Milestone 4 memory, atomic, and barrier lowering context for Valhall compute shaders.
 *
 * Manages:
 *  - Reconciled Set 0..3 descriptor variables from `vulkend_descriptor_layout_t`
 *    (Set 0: B0 FAU, B14 4,096-slot BDA Hash Table, B15 Fault Feedback SSBO;
 *     Set 1: B0..15 SRT SSBOs; Set 3: B8 WLS / B9 TLS + Workgroup/Private arrays)
 *  - Reusable `%fn_bda_translate(uint64_t guest_va, uint32_t fault_pc) -> uint64_t`
 *    performing 48-bit open-addressed linear-probe lookup with atomic Binding 15 fault logging
 *  - Direct Set 1 SRT fast path for static `LEA_BUF_IMM` + `LOAD`/`STORE`
 *  - All 12 Valhall `atomic` specs (`ATOM`, `ATOM1`, `ATOM_RETURN`, `ATOM1_RETURN`,
 *    `AXCHG`, `ACMPXCHG` in `.i32` and `.i64`) with `Scope::Device` + `AcquireRelease`
 *  - `BARRIER` (`OpControlBarrier`) and `FENCE` / `CONDITIONAL_WAIT` (`OpMemoryBarrier`)
 */
class VhMemLower {
public:
    VhMemLower(SpvModule &mod,
               const vulkend_descriptor_layout_t &layout,
               const VhMemScanResult &scan,
               uint32_t srt_ssbo_count,
               uint32_t wls_size_bytes,
               uint32_t tls_size_bytes,
               bool synthetic_short_ssbo0,
               bool debug_symbols,
               bool is_compute_stage = true,
               uint32_t fau_binding_override = 0xFFFFFFFFu,
               bool allow_bda_tex = false,
               bool allow_bda_attr = false,
               bool enable_gpu_desc_walk = false,
               bool enable_bda_tlb = false,
               bool enable_bda_tlb_subgroup = false,
               const VhDirectDescPlan *direct_desc_plan = nullptr,
               bool mmu_mode_relaxed = false);

    /**
     * Emits all Set 0..3 storage buffer variables, Workgroup/Private arrays, and
     * compute built-in Input variables, returning the full entry-point interface list.
     */
    void declare_descriptors_and_builtins(std::vector<SpvId> &out_interface);

    /**
     * Emits the reusable `%fn_bda_translate(u64 guest_va, u32 fault_pc) -> u64` helper
     * function before `main` when `uses_bda` is true.
     */
    void emit_bda_walk_page_helper();
    void emit_bda_translate_helper();
    void emit_bda_mode_init();
    void emit_srt_dir_ea_helper();

    /** Clears intra-block static SRT/WLS/TLS address provenance on basic-block entry. */
    void begin_block() noexcept;

    /** Invalidates static provenance if `reg` is overwritten by a non-LEA instruction. */
    void invalidate_reg(uint8_t reg) noexcept;

    /** Emits compute built-in preloads into Valhall GPRs r55..r62 at shader entry. */
    void emit_compute_builtin_preloads(std::array<SpvId, 8> &out_r55_to_r62);

    /** Lowers a single Valhall memory, atomic, or sync instruction. */
    bool lower_insn(VhLowerCtx &ctx, const VhInsn &insn, uint32_t pc_index);

    static constexpr uint32_t kBdaHashSlots = 16384u;
    static constexpr uint32_t kBdaHashMask = 16383u;
    static constexpr uint32_t kBdaHashShift = 50u;
    static constexpr uint32_t kSrtDirOffset = 16384u;
    static constexpr uint32_t kSrtDirSlots = 256u;
    static constexpr uint32_t kSrtDirMask = 255u;
    static constexpr uint32_t kVsSrtDirOffset = kSrtDirOffset + kSrtDirSlots;
    static constexpr uint32_t kVarySrtDirOffset = kVsSrtDirOffset + kSrtDirSlots;
    static constexpr uint32_t kTexDirOffset = kVarySrtDirOffset + kSrtDirSlots;
    static constexpr uint32_t kCompactTexDirOffset = 1u;

    /** Selects which 64-slot SRT directory in Set 0 Binding 14 LEA_BUF/LEA_PKA reads from. */
    void set_srt_dir_offset(uint32_t offset) noexcept { srt_dir_offset_ = offset; }

    /** Sets the active FAU word offset for direct-descriptor LD_PKA slot lookups. */
    void set_fau_word_offset(uint32_t offset) noexcept { fau_word_offset_ = offset; }

    /** Marks a compute workgroup as single-threaded (1x1x1) so BARRIER lowers to OpMemoryBarrier. */
    void set_single_thread_wg(bool v) noexcept { single_thread_wg_ = v; }

    /** Enables 4-byte aligned word-load fast path for FAU-offset direct LD_PKA loads. */
    void set_direct_pka_aligned4(bool v) noexcept { direct_pka_aligned4_ = v; }

    using IdvsOutputWriter = std::function<void(bool is_pos_buf, uint32_t byte_off, uint32_t xfer_bytes, const SpvId words[4])>;
    void set_idvs_output_writer(IdvsOutputWriter fn) { idvs_output_writer_ = std::move(fn); }

    SpvId fau_buf() const noexcept { return fau_buf_; }
    SpvTypeId t_ptr_ssbo_u32() const noexcept { return t_ptr_ssbo_u32_; }
    SpvId global_invoc_id_var() const noexcept { return gl_global_invoc_id_; }
    SpvId local_invoc_id_var() const noexcept { return gl_local_invoc_id_; }
    SpvId workgroup_id_var() const noexcept { return gl_workgroup_id_; }
    SpvId local_invoc_idx_var() const noexcept { return gl_local_invoc_idx_; }
    bool uses_bda() const noexcept { return scan_.uses_bda; }
    bool uses_bda_store() const noexcept { return emitted_bda_store_; }
    bool uses_wls() const noexcept { return scan_.uses_wls; }
    bool uses_tls() const noexcept { return scan_.uses_tls; }
    bool is_compute_stage() const noexcept { return is_compute_stage_; }
    bool allow_bda_tex() const noexcept { return allow_bda_tex_; }
    bool allow_bda_attr() const noexcept { return allow_bda_attr_; }
    void set_var_in_loader(std::function<SpvId(uint32_t)> fn) { var_in_loader_ = std::move(fn); }
    uint32_t used_ssbo_mask() const noexcept { return used_ssbo_mask_; }

private:
    static constexpr uint32_t kTexDirMaxEntries = 8192u;
    static constexpr uint32_t kTexDirHashMask = kTexDirMaxEntries - 1u;
    static constexpr uint32_t kTexDirHashShift = 19u;
    static constexpr uint32_t kTexDirProbeSteps = 16u;
    static constexpr uint32_t kSampDirOffset = kTexDirOffset + kTexDirMaxEntries * 3u;
    static constexpr uint32_t kCompactSampDirOffset = kCompactTexDirOffset + kTexDirMaxEntries * 3u;
    static constexpr uint32_t kSampDirMaxEntries = 8192u;
    static constexpr uint32_t kSampDirHashMask = kSampDirMaxEntries - 1u;
    static constexpr uint32_t kSampDirHashShift = 19u;
    static constexpr uint32_t kSampDirProbeSteps = 16u;
    static constexpr uint32_t kDirFibHashMult = 2654435769u;
    static constexpr uint64_t kBdaHashMult = 0x9E3779B97F4A7C15ULL;
    static constexpr uint64_t kGuestVaMask = 0x0000FFFFFFFFFFFFULL;
    static constexpr uint32_t kFaultTypeTranslation = 1u;
    static constexpr uint32_t kFaultTypePermission = 2u;
    static constexpr uint32_t kFaultAccessRead = 1u;
    static constexpr uint32_t kFaultAccessWrite = 2u;

    SpvId load_gid_x();
    SpvId read_base_va64(VhLowerCtx &ctx, const VhInsn &insn);
    SpvId call_bda_translate(SpvId guest_va_u64, uint32_t pc_bytes, uint32_t fault_access);
    SpvId call_bda_translate_dyn(SpvId guest_va_u64, SpvId pc_bytes_u32, uint32_t fault_access);
    SpvId emit_srt_dir_ea(SpvId byte_off_u32, SpvId pkt_u32);
    bool emit_bda_load_at_guest_va(VhLowerCtx &ctx, SpvId guest_va, uint8_t sr_reg,
                                   uint32_t xfer_bytes, bool sign_ext, uint32_t pc_index,
                                   SpvId *out_merged_words = nullptr,
                                   SpvLabelId *out_merge_lbl = nullptr);
    bool emit_bda_load_at_host_va(VhLowerCtx &ctx, SpvId host_va, uint8_t sr_reg,
                                  uint32_t xfer_bytes, bool sign_ext,
                                  SpvId *out_merged_words = nullptr,
                                  SpvLabelId *out_merge_lbl = nullptr);
    void emit_srt_dir_base_helper();
    struct SrtDirBase {
        SpvId va{0u};
        SpvId stride{0u};
    };
    SrtDirBase emit_srt_dir_base(SpvId pkt_u32);

    bool lower_lea_buf(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_lea_pka(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_ld_pka(VhLowerCtx &ctx, const VhInsn &insn, const VhLowerRule &rule, uint32_t pc_index);
    struct TexDirLookup {
        SpvId guest_va{0u};
        SpvId cvt_desc{0u};
        SpvId bpp{0u};
        SpvId flags{0u};
    };
    struct TexDirEntry {
        SpvId plane_va{0u};
        SpvId valid_va{0u};
        SpvId bpp{0u};
        SpvId flags{0u};
        SpvId tex_dim{0u};
        SpvId log2_samples{0u};
        SpvId width{0u};
        SpvId height{0u};
        SpvId row_stride{0u};
        SpvId cvt_desc{0u};
        SpvId slice_stride{0u};
        SpvId max_z{0u};
    };
    struct SampDirEntry {
        SpvId wrap_s{0u};
        SpvId wrap_t{0u};
        SpvId wrap_r{0u};
        SpvId normalized{0u};
        SpvId linear_filter{0u};
        SpvId srgb_override{0u};
        SpvId compare_func{0u};
    };
    TexDirEntry emit_tex_dir_entry(SpvId tbl_u32, SpvId idx_u32, uint32_t key_ns_bits = 0u, SpvId mip_s32 = SpvId{0u}, SpvId key_ns_id = SpvId{0u});
    TexDirLookup emit_tex_dir_lookup_body(SpvId tbl_u32, SpvId idx_u32, SpvId xy_u32, SpvId zw_u32, SpvId key_ns_id, SpvId is_attr_b, SpvId has_zw_b);
    std::array<SpvId, 4> emit_unpack_ld_tex_bda_body(const SpvId words[4], SpvId flags, SpvId bpp, SpvId fill_attr_w_b);
    SampDirEntry emit_samp_dir_lookup(SpvId smp_tbl_u32, SpvId smp_idx_u32);
    SpvId emit_wrap_coord_s32(SpvId coord_s32, SpvId dim_u32, SpvId wrap_mode_u32);
    SpvId emit_tex_addr_from_entry(const TexDirEntry &ent, SpvId x_u32, SpvId y_u32, SpvId z_u32);
    SpvId emit_interleaved_64k_offset(SpvId x_u32, SpvId y_u32, SpvId width_u32, SpvId row_stride_u32, SpvId bpp_u32);
    std::array<SpvId, 4> emit_sample_texel_bda(const TexDirEntry &ent, SpvId x_u32, SpvId y_u32,
                                               SpvId z_u32, SpvId pc_bytes_u32,
                                               SpvLabelId *out_end_lbl);
    std::array<SpvId, 4> call_sample_texel_bda(const TexDirEntry &ent, SpvId x_u32, SpvId y_u32,
                                               SpvId z_u32, SpvId pc_bytes_u32);
    TexDirLookup emit_tex_dir_lookup(SpvId tbl_u32, SpvId idx_u32, SpvId xy_u32, SpvId zw_u32 = SpvId{0u}, bool is_attr = false, bool is_tex_single = false, SpvId u_bits = SpvId{0u}, SpvId v_bits = SpvId{0u}, bool z_is_direct = false, bool z_is_norm_f32 = false, bool z_is_array_f32 = false);
    bool lower_lea_tex_bda(VhLowerCtx &ctx, const VhInsn &insn, bool is_imm, bool is_attr = false);
    bool lower_ld_tex_bda(VhLowerCtx &ctx, const VhInsn &insn, bool is_imm, uint32_t pc_index, bool is_attr = false);
    void emit_st_cvt_bda_body(SpvId lane_va, SpvId cvt, const SpvId words_in[4],
                              SpvId def_bpp_u32, SpvId pc_bytes_u32);
    bool lower_st_cvt_bda(VhLowerCtx &ctx, const VhInsn &insn, uint32_t pc_index);
    bool lower_ld_cvt_bda(VhLowerCtx &ctx, const VhInsn &insn, uint32_t pc_index);
    struct MaliCvtInfo {
        SpvId bpp{0u};
        SpvId unpack_mode{0u};
        SpvId is_int{0u};
        SpvId is_raw{0u};
        SpvId is_const{0u};
        SpvId is_srgb{0u};
    };
    MaliCvtInfo emit_decode_mali_cvt(SpvId cvt_u32, SpvId def_bpp_u32);
    MaliCvtInfo emit_decode_mali_cvt(SpvId cvt_u32, uint32_t def_bpp);
    SpvId emit_mali_rgb_order_to_swz12(SpvId order_u32);
    SpvId emit_srgb_to_linear_u32(SpvId bits_u32);
    std::array<SpvId, 4> emit_unpack_channels_bda(const SpvId words[4], SpvId bpp,
                                                  SpvId unpack_mode, SpvId is_int_fmt,
                                                  SpvId is_raw_fmt, SpvId is_srgb,
                                                  SpvId swz12, SpvId apply_swz,
                                                  SpvLabelId *out_end_lbl = nullptr);
    bool lower_tex_fetch_bda(VhLowerCtx &ctx, const VhInsn &insn, uint32_t pc_index,
                             bool is_tex_single = false, bool is_gather = false);
    bool lower_load(VhLowerCtx &ctx, const VhInsn &insn, const VhLowerRule &rule, uint32_t pc_index);
    bool lower_store(VhLowerCtx &ctx, const VhInsn &insn, const VhLowerRule &rule, uint32_t pc_index);
    bool lower_atomic(VhLowerCtx &ctx, const VhInsn &insn, const VhLowerRule &rule, uint32_t pc_index);
    bool lower_barrier(const VhLowerRule &rule);

    SpvId emit_ssbo_load_bytes(SpvId ssbo_var, SpvId byte_off_u32, uint32_t xfer_bytes,
                               bool sign_ext, uint32_t word_idx);
    void emit_ssbo_load_vec(SpvId ssbo_var, SpvId byte_off_u32, uint32_t xfer_bytes,
                            bool sign_ext, uint32_t nregs, SpvId *out_words,
                            bool assume_align4 = false);
    void emit_ssbo_store_bytes(SpvId ssbo_var, SpvId byte_off_u32, uint32_t xfer_bytes,
                               const SpvId *words, uint32_t nregs);
    SpvId emit_array_load_u32(SpvId arr_var, spv::StorageClass sc, uint32_t arr_words, SpvId word_idx);
    void emit_array_store_u32(SpvId arr_var, spv::StorageClass sc, uint32_t arr_words,
                              SpvId word_idx, SpvId val_u32);

    SpvModule &mod_;
    vulkend_descriptor_layout_t layout_;
    VhMemScanResult scan_;
    uint32_t srt_ssbo_count_ = 0u;
    uint32_t wls_words_ = 0u;
    uint32_t tls_words_ = 0u;
    bool synthetic_short_ssbo0_ = false;
    bool debug_symbols_ = false;
    bool is_compute_stage_ = true;
    bool allow_bda_tex_ = true;
    bool allow_bda_attr_ = false;
    bool enable_gpu_desc_walk_ = false;
    bool mmu_mode_relaxed_ = false;
    bool enable_bda_tlb_ = false;
    bool enable_bda_tlb_subgroup_ = false;
    std::function<SpvId(uint32_t)> var_in_loader_;
    IdvsOutputWriter idvs_output_writer_;
    uint32_t fau_binding_ = 0u;
    uint32_t used_ssbo_mask_ = 0u;
    bool emitted_bda_store_ = false;
    uint32_t srt_dir_offset_ = kSrtDirOffset;
    uint32_t fau_word_offset_ = 0u;

    // Common SPIR-V types
    SpvTypeId t_void_{0u};
    SpvTypeId t_bool_{0u};
    SpvTypeId t_u32_{0u};
    SpvTypeId t_u64_{0u};
    SpvTypeId t_v3u32_{0u};
    SpvTypeId t_ptr_ssbo_u32_{0u};
    SpvTypeId t_ptr_ssbo_u64_{0u};
    SpvTypeId t_ptr_psb_u32_{0u};
    SpvTypeId t_ptr_psb_u64_{0u};
    SpvTypeId t_ptr_psb_u16_{0u};
    SpvTypeId t_ptr_psb_u8_{0u};
    SpvTypeId t_ptr_wg_u32_{0u};
    SpvTypeId t_ptr_priv_u32_{0u};

    // Descriptor variables
    SpvId fau_buf_{0u};
    SpvId bda_table_buf_{0u};
    SpvId fault_fb_buf_{0u};
    SpvId bda_is_radix_var_{0u};
    SpvId bda_mode_var_{0u};
    SpvId pt_l1_mask_var_{0u};
    SpvId pt_l1_bda_var_{0u};
    SpvId scratch_bda_var_{0u};
    SpvId tlb_tag0_var_{0u};
    SpvId tlb_base0_var_{0u};
    SpvId tlb_tag1_var_{0u};
    SpvId tlb_base1_var_{0u};
    std::array<SpvId, 16> srt_ssbos_;
    SpvId wls_ssbo_{0u};
    SpvId tls_ssbo_{0u};
    SpvId wls_wg_arr_{0u};
    SpvId tls_priv_arr_{0u};

    // Compute built-in variables
    SpvId gl_global_invoc_id_{0u};
    SpvId gl_local_invoc_id_{0u};
    SpvId gl_workgroup_id_{0u};
    SpvId gl_local_invoc_idx_{0u};

    // Reusable BDA and descriptor-directory helper functions
    SpvId fn_bda_walk_page_{0u};
    SpvId fn_bda_translate_{0u};
    SpvId fn_tex_dir_find_slot_{0u};
    SpvId fn_samp_dir_lookup_{0u};
    SpvId fn_srt_dir_ea_{0u};
    SpvTypeId t_srt_dir_base_ret_{0u};
    SpvId fn_srt_dir_base_{0u};
    SpvId fn_sample_texel_bda_{0u};
    SpvId fn_tex_single_bda_{0u};
    SpvTypeId t_tex_dir_lookup_ret_{0u};
    SpvId fn_tex_dir_lookup_{0u};
    SpvId fn_unpack_ld_tex_bda_{0u};
    SpvId fn_st_cvt_bda_{0u};

    // Intra-block static address provenance (keyed by low register index of 64-bit pair)
    std::array<VhStaticAddrOrigin, 64> addr_origin_{};

    // Intra-block FAU-keyed SRT base + BDA host translation cache for LD_PKA
    struct SrtPkaCacheEntry {
        SpvId base_va{0u};
        SpvId stride{0u};
        SpvId host_base_va{0u};
    };
    std::unordered_map<uint64_t, SrtPkaCacheEntry> srt_pka_cache_;
    const VhDirectDescPlan *direct_desc_plan_ = nullptr;
    bool single_thread_wg_ = false;
    bool direct_pka_aligned4_ = false;
};

}  // namespace v2s
