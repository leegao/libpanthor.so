#pragma once

#include "spv_builder_gen.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace v2s {

inline constexpr size_t kDefaultMaxArenaBytes = 64u * 1024u * 1024u;
inline constexpr size_t kDefaultMaxSpirvBytes = 16u * 1024u * 1024u;

/**
 * Single-owner bump-pointer arena with a hard configurable byte ceiling.
 * Freed in O(slabs) on destruction; never throws.
 */
class SpvArena {
public:
    explicit SpvArena(size_t max_bytes = kDefaultMaxArenaBytes) noexcept;
    ~SpvArena();

    SpvArena(const SpvArena &) = delete;
    SpvArena &operator=(const SpvArena &) = delete;

    void *alloc(size_t bytes, size_t align = 8u) noexcept;

    template <typename T>
    T *alloc_array(size_t count) noexcept {
        if (count == 0u) return nullptr;
        return static_cast<T *>(alloc(count * sizeof(T), alignof(T)));
    }

    size_t bytes_used() const noexcept { return total_used_; }
    size_t max_bytes() const noexcept { return max_bytes_; }
    bool oom() const noexcept { return oom_; }

private:
    struct Slab {
        Slab *next;
        size_t cap;
        size_t used;
        alignas(16) uint8_t data[1];
    };

    Slab *head_ = nullptr;
    size_t total_allocated_ = 0u;
    size_t total_used_ = 0u;
    size_t max_bytes_ = kDefaultMaxArenaBytes;
    bool oom_ = false;
};

/**
 * Arena-backed contiguous uint32_t word stream for one SPIR-V §2.4 section.
 */
class SpvWordStream {
public:
    explicit SpvWordStream(SpvArena &arena) noexcept : arena_(&arena) {}

    void push(uint32_t word) noexcept;
    void push_string(std::string_view s) noexcept;
    uint32_t begin_insn() noexcept;
    void end_insn(uint32_t start_offset, spv::Op op) noexcept;

    const uint32_t *data() const noexcept { return data_; }
    uint32_t size() const noexcept { return len_; }
    bool empty() const noexcept { return len_ == 0u; }

private:
    bool grow(uint32_t min_cap) noexcept;

    SpvArena *arena_ = nullptr;
    uint32_t *data_ = nullptr;
    uint32_t len_ = 0u;
    uint32_t cap_ = 0u;
};

/**
 * Unbounded open-addressed hash table for deduplicating SPIR-V types and
 * constants inside SpvArena without any fixed-size ceiling.
 */
class SpvInternTable {
public:
    explicit SpvInternTable(SpvArena &arena) noexcept : arena_(&arena) {}

    /** Looks up a key sequence; returns 0 if absent. */
    uint32_t find(const uint32_t *key, uint32_t key_len) const noexcept;

    /** Inserts (key -> id); returns false on arena OOM. */
    bool insert(const uint32_t *key, uint32_t key_len, uint32_t id) noexcept;

    uint32_t size() const noexcept { return count_; }

private:
    struct Entry {
        const uint32_t *key;
        uint32_t key_len;
        uint32_t hash;
        uint32_t id;
    };

    static uint32_t hash_words(const uint32_t *key, uint32_t key_len) noexcept;
    bool rehash(uint32_t new_cap) noexcept;

    SpvArena *arena_ = nullptr;
    Entry *entries_ = nullptr;
    uint32_t cap_ = 0u;
    uint32_t count_ = 0u;
};

/**
 * Grammar-driven, section-segregated SPIR-V 1.5/1.6 module builder.
 *
 * Maintains independent word streams per SPIR-V §2.4 logical section,
 * unbounded hash-interned type and constant pools, automatic transitive
 * capability/extension closure, and optional OpString/OpName/OpLine debug
 * mappings back to Valhall PC byte offsets (pc * 8).
 */
class SpvModule : public SpvBuilderMixin<SpvModule> {
public:
    explicit SpvModule(uint32_t spirv_version = spv::kVersion1_6,
                       size_t max_arena_bytes = kDefaultMaxArenaBytes,
                       size_t max_output_bytes = kDefaultMaxSpirvBytes);

    SpvModule(const SpvModule &) = delete;
    SpvModule &operator=(const SpvModule &) = delete;

    // CRTP hooks required by SpvBuilderMixin
    SpvId alloc_id() noexcept { return SpvId{next_id_++}; }
    SpvTypeId alloc_type_id() noexcept {
        const uint32_t id = next_id_++;
        if (id >= is_type_id_.size()) is_type_id_.resize(static_cast<size_t>(id) + 64u, 0u);
        is_type_id_[id] = 1u;
        return SpvTypeId{id};
    }
    SpvLabelId alloc_label_id() noexcept { return SpvLabelId{next_id_++}; }
    void emit_label_id(SpvLabelId id) noexcept {
        clear_block_cse();
        const uint32_t s = begin_insn(SpvSection::Functions);
        push_word(SpvSection::Functions, id.raw());
        end_insn(SpvSection::Functions, s, spv::Op::OpLabel);
    }

    void push_word(SpvSection sec, uint32_t word) noexcept {
        sections_[static_cast<uint8_t>(sec)].push(word);
    }
    void push_string(SpvSection sec, std::string_view s) noexcept {
        sections_[static_cast<uint8_t>(sec)].push_string(s);
    }
    uint32_t begin_insn(SpvSection sec) noexcept {
        return sections_[static_cast<uint8_t>(sec)].begin_insn();
    }
    void end_insn(SpvSection sec, uint32_t start, spv::Op op) noexcept {
        auto &stream = sections_[static_cast<uint8_t>(sec)];
        stream.end_insn(start, op);
        on_insn_emitted(sec, start, op);
    }

    /**
     * Bitcast emitter with identity elimination, 32-bit constant folding,
     * SSA-dominance-preserving round-trip/chain cancellation, and per-block CSE.
     */
    SpvId emit_bitcast(SpvTypeId result_type, SpvId operand);

    /**
     * If `id` was produced by an OpBitcast from a value of type `expected_src_type`,
     * returns that source SSA ID; otherwise returns invalid SpvId{0}.
     */
    SpvId try_unwrap_bitcast_src(SpvId id, SpvTypeId expected_src_type) const noexcept;

    /** Per-basic-block OpAccessChain CSE. */
    SpvId emit_access_chain(SpvTypeId result_type, SpvId base, std::span<const SpvId> indexes = {});

    /** Per-basic-block OpCompositeExtract CSE. */
    SpvId emit_composite_extract(SpvTypeId result_type, SpvId composite, std::span<const uint32_t> indexes = {});

    /** Constant folding, algebraic simplification, and per-BB CSE for hot 32-bit integer ALU ops. */
    SpvId emit_bit_field_u_extract(SpvTypeId result_type, SpvId base, SpvId offset, SpvId count);
    SpvId emit_shift_right_logical(SpvTypeId result_type, SpvId base, SpvId shift);
    SpvId emit_shift_left_logical(SpvTypeId result_type, SpvId base, SpvId shift);
    SpvId emit_bitwise_and(SpvTypeId result_type, SpvId operand_1, SpvId operand_2);
    SpvId emit_bitwise_or(SpvTypeId result_type, SpvId operand_1, SpvId operand_2);
    SpvId emit_bitwise_xor(SpvTypeId result_type, SpvId operand_1, SpvId operand_2);
    SpvId emit_i_add(SpvTypeId result_type, SpvId operand_1, SpvId operand_2);
    SpvId emit_i_sub(SpvTypeId result_type, SpvId operand_1, SpvId operand_2);
    /** Per-BB CSE + double-negation folding for OpFNegate (v232 S4B.3). */
    SpvId emit_f_negate(SpvTypeId result_type, SpvId operand);

    /** Per-BB store-to-load & redundant-load forwarding for unaliased Private/Function OpVariables (v233). */
    SpvId emit_load(SpvTypeId result_type,
                    SpvId pointer,
                    std::optional<spv::MemoryAccessMask> memoryaccess = std::nullopt,
                    std::span<const uint32_t> extra_words = {});

    /** Registers a capability and its transitive grammar closure (capabilities + extension). */
    void require_capability(spv::Capability cap);

    /** Registers any capability/extension required by the given SPIR-V opcode. */
    void require_op_caps(spv::Op op);

    /** Registers a SPIR-V extension name (deduplicated and sorted on finalize). */
    void require_extension(std::string_view ext);

    /** Interned GLSL.std.450 extended instruction set import. */
    SpvId import_glsl_std_450();

    /** Emits OpExtInst targeting GLSL.std.450. */
    SpvId emit_glsl_ext(SpvTypeId result_type,
                        spv::GLSLstd450 op,
                        std::span<const SpvId> operands);

    // Hash-interned type constructors (unbounded)
    SpvTypeId type_void();
    SpvTypeId type_bool();
    SpvTypeId type_int(uint32_t width, bool is_signed);
    SpvTypeId type_float(uint32_t width);
    SpvTypeId type_vector(SpvTypeId component_type, uint32_t count);
    SpvTypeId type_array(SpvTypeId elem_type, SpvId length_const_id);
    SpvTypeId type_runtime_array(SpvTypeId elem_type);
    SpvTypeId type_struct(std::span<const SpvTypeId> member_types, uint32_t distinct_tag = 0u);
    SpvTypeId type_pointer(spv::StorageClass storage_class, SpvTypeId pointee_type);
    SpvTypeId type_function(SpvTypeId return_type, std::span<const SpvTypeId> param_types = {});
    SpvTypeId type_image(SpvTypeId sampled_type,
                         spv::Dim dim,
                         uint32_t depth,
                         uint32_t arrayed,
                         uint32_t ms,
                         uint32_t sampled,
                         spv::ImageFormat image_format);
    SpvTypeId type_sampler();
    SpvTypeId type_sampled_image(SpvTypeId image_type);

    // Hash-interned constant constructors (unbounded; replaces MAX_DYN_CONSTS 64U)
    SpvId const_bool(bool value);
    SpvId const_u32(uint32_t value);
    SpvId spec_const_u32(uint32_t spec_id, uint32_t default_value);
    bool try_get_const_u32(SpvId id, uint32_t *out_value) const noexcept;
    bool is_known_align4_u32(SpvId id) const noexcept;
    SpvId const_i32(int32_t value);
    SpvId const_u64(uint64_t value);
    SpvId const_f32(float value);
    SpvId const_f32_bits(uint32_t bits);
    SpvId const_f16_bits(uint16_t bits);
    SpvId const_composite(SpvTypeId type_id, std::span<const SpvId> constituents);

    // Variable & decoration helpers
    SpvId emit_global_variable(SpvTypeId ptr_type, spv::StorageClass storage_class);
    SpvId emit_function_variable(SpvTypeId ptr_type);
    void decorate(SpvId target, spv::Decoration dec, std::span<const uint32_t> literals = {});
    void decorate_u32(SpvId target, spv::Decoration dec, uint32_t literal);
    void member_decorate_u32(SpvTypeId struct_type, uint32_t member, spv::Decoration dec, uint32_t literal);

    // Observability: OpString / OpName / OpLine (gated by V2S_DEBUG_SYMBOLS=1 or explicit setter)
    void set_debug_symbols(bool enabled) noexcept { debug_symbols_ = enabled; }
    bool debug_symbols_enabled() const noexcept { return debug_symbols_; }
    void set_debug_source_name(std::string_view name);
    void debug_name(SpvId id, std::string_view name);
    void debug_member_name(SpvTypeId struct_type, uint32_t member, std::string_view name);
    void debug_valhall_pc(uint32_t valhall_insn_index);
    uint32_t last_valhall_pc_bytes() const noexcept { return last_pc_bytes_; }

    /**
     * Assembles the complete SPIR-V binary into `out` in strict §2.4 section order.
     * Returns false if arena OOM or max_output_bytes limit was exceeded.
     */
    bool finalize(std::vector<uint32_t> &out) const;

    bool oom() const noexcept { return arena_.oom(); }
    uint32_t id_bound() const noexcept { return next_id_; }
    uint32_t interned_type_count() const noexcept { return type_intern_.size(); }
    uint32_t interned_const_count() const noexcept { return const_intern_.size(); }
    size_t arena_bytes_used() const noexcept { return arena_.bytes_used(); }

private:
    SpvId ensure_debug_file_id();
    void on_insn_emitted(SpvSection sec, uint32_t start, spv::Op op) noexcept;
    SpvTypeId get_id_type(SpvId id) const noexcept {
        return (id.valid() && id.raw() < id_type_.size()) ? SpvTypeId{id_type_[id.raw()]} : SpvTypeId{0u};
    }

    struct BitcastDef {
        SpvId src_id{0u};
        SpvTypeId src_type{0u};
    };

    SpvArena arena_;
    uint32_t spirv_version_ = spv::kVersion1_6;
    size_t max_output_bytes_ = kDefaultMaxSpirvBytes;
    uint32_t next_id_ = 1u;

    SpvWordStream sections_[static_cast<size_t>(SpvSection::Count)];
    SpvInternTable type_intern_;
    SpvInternTable const_intern_;
    std::unordered_map<uint32_t, uint32_t> const_u32_values_;
    std::unordered_map<uint32_t, SpvId> spec_const_u32_;
    std::unordered_map<uint32_t, uint32_t> const_32_bits_;
    void mark_align4_u32(uint32_t raw_id) noexcept {
        if (raw_id >= align4_u32_id_.size()) {
            align4_u32_id_.resize(static_cast<size_t>(raw_id) + 256u, 0u);
        }
        align4_u32_id_[raw_id] = 1u;
    }

    std::vector<uint8_t> is_type_id_;
    std::vector<uint32_t> id_type_;
    std::vector<uint8_t> align4_u32_id_;
    struct AccessChainKey {
        uint32_t result_type = 0u;
        uint32_t base = 0u;
        uint32_t count = 0u;
        uint32_t idx[4] = {0u, 0u, 0u, 0u};
        bool operator==(const AccessChainKey &o) const noexcept {
            if (result_type != o.result_type || base != o.base || count != o.count) return false;
            for (uint32_t i = 0u; i < count; ++i) {
                if (idx[i] != o.idx[i]) return false;
            }
            return true;
        }
    };
    struct AccessChainKeyHash {
        size_t operator()(const AccessChainKey &k) const noexcept {
            uint64_t h = (static_cast<uint64_t>(k.result_type) << 32u) ^ k.base ^ (static_cast<uint64_t>(k.count) << 48u);
            for (uint32_t i = 0u; i < k.count; ++i) {
                h ^= static_cast<uint64_t>(k.idx[i]) + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
            }
            return static_cast<size_t>(h);
        }
    };
    struct AluCseKey {
        uint32_t op = 0u;
        uint32_t result_type = 0u;
        uint32_t a = 0u;
        uint32_t b = 0u;
        uint32_t c = 0u;
        bool operator==(const AluCseKey &o) const noexcept {
            return op == o.op && result_type == o.result_type && a == o.a && b == o.b && c == o.c;
        }
    };
    struct AluCseKeyHash {
        size_t operator()(const AluCseKey &k) const noexcept {
            uint64_t h = (static_cast<uint64_t>(k.op) << 32u) ^ k.result_type;
            h ^= static_cast<uint64_t>(k.a) + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
            h ^= static_cast<uint64_t>(k.b) + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
            h ^= static_cast<uint64_t>(k.c) + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
            return static_cast<size_t>(h);
        }
    };
    void mark_trackable_local_var(uint32_t raw_id) noexcept {
        if (raw_id >= trackable_local_var_.size()) {
            trackable_local_var_.resize(static_cast<size_t>(raw_id) + 256u, 0u);
        }
        trackable_local_var_[raw_id] = 1u;
    }
    bool is_trackable_local_var(uint32_t raw_id) const noexcept {
        return raw_id < trackable_local_var_.size() && trackable_local_var_[raw_id] != 0u;
    }
    void clear_block_cse() noexcept {
        block_bitcast_cse_.clear();
        block_ac_cse_.clear();
        block_alu_cse_.clear();
        block_fneg_src_.clear();
        block_var_val_.clear();
    }

    std::vector<uint8_t> trackable_local_var_;
    std::unordered_map<uint32_t, SpvId> block_var_val_;
    std::unordered_map<uint32_t, BitcastDef> bitcast_def_;
    std::unordered_map<uint64_t, SpvId> block_bitcast_cse_;
    std::unordered_map<AccessChainKey, SpvId, AccessChainKeyHash> block_ac_cse_;
    std::unordered_map<AluCseKey, SpvId, AluCseKeyHash> block_alu_cse_;
    std::unordered_map<uint32_t, SpvId> block_fneg_src_;
    SpvTypeId cached_t_u32_{0u};
    SpvTypeId cached_t_i32_{0u};
    SpvTypeId cached_t_f32_{0u};

    std::vector<spv::Capability> capabilities_;
    std::vector<std::string> extensions_;
    SpvId glsl_ext_id_{0u};

    bool debug_symbols_ = false;
    std::string debug_source_name_ = "valhall_shader.vh";
    SpvId debug_file_id_{0u};
    uint32_t last_pc_bytes_ = 0u;
};

}  // namespace v2s
