#include "ir/spv_module.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace v2s {

namespace {

enum class TypeInternTag : uint32_t {
    Void = 1,
    Bool = 2,
    Int = 3,
    Float = 4,
    Vector = 5,
    Array = 6,
    RuntimeArray = 7,
    Struct = 8,
    Pointer = 9,
    Function = 10,
    Image = 11,
    Sampler = 12,
    SampledImage = 13,
};

enum class ConstInternTag : uint32_t {
    Bool = 1,
    U32 = 2,
    I32 = 3,
    U64 = 4,
    F32 = 5,
    F16 = 6,
    Composite = 7,
};

bool env_debug_symbols_default() noexcept {
    const char *v = std::getenv("V2S_DEBUG_SYMBOLS");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

}  // namespace

SpvArena::SpvArena(size_t max_bytes) noexcept : max_bytes_(max_bytes) {}

SpvArena::~SpvArena() {
    Slab *cur = head_;
    while (cur != nullptr) {
        Slab *next = cur->next;
        std::free(cur);
        cur = next;
    }
    head_ = nullptr;
}

void *SpvArena::alloc(size_t bytes, size_t align) noexcept {
    if (oom_ || bytes == 0u) return nullptr;
    if (align < 8u) align = 8u;

    auto align_up = [align](size_t v) -> size_t {
        return (v + (align - 1u)) & ~(align - 1u);
    };

    if (head_ != nullptr) {
        const size_t aligned = align_up(head_->used);
        if (aligned <= head_->cap && bytes <= head_->cap - aligned) {
            void *ptr = head_->data + aligned;
            head_->used = aligned + bytes;
            total_used_ += bytes;
            return ptr;
        }
    }

    size_t slab_cap = head_ ? (head_->cap * 2u) : (64u * 1024u);
    if (slab_cap < bytes + align) {
        slab_cap = align_up(bytes + align);
    }
    if (total_allocated_ >= max_bytes_) {
        oom_ = true;
        return nullptr;
    }
    const size_t remaining = max_bytes_ - total_allocated_;
    if (slab_cap > remaining) {
        if (bytes + align > remaining) {
            oom_ = true;
            return nullptr;
        }
        slab_cap = remaining;
    }

    auto *slab = static_cast<Slab *>(std::malloc(sizeof(Slab) + slab_cap));
    if (!slab) {
        oom_ = true;
        return nullptr;
    }
    slab->next = head_;
    slab->cap = slab_cap;
    slab->used = 0u;
    head_ = slab;
    total_allocated_ += slab_cap;

    const size_t aligned = align_up(slab->used);
    void *ptr = slab->data + aligned;
    slab->used = aligned + bytes;
    total_used_ += bytes;
    return ptr;
}

bool SpvWordStream::grow(uint32_t min_cap) noexcept {
    uint32_t new_cap = cap_ ? (cap_ * 2u) : 64u;
    while (new_cap < min_cap) {
        if (new_cap > (1u << 28)) return false;
        new_cap *= 2u;
    }
    uint32_t *next = arena_->alloc_array<uint32_t>(new_cap);
    if (!next) return false;
    if (len_ > 0u) {
        std::memcpy(next, data_, len_ * sizeof(uint32_t));
    }
    data_ = next;
    cap_ = new_cap;
    return true;
}

void SpvWordStream::push(uint32_t word) noexcept {
    if (len_ >= cap_) {
        if (!grow(len_ + 1u)) return;
    }
    data_[len_++] = word;
}

void SpvWordStream::push_string(std::string_view s) noexcept {
    const size_t nbytes = s.size() + 1u;
    const size_t nwords = (nbytes + 3u) / 4u;
    for (size_t w = 0u; w < nwords; ++w) {
        uint32_t word = 0u;
        for (size_t b = 0u; b < 4u; ++b) {
            const size_t idx = w * 4u + b;
            const uint8_t ch = (idx < s.size()) ? static_cast<uint8_t>(s[idx]) : 0u;
            word |= static_cast<uint32_t>(ch) << (b * 8u);
        }
        push(word);
    }
}

uint32_t SpvWordStream::begin_insn() noexcept {
    const uint32_t start = len_;
    push(0u);
    return start;
}

void SpvWordStream::end_insn(uint32_t start_offset, spv::Op op) noexcept {
    if (arena_->oom() || start_offset >= len_) return;
    const uint32_t wc = len_ - start_offset;
    data_[start_offset] = (wc << 16u) | static_cast<uint32_t>(op);
}

uint32_t SpvInternTable::hash_words(const uint32_t *key, uint32_t key_len) noexcept {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0u; i < key_len; ++i) {
        h ^= key[i];
        h *= 16777619u;
    }
    return h ? h : 1u;
}

uint32_t SpvInternTable::find(const uint32_t *key, uint32_t key_len) const noexcept {
    if (cap_ == 0u || count_ == 0u) return 0u;
    const uint32_t h = hash_words(key, key_len);
    const uint32_t mask = cap_ - 1u;
    uint32_t slot = h & mask;
    for (;;) {
        const Entry &e = entries_[slot];
        if (e.id == 0u) return 0u;
        if (e.hash == h && e.key_len == key_len &&
            std::memcmp(e.key, key, key_len * sizeof(uint32_t)) == 0) {
            return e.id;
        }
        slot = (slot + 1u) & mask;
    }
}

bool SpvInternTable::rehash(uint32_t new_cap) noexcept {
    Entry *next = arena_->alloc_array<Entry>(new_cap);
    if (!next) return false;
    std::memset(next, 0, new_cap * sizeof(Entry));
    const uint32_t mask = new_cap - 1u;
    for (uint32_t i = 0u; i < cap_; ++i) {
        if (entries_[i].id == 0u) continue;
        uint32_t slot = entries_[i].hash & mask;
        while (next[slot].id != 0u) {
            slot = (slot + 1u) & mask;
        }
        next[slot] = entries_[i];
    }
    entries_ = next;
    cap_ = new_cap;
    return true;
}

bool SpvInternTable::insert(const uint32_t *key, uint32_t key_len, uint32_t id) noexcept {
    if (cap_ == 0u) {
        if (!rehash(128u)) return false;
    } else if ((count_ + 1u) * 10u >= cap_ * 7u) {
        if (!rehash(cap_ * 2u)) return false;
    }
    uint32_t *stored_key = arena_->alloc_array<uint32_t>(key_len);
    if (!stored_key) return false;
    std::memcpy(stored_key, key, key_len * sizeof(uint32_t));

    const uint32_t h = hash_words(key, key_len);
    const uint32_t mask = cap_ - 1u;
    uint32_t slot = h & mask;
    while (entries_[slot].id != 0u) {
        slot = (slot + 1u) & mask;
    }
    entries_[slot] = Entry{stored_key, key_len, h, id};
    ++count_;
    return true;
}

SpvModule::SpvModule(uint32_t spirv_version,
                     size_t max_arena_bytes,
                     size_t max_output_bytes)
    : arena_(max_arena_bytes),
      spirv_version_(spirv_version),
      max_output_bytes_(max_output_bytes),
      sections_{
          SpvWordStream(arena_), SpvWordStream(arena_), SpvWordStream(arena_),
          SpvWordStream(arena_), SpvWordStream(arena_), SpvWordStream(arena_),
          SpvWordStream(arena_), SpvWordStream(arena_), SpvWordStream(arena_),
          SpvWordStream(arena_), SpvWordStream(arena_),
      },
      type_intern_(arena_),
      const_intern_(arena_),
      debug_symbols_(env_debug_symbols_default()) {}

void SpvModule::require_capability(spv::Capability cap) {
    if (std::find(capabilities_.begin(), capabilities_.end(), cap) != capabilities_.end()) {
        return;
    }
    capabilities_.push_back(cap);
    const auto closure = spv::capability_closure(cap);
    if (closure.extension != nullptr) {
        require_extension(closure.extension);
    }
    for (uint8_t i = 0u; i < closure.implied_count; ++i) {
        require_capability(closure.implied[i]);
    }
}

void SpvModule::require_op_caps(spv::Op op) {
    const auto req = spv::op_requirements(op);
    if (req.has_cap) {
        require_capability(req.cap);
    }
    if (req.extension != nullptr) {
        require_extension(req.extension);
    }
}

void SpvModule::require_extension(std::string_view ext) {
    if (ext.empty()) return;
    for (const auto &existing : extensions_) {
        if (existing == ext) return;
    }
    extensions_.emplace_back(ext);
}

SpvId SpvModule::import_glsl_std_450() {
    if (glsl_ext_id_.valid()) return glsl_ext_id_;
    glsl_ext_id_ = emit_ext_inst_import("GLSL.std.450");
    return glsl_ext_id_;
}

SpvId SpvModule::emit_glsl_ext(SpvTypeId result_type,
                               spv::GLSLstd450 op,
                               std::span<const SpvId> operands) {
    const SpvId set_id = import_glsl_std_450();
    return emit_ext_inst(result_type, set_id, static_cast<uint32_t>(op), operands);
}

SpvTypeId SpvModule::type_void() {
    const uint32_t key[1] = {static_cast<uint32_t>(TypeInternTag::Void)};
    if (const uint32_t found = type_intern_.find(key, 1u)) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_void();
    type_intern_.insert(key, 1u, id.raw());
    return id;
}

SpvTypeId SpvModule::type_bool() {
    const uint32_t key[1] = {static_cast<uint32_t>(TypeInternTag::Bool)};
    if (const uint32_t found = type_intern_.find(key, 1u)) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_bool();
    type_intern_.insert(key, 1u, id.raw());
    return id;
}

SpvTypeId SpvModule::type_int(uint32_t width, bool is_signed) {
    if (width == 64u) require_capability(spv::Capability::Int64);
    if (width == 16u) require_capability(spv::Capability::Int16);
    if (width == 8u) require_capability(spv::Capability::Int8);
    const uint32_t key[3] = {
        static_cast<uint32_t>(TypeInternTag::Int),
        width,
        is_signed ? 1u : 0u,
    };
    if (const uint32_t found = type_intern_.find(key, 3u)) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_int(width, is_signed ? 1u : 0u);
    type_intern_.insert(key, 3u, id.raw());
    if (width == 32u) {
        if (is_signed) cached_t_i32_ = id;
        else cached_t_u32_ = id;
    }
    return id;
}

SpvTypeId SpvModule::type_float(uint32_t width) {
    if (width == 16u) require_capability(spv::Capability::Float16);
    if (width == 64u) require_capability(spv::Capability::Float64);
    const uint32_t key[2] = {static_cast<uint32_t>(TypeInternTag::Float), width};
    if (const uint32_t found = type_intern_.find(key, 2u)) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_float(width);
    type_intern_.insert(key, 2u, id.raw());
    if (width == 32u) cached_t_f32_ = id;
    return id;
}

SpvTypeId SpvModule::type_vector(SpvTypeId component_type, uint32_t count) {
    const uint32_t key[3] = {
        static_cast<uint32_t>(TypeInternTag::Vector),
        component_type.raw(),
        count,
    };
    if (const uint32_t found = type_intern_.find(key, 3u)) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_vector(component_type.as_id(), count);
    type_intern_.insert(key, 3u, id.raw());
    return id;
}

SpvTypeId SpvModule::type_array(SpvTypeId elem_type, SpvId length_const_id) {
    const uint32_t key[3] = {
        static_cast<uint32_t>(TypeInternTag::Array),
        elem_type.raw(),
        length_const_id.raw(),
    };
    if (const uint32_t found = type_intern_.find(key, 3u)) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_array(elem_type.as_id(), length_const_id);
    type_intern_.insert(key, 3u, id.raw());
    return id;
}

SpvTypeId SpvModule::type_runtime_array(SpvTypeId elem_type) {
    const uint32_t key[2] = {
        static_cast<uint32_t>(TypeInternTag::RuntimeArray),
        elem_type.raw(),
    };
    if (const uint32_t found = type_intern_.find(key, 2u)) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_runtime_array(elem_type.as_id());
    type_intern_.insert(key, 2u, id.raw());
    return id;
}

SpvTypeId SpvModule::type_struct(std::span<const SpvTypeId> member_types, uint32_t distinct_tag) {
    std::vector<uint32_t> key;
    key.reserve(member_types.size() + 2u);
    key.push_back(static_cast<uint32_t>(TypeInternTag::Struct));
    key.push_back(distinct_tag);
    std::vector<SpvId> member_ids;
    member_ids.reserve(member_types.size());
    for (SpvTypeId mt : member_types) {
        key.push_back(mt.raw());
        member_ids.push_back(mt.as_id());
    }
    if (const uint32_t found = type_intern_.find(key.data(), static_cast<uint32_t>(key.size()))) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_struct(member_ids);
    type_intern_.insert(key.data(), static_cast<uint32_t>(key.size()), id.raw());
    return id;
}

SpvTypeId SpvModule::type_pointer(spv::StorageClass storage_class, SpvTypeId pointee_type) {
    const uint32_t key[3] = {
        static_cast<uint32_t>(TypeInternTag::Pointer),
        static_cast<uint32_t>(storage_class),
        pointee_type.raw(),
    };
    if (const uint32_t found = type_intern_.find(key, 3u)) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_pointer(storage_class, pointee_type.as_id());
    type_intern_.insert(key, 3u, id.raw());
    return id;
}

SpvTypeId SpvModule::type_function(SpvTypeId return_type, std::span<const SpvTypeId> param_types) {
    std::vector<uint32_t> key;
    key.reserve(param_types.size() + 2u);
    key.push_back(static_cast<uint32_t>(TypeInternTag::Function));
    key.push_back(return_type.raw());
    std::vector<SpvId> param_ids;
    param_ids.reserve(param_types.size());
    for (SpvTypeId pt : param_types) {
        key.push_back(pt.raw());
        param_ids.push_back(pt.as_id());
    }
    if (const uint32_t found = type_intern_.find(key.data(), static_cast<uint32_t>(key.size()))) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_function(return_type.as_id(), param_ids);
    type_intern_.insert(key.data(), static_cast<uint32_t>(key.size()), id.raw());
    return id;
}

SpvTypeId SpvModule::type_image(SpvTypeId sampled_type,
                                spv::Dim dim,
                                uint32_t depth,
                                uint32_t arrayed,
                                uint32_t ms,
                                uint32_t sampled,
                                spv::ImageFormat image_format) {
    if (dim == spv::Dim::Dim1D) {
        require_capability(sampled == 2u ? spv::Capability::Image1D : spv::Capability::Sampled1D);
    } else if (dim == spv::Dim::Cube && arrayed != 0u) {
        require_capability(sampled == 2u ? spv::Capability::ImageCubeArray : spv::Capability::SampledCubeArray);
    }
    const uint32_t key[8] = {
        static_cast<uint32_t>(TypeInternTag::Image),
        sampled_type.raw(),
        static_cast<uint32_t>(dim),
        depth,
        arrayed,
        ms,
        sampled,
        static_cast<uint32_t>(image_format),
    };
    if (const uint32_t found = type_intern_.find(key, 8u)) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_image(sampled_type.as_id(), dim, depth, arrayed, ms, sampled, image_format);
    type_intern_.insert(key, 8u, id.raw());
    return id;
}

SpvTypeId SpvModule::type_sampler() {
    const uint32_t key[1] = {static_cast<uint32_t>(TypeInternTag::Sampler)};
    if (const uint32_t found = type_intern_.find(key, 1u)) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_sampler();
    type_intern_.insert(key, 1u, id.raw());
    return id;
}

SpvTypeId SpvModule::type_sampled_image(SpvTypeId image_type) {
    const uint32_t key[2] = {
        static_cast<uint32_t>(TypeInternTag::SampledImage),
        image_type.raw(),
    };
    if (const uint32_t found = type_intern_.find(key, 2u)) {
        return SpvTypeId{found};
    }
    const SpvTypeId id = emit_type_sampled_image(image_type.as_id());
    type_intern_.insert(key, 2u, id.raw());
    return id;
}

SpvId SpvModule::const_bool(bool value) {
    const SpvTypeId bty = type_bool();
    const uint32_t key[2] = {static_cast<uint32_t>(ConstInternTag::Bool), value ? 1u : 0u};
    if (const uint32_t found = const_intern_.find(key, 2u)) {
        return SpvId{found};
    }
    const SpvId id = value ? emit_constant_true(bty) : emit_constant_false(bty);
    const_intern_.insert(key, 2u, id.raw());
    return id;
}

SpvId SpvModule::const_u32(uint32_t value) {
    const SpvTypeId uty = type_int(32u, false);
    const uint32_t key[3] = {static_cast<uint32_t>(ConstInternTag::U32), uty.raw(), value};
    if (const uint32_t found = const_intern_.find(key, 3u)) {
        return SpvId{found};
    }
    const SpvId id = emit_constant(uty, value);
    const_intern_.insert(key, 3u, id.raw());
    const_u32_values_[id.raw()] = value;
    const_32_bits_[id.raw()] = value;
    if ((value & 3u) == 0u) {
        mark_align4_u32(id.raw());
    }
    return id;
}

SpvId SpvModule::spec_const_u32(uint32_t spec_id, uint32_t default_value) {
    auto it = spec_const_u32_.find(spec_id);
    if (it != spec_const_u32_.end()) {
        return it->second;
    }
    const SpvTypeId uty = type_int(32u, false);
    const SpvId id = emit_spec_constant(uty, default_value);
    decorate_u32(id, spv::Decoration::SpecId, spec_id);
    spec_const_u32_[spec_id] = id;
    return id;
}

bool SpvModule::try_get_const_u32(SpvId id, uint32_t *out_value) const noexcept {
    if (!id.valid()) return false;
    auto it = const_u32_values_.find(id.raw());
    if (it == const_u32_values_.end()) return false;
    if (out_value) *out_value = it->second;
    return true;
}

bool SpvModule::is_known_align4_u32(SpvId id) const noexcept {
    return id.valid() && id.raw() < align4_u32_id_.size() && align4_u32_id_[id.raw()] != 0u;
}

SpvId SpvModule::const_i32(int32_t value) {
    const SpvTypeId ity = type_int(32u, true);
    const uint32_t raw_bits = static_cast<uint32_t>(value);
    const uint32_t key[3] = {static_cast<uint32_t>(ConstInternTag::I32), ity.raw(), raw_bits};
    if (const uint32_t found = const_intern_.find(key, 3u)) {
        return SpvId{found};
    }
    const SpvId id = emit_constant(ity, raw_bits);
    const_intern_.insert(key, 3u, id.raw());
    const_32_bits_[id.raw()] = raw_bits;
    return id;
}

SpvId SpvModule::const_u64(uint64_t value) {
    const SpvTypeId u64ty = type_int(64u, false);
    const uint32_t lo = static_cast<uint32_t>(value & 0xFFFFFFFFu);
    const uint32_t hi = static_cast<uint32_t>(value >> 32u);
    const uint32_t key[4] = {static_cast<uint32_t>(ConstInternTag::U64), u64ty.raw(), lo, hi};
    if (const uint32_t found = const_intern_.find(key, 4u)) {
        return SpvId{found};
    }
    const uint32_t hi_arr[1] = {hi};
    const SpvId id = emit_constant(u64ty, lo, hi_arr);
    const_intern_.insert(key, 4u, id.raw());
    return id;
}

SpvId SpvModule::const_f32_bits(uint32_t bits) {
    const SpvTypeId fty = type_float(32u);
    const uint32_t key[3] = {static_cast<uint32_t>(ConstInternTag::F32), fty.raw(), bits};
    if (const uint32_t found = const_intern_.find(key, 3u)) {
        return SpvId{found};
    }
    const SpvId id = emit_constant(fty, bits);
    const_intern_.insert(key, 3u, id.raw());
    const_32_bits_[id.raw()] = bits;
    return id;
}

SpvId SpvModule::const_f32(float value) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    return const_f32_bits(bits);
}

SpvId SpvModule::const_f16_bits(uint16_t bits) {
    const SpvTypeId hty = type_float(16u);
    const uint32_t raw_bits = static_cast<uint32_t>(bits);
    const uint32_t key[3] = {static_cast<uint32_t>(ConstInternTag::F16), hty.raw(), raw_bits};
    if (const uint32_t found = const_intern_.find(key, 3u)) {
        return SpvId{found};
    }
    const SpvId id = emit_constant(hty, raw_bits);
    const_intern_.insert(key, 3u, id.raw());
    return id;
}

SpvId SpvModule::const_composite(SpvTypeId type_id, std::span<const SpvId> constituents) {
    std::vector<uint32_t> key;
    key.reserve(constituents.size() + 2u);
    key.push_back(static_cast<uint32_t>(ConstInternTag::Composite));
    key.push_back(type_id.raw());
    for (SpvId c : constituents) {
        key.push_back(c.raw());
    }
    if (const uint32_t found = const_intern_.find(key.data(), static_cast<uint32_t>(key.size()))) {
        return SpvId{found};
    }
    const SpvId id = emit_constant_composite(type_id, constituents);
    const_intern_.insert(key.data(), static_cast<uint32_t>(key.size()), id.raw());
    return id;
}

SpvId SpvModule::emit_global_variable(SpvTypeId ptr_type, spv::StorageClass storage_class) {
    const SpvId id = alloc_id();
    const uint32_t start = begin_insn(SpvSection::TypesConstsGlobals);
    push_word(SpvSection::TypesConstsGlobals, ptr_type.raw());
    push_word(SpvSection::TypesConstsGlobals, id.raw());
    push_word(SpvSection::TypesConstsGlobals, static_cast<uint32_t>(storage_class));
    end_insn(SpvSection::TypesConstsGlobals, start, spv::Op::OpVariable);
    return id;
}

SpvId SpvModule::emit_function_variable(SpvTypeId ptr_type) {
    return emit_variable(ptr_type, spv::StorageClass::Function);
}

void SpvModule::decorate(SpvId target, spv::Decoration dec, std::span<const uint32_t> literals) {
    emit_decorate(target, dec, literals);
}

void SpvModule::decorate_u32(SpvId target, spv::Decoration dec, uint32_t literal) {
    const uint32_t arr[1] = {literal};
    emit_decorate(target, dec, arr);
}

void SpvModule::member_decorate_u32(SpvTypeId struct_type, uint32_t member, spv::Decoration dec, uint32_t literal) {
    const uint32_t arr[1] = {literal};
    emit_member_decorate(struct_type.as_id(), member, dec, arr);
}

void SpvModule::set_debug_source_name(std::string_view name) {
    if (!name.empty()) {
        debug_source_name_ = std::string(name);
    }
}

SpvId SpvModule::ensure_debug_file_id() {
    if (debug_file_id_.valid()) return debug_file_id_;
    debug_file_id_ = emit_string(debug_source_name_);
    return debug_file_id_;
}

void SpvModule::debug_name(SpvId id, std::string_view name) {
    if (!debug_symbols_ || !id.valid() || name.empty()) return;
    emit_name(id, name);
}

void SpvModule::debug_member_name(SpvTypeId struct_type, uint32_t member, std::string_view name) {
    if (!debug_symbols_ || !struct_type.valid() || name.empty()) return;
    emit_member_name(struct_type.as_id(), member, name);
}

void SpvModule::debug_valhall_pc(uint32_t valhall_insn_index) {
    last_pc_bytes_ = valhall_insn_index * 8u;
    if (!debug_symbols_) return;
    const SpvId file_id = ensure_debug_file_id();
    emit_line(file_id, last_pc_bytes_, 0u);
}

void SpvModule::on_insn_emitted(SpvSection sec, uint32_t start, spv::Op op) noexcept {
    if (op == spv::Op::OpFunction || op == spv::Op::OpFunctionEnd) {
        clear_block_cse();
        return;
    }
    if (sec != SpvSection::Functions && sec != SpvSection::TypesConstsGlobals) return;
    if (op == spv::Op::OpStore || op == spv::Op::OpBranch || op == spv::Op::OpBranchConditional ||
        op == spv::Op::OpSwitch || op == spv::Op::OpReturn || op == spv::Op::OpReturnValue ||
        op == spv::Op::OpSelectionMerge || op == spv::Op::OpLoopMerge || op == spv::Op::OpLabel ||
        op == spv::Op::OpKill || op == spv::Op::OpDemoteToHelperInvocation ||
        op == spv::Op::OpControlBarrier || op == spv::Op::OpMemoryBarrier ||
        op == spv::Op::OpImageWrite || op == spv::Op::OpCopyMemory ||
        op == spv::Op::OpLine || op == spv::Op::OpNoLine) {
        return;
    }
    const auto &stream = sections_[static_cast<uint8_t>(sec)];
    const uint32_t wc = stream.size() - start;
    if (wc < 3u) return;
    const uint32_t w1 = stream.data()[start + 1u];
    const uint32_t w2 = stream.data()[start + 2u];
    if (w1 < is_type_id_.size() && is_type_id_[w1] != 0u &&
        w2 < next_id_ && (w2 >= is_type_id_.size() || is_type_id_[w2] == 0u)) {
        if (w2 >= id_type_.size()) id_type_.resize(static_cast<size_t>(w2) + 256u, 0u);
        id_type_[w2] = w1;
        if (cached_t_u32_.valid() && w1 == cached_t_u32_.raw()) {
            if (op == spv::Op::OpShiftLeftLogical && wc == 5u) {
                uint32_t sh = 0u;
                if (try_get_const_u32(SpvId{stream.data()[start + 4u]}, &sh) && sh >= 2u) {
                    mark_align4_u32(w2);
                }
            } else if ((op == spv::Op::OpIMul || op == spv::Op::OpBitwiseAnd) && wc == 5u) {
                if (is_known_align4_u32(SpvId{stream.data()[start + 3u]}) ||
                    is_known_align4_u32(SpvId{stream.data()[start + 4u]})) {
                    mark_align4_u32(w2);
                }
            } else if ((op == spv::Op::OpIAdd || op == spv::Op::OpISub || op == spv::Op::OpBitwiseOr) && wc == 5u) {
                if (is_known_align4_u32(SpvId{stream.data()[start + 3u]}) &&
                    is_known_align4_u32(SpvId{stream.data()[start + 4u]})) {
                    mark_align4_u32(w2);
                }
            } else if (op == spv::Op::OpSelect && wc == 6u) {
                if (is_known_align4_u32(SpvId{stream.data()[start + 4u]}) &&
                    is_known_align4_u32(SpvId{stream.data()[start + 5u]})) {
                    mark_align4_u32(w2);
                }
            }
        }
    }
}

SpvId SpvModule::emit_bitcast(SpvTypeId result_type, SpvId operand) {
    if (!operand.valid() || !result_type.valid()) {
        return SpvBuilderMixin<SpvModule>::emit_bitcast(result_type, operand);
    }

    // 1. Identity bitcast elimination.
    const SpvTypeId op_ty = get_id_type(operand);
    if (op_ty.valid() && op_ty == result_type) {
        return operand;
    }

    // 2. Round-trip and chained bitcast collapse (SSA-dominance-safe: src dominates operand).
    if (auto it = bitcast_def_.find(operand.raw()); it != bitcast_def_.end()) {
        const SpvId src = it->second.src_id;
        const SpvTypeId src_ty = it->second.src_type;
        if (src.valid() && src_ty.valid()) {
            if (src_ty == result_type) {
                return src;
            }
            operand = src;
        }
    }

    // 3. 32-bit constant folding (u32 <-> i32 <-> f32).
    if (auto cit = const_32_bits_.find(operand.raw()); cit != const_32_bits_.end()) {
        const uint32_t bits = cit->second;
        if (cached_t_u32_.valid() && result_type == cached_t_u32_) return const_u32(bits);
        if (cached_t_i32_.valid() && result_type == cached_t_i32_) return const_i32(static_cast<int32_t>(bits));
        if (cached_t_f32_.valid() && result_type == cached_t_f32_) return const_f32_bits(bits);
    }

    // 4. Per-basic-block bitcast CSE.
    const uint64_t cse_key = (static_cast<uint64_t>(operand.raw()) << 32u) |
                             static_cast<uint64_t>(result_type.raw());
    if (auto cse_it = block_bitcast_cse_.find(cse_key); cse_it != block_bitcast_cse_.end()) {
        return cse_it->second;
    }

    const SpvTypeId src_ty = get_id_type(operand);
    const SpvId res = SpvBuilderMixin<SpvModule>::emit_bitcast(result_type, operand);
    bitcast_def_[res.raw()] = BitcastDef{operand, src_ty};
    block_bitcast_cse_[cse_key] = res;
    return res;
}

SpvId SpvModule::try_unwrap_bitcast_src(SpvId id, SpvTypeId expected_src_type) const noexcept {
    if (!id.valid() || !expected_src_type.valid()) return SpvId{0u};
    auto it = bitcast_def_.find(id.raw());
    if (it != bitcast_def_.end() && it->second.src_id.valid() && it->second.src_type == expected_src_type) {
        return it->second.src_id;
    }
    return SpvId{0u};
}

SpvId SpvModule::emit_access_chain(SpvTypeId result_type, SpvId base, std::span<const SpvId> indexes) {
    if (result_type.valid() && base.valid() && indexes.size() <= 4u) {
        AccessChainKey key{};
        key.result_type = result_type.raw();
        key.base = base.raw();
        key.count = static_cast<uint32_t>(indexes.size());
        for (uint32_t i = 0u; i < key.count; ++i) key.idx[i] = indexes[i].raw();
        if (auto it = block_ac_cse_.find(key); it != block_ac_cse_.end()) {
            return it->second;
        }
        const SpvId res = SpvBuilderMixin<SpvModule>::emit_access_chain(result_type, base, indexes);
        block_ac_cse_[key] = res;
        return res;
    }
    return SpvBuilderMixin<SpvModule>::emit_access_chain(result_type, base, indexes);
}

SpvId SpvModule::emit_composite_extract(SpvTypeId result_type, SpvId composite, std::span<const uint32_t> indexes) {
    if (result_type.valid() && composite.valid() && indexes.size() == 1u) {
        const AluCseKey key{static_cast<uint32_t>(spv::Op::OpCompositeExtract),
                            result_type.raw(), composite.raw(), indexes[0], 0u};
        if (auto it = block_alu_cse_.find(key); it != block_alu_cse_.end()) {
            return it->second;
        }
        const SpvId res = SpvBuilderMixin<SpvModule>::emit_composite_extract(result_type, composite, indexes);
        block_alu_cse_[key] = res;
        return res;
    }
    return SpvBuilderMixin<SpvModule>::emit_composite_extract(result_type, composite, indexes);
}

SpvId SpvModule::emit_bit_field_u_extract(SpvTypeId result_type, SpvId base, SpvId offset, SpvId count) {
    if (cached_t_u32_.valid() && result_type == cached_t_u32_) {
        uint32_t vb = 0u, vo = 0u, vc = 0u;
        if (try_get_const_u32(base, &vb) && try_get_const_u32(offset, &vo) && try_get_const_u32(count, &vc)) {
            uint32_t out = 0u;
            if (vc == 0u || vo >= 32u) {
                out = 0u;
            } else if (vc >= 32u || vo + vc >= 32u) {
                out = vb >> vo;
            } else {
                out = (vb >> vo) & ((1u << vc) - 1u);
            }
            return const_u32(out);
        }
    }
    const AluCseKey key{static_cast<uint32_t>(spv::Op::OpBitFieldUExtract),
                        result_type.raw(), base.raw(), offset.raw(), count.raw()};
    if (auto it = block_alu_cse_.find(key); it != block_alu_cse_.end()) return it->second;
    const SpvId res = SpvBuilderMixin<SpvModule>::emit_bit_field_u_extract(result_type, base, offset, count);
    block_alu_cse_[key] = res;
    return res;
}

SpvId SpvModule::emit_shift_right_logical(SpvTypeId result_type, SpvId base, SpvId shift) {
    if (cached_t_u32_.valid() && result_type == cached_t_u32_) {
        uint32_t vb = 0u, vs = 0u;
        const bool hb = try_get_const_u32(base, &vb);
        const bool hs = try_get_const_u32(shift, &vs);
        if (hb && hs && vs < 32u) return const_u32(vb >> vs);
        if (hs && vs == 0u) return base;
        if (hb && vb == 0u) return const_u32(0u);
    }
    const AluCseKey key{static_cast<uint32_t>(spv::Op::OpShiftRightLogical),
                        result_type.raw(), base.raw(), shift.raw(), 0u};
    if (auto it = block_alu_cse_.find(key); it != block_alu_cse_.end()) return it->second;
    const SpvId res = SpvBuilderMixin<SpvModule>::emit_shift_right_logical(result_type, base, shift);
    block_alu_cse_[key] = res;
    return res;
}

SpvId SpvModule::emit_shift_left_logical(SpvTypeId result_type, SpvId base, SpvId shift) {
    if (cached_t_u32_.valid() && result_type == cached_t_u32_) {
        uint32_t vb = 0u, vs = 0u;
        const bool hb = try_get_const_u32(base, &vb);
        const bool hs = try_get_const_u32(shift, &vs);
        if (hb && hs && vs < 32u) return const_u32(vb << vs);
        if (hs && vs == 0u) return base;
        if (hb && vb == 0u) return const_u32(0u);
    }
    const AluCseKey key{static_cast<uint32_t>(spv::Op::OpShiftLeftLogical),
                        result_type.raw(), base.raw(), shift.raw(), 0u};
    if (auto it = block_alu_cse_.find(key); it != block_alu_cse_.end()) return it->second;
    const SpvId res = SpvBuilderMixin<SpvModule>::emit_shift_left_logical(result_type, base, shift);
    block_alu_cse_[key] = res;
    return res;
}

SpvId SpvModule::emit_bitwise_and(SpvTypeId result_type, SpvId operand_1, SpvId operand_2) {
    if (cached_t_u32_.valid() && result_type == cached_t_u32_) {
        uint32_t v1 = 0u, v2 = 0u;
        const bool h1 = try_get_const_u32(operand_1, &v1);
        const bool h2 = try_get_const_u32(operand_2, &v2);
        if (h1 && h2) return const_u32(v1 & v2);
        if ((h1 && v1 == 0u) || (h2 && v2 == 0u)) return const_u32(0u);
        if (h1 && v1 == 0xFFFFFFFFu) return operand_2;
        if (h2 && v2 == 0xFFFFFFFFu) return operand_1;
        if (operand_1 == operand_2) return operand_1;
    }
    const uint32_t lo = std::min(operand_1.raw(), operand_2.raw());
    const uint32_t hi = std::max(operand_1.raw(), operand_2.raw());
    const AluCseKey key{static_cast<uint32_t>(spv::Op::OpBitwiseAnd), result_type.raw(), lo, hi, 0u};
    if (auto it = block_alu_cse_.find(key); it != block_alu_cse_.end()) return it->second;
    const SpvId res = SpvBuilderMixin<SpvModule>::emit_bitwise_and(result_type, operand_1, operand_2);
    block_alu_cse_[key] = res;
    return res;
}

SpvId SpvModule::emit_bitwise_or(SpvTypeId result_type, SpvId operand_1, SpvId operand_2) {
    if (cached_t_u32_.valid() && result_type == cached_t_u32_) {
        uint32_t v1 = 0u, v2 = 0u;
        const bool h1 = try_get_const_u32(operand_1, &v1);
        const bool h2 = try_get_const_u32(operand_2, &v2);
        if (h1 && h2) return const_u32(v1 | v2);
        if (h1 && v1 == 0u) return operand_2;
        if (h2 && v2 == 0u) return operand_1;
        if (operand_1 == operand_2) return operand_1;
    }
    const uint32_t lo = std::min(operand_1.raw(), operand_2.raw());
    const uint32_t hi = std::max(operand_1.raw(), operand_2.raw());
    const AluCseKey key{static_cast<uint32_t>(spv::Op::OpBitwiseOr), result_type.raw(), lo, hi, 0u};
    if (auto it = block_alu_cse_.find(key); it != block_alu_cse_.end()) return it->second;
    const SpvId res = SpvBuilderMixin<SpvModule>::emit_bitwise_or(result_type, operand_1, operand_2);
    block_alu_cse_[key] = res;
    return res;
}

SpvId SpvModule::emit_bitwise_xor(SpvTypeId result_type, SpvId operand_1, SpvId operand_2) {
    if (cached_t_u32_.valid() && result_type == cached_t_u32_) {
        uint32_t v1 = 0u, v2 = 0u;
        const bool h1 = try_get_const_u32(operand_1, &v1);
        const bool h2 = try_get_const_u32(operand_2, &v2);
        if (h1 && h2) return const_u32(v1 ^ v2);
        if (h1 && v1 == 0u) return operand_2;
        if (h2 && v2 == 0u) return operand_1;
        if (operand_1 == operand_2) return const_u32(0u);
    }
    const uint32_t lo = std::min(operand_1.raw(), operand_2.raw());
    const uint32_t hi = std::max(operand_1.raw(), operand_2.raw());
    const AluCseKey key{static_cast<uint32_t>(spv::Op::OpBitwiseXor), result_type.raw(), lo, hi, 0u};
    if (auto it = block_alu_cse_.find(key); it != block_alu_cse_.end()) return it->second;
    const SpvId res = SpvBuilderMixin<SpvModule>::emit_bitwise_xor(result_type, operand_1, operand_2);
    block_alu_cse_[key] = res;
    return res;
}

SpvId SpvModule::emit_i_add(SpvTypeId result_type, SpvId operand_1, SpvId operand_2) {
    if (cached_t_u32_.valid() && result_type == cached_t_u32_) {
        uint32_t v1 = 0u, v2 = 0u;
        const bool h1 = try_get_const_u32(operand_1, &v1);
        const bool h2 = try_get_const_u32(operand_2, &v2);
        if (h1 && h2) return const_u32(v1 + v2);
        if (h1 && v1 == 0u) return operand_2;
        if (h2 && v2 == 0u) return operand_1;
    }
    const uint32_t lo = std::min(operand_1.raw(), operand_2.raw());
    const uint32_t hi = std::max(operand_1.raw(), operand_2.raw());
    const AluCseKey key{static_cast<uint32_t>(spv::Op::OpIAdd), result_type.raw(), lo, hi, 0u};
    if (auto it = block_alu_cse_.find(key); it != block_alu_cse_.end()) return it->second;
    const SpvId res = SpvBuilderMixin<SpvModule>::emit_i_add(result_type, operand_1, operand_2);
    block_alu_cse_[key] = res;
    return res;
}

SpvId SpvModule::emit_i_sub(SpvTypeId result_type, SpvId operand_1, SpvId operand_2) {
    if (cached_t_u32_.valid() && result_type == cached_t_u32_) {
        uint32_t v1 = 0u, v2 = 0u;
        const bool h1 = try_get_const_u32(operand_1, &v1);
        const bool h2 = try_get_const_u32(operand_2, &v2);
        if (h1 && h2) return const_u32(v1 - v2);
        if (h2 && v2 == 0u) return operand_1;
        if (operand_1 == operand_2) return const_u32(0u);
    }
    const AluCseKey key{static_cast<uint32_t>(spv::Op::OpISub),
                        result_type.raw(), operand_1.raw(), operand_2.raw(), 0u};
    if (auto it = block_alu_cse_.find(key); it != block_alu_cse_.end()) return it->second;
    const SpvId res = SpvBuilderMixin<SpvModule>::emit_i_sub(result_type, operand_1, operand_2);
    block_alu_cse_[key] = res;
    return res;
}

bool SpvModule::finalize(std::vector<uint32_t> &out) const {
    out.clear();
    if (arena_.oom()) return false;

    // Sort deduplicated capabilities and extensions deterministically.
    std::vector<spv::Capability> sorted_caps = capabilities_;
    std::sort(sorted_caps.begin(), sorted_caps.end(),
              [](spv::Capability a, spv::Capability b) {
                  return static_cast<uint32_t>(a) < static_cast<uint32_t>(b);
              });
    sorted_caps.erase(std::unique(sorted_caps.begin(), sorted_caps.end()), sorted_caps.end());

    std::vector<std::string> sorted_exts = extensions_;
    std::sort(sorted_exts.begin(), sorted_exts.end());
    sorted_exts.erase(std::unique(sorted_exts.begin(), sorted_exts.end()), sorted_exts.end());

    // Emit 5-word SPIR-V header.
    out.push_back(spv::kMagicNumber);
    out.push_back(spirv_version_);
    out.push_back(spv::kGeneratorId);
    out.push_back(next_id_);
    out.push_back(0u);

    // Section 1: Capabilities (auto-collected + any manually emitted).
    for (spv::Capability cap : sorted_caps) {
        out.push_back((2u << 16u) | static_cast<uint32_t>(spv::Op::OpCapability));
        out.push_back(static_cast<uint32_t>(cap));
    }
    const auto &cap_stream = sections_[static_cast<size_t>(SpvSection::Capabilities)];
    if (!cap_stream.empty()) {
        out.insert(out.end(), cap_stream.data(), cap_stream.data() + cap_stream.size());
    }

    // Section 2: Extensions (auto-collected + any manually emitted).
    for (const auto &ext : sorted_exts) {
        const size_t nbytes = ext.size() + 1u;
        const size_t nwords = (nbytes + 3u) / 4u;
        out.push_back((static_cast<uint32_t>(1u + nwords) << 16u) |
                      static_cast<uint32_t>(spv::Op::OpExtension));
        for (size_t w = 0u; w < nwords; ++w) {
            uint32_t word = 0u;
            for (size_t b = 0u; b < 4u; ++b) {
                const size_t idx = w * 4u + b;
                const uint8_t ch = (idx < ext.size()) ? static_cast<uint8_t>(ext[idx]) : 0u;
                word |= static_cast<uint32_t>(ch) << (b * 8u);
            }
            out.push_back(word);
        }
    }
    const auto &ext_stream = sections_[static_cast<size_t>(SpvSection::Extensions)];
    if (!ext_stream.empty()) {
        out.insert(out.end(), ext_stream.data(), ext_stream.data() + ext_stream.size());
    }

    // Sections 3..9 in strict SPIR-V §2.4 order (everything before Functions).
    for (size_t s = static_cast<size_t>(SpvSection::ExtInstImports);
         s < static_cast<size_t>(SpvSection::Functions); ++s) {
        const auto &stream = sections_[s];
        if (!stream.empty()) {
            out.insert(out.end(), stream.data(), stream.data() + stream.size());
        }
    }

    // Section 10 (Functions): strip dead OpBitcast instructions left unused after
    // round-trip cancellation (e.g. f32 -> u32 -> f32 where the u32 intermediate has 0 uses).
    const auto &fn_stream = sections_[static_cast<size_t>(SpvSection::Functions)];
    if (!fn_stream.empty()) {
        const uint32_t *fd = fn_stream.data();
        const uint32_t fn_len = fn_stream.size();
        std::vector<uint32_t> occ(next_id_, 0u);
        auto count_section_ids = [&](SpvSection sec) {
            const auto &st = sections_[static_cast<size_t>(sec)];
            const uint32_t *d = st.data();
            const uint32_t n = st.size();
            for (uint32_t i = 0u; i < n;) {
                const uint32_t wc = d[i] >> 16u;
                if (wc == 0u || i + wc > n) break;
                for (uint32_t k = 1u; k < wc; ++k) {
                    const uint32_t w = d[i + k];
                    if (w < next_id_) ++occ[w];
                }
                i += wc;
            }
        };
        count_section_ids(SpvSection::EntryPoints);
        count_section_ids(SpvSection::DebugNames);
        count_section_ids(SpvSection::Annotations);

        auto is_pure_dce_op = [](uint32_t op, uint32_t wc, uint32_t *out_id_end) -> bool {
            switch (static_cast<spv::Op>(op)) {
                case spv::Op::OpBitcast:
                    if (wc == 4u) { *out_id_end = 4u; return true; }
                    return false;
                case spv::Op::OpAccessChain:
                    if (wc >= 4u) { *out_id_end = wc; return true; }
                    return false;
                case spv::Op::OpCompositeExtract:
                    // Word 3 is composite ID; words 4..wc-1 are literal indices.
                    if (wc >= 5u) { *out_id_end = 4u; return true; }
                    return false;
                case spv::Op::OpBitwiseAnd:
                case spv::Op::OpBitwiseOr:
                case spv::Op::OpBitwiseXor:
                case spv::Op::OpShiftLeftLogical:
                case spv::Op::OpShiftRightLogical:
                case spv::Op::OpIAdd:
                case spv::Op::OpISub:
                    if (wc == 5u) { *out_id_end = 5u; return true; }
                    return false;
                case spv::Op::OpBitFieldUExtract:
                    if (wc == 6u) { *out_id_end = 6u; return true; }
                    return false;
                default:
                    return false;
            }
        };

        std::vector<uint32_t> pure_offsets;
        for (uint32_t i = 0u; i < fn_len;) {
            const uint32_t wc = fd[i] >> 16u;
            const uint32_t op = fd[i] & 0xFFFFu;
            if (wc == 0u || i + wc > fn_len) break;
            uint32_t id_end = 0u;
            if (is_pure_dce_op(op, wc, &id_end)) {
                pure_offsets.push_back(i);
            }
            for (uint32_t k = 1u; k < wc; ++k) {
                const uint32_t w = fd[i + k];
                if (w < next_id_) ++occ[w];
            }
            i += wc;
        }

        // Fixed-point dead pure-instruction marking (reverse pass handles chains cleanly).
        std::vector<uint8_t> dead_id(next_id_, 0u);
        bool changed = true;
        for (int pass = 0; pass < 8 && changed; ++pass) {
            changed = false;
            for (auto rit = pure_offsets.rbegin(); rit != pure_offsets.rend(); ++rit) {
                const uint32_t off = *rit;
                const uint32_t wc = fd[off] >> 16u;
                const uint32_t op = fd[off] & 0xFFFFu;
                uint32_t id_end = 0u;
                if (!is_pure_dce_op(op, wc, &id_end)) continue;
                const uint32_t res_id = fd[off + 2u];
                if (res_id < next_id_ && dead_id[res_id] == 0u && occ[res_id] == 1u) {
                    dead_id[res_id] = 1u;
                    occ[res_id] = 0u;
                    for (uint32_t k = 3u; k < id_end; ++k) {
                        const uint32_t op_id = fd[off + k];
                        if (op_id < next_id_ && occ[op_id] > 0u) --occ[op_id];
                    }
                    changed = true;
                }
            }
        }

        for (uint32_t i = 0u; i < fn_len;) {
            const uint32_t wc = fd[i] >> 16u;
            const uint32_t op = fd[i] & 0xFFFFu;
            if (wc == 0u || i + wc > fn_len) break;
            uint32_t id_end = 0u;
            if (is_pure_dce_op(op, wc, &id_end)) {
                const uint32_t res_id = fd[i + 2u];
                if (res_id < next_id_ && dead_id[res_id] != 0u) {
                    i += wc;
                    continue;
                }
            }
            out.insert(out.end(), fd + i, fd + i + wc);
            i += wc;
        }
    }

    if (out.size() * sizeof(uint32_t) > max_output_bytes_) {
        out.clear();
        return false;
    }
    return true;
}

}  // namespace v2s
