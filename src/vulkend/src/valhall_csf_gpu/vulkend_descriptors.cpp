#include "vulkend_csf_internal.h"
#include "vulkend/vulkend_desc_audit.h"
#include "vulkend_csf_v10_v14_gen.h"

#include <algorithm>

namespace vulkend::gpu {

namespace {

struct PendingSrtAttr {
    uint32_t table_idx = 0;
    uint32_t entry_idx = 0;
    uint32_t format = 0;
    uint32_t buf_table = 0;
    uint32_t buf_index = 0;
    int32_t offset = 0;
    uint32_t stride = 0;
    uint8_t freq = 0;
    uint8_t div_r = 0;
    uint8_t div_e = 0;
    uint32_t div_d = 0;
};

uint32_t attr_pixel_fmt_bpp(uint32_t fmt22, uint32_t stride) {
    const uint32_t code = (fmt22 >> 12) & 0xFFu;
    if (code <= 4u) return 1u << code;
    vulkend_format_info_t fi{};
    if (vulkend_lookup_mali_format(static_cast<uint16_t>(code), false, &fi) == VULKEND_FAULT_NONE &&
        fi.bytes_per_block >= 1u && fi.bytes_per_block <= 16u) {
        return fi.bytes_per_block;
    }
    if (stride >= 1u && stride <= 16u) return stride;
    return 4u;
}

template <typename ResourceT, typename BufferT, typename AttributeT>
bool unpack_one_srt_table(struct vulkend_mem *mem,
                          uint32_t as_nr,
                          uint32_t table_idx,
                          const uint32_t *res_words,
                          SrtTable *out_tbl,
                          std::vector<PendingSrtAttr> *out_attrs) {
    ResourceT res = ResourceT::unpack(res_words);
    out_tbl->table_idx = table_idx;
    out_tbl->address = res.address;
    out_tbl->size_bytes = res.size;
    out_tbl->contains_descriptors = res.contains_descriptors;

    uint32_t desc_bytes = BufferT::kBytes;
    const bool maybe_ddk_table = !res.contains_descriptors && res.address != 0 &&
                                 res.size >= desc_bytes && (res.size % desc_bytes) == 0 &&
                                 res.size <= 64ULL * desc_bytes;
    if ((!res.contains_descriptors && !maybe_ddk_table) || res.address == 0 || res.size == 0) {
        return true;
    }
    uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(res.size / desc_bytes, 16384u));
    std::vector<uint32_t> table_words(static_cast<size_t>(count) * (desc_bytes / 4u), 0u);
    if (count > 0u) {
        if (!vulkend_mem_read(mem, as_nr, res.address, table_words.data(),
                              static_cast<size_t>(count) * desc_bytes, VULKEND_ACCESS_READ).ok) {
            return false;
        }
    }
    for (uint32_t entry_idx = 0; entry_idx < count; ++entry_idx) {
        const uint32_t *buf_words = &table_words[static_cast<size_t>(entry_idx) * (desc_bytes / 4u)];
        const uint32_t desc_type = buf_words[0] & 0xFu;
        /* Mali Descriptor Type 1 = Sampler, 2 = Texture, 5 = Attribute, 9 = Buffer, 0 = Null */
        if (desc_type == 0u) {
            continue;
        }
        if (desc_type == 1u) {
            if (!maybe_ddk_table && desc_bytes >= 32u && vulkend_strict_emu_enabled()) {
                vulkend_desc_audit_finding_t finding{};
                if (vulkend_audit_sampler_words(buf_words, 8u, &finding)) {
                    vulkend_desc_audit_log(&finding, "srt_sampler");
                    return false;
                }
            }
            SrtSamplerDesc sd{};
            sd.table_idx = table_idx;
            sd.entry_idx = entry_idx;
            sd.wrap_r = (buf_words[0] >> 8) & 0xFu;
            sd.wrap_t = (buf_words[0] >> 12) & 0xFu;
            sd.wrap_s = (buf_words[0] >> 16) & 0xFu;
            sd.normalized = ((buf_words[0] >> 25) & 1u) != 0u;
            sd.min_nearest = ((buf_words[0] >> 27) & 1u) != 0u;
            sd.mag_nearest = ((buf_words[0] >> 28) & 1u) != 0u;
            sd.border_rgba[0] = buf_words[4];
            sd.border_rgba[1] = buf_words[5];
            sd.border_rgba[2] = buf_words[6];
            sd.border_rgba[3] = buf_words[7];
            out_tbl->samplers.push_back(sd);
            continue;
        }
        if (desc_type == 5u) {
            AttributeT a = AttributeT::unpack(buf_words);
            if (out_attrs) {
                PendingSrtAttr pa{};
                pa.table_idx = table_idx;
                pa.entry_idx = entry_idx;
                pa.format = a.format;
                pa.buf_table = a.table;
                pa.buf_index = a.buffer_index;
                pa.offset = static_cast<int32_t>(a.offset);
                pa.stride = a.stride;
                pa.freq = static_cast<uint8_t>((buf_words[1] >> 6) & 3u);
                pa.div_r = static_cast<uint8_t>((buf_words[1] >> 24) & 0x1Fu);
                pa.div_e = static_cast<uint8_t>((buf_words[1] >> 29) & 1u);
                pa.div_d = buf_words[5];
                out_attrs->push_back(pa);
            }
            continue;
        }
        if (desc_type == 2u) {
            if (!maybe_ddk_table && desc_bytes >= 32u && vulkend_strict_emu_enabled()) {
                vulkend_desc_audit_finding_t finding{};
                if (vulkend_audit_texture_words(buf_words, 8u, &finding)) {
                    vulkend_desc_audit_log(&finding, "srt_texture");
                    return false;
                }
            }
            const uint32_t tex_dim = (buf_words[0] >> 4) & 7u;
            const uint32_t fmt22 = (buf_words[0] >> 10) & 0x3FFFFFu;
            const uint32_t tw = (buf_words[1] & 0xFFFFu) + 1u;
            const uint32_t th = ((buf_words[1] >> 16) & 0xFFFFu) + 1u;
            const uint32_t tarr = (buf_words[6] & 0xFFFFu) + 1u;
            const uint32_t tdepth = (buf_words[7] & 0xFFFFu) + 1u;
            const uint32_t tlevels = ((buf_words[2] >> 16) & 0x1Fu) + 1u;
            const uint32_t log2_samples = (buf_words[3] >> 13) & 7u;
            const uint32_t tsamples = 1u << log2_samples;
            const uint64_t surfaces_va = (static_cast<uint64_t>(buf_words[5]) << 32) | buf_words[4];
            uint32_t plane[8] = {};
            bool decoded_ok = false;
            if (surfaces_va != 0 && (tex_dim == 1u || tex_dim == 2u || tex_dim == 3u) && tw <= 8192u && th <= 8192u &&
                vulkend_mem_read(mem, as_nr, surfaces_va, plane, 32u, VULKEND_ACCESS_READ).ok) {
                const uint32_t plane_type = (plane[0] >> 4) & 0xFu;
                const uint32_t clump_ord = (plane[0] >> 8) & 0xFu;
                const uint32_t clump_fmt = (plane[0] >> 24) & 0xFFu;
                const uint64_t plane_va = (static_cast<uint64_t>(plane[3] & 0xFFFFu) << 32) | plane[2];
                const uint32_t raw_stride = plane[4] & 0x07FFFFFFu;
                const bool is_afbc = (plane_type == 6u);
                uint32_t bpp = 4u;
                if (is_afbc) {
                    const uint32_t mali_code = (fmt22 >> 12) & 0xFFu;
                    vulkend_format_info_t fi{};
                    if (vulkend_lookup_mali_format(static_cast<uint16_t>(mali_code), false, &fi) == VULKEND_FAULT_NONE &&
                        fi.bytes_per_block > 0u) {
                        bpp = fi.bytes_per_block;
                    }
                } else {
                    switch (clump_fmt) {
                        case 0u: bpp = 1u; break;
                        case 1u: bpp = 2u; break;
                        case 2u: bpp = 4u; break;
                        case 3u: bpp = 8u; break;
                        case 4u: bpp = 16u; break;
                        case 8u: bpp = 3u; break;
                        case 9u: bpp = 6u; break;
                        case 10u: bpp = 12u; break;
                        default: bpp = 4u; break;
                    }
                }
                const bool is_u = (!is_afbc && clump_ord == 1u);
                const uint32_t eff_stride = is_afbc
                    ? (tw * bpp)
                    : (is_u
                        ? (raw_stride ? raw_stride : ((tw + 15u) / 16u) * 256u * bpp)
                        : (raw_stride ? raw_stride : tw * bpp));
                uint32_t eff_slice_stride = plane[6];
                const uint32_t layers = std::max(tarr, tdepth);
                const uint64_t layer_bytes = is_u
                    ? static_cast<uint64_t>((th + 15u) / 16u) * eff_stride
                    : static_cast<uint64_t>(th) * eff_stride;
                bool uniform_slices_ok = true;
                if (tarr > 1u && tlevels == 1u && !is_afbc) {
                    /* Mali v10+ array textures store one 32-byte Plane descriptor per layer.
                     * Verify layers are uniformly strided so base + (z * tsamples + sample) * eff_slice_stride is exact. */
                    if (tarr > 256u || (tsamples > 1u && eff_slice_stride < layer_bytes)) {
                        uniform_slices_ok = false;
                    } else {
                        uint64_t derived_stride = 0;
                        for (uint32_t l = 1u; l < tarr; ++l) {
                            uint32_t lp[8] = {};
                            if (!vulkend_mem_read(mem, as_nr, surfaces_va + static_cast<uint64_t>(l) * 32ULL, lp, 32u, VULKEND_ACCESS_READ).ok) {
                                uniform_slices_ok = false;
                                break;
                            }
                            const uint64_t l_va = (static_cast<uint64_t>(lp[3] & 0xFFFFu) << 32) | static_cast<uint64_t>(lp[2]);
                            if (l_va <= plane_va) {
                                uniform_slices_ok = false;
                                break;
                            }
                            if (l == 1u) {
                                derived_stride = l_va - plane_va;
                                if (tsamples > 1u) {
                                    if (derived_stride != static_cast<uint64_t>(tsamples) * eff_slice_stride) {
                                        uniform_slices_ok = false;
                                        break;
                                    }
                                } else if (derived_stride < layer_bytes || derived_stride > 0xFFFFFFFFULL) {
                                    uniform_slices_ok = false;
                                    break;
                                }
                            } else if (l_va != plane_va + static_cast<uint64_t>(l) * derived_stride) {
                                uniform_slices_ok = false;
                                break;
                            }
                        }
                        if (uniform_slices_ok && tsamples == 1u && derived_stride > 0) {
                            eff_slice_stride = static_cast<uint32_t>(derived_stride);
                        }
                    }
                } else if (tarr > 1u && tlevels == 1u && tsamples == 1u && is_afbc) {
                    if (tarr > 256u) {
                        uniform_slices_ok = false;
                    } else {
                        eff_slice_stride = static_cast<uint32_t>(layer_bytes);
                    }
                } else if (tdepth > 1u) {
                    uniform_slices_ok = !is_afbc && (eff_slice_stride >= layer_bytes);
                }
                const uint64_t total_slices = static_cast<uint64_t>(layers) * tsamples;
                const uint64_t surf_bytes = (total_slices > 1u && eff_slice_stride >= layer_bytes)
                    ? (total_slices - 1u) * eff_slice_stride + layer_bytes
                    : layer_bytes * total_slices;
                if (plane_va != 0 && surf_bytes > 0 && surf_bytes <= (64ULL << 20)) {
                    SrtTextureDesc td{};
                    td.table_idx = table_idx;
                    td.entry_idx = entry_idx;
                    td.plane_va = plane_va;
                    td.surfaces_va = surfaces_va;
                    td.surface_bytes = surf_bytes;
                    td.width = tw;
                    td.height = th;
                    td.row_stride = eff_stride;
                    td.slice_stride = eff_slice_stride;
                    td.bpp = bpp;
                    td.fmt22 = fmt22;
                    td.cvt_desc = fmt22 | ((bpp & 0xFFu) << 24);
                    td.is_u_interleaved = is_u;
                    td.is_afbc = is_afbc;
                    if (is_afbc) {
                        td.afbc_sb_size = static_cast<uint8_t>((plane[0] >> 8) & 7u);
                        td.afbc_ytr = ((plane[0] >> 16) & 1u) != 0;
                        td.afbc_tiled_hdr = ((plane[0] >> 19) & 1u) != 0;
                    }
                    td.tex_dim = tex_dim;
                    td.depth = tdepth;
                    td.array_size = tarr;
                    td.log2_samples = static_cast<uint8_t>(log2_samples);
                    const bool dim_ok = (tex_dim == 2u) || ((tex_dim == 1u || tex_dim == 3u) && !is_afbc);
                    const bool samples_ok = (tsamples == 1u) ||
                                            (!is_afbc && tex_dim == 2u && tsamples <= 16u && eff_slice_stride >= layer_bytes);
                    td.unsupported_tex = (!dim_ok || !uniform_slices_ok || tlevels > 1u || !samples_ok);
                    out_tbl->textures.push_back(td);
                    decoded_ok = true;
                }
            }
            if (!decoded_ok && surfaces_va != 0 && (tex_dim == 0u || tex_dim == 1u || tex_dim == 3u)) {
                SrtTextureDesc td{};
                td.table_idx = table_idx;
                td.entry_idx = entry_idx;
                td.tex_dim = tex_dim;
                td.depth = tdepth;
                td.array_size = tarr;
                td.unsupported_tex = true;
                out_tbl->textures.push_back(td);
            }
            continue;
        }
        if (maybe_ddk_table && desc_type != 9u) {
            continue;
        }
        BufferT b = BufferT::unpack(buf_words);
        SrtBufferDesc desc{};
        desc.table_idx = table_idx;
        desc.entry_idx = entry_idx;
        desc.descriptor_type = b.type;
        desc.buffer_type = b.buffer_type;
        desc.address = b.address;
        desc.size_bytes = static_cast<uint64_t>(b.size);
        desc.stride = b.stride;
        out_tbl->buffers.push_back(desc);
    }
    return true;
}

} // namespace

bool decode_srt_tables(struct vulkend_mem *mem,
                       uint32_t gpu_arch,
                       uint32_t as_nr,
                       uint64_t srdt_va,
                       uint32_t table_count,
                       std::vector<SrtTable> *out_tables,
                       vulkend_fault_cb_t fault_cb,
                       void *fault_user) {
    if (!mem || !out_tables) return false;
    out_tables->clear();

    if (srdt_va == 0 || table_count == 0) {
        return true;
    }
    if ((srdt_va & 15ULL) != 0) {
        raise_fault(mem, fault_cb, fault_user, VULKEND_FAULT_DATA_INVALID,
                    VULKEND_FAULT_ACCESS_READ, as_nr, 3, srdt_va, 0, 0,
                    "SRDT base VA is not 16B aligned");
        return false;
    }

    std::vector<PendingSrtAttr> pending_attrs;
    uint32_t clamped_tables = std::min(table_count, kMaxSrtTables);
    for (uint32_t t = 0; t < clamped_tables; ++t) {
        uint32_t res_words[4] = {};
        uint64_t entry_va = srdt_va + static_cast<uint64_t>(t) * 16ULL;
        if (!vulkend_mem_read(mem, as_nr, entry_va, res_words, sizeof(res_words), VULKEND_ACCESS_READ).ok) {
            return false;
        }

        SrtTable tbl{};
        bool ok = false;
        switch (gpu_arch) {
        case 10:
            ok = unpack_one_srt_table<vulkend::csf::v10::Resource, vulkend::csf::v10::Buffer, vulkend::csf::v10::Attribute>(
                mem, as_nr, t, res_words, &tbl, &pending_attrs);
            break;
        case 12:
            ok = unpack_one_srt_table<vulkend::csf::v12::Resource, vulkend::csf::v12::Buffer, vulkend::csf::v12::Attribute>(
                mem, as_nr, t, res_words, &tbl, &pending_attrs);
            break;
        case 13:
            ok = unpack_one_srt_table<vulkend::csf::v13::Resource, vulkend::csf::v13::Buffer, vulkend::csf::v13::Attribute>(
                mem, as_nr, t, res_words, &tbl, &pending_attrs);
            break;
        case 14:
            ok = unpack_one_srt_table<vulkend::csf::v14::Resource, vulkend::csf::v14::Buffer, vulkend::csf::v14::Attribute>(
                mem, as_nr, t, res_words, &tbl, &pending_attrs);
            break;
        case 11:
        default:
            ok = unpack_one_srt_table<vulkend::csf::v11::Resource, vulkend::csf::v11::Buffer, vulkend::csf::v11::Attribute>(
                mem, as_nr, t, res_words, &tbl, &pending_attrs);
            break;
        }
        if (!ok) return false;
        out_tables->push_back(std::move(tbl));
    }

    for (const auto &pa : pending_attrs) {
        uint64_t buf_va = 0;
        uint64_t buf_bytes = 0;
        if (pa.buf_table < out_tables->size()) {
            for (const auto &b : (*out_tables)[pa.buf_table].buffers) {
                if (b.entry_idx == pa.buf_index && b.address != 0) {
                    buf_va = b.address;
                    buf_bytes = b.size_bytes;
                    break;
                }
            }
        }
        if (buf_va == 0 || pa.table_idx >= out_tables->size()) continue;
        const int64_t signed_va = static_cast<int64_t>(buf_va) + static_cast<int64_t>(pa.offset);
        if (signed_va <= 0) continue;
        const uint64_t base_va = static_cast<uint64_t>(signed_va);
        const uint64_t rem_bytes = (pa.offset >= 0 && buf_bytes > static_cast<uint64_t>(pa.offset))
            ? (buf_bytes - static_cast<uint64_t>(pa.offset))
            : buf_bytes;
        const uint64_t surf_bytes = std::min<uint64_t>(rem_bytes ? rem_bytes : 4096ULL, 64ULL << 20);
        const uint32_t bpp = attr_pixel_fmt_bpp(pa.format, pa.stride);
        SrtTextureDesc td{};
        td.table_idx = pa.table_idx;
        td.entry_idx = pa.entry_idx;
        td.plane_va = base_va;
        td.surface_bytes = surf_bytes;
        td.width = static_cast<uint32_t>(pa.freq & 3u) |
                   (static_cast<uint32_t>(pa.div_r & 0x1Fu) << 8) |
                   (static_cast<uint32_t>(pa.div_e & 1u) << 16);
        td.height = pa.div_d;
        td.row_stride = pa.stride;
        td.bpp = bpp;
        td.fmt22 = pa.format;
        td.cvt_desc = pa.format | ((bpp & 0xFFu) << 24);
        td.is_attr = true;
        td.attr_freq = pa.freq;
        td.attr_div_r = pa.div_r;
        td.attr_div_e = pa.div_e;
        td.attr_div_d = pa.div_d;
        (*out_tables)[pa.table_idx].textures.push_back(td);
    }
    return true;
}

bool decode_fau_block(struct vulkend_mem *mem,
                      uint32_t as_nr,
                      uint64_t fau_va,
                      uint32_t requested_words,
                      FauBlock *out_fau,
                      vulkend_fault_cb_t fault_cb,
                      void *fault_user) {
    if (!mem || !out_fau) return false;
    *out_fau = FauBlock{};
    if (fau_va == 0 || requested_words == 0) {
        return true;
    }
    if ((fau_va & 7ULL) != 0) {
        raise_fault(mem, fault_cb, fault_user, VULKEND_FAULT_DATA_INVALID,
                    VULKEND_FAULT_ACCESS_READ, as_nr, 3, fau_va, 0, 0,
                    "FAU buffer VA is not 8B aligned");
        return false;
    }
    uint32_t count = std::min(requested_words, kMaxFauWords);
    out_fau->gpu_va = fau_va;
    out_fau->word_count = count;
    return vulkend_mem_read(mem, as_nr, fau_va, out_fau->words, count * sizeof(uint32_t),
                            VULKEND_ACCESS_READ).ok;
}


void fill_tex_directory_ns(vulkend_bda_hash_slot_t *tex_slots,
                           const std::vector<SrtTable> &tables,
                           uint32_t key_ns_bits,
                           bool clear_first,
                           bool attrs_only) {
    if (!tex_slots) return;
    if (clear_first) {
        std::memset(tex_slots, 0, VULKEND_TEX_DIR_SLOTS * sizeof(vulkend_bda_hash_slot_t));
    }
    for (const auto &tbl : tables) {
        for (const auto &td : tbl.textures) {
            if (attrs_only && !td.is_attr) continue;
            if (td.plane_va == 0 || td.surface_bytes == 0) continue;
            const uint32_t mali_fmt = (td.fmt22 >> 12) & 0xFFu;
            const bool is_raw = (mali_fmt <= 4u) || (mali_fmt == 8u) || (mali_fmt == 9u) || (mali_fmt == 10u);
            uint32_t unpack_mode = 0u;
            if (!is_raw) {
                vulkend_format_info_t fi{};
                if (vulkend_lookup_mali_format(static_cast<uint16_t>(mali_fmt), false, &fi) == VULKEND_FAULT_NONE) {
                    switch (fi.vk_format) {
                        case VK_FORMAT_R8_UNORM:
                        case VK_FORMAT_R8G8_UNORM:
                        case VK_FORMAT_R8G8B8_UNORM:
                        case VK_FORMAT_R8G8B8A8_UNORM:
                            unpack_mode = 1u;
                            break;
                        case VK_FORMAT_R8_UINT:
                        case VK_FORMAT_R8G8_UINT:
                        case VK_FORMAT_R8G8B8_UINT:
                        case VK_FORMAT_R8G8B8A8_UINT:
                            unpack_mode = 2u;
                            break;
                        case VK_FORMAT_R16_UINT:
                        case VK_FORMAT_R16G16_UINT:
                        case VK_FORMAT_R16G16B16A16_UINT:
                            unpack_mode = 3u;
                            break;
                        case VK_FORMAT_R16_SFLOAT:
                        case VK_FORMAT_R16G16_SFLOAT:
                        case VK_FORMAT_R16G16B16_SFLOAT:
                        case VK_FORMAT_R16G16B16A16_SFLOAT:
                            unpack_mode = 4u;
                            break;
                        case VK_FORMAT_R8_SNORM:
                        case VK_FORMAT_R8G8_SNORM:
                        case VK_FORMAT_R8G8B8_SNORM:
                        case VK_FORMAT_R8G8B8A8_SNORM:
                            unpack_mode = 5u;
                            break;
                        case VK_FORMAT_R16_UNORM:
                        case VK_FORMAT_R16G16_UNORM:
                        case VK_FORMAT_R16G16B16_UNORM:
                        case VK_FORMAT_R16G16B16A16_UNORM:
                            unpack_mode = 6u;
                            break;
                        case VK_FORMAT_R16_SNORM:
                        case VK_FORMAT_R16G16_SNORM:
                        case VK_FORMAT_R16G16B16_SNORM:
                        case VK_FORMAT_R16G16B16A16_SNORM:
                            unpack_mode = 7u;
                            break;
                        case VK_FORMAT_R8_SINT:
                        case VK_FORMAT_R8G8_SINT:
                        case VK_FORMAT_R8G8B8_SINT:
                        case VK_FORMAT_R8G8B8A8_SINT:
                            unpack_mode = 8u;
                            break;
                        case VK_FORMAT_R16_SINT:
                        case VK_FORMAT_R16G16_SINT:
                        case VK_FORMAT_R16G16B16_SINT:
                        case VK_FORMAT_R16G16B16A16_SINT:
                            unpack_mode = 9u;
                            break;
                        default:
                            unpack_mode = 0u;
                            break;
                    }
                }
            }
            bool is_int_fmt = (unpack_mode == 2u || unpack_mode == 3u ||
                               unpack_mode == 8u || unpack_mode == 9u);
            if (!is_raw && !is_int_fmt) {
                vulkend_format_info_t fi_chk{};
                if (vulkend_lookup_mali_format(static_cast<uint16_t>(mali_fmt), false, &fi_chk) == VULKEND_FAULT_NONE) {
                    switch (fi_chk.vk_format) {
                        case VK_FORMAT_R32_UINT:
                        case VK_FORMAT_R32G32_UINT:
                        case VK_FORMAT_R32G32B32_UINT:
                        case VK_FORMAT_R32G32B32A32_UINT:
                        case VK_FORMAT_R32_SINT:
                        case VK_FORMAT_R32G32_SINT:
                        case VK_FORMAT_R32G32B32_SINT:
                        case VK_FORMAT_R32G32B32A32_SINT:
                            is_int_fmt = true;
                            break;
                        default:
                            break;
                    }
                }
            }
            const uint32_t flags = (td.is_u_interleaved ? 1u : 0u) |
                                   (is_raw ? 2u : 0u) |
                                   ((unpack_mode & 0xFu) << 2) |
                                   (is_int_fmt ? 0x40u : 0u);
            const uint32_t key32 = (key_ns_bits & 0xC0000000u) |
                                   ((td.table_idx & 0x3Fu) << 24) |
                                   (td.entry_idx & 0xFFFFFFu);
            const uint64_t target_key = (1ULL << 63) | static_cast<uint64_t>(key32);
            const uint32_t h0 = (key32 * VULKEND_DIR_FIB_HASH_MULT) >> VULKEND_TEX_DIR_HASH_SHIFT;
            uint32_t target_bucket = VULKEND_TEX_DIR_MAX_ENTRIES;
            for (uint32_t p = 0u; p < VULKEND_TEX_DIR_PROBE_STEPS; ++p) {
                const uint32_t b = (h0 + p) & VULKEND_TEX_DIR_HASH_MASK;
                const uint64_t cur = tex_slots[b * VULKEND_TEX_DIR_SLOTS_PER_ENTRY].guest_vpn;
                if (cur == 0ULL || (cur & 0x80000000FFFFFFFFULL) == target_key) {
                    target_bucket = b;
                    break;
                }
            }
            if (target_bucket >= VULKEND_TEX_DIR_MAX_ENTRIES) continue;
            const uint32_t base_slot = target_bucket * VULKEND_TEX_DIR_SLOTS_PER_ENTRY;
            tex_slots[base_slot + 0u].guest_vpn =
                (1ULL << 63) |
                (static_cast<uint64_t>(flags & 0x7Fu) << 56) |
                (static_cast<uint64_t>(td.bpp & 0xFFu) << 48) |
                (static_cast<uint64_t>(td.log2_samples & 7u) << 43) |
                (static_cast<uint64_t>(td.tex_dim & 7u) << 40) |
                static_cast<uint64_t>(key32);
            tex_slots[base_slot + 0u].host_bda = td.plane_va;
            tex_slots[base_slot + 1u].guest_vpn =
                (static_cast<uint64_t>(td.height) << 32) | static_cast<uint64_t>(td.width);
            const uint32_t cvt_with_mode =
                ((unpack_mode & 7u) << 29) | ((td.bpp & 0x1Fu) << 24) | (td.cvt_desc & 0x00FFFFFFu);
            tex_slots[base_slot + 1u].host_bda =
                (static_cast<uint64_t>(cvt_with_mode) << 32) | static_cast<uint64_t>(td.row_stride);
            const uint32_t max_z = std::max<uint32_t>(1u, std::max<uint32_t>(td.depth, td.array_size))
                                   << (td.log2_samples & 7u);
            tex_slots[base_slot + 2u].guest_vpn =
                (static_cast<uint64_t>(max_z) << 32) | static_cast<uint64_t>(td.slice_stride);
            tex_slots[base_slot + 2u].host_bda = 0ULL;
        }
    }
}

void fill_tex_directory(vulkend_bda_hash_slot_t *tex_slots,
                        const std::vector<SrtTable> &tables) {
    fill_tex_directory_ns(tex_slots, tables, 0u, true, false);
}

void fill_samp_directory(vulkend_bda_hash_slot_t *samp_slots,
                         const std::vector<SrtTable> &tables) {
    if (!samp_slots) return;
    std::memset(samp_slots, 0, VULKEND_SAMP_DIR_SLOTS * sizeof(vulkend_bda_hash_slot_t));
    for (const auto &tbl : tables) {
        for (const auto &sd : tbl.samplers) {
            const uint32_t key30 = ((sd.table_idx & 0x3Fu) << 24) | (sd.entry_idx & 0xFFFFFFu);
            const uint64_t target_key = (1ULL << 63) | static_cast<uint64_t>(key30);
            const uint32_t h0 = (key30 * VULKEND_DIR_FIB_HASH_MULT) >> VULKEND_SAMP_DIR_HASH_SHIFT;
            uint32_t target_bucket = VULKEND_SAMP_DIR_MAX_ENTRIES;
            for (uint32_t p = 0u; p < VULKEND_SAMP_DIR_PROBE_STEPS; ++p) {
                const uint32_t b = (h0 + p) & VULKEND_SAMP_DIR_HASH_MASK;
                const uint64_t cur = samp_slots[b].guest_vpn;
                if (cur == 0ULL || (cur & 0x800000003FFFFFFFULL) == target_key) {
                    target_bucket = b;
                    break;
                }
            }
            if (target_bucket >= VULKEND_SAMP_DIR_MAX_ENTRIES) continue;
            const uint32_t linear_bit = (!sd.min_nearest || !sd.mag_nearest) ? 1u : 0u;
            const uint32_t norm_bit = sd.normalized ? 1u : 0u;
            samp_slots[target_bucket].guest_vpn =
                (1ULL << 63) |
                (static_cast<uint64_t>(linear_bit) << 43) |
                (static_cast<uint64_t>(norm_bit) << 42) |
                (static_cast<uint64_t>(sd.wrap_r & 0xFu) << 38) |
                (static_cast<uint64_t>(sd.wrap_t & 0xFu) << 34) |
                (static_cast<uint64_t>(sd.wrap_s & 0xFu) << 30) |
                static_cast<uint64_t>(key30);
            samp_slots[target_bucket].host_bda = 0ULL;
        }
    }
}

} // namespace vulkend::gpu
