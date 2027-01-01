#include "vulkend_csf_internal.h"
#include "vulkend/vulkend_desc_audit.h"
#include "vulkend_csf_v10_v14_gen.h"

#include <algorithm>
#include <cstdio>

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
    uint8_t attr_type = 0;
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
                          bool strict_emu,
                          const SrtTableCacheLookup *table_cache,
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
    const size_t total_bytes = static_cast<size_t>(count) * desc_bytes;
    const uint32_t *table_ptr = nullptr;
    void *direct_ptr = nullptr;
    const bool direct_ok = (count > 0u && vulkend_mem_lookup_host_range(mem, as_nr, res.address, total_bytes, &direct_ptr) && direct_ptr);
    if (!direct_ok && count > 0u) {
        static thread_local std::vector<uint32_t> s_table_words;
        const size_t n_words = static_cast<size_t>(count) * (desc_bytes / 4u);
        if (s_table_words.size() < n_words) {
            s_table_words.resize(n_words);
        }
        if (!vulkend_mem_read(mem, as_nr, res.address, s_table_words.data(),
                              total_bytes, VULKEND_ACCESS_READ).ok) {
            return false;
        }
        table_ptr = s_table_words.data();
    } else if (direct_ok) {
        table_ptr = static_cast<const uint32_t *>(direct_ptr);
    }
    if (table_cache && table_cache->try_reuse && table_ptr && total_bytes > 0u) {
        if (table_cache->try_reuse(table_cache->user, as_nr, table_idx, res_words,
                                   res.address, total_bytes, table_ptr, out_tbl)) {
            return true;
        }
    }
    const size_t attrs_before = out_attrs ? out_attrs->size() : 0u;
    const bool audit_descs = strict_emu && !maybe_ddk_table && desc_bytes >= 32u;
    const size_t stride_words = desc_bytes / 4u;
    for (uint32_t entry_idx = 0; entry_idx < count; ++entry_idx) {
        const uint32_t *buf_words = &table_ptr[static_cast<size_t>(entry_idx) * stride_words];
        const uint32_t desc_type = buf_words[0] & 0xFu;
        /* Mali Descriptor Type 1 = Sampler, 2 = Texture, 5 = Attribute, 9 = Buffer, 0 = Null */
        if (desc_type == 0u) {
            continue;
        }
        if (desc_type == 1u) {
            if (audit_descs) {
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
            sd.srgb_override = ((buf_words[0] >> 22) & 1u) != 0u;
            if (sd.srgb_override) {
                static uint32_t s_srgb_ovr_logs = 0u;
                if (s_srgb_ovr_logs < 8u) {
                    ++s_srgb_ovr_logs;
                    std::fprintf(stderr, "[vulkend] SAMPLER_SRGB_OVERRIDE_SEEN tbl=%u idx=%u w0=0x%08x\n",
                                 table_idx, entry_idx, buf_words[0]);
                }
            }
            sd.normalized = ((buf_words[0] >> 25) & 1u) != 0u;
            sd.min_nearest = ((buf_words[0] >> 27) & 1u) != 0u;
            sd.mag_nearest = ((buf_words[0] >> 28) & 1u) != 0u;
            sd.compare_func = (buf_words[1] >> 13) & 0x7u;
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
                pa.attr_type = static_cast<uint8_t>((buf_words[0] >> 4) & 0xFu);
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
            if (audit_descs) {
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
                const uint32_t mali_code = (fmt22 >> 12) & 0xFFu;
                vulkend_format_info_t fi{};
                const bool have_fi =
                    (vulkend_lookup_mali_format(static_cast<uint16_t>(mali_code), false, &fi) == VULKEND_FAULT_NONE &&
                     fi.bytes_per_block > 0u);
                if (is_afbc) {
                    if (have_fi) {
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
                        default:
                            if (have_fi && !fi.is_compressed) {
                                bpp = fi.bytes_per_block;
                            } else {
                                bpp = 4u;
                            }
                            break;
                    }
                }
                const bool is_u = (!is_afbc && clump_ord == 1u);
                uint32_t tw64 = 0u, th64 = 0u;
                const bool is_64k = (!is_afbc && clump_ord == 8u &&
                                     vulkend_interleaved_64k_tile_dims(bpp, &tw64, &th64));
                const uint32_t eff_stride = is_afbc
                    ? (tw * bpp)
                    : (is_64k
                        ? (raw_stride ? raw_stride : ((tw + tw64 - 1u) / tw64) * 65536u)
                        : (is_u
                            ? (raw_stride ? raw_stride : ((tw + 15u) / 16u) * 256u * bpp)
                            : (raw_stride ? raw_stride : tw * bpp)));
                uint32_t eff_slice_stride = plane[6];
                const uint32_t layers = std::max(tarr, tdepth);
                const uint64_t layer_bytes = is_64k
                    ? static_cast<uint64_t>((th + th64 - 1u) / th64) * eff_stride
                    : (is_u
                        ? static_cast<uint64_t>((th + 15u) / 16u) * eff_stride
                        : static_cast<uint64_t>(th) * eff_stride);
                auto verify_array_stride = [&](uint32_t mip, uint64_t base_va, uint64_t mip_layer_bytes,
                                               bool mip_afbc, uint32_t *io_slice_stride) -> bool {
                    if (tarr > 1u && !mip_afbc) {
                        if (tarr > 256u || (tsamples > 1u && *io_slice_stride < mip_layer_bytes)) {
                            return false;
                        }
                        uint64_t derived_stride = 0;
                        for (uint32_t l = 1u; l < tarr; ++l) {
                            uint32_t lp[8] = {};
                            const uint64_t lp_va = surfaces_va + (static_cast<uint64_t>(l) * tlevels + mip) * 32ULL;
                            if (!vulkend_mem_read(mem, as_nr, lp_va, lp, 32u, VULKEND_ACCESS_READ).ok) {
                                return false;
                            }
                            const uint64_t l_va = (static_cast<uint64_t>(lp[3] & 0xFFFFu) << 32) | static_cast<uint64_t>(lp[2]);
                            if (l_va <= base_va) return false;
                            if (l == 1u) {
                                derived_stride = l_va - base_va;
                                if (tsamples > 1u) {
                                    if (derived_stride != static_cast<uint64_t>(tsamples) * (*io_slice_stride)) {
                                        return false;
                                    }
                                } else if (derived_stride < mip_layer_bytes || derived_stride > 0xFFFFFFFFULL) {
                                    return false;
                                }
                            } else if (l_va != base_va + static_cast<uint64_t>(l) * derived_stride) {
                                return false;
                            }
                        }
                        if (tsamples == 1u && derived_stride > 0) {
                            *io_slice_stride = static_cast<uint32_t>(derived_stride);
                        }
                        return true;
                    }
                    if ((tarr > 1u || tsamples > 1u) && mip_afbc) {
                        if (static_cast<uint64_t>(tarr) * tsamples > 256ULL) return false;
                        *io_slice_stride = static_cast<uint32_t>(mip_layer_bytes);
                        return true;
                    }
                    return true;
                };
                bool uniform_slices_ok = true;
                if (tarr > 1u) {
                    uniform_slices_ok = verify_array_stride(0u, plane_va, layer_bytes, is_afbc, &eff_slice_stride);
                } else if (tsamples > 1u && is_afbc) {
                    /* Multisampled AFBC textures decode each sample's plane descriptor into
                     * tightly packed linear slices of layer_bytes in the BDA staging arena. */
                    uniform_slices_ok = verify_array_stride(0u, plane_va, layer_bytes, is_afbc, &eff_slice_stride);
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
                    td.swizzle = static_cast<uint16_t>(buf_words[2] & 0xFFFu);
                    td.is_u_interleaved = is_u;
                    td.is_interleaved_64k = is_64k;
                    td.is_afbc = is_afbc;
                    if (is_afbc) {
                        td.afbc_sb_size = static_cast<uint8_t>((plane[0] >> 8) & 7u);
                        td.afbc_ytr = ((plane[0] >> 16) & 1u) != 0;
                        td.afbc_split_block = ((plane[0] >> 17) & 1u) != 0;
                        td.afbc_tiled_hdr = ((plane[0] >> 19) & 1u) != 0;
                        td.afbc_plane_size = plane[1];
                    }
                    td.tex_dim = tex_dim;
                    td.depth = tdepth;
                    td.array_size = tarr;
                    td.log2_samples = static_cast<uint8_t>(log2_samples);
                    td.mip_levels = tlevels;

                    bool mips_ok = (tlevels <= 16u);
                    if (mips_ok && tlevels > 1u) {
                        td.extra_mips.reserve(tlevels - 1u);
                        for (uint32_t m = 1u; m < tlevels; ++m) {
                            uint32_t mp[8] = {};
                            const uint64_t mp_desc_va = surfaces_va + static_cast<uint64_t>(m) * 32ULL;
                            if (!vulkend_mem_read(mem, as_nr, mp_desc_va, mp, 32u, VULKEND_ACCESS_READ).ok) {
                                mips_ok = false;
                                break;
                            }
                            const uint32_t m_plane_type = (mp[0] >> 4) & 0xFu;
                            const uint32_t m_clump_ord = (mp[0] >> 8) & 0xFu;
                            const uint64_t m_va = (static_cast<uint64_t>(mp[3] & 0xFFFFu) << 32) | mp[2];
                            const uint32_t m_raw_stride = mp[4] & 0x07FFFFFFu;
                            const bool m_is_afbc = (m_plane_type == 6u);
                            const bool m_is_u = (!m_is_afbc && m_clump_ord == 1u);
                            uint32_t mtw64 = 0u, mth64 = 0u;
                            const bool m_is_64k = (!m_is_afbc && m_clump_ord == 8u &&
                                                   vulkend_interleaved_64k_tile_dims(bpp, &mtw64, &mth64));
                            const uint32_t mw = std::max(1u, tw >> m);
                            const uint32_t mh = (tex_dim == 1u) ? 1u : std::max(1u, th >> m);
                            const uint32_t md = (tex_dim == 3u) ? std::max(1u, tdepth >> m) : 1u;
                            const uint32_t m_stride = m_is_afbc
                                ? (mw * bpp)
                                : (m_is_64k
                                    ? (m_raw_stride ? m_raw_stride : ((mw + mtw64 - 1u) / mtw64) * 65536u)
                                    : (m_is_u
                                        ? (m_raw_stride ? m_raw_stride : ((mw + 15u) / 16u) * 256u * bpp)
                                        : (m_raw_stride ? m_raw_stride : mw * bpp)));
                            uint32_t m_slice_stride = mp[6];
                            const uint64_t m_layer_bytes = m_is_64k
                                ? static_cast<uint64_t>((mh + mth64 - 1u) / mth64) * m_stride
                                : (m_is_u
                                    ? static_cast<uint64_t>((mh + 15u) / 16u) * m_stride
                                    : static_cast<uint64_t>(mh) * m_stride);
                            const uint32_t m_layers = std::max(tarr, md);
                            bool m_uniform = true;
                            if (tarr > 1u) {
                                m_uniform = verify_array_stride(m, m_va, m_layer_bytes, m_is_afbc, &m_slice_stride);
                            } else if (md > 1u) {
                                m_uniform = !m_is_afbc && (m_slice_stride >= m_layer_bytes);
                            }
                            const uint64_t m_total_slices = static_cast<uint64_t>(m_layers) * tsamples;
                            const uint64_t m_surf_bytes = (m_total_slices > 1u && m_slice_stride >= m_layer_bytes)
                                ? (m_total_slices - 1u) * m_slice_stride + m_layer_bytes
                                : m_layer_bytes * m_total_slices;
                            if (!m_uniform || m_va == 0 || m_surf_bytes == 0 || m_surf_bytes > (64ULL << 20)) {
                                mips_ok = false;
                                break;
                            }
                            SrtTextureMip sm{};
                            sm.plane_va = m_va;
                            sm.surfaces_va = mp_desc_va;
                            sm.surface_bytes = m_surf_bytes;
                            sm.width = mw;
                            sm.height = mh;
                            sm.depth = md;
                            sm.row_stride = m_stride;
                            sm.slice_stride = m_slice_stride;
                            sm.is_u_interleaved = m_is_u;
                            sm.is_interleaved_64k = m_is_64k;
                            sm.is_afbc = m_is_afbc;
                            if (m_is_afbc) {
                                sm.afbc_sb_size = static_cast<uint8_t>((mp[0] >> 8) & 7u);
                                sm.afbc_ytr = ((mp[0] >> 16) & 1u) != 0;
                                sm.afbc_split_block = ((mp[0] >> 17) & 1u) != 0;
                                sm.afbc_tiled_hdr = ((mp[0] >> 19) & 1u) != 0;
                                sm.afbc_plane_size = mp[1];
                            }
                            td.extra_mips.push_back(sm);
                        }
                    }

                    const bool dim_ok = (tex_dim == 2u) || ((tex_dim == 1u || tex_dim == 3u) && !is_afbc);
                    const bool samples_ok = (tsamples == 1u) ||
                                            (!is_afbc && tex_dim == 2u && tsamples <= 16u && eff_slice_stride >= layer_bytes);
                    td.unsupported_tex = (!dim_ok || !uniform_slices_ok || !mips_ok || !samples_ok);
                    out_tbl->textures.push_back(td);
                    decoded_ok = true;
                }
            }
            if (!decoded_ok && surfaces_va != 0 && (surfaces_va & 31ULL) == 0 &&
                (tex_dim == 0u || tex_dim == 1u || tex_dim == 3u)) {
                uint32_t probe_plane[8] = {};
                if (vulkend_mem_read(mem, as_nr, surfaces_va, probe_plane, 32u, VULKEND_ACCESS_READ).ok &&
                    (probe_plane[0] & 0xFu) == 10u) {
                    SrtTextureDesc td{};
                    td.table_idx = table_idx;
                    td.entry_idx = entry_idx;
                    td.tex_dim = tex_dim;
                    td.width = tw;
                    td.height = th;
                    td.fmt22 = fmt22;
                    td.mip_levels = tlevels;
                    td.depth = tdepth;
                    td.array_size = tarr;
                    td.unsupported_tex = true;
                    out_tbl->textures.push_back(td);
                }
            }
            continue;
        }
        if (table_cache && table_cache->tex_samp_only) {
            continue;
        }
        if (maybe_ddk_table && desc_type != 8u && desc_type != 9u) {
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
    const bool added_pending_attrs = out_attrs && (out_attrs->size() != attrs_before);
    if (table_cache && table_cache->store && table_ptr && total_bytes > 0u && !added_pending_attrs) {
        table_cache->store(table_cache->user, as_nr, table_idx, res_words,
                           res.address, total_bytes, table_ptr, *out_tbl);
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
    return decode_srt_tables_ex(mem, gpu_arch, as_nr, srdt_va, table_count,
                                vulkend_strict_emu_enabled(), nullptr,
                                out_tables, fault_cb, fault_user);
}

bool decode_srt_tables_ex(struct vulkend_mem *mem,
                          uint32_t gpu_arch,
                          uint32_t as_nr,
                          uint64_t srdt_va,
                          uint32_t table_count,
                          bool strict_emu,
                          const SrtTableCacheLookup *table_cache,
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

    static thread_local std::vector<PendingSrtAttr> pending_attrs;
    pending_attrs.clear();
    uint32_t clamped_tables = std::min(table_count, kMaxSrtTables);
    out_tables->reserve(clamped_tables);
    uint32_t dir_words_stack[64u * 4u];
    static thread_local std::vector<uint32_t> s_dir_words_dyn;
    uint32_t *dir_words = dir_words_stack;
    if (clamped_tables > 64u) {
        s_dir_words_dyn.resize(static_cast<size_t>(clamped_tables) * 4u);
        dir_words = s_dir_words_dyn.data();
    }
    const size_t dir_bytes = static_cast<size_t>(clamped_tables) * 16u;
    if (!vulkend_mem_read(mem, as_nr, srdt_va, dir_words, dir_bytes, VULKEND_ACCESS_READ).ok) {
        return false;
    }
    for (uint32_t t = 0; t < clamped_tables; ++t) {
        const uint32_t *res_words = &dir_words[static_cast<size_t>(t) * 4u];

        SrtTable tbl{};
        bool ok = false;
        switch (gpu_arch) {
        case 10:
            ok = unpack_one_srt_table<vulkend::csf::v10::Resource, vulkend::csf::v10::Buffer, vulkend::csf::v10::Attribute>(
                mem, as_nr, t, res_words, strict_emu, table_cache, &tbl, &pending_attrs);
            break;
        case 12:
            ok = unpack_one_srt_table<vulkend::csf::v12::Resource, vulkend::csf::v12::Buffer, vulkend::csf::v12::Attribute>(
                mem, as_nr, t, res_words, strict_emu, table_cache, &tbl, &pending_attrs);
            break;
        case 13:
            ok = unpack_one_srt_table<vulkend::csf::v13::Resource, vulkend::csf::v13::Buffer, vulkend::csf::v13::Attribute>(
                mem, as_nr, t, res_words, strict_emu, table_cache, &tbl, &pending_attrs);
            break;
        case 14:
            ok = unpack_one_srt_table<vulkend::csf::v14::Resource, vulkend::csf::v14::Buffer, vulkend::csf::v14::Attribute>(
                mem, as_nr, t, res_words, strict_emu, table_cache, &tbl, &pending_attrs);
            break;
        case 11:
        default:
            ok = unpack_one_srt_table<vulkend::csf::v11::Resource, vulkend::csf::v11::Buffer, vulkend::csf::v11::Attribute>(
                mem, as_nr, t, res_words, strict_emu, table_cache, &tbl, &pending_attrs);
            break;
        }
        if (!ok) return false;
        out_tables->push_back(std::move(tbl));
    }

    if (table_cache && table_cache->out_attr_buf_tables_mask) {
        *table_cache->out_attr_buf_tables_mask = 0ULL;
    }
    if (table_cache && table_cache->out_attr_buf_entries) {
        table_cache->out_attr_buf_entries->clear();
    }
    for (const auto &pa : pending_attrs) {
        if (table_cache && table_cache->out_attr_buf_tables_mask && pa.buf_table < 64u) {
            *table_cache->out_attr_buf_tables_mask |= (1ULL << pa.buf_table);
        }
        if (table_cache && table_cache->out_attr_buf_entries &&
            pa.buf_table < 64u && pa.buf_index < 0xFFFFu) {
            table_cache->out_attr_buf_entries->push_back(
                (static_cast<uint32_t>(pa.buf_table) << 16) | static_cast<uint32_t>(pa.buf_index));
        }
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
        if (buf_va == 0 && pa.attr_type == 5u && pa.table_idx < out_tables->size()) {
            /* Attribute Type 5 (1D Primitive Index Buffer) with no backing buffer:
             * non-indexed draw synthesizes vertex_id = prim_id * stride + offset. */
            SrtTextureDesc td{};
            td.table_idx = pa.table_idx;
            td.entry_idx = pa.entry_idx;
            td.plane_va = static_cast<uint64_t>(static_cast<uint32_t>(pa.offset));
            td.surface_bytes = 0u;
            td.row_stride = pa.stride;
            td.bpp = 4u;
            td.fmt22 = pa.format;
            td.cvt_desc = pa.format | (4u << 24);
            td.is_attr = true;
            td.is_synth_prim_idx = true;
            td.attr_freq = pa.freq;
            td.attr_div_r = pa.div_r;
            td.attr_div_e = pa.div_e;
            td.attr_div_d = pa.div_d;
            (*out_tables)[pa.table_idx].textures.push_back(td);
            continue;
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
    if (table_cache && table_cache->out_attr_buf_entries &&
        table_cache->out_attr_buf_entries->size() > 1u) {
        auto &v = *table_cache->out_attr_buf_entries;
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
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
            if (!td.is_synth_prim_idx && (td.plane_va == 0 || td.surface_bytes == 0)) continue;
            const uint32_t mali_fmt = (td.fmt22 >> 12) & 0xFFu;
            const bool is_srgb = ((td.fmt22 >> 20) & 1u) != 0u;
            const bool is_raw = (mali_fmt <= 4u) || (mali_fmt == 8u) || (mali_fmt == 9u) || (mali_fmt == 10u);
            uint32_t unpack_mode = 0u;
            bool is_int_fmt = false;
            if (!is_raw) {
                vulkend_format_info_t fi{};
                if (vulkend_lookup_mali_format(static_cast<uint16_t>(mali_fmt), is_srgb, &fi) == VULKEND_FAULT_NONE) {
                    switch (fi.vk_format) {
                        case VK_FORMAT_R8_UNORM:
                        case VK_FORMAT_R8G8_UNORM:
                        case VK_FORMAT_R8G8B8_UNORM:
                        case VK_FORMAT_R8G8B8A8_UNORM:
                        case VK_FORMAT_R8_SRGB:
                        case VK_FORMAT_R8G8_SRGB:
                        case VK_FORMAT_R8G8B8_SRGB:
                        case VK_FORMAT_R8G8B8A8_SRGB:
                            unpack_mode = 1u;
                            break;
                        case VK_FORMAT_R8_UINT:
                        case VK_FORMAT_R8G8_UINT:
                        case VK_FORMAT_R8G8B8_UINT:
                        case VK_FORMAT_R8G8B8A8_UINT:
                        case VK_FORMAT_S8_UINT:
                            unpack_mode = 2u;
                            is_int_fmt = true;
                            break;
                        case VK_FORMAT_R16_UINT:
                        case VK_FORMAT_R16G16_UINT:
                        case VK_FORMAT_R16G16B16_UINT:
                        case VK_FORMAT_R16G16B16A16_UINT:
                            unpack_mode = 3u;
                            is_int_fmt = true;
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
                        case VK_FORMAT_D16_UNORM:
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
                            is_int_fmt = true;
                            break;
                        case VK_FORMAT_R16_SINT:
                        case VK_FORMAT_R16G16_SINT:
                        case VK_FORMAT_R16G16B16_SINT:
                        case VK_FORMAT_R16G16B16A16_SINT:
                            unpack_mode = 9u;
                            is_int_fmt = true;
                            break;
                        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
                            unpack_mode = 10u;
                            break;
                        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
                        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
                            unpack_mode = 11u;
                            break;
                        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
                        case VK_FORMAT_A2R10G10B10_UINT_PACK32:
                            unpack_mode = 12u;
                            is_int_fmt = true;
                            break;
                        case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
                            unpack_mode = 13u;
                            break;
                        case VK_FORMAT_R5G6B5_UNORM_PACK16:
                        case VK_FORMAT_B5G6R5_UNORM_PACK16:
                            unpack_mode = 14u;
                            break;
                        case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
                        case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
                            unpack_mode = 15u;
                            break;
                        case VK_FORMAT_R32_UINT:
                        case VK_FORMAT_R32G32_UINT:
                        case VK_FORMAT_R32G32B32_UINT:
                        case VK_FORMAT_R32G32B32A32_UINT:
                        case VK_FORMAT_R32_SINT:
                        case VK_FORMAT_R32G32_SINT:
                        case VK_FORMAT_R32G32B32_SINT:
                        case VK_FORMAT_R32G32B32A32_SINT:
                            unpack_mode = 0u;
                            is_int_fmt = true;
                            break;
                        case VK_FORMAT_R32_SFLOAT:
                        case VK_FORMAT_R32G32_SFLOAT:
                        case VK_FORMAT_R32G32B32_SFLOAT:
                        case VK_FORMAT_R32G32B32A32_SFLOAT:
                        case VK_FORMAT_D32_SFLOAT:
                            unpack_mode = 0u;
                            break;
                        default: {
                            static uint64_t s_warned_fmts[8] = {};
                            const uint32_t fmt_u = static_cast<uint32_t>(fi.vk_format);
                            if (fmt_u < 512u) {
                                const uint64_t bit = 1ULL << (fmt_u & 63u);
                                if ((s_warned_fmts[fmt_u >> 6] & bit) == 0u) {
                                    s_warned_fmts[fmt_u >> 6] |= bit;
                                    std::fprintf(stderr,
                                                 "[vulkend_desc] WARN: unhandled BDA tex unpack vk_format=%u mali_fmt=0x%x (using raw mode 0)\n",
                                                 fmt_u, static_cast<unsigned>(mali_fmt));
                                }
                            }
                            unpack_mode = 0u;
                            break;
                        }
                    }
                }
            }
            /* Synthetic cvt_desc layout (bit 23 = 1 distinguishes from guest Internal Conversion):
             * [31:28] unpack_mode (0..15), [27:24] bpp - 1 (0..15), [23] synthetic=1,
             * [22] is_raw, [21:0] original Mali fmt22. */
            const uint32_t cvt_with_mode =
                ((unpack_mode & 0xFu) << 28) |
                (((td.bpp > 0u ? (td.bpp - 1u) : 0u) & 0xFu) << 24) |
                (1u << 23) |
                (is_raw ? (1u << 22) : 0u) |
                (td.fmt22 & 0x003FFFFFu);
            auto swz4 = [](uint32_t r, uint32_t g, uint32_t b, uint32_t a) -> uint32_t {
                return r | (g << 3u) | (b << 6u) | (a << 9u);
            };
            auto mali_rgb_order_to_swz12 = [&](uint32_t order) -> uint32_t {
                /* Maps Mali Pixel Format RGB Component Order (specs/csf/v11.xml) to 12-bit swizzle. */
                switch (order & 0xFFu) {
                    case 0u:   return swz4(0u, 1u, 2u, 3u); // RGBA
                    case 2u:   return swz4(1u, 0u, 2u, 3u); // GRBA
                    case 4u:   return swz4(2u, 1u, 0u, 3u); // BGRA
                    case 8u:   return swz4(3u, 0u, 1u, 2u); // ARGB
                    case 10u:  return swz4(3u, 1u, 0u, 2u); // AGRB
                    case 12u:  return swz4(3u, 2u, 1u, 0u); // ABGR
                    case 16u:  return swz4(0u, 1u, 2u, 5u); // RGB1
                    case 18u:  return swz4(1u, 0u, 2u, 5u); // GRB1
                    case 20u:  return swz4(2u, 1u, 0u, 5u); // BGR1
                    case 24u:  return swz4(5u, 0u, 1u, 2u); // 1RGB
                    case 26u:  return swz4(5u, 1u, 0u, 2u); // 1GRB
                    case 28u:  return swz4(5u, 2u, 1u, 0u); // 1BGR
                    case 226u: return swz4(0u, 0u, 0u, 0u); // RRRR
                    case 227u: return swz4(0u, 0u, 0u, 5u); // RRR1
                    case 228u: return swz4(0u, 0u, 0u, 3u); // RRRA
                    case 229u: return swz4(4u, 4u, 4u, 3u); // 000A
                    case 230u: return swz4(4u, 4u, 4u, 5u); // 0001
                    case 231u: return swz4(4u, 4u, 4u, 4u); // 0000
                    case 240u: return swz4(0u, 4u, 4u, 4u); // R000
                    case 242u: return swz4(0u, 2u, 1u, 3u); // RBGA
                    default:   return swz4(0u, 1u, 2u, 3u); // RGBA fallback
                }
            };
            const uint32_t base_fmt_swz = mali_rgb_order_to_swz12(td.fmt22 & 0xFFu);
            const uint32_t view_swz = td.swizzle & 0xFFFu;
            uint32_t eff_swz = 0x688u;
            bool swz_valid = false;
            if (!td.is_attr && !is_raw) {
                uint32_t composed = 0u;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const uint32_t vs = (view_swz >> (c * 3u)) & 7u;
                    const uint32_t mapped = (vs <= 3u) ? ((base_fmt_swz >> (vs * 3u)) & 7u) : vs;
                    composed |= (mapped << (c * 3u));
                }
                eff_swz = composed;
                swz_valid = (eff_swz != 0x688u);
            }
            auto emit_dir_entry = [&](uint32_t mip_idx, uint64_t p_va, uint32_t p_w, uint32_t p_h,
                                      uint32_t p_depth, uint32_t p_row_stride, uint32_t p_slice_stride,
                                      bool p_is_u, bool p_is_64k, uint32_t p_mip_levels) {
                const uint32_t flags = (p_is_u ? 1u : 0u) |
                                       (is_raw ? 2u : 0u) |
                                       ((unpack_mode & 0xFu) << 2) |
                                       (is_int_fmt ? 0x40u : 0u);
                const uint32_t key32 = (mip_idx == 0u)
                    ? ((key_ns_bits & 0xC0000000u) |
                       ((td.table_idx & 0x3Fu) << 24) |
                       (td.entry_idx & 0xFFFFFFu))
                    : ((key_ns_bits & 0xC0000000u) |
                       ((td.table_idx & 0x3Fu) << 24) |
                       ((mip_idx & 0xFu) << 20) |
                       (td.entry_idx & 0xFFFFFu));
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
                if (target_bucket >= VULKEND_TEX_DIR_MAX_ENTRIES) return;
                const uint32_t base_slot = target_bucket * VULKEND_TEX_DIR_SLOTS_PER_ENTRY;
                tex_slots[base_slot + 0u].guest_vpn =
                    (1ULL << 63) |
                    (static_cast<uint64_t>(flags & 0x7Fu) << 56) |
                    (static_cast<uint64_t>(td.bpp & 0xFFu) << 48) |
                    (static_cast<uint64_t>(td.log2_samples & 7u) << 43) |
                    (static_cast<uint64_t>(td.tex_dim & 7u) << 40) |
                    static_cast<uint64_t>(key32);
                tex_slots[base_slot + 0u].host_bda = p_va;
                tex_slots[base_slot + 1u].guest_vpn =
                    (static_cast<uint64_t>(p_h) << 32) | static_cast<uint64_t>(p_w);
                tex_slots[base_slot + 1u].host_bda =
                    (static_cast<uint64_t>(cvt_with_mode) << 32) | static_cast<uint64_t>(p_row_stride);
                const uint32_t max_z = std::max<uint32_t>(1u, std::max<uint32_t>(p_depth, td.array_size))
                                       << (td.log2_samples & 7u);
                tex_slots[base_slot + 2u].guest_vpn =
                    (static_cast<uint64_t>(max_z) << 32) | static_cast<uint64_t>(p_slice_stride);
                tex_slots[base_slot + 2u].host_bda =
                    static_cast<uint64_t>(p_mip_levels & 0x1Fu) |
                    (is_srgb ? (1ULL << 5) : 0ULL) |
                    (swz_valid ? (1ULL << 6) : 0ULL) |
                    (p_is_64k ? (1ULL << 7) : 0ULL) |
                    (static_cast<uint64_t>(eff_swz & 0xFFFu) << 8) |
                    (td.is_synth_prim_idx ? (1ULL << 20) : 0ULL);
            };
            emit_dir_entry(0u, td.plane_va, td.width, td.height, td.depth,
                           td.row_stride, td.slice_stride, td.is_u_interleaved, td.is_interleaved_64k,
                           std::max(1u, td.mip_levels));
            for (size_t mi = 0; mi < td.extra_mips.size() && mi < 15u; ++mi) {
                const auto &sm = td.extra_mips[mi];
                if (sm.plane_va == 0 || sm.surface_bytes == 0) continue;
                emit_dir_entry(static_cast<uint32_t>(mi + 1u), sm.plane_va, sm.width, sm.height,
                               sm.depth, sm.row_stride, sm.slice_stride, sm.is_u_interleaved, sm.is_interleaved_64k,
                               std::max(1u, td.mip_levels));
            }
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
            const uint32_t srgb_ovr_bit = sd.srgb_override ? 1u : 0u;
            const uint32_t linear_bit = (!sd.min_nearest || !sd.mag_nearest) ? 1u : 0u;
            const uint32_t norm_bit = sd.normalized ? 1u : 0u;
            const uint32_t cmp_func_bits = sd.compare_func & 0x7u;
            samp_slots[target_bucket].guest_vpn =
                (1ULL << 63) |
                (static_cast<uint64_t>(cmp_func_bits) << 45) |
                (static_cast<uint64_t>(srgb_ovr_bit) << 44) |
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
