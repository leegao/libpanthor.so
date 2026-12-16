#include "vulkend_csf_internal.h"
#include "vulkend_csf_v10_v14_gen.h"

#include <algorithm>

namespace vulkend::gpu {

namespace {

template <typename ResourceT, typename BufferT>
bool unpack_one_srt_table(struct vulkend_mem *mem,
                          uint32_t as_nr,
                          uint32_t table_idx,
                          const uint32_t *res_words,
                          SrtTable *out_tbl) {
    ResourceT res = ResourceT::unpack(res_words);
    out_tbl->table_idx = table_idx;
    out_tbl->address = res.address;
    out_tbl->size_bytes = res.size;
    out_tbl->contains_descriptors = res.contains_descriptors;

    if (!res.contains_descriptors || res.address == 0 || res.size == 0) {
        return true;
    }

    uint32_t desc_bytes = BufferT::kBytes;
    uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(res.size / desc_bytes, 64u));
    for (uint32_t entry_idx = 0; entry_idx < count; ++entry_idx) {
        uint32_t buf_words[8] = {};
        uint64_t entry_va = res.address + static_cast<uint64_t>(entry_idx) * desc_bytes;
        if (!vulkend_mem_read(mem, as_nr, entry_va, buf_words, desc_bytes, VULKEND_ACCESS_READ).ok) {
            return false;
        }
        const uint32_t desc_type = buf_words[0] & 0xFu;
        /* Mali Descriptor Type 2 = Texture, 9 = Buffer, 0 = Null */
        if (desc_type == 0u) {
            continue;
        }
        if (desc_type == 2u) {
            const uint32_t tex_dim = (buf_words[0] >> 4) & 7u;
            const uint32_t fmt22 = (buf_words[0] >> 10) & 0x3FFFFFu;
            const uint32_t tw = (buf_words[1] & 0xFFFFu) + 1u;
            const uint32_t th = ((buf_words[1] >> 16) & 0xFFFFu) + 1u;
            const uint32_t tarr = (buf_words[6] & 0xFFFFu) + 1u;
            const uint32_t tdepth = (buf_words[7] & 0xFFFFu) + 1u;
            const uint32_t tlevels = ((buf_words[2] >> 16) & 0x1Fu) + 1u;
            const uint32_t tsamples = 1u << ((buf_words[3] >> 13) & 7u);
            const uint64_t surfaces_va = (static_cast<uint64_t>(buf_words[5]) << 32) | buf_words[4];
            uint32_t plane[8] = {};
            bool decoded_ok = false;
            if (surfaces_va != 0 && (tex_dim == 1u || tex_dim == 2u) && tw <= 8192u && th <= 8192u &&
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
                const uint64_t surf_bytes = is_u
                    ? static_cast<uint64_t>((th + 15u) / 16u) * eff_stride
                    : static_cast<uint64_t>(th) * eff_stride;
                if (plane_va != 0 && surf_bytes > 0 && surf_bytes <= (64ULL << 20)) {
                    SrtTextureDesc td{};
                    td.table_idx = table_idx;
                    td.entry_idx = entry_idx;
                    td.plane_va = plane_va;
                    td.surface_bytes = surf_bytes;
                    td.width = tw;
                    td.height = th;
                    td.row_stride = eff_stride;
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
                    const uint32_t mf = (fmt22 >> 12) & 0xFFu;
                    const bool raw_clump = (mf <= 4u) || (mf == 8u) || (mf == 9u) || (mf == 10u);
                    td.unsupported_tex = ((tex_dim != 2u && !(tex_dim == 1u && raw_clump)) || (!raw_clump && (is_u || is_afbc) && (tw <= 1u || th <= 1u)) || tdepth > 1u || tarr > 1u || tlevels > 1u || tsamples > 1u);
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
            ok = unpack_one_srt_table<vulkend::csf::v10::Resource, vulkend::csf::v10::Buffer>(
                mem, as_nr, t, res_words, &tbl);
            break;
        case 12:
            ok = unpack_one_srt_table<vulkend::csf::v12::Resource, vulkend::csf::v12::Buffer>(
                mem, as_nr, t, res_words, &tbl);
            break;
        case 13:
            ok = unpack_one_srt_table<vulkend::csf::v13::Resource, vulkend::csf::v13::Buffer>(
                mem, as_nr, t, res_words, &tbl);
            break;
        case 14:
            ok = unpack_one_srt_table<vulkend::csf::v14::Resource, vulkend::csf::v14::Buffer>(
                mem, as_nr, t, res_words, &tbl);
            break;
        case 11:
        default:
            ok = unpack_one_srt_table<vulkend::csf::v11::Resource, vulkend::csf::v11::Buffer>(
                mem, as_nr, t, res_words, &tbl);
            break;
        }
        if (!ok) return false;
        out_tables->push_back(std::move(tbl));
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

} // namespace vulkend::gpu
