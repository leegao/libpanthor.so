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
        BufferT b = BufferT::unpack(buf_words);
        /* Mali Descriptor Type 9 = Buffer, 0 = Null */
        if (b.type == 0u) {
            continue;
        }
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
