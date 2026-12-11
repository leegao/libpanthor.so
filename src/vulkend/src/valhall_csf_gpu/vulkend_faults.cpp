#include "vulkend_csf_internal.h"

extern "C" uint32_t vulkend_encode_as_faultstatus(vulkend_fault_kind_t kind,
                                                  uint32_t lpae_level,
                                                  vulkend_fault_access_t access) {
    uint32_t level = lpae_level & 0x3u;
    uint32_t exc = 0;
    if (kind == VULKEND_FAULT_MMU_TRANSLATION) {
        exc = 0xC0u | level;
    } else if (kind == VULKEND_FAULT_MMU_PERMISSION) {
        exc = 0xC8u | level;
    } else if (kind == VULKEND_FAULT_DATA_INVALID) {
        exc = 0x58u;
    } else if (kind == VULKEND_FAULT_INSTR_INVALID_ENC) {
        exc = 0x50u;
    }
    return exc | ((static_cast<uint32_t>(access) & 0x3u) << 8);
}

namespace vulkend::gpu {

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
                 const char *detail) {
    (void)mem;
    if (!cb) {
        return;
    }
    vulkend_fault_info_t info{};
    info.kind = kind;
    info.access = access;
    info.as_nr = as_nr;
    info.as_faultstatus = vulkend_encode_as_faultstatus(kind, lpae_level, access);
    info.fault_va = fault_va;
    info.csi_slot = csi_slot;
    info.pc_offset = pc_offset;
    info.detail = detail;
    cb(&info, cb_user);
}

} // namespace vulkend::gpu
