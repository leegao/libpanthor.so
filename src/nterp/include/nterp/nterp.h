#pragma once
#include "nterp_isa_tables_gen.h"
#include "nterp_decode_gen.h"

namespace nterp {

// Convenience helper: returns human-readable fault name.
inline const char* nterp_fault_name(NterpFault f) noexcept {
    switch (f) {
        case NTERP_FAULT_NONE: return "NONE";
        case NTERP_FAULT_INSTR_INVALID_ENC: return "INSTR_INVALID_ENC";
        case NTERP_FAULT_INSTR_INVALID_PC: return "INSTR_INVALID_PC";
        case NTERP_FAULT_MMU_TRANSLATION: return "MMU_TRANSLATION";
        case NTERP_FAULT_MMU_PERMISSION: return "MMU_PERMISSION";
        case NTERP_FAULT_DATA_INVALID: return "DATA_INVALID";
        case NTERP_FAULT_KABOOM: return "KABOOM";
        default: return "UNKNOWN";
    }
}

} // namespace nterp
