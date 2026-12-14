#pragma once

#include "vulkend/vulkend_shader_provider.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace v2s {

enum class SpvValidateStatus {
    Ok = 0,
    InvalidSpirv = 1,
    SkippedNotFound = 2,
    SpawnError = 3,
};

struct SpvValidateReport {
    SpvValidateStatus status = SpvValidateStatus::Ok;
    std::string validator_path;
    std::string validator_stderr;
    std::string disassembly;
};

/**
 * Resolves the path to an executable in SPIRV-Tools (e.g. "spirv-val" or "spirv-dis")
 * by searching SPIRV_TOOLS_BIN_DIR, PATH, and build_env/tools/spirv-tools/bin/.
 * Returns empty string if not found.
 */
std::string find_spirv_tool(const char *tool_name);

/**
 * Validates a SPIR-V binary out-of-process via `posix_spawn` running
 * `spirv-val --target-env vulkan1.3 -` over stdin/stderr pipes (zero temp files).
 *
 * If spirv-val is not found, emits a warning via `diag_sink` (if provided) and
 * returns SpvValidateStatus::SkippedNotFound.
 *
 * On validation failure, invokes `spirv-dis --no-color -` (if available) to
 * attach human-readable SPIR-V disassembly plus `valhall_pc_bytes` context.
 */
SpvValidateReport validate_spirv_out_of_process(
    const uint32_t *words,
    size_t word_count,
    const vulkend_diagnostics_sink_t *diag_sink = nullptr,
    uint32_t valhall_pc_bytes = 0u);

}  // namespace v2s
