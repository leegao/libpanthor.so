# `valhall2spirv` Subproject

Standalone Valhall-to-SPIR-V translator library consumed by `panthor_host_runtime` (`third_party/csf_emu/valhall_exec.c`).

## Swapping In an External `valhall2spirv` Project

You can replace this subproject in either of two ways without modifying `panthor_ko` or `mali_kbase_ko`:

1. **CMake Drop-In Replacement (Build-Time):**
   Pass `-DVALHALL2SPIRV_DIR=/path/to/your/valhall2spirv` when configuring CMake. Your external `CMakeLists.txt` simply needs to export a `valhall2spirv` library target providing `<valhall_to_spirv.h>` (`valhall_to_spirv_translate` and `valhall_to_spirv_free`).
2. **Runtime Callback Override:**
   Call `valhall_to_spirv_set_backend(my_translate_fn)` at startup to route all `valhall_to_spirv_translate()` calls to an external translator library.
