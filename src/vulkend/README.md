# `src/vulkend` — Host Vulkan Execution Backend (DES-5)

`src/vulkend` (`libvulkend.a`) is the standalone host Vulkan execution backend for `libpanthor`. It decodes Mali Valhall CSF `v10–v14` descriptors, translates guest LPAE memory safely through an opaque page-table callback, and executes compute and graphics workloads on a private host Vulkan ICD (defaulting to Mesa Lavapipe `libvulkan_lvp.so` via `dlopen`).

## 1. Directory Layout & Architectural Invariants

```text
src/vulkend/
├── include/vulkend/          # Public C11 headers (vulkend.h, vulkend_mem.h, vulkend_faults.h,
│                             # vulkend_graphics.h, vulkend_shader_provider.h)
├── generated/                # Auto-generated from specs/csf/v10..v14.xml (tools/gen_csf_descriptors.py)
├── src/
│   ├── valhall_csf_gpu/      # Hardware emulation: CSF v10-v14 decode, 2D SRT, 256-word FAU,
│   │                         # LPAE memory & BDA radix table, 100+ formats, Morton/AFBC, faults
│   └── runtime/              # Host Vulkan runtime: direct dlopen Lavapipe, timeline frame arena,
│                             # dynamic rendering / legacy renderpass, PSO & shader LRU cache,
│                             # async command batching, lockstep differential oracle
└── tests/                    # Standalone C++20 unit & lockstep suites (release-safe CHECK())
```

**Enforced Invariants (verified on every checkpoint):**
1. **Zero `valhall2spirv` dependencies:** `src/vulkend/` has no CMake, `#include`, or link dependency on `valhall2spirv` or `valhall2vulkan`. All shader translation and direct software execution plug in through `vulkend_shader_provider_ops_t` (`docs/Valhall2Spirv_Provider_ABI.md`).
2. **Zero raw GPU-VA dereferences:** No `reinterpret_cast<void*>(gpu_va)` exists anywhere in `src/vulkend/src/`. Every guest read/write routes through `vulkend_mem_read()` / `vulkend_mem_write()` with `VULKEND_ACCESS_{READ,WRITE,EXEC}` checks and kernel `MMU_IRQ` fault propagation.
3. **Private ICD Loading:** `vulkend` loads `libvulkan_lvp.so` directly via `dlopen(..., RTLD_NOW | RTLD_LOCAL)` and `vk_icdGetInstanceProcAddr` so it never recurses into `LD_PRELOAD=libpanthor_emu.so` or `libmali_kbase_emu.so`.
4. **Release-Safe Tests:** Every test uses `CHECK(...)` macros (never side-effecting `assert(...)`) and passes under `-DCMAKE_BUILD_TYPE=Release`.

## 2. Execution Modes (`vulkend_exec_mode_t`)

- `VULKEND_MODE_VULKAN_ONLY` (`0`): Executes translated SPIR-V on the host Vulkan ICD (Lavapipe).
- `VULKEND_MODE_NTERP_ONLY` (`1`): Routes execution directly to a registered software provider (`src/nterp`).
- `VULKEND_MODE_LOCKSTEP_DIFF` (`2`): Executes both Lavapipe and `src/nterp` on identical inputs and performs byte/ULP comparison across SSBOs and render targets (`lockstep_checks` / `lockstep_diffs`).
- `VULKEND_MODE_DET_NOISE` (`3`): Deterministic noise fill for bring-up and fault-injection diagnostics.

## 3. Host Vulkan Device Quirks (`VulkendHostQuirks`)

Because `src/vulkend` targets Mesa Lavapipe in headless CI containers as well as desktop GPU ICDs (via `VULKEND_HOST_ICD`), the runtime probes host physical-device extensions and limits at `vulkend_device_create()` time and applies the following compatibility quirks automatically:

| Quirk / Capability | Host Probe Condition | Runtime Behavior |
| :--- | :--- | :--- |
| **`has_dynamic_rendering`** | `VK_KHR_dynamic_rendering` (or Vulkan 1.3 core) absent, or `cfg->force_legacy_renderpass == true` | Automatically falls back to cached `VkRenderPass` + `VkFramebuffer` creation (`stats.legacy_renderpass_draws`). |
| **`has_external_memory_host`** | `VK_EXT_external_memory_host` available & guest LPAE pages contiguous + aligned to `minImportedHostPointerAlignment` | Uses Path A zero-copy `VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT` import (`stats.ext_mem_host_imports`); otherwise falls back transparently to Path B dirty-range staging shadow buffers. |
| **`has_index_type_uint8`** | `VK_EXT_index_type_uint8` absent | Widens 8-bit Mali index buffers to `uint16_t` in the transient frame arena before `vkCmdBindIndexBuffer`. |
| **`has_timeline_semaphore`** | `VK_KHR_timeline_semaphore` / Vulkan 1.2 core | Drives O(1) ring-buffered frame arena reclamation (`vulkend_arena_alloc`) and async command batching (`V7`); falls back to `VkFence` when unavailable. |
| **`min_storage_buffer_offset_alignment`** | `VkPhysicalDeviceLimits::minStorageBufferOffsetAlignment` | Rounds every transient arena sub-allocation up to host alignment so Lavapipe validation layers never report misaligned SSBO/UBO bindings. |
| **Loader Recursion Guard** | `LD_PRELOAD` contains `libpanthor_emu.so` or `libmali_kbase_emu.so` | Bypasses `libvulkan.so.1` entirely by calling `vk_icdGetInstanceProcAddr` directly on `VULKEND_HOST_ICD` (default `/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so`). |

## 4. Building & Testing

```bash
# Build libvulkend.a and all unit/lockstep tests (Release, -j2)
cmake --build build -j2

# Check CSF v10-v14 descriptor codegen drift (0 diffs required)
python3 tools/gen_csf_descriptors.py --check

# Run all src/vulkend CTests against Lavapipe
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
  ctest --test-dir build -R "vulkend|csf_descriptors" --output-on-failure -j2
```

## 5. Related Documentation

- `docs/Unified_CSF_Dispatch_Router_Design.md` (DES-1): Live CSF routing between `src/nterp` and `src/vulkend`.
- `docs/Valhall2Spirv_Provider_ABI.md` (DES-4): `vulkend_shader_provider_ops_t` C11 ABI specification.
- `docs/Vulkend_Nterp_Roadmap.md`: Phases `V0–V8` / `N0–N8` acceptance criteria and convergence status.
