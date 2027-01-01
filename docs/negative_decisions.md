# Negative Decisions, Reverted Experiments & Ruled-Out Hypotheses (`vulkend` & `valhall2spirv`)

This document catalogs **reverted experiments, rejected designs, deprioritized optimizations, disabled-by-default features, and disproven debugging dead-ends** recorded across `docs/Milestones.md`, `docs/Checkpoint-v167.md`–`docs/Checkpoint-v222.md`, and `docs/*_debugging.md`. Its purpose is to prevent re-implementing known regressions or re-running disproven hypotheses.

---

## 1. `vulkend` Runtime — Reverted, Rejected & Deprioritized Decisions

### 1.1 Naive GPU-Only MSAA-RT → `2D_ARRAY` Extract Without Gen-Reuse or Lazy D2H (v220 P4.3 — Reverted)
- **Source:** `docs/Checkpoint-v220.md` (§2.3), `docs/Checkpoint-v221.md` (§2)
- **What was tried:** Copying dirty resident 4× layered-MSAA color RTs (`~31.8 MB` at 1080p) on the GPU into a `2D_ARRAY` texture (`msaa_extract -> scratch -> vkCmdCopyImage -> dst_arr`) while `flush_external` still ran full D2H readbacks later in the frame.
- **Measured result (`mycard|panvk`, LVP 26.2.4):**
  - Initial prototype (double-extracted): `31.33 s -> 54.30 s` (**+22.97 s**).
  - Refined with `msaa_extracted_valid` (`msaa_def_ext` `75 -> 1`): `31.33 s -> 43.24 s` (**+11.91 s**), because on CPU Lavapipe, GPU-to-GPU tiled image copies execute on the CPU, replacing one 32 MB copy with **two** 32 MB copies (`scratch -> dst_arr` + `dst_arr/rt -> rb.buffer`).
- **Decision / Rule:** Reverted in v220. Only succeeded in v221+v222 once paired with (a) generation-stamped zero-redraw `vkCmdCopyImageToBuffer` reuse (`P4.3b`, `-9.96 s`) and (b) `VULKEND_FLUSH_SYNC_LAZY_MSAA` skipping `msaa_layered` D2H on CSF `SYNC_SET` (`P8.2`, `-20.43 s`). Never add an extra GPU-to-GPU copy on CPU Lavapipe unless it eliminates a full D2H+H2D round-trip or reuses the extracted surface directly.

### 1.2 Adaptive Timeline Spin Backoff (`VULKEND_TIMELINE_SPIN_BACKOFF=true` — Reverted in v153 P5.0a)
- **Source:** `docs/Milestones.md` (Checkpoint v153, L1507–1508)
- **What was tried:** Defaulting `VULKEND_TIMELINE_SPIN_BACKOFF=true` in `vulkend_runtime.cpp` to reduce spin-poll CPU usage.
- **Measured result (Host AMD RADV A/B `2005` vs `2006`):** Regressed **-64 FPS** on VK and **-85 FPS** on DX11 by doubling kernel `vkWaitSemaphores` fallbacks (`388 -> 796` VK, `444 -> 645` DX11) and *increasing* `wait_timeline_value` CPU share (`16.87% -> 23.06%` VK, `20.34% -> 27.80%` DX11).
- **Decision / Rule:** Reverted default to `false` (fixed cadence) and superseded by zero-syscall coherent GPU-marker timeline mailbox polling (`P6.3`, `VULKEND_TIMELINE_MARKER_POLL=1`).

### 1.3 SRDT Cold-Miss Caching / Parsing Optimization (Deprioritized in v221)
- **Source:** `docs/Checkpoint-v221.md` (§1.3)
- **What was considered:** Optimizing `srdt_miss_cold` (`2,190–3,649` cold misses per sample on `mycard` / `going_under`).
- **Measured result (CI v220 profiles `53141737287`, `53141772028`, `53141793969`):** `srdt_parse = 0.00 ms` across all three profiled runs.
- **Decision / Rule:** Deprioritized permanently unless a future workload shows non-trivial `srdt_parse` time; zero wall-time ROI.

### 1.4 `VULKEND_WRITE_WATCH` Default-ON (Disabled by Default in v125+)
- **Source:** `docs/Milestones.md` (L1134)
- **What was tried:** Enabling `mprotect`/SIGSEGV write-watch tracking by default on UMA guest buffers/textures.
- **Failure mode:** Triggered live Arm DDK `valhall2spirv` hangs and AMD RADV `mmu_notifier` evictions when arming addresses inside `imported_slabs_`.
- **Decision / Rule:** Default `VULKEND_WRITE_WATCH=0` (opt-in only), and never arm addresses inside `imported_slabs_`.

### 1.5 Unchecked `VK_IMAGE_TILING_LINEAR` + `DMA_BUF` (`VULKEND_WSI_ZEROCOPY`) on All 2D Images (Fixed/Restricted)
- **Source:** `docs/Milestones.md` (L1130)
- **What failed:** `VULKEND_WSI_ZEROCOPY=true` was dead on Lavapipe (`has_ext_mem_dmabuf_ == false`) but activated unchecked linear+DMA-BUF allocation on RADV for every 2D color RT/texture, defeating optimal tiling/DCC.
- **Related (`VULKEND_LINEAR_UMA_RT=1` vs `0`):** Host RADV A/B (`2138`, `2210` in `docs/Milestones.md` L1517, L1530) proved `VULKEND_LINEAR_UMA_RT=0` (RADV Optimal + DCC) cuts DX11 `gfx_pass` in **half** (`154.0 -> 77.7 µs`) and VK `gfx_pass` `173.6 -> 104.1 µs` (`1,850 FPS` DX11 record). Linear UMA RTs should never be forced when Optimal+DCC is available.

### 1.6 `VULKEND_HOST_PRESENT_DRAIN_CSF=1` Naive Implementation (v165 Regression Root-Caused in v166)
- **Source:** `docs/Milestones.md` (Checkpoint v166, L1672–1675)
- **What regressed:** Enabling `DRAIN_CSF=1` initially dropped RADV FPS from `2,118 -> 1,839` (VK) and `2,253 -> 1,748` (DX11) for three reasons:
  1. `slot_coalesceable` omitted `direct_hp_sc[i]`, breaking DX11 5-draw swapchain coalescing (`coalesced_draws` `64,029 -> 8,548`).
  2. `host_present_submit()` opened a second empty `flush_present` batch just for `COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR` + `present_sem`.
  3. `!has_cs_work && has_wait_sync` WSI submits polluted `g_pending_drain_fences[]`, doubling drain handles.
- **Decision / Rule:** Fixed via `P9.1g-1/2/3` (direct-RT coalescing, arm-and-piggyback present collapse, CS-work-only drain recording). Never add an extra empty batch for WSI transitions.

### 1.7 `VULKEND_BDA_FAULT_LOG` Default-ON (Flipped to Default-OFF)
- **Source:** `docs/going_under_perf_52724393087.md` (§3, L169–171)
- **What was tried:** Leaving `VULKEND_BDA_FAULT_LOG` enabled by default in SPIR-V codegen.
- **Why rejected:** Injected `OpAtomicIAdd` fault-feedback barriers into every BDA shader across CI, inflating LLVM JIT compile time and runtime overhead.
- **Decision / Rule:** Default OFF (`0`); opt-in via `VULKEND_BDA_FAULT_LOG=1` (enabled explicitly in `test_valhall2spirv_m4_mem.cpp`).

### 1.8 `exec_compute` Unbounded UMA Mark & Barrier-Only Flushes Without Closing `batch_` (Reverted in `spiritfall`)
- **Source:** `docs/spiritfall_debugging.md` (§4.3 L129–130, §7.5 L247)
- **What was tried:**
  1. Calling `mark_uma_write_unbounded_locked()` on every `use_async && !do_lockstep` `exec_compute` (reverted): still dropped sprite layers (`MAE=57.72–115.20`), proving `flush_surfaces=false, wait_gpu=true` is insufficient when dirty resident surfaces must be visible to CPU reads.
  2. Emitting only `emit_host_read_barrier_locked(batch_.cmd)` without flushing `batch_` after `4,194,304`-thread compute dispatches (`0x85814d73e6ebf099`): still dropped 3 `2048×2048` sprite atlases (`diag_8581e.png`), proving the bug was the open `batch_.cmd` boundary rather than a missing memory barrier.
- **Decision / Rule:** Large async compute dispatches (`total_threads >= 1,048,576`) must commit `batch_` immediately to a `FrameSlot` (`flush_batch_locked(..., FlushReason::kCompute)`).

### 1.9 Routing Small 1-Thread Compute Shaders to `valhall2spirv` on Lavapipe (Rejected in `going_under|ddk`)
- **Source:** `docs/going_under_ddk_r54p3_debugging.md` (§4.6, L95)
- **What was tried:** Setting `PANTHOR_NTERP_SMALL_COMPUTE_MAX_THREADS=0` and `MIN_BYTES=12000` to force small 1-thread compute shaders through `valhall2spirv` instead of `nterp`.
- **Measured result:** Timed out at `182 s` in Lavapipe LLVM JIT during state load.
- **Decision / Rule:** Keep tiny/1-thread compute dispatches routed to `nterp` unless `nterp` lacks a required instruction or feature.

### 1.10 Forcing `can_batch_gfx = false` Under `PANTHOR_DUMP_PASSES_MODE=full` Without Preserving Resident DS
- **Source:** `docs/what_the_golf_debugging.md` (§0 L9, §1.B L19–21)
- **What failed:** Disabling graphics batching purely to dump pass pixels forced depth-only D2H readbacks on `resident_ds`, silently corrupting stencil state and regressing `what_the_golf` Frame 1 from `MAE=0.0649` to `MAE=1.1624` (`25,952` spurious white pixels).
- **Decision / Rule:** Always preserve `keep_resident_ds_for_dump` so diagnostic pass dumping never alters depth/stencil residency semantics.

### 1.11 Watchdog Armed in `__attribute__((constructor))` & Wall-Clock Trigger & `ABORT=0` Default (Fixed in v221–v222)
- **Source:** `docs/Checkpoint-v221.md` (§1.2), `docs/Checkpoint-v222.md` (§1, §2.1)
- **What failed:**
  1. Spawning `kbase_hang_watchdog_main` in a library constructor caused non-GPU parent wrapper processes inheriting `LD_PRELOAD` to spawn duplicate watchdog threads.
  2. Defaulting `KBASE_HANG_WATCHDOG_ABORT=0` caused hung CI runs (`53141965729`) to dump stacks and reset `elapsed = 0` in an infinite 180s loop until GitHub Actions killed the entire workflow.
  3. Triggering on total wall-clock `elapsed >= g_hang_wd_sec` instead of `idle_sec >= g_hang_wd_sec` falsely aborted healthy 115s `going_under|ddk` runs at 60s while `idle=1s`.
- **Decision / Rule:** Arm lazily on `/dev/mali0` open, default `ABORT=1`, and trigger strictly on true `idle_sec` across `ioctls + db0 + user_db_mmio + wq_exec`.

---

## 2. `valhall2spirv` Compiler — Reverted, Rejected & Prohibited Codegen Approaches

### 2.1 64-Case Flat `OpSwitch` for Dynamic Texture/Sampler Indexing (Rejected in v214)
- **Source:** `docs/Checkpoint-v214_correctness.md` (§3.2, L90–94)
- **What was tried:** Replacing dynamic `OpAccessChain` indices in `VhTexLower::emit_sample_helper` with a 64-case flat `OpSwitch` (`tex 0..15 × samp 0..3`) to work around Mesa 22.3.6 Lavapipe's separate-sampler indexing bug.
- **Failure mode:** Passed all 5 unit probes in `test_valhall2spirv_m5_gfx_tex`, but crashed `going_under` with `SIGSEGV (rc=-11)` during Lavapipe shader compilation: Vulkan drivers inline helpers at every call site, expanding a 16-tap FXAA/bloom shader to `16 × 64 = 1,024` `OpImageSample` NIR nodes and overflowing Mesa 22.3.6's NIR/gallivm stack.
- **Decision / Rule:** Rejected completely. Replaced by `vulkend_state.cpp` paired-sampler mirroring (`bound_samplers[td.slot] = orig_samplers[td.paired_sampler_slot]`) gated strictly on `is_mesa_22_llvmpipe_`. Never emit large `OpSwitch` fan-outs inside texture helpers that drivers inline per tap.

### 2.2 Naive `host_plane_va` Hoisting Out of `fn_sample_texel_bda` (`opt3` — Reverted)
- **Source:** `docs/going_under_perf_52724393087.md` (§2, L166–168)
- **What was tried:** Hoisting `translate(ts_ent.plane_va)` out of `fn_sample_texel_bda` to avoid per-tap BDA page-table lookups.
- **Measured result:** Cut `llvm_draw_s` `1.59×–1.96×` on standalone shader microbenchmarks (`2.361s -> 1.207s`), **but crashed `going_under`** immediately after `VULKEND_GFX_ROUTE fbd=0x7fff4b877c9f draws=5` (even though all `.spv` passed `spirv-val`) because multi-page guest textures can span **non-contiguous** 4 KiB host pages.
- **Decision / Rule:** Reverted `host_va_translated`. Never hoist base-VA translation across pixels/texels unless the texture is explicitly verified to reside in a single contiguous host backing range (BO base+size fast path).

### 2.3 Per-Word `emit_ssbo_load_bytes()` Loop in `lower_ld_pka` (v205 Regression — Replaced in v206)
- **Source:** `docs/Checkpoint-v206.md` (§2.1, L27–39)
- **What failed:** Calling `emit_ssbo_load_bytes(binding, byte_off + w*4, 4)` four separate times for a 128-bit `LD_PKA.i128` caused a **+14.0% SPIR-V size** and **+49.2% `OpSelect`** regression (`8 OpLoad`s + `8 OpSelect`s even for compile-time aligned constants).
- **Decision / Rule:** Replaced by `emit_ssbo_load_vec()` with a compile-time constant aligned fast path (`0 OpSelect`s) and hoisted dynamic word-index math.

### 2.4 Unconditional `force_bda_hook` Fallback in `vh_mem_lower.cpp:242-244` (Removed in v210)
- **Source:** `docs/Checkpoint-v210.md` (§3, L103–115)
- **What failed:** Gating `vh_structurize.cpp:2091` alone failed `test_v210_pure_alu_skips_bda_under_gpu_desc_walk` because `vh_mem_lower.cpp:242-244` unconditionally set `res.uses_bda = true` whenever `force_bda_hook && used_ssbo_mask == 0 && !uses_wls && !uses_tls` — forcing `PhysicalStorageBuffer64` + BDA helpers on shaders with **zero** memory instructions.
- **Decision / Rule:** Removed lines 242–244; `uses_bda` must be driven strictly by actual memory/texture/attribute instructions encountered in the stage-aware scan (extended in v220 P6.1).

### 2.5 Clearing `mem_scan.uses_bda` Without Guarding IDVS `STORE` BDA Fallback (v208 Regression — Fixed in `e2294ce`)
- **Source:** `docs/spiritfall_debugging.md` (§8.1, L269–273)
- **What failed:** When `direct_zero_bda` cleared `mem_scan.uses_bda = false`, `fn_bda_translate_` and `t_ptr_psb_u32_` remained `0`, but `vh_mem_lower.cpp` still emitted the non-IDVS BDA fallback branch (`OpFunctionCall 0`, `OpConvertUToPtr 0`), failing `spirv-val` and dropping UI batches (`MAE=1.5269`).
- **Decision / Rule:** Whenever an optimization clears `uses_bda` (or lazily omits BDA helpers as in v220 P6.1), every fallback branch referencing `fn_bda_translate_` or `t_ptr_psb_u32_` must explicitly guard on `scan_.uses_bda && fn_bda_translate_.valid()`.

### 2.6 Naive 12-Bit RT Writeback Swizzle Without Narrow-Format Trailing-Lane Normalization (v192 Regression — Fixed in v193)
- **Source:** `docs/Checkpoint-v193.md` (§1, L13, L76)
- **What failed:** Applying Mali's raw 12-bit RT writeback swizzle `0xa88` `(R, G, B, ONE)` directly in the fragment shader for 3-channel `B10G11R11_UFLOAT_PACK32` overwrote `A_shader` with `1.0` *before* Vulkan fixed-function alpha blending, breaking alpha-blended particles/lighting.
- **Decision / Rule:** Normalize trailing lanes outside the format's channel count (e.g., `0xa88 -> 0x688` identity for 3-channel `B10G11R11`) via `vulkend_effective_shader_rt_swizzle()` so Vulkan blending sees the true shader alpha.

### 2.7 Unconditional `OpCapability Geometry` Emission for `r57`/`r58` Built-Ins (Fixed in v198)
- **Source:** `docs/Checkpoint-v198.md` (L42)
- **What failed:** Emitting `OpCapability Geometry` / `gl_PrimitiveID` whenever `r57` or `r58` appeared in a shader was invalid because Valhall's register allocator freely reuses `r57`/`r58` as general-purpose scratch registers in shaders that never read `gl_PrimitiveID` or `gl_FrontFacing`.
- **Decision / Rule:** Only emit `BuiltIn PrimitiveId` / `FrontFacing` when actually live-in as system values, never from arbitrary scratch register usage.

### 2.8 Naive Shadow-Location Mirroring Without Guarding Unwritten `vary_priv_words_[62..63]` (v216 Intermediate Regression)
- **Source:** `docs/Checkpoint-v216_correctness.md` (L98–109)
- **What failed:** First draft of mixed `Flat` + `Smooth` Location 0 → Location 31 shadow mirroring fixed DDK-vs-PanVK MAE (`0.3007 -> 0.1028`) but broke two instanced discs because the VS flush unconditionally wrote unwritten `vary_priv_words_[62..63]` as `(0, 0, 0.0, 1.0)`, clobbering Location 31.
- **Decision / Rule:** Only flush shadow Location 31 when the corresponding varying words were actually written by the vertex shader.

### 2.9 SPIR-V `Dref <op> Ds` Shadow Compare Operand Order (Inverted in `going_under`)
- **Source:** `docs/going_under_panvk_rootcause.md` (§4.8, L97), `docs/going_under_panvk_debugging.md` (§4.3)
- **What failed:** First implementation of `OpImageSampleDrefExplicitLod` / shadow compare used SPIR-V's `Dref <op> Ds` order instead of Mali's `texel_depth <op> dref`, producing the exact binary complement (`mean 215.54` vs `39.45`) of the reference shadow mask.
- **Decision / Rule:** Always invert non-symmetric compare operators when mapping Mali's `texel <op> dref` to Vulkan/SPIR-V's `dref <op> texel`.

### 2.10 All-or-Nothing `frag_use_bda_tex` & Unoutlined Multi-Call BDA Helpers (Documented Anti-Patterns for v223)
- **Source:** `docs/going_under_perf_52724393087.md` (§1 L161–165), `docs/Checkpoint-v222.md` (§2.4)
- **Measured scaling cliff:**
  - `fn_tex_single_bda` scales **superlinearly** in Lavapipe LLVM JIT: 1 copy = `0.499 s`, 9 copies = `4.244 s` (**8.5× slower**).
  - In `kinny`, `0xadbe234626d8e112` (compute, 440 B → 62.6 KB, 145.6× bloat) calls `fn_sample_texel_bda` (778 lines) + `fn_st_cvt_bda` (575 lines) + `fn_tex_dir_lookup` (314 lines) 8× each = **14,071 est. post-inlining lines** across 2.09M threads.
  - In `kinny`, `0xa1a20a45b2d6bafb` (32 B, 4 Valhall insns) bloats **18×** (`478 -> 8,643 words`) when `frag_use_bda_tex=true`.
- **Decision / Rule:** Do not keep adding monolithic BDA helper call sites; v223 must pursue native compute texture staging / compact format-specialized helpers (P8.1) and per-slot `tex_bda_mask` hybrid lowering (P6.2).


### 2.9 10-Way `OpSwitch` on `pmode` Inside Inlined `emit_st_cvt_bda_body` (v223)
- **Tried:** Replacing the unconditional 10-mode `OpSelect` pixel-packing cascade in `valhall2spirv/src/lower/vh_mem_lower.cpp` (`emit_st_cvt_bda_body`) with a structured 10-way `OpSwitch` + 9-predecessor `OpPhi` on `pmode`, to avoid evaluating unused packing modes per texel in `kinny` compute shader `0xadbe234626d8e112` (which calls `ST_CVT` 8 times per thread across 2.09M threads).
- **Result:** Passed `spirv-val` and unit tests (`test_valhall2spirv_m4_mem`, `test_valhall2spirv_m5_gfx_tex`), but **severely regressed Lavapipe 26.2.4**: batch-62 `SLOW_WAIT` jumped from `6,276.9 ms` to `19,580.1 ms` (`3.12×` worse) and the 4-frame `kinny|panvk` replay hit the `180 s` timeout (vs `30.67 s` with branchless `OpSelect`).
- **Root Cause:** Mesa NIR aggressively inlines `__vh_st_cvt_bda` across all 8 call sites, multiplying the 10-case `OpSwitch` into 80+ basic blocks and 160+ CFG edges; in `llvmpipe`'s 8-wide SIMD backend, each divergent/switch block adds LLVM compile-time blowup and execution-mask push/pop overhead, whereas branchless `OpSelect` vectorizes into straight-line AVX2 ALU in a single basic block.
- **Decision / Rule:** Do **not** replace branchless `OpSelect` format-packing chains with runtime `OpSwitch` inside frequently-called SPIR-V helpers. Reduce `0xadbe234626d8e112` overhead via compile-time/dispatch-time constant specialization of `cvt`/`pmode` or native image-store staging instead.

---

## 3. Ruled-Out Debugging Hypotheses & Measurement Traps (Do Not Repeat)

| Area | Hypothesis / Pitfall | Evidence That Ruled It Out | Source |
| :--- | :--- | :--- | :--- |
| **LVP Control Parity** | `spiritfall_gameplay` (`panvk`) `R`/`G` quantization (`MAE=0.8010`) was a `TEX_DUAL` / `VhTexLower` bug | Exact match to `lin_to_srgb(k/255)` from `llvmpipe` AoS `unorm8` sampling; `GALLIVM_PERF=no_aos_sampling` was set on control replay but omitted on emulated replay | `docs/spiritfall_debugging.md` §8.2, `docs/Checkpoint-v189.md` |
| **Mesa 22.3.6 / LLVM 15** | `aio_dx11_planet` 1,080-pixel horizon arc (`MAE` `0.38%`) was a `valhall2spirv` `FEXP`/`FLOGD` bug | Proven Mesa 22.3.6 / LLVM 15 Lavapipe quirk (`-qNaN` from `FRSQ`, SPIR-V UB on `Log2(x<=0)`, `ORD` `fcmp`); guarded explicitly in v182 | `docs/Checkpoint-v182.md` |
| **v208 `going_under` `MAE=47.79`** | Blamed `5d4f085` (`VULKEND_AFBC_FAST_ENCODE`, native `LD_ATTR_IMM`, `emit_bitcast` folding, `rgb_order 227/240`) | All toggles gave `MAE=0.000000` vs base; true regression was `9bef03a` (v206 multi-texture Set 2 + `vk_cmp` bit-swap + `HIT_BO_GEN` coherency) | `docs/going_under_panvk_debugging.md` §2–§3 |
| **Single-Bug Assumption** | Fixing `vk_cmp` moved `MAE` `47.79 -> 53.43`, looking like a regression | Visual + ratio check proved Bug #1 fixed hue corruption, exposing a pure `0.550×` linear scale from Bug #2 (`HIT_BO_GEN`) | `docs/going_under_panvk_debugging.md` §3.D |
| **Parallel `going_under` Replays** | Running 4 `gfxrecon-replay` processes concurrently in sandbox | OOM-killed (~3.7–4.0 GB RSS each on Lavapipe). Always run `going_under` replays strictly sequentially | `docs/going_under_panvk_debugging.md` §3.B |
| **DDK `going_under` Timeout** | Assumed shader `0x2662a90fb7e0302e` hung inside execution | `gh_run.log` proved `0x2662a90fb7e0302e` finished in `2.75 s` (`rc=0`); real root cause was `kbase_backend_time_init` (v211) + async KCPU doorbell drop (v222) | `docs/Checkpoint-v210.md` §4, `docs/Checkpoint-v211.md`, `docs/Checkpoint-v222.md` |
| **PanVK `going_under` F1–F4 Drift** | Suspected `valhall2spirv` drift on skinned character sleeve (`96.2%` of `|err| > 10` pixels on F4) | PanVK lacks `VK_EXT_transform_feedback` (`vkCmdBeginTransformFeedbackEXT` is a no-op in `gfxrecon-replay --remove-unsupported`) | `docs/Checkpoint-v213_correctness.md` RC-3, `docs/Checkpoint-v215_correctness.md` |
| **`going_under` RADV Timing** | Comparing `spv_dump` vs `spv_dump_after` with warm Mesa disk cache; setting `PANTHOR_VULKEND_HOST_ICD` instead of `VULKEND_HOST_ICD` | Warm cache skewed compile timings (use `MESA_SHADER_CACHE_DISABLE=1` / cold bench); wrong env var silently fell back to Lavapipe (`10005_0000`) | `docs/going_under_panvk_rootcause.md` §4.7, §6.4 |
| **`starvaders` DDK 180° Hue Shift** | Suspected `VULKEND_GPU_DETILE`, `RESIDENT_BUDGET_MB`, `DIRECT_DESC_FASTPATH`, `spv_legalize_layer`, or R/B channel swap | All toggles gave identical broken frame; lockstep agreed to `max_delta=1`; both `valhall2spirv` and `nterp` dropped `insn.swz[0]` on `FLUSH.f32` | `docs/starvaders_debugging.md` §1 |
| **`going_under` `PANTHOR_DUMP_PASSES=1`** | Thought `PANTHOR_DUMP_PASSES=1 PANTHOR_DUMP_PASSES_DIR=$OUT` dumped 0 passes | `PANTHOR_DUMP_PASSES` itself takes the output directory path, so it had been writing to `./1/` | `docs/going_under_panvk_rootcause.md` §4.5 |
| **`B10G11R11` & `gpu_idvs` Innocence** | Suspected `B10G11R11` MSAA/resolve (v203) or `PANTHOR_NATIVE_GPU_IDVS` (v188) | Standalone probes + `PANTHOR_NATIVE_GPU_IDVS=1` vs `0` produced bit-exact `MAE=0.0000` | `docs/Checkpoint-v188.md`, `docs/Checkpoint-v203.md` |

* **going_under** - The 0.11 MAE is caused by the ddk_r54p3-compiled pass_0917 motion-blur binary (0x8634c703990e9f3e) itself diverging from panvk's Mesa-compiled shader (0xf6916a8c8c64b6a5) — not by a valhall2spirv translation bug (and all three upstream inputs match panvk: pass_0916 HDR scene MAE=0.000000, pass_0915 34×19 tile-max velocity 0/646, pass_0905 R/G velocity identical at raw(856, 1164..1167)).
* **starvaders** (docs/starvaders_panvk_debugging.md) - Why Valhall (PanVK & DDK r54p3) differs from LVP/RADV — and why VALHALL2SPIRV_STRICT_FP=1 didn't change anything:
  - This is not a bug in libpanthor_emu, valhall2spirv, PanVK, or DDK r54p3. The Max err = 169.0 (and ~0.6% pixels > 2) comes from the classic GLSL pseudo-random hash pattern:

```glsl
fract(sin(dot(i, k)) * 43758.5453)
```

  - used by Starvaders' procedural Heat and Doom liquid-bar fragment shaders, combined with a hard alpha cutoff (discard).
  - The Valhall guest compilers lower sin(x) to FSIN_TABLE.u6 / FCOS_TABLE.u6 (64-entry table at π/32 steps) plus a 2nd-order Taylor reconstruction (t = fma(x, 2/π, 786432.0), k = t - 786432.0, r = fma(k, -π/2, x), S + r·C - 0.5·r²·S), matching nterp_softfloat.cpp and vh_combinators.cpp (and verified by test_nterp_softfloat_alu.cpp).
  - That sin(x) approximation is accurate to ~5.55e-5 on typical dot(i, vec2(12.9898, 78.233)) inputs — well within spec — but multiplying by 43758.5453 amplifies 5.55e-5 to ~2.43, completely decorrelating the fract() lattice values:
    - max |sin_ref - sin_ddk| = 5.55e-5
    - fract(sin * 43758.5453): mean_diff = 0.260, max_diff = 0.894 (e.g. (1,0): 0.9217 → 0.1214, (0,2): 0.0271 → 0.9021).
  - PanVK and DDK r54p3 also differ from each other inside the same two bars for the same reason: minor mul+add/fma/f16 intermediate rounding differences before the × 43758.5453 amplification.
  - Replaying Frame 1 locally with VALHALL2SPIRV_STRICT_FP=1 produced the exact same MAE = 0.0703, Max err = 169.0 against RADV control, confirming it originates from the Valhall sin() lowering itself rather than valhall2spirv fast-math flags.
