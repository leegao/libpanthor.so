# libpanthor.so
Usespace (lifted) emulated panthor.ko  "kernel" module for testing/compatibility testing

> **TODO**: Re-enable the on-disk shader caches by default once `valhall2spirv` and `vulkend` shader lifting stabilize. Currently both `~/.cache/libpanthor/shadercache.bin` (`VALHALL2SPIRV_CACHE_ENABLE=1` / `VALHALL2SPIRV_CACHE_DISABLE=0`) and `vulkend`'s `.spvc` disk cache (`VULKEND_SPV_DISK_CACHE=1`) default to **off** so stale lifted SPIR-V cannot mask lowering fixes.

```bash
PANTHOR_EXEC_BACKEND=valhall2spirv \
PANTHOR_EXEC_DEBUG=1 \
VULKEND_HOST_ICD=/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so \
MALI_EMU_LOG_LEVEL=trace \
MALI_EMU_UNWIND_ON_ERROR=1 \
PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1 \
VK_ICD_FILENAMES=third_party/prebuilts/vulkan_panfrost/headed/panfrost_devenv_icd.x86_64.json \
PANTHOR_EMU_FW_DIR="$PWD/firmware" \
LD_PRELOAD="$PWD/build/libpanthor_emu.so" \
vulkaninfo
```

---

```bash
DDK_DIR="$PWD/third_party/prebuilts/ddk_r54p3_vulkan_icd"

PANTHOR_EXEC_BACKEND=valhall2spirv \
PANTHOR_EXEC_DEBUG=3 \
VULKEND_HOST_ICD=/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so \
LD_LIBRARY_PATH="$DDK_DIR" \
MALI_VULKAN_ICD_AUTO_BOOTSTRAP=1 \
MALI_VULKAN_ICD_DDK_SO="$DDK_DIR/libGLES_mali.so" \
MALI_SO_DEBUG_FLAGS=15 \
MALI_KBASE_STUB_TRACE=1 \
MALI_BIONIC_LOGCAT=1 \
MALI_AOT_ICD_LOG=1 \
MALI_EMU_LOG_LEVEL=trace \
MALI_EMU_UNWIND_ON_ERROR=1 \
KBASE_EMU_DEBUG=1 \
VK_ICD_FILENAMES="$DDK_DIR/mali_google_r54p3_icd_kbase_direct.x86_64.json" \
LD_PRELOAD="$PWD/build/mali_kbase_ko/libmali_kbase_emu.so" \
vulkaninfo
```

```bash
DDK_DIR="$PWD/third_party/prebuilts/ddk_r54p3_vulkan_icd"

VK_ADD_IMPLICIT_LAYER_PATH="$PWD/build/tools/wsi_host_present_layer" \
VULKEND_WSI_HOST_PRESENT=1 \
PANTHOR_EXEC_BACKEND=valhall2spirv \
VULKEND_HOST_ICD=/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so \
LD_LIBRARY_PATH="$DDK_DIR" \
MALI_VULKAN_ICD_AUTO_BOOTSTRAP=1 \
MALI_VULKAN_ICD_DDK_SO="$DDK_DIR/libGLES_mali.so" \
VK_ICD_FILENAMES="$DDK_DIR/mali_google_r54p3_icd_kbase_direct.x86_64.json" \
LD_PRELOAD="$PWD/build/mali_kbase_ko/libmali_kbase_emu.so" \
vkcube
```

---

```bash
export PANTHOR_EXEC_BACKEND=valhall2spirv
export PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=0
export VULKEND_HOST_ICD=/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so

python3 -B tools/run_vk_cts_headless.py --build-dir build --icd both --out-json cts_out.json
```

---

```bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json   # use lvp_icd.x86_64.json on Debian Bookworm
export PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=0

# Lanes A (compute/ALU), B (graphics/fragment), and C (SPIR-V graphics) via the unified runner
python3 tools/fuzzer/py/run_local_fuzzer.py --lane=all --seconds=300 --out-dir=triage_local

# Replay a single saved bucket
python3 tools/fuzzer/py/run_local_fuzzer.py --lane=replay --bucket=triage_local/lane_a/bucket_<hash>

# Shrink a saved failure
python3 tools/fuzzer/py/shrink_failure.py --mode=valhall --bin=triage_local/lane_a/bucket_<hash>/guest_shader.bin --state=triage_local/lane_a/bucket_<hash>/initial_state.bin --out-dir=shrunk_lane_a
```

---

```bash
VULKEND_HOST_ICD=/usr/share/vulkan/icd.d/radeon_icd.json \
VULKEND_PROFILE=2 \
VULKEND_TRACE_JSON=/tmp/v117_radv_panvk_trace.json \
VULKEND_DEMAND_D2H=1 \
VULKEND_SPV_DISK_CACHE=1 \
WSI_NOOP_EXPORT_DMABUF=1 \
python3 tools/panthor_run.py --icd panvk --host radv --wsi noop -- \
  vkcube --wsi display --c 1000
python3 tools/analyze_vulkend_trace.py --trace /tmp/v117_radv_panvk_trace.json

# 2. Verify 8A warm-cache speedup (re-run same command and compare shader_lift_ms)
# Expected: cold shader_lift_ms drops to ~0.0 ms on second run.

# 3. Compare local RADV bench against pinned Lavapipe baseline
python3 tools/profile_suite.py bench --build-dir build --out-dir /tmp/prof_radv_v117 --frames 10 --draws 32
python3 tools/profile_suite.py compare docs/lavapipe_baseline_v117.json /tmp/prof_radv_v117/profile_report.json
```

---

```bash
cmake --build build -j$(nproc)

VULKEND_HOST_ICD=/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so \
  python3 -B tools/profile_suite.py bench --out /tmp/radv_v121
cp /tmp/radv_v121/profile_report.json docs/radv_baseline_v121.json

python3 -B tools/profile_suite.py compare docs/radv_baseline_v121.json /tmp/radv_next/profile_report.json \
  --threshold-pct 15 --fail-on-regression
```

---

### AIO-Graphics-Test Benchmarks (RADV)

Build in `Release` mode first (default CMake build type is unoptimized `-O0`):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target panthor_emu -j$(nproc)
```

Run `--cube vk` / `--cube dx11` (omit `VULKEND_TRACE_JSON` when measuring FPS; `VULKEND_PROFILE=2` only prints end-of-run summary counters):

```bash
# Vulkan cube (5 s benchmark)
VULKEND_UNCAPPED=1 VULKEND_HOST_ICD=auto VULKEND_PROFILE=2 \
VULKEND_FAST_UMA_DESC=1 VULKEND_ASYNC_UMA_WRITES=1 \
./tools/run_dxvk_app.sh ~/Downloads/AIO-Graphics-Test-64bit-2.4.0.exe \
  --cube vk --bench 5 --autoclose 1

# D3D11 cube (5 s benchmark)
VULKEND_UNCAPPED=1 VULKEND_HOST_ICD=auto VULKEND_PROFILE=2 \
VULKEND_FAST_UMA_DESC=1 VULKEND_ASYNC_UMA_WRITES=1 \
./tools/run_dxvk_app.sh ~/Downloads/AIO-Graphics-Test-64bit-2.4.0.exe \
  --cube dx11 --bench 5 --autoclose 1
```

Results are written to `AIO Results/Benchmark/AIO-Graphics-Test_bench_Vulkan.txt`, `AIO Results/Benchmark/AIO-Graphics-Test_bench_D3D11 Cube.txt`, and `AIO Results/Benchmark/AIO-Graphics-Test_bench.csv`.

#### Lifted DDK r54p3 ICD

Note: DDK r54p3 ICD's `vkQueuePresentKHR` is a no-op stub, so `tools/run_dxvk_app.sh` enables `VULKEND_WSI_HOST_PRESENT=1` by default when `PANTHOR_DRIVER=ddk_r54p3`:

```bash
cmake --build build --target mali_kbase_emu VkLayer_panthor_wsi_host_present -j$(nproc)

PANTHOR_DRIVER=ddk_r54p3 \
./tools/run_dxvk_app.sh ~/Downloads/AIO-Graphics-Test-64bit.exe

PANTHOR_DRIVER=ddk_r54p3 \
./tools/run_dxvk_app.sh ~/Downloads/AIO-Graphics-Test-64bit.exe --cube dx11

PANTHOR_DRIVER=ddk_r54p3 \
VULKEND_UNCAPPED=1 VULKEND_HOST_ICD=auto VULKEND_PROFILE=2 \
./tools/run_dxvk_app.sh ~/Downloads/AIO-Graphics-Test-64bit.exe \
  --cube dx11 --bench 5 --autoclose 1
```

---

```bash
# After committing (rebuild + fresh profiles, traces, raw RADV, and zip)
./tools/make_profile_bundle.sh --build

# Reuse current build/libpanthor_emu.so
./tools/make_profile_bundle.sh

# Faster run skipping raw RADV re-benchmarks
./tools/make_profile_bundle.sh --build --skip-raw
```

Steady State profiling from a gfxrecon

```bash
python3 tools/gfxrecord/fps.py --profile --host radv --frames 15 gfxr/son_radv_f12_100f.gfxr
```

---

NOTE: Going under's remaining gaps are due to lack of VK_EXT_transform_feedback on panvk
