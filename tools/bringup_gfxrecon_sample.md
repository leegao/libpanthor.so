# GFXReconstruct Sample Bring-Up & CI Debugging Guide

This guide covers how to:
1. Capture a new `.gfxr` trace (native Vulkan or Wine/DXVK) and verify it locally.
2. Onboard the sample into [`.github/workflows/vkcube_gfxrecon_panvk.yml`](../.github/workflows/vkcube_gfxrecon_panvk.yml).
3. Package screenshots, diff reports, and logs from the latest CI runs on `origin`.
4. Debug divergences from the packaged bundle (e.g., inside a remote agent sandbox).

---

## 1. Prerequisites

Provision the GFXReconstruct prebuilt (and upstream/driver prebuilts if replaying locally):

```bash
python3 tools/setup_prebuilts.py --only gfxreconstruct --strict
# For local PanVK / DDK r54p3 replay:
python3 tools/setup_prebuilts.py --only upstream --strict
python3 tools/setup_prebuilts.py --only vulkan_panfrost --strict   # or ddk_r54p3
```

Key paths:
- Binaries: `third_party/prebuilts/gfxreconstruct/bin/{gfxrecon-info,gfxrecon-replay}`
- Capture layer: `third_party/prebuilts/gfxreconstruct/share/vulkan/explicit_layer.d/VkLayer_gfxreconstruct.json`
- Layer library: `third_party/prebuilts/gfxreconstruct/lib/libVkLayer_gfxreconstruct.so`

> **Note:** `VkLayer_gfxreconstruct.json` uses a relative `library_path`, so always include `third_party/prebuilts/gfxreconstruct/lib` in `LD_LIBRARY_PATH`.

---

## 2. Capturing a New `.gfxr` Sample

### Recommended: `tools/gfxrecord/record.py`

[`tools/gfxrecord/record.py`](gfxrecord/record.py) wraps Wine/DXVK (or native Vulkan executables), captures into a timestamped temp dir (preventing Wine's `explorer.exe` from overwriting the trace), picks the largest `.gfxr`, and **runs `gfxrecon-optimize` by default** (`--no-optimize` to skip, `--keep-raw` to keep both):

```bash
# Record 5 frames starting at frame 2000 on Lavapipe (default):
python3 tools/gfxrecord/record.py /path/to/game.exe \
  --icd lvp --frame 2000 --frame-count 5

# Record 5 frames at frame 2000 on the host hardware ICD (e.g. RADV) with Unity windowed flags:
python3 tools/gfxrecord/record.py ~/Games/Spiritfall/Spiritfall.exe \
  --icd host --frame 2000 --frame-count 5 --dxvk-frame-rate 60 --windowed 1280x720

# Interactive capture: press F12 in-game to record 5 frames:
python3 tools/gfxrecord/record.py /path/to/game.exe \
  --icd host --f12 --frame-count 5

# Skip optimization or keep raw alongside optimized:
python3 tools/gfxrecord/record.py /path/to/game.exe --icd lvp --frame 2000 --keep-raw
python3 tools/gfxrecord/record.py /path/to/game.exe --icd lvp --frame 2000 --no-optimize
```

Pass `--dry-run` or `--print-env` to inspect the exact command and environment variables before launching. See [`tools/gfxrecord/README.md`](gfxrecord/README.md) for all options.

### Manual Capture: Native Vulkan app (e.g. `vkcube`)

```bash
GFX_DIR="$PWD/third_party/prebuilts/gfxreconstruct"
CAP_DIR="$(mktemp -d /tmp/gfxrecon_cap.XXXXXX)"

env \
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  VK_LOADER_LAYERS_DISABLE='~implicit~' \
  VK_ADD_LAYER_PATH="$GFX_DIR/share/vulkan/explicit_layer.d" \
  LD_LIBRARY_PATH="$GFX_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  VK_INSTANCE_LAYERS=VK_LAYER_LUNARG_gfxreconstruct \
  GFXRECON_CAPTURE_FILE="$CAP_DIR/capture.gfxr" \
  GFXRECON_CAPTURE_FILE_TIMESTAMP=true \
  GFXRECON_CAPTURE_COMPRESSION_TYPE=LZ4 \
  GFXRECON_CAPTURE_FRAMES=1-5 \
  timeout 20 vkcube
```

### Wine / DXVK app (e.g. `AIO-Graphics-Test-64bit-2.4.0.exe`)

Always capture into a temporary directory with **`GFXRECON_CAPTURE_FILE_TIMESTAMP=true`**. Wine spawns `C:\windows\system32\explorer.exe`, which otherwise overwrites `capture.gfxr` and leaves a broken trace (`Skipping unrecognized file block ... / File did not contain any frames`).

```bash
GFX_DIR="$PWD/third_party/prebuilts/gfxreconstruct"
CAP_DIR="$(mktemp -d /tmp/aio_scene_cap.XXXXXX)"

env \
  WINEDLLOVERRIDES='d3d11,d3d10core,d3d10,d3d10_1,d3d9,dxgi=n,b' \
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  VK_LOADER_LAYERS_DISABLE='~implicit~' \
  VK_ADD_LAYER_PATH="$GFX_DIR/share/vulkan/explicit_layer.d" \
  LD_LIBRARY_PATH="$GFX_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  VK_INSTANCE_LAYERS=VK_LAYER_LUNARG_gfxreconstruct \
  GFXRECON_CAPTURE_FILE="$CAP_DIR/capture.gfxr" \
  GFXRECON_CAPTURE_FILE_TIMESTAMP=true \
  GFXRECON_CAPTURE_COMPRESSION_TYPE=LZ4 \
  GFXRECON_CAPTURE_FRAMES=1-10 \
  DXVK_LOG_LEVEL=none \
  timeout 25 wine /path/to/AIO-Graphics-Test-64bit-2.4.0.exe --cube dx11 --scene <scene>
```

Pick the largest `.gfxr` file (the app, not `explorer.exe`), copy it to `gfxr/<sample_id>_lvp_frames1-10.gfxr`, and verify it:

```bash
ls -lhS "$CAP_DIR"/capture*.gfxr
LD_LIBRARY_PATH="$GFX_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$GFX_DIR/bin/gfxrecon-info" gfxr/<sample_id>_lvp_frames1-10.gfxr
```

> **Capture ICD note:** `gfxrecon-replay` v1.0.4 can segfault with `--remove-unsupported` when replaying RADV captures on Lavapipe (fixed upstream; `.github/workflows/build_gfxreconstruct_bookworm.yml` tracks `vulkan-sdk-1.4.370.0`). Until the `predownloaded-bundle` tarball is updated, prefer capturing on `lvp_icd.json`.

### Capturing a 10-Frame Mid-Game / Main Menu Sequence

To skip splash screens and loading transitions and capture a 10-frame sequence inside a game's Main Menu, prefer deterministic `GFXRECON_CAPTURE_FRAMES=<start>-<end>` (avoids X11 window focus / recreated-`WID` hotkey issues under Wine/Unity):

1. **Always set `GFXRECON_CAPTURE_FILE_TIMESTAMP=true`** for Wine/DXVK so `explorer.exe` does not overwrite the game's `.gfxr` file.
2. For Unity games, pass `-screen-fullscreen 0 -screen-width 1280 -screen-height 720` for a consistent windowed resolution.
3. Wait until `Finished recording graphics API capture` appears in the log, then terminate Wine cleanly and pick the largest `.gfxr` in `$CAP_DIR`.
4. Verify the captured frame range by replaying on vanilla Lavapipe (`lvp_icd.json`) and inspecting `*_frame_1.png` and `*_frame_10.png`. If it lands on a loading spinner or mid-fade, bump `GFXRECON_CAPTURE_FRAMES` forward (e.g. `300-309` → `1000-1009`).

> **Xwayland / Lavapipe stability note:** Some games (such as *Spiritfall*) can trigger an `Xwayland` `SIGABRT` ~12s into a run under `lvp_icd.json`. If that happens, capture on `radeon_icd.json` with `DXVK_FRAME_RATE=60` (for deterministic frame pacing) and verify cross-ICD replay on `lvp_icd.json` using GFXReconstruct `v1.0.5+` (`third_party/prebuilts/gfxreconstruct`).

Example (*Spiritfall* Main Menu, frames `1000-1009`):

```bash
pkill -9 -x Spiritfall.exe 2>/dev/null || true
pkill -9 -x UnityCrashHandler64.exe 2>/dev/null || true
GFX_DIR="$PWD/third_party/prebuilts/gfxreconstruct"
CAP_DIR="$(mktemp -d /tmp/spiritfall_gfxr_mainmenu.XXXXXX)"

timeout 120 env \
  WINEDLLOVERRIDES='d3d11,d3d10core,d3d10,d3d10_1,d3d9,dxgi=n,b' \
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  VK_LOADER_LAYERS_DISABLE='~implicit~' \
  VK_ADD_LAYER_PATH="$GFX_DIR/share/vulkan/explicit_layer.d" \
  LD_LIBRARY_PATH="$GFX_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  VK_INSTANCE_LAYERS=VK_LAYER_LUNARG_gfxreconstruct \
  GFXRECON_CAPTURE_FILE="$CAP_DIR/spiritfall_mainmenu.gfxr" \
  GFXRECON_CAPTURE_FILE_TIMESTAMP=true \
  GFXRECON_CAPTURE_COMPRESSION_TYPE=LZ4 \
  GFXRECON_CAPTURE_FRAMES=1000-1009 \
  GFXRECON_LOG_LEVEL=info \
  DXVK_FRAME_RATE=60 \
  DXVK_LOG_LEVEL=none \
  wine ~/Games/Spiritfall/Spiritfall.exe -screen-fullscreen 0 -screen-width 1280 -screen-height 720 \
  >"$CAP_DIR/capture.log" 2>&1 &
WINE_PID=$!

for i in $(seq 1 110); do
  grep -q "Finished recording graphics API capture" "$CAP_DIR/capture.log" 2>/dev/null && break
  kill -0 "$WINE_PID" 2>/dev/null || break
  sleep 1
done

kill -9 "$WINE_PID" 2>/dev/null || true
pkill -9 -x Spiritfall.exe 2>/dev/null || true
pkill -9 -x UnityCrashHandler64.exe 2>/dev/null || true
ls -lhS "$CAP_DIR"/*.gfxr
```

For manual interactive captures where you want to press a key once you visually reach a scene, replace `GFXRECON_CAPTURE_FRAMES=...` with:

```bash
GFXRECON_CAPTURE_TRIGGER=F12 \
GFXRECON_CAPTURE_TRIGGER_FRAMES=10
```

> **Note on repository size:** Full-game captures can be large (e.g. `spiritfall_mainmenu_radv_frames1000-1009.gfxr` is ~46 MB compressed with LZ4); keep them local or host externally rather than committing large binaries directly to git history unless intended.

---

## 3. Local Replay & Parity Verification

Build the kernel emulators once:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DPANTHOR_BUILD_KERNEL_EMUS=ON
cmake --build build -j"$(nproc)" --target panthor_emu mali_kbase_emu VkLayer_panthor_spv_legalize
```

### Recommended: `tools/gfxrecord/replay.py` (with automatic triage)

[`tools/gfxrecord/replay.py`](gfxrecord/replay.py) runs a `.gfxr` trace on `panvk-libpanthor` or `ddk_r54p3_google-libmali_kbase` (with `lvp` or `host` as `VULKEND_HOST_ICD` and `valhall2spirv`, `nterp`, or `lockstep` as the backend), exposes common flags from [`docs/config.md`](../docs/config.md), automatically compares against a vanilla LVP control replay, and collates debugging info into `<out-dir>/triage/` (`triage_report.md`, `triage_summary.json`, `first_diff.png`, `repro.sh`, and logs):

```bash
# PanVK + libpanthor_emu (valhall2spirv on LVP)
python3 tools/gfxrecord/replay.py gfxr/aio_dx11_dolphin_lvp_frames1-10.gfxr \
  --driver panvk-libpanthor --host lvp --backend valhall2spirv

# DDK r54p3 + libmali_kbase_emu in lockstep mode with debug diagnostics
python3 tools/gfxrecord/replay.py gfxr/aio_dx11_dolphin_lvp_frames1-10.gfxr \
  --driver ddk_r54p3_google-libmali_kbase --host lvp --backend lockstep \
  --log-level debug --exec-debug 2 --dump-passes --spv-legalize-log

# CPU nterp reference backend on host ICD (skip re-running control if reusing existing dir)
python3 tools/gfxrecord/replay.py gfxr/sample.gfxr \
  --driver panvk-libpanthor --host host --backend nterp \
  --control-dir /path/to/control_screenshots

# Crash/timeout investigation flags from docs/config.md
python3 tools/gfxrecord/replay.py gfxr/sample.gfxr \
  --driver panvk-libpanthor --log-level trace --backtrace all \
  --unwind-on-error --flight-recorder 8192 --trace-json --dump-spv
```

Use `--env KEY=VALUE` (repeatable) for any additional variable listed in [`docs/config.md`](../docs/config.md), or run [`tools/gfxrecord/triage.py`](gfxrecord/triage.py) standalone on an existing replay directory.

### Manual Replay — A. Vanilla Lavapipe control

```bash
GFX_DIR="$PWD/third_party/prebuilts/gfxreconstruct"
TRACE="$PWD/gfxr/aio_dx11_dolphin_lvp_frames1-10.gfxr"
mkdir -p /tmp/gfx_ctrl

LD_LIBRARY_PATH="$GFX_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
VK_LOADER_LAYERS_DISABLE='~implicit~' \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
"$GFX_DIR/bin/gfxrecon-replay" \
  -m rebind --remove-unsupported --swapchain offscreen \
  --screenshots 1-10 --screenshot-dir /tmp/gfx_ctrl \
  --screenshot-format png --screenshot-prefix sample_lvp_control \
  "$TRACE"
```

> **Flag note:** `gfxrecon-replay` v1.0.4 rejects `--screenshots all`; use an explicit numeric range like `1-5` or `1-10`.

### B. PanVK (`libpanthor_emu`)

```bash
mkdir -p /tmp/gfx_panvk
LD_LIBRARY_PATH="$GFX_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
VK_LOADER_LAYERS_DISABLE='~implicit~' \
VULKEND_HOST_ICD=/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so \
PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1 \
VK_ICD_FILENAMES="$PWD/third_party/prebuilts/vulkan_panfrost/headed/panfrost_devenv_icd.x86_64.json" \
PANTHOR_EMU_FW_DIR="$PWD/firmware" \
LD_PRELOAD="$PWD/build/libpanthor_emu.so" \
"$GFX_DIR/bin/gfxrecon-replay" \
  -m rebind --remove-unsupported --swapchain offscreen \
  --screenshots 1-10 --screenshot-dir /tmp/gfx_panvk \
  --screenshot-format png --screenshot-prefix sample_panvk \
  "$TRACE" 2>&1 | tee /tmp/gfx_panvk.log
```

Execution modes (same env vars supported by CI `workflow_dispatch`):
- **`valhall2spirv`** (default): `PANTHOR_EXEC_BACKEND=valhall2spirv PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=0 PANTHOR_VULKEND_LOCKSTEP=0`
- **`nterp`**: `PANTHOR_EXEC_BACKEND=nterp PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=1 PANTHOR_VULKEND_LOCKSTEP=0`
- **`lockstep`**: `PANTHOR_EXEC_BACKEND=valhall2spirv PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=1 PANTHOR_VULKEND_LOCKSTEP=1 PANTHOR_EXEC_DEBUG=2`

### C. DDK r54p3 (`libmali_kbase_emu`)

DDK r54p3 strictly rejects SPIR-V modules that emit `OpConstantComposite` (opcode 44) with specialization-constant operands (an upstream DXVK bug). Enable the explicit `VK_LAYER_PANTHOR_spv_legalize` layer (built by target `VkLayer_panthor_spv_legalize`) when replaying on DDK r54p3 only (both CI and `tools/run_dxvk_app.sh` wire this automatically for `ddk_r54p3`). Set `PANTHOR_SPV_LEGALIZE_LOG=1` to log rewritten modules.

DDK r54p3 also lacks native BCn texture support (returning `size=0` from `vkGetImageMemoryRequirements` on BCn images, which causes `gfxrecon-replay -m rebind` to fail before calling `vkAllocateMemory`), so re-enable `VK_LAYER_BCN_BCnLayer` alongside `VK_LOADER_LAYERS_DISABLE='~implicit~'`.

```bash
DDK_DIR="$PWD/third_party/prebuilts/ddk_r54p3_vulkan_icd"
SPV_LEGALIZE_DIR="$PWD/build/tools/spv_legalize_layer"
mkdir -p /tmp/gfx_ddk
LD_LIBRARY_PATH="$DDK_DIR:$PWD/build/mali_kbase_ko:$GFX_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
VK_LOADER_LAYERS_DISABLE='~implicit~' \
VK_LOADER_LAYERS_ENABLE='VK_LAYER_BCN_BCnLayer' \
ENABLE_BCN_COMPUTE=1 \
VK_ADD_LAYER_PATH="$SPV_LEGALIZE_DIR${VK_ADD_LAYER_PATH:+:$VK_ADD_LAYER_PATH}" \
VK_INSTANCE_LAYERS="VK_LAYER_PANTHOR_spv_legalize${VK_INSTANCE_LAYERS:+:$VK_INSTANCE_LAYERS}" \
MALI_VULKAN_ICD_AUTO_BOOTSTRAP=1 \
MALI_VULKAN_ICD_DDK_SO="$DDK_DIR/libGLES_mali.so" \
VULKEND_HOST_ICD=/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so \
VK_ICD_FILENAMES="$DDK_DIR/mali_google_r54p3_icd_kbase_direct.x86_64.json" \
LD_PRELOAD="$PWD/build/mali_kbase_ko/libmali_kbase_emu.so" \
"$GFX_DIR/bin/gfxrecon-replay" \
  -m rebind --remove-unsupported --swapchain offscreen \
  --screenshots 1-10 --screenshot-dir /tmp/gfx_ddk \
  --screenshot-format png --screenshot-prefix sample_ddk_r54p3 \
  "$TRACE" 2>&1 | tee /tmp/gfx_ddk.log
```

### D. Compare against LVP control

```bash
python3 tools/debugging/gfxrecon_diff.py compare-frames \
  --control-dir /tmp/gfx_ctrl \
  --test-dir /tmp/gfx_panvk \
  --diff-out /tmp/first_diff.png

# Under lockstep mode, extract the first pass/shader divergence:
python3 tools/debugging/gfxrecon_diff.py first-divergence --log /tmp/gfx_panvk.log
```

---

## 4. Onboarding a Sample into CI

1. **Upload the `.gfxr` file** to the `gfxreconstruct-samples` GitHub release:
   ```bash
   gh release upload gfxreconstruct-samples gfxr/<sample_file>.gfxr --clobber
   ```
2. **Edit [`.github/workflows/vkcube_gfxrecon_panvk.yml`](../.github/workflows/vkcube_gfxrecon_panvk.yml)** in **both** jobs (`control` and `gfxrecon-replay`):
   - Add the scalar `<sample_id>` under `strategy.matrix.sample`.
   - Add a matching entry under `strategy.matrix.include`:
     ```yaml
     - sample: <sample_id>
       sample_label: '<Human-Readable Name>'
       sample_file: <sample_file>.gfxr
       sample_frames: '1-10'
     ```
   > Use scalar `sample` IDs in `matrix.include` (GitHub Actions does not match on object keys).
3. **Validate the YAML** before pushing:
   ```bash
   python3 -c "import yaml; yaml.safe_load(open('.github/workflows/vkcube_gfxrecon_panvk.yml')); print('YAML OK')"
   ```
4. **Push** (or trigger `workflow_dispatch` with `exec_mode: lockstep` or `nterp` when diagnosing a bug).

---

## 5. Packaging CI Artifacts & Logs for Debugging

Use [`tools/debugging/package_gfxrecon_ci_artifacts.py`](debugging/package_gfxrecon_ci_artifacts.py) to bundle all screenshots, diff reports, replay logs, and GitHub Actions job logs from **every** run of `.github/workflows/vkcube_gfxrecon_panvk.yml` on the latest `origin/main` commit:

```bash
# Default: packages latest origin/main commit into gfxrecon_ci_<shortsha>.tar.gz
python3 tools/debugging/package_gfxrecon_ci_artifacts.py

# Options:
python3 tools/debugging/package_gfxrecon_ci_artifacts.py \
  --commit <sha> \
  --format zip \
  --output /tmp/gfxrecon_bundle.zip \
  --keep-dir /tmp/gfxrecon_bundle
```

Bundle layout:
```text
gfxrecon_ci_<shortsha>/
├── INDEX.md                      # Summary table of runs, jobs, artifacts, and quick commands
├── manifest.json                 # Machine-readable run/job/artifact metadata
└── runs/
    └── <run_id>_<event>/
        ├── metadata.json         # GitHub Actions run + job metadata
        ├── gh_run.log            # Full Actions console log (unless --no-job-logs)
        └── artifacts/
            ├── gfxrecon-<sample>-lvp-control/
            │   ├── control_screenshots/*.png
            │   └── gfxrecon_replay_<sample>_lvp_control.log
            └── gfxrecon-<sample>-<driver>-screenshots/
                ├── gfxrecon_screenshots/*.png
                ├── gfxrecon_screenshots/*_first_diff.png   # if divergent
                ├── gfxrecon_diff_report_<sample>_<driver>.md
                └── gfxrecon_replay_<sample>_<driver>.log
```

---

## 6. Debugging from the Bundle (e.g. Remote Agent Sandbox)

1. **Extract and read `INDEX.md` first** to see which runs, samples, and drivers failed or diverged:
   ```bash
   tar -xzf gfxrecon_ci_<shortsha>.tar.gz
   cat gfxrecon_ci_<shortsha>/INDEX.md
   ```
2. **Inspect the generated diff reports** (`gfxrecon_diff_report_<sample>_<driver>.md`) and open any `*_first_diff.png` (4× amplified pixel diff vs vanilla LVP control).
3. **Check basic image statistics** (dimensions, black frames, magenta missing textures, SHA-256 across frames):
   ```bash
   python3 tools/debugging/check_image_stats.py <path/to/frame.png>
   ```
4. **Re-run divergence extraction** with stricter or looser thresholds:
   ```bash
   python3 tools/debugging/gfxrecon_diff.py compare-frames \
     --control-dir <run>/artifacts/gfxrecon-<sample>-lvp-control/control_screenshots \
     --test-dir <run>/artifacts/gfxrecon-<sample>-<driver>-screenshots/gfxrecon_screenshots \
     --threshold 1.0 --max-mae 0.5 --diff-out /tmp/diff.png

   python3 tools/debugging/gfxrecon_diff.py first-divergence \
     --log <run>/artifacts/gfxrecon-<sample>-<driver>-screenshots/gfxrecon_replay_<sample>_<driver>.log
   ```
5. **Triage common log signatures**:
   - `VULKEND_GFX_FAIL_EARLY` / `VULKEND_COMPUTE_FAIL_EARLY`: lowering or bridge rejection; re-run CI with `exec_mode=lockstep` or reproduce locally with `PANTHOR_EXEC_DEBUG=2`.
   - `VULKEND_GFX_LOCKSTEP DIFF` / `LOCKSTEP DIFF`: byte-level mismatch between `valhall2spirv` and `nterp` on a specific pass/RT — inspect the preceding `PREPARE_VULKEND` / `tex_stage` lines printed by `first-divergence`.
   - `Skipping memory fill ... not mapped` or `specified memory type index exceeds`: missing `-m rebind` flag on `gfxrecon-replay`.
   - R/B channels swapped (direct MAE much higher than R/B-swapped MAE): check `fmt22 & 0xFF` RGB order swizzle handling in `nterp_csf_gfx.cpp` / `vulkend_descriptors.cpp`.
   - Solid black frame where clear color should appear: check for `ZS_EMIT`-only fragment shaders clobbering `color_out_vars_[rt]` in `valhall2spirv/src/lower/vh_gfx_lower.cpp`.
   - `File did not contain any frames` / unrecognized block type: Wine `explorer.exe` overwrote the capture file; re-capture with `GFXRECON_CAPTURE_FILE_TIMESTAMP=true`.
