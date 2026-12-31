# `tools/gfxrecord/`

Subproject for recording, optimizing, replaying, and automatically triaging GFXReconstruct (`.gfxr`) traces across `panvk-libpanthor` and `ddk_r54p3_google-libmali_kbase`.

## Scripts

- [`record.py`](record.py) — Runs a `.exe` game (via Wine/DXVK) or native Vulkan binary on `lvp` or the `host` ICD, records 5 frames at a fixed frame index (e.g. `--frame 2000`) or when pressing `F12` (`--f12`), and runs BCn baking (`bake_bcn.py`) + `gfxrecon-optimize` by default.
- [`bake_bcn.py`](bake_bcn.py) — Re-captures an existing `.gfxr` below `VK_LAYER_BCN_BCnLayer` (skipping frame 1 so BCn compute decode completes on the bake GPU) to produce a trace with raw uncompressed images and zero BCn formats/dispatches.
- [`replay.py`](replay.py) — Replays a `.gfxr` trace on `panvk-libpanthor` or `ddk_r54p3_google-libmali_kbase` using `lvp` or the `host` ICD as `VULKEND_HOST_ICD`, with `valhall2spirv`, `nterp`, or `lockstep` backends, common flags from [`docs/config.md`](../../docs/config.md), optional automatic LVP control replay, and automatic mismatch triage.
- [`triage.py`](triage.py) — Standalone or integrated mismatch collector and initial triage analyzer. Produces `<out-dir>/triage/{triage_report.md,triage_summary.json,first_diff.png,replay.log,control.log,repro.sh}` with ranked findings and next-step commands.
- [`common.py`](common.py) — Shared ICD, layer, and GFXReconstruct tool resolvers.

## Quick Examples

### 1. Record 5 frames at frame 2000 (optimized by default)

```bash
# On host hardware ICD (e.g. RADV) with deterministic 60 FPS pacing
python3 tools/gfxrecord/record.py ~/Games/Spiritfall/Spiritfall.exe \
  --icd host --frame 2000 --frame-count 5 --dxvk-frame-rate 60 --windowed 1280x720

# On Lavapipe
python3 tools/gfxrecord/record.py /path/to/game.exe --icd lvp --frame 2000
```

### 2. Record 5 frames interactively with F12

```bash
python3 tools/gfxrecord/record.py /path/to/game.exe --icd host --f12 --frame-count 5
```

Pass `--no-bake-bcn` to skip the BCn-to-uncompressed bake pass, `--no-optimize` to skip `gfxrecon-optimize`, or `--keep-raw` to retain the raw `.gfxr` alongside the optimized output.

To bake BCn textures in an existing `.gfxr` offline (defaults to `--memory-tracking page_guard`; `record.py` auto-propagates its `--memory-tracking` setting):

```bash
python3 tools/gfxrecord/bake_bcn.py gfxr/spiritfall_gameplay_radv_frames2000-2004.gfxr \
  -o gfxr/spiritfall_gameplay_radv_frames2000-2004_nobcn.gfxr
```

### 3. Replay on PanVK or DDK r54p3 with auto-triage

```bash
# PanVK + libpanthor_emu (valhall2spirv on LVP)
python3 tools/gfxrecord/replay.py gfxr/aio_dx11_dolphin_lvp_frames1-10.gfxr \
  --driver panvk-libpanthor --host lvp --backend valhall2spirv

# DDK r54p3 + libmali_kbase_emu in lockstep mode with debug diagnostics
python3 tools/gfxrecord/replay.py gfxr/aio_dx11_dolphin_lvp_frames1-10.gfxr \
  --driver ddk_r54p3_google-libmali_kbase --host lvp --backend lockstep \
  --log-level debug --exec-debug 2 --dump-passes --spv-legalize-log

# CPU nterp reference backend on host ICD
python3 tools/gfxrecord/replay.py gfxr/sample.gfxr \
  --driver panvk-libpanthor --host host --backend nterp
```

Common `docs/config.md` flags are exposed directly on `replay.py` (`--log-level`, `--exec-debug`, `--vulkend-debug`, `--vulkend-profile`, `--strict`, `--allow-fallback`, `--backtrace`, `--unwind-on-error`, `--flight-recorder`, `--emu-dump`, `--dump-passes`, `--trace-json`, `--gpu-arch`, `--strict-fp`, `--dump-spv`, `--validate-spirv`, `--no-spv-cache`, `--demand-d2h`, `--sync-doorbell`, `--kern-log`, `--debug-fault`, `--mali-debug-flags`, `--spv-legalize-log`), plus `--env KEY=VALUE` for any additional variable.
