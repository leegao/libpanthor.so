# `tools/gfxrecord/`

Subproject for recording, optimizing, replaying, and automatically triaging GFXReconstruct (`.gfxr`) traces across `panvk-libpanthor` and `ddk_r54p3_google-libmali_kbase`.

## Scripts

- [`record.py`](record.py) — Runs a `.exe` game (via Wine/DXVK) or native Vulkan binary on `lvp` or the `host` ICD, records 5 frames at a fixed frame index (e.g. `--frame 2000`) or when pressing `F12` (`--f12`), and runs BCn baking (`bake_bcn.py`) + `gfxrecon-optimize` by default.
- [`bake_bcn.py`](bake_bcn.py) — Re-captures an existing `.gfxr` below `VK_LAYER_BCN_BCnLayer` (skipping frame 1 so BCn compute decode completes on the bake GPU) to produce a trace with raw uncompressed images and zero BCn formats/dispatches.
- [`replay.py`](replay.py) — Replays a `.gfxr` trace on `panvk-libpanthor` or `ddk_r54p3_google-libmali_kbase` using `lvp` or the `host` ICD as `VULKEND_HOST_ICD`, with `valhall2spirv`, `nterp`, or `lockstep` backends, common flags from [`docs/config.md`](../../docs/config.md), optional automatic LVP control replay, and automatic mismatch triage.
- [`fps.py`](fps.py) — Replays a `.gfxr` trace (without screenshot encoding or forced `--sync` by default) to measure Time to First Frame (load + frame 1), average FPS (excluding frame 1), and p50/p90/p99 FPS across `baremetal`, `panvk`, and `ddk_r54p3`. With `--profile`, captures `perfetto_trace.json` (phase/frame-tagged with an injected `Frames` track), split standalone traces (`load`, `first_frame`, `steady_state`), Linux `perf` reports (with `sudo` + `gdb` backtrace fallback), `/usr/bin/time -v`, timestamped gap/shader stats, and a Load / First Frame / Steady-State attribution breakdown (`frame_attribution.md` + `fps_report.json`).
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

### 4. Benchmark FPS & profile (`fps.py`)

`fps.py` disables screenshots and `--sync` by default so timings reflect real replay throughput when comparing baremetal ICDs against emulated `panvk` or `ddk_r54p3`.

```bash
# Baremetal baseline (all frames)
python3 tools/gfxrecord/fps.py --driver baremetal --host radv gfxr/son_radv_f12_100f.gfxr

# Emulated PanVK on RADV (fast FPS-only run)
python3 tools/gfxrecord/fps.py --host radv gfxr/son_radv_f12_100f.gfxr

# Emulated DDK r54p3 on RADV, capped to first 30 frames, saving JSON
python3 tools/gfxrecord/fps.py --driver ddk_r54p3 --host radv --frames 30 \
  --json /tmp/ddk_fps.json gfxr/son_radv_f12_100f.gfxr

# Full profile: Perfetto (tagged + split traces), perf reports, /usr/bin/time -v, attribution
python3 tools/gfxrecord/fps.py --profile --host radv --frames 15 gfxr/son_radv_f12_100f.gfxr

# CI-style LVP profile (matches .github/workflows/going_under_lvp_profile.yml)
python3 tools/gfxrecord/fps.py --profile --driver panvk --host lvp \
  --sync --frames 1-4 --screenshots 1-4 --dump-shaders --no-keep-perf-data \
  --vulkend-debug --exec-debug 1 --vulkend-profile 1 --out-dir /tmp/prof_out \
  gfxr/going_under_radv_f12_5f_nobcn.gfxr

# Profile with DWARF call graphs at 199 Hz (no Perfetto overhead)
python3 tools/gfxrecord/fps.py --profile --no-perfetto --perf-freq 199 \
  --perf-callgraph dwarf --host radv --frames 20 gfxr/son_radv_f12_100f.gfxr

# A/B test a runtime env flag or fastpath override
python3 tools/gfxrecord/fps.py --profile --host radv --frames 15 \
  --direct-desc-fastpath 1 --env VULKEND_LAZY_D2H=1 gfxr/son_radv_f12_100f.gfxr

# Inspect the exact resolved command & env without running
python3 tools/gfxrecord/fps.py --dry-run --profile --host radv --frames 15 \
  gfxr/son_radv_f12_100f.gfxr
```

#### `fps.py` Cheatsheet

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--driver {panvk,ddk_r54p3,baremetal}` | `panvk` | Target emulated driver or native ICD (`baremetal`/`native`/`none`) |
| `--host {lvp,host,radv,anv,nvidia,<path>}` | `lvp` | Host Vulkan ICD (`VULKEND_HOST_ICD`, or `VK_ICD_FILENAMES` for `baremetal`) |
| `--backend {valhall2spirv,nterp,lockstep}` | `valhall2spirv` | Shader execution backend for emulated drivers |
| `--frames <N\|A-B>` | all frames | Frame count (e.g. `20`) or 1-based inclusive range (e.g. `1-20`) |
| `--sync` | off | Pass `--sync` to `gfxrecon-replay` (`vkQueueWaitIdle` per submit) |
| `--profile` | off | Enable Perfetto + split traces, `perf record`, `/usr/bin/time -v`, gap/shader stats, attribution |
| `--perf-freq <Hz>` | `99` | `perf record -F` sampling frequency |
| `--perf-callgraph <mode>` | none | Optional `perf --call-graph` mode (e.g. `dwarf`, `fp`, `lbr`) |
| `--no-perf` / `--no-keep-perf-data` | keep | Skip `perf record`, or delete `perf.data` after generating text reports |
| `--no-perfetto` / `--no-split-traces` | enabled | Skip `VULKEND_TRACE_JSON`, or skip writing separate load/F1/steady JSON traces |
| `--dump-shaders` | off | Set `VALHALL2SPIRV_DUMP_DIR=<out-dir>/shaders` and summarize `.spv` sizes |
| `--screenshots <range>` | off | Opt-in PNG capture into `<out-dir>/screenshots` (pair with `--screenshot-prefix`) |
| `--direct-desc-fastpath {0,1}` | runtime default | Override `VULKEND_DIRECT_DESC_FASTPATH` |
| `--gdb-sampler` | auto if no `perf` | Always run periodic RSS/CPU + `gdb` backtrace sampling to `gdb_samples.txt` |
| `--vulkend-profile {0,1,2}` | `1` in `--profile` | Set `VULKEND_PROFILE` |
| `--vulkend-debug` | off | Enable `VULKEND_DEBUG=1` |
| `--env KEY=VALUE` | — | Repeatable extra environment variable override |
| `--out-dir <dir>` | `build/gfxrecord_fps/...` | Output directory for all artifacts |
| `--json <path>` | — | Also write `fps_report.json` to `<path>` |
| `--dry-run` | off | Print resolved shell command and env vars without executing |

#### Output Artifacts (`--profile`)

- `measurements.json` — Raw `gfxrecon-replay` per-frame durations (ns) and monotonic timestamps.
- `fps_report.json` — Structured JSON with TTFF, avg/p50/p90/p99 FPS, `perf` paths, and attribution.
- `frame_attribution.md` — Markdown FPS summary + Load / First Frame / Steady Avg-per-Frame breakdown.
- `perfetto_trace.json` — Full Perfetto trace with injected `Frames (gfxrecon-replay)` track and `args.phase` (`load` \| `first_frame` \| `steady_state`) + `args.frame` tags on every event.
- `perfetto_trace_load.json`, `perfetto_trace_first_frame.json`, `perfetto_trace_steady_state.json` — Standalone split traces rebased to `t=0` for direct inspection in [ui.perfetto.dev](https://ui.perfetto.dev).
- `perfetto_trace_analysis.md` — Output from `tools/analyze_vulkend_trace.py`.
- `perf.data`, `perf_dso.txt`, `perf_top_symbols.txt` — Linux `perf` recording and stdio reports (`perf.data` dropped with `--no-keep-perf-data`).
- `gdb_samples.txt` — Periodic RSS/CPU + `gdb` backtraces (captured automatically if `perf` is unavailable, or with `--gdb-sampler`).
- `replay_timestamped.log`, `top_gaps.txt`, `time_v.txt`, `repro.sh` — Timestamped log, top gaps/key events/shader sizes, resource usage, and exact reproducer script.

> **Tip:** To compare two captures or optimization runs side-by-side, pass their `perfetto_trace_steady_state.json` files to `tools/debugging/inspect_vulkend_trace.py --compare BEFORE AFTER`.
