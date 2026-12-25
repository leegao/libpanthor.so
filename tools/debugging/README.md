# Debugging Helpers

Reusable scripts for triaging rendering regressions in real apps:

- [`capture_window_timeline.sh`](capture_window_timeline.sh) — launches a command, captures X11 window screenshots at specified timestamps via `xwininfo` + `import`, logs stdout/stderr, and terminates cleanly using `kill "$APP_PID"` / `wait "$APP_PID"` (avoiding `pkill -f`).
- [`check_image_stats.py`](check_image_stats.py) — reports image dimensions, SHA-256, `#FF00FF` magenta pixel count, non-background bounding box, and optional pixel diff against `--ref`.
- [`bisect_env_flags.sh`](bisect_env_flags.sh) — sweeps a list of `ENV=VAL` toggles (with `BASELINE`) and prints image stats / reference diffs for each run.
- [`profile_app.sh`](profile_app.sh) — reusable profiling harness combining `VULKEND_PROFILE=2`, optional `VULKEND_TRACE_JSON` tracing + analysis, optional Linux `perf record -F 99 -g --call-graph dwarf`, optional `xdotool` keypress injection, and automatic log error counts (`BDA_HASH_OVERFLOW`, `BDA_RADIX_OVERFLOW`, `FAIL_EARLY`, `EMU_FAIL_LOUD`). Never uses `pkill -f`.
- [`inspect_vulkend_trace.py`](inspect_vulkend_trace.py) — deep-dive inspector and `--compare BEFORE AFTER` side-by-side comparator for `VULKEND_TRACE_JSON` files (breaks down `vgpu_gpu_run` by opcode and lists top slowest `tex_upload`, `exec_graphics_pass`, and `vgpu_gpu_run` spans).
- [`x11_input.py`](x11_input.py) — zero-dependency X11 key/mouse injector (`libX11.so.6` + `libXtst.so.6` via `ctypes`), no `xdotool` required.
- [`qa_son.py`](qa_son.py) — visual state-machine auto-QA harness for *Slot or Not* (`son.exe`) that navigates `splash → title → Save Select → Save 1 gameplay`, captures milestone screenshots, counts error patterns, and optionally records `perf` + `VULKEND_TRACE_JSON`.
- [`qa_son.sh`](qa_son.sh) — fixed-step shell driver for `son.exe` supporting `key:WAIT` and `click:X:Y:WAIT` sequences.
- [`BRINGUP.md`](BRINGUP.md) — playbook and gotchas for bringing up a new game with an automated QA harness and profiling.

## Examples

Capture a window timeline:
```bash
./tools/debugging/capture_window_timeline.sh \
  --title "Slot or Not" \
  --out-dir /tmp/son_cap \
  --times "15 25 35" \
  -- VULKEND_UNCAPPED=1 VULKEND_EXIT_DIAG=1 VULKEND_HOST_ICD=auto VULKEND_PROFILE=0 \
     ./tools/run_dxvk_app.sh ~/Games/Slot.or.Not/game/son.exe
```

Compare captured frames against a reference:
```bash
./tools/debugging/check_image_stats.py --ref /tmp/native_18s.png /tmp/son_cap/frame_25s.png
```

Profile an app with `perf` + `VULKEND_TRACE_JSON`:
```bash
./tools/debugging/profile_app.sh \
  --out-dir /tmp/son_prof \
  --duration 30 \
  --perf-sec 12 --perf-delay 15 --perf-comm son.exe \
  --trace \
  --window-title "Slot or Not" --key space --key-at 20 \
  -- VULKEND_UNCAPPED=1 VULKEND_EXIT_DIAG=1 VULKEND_HOST_ICD=auto \
     ./tools/run_dxvk_app.sh ~/Games/Slot.or.Not/game/son.exe
```

Compare two `VULKEND_TRACE_JSON` runs side-by-side:
```bash
./tools/debugging/inspect_vulkend_trace.py --compare /tmp/before_trace.json /tmp/after_trace.json
```

Sweep runtime flags:
```bash
./tools/debugging/bisect_env_flags.sh \
  --title "Slot or Not" \
  --out-dir /tmp/son_bisect \
  --time 20 \
  --flags "BASELINE VULKEND_COALESCE_DRAWS=0 VULKEND_PUSH_DESC=0" \
  --ref /tmp/native_18s.png \
  -- ./tools/run_dxvk_app.sh ~/Games/Slot.or.Not/game/son.exe
```
