# Debugging Helpers

Reusable scripts for triaging rendering regressions in real apps:

- [`capture_window_timeline.sh`](capture_window_timeline.sh) — launches a command, captures X11 window screenshots at specified timestamps via `xwininfo` + `import`, logs stdout/stderr, and terminates cleanly using `kill "$APP_PID"` / `wait "$APP_PID"` (avoiding `pkill -f`).
- [`check_image_stats.py`](check_image_stats.py) — reports image dimensions, SHA-256, `#FF00FF` magenta pixel count, non-background bounding box, and optional pixel diff against `--ref`.
- [`bisect_env_flags.sh`](bisect_env_flags.sh) — sweeps a list of `ENV=VAL` toggles (with `BASELINE`) and prints image stats / reference diffs for each run.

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
