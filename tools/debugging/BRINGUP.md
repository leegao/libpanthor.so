# Auto-QA & Profiling Bring-Up Playbook

This guide documents how to bring up a new Windows/Vulkan/DXVK game under `tools/run_dxvk_app.sh` with an automated QA harness, visual verification, and CPU/GPU profiling under `tools/debugging/`.

## 1. Prerequisites & Environment

- Run commands from the repository root (`/home/leegao/meh/panthor_lifted`).
- Required/available host tools:
  - X11 inspection & capture: `xwininfo`, ImageMagick `import`.
  - X11 input injection: **use [`x11_input.py`](x11_input.py)** (uses `libX11.so.6` via `ctypes`, defaulting to window-targeted **`XSendEvent`** so it never steals desktop focus, moves the pointer, or requires an `XTest` approval prompt; `--mode xtest` is kept only as an opt-in fallback). Do not assume `xdotool`, `ydotool`, `xte`, `wmctrl`, or `python3-xlib` are installed.
  - Note: `Xvfb` is not required when `XSendEvent` works for the target title (verified end-to-end on *Slot or Not* under Wine/Godot).
  - Profiling: `perf` (works without sudo when `/proc/sys/kernel/perf_event_paranoid` is `-1` or `<= 1`).
  - Python: `Pillow` (PIL) for image metrics and state detection.
- Never mask rendering/compute failures by setting `PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=1`.
- Never use `pkill -f` to stop test apps (it can kill your own shell or unrelated processes). Always keep the `Popen` handle / `$APP_PID` and call `proc.terminate()` → `proc.wait(timeout=10)` → `proc.kill()`, or `kill "$APP_PID"` / `wait "$APP_PID"`.

## 2. Step-by-Step Bring-Up Workflow

### Step 1: Confirm exact window title and baseline render
Launch the game manually with `capture_window_timeline.sh` to record the exact X11 window title, resolution, startup latency, and log output:

```bash
./tools/debugging/capture_window_timeline.sh \
  --title "<Window Title>" \
  --out-dir /tmp/app_cap \
  --times "10 20 30" \
  -- VULKEND_UNCAPPED=1 VULKEND_EXIT_DIAG=1 VULKEND_HOST_ICD=auto VULKEND_PROFILE=0 \
     ./tools/run_dxvk_app.sh /path/to/game.exe
```

If the window title is unknown, inspect `xwininfo -root -tree` while the game is running.

### Step 2: Map the UI flow and pixel landmarks
Before writing a state machine, take screenshots of every screen between launch and actual gameplay:
1. Splash / title screen
2. Save select / profile modal (if any)
3. Main menu
4. Intro cutscene / loading screen
5. Actual playable scene

Record:
- **Window resolution** (e.g., `1920x1036` — note window decorations or titlebars can make height slightly less than `1080`).
- **Distinguishing color/luma signatures** that survive minor animation and shader jitter:
  - Example (*Slot or Not*): Save Select has `white_frac > 0.35`, Main Menu has `green_frac > 0.20` (both are high-luma, so mean luma alone misclassified them!).
- **Click coordinates & keyboard fallbacks**:
  - Click inside the window once after startup to guarantee X11 focus before sending keys.
  - Pair mouse clicks with `Return`/`space` where supported so UI focus quirks don't stall navigation.
- **Keep input cadence snappy**: after a short initial settle (~2s after window creation), poll/press at ~1s intervals rather than long blind sleeps.

### Step 3: Build a visual state-machine harness (`tools/debugging/qa_<game>.py`)
Model it after [`qa_son.py`](qa_son.py):
- Fixed-delay shell scripts (`qa_<game>.sh`) are fine for quick probes, but startup timing varies widely between debug/trace/perf runs. Always prefer a **visual state machine** for repeatable QA.
- Save milestone screenshots (`01_...png`, `02_...png`, `03_gameplay.png`, `04_post_perf.png`).
- Support flags for:
  - `--out-dir` and `--prefix`
  - `--host-icd` (`auto`, or explicit `libvulkan_lvp.so` to isolate RADV vs emulator bugs)
  - `--perf-sec` (record `perf record -F 99 -g --call-graph dwarf -p <game_pid>`)
  - `--trace` (enable `VULKEND_TRACE_JSON`, `VULKEND_TRACE_FLUSH_EVERY_N=500`, `VULKEND_TRACE_MAX_EVENTS=250000`)
  - Optional post-entry input advance (e.g. `--spam-space-sec 30`) to push past unskippable/multi-page cutscenes into active gameplay.
- At exit, always print counts for key log markers:
  - `BDA_HASH_OVERFLOW`
  - `BDA_RADIX_OVERFLOW`
  - `VULKEND_COMPUTE_FAIL_EARLY`
  - `VULKEND_GFX_FAIL_EARLY`
  - `FAIL_EARLY`
  - `EMU_FAIL_LOUD`

### Step 4: Verify visually & check error counts
Use [`check_image_stats.py`](check_image_stats.py) to check:
- Dimensions and SHA-256 (to verify frames are actually advancing)
- `#FF00FF` magenta count (common missing/corrupt texture indicator)
- Pixel diff against a native reference (`--ref /path/to/native.png`)

If a rendering issue occurs, use [`bisect_env_flags.sh`](bisect_env_flags.sh) to sweep runtime toggles (`VULKEND_COALESCE_DRAWS=0`, `VULKEND_PUSH_DESC=0`, etc.) against the reference frame.

### Step 5: Profile CPU and GPU-side bottlenecks
1. **Host CPU (`perf`)**: attach to the Wine game process (`pgrep -x game.exe`), not the wrapper shell script.
   ```bash
   perf report --stdio --no-children --no-call-graph -i run.perf.data | head -n 40
   ```
2. **Trace analysis (`VULKEND_TRACE_JSON`)**:
   ```bash
   python3 tools/analyze_vulkend_trace.py --trace run_trace.json --log run.log
   python3 tools/debugging/inspect_vulkend_trace.py run_trace.json
   python3 tools/debugging/inspect_vulkend_trace.py --compare before_trace.json after_trace.json
   ```
   Remember that `tools/analyze_vulkend_trace.py` requires `--trace <path> --log <path>` (not a positional argument).

## 3. Common Gotchas Encountered

1. **`exec_compute` trace timing is misleading**: In `vulkend`, `exec_compute` can emit a stubbed `1 µs` trace slice. Always check `vgpu_gpu_run` broken down by `opcode` (`opcode=4` is `RUN_COMPUTE`) via [`inspect_vulkend_trace.py`](inspect_vulkend_trace.py) and cross-check with `perf`.
2. **Mean luma alone misclassifies bright menus**: Distinct UI screens (e.g., white Save Select vs bright green Main Menu) often have similar average luminance. Use color-channel fractions (`white_frac`, `green_frac`, etc.) or bounding-box checks.
3. **Pillow 14 deprecation warning**: `Image.Image.getdata()` is deprecated in newer Pillow. Use:
   ```python
   px = list(rgb.get_flattened_data() if hasattr(rgb, "get_flattened_data") else rgb.getdata())
   ```
4. **Shell backgrounding bug**: Running `SCRATCH=... &` in bash backgrounds the variable assignment and leaves `$SCRATCH` empty in the foreground (`import: unable to open image '/01_title.png'`). Keep orchestration in Python or ensure variable assignments precede any backgrounded command.
5. **Focus loss on launch**: Some engines (e.g., Godot under Wine) ignore initial synthetic keypresses until the window receives an interior mouse click.
6. **Compare `lvp` vs `radv` early**: When a game black-screens or shows corrupt textures, always test with `VULKEND_HOST_ICD=/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so` to separate host driver behavior from emulator bugs.
7. **Always verify past the title screen**: New hotspots and shader failures frequently only appear after entering active gameplay (e.g., `son.exe` shifted from `tex_upload` / `bda_fill_hash_table_ex` on the title screen to `vulkend_mem_bda_has_writable_overlap` in the intro cutscene and `VULKEND_COMPUTE_FAIL_EARLY` further into gameplay).
