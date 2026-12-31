# Render-Pass Bisection Guide (`bisect_passes.py`)

`tools/gfxrecord/bisect_passes.py` automates finding the **first diverging render pass** in a GFXReconstruct replay without manually running `PANTHOR_DUMP_PASSES_VA=...` over and over or filling disk with multi-GB PPM dumps.

It runs in two phases:
1. **Lightweight metadata pass** (`PANTHOR_DUMP_PASSES_MODE=meta`): captures `pass_XXXX_meta.json` for every pass — including batched passes — with **zero** PPM/RAW/texture dumps (~6–7 MB for 2,000+ passes).
2. **Targeted pixel probe** (`PANTHOR_DUMP_PASSES_SEQ=lo-hi,n,...`): dumps only the candidate passes (either a `--follow-va` producer DAG ancestor chain or binary-search midpoints over `[start-seq..end-seq]`), runs your pluggable evaluator, auto-deletes intermediate dumps, and prints the exact frontier pass + ready-to-run lockstep command.

---

## Quick Start

```bash
# 1. Find the first pass that turns solid black (DAG backtrace from swapchain VA)
python3 tools/gfxrecord/bisect_passes.py \
  --driver ddk_r54p3 --host lvp --frames 1-1 \
  --follow-va 0xefffe600000 \
  --eval 'builtin:nonzero_fraction>0.001' \
  gfxr/mycardisbetterthanyourcard_lvp_f12_5f.gfxr

# 2. Reuse cached metadata to inspect the candidate chain (0 replays, instant)
python3 tools/gfxrecord/bisect_passes.py \
  --out-dir /tmp/bisect_passes \
  --follow-va 0xefffe600000 \
  --list-only \
  gfxr/mycardisbetterthanyourcard_lvp_f12_5f.gfxr

# 3. Binary-search linearly across all passes with a custom inline expression
python3 tools/gfxrecord/bisect_passes.py \
  --driver ddk_r54p3 --host lvp --frames 1-1 \
  --dump-raw \
  --eval-expr "np.all(np.isfinite(rt)) and rt.mean() > 1.0" \
  gfxr/sample.gfxr

# 4. Run a custom Python predicate function
python3 tools/gfxrecord/bisect_passes.py \
  --driver ddk_r54p3 --host lvp --frames 1-1 \
  --eval path/to/checks.py:check_lut_corners \
  gfxr/starvaders_radv_f12_5f.gfxr
```

> **Tip:** Reuse `--out-dir` when trying multiple `--eval` expressions or `--follow-va` targets. `bisect_passes.py` automatically skips the metadata capture step if `<out-dir>/meta/pass_*_meta.json` already exists (pass `--no-cache` to force a fresh metadata capture).

---

## Runtime Environment Variables

These hooks live in `src/vulkend/` and work with both `libpanthor_emu.so` (PanVK) and `libmali_kbase_emu.so` (DDK `r54p3`):

| Variable | Effect |
| :--- | :--- |
| `PANTHOR_DUMP_PASSES=<dir>` | Enable pass metadata/dump output to `<dir>`. |
| `PANTHOR_DUMP_PASSES_MODE=meta` | Write `pass_XXXX_meta.json` only (zero PPM/RAW/tex dumps; keeps async batching enabled and records batched passes with stable `pass_seq`). |
| `PANTHOR_DUMP_PASSES_SEQ=1,5,10-20` | Dump pixels only for listed `pass_seq` indices/ranges while keeping `pass_seq` numbering globally invariant. |
| `PANTHOR_DUMP_PASSES_VA=0x...` | Optional RT `guest_va` filter. |
| `PANTHOR_DUMP_RAW=1` | Also emit `.raw` dumps for `bpp >= 8` (`RGBA16F`, `RGBA32F`) and 4 Bpp packed float/10-bit formats (`B10G11R11_UFLOAT_PACK32`, `E5B9G9R9_UFLOAT_PACK32`, `A2R10G10B10`, `A2B10G10R10`, `R32_*`). |

---

## Writing Custom Evaluators

A custom evaluator is a Python function taking a `PassContext` and returning a truthy value for **PASS (good)** or falsy value for **FAIL (bad)**:

```python
from bisect_passes import PassContext
import numpy as np

def my_eval(ctx: PassContext) -> bool:
    rt = ctx.rt(0)          # (H, W, C) numpy array (decoded .raw if present, else .ppm)
    if rt is None:
        return True         # skip passes without rt[0]
    tex0 = ctx.tex(0)       # optional texture dump for slot 0
    # ctx.seq, ctx.width, ctx.height, ctx.meta (vs_hash, fs_hash, rts, textures, ...)
    return bool(rt.mean() > 1.0)
```

For inline `--eval-expr`, the variables in scope are `rt`, `meta`, `seq`, `ctx`, and `np`.

### Built-in Evaluators (`--eval builtin:<spec>`)

- `builtin:nonzero_fraction>0.001` — fraction of pixels with any non-zero channel.
- `builtin:nonzero_pixels>0` — count of non-zero pixels.
- `builtin:mean_rgb>1.0` — mean across RGB channels.
- `builtin:max_val>0` — maximum channel value (`nanmax`).
- `builtin:finite_only` — returns `False` if any `NaN` or `Inf` is present (combine with `--dump-raw` for FP16/packed-float targets).

---

## Cheatsheet: Common & Historical Error Types

These eval recipes are distilled from the debugging logs in `docs/` (`starvaders`, `mycardisbetterthanyourcard`, `going_under`, `spiritfall`, `kinny`, `slot_or_not`).

### 1. Solid Black Frame / Zeroed RT
- **Historical examples:** `mycardisbetterthanyourcard` DDK (MRT `rt[1]=0xeff76c00000` went `nz=0` while `rt[0]` had all 1,989,120 pixels), `going_under` PanVK (`MAE=149.52`, stale `OpPhi` + depth aspect), `triangle` DDK (`VULKEND_ASYNC_BATCH=1` black screenshot).
- **Eval:**
  ```bash
  --eval 'builtin:nonzero_fraction>0.001'
  # or stricter:
  --eval 'builtin:mean_rgb>1.0'
  ```
- **MRT note:** Check `pass_XXXX_meta.json` `rts[*].nonzero_pixels` when a producer writes multiple color targets — `rt[0]` can be non-black while `rt[1]` is `0`.

### 2. NaN / Inf / FP16 Overflow
- **Historical examples:** Shader lowering bugs, RADV vs LVP precision drift, `B10G11R11_UFLOAT_PACK32` / `RGBA16F` bloom/HDR explosions.
- **Eval:**
  ```bash
  --dump-raw --eval 'builtin:finite_only'
  # or catch runaway HDR values too:
  --dump-raw --eval-expr "np.all(np.isfinite(rt)) and float(np.max(rt)) < 65500.0"
  ```

### 3. Hue Rotation (180°) / Color-Grading LUT Corruption
- **Historical example:** `starvaders` DDK (`MAE=76.38` → `0.80`) — `FLUSH.f32` dropped `insn.swz[0]` in both `valhall2spirv` and `nterp`, turning `-0.5` into `-0.0000305` in Unity's `1024x32` 3D LUT builder (`0x4e12de4cd0421257`).
- **Eval (LUT corner identity check):**
  ```python
  def check_lut_corners(ctx):
      rt = ctx.rt(0)
      if ctx.width != 1024 or ctx.height != 32:
          return True  # only judge LUT passes
      # Identity-ish LUT: pure red corner stays R-dominant, green stays G-dominant, blue stays B-dominant
      r_corner = rt[0, 31, :3]
      g_corner = rt[31, 0, :3]
      b_corner = rt[0, 992, :3]
      return (r_corner[0] > r_corner[1] + 50 and
              g_corner[1] > g_corner[0] + 50 and
              b_corner[2] > b_corner[0] + 50)
  ```
- **Eval (sky patch sanity check):**
  ```bash
  --eval-expr "rt[100:200,550:650,2].mean() > rt[100:200,550:650,0].mean()"
  ```

### 4. R/B Channel Swap / Mali `fmt22` `RGB Component Order`
- **Historical examples:** `spiritfall` (`fmt22[11:0]` RGB component order decoding), `starvaders` (`swz=0x60a` vs `0x688`).
- **Eval (check dominant channel on a known warm/cool patch):**
  ```bash
  # Blue patch should stay B > R; swap flips it to R > B
  --eval-expr "rt[y0:y1,x0:x1,2].mean() > rt[y0:y1,x0:x1,0].mean()"
  ```

### 5. Single-Region Dropout / Black Bar / Missing UI
- **Historical examples:** `going_under` PanVK `1024x128` bottom-left black bar (`MAE 34.60 → 25.42`, AFBC writeback overflow); missing UI avatar/checkbox/button circles (`MAE 23.49 → 22.95`, unconditional stencil clear).
- **Eval (bottom-left band or UI box must stay non-black):**
  ```bash
  --eval-expr "np.any(rt[-128:, :1024] != 0, axis=-1).mean() > 0.05"
  # Quadrant coverage check (catches partial tile/AFBC dropouts anywhere on screen):
  --eval-expr "all(np.any(q != 0, axis=-1).mean() > 0.01 for q in [rt[:rt.shape[0]//2,:rt.shape[1]//2], rt[:rt.shape[0]//2,rt.shape[1]//2:], rt[rt.shape[0]//2:,:rt.shape[1]//2], rt[rt.shape[0]//2:,rt.shape[1]//2:]])"
  ```

### 6. Whole-Screen Tint / Wash / Skybox Overwrite
- **Historical example:** `going_under` PanVK pink skybox wash (`MAE 81.92 → 34.60`, `pre0` clearing shared resident depth).
- **Eval (detect flat wash or excessive R/B saturation spike):**
  ```bash
  # Reject flat solid fills (std too low) or unexpected magenta wash (R & B both high, G low):
  --eval-expr "float(rt[...,:3].std()) > 2.0 and not (rt[...,0].mean() > 150 and rt[...,2].mean() > 150 and rt[...,1].mean() < 80)"
  ```

### 7. Shadow / Exposure / Brightness Shift
- **Historical examples:** `going_under` PanVK sunlit shading shift (`MAE 22.95 → 1.5033`, missing BDA shadow compare `dref` and later inverted shadow `VkCompareOp` operand order).
- **Eval (target luminance band):**
  ```bash
  --eval-expr "20.0 <= float(rt[...,:3].mean()) <= 220.0"
  ```

### 8. Missing Text / Glyphs / Large Sprite Atlases (`frag_use_bda_tex`)
- **Historical examples:** `spiritfall_mainmenu` TextMeshPro glyphs (`frag_use_bda_tex=true`, `bbox=None`), `2048x2048` sprite atlas dropout (`0x85814d73e6ebf099`), `exec_compute` async cut-out sprites.
- **Eval (check only BDA-textured passes have content):**
  ```bash
  --eval-expr "(not meta.get('frag_use_bda_tex')) or (np.any(rt != 0, axis=-1).mean() > 0.001)"
  ```

### 9. Confetti / High-Frequency Garbage / AFBC Corruption
- **Historical examples:** `going_under` top-right confetti (`MAE 25.42 → 23.49`, separate `D32_SFLOAT` + `S8_UINT` attachment); `kinny_and_the_cosmic_cauldron` F1–F2 AFBC header corruption (`MAE ~22.5` → fixed via `bake_bcn.py --memory-tracking`).
- **Eval (reject extreme high-frequency pixel-to-pixel jumps):**
  ```bash
  # Mean absolute horizontal neighbor delta (smooth scenes ~1-15; confetti/garbage spikes sharply):
  --eval-expr "float(np.abs(np.diff(rt[...,:3].astype(np.float32), axis=1)).mean()) < 40.0"
  ```

### 10. Reference Diff Mode (Comparing Two Drivers/Backends)
When you already have a known-good dump directory (e.g., PanVK passes dumped at the same `seq` indices), compare directly against it inside a custom eval:
```python
from pathlib import Path
import numpy as np
from bisect_passes import PassContext, _read_ppm

REF_DIR = Path("/tmp/ref_panvk/probe")

def match_ref_rt0(ctx: PassContext) -> bool:
    rt = ctx.rt(0)
    ref_p = REF_DIR / f"pass_{ctx.seq:04d}_rt0.ppm"
    if rt is None or not ref_p.exists():
        return True
    ref = _read_ppm(ref_p)
    if ref.shape != rt.shape:
        return True
    diff = np.abs(rt.astype(np.float32) - ref.astype(np.float32))
    mae = float(diff.mean())
    max_err = float(diff.max())
    return mae <= 2.0 and max_err <= 64.0
```

---

## CI Workflow: `gfxrecon_bisect.yml`

You can trigger automatic bisection on any existing `vkcube_gfxrecon_panvk.yml` run via **Actions → GFXReconstruct Pass Bisect → Run workflow**:

- **`source_run_id`**: The `vkcube_gfxrecon_panvk.yml` run ID to inspect.
- **`mae_threshold` / `max_err_threshold`**: Bisects every `DIFF` sample/driver **and** any `MATCH` sample/driver whose worst frame exceeds either threshold (defaults: `1.0` MAE, `32.0` max error).
- **`eval_presets`**: Comma-separated presets run against the shared cached `meta/` directory (default: `nonzero_fraction>0.001,finite_only,mean_rgb>0.5,flat_fill,hf_garbage`).
- **`custom_eval_expr`**: Optional inline expression passed as `--eval-expr`.

Outputs are uploaded as `gfxrecon-bisect-<sample>-<driver>` and automatically collated into the rolling release when running **Publish GFXReconstruct Artifacts Release** (`include_bisect: true`).
