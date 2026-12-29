#!/usr/bin/env python3
"""Diagnostic helper for visual divergence triage on gfxrecon replays.

Subcommands:
  regions  --control A.png --test B.png [--grid WxH] [--json]
      Per-channel MAE, exact-match fraction, anomaly bounding boxes (all-black,
      saturated channels), and coarse spatial tile error breakdown.

  passes   --dir path/to/pass_dump [--match-width W --match-height H] [--last N]
      Summarize PANTHOR_DUMP_PASSES PPM/PNG files (shape, min/max, mean RGB,
      nonzero %, and saturation %) so regressions between consecutive passes
      stand out immediately.

  sheet    --dir path/to/pass_dump --out contact.png [--pattern 'pass_*_rt0.ppm'] [--cols 4]
      Render a labeled contact sheet thumbnail grid for quick visual inspection.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _load_rgb(path: str | Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    return np.asarray(im, dtype=np.uint8)


def cmd_regions(args: argparse.Namespace) -> int:
    ctrl = _load_rgb(args.control)
    test = _load_rgb(args.test)
    if ctrl.shape != test.shape:
        print(f"ERROR: shape mismatch ctrl={ctrl.shape} test={test.shape}", file=sys.stderr)
        return 2

    h, w, _ = ctrl.shape
    diff = np.abs(test.astype(np.int32) - ctrl.astype(np.int32))
    mae = float(diff.mean())
    mae_ch = diff.mean(axis=(0, 1))
    ctrl_mean = ctrl.mean(axis=(0, 1))
    test_mean = test.mean(axis=(0, 1))
    exact_match = float((diff.max(axis=2) == 0).mean() * 100.0)
    close_match = float((diff.max(axis=2) <= 2).mean() * 100.0)

    # Detect unexpected black rectangles (test==0 while ctrl>0)
    unexp_black = (test.max(axis=2) == 0) & (ctrl.max(axis=2) > 4)
    unexp_black_pct = float(unexp_black.mean() * 100.0)
    black_bbox = None
    if unexp_black.any():
        ys, xs = np.where(unexp_black)
        black_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

    # Detect saturated channels (e.g. blown-out bloom/fog)
    sat_test = (test == 255).mean(axis=(0, 1)) * 100.0
    sat_ctrl = (ctrl == 255).mean(axis=(0, 1)) * 100.0

    gw, gh = (int(v) for v in args.grid.lower().split("x"))
    tile_rows = []
    for gy in range(gh):
        y0, y1 = gy * h // gh, (gy + 1) * h // gh
        row = []
        for gx in range(gw):
            x0, x1 = gx * w // gw, (gx + 1) * w // gw
            row.append(round(float(diff[y0:y1, x0:x1].mean()), 1))
        tile_rows.append(row)

    report = {
        "shape": [h, w, 3],
        "mae": round(mae, 4),
        "mae_rgb": [round(float(x), 2) for x in mae_ch],
        "ctrl_mean_rgb": [round(float(x), 2) for x in ctrl_mean],
        "test_mean_rgb": [round(float(x), 2) for x in test_mean],
        "exact_match_pct": round(exact_match, 3),
        "within_2_pct": round(close_match, 3),
        "unexpected_black_pct": round(unexp_black_pct, 3),
        "unexpected_black_bbox_xyxy": black_bbox,
        "sat255_ctrl_pct_rgb": [round(float(x), 2) for x in sat_ctrl],
        "sat255_test_pct_rgb": [round(float(x), 2) for x in sat_test],
        "grid_mae": tile_rows,
    }

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"Shape: {w}x{h}  MAE={mae:.4f}  RGB_MAE=({mae_ch[0]:.2f}, {mae_ch[1]:.2f}, {mae_ch[2]:.2f})")
    print(f"Mean RGB: ctrl=({ctrl_mean[0]:.1f}, {ctrl_mean[1]:.1f}, {ctrl_mean[2]:.1f})  "
          f"test=({test_mean[0]:.1f}, {test_mean[1]:.1f}, {test_mean[2]:.1f})")
    print(f"Match: exact={exact_match:.3f}%  <=2={close_match:.3f}%")
    print(f"Sat=255%: ctrl=({sat_ctrl[0]:.1f}, {sat_ctrl[1]:.1f}, {sat_ctrl[2]:.1f})  "
          f"test=({sat_test[0]:.1f}, {sat_test[1]:.1f}, {sat_test[2]:.1f})")
    if black_bbox:
        x0, y0, x1, y1 = black_bbox
        print(f"Unexpected black: {unexp_black_pct:.3f}%  bbox=({x0},{y0})..({x1},{y1}) [{x1-x0+1}x{y1-y0+1}]")
    print(f"\nTile MAE grid ({gw}x{gh}):")
    for gy, row in enumerate(tile_rows):
        print(f"  r{gy}: " + "  ".join(f"{v:5.1f}" for v in row))
    return 0


def cmd_passes(args: argparse.Namespace) -> int:
    pats = [args.pattern] if args.pattern else ["*.ppm", "*.png"]
    files: list[str] = []
    for pat in pats:
        files.extend(glob.glob(os.path.join(args.dir, pat)))
    files = sorted(set(files))
    if args.last > 0:
        files = files[-args.last:]
    for f in files:
        try:
            im = _load_rgb(f)
        except Exception as exc:
            print(f"{os.path.basename(f):32s} ERR {exc}")
            continue
        h, w, _ = im.shape
        if args.match_width and w != args.match_width:
            continue
        if args.match_height and h != args.match_height:
            continue
        mean = im.mean(axis=(0, 1))
        nz = float((im.max(axis=2) > 0).mean() * 100.0)
        sat = float((im.max(axis=2) == 255).mean() * 100.0)
        print(f"{os.path.basename(f):32s} {w:4d}x{h:<4d} "
              f"mean=({mean[0]:5.1f},{mean[1]:5.1f},{mean[2]:5.1f}) "
              f"nz={nz:5.1f}% sat={sat:5.1f}%")
    return 0


def cmd_sheet(args: argparse.Namespace) -> int:
    files = sorted(glob.glob(os.path.join(args.dir, args.pattern)))
    if not files:
        print(f"ERROR: no files matched {args.pattern} in {args.dir}", file=sys.stderr)
        return 1
    tw, th = 320, 180
    cols = max(1, args.cols)
    rows = (len(files) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * th), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        im.thumbnail((tw, th - 16))
        cx = (idx % cols) * tw
        cy = (idx // cols) * th
        canvas.paste(im, (cx, cy + 16))
        draw.text((cx + 4, cy + 2), os.path.basename(f), fill=(240, 240, 240))
    canvas.save(args.out)
    print(f"Saved contact sheet ({len(files)} images) -> {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_reg = sub.add_parser("regions", help="Spatial & per-channel visual diff analysis")
    p_reg.add_argument("--control", required=True)
    p_reg.add_argument("--test", required=True)
    p_reg.add_argument("--grid", default="6x4")
    p_reg.add_argument("--json", action="store_true")
    p_reg.set_defaults(func=cmd_regions)

    p_pas = sub.add_parser("passes", help="Summarize PANTHOR_DUMP_PASSES images")
    p_pas.add_argument("--dir", required=True)
    p_pas.add_argument("--pattern", default="pass_*_rt0.ppm")
    p_pas.add_argument("--match-width", type=int, default=0)
    p_pas.add_argument("--match-height", type=int, default=0)
    p_pas.add_argument("--last", type=int, default=0)
    p_pas.set_defaults(func=cmd_passes)

    p_sh = sub.add_parser("sheet", help="Build a labeled contact sheet from dumped passes")
    p_sh.add_argument("--dir", required=True)
    p_sh.add_argument("--pattern", default="pass_*_rt0.ppm")
    p_sh.add_argument("--cols", type=int, default=4)
    p_sh.add_argument("--out", required=True)
    p_sh.set_defaults(func=cmd_sheet)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
