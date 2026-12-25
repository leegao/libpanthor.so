#!/usr/bin/env python3
"""Inspect screenshot stats and optionally diff against a reference image."""

import argparse
import hashlib
import subprocess
import sys


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_image_pil(path: str):
    from PIL import Image
    return Image.open(path).convert("RGB")


def analyze_pil(path: str, bg_tol: int, ref_path: str | None) -> int:
    img = load_image_pil(path)
    w, h = img.size
    pixels = list(img.getdata())

    magenta = 0
    bg = pixels[0]
    min_x, min_y = w, h
    max_x, max_y = -1, -1

    for i, (r, g, b) in enumerate(pixels):
        if r >= 245 and g <= 10 and b >= 245:
            magenta += 1
        if abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2]) > bg_tol:
            x = i % w
            y = i // w
            if x < min_x: min_x = x
            if y < min_y: min_y = y
            if x > max_x: max_x = x
            if y > max_y: max_y = y

    print(f"file={path} size={w}x{h} sha256={sha256_file(path)} magenta={magenta}")
    if max_x >= 0:
        print(f"  non_bg_bbox=({min_x},{min_y})..({max_x},{max_y}) w={max_x - min_x + 1} h={max_y - min_y + 1}")
    else:
        print("  non_bg_bbox=empty")

    if ref_path:
        ref = load_image_pil(ref_path)
        if ref.size != img.size:
            print(f"  ref_diff=size_mismatch ({ref.size[0]}x{ref.size[1]} vs {w}x{h})")
            return 1
        rpix = list(ref.getdata())
        diff_px = 0
        max_delta = 0
        sum_delta = 0
        for (r1, g1, b1), (r2, g2, b2) in zip(pixels, rpix):
            d = max(abs(r1 - r2), abs(g1 - g2), abs(b1 - b2))
            if d > 0:
                diff_px += 1
                sum_delta += d
                if d > max_delta:
                    max_delta = d
        mean_d = sum_delta / len(pixels)
        pct = 100.0 * diff_px / len(pixels)
        print(f"  ref={ref_path} diff_px={diff_px} ({pct:.2f}%) max_delta={max_delta} mean_delta={mean_d:.3f}")
    return 0


def analyze_fallback(path: str, ref_path: str | None) -> int:
    print(f"file={path} sha256={sha256_file(path)} (PIL unavailable)")
    if ref_path:
        proc = subprocess.run(
            ["compare", "-metric", "AE", path, ref_path, "null:"],
            capture_output=True, text=True, check=False,
        )
        ae = (proc.stderr or proc.stdout).strip()
        print(f"  ref={ref_path} AE={ae}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", nargs="+", help="PNG image path(s) to inspect")
    ap.add_argument("--ref", help="Optional reference image to diff against")
    ap.add_argument("--bg-tol", type=int, default=12, help="L1 RGB tolerance from top-left pixel")
    args = ap.parse_args()

    has_pil = True
    try:
        import PIL  # noqa: F401
    except ImportError:
        has_pil = False

    rc = 0
    for p in args.images:
        if has_pil:
            rc |= analyze_pil(p, args.bg_tol, args.ref)
        else:
            rc |= analyze_fallback(p, args.ref)
    return rc


if __name__ == "__main__":
    sys.exit(main())
