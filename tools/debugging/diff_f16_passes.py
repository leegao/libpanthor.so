#!/usr/bin/env python3
"""Diff two PANTHOR_DUMP_PASSES directories, decoding bpp=8 (RGBA16F) PPMs as float16 Red.

Note: dump_surface_ppm() writes raw bytes (p[0], p[1], p[2]) for bpp>=3, so for
RGBA16F (bpp=8) the RGB triplet is (R_lo, R_hi, G_lo). Comparing raw bytes can
hide or exaggerate differences; this tool decodes R16F properly via numpy.float16.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image


def load_plane(ppm_path: str, is_f16: bool) -> np.ndarray:
    img = np.asarray(Image.open(ppm_path).convert("RGB"), dtype=np.uint8)
    if is_f16:
        raw = img[..., 0].astype(np.uint16) | (img[..., 1].astype(np.uint16) << 8)
        return raw.view(np.float16).astype(np.float32)
    return img.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", required=True, help="Reference pass dump dir (e.g. LVP)")
    ap.add_argument("--test", required=True, help="Test pass dump dir (e.g. RADV)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=999999)
    ap.add_argument("--thresh", type=float, default=0.05, help="Max abs diff threshold")
    ap.add_argument("--stop-after", type=int, default=15, help="Stop after N diffs")
    args = ap.parse_args()

    c_files = sorted(glob.glob(os.path.join(args.ctrl, "*_rt0.ppm")))
    t_files = sorted(glob.glob(os.path.join(args.test, "*_rt0.ppm")))
    n = min(len(c_files), len(t_files), args.end + 1)
    print(f"ctrl={len(c_files)} test={len(t_files)} scanning [{args.start}..{n-1}]")
    shown = 0
    for i in range(args.start, n):
        meta_path = c_files[i].replace("_rt0.ppm", "_meta.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        rt0 = (meta.get("rts") or [{}])[0]
        is_f16 = rt0.get("vk_format") == 97 or rt0.get("bpp") == 8
        a = load_plane(c_files[i], is_f16)
        b = load_plane(t_files[i], is_f16)
        d = np.nan_to_num(np.abs(a - b), nan=999.0)
        mx = float(d.max())
        if mx > args.thresh:
            mae = float(d.mean())
            cnt = int((d > args.thresh).sum())
            print(
                f"pass_{i:04d} ({'f16' if is_f16 else 'u8 '}): "
                f"MAE={mae:.5f} max={mx:.4f} px>{args.thresh}={cnt:7d} "
                f"vs={meta.get('vs_hash','?')} fs={meta.get('fs_hash','?')} "
                f"b={rt0.get('blend')} dt={meta.get('depth_test')} "
                f"tex={meta.get('texture_count')} bda={meta.get('frag_use_bda_tex')}"
            )
            shown += 1
            if shown >= args.stop_after:
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
