#!/usr/bin/env python3
"""Record, replay, inspect, and cross-ICD compare GFXReconstruct (.gfxr) captures."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREFIX = REPO_ROOT / "build-gfxrecon" / "install"


def find_tool(name: str, prefix: Path | None) -> Path | None:
    candidates: list[Path] = []
    if prefix:
        candidates.append(prefix / "bin" / name)
    env_prefix = os.environ.get("GFXRECON_PREFIX")
    if env_prefix:
        candidates.append(Path(env_prefix) / "bin" / name)
    candidates.append(DEFAULT_PREFIX / "bin" / name)
    candidates.append(REPO_ROOT / "build-gfxrecon" / "tools" / name.replace("gfxrecon-", "") / name)
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    which = shutil.which(name)
    return Path(which) if which else None


def find_layer_dir(prefix: Path | None) -> Path | None:
    candidates: list[Path] = []
    if prefix:
        candidates += [
            prefix / "share" / "vulkan" / "explicit_layer.d",
            prefix / "lib",
        ]
    env_prefix = os.environ.get("GFXRECON_PREFIX")
    if env_prefix:
        candidates.append(Path(env_prefix) / "share" / "vulkan" / "explicit_layer.d")
    candidates += [
        DEFAULT_PREFIX / "share" / "vulkan" / "explicit_layer.d",
        REPO_ROOT / "build-gfxrecon" / "layer",
    ]
    for c in candidates:
        if (c / "VkLayer_gfxreconstruct.json").is_file():
            return c
    return None


def prepend_env_path(env: dict[str, str], key: str, value: str) -> None:
    cur = env.get(key, "")
    if value not in cur.split(":"):
        env[key] = f"{value}:{cur}" if cur else value


def cmd_capture(args: argparse.Namespace) -> int:
    prefix = Path(args.prefix).resolve() if args.prefix else None
    layer_dir = find_layer_dir(prefix)
    if not layer_dir:
        sys.stderr.write("ERROR: VkLayer_gfxreconstruct.json not found. Build GFXReconstruct or pass --prefix.\n")
        return 1

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    prepend_env_path(env, "VK_ADD_LAYER_PATH", str(layer_dir))
    if prefix and (prefix / "lib").is_dir():
        prepend_env_path(env, "LD_LIBRARY_PATH", str(prefix / "lib"))
    prepend_env_path(env, "VK_INSTANCE_LAYERS", "VK_LAYER_LUNARG_gfxreconstruct")

    env["GFXRECON_CAPTURE_FILE"] = str(out_path)
    env["GFXRECON_CAPTURE_FILE_TIMESTAMP"] = "false"
    env["GFXRECON_CAPTURE_COMPRESSION_TYPE"] = args.compression
    env["GFXRECON_MEMORY_TRACKING_MODE"] = args.memory_tracking

    if args.trigger == "hotkey":
        env["GFXRECON_CAPTURE_TRIGGER"] = args.hotkey
        env["GFXRECON_CAPTURE_TRIGGER_FRAMES"] = str(args.frame_count)
    else:
        env["GFXRECON_CAPTURE_FRAMES"] = args.frames

    if args.icd:
        env["VK_ICD_FILENAMES"] = str(Path(args.icd).resolve())

    if not args.command:
        sys.stderr.write("ERROR: missing command after --\n")
        return 2
    cmd = list(args.command)
    if cmd[0] == "--":
        cmd = cmd[1:]

    sys.stderr.write(f"[gfxrecon_harness] layer={layer_dir}\n")
    sys.stderr.write(f"[gfxrecon_harness] out={out_path}\n")
    sys.stderr.write(f"[gfxrecon_harness] exec={' '.join(cmd)}\n")
    return subprocess.call(cmd, env=env)


def cmd_replay(args: argparse.Namespace) -> int:
    prefix = Path(args.prefix).resolve() if args.prefix else None
    replay_bin = find_tool("gfxrecon-replay", prefix)
    if not replay_bin:
        sys.stderr.write("ERROR: gfxrecon-replay not found. Build GFXReconstruct or pass --prefix.\n")
        return 1

    gfxr = Path(args.input).resolve()
    if not gfxr.is_file():
        sys.stderr.write(f"ERROR: capture file not found: {gfxr}\n")
        return 1

    env = os.environ.copy()
    if prefix and (prefix / "lib").is_dir():
        prepend_env_path(env, "LD_LIBRARY_PATH", str(prefix / "lib"))
    if args.icd:
        env["VK_ICD_FILENAMES"] = str(Path(args.icd).resolve())

    cmd = [str(replay_bin)]
    if args.screenshot_all:
        cmd.extend(["--screenshots", "all"])
    elif args.screenshots:
        cmd.extend(["--screenshots", args.screenshots])
    if args.screenshot_dir:
        sdir = Path(args.screenshot_dir).resolve()
        sdir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--screenshot-dir", str(sdir)])
    if args.screenshot_format:
        cmd.extend(["--screenshot-format", args.screenshot_format])
    if args.screenshot_prefix:
        cmd.extend(["--screenshot-prefix", args.screenshot_prefix])
    if args.swapchain:
        cmd.extend(["--swapchain", args.swapchain])
    cmd.append(str(gfxr))

    sys.stderr.write(f"[gfxrecon_harness] replay={' '.join(cmd)}\n")
    return subprocess.call(cmd, env=env)


def cmd_info(args: argparse.Namespace) -> int:
    prefix = Path(args.prefix).resolve() if args.prefix else None
    info_bin = find_tool("gfxrecon-info", prefix)
    if not info_bin:
        sys.stderr.write("ERROR: gfxrecon-info not found.\n")
        return 1
    return subprocess.call([str(info_bin), str(Path(args.input).resolve())])


def cmd_compare(args: argparse.Namespace) -> int:
    from PIL import Image
    import numpy as np

    im_a = np.asarray(Image.open(args.a).convert("RGB"), dtype=np.float32)
    im_b = np.asarray(Image.open(args.b).convert("RGB"), dtype=np.float32)
    if im_a.shape != im_b.shape:
        sys.stderr.write(f"ERROR: shape mismatch {im_a.shape} vs {im_b.shape}\n")
        return 1
    diff = np.abs(im_a - im_b)
    mae = float(diff.mean())
    max_err = float(diff.max())
    pct_diff = float((diff.max(axis=2) > args.threshold).mean() * 100.0)
    print(f"MAE={mae:.4f} max={max_err:.1f} pct_gt_{args.threshold}={pct_diff:.3f}%")
    if args.diff_out:
        vis = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
        Image.fromarray(vis).save(args.diff_out)
        print(f"wrote diff image: {args.diff_out}")
    if args.max_mae is not None and mae > args.max_mae:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GFXReconstruct record/replay/compare harness")
    p.add_argument("--prefix", help="Path to GFXReconstruct install prefix (default: build-gfxrecon/install)")
    sub = p.add_subparsers(dest="subcmd", required=True)

    pc = sub.add_parser("capture", help="Record a .gfxr capture through VK_LAYER_LUNARG_gfxreconstruct")
    pc.add_argument("-o", "--out", required=True, help="Output .gfxr file path")
    pc.add_argument("--frames", default="1", help="Frame range to capture (e.g. '1', '10-12')")
    pc.add_argument("--trigger", choices=("frames", "hotkey"), default="frames")
    pc.add_argument("--hotkey", default="F12", help="Trigger key when --trigger=hotkey")
    pc.add_argument("--frame-count", type=int, default=1, help="Frames per hotkey trigger")
    pc.add_argument("--compression", default="LZ4", help="Compression type: NONE, LZ4, ZLIB, ZSTD")
    pc.add_argument("--memory-tracking", default="page_guard", help="page_guard, assisted, or unassisted")
    pc.add_argument("--icd", help="Optional VK_ICD_FILENAMES override")
    pc.add_argument("command", nargs=argparse.REMAINDER, help="Command to launch after --")
    pc.set_defaults(func=cmd_capture)

    pr = sub.add_parser("replay", help="Replay a .gfxr capture on any Vulkan ICD")
    pr.add_argument("-i", "--input", required=True, help="Input .gfxr file")
    pr.add_argument("--icd", help="Target ICD manifest JSON (VK_ICD_FILENAMES)")
    pr.add_argument("--screenshots", help="Frames to screenshot (e.g. '1' or '1-3')")
    pr.add_argument("--screenshot-all", action="store_true", help="Screenshot every frame")
    pr.add_argument("--screenshot-dir", help="Directory for output screenshots")
    pr.add_argument("--screenshot-format", default="png", choices=("png", "bmp"))
    pr.add_argument("--screenshot-prefix", default="frame")
    pr.add_argument("--swapchain", choices=("virtual", "captured", "offscreen"), default="offscreen")
    pr.set_defaults(func=cmd_replay)

    pi = sub.add_parser("info", help="Inspect a .gfxr capture")
    pi.add_argument("-i", "--input", required=True, help="Input .gfxr file")
    pi.set_defaults(func=cmd_info)

    pd = sub.add_parser("compare", help="Compare two replayed screenshots (MAE / diff image)")
    pd.add_argument("a", help="Reference screenshot")
    pd.add_argument("b", help="Test screenshot")
    pd.add_argument("--threshold", type=float, default=2.0, help="Per-pixel channel delta threshold")
    pd.add_argument("--diff-out", help="Optional 4x amplified diff PNG output")
    pd.add_argument("--max-mae", type=float, help="Fail with exit 1 if MAE exceeds this value")
    pd.set_defaults(func=cmd_compare)
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
