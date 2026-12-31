#!/usr/bin/env python3
"""Record a 5-frame (or custom) GFXReconstruct .gfxr capture from a .exe game or native app.

Supports capturing on either Lavapipe (`lvp`) or the host hardware ICD (`host`),
triggered either at a deterministic frame index (e.g. `--frame 2000`, default 5 frames)
or interactively when pressing `F12` (`--f12` / `--hotkey F12`).
Runs `bake_bcn` (re-capturing a trimmed snapshot below `VK_LAYER_BCN_BCnLayer`
so BCn textures are pre-decompressed into raw uncompressed images) and
`gfxrecon-optimize` on the captured trace by default (`--no-bake-bcn` /
`--no-optimize` to skip).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bake_bcn import bake_bcn_trace  # noqa: E402
from common import (  # noqa: E402
    BCN_LAYER_NAME,
    DEFAULT_GFXR_DIR,
    detect_bcn_layer_manifest,
    find_gfxrecon_layer_dir,
    find_gfxrecon_lib_dir,
    find_gfxrecon_prefix,
    find_gfxrecon_tool,
    format_shell_command,
    prepend_env_path,
    resolve_icd_manifest,
)

FINISH_CAPTURE_MARKER = "Finished recording graphics API capture"


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("_")
    return s or "sample"


def _parse_resolution(spec: str) -> Tuple[int, int]:
    m = re.match(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$", spec)
    if not m:
        raise ValueError(f"Invalid --windowed resolution '{spec}'; expected WxH (e.g. 1280x720).")
    return int(m.group(1)), int(m.group(2))


def _resolve_frame_spec(args: argparse.Namespace) -> Tuple[str, str]:
    """Return (mode_label, range_tag_for_filename)."""
    if args.f12 or args.hotkey:
        key = args.hotkey or "F12"
        return f"hotkey:{key}x{args.frame_count}", f"{key.lower()}_{args.frame_count}f"
    if args.frames:
        return f"frames:{args.frames}", f"frames{args.frames}"
    start = args.frame if args.frame is not None else 2000
    end = start + args.frame_count - 1
    rng = f"{start}-{end}" if end >= start else str(start)
    return f"frames:{rng}", f"frames{rng}"


def _build_capture_env(
    args: argparse.Namespace,
    *,
    icd_manifest: str,
    layer_dir: Path,
    lib_dir: Optional[Path],
    raw_capture_path: Path,
    is_exe: bool,
    extra_lead_in: bool = False,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    env = os.environ.copy()
    delta: Dict[str, str] = {}

    def set_var(k: str, v: str) -> None:
        env[k] = v
        delta[k] = v

    set_var("VK_ICD_FILENAMES", icd_manifest)
    set_var("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    prepend_env_path(env, "VK_ADD_LAYER_PATH", str(layer_dir))
    delta["VK_ADD_LAYER_PATH"] = env["VK_ADD_LAYER_PATH"]
    if lib_dir:
        prepend_env_path(env, "LD_LIBRARY_PATH", str(lib_dir))
        delta["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]
    prepend_env_path(env, "VK_INSTANCE_LAYERS", "VK_LAYER_LUNARG_gfxreconstruct")
    delta["VK_INSTANCE_LAYERS"] = env["VK_INSTANCE_LAYERS"]

    set_var("GFXRECON_CAPTURE_FILE", str(raw_capture_path))
    # Wine spawns explorer.exe which otherwise overwrites capture.gfxr.
    set_var("GFXRECON_CAPTURE_FILE_TIMESTAMP", "true" if is_exe else "false")
    set_var("GFXRECON_CAPTURE_COMPRESSION_TYPE", args.compression)
    set_var("GFXRECON_MEMORY_TRACKING_MODE", args.memory_tracking)
    set_var("GFXRECON_LOG_LEVEL", args.log_level)

    capture_frame_count = args.frame_count + (1 if extra_lead_in else 0)
    if args.f12 or args.hotkey:
        key = args.hotkey or "F12"
        set_var("GFXRECON_CAPTURE_TRIGGER", key)
        set_var("GFXRECON_CAPTURE_TRIGGER_FRAMES", str(capture_frame_count))
    elif args.frames:
        set_var("GFXRECON_CAPTURE_FRAMES", args.frames)
    else:
        start = args.frame if args.frame is not None else 2000
        end = start + args.frame_count - 1
        if extra_lead_in:
            if start > 1:
                start -= 1
            else:
                end += 1
        set_var("GFXRECON_CAPTURE_FRAMES", f"{start}-{end}")

    if is_exe:
        set_var("WINEDLLOVERRIDES", "d3d11,d3d10core,d3d10,d3d10_1,d3d9,dxgi=n,b")
        set_var("DXVK_LOG_LEVEL", args.dxvk_log_level)
        if args.wineprefix:
            set_var("WINEPREFIX", str(Path(args.wineprefix).expanduser()))
    if args.dxvk_frame_rate is not None:
        set_var("DXVK_FRAME_RATE", str(args.dxvk_frame_rate))

    for item in args.env:
        if "=" not in item:
            raise ValueError(f"Invalid --env '{item}'; expected KEY=VALUE.")
        k, v = item.split("=", 1)
        set_var(k, v)

    return env, delta


def _cleanup_wine_processes(proc: subprocess.Popen, exe_name: Optional[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if exe_name:
        subprocess.run(
            ["pkill", "-9", "-x", exe_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["pkill", "-9", "-x", "UnityCrashHandler64.exe"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def _pick_largest_gfxr(cap_dir: Path) -> Optional[Path]:
    files = sorted(cap_dir.glob("*.gfxr"), key=lambda p: p.stat().st_size, reverse=True)
    return files[0] if files else None


def _run_optimize(
    *,
    input_gfxr: Path,
    output_gfxr: Path,
    prefix: Optional[Path],
    lib_dir: Optional[Path],
    no_aliasing_metadata: bool,
) -> int:
    opt_bin = find_gfxrecon_tool("gfxrecon-optimize", prefix)
    if not opt_bin:
        print("ERROR: gfxrecon-optimize not found. Pass --no-optimize or --prefix.", file=sys.stderr)
        return 1
    env = os.environ.copy()
    if lib_dir:
        prepend_env_path(env, "LD_LIBRARY_PATH", str(lib_dir))
    cmd = [str(opt_bin)]
    if no_aliasing_metadata:
        cmd.append("--no-aliasing-metadata")
    cmd.extend([str(input_gfxr), str(output_gfxr)])
    print(f"[gfxrecord] Optimizing: {' '.join(cmd)}", file=sys.stderr)
    return subprocess.call(cmd, env=env)


def _print_gfxr_info(gfxr: Path, prefix: Optional[Path], lib_dir: Optional[Path]) -> None:
    info_bin = find_gfxrecon_tool("gfxrecon-info", prefix)
    if not info_bin:
        return
    env = os.environ.copy()
    if lib_dir:
        prepend_env_path(env, "LD_LIBRARY_PATH", str(lib_dir))
    print(f"[gfxrecord] Inspecting {gfxr}:", file=sys.stderr)
    subprocess.run([str(info_bin), str(gfxr)], env=env, check=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Record a GFXReconstruct (.gfxr) trace from a .exe game (via Wine/DXVK) or native Vulkan app."
    )
    p.add_argument("target", help="Path to game .exe (or native Vulkan executable).")
    p.add_argument(
        "--icd",
        default="lvp",
        help="Capture ICD: lvp (default), host (auto-detect hardware ICD), radv, anv, nvidia, or manifest JSON path.",
    )
    trigger = p.add_mutually_exclusive_group()
    trigger.add_argument(
        "--frame",
        type=int,
        default=None,
        help="Start frame index for deterministic capture (default: 2000, records --frame-count frames).",
    )
    trigger.add_argument(
        "--frames",
        default=None,
        help="Explicit GFXRECON_CAPTURE_FRAMES range (e.g. '2000-2004').",
    )
    trigger.add_argument(
        "--f12",
        action="store_true",
        help="Wait for F12 keypress to capture --frame-count frames.",
    )
    trigger.add_argument(
        "--hotkey",
        default=None,
        help="Trigger key name for interactive capture (e.g. F12, F11).",
    )
    p.add_argument(
        "--frame-count",
        type=int,
        default=5,
        help="Number of frames to capture (default: 5).",
    )
    p.add_argument(
        "-o",
        "--out",
        default=None,
        help="Output .gfxr path (default: gfxr/<stem>_<icd>_<frames>.gfxr).",
    )
    p.add_argument(
        "--bake-bcn",
        dest="bake_bcn",
        action="store_true",
        default=True,
        help="Re-capture a trimmed snapshot below VK_LAYER_BCN_BCnLayer to bake BCn textures to raw uncompressed images (default: enabled).",
    )
    p.add_argument(
        "--no-bake-bcn",
        dest="bake_bcn",
        action="store_false",
        help="Skip baking BCn textures to raw uncompressed images.",
    )
    p.add_argument(
        "--bake-icd",
        default=None,
        help="ICD to run the BCn bake pass on (default: same as --icd).",
    )
    p.add_argument(
        "--optimize",
        dest="optimize",
        action="store_true",
        default=True,
        help="Run gfxrecon-optimize on the captured .gfxr trace (default: enabled).",
    )
    p.add_argument(
        "--no-optimize",
        dest="optimize",
        action="store_false",
        help="Skip running gfxrecon-optimize on the captured trace.",
    )
    p.add_argument(
        "--no-aliasing-metadata",
        action="store_true",
        help="Pass --no-aliasing-metadata to gfxrecon-optimize.",
    )
    p.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep the unoptimized raw .gfxr alongside the optimized output.",
    )
    p.add_argument(
        "--compression",
        default="LZ4",
        choices=("NONE", "LZ4", "ZLIB", "ZSTD"),
        help="GFXRECON_CAPTURE_COMPRESSION_TYPE (default: LZ4).",
    )
    p.add_argument(
        "--memory-tracking",
        default="page_guard",
        choices=("page_guard", "assisted", "unassisted"),
        help="GFXRECON_MEMORY_TRACKING_MODE (default: page_guard).",
    )
    p.add_argument(
        "--dxvk-frame-rate",
        type=int,
        default=None,
        help="Optional DXVK_FRAME_RATE cap (e.g. 60 for deterministic pacing on host ICD).",
    )
    p.add_argument(
        "--windowed",
        default=None,
        help="Append Unity windowed flags (-screen-fullscreen 0 -screen-width W -screen-height H), e.g. 1280x720.",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Wall-clock timeout in seconds (default: 180 for frame trigger, 600 for hotkey).",
    )
    p.add_argument("--wine-bin", default="wine", help="Wine executable for .exe targets (default: wine).")
    p.add_argument("--wineprefix", default=None, help="Optional WINEPREFIX path.")
    p.add_argument("--dxvk-log-level", default="none", help="DXVK_LOG_LEVEL (default: none).")
    p.add_argument(
        "--log-level",
        default="info",
        choices=("debug", "info", "warning", "error", "fatal"),
        help="GFXRECON_LOG_LEVEL (default: info).",
    )
    p.add_argument(
        "--prefix",
        default=None,
        help="GFXReconstruct install prefix (default: third_party/prebuilts/gfxreconstruct).",
    )
    p.add_argument(
        "--cap-dir",
        default=None,
        help="Temporary directory for raw capture files and capture.log (default: auto mkdtemp).",
    )
    p.add_argument(
        "--env",
        action="append",
        default=[],
        help="Extra environment variable override KEY=VALUE (repeatable).",
    )
    p.add_argument("--print-env", action="store_true", help="Print resolved env vars and exit.")
    p.add_argument("--dry-run", action="store_true", help="Print exact command/env and exit.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    app_args: List[str] = []
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        app_args = raw_argv[sep + 1 :]
        raw_argv = raw_argv[:sep]

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    args.app_args = app_args
    if args.frame_count < 1:
        print("ERROR: --frame-count must be >= 1.", file=sys.stderr)
        return 2

    prefix = find_gfxrecon_prefix(Path(args.prefix) if args.prefix else None)
    layer_dir = find_gfxrecon_layer_dir(prefix)
    lib_dir = find_gfxrecon_lib_dir(prefix)
    if not layer_dir:
        print(
            "ERROR: VkLayer_gfxreconstruct.json not found. Run "
            "`python3 tools/setup_prebuilts.py --only gfxreconstruct --strict` or pass --prefix.",
            file=sys.stderr,
        )
        return 1

    target_path = Path(args.target).expanduser()
    is_exe = target_path.suffix.lower() == ".exe"
    icd_manifest, warnings = resolve_icd_manifest(args.icd)
    for w in warnings:
        print(f"[gfxrecord] WARNING: {w}", file=sys.stderr)

    mode_label, range_tag = _resolve_frame_spec(args)
    icd_tag = _slugify(args.icd.lower())
    if args.icd.lower() not in ("lvp", "lavapipe", "host", "auto", "hw", "radv", "anv", "nvidia"):
        icd_tag = _slugify(Path(icd_manifest).stem.replace("_icd", ""))

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
    else:
        stem = _slugify(target_path.stem.lower())
        out_path = DEFAULT_GFXR_DIR / f"{stem}_{icd_tag}_{range_tag}.gfxr"

    if args.cap_dir:
        cap_dir = Path(args.cap_dir).expanduser().resolve()
    elif args.dry_run or args.print_env:
        cap_dir = Path("/tmp/gfxrecord_cap_dryrun")
    else:
        cap_dir = Path(tempfile.mkdtemp(prefix="gfxrecord_cap_"))
    if not (args.dry_run or args.print_env):
        cap_dir.mkdir(parents=True, exist_ok=True)
    raw_capture_path = cap_dir / f"{out_path.stem}_raw.gfxr"
    capture_log = cap_dir / "capture.log"

    cmd: List[str] = []
    if is_exe:
        cmd.append(args.wine_bin)
    cmd.append(str(target_path))
    if args.windowed:
        w, h = _parse_resolution(args.windowed)
        cmd.extend(["-screen-fullscreen", "0", "-screen-width", str(w), "-screen-height", str(h)])
    cmd.extend(args.app_args)

    bake_enabled = args.bake_bcn
    if bake_enabled and detect_bcn_layer_manifest() is None:
        print(
            f"[gfxrecord] WARNING: {BCN_LAYER_NAME} (libbcn_layer.json) not found; skipping BCn bake pass.",
            file=sys.stderr,
        )
        bake_enabled = False
    extra_lead_in = bake_enabled and not args.frames

    env, delta = _build_capture_env(
        args,
        icd_manifest=icd_manifest,
        layer_dir=layer_dir,
        lib_dir=lib_dir,
        raw_capture_path=raw_capture_path,
        is_exe=is_exe,
        extra_lead_in=extra_lead_in,
    )

    if args.print_env:
        for k in sorted(delta):
            print(f"{k}={delta[k]}")
        return 0

    if args.dry_run:
        sys.stdout.write(format_shell_command(delta, cmd))
        print(
            f"# mode={mode_label} bake_bcn={bake_enabled} lead_in={extra_lead_in} "
            f"memory_tracking={args.memory_tracking} optimize={args.optimize} out={out_path}"
        )
        return 0

    if not target_path.is_file():
        print(f"ERROR: target executable not found: {target_path}", file=sys.stderr)
        return 1

    timeout_s = args.timeout
    if timeout_s is None:
        timeout_s = 600.0 if (args.f12 or args.hotkey) else 180.0

    print(f"[gfxrecord] Target:   {target_path} ({'Wine/DXVK' if is_exe else 'native'})", file=sys.stderr)
    print(f"[gfxrecord] ICD:      {icd_manifest}", file=sys.stderr)
    print(f"[gfxrecord] Trigger:  {mode_label}", file=sys.stderr)
    print(f"[gfxrecord] Bake BCn: {bake_enabled}", file=sys.stderr)
    print(f"[gfxrecord] Optimize: {args.optimize}", file=sys.stderr)
    print(f"[gfxrecord] Cap dir:  {cap_dir}", file=sys.stderr)
    print(f"[gfxrecord] Output:   {out_path}", file=sys.stderr)
    if args.f12 or args.hotkey:
        print(
            f"[gfxrecord] Press {args.hotkey or 'F12'} inside the game window when ready to record {args.frame_count} frame(s).",
            file=sys.stderr,
        )

    t0 = time.monotonic()
    finished = False
    with capture_log.open("w", encoding="utf-8", errors="replace") as log_fh:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                if capture_log.is_file():
                    text = capture_log.read_text(encoding="utf-8", errors="replace")
                    if FINISH_CAPTURE_MARKER in text:
                        finished = True
                        break
                if proc.poll() is not None:
                    break
                if time.monotonic() - t0 >= timeout_s:
                    print(f"[gfxrecord] Timeout reached ({timeout_s:.0f}s); stopping target.", file=sys.stderr)
                    break
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("[gfxrecord] Interrupted; cleaning up target process...", file=sys.stderr)
        finally:
            _cleanup_wine_processes(proc, target_path.name if is_exe else None)

    largest = _pick_largest_gfxr(cap_dir)
    if not largest or largest.stat().st_size == 0:
        print(f"ERROR: No .gfxr capture file produced in {cap_dir}. Check {capture_log}.", file=sys.stderr)
        return 1

    print(
        f"[gfxrecord] Captured {largest.name} ({largest.stat().st_size / (1024 * 1024):.2f} MiB, "
        f"marker_seen={finished}, elapsed={time.monotonic() - t0:.1f}s)",
        file=sys.stderr,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.keep_raw and (bake_enabled or args.optimize):
        raw_dest = out_path.with_name(f"{out_path.stem}_raw.gfxr")
        shutil.copy2(largest, raw_dest)
        print(f"[gfxrecord] Kept raw capture at {raw_dest}", file=sys.stderr)

    if bake_enabled:
        bake_rc = bake_bcn_trace(
            input_gfxr=largest,
            output_gfxr=out_path,
            icd=args.bake_icd or args.icd,
            compression=args.compression,
            memory_tracking=args.memory_tracking,
            prefix=prefix,
            optimize=args.optimize,
            no_aliasing_metadata=args.no_aliasing_metadata,
            keep_raw=False,
            log_level=args.log_level,
        )
        if bake_rc != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            print(
                f"[gfxrecord] WARNING: BCn bake failed (rc={bake_rc}); falling back to unbaked trace.",
                file=sys.stderr,
            )
            bake_enabled = False
    if not bake_enabled:
        if args.optimize:
            opt_rc = _run_optimize(
                input_gfxr=largest,
                output_gfxr=out_path,
                prefix=prefix,
                lib_dir=lib_dir,
                no_aliasing_metadata=args.no_aliasing_metadata,
            )
            if opt_rc != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
                print(
                    f"[gfxrecord] WARNING: gfxrecon-optimize failed (rc={opt_rc}); copying raw capture instead.",
                    file=sys.stderr,
                )
                shutil.copy2(largest, out_path)
            else:
                raw_mb = largest.stat().st_size / (1024 * 1024)
                opt_mb = out_path.stat().st_size / (1024 * 1024)
                print(
                    f"[gfxrecord] Optimized trace: {raw_mb:.2f} MiB -> {opt_mb:.2f} MiB ({out_path})",
                    file=sys.stderr,
                )
        else:
            shutil.copy2(largest, out_path)
            print(f"[gfxrecord] Saved unoptimized trace to {out_path}", file=sys.stderr)

    _print_gfxr_info(out_path, prefix, lib_dir)
    if not args.cap_dir and args.out:
        print(f"[gfxrecord] Capture log retained at {capture_log}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
