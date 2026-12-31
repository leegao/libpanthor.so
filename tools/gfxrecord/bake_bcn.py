#!/usr/bin/env python3
"""Offline BCn-to-uncompressed baker for GFXReconstruct (.gfxr) traces.

Replays an existing .gfxr on a fast GPU (default: host hardware ICD) with
`VK_LAYER_BCN_BCnLayer` placed *above* `VK_LAYER_LUNARG_gfxreconstruct`, and
captures a trimmed frame range starting at frame 2 (`2-<N>`). Because the BCn
compute dispatches finish during frame 1 / state load on the bake GPU, the
trimmed state snapshot records raw uncompressed (e.g. RGBA8) image data with
zero BCn formats and zero BCn compute dispatches in the output trace.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    BCN_LAYER_NAME,
    detect_bcn_layer_manifest,
    find_gfxrecon_layer_dir,
    find_gfxrecon_lib_dir,
    find_gfxrecon_prefix,
    find_gfxrecon_tool,
    format_shell_command,
    prepend_env_path,
    probe_trace_frame_count,
    resolve_icd_manifest,
)


def _pick_largest_gfxr(cap_dir: Path) -> Optional[Path]:
    files = sorted(cap_dir.glob("*.gfxr"), key=lambda p: p.stat().st_size, reverse=True)
    return files[0] if files else None


def build_bake_env(
    *,
    icd_manifest: str,
    layer_dir: Path,
    lib_dir: Optional[Path],
    raw_baked_path: Path,
    frames_spec: str,
    compression: str = "LZ4",
    memory_tracking: str = "page_guard",
    log_level: str = "info",
    extra_env: Sequence[str] = (),
) -> Tuple[Dict[str, str], Dict[str, str]]:
    env = os.environ.copy()
    delta: Dict[str, str] = {}

    def set_var(k: str, v: str) -> None:
        env[k] = v
        delta[k] = v

    set_var("VK_ICD_FILENAMES", icd_manifest)
    set_var("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    set_var("VK_LOADER_LAYERS_ENABLE", BCN_LAYER_NAME)
    prepend_env_path(env, "VK_ADD_LAYER_PATH", str(layer_dir))
    delta["VK_ADD_LAYER_PATH"] = env["VK_ADD_LAYER_PATH"]
    if lib_dir:
        prepend_env_path(env, "LD_LIBRARY_PATH", str(lib_dir))
        delta["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]

    # Layer ordering: BCn layer outermost (app-side), gfxreconstruct innermost
    # (ICD-side), so the trimmed snapshot records post-decode uncompressed images.
    set_var("VK_INSTANCE_LAYERS", f"{BCN_LAYER_NAME}:VK_LAYER_LUNARG_gfxreconstruct")
    set_var("ENABLE_BCN_COMPUTE", "1")

    set_var("GFXRECON_CAPTURE_FILE", str(raw_baked_path))
    set_var("GFXRECON_CAPTURE_FILE_TIMESTAMP", "false")
    set_var("GFXRECON_CAPTURE_COMPRESSION_TYPE", compression)
    set_var("GFXRECON_CAPTURE_FRAMES", frames_spec)
    # Default to page_guard so trimmed captures do not replay full raw
    # FillMemory writes over driver-internal metadata (e.g. AFBC headers).
    # Pass --memory-tracking unassisted only as an explicit workaround if
    # page_guard triggers SIGSEGV/overhead on a large state load.
    set_var("GFXRECON_MEMORY_TRACKING_MODE", memory_tracking)
    set_var("GFXRECON_LOG_LEVEL", log_level)

    for item in extra_env:
        if "=" not in item:
            raise ValueError(f"Invalid --env '{item}'; expected KEY=VALUE.")
        k, v = item.split("=", 1)
        set_var(k, v)

    return env, delta


def bake_bcn_trace(
    *,
    input_gfxr: Path,
    output_gfxr: Path,
    icd: str = "host",
    frames_spec: Optional[str] = None,
    compression: str = "LZ4",
    memory_mode: str = "rebind",
    memory_tracking: str = "page_guard",
    prefix: Optional[Path] = None,
    optimize: bool = True,
    no_aliasing_metadata: bool = False,
    keep_raw: bool = False,
    log_level: str = "info",
    extra_env: Sequence[str] = (),
    timeout_s: Optional[float] = 300.0,
    cap_dir: Optional[Path] = None,
) -> int:
    """Re-capture *input_gfxr* with BCn textures baked into raw uncompressed images."""
    if not input_gfxr.is_file():
        print(f"ERROR: input trace not found: {input_gfxr}", file=sys.stderr)
        return 1

    bcn_manifest = detect_bcn_layer_manifest()
    if not bcn_manifest:
        print(
            f"ERROR: {BCN_LAYER_NAME} (libbcn_layer.json) not found; cannot bake BCn textures.",
            file=sys.stderr,
        )
        return 1

    resolved_prefix = find_gfxrecon_prefix(prefix)
    layer_dir = find_gfxrecon_layer_dir(resolved_prefix)
    lib_dir = find_gfxrecon_lib_dir(resolved_prefix)
    replay_bin = find_gfxrecon_tool("gfxrecon-replay", resolved_prefix)
    if not layer_dir or not replay_bin:
        print(
            "ERROR: gfxrecon-replay or VkLayer_gfxreconstruct.json not found. Pass --prefix.",
            file=sys.stderr,
        )
        return 1

    icd_manifest, warnings = resolve_icd_manifest(icd)
    for w in warnings:
        print(f"[bake_bcn] WARNING: {w}", file=sys.stderr)

    if frames_spec is None:
        total_frames = probe_trace_frame_count(input_gfxr, resolved_prefix)
        if total_frames is None:
            print(
                "[bake_bcn] WARNING: Could not detect total frame count; defaulting to '2-5'.",
                file=sys.stderr,
            )
            frames_spec = "2-5"
        elif total_frames < 2:
            print(
                f"ERROR: Trace has only {total_frames} frame(s); need >= 2 frames so frame 1 "
                "can finish BCn decode before the frame-2 state snapshot.",
                file=sys.stderr,
            )
            return 2
        else:
            frames_spec = f"2-{total_frames}"

    owns_tmp = cap_dir is None
    work_dir = cap_dir.resolve() if cap_dir else Path(tempfile.mkdtemp(prefix="gfxrecord_bake_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_baked_path = work_dir / f"{output_gfxr.stem}_baked_raw.gfxr"

    cmd: List[str] = [
        str(replay_bin),
        "--remove-unsupported",
        "-m",
        memory_mode,
        str(input_gfxr),
    ]
    env, _ = build_bake_env(
        icd_manifest=icd_manifest,
        layer_dir=layer_dir,
        lib_dir=lib_dir,
        raw_baked_path=raw_baked_path,
        frames_spec=frames_spec,
        compression=compression,
        memory_tracking=memory_tracking,
        log_level=log_level,
        extra_env=extra_env,
    )

    print(f"[bake_bcn] Input:  {input_gfxr}", file=sys.stderr)
    print(f"[bake_bcn] ICD:    {icd_manifest}", file=sys.stderr)
    print(f"[bake_bcn] Frames: {frames_spec} (skipping frame 1 so BCn decode finishes)", file=sys.stderr)
    print(f"[bake_bcn] MemTrk: {memory_tracking}", file=sys.stderr)
    print(f"[bake_bcn] Output: {output_gfxr}", file=sys.stderr)

    t0 = time.monotonic()
    try:
        res = subprocess.run(cmd, env=env, timeout=timeout_s, check=False)
        if res.returncode != 0:
            print(f"[bake_bcn] WARNING: gfxrecon-replay exited with rc={res.returncode}", file=sys.stderr)
    except subprocess.TimeoutExpired:
        print(f"[bake_bcn] ERROR: gfxrecon-replay timed out after {timeout_s:.0f}s.", file=sys.stderr)
        if owns_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)
        return 124

    baked = _pick_largest_gfxr(work_dir)
    if not baked or baked.stat().st_size == 0:
        print(f"ERROR: No baked .gfxr produced in {work_dir}.", file=sys.stderr)
        if owns_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)
        return 1

    in_mb = input_gfxr.stat().st_size / (1024 * 1024)
    baked_mb = baked.stat().st_size / (1024 * 1024)
    print(
        f"[bake_bcn] Baked {baked.name} ({in_mb:.2f} MiB -> {baked_mb:.2f} MiB, "
        f"elapsed={time.monotonic() - t0:.1f}s)",
        file=sys.stderr,
    )

    output_gfxr.parent.mkdir(parents=True, exist_ok=True)
    if optimize:
        if keep_raw:
            raw_dest = output_gfxr.with_name(f"{output_gfxr.stem}_baked_raw.gfxr")
            shutil.copy2(baked, raw_dest)
            print(f"[bake_bcn] Kept unoptimized baked trace at {raw_dest}", file=sys.stderr)
        opt_bin = find_gfxrecon_tool("gfxrecon-optimize", resolved_prefix)
        if not opt_bin:
            print("[bake_bcn] WARNING: gfxrecon-optimize not found; saving unoptimized baked trace.", file=sys.stderr)
            shutil.copy2(baked, output_gfxr)
        else:
            opt_env = os.environ.copy()
            if lib_dir:
                prepend_env_path(opt_env, "LD_LIBRARY_PATH", str(lib_dir))
            opt_cmd = [str(opt_bin)]
            if no_aliasing_metadata:
                opt_cmd.append("--no-aliasing-metadata")
            opt_cmd.extend([str(baked), str(output_gfxr)])
            print(f"[bake_bcn] Optimizing: {' '.join(opt_cmd)}", file=sys.stderr)
            opt_rc = subprocess.call(opt_cmd, env=opt_env)
            if opt_rc != 0 or not output_gfxr.is_file() or output_gfxr.stat().st_size == 0:
                print(
                    f"[bake_bcn] WARNING: gfxrecon-optimize failed (rc={opt_rc}); copying baked raw instead.",
                    file=sys.stderr,
                )
                shutil.copy2(baked, output_gfxr)
            else:
                opt_mb = output_gfxr.stat().st_size / (1024 * 1024)
                print(
                    f"[bake_bcn] Optimized baked trace: {baked_mb:.2f} MiB -> {opt_mb:.2f} MiB ({output_gfxr})",
                    file=sys.stderr,
                )
    else:
        shutil.copy2(baked, output_gfxr)
        print(f"[bake_bcn] Saved unoptimized baked trace to {output_gfxr}", file=sys.stderr)

    if owns_tmp:
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bake BCn textures in an existing .gfxr trace into raw uncompressed images "
        "by re-capturing a trimmed snapshot below VK_LAYER_BCN_BCnLayer."
    )
    p.add_argument("input", help="Input .gfxr trace path.")
    p.add_argument(
        "-o",
        "--out",
        default=None,
        help="Output .gfxr path (default: <input_stem>_nobcn.gfxr beside input).",
    )
    p.add_argument(
        "--icd",
        default="host",
        help="ICD to run the BCn compute decode on: host (default), radv, anv, nvidia, lvp, or manifest path.",
    )
    p.add_argument(
        "--frames",
        default=None,
        help="Explicit GFXRECON_CAPTURE_FRAMES range for the re-capture (default: 2-<total_frames>).",
    )
    p.add_argument(
        "--compression",
        default="LZ4",
        choices=("NONE", "LZ4", "ZLIB", "ZSTD"),
        help="GFXRECON_CAPTURE_COMPRESSION_TYPE (default: LZ4).",
    )
    p.add_argument(
        "--memory-mode",
        default="rebind",
        choices=("snapshot", "rebind", "unmapped"),
        help="gfxrecon-replay memory translation mode (default: rebind).",
    )
    p.add_argument(
        "--memory-tracking",
        default="page_guard",
        choices=("page_guard", "assisted", "unassisted"),
        help="GFXRECON_MEMORY_TRACKING_MODE for the re-capture (default: page_guard).",
    )
    p.add_argument(
        "--optimize",
        dest="optimize",
        action="store_true",
        default=True,
        help="Run gfxrecon-optimize on the baked trace (default: enabled).",
    )
    p.add_argument(
        "--no-optimize",
        dest="optimize",
        action="store_false",
        help="Skip running gfxrecon-optimize.",
    )
    p.add_argument(
        "--no-aliasing-metadata",
        action="store_true",
        help="Pass --no-aliasing-metadata to gfxrecon-optimize.",
    )
    p.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep the unoptimized baked .gfxr alongside the optimized output.",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Wall-clock timeout in seconds for gfxrecon-replay (default: 300).",
    )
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
        help="Optional working directory for intermediate baked capture files.",
    )
    p.add_argument(
        "--env",
        action="append",
        default=[],
        help="Extra environment variable override KEY=VALUE (repeatable).",
    )
    p.add_argument("--dry-run", action="store_true", help="Print exact command/env and exit.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    input_path = Path(args.input).expanduser().resolve()
    out_path = (
        Path(args.out).expanduser().resolve()
        if args.out
        else input_path.with_name(f"{input_path.stem}_nobcn.gfxr")
    )
    prefix = find_gfxrecon_prefix(Path(args.prefix) if args.prefix else None)

    if args.dry_run:
        layer_dir = find_gfxrecon_layer_dir(prefix) or Path("<layer_dir>")
        lib_dir = find_gfxrecon_lib_dir(prefix)
        replay_bin = find_gfxrecon_tool("gfxrecon-replay", prefix) or Path("gfxrecon-replay")
        icd_manifest, _ = resolve_icd_manifest(args.icd)
        total = probe_trace_frame_count(input_path, prefix) if input_path.is_file() else None
        frames_spec = args.frames or (f"2-{total}" if total and total >= 2 else "2-5")
        _, delta = build_bake_env(
            icd_manifest=icd_manifest,
            layer_dir=layer_dir,
            lib_dir=lib_dir,
            raw_baked_path=Path(f"/tmp/gfxrecord_bake_dryrun/{out_path.stem}_baked_raw.gfxr"),
            frames_spec=frames_spec,
            compression=args.compression,
            memory_tracking=args.memory_tracking,
            log_level=args.log_level,
            extra_env=args.env,
        )
        cmd = [str(replay_bin), "--remove-unsupported", "-m", args.memory_mode, str(input_path)]
        sys.stdout.write(format_shell_command(delta, cmd))
        print(
            f"# frames={frames_spec} memory_tracking={args.memory_tracking} "
            f"optimize={args.optimize} out={out_path}"
        )
        return 0

    return bake_bcn_trace(
        input_gfxr=input_path,
        output_gfxr=out_path,
        icd=args.icd,
        frames_spec=args.frames,
        compression=args.compression,
        memory_mode=args.memory_mode,
        memory_tracking=args.memory_tracking,
        prefix=prefix,
        optimize=args.optimize,
        no_aliasing_metadata=args.no_aliasing_metadata,
        keep_raw=args.keep_raw,
        log_level=args.log_level,
        extra_env=args.env,
        timeout_s=args.timeout,
        cap_dir=Path(args.cap_dir).expanduser() if args.cap_dir else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
