#!/usr/bin/env python3
"""Replay a .gfxr sample on panvk-libpanthor or ddk_r54p3_google-libmali_kbase.

Supports:
  - Host ICD selection: `lvp` (default) or `host` (auto-detected hardware ICD) / `radv` / `anv` / `nvidia`
  - Guest driver selection: `panvk-libpanthor` (`panvk`) or `ddk_r54p3_google-libmali_kbase` (`ddk_r54p3`)
  - Shader execution backend: `valhall2spirv`, `nterp`, or `lockstep`
  - Common log/debug/runtime flags from docs/config.md
  - Optional automatic vanilla LVP control replay + automatic mismatch collation & triage
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    BCN_LAYER_NAME,
    DEFAULT_BUILD_DIR,
    DEFAULT_PREBUILTS_DIR,
    REPO_ROOT,
    SPV_LEGALIZE_LAYER_NAME,
    detect_bcn_layer_manifest,
    find_gfxrecon_lib_dir,
    find_gfxrecon_prefix,
    find_gfxrecon_tool,
    format_shell_command,
    normalize_driver,
    prepend_env_path,
    probe_trace_frame_count,
    resolve_icd_manifest,
    resolve_vulkend_host_icd,
)
from triage import print_triage_console, run_triage  # noqa: E402


def _build_replay_env(
    args: argparse.Namespace,
    *,
    driver: str,
    host_icd_so: str,
    out_dir: Path,
    build_dir: Path,
    prebuilts_dir: Path,
    gfxrecon_lib_dir: Optional[Path],
    create_dirs: bool = True,
) -> Tuple[Dict[str, str], Dict[str, str], List[str]]:
    env = os.environ.copy()
    delta: Dict[str, str] = {}
    warnings: List[str] = []

    def set_var(k: str, v: str) -> None:
        env[k] = v
        delta[k] = v

    # Execution backend (matches CI workflow_dispatch modes).
    if args.backend == "nterp":
        set_var("PANTHOR_EXEC_BACKEND", "nterp")
        set_var("PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK", "1")
        set_var("PANTHOR_VULKEND_LOCKSTEP", "0")
        default_exec_debug = 0
    elif args.backend == "lockstep":
        set_var("PANTHOR_EXEC_BACKEND", "valhall2spirv")
        set_var("PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK", "1")
        set_var("PANTHOR_VULKEND_LOCKSTEP", "1")
        lockstep_dir = out_dir / "lockstep_repro"
        if create_dirs:
            lockstep_dir.mkdir(parents=True, exist_ok=True)
        set_var("VULKEND_LOCKSTEP_REPRO_DIR", str(lockstep_dir))
        set_var("VULKEND_REPRO_DIR", str(lockstep_dir))
        if args.lockstep_max_draws is not None:
            set_var("PANTHOR_VULKEND_LOCKSTEP_MAX_DRAWS", str(args.lockstep_max_draws))
        if args.lockstep_max_pixels is not None:
            set_var("PANTHOR_VULKEND_LOCKSTEP_MAX_PIXELS", str(args.lockstep_max_pixels))
        default_exec_debug = 2
    else:
        set_var("PANTHOR_EXEC_BACKEND", "valhall2spirv")
        set_var("PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK", "1" if args.allow_fallback else "0")
        set_var("PANTHOR_VULKEND_LOCKSTEP", "0")
        default_exec_debug = 0

    set_var("VULKEND_HOST_ICD", host_icd_so)
    set_var("MALI_EMU_LOG_LEVEL", args.log_level)
    set_var(
        "PANTHOR_EXEC_DEBUG",
        str(args.exec_debug if args.exec_debug is not None else default_exec_debug),
    )

    # Common docs/config.md flags.
    if args.strict:
        set_var("PANTHOR_STRICT_EMU", "1")
        if not args.allow_fallback:
            set_var("PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK", "0")
    if args.allow_fallback:
        set_var("PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK", "1")
    if args.vulkend_debug:
        set_var("VULKEND_DEBUG", "1")
    if args.vulkend_profile is not None:
        set_var("VULKEND_PROFILE", str(args.vulkend_profile))
    if args.unwind_on_error is True:
        set_var("MALI_EMU_UNWIND_ON_ERROR", "1")
    elif args.unwind_on_error is False:
        set_var("MALI_EMU_UNWIND_ON_ERROR", "0")
    if args.backtrace:
        set_var("MALI_EMU_BACKTRACE", args.backtrace)
    if args.flight_recorder is not None:
        set_var("MALI_EMU_FLIGHT_RECORDER", str(args.flight_recorder))
        set_var("MALI_EMU_FLIGHT_RECORDER_FILE", str(out_dir / "flight_recorder"))
        set_var("MALI_EMU_FLIGHT_RECORDER_DUMP_ON_SIGNAL", "1")
    if args.emu_dump or args.emu_dump_dir:
        dump_dir = Path(args.emu_dump_dir) if args.emu_dump_dir else (out_dir / "emu_dump")
        if create_dirs:
            dump_dir.mkdir(parents=True, exist_ok=True)
        set_var("PANTHOR_EMU_DUMP_DIR", str(dump_dir))
        set_var("KBASE_EMU_DUMP_DIR", str(dump_dir))
    if args.dump_passes or args.dump_passes_dir:
        passes_dir = Path(args.dump_passes_dir) if args.dump_passes_dir else (out_dir / "dump_passes")
        if create_dirs:
            passes_dir.mkdir(parents=True, exist_ok=True)
        set_var("PANTHOR_DUMP_PASSES", str(passes_dir))
    if args.trace_json:
        trace_file = out_dir / "vulkend_trace.json"
        set_var("VULKEND_TRACE_JSON", str(trace_file))
    if args.gpu_arch:
        set_var("PANTHOR_GPU_ARCH", args.gpu_arch)
    if args.strict_fp:
        set_var("VALHALL2SPIRV_STRICT_FP", "1")
    if args.dump_spv:
        spv_dir = out_dir / "spv_dump"
        if create_dirs:
            spv_dir.mkdir(parents=True, exist_ok=True)
        set_var("VALHALL2SPIRV_DUMP_DIR", str(spv_dir))
    if args.validate_spirv:
        set_var("VALHALL2SPIRV_VALIDATE_SPIRV", "1")
    if args.no_spv_cache:
        set_var("VALHALL2SPIRV_CACHE_DISABLE", "1")
        set_var("VULKEND_SPV_DISK_CACHE", "0")
    elif args.spv_disk_cache:
        set_var("VULKEND_SPV_DISK_CACHE", "1")
    if args.demand_d2h is True:
        set_var("VULKEND_DEMAND_D2H", "1")
    elif args.demand_d2h is False:
        set_var("VULKEND_DEMAND_D2H", "0")

    # Loader & optional BCn layer.
    set_var("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    bcn_manifest = detect_bcn_layer_manifest()
    if args.bcn_layer is True or (args.bcn_layer is None and bcn_manifest is not None):
        if bcn_manifest is None:
            warnings.append(
                f"{BCN_LAYER_NAME} requested but libbcn_layer.json was not found."
            )
        else:
            set_var("VK_LOADER_LAYERS_ENABLE", BCN_LAYER_NAME)
            set_var("ENABLE_BCN_COMPUTE", "1")

    # Preserve ASan if preloaded by caller.
    asan_entries = [
        tok for tok in env.get("LD_PRELOAD", "").replace(":", " ").split()
        if "asan" in Path(tok).name.lower()
    ]

    if gfxrecon_lib_dir:
        prepend_env_path(env, "LD_LIBRARY_PATH", str(gfxrecon_lib_dir))

    if driver == "panvk-libpanthor":
        panfrost_icd = prebuilts_dir / "vulkan_panfrost/headed/panfrost_devenv_icd.x86_64.json"
        if not panfrost_icd.is_file():
            panfrost_icd = prebuilts_dir / "vulkan_panfrost/headless/panfrost_devenv_icd.x86_64.json"
        preload_so = build_dir / "libpanthor_emu.so"
        set_var("VK_ICD_FILENAMES", str(panfrost_icd))
        set_var("PAN_I_WANT_A_BROKEN_VULKAN_DRIVER", "1")
        set_var("PANTHOR_EMU_FW_DIR", str(REPO_ROOT / "firmware"))
        set_var("LD_PRELOAD", ":".join([*asan_entries, str(preload_so)]))
        if gfxrecon_lib_dir:
            delta["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]
        env.pop("MALI_VULKAN_ICD_AUTO_BOOTSTRAP", None)
        env.pop("MALI_VULKAN_ICD_DDK_SO", None)
    else:
        ddk_dir = prebuilts_dir / "ddk_r54p3_vulkan_icd"
        ddk_icd = ddk_dir / "mali_google_r54p3_icd_kbase_direct.x86_64.json"
        kbase_dir = build_dir / "mali_kbase_ko"
        preload_so = kbase_dir / "libmali_kbase_emu.so"
        spv_legalize_dir = build_dir / "tools/spv_legalize_layer"

        prepend_env_path(env, "LD_LIBRARY_PATH", str(kbase_dir))
        prepend_env_path(env, "LD_LIBRARY_PATH", str(ddk_dir))
        delta["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]
        set_var("VK_ICD_FILENAMES", str(ddk_icd))
        set_var("MALI_VULKAN_ICD_AUTO_BOOTSTRAP", "1")
        set_var("MALI_VULKAN_ICD_DDK_SO", str(ddk_dir / "libGLES_mali.so"))
        set_var("LD_PRELOAD", ":".join([*asan_entries, str(preload_so)]))

        if spv_legalize_dir.is_dir():
            prepend_env_path(env, "VK_ADD_LAYER_PATH", str(spv_legalize_dir))
            delta["VK_ADD_LAYER_PATH"] = env["VK_ADD_LAYER_PATH"]
            prepend_env_path(env, "VK_INSTANCE_LAYERS", SPV_LEGALIZE_LAYER_NAME)
            delta["VK_INSTANCE_LAYERS"] = env["VK_INSTANCE_LAYERS"]
        else:
            warnings.append(
                f"{SPV_LEGALIZE_LAYER_NAME} dir missing at {spv_legalize_dir}; "
                "build target `VkLayer_panthor_spv_legalize` for DDK r54p3."
            )

        if args.spv_legalize_log:
            set_var("PANTHOR_SPV_LEGALIZE_LOG", "1")
        if args.sync_doorbell:
            set_var("KBASE_EMU_SYNC_DOORBELL", "1")
        if args.kern_log:
            set_var("KBASE_EMU_KERN_LOG", "1")
        if args.debug_fault:
            set_var("KBASE_EMU_DEBUG_FAULT", "1")
        if args.mali_debug_flags is not None:
            set_var("MALI_SO_DEBUG_FLAGS", str(args.mali_debug_flags))

    # User escape hatch for any other env flag from docs/config.md.
    for item in args.env:
        if "=" not in item:
            raise ValueError(f"Invalid --env '{item}'; expected KEY=VALUE.")
        k, v = item.split("=", 1)
        set_var(k, v)

    return env, delta, warnings


def _max_frame_from_range(frames_range: str) -> Optional[int]:
    """Return the highest 1-based frame index in a gfxrecon --screenshots spec."""
    max_frame: Optional[int] = None
    for part in frames_range.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bounds = tok.split("-", 1)
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                return None
            hi = int(bounds[1].strip())
        elif tok.isdigit():
            hi = int(tok)
        else:
            return None
        if hi <= 0:
            return None
        max_frame = hi if max_frame is None else max(max_frame, hi)
    return max_frame


def _run_subprocess_logged(
    cmd: List[str],
    env: Dict[str, str],
    log_path: Path,
    timeout_s: float,
) -> Tuple[int, bool, float]:
    t0 = time.monotonic()
    timed_out = False
    with log_path.open("w", encoding="utf-8", errors="replace") as log_fh:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            rc = 124
        except KeyboardInterrupt:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            proc.wait()
            rc = 130
    return rc, timed_out, time.monotonic() - t0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Replay a .gfxr trace on panvk-libpanthor or ddk_r54p3_google-libmali_kbase with auto-triage."
    )
    p.add_argument("trace", help="Path to input .gfxr capture file.")
    p.add_argument(
        "--driver",
        default="panvk-libpanthor",
        help="Target Mali driver: panvk-libpanthor (panvk) or ddk_r54p3_google-libmali_kbase (ddk_r54p3).",
    )
    p.add_argument(
        "--host",
        default="lvp",
        help="Host Vulkan ICD for vulkend: lvp (default), host (auto hardware ICD), radv, anv, nvidia, or .so/.json path.",
    )
    p.add_argument(
        "--backend",
        choices=("valhall2spirv", "nterp", "lockstep"),
        default="valhall2spirv",
        help="Shader execution backend (default: valhall2spirv).",
    )
    p.add_argument(
        "--frames",
        default=None,
        help="Screenshot frame range (e.g. '1-5'). Defaults to auto-detected trace count or '1-5'.",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for screenshots, logs, debug artifacts, and triage/ report.",
    )
    p.add_argument(
        "--control-dir",
        default=None,
        help="Reuse existing vanilla LVP control screenshots instead of re-running control.",
    )
    p.add_argument(
        "--skip-control",
        action="store_true",
        help="Skip running the vanilla LVP control replay.",
    )
    p.add_argument(
        "--no-triage",
        action="store_true",
        help="Skip automatic triage and report generation.",
    )
    p.add_argument("--timeout", type=float, default=120.0, help="Replay timeout in seconds (default: 120).")
    p.add_argument("--sync", dest="sync", action="store_true", default=True, help="Pass --sync to gfxrecon-replay (default).")
    p.add_argument("--no-sync", dest="sync", action="store_false", help="Omit --sync from gfxrecon-replay.")
    p.add_argument("--bcn-layer", dest="bcn_layer", action="store_true", default=None, help="Force enable VK_LAYER_BCN_BCnLayer.")
    p.add_argument("--no-bcn-layer", dest="bcn_layer", action="store_false", help="Disable VK_LAYER_BCN_BCnLayer.")

    # Logging & debug flags (docs/config.md).
    dbg = p.add_argument_group("Logging & Debug Flags (docs/config.md)")
    dbg.add_argument(
        "--log-level",
        default="error",
        choices=("off", "error", "warn", "info", "debug", "verbose", "trace"),
        help="MALI_EMU_LOG_LEVEL (default: error).",
    )
    dbg.add_argument(
        "--exec-debug",
        type=int,
        choices=(0, 1, 2, 3),
        default=None,
        help="PANTHOR_EXEC_DEBUG (default: 2 for lockstep, 0 otherwise).",
    )
    dbg.add_argument("--vulkend-debug", action="store_true", help="Enable VULKEND_DEBUG=1.")
    dbg.add_argument("--vulkend-profile", type=int, choices=(1, 2), default=None, help="Set VULKEND_PROFILE=1|2.")
    dbg.add_argument("--strict", action="store_true", help="Enable PANTHOR_STRICT_EMU=1.")
    dbg.add_argument("--allow-fallback", action="store_true", help="Enable PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=1.")
    dbg.add_argument("--unwind-on-error", dest="unwind_on_error", action="store_true", default=None)
    dbg.add_argument("--no-unwind-on-error", dest="unwind_on_error", action="store_false")
    dbg.add_argument("--backtrace", default=None, help="MALI_EMU_BACKTRACE categories (e.g. csf,panthor,kbase,all).")
    dbg.add_argument("--flight-recorder", type=int, default=None, help="MALI_EMU_FLIGHT_RECORDER ring capacity.")
    dbg.add_argument("--emu-dump", action="store_true", help="Dump CSF/regs/objc into <out-dir>/emu_dump.")
    dbg.add_argument("--emu-dump-dir", default=None, help="Explicit PANTHOR_EMU_DUMP_DIR / KBASE_EMU_DUMP_DIR.")
    dbg.add_argument("--dump-passes", action="store_true", help="Dump render passes into <out-dir>/dump_passes.")
    dbg.add_argument("--dump-passes-dir", default=None, help="Explicit PANTHOR_DUMP_PASSES directory.")
    dbg.add_argument("--trace-json", action="store_true", help="Write Perfetto trace to <out-dir>/vulkend_trace.json.")
    dbg.add_argument(
        "--gpu-arch",
        choices=("v10", "g610", "v11", "g715", "v12", "g720", "v13", "g725"),
        default=None,
        help="PANTHOR_GPU_ARCH virtual GPU profile.",
    )
    dbg.add_argument("--strict-fp", action="store_true", help="Enable VALHALL2SPIRV_STRICT_FP=1.")
    dbg.add_argument("--dump-spv", action="store_true", help="Dump translated SPIR-V into <out-dir>/spv_dump.")
    dbg.add_argument("--validate-spirv", action="store_true", help="Enable VALHALL2SPIRV_VALIDATE_SPIRV=1.")
    dbg.add_argument("--no-spv-cache", action="store_true", help="Disable valhall2spirv and vulkend SPIR-V disk caches.")
    dbg.add_argument("--spv-disk-cache", action="store_true", help="Enable VULKEND_SPV_DISK_CACHE=1.")
    dbg.add_argument("--demand-d2h", dest="demand_d2h", action="store_true", default=None)
    dbg.add_argument("--no-demand-d2h", dest="demand_d2h", action="store_false")
    dbg.add_argument("--lockstep-max-draws", type=int, default=None)
    dbg.add_argument("--lockstep-max-pixels", type=int, default=None)

    # DDK-specific flags.
    ddk = p.add_argument_group("DDK r54p3 / mali_kbase Flags")
    ddk.add_argument("--spv-legalize-log", action="store_true", help="Enable PANTHOR_SPV_LEGALIZE_LOG=1.")
    ddk.add_argument("--sync-doorbell", action="store_true", help="Enable KBASE_EMU_SYNC_DOORBELL=1.")
    ddk.add_argument("--kern-log", action="store_true", help="Enable KBASE_EMU_KERN_LOG=1.")
    ddk.add_argument("--debug-fault", action="store_true", help="Enable KBASE_EMU_DEBUG_FAULT=1.")
    ddk.add_argument("--mali-debug-flags", type=int, default=None, help="Set MALI_SO_DEBUG_FLAGS.")

    # Diff thresholds & paths.
    p.add_argument("--threshold", type=float, default=2.0, help="Per-pixel channel delta threshold (default: 2.0).")
    p.add_argument("--max-mae", type=float, default=1.0, help="Max allowed frame MAE before mismatch (default: 1.0).")
    p.add_argument("--max-pct-diff", type=float, default=1.0, help="Max allowed pct pixels > threshold (default: 1.0).")
    p.add_argument("--build-dir", default=str(DEFAULT_BUILD_DIR), help="CMake build directory.")
    p.add_argument("--prebuilts-dir", default=str(DEFAULT_PREBUILTS_DIR), help="Prebuilts directory.")
    p.add_argument("--prefix", default=None, help="GFXReconstruct install prefix.")
    p.add_argument("--env", action="append", default=[], help="Extra env var KEY=VALUE (repeatable).")
    p.add_argument("--print-env", action="store_true", help="Print resolved env vars and exit.")
    p.add_argument("--dry-run", action="store_true", help="Print exact command/env and exit.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    driver = normalize_driver(args.driver)
    trace_path = Path(args.trace).expanduser().resolve()
    build_dir = Path(args.build_dir).expanduser().resolve()
    prebuilts_dir = Path(args.prebuilts_dir).expanduser().resolve()
    prefix = find_gfxrecon_prefix(Path(args.prefix) if args.prefix else None)
    replay_bin = find_gfxrecon_tool("gfxrecon-replay", prefix)
    gfxrecon_lib_dir = find_gfxrecon_lib_dir(prefix)

    if not replay_bin:
        print(
            "ERROR: gfxrecon-replay not found. Run "
            "`python3 tools/setup_prebuilts.py --only gfxreconstruct --strict` or pass --prefix.",
            file=sys.stderr,
        )
        return 1

    host_icd_so, host_warnings = resolve_vulkend_host_icd(args.host)
    for w in host_warnings:
        print(f"[gfxrecord] WARNING: {w}", file=sys.stderr)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    sample_slug = trace_path.stem
    driver_short = "panvk" if driver == "panvk-libpanthor" else "ddk_r54p3"
    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else (build_dir / "gfxrecord_runs" / f"{sample_slug}_{driver_short}_{args.backend}_{ts}")
    )

    if not args.dry_run and not args.print_env:
        out_dir.mkdir(parents=True, exist_ok=True)
    test_shots_dir = out_dir / "screenshots"
    if not args.dry_run and not args.print_env:
        test_shots_dir.mkdir(parents=True, exist_ok=True)

    frames_range = args.frames
    if not frames_range:
        if not args.dry_run and not args.print_env and trace_path.is_file():
            count = probe_trace_frame_count(trace_path, prefix)
            frames_range = f"1-{count}" if count and count > 0 else "1-5"
        else:
            frames_range = "1-5"

    env, delta, warnings = _build_replay_env(
        args,
        driver=driver,
        host_icd_so=host_icd_so,
        out_dir=out_dir,
        build_dir=build_dir,
        prebuilts_dir=prebuilts_dir,
        gfxrecon_lib_dir=gfxrecon_lib_dir,
        create_dirs=not (args.dry_run or args.print_env),
    )
    for w in warnings:
        print(f"[gfxrecord] WARNING: {w}", file=sys.stderr)

    max_frame = _max_frame_from_range(frames_range)
    replay_cmd = [
        str(replay_bin),
        "-m",
        "rebind",
    ]
    if args.sync:
        replay_cmd.append("--sync")
    replay_cmd.extend([
        "--remove-unsupported",
        "--swapchain",
        "offscreen",
        "--screenshots",
        frames_range,
        "--screenshot-dir",
        str(test_shots_dir),
        "--screenshot-format",
        "png",
        "--screenshot-prefix",
        f"{sample_slug}_{driver_short}",
    ])
    if max_frame is not None:
        replay_cmd.extend([
            "--measurement-frame-range",
            f"1-{max_frame + 1}",
            "--quit-after-measurement-range",
            "--measurement-file",
            str(out_dir / "measurements.json"),
        ])
    replay_cmd.append(str(trace_path))

    if args.print_env:
        for k in sorted(delta):
            print(f"{k}={delta[k]}")
        return 0

    if args.dry_run:
        sys.stdout.write(format_shell_command(delta, replay_cmd))
        print(f"# driver={driver} host_icd_so={host_icd_so} backend={args.backend} frames={frames_range}")
        return 0

    if not trace_path.is_file():
        print(f"ERROR: trace file not found: {trace_path}", file=sys.stderr)
        return 1

    # Save exact reproducer script right away.
    repro_sh = out_dir / "repro.sh"
    repro_sh.write_text(format_shell_command(delta, replay_cmd), encoding="utf-8")
    repro_sh.chmod(0o755)

    # Optional vanilla LVP control replay.
    control_dir: Optional[Path] = Path(args.control_dir).expanduser().resolve() if args.control_dir else None
    control_log: Optional[Path] = None
    if control_dir is None and not args.skip_control:
        control_dir = out_dir / "control_screenshots"
        control_dir.mkdir(parents=True, exist_ok=True)
        control_log = out_dir / "control.log"
        lvp_manifest, _ = resolve_icd_manifest("lvp")
        ctrl_env = os.environ.copy()
        ctrl_env["VK_ICD_FILENAMES"] = lvp_manifest
        ctrl_env["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"
        if gfxrecon_lib_dir:
            prepend_env_path(ctrl_env, "LD_LIBRARY_PATH", str(gfxrecon_lib_dir))
        ctrl_cmd = [
            str(replay_bin),
            "-m",
            "rebind",
            "--remove-unsupported",
            "--swapchain",
            "offscreen",
            "--screenshots",
            frames_range,
            "--screenshot-dir",
            str(control_dir),
            "--screenshot-format",
            "png",
            "--screenshot-prefix",
            f"{sample_slug}_lvp_control",
        ]
        if max_frame is not None:
            ctrl_cmd.extend([
                "--measurement-frame-range",
                f"1-{max_frame + 1}",
                "--quit-after-measurement-range",
                "--measurement-file",
                str(out_dir / "control_measurements.json"),
            ])
        ctrl_cmd.append(str(trace_path))
        print(f"[gfxrecord] Running LVP control replay (frames={frames_range})...", file=sys.stderr)
        ctrl_rc, ctrl_to, ctrl_elapsed = _run_subprocess_logged(ctrl_cmd, ctrl_env, control_log, args.timeout)
        print(
            f"[gfxrecord] Control replay finished (rc={ctrl_rc}, timeout={ctrl_to}, {ctrl_elapsed:.1f}s)",
            file=sys.stderr,
        )

    replay_log = out_dir / "replay.log"
    print(
        f"[gfxrecord] Replaying {trace_path.name} on {driver} "
        f"(host={host_icd_so}, backend={args.backend}, frames={frames_range})...",
        file=sys.stderr,
    )
    rc, timed_out, elapsed_s = _run_subprocess_logged(replay_cmd, env, replay_log, args.timeout)
    print(
        f"[gfxrecord] Replay finished (rc={rc}, timeout={timed_out}, {elapsed_s:.1f}s) -> {out_dir}",
        file=sys.stderr,
    )

    if args.no_triage:
        return rc

    summary = run_triage(
        out_dir=out_dir,
        driver=driver,
        host=host_icd_so,
        backend=args.backend,
        trace_path=trace_path,
        replay_log=replay_log,
        control_log=control_log,
        control_dir=control_dir,
        test_dir=test_shots_dir,
        returncode=rc,
        timed_out=timed_out,
        elapsed_s=elapsed_s,
        repro_sh=repro_sh,
        threshold=args.threshold,
        max_mae=args.max_mae,
        max_pct_diff=args.max_pct_diff,
    )
    print_triage_console(summary)
    return 0 if summary["verdict"] in ("PASS", "PASS_WITH_WARNINGS") else (rc if rc != 0 else 1)


if __name__ == "__main__":
    raise SystemExit(main())
