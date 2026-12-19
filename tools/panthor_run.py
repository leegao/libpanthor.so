#!/usr/bin/env python3
"""Single-command developer wrapper for running Vulkan apps/tests on libpanthor.

Replaces manual multi-variable invocations (`VK_ICD_FILENAMES`, `LD_PRELOAD`,
`PANTHOR_EMU_FW_DIR`, `VULKEND_HOST_ICD`, `PANTHOR_EXEC_BACKEND`,
`PANTHOR_STRICT_EMU`, `VK_LAYER_PATH`, `VK_INSTANCE_LAYERS`, etc.) with a
composable CLI supporting both PanVK (`panthor_ko`) and ARM DDK r54p3
(`mali_kbase_ko`).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

ICD_ALIASES = {
    "panvk": "panvk",
    "panfrost": "panvk",
    "panthor": "panvk",
    "ddk": "ddk",
    "ddk_r54p3": "ddk",
    "mali": "ddk",
    "kbase": "ddk",
}

HOST_ICD_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "lvp": (
        "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        "/usr/share/vulkan/icd.d/lvp_icd.json",
    ),
    "lavapipe": (
        "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        "/usr/share/vulkan/icd.d/lvp_icd.json",
    ),
    "radv": (
        "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json",
        "/usr/share/vulkan/icd.d/radeon_icd.json",
    ),
    "anv": (
        "/usr/share/vulkan/icd.d/intel_icd.x86_64.json",
        "/usr/share/vulkan/icd.d/intel_icd.json",
        "/usr/share/vulkan/icd.d/intel_hasvk_icd.x86_64.json",
    ),
    "nvidia": (
        "/usr/share/vulkan/icd.d/nvidia_icd.json",
        "/etc/vulkan/icd.d/nvidia_icd.json",
    ),
}

ARCH_ALIASES = {
    "v10": "v10",
    "g610": "g610",
    "v11": "v11",
    "g715": "g715",
    "v12": "v12",
    "g720": "g720",
    "v13": "v13",
    "g725": "g725",
}

SYSTEM_LAYER_DIRS = (
    "/usr/share/vulkan/explicit_layer.d",
    "/usr/share/vulkan/implicit_layer.d",
    "/etc/vulkan/explicit_layer.d",
    "/etc/vulkan/implicit_layer.d",
    "/usr/local/share/vulkan/explicit_layer.d",
)

WSI_NOOP_LAYER_NAME = "VK_LAYER_PANTHOR_wsi_noop"
VALIDATION_LAYER_NAME = "VK_LAYER_KHRONOS_validation"
RENDERDOC_LAYER_NAME = "VK_LAYER_RENDERDOC_Capture"


def resolve_host_icd(host: str) -> str:
    """Resolve a short host ICD name (`lvp`, `radv`, `anv`, `nvidia`) or explicit path."""
    key = host.strip().lower()
    if key in HOST_ICD_CANDIDATES:
        for cand in HOST_ICD_CANDIDATES[key]:
            if Path(cand).is_file():
                return cand
        return HOST_ICD_CANDIDATES[key][0]
    return host


def discover_vulkan_layers(extra_dirs: Sequence[Path] = ()) -> Dict[str, Path]:
    """Scan standard Vulkan layer JSON directories and map layer name -> manifest path."""
    found: Dict[str, Path] = {}
    search_dirs: List[Path] = [Path(d) for d in extra_dirs if d]
    for env_var in ("VK_LAYER_PATH", "VK_ADD_LAYER_PATH"):
        raw = os.environ.get(env_var, "")
        for part in raw.split(":"):
            if part:
                search_dirs.append(Path(part))
    for sys_dir in SYSTEM_LAYER_DIRS:
        search_dirs.append(Path(sys_dir))

    seen_dirs = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        real = str(d.resolve())
        if real in seen_dirs:
            continue
        seen_dirs.add(real)
        for manifest in sorted(d.glob("*.json")):
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
            except Exception:
                continue
            layer = data.get("layer")
            if isinstance(layer, dict) and isinstance(layer.get("name"), str):
                found.setdefault(layer["name"], manifest)
            layers = data.get("layers")
            if isinstance(layers, list):
                for entry in layers:
                    if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                        found.setdefault(entry["name"], manifest)
    return found


def build_env(
    *,
    icd: str,
    host: str,
    backend: str,
    build_dir: Path,
    prebuilts_dir: Path,
    repo_root: Path = REPO_ROOT,
    arch: Optional[str] = None,
    strict: bool = False,
    allow_fallback: Optional[bool] = None,
    lockstep: bool = False,
    dump_passes: Optional[str] = None,
    wsi: str = "headless",
    validation: bool = False,
    renderdoc: bool = False,
    extra_layers: Sequence[str] = (),
    profile: Optional[int] = None,
    log_level: str = "error",
    base_env: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, str], Dict[str, str], List[str]]:
    """Construct the execution environment and return `(full_env, delta_env, warnings)`."""
    icd_norm = ICD_ALIASES.get(icd.lower())
    if not icd_norm:
        raise ValueError(f"Unknown --icd '{icd}'; expected panvk or ddk")

    env = dict(os.environ if base_env is None else base_env)
    delta: Dict[str, str] = {}
    warnings: List[str] = []

    def set_var(k: str, v: str) -> None:
        env[k] = v
        delta[k] = v

    host_icd_path = resolve_host_icd(host)
    set_var("VULKEND_HOST_ICD", host_icd_path)
    set_var("PANTHOR_EXEC_BACKEND", backend)
    set_var("MALI_EMU_LOG_LEVEL", log_level)
    set_var("MESA_LOG_LEVEL", log_level)

    if arch:
        arch_norm = ARCH_ALIASES.get(arch.lower())
        if not arch_norm:
            raise ValueError(f"Unknown --arch '{arch}'; expected one of {sorted(ARCH_ALIASES)}")
        set_var("PANTHOR_GPU_ARCH", arch_norm)

    if strict:
        set_var("PANTHOR_STRICT_EMU", "1")
        if allow_fallback is None:
            set_var("PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK", "0")
    if allow_fallback is True:
        set_var("PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK", "1")
    elif allow_fallback is False:
        set_var("PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK", "0")

    if lockstep:
        set_var("PANTHOR_VULKEND_LOCKSTEP", "1")

    if dump_passes:
        dump_path = str(Path(dump_passes).resolve())
        set_var("PANTHOR_DUMP_PASSES", dump_path)

    if profile is not None:
        set_var("VULKEND_PROFILE", str(profile))

    if icd_norm == "panvk":
        panfrost_icd = prebuilts_dir / "vulkan_panfrost/headless/panfrost_devenv_icd.x86_64.json"
        preload_so = build_dir / "libpanthor_emu.so"
        set_var("VK_ICD_FILENAMES", str(panfrost_icd))
        set_var("PAN_I_WANT_A_BROKEN_VULKAN_DRIVER", "1")
        set_var("PANTHOR_EMU_FW_DIR", str(repo_root / "firmware"))
        asan_entries = [
            tok for tok in env.get("LD_PRELOAD", "").replace(":", " ").split()
            if "asan" in Path(tok).name.lower()
        ]
        set_var("LD_PRELOAD", ":".join([*asan_entries, str(preload_so)]))
        env.pop("MALI_VULKAN_ICD_AUTO_BOOTSTRAP", None)
        env.pop("MALI_VULKAN_ICD_DDK_SO", None)
    else:
        ddk_dir = prebuilts_dir / "ddk_r54p3_vulkan_icd"
        ddk_icd = ddk_dir / "mali_google_r54p3_icd_kbase_direct.x86_64.json"
        preload_so = build_dir / "mali_kbase_ko/libmali_kbase_emu.so"
        set_var("VK_ICD_FILENAMES", str(ddk_icd))
        set_var("MALI_VULKAN_ICD_AUTO_BOOTSTRAP", "1")
        set_var("MALI_VULKAN_ICD_DDK_SO", str(ddk_dir / "libGLES_mali.so"))
        ld_lib = f"{ddk_dir}:{build_dir / 'mali_kbase_ko'}"
        if env.get("LD_LIBRARY_PATH"):
            ld_lib = f"{ld_lib}:{env['LD_LIBRARY_PATH']}"
        set_var("LD_LIBRARY_PATH", ld_lib)
        asan_entries = [
            tok for tok in env.get("LD_PRELOAD", "").replace(":", " ").split()
            if "asan" in Path(tok).name.lower()
        ]
        set_var("LD_PRELOAD", ":".join([*asan_entries, str(preload_so)]))

    # Build Vulkan explicit layer chain.
    # Ordering invariant: diagnostic/capture layers (Validation, RenderDoc, Mesa overlay)
    # MUST precede VK_LAYER_PANTHOR_wsi_noop so they observe VK_KHR_surface/VK_KHR_swapchain
    # before wsi_noop strips those extensions for headless ICDs.
    wsi_layer_dir = build_dir / "tools/wsi_noop_layer"
    layer_dirs: List[Path] = []
    ordered_layers: List[str] = []

    def add_layer(name: str) -> None:
        if name and name not in ordered_layers:
            ordered_layers.append(name)

    if validation:
        add_layer(VALIDATION_LAYER_NAME)
    if renderdoc:
        add_layer(RENDERDOC_LAYER_NAME)
        set_var("ENABLE_VULKAN_RENDERDOC_CAPTURE", "1")
    for layer in extra_layers:
        add_layer(layer)

    if wsi == "noop":
        add_layer(WSI_NOOP_LAYER_NAME)
        layer_dirs.append(wsi_layer_dir)

    if ordered_layers:
        for sys_dir in SYSTEM_LAYER_DIRS:
            p = Path(sys_dir)
            if p.is_dir():
                layer_dirs.append(p)
        if env.get("VK_LAYER_PATH"):
            for part in env["VK_LAYER_PATH"].split(":"):
                if part:
                    layer_dirs.append(Path(part))
        unique_dirs: List[str] = []
        for d in layer_dirs:
            ds = str(d)
            if ds not in unique_dirs:
                unique_dirs.append(ds)
        set_var("VK_LAYER_PATH", ":".join(unique_dirs))
        set_var("VK_INSTANCE_LAYERS", ":".join(ordered_layers))

        available = discover_vulkan_layers(layer_dirs)
        for name in ordered_layers:
            if name not in available:
                warnings.append(
                    f"Vulkan layer '{name}' not found in VK_LAYER_PATH ({':'.join(unique_dirs)})."
                )

    return env, delta, warnings


def format_shell_command(delta_env: Dict[str, str], cmd: Sequence[str]) -> str:
    """Format a copy-pasteable shell command reproducing the invocation."""
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for k in sorted(delta_env):
        lines.append(f"export {k}={shlex.quote(delta_env[k])}")
    if cmd:
        lines.append("exec " + " ".join(shlex.quote(a) for a in cmd))
    return "\n".join(lines) + "\n"


def write_repro_bundle(
    repro_dir: Path,
    delta_env: Dict[str, str],
    cmd: Sequence[str],
    returncode: int,
    elapsed_s: float,
    stdout: str,
    stderr: str,
) -> Path:
    """Write a self-contained failure reproducer directory (`repro.sh`, logs, metadata)."""
    repro_dir.mkdir(parents=True, exist_ok=True)
    repro_sh = repro_dir / "repro.sh"
    repro_sh.write_text(format_shell_command(delta_env, cmd), encoding="utf-8")
    repro_sh.chmod(0o755)
    (repro_dir / "stdout.log").write_text(stdout, encoding="utf-8")
    (repro_dir / "stderr.log").write_text(stderr, encoding="utf-8")

    deqp_case = None
    for arg in cmd:
        if arg.startswith("--deqp-case="):
            deqp_case = arg.split("=", 1)[1]
            break

    meta = {
        "returncode": returncode,
        "elapsed_s": round(elapsed_s, 3),
        "cmd": list(cmd),
        "env": delta_env,
        "deqp_case": deqp_case,
        "triage_hint": (
            f"python3 tools/triage_failure.py --case {shlex.quote(deqp_case)}"
            if deqp_case
            else None
        ),
    }
    (repro_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return repro_dir


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Single-command developer wrapper for running Vulkan apps/tests on libpanthor.",
    )
    ap.add_argument(
        "--icd",
        default="panvk",
        help="Guest Mali Vulkan ICD: panvk (default) or ddk (ARM DDK r54p3).",
    )
    ap.add_argument(
        "--host",
        default="lvp",
        help="Host Vulkan backend: lvp (default), radv, anv, nvidia, or explicit ICD JSON path.",
    )
    ap.add_argument(
        "--arch",
        default=None,
        help="Mali GPU architecture profile: v10/g610, v11/g715, v12/g720, v13/g725.",
    )
    ap.add_argument(
        "--backend",
        choices=("valhall2spirv", "nterp", "off"),
        default="valhall2spirv",
        help="Shader execution backend (default: valhall2spirv).",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Enable PANTHOR_STRICT_EMU=1 and PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=0.",
    )
    ap.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Explicitly allow nterp fallback when --strict is set.",
    )
    ap.add_argument(
        "--lockstep",
        action="store_true",
        help="Enable PANTHOR_VULKEND_LOCKSTEP=1 differential execution against nterp.",
    )
    ap.add_argument(
        "--dump-passes",
        default=None,
        help="Directory for PANTHOR_DUMP_PASSES pass metadata + PNG/PPM render target dumps.",
    )
    ap.add_argument(
        "--repro-on-fail",
        nargs="?",
        const="panthor_repro_fail",
        default=None,
        help="Save self-contained reproducer bundle to DIR (default: panthor_repro_fail) on failure.",
    )
    ap.add_argument(
        "--wsi",
        choices=("headless", "noop"),
        default="headless",
        help="WSI mode: headless (default) or noop (enables VK_LAYER_PANTHOR_wsi_noop).",
    )
    ap.add_argument(
        "--validation",
        action="store_true",
        help="Enable VK_LAYER_KHRONOS_validation on the guest Vulkan loader.",
    )
    ap.add_argument(
        "--renderdoc",
        action="store_true",
        help="Enable VK_LAYER_RENDERDOC_Capture on the guest Vulkan loader.",
    )
    ap.add_argument(
        "--layer",
        action="append",
        default=[],
        help="Additional explicit Vulkan layer name to enable (repeatable).",
    )
    ap.add_argument(
        "--profile",
        type=int,
        choices=(1, 2),
        default=None,
        help="Enable VULKEND_PROFILE telemetry (1=teardown summary, 2=per-batch).",
    )
    ap.add_argument(
        "--log-level",
        choices=("error", "warn", "info", "debug"),
        default="error",
        help="Emulator & Mesa log level (default: error).",
    )
    ap.add_argument(
        "--build-dir",
        default=str(REPO_ROOT / "build"),
        help="CMake build directory containing libpanthor_emu.so / libmali_kbase_emu.so.",
    )
    ap.add_argument(
        "--prebuilts-dir",
        default=str(REPO_ROOT / "third_party/prebuilts"),
        help="Prebuilts directory containing vulkan_panfrost and ddk_r54p3_vulkan_icd.",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Optional wall-clock timeout in seconds (kills process group via SIGKILL).",
    )
    ap.add_argument(
        "--print-env",
        action="store_true",
        help="Print resolved environment variables and exit without running.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the full shell-quoted command and exit without running.",
    )
    ap.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command and arguments to run (optionally preceded by `--`).",
    )
    args = ap.parse_args(argv)
    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    build_dir = Path(args.build_dir).resolve()
    prebuilts_dir = Path(args.prebuilts_dir).resolve()
    allow_fb: Optional[bool] = True if args.allow_fallback else None

    env, delta, warnings = build_env(
        icd=args.icd,
        host=args.host,
        backend=args.backend,
        build_dir=build_dir,
        prebuilts_dir=prebuilts_dir,
        arch=args.arch,
        strict=args.strict,
        allow_fallback=allow_fb,
        lockstep=args.lockstep,
        dump_passes=args.dump_passes,
        wsi=args.wsi,
        validation=args.validation,
        renderdoc=args.renderdoc,
        extra_layers=args.layer,
        profile=args.profile,
        log_level=args.log_level,
    )

    for w in warnings:
        print(f"[panthor_run] WARNING: {w}", file=sys.stderr)

    if args.print_env:
        for k in sorted(delta):
            print(f"{k}={delta[k]}")
        return 0

    if args.dry_run:
        sys.stdout.write(format_shell_command(delta, args.cmd))
        return 0

    if not args.cmd:
        print("[panthor_run] ERROR: no command specified (pass `-- <cmd> [args...]`).", file=sys.stderr)
        return 2

    if args.dump_passes:
        Path(args.dump_passes).resolve().mkdir(parents=True, exist_ok=True)

    capture = args.repro_on_fail is not None
    t0 = time.monotonic()
    proc = subprocess.Popen(
        args.cmd,
        env=env,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True if capture else None,
        errors="replace" if capture else None,
        start_new_session=True,
    )

    stdout_text = ""
    stderr_text = ""
    timed_out = False
    try:
        out, err = proc.communicate(timeout=args.timeout)
        if capture:
            stdout_text = out or ""
            stderr_text = err or ""
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        if capture:
            stdout_text = out or ""
            stderr_text = err or ""
    except KeyboardInterrupt:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        proc.wait()
        return 130

    elapsed = time.monotonic() - t0
    rc = 124 if timed_out else proc.returncode

    if capture:
        if stdout_text:
            sys.stdout.write(stdout_text)
        if stderr_text:
            sys.stderr.write(stderr_text)
        if rc != 0:
            bundle = write_repro_bundle(
                Path(args.repro_on_fail).resolve(),
                delta,
                args.cmd,
                rc,
                elapsed,
                stdout_text,
                stderr_text,
            )
            print(f"[panthor_run] Failure reproducer saved to: {bundle}", file=sys.stderr)

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
