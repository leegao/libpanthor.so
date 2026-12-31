#!/usr/bin/env python3
"""Local equivalent of .github/workflows/vkcube_gfxrecon_panvk.yml and
.github/workflows/publish_gfxrecon_artifacts.yml.

By default, runs:
  1. valhall2spirv + others
  2. lockstep + others

With --all, runs:
  1. valhall2spirv + all
  2. lockstep + all

Collects logs, screenshots, lockstep repros, and diff reports into
local_gfxrecon_ci/, prunes matching PNGs, deduplicates LVP control screenshots,
writes manifest.json / INDEX.md / COLLATED_SUMMARY.md, and packages the bundle
using:
  tar -I 'xz -9 -T4 -v' -cf <OUTPUT> <INPUT_DIR>
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import os
import re
import select
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_YML = REPO_ROOT / ".github/workflows/vkcube_gfxrecon_panvk.yml"


def load_workflow_catalog(
    workflow_path: Path = WORKFLOW_YML,
) -> tuple[list[str], dict[str, dict[str, str]], dict[tuple[str, str], bool]]:
    """Parse DEFAULT_SAMPLES, CATALOG, and ALLOW_FAILURE_OVERRIDES from vkcube_gfxrecon_panvk.yml."""
    text = workflow_path.read_text(encoding="utf-8")
    m = re.search(r"python3\s+-\s+<<'PY'\n(.*?)\n\s*PY\b", text, flags=re.DOTALL)
    if not m:
        raise RuntimeError(f"Could not locate embedded Python matrix block in {workflow_path}")

    source = textwrap.dedent(m.group(1))
    tree = ast.parse(source, filename=str(workflow_path))

    wanted = {"DEFAULT_SAMPLES", "CATALOG", "ALLOW_FAILURE_OVERRIDES"}
    values: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in wanted:
                values[name] = ast.literal_eval(node.value)

    missing = wanted - set(values)
    if missing:
        raise RuntimeError(f"Missing {sorted(missing)} in {workflow_path}")

    return values["DEFAULT_SAMPLES"], values["CATALOG"], values["ALLOW_FAILURE_OVERRIDES"]


DEFAULT_SAMPLES, CATALOG, ALLOW_FAILURE_OVERRIDES = load_workflow_catalog()
OTHER_SAMPLES = [s for s in CATALOG if s not in DEFAULT_SAMPLES]

DRIVERS: list[dict[str, Any]] = [
    {
        "driver": "panvk",
        "display_name": "PanVK (libpanthor_emu)",
        "cmake_target": "panthor_emu",
        "prebuilt_target": "vulkan_panfrost",
        "allow_failure": False,
    },
    {
        "driver": "ddk_r54p3",
        "display_name": "DDK r54p3 (libmali_kbase_emu)",
        "cmake_target": "mali_kbase_emu",
        "prebuilt_target": "ddk_r54p3",
        "allow_failure": False,
    },
]

DRIVER_BY_ID = {d["driver"]: d for d in DRIVERS}
VALID_MODES = ("valhall2spirv", "lockstep", "nterp")

KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
CONTROL_ART_RE = re.compile(r"^gfxrecon-(.+)-lvp-control$", re.IGNORECASE)
DRIVER_ART_RE = re.compile(r"^gfxrecon-(.+)-([^-]+)-screenshots$")
FIRST_DIV_NONE_RE = re.compile(r"\*\*First divergence vs LVP control:\*\*\s*None\b")
FIRST_DIV_FRAME_RE = re.compile(r"\*\*First divergence vs LVP control:\*\*\s*Frame\s+`?(\d+)`?")
FIRST_DIV_ANY_RE = re.compile(r"\*\*First divergence vs LVP control:\*\*\s*(.+)")

GITHUB_REPO_FALLBACK = "leegao/libpanthor.so"
BCN_LAYER_URL = (
    "https://github.com/leegao/libpanthor.so/releases/download/"
    "predownloaded-bundle/libbcn_layer.so"
)


def log(msg: str) -> None:
    print(f"[local-gfxrecon] {msg}", flush=True)


def run_git(*args: str) -> str:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        return res.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return ""


def parse_samples_spec(raw: str) -> list[str]:
    text = raw.strip()
    if not text or text.lower() == "others":
        return list(OTHER_SAMPLES)
    if text.lower() == "default":
        return list(DEFAULT_SAMPLES)
    if text.lower() == "all":
        return list(CATALOG.keys())

    selected: list[str] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for tok in re.split(r"[,\s]+", text):
        if not tok:
            continue
        if tok == "default":
            pool = DEFAULT_SAMPLES
        elif tok == "others":
            pool = OTHER_SAMPLES
        elif tok == "all":
            pool = list(CATALOG.keys())
        elif tok in CATALOG:
            pool = [tok]
        else:
            unknown.append(tok)
            continue
        for s in pool:
            if s not in seen:
                seen.add(s)
                selected.append(s)

    if unknown:
        valid = ", ".join(CATALOG.keys())
        raise SystemExit(f"ERROR: unknown sample ID(s): {', '.join(unknown)}. Valid IDs: {valid}")
    if not selected:
        raise SystemExit("ERROR: no samples selected.")
    return selected


def parse_modes_spec(raw: str) -> list[str]:
    modes: list[str] = []
    seen: set[str] = set()
    for tok in re.split(r"[,\s]+", raw.strip()):
        if not tok:
            continue
        if tok not in VALID_MODES:
            raise SystemExit(f"ERROR: unknown exec mode {tok!r}. Valid modes: {', '.join(VALID_MODES)}")
        if tok not in seen:
            seen.add(tok)
            modes.append(tok)
    if not modes:
        raise SystemExit("ERROR: no exec modes selected.")
    return modes


def parse_drivers_spec(raw: str) -> list[dict[str, Any]]:
    drivers: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tok in re.split(r"[,\s]+", raw.strip()):
        if not tok:
            continue
        if tok not in DRIVER_BY_ID:
            raise SystemExit(
                f"ERROR: unknown driver {tok!r}. Valid drivers: {', '.join(DRIVER_BY_ID.keys())}"
            )
        if tok not in seen:
            seen.add(tok)
            drivers.append(DRIVER_BY_ID[tok])
    if not drivers:
        raise SystemExit("ERROR: no drivers selected.")
    return drivers


def parse_env_pairs(entries: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for entry in entries:
        for raw_line in entry.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            for tok in shlex.split(stripped):
                if "=" not in tok:
                    raise SystemExit(f"ERROR: invalid env override {tok!r} (expected KEY=VALUE)")
                k, v = tok.split("=", 1)
                if not KEY_RE.match(k):
                    raise SystemExit(f"ERROR: invalid env override key {k!r}")
                out[k] = v
    return out


def _find_icd_so(name: str) -> Path | None:
    candidate = Path(f"/usr/lib/x86_64-linux-gnu/{name}")
    if candidate.is_file():
        return candidate
    try:
        res = subprocess.run(
            ["dpkg", "-L", "mesa-vulkan-drivers"],
            text=True,
            capture_output=True,
            check=True,
        )
        for line in res.stdout.splitlines():
            if line.endswith(f"/{name}") and Path(line).is_file():
                return Path(line)
    except (subprocess.SubprocessError, OSError):
        pass
    return None


def _find_icd_json(pattern: str) -> Path | None:
    matches = sorted(Path("/usr/share/vulkan/icd.d").glob(pattern))
    return matches[0] if matches else None


def detect_host_icd(spec: str) -> tuple[str, Path, Path | None]:
    """Resolve (label, host_icd_so, control_icd_json) for --host-icd.

    Default 'auto' prefers radv (libvulkan_radeon.so) and falls back to lvp.
    """
    low = spec.strip().lower()
    if low == "auto":
        radv_so = _find_icd_so("libvulkan_radeon.so")
        if radv_so is not None:
            return "radv", radv_so, _find_icd_json("radeon_icd*.json")
        lvp_so = _find_icd_so("libvulkan_lvp.so")
        if lvp_so is not None:
            return "lvp", lvp_so, _find_icd_json("lvp_icd*.json")
        raise SystemExit("ERROR: neither libvulkan_radeon.so nor libvulkan_lvp.so found")
    if low == "radv":
        radv_so = _find_icd_so("libvulkan_radeon.so")
        if radv_so is None:
            raise SystemExit("ERROR: libvulkan_radeon.so not found (install mesa-vulkan-drivers)")
        return "radv", radv_so, _find_icd_json("radeon_icd*.json")
    if low == "lvp":
        lvp_so = _find_icd_so("libvulkan_lvp.so")
        if lvp_so is None:
            raise SystemExit("ERROR: libvulkan_lvp.so not found (install mesa-vulkan-drivers)")
        return "lvp", lvp_so, _find_icd_json("lvp_icd*.json")

    custom = Path(spec).expanduser()
    if not custom.is_file():
        raise SystemExit(f"ERROR: --host-icd path not found: {custom}")
    return custom.stem, custom, _find_icd_json("radeon_icd*.json") or _find_icd_json("lvp_icd*.json")


def ensure_bcn_layer(offline: bool) -> None:
    layer_dir = Path.home() / ".local/share/vulkan/implicit_layer.d"
    layer_so = layer_dir / "libbcn_layer.so"
    layer_json = layer_dir / "libbcn_layer.json"

    if layer_so.is_file() and layer_so.stat().st_size > 0 and layer_json.is_file():
        text = layer_json.read_text(encoding="utf-8", errors="replace")
        if '"BCnLayer_GetInstanceProcAddr"' in text:
            return

    if offline and not layer_so.is_file():
        log(f"WARNING: {layer_so} missing and --offline set; BCn layer may not load.")
        return

    layer_dir.mkdir(parents=True, exist_ok=True)
    if not layer_so.is_file() or layer_so.stat().st_size == 0:
        log(f"Downloading libbcn_layer.so -> {layer_so}")
        subprocess.run(
            ["curl", "-fsSL", "-o", str(layer_so), BCN_LAYER_URL],
            check=True,
        )

    manifest = {
        "file_format_version": "1.0.0",
        "layer": {
            "name": "VK_LAYER_BCN_BCnLayer",
            "type": "GLOBAL",
            "library_path": str(layer_so),
            "api_version": "1.3.296",
            "implementation_version": "1",
            "description": "BCn texture transcoding layer for Mali (PanVK + DDK)",
            "functions": {
                "vkGetInstanceProcAddr": "BCnLayer_GetInstanceProcAddr",
                "vkGetDeviceProcAddr": "BCnLayer_GetDeviceProcAddr",
            },
            "enable_environment": {"ENABLE_BCN_COMPUTE": "1"},
            "disable_environment": {"DISABLE_BCN_COMPUTE": "1"},
        },
    }
    layer_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"BCn layer manifest written at {layer_json}")


def resolve_prebuilts(drivers: list[dict[str, Any]], dry_run: bool) -> None:
    gfxrecon_bin = REPO_ROOT / "third_party/prebuilts/gfxreconstruct/bin/gfxrecon-replay"
    needed_targets: list[str] = []
    if not gfxrecon_bin.is_file():
        needed_targets.append("gfxreconstruct")

    for d in drivers:
        if d["driver"] == "panvk":
            so = REPO_ROOT / "third_party/prebuilts/vulkan_panfrost/headed/libvulkan_panfrost.so"
            js = REPO_ROOT / "third_party/prebuilts/vulkan_panfrost/headed/panfrost_devenv_icd.x86_64.json"
        else:
            so = REPO_ROOT / "third_party/prebuilts/ddk_r54p3_vulkan_icd/libGLES_mali.so"
            js = REPO_ROOT / "third_party/prebuilts/ddk_r54p3_vulkan_icd/mali_google_r54p3_icd_kbase_direct.x86_64.json"
        if not (so.is_file() and js.is_file()):
            needed_targets.append(d["prebuilt_target"])

    for target in needed_targets:
        cmd = [sys.executable, str(REPO_ROOT / "tools/setup_prebuilts.py"), "--only", target, "--strict"]
        log(f"Provisioning missing prebuilt: {target}")
        if not dry_run:
            subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def build_kernel_emus(build_dir: Path, drivers: list[dict[str, Any]], dry_run: bool) -> None:
    targets: list[str] = []
    for d in drivers:
        targets.append(d["cmake_target"])
        if d["driver"] == "ddk_r54p3":
            targets.append("VkLayer_panthor_spv_legalize")

    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        cfg_cmd = [
            "cmake",
            "-S",
            str(REPO_ROOT),
            "-B",
            str(build_dir),
            "-G",
            "Ninja",
            "-DCMAKE_C_COMPILER=clang",
            "-DCMAKE_CXX_COMPILER=clang++",
            "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
            "-DPANTHOR_BUILD_KERNEL_EMUS=ON",
        ]
        log(f"Configuring build dir: {' '.join(cfg_cmd)}")
        if not dry_run:
            subprocess.run(cfg_cmd, cwd=REPO_ROOT, check=True)

    jobs = str(os.cpu_count() or 4)
    bld_cmd = ["cmake", "--build", str(build_dir), f"-j{jobs}", "--target", *targets]
    log(f"Building targets: {' '.join(targets)}")
    if not dry_run:
        subprocess.run(bld_cmd, cwd=REPO_ROOT, check=True)


def verify_build_outputs(build_dir: Path, drivers: list[dict[str, Any]]) -> None:
    for d in drivers:
        if d["driver"] == "panvk":
            required = [build_dir / "libpanthor_emu.so"]
        else:
            required = [
                build_dir / "mali_kbase_ko/libmali_kbase_emu.so",
                build_dir / "tools/spv_legalize_layer/libVkLayer_panthor_spv_legalize.so",
                build_dir / "tools/spv_legalize_layer/VkLayer_panthor_spv_legalize.json",
            ]
        for f in required:
            if not f.is_file():
                raise SystemExit(f"ERROR: expected build output missing: {f}")


def resolve_sample_trace(
    sample_id: str,
    sample_meta: dict[str, str],
    gfxr_dir: Path,
    cache_dir: Path,
    release_tag: str,
    offline: bool,
    dry_run: bool,
) -> Path:
    sample_file = sample_meta["sample_file"]
    if sample_file.endswith(".tar.xz"):
        uncompressed = sample_file[: -len(".tar.xz")]
    else:
        uncompressed = sample_file

    # 1. Prefer already-uncompressed local trace.
    direct = gfxr_dir / uncompressed
    if direct.is_file() and direct.stat().st_size > 0:
        return direct

    # 2. Extract local archive if present.
    local_archive = gfxr_dir / sample_file
    extracted_path = cache_dir / f"{sample_id}.gfxr"
    if extracted_path.is_file() and extracted_path.stat().st_size > 0:
        return extracted_path

    if local_archive.is_file() and local_archive.stat().st_size > 0:
        if not sample_file.endswith(".tar.xz"):
            return local_archive
        log(f"Extracting {local_archive.name} -> {extracted_path}")
        if dry_run:
            return extracted_path
        extract_archive_to_gfxr(local_archive, extracted_path)
        return extracted_path

    # 3. Optional download fallback.
    if offline:
        raise SystemExit(
            f"ERROR: trace for {sample_id!r} not found in {gfxr_dir} "
            f"(looked for {uncompressed} and {sample_file}) and --offline is set."
        )

    url = f"https://github.com/{GITHUB_REPO_FALLBACK}/releases/download/{release_tag}/{sample_file}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    log(f"Downloading {url}")
    if dry_run:
        return extracted_path

    if sample_file.endswith(".tar.xz"):
        tmp_tar = cache_dir / f"{sample_id}.tar.xz"
        subprocess.run(["curl", "-L", "-f", "--retry", "3", "-o", str(tmp_tar), url], check=True)
        extract_archive_to_gfxr(tmp_tar, extracted_path)
        tmp_tar.unlink(missing_ok=True)
        return extracted_path

    subprocess.run(["curl", "-L", "-f", "--retry", "3", "-o", str(extracted_path), url], check=True)
    return extracted_path


def extract_archive_to_gfxr(archive: Path, dest_gfxr: Path) -> None:
    dest_gfxr.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gfxr_extract_") as tmp:
        subprocess.run(["tar", "-xJf", str(archive), "-C", tmp], check=True)
        candidates = sorted(
            Path(tmp).glob("gfxr/*.gfxr"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            candidates = sorted(
                Path(tmp).rglob("*.gfxr"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        if not candidates or candidates[0].stat().st_size == 0:
            raise SystemExit(f"ERROR: no .gfxr found inside {archive}")
        shutil.move(str(candidates[0]), str(dest_gfxr))


def run_with_tee(
    cmd: list[str],
    env: dict[str, str],
    log_file: Path,
    timeout_s: int,
) -> tuple[int, float]:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        with log_file.open("wb") as fh:
            proc = subprocess.Popen(
                cmd,
                cwd=REPO_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            assert proc.stdout is not None
            try:
                deadline = start + timeout_s
                fd = proc.stdout.fileno()
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        proc.kill()
                        msg = f"\n[local-gfxrecon] TIMEOUT after {timeout_s}s\n".encode("utf-8")
                        fh.write(msg)
                        sys.stdout.buffer.write(msg)
                        sys.stdout.buffer.flush()
                        proc.wait()
                        return 124, time.monotonic() - start
                    ready, _, _ = select.select([fd], [], [], remaining)
                    if not ready:
                        continue
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        break
                    fh.write(chunk)
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
                msg = f"\n[local-gfxrecon] TIMEOUT after {timeout_s}s\n".encode("utf-8")
                fh.write(msg)
                sys.stdout.buffer.write(msg)
                sys.stdout.buffer.flush()
                proc.wait()
                return 124, time.monotonic() - start
    except OSError as exc:
        log_file.write_text(f"ERROR launching command: {exc}\n", encoding="utf-8")
        return 127, time.monotonic() - start
    return int(rc), time.monotonic() - start


def run_lvp_control(
    sample_id: str,
    trace_path: Path,
    frames: str,
    control_icd_json: Path | None,
    control_icd_label: str,
    ctrl_dir: Path,
    timeout_s: int,
    dry_run: bool,
) -> tuple[int, float]:
    shots_dir = ctrl_dir / "control_screenshots"
    log_file = ctrl_dir / f"gfxrecon_replay_{sample_id}_lvp_control.log"
    if not dry_run:
        shots_dir.mkdir(parents=True, exist_ok=True)

    gfxrecon_dir = REPO_ROOT / "third_party/prebuilts/gfxreconstruct"
    env = os.environ.copy()
    ld_prev = env.get("LD_LIBRARY_PATH", "")
    if control_icd_label == "lvp":
        env["GALLIVM_PERF"] = "no_aos_sampling"
    env["LD_LIBRARY_PATH"] = f"{gfxrecon_dir / 'lib'}:{ld_prev}" if ld_prev else str(gfxrecon_dir / "lib")
    env["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"
    if control_icd_json is not None:
        env["VK_ICD_FILENAMES"] = str(control_icd_json)

    cmd = [
        str(gfxrecon_dir / "bin/gfxrecon-replay"),
        "-m",
        "rebind",
        "--remove-unsupported",
        "--swapchain",
        "offscreen",
        "--screenshots",
        frames,
        "--screenshot-dir",
        str(shots_dir),
        "--screenshot-format",
        "png",
        "--screenshot-prefix",
        f"{sample_id}_lvp_control",
        str(trace_path),
    ]
    log(f"[control:{control_icd_label}] {sample_id} (frames={frames})")
    if dry_run:
        log(f"  DRY-RUN: {' '.join(shlex.quote(c) for c in cmd)}")
        return 0, 0.0
    return run_with_tee(cmd, env, log_file, timeout_s)


def build_exec_mode_env(exec_mode: str, repro_dir: Path) -> dict[str, str]:
    if exec_mode == "nterp":
        return {
            "PANTHOR_EXEC_BACKEND": "nterp",
            "PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK": "1",
            "PANTHOR_VULKEND_LOCKSTEP": "0",
            "PANTHOR_EXEC_DEBUG": "0",
        }
    if exec_mode == "lockstep":
        return {
            "PANTHOR_EXEC_BACKEND": "valhall2spirv",
            "PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK": "1",
            "PANTHOR_VULKEND_LOCKSTEP": "1",
            "PANTHOR_VULKEND_LOCKSTEP_MAX_DRAWS": os.environ.get("PANTHOR_VULKEND_LOCKSTEP_MAX_DRAWS", "32"),
            "PANTHOR_VULKEND_LOCKSTEP_MAX_PIXELS": os.environ.get("PANTHOR_VULKEND_LOCKSTEP_MAX_PIXELS", "4096"),
            "VULKEND_LOCKSTEP_REPRO_DIR": str(repro_dir),
            "PANTHOR_EXEC_DEBUG": "1",
            "MALI_SO_DEBUG_FLAGS": "0",
            "MALI_KBASE_STUB_TRACE": "0",
            "MALI_BIONIC_LOGCAT": "0",
            "MALI_AOT_ICD_LOG": "0",
            "MALI_EMU_LOG_LEVEL": "error",
            "MALI_EMU_UNWIND_ON_ERROR": "1",
        }
    return {
        "PANTHOR_EXEC_BACKEND": "valhall2spirv",
        "PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK": "0",
        "PANTHOR_VULKEND_LOCKSTEP": "0",
        "PANTHOR_STRICT_EMU": "1",
        "PANTHOR_EXEC_DEBUG": "1",
        "MALI_SO_DEBUG_FLAGS": "0",
        "MALI_KBASE_STUB_TRACE": "0",
        "MALI_BIONIC_LOGCAT": "0",
        "MALI_AOT_ICD_LOG": "0",
        "MALI_EMU_LOG_LEVEL": "error",
        "MALI_EMU_UNWIND_ON_ERROR": "1",
    }


def run_driver_replay(
    sample_id: str,
    driver_info: dict[str, Any],
    exec_mode: str,
    trace_path: Path,
    frames: str,
    lvp_host_icd: Path,
    build_dir: Path,
    art_dir: Path,
    ctrl_shots_dir: Path,
    env_overrides: dict[str, str],
    timeout_s: int,
    dry_run: bool,
) -> tuple[int, float]:
    driver = driver_info["driver"]
    shots_dir = art_dir / "gfxrecon_screenshots"
    repro_dir = art_dir / "lockstep_repro"
    log_file = art_dir / f"gfxrecon_replay_{sample_id}_{driver}.log"
    report_file = art_dir / f"gfxrecon_diff_report_{sample_id}_{driver}.md"
    diff_png = shots_dir / f"{sample_id}_{driver}_first_diff.png"

    if not dry_run:
        shots_dir.mkdir(parents=True, exist_ok=True)
        if exec_mode == "lockstep":
            repro_dir.mkdir(parents=True, exist_ok=True)

    gfxrecon_dir = REPO_ROOT / "third_party/prebuilts/gfxreconstruct"
    env = os.environ.copy()
    env.update(build_exec_mode_env(exec_mode, repro_dir))
    env.update(env_overrides)

    ld_prev = env.get("LD_LIBRARY_PATH", "")
    env["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"
    env["VK_LOADER_LAYERS_ENABLE"] = "VK_LAYER_BCN_BCnLayer"
    env["ENABLE_BCN_COMPUTE"] = "1"
    env["VULKEND_HOST_ICD"] = str(lvp_host_icd)
    if "lvp" in lvp_host_icd.name.lower() or "lavapipe" in lvp_host_icd.name.lower():
        env.setdefault("GALLIVM_PERF", "no_aos_sampling")

    if driver == "panvk":
        env["LD_LIBRARY_PATH"] = f"{gfxrecon_dir / 'lib'}:{ld_prev}" if ld_prev else str(gfxrecon_dir / "lib")
        env["PAN_I_WANT_A_BROKEN_VULKAN_DRIVER"] = "1"
        env["VK_ICD_FILENAMES"] = str(
            REPO_ROOT / "third_party/prebuilts/vulkan_panfrost/headed/panfrost_devenv_icd.x86_64.json"
        )
        env["PANTHOR_EMU_FW_DIR"] = str(REPO_ROOT / "firmware")
        env["LD_PRELOAD"] = str(build_dir / "libpanthor_emu.so")
    else:
        ddk_dir = REPO_ROOT / "third_party/prebuilts/ddk_r54p3_vulkan_icd"
        spv_dir = build_dir / "tools/spv_legalize_layer"
        ld_parts = [str(ddk_dir), str(build_dir / "mali_kbase_ko"), str(gfxrecon_dir / "lib")]
        if ld_prev:
            ld_parts.append(ld_prev)
        env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
        prev_layer_path = env.get("VK_ADD_LAYER_PATH", "")
        env["VK_ADD_LAYER_PATH"] = f"{spv_dir}:{prev_layer_path}" if prev_layer_path else str(spv_dir)
        prev_layers = env.get("VK_INSTANCE_LAYERS", "")
        env["VK_INSTANCE_LAYERS"] = (
            f"VK_LAYER_PANTHOR_spv_legalize:{prev_layers}"
            if prev_layers
            else "VK_LAYER_PANTHOR_spv_legalize"
        )
        env["MALI_VULKAN_ICD_AUTO_BOOTSTRAP"] = "1"
        env["MALI_VULKAN_ICD_DDK_SO"] = str(ddk_dir / "libGLES_mali.so")
        env["VK_ICD_FILENAMES"] = str(ddk_dir / "mali_google_r54p3_icd_kbase_direct.x86_64.json")
        env["LD_PRELOAD"] = str(build_dir / "mali_kbase_ko/libmali_kbase_emu.so")

    cmd = [
        str(gfxrecon_dir / "bin/gfxrecon-replay"),
        "-m",
        "rebind",
        "--sync",
        "--remove-unsupported",
        "--swapchain",
        "offscreen",
        "--screenshots",
        frames,
        "--screenshot-dir",
        str(shots_dir),
        "--screenshot-format",
        "png",
        "--screenshot-prefix",
        f"{sample_id}_{driver}",
        str(trace_path),
    ]
    log(
        f"[{exec_mode}] {sample_id} — {driver} (frames={frames}, "
        f"strict={env.get('PANTHOR_STRICT_EMU', '0')}, lockstep={env.get('PANTHOR_VULKEND_LOCKSTEP', '0')})"
    )
    if dry_run:
        log(f"  DRY-RUN: {' '.join(shlex.quote(c) for c in cmd)}")
        return 0, 0.0

    rc, elapsed = run_with_tee(cmd, env, log_file, timeout_s)
    generate_diff_report(exec_mode, log_file, ctrl_shots_dir, shots_dir, diff_png, report_file)
    return rc, elapsed


def generate_diff_report(
    exec_mode: str,
    log_file: Path,
    ctrl_shots_dir: Path,
    test_shots_dir: Path,
    diff_png: Path,
    report_file: Path,
) -> None:
    diff_script = REPO_ROOT / "tools/debugging/gfxrecon_diff.py"
    diff_png.unlink(missing_ok=True)
    sections: list[str] = []

    def capture(args: list[str]) -> str:
        res = subprocess.run(
            [sys.executable, str(diff_script), *args],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
        )
        return res.stdout.rstrip()

    sections.append(capture(["summarize-log", "--log", str(log_file)]))
    if exec_mode == "lockstep":
        sections.append(capture(["first-divergence", "--log", str(log_file)]))
    sections.append(
        capture(
            [
                "compare-frames",
                "--control-dir",
                str(ctrl_shots_dir),
                "--test-dir",
                str(test_shots_dir),
                "--diff-out",
                str(diff_png),
            ]
        )
    )
    report_text = "\n\n".join(s for s in sections if s) + "\n"
    report_file.write_text(report_text, encoding="utf-8")
    print(report_text, end="", flush=True)


def is_diff_report_100pct_match(report_path: Path) -> bool:
    if not report_path.is_file():
        return False
    text = report_path.read_text(encoding="utf-8", errors="replace")
    if "**First divergence vs LVP control:** None (" not in text:
        return False
    if "❌ DIFF" in text or "⚠️" in text:
        return False
    match_rows = re.findall(r"^\|\s*\d+\s*\|.*\|\s*✅ MATCH\s*\|$", text, flags=re.MULTILINE)
    return len(match_rows) > 0


def prune_pngs(shots_dir: Path) -> int:
    if not shots_dir.is_dir():
        return 0
    removed = 0
    for p in sorted(shots_dir.glob("*.png")):
        p.unlink()
        removed += 1
    return removed


def summarize_diff_verdict(text: str) -> str:
    if FIRST_DIV_NONE_RE.search(text) and "❌ DIFF" not in text and "⚠️" not in text:
        match_rows = re.findall(r"^\|\s*\d+\s*\|.*\|\s*✅ MATCH\s*\|$", text, flags=re.MULTILINE)
        if match_rows:
            return f"✅ MATCH ({len(match_rows)} frame(s))"
    m = FIRST_DIV_FRAME_RE.search(text)
    if m:
        return f"❌ DIFF (frame {m.group(1)})"
    m = FIRST_DIV_ANY_RE.search(text)
    if m:
        return f"⚠️ {m.group(1).strip()}"
    return "-"


def demote_headings(md: str, delta: int = 1) -> str:
    out: list[str] = []
    in_fence = False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence:
            m = re.match(r"^(#{1,6})(\s+.*)$", line)
            if m:
                out.append("#" * min(6, len(m.group(1)) + delta) + m.group(2))
                continue
        out.append(line)
    return "\n".join(out)


def is_control_job(name: str) -> bool:
    low = name.lower()
    return "lvp control" in low or "lvp-control" in low


def is_control_artifact(name: str) -> bool:
    return bool(CONTROL_ART_RE.match(name)) or "lvp-control" in name.lower() or "lvp_control" in name.lower()


def collect_prune_and_summarize(
    out_root: Path,
    runs_summary: list[dict[str, Any]],
    commit_sha: str,
    commit_subject: str,
) -> None:
    # 1. Per-run pruning of 100%-matching driver screenshots and control screenshots.
    for r in runs_summary:
        run_art_dir = out_root / "runs" / f"{r['run_id']}_{r['event']}" / "artifacts"
        if not run_art_dir.is_dir():
            continue
        sample_driver_match: dict[str, list[bool]] = {}
        for child in sorted(run_art_dir.iterdir()):
            if not child.is_dir():
                continue
            dm = DRIVER_ART_RE.match(child.name)
            if not dm:
                continue
            sample_id, driver_id = dm.group(1), dm.group(2)
            report = child / f"gfxrecon_diff_report_{sample_id}_{driver_id}.md"
            diff_png = child / "gfxrecon_screenshots" / f"{sample_id}_{driver_id}_first_diff.png"
            matched = (not diff_png.exists()) and is_diff_report_100pct_match(report)
            sample_driver_match.setdefault(sample_id, []).append(matched)
            if matched:
                shots_dir = child / "gfxrecon_screenshots"
                if not shots_dir.is_dir():
                    shots_dir = child
                removed = prune_pngs(shots_dir)
                if removed:
                    log(f"Pruned {removed} screenshot(s) in {r['run_id']}/{child.name} (100% matching)")

        for child in sorted(run_art_dir.iterdir()):
            if not child.is_dir():
                continue
            cm = CONTROL_ART_RE.match(child.name)
            if not cm:
                continue
            sample_id = cm.group(1)
            results = sample_driver_match.get(sample_id, [])
            if results and all(results):
                shots_dir = child / "control_screenshots"
                if not shots_dir.is_dir():
                    shots_dir = child
                removed = prune_pngs(shots_dir)
                if removed:
                    log(f"Pruned {removed} screenshot(s) in {r['run_id']}/{child.name} (all drivers 100% matching)")

    # 2. Deduplicate LVP control screenshots across all runs into lvp_control_shared/<sample_id>/.
    shared_ctrl_root = out_root / "lvp_control_shared"
    ctrl_dirs_by_sample: dict[str, list[Path]] = {}
    for r in runs_summary:
        run_art_dir = out_root / "runs" / f"{r['run_id']}_{r['event']}" / "artifacts"
        if not run_art_dir.is_dir():
            continue
        for child in sorted(run_art_dir.iterdir()):
            if not child.is_dir():
                continue
            cm = CONTROL_ART_RE.match(child.name)
            if not cm:
                continue
            sample_id = cm.group(1)
            shots_dir = child / "control_screenshots"
            if not shots_dir.is_dir():
                shots_dir = child
            if any(shots_dir.glob("*.png")):
                ctrl_dirs_by_sample.setdefault(sample_id, []).append(shots_dir)

    shared_ctrl_files: dict[str, list[str]] = {}
    for sample_id, shots_dirs in sorted(ctrl_dirs_by_sample.items()):
        shots_dirs.sort(key=lambda d: len(list(d.glob("*.png"))), reverse=True)
        dest_dir = shared_ctrl_root / sample_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        for png in sorted(shots_dirs[0].glob("*.png")):
            shutil.copy2(png, dest_dir / png.name)
        removed_total = 0
        for d in shots_dirs:
            removed_total += prune_pngs(d)
        shared_ctrl_files[sample_id] = [
            str(p.relative_to(out_root)) for p in sorted(dest_dir.glob("*.png"))
        ]
        log(
            f"Deduplicated LVP control PNGs for {sample_id}: "
            f"kept {len(shared_ctrl_files[sample_id])} in lvp_control_shared/{sample_id}/, "
            f"removed {removed_total} per-run copy/copies"
        )

    # 3. Refresh artifact file lists and write metadata.json per run.
    for r in runs_summary:
        run_dir = out_root / "runs" / f"{r['run_id']}_{r['event']}"
        run_art_dir = run_dir / "artifacts"
        artifacts_info: list[dict[str, Any]] = []
        if run_art_dir.is_dir():
            for child in sorted(run_art_dir.iterdir()):
                if child.is_dir():
                    files = [str(p.relative_to(out_root)) for p in sorted(child.rglob("*")) if p.is_file()]
                    artifacts_info.append({"name": child.name, "files": files})
        r["artifacts"] = artifacts_info
        meta_path = run_dir / "metadata.json"
        if run_dir.is_dir():
            meta_path.write_text(
                json.dumps({"run": {k: v for k, v in r.items() if k != "jobs"}, "jobs": r["jobs"]}, indent=2),
                encoding="utf-8",
            )

    packaged_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    manifest = {
        "workflow": "vkcube_gfxrecon_panvk.yml (local)",
        "commit": commit_sha,
        "commit_subject": commit_subject,
        "packaged_at_utc": packaged_at,
        "collated_summary": "COLLATED_SUMMARY.md",
        "shared_lvp_control": shared_ctrl_files,
        "runs": runs_summary,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 4. Write INDEX.md.
    index_lines = [
        "# GFXReconstruct Local CI Artifact Bundle",
        "",
        f"- **Workflow:** `vkcube_gfxrecon_panvk.yml (local)`",
        f"- **Commit:** `{commit_sha}` — {commit_subject}",
        f"- **Packaged at (UTC):** `{packaged_at}`",
        f"- **Runs included:** `{len(runs_summary)}`",
        "- **Collated summaries (excl. LVP control):** `COLLATED_SUMMARY.md`",
        "",
        "## Runs",
        "",
        "| Run ID | Mode | Status | Conclusion | Artifacts |",
        "| --- | --- | --- | --- | ---: |",
    ]
    for r in runs_summary:
        index_lines.append(
            f"| {r['run_id']} | `{r['event']}` | `{r['status']}` | `{r['conclusion']}` | {len(r['artifacts'])} |"
        )
    index_lines.append("")
    for r in runs_summary:
        index_lines.append(f"## Run {r['run_id']} (`{r['event']}`, `{r['conclusion']}`)")
        index_lines.append("")
        if r.get("jobs"):
            index_lines.extend(["### Jobs", "", "| Job | Status | Conclusion | Exit | Elapsed |", "| --- | --- | --- | ---: | ---: |"])
            for j in r["jobs"]:
                index_lines.append(
                    f"| {j['name']} | `{j['status']}` | `{j['conclusion']}` | `{j.get('exit_code', '-')}` | `{j.get('elapsed_seconds', '-')}`s |"
                )
            index_lines.append("")
        index_lines.extend(["### Artifacts & Logs", ""])
        for art in r["artifacts"]:
            index_lines.append(f"- **`{art['name']}`**")
            for f in art["files"]:
                index_lines.append(f"  - `{f}`")
        index_lines.append("")
    (out_root / "INDEX.md").write_text("\n".join(index_lines), encoding="utf-8")

    # 5. Write COLLATED_SUMMARY.md (excluding LVP control).
    overview_rows: list[tuple[str, str, str, str, str]] = []
    run_sections: list[str] = []
    for r in runs_summary:
        run_id = str(r["run_id"])
        event = r["event"]
        conclusion = r["conclusion"]
        sec = [f"## Run {run_id} (`{event}`, `{conclusion}`)", ""]

        non_control_jobs = [j for j in r.get("jobs", []) if not is_control_job(j.get("name", ""))]
        if non_control_jobs:
            sec.extend(["### Jobs", "", "| Job | Status | Conclusion |", "| --- | --- | --- |"])
            for j in non_control_jobs:
                sec.append(f"| {j['name']} | `{j['status']}` | `{j['conclusion']}` |")
            sec.append("")

        non_control_arts = [a for a in r.get("artifacts", []) if not is_control_artifact(a["name"])]
        found_report = False
        for art in non_control_arts:
            art_name = art["name"]
            dm = DRIVER_ART_RE.match(art_name)
            sample_id, driver_id = (dm.group(1), dm.group(2)) if dm else (art_name, "-")
            report_rels = [
                f
                for f in art.get("files", [])
                if Path(f).name.startswith("gfxrecon_diff_report_") and f.endswith(".md")
            ]
            if not report_rels:
                continue
            found_report = True
            for rel in report_rels:
                text = (out_root / rel).read_text(encoding="utf-8", errors="replace").strip()
                verdict = summarize_diff_verdict(text)
                overview_rows.append((run_id, sample_id, driver_id, conclusion, verdict))
                sec.append(f"### `{sample_id}` — `{driver_id}`" if dm else f"### `{art_name}`")
                sec.append("")
                sec.append(demote_headings(text, delta=1) if text else "_Empty diff report._")
                sec.append("")
        if not found_report:
            overview_rows.append((run_id, "-", "-", conclusion, "No diff report artifacts"))
            sec.extend(["_No non-control diff report artifacts found for this run._", ""])
        run_sections.append("\n".join(sec))

    collated = [
        "# Collated GFXReconstruct Summaries (excluding LVP control)",
        "",
        "- **Workflow:** `vkcube_gfxrecon_panvk.yml (local)`",
        f"- **Commit:** `{commit_sha}` — {commit_subject}",
        f"- **Packaged at (UTC):** `{packaged_at}`",
        f"- **Runs included:** `{len(runs_summary)}`",
        "",
        "## Overview",
        "",
        "| Run ID | Sample | Driver | Run Result | Diff Verdict |",
        "| --- | --- | --- | --- | --- |",
    ]
    for run_id, sample_id, driver_id, conclusion, verdict in overview_rows:
        collated.append(f"| {run_id} | `{sample_id}` | `{driver_id}` | `{conclusion}` | {verdict} |")
    collated.append("")
    collated.extend(run_sections)
    (out_root / "COLLATED_SUMMARY.md").write_text("\n".join(collated), encoding="utf-8")


def package_bundle(out_dir: Path, bundle_name: str, short_sha: str) -> Path:
    date_str = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    out_archive = out_dir / f"gfxrecon_ci_{date_str}_{short_sha}_local.tar.xz"
    out_archive.unlink(missing_ok=True)
    cmd = ["tar", "-I", "xz -9 -T4 -v", "-cf", out_archive.name, bundle_name]
    log(f"Packaging bundle: (cd {out_dir} && {' '.join(shlex.quote(c) for c in cmd)})")
    subprocess.run(cmd, cwd=out_dir, check=True)
    return out_archive


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run local GFXReconstruct verification (valhall2spirv+others and lockstep+others by default) and package artifacts."
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Run all samples (instead of just 'others') for each mode.",
    )
    p.add_argument(
        "--samples",
        default="",
        help="Optional sample override (comma-separated IDs or 'default'/'others'/'all').",
    )
    p.add_argument(
        "--modes",
        default="valhall2spirv,lockstep",
        help="Comma-separated exec modes to run (default: valhall2spirv,lockstep).",
    )
    p.add_argument(
        "--drivers",
        default="panvk,ddk_r54p3",
        help="Comma-separated drivers to run (default: panvk,ddk_r54p3).",
    )
    p.add_argument(
        "--env",
        dest="common_envs",
        action="append",
        default=[],
        help="KEY=VALUE env override applied to all runs (repeatable).",
    )
    p.add_argument(
        "--lockstep-env",
        dest="lockstep_envs",
        action="append",
        default=[],
        help="KEY=VALUE env override applied to lockstep runs only (repeatable).",
    )
    p.add_argument("--screenshot-frames", default="", help="Optional frame range override (e.g. 1-5).")
    p.add_argument("--timeout", type=int, default=240, help="Replay timeout in seconds (default: 240).")
    p.add_argument("--build-dir", default="build", help="CMake build directory (default: build).")
    p.add_argument("--gfxr-dir", default="gfxr", help="Directory containing local .gfxr traces (default: gfxr).")
    p.add_argument(
        "--out-dir",
        default="local_gfxrecon_ci",
        help="Output directory for collected artifacts and archive (default: local_gfxrecon_ci).",
    )
    p.add_argument(
        "--host-icd",
        default="auto",
        help="Host Vulkan ICD for VULKEND_HOST_ICD and control replay: 'auto' (prefers radv, falls back to lvp), 'radv', 'lvp', or a path to a libvulkan_*.so.",
    )
    p.add_argument("--samples-release-tag", default="gfxreconstruct-samples", help="GitHub release tag for fallback trace download.")
    p.add_argument("--offline", action="store_true", help="Never download missing traces or BCn layer.")
    p.add_argument("--skip-build", action="store_true", help="Skip cmake configure/build step.")
    p.add_argument("--skip-control", action="store_true", help="Reuse cached LVP control screenshots when available.")
    p.add_argument("--no-package", action="store_true", help="Skip creating the .tar.xz archive.")
    p.add_argument("--dry-run", action="store_true", help="Print actions without executing replays or packaging.")
    return p


def main() -> int:
    args = build_parser().parse_args()

    if args.samples:
        selected_samples = parse_samples_spec(args.samples)
    elif args.all:
        selected_samples = list(CATALOG.keys())
    else:
        selected_samples = list(OTHER_SAMPLES)

    modes = parse_modes_spec(args.modes)
    drivers = parse_drivers_spec(args.drivers)
    common_env = parse_env_pairs(args.common_envs)
    lockstep_env = parse_env_pairs(args.lockstep_envs)

    build_dir = Path(args.build_dir)
    if not build_dir.is_absolute():
        build_dir = REPO_ROOT / build_dir
    gfxr_dir = Path(args.gfxr_dir)
    if not gfxr_dir.is_absolute():
        gfxr_dir = REPO_ROOT / gfxr_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    commit_sha = run_git("rev-parse", "HEAD") or "unknown"
    short_sha = commit_sha[:12] if commit_sha != "unknown" else "unknown"
    commit_subject = run_git("log", "-1", "--pretty=%s") or ""

    bundle_name = f"gfxrecon_ci_{short_sha}"
    out_root = out_dir / bundle_name
    trace_cache = out_dir / "_trace_cache"
    ctrl_cache = out_dir / "_control_cache"

    host_icd_label, host_icd_so, control_icd_json = detect_host_icd(args.host_icd)
    log(f"Commit: {short_sha} — {commit_subject}")
    log(f"Host ICD: {host_icd_label} ({host_icd_so})")
    log(f"Control ICD: {control_icd_json or 'default loader'}")
    log(f"Modes: {', '.join(modes)}")
    log(f"Drivers: {', '.join(d['driver'] for d in drivers)}")
    log(f"Samples ({len(selected_samples)}): {', '.join(selected_samples)}")
    log(f"Output dir: {out_root}")

    if not args.dry_run:
        ensure_bcn_layer(args.offline)
        resolve_prebuilts(drivers, dry_run=False)
        if not args.skip_build:
            build_kernel_emus(build_dir, drivers, dry_run=False)
        verify_build_outputs(build_dir, drivers)
        if out_root.exists():
            shutil.rmtree(out_root)
        (out_root / "runs").mkdir(parents=True, exist_ok=True)
        ctrl_cache.mkdir(parents=True, exist_ok=True)
    else:
        if not args.skip_build:
            build_kernel_emus(build_dir, drivers, dry_run=True)

    # Resolve traces once for all samples.
    trace_paths: dict[str, Path] = {}
    for sample_id in selected_samples:
        trace_paths[sample_id] = resolve_sample_trace(
            sample_id=sample_id,
            sample_meta=CATALOG[sample_id],
            gfxr_dir=gfxr_dir,
            cache_dir=trace_cache,
            release_tag=args.samples_release_tag,
            offline=args.offline,
            dry_run=args.dry_run,
        )

    # Run vanilla LVP control once per sample and cache it.
    ctrl_results: dict[str, tuple[int, float]] = {}
    for sample_id in selected_samples:
        frames = args.screenshot_frames or CATALOG[sample_id]["sample_frames"]
        cdir = ctrl_cache / sample_id
        shots_dir = cdir / "control_screenshots"
        if args.skip_control and shots_dir.is_dir() and any(shots_dir.glob("*.png")):
            log(f"[control] Reusing cached control screenshots for {sample_id}")
            ctrl_results[sample_id] = (0, 0.0)
            continue
        if not args.dry_run and cdir.exists():
            shutil.rmtree(cdir)
        rc, elapsed = run_lvp_control(
            sample_id=sample_id,
            trace_path=trace_paths[sample_id],
            frames=frames,
            control_icd_json=control_icd_json,
            control_icd_label=host_icd_label,
            ctrl_dir=cdir,
            timeout_s=args.timeout,
            dry_run=args.dry_run,
        )
        ctrl_results[sample_id] = (rc, elapsed)

    # Run each configured mode.
    runs_summary: list[dict[str, Any]] = []
    any_hard_failure = False

    for idx, mode in enumerate(modes, start=1):
        run_id = f"{idx:02d}"
        run_dir = out_root / "runs" / f"{run_id}_{mode}"
        art_root = run_dir / "artifacts"
        jobs: list[dict[str, Any]] = []
        run_failed = False

        mode_env = dict(common_env)
        if mode == "lockstep":
            mode_env.update(lockstep_env)

        # Copy cached control artifacts into this run's artifact directory so pruning/dedup matches CI.
        for sample_id in selected_samples:
            rc, elapsed = ctrl_results[sample_id]
            ctrl_art_name = f"gfxrecon-{sample_id}-lvp-control"
            dest_ctrl = art_root / ctrl_art_name
            if not args.dry_run and (ctrl_cache / sample_id).is_dir():
                shutil.copytree(ctrl_cache / sample_id, dest_ctrl)
            jobs.append(
                {
                    "name": f"{CATALOG[sample_id]['sample_label']} — Vanilla LVP Control",
                    "status": "completed",
                    "conclusion": "success" if rc == 0 else "failure",
                    "exit_code": rc,
                    "elapsed_seconds": round(elapsed, 1),
                }
            )

        for sample_id in selected_samples:
            sample_meta = CATALOG[sample_id]
            frames = args.screenshot_frames or sample_meta["sample_frames"]
            ctrl_shots_dir = ctrl_cache / sample_id / "control_screenshots"
            for driver_info in drivers:
                driver = driver_info["driver"]
                allow_failure = ALLOW_FAILURE_OVERRIDES.get((sample_id, driver), driver_info["allow_failure"])
                art_dir = art_root / f"gfxrecon-{sample_id}-{driver}-screenshots"
                rc, elapsed = run_driver_replay(
                    sample_id=sample_id,
                    driver_info=driver_info,
                    exec_mode=mode,
                    trace_path=trace_paths[sample_id],
                    frames=frames,
                    lvp_host_icd=host_icd_so,
                    build_dir=build_dir,
                    art_dir=art_dir,
                    ctrl_shots_dir=ctrl_shots_dir,
                    env_overrides=mode_env,
                    timeout_s=args.timeout,
                    dry_run=args.dry_run,
                )
                conclusion = "success" if rc == 0 else ("neutral" if allow_failure else "failure")
                if rc != 0 and not allow_failure:
                    run_failed = True
                    any_hard_failure = True
                jobs.append(
                    {
                        "name": f"{sample_meta['sample_label']} — {driver_info['display_name']} ({mode})",
                        "status": "completed",
                        "conclusion": conclusion,
                        "exit_code": rc,
                        "elapsed_seconds": round(elapsed, 1),
                        "allow_failure": allow_failure,
                    }
                )

        runs_summary.append(
            {
                "run_id": run_id,
                "event": mode,
                "status": "completed",
                "conclusion": "failure" if run_failed else "success",
                "url": "",
                "jobs": jobs,
                "artifacts": [],
                "artifacts_error": "",
                "job_log": None,
                "job_log_error": "",
            }
        )

    if args.dry_run:
        log("Dry run complete.")
        return 0

    collect_prune_and_summarize(out_root, runs_summary, commit_sha, commit_subject)
    log(f"Wrote summary: {out_root / 'COLLATED_SUMMARY.md'}")
    log(f"Wrote index:   {out_root / 'INDEX.md'}")

    if not args.no_package:
        archive = package_bundle(out_dir, bundle_name, short_sha)
        log(f"Packaged archive: {archive}")

    return 1 if any_hard_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
