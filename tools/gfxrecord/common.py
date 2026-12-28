#!/usr/bin/env python3
"""Shared path, ICD, layer, and environment helpers for tools/gfxrecord."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD_DIR = REPO_ROOT / "build"
DEFAULT_PREBUILTS_DIR = REPO_ROOT / "third_party" / "prebuilts"
DEFAULT_GFXR_DIR = REPO_ROOT / "gfxr"
DEFAULT_GFXRECON_DIR = DEFAULT_PREBUILTS_DIR / "gfxreconstruct"

DRIVER_ALIASES: Dict[str, str] = {
    "panvk-libpanthor": "panvk-libpanthor",
    "panvk": "panvk-libpanthor",
    "panfrost": "panvk-libpanthor",
    "panthor": "panvk-libpanthor",
    "libpanthor": "panvk-libpanthor",
    "ddk_r54p3_google-libmali_kbase": "ddk_r54p3_google-libmali_kbase",
    "ddk_r54p3": "ddk_r54p3_google-libmali_kbase",
    "ddk": "ddk_r54p3_google-libmali_kbase",
    "mali": "ddk_r54p3_google-libmali_kbase",
    "kbase": "ddk_r54p3_google-libmali_kbase",
    "libmali_kbase": "ddk_r54p3_google-libmali_kbase",
}

LVP_MANIFEST_CANDIDATES: Tuple[str, ...] = (
    "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
    "/usr/share/vulkan/icd.d/lvp_icd.json",
)

LVP_SO_CANDIDATES: Tuple[str, ...] = (
    "/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so",
    "/usr/lib64/libvulkan_lvp.so",
)

HARDWARE_ICD_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "radv": (
        "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json",
        "/usr/share/vulkan/icd.d/radeon_icd.json",
    ),
    "anv": (
        "/usr/share/vulkan/icd.d/intel_icd.x86_64.json",
        "/usr/share/vulkan/icd.d/intel_icd.json",
        "/usr/share/vulkan/icd.d/intel_hasvk_icd.x86_64.json",
        "/usr/share/vulkan/icd.d/intel_hasvk_icd.json",
    ),
    "nvidia": (
        "/usr/share/vulkan/icd.d/nvidia_icd.json",
        "/etc/vulkan/icd.d/nvidia_icd.json",
    ),
    "asahi": ("/usr/share/vulkan/icd.d/asahi_icd.json",),
    "nouveau": ("/usr/share/vulkan/icd.d/nouveau_icd.json",),
}

HOST_AUTO_ORDER: Tuple[str, ...] = ("radv", "anv", "nvidia", "asahi", "nouveau")

BCN_LAYER_NAME = "VK_LAYER_BCN_BCnLayer"
SPV_LEGALIZE_LAYER_NAME = "VK_LAYER_PANTHOR_spv_legalize"
FRAME_COUNT_RE = re.compile(r"Total\s+frames:\s*(\d+)", re.IGNORECASE)


def normalize_driver(driver: str) -> str:
    key = driver.strip().lower()
    if key in DRIVER_ALIASES:
        return DRIVER_ALIASES[key]
    raise ValueError(
        f"Unknown driver '{driver}'. Expected 'panvk-libpanthor' (panvk) "
        "or 'ddk_r54p3_google-libmali_kbase' (ddk_r54p3)."
    )


def prepend_env_path(env: Dict[str, str], key: str, value: str) -> None:
    if not value:
        return
    cur = env.get(key, "")
    parts = [p for p in cur.split(":") if p]
    if value not in parts:
        env[key] = ":".join([value, *parts]) if parts else value


def find_gfxrecon_prefix(explicit: Optional[Path] = None) -> Optional[Path]:
    candidates: List[Path] = []
    if explicit:
        candidates.append(explicit.resolve())
    env_prefix = os.environ.get("GFXRECON_PREFIX")
    if env_prefix:
        candidates.append(Path(env_prefix))
    candidates.append(DEFAULT_GFXRECON_DIR)
    candidates.append(REPO_ROOT / "build-gfxrecon" / "install")
    for c in candidates:
        if (c / "bin").is_dir():
            return c
    return None


def find_gfxrecon_tool(name: str, prefix: Optional[Path] = None) -> Optional[Path]:
    candidates: List[Path] = []
    if prefix:
        candidates.append(prefix / "bin" / name)
    auto_prefix = find_gfxrecon_prefix()
    if auto_prefix and auto_prefix != prefix:
        candidates.append(auto_prefix / "bin" / name)
    candidates.append(
        REPO_ROOT / "build-gfxrecon" / "tools" / name.replace("gfxrecon-", "") / name
    )
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    which = shutil.which(name)
    return Path(which) if which else None


def find_gfxrecon_layer_dir(prefix: Optional[Path] = None) -> Optional[Path]:
    candidates: List[Path] = []
    for p in (prefix, find_gfxrecon_prefix()):
        if p:
            candidates.append(p / "share" / "vulkan" / "explicit_layer.d")
            candidates.append(p / "lib")
    candidates.append(REPO_ROOT / "build-gfxrecon" / "layer")
    for c in candidates:
        if (c / "VkLayer_gfxreconstruct.json").is_file():
            return c
    return None


def find_gfxrecon_lib_dir(prefix: Optional[Path] = None) -> Optional[Path]:
    for p in (prefix, find_gfxrecon_prefix()):
        if p and (p / "lib").is_dir():
            return p / "lib"
    return None


def _read_icd_library_path(manifest_path: Path) -> Optional[str]:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        lib = data.get("ICD", {}).get("library_path")
        if not isinstance(lib, str) or not lib:
            return None
        lib_path = Path(lib)
        if not lib_path.is_absolute():
            cand = (manifest_path.parent / lib_path).resolve()
            if cand.is_file():
                return str(cand)
        if lib_path.is_file():
            return str(lib_path)
        return lib
    except Exception:
        return None


def _detect_lvp_manifest() -> str:
    for cand in LVP_MANIFEST_CANDIDATES:
        if Path(cand).is_file():
            return cand
    return LVP_MANIFEST_CANDIDATES[-1]


def _detect_lvp_so() -> str:
    for cand in LVP_SO_CANDIDATES:
        if Path(cand).is_file():
            return cand
    manifest = Path(_detect_lvp_manifest())
    if manifest.is_file():
        lib = _read_icd_library_path(manifest)
        if lib:
            return lib
    return LVP_SO_CANDIDATES[0]


def _detect_host_hw_manifest() -> Optional[str]:
    for name in HOST_AUTO_ORDER:
        for cand in HARDWARE_ICD_CANDIDATES[name]:
            if Path(cand).is_file():
                return cand
    return None


def resolve_icd_manifest(spec: str) -> Tuple[str, List[str]]:
    """Resolve `lvp`, `host`, `radv`, `anv`, `nvidia`, or explicit JSON path to a manifest path."""
    warnings: List[str] = []
    key = spec.strip().lower()
    if key in ("lvp", "lavapipe"):
        return _detect_lvp_manifest(), warnings
    if key in ("host", "auto", "hw"):
        found = _detect_host_hw_manifest()
        if found:
            return found, warnings
        fallback = _detect_lvp_manifest()
        warnings.append(
            f"No hardware Vulkan ICD manifest found for '{spec}'; falling back to Lavapipe ({fallback})."
        )
        return fallback, warnings
    if key in HARDWARE_ICD_CANDIDATES:
        for cand in HARDWARE_ICD_CANDIDATES[key]:
            if Path(cand).is_file():
                return cand, warnings
        return HARDWARE_ICD_CANDIDATES[key][0], warnings
    return str(Path(spec).expanduser()), warnings


def resolve_vulkend_host_icd(spec: str) -> Tuple[str, List[str]]:
    """Resolve `lvp`, `host`, `radv`, `anv`, `nvidia`, or explicit path for VULKEND_HOST_ICD."""
    key = spec.strip().lower()
    if key in ("lvp", "lavapipe"):
        return _detect_lvp_so(), []
    path_str, warnings = resolve_icd_manifest(spec)
    p = Path(path_str)
    if p.suffix == ".so":
        return str(p), warnings
    if p.is_file() and p.suffix == ".json":
        lib = _read_icd_library_path(p)
        if lib:
            return lib, warnings
    return path_str, warnings


def detect_bcn_layer_manifest() -> Optional[Path]:
    candidates = [
        Path.home() / ".local/share/vulkan/implicit_layer.d/libbcn_layer.json",
        Path("/usr/share/vulkan/implicit_layer.d/libbcn_layer.json"),
        Path("/etc/vulkan/implicit_layer.d/libbcn_layer.json"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def probe_trace_frame_count(trace_path: Path, prefix: Optional[Path] = None) -> Optional[int]:
    info_bin = find_gfxrecon_tool("gfxrecon-info", prefix)
    if not info_bin or not trace_path.is_file():
        return None
    env = os.environ.copy()
    lib_dir = find_gfxrecon_lib_dir(prefix)
    if lib_dir:
        prepend_env_path(env, "LD_LIBRARY_PATH", str(lib_dir))
    try:
        res = subprocess.run(
            [str(info_bin), str(trace_path)],
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
        )
    except Exception:
        return None
    m = FRAME_COUNT_RE.search((res.stdout or "") + "\n" + (res.stderr or ""))
    return int(m.group(1)) if m else None


def format_shell_command(delta_env: Dict[str, str], cmd: Sequence[str]) -> str:
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for k in sorted(delta_env):
        lines.append(f"export {k}={shlex.quote(delta_env[k])}")
    if cmd:
        lines.append("exec " + " ".join(shlex.quote(a) for a in cmd))
    return "\n".join(lines) + "\n"
