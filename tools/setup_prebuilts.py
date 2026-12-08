#!/usr/bin/env python3
"""Extract predownloaded Vulkan ICD and VK CTS archives into third_party/prebuilts/.

Targets (relative to repo root):
  - third_party/prebuilts/ddk_r54p3_vulkan_icd/
      from predownloaded/mali_google_r54p3_vulkan_icd-bookworm-release-mode.tar.xz
  - third_party/prebuilts/vulkan_panfrost/
      from predownloaded/vulkan_panfrost.tar.xz
  - third_party/prebuilts/vkcts/
      from predownloaded/vkcts-bookworm-vulkan_headless-Release.zip

Handles nested tarballs inside the VK CTS zip, normalizes common archive root
prefixes, drops obsolete libmali_kbase_emu_stub.so, and refreshes mtimes on
extracted files so TTL-based sandboxes never reap freshly unpacked assets.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional


def touch_tree(root: Path) -> None:
    now = None
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        try:
            os.utime(dp, now)
        except OSError:
            pass
        for fn in filenames:
            p = dp / fn
            if not p.is_symlink():
                try:
                    os.utime(p, now)
                except OSError:
                    pass


def extract_tar_xz(archive: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Prefer system `tar -m -xJf` for speed and TTL-safe mtime preservation.
    cmd = ["tar", "-m", "-xJf", str(archive), "-C", str(dest_dir)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        with tarfile.open(archive, mode="r:xz") as tf:
            tf.extractall(dest_dir)
    touch_tree(dest_dir)


def find_payload_root(staging: Path, marker_relpaths: Iterable[str]) -> Path:
    for rel in marker_relpaths:
        if (staging / rel).exists():
            return staging
    for root, dirs, files in os.walk(staging):
        rpath = Path(root)
        for rel in marker_relpaths:
            if (rpath / rel).exists():
                return rpath
    entries = [p for p in staging.iterdir() if p.name != "__MACOSX"]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return staging


def install_dir(src: Path, dst: Path, clean: bool) -> None:
    if dst.is_symlink():
        dst.unlink()
    elif clean and dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copytree(src, dst, symlinks=True)
    else:
        for item in src.iterdir():
            target = dst / item.name
            if item.is_dir() and not item.is_symlink():
                shutil.copytree(item, target, symlinks=True, dirs_exist_ok=True)
            else:
                if target.exists() or target.is_symlink():
                    target.unlink()
                shutil.copy2(item, target, follow_symlinks=False)
    touch_tree(dst)


def setup_ddk_r54p3(predownloaded: Path, prebuilts: Path, clean: bool) -> bool:
    candidates = [
        predownloaded / "mali_google_r54p3_vulkan_icd-bookworm-release-mode.tar.xz",
        predownloaded / "ddk_r54p3_vulkan_icd.tar.xz",
    ]
    archive = next((p for p in candidates if p.is_file()), None)
    if not archive:
        print(f"[skip] ddk_r54p3: archive not found in {predownloaded}")
        return False

    dst = prebuilts / "ddk_r54p3_vulkan_icd"
    with tempfile.TemporaryDirectory(prefix="setup_ddk_") as tmp:
        staging = Path(tmp)
        extract_tar_xz(archive, staging)
        payload = find_payload_root(
            staging,
            [
                "libGLES_mali.so",
                "mali_google_r54p3_icd_kbase_direct.x86_64.json",
                "mali_google_r54p3_icd_uapi.x86_64.json",
            ],
        )
        install_dir(payload, dst, clean=clean)
        obsolete = dst / "libmali_kbase_emu_stub.so"
        if obsolete.exists():
            obsolete.unlink()
    print(f"[ok]   ddk_r54p3 -> {dst} (from {archive.name})")
    return True


def setup_vulkan_panfrost(predownloaded: Path, prebuilts: Path, clean: bool) -> bool:
    candidates = [
        predownloaded / "vulkan_panfrost.tar.xz",
        predownloaded / "vulkan_panfrost-bookworm.tar.xz",
    ]
    archive = next((p for p in candidates if p.is_file()), None)
    if not archive:
        print(f"[skip] vulkan_panfrost: archive not found in {predownloaded}")
        return False

    dst = prebuilts / "vulkan_panfrost"
    with tempfile.TemporaryDirectory(prefix="setup_panfrost_") as tmp:
        staging = Path(tmp)
        extract_tar_xz(archive, staging)
        payload = find_payload_root(
            staging,
            [
                "headless/libvulkan_panfrost.so",
                "headed/libvulkan_panfrost.so",
                "panfrost_vk_compile",
            ],
        )
        install_dir(payload, dst, clean=clean)
    print(f"[ok]   vulkan_panfrost -> {dst} (from {archive.name})")
    return True


def setup_vkcts(predownloaded: Path, prebuilts: Path, clean: bool) -> bool:
    candidates = [
        predownloaded / "vkcts-bookworm-vulkan_headless-Release.zip",
        predownloaded / "vkcts.zip",
    ]
    archive = next((p for p in candidates if p.is_file()), None)
    if not archive:
        print(f"[skip] vkcts: archive not found in {predownloaded}")
        return False

    dst = prebuilts / "vkcts"
    with tempfile.TemporaryDirectory(prefix="setup_vkcts_") as tmp:
        staging = Path(tmp)
        unpacked = staging / "unpacked"
        unpacked.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(staging / "zip")
        nested_tars = sorted((staging / "zip").rglob("*.tar.xz"))
        if nested_tars:
            for nt in nested_tars:
                extract_tar_xz(nt, unpacked)
            payload = find_payload_root(
                unpacked,
                ["external/vulkancts/modules/vulkan/deqp-vk"],
            )
        else:
            payload = find_payload_root(
                staging / "zip",
                ["external/vulkancts/modules/vulkan/deqp-vk"],
            )
        install_dir(payload, dst, clean=clean)
    deqp_bin = dst / "external/vulkancts/modules/vulkan/deqp-vk"
    if deqp_bin.exists():
        deqp_bin.chmod(deqp_bin.stat().st_mode | 0o111)
    print(f"[ok]   vkcts -> {dst} (from {archive.name})")
    return True


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Extract predownloaded ICD and VK CTS archives into third_party/prebuilts/."
    )
    parser.add_argument(
        "--predownloaded-dir",
        type=Path,
        default=repo_root / "predownloaded",
        help="Directory containing predownloaded archives (default: <repo>/predownloaded).",
    )
    parser.add_argument(
        "--prebuilts-dir",
        type=Path,
        default=repo_root / "third_party/prebuilts",
        help="Target prebuilts directory (default: <repo>/third_party/prebuilts).",
    )
    parser.add_argument(
        "--only",
        choices=["all", "ddk_r54p3", "vulkan_panfrost", "vkcts"],
        default="all",
        help="Extract only a specific bundle (default: all).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing destination directory before extracting.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero if any requested archive is missing.",
    )
    args = parser.parse_args()

    dispatch = {
        "ddk_r54p3": setup_ddk_r54p3,
        "vulkan_panfrost": setup_vulkan_panfrost,
        "vkcts": setup_vkcts,
    }
    targets = list(dispatch.keys()) if args.only == "all" else [args.only]

    ok_count = 0
    missing: List[str] = []
    for name in targets:
        if dispatch[name](args.predownloaded_dir, args.prebuilts_dir, args.clean):
            ok_count += 1
        else:
            missing.append(name)

    if args.strict and missing:
        print(f"ERROR: missing archives for: {', '.join(missing)}", file=sys.stderr)
        return 1
    if ok_count == 0:
        print("No archives extracted.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
