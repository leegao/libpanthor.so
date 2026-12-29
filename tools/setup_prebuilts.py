#!/usr/bin/env python3
"""Extract predownloaded Vulkan ICD, VK CTS, SPIRV-Tools, and upstream kernel source archives.

Targets (relative to repo root):
  - third_party/prebuilts/ddk_r54p3_vulkan_icd/
      from predownloaded/mali_google_r54p3_vulkan_icd-bookworm-release-mode.tar.xz
  - third_party/prebuilts/vulkan_panfrost/
      from predownloaded/vulkan_panfrost.tar.xz
  - third_party/prebuilts/vkcts/
      from predownloaded/vkcts-bookworm-vulkan_headless-Release.zip
  - third_party/prebuilts/spirv-tools/
      from predownloaded/spirv-tools-linux-x86_64.tar.xz
      (binaries installed flat into spirv-tools/, matching the tarball layout)
  - third_party/prebuilts/gfxreconstruct/
      from predownloaded/gfxreconstruct-bookworm-amd64.tar.xz
  - panthor_ko/upstream/
      manifest-driven from panthor_ko/upstream_files.txt + predownloaded/panthor_ko_src.zip
  - mali_kbase_ko/AX504X08X-r54p3/upstream/
      manifest-driven from mali_kbase_ko/AX504X08X-r54p3/upstream_files.txt
      + predownloaded/AX504X08X-SW-99002-r54p3-00eac0.tar.gz

Handles nested tarballs inside the VK CTS zip, normalizes common archive root
prefixes, and refreshes mtimes on extracted files so TTL-based sandboxes never
reap freshly unpacked assets.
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
from typing import Dict, Iterable, List, Optional, Tuple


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


def extract_tar_xz(
    archive: Path, dest_dir: Path, touch_root: Optional[Path] = None
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Prefer system `tar -m -xJf` for speed and TTL-safe mtime preservation.
    cmd = ["tar", "-m", "-xJf", str(archive), "-C", str(dest_dir)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        with tarfile.open(archive, mode="r:xz") as tf:
            tf.extractall(dest_dir)
    touch_tree(touch_root if touch_root is not None else dest_dir)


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


def read_manifest(manifest_path: Path) -> List[str]:
    entries: List[str] = []
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        entries.append(line)
    return entries


def normalize_member_name(name: str, strip_prefixes: Tuple[str, ...]) -> str:
    norm = name
    while norm.startswith("./"):
        norm = norm[2:]
    for pref in strip_prefixes:
        if norm.startswith(pref):
            norm = norm[len(pref):]
            break
    return norm


def extract_manifest_from_archive(
    archive: Path,
    manifest_path: Path,
    dest_dir: Path,
    strip_prefixes: Tuple[str, ...],
    clean: bool,
) -> int:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"upstream manifest not found: {manifest_path}")
    wanted = read_manifest(manifest_path)
    wanted_set = set(wanted)

    extracted: Dict[str, bytes] = {}
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = normalize_member_name(info.filename, strip_prefixes)
                if norm in wanted_set:
                    extracted[norm] = zf.read(info.filename)
    else:
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                norm = normalize_member_name(member.name, strip_prefixes)
                if norm in wanted_set:
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        extracted[norm] = fobj.read()

    missing = [rel for rel in wanted if rel not in extracted]
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(
            f"{len(missing)} manifest entries missing from {archive.name}: {preview}"
        )

    if clean and dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel in wanted:
        out_path = dest_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(extracted[rel])
    touch_tree(dest_dir)
    return len(wanted)


def setup_ddk_r54p3(
    repo_root: Path, predownloaded: Path, prebuilts: Path, clean: bool
) -> bool:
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
    print(f"[ok]   ddk_r54p3 -> {dst} (from {archive.name})")
    return True


def setup_vulkan_panfrost(
    repo_root: Path, predownloaded: Path, prebuilts: Path, clean: bool
) -> bool:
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


def setup_vkcts(
    repo_root: Path, predownloaded: Path, prebuilts: Path, clean: bool
) -> bool:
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


def setup_spirv_tools(
    repo_root: Path, predownloaded: Path, prebuilts: Path, clean: bool
) -> bool:
    candidates = [
        predownloaded / "spirv-tools-linux-x86_64.tar.xz",
        predownloaded / "spirv-tools.tar.xz",
    ]
    archive = next((p for p in candidates if p.is_file()), None)
    if not archive:
        print(f"[skip] spirv_tools: archive not found in {predownloaded}")
        return False

    dst = prebuilts / "spirv-tools"
    with tempfile.TemporaryDirectory(prefix="setup_spirv_tools_") as tmp:
        staging = Path(tmp)
        extract_tar_xz(archive, staging)
        payload = find_payload_root(
            staging,
            ["spirv-as", "spirv-val"],
        )
        install_dir(payload, dst, clean=clean)
    for tool in dst.iterdir():
        if tool.is_file() and not tool.is_symlink():
            tool.chmod(tool.stat().st_mode | 0o111)
    print(f"[ok]   spirv_tools -> {dst} (from {archive.name})")
    return True


def setup_gfxreconstruct(
    repo_root: Path, predownloaded: Path, prebuilts: Path, clean: bool
) -> bool:
    candidates = [
        predownloaded / "gfxreconstruct-bookworm-amd64.tar.xz",
        predownloaded / "gfxreconstruct.tar.xz",
    ]
    archive = next((p for p in candidates if p.is_file()), None)
    if not archive:
        print(f"[skip] gfxreconstruct: archive not found in {predownloaded}")
        return False

    dst = prebuilts / "gfxreconstruct"
    with tempfile.TemporaryDirectory(prefix="setup_gfxrecon_") as tmp:
        staging = Path(tmp)
        extract_tar_xz(archive, staging)
        payload = find_payload_root(
            staging,
            [
                "bin/gfxrecon-replay",
                "lib/libVkLayer_gfxreconstruct.so",
                "share/vulkan/explicit_layer.d/VkLayer_gfxreconstruct.json",
            ],
        )
        install_dir(payload, dst, clean=clean)
    bin_dir = dst / "bin"
    if bin_dir.is_dir():
        for tool in bin_dir.iterdir():
            if tool.is_file() and not tool.is_symlink():
                tool.chmod(tool.stat().st_mode | 0o111)
    env_sh = dst / "env.sh"
    if env_sh.is_file():
        env_sh.chmod(env_sh.stat().st_mode | 0o111)
    print(f"[ok]   gfxreconstruct -> {dst} (from {archive.name})")
    return True


def setup_panthor_upstream(
    repo_root: Path, predownloaded: Path, prebuilts: Path, clean: bool
) -> bool:
    del prebuilts
    archive = predownloaded / "panthor_ko_src.zip"
    if not archive.is_file():
        print(f"[skip] panthor_upstream: archive not found at {archive}")
        return False
    manifest = repo_root / "panthor_ko" / "upstream_files.txt"
    dst = repo_root / "panthor_ko" / "upstream"
    count = extract_manifest_from_archive(
        archive=archive,
        manifest_path=manifest,
        dest_dir=dst,
        strip_prefixes=("kernel-drm-next/", "panthor-drm-next/"),
        clean=clean,
    )
    print(f"[ok]   panthor_upstream -> {dst} ({count} files from {archive.name})")
    return True


KBASE_UPSTREAM_VARIANTS = (
    ("AX504X08X-r54p3", "AX504X08X-SW-99002-r54p3-00eac0.tar.gz"),
    ("VX504X08X-r54p3", "VX504X08X-SW-99002-r54p3-01eac0.tar.gz"),
)


def setup_kbase_upstream(
    repo_root: Path, predownloaded: Path, prebuilts: Path, clean: bool
) -> bool:
    del prebuilts
    any_ok = True
    for variant, archive_name in KBASE_UPSTREAM_VARIANTS:
        archive = predownloaded / archive_name
        manifest = repo_root / "mali_kbase_ko" / variant / "upstream_files.txt"
        dst = repo_root / "mali_kbase_ko" / variant / "upstream"
        if not manifest.is_file():
            continue
        if not archive.is_file():
            print(f"[skip] kbase_upstream ({variant}): {archive.name} not found in {predownloaded}")
            any_ok = False
            continue
        count = extract_manifest_from_archive(
            archive=archive,
            manifest_path=manifest,
            dest_dir=dst,
            strip_prefixes=(
                "mali_kbase_r54p3/driver/product/kernel/",
                "driver/product/kernel/",
            ),
            clean=clean,
        )
        print(f"[ok]   kbase_upstream ({variant}) -> {dst} ({count} files from {archive.name})")
    return any_ok


GFXR_ARCHIVES = (
    "all_gfxr.tar.xz",
    "core_gfxr.tar.xz",
    "others_gfxr.tar.xz",
)


def setup_gfxr(
    repo_root: Path, predownloaded: Path, prebuilts: Path, clean: bool
) -> bool:
    del prebuilts
    archives = [predownloaded / name for name in GFXR_ARCHIVES if (predownloaded / name).is_file()]
    if not archives:
        print(
            f"[skip] gfxr: none of {', '.join(GFXR_ARCHIVES)} found in {predownloaded}"
        )
        return False

    dst = repo_root / "gfxr"
    if clean and dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        extract_tar_xz(archive, repo_root, touch_root=dst)
        print(f"[ok]   gfxr -> {dst} (from {archive.name})")
    return True


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Extract predownloaded ICD, VK CTS, SPIRV-Tools, and upstream kernel source archives."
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
        choices=[
            "all",
            "upstream",
            "panthor_upstream",
            "kbase_upstream",
            "ddk_r54p3",
            "vulkan_panfrost",
            "vkcts",
            "spirv_tools",
            "spirv-tools",
            "gfxreconstruct",
        ],
        default="all",
        help="Extract only a specific bundle or group (default: all).",
    )
    parser.add_argument(
        "--gfxr",
        action="store_true",
        help="Extract predownloaded gfxr archives (all_gfxr.tar.xz, core_gfxr.tar.xz, others_gfxr.tar.xz) into <repo>/gfxr.",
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

    if args.gfxr:
        ok = setup_gfxr(repo_root, args.predownloaded_dir, args.prebuilts_dir, args.clean)
        if args.strict and not ok:
            print("ERROR: missing archives for: gfxr", file=sys.stderr)
            return 1
        if not ok:
            print("No archives extracted.", file=sys.stderr)
        return 0

    dispatch = {
        "ddk_r54p3": setup_ddk_r54p3,
        "vulkan_panfrost": setup_vulkan_panfrost,
        "vkcts": setup_vkcts,
        "spirv_tools": setup_spirv_tools,
        "gfxreconstruct": setup_gfxreconstruct,
        "panthor_upstream": setup_panthor_upstream,
        "kbase_upstream": setup_kbase_upstream,
    }
    if args.only == "spirv-tools":
        args.only = "spirv_tools"
    if args.only == "all":
        targets = list(dispatch.keys())
    elif args.only == "upstream":
        targets = ["panthor_upstream", "kbase_upstream"]
    else:
        targets = [args.only]

    ok_count = 0
    missing: List[str] = []
    for name in targets:
        if dispatch[name](repo_root, args.predownloaded_dir, args.prebuilts_dir, args.clean):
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
