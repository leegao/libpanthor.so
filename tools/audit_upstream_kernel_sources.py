#!/usr/bin/env python3
"""Audit that lifted upstream trees are byte-for-byte unmodified vs upstream archives
and stay in exact sync with their upstream_files.txt extraction manifests.

Checks:
  1. <repo>/panthor_ko/upstream/**
       against predownloaded/panthor_ko_src.zip + panthor_ko/upstream_files.txt
  2. <repo>/mali_kbase_ko/AX504X08X-r54p3/upstream/**
       against predownloaded/AX504X08X-SW-99002-r54p3-00eac0.tar.gz
       + mali_kbase_ko/AX504X08X-r54p3/upstream_files.txt

Every file under either upstream directory MUST:
  - exist at the corresponding relative path inside its upstream archive,
  - match the upstream file's SHA-256 digest byte-for-byte, and
  - match the sorted manifest in upstream_files.txt (no unlisted or missing entries).

Userspace shims and compatibility headers belong under panthor_ko/shim_include/ or
mali_kbase_ko/AX504X08X-r54p3/shim_include/, never inside upstream/.

Usage:
  python3 -m tools.audit_upstream_kernel_sources
  python3 -m tools.audit_upstream_kernel_sources --verbose
  python3 -m tools.audit_upstream_kernel_sources --json
"""

import argparse
import difflib
import hashlib
import json
import os
import sys
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class TreeAuditResult:
    name: str
    upstream_dir: str
    manifest_path: str
    archive_path: str
    matched: int = 0
    modified: List[Dict[str, str]] = field(default_factory=list)
    extra: List[str] = field(default_factory=list)
    manifest_missing_on_disk: List[str] = field(default_factory=list)
    manifest_unlisted_on_disk: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            len(self.modified) == 0
            and len(self.extra) == 0
            and len(self.manifest_missing_on_disk) == 0
            and len(self.manifest_unlisted_on_disk) == 0
        )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_member_name(raw: str, strip_prefixes: Tuple[str, ...]) -> str:
    norm = raw
    while norm.startswith("./"):
        norm = norm[2:]
    for pref in strip_prefixes:
        if norm.startswith(pref):
            norm = norm[len(pref):]
            break
    return norm


def build_archive_index(
    archive_path: Path, strip_prefixes: Tuple[str, ...]
) -> Dict[str, Tuple[str, bytes]]:
    """Return map of normalized_rel_path -> (raw_archive_name, bytes) for zip or tar.*."""
    index: Dict[str, Tuple[str, bytes]] = {}
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = normalize_member_name(info.filename, strip_prefixes)
                index[norm] = (info.filename, zf.read(info.filename))
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                norm = normalize_member_name(member.name, strip_prefixes)
                index[norm] = (member.name, fobj.read())
    return index


def read_manifest(manifest_path: Path) -> List[str]:
    entries: List[str] = []
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        entries.append(line)
    return entries


def audit_tree(
    name: str,
    upstream_dir: Path,
    manifest_path: Path,
    archive_path: Path,
    strip_prefixes: Tuple[str, ...],
    verbose: bool = False,
) -> TreeAuditResult:
    res = TreeAuditResult(
        name=name,
        upstream_dir=str(upstream_dir),
        manifest_path=str(manifest_path),
        archive_path=str(archive_path),
    )
    if not upstream_dir.is_dir():
        raise FileNotFoundError(f"upstream directory not found: {upstream_dir}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"upstream manifest not found: {manifest_path}")
    if not archive_path.is_file():
        raise FileNotFoundError(f"upstream archive not found: {archive_path}")

    archive_index = build_archive_index(archive_path, strip_prefixes)
    manifest_set = set(read_manifest(manifest_path))
    disk_files: List[str] = []

    for root, dirs, files in os.walk(upstream_dir):
        dirs.sort()
        for fname in sorted(files):
            fpath = Path(root) / fname
            rel = fpath.relative_to(upstream_dir).as_posix()
            disk_files.append(rel)
            local_bytes = fpath.read_bytes()
            if rel not in archive_index:
                res.extra.append(rel)
                continue
            raw_name, up_bytes = archive_index[rel]
            local_sha = sha256_bytes(local_bytes)
            up_sha = sha256_bytes(up_bytes)
            if local_sha == up_sha:
                res.matched += 1
            else:
                entry = {
                    "path": rel,
                    "archive_entry": raw_name,
                    "local_sha256": local_sha,
                    "upstream_sha256": up_sha,
                }
                if verbose:
                    diff_lines = list(
                        difflib.unified_diff(
                            up_bytes.decode("utf-8", errors="replace").splitlines(keepends=True),
                            local_bytes.decode("utf-8", errors="replace").splitlines(keepends=True),
                            fromfile=f"upstream/{rel}",
                            tofile=f"local/{rel}",
                            n=2,
                        )
                    )
                    entry["diff_preview"] = "".join(diff_lines[:40])
                res.modified.append(entry)

    disk_set = set(disk_files)
    res.manifest_missing_on_disk = sorted(manifest_set - disk_set)
    res.manifest_unlisted_on_disk = sorted(disk_set - manifest_set)
    return res


def main() -> int:
    repo_default = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Verify upstream kernel trees match upstream archives and manifests."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=repo_default,
        help="Path to libpanthor_repo root (default: auto-detected)",
    )
    parser.add_argument(
        "--panthor-archive",
        "--panthor-zip",
        dest="panthor_archive",
        type=Path,
        default=None,
        help="Path to panthor_ko_src.zip (default: <repo>/predownloaded/panthor_ko_src.zip)",
    )
    parser.add_argument(
        "--kbase-archive",
        "--kbase-zip",
        dest="kbase_archive",
        type=Path,
        default=None,
        help="Path to AX504X08X-SW-99002-r54p3-00eac0.tar.gz",
    )
    parser.add_argument(
        "--kbase-variant",
        default="all",
        help="Versioned directory under mali_kbase_ko/ or 'all' (default: all)",
    )
    parser.add_argument(
        "--only",
        choices=("all", "panthor", "kbase"),
        default="all",
        help="Audit only one upstream tree (default: all)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print diff previews for modified files",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    panthor_archive = (
        args.panthor_archive or (repo_root / "predownloaded" / "panthor_ko_src.zip")
    ).resolve()
    kbase_archive = (
        args.kbase_archive
        or (repo_root / "predownloaded" / "AX504X08X-SW-99002-r54p3-00eac0.tar.gz")
    ).resolve()

    targets = []
    if args.only in ("all", "panthor"):
        targets.append((
            "panthor_ko",
            repo_root / "panthor_ko" / "upstream",
            repo_root / "panthor_ko" / "upstream_files.txt",
            panthor_archive,
            ("kernel-drm-next/", "panthor-drm-next/"),
        ))
    kbase_variants = (
        ("AX504X08X-r54p3", "AX504X08X-SW-99002-r54p3-00eac0.tar.gz"),
        ("VX504X08X-r54p3", "VX504X08X-SW-99002-r54p3-01eac0.tar.gz"),
    )
    if args.only in ("all", "kbase"):
        for variant, default_archive in kbase_variants:
            if args.kbase_variant != "all" and args.kbase_variant != variant:
                continue
            kbase_root = repo_root / "mali_kbase_ko" / variant
            arch = (
                args.kbase_archive
                if (args.kbase_archive and args.kbase_variant == variant)
                else (repo_root / "predownloaded" / default_archive)
            ).resolve()
            targets.append((
                f"mali_kbase_ko/{variant}",
                kbase_root / "upstream",
                kbase_root / "upstream_files.txt",
                arch,
                (
                    "mali_kbase_r54p3/driver/product/kernel/",
                    "driver/product/kernel/",
                ),
            ))

    results: List[TreeAuditResult] = []
    for name, up_dir, manifest_path, apath, prefixes in targets:
        try:
            results.append(
                audit_tree(
                    name, up_dir, manifest_path, apath, prefixes, verbose=args.verbose
                )
            )
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    all_ok = all(r.ok for r in results)

    if args.json:
        payload = {
            "ok": all_ok,
            "trees": [
                {
                    "name": r.name,
                    "upstream_dir": r.upstream_dir,
                    "manifest_path": r.manifest_path,
                    "archive_path": r.archive_path,
                    "matched": r.matched,
                    "modified": r.modified,
                    "extra": r.extra,
                    "manifest_missing_on_disk": r.manifest_missing_on_disk,
                    "manifest_unlisted_on_disk": r.manifest_unlisted_on_disk,
                    "ok": r.ok,
                }
                for r in results
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        for r in results:
            status = "PASS" if r.ok else "FAIL"
            print(
                f"[{status}] {r.name}: matched={r.matched} modified={len(r.modified)} "
                f"extra={len(r.extra)} manifest_missing={len(r.manifest_missing_on_disk)} "
                f"manifest_unlisted={len(r.manifest_unlisted_on_disk)} "
                f"(archive: {os.path.relpath(r.archive_path, repo_root)})"
            )
            for m in r.modified:
                print(
                    f"  MODIFIED: {m['path']} "
                    f"(local={m['local_sha256'][:12]} != upstream={m['upstream_sha256'][:12]})"
                )
                if args.verbose and m.get("diff_preview"):
                    print(m["diff_preview"])
            for e in r.extra:
                print(f"  EXTRA (not in upstream archive): {e}")
            for m in r.manifest_missing_on_disk:
                print(f"  MANIFEST MISSING ON DISK: {m}")
            for u in r.manifest_unlisted_on_disk:
                print(f"  UNLISTED IN MANIFEST: {u}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
