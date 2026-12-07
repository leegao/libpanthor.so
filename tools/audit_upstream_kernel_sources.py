#!/usr/bin/env python3
"""Audit that lifted kernel_subset trees are byte-for-byte unmodified vs upstream archives.

Checks:
  1. <repo>/kernel_subset/**              against predownloaded/panthor_ko_src.zip
  2. <repo>/mali_kbase_ko/kernel_subset/** against predownloaded/kbase_mali_ko_src.zip

Every file under either kernel_subset directory MUST:
  - exist at the corresponding relative path inside its upstream source zip, and
  - match the upstream file's SHA-256 digest byte-for-byte.

Userspace shims and compatibility headers belong under ukshim/include/ or
mali_kbase_ko/shim_include/, never inside kernel_subset/.

Usage:
  python3 tools/audit_upstream_kernel_sources.py
  python3 tools/audit_upstream_kernel_sources.py --verbose
  python3 tools/audit_upstream_kernel_sources.py --json
  python3 tools/audit_upstream_kernel_sources.py --panthor-zip /path/to/panthor_ko_src.zip
"""

import argparse
import difflib
import hashlib
import json
import os
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class TreeAuditResult:
    name: str
    subset_dir: str
    archive_path: str
    matched: int = 0
    modified: List[Dict[str, str]] = field(default_factory=list)
    extra: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.modified) == 0 and len(self.extra) == 0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_zip_index(zip_path: Path, strip_prefixes: Tuple[str, ...]) -> Dict[str, Tuple[str, bytes]]:
    """Return map of normalized_rel_path -> (raw_zip_name, bytes)."""
    index: Dict[str, Tuple[str, bytes]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw = info.filename
            norm = raw
            for pref in strip_prefixes:
                if norm.startswith(pref):
                    norm = norm[len(pref):]
                    break
            index[norm] = (raw, zf.read(info.filename))
    return index


def audit_tree(
    name: str,
    subset_dir: Path,
    archive_path: Path,
    strip_prefixes: Tuple[str, ...],
    verbose: bool = False,
) -> TreeAuditResult:
    res = TreeAuditResult(
        name=name,
        subset_dir=str(subset_dir),
        archive_path=str(archive_path),
    )
    if not subset_dir.is_dir():
        raise FileNotFoundError(f"kernel_subset directory not found: {subset_dir}")
    if not archive_path.is_file():
        raise FileNotFoundError(f"upstream archive not found: {archive_path}")

    zip_index = build_zip_index(archive_path, strip_prefixes)

    for root, dirs, files in os.walk(subset_dir):
        dirs.sort()
        for fname in sorted(files):
            fpath = Path(root) / fname
            rel = fpath.relative_to(subset_dir).as_posix()
            local_bytes = fpath.read_bytes()
            if rel not in zip_index:
                res.extra.append(rel)
                continue
            raw_name, up_bytes = zip_index[rel]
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
    return res


def main() -> int:
    repo_default = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Verify kernel_subset files are byte-for-byte identical to upstream archives."
    )
    parser.add_argument("--repo-root", type=Path, default=repo_default,
                        help="Path to libpanthor_repo root (default: auto-detected)")
    parser.add_argument("--panthor-zip", type=Path, default=None,
                        help="Path to panthor_ko_src.zip (default: <repo>/predownloaded/panthor_ko_src.zip)")
    parser.add_argument("--kbase-zip", type=Path, default=None,
                        help="Path to kbase_mali_ko_src.zip (default: <repo>/predownloaded/kbase_mali_ko_src.zip)")
    parser.add_argument("--only", choices=("all", "panthor", "kbase"), default="all",
                        help="Audit only one kernel_subset tree (default: all)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print diff previews for modified files")
    parser.add_argument("--json", action="store_true",
                        help="Emit machine-readable JSON summary")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    panthor_zip = (args.panthor_zip or (repo_root / "predownloaded" / "panthor_ko_src.zip")).resolve()
    kbase_zip = (args.kbase_zip or (repo_root / "predownloaded" / "kbase_mali_ko_src.zip")).resolve()

    targets = []
    if args.only in ("all", "panthor"):
        targets.append((
            "panthor_ko",
            repo_root / "kernel_subset",
            panthor_zip,
            ("kernel-drm-next/", "panthor-drm-next/"),
        ))
    if args.only in ("all", "kbase"):
        targets.append((
            "mali_kbase_ko",
            repo_root / "mali_kbase_ko" / "kernel_subset",
            kbase_zip,
            (
                "mali_kbase_r54p3/driver/product/kernel/",
                "driver/product/kernel/",
            ),
        ))

    results: List[TreeAuditResult] = []
    for name, subset_dir, zpath, prefixes in targets:
        try:
            results.append(audit_tree(name, subset_dir, zpath, prefixes, verbose=args.verbose))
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
                    "subset_dir": r.subset_dir,
                    "archive_path": r.archive_path,
                    "matched": r.matched,
                    "modified": r.modified,
                    "extra": r.extra,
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
                f"extra={len(r.extra)} (archive: {os.path.relpath(r.archive_path, repo_root)})"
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

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
