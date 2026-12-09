#!/usr/bin/env python3
"""Automated POSIX syscall parity & fd-lifecycle audit for LD_PRELOAD interposers.

Checks both dynamic symbol exports (via `nm -D --defined-only`) and source-level
fd-duplication / fd-close notification invariants across:
  - build/libpanthor_emu.so             (panthor_ko/src/panthor_emu_preload.c)
  - build/mali_kbase_ko/libmali_kbase_emu.so (mali_kbase_ko/src/kbase_emu_preload.c)
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

REQUIRED_COMMON_POSIX_SYSCALLS: Tuple[str, ...] = (
    "access",
    "close",
    "dup",
    "dup2",
    "dup3",
    "fcntl",
    "fcntl64",
    "fstat",
    "fstat64",
    "ioctl",
    "mmap",
    "mmap64",
    "munmap",
    "open",
    "open64",
    "openat",
    "openat64",
    "poll",
    "stat",
    "stat64",
)

REQUIRED_KBASE_EXTRA_SYSCALLS: Tuple[str, ...] = (
    "epoll_ctl",
    "epoll_pwait",
    "epoll_wait",
    "mprotect",
    "read",
)

REQUIRED_DUP_FUNCTIONS: Tuple[str, ...] = (
    "dup",
    "dup2",
    "dup3",
    "fcntl",
    "fcntl64",
)


def list_exported_symbols(so_path: Path) -> Set[str]:
    proc = subprocess.run(
        ["nm", "-D", "--defined-only", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    syms: Set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            sym = parts[2].split("@")[0]
            syms.add(sym)
    return syms


def extract_c_function_body(src: str, func_name: str) -> str:
    pattern = re.compile(
        rf"^(?:int|ssize_t|void\s*\*)\s+{re.escape(func_name)}\s*\([^)]*\)\s*\{{",
        re.M,
    )
    m = pattern.search(src)
    if not m:
        return ""
    start = m.end() - 1
    depth = 0
    for idx in range(start, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : idx + 1]
    return ""


def audit_library(
    name: str,
    so_path: Path,
    src_path: Path,
    required_syms: Tuple[str, ...],
    dup_hook: str,
    close_hook: str,
    extra_checks: bool = False,
) -> List[str]:
    errors: List[str] = []

    if not so_path.is_file():
        errors.append(f"[{name}] missing shared library: {so_path}")
    else:
        exported = list_exported_symbols(so_path)
        missing = sorted(set(required_syms) - exported)
        if missing:
            errors.append(
                f"[{name}] missing exported POSIX syscall symbols in {so_path.name}: {', '.join(missing)}"
            )

    if not src_path.is_file():
        errors.append(f"[{name}] missing source file: {src_path}")
        return errors

    src = src_path.read_text(encoding="utf-8")

    close_body = extract_c_function_body(src, "close")
    if not close_body:
        errors.append(f"[{name}] could not locate close() definition in {src_path}")
    elif close_hook not in close_body:
        errors.append(f"[{name}] close() does not call {close_hook} in {src_path}")

    for fn in REQUIRED_DUP_FUNCTIONS:
        body = extract_c_function_body(src, fn)
        if not body:
            errors.append(f"[{name}] could not locate {fn}() definition in {src_path}")
        elif dup_hook not in body:
            errors.append(f"[{name}] {fn}() does not call {dup_hook} in {src_path}")

    if extra_checks:
        m = re.search(r"\.access_mali\s*=\s*(\w+)", src)
        if not m or m.group(1) == "NULL":
            errors.append(f"[{name}] g_kbase_emu_backend_ops.access_mali is NULL or missing in {src_path}")
        for field in ("fstat_mali", "stat_mali"):
            m = re.search(rf"\.{field}\s*=\s*(\w+)", src)
            if not m or m.group(1) != "NULL":
                errors.append(
                    f"[{name}] g_kbase_emu_backend_ops.{field} must stay NULL (AArch64 128B vs x86-64 144B struct stat ABI) in {src_path}"
                )

    return errors


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Audit POSIX syscall interposition parity between libpanthor_emu.so and libmali_kbase_emu.so."
    )
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--build-dir", type=Path, default=repo_root / "build")
    args = parser.parse_args()

    panthor_so = args.build_dir / "libpanthor_emu.so"
    kbase_so = args.build_dir / "mali_kbase_ko/libmali_kbase_emu.so"
    panthor_src = args.repo_root / "panthor_ko/src/panthor_emu_preload.c"
    kbase_src = args.repo_root / "mali_kbase_ko/src/kbase_emu_preload.c"

    errors: List[str] = []
    errors.extend(
        audit_library(
            name="panthor_emu_preload",
            so_path=panthor_so,
            src_path=panthor_src,
            required_syms=REQUIRED_COMMON_POSIX_SYSCALLS,
            dup_hook="ukshim_syncobj_notify_fd_dup",
            close_hook="ukshim_vfs_notify_fd_closed",
        )
    )
    errors.extend(
        audit_library(
            name="kbase_emu_preload",
            so_path=kbase_so,
            src_path=kbase_src,
            required_syms=REQUIRED_COMMON_POSIX_SYSCALLS + REQUIRED_KBASE_EXTRA_SYSCALLS,
            dup_hook="ukshim_vfs_notify_fd_dup",
            close_hook="ukshim_vfs_notify_fd_closed",
            extra_checks=True,
        )
    )

    if errors:
        print("PRELOAD PARITY AUDIT FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(
        f"PASS: preload parity audit verified "
        f"(panthor={len(REQUIRED_COMMON_POSIX_SYSCALLS)} POSIX syscalls, "
        f"kbase={len(REQUIRED_COMMON_POSIX_SYSCALLS) + len(REQUIRED_KBASE_EXTRA_SYSCALLS)} POSIX syscalls, "
        f"dup/close hooks + backend_ops clean)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
