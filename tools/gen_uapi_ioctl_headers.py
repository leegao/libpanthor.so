#!/usr/bin/env python3
"""Auto-generate shared UAPI IOCTL number headers from upstream kernel UAPI headers.

Generates:
  - include/generated/panthor_uapi_ioctls_gen.h
  - include/generated/kbase_uapi_ioctls_gen.h

Usage:
  python3 -m tools.gen_uapi_ioctl_headers          # regenerate headers
  python3 -m tools.gen_uapi_ioctl_headers --check  # verify headers are up to date
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

PANTHOR_DRM_H = REPO_ROOT / "panthor_ko/upstream/include/uapi/drm/panthor_drm.h"
DRM_H = REPO_ROOT / "panthor_ko/upstream/include/uapi/drm/drm.h"
DMABUF_H = REPO_ROOT / "panthor_ko/upstream/include/uapi/linux/dma-buf.h"
SYNC_FILE_H = REPO_ROOT / "panthor_ko/upstream/include/uapi/linux/sync_file.h"

KBASE_IOCTL_H = REPO_ROOT / "mali_kbase_ko/AX504X08X-r54p3/upstream/include/uapi/gpu/arm/midgard/mali_kbase_ioctl.h"
KBASE_CSF_IOCTL_H = REPO_ROOT / "mali_kbase_ko/AX504X08X-r54p3/upstream/include/uapi/gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h"

OUT_DIR = REPO_ROOT / "include/generated"
OUT_PANTHOR = OUT_DIR / "panthor_uapi_ioctls_gen.h"
OUT_KBASE = OUT_DIR / "kbase_uapi_ioctls_gen.h"


def strip_c_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def join_continuations(text: str) -> str:
    return re.sub(r"\\\n", " ", text)


def parse_drm_command_base(drm_h: Path) -> int:
    txt = drm_h.read_text(encoding="utf-8")
    m = re.search(r"^#define\s+DRM_COMMAND_BASE\s+(0x[0-9a-fA-F]+|\d+)", txt, re.M)
    if not m:
        raise RuntimeError(f"Could not find DRM_COMMAND_BASE in {drm_h}")
    return int(m.group(1), 0)


def parse_panthor_ioctl_enums(panthor_h: Path, cmd_base: int) -> List[Tuple[str, int]]:
    txt = strip_c_comments(panthor_h.read_text(encoding="utf-8"))
    m = re.search(r"enum\s+drm_panthor_ioctl_id\s*\{(.*?)\};", txt, re.S)
    if not m:
        raise RuntimeError(f"Could not find enum drm_panthor_ioctl_id in {panthor_h}")
    body = m.group(1)
    entries: List[Tuple[str, int]] = []
    cur = 0
    for raw_item in body.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if "=" in item:
            name, val_s = [p.strip() for p in item.split("=", 1)]
            cur = int(val_s, 0)
        else:
            name = item
        if not name.startswith("DRM_PANTHOR_"):
            continue
        short = name[len("DRM_PANTHOR_"):]
        entries.append((short, cmd_base + cur))
        cur += 1
    if not entries:
        raise RuntimeError(f"Parsed 0 entries from enum drm_panthor_ioctl_id in {panthor_h}")
    return entries


def parse_drm_core_ioctls(drm_h: Path) -> List[Tuple[str, int]]:
    txt = join_continuations(drm_h.read_text(encoding="utf-8"))
    wanted_prefixes = (
        "VERSION",
        "GEM_CLOSE",
        "GET_CAP",
        "PRIME_HANDLE_TO_FD",
        "PRIME_FD_TO_HANDLE",
        "SYNCOBJ_",
    )
    entries: List[Tuple[str, int]] = []
    seen = set()
    for m in re.finditer(
        r"^#define\s+DRM_IOCTL_(\w+)\s+DRM_IO[WR]*\s*\(\s*(0x[0-9a-fA-F]+|\d+)",
        txt,
        re.M,
    ):
        name, val_s = m.group(1), m.group(2)
        if not any(name == p or name.startswith(p) for p in wanted_prefixes):
            continue
        if name in seen:
            continue
        seen.add(name)
        entries.append((name, int(val_s, 0)))
    return entries


def parse_dmabuf_ioctls(dmabuf_h: Path) -> Tuple[str, List[Tuple[str, int]]]:
    txt = join_continuations(dmabuf_h.read_text(encoding="utf-8"))
    m_base = re.search(r"^#define\s+DMA_BUF_BASE\s+'([^']+)'", txt, re.M)
    base_ch = m_base.group(1) if m_base else "b"
    entries: List[Tuple[str, int]] = []
    for m in re.finditer(
        r"^#define\s+DMA_BUF_IOCTL_(\w+)\s+_IO[WR]*\s*\(\s*DMA_BUF_BASE\s*,\s*(0x[0-9a-fA-F]+|\d+)",
        txt,
        re.M,
    ):
        entries.append((m.group(1), int(m.group(2), 0)))
    return base_ch, entries


def parse_sync_file_ioctls(sync_file_h: Path) -> Tuple[str, List[Tuple[str, int]]]:
    txt = join_continuations(sync_file_h.read_text(encoding="utf-8"))
    m_base = re.search(r"^#define\s+SYNC_IOC_MAGIC\s+'([^']+)'", txt, re.M)
    base_ch = m_base.group(1) if m_base else ">"
    entries: List[Tuple[str, int]] = []
    for m in re.finditer(
        r"^#define\s+SYNC_IOC_(\w+)\s+_IO[WR]*\s*\(\s*SYNC_IOC_MAGIC\s*,\s*(0x[0-9a-fA-F]+|\d+)",
        txt,
        re.M,
    ):
        entries.append((m.group(1), int(m.group(2), 0)))
    return base_ch, entries


def parse_kbase_ioctls(headers: List[Path]) -> Tuple[int, List[Tuple[str, int]]]:
    ioctl_type = 0x80
    entries: List[Tuple[str, int]] = []
    for path in headers:
        txt = join_continuations(path.read_text(encoding="utf-8"))
        m_type = re.search(r"^#define\s+KBASE_IOCTL_TYPE\s+(0x[0-9a-fA-F]+|\d+)", txt, re.M)
        if m_type:
            ioctl_type = int(m_type.group(1), 0)
        for m in re.finditer(
            r"^#define\s+(KBASE_IOCTL_\w+)\s+_IO[WR]*\s*\(\s*KBASE_IOCTL_TYPE\s*,\s*(0x[0-9a-fA-F]+|\d+)",
            txt,
            re.M,
        ):
            entries.append((m.group(1), int(m.group(2), 0)))
    if not entries:
        raise RuntimeError("Parsed 0 KBASE_IOCTL entries")
    return ioctl_type, entries


def render_panthor_header() -> str:
    cmd_base = parse_drm_command_base(DRM_H)
    panthor_entries = parse_panthor_ioctl_enums(PANTHOR_DRM_H, cmd_base)
    drm_core_entries = parse_drm_core_ioctls(DRM_H)
    dmabuf_base, dmabuf_entries = parse_dmabuf_ioctls(DMABUF_H)
    sync_magic, sync_entries = parse_sync_file_ioctls(SYNC_FILE_H)

    lines: List[str] = [
        "/* AUTO-GENERATED FILE — DO NOT EDIT BY HAND.",
        " * Generated by: python3 -m tools.gen_uapi_ioctl_headers",
        " * Sources:",
        " *   - panthor_ko/upstream/include/uapi/drm/drm.h",
        " *   - panthor_ko/upstream/include/uapi/drm/panthor_drm.h",
        " *   - panthor_ko/upstream/include/uapi/linux/dma-buf.h",
        " *   - panthor_ko/upstream/include/uapi/linux/sync_file.h",
        " */",
        "#ifndef PANTHOR_UAPI_IOCTLS_GEN_H",
        "#define PANTHOR_UAPI_IOCTLS_GEN_H",
        "",
        f"#define PANTHOR_DRM_COMMAND_BASE_NR 0x{cmd_base:02X}U",
        "",
        "/* Panthor driver-specific DRM IOCTL numbers (_IOC_NR values) */",
    ]
    for short, nr in panthor_entries:
        lines.append(f"#define PANTHOR_IOCTL_NR_{short:<24s} 0x{nr:02X}U")

    lines.extend(["", "/* Core DRM / PRIME / Syncobj IOCTL numbers (_IOC_NR values) */"])
    for name, nr in drm_core_entries:
        lines.append(f"#define DRM_CORE_IOCTL_NR_{name:<24s} 0x{nr:02X}U")

    lines.extend(["", f"/* DMA-BUF IOCTL numbers (type='{dmabuf_base}') */"])
    lines.append(f"#define DMABUF_UAPI_IOCTL_BASE '{dmabuf_base}'")
    for name, nr in dmabuf_entries:
        lines.append(f"#define DMABUF_IOCTL_NR_{name:<24s} 0x{nr:02X}U")

    lines.extend(["", f"/* sync_file IOCTL numbers (type='{sync_magic}') */"])
    lines.append(f"#define SYNC_FILE_UAPI_IOCTL_MAGIC '{sync_magic}'")
    for name, nr in sync_entries:
        lines.append(f"#define SYNC_FILE_IOCTL_NR_{name:<24s} 0x{nr:02X}U")

    lines.extend([
        "",
        "static inline const char *panthor_uapi_ioctl_nr_name(unsigned int nr)",
        "{",
        "\tswitch (nr) {",
    ])
    for short, _ in panthor_entries:
        lines.append(f'\tcase PANTHOR_IOCTL_NR_{short}: return "DRM_IOCTL_PANTHOR_{short}";')
    for name, _ in drm_core_entries:
        lines.append(f'\tcase DRM_CORE_IOCTL_NR_{name}: return "DRM_IOCTL_{name}";')
    lines.extend([
        '\tdefault: return "DRM_IOCTL_UNKNOWN";',
        "\t}",
        "}",
        "",
        "#endif /* PANTHOR_UAPI_IOCTLS_GEN_H */",
        "",
    ])
    return "\n".join(lines)


def render_kbase_header() -> str:
    ioctl_type, entries = parse_kbase_ioctls([KBASE_IOCTL_H, KBASE_CSF_IOCTL_H])

    # Sort by (nr, name) for deterministic output; deduplicate switch cases by nr.
    lines: List[str] = [
        "/* AUTO-GENERATED FILE — DO NOT EDIT BY HAND.",
        " * Generated by: python3 -m tools.gen_uapi_ioctl_headers",
        " * Sources:",
        " *   - mali_kbase_ko/AX504X08X-r54p3/upstream/include/uapi/gpu/arm/midgard/mali_kbase_ioctl.h",
        " *   - mali_kbase_ko/AX504X08X-r54p3/upstream/include/uapi/gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h",
        " */",
        "#ifndef KBASE_UAPI_IOCTLS_GEN_H",
        "#define KBASE_UAPI_IOCTLS_GEN_H",
        "",
        f"#define KBASE_UAPI_IOCTL_TYPE 0x{ioctl_type:02X}U",
        "",
        "/* Mali Kbase & CSF IOCTL numbers (_IOC_NR values) */",
    ]

    for name, nr in sorted(entries, key=lambda kv: (kv[1], kv[0])):
        short = name[len("KBASE_IOCTL_"):]
        lines.append(f"#define KBASE_IOCTL_NR_{short:<34s} {nr}U")

    # For switch lookup, prefer the non-versioned or earliest canonical name per nr.
    by_nr: Dict[int, str] = {}
    for name, nr in entries:
        if nr not in by_nr:
            by_nr[nr] = name
        else:
            # Prefer canonical unversioned name if present (e.g. CS_TILER_HEAP_INIT over _1_13)
            if len(name) < len(by_nr[nr]):
                by_nr[nr] = name

    lines.extend([
        "",
        "static inline const char *kbase_uapi_ioctl_nr_name(unsigned int nr)",
        "{",
        "\tswitch (nr) {",
    ])
    for nr in sorted(by_nr.keys()):
        name = by_nr[nr]
        short = name[len("KBASE_IOCTL_"):]
        lines.append(f'\tcase KBASE_IOCTL_NR_{short}: return "{name}";')
    lines.extend([
        '\tdefault: return "KBASE_IOCTL_UNKNOWN";',
        "\t}",
        "}",
        "",
        "#endif /* KBASE_UAPI_IOCTLS_GEN_H */",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate shared UAPI IOCTL number headers.")
    parser.add_argument("--check", action="store_true", help="Fail if generated headers are out of date.")
    args = parser.parse_args()

    panthor_content = render_panthor_header()
    kbase_content = render_kbase_header()

    targets = [
        (OUT_PANTHOR, panthor_content),
        (OUT_KBASE, kbase_content),
    ]

    if args.check:
        ok = True
        for path, expected in targets:
            if not path.exists():
                print(f"[FAIL] Missing generated header: {path.relative_to(REPO_ROOT)}", file=sys.stderr)
                ok = False
                continue
            actual = path.read_text(encoding="utf-8")
            if actual != expected:
                print(f"[FAIL] Out-of-date generated header: {path.relative_to(REPO_ROOT)}", file=sys.stderr)
                ok = False
            else:
                print(f"[PASS] Up-to-date: {path.relative_to(REPO_ROOT)}")
        return 0 if ok else 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, content in targets:
        path.write_text(content, encoding="utf-8")
        print(f"Generated {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
