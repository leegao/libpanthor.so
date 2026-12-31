#!/usr/bin/env python3
"""Extract vkCreateShaderModule SPIR-V binaries from a GFXReconstruct (.gfxr) trace.

Wraps `gfxrecon-extract` (auto-discovered via tools/gfxrecord/common.py or PATH)
to filter shaders by handle ID, save them as `<handle_id>.spv`, print SPIR-V
metadata, and optionally run `spirv-dis` / `spirv-val`.

Examples:
    # List all shader modules in a trace
    python3 tools/gfxrecord/extract_spirv.py --list gfxr/aio_dx11_cube_lvp_frames1-10.gfxr

    # Extract specific handle IDs (decimal or 0x hex)
    python3 tools/gfxrecord/extract_spirv.py --handle 42,43 --out-dir /tmp/spv trace.gfxr

    # Extract and disassemble a single shader module
    python3 tools/gfxrecord/extract_spirv.py --handle 42 --disasm trace.gfxr
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import find_gfxrecon_tool  # noqa: E402

SPIRV_MAGIC_LE = 0x07230203


def _parse_handle_list(raw_values: Sequence[str]) -> List[int]:
    handles: List[int] = []
    for raw in raw_values:
        for part in raw.split(","):
            tok = part.strip()
            if not tok:
                continue
            handles.append(int(tok, 0))
    return handles


def _parse_spirv_header(data: bytes) -> Optional[Dict[str, object]]:
    if len(data) < 20 or len(data) % 4 != 0:
        return None
    magic, version, generator, bound, schema = struct.unpack_from("<5I", data, 0)
    if magic != SPIRV_MAGIC_LE:
        return None
    major = (version >> 16) & 0xFF
    minor = (version >> 8) & 0xFF
    return {
        "version": f"{major}.{minor}",
        "generator": f"0x{generator:08x}",
        "bound": bound,
        "schema": schema,
        "words": len(data) // 4,
    }


def _find_extracted_shaders(extract_dir: Path) -> Dict[int, Path]:
    shaders: Dict[int, Path] = {}
    for path in sorted(extract_dir.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        if not name.startswith("sh"):
            continue
        suffix = name[2:]
        if not suffix.isdigit():
            continue
        shaders[int(suffix)] = path
    return shaders


def _run_tool(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gfxrecon-extract-spirv",
        description="Dump vkCreateShaderModule SPIR-V binaries by handle ID from a .gfxr trace.",
    )
    parser.add_argument("trace", type=Path, help="Input GFXReconstruct .gfxr file")
    parser.add_argument(
        "--handle",
        "-H",
        action="append",
        default=[],
        help="Handle ID(s) to extract (decimal or 0x hex; repeatable or comma-separated)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Extract all shader modules from the trace",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all vkCreateShaderModule handle IDs and SPIR-V metadata without writing .spv files",
    )
    parser.add_argument(
        "--out-dir",
        "-o",
        type=Path,
        default=None,
        help="Directory to write extracted sh<handle>.spv files (default: <trace>.spirv)",
    )
    parser.add_argument(
        "--disasm",
        action="store_true",
        help="Disassemble selected shader(s) with spirv-dis (prints to stdout if single handle, else writes .spvasm)",
    )
    parser.add_argument(
        "--val",
        action="store_true",
        help="Validate selected shader(s) with spirv-val",
    )
    parser.add_argument(
        "--gfxrecon-extract",
        type=Path,
        default=None,
        help="Explicit path to gfxrecon-extract binary",
    )
    parser.add_argument(
        "--gfxrecon-prefix",
        type=Path,
        default=None,
        help="Explicit GFXReconstruct install prefix",
    )
    args = parser.parse_args(argv)

    trace_path = args.trace.resolve()
    if not trace_path.is_file():
        print(f"ERROR: trace not found: {trace_path}", file=sys.stderr)
        return 2

    if not args.list and not args.all and not args.handle:
        args.list = True

    extract_bin: Optional[Path]
    if args.gfxrecon_extract:
        extract_bin = args.gfxrecon_extract
    else:
        extract_bin = find_gfxrecon_tool("gfxrecon-extract", prefix=args.gfxrecon_prefix)

    if not extract_bin or not extract_bin.is_file():
        print(
            "ERROR: gfxrecon-extract not found. Run `python3 tools/setup_prebuilts.py --only gfxreconstruct` "
            "or pass --gfxrecon-extract /path/to/gfxrecon-extract.",
            file=sys.stderr,
        )
        return 2

    wanted_handles = _parse_handle_list(args.handle)
    out_dir = args.out_dir or Path(f"{trace_path}.spirv")

    with tempfile.TemporaryDirectory(prefix="gfxrecon-spv-") as tmp:
        tmp_dir = Path(tmp) / "shaders"
        res = _run_tool([str(extract_bin), "--dir", str(tmp_dir), str(trace_path)])
        if res.returncode != 0:
            sys.stderr.write(res.stdout)
            sys.stderr.write(res.stderr)
            print(
                f"ERROR: gfxrecon-extract failed with exit code {res.returncode}",
                file=sys.stderr,
            )
            return res.returncode or 1

        if not tmp_dir.is_dir():
            print("No shader modules extracted.", file=sys.stderr)
            return 0

        all_shaders = _find_extracted_shaders(tmp_dir)
        if not all_shaders:
            print("No shader modules found in trace.", file=sys.stderr)
            return 0

        if args.all:
            selected: List[Tuple[int, Path]] = list(all_shaders.items())
        elif wanted_handles:
            selected = []
            missing: List[int] = []
            for h in wanted_handles:
                p = all_shaders.get(h)
                if p is None:
                    missing.append(h)
                else:
                    selected.append((h, p))
            if missing:
                print(
                    f"ERROR: handle ID(s) not found in trace: {', '.join(str(m) for m in missing)}",
                    file=sys.stderr,
                )
                return 1
        else:
            selected = list(all_shaders.items())

        if args.list and not args.all and not wanted_handles:
            print(f"{'HANDLE':>8}  {'BYTES':>8}  {'WORDS':>7}  {'SPV':>5}  {'BOUND':>6}  SHA256")
            for h, src in selected:
                data = src.read_bytes()
                hdr = _parse_spirv_header(data)
                sha = hashlib.sha256(data).hexdigest()[:12]
                if hdr:
                    print(
                        f"{h:>8}  {len(data):>8}  {hdr['words']:>7}  {hdr['version']:>5}  {hdr['bound']:>6}  {sha}"
                    )
                else:
                    print(f"{h:>8}  {len(data):>8}  {'?':>7}  {'?':>5}  {'?':>6}  {sha}")
            print(f"\nTotal: {len(selected)} shader module(s)")
            return 0

        out_dir.mkdir(parents=True, exist_ok=True)
        spirv_dis = shutil.which("spirv-dis") if args.disasm else None
        spirv_val = shutil.which("spirv-val") if args.val else None
        if args.disasm and not spirv_dis:
            print("ERROR: --disasm requested but spirv-dis not found in PATH", file=sys.stderr)
            return 2
        if args.val and not spirv_val:
            print("ERROR: --val requested but spirv-val not found in PATH", file=sys.stderr)
            return 2

        exit_code = 0
        for h, src in selected:
            dst = out_dir / f"sh{h}.spv"
            data = src.read_bytes()
            dst.write_bytes(data)
            hdr = _parse_spirv_header(data)
            sha = hashlib.sha256(data).hexdigest()[:12]
            ver = hdr["version"] if hdr else "?"
            print(f"sh{h}.spv  ({len(data)} bytes, SPIR-V {ver}, sha256={sha}) -> {dst}")

            if spirv_val:
                vres = _run_tool([spirv_val, str(dst)])
                if vres.returncode != 0:
                    exit_code = 1
                    sys.stderr.write(f"  [spirv-val FAIL sh{h}]\n{vres.stderr}")

            if spirv_dis:
                dres = _run_tool([spirv_dis, str(dst)])
                if dres.returncode != 0:
                    exit_code = 1
                    sys.stderr.write(f"  [spirv-dis FAIL sh{h}]\n{dres.stderr}")
                elif len(selected) == 1:
                    sys.stdout.write(dres.stdout)
                else:
                    asm_path = out_dir / f"sh{h}.spvasm"
                    asm_path.write_text(dres.stdout, encoding="utf-8")
                    print(f"  disasm -> {asm_path}")

        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
