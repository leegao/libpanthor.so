#!/usr/bin/env python3
"""
Multi-source Valhall corpus harvester (Milestone F2.2).

Combines:
  1. Legacy NVHC v1 fixtures (e.g. src/nterp/tests/fixtures/valhall_corpus_v10_v12.bin)
  2. Live CSF shader taps captured via PANTHOR_FUZZ_TAP_DIR (PanVK and/or Arm DDK r54p3)
  3. Optional offline SPIR-V directories compiled via panfrost_vk_compile
  4. Optional 639-spec gap filling (--fill-specs)

Outputs a single SHA-256-deduplicated NVHC v2 corpus (.nvh2).
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def run_cmd(cmd, env=None):
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(f"Command failed ({res.returncode}): {' '.join(cmd)}\n")
        if res.stdout:
            sys.stderr.write(res.stdout + "\n")
        if res.stderr:
            sys.stderr.write(res.stderr + "\n")
        sys.exit(res.returncode)
    return res.stdout.strip()


def compile_spv_dir_with_panfrost(spv_dir: Path, panfrost_cli: Path, out_tap: Path) -> int:
    """Compiles *.spv files in spv_dir using panfrost_vk_compile into raw .bin files."""
    if not panfrost_cli.is_file() or not spv_dir.is_dir():
        return 0
    out_tap.mkdir(parents=True, exist_ok=True)
    compiled = 0
    for spv in sorted(spv_dir.glob("*.spv")):
        out_bin = out_tap / (spv.stem + ".bin")
        res = subprocess.run(
            [str(panfrost_cli), "--stage", "compute", "--gpu-id", "0xb802", str(spv), "-o", str(out_bin)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and out_bin.is_file() and out_bin.stat().st_size >= 8:
            meta = out_tap / (spv.stem + ".meta")
            meta.write_text(f"stage=compute\ngpu_arch=11\ncode_bytes={out_bin.stat().st_size}\nfau_count=0\n")
            compiled += 1
    return compiled


def main() -> int:
    parser = argparse.ArgumentParser(description="Harvest multi-source Valhall shaders into NVHC v2")
    parser.add_argument("--fuzzer", default="build/tools/fuzzer/panthor_fuzzer",
                        help="Path to panthor_fuzzer binary")
    parser.add_argument("--v1-corpus", default="src/nterp/tests/fixtures/valhall_corpus_v10_v12.bin",
                        help="Optional legacy NVHC v1 corpus to import first")
    parser.add_argument("--tap-dir", action="append", default=[],
                        help="Tapped shader dir as compiler:path (e.g. panvk:/path or ddk:/path)")
    parser.add_argument("--spv-dir", default="",
                        help="Optional directory of .spv compute shaders to compile via panfrost_vk_compile")
    parser.add_argument("--panfrost-cli", default="third_party/prebuilts/vulkan_panfrost/panfrost_vk_compile",
                        help="Path to panfrost_vk_compile")
    parser.add_argument("--fill-specs", action="store_true",
                        help="Synthesize minimal legal probes for any 0-hit spec IDs (achieves 639/639)")
    parser.add_argument("--out", required=True, help="Output NVHC v2 path (.nvh2)")
    args = parser.parse_args()

    fuzzer = Path(args.fuzzer)
    if not fuzzer.is_file():
        sys.stderr.write(f"panthor_fuzzer not found at {fuzzer}; build it first.\n")
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    current = None

    if args.v1_corpus and Path(args.v1_corpus).is_file():
        msg = run_cmd([str(fuzzer), "--mode=convert-v1",
                       f"--corpus={args.v1_corpus}", f"--out={out_path}"])
        print(msg)
        current = out_path

    for spec in args.tap_dir:
        if ":" in spec:
            compiler, dpath = spec.split(":", 1)
        else:
            compiler, dpath = "panvk", spec
        if not Path(dpath).is_dir():
            continue
        cmd = [str(fuzzer), "--mode=ingest-tap",
               f"--tap-dir={dpath}", f"--compiler={compiler}", f"--out={out_path}"]
        if current is not None:
            cmd.append(f"--corpus={current}")
        print(run_cmd(cmd))
        current = out_path

    if args.spv_dir and Path(args.spv_dir).is_dir():
        with tempfile.TemporaryDirectory(prefix="spv_harvest_") as td:
            n = compile_spv_dir_with_panfrost(Path(args.spv_dir), Path(args.panfrost_cli), Path(td))
            if n > 0:
                cmd = [str(fuzzer), "--mode=ingest-tap",
                       f"--tap-dir={td}", "--compiler=panvk", f"--out={out_path}"]
                if current is not None:
                    cmd.append(f"--corpus={current}")
                print(run_cmd(cmd))
                current = out_path

    if args.fill_specs:
        cmd = [str(fuzzer), "--mode=fill-specs", f"--out={out_path}"]
        if current is not None:
            cmd.append(f"--corpus={current}")
        print(run_cmd(cmd))
        current = out_path

    if current is None:
        sys.stderr.write("No input sources provided.\n")
        return 2

    print(run_cmd([str(fuzzer), "--mode=corpus-info", f"--corpus={out_path}"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
