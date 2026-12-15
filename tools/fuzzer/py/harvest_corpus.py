#!/usr/bin/env python3
"""
Multi-source Valhall & SPIR-V corpus harvester (Milestone F2.2).

Combines:
  1. Legacy NVHC v1 fixtures (e.g. src/nterp/tests/fixtures/valhall_corpus_v10_v12.bin)
  2. Live CSF shader taps captured via PANTHOR_FUZZ_TAP_DIR (PanVK and/or Arm DDK r54p3)
  3. Offline SPIR-V directories (e.g. oracles/corpus_synth_probes/, bcn_bc7.spv)
     compiled via third_party/prebuilts/vulkan_panfrost/panfrost_vk_compile
     across configurable Valhall architectures (default: v10, v11, v12, v14)
  4. Validated SPIR-V donor pool collection (--collect-spv-dir -> --donor-dir + donors.txt)
  5. Optional 639-spec gap filling (--fill-specs)

Outputs a single SHA-256-deduplicated NVHC v2 corpus (.nvh2) and an optional
validated spirv-fuzz donor directory.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Set


def run_cmd(cmd: List[str], env=None) -> str:
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(f"Command failed ({res.returncode}): {' '.join(cmd)}\n")
        if res.stdout:
            sys.stderr.write(res.stdout + "\n")
        if res.stderr:
            sys.stderr.write(res.stderr + "\n")
        sys.exit(res.returncode)
    return res.stdout.strip()


def compile_spv_paths_with_panfrost(
    spv_paths: List[Path],
    panfrost_cli: Path,
    archs: List[int],
    out_tap: Path,
) -> int:
    """Compiles .spv files via panfrost_vk_compile across target Valhall archs."""
    if not panfrost_cli.is_file() or not spv_paths:
        return 0
    out_tap.mkdir(parents=True, exist_ok=True)
    compiled = 0
    for spv in spv_paths:
        for arch in archs:
            stem = f"{spv.stem}_v{arch}"
            out_bin = out_tap / (stem + ".bin")
            res = subprocess.run(
                [str(panfrost_cli), "--arch", str(arch), str(spv), str(out_bin)],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and out_bin.is_file() and out_bin.stat().st_size >= 8:
                meta = out_tap / (stem + ".meta")
                meta.write_text(
                    f"stage=compute\ngpu_arch={arch}\ncode_bytes={out_bin.stat().st_size}\nfau_count=0\n",
                    encoding="utf-8",
                )
                compiled += 1
    return compiled



def compile_spv_paths_with_ddk(
    spv_paths: List[Path],
    compute_harness: Path,
    ddk_icd_json: Path,
    out_tap: Path,
) -> int:
    """Compiles compute .spv shaders offline via spv_compute_harness --compile-only
    under the Arm DDK r54p3 ICD with PANTHOR_FUZZ_TAP_DIR set."""
    if not compute_harness.is_file() or not ddk_icd_json.is_file() or not spv_paths:
        return 0
    out_tap.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["VK_ICD_FILENAMES"] = str(ddk_icd_json.resolve())
    env["PANTHOR_FUZZ_TAP_DIR"] = str(out_tap.resolve())
    env["PANTHOR_BACKING"] = "memfd"
    before = len(list(out_tap.glob("*.bin")))
    for spv in spv_paths:
        subprocess.run(
            [str(compute_harness), f"--spv={spv}", "--compile-only"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
    after = len(list(out_tap.glob("*.bin")))
    return max(0, after - before)


def collect_valid_spv_donors(
    spv_dirs: List[Path],
    extra_spv_files: List[Path],
    donor_dir: Path,
    spirv_val: Path,
) -> int:
    """Deduplicates (SHA-256) and validates .spv modules with spirv-val into donor_dir."""
    donor_dir.mkdir(parents=True, exist_ok=True)
    seen: Set[str] = set()
    # Preserve any already-validated donors in donor_dir.
    for existing in sorted(donor_dir.glob("*.spv")):
        data = existing.read_bytes()
        seen.add(hashlib.sha256(data).hexdigest())

    candidates: List[Path] = []
    for d in spv_dirs:
        if d.is_dir():
            candidates.extend(sorted(d.rglob("*.spv")))
    for f in extra_spv_files:
        if f.is_file():
            candidates.append(f)

    added = 0
    for spv in candidates:
        try:
            data = spv.read_bytes()
        except OSError:
            continue
        if len(data) < 20 or (len(data) % 4) != 0:
            continue
        if data[:4] != b"\x03\x02\x23\x07":
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            continue
        r = subprocess.run(
            [str(spirv_val), str(spv)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            continue
        dst = donor_dir / f"donor_{digest[:16]}.spv"
        dst.write_bytes(data)
        seen.add(digest)
        added += 1

    all_donors = sorted(donor_dir.glob("*.spv"))
    (donor_dir / "donors.txt").write_text(
        "\n".join(str(p.resolve()) for p in all_donors) + ("\n" if all_donors else ""),
        encoding="utf-8",
    )
    print(f"SPIR-V donors in {donor_dir}: total={len(all_donors)} (newly_added={added})")
    return len(all_donors)



def import_external_spv_archive(
    import_dirs: List[Path],
    donor_dir: Path | None,
    spirv_as: Path,
    spirv_val: Path,
    summary_path: Path | None,
) -> List[Path]:
    """Recursively imports .spv and .spvasm files from external archives
    (GraphicsFuzz/Amber, DXVK/VKD3D-Proton, WGSL/Tint, or generated suites),
    validates with spirv-val, tags spirv-fuzz donor eligibility, and returns
    the validated .spv paths ready for offline Valhall compilation."""
    seen: Set[str] = set()
    validated: List[Path] = []
    donor_eligible = 0
    invalid = 0
    assembled = 0

    if donor_dir is not None:
        donor_dir.mkdir(parents=True, exist_ok=True)
        for existing in sorted(donor_dir.glob("*.spv")):
            seen.add(hashlib.sha256(existing.read_bytes()).hexdigest())

    tmp_asm_dir = Path(tempfile.mkdtemp(prefix="spv_import_asm_"))
    candidates: List[Path] = []
    for d in import_dirs:
        if not d.is_dir():
            continue
        candidates.extend(sorted(d.rglob("*.spv")))
        for asm in sorted(d.rglob("*.spvasm")):
            dst = tmp_asm_dir / (hashlib.sha256(str(asm).encode()).hexdigest()[:16] + ".spv")
            r = subprocess.run([str(spirv_as), "--target-env", "vulkan1.1", str(asm), "-o", str(dst)],
                               capture_output=True, text=True)
            if r.returncode == 0 and dst.is_file():
                candidates.append(dst)
                assembled += 1

    for spv in candidates:
        try:
            data = spv.read_bytes()
        except OSError:
            continue
        if len(data) < 20 or (len(data) % 4) != 0 or data[:4] != b"\x03\x02\x23\x07":
            invalid += 1
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            continue
        rv = subprocess.run([str(spirv_val), str(spv)], capture_output=True, text=True)
        if rv.returncode != 0:
            invalid += 1
            continue
        seen.add(digest)
        validated.append(spv)
        # Check spirv-fuzz donor eligibility (Vulkan 1.1 / SPIR-V 1.3 valid).
        rv11 = subprocess.run([str(spirv_val), "--target-env", "vulkan1.1", str(spv)],
                              capture_output=True, text=True)
        if rv11.returncode == 0:
            donor_eligible += 1
            if donor_dir is not None:
                (donor_dir / f"donor_{digest[:16]}.spv").write_bytes(data)

    if donor_dir is not None:
        all_donors = sorted(donor_dir.glob("*.spv"))
        (donor_dir / "donors.txt").write_text(
            "\n".join(str(p.resolve()) for p in all_donors) + ("\n" if all_donors else ""),
            encoding="utf-8",
        )

    summary = {
        "imported_dirs": [str(d) for d in import_dirs],
        "assembled_spvasm": assembled,
        "validated_unique": len(validated),
        "donor_eligible": donor_eligible,
        "rejected_invalid": invalid,
    }
    print(f"External SPIR-V import: validated={len(validated)} donor_eligible={donor_eligible} "
          f"assembled_spvasm={assembled} invalid={invalid}")
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return validated


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Harvest multi-source Valhall shaders into NVHC v2")
    parser.add_argument("--fuzzer", default="build/tools/fuzzer/panthor_fuzzer",
                        help="Path to panthor_fuzzer binary")
    parser.add_argument("--v1-corpus", default="src/nterp/tests/fixtures/valhall_corpus_v10_v12.bin",
                        help="Optional legacy NVHC v1 corpus to import first")
    parser.add_argument("--tap-dir", action="append", default=[],
                        help="Tapped shader dir as compiler:path (e.g. panvk:/path or ddk:/path)")
    parser.add_argument("--spv-dir", action="append", default=[],
                        help="Directory of .spv shaders to compile via panfrost_vk_compile (repeatable)")
    parser.add_argument("--spv-file", action="append", default=[],
                        help="Individual .spv file to compile via panfrost_vk_compile (repeatable)")
    parser.add_argument("--archs", default="11",
                        help="Comma-separated Valhall archs for panfrost_vk_compile (e.g. 10,11,12,14)")
    parser.add_argument("--panfrost-cli", default="third_party/prebuilts/vulkan_panfrost/panfrost_vk_compile",
                        help="Path to panfrost_vk_compile")
    parser.add_argument("--ddk-compile", action="store_true",
                        help="Also compile .spv inputs offline via Arm DDK r54p3 (spv_compute_harness --compile-only)")
    parser.add_argument("--ddk-icd", default="build/src/panthor_ddk_icd.json",
                        help="Path to Arm DDK r54p3 ICD manifest for --ddk-compile")
    parser.add_argument("--collect-spv-dir", action="append", default=[],
                        help="Directory of raw .spv files to validate into --donor-dir (repeatable)")
    parser.add_argument("--import-spv-dir", action="append", default=[],
                        help="External SPIR-V archive dir (.spv/.spvasm) to validate, tag donors, and compile (repeatable)")
    parser.add_argument("--import-summary", default="",
                        help="Optional JSON summary output path for --import-spv-dir")
    parser.add_argument("--donor-dir", default="",
                        help="Output directory for validated spirv-fuzz donors + donors.txt")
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

    spv_to_compile: List[Path] = []
    if args.import_spv_dir:
        spirv_as = repo_root / "third_party/prebuilts/spirv-tools/bin/spirv-as"
        spirv_val = repo_root / "third_party/prebuilts/spirv-tools/bin/spirv-val"
        imported = import_external_spv_archive(
            [Path(d) for d in args.import_spv_dir],
            Path(args.donor_dir) if args.donor_dir else None,
            spirv_as,
            spirv_val,
            Path(args.import_summary) if args.import_summary else None,
        )
        spv_to_compile.extend(imported)
    for d in args.spv_dir:
        dp = Path(d)
        if dp.is_dir():
            spv_to_compile.extend(sorted(dp.glob("*.spv")))
    for f in args.spv_file:
        fp = Path(f)
        if fp.is_file():
            spv_to_compile.append(fp)

    if spv_to_compile:
        archs = [int(x.strip()) for x in args.archs.split(",") if x.strip()]
        with tempfile.TemporaryDirectory(prefix="spv_harvest_") as td:
            n = compile_spv_paths_with_panfrost(
                spv_to_compile, Path(args.panfrost_cli), archs, Path(td)
            )
            print(f"panfrost_vk_compile produced {n} Valhall binaries across archs={archs}")
            if n > 0:
                cmd = [str(fuzzer), "--mode=ingest-tap",
                       f"--tap-dir={td}", "--compiler=panvk", f"--out={out_path}"]
                if current is not None:
                    cmd.append(f"--corpus={current}")
                print(run_cmd(cmd))
                current = out_path
        if args.ddk_compile:
            compute_harness = fuzzer.parent / "spv_compute_harness"
            with tempfile.TemporaryDirectory(prefix="ddk_harvest_") as ddk_td:
                nd = compile_spv_paths_with_ddk(
                    spv_to_compile, compute_harness, Path(args.ddk_icd), Path(ddk_td)
                )
                print(f"DDK r54p3 offline compile tapped {nd} Valhall binaries")
                if nd > 0:
                    cmd = [str(fuzzer), "--mode=ingest-tap",
                           f"--tap-dir={ddk_td}", "--compiler=ddk", f"--out={out_path}"]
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

    if args.donor_dir:
        spirv_val = repo_root / "third_party/prebuilts/spirv-tools/bin/spirv-val"
        if not spirv_val.is_file():
            found = shutil.which("spirv-val")
            spirv_val = Path(found) if found else spirv_val
        collect_dirs = [Path(d) for d in args.collect_spv_dir] + [Path(d) for d in args.spv_dir]
        extra_files = [Path(f) for f in args.spv_file]
        collect_valid_spv_donors(collect_dirs, extra_files, Path(args.donor_dir), spirv_val)

    if current is None:
        sys.stderr.write("No input sources provided.\n")
        return 2

    print(run_cmd([str(fuzzer), "--mode=corpus-info", f"--corpus={out_path}"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
