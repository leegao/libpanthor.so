#!/usr/bin/env python3
"""Run and harvest live Valhall shaders from the 15 sweep-200 sample harnesses.

Executes the 15 randomly sampled VK-CTS sweep-200 shaders (5 compute, 5 vertex,
5 fragment) listed in tools/fuzzer/samples/manifest.json across Direct Host
Vulkan (Lavapipe), PanVK + libpanthor_emu.so, and Arm DDK r54p3 +
libmali_kbase_emu.so, optionally tapping live compiled Valhall shaders via
PANTHOR_FUZZ_TAP_DIR and ingesting them into an NVHC v2 corpus.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parents[3]


def assemble_spvasm(spv_as: Path, src: Path, dst: Path) -> None:
    cmd = [str(spv_as), "--target-env", "vulkan1.1", str(src), "-o", str(dst)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"spirv-as failed on {src.name}: {res.stderr.strip()}")


def build_icd_env(repo: Path, build_dir: Path, icd: str, tap_dir: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env.pop("PANTHOR_FUZZ_TAP_DIR", None)
    if icd == "direct":
        for cand in (
            "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
            "/usr/share/vulkan/icd.d/lvp_icd.json",
        ):
            if os.path.exists(cand):
                env["VK_ICD_FILENAMES"] = cand
                break
        return env

    if icd == "panvk":
        env["VK_ICD_FILENAMES"] = str(
            repo / "third_party/prebuilts/vulkan_panfrost/headless/panfrost_devenv_icd.x86_64.json"
        )
        env["PAN_I_WANT_A_BROKEN_VULKAN_DRIVER"] = "1"
        env["PANTHOR_EMU_FW_DIR"] = str(repo / "firmware")
        env["PANTHOR_EXEC_BACKEND"] = "valhall2spirv"
        env["LD_PRELOAD"] = str(build_dir / "libpanthor_emu.so")
        if tap_dir is not None:
            env["PANTHOR_FUZZ_TAP_DIR"] = str(tap_dir / "panvk")
        return env

    if icd == "ddk":
        ddk_dir = repo / "third_party/prebuilts/ddk_r54p3_vulkan_icd"
        kbase_dir = build_dir / "mali_kbase_ko"
        env["VK_ICD_FILENAMES"] = str(ddk_dir / "mali_google_r54p3_icd_kbase_direct.x86_64.json")
        env["MALI_VULKAN_ICD_AUTO_BOOTSTRAP"] = "1"
        env["MALI_VULKAN_ICD_DDK_SO"] = str(ddk_dir / "libGLES_mali.so")
        env["PANTHOR_EXEC_BACKEND"] = "valhall2spirv"
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{ddk_dir}:{kbase_dir}" + (f":{prev_ld}" if prev_ld else "")
        env["LD_PRELOAD"] = str(kbase_dir / "libmali_kbase_emu.so")
        if tap_dir is not None:
            env["PANTHOR_FUZZ_TAP_DIR"] = str(tap_dir / "ddk_r54p3")
        return env

    raise ValueError(f"Unknown ICD: {icd}")


def run_one_icd(
    sample: dict,
    spv_files: dict[str, Path],
    build_dir: Path,
    repo: Path,
    icd: str,
    out_bin: Path,
    tap_dir: Path | None,
    timeout_sec: int,
) -> tuple[bool, str]:
    env = build_icd_env(repo, build_dir, icd, tap_dir)
    if tap_dir is not None and icd != "direct":
        os.makedirs(env["PANTHOR_FUZZ_TAP_DIR"], exist_ok=True)

    stage = sample["stage"]
    if stage == "compute":
        harness = build_dir / "tools/fuzzer/spv_compute_harness"
        cmd = [str(harness), f"--spv={spv_files[sample['file']]}", f"--out-bin={out_bin}", "--buf-bytes=4096"]
    elif stage == "vertex":
        harness = build_dir / "tools/fuzzer/spv_graphics_harness"
        cmd = [
            str(harness),
            f"--vs={spv_files[sample['file']]}",
            f"--fs={spv_files[sample['companion_fs']]}",
            f"--out-bin={out_bin}",
        ]
        if sample.get("vertex_attrs"):
            cmd.append("--vertex-attrs")
    else:
        harness = build_dir / "tools/fuzzer/spv_graphics_harness"
        cmd = [
            str(harness),
            f"--vs={spv_files[sample['companion_vs']]}",
            f"--fs={spv_files[sample['file']]}",
            f"--out-bin={out_bin}",
        ]

    try:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    if res.returncode != 0:
        err = (res.stderr or res.stdout).strip().splitlines()
        return False, f"EXIT({res.returncode}): {err[-1] if err else 'failed'}"
    if not out_bin.exists() or out_bin.stat().st_size == 0:
        return False, "EMPTY_OUTPUT"
    return True, "OK"


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the 15 sweep-200 sample harnesses.")
    ap.add_argument("--build-dir", default=None, help="Path to CMake build dir (default: <repo>/build)")
    ap.add_argument("--sample", default=None, help="Run a single sample ID (e.g. compute_01)")
    ap.add_argument("--icd", choices=["panvk", "ddk", "both"], default="both")
    ap.add_argument("--tap-dir", default=None, help="Directory to save live tapped Valhall shaders")
    ap.add_argument("--out-nvh2", default=None, help="Optional NVHC v2 corpus path to ingest tapped shaders")
    ap.add_argument("--base-corpus", default=None, help="Optional existing NVHC v2 corpus to merge into")
    ap.add_argument("--timeout", type=int, default=15, help="Per-invocation timeout seconds")
    args = ap.parse_args()

    repo = repo_root_from_script()
    build_dir = Path(args.build_dir).resolve() if args.build_dir else (repo / "build")
    samples_dir = Path(__file__).resolve().parent
    manifest = json.loads((samples_dir / "manifest.json").read_text())
    spv_as = repo / "third_party/prebuilts/spirv-tools/bin/spirv-as"

    samples = manifest["samples"]
    if args.sample:
        samples = [s for s in samples if s["id"] == args.sample]
        if not samples:
            print(f"Sample not found: {args.sample}", file=sys.stderr)
            return 2

    icds = ["panvk", "ddk"] if args.icd == "both" else [args.icd]
    tap_dir = Path(args.tap_dir).resolve() if args.tap_dir else None

    tmpdir = Path(tempfile.mkdtemp(prefix="panthor_samples_"))
    try:
        needed_asm = set()
        for s in samples:
            needed_asm.add(s["file"])
            if "companion_vs" in s:
                needed_asm.add(s["companion_vs"])
            if "companion_fs" in s:
                needed_asm.add(s["companion_fs"])

        spv_files: dict[str, Path] = {}
        for name in sorted(needed_asm):
            dst = tmpdir / (Path(name).stem + ".spv")
            assemble_spvasm(spv_as, samples_dir / name, dst)
            spv_files[name] = dst

        total_checks = 0
        passed_checks = 0
        for s in samples:
            sid = s["id"]
            ref_bin = tmpdir / f"{sid}_direct.bin"
            ok_ref, msg_ref = run_one_icd(s, spv_files, build_dir, repo, "direct", ref_bin, None, args.timeout)
            if not ok_ref:
                print(f"[FAIL] {sid:12s} ({s['stage']:8s}) direct={msg_ref}")
                total_checks += len(icds)
                continue
            ref_bytes = ref_bin.read_bytes()

            for icd in icds:
                total_checks += 1
                guest_bin = tmpdir / f"{sid}_{icd}.bin"
                ok_g, msg_g = run_one_icd(s, spv_files, build_dir, repo, icd, guest_bin, tap_dir, args.timeout)
                if not ok_g:
                    print(f"[FAIL] {sid:12s} ({s['stage']:8s}) icd={icd:5s} err={msg_g}")
                    continue
                g_bytes = guest_bin.read_bytes()
                if g_bytes == ref_bytes:
                    passed_checks += 1
                    print(f"[PASS] {sid:12s} ({s['stage']:8s}) icd={icd:5s} MATCH ({len(g_bytes)} bytes)")
                else:
                    # Graphics rasterization can differ by <= 1 LSB on edge/interpolation rounding
                    if s["stage"] in ("vertex", "fragment") and len(g_bytes) == len(ref_bytes):
                        max_diff = max(abs(a - b) for a, b in zip(g_bytes, ref_bytes))
                        if max_diff <= 1:
                            passed_checks += 1
                            print(
                                f"[PASS] {sid:12s} ({s['stage']:8s}) icd={icd:5s} "
                                f"MATCH_1LSB ({len(g_bytes)} bytes, max_diff={max_diff})"
                            )
                            continue
                    print(
                        f"[DIFF] {sid:12s} ({s['stage']:8s}) icd={icd:5s} "
                        f"MISMATCH (ref={len(ref_bytes)}B, guest={len(g_bytes)}B)"
                    )

        print(f"\nSummary: {passed_checks}/{total_checks} sample checks passed across {len(samples)} samples.")

        if tap_dir is not None and args.out_nvh2:
            fuzzer = build_dir / "tools/fuzzer/panthor_fuzzer"
            cur_corpus = args.base_corpus
            for icd_key, sub in (("panvk", "panvk"), ("ddk", "ddk_r54p3")):
                sub_dir = tap_dir / sub
                if sub_dir.exists() and any(sub_dir.iterdir()):
                    cmd = [
                        str(fuzzer),
                        "--mode=ingest-tap",
                        f"--tap-dir={sub_dir}",
                        f"--compiler={icd_key}",
                        f"--out={args.out_nvh2}",
                    ]
                    if cur_corpus and os.path.exists(cur_corpus):
                        cmd.append(f"--corpus={cur_corpus}")
                    subprocess.run(cmd, check=True)
                    cur_corpus = args.out_nvh2

        return 0 if passed_checks == total_checks else 1
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
