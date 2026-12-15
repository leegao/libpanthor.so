#!/usr/bin/env python3
"""
Batch VK-CTS shader harvester for Milestone F2.1 / F2.2.

Runs curated shader-dense dEQP-VK wildcard groups in fast single-process batches
under BOTH PanVK (libpanthor_emu.so) and Arm DDK r54p3 (libmali_kbase_emu.so)
with:
  - PANTHOR_FUZZ_TAP_DIR=<out>/<icd>        (live Valhall binary CSF tap)
  - VK_LAYER_PANTHOR_spv_tap                (live guest SPIR-V vkCreateShaderModule tap)

Each wildcard group runs in its own process group with a hard wall-clock
timeout and SIGKILL cleanup so slow/stalled tests never block harvesting.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List


SHADER_SUITES: List[str] = [
    # Compute & SPIR-V assembly instructions
    "dEQP-VK.spirv_assembly.instruction.compute.opcopyobject.*",
    "dEQP-VK.spirv_assembly.instruction.compute.opquantize.*",
    "dEQP-VK.spirv_assembly.instruction.compute.float_controls.fp32.input_args.*",
    "dEQP-VK.spirv_assembly.instruction.compute.signed_op.*",
    "dEQP-VK.spirv_assembly.instruction.compute.opphi.*",
    "dEQP-VK.spirv_assembly.instruction.compute.opundef.*",
    "dEQP-VK.spirv_assembly.instruction.compute.opbranchconditional.*",
    "dEQP-VK.spirv_assembly.instruction.compute.opswitch.*",
    "dEQP-VK.spirv_assembly.instruction.compute.opconstantcomposite.*",
    "dEQP-VK.spirv_assembly.instruction.compute.opspecconstantop.*",
    # GLSL operators, builtins, and control flow
    "dEQP-VK.glsl.operator.binary_operator.add.*",
    "dEQP-VK.glsl.operator.binary_operator.sub.*",
    "dEQP-VK.glsl.operator.binary_operator.mul.*",
    "dEQP-VK.glsl.operator.binary_operator.div.*",
    "dEQP-VK.glsl.operator.binary_operator.mod.*",
    "dEQP-VK.glsl.operator.binary_operator.bitwise_and.*",
    "dEQP-VK.glsl.operator.binary_operator.bitwise_or.*",
    "dEQP-VK.glsl.operator.binary_operator.bitwise_xor.*",
    "dEQP-VK.glsl.operator.binary_operator.left_shift.*",
    "dEQP-VK.glsl.operator.binary_operator.right_shift.*",
    "dEQP-VK.glsl.builtin.function.common.abs.*",
    "dEQP-VK.glsl.builtin.function.common.min.*",
    "dEQP-VK.glsl.builtin.function.common.max.*",
    "dEQP-VK.glsl.builtin.function.common.clamp.*",
    "dEQP-VK.glsl.builtin.function.common.mix.*",
    "dEQP-VK.glsl.builtin.function.integer.bitcount.*",
    "dEQP-VK.glsl.builtin.function.integer.findlsb.*",
    "dEQP-VK.glsl.builtin.function.integer.findmsb.*",
    "dEQP-VK.glsl.builtin.function.exponential.pow.*",
    "dEQP-VK.glsl.builtin.function.trigonometric.sin.*",
    # SSBO / UBO / Subgroups / Compute / Draw
    "dEQP-VK.ssbo.layout.single_basic_type.std430.*",
    "dEQP-VK.ubo.single_basic_type.std140.float.*",
    "dEQP-VK.ubo.single_basic_type.std140.int.*",
    "dEQP-VK.compute.pipeline.basic.*",
    "dEQP-VK.subgroups.basic.compute.*",
    "dEQP-VK.subgroups.ballot.compute.*",
    "dEQP-VK.draw.renderpass.simple_draw.*",
]


def build_tap_env(icd: str, repo_root: Path, build_dir: Path, prebuilts_dir: Path, tap_dir: Path) -> Dict[str, str]:
    env = os.environ.copy()
    env["MALI_EMU_LOG_LEVEL"] = "error"
    env["PANTHOR_FUZZ_TAP_DIR"] = str(tap_dir)
    env["VK_LAYER_PATH"] = str(build_dir / "tools/fuzzer")
    env["VK_INSTANCE_LAYERS"] = "VK_LAYER_PANTHOR_spv_tap"
    if icd == "panvk":
        env["VK_ICD_FILENAMES"] = str(
            prebuilts_dir / "vulkan_panfrost/headless/panfrost_devenv_icd.x86_64.json"
        )
        env["PAN_I_WANT_A_BROKEN_VULKAN_DRIVER"] = "1"
        env["PANTHOR_EMU_FW_DIR"] = str(repo_root / "firmware")
        env["LD_PRELOAD"] = str(build_dir / "libpanthor_emu.so")
        env.pop("MALI_VULKAN_ICD_AUTO_BOOTSTRAP", None)
        env.pop("MALI_VULKAN_ICD_DDK_SO", None)
    elif icd == "ddk_r54p3":
        ddk_dir = prebuilts_dir / "ddk_r54p3_vulkan_icd"
        env["VK_ICD_FILENAMES"] = str(ddk_dir / "mali_google_r54p3_icd_kbase_direct.x86_64.json")
        env["MALI_VULKAN_ICD_AUTO_BOOTSTRAP"] = "1"
        env["MALI_VULKAN_ICD_DDK_SO"] = str(ddk_dir / "libGLES_mali.so")
        ld_lib = f"{ddk_dir}:{build_dir / 'mali_kbase_ko'}"
        if env.get("LD_LIBRARY_PATH"):
            ld_lib = f"{ld_lib}:{env['LD_LIBRARY_PATH']}"
        env["LD_LIBRARY_PATH"] = ld_lib
        env["LD_PRELOAD"] = str(build_dir / "mali_kbase_ko/libmali_kbase_emu.so")
    else:
        raise ValueError(f"Unknown ICD: {icd}")
    return env


def run_suite(deqp_bin: Path, pattern: str, env: Dict[str, str], timeout_s: float) -> str:
    cmd = [str(deqp_bin), f"--deqp-case={pattern}", "--deqp-log-filename=/dev/null"]
    proc = subprocess.Popen(
        cmd,
        cwd=str(deqp_bin.parent),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        proc.wait(timeout=timeout_s)
        return f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return "TIMEOUT"


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Batch-harvest VK-CTS shaders & SPIR-V donors")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output tap root directory")
    parser.add_argument("--icd", choices=["panvk", "ddk_r54p3", "both"], default="both")
    parser.add_argument("--timeout", type=float, default=12.0, help="Per-suite timeout in seconds")
    parser.add_argument("--max-suites", type=int, default=0, help="Optional cap on number of suites")
    args = parser.parse_args()

    build_dir = (repo_root / "build").resolve()
    prebuilts_dir = (repo_root / "third_party/prebuilts").resolve()
    deqp_bin = (prebuilts_dir / "vkcts/external/vulkancts/modules/vulkan/deqp-vk").resolve()
    if not deqp_bin.is_file():
        sys.stderr.write(f"deqp-vk not found at {deqp_bin}\n")
        return 2

    icds = ["panvk", "ddk_r54p3"] if args.icd == "both" else [args.icd]
    suites = SHADER_SUITES[: args.max_suites] if args.max_suites > 0 else SHADER_SUITES

    t0 = time.monotonic()
    for icd in icds:
        tap_dir = (args.out_dir / icd).resolve()
        tap_dir.mkdir(parents=True, exist_ok=True)
        env = build_tap_env(icd, repo_root, build_dir, prebuilts_dir, tap_dir)
        for idx, pat in enumerate(suites, 1):
            st = run_suite(deqp_bin, pat, env, args.timeout)
            n_bin = sum(1 for _ in tap_dir.glob("*.bin"))
            n_spv = sum(1 for _ in (tap_dir / "spv").glob("*.spv")) if (tap_dir / "spv").is_dir() else 0
            print(f"[{icd} {idx:02d}/{len(suites):02d}] {pat} -> {st} (bins={n_bin}, spvs={n_spv})",
                  flush=True)

    elapsed = round(time.monotonic() - t0, 2)
    print(f"Harvest complete in {elapsed}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
