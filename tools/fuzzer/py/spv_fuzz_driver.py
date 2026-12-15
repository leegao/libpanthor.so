#!/usr/bin/env python3
"""
Lane C SPIR-V Differential & Metamorphic Fuzzing Driver (Milestone F3.3 / v81).

Supports three generation/mutation modes over the standardized 2-SSBO compute ABI
and paired fullscreen-quad graphics ABI:
  - Mode C1 (`spirv-fuzz`): semantics-preserving mutations via `spirv-fuzz --donors=...`
  - Mode C2 (`spirv-opt`):  randomized optimization pass sequences via `spirv-opt`
  - Mode C3 (`template`):   parameterized SPIR-V assembly templates via `spirv-as`

Every generated candidate is validated with `spirv-val`, executed through
`panthor_fuzzer --mode=spv-e2e` across Direct Host Vulkan vs. PanVK and/or
Arm DDK r54p3 (with automatic `nterp` 3-way root-cause classification and
structured TriageStore bundles), and any divergence is optionally shrunk via
`shrink_failure.py` (`spirv-reduce`).
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


SPIRV_OPT_PASSES = [
    "--inline-entry-points-exhaustive",
    "--ssa-rewrite",
    "--ccp",
    "--simplify-instructions",
    "--redundancy-elimination",
    "--dead-branch-elim",
    "--merge-blocks",
    "--cfg-cleanup",
    "--strength-reduction",
    "--vector-dce",
    "--combine-access-chains",
    "--convert-local-access-chains",
    "--eliminate-dead-code-aggressive",
    "--eliminate-dead-const",
    "--copy-propagate-arrays",
    "--if-conversion",
    "--private-to-local",
    "--scalar-replacement=100",
]


def find_spirv_tool(repo_root: Path, name: str) -> Path:
    vendored = repo_root / "third_party/prebuilts/spirv-tools/bin" / name
    if vendored.is_file():
        return vendored
    found = shutil.which(name)
    if found:
        return Path(found)
    raise FileNotFoundError(f"SPIRV-Tools binary not found: {name}")


def discover_default_donors(repo_root: Path, out_dir: Path) -> Optional[Path]:
    """Auto-discovers a pre-built spv_donors/donors.txt pool when --donors is omitted."""
    candidates = [
        out_dir / "spv_donors/donors.txt",
        repo_root / "spv_donors/donors.txt",
        repo_root.parent / "artifacts/spv_donors/donors.txt",
    ]
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def generate_template_spvasm(rng: random.Random, idx: int) -> str:
    """Generates a valid Vulkan 1.1 2-SSBO compute shader in SPIR-V assembly."""
    k1 = rng.randint(1, 0xFFFF)
    k2 = rng.randint(1, 0x7FFF)
    shift = rng.randint(1, 15)
    mode = idx % 5

    if mode == 0:
        body = f"""
               %v0 = OpIAdd %uint %a %b
               %v1 = OpIMul %uint %v0 %c_k1
               %v2 = OpBitwiseXor %uint %v1 %c_k2
               %v3 = OpShiftRightLogical %uint %v2 %c_sh
               %res = OpIAdd %uint %v2 %v3
"""
    elif mode == 1:
        body = f"""
               %cond = OpUGreaterThan %bool %a %c_k2
               OpSelectionMerge %merge None
               OpBranchConditional %cond %then %else
       %then = OpLabel
               %t0 = OpIAdd %uint %a %c_k1
               %t1 = OpBitwiseXor %uint %t0 %b
               OpBranch %merge
       %else = OpLabel
               %e0 = OpISub %uint %a %b
               %e1 = OpBitwiseOr %uint %e0 %c_k1
               OpBranch %merge
      %merge = OpLabel
               %res = OpPhi %uint %t1 %then %e1 %else
"""
    elif mode == 2:
        iters = rng.randint(2, 6)
        body = f"""
               OpBranch %loop_hdr
   %loop_hdr = OpLabel
               %iv = OpPhi %uint %u0 %entry %iv_next %loop_cont
               %acc = OpPhi %uint %a %entry %acc_next %loop_cont
               %lcond = OpULessThan %bool %iv %c_iters
               OpLoopMerge %loop_exit %loop_cont None
               OpBranchConditional %lcond %loop_body %loop_exit
  %loop_body = OpLabel
               %step = OpIMul %uint %acc %c_k1
               %acc_next = OpBitwiseXor %uint %step %b
               OpBranch %loop_cont
  %loop_cont = OpLabel
               %iv_next = OpIAdd %uint %iv %u1
               OpBranch %loop_hdr
  %loop_exit = OpLabel
               %res = OpIAdd %uint %acc %c_k2
"""
        return _wrap_compute_spvasm(k1, k2, shift, iters, body)
    elif mode == 3:
        body = f"""
               %fa = OpConvertUToF %float %a
               %fb = OpConvertUToF %float %b
               %fsum = OpFAdd %float %fa %fb
               %fprod = OpFMul %float %fsum %f_half
               %uconv = OpConvertFToU %uint %fprod
               %res = OpBitwiseXor %uint %uconv %c_k1
"""
    else:
        body = f"""
               %m0 = OpBitwiseAnd %uint %a %c_k1
               %m1 = OpShiftLeftLogical %uint %b %c_sh
               %cmp = OpIEqual %bool %m0 %u0
               %sel = OpSelect %uint %cmp %m1 %a
               %res = OpIAdd %uint %sel %c_k2
"""
    return _wrap_compute_spvasm(k1, k2, shift, 4, body)


def generate_graphics_pair_spvasm(rng: random.Random, idx: int, ubo_tex: bool = False) -> Tuple[str, str]:
    """Generates a valid 6-vertex fullscreen-quad VS + parametric FS pair for Lane C graphics."""
    r_k = round(0.15 + 0.1 * (idx % 7), 3)
    g_k = round(0.20 + 0.1 * ((idx * 3) % 7), 3)
    b_k = round(0.25 + 0.1 * ((idx * 5) % 7), 3)
    vs = """OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %gl_VertexIndex %out_pos %out_loc0
OpDecorate %gl_VertexIndex BuiltIn VertexIndex
OpDecorate %out_pos BuiltIn Position
OpDecorate %out_loc0 Location 0
%void = OpTypeVoid
%fn_t = OpTypeFunction %void
%i32 = OpTypeInt 32 1
%u32 = OpTypeInt 32 0
%f32 = OpTypeFloat 32
%v4 = OpTypeVector %f32 4
%p_in_i = OpTypePointer Input %i32
%p_out_v = OpTypePointer Output %v4
%p_fn_v = OpTypePointer Function %v4
%c6 = OpConstant %u32 6
%arr_v4 = OpTypeArray %v4 %c6
%p_fn_a = OpTypePointer Function %arr_v4
%f_n1 = OpConstant %f32 -1.0
%f_p1 = OpConstant %f32 1.0
%f_0 = OpConstant %f32 0.0
%f_025 = OpConstant %f32 0.25
%f_05 = OpConstant %f32 0.5
%f_075 = OpConstant %f32 0.75
%p0 = OpConstantComposite %v4 %f_n1 %f_n1 %f_0 %f_p1
%p1 = OpConstantComposite %v4 %f_p1 %f_n1 %f_0 %f_p1
%p2 = OpConstantComposite %v4 %f_n1 %f_p1 %f_0 %f_p1
%p3 = OpConstantComposite %v4 %f_p1 %f_n1 %f_0 %f_p1
%p4 = OpConstantComposite %v4 %f_p1 %f_p1 %f_0 %f_p1
%p5 = OpConstantComposite %v4 %f_n1 %f_p1 %f_0 %f_p1
%quad = OpConstantComposite %arr_v4 %p0 %p1 %p2 %p3 %p4 %p5
%col0 = OpConstantComposite %v4 %f_025 %f_05 %f_075 %f_p1
%gl_VertexIndex = OpVariable %p_in_i Input
%out_pos = OpVariable %p_out_v Output
%out_loc0 = OpVariable %p_out_v Output
%main = OpFunction %void None %fn_t
%entry = OpLabel
%q_var = OpVariable %p_fn_a Function
OpStore %q_var %quad
%idx = OpLoad %i32 %gl_VertexIndex
%ptr = OpAccessChain %p_fn_v %q_var %idx
%pos = OpLoad %v4 %ptr
OpStore %out_pos %pos
OpStore %out_loc0 %col0
OpReturn
OpFunctionEnd
"""
    if ubo_tex:
        ubo_idx = idx % 4
        u_coord = round(0.125 + 0.1875 * (idx % 4), 4)
        v_coord = round(0.125 + 0.1875 * ((idx // 4) % 4), 4)
        fs = f"""OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %in_col %out_rgba
OpExecutionMode %main OriginUpperLeft
OpDecorate %in_col Location 0
OpDecorate %out_rgba Location 0
OpDecorate %ubo_arr ArrayStride 16
OpMemberDecorate %ubo_t 0 Offset 0
OpDecorate %ubo_t Block
OpDecorate %ubo DescriptorSet 0
OpDecorate %ubo Binding 0
OpDecorate %tex DescriptorSet 0
OpDecorate %tex Binding 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%i32 = OpTypeInt 32 1
%f32 = OpTypeFloat 32
%v2 = OpTypeVector %f32 2
%v4 = OpTypeVector %f32 4
%c4 = OpConstant %i32 4
%ubo_arr = OpTypeArray %v4 %c4
%ubo_t = OpTypeStruct %ubo_arr
%p_ubo = OpTypePointer Uniform %ubo_t
%p_ubo_v4 = OpTypePointer Uniform %v4
%img_t = OpTypeImage %f32 2D 0 0 0 1 Unknown
%samp_img_t = OpTypeSampledImage %img_t
%p_tex = OpTypePointer UniformConstant %samp_img_t
%p_in = OpTypePointer Input %v4
%p_out = OpTypePointer Output %v4
%ubo = OpVariable %p_ubo Uniform
%tex = OpVariable %p_tex UniformConstant
%in_col = OpVariable %p_in Input
%out_rgba = OpVariable %p_out Output
%c0 = OpConstant %i32 0
%cu = OpConstant %i32 {ubo_idx}
%kr = OpConstant %f32 {r_k}
%kg = OpConstant %f32 {g_k}
%kb = OpConstant %f32 {b_k}
%ka = OpConstant %f32 1.0
%bias = OpConstantComposite %v4 %kr %kg %kb %ka
%u_c = OpConstant %f32 {u_coord}
%v_c = OpConstant %f32 {v_coord}
%uv = OpConstantComposite %v2 %u_c %v_c
%lod0 = OpConstant %f32 0.0
%qtr = OpConstant %f32 0.25
%vqtr = OpConstantComposite %v4 %qtr %qtr %qtr %ka
%main = OpFunction %void None %fn
%entry = OpLabel
%c = OpLoad %v4 %in_col
%p_u = OpAccessChain %p_ubo_v4 %ubo %c0 %cu
%uval = OpLoad %v4 %p_u
%si = OpLoad %samp_img_t %tex
%tval = OpImageSampleExplicitLod %v4 %si %uv Lod %lod0
%s0 = OpFAdd %v4 %c %uval
%s1 = OpFAdd %v4 %s0 %tval
%s2 = OpFAdd %v4 %s1 %bias
%r = OpFMul %v4 %s2 %vqtr
OpStore %out_rgba %r
OpReturn
OpFunctionEnd
"""
    else:
        fs = f"""OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %in_col %out_rgba
OpExecutionMode %main OriginUpperLeft
OpDecorate %in_col Location 0
OpDecorate %out_rgba Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%f32 = OpTypeFloat 32
%v4 = OpTypeVector %f32 4
%p_in = OpTypePointer Input %v4
%p_out = OpTypePointer Output %v4
%in_col = OpVariable %p_in Input
%out_rgba = OpVariable %p_out Output
%kr = OpConstant %f32 {r_k}
%kg = OpConstant %f32 {g_k}
%kb = OpConstant %f32 {b_k}
%ka = OpConstant %f32 1.0
%bias = OpConstantComposite %v4 %kr %kg %kb %ka
%half = OpConstant %f32 0.5
%vhalf = OpConstantComposite %v4 %half %half %half %ka
%main = OpFunction %void None %fn
%entry = OpLabel
%c = OpLoad %v4 %in_col
%s = OpFAdd %v4 %c %bias
%r = OpFMul %v4 %s %vhalf
OpStore %out_rgba %r
OpReturn
OpFunctionEnd
"""
    return vs, fs


def _wrap_compute_spvasm(k1: int, k2: int, shift: int, iters: int, body: str) -> str:
    return f"""; SPIR-V
; Version: 1.3
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %gl_gid
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %gl_gid BuiltIn GlobalInvocationId
               OpDecorate %arr ArrayStride 4
               OpMemberDecorate %buf 0 Offset 0
               OpDecorate %buf Block
               OpDecorate %in_buf DescriptorSet 0
               OpDecorate %in_buf Binding 0
               OpDecorate %out_buf DescriptorSet 0
               OpDecorate %out_buf Binding 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
      %float = OpTypeFloat 32
      %v3u32 = OpTypeVector %uint 3
     %ptr_in = OpTypePointer Input %v3u32
     %gl_gid = OpVariable %ptr_in Input
        %arr = OpTypeRuntimeArray %uint
        %buf = OpTypeStruct %arr
    %ptr_buf = OpTypePointer StorageBuffer %buf
     %ptr_u  = OpTypePointer StorageBuffer %uint
     %in_buf = OpVariable %ptr_buf StorageBuffer
    %out_buf = OpVariable %ptr_buf StorageBuffer
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %u2 = OpConstant %uint 2
       %c_k1 = OpConstant %uint {k1}
       %c_k2 = OpConstant %uint {k2}
       %c_sh = OpConstant %uint {shift}
    %c_iters = OpConstant %uint {iters}
     %f_half = OpConstant %float 0.5
       %main = OpFunction %void None %fn
      %entry = OpLabel
      %p_a   = OpAccessChain %ptr_u %in_buf %u0 %u0
      %p_b   = OpAccessChain %ptr_u %in_buf %u0 %u1
         %a  = OpLoad %uint %p_a
         %b  = OpLoad %uint %p_b
{body}
      %p_out = OpAccessChain %ptr_u %out_buf %u0 %u0
               OpStore %p_out %res
      %p_o1  = OpAccessChain %ptr_u %out_buf %u0 %u1
      %res1  = OpBitwiseXor %uint %res %a
               OpStore %p_o1 %res1
               OpReturn
               OpFunctionEnd
"""


def assemble_and_validate(spvasm: str, out_spv: Path, spirv_as: Path, spirv_val: Path) -> bool:
    asm_path = out_spv.with_suffix(".spvasm")
    asm_path.write_text(spvasm, encoding="utf-8")
    r1 = subprocess.run([str(spirv_as), "--target-env", "vulkan1.1", str(asm_path), "-o", str(out_spv)],
                        capture_output=True, text=True)
    if r1.returncode != 0:
        return False
    r2 = subprocess.run([str(spirv_val), "--target-env", "vulkan1.1", str(out_spv)],
                        capture_output=True, text=True)
    return r2.returncode == 0


def mutate_spirv_opt(in_spv: Path, out_spv: Path, rng: random.Random,
                     spirv_opt: Path, spirv_val: Path) -> bool:
    k = rng.randint(2, 5)
    passes = rng.sample(SPIRV_OPT_PASSES, k)
    cmd = [str(spirv_opt), "--target-env=vulkan1.1"] + passes + [str(in_spv), "-o", str(out_spv)]
    r1 = subprocess.run(cmd, capture_output=True, text=True)
    if r1.returncode != 0 or not out_spv.is_file():
        return False
    r2 = subprocess.run([str(spirv_val), "--target-env", "vulkan1.1", str(out_spv)],
                        capture_output=True, text=True)
    return r2.returncode == 0


def mutate_spirv_fuzz(in_spv: Path, out_spv: Path, donors_file: Path, rng: random.Random,
                      spirv_fuzz: Path, spirv_val: Path,
                      fuzzer_pass_limit: int = 40,
                      enable_all_passes: bool = False,
                      timeout_s: float = 15.0) -> bool:
    seed_val = rng.randint(1, 2**31 - 1)
    cmd = [
        str(spirv_fuzz),
        f"--donors={donors_file}",
        f"--seed={seed_val}",
        "--repeated-pass-strategy=random",
        "--fuzzer-pass-validation",
        "--shrinker-step-limit=0",
    ]
    if enable_all_passes or fuzzer_pass_limit >= 40:
        cmd.append("--enable-all-passes")
    cmd.extend([str(in_spv), "-o", str(out_spv)])
    try:
        r1 = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return False
    if r1.returncode != 0 or not out_spv.is_file():
        return False
    r2 = subprocess.run([str(spirv_val), "--target-env", "vulkan1.1", str(out_spv)],
                        capture_output=True, text=True)
    return r2.returncode == 0


def run_e2e_oracle(fuzzer: Path, spv: Path, ref_spv: Optional[Path],
                   icd: str, timeout_ms: int,
                   stage: str = "compute",
                   fs_spv: Optional[Path] = None,
                   triage_dir: Optional[Path] = None,
                   ubo_tex: bool = False) -> Tuple[int, List[Dict[str, str]]]:
    cmd = [
        str(fuzzer),
        "--mode=spv-e2e",
        f"--stage={stage}",
        f"--spv={spv}",
        f"--icd={icd}",
        f"--timeout-ms={timeout_ms}",
    ]
    if fs_spv is not None:
        cmd.append(f"--fs={fs_spv}")
    if ubo_tex and stage == "graphics":
        cmd.append("--ubo-tex")
    if ref_spv is not None:
        cmd.append(f"--ref-spv={ref_spv}")
    if triage_dir is not None:
        cmd.append(f"--out-dir={triage_dir}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    parsed: List[Dict[str, str]] = []
    for line in res.stdout.splitlines():
        if line.startswith("SPV_E2E "):
            row: Dict[str, str] = {}
            parts = line.split(" ", 4)
            for p in parts[1:]:
                if "=" in p:
                    k, v = p.split("=", 1)
                    row[k] = v
            parsed.append(row)
    return res.returncode, parsed


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Lane C SPIR-V differential fuzzing driver")
    parser.add_argument("--mode", choices=["c1", "c2", "c3", "mixed"], default="mixed",
                        help="c1=spirv-fuzz, c2=spirv-opt, c3=template, mixed=all three")
    parser.add_argument("--stage", choices=["compute", "graphics"], default="compute",
                        help="Shader stage: compute (2-SSBO) or graphics (paired VS+FS)")
    parser.add_argument("--cases", type=int, default=100, help="Number of SPIR-V cases to test")
    parser.add_argument("--seed", type=int, default=1337, help="PRNG seed")
    parser.add_argument("--icd", choices=["panvk", "ddk", "both"], default="both",
                        help="Guest ICD(s) to test")
    parser.add_argument("--donors", type=Path, default=None,
                        help="Optional donors.txt file for spirv-fuzz (auto-discovers spv_donors/donors.txt if omitted)")
    parser.add_argument("--fuzzer-pass-limit", type=int, default=40,
                        help="Target transformation aggressiveness (>=40 enables --enable-all-passes)")
    parser.add_argument("--fuzzer", type=Path, default=None, help="Path to panthor_fuzzer")
    parser.add_argument("--out-dir", type=Path, default=Path("fuzzer_lane_c_out"),
                        help="Directory for triage & JSON summary")
    parser.add_argument("--timeout-ms", type=int, default=8000, help="Per-harness timeout in ms")
    parser.add_argument("--ubo-tex", action="store_true",
                        help="Enable UBO (Set 0 Binding 0) + 2D sampler (Set 0 Binding 1) for --stage=graphics")
    parser.add_argument("--shrink-failures", action="store_true",
                        help="Automatically run shrink_failure.py on V2S_BUG divergences")
    args = parser.parse_args()

    fuzzer = (args.fuzzer or (repo_root / "build/tools/fuzzer/panthor_fuzzer")).resolve()
    if not fuzzer.is_file():
        sys.stderr.write(f"panthor_fuzzer not found at {fuzzer}\n")
        return 2

    spirv_as = find_spirv_tool(repo_root, "spirv-as")
    spirv_val = find_spirv_tool(repo_root, "spirv-val")
    spirv_opt = find_spirv_tool(repo_root, "spirv-opt")
    spirv_fuzz = find_spirv_tool(repo_root, "spirv-fuzz")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    triage_dir = out_dir / "triage"
    rng = random.Random(args.seed)

    t0 = time.monotonic()
    verdict_counts: Dict[str, int] = {}
    mode_counts: Dict[str, int] = {"c1_fuzz": 0, "c2_opt": 0, "c3_template": 0}
    failures: List[Dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="lane_c_work_") as td_str:
        td = Path(td_str)
        donors_file = args.donors
        if donors_file is None or not donors_file.is_file():
            donors_file = discover_default_donors(repo_root, out_dir)
        if donors_file is None or not donors_file.is_file():
            donor_paths: List[str] = []
            for d_idx in range(5):
                d_spv = td / f"donor_{d_idx}.spv"
                if assemble_and_validate(generate_template_spvasm(rng, d_idx), d_spv, spirv_as, spirv_val):
                    donor_paths.append(str(d_spv))
            donors_file = td / "donors.txt"
            donors_file.write_text("\n".join(donor_paths) + "\n", encoding="utf-8")

        fs_donors_file = args.donors
        if args.stage == "graphics" and (fs_donors_file is None or not fs_donors_file.is_file()):
            fs_donor_paths: List[str] = []
            for d_idx in range(6):
                _, d_fs_asm = generate_graphics_pair_spvasm(rng, d_idx, ubo_tex=args.ubo_tex)
                d_fs_spv = td / f"fs_donor_{d_idx}.spv"
                if assemble_and_validate(d_fs_asm, d_fs_spv, spirv_as, spirv_val):
                    fs_donor_paths.append(str(d_fs_spv))
            fs_donors_file = td / "fs_donors.txt"
            fs_donors_file.write_text("\n".join(fs_donor_paths) + "\n", encoding="utf-8")

        for i in range(args.cases):
            fs_cand: Optional[Path] = None
            ref_spv: Optional[Path] = None

            if args.stage == "graphics":
                vs_asm, fs_asm = generate_graphics_pair_spvasm(rng, i, ubo_tex=args.ubo_tex)
                vs_spv = td / f"vs_{i}.spv"
                fs_spv = td / f"fs_{i}.spv"
                if not assemble_and_validate(vs_asm, vs_spv, spirv_as, spirv_val):
                    continue
                if not assemble_and_validate(fs_asm, fs_spv, spirv_as, spirv_val):
                    continue
                cand_spv = vs_spv
                fs_cand = fs_spv
                submode = args.mode
                if submode == "mixed":
                    r = i % 10
                    if r < 3:
                        submode = "c1"
                    elif r < 7:
                        submode = "c2"
                    else:
                        submode = "c3"
                if submode == "c1" and fs_donors_file is not None and fs_donors_file.is_file():
                    fuzz_fs = td / f"fs_fuzz_{i}.spv"
                    if mutate_spirv_fuzz(
                        fs_spv, fuzz_fs, fs_donors_file, rng, spirv_fuzz, spirv_val,
                        fuzzer_pass_limit=args.fuzzer_pass_limit,
                    ):
                        fs_cand = fuzz_fs
                        mode_counts["c1_fuzz"] += 1
                    else:
                        mode_counts["c3_template"] += 1
                elif submode == "c2":
                    opt_fs = td / f"fs_opt_{i}.spv"
                    if mutate_spirv_opt(fs_spv, opt_fs, rng, spirv_opt, spirv_val):
                        fs_cand = opt_fs
                        mode_counts["c2_opt"] += 1
                    else:
                        mode_counts["c3_template"] += 1
                else:
                    mode_counts["c3_template"] += 1
            else:
                base_spv = td / f"base_{i}.spv"
                if not assemble_and_validate(generate_template_spvasm(rng, i), base_spv, spirv_as, spirv_val):
                    continue

                submode = args.mode
                if submode == "mixed":
                    r = i % 10
                    if r < 3:
                        submode = "c1"
                    elif r < 7:
                        submode = "c2"
                    else:
                        submode = "c3"

                cand_spv = base_spv
                if submode == "c1":
                    mut_spv = td / f"fuzz_{i}.spv"
                    if mutate_spirv_fuzz(
                        base_spv, mut_spv, donors_file, rng, spirv_fuzz, spirv_val,
                        fuzzer_pass_limit=args.fuzzer_pass_limit,
                    ):
                        cand_spv = mut_spv
                        ref_spv = base_spv
                        mode_counts["c1_fuzz"] += 1
                    else:
                        mode_counts["c3_template"] += 1
                elif submode == "c2":
                    opt_spv = td / f"opt_{i}.spv"
                    if mutate_spirv_opt(base_spv, opt_spv, rng, spirv_opt, spirv_val):
                        cand_spv = opt_spv
                        ref_spv = base_spv
                        mode_counts["c2_opt"] += 1
                    else:
                        mode_counts["c3_template"] += 1
                else:
                    mode_counts["c3_template"] += 1

            rc, rows = run_e2e_oracle(
                fuzzer, cand_spv, ref_spv, args.icd, args.timeout_ms,
                stage=args.stage, fs_spv=fs_cand, triage_dir=triage_dir,
                ubo_tex=args.ubo_tex,
            )
            for row in rows:
                v = row.get("verdict", "UNKNOWN")
                verdict_counts[v] = verdict_counts.get(v, 0) + 1
                if v != "MATCH":
                    fail_dir = out_dir / f"fail_{i:04d}_{row.get('icd', 'unk')}_{v}"
                    fail_dir.mkdir(parents=True, exist_ok=True)
                    saved_spv = fail_dir / "candidate.spv"
                    shutil.copy2(cand_spv, saved_spv)
                    if fs_cand is not None:
                        shutil.copy2(fs_cand, fail_dir / "candidate_fs.spv")
                    if ref_spv is not None:
                        shutil.copy2(ref_spv, fail_dir / "reference.spv")
                    failures.append({"case": i, "stage": args.stage, "submode": submode, "row": row, "dir": str(fail_dir)})
                    if args.shrink_failures and v in ("V2S_BUG", "ICD_OR_EMU_BUG", "TRIPLE_DIVERGE"):
                        shrink_py = Path(__file__).resolve().parent / "shrink_failure.py"
                        icd_arg = "panvk" if row.get("icd") == "panvk" else "ddk"
                        shrink_cmd = [
                            sys.executable, str(shrink_py),
                            "--mode", "spv",
                            "--stage", args.stage,
                            "--out-dir", str(fail_dir / "shrunk"),
                            "--verdict", v,
                            "--icd", icd_arg,
                            "--fuzzer", str(fuzzer),
                        ]
                        if args.stage == "graphics" and fs_cand is not None:
                            shrink_cmd.extend(["--vs", str(saved_spv), "--spv", str(fail_dir / "candidate_fs.spv")])
                            if args.ubo_tex:
                                shrink_cmd.append("--ubo-tex")
                        else:
                            shrink_cmd.extend(["--spv", str(saved_spv)])
                        subprocess.run(shrink_cmd, check=False)

    elapsed = round(time.monotonic() - t0, 3)
    summary = {
        "mode": args.mode,
        "stage": args.stage,
        "cases": args.cases,
        "icd": args.icd,
        "seed": args.seed,
        "donors": str(donors_file),
        "fuzzer_pass_limit": args.fuzzer_pass_limit,
        "elapsed_s": elapsed,
        "mode_counts": mode_counts,
        "verdict_counts": verdict_counts,
        "failure_count": len(failures),
        "failures": failures,
    }
    (out_dir / "lane_c_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Lane C [{args.stage}/{args.mode}] {args.cases} cases on icd={args.icd} in {elapsed:.2f}s | "
        f"modes={mode_counts} | verdicts={verdict_counts} | failures={len(failures)}"
    )
    return 0 if len(failures) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
