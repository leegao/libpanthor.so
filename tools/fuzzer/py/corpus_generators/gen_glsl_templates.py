#!/usr/bin/env python3
"""Parametric high-ROI shader stress generator (Milestone F5.2 / v81).

Generates >= 260 parameterized Vulkan 1.1/1.2 SPIR-V stress shaders across 11
families targeting Valhall compiler and valhall2spirv corner cases:
  1.  switch_cfg      (40) : Multi-case OpSwitch (4..12 cases) + diamond branches
  2.  reg_spill       (40) : High register pressure (48..64 live SSA accumulators)
  3.  mixed_arith     (40) : Mixed f32/i32/u32 arithmetic, bitfields, GLSL.std.450
  4.  ssbo_chase      (30) : Dependent indirect SSBO indexing / pointer chasing
  5.  divergent_loop  (30) : Thread-ID predicated loops with break/continue paths
  6.  frag_discard    (30) : Fragment OpKill (discard) + multi-channel color math
  7.  narrow_wide     (15) : Float16 + Int8 + Int64 arithmetic and conversions
  8.  bda_pointers    (10) : PhysicalStorageBuffer64 BDA pointer arithmetic/load/store
  9.  subgroup_ballot (10) : GroupNonUniformBallot + Shuffle/ShuffleXor (LocalSize 8 1 1)
  10. frag_mrt_depth  (10) : Dual-RT MRT (Location 0+1) + DepthReplacing gl_FragDepth
  11. irreducible_cfg (10) : State-machine switch-inside-loop CFG for structurizer stress

All compute shaders conform to the spv_compute_harness 2-SSBO ABI (set=0,
binding=0 InputBuf; set=0, binding=1 OutputBuf). All fragment shaders conform
to spv_graphics_harness (Location 0..1 inputs -> Location 0..1 RGBA output).
Every shader is assembled and validated with vendored spirv-as & spirv-val.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def compute_header(
    need_gid: bool = False,
    need_glsl: bool = False,
    local_size: tuple[int, int, int] = (1, 1, 1),
    extra_caps: list[str] | None = None,
    extra_exts: list[str] | None = None,
    memory_model: str = "Logical GLSL450",
    need_lid: bool = False,
    use_storage_buffer: bool = False,
    extra_decs: list[str] | None = None,
) -> str:
    caps = ["OpCapability Shader"]
    for c in extra_caps or []:
        caps.append(f"OpCapability {c}")
    exts = [f'OpExtension "{e}"' for e in (extra_exts or [])]
    ext_inst = '%ext = OpExtInstImport "GLSL.std.450"\n' if need_glsl else ""
    ep_vars_list = []
    if need_gid:
        ep_vars_list.append("%gl_gid")
    if need_lid:
        ep_vars_list.append("%gl_lid")
    if use_storage_buffer:
        ep_vars_list.extend(["%in_buf", "%out_buf"])
    ep_vars = (" " + " ".join(ep_vars_list)) if ep_vars_list else ""

    decs = []
    if need_gid:
        decs.append("OpDecorate %gl_gid BuiltIn GlobalInvocationId")
    if need_lid:
        decs.append("OpDecorate %gl_lid BuiltIn LocalInvocationId")
    for d in extra_decs or []:
        decs.append(d)
    dec_block = ("\n".join(decs) + "\n") if decs else ""

    builtin_types = ""
    if need_gid or need_lid:
        builtin_types += (
            "%v3u = OpTypeVector %u32 3\n"
            "%p_in_v3u = OpTypePointer Input %v3u\n"
            "%p_in_u = OpTypePointer Input %u32\n"
        )
        if need_gid:
            builtin_types += "%gl_gid = OpVariable %p_in_v3u Input\n"
        if need_lid:
            builtin_types += "%gl_lid = OpVariable %p_in_v3u Input\n"

    caps_block = "\n".join(caps + exts)
    lx, ly, lz = local_size
    return f"""{caps_block}
{ext_inst}OpMemoryModel {memory_model}
OpEntryPoint GLCompute %main "main"{ep_vars}
OpExecutionMode %main LocalSize {lx} {ly} {lz}
{dec_block}OpDecorate %arr_u ArrayStride 4
OpDecorate %buf_s {"Block" if use_storage_buffer else "BufferBlock"}
OpMemberDecorate %buf_s 0 Offset 0
OpDecorate %in_buf DescriptorSet 0
OpDecorate %in_buf Binding 0
OpDecorate %out_buf DescriptorSet 0
OpDecorate %out_buf Binding 1
%void = OpTypeVoid
%fn_t = OpTypeFunction %void
%u32 = OpTypeInt 32 0
%i32 = OpTypeInt 32 1
%f32 = OpTypeFloat 32
%bool = OpTypeBool
%c64 = OpConstant %u32 64
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c2 = OpConstant %u32 2
%c3 = OpConstant %u32 3
%c7 = OpConstant %u32 7
%c63 = OpConstant %u32 63
%i0 = OpConstant %i32 0
%arr_u = OpTypeArray %u32 %c64
%buf_s = OpTypeStruct %arr_u
%p_buf = OpTypePointer {"StorageBuffer" if use_storage_buffer else "Uniform"} %buf_s
%p_u = OpTypePointer {"StorageBuffer" if use_storage_buffer else "Uniform"} %u32
%in_buf = OpVariable %p_buf {"StorageBuffer" if use_storage_buffer else "Uniform"}
%out_buf = OpVariable %p_buf {"StorageBuffer" if use_storage_buffer else "Uniform"}
{builtin_types}"""


def gen_switch_cfg(idx: int) -> str:
    """Multi-case OpSwitch (4..12 cases) with nested diamond selection."""
    ncases = 4 + (idx % 9)
    mul_k = 3 + (idx * 7) % 29
    xor_k = 0x13579BDF ^ (idx * 0x01010101)
    consts = [f"%kmul = OpConstant %u32 {mul_k}", f"%kxor = OpConstant %u32 {xor_k}"]
    for c in range(ncases):
        consts.append(f"%kc_{c} = OpConstant %u32 {((c + 1) * (idx + 3)) & 0xFFFF}")
    case_pairs = " ".join(f"{c} %case_{c}" for c in range(ncases))
    cases_body = []
    phi_args = ["%def_v %case_def"]
    for c in range(ncases):
        op = ["OpIAdd", "OpBitwiseXor", "OpIMul", "OpISub"][(c + idx) % 4]
        cases_body.append(
            f"%case_{c} = OpLabel\n"
            f"%cv_{c} = {op} %u32 %x %kc_{c}\n"
            f"OpBranch %sw_merge\n"
        )
        phi_args.append(f"%cv_{c} %case_{c}")

    return (
        compute_header()
        + "\n".join(consts)
        + f"""
%main = OpFunction %void None %fn_t
%entry = OpLabel
%p_x = OpAccessChain %p_u %in_buf %i0 %c0
%x = OpLoad %u32 %p_x
%p_y = OpAccessChain %p_u %in_buf %i0 %c1
%y = OpLoad %u32 %p_y
%sel = OpUMod %u32 %x %kc_0
OpSelectionMerge %sw_merge None
OpSwitch %sel %case_def {case_pairs}
%case_def = OpLabel
%def_v = OpBitwiseXor %u32 %x %kxor
OpBranch %sw_merge
{"".join(cases_body)}%sw_merge = OpLabel
%res = OpPhi %u32 {" ".join(phi_args)}
%cmp = OpUGreaterThan %bool %res %y
OpSelectionMerge %diam_m None
OpBranchConditional %cmp %diam_t %diam_f
%diam_t = OpLabel
%dt = OpIMul %u32 %res %kmul
OpBranch %diam_m
%diam_f = OpLabel
%df = OpIAdd %u32 %res %y
OpBranch %diam_m
%diam_m = OpLabel
%final = OpPhi %u32 %dt %diam_t %df %diam_f
%p_out = OpAccessChain %p_u %out_buf %i0 %c0
OpStore %p_out %final
OpReturn
OpFunctionEnd
"""
    )


def gen_reg_spill(idx: int) -> str:
    """High register-pressure shader with 48..64 live SSA accumulators."""
    nregs = 48 + (idx % 17)
    consts = [f"%ci_{k} = OpConstant %u32 {k}" for k in range(nregs)]
    consts.append(f"%kseed = OpConstant %u32 {(idx * 2654435761) & 0xFFFFFFFF}")
    lines = [
        "%main = OpFunction %void None %fn_t",
        "%entry = OpLabel",
        "%p0 = OpAccessChain %p_u %in_buf %i0 %c0",
        "%v0 = OpLoad %u32 %p0",
    ]
    for k in range(nregs):
        op = "OpIAdd" if (k + idx) % 2 == 0 else "OpBitwiseXor"
        prev = "%v0" if k == 0 else f"%r_{k - 1}"
        lines.append(f"%r_{k} = {op} %u32 {prev} %ci_{k}")
    for k in range(nregs):
        peer = (k + 17 + (idx % 7)) % nregs
        lines.append(f"%m_{k} = OpIAdd %u32 %r_{k} %r_{peer}")
    acc = "%m_0"
    for k in range(1, nregs):
        nxt = f"%acc_{k}"
        op = "OpBitwiseXor" if (k % 3 == 0) else "OpIAdd"
        lines.append(f"{nxt} = {op} %u32 {acc} %m_{k}")
        acc = nxt
    lines.append(f"%fin = OpBitwiseXor %u32 {acc} %kseed")
    lines.append("%p_out = OpAccessChain %p_u %out_buf %i0 %c0")
    lines.append("OpStore %p_out %fin")
    lines.append("OpReturn")
    lines.append("OpFunctionEnd")
    return compute_header() + "\n".join(consts) + "\n" + "\n".join(lines) + "\n"


def gen_mixed_arith(idx: int) -> str:
    """Mixed f32/i32/u32 arithmetic, bitfields, and GLSL.std.450 math."""
    fscale = 0.25 + 0.125 * (idx % 8)
    fbias = -1.5 + 0.5 * (idx % 7)
    shift_amt = 1 + (idx % 7)
    bf_off = idx % 16
    bf_cnt = 4 + (idx % 12)
    return (
        compute_header(need_glsl=True)
        + f"""%f_scale = OpConstant %f32 {fscale}
%f_bias = OpConstant %f32 {fbias}
%f_lo = OpConstant %f32 -100.0
%f_hi = OpConstant %f32 100.0
%sh = OpConstant %u32 {shift_amt}
%boff = OpConstant %u32 {bf_off}
%bcnt = OpConstant %u32 {bf_cnt}
%main = OpFunction %void None %fn_t
%entry = OpLabel
%p0 = OpAccessChain %p_u %in_buf %i0 %c0
%p1 = OpAccessChain %p_u %in_buf %i0 %c1
%p2 = OpAccessChain %p_u %in_buf %i0 %c2
%u0 = OpLoad %u32 %p0
%u1 = OpLoad %u32 %p1
%u2 = OpLoad %u32 %p2
%f0 = OpConvertUToF %f32 %u0
%f1 = OpConvertUToF %f32 %u1
%fma0 = OpExtInst %f32 %ext Fma %f0 %f_scale %f_bias
%fma1 = OpExtInst %f32 %ext Fma %f1 %f_scale %fma0
%cl = OpExtInst %f32 %ext FClamp %fma1 %f_lo %f_hi
%ab = OpExtInst %f32 %ext FAbs %cl
%fi = OpConvertFToU %u32 %ab
%bfe = OpBitFieldUExtract %u32 %u2 %boff %bcnt
%lsb = OpExtInst %u32 %ext FindILsb %u0
%shl = OpShiftLeftLogical %u32 %bfe %sh
%shr = OpShiftRightLogical %u32 %u1 %sh
%mix0 = OpBitwiseXor %u32 %fi %shl
%mix1 = OpIAdd %u32 %mix0 %shr
%mix2 = OpIAdd %u32 %mix1 %lsb
%p_out0 = OpAccessChain %p_u %out_buf %i0 %c0
%p_out1 = OpAccessChain %p_u %out_buf %i0 %c1
OpStore %p_out0 %mix2
OpStore %p_out1 %bfe
OpReturn
OpFunctionEnd
"""
    )


def gen_ssbo_chase(idx: int) -> str:
    """Dependent indirect SSBO indexing / pointer-chasing chain."""
    hops = 2 + (idx % 5)
    stride = 1 + (idx % 7)
    lines = [
        f"%kstride = OpConstant %u32 {stride}",
        "%kmask = OpConstant %u32 63",
        "%main = OpFunction %void None %fn_t",
        "%entry = OpLabel",
        "%p0 = OpAccessChain %p_u %in_buf %i0 %c0",
        "%idx0 = OpLoad %u32 %p0",
    ]
    cur = "%idx0"
    acc = "%idx0"
    for h in range(hops):
        lines.append(f"%m_{h} = OpBitwiseAnd %u32 {cur} %kmask")
        lines.append(f"%ptr_{h} = OpAccessChain %p_u %in_buf %i0 %m_{h}")
        lines.append(f"%val_{h} = OpLoad %u32 %ptr_{h}")
        lines.append(f"%nxt_{h} = OpIAdd %u32 %val_{h} %kstride")
        lines.append(f"%acc_{h} = OpBitwiseXor %u32 {acc} %val_{h}")
        cur = f"%nxt_{h}"
        acc = f"%acc_{h}"
    lines.append(f"%dst_i = OpBitwiseAnd %u32 {cur} %c7")
    lines.append("%p_out0 = OpAccessChain %p_u %out_buf %i0 %c0")
    lines.append(f"OpStore %p_out0 {acc}")
    lines.append("%p_out1 = OpAccessChain %p_u %out_buf %i0 %dst_i")
    lines.append(f"OpStore %p_out1 {cur}")
    lines.append("OpReturn")
    lines.append("OpFunctionEnd")
    return compute_header() + "\n".join(lines) + "\n"


def gen_divergent_loop(idx: int) -> str:
    """Thread-ID predicated loop with conditional early break/continue."""
    max_iters = 4 + (idx % 12)
    break_mask = (1 << (1 + (idx % 4))) - 1
    step_k = 3 + (idx % 11)
    return (
        compute_header(need_gid=True)
        + f"""%kmax = OpConstant %u32 {max_iters}
%kbmask = OpConstant %u32 {break_mask}
%kstep = OpConstant %u32 {step_k}
%main = OpFunction %void None %fn_t
%entry = OpLabel
%p_gid = OpAccessChain %p_in_u %gl_gid %c0
%gid_x = OpLoad %u32 %p_gid
%p0 = OpAccessChain %p_u %in_buf %i0 %c0
%seed = OpLoad %u32 %p0
%init_acc = OpIAdd %u32 %seed %gid_x
OpBranch %loop_hdr
%loop_hdr = OpLabel
%iv = OpPhi %u32 %c0 %entry %iv_next %loop_cont
%acc = OpPhi %u32 %init_acc %entry %acc_next %loop_cont
%cond = OpULessThan %bool %iv %kmax
OpLoopMerge %loop_exit %loop_cont None
OpBranchConditional %cond %loop_body %loop_exit
%loop_body = OpLabel
%mod_v = OpBitwiseAnd %u32 %acc %kbmask
%is_zero = OpIEqual %bool %mod_v %c0
OpSelectionMerge %if_m None
OpBranchConditional %is_zero %if_t %if_f
%if_t = OpLabel
%a1 = OpIAdd %u32 %acc %kstep
OpBranch %if_m
%if_f = OpLabel
%a2 = OpBitwiseXor %u32 %acc %iv
OpBranch %if_m
%if_m = OpLabel
%acc_next = OpPhi %u32 %a1 %if_t %a2 %if_f
OpBranch %loop_cont
%loop_cont = OpLabel
%iv_next = OpIAdd %u32 %iv %c1
OpBranch %loop_hdr
%loop_exit = OpLabel
%p_out = OpAccessChain %p_u %out_buf %i0 %c0
OpStore %p_out %acc
OpReturn
OpFunctionEnd
"""
    )


def gen_frag_discard(idx: int) -> str:
    """Graphics fragment shader with predicated OpKill (discard) + color math."""
    thresh = 0.05 + 0.02 * (idx % 10)
    gain = 0.5 + 0.1 * (idx % 6)
    return f"""OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %in0 %in1 %out_c
OpExecutionMode %main OriginUpperLeft
OpDecorate %in0 Location 0
OpDecorate %in1 Location 1
OpDecorate %out_c Location 0
%void = OpTypeVoid
%fn_t = OpTypeFunction %void
%f32 = OpTypeFloat 32
%bool = OpTypeBool
%v4 = OpTypeVector %f32 4
%p_in = OpTypePointer Input %v4
%p_out = OpTypePointer Output %v4
%f_th = OpConstant %f32 {thresh}
%f_g = OpConstant %f32 {gain}
%f_1 = OpConstant %f32 1.0
%v_g = OpConstantComposite %v4 %f_g %f_g %f_g %f_1
%in0 = OpVariable %p_in Input
%in1 = OpVariable %p_in Input
%out_c = OpVariable %p_out Output
%main = OpFunction %void None %fn_t
%entry = OpLabel
%c0 = OpLoad %v4 %in0
%c1 = OpLoad %v4 %in1
%x0 = OpCompositeExtract %f32 %c0 0
%do_kill = OpFOrdLessThan %bool %x0 %f_th
OpSelectionMerge %keep None
OpBranchConditional %do_kill %kill_blk %keep
%kill_blk = OpLabel
OpKill
%keep = OpLabel
%sum = OpFAdd %v4 %c0 %c1
%scaled = OpFMul %v4 %sum %v_g
OpStore %out_c %scaled
OpReturn
OpFunctionEnd
"""


def gen_narrow_wide(idx: int) -> str:
    """Float16 + Int8 + Int64 arithmetic and width conversions."""
    k8 = 1 + (idx * 13) % 120
    k64 = 0x100000005 + idx * 0x01010101
    f16_k = 0.25 + 0.125 * (idx % 6)
    return (
        compute_header(extra_caps=["Float16", "Int8", "Int64"])
        + f"""%f16 = OpTypeFloat 16
%i8 = OpTypeInt 8 1
%u64 = OpTypeInt 64 0
%k8 = OpConstant %i8 {k8}
%k64 = OpConstant %u64 {k64}
%sh32 = OpConstant %u64 32
%fh_k = OpConstant %f16 {f16_k}
%main = OpFunction %void None %fn_t
%entry = OpLabel
%p0 = OpAccessChain %p_u %in_buf %i0 %c0
%p1 = OpAccessChain %p_u %in_buf %i0 %c1
%u0 = OpLoad %u32 %p0
%u1 = OpLoad %u32 %p1
%b0 = OpSConvert %i8 %u0
%b1 = OpIAdd %i8 %b0 %k8
%b2 = OpIMul %i8 %b1 %b0
%b_ext = OpSConvert %i32 %b2
%b_u = OpBitcast %u32 %b_ext
%f0 = OpConvertUToF %f32 %u0
%h0 = OpFConvert %f16 %f0
%h1 = OpFMul %f16 %h0 %fh_k
%h2 = OpFAdd %f16 %h1 %fh_k
%f_back = OpFConvert %f32 %h2
%h_bits = OpBitcast %u32 %f_back
%w0 = OpUConvert %u64 %u0
%w1 = OpUConvert %u64 %u1
%w1_hi = OpShiftLeftLogical %u64 %w1 %sh32
%w_full = OpBitwiseOr %u64 %w0 %w1_hi
%w_sum = OpIAdd %u64 %w_full %k64
%w_lo = OpUConvert %u32 %w_sum
%w_hi64 = OpShiftRightLogical %u64 %w_sum %sh32
%w_hi = OpUConvert %u32 %w_hi64
%r0 = OpBitwiseXor %u32 %b_u %h_bits
%r1 = OpIAdd %u32 %w_lo %w_hi
%p_out0 = OpAccessChain %p_u %out_buf %i0 %c0
%p_out1 = OpAccessChain %p_u %out_buf %i0 %c1
OpStore %p_out0 %r0
OpStore %p_out1 %r1
OpReturn
OpFunctionEnd
"""
    )


def gen_bda_pointers(idx: int) -> str:
    """PhysicalStorageBuffer64 BDA pointer construction, load, and store."""
    stride_bytes = 4 * (1 + (idx % 4))
    xor_k = 0x5A5A0001 + idx * 0x1111
    return (
        compute_header(
            extra_caps=["Int64", "PhysicalStorageBufferAddresses"],
            extra_exts=["SPV_KHR_physical_storage_buffer"],
            memory_model="PhysicalStorageBuffer64 GLSL450",
            use_storage_buffer=True,
            extra_decs=["OpDecorate %bda_box Block", "OpMemberDecorate %bda_box 0 Offset 0"],
        )
        + f"""%u64 = OpTypeInt 64 0
%bda_box = OpTypeStruct %u32
%p_bda = OpTypePointer PhysicalStorageBuffer %bda_box
%p_bda_u = OpTypePointer PhysicalStorageBuffer %u32
%k_sh32 = OpConstant %u64 32
%k_off = OpConstant %u64 {stride_bytes}
%k_xor = OpConstant %u32 {xor_k}
%main = OpFunction %void None %fn_t
%entry = OpLabel
%p0 = OpAccessChain %p_u %in_buf %i0 %c0
%p1 = OpAccessChain %p_u %in_buf %i0 %c1
%lo = OpLoad %u32 %p0
%hi = OpLoad %u32 %p1
%lo64 = OpUConvert %u64 %lo
%hi64 = OpUConvert %u64 %hi
%hi_sh = OpShiftLeftLogical %u64 %hi64 %k_sh32
%addr0 = OpBitwiseOr %u64 %lo64 %hi_sh
%addr1 = OpIAdd %u64 %addr0 %k_off
%ptr0 = OpConvertUToPtr %p_bda %addr0
%ptr1 = OpConvertUToPtr %p_bda %addr1
%f0 = OpAccessChain %p_bda_u %ptr0 %i0
%f1 = OpAccessChain %p_bda_u %ptr1 %i0
%v0 = OpLoad %u32 %f0 Aligned 4
%v1 = OpBitwiseXor %u32 %v0 %k_xor
OpStore %f1 %v1 Aligned 4
%p_out0 = OpAccessChain %p_u %out_buf %i0 %c0
OpStore %p_out0 %v1
OpReturn
OpFunctionEnd
"""
    )


def gen_subgroup_ballot(idx: int) -> str:
    """GroupNonUniformBallot + Shuffle + ShuffleXor at LocalSize 8 1 1."""
    mask = 1 + (idx % 7)
    lane_sel = idx % 8
    return (
        compute_header(
            local_size=(8, 1, 1),
            extra_caps=["GroupNonUniform", "GroupNonUniformBallot", "GroupNonUniformShuffle"],
            need_lid=True,
        )
        + f"""%v4u = OpTypeVector %u32 4
%scope_sg = OpConstant %u32 3
%k_mask = OpConstant %u32 {mask}
%k_lane = OpConstant %u32 {lane_sel}
%main = OpFunction %void None %fn_t
%entry = OpLabel
%p_lx = OpAccessChain %p_in_u %gl_lid %c0
%lx = OpLoad %u32 %p_lx
%p_in = OpAccessChain %p_u %in_buf %i0 %lx
%val = OpLoad %u32 %p_in
%bit = OpBitwiseAnd %u32 %val %c1
%pred = OpINotEqual %bool %bit %c0
%ballot = OpGroupNonUniformBallot %v4u %scope_sg %pred
%b0 = OpCompositeExtract %u32 %ballot 0
%shuf = OpGroupNonUniformShuffle %u32 %scope_sg %val %k_lane
%sxor = OpGroupNonUniformShuffleXor %u32 %scope_sg %val %k_mask
%mix0 = OpBitwiseXor %u32 %b0 %shuf
%mix1 = OpIAdd %u32 %mix0 %sxor
%p_out = OpAccessChain %p_u %out_buf %i0 %lx
OpStore %p_out %mix1
OpReturn
OpFunctionEnd
"""
    )


def gen_frag_mrt_depth(idx: int) -> str:
    """Fragment shader with 2 MRT color outputs + gl_FragDepth replacement."""
    depth_bias = 0.1 + 0.05 * (idx % 8)
    scale = 0.4 + 0.1 * (idx % 5)
    return f"""OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %in0 %in1 %out0 %out1 %out_depth
OpExecutionMode %main OriginUpperLeft
OpExecutionMode %main DepthReplacing
OpDecorate %in0 Location 0
OpDecorate %in1 Location 1
OpDecorate %out0 Location 0
OpDecorate %out1 Location 1
OpDecorate %out_depth BuiltIn FragDepth
%void = OpTypeVoid
%fn_t = OpTypeFunction %void
%f32 = OpTypeFloat 32
%v4 = OpTypeVector %f32 4
%p_in = OpTypePointer Input %v4
%p_out_v4 = OpTypePointer Output %v4
%p_out_f = OpTypePointer Output %f32
%f_bias = OpConstant %f32 {depth_bias}
%f_sc = OpConstant %f32 {scale}
%f_half = OpConstant %f32 0.5
%v_sc = OpConstantComposite %v4 %f_sc %f_sc %f_sc %f_half
%in0 = OpVariable %p_in Input
%in1 = OpVariable %p_in Input
%out0 = OpVariable %p_out_v4 Output
%out1 = OpVariable %p_out_v4 Output
%out_depth = OpVariable %p_out_f Output
%main = OpFunction %void None %fn_t
%entry = OpLabel
%c0 = OpLoad %v4 %in0
%c1 = OpLoad %v4 %in1
%sum = OpFAdd %v4 %c0 %c1
%diff = OpFSub %v4 %c0 %c1
%rt0 = OpFMul %v4 %sum %v_sc
%rt1 = OpFMul %v4 %diff %v_sc
%r = OpCompositeExtract %f32 %c0 0
%d0 = OpFMul %f32 %r %f_half
%d1 = OpFAdd %f32 %d0 %f_bias
OpStore %out0 %rt0
OpStore %out1 %rt1
OpStore %out_depth %d1
OpReturn
OpFunctionEnd
"""


def gen_frag_mrt4(idx: int) -> str:
    """Fragment shader with 4 MRT color outputs (Locations 0..3) + gl_FragDepth."""
    depth_bias = 0.08 + 0.04 * (idx % 9)
    scale0 = 0.25 + 0.1 * (idx % 6)
    scale1 = 0.35 + 0.08 * ((idx + 2) % 5)
    return f"""OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %in0 %in1 %out0 %out1 %out2 %out3 %out_depth
OpExecutionMode %main OriginUpperLeft
OpExecutionMode %main DepthReplacing
OpDecorate %in0 Location 0
OpDecorate %in1 Location 1
OpDecorate %out0 Location 0
OpDecorate %out1 Location 1
OpDecorate %out2 Location 2
OpDecorate %out3 Location 3
OpDecorate %out_depth BuiltIn FragDepth
%void = OpTypeVoid
%fn_t = OpTypeFunction %void
%f32 = OpTypeFloat 32
%v4 = OpTypeVector %f32 4
%p_in = OpTypePointer Input %v4
%p_out_v4 = OpTypePointer Output %v4
%p_out_f = OpTypePointer Output %f32
%f_bias = OpConstant %f32 {depth_bias}
%f_sc0 = OpConstant %f32 {scale0}
%f_sc1 = OpConstant %f32 {scale1}
%f_half = OpConstant %f32 0.5
%f_one = OpConstant %f32 1.0
%v_sc0 = OpConstantComposite %v4 %f_sc0 %f_sc0 %f_sc0 %f_one
%v_sc1 = OpConstantComposite %v4 %f_sc1 %f_sc1 %f_sc1 %f_one
%in0 = OpVariable %p_in Input
%in1 = OpVariable %p_in Input
%out0 = OpVariable %p_out_v4 Output
%out1 = OpVariable %p_out_v4 Output
%out2 = OpVariable %p_out_v4 Output
%out3 = OpVariable %p_out_v4 Output
%out_depth = OpVariable %p_out_f Output
%main = OpFunction %void None %fn_t
%entry = OpLabel
%c0 = OpLoad %v4 %in0
%c1 = OpLoad %v4 %in1
%sum = OpFAdd %v4 %c0 %c1
%diff = OpFSub %v4 %c0 %c1
%prod = OpFMul %v4 %c0 %c1
%rt0 = OpFMul %v4 %sum %v_sc0
%rt1 = OpFMul %v4 %diff %v_sc1
%rt2 = OpFAdd %v4 %prod %v_sc0
%rt3 = OpFSub %v4 %sum %prod
%r = OpCompositeExtract %f32 %c0 0
%d0 = OpFMul %f32 %r %f_half
%d1 = OpFAdd %f32 %d0 %f_bias
OpStore %out0 %rt0
OpStore %out1 %rt1
OpStore %out2 %rt2
OpStore %out3 %rt3
OpStore %out_depth %d1
OpReturn
OpFunctionEnd
"""


def gen_irreducible_cfg(idx: int) -> str:
    """State-machine switch-inside-loop CFG stressing structurizer & loop latches."""
    max_steps = 5 + (idx % 7)
    k0 = 11 + idx * 3
    k1 = 29 + idx * 5
    k2 = 47 + idx * 7
    return (
        compute_header()
        + f"""%ksteps = OpConstant %u32 {max_steps}
%k0 = OpConstant %u32 {k0}
%k1 = OpConstant %u32 {k1}
%k2 = OpConstant %u32 {k2}
%main = OpFunction %void None %fn_t
%entry = OpLabel
%p0 = OpAccessChain %p_u %in_buf %i0 %c0
%p1 = OpAccessChain %p_u %in_buf %i0 %c1
%v0 = OpLoad %u32 %p0
%v1 = OpLoad %u32 %p1
%init_st = OpBitwiseAnd %u32 %v0 %c3
OpBranch %loop_hdr
%loop_hdr = OpLabel
%step = OpPhi %u32 %c0 %entry %step_next %loop_cont
%st = OpPhi %u32 %init_st %entry %st_next %loop_cont
%acc = OpPhi %u32 %v1 %entry %acc_next %loop_cont
%go = OpULessThan %bool %step %ksteps
OpLoopMerge %loop_exit %loop_cont None
OpBranchConditional %go %dispatch %loop_exit
%dispatch = OpLabel
OpSelectionMerge %sw_merge None
OpSwitch %st %st_def 0 %st_0 1 %st_1 2 %st_2
%st_0 = OpLabel
%a0 = OpIAdd %u32 %acc %k0
%b0 = OpBitwiseAnd %u32 %a0 %c1
%ns0 = OpIAdd %u32 %b0 %c1
OpBranch %sw_merge
%st_1 = OpLabel
%a1 = OpBitwiseXor %u32 %acc %k1
%c_even = OpIEqual %bool %st %c1
OpSelectionMerge %s1_m None
OpBranchConditional %c_even %s1_t %s1_f
%s1_t = OpLabel
%ns1_t = OpIAdd %u32 %c1 %c1
OpBranch %s1_m
%s1_f = OpLabel
OpBranch %s1_m
%s1_m = OpLabel
%ns1 = OpPhi %u32 %ns1_t %s1_t %c0 %s1_f
OpBranch %sw_merge
%st_2 = OpLabel
%a2 = OpIMul %u32 %acc %k2
OpBranch %sw_merge
%st_def = OpLabel
%ad = OpISub %u32 %acc %k0
OpBranch %sw_merge
%sw_merge = OpLabel
%acc_next = OpPhi %u32 %a0 %st_0 %a1 %s1_m %a2 %st_2 %ad %st_def
%st_next = OpPhi %u32 %ns0 %st_0 %ns1 %s1_m %c0 %st_2 %c1 %st_def
OpBranch %loop_cont
%loop_cont = OpLabel
%step_next = OpIAdd %u32 %step %c1
OpBranch %loop_hdr
%loop_exit = OpLabel
%p_out = OpAccessChain %p_u %out_buf %i0 %c0
OpStore %p_out %acc
OpReturn
OpFunctionEnd
"""
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate >=260 parametric stress SPIR-V shaders.")
    ap.add_argument("--out-dir", required=True, help="Output directory for generated .spv shaders")
    ap.add_argument("--emit-spvasm", action="store_true", help="Also retain .spvasm source files")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[4]
    spv_as = repo / "third_party/prebuilts/spirv-tools/bin/spirv-as"
    spv_val = repo / "third_party/prebuilts/spirv-tools/bin/spirv-val"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    families = [
        ("switch_cfg", 60, "compute", "vulkan1.1", gen_switch_cfg),
        ("reg_spill", 60, "compute", "vulkan1.1", gen_reg_spill),
        ("mixed_arith", 60, "compute", "vulkan1.1", gen_mixed_arith),
        ("ssbo_chase", 50, "compute", "vulkan1.1", gen_ssbo_chase),
        ("divergent_loop", 50, "compute", "vulkan1.1", gen_divergent_loop),
        ("frag_discard", 45, "fragment", "vulkan1.1", gen_frag_discard),
        ("narrow_wide", 35, "compute", "vulkan1.1", gen_narrow_wide),
        ("bda_pointers", 30, "compute", "vulkan1.2", gen_bda_pointers),
        ("subgroup_ballot", 30, "compute", "vulkan1.1", gen_subgroup_ballot),
        ("frag_mrt_depth", 25, "fragment", "vulkan1.1", gen_frag_mrt_depth),
        ("frag_mrt4", 25, "fragment", "vulkan1.1", gen_frag_mrt4),
        ("irreducible_cfg", 30, "compute", "vulkan1.1", gen_irreducible_cfg),
    ]

    manifest = []
    failed = 0
    for fam_name, count, stage, target_env, fn in families:
        for i in range(count):
            name = f"{fam_name}_{i:03d}"
            asm_text = fn(i)
            asm_path = out_dir / f"{name}.spvasm"
            spv_path = out_dir / f"{name}.spv"
            asm_path.write_text(asm_text, encoding="utf-8")

            r_as = subprocess.run(
                [str(spv_as), "--target-env", target_env, str(asm_path), "-o", str(spv_path)],
                capture_output=True,
                text=True,
            )
            if r_as.returncode != 0:
                sys.stderr.write(f"spirv-as failed on {name}: {r_as.stderr}\n")
                failed += 1
                continue
            r_val = subprocess.run(
                [str(spv_val), "--target-env", target_env, str(spv_path)],
                capture_output=True,
                text=True,
            )
            if r_val.returncode != 0:
                sys.stderr.write(f"spirv-val failed on {name}: {r_val.stderr}\n")
                failed += 1
                continue
            if not args.emit_spvasm:
                asm_path.unlink(missing_ok=True)
            manifest.append(
                {
                    "name": name,
                    "family": fam_name,
                    "stage": stage,
                    "target_env": target_env,
                    "spv": spv_path.name,
                }
            )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(manifest)} validated stress shaders in {out_dir} (failed={failed})")
    return 0 if failed == 0 and len(manifest) >= 500 else 1


if __name__ == "__main__":
    sys.exit(main())
