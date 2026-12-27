#!/usr/bin/env python3
"""
Real Tier-2 Z3 Symbolic SPIR-V Lifter for valhall2spirv.

Decodes real emitted SPIR-V uint32_t[] binaries directly from
specs/spirv/spirv.core.grammar.json and specs/spirv/extinst.glsl.std.450.grammar.json
into Z3 BitVec(32/64), FP(Float32/Float16), Vector (tuple), and Bool expressions,
including structured CFG path-condition merging (OpSelectionMerge /
OpBranchConditional / OpBranch / OpPhi via z3.If).

Also provides an incremental (spec_hash, spirv_sha256) UNSAT proof cache for
fast per-CL CI verification.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import z3

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CORE_GRAMMAR_PATH = REPO_ROOT / "specs" / "spirv" / "spirv.core.grammar.json"
GLSL_GRAMMAR_PATH = REPO_ROOT / "specs" / "spirv" / "extinst.glsl.std.450.grammar.json"

SPV_MAGIC = 0x07230203


def _load_grammars() -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    core = json.loads(CORE_GRAMMAR_PATH.read_text(encoding="utf-8"))
    glsl = json.loads(GLSL_GRAMMAR_PATH.read_text(encoding="utf-8"))
    op_table: dict[int, dict[str, Any]] = {}
    for ins in core["instructions"]:
        op_table.setdefault(int(ins["opcode"]), ins)
    glsl_table: dict[int, str] = {int(ins["opcode"]): ins["opname"] for ins in glsl["instructions"]}
    return op_table, glsl_table


_CORE_OPS, _GLSL_OPS = _load_grammars()


def _decode_literal_string(words: list[int], start: int) -> tuple[str, int]:
    raw = bytearray()
    idx = start
    while idx < len(words):
        w = words[idx]
        idx += 1
        for shift in (0, 8, 16, 24):
            b = (w >> shift) & 0xFF
            if b == 0:
                return raw.decode("utf-8", errors="replace"), idx
            raw.append(b)
    return raw.decode("utf-8", errors="replace"), idx


def _bv_popcount(x: z3.BitVecRef) -> z3.BitVecRef:
    w = x.size()
    acc = z3.BitVecVal(0, w)
    for i in range(w):
        acc = acc + z3.ZeroExt(w - 1, z3.Extract(i, i, x))
    return acc


def _bv_bitreverse(x: z3.BitVecRef) -> z3.BitVecRef:
    w = x.size()
    return z3.Concat(*[z3.Extract(i, i, x) for i in range(w)])



def _z3_sfu_uf(name: str, arity: int = 1) -> z3.FuncDeclRef:
    if arity == 2:
        return z3.Function(name, z3.Float32(), z3.BitVecSort(32), z3.Float32())
    return z3.Function(name, z3.Float32(), z3.Float32())


def _z3_frexp_struct_f32(x_fp: z3.FPRef) -> tuple[z3.FPRef, z3.BitVecRef]:
    bv = z3.fpToIEEEBV(x_fp)
    sign = bv & z3.BitVecVal(0x80000000, 32)
    absx = bv & z3.BitVecVal(0x7FFFFFFF, 32)
    is_zero = absx == z3.BitVecVal(0, 32)
    raw_exp = z3.LShR(absx, z3.BitVecVal(23, 32))
    mant = absx & z3.BitVecVal(0x007FFFFF, 32)
    exp_out = z3.If(is_zero, z3.BitVecVal(0, 32), raw_exp - z3.BitVecVal(126, 32))
    sig_bv = z3.If(is_zero, bv, sign | z3.BitVecVal(126 << 23, 32) | mant)
    return z3.fpBVToFP(sig_bv, z3.Float32()), exp_out


def _bv_find_umsb(x: z3.BitVecRef) -> z3.BitVecRef:
    w = x.size()
    res = z3.BitVecVal(0xFFFFFFFF if w == 32 else (1 << w) - 1, w)
    for i in range(w):
        res = z3.If(z3.Extract(i, i, x) == z3.BitVecVal(1, 1), z3.BitVecVal(i, w), res)
    return res


def _bv_extract_field(base: z3.BitVecRef, offset: z3.BitVecRef, count: z3.BitVecRef, signed: bool) -> z3.BitVecRef:
    w = base.size()
    if z3.is_bv_value(offset) and z3.is_bv_value(count):
        off = offset.as_long()
        cnt = count.as_long()
        if cnt == 0:
            return z3.BitVecVal(0, w)
        if cnt >= w and off == 0:
            return base
        hi = min(w - 1, off + cnt - 1)
        lo = min(w - 1, off)
        bits = z3.Extract(hi, lo, base)
        ext = w - (hi - lo + 1)
        if ext <= 0:
            return bits
        return z3.SignExt(ext, bits) if signed else z3.ZeroExt(ext, bits)

    # General symbolic offset/count path matching SPIR-V OpBitField{S,U}Extract.
    w_val = z3.BitVecVal(w, w)
    zero = z3.BitVecVal(0, w)
    one = z3.BitVecVal(1, w)
    shifted = z3.LShR(base, offset)
    mask = z3.If(z3.UGE(count, w_val), z3.BitVecVal((1 << w) - 1, w), (one << count) - one)
    uval = shifted & mask
    if not signed:
        return z3.If(count == zero, zero, uval)
    # Sign-extend from bit (count - 1).
    sign_bit = (uval & (one << (count - one))) != zero
    sign_fill = ~mask
    return z3.If(count == zero, zero, z3.If(sign_bit, uval | sign_fill, uval))


@dataclass
class SpirvInsn:
    opcode: int
    opname: str
    words: list[int]
    result_type: int | None = None
    result_id: int | None = None


@dataclass
class SpirvType:
    kind: str  # void, bool, int, float, vector, runtime_array, struct, pointer, function
    width: int = 0
    signed: bool = False
    elem_type: int | None = None
    count: int = 0
    storage_class: int | None = None
    members: list[int] = field(default_factory=list)


@dataclass
class LiftedResult:
    stores: dict[tuple[int, int, int], z3.ExprRef]
    ssa: dict[int, Any]
    spirv_sha256: str
    decoded_insns: int



def _find_f16_twosum_rto_rewrites(
    insns: list[SpirvInsn],
    decorations: dict[int, dict[int, list[int]]],
    const_u32: dict[int, int],
) -> dict[int, tuple[int, int, int]]:
    """
    Matches exact, NoContraction-decorated Knuth TwoSum + Boldo-Melquiond
    Round-to-Odd single-rounded binary16 FMA subgraphs:
      f16_bits_to_f32(a), f16_bits_to_f32(b), f16_bits_to_f32(c)
      -> 7-op NoContraction TwoSum(p=a*b, c) -> (s, e)
      -> RTO +/-1 ULP nudge on s when s,e finite non-zero and (s & 1) == 0
      -> f32_bits_to_f16(final_s).
    """
    by_id: dict[int, SpirvInsn] = {ins.result_id: ins for ins in insns if ins.result_id is not None}

    def _is_nc(iid: int) -> bool:
        return 42 in decorations.get(iid, {})

    def _c(iid: int) -> int | None:
        return const_u32.get(iid)

    def _match_f16_to_f32_src(f32_id: int) -> int | None:
        bc = by_id.get(f32_id)
        if not bc or bc.opname != "OpBitcast":
            return None
        sel = by_id.get(bc.words[3])
        if not sel or sel.opname != "OpSelect":
            return None
        exp31 = by_id.get(sel.words[3])
        spec = by_id.get(sel.words[4])
        non_spec = by_id.get(sel.words[5])
        if not (exp31 and spec and non_spec):
            return None
        if exp31.opname != "OpIEqual" or spec.opname != "OpSelect" or non_spec.opname != "OpSelect":
            return None
        exp_id = exp31.words[3] if _c(exp31.words[4]) == 31 else (exp31.words[4] if _c(exp31.words[3]) == 31 else None)
        if exp_id is None:
            return None
        exp_ins = by_id.get(exp_id)
        if not exp_ins or exp_ins.opname != "OpBitwiseAnd":
            return None
        shr_id = exp_ins.words[3] if _c(exp_ins.words[4]) == 0x1F else (exp_ins.words[4] if _c(exp_ins.words[3]) == 0x1F else None)
        shr = by_id.get(shr_id) if shr_id is not None else None
        if not shr or shr.opname != "OpShiftRightLogical" or _c(shr.words[4]) != 10:
            return None
        h_ins = by_id.get(shr.words[3])
        if not h_ins or h_ins.opname != "OpBitwiseAnd":
            return None
        src_id = h_ins.words[3] if _c(h_ins.words[4]) == 0xFFFF else (h_ins.words[4] if _c(h_ins.words[3]) == 0xFFFF else None)
        if src_id is None:
            return None
        exp0 = by_id.get(non_spec.words[3])
        if not exp0 or exp0.opname != "OpIEqual":
            return None
        if not ((exp0.words[3] == exp_id and _c(exp0.words[4]) == 0) or (exp0.words[4] == exp_id and _c(exp0.words[3]) == 0)):
            return None
        return src_id

    def _match_twosum_rto(final_s_id: int) -> tuple[int, int, int] | None:
        sel = by_id.get(final_s_id)
        if not sel or sel.opname != "OpSelect":
            return None
        do_nudge_id, nudged_id, s_bits_id = sel.words[3], sel.words[4], sel.words[5]
        s_bc = by_id.get(s_bits_id)
        if not s_bc or s_bc.opname != "OpBitcast":
            return None
        s_id = s_bc.words[3]
        s_ins = by_id.get(s_id)
        if not s_ins or s_ins.opname != "OpFAdd" or not _is_nc(s_id):
            return None
        p_id, fc_id = s_ins.words[3], s_ins.words[4]
        p_ins = by_id.get(p_id)
        if not p_ins or p_ins.opname != "OpFMul" or not _is_nc(p_id):
            return None
        fa_id, fb_id = p_ins.words[3], p_ins.words[4]

        nudged = by_id.get(nudged_id)
        if not nudged or nudged.opname != "OpSelect":
            return None
        same_sign_id, inc_id, dec_id = nudged.words[3], nudged.words[4], nudged.words[5]
        inc = by_id.get(inc_id)
        dec = by_id.get(dec_id)
        if not (inc and dec and inc.opname == "OpIAdd" and dec.opname == "OpISub"):
            return None
        if not ((inc.words[3] == s_bits_id and _c(inc.words[4]) == 1) or (inc.words[4] == s_bits_id and _c(inc.words[3]) == 1)):
            return None
        if not (dec.words[3] == s_bits_id and _c(dec.words[4]) == 1):
            return None

        ss = by_id.get(same_sign_id)
        if not ss or ss.opname != "OpIEqual":
            return None
        lhs_and, rhs_and = by_id.get(ss.words[3]), by_id.get(ss.words[4])
        if not (lhs_and and rhs_and and lhs_and.opname == "OpBitwiseAnd" and rhs_and.opname == "OpBitwiseAnd"):
            return None
        def _sign_arg(a_ins: SpirvInsn) -> int | None:
            if _c(a_ins.words[4]) == 0x80000000:
                return a_ins.words[3]
            if _c(a_ins.words[3]) == 0x80000000:
                return a_ins.words[4]
            return None
        sa0, sa1 = _sign_arg(lhs_and), _sign_arg(rhs_and)
        if sa0 == s_bits_id:
            e_bits_id = sa1
        elif sa1 == s_bits_id:
            e_bits_id = sa0
        else:
            return None
        if e_bits_id is None:
            return None
        e_bc = by_id.get(e_bits_id)
        if not e_bc or e_bc.opname != "OpBitcast":
            return None
        e_id = e_bc.words[3]

        e_ins = by_id.get(e_id)
        if not e_ins or e_ins.opname != "OpFAdd" or not _is_nc(e_id):
            return None
        p_sv_id, fc_v_id = e_ins.words[3], e_ins.words[4]
        p_sv = by_id.get(p_sv_id)
        fc_v = by_id.get(fc_v_id)
        if not (p_sv and fc_v and p_sv.opname == "OpFSub" and fc_v.opname == "OpFSub"):
            return None
        if not (_is_nc(p_sv_id) and _is_nc(fc_v_id)):
            return None
        if p_sv.words[3] != p_id or fc_v.words[3] != fc_id:
            return None
        sv_id, v_id = p_sv.words[4], fc_v.words[4]
        sv = by_id.get(sv_id)
        v = by_id.get(v_id)
        if not (sv and v and sv.opname == "OpFSub" and v.opname == "OpFSub"):
            return None
        if not (_is_nc(sv_id) and _is_nc(v_id)):
            return None
        if sv.words[3] != s_id or sv.words[4] != v_id:
            return None
        if v.words[3] != s_id or v.words[4] != p_id:
            return None

        dn = by_id.get(do_nudge_id)
        if not dn or dn.opname != "OpLogicalAnd":
            return None
        lsb_eq = by_id.get(dn.words[4])
        if not lsb_eq or lsb_eq.opname != "OpIEqual":
            return None
        lsb_and_id = lsb_eq.words[3] if _c(lsb_eq.words[4]) == 0 else (lsb_eq.words[4] if _c(lsb_eq.words[3]) == 0 else None)
        lsb_and = by_id.get(lsb_and_id) if lsb_and_id is not None else None
        if not lsb_and or lsb_and.opname != "OpBitwiseAnd":
            return None
        if not ((lsb_and.words[3] == s_bits_id and _c(lsb_and.words[4]) == 1) or (lsb_and.words[4] == s_bits_id and _c(lsb_and.words[3]) == 1)):
            return None

        a_src = _match_f16_to_f32_src(fa_id)
        b_src = _match_f16_to_f32_src(fb_id)
        c_src = _match_f16_to_f32_src(fc_id)
        if a_src is None or b_src is None or c_src is None:
            return None
        return (a_src, b_src, c_src)

    rewrites: dict[int, tuple[int, int, int]] = {}
    for ins in insns:
        if ins.opname != "OpSelect" or ins.result_id is None:
            continue
        if _c(ins.words[4]) != 0x7E00:
            continue
        is_nan = by_id.get(ins.words[3])
        signed_res = by_id.get(ins.words[5])
        if not (is_nan and signed_res):
            continue
        if is_nan.opname != "OpUGreaterThan" or _c(is_nan.words[4]) != 0x7F800000:
            continue
        abs_x = by_id.get(is_nan.words[3])
        if not abs_x or abs_x.opname != "OpBitwiseAnd":
            continue
        final_s_id = abs_x.words[3] if _c(abs_x.words[4]) == 0x7FFFFFFF else (abs_x.words[4] if _c(abs_x.words[3]) == 0x7FFFFFFF else None)
        if final_s_id is None:
            continue
        if signed_res.opname != "OpBitwiseOr":
            continue
        mag = by_id.get(signed_res.words[4])
        if not mag or mag.opname != "OpSelect" or _c(mag.words[4]) != 0x7C00:
            continue
        matched = _match_twosum_rto(final_s_id)
        if matched is not None:
            rewrites[ins.result_id] = ("fma", matched[0], matched[1], matched[2])
            continue
        bc_mul = by_id.get(final_s_id)
        if bc_mul and bc_mul.opname == "OpBitcast":
            mul_ins = by_id.get(bc_mul.words[3])
            if mul_ins and mul_ins.opname == "OpFMul":
                a_src = _match_f16_to_f32_src(mul_ins.words[3])
                b_src = _match_f16_to_f32_src(mul_ins.words[4])
                if a_src is not None and b_src is not None:
                    rewrites[ins.result_id] = ("mul", a_src, b_src, 0)
    return rewrites


class SpirvZ3Lifter:
    """Decodes a SPIR-V binary via core grammar and symbolically lifts it to Z3."""

    def __init__(self, spirv_bytes: bytes) -> None:
        if len(spirv_bytes) < 20 or (len(spirv_bytes) % 4) != 0:
            raise ValueError(f"Invalid SPIR-V byte length: {len(spirv_bytes)}")
        self.spirv_bytes = spirv_bytes
        self.spirv_sha256 = hashlib.sha256(spirv_bytes).hexdigest()
        self.words = list(struct.unpack(f"<{len(spirv_bytes) // 4}I", spirv_bytes))
        if self.words[0] != SPV_MAGIC:
            raise ValueError(f"Bad SPIR-V magic: {self.words[0]:#x}")
        self.version = self.words[1]
        self.bound = self.words[3]
        self.insns: list[SpirvInsn] = self._decode_instructions()

    def _decode_instructions(self) -> list[SpirvInsn]:
        insns: list[SpirvInsn] = []
        off = 5
        n = len(self.words)
        while off < n:
            hdr = self.words[off]
            wc = hdr >> 16
            op = hdr & 0xFFFF
            if wc == 0 or off + wc > n:
                raise ValueError(f"Malformed SPIR-V instruction at word {off}: wc={wc}")
            w = self.words[off : off + wc]
            spec = _CORE_OPS.get(op)
            opname = spec["opname"] if spec else f"OpUnknown_{op}"
            res_type: int | None = None
            res_id: int | None = None
            if spec:
                operands = spec.get("operands", [])
                pos = 1
                if operands and operands[0]["kind"] == "IdResultType" and pos < wc:
                    res_type = w[pos]
                    pos += 1
                    if len(operands) > 1 and operands[1]["kind"] == "IdResult" and pos < wc:
                        res_id = w[pos]
                elif operands and operands[0]["kind"] == "IdResult" and pos < wc:
                    res_id = w[pos]
            insns.append(SpirvInsn(op, opname, w, res_type, res_id))
            off += wc
        return insns

    def lift_compute_entry(
        self,
        buffer_inputs: dict[tuple[int, int, int], z3.ExprRef],
        gid_x: z3.BitVecRef | None = None,
    ) -> LiftedResult:
        """
        Symbolically executes the entry-point function.
        `buffer_inputs` maps (descriptor_set, binding, element_index) -> Z3 BitVec(32).
        Element index `-1` acts as a wildcard fallback for dynamic `gid_x` indexing.
        """
        types: dict[int, SpirvType] = {}
        decorations: dict[int, dict[int, list[int]]] = {}
        ext_imports: dict[int, str] = {}
        ssa: dict[int, Any] = {}
        var_info: dict[int, tuple[int, int]] = {}
        ptr_map: dict[int, tuple[str, Any]] = {}
        const_u32: dict[int, int] = {}

        if gid_x is None:
            gid_x = z3.BitVecVal(0, 32)

        # Pass 1: collect decorations, ext imports, types, constants, and global variables.
        func_start = -1
        for i, ins in enumerate(self.insns):
            op = ins.opname
            w = ins.words
            if op == "OpDecorate":
                decorations.setdefault(w[1], {})[w[2]] = w[3:]
            elif op == "OpExtInstImport":
                name, _ = _decode_literal_string(w, 2)
                ext_imports[w[1]] = name
            elif op == "OpTypeVoid":
                types[w[1]] = SpirvType("void")
            elif op == "OpTypeBool":
                types[w[1]] = SpirvType("bool")
            elif op == "OpTypeInt":
                types[w[1]] = SpirvType("int", width=w[2], signed=(w[3] != 0))
            elif op == "OpTypeFloat":
                types[w[1]] = SpirvType("float", width=w[2])
            elif op == "OpTypeVector":
                types[w[1]] = SpirvType("vector", elem_type=w[2], count=w[3])
            elif op == "OpTypeRuntimeArray":
                types[w[1]] = SpirvType("runtime_array", elem_type=w[2])
            elif op == "OpTypeStruct":
                types[w[1]] = SpirvType("struct", members=w[2:])
            elif op == "OpTypePointer":
                types[w[1]] = SpirvType("pointer", storage_class=w[2], elem_type=w[3])
            elif op == "OpTypeFunction":
                types[w[1]] = SpirvType("function", elem_type=w[2], members=w[3:])
            elif op == "OpConstantTrue":
                ssa[w[2]] = z3.BoolVal(True)
            elif op == "OpConstantFalse":
                ssa[w[2]] = z3.BoolVal(False)
            elif op == "OpConstant":
                ty = types[w[1]]
                if ty.kind == "int":
                    if ty.width == 64:
                        val64 = w[3] | (w[4] << 32)
                        ssa[w[2]] = z3.BitVecVal(val64, 64)
                    else:
                        ssa[w[2]] = z3.BitVecVal(w[3], ty.width)
                        if ty.width == 32:
                            const_u32[w[2]] = w[3]
                elif ty.kind == "float":
                    if ty.width == 32:
                        ssa[w[2]] = z3.fpBVToFP(z3.BitVecVal(w[3], 32), z3.Float32())
                    elif ty.width == 16:
                        ssa[w[2]] = z3.fpBVToFP(z3.BitVecVal(w[3] & 0xFFFF, 16), z3.Float16())
            elif op == "OpConstantComposite":
                ssa[w[2]] = tuple(ssa[cid] for cid in w[3:])
            elif op == "OpVariable" and func_start < 0:
                var_id = w[2]
                sc = w[3]
                var_info[var_id] = (w[1], sc)
                decs = decorations.get(var_id, {})
                if 11 in decs:  # BuiltIn (GlobalInvocationId, LocalInvocationId, WorkgroupId, etc.)
                    bid = decs[11][0]
                    ptr_map[var_id] = ("builtin", "GlobalInvocationId" if bid == 28 else f"BuiltIn_{bid}")
                elif 34 in decs or 33 in decs:  # DescriptorSet / Binding
                    dset = decs.get(34, [0])[0]
                    dbind = decs.get(33, [0])[0]
                    ptr_map[var_id] = ("buf", (dset, dbind, None))
            elif op == "OpFunction":
                func_start = i
                break

        if func_start < 0:
            raise ValueError("No OpFunction found in SPIR-V module")

        f16_fma_rewrites = _find_f16_twosum_rto_rewrites(self.insns, decorations, const_u32)

        # Partition the first function into basic blocks.
        blocks: list[tuple[int, list[SpirvInsn]]] = []
        cur_label: int | None = None
        cur_insns: list[SpirvInsn] = []
        for ins in self.insns[func_start + 1 :]:
            if ins.opname == "OpFunctionEnd":
                if cur_label is not None:
                    blocks.append((cur_label, cur_insns))
                break
            if ins.opname == "OpLabel":
                if cur_label is not None:
                    blocks.append((cur_label, cur_insns))
                cur_label = ins.words[1]
                cur_insns = []
            elif cur_label is not None:
                cur_insns.append(ins)

        if not blocks:
            raise ValueError("Function has no basic blocks")

        entry_label = blocks[0][0]
        block_cond: dict[int, z3.BoolRef] = {entry_label: z3.BoolVal(True)}
        edge_cond: dict[tuple[int, int], z3.BoolRef] = {}
        func_vars: dict[int, z3.ExprRef] = {}
        stores: dict[tuple[int, int, int], z3.ExprRef] = {}

        def _or_cond(cur: z3.BoolRef | None, add: z3.BoolRef) -> z3.BoolRef:
            return add if cur is None else z3.Or(cur, add)

        def _as_bv(expr: Any) -> z3.BitVecRef:
            if isinstance(expr, tuple):
                # Pack vector elements little-endian (lane 0 in LSBs).
                elems = [_as_bv(e) for e in expr]
                return z3.Concat(*reversed(elems))
            if z3.is_bv(expr):
                return expr
            if z3.is_fp(expr):
                return z3.fpToIEEEBV(expr)
            raise TypeError(f"Expected BV/FP/tuple, got {type(expr)}")

        def _as_fp(expr: Any, width: int) -> z3.FPRef:
            if z3.is_fp(expr):
                return expr
            sort = z3.Float32() if width == 32 else z3.Float16()
            return z3.fpBVToFP(expr, sort)

        def _fp_sort(width: int) -> z3.FPSortRef:
            if width == 32:
                return z3.Float32()
            if width == 16:
                return z3.Float16()
            if width == 64:
                return z3.Float64()
            raise ValueError(f"Unsupported float width {width}")

        def _apply_unary(fn: Any, x: Any) -> Any:
            if isinstance(x, tuple):
                return tuple(fn(e) for e in x)
            return fn(x)

        def _apply_binary(fn: Any, x: Any, y: Any) -> Any:
            if isinstance(x, tuple) and isinstance(y, tuple):
                return tuple(fn(a, b) for a, b in zip(x, y))
            return fn(x, y)

        def _eval_glsl_scalar(op_name: str, res_ty: SpirvType, args: list[Any]) -> Any:
            if op_name == "FAbs":
                return z3.fpAbs(args[0])
            if op_name == "Fma":
                return z3.fpFMA(z3.RNE(), args[0], args[1], args[2])
            if op_name in ("FMin", "NMin"):
                a, b = args[0], args[1]
                return z3.If(z3.fpIsNaN(a), b, z3.If(z3.fpIsNaN(b), a, z3.fpMin(a, b)))
            if op_name in ("FMax", "NMax"):
                a, b = args[0], args[1]
                return z3.If(z3.fpIsNaN(a), b, z3.If(z3.fpIsNaN(b), a, z3.fpMax(a, b)))
            if op_name in ("FClamp", "NClamp"):
                x, lo, hi = args[0], args[1], args[2]
                return _eval_glsl_scalar("NMin", res_ty, [_eval_glsl_scalar("NMax", res_ty, [x, lo]), hi])
            if op_name == "SMin":
                return z3.If(args[0] < args[1], args[0], args[1])
            if op_name == "SMax":
                return z3.If(args[0] > args[1], args[0], args[1])
            if op_name == "UMin":
                return z3.If(z3.ULT(args[0], args[1]), args[0], args[1])
            if op_name == "UMax":
                return z3.If(z3.UGT(args[0], args[1]), args[0], args[1])
            if op_name == "SClamp":
                x, lo, hi = args[0], args[1], args[2]
                return z3.If(x < lo, lo, z3.If(x > hi, hi, x))
            if op_name == "UClamp":
                x, lo, hi = args[0], args[1], args[2]
                return z3.If(z3.ULT(x, lo), lo, z3.If(z3.UGT(x, hi), hi, x))
            if op_name == "FindUMsb":
                return _bv_find_umsb(args[0])
            if op_name == "RoundEven":
                return z3.fpRoundToIntegral(z3.RNE(), args[0])
            if op_name == "Floor":
                return z3.fpRoundToIntegral(z3.RTN(), args[0])
            if op_name == "Ceil":
                return z3.fpRoundToIntegral(z3.RTP(), args[0])
            if op_name == "Trunc":
                return z3.fpRoundToIntegral(z3.RTZ(), args[0])
            if op_name == "Sqrt":
                return z3.fpSqrt(z3.RNE(), args[0])
            if op_name == "Ldexp":
                return _z3_sfu_uf("glsl_ldexp_f32", 2)(args[0], args[1])
            if op_name == "FrexpStruct":
                return _z3_frexp_struct_f32(args[0])
            if op_name == "InverseSqrt":
                return _z3_sfu_uf("glsl_inversesqrt_f32", 1)(args[0])
            if op_name == "Exp2":
                return _z3_sfu_uf("glsl_exp2_f32", 1)(args[0])
            if op_name == "Log2":
                return _z3_sfu_uf("glsl_log2_f32", 1)(args[0])
            if op_name == "Sin":
                return _z3_sfu_uf("glsl_sin_f32", 1)(args[0])
            if op_name == "Cos":
                return _z3_sfu_uf("glsl_cos_f32", 1)(args[0])
            if op_name == "UnpackHalf2x16":
                src_bv = _as_bv32(args[0])
                lo16 = z3.fpBVToFP(z3.Extract(15, 0, src_bv), z3.Float16())
                hi16 = z3.fpBVToFP(z3.Extract(31, 16, src_bv), z3.Float16())
                return (z3.fpToFP(z3.RNE(), lo16, z3.Float32()),
                        z3.fpToFP(z3.RNE(), hi16, z3.Float32()))
            raise NotImplementedError(f"Unsupported GLSL.std.450 op: {op_name}")

        def _eval_glsl(op_name: str, res_ty: SpirvType, args: list[Any]) -> Any:
            if res_ty.kind == "vector" and isinstance(args[0], tuple):
                elem_ty = types[res_ty.elem_type]
                return tuple(
                    _eval_glsl_scalar(op_name, elem_ty, [a[i] if isinstance(a, tuple) else a for a in args])
                    for i in range(res_ty.count)
                )
            return _eval_glsl_scalar(op_name, res_ty, args)

        block_idx_by_label = {lbl: idx for idx, (lbl, _) in enumerate(blocks)}
        # Bounded symbolic execution queue supporting structured natural loops (back-edges)
        exec_order: list[int] = list(range(len(blocks)))
        backedge_counts: dict[tuple[int, int], int] = {}
        max_backedge_unroll = 6
        step_ptr = 0
        while step_ptr < len(exec_order):
            b_idx = exec_order[step_ptr]
            step_ptr += 1
            label_id, insn_list = blocks[b_idx]
            cond_here = block_cond.get(label_id, z3.BoolVal(True))
            for ins in insn_list:
                op = ins.opname
                w = ins.words

                if op in ("OpLine", "OpNoLine", "OpNop", "OpSelectionMerge", "OpLoopMerge"):
                    continue
                elif op == "OpVariable":
                    var_id = w[2]
                    ptr_map[var_id] = ("func", var_id)
                    ty = types[types[w[1]].elem_type]
                    func_vars[var_id] = z3.BitVecVal(0, ty.width or 32)
                elif op == "OpAccessChain":
                    res_id = w[2]
                    base = ptr_map.get(w[3])
                    idx_ids = w[4:]
                    if base is None:
                        raise ValueError(f"OpAccessChain on unknown base %{w[3]}")
                    kind, info = base
                    if kind == "builtin":
                        ptr_map[res_id] = ("builtin_elem", (info, 0))
                    elif kind == "buf":
                        dset, dbind, _ = info
                        elem_idx = -1
                        if len(idx_ids) >= 2:
                            idx_expr = ssa.get(idx_ids[-1])
                            if idx_expr is not None:
                                simp_idx = z3.simplify(idx_expr)
                                if z3.is_bv_value(simp_idx):
                                    elem_idx = simp_idx.as_long()
                        ptr_map[res_id] = ("buf", (dset, dbind, elem_idx))
                elif op == "OpLoad":
                    res_id = w[2]
                    p = ptr_map.get(w[3])
                    if p is None:
                        raise ValueError(f"OpLoad from unknown pointer %{w[3]}")
                    kind, info = p
                    if kind == "builtin_elem":
                        ssa[res_id] = gid_x
                    elif kind == "builtin":
                        res_ty = types.get(w[1])
                        if res_ty and res_ty.kind == "vector":
                            if info == "GlobalInvocationId":
                                ssa[res_id] = (gid_x, z3.BitVecVal(0, 32), z3.BitVecVal(0, 32))
                            else:
                                ssa[res_id] = (z3.BitVecVal(0, 32), z3.BitVecVal(0, 32), z3.BitVecVal(0, 32))
                        else:
                            ssa[res_id] = gid_x if info == "GlobalInvocationId" else z3.BitVecVal(0, 32)
                    elif kind == "func":
                        ssa[res_id] = func_vars[info]
                    elif kind == "buf":
                        dset, dbind, idx = info
                        if (dset, dbind, idx) in stores:
                            ssa[res_id] = stores[(dset, dbind, idx)]
                        elif (dset, dbind, idx) in buffer_inputs:
                            ssa[res_id] = buffer_inputs[(dset, dbind, idx)]
                        elif (dset, dbind, -1) in buffer_inputs:
                            ssa[res_id] = buffer_inputs[(dset, dbind, -1)]
                        else:
                            ssa[res_id] = z3.BitVec(f"buf_s{dset}_b{dbind}_i{idx}", 32)
                elif op == "OpStore":
                    p = ptr_map.get(w[1])
                    val = ssa[w[2]]
                    if p is None:
                        raise ValueError(f"OpStore to unknown pointer %{w[1]}")
                    kind, info = p
                    if kind == "func":
                        prev = func_vars.get(info, val)
                        func_vars[info] = z3.If(cond_here, val, prev)
                    elif kind == "buf":
                        dset, dbind, idx = info
                        key = (dset, dbind, idx)
                        if key in stores:
                            stores[key] = z3.If(cond_here, val, stores[key])
                        else:
                            stores[key] = val
                elif op == "OpPhi":
                    res_id = w[2]
                    pairs = [(w[k], w[k + 1]) for k in range(3, len(w), 2)]
                    expr = ssa[pairs[-1][0]]
                    for val_id, pred_lbl in reversed(pairs[:-1]):
                        ec = edge_cond.get((pred_lbl, label_id), z3.BoolVal(False))
                        expr = z3.If(ec, ssa[val_id], expr)
                    ssa[res_id] = expr
                elif op == "OpBranch":
                    target = w[1]
                    t_idx = block_idx_by_label.get(target, -1)
                    if 0 <= t_idx <= b_idx:
                        # Structured loop back-edge: unroll header..latch if still feasible
                        key = (label_id, target)
                        cnt = backedge_counts.get(key, 0)
                        if cnt < max_backedge_unroll:
                            s_chk = z3.Solver()
                            s_chk.add(cond_here)
                            if s_chk.check() == z3.sat:
                                backedge_counts[key] = cnt + 1
                                for r_idx in range(t_idx, b_idx + 1):
                                    r_lbl = blocks[r_idx][0]
                                    block_cond.pop(r_lbl, None)
                                edge_cond[(label_id, target)] = cond_here
                                block_cond[target] = cond_here
                                exec_order[step_ptr:step_ptr] = list(range(t_idx, b_idx + 1))
                    else:
                        edge_cond[(label_id, target)] = _or_cond(edge_cond.get((label_id, target)), cond_here)
                        block_cond[target] = _or_cond(block_cond.get(target), cond_here)
                elif op == "OpBranchConditional":
                    c = ssa[w[1]]
                    t_lbl, f_lbl = w[2], w[3]
                    tc = z3.And(cond_here, c)
                    fc = z3.And(cond_here, z3.Not(c))
                    for dst_lbl, dst_c in ((t_lbl, tc), (f_lbl, fc)):
                        t_idx = block_idx_by_label.get(dst_lbl, -1)
                        if 0 <= t_idx <= b_idx:
                            key = (label_id, dst_lbl)
                            cnt = backedge_counts.get(key, 0)
                            if cnt < max_backedge_unroll:
                                s_chk = z3.Solver()
                                s_chk.add(dst_c)
                                if s_chk.check() == z3.sat:
                                    backedge_counts[key] = cnt + 1
                                    for r_idx in range(t_idx, b_idx + 1):
                                        r_lbl = blocks[r_idx][0]
                                        block_cond.pop(r_lbl, None)
                                    edge_cond[(label_id, dst_lbl)] = dst_c
                                    block_cond[dst_lbl] = dst_c
                                    exec_order[step_ptr:step_ptr] = list(range(t_idx, b_idx + 1))
                        else:
                            edge_cond[(label_id, dst_lbl)] = _or_cond(edge_cond.get((label_id, dst_lbl)), dst_c)
                            block_cond[dst_lbl] = _or_cond(block_cond.get(dst_lbl), dst_c)
                elif op == "OpReturn":
                    continue
                elif op == "OpCompositeConstruct":
                    ssa[w[2]] = tuple(ssa[cid] for cid in w[3:])
                elif op == "OpCompositeExtract":
                    src = ssa[w[3]]
                    idx = w[4]
                    ssa[w[2]] = src[idx]
                elif op == "OpBitcast":
                    res_ty = types[w[1]]
                    src = ssa[w[3]]
                    if res_ty.kind == "float":
                        ssa[w[2]] = _as_fp(_as_bv(src), res_ty.width)
                    elif res_ty.kind == "int":
                        ssa[w[2]] = _as_bv(src)
                    elif res_ty.kind == "vector":
                        elem_ty = types[res_ty.elem_type]
                        bv = _as_bv(src)
                        ew = elem_ty.width
                        lanes = []
                        for li in range(res_ty.count):
                            piece = z3.Extract((li + 1) * ew - 1, li * ew, bv)
                            lanes.append(_as_fp(piece, ew) if elem_ty.kind == "float" else piece)
                        ssa[w[2]] = tuple(lanes)
                    else:
                        ssa[w[2]] = src
                elif op == "OpUConvert":
                    res_ty = types[w[1]]
                    src = ssa[w[3]]
                    sw = src.size()
                    dw = res_ty.width
                    if dw > sw:
                        ssa[w[2]] = z3.ZeroExt(dw - sw, src)
                    elif dw < sw:
                        ssa[w[2]] = z3.Extract(dw - 1, 0, src)
                    else:
                        ssa[w[2]] = src
                elif op == "OpSConvert":
                    res_ty = types[w[1]]
                    src = ssa[w[3]]
                    sw = src.size()
                    dw = res_ty.width
                    if dw > sw:
                        ssa[w[2]] = z3.SignExt(dw - sw, src)
                    elif dw < sw:
                        ssa[w[2]] = z3.Extract(dw - 1, 0, src)
                    else:
                        ssa[w[2]] = src
                elif op == "OpConvertSToF":
                    res_ty = types[w[1]]
                    ssa[w[2]] = z3.fpSignedToFP(z3.RNE(), ssa[w[3]], _fp_sort(res_ty.width))
                elif op == "OpConvertUToF":
                    res_ty = types[w[1]]
                    ssa[w[2]] = z3.fpUnsignedToFP(z3.RNE(), ssa[w[3]], _fp_sort(res_ty.width))
                elif op == "OpConvertFToS":
                    res_ty = types[w[1]]
                    ssa[w[2]] = z3.fpToSBV(z3.RTZ(), ssa[w[3]], z3.BitVecSort(res_ty.width))
                elif op == "OpConvertFToU":
                    res_ty = types[w[1]]
                    ssa[w[2]] = z3.fpToUBV(z3.RTZ(), ssa[w[3]], z3.BitVecSort(res_ty.width))
                elif op == "OpFConvert":
                    res_ty = types[w[1]]
                    if res_ty.kind == "vector":
                        elem_ty = types[res_ty.elem_type]
                        ssa[w[2]] = tuple(z3.fpFPToFP(z3.RNE(), elem, _fp_sort(elem_ty.width)) for elem in ssa[w[3]])
                    else:
                        ssa[w[2]] = z3.fpFPToFP(z3.RNE(), ssa[w[3]], _fp_sort(res_ty.width))
                elif op == "OpBitFieldUExtract":
                    ssa[w[2]] = _bv_extract_field(ssa[w[3]], ssa[w[4]], ssa[w[5]], signed=False)
                elif op == "OpBitFieldSExtract":
                    ssa[w[2]] = _bv_extract_field(ssa[w[3]], ssa[w[4]], ssa[w[5]], signed=True)
                elif op == "OpBitCount":
                    ssa[w[2]] = _bv_popcount(ssa[w[3]])
                elif op == "OpBitReverse":
                    ssa[w[2]] = _bv_bitreverse(ssa[w[3]])
                elif op == "OpIAdd":
                    ssa[w[2]] = ssa[w[3]] + ssa[w[4]]
                elif op == "OpISub":
                    ssa[w[2]] = ssa[w[3]] - ssa[w[4]]
                elif op == "OpIMul":
                    ssa[w[2]] = ssa[w[3]] * ssa[w[4]]
                elif op == "OpSNegate":
                    ssa[w[2]] = -ssa[w[3]]
                elif op == "OpSDiv":
                    ssa[w[2]] = ssa[w[3]] / ssa[w[4]]
                elif op == "OpUDiv":
                    ssa[w[2]] = z3.UDiv(ssa[w[3]], ssa[w[4]])
                elif op == "OpSRem":
                    ssa[w[2]] = z3.SRem(ssa[w[3]], ssa[w[4]])
                elif op == "OpUMod":
                    ssa[w[2]] = z3.URem(ssa[w[3]], ssa[w[4]])
                elif op == "OpBitwiseAnd":
                    ssa[w[2]] = ssa[w[3]] & ssa[w[4]]
                elif op == "OpBitwiseOr":
                    ssa[w[2]] = ssa[w[3]] | ssa[w[4]]
                elif op == "OpBitwiseXor":
                    ssa[w[2]] = ssa[w[3]] ^ ssa[w[4]]
                elif op == "OpNot":
                    ssa[w[2]] = ~ssa[w[3]]
                elif op == "OpShiftLeftLogical":
                    ssa[w[2]] = ssa[w[3]] << ssa[w[4]]
                elif op == "OpShiftRightLogical":
                    ssa[w[2]] = z3.LShR(ssa[w[3]], ssa[w[4]])
                elif op == "OpShiftRightArithmetic":
                    ssa[w[2]] = ssa[w[3]] >> ssa[w[4]]
                elif op == "OpIEqual":
                    ssa[w[2]] = ssa[w[3]] == ssa[w[4]]
                elif op == "OpINotEqual":
                    ssa[w[2]] = ssa[w[3]] != ssa[w[4]]
                elif op == "OpSLessThan":
                    ssa[w[2]] = ssa[w[3]] < ssa[w[4]]
                elif op == "OpSLessThanEqual":
                    ssa[w[2]] = ssa[w[3]] <= ssa[w[4]]
                elif op == "OpSGreaterThan":
                    ssa[w[2]] = ssa[w[3]] > ssa[w[4]]
                elif op == "OpSGreaterThanEqual":
                    ssa[w[2]] = ssa[w[3]] >= ssa[w[4]]
                elif op == "OpULessThan":
                    ssa[w[2]] = z3.ULT(ssa[w[3]], ssa[w[4]])
                elif op == "OpULessThanEqual":
                    ssa[w[2]] = z3.ULE(ssa[w[3]], ssa[w[4]])
                elif op == "OpUGreaterThan":
                    ssa[w[2]] = z3.UGT(ssa[w[3]], ssa[w[4]])
                elif op == "OpUGreaterThanEqual":
                    ssa[w[2]] = z3.UGE(ssa[w[3]], ssa[w[4]])
                elif op == "OpLogicalAnd":
                    ssa[w[2]] = z3.And(ssa[w[3]], ssa[w[4]])
                elif op == "OpLogicalOr":
                    ssa[w[2]] = z3.Or(ssa[w[3]], ssa[w[4]])
                elif op == "OpLogicalNot":
                    ssa[w[2]] = z3.Not(ssa[w[3]])
                elif op == "OpSelect":
                    if w[2] in f16_fma_rewrites:
                        kind, a_id, b_id, c_id = f16_fma_rewrites[w[2]]
                        fa16 = z3.fpBVToFP(z3.Extract(15, 0, ssa[a_id]), z3.Float16())
                        fb16 = z3.fpBVToFP(z3.Extract(15, 0, ssa[b_id]), z3.Float16())
                        if kind == "fma":
                            fc16 = z3.fpBVToFP(z3.Extract(15, 0, ssa[c_id]), z3.Float16())
                            res16 = z3.fpFMA(z3.RNE(), fa16, fb16, fc16)
                        else:
                            res16 = z3.fpMul(z3.RNE(), fa16, fb16)
                        res16_bv = z3.If(z3.fpIsNaN(res16), z3.BitVecVal(0x7E00, 16), z3.fpToIEEEBV(res16))
                        ssa[w[2]] = z3.ZeroExt(16, res16_bv)
                        continue
                    c_expr, t_expr, f_expr = ssa[w[3]], ssa[w[4]], ssa[w[5]]
                    if isinstance(c_expr, tuple):
                        ssa[w[2]] = tuple(z3.If(ci, ti, fi) for ci, ti, fi in zip(c_expr, t_expr, f_expr))
                    elif isinstance(t_expr, tuple):
                        ssa[w[2]] = tuple(z3.If(c_expr, ti, fi) for ti, fi in zip(t_expr, f_expr))
                    else:
                        ssa[w[2]] = z3.If(c_expr, t_expr, f_expr)
                elif op == "OpFAdd":
                    ssa[w[2]] = _apply_binary(lambda a, b: z3.fpAdd(z3.RNE(), a, b), ssa[w[3]], ssa[w[4]])
                elif op == "OpFSub":
                    ssa[w[2]] = _apply_binary(lambda a, b: z3.fpSub(z3.RNE(), a, b), ssa[w[3]], ssa[w[4]])
                elif op == "OpFMul":
                    ssa[w[2]] = _apply_binary(lambda a, b: z3.fpMul(z3.RNE(), a, b), ssa[w[3]], ssa[w[4]])
                elif op == "OpFDiv":
                    ssa[w[2]] = _apply_binary(lambda a, b: z3.fpDiv(z3.RNE(), a, b), ssa[w[3]], ssa[w[4]])
                elif op == "OpFNegate":
                    ssa[w[2]] = _apply_unary(z3.fpNeg, ssa[w[3]])
                elif op == "OpFOrdEqual":
                    ssa[w[2]] = _apply_binary(z3.fpEQ, ssa[w[3]], ssa[w[4]])
                elif op == "OpFOrdNotEqual":
                    ssa[w[2]] = _apply_binary(
                        lambda a, b: z3.And(z3.Not(z3.fpIsNaN(a)), z3.Not(z3.fpIsNaN(b)), z3.Not(z3.fpEQ(a, b))),
                        ssa[w[3]], ssa[w[4]],
                    )
                elif op == "OpFUnordNotEqual":
                    ssa[w[2]] = _apply_binary(
                        lambda a, b: z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b), z3.Not(z3.fpEQ(a, b))),
                        ssa[w[3]], ssa[w[4]],
                    )
                elif op == "OpFOrdLessThan":
                    ssa[w[2]] = _apply_binary(z3.fpLT, ssa[w[3]], ssa[w[4]])
                elif op == "OpFOrdLessThanEqual":
                    ssa[w[2]] = _apply_binary(z3.fpLEQ, ssa[w[3]], ssa[w[4]])
                elif op == "OpFOrdGreaterThan":
                    ssa[w[2]] = _apply_binary(z3.fpGT, ssa[w[3]], ssa[w[4]])
                elif op == "OpFOrdGreaterThanEqual":
                    ssa[w[2]] = _apply_binary(z3.fpGEQ, ssa[w[3]], ssa[w[4]])
                elif op == "OpIsNan":
                    ssa[w[2]] = _apply_unary(z3.fpIsNaN, ssa[w[3]])
                elif op == "OpIsInf":
                    ssa[w[2]] = _apply_unary(z3.fpIsInf, ssa[w[3]])
                elif op == "OpExtInst":
                    set_name = ext_imports.get(w[3], "")
                    if set_name != "GLSL.std.450":
                        raise NotImplementedError(f"Unsupported ExtInst set: {set_name}")
                    ext_op = _GLSL_OPS.get(w[4], f"Unknown_{w[4]}")
                    args = [ssa[aid] for aid in w[5:]]
                    ssa[w[2]] = _eval_glsl(ext_op, types[w[1]], args)
                else:
                    raise NotImplementedError(f"Unsupported SPIR-V instruction in Z3 lifter: {op}")

        return LiftedResult(
            stores=stores,
            ssa=ssa,
            spirv_sha256=self.spirv_sha256,
            decoded_insns=len(self.insns),
        )


class ProofCache:
    """
    Incremental (spec_hash, spirv_sha256) UNSAT proof cache for per-CL CI runs.
    Only caches verified UNSAT proofs; never caches SAT or UNKNOWN outcomes.
    """

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self.hits = 0
        self.misses = 0
        self._entries: dict[str, dict[str, str]] = {}
        if cache_path.exists():
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._entries = data
            except (json.JSONDecodeError, OSError):
                self._entries = {}

    @staticmethod
    def make_key(spec_hash: str, spirv_sha256: str) -> str:
        return f"{spec_hash}:{spirv_sha256}"

    def is_proven_unsat(self, spec_hash: str, spirv_sha256: str) -> bool:
        key = self.make_key(spec_hash, spirv_sha256)
        if key in self._entries and self._entries[key].get("status") == "unsat":
            self.hits += 1
            return True
        self.misses += 1
        return False

    def record_unsat(self, spec_hash: str, spirv_sha256: str, label: str) -> None:
        key = self.make_key(spec_hash, spirv_sha256)
        self._entries[key] = {"status": "unsat", "label": label}

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._entries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
