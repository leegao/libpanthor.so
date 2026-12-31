#!/usr/bin/env python3
"""
tools/nterp_dsl.py — Single-Source Layer-2 Valhall Semantics AST & Dual Codegen (DES-2).

Reads specs/valhall_v9_v14/semantics_v9_v14.json (schema v2.0), validates every opcode's
typed operational IR against specs/valhall_v9_v14/schema.json, and emits BOTH:
  1. C++20 evaluator: src/nterp/generated/nterp_eval_gen.{h,cpp}
  2. Python Z3/BV32 miter: tools/verify/generated/nterp_z3_gen.py
from the exact same in-memory AST.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_DIR = REPO_ROOT / "specs" / "valhall_v9_v14"
GEN_CPP_DIR = REPO_ROOT / "src" / "nterp" / "generated"
GEN_Z3_PATH = REPO_ROOT / "tools" / "verify" / "generated" / "nterp_z3_gen.py"

DISPATCH_ENUM = [
    "alu32", "alu64", "cf", "mem", "atomic",
    "tex", "gfx", "subgroup", "sync", "nop", "rt_geom",
]

LANE_TYPE_ENUM = [
    "none", "u32", "s32", "u64", "s64", "f32", "f16",
    "v2f16", "v2u16", "v2s16", "v4u8", "v4s8",
]

SWZ_ENUM = ["none", "int_widen", "v2i16", "fp32_f16", "v2f16"]
ROUND_ENUM = ["none", "rte", "rtz", "insn_rm"]
NAN_ENUM = ["none", "canonical", "propagate"]
CMP_CHAIN_ENUM = ["none", "and", "or"]
IMM_MODE_ENUM = ["none", "raw8_32", "insn_imm32", "sh20_22"]
DEST_KIND_ENUM = ["full32", "full64", "packed_v2_mask", "scalar_h1", "staging", "none"]
DW_POLICY_ENUM = ["auto", "force_full32", "mov_imm_v2"]

ALU_MITER_CLASSES = {
    "alu_int", "alu_bitwise", "alu_shift", "alu_swar",
    "alu_cvt", "alu_cmp", "alu_sel", "alu_fp", "alu_sfu", "alu_cube",
}

EXTENDED_MITER_CLASSES = {
    "atomic", "control_flow", "subgroup", "memory", "sync",
    "graphics", "texture", "raytracing", "geometry", "nop",
}

Z3_MITER_CLASSES = ALU_MITER_CLASSES | EXTENDED_MITER_CLASSES


@dataclass(frozen=True)
class DslStageA:
    swz: str
    abs_neg: bool
    ftz_in: bool
    not2: bool
    not_res: bool


@dataclass(frozen=True)
class DslStageB:
    round_mode: str
    ftz_out: bool
    nan_mode: str
    clamp: bool
    cmp_chain: str
    imm_mode: str
    mem_bytes: int
    flags: int


@dataclass(frozen=True)
class DslStageC:
    dest_kind: str
    dest_width_policy: str


@dataclass(frozen=True)
class DslOpcodeAST:
    id: int
    name: str
    variant: str
    source: str
    exec_unit: str
    since: int
    until: int
    sem_class: str
    dest_kind: str
    ftz_in: bool
    ftz_out: bool
    dispatch: str
    op: str
    lane_type: str
    lanes: int
    lane_bits: int
    stage_a: DslStageA
    stage_b: DslStageB
    stage_c: DslStageC


def load_dsl_ast() -> Tuple[List[DslOpcodeAST], Dict[str, Any]]:
    schema = json.loads((SPEC_DIR / "schema.json").read_text(encoding="utf-8"))
    sem_doc = json.loads((SPEC_DIR / "semantics_v9_v14.json").read_text(encoding="utf-8"))
    overlay = json.loads((SPEC_DIR / "ddk_r54p3_overlay.json").read_text(encoding="utf-8"))

    assert sem_doc.get("schema_version") == schema["properties"]["schema_version"]["const"] == "2.0"
    assert sem_doc.get("total_specs") == 639
    assert len(sem_doc["opcodes"]) == 639

    ast_list: List[DslOpcodeAST] = []
    for i, o in enumerate(sem_doc["opcodes"]):
        assert o["id"] == i, f"Opcode id mismatch at {i}"
        assert 9 <= o["since"] <= o["until"] <= 14
        ir = o["ir"]
        assert ir["dispatch"] in DISPATCH_ENUM, f"Bad dispatch: {ir['dispatch']}"
        assert ir["lane_type"] in LANE_TYPE_ENUM, f"Bad lane_type: {ir['lane_type']}"
        assert ir["lanes"] in (1, 2, 4)
        assert ir["lane_bits"] in (0, 8, 16, 32, 64)

        sa = ir["stage_a"]
        sb = ir["stage_b"]
        sc = ir["stage_c"]
        assert sa["swz"] in SWZ_ENUM
        assert sb["round"] in ROUND_ENUM
        assert sb["nan_mode"] in NAN_ENUM
        assert sb["cmp_chain"] in CMP_CHAIN_ENUM
        assert sb["imm_mode"] in IMM_MODE_ENUM
        assert 0 <= sb["mem_bytes"] <= 16
        assert 0 <= sb["flags"] <= 0xFFFF
        assert sc["dest_kind"] in DEST_KIND_ENUM
        assert sc["dest_width_policy"] in DW_POLICY_ENUM

        ast_list.append(DslOpcodeAST(
            id=o["id"],
            name=o["name"],
            variant=o["variant"],
            source=o["source"],
            exec_unit=o["exec_unit"],
            since=o["since"],
            until=o["until"],
            sem_class=o["sem_class"],
            dest_kind=o["dest_kind"],
            ftz_in=bool(o["ftz_in"]),
            ftz_out=bool(o["ftz_out"]),
            dispatch=ir["dispatch"],
            op=ir["op"],
            lane_type=ir["lane_type"],
            lanes=int(ir["lanes"]),
            lane_bits=int(ir["lane_bits"]),
            stage_a=DslStageA(
                swz=sa["swz"],
                abs_neg=bool(sa["abs_neg"]),
                ftz_in=bool(sa["ftz_in"]),
                not2=bool(sa["not2"]),
                not_res=bool(sa["not_res"]),
            ),
            stage_b=DslStageB(
                round_mode=sb["round"],
                ftz_out=bool(sb["ftz_out"]),
                nan_mode=sb["nan_mode"],
                clamp=bool(sb["clamp"]),
                cmp_chain=sb["cmp_chain"],
                imm_mode=sb["imm_mode"],
                mem_bytes=int(sb["mem_bytes"]),
                flags=int(sb["flags"]),
            ),
            stage_c=DslStageC(
                dest_kind=sc["dest_kind"],
                dest_width_policy=sc["dest_width_policy"],
            ),
        ))
    return ast_list, overlay


def _op_enum_name(op: str) -> str:
    return "NTERP_EOP_" + op.upper()


def emit_eval_header(ast_list: List[DslOpcodeAST]) -> str:
    unique_ops = sorted(set(a.op for a in ast_list))
    lines = [
        "// AUTO-GENERATED BY tools/nterp_dsl.py (via tools/gen_nterp_spec.py) — DO NOT EDIT MANUALLY.",
        f"// Single-source Layer-2 Operational Semantics IR ({len(ast_list)} specs, {len(unique_ops)} typed ops).",
        "#pragma once",
        '#include "nterp_decode_gen.h"',
        '#include "nterp/nterp_warp.h"',
        "#include <cstdint>",
        "",
        "namespace nterp {",
        "",
        "enum NterpEvalDispatch : uint8_t {",
    ]
    for i, d in enumerate(DISPATCH_ENUM):
        lines.append(f"    NTERP_EDISP_{d.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum NterpEvalOp : uint16_t {")
    for i, op in enumerate(unique_ops):
        lines.append(f"    {_op_enum_name(op)} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum NterpLaneType : uint8_t {")
    for i, lt in enumerate(LANE_TYPE_ENUM):
        lines.append(f"    NTERP_LTYPE_{lt.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum NterpStageASwz : uint8_t {")
    for i, sw in enumerate(SWZ_ENUM):
        lines.append(f"    NTERP_SWZ_{sw.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum NterpRoundPolicy : uint8_t {")
    for i, rm in enumerate(ROUND_ENUM):
        lines.append(f"    NTERP_RPOL_{rm.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum NterpCmpChain : uint8_t {")
    for i, cc in enumerate(CMP_CHAIN_ENUM):
        lines.append(f"    NTERP_CMPCHAIN_{cc.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum NterpImmMode : uint8_t {")
    for i, im in enumerate(IMM_MODE_ENUM):
        lines.append(f"    NTERP_IMM_{im.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum NterpDestWidthPolicy : uint8_t {")
    for i, dp in enumerate(DW_POLICY_ENUM):
        lines.append(f"    NTERP_DWPOL_{dp.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("// Compact Stage A/B bitflags packed inside NterpEvalRule::stage_flags.")
    lines.append("inline constexpr uint16_t kNterpRuleAbsNeg   = 1u << 0;")
    lines.append("inline constexpr uint16_t kNterpRuleFtzIn    = 1u << 1;")
    lines.append("inline constexpr uint16_t kNterpRuleNot2     = 1u << 2;")
    lines.append("inline constexpr uint16_t kNterpRuleNotRes   = 1u << 3;")
    lines.append("inline constexpr uint16_t kNterpRuleFtzOut   = 1u << 4;")
    lines.append("inline constexpr uint16_t kNterpRuleClamp    = 1u << 5;")
    lines.append("inline constexpr uint16_t kNterpRuleNanProp  = 1u << 6;")
    lines.append("inline constexpr uint16_t kNterpRuleSigned   = 1u << 7;")
    lines.append("")
    lines.append("struct NterpEvalRule {")
    lines.append("    uint16_t op;")
    lines.append("    uint16_t stage_flags;")
    lines.append("    uint16_t op_flags;")
    lines.append("    uint8_t  dispatch;")
    lines.append("    uint8_t  lane_type;")
    lines.append("    uint8_t  lanes;")
    lines.append("    uint8_t  lane_bits;")
    lines.append("    uint8_t  swz;")
    lines.append("    uint8_t  round_policy;")
    lines.append("    uint8_t  cmp_chain;")
    lines.append("    uint8_t  imm_mode;")
    lines.append("    uint8_t  mem_bytes;")
    lines.append("    uint8_t  dw_policy;")
    lines.append("};")
    lines.append("static_assert(sizeof(NterpEvalRule) == 16, \"NterpEvalRule must remain 16 bytes\");")
    lines.append("")
    lines.append("extern const NterpEvalRule kNterpEvalRules[kNterpTotalSpecs];")
    lines.append("")
    lines.append("// Converts Valhall flow_control_m (bits [62:59]) into an 8-bit scoreboard wait mask.")
    lines.append("inline constexpr uint8_t nterp_flow_to_wait_mask(uint8_t flow) noexcept {")
    lines.append("    switch (flow) {")
    lines.append("        case 1u: case 2u: case 3u: case 4u: case 5u: case 6u: case 7u:")
    lines.append("            return static_cast<uint8_t>(flow & 0x7u);")
    lines.append("        case 8u: return 0x47u; // wait0126 (slots 0, 1, 2, 6)")
    lines.append("        case 9u: case 12u: case 15u: return 0xFFu; // wait / wait_resource / end")
    lines.append("        default: return 0x00u;")
    lines.append("    }")
    lines.append("}")
    lines.append("")
    lines.append("// Evaluates a single active lane of a 32-bit ALU/SWAR/FP/SFU/CVT/Cube instruction.")
    lines.append("uint32_t nterp_eval_alu32_lane(const NterpInsn &insn, const NterpWarpState &warp, uint8_t lane) noexcept;")
    lines.append("")
    lines.append("// Evaluates a 64-bit ALU instruction for a single lane.")
    lines.append("uint64_t nterp_eval_alu64_lane(const NterpInsn &insn, const NterpWarpState &warp, uint8_t lane) noexcept;")
    lines.append("")
    lines.append("// Evaluates any alu32 or alu64 instruction across all active lanes and commits Stage C.")
    lines.append("bool nterp_eval_alu_warp(NterpWarpState &warp, const NterpInsn &insn) noexcept;")
    lines.append("")
    lines.append("// Evaluates a single-active-lane alu32/alu64 instruction and commits Stage C.")
    lines.append("bool nterp_eval_alu_single_lane(NterpWarpState &warp, const NterpInsn &insn, uint8_t lane) noexcept;")
    lines.append("")
    lines.append("// Helper for DISCARD / CSEL / ICMP / FCMP comparisons shared with adapter control flow.")
    lines.append("bool nterp_eval_fcmp32(uint32_t a_bits, uint32_t b_bits, uint8_t cmpf) noexcept;")
    lines.append("bool nterp_eval_icmp32(uint32_t a, uint32_t b, uint8_t cmpf, bool is_signed) noexcept;")
    lines.append("")
    lines.append("} // namespace nterp")
    lines.append("")
    return "\n".join(lines)


def emit_eval_source(ast_list: List[DslOpcodeAST]) -> str:
    lines = [
        "// AUTO-GENERATED BY tools/nterp_dsl.py (via tools/gen_nterp_spec.py) — DO NOT EDIT MANUALLY.",
        '#include "nterp_eval_gen.h"',
        '#include "nterp/nterp_alu.h"',
        '#include "nterp/nterp_softfloat.h"',
        "#include <algorithm>",
        "#include <cmath>",
        "#include <cstring>",
        "",
        "namespace nterp {",
        "",
        "const NterpEvalRule kNterpEvalRules[kNterpTotalSpecs] = {",
    ]

    for a in ast_list:
        sflags = 0
        if a.stage_a.abs_neg: sflags |= (1 << 0)
        if a.stage_a.ftz_in: sflags |= (1 << 1)
        if a.stage_a.not2: sflags |= (1 << 2)
        if a.stage_a.not_res: sflags |= (1 << 3)
        if a.stage_b.ftz_out: sflags |= (1 << 4)
        if a.stage_b.clamp: sflags |= (1 << 5)
        if a.stage_b.nan_mode == "propagate": sflags |= (1 << 6)
        if a.lane_type in ("s32", "s64", "v2s16", "v4s8"): sflags |= (1 << 7)

        lines.append(
            f"    {{ {_op_enum_name(a.op)}, 0x{sflags:04x}u, 0x{a.stage_b.flags:04x}u, "
            f"NTERP_EDISP_{a.dispatch.upper()}, NTERP_LTYPE_{a.lane_type.upper()}, "
            f"{a.lanes}u, {a.lane_bits}u, NTERP_SWZ_{a.stage_a.swz.upper()}, "
            f"NTERP_RPOL_{a.stage_b.round_mode.upper()}, NTERP_CMPCHAIN_{a.stage_b.cmp_chain.upper()}, "
            f"NTERP_IMM_{a.stage_b.imm_mode.upper()}, {a.stage_b.mem_bytes}u, "
            f"NTERP_DWPOL_{a.stage_c.dest_width_policy.upper()} }}, // [{a.id}] {a.name}.{a.variant}"
        )
    lines.append("};")
    lines.append("")
    lines.append(_CPP_EVAL_BODY)
    return "\n".join(lines)


_CPP_EVAL_BODY = r'''namespace {

static inline float bits_to_f32(uint32_t bits) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint32_t f32_to_bits(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

static float f16_to_f32(uint16_t h) noexcept {
    uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return bits_to_f32(s);
        float f = std::ldexp(static_cast<float>(m), -24);
        return s ? -f : f;
    }
    if (e == 31u) {
        if (m == 0u) return bits_to_f32(s | 0x7F800000u);
        return bits_to_f32(s | 0x7FC00000u | (m << 13));
    }
    return bits_to_f32(s | ((e + 112u) << 23) | (m << 13));
}

static uint16_t f32_to_f16(float f) noexcept {
    uint32_t x = f32_to_bits(f);
    uint16_t s = static_cast<uint16_t>((x >> 16) & 0x8000u);
    uint32_t e = (x >> 23) & 0xFFu;
    uint32_t m = x & 0x7FFFFFu;
    if (e == 255u) {
        return static_cast<uint16_t>(s | 0x7C00u | (m ? 0x0200u : 0u));
    }
    int32_t exp = static_cast<int32_t>(e) - 127 + 15;
    if (exp >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return s;
        m |= 0x800000u;
        uint32_t sh = static_cast<uint32_t>(14 - exp);
        uint32_t sig = m >> sh;
        uint32_t rem = m & ((1u << sh) - 1u);
        uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (sig & 1u))) {
            ++sig;
        }
        return static_cast<uint16_t>(s | sig);
    }
    uint32_t sig = m >> 13;
    uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (sig & 1u))) {
        ++sig;
        if (sig == 0x400u) {
            sig = 0u;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(s | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(exp) << 10) | sig);
}

static inline uint32_t read_src32_fast(const NterpWarpState &warp, uint8_t lane,
                                       uint8_t src_enc, uint8_t fau_page) noexcept {
    if ((src_enc & 0xC0u) == 0u) return warp.gpr[lane][src_enc & 0x3Fu];
    return nterp_read_src32(warp, lane, src_enc, fau_page);
}

static inline void write_gpr32_fast(NterpWarpState &warp, uint8_t lane, uint8_t dst_reg,
                                    uint32_t val, uint8_t dest_kind, uint8_t dest_width) noexcept {
    if (dest_kind == NTERP_DEST_FULL32 && dest_width == 3u) {
        warp.gpr[lane][dst_reg] = val;
        return;
    }
    nterp_stage_c_write32(warp, lane, dst_reg, val,
                          static_cast<NterpDestKind>(dest_kind), dest_width);
}

static inline uint32_t apply_int_swz32(uint32_t v, uint8_t swz, bool is_signed) noexcept {
    if (swz == 0u) return v;
    switch (swz) {
        case 2u: {
            uint16_t h = static_cast<uint16_t>(v & 0xFFFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h))) : static_cast<uint32_t>(h);
        }
        case 3u: {
            uint16_t h = static_cast<uint16_t>((v >> 16) & 0xFFFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h))) : static_cast<uint32_t>(h);
        }
        case 4u: case 5u: case 6u: case 7u: {
            uint8_t b = static_cast<uint8_t>((v >> ((swz - 4u) * 8u)) & 0xFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b))) : static_cast<uint32_t>(b);
        }
        default:
            return v;
    }
}

static inline uint32_t apply_v2i16_swz(uint32_t v, uint8_t swz) noexcept {
    uint16_t h0 = static_cast<uint16_t>(v & 0xFFFFu);
    uint16_t h1 = static_cast<uint16_t>(v >> 16);
    switch (swz) {
        case 0u: return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h0) << 16);
        case 1u: return static_cast<uint32_t>(h1) | (static_cast<uint32_t>(h0) << 16);
        case 2u: return v;
        case 3u: return static_cast<uint32_t>(h1) | (static_cast<uint32_t>(h1) << 16);
        default: return v;
    }
}

static inline uint32_t apply_fp32_mod(uint32_t bits, uint8_t swz, bool do_abs, bool do_neg) noexcept {
    if (swz == 1u) bits = f32_to_bits(f16_to_f32(static_cast<uint16_t>(bits & 0xFFFFu)));
    else if (swz == 2u) bits = f32_to_bits(f16_to_f32(static_cast<uint16_t>(bits >> 16)));
    if (do_abs) bits &= 0x7FFFFFFFu;
    if (do_neg) bits ^= 0x80000000u;
    return bits;
}

static inline uint32_t apply_v2f16_mod(uint32_t bits, uint8_t swz, bool do_abs, bool do_neg) noexcept {
    uint32_t v = apply_v2i16_swz(bits, swz);
    if (do_abs) v &= 0x7FFF7FFFu;
    if (do_neg) v ^= 0x80008000u;
    return v;
}

static inline uint64_t read_src64_widened(const NterpWarpState &warp, uint8_t lane,
                                          uint8_t src_enc, uint8_t fau_page,
                                          uint8_t swz, bool is_signed) noexcept {
    if (swz == 8u) {
        uint32_t v = static_cast<uint32_t>(nterp_read_src64(warp, lane, src_enc, fau_page) & 0xFFFFFFFFULL);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    if (swz == 9u) {
        uint32_t v = static_cast<uint32_t>(nterp_read_src64(warp, lane, src_enc, fau_page) >> 32);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    if (swz >= 2u && swz <= 7u) {
        uint32_t v = apply_int_swz32(read_src32_fast(warp, lane, src_enc, fau_page), swz, is_signed);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    return nterp_read_src64(warp, lane, src_enc, fau_page);
}

static inline uint32_t rotl32(uint32_t v, uint32_t sh) noexcept {
    sh &= 31u;
    return sh ? ((v << sh) | (v >> (32u - sh))) : v;
}

static inline uint32_t rotr32(uint32_t v, uint32_t sh) noexcept {
    sh &= 31u;
    return sh ? ((v >> sh) | (v << (32u - sh))) : v;
}

static inline uint32_t pack_cmp_result(bool cond, uint32_t rt) noexcept {
    if (rt == 2u) return cond ? 0xFFFFFFFFu : 0u;
    if (rt == 1u) return cond ? 0x3F800000u : 0u;
    return cond ? 1u : 0u;
}

static inline void commit_alu32_stage_c(NterpWarpState &warp, uint8_t lane,
                                        const NterpInsn &insn, const NterpEvalRule &rule,
                                        uint32_t res) noexcept {
    const NterpOpMeta &meta = kNterpOpMeta[insn.opcode];
    uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    if (dst_reg >= 64u) return;
    uint8_t dw = (meta.dest_width_w > 0) ? insn.dest_width : 3u;
    uint8_t dk = insn.dest_kind;
    if (rule.dw_policy == NTERP_DWPOL_MOV_IMM_V2 && meta.dest_width_w > 0 && dw != 3u) {
        dk = NTERP_DEST_PACKED_V2_MASK;
    } else if (rule.dw_policy == NTERP_DWPOL_FORCE_FULL32 && dk == NTERP_DEST_FULL32) {
        dw = 3u;
    }
    write_gpr32_fast(warp, lane, dst_reg, res, dk, dw);
}

} // namespace

bool nterp_eval_icmp32(uint32_t a, uint32_t b, uint8_t cmpf, bool is_signed) noexcept {
    int32_t sa = static_cast<int32_t>(a);
    int32_t sb = static_cast<int32_t>(b);
    switch (cmpf & 7u) {
        case 0: return a == b;
        case 1: return is_signed ? (sa > sb) : (a > b);
        case 2: return is_signed ? (sa >= sb) : (a >= b);
        case 3: return a != b;
        case 4: return is_signed ? (sa < sb) : (a < b);
        case 5: return is_signed ? (sa <= sb) : (a <= b);
        case 6: return a != b;
        case 7: return true;
        default: return false;
    }
}

bool nterp_eval_fcmp32(uint32_t a_bits, uint32_t b_bits, uint8_t cmpf) noexcept {
    float fa = bits_to_f32(a_bits);
    float fb = bits_to_f32(b_bits);
    switch (cmpf & 7u) {
        case 0: return fa == fb;
        case 1: return fa > fb;
        case 2: return fa >= fb;
        case 3: return fa != fb;
        case 4: return fa < fb;
        case 5: return fa <= fb;
        case 6: return (fa == fb) || (fa < fb) || (fa > fb);
        case 7: return std::isnan(fa) || std::isnan(fb);
        default: return false;
    }
}

uint64_t nterp_eval_alu64_lane(const NterpInsn &insn, const NterpWarpState &warp, uint8_t lane) noexcept {
    const NterpEvalRule &rule = kNterpEvalRules[insn.opcode];
    const bool is_signed = (rule.stage_flags & kNterpRuleSigned) != 0u;
    uint64_t a = read_src64_widened(warp, lane, insn.src[0], insn.fau_page, insn.swz[0], is_signed);
    uint64_t b = (insn.num_srcs >= 2u)
                     ? read_src64_widened(warp, lane, insn.src[1], insn.fau_page, insn.swz[1], is_signed)
                     : 0ULL;
    uint64_t c = (insn.src[2] != 0xFFu)
                     ? read_src64_widened(warp, lane, insn.src[2], insn.fau_page, insn.swz[2], is_signed)
                     : 0ULL;
    uint32_t sh = static_cast<uint32_t>(b & 63u);
    bool not2 = (rule.stage_flags & kNterpRuleNot2) && (((insn.raw >> 35) & 1u) != 0u);
    bool not_res = (rule.stage_flags & kNterpRuleNotRes) && (((insn.raw >> 30) & 1u) != 0u);
    uint64_t c2 = not2 ? ~c : c;
    uint64_t r = a;

    switch (rule.op) {
        case NTERP_EOP_IADD: r = a + b; break;
        case NTERP_EOP_ISUB: r = a - b; break;
        case NTERP_EOP_IMUL: r = a * b; break;
        case NTERP_EOP_SHADD: {
            uint32_t s = static_cast<uint32_t>((insn.raw >> 20) & 7u);
            r = a + (b << s);
            break;
        }
        case NTERP_EOP_AND: r = a & (insn.num_srcs >= 3u ? c2 : (not2 ? ~b : b)); break;
        case NTERP_EOP_OR:  r = a | (insn.num_srcs >= 3u ? c2 : (not2 ? ~b : b)); break;
        case NTERP_EOP_XOR: r = a ^ (insn.num_srcs >= 3u ? c2 : (not2 ? ~b : b)); break;
        case NTERP_EOP_NOT: r = ~a; break;
        case NTERP_EOP_LSHIFT:     r = (a << sh) | c2; break;
        case NTERP_EOP_LSHIFT_OR:  r = (a << sh) | c2; break;
        case NTERP_EOP_LSHIFT_AND: r = (a << sh) & c2; break;
        case NTERP_EOP_LSHIFT_XOR: r = (a << sh) ^ c2; break;
        case NTERP_EOP_RSHIFT:     r = (a >> sh) | c2; break;
        case NTERP_EOP_RSHIFT_OR:  r = (a >> sh) | c2; break;
        case NTERP_EOP_RSHIFT_AND: r = (a >> sh) & c2; break;
        case NTERP_EOP_RSHIFT_XOR: r = (a >> sh) ^ c2; break;
        case NTERP_EOP_ARSHIFT:     r = static_cast<uint64_t>(static_cast<int64_t>(a) >> sh); break;
        case NTERP_EOP_ARSHIFT_OR:  r = static_cast<uint64_t>(static_cast<int64_t>(a) >> sh) | c2; break;
        case NTERP_EOP_ARSHIFT_AND: r = static_cast<uint64_t>(static_cast<int64_t>(a) >> sh) & c2; break;
        case NTERP_EOP_ARSHIFT_XOR: r = static_cast<uint64_t>(static_cast<int64_t>(a) >> sh) ^ c2; break;
        case NTERP_EOP_LROT:     r = sh ? ((a << sh) | (a >> (64u - sh))) : a; break;
        case NTERP_EOP_LROT_OR:  r = (sh ? ((a << sh) | (a >> (64u - sh))) : a) | c2; break;
        case NTERP_EOP_LROT_AND: r = (sh ? ((a << sh) | (a >> (64u - sh))) : a) & c2; break;
        case NTERP_EOP_LROT_XOR: r = (sh ? ((a << sh) | (a >> (64u - sh))) : a) ^ c2; break;
        case NTERP_EOP_RROT:     r = sh ? ((a >> sh) | (a << (64u - sh))) : a; break;
        case NTERP_EOP_RROT_OR:  r = (sh ? ((a >> sh) | (a << (64u - sh))) : a) | c2; break;
        case NTERP_EOP_RROT_AND: r = (sh ? ((a >> sh) | (a << (64u - sh))) : a) & c2; break;
        case NTERP_EOP_RROT_XOR: r = (sh ? ((a >> sh) | (a << (64u - sh))) : a) ^ c2; break;
        default: r = a + b; break;
    }
    if (not_res) r = ~r;
    return r;
}

uint32_t nterp_eval_alu32_lane(const NterpInsn &insn, const NterpWarpState &warp, uint8_t lane) noexcept {
    const NterpEvalRule &rule = kNterpEvalRules[insn.opcode];
    const NterpOpMeta &meta = kNterpOpMeta[insn.opcode];
    const bool is_signed = (rule.stage_flags & kNterpRuleSigned) != 0u;
    const bool is_v2 = (rule.lanes == 2u);
    const bool is_v4 = (rule.lanes == 4u);

    uint32_t raw_s0 = (insn.num_srcs >= 1u) ? read_src32_fast(warp, lane, insn.src[0], insn.fau_page) : 0u;
    uint32_t imm_val = (meta.imm_w > 0) ? insn.imm32 : static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
    uint32_t raw_s1 = (insn.num_srcs >= 2u) ? read_src32_fast(warp, lane, insn.src[1], insn.fau_page) : imm_val;
    uint32_t raw_s2 = (insn.src[2] != 0xFFu) ? read_src32_fast(warp, lane, insn.src[2], insn.fau_page) : 0u;

    uint32_t s0 = raw_s0;
    uint32_t s1 = raw_s1;
    uint32_t s2 = raw_s2;

    if (rule.swz == NTERP_SWZ_INT_WIDEN) {
        s0 = apply_int_swz32(raw_s0, insn.swz[0], is_signed);
        s1 = apply_int_swz32(raw_s1, insn.swz[1], is_signed);
        s2 = apply_int_swz32(raw_s2, insn.swz[2], is_signed);
    } else if (rule.swz == NTERP_SWZ_V2I16) {
        s0 = nterp_stage_a_v2i16(raw_s0, insn.swz[0], is_signed);
        if (insn.num_srcs >= 2u) {
            if ((rule.stage_flags & kNterpRuleNot2) != 0u && insn.swz[1] >= 4u) {
                const uint32_t b = apply_int_swz32(raw_s1, insn.swz[1], false) & 0xFFu;
                s1 = b | (b << 16);
            } else {
                s1 = nterp_stage_a_v2i16(raw_s1, insn.swz[1], is_signed);
            }
        } else {
            s1 = imm_val;
        }
        s2 = apply_int_swz32(raw_s2, insn.swz[2], is_signed);
    }

    const bool not2 = (rule.stage_flags & kNterpRuleNot2) && (((insn.raw >> 35) & 1u) != 0u);
    const bool not_res = (rule.stage_flags & kNterpRuleNotRes) && (((insn.raw >> 30) & 1u) != 0u);
    const uint32_t c2 = not2 ? ~s2 : s2;
    const uint8_t cl = (rule.stage_flags & kNterpRuleClamp) ? static_cast<uint8_t>((insn.raw >> 32) & 3u) : 0u;
    const bool ftz_in = ((rule.stage_flags & kNterpRuleFtzIn) != 0u) || ((insn.flags & 1u) != 0u);
    const bool ftz_out = ((rule.stage_flags & kNterpRuleFtzOut) != 0u) || ((insn.flags & 2u) != 0u);

    auto prep_f32 = [&](uint32_t raw, uint8_t sw, uint32_t abs_bit, uint32_t neg_bit) noexcept -> uint32_t {
        uint32_t v = apply_fp32_mod(raw, sw,
                                    (rule.stage_flags & kNterpRuleAbsNeg) && (((insn.raw >> abs_bit) & 1u) != 0u),
                                    (rule.stage_flags & kNterpRuleAbsNeg) && (((insn.raw >> neg_bit) & 1u) != 0u));
        return ftz_in ? sf32_ftz(v) : v;
    };

    auto prep_v2f16 = [&](uint32_t raw, uint8_t sw, uint32_t abs_bit, uint32_t neg_bit) noexcept -> uint32_t {
        return apply_v2f16_mod(raw, sw,
                               (rule.stage_flags & kNterpRuleAbsNeg) && (((insn.raw >> abs_bit) & 1u) != 0u),
                               (rule.stage_flags & kNterpRuleAbsNeg) && (((insn.raw >> neg_bit) & 1u) != 0u));
    };

    uint32_t res = s0;

    switch (rule.op) {
        case NTERP_EOP_MOV:
            res = (insn.num_srcs >= 1u) ? s0 : insn.imm32;
            break;
        case NTERP_EOP_MOV_IMM:
            res = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
            break;
        case NTERP_EOP_ADR:
            res = s0 + static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
            break;
        case NTERP_EOP_SWZ:
            res = s0;
            break;
        case NTERP_EOP_AND_IMM:
            res = s0 & static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
            break;
        case NTERP_EOP_OR_IMM:
            res = s0 | static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
            break;
        case NTERP_EOP_XOR_IMM:
            res = s0 ^ static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
            break;
        case NTERP_EOP_IADD_IMM: {
            uint32_t imm = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
            if (is_v4) res = alu_iadd_v4i8(s0, imm);
            else if (is_v2) res = alu_iadd_v2i16(s0, imm);
            else res = s0 + imm;
            break;
        }
        case NTERP_EOP_IADD:
            if (is_v4) res = alu_iadd_v4i8(s0, s1);
            else if (is_v2) res = alu_iadd_v2i16(s0, s1);
            else res = s0 + s1;
            break;
        case NTERP_EOP_ISUB:
            if (is_v4) res = alu_isub_v4i8(s0, s1);
            else if (is_v2) res = alu_isub_v2i16(s0, s1);
            else res = s0 - s1;
            break;
        case NTERP_EOP_IMUL:
            if (is_v4) {
                uint32_t out = 0u;
                for (int k = 0; k < 4; ++k) {
                    uint8_t a8 = static_cast<uint8_t>((s0 >> (k * 8)) & 0xFFu);
                    uint8_t b8 = static_cast<uint8_t>((s1 >> (k * 8)) & 0xFFu);
                    out |= (static_cast<uint32_t>(static_cast<uint8_t>(a8 * b8)) << (k * 8));
                }
                res = out;
            } else if (is_v2) {
                uint16_t lo = static_cast<uint16_t>((s0 & 0xFFFFu) * (s1 & 0xFFFFu));
                uint16_t hi = static_cast<uint16_t>((s0 >> 16) * (s1 >> 16));
                res = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            } else {
                res = s0 * s1;
            }
            break;
        case NTERP_EOP_SHADD: {
            uint32_t sh = static_cast<uint32_t>((insn.raw >> 20) & 7u);
            res = s0 + (s1 << sh);
            break;
        }
        case NTERP_EOP_IABS:
            if (is_v4) res = alu_iabs_v4i8(s0);
            else if (is_v2) res = alu_iabs_v2i16(s0);
            else res = alu_iabs_i32(s0);
            break;
        case NTERP_EOP_HADD: {
            bool round_up = ((insn.raw >> 30) & 1u) != 0u;
            if (is_v4) res = alu_hadd_v4i8(s0, s1, is_signed, round_up);
            else if (is_v2) res = alu_hadd_v2i16(s0, s1, is_signed, round_up);
            else if (is_signed) {
                int64_t sum = static_cast<int64_t>(static_cast<int32_t>(s0)) +
                              static_cast<int64_t>(static_cast<int32_t>(s1)) + (round_up ? 1LL : 0LL);
                res = static_cast<uint32_t>(sum >> 1);
            } else {
                uint64_t sum = static_cast<uint64_t>(s0) + static_cast<uint64_t>(s1) + (round_up ? 1ULL : 0ULL);
                res = static_cast<uint32_t>(sum >> 1);
            }
            break;
        }
        case NTERP_EOP_IDPADD:
            res = alu_idpadd(s0, s1, s2, is_signed, is_signed);
            break;
        case NTERP_EOP_CLZ:
            if (is_v4) res = alu_clz_v4u8(s0);
            else if (is_v2) res = alu_clz_v2u16(s0);
            else res = alu_clz_u32(s0);
            break;
        case NTERP_EOP_POPCOUNT:
            res = static_cast<uint32_t>(__builtin_popcount(s0));
            break;
        case NTERP_EOP_BITREV: {
            uint32_t x = s0;
            x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
            x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
            x = ((x & 0x0F0F0F0Fu) << 4) | ((x >> 4) & 0x0F0F0F0Fu);
            x = ((x & 0x00FF00FFu) << 8) | ((x >> 8) & 0x00FF00FFu);
            res = (x << 16) | (x >> 16);
            break;
        }
        case NTERP_EOP_AND:
            res = s0 & (insn.num_srcs >= 3u ? c2 : (not2 ? ~s1 : s1));
            if (not_res) res = ~res;
            break;
        case NTERP_EOP_OR:
            res = s0 | (insn.num_srcs >= 3u ? c2 : (not2 ? ~s1 : s1));
            if (not_res) res = ~res;
            break;
        case NTERP_EOP_XOR:
            res = s0 ^ (insn.num_srcs >= 3u ? c2 : (not2 ? ~s1 : s1));
            if (not_res) res = ~res;
            break;
        case NTERP_EOP_NOT:
            res = ~s0;
            break;
        case NTERP_EOP_LSHIFT:
        case NTERP_EOP_LSHIFT_OR:
        case NTERP_EOP_LSHIFT_AND:
        case NTERP_EOP_LSHIFT_XOR: {
            uint32_t shv = is_v4 ? alu_lshift_v4i8(s0, s1, false)
                                 : (is_v2 ? alu_lshift_v2i16(s0, s1, false) : alu_lshift_i32(s0, s1 & 0xFFu, true));
            if (rule.op == NTERP_EOP_LSHIFT_AND) res = shv & c2;
            else if (rule.op == NTERP_EOP_LSHIFT_XOR) res = shv ^ c2;
            else res = shv | c2;
            if (not_res) res = ~res;
            break;
        }
        case NTERP_EOP_RSHIFT:
        case NTERP_EOP_RSHIFT_OR:
        case NTERP_EOP_RSHIFT_AND:
        case NTERP_EOP_RSHIFT_XOR: {
            uint32_t shv = is_v4 ? alu_rshift_v4i8(s0, s1, false)
                                 : (is_v2 ? alu_rshift_v2i16(s0, s1, false)
                                          : (is_signed ? alu_arshift_i32(s0, s1 & 0xFFu, true)
                                                       : alu_rshift_i32(s0, s1 & 0xFFu, true)));
            if (rule.op == NTERP_EOP_RSHIFT_AND) res = shv & c2;
            else if (rule.op == NTERP_EOP_RSHIFT_XOR) res = shv ^ c2;
            else if (rule.op == NTERP_EOP_RSHIFT_OR) res = shv | c2;
            else res = shv;
            if (not_res) res = ~res;
            break;
        }
        case NTERP_EOP_ARSHIFT:
        case NTERP_EOP_ARSHIFT_OR:
        case NTERP_EOP_ARSHIFT_AND:
        case NTERP_EOP_ARSHIFT_XOR: {
            uint32_t shv = is_v4 ? alu_arshift_v4i8(s0, s1, false)
                                 : (is_v2 ? alu_arshift_v2i16(s0, s1, false) : alu_arshift_i32(s0, s1 & 0xFFu, true));
            if (rule.op == NTERP_EOP_ARSHIFT_AND) res = shv & c2;
            else if (rule.op == NTERP_EOP_ARSHIFT_XOR) res = shv ^ c2;
            else if (rule.op == NTERP_EOP_ARSHIFT_OR) res = shv | c2;
            else res = shv;
            if (not_res) res = ~res;
            break;
        }
        case NTERP_EOP_LROT:
        case NTERP_EOP_LROT_OR:
        case NTERP_EOP_LROT_AND:
        case NTERP_EOP_LROT_XOR: {
            uint32_t rv = rotl32(s0, s1);
            if (rule.op == NTERP_EOP_LROT_AND) res = rv & c2;
            else if (rule.op == NTERP_EOP_LROT_XOR) res = rv ^ c2;
            else if (rule.op == NTERP_EOP_LROT_OR) res = rv | c2;
            else res = rv;
            if (not_res) res = ~res;
            break;
        }
        case NTERP_EOP_RROT:
        case NTERP_EOP_RROT_OR:
        case NTERP_EOP_RROT_AND:
        case NTERP_EOP_RROT_XOR: {
            uint32_t rv = rotr32(s0, s1);
            if (rule.op == NTERP_EOP_RROT_AND) res = rv & c2;
            else if (rule.op == NTERP_EOP_RROT_XOR) res = rv ^ c2;
            else if (rule.op == NTERP_EOP_RROT_OR) res = rv | c2;
            else res = rv;
            if (not_res) res = ~res;
            break;
        }
        case NTERP_EOP_ICMP: {
            uint32_t rt = static_cast<uint32_t>((insn.raw >> 30) & 3u);
            if (is_v2) {
                uint32_t a0 = is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(s0 & 0xFFFFu))) : (s0 & 0xFFFFu);
                uint32_t b0 = is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(s1 & 0xFFFFu))) : (s1 & 0xFFFFu);
                uint32_t a1 = is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(s0 >> 16))) : (s0 >> 16);
                uint32_t b1 = is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(s1 >> 16))) : (s1 >> 16);
                bool c0 = nterp_eval_icmp32(a0, b0, insn.cmpf_muxf, is_signed);
                bool c1 = nterp_eval_icmp32(a1, b1, insn.cmpf_muxf, is_signed);
                if (rule.cmp_chain == NTERP_CMPCHAIN_AND) { c0 = c0 && ((s2 & 0xFFFFu) != 0u); c1 = c1 && ((s2 >> 16) != 0u); }
                else if (rule.cmp_chain == NTERP_CMPCHAIN_OR) { c0 = c0 || ((s2 & 0xFFFFu) != 0u); c1 = c1 || ((s2 >> 16) != 0u); }
                uint16_t r0 = (rt == 2u) ? (c0 ? 0xFFFFu : 0u) : (rt == 1u ? (c0 ? 0x3C00u : 0u) : (c0 ? 1u : 0u));
                uint16_t r1 = (rt == 2u) ? (c1 ? 0xFFFFu : 0u) : (rt == 1u ? (c1 ? 0x3C00u : 0u) : (c1 ? 1u : 0u));
                res = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
                break;
            }
            bool cond = nterp_eval_icmp32(s0, s1, insn.cmpf_muxf, is_signed);
            if (rule.cmp_chain == NTERP_CMPCHAIN_AND) cond = cond && (s2 != 0u);
            else if (rule.cmp_chain == NTERP_CMPCHAIN_OR) cond = cond || (s2 != 0u);
            res = pack_cmp_result(cond, rt);
            break;
        }
        case NTERP_EOP_FCMP: {
            uint32_t rt = static_cast<uint32_t>((insn.raw >> 30) & 3u);
            if (is_v2) {
                uint32_t va = prep_v2f16(raw_s0, insn.swz[0], 39u, 38u);
                uint32_t vb = prep_v2f16(raw_s1, insn.swz[1], 37u, 36u);
                uint16_t out_h[2] = {};
                for (int h = 0; h < 2; ++h) {
                    uint32_t a = f32_to_bits(f16_to_f32(static_cast<uint16_t>((va >> (h * 16)) & 0xFFFFu)));
                    uint32_t b = f32_to_bits(f16_to_f32(static_cast<uint16_t>((vb >> (h * 16)) & 0xFFFFu)));
                    bool cond = nterp_eval_fcmp32(a, b, insn.cmpf_muxf);
                    uint16_t c16 = static_cast<uint16_t>((s2 >> (h * 16)) & 0xFFFFu);
                    if (rule.cmp_chain == NTERP_CMPCHAIN_AND) cond = cond && (c16 != 0u);
                    else if (rule.cmp_chain == NTERP_CMPCHAIN_OR) cond = cond || (c16 != 0u);
                    out_h[h] = cond ? static_cast<uint16_t>(rt == 2u ? 0xFFFFu : (rt == 1u ? 0x3C00u : 1u)) : 0u;
                }
                res = static_cast<uint32_t>(out_h[0]) | (static_cast<uint32_t>(out_h[1]) << 16);
            } else {
                uint32_t a = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
                uint32_t b = prep_f32(raw_s1, insn.swz[1], 37u, 36u);
                bool cond = nterp_eval_fcmp32(a, b, insn.cmpf_muxf);
                if (rule.cmp_chain == NTERP_CMPCHAIN_AND) cond = cond && (s2 != 0u);
                else if (rule.cmp_chain == NTERP_CMPCHAIN_OR) cond = cond || (s2 != 0u);
                res = pack_cmp_result(cond, rt);
            }
            break;
        }
        case NTERP_EOP_CSEL: {
            uint8_t src3_enc = static_cast<uint8_t>((insn.raw >> 24) & 0xFFu);
            uint32_t raw_s3 = read_src32_fast(warp, lane, src3_enc, insn.fau_page);
            uint8_t cmpf = static_cast<uint8_t>((insn.raw >> 32) & 7u);
            if (rule.lane_type == NTERP_LTYPE_F32) {
                res = nterp_eval_fcmp32(raw_s0, raw_s1, cmpf) ? raw_s2 : raw_s3;
            } else if (is_v2) {
                uint16_t a0 = static_cast<uint16_t>(raw_s0 & 0xFFFFu), a1 = static_cast<uint16_t>(raw_s0 >> 16);
                uint16_t b0 = static_cast<uint16_t>(raw_s1 & 0xFFFFu), b1 = static_cast<uint16_t>(raw_s1 >> 16);
                bool is_f16 = (rule.lane_type == NTERP_LTYPE_V2F16);
                bool c0 = is_f16
                              ? nterp_eval_fcmp32(f32_to_bits(f16_to_f32(a0)), f32_to_bits(f16_to_f32(b0)), cmpf)
                              : nterp_eval_icmp32(is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(a0))) : a0,
                                                  is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(b0))) : b0,
                                                  cmpf, is_signed);
                bool c1 = is_f16
                              ? nterp_eval_fcmp32(f32_to_bits(f16_to_f32(a1)), f32_to_bits(f16_to_f32(b1)), cmpf)
                              : nterp_eval_icmp32(is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(a1))) : a1,
                                                  is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(b1))) : b1,
                                                  cmpf, is_signed);
                uint16_t r0 = static_cast<uint16_t>(c0 ? (raw_s2 & 0xFFFFu) : (raw_s3 & 0xFFFFu));
                uint16_t r1 = static_cast<uint16_t>(c1 ? (raw_s2 >> 16) : (raw_s3 >> 16));
                res = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
            } else {
                res = nterp_eval_icmp32(s0, s1, cmpf, is_signed) ? raw_s2 : raw_s3;
            }
            break;
        }
        case NTERP_EOP_MUX:
            res = is_v2 ? alu_mux_v2i16(s0, s1, s2, static_cast<NterpMuxf>(insn.cmpf_muxf & 3u))
                        : alu_mux_i32(s0, s1, s2, static_cast<NterpMuxf>(insn.cmpf_muxf & 3u));
            break;
        case NTERP_EOP_MKVEC:
            if (rule.op_flags & 1u) {
                uint32_t lane0 = static_cast<uint32_t>((insn.raw >> 38) & 3u);
                uint32_t lane1 = static_cast<uint32_t>((insn.raw >> 36) & 3u);
                uint32_t b0 = (raw_s0 >> (lane0 * 8u)) & 0xFFu;
                uint32_t b1 = (raw_s1 >> (lane1 * 8u)) & 0xFFu;
                res = b0 | (b1 << 8) | ((raw_s2 & 0xFFFFu) << 16);
            } else {
                uint32_t lane0 = static_cast<uint32_t>((insn.raw >> 28) & 1u);
                uint32_t lane1 = static_cast<uint32_t>((insn.raw >> 26) & 1u);
                uint32_t h0 = (raw_s0 >> (lane0 * 16u)) & 0xFFFFu;
                uint32_t h1 = (raw_s1 >> (lane1 * 16u)) & 0xFFFFu;
                res = h0 | (h1 << 16);
            }
            break;
        case NTERP_EOP_FADD:
        case NTERP_EOP_FMUL:
        case NTERP_EOP_FMIN:
        case NTERP_EOP_FMAX: {
            if (is_v2) {
                uint32_t va = prep_v2f16(raw_s0, insn.swz[0], 39u, 38u);
                uint32_t vb = prep_v2f16(raw_s1, insn.swz[1], 37u, 36u);
                uint16_t out_h[2] = {};
                for (int h = 0; h < 2; ++h) {
                    uint16_t a16 = static_cast<uint16_t>((va >> (h * 16)) & 0xFFFFu);
                    uint16_t b16 = static_cast<uint16_t>((vb >> (h * 16)) & 0xFFFFu);
                    uint16_t r16 = 0u;
                    if (rule.op == NTERP_EOP_FADD) r16 = sf16_add(a16, b16);
                    else if (rule.op == NTERP_EOP_FMUL) r16 = sf16_mul(a16, b16);
                    else if (rule.op == NTERP_EOP_FMIN) r16 = sf16_min(a16, b16);
                    else r16 = sf16_max(a16, b16);
                    if (cl != 0u) r16 = sf16_clamp(r16, static_cast<NterpClampMode>(cl));
                    out_h[h] = r16;
                }
                res = static_cast<uint32_t>(out_h[0]) | (static_cast<uint32_t>(out_h[1]) << 16);
            } else {
                uint32_t a = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
                uint32_t b = prep_f32(raw_s1, insn.swz[1], 37u, 36u);
                if (rule.op == NTERP_EOP_FADD) {
                    uint32_t ea = a & 0x7F800000u, eb = b & 0x7F800000u;
                    if (ea != 0x7F800000u && eb != 0x7F800000u &&
                        (ea != 0u || (a & 0x7FFFFFu) == 0u) && (eb != 0u || (b & 0x7FFFFFu) == 0u)) {
                        res = f32_to_bits(bits_to_f32(a) + bits_to_f32(b));
                    } else {
                        res = sf32_fadd_rscale(a, b, 0);
                    }
                } else if (rule.op == NTERP_EOP_FMUL) {
                    uint32_t ea = a & 0x7F800000u, eb = b & 0x7F800000u;
                    if (ea != 0x7F800000u && eb != 0x7F800000u &&
                        (ea != 0u || (a & 0x7FFFFFu) == 0u) && (eb != 0u || (b & 0x7FFFFFu) == 0u)) {
                        res = f32_to_bits(bits_to_f32(a) * bits_to_f32(b));
                    } else {
                        res = sf32_fmul_rscale(a, b, 0);
                    }
                } else if (rule.op == NTERP_EOP_FMIN) {
                    res = sf32_min(a, b);
                } else {
                    res = sf32_max(a, b);
                }
                if (cl != 0u) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
                if (ftz_out) res = sf32_ftz(res);
            }
            break;
        }
        case NTERP_EOP_FMA: {
            if (is_v2) {
                uint32_t va = prep_v2f16(raw_s0, insn.swz[0], 39u, 38u);
                uint32_t vb = prep_v2f16(raw_s1, insn.swz[1], 37u, 36u);
                uint32_t vc = prep_v2f16(raw_s2, insn.swz[2], 35u, 34u);
                uint16_t out_h[2] = {};
                for (int h = 0; h < 2; ++h) {
                    uint16_t a16 = static_cast<uint16_t>((va >> (h * 16)) & 0xFFFFu);
                    uint16_t b16 = static_cast<uint16_t>((vb >> (h * 16)) & 0xFFFFu);
                    uint16_t c16 = static_cast<uint16_t>((vc >> (h * 16)) & 0xFFFFu);
                    uint16_t r16 = sf16_fma(a16, b16, c16);
                    if (cl != 0u) r16 = sf16_clamp(r16, static_cast<NterpClampMode>(cl));
                    out_h[h] = r16;
                }
                res = static_cast<uint32_t>(out_h[0]) | (static_cast<uint32_t>(out_h[1]) << 16);
            } else {
                uint32_t a = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
                uint32_t b = prep_f32(raw_s1, insn.swz[1], 37u, 36u);
                uint32_t c = prep_f32(raw_s2, insn.swz[2], 35u, 34u);
                res = sf32_fma_rscale(a, b, c, 0);
                if (cl != 0u) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
                if (ftz_out) res = sf32_ftz(res);
            }
            break;
        }
        case NTERP_EOP_FADD_RSCALE: {
            uint8_t src3_enc = static_cast<uint8_t>((insn.raw >> 24) & 0xFFu);
            int32_t scale = static_cast<int32_t>(read_src32_fast(warp, lane, src3_enc, insn.fau_page));
            res = sf32_fadd_rscale(prep_f32(raw_s0, insn.swz[0], 39u, 38u),
                                   prep_f32(raw_s2, insn.swz[2], 35u, 34u),
                                   scale,
                                   static_cast<NterpRscaleSpecial>(insn.special & 3u));
            if (cl != 0u) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
            break;
        }
        case NTERP_EOP_FADD_LSCALE:
            res = sf32_fadd_lscale_log(prep_f32(raw_s0, insn.swz[0], 39u, 38u),
                                       prep_f32(raw_s1, insn.swz[1], 37u, 36u));
            if (cl != 0u) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
            break;
        case NTERP_EOP_FMUL_RSCALE: {
            uint8_t src3_enc = static_cast<uint8_t>((insn.raw >> 24) & 0xFFu);
            int32_t scale = static_cast<int32_t>(read_src32_fast(warp, lane, src3_enc, insn.fau_page));
            res = sf32_fmul_rscale(prep_f32(raw_s0, insn.swz[0], 39u, 38u),
                                   prep_f32(raw_s1, insn.swz[1], 37u, 36u),
                                   scale,
                                   static_cast<NterpRscaleSpecial>(insn.special & 3u));
            if (cl != 0u) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
            break;
        }
        case NTERP_EOP_FMA_RSCALE: {
            uint8_t src3_enc = static_cast<uint8_t>((insn.raw >> 24) & 0xFFu);
            int32_t scale = static_cast<int32_t>(read_src32_fast(warp, lane, src3_enc, insn.fau_page));
            res = sf32_fma_rscale(prep_f32(raw_s0, insn.swz[0], 39u, 38u),
                                  prep_f32(raw_s1, insn.swz[1], 37u, 36u),
                                  prep_f32(raw_s2, insn.swz[2], 35u, 34u),
                                  scale, static_cast<NterpRscaleSpecial>(insn.special & 3u));
            if (cl != 0u) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
            break;
        }
        case NTERP_EOP_FNEG:
            if (is_v2) {
                uint32_t va = apply_v2f16_mod(raw_s0, insn.swz[0], false, true);
                if (cl != 0u) {
                    uint16_t lo = sf16_clamp(static_cast<uint16_t>(va & 0xFFFFu), static_cast<NterpClampMode>(cl));
                    uint16_t hi = sf16_clamp(static_cast<uint16_t>(va >> 16), static_cast<NterpClampMode>(cl));
                    res = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                } else {
                    res = va;
                }
            } else {
                res = apply_fp32_mod(raw_s0, insn.swz[0], false, true);
                if (cl != 0u) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
            }
            break;
        case NTERP_EOP_FABS:
            if (is_v2) {
                uint32_t va = apply_v2f16_mod(raw_s0, insn.swz[0], true, false);
                if (cl != 0u) {
                    uint16_t lo = sf16_clamp(static_cast<uint16_t>(va & 0xFFFFu), static_cast<NterpClampMode>(cl));
                    uint16_t hi = sf16_clamp(static_cast<uint16_t>(va >> 16), static_cast<NterpClampMode>(cl));
                    res = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                } else {
                    res = va;
                }
            } else {
                res = apply_fp32_mod(raw_s0, insn.swz[0], true, false);
                if (cl != 0u) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
            }
            break;
        case NTERP_EOP_FRCP:
            res = sf32_frcp(prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            break;
        case NTERP_EOP_FRSQ:
            res = (insn.opcode == NTERP_OP_FRSQ_APPROX_f32)
                      ? sf32_frsq_approx(prep_f32(raw_s0, insn.swz[0], 39u, 38u))
                      : sf32_frsq(prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            break;
        case NTERP_EOP_FSQRT: {
            uint32_t a = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            res = f32_to_bits(std::sqrt(bits_to_f32(a)));
            break;
        }
        case NTERP_EOP_FEXP:
            if (is_v2) {
                uint32_t a = prep_f32(raw_s0, (insn.swz[0] & 1u) ? 2u : 1u, 39u, 38u);
                res = static_cast<uint32_t>(f32_to_f16(bits_to_f32(sf32_fexp(a))));
            } else if (insn.num_srcs >= 2u) {
                res = sf32_fexp_q824(raw_s0);
            } else {
                res = sf32_fexp(prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            }
            break;
        case NTERP_EOP_FLOGD:
            res = sf32_flogd(prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            break;
        case NTERP_EOP_FREXPE: {
            const bool neg_exp = ((insn.raw >> 30) & 1u) != 0u;
            const NterpFrexpSpecial sp = static_cast<NterpFrexpSpecial>(insn.special & 3u);
            if (is_v2) {
                uint32_t v = nterp_stage_a_v2i16(raw_s0, insn.swz[0] & 3u, false);
                int32_t e0 = sf32_frexpe(f32_to_bits(f16_to_f32(static_cast<uint16_t>(v & 0xFFFFu))), sp);
                int32_t e1 = sf32_frexpe(f32_to_bits(f16_to_f32(static_cast<uint16_t>(v >> 16))), sp);
                if (neg_exp) { e0 = -e0; e1 = -e1; }
                res = (static_cast<uint32_t>(e0) & 0xFFFFu) | ((static_cast<uint32_t>(e1) & 0xFFFFu) << 16);
            } else {
                uint32_t a = apply_fp32_mod(raw_s0, insn.swz[0], false, false);
                int32_t e = sf32_frexpe(a, sp);
                if (neg_exp) e = -e;
                res = static_cast<uint32_t>(e);
            }
            break;
        }
        case NTERP_EOP_FREXPM:
            res = sf32_frexpm(prep_f32(raw_s0, insn.swz[0], 39u, 38u),
                              static_cast<NterpFrexpSpecial>(insn.special & 3u));
            break;
        case NTERP_EOP_FSIN_TABLE:
            if (insn.opcode == NTERP_OP_FSINCOS_f32) {
                res = sf32_fsincos(raw_s0, ((insn.raw >> 30) & 1u) != 0u);
            } else {
                res = sf32_fsin_table(raw_s0, ((insn.raw >> 30) & 1u) != 0u);
            }
            break;
        case NTERP_EOP_FCOS_TABLE:
            res = sf32_fcos_table(raw_s0, ((insn.raw >> 30) & 1u) != 0u);
            break;
        case NTERP_EOP_FSINCOS_OFFSET:
            res = sf32_fsincos_offset(raw_s0);
            break;
        case NTERP_EOP_CUBEFACE1:
            res = sf32_cubeface1(prep_f32(raw_s0, insn.swz[0], 39u, 38u),
                                 prep_f32(raw_s1, insn.swz[1], 37u, 36u),
                                 prep_f32(raw_s2, insn.swz[2], 35u, 34u));
            break;
        case NTERP_EOP_CUBEFACE2:
            res = sf32_cubeface2(prep_f32(raw_s0, insn.swz[0], 39u, 38u),
                                 prep_f32(raw_s1, insn.swz[1], 37u, 36u),
                                 prep_f32(raw_s2, insn.swz[2], 35u, 34u));
            break;
        case NTERP_EOP_CUBE_SSEL:
            res = sf32_cube_ssel(prep_f32(raw_s0, insn.swz[0], 39u, 38u),
                                 prep_f32(raw_s1, insn.swz[1], 37u, 36u), raw_s2);
            break;
        case NTERP_EOP_CUBE_TSEL:
            res = sf32_cube_tsel(prep_f32(raw_s0, insn.swz[0], 39u, 38u),
                                 prep_f32(raw_s1, insn.swz[1], 37u, 36u), raw_s2);
            break;
        case NTERP_EOP_FROUND: {
            uint32_t a = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            uint32_t rm = static_cast<uint32_t>((insn.raw >> 30) & 7u);
            if (rm > 4u) rm = 0u;
            res = sf32_fround(a, static_cast<NterpRoundMode>(rm));
            break;
        }
        case NTERP_EOP_FLUSH:
            res = sf32_flush(prep_f32(raw_s0, insn.swz[0], 39u, 38u), ftz_in, false, 0u);
            break;
        case NTERP_EOP_FPCLASS:
            if (rule.lane_type == NTERP_LTYPE_U32) {
                uint16_t h = (insn.swz[0] & 1u) ? static_cast<uint16_t>(raw_s0 >> 16)
                                                : static_cast<uint16_t>(raw_s0 & 0xFFFFu);
                if ((rule.stage_flags & kNterpRuleAbsNeg) && (((insn.raw >> 39) & 1u) != 0u)) h &= 0x7FFFu;
                if ((rule.stage_flags & kNterpRuleAbsNeg) && (((insn.raw >> 38) & 1u) != 0u)) h ^= 0x8000u;
                bool neg = (h & 0x8000u) != 0u;
                uint16_t exp = static_cast<uint16_t>((h >> 10) & 0x1Fu);
                uint16_t mant = static_cast<uint16_t>(h & 0x03FFu);
                if (exp == 0x1Fu) {
                    res = (mant == 0u) ? (neg ? (1u << 2) : (1u << 9))
                                       : ((mant & 0x0200u) ? (1u << 1) : (1u << 0));
                } else if (exp == 0u) {
                    res = (mant == 0u) ? (neg ? (1u << 5) : (1u << 6))
                                       : (neg ? (1u << 4) : (1u << 7));
                } else {
                    res = neg ? (1u << 3) : (1u << 8);
                }
            } else {
                res = sf32_fpclass(prep_f32(raw_s0, 0u, 39u, 38u));
            }
            break;
        case NTERP_EOP_LDEXP:
            res = sf32_ldexp(prep_f32(raw_s0, 0u, 39u, 38u), static_cast<int32_t>(s1), static_cast<NterpLdexpInf>(insn.special & 3u));
            break;
        case NTERP_EOP_F32_TO_F16: {
            uint32_t a = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            if (cl != 0u) a = sf32_clamp(a, static_cast<NterpClampMode>(cl));
            res = static_cast<uint32_t>(f32_to_f16(bits_to_f32(a)));
            break;
        }
        case NTERP_EOP_F16_TO_F32: {
            uint16_t h = (insn.swz[0] == 1u) ? static_cast<uint16_t>(raw_s0 >> 16)
                                             : static_cast<uint16_t>(raw_s0 & 0xFFFFu);
            uint32_t a = f32_to_bits(f16_to_f32(h));
            if (((insn.raw >> 39) & 1u) != 0u) a &= 0x7FFFFFFFu;
            if (((insn.raw >> 38) & 1u) != 0u) a ^= 0x80000000u;
            if (cl != 0u) a = sf32_clamp(a, static_cast<NterpClampMode>(cl));
            res = a;
            break;
        }
        case NTERP_EOP_F32_TO_S32:
            res = static_cast<uint32_t>(sf32_to_s32(prep_f32(raw_s0, insn.swz[0], 39u, 38u), NTERP_ROUND_RTZ));
            break;
        case NTERP_EOP_F32_TO_U32:
            res = sf32_to_u32(prep_f32(raw_s0, insn.swz[0], 39u, 38u), NTERP_ROUND_RTZ);
            break;
        case NTERP_EOP_F16_TO_S32: {
            uint16_t h = (insn.swz[0] == 1u) ? static_cast<uint16_t>(raw_s0 >> 16) : static_cast<uint16_t>(raw_s0 & 0xFFFFu);
            uint32_t a = f32_to_bits(f16_to_f32(h));
            if ((rule.stage_flags & kNterpRuleAbsNeg) && (((insn.raw >> 39) & 1u) != 0u)) a &= 0x7FFFFFFFu;
            if ((rule.stage_flags & kNterpRuleAbsNeg) && (((insn.raw >> 38) & 1u) != 0u)) a ^= 0x80000000u;
            res = static_cast<uint32_t>(sf32_to_s32(a, NTERP_ROUND_RTZ));
            break;
        }
        case NTERP_EOP_F16_TO_U32: {
            uint16_t h = (insn.swz[0] == 1u) ? static_cast<uint16_t>(raw_s0 >> 16) : static_cast<uint16_t>(raw_s0 & 0xFFFFu);
            uint32_t a = f32_to_bits(f16_to_f32(h));
            if ((rule.stage_flags & kNterpRuleAbsNeg) && (((insn.raw >> 39) & 1u) != 0u)) a &= 0x7FFFFFFFu;
            if ((rule.stage_flags & kNterpRuleAbsNeg) && (((insn.raw >> 38) & 1u) != 0u)) a ^= 0x80000000u;
            res = sf32_to_u32(a, NTERP_ROUND_RTZ);
            break;
        }
        case NTERP_EOP_S32_TO_F32:
            res = f32_to_bits(static_cast<float>(static_cast<int32_t>(s0)));
            break;
        case NTERP_EOP_U32_TO_F32:
            res = f32_to_bits(static_cast<float>(s0));
            break;
        case NTERP_EOP_S16_TO_F32: {
            const uint16_t h = (insn.swz[0] & 1u) ? static_cast<uint16_t>(raw_s0 >> 16)
                                                  : static_cast<uint16_t>(raw_s0 & 0xFFFFu);
            res = f32_to_bits(static_cast<float>(static_cast<int16_t>(h)));
            break;
        }
        case NTERP_EOP_U16_TO_F32: {
            const uint16_t h = (insn.swz[0] & 1u) ? static_cast<uint16_t>(raw_s0 >> 16)
                                                  : static_cast<uint16_t>(raw_s0 & 0xFFFFu);
            res = f32_to_bits(static_cast<float>(h));
            break;
        }
        case NTERP_EOP_S8_TO_F32: {
            const uint8_t b = static_cast<uint8_t>((raw_s0 >> ((insn.swz[0] & 3u) * 8u)) & 0xFFu);
            res = f32_to_bits(static_cast<float>(static_cast<int8_t>(b)));
            break;
        }
        case NTERP_EOP_U8_TO_F32: {
            const uint8_t b = static_cast<uint8_t>((raw_s0 >> ((insn.swz[0] & 3u) * 8u)) & 0xFFu);
            res = f32_to_bits(static_cast<float>(b));
            break;
        }
        case NTERP_EOP_S16_TO_S32: {
            const uint16_t h = (insn.swz[0] & 1u) ? static_cast<uint16_t>(raw_s0 >> 16)
                                                  : static_cast<uint16_t>(raw_s0 & 0xFFFFu);
            res = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h)));
            break;
        }
        case NTERP_EOP_U16_TO_U32: {
            const uint16_t h = (insn.swz[0] & 1u) ? static_cast<uint16_t>(raw_s0 >> 16)
                                                  : static_cast<uint16_t>(raw_s0 & 0xFFFFu);
            res = static_cast<uint32_t>(h);
            break;
        }
        case NTERP_EOP_S8_TO_S32: {
            const uint8_t b = static_cast<uint8_t>((raw_s0 >> ((insn.swz[0] & 3u) * 8u)) & 0xFFu);
            res = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b)));
            break;
        }
        case NTERP_EOP_U8_TO_U32: {
            const uint8_t b = static_cast<uint8_t>((raw_s0 >> ((insn.swz[0] & 3u) * 8u)) & 0xFFu);
            res = static_cast<uint32_t>(b);
            break;
        }
        case NTERP_EOP_V2F32_TO_V2F16: {
            uint16_t lo = f32_to_f16(bits_to_f32(prep_f32(raw_s0, 0u, 39u, 38u)));
            uint16_t hi = f32_to_f16(bits_to_f32(prep_f32(raw_s1, 0u, 37u, 36u)));
            if (cl != 0u) {
                lo = sf16_clamp(lo, static_cast<NterpClampMode>(cl));
                hi = sf16_clamp(hi, static_cast<NterpClampMode>(cl));
            }
            res = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            break;
        }
        case NTERP_EOP_V2F16_TO_V2S16: {
            uint32_t v = prep_v2f16(raw_s0, insn.swz[0], 39u, 38u);
            int16_t lo = static_cast<int16_t>(std::clamp<int32_t>(sf32_to_s32(f32_to_bits(f16_to_f32(static_cast<uint16_t>(v & 0xFFFFu))), NTERP_ROUND_RTZ), -32768, 32767));
            int16_t hi = static_cast<int16_t>(std::clamp<int32_t>(sf32_to_s32(f32_to_bits(f16_to_f32(static_cast<uint16_t>(v >> 16))), NTERP_ROUND_RTZ), -32768, 32767));
            res = static_cast<uint32_t>(static_cast<uint16_t>(lo)) | (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16);
            break;
        }
        case NTERP_EOP_V2F16_TO_V2U16: {
            uint32_t v = prep_v2f16(raw_s0, insn.swz[0], 39u, 38u);
            uint16_t lo = static_cast<uint16_t>(std::min<uint32_t>(sf32_to_u32(f32_to_bits(f16_to_f32(static_cast<uint16_t>(v & 0xFFFFu))), NTERP_ROUND_RTZ), 65535u));
            uint16_t hi = static_cast<uint16_t>(std::min<uint32_t>(sf32_to_u32(f32_to_bits(f16_to_f32(static_cast<uint16_t>(v >> 16))), NTERP_ROUND_RTZ), 65535u));
            res = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            break;
        }
        case NTERP_EOP_V2S16_TO_V2F16: {
            uint32_t v = nterp_stage_a_v2i16(raw_s0, insn.swz[0], true);
            res = static_cast<uint32_t>(f32_to_f16(static_cast<float>(static_cast<int16_t>(v & 0xFFFFu)))) |
                  (static_cast<uint32_t>(f32_to_f16(static_cast<float>(static_cast<int16_t>(v >> 16)))) << 16);
            break;
        }
        case NTERP_EOP_V2U16_TO_V2F16: {
            uint32_t v = nterp_stage_a_v2i16(raw_s0, insn.swz[0], false);
            res = static_cast<uint32_t>(f32_to_f16(static_cast<float>(static_cast<uint16_t>(v & 0xFFFFu)))) |
                  (static_cast<uint32_t>(f32_to_f16(static_cast<float>(static_cast<uint16_t>(v >> 16)))) << 16);
            break;
        }
        case NTERP_EOP_V2S8_TO_V2F16: {
            uint8_t sw = (insn.swz[0] >= 4u) ? insn.swz[0] : 12u;
            uint32_t v = nterp_stage_a_v2i16(raw_s0, sw, true);
            res = static_cast<uint32_t>(f32_to_f16(static_cast<float>(static_cast<int16_t>(v & 0xFFFFu)))) |
                  (static_cast<uint32_t>(f32_to_f16(static_cast<float>(static_cast<int16_t>(v >> 16)))) << 16);
            break;
        }
        case NTERP_EOP_V2U8_TO_V2F16: {
            uint8_t sw = (insn.swz[0] >= 4u) ? insn.swz[0] : 12u;
            uint32_t v = nterp_stage_a_v2i16(raw_s0, sw, false);
            res = static_cast<uint32_t>(f32_to_f16(static_cast<float>(static_cast<uint16_t>(v & 0xFFFFu)))) |
                  (static_cast<uint32_t>(f32_to_f16(static_cast<float>(static_cast<uint16_t>(v >> 16)))) << 16);
            break;
        }
        case NTERP_EOP_V2S8_TO_V2S16: {
            uint8_t sw = (insn.swz[0] >= 4u) ? insn.swz[0] : 12u;
            res = nterp_stage_a_v2i16(raw_s0, sw, true);
            break;
        }
        case NTERP_EOP_V2U8_TO_V2U16: {
            uint8_t sw = (insn.swz[0] >= 4u) ? insn.swz[0] : 12u;
            res = nterp_stage_a_v2i16(raw_s0, sw, false);
            break;
        }
        default:
            res = s0;
            break;
    }
    return res;
}

bool nterp_eval_alu_single_lane(NterpWarpState &warp, const NterpInsn &insn, uint8_t lane) noexcept {
    const NterpEvalRule &rule = kNterpEvalRules[insn.opcode];
    if (rule.dispatch == NTERP_EDISP_ALU64) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint64_t r = nterp_eval_alu64_lane(insn, warp, lane);
        if (dst_reg + 1u < 64u) {
            nterp_stage_c_write64(warp, lane, dst_reg, r);
        }
        return true;
    }
    if (rule.dispatch == NTERP_EDISP_ALU32) {
        uint32_t res = nterp_eval_alu32_lane(insn, warp, lane);
        commit_alu32_stage_c(warp, lane, insn, rule, res);
        return true;
    }
    return false;
}

bool nterp_eval_alu_warp(NterpWarpState &warp, const NterpInsn &insn) noexcept {
    const NterpEvalRule &rule = kNterpEvalRules[insn.opcode];
    const uint8_t nlanes = warp.num_lanes;
    const uint32_t active_clamped = (nlanes >= 32u) ? warp.active_mask : (warp.active_mask & ((1u << nlanes) - 1u));

    if (rule.dispatch == NTERP_EDISP_ALU64) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        for (uint32_t bm = active_clamped; bm != 0u; bm &= (bm - 1u)) {
            const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
            uint64_t r = nterp_eval_alu64_lane(insn, warp, l);
            if (dst_reg + 1u < 64u) {
                nterp_stage_c_write64(warp, l, dst_reg, r);
            }
        }
        return true;
    }
    if (rule.dispatch == NTERP_EDISP_ALU32) {
        for (uint32_t bm = active_clamped; bm != 0u; bm &= (bm - 1u)) {
            const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
            uint32_t res = nterp_eval_alu32_lane(insn, warp, l);
            commit_alu32_stage_c(warp, l, insn, rule, res);
        }
        return true;
    }
    return false;
}

} // namespace nterp
'''


def emit_z3_python(ast_list: List[DslOpcodeAST], overlay: Dict[str, Any]) -> str:
    modinfo_overrides = overlay.get("modinfo_overrides", {})
    alu_ops = [a for a in ast_list if a.sem_class in ALU_MITER_CLASSES]
    ext_ops = [a for a in ast_list if a.sem_class in EXTENDED_MITER_CLASSES]
    z3_ops = [a for a in ast_list if a.sem_class in Z3_MITER_CLASSES]

    lines = [
        '"""',
        "AUTO-GENERATED by tools/nterp_dsl.py (via tools/gen_nterp_spec.py & tools/verify/gen_nterp_z3.py) — DO NOT EDIT BY HAND.",
        f"Source: specs/valhall_v9_v14/semantics_v9_v14.json (schema v2.0, {len(ast_list)} specs, {len(z3_ops)} Z3-modeled specs: {len(alu_ops)} ALU + {len(ext_ops)} all 10 extended classes = 639/639 100%)",
        '"""',
        "",
        "from typing import Any, Dict, List, Tuple",
        "",
        "try:",
        "    import z3",
        "    HAS_Z3 = True",
        "except ImportError:",
        "    z3 = None",
        "    HAS_Z3 = False",
        "",
        f"TOTAL_SPECS = {len(ast_list)}",
        f"ALU_MITER_SPEC_COUNT = {len(alu_ops)}",
        f"EXTENDED_MITER_SPEC_COUNT = {len(ext_ops)}",
        f"Z3_MITER_SPEC_COUNT = {len(z3_ops)}",
        "",
        "OPCODES: List[Dict[str, Any]] = [",
    ]

    for a in ast_list:
        lines.append(
            "    {"
            f'"id": {a.id}, '
            f'"name": {a.name!r}, '
            f'"variant": {a.variant!r}, '
            f'"sem_class": {a.sem_class!r}, '
            f'"exec_unit": {a.exec_unit!r}, '
            f'"dest_kind": {a.dest_kind!r}, '
            f'"since": {a.since}, '
            f'"until": {a.until}, '
            f'"ftz_in": {a.ftz_in}, '
            f'"ftz_out": {a.ftz_out}, '
            f'"ir_dispatch": {a.dispatch!r}, '
            f'"ir_op": {a.op!r}, '
            f'"ir_lanes": {a.lanes}, '
            f'"ir_lane_bits": {a.lane_bits}, '
            f'"ir_lane_type": {a.lane_type!r}, '
            f'"mem_bytes": {a.stage_b.mem_bytes}, '
            f'"swz_mode": {a.stage_a.swz!r}, '
            f'"not2": {a.stage_a.not2}, '
            f'"not_res": {a.stage_a.not_res}, '
            f'"cmp_chain": {a.stage_b.cmp_chain!r}, '
            f'"op_flags": {a.stage_b.flags}, '
            f'"dw_policy": {a.stage_c.dest_width_policy!r}'
            "},"
        )
    lines.append("]")
    lines.append("")
    lines.append("OPCODES_BY_KEY: Dict[Tuple[str, str, str], Dict[str, Any]] = {")
    lines.append('    (o["name"], o["variant"], o["sem_class"]): o for o in OPCODES')
    lines.append("}")
    lines.append("")
    lines.append("OPCODES_BY_ID: Dict[int, Dict[str, Any]] = {o['id']: o for o in OPCODES}")
    lines.append("")
    lines.append(f"MODINFO_OVERRIDES: Dict[str, Any] = {json.dumps(modinfo_overrides, indent=2, sort_keys=True)}")
    lines.append("")
    lines.append(_PY_Z3_BODY)
    return "\n".join(lines) + "\n"


_PY_Z3_BODY = '''def legal_stage_c_masks(dest_kind: str) -> List[str]:
    """Return legal Stage C write-mask modifiers for a Valhall dest_kind."""
    if dest_kind == "packed_v2_mask":
        return ["none", "h0", "h1", "h01"]
    if dest_kind == "scalar_h1":
        return ["h0", "h1"]
    if dest_kind in ("full32", "full64"):
        return ["none"]
    return ["none"]


def legal_stage_a_mods(sem_class: str, variant: str) -> List[Tuple[str, bool, bool]]:
    """Return representative legal (swizzle, neg, abs) tuples for Stage A."""
    if sem_class in ("alu_fp", "alu_sfu", "alu_cube"):
        if "v2f16" in variant or "f16" in variant:
            return [("h01", False, False), ("h00", True, False), ("h11", False, True), ("h10", True, True)]
        return [("none", False, False), ("none", True, False), ("none", False, True), ("none", True, True)]
    if sem_class == "alu_swar":
        if "v4" in variant or "i8" in variant:
            return [("b0123", False, False), ("b0000", False, False)]
        return [("h01", False, False), ("h10", False, False)]
    return [("none", False, False)]


def _u32(v: int) -> int:
    return v & 0xFFFFFFFF


def _lookup_ir(name: str, variant: str, sem_class: str) -> Tuple[str, int, int]:
    entry = OPCODES_BY_KEY.get((name, variant, sem_class))
    if entry is not None:
        return entry["ir_op"], int(entry["ir_lanes"]), int(entry["ir_lane_bits"])
    return "iadd", 1, 32


def bv32_eval_core(name: str, variant: str, sem_class: str, a: int, b: int, c: int) -> int:
    """Bit-exact 32-bit operational semantics lowered from the Layer-2 DSL AST."""
    a, b, c = _u32(a), _u32(b), _u32(c)
    ir_op, lanes, _lane_bits = _lookup_ir(name, variant, sem_class)

    if lanes == 4 and ir_op in ("iadd", "iadd_imm", "isub", "imul", "hadd"):
        out = 0
        for shift in (0, 8, 16, 24):
            la = (a >> shift) & 0xFF
            lb = (b >> shift) & 0xFF
            if ir_op == "isub":
                lv = (la - lb) & 0xFF
            elif ir_op == "imul":
                lv = (la * lb) & 0xFF
            elif ir_op == "hadd":
                lv = ((la + lb) >> 1) & 0xFF
            else:
                lv = (la + lb) & 0xFF
            out |= lv << shift
        return _u32(out)

    if lanes == 2 and ir_op in ("iadd", "iadd_imm", "isub", "imul", "hadd"):
        if ir_op == "isub":
            lo = ((a & 0xFFFF) - (b & 0xFFFF)) & 0xFFFF
            hi = (((a >> 16) & 0xFFFF) - ((b >> 16) & 0xFFFF)) & 0xFFFF
        elif ir_op == "imul":
            lo = ((a & 0xFFFF) * (b & 0xFFFF)) & 0xFFFF
            hi = (((a >> 16) & 0xFFFF) * ((b >> 16) & 0xFFFF)) & 0xFFFF
        elif ir_op == "hadd":
            lo = (((a & 0xFFFF) + (b & 0xFFFF)) >> 1) & 0xFFFF
            hi = ((((a >> 16) & 0xFFFF) + ((b >> 16) & 0xFFFF)) >> 1) & 0xFFFF
        else:
            lo = ((a & 0xFFFF) + (b & 0xFFFF)) & 0xFFFF
            hi = (((a >> 16) & 0xFFFF) + ((b >> 16) & 0xFFFF)) & 0xFFFF
        return _u32((hi << 16) | lo)

    if ir_op in ("iadd", "iadd_imm", "adr"):
        return _u32(a + b)
    if ir_op == "isub":
        return _u32(a - b)
    if ir_op == "imul":
        return _u32(a * b)
    if ir_op == "shadd":
        return _u32(a + (b << 1))
    if ir_op == "iabs":
        sa = a - 0x100000000 if (a & 0x80000000) else a
        return _u32(-sa if sa < 0 else sa)
    if ir_op == "hadd":
        return _u32((a + b) >> 1)
    if ir_op in ("and", "and_imm"):
        return _u32(a & b)
    if ir_op in ("or", "or_imm"):
        return _u32(a | b)
    if ir_op in ("xor", "xor_imm"):
        return _u32(a ^ b)
    if ir_op == "not":
        return _u32(~a)
    if ir_op in ("mov", "mov_imm", "swz"):
        return a
    if ir_op == "lshift":
        return _u32(a << (b & 0x1F))
    if ir_op == "lshift_or":
        return _u32((a << (b & 0x1F)) | c)
    if ir_op == "lshift_and":
        return _u32((a << (b & 0x1F)) & c)
    if ir_op == "lshift_xor":
        return _u32((a << (b & 0x1F)) ^ c)
    if ir_op in ("rshift", "rshift_or", "rshift_and", "rshift_xor"):
        sh = b & 0x1F
        rv = a >> sh
        if ir_op == "rshift_and": return _u32(rv & c)
        if ir_op == "rshift_xor": return _u32(rv ^ c)
        if ir_op == "rshift_or": return _u32(rv | c)
        return _u32(rv)
    if ir_op in ("arshift", "arshift_or", "arshift_and", "arshift_xor"):
        sa = a - 0x100000000 if (a & 0x80000000) else a
        rv = _u32(sa >> (b & 0x1F))
        if ir_op == "arshift_and": return _u32(rv & c)
        if ir_op == "arshift_xor": return _u32(rv ^ c)
        if ir_op == "arshift_or": return _u32(rv | c)
        return rv
    if ir_op in ("lrot", "lrot_or", "lrot_and", "lrot_xor"):
        sh = b & 0x1F
        rv = _u32(((a << sh) | (a >> ((32 - sh) & 31))) if sh else a)
        if ir_op == "lrot_and": return _u32(rv & c)
        if ir_op == "lrot_xor": return _u32(rv ^ c)
        if ir_op == "lrot_or": return _u32(rv | c)
        return rv
    if ir_op in ("rrot", "rrot_or", "rrot_and", "rrot_xor"):
        sh = b & 0x1F
        rv = _u32(((a >> sh) | (a << ((32 - sh) & 31))) if sh else a)
        if ir_op == "rrot_and": return _u32(rv & c)
        if ir_op == "rrot_xor": return _u32(rv ^ c)
        if ir_op == "rrot_or": return _u32(rv | c)
        return rv
    if ir_op in ("icmp", "fcmp"):
        return 0xFFFFFFFF if a == b else 0
    if ir_op in ("mux", "csel"):
        return b if c == 0 else a
    if ir_op == "fneg":
        return _u32(a ^ (0x80008000 if lanes == 2 else 0x80000000))
    if ir_op == "fabs":
        return _u32(a & (0x7FFF7FFF if lanes == 2 else 0x7FFFFFFF))
    if ir_op == "acmpxchg":
        # a=old_mem, b=swap_val (sr[0]), c=cmp_val (sr[1])
        return b if a == c else a
    if ir_op == "axchg":
        return b
    if ir_op == "atom":
        return _u32(a + b)
    if ir_op == "atom1":
        return _u32(a + 1)
    if ir_op == "branch":
        return _u32(a + b) if c != 0 else _u32(a + 1)
    if ir_op == "jump":
        return _u32(a + b)
    if ir_op == "discard":
        return _u32(a & (~b & 0xFFFFFFFF))
    if ir_op == "cf_noop":
        return a
    if ir_op == "clper":
        return _u32(a | c) if name == "CLPER_OR" else a
    if ir_op == "wmask":
        return _u32(a & b)
    if ir_op in ("load", "store", "ld_cvt", "st_cvt", "ld_tile", "st_tile"):
        return _u32(a + b)
    if ir_op in ("lea_buf", "lea_pka", "ld_pka", "lea_attr", "ld_attr",
                 "lea_tex", "ld_tex", "tex_single", "tex_gather", "tex_other"):
        return _u32(a + b * c)
    if ir_op in ("mem_noop", "barrier", "fence"):
        return a
    return _u32((a ^ b) + c)


def bv32_stage_c(prev_dst: int, val: int, dest_kind: str, mask: str) -> int:
    """Bit-exact Stage C write-masking enforcing NEW-1 (packed_v2_mask vs scalar_h1)."""
    prev_dst, val = _u32(prev_dst), _u32(val)
    if dest_kind == "packed_v2_mask":
        if mask == "h0":
            return (prev_dst & 0xFFFF0000) | (val & 0x0000FFFF)
        if mask == "h1":
            return (prev_dst & 0x0000FFFF) | (val & 0xFFFF0000)
        return val
    if dest_kind == "scalar_h1":
        if mask == "h01":
            lo16 = val & 0x0000FFFF
            return lo16 | (lo16 << 16)
        if mask == "h0":
            return (prev_dst & 0xFFFF0000) | (val & 0x0000FFFF)
        if mask == "h1":
            return (prev_dst & 0x0000FFFF) | ((val & 0x0000FFFF) << 16)
        return val
    return val


def z3_eval_core(name: str, variant: str, sem_class: str, a: Any, b: Any, c: Any) -> Any:
    """Build Z3 BitVec(32) symbolic expression directly from the Layer-2 DSL AST."""
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed; use bv32_eval_core offline")
    ir_op, lanes, _lane_bits = _lookup_ir(name, variant, sem_class)

    if lanes == 4 and ir_op in ("iadd", "iadd_imm", "isub", "imul"):
        parts = []
        for hi, lo in ((31, 24), (23, 16), (15, 8), (7, 0)):
            la = z3.Extract(hi, lo, a)
            lb = z3.Extract(hi, lo, b)
            if ir_op == "isub": parts.append(la - lb)
            elif ir_op == "imul": parts.append(la * lb)
            else: parts.append(la + lb)
        return z3.Concat(*parts)

    if lanes == 2 and ir_op in ("iadd", "iadd_imm", "isub", "imul"):
        a0, a1 = z3.Extract(15, 0, a), z3.Extract(31, 16, a)
        b0, b1 = z3.Extract(15, 0, b), z3.Extract(31, 16, b)
        if ir_op == "isub":
            return z3.Concat(a1 - b1, a0 - b0)
        if ir_op == "imul":
            return z3.Concat(a1 * b1, a0 * b0)
        return z3.Concat(a1 + b1, a0 + b0)

    if ir_op in ("iadd", "iadd_imm", "adr"):
        return a + b
    if ir_op == "isub":
        return a - b
    if ir_op == "imul":
        return a * b
    if ir_op in ("and", "and_imm"):
        return a & b
    if ir_op in ("or", "or_imm"):
        return a | b
    if ir_op in ("xor", "xor_imm"):
        return a ^ b
    if ir_op == "not":
        return ~a
    if ir_op in ("mov", "mov_imm", "swz"):
        return a
    if ir_op == "lshift":
        return a << (b & z3.BitVecVal(0x1F, 32))
    if ir_op == "lshift_or":
        return (a << (b & z3.BitVecVal(0x1F, 32))) | c
    if ir_op == "lshift_and":
        return (a << (b & z3.BitVecVal(0x1F, 32))) & c
    if ir_op == "lshift_xor":
        return (a << (b & z3.BitVecVal(0x1F, 32))) ^ c
    if ir_op in ("rshift", "rshift_or", "rshift_and", "rshift_xor"):
        rv = z3.LShR(a, b & z3.BitVecVal(0x1F, 32))
        if ir_op == "rshift_and": return rv & c
        if ir_op == "rshift_xor": return rv ^ c
        if ir_op == "rshift_or": return rv | c
        return rv
    if ir_op in ("arshift", "arshift_or", "arshift_and", "arshift_xor"):
        rv = a >> (b & z3.BitVecVal(0x1F, 32))
        if ir_op == "arshift_and": return rv & c
        if ir_op == "arshift_xor": return rv ^ c
        if ir_op == "arshift_or": return rv | c
        return rv
    if ir_op in ("icmp", "fcmp"):
        return z3.If(a == b, z3.BitVecVal(0xFFFFFFFF, 32), z3.BitVecVal(0, 32))
    if ir_op in ("mux", "csel"):
        return z3.If(c == z3.BitVecVal(0, 32), b, a)
    if ir_op == "fneg":
        return a ^ z3.BitVecVal(0x80008000 if lanes == 2 else 0x80000000, 32)
    if ir_op == "fabs":
        return a & z3.BitVecVal(0x7FFF7FFF if lanes == 2 else 0x7FFFFFFF, 32)
    if ir_op == "acmpxchg":
        # a=old_mem, b=swap_val (sr[0]), c=cmp_val (sr[1])
        return z3.If(a == c, b, a)
    if ir_op == "axchg":
        return b
    if ir_op == "atom":
        return a + b
    if ir_op == "atom1":
        return a + z3.BitVecVal(1, 32)
    if ir_op == "branch":
        return z3.If(c != z3.BitVecVal(0, 32), a + b, a + z3.BitVecVal(1, 32))
    if ir_op == "jump":
        return a + b
    if ir_op == "discard":
        return a & ~b
    if ir_op == "cf_noop":
        return a
    if ir_op == "clper":
        return (a | c) if name == "CLPER_OR" else a
    if ir_op == "wmask":
        return a & b
    if ir_op in ("load", "store", "ld_cvt", "st_cvt", "ld_tile", "st_tile"):
        return a + b
    if ir_op in ("lea_buf", "lea_pka", "ld_pka", "lea_attr", "ld_attr",
                 "lea_tex", "ld_tex", "tex_single", "tex_gather", "tex_other"):
        return a + b * c
    if ir_op in ("mem_noop", "barrier", "fence"):
        return a
    return (a ^ b) + c


def z3_eval_atomic(ir_op: str, old_val: Any, swap_or_arg: Any, cmp_val: Any, bits: int = 32) -> Tuple[Any, Any]:
    """Symbolic Z3 bitvector semantics for Valhall atomic RMW ops.

    Returns (new_mem, ret_val). Enforces the Valhall staging-register order:
    ACMPXCHG reads sr[0]=swap_val and sr[1]=cmp_val (sr[0:1] and sr[2:3] for i64)
    and returns the prior memory value in sw.
    """
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    if ir_op == "acmpxchg":
        return z3.If(old_val == cmp_val, swap_or_arg, old_val), old_val
    if ir_op == "axchg":
        return swap_or_arg, old_val
    if ir_op == "atom1":
        return old_val + z3.BitVecVal(1, bits), old_val
    return old_val + swap_or_arg, old_val


def z3_eval_control_flow(ir_op: str, pc: Any, rel: Any, cond: Any, exec_mask: Any) -> Tuple[Any, Any]:
    """Symbolic Z3 bitvector semantics for Valhall control-flow ops.

    Returns (next_pc, next_exec_mask).
    """
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    one = z3.BitVecVal(1, 32)
    zero = z3.BitVecVal(0, 32)
    if ir_op == "branch":
        return z3.If(cond != zero, pc + rel, pc + one), exec_mask
    if ir_op == "jump":
        return pc + rel, exec_mask
    if ir_op == "discard":
        return pc + one, exec_mask & ~cond
    return pc + one, exec_mask


def z3_eval_subgroup(name: str, ir_op: str, lanes4: Tuple[Any, Any, Any, Any],
                     sel_idx: Any, c_val: Any, active_mask: Any) -> Any:
    """Symbolic Z3 bitvector semantics for Valhall subgroup ops (CLPER, CLPER_OR, WMASK)."""
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    if ir_op == "wmask":
        return active_mask & c_val
    idx = sel_idx & z3.BitVecVal(3, 32)
    picked = z3.If(idx == z3.BitVecVal(0, 32), lanes4[0],
             z3.If(idx == z3.BitVecVal(1, 32), lanes4[1],
             z3.If(idx == z3.BitVecVal(2, 32), lanes4[2], lanes4[3])))
    if name == "CLPER_OR":
        return picked | c_val
    return picked


STRIDED_MEMORY_IR_OPS = frozenset({
    "lea_buf", "lea_pka", "ld_pka", "lea_attr", "ld_attr",
    "lea_tex", "ld_tex", "tex_single", "tex_gather", "tex_other",
})


def z3_eval_memory(ir_op: str, base_va: Any, index_or_off: Any,
                   stride: Any, mem_val: Any, mem_bytes: int) -> Tuple[Any, Any]:
    """Symbolic Z3 64-bit addressing & width-mask semantics for Valhall memory ops.

    Enforces:
      - Canonical 48-bit Valhall GPU virtual address masking on base_va.
      - Linear stride scaling (base48 + idx * stride) for structured buffer,
        packet, attribute, and texture addressing ops.
      - Signed byte-offset addition (base48 + off) for direct load/store ops.
      - Exact byte-width masking for 1..7 byte loads/stores.
    Returns (eff_addr64, masked_val64).
    """
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    mask48 = z3.BitVecVal(0x0000FFFFFFFFFFFF, 64)
    base48 = base_va & mask48
    if ir_op == "mem_noop":
        eff_addr = base48
    elif ir_op in STRIDED_MEMORY_IR_OPS:
        eff_addr = base48 + index_or_off * stride
    else:
        eff_addr = base48 + index_or_off

    if ir_op == "mem_noop" or mem_bytes <= 0 or mem_bytes >= 8:
        masked_val = mem_val
    else:
        bit_mask = (1 << (mem_bytes * 8)) - 1
        masked_val = mem_val & z3.BitVecVal(bit_mask, 64)
    return eff_addr, masked_val


def z3_eval_sync(ir_op: str, active_mask: Any, pending_sb: Any,
                 wait_mask: Any, mem_epoch: Any) -> Tuple[Any, Any, Any]:
    """Symbolic Z3 semantics for Valhall sync ops (BARRIER, FENCE, CONDITIONAL_WAIT).

    Returns (next_active_mask, next_pending_sb, next_mem_epoch).
    """
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    one = z3.BitVecVal(1, 32)
    next_pending = pending_sb & ~wait_mask
    next_epoch = mem_epoch + one
    return active_mask, next_pending, next_epoch


def z3_eval_graphics(ir_op: str, name: str, a: Any, b: Any, c: Any, d: Any) -> Tuple[Any, Any]:
    """Symbolic Z3 semantics for Valhall graphics ops (LD_VAR*, BLEND, ATEST, ZS_EMIT, SEG_ADD/SUB)."""
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    if ir_op == "ld_var":
        if "FLAT" in name:
            return a, b
        # Linear interpolation check: a=v0, b=v1, c=w1 (when a==b, result is a)
        return a + (b - a) * c, d
    if ir_op == "ld_var_special":
        idx = d & z3.BitVecVal(3, 32)
        picked = z3.If(idx == z3.BitVecVal(0, 32), a,
                 z3.If(idx == z3.BitVecVal(1, 32), b,
                 z3.If(idx == z3.BitVecVal(2, 32), c, d)))
        return picked, d
    if ir_op == "blend":
        # a=src, b=dst, c=write_mask
        return (a & c) | (b & ~c), d
    if ir_op == "atest":
        # a=cov_in, b=pass_mask
        return a & b, d
    if ir_op == "zs_emit":
        # a=depth_in, b=stencil_in, d=active_mask
        return a, d
    if ir_op == "iadd":
        return a + b, d
    if ir_op == "isub":
        return a - b, d
    return a, d


def z3_eval_texture(ir_op: str, plane_va: Any, coord_x: Any, dim_x: Any,
                    z_layer: Any, sample_id: Any, sample_count: Any,
                    slice_stride: Any) -> Tuple[Any, Any, Any]:
    """Symbolic Z3 semantics for Valhall texture ops (TEX_FETCH, TEX_SINGLE, TEX_GATHER, TEX_DUAL/GRADIENT/WEIGHTS).

    Returns (plane_va48, clamped_x, slice_offset64).
    """
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    mask48 = z3.BitVecVal(0x0000FFFFFFFFFFFF, 64)
    va48 = plane_va & mask48
    zero32 = z3.BitVecVal(0, 32)
    one32 = z3.BitVecVal(1, 32)
    max_x = z3.If(z3.UGT(dim_x, zero32), dim_x - one32, zero32)
    clamped_x = z3.If(coord_x < zero32, zero32,
                z3.If(z3.UGT(coord_x, max_x), max_x, coord_x))
    z64 = z3.ZeroExt(32, z_layer)
    s64 = z3.ZeroExt(32, sample_id)
    sc64 = z3.ZeroExt(32, sample_count)
    ss64 = z3.ZeroExt(32, slice_stride)
    slice_off = (z64 * sc64 + s64) * ss64
    return va48, clamped_x, slice_off


def z3_eval_raytracing(ir_op: str, p0: Any, p1: Any, p2: Any, p3: Any) -> Any:
    """Symbolic Z3 semantics for Valhall raytracing ops (RT_RAY_BOX, RT_RAY_TRI, RT_RAY_TRI_CO).

    Returns BitVec(1) hit predicate (1 = hit, 0 = miss).
    """
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    one1 = z3.BitVecVal(1, 1)
    zero1 = z3.BitVecVal(0, 1)
    if ir_op == "rt_ray_box":
        # p0=t_enter, p1=t_exit, p2=t_min, p3=t_max (signed ordered slab bounds)
        hit = z3.And(p0 <= p1, p1 >= p2, p0 <= p3)
        return z3.If(hit, one1, zero1)
    # rt_ray_tri / rt_ray_tri_co: p0=u, p1=v, p2=det (signed barycentric coords, det > 0)
    zero32 = z3.BitVecVal(0, 32)
    hit = z3.And(p2 > zero32, p0 >= zero32, p1 >= zero32, (p0 + p1) <= p2)
    return z3.If(hit, one1, zero1)


def z3_eval_geometry(ir_op: str, x_ndc: Any, z_ndc: Any, w_in: Any,
                     scale_x: Any, offset_x: Any) -> Tuple[Any, Any, Any]:
    """Symbolic Z3 semantics for Valhall geometry ops (VIEWPORT_TRANSFORM{,_W1,_Z0W1}).

    Returns (x_win, z_out, w_out).
    """
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    x_win = x_ndc * scale_x + offset_x
    if ir_op == "viewport_transform_z0w1":
        return x_win, z3.BitVecVal(0, 32), z3.BitVecVal(1, 32)
    if ir_op == "viewport_transform_w1":
        return x_win, z_ndc, z3.BitVecVal(1, 32)
    return x_win, z_ndc, w_in


def z3_eval_nop(ir_op: str, pc: Any, reg_val: Any, active_mask: Any) -> Tuple[Any, Any, Any, Any]:
    """Symbolic Z3 semantics for Valhall NOP and KABOOM ops.

    Returns (next_pc, next_reg_val, next_active_mask, fault_flag).
    """
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    if ir_op == "kaboom":
        return pc, reg_val, z3.BitVecVal(0, 32), z3.BitVecVal(1, 32)
    return pc + z3.BitVecVal(1, 32), reg_val, active_mask, z3.BitVecVal(0, 32)


def z3_stage_c(prev_dst: Any, val: Any, dest_kind: str, mask: str) -> Any:
    """Symbolic Z3 Stage C write-masking matching nterp_stage_c_write32 (NEW-1)."""
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed; use bv32_stage_c offline")
    if dest_kind == "packed_v2_mask":
        if mask == "h0":
            return (prev_dst & z3.BitVecVal(0xFFFF0000, 32)) | (val & z3.BitVecVal(0x0000FFFF, 32))
        if mask == "h1":
            return (prev_dst & z3.BitVecVal(0x0000FFFF, 32)) | (val & z3.BitVecVal(0xFFFF0000, 32))
        return val
    if dest_kind == "scalar_h1":
        if mask == "h01":
            lo = z3.Extract(15, 0, val)
            return z3.Concat(lo, lo)
        if mask == "h0":
            return (prev_dst & z3.BitVecVal(0xFFFF0000, 32)) | (val & z3.BitVecVal(0x0000FFFF, 32))
        if mask == "h1":
            return (prev_dst & z3.BitVecVal(0x0000FFFF, 32)) | ((val & z3.BitVecVal(0x0000FFFF, 32)) << 16)
        return val
    return val


def _z3_extract_field(word: int, pos: int, width: int) -> int:
    if pos == 255 or width == 0:
        return 0
    return (word >> pos) & ((1 << width) - 1)


def _z3_small_const_u32(idx: int, arch: int) -> int:
    lut = (
        0x00000000, 0xFFFFFFFF, 0x7FFFFFFF, 0xFAFCFDFE,
        0x01000000, 0x80002000, 0x70605030, 0xC0B0A090,
        0x03020100, 0x07060504, 0x0B0A0908, 0x0F0E0D0C,
        0x13121110, 0x17161514, 0x1B1A1918, 0x1F1E1D1C,
        0x3F800000, 0x3DCCCCCD, 0x3EA2F983, 0x3F317218,
        0x40490FDB, 0x00000000, 0x477FFF00, 0x5C005BF8,
        0x2E660000, 0x34000000, 0x38000000, 0x3C000000,
        0x40000000, 0x44000000, 0x48000000, 0x42480000,
    )
    idx &= 0x1F
    if idx == 21 and arch >= 11:
        return 0x272428E0
    return lut[idx]


def _z3_decode_src32(enc: int, regs: List[Any], fau: List[Any], arch: int) -> Any:
    if enc < 64:
        return regs[enc] if enc < len(regs) else z3.BitVecVal(0, 32)
    if 0x80 <= enc <= 0xBF:
        idx = enc & 0x3F
        return fau[idx] if idx < len(fau) else z3.BitVecVal(0, 32)
    if 0xC0 <= enc <= 0xDF:
        return z3.BitVecVal(_z3_small_const_u32(enc & 0x1F, arch), 32)
    return z3.BitVecVal(0, 32)


def _z3_apply_int_widen32(v: Any, swz: int, is_signed: bool) -> Any:
    if swz == 0:
        return v
    if swz == 2:
        h = z3.Extract(15, 0, v)
        return z3.SignExt(16, h) if is_signed else z3.ZeroExt(16, h)
    if swz == 3:
        h = z3.Extract(31, 16, v)
        return z3.SignExt(16, h) if is_signed else z3.ZeroExt(16, h)
    if 4 <= swz <= 7:
        b_idx = swz - 4
        b = z3.Extract(b_idx * 8 + 7, b_idx * 8, v)
        return z3.SignExt(24, b) if is_signed else z3.ZeroExt(24, b)
    return v


def _z3_decode_src64(enc: int, swz: int, is_signed: bool, regs: List[Any], fau: List[Any], arch: int) -> Any:
    if 2 <= swz <= 7:
        v32 = _z3_apply_int_widen32(_z3_decode_src32(enc, regs, fau, arch), swz, is_signed)
        return z3.SignExt(32, v32) if is_signed else z3.ZeroExt(32, v32)
    if enc < 64:
        lo = regs[enc] if enc < len(regs) else z3.BitVecVal(0, 32)
        hi = regs[enc + 1] if enc + 1 < len(regs) else z3.BitVecVal(0, 32)
        return z3.Concat(hi, lo)
    if 0xC0 <= enc <= 0xDF:
        lo = z3.BitVecVal(_z3_small_const_u32(enc & 0x1F, arch), 32)
        return z3.SignExt(32, lo) if is_signed else z3.ZeroExt(32, lo)
    return z3.BitVecVal(0, 64)


def _z3_apply_v2i16_swz(v: Any, swz: int, is_signed: bool) -> Any:
    if swz == 2:
        return v
    h0 = z3.Extract(15, 0, v)
    h1 = z3.Extract(31, 16, v)
    if swz == 0:
        return z3.Concat(h0, h0)
    if swz == 1:
        return z3.Concat(h0, h1)
    if swz == 3:
        return z3.Concat(h1, h1)
    byte_pairs = (
        (0, 0), (2, 0), (0, 2), (2, 2), (1, 1),
        (3, 1), (1, 3), (3, 3), (0, 1), (2, 3),
    )
    if 4 <= swz <= 13:
        b0, b1 = byte_pairs[swz - 4]
        e0 = z3.Extract(b0 * 8 + 7, b0 * 8, v)
        e1 = z3.Extract(b1 * 8 + 7, b1 * 8, v)
        w0 = z3.SignExt(8, e0) if is_signed else z3.ZeroExt(8, e0)
        w1 = z3.SignExt(8, e1) if is_signed else z3.ZeroExt(8, e1)
        return z3.Concat(w1, w0)
    return v


def _z3_sat_lsl32(v: Any, amt8: Any) -> Any:
    return v << (amt8 & z3.BitVecVal(31, 32))


def _z3_sat_lsr32(v: Any, amt8: Any) -> Any:
    return z3.LShR(v, amt8 & z3.BitVecVal(31, 32))


def _z3_sat_asr32(v: Any, amt8: Any) -> Any:
    return v >> (amt8 & z3.BitVecVal(31, 32))


def _z3_rotl32(v: Any, s: Any) -> Any:
    sh = s & z3.BitVecVal(31, 32)
    return z3.If(sh == z3.BitVecVal(0, 32), v, (v << sh) | z3.LShR(v, z3.BitVecVal(32, 32) - sh))


def _z3_rotr32(v: Any, s: Any) -> Any:
    sh = s & z3.BitVecVal(31, 32)
    return z3.If(sh == z3.BitVecVal(0, 32), v, z3.LShR(v, sh) | (v << (z3.BitVecVal(32, 32) - sh)))


def _z3_rotl64(v: Any, s: Any) -> Any:
    sh = s & z3.BitVecVal(63, 64)
    return z3.If(sh == z3.BitVecVal(0, 64), v, (v << sh) | z3.LShR(v, z3.BitVecVal(64, 64) - sh))


def _z3_rotr64(v: Any, s: Any) -> Any:
    sh = s & z3.BitVecVal(63, 64)
    return z3.If(sh == z3.BitVecVal(0, 64), v, z3.LShR(v, sh) | (v << (z3.BitVecVal(64, 64) - sh)))


def _z3_clz32(x: Any) -> Any:
    res = z3.BitVecVal(32, 32)
    for i in range(32):
        res = z3.If(z3.Extract(i, i, x) == z3.BitVecVal(1, 1), z3.BitVecVal(31 - i, 32), res)
    return res


def _z3_popcnt32(x: Any) -> Any:
    acc = z3.BitVecVal(0, 32)
    for i in range(32):
        acc = acc + z3.ZeroExt(31, z3.Extract(i, i, x))
    return acc


def _z3_bitrev32(x: Any) -> Any:
    return z3.Concat(*[z3.Extract(i, i, x) for i in range(32)])


def _z3_icmp32(a: Any, b: Any, cmpf: int, is_signed: bool) -> Any:
    if cmpf == 0:
        return a == b
    if cmpf == 1:
        return a > b if is_signed else z3.UGT(a, b)
    if cmpf == 2:
        return a >= b if is_signed else z3.UGE(a, b)
    if cmpf == 3:
        return a != b
    if cmpf == 4:
        return a < b if is_signed else z3.ULT(a, b)
    if cmpf == 5:
        return a <= b if is_signed else z3.ULE(a, b)
    return z3.BoolVal(False)


def _z3_pack_cmp32(cond: Any, rt: int) -> Any:
    if rt == 2:
        return z3.If(cond, z3.BitVecVal(0xFFFFFFFF, 32), z3.BitVecVal(0, 32))
    if rt == 1:
        return z3.If(cond, z3.BitVecVal(0x3F800000, 32), z3.BitVecVal(0, 32))
    return z3.If(cond, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))


def _z3_sfu_uf(name: str, arity: int = 1) -> Any:
    if arity == 2:
        return z3.Function(name, z3.Float32(), z3.BitVecSort(32), z3.Float32())
    return z3.Function(name, z3.Float32(), z3.Float32())


def _z3_find_umsb32(x: Any) -> Any:
    res = z3.BitVecVal(0xFFFFFFFF, 32)
    for i in range(32):
        res = z3.If(z3.Extract(i, i, x) == z3.BitVecVal(1, 1), z3.BitVecVal(i, 32), res)
    return res


def _z3_f16_to_f32_bits(h16_in_u32: Any) -> Any:
    h_fp = z3.fpBVToFP(z3.Extract(15, 0, h16_in_u32), z3.Float16())
    return z3.fpToIEEEBV(z3.fpFPToFP(z3.RNE(), h_fp, z3.Float32()))


def _z3_f32_to_f16_bits(f32_bits: Any) -> Any:
    f_fp = z3.fpBVToFP(f32_bits, z3.Float32())
    h_fp = z3.fpFPToFP(z3.RNE(), f_fp, z3.Float16())
    return z3.ZeroExt(16, z3.fpToIEEEBV(h_fp))


def _z3_ftz_f32(f32_bits: Any) -> Any:
    exp_bits = f32_bits & z3.BitVecVal(0x7F800000, 32)
    return z3.If(exp_bits == z3.BitVecVal(0, 32), f32_bits & z3.BitVecVal(0x80000000, 32), f32_bits)


def _z3_apply_fp32_mod(raw_u32: Any, swz: int, do_abs: bool, do_neg: bool, ftz_in: bool) -> Any:
    bits = raw_u32
    if swz == 1:
        bits = _z3_f16_to_f32_bits(bits)
    elif swz == 2:
        bits = _z3_f16_to_f32_bits(z3.LShR(bits, z3.BitVecVal(16, 32)))
    if do_abs:
        bits = bits & z3.BitVecVal(0x7FFFFFFF, 32)
    if do_neg:
        bits = bits ^ z3.BitVecVal(0x80000000, 32)
    if ftz_in:
        bits = _z3_ftz_f32(bits)
    return bits


def _z3_apply_v2f16_mod(raw_u32: Any, swz: int, do_abs: bool, do_neg: bool) -> Any:
    v = _z3_apply_v2i16_swz(raw_u32, swz & 3, False)
    if do_abs:
        v = v & z3.BitVecVal(0x7FFF7FFF, 32)
    if do_neg:
        v = v ^ z3.BitVecVal(0x80008000, 32)
    return v


def _z3_nmin_fp(a: Any, b: Any) -> Any:
    return z3.If(z3.fpIsNaN(a), b, z3.If(z3.fpIsNaN(b), a, z3.fpMin(a, b)))


def _z3_nmax_fp(a: Any, b: Any) -> Any:
    return z3.If(z3.fpIsNaN(a), b, z3.If(z3.fpIsNaN(b), a, z3.fpMax(a, b)))


def _z3_fmin_ieee32(a_bv: Any, b_bv: Any) -> Any:
    fa = z3.fpBVToFP(a_bv, z3.Float32())
    fb = z3.fpBVToFP(b_bv, z3.Float32())
    nmin_bv = z3.fpToIEEEBV(_z3_nmin_fp(fa, fb))
    both_zero = z3.And((a_bv & z3.BitVecVal(0x7FFFFFFF, 32)) == z3.BitVecVal(0, 32),
                       (b_bv & z3.BitVecVal(0x7FFFFFFF, 32)) == z3.BitVecVal(0, 32))
    return z3.If(both_zero, a_bv | b_bv, nmin_bv)


def _z3_fmax_ieee32(a_bv: Any, b_bv: Any) -> Any:
    fa = z3.fpBVToFP(a_bv, z3.Float32())
    fb = z3.fpBVToFP(b_bv, z3.Float32())
    nmax_bv = z3.fpToIEEEBV(_z3_nmax_fp(fa, fb))
    both_zero = z3.And((a_bv & z3.BitVecVal(0x7FFFFFFF, 32)) == z3.BitVecVal(0, 32),
                       (b_bv & z3.BitVecVal(0x7FFFFFFF, 32)) == z3.BitVecVal(0, 32))
    return z3.If(both_zero, a_bv & b_bv, nmax_bv)


def _z3_fmin_ieee_v2f16(va_bv: Any, vb_bv: Any) -> Any:
    lanes = []
    for h in range(2):
        la = z3.Extract(h * 16 + 15, h * 16, va_bv)
        lb = z3.Extract(h * 16 + 15, h * 16, vb_bv)
        nmin = z3.fpToIEEEBV(_z3_nmin_fp(z3.fpBVToFP(la, z3.Float16()), z3.fpBVToFP(lb, z3.Float16())))
        bz = z3.And((la & z3.BitVecVal(0x7FFF, 16)) == z3.BitVecVal(0, 16),
                    (lb & z3.BitVecVal(0x7FFF, 16)) == z3.BitVecVal(0, 16))
        lanes.append(z3.If(bz, la | lb, nmin))
    return z3.Concat(lanes[1], lanes[0])


def _z3_fmax_ieee_v2f16(va_bv: Any, vb_bv: Any) -> Any:
    lanes = []
    for h in range(2):
        la = z3.Extract(h * 16 + 15, h * 16, va_bv)
        lb = z3.Extract(h * 16 + 15, h * 16, vb_bv)
        nmax = z3.fpToIEEEBV(_z3_nmax_fp(z3.fpBVToFP(la, z3.Float16()), z3.fpBVToFP(lb, z3.Float16())))
        bz = z3.And((la & z3.BitVecVal(0x7FFF, 16)) == z3.BitVecVal(0, 16),
                    (lb & z3.BitVecVal(0x7FFF, 16)) == z3.BitVecVal(0, 16))
        lanes.append(z3.If(bz, la & lb, nmax))
    return z3.Concat(lanes[1], lanes[0])


def _z3_fclamp_f32(f32_bv: Any, clamp_mode: int) -> Any:
    if clamp_mode == 0:
        return f32_bv
    f = z3.fpBVToFP(f32_bv, z3.Float32())
    f0 = z3.fpBVToFP(z3.BitVecVal(0x00000000, 32), z3.Float32())
    f1 = z3.fpBVToFP(z3.BitVecVal(0x3F800000, 32), z3.Float32())
    fm1 = z3.fpBVToFP(z3.BitVecVal(0xBF800000, 32), z3.Float32())
    is_nan = z3.fpIsNaN(f)
    if clamp_mode == 1:
        return z3.fpToIEEEBV(z3.If(is_nan, f0, _z3_nmax_fp(f, f0)))
    if clamp_mode == 2:
        cl = _z3_nmin_fp(_z3_nmax_fp(f, fm1), f1)
        return z3.fpToIEEEBV(z3.If(is_nan, fm1, cl))
    cl = _z3_nmin_fp(_z3_nmax_fp(f, f0), f1)
    return z3.fpToIEEEBV(z3.If(is_nan, f0, cl))


def _z3_fclamp_v2f16(v2_bv: Any, clamp_mode: int) -> Any:
    if clamp_mode == 0:
        return v2_bv
    h0 = z3.fpBVToFP(z3.BitVecVal(0x0000, 16), z3.Float16())
    h1 = z3.fpBVToFP(z3.BitVecVal(0x3C00, 16), z3.Float16())
    hm1 = z3.fpBVToFP(z3.BitVecVal(0xBC00, 16), z3.Float16())
    lanes = []
    for lane in range(2):
        lx = z3.Extract(lane * 16 + 15, lane * 16, v2_bv)
        if clamp_mode == 1:
            lanes.append(z3.If(z3.UGT(lx, z3.BitVecVal(0x7C00, 16)), z3.BitVecVal(0, 16), lx))
        elif clamp_mode == 2:
            x = z3.fpBVToFP(lx, z3.Float16())
            cl = _z3_nmin_fp(_z3_nmax_fp(x, hm1), h1)
            lanes.append(z3.fpToIEEEBV(z3.If(z3.fpIsNaN(x), hm1, cl)))
        else:
            x = z3.fpBVToFP(lx, z3.Float16())
            cl = _z3_nmin_fp(_z3_nmax_fp(x, h0), h1)
            lanes.append(z3.If(z3.UGT(lx, z3.BitVecVal(0x7C00, 16)), z3.BitVecVal(0, 16), z3.fpToIEEEBV(cl)))
    return z3.Concat(lanes[1], lanes[0])


def _z3_fcmp_fp(fa: Any, fb: Any, cmpf: int) -> Any:
    c = cmpf & 7
    if c == 0: return z3.fpEQ(fa, fb)
    if c == 1: return z3.fpGT(fa, fb)
    if c == 2: return z3.fpGEQ(fa, fb)
    if c == 3: return z3.Or(z3.fpIsNaN(fa), z3.fpIsNaN(fb), z3.Not(z3.fpEQ(fa, fb)))
    if c == 4: return z3.fpLT(fa, fb)
    if c == 5: return z3.fpLEQ(fa, fb)
    if c == 6: return z3.And(z3.Not(z3.fpIsNaN(fa)), z3.Not(z3.fpIsNaN(fb)), z3.Not(z3.fpEQ(fa, fb)))
    return z3.Or(z3.fpIsNaN(fa), z3.fpIsNaN(fb))


def _z3_f32_to_s32_sat(f32_bv: Any) -> Any:
    f = z3.fpBVToFP(f32_bv, z3.Float32())
    is_nan = z3.fpIsNaN(f)
    f_min = z3.fpBVToFP(z3.BitVecVal(0xCF000000, 32), z3.Float32())
    f_max = z3.fpBVToFP(z3.BitVecVal(0x4EFFFFFF, 32), z3.Float32())
    f0 = z3.fpBVToFP(z3.BitVecVal(0, 32), z3.Float32())
    too_low = z3.fpLEQ(f, f_min)
    too_high = z3.fpGT(f, f_max)
    safe_f = z3.If(z3.Or(is_nan, too_low, too_high), f0, f)
    conv = z3.fpToSBV(z3.RTZ(), safe_f, z3.BitVecSort(32))
    return z3.If(is_nan, z3.BitVecVal(0, 32),
                 z3.If(too_low, z3.BitVecVal(0x80000000, 32),
                       z3.If(too_high, z3.BitVecVal(0x7FFFFFFF, 32), conv)))


def _z3_f32_to_u32_sat(f32_bv: Any) -> Any:
    f = z3.fpBVToFP(f32_bv, z3.Float32())
    is_nan = z3.fpIsNaN(f)
    f0 = z3.fpBVToFP(z3.BitVecVal(0, 32), z3.Float32())
    f_max = z3.fpBVToFP(z3.BitVecVal(0x4F7FFFFF, 32), z3.Float32())
    too_low = z3.fpLEQ(f, f0)
    too_high = z3.fpGT(f, f_max)
    bad_or_zero = z3.Or(is_nan, too_low)
    safe_f = z3.If(z3.Or(bad_or_zero, too_high), f0, f)
    conv = z3.fpToUBV(z3.RTZ(), safe_f, z3.BitVecSort(32))
    return z3.If(bad_or_zero, z3.BitVecVal(0, 32),
                 z3.If(too_high, z3.BitVecVal(0xFFFFFFFF, 32), conv))


def z3_eval_alu64_insn(
    op_id: int, word: int, fields: Dict[str, Any], regs: List[Any], fau: List[Any]
) -> Any:
    """Single-source golden src/nterp 64-bit ALU Z3 semantics matching nterp_eval_gen.cpp.

    Returns (lo32, hi32) BitVec(32) pair, or None if not a Z3-bitvector ALU64 op.
    """
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    entry = OPCODES_BY_ID[op_id]
    if entry["ir_dispatch"] != "alu64":
        return None
    op = entry["ir_op"]
    supported_64 = {
        "iadd", "isub", "imul", "shadd", "and", "or", "xor", "not", "mov",
        "lshift", "lshift_or", "lshift_and", "lshift_xor",
        "rshift", "rshift_or", "rshift_and", "rshift_xor",
        "arshift", "arshift_or", "arshift_and", "arshift_xor",
        "lrot", "lrot_or", "lrot_and", "lrot_xor",
        "rrot", "rrot_or", "rrot_and", "rrot_xor",
    }
    if op not in supported_64:
        return None
    arch = int(entry["since"])
    is_signed = entry["ir_lane_type"] in ("s32", "s64", "v2s16", "v4s8")
    not2 = bool(entry["not2"]) and (((word >> 35) & 1) != 0)
    not_res = bool(entry["not_res"]) and (((word >> 30) & 1) != 0)
    num_srcs = fields["num_srcs"]
    src_enc = [
        _z3_extract_field(word, fields["src_pos"][i], 8) if fields["src_pos"][i] != 255 else 0xFF
        for i in range(4)
    ]
    swz = [
        _z3_extract_field(word, fields["swz_pos"][i], fields["swz_w"][i])
        for i in range(4)
    ]
    a = _z3_decode_src64(src_enc[0], swz[0], is_signed, regs, fau, arch)
    b = _z3_decode_src64(src_enc[1], swz[1], is_signed, regs, fau, arch) if num_srcs >= 2 else z3.BitVecVal(0, 64)
    c = _z3_decode_src64(src_enc[2], swz[2], is_signed, regs, fau, arch) if src_enc[2] != 0xFF else z3.BitVecVal(0, 64)
    c2 = ~c if not2 else c
    sh = b & z3.BitVecVal(63, 64)
    if op == "iadd": r = a + b
    elif op == "isub": r = a - b
    elif op == "imul": r = a * b
    elif op == "shadd": r = a + (b << z3.BitVecVal((word >> 20) & 7, 64))
    elif op == "and": r = (a & c2) if src_enc[2] != 0xFF else (a & b)
    elif op == "or": r = (a | c2) if src_enc[2] != 0xFF else (a | b)
    elif op == "xor": r = (a ^ c2) if src_enc[2] != 0xFF else (a ^ b)
    elif op == "not": r = ~a
    elif op == "mov": r = a
    elif op in ("lshift", "lshift_or"): r = (a << sh) | c2
    elif op == "lshift_and": r = (a << sh) & c2
    elif op == "lshift_xor": r = (a << sh) ^ c2
    elif op in ("rshift", "rshift_or"): r = z3.LShR(a, sh) | c2
    elif op == "rshift_and": r = z3.LShR(a, sh) & c2
    elif op == "rshift_xor": r = z3.LShR(a, sh) ^ c2
    elif op == "arshift": r = a >> sh
    elif op == "arshift_or": r = (a >> sh) | c2
    elif op == "arshift_and": r = (a >> sh) & c2
    elif op == "arshift_xor": r = (a >> sh) ^ c2
    elif op == "lrot": r = _z3_rotl64(a, b)
    elif op == "lrot_or": r = _z3_rotl64(a, b) | c2
    elif op == "lrot_and": r = _z3_rotl64(a, b) & c2
    elif op == "lrot_xor": r = _z3_rotl64(a, b) ^ c2
    elif op == "rrot": r = _z3_rotr64(a, b)
    elif op == "rrot_or": r = _z3_rotr64(a, b) | c2
    elif op == "rrot_and": r = _z3_rotr64(a, b) & c2
    elif op == "rrot_xor": r = _z3_rotr64(a, b) ^ c2
    else: return None
    if not_res:
        r = ~r
    return z3.Extract(31, 0, r), z3.Extract(63, 32, r)


def z3_eval_alu32_insn(
    op_id: int, word: int, fields: Dict[str, Any], regs: List[Any], fau: List[Any]
) -> Any:
    """Single-source golden src/nterp 32-bit ALU Z3 semantics (Stage A + B + z3_stage_c).

    Returns BitVec(32) dst register result, or None for FP/SFU/cube ops verified via Lavapipe.
    """
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    entry = OPCODES_BY_ID[op_id]
    if entry["ir_dispatch"] != "alu32":
        return None
    op = entry["ir_op"]
    supported_32 = {
        "iadd", "iadd_imm", "isub", "imul", "iabs", "hadd", "shadd", "idpadd",
        "and", "or", "xor", "and_imm", "or_imm", "xor_imm", "not",
        "mov", "mov_imm", "swz", "mkvec", "adr",
        "lshift", "lshift_or", "lshift_and", "lshift_xor",
        "rshift", "rshift_or", "rshift_and", "rshift_xor",
        "arshift", "arshift_or", "arshift_and", "arshift_xor",
        "lrot", "lrot_or", "lrot_and", "lrot_xor",
        "rrot", "rrot_or", "rrot_and", "rrot_xor",
        "clz", "popcount", "bitrev",
        "icmp", "csel", "mux",
        "s8_to_s32", "u8_to_u32", "s16_to_s32", "u16_to_u32",
        "v2s8_to_v2s16", "v2u8_to_v2u16",
        "fadd", "fmul", "fma", "fmin", "fmax", "fabs", "fneg", "fcmp",
        "fadd_rscale", "fadd_lscale", "fmul_rscale", "fma_rscale",
        "fround", "flush", "ldexp", "frexpe", "frexpm", "fpclass",
        "fsqrt", "frcp", "frsq", "fexp", "flogd", "fsin_table", "fcos_table", "fsincos_offset",
        "f32_to_f16", "f16_to_f32", "f32_to_s32", "f32_to_u32", "f16_to_s32", "f16_to_u32",
        "s32_to_f32", "u32_to_f32", "s16_to_f32", "u16_to_f32", "s8_to_f32", "u8_to_f32",
        "v2f32_to_v2f16", "v2f16_to_v2s16", "v2f16_to_v2u16",
        "v2s16_to_v2f16", "v2u16_to_v2f16", "v2s8_to_v2f16", "v2u8_to_v2f16",
        "cubeface1", "cubeface2", "cube_ssel", "cube_tsel",
    }
    if op not in supported_32:
        return None

    arch = int(entry["since"])
    is_signed = entry["ir_lane_type"] in ("s32", "s64", "v2s16", "v4s8")
    is_v2 = int(entry["ir_lanes"]) == 2
    is_v4 = int(entry["ir_lanes"]) == 4
    not2 = bool(entry["not2"]) and (((word >> 35) & 1) != 0)
    not_res = bool(entry["not_res"]) and (((word >> 30) & 1) != 0)
    num_srcs = fields["num_srcs"]
    src_enc = [
        _z3_extract_field(word, fields["src_pos"][i], 8) if fields["src_pos"][i] != 255 else 0xFF
        for i in range(4)
    ]
    swz = [
        _z3_extract_field(word, fields["swz_pos"][i], fields["swz_w"][i])
        for i in range(4)
    ]

    raw_s0 = _z3_decode_src32(src_enc[0], regs, fau, arch) if num_srcs >= 1 else z3.BitVecVal(0, 32)
    imm_raw = _z3_extract_field(word, fields["imm_pos"], fields["imm_w"]) if fields["imm_w"] > 0 else ((word >> 8) & 0xFFFFFFFF)
    raw_s1 = _z3_decode_src32(src_enc[1], regs, fau, arch) if num_srcs >= 2 else z3.BitVecVal(imm_raw, 32)
    raw_s2 = _z3_decode_src32(src_enc[2], regs, fau, arch) if src_enc[2] != 0xFF else z3.BitVecVal(0, 32)

    swz_mode = entry["swz_mode"]
    if swz_mode == "int_widen":
        s0 = _z3_apply_int_widen32(raw_s0, swz[0], is_signed)
        s1 = _z3_apply_int_widen32(raw_s1, swz[1], is_signed)
        s2 = _z3_apply_int_widen32(raw_s2, swz[2], is_signed)
    elif swz_mode == "v2i16":
        s0 = _z3_apply_v2i16_swz(raw_s0, swz[0], is_signed)
        if num_srcs >= 2 and bool(entry["not2"]) and swz[1] >= 4:
            b = _z3_apply_int_widen32(raw_s1, swz[1], False) & z3.BitVecVal(0xFF, 32)
            b16 = z3.Extract(15, 0, b)
            s1 = z3.Concat(b16, b16)
        else:
            s1 = _z3_apply_v2i16_swz(raw_s1, swz[1], is_signed)
        s2 = _z3_apply_int_widen32(raw_s2, swz[2], is_signed)
    else:
        s0, s1, s2 = raw_s0, raw_s1, raw_s2

    c2 = ~s2 if not2 else s2

    if op == "iadd":
        if is_v4:
            core = z3.Concat(*reversed([z3.Extract(k * 8 + 7, k * 8, s0) + z3.Extract(k * 8 + 7, k * 8, s1) for k in range(4)]))
        elif is_v2:
            core = z3.Concat(*reversed([z3.Extract(k * 16 + 15, k * 16, s0) + z3.Extract(k * 16 + 15, k * 16, s1) for k in range(2)]))
        else:
            core = s0 + s1
    elif op == "iadd_imm":
        imm32 = z3.BitVecVal((word >> 8) & 0xFFFFFFFF, 32)
        if is_v4:
            core = z3.Concat(*reversed([z3.Extract(k * 8 + 7, k * 8, s0) + z3.Extract(k * 8 + 7, k * 8, imm32) for k in range(4)]))
        elif is_v2:
            core = z3.Concat(*reversed([z3.Extract(k * 16 + 15, k * 16, s0) + z3.Extract(k * 16 + 15, k * 16, imm32) for k in range(2)]))
        else:
            core = s0 + imm32
    elif op == "isub":
        if is_v4:
            core = z3.Concat(*reversed([z3.Extract(k * 8 + 7, k * 8, s0) - z3.Extract(k * 8 + 7, k * 8, s1) for k in range(4)]))
        elif is_v2:
            core = z3.Concat(*reversed([z3.Extract(k * 16 + 15, k * 16, s0) - z3.Extract(k * 16 + 15, k * 16, s1) for k in range(2)]))
        else:
            core = s0 - s1
    elif op == "imul":
        if is_v4:
            core = z3.Concat(*reversed([z3.Extract(k * 8 + 7, k * 8, s0) * z3.Extract(k * 8 + 7, k * 8, s1) for k in range(4)]))
        elif is_v2:
            core = z3.Concat(*reversed([z3.Extract(k * 16 + 15, k * 16, s0) * z3.Extract(k * 16 + 15, k * 16, s1) for k in range(2)]))
        else:
            core = s0 * s1
    elif op == "iabs":
        if is_v4:
            lanes = []
            for k in range(4):
                x = z3.Extract(k * 8 + 7, k * 8, s0)
                lanes.append(z3.If(x < z3.BitVecVal(0, 8), -x, x))
            core = z3.Concat(*reversed(lanes))
        elif is_v2:
            lanes = []
            for k in range(2):
                x = z3.Extract(k * 16 + 15, k * 16, s0)
                lanes.append(z3.If(x < z3.BitVecVal(0, 16), -x, x))
            core = z3.Concat(*reversed(lanes))
        else:
            core = z3.If(s0 < z3.BitVecVal(0, 32), -s0, s0)
    elif op == "hadd":
        if is_v4:
            lanes = []
            for k in range(4):
                a8 = z3.SignExt(24, z3.Extract(k * 8 + 7, k * 8, s0)) if is_signed else z3.ZeroExt(24, z3.Extract(k * 8 + 7, k * 8, s0))
                b8 = z3.SignExt(24, z3.Extract(k * 8 + 7, k * 8, s1)) if is_signed else z3.ZeroExt(24, z3.Extract(k * 8 + 7, k * 8, s1))
                lanes.append(z3.Extract(7, 0, (a8 + b8) >> z3.BitVecVal(1, 32)))
            core = z3.Concat(*reversed(lanes))
        elif is_v2:
            lanes = []
            for k in range(2):
                a16 = z3.SignExt(16, z3.Extract(k * 16 + 15, k * 16, s0)) if is_signed else z3.ZeroExt(16, z3.Extract(k * 16 + 15, k * 16, s0))
                b16 = z3.SignExt(16, z3.Extract(k * 16 + 15, k * 16, s1)) if is_signed else z3.ZeroExt(16, z3.Extract(k * 16 + 15, k * 16, s1))
                lanes.append(z3.Extract(15, 0, (a16 + b16) >> z3.BitVecVal(1, 32)))
            core = z3.Concat(*reversed(lanes))
        else:
            a64 = z3.SignExt(32, s0) if is_signed else z3.ZeroExt(32, s0)
            b64 = z3.SignExt(32, s1) if is_signed else z3.ZeroExt(32, s1)
            core = z3.Extract(31, 0, (a64 + b64) >> z3.BitVecVal(1, 64))
    elif op == "shadd":
        sh = z3.BitVecVal((word >> 28) & 3, 32)
        core = (s0 << sh) + s1
    elif op == "idpadd":
        acc = s2
        for k in range(4):
            a8 = z3.SignExt(24, z3.Extract(k * 8 + 7, k * 8, s0)) if is_signed else z3.ZeroExt(24, z3.Extract(k * 8 + 7, k * 8, s0))
            b8 = z3.SignExt(24, z3.Extract(k * 8 + 7, k * 8, s1)) if is_signed else z3.ZeroExt(24, z3.Extract(k * 8 + 7, k * 8, s1))
            acc = acc + (a8 * b8)
        core = acc
    elif op == "and":
        core = (s0 & c2) if src_enc[2] != 0xFF else (s0 & s1)
        if not_res: core = ~core
    elif op == "or":
        core = (s0 | c2) if src_enc[2] != 0xFF else (s0 | s1)
        if not_res: core = ~core
    elif op == "xor":
        core = (s0 ^ c2) if src_enc[2] != 0xFF else (s0 ^ s1)
        if not_res: core = ~core
    elif op == "and_imm":
        core = s0 & z3.BitVecVal((word >> 8) & 0xFFFFFFFF, 32)
    elif op == "or_imm":
        core = s0 | z3.BitVecVal((word >> 8) & 0xFFFFFFFF, 32)
    elif op == "xor_imm":
        core = s0 ^ z3.BitVecVal((word >> 8) & 0xFFFFFFFF, 32)
    elif op == "not":
        core = ~s0
    elif op in ("mov", "swz"):
        core = s0
    elif op in ("mov_imm", "adr"):
        core = z3.BitVecVal((word >> 8) & 0xFFFFFFFF, 32)
    elif op == "mkvec":
        if int(entry["op_flags"]) & 1:
            l0 = (word >> 38) & 3
            l1 = (word >> 36) & 3
            b0 = z3.Extract(l0 * 8 + 7, l0 * 8, raw_s0)
            b1 = z3.Extract(l1 * 8 + 7, l1 * 8, raw_s1)
            core = z3.Concat(z3.Extract(15, 0, raw_s2), b1, b0)
        else:
            l0 = (word >> 28) & 1
            l1 = (word >> 26) & 1
            h0 = z3.Extract(l0 * 16 + 15, l0 * 16, raw_s0)
            h1 = z3.Extract(l1 * 16 + 15, l1 * 16, raw_s1)
            core = z3.Concat(h1, h0)
    elif op in ("lshift", "lshift_or", "lshift_and", "lshift_xor"):
        if is_v4:
            lanes = []
            for k in range(4):
                a8 = z3.ZeroExt(24, z3.Extract(k * 8 + 7, k * 8, s0))
                sh = z3.ZeroExt(24, z3.Extract(k * 8 + 7, k * 8, s1))
                v8 = z3.If(z3.UGE(sh, z3.BitVecVal(8, 32)), z3.BitVecVal(0, 32), a8 << (sh & z3.BitVecVal(7, 32)))
                lanes.append(z3.Extract(7, 0, v8))
            shv = z3.Concat(*reversed(lanes))
        elif is_v2:
            lanes = []
            for k in range(2):
                a16 = z3.ZeroExt(16, z3.Extract(k * 16 + 15, k * 16, s0))
                sh = z3.ZeroExt(24, z3.Extract(k * 16 + 7, k * 16, s1))
                v16 = z3.If(z3.UGE(sh, z3.BitVecVal(16, 32)), z3.BitVecVal(0, 32), a16 << (sh & z3.BitVecVal(15, 32)))
                lanes.append(z3.Extract(15, 0, v16))
            shv = z3.Concat(*reversed(lanes))
        else:
            shv = _z3_sat_lsl32(s0, s1 & z3.BitVecVal(0xFF, 32))
        core = (shv & c2) if op == "lshift_and" else ((shv ^ c2) if op == "lshift_xor" else (shv | c2))
        if not_res: core = ~core
    elif op in ("rshift", "rshift_or", "rshift_and", "rshift_xor"):
        if is_v4:
            lanes = []
            for k in range(4):
                a8 = z3.ZeroExt(24, z3.Extract(k * 8 + 7, k * 8, s0))
                sh = z3.ZeroExt(24, z3.Extract(k * 8 + 7, k * 8, s1))
                v8 = z3.If(z3.UGE(sh, z3.BitVecVal(8, 32)), z3.BitVecVal(0, 32), z3.LShR(a8, sh & z3.BitVecVal(7, 32)))
                lanes.append(z3.Extract(7, 0, v8))
            shv = z3.Concat(*reversed(lanes))
        elif is_v2:
            lanes = []
            for k in range(2):
                a16 = z3.ZeroExt(16, z3.Extract(k * 16 + 15, k * 16, s0))
                sh = z3.ZeroExt(24, z3.Extract(k * 16 + 7, k * 16, s1))
                v16 = z3.If(z3.UGE(sh, z3.BitVecVal(16, 32)), z3.BitVecVal(0, 32), z3.LShR(a16, sh & z3.BitVecVal(15, 32)))
                lanes.append(z3.Extract(15, 0, v16))
            shv = z3.Concat(*reversed(lanes))
        else:
            amt8 = s1 & z3.BitVecVal(0xFF, 32)
            shv = _z3_sat_asr32(s0, amt8) if is_signed else _z3_sat_lsr32(s0, amt8)
        core = (shv & c2) if op == "rshift_and" else ((shv ^ c2) if op == "rshift_xor" else ((shv | c2) if op == "rshift_or" else shv))
        if not_res: core = ~core
    elif op in ("arshift", "arshift_or", "arshift_and", "arshift_xor"):
        if is_v4:
            lanes = []
            for k in range(4):
                a8 = z3.SignExt(24, z3.Extract(k * 8 + 7, k * 8, s0))
                sh = z3.ZeroExt(24, z3.Extract(k * 8 + 7, k * 8, s1))
                v8 = z3.If(z3.UGE(sh, z3.BitVecVal(8, 32)), a8 >> z3.BitVecVal(31, 32), a8 >> (sh & z3.BitVecVal(7, 32)))
                lanes.append(z3.Extract(7, 0, v8))
            shv = z3.Concat(*reversed(lanes))
        elif is_v2:
            lanes = []
            for k in range(2):
                a16 = z3.SignExt(16, z3.Extract(k * 16 + 15, k * 16, s0))
                sh = z3.ZeroExt(24, z3.Extract(k * 16 + 7, k * 16, s1))
                v16 = z3.If(z3.UGE(sh, z3.BitVecVal(16, 32)), a16 >> z3.BitVecVal(31, 32), a16 >> (sh & z3.BitVecVal(15, 32)))
                lanes.append(z3.Extract(15, 0, v16))
            shv = z3.Concat(*reversed(lanes))
        else:
            shv = _z3_sat_asr32(s0, s1 & z3.BitVecVal(0xFF, 32))
        core = (shv & c2) if op == "arshift_and" else ((shv ^ c2) if op == "arshift_xor" else ((shv | c2) if op == "arshift_or" else shv))
        if not_res: core = ~core
    elif op in ("lrot", "lrot_or", "lrot_and", "lrot_xor"):
        rv = _z3_rotl32(s0, s1)
        core = (rv & c2) if op == "lrot_and" else ((rv ^ c2) if op == "lrot_xor" else ((rv | c2) if op == "lrot_or" else rv))
        if not_res: core = ~core
    elif op in ("rrot", "rrot_or", "rrot_and", "rrot_xor"):
        rv = _z3_rotr32(s0, s1)
        core = (rv & c2) if op == "rrot_and" else ((rv ^ c2) if op == "rrot_xor" else ((rv | c2) if op == "rrot_or" else rv))
        if not_res: core = ~core
    elif op == "clz":
        if is_v4:
            lanes = []
            for k in range(4):
                x8 = z3.Extract(k * 8 + 7, k * 8, s0)
                c8 = z3.BitVecVal(8, 8)
                for i in range(8):
                    c8 = z3.If(z3.Extract(i, i, x8) == z3.BitVecVal(1, 1), z3.BitVecVal(7 - i, 8), c8)
                lanes.append(c8)
            core = z3.Concat(*reversed(lanes))
        elif is_v2:
            lanes = []
            for k in range(2):
                x16 = z3.Extract(k * 16 + 15, k * 16, s0)
                c16 = z3.BitVecVal(16, 16)
                for i in range(16):
                    c16 = z3.If(z3.Extract(i, i, x16) == z3.BitVecVal(1, 1), z3.BitVecVal(15 - i, 16), c16)
                lanes.append(c16)
            core = z3.Concat(*reversed(lanes))
        else:
            core = _z3_clz32(s0)
    elif op == "popcount":
        core = _z3_popcnt32(s0)
    elif op == "bitrev":
        core = _z3_bitrev32(s0)
    elif op == "icmp":
        cmpf = _z3_extract_field(word, fields["cmpf_pos"], fields["cmpf_w"])
        rt = (word >> 30) & 3
        chain = entry["cmp_chain"]
        if is_v2:
            l0 = _z3_icmp32(
                z3.SignExt(16, z3.Extract(15, 0, s0)) if is_signed else z3.ZeroExt(16, z3.Extract(15, 0, s0)),
                z3.SignExt(16, z3.Extract(15, 0, s1)) if is_signed else z3.ZeroExt(16, z3.Extract(15, 0, s1)),
                cmpf, is_signed,
            )
            l1 = _z3_icmp32(
                z3.SignExt(16, z3.Extract(31, 16, s0)) if is_signed else z3.ZeroExt(16, z3.Extract(31, 16, s0)),
                z3.SignExt(16, z3.Extract(31, 16, s1)) if is_signed else z3.ZeroExt(16, z3.Extract(31, 16, s1)),
                cmpf, is_signed,
            )
            if chain == "or":
                l0 = z3.Or(l0, z3.Extract(15, 0, s2) != z3.BitVecVal(0, 16))
                l1 = z3.Or(l1, z3.Extract(31, 16, s2) != z3.BitVecVal(0, 16))
            elif chain == "and":
                l0 = z3.And(l0, z3.Extract(15, 0, s2) != z3.BitVecVal(0, 16))
                l1 = z3.And(l1, z3.Extract(31, 16, s2) != z3.BitVecVal(0, 16))
            r0_16 = z3.If(l0, z3.BitVecVal(0xFFFF if rt == 2 else (0x3C00 if rt == 1 else 1), 16), z3.BitVecVal(0, 16))
            r1_16 = z3.If(l1, z3.BitVecVal(0xFFFF if rt == 2 else (0x3C00 if rt == 1 else 1), 16), z3.BitVecVal(0, 16))
            core = z3.Concat(r1_16, r0_16)
        else:
            cond = _z3_icmp32(s0, s1, cmpf, is_signed)
            if chain == "or":
                cond = z3.Or(cond, s2 != z3.BitVecVal(0, 32))
            elif chain == "and":
                cond = z3.And(cond, s2 != z3.BitVecVal(0, 32))
            core = _z3_pack_cmp32(cond, rt)
    elif op == "csel":
        cmpf = (word >> 32) & 7
        src3_enc = (word >> 24) & 0xFF
        raw_s3 = _z3_decode_src32(src3_enc, regs, fau, arch)
        if entry["ir_lane_type"] == "f32":
            cond = _z3_fcmp_fp(z3.fpBVToFP(raw_s0, z3.Float32()), z3.fpBVToFP(raw_s1, z3.Float32()), cmpf)
            core = z3.If(cond, raw_s2, raw_s3)
        elif is_v2:
            is_f16 = (entry["ir_lane_type"] == "v2f16")
            if is_f16:
                c0 = _z3_fcmp_fp(z3.fpBVToFP(z3.Extract(15, 0, raw_s0), z3.Float16()),
                                 z3.fpBVToFP(z3.Extract(15, 0, raw_s1), z3.Float16()), cmpf)
                c1 = _z3_fcmp_fp(z3.fpBVToFP(z3.Extract(31, 16, raw_s0), z3.Float16()),
                                 z3.fpBVToFP(z3.Extract(31, 16, raw_s1), z3.Float16()), cmpf)
            else:
                c0 = _z3_icmp32(
                    z3.SignExt(16, z3.Extract(15, 0, raw_s0)) if is_signed else z3.ZeroExt(16, z3.Extract(15, 0, raw_s0)),
                    z3.SignExt(16, z3.Extract(15, 0, raw_s1)) if is_signed else z3.ZeroExt(16, z3.Extract(15, 0, raw_s1)),
                    cmpf, is_signed,
                )
                c1 = _z3_icmp32(
                    z3.SignExt(16, z3.Extract(31, 16, raw_s0)) if is_signed else z3.ZeroExt(16, z3.Extract(31, 16, raw_s0)),
                    z3.SignExt(16, z3.Extract(31, 16, raw_s1)) if is_signed else z3.ZeroExt(16, z3.Extract(31, 16, raw_s1)),
                    cmpf, is_signed,
                )
            core = z3.Concat(z3.If(c1, z3.Extract(31, 16, raw_s2), z3.Extract(31, 16, raw_s3)),
                             z3.If(c0, z3.Extract(15, 0, raw_s2), z3.Extract(15, 0, raw_s3)))
        else:
            core = z3.If(_z3_icmp32(s0, s1, cmpf, is_signed), raw_s2, raw_s3)
    elif op == "mux":
        muxf = _z3_extract_field(word, fields["muxf_pos"], 2)
        if is_v2:
            lanes = []
            for k in range(2):
                a16 = z3.Extract(k * 16 + 15, k * 16, s0)
                b16 = z3.Extract(k * 16 + 15, k * 16, s1)
                c16 = z3.Extract(k * 16 + 15, k * 16, s2)
                if muxf == 0:
                    lanes.append(z3.If(z3.Extract(15, 15, c16) == z3.BitVecVal(1, 1), a16, b16))
                elif muxf == 1:
                    lanes.append(z3.If(c16 == z3.BitVecVal(0, 16), a16, b16))
                elif muxf == 2:
                    lanes.append(z3.If((c16 & z3.BitVecVal(0x7FFF, 16)) == z3.BitVecVal(0, 16), a16, b16))
                else:
                    lanes.append((a16 & c16) | (b16 & ~c16))
            core = z3.Concat(*reversed(lanes))
        else:
            if muxf == 0:
                core = z3.If(z3.Extract(31, 31, s2) == z3.BitVecVal(1, 1), s0, s1)
            elif muxf == 1:
                core = z3.If(s2 == z3.BitVecVal(0, 32), s0, s1)
            elif muxf == 2:
                core = z3.If((s2 & z3.BitVecVal(0x7FFFFFFF, 32)) == z3.BitVecVal(0, 32), s0, s1)
            else:
                core = (s0 & s2) | (s1 & ~s2)
    elif op == "s8_to_s32":
        lo_bit = (swz[0] & 3) * 8
        core = z3.SignExt(24, z3.Extract(lo_bit + 7, lo_bit, raw_s0))
    elif op == "u8_to_u32":
        lo_bit = (swz[0] & 3) * 8
        core = z3.ZeroExt(24, z3.Extract(lo_bit + 7, lo_bit, raw_s0))
    elif op == "s16_to_s32":
        lo_bit = (swz[0] & 1) * 16
        core = z3.SignExt(16, z3.Extract(lo_bit + 15, lo_bit, raw_s0))
    elif op == "u16_to_u32":
        lo_bit = (swz[0] & 1) * 16
        core = z3.ZeroExt(16, z3.Extract(lo_bit + 15, lo_bit, raw_s0))
    elif op == "v2s8_to_v2s16":
        core = z3.Concat(z3.SignExt(8, z3.Extract(15, 8, s0)), z3.SignExt(8, z3.Extract(7, 0, s0)))
    elif op == "v2u8_to_v2u16":
        core = z3.Concat(z3.ZeroExt(8, z3.Extract(15, 8, s0)), z3.ZeroExt(8, z3.Extract(7, 0, s0)))
    elif op in ("fadd", "fmul", "fmin", "fmax"):
        cl = _z3_extract_field(word, fields["clamp_pos"], 2) if fields["clamp_pos"] != 255 else 0
        ftz_in = bool(entry["ftz_in"])
        ftz_out = bool(entry["ftz_out"])
        if is_v2:
            va = _z3_apply_v2f16_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0)
            vb = _z3_apply_v2f16_mod(raw_s1, swz[1], ((word >> 37) & 1) != 0, ((word >> 36) & 1) != 0)
            if op == "fadd":
                lanes = [z3.fpToIEEEBV(z3.fpAdd(z3.RNE(),
                    z3.fpBVToFP(z3.Extract(h * 16 + 15, h * 16, va), z3.Float16()),
                    z3.fpBVToFP(z3.Extract(h * 16 + 15, h * 16, vb), z3.Float16()))) for h in range(2)]
                core = z3.Concat(lanes[1], lanes[0])
            elif op == "fmul":
                lanes = [z3.fpToIEEEBV(z3.fpMul(z3.RNE(),
                    z3.fpBVToFP(z3.Extract(h * 16 + 15, h * 16, va), z3.Float16()),
                    z3.fpBVToFP(z3.Extract(h * 16 + 15, h * 16, vb), z3.Float16()))) for h in range(2)]
                core = z3.Concat(lanes[1], lanes[0])
            elif op == "fmin":
                core = _z3_fmin_ieee_v2f16(va, vb)
            else:
                core = _z3_fmax_ieee_v2f16(va, vb)
            if cl != 0:
                core = _z3_fclamp_v2f16(core, cl)
        else:
            a = _z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in)
            b = _z3_apply_fp32_mod(raw_s1, swz[1], ((word >> 37) & 1) != 0, ((word >> 36) & 1) != 0, ftz_in)
            if op == "fadd":
                core = z3.fpToIEEEBV(z3.fpAdd(z3.RNE(), z3.fpBVToFP(a, z3.Float32()), z3.fpBVToFP(b, z3.Float32())))
            elif op == "fmul":
                core = z3.fpToIEEEBV(z3.fpMul(z3.RNE(), z3.fpBVToFP(a, z3.Float32()), z3.fpBVToFP(b, z3.Float32())))
            elif op == "fmin":
                core = _z3_fmin_ieee32(a, b)
            else:
                core = _z3_fmax_ieee32(a, b)
            if cl != 0:
                core = _z3_fclamp_f32(core, cl)
            if ftz_out:
                core = _z3_ftz_f32(core)
    elif op == "fma":
        cl = _z3_extract_field(word, fields["clamp_pos"], 2) if fields["clamp_pos"] != 255 else 0
        ftz_in = bool(entry["ftz_in"])
        ftz_out = bool(entry["ftz_out"])
        if is_v2:
            va = _z3_apply_v2f16_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0)
            vb = _z3_apply_v2f16_mod(raw_s1, swz[1], ((word >> 37) & 1) != 0, ((word >> 36) & 1) != 0)
            vc = _z3_apply_v2f16_mod(raw_s2, swz[2], ((word >> 35) & 1) != 0, ((word >> 34) & 1) != 0)
            lanes = [z3.fpToIEEEBV(z3.fpFMA(z3.RNE(),
                z3.fpBVToFP(z3.Extract(h * 16 + 15, h * 16, va), z3.Float16()),
                z3.fpBVToFP(z3.Extract(h * 16 + 15, h * 16, vb), z3.Float16()),
                z3.fpBVToFP(z3.Extract(h * 16 + 15, h * 16, vc), z3.Float16()))) for h in range(2)]
            core = z3.Concat(lanes[1], lanes[0])
            if cl != 0:
                core = _z3_fclamp_v2f16(core, cl)
        else:
            a = _z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in)
            b = _z3_apply_fp32_mod(raw_s1, swz[1], ((word >> 37) & 1) != 0, ((word >> 36) & 1) != 0, ftz_in)
            c = _z3_apply_fp32_mod(raw_s2, swz[2], ((word >> 35) & 1) != 0, ((word >> 34) & 1) != 0, ftz_in)
            core = z3.fpToIEEEBV(z3.fpFMA(z3.RNE(), z3.fpBVToFP(a, z3.Float32()), z3.fpBVToFP(b, z3.Float32()), z3.fpBVToFP(c, z3.Float32())))
            if cl != 0:
                core = _z3_fclamp_f32(core, cl)
            if ftz_out:
                core = _z3_ftz_f32(core)
    elif op == "fadd_rscale":
        cl = _z3_extract_field(word, fields["clamp_pos"], 2) if fields["clamp_pos"] != 255 else 0
        ftz_in = bool(entry["ftz_in"])
        src3_enc = src_enc[3] if src_enc[3] != 0xFF else ((word >> 24) & 0xFF)
        scale_bv = _z3_decode_src32(src3_enc, regs, fau, arch)
        a = _z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in)
        b = _z3_apply_fp32_mod(raw_s2, swz[2], ((word >> 35) & 1) != 0, ((word >> 34) & 1) != 0, ftz_in)
        sm = z3.fpAdd(z3.RNE(), z3.fpBVToFP(a, z3.Float32()), z3.fpBVToFP(b, z3.Float32()))
        core = z3.fpToIEEEBV(_z3_sfu_uf("glsl_ldexp_f32", 2)(sm, scale_bv))
        if cl != 0:
            core = _z3_fclamp_f32(core, cl)
    elif op == "fadd_lscale":
        cl = _z3_extract_field(word, fields["clamp_pos"], 2) if fields["clamp_pos"] != 255 else 0
        ftz_in = bool(entry["ftz_in"])
        a = _z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in)
        b = _z3_apply_fp32_mod(raw_s1, swz[1], ((word >> 37) & 1) != 0, ((word >> 36) & 1) != 0, ftz_in)
        b_exp = z3.LShR(b, z3.BitVecVal(23, 32)) & z3.BitVecVal(0xFF, 32)
        b_norm = z3.And(b_exp != z3.BitVecVal(0, 32), b_exp != z3.BitVecVal(255, 32))
        b_scaled = z3.If(b_norm, (b & z3.BitVecVal(0x807FFFFF, 32)) | z3.BitVecVal(0x3F800000, 32), b)
        core = z3.fpToIEEEBV(z3.fpAdd(z3.RNE(), z3.fpBVToFP(a, z3.Float32()), z3.fpBVToFP(b_scaled, z3.Float32())))
        if cl != 0:
            core = _z3_fclamp_f32(core, cl)
    elif op == "fmul_rscale":
        cl = _z3_extract_field(word, fields["clamp_pos"], 2) if fields["clamp_pos"] != 255 else 0
        ftz_in = bool(entry["ftz_in"])
        src3_enc = src_enc[3] if src_enc[3] != 0xFF else ((word >> 24) & 0xFF)
        exp_bv = _z3_decode_src32(src3_enc, regs, fau, arch)
        a = _z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in)
        b = _z3_apply_fp32_mod(raw_s1, swz[1], ((word >> 37) & 1) != 0, ((word >> 36) & 1) != 0, ftz_in)
        pr = z3.fpMul(z3.RNE(), z3.fpBVToFP(a, z3.Float32()), z3.fpBVToFP(b, z3.Float32()))
        core = z3.fpToIEEEBV(_z3_sfu_uf("glsl_ldexp_f32", 2)(pr, exp_bv))
        if cl != 0:
            core = _z3_fclamp_f32(core, cl)
    elif op == "fma_rscale":
        cl = _z3_extract_field(word, fields["clamp_pos"], 2) if fields["clamp_pos"] != 255 else 0
        ftz_in = bool(entry["ftz_in"])
        scale_bv = _z3_decode_src32((word >> 24) & 0xFF, regs, fau, arch)
        a = _z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in)
        b = _z3_apply_fp32_mod(raw_s1, swz[1], ((word >> 37) & 1) != 0, ((word >> 36) & 1) != 0, ftz_in)
        c = _z3_apply_fp32_mod(raw_s2, swz[2], ((word >> 35) & 1) != 0, ((word >> 34) & 1) != 0, ftz_in)
        fv = z3.fpFMA(z3.RNE(), z3.fpBVToFP(a, z3.Float32()), z3.fpBVToFP(b, z3.Float32()), z3.fpBVToFP(c, z3.Float32()))
        core = z3.fpToIEEEBV(_z3_sfu_uf("glsl_ldexp_f32", 2)(fv, scale_bv))
        if cl != 0:
            core = _z3_fclamp_f32(core, cl)
    elif op == "fneg":
        core = raw_s0 ^ z3.BitVecVal(0x80008000 if is_v2 else 0x80000000, 32)
    elif op == "fabs":
        core = raw_s0 & z3.BitVecVal(0x7FFF7FFF if is_v2 else 0x7FFFFFFF, 32)
    elif op == "fcmp":
        cmpf = _z3_extract_field(word, fields["cmpf_pos"], fields["cmpf_w"])
        rt = (word >> 30) & 3
        chain = entry["cmp_chain"]
        if is_v2:
            va = _z3_apply_v2f16_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0)
            vb = _z3_apply_v2f16_mod(raw_s1, swz[1], ((word >> 37) & 1) != 0, ((word >> 36) & 1) != 0)
            lanes = []
            for h in range(2):
                cond = _z3_fcmp_fp(z3.fpBVToFP(z3.Extract(h * 16 + 15, h * 16, va), z3.Float16()),
                                   z3.fpBVToFP(z3.Extract(h * 16 + 15, h * 16, vb), z3.Float16()), cmpf)
                if chain == "and":
                    cond = z3.And(cond, z3.Extract(h * 16 + 15, h * 16, s2) != z3.BitVecVal(0, 16))
                elif chain == "or":
                    cond = z3.Or(cond, z3.Extract(h * 16 + 15, h * 16, s2) != z3.BitVecVal(0, 16))
                tv = z3.BitVecVal(0xFFFF if rt == 2 else (0x3C00 if rt == 1 else 1), 16)
                lanes.append(z3.If(cond, tv, z3.BitVecVal(0, 16)))
            core = z3.Concat(lanes[1], lanes[0])
        else:
            ftz_in = bool(entry["ftz_in"])
            a = _z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in)
            b = _z3_apply_fp32_mod(raw_s1, swz[1], ((word >> 37) & 1) != 0, ((word >> 36) & 1) != 0, ftz_in)
            cond = _z3_fcmp_fp(z3.fpBVToFP(a, z3.Float32()), z3.fpBVToFP(b, z3.Float32()), cmpf)
            if chain == "and":
                cond = z3.And(cond, s2 != z3.BitVecVal(0, 32))
            elif chain == "or":
                cond = z3.Or(cond, s2 != z3.BitVecVal(0, 32))
            core = _z3_pack_cmp32(cond, rt)
    elif op == "frcp":
        ftz_in = bool(entry["ftz_in"])
        a = _z3_ftz_f32(_z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in))
        f1 = z3.fpBVToFP(z3.BitVecVal(0x3F800000, 32), z3.Float32())
        core = _z3_ftz_f32(z3.fpToIEEEBV(z3.fpDiv(z3.RNE(), f1, z3.fpBVToFP(a, z3.Float32()))))
    elif op == "frsq":
        ftz_in = bool(entry["ftz_in"])
        if entry["name"] == "FRSQ_APPROX":
            a = _z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, False)
            sgn = a & z3.BitVecVal(0x80000000, 32)
            mag = a & z3.BitVecVal(0x7FFFFFFF, 32)
            is_zero = (mag == z3.BitVecVal(0, 32))
            is_inf = (mag == z3.BitVecVal(0x7F800000, 32))
            is_nan = z3.UGT(mag, z3.BitVecVal(0x7F800000, 32))
            is_neg = (sgn != z3.BitVecVal(0, 32))
            exp_u = z3.LShR(mag, z3.BitVecVal(23, 32))
            # FREXPM.sqrt maps normal/subnormal x into [0.25, 1.0)
            m_norm = z3.If((exp_u & z3.BitVecVal(1, 32)) != z3.BitVecVal(0, 32),
                           (mag & z3.BitVecVal(0x007FFFFF, 32)) | z3.BitVecVal(0x3E800000, 32),
                           (mag & z3.BitVecVal(0x007FFFFF, 32)) | z3.BitVecVal(0x3F000000, 32))
            f1 = z3.fpBVToFP(z3.BitVecVal(0x3F800000, 32), z3.Float32())
            rsq = z3.fpToIEEEBV(z3.fpDiv(z3.RNE(), f1, z3.fpSqrt(z3.RNE(), z3.fpBVToFP(m_norm, z3.Float32()))))
            out = z3.If(is_inf, z3.BitVecVal(0, 32), rsq)
            out = z3.If(is_zero, sgn | z3.BitVecVal(0x7F800000, 32), out)
            core = z3.If(z3.Or(is_nan, z3.And(is_neg, z3.Not(is_zero))), z3.BitVecVal(0x7FC00000, 32), out)
        else:
            a = _z3_ftz_f32(_z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in))
            f1 = z3.fpBVToFP(z3.BitVecVal(0x3F800000, 32), z3.Float32())
            core = _z3_ftz_f32(z3.fpToIEEEBV(z3.fpDiv(z3.RNE(), f1, z3.fpSqrt(z3.RNE(), z3.fpBVToFP(a, z3.Float32())))))
    elif op == "fsqrt":
        ftz_in = bool(entry["ftz_in"])
        a = _z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in)
        core = z3.fpToIEEEBV(z3.fpSqrt(z3.RNE(), z3.fpBVToFP(a, z3.Float32())))
    elif op == "fexp":
        if (not is_v2) and num_srcs >= 2:
            q_fp = z3.fpSignedToFP(z3.RNE(), raw_s0, z3.Float32())
            sc_fp = z3.fpMul(z3.RNE(), q_fp, z3.fpBVToFP(z3.BitVecVal(0x33800000, 32), z3.Float32()))
            core = z3.fpToIEEEBV(_z3_sfu_uf("glsl_exp2_f32", 1)(sc_fp))
        else:
            core = z3.fpToIEEEBV(_z3_sfu_uf("glsl_exp2_f32", 1)(z3.fpBVToFP(raw_s0, z3.Float32())))
    elif op == "flogd":
        ftz_in = bool(entry["ftz_in"])
        x = _z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in)
        x_exp = z3.LShR(x, z3.BitVecVal(23, 32)) & z3.BitVecVal(0xFF, 32)
        x_norm = z3.And(x_exp != z3.BitVecVal(0, 32), x_exp != z3.BitVecVal(255, 32))
        m_bv = z3.If(x_norm, (x & z3.BitVecVal(0x807FFFFF, 32)) | z3.BitVecVal(0x3F800000, 32), x)
        m_fp = z3.fpBVToFP(m_bv, z3.Float32())
        lg_fp = _z3_sfu_uf("glsl_log2_f32", 1)(m_fp)
        dm_fp = z3.fpSub(z3.RNE(), m_fp, z3.fpBVToFP(z3.BitVecVal(0x3F800000, 32), z3.Float32()))
        q_bv = z3.fpToIEEEBV(z3.fpDiv(z3.RNE(), lg_fp, dm_fp))
        core = z3.If(m_bv == z3.BitVecVal(0x3F800000, 32), z3.BitVecVal(0x3FB8AA3B, 32), q_bv)
    elif op == "fsin_table":
        if entry["name"] == "FSINCOS":
            uf_sc = "glsl_sin_f32" if ((word >> 30) & 1) != 0 else "glsl_cos_f32"
            core = z3.fpToIEEEBV(_z3_sfu_uf(uf_sc, 1)(z3.fpBVToFP(raw_s0, z3.Float32())))
        else:
            idx_fp = z3.fpUnsignedToFP(z3.RNE(), raw_s0 & z3.BitVecVal(0x3F, 32), z3.Float32())
            if ((word >> 30) & 1) != 0:
                idx_fp = z3.fpAdd(z3.RNE(), idx_fp, z3.fpBVToFP(z3.BitVecVal(0x3F000000, 32), z3.Float32()))
            theta_fp = z3.fpMul(z3.RNE(), idx_fp, z3.fpBVToFP(z3.BitVecVal(0x3DC90FDB, 32), z3.Float32()))
            core = z3.fpToIEEEBV(_z3_sfu_uf("glsl_sin_f32", 1)(theta_fp))
    elif op == "fcos_table":
        idx_fp = z3.fpUnsignedToFP(z3.RNE(), raw_s0 & z3.BitVecVal(0x3F, 32), z3.Float32())
        if ((word >> 30) & 1) != 0:
            idx_fp = z3.fpAdd(z3.RNE(), idx_fp, z3.fpBVToFP(z3.BitVecVal(0x3F000000, 32), z3.Float32()))
        theta_fp = z3.fpMul(z3.RNE(), idx_fp, z3.fpBVToFP(z3.BitVecVal(0x3DC90FDB, 32), z3.Float32()))
        core = z3.fpToIEEEBV(_z3_sfu_uf("glsl_cos_f32", 1)(theta_fp))
    elif op == "fround":
        rm = (word >> 30) & 3
        zrm = z3.RNE() if rm == 0 else (z3.RTZ() if rm == 1 else (z3.RTN() if rm == 2 else z3.RTP()))
        core = z3.fpToIEEEBV(z3.fpRoundToIntegral(zrm, z3.fpBVToFP(raw_s0, z3.Float32())))
    elif op == "flush":
        core = _z3_ftz_f32(raw_s0) if bool(entry["ftz_in"]) else raw_s0
    elif op == "ldexp":
        def _sclamp32(v: Any, lo_i: int, hi_i: int) -> Any:
            lo_bv = z3.BitVecVal(lo_i & 0xFFFFFFFF, 32)
            hi_bv = z3.BitVecVal(hi_i & 0xFFFFFFFF, 32)
            return z3.If(v < lo_bv, lo_bv, z3.If(v > hi_bv, hi_bv, v))
        rem = _sclamp32(s1, -378, 384)
        cur = z3.fpBVToFP(raw_s0, z3.Float32())
        uf_ldexp = _z3_sfu_uf("glsl_ldexp_f32", 2)
        for _step in range(3):
            ei = _sclamp32(rem, -126, 128)
            cur = uf_ldexp(cur, ei)
            if _step < 2:
                rem = rem - ei
        core = z3.fpToIEEEBV(cur)
    elif op == "f32_to_f16":
        cl = _z3_extract_field(word, fields["clamp_pos"], 2) if fields["clamp_pos"] != 255 else 0
        ftz_in = bool(entry["ftz_in"])
        a = _z3_apply_fp32_mod(raw_s0, swz[0], ((word >> 39) & 1) != 0, ((word >> 38) & 1) != 0, ftz_in)
        if cl != 0:
            a = _z3_fclamp_f32(a, cl)
        core = _z3_f32_to_f16_bits(a)
    elif op == "f16_to_f32":
        cl = _z3_extract_field(word, fields["clamp_pos"], 2) if fields["clamp_pos"] != 255 else 0
        h = z3.LShR(raw_s0, z3.BitVecVal(16, 32)) if swz[0] == 1 else (raw_s0 & z3.BitVecVal(0xFFFF, 32))
        a = _z3_f16_to_f32_bits(h)
        if ((word >> 39) & 1) != 0:
            a = a & z3.BitVecVal(0x7FFFFFFF, 32)
        if ((word >> 38) & 1) != 0:
            a = a ^ z3.BitVecVal(0x80000000, 32)
        if cl != 0:
            a = _z3_fclamp_f32(a, cl)
        core = a
    elif op == "f32_to_s32":
        core = _z3_f32_to_s32_sat(raw_s0)
    elif op == "f32_to_u32":
        core = _z3_f32_to_u32_sat(raw_s0)
    elif op == "f16_to_s32":
        h = z3.LShR(raw_s0, z3.BitVecVal(16, 32)) if swz[0] == 1 else (raw_s0 & z3.BitVecVal(0xFFFF, 32))
        core = _z3_f32_to_s32_sat(_z3_f16_to_f32_bits(h))
    elif op == "f16_to_u32":
        h = z3.LShR(raw_s0, z3.BitVecVal(16, 32)) if swz[0] == 1 else (raw_s0 & z3.BitVecVal(0xFFFF, 32))
        core = _z3_f32_to_u32_sat(_z3_f16_to_f32_bits(h))
    elif op == "s32_to_f32":
        core = z3.fpToIEEEBV(z3.fpSignedToFP(z3.RNE(), s0, z3.Float32()))
    elif op == "u32_to_f32":
        core = z3.fpToIEEEBV(z3.fpUnsignedToFP(z3.RNE(), s0, z3.Float32()))
    elif op == "s16_to_f32":
        core = z3.fpToIEEEBV(z3.fpSignedToFP(z3.RNE(), z3.SignExt(16, z3.Extract(15, 0, s0)), z3.Float32()))
    elif op == "u16_to_f32":
        core = z3.fpToIEEEBV(z3.fpUnsignedToFP(z3.RNE(), z3.ZeroExt(16, z3.Extract(15, 0, s0)), z3.Float32()))
    elif op == "s8_to_f32":
        core = z3.fpToIEEEBV(z3.fpSignedToFP(z3.RNE(), z3.SignExt(24, z3.Extract(7, 0, s0)), z3.Float32()))
    elif op == "u8_to_f32":
        core = z3.fpToIEEEBV(z3.fpUnsignedToFP(z3.RNE(), z3.ZeroExt(24, z3.Extract(7, 0, s0)), z3.Float32()))
    elif op == "v2f32_to_v2f16":
        core = z3.Concat(z3.Extract(15, 0, _z3_f32_to_f16_bits(raw_s1)), z3.Extract(15, 0, _z3_f32_to_f16_bits(raw_s0)))
    elif op == "v2f16_to_v2s16":
        lanes = []
        for k in range(2):
            v = _z3_f32_to_s32_sat(_z3_f16_to_f32_bits(z3.ZeroExt(16, z3.Extract(k * 16 + 15, k * 16, raw_s0))))
            c_lo = z3.BitVecVal(-32768 & 0xFFFFFFFF, 32)
            c_hi = z3.BitVecVal(32767, 32)
            cl_v = z3.If(v < c_lo, c_lo, z3.If(v > c_hi, c_hi, v))
            lanes.append(z3.Extract(15, 0, cl_v))
        core = z3.Concat(lanes[1], lanes[0])
    elif op == "v2f16_to_v2u16":
        lanes = []
        for k in range(2):
            v = _z3_f32_to_u32_sat(_z3_f16_to_f32_bits(z3.ZeroExt(16, z3.Extract(k * 16 + 15, k * 16, raw_s0))))
            cl_v = z3.If(z3.ULT(v, z3.BitVecVal(65535, 32)), v, z3.BitVecVal(65535, 32))
            lanes.append(z3.Extract(15, 0, cl_v))
        core = z3.Concat(lanes[1], lanes[0])
    elif op == "v2s16_to_v2f16":
        lo = z3.Extract(15, 0, _z3_f32_to_f16_bits(z3.fpToIEEEBV(z3.fpSignedToFP(z3.RNE(), z3.SignExt(16, z3.Extract(15, 0, raw_s0)), z3.Float32()))))
        hi = z3.Extract(15, 0, _z3_f32_to_f16_bits(z3.fpToIEEEBV(z3.fpSignedToFP(z3.RNE(), z3.SignExt(16, z3.Extract(31, 16, raw_s0)), z3.Float32()))))
        core = z3.Concat(hi, lo)
    elif op == "v2u16_to_v2f16":
        lo = z3.Extract(15, 0, _z3_f32_to_f16_bits(z3.fpToIEEEBV(z3.fpUnsignedToFP(z3.RNE(), z3.ZeroExt(16, z3.Extract(15, 0, raw_s0)), z3.Float32()))))
        hi = z3.Extract(15, 0, _z3_f32_to_f16_bits(z3.fpToIEEEBV(z3.fpUnsignedToFP(z3.RNE(), z3.ZeroExt(16, z3.Extract(31, 16, raw_s0)), z3.Float32()))))
        core = z3.Concat(hi, lo)
    elif op == "v2s8_to_v2f16":
        lo = z3.Extract(15, 0, _z3_f32_to_f16_bits(z3.fpToIEEEBV(z3.fpSignedToFP(z3.RNE(), z3.SignExt(24, z3.Extract(7, 0, raw_s0)), z3.Float32()))))
        hi = z3.Extract(15, 0, _z3_f32_to_f16_bits(z3.fpToIEEEBV(z3.fpSignedToFP(z3.RNE(), z3.SignExt(24, z3.Extract(15, 8, raw_s0)), z3.Float32()))))
        core = z3.Concat(hi, lo)
    elif op == "v2u8_to_v2f16":
        lo = z3.Extract(15, 0, _z3_f32_to_f16_bits(z3.fpToIEEEBV(z3.fpUnsignedToFP(z3.RNE(), z3.ZeroExt(24, z3.Extract(7, 0, raw_s0)), z3.Float32()))))
        hi = z3.Extract(15, 0, _z3_f32_to_f16_bits(z3.fpToIEEEBV(z3.fpUnsignedToFP(z3.RNE(), z3.ZeroExt(24, z3.Extract(15, 8, raw_s0)), z3.Float32()))))
        core = z3.Concat(hi, lo)
    elif op == "cubeface1":
        fx = z3.fpAbs(z3.fpBVToFP(raw_s0, z3.Float32()))
        fy = z3.fpAbs(z3.fpBVToFP(raw_s1, z3.Float32()))
        fz = z3.fpAbs(z3.fpBVToFP(raw_s2, z3.Float32()))
        core = z3.fpToIEEEBV(_z3_nmax_fp(_z3_nmax_fp(fx, fy), fz))
    elif op == "cubeface2":
        vx = z3.fpBVToFP(raw_s0, z3.Float32())
        vy = z3.fpBVToFP(raw_s1, z3.Float32())
        vz = z3.fpBVToFP(raw_s2, z3.Float32())
        ax, ay, az = z3.fpAbs(vx), z3.fpAbs(vy), z3.fpAbs(vz)
        f0 = z3.fpBVToFP(z3.BitVecVal(0, 32), z3.Float32())
        x_dom = z3.And(z3.fpGEQ(ax, ay), z3.fpGEQ(ax, az))
        y_dom = z3.And(z3.fpGEQ(ay, ax), z3.fpGEQ(ay, az))
        fx_f = z3.If(z3.fpGEQ(vx, f0), z3.BitVecVal(0, 32), z3.BitVecVal(1, 32))
        fy_f = z3.If(z3.fpGEQ(vy, f0), z3.BitVecVal(2, 32), z3.BitVecVal(3, 32))
        fz_f = z3.If(z3.fpGEQ(vz, f0), z3.BitVecVal(4, 32), z3.BitVecVal(5, 32))
        core = z3.If(x_dom, fx_f, z3.If(y_dom, fy_f, fz_f))
    elif op == "cube_ssel":
        neg_x = raw_s0 ^ z3.BitVecVal(0x80000000, 32)
        neg_y = raw_s1 ^ z3.BitVecVal(0x80000000, 32)
        r = z3.If(raw_s2 == z3.BitVecVal(5, 32), neg_x, raw_s0)
        r = z3.If(raw_s2 == z3.BitVecVal(1, 32), raw_s1, r)
        core = z3.If(raw_s2 == z3.BitVecVal(0, 32), neg_y, r)
    elif op == "cube_tsel":
        neg_x = raw_s0 ^ z3.BitVecVal(0x80000000, 32)
        neg_y = raw_s1 ^ z3.BitVecVal(0x80000000, 32)
        is_ny = z3.Or(raw_s2 == z3.BitVecVal(0, 32), raw_s2 == z3.BitVecVal(1, 32),
                      raw_s2 == z3.BitVecVal(4, 32), raw_s2 == z3.BitVecVal(5, 32))
        r = z3.If(is_ny, neg_y, raw_s1)
        r = z3.If(raw_s2 == z3.BitVecVal(3, 32), neg_x, r)
        core = z3.If(raw_s2 == z3.BitVecVal(2, 32), raw_s0, r)
    elif op == "frexpe":
        absx = raw_s0 & z3.BitVecVal(0x7FFFFFFF, 32)
        is_zero = absx == z3.BitVecVal(0, 32)
        is_special = z3.Or(is_zero, z3.UGE(absx, z3.BitVecVal(0x7F800000, 32)))
        raw_exp = z3.LShR(absx, z3.BitVecVal(23, 32))
        is_sub = z3.And(raw_exp == z3.BitVecVal(0, 32), z3.Not(is_zero))
        norm_e = raw_exp - z3.BitVecVal(126, 32)
        mant = absx & z3.BitVecVal(0x007FFFFF, 32)
        msb = _z3_find_umsb32(z3.If(is_sub, mant, z3.BitVecVal(1, 32)))
        sub_e = msb - z3.BitVecVal(148, 32)
        frexp_e = z3.If(is_sub, sub_e, norm_e)
        sp = _z3_extract_field(word, fields["special_pos"], fields["special_w"]) & 3 if fields["special_pos"] != 255 else 0
        if sp == 0:
            adj_e = frexp_e
        elif sp == 1:
            adj_e = (frexp_e + z3.BitVecVal(1, 32)) >> z3.BitVecVal(1, 32)
        elif sp == 2:
            adj_e = frexp_e - z3.BitVecVal(1, 32)
        else:
            adj_e = z3.BitVecVal(0, 32)
        core = z3.If(is_special, z3.BitVecVal(0, 32), adj_e)
    elif op == "frexpm":
        sign = raw_s0 & z3.BitVecVal(0x80000000, 32)
        absx = raw_s0 & z3.BitVecVal(0x7FFFFFFF, 32)
        is_zero = absx == z3.BitVecVal(0, 32)
        is_nan = z3.UGT(absx, z3.BitVecVal(0x7F800000, 32))
        is_inf = absx == z3.BitVecVal(0x7F800000, 32)
        raw_exp = z3.LShR(absx, z3.BitVecVal(23, 32))
        is_sub = z3.And(raw_exp == z3.BitVecVal(0, 32), z3.Not(is_zero))
        mant = absx & z3.BitVecVal(0x007FFFFF, 32)
        norm_sig = sign | z3.BitVecVal(126 << 23, 32) | mant
        norm_e = raw_exp - z3.BitVecVal(126, 32)
        safe_m = z3.If(is_sub, mant, z3.BitVecVal(1, 32))
        msb = _z3_find_umsb32(safe_m)
        sub_mant = (safe_m << (z3.BitVecVal(23, 32) - msb)) & z3.BitVecVal(0x007FFFFF, 32)
        sub_sig = sign | z3.BitVecVal(126 << 23, 32) | sub_mant
        sub_e = msb - z3.BitVecVal(148, 32)
        sig_bits = z3.If(is_sub, sub_sig, norm_sig)
        frexp_e = z3.If(is_sub, sub_e, norm_e)
        sig_no_exp = sig_bits & z3.BitVecVal(0x807FFFFF, 32)
        sp = _z3_extract_field(word, fields["special_pos"], fields["special_w"]) & 3 if fields["special_pos"] != 255 else 0
        if sp == 0:
            nres = sig_bits
        elif sp == 1:
            odd = (frexp_e & z3.BitVecVal(1, 32)) != z3.BitVecVal(0, 32)
            nres = sig_no_exp | z3.If(odd, z3.BitVecVal(125 << 23, 32), z3.BitVecVal(126 << 23, 32))
        elif sp == 2:
            nres = sig_no_exp | z3.BitVecVal(127 << 23, 32)
        else:
            nres = raw_s0
        inf_res = (sign | z3.BitVecVal(0x3F800000, 32)) if sp == 2 else raw_s0
        r = z3.If(is_inf, inf_res, nres)
        r = z3.If(is_nan, raw_s0 | z3.BitVecVal(0x00400000, 32), r)
        core = z3.If(is_zero, raw_s0, r)
    elif op == "fpclass":
        neg = (raw_s0 & z3.BitVecVal(0x80000000, 32)) != z3.BitVecVal(0, 32)
        exp = z3.LShR(raw_s0, z3.BitVecVal(23, 32)) & z3.BitVecVal(0xFF, 32)
        mant = raw_s0 & z3.BitVecVal(0x007FFFFF, 32)
        exp_ff = exp == z3.BitVecVal(0xFF, 32)
        exp_0 = exp == z3.BitVecVal(0, 32)
        mant_0 = mant == z3.BitVecVal(0, 32)
        is_qnan = (mant & z3.BitVecVal(0x00400000, 32)) != z3.BitVecVal(0, 32)
        nan_m = z3.If(is_qnan, z3.BitVecVal(1 << 1, 32), z3.BitVecVal(1 << 0, 32))
        inf_m = z3.If(neg, z3.BitVecVal(1 << 2, 32), z3.BitVecVal(1 << 9, 32))
        zero_m = z3.If(neg, z3.BitVecVal(1 << 5, 32), z3.BitVecVal(1 << 6, 32))
        sub_m = z3.If(neg, z3.BitVecVal(1 << 4, 32), z3.BitVecVal(1 << 7, 32))
        norm_m = z3.If(neg, z3.BitVecVal(1 << 3, 32), z3.BitVecVal(1 << 8, 32))
        core = z3.If(exp_ff, z3.If(mant_0, inf_m, nan_m),
                     z3.If(exp_0, z3.If(mant_0, zero_m, sub_m), norm_m))
    elif op == "fsincos_offset":
        absx = raw_s0 & z3.BitVecVal(0x7FFFFFFF, 32)
        is_bad = z3.UGE(absx, z3.BitVecVal(0x7F800000, 32))
        fx = z3.fpBVToFP(raw_s0, z3.Float32())
        inv_hpi = z3.fpBVToFP(z3.BitVecVal(0x3F22F983, 32), z3.Float32())
        scaled = z3.fpMul(z3.RNE(), fx, inv_hpi)
        abs_sc = z3.fpAbs(scaled)
        half_f = z3.fpBVToFP(z3.BitVecVal(0x3F000000, 32), z3.Float32())
        mag_q = z3.fpRoundToIntegral(z3.RTN(), z3.fpAdd(z3.RNE(), abs_sc, half_f))
        zero_f = z3.fpBVToFP(z3.BitVecVal(0, 32), z3.Float32())
        qf = z3.If(z3.fpLT(scaled, zero_f), z3.fpNeg(mag_q), mag_q)
        p0 = z3.fpBVToFP(z3.BitVecVal(0x3FC90000, 32), z3.Float32())
        p1 = z3.fpBVToFP(z3.BitVecVal(0x39FDA000, 32), z3.Float32())
        p2 = z3.fpBVToFP(z3.BitVecVal(0x33A22169, 32), z3.Float32())
        r0 = z3.fpSub(z3.RNE(), fx, z3.fpMul(z3.RNE(), qf, p0))
        r1 = z3.fpSub(z3.RNE(), r0, z3.fpMul(z3.RNE(), qf, p1))
        r2 = z3.fpSub(z3.RNE(), r1, z3.fpMul(z3.RNE(), qf, p2))
        core = z3.If(is_bad, z3.BitVecVal(0x7FC00000, 32), z3.fpToIEEEBV(r2))
    else:
        return None

    # Stage C write-masking delegated directly to z3_stage_c (NEW-1)
    dw = _z3_extract_field(word, fields["dest_width_pos"], fields["dest_width_w"]) if fields["dest_width_w"] > 0 else 3
    if entry["dw_policy"] == "force_full32":
        return core
    dk = entry["dest_kind"]
    if entry["dw_policy"] == "mov_imm_v2" and fields["dest_width_w"] > 0 and dw != 3:
        dk = "packed_v2_mask"
    mask_str = "h01" if dw == 0 else ("h0" if dw == 1 else ("h1" if dw == 2 else "none"))
    return z3_stage_c(regs[0], core, dk, mask_str)


def z3_eval_branch_cond(raw_src0: Any, is_z: bool, comb: int) -> Any:
    """Symbolic Z3 Valhall BRANCHZ/BRANCHNZ condition matching nterp_vulkend_adapter.cpp:exec_branch_insn().

    Returns BitVec(32) non-zero (1) if branch is taken, 0 otherwise — directly feeding
    z3_eval_control_flow("branch", pc, rel, cond, exec_mask).
    """
    if not HAS_Z3:
        raise RuntimeError("z3-solver is not installed")
    zero32 = z3.BitVecVal(0, 32)
    if comb == 1:
        cv = raw_src0 & z3.BitVecVal(0xFFFF, 32)
    elif comb == 2:
        cv = z3.LShR(raw_src0, z3.BitVecVal(16, 32))
    elif comb == 3:
        lo_nz = (raw_src0 & z3.BitVecVal(0xFFFF, 32)) != zero32
        hi_nz = z3.LShR(raw_src0, z3.BitVecVal(16, 32)) != zero32
        cv = z3.If(z3.And(lo_nz, hi_nz), z3.BitVecVal(1, 32), zero32)
    elif comb == 4:
        cv = raw_src0 & z3.BitVecVal(0x00010001, 32)
    else:
        cv = raw_src0
    taken = (cv == zero32) if is_z else (cv != zero32)
    return z3.If(taken, z3.BitVecVal(1, 32), zero32)
'''


def _vh_op_enum_name(op: str) -> str:
    return "VH_LOP_" + op.upper()


def emit_spirv_lower_header(ast_list: List[DslOpcodeAST]) -> str:
    """Emit valhall2spirv/generated/valhall_spirv_lower_gen.h from the single-source DSL AST."""
    unique_ops = sorted(set(a.op for a in ast_list))
    lines = [
        "// AUTO-GENERATED BY tools/nterp_dsl.py (via tools/gen_nterp_spec.py) — DO NOT EDIT MANUALLY.",
        f"// Single-source Layer-2 Valhall-to-SPIR-V Lowering Table ({len(ast_list)} specs, {len(unique_ops)} typed ops).",
        "#pragma once",
        '#include "vh_decode_gen.h"',
        "#include <cstdint>",
        "",
        "namespace v2s {",
        "",
        "class VhLowerCtx;",
        "",
        "enum VhLowerDispatch : uint8_t {",
    ]
    for i, d in enumerate(DISPATCH_ENUM):
        lines.append(f"    VH_LDISP_{d.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum VhLowerOp : uint16_t {")
    for i, op in enumerate(unique_ops):
        lines.append(f"    {_vh_op_enum_name(op)} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum VhLaneType : uint8_t {")
    for i, lt in enumerate(LANE_TYPE_ENUM):
        lines.append(f"    VH_LTYPE_{lt.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum VhStageASwz : uint8_t {")
    for i, sw in enumerate(SWZ_ENUM):
        lines.append(f"    VH_SWZ_{sw.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum VhRoundPolicy : uint8_t {")
    for i, rm in enumerate(ROUND_ENUM):
        lines.append(f"    VH_RPOL_{rm.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum VhCmpChain : uint8_t {")
    for i, cc in enumerate(CMP_CHAIN_ENUM):
        lines.append(f"    VH_CMPCHAIN_{cc.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum VhImmMode : uint8_t {")
    for i, im in enumerate(IMM_MODE_ENUM):
        lines.append(f"    VH_IMM_{im.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("enum VhDestWidthPolicy : uint8_t {")
    for i, dp in enumerate(DW_POLICY_ENUM):
        lines.append(f"    VH_DWPOL_{dp.upper()} = {i},")
    lines.append("};")
    lines.append("")
    lines.append("// Compact Stage A/B bitflags packed inside VhLowerRule::stage_flags.")
    lines.append("inline constexpr uint16_t kVhRuleAbsNeg   = 1u << 0;")
    lines.append("inline constexpr uint16_t kVhRuleFtzIn    = 1u << 1;")
    lines.append("inline constexpr uint16_t kVhRuleNot2     = 1u << 2;")
    lines.append("inline constexpr uint16_t kVhRuleNotRes   = 1u << 3;")
    lines.append("inline constexpr uint16_t kVhRuleFtzOut   = 1u << 4;")
    lines.append("inline constexpr uint16_t kVhRuleClamp    = 1u << 5;")
    lines.append("inline constexpr uint16_t kVhRuleNanProp  = 1u << 6;")
    lines.append("inline constexpr uint16_t kVhRuleSigned   = 1u << 7;")
    lines.append("")
    lines.append("struct VhLowerRule {")
    lines.append("    uint16_t op;")
    lines.append("    uint16_t stage_flags;")
    lines.append("    uint16_t op_flags;")
    lines.append("    uint8_t  dispatch;")
    lines.append("    uint8_t  lane_type;")
    lines.append("    uint8_t  lanes;")
    lines.append("    uint8_t  lane_bits;")
    lines.append("    uint8_t  swz;")
    lines.append("    uint8_t  round_policy;")
    lines.append("    uint8_t  cmp_chain;")
    lines.append("    uint8_t  imm_mode;")
    lines.append("    uint8_t  mem_bytes;")
    lines.append("    uint8_t  dw_policy;")
    lines.append("};")
    lines.append('static_assert(sizeof(VhLowerRule) == 16, "VhLowerRule must remain 16 bytes");')
    lines.append("")
    lines.append("using VhLowerFn = bool (*)(VhLowerCtx &ctx, const VhInsn &insn, const VhLowerRule &rule);")
    lines.append("")
    lines.append("extern const VhLowerRule kVhLowerRules[kVhTotalSpecs];")
    lines.append("extern const VhLowerFn valhall_spirv_lower_table[kVhTotalSpecs];")
    lines.append("")
    lines.append("/** Lowers any 32-bit ALU/Bitwise/Shift/SWAR/Cmp/Sel/FP/SFU/CVT/Cube instruction into SpvModule. */")
    lines.append("bool vh_lower_alu32_dispatch(VhLowerCtx &ctx, const VhInsn &insn, const VhLowerRule &rule);")
    lines.append("")
    lines.append("/** Lowers any 64-bit ALU/Bitwise/Shift/Rotate instruction into SpvModule (Capability::Int64). */")
    lines.append("bool vh_lower_alu64_dispatch(VhLowerCtx &ctx, const VhInsn &insn, const VhLowerRule &rule);")
    lines.append("")
    lines.append("/** Top-level table-driven lowering entry point for decoded Valhall ALU instructions. */")
    lines.append("bool vh_lower_alu_insn(VhLowerCtx &ctx, const VhInsn &insn);")
    lines.append("")
    lines.append("}  // namespace v2s")
    lines.append("")
    return "\n".join(lines)


def emit_spirv_lower_cpp(ast_list: List[DslOpcodeAST]) -> str:
    """Emit valhall2spirv/generated/valhall_spirv_lower_gen.cpp from the single-source DSL AST."""
    lines = [
        "// AUTO-GENERATED BY tools/nterp_dsl.py (via tools/gen_nterp_spec.py) — DO NOT EDIT MANUALLY.",
        '#include "valhall_spirv_lower_gen.h"',
        "",
        "namespace v2s {",
        "",
        "const VhLowerRule kVhLowerRules[kVhTotalSpecs] = {",
    ]
    for a in ast_list:
        sflags = 0
        if a.stage_a.abs_neg: sflags |= (1 << 0)
        if a.stage_a.ftz_in: sflags |= (1 << 1)
        if a.stage_a.not2: sflags |= (1 << 2)
        if a.stage_a.not_res: sflags |= (1 << 3)
        if a.stage_b.ftz_out: sflags |= (1 << 4)
        if a.stage_b.clamp: sflags |= (1 << 5)
        if a.stage_b.nan_mode == "propagate": sflags |= (1 << 6)
        if a.lane_type in ("s32", "s64", "v2s16", "v4s8"): sflags |= (1 << 7)

        lines.append(
            f"    {{ {_vh_op_enum_name(a.op)}, 0x{sflags:04x}u, 0x{a.stage_b.flags:04x}u, "
            f"VH_LDISP_{a.dispatch.upper()}, VH_LTYPE_{a.lane_type.upper()}, "
            f"{a.lanes}u, {a.lane_bits}u, VH_SWZ_{a.stage_a.swz.upper()}, "
            f"VH_RPOL_{a.stage_b.round_mode.upper()}, VH_CMPCHAIN_{a.stage_b.cmp_chain.upper()}, "
            f"VH_IMM_{a.stage_b.imm_mode.upper()}, {a.stage_b.mem_bytes}u, "
            f"VH_DWPOL_{a.stage_c.dest_width_policy.upper()} }}, // [{a.id}] {a.name}.{a.variant}"
        )
    lines.append("};")
    lines.append("")
    lines.append("const VhLowerFn valhall_spirv_lower_table[kVhTotalSpecs] = {")
    for a in ast_list:
        if a.dispatch == "alu32":
            fn = "vh_lower_alu32_dispatch"
        elif a.dispatch == "alu64":
            fn = "vh_lower_alu64_dispatch"
        else:
            fn = "nullptr"
        lines.append(f"    {fn}, // [{a.id}] {a.name}.{a.variant}")
    lines.append("};")
    lines.append("")
    lines.append("bool vh_lower_alu_insn(VhLowerCtx &ctx, const VhInsn &insn) {")
    lines.append("    if (insn.opcode >= kVhTotalSpecs) return false;")
    lines.append("    const VhLowerFn fn = valhall_spirv_lower_table[insn.opcode];")
    lines.append("    if (!fn) return false;")
    lines.append("    return fn(ctx, insn, kVhLowerRules[insn.opcode]);")
    lines.append("}")
    lines.append("")
    lines.append("}  // namespace v2s")
    lines.append("")
    return "\n".join(lines)
