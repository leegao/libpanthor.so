#!/usr/bin/env python3
"""
tools/gen_nterp_spec.py — Unified Valhall v9–v14 Spec Validator & Zero-Alloc Decoder Generator.

Merges:
  - specs/valhall_v9_v14/isa-v9-v14.xml (627 Mesa kraid specs, 219 versioned enums)
  - specs/valhall_v9_v14/ddk_r54p3_overlay.json (12 Arm DDK r54p3 opcodes + ModInfo rules)
  - specs/valhall_v9_v14/semantics_v9_v14.json (Layer-2 typed operational semantics)

Validates against specs/valhall_v9_v14/schema.json and emits:
  - src/nterp/generated/nterp_isa_tables_gen.h
  - src/nterp/generated/nterp_decode_gen.h
  - src/nterp/generated/nterp_decode_gen.cpp

Usage:
  python3 tools/gen_nterp_spec.py          # Generate files
  python3 tools/gen_nterp_spec.py --check  # Drift check (used in CTest)
"""

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nterp_dsl

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC_DIR = os.path.join(REPO_ROOT, "specs", "valhall_v9_v14")
OUT_DIR = os.path.join(REPO_ROOT, "src", "nterp", "generated")
V2S_OUT_DIR = os.path.join(REPO_ROOT, "valhall2spirv", "generated")

SEM_CLASSES = [
    "alu_fp", "alu_int", "alu_bitwise", "alu_shift", "alu_cmp",
    "alu_sel", "alu_swar", "alu_cvt", "alu_sfu", "alu_cube",
    "control_flow", "subgroup", "memory", "atomic",
    "graphics", "texture", "raytracing", "geometry", "sync", "nop"
]

DEST_KINDS = [
    "full32", "full64", "packed_v2_mask", "scalar_h1", "staging", "none"
]


def sanitize_ident(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def load_and_validate():
    xml_path = os.path.join(SPEC_DIR, "isa-v9-v14.xml")
    overlay_path = os.path.join(SPEC_DIR, "ddk_r54p3_overlay.json")
    sem_path = os.path.join(SPEC_DIR, "semantics_v9_v14.json")
    schema_path = os.path.join(SPEC_DIR, "schema.json")

    with open(schema_path, "r") as f:
        schema = json.load(f)
    with open(sem_path, "r") as f:
        sem_doc = json.load(f)
    with open(overlay_path, "r") as f:
        overlay = json.load(f)

    # Strict schema validation (independent of external jsonschema package)
    assert sem_doc.get("schema_version") == schema["properties"]["schema_version"]["const"]
    assert sem_doc.get("total_specs") == 639, f"Expected 639 specs, got {sem_doc.get('total_specs')}"
    assert sem_doc.get("mesa_kraid_count") == 627
    assert sem_doc.get("ddk_overlay_count") == 12
    assert len(sem_doc["opcodes"]) == 639

    try:
        import jsonschema  # type: ignore
        jsonschema.validate(instance=sem_doc, schema=schema)
    except ImportError:
        pass

    for i, op in enumerate(sem_doc["opcodes"]):
        assert op["id"] == i, f"Opcode id mismatch at {i}"
        assert 9 <= op["since"] <= op["until"] <= 14
        assert op["sem_class"] in SEM_CLASSES, f"Bad sem_class: {op['sem_class']}"
        assert op["dest_kind"] in DEST_KINDS, f"Bad dest_kind: {op['dest_kind']}"

    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Parse versioned enums
    enums = defaultdict(list)  # name -> [(since, until, {val_name: int})]
    for e in root.findall("enum"):
        ename = e.attrib["name"]
        s = int(e.attrib.get("since", "9"))
        u = int(e.attrib.get("until", "14"))
        vals = {v.attrib["name"]: int(v.attrib["value"], 0) for v in e.findall("value")}
        enums[ename].append((s, u, vals))

    def resolve_enum(ename, val_name, ins_since, ins_until):
        for s, u, vals in enums.get(ename, []):
            if max(s, ins_since) <= min(u, ins_until) and val_name in vals:
                return vals[val_name]
        raise KeyError(f"Unresolved enum {ename}.{val_name} for v{ins_since}-v{ins_until}")

    def enum_all_values(ename, ins_since, ins_until):
        out = set()
        for s, u, vals in enums.get(ename, []):
            if max(s, ins_since) <= min(u, ins_until):
                out.update(vals.values())
        return out

    modinfo_overrides = overlay.get("modinfo_overrides", {})
    arch_until_overrides = overlay.get("arch_until_overrides", {})

    specs = []
    xml_insns = root.findall("instruction")
    assert len(xml_insns) == 627

    for idx, ins in enumerate(xml_insns):
        sem = sem_doc["opcodes"][idx]
        name = ins.attrib["name"]
        variant = ins.attrib.get("variant", "")
        since = int(ins.attrib.get("since", "9"))
        until = int(ins.attrib.get("until", "14"))
        full_key_tmp = f"{name}.{variant}" if variant else name
        if full_key_tmp in arch_until_overrides:
            until = max(until, int(arch_until_overrides[full_key_tmp]))
        assert sem["name"] == name and sem["variant"] == variant
        assert sem["since"] == since and sem["until"] == until, (
            f"Arch range mismatch for {full_key_tmp}: xml/overlay={since}..{until}, sem={sem['since']}..{sem['until']}"
        )

        mask = 0
        val = 0
        res_zero = 0
        res_one = 0
        restricts = []  # (pos, width, allowed_bitmask)

        # Standard field positions (0xFF = absent)
        fields = {
            "dst_pos": 0xFF, "dst_w": 0,
            "src_pos": [0xFF, 0xFF, 0xFF, 0xFF],
            "fau_page_pos": 0xFF,
            "flow_pos": 0xFF,
            "slot_pos": 0xFF,
            "dest_width_pos": 0xFF, "dest_width_w": 0,
            "clamp_pos": 0xFF,
            "round_pos": 0xFF, "round_w": 0,
            "special_pos": 0xFF, "special_w": 0,
            "cmpf_pos": 0xFF, "cmpf_w": 0,
            "muxf_pos": 0xFF,
            "nan_mode_pos": 0xFF,
            "swz_pos": [0xFF, 0xFF, 0xFF, 0xFF],
            "swz_w": [0, 0, 0, 0],
            "abs_pos": [0xFF, 0xFF, 0xFF, 0xFF],
            "neg_pos": [0xFF, 0xFF, 0xFF, 0xFF],
            "imm_pos": 0xFF, "imm_w": 0,
            "num_srcs": 0,
        }

        full_key = f"{name}.{variant}" if variant else name
        ddk_mod = modinfo_overrides.get(full_key, {})

        for f in ins.findall("field"):
            fname = f.attrib["name"]
            pos = int(f.attrib["pos"])
            width = int(f.attrib["width"])
            ftype = f.attrib.get("type", "")
            fmask = ((1 << width) - 1) << pos

            # Verify every non-primitive field type is defined in enums
            if ftype not in ("uint", "int", "hex", "float", "SourceEncoding", "SourceEncoding64", "V2F16", "V2I16", "V4I8", "pc_rel_label_signed", "pc_rel_label_unsigned", ""):
                if ftype not in enums:
                    raise ValueError(f"Untyped modifier field {fname} type={ftype} in {full_key}")

            if "exact" in f.attrib:
                ex = f.attrib["exact"]
                ev = resolve_enum(ftype, ex, since, until) if ftype in enums else int(ex, 0)
                mask |= fmask
                val |= (ev << pos)
            else:
                allowed = None
                if "restrict" in f.attrib:
                    allowed = set()
                    for tok in f.attrib["restrict"].split():
                        allowed.add(resolve_enum(ftype, tok, since, until) if ftype in enums else int(tok, 0))
                elif ftype in enums and width <= 5:
                    # Only enforce enum bounds on modifier enums (not registers/offsets)
                    all_v = enum_all_values(ftype, since, until)
                    if all_v and len(all_v) < (1 << width):
                        allowed = all_v

                # Apply DDK ModInfo tightening (e.g. FMUL_RSCALE forbids n_add, FADD_RSCALE forbids n/left)
                if fname == "special" and "special" in ddk_mod and ftype in enums:
                    ddk_allowed = set()
                    for tok in ddk_mod["special"]:
                        if tok == "none":
                            ddk_allowed.add(0)
                        else:
                            try:
                                ddk_allowed.add(resolve_enum(ftype, tok, since, until))
                            except KeyError:
                                pass
                    if ddk_allowed:
                        allowed = ddk_allowed if allowed is None else (allowed & ddk_allowed)

                if allowed is not None and width <= 6:
                    bm = 0
                    for av in allowed:
                        if 0 <= av < 64:
                            bm |= (1 << av)
                    if bm != ((1 << (1 << width)) - 1):
                        restricts.append((pos, width, bm))

            # Record key operand/modifier positions
            if fname in ("dest", "destination", "dest_register_index", "staging_register_index", "staging_register_write_index"):
                fields["dst_pos"] = pos
                fields["dst_w"] = width
            elif fname == "src0":
                fields["src_pos"][0] = pos
                fields["num_srcs"] = max(fields["num_srcs"], 1)
            elif fname == "src1":
                fields["src_pos"][1] = pos
                fields["num_srcs"] = max(fields["num_srcs"], 2)
            elif fname == "src2":
                fields["src_pos"][2] = pos
                fields["num_srcs"] = max(fields["num_srcs"], 3)
            elif fname == "src3":
                fields["src_pos"][3] = pos
                fields["num_srcs"] = max(fields["num_srcs"], 4)
            elif fname == "fau_page_index":
                fields["fau_page_pos"] = pos
            elif fname == "flow":
                fields["flow_pos"] = pos
            elif fname in ("message_slot_index", "slot"):
                fields["slot_pos"] = pos
            elif fname in ("dest_width", "dest_width_narrow", "dest_width_replicate", "dest_lane"):
                fields["dest_width_pos"] = pos
                fields["dest_width_w"] = width
            elif fname == "clamp":
                fields["clamp_pos"] = pos
            elif fname in ("round", "rounding_mode", "round_mode"):
                fields["round_pos"] = pos
                fields["round_w"] = width
            elif fname in ("special", "inf", "rscale_special"):
                fields["special_pos"] = pos
                fields["special_w"] = width
            elif fname in ("condition", "cmpf", "compare_function"):
                fields["cmpf_pos"] = pos
                fields["cmpf_w"] = width
            elif fname in ("mux_function", "muxf"):
                fields["muxf_pos"] = pos
            elif fname in ("nan_mode", "propagate_nan"):
                fields["nan_mode_pos"] = pos
            elif fname in ("swizzle0", "swz0", "widen0", "lane0", "lanes0"):
                fields["swz_pos"][0] = pos; fields["swz_w"][0] = width
            elif fname in ("swizzle1", "swz1", "widen1", "lane1", "lanes1"):
                fields["swz_pos"][1] = pos; fields["swz_w"][1] = width
            elif fname in ("swizzle2", "swz2", "widen2", "lane2", "lanes2"):
                fields["swz_pos"][2] = pos; fields["swz_w"][2] = width
            elif fname in ("abs0",):
                fields["abs_pos"][0] = pos
            elif fname in ("abs1",):
                fields["abs_pos"][1] = pos
            elif fname in ("abs2",):
                fields["abs_pos"][2] = pos
            elif fname in ("neg0",):
                fields["neg_pos"][0] = pos
            elif fname in ("neg1",):
                fields["neg_pos"][1] = pos
            elif fname in ("neg2",):
                fields["neg_pos"][2] = pos
            elif fname in ("imm", "immediate", "offset", "shift", "target"):
                if fields["imm_pos"] == 0xFF:
                    fields["imm_pos"] = pos
                    fields["imm_w"] = width

        for r in ins.findall("reserved"):
            pos = int(r.attrib["pos"])
            width = int(r.attrib["width"])
            rmask = ((1 << width) - 1) << pos
            rt = r.attrib.get("type", "zero")
            if rt == "zero":
                res_zero |= rmask
            elif rt == "one":
                res_one |= rmask

        inst_class = ((val >> 52) & 0x1F) if ((mask >> 52) & 0x1F) == 0x1F else 0xFF
        specs.append({
            "id": idx,
            "name": name,
            "variant": variant,
            "since": since,
            "until": until,
            "sem_class": sem["sem_class"],
            "dest_kind": sem["dest_kind"],
            "ftz_in": sem["ftz_in"],
            "ftz_out": sem["ftz_out"],
            "mask": mask,
            "value": val,
            "reserved_zero": res_zero,
            "reserved_one": res_one,
            "inst_class": inst_class,
            "specificity": bin(mask).count("1"),
            "restricts": restricts,
            "fields": fields,
        })

    # Append 12 Arm DDK r54p3 hardware opcodes
    for j, d in enumerate(overlay["ddk_only_opcodes"]):
        idx = 627 + j
        sem = sem_doc["opcodes"][idx]
        mask = int(d["mask"], 16)
        val = int(d["value"], 16)
        res_zero = int(d.get("reserved_zero", "0x0"), 16)
        inst_class = ((val >> 52) & 0x1F) if ((mask >> 52) & 0x1F) == 0x1F else 0xFF
        fields = {
            "dst_pos": 40 if sem["dest_kind"] != "none" else 0xFF, "dst_w": 6,
            "src_pos": [0, 8, 0xFF, 0xFF],
            "fau_page_pos": 57, "flow_pos": 59, "slot_pos": 30,
            "dest_width_pos": 0xFF, "dest_width_w": 0,
            "clamp_pos": 0xFF, "round_pos": 0xFF, "round_w": 0,
            "special_pos": 0xFF, "special_w": 0,
            "cmpf_pos": 0xFF, "cmpf_w": 0, "muxf_pos": 0xFF, "nan_mode_pos": 0xFF,
            "swz_pos": [0xFF, 0xFF, 0xFF, 0xFF], "swz_w": [0, 0, 0, 0],
            "abs_pos": [0xFF, 0xFF, 0xFF, 0xFF], "neg_pos": [0xFF, 0xFF, 0xFF, 0xFF],
            "imm_pos": 0xFF, "imm_w": 0, "num_srcs": 2,
        }
        specs.append({
            "id": idx,
            "name": d["name"],
            "variant": d.get("variant", ""),
            "since": d["since"],
            "until": d["until"],
            "sem_class": sem["sem_class"],
            "dest_kind": sem["dest_kind"],
            "ftz_in": sem["ftz_in"],
            "ftz_out": sem["ftz_out"],
            "mask": mask,
            "value": val,
            "reserved_zero": res_zero,
            "reserved_one": 0,
            "inst_class": inst_class,
            "specificity": bin(mask).count("1"),
            "restricts": [],
            "fields": fields,
        })

    assert len(specs) == 639
    return specs


def emit_files(specs):
    # Build restrict flat array
    restrict_flat = []
    restrict_ranges = []
    for sp in specs:
        start = len(restrict_flat)
        for pos, w, bm in sp["restricts"]:
            restrict_flat.append((pos, w, bm))
        restrict_ranges.append((start, len(sp["restricts"])))

    # 1. nterp_isa_tables_gen.h
    h_tables = []
    h_tables.append("// AUTO-GENERATED BY tools/gen_nterp_spec.py — DO NOT EDIT MANUALLY.")
    h_tables.append("#pragma once")
    h_tables.append("#include <cstdint>")
    h_tables.append("#include <cstddef>")
    h_tables.append("")
    h_tables.append("namespace nterp {")
    h_tables.append("")
    h_tables.append("inline constexpr uint32_t kNterpTotalSpecs = 639u;")
    h_tables.append("")
    h_tables.append("enum NterpSemClass : uint8_t {")
    for i, sc in enumerate(SEM_CLASSES):
        h_tables.append(f"    NTERP_SEM_{sc.upper()} = {i},")
    h_tables.append("};")
    h_tables.append("")
    h_tables.append("enum NterpDestKind : uint8_t {")
    for i, dk in enumerate(DEST_KINDS):
        h_tables.append(f"    NTERP_DEST_{dk.upper()} = {i},")
    h_tables.append("};")
    h_tables.append("")
    h_tables.append("enum NterpOpcode : uint16_t {")
    seen_enum = defaultdict(int)
    enum_names = []
    for sp in specs:
        base = sanitize_ident(f"NTERP_OP_{sp['name']}" + (f"_{sp['variant']}" if sp["variant"] else ""))
        c = seen_enum[base]
        seen_enum[base] += 1
        ename = base if c == 0 else f"{base}_V{sp['since']}_{sp['until']}_{c}"
        enum_names.append(ename)
        h_tables.append(f"    {ename} = {sp['id']},")
    h_tables.append("    NTERP_OP_INVALID = 0xFFFFu")
    h_tables.append("};")
    h_tables.append("")
    h_tables.append("struct NterpRestrictRule {")
    h_tables.append("    uint8_t pos;")
    h_tables.append("    uint8_t width;")
    h_tables.append("    uint64_t allowed_mask;")
    h_tables.append("};")
    h_tables.append("")
    h_tables.append("struct NterpOpMeta {")
    h_tables.append("    uint16_t id;")
    h_tables.append("    const char* name;")
    h_tables.append("    const char* variant;")
    h_tables.append("    uint8_t since;")
    h_tables.append("    uint8_t until;")
    h_tables.append("    NterpSemClass sem_class;")
    h_tables.append("    NterpDestKind dest_kind;")
    h_tables.append("    uint8_t flags; // bit0=ftz_in, bit1=ftz_out")
    h_tables.append("    uint8_t num_srcs;")
    h_tables.append("    uint8_t dst_pos;")
    h_tables.append("    uint8_t dst_w;")
    h_tables.append("    uint8_t src_pos[4];")
    h_tables.append("    uint8_t fau_page_pos;")
    h_tables.append("    uint8_t flow_pos;")
    h_tables.append("    uint8_t slot_pos;")
    h_tables.append("    uint8_t dest_width_pos;")
    h_tables.append("    uint8_t dest_width_w;")
    h_tables.append("    uint8_t clamp_pos;")
    h_tables.append("    uint8_t round_pos;")
    h_tables.append("    uint8_t round_w;")
    h_tables.append("    uint8_t special_pos;")
    h_tables.append("    uint8_t special_w;")
    h_tables.append("    uint8_t cmpf_pos;")
    h_tables.append("    uint8_t cmpf_w;")
    h_tables.append("    uint8_t muxf_pos;")
    h_tables.append("    uint8_t nan_mode_pos;")
    h_tables.append("    uint8_t swz_pos[4];")
    h_tables.append("    uint8_t swz_w[4];")
    h_tables.append("    uint8_t abs_pos[4];")
    h_tables.append("    uint8_t neg_pos[4];")
    h_tables.append("    uint8_t imm_pos;")
    h_tables.append("    uint8_t imm_w;")
    h_tables.append("    uint16_t restrict_start;")
    h_tables.append("    uint8_t restrict_count;")
    h_tables.append("    uint64_t mask;")
    h_tables.append("    uint64_t value;")
    h_tables.append("    uint64_t reserved_zero;")
    h_tables.append("    uint64_t reserved_one;")
    h_tables.append("};")
    h_tables.append("")
    h_tables.append("extern const NterpOpMeta kNterpOpMeta[kNterpTotalSpecs];")
    h_tables.append(f"extern const NterpRestrictRule kNterpRestrictRules[{max(1, len(restrict_flat))}];")
    h_tables.append("")
    h_tables.append("} // namespace nterp")
    h_tables.append("")

    # 2. nterp_decode_gen.h
    h_decode = []
    h_decode.append("// AUTO-GENERATED BY tools/gen_nterp_spec.py — DO NOT EDIT MANUALLY.")
    h_decode.append("#pragma once")
    h_decode.append("#include \"nterp_isa_tables_gen.h\"")
    h_decode.append("#include <cstdint>")
    h_decode.append("#include <cstddef>")
    h_decode.append("")
    h_decode.append("namespace nterp {")
    h_decode.append("")
    h_decode.append("enum NterpFault : uint8_t {")
    h_decode.append("    NTERP_FAULT_NONE = 0,")
    h_decode.append("    NTERP_FAULT_INSTR_INVALID_ENC = 1,")
    h_decode.append("    NTERP_FAULT_INSTR_INVALID_PC = 2,")
    h_decode.append("    NTERP_FAULT_MMU_TRANSLATION = 3,")
    h_decode.append("    NTERP_FAULT_MMU_PERMISSION = 4,")
    h_decode.append("    NTERP_FAULT_DATA_INVALID = 5,")
    h_decode.append("    NTERP_FAULT_KABOOM = 6,")
    h_decode.append("};")
    h_decode.append("")
    h_decode.append("struct NterpInsn {")
    h_decode.append("    uint64_t raw;")
    h_decode.append("    uint32_t imm32;")
    h_decode.append("    uint16_t opcode;      // NterpOpcode (0..638)")
    h_decode.append("    uint8_t  sem_class;   // NterpSemClass")
    h_decode.append("    uint8_t  dest_kind;   // NterpDestKind")
    h_decode.append("    uint8_t  dst;         // GPR 0..63 or 0xFF")
    h_decode.append("    uint8_t  num_srcs;")
    h_decode.append("    uint8_t  src[4];      // Raw 8-bit SourceEncoding")
    h_decode.append("    uint8_t  fau_page;    // 0..3")
    h_decode.append("    uint8_t  flow;        // 0..15")
    h_decode.append("    uint8_t  slot;        // 0..7")
    h_decode.append("    uint8_t  dest_width;  // raw dest_width encoding")
    h_decode.append("    uint8_t  clamp;       // 0..3")
    h_decode.append("    uint8_t  round;       // 0..4")
    h_decode.append("    uint8_t  special;     // special / inf / nan_mode")
    h_decode.append("    uint8_t  cmpf_muxf;   // cmpf or muxf")
    h_decode.append("    uint8_t  swz[4];      // per-src swizzle/widen")
    h_decode.append("    uint8_t  abs_mask;    // bit i = abs(src[i])")
    h_decode.append("    uint8_t  neg_mask;    // bit i = neg(src[i])")
    h_decode.append("    uint8_t  flags;       // bit0=ftz_in, bit1=ftz_out")
    h_decode.append("    uint8_t  _pad[3];")
    h_decode.append("};")
    h_decode.append("static_assert(sizeof(NterpInsn) <= 48, \"NterpInsn must remain compact (<= 48B)\");")
    h_decode.append("")
    h_decode.append("// Zero-allocation O(1) decision-tree decoder.")
    h_decode.append("NterpFault nterp_decode(uint64_t raw_insn, uint8_t gpu_arch, NterpInsn* out) noexcept;")
    h_decode.append("")
    h_decode.append("// Cold disassembler (zero heap allocations).")
    h_decode.append("size_t nterp_disasm(const NterpInsn* insn, char* buf, size_t cap) noexcept;")
    h_decode.append("")
    h_decode.append("} // namespace nterp")
    h_decode.append("")

    # 3. nterp_decode_gen.cpp
    # Bucket specs by instruction_class (0..31) and fallback bucket (32), sorted by descending specificity
    buckets = defaultdict(list)
    for sp in specs:
        b = sp["inst_class"] if sp["inst_class"] < 32 else 32
        buckets[b].append(sp["id"])
    for b in buckets:
        buckets[b].sort(key=lambda sid: (-specs[sid]["specificity"], sid))

    cpp = []
    cpp.append("// AUTO-GENERATED BY tools/gen_nterp_spec.py — DO NOT EDIT MANUALLY.")
    cpp.append("#include \"nterp_decode_gen.h\"")
    cpp.append("#include <cstdio>")
    cpp.append("#include <cstring>")
    cpp.append("")
    cpp.append("namespace nterp {")
    cpp.append("")
    cpp.append(f"const NterpRestrictRule kNterpRestrictRules[{max(1, len(restrict_flat))}] = {{")
    if not restrict_flat:
        cpp.append("    {0, 0, 0ULL},")
    else:
        for pos, w, bm in restrict_flat:
            cpp.append(f"    {{{pos}u, {w}u, 0x{bm:016x}ULL}},")
    cpp.append("};")
    cpp.append("")
    cpp.append("const NterpOpMeta kNterpOpMeta[kNterpTotalSpecs] = {")
    for sp in specs:
        f = sp["fields"]
        rs, rc = restrict_ranges[sp["id"]]
        flags = (1 if sp["ftz_in"] else 0) | (2 if sp["ftz_out"] else 0)
        cpp.append(
            f"    {{{sp['id']}u, \"{sp['name']}\", \"{sp['variant']}\", {sp['since']}u, {sp['until']}u, "
            f"NTERP_SEM_{sp['sem_class'].upper()}, NTERP_DEST_{sp['dest_kind'].upper()}, {flags}u, "
            f"{f['num_srcs']}u, {f['dst_pos']}u, {f['dst_w']}u, "
            f"{{{f['src_pos'][0]}u, {f['src_pos'][1]}u, {f['src_pos'][2]}u, {f['src_pos'][3]}u}}, "
            f"{f['fau_page_pos']}u, {f['flow_pos']}u, {f['slot_pos']}u, "
            f"{f['dest_width_pos']}u, {f['dest_width_w']}u, {f['clamp_pos']}u, "
            f"{f['round_pos']}u, {f['round_w']}u, {f['special_pos']}u, {f['special_w']}u, "
            f"{f['cmpf_pos']}u, {f['cmpf_w']}u, {f['muxf_pos']}u, {f['nan_mode_pos']}u, "
            f"{{{f['swz_pos'][0]}u, {f['swz_pos'][1]}u, {f['swz_pos'][2]}u, {f['swz_pos'][3]}u}}, "
            f"{{{f['swz_w'][0]}u, {f['swz_w'][1]}u, {f['swz_w'][2]}u, {f['swz_w'][3]}u}}, "
            f"{{{f['abs_pos'][0]}u, {f['abs_pos'][1]}u, {f['abs_pos'][2]}u, {f['abs_pos'][3]}u}}, "
            f"{{{f['neg_pos'][0]}u, {f['neg_pos'][1]}u, {f['neg_pos'][2]}u, {f['neg_pos'][3]}u}}, "
            f"{f['imm_pos']}u, {f['imm_w']}u, {rs}u, {rc}u, "
            f"0x{sp['mask']:016x}ULL, 0x{sp['value']:016x}ULL, "
            f"0x{sp['reserved_zero']:016x}ULL, 0x{sp['reserved_one']:016x}ULL}},"
        )
    cpp.append("};")
    cpp.append("")

    # Emit bucket arrays
    for b in range(33):
        arr = buckets.get(b, [])
        if arr:
            vals = ", ".join(str(x) + "u" for x in arr)
            cpp.append(f"static constexpr uint16_t kBucket_{b}[] = {{{vals}}};")
    cpp.append("")
    cpp.append("static inline uint32_t ext_u32(uint64_t raw, uint8_t pos, uint8_t w) noexcept {")
    cpp.append("    if (pos >= 64u || w == 0u) return 0u;")
    cpp.append("    uint64_t m = (w >= 32u) ? 0xFFFFFFFFULL : ((1ULL << w) - 1ULL);")
    cpp.append("    return static_cast<uint32_t>((raw >> pos) & m);")
    cpp.append("}")
    cpp.append("")
    cpp.append("static inline NterpFault try_match_bucket(uint64_t raw, uint8_t gpu_arch, const uint16_t* ids, size_t n, NterpInsn* out) noexcept {")
    cpp.append("    bool matched_encoding_only = false;")
    cpp.append("    for (size_t i = 0; i < n; ++i) {")
    cpp.append("        const NterpOpMeta& m = kNterpOpMeta[ids[i]];")
    cpp.append("        if ((raw & m.mask) != m.value) continue;")
    cpp.append("        if (gpu_arch < m.since || gpu_arch > m.until) {")
    cpp.append("            matched_encoding_only = true;")
    cpp.append("            continue;")
    cpp.append("        }")
    cpp.append("        // Check restrict / ModInfo rules (disambiguates aliases & enforces legality)")
    cpp.append("        bool restrict_ok = true;")
    cpp.append("        for (uint8_t r = 0; r < m.restrict_count; ++r) {")
    cpp.append("            const NterpRestrictRule& rr = kNterpRestrictRules[m.restrict_start + r];")
    cpp.append("            uint32_t fv = ext_u32(raw, rr.pos, rr.width);")
    cpp.append("            if (fv >= 64u || ((rr.allowed_mask >> fv) & 1ULL) == 0ULL) {")
    cpp.append("                restrict_ok = false;")
    cpp.append("                break;")
    cpp.append("            }")
    cpp.append("        }")
    cpp.append("        if (!restrict_ok) {")
    cpp.append("            matched_encoding_only = true;")
    cpp.append("            continue;")
    cpp.append("        }")
    cpp.append("        // Check reserved bits strictly")
    cpp.append("        if ((raw & m.reserved_zero) != 0ULL || (raw & m.reserved_one) != m.reserved_one) {")
    cpp.append("            return NTERP_FAULT_INSTR_INVALID_ENC;")
    cpp.append("        }")
    cpp.append("        std::memset(out, 0, sizeof(*out));")
    cpp.append("        out->raw = raw;")
    cpp.append("        out->opcode = m.id;")
    cpp.append("        out->sem_class = static_cast<uint8_t>(m.sem_class);")
    cpp.append("        out->dest_kind = static_cast<uint8_t>(m.dest_kind);")
    cpp.append("        out->dst = (m.dst_pos < 64u) ? static_cast<uint8_t>(ext_u32(raw, m.dst_pos, m.dst_w)) : 0xFFu;")
    cpp.append("        out->num_srcs = m.num_srcs;")
    cpp.append("        for (int s = 0; s < 4; ++s) {")
    cpp.append("            out->src[s] = (m.src_pos[s] < 64u) ? static_cast<uint8_t>((raw >> m.src_pos[s]) & 0xFFu) : 0xFFu;")
    cpp.append("            out->swz[s] = (m.swz_pos[s] < 64u) ? static_cast<uint8_t>(ext_u32(raw, m.swz_pos[s], m.swz_w[s])) : 0u;")
    cpp.append("            if (m.abs_pos[s] < 64u && ((raw >> m.abs_pos[s]) & 1ULL)) out->abs_mask |= static_cast<uint8_t>(1u << s);")
    cpp.append("            if (m.neg_pos[s] < 64u && ((raw >> m.neg_pos[s]) & 1ULL)) out->neg_mask |= static_cast<uint8_t>(1u << s);")
    cpp.append("        }")
    cpp.append("        out->fau_page = (m.fau_page_pos < 64u) ? static_cast<uint8_t>((raw >> m.fau_page_pos) & 0x3u) : 0u;")
    cpp.append("        out->flow = (m.flow_pos < 64u) ? static_cast<uint8_t>((raw >> m.flow_pos) & 0xFu) : 0u;")
    cpp.append("        out->slot = (m.slot_pos < 64u) ? static_cast<uint8_t>((raw >> m.slot_pos) & 0x7u) : 0u;")
    cpp.append("        out->dest_width = (m.dest_width_pos < 64u) ? static_cast<uint8_t>(ext_u32(raw, m.dest_width_pos, m.dest_width_w)) : 0u;")
    cpp.append("        out->clamp = (m.clamp_pos < 64u) ? static_cast<uint8_t>((raw >> m.clamp_pos) & 0x3u) : 0u;")
    cpp.append("        out->round = (m.round_pos < 64u) ? static_cast<uint8_t>(ext_u32(raw, m.round_pos, m.round_w)) : 0u;")
    cpp.append("        if (m.special_pos < 64u) out->special = static_cast<uint8_t>(ext_u32(raw, m.special_pos, m.special_w));")
    cpp.append("        else if (m.nan_mode_pos < 64u) out->special = static_cast<uint8_t>((raw >> m.nan_mode_pos) & 1u);")
    cpp.append("        if (m.cmpf_pos < 64u) out->cmpf_muxf = static_cast<uint8_t>(ext_u32(raw, m.cmpf_pos, m.cmpf_w));")
    cpp.append("        else if (m.muxf_pos < 64u) out->cmpf_muxf = static_cast<uint8_t>((raw >> m.muxf_pos) & 0x3u);")
    cpp.append("        out->imm32 = (m.imm_pos < 64u) ? ext_u32(raw, m.imm_pos, m.imm_w) : 0u;")
    cpp.append("        out->flags = m.flags;")
    cpp.append("        return NTERP_FAULT_NONE;")
    cpp.append("    }")
    cpp.append("    (void)matched_encoding_only;")
    cpp.append("    return NTERP_FAULT_INSTR_INVALID_ENC;")
    cpp.append("}")
    cpp.append("")
    cpp.append("NterpFault nterp_decode(uint64_t raw_insn, uint8_t gpu_arch, NterpInsn* out) noexcept {")
    cpp.append("    if (!out || gpu_arch < 9u || gpu_arch > 14u) return NTERP_FAULT_INSTR_INVALID_ENC;")
    cpp.append("    const uint8_t ic = static_cast<uint8_t>((raw_insn >> 52) & 0x1Fu);")
    cpp.append("    switch (ic) {")
    for b in range(32):
        arr = buckets.get(b, [])
        if arr:
            cpp.append(f"        case {b}u: {{")
            cpp.append(f"            NterpFault f = try_match_bucket(raw_insn, gpu_arch, kBucket_{b}, {len(arr)}u, out);")
            cpp.append("            if (f == NTERP_FAULT_NONE) return NTERP_FAULT_NONE;")
            cpp.append("            break;")
            cpp.append("        }")
    cpp.append("        default: break;")
    cpp.append("    }")
    if buckets.get(32):
        cpp.append(f"    return try_match_bucket(raw_insn, gpu_arch, kBucket_32, {len(buckets[32])}u, out);")
    else:
        cpp.append("    return NTERP_FAULT_INSTR_INVALID_ENC;")
    cpp.append("}")
    cpp.append("")
    cpp.append("size_t nterp_disasm(const NterpInsn* insn, char* buf, size_t cap) noexcept {")
    cpp.append("    if (!buf || cap == 0u) return 0u;")
    cpp.append("    if (!insn || insn->opcode >= kNterpTotalSpecs) {")
    cpp.append("        return static_cast<size_t>(std::snprintf(buf, cap, \"INVALID\"));")
    cpp.append("    }")
    cpp.append("    const NterpOpMeta& m = kNterpOpMeta[insn->opcode];")
    cpp.append("    int n = 0;")
    cpp.append("    if (m.variant[0] != '\\0') {")
    cpp.append("        n = std::snprintf(buf, cap, \"%s.%s\", m.name, m.variant);")
    cpp.append("    } else {")
    cpp.append("        n = std::snprintf(buf, cap, \"%s\", m.name);")
    cpp.append("    }")
    cpp.append("    if (n < 0) return 0u;")
    cpp.append("    size_t pos = static_cast<size_t>(n);")
    cpp.append("    if (insn->dst != 0xFFu && pos + 8u < cap) {")
    cpp.append("        int k = std::snprintf(buf + pos, cap - pos, \" r%u\", static_cast<unsigned>(insn->dst));")
    cpp.append("        if (k > 0) pos += static_cast<size_t>(k);")
    cpp.append("    }")
    cpp.append("    return pos < cap ? pos : cap - 1u;")
    cpp.append("}")
    cpp.append("")
    cpp.append("} // namespace nterp")
    cpp.append("")

    # 4. Decoupled valhall2spirv/generated/vh_decode_gen.{h,cpp} (zero dependency on src/nterp/)
    vh_h = [
        "// AUTO-GENERATED BY tools/gen_nterp_spec.py — DO NOT EDIT MANUALLY.",
        "// Decoupled zero-alloc Valhall v9-v14 decoder for valhall2spirv (639 specs + DDK ModInfo).",
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace v2s {",
        "",
        "inline constexpr uint32_t kVhTotalSpecs = 639u;",
        "",
        "enum VhSemClass : uint8_t {",
    ]
    for i, sc in enumerate(SEM_CLASSES):
        vh_h.append(f"    VH_SEM_{sc.upper()} = {i},")
    vh_h.append("};")
    vh_h.append("")
    vh_h.append("enum VhDestKind : uint8_t {")
    for i, dk in enumerate(DEST_KINDS):
        vh_h.append(f"    VH_DEST_{dk.upper()} = {i},")
    vh_h.append("};")
    vh_h.append("")
    vh_h.append("enum VhOpcode : uint16_t {")
    vh_seen = defaultdict(int)
    for sp in specs:
        base = sanitize_ident(f"VH_OP_{sp['name']}" + (f"_{sp['variant']}" if sp["variant"] else ""))
        c = vh_seen[base]
        vh_seen[base] += 1
        ename = base if c == 0 else f"{base}_V{sp['since']}_{sp['until']}_{c}"
        vh_h.append(f"    {ename} = {sp['id']},")
    vh_h.append("    VH_OP_INVALID = 0xFFFFu")
    vh_h.append("};")
    vh_h.append("")
    vh_h.append("enum VhDecodeStatus : uint8_t {")
    vh_h.append("    VH_DEC_OK = 0,")
    vh_h.append("    VH_DEC_INVALID_ENC = 1,")
    vh_h.append("};")
    vh_h.append("")
    vh_h.append("struct VhRestrictRule {")
    vh_h.append("    uint8_t pos;")
    vh_h.append("    uint8_t width;")
    vh_h.append("    uint64_t allowed_mask;")
    vh_h.append("};")
    vh_h.append("")
    vh_h.append("struct VhOpMeta {")
    vh_h.append("    uint16_t id;")
    vh_h.append("    const char *name;")
    vh_h.append("    const char *variant;")
    vh_h.append("    uint8_t since;")
    vh_h.append("    uint8_t until;")
    vh_h.append("    VhSemClass sem_class;")
    vh_h.append("    VhDestKind dest_kind;")
    vh_h.append("    uint8_t flags; // bit0=ftz_in, bit1=ftz_out")
    vh_h.append("    uint8_t num_srcs;")
    vh_h.append("    uint8_t dst_pos;")
    vh_h.append("    uint8_t dst_w;")
    vh_h.append("    uint8_t src_pos[4];")
    vh_h.append("    uint8_t fau_page_pos;")
    vh_h.append("    uint8_t flow_pos;")
    vh_h.append("    uint8_t slot_pos;")
    vh_h.append("    uint8_t dest_width_pos;")
    vh_h.append("    uint8_t dest_width_w;")
    vh_h.append("    uint8_t clamp_pos;")
    vh_h.append("    uint8_t round_pos;")
    vh_h.append("    uint8_t round_w;")
    vh_h.append("    uint8_t special_pos;")
    vh_h.append("    uint8_t special_w;")
    vh_h.append("    uint8_t cmpf_pos;")
    vh_h.append("    uint8_t cmpf_w;")
    vh_h.append("    uint8_t muxf_pos;")
    vh_h.append("    uint8_t nan_mode_pos;")
    vh_h.append("    uint8_t swz_pos[4];")
    vh_h.append("    uint8_t swz_w[4];")
    vh_h.append("    uint8_t abs_pos[4];")
    vh_h.append("    uint8_t neg_pos[4];")
    vh_h.append("    uint8_t imm_pos;")
    vh_h.append("    uint8_t imm_w;")
    vh_h.append("    uint16_t restrict_start;")
    vh_h.append("    uint8_t restrict_count;")
    vh_h.append("    uint64_t mask;")
    vh_h.append("    uint64_t value;")
    vh_h.append("    uint64_t reserved_zero;")
    vh_h.append("    uint64_t reserved_one;")
    vh_h.append("};")
    vh_h.append("")
    vh_h.append("struct VhInsn {")
    vh_h.append("    uint64_t raw;")
    vh_h.append("    uint32_t imm32;")
    vh_h.append("    uint16_t opcode;")
    vh_h.append("    uint8_t  sem_class;")
    vh_h.append("    uint8_t  dest_kind;")
    vh_h.append("    uint8_t  dst;")
    vh_h.append("    uint8_t  num_srcs;")
    vh_h.append("    uint8_t  src[4];")
    vh_h.append("    uint8_t  fau_page;")
    vh_h.append("    uint8_t  flow;")
    vh_h.append("    uint8_t  slot;")
    vh_h.append("    uint8_t  dest_width;")
    vh_h.append("    uint8_t  clamp;")
    vh_h.append("    uint8_t  round;")
    vh_h.append("    uint8_t  special;")
    vh_h.append("    uint8_t  cmpf_muxf;")
    vh_h.append("    uint8_t  swz[4];")
    vh_h.append("    uint8_t  abs_mask;")
    vh_h.append("    uint8_t  neg_mask;")
    vh_h.append("    uint8_t  flags;")
    vh_h.append("    uint8_t  _pad[3];")
    vh_h.append("};")
    vh_h.append('static_assert(sizeof(VhInsn) <= 48, "VhInsn must remain compact (<= 48B)");')
    vh_h.append("")
    vh_h.append("extern const VhOpMeta kVhOpMeta[kVhTotalSpecs];")
    vh_h.append(f"extern const VhRestrictRule kVhRestrictRules[{max(1, len(restrict_flat))}];")
    vh_h.append("")
    vh_h.append("/** Zero-allocation O(1) Valhall v9-v14 decoder with DDK ModInfo validation. */")
    vh_h.append("VhDecodeStatus vh_decode(uint64_t raw_insn, uint8_t gpu_arch, VhInsn *out) noexcept;")
    vh_h.append("")
    vh_h.append("/** Cold zero-allocation disassembler for diagnostic reporting. */")
    vh_h.append("size_t vh_disasm(const VhInsn *insn, char *buf, size_t cap) noexcept;")
    vh_h.append("")
    vh_h.append("}  // namespace v2s")
    vh_h.append("")

    vh_cpp = [
        "// AUTO-GENERATED BY tools/gen_nterp_spec.py — DO NOT EDIT MANUALLY.",
        '#include "vh_decode_gen.h"',
        "#include <cstdio>",
        "#include <cstring>",
        "",
        "namespace v2s {",
        "",
        f"const VhRestrictRule kVhRestrictRules[{max(1, len(restrict_flat))}] = {{",
    ]
    if not restrict_flat:
        vh_cpp.append("    {0, 0, 0ULL},")
    else:
        for pos, w, bm in restrict_flat:
            vh_cpp.append(f"    {{{pos}u, {w}u, 0x{bm:016x}ULL}},")
    vh_cpp.append("};")
    vh_cpp.append("")
    vh_cpp.append("const VhOpMeta kVhOpMeta[kVhTotalSpecs] = {")
    for sp in specs:
        f = sp["fields"]
        rs, rc = restrict_ranges[sp["id"]]
        flags = (1 if sp["ftz_in"] else 0) | (2 if sp["ftz_out"] else 0)
        vh_cpp.append(
            f"    {{{sp['id']}u, \"{sp['name']}\", \"{sp['variant']}\", {sp['since']}u, {sp['until']}u, "
            f"VH_SEM_{sp['sem_class'].upper()}, VH_DEST_{sp['dest_kind'].upper()}, {flags}u, "
            f"{f['num_srcs']}u, {f['dst_pos']}u, {f['dst_w']}u, "
            f"{{{f['src_pos'][0]}u, {f['src_pos'][1]}u, {f['src_pos'][2]}u, {f['src_pos'][3]}u}}, "
            f"{f['fau_page_pos']}u, {f['flow_pos']}u, {f['slot_pos']}u, "
            f"{f['dest_width_pos']}u, {f['dest_width_w']}u, {f['clamp_pos']}u, "
            f"{f['round_pos']}u, {f['round_w']}u, {f['special_pos']}u, {f['special_w']}u, "
            f"{f['cmpf_pos']}u, {f['cmpf_w']}u, {f['muxf_pos']}u, {f['nan_mode_pos']}u, "
            f"{{{f['swz_pos'][0]}u, {f['swz_pos'][1]}u, {f['swz_pos'][2]}u, {f['swz_pos'][3]}u}}, "
            f"{{{f['swz_w'][0]}u, {f['swz_w'][1]}u, {f['swz_w'][2]}u, {f['swz_w'][3]}u}}, "
            f"{{{f['abs_pos'][0]}u, {f['abs_pos'][1]}u, {f['abs_pos'][2]}u, {f['abs_pos'][3]}u}}, "
            f"{{{f['neg_pos'][0]}u, {f['neg_pos'][1]}u, {f['neg_pos'][2]}u, {f['neg_pos'][3]}u}}, "
            f"{f['imm_pos']}u, {f['imm_w']}u, {rs}u, {rc}u, "
            f"0x{sp['mask']:016x}ULL, 0x{sp['value']:016x}ULL, "
            f"0x{sp['reserved_zero']:016x}ULL, 0x{sp['reserved_one']:016x}ULL}},"
        )
    vh_cpp.append("};")
    vh_cpp.append("")
    for b in range(33):
        arr = buckets.get(b, [])
        if arr:
            vals = ", ".join(str(x) + "u" for x in arr)
            vh_cpp.append(f"static constexpr uint16_t kVhBucket_{b}[] = {{{vals}}};")
    vh_cpp.append("")
    vh_cpp.append("static inline uint32_t vh_ext_u32(uint64_t raw, uint8_t pos, uint8_t w) noexcept {")
    vh_cpp.append("    if (pos >= 64u || w == 0u) return 0u;")
    vh_cpp.append("    const uint64_t m = (w >= 32u) ? 0xFFFFFFFFULL : ((1ULL << w) - 1ULL);")
    vh_cpp.append("    return static_cast<uint32_t>((raw >> pos) & m);")
    vh_cpp.append("}")
    vh_cpp.append("")
    vh_cpp.append("static inline VhDecodeStatus vh_try_match_bucket(uint64_t raw, uint8_t gpu_arch, const uint16_t *ids, size_t n, VhInsn *out) noexcept {")
    vh_cpp.append("    for (size_t i = 0; i < n; ++i) {")
    vh_cpp.append("        const VhOpMeta &m = kVhOpMeta[ids[i]];")
    vh_cpp.append("        if ((raw & m.mask) != m.value) continue;")
    vh_cpp.append("        if (gpu_arch < m.since || gpu_arch > m.until) continue;")
    vh_cpp.append("        bool restrict_ok = true;")
    vh_cpp.append("        for (uint8_t r = 0; r < m.restrict_count; ++r) {")
    vh_cpp.append("            const VhRestrictRule &rr = kVhRestrictRules[m.restrict_start + r];")
    vh_cpp.append("            const uint32_t fv = vh_ext_u32(raw, rr.pos, rr.width);")
    vh_cpp.append("            if (fv >= 64u || ((rr.allowed_mask >> fv) & 1ULL) == 0ULL) {")
    vh_cpp.append("                restrict_ok = false;")
    vh_cpp.append("                break;")
    vh_cpp.append("            }")
    vh_cpp.append("        }")
    vh_cpp.append("        if (!restrict_ok) continue;")
    vh_cpp.append("        if ((raw & m.reserved_zero) != 0ULL || (raw & m.reserved_one) != m.reserved_one) {")
    vh_cpp.append("            return VH_DEC_INVALID_ENC;")
    vh_cpp.append("        }")
    vh_cpp.append("        std::memset(out, 0, sizeof(*out));")
    vh_cpp.append("        out->raw = raw;")
    vh_cpp.append("        out->opcode = m.id;")
    vh_cpp.append("        out->sem_class = static_cast<uint8_t>(m.sem_class);")
    vh_cpp.append("        out->dest_kind = static_cast<uint8_t>(m.dest_kind);")
    vh_cpp.append("        out->dst = (m.dst_pos < 64u) ? static_cast<uint8_t>(vh_ext_u32(raw, m.dst_pos, m.dst_w)) : 0xFFu;")
    vh_cpp.append("        out->num_srcs = m.num_srcs;")
    vh_cpp.append("        for (int s = 0; s < 4; ++s) {")
    vh_cpp.append("            out->src[s] = (m.src_pos[s] < 64u) ? static_cast<uint8_t>((raw >> m.src_pos[s]) & 0xFFu) : 0xFFu;")
    vh_cpp.append("            out->swz[s] = (m.swz_pos[s] < 64u) ? static_cast<uint8_t>(vh_ext_u32(raw, m.swz_pos[s], m.swz_w[s])) : 0u;")
    vh_cpp.append("            if (m.abs_pos[s] < 64u && ((raw >> m.abs_pos[s]) & 1ULL)) out->abs_mask |= static_cast<uint8_t>(1u << s);")
    vh_cpp.append("            if (m.neg_pos[s] < 64u && ((raw >> m.neg_pos[s]) & 1ULL)) out->neg_mask |= static_cast<uint8_t>(1u << s);")
    vh_cpp.append("        }")
    vh_cpp.append("        out->fau_page = (m.fau_page_pos < 64u) ? static_cast<uint8_t>((raw >> m.fau_page_pos) & 0x3u) : 0u;")
    vh_cpp.append("        out->flow = (m.flow_pos < 64u) ? static_cast<uint8_t>((raw >> m.flow_pos) & 0xFu) : 0u;")
    vh_cpp.append("        out->slot = (m.slot_pos < 64u) ? static_cast<uint8_t>((raw >> m.slot_pos) & 0x7u) : 0u;")
    vh_cpp.append("        out->dest_width = (m.dest_width_pos < 64u) ? static_cast<uint8_t>(vh_ext_u32(raw, m.dest_width_pos, m.dest_width_w)) : 0u;")
    vh_cpp.append("        out->clamp = (m.clamp_pos < 64u) ? static_cast<uint8_t>((raw >> m.clamp_pos) & 0x3u) : 0u;")
    vh_cpp.append("        out->round = (m.round_pos < 64u) ? static_cast<uint8_t>(vh_ext_u32(raw, m.round_pos, m.round_w)) : 0u;")
    vh_cpp.append("        if (m.special_pos < 64u) out->special = static_cast<uint8_t>(vh_ext_u32(raw, m.special_pos, m.special_w));")
    vh_cpp.append("        else if (m.nan_mode_pos < 64u) out->special = static_cast<uint8_t>((raw >> m.nan_mode_pos) & 1u);")
    vh_cpp.append("        if (m.cmpf_pos < 64u) out->cmpf_muxf = static_cast<uint8_t>(vh_ext_u32(raw, m.cmpf_pos, m.cmpf_w));")
    vh_cpp.append("        else if (m.muxf_pos < 64u) out->cmpf_muxf = static_cast<uint8_t>((raw >> m.muxf_pos) & 0x3u);")
    vh_cpp.append("        out->imm32 = (m.imm_pos < 64u) ? vh_ext_u32(raw, m.imm_pos, m.imm_w) : 0u;")
    vh_cpp.append("        out->flags = m.flags;")
    vh_cpp.append("        return VH_DEC_OK;")
    vh_cpp.append("    }")
    vh_cpp.append("    return VH_DEC_INVALID_ENC;")
    vh_cpp.append("}")
    vh_cpp.append("")
    vh_cpp.append("VhDecodeStatus vh_decode(uint64_t raw_insn, uint8_t gpu_arch, VhInsn *out) noexcept {")
    vh_cpp.append("    if (!out || gpu_arch < 9u || gpu_arch > 14u) return VH_DEC_INVALID_ENC;")
    vh_cpp.append("    const uint8_t ic = static_cast<uint8_t>((raw_insn >> 52) & 0x1Fu);")
    vh_cpp.append("    switch (ic) {")
    for b in range(32):
        arr = buckets.get(b, [])
        if arr:
            vh_cpp.append(f"        case {b}u: {{")
            vh_cpp.append(f"            const VhDecodeStatus st = vh_try_match_bucket(raw_insn, gpu_arch, kVhBucket_{b}, {len(arr)}u, out);")
            vh_cpp.append("            if (st == VH_DEC_OK) return VH_DEC_OK;")
            vh_cpp.append("            break;")
            vh_cpp.append("        }")
    vh_cpp.append("        default: break;")
    vh_cpp.append("    }")
    if buckets.get(32):
        vh_cpp.append(f"    return vh_try_match_bucket(raw_insn, gpu_arch, kVhBucket_32, {len(buckets[32])}u, out);")
    else:
        vh_cpp.append("    return VH_DEC_INVALID_ENC;")
    vh_cpp.append("}")
    vh_cpp.append("")
    vh_cpp.append("size_t vh_disasm(const VhInsn *insn, char *buf, size_t cap) noexcept {")
    vh_cpp.append("    if (!buf || cap == 0u) return 0u;")
    vh_cpp.append("    if (!insn || insn->opcode >= kVhTotalSpecs) {")
    vh_cpp.append('        return static_cast<size_t>(std::snprintf(buf, cap, "INVALID"));')
    vh_cpp.append("    }")
    vh_cpp.append("    const VhOpMeta &m = kVhOpMeta[insn->opcode];")
    vh_cpp.append("    int n = 0;")
    vh_cpp.append("    if (m.variant[0] != '\\0') {")
    vh_cpp.append('        n = std::snprintf(buf, cap, "%s.%s", m.name, m.variant);')
    vh_cpp.append("    } else {")
    vh_cpp.append('        n = std::snprintf(buf, cap, "%s", m.name);')
    vh_cpp.append("    }")
    vh_cpp.append("    if (n < 0) return 0u;")
    vh_cpp.append("    size_t pos = static_cast<size_t>(n);")
    vh_cpp.append("    if (insn->dst != 0xFFu && pos + 8u < cap) {")
    vh_cpp.append('        int k = std::snprintf(buf + pos, cap - pos, " r%u", static_cast<unsigned>(insn->dst));')
    vh_cpp.append("        if (k > 0) pos += static_cast<size_t>(k);")
    vh_cpp.append("    }")
    vh_cpp.append("    return pos < cap ? pos : cap - 1u;")
    vh_cpp.append("}")
    vh_cpp.append("")
    vh_cpp.append("}  // namespace v2s")
    vh_cpp.append("")

    ast_list, overlay = nterp_dsl.load_dsl_ast()
    return {
        os.path.join(OUT_DIR, "nterp_isa_tables_gen.h"): "\n".join(h_tables),
        os.path.join(OUT_DIR, "nterp_decode_gen.h"): "\n".join(h_decode),
        os.path.join(OUT_DIR, "nterp_decode_gen.cpp"): "\n".join(cpp),
        os.path.join(OUT_DIR, "nterp_eval_gen.h"): nterp_dsl.emit_eval_header(ast_list),
        os.path.join(OUT_DIR, "nterp_eval_gen.cpp"): nterp_dsl.emit_eval_source(ast_list),
        str(nterp_dsl.GEN_Z3_PATH): nterp_dsl.emit_z3_python(ast_list, overlay),
        os.path.join(V2S_OUT_DIR, "vh_decode_gen.h"): "\n".join(vh_h),
        os.path.join(V2S_OUT_DIR, "vh_decode_gen.cpp"): "\n".join(vh_cpp),
        os.path.join(V2S_OUT_DIR, "valhall_spirv_lower_gen.h"): nterp_dsl.emit_spirv_lower_header(ast_list),
        os.path.join(V2S_OUT_DIR, "valhall_spirv_lower_gen.cpp"): nterp_dsl.emit_spirv_lower_cpp(ast_list),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Verify generated files match specs with 0 drift")
    args = ap.parse_args()

    specs = load_and_validate()
    files = emit_files(specs)

    if args.check:
        drift = []
        for path, content in files.items():
            if not os.path.exists(path):
                drift.append(f"MISSING: {path}")
                continue
            with open(path, "r") as f:
                actual = f.read()
            if actual != content:
                drift.append(f"DRIFT: {path}")
        if drift:
            print("gen_nterp_spec.py --check FAILED:", file=sys.stderr)
            for d in drift:
                print(" ", d, file=sys.stderr)
            return 1
        print(f"gen_nterp_spec.py --check PASS: 639 specs (627 mesa_kraid + 12 ddk_r54p3), 0 drift.")
        return 0

    for path, content in files.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
        print(f"Generated {os.path.relpath(path, REPO_ROOT)} ({len(content)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
