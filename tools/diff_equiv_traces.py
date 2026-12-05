#!/usr/bin/env python3
"""Compare mali_equiv_sink JSONL streams from panthor2kbase vs panthor_lifted.

Supports two trace schemas:
  1. panthor_lifted `mali_equiv_recorder` JSONL:
     {"seq": N, "kind": "HW_INIT|AS_UPDATE|CSG_CONFIG|CS_KICK|SHADER_EXEC|...", "as": A, "arg0": ..., ...}
  2. basedpan `check_equiv.py` JSONL:
     {"event": "va_bind", "logical_bo_id": B, "gpu_va": "0x...", "size_bytes": S}
     {"event": "dispatch", "wg_x": X, "wg_y": Y, "wg_z": Z, "srdt_va": "0x...", ...}

Verifies exact event sequence equivalence or VA alpha-renaming equivalence
(base_a + delta == base_b per logical BO / AS) without external dependencies.
"""

import argparse
import json
import sys
from typing import Any, Dict, List, Tuple


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return events


def parse_int(val: Any) -> int:
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        return int(val, 0)
    return 0


def compare_mali_equiv(
    lhs: List[Dict[str, Any]],
    rhs: List[Dict[str, Any]],
    ignore_kinds: set,
) -> Tuple[bool, List[str]]:
    lhs_f = [e for e in lhs if e.get("kind") not in ignore_kinds]
    rhs_f = [e for e in rhs if e.get("kind") not in ignore_kinds]
    diffs: List[str] = []

    if len(lhs_f) != len(rhs_f):
        diffs.append(f"event count mismatch: lhs={len(lhs_f)} rhs={len(rhs_f)}")

    for i, (a, b) in enumerate(zip(lhs_f, rhs_f)):
        if a.get("kind") != b.get("kind"):
            diffs.append(f"idx {i}: kind mismatch lhs={a.get('kind')} rhs={b.get('kind')}")
            continue
        kind = a.get("kind")
        if kind == "SHADER_EXEC":
            # Compare opcode and workgroup dimensions; allow VA delta on arg1 (srdt_va)
            if (a.get("arg0"), a.get("arg2"), a.get("arg3")) != (
                b.get("arg0"), b.get("arg2"), b.get("arg3")
            ):
                diffs.append(
                    f"idx {i} SHADER_EXEC mismatch: "
                    f"lhs=({a.get('arg0')},{a.get('arg2')},{a.get('arg3')}) "
                    f"rhs=({b.get('arg0')},{b.get('arg2')},{b.get('arg3')})"
                )
        elif kind in ("HW_INIT", "L2_POWER", "HW_RESET", "CSG_CONFIG"):
            if a.get("arg0") != b.get("arg0") or a.get("arg1") != b.get("arg1"):
                diffs.append(
                    f"idx {i} {kind} mismatch: lhs=({a.get('arg0')},{a.get('arg1')}) "
                    f"rhs=({b.get('arg0')},{b.get('arg1')})"
                )

    return (len(diffs) == 0), diffs


def compare_basedpan_va_renaming(
    lhs: List[Dict[str, Any]],
    rhs: List[Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    """Verify VA alpha-renaming equivalence for basedpan va_bind + dispatch streams."""
    diffs: List[str] = []
    lhs_binds = {e["logical_bo_id"]: e for e in lhs if e.get("event") == "va_bind"}
    rhs_binds = {e["logical_bo_id"]: e for e in rhs if e.get("event") == "va_bind"}

    if set(lhs_binds.keys()) != set(rhs_binds.keys()):
        diffs.append(
            f"logical_bo_id set mismatch: lhs={sorted(lhs_binds)} rhs={sorted(rhs_binds)}"
        )
        return False, diffs

    # Build per-BO delta map: rhs_va - lhs_va
    deltas: Dict[int, Tuple[int, int, int]] = {}
    for bo_id, lb in lhs_binds.items():
        rb = rhs_binds[bo_id]
        lsz = parse_int(lb.get("size_bytes", 0))
        rsz = parse_int(rb.get("size_bytes", 0))
        if lsz != rsz:
            diffs.append(f"BO {bo_id}: size mismatch lhs={lsz} rhs={rsz}")
        lva = parse_int(lb.get("gpu_va", 0))
        rva = parse_int(rb.get("gpu_va", 0))
        deltas[bo_id] = (lva, lva + lsz, rva - lva)

    lhs_disp = [e for e in lhs if e.get("event") == "dispatch"]
    rhs_disp = [e for e in rhs if e.get("event") == "dispatch"]
    if len(lhs_disp) != len(rhs_disp):
        diffs.append(f"dispatch count mismatch: lhs={len(lhs_disp)} rhs={len(rhs_disp)}")
        return False, diffs

    def translate_va(va: int) -> int:
        for lo, hi, delta in deltas.values():
            if lo <= va < hi:
                return va + delta
        return va

    for i, (ld, rd) in enumerate(zip(lhs_disp, rhs_disp)):
        for dim in ("wg_x", "wg_y", "wg_z"):
            if ld.get(dim) != rd.get(dim):
                diffs.append(f"dispatch {i}: {dim} mismatch lhs={ld.get(dim)} rhs={rd.get(dim)}")
        for va_field in ("srdt_va", "spd_va", "descriptor_va"):
            if va_field in ld and va_field in rd:
                expected_rva = translate_va(parse_int(ld[va_field]))
                actual_rva = parse_int(rd[va_field])
                if expected_rva != actual_rva:
                    diffs.append(
                        f"dispatch {i}: {va_field} alpha-renaming mismatch "
                        f"expected={hex(expected_rva)} actual={hex(actual_rva)}"
                    )

    return (len(diffs) == 0), diffs


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="Diff Mali equivalence JSONL traces.")
    parser.add_argument("lhs", help="Reference JSONL trace (e.g. panthor2kbase -> kbase_emu)")
    parser.add_argument("rhs", help="Candidate JSONL trace (e.g. panthor_lifted)")
    parser.add_argument(
        "--schema",
        choices=["auto", "mali_equiv", "basedpan"],
        default="auto",
        help="Trace schema (default: auto-detect)",
    )
    parser.add_argument(
        "--ignore-kinds",
        default="AS_UPDATE",
        help="Comma-separated mali_equiv kinds to ignore (default: AS_UPDATE)",
    )
    args = parser.parse_args(argv)

    lhs = load_jsonl(args.lhs)
    rhs = load_jsonl(args.rhs)

    schema = args.schema
    if schema == "auto":
        sample = lhs[0] if lhs else (rhs[0] if rhs else {})
        schema = "basedpan" if "event" in sample else "mali_equiv"

    if schema == "basedpan":
        ok, diffs = compare_basedpan_va_renaming(lhs, rhs)
    else:
        ignore = {k.strip() for k in args.ignore_kinds.split(",") if k.strip()}
        ok, diffs = compare_mali_equiv(lhs, rhs, ignore)

    if ok:
        print(f"EQUIVALENT ({schema}): {len(lhs)} lhs events vs {len(rhs)} rhs events")
        return 0

    print(f"DIVERGENT ({schema}): {len(diffs)} difference(s)", file=sys.stderr)
    for d in diffs:
        print(f"  - {d}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
