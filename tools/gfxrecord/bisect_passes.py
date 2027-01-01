#!/usr/bin/env python3
"""Ergonomic pluggable render-pass bisector for GFXReconstruct replays.

Workflow:
  1. Collect lightweight pass metadata (PANTHOR_DUMP_PASSES_MODE=meta, zero PPMs)
     or reuse a cached meta directory (--meta-dir / <out-dir>/meta).
  2. Either:
       - Walk the VA producer DAG backwards from --follow-va, OR
       - Binary-search pass sequence numbers [start_seq..end_seq].
  3. Dump ONLY the candidate seq indices via PANTHOR_DUMP_PASSES_SEQ, evaluate
     them with a pluggable predicate (--eval or --eval-expr), clean up
     intermediate dumps, and report the exact frontier pass + lockstep command.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import operator
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
REPLAY_PY = REPO_ROOT / "tools" / "gfxrecord" / "replay.py"
SHRINK_FAILURE_PY = REPO_ROOT / "tools" / "fuzzer" / "py" / "shrink_failure.py"
EXTRACT_SPIRV_PY = REPO_ROOT / "tools" / "gfxrecord" / "extract_spirv.py"

VK_FMT_B10G11R11_UFLOAT = 122
VK_FMT_E5B9G9R9_UFLOAT = 123
VK_FMT_R32_SFLOAT = 100
VK_FMT_R16G16B16A16_SFLOAT = 97
VK_FMT_R32G32B32A32_SFLOAT = 109


def _parse_hex(v: Any) -> int:
    if isinstance(v, int):
        return v
    if not v:
        return 0
    return int(str(v), 0)


def _decode_b10g11r11(raw: np.ndarray, w: int, h: int) -> np.ndarray:
    """Decode VK_FORMAT_B10G11R11_UFLOAT_PACK32 uint32 buffer -> (H, W, 3) float32."""
    u = raw.view(np.uint32).reshape(h, w)
    out = np.empty((h, w, 3), dtype=np.float32)

    def _f11(bits: np.ndarray) -> np.ndarray:
        exp = (bits >> 6) & 0x1F
        mant = bits & 0x3F
        res = np.zeros_like(bits, dtype=np.float32)
        sub = (exp == 0) & (mant != 0)
        norm = (exp > 0) & (exp < 31)
        special = exp == 31
        if np.any(sub):
            res[sub] = (mant[sub].astype(np.float32) / 64.0) * (2.0 ** -14)
        if np.any(norm):
            res[norm] = (1.0 + mant[norm].astype(np.float32) / 64.0) * np.ldexp(
                1.0, exp[norm].astype(np.int32) - 15
            )
        if np.any(special):
            res[special] = np.where(mant[special] == 0, np.inf, np.nan)
        return res

    def _f10(bits: np.ndarray) -> np.ndarray:
        exp = (bits >> 5) & 0x1F
        mant = bits & 0x1F
        res = np.zeros_like(bits, dtype=np.float32)
        sub = (exp == 0) & (mant != 0)
        norm = (exp > 0) & (exp < 31)
        special = exp == 31
        if np.any(sub):
            res[sub] = (mant[sub].astype(np.float32) / 32.0) * (2.0 ** -14)
        if np.any(norm):
            res[norm] = (1.0 + mant[norm].astype(np.float32) / 32.0) * np.ldexp(
                1.0, exp[norm].astype(np.int32) - 15
            )
        if np.any(special):
            res[special] = np.where(mant[special] == 0, np.inf, np.nan)
        return res

    out[..., 0] = _f11(u & 0x7FF)
    out[..., 1] = _f11((u >> 11) & 0x7FF)
    out[..., 2] = _f10((u >> 22) & 0x3FF)
    return out


def _decode_e5b9g9r9(raw: np.ndarray, w: int, h: int) -> np.ndarray:
    """Decode VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 uint32 buffer -> (H, W, 3) float32."""
    u = raw.view(np.uint32).reshape(h, w)
    r = (u & 0x1FF).astype(np.float32)
    g = ((u >> 9) & 0x1FF).astype(np.float32)
    b = ((u >> 18) & 0x1FF).astype(np.float32)
    e = ((u >> 27) & 0x1F).astype(np.int32) - 15 - 9
    scale = np.ldexp(1.0, e).astype(np.float32)
    return np.stack([r * scale, g * scale, b * scale], axis=-1)


def _read_ppm(path: Path) -> np.ndarray:
    data = path.read_bytes()
    idx = 0
    tokens: List[bytes] = []
    while len(tokens) < 4:
        while idx < len(data) and data[idx : idx + 1].isspace():
            idx += 1
        if data[idx : idx + 1] == b"#":
            while idx < len(data) and data[idx : idx + 1] != b"\n":
                idx += 1
            continue
        start = idx
        while idx < len(data) and not data[idx : idx + 1].isspace():
            idx += 1
        tokens.append(data[start:idx])
    magic = tokens[0]
    if magic != b"P6":
        raise ValueError(f"Unsupported PPM magic {magic!r} in {path}")
    w, h, _maxv = int(tokens[1]), int(tokens[2]), int(tokens[3])
    # Skip single whitespace byte after maxval.
    idx += 1
    arr = np.frombuffer(data, dtype=np.uint8, count=w * h * 3, offset=idx)
    return arr.reshape(h, w, 3).copy()


def _load_surface(dump_dir: Path, entry: Dict[str, Any], w: int, h: int) -> Optional[np.ndarray]:
    raw_name = entry.get("raw") or ""
    bpp = int(entry.get("bpp", 0))
    vk_fmt = int(entry.get("vk_format", 0))
    if raw_name:
        raw_path = dump_dir / raw_name
        if raw_path.exists():
            raw = np.fromfile(raw_path, dtype=np.uint8)
            expected = w * h * bpp
            if raw.size >= expected:
                raw = raw[:expected]
                if vk_fmt == VK_FMT_B10G11R11_UFLOAT and bpp == 4:
                    return _decode_b10g11r11(raw, w, h)
                if vk_fmt == VK_FMT_E5B9G9R9_UFLOAT and bpp == 4:
                    return _decode_e5b9G9R9(raw, w, h)
                if vk_fmt == VK_FMT_R32_SFLOAT and bpp == 4:
                    return raw.view(np.float32).reshape(h, w, 1)
                if bpp == 8:
                    return raw.view(np.float16).reshape(h, w, 4).astype(np.float32)
                if bpp == 16:
                    return raw.view(np.float32).reshape(h, w, 4)
    ppm_name = entry.get("ppm") or ""
    if ppm_name:
        ppm_path = dump_dir / ppm_name
        if ppm_path.exists():
            return _read_ppm(ppm_path)
    return None


@dataclass
class PassContext:
    seq: int
    meta: Dict[str, Any]
    dump_dir: Path
    target_rt_index: int = 0

    @property
    def width(self) -> int:
        return int(self.meta.get("width", 0))

    @property
    def height(self) -> int:
        return int(self.meta.get("height", 0))

    def rt(self, index: Optional[int] = None) -> Optional[np.ndarray]:
        if index is None:
            index = self.target_rt_index
        rts = self.meta.get("rts", [])
        if index < 0 or index >= len(rts):
            return None
        return _load_surface(self.dump_dir, rts[index], self.width, self.height)

    def tex(self, slot: int) -> Optional[np.ndarray]:
        p = self.dump_dir / f"pass_{self.seq:04d}_tex{slot}.ppm"
        if p.exists():
            return _read_ppm(p)
        return None


_CMP_OPS: Dict[str, Callable[[float, float], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}


def _make_builtin_eval(spec: str) -> Callable[[PassContext], bool]:
    # e.g. "nonzero_fraction>0.001", "mean_rgb>1.0", "finite_only", "max_val>0"
    m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)(?:(>=|<=|==|!=|>|<)([-+0-9.eE]+))?$", spec.strip())
    if not m:
        raise ValueError(f"Invalid builtin eval spec: {spec!r}")
    name, op_str, val_str = m.group(1), m.group(2), m.group(3)
    op = _CMP_OPS.get(op_str) if op_str else None
    thresh = float(val_str) if val_str is not None else 0.0

    def _eval(ctx: PassContext) -> bool:
        arr = ctx.rt()
        if arr is None:
            raise RuntimeError(f"Pass {ctx.seq} has no dumped rt[{ctx.target_rt_index}]")
        if name == "nonzero_fraction":
            f = float(np.any(arr != 0, axis=-1).mean())
            return op(f, thresh) if op else (f > 0.0)
        if name == "nonzero_pixels":
            n = float(np.any(arr != 0, axis=-1).sum())
            return op(n, thresh) if op else (n > 0.0)
        if name == "mean_rgb":
            v = float(arr[..., :3].mean())
            return op(v, thresh) if op else (v > 0.0)
        if name == "max_val":
            v = float(np.nanmax(arr))
            return op(v, thresh) if op else (v > 0.0)
        if name == "finite_only":
            return bool(np.all(np.isfinite(arr)))
        raise ValueError(f"Unknown builtin evaluator: {name!r}")

    return _eval


def _load_evaluator(eval_spec: Optional[str], eval_expr: Optional[str]) -> Callable[[PassContext], Any]:
    if eval_expr:
        code = compile(eval_expr, "<--eval-expr>", "eval")

        def _expr_eval(ctx: PassContext) -> Any:
            rt = ctx.rt()
            if rt is None:
                raise RuntimeError(f"Pass {ctx.seq} has no dumped rt[{ctx.target_rt_index}]")
            return eval(code, {"np": np}, {"rt": rt, "meta": ctx.meta, "seq": ctx.seq, "ctx": ctx})

        return _expr_eval

    if not eval_spec:
        return _make_builtin_eval("nonzero_fraction>0.0001")

    if eval_spec.startswith("builtin:"):
        return _make_builtin_eval(eval_spec[len("builtin:") :])

    if ":" not in eval_spec:
        raise ValueError("--eval must be builtin:<name> or <file.py>:<func>")
    file_s, func_name = eval_spec.rsplit(":", 1)
    path = Path(file_s).expanduser().resolve()
    spec = importlib.util.spec_from_file_location("bisect_user_eval", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load eval module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, func_name)
    if not callable(fn):
        raise TypeError(f"{file_s}:{func_name} is not callable")
    return fn


def _run_replay(
    trace: Path,
    driver: str,
    host: str,
    backend: str,
    frames: str,
    out_dir: Path,
    dump_dir: Path,
    extra_env: Dict[str, str],
    replay_env_args: List[str],
    dump_spv: bool = False,
    exec_debug: Optional[int] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(REPLAY_PY),
        "--driver",
        driver,
        "--host",
        host,
        "--backend",
        backend,
        "--frames",
        frames,
        "--out-dir",
        str(out_dir),
        "--dump-passes-dir",
        str(dump_dir),
        "--no-bcn-layer",
    ]
    if dump_spv:
        cmd.append("--dump-spv")
    if exec_debug is not None:
        cmd.extend(["--exec-debug", str(exec_debug)])
    for e in replay_env_args:
        cmd.extend(["--env", e])
    for k, v in extra_env.items():
        cmd.extend(["--env", f"{k}={v}"])
    cmd.append(str(trace))

    print(f"[bisect] running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log_path = out_dir / "replay.log"
    log_path.write_text(proc.stdout or "")
    if proc.returncode != 0:
        # replay.py returns 1 on pixel mismatch vs LVP control even when the replay itself succeeded.
        if "Replay finished (rc=0," not in (proc.stdout or ""):
            tail = "\n".join((proc.stdout or "").splitlines()[-25:])
            raise RuntimeError(f"replay.py failed (rc={proc.returncode}):\n{tail}")


def _load_meta_dir(meta_dir: Path) -> Dict[int, Dict[str, Any]]:
    passes: Dict[int, Dict[str, Any]] = {}
    for p in sorted(meta_dir.glob("pass_*_meta.json")):
        try:
            m = json.loads(p.read_text())
            seq = int(m["pass_seq"])
            passes[seq] = m
        except Exception as exc:
            print(f"[bisect] warning: failed to parse {p}: {exc}", file=sys.stderr)
    return passes


def _build_writer_index(passes: Dict[int, Dict[str, Any]]) -> Dict[int, List[Tuple[int, int]]]:
    """Map guest VA -> sorted list of (pass_seq, rt_index) writers."""
    writers: Dict[int, List[Tuple[int, int]]] = {}
    for seq in sorted(passes):
        for rt in passes[seq].get("rts", []):
            va = _parse_hex(rt.get("guest_va", 0))
            if va:
                rt_idx = int(rt.get("index", 0))
                writers.setdefault(va, []).append((seq, rt_idx))
    return writers


def _last_writer_before(
    writers: Dict[int, List[Tuple[int, int]]],
    va: int,
    seq_limit: int,
    inclusive: bool = False,
) -> Optional[Tuple[int, int]]:
    lst = writers.get(va)
    if not lst:
        return None
    best: Optional[Tuple[int, int]] = None
    for entry in lst:
        s = entry[0]
        if (s <= seq_limit) if inclusive else (s < seq_limit):
            best = entry
        else:
            break
    return best


def _collect_ancestor_chain(
    passes: Dict[int, Dict[str, Any]],
    writers: Dict[int, List[Tuple[int, int]]],
    root_va: int,
    max_seq: int,
    max_depth: int = 32,
) -> Tuple[List[int], Dict[int, int]]:
    """BFS backwards from last writer of root_va.

    Returns (sorted unique seqs, map of seq -> producer rt_index that feeds downstream).
    """
    start = _last_writer_before(writers, root_va, max_seq, inclusive=True)
    if start is None:
        return [], {}
    visited: Set[int] = set()
    rt_targets: Dict[int, int] = {start[0]: start[1]}
    queue: List[Tuple[int, int]] = [(start[0], 0)]
    while queue:
        seq, depth = queue.pop(0)
        if seq in visited:
            continue
        visited.add(seq)
        if depth >= max_depth:
            continue
        meta = passes.get(seq)
        if not meta:
            continue
        for tex in meta.get("textures", []):
            tva = _parse_hex(tex.get("guest_va", 0))
            if not tva:
                continue
            prod = _last_writer_before(writers, tva, seq, inclusive=False)
            if prod is not None:
                pseq, prt = prod
                if pseq not in rt_targets:
                    rt_targets[pseq] = prt
                if pseq not in visited:
                    queue.append((pseq, depth + 1))
    return sorted(visited), rt_targets


def _format_seq_list(seqs: Sequence[int]) -> str:
    if not seqs:
        return ""
    s = sorted(set(seqs))
    parts: List[str] = []
    lo = hi = s[0]
    for x in s[1:]:
        if x == hi + 1:
            hi = x
        else:
            parts.append(f"{lo}-{hi}" if hi > lo else str(lo))
            lo = hi = x
    parts.append(f"{lo}-{hi}" if hi > lo else str(lo))
    return ",".join(parts)


def _cleanup_pass_files(dump_dir: Path, seqs: Sequence[int]) -> None:
    for seq in seqs:
        for p in dump_dir.glob(f"pass_{seq:04d}_rt*.ppm"):
            p.unlink(missing_ok=True)
        for p in dump_dir.glob(f"pass_{seq:04d}_rt*.raw"):
            p.unlink(missing_ok=True)
        for p in dump_dir.glob(f"pass_{seq:04d}_tex*.ppm"):
            p.unlink(missing_ok=True)


def _print_frontier(
    frontier_seq: int,
    passes: Dict[int, Dict[str, Any]],
    results: Dict[int, bool],
    trace: Path,
    driver: str,
    host: str,
    frames: str,
) -> None:
    m = passes[frontier_seq]
    vs = m.get("vs_hash", "0x0")
    fs = m.get("fs_hash", "0x0")
    print("\n" + "=" * 72)
    print(f"FRONTIER PASS: seq={frontier_seq}  ({m.get('width')}x{m.get('height')})")
    print(f"  vs_hash : {vs}")
    print(f"  fs_hash : {fs}")
    print(f"  eval    : {results.get(frontier_seq)}")
    print("  RTs:")
    for rt in m.get("rts", []):
        print(
            f"    rt[{rt.get('index')}] va={rt.get('guest_va')} blk={rt.get('blk')} "
            f"bpp={rt.get('bpp')} vk_fmt={rt.get('vk_format')} blend={rt.get('blend')} "
            f"nz={rt.get('nonzero_pixels')}"
        )
    print("  Textures:")
    for t in m.get("textures", [])[:16]:
        print(
            f"    tex[{t.get('index')}] va={t.get('guest_va')} {t.get('w')}x{t.get('h')} "
            f"fmt={t.get('mali_fmt')} blk={t.get('blk')} srgb={t.get('srgb')}"
        )
    if len(m.get("textures", [])) > 16:
        print(f"    ... ({len(m['textures']) - 16} more textures)")
    print("\nSuggested lockstep command:")
    print(
        f"  PANTHOR_VULKEND_LOCKSTEP_HASH={fs} python3 tools/gfxrecord/replay.py "
        f"--driver {driver} --host {host} --backend lockstep --frames {frames} {trace}"
    )
    print("=" * 72)


def _sha256_file(path: Path, max_bytes: int = 0) -> Tuple[str, int, bool]:
    """Return (sha256_hex, size_bytes, truncated)."""
    size = path.stat().st_size
    h = hashlib.sha256()
    remaining = max_bytes if max_bytes > 0 else size
    truncated = max_bytes > 0 and size > max_bytes
    with path.open("rb") as f:
        while remaining > 0:
            chunk = f.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest(), size, truncated


def _find_spirv_tool(name: str) -> Optional[Path]:
    vendored = REPO_ROOT / "third_party" / "prebuilts" / "spirv-tools" / name
    if vendored.is_file():
        return vendored
    found = shutil.which(name)
    return Path(found) if found else None


def _discover_pass_resources(
    seq: int,
    meta: Dict[str, Any],
    dump_dir: Path,
    max_bytes: int = 0,
) -> Dict[str, List[Dict[str, Any]]]:
    """Collect all tracked input/output resources (textures, SSBOs, color RTs, DS attachments) for a pass.

    Supports both currently-emitted vulkend dump files (pass_XXXX_rt*.{ppm,raw}, pass_XXXX_tex*.ppm)
    and forward-compatible SSBO/DS dump files (pass_XXXX_ssbo*.bin, pass_XXXX_ds*.{raw,ppm}) as well
    as metadata entries under textures/rts/ds/ssbos/input_ssbos/output_ssbos/attachments.
    """
    inputs: List[Dict[str, Any]] = []
    outputs: List[Dict[str, Any]] = []
    seen_in: Set[str] = set()
    seen_out: Set[str] = set()
    w = int(meta.get("width", 0))
    h = int(meta.get("height", 0))

    def _add_file_info(rec: Dict[str, Any], path: Path) -> None:
        if not path.is_file():
            rec["dumped"] = False
            return
        digest, size, trunc = _sha256_file(path, max_bytes=max_bytes)
        rec["dumped"] = True
        rec["file"] = path.name
        rec["bytes"] = size
        rec["sha256"] = digest
        if trunc:
            rec["truncated"] = True

    def _check_surface_stats(rec: Dict[str, Any], entry: Dict[str, Any]) -> None:
        arr = _load_surface(dump_dir, entry, w, h) if (w > 0 and h > 0) else None
        if arr is None:
            return
        finite = np.isfinite(arr)
        rec["nonfinite_count"] = int((~finite).sum())
        rec["nonzero_pixels"] = int(np.any(arr != 0, axis=-1).sum()) if arr.ndim == 3 else int((arr != 0).sum())
        if finite.any():
            rec["mean"] = round(float(arr[finite].mean()), 6)
            rec["min"] = round(float(arr[finite].min()), 6)
            rec["max"] = round(float(arr[finite].max()), 6)

    # Input textures
    for tex in meta.get("textures", []):
        idx = int(tex.get("index", 0))
        key = f"tex[{idx}]"
        seen_in.add(key)
        rec: Dict[str, Any] = {
            "key": key,
            "kind": "texture",
            "index": idx,
            "guest_va": tex.get("guest_va", "0x0"),
            "w": tex.get("w", 0),
            "h": tex.get("h", 0),
            "d": tex.get("d", 1),
            "mali_fmt": tex.get("mali_fmt", ""),
            "blk": tex.get("blk", 0),
        }
        tex_raw = dump_dir / f"pass_{seq:04d}_tex{idx}.raw"
        tex_ppm = dump_dir / f"pass_{seq:04d}_tex{idx}.ppm"
        tex_file = tex_raw if tex_raw.is_file() else tex_ppm
        _add_file_info(rec, tex_file)
        if tex_ppm.is_file():
            try:
                arr = _read_ppm(tex_ppm)
                rec["nonzero_pixels"] = int(np.any(arr != 0, axis=-1).sum())
                rec["mean"] = round(float(arr.mean()), 6)
            except Exception as exc:
                rec["read_error"] = str(exc)
        inputs.append(rec)

    # Extra dumped texture files not listed in metadata
    for p in sorted(dump_dir.glob(f"pass_{seq:04d}_tex*.*")):
        m = re.match(rf"^pass_{seq:04d}_tex(\d+)\.(raw|ppm|bin)$", p.name)
        if not m:
            continue
        key = f"tex[{int(m.group(1))}]"
        if key in seen_in:
            continue
        seen_in.add(key)
        rec = {"key": key, "kind": "texture", "index": int(m.group(1)), "guest_va": "0x0"}
        _add_file_info(rec, p)
        inputs.append(rec)

    # Input/output SSBOs from metadata (forward-compatible)
    for meta_key, target_list, seen_set, default_dir in (
        ("input_ssbos", inputs, seen_in, "in"),
        ("output_ssbos", outputs, seen_out, "out"),
        ("ssbos", outputs, seen_out, "rw"),
    ):
        for entry in meta.get(meta_key, []) or []:
            idx = int(entry.get("index", entry.get("binding", 0)))
            key = f"ssbo[{idx}]"
            if key in seen_set:
                continue
            seen_set.add(key)
            rec = {
                "key": key,
                "kind": "ssbo",
                "direction": entry.get("direction", default_dir),
                "index": idx,
                "guest_va": entry.get("guest_va", "0x0"),
                "declared_bytes": int(entry.get("size_bytes", entry.get("bytes", 0))),
            }
            fname = entry.get("file") or ""
            fpath = (dump_dir / fname) if fname else (dump_dir / f"pass_{seq:04d}_ssbo{idx}.bin")
            _add_file_info(rec, fpath)
            target_list.append(rec)

    # Extra dumped SSBO files on disk (pass_XXXX_ssbo<N>[_in|_out].bin)
    for p in sorted(dump_dir.glob(f"pass_{seq:04d}_ssbo*.bin")):
        m = re.match(rf"^pass_{seq:04d}_ssbo(\d+)(?:_(in|out))?\.bin$", p.name)
        if not m:
            continue
        idx = int(m.group(1))
        direction = m.group(2) or "rw"
        key = f"ssbo[{idx}]"
        if direction == "in":
            if key in seen_in:
                continue
            seen_in.add(key)
            rec = {"key": key, "kind": "ssbo", "direction": "in", "index": idx, "guest_va": "0x0"}
            _add_file_info(rec, p)
            inputs.append(rec)
        else:
            if key in seen_out:
                continue
            seen_out.add(key)
            rec = {"key": key, "kind": "ssbo", "direction": direction, "index": idx, "guest_va": "0x0"}
            _add_file_info(rec, p)
            outputs.append(rec)

    # Output color render targets / attachments
    for rt in meta.get("rts", []):
        idx = int(rt.get("index", 0))
        key = f"rt[{idx}]"
        seen_out.add(key)
        rec = {
            "key": key,
            "kind": "attachment",
            "index": idx,
            "guest_va": rt.get("guest_va", "0x0"),
            "blk": rt.get("blk", 0),
            "bpp": rt.get("bpp", 0),
            "vk_format": rt.get("vk_format", 0),
            "blend": bool(rt.get("blend", False)),
            "nonzero_pixels": int(rt.get("nonzero_pixels", 0)),
        }
        raw_name = rt.get("raw") or ""
        ppm_name = rt.get("ppm") or ""
        if raw_name and (dump_dir / raw_name).is_file():
            _add_file_info(rec, dump_dir / raw_name)
        elif ppm_name and (dump_dir / ppm_name).is_file():
            _add_file_info(rec, dump_dir / ppm_name)
        else:
            rec["dumped"] = False
        try:
            _check_surface_stats(rec, rt)
        except Exception as exc:
            rec["read_error"] = str(exc)
        outputs.append(rec)

    # Depth/stencil attachment (metadata + optional dump files)
    ds = meta.get("ds")
    if isinstance(ds, dict) and ds.get("d_va"):
        rec = {
            "key": "ds[0]",
            "kind": "depth_stencil",
            "index": 0,
            "guest_va": ds.get("d_va", "0x0"),
            "d_write": bool(ds.get("d_write", False)),
            "d_cmp": ds.get("d_cmp", 0),
        }
        ds_raw = dump_dir / f"pass_{seq:04d}_ds.raw"
        ds_ppm = dump_dir / f"pass_{seq:04d}_ds.ppm"
        _add_file_info(rec, ds_raw if ds_raw.is_file() else ds_ppm)
        if ds.get("d_write"):
            outputs.append(rec)
        else:
            inputs.append(rec)

    # Extra attachments declared under meta["attachments"] (forward-compatible)
    for att in meta.get("attachments", []) or []:
        idx = int(att.get("index", 0))
        key = f"att[{idx}]"
        if key in seen_out:
            continue
        seen_out.add(key)
        rec = {
            "key": key,
            "kind": "attachment",
            "index": idx,
            "guest_va": att.get("guest_va", "0x0"),
            "role": att.get("role", "color"),
        }
        fname = att.get("file") or ""
        if fname:
            _add_file_info(rec, dump_dir / fname)
        else:
            rec["dumped"] = False
        outputs.append(rec)

    return {"inputs": inputs, "outputs": outputs}


def _diff_resource_pair(
    cand_rec: Dict[str, Any],
    ref_rec: Dict[str, Any],
    cand_dir: Path,
    ref_dir: Path,
) -> Optional[Dict[str, Any]]:
    """Compare one resource record between candidate and reference dump dirs.

    Returns a divergence dict if different, else None.
    """
    if cand_rec.get("dumped") and ref_rec.get("dumped"):
        if cand_rec.get("sha256") == ref_rec.get("sha256") and cand_rec.get("bytes") == ref_rec.get("bytes"):
            return None
        diff: Dict[str, Any] = {
            "key": cand_rec["key"],
            "kind": cand_rec["kind"],
            "guest_va": cand_rec.get("guest_va", "0x0"),
            "cand_file": cand_rec.get("file", ""),
            "ref_file": ref_rec.get("file", ""),
            "cand_sha256": cand_rec.get("sha256", ""),
            "ref_sha256": ref_rec.get("sha256", ""),
            "cand_bytes": cand_rec.get("bytes", 0),
            "ref_bytes": ref_rec.get("bytes", 0),
        }
        cand_path = cand_dir / cand_rec.get("file", "")
        ref_path = ref_dir / ref_rec.get("file", "")
        try:
            if cand_path.suffix == ".ppm" and ref_path.suffix == ".ppm":
                a = _read_ppm(cand_path).astype(np.float32)
                b = _read_ppm(ref_path).astype(np.float32)
                if a.shape == b.shape:
                    d = np.abs(a - b)
                    diff["mae"] = round(float(d.mean()), 6)
                    diff["max_err"] = round(float(d.max()), 6)
                    diff["diff_pixels"] = int(np.any(d > 0, axis=-1).sum())
                else:
                    diff["shape_mismatch"] = [list(a.shape), list(b.shape)]
            elif cand_path.is_file() and ref_path.is_file():
                ab = np.fromfile(cand_path, dtype=np.uint8)
                bb = np.fromfile(ref_path, dtype=np.uint8)
                min_n = min(ab.size, bb.size)
                diff_bytes = int((ab[:min_n] != bb[:min_n]).sum()) + abs(ab.size - bb.size)
                diff["diff_bytes"] = diff_bytes
        except Exception as exc:
            diff["diff_error"] = str(exc)
        return diff

    if cand_rec.get("dumped") != ref_rec.get("dumped"):
        return {
            "key": cand_rec["key"],
            "kind": cand_rec["kind"],
            "guest_va": cand_rec.get("guest_va", "0x0"),
            "cand_dumped": bool(cand_rec.get("dumped")),
            "ref_dumped": bool(ref_rec.get("dumped")),
        }

    # Neither dumped on disk: fall back to metadata checks (guest_va, nonzero_pixels)
    if cand_rec.get("nonzero_pixels") != ref_rec.get("nonzero_pixels"):
        return {
            "key": cand_rec["key"],
            "kind": cand_rec["kind"],
            "guest_va": cand_rec.get("guest_va", "0x0"),
            "cand_nonzero_pixels": cand_rec.get("nonzero_pixels"),
            "ref_nonzero_pixels": ref_rec.get("nonzero_pixels"),
        }
    return None


def _run_track_all_resources(
    args: argparse.Namespace,
    trace: Path,
    out_dir: Path,
    candidates: List[int],
    passes: Dict[int, Dict[str, Any]],
) -> Tuple[Optional[int], Optional[Dict[str, Any]]]:
    """Instrument and track all input/output SSBOs, textures, and attachments pass-by-pass.

    Returns (first_diverging_seq, first_divergence_record).
    """
    full_dir = out_dir / "resource_dumps"
    ref_dir = Path(args.ref_dump_dir).expanduser().resolve() if args.ref_dump_dir else None

    env: Dict[str, str] = {
        "PANTHOR_DUMP_PASSES_MODE": "full",
        "PANTHOR_DUMP_PASSES_ALL_RESOURCES": "1",
        "PANTHOR_DUMP_SSBOS": "1",
        "PANTHOR_DUMP_ATTACHMENTS": "1",
        "PANTHOR_DUMP_TEXTURES": "1",
        "PANTHOR_DUMP_RAW": "1",
    }
    if candidates:
        env["PANTHOR_DUMP_PASSES_SEQ"] = _format_seq_list(candidates)

    print(
        f"[bisect:track] Capturing full per-pass inputs/outputs for {len(candidates)} pass(es) -> {full_dir}",
        flush=True,
    )
    _run_replay(
        trace=trace,
        driver=args.driver,
        host=args.host,
        backend=args.backend,
        frames=args.frames,
        out_dir=out_dir / "track_run",
        dump_dir=full_dir,
        extra_env=env,
        replay_env_args=args.env,
        exec_debug=args.exec_debug,
    )

    ref_passes = _load_meta_dir(ref_dir) if (ref_dir and ref_dir.is_dir()) else {}
    trace_entries: List[Dict[str, Any]] = []
    first_div: Optional[Dict[str, Any]] = None
    first_div_seq: Optional[int] = None

    for seq in candidates:
        meta_p = full_dir / f"pass_{seq:04d}_meta.json"
        if meta_p.is_file():
            m = json.loads(meta_p.read_text())
            passes[seq] = m
        else:
            m = passes.get(seq, {"pass_seq": seq})
        res = _discover_pass_resources(seq, m, full_dir, max_bytes=args.track_max_bytes)
        entry: Dict[str, Any] = {
            "pass_seq": seq,
            "width": m.get("width", 0),
            "height": m.get("height", 0),
            "vs_hash": m.get("vs_hash", "0x0"),
            "fs_hash": m.get("fs_hash", "0x0"),
            "inputs": res["inputs"],
            "outputs": res["outputs"],
        }

        divergences: List[Dict[str, Any]] = []
        input_divergences: List[Dict[str, Any]] = []
        if ref_dir and seq in ref_passes:
            ref_res = _discover_pass_resources(seq, ref_passes[seq], ref_dir, max_bytes=args.track_max_bytes)
            ref_in = {r["key"]: r for r in ref_res["inputs"]}
            ref_out = {r["key"]: r for r in ref_res["outputs"]}
            for r in res["inputs"]:
                if r["key"] in ref_in:
                    d = _diff_resource_pair(r, ref_in[r["key"]], full_dir, ref_dir)
                    if d is not None:
                        d["direction"] = "input"
                        input_divergences.append(d)
            for r in res["outputs"]:
                if r["key"] in ref_out:
                    d = _diff_resource_pair(r, ref_out[r["key"]], full_dir, ref_dir)
                    if d is not None:
                        d["direction"] = "output"
                        divergences.append(d)
            entry["input_divergences"] = input_divergences
            entry["output_divergences"] = divergences
            if divergences or input_divergences:
                entry["diverged"] = True
                if first_div is None:
                    first_div_seq = seq
                    first_div = {
                        "pass_seq": seq,
                        "mode": "reference_diff",
                        "inputs_clean": len(input_divergences) == 0,
                        "vs_hash": entry["vs_hash"],
                        "fs_hash": entry["fs_hash"],
                        "width": entry["width"],
                        "height": entry["height"],
                        "output_divergences": divergences,
                        "input_divergences": input_divergences,
                    }
        else:
            # Self-consistency integrity checks when no reference dump dir is supplied.
            anomalies: List[Dict[str, Any]] = []
            for r in res["outputs"]:
                if int(r.get("nonfinite_count", 0)) > 0:
                    anomalies.append({
                        "key": r["key"],
                        "kind": r["kind"],
                        "guest_va": r.get("guest_va", "0x0"),
                        "reason": "nonfinite_values",
                        "nonfinite_count": r["nonfinite_count"],
                    })
                elif r.get("dumped") and r.get("kind") == "attachment" and r.get("nonzero_pixels", 0) == 0:
                    any_in_nz = any(inp.get("nonzero_pixels", 0) > 0 for inp in res["inputs"])
                    if any_in_nz:
                        anomalies.append({
                            "key": r["key"],
                            "kind": r["kind"],
                            "guest_va": r.get("guest_va", "0x0"),
                            "reason": "zeroed_output_with_nonzero_input",
                        })
            entry["anomalies"] = anomalies
            if anomalies:
                entry["diverged"] = True
                if first_div is None:
                    first_div_seq = seq
                    first_div = {
                        "pass_seq": seq,
                        "mode": "integrity_check",
                        "inputs_clean": True,
                        "vs_hash": entry["vs_hash"],
                        "fs_hash": entry["fs_hash"],
                        "width": entry["width"],
                        "height": entry["height"],
                        "output_divergences": anomalies,
                        "input_divergences": [],
                    }

        trace_entries.append(entry)

    trace_path = out_dir / "resource_trace.json"
    trace_path.write_text(
        json.dumps(
            {
                "driver": args.driver,
                "host": args.host,
                "backend": args.backend,
                "frames": args.frames,
                "ref_dump_dir": str(ref_dir) if ref_dir else None,
                "pass_count": len(trace_entries),
                "passes": trace_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[bisect:track] Wrote resource manifest: {trace_path}", flush=True)

    if first_div is not None:
        div_path = out_dir / "first_divergence.json"
        div_path.write_text(json.dumps(first_div, indent=2) + "\n", encoding="utf-8")
        print("\n" + "=" * 72)
        print(
            f"FIRST DIVERGENCE: seq={first_div_seq}  mode={first_div['mode']}  "
            f"inputs_clean={first_div['inputs_clean']}"
        )
        print(f"  vs_hash : {first_div['vs_hash']}")
        print(f"  fs_hash : {first_div['fs_hash']}")
        for d in first_div.get("output_divergences", []):
            detail = d.get("reason") or (
                f"mae={d.get('mae')} max={d.get('max_err')}" if "mae" in d else f"diff_bytes={d.get('diff_bytes')}"
            )
            print(f"  [OUT] {d['key']} ({d['kind']} va={d.get('guest_va')}): {detail}")
        for d in first_div.get("input_divergences", []):
            detail = (
                f"mae={d.get('mae')} max={d.get('max_err')}" if "mae" in d else f"diff_bytes={d.get('diff_bytes')}"
            )
            print(f"  [IN ] {d['key']} ({d['kind']} va={d.get('guest_va')}): {detail}")
        print(f"  Saved   : {div_path}")
        print("=" * 72)
    else:
        print("[bisect:track] No resource divergence detected across tracked passes.")

    return first_div_seq, first_div


def _run_spirv_reduce(
    args: argparse.Namespace,
    trace: Path,
    out_dir: Path,
    frontier_seq: int,
    meta: Dict[str, Any],
) -> int:
    """Optionally run spirv-reduce on the diverging pass's shader to shrink it to a minimal repro."""
    reduce_dir = Path(args.spirv_reduce_out_dir).expanduser().resolve() if args.spirv_reduce_out_dir else (out_dir / "spirv_reduce")
    reduce_dir.mkdir(parents=True, exist_ok=True)
    fs_hash = str(meta.get("fs_hash", "0x0"))
    vs_hash = str(meta.get("vs_hash", "0x0"))

    spirv_reduce = _find_spirv_tool("spirv-reduce")
    spirv_val = _find_spirv_tool("spirv-val")
    spirv_dis = _find_spirv_tool("spirv-dis")

    # 1. Locate the input SPIR-V module.
    spv_path: Optional[Path] = Path(args.spirv_reduce_spv).expanduser().resolve() if args.spirv_reduce_spv else None
    if spv_path is None:
        spv_dump_dir = out_dir / "spv_dump"
        print(f"[bisect:reduce] No --spirv-reduce-spv provided; capturing SPIR-V via replay.py --dump-spv -> {spv_dump_dir}", flush=True)
        try:
            _run_replay(
                trace=trace,
                driver=args.driver,
                host=args.host,
                backend=args.backend,
                frames=args.frames,
                out_dir=out_dir / "spv_dump_run",
                dump_dir=spv_dump_dir,
                extra_env={"PANTHOR_DUMP_PASSES_SEQ": str(frontier_seq)},
                replay_env_args=args.env,
                dump_spv=True,
                exec_debug=args.exec_debug,
            )
        except Exception as exc:
            print(f"[bisect:reduce] warning: replay --dump-spv failed: {exc}", file=sys.stderr)
        candidates = sorted(spv_dump_dir.rglob("*.spv")) + sorted((out_dir / "spv_dump_run").rglob("*.spv"))
        fs_token = fs_hash.lower().removeprefix("0x")
        for c in candidates:
            if fs_token and fs_token != "0" and fs_token in c.name.lower():
                spv_path = c
                break
        if spv_path is None and candidates:
            spv_path = candidates[0]

    summary: Dict[str, Any] = {
        "frontier_seq": frontier_seq,
        "vs_hash": vs_hash,
        "fs_hash": fs_hash,
        "step_limit": args.spirv_reduce_step_limit,
        "status": "skipped",
    }

    if spv_path is None or not spv_path.is_file():
        msg = (
            f"Could not locate failing .spv for seq={frontier_seq} (fs={fs_hash}). "
            f"Pass --spirv-reduce-spv <path> or extract with tools/gfxrecord/extract_spirv.py."
        )
        print(f"[bisect:reduce] {msg}", file=sys.stderr)
        summary["status"] = "missing_spv"
        summary["message"] = msg
        (reduce_dir / "reduce_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 1

    orig_copy = reduce_dir / "original.spv"
    shutil.copy2(spv_path, orig_copy)
    orig_words = orig_copy.stat().st_size // 4
    summary["original_spv"] = str(orig_copy)
    summary["original_words"] = orig_words

    if spirv_reduce is None:
        msg = "spirv-reduce not found in third_party/prebuilts/spirv-tools or PATH."
        print(f"[bisect:reduce] {msg}", file=sys.stderr)
        summary["status"] = "missing_tool"
        summary["message"] = msg
        (reduce_dir / "reduce_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 1

    # 2. If no custom oracle command is given and panthor_fuzzer is built, delegate to shrink_failure.py.
    fuzzer_bin = REPO_ROOT / "build" / "tools" / "fuzzer" / "panthor_fuzzer"
    if not args.spirv_reduce_cmd and fuzzer_bin.is_file() and SHRINK_FAILURE_PY.is_file():
        icd = "panvk" if "panvk" in args.driver.lower() else "ddk"
        cmd = [
            sys.executable,
            str(SHRINK_FAILURE_PY),
            "--mode=spv",
            f"--spv={orig_copy}",
            f"--out-dir={reduce_dir}",
            f"--icd={icd}",
            f"--step-limit={args.spirv_reduce_step_limit}",
        ]
        if args.spirv_reduce_vs:
            cmd.extend(["--stage=graphics", f"--vs={Path(args.spirv_reduce_vs).expanduser().resolve()}"])
        print(f"[bisect:reduce] Delegating to shrink_failure.py: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        reduced_spv = reduce_dir / "reduced.spv"
        reduced_words = (reduced_spv.stat().st_size // 4) if reduced_spv.is_file() else orig_words
        summary.update({
            "status": "ok" if res.returncode == 0 else f"error({res.returncode})",
            "method": "shrink_failure.py",
            "reduced_spv": str(reduced_spv) if reduced_spv.is_file() else None,
            "reduced_words": reduced_words,
            "output": (res.stdout or "")[-2000:],
        })
        (reduce_dir / "reduce_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[bisect:reduce] {summary['status']}: {orig_words} -> {reduced_words} SPIR-V words ({reduce_dir})", flush=True)
        return res.returncode

    # 3. Custom interestingness command (or generate a template if none provided).
    interesting = reduce_dir / "interesting.sh"
    if not args.spirv_reduce_cmd:
        val_line = f'"{spirv_val}" --target-env vulkan1.1 "$SPV" >/dev/null 2>&1 || exit 1' if spirv_val else "# spirv-val not found"
        interesting.write_text(
            f"""#!/usr/bin/env bash
set -euo pipefail
SPV="$1"
{val_line}
# TODO: Replace this with your oracle reproducing seq={frontier_seq} (fs={fs_hash}, vs={vs_hash}).
# Return 0 if the reduced SPIR-V STILL reproduces the divergence, non-zero otherwise.
echo "Provide --spirv-reduce-cmd '<cmd>' to run behavioral spirv-reduce." >&2
exit 1
""",
            encoding="utf-8",
        )
        interesting.chmod(interesting.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        msg = (
            f"Prepared {orig_copy} ({orig_words} words) and template {interesting}. "
            f"Pass --spirv-reduce-cmd '<oracle>' (or build panthor_fuzzer) to execute spirv-reduce."
        )
        print(f"[bisect:reduce] {msg}", flush=True)
        summary["status"] = "needs_oracle"
        summary["message"] = msg
        summary["interesting_sh"] = str(interesting)
        (reduce_dir / "reduce_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 0

    oracle_cmd = args.spirv_reduce_cmd.replace("{spv}", "$SPV")
    val_line = f'"{spirv_val}" --target-env vulkan1.1 "$SPV" >/dev/null 2>&1 || exit 1' if spirv_val else ""
    interesting.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
SPV="$1"
{val_line}
{oracle_cmd}
""",
        encoding="utf-8",
    )
    interesting.chmod(interesting.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    reduced_spv = reduce_dir / "reduced.spv"
    tmp_prefix = reduce_dir / "reduce_tmp_"
    cmd = [
        str(spirv_reduce),
        f"--step-limit={args.spirv_reduce_step_limit}",
        f"--temp-file-prefix={tmp_prefix}",
        str(orig_copy),
        "-o",
        str(reduced_spv),
        "--",
        str(interesting),
    ]
    print(f"[bisect:reduce] Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for tf in reduce_dir.glob("reduce_tmp_*.spv"):
        tf.unlink(missing_ok=True)
    if not reduced_spv.is_file() or reduced_spv.stat().st_size == 0:
        shutil.copy2(orig_copy, reduced_spv)

    reduced_words = reduced_spv.stat().st_size // 4
    reduced_asm = reduce_dir / "reduced.spvasm"
    if spirv_dis is not None:
        dis_res = subprocess.run([str(spirv_dis), str(reduced_spv), "-o", str(reduced_asm)], capture_output=True, text=True)
        if dis_res.returncode != 0:
            reduced_asm.write_text(f"; spirv-dis failed: {dis_res.stderr}\n", encoding="utf-8")

    repro_sh = reduce_dir / "repro.sh"
    repro_sh.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
SPV="{reduced_spv}"
{oracle_cmd}
""",
        encoding="utf-8",
    )
    repro_sh.chmod(repro_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    summary.update({
        "status": "ok" if res.returncode == 0 else f"rc({res.returncode})",
        "method": "spirv-reduce",
        "reduced_spv": str(reduced_spv),
        "reduced_words": reduced_words,
        "reduced_spvasm": str(reduced_asm) if reduced_asm.is_file() else None,
        "interesting_sh": str(interesting),
        "repro_sh": str(repro_sh),
        "output": (res.stdout or "")[-2000:],
    })
    (reduce_dir / "reduce_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[bisect:reduce] Shrunk {orig_words} -> {reduced_words} SPIR-V words: {reduced_spv}", flush=True)
    return 0 if res.returncode == 0 else res.returncode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pluggable render-pass bisector for gfxrecon-replay.")
    p.add_argument("trace", help="Path to .gfxr trace file.")
    p.add_argument("--driver", default="ddk_r54p3", help="Driver to replay (default: ddk_r54p3).")
    p.add_argument("--host", default="lvp", help="Host Vulkan ICD (default: lvp).")
    p.add_argument("--backend", default="valhall2spirv", help="Backend (default: valhall2spirv).")
    p.add_argument("--frames", default="1-1", help="Frame range passed to replay.py (default: 1-1).")
    p.add_argument("--out-dir", default="/tmp/bisect_passes", help="Working directory for meta/dumps.")
    p.add_argument("--meta-dir", default=None, help="Existing pass_*_meta.json dir to reuse.")
    p.add_argument("--no-cache", action="store_true", help="Re-run metadata capture even if cached.")
    p.add_argument("--follow-va", default=None, help="Trace producer DAG backwards from this RT guest VA (hex).")
    p.add_argument("--max-depth", type=int, default=32, help="Max DAG depth for --follow-va (default: 32).")
    p.add_argument("--start-seq", type=int, default=None, help="Lower pass seq bound.")
    p.add_argument("--end-seq", type=int, default=None, help="Upper pass seq bound.")
    p.add_argument("--batch-size", type=int, default=16, help="Max passes to dump per replay (default: 16).")
    p.add_argument("--dump-raw", action="store_true", help="Set PANTHOR_DUMP_RAW=1 for float/packed formats.")
    p.add_argument("--eval", dest="eval_spec", default=None, help="builtin:<cond> or file.py:func")
    p.add_argument("--eval-expr", default=None, help="Inline Python expression using rt, meta, seq, ctx, np.")
    p.add_argument("--keep-dumps", action="store_true", help="Do not delete intermediate PPM/RAW files.")
    p.add_argument("--env", action="append", default=[], help="Extra env var KEY=VALUE forwarded to replay.py.")
    p.add_argument("--exec-debug", type=int, default=None, help="Optional PANTHOR_EXEC_DEBUG.")
    p.add_argument("--include-depth-only", action="store_true", help="Include depth-only passes with rt[0] guest_va=0x0 in linear bisect.")
    p.add_argument(
        "--track-all-resources",
        action="store_true",
        help="Opt-in: instrument and track ALL input/output SSBOs, textures, and attachments pass-by-pass, flagging the first divergence.",
    )
    p.add_argument(
        "--ref-dump-dir",
        default=None,
        help="Reference dump directory to compare tracked per-pass resources against (used with --track-all-resources).",
    )
    p.add_argument(
        "--track-max-bytes",
        type=int,
        default=0,
        help="Optional per-resource byte cap when hashing dumped files (0 = full file).",
    )
    p.add_argument(
        "--spirv-reduce",
        action="store_true",
        help="Opt-in: after finding the first diverging pass, run spirv-reduce to shrink the shader to a minimal repro.",
    )
    p.add_argument("--spirv-reduce-spv", default=None, help="Explicit failing .spv path for --spirv-reduce.")
    p.add_argument("--spirv-reduce-vs", default=None, help="Optional paired vertex .spv path for graphics reduction.")
    p.add_argument(
        "--spirv-reduce-cmd",
        default=None,
        help="Custom interestingness shell command for spirv-reduce ({spv} or $SPV expands to candidate path).",
    )
    p.add_argument(
        "--spirv-reduce-step-limit",
        type=int,
        default=2000,
        help="Step limit passed to spirv-reduce (default: 2000).",
    )
    p.add_argument(
        "--spirv-reduce-out-dir",
        default=None,
        help="Output directory for spirv-reduce artifacts (default: <out-dir>/spirv_reduce).",
    )
    p.add_argument("--list-only", action="store_true", help="Only list candidate passes and exit.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    trace = Path(args.trace).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    meta_dir = Path(args.meta_dir).expanduser().resolve() if args.meta_dir else (out_dir / "meta")
    probe_dir = out_dir / "probe"

    # Step 1: ensure metadata exists.
    if args.no_cache or not meta_dir.exists() or not any(meta_dir.glob("pass_*_meta.json")):
        if args.no_cache and meta_dir.exists():
            shutil.rmtree(meta_dir)
        print("[bisect] Step 1: capturing lightweight pass metadata (PANTHOR_DUMP_PASSES_MODE=meta)...", flush=True)
        _run_replay(
            trace=trace,
            driver=args.driver,
            host=args.host,
            backend=args.backend,
            frames=args.frames,
            out_dir=out_dir / "meta_run",
            dump_dir=meta_dir,
            extra_env={"PANTHOR_DUMP_PASSES_MODE": "meta"},
            replay_env_args=args.env,
            exec_debug=args.exec_debug,
        )

    passes = _load_meta_dir(meta_dir)
    if not passes:
        print(f"ERROR: no pass_*_meta.json found in {meta_dir}", file=sys.stderr)
        return 1

    all_seqs = sorted(passes)
    lo_seq = args.start_seq if args.start_seq is not None else all_seqs[0]
    hi_seq = args.end_seq if args.end_seq is not None else all_seqs[-1]
    writers = _build_writer_index(passes)

    target_rt_by_seq: Dict[int, int] = {}
    if args.follow_va:
        root_va = _parse_hex(args.follow_va)
        candidates, target_rt_by_seq = _collect_ancestor_chain(
            passes, writers, root_va, hi_seq, max_depth=args.max_depth
        )
        candidates = [s for s in candidates if lo_seq <= s <= hi_seq]
        chain_desc = ", ".join(f"{s}:rt{target_rt_by_seq.get(s, 0)}" for s in candidates)
        print(f"[bisect] DAG ancestor chain for {hex(root_va)} (seq <= {hi_seq}): {len(candidates)} pass(es): [{chain_desc}]")
    else:
        raw_candidates = [s for s in all_seqs if lo_seq <= s <= hi_seq]
        if args.include_depth_only:
            candidates = raw_candidates
        else:
            candidates = []
            skipped_depth = 0
            for s in raw_candidates:
                rts = passes[s].get("rts", [])
                rt0 = next((r for r in rts if int(r.get("index", 0)) == 0), rts[0] if rts else None)
                if rt0 is not None and _parse_hex(rt0.get("guest_va", 0)) != 0:
                    candidates.append(s)
                else:
                    skipped_depth += 1
            if skipped_depth:
                print(
                    f"[bisect] Filtered out {skipped_depth} depth-only pass(es) with rt[0] va=0x0 "
                    f"(pass --include-depth-only to keep them)"
                )
        print(f"[bisect] Linear pass range [{lo_seq}..{hi_seq}]: {len(candidates)} pass(es)")

    if not candidates:
        print("ERROR: no candidate passes matched filters.", file=sys.stderr)
        return 1

    if args.list_only:
        for s in candidates:
            m = passes[s]
            rt_vas = [rt.get("guest_va") for rt in m.get("rts", [])]
            tex_vas = [t.get("guest_va") for t in m.get("textures", [])]
            print(
                f"  seq={s:4d} {m.get('width')}x{m.get('height')} fs={m.get('fs_hash')} "
                f"rts={rt_vas} tex_count={len(tex_vas)}"
            )
        return 0

    if args.track_all_resources:
        div_seq, _div_rec = _run_track_all_resources(args, trace, out_dir, candidates, passes)
        if div_seq is not None and args.spirv_reduce:
            _run_spirv_reduce(args, trace, out_dir, div_seq, passes.get(div_seq, {}))
        return 0

    eval_fn = _load_evaluator(args.eval_spec, args.eval_expr)
    results: Dict[int, bool] = {}

    def _dump_and_eval(seqs: List[int]) -> Dict[int, bool]:
        if probe_dir.exists() and not args.keep_dumps:
            _cleanup_pass_files(probe_dir, list(results.keys()))
        env: Dict[str, str] = {"PANTHOR_DUMP_PASSES_SEQ": _format_seq_list(seqs)}
        if args.dump_raw:
            env["PANTHOR_DUMP_RAW"] = "1"
        _run_replay(
            trace=trace,
            driver=args.driver,
            host=args.host,
            backend=args.backend,
            frames=args.frames,
            out_dir=out_dir / "probe_run",
            dump_dir=probe_dir,
            extra_env=env,
            replay_env_args=args.env,
            exec_debug=args.exec_debug,
        )
        batch_out: Dict[int, bool] = {}
        for s in seqs:
            meta_p = probe_dir / f"pass_{s:04d}_meta.json"
            m = json.loads(meta_p.read_text()) if meta_p.exists() else passes[s]
            passes[s] = m
            rt_idx = target_rt_by_seq.get(s, 0)
            ctx = PassContext(seq=s, meta=m, dump_dir=probe_dir, target_rt_index=rt_idx)
            try:
                ok = bool(eval_fn(ctx))
            except Exception as exc:
                print(f"[bisect] eval error on seq={s}: {exc}", file=sys.stderr)
                ok = False
            batch_out[s] = ok
            results[s] = ok
            rts = m.get("rts", [])
            rt_info = next((r for r in rts if int(r.get("index", 0)) == rt_idx), rts[0] if rts else {})
            print(
                f"  [eval] seq={s:4d} {'PASS' if ok else 'FAIL'}  "
                f"rt[{rt_idx}]={rt_info.get('guest_va')} {m.get('width')}x{m.get('height')} "
                f"nz={rt_info.get('nonzero_pixels')} fs={m.get('fs_hash')}",
                flush=True,
            )
        return batch_out

    # Step 2: if candidate set fits in one replay, dump all at once.
    # Otherwise, binary search for the first FAIL index in `candidates`.
    frontier: Optional[int] = None
    if len(candidates) <= args.batch_size:
        _dump_and_eval(candidates)
        for s in candidates:
            if not results.get(s, True):
                # In DAG mode, first FAIL whose inputs all PASS (or aren't in chain) is frontier.
                frontier = s
                break
    else:
        lo_idx, hi_idx = 0, len(candidates) - 1
        while lo_idx < hi_idx:
            # Sample up to batch_size evenly-spaced points inside [lo_idx, hi_idx]
            span = hi_idx - lo_idx + 1
            if span <= args.batch_size:
                idxs = list(range(lo_idx, hi_idx + 1))
                batch = [candidates[i] for i in idxs if candidates[i] not in results]
                if batch:
                    _dump_and_eval(batch)
                for i in idxs:
                    if not results[candidates[i]]:
                        frontier = candidates[i]
                        break
                break
            step = max(1, (hi_idx - lo_idx) // max(1, args.batch_size - 1))
            idxs = sorted(set(list(range(lo_idx, hi_idx + 1, step)) + [hi_idx]))[: args.batch_size]
            batch = [candidates[i] for i in idxs if candidates[i] not in results]
            if batch:
                _dump_and_eval(batch)
            first_fail = next((i for i in idxs if not results[candidates[i]]), None)
            if first_fail is None:
                print("[bisect] All sampled candidates PASSED.")
                break
            last_pass = max((i for i in idxs if i < first_fail and results[candidates[i]]), default=lo_idx)
            lo_idx, hi_idx = last_pass, first_fail
            if hi_idx == lo_idx or (hi_idx == lo_idx + 1 and candidates[lo_idx] in results and results[candidates[lo_idx]]):
                frontier = candidates[hi_idx]
                break

    if frontier is None:
        print("\n[bisect] No failing pass found.")
        return 0

    if not args.keep_dumps:
        keep = {frontier}
        # Keep immediate producer inputs if already dumped.
        for t in passes[frontier].get("textures", []):
            tva = _parse_hex(t.get("guest_va", 0))
            prod = _last_writer_before(writers, tva, frontier, inclusive=False)
            if prod is not None:
                keep.add(prod[0])
        _cleanup_pass_files(probe_dir, [s for s in results if s not in keep])

    _print_frontier(frontier, passes, results, trace, args.driver, args.host, args.frames)
    if args.spirv_reduce:
        _run_spirv_reduce(args, trace, out_dir, frontier, passes.get(frontier, {}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
