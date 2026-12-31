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
import importlib.util
import json
import operator
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
REPLAY_PY = REPO_ROOT / "tools" / "gfxrecord" / "replay.py"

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
