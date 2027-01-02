#!/usr/bin/env python3
"""Profile SPIR-V bloat for a .gfxr sample replayed via PanVK (libpanthor_emu) + valhall2spirv.

Runs gfxrecon-replay against an available local host ICD (prefers RADV/GPU, falls back to LVP),
dumps all emitted Valhall (.bin) and SPIR-V (.spv) shaders, disassembles both (Valhall ISA via
v2s_cli --disasm when available, SPIR-V via spirv-dis), analyzes opcode / helper-inlining bloat,
and emits a dashboard (summary.md + summary.json) plus a directory of the top-N most bloated
shaders with original binary, Valhall ISA, final SPIR-V binary, and SPIR-V disassembly.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


STAGE_NAMES = {
    0: "compute",
    1: "vertex",
    2: "tess_ctrl",
    3: "fragment",
    4: "blend",
}

RE_VH_FILE = re.compile(r"^vh_s(\d+)_(0x[0-9a-fA-F]+)\.spv$")
RE_OP = re.compile(r"\b(Op[A-Z]\w*)\b")
RE_FN_DEF = re.compile(r"^\s*(%\d+)\s*=\s*OpFunction\s+\S+\s+(\w+)")
RE_FN_CALL = re.compile(r"OpFunctionCall\s+%\S+\s+(%\d+)")
RE_CONST_BITCAST = re.compile(r"OpBitcast\s+%float\s+%uint_")


@dataclass
class ShaderMetrics:
    stage: int
    stage_name: str
    hash_hex: str
    spv_path: Path
    bin_path: Optional[Path]
    bin_bytes: int
    spv_bytes: int
    spv_words: int
    bloat_ratio: float
    dis_lines: int = 0
    op_counts: Dict[str, int] = field(default_factory=dict)
    fn_sizes: Dict[str, Tuple[int, str]] = field(default_factory=dict)
    fn_calls: Dict[str, int] = field(default_factory=dict)
    est_inlined_lines: int = 0
    const_bitcasts: int = 0
    bitcast_pingpong: int = 0
    triage_tags: List[str] = field(default_factory=list)
    lvp_compile_s: Optional[float] = None


def detect_host_icd(requested: str) -> Tuple[str, str]:
    """Return (icd_kind, so_path)."""
    if requested not in ("auto", "radv", "lvp", "gpu"):
        p = Path(requested)
        if not p.is_file():
            raise SystemExit(f"ERROR: requested host ICD not found: {requested}")
        kind = "lvp" if "lvp" in p.name else "gpu"
        return kind, str(p)

    radv_candidates = [
        "/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so",
        "/usr/lib64/libvulkan_radeon.so",
    ]
    lvp_candidates = [
        "/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so",
        "/usr/lib64/libvulkan_lvp.so",
    ]
    has_dri = any(Path(d).exists() for d in glob.glob("/dev/dri/renderD*"))

    if requested in ("auto", "radv", "gpu"):
        for c in radv_candidates:
            if Path(c).is_file() and (requested != "auto" or has_dri):
                return "radv", c
        if requested in ("radv", "gpu"):
            raise SystemExit("ERROR: RADV ICD requested but libvulkan_radeon.so not found")

    for c in lvp_candidates:
        if Path(c).is_file():
            return "lvp", c

    raise SystemExit("ERROR: no supported host Vulkan ICD (libvulkan_radeon.so or libvulkan_lvp.so) found")


def find_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def find_default_tool(repo: Path, rel_paths: List[str], which_name: Optional[str] = None) -> Optional[Path]:
    for rel in rel_paths:
        p = repo / rel
        if p.is_file():
            return p
    if which_name:
        w = shutil.which(which_name)
        if w:
            return Path(w)
    return None


def analyze_spv(spv_path: Path, bin_path: Optional[Path]) -> Tuple[ShaderMetrics, str]:
    m = RE_VH_FILE.match(spv_path.name)
    stage = int(m.group(1)) if m else -1
    hash_hex = m.group(2) if m else spv_path.stem
    stage_name = STAGE_NAMES.get(stage, f"s{stage}")

    spv_bytes = spv_path.stat().st_size
    bin_bytes = bin_path.stat().st_size if (bin_path and bin_path.is_file()) else 0
    bloat_ratio = (spv_bytes / bin_bytes) if bin_bytes > 0 else 0.0

    sm = ShaderMetrics(
        stage=stage,
        stage_name=stage_name,
        hash_hex=hash_hex,
        spv_path=spv_path,
        bin_path=bin_path if (bin_path and bin_path.is_file()) else None,
        bin_bytes=bin_bytes,
        spv_bytes=spv_bytes,
        spv_words=spv_bytes // 4,
        bloat_ratio=bloat_ratio,
    )

    if not shutil.which("spirv-dis"):
        return sm, ""

    try:
        spvasm = subprocess.check_output(
            ["spirv-dis", str(spv_path)],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
    except Exception:
        return sm, ""

    lines = spvasm.splitlines()
    sm.dis_lines = len(lines)
    ops: collections.Counter[str] = collections.Counter()
    fn_sizes: Dict[str, Tuple[int, str]] = {}
    fn_calls: collections.Counter[str] = collections.Counter()
    cur_fn: Optional[str] = None
    cur_ctrl = ""
    cur_start = 0
    const_bc = 0
    pingpong = 0
    prev_bc_dst: Optional[str] = None
    prev_bc_src: Optional[str] = None

    for idx, line in enumerate(lines):
        om = RE_OP.search(line)
        if om:
            ops[om.group(1)] += 1
        if RE_CONST_BITCAST.search(line):
            const_bc += 1
        # Detect immediate OpBitcast round-trip: %a = OpBitcast %t1 %x; %b = OpBitcast %t2 %a
        if " = OpBitcast " in line:
            parts = line.split()
            if len(parts) >= 5:
                dst, src = parts[0], parts[4]
                if prev_bc_dst is not None and src == prev_bc_dst:
                    pingpong += 1
                prev_bc_dst, prev_bc_src = dst, src
        else:
            prev_bc_dst = None
            prev_bc_src = None

        fm = RE_FN_DEF.match(line)
        if fm:
            cur_fn = fm.group(1)
            cur_ctrl = fm.group(2)
            cur_start = idx
        elif "OpFunctionEnd" in line and cur_fn:
            fn_sizes[cur_fn] = (idx - cur_start + 1, cur_ctrl)
            cur_fn = None

        cm = RE_FN_CALL.search(line)
        if cm:
            fn_calls[cm.group(1)] += 1

    sm.op_counts = dict(ops)
    sm.fn_sizes = fn_sizes
    sm.fn_calls = dict(fn_calls)
    sm.const_bitcasts = const_bc
    sm.bitcast_pingpong = pingpong

    # Estimate post-inlining line count (Mesa NIR ignores DontInline).
    est = 0
    for fn, cnt in fn_calls.items():
        sz = fn_sizes.get(fn, (0, ""))[0]
        est += sz * cnt
    sm.est_inlined_lines = est

    # Initial automated triage tags.
    tags: List[str] = []
    n_bc = ops.get("OpBitcast", 0)
    n_lbl = ops.get("OpLabel", 0)
    n_phi = ops.get("OpPhi", 0)
    n_sel = ops.get("OpSelectionMerge", 0)
    n_loop = ops.get("OpLoopMerge", 0)
    n_psb = ops.get("OpConvertUToPtr", 0)
    n_atom = ops.get("OpAtomicIAdd", 0)
    max_calls = max(fn_calls.values(), default=0)

    if max_calls >= 16:
        tags.append(f"helper-inline-explosion({max_calls}x)")
    if n_loop > 0 and max_calls >= 16:
        tags.append(f"loop-in-helper({n_loop}loops)")
    if n_lbl >= 100 or n_phi >= 80 or n_sel >= 40:
        tags.append(f"cfg-bloat(lbl={n_lbl},phi={n_phi},sel={n_sel})")
    if n_psb >= 40:
        tags.append(f"psb-load-storm({n_psb})")
    if n_atom > 0 and max_calls >= 16:
        tags.append(f"atomic-in-helper({n_atom})")
    if sm.dis_lines > 0 and (n_bc / sm.dis_lines) >= 0.25:
        tags.append(f"bitcast-heavy({100.0 * n_bc / sm.dis_lines:.0f}%)")
    if pingpong >= 20:
        tags.append(f"bitcast-pingpong({pingpong})")
    if const_bc >= 20:
        tags.append(f"const-bitcast({const_bc})")
    if not tags and bloat_ratio >= 20.0:
        tags.append("general-bloat")
    sm.triage_tags = tags

    return sm, spvasm


def disassemble_valhall(bin_path: Path, v2s_cli: Optional[Path]) -> str:
    if v2s_cli and v2s_cli.is_file():
        try:
            out = subprocess.check_output(
                [str(v2s_cli), "--disasm", "--in", str(bin_path)],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            if out.strip():
                return out
        except Exception:
            pass
    # Fallback: raw 64-bit Valhall words.
    data = bin_path.read_bytes()
    lines = [f"# Raw Valhall words ({len(data)} bytes); v2s_cli --disasm unavailable"]
    for off in range(0, len(data) - (len(data) % 8), 8):
        w = struct.unpack_from("<Q", data, off)[0]
        lines.append(f"0x{off:04x}: {w:016x}")
    return "\n".join(lines) + "\n"


def maybe_bench_lvp(top: List[ShaderMetrics], lvp_icd_json: Optional[Path], out_dir: Path) -> None:
    if not lvp_icd_json or not lvp_icd_json.is_file():
        return
    # Optional quick standalone compile timing via spirv-opt / vk pipeline bench if present.
    # Keep zero external dependencies: only run if a helper binary exists in build/.
    bench_bin = find_repo_root() / "build" / "tools" / "bench_spv_lvp"
    if not bench_bin.is_file():
        return
    env = os.environ.copy()
    env["VK_ICD_FILENAMES"] = str(lvp_icd_json)
    for sm in top:
        t0 = time.monotonic()
        try:
            rc = subprocess.run(
                [str(bench_bin), str(sm.spv_path)],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            ).returncode
            if rc == 0:
                sm.lvp_compile_s = time.monotonic() - t0
        except Exception:
            pass


def write_shader_triage(sm: ShaderMetrics, dst: Path) -> None:
    lines = [
        f"# Shader `{sm.stage_name}` `{sm.hash_hex}`",
        "",
        f"- **Valhall `.bin` size:** `{sm.bin_bytes}` B",
        f"- **SPIR-V `.spv` size:** `{sm.spv_bytes}` B (`{sm.spv_words}` words)",
        f"- **Bloat ratio:** **`{sm.bloat_ratio:.1f}×`**",
        f"- **Disassembly lines:** `{sm.dis_lines}`",
        f"- **Estimated post-inlining lines:** `{sm.est_inlined_lines}`",
        f"- **Bitcast ping-pong pairs:** `{sm.bitcast_pingpong}`",
        f"- **Constant `OpBitcast %float %uint_*`:** `{sm.const_bitcasts}`",
        f"- **Triage tags:** {', '.join(f'`{t}`' for t in sm.triage_tags) or 'none'}",
        "",
        "## Helper Call Multiplication (Mesa NIR flattens all calls)",
        "",
        "| Function | Control | Def lines | Calls | Est. inlined lines |",
        "|---|---|---:|---:|---:|",
    ]
    for fn, cnt in sorted(sm.fn_calls.items(), key=lambda kv: kv[1] * sm.fn_sizes.get(kv[0], (0, ""))[0], reverse=True):
        sz, ctrl = sm.fn_sizes.get(fn, (0, "?"))
        lines.append(f"| `{fn}` | `{ctrl}` | {sz} | {cnt}× | {cnt * sz} |")
    lines.extend([
        "",
        "## Top 20 SPIR-V Opcodes",
        "",
        "| Opcode | Count | % of dis lines |",
        "|---|---:|---:|",
    ])
    denom = max(sm.dis_lines, 1)
    for op, cnt in sorted(sm.op_counts.items(), key=lambda kv: kv[1], reverse=True)[:20]:
        lines.append(f"| `{op}` | {cnt} | {100.0 * cnt / denom:.1f}% |")
    (dst / "triage.md").write_text("\n".join(lines) + "\n")


def write_dashboard(
    out_dir: Path,
    sample_label: str,
    host_icd_kind: str,
    host_icd_so: str,
    replay_rc: Optional[int],
    replay_elapsed_s: Optional[float],
    all_metrics: List[ShaderMetrics],
    top_metrics: List[ShaderMetrics],
) -> None:
    total_spv = sum(m.spv_bytes for m in all_metrics)
    total_bin = sum(m.bin_bytes for m in all_metrics)
    avg_ratio = (total_spv / total_bin) if total_bin > 0 else 0.0

    global_ops: collections.Counter[str] = collections.Counter()
    total_dis = 0
    tag_counts: collections.Counter[str] = collections.Counter()
    for m in all_metrics:
        global_ops.update(m.op_counts)
        total_dis += m.dis_lines
        for t in m.triage_tags:
            tag_counts[t.split("(")[0]] += 1

    md = [
        f"# SPIR-V Bloat Profile — `{sample_label}`",
        "",
        f"- **Host ICD:** `{host_icd_kind}` (`{host_icd_so}`)",
        f"- **Replay exit code:** `{replay_rc}`" if replay_rc is not None else "- **Replay:** skipped (`--dump-dir` supplied)",
        f"- **Replay elapsed:** `{replay_elapsed_s:.2f}s`" if replay_elapsed_s is not None else "- **Replay elapsed:** N/A",
        f"- **Dumped shaders:** `{len(all_metrics)}`",
        f"- **Total Valhall `.bin`:** `{total_bin / 1024.0:.1f} KB`",
        f"- **Total SPIR-V `.spv`:** `{total_spv / (1024.0 * 1024.0):.2f} MB`",
        f"- **Average bloat ratio:** **`{avg_ratio:.1f}×`**",
        "",
        "## Triage Tag Summary (all shaders)",
        "",
        "| Tag | Shaders hit |",
        "|---|---:|",
    ]
    for tag, cnt in tag_counts.most_common():
        md.append(f"| `{tag}` | {cnt} |")

    md.extend([
        "",
        f"## Top {len(top_metrics)} Most Bloated Shaders",
        "",
        "| # | Stage | Hash | `.bin` | `.spv` | Bloat | Dis lines | Est. inlined | `OpLabel` | `OpPhi` | `OpBitcast` | `OpConvertUToPtr` | Triage |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for idx, m in enumerate(top_metrics, 1):
        md.append(
            f"| {idx} | `{m.stage_name}` | `{m.hash_hex}` | {m.bin_bytes} B | {m.spv_bytes / 1024.0:.1f} KB "
            f"| **{m.bloat_ratio:.1f}×** | {m.dis_lines} | {m.est_inlined_lines} "
            f"| {m.op_counts.get('OpLabel', 0)} | {m.op_counts.get('OpPhi', 0)} "
            f"| {m.op_counts.get('OpBitcast', 0)} | {m.op_counts.get('OpConvertUToPtr', 0)} "
            f"| {', '.join(f'`{t}`' for t in m.triage_tags)} |"
        )

    md.extend([
        "",
        "## Global Top 20 SPIR-V Opcodes (across all dumped shaders)",
        "",
        "| Opcode | Count | % of dis lines |",
        "|---|---:|---:|",
    ])
    denom = max(total_dis, 1)
    for op, cnt in global_ops.most_common(20):
        md.append(f"| `{op}` | {cnt} | {100.0 * cnt / denom:.1f}% |")

    (out_dir / "summary.md").write_text("\n".join(md) + "\n")

    summary_json = {
        "sample": sample_label,
        "host_icd_kind": host_icd_kind,
        "host_icd_so": host_icd_so,
        "replay_rc": replay_rc,
        "replay_elapsed_s": replay_elapsed_s,
        "shader_count": len(all_metrics),
        "total_bin_bytes": total_bin,
        "total_spv_bytes": total_spv,
        "avg_bloat_ratio": avg_ratio,
        "tag_counts": dict(tag_counts),
        "global_top_opcodes": global_ops.most_common(30),
        "top_shaders": [
            {
                "stage": m.stage_name,
                "hash": m.hash_hex,
                "bin_bytes": m.bin_bytes,
                "spv_bytes": m.spv_bytes,
                "spv_words": m.spv_words,
                "bloat_ratio": m.bloat_ratio,
                "dis_lines": m.dis_lines,
                "est_inlined_lines": m.est_inlined_lines,
                "const_bitcasts": m.const_bitcasts,
                "bitcast_pingpong": m.bitcast_pingpong,
                "triage_tags": m.triage_tags,
                "top_opcodes": sorted(m.op_counts.items(), key=lambda kv: kv[1], reverse=True)[:15],
            }
            for m in top_metrics
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_json, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gfxr", nargs="?", help="Path to .gfxr sample (omit if using --dump-dir)")
    ap.add_argument("--dump-dir", help="Analyze an existing VALHALL2SPIRV_DUMP_DIR without replaying")
    ap.add_argument("--out-dir", required=True, help="Output directory for dashboard and top shader bundle")
    ap.add_argument("--sample-name", default="", help="Display label for the sample")
    ap.add_argument("--icd", default="auto", help="Host ICD: auto|radv|lvp|gpu|/path/to/icd.so")
    ap.add_argument("--frames", default="1-4", help="Frame range to replay (default: 1-4)")
    ap.add_argument("--timeout", type=int, default=300, help="Replay timeout in seconds (default: 300)")
    ap.add_argument("--top-n", type=int, default=20, help="Number of top bloated shaders to bundle (default: 20)")
    ap.add_argument("--sort-by", choices=["ratio", "spv", "inlined"], default="ratio",
                    help="Ranking metric for top-N selection (default: ratio)")
    ap.add_argument("--gfxrecon-replay", default="", help="Path to gfxrecon-replay binary")
    ap.add_argument("--libpanthor-emu", default="", help="Path to libpanthor_emu.so")
    ap.add_argument("--panfrost-icd-json", default="", help="Path to panfrost_devenv_icd.x86_64.json")
    ap.add_argument("--v2s-cli", default="", help="Path to v2s_cli binary (for --disasm)")
    ap.add_argument("--no-cleanup-dump", action="store_true", help="Keep full raw dump directory")
    args = ap.parse_args()

    repo = find_repo_root()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_label = args.sample_name or (Path(args.gfxr).stem if args.gfxr else Path(args.dump_dir or "unknown").name)
    v2s_cli = Path(args.v2s_cli) if args.v2s_cli else find_default_tool(
        repo, ["build/valhall2spirv/v2s_cli"], "v2s_cli"
    )

    replay_rc: Optional[int] = None
    replay_elapsed_s: Optional[float] = None
    host_icd_kind = "existing-dump"
    host_icd_so = ""
    tmp_dump: Optional[tempfile.TemporaryDirectory] = None

    if args.dump_dir:
        dump_dir = Path(args.dump_dir).resolve()
        if not dump_dir.is_dir():
            raise SystemExit(f"ERROR: --dump-dir does not exist: {dump_dir}")
    else:
        if not args.gfxr:
            raise SystemExit("ERROR: specify a .gfxr path or --dump-dir")
        gfxr_path = Path(args.gfxr).resolve()
        if not gfxr_path.is_file():
            raise SystemExit(f"ERROR: .gfxr file not found: {gfxr_path}")

        host_icd_kind, host_icd_so = detect_host_icd(args.icd)
        gfxrecon_replay = Path(args.gfxrecon_replay) if args.gfxrecon_replay else find_default_tool(
            repo, ["third_party/prebuilts/gfxreconstruct/bin/gfxrecon-replay"], "gfxrecon-replay"
        )
        libpanthor_emu = Path(args.libpanthor_emu) if args.libpanthor_emu else find_default_tool(
            repo, ["build/libpanthor_emu.so"]
        )
        panfrost_icd_json = Path(args.panfrost_icd_json) if args.panfrost_icd_json else find_default_tool(
            repo, ["third_party/prebuilts/vulkan_panfrost/headed/panfrost_devenv_icd.x86_64.json"]
        )
        if not gfxrecon_replay or not libpanthor_emu or not panfrost_icd_json:
            raise SystemExit(
                f"ERROR: missing runtime artifact(s): replay={gfxrecon_replay} emu={libpanthor_emu} icd={panfrost_icd_json}"
            )

        if args.no_cleanup_dump:
            dump_dir = out_dir / "raw_shaders"
            dump_dir.mkdir(parents=True, exist_ok=True)
        else:
            tmp_dump = tempfile.TemporaryDirectory(prefix="spv_bloat_")
            dump_dir = Path(tmp_dump.name)

        shot_dir = out_dir / "screenshots"
        shot_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env.update({
            "PAN_I_WANT_A_BROKEN_VULKAN_DRIVER": "1",
            "PANTHOR_EMU_FW_DIR": str(repo / "firmware"),
            "VK_ICD_FILENAMES": str(panfrost_icd_json),
            "LD_PRELOAD": str(libpanthor_emu),
            "VULKEND_HOST_ICD": host_icd_so,
            "PANTHOR_EXEC_BACKEND": "valhall2spirv",
            "PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK": "0",
            "PANTHOR_VULKEND_LOCKSTEP": "0",
            "VALHALL2SPIRV_DUMP_DIR": str(dump_dir),
        })

        cmd = [
            "timeout", "-s", "INT", str(args.timeout),
            str(gfxrecon_replay),
            "-m", "rebind", "--sync", "--remove-unsupported",
            "--swapchain", "offscreen",
            "--screenshots", args.frames,
            "--screenshot-dir", str(shot_dir),
            "--screenshot-format", "png",
            "--screenshot-prefix", re.sub(r"[^a-zA-Z0-9_.-]+", "_", sample_label),
            str(gfxr_path),
        ]
        log_path = out_dir / "replay.log"
        t0 = time.monotonic()
        with log_path.open("w") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        replay_rc = proc.returncode
        replay_elapsed_s = time.monotonic() - t0
        print(f"[spirv_bloat_profile] replay rc={replay_rc} elapsed={replay_elapsed_s:.2f}s icd={host_icd_kind}")

    spv_files = sorted(dump_dir.glob("vh_s*.spv"))
    if not spv_files:
        print("[spirv_bloat_profile] WARNING: no vh_s*.spv files dumped", file=sys.stderr)

    all_metrics: List[ShaderMetrics] = []
    spvasm_cache: Dict[str, str] = {}
    for spv in spv_files:
        bp = spv.with_suffix(".bin")
        sm, spvasm = analyze_spv(spv, bp if bp.is_file() else None)
        all_metrics.append(sm)
        spvasm_cache[spv.name] = spvasm

    if args.sort_by == "ratio":
        ranked = sorted(all_metrics, key=lambda m: (m.bloat_ratio, m.spv_bytes), reverse=True)
    elif args.sort_by == "inlined":
        ranked = sorted(all_metrics, key=lambda m: (m.est_inlined_lines, m.spv_bytes), reverse=True)
    else:
        ranked = sorted(all_metrics, key=lambda m: m.spv_bytes, reverse=True)

    top_metrics = ranked[: args.top_n]
    top_dir = out_dir / "top_shaders"
    if top_dir.exists():
        shutil.rmtree(top_dir)
    top_dir.mkdir(parents=True, exist_ok=True)

    for rank, sm in enumerate(top_metrics, 1):
        sub = top_dir / f"{rank:02d}_{sm.stage_name}_{sm.hash_hex}_{sm.bloat_ratio:.1f}x"
        sub.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sm.spv_path, sub / "shader.spv")
        opts_path = sm.spv_path.with_suffix(".lift_opts.json")
        if opts_path.is_file():
            shutil.copy2(opts_path, sub / "lift_opts.json")
        if sm.bin_path and sm.bin_path.is_file():
            shutil.copy2(sm.bin_path, sub / "shader.bin")
            (sub / "shader.vh.isa").write_text(disassemble_valhall(sm.bin_path, v2s_cli))
        spvasm = spvasm_cache.get(sm.spv_path.name, "")
        if spvasm:
            (sub / "shader.spvasm").write_text(spvasm)
        write_shader_triage(sm, sub)

    write_dashboard(
        out_dir=out_dir,
        sample_label=sample_label,
        host_icd_kind=host_icd_kind,
        host_icd_so=host_icd_so,
        replay_rc=replay_rc,
        replay_elapsed_s=replay_elapsed_s,
        all_metrics=all_metrics,
        top_metrics=top_metrics,
    )

    if tmp_dump is not None:
        tmp_dump.cleanup()

    print(f"[spirv_bloat_profile] wrote dashboard: {out_dir / 'summary.md'} ({len(all_metrics)} shaders, top {len(top_metrics)} bundled)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
