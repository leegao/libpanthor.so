#!/usr/bin/env python3
"""
Valhall NVHC v2 Corpus Coverage Report Generator (Milestone F2.3 / v81).

Parses an NVHC v2 corpus file directly, computes per-spec hit counts across all
639 Valhall v9-v14 specs plus a (spec_id, dw) 0-hit gap matrix, breaks down
entries by compiler/stage/arch, and emits JSON, Markdown, and optional static
HTML heatmap reports.
"""

import argparse
import html
import json
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

STAGE_NAMES = {
    0: "compute",
    1: "vertex",
    2: "varying",
    3: "fragment",
    4: "pilot",
    5: "blend",
}

COMPILER_NAMES = {
    0: "unknown",
    1: "panvk",
    2: "ddk_r54p3",
    3: "synth",
    4: "hardware",
}


def load_spec_names(fuzzer_bin: Path) -> dict:
    res = subprocess.run([str(fuzzer_bin), "--mode=dump-spec-names"],
                         capture_output=True, text=True, check=True)
    names = {}
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            names[int(parts[0])] = parts[1]
    return names


def parse_nvh2(path: Path):
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"NVH2":
        raise ValueError(f"Not a valid NVH2 file: {path}")
    version, count, index_offset = struct.unpack_from("<IIQ", data, 4)
    if version != 2:
        raise ValueError(f"Unsupported NVH2 version {version}")

    offsets = [struct.unpack_from("<Q", data, index_offset + i * 40 + 32)[0] for i in range(count)]
    entries = []
    for off in offsets:
        sha = data[off:off + 32].hex()
        arch, stage, comp, flags = struct.unpack_from("<BBBB", data, off + 32)
        bitmap = data[off + 36:off + 116]
        name_len, vh_len, sec_len, spv_len = struct.unpack_from("<IIII", data, off + 116)
        name_start = off + 132
        name = data[name_start:name_start + name_len].decode("utf-8", errors="replace")
        vh_start = name_start + name_len
        vh_bytes = data[vh_start:vh_start + vh_len]
        entries.append({
            "sha256": sha,
            "gpu_arch": arch,
            "stage": STAGE_NAMES.get(stage, f"stage_{stage}"),
            "compiler": COMPILER_NAMES.get(comp, f"comp_{comp}"),
            "has_snapshot": bool(flags & 1),
            "name": name,
            "valhall_bytes": vh_len,
            "valhall_raw": vh_bytes,
            "bitmap": bitmap,
        })
    return entries


def load_exact_spec_dw(fuzzer_bin: Path, corpus_path: Path) -> tuple[dict[int, set[int]], dict[int, list[int]], dict[int, int]]:
    """Queries panthor_fuzzer --mode=dump-spec-dw for exact per-instruction (spec_id, dw) counts."""
    spec_dws: dict[int, set[int]] = {}
    spec_dw_counts: dict[int, list[int]] = {}
    spec_dw_width: dict[int, int] = {}
    if not fuzzer_bin.is_file():
        return spec_dws, spec_dw_counts, spec_dw_width
    r = subprocess.run(
        [str(fuzzer_bin), "--mode=dump-spec-dw", f"--corpus={corpus_path}"],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        return spec_dws, spec_dw_counts, spec_dw_width
    for line in r.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 6 and parts[0].isdigit():
            sid = int(parts[0])
            dw_w = int(parts[1])
            cnts = [int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])]
            spec_dw_width[sid] = dw_w
            spec_dw_counts[sid] = cnts
            spec_dws[sid] = {d for d, c in enumerate(cnts) if c > 0}
    return spec_dws, spec_dw_counts, spec_dw_width


def extract_dw_presence(entries: list, fuzzer_bin: Path | None = None, corpus_path: Path | None = None) -> tuple[dict[int, set[int]], dict[int, int]]:
    """Extracts observed per-instruction dest_width values and per-spec dw bit-widths.

    Prefers exact nterp_decode + kNterpOpMeta[spec_id].dest_width_pos via
    panthor_fuzzer --mode=dump-spec-dw; falls back to bitmap scan only if the
    fuzzer binary is unavailable.
    """
    if fuzzer_bin is not None and corpus_path is not None:
        exact_dws, _, spec_dw_width = load_exact_spec_dw(fuzzer_bin, corpus_path)
        if exact_dws or spec_dw_width:
            return exact_dws, spec_dw_width
    spec_dws: dict[int, set[int]] = {}
    for e in entries:
        raw = e["valhall_raw"]
        dws_in_shader = set()
        for off in range(0, len(raw) - 7, 8):
            w = struct.unpack_from("<Q", raw, off)[0]
            dws_in_shader.add((w >> 46) & 0x3)
        bm = e["bitmap"]
        for spec_id in range(639):
            if (bm[spec_id >> 3] >> (spec_id & 7)) & 1:
                spec_dws.setdefault(spec_id, set()).update(dws_in_shader)
    return spec_dws, {}


def render_html_heatmap(report: dict, spec_hits: Counter, spec_names: dict, spec_dws: dict) -> str:
    max_hits = max(spec_hits.values(), default=1)
    cells = []
    for sid in range(639):
        hits = spec_hits[sid]
        name = html.escape(spec_names.get(sid, f"spec_{sid}"))
        dws = sorted(spec_dws.get(sid, set()))
        dw_str = ",".join(str(d) for d in dws) if dws else "none"
        if hits == 0:
            bg = "#f8d7da"
            fg = "#721c24"
        else:
            ratio = min(1.0, hits / max(1.0, float(max_hits) ** 0.35))
            green = int(235 - 110 * ratio)
            bg = f"rgb({int(220 - 150 * ratio)}, {green}, {int(220 - 150 * ratio)})"
            fg = "#111"
        cells.append(
            f'<div class="cell" style="background:{bg};color:{fg}" '
            f'title="spec {sid}: {name} | hits={hits} | dw=[{dw_str}]">'
            f'<span class="id">{sid}</span><span class="cnt">{hits}</span></div>'
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Valhall 639-Spec Coverage Heatmap</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; color: #1f2937; }}
h1 {{ margin-bottom: 4px; }}
.meta {{ color: #4b5563; margin-bottom: 16px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(56px, 1fr)); gap: 4px; }}
.cell {{ padding: 4px; border-radius: 4px; font-size: 11px; text-align: center; border: 1px solid #d1d5db; }}
.cell .id {{ display: block; font-weight: 600; }}
.cell .cnt {{ display: block; font-size: 10px; opacity: 0.85; }}
</style>
</head>
<body>
<h1>Valhall 639-Spec Coverage Heatmap ({html.escape(Path(report['corpus']).name)})</h1>
<div class="meta">
  Shaders: <b>{report['total_shaders']}</b> |
  Covered specs: <b>{report['covered_specs']} / 639 ({report['coverage_pct']}%)</b> |
  Zero-hit reachable (spec, dw) pairs: <b>{report['zero_hit_spec_dw_count']} / {report['total_reachable_spec_dw']}</b>
</div>
<div class="grid">
{"".join(cells)}
</div>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Valhall 639-spec coverage report for NVHC v2 corpus")
    parser.add_argument("--corpus", required=True, help="Input NVHC v2 file")
    parser.add_argument("--fuzzer", default="build/tools/fuzzer/panthor_fuzzer",
                        help="Path to panthor_fuzzer binary (for spec names)")
    parser.add_argument("--json-out", default="", help="Optional JSON report path")
    parser.add_argument("--md-out", default="", help="Optional Markdown report path")
    parser.add_argument("--html-out", default="", help="Optional static HTML 639-spec heatmap path")
    args = parser.parse_args()

    fuzzer_bin = Path(args.fuzzer)
    corpus_path = Path(args.corpus)
    spec_names = load_spec_names(fuzzer_bin)
    entries = parse_nvh2(corpus_path)

    spec_hits = Counter()
    by_compiler = Counter()
    by_stage = Counter()
    by_arch = Counter()

    for e in entries:
        by_compiler[e["compiler"]] += 1
        by_stage[e["stage"]] += 1
        by_arch[f"v{e['gpu_arch']}"] += 1
        bm = e["bitmap"]
        for spec_id in range(639):
            if (bm[spec_id >> 3] >> (spec_id & 7)) & 1:
                spec_hits[spec_id] += 1

    spec_dws, spec_dw_width = extract_dw_presence(entries, fuzzer_bin=fuzzer_bin, corpus_path=corpus_path)
    zero_hit_spec_dw = []
    total_reachable_spec_dw = 0
    for sid in range(639):
        dw_w = spec_dw_width.get(sid, 2 if not spec_dw_width else 0)
        n_dw = 1 << dw_w
        total_reachable_spec_dw += n_dw
        seen_dw = spec_dws.get(sid, set())
        missing_dws = [d for d in range(n_dw) if d not in seen_dw]
        if missing_dws:
            zero_hit_spec_dw.append({
                "id": sid,
                "name": spec_names.get(sid, f"spec_{sid}"),
                "dw_width": dw_w,
                "missing_dw": missing_dws,
            })
    zero_hit_pair_count = sum(len(x["missing_dw"]) for x in zero_hit_spec_dw)

    covered = len(spec_hits)
    missing = [
        {"id": sid, "name": spec_names.get(sid, f"spec_{sid}")}
        for sid in range(639)
        if spec_hits[sid] == 0
    ]
    top_specs = [
        {"id": sid, "name": spec_names.get(sid, f"spec_{sid}"), "shaders": cnt}
        for sid, cnt in spec_hits.most_common(20)
    ]

    report = {
        "corpus": str(args.corpus),
        "total_shaders": len(entries),
        "covered_specs": covered,
        "total_specs": 639,
        "coverage_pct": round(100.0 * covered / 639.0, 2),
        "zero_hit_spec_dw_count": zero_hit_pair_count,
        "total_reachable_spec_dw": total_reachable_spec_dw,
        "zero_hit_spec_dw_sample": zero_hit_spec_dw[:50],
        "by_compiler": dict(by_compiler),
        "by_stage": dict(by_stage),
        "by_arch": dict(by_arch),
        "top_specs": top_specs,
        "missing_specs": missing,
    }

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")

    md_lines = [
        f"# Valhall Corpus Coverage Report (`{Path(args.corpus).name}`)",
        "",
        f"- **Total deduplicated shaders:** {len(entries)}",
        f"- **Valhall spec coverage:** **{covered} / 639 ({report['coverage_pct']}%)**",
        f"- **Zero-hit reachable `(spec_id, dw)` pairs:** {zero_hit_pair_count} / {total_reachable_spec_dw}",
        f"- **By compiler:** {dict(by_compiler)}",
        f"- **By stage:** {dict(by_stage)}",
        f"- **By arch:** {dict(by_arch)}",
        "",
        "## Top 15 Specs by Shader Hit Count",
        "",
        "| Spec ID | Opcode | Shaders |",
        "| ---: | :--- | ---: |",
    ]
    for item in top_specs[:15]:
        md_lines.append(f"| {item['id']} | `{item['name']}` | {item['shaders']} |")
    if missing:
        md_lines.extend(["", f"## Missing Specs ({len(missing)})", ""])
        for m in missing[:30]:
            md_lines.append(f"- `{m['id']}`: `{m['name']}`")
    if zero_hit_spec_dw:
        md_lines.extend(["", f"## Sample `(spec_id, dw)` Gaps ({len(zero_hit_spec_dw)} specs with uncovered dw)", ""])
        for g in zero_hit_spec_dw[:20]:
            md_lines.append(f"- `{g['id']}` (`{g['name']}`): missing `dw={g['missing_dw']}`")

    md_text = "\n".join(md_lines) + "\n"
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(md_text)

    if args.html_out:
        Path(args.html_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.html_out).write_text(
            render_html_heatmap(report, spec_hits, spec_names, spec_dws),
            encoding="utf-8",
        )

    print(f"Coverage: {covered}/639 ({report['coverage_pct']}%) across {len(entries)} shaders, "
          f"zero_hit_spec_dw={zero_hit_pair_count}/{total_reachable_spec_dw} "
          f"(compilers={dict(by_compiler)}, stages={dict(by_stage)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
