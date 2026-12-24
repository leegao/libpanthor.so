#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

APP_EXE="${AIO_EXE:-$HOME/Downloads/AIO-Graphics-Test-64bit-2.4.0.exe}"
BENCH_SEC=5
TRACE_SEC=2
DO_BUILD=0
SKIP_RAW=0
SKIP_TRACE=0
DO_PERF=0
DO_SHADERSTATS=0
GPU_PASS_TIMING=0
DIAG_WW=0
WSI_HOST_PRESENT=0
OUT_ZIP=""
RADV_ICD="${RADV_ICD:-/usr/share/vulkan/icd.d/radeon_icd.json}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Collects fresh Release panvk + libpanthor_emu profiles (VULKEND_PROFILE=2 without
tracing, plus separate VULKEND_TRACE_JSON traces & analyzer reports) and raw host
RADV baselines for AIO-Graphics-Test (--cube vk and --cube dx11), then packs them
into profile_bundle_YYYYMMDD_HHMM.zip.

Options:
  --exe <path>         Path to AIO-Graphics-Test-64bit-2.4.0.exe (default: $APP_EXE)
  --bench-sec <sec>    Duration for FPS/profile runs (default: $BENCH_SEC)
  --trace-sec <sec>    Duration for JSON trace runs (default: $TRACE_SEC)
  --build              Rebuild panthor_emu target before profiling
  --skip-raw           Skip raw host RADV baseline runs
  --skip-trace         Skip VULKEND_TRACE_JSON runs
  --perf               Capture Linux perf record -g top symbols (no VULKEND_TRACE_JSON)
  --shaderstats        Capture MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats summary
  --gpu-pass-timing    Enable VULKEND_GPU_PASS_TIMING=1 on profile runs
  --diag-ww            Enable VULKEND_DIAG_G2G_WW=1 on profile runs
  --wsi-host-present   Enable VULKEND_WSI_HOST_PRESENT=1 (Path B zero-copy WSI present)
  --out <path.zip>     Override output zip path
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --exe)       APP_EXE="$2"; shift 2 ;;
        --bench-sec) BENCH_SEC="$2"; shift 2 ;;
        --trace-sec) TRACE_SEC="$2"; shift 2 ;;
        --build)     DO_BUILD=1; shift ;;
        --skip-raw)  SKIP_RAW=1; shift ;;
        --skip-trace) SKIP_TRACE=1; shift ;;
        --perf)      DO_PERF=1; shift ;;
        --shaderstats) DO_SHADERSTATS=1; shift ;;
        --gpu-pass-timing) GPU_PASS_TIMING=1; shift ;;
        --diag-ww)   DIAG_WW=1; shift ;;
        --wsi-host-present) WSI_HOST_PRESENT=1; shift ;;
        --out)       OUT_ZIP="$2"; shift 2 ;;
        -h|--help)   usage; exit 0 ;;
        *)           echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ ! -f "$APP_EXE" ]]; then
    echo "Error: executable not found: $APP_EXE" >&2
    exit 1
fi

if [[ "$DO_BUILD" -eq 1 ]]; then
    echo "[bundle] Building panthor_emu..."
    cmake --build build --target panthor_emu VkLayer_panthor_wsi_host_present -j"$(nproc)"
fi

if [[ ! -f "$REPO_ROOT/build/libpanthor_emu.so" ]]; then
    echo "Error: build/libpanthor_emu.so not found. Run with --build first." >&2
    exit 1
fi

STAMP="$(date +%Y%m%d_%H%M)"
BUNDLE_NAME="profile_bundle_${STAMP}"
BUNDLE_DIR="$REPO_ROOT/$BUNDLE_NAME"
OUT_ZIP="${OUT_ZIP:-$REPO_ROOT/${BUNDLE_NAME}.zip}"

rm -rf "$BUNDLE_DIR"
mkdir -p "$BUNDLE_DIR"

cleanup() {
    rm -rf "$BUNDLE_DIR"
}
trap cleanup EXIT

PROF_TIMEOUT=$((BENCH_SEC + 15))
TRACE_TIMEOUT=$((TRACE_SEC + 15))
COMMON_ENV=(
    "VULKEND_UNCAPPED=1"
    "VULKEND_HOST_ICD=auto"
    "VULKEND_PROFILE=2"
    "VULKEND_FAST_UMA_DESC=1"
    "VULKEND_ASYNC_UMA_WRITES=1"
    "VULKEND_SPV_DISK_CACHE=${VULKEND_SPV_DISK_CACHE:-0}"
)
if [[ "$GPU_PASS_TIMING" -eq 1 || "${VULKEND_GPU_PASS_TIMING:-0}" == "1" ]]; then
    COMMON_ENV+=("VULKEND_GPU_PASS_TIMING=1")
fi
if [[ "$DIAG_WW" -eq 1 || "${VULKEND_DIAG_G2G_WW:-0}" == "1" ]]; then
    COMMON_ENV+=("VULKEND_DIAG_G2G_WW=1")
fi
if [[ "$WSI_HOST_PRESENT" -eq 1 || "${VULKEND_WSI_HOST_PRESENT:-0}" == "1" ]]; then
    COMMON_ENV+=("VULKEND_WSI_HOST_PRESENT=1")
fi

echo "[bundle] Output: $OUT_ZIP"
echo "[bundle] HEAD: $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"

echo "[bundle] Running panvk --cube vk (${BENCH_SEC}s, VULKEND_PROFILE=2, no trace)..."
env "${COMMON_ENV[@]}" timeout --kill-after=3 "$PROF_TIMEOUT" \
    ./tools/run_dxvk_app.sh "$APP_EXE" --cube vk --bench "$BENCH_SEC" --autoclose 1 \
    > "$BUNDLE_DIR/panvk_vk_prof2.log" 2>&1 || true
if [[ -f "AIO Results/Benchmark/AIO-Graphics-Test_bench_Vulkan.txt" ]]; then
    cp "AIO Results/Benchmark/AIO-Graphics-Test_bench_Vulkan.txt" "$BUNDLE_DIR/panvk_vk_bench.txt"
fi

echo "[bundle] Running panvk --cube dx11 (${BENCH_SEC}s, VULKEND_PROFILE=2, no trace)..."
env "${COMMON_ENV[@]}" timeout --kill-after=3 "$PROF_TIMEOUT" \
    ./tools/run_dxvk_app.sh "$APP_EXE" --cube dx11 --bench "$BENCH_SEC" --autoclose 1 \
    > "$BUNDLE_DIR/panvk_dx11_prof2.log" 2>&1 || true
if [[ -f "AIO Results/Benchmark/AIO-Graphics-Test_bench_D3D11 Cube.txt" ]]; then
    cp "AIO Results/Benchmark/AIO-Graphics-Test_bench_D3D11 Cube.txt" "$BUNDLE_DIR/panvk_dx11_bench.txt"
fi

if [[ "$SKIP_TRACE" -eq 0 ]]; then
    echo "[bundle] Running panvk --cube vk (${TRACE_SEC}s, VULKEND_TRACE_JSON)..."
    env "${COMMON_ENV[@]}" "VULKEND_TRACE_JSON=$BUNDLE_DIR/panvk_vk_trace.json" \
        timeout --kill-after=3 "$TRACE_TIMEOUT" \
        ./tools/run_dxvk_app.sh "$APP_EXE" --cube vk --bench "$TRACE_SEC" --autoclose 1 \
        > "$BUNDLE_DIR/panvk_vk_trace.log" 2>&1 || true
    if [[ -f "$BUNDLE_DIR/panvk_vk_trace.json" && -f "tools/analyze_vulkend_trace.py" ]]; then
        python3 tools/analyze_vulkend_trace.py --trace "$BUNDLE_DIR/panvk_vk_trace.json" \
            > "$BUNDLE_DIR/panvk_vk_trace_analysis.md" 2>&1 || true
    fi

    echo "[bundle] Running panvk --cube dx11 (${TRACE_SEC}s, VULKEND_TRACE_JSON)..."
    env "${COMMON_ENV[@]}" "VULKEND_TRACE_JSON=$BUNDLE_DIR/panvk_dx11_trace.json" \
        timeout --kill-after=3 "$TRACE_TIMEOUT" \
        ./tools/run_dxvk_app.sh "$APP_EXE" --cube dx11 --bench "$TRACE_SEC" --autoclose 1 \
        > "$BUNDLE_DIR/panvk_dx11_trace.log" 2>&1 || true
    if [[ -f "$BUNDLE_DIR/panvk_dx11_trace.json" && -f "tools/analyze_vulkend_trace.py" ]]; then
        python3 tools/analyze_vulkend_trace.py --trace "$BUNDLE_DIR/panvk_dx11_trace.json" \
            > "$BUNDLE_DIR/panvk_dx11_trace_analysis.md" 2>&1 || true
    fi
fi

if [[ "$DO_PERF" -eq 1 ]]; then
    if command -v perf >/dev/null 2>&1; then
        PARANOID="$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo 0)"
        if [[ "$(id -u)" -ne 0 && "$PARANOID" -gt 2 ]]; then
            MSG="[bundle] Warning: /proc/sys/kernel/perf_event_paranoid=$PARANOID blocks unprivileged perf_event_open (Debian default=4). Run 'sudo sysctl -w kernel.perf_event_paranoid=1' once and re-run with --perf."
            echo "$MSG" >&2
            for mode in vk dx11; do
                printf '%s\n' "$MSG" > "$BUNDLE_DIR/panvk_${mode}_perf_top.txt"
                printf '%s\n' "$MSG" > "$BUNDLE_DIR/panvk_${mode}_perf_children.txt"
            done
        else
            for mode in vk dx11; do
                echo "[bundle] Running perf record -g on panvk --cube $mode (${BENCH_SEC}s, no trace)..."
                PERF_DATA="$BUNDLE_DIR/panvk_${mode}.perf.data"
                env "${COMMON_ENV[@]}" timeout --kill-after=3 "$PROF_TIMEOUT" \
                    perf record --no-buildid-mmap -F 999 -g --call-graph dwarf -o "$PERF_DATA" -- \
                    ./tools/run_dxvk_app.sh "$APP_EXE" --cube "$mode" --bench "$BENCH_SEC" --autoclose 1 \
                    > "$BUNDLE_DIR/panvk_${mode}_perf.log" 2>&1 || true
                if [[ ! -s "$PERF_DATA" ]]; then
                    echo "[bundle] Hardware PMU produced empty perf.data; retrying with -e task-clock:u..." >&2
                    rm -f "$PERF_DATA"
                    env "${COMMON_ENV[@]}" timeout --kill-after=3 "$PROF_TIMEOUT" \
                        perf record --no-buildid-mmap -e task-clock:u -F 999 -g --call-graph dwarf -o "$PERF_DATA" -- \
                        ./tools/run_dxvk_app.sh "$APP_EXE" --cube "$mode" --bench "$BENCH_SEC" --autoclose 1 \
                        >> "$BUNDLE_DIR/panvk_${mode}_perf.log" 2>&1 || true
                fi
                if [[ -s "$PERF_DATA" ]]; then
                    DEBUGINFOD_URLS="" perf report -i "$PERF_DATA" --stdio --no-children --no-inline --percent-limit 0.5 --sort overhead,dso,symbol \
                        > "$BUNDLE_DIR/panvk_${mode}_perf_top.txt" 2>&1 || true
                    DEBUGINFOD_URLS="" perf report -i "$PERF_DATA" --stdio --no-inline --percent-limit 1.0 --sort overhead,dso,symbol \
                        | head -n 120 > "$BUNDLE_DIR/panvk_${mode}_perf_children.txt" 2>&1 || true
                else
                    echo "[bundle] Warning: perf.data is empty for --cube $mode (see panvk_${mode}_perf.log)." >&2
                    cp "$BUNDLE_DIR/panvk_${mode}_perf.log" "$BUNDLE_DIR/panvk_${mode}_perf_top.txt" 2>/dev/null || true
                fi
                rm -f "$PERF_DATA"
            done
        fi
    else
        echo "[bundle] Warning: --perf requested but 'perf' not found in PATH." >&2
    fi
fi

if [[ "$DO_SHADERSTATS" -eq 1 ]]; then
    for mode in vk dx11; do
        echo "[bundle] Running RADV_DEBUG=shaderstats on panvk --cube $mode (${TRACE_SEC}s)..."
        env "${COMMON_ENV[@]}" "MESA_SHADER_CACHE_DISABLE=1" "RADV_DEBUG=shaderstats" \
            timeout --kill-after=3 "$TRACE_TIMEOUT" \
            ./tools/run_dxvk_app.sh "$APP_EXE" --cube "$mode" --bench "$TRACE_SEC" --autoclose 1 \
            > "$BUNDLE_DIR/panvk_${mode}_shaderstats.log" 2>&1 || true
        if [[ -f "tools/summarize_shaderstats.py" ]]; then
            python3 tools/summarize_shaderstats.py --log "$BUNDLE_DIR/panvk_${mode}_shaderstats.log" \
                > "$BUNDLE_DIR/panvk_${mode}_shaderstats.txt" 2>&1 || true
        fi
    done
fi

if [[ "$SKIP_RAW" -eq 0 ]]; then
    mkdir -p "$REPO_ROOT/build"
    if [[ ! -f "$REPO_ROOT/build/dxvk_uncapped.conf" ]]; then
        printf "dxgi.syncInterval = 0\nd3d9.presentInterval = 0\n" > "$REPO_ROOT/build/dxvk_uncapped.conf"
    fi
    RAW_ENV=(
        "VK_ICD_FILENAMES=$RADV_ICD"
        "WINEDLLOVERRIDES=d3d11,d3d10core,d3d10,d3d10_1,d3d9,dxgi=n,b"
        "DXVK_CONFIG_FILE=$REPO_ROOT/build/dxvk_uncapped.conf"
        "DXVK_CONFIG=dxgi.syncInterval = 0"
        "DXVK_HUD=none"
    )
    echo "[bundle] Running raw host RADV --cube vk (${BENCH_SEC}s)..."
    env "${RAW_ENV[@]}" timeout --kill-after=3 "$PROF_TIMEOUT" \
        wine "$APP_EXE" --cube vk --bench "$BENCH_SEC" --autoclose 1 \
        > "$BUNDLE_DIR/raw_radv_vk.log" 2>&1 || true
    if [[ -f "AIO Results/Benchmark/AIO-Graphics-Test_bench_Vulkan.txt" ]]; then
        cp "AIO Results/Benchmark/AIO-Graphics-Test_bench_Vulkan.txt" "$BUNDLE_DIR/raw_radv_vk_bench.txt"
    fi

    echo "[bundle] Running raw host RADV --cube dx11 (${BENCH_SEC}s)..."
    env "${RAW_ENV[@]}" timeout --kill-after=3 "$PROF_TIMEOUT" \
        wine "$APP_EXE" --cube dx11 --bench "$BENCH_SEC" --autoclose 1 \
        > "$BUNDLE_DIR/raw_radv_dx11.log" 2>&1 || true
    if [[ -f "AIO Results/Benchmark/AIO-Graphics-Test_bench_D3D11 Cube.txt" ]]; then
        cp "AIO Results/Benchmark/AIO-Graphics-Test_bench_D3D11 Cube.txt" "$BUNDLE_DIR/raw_radv_dx11_bench.txt"
    fi
fi

# Collect git and system metadata
git log -n 10 --oneline > "$BUNDLE_DIR/git_log.txt"
git status -s > "$BUNDLE_DIR/git_status.txt"
git diff -- src/ valhall2spirv/ panthor_ko/ README.md tools/ > "$BUNDLE_DIR/git_diff.patch"
{
    grep -E "CMAKE_BUILD_TYPE|CMAKE_CXX_FLAGS=" build/CMakeCache.txt || true
    echo "---"
    lscpu | grep -E "Model name|CPU\(s\):" | head -n 5 || true
    echo "---"
    vulkaninfo --summary 2>/dev/null | head -n 25 || true
} > "$BUNDLE_DIR/system_info.txt"

# Generate SUMMARY.md from captured outputs
read_bench() {
    local f="$1"
    if [[ -f "$f" ]]; then
        tr -d '\r\n' < "$f"
    else
        echo "N/A"
    fi
}

fmt_summary_line() {
    local f="$1"
    if [[ -f "$f" ]]; then
        grep "vulkend:prof:summary" "$f" | tail -n 1 || echo "(no vulkend:prof:summary found)"
    else
        echo "(log missing)"
    fi
}

PANVK_VK="$(read_bench "$BUNDLE_DIR/panvk_vk_bench.txt")"
PANVK_DX11="$(read_bench "$BUNDLE_DIR/panvk_dx11_bench.txt")"
RAW_VK="$(read_bench "$BUNDLE_DIR/raw_radv_vk_bench.txt")"
RAW_DX11="$(read_bench "$BUNDLE_DIR/raw_radv_dx11_bench.txt")"
BUILD_TYPE="$(grep '^CMAKE_BUILD_TYPE:' build/CMakeCache.txt | cut -d= -f2 || echo unknown)"
GIT_HEAD="$(git rev-parse --short HEAD) ($(git log -1 --format=%s))"

cat > "$BUNDLE_DIR/SUMMARY.md" <<EOF
# Performance Profile Bundle — \`panthor_lifted\`

- **Timestamp:** \`$STAMP\`
- **HEAD:** \`$GIT_HEAD\`
- **CMAKE_BUILD_TYPE:** \`$BUILD_TYPE\`
- **Bench Duration:** \`${BENCH_SEC}s\` (trace: \`${TRACE_SEC}s\`)
- **Executable:** \`$APP_EXE\`
- **Env:** \`${COMMON_ENV[*]}\`

## Benchmark Snapshot (\`avg|min|max\` FPS, no \`VULKEND_TRACE_JSON\`)

| Workload | \`panvk + libpanthor_emu\` | Raw Host RADV |
| :--- | :---: | :---: |
| \`--cube vk\` | \`$PANVK_VK\` | \`$RAW_VK\` |
| \`--cube dx11\` | \`$PANVK_DX11\` | \`$RAW_DX11\` |

## \`vulkend:prof:summary\` Lines

### \`--cube vk\`
\`\`\`text
$(fmt_summary_line "$BUNDLE_DIR/panvk_vk_prof2.log")
\`\`\`

### \`--cube dx11\`
\`\`\`text
$(fmt_summary_line "$BUNDLE_DIR/panvk_dx11_prof2.log")
\`\`\`

## Files
- \`panvk_vk_prof2.log\`, \`panvk_vk_bench.txt\`, \`panvk_dx11_prof2.log\`, \`panvk_dx11_bench.txt\`
- \`panvk_vk_trace.json\`, \`panvk_vk_trace_analysis.md\`, \`panvk_dx11_trace.json\`, \`panvk_dx11_trace_analysis.md\` (if tracing enabled)
- \`raw_radv_vk.log\`, \`raw_radv_vk_bench.txt\`, \`raw_radv_dx11.log\`, \`raw_radv_dx11_bench.txt\` (if raw enabled)
- \`system_info.txt\`, \`git_log.txt\`, \`git_status.txt\`, \`git_diff.patch\`
EOF

rm -f "$OUT_ZIP"
zip -r -9 -q "$OUT_ZIP" "$BUNDLE_NAME"

echo ""
echo "[bundle] Done: $OUT_ZIP ($(du -h "$OUT_ZIP" | cut -f1))"
echo "[bundle]   panvk vk:   $PANVK_VK   (raw: $RAW_VK)"
echo "[bundle]   panvk dx11: $PANVK_DX11   (raw: $RAW_DX11)"
