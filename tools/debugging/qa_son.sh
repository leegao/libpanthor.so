#!/usr/bin/env bash
set -euo pipefail

# Auto-QA harness for Slot or Not (son.exe):
# Launches the game, waits for the X11 window, advances from the title screen
# into gameplay using x11_input.py (XTest, no xdotool required), captures
# milestone screenshots, counts runtime error patterns, and optionally records
# perf + VULKEND_TRACE_JSON during gameplay. Never uses pkill -f.
#
# Usage:
#   tools/debugging/qa_son.sh \
#     --out-dir /tmp/son_qa \
#     [--exe ~/Games/Slot.or.Not/game/son.exe] \
#     [--title-wait 22] \
#     [--perf-sec 12] \
#     [--trace] \
#     [--keys "space:8,space:8,space:8,click:1400:880:8"] \
#     [--host-icd auto]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR=""
EXE="$HOME/Games/Slot.or.Not/game/son.exe"
TITLE="Slot or Not"
WAIT_TIMEOUT=30
TITLE_WAIT=12
PERF_SEC=0
ENABLE_TRACE=0
HOST_ICD="auto"
KEYS="space:5,space:5,Return:5"
PREFIX="qa"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)      OUT_DIR="$2"; shift 2 ;;
    --exe)          EXE="$2"; shift 2 ;;
    --title-wait)   TITLE_WAIT="$2"; shift 2 ;;
    --wait-timeout) WAIT_TIMEOUT="$2"; shift 2 ;;
    --perf-sec)     PERF_SEC="$2"; shift 2 ;;
    --trace)        ENABLE_TRACE=1; shift ;;
    --host-icd)     HOST_ICD="$2"; shift 2 ;;
    --keys)         KEYS="$2"; shift 2 ;;
    --prefix)       PREFIX="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,19p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$OUT_DIR" ]]; then
  echo "Usage: $0 --out-dir <dir> [options]" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/${PREFIX}.log"
TRACE="$OUT_DIR/${PREFIX}_trace.json"
PERF_DATA="$OUT_DIR/${PREFIX}.perf.data"
rm -f "$LOG" "$TRACE" "$PERF_DATA"

ENV_ARGS=(
  "VULKEND_UNCAPPED=1"
  "VULKEND_EXIT_DIAG=1"
  "VULKEND_HOST_ICD=$HOST_ICD"
  "VULKEND_PROFILE=2"
)
if [[ "$ENABLE_TRACE" -eq 1 ]]; then
  ENV_ARGS+=(
    "VULKEND_TRACE_JSON=$TRACE"
    "VULKEND_TRACE_FLUSH_EVERY_N=500"
    "VULKEND_TRACE_MAX_EVENTS=250000"
  )
fi

env "${ENV_ARGS[@]}" "$REPO_ROOT/tools/run_dxvk_app.sh" "$EXE" >"$LOG" 2>&1 &
APP_PID=$!

cleanup() {
  kill "$APP_PID" 2>/dev/null || true
  wait "$APP_PID" 2>/dev/null || true
}
trap cleanup EXIT

find_wid() {
  xwininfo -root -tree 2>/dev/null | grep -F "\"$TITLE\"" | head -n1 | awk '{print $1}' || true
}

snap() {
  local label="$1"
  local wid
  wid="$(find_wid)"
  local out="$OUT_DIR/${PREFIX}_${label}.png"
  if [[ -n "$wid" ]]; then
    import -window "$wid" "$out"
    local sha
    sha="$(sha256sum "$out" | awk '{print $1}')"
    echo "[qa_son] snap $label wid=$wid file=$out sha256=$sha"
  else
    echo "[qa_son] snap $label: window '$TITLE' not found"
  fi
}

echo "[qa_son] waiting up to ${WAIT_TIMEOUT}s for window '$TITLE'..."
WID=""
for (( i=0; i<WAIT_TIMEOUT; i++ )); do
  WID="$(find_wid)"
  if [[ -n "$WID" ]]; then
    echo "[qa_son] found window wid=$WID at t=${i}s"
    break
  fi
  sleep 1
done
if [[ -z "$WID" ]]; then
  echo "[qa_son] ERROR: window '$TITLE' did not appear within ${WAIT_TIMEOUT}s" >&2
  exit 1
fi

sleep "$TITLE_WAIT"
snap "01_title"

IFS=',' read -r -a KEY_STEPS <<< "$KEYS"
step_idx=2
for item in "${KEY_STEPS[@]}"; do
  [[ -z "$item" ]] && continue
  WID="$(find_wid)"
  if [[ "$item" == click:* ]]; then
    IFS=':' read -r _ cx cy wait_s <<< "$item"
    wait_s="${wait_s:-5}"
    if [[ -n "$WID" ]]; then
      echo "[qa_son] step $step_idx: click ($cx,$cy) on wid=$WID (wait ${wait_s}s)"
      python3 "$REPO_ROOT/tools/debugging/x11_input.py" click "$WID" "$cx" "$cy" --hold-ms 120 || true
    fi
    sleep "$wait_s"
    snap "$(printf '%02d_after_click_%s_%s' "$step_idx" "$cx" "$cy")"
  else
    key="${item%%:*}"
    wait_s="${item##*:}"
    if [[ "$wait_s" == "$item" ]]; then
      wait_s=4
    fi
    if [[ -n "$WID" ]]; then
      echo "[qa_son] step $step_idx: send key '$key' to wid=$WID (wait ${wait_s}s)"
      python3 "$REPO_ROOT/tools/debugging/x11_input.py" key "$WID" "$key" --hold-ms 120 || true
    fi
    sleep "$wait_s"
    snap "$(printf '%02d_after_%s' "$step_idx" "$key")"
  fi
  step_idx=$(( step_idx + 1 ))
done

if [[ "$PERF_SEC" -gt 0 ]]; then
  GAME_PID="$(pgrep -x "son.exe" 2>/dev/null | head -n1 || true)"
  if [[ -z "$GAME_PID" ]]; then
    GAME_PID="$APP_PID"
  fi
  echo "[qa_son] recording perf on pid=$GAME_PID for ${PERF_SEC}s -> $PERF_DATA"
  perf record -F 99 -g --call-graph dwarf -p "$GAME_PID" -o "$PERF_DATA" -- sleep "$PERF_SEC" || true
  snap "99_post_perf"
fi

cleanup
trap - EXIT

echo "=== LOG ERROR COUNTS ($LOG) ==="
for pat in "BDA_HASH_OVERFLOW" "BDA_RADIX_OVERFLOW" "FAIL_EARLY" "EMU_FAIL_LOUD"; do
  cnt="$(grep -c "$pat" "$LOG" 2>/dev/null || true)"
  echo "  $pat: ${cnt:-0}"
done

if [[ -f "$PERF_DATA" ]]; then
  echo "=== PERF REPORT (top 25 self symbols) ==="
  perf report --stdio --no-children --no-call-graph -i "$PERF_DATA" 2>/dev/null | head -n 37 || true
fi

if [[ "$ENABLE_TRACE" -eq 1 && -f "$TRACE" ]]; then
  echo "=== TRACE ANALYSIS ($TRACE) ==="
  python3 "$REPO_ROOT/tools/analyze_vulkend_trace.py" --trace "$TRACE" --log "$LOG" || true
  python3 "$REPO_ROOT/tools/debugging/inspect_vulkend_trace.py" "$TRACE" || true
fi
