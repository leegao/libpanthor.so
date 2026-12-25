#!/usr/bin/env bash
set -euo pipefail

# Capture screenshots of an X11 window over time without using pkill -f.
#
# Usage:
#   tools/debugging/capture_window_timeline.sh \
#     --title "Slot or Not" \
#     --out-dir /tmp/son_cap \
#     --times "12 18 25" \
#     -- VULKEND_UNCAPPED=1 ./tools/run_dxvk_app.sh ~/Games/Slot.or.Not/game/son.exe

TITLE=""
OUT_DIR=""
TIMES="15 25"
PREFIX="frame"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --title)   TITLE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --times)   TIMES="$2"; shift 2 ;;
    --prefix)  PREFIX="$2"; shift 2 ;;
    --)        shift; break ;;
    -h|--help)
      sed -n '3,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$TITLE" || -z "$OUT_DIR" || $# -eq 0 ]]; then
  echo "Usage: $0 --title <window-title> --out-dir <dir> [--times \"15 25\"] [--prefix frame] -- [ENV=VAL...] <cmd> [args...]" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/${PREFIX}.log"

env "$@" >"$LOG" 2>&1 &
APP_PID=$!

cleanup() {
  kill "$APP_PID" 2>/dev/null || true
  wait "$APP_PID" 2>/dev/null || true
}
trap cleanup EXIT

find_wid() {
  xwininfo -root -tree 2>/dev/null | grep -F "\"$TITLE\"" | head -n1 | awk '{print $1}' || true
}

prev=0
for t in $TIMES; do
  if (( t > prev )); then
    sleep $(( t - prev ))
    prev=$t
  fi
  wid="$(find_wid)"
  out="$OUT_DIR/${PREFIX}_${t}s.png"
  if [[ -n "$wid" ]]; then
    import -window "$wid" "$out"
    sha="$(sha256sum "$out" | awk '{print $1}')"
    echo "[capture] t=${t}s wid=$wid file=$out sha256=$sha"
  else
    echo "[capture] t=${t}s window '$TITLE' not found"
  fi
done
