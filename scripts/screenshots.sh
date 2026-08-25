#!/usr/bin/env bash
# Regenerate docs/img/*.png from the running app.
#
#   python -m uvicorn app.main:app --port 8000 &
#   ./scripts/screenshots.sh
#
# Uses headless Chrome. Note the odd bit: Chrome writes the PNG and then does
# not always exit, so we poll for the file and kill it rather than waiting on
# the process.
set -uo pipefail
cd "$(dirname "$0")/.."

BASE="${BASE:-http://127.0.0.1:8000}"
OUT="docs/img"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
[ -x "$CHROME" ] || CHROME="$(command -v google-chrome || command -v chromium || true)"
if [ -z "${CHROME:-}" ] || [ ! -x "$CHROME" ]; then
  echo "Chrome not found. Set CHROME=/path/to/chrome" >&2
  exit 1
fi

curl -sf "$BASE/api/health" >/dev/null || { echo "app not running at $BASE" >&2; exit 1; }
mkdir -p "$OUT"

shoot() {  # shoot <name> <width> <height> <path> <settle-seconds>
  local name=$1 w=$2 h=$3 path=$4 settle=$5
  local file="$PWD/$OUT/$name.png" profile
  profile=$(mktemp -d)
  rm -f "$file"
  "$CHROME" --headless=new --disable-gpu --no-sandbox --hide-scrollbars \
    --user-data-dir="$profile" --window-size="$w,$h" \
    --run-all-compositor-stages-before-draw \
    --virtual-time-budget=$((settle * 1000)) \
    --screenshot="$file" "$BASE$path" >/dev/null 2>&1 &
  local pid=$!
  for _ in $(seq 1 $((settle + 25))); do [ -s "$file" ] && break; sleep 1; done
  sleep 1; kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  rm -rf "$profile"
  if [ -s "$file" ]; then
    printf '  %-14s %s\n' "$name" "$(du -h "$file" | cut -f1)"
  else
    printf '  %-14s FAILED\n' "$name"; return 1
  fi
}

echo "capturing from $BASE"
# The chat transcript is the animated GIF — see scripts/make_gif.py. The chat is
# a fixed-height scrolling box, so no single static frame holds all of it.
shoot why       1180 2100 "/why"        4
shoot panel     1180 1500 "/panel"      4
shoot log       1180 1100 "/log"        4
echo "done → $OUT/"
