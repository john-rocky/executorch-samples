#!/bin/bash
# One recording run, start to finished file.
#
#   tools/record.sh [device-udid]
#
# The app records itself: it starts a ReplayKit capture on launch, writes to Documents/reel.mp4,
# and finalizes the file on its own after a fixed run length, because a detached launch means
# nobody is there to tap anything. This waits for the app's own log to say the file is written
# before pulling it — the file exists from the moment recording starts, so its presence proves
# nothing.
set -euo pipefail

DEVICE="${1:?give your device id (xcrun devicectl list devices)}"
BUNDLE=com.daisukemajima.etshowreel
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-$HOME/Desktop/etshowreel-ios}"
mkdir -p "$OUT"

pull() {
  xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer \
    --domain-identifier "$BUNDLE" --source "Documents/$1" --destination "$2" >/dev/null 2>&1
}

echo "clearing the previous run"
xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer \
  --domain-identifier "$BUNDLE" --source /dev/null --destination Documents/reel_log.txt >/dev/null 2>&1 || true

echo "launching"
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing "$BUNDLE" >/dev/null

echo "recording — leave the phone unlocked and on the app"
for _ in $(seq 1 40); do
  sleep 10
  if pull reel_log.txt "$OUT/reel_log.txt" && grep -q "wrote " "$OUT/reel_log.txt"; then
    break
  fi
  printf '.'
done
echo

if ! grep -q "wrote " "$OUT/reel_log.txt" 2>/dev/null; then
  echo "the app never finished writing; last lines of its log:"
  tail -5 "$OUT/reel_log.txt" 2>/dev/null || echo "  (no log)"
  exit 1
fi

pull reel.mp4 "$OUT/reel_raw.mp4"
ffprobe -v error -show_entries format=duration:stream=width,height -of default=nw=1 "$OUT/reel_raw.mp4"
echo "raw recording: $OUT/reel_raw.mp4"
echo
echo "act boundaries, from the app's own log:"
grep " act " "$OUT/reel_log.txt" || true
echo
echo "next: $HERE/assemble.sh $OUT/reel_raw.mp4 <in> <out> $OUT/reel.mp4"
