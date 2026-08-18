#!/bin/bash
# Cuts a screen recording of the reel down to one cycle and puts a card on each end.
#
#   tools/assemble.sh reel_raw.mp4 IN OUT out.mp4
#
# IN and OUT are seconds into the recording. Find them by reading the captions off a contact
# sheet rather than by guessing:
#
#   ffmpeg -i reel_raw.mp4 -vf "fps=1,crop=iw:210:0:ih-350,scale=270:-1,tile=8x8" -frames:v 1 sheet.png
#
# The trim filter is used rather than -ss because seeking before the input snaps to a keyframe,
# which on a 16 Mbps screen recording can be several seconds off the caption you aimed at.
set -euo pipefail

RAW="${1:?raw recording}"
IN="${2:?in point, seconds}"
OUT="${3:?out point, seconds}"
DEST="${4:-reel.mp4}"

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

read -r W H < <(ffprobe -v error -select_streams v:0 -show_entries stream=width,height \
  -of csv=p=0:s=' ' "$RAW")
python3 "$HERE/cards.py" "$W" "$H" "$WORK"

BODY=$(echo "$OUT - $IN" | bc -l)
INTRO=2.6
OUTRO=3.0
FADE=0.4
# Each xfade starts FADE seconds before the outgoing clip ends, so the offsets accumulate.
OFF1=$(echo "$INTRO - $FADE" | bc -l)
OFF2=$(echo "$OFF1 + $BODY - $FADE" | bc -l)

ffmpeg -y -loglevel error \
  -loop 1 -t "$INTRO" -i "$WORK/card_intro.png" \
  -i "$RAW" \
  -loop 1 -t "$OUTRO" -i "$WORK/card_outro.png" \
  -filter_complex "
    [0:v]scale=${W}:${H},fps=30,setsar=1,format=yuv420p[intro];
    [1:v]trim=${IN}:${OUT},setpts=PTS-STARTPTS,fps=30,setsar=1,format=yuv420p[body];
    [2:v]scale=${W}:${H},fps=30,setsar=1,format=yuv420p[outro];
    [intro][body]xfade=transition=fade:duration=${FADE}:offset=${OFF1}[a];
    [a][outro]xfade=transition=fade:duration=${FADE}:offset=${OFF2}[v]" \
  -map "[v]" -c:v libx264 -preset slow -crf 20 -pix_fmt yuv420p -movflags +faststart "$DEST"

ffprobe -v error -show_entries format=duration:stream=width,height -of default=nw=1 "$DEST"
echo "wrote $DEST"
