#!/bin/bash
# Lays two full-screen runs of the reel next to each other.
#
#   tools/side_by_side.sh coreml.mov 12.5 cpu.mov 47.0 36 out.mp4
#                         └ file     └ in  └ file  └ in └ seconds
#
# The in-points are the moment the first act you want begins in each recording. They differ
# because the two runs were started by hand; everything after that lines up on its own, because
# the reel advances on a wall clock and the clip is sampled by act-relative time rather than by
# frame count. Same act, same second, same footage — the only difference left is the engine.
set -euo pipefail

A="${1:?core ml recording}"; A_IN="${2:?its in-point in seconds}"
B="${3:?cpu recording}";     B_IN="${4:?its in-point in seconds}"
LEN="${5:-36}"; DEST="${6:-side_by_side.mp4}"

ffmpeg -y -loglevel error -i "$A" -i "$B" -filter_complex "
  [0:v]trim=${A_IN}:$(echo "$A_IN + $LEN" | bc -l),setpts=PTS-STARTPTS,fps=30[a];
  [1:v]trim=${B_IN}:$(echo "$B_IN + $LEN" | bc -l),setpts=PTS-STARTPTS,fps=30[b];
  [a][b]hstack=inputs=2,scale=1080:-2,setsar=1,format=yuv420p[v]" \
  -map "[v]" -c:v libx264 -preset slow -crf 20 -movflags +faststart "$DEST"

ffprobe -v error -show_entries format=duration:stream=width,height -of default=nw=1 "$DEST"
echo "wrote $DEST"
