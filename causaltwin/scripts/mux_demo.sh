#!/usr/bin/env bash
# Concatenate the per-step Kokoro narration and mux it onto the Playwright
# recording. The narration is delayed by the page-load offset so that every
# sentence starts exactly when its on-screen action happens.
#
#   bash causaltwin/scripts/mux_demo.sh
#
# Inputs:
#   causaltwin/docs/audio/step_NN.wav   narration, one file per demo step
#   out/demo/video.webm                 the Playwright recording
#   out/demo/recording.json             the measured page-load offset
# Output:
#   causaltwin/docs/final_demo.mp4
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AUDIO_DIR="$ROOT/causaltwin/docs/audio"
OUT_DIR="$ROOT/out/demo"
VIDEO="$OUT_DIR/video.webm"
REC="$OUT_DIR/recording.json"
FINAL="$ROOT/causaltwin/docs/final_demo.mp4"
TMP="/tmp/opencode/demo-mux"
mkdir -p "$TMP"

[ -f "$VIDEO" ] || { echo "missing $VIDEO; run record_demo.mjs first" >&2; exit 1; }
[ -f "$REC" ] || { echo "missing $REC; run record_demo.mjs first" >&2; exit 1; }

PAUSE="$(python3 -c 'import json;print(json.load(open("'"$AUDIO_DIR"'/manifest.json"))["pause_seconds"])')"
OFFSET="$(python3 -c 'import json;print(json.load(open("'"$REC"'"))["offset"])')"
OFFSET_MS="$(python3 -c 'print(round('"$OFFSET"'*1000))')"

echo "pause ${PAUSE}s, offset ${OFFSET}s (${OFFSET_MS}ms)"

# 1. silence between steps
ffmpeg -hide_banner -loglevel error -y \
  -f lavfi -i "anullsrc=r=24000:cl=mono" -t "$PAUSE" "$TMP/pause.wav"

# 2. concat: step_01, pause, step_02, pause, ...
: > "$TMP/list.txt"
first=1
for f in "$AUDIO_DIR"/step_*.wav; do
  if [ "$first" -eq 0 ]; then
    printf "file '%s'\n" "$TMP/pause.wav" >> "$TMP/list.txt"
  fi
  printf "file '%s'\n" "$f" >> "$TMP/list.txt"
  first=0
done

ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 -i "$TMP/list.txt" \
  -ar 24000 -ac 1 -c:a pcm_s16le "$TMP/narration.wav"

AUDIO_DUR="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$TMP/narration.wav")"
VIDEO_DUR="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$VIDEO")"
PAD="$(python3 -c 'print(round(max(0.0, '"$AUDIO_DUR"' - ('"$VIDEO_DUR"' - '"$OFFSET"')) + 0.4, 3))')"
echo "audio ${AUDIO_DUR}s, video-after-crop $(python3 -c 'print(round('"$VIDEO_DUR"'-'"$OFFSET"',3))')s, pad ${PAD}s"

# 3. mux onto the video. The first OFFSET seconds of the recording are the
#    Streamlit boot, so they are cropped instead of delaying the narration:
#    the video then starts on the loaded app and the voice starts at 0.000.
#    The recorder holds only ~1s after the last click, so the final sentence
#    needs the last frame cloned until the audio ends.
ffmpeg -hide_banner -loglevel error -y \
  -ss "$OFFSET" -i "$VIDEO" -i "$TMP/narration.wav" \
  -vf "tpad=stop_mode=clone:stop_duration=${PAD}" \
  -map 0:v -map 1:a \
  -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -r 30 \
  -c:a aac -b:a 160k -movflags +faststart \
  "$FINAL"

DUR="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$FINAL")"
printf 'final video: %s (%.1fs)\n' "$FINAL" "$DUR"
awk -v d="$DUR" 'BEGIN { if (d > 300) print "WARNING: longer than the 5 minute submission limit"; else print "within the 5 minute limit" }'
