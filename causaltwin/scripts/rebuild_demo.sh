#!/usr/bin/env bash
# Full demo rebuild: services -> Kokoro narration -> Playwright capture -> mux.
# Detached and self-contained so a harness restart cannot interrupt it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOGDIR="$ROOT/out/demo"
mkdir -p "$LOGDIR"
cd "$ROOT"
echo "$(date +%T) rebuild start" >> "$LOGDIR/rebuild.log"

# Playwright's bundled ffmpeg is build 1011 mislabelled as 1013, which rejects
# -tile-columns. Keep the system ffmpeg linked in.
if [ ! -L "$HOME/.cache/ms-playwright/ffmpeg-1013/ffmpeg-linux" ]; then
  cp "$HOME/.cache/ms-playwright/ffmpeg-1013/ffmpeg-linux" \
     "$HOME/.cache/ms-playwright/ffmpeg-1013/ffmpeg-linux.broken-1011"
  ln -sf /usr/bin/ffmpeg "$HOME/.cache/ms-playwright/ffmpeg-1013/ffmpeg-linux"
fi

if ! curl -sf -o /dev/null http://localhost:8501/; then
  nohup .venv/bin/python -m streamlit run causaltwin/app.py \
    --server.port 8501 --server.headless true > "$LOGDIR/streamlit.log" 2>&1 &
fi
if ! curl -sf -o /dev/null http://127.0.0.1:8502/causaltwin/docs/demo_slides.html; then
  nohup .venv/bin/python -m http.server 8502 --bind 127.0.0.1 \
    > "$LOGDIR/http.log" 2>&1 &
fi
sleep 12

echo "$(date +%T) narrating" >> "$LOGDIR/rebuild.log"
KOKORO_SPEED=1.22 /home/dhanushsr/.cache/kokoro-tts/venv/bin/python \
  causaltwin/scripts/make_presenter_audio.py > "$LOGDIR/kokoro.log" 2>&1

echo "$(date +%T) recording" >> "$LOGDIR/rebuild.log"
node causaltwin/scripts/record_demo.mjs > "$LOGDIR/record.log" 2>&1

echo "$(date +%T) muxing" >> "$LOGDIR/rebuild.log"
bash causaltwin/scripts/mux_demo.sh > "$LOGDIR/mux.log" 2>&1

echo "$(date +%T) DONE" >> "$LOGDIR/rebuild.log"
cat "$LOGDIR/mux.log" >> "$LOGDIR/rebuild.log"
