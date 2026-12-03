"""Synthesize the presenter narration with Kokoro-82M.

Reads every `SAY:` line from docs/presenter_script_kokoro.md in order and writes
one WAV with a short pause between lines. Run with the Kokoro venv:

  /home/dhanushsr/.cache/kokoro-tts/venv/bin/python causaltwin/scripts/make_presenter_audio.py

Optional: KOKORO_VOICE, KOKORO_SPEED.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "presenter_script_kokoro.md"
OUT = ROOT / "docs" / "presenter_script_kokoro.wav"
VOICE = os.environ.get("KOKORO_VOICE", "af_heart")
SPEED = float(os.environ.get("KOKORO_SPEED", "1.05"))
SAMPLE_RATE = 24000
PAUSE_SECONDS = 0.35


def main() -> int:
    lines = [
        line.removeprefix("SAY:").strip()
        for line in DOC.read_text().splitlines()
        if line.startswith("SAY:")
    ]
    if not lines:
        raise SystemExit(f"No SAY: lines in {DOC}")

    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    chunks: list[np.ndarray] = []
    for i, text in enumerate(lines, 1):
        for _, _, audio in pipeline(text, voice=VOICE, speed=SPEED):
            chunks.append(np.asarray(audio, dtype=np.float32))
        chunks.append(np.zeros(int(SAMPLE_RATE * PAUSE_SECONDS), dtype=np.float32))
        print(f"  {i}/{len(lines)} synthesized", flush=True)

    audio = np.concatenate(chunks)
    sf.write(OUT, audio, SAMPLE_RATE)
    print(f"Wrote {OUT}: {len(audio) / SAMPLE_RATE:.1f}s, voice {VOICE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
