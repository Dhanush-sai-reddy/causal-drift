"""Synthesize the presenter narration with Kokoro-82M.

Reads docs/demo_steps.json (the single source of truth for the demo), and for
every step:

  * synthesizes the `say` text into docs/audio/step_NN.wav
  * records the exact duration of that wav

Then it writes:

  docs/audio/manifest.json   per-step durations and timeline offsets
  docs/presenter_script_kokoro.md   the human-readable script (generated)

The screen recorder uses manifest.json to fire each click exactly when the
matching sentence starts, so the video and the voice stay in sync.

Run with the Kokoro venv:

  /home/dhanushsr/.cache/kokoro-tts/venv/bin/python causaltwin/scripts/make_presenter_audio.py

Optional: KOKORO_VOICE, KOKORO_SPEED.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline

ROOT = Path(__file__).resolve().parents[1]
STEPS_JSON = ROOT / "docs" / "demo_steps.json"
AUDIO_DIR = ROOT / "docs" / "audio"
MANIFEST = AUDIO_DIR / "manifest.json"
# The human-readable companion to the recording. This is deliberately NOT
# docs/presenter_script_kokoro.md: that file is the verified stage script and
# carries its own SOURCE annotations. This file is GENERATED from
# docs/demo_steps.json, which is the single source of truth for the video.
SCRIPT_MD = ROOT / "docs" / "video_script_generated.md"
VOICE = os.environ.get("KOKORO_VOICE", "af_heart")
SPEED = float(os.environ.get("KOKORO_SPEED", "1.12"))
SAMPLE_RATE = 24000
PAUSE_SECONDS = 0.30


def write_script_md(steps: list[dict], total: float) -> None:
    """Render the same content as a readable script for humans."""
    lines = [
        "# CausalTwin: video script (GENERATED)",
        "",
        "This is generated from `docs/demo_steps.json`. Do not edit it by hand "
        "and do not treat it as a second script: the stage script is "
        "`docs/presenter_script_kokoro.md`. Both are checked by "
        "`scripts/verify_presenter_script.py`.",
        "",
        f"**Voice:** Kokoro-82M ({VOICE}), pace {SPEED}. Generated from "
        "`docs/demo_steps.json` by `scripts/make_presenter_audio.py`.",
        f"**Length:** about {total / 60:.1f} minutes of narration.",
        "**Rule:** every number comes from a result JSON. Say \"competitive with\", "
        "not \"beats\", for the published baselines.",
        "",
    ]
    for i, step in enumerate(steps, 1):
        lines.append(f"## Step {i:02d}: {step['id']}")
        lines.append("")
        lines.append(f"SAY: \"{step['say']}\"")
        lines.append("")
        for action in step.get("actions", []):
            lines.append(f"ACTION: {json.dumps(action)}")
        lines.append("")
    SCRIPT_MD.write_text("\n".join(lines))


def main() -> int:
    steps = json.loads(STEPS_JSON.read_text())["steps"]
    if not steps:
        raise SystemExit(f"No steps in {STEPS_JSON}")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")

    manifest_steps = []
    cursor = 0.0
    for i, step in enumerate(steps, 1):
        chunks = []
        for _, _, audio in pipeline(step["say"], voice=VOICE, speed=SPEED):
            chunks.append(np.asarray(audio, dtype=np.float32))
        spoken = np.concatenate(chunks)
        wav = AUDIO_DIR / f"step_{i:02d}.wav"
        sf.write(wav, spoken, SAMPLE_RATE)
        duration = len(spoken) / SAMPLE_RATE
        manifest_steps.append({
            "index": i,
            "id": step["id"],
            "view": step.get("view", "app"),
            "slide": step.get("slide"),
            "say": step["say"],
            "actions": step.get("actions", []),
            "wav": str(wav.relative_to(ROOT.parent)),
            "duration": round(duration, 3),
            "start": round(cursor, 3),
        })
        cursor += duration + PAUSE_SECONDS
        print(f"  {i:02d}/{len(steps)} {step['id']:16} {duration:6.2f}s  {wav.name}",
              flush=True)

    total = sum(s["duration"] for s in manifest_steps)
    manifest = {
        "voice": VOICE,
        "speed": SPEED,
        "sample_rate": SAMPLE_RATE,
        "pause_seconds": PAUSE_SECONDS,
        "total_duration": round(total, 3),
        "steps": manifest_steps,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    write_script_md(steps, total)
    print(f"Wrote {MANIFEST}: {len(manifest_steps)} steps, {total:.1f}s of narration")
    print(f"Wrote {SCRIPT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
