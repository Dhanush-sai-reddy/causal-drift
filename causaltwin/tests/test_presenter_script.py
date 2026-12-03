"""The presenter script must not contain a number we cannot point at.

The script is read aloud to judges on camera. A number in it that is not in
a result file is the worst possible defect: a judge who asks "where does
that come from?" and gets no answer stops trusting every other number in the
talk.

This test exists because it did happen. The opening line of the script said
"A normal model says the pump has an 82 percent chance of failing" and 82
percent appeared in no result file, in no git history, and was not what a
classifier actually predicts (it predicts 1.0 on that case). It was
replaced with the ML-recourse success rate, which is in results/synth_fix.json.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "docs" / "presenter_script_kokoro.md"
VERIFIER = ROOT / "scripts" / "verify_presenter_script.py"


def _say_lines() -> list[str]:
    if not SCRIPT.exists():
        pytest.skip("presenter script not present")
    return [
        line for line in SCRIPT.read_text().splitlines()
        if line.strip().startswith("SAY:")
    ]


def test_presenter_script_exists() -> None:
    assert SCRIPT.exists(), "the presenter script is missing"
    assert _say_lines(), "the presenter script has no SAY lines"


def test_no_unsourced_number_in_the_script() -> None:
    """Every decimal spoken must appear in a result file."""
    results = ROOT / "results"
    known: set[float] = set()

    def collect(obj) -> None:
        if isinstance(obj, dict):
            for value in obj.values():
                collect(value)
        elif isinstance(obj, list):
            for value in obj:
                collect(value)
        elif isinstance(obj, bool):
            pass
        elif isinstance(obj, (int, float)):
            for digits in (1, 2, 3, 4):
                known.add(round(float(obj), digits))
            known.add(round(float(obj) * 100, 1))
            known.add(round(float(obj) * 100, 2))

    for path in results.glob("*.json"):
        try:
            collect(json.loads(path.read_text()))
        except Exception:
            continue

    assert known, "no result files were readable, so this test would be vacuous"

    unsourced: list[str] = []
    for line in _say_lines():
        for token in re.findall(r"\d+\.\d+", line):
            value = float(token)
            if not any(round(value, d) in known for d in (1, 2, 3, 4)):
                unsourced.append(f"{token!r} in: {line.strip()[:80]}")

    assert not unsourced, "numbers spoken but not found in any result file:\n  " + "\n  ".join(unsourced)


def test_verifier_passes() -> None:
    """The dedicated verifier must agree with the test above."""
    if not VERIFIER.exists():
        pytest.skip("verifier script not present")
    result = subprocess.run(
        [sys.executable, str(VERIFIER)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, (
        f"verify_presenter_script.py failed:\n{result.stdout}\n{result.stderr}"
    )
    assert "ALL PRESENTER SCRIPT CLAIMS VERIFIED" in result.stdout


def test_the_old_unsourced_claim_is_gone() -> None:
    """The unsourced 82 percent claim must not appear in ANY spoken surface."""
    surfaces = [SCRIPT, ROOT / "docs" / "demo_steps.json",
                ROOT / "docs" / "demo_slides.html"]
    for path in surfaces:
        if not path.exists():
            continue
        assert "82 percent" not in path.read_text(), (
            f"the unsourced 82 percent claim is back in {path.name}"
        )


def test_demo_walkthrough_numbers_are_sourced() -> None:
    """The screen-recording walkthrough is a second spoken script."""
    steps = ROOT / "docs" / "demo_steps.json"
    if not steps.exists():
        pytest.skip("demo walkthrough not present")
    import json as _json

    data = _json.loads(steps.read_text())
    assert data.get("steps"), "the demo walkthrough has no steps"
    blob = " ".join(step.get("say", "") for step in data["steps"])
    assert "0.0595" not in blob, (
        "the demo walkthrough still compares the conditioned probability "
        "0.0595 with an interventional value"
    )
    assert "0.2596" in blob, (
        "the demo walkthrough should use the interventional baseline"
    )
