"""Regression tests for the What-if slider (Tab 2).

The slider must recompute P(fail) under do() at the selected percentage.
Previously it only interpolated the percentage into the sentence and showed
the stored effect from synth_demo_case.json at every position.

Run: PYTHONWARNINGS=ignore .venv/bin/python -m pytest causaltwin/tests/test_whatif.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src import whatif  # noqa: E402


def test_p_fail_is_recomputed_at_the_selected_pct() -> None:
    """A different slider position must produce a different do() probability."""
    at_minus_30 = whatif.p_fail_for("speed", -30)
    at_plus_10 = whatif.p_fail_for("speed", 10)

    assert abs(at_minus_30 - 0.00139) < 0.0005, at_minus_30
    assert abs(at_plus_10 - at_minus_30) > 0.01, (at_minus_30, at_plus_10)


def test_app_shows_a_different_effect_when_slider_moves() -> None:
    """AppTest: the rendered sentence must change with the slider value."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()

    def shown() -> str:
        lines = [
            str(m.value)
            for m in at.tabs[1].markdown
            if "P(fail) under do(" in str(m.value)
        ]
        assert len(lines) == 1, lines
        return lines[0]

    at.slider[0].set_value(-30)
    at.run()
    first = shown()

    at.slider[0].set_value(10)
    at.run()
    second = shown()

    assert first != second, (first, second)


def test_the_before_value_is_the_same_estimand_as_the_after_value() -> None:
    """The panel must not compare a conditional probability with an
    interventional one.

    p_fail_before in synth_demo_case.json is P(fail | evidence), while the
    slider's value is P(fail | do(lever = x)). Their difference is not an
    effect. The panel therefore has to use do(lever = its current value) as
    the baseline, which is the same estimand and the same noise draws.
    """
    import json

    demo = json.loads((ROOT / "results" / "synth_demo_case.json").read_text())
    conditioned = demo["fix"]["p_fail_before"]
    interventional_baseline = whatif.p_fail_for("speed", 0.0)

    # These are genuinely different numbers, which is exactly why mixing them
    # is a bug.
    assert abs(conditioned - interventional_baseline) > 0.05, (
        conditioned,
        interventional_baseline,
    )

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    text = "\n".join(
        str(m.value) for m in at.tabs[1].markdown
    )
    assert f"{interventional_baseline:.4f}" in text, text[:400]
    assert "describes what already happened" in text, text[:400]
