"""Copy and honest-number checks for the Streamlit panels.

Run: PYTHONWARNINGS=ignore .venv/bin/python -m pytest causaltwin/tests/test_ui_copy.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src import views  # noqa: E402


def test_no_em_dash_in_app_text_or_comments() -> None:
    """R-02: agent-written text must not contain em dashes."""
    assert "\u2014" not in (ROOT / "app.py").read_text()


def test_hardware_edge_count_matches_the_result_file() -> None:
    """The panel must not claim 43 edges when the result file has 42."""
    cg = views.load_chamber_graph()
    assert cg is not None
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()

    text = "\n".join(str(m.value) for m in at.tabs[4].markdown)
    assert f"{cg['n_true_edges']} ground-truth edges" in text, text[-500:]


def test_dataset_control_declares_its_scope() -> None:
    """The sidebar selector changes Tab 1 only; say so on the control."""
    source = (ROOT / "app.py").read_text()
    assert "Applies to Tab 1" in source


def test_no_competitor_comparison_in_ui_copy() -> None:
    """The UI advertises our own evidence, not other teams' demos."""
    source = (ROOT / "app.py").read_text().lower()
    for phrase in ("nobody else", "other teams", "competitor"):
        assert phrase not in source, phrase
