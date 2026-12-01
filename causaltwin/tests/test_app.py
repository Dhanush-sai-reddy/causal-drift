
"""Headless smoke test for the Streamlit app.

Checks that the app imports, that the result adapter finds real files, and that
the graph figure renders without error for both datasets.

Run:  PYTHONWARNINGS=ignore .venv/bin/python causaltwin/tests/test_app.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from src import views  # noqa: E402


def _ok(msg: str) -> None:
    print("OK  ", msg)


def test_adapter_finds_synthetic_results() -> None:
    g = views.load_synthetic_graph()
    assert g is not None, "synth_graph.json not found"
    assert g.learned_edges, "learned graph is empty"
    assert g.true_edges, "true graph is empty"
    assert g.metrics.get("shd") is not None, "no metrics"
    _ok(f"synthetic graph: {len(g.learned_edges)} learned edges, SHD {g.metrics['shd']}")


def test_adapter_finds_synthetic_fix() -> None:
    f = views.load_synthetic_fix()
    assert f is not None, "synth_demo_case.json not found"
    assert f.best is not None, "no best fix"
    assert f.lever_effect_alone, "no per-lever effect table"
    _ok(f"synthetic fix: {len(f.lever_effect_alone)} levers tabulated, best cost {f.best['cost']:.3f}")


def test_scoreboard_reads_three_methods() -> None:
    b = views.load_synthetic_scoreboard()
    assert b is not None, "synth_summary.json not found"
    df = views.summary_table(b)
    assert set(df["method"]) >= {"causal", "correlation", "ml_recourse"}, df
    _ok(f"scoreboard: {len(df)} methods, causal success "
        f"{b.fix_summary['causal']['success_rate']:.3f}")


def test_causrca_results_present() -> None:
    g = views.load_causrca_graph()
    assert g is not None, "causrca_graph.json not found (real or mock)"
    _ok(f"causrca graph: {len(g.learned_edges)} learned edges, mock={g.is_mock}")


def test_graph_figure_renders() -> None:
    for dataset, loader in (
        ("synthetic", views.load_synthetic_graph),
        ("causrca", views.load_causrca_graph),
    ):
        g = loader()
        assert g is not None
        fig = app._graph_figure(g, overlay=True, highlight=set())
        assert fig.data, f"no traces for {dataset}"
        _ok(f"{dataset} figure renders with {len(fig.data)} traces")


def test_edge_error_breakdown() -> None:
    g = views.load_synthetic_graph()
    assert g is not None
    missing = g.missing_edges()
    extra = g.extra_edges()
    reversed_ = g.reversed_edges()
    total = len(missing) + len(extra) + len(reversed_)
    assert total == g.metrics.get("shd"), (
        f"SHD {g.metrics.get('shd')} != missing {len(missing)} + extra {len(extra)} "
        f"+ reversed {len(reversed_)}"
    )
    _ok(f"edge errors add up to SHD {g.metrics['shd']}")


def main() -> int:
    fns = [
        test_adapter_finds_synthetic_results,
        test_adapter_finds_synthetic_fix,
        test_scoreboard_reads_three_methods,
        test_causrca_results_present,
        test_graph_figure_renders,
        test_edge_error_breakdown,
    ]
    for fn in fns:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            print("FAIL", fn.__name__, type(exc).__name__, exc)
            return 1
    print("APP SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
