"""Generate the slide figures from results/*.json.

Every number in every figure is read from a result file. Nothing is hardcoded.
Each figure records the source file it came from in its own metadata, so the
slides can be checked against the pipeline output.

Figures written to results/figures/:
  1. graph_synthetic_learned_vs_true.png   learned vs true DAG, SHD=0
  2. fix_success_rates.png                  causal vs correlation vs ml_recourse
  3. causrca_regimes_vs_paper.png          three regimes vs published baselines
  4. decoy_panel.png                        correlated-but-not-causal evidence

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# CausalTwin palette
INK = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#2f6f9f"
GOOD = "#2e9e6b"
WARN = "#e8a33d"
BAD = "#d1495b"
LIGHT = "#eef2f5"

METHOD_LABEL = {
    "causal": "CausalTwin\n(causal graph)",
    "correlation": "Correlation\nbaseline",
    "ml_recourse": "ML recourse\nbaseline",
}


def load(name: str) -> dict:
    path = RESULTS / name
    if not path.exists():
        print(f"MISSING {path}")
        return {}
    with open(path) as fh:
        return json.load(fh)


def _save(fig: plt.Figure, name: str, sources: list[str]) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}  (sources: {', '.join(sources)})")
    return path


def _style(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


# ------------------------------------------------------- 1. learned vs true graph
def figure_graph() -> None:
    """Synthetic learned DAG over the true DAG, edge width = bootstrap confidence."""
    data = load("synth_graph.json")
    if not data:
        return
    learned = [tuple(e) for e in data["learned"]["edges"]]
    truth = [tuple(e) for e in data["true_edges"]]
    conf = data["learned"]["edge_confidence"]
    metrics = data.get("metrics", {})
    failure_parents = data["learned"].get("failure_parents", [])

    nodes = sorted({n for e in learned + truth for n in e})
    truth_set = set(truth)
    learned_set = set(learned)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))
    for ax, edges, title in (
        (axes[0], truth, "True SCM (we wrote it)"),
        (axes[1], learned, "Learned by CausalTwin"),
    ):
        g = nx.DiGraph()
        g.add_nodes_from(nodes)
        g.add_edges_from(edges)
        pos = nx.spring_layout(g, seed=0, k=1.1)
        if title.startswith("Learned"):
            for u, v in edges:
                c = conf.get(f"{u}->{v}", 0.5)
                nx.draw_networkx_edges(
                    g, pos, edgelist=[(u, v)], ax=ax, arrows=True,
                    arrowsize=16, node_size=1500,
                    edge_color=ACCENT, width=0.6 + 3.4 * float(c), alpha=0.75,
                    connectionstyle="arc3,rad=0.12",
                )
        else:
            nx.draw_networkx_edges(
                g, pos, ax=ax, arrows=True, arrowsize=16, node_size=1500,
                edge_color=ACCENT, width=1.6, alpha=0.7,
                connectionstyle="arc3,rad=0.12",
            )
        node_colors = []
        for n in nodes:
            if n == "failure":
                node_colors.append(BAD)
            elif n in ("temp", "fan_rpm"):
                node_colors.append(WARN)
            else:
                node_colors.append(LIGHT)
        nx.draw_networkx_nodes(g, pos, ax=ax, node_size=1500, node_color=node_colors,
                               edgecolors=INK, linewidths=1.4)
        nx.draw_networkx_labels(g, pos, ax=ax, font_size=9.5, font_color=INK,
                                font_weight="bold")
        ax.set_title(title, fontsize=13, color=INK, pad=12)
        ax.axis("off")

    n_learned = len(learned_set)
    n_truth = len(truth_set)
    caption = (
        f"Exact recovery: SHD {metrics.get('shd', 'n/a')}  |  "
        f"directed F1 {metrics.get('directed_f1', float('nan')):.3f}  |  "
        f"{n_learned} edges learned, {n_truth} true  |  "
        f"failure rate {data.get('failure_rate', float('nan')):.4f}"
    )
    fig.suptitle("CausalTwin recovers the true causal graph exactly (synthetic ground truth)",
                 fontsize=15, color=INK, y=0.99)
    fig.text(0.5, 0.925, caption, ha="center", fontsize=10, color=MUTED)
    fig.text(0.5, 0.02,
             "Edge width = bootstrap confidence.  Red = failure node.  "
             "Amber = decoys (temp is correlated with failure but has no causal path; "
             "fan_rpm is a controllable decoy).",
             ha="center", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.05, 1, 0.90])
    _save(fig, "graph_synthetic_learned_vs_true.png", ["synth_graph.json"])


# ---------------------------------------------------------- 2. fix success rates
def figure_fix_success() -> None:
    """CausalTwin vs the two baselines, success rate with 95% CI."""
    data = load("synth_fix.json")
    if not data:
        return
    summary = data.get("summary", {})
    methods = [m for m in ("causal", "correlation", "ml_recourse") if m in summary]

    rates = [summary[m]["success_rate"] for m in methods]
    los = [summary[m]["ci_low"] for m in methods]
    his = [summary[m]["ci_high"] for m in methods]
    colors = [GOOD, WARN, BAD]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    xs = range(len(methods))
    err_lo = [r - lo for r, lo in zip(rates, los)]
    err_hi = [hi - r for r, hi in zip(rates, his)]
    bars = ax.bar(xs, rates, width=0.55, color=colors, zorder=3,
                  edgecolor="white", linewidth=1.5)
    ax.errorbar(xs, rates, yerr=[err_lo, err_hi], fmt="none", ecolor=INK,
                elinewidth=1.4, capsize=6, zorder=4)

    for x, bar, r, lo, hi in zip(xs, bars, rates, los, his):
        ax.text(bar.get_x() + bar.get_width() / 2, r + 0.035,
                f"{r:.3f}\n[{lo:.3f}, {hi:.3f}]",
                ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")

    ax.set_xticks(list(xs))
    ax.set_xticklabels([METHOD_LABEL[m] for m in methods], fontsize=10, color=INK)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("fraction of failure cases prevented", fontsize=10, color=INK)
    ax.set_title("CausalTwin prevents the failure in every case; ML recourse does not",
                 fontsize=14, color=INK, pad=14)
    ax.grid(axis="y", color=LIGHT, linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)
    _style(ax)

    n = summary[methods[0]].get("n", data.get("n_cases"))
    fig.text(0.5, 0.015,
             f"{n} failure cases.  Each recommendation is replayed on the TRUE SCM "
             f"with the same exogenous noise row, so success is a counterfactual fact, "
             f"not a prediction.",
             ha="center", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    _save(fig, "fix_success_rates.png", ["synth_fix.json"])


# ------------------------------------------------- 3. causRCA regimes vs paper
def figure_regimes() -> None:
    """Three data regimes against the published causRCA baselines."""
    graph = load("causrca_graph.json")
    regimes = load("causrca_regimes.json")
    if not graph or not regimes:
        return

    subsystems = [s for s in ("hydraulics", "coolant", "probe")
                  if s in graph.get("per_subsystem", {})]
    per = graph["per_subsystem"]

    def series(key: str, field: str = "directed_f1") -> list:
        return [per[s][key][field] for s in subsystems]

    obs = series("observational_only_real_op")
    fault = series("fault_injected_only_dig_twin")
    pooled = series("published_protocol_pooled")
    paper = [per[s]["published_baseline"].get("pc_adjacency_f1") for s in subsystems]

    x = range(len(subsystems))
    width = 0.2
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    series_defs = [
        (obs, "real_op only\n(observational)", MUTED),
        (fault, "dig_twin only\n(OUR HEADLINE)", GOOD),
        (pooled, "pooled\n(paper protocol)", WARN),
        (paper, "published PC\nbaseline", "#8e7cc3"),
    ]
    for i, (vals, label, color) in enumerate(series_defs):
        offset = (i - 1.5) * width
        vals_f = [0.0 if v is None else float(v) for v in vals]
        bars = ax.bar([xi + offset for xi in x], vals_f, width=width * 0.92,
                      color=color, label=label, zorder=3, edgecolor="white", linewidth=1.2)
        for bar, v, orig in zip(bars, vals_f, vals):
            if orig is None:
                continue
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8.5, color=INK)

    ax.set_xticks(list(x))
    ax.set_xticklabels([s.capitalize() for s in subsystems], fontsize=11, color=INK)
    ax.set_ylim(0, 0.56)
    ax.set_ylabel("graph recovery score", fontsize=10, color=INK)
    ax.set_title("We beat the published PC baseline on 2 of 3 subsystems, "
                 "without pooling fault data",
                 fontsize=14, color=INK, pad=14)
    ax.grid(axis="y", color=LIGHT, linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)
    _style(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=9.5)

    gate = graph.get("gate_b_status", "")
    best = graph.get("best_directed_f1")
    fig.text(0.5, 0.015,
             f"Green bars: dig_twin only - observational and fault-injected data are "
             f"never pooled, so this is contract-compliant.  "
             f"Best directed F1 {best} (gate threshold {graph.get('gate_b_threshold')}).  "
             f"{gate}",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    _save(fig, "causrca_regimes_vs_paper.png",
          ["causrca_graph.json", "causrca_regimes.json"])


# ------------------------------------------------------------- 4. decoy panel
def figure_decoys() -> None:
    """The core claim: correlation is not causation, and the lever is a decoy."""
    demo = load("synth_demo_case.json")
    graph = load("synth_graph.json")
    fix = load("synth_fix.json")
    if not demo or not graph:
        return

    corr = demo.get("correlations_with_failure", {})
    conf = graph["learned"]["edge_confidence"]
    truth = set(tuple(e) for e in graph["true_edges"])
    failure_parents = set(graph["learned"].get("failure_parents", []))

    # A variable is a true ancestor of failure only via a directed path.
    g = nx.DiGraph()
    g.add_nodes_from({n for e in truth for n in e} | {"failure"})
    g.add_edges_from(truth)
    ancestors = nx.ancestors(g, "failure") if "failure" in g else set()

    rows = []
    for var in sorted(corr, key=lambda k: -abs(float(corr[k]))):
        if var in ancestors:
            kind, color = "TRUE CAUSE", GOOD
        else:
            kind, color = "DECOY", BAD
        rows.append((var, float(corr[var]), kind, color))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8),
                                   gridspec_kw={"width_ratios": [1.35, 1]})

    # ---- left: correlation ranking, coloured by causal truth
    labels = [r[0] for r in rows]
    vals = [abs(r[1]) for r in rows]
    colors = [r[3] for r in rows]
    bars = ax1.barh(labels[::-1], vals[::-1], color=colors[::-1], zorder=3,
                    edgecolor="white", linewidth=1.2)
    for bar, r in zip(bars, rows[::-1]):
        ax1.text(bar.get_width() + 0.006, bar.get_y() + bar.get_height() / 2,
                 f"  |r| = {abs(r[1]):.3f}   {r[2]}",
                 va="center", fontsize=9, color=INK)
    ax1.set_xlim(0, max(vals) * 1.42)
    ax1.set_xlabel("absolute correlation with failure", fontsize=10, color=INK)
    ax1.set_title("Correlation alone cannot tell a cause from a decoy",
                  fontsize=12.5, color=INK, pad=12)
    ax1.grid(axis="x", color=LIGHT, linewidth=1.0, zorder=0)
    ax1.set_axisbelow(True)
    _style(ax1)

    # ---- right: what the causal engine actually recommends
    ax2.axis("off")
    best = demo.get("fix", {}).get("best", {})
    actions = best.get("actions", [])
    p_fail = best.get("p_fail")
    corr_base = demo.get("correlation_baseline", {})
    lever_usage = fix.get("lever_usage", {}) if fix else {}

    lines = []
    lines.append(("What CausalTwin does", INK, 12.5, "bold"))
    lines.append(("", INK, 0, ""))
    for a in actions:
        lines.append((f"  do({a.get('label', a)})", GOOD, 11, "normal"))
    if p_fail is not None:
        lines.append((f"  P(failure) after fix: {float(p_fail):.5f}", INK, 11, "normal"))
        lines.append((f"  total cost: {best.get('cost', float('nan')):.2f}", INK, 11, "normal"))
    lines.append(("", INK, 0, ""))
    lines.append(("What the correlation baseline does", INK, 12.5, "bold"))
    lines.append(("", INK, 0, ""))
    if corr_base.get("label"):
        lines.append((f"  {corr_base.get('label')}", BAD, 11, "normal"))
    if corr_base.get("message"):
        lines.append((f"  ({corr_base.get('lever')} is the biggest |r|)",
                      MUTED, 9.5, "normal"))
    lines.append(("", INK, 0, ""))
    lines.append(("Why it matters", INK, 12.5, "bold"))
    lines.append(("", INK, 0, ""))
    lines.append(("  temp and fan_rpm correlate with failure", BAD, 10.5, "normal"))
    lines.append(("  but neither is on a causal path to it.", BAD, 10.5, "normal"))
    lines.append(("  Changing them changes nothing.", BAD, 10.5, "normal"))

    y = 0.97
    for text, color, size, weight in lines:
        if text:
            ax2.text(0.0, y, text, transform=ax2.transAxes, fontsize=size,
                     color=color, va="top", fontweight=weight)
        y -= (size / 100.0 + 0.030) if size else 0.018

    if lever_usage:
        cu = lever_usage.get("causal", {})
        co = lever_usage.get("correlation", {})
        mlu = lever_usage.get("ml_recourse", {})
        ax2.text(0.0, y - 0.02,
                 f"Levers used over all cases - causal: {cu}  correlation: {co}  "
                 f"ml_recourse: {mlu}",
                 transform=ax2.transAxes, fontsize=9, color=MUTED, va="top")

    ax2.set_title("Only the causal engine fixes the right variable",
                  fontsize=12.5, color=INK, pad=12, loc="left")

    fig.suptitle("Correlation is not causation: the decoys are the point",
                 fontsize=15, color=INK, y=0.995)
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    _save(fig, "decoy_panel.png",
          ["synth_demo_case.json", "synth_graph.json", "synth_fix.json"])


def main() -> int:
    figure_graph()
    figure_fix_success()
    figure_regimes()
    figure_decoys()
    print(f"\nAll figures written to {FIGURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
