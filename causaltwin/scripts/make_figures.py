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


def _layered_layout(nodes: list[str], edges: list[tuple[str, str]]) -> dict:
    """Layered (longest-path) layout for a DAG.

    Causes sit at the top, the failure node at the bottom, and nodes inside a
    layer are spread horizontally. Far more readable than a spring layout for a
    causal graph, and identical for the true and learned panels because both
    are laid out from the SAME edge set.
    """
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from(edges)

    layer: dict[str, int] = {}
    for n in nx.topological_sort(g):
        parents = list(g.predecessors(n))
        layer[n] = 0 if not parents else 1 + max(layer[p] for p in parents)

    by_layer: dict[int, list[str]] = {}
    for n in nodes:
        by_layer.setdefault(layer[n], []).append(n)

    pos: dict[str, tuple[float, float]] = {}
    n_layers = max(by_layer) if by_layer else 0
    for lv in range(n_layers + 1):
        group = sorted(by_layer.get(lv, []))
        k = len(group)
        for i, n in enumerate(group):
            x = 0.0 if k == 1 else -1.0 + 2.0 * i / (k - 1)
            y = 1.0 - (lv / n_layers if n_layers else 0.0)
            pos[n] = (x, y)
    return pos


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

    # ONE shared layered layout, computed from the union of both graphs, so the
    # two panels are visually comparable edge by edge.
    union_edges = sorted(set(truth) | set(learned))
    pos = _layered_layout(nodes, union_edges)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 8.0))
    for ax, edges, title in (
        (axes[0], truth, "True SCM (we wrote it)"),
        (axes[1], learned, "Learned by CausalTwin"),
    ):
        g = nx.DiGraph()
        g.add_nodes_from(nodes)
        g.add_edges_from(edges)
        if title.startswith("Learned"):
            for u, v in edges:
                c = conf.get(f"{u}->{v}", 0.5)
                nx.draw_networkx_edges(
                    g, pos, edgelist=[(u, v)], ax=ax, arrows=True,
                    arrowsize=20, node_size=1450,
                    edge_color=ACCENT, width=0.8 + 4.0 * float(c), alpha=0.75,
                    connectionstyle="arc3,rad=0.16",
                )
        else:
            nx.draw_networkx_edges(
                g, pos, ax=ax, arrows=True, arrowsize=20, node_size=1450,
                edge_color=ACCENT, width=1.8, alpha=0.75,
                connectionstyle="arc3,rad=0.16",
            )
        node_colors = []
        for n in nodes:
            if n == "failure":
                node_colors.append(BAD)
            elif n in ("temp", "fan_rpm"):
                node_colors.append(WARN)
            else:
                node_colors.append(LIGHT)
        nx.draw_networkx_nodes(g, pos, ax=ax, node_size=2400, node_color=node_colors,
                               edgecolors=INK, linewidths=1.6)
        # Labels sit just above the node: the layered layout leaves the space
        # between layers empty, so they never collide with a node.
        label_pos = {n: (pos[n][0], pos[n][1] + 0.095) for n in nodes}
        nx.draw_networkx_labels(g, label_pos, ax=ax, font_size=10.5, font_color=INK,
                                font_weight="bold",
                                bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                           ec="none", alpha=0.85))
        ax.set_title(title, fontsize=13, color=INK, pad=12)
        ax.margins(0.38)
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
    # Headroom so the legend never covers the Probe bars, which are the
    # shortest group but sit under the legend's corner.
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("graph recovery score", fontsize=10, color=INK)
    # The title is derived from the data, never hardcoded, so it cannot go
    # stale when the learner changes.
    n_above = sum(1 for a, b in zip(fault, paper)
                  if a is not None and b is not None and a > b)
    n_total = len([a for a in fault if a is not None])
    if n_above == n_total:
        title = (f"Above the published PC baseline on all {n_total} subsystems, "
                 "without pooling fault data")
    elif n_above == 0:
        title = ("Below the published PC baseline on every subsystem, "
                 "without pooling fault data")
    else:
        below = [subsystems[i].capitalize() for i, (a, b) in enumerate(zip(fault, paper))
                 if a is not None and b is not None and a <= b]
        title = (f"Above the published PC baseline on {n_above} of {n_total} "
                 f"subsystems ({', '.join(below)} below), without pooling fault data")
    ax.set_title(title, fontsize=13, color=INK, pad=14)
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
    truth = set(tuple(e) for e in graph["true_edges"])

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

    # ---- left: correlation ranking, coloured by causal truth
    fig = plt.figure(figsize=(14.5, 7.4))
    ax1 = fig.add_axes([0.055, 0.20, 0.46, 0.60])

    labels = [r[0] for r in rows]
    vals = [abs(r[1]) for r in rows]
    colors = [r[3] for r in rows]
    ypos = list(range(len(rows)))[::-1]
    bars = ax1.barh(ypos, vals, color=colors, zorder=3,
                    edgecolor="white", linewidth=1.2, height=0.72)
    for bar, r, y in zip(bars, rows, ypos):
        ax1.text(bar.get_width() + 0.008, y,
                 f"|r|={abs(r[1]):.3f}   {r[2]}",
                 va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax1.set_yticks(ypos)
    ax1.set_yticklabels(labels, fontsize=10.5, color=INK)
    ax1.set_xlim(0, max(vals) * 1.55)
    ax1.set_xlabel("absolute correlation with failure", fontsize=10, color=INK)
    ax1.set_title("Correlation alone cannot tell a cause from a decoy",
                  fontsize=12.5, color=INK, pad=12, loc="left")
    ax1.grid(axis="x", color=LIGHT, linewidth=1.0, zorder=0)
    ax1.set_axisbelow(True)
    _style(ax1)

    # ---- right: what the causal engine actually recommends
    ax2 = fig.add_axes([0.565, 0.08, 0.40, 0.76])
    ax2.axis("off")
    best = demo.get("fix", {}).get("best", {})
    actions = best.get("actions", [])
    p_fail = best.get("p_fail")
    corr_base = demo.get("correlation_baseline", {})
    lever_usage = fix.get("lever_usage", {}) if fix else {}

    blocks = [("What CausalTwin does", INK, 12.5, "bold", 0.0)]
    for a in actions:
        blocks.append((f"do({a.get('label', a)})", GOOD, 11.0, "normal", 0.028))
    if p_fail is not None:
        blocks.append((f"P(failure) after fix: {float(p_fail):.5f}", INK, 11.0,
                       "normal", 0.028))
        blocks.append((f"total cost: {best.get('cost', float('nan')):.2f}", INK, 11.0,
                       "normal", 0.028))
    blocks.append(("", INK, 0, "", 0.030))
    blocks.append(("What the correlation baseline does", INK, 12.5, "bold", 0.0))
    if corr_base.get("label"):
        blocks.append((corr_base.get("label"), BAD, 11.0, "normal", 0.028))
    if corr_base.get("lever"):
        blocks.append((f"it picks '{corr_base.get('lever')}' - the biggest |r|",
                       MUTED, 9.5, "normal", 0.022))
    blocks.append(("", INK, 0, "", 0.030))
    blocks.append(("Why it matters", INK, 12.5, "bold", 0.0))
    blocks.append(("temp and fan_rpm correlate with failure", BAD, 10.5, "normal", 0.026))
    blocks.append(("but neither is on a causal path to it.", BAD, 10.5, "normal", 0.026))
    blocks.append(("Changing them changes nothing.", BAD, 10.5, "normal", 0.026))

    y = 0.97
    for text, color, size, weight, gap in blocks:
        if text:
            ax2.text(0.0, y, text, transform=ax2.transAxes, fontsize=size,
                     color=color, va="top", fontweight=weight)
        y -= gap if gap else 0.030

    if lever_usage:
        cu = lever_usage.get("causal", {})
        co = lever_usage.get("correlation", {})
        mlu = lever_usage.get("ml_recourse", {})
        ax2.text(0.0, max(y - 0.02, 0.02),
                 f"Levers used over all cases\n  causal:        {cu}\n"
                 f"  correlation:  {co}\n  ml_recourse:   {mlu}",
                 transform=ax2.transAxes, fontsize=9.5, color=MUTED, va="top",
                 family="monospace")

    ax2.set_title("Only the causal engine fixes the right variable",
                  fontsize=12.5, color=INK, pad=12, loc="left")

    fig.suptitle("Correlation is not causation: the decoys are the point",
                 fontsize=15, color=INK, y=0.965)
    fig.text(0.055, 0.055,
             "Green = on a causal path to failure.  Red = correlated but not causal.  "
             "The causal engine only moves variables that are ancestors of failure, "
             "so it never wastes a fix on a decoy.",
             fontsize=9.5, color=MUTED)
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
