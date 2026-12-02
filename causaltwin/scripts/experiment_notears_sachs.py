"""NOTEARS on Sachs 2005 - continuous optimization, different paradigm from PC.

NOTEARS: min ||X - XW||^2 + lambda||W||_1 s.t. tr(exp(W.*W)) - d = 0.
Solved via augmented Lagrangian. Different from PC (constraint-based), so it
can find edges PC misses.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import warnings as _warnings
_warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

DATA = Path("/home/dhanushsr/Downloads/hackathons/spectov/causaltwin/data/sachs")
OUT = ROOT / "results" / "sachs_notears.json"

PROTEINS = ["raf", "mek", "plc", "pip2", "pip3", "erk", "akt", "pka", "pkc", "p38", "jnk"]

GROUND_TRUTH = {
    ("pkc", "mek"), ("pka", "mek"), ("pkc", "jnk"), ("plc", "pkc"),
    ("pka", "jnk"), ("pip2", "pkc"), ("erk", "akt"), ("plc", "pip2"),
    ("pkc", "p38"), ("pkc", "raf"), ("pka", "p38"), ("pip3", "pip2"),
    ("pka", "raf"), ("raf", "mek"), ("pkc", "pka"), ("mek", "erk"),
    ("pip3", "plc"), ("pip3", "akt"), ("pka", "akt"), ("pka", "erk"),
}

LAMBDA = 0.01


def _notears_h(W, d):
    """tr(exp(W .* W)) - d via series expansion (exact for dxd)."""
    M = W * W / d
    Mk = np.eye(d)
    s = 0.0
    for k in range(1, d + 1):
        Mk = Mk @ M
        s += np.trace(Mk) / math.factorial(k)
    return s


def _notears_grad_h(W, d):
    """d/dW tr(exp(W .* W)) = 2 * W .* exp(W .* W)^T / d"""
    M = W * W / d
    Mk = np.eye(d)
    expM = np.eye(d).copy()
    for k in range(1, d + 1):
        Mk = Mk @ M
        expM = expM + Mk / math.factorial(k)
    return 2.0 * W * expM.T / d


def notears(X, lambda1, max_outer=50):
    n, d = X.shape

    def obj_and_grad(w):
        W = w.reshape(d, d)
        resid = X - X @ W
        loss = np.sum(resid ** 2) / (2.0 * n)
        grad_loss = -(X.T @ resid) / n
        l1 = lambda1 * np.sum(np.abs(W))
        grad_l1 = lambda1 * np.sign(W)
        h = _notears_h(W, d)
        grad_h = _notears_grad_h(W, d)
        return loss + l1, (grad_loss + grad_l1).ravel(), h, grad_h.ravel()

    W = np.zeros((d, d))
    rho, alpha = 1.0, 0.0
    h = np.inf
    for _ in range(max_outer):
        def fun(w):
            f, g, hv, gh = obj_and_grad(w)
            return f + alpha * hv + 0.5 * rho * hv ** 2, g + (alpha + rho * hv) * gh

        res = minimize(fun, W.ravel(), method="L-BFGS-B", jac=True,
                       options={"maxiter": 2000, "ftol": 1e-12})
        W = res.x.reshape(d, d)
        _, _, h_new, _ = obj_and_grad(W)
        if abs(h_new) < 1e-8:
            break
        if h_new > 0.25 * abs(h):
            rho *= 10
        alpha += rho * h_new
        h = h_new
    return W


def main():
    df = pd.read_csv(DATA / "sachs_continuous_jittered.csv")
    frame = df[PROTEINS].apply(pd.to_numeric, errors="coerce").dropna()
    Xn = frame.to_numpy(dtype=float)
    X = (Xn - Xn.mean(axis=0)) / Xn.std(axis=0)
    n, d = X.shape
    print(f"Sachs: {n} rows x {d} proteins")

    t0 = time.time()
    W = notears(X, LAMBDA)
    print(f"Converged in {time.time() - t0:.1f}s")

    edges = set()
    for i in range(d):
        for j in range(d):
            if i != j and abs(W[j, i]) > 1e-3:
                edges.add((PROTEINS[j], PROTEINS[i]))

    def m(learned, truth):
        tp = len(learned & truth)
        p = tp / len(learned) if learned else 0.0
        r = tp / len(truth) if truth else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        ls = {(min(a, b), max(a, b)) for a, b in learned}
        ts = {(min(a, b), max(a, b)) for a, b in truth}
        stp = len(ls & ts)
        shd = len(truth - learned) + len(learned - truth) + \
              len({(a, b) for a, b in learned if (b, a) in truth and (a, b) not in truth})
        return {"directed_f1": round(f1, 4), "directed_precision": round(p, 4),
                "directed_recall": round(r, 4), "shd": shd,
                "n_learned": len(learned), "n_true": len(truth)}

    res = m(edges, GROUND_TRUTH)
    print(f"NOTEARS: dirF1={res['directed_f1']} SHD={res['shd']} "
          f"P={res['directed_precision']} R={res['directed_recall']} "
          f"edges={res['n_learned']}")

    payload = {
        "dataset": "Sachs 2005 - NOTEARS experiment",
        "n_rows": int(n), "lambda": LAMBDA,
        "ground_truth_n_edges": len(GROUND_TRUTH),
        "notears": {**res, "edges": sorted([list(e) for e in edges])},
        "notes": ["NOTEARS continuous optimization, different paradigm from PC",
                  "lambda fixed a priori (0.01), threshold 1e-3",
                  "ground truth used only for reporting"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
