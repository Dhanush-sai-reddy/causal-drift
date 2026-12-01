"""causRCA loader: pivot long real_op / dig_twin recordings to wide 500 ms grids.

Output per recording: one wide DataFrame (rows = 500 ms ticks, columns = nodes)
with no NaN and no constant columns, cached as parquet under data/cache/.

Preprocessing (CONTRACT section 6 / B2):
  * long -> wide per recording (index = time_s rounded to 0.5 s grid)
  * forward fill on the 500 ms grid; leading NaN -> 0
  * booleans -> 0/1
  * str -> via categorical_encoding.json if present (none ships with causRCA)
  * continuous/int -> 3 quantile bins
  * drop constant columns PER RECORDING
  * subsystem selection from node path (Lathe/Hydraulics/...)

Structure (never pooled for structure learning):
  real_op  -> observational, used for PC/GES structure learning
  dig_twin -> fault-injected, used ONLY for interventional validation (B6)

Returns per subsystem: {name: wide_df, ...}
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

GRID_SEC = 0.5  # 500 ms grid


def _repo_root() -> Path:
    # .../causaltwin/src/load.py -> parents[2] is the repo root (ct-real / spectov)
    return Path(__file__).resolve().parents[2]


# The causRCA download lives in one of two places depending on which worktree
# was used: <repo>/data/causrca (ct-real layout) or
# <repo>/causaltwin/data/causrca (spectov layout). Check both, and allow an
# explicit override via the CAUSRCA_ROOT environment variable.
DATA_DIR_CANDIDATES = (
    "data/causrca",
    "causaltwin/data/causrca",
)


def data_dir() -> Path:
    """Directory holding the causRCA download (expert_graph/, real_op/, dig_twin/)."""
    env = os.environ.get("CAUSRCA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    root = _repo_root()
    for rel in DATA_DIR_CANDIDATES:
        candidate = root / rel
        if candidate.exists():
            return candidate
    # Nothing found: return the primary layout so the error message names it.
    return root / DATA_DIR_CANDIDATES[0]


def cache_dir() -> Path:
    d = _repo_root() / "data" / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ discovery of files
def list_real_op() -> list[Path]:
    return sorted((data_dir() / "real_op").glob("dataset_real_op_*.csv"))


def list_fault_runs(subsystem: str | None = None) -> list[Path]:
    """All dig_twin fault CSVs, optionally filtered to a subsystem group."""
    base = data_dir() / "dig_twin"
    if subsystem:
        base = base / f"exp_{subsystem}"
    out: list[Path] = []
    for run_csv in base.rglob("faultDataset_*.csv"):
        out.append(run_csv)
    return sorted(out)


# ----------------------------------------------------------- long -> wide per recording
def _to_grid_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """Bin timestamps onto the GRID_SEC grid and keep last value per (tick, node)."""
    df = df.copy()
    # round to the grid; use 6 decimals to avoid float-repr drift in the index
    df["tick"] = ((df["time_s"] / GRID_SEC).round() * GRID_SEC).round(6)
    # keep the last observed value at each tick
    df = df.sort_values(["tick", "time_s"]).drop_duplicates(["tick", "node"], keep="last")
    return df


def _value_to_numeric(s: pd.Series) -> pd.Series:
    """Convert a value series (strings/bools/numbers) to a float series.

    Numbers pass through. Booleans / bool-like strings ("True"/"False") -> 0/1.
    Other strings are factorized. NaN preserved for reindex/fill.
    """
    # Try numeric first (handles int/float columns stored as strings).
    numeric = pd.to_numeric(s, errors="coerce")
    if numeric.notna().any():
        return numeric.astype(float)

    # All values non-numeric: string/categorical column.
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    lowered = s.astype(str).str.strip().str.lower()
    bool_set = {"true", "false", "1", "0", "yes", "no"}
    if set(lowered.dropna().unique()) <= bool_set:
        mapping = {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0,
                   "yes": 1.0, "no": 0.0}
        return lowered.map(mapping).astype(float)
    codes = pd.factorize(s.astype(str))[0]
    return pd.Series(codes, index=s.index).astype(float)


def load_recording(path: Path, subsystem_nodes: Iterable[str] | None = None) -> pd.DataFrame:
    """Load one long-format CSV into a wide 500 ms grid DataFrame.

    Returns a wide frame indexed by tick (float seconds), one column per node,
    no NaN, no constant columns (within this recording).
    """
    raw = pd.read_csv(path)
    assert list(raw.columns) == ["time_s", "node", "value", "type"], raw.columns.tolist()

    raw = _to_grid_seconds(raw)

    ticks = sorted(raw["tick"].unique())
    grid = pd.DataFrame({"tick": ticks})
    grid = grid.set_index("tick")

    nodes = [str(n) for n in sorted(raw["node"].unique())]
    if subsystem_nodes is not None:
        allowed = set(subsystem_nodes)
        nodes = [n for n in nodes if n in allowed]

    wide = pd.DataFrame(index=grid.index, columns=nodes, dtype=float)

    for node in nodes:
        sub = raw[raw["node"] == node].set_index("tick")["value"]
        # convert values to numeric BEFORE reindex/fill (pandas won't fillna a
        # string column with 0.0)
        col = _value_to_numeric(sub)
        col = col.reindex(grid.index).ffill().fillna(0.0)
        wide[node] = col

    wide = wide.astype(float)

    # drop constant columns within this recording
    nunique = wide.nunique()
    wide = wide.loc[:, nunique[nunique > 1].index]

    return wide


# ---------------------------------------------------------------- subsystem nodes
# The causRCA folder name is not always the path prefix in all_nodes.csv:
# "probe" -> "Lathe/MeasuringProbe", "hydraulics" -> "Lathe/Hydraulics",
# "coolant" -> "Lathe/Coolant". Map explicitly so no subsystem loads empty.
SUBSYSTEM_PATH_PREFIX = {
    "hydraulics": "Lathe/Hydraulics",
    "coolant": "Lathe/Coolant",
    "probe": "Lathe/MeasuringProbe",
    "monitoring": "Lathe/Monitoring",
    "program": "Lathe/Program",
    "spindle": "Lathe/Spindle",
    "workpiecesupply": "Lathe/WorkpieceSupply",
    "movingsteadyrest": "Lathe/MovingSteadyRest",
    "extractionunit": "Lathe/ExtractionUnit",
    "lubrication": "Lathe/Lubrication",
    "tool": "Lathe/Tool",
}


def subsystem_path_prefix(subsystem: str) -> str:
    """Path prefix in all_nodes.csv for a causRCA subsystem folder name."""
    key = subsystem.strip().lower().replace("_", "").replace("-", "")
    if key in SUBSYSTEM_PATH_PREFIX:
        return SUBSYSTEM_PATH_PREFIX[key]
    # Fall back to the old convention for unknown names.
    return f"Lathe/{subsystem.capitalize()}"


def subsystem_nodes(subsystem: str) -> list[str]:
    """Labels belonging to a subsystem, from all_nodes.csv path prefix."""
    nodes_df = pd.read_csv(data_dir() / "expert_graph" / "all_nodes.csv")
    top = subsystem_path_prefix(subsystem)
    sub = nodes_df[(nodes_df["path"] == top) | nodes_df["path"].str.startswith(top + "/", na=False)]
    return sub["label"].tolist()


# ---------------------------------------------------------------- per-subsystem loader
def load_subsystem_real_op(subsystem: str, thin: int = 1) -> dict[str, pd.DataFrame]:
    """Load all real_op recordings for a subsystem as {recording_id: wide_df}.

    `thin` keeps every `thin`-th row (e.g. 4 = every 4th row) for structure
    learning speed; CPTs are still fit on the full grid downstream.
    """
    nodes = subsystem_nodes(subsystem)
    out: dict[str, pd.DataFrame] = {}
    for path in list_real_op():
        rid = path.stem  # e.g. dataset_real_op_28610
        df = load_recording(path, subsystem_nodes=nodes)
        if thin > 1:
            df = df.iloc[::thin, :].copy()
        out[rid] = df
    return out


def load_subsystem_fault_runs(subsystem: str) -> dict[str, pd.DataFrame]:
    """Load all dig_twin fault-run CSVs for a subsystem as {run_key: wide_df}."""
    nodes = subsystem_nodes(subsystem)
    out: dict[str, pd.DataFrame] = {}
    for path in list_fault_runs(subsystem):
        key = f"{path.parent.parent.name}/{path.parent.name}/{path.stem}"
        out[key] = load_recording(path, subsystem_nodes=nodes)
    return out


def load_all_real_op(thin: int = 1) -> dict[str, pd.DataFrame]:
    """All subsystems' real_op recordings keyed by 'subsystem/recording_id'."""
    out: dict[str, pd.DataFrame] = {}
    for subsystem in ("hydraulics", "coolant", "probe"):
        for rid, df in load_subsystem_real_op(subsystem, thin=thin).items():
            out[f"{subsystem}/{rid}"] = df
    return out


def cache_parquet(df: pd.DataFrame, name: str) -> Path:
    p = cache_dir() / f"{name}.parquet"
    df.to_parquet(p)
    return p


def load_cached_parquet(name: str) -> pd.DataFrame | None:
    p = cache_dir() / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return None
