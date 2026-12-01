"""Tests for the causRCA loader (src/load.py).

Per CONTRACT B2: loader returns no NaN and no constant columns per recording.
"""
from __future__ import annotations

import pandas as pd

from src import load


def test_loader_returns_no_nan_and_no_constant_columns():
    """Every hydraulics recording: wide grid, no NaN, no constant columns."""
    dfs = load.load_subsystem_real_op("hydraulics", thin=1)
    assert len(dfs) == 170, f"expected 170 hydraulics recordings, got {len(dfs)}"
    for rid, df in dfs.items():
        assert not df.isna().any().any(), f"{rid}: has NaN"
        nunique = df.nunique()
        nonconst = nunique[nunique > 1]
        assert len(nonconst) == len(df.columns), (
            f"{rid}: constant columns present: {set(df.columns) - set(nonconst.index)}"
        )
        # index is the 500 ms grid (float seconds)
        assert isinstance(df.index, pd.Index)
        assert df.index[0] == 0.0


def test_subsystem_nodes_match_readme():
    """Hydraulics has 17 nodes per the dataset README."""
    nodes = load.subsystem_nodes("hydraulics")
    assert len(nodes) == 17, f"expected 17 hydraulics nodes, got {len(nodes)}"
    assert "Hyd_A_700202" in nodes
    assert "Hyd_Pressure" in nodes


def test_load_all_real_op():
    out = load.load_all_real_op(thin=4)
    assert len(out) == 170 * 3, f"expected 510, got {len(out)}"
    for key, df in out.items():
        assert not df.isna().any().any(), f"{key}: has NaN"
