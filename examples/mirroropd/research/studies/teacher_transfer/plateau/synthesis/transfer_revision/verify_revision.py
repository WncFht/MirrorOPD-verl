# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-check final numbers against the frozen archive and recompute independent identities."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def verify(root):
    inp = root / "input"
    tables = root / "tables"
    z = pd.read_csv(tables / "joined.csv").set_index(["pair", "source"])
    assert z.index.is_unique and len(z) == 18
    assert len(pd.read_csv(inp / "prefix-files.csv")) == 216
    assert len(pd.read_csv(inp / "task-files.csv")) == 36
    for c in ["win", "fast", "win4", "fast4", "W", "late", "Q"]:
        assert z[c].between(0, 100).all()
    assert np.allclose(z.late, z.W * z.Q / 100)
    assert np.allclose(z.win - z.fast, z.late)
    assert np.allclose(z.win4 - z.fast4, z.late4)
    ix = pd.read_csv(tables / "interaction.csv").query("u==640 and arm=='S'").set_index("metric")
    for k, target in [("late4", 11.46666666667), ("late", 10.19)]:
        delta = z[k].unstack()["S"] - z[k].unstack()["T"]
        assert np.isclose(delta.P - delta.J, target) and np.isclose(ix.loc[k, "est"], target)
        assert ix.loc[k, "sim_lo"] > 0
    arms = pd.read_csv(tables / "selection.csv").query("rule=='T80'").set_index("pair")
    assert arms.winner.to_dict() == {"J": "S", "P": "PM", "Q": "T"}
    assert np.allclose(arms.loc[["P", "Q"], "est"], [-5.83, -8.87], atol=0.005)
    score = pd.read_csv(inp / "taskpanel.csv.gz")
    d = score.query("pair=='P' and u==640").copy()
    d["wrong_full"] = d.reason.eq("stop") * (1 - d.grade) * 100
    a = d.groupby(["source", "ds"]).wrong_full.mean().groupby(level=0).mean()
    assert np.isclose(a.S - a["T"], 21.03, atol=0.005)
    assert score.groupby(["pair", "u", "id"]).ds.nunique().max() == 1
    stats = (
        pd.read_csv(tables / "handoff.csv")
        .query("subset=='all' and outcome=='Y'")
        .pivot(index="panel", columns="metric", values="est")
    )
    assert np.allclose(stats.diagonal, stats.writer + stats.solver)
    assert np.allclose(stats.loc[["FKL", "RKL"], "solver"], [3.7644643, 6.42898698])
    grades = pd.read_csv(inp / "stop-grades.csv")
    assert grades.grade.value_counts().to_dict() == {1: 10455, 0: 4381}
    with np.load(inp / "hazards.npz") as data:
        assert data["hazards"].shape == (21383576, 4)
        assert len(data["offset"]) == 3297 and len(data["seed"]) == 1648
        assert np.all(np.diff(data["offset"]) > 0)
    assert np.isclose(pd.read_csv(tables / "stop_bound_paths.csv.gz").undefined.max(), 0)
    x = pd.read_csv(tables / "oracle.csv", dtype={"cut": str}).query("cut=='8192'").set_index("metric").est
    assert 0 <= x.mix - x.mix_floor < 0.001
    assert np.isclose(x.CC_low - x.mix, x.mix_gap)
    g = pd.read_csv(tables / "oracle_grid.csv")
    assert len(g) == 15
    g8 = g.query("cut==8192").set_index("metric")
    assert np.isclose(g8.loc["mix_gap", "est"], 9.1558939876)
    assert g8.loc["odds10_gap", "grid_lower"] > 0
    assert g8.loc["odds100_gap", "grid_lower"] < 0 and g8.loc["suppress_gap", "grid_lower"] < 0
    assert (g.grid_lower < g.est).all() and (g.grid_upper > g.est).all()
    paths = pd.read_csv(tables / "oracle_paths.csv.gz")
    assert (paths.mix >= paths.mix_floor - 1e-10).all()
    assert (paths.mix >= paths.SC_low - 1e-10).all()
    assert (paths.mix >= paths.SS_low - 1e-10).all()
    assert (paths.suppress >= paths.mix - 1e-10).all()
    print("Verified panel sizes, late gains, selections, solver effects, grades, support and oracle bounds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    verify(parser.parse_args().root)
