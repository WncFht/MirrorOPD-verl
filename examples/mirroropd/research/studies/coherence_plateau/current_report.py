# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Current baseline only. Follow fixed locations across all saved updates and separately score own answers."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ANCHORS = (16, 32, 80, 160, 320, 640, 960)
ROLES = ["format", "discourse", "content", "all"]


def saved(folder):
    d = json.loads((folder.parents[1] / "plateau_dynamics/results.json").read_bytes())["qwen_timeseries_frozen"]
    rows = []
    for name, metrics in d["checkpoints"].items():
        if not name.startswith(("rkl-u", "fkl-u")):
            continue
        obj, u = name.split("-u")
        assert metrics["total_tokens"] == 95874
        for axis in ["rkl", "fkl"]:
            for label, entry in metrics["matrix_G_x_D_" + axis].items():
                g, di = label.split("|")
                rows.append(
                    dict(
                        arm=obj,
                        step=int(u),
                        axis=axis,
                        G=int(g[1]),
                        D=int(di[1]),
                        n=entry["count"],
                        tok_pct=100 * entry["count"] / 95874,
                        rkl_pct=entry["rkl_pct"],
                        fkl_pct=entry["fkl_pct"],
                        tv_pct=entry["tv_pct"],
                        mean_rkl=entry["mean_rkl"],
                        mean_fkl=entry["mean_fkl"],
                    )
                )
    tab = pd.DataFrame(rows)
    assert len(tab) == 560 and tab.groupby(["arm", "step", "axis"]).n.sum().eq(95874).all()
    tab.to_csv(folder / "current_legacy.csv", index=False)
    return tab


def collect(folder):
    original = saved(folder)
    initial = dict(np.load(folder / "initial.npz"))
    assert len(initial["rkl"]) == 95874
    records = []
    transitions = []
    for bank in ["fixed", "own"]:
        for arm in ["rkl", "fkl"]:
            prev = {}
            for u in [0, *range(16, 961, 16)] if bank == "fixed" else ANCHORS:
                raw = folder / (("" if bank == "fixed" else "own-") + f"{arm}-{u}.npz")
                v = dict(np.load(raw)) if u else initial
                ref = initial if bank == "fixed" else v
                if bank == "fixed":
                    assert initial["digest"] == v["digest"]
                elif u == 320 and arm == "rkl":
                    assert v["digest"] == initial["digest"]
                n = len(v["rkl"])
                assert len(ref["token"]) == n and len(np.unique(ref["q"])) == 64
                m = {k: v[k] for k in ["rkl", "fkl", "r_l1", "f_l1"]}
                m["tv"] = v["f_l1"] * 0.5
                for axis in ["rkl", "fkl"]:
                    base = (initial[axis] if bank == "fixed" else v[axis[0] + "0"]) >= 0.5
                    high = v[axis] >= 0.5
                    d = np.where(base, np.where(high, 2, 1), np.where(high, 3, 0))
                    group = v["geometry"].astype(int) * 4 + d
                    if bank == "fixed":
                        if u:
                            pre, always, ever = prev[axis]
                            cross = pre * 20 + group
                            counts = np.bincount(cross, minlength=400).reshape(20, 20)
                            for i, j in zip(*np.nonzero(counts), strict=True):
                                transitions.append(
                                    dict(
                                        arm=arm,
                                        axis=axis,
                                        step=u,
                                        from_step=u - 16,
                                        from_G=i // 4,
                                        from_D=i % 4,
                                        to_G=j // 4,
                                        to_D=j % 4,
                                        n=counts[i, j],
                                        fraction_from=counts[i, j] / counts[i].sum(),
                                        fraction_to=counts[i, j] / counts[:, j].sum(),
                                    )
                                )
                        else:
                            always = base
                            ever = base
                        always = always & high
                        flags = dict(always_high=always, reentered=(d == 2) & ~always, first_high=(d == 3) & ~ever)
                        prev[axis] = group, always, ever | high
                    else:
                        flags = {}
                    vals = dict(**m, **flags, same_top=v["same"], cos=v["cos"])
                    code = group * 3 + ref["role"]
                    cnt = np.bincount(code, minlength=60).reshape(20, 3)
                    assert cnt.sum() == n and cnt[2:4].sum() == 0
                    totals = {k: np.bincount(code, weights=x, minlength=60).reshape(20, 3) for k, x in vals.items()}
                    for role in range(4):

                        def summarize(a, role=role):
                            return a[:, role] if role < 3 else a.sum(1)

                        size = summarize(cnt)
                        table = {key: summarize(t) for key, t in totals.items()}
                        for j, count in enumerate(size):
                            row = dict(
                                arm=arm,
                                bank=bank,
                                step=u,
                                axis=axis,
                                G=j // 4,
                                D=j % 4,
                                role=ROLES[role],
                                positions=n,
                                n=count,
                                tok_pct=count * 100 / n,
                            )
                            for k in m:
                                row[k + "_pct"] = 100 * table[k][j] / totals[k].sum()
                            for k in [*m, "same_top", "cos"]:
                                row["mean_" + k] = table[k][j] / count if count else np.nan
                            for k in flags:
                                row[k] = int(table[k][j])
                            records.append(row)
    table = pd.DataFrame(records)
    assert len(table) == (61 + 7) * 2 * 2 * 4 * 20
    view = table[table.role == "all"]
    for k in ["tok_pct", "rkl_pct", "fkl_pct", "r_l1_pct", "f_l1_pct"]:
        np.testing.assert_allclose(view.groupby(["arm", "step", "axis", "bank"])[k].sum(), 100, atol=1e-6)
    fixed = view[view.bank == "fixed"]
    check = fixed.merge(original, on=["arm", "step", "axis", "G", "D"], suffixes=("_new", "_old"), validate="1:1")
    assert len(check) == len(original)
    for k in ["n", "tok_pct", "rkl_pct", "fkl_pct"]:
        print(k, "max diff", np.max(abs(check[k + "_new"] - check[k + "_old"])))
    check.to_csv(folder / "comparison.csv", index=False)
    table.round(8).to_csv(folder / "current_roles.csv", index=False)
    fixed.round(8).to_csv(folder / "current_fixed.csv", index=False)
    view[view.bank == "own"].round(8).to_csv(folder / "current_own.csv", index=False)
    pd.DataFrame(transitions).round(8).to_csv(folder / "current_transitions.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--legacy", action="store_true")
    a = p.parse_args()
    if a.legacy:
        saved(a.folder)
    else:
        collect(a.folder)
