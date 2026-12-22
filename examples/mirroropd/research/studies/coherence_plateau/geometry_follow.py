# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Follow frozen G bins over the same histories. Separate composition changes from local movement."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STEPS = [0, 16, 32, 64, 128, 240, 400, 560, 720, 880, 960]
NAMES = [
    "aligned",
    "sharp_miss_saturated",
    "sharp_miss_active",
    "same_sharp",
    "soft_same",
    "soft_disagree",
    "unsupported",
]
ROLES = ["format", "discourse", "content"]


def subgroups(x):
    g = x["g"]
    return np.select(
        [g == 0, (g == 1) & (x["r_l1"] < 0.1), g == 1, g == 2, (g == 3) & (x["top1_same"] > 0.5), g == 3],
        [0, 1, 2, 3, 4, 5],
        default=6,
    ).astype("i4")


def measures(x, y, track):
    up = x["tv"] - y["tv"]
    arc = np.sum([np.abs(b["tv"] - a["tv"]) for a, b in zip(track, track[1:], strict=False)], axis=0)
    h = np.stack([z["rkl"] >= 0.5 for z in track])
    stay = np.stack([z["g"] == x["g"] for z in track]).all(0)
    return dict(
        r=x["rkl"],
        f=x["fkl"],
        tv=x["tv"],
        r_grad=x["r_l1"],
        f_grad=x["f_l1"],
        r_end=y["rkl"],
        f_end=y["fkl"],
        tv_end=y["tv"],
        dr=x["rkl"] - y["rkl"],
        df=x["fkl"] - y["fkl"],
        dtv=up,
        positive=np.maximum(up, 0),
        negative=np.maximum(-up, 0),
        path=arc,
        improve=up > 0.01,
        harmed=up < -0.01,
        top_wrong=x["top1_same"] < 0.5,
        top_wrong_end=y["top1_same"] < 0.5,
        high_ever=h.any(0),
        high_always=h.all(0),
        high_end=h[-1],
        stay=stay,
        teacher_choice_prob=np.exp(x["q_top1_logp"]),
        teacher_choice_end=np.exp(y["q_top1_logp"]),
        teacher_on_student=np.exp(x["p_top1_logq"]),
        student_outside=x["p_C_0.8"],
        missed_teacher=x["q_A_0.8"],
        **{f"to_G{i}": y["g"] == i for i in range(5)},
    )


def reduce_groups(ids, values, labels, qid, weight, meta):
    n = len(labels)
    code = ids + qid * n

    def collect(v):
        return np.bincount(code, weights=v, minlength=30 * n).reshape(30, n)

    mass = collect(weight)
    count = np.bincount(ids, minlength=n)
    sums = {k: collect(v * weight) for k, v in values.items()}
    share = mass.sum(0) / mass.sum()
    boot = np.random.default_rng(20261216).multinomial(30, np.full(30, 1 / 30), 4000)
    rows = []
    for i, name in enumerate(labels):
        if count[i] == 0:
            continue
        row = dict(**meta, group=name, n=int(count[i]), questions=int((mass[:, i] > 0).sum()), share=share[i])
        for k, x in sums.items():
            row[k] = x[:, i].sum() / mass[:, i].sum()
            if k in ("dtv", "dr", "df", "negative", "positive", "r", "f", "r_grad", "f_grad", "r_end", "f_end"):
                row[k + "_mass"] = x[:, i].sum() / mass.sum()
            if k in ("dtv", "dr", "df"):
                d = boot @ mass[:, i]
                v = (boot @ x[:, i])[d > 0] / d[d > 0]
                row[k + "_lo"], row[k + "_hi"] = np.quantile(v, [0.025, 0.975])
        row["net_over_path"] = row["dtv"] / max(row["path"], 1e-12)
        rows.append(row)
    return rows


def census(root):
    old = root.parents[1] / "g1_g4_loss_evolution/results.json"
    if old.exists():
        d = json.loads(old.read_text())
        table = []
        for panel in ["probe_a", "probe_b"]:
            for model in d[panel]:
                for k, c in model["buckets"].items():
                    table.append(
                        dict(
                            panel=panel,
                            name=model.get("arm", model.get("label")),
                            step=model.get("step"),
                            tokens=model["tokens"],
                            group=k,
                            **{
                                v: c[v] for v in ["count", "frac_pct", "rkl", "fkl", "tv", "rkl_contrib", "fkl_contrib"]
                            },
                            mean_rkl=model["mean_rkl"],
                            mean_fkl=model["mean_fkl"],
                        )
                    )
        pd.DataFrame(table).to_csv(root / "legacy_arms.csv", index=False)
    meta = json.loads((root / "verified.json").read_text())
    keys = dict(np.load(root / "keys.npz"))
    role = np.load(root / "role.npy")[keys["token"]]
    assert role.max() == 2
    bank = keys["family"]
    q = keys["q"][keys["seq"]].astype("i4")
    fam = np.unique(bank)
    base = np.array(
        [1 / (len(fam) * (bank == k).sum() * length) for k, length in zip(bank, keys["length"], strict=True)]
    )
    balanced = base[keys["seq"]]
    np.testing.assert_allclose(np.bincount(q, balanced), 1 / 30)
    result = []
    dynamic = []
    for obj in ["rkl", "fkl"]:
        stages = {s: np.load(root / ("initial.npy" if s == 0 else f"{obj}-u{s:03}.npy"), mmap_mode="r") for s in STEPS}
        for s, v in stages.items():
            assert len(v) == meta["tokens"]
            for g in range(5):
                m = v["g"] == g
                dynamic.append(
                    dict(
                        obj=obj,
                        step=s,
                        group=f"G{g}",
                        share=m.mean(),
                        n=m.sum(),
                        **{
                            k + "_share": v[k][m].sum(dtype=float) / v[k].sum(dtype=float)
                            for k in ["rkl", "fkl", "r_l1", "f_l1", "tv"]
                        },
                    )
                )
        for start, end in [(0, 32), (0, 128), (0, 960), (32, 960), (128, 400), (128, 960), (400, 960), (720, 960)]:
            x, y = stages[start], stages[end]
            data = measures(x, y, [stages[u] for u in STEPS if start <= u <= end])
            ids = subgroups(x)
            labels = [f"G{g}" for g in range(5)]
            axes = [
                ("G", x["g"].astype("i4"), labels),
                ("sub", ids, NAMES),
                ("sub_role", ids * 3 + role, [a + "_" + b for a in NAMES for b in ROLES]),
            ]
            if start in (0, 128, 400) and end == 960:
                axes.extend(
                    [
                        (
                            "family_G",
                            x["g"].astype("i4") + 5 * np.searchsorted(fam, bank)[keys["seq"]],
                            [a + "_" + b for a in fam for b in labels],
                        ),
                        (
                            "G_start",
                            stages[0]["g"].astype("i4") * 5 + x["g"],
                            [a + "_" + b for a in labels for b in labels],
                        ),
                    ]
                )
            for weighting, w in [("balanced", balanced), ("pooled", np.ones(len(q)))]:
                for axis, index, names in axes:
                    info = dict(objective=obj, start=start, end=end, weight=weighting, axis=axis)
                    result.extend(reduce_groups(index, data, names, q, w, info))
            print(obj, start, end, flush=True)
    pd.DataFrame(dynamic).to_csv(root / "dynamic.csv", index=False)
    pd.DataFrame(result).to_csv(root / "frozen_groups.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    census(p.parse_args().folder)
