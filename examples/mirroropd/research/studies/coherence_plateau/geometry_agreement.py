# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Opposite top-coordinate pressure when teacher and student choose the same word."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def run(root):
    keys = dict(np.load(root / "keys.npz"))
    fam = keys["family"]
    w = np.array([1 / (4 * (fam == k).sum() * length) for k, length in zip(fam, keys["length"], strict=True)])[
        keys["seq"]
    ]
    q = keys["q"][keys["seq"]]
    rows = []
    outcomes = []
    for family in ["rkl", "fkl"]:
        y = np.load(root / (family + "-u960.npy"), mmap_mode="r")
        for step in [0, 128, 400, 960]:
            x = np.load(root / ("initial.npy" if step == 0 else f"{family}-u{step:03}.npy"), mmap_mode="r")
            lp = x["p_top1_logp"].astype(float)
            lq = x["p_top1_logq"].astype(float)
            gr = np.exp(lp) * (lp - lq - x["rkl"])
            gf = np.exp(lp) - np.exp(lq)
            for group in [2, 3]:
                same = (x["g"] == group) & (x["top1_same"] > 0.5)
                for threshold in [0, 0.001, 0.01, 0.05]:
                    opposed = (gf > threshold) & (gr < -threshold)
                    hit = same & opposed
                    common = dict(family=family, step=step, group=group, threshold=threshold)
                    rows.append(
                        dict(
                            **common,
                            n=int(hit.sum()),
                            eligible=int(same.sum()),
                            pooled=hit.sum() / same.sum(),
                            share=w[hit].sum(),
                            balanced=w[hit].sum() / w[same].sum(),
                            r_grad_share=x["r_l1"][hit].sum(dtype=float) / x["r_l1"].sum(dtype=float),
                            f_grad_share=x["f_l1"][hit].sum(dtype=float) / x["f_l1"].sum(dtype=float),
                        )
                    )
                    if threshold != 0.01 or step == 960:
                        continue
                    for yes in [True, False]:
                        m = same & (opposed == yes)
                        t = w[m]
                        a = x[m]
                        b = y[m]
                        record = dict(
                            **common,
                            opposed=yes,
                            positions=int(m.sum()),
                            share=t.sum(),
                            tv=np.average(a["tv"], weights=t),
                            rkl=np.average(a["rkl"], weights=t),
                            fkl=np.average(a["fkl"], weights=t),
                        )
                        series = dict(
                            dtv=a["tv"] - b["tv"],
                            dr=a["rkl"] - b["rkl"],
                            df=a["fkl"] - b["fkl"],
                            p_down=b["q_top1_logp"] < a["q_top1_logp"],
                            lose_top=b["top1_same"] < 0.5,
                        )
                        weights = np.bincount(q[m], weights=t, minlength=30)
                        boot = np.random.default_rng(20261216).multinomial(30, np.full(30, 1 / 30), 5000)
                        for k, v in series.items():
                            table = np.bincount(q[m], weights=t * v, minlength=30)
                            record[k] = table.sum() / weights.sum()
                            record[k + "_lo"], record[k + "_hi"] = np.quantile(
                                (boot @ table) / (boot @ weights), [0.025, 0.975]
                            )
                        outcomes.append(record)
            print(family, step, flush=True)
    pd.DataFrame(rows).to_csv(root / "agreement.csv", index=False)
    pd.DataFrame(outcomes).to_csv(root / "agreement_follow.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    run(p.parse_args().folder)
