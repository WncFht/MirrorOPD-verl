# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Match same-choice G3 by current difficulty on the identical answer, then read future checkpoints."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compare(x, cols, fields):
    indexed = x.groupby([*cols, "opposed"], sort=False, observed=True)
    m = indexed[fields].mean()
    n = indexed.size().unstack(-1)
    overlap = n.dropna()
    if overlap.empty:
        return None
    gap = m.xs(True, level=-1).loc[overlap.index] - m.xs(False, level=-1).loc[overlap.index]
    mass = overlap.min(axis=1)
    signals = gap.mul(mass, axis=0).groupby(level="q").sum()
    by_q = signals.div(mass.groupby(level="q").sum(), axis=0)
    info = dict(paired_mass=int(mass.sum()), n=int(x.opposed.sum()), q=len(by_q), cells=len(overlap))
    rng = np.random.default_rng(20261216)
    boot = rng.multinomial(len(by_q), np.ones(len(by_q)) / len(by_q), 5000) @ by_q.to_numpy() / len(by_q)
    for j, k in enumerate(fields):
        info[k] = by_q[k].mean()
        info[k + "_lo"], info[k + "_hi"] = np.quantile(boot[:, j], [0.025, 0.975])
    return info


def run(root):
    keys = dict(np.load(root / "keys.npz"))
    seq = keys["seq"]
    q = keys["q"][seq]
    role = np.load(root / "role.npy")[keys["token"]]
    rows = []
    for obj in ["rkl", "fkl"]:
        future = np.load(root / f"{obj}-u960.npy", mmap_mode="r")
        for start in [0, 128, 400]:
            source = "initial" if not start else f"{obj}-u{start:03}"
            x = np.load(root / f"{source}.npy", mmap_mode="r")
            use = (x["g"] == 3) & (x["top1_same"] > 0.5)
            a, b = x[use], future[use]
            lp, lq = a["p_top1_logp"].astype(float), a["p_top1_logq"].astype(float)
            p, t = np.exp(lp), np.exp(lq)
            gr = p * (lp - lq - a["rkl"])
            gf = p - t
            d = pd.DataFrame(
                dict(
                    q=q[use],
                    seq=seq[use],
                    role=role[use],
                    pos=keys["position"][use] // 2048,
                    tv=a["tv"],
                    r=a["rkl"],
                    f=a["fkl"],
                    qmax=t,
                    pmax=p,
                    rtv=a["tv"] - b["tv"],
                    dr=a["rkl"] - b["rkl"],
                    df=a["fkl"] - b["fkl"],
                    stay=b["top1_same"],
                    r_l1=a["r_l1"],
                )
            )
            d["tv_bin"] = np.floor(d.tv / 0.05)
            d["q_bin"] = np.floor(t / 0.10)
            d["r_bin"] = np.floor(np.log(d.r.clip(lower=1e-6)) / np.log(1.6))
            d["f_bin"] = np.floor(np.log(d.f.clip(lower=1e-6)) / np.log(1.6))
            fields = ["tv", "qmax", "pmax", "r", "f", "r_l1", "rtv", "dr", "df", "stay"]
            if not start:
                e = np.load(root / "fkl-u960.npy", mmap_mode="r")[use]
                c = np.load(root / "rkl-u960.npy", mmap_mode="r")[use]
                d["fkl_arm_minus_rkl_arm_tv_gain"] = c["tv"] - e["tv"]
                fields.append("fkl_arm_minus_rkl_arm_tv_gain")
            for threshold in [0.001, 0.01, 0.05]:
                d["opposed"] = (gf > threshold) & (gr < -threshold)
                for label, cols in [
                    ("same_answer", ["q", "seq", "role", "tv_bin"]),
                    ("difficulty", ["q", "seq", "role", "tv_bin", "q_bin", "r_bin"]),
                    ("dual", ["q", "seq", "role", "tv_bin", "q_bin", "r_bin", "f_bin", "pos"]),
                ]:
                    info = compare(d, cols, fields)
                    if info:
                        rows.append(dict(obj=obj, start=start, threshold=threshold, matching=label, **info))
            print(obj, start, flush=True)
    pd.DataFrame(rows).to_csv(root / "agreement_matched.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    run(p.parse_args().folder)
