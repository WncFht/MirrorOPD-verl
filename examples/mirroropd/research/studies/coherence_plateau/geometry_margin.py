# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""For distinct argmaxes, project R/F logit gradients onto the teacher-vs-student log-odds gap."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["reverse", "weak", "toward"]
STEPS = [0, 16, 32, 64, 128, 240, 400, 560, 720, 880, 960]


def margins(x):
    # a=teacher choice, b=student choice; d(log(p_a/p_b))/d eta = g_b - g_a.
    a = x["q_top1_logp"].astype(float)
    c = x["q_top1_logq"].astype(float)
    b = x["p_top1_logp"].astype(float)
    d = x["p_top1_logq"].astype(float)
    loss = x["rkl"]
    gr = np.exp(b) * (b - d - loss) - np.exp(a) * (a - c - loss)
    gf = np.exp(b) - np.exp(d) - np.exp(a) + np.exp(c)
    natural = (b - d) - (a - c)
    assert np.all(gf[x["top1_same"] == 0] >= -1e-6)
    assert np.all(natural[x["top1_same"] == 0] >= -1e-6)
    return gr, gf, natural


def run(root):
    keys = dict(np.load(root / "keys.npz"))
    seq = keys["seq"]
    bank = keys["family"]
    balance = np.array([1 / (4 * (bank == k).sum() * length) for k, length in zip(bank, keys["length"], strict=True)])[
        seq
    ]
    role = np.load(root / "role.npy")[keys["token"]]
    rows = []
    evolution = []
    for obj in ["rkl", "fkl"]:
        last = np.load(root / f"{obj}-u960.npy", mmap_mode="r")
        for step in STEPS:
            x = np.load(root / ("initial.npy" if step == 0 else f"{obj}-u{step:03}.npy"), mmap_mode="r")
            gr, gf, natural = margins(x)
            g = x["g"]
            eligible = x["top1_same"] == 0
            for geo in [0, 1, 2, 3, 4, -1]:
                use = eligible & (g == geo) if geo != -1 else eligible
                if not use.any():
                    continue
                group = f"G{geo}" if geo != -1 else "all"
                for setting, w in [("pooled", None), ("balanced", balance[use])]:

                    def avg(v, w=w, use=use):
                        return np.average(v[use], weights=w)

                    mass = avg(x["rkl"])
                    rows.append(
                        dict(
                            obj=obj,
                            step=step,
                            weight=setting,
                            group=group,
                            n=int(use.sum()),
                            r_wrong=avg(gr < 0),
                            r_negative01=avg(gr < -0.01),
                            r_small=avg(np.abs(gr) <= 0.01),
                            r_wrong_kl=avg(x["rkl"] * (gr < 0)) / max(mass, 1e-12),
                            f_wrong=avg(gf < -1e-6),
                            natural_wrong=avg(natural < -1e-6),
                        )
                    )
            if step not in [0, 128, 400]:
                continue
            buckets = np.select([gr < -0.01, gr > 0.01], [0, 2], default=1)
            fields = dict(
                tv=x["tv"],
                rkl=x["rkl"],
                fkl=x["fkl"],
                r_l1=x["r_l1"],
                f_l1=x["f_l1"],
                signed_r=gr,
                signed_f=gf,
                r_drop=x["rkl"] - last["rkl"],
                f_drop=x["fkl"] - last["fkl"],
                tv_drop=x["tv"] - last["tv"],
                fixed=last["top1_same"],
                toward=(last["q_top1_logp"] > x["q_top1_logp"]),
                sat=x["r_l1"] < 0.1,
            )
            for geo in [1, 3, 4]:
                for j, title in enumerate(LABELS):
                    for role_id in [-1, 0, 1, 2]:
                        mask = eligible & (g == geo) & (buckets == j)
                        if role_id >= 0:
                            mask &= role == role_id
                        if not mask.any():
                            continue
                        w = balance[mask]
                        evolution.append(
                            dict(
                                obj=obj,
                                step=step,
                                group=f"G{geo}",
                                direction=title,
                                role=role_id,
                                count=mask.sum(),
                                share=w.sum(),
                                **{k: np.average(v[mask], weights=w) for k, v in fields.items()},
                            )
                        )
            print(obj, step, flush=True)
    pd.DataFrame(rows).to_csv(root / "margin.csv", index=False)
    pd.DataFrame(evolution).to_csv(root / "margin_future.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    run(parser.parse_args().folder)
