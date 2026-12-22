# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Question-conditioned test of unchanged timing within correct trajectories."""

import numpy as np
import pandas as pd
from comparisons import estimate
from curves import arr, blocks, end, math, out


def run():
    designs = {
        "novR": [
            ("J480", "P480"),
            ("J480", "init"),
            ("P480", "init"),
            ("J480", "J144"),
            ("P480", "P144"),
            ("Jteacher", "Pteacher"),
        ],
        "online640": [
            (a + "-" + s, b + "-" + t)
            for a, b, s, t in [
                ("J", "P", "S", "S"),
                ("J", "P", "S0", "S0"),
                ("J", "P", "T", "T"),
                ("J", "J", "S", "T"),
                ("P", "P", "S", "T"),
                ("Q_Q", "Q_Q", "S", "T"),
            ]
        ],
        "sftMi": [
            ("E93-outer-020", "E91-outer-020"),
            ("E93-outer-020", "E93-initial"),
            ("E91-outer-020", "E91-initial"),
        ],
        "baseMi": [("E72-outer-020", "E73-outer-020"), ("E72-outer-020", "E72-initial")],
        "q32": [
            ("C7", "R"),
            ("S7", "C7"),
            ("S4r1", "R"),
            ("R", "init2"),
            ("F", "init2"),
            ("S7", "init2"),
            ("C7", "init2"),
            ("F", "R"),
            ("TtoC", "TtoT"),
            ("oldR", "R"),
            ("init2", "init"),
            ("topd-eta0p1-u480", "topd-eta0p1-u160"),
        ],
        "qwen3": [(f"qwen4bi-{arm}-full-b256-r16-u960", f"qwen4bi-{arm}-full-b256-r16-u160") for arm in ["rkl", "fkl"]],
    }
    results = []
    interactions = {}
    for panel, pairs in designs.items():
        bank = {}
        for task, m, n, f in blocks(panel, {v for pair in pairs for v in pair}):
            if task not in math or n < 2:
                continue
            bank[task, m] = (arr(f, "length", n), arr(f, "original", n).astype(int) * (arr(f, "reason", n) == "stop"))
        for group, ts in (
            [("Contest2", math[1:3]), ("Math3", math[:3])]
            if panel in ["novR", "qwen3"]
            else [("Contest4", math[1:])] + ([("Math5", math)] if panel in ["online640", "q32"] else [])
        ):
            for a, b in pairs:
                parts = []
                for task in ts:
                    sa, x = bank[task, a]
                    sb, y = bank[task, b]
                    n = x.shape[1]

                    def prod(u, v, n=n):
                        return (u.sum(1) * v.sum(1) - (u * v).sum(1)) / (n * (n - 1))

                    w = prod(x, y)
                    left = [prod(x * (sa <= k * 1024), y) for k in (4, 8, 12, 16)]
                    right = [prod(x, y * (sb <= k * 1024)) for k in (4, 8, 12, 16)]
                    raw = [(x * (sa <= k * 1024) - y * (sb <= k * 1024)).mean(1) for k in (4, 8, 12, 16)]
                    parts.append(np.column_stack([w, *left, *right, *raw]))
                c, _, _, sim = estimate(parts)
                if c[0] == 0:
                    continue
                value = (c[1:5] - c[5:9]) / c[0] * 100
                reps = (sim[:, 1:5] - sim[:, 5:9]) / sim[:, :1] * 100
                width = np.quantile(abs(reps - value).max(axis=1), 0.95)
                for i, cap in enumerate([4, 8, 12, 16]):
                    lo, hi = np.quantile(reps[:, i], [0.025, 0.975])
                    timing = c[i + 1] - c[i + 5]
                    diff = sim[:, i + 1] - sim[:, i + 5]
                    tl, th = 100 * np.quantile(diff, [0.025, 0.975])
                    rl, rh = 100 * np.quantile(sim[:, i + 9] - diff, [0.025, 0.975])
                    if panel == "online640" and a.startswith("J-") and b.startswith("P-"):
                        ub = 100 * (sim[:, i + 9] - diff)
                        interactions[group, a[2:], cap] = (
                            100 * timing,
                            100 * diff,
                            100 * (c[i + 9] - timing),
                            ub,
                            value[i],
                            reps[:, i],
                        )
                    results.append(
                        dict(
                            gap=100 * c[i + 9],
                            timing=100 * timing,
                            tlo=tl,
                            thi=th,
                            single=100 * (c[i + 9] - timing),
                            slo=rl,
                            shi=rh,
                            panel=panel,
                            group=group,
                            contrast=a + " vs " + b,
                            cap=cap,
                            end=end(panel, ts[0]),
                            joint_success=c[0] * 100,
                            early_A=100 * c[i + 1] / c[0],
                            early_B=100 * c[i + 5] / c[0],
                            effect=value[i],
                            lo=lo,
                            hi=hi,
                            band_lo=value[i] - width,
                            band_hi=value[i] + width,
                        )
                    )
    cross = []
    for (group, arm, cap), v in interactions.items():
        if arm == "T":
            continue
        other = interactions[group, "T", cap]
        for j, metric in enumerate(["timing", "single", "normalized"]):
            diff = v[2 * j + 1] - other[2 * j + 1]
            lo, hi = np.quantile(diff, [0.025, 0.975])
            cross.append(
                dict(
                    group=group,
                    source=arm,
                    reference="T",
                    metric=metric,
                    cap=cap,
                    delta=v[2 * j] - other[2 * j],
                    lo=lo,
                    hi=hi,
                )
            )
    pd.DataFrame(cross).to_csv(out / "interactions.csv", index=False)
    pd.DataFrame(results).to_csv(out / "invariance.csv", index=False)


if __name__ == "__main__":
    run()
