# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check a two-history OPD construction and simulate the exact time to a rank crossover."""

import argparse
from math import comb, exp, expm1, log, log1p
from pathlib import Path

import numpy as np
import pandas as pd


def logit(p):
    return log(p / (1 - p))


def inv(z):
    return 1 / (1 + exp(-z))


def predict(teacher, source, t, rare=0.005):
    d = 0.4 if teacher == "A" else 1 - rare
    if source == "current":
        d = 0.5
    q = (0.98, 0.40) if teacher == "A" else (0.78, 0.61)

    def prob(w, target):
        return inv(logit(0.1) - expm1(-w * t) * (logit(target) - logit(0.1)))

    early = prob(d, q[0]) / 2
    added = prob(1 - d, q[1]) / 2
    total = early + added
    return np.array([early, total, 1 - (1 - early) ** 4, 1 - (1 - total) ** 4, added])


def crossover(x):
    a = logit(0.40) - logit(0.1)
    b = logit(0.61) - logit(0.1)
    const = -log1p(-a / b)
    assert 0 < x < 0.6 * a / b
    lo = 0.0
    hi = const / x
    for _ in range(100):
        t = (lo + hi) / 2
        if -a * expm1(-0.6 * t) > -b * expm1(-x * t):
            lo = t
        else:
            hi = t
    return hi, const


def reuse_checks(output):
    """Verify the PGF for independent encounters and compare the two exposure budgets."""
    for n in [4, 16, 64]:
        for mu in [0.0, 0.002, 0.15, 0.9, 1.0]:
            for h in [0.1, 1.0, 5.0]:
                direct = sum(comb(n, i) * mu**i * (1 - mu) ** (n - i) * exp(-h * i) for i in range(n + 1))
                assert np.isclose(direct, (1 - mu + mu * exp(-h)) ** n, atol=1e-12)
    rows = []
    for label in ("updates", "responses"):
        for mu in [0.0005, 0.002, 0.01]:
            for eta in [0.1, 1.0, 8.0]:
                for b in [64, 256]:
                    for r in [1, 4, 8, 16, 32]:
                        u = 160 if label == "updates" else 2560 * r // b
                        n = b * u // r
                        residual = exp(n * log1p(mu * expm1(-eta * r / b)))
                        floor = exp(n * log1p(-mu))
                        assert floor <= residual + 1e-12
                        rows.append(
                            dict(
                                fixed=label,
                                visitation=mu,
                                eta=eta,
                                batch=b,
                                reuse=r,
                                updates=u,
                                fresh=n,
                                residual=residual,
                                unseen=floor,
                            )
                        )
    tab = pd.DataFrame(rows)
    for (label, _, _, _), g in tab.groupby(["fixed", "visitation", "eta", "batch"]):
        assert (np.diff(g.residual) * (1 if label == "updates" else -1) >= -1e-12).all()
    tab.to_csv(output / "reuse.csv", index=False)


def run(output):
    output.mkdir(exist_ok=True, parents=True)
    reuse_checks(output)
    rows = []
    for source in ["current", "teacher"]:
        for t in [0, 1, 2, 4, 6, 10, 16, 32, 64, 96, 128, 160, 256, 512, 1024, 4096]:
            a = predict("A", source, t)
            b = predict("B", source, t)
            gap = a - b
            if t == 4:
                assert gap[0] > 0 and gap[2] > 0
                assert (gap[1] < gap[0]) == (source == "current")
                assert (gap[3] < gap[2]) == (source == "current")
            assert abs(gap[1] - gap[0] - gap[4]) < 1e-12
            for key, record in [("A", a), ("B", b), ("gap", gap)]:
                rows.append([source, t, key, *record])
    y = pd.DataFrame(rows, columns=["source", "time", "policy", "early", "final", "early_p4", "final_p4", "late_only"])
    y.to_csv(output / "construction.csv", index=False)
    print(y.query("time==4").round(5).to_string(index=False))
    crosses = []
    for x in [0.25, 0.10, 0.05, 0.02, 0.01, 0.005, 0.001, 0.0001]:
        t, constant = crossover(x)
        crosses.append((x, t, x * t, constant))
        assert abs(predict("A", "teacher", t, x)[-1] - predict("B", "teacher", t, x)[-1]) < 1e-12
        assert predict("A", "teacher", t / 2, x)[-1] > predict("B", "teacher", t / 2, x)[-1]
        assert predict("A", "teacher", t * 2, x)[-1] < predict("B", "teacher", t * 2, x)[-1]
    pd.DataFrame(crosses, columns=["rare", "time", "rare_times_time", "limit"]).to_csv(
        output / "switch.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results"))
    run(parser.parse_args().out)
