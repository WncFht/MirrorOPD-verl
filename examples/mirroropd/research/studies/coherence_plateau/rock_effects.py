# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Question-paired finite changes from Rock masking with magnitude and within-stratum controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from geometry_flow_report import intervals


def analyze(folder):
    table = []
    stats = []
    for file in sorted(folder.glob("*-rock.csv")):
        model = file.name.removesuffix("-rock.csv")
        finite = pd.read_csv(folder / (model + "-finite.csv"))
        mask = pd.read_csv(file)
        src = pd.read_csv(folder / (model + "-sources.csv"))
        train = mask.objective.iloc[0]
        assert mask.model.eq(model).all()
        stats.append(
            dict(
                model=model,
                n=len(src),
                positions=src.length.sum(),
                **{k: src[k].sum() for k in ["rock_code", "rock_center", "rock_random", "rock_shuffled"]},
            )
        )
        for target in ["R", "F"]:
            col = target + "_gain"
            x = mask.pivot(index=["q", "rel"], columns="omit", values=col)
            x["all"] = finite[finite.rule == "all"].set_index(["q", "rel"])[col]
            assert x.notna().all().all() and len(x) == 2 * finite.q.nunique()
            pos = x.xs(2e-6, level=1)
            neg = x.xs(-2e-6, level=1)
            w = np.random.default_rng(20261216).multinomial(len(pos), np.ones(len(pos)) / len(pos), 10000) / len(pos)
            for key, v in [("finite", pos), ("odd", (pos - neg) / 2), ("even", (pos + neg) / 2)]:
                for baseline in ["all", "matched", "target"]:
                    delta = v.sub(v[baseline], axis=0)
                    for i, (mu, lo, hi, lower, upper) in enumerate(intervals(delta.to_numpy(), w)):
                        if v.columns[i] == baseline:
                            continue
                        table.append(
                            dict(
                                model=model,
                                objective=train,
                                target=target,
                                mode=key,
                                baseline=baseline,
                                rule=v.columns[i],
                                n=len(v),
                                baseline_gain=v[baseline].mean(),
                                gain=v.iloc[:, i].mean(),
                                delta=mu,
                                lo=lo,
                                hi=hi,
                                sim_lo=lower,
                                sim_hi=upper,
                                better=(delta.iloc[:, i] > 0).mean(),
                            )
                        )
    assert len(table) > 0
    pd.DataFrame(table).to_csv(folder / "rock_effects.csv", index=False)
    pd.DataFrame(stats).to_csv(folder / "rock_balance.csv", index=False)
    print(len(table), len(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    analyze(p.parse_args().folder)
