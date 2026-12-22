# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired outcomes and recurrence after substituting one top token on a fixed prefix."""

import argparse
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

from examples.mirroropd.research.studies.coherence_plateau.decision_forks import TASKS, common


def load_controls(folder, df):
    answers = {}
    for i, who in enumerate(TASKS):
        for line in (folder / f"result_{i}.jsonl").open("rb"):
            v = orjson.loads(line)
            answers[(who, v["key"], v["choice"])] = v["ids"][:191]
    cols = []
    for (model, q), d in df.groupby(["model", "qid"]):
        d = d.sort_values("key")
        rows = list(d.itertuples())
        for i, x in enumerate(rows):
            c = {"key": x.key}
            for target, who in [("student", model), ("teacher", "T")]:

                def branch(row, arm, who=who):
                    return [getattr(row, arm)] + answers[who, row.key, arm]

                a = branch(x, "p")
                b = branch(x, "q")
                match = common(a, b)
                assert match == getattr(x, target + "_match")
                # Cyclic shift within question, different saved prefix and identical receiver.
                if len(rows) > 1:
                    cross = branch(rows[(i + 1) % len(rows)], "q")
                    c[target + "_control"] = common(a, cross)
                else:
                    c[target + "_control"] = np.nan
            cols.append(c)
    return df.merge(pd.DataFrame(cols), on="key", validate="1:1")


def run(folder):
    raw = pd.read_csv(folder / "scores.csv")
    assert raw.key.is_unique
    df = load_controls(folder, raw)
    df["rescue"] = (1 - df.p_score) * df.q_score
    df["damage"] = df.p_score * (1 - df.q_score)
    df["both"] = df.p_score * df.q_score
    df["neither"] = (1 - df.p_score) * (1 - df.q_score)
    df["delta"] = df.q_score - df.p_score
    df["strict_delta"] = df.q_reason.eq("stop") * df.q_score - df.p_reason.eq("stop") * df.p_score
    df["stop_delta"] = df.q_reason.eq("stop").astype(float) - df.p_reason.eq("stop").astype(float)
    df["cost_delta"] = df.q_length - df.p_length
    df["teacher_g32"] = df.teacher_match >= 32
    df["student_g32"] = df.student_match >= 32
    df["top_role_pair"] = df.student_role * 3 + df.teacher_role
    assert np.array_equal(df.delta, df.rescue - df.damage)
    tables = []
    for m, d in df.groupby("model"):
        sets = {
            "all": np.ones(len(d), bool),
            "R_saturated": d.r_l1 < 0.1,
            "teacher90": d.q_at_q >= 0.9,
            "cos_below_zero": d["cos"] < 0,
            "wrong_margin": d.r_margin < -0.01,
            "higher_loss": d.rkl >= 0.5,
            "G1_active": (d.g == 1) & (d.r_l1 >= 0.1),
            "early": d.pos < 1024,
            "late": d.pos >= 1024,
            "teacher_g32": d.teacher_g32,
            "teacher_not_g32": ~d.teacher_g32,
            "student_g32": d.student_g32,
            "same_role": d.teacher_role == d.student_role,
        }
        sets.update({f"G{i}": d.g == i for i in range(5)})
        sets.update({f"role{i}": d.role == i for i in range(3)})
        sets.update({f"task_{ds}": d.ds == ds for ds in d.ds.unique()})
        for name, mask in sets.items():
            t = d[mask]
            if not len(t):
                continue
            w = t.groupby("qid")[["delta", "strict_delta", "cost_delta", "stop_delta", "p_score", "q_score"]].mean()
            n = len(w)
            boot = np.random.default_rng(20261216).multinomial(n, np.ones(n) / n, 10000) @ w.to_numpy() / n
            row = dict(
                model=m,
                group=name,
                n=len(t),
                questions=n,
                **{k: t[k].sum() for k in ["both", "neither", "rescue", "damage"]},
            )
            for i, k in enumerate(w.columns):
                row[k] = w[k].mean()
                row[k + "_lo"], row[k + "_hi"] = np.quantile(boot[:, i], [0.025, 0.975])
            for who in ["student", "teacher"]:
                for length in [16, 32, 64]:
                    row[who + str(length)] = (t[who + "_match"] >= length).mean()
                    valid = t[who + "_control"].notna()
                    row[who + "_base" + str(length)] = (t.loc[valid, who + "_control"] >= length).mean()
                    row[who + "_paired" + str(length)] = (t.loc[valid, who + "_match"] >= length).mean()
                    row["eligible"] = valid.sum()
            tables.append(row)
    df.to_csv(folder / "paired.csv", index=False)
    pd.DataFrame(tables).to_csv(folder / "summaries.csv", index=False)
    print(len(df), len(tables))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    run(p.parse_args().folder)
