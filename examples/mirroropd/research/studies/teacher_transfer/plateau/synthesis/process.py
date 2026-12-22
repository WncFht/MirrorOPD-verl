# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Separate completion from answer extraction and reanalyze controlled continuation interventions."""

import numpy as np
import pandas as pd
from comparisons import estimate
from curves import avgdata, inp, out


def rows(name, parts, fields):
    c, low, h, z = estimate(parts)
    se = z.std(0)
    mult = np.quantile((abs(z - c) / np.maximum(se, 1e-10)).max(1), 0.95)
    return [
        dict(panel=name, metric=k, est=c[i], lo=low[i], hi=h[i], simlo=c[i] - mult * se[i], simhi=c[i] + mult * se[i])
        for i, k in enumerate(fields)
    ]


def expiry():
    x = avgdata("q32")
    x = x[x.c24.notna()].copy()
    assert (x.original == x.c24).all()
    assert x.model.nunique() == 100
    late = x.length > 8192
    good = x.c8 == 1
    hit = (x.original == 1) & x.reason.eq("stop")
    done = x.reason.eq("stop") & ~late
    x["new"] = ~good & hit & late
    x["converted"] = good & hit & late
    x["live"] = late
    x["unclosed"] = good & ~hit & late
    x["early"] = hit & ~late
    x["live_credit"] = good & late
    x["early_wrong"] = done & ~hit
    x["stalled"] = late & ~hit
    x["early_repeat"] = x.reason.eq("repetition") & ~late
    x["late_repeat"] = x.reason.eq("repetition") & late
    x["late_cap"] = x.reason.eq("length") & late
    x["prefix8"] = good
    x["raw"] = x.original
    x["strict"] = hit
    x["late_success"] = late & hit
    x["late_wrong"] = x.reason.eq("stop") & late & ~hit
    x["late_other"] = x.late_wrong | x.late_repeat | x.late_cap
    assert np.array_equal(x.late_other, x.stalled)
    assert (x.strict == x.early.astype(int) + x["new"] + x.converted).all()
    assert np.array_equal(x.early | x.early_wrong | x.early_repeat | x.live, np.ones(len(x), bool))
    fields = list(x.columns)[list(x.columns).index("new") :]
    data = x.groupby(["model", "ds", "q"])[fields].mean() * 100
    y = data.groupby(["model", "ds"]).mean().groupby("model").mean()
    y["yield_late"] = 100 * y.late_success / y.live.replace(0, np.nan)
    y.to_csv(out / "accounting.csv")
    pairs = [
        ("S7", "C7"),
        ("C7", "R"),
        ("S4r1", "R"),
        ("S4", "R"),
        ("R512", "R"),
        ("TtoC", "TtoT"),
        ("TtoC", "oldF"),
        ("F", "R"),
        ("oldF", "R"),
        ("eopd-u320", "baseline-u320"),
        ("topd-eta0p1-u480", "topd-eta0p1-u160"),
    ]
    results = []
    for left, right in pairs:
        delta = data.loc[left] - data.loc[right]
        results += rows(left + " vs " + right, [g.to_numpy() for _, g in delta.groupby("ds")], fields)
    pd.DataFrame(results).to_csv(out / "accounting_pairs.csv", index=False)
    return x


def handoff(pop):
    x = pd.read_csv(inp / "handoff.csv")
    assert x.groupby(["q", "ix"]).size().eq(16).all()
    assert (x.strict == x.score * x.reason.eq("stop")).all()
    x["done"] = x.reason.eq("stop") * 100
    x["Y"] = x.strict * 100
    x["grader_success"] = x.score * 100
    x["exhausted"] = x.reason.eq("length") * 100
    x["wrong"] = x.done - x.Y
    x["repeat"] = x.reason.eq("repetition") * 100
    x["new_success"] = x.Y * (1 - x.pre)
    x["no_pre"] = x.groupby(["q", "ix"]).pre.transform("max").eq(0)
    matrices = []
    summ = []
    pop = pop[pop.model.isin(["C7", "S7", "R"])]
    live = pop.pivot(index=["ds", "q", "ix"], columns="model", values="length").min(axis=1) > 8192
    w = live.groupby(["ds", "q"]).mean()
    m = x.groupby(["ds", "q"]).ix.nunique()
    assert live[live].groupby(["ds", "q"]).size().clip(upper=4).equals(m)
    assert x.groupby("slot").ngroups == 402
    for label, g in [("all", x), ("no_pre", x[x.no_pre])]:
        for field in ["Y", "done", "exhausted", "repeat", "wrong", "new_success", "grader_success", "extra_tokens"]:
            a = g.groupby(["ds", "q", "arm", "solver"])[field].mean().unstack(["arm", "solver"])
            assert not a.isna().any().any()
            for (writer, reader), value in a.groupby(level=0).mean().mean().items():
                matrices.append(dict(panel=label, metric=field, writer=writer, reader=reader, avg=value))
            cc, cs, sc, ss = [a[u, v] for u in ["C7", "S7"] for v in ["C7", "S7"]]
            tab = pd.DataFrame(
                {
                    "diagonal_C7-S7": cc - ss,
                    "writer_C7-S7": (cc + cs - sc - ss) / 2,
                    "reader_C7-S7": (cc + sc - cs - ss) / 2,
                    "interaction": cc - cs - sc + ss,
                    "onS7_R-S7": a["S7", "R"] - ss,
                    "onC7_R-C7": a["C7", "R"] - cc,
                    "onS7_C7-S7": sc - ss,
                    "onC7_C7-S7": cc - cs,
                    "on3_C7-S7": (cc + sc - cs - ss + a["R", "C7"] - a["R", "S7"]) / 3,
                    "S7_R-fresh_R": a["S7", "R"] - a["fresh", "R"],
                    "S7_T-fresh_T": a["S7", "T"] - a["fresh", "T"],
                    "S7_T-C7_T": a["S7", "T"] - a["C7", "T"],
                    "S7_R-C7_R": a["S7", "R"] - a["C7", "R"],
                }
            )
            assert np.allclose(tab["writer_C7-S7"] + tab["reader_C7-S7"], tab["diagonal_C7-S7"])
            for r in rows(label, [v.to_numpy() for _, v in tab.groupby(level=0)], list(tab)):
                summ.append(dict(response=field, questions=len(a), **r))
            if label == "all" and field == "Y":
                tr = tab.mul(w, axis=0).fillna(0)
                tr["eligible"] = w * 100
                for r in rows("population_mass", [v.to_numpy() for _, v in tr.groupby(level=0)], list(tr)):
                    summ.append(dict(response="Y", questions=len(tr), **r))
    pd.DataFrame(matrices).to_csv(out / "crossover.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "handoff_effects.csv", index=False)


def readers():
    x = pd.read_csv(inp / "stop.csv")
    assert len(x) == 69 * 3 * 2 * 8
    assert not x.duplicated(["model", "q", "writer", "arm"]).any()
    y = x.pivot(index=["ds", "q", "writer", "arm"], columns="model", values="stop") * 100
    result = []
    for writer in ["all", "R", "C7", "S7"]:
        for mode in ["long", "short", "all"]:
            g = y if writer == "all" else y.xs(writer, level=2)
            if mode != "all":
                g = g.xs(mode, level="arm")
            z = g.groupby(["ds", "q"]).mean()
            z["C7-S7"] = z.C7 - z.S7
            z["C80-S80"] = z.C80 - z.S80
            for v in rows(writer, [a.to_numpy() for _, a in z.groupby(level=0)], list(z)):
                result.append(dict(length=mode, **v))
    pd.DataFrame(result).to_csv(out / "readers.csv", index=False)


def decisions():
    x = pd.read_csv(inp / "forks.csv")
    x["rescue_strict"] = x.strict_delta > 0
    x["harm_strict"] = x.strict_delta < 0
    x["pwin"] = x.p_score * x.p_reason.eq("stop")
    x["qwin"] = x.q_score * x.q_reason.eq("stop")
    x["preference"] = x.q_at_q - x.q_at_p
    assert np.allclose(x.strict_delta, x.qwin - x.pwin)
    results = []
    for obj, g in x.groupby("model"):
        for case, part in [
            ("all", g),
            ("KL>=0.5", g[g.rkl >= 0.5]),
            ("KL<0.5", g[g.rkl < 0.5]),
            ("teacher_confident", g[g.q_at_q >= 0.9]),
        ]:
            if not len(part):
                continue
            cols = ["pwin", "qwin", "rescue_strict", "harm_strict", "strict_delta", "stop_delta", "delta"]
            stats = part.groupby("qid")[cols].mean() * 100
            for row in rows(obj, [stats.to_numpy()], cols):
                results.append(dict(subset=case, n=len(part), nq=len(stats), **row))
    pd.DataFrame(results).to_csv(out / "decisions.csv", index=False)


def ood_end():
    t = pd.read_csv(out / "tasks.csv.gz")
    z = t[(t.panel == "ood") & t.rule.eq("strict") & (t.cap == np.where(t.task == "IFEval", 8, 24))]
    y = z.pivot(index="model", columns="task", values="avg")
    y["ood3"] = y.mean(axis=1)
    a = t[(t.panel == "ood") & t.rule.eq("grader")].pivot(index="model", columns="task", values="avg")
    a["graded"] = a.mean(axis=1)
    y.join(a.add_prefix("raw_")).to_csv(out / "ood.csv")
    d = avgdata("ood")
    d["Y"] = d.original * d.reason.eq("stop") * 100
    s = d.groupby(["model", "ds", "q"])["Y"].mean()
    results = []
    for left, r in [
        ("S7", "C7"),
        ("S7", "R"),
        ("C7", "R"),
        ("S4r1", "R"),
        ("TtoC", "TtoT"),
        ("TtoC", "oldF"),
        ("F", "R"),
        ("topd-eta0p1-u480", "topd-eta0p1-u320"),
        ("topd-eta0p1-u480", "R"),
        ("TC480", "TtoC"),
        ("rkl-lr3e-6-u160-u160", "R"),
        ("muon-m80", "R"),
        ("muon-m95", "R"),
    ]:
        dx = s[left] - s[r]
        assert dx.notna().all()
        results += rows(left + " vs " + r, [a.to_numpy()[:, None] for _, a in dx.groupby(level=0)], ["OOD3"])
    pd.DataFrame(results).to_csv(out / "ood_pairs.csv", index=False)


if __name__ == "__main__":
    handoff(expiry())
    readers()
    decisions()
    ood_end()
