# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired bank diagnostics, development/test source choices, crossover and hazard interventions."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ["S", "S0", "T", "PM", "LM", "TM"]


@lru_cache(None)
def draws(size, stream):
    return np.random.default_rng([17122026, stream, size]).multinomial(size, np.ones(size) / size, 10000) / size


def estimates(df):
    assert df.notna().all().all()
    return np.mean(
        [
            np.vstack([g.mean(0).to_numpy(), draws(len(g), i) @ g.to_numpy()])
            for i, (_, g) in enumerate(df.groupby(level="ds"))
        ],
        axis=0,
    )


def intervals(a, names, **metadata):
    point = a[0]
    low, high = np.quantile(a[1:], [0.025, 0.975], axis=0)
    se = a[1:].std(axis=0)
    margin = se * np.quantile((np.abs(a[1:] - point) / np.maximum(se, 1e-10)).max(axis=1), 0.95)
    return [
        dict(
            **metadata,
            metric=n,
            est=point[i],
            lo=low[i],
            hi=high[i],
            sim_lo=point[i] - margin[i],
            sim_hi=point[i] + margin[i],
        )
        for i, n in enumerate(names)
    ]


def read_panels(inp, out):
    x = pd.read_csv(inp / "taskpanel.csv.gz")
    assert len(x) == 18 * (64 + 630) * 4
    assert x.groupby(["pair", "ds", "id"])["hash"].nunique().max() == 1
    assert x.groupby(["pair", "source", "u", "ds", "id"]).ix.nunique().eq(4).all()
    assert x[x.pair.isin(["J", "P"])].groupby(["u", "ds", "id"])["hash"].nunique().max() == 1
    assert set(x[x.u == 320]["hash"]).isdisjoint(set(x[x.u == 640]["hash"]))
    assert set(x.reason) == {"stop", "length"} and x.length.max() == 31744
    x["win"] = x.grade * x.reason.eq("stop")
    x["fast"] = x.win * x.length.le(8192)
    x["W"] = x.length.gt(8192)
    x["late"] = x.win - x.fast
    x["wrong"] = x.W * x.reason.eq("stop") - x.late
    x["remain"] = x.W * x.reason.ne("stop")
    assert np.allclose(x.W, x.late + x.wrong + x.remain)
    x["Kextra"] = (x.length - 8192).clip(lower=0) / 1024
    for col in ["fast", "win"]:
        x[col + "4"] = x.groupby(["pair", "source", "u", "id"])[col].transform("max")
    x["late4"] = x.win4 - x.fast4
    cols = ["fast", "win", "fast4", "win4", "late", "late4", "W", "wrong", "remain", "Kextra"]
    x[cols[:-1]] = 100 * x[cols[:-1]]
    unit = x.groupby(["u", "pair", "ds", "id", "source"])[cols].mean()
    y = unit.groupby(["u", "pair", "ds", "source"]).mean()
    y.to_csv(out / "source_tasks.csv")
    av = y.groupby(["pair", "source", "u"]).mean()
    av["Q"] = av.late / av.W * 100
    av.to_csv(out / "source_accuracy.csv")
    return unit, av


def bank(inp, out, av, unit):
    x = pd.read_csv(inp / "prefix.csv.gz")
    x["denom"] = x.horizon.map({"fixed": 1024, "long": 7168})
    assert (x.tokens <= x.denom).all() and (x.tokens > 0).all()
    assert x.groupby(["pair", "bank", "qid", "horizon"]).tokens.nunique().eq(1).all()
    assert not x.duplicated(["pair", "source", "qid", "horizon", "bank", "u"]).any()
    x["role"] = np.where(x.bank == "S0", "I", "T")
    x["risk"] = x.rkl_sum / x.denom
    x["js"] = x.js_sum / x.denom
    x["per_token"] = x.rkl_sum / x.tokens
    keys = ["horizon", "domain", "pair", "u", "source"]
    summary = x.groupby([*keys, "role"])[["risk", "js", "per_token"]].mean().unstack()
    summary.columns = ["_".join(t) for t in summary]
    summary.to_csv(out / "risk_curves.csv")
    z = x[(x.horizon == "fixed") & (x.domain == "math")]
    for pair, g in z.groupby("pair"):
        assert set(g.qid) == set(int(s.split(":")[1]) for s in unit.loc[320, pair].index.get_level_values("id"))
    v = z.pivot(index=["pair", "u", "qid"], columns=["source", "role"], values="risk")
    assert v.shape == (3 * 9 * 64, 12) and not v.isna().any().any()
    old = pd.read_csv(inp / "six.csv").set_index(["pair", "source"])
    checks = summary.loc["fixed", "math"].xs(640, level="u")
    assert np.allclose(checks.loc[old.index, ["risk_I", "risk_T"]].values, old[["ri", "rt"]].values)
    table = []
    ranking = []
    detail = []
    comparisons = []
    for pair in ["J", "P", "Q"]:
        test = unit.loc[640, pair].win.unstack()[ARMS]
        dev = unit.loc[320, pair].win.unstack()[ARMS]
        armavg = av.xs((pair, 640), level=("pair", "u")).loc[ARMS]
        d = av.xs((pair, 320), level=("pair", "u")).loc[ARMS]
        test_draw = estimates(test)
        idx = np.arange(len(test_draw))
        controls = {
            "always-current": np.zeros(len(idx), int),
            "always-initial": np.ones(len(idx), int),
            "dev320": estimates(dev).argmax(1),
        }
        for t in [80, 160, 320, 640]:
            a = v.loc[pair, t]
            initial = a.xs("I", level=1, axis=1)[ARMS]
            teacher = a.xs("T", level=1, axis=1)[ARMS]
            bank_draw = draws(64, 0)
            pred = {"I": initial.values, "T": teacher.values, "mean": (initial.values + teacher.values) / 2}
            for what, matrix in pred.items():
                winners = np.vstack([matrix.mean(0), bank_draw @ matrix]).argmin(1)
                controls[what + str(t)] = winners
            gap = a["T"] - a["S"]
            sim = np.vstack([gap.mean(0).values, bank_draw @ gap.values]) * 1000
            names = ["I", "T"]
            comparisons += intervals(
                sim,
                names,
                pair=pair,
                u=t,
                trade=int(((gap.I > 0) & (gap["T"] < 0)).sum()),
                improve=int((gap < 0).all(1).sum()),
            )
            devs = dev["T"] - dev["S"]
            devs.index = devs.index.get_level_values("id").map(lambda v: int(v.split(":")[1]))
            change = devs.loc[gap.index].values
            w = np.vstack([np.ones(64) / 64, bank_draw])
            for metric in names:
                kl = gap[metric].values
                means = w @ np.column_stack([kl, change, kl**2, change**2, kl * change])
                a1, a2, b1, b2, prod = means.T
                rho = (prod - a1 * a2) / np.sqrt(np.maximum((b1 - a1**2) * (b2 - a2**2), 1e-16))
                detail += intervals(rho[:, None], ["correlation"], pair=pair, u=t, bank=metric)
        for label, win in controls.items():
            selected = test_draw[idx, win]
            delta = selected - test_draw[:, 0]
            ranking += intervals(
                delta[:, None],
                ["vs_current"],
                pair=pair,
                rule=label,
                winner=ARMS[win[0]],
                boot_retention=(win[1:] == win[0]).mean(),
                score=selected[0],
                regret=armavg.win.max() - selected[0],
            )
        for arm in ARMS:
            row = dict(pair=pair, source=arm, dev=d.loc[arm, "win"], **armavg.loc[arm].to_dict())
            for t in [0, 80, 320, 640]:
                for role in ["I", "T"]:
                    row[role + str(t)] = v.loc[pair, t][arm, role].mean() * 1000
            table.append(row)
    pd.DataFrame(table).to_csv(out / "joined.csv", index=False)
    pd.DataFrame(ranking).to_csv(out / "selection.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "bank_trade.csv", index=False)
    pd.DataFrame(detail).to_csv(out / "within_prompt.csv", index=False)


def late(unit, out):
    rows = []
    var = []
    task = []
    for t in (320, 640):
        frame = unit.loc[t].unstack(["pair", "source"])
        groups = {key: estimates(frame.xs(key, level="pair", axis=1)) for key in ["J", "P", "Q"]}
        vs = {}
        for pair, a in groups.items():
            cols = list(frame.xs(pair, level="pair", axis=1).columns)
            for src in ARMS:
                block = {k: a[:, cols.index((k, src))] for k in frame.columns.levels[0]}
                block["Q"] = 100 * block["late"] / block["W"]
                vs[pair, src] = block
            for src in ["S", "S0"]:
                c, h = vs[pair, src], vs[pair, "T"]
                ef = {k: c[k] - h[k] for k in c}
                ef["exposure"] = ef["W"] * (c["Q"] + h["Q"]) / 200
                ef["conversion"] = ef["Q"] * (c["W"] + h["W"]) / 200
                assert np.allclose(ef["late"], ef["conversion"] + ef["exposure"])
                rows += intervals(np.column_stack(list(ef.values())), list(ef), pair=pair, arm=src, u=t)
        for src in ["S", "S0"]:
            c, h = vs["P", src], vs["P", "T"]
            d, j = vs["J", src], vs["J", "T"]
            keys = ["late", "late4", "fast", "win", "fast4", "win4", "W", "wrong", "remain", "Kextra"]
            values = [c[k] - h[k] - d[k] + j[k] for k in keys]
            var += intervals(np.column_stack(values), keys, arm=src, u=t)
            cf = frame["late4"]
            dr = cf["P", src] - cf["P", "T"] - cf["J", src] + cf["J", "T"]
            for ds, delta in dr.groupby(level="ds").mean().items():
                task.append(
                    dict(
                        arm=src,
                        u=t,
                        task=ds,
                        interaction=delta,
                        leave_out=dr.groupby(level="ds").mean().drop(ds).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "late.csv", index=False)
    pd.DataFrame(var).to_csv(out / "interaction.csv", index=False)
    pd.DataFrame(task).to_csv(out / "omissions.csv", index=False)


def handoffs(inp, out):
    results = []
    matrix = []
    for panel, name, A, B, alt, expected in [
        ("FKL", "fkl", "TtoC", "TtoT", "oldF", 417),
        ("RKL", "handoff", "C7", "S7", "R", 402),
    ]:
        g = pd.read_csv(inp / (name + ".csv"))
        assert len(g) == expected * 16 and g.slot.nunique() == expected
        assert g.groupby("slot").size().eq(16).all()
        assert g.groupby(["q", "ix"]).slot.nunique().max() == 1
        assert np.array_equal(g.strict, g.score * g.reason.eq("stop"))
        g["Y"] = g.strict * 100
        g["done"] = g.reason.eq("stop") * 100
        g["wrong"] = g.done - g.Y
        g["uncredited"] = g.groupby(["q", "ix"]).pre.transform("max") == 0
        for subset, h in [("all", g), ("uncredited", g[g.uncredited])]:
            for metric in ["Y", "done", "wrong", "extra_tokens"]:
                m = h.groupby(["ds", "q", "arm", "solver"])[metric].mean().unstack(["arm", "solver"])
                assert not m.isna().any().any()
                for (writer, reader), val in m.groupby(level="ds").mean().mean().items():
                    matrix.append(
                        dict(panel=panel, subset=subset, metric=metric, writer=writer, solver=reader, value=val)
                    )
                aa, ab, ba, bb = m[A, A], m[A, B], m[B, A], m[B, B]
                solver = (aa + ba - ab - bb) / 2
                writer = (aa + ab - ba - bb) / 2
                h2 = pd.DataFrame(
                    dict(
                        diagonal=aa - bb,
                        writer=writer,
                        solver=solver,
                        difference=solver - writer,
                        interaction=aa - ab - ba + bb,
                        solver3=(2 * solver + m[alt, A] - m[alt, B]) / 3,
                        writer3=(2 * writer + m[A, alt] - m[B, alt]) / 3,
                        restart=m["fresh", A] - m["fresh", B],
                        solver_on_A=aa - ab,
                        solver_on_B=ba - bb,
                        solver_on_alt=m[alt, A] - m[alt, B],
                    )
                )
                assert np.allclose(solver + writer, aa - bb)
                results += intervals(
                    estimates(h2),
                    list(h2),
                    panel=panel,
                    subset=subset,
                    outcome=metric,
                    questions=len(m),
                    slots=h.slot.nunique(),
                )
    pd.DataFrame(matrix).to_csv(out / "matrix.csv", index=False)
    pd.DataFrame(results).to_csv(out / "handoff.csv", index=False)


def hazards(inp, out):
    g = pd.read_csv(inp / "stop-swap.csv")
    assert g.slot.nunique() == 1648 and g.groupby(["cut", "cap", "slot"]).size().eq(4).all()
    assert g.loc[(g.content == "S7") | (g.stop == "C7"), "fallback"].sum() == 0
    assert np.array_equal(g.strict, g.done * g.score)
    g["wrong"] = g.done - g.strict
    cols = ["done", "strict", "wrong", "fallback", "score"]
    g[cols] = 100 * g[cols]
    results = []
    raw = []
    dest = []
    for (cut, cap), z in g.groupby(["cut", "cap"]):
        m = z.groupby(["ds", "q", "content", "stop"])[[*cols, "tokens"]].mean().unstack(["content", "stop"])
        assert not m.isna().any().any()
        for (field, content, stop), value in m.groupby(level="ds").mean().mean().items():
            raw.append(dict(cut=cut, cap=cap, outcome=field, content=content, stop=stop, value=value, questions=len(m)))
        cells = {}
        for metric in ["strict", "done", "wrong", "score", "tokens"]:
            a, c, b = m[metric, "C7", "C7"], m[metric, "S7", "C7"], m[metric, "S7", "S7"]
            delta = pd.DataFrame(dict(total=a - b, stop=c - b, content=a - c, dominance=a + b - 2 * c))
            for col in delta:
                cells[metric + "_" + col] = delta[col]
        z1 = pd.DataFrame(cells)
        results += intervals(estimates(z1), list(z1), cut=cut, cap=cap, questions=len(m))
        if cut:
            dest.append(
                z1[["strict_stop", "strict_content", "done_stop", "done_content"]].rename(
                    columns=lambda c, depth=cut: str(depth) + "_" + c
                )
            )
    combined = pd.concat(dest, axis=1).dropna()
    a = estimates(combined)
    results += intervals(a, list(combined), cut="common", cap=8192, questions=len(combined))
    pd.DataFrame(raw).to_csv(out / "hazard_cells.csv", index=False)
    pd.DataFrame(results).to_csv(out / "hazards.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    inp = args.root / "input"
    out = args.root / "tables"
    out.mkdir(exist_ok=True)
    unit, av = read_panels(inp, out)
    bank(inp, out, av, unit)
    late(unit, out)
    handoffs(inp, out)
    hazards(inp, out)
