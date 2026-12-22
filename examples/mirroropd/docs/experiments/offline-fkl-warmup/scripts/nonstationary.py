# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read local evidence, write new tables only to a fresh output directory."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
M = ROOT.parent / "mirroropd_store/models"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=False)
GEN = []
TR = []
EVAL = []
SRC = []


def save(name, d):
    pd.DataFrame(d).to_csv(OUT / (name + ".csv"), index=False)


def generation(run, path):
    for f in sorted((path / "evals").glob("u*/*/metrics.json")) + sorted(
        (path / "evals").glob("u*/*/results/metrics.json")
    ):
        u = int(f.relative_to(path / "evals").parts[0][1:])
        GEN.append(dict(run=run, u=u, path=str(f), **json.loads(f.read_text())))


def rows(path):
    return [json.loads(line) for line in path.open()]


def training(run, data):
    for d in data:
        if "optim/actor/loss" in d:
            TR.append(
                dict(
                    run=run,
                    u=d["step/update"] - 1,
                    **{
                        k: v
                        for k, v in d.items()
                        if k.startswith(("optim/actor", "distill/", "step/")) and "_position/" not in k
                    },
                )
            )
        if "rollout/response_length/mean" in d:
            EVAL.append(
                dict(
                    run=run,
                    u=d["step/update"] - 16,
                    **{k: v for k, v in d.items() if k.startswith(("rollout/", "reuse/"))},
                )
            )


events = []
for f in sorted(
    (ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints").glob("*/results/metrics.json")
):
    name = f.parents[1].name
    GEN.append(
        dict(
            run=("F" if "fkl" in name else "R") + "1_legacy",
            u=int(name.split("-u")[-1]),
            path=str(f),
            **json.loads(f.read_text()),
        )
    )
banks = []
for path in sorted((ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204").glob("qwen*/metrics.jsonl")) + sorted(
    M.glob("qwen-*/metrics.jsonl")
):
    name = path.parent.name
    data = [r["data"] for r in rows(path)]
    side = "F" if "fkl" in name else "R"
    rate = round(next(d["optim/actor/lr"] for d in data if "optim/actor/lr" in d) * 1e6)
    run = side + str(rate) if "lr" in name or "qwen4bi" in name else name[9:].split("-u160")[0]
    if run == "R10":
        extra = data[172:]
        data = data[:172]
    assert all(np.isclose(d["optim/actor/lr"] * 1e6, rate) for d in data if "optim/actor/lr" in d)
    SRC.append(dict(run=run, path=str(path), rate=rate))
    for f in sorted(path.parent.glob("*/events/outer-*/manifest.json")):
        meta = json.loads(f.read_text())["metadata"]
        plan = meta.get("plan", {})
        events.append(
            dict(
                run=run,
                outer=meta.get("outer"),
                generate=plan.get("generate_current"),
                tasks=str(plan.get("tasks")),
                path=str(f),
            )
        )
    training(run, data)
    generation(run, path.parent if run not in ("F1", "R1") else M / f"qwen-{side.lower()}kl-lr1e-6-baseline-20261214")
    for d in data:
        if "eval/rkl_256_64/public_initial/all/question_mean" in d:
            x = dict(run=run, u=d["step/update"], lr=rate)
            for k in "fr":
                for b in ("initial", "teacher", "current"):
                    x[k + b] = d.get(f"eval/{k}kl_256_64/public_{b}/all/question_mean", np.nan)
                    if side.lower() == k:
                        x[b] = x[k + b]
            banks.append(x)

# Recover only blocks verified against independent console records, last resume wins.
for path in sorted(M.glob("base-*-to-opd-rkl-r16-u640")):
    run = "cold" if "u0-" in path.name else "warm"
    generation(run, path)
    verified = {}
    for log in sorted((path / "logs/hq").glob("train*.guard.log")):
        for line in log.open():
            if " - rollout/response_length/mean:" not in line:
                continue
            vals = {k: float(v) for k, v in re.findall(r"([\w/]+):([-+\de.]+)", line) if v not in ("e", "-", ".")}
            n = int(vals["step/outer"])
            hits = [
                i
                for i, d in enumerate(extra)
                if d.get("step/outer") == n
                and d.get("rollout/response_length/mean") == vals["rollout/response_length/mean"]
                and extra[i - 1]["optim/actor/loss"] == vals["optim/actor/loss"]
                and d.get("rollout/score/mean") == vals["rollout/score/mean"]
            ]
            assert hits, (run, n)
            i = hits[-1]
            block = extra[i - 16 : i + 1]
            assert [d["step/update"] for d in block[:-1]] == list(range(16 * n - 15, 16 * n + 1))
            verified[n] = block
    assert len(verified) == 40
    training(run, [d for block in verified.values() for d in block])

save("events", events)
save("sources", SRC)
tr = pd.DataFrame(TR)
save("updates", tr)
b = pd.DataFrame(banks).drop_duplicates(["run", "u"], keep="last")
b["drift"] = b.current - b.initial
t = tr.rename(columns={"optim/actor/loss": "train"})
assert not t.duplicated(["run", "u"]).any()
first = t[t.u % 16 == 0].copy()
first["entropy"] = first["distill/student_entropy"] / first["distill/teacher_entropy"]
last = t[t.u % 16 == 15][["run", "u", "train"]].rename(columns={"train": "last"})
last.u -= 15
df = (
    b.merge(first[["run", "u", "train", "entropy"]], how="outer")
    .merge(last)
    .merge(pd.DataFrame(EVAL), on=["run", "u"], validate="1:1")
)
df = df.rename(columns={"rollout/response_length/mean": "length"})
df["gap"] = df.train - df.initial
df["drop"] = df.train - df["last"]
df["refresh"] = df.train - df.groupby("run")["last"].shift()
df = pd.concat(
    [df, b.merge(df[["run", "u"]], how="left", indicator=True).query('_merge=="left_only"').drop(columns="_merge")]
).sort_values(["run", "u"])
save("outer", df)
off = []
for f in sorted(M.glob("offline-full-*/metrics.jsonl")):
    name = f.parent.name
    if "wsd" in name:
        continue
    x = pd.DataFrame(rows(f))
    r = "R" if "rkl" in name else "F"
    run = ("Base" if "base" in name else "Inst") + ("S0" if "s0" in name else "T") + r + str(round(x.lr.iloc[0] * 1e6))
    x["run"] = run
    x["u"] = x.step - 1
    x["train"] = x.train_fkl if r == "F" else x.train_rkl_diag
    x["source"] = name
    off.append(x)
    generation(run, f.parent)
off = pd.concat(off)
save("offline", off)
bins = off.groupby(["run", off.u // 16], as_index=True).filter(lambda a: len(a) == 16)
bins = (
    bins.groupby(["run", bins.u // 16], as_index=True)
    .mean(numeric_only=True)
    .reset_index(level=0)
    .reset_index(drop=True)
)
bins["lr"] = bins.lr * 1e6
save("bins", bins)
g = pd.DataFrame(GEN)
save("generation", g)
math = ["MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"]
agg = g.groupby(["run", "u"]).first().reset_index()
for k, v in [
    ("math", "avg_at_n"),
    ("rep", "finish_reason/repetition_fraction"),
    ("cap", "finish_reason/length_fraction"),
]:
    agg[k] = agg[[f"eval/accuracy/{m}/{v}" for m in math]].mean(axis=1, skipna=False)
agg["ifeval"] = agg["eval/accuracy/IFEval/avg_at_n"]
agg["math3"] = agg[[f"eval/accuracy/{m}/avg_at_n" for m in math[:3]]].mean(axis=1, skipna=False)
agg = agg[["run", "u", "math", "rep", "cap", "ifeval", "math3"]]
save("scores", agg)


def fit(x, k, start=48, end=160):
    y = x[x.u.between(start, end) & (x[k] > 0)]
    if len(y) < 3:
        return {}
    z = np.log(y.u / 80)
    a, c = np.polyfit(z, np.log(y[k]), 1)
    return dict(
        n=len(y),
        A=np.exp(c),
        alpha=-a,
        err=np.sqrt(np.mean((np.log(y[k]) - c - a * z) ** 2)) * 100,
        rebound=100 * (y[k].iloc[-1] / y[k].min() - 1),
        final=y[k].iloc[-1],
    )


fits = []
for table, keys in [
    (df, ["initial", "teacher", "train", "finitial", "rinitial", "fteacher", "rteacher"]),
    (bins, ["train", "train_fkl", "train_rkl_diag"]),
]:
    for run, x in table.groupby("run"):
        for k in keys:
            for lo, hi in [(48, 144), (48, 160), (32, 160), (80, 160), (48, 1058), (160, 1058)]:
                out = fit(x, k, lo, hi)
                if out:
                    fits.append(dict(run=run, metric=k, lo=lo, hi=hi, **out))
save("fits", fits)

p = HERE.parent / "rollout-policy/data/qwen-prefix-final-20261103"
risk = pd.read_csv(p / "fixed-risk.csv")
risk["u"] = 16 * risk.outer
ut = pd.read_csv(p / "updates.csv")
ou = pd.read_csv(p / "outers.csv")
ac = pd.read_csv(p / "accuracy-per-prompt.csv")
arms = []
for arm, y in ut.groupby("arm"):
    row = dict(
        arm=arm,
        length=ou[ou.arm == arm].mean_length.mean(),
        accuracy=ac[ac.endpoint == arm].avg4.mean(),
        grad=y.grad_norm_preclip.mean(),
    )
    for bank in ["S0", "Q"]:
        for domain in ["math", "if", "code"]:
            v = risk[(risk.arm == arm) & (risk.bank == bank) & (risk.domain == domain)]
            row.update({bank + domain + k: w for k, w in fit(v, "rkl", 80, 640).items()})
    for i in [1, 16]:
        v = y[y.reuse == i].copy()
        v["u"] = v["update"] - 1
        row.update({str(i) + k: w for k, w in fit(v, "loss", 80, 640).items()})
    arms.append(row)
save("arms", arms)
reuse = pd.read_csv(HERE.parent / "learning-signal/loss-gradient/data/plateau-essence/p1_p2_reuse_curves.csv")
curves = []
for run, x in reuse.groupby("run"):
    x = x.sort_values("relative_update").copy()
    x["u"] = x["update"]
    for k in ["initial256_rkl", "teacher64_rkl"]:
        curves.append(
            dict(
                run=run,
                bank=k,
                start=x.u.min(),
                end=x.u.max(),
                first=x[k].iloc[0],
                last=x[k].iloc[-1],
                best=x.loc[x[k].idxmin(), "relative_update"],
                **fit(x, k, max(1, x.u.min()), x.u.max()),
            )
        )
save("reuse", curves)


def predict(train, test, key, m):
    def design(x):
        u = np.log(x.u.to_numpy() / 80)
        z = np.log(x.lr.to_numpy())
        return np.column_stack(
            [np.ones(len(x)), -u - z]
            if m == 0
            else [np.ones(len(x)), -u, -z]
            if m == 1
            else [np.ones(len(x)), -u, -np.log(x.u.to_numpy()) * z]
            if m == 3
            else [np.ones(len(x)), -u, -z, -u * z]
        )

    y = np.log(train[key].to_numpy())
    if m == 2:

        def floor(c, x):
            z = np.log(x.lr.to_numpy())
            return np.logaddexp(c[0] - c[1] * (np.log(x.u.to_numpy() / 80) + z), c[2] + c[3] * z)

        options = [
            least_squares(
                lambda c: floor(c, train) - y,
                [-2, 0.15, v, gamma],
                bounds=([-12, 0, -30, 0], [3, 3, 0, 3]),
                max_nfev=3000,
            )
            for v in [-4, -10]
            for gamma in [0.1, 1]
        ]
        sol = min(options, key=lambda a: a.cost)
        assert sol.success
        return floor(sol.x, test), sol.x
    coef = np.linalg.lstsq(design(train), y, rcond=None)[0]
    return design(test) @ coef, coef


cv = []
params = []


def compare(label, x, key, split):
    for m in range(5):
        _, c = predict(x, x, key, m)
        params.append(
            dict(group=label, key=key, m=m, p=c[2] / c[1] if m == 1 else None, **{f"c{i}": a for i, a in enumerate(c)})
        )
        for fold in ["time", *sorted(x.lr.unique())]:
            if fold != "time" and x.lr.nunique() < 3:
                continue
            mask = x.u <= split if fold == "time" else x.lr != fold
            test = x[~mask]
            y, c = predict(x[mask], test, key, m)
            for run, u, err in zip(test.run, test.u, y - np.log(test[key]), strict=True):
                cv.append(
                    dict(
                        group=label,
                        key=key,
                        m=m,
                        fold=fold,
                        run=run,
                        u=u,
                        error=err,
                        kind="time" if fold == "time" else "lr",
                    )
                )


for side in "FR":
    sub = df[df.run.str.fullmatch(side + r"\d+")]
    for limit in [5, 10, 100]:
        for key in ["initial", "teacher", "train"]:
            compare(
                side + str(limit), sub[(sub.lr <= limit) & sub.u.between(48, 144 if key == "train" else 160)], key, 96
            )
    for k in ["initial", "train"]:
        for lr in sorted(sub.lr.unique()):
            if lr == 1:
                continue
            sample = sub[sub.lr.isin([1, lr]) & sub.u.between(48, 144)]
            _, c = predict(sample, sample, k, 1)
            params.append(dict(group=side + "pair" + str(lr), key=k, m=1, p=c[2] / c[1], c1=c[1]))
for prefix in ["BaseT", "InstT", "InstS0"]:
    for end in [160, 480, 1058]:
        x = bins[bins.run.str.startswith(prefix + "F") & bins.u.between(48, end)]
        if x.groupby("run").size().nunique() == 1:
            compare(prefix + str(end), x, "train", 96 if end == 160 else end / 2)
save("params", params)
cv = pd.DataFrame(cv)
save("residuals", cv)
summary = cv.groupby(["group", "key", "kind", "m"]).error.apply(lambda v: 100 * np.sqrt(np.mean(v**2))).unstack()
summary.to_csv(OUT / "cv.csv")
# Held-out LR, early markers for low macro score. Threshold learned on training LRs only.
early = df[df.run.str.fullmatch(r"[FR]\d+") & (df.u == 48)].merge(agg[agg.u == 160].drop(columns="u"), on="run")
early["spike"] = early.run.map(df[df.u <= 48].groupby("run").length.max())
early["early16"] = early.run.map(df[df.u == 16].set_index("run").length)
early["drop32"] = early.run.map(df[df.u == 32].set_index("run")["drop"])
early["refresh48"] = early.refresh
early["abs_gap"] = early.gap.abs()
save("early", early)
markers = []
for cutoff in [0.45, 0.46, 0.47, 0.475]:
    for feature in ["lr", "length", "spike", "early16", "gap", "abs_gap", "entropy", "drop32", "refresh48", "initial"]:
        a = early.dropna(subset=[feature, "math"])
        v = a[feature].to_numpy()
        y = (a.math < cutoff).to_numpy()
        if min(y.sum(), (~y).sum()) < 2:
            continue
        pred = np.zeros(len(v), dtype=bool)
        for lr in a.lr.unique():
            trn = (a.lr != lr).to_numpy()
            vals = np.unique(v[trn])

            def score(w, trn=trn, y=y):
                return np.mean(w[trn & y]) + np.mean(~w[trn & ~y])

            candidates = [sign * (v - th) > 0 for sign in [1, -1] for th in (vals[1:] + vals[:-1]) / 2]
            pred[~trn] = max(candidates, key=score)[~trn]
        markers.append(
            dict(
                cut=cutoff,
                feature=feature,
                n=len(v),
                pos=y.sum(),
                tp=pred[y].sum(),
                fp=pred[~y].sum(),
                ba=(pred[y].mean() + (~pred[~y]).mean()) / 2,
                rho=spearmanr(v, a.math).statistic,
            )
        )
save("markers", markers)
# Out-of-LR envelope trained using moderate runs only, test later fixed-bank loss.
outside = []
for _, row in early.iterrows():
    sub = df[df.run.str.fullmatch(row.run[0] + r"\d+")]
    ref = sub[(sub.lr <= 5) & (sub.lr != row.lr) & sub.u.between(48, 160)]
    test = sub[(sub.run == row.run) & sub.u.between(112, 160)]
    yh, _ = predict(ref, test, "initial", 1)
    outside.append(
        dict(
            run=row.run,
            rms=100 * np.mean((np.log(test.initial) - yh) ** 2) ** 0.5,
            bias=100 * np.mean(np.log(test.initial) - yh),
            spike=row.spike,
            math=row.math,
        )
    )
save("outside", outside)

# Cross-LR predictability of the pairwise clock, using only an early proxy.
pair = []
for side in "FR":
    for row in params:
        if row["key"] != "initial" or not row["group"].startswith(side + "pair"):
            continue
        lr = float(row["group"].split("pair")[1])
        e = early[early.run == side + str(int(lr))].iloc[0]
        pair.append(dict(side=side, lr=lr, p=row["p"], gap=e.gap, drop=e["drop"], loglr=np.log(lr)))
pair = pd.DataFrame(pair)
for k in ["gap", "drop", "loglr", "constant"]:
    for i, row in pair.iterrows():
        a = pair[(pair.side == row.side) & (pair.index != i)]
        pair.loc[i, "pred_" + k] = a.p.mean() if k == "constant" else np.polyval(np.polyfit(a[k], a.p, 1), row[k])
save("pair", pair)

# Paired prompt bootstrap, conditional on these two training runs.
wide = ac.pivot(index=["dataset", "prompt_id"], columns="endpoint", values="avg4")
delta = (wide.S - wide.S0).to_numpy()
rng = np.random.default_rng(19)
boot = rng.choice(delta, (10000, len(delta))).mean(axis=1)
save("paired", [dict(n=len(delta), delta=delta.mean(), lo=np.quantile(boot, 0.025), hi=np.quantile(boot, 0.975))])
assert not b[b.u > 0].current.notna().any()
assert not any(e["generate"] for e in events)
assert len(df) == 360 and len(tr) == 5504 and len(off) == 6828
