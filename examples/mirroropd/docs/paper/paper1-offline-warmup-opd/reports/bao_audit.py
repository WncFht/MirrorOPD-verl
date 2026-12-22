# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Rebuild Bao audit tables from local records."""

import json
import re
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from calibrate_thm1_llm import DATASETS, read_math5, summary

out = Path(__file__).resolve().parent
docs = out.parents[2]
models = docs.parents[3] / "mirroropd_store/models"
exp = docs / "experiments"


def save(frame, name):
    frame.to_csv(out / f"bao-{name}.csv", index=False)


def evaluations():
    rows = []
    for f in sorted(models.glob("*/evals/**/metrics.json")):
        m = json.loads(f.read_text())
        p = f.relative_to(models)
        keys = [f"eval/accuracy/{k}/avg_at_n" for k in DATASETS]
        row = dict(path=str(p), run=p.parts[0], step=p.parts[2], keys=len(m))
        if all(k in m for k in keys):
            row["raw"] = np.mean([m[k] for k in keys])
            if (
                row["run"].startswith(
                    ("base-", "offline-full", "teacher-rollout", "inst-warmup", "fkl-teacher", "teacher-qwen")
                )
                and (f.parent / "scores.jsonl").exists()
            ):
                try:
                    data, _, _ = read_math5(f.parent)
                    row.update(summary(data))
                except (ValueError, KeyError) as err:
                    row["excluded"] = str(err)
        rows.append(row)
    save(pd.DataFrame(rows), "eval")


def extra():
    """Read local run tables and sample training schemas, omitting frozen checkpoints."""
    import os

    repo = docs.parents[2]
    rows = []
    for base in [repo / "runs", docs.parent / "research-evidence"]:
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(
                d
                for d in dirs
                if d
                not in {"ckpts", "checkpoints", "rollouts", "source", "__pycache__", ".git", "node_modules", "shards"}
            )
            for name in sorted(files):
                if not (name.endswith(".csv") or name == "metrics.jsonl"):
                    continue
                path = Path(root) / name
                if not path.is_file():
                    continue
                fields = set()
                with path.open(errors="replace") as stream:
                    if name.endswith(".csv"):
                        fields.update(next(stream, "").strip().split(","))
                    else:
                        for i, line in enumerate(stream):
                            if i == 10:
                                break
                            try:
                                obj = json.loads(line)
                            except ValueError:
                                continue
                            if isinstance(obj, dict):
                                fields.update(obj["data"] if isinstance(obj.get("data"), dict) else obj)
                keys = [
                    k
                    for k in fields
                    if re.search(
                        "accura|avg_at|val-core|macro|score|initial|anchor|ref_|kl_to|drift|relative_update", k, re.I
                    )
                ]
                rows.append([path.relative_to(repo), len(fields), " ".join(sorted(keys))[:500]])
    save(pd.DataFrame(rows, columns=["file", "fields", "matches"]), "extra")


def inventory():
    rows = []
    pattern = re.compile(r"accura|avg_at|macro|score|val-core|kl|drift|relative_update", re.I)

    def record(f, fields):
        rows.append(
            [
                str(f.relative_to(docs) if f.is_relative_to(docs) else f.relative_to(models.parents[1])),
                len(fields),
                " ".join(sorted(k for k in fields if pattern.search(k)))[:1500],
            ]
        )

    repo = docs.parents[2]
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "*.csv"], cwd=repo).decode().split("\0")
    files = {repo / name for name in tracked if name and (repo / name).is_file()}
    files.update(docs.rglob("*.csv"))
    for f in sorted(files):
        if f.name.startswith("bao-"):
            continue
        with f.open(errors="replace") as h:
            record(f, next(h, "").strip().split(","))
    for f in sorted(
        list(models.glob("*/metrics.jsonl"))
        + list((models.parents[1] / "wandb-logs/derived/MirrorOPD-verl").glob("*/history.jsonl"))
    ):
        fields = set()
        with f.open() as h:
            for line in h:
                obj = json.loads(line)
                fields.update(obj.get("data", obj) if isinstance(obj.get("data"), dict) else obj)
        record(f, fields)
    for f in [docs / "paper/exp.md", exp / "offline-fkl-warmup/README.md"]:
        record(f, [s[:140] for s in f.read_text().splitlines() if s.startswith("|")])
    save(pd.DataFrame(rows, columns=["file", "fields", "matches"]), "inventory")


def fixed():
    d = pd.read_csv(exp / "teacher-transfer/fixed-state-results/figures/absorption-diagnostics/metrics.csv")
    d["a"] = np.log10(d.held_initial / d.held_rkl)
    assert np.allclose(d.a, d.held_absorption)
    rows = []
    for (panel, run), g in d.groupby(["panel", "run_id"]):
        r = g.iloc[0]
        ns = 1.5 if r.student == "r1" else 7 if r.student == "r7" else 3 if r.student.startswith("llama") else 1.7
        nt = (
            ns
            if r.same_size
            else {"r1": 7, "r7": 1.5, "llama3-3b-off": 1 if r.teacher == "llama-1b" else 8}.get(
                r.student, 0.6 if r.teacher == "q3-0.6" else 8 if r.teacher == "q3-8" else 4
            )
        )
        for u in [64, 320]:
            if g.step.max() < u:
                continue
            a = g.set_index("step").a.sort_index().loc[:u]
            rows.append(
                [
                    panel,
                    run,
                    r.student,
                    r.teacher,
                    r.added_stage,
                    ns,
                    nt,
                    u,
                    r.held_initial,
                    a.loc[16],
                    a.loc[64],
                    a.max(),
                    a.idxmax(),
                    a.loc[u],
                ]
            )
    df = pd.DataFrame(
        rows, columns="panel run student teacher stage ns nt budget initial a16 a64 peak at final".split()
    )
    save(df, "fixed")
    pairs = []
    for key, g in df.groupby(["panel", "budget", "student"]):
        for x, y in combinations(g.itertuples(), 2):
            for rule, a, b in [
                ("same", x.nt != x.ns, y.nt != y.ns),
                ("small", x.nt, y.nt),
                ("cap", min(x.nt, x.ns), min(y.nt, y.ns)),
                ("near", x.initial, y.initial),
            ]:
                if a == b:
                    continue
                left, h = (x, y) if a < b else (y, x)
                pairs.append(
                    [
                        *key,
                        rule,
                        left.teacher,
                        h.teacher,
                        left.stage == h.stage,
                        left.a16 - h.a16,
                        left.a64 - h.a64,
                        left.peak - h.peak,
                        left.final - h.final,
                    ]
                )
    save(
        pd.DataFrame(pairs, columns="panel budget student rule left right stage_match d16 d64 dpeak dfinal".split()),
        "pairs",
    )


def curves():
    rows = []

    def add(name, axis, u, x, y):
        a = pd.DataFrame(dict(u=u, x=x, y=y)).dropna().sort_values("u")
        if len(a) < 3 or a.u.duplicated().any():
            return
        for n in sorted({3, min(30, len(a)), len(a)}):
            b = a.iloc[:n]
            slope = np.polyfit(b.x, b.y, 1)[0]
            rows.append(
                [
                    name,
                    axis,
                    n,
                    len(a),
                    slope,
                    b.x.corr(b.y) ** 2,
                    (b.y.diff().dropna() > 0).all(),
                    b.u.iloc[b.y.argmax()],
                    b.y.max(),
                    b.y.iloc[-1],
                    ",".join(map(str, b.u)),
                    ",".join(f"{v:.6g}" for v in b.x),
                    ",".join(f"{v:.6g}" for v in b.y),
                ]
            )

    d = pd.read_csv(exp / "learning-signal/loss-gradient/data/lr-accuracy-2026-12-15/accuracy.csv", dtype={"lr": str})
    latest = pd.read_csv(exp / "learning-signal/loss-gradient/data/lr-accuracy-2026-12-16/rates.csv")
    for (objective, lr_units), g in latest.groupby(["objective", "lr_in_1e6"]):
        for field in ["c24", "strict"]:
            add(f"{objective}{lr_units}_{field}", "lr_updates", g.step, g.step, g[field] / 100)
    for (m, lr), g in d.query("series=='main'").groupby(["method", "lr"]):
        for k in ["cumulative_relative_update_l2", "activation_relative_drift"]:
            for score in ["Math5_score", "Math5_strict_stop_score"]:
                x = g[k].tolist()
                y = g[score].tolist()
                add(m + lr + score, k, [0, *g.step], [0, *x], [d[score].iloc[0], *y])
                add(m + lr + score, k + "_post", g.step.tolist(), x, y)
    delta = pd.read_json(models.parent / "analyses/delta_theta_and_heldout_corr/joined_metrics.json")
    for name, g in delta[delta.step > 0].groupby(delta.label.str.split("@").str[0]):
        add(name, "dt", [0, *g.step], [0, *g.dt], [delta.math5.iloc[0] / 100, *(g.math5 / 100)])
        add(name, "dt_post", g.step, g.dt, g.math5 / 100)
    paired = pd.read_csv(
        docs.parents[2] / "runs/heldout-accuracy-correlation-20261127/longitudinal/paired-checkpoints.csv"
    )
    for name, g in paired.groupby("arm"):
        for bank in ["public_initial", "public_teacher"]:
            add(name, bank, g["update"], np.sqrt(g[bank].iloc[0]) - np.sqrt(g[bank]), g.macro5 / 100)
    d = pd.read_csv(out / "bao-eval.csv")
    for name, g in d[d.step.str.fullmatch("u[0-9]+")].groupby("run"):
        u = g.step.str[1:].astype(int)
        for score in ["raw", "strict"]:
            add(name + score, "updates", u, u, g[score])
    p = exp / "reuse-budget/checkpoint-accuracy/data"
    d = pd.read_csv(p / "accuracy.csv")
    d[["arm", "u"]] = d.checkpoint.str.extract(r"^(.+?)-(?:u|update)(\d+)$")
    for name, g in d.groupby("arm"):
        add(name, "updates3", g.u.astype(int), g.u.astype(int), g.macro)
    d = pd.read_csv(p / "historical-trajectories.csv")
    for (run, ds), g in d.groupby(["run_id", "dataset"]):
        add(run + ds, "outer", g.outer, g.outer, g["mean"])
    d = pd.read_csv(next(exp.glob("learning-signal/figures/e82-e83-e85*/validation.csv")))
    d = d.groupby(["run", "optimizer_update"])[["accuracy", "stop_rate"]].mean().reset_index()
    save(d, "b30")
    for run, g in d.groupby("run"):
        add(run, "updates5", g.optimizer_update, g.optimizer_update, g.accuracy)
    save(pd.DataFrame(rows, columns="arm axis n total slope r2 rising peak_u peak end steps x y".split()), "curves")


def comparisons():
    p = docs / "progress/data"
    j = pd.read_csv(p / "20261101/rq3-accuracy.csv").set_index("case")
    q = (
        pd.read_csv(exp / "rollout-policy/data/qwen-prefix-final-20261103/accuracy-per-prompt.csv")
        .groupby(["endpoint", "dataset"])
        .avg4.mean()
        .groupby(level=0)
        .mean()
    )
    h = pd.read_csv(p / "20261101/rq3-heldout.csv").query("bank=='S0' and domain=='math'")
    a = pd.DataFrame({k: j.macro5.filter(regex=f"^{k}-").rename(lambda s: s[2:]) for k in ["J", "P"]})
    a["I4"] = q
    for k in ("J", "P"):
        for case, g in h[h.pair == k].groupby("arm"):
            r = g.sort_values("outer").rkl
            a.loc[case, k + "_abs"] = np.log10(r.iloc[0] / r.iloc[-1])
    save(a.reset_index(), "sources")
    m = pd.read_csv(p / "20261112/mimo-accuracy.csv")
    m = m[m.dataset.isin(DATASETS)].groupby(["arm", "source"]).accuracy.mean().unstack()
    t = pd.read_csv(exp / "teacher-transfer/data/mimo-stage-20261104-final/accuracy.csv")
    m["teacher"] = t[t.dataset.isin(DATASETS) & (t.role == "teacher")].groupby("arm").accuracy.mean()
    m.loc["E91", "teacher"] = m.loc["E72", "teacher"]
    m.loc["E93", "teacher"] = m.loc["E71", "teacher"]
    h = pd.read_csv(p / "20261112/mimo-rkl.csv")
    for u in [32, 320]:
        g = h[h.optimizer_updates == u].set_index("arm")
        m[str(u)] = np.log10(g.initial_rkl / g.rkl)
    save(m.reset_index(), "mimo")


def fit():
    s = (exp / "teacher-transfer/appendix/task-scores.md").read_text()

    def table(part):
        data = {}
        for line in s.split(part)[1].split("###")[0].splitlines():
            if line.startswith(("| 1.5B", "| 7B")):
                ns, name, *v = map(str.strip, line.strip("|").split("|"))
                teacher, u = name.split(" / ")
                if part == "8.2 全部" and u != "64":
                    continue
                data[(float(ns[:-1]), teacher)] = list(v)
        return data

    tasks = table("8.2 全部")
    gt = table("8.4 最新")
    rows = []
    for key, v in tasks.items():
        ns, t = key
        nt = 7 if t in ["R1-7B", "Polaris", "Skywork", "Light"] else 1.5
        rows.append(
            [
                ns,
                nt,
                t.lower().replace(" v1", "").replace("r1-7b", "r7"),
                float(gt[key][1]) / 100,
                float(v[-1]) / 100,
                float(gt[key][0]) / 100,
            ]
        )
    a = pd.DataFrame(rows, columns="ns nt teacher gt g before".split())
    f = pd.read_csv(out / "bao-fixed.csv").query("panel=='Math' and budget==64 and student in ['r1','r7']")
    lookup = dict(zip(a.teacher, a["gt"], strict=True))
    lookup["r1"] = a.before.iloc[0]
    f["gt"] = f.teacher.map(lookup)
    f = f.dropna(subset=["gt"])
    stats = []
    for label, d, y in [
        ("error", a, 1 - a.g),
        ("observed", a, 1 - a[["before", "g"]].max(axis=1)),
        ("a64", f, f.a64),
        ("same_error", a[a.ns == a.nt].copy(), 1 - a.g[a.ns == a.nt]),
        ("uncapped_rate", f[f.nt <= f.ns].copy(), f.a64[f.nt <= f.ns]),
    ]:
        x = np.log(np.array([np.ones(len(d)), d.ns, np.minimum(d.ns, d.nt), 1 - d["gt"]]).T)
        x[:, 0] = 1
        for model, cols in [
            ("size_gt", [0, 1, 2, 3]),
            ("student_gt", [0, 1, 3]),
            ("student", [0, 1]),
            ("constant", [0]),
        ]:
            X = x[:, cols]
            Y = np.log(y.to_numpy())

            def estimate(mask, X=X, Y=Y):
                return np.linalg.lstsq(X[mask], Y[mask], rcond=None)[0]

            coef = estimate(np.ones(len(d), bool))
            for split, groups in [("train", None), ("loo", np.arange(len(d))), ("teacher", d.teacher.to_numpy())]:
                pred = X @ coef
                if groups is not None:
                    for k in np.unique(groups):
                        pred[groups == k] = X[groups == k] @ estimate(groups != k)
                z = np.exp(pred)
                d[label + "_" + model + "_" + split] = z
                stats.append(
                    [
                        label,
                        model,
                        split,
                        len(y),
                        np.linalg.matrix_rank(X),
                        1 - np.sum((Y - pred) ** 2) / np.sum((Y - Y.mean()) ** 2),
                        1 - np.sum((y - z) ** 2) / np.sum((y - y.mean()) ** 2),
                        np.mean(abs(y - z)),
                        np.mean((y - z) ** 2) ** 0.5,
                        pd.Series(z).corr(pd.Series(y.to_numpy()), method="spearman") if np.ptp(z) > 0 else np.nan,
                        *coef,
                    ]
                )
    contrast = a[a.ns == 1.5]
    contrast = contrast[contrast.nt == 1.5].iloc[:, :6].merge(contrast[contrast.nt == 7].iloc[:, :6], how="cross")
    contrast["gap_pp"] = 100 * abs(contrast.gt_x - contrast.gt_y)
    contrast["win"] = contrast.g_x > contrast.g_y
    save(contrast, "contrasts")
    save(a, "tasks")
    save(f, "rates")
    save(pd.DataFrame(stats, columns="target model split n rank logR2 R2 mae rmse rho c0 c1 c2 c3".split()), "fit")


def audit_counts():
    """Summarize dependent contrasts without treating them as independent experiments."""
    pairs = pd.read_csv(out / "bao-pairs.csv")
    pairs["both"] = (pairs.d64 > 0) & (pairs.dpeak > 0)
    keys = ["panel", "budget", "rule"]
    stats = pairs.groupby(keys).size().rename("n").to_frame()
    for col in ["d16", "d64", "dpeak", "dfinal", "both"]:
        stats[col] = pairs[col].gt(0).groupby([pairs[k] for k in keys]).sum()
    save(stats.reset_index(), "wins")
    trajectory = pd.read_csv(out / "bao-curves.csv")
    trajectory["strict"] = trajectory.arm.str.contains("strict")
    trajectory["positive_fit"] = (trajectory.slope > 0) & (trajectory.r2 >= 0.8)
    trajectory["joint"] = trajectory.positive_fit & trajectory.rising
    windows = []
    for label, frame in [
        ("first3", trajectory[trajectory.n == 3]),
        ("all", trajectory[trajectory.n == trajectory.total]),
    ]:
        g = frame.groupby(["axis", "strict"])
        windows.append(
            g.agg(
                count=("n", "size"),
                median=("r2", "median"),
                positive_fit=("positive_fit", "sum"),
                rising=("rising", "sum"),
                joint=("joint", "sum"),
            )
            .reset_index()
            .assign(window=label)
        )
    save(pd.concat(windows), "windows")
    tangent = (
        docs.parents[2] / "runs/lr-sweep-20261214/decision-20261215/tangent-smoke/qwen-fkl-lr1e5-u240-20261214-u80.csv"
    )
    t = pd.read_csv(tangent)
    print("fixed-prefix KL", len(t), t.kl_to_base.mean(), np.sqrt(t.kl_to_base.mean()))
    fit_stats = pd.read_csv(out / "bao-fit.csv")
    assert (fit_stats.c0 != 0).any()
    assert (fit_stats.loc[fit_stats.model == "constant", "rank"] == 1).all()
    assert np.isclose(
        fit_stats.query("target=='error' and model=='size_gt' and split=='loo'").R2.item(), 0.50758, atol=1e-5
    )


if __name__ == "__main__":
    extra()
    inventory()
    evaluations()
    fixed()
    curves()
    comparisons()
    fit()
    audit_counts()
