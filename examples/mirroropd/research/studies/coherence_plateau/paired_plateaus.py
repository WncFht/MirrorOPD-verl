# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Construct matched fixed-prefix and free-generation panels for the OPD manuscript."""

import argparse
import hashlib
import io
import re
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

HERE = Path(__file__).resolve().parent
HOME = HERE.parents[2] if not (HERE / "data/long.csv").exists() else HERE
RUNS = HOME.parents[1] / "runs"
OUT = HERE / "data" if HOME == HERE else HOME / "docs/manuscript/kl-diagnostics/data"
LONG = "qwen-full-kl-b256-r16-960u-20261204"
FORK = RUNS / "reuse-compare-20261124"
COUNTS = {"MATH-500": 500, "DAPO": 256, "AMC23": 40, "AIME24": 30, "AIME25": 30, "AIME26": 30}
DELTA = 0.001
N = 10000
TASKS = ["raw", "s8", "s24", "repeat", "cap"]
METRICS = ["ri", "rt", "fi", "ft"]


def save(name, data):
    pd.DataFrame(data).to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")


def extract():
    paths = []

    def load(path):
        blob = path.read_bytes()
        paths.append(dict(path=path.relative_to(HOME.parents[2]), sha256=hashlib.sha256(blob).hexdigest()))
        return blob

    ids = None

    def panel(folder, u):
        nonlocal ids
        file = folder / "evaluation-256-64/events" / f"outer-{u:03d}" / "rkl.parquet"
        df = pd.read_parquet(io.BytesIO(load(file))).set_index(["source_id", "bank"]).sort_index()
        identity = df[["tokens", "dataset", "measure_id", "trajectory_id"]]
        if ids is None:
            ids = identity
        assert ids.equals(identity) and len(df) == 320 and df.index.is_unique and df.tokens.min() > 0
        out = df.xs("public_initial", level="bank")[["dataset"]].copy()
        for key in ("r", "f"):
            field = key + "kl_sum"
            if field not in df:
                continue
            per = (df[field] / df.tokens).unstack()
            assert per.public_initial.count() == 256 and per.public_teacher.count() == 64
            out[key + "i"] = per.public_initial
            out[key + "t"] = per.public_teacher
        return out

    scores = []
    for k in ("rkl", "fkl"):
        folder = RUNS / LONG / f"qwen4bi-{k}-full-b256-r16"
        for u in range(0, 961, 16):
            frame = panel(folder, u // 16)
            if u:
                src = RUNS / (LONG + "-evaluations") / "checkpoints" / f"{folder.name}-u{u:03d}" / "results"
                assert orjson.loads(load(src / "inputs.json"))["protocols"]["math"]["max_new_tokens"] == 24576
                records = []
                for line in load(src / "scores.jsonl").splitlines():
                    r = orjson.loads(line)
                    y = r["score"]
                    stop = r["finish_reason"]
                    assert stop in ("stop", "length", "repetition") and y in (0, 1)
                    records.append(
                        [
                            r["source_id"],
                            r["dataset"],
                            r["sample_index"],
                            y,
                            y * (stop == "stop" and r["response_tokens"] <= 8192),
                            y * (stop == "stop"),
                            stop == "repetition",
                            stop == "length",
                        ]
                    )
                a = pd.DataFrame(records, columns=["source_id", "dataset", "sample", *TASKS])
                assert len(a) == 3120 and not a.duplicated(["source_id", "sample"]).any()
                a = a.groupby(["source_id", "dataset"])[TASKS].mean().reset_index().set_index("source_id")
                assert len(a) == 570 and len(a.index.intersection(frame.index)) == 160
                frame = (
                    frame.reset_index()
                    .merge(a.reset_index(), on=["source_id", "dataset"], how="outer", validate="one_to_one")
                    .set_index("source_id")
                )
                assert len(frame.dropna()) == 40
            scores.append(frame.assign(arm=k, u=u))

    def anon(parts):
        table = pd.concat(parts).reset_index()
        table["q"] = pd.factorize(table.source_id, sort=True)[0]
        return table.drop(columns="source_id")

    save("long", anon(scores))

    branches = []
    for name, start, end in [
        ("online", 480, 640),
        ("initial_rollout", 480, 640),
        ("teacher_rollout", 480, 560),
        ("teacher_to_current", 560, 640),
        ("reuse2", 480, 640),
        ("fork8", 480, 640),
    ]:
        folder = FORK / name if name != "online" else RUNS / "online480-bsud-quicksilver-glrm-7-online480/online"
        for u in range(start, end + 1, 4):
            p = panel(folder, u)
            branches.append(p.assign(arm=name, u=u))
    save("branches", anon(branches))

    sources = []
    tasks = []
    for collection in ["prefix-expanded", "qwen-prefix-six"]:
        for file in sorted((HOME / "research-evidence" / collection).rglob("outer-040/fixed/per-question.json")):
            m = re.search("prefix-science-([JPQ])-([A-Z0]+)-", str(file))
            if not m:
                continue
            pair, src = m.groups()
            for row in orjson.loads(load(file)):
                if row["domain"] != "math":
                    continue
                stat = row["stats"]["all"]
                assert stat["tokens"] == row["length"] and row["step"] == 640
                sources.append(
                    dict(
                        pair=pair,
                        arm=src,
                        q=row["id"],
                        bank="i" if row["source"] == "S0" else "t",
                        tokens=stat["tokens"],
                        r=stat["rkl"] / 1024,
                        js=stat["js"] / 1024,
                    )
                )
            for line in load(file.parents[1] / "accuracy/records.jsonl").splitlines():
                r = orjson.loads(line)
                tasks.append(
                    dict(
                        pair=pair,
                        arm=src,
                        q=r["prompt_id"],
                        dataset=r["data_source"],
                        sample=r["sample_index"],
                        acc=r["score"],
                    )
                )
    d = pd.DataFrame(sources)
    assert len(d) == 18 * 128 and d.groupby(["pair", "bank", "q"]).tokens.nunique().max() == 1
    save("sources", d)
    d = pd.DataFrame(tasks)
    assert len(d) == 18 * 2520 and not d.duplicated(["pair", "arm", "dataset", "q", "sample"]).any()
    save("source_tasks", d.groupby(["pair", "arm", "dataset", "q"]).acc.mean().reset_index())
    source = HOME.parents[2] / "mirroropd_store/analyses/token_transfer_20261216/decision_forks/paired.csv"
    forks = pd.read_csv(io.BytesIO(load(source)))
    save(
        "actions",
        forks[
            [
                "key",
                "model",
                "qid",
                "ds",
                "seq",
                "pos",
                "source",
                "p",
                "q",
                "p_at_p",
                "q_at_p",
                "p_at_q",
                "q_at_q",
                "p_score",
                "q_score",
                "p_reason",
                "q_reason",
                "p_length",
                "q_length",
            ]
        ],
    )
    save("inputs", paths)


def draw(frame, macro=True):
    # Stratified paired bootstrap. The same question carries both banks and all checkpoints.
    rng = np.random.default_rng(20261216)
    blocks = []
    for dataset, g in frame.groupby("dataset"):
        n = len(g)
        weight = 1 / frame.dataset.nunique() if macro else COUNTS[dataset] / sum(COUNTS.values())
        a = np.vstack((np.ones(n), rng.multinomial(n, np.ones(n) / n, size=N)))
        blocks.append((g.index, a * weight / n))
    return pd.DataFrame(np.hstack([w for _, w in blocks]), columns=np.concatenate([idx for idx, _ in blocks]))[
        frame.index
    ].values


def estimate(w, x):
    sample = w @ np.asarray(x)
    lo, hi = np.quantile(sample[1:], [0.025, 0.975])
    return [sample[0], lo, hi]


def contrast(d):
    i, t = d.T
    return dict(
        i=i.mean(),
        t=t.mean(),
        mean=(i + t).mean() / 2,
        tilt=(i - t).mean() / 2,
        trade=int(((i > 0) & (t < 0)).sum()),
        opposite=int(((i < 0) & (t > 0)).sum()),
        joint=int(((i < 0) & (t < 0)).sum()),
        harm=int(((i > 0) & (t > 0)).sum()),
        trade1=int(((i > DELTA) & (t < -DELTA)).sum()),
        joint1=int(((i < -DELTA) & (t < -DELTA)).sum()),
        abs_tilt=np.mean(abs(i - t)) / 2,
    )


def swaps(d):
    assert d.key.is_unique and len(d) == 798 and d.qid.nunique() == 30
    margin = d.p_at_p - d.p_at_q
    d["r_gain"] = margin * np.log(d.q_at_q / d.q_at_p)
    d["f_gain"] = (d.q_at_q - d.q_at_p) * np.log(d.p_at_p / d.p_at_q)
    assert (margin > 0).all() and (d.q_at_q > d.q_at_p).all()
    assert np.isfinite(d[["r_gain", "f_gain"]]).all().all()
    d["strict"] = d.q_score * (d.q_reason == "stop") - d.p_score * (d.p_reason == "stop")
    d["weighted"] = d.strict * margin
    d["both_stop"] = (d.q_reason == "stop") & (d.p_reason == "stop")
    d["minimum"] = d[["r_gain", "f_gain"]].min(axis=1)
    save("swaps", d)
    result = []
    for arm, g in d.groupby("model"):
        for group, sub in [
            ("all", g),
            ("natural", g[g.both_stop]),
            ("above_0.1", g[g.minimum > 0.1]),
            ("above_0.5", g[g.minimum > 0.5]),
            ("above_1", g[g.minimum > 1]),
        ]:
            q = sub.groupby("qid")[["strict", "weighted"]].mean()
            w = draw(q.assign(dataset="all"))
            change, lo, hi = estimate(w, q.strict * 100)
            mass, lower, upper = estimate(w, q.weighted * 100)
            result.append(
                dict(
                    arm=arm,
                    subset=group,
                    n=len(sub),
                    prompts=len(q),
                    rescues=int((sub.strict == 1).sum()),
                    harms=int((sub.strict == -1).sum()),
                    ties=int((sub.strict == 0).sum()),
                    effect=change,
                    lo=lo,
                    hi=hi,
                    mass=mass,
                    mass_lo=lower,
                    mass_hi=upper,
                    median_min=sub.minimum.median(),
                )
            )
    save("swap_summary", result)


def summary():
    def read(file):
        return pd.read_csv(OUT / (file + ".csv"))

    swaps(read("actions"))
    s = read("sources")
    a = read("source_tasks")
    srows = []
    for p, g in s.groupby("pair"):
        b = g.pivot(index="q", columns=["arm", "bank"], values="r")
        task = a[a.pair == p].pivot(index=["dataset", "q"], columns="arm", values="acc").reset_index().set_index("q")
        assert b.shape == (64, 12) and not b.isna().any().any() and not task.isna().any().any()
        w = draw(task)
        for src in ["S0", "S", "TM", "LM", "PM", "T"]:
            diff = (b[src] - b["S"])[["i", "t"]].values
            acc, lo, hi = estimate(w, 100 * (task[src] - task["S"]))
            srows.append(
                dict(
                    pair=p,
                    source=src,
                    ri=b[src].i.mean(),
                    rt=b[src].t.mean(),
                    accuracy=100 * task.groupby("dataset")[src].mean().mean(),
                    delta=acc,
                    lo=lo,
                    hi=hi,
                    **contrast(diff),
                )
            )
    save("six", srows)
    d = read("branches")
    b = d.set_index(["arm", "u", "q"]).sort_index()
    v = b.loc["online", 480]
    both = v.dropna().index
    w = draw(v.dropna().assign(dataset="paired"))
    result = []
    for (arm, u), g in b.groupby(level=[0, 1]):
        x = g.droplevel([0, 1])
        diff = (x.loc[both, ["ri", "rt"]] - b.loc["online", u].loc[both, ["ri", "rt"]]).values
        assert len(diff) == 64 and np.isfinite(diff).all()
        if u == 480:
            assert not diff.any()
        i, t = diff.T
        out = contrast(diff)
        for name, arr in [("avg", (i + t) / 2), ("tilt", (i - t) / 2), ("i", i), ("t", t)]:
            _, out[name + "_lo"], out[name + "_hi"] = estimate(w, arr)
        result.append(dict(arm=arm, u=u, **out))
    save("switch", result)

    panel_data = read("long")
    task = panel_data.dropna(subset=["raw"]).set_index(["arm", "u", "q"]).sort_index()
    r = panel_data.dropna(subset=METRICS).set_index(["arm", "u", "q"]).sort_index()
    windows = [(16, 160), (176, 320), (336, 640), (656, 960)]
    paired = []
    scores = []
    traj = []

    def phase(df, arm, window, cols):
        z = df.loc[arm].loc[window[0] : window[1], cols]
        return z.groupby(level="q").mean()

    def record(label, a0, a1, arm, mode):
        gains = a0[METRICS] - a1[METRICS]
        assert len(gains) == 64 and gains.notna().all().all()
        low = gains.min(axis=1)
        out = dict(
            arm=arm,
            window=label,
            mode=mode,
            n=len(gains),
            all4=int((low > 0).sum()),
            all1=int((low > 0.001).sum()),
            all3=int((low > 0.003).sum()),
            all5=int((low > 0.005).sum()),
            avg=gains.mean(axis=1).mean(),
            floor=low.mean(),
            median=low.median(),
            **gains.mean().to_dict(),
        )
        for direction in ["r", "f"]:
            mask = gains[[direction + "i", direction + "t"]].min(axis=1) > 0
            out[direction + "both"] = int(mask.sum())
        paired.append(out)

    for arm in ["rkl", "fkl"]:
        for u in range(16, 961, 16):
            z = r.loc[arm, u]
            prev = r.loc[arm, u - 16]
            record(str(u), prev, z, arm, "step16")
            traj.append(
                dict(
                    arm=arm,
                    u=u,
                    **z[METRICS].mean().to_dict(),
                    **(100 * task.loc[arm, u].groupby("dataset")[TASKS].mean().mean()).to_dict(),
                )
            )
        for start, end in [(0, 160), (160, 320), (320, 640), (640, 960), (160, 960), (320, 960), (880, 960)]:
            record(f"{start}-{end}", r.loc[arm, start], r.loc[arm, end], arm, "point")
        for j in range(1, 4):
            record(
                str(windows[j][1]),
                phase(r, arm, windows[j - 1], METRICS),
                phase(r, arm, windows[j], METRICS),
                arm,
                "phase",
            )
        for span in [80, 160, 320]:
            for end in range(640 + span, 961, 16):
                record(f"{end - span}-{end}", r.loc[arm, end - span], r.loc[arm, end], arm, "rolling")
    save("joint", paired)
    save("trajectory", traj)
    for arm1, j, arm0, h in [(k, j, k, j - 1) for k in ("rkl", "fkl") for j in range(1, 4)] + [
        ("fkl", j, "rkl", j) for j in range(4)
    ]:
        for n in [570, 160, 40]:
            reader = task.loc["rkl", 16]
            if n < 570:
                eligible = (
                    panel_data[(panel_data.arm == "rkl") & (panel_data.u == 16)]
                    .dropna(subset=["ri" if n == 160 else "rt"])
                    .q
                )
                reader = reader[reader.index.isin(eligible)]
            assert len(reader) == n
            w = draw(reader)
            after = phase(task, arm1, windows[j], TASKS).loc[reader.index]
            before = phase(task, arm0, windows[h], TASKS).loc[reader.index]
            change = after - before
            change["late"] = change.s24 - change.s8
            change["credit"] = change.raw - change.s24
            for key in change:
                est, lo, hi = estimate(w, 100 * change[key])
                scores.append(
                    dict(
                        arm=arm1,
                        end=windows[j][1],
                        ref=arm0,
                        start=windows[h][1],
                        n=n,
                        metric=key,
                        delta=est,
                        lo=lo,
                        hi=hi,
                    )
                )
    save("accuracy", scores)
    sensitivity = []
    for arm in ("fkl", "rkl"):
        for old, new in [
            ((176, 320), (336, 640)),
            ((176, 320), (336, 480)),
            ((176, 320), (496, 640)),
            ((320, 320), (640, 640)),
            ((336, 640), (656, 960)),
            ((0, 0), (960, 960)),
            ((160, 160), (960, 960)),
        ]:
            gain = phase(r, arm, old, METRICS) - phase(r, arm, new, METRICS)
            floor = gain.min(axis=1)
            detail = dict(
                arm=arm,
                old=str(old),
                new=str(new),
                minimum=floor.min(),
                positive=int((floor > 0).sum()),
                median=floor.median(),
            )
            if old[0]:
                change = (phase(task, arm, new, TASKS) - phase(task, arm, old, TASKS)) * 100
                common = change.index.intersection(floor.index)
                a = change.loc[common, "s24"].round(9)
                detail.update(
                    n=len(a),
                    shared_positive=int((floor.loc[common] > 0).sum()),
                    up=int((a > 0).sum()),
                    down=int((a < 0).sum()),
                    tied=int((a == 0).sum()),
                    unweighted=a.mean(),
                )
                dataset = task.loc[arm, 16].dataset
                for field, y in [("paired", a), ("all", change.s24)]:
                    w = draw(dataset.loc[y.index].to_frame())
                    detail[field], detail[field + "_lo"], detail[field + "_hi"] = estimate(w, y)
                if new == (336, 640) and old == (176, 320):
                    save("matched_" + arm, gain.join(change, how="inner").join(dataset).reset_index())
            sensitivity.append(detail)
    save("sensitivity", sensitivity)
    base = b.loc["online", 480]
    ref = HOME / "docs/experiments/learning-signal/loss-gradient/data/plateau-essence/p1_p2_reuse_curves.csv"
    check = []
    for (arm, u), part in b.groupby(level=[0, 1]):
        z = part.droplevel([0, 1])
        assert z.index.equals(base.index)
        values = {}
        for metric in ("ri", "rt"):
            cells = z.groupby("dataset")[metric].mean()
            values[metric] = sum(cells[key] * weight for key, weight in COUNTS.items()) / sum(COUNTS.values())
        check.append(dict(arm=arm, u=u, **values))
    val = pd.DataFrame(check)
    if ref.is_file():
        joined = val.merge(pd.read_csv(ref), left_on=["arm", "u"], right_on=["run", "update"], validate="one_to_one")
        assert len(joined) == len(val)
        assert (joined.ri - joined.initial256_rkl).abs().max() < 1e-9 and (
            joined.rt - joined.teacher64_rkl
        ).abs().max() < 1e-9
    save("original_weights", val)
    p = np.array([0.15, 0.70, 0.15])
    q = np.array([0.16, 0.81, 0.03])
    f = q - p
    g = p * (np.log(q / p) - p @ np.log(q / p))
    assert f @ g > 0 and all(x[0] < p @ x for x in (f, g))
    assert (len(srows), len(traj), len(result)) == (18, 120, 206)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--extract", action="store_true")
    if cli.parse_args().extract:
        extract()
    summary()
