# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Outcome variance, independent-slot stratification and diagnostic comparisons from saved tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NEAR = ["justrl", "nemotron", "brorl", "deepscaler", "deepcoder"]
FAR = ["polaris", "r7", "light", "skywork"]
FIELDS = ["0/3", "1-2/3", "3/3"]
DRAWS = 10000


def write(out, name, rows):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.10g")


def weights(tasks):
    rng = np.random.default_rng(20261216)
    w = np.ones((DRAWS + 1, len(tasks)))
    for t in sorted(set(tasks)):
        i = np.flatnonzero(tasks == t)
        w[1:, i] = rng.multinomial(len(i), np.ones(len(i)) / len(i), size=DRAWS)
        w[:, i] /= len(i) * len(set(tasks))
    return w


def estimate(row, name, samples):
    row[name] = 100 * samples[0]
    row[name + "_lo"], row[name + "_hi"] = 100 * np.quantile(samples[1:], [0.025, 0.975])


def split(trials, cohort, refs):
    scores = []
    contrasts = []
    influence = []
    assert not trials.duplicated(["model", "q", "ix"]).any()
    assert trials.groupby(["task", "q", "ix"]).seed.nunique().max() == 1
    for outcome in ("raw", "strict", "strict8"):
        t = trials.copy()
        if outcome != "raw":
            t.hit *= t.stop.eq("stop") & (t.length <= (8192 if outcome == "strict8" else 31744))
        mat = t.pivot(index=["task", "q", "ix"], columns="model", values="hit").sort_index()
        assert mat.shape[0] == 2520 and mat.notna().all().all()
        assert (mat.index.get_level_values("ix").values.reshape(-1, 4) == np.arange(4)).all()
        tasks = mat.index.get_level_values(0).values[::4]
        w = weights(tasks)
        models = {key: mat[key].to_numpy().reshape(-1, 4).astype(float) for key in mat.columns}
        if cohort == "u64":
            b = models["r1"]
            for key, values in refs.iterrows():
                models["post-" + key] = models.pop(values["name"])
                if outcome == "raw":
                    assert np.isclose(100 * w[0] @ (models["post-" + key] - b).mean(1), values.gain_pp)
            for label, keys in [("near", NEAR), ("far", FAR), ("far3", FAR[:-1])]:
                for prefix in ("", "post-"):
                    models[prefix + label] = np.mean([models[prefix + k] for k in keys], axis=0)
            pairs = [("post-near", "post-far"), ("post-near", "post-far3"), ("near", "far")]
            pairs.extend(("post-near", "post-" + j) for j in FAR)
        else:
            b = models["S0"]
            names = ["Q"] if cohort == "Qwen" else ["J", "P"]
            pairs = [(key, key + "-S") for key in names] + [(key + "-S", key + "-T") for key in names]
            if cohort == "R1":
                pairs.extend(("J-" + k, "P-" + k) for k in ["S", "T", "S0", "LM", "PM", "TM"])
                for arm in ["J", "P"]:
                    models["source-effect-" + arm] = models[arm + "-S"] - models[arm + "-T"]
                pairs.append(("source-effect-P", "source-effect-J"))
        k = b.sum(1, keepdims=True) - b
        base = {"cohort": cohort, "outcome": outcome}
        effects = {}
        for label, mask in zip(["all", *FIELDS], [np.ones_like(k), k == 0, (k > 0) & (k < 3), k == 3], strict=True):
            mass = w @ mask.mean(1)
            assert mass.min() > 0
            z = np.column_stack([(mask * a).mean(1) for a in models.values()])
            res = (w @ z) / mass[:, None]
            before = (w @ (b * mask).mean(1)) / mass
            for i, model in enumerate(models):
                if model.startswith("source-effect-"):
                    continue
                rec = dict(**base, group=label, model=model, weight=mass[0], n_prompts=int((mask.sum(1) > 0).sum()))
                estimate(rec, "acc", res[:, i])
                estimate(rec, "gain", res[:, i] - before)
                scores.append(rec)
            for left, right in pairs:
                j = list(models).index(left)
                h = list(models).index(right)
                diff = res[:, j] - res[:, h]
                effects[left, right, label] = diff
                r = dict(**base, group=label, left=left, right=right)
                estimate(r, "delta", diff)
                estimate(r, "contribution", diff * mass)
                contrasts.append(r)
                if label != "all":
                    for omitted in sorted(set(tasks)):
                        ww = w[0] * (tasks != omitted)
                        influence.append(
                            dict(**r, omitted=omitted, remaining=100 * (ww @ (z[:, j] - z[:, h])) / (ww @ mask.mean(1)))
                        )
        for left, right in pairs:
            for group in [FIELDS[0], FIELDS[2]]:
                rec = dict(**base, group="mixed minus " + group, left=left, right=right)
                estimate(rec, "delta", effects[left, right, FIELDS[1]] - effects[left, right, group])
                contrasts.append(rec)
    return scores, contrasts, influence


def series(src, out):
    raw = pd.read_csv(src / "long-counts.csv")
    assert len(raw) == 120 * 570 and raw.groupby(["arm", "u"]).n.sum().eq(3120).all()
    rows = []
    dif = []
    for arm, g in raw.groupby("arm"):
        for y in ("raw", "strict", "s8"):
            accum = {}
            for end, start in [(160, 0), (320, 160), (640, 320), (960, 640)]:
                v = g[(g.u > start) & (g.u <= end)].copy()
                v["rate"] = v[y] / v.n
                v["var"] = v[y] * (v.n - v[y]) / (v.n * (v.n - 1))
                s = v.groupby(["task", "q"])[["rate", "var"]].mean()
                assert len(s) == 570
                w = weights(s.index.get_level_values(0).to_numpy())
                mean = w @ s.values
                accum[end] = mean
                row = dict(arm=arm, metric=y, end=end)
                estimate(row, "accuracy", mean[:, 0])
                estimate(row, "variance_x100", mean[:, 1])
                rows.append(row)
                if start:
                    r = dict(arm=arm, metric=y, start=start, end=end)
                    estimate(r, "accuracy", mean[:, 0] - accum[start][:, 0])
                    estimate(r, "variance_x100", mean[:, 1] - accum[start][:, 1])
                    dif.append(r)
    write(out, "windows", rows)
    write(out, "window-changes", dif)


def run(src, out):
    out.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(src / "r1-refs.csv").set_index("teacher")
    old = pd.read_csv(src / "r1-trials.csv")
    new = pd.read_csv(src / "online-trials.csv")
    dev = new[new.task == "DAPO-heldout"].copy()
    new = new[new.task != "DAPO-heldout"]
    assert len(old) == 52920 and len(new) == 57960
    assert len(dev) == 18 * 256 and dev.model.str.endswith("@320").all()
    assert dev.groupby(["pair", "model"]).q.nunique().eq(64).all()
    assert not dev.duplicated(["pair", "model", "q", "ix"]).any()
    dev["strict"] = dev.hit * dev.stop.eq("stop")
    dev["strict8"] = dev.strict * dev.length.le(8192)
    write(out, "dapo320", dev.groupby(["pair", "model"])[["hit", "strict", "strict8"]].mean().mul(100).reset_index())
    panels = [split(old, "u64", ref)] + [split(d, name, ref) for name, d in new.groupby("pair")]
    for name, rows in zip(["scores", "contrasts", "omit-task"], zip(*panels, strict=True), strict=True):
        write(out, name, [r for part in rows for r in part])
    series(src, out)


def geometry(src, out):
    d = []
    pairs = json.loads((src / "pairs.json").read_text())
    panel = json.loads((src / "priority-panel-pairs.json").read_text())
    for k, v in pairs.items():
        t = v["outcomes"]["teacher/math"]
        s = v["outcomes"]["initial/math"]
        row = dict(
            pair=k,
            stage=v["teacher_stage"],
            student=v["student_group"],
            teacher=v["teacher"],
            initial=s["initial"],
            initial_gain=s["relative"],
            teacher_gain=t["relative"],
            teacher_start=t["initial"],
            teacher_end=t["final"],
            teacher_amplitude=v["features"].get("teacher_global_amplitude"),
            **panel[k],
        )
        d.append(row)
    z = pd.DataFrame(d)
    write(out, "geometry", z)
    rows = []
    for name in ["teacher_amplitude", *panel["E94"].keys()]:
        for target in ["teacher_gain", "initial_gain", "teacher_end"]:
            piece = z[[name, target, "stage"]].dropna()
            ranks = piece[[name, target]].rank()
            residual = ranks - ranks.groupby(piece.stage).transform("mean")
            obj = dict(
                metric=name,
                outcome=target,
                n=len(piece),
                pooled=ranks.corr().iat[0, 1],
                centered=residual.corr().iat[0, 1],
            )
            for stage in ["RL", "SFT"]:
                obj[stage] = piece.loc[piece.stage == stage, [name, target]].corr(method="spearman").iat[0, 1]
            rows.append(obj)
    write(out, "geometry-associations", rows)
    records = []
    for key, v in json.loads((src / "coherence.json").read_text()).items():
        bb = v["raw"]["backbone_28L"]
        if bb["E_norm2"] > 0:
            assert np.isclose(bb["D"], bb["signal_norm2"] / bb["E_norm2"])
        records.append(
            dict(name=key, source=v["meta"]["source"], loss=v["mean_loss"], n=v["meta"]["n_questions"], **bb)
        )
    write(out, "coherence", records)
    records = []
    for file in ["toy", "interventions"]:
        for arm, runs in json.loads((src / (file + ".json")).read_text()).items():
            for experiment in runs:
                records.extend(dict(arm=arm, seed=experiment["seed"], **point) for point in experiment["history"])
    df = pd.DataFrame(records)
    write(out, "toy-summary", df.groupby(["arm", "step"]).mean().drop(columns=["seed"]).reset_index())
    write(
        out,
        "cka",
        pd.DataFrame(json.loads((src / "cka.json").read_text())["checkpoints"])[
            ["arm", "label", "step", "mean_cka_vs_u0", "mean_cka_vs_teacher"]
        ],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--inputs", type=Path, default=Path("inputs"))
    cli.add_argument("--out", type=Path, default=Path("tables"))
    args = cli.parse_args()
    run(args.inputs, args.out)
    geometry(args.inputs, args.out)
