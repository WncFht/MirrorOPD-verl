# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Teacher swaps at different deadlines and outcome-conditioned tests using four distinct slots."""

import argparse
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from content_controls import ratios, substantive
from transfer_content import compare, designs, features, load_panel, reduce


def sweep(data, panel, name, ts, ss):
    cap = 24576 if panel == "online480" else 31744
    budget = []
    acc = []
    # The original evaluation cap equals the rightmost deadline. This is a readout, no redecoding.
    for end in (2048, 4096, 6144, 8192, 10240, 12288, 16384, 20480, 24576, 31744):
        if end > cap:
            continue
        valid = data.length <= end
        vals = data.assign(by=data.strict * valid, ended=data.stop * valid)
        if end == cap:
            assert np.array_equal(vals.by, data.strict)
        base = (
            vals.groupby(["model", "task"])[["by", "ended", "strict", "stop", "length"]].mean().groupby("model").mean()
        )
        for row in base.itertuples():
            acc.append(
                dict(
                    panel=panel,
                    group=name,
                    deadline=end,
                    model=row.Index,
                    success=row.by,
                    ended=row.ended,
                    strict=row.strict,
                    stop=row.stop,
                    length=row.length,
                )
            )
        blocks = {}
        split = {}
        for task, g in vals.groupby("task"):
            n = g.slot.nunique()
            matrix = features(g, "by")
            c = {m: matrix[i] for m, i in g.groupby("model").indices.items()}
            a = []
            b = []
            for i, j in combinations(range(len(ts)), 2):
                t = c[ts[i]] - c[ts[j]]
                s = c[ss[i]] - c[ss[j]]
                a.append(compare(s, t, n) / 2)
                b.append(compare(t, t, n) / 2)
            blocks[task] = np.mean(a, axis=0)
            split[task] = np.mean(b, axis=0)
        if end == 8192:
            early = blocks
        signal = reduce(split)
        budget.append(
            dict(
                panel=panel,
                group=name,
                deadline=end,
                **reduce(blocks),
                teacher=signal["net"],
                teacher_lo=signal["net_lo"],
                teacher_hi=signal["net_hi"],
            )
        )
    diff = reduce({task: early[task] - blocks[task] for task in blocks})
    return budget, acc, dict(panel=panel, group=name, **diff)


def independent(g, ts, ss, feature, labels):
    """Estimate E[own-swap | selection] from four different repeats on each question, same task."""
    enc = features(g, feature)
    n = g.slot.nunique()
    idx = g.groupby("model").indices
    reps = np.array(list(permutations(range(n), 4)))
    i, j, k, last_slot = reps.T
    nq = g.q.nunique()
    questions = np.arange(nq)[:, None]
    out = {}
    arms = ss + ts
    assert len(set(arms)) == 4
    sim = {}
    for s in ss:
        for t in ts:
            m = enc[idx[s]] @ enc[idx[t]].T
            # Each block has n student rows and n teacher columns for a common question.
            r = np.arange(nq * n)
            sim[s, t] = m.toarray()[r[:, None], (r // n)[:, None] * n + np.arange(n)].reshape(nq, n, n)
    a, b = ss
    c, d = ts
    effect = (
        sim[a, c][questions, i, k]
        - sim[a, d][questions, i, last_slot]
        + sim[b, d][questions, j, last_slot]
        - sim[b, c][questions, j, k]
    ) / 2
    lengths = g.length.to_numpy()
    ls = [lengths[idx[m]].reshape(nq, n)[:, col] for m, col in zip(arms, reps.T, strict=True)]
    matched = np.ones(effect.shape, dtype=bool)
    for u, v in [(0, 1), (2, 3)]:
        matched &= 4 * np.maximum(ls[u], ls[v]) <= 5 * np.minimum(ls[u], ls[v])
    for key, indicator in labels.items():
        ok = np.ones(effect.shape, dtype=bool)
        for m, col in zip(arms, reps.T, strict=True):
            ok &= indicator[idx[m]].reshape(nq, n)[:, col]
        out[key] = ((ok * effect).mean(axis=1), ok.mean(axis=1))
        if key == "all_correct":
            ok &= matched
            out["correct_close_lengths"] = ((ok * effect).mean(axis=1), ok.mean(axis=1))
    return out


def check_slots(data, panel, name, ts, ss):
    part = data[data.model.isin(ts + ss)].copy()
    part["filtered"] = part.arithmetic1024.map(substantive)
    part["first"] = part.verified.map(lambda y: y[:1])
    rows = []
    for feat in [
        "short8",
        "arithmetic1024",
        "filtered",
        "numbers1024",
        "tools1024",
        "verified",
        "inclusive",
        "first3",
        "first",
    ]:
        selections = {}
        for _, g in part.groupby("task"):
            assert g.groupby("q").seed.nunique().eq(g.slot.nunique()).all()
            correct = g.strict.eq(1).to_numpy()
            reaches = g.length.ge(1024).to_numpy()
            present = g[feat].map(bool).to_numpy()
            masks = {
                "all": np.ones(len(g), bool),
                "all_correct": correct,
                "all_reach_1024": reaches,
                "all_correct_reach": correct & reaches,
                "all_positive": present,
                "all_positive_correct": present & correct,
            }
            if feat == "short8":
                masks = {"all": masks["all"], "all_correct": correct}
            for k, v in independent(g, ts, ss, feat, masks).items():
                selections.setdefault(k, []).append(v)
        for key, blocks in selections.items():
            if sum((d > 0).sum() for _, d in blocks) < 2:
                continue
            rows.append(dict(panel=panel, group=name, feature=feat, selection=key, **ratios(blocks)))
    return rows


def main(folder, out):
    deadlines = []
    scores = []
    change = []
    controls = []
    for panel, group in [("fixed64", "same5"), ("online480", "480"), ("online640", "S")]:
        _, ts, ss = next(item for item in designs(panel) if item[0] == group)
        data = load_panel(folder, panel)
        a, b, c = sweep(data, panel, group, ts, ss)
        deadlines.extend(a)
        scores.extend(b)
        change.append(c)
        if len(ts) == 2:
            controls.extend(check_slots(data, panel, group, ts, ss))
        print(panel, flush=True)
    for key, table in [
        ("deadline", deadlines),
        ("success", scores),
        ("early_minus_full", change),
        ("distinct", controls),
    ]:
        pd.DataFrame(table).to_csv(out / (key + ".csv"), index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--raw", type=Path, default=Path("raw"))
    cli.add_argument("--out", type=Path, default=Path("tables"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    main(args.raw, args.out)
