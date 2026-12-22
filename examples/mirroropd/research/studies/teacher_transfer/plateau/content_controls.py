# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Matched teacher controls, task-specific contrasts, restricted arithmetic and one audited example."""

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from transfer_content import compare, designs, estimates, features, load_panel, reduce


def substantive(items):
    out = []
    for s in items:
        m = re.fullmatch(r"([1-9]\d*)([+*/])([1-9]\d*)", s)
        if m and min(int(m[1]), int(m[3])) >= 2 and max(int(m[1]), int(m[3])) >= 10:
            out.append(s)
    return out


def conditional(d, ts, ss, feat, mask, n):
    # The two teachers share slot j and the two students share slot i, i != j.
    xx = features(d, feat)
    byarm = d.groupby("model").indices
    x = {m: xx[byarm[m]] for m in ts + ss}
    valid = {m: mask[byarm[m]].reshape(-1, n) for m in ts + ss}
    num = []
    den = []
    for i, j in combinations(range(len(ts)), 2):
        t1, t2 = ts[i], ts[j]
        s1, s2 = ss[i], ss[j]
        tv = valid[t1] & valid[t2]
        sv = valid[s1] & valid[s2]
        z = (x[s1] - x[s2]).multiply(sv.ravel()[:, None]).tocsr()
        w = (x[t1] - x[t2]).multiply(tv.ravel()[:, None]).tocsr()
        delta = compare(z, w, n)[:, 0] / 2
        common = (sv.sum(1) * tv.sum(1) - (sv & tv).sum(1)) / (n * (n - 1))
        num.append(delta)
        den.append(common)
    return np.mean(num, axis=0), np.mean(den, axis=0)


def ratios(block):
    mean_num = np.mean([a.mean() for a, b in block])
    mean_den = np.mean([b.mean() for a, b in block])
    score = mean_num / mean_den
    var = 0
    for a, b in block:
        n = len(a)
        leave = (mean_num + (a.mean() - a) / ((n - 1) * len(block))) / (
            mean_den + (b.mean() - b) / ((n - 1) * len(block))
        )
        var += np.var(leave) * (n - 1)
    return dict(
        value=score,
        lo=score - 1.96 * np.sqrt(var),
        hi=score + 1.96 * np.sqrt(var),
        retained=mean_den,
        prompts=sum(np.sum(b > 0) for a, b in block),
    )


def case(folder, out):
    part = load_panel(folder, "online480")
    valid = part[(part.q.str.startswith("3a7369")) & (part.task == "AIME24")]
    assert valid.q.nunique() == 1 and len(valid) == 23 * 16
    assert [n for n in range(289) if (n**4 + 1) % 289 == 0] == [110, 134, 155, 179]
    count = valid.numbers1024.map(lambda v: {"1296", "2401", "4096"} <= set(v))
    trials = valid.assign(early_three=count.astype(int))[["model", "slot", "q", "early_three", "hit", "stop", "strict"]]
    trials["three_power_eq"] = valid.inclusive.map(lambda v: int({"6^4=1296", "7^4=2401", "8^4=4096"} <= set(v)))
    trials.to_csv(out / "example_slots.csv", index=False)
    trials.groupby("model")[["early_three", "three_power_eq", "hit", "stop", "strict"]].sum().to_csv(
        out / "example.csv"
    )
    example = part[part.q.str.startswith("9b8187") & part.model.isin(["S0", "J", "P", "J-480", "P-480"])].copy()
    assert len(example) == 20 and example.q.nunique() == 1 and example.strict.min() == 1
    for feat in ["verified", "inclusive"]:
        example[feat] = example[feat].map(lambda v: int("8*11=88" in v))
    example[["model", "q", "slot", "verified", "inclusive", "strict"]].to_csv(out / "notation.csv", index=False)


def slopes(matched, split):
    """Return aggregate and task-stratified leave-one-out projection coefficients."""
    stats = [(estimates(matched[k]), estimates(split[k])) for k in sorted(matched)]
    num = np.mean([a[0][2] for a, b in stats])
    den = np.mean([b[0][2] for a, b in stats])
    delete = []
    for a, b in stats:
        m = num + (a[1][:, 2] - a[0][2]) / len(stats)
        d = den + (b[1][:, 2] - b[0][2]) / len(stats)
        assert np.all(d > 0)
        delete.append(m / d)
    return num / den, delete


def slope_difference(left, right):
    x, a = left
    y, b = right
    se = np.sqrt(sum((len(i) - 1) * np.var(i - j) for i, j in zip(a, b, strict=True)))
    return x - y, x - y - 1.96 * se, x - y + 1.96 * se


def main(folder, out):
    checks = []
    spans = []
    for panel, group in [("fixed64", "same5"), ("online480", "480"), ("online640", "S")]:
        _, ts, ss = next(item for item in designs(panel) if item[0] == group)
        all_rows = load_panel(folder, panel)
        part = all_rows[all_rows.model.isin(ts + ss)].copy()
        part["filtered"] = part.arithmetic1024.map(substantive)
        for feat in [
            "strict",
            "tools1024",
            "numbers1024",
            "arithmetic1024",
            "filtered",
            "verified",
            "inclusive",
            "first3",
        ]:
            matched = {}
            split = {}
            stability = {}
            tests = {}
            for task, g in part.groupby("task"):
                n = g.slot.nunique()
                xx = features(g, feat)
                byarm = g.groupby("model").indices
                x = {m: xx[byarm[m]] for m in byarm}
                matched[task] = np.mean(
                    [
                        compare(x[ss[i]] - x[ss[j]], x[ts[i]] - x[ts[j]], n) / 2
                        for i, j in combinations(range(len(ts)), 2)
                    ],
                    0,
                )
                split[task] = np.mean(
                    [
                        compare(x[ts[i]] - x[ts[j]], x[ts[i]] - x[ts[j]], n) / 2
                        for i, j in combinations(range(len(ts)), 2)
                    ],
                    0,
                )
                stability[task] = np.mean(
                    [
                        compare(x[ss[i]] - x[ss[j]], x[ss[i]] - x[ss[j]], n) / 2
                        for i, j in combinations(range(len(ts)), 2)
                    ],
                    0,
                )
                if feat == "strict":
                    continue
                for label, mask in [
                    ("all", np.ones(len(g), bool)),
                    ("all_correct", g.strict.eq(1).to_numpy()),
                    ("all_incorrect", g.strict.eq(0).to_numpy()),
                    ("all_reach_1024", g.length.ge(1024).to_numpy()),
                ]:
                    tests.setdefault(label, []).append(conditional(g, ts, ss, feat, mask, n))
            for label, pairs in tests.items():
                check = ratios(pairs)
                if label == "all":
                    assert np.isclose(check["value"], reduce(matched)["own_swap"])
                checks.append(dict(panel=panel, group=group, feature=feat, selection=label, **check))
            response = reduce(matched)
            signal = reduce(split)
            student = reduce(stability)
            g = response["net"]
            h = signal["net"]
            gap = reduce({k: split[k] - matched[k] for k in split})
            ratio = g / h if signal["net_lo"] > 0 else None
            estimate = slopes(matched, split)
            assert np.isclose(ratio, estimate[0])
            if feat == "strict":
                reference = estimate
            delta, dlo, dhi = slope_difference(estimate, reference)
            _, lo, hi = slope_difference(estimate, (0, [np.zeros_like(x) for x in estimate[1]]))
            spans.append(
                dict(
                    panel=panel,
                    group=group,
                    feature=feat,
                    net=g,
                    lo=response["net_lo"],
                    hi=response["net_hi"],
                    teacher_repeat=h,
                    teacher_lo=signal["net_lo"],
                    teacher_hi=signal["net_hi"],
                    ratio=ratio,
                    ratio_lo=lo,
                    ratio_hi=hi,
                    minus_strict=delta,
                    diff_lo=dlo,
                    diff_hi=dhi,
                    student_repeat=student["net"],
                    student_lo=student["net_lo"],
                    student_hi=student["net_hi"],
                    deficit=gap["net"],
                    deficit_lo=gap["net_lo"],
                    deficit_hi=gap["net_hi"],
                )
            )
    pd.DataFrame(spans).to_csv(out / "calibration.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "controls.csv", index=False)
    case(folder, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--raw", type=Path, default=Path("raw"))
    cli.add_argument("--out", type=Path, default=Path("tables"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    main(args.raw, args.out)
