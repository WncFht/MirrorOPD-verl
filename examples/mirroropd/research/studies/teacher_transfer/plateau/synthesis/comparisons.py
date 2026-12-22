# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Matched endpoint, coverage, opportunity and window contrasts. All effects are question-weighted."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
from curves import arr, blocks, end, ks, lookup, math, ood, out, panels

DESIGNS = defaultdict(list)


def add(p, tag, x, y):
    DESIGNS[p].append((tag, x, y))


def pair(p, x, y):
    add(p, x + " vs " + y, x, y)


for u in range(48, 481, 48):
    pair("novR", f"J{u}", f"P{u}")
for x in ("J480", "P480"):
    pair("novR", x, "init")
    pair("novR", x, x[0] + "144")
    pair("novR", x, x[0] + "teacher")
pair("novR", "Jteacher", "Pteacher")
for k in ["S", "S0", "T", "PM", "LM", "TM"]:
    pair("online640", "J-" + k, "P-" + k)
for a in ["J-", "P-", "Q_Q-"]:
    for k in ["S0", "T", "LM", "PM", "TM"]:
        pair("online640", a + "S", a + k)
for a in ["S", "S0", "T"]:
    for p in ["J", "P"]:
        pair("online640", p + "-" + a, "S0")
for a, b in [
    ("justrl", "polaris"),
    ("justrl", "r7"),
    ("justrl", "brorl"),
    ("justrl", "deepscaler"),
    ("deepcoder", "nemotron"),
    ("polaris", "r7"),
    ("polaris", "skywork"),
    ("light", "r7"),
    ("justrl", "minimath"),
]:
    pair("fixed64", a, b)
    pair("fixed64", a + "-64", b + "-64")
for m in ["brorl", "deepscaler", "justrl", "nemotron", "deepcoder", "light", "polaris", "skywork", "r7", "minimath"]:
    pair("fixed64", m + "-64", "S0")
for p, a, b, u in [("sftMi", "E93", "E91", "-outer-020"), ("baseMi", "E72", "E73", "-outer-020")]:
    for suffix in ["-teacher", "-initial", u]:
        pair(p, a + suffix, b + suffix)
    for k in (a, b):
        pair(p, k + u, k + "-initial")
        pair(p, k + u, k + "-teacher")
for p, m in [("longJ", "J50"), ("olm", "E74")]:
    for a, b in [("050", "025"), ("050", "initial"), ("050", "teacher")]:
        pair(p, m + "-outer-" + a, m + ("-outer-" if b.isdigit() else "-") + b)
pair("baseMi", "E71-outer-025", "E71-initial")
for x, y in [
    ("reuse8-update480", "unweighted-update480"),
    ("reuse8-update640", "reuse8-update480"),
    ("current-rollout-480to640", "reuse8-update640"),
    ("qwen-cap1024-update480", "unweighted-update480"),
    ("qwen-fixed64-cap1024-update480", "qwen-cap1024-update480"),
    ("rational3-update480", "unweighted-update480"),
    ("power25-normalized-update480", "unweighted-update480"),
    ("power25-update480", "unweighted-update480"),
    ("online-update160", "reuse8-update160"),
]:
    pair("novQ", x, y)
for p, base in [("just3", "justrl-"), ("qwen3", "qwen4bi-")]:
    for arm in ["budget256", "budget512", "budget1024", "excess-r512", "r512-globalnorm", "top16-match-r512"] + (
        ["budget128"]
        if p == "just3"
        else [
            "fixedcap-match-r512",
            "forward-kl-full",
            "rkl-full-b256-r16",
            "fkl-full-b256-r16",
            "rkl-outer-lr1e6",
            "fkl-outer-lr1e6",
        ]
    ):
        pair(p, base + arm + "-u160", base + "full-u160")
        if arm in ("budget512", "r512-globalnorm"):
            pair(p, base + arm + "-u080", base + "full-u080")
for u in [80, 160, 320, 640, 960]:
    pair("qwen3", f"qwen4bi-fkl-full-b256-r16-u{u:03d}", f"qwen4bi-rkl-full-b256-r16-u{u:03d}")
for a in ["rkl", "fkl"]:
    pair("qwen3", f"qwen4bi-{a}-full-b256-r16-u960", f"qwen4bi-{a}-full-b256-r16-u160")
pair("qwen3", "qwen4bi-fkl-full-b256-r16-u160", "qwen4bi-forward-kl-full-u160")
pair("qwen3", "qwen4bi-r512-globalnorm-u160", "qwen4bi-fixedcap-match-r512-u160")
pair("qwen3", "qwen4bi-fkl-outer-lr1e6-u160", "qwen4bi-rkl-outer-lr1e6-u160")
for m in [
    "C7",
    "S7",
    "F",
    "oldR",
    "oldF",
    "S4",
    "S4r1",
    "EMA",
    "R512",
    "fixedcap-u160",
    "r512-soft-u160",
    "TtoC",
    "TtoT",
    "full-tv-u160",
    "topq-rescue-u160",
    "topd-eta0p1-u160",
    "p0a-local-bc-u160",
    "p0b-warmup-u160",
    "arm1a-u160",
    "arm1b-u160",
    "muon-m95",
    "muon-m80",
    "eopd-u144",
    "eopd-u192",
    "fkl-to-rkl-sw80-u160",
    "fkl-rstm-wu-u160",
    "F5-u160",
    "R5-u160",
    "R10-u160",
    "R20-u160",
    "rkl-lr3e-6-u160-u160",
    "rkl-lr2e6-u160-v2-u160",
    "rkl-ema-tau0p15-u160",
    "baseline-u320",
    "baseline-u80",
    "topd-eta0p1-u480",
]:
    pair("q32", m, "R")
for a, b in [
    ("R", "init2"),
    ("F", "init2"),
    ("C7", "init2"),
    ("S7", "init2"),
    ("init2", "init"),
    ("S7", "C7"),
    ("S7early", "C7early"),
    ("C7", "C7early"),
    ("S7", "S7early"),
    ("S4", "S7"),
    ("S4r1-80", "rkl-s0-4k-u80"),
    ("S4r1-100", "S4r1"),
    ("S4r1", "C7"),
    ("TtoC", "TtoT"),
    ("TtoC", "oldF"),
    ("TtoC", "T80"),
    ("TtoT", "T80"),
    ("TC240", "full-fkl-u240"),
    ("TC320", "full-fkl-u320"),
    ("TC480", "TtoC"),
    ("F", "oldF"),
    ("R512", "fixedcap-u160"),
    ("EMA", "S7"),
    ("rkl-ema-tau0p05-u240", "baseline-u240"),
    ("rkl-ema-tau0p15-u240", "baseline-u240"),
    ("F10", "F"),
    ("F100", "F"),
    ("F5-u160", "F"),
    ("fkl-lr3e-6-u160-u160", "F"),
    ("R5-u32", "rkl-lr1e-6-baseline-u32"),
    ("topd-eta0p1-u480", "topd-eta0p1-u160"),
    ("topd-eta0p1-u480", "topd-eta0p1-u320"),
    ("topd-eta0p1-u320", "topd-eta0p1-u160"),
    ("topd-eta0p1-u480", "baseline-u320"),
    ("full-tv-u240", "full-tv-u80"),
    ("eopd-u320", "eopd-u80"),
    ("eopd-u320", "baseline-u320"),
    ("eopd-u240", "baseline-u240"),
    ("eopd-u240", "full-tv-u240"),
    ("topq-rescue-u240", "baseline-u240"),
    ("p0b-warmup-u240", "baseline-u240"),
    ("full-fkl-u320", "baseline-u320"),
    ("F", "fkl-lr1e-6-baseline-u80"),
    ("R", "baseline-u80"),
    ("F", "fkl-lr1e-6-baseline-u32"),
    ("R", "rkl-lr1e-6-baseline-u32"),
]:
    pair("q32", a, b)
DESIGNS["ood"] = DESIGNS["q32"].copy()


@lru_cache(None)
def weights(n, task_index):
    return np.random.default_rng([20261217, n, task_index]).multinomial(n, np.ones(n) / n, 10000) / n


def estimate(tasks):
    est = np.mean([v.mean(0) for v in tasks], 0)
    sim = np.mean([weights(len(v), i) @ v for i, v in enumerate(tasks)], 0)
    lo, hi = np.quantile(sim, [0.025, 0.975], axis=0)
    return est, lo, hi, sim


def subset(p):
    if p == "ood":
        return {"OOD3": ood, **{k: [k] for k in ood}}
    if p == "novR":
        return {"Math3": math[:3], "Contest2": math[1:3], **{k: [k] for k in math[:3]}}
    if p in ("novQ", "qwen3", "just3"):
        return {"Math3": math[:3], "Contest2": math[1:3]}
    return {"Math5": math, "Contest4": math[1:], **({k: [k] for k in math + ood} if p in ("sftMi", "baseMi") else {})}


def budget(p, g):
    if g == "IFEval":
        return 8
    if p == "ood":
        return 8 if g in ("OOD3", "IFEval") else 24
    return end(p, "math")


def features(z, n):
    return lookup(n)[z.sum(1).astype(int)][:, [i for i, k in enumerate(ks) if k in [1, 2, 4, 8, 16, 32] and k <= n]]


def moments(a, b):
    n = a.shape[1]

    def u2(x, y):
        return (x.sum(1) * y.sum(1) - (x * y).sum(1)) / (n * (n - 1))

    delta = a.astype(float) - b
    return np.array([u2(delta, delta) / 2, u2(1 - a, 1 - b) * (-1) + 1], dtype=float).T * 100


def main():
    results = []
    overlaps = []
    for p in panels:
        if not DESIGNS[p]:
            continue
        data = defaultdict(dict)
        target = {m for _, x, y in DESIGNS[p] for m in [x, y]}
        if p == "qwen3":
            target = None
        for task, m, n, f in blocks(p, target):
            data[task][m] = (arr(f, "length", n), arr(f, "original", n).astype(int), arr(f, "reason", n) == "stop")
        pairs = list(dict.fromkeys(DESIGNS[p]))
        for group, ts in subset(p).items():
            last = budget(p, group)
            n = min(next(iter(data[t].values()))[0].shape[1] for t in ts)
            kk = [k for k in [1, 2, 4, 8, 16, 32] if k <= n]
            cn = ["avg" if k == 1 else "p" + str(k) for k in kk]
            fields = cn + ["stop", "wrong", "costK"]
            cuts = [4, 8, 12, 16, 24, 31, 32]
            cuts = [b for b in cuts if b <= last and (b not in [31, 32] or b == last)]

            def measure(t, m, data=data, cuts=cuts, kk=kk):
                length, hit, stop = data[t][m]
                z = {}
                for cap in cuts:
                    alive = length <= cap * 1024
                    done = stop & alive
                    y = hit * done
                    ar = features(y, hit.shape[1])[:, : len(kk)]
                    z[cap] = (
                        np.column_stack(
                            [
                                ar * 100,
                                done.mean(1) * 100,
                                (done * (1 - hit)).mean(1) * 100,
                                np.minimum(length / 1024, cap).mean(1),
                            ]
                        ),
                        y,
                    )
                return z

            available = set.intersection(*[set(data[t]) for t in ts])
            want = {m for _, x, y in pairs for m in [x, y]} & available
            obs = {(t, m): measure(t, m) for t in ts for m in want}
            if p == "qwen3":
                for obj in ["fkl", "rkl"]:
                    for u in (160, 320, 640, 960):
                        for t in ts:
                            members = [
                                measure(t, f"qwen4bi-{obj}-full-b256-r16-u{j:03d}") for j in range(u - 144, u + 1, 16)
                            ]
                            obs[t, obj + str(u)] = {b: (np.mean([z[b][0] for z in members], 0), None) for b in cuts}

            def values(t, m, b, obs=obs):
                return obs[t, m][b][0]

            linear = []
            for tag, x, y in pairs:
                if x not in available or y not in available:
                    if p != "ood":
                        raise ValueError((p, x, y))
                    continue
                linear.append((tag, {x: 1, y: -1}))
                for b in [8, last] if last > 8 else [last]:
                    if n < 2:
                        continue
                    mats = []
                    ca = cb = co = nn = 0
                    for t in ts:
                        a, c = obs[t, x][b][1], obs[t, y][b][1]
                        m = moments(a, c)
                        presence = a.sum(1) > 0
                        other = c.sum(1) > 0
                        v = values(t, x, b)[:, 0] - values(t, y, b)[:, 0]
                        ca += presence.sum()
                        cb += other.sum()
                        co += (presence & other).sum()
                        nn += len(v)
                        both = (a.sum(1, keepdims=True) > a) & (c.sum(1, keepdims=True) > c)
                        mats.append(
                            np.column_stack(
                                [
                                    m,
                                    m[:, 1] - values(t, x, b)[:, 1],
                                    m[:, 1] - values(t, y, b)[:, 1],
                                    v,
                                    (both * (a - c)).mean(1) * 100,
                                    ((~both) * (a - c)).mean(1) * 100,
                                ]
                            )
                        )
                    vv, ll, hh, _ = estimate(mats)
                    row = dict(
                        panel=p, group=group, contrast=tag, cap=b, questions=nn, covered_a=ca, covered_b=cb, both=co
                    )
                    for i, k in enumerate(
                        [
                            "mix_adv",
                            "mixed_pass2",
                            "mix_minus_left",
                            "mix_minus_right",
                            "avg_gap",
                            "both_contrib",
                            "other_contrib",
                        ]
                    ):
                        row[k] = vv[i]
                        row[k + "_lo"] = ll[i]
                        row[k + "_hi"] = hh[i]
                    overlaps.append(row)
            if p == "online640":
                linear.append(("S0 interaction", {"J-S0": 1, "P-S0": -1, "J-T": -1, "P-T": 1}))
                linear.append(("source interaction", {"J-S": 1, "P-S": -1, "J-T": -1, "P-T": 1}))
            if p == "fixed64":
                linear.append(("RL increment attenuation", {"polaris-64": 1, "r7-64": -1, "polaris": -1, "r7": 1}))
                for far in [["light", "r7", "skywork", "polaris"], ["light", "r7", "polaris"]]:
                    for ext in ["", "-64"]:
                        near = ["justrl", "deepscaler", "nemotron", "brorl", "deepcoder"]
                        linear.append(
                            (
                                f"near vs far{len(far)} {ext}",
                                {**{m + ext: 1 / 5 for m in near}, **{m + ext: -1 / len(far) for m in far}},
                            )
                        )
            if p in ("sftMi", "baseMi"):
                a, b = ("E93", "E91") if p == "sftMi" else ("E72", "E73")
                linear.append(
                    (
                        "gain difference",
                        {a + "-outer-020": 1, b + "-outer-020": -1, a + "-initial": -1, b + "-initial": 1},
                    )
                )
            if p == "qwen3":
                for arm in ("rkl", "fkl"):
                    for u, v in [(320, 160), (960, 320), (960, 160), (960, 640)]:
                        linear.append((arm + str(u) + " vs " + arm + str(v), {arm + str(u): 1, arm + str(v): -1}))
                for u in (160, 320, 640, 960):
                    linear.append(("fkl vs rkl " + str(u), {"fkl" + str(u): 1, "rkl" + str(u): -1}))
            if p == "novR":
                linear.append(
                    (
                        "mean u144-480",
                        {m + str(u): w / 8 for m, w in [("J", 1), ("P", -1)] for u in range(144, 481, 48)},
                    )
                )
            for tag, weights_by_name in linear:

                def delta(t, b, weights_by_name=weights_by_name, values=values):
                    return sum(w * values(t, name, b) for name, w in weights_by_name.items())

                mats = []
                labels = (
                    [(b, m) for b in cuts for m in fields]
                    + [("8-full", m) for m in fields]
                    + [(last, "avg-p" + str(kk[-1]))]
                )
                for t in ts:
                    z = {b: delta(t, b) for b in cuts}
                    mats.append(np.column_stack([*z.values(), z[8] - z[last], z[last][:, 0] - z[last][:, len(kk) - 1]]))
                c, low, h, sim = estimate(mats)
                mask = [i for i, (b, m) in enumerate(labels) if m in cn and isinstance(b, int)]
                half = np.quantile(np.max(abs(sim[:, mask] - c[mask]), 1), 0.95)
                for i, (cap, metric) in enumerate(labels):
                    results.append(
                        dict(
                            panel=p,
                            group=group,
                            contrast=tag,
                            cap=cap,
                            metric=metric,
                            gap=c[i],
                            lo=low[i],
                            hi=h[i],
                            band_lo=c[i] - half if i in mask else None,
                            band_hi=c[i] + half if i in mask else None,
                        )
                    )
        print(p, len(results), flush=True)
    pd.DataFrame(results).to_csv(out / "contrasts.csv", index=False, float_format="%.6f")
    pd.DataFrame(overlaps).to_csv(out / "overlap.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
