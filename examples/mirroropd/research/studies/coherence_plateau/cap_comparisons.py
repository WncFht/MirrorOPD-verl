# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired inference for the Qwen Math5 panel and the two historical controls."""

import argparse
import hashlib
import itertools
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import orjson
from accuracy_archive import ROOT, digest
from cap_panels import DATA, MATH, read, save

DRAWS = 10000
SEED = 20261216
CUTS = [2, 4, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24]
NAMES = (
    ["raw"]
    + [f"s{c}" for c in CUTS]
    + [
        "pass4x6",
        "pass4x8",
        "pass4x24",
        "shared24",
        "length",
        "repeat",
        "credit",
        "late8",
        "tokens",
        "self12",
        "switch12",
        "switch_cost",
        "gain_vs_self",
        "gain_vs_switch",
    ]
)
PAIRS = [
    ("S7", "C7"),
    ("S7early", "C7early"),
    ("S4", "S7"),
    ("S4", "R"),
    ("S7", "R"),
    ("S7", "oldR"),
    ("C7", "R"),
    ("R512", "oldR"),
    ("R512", "R"),
    ("F", "R"),
    ("oldF", "oldR"),
    ("R", "oldR"),
    ("R", "init"),
    ("S7", "init"),
    ("S4", "init"),
    ("F10", "F"),
    ("F100", "F"),
    ("R5-u160", "R"),
    ("arm1b-u160", "oldR"),
    ("p0a-local-bc-u160", "oldR"),
    ("arm1a-u160", "arm1b-u160"),
    ("TtoC", "TtoT"),
]


def shared(lens, ok, b=24576):
    n = len(lens)
    hits = sorted(lens[ok].tolist())
    failed = lens[~ok].tolist()
    if not hits:
        return 0.0
    ans = 0.0
    for j in range(min(3, len(failed)) + 1):
        sums = sorted(map(sum, itertools.combinations(failed, j)))
        counts = np.searchsorted(sums, b - np.array(hits), side="right")
        ans += sum(counts) / math.comb(n, j) / (n - j)
    return ans


def self_test():
    lens = np.array([2, 1, 4, 3, 6, 7])
    for mask in [[1, 0, 0, 1, 0, 1], [0] * 6, [1] * 6]:
        ok = np.array(mask, bool)
        for cap in range(24):
            brute = [any((lens[list(p)].cumsum() <= cap) & ok[list(p)]) for p in itertools.permutations(range(6), 4)]
            assert abs(np.mean(brute) - shared(lens, ok, cap)) < 1e-9


def samples(rows, tasks, ref):
    groups = defaultdict(list)
    for r in rows:
        if r[0] in tasks:
            groups[r[0]].append(r)
    frames = {}
    for ds in tasks:
        v = sorted(groups[ds])
        ids = [r[1:3] for r in v]
        assert ids == ref.setdefault(ds, ids)
        qs = len({r[1] for r in v})
        n = len(v) // qs
        assert all(row[2] == i % n for i, row in enumerate(v))
        frames[ds] = np.array(
            [[r[3], r[5], r[4] == "stop", r[4] == "length", r[4] == "repetition"] for r in v]
        ).reshape(qs, n, 5)
    return frames


def metrics(a, b=None, cap=24576):
    lengths, y, stop, late, rep = a.transpose(2, 0, 1)
    ok = (stop * y).astype(bool)

    def avg(z):
        return z.mean(1) * 100

    def pass4(c):
        n = lengths.shape[1]
        bank = np.array([1 - math.comb(n - r, 4) / math.comb(n, 4) for r in range(n + 1)])
        return 100 * bank[(ok & (lengths <= c)).sum(1)]

    pred = [avg(y), *[avg(ok & (lengths <= c * 1024)) for c in CUTS]]
    if b is None:
        return np.column_stack([*pred, avg(ok), pass4(cap), avg(late), avg(rep), avg(y) - avg(ok), lengths.mean(1)])

    def retry(z):
        l2, y2, stop2 = z.transpose(2, 0, 1)[:3]

        def other(u):
            return (u.sum(1)[:, None] - u) / (u.shape[1] - 1)

        acc = avg((ok & (lengths <= 12288)) + (lengths > 12288) * other(y2 * stop2 * (l2 <= 12288)))
        cost = (np.minimum(lengths, 12288) + (lengths > 12288) * other(np.minimum(l2, 12288))).mean(1)
        return acc, cost

    within = retry(a)[0]
    switch, cost = retry(b)
    draws = [shared(u, v) * 100 for u, v in zip(lengths, ok, strict=True)]
    assert (np.array(draws) <= pass4(24576) + 1e-8).all()
    return np.column_stack(
        [
            *pred,
            pass4(6144),
            pass4(8192),
            pass4(24576),
            draws,
            avg(late),
            avg(rep),
            avg(y) - avg(ok),
            avg(ok & (lengths > 8192)),
            lengths.mean(1),
            within,
            switch,
            cost,
            avg(ok) - within,
            avg(ok) - switch,
        ]
    )


def weights(data):
    rng = np.random.default_rng(SEED)
    return {d: rng.multinomial(len(v), np.full(len(v), 1 / len(v)), size=DRAWS) / len(v) for d, v in data.items()}


def summarize(data):
    return np.mean([x.mean(0) for x in data.values()], 0)


def compare(a, b, x, y, labels, w):
    delta = {d: x[d] - y[d] for d in x}
    est = summarize(delta)
    boot = np.mean([w[d] @ v for d, v in delta.items()], 0)
    sd = boot.std(0)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    ids = [i for i, s in enumerate(labels) if s.startswith("s") and s[1:].isdigit()]
    z = (boot - est) / np.maximum(sd, 1e-12)
    factor = np.quantile(np.abs(z[:, ids]).max(1), 0.95) if ids else None
    allfactor = np.quantile(np.abs(z).max(1), 0.95)
    return [
        dict(
            a=a,
            b=b,
            measure=s,
            delta=est[i],
            lo=lo[i],
            hi=hi[i],
            curve_lo=est[i] - factor * sd[i] if i in ids else "",
            curve_hi=est[i] + factor * sd[i] if i in ids else "",
            family_lo=est[i] - allfactor * sd[i],
            family_hi=est[i] + allfactor * sd[i],
        )
        for i, s in enumerate(labels)
    ]


def extensions(archive, paths, frames, out):
    """Within-run MiMo retention and the common AIME panel at high k."""
    result = []
    for run, before, after in [("E91", "23a0a619cbc3", "10eaad464bbe"), ("E93", "176a31a1970d", "a2755d3df424")]:
        items = [archive(paths[k]) for k in (before, after)]
        protocols = [x["meta"]["generation"]["protocols"] for x in items]
        assert protocols[0] == protocols[1]
        for name, tasks in [("Math5", MATH), ("OOD3", ["GPQA-Diamond", "IFEval", "LCBv5"])]:
            ref = {}
            values = []
            for x in items:
                frame = samples(x["items"], tasks, ref)

                def measures(v):
                    lengths, y, stop = v.transpose(2, 0, 1)[:3]
                    ok = y * stop
                    return 100 * np.column_stack(
                        [y.mean(1), *((ok * (lengths <= c * 1024)).mean(1) for c in (2, 4, 8)), ok.mean(1)]
                    )

                labels = ["raw", "s2", "s4", "s8", "native"]
                values.append({d: measures(v) for d, v in frame.items()})
            for ds in [name, *tasks]:
                a, b = [v if ds == name else {ds: v[ds]} for v in values]
                result.extend(compare(f"{run}-{ds}-end", f"{run}-{ds}-start", b, a, labels, weights(a)))
    save(out, "mimo_pairs", result)
    values = {}
    for key in ("C7", "S7", "R", "R512", "S4", "F"):
        dist = {}
        for ds in MATH[2:]:
            lengths, y, stop = frames[key][ds].transpose(2, 0, 1)[:3]
            n = lengths.shape[1]
            cols = []
            labels = []
            for c in (8, 16, 24):
                counts = (y * stop * (lengths <= c * 1024)).sum(1).astype(int)
                for k in (1, 4, 8, 16, 32):
                    cols.append([100 * (1 - math.comb(n - a, k) / math.comb(n, k)) for a in counts])
                    labels.append(f"pass{k}x{c}")
            dist[ds] = np.array(cols).T
        values[key] = dist
    result = []
    w = weights(values["R"])
    for a, b in [("S7", "C7"), ("C7", "R"), ("R512", "R"), ("S7", "R"), ("S4", "R"), ("F", "R")]:
        result.extend(compare(a, b, values[a], values[b], labels, w))
    save(out, "aime_pairs", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-files", action="store_true")
    args = parser.parse_args()
    self_test()

    def archive(path):
        return orjson.loads((args.cache / (digest(path) + ".json")).read_bytes())

    paths = {
        r["key"]: r["path"]
        for r in read(args.out / "manifest.csv")
        if r["status"] == "checked" and r["scope"] == "archive"
    }
    frames = {}
    ids = {}
    proto = None
    for r in read(DATA / "math5_keys.csv"):
        key = r["key"]
        if args.verify_files:
            assert hashlib.sha256((ROOT / r["source"]).read_bytes()).hexdigest() == r["sha256"]
        x = archive(paths[key])
        p = x["meta"]["inputs"]["protocols"]["math"]
        if proto is None:
            proto = p
        assert p == proto and p["max_new_tokens"] == 24576
        frames[key] = samples(x["items"], MATH, ids)
    assert [v.shape[:2] for v in frames["R"].values()] == [(500, 4), (40, 32), (30, 32), (30, 32), (30, 32)]
    extensions(archive, paths, frames, args.out)
    data = {}
    for key, f in frames.items():
        data[key] = {d: metrics(v, frames["R"][d]) for d, v in f.items()}
    save(args.out, "math5", [dict(key=k, **dict(zip(NAMES, summarize(v), strict=True))) for k, v in data.items()])
    w = weights(data["R"])
    pairs = []
    for a, b in PAIRS:
        pairs.extend(compare(a, b, data[a], data[b], NAMES, w))
    switch = {d: v[:, [NAMES.index("switch12"), NAMES.index("switch_cost")]] for d, v in data["S7"].items()}
    for k in ["C7", "S7", "R"]:
        direct = {d: v[:, [NAMES.index("s24"), NAMES.index("tokens")]] for d, v in data[k].items()}
        pairs.extend(compare("S7_to_R12", k, switch, direct, ["s24", "tokens"], w))
    save(args.out, "math5_pairs", pairs)
    old = {}
    series = defaultdict(list)
    refs = defaultdict(dict)
    for k, path in paths.items():
        match = re.search(r"prefix-science-([JQP])-([A-Z0]+)-.*?/outer-(020|040)/accuracy$", path)
        kl = re.search(r"960u-20261204-evaluations/checkpoints/qwen4bi-(.kl)-full-b256-r16-u(\d+)/results$", path)
        if match:
            model, src, step = match.groups()
            z = samples(archive(path)["items"], MATH if step == "040" else ["DAPO-heldout"], refs[model + step])
            old[f"{model}-{src}-{step}"] = {d: metrics(v, cap=31744) for d, v in z.items()}
        if kl:
            loss, step = kl.groups()
            phase = next(i for i in [160, 320, 640, 960] if int(step) <= i)
            z = samples(archive(path)["items"], MATH[:3], refs["long"])
            series[f"{loss}-{phase}"].append({d: metrics(v) for d, v in z.items()})
    assert len(old) == 36 and sum(map(len, series.values())) == 120
    for k, part in series.items():
        old[k] = {d: np.mean([v[d] for v in part], 0) for d in MATH[:3]}
    prefix = []
    for path in paths.values():
        if not path.endswith("-u160/results") or not any(
            name in path
            for name in (
                "prefix-budget-followup-",
                "r512-globalnorm-fixedcap",
                "r512-soft-20-evaluations",
                "justrl-top16-match-",
            )
        ):
            continue
        tag = Path(path).parent.name.removesuffix("-u160")
        model = tag.split("-")[0]
        z = samples(archive(path)["items"], MATH[:3], refs[model])
        old[tag] = {d: metrics(v) for d, v in z.items()}
        if not tag.endswith("-full"):
            prefix.append((tag, model + "-full"))
    labels = NAMES[: 1 + len(CUTS)] + ["native", "pass4", "length", "repeat", "credit", "tokens"]
    save(
        args.out, "historical", [dict(group=k, **dict(zip(labels, summarize(v), strict=True))) for k, v in old.items()]
    )
    contrasts = [(f"{m}-S0-{t}", f"{m}-S-{t}") for m in "QJP" for t in ["020", "040"]]
    contrasts.extend([(f"fkl-{t}", f"rkl-{t}") for t in [160, 320, 640, 960]])
    contrasts.extend([(f"{k}-960", f"{k}-{t}") for k in ["fkl", "rkl"] for t in [160, 640]])
    pairs = []
    for a, b in contrasts + prefix:
        pairs.extend(compare(a, b, old[a], old[b], labels, weights(old[a])))
    save(args.out, "historical_pairs", pairs)
    print(len(data), len(old), len(pairs))


if __name__ == "__main__":
    main()
