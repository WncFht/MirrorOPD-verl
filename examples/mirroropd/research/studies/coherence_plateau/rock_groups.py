# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Map published Rock and random IDs to G groups. Count the actual masked site and score alternatives."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ANCHORS = [16, 32, 80, 160, 320, 640, 960]


def dilate(center, q, width):
    selected = center.copy()
    for k in range(1, width + 1):
        same = q[:-k] == q[k:]
        selected[:-k] |= same & center[k:]
        selected[k:] |= same & center[:-k]
    return selected


def read_cpu(parent):
    blocks = [dict(np.load(parent / f"{i}.npz")) for i in range(64)]
    keys = dict(
        token=np.concatenate([r["tokens"] for r in blocks]),
        previous=np.concatenate([r["prev"] for r in blocks]),
        q=np.repeat(np.arange(64), [len(r["tokens"]) for r in blocks]),
    )
    assert len(keys["token"]) == 95874
    for k in ["initial", "rkl-960", "fkl-960"]:
        matrix = np.concatenate([r[k] for r in blocks])
        data = dict(
            zip(
                ("rkl", "fkl", "r_l1", "f_l1", "geometry", "same", "q_max", "p_at_q", "cos", "g_r_on_q", "g_f_on_q"),
                matrix.T,
                strict=True,
            )
        )
        yield k, "fixed", keys, data


def read_full(parent):
    initial = dict(np.load(parent / "initial.npz"))
    yield "initial", "fixed", initial, initial
    for obj in ("rkl", "fkl"):
        for u in range(16, 961, 16):
            name = f"{obj}-{u}"
            x = dict(np.load(parent / (name + ".npz")))
            assert x["digest"] == initial["digest"]
            yield name, "fixed", initial, x
            if u in ANCHORS:
                own = dict(np.load(parent / f"own-{name}.npz"))
                yield name, "own", own, own


def percent(a, b):
    return 100 * a / b if b > 0 else np.nan


def measure(name, bank, keys, v, lex):
    g = v["geometry"].astype(int)
    actual = keys["token"]
    previous = keys["previous"]
    q = keys["q"]
    np.testing.assert_array_equal(actual[:-1][np.diff(q) == 0], previous[1:][np.diff(q) == 0])
    d = {k: v[k].astype(float) for k in ["rkl", "fkl", "r_l1", "f_l1"]}
    masses = {k: np.bincount(g, weights=arr, minlength=5) for k, arr in d.items()}
    n = np.bincount(g, minlength=5)
    current = np.isin(actual, lex["rock"])
    prior = np.isin(previous, lex["rock"])
    seeds = current & (v["rkl"] >= 0.5)
    rules = {
        "code": prior,
        "center": current,
        "random_code": np.isin(previous, lex["random"]),
        "random_center": np.isin(actual, lex["random"]),
        "common": prior & current,
        "local_center": np.isin(actual, lex["local_rkl_r"]),
        "local_code": np.isin(previous, lex["local_rkl_r"]),
    }
    for width in (1, 2, 4):
        rules[f"window{width}"] = current | dilate(seeds, q, width)
    rows = []
    for rule, hit in rules.items():
        nh = np.bincount(g[hit], minlength=5)
        totals = {k: np.bincount(g[hit], weights=arr[hit], minlength=5) for k, arr in d.items()}
        for i in [0, 1, 2, 3, 4, 5]:

            def take(arr, i=i):
                return arr[i] if i < 5 else arr.sum()

            row = dict(
                model=name,
                bank=bank,
                rule=rule,
                group=f"G{i}" if i < 5 else "all",
                count=take(nh),
                available=take(n),
                masked_pct=percent(take(nh), len(g)),
                within_mask=percent(take(nh), nh.sum()),
                coverage=percent(take(nh), take(n)),
                enrichment=percent(take(nh), take(n)) / percent(nh.sum(), len(g)),
            )
            for k in d:
                removed = totals[k]
                row[k + "_fraction"] = percent(take(removed), masses[k].sum())
                row[k + "_within"] = percent(take(removed), removed.sum())
                row[k + "_covered"] = percent(take(removed), take(masses[k]))
                if i == 5:
                    expected = np.sum(masses[k] * np.divide(nh, n, out=np.zeros_like(masses[k]), where=n > 0))
                    row[k + "_random_same_G"] = percent(expected, masses[k].sum())
            rows.append(row)
        assert sum(k["count"] for k in rows[-6:-1]) == hit.sum()
    return rows


def main(args):
    source = pd.read_csv(args.out / "rock_ids.csv", keep_default_na=False)
    lex = {k: v.id.to_numpy() for k, v in source.groupby("list")}
    assert all(len(np.unique(x)) == 100 for x in lex.values())
    rows = []
    inputs = read_cpu(args.folder) if args.cpu else read_full(args.folder)
    for name, bank, keys, values in inputs:
        rows.extend(measure(name, bank, keys, values, lex))
    df = pd.DataFrame(rows)
    df.round(8).to_csv(args.out / ("rock_groups_cpu.csv" if args.cpu else "rock_groups.csv"), index=False)
    print(
        df.query("model=='rkl-960' and bank=='fixed' and rule in ['center','code']")[
            ["group", "rule", "within_mask", "coverage", "rkl_fraction", "rkl_within", "r_l1_fraction"]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(
        df.query("model=='rkl-960' and bank=='fixed' and group=='all'")[
            ["rule", "coverage", "rkl_fraction", "fkl_fraction", "r_l1_fraction", "rkl_random_same_G"]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu", action="store_true")
    main(p.parse_args())
