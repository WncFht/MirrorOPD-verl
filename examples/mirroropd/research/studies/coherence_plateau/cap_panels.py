# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit the archive and compute per-question, per-domain strict-budget replay."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import orjson
from accuracy_archive import MIRROR, ROOT, digest

DATA = MIRROR / "docs/paper/data/opd-history/cap-audit"
BUDGETS = [1024 * i for i in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 31, 32)]
DOMAINS = {"GPQA-Diamond": "science", "LCBv5": "code", "IFEval": "if", "DAPO": "source"}
MATH = ["MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"]
MEASURES = ["correct", "wrong", "live", "length", "repeat", "tokens", "pass4", "pass8", "pass16", "pass32"]
ENDPOINT = ["raw", "length_credit", "repeat_credit"]


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(folder, name, rows):
    with (folder / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: (round(float(v), 6) if np.isfinite(v) else "") if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


def profile(x, ds):
    m = x["meta"]
    inp = m.get("inputs", {})
    cfg = inp.get("datasets", {})
    conf = cfg.get(ds, {}) if isinstance(cfg, dict) else {}
    proto = inp.get("protocols", m.get("generation", {}).get("protocols", {}))
    pr = proto.get(conf.get("protocol", DOMAINS.get(ds, "math")), proto.get("public", inp.get("profile", {})))
    cap = pr.get("max_new_tokens", pr.get("response_cap", m.get("complete", {}).get("response_cap")))
    if "e54-training-cap" in x["path"]:
        cap = int(ds.split("@")[-1])
    if x["kind"].endswith(".gz") or "prefix-science-" in x["path"] and x["kind"] == "records.jsonl":
        cap = 31744
    return cap, pr, conf.get("n", inp.get("samples", {}).get(ds) if isinstance(inp.get("samples"), dict) else None)


def check(x, d):
    m = x["meta"]
    metrics = m.get("metrics", m.get("parquet_info", {}).get("metrics", {}))
    base = "eval/accuracy/" + d + "/"
    if x["kind"] == "records.jsonl":
        base = "eval/" + d.lower().replace("math-500", "math500").replace("-", "_") + "/"
        return metrics.get(base + "acc/mean"), metrics.get(base + "response_count"), metrics.get(base + "prompt_count")
    if x["kind"] == "unscored":
        stat = m.get("complete", {}).get("metrics", {}).get(d, {})
        return stat.get("accuracy"), stat.get("n"), None
    if x["kind"] == "scored.jsonl":
        return metrics.get("accuracy"), metrics.get("responses"), None
    return metrics.get(base + "avg_at_n"), metrics.get(base + "samples"), metrics.get(base + "questions")


def pass_at(n, c, k):
    if n.min() < k:
        return np.nan
    if n.min() == n.max():
        a = int(n[0])
        lookup = np.array([1 - math.comb(a - i, k) / math.comb(a, k) for i in range(a + 1)])
        return lookup[c].mean() * 100
    return np.mean([1 - math.comb(int(a - b), k) / math.comb(int(a), k) for a, b in zip(n, c, strict=True)]) * 100


def task_curve(rows, cap):
    ids, group, n = np.unique([str(r[1]) for r in rows], return_inverse=True, return_counts=True)
    weights = 100 / (n[group] * len(ids))
    y = np.array([r[5] for r in rows], bool)
    length = np.array([r[3] for r in rows])
    reason = np.array([r[4] for r in rows])
    stop = reason == "stop"
    late = reason == "length"
    repeat = reason == "repetition"
    assert (stop | late | repeat).all() and min(length) >= 0 and (not cap or max(length) <= cap)
    end = np.array([weights @ y, weights @ (y & late), weights @ (y & repeat)])
    bound = cap or min(length[late], default=max(length))
    cuts = sorted(set([b for b in BUDGETS if b <= bound] + [cap or int(max(length))]))
    ans = {}
    for b in cuts:
        done = length <= b
        success = stop & done & y
        c = np.bincount(group[success], minlength=len(n))
        vec = np.array(
            [
                weights @ success,
                weights @ (stop & done & ~y),
                weights @ (~done),
                weights @ (late & done),
                weights @ (repeat & done),
                weights @ np.minimum(length, b) / 100,
                *[pass_at(n, c, k) for k in [4, 8, 16, 32]],
            ]
        )
        assert abs(sum(vec[:5]) - 100) < 1e-7
        ans[b] = vec
    assert abs(ans[cuts[-1]][0] + sum(end[1:]) - end[0]) < 1e-7
    return ans, end, int(min(n)), int(max(n)), len(ids)


def scope(path):
    if any(k in path for k in ["/shards/", "/workers/"]):
        return "shard"
    if any(k in path for k in ["infra-", "git-closure", "prefix-critical-path-", "logratio", "/pytest/", "/smoke"]):
        return "diagnostic"
    if any(k in path for k in ["e54-training-cap", "topd-online-generation"]):
        return "train-probe"
    return "archive"


def panels(tasks):
    ds = set(tasks)
    for name, keys in [("math", MATH), ("ood", ["IFEval", "GPQA-Diamond", "LCBv5"]), ("aime", MATH[2:])]:
        selected = [d for d in keys if d in ds]
        if len(selected) > 1:
            yield name + str(len(selected)), selected
    if any("@u" in d for d in ds):
        for step in sorted({d.split("@")[1] for d in ds}):
            yield "E39-" + step, sorted(d for d in ds if d.endswith("@" + step))


def aggregate(x, key, output):
    m = x["meta"]
    inp = m.get("inputs", {})
    source = inp.get("inputs", inp)
    c = m.get("complete", {})
    gen = m.get("generation", {})
    rows = x["items"]
    path = x["path"]
    expected = c.get("expected", c.get("records", gen.get("expected_samples")))
    groups = defaultdict(list)
    for r in rows:
        groups[r[0]].append(r)
    marker = bool(c) or m.get("manifest") == ["complete", "accuracy"]
    issues = []
    if expected is not None and expected != len(rows):
        issues.append("total")
    for col in ("scores", "responses"):
        if isinstance(c.get(col), int) and c[col] != len(rows):
            issues.append(col)
    if x["error"]:
        issues.append("read-error")
    if rows and (x["raw_mismatch"] or x["raw"] and x["raw"] != len(rows)):
        issues.append("raw")
    if len({tuple(r[:3]) for r in rows}) != len(rows):
        issues.append("duplicate-key")
    if any(r[5] not in [0, 1] or r[1] is None for r in rows):
        issues.append("value")
    if rows and inp.get("datasets") and set(inp["datasets"]) != set(groups):
        issues.append("datasets")
    missing = any(r[3] is None or not r[4] for r in rows)
    curves = {}
    diffs = []
    for ds, v in sorted(groups.items()):
        if missing or "value" in issues or "duplicate-key" in issues:
            continue
        cap, pr, reps = profile(x, ds)
        curve, end, n1, n2, qs = task_curve(v, cap)
        score, num, prompts = check(x, ds)
        if score is not None:
            diffs.append(abs(score * 100 - end[0]))
        if num is not None and num != len(v) or prompts is not None and prompts != qs:
            issues.append("sample-count")
        if reps and (n1 != reps or n2 != reps or any(r[2] not in range(reps) for r in v)):
            issues.append("index")
        if n1 != n2:
            issues.append("unequal")
        curves[ds] = (curve, end)
        output["tasks"].append(
            dict(
                key=key,
                task=ds,
                questions=qs,
                n_min=n1,
                n_max=n2,
                cap=cap,
                temperature=pr.get("temperature"),
                top_p=pr.get("top_p"),
                protocol=digest({**pr, "temperature": float(pr["temperature"])}) if "temperature" in pr else "",
                max_observed=max(r[3] for r in v),
                **dict(zip(ENDPOINT, end, strict=True)),
            )
        )
        for b, vec in curve.items():
            output["task_curves"].append(dict(key=key, task=ds, budget=b, **dict(zip(MEASURES, vec, strict=True))))
    if max(diffs, default=0) > 1e-5:
        issues.append("mean")
    for panel, ds in panels(curves):
        common = set.intersection(*(set(curves[d][0]) for d in ds))
        ends = [max(curves[d][0]) for d in ds]
        for b in sorted(common) + ["native"]:
            vec = np.mean([curves[d][0][max(curves[d][0]) if b == "native" else b] for d in ds], axis=0)
            end = np.mean([curves[d][1] for d in ds], axis=0)
            output["panels"].append(
                dict(
                    key=key,
                    panel=panel,
                    budget=b,
                    tasks="|".join(ds),
                    ends="|".join(map(str, ends)),
                    **dict(zip(ENDPOINT + MEASURES, np.r_[end, vec], strict=True)),
                )
            )
    verified = len(diffs) == len(groups) and bool(diffs)
    if not rows:
        status = "no-score"
    elif missing:
        status = "score-only"
    elif issues:
        status = "inconsistent"
    elif verified and marker:
        status = "checked"
    elif verified:
        status = "no-marker"
    else:
        status = "observed"
    tok = (
        x["raw_kind"] in ("parquet", "responses", "embedded")
        and x["raw"] == len(rows)
        and not x["raw_mismatch"]
        and bool(rows)
    )
    return dict(
        key=key,
        scope=scope(path),
        status=status,
        format=x["kind"],
        rows=len(rows),
        expected=expected,
        raw=x["raw"],
        raw_kind=x["raw_kind"],
        raw_mismatch=x["raw_mismatch"] if rows else "",
        tokens_checked=int(tok),
        marker=int(marker),
        metrics_checked=len(diffs),
        max_error_pp=max(diffs, default=None),
        issues="|".join(sorted(set(issues))),
        datasets="|".join(sorted(groups)),
        model=source.get("model", inp.get("weights", "")),
        fingerprint=digest(sorted(rows)) if rows else "",
        same_rows_as="",
        path=path,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    keys = {str(Path(r["source"]).parent): r["key"] for r in read(DATA / "math5_keys.csv")}
    out = defaultdict(list)
    names = set()
    for line in (args.cache / "index.txt").read_text().splitlines():
        _, path = line.split("\t")
        x = orjson.loads((args.cache / (digest(path) + ".json")).read_bytes())
        key = keys.get(path, digest(path)[:12])
        assert x["path"] == path and key not in names
        names.add(key)
        out["manifest"].append(aggregate(x, key, out))
    canonical = {}
    for r in sorted(
        out["manifest"],
        key=lambda v: (v["status"] != "checked", -v["tokens_checked"], v["scope"] != "archive", v["path"]),
    ):
        h = r["fingerprint"]
        if h and h in canonical:
            r["same_rows_as"] = canonical[h]
        canonical[h] = canonical.get(h, r["key"])
    for name, rows in out.items():
        save(args.out, name, rows)
        print(name, len(rows))
    print(Counter(v["status"] for v in out["manifest"]))
    print(Counter(v["issues"] for v in out["manifest"]))
    print("Not found", set(keys.values()) - names)
    root = ROOT / "MirrorOPD-verl/runs/eval-math5-n32-20261210"
    paths = {r["path"]: r for r in out["manifest"]}
    queue = []
    for f in sorted(root.iterdir()):
        if not f.is_dir() or "-u" not in f.name and not f.name.startswith("u0-"):
            continue
        result = paths.get(str((f / "results").relative_to(ROOT)), {})
        queue.append(
            dict(
                directory=f.name,
                status=result.get("status", "no-results"),
                key=result.get("key"),
                rows=result.get("rows"),
            )
        )
    save(args.out, "queue", queue)
    legacy = orjson.loads((ROOT / "wandb-logs/derived/MirrorOPD-verl/inventory/inventory.json").read_bytes())
    fields = [
        "experiment",
        "run_id",
        "variant",
        "last_eval_outer",
        "last_eval_optimizer",
        "eval_n",
        "eval_response_cap",
        "eval_temperature",
        "eval_top_p",
        "math500_mean_pct",
        "amc23_mean_pct",
        "aime25_mean_pct",
        "livecodebench_mean_pct",
    ]
    save(args.out, "early", [{f: r.get(f) for f in fields} for r in legacy["runs"]])
    details = []
    for r in legacy["runs"]:
        for ds, v in r["evaluations"].items():
            if v.get("mean") is None:
                continue
            details.append(
                dict(
                    run_id=r["run_id"],
                    experiment=r["experiment"],
                    task=ds,
                    **{
                        f: v.get(f)
                        for f in ["outer", "optimizer", "mean", "mean_key", "pass16", "majority16", "ci_low", "ci_high"]
                    },
                )
            )
    save(args.out, "early_tasks", details)
    available = []
    for f in sorted((ROOT / "mirroropd_store/models").glob("*/evals/*/*")):
        if not f.is_dir():
            continue
        r = paths.get(str(f.relative_to(ROOT)), {})
        available.append(
            dict(
                directory=str(f.relative_to(ROOT)),
                key=r.get("key"),
                status=r.get("status", "outside-snapshot"),
                rows=r.get("rows"),
                same_rows_as=r.get("same_rows_as"),
            )
        )
    save(args.out, "store", available)


if __name__ == "__main__":
    main()
