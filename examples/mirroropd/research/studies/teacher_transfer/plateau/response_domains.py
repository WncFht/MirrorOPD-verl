# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit eight benchmarks, separate answer availability from conditional score, and compare paired runs."""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def extract(root):
    import pyarrow.parquet as pq

    base = Path("../research-evidence")
    mimo = base / "mimo-stage-transfer"
    jobs = {}
    for e in ("E71", "E72", "E73", "E91", "E93", "JustRL"):
        if e.startswith("E7"):
            source = mimo / "mimo-stage-transfer-20261101"
            arm = e if e == "E71" else e + "-r16-o20"
            b = source / "bootstrap" / arm
            d = source / "formal" / arm
        elif e.startswith("E9"):
            source = next(mimo.glob(e.lower() + "-*"))
            b = source / "bootstrap"
            d = source / "formal" / e
        else:
            d = next((base / "evaluation-inputs/unified-evaluation-20261031").glob("justrl-*"))
            b = d / "bootstrap"
        for role in ["initial", "teacher"]:
            jobs[e, role] = b / (role + "-accuracy") / "scores"
        step = {"JustRL": 50, "E71": 25}.get(e, 20)
        jobs[e, "student"] = d / "evaluation/events" / f"outer-{step:03d}" / "accuracy/scores"
        if e == "JustRL":
            jobs[e, "mid"] = d / "evaluation/events/outer-025/accuracy/scores"

    def process(file):
        tab = (
            pq.ParquetFile(file)
            .read(
                columns=[
                    "dataset",
                    "source_id",
                    "sample_index",
                    "score",
                    "status",
                    "answer",
                    "finish_reason",
                    "response_tokens",
                ]
            )
            .to_pandas()
        )

        def valid(r):
            a = r.answer or ""
            if r.dataset != "GPQA-Diamond":
                return None
            return bool(
                re.findall(r"\\boxed\{\s*([A-D])\s*\}", a)
                or re.search(
                    r"(?:^|\n)\s*(?:(?:The\s+)?(?:final\s+)?answer\s*(?:is|:)\s*)?\(?([A-D])\)?[.\s]*$", a, re.I
                )
            )

        tab["parsed"] = tab.apply(valid, axis=1)
        tab["nonempty"] = tab.answer.fillna("").str.strip().ne("")
        return tab.drop(columns=["answer"])

    parts = []
    with ThreadPoolExecutor(8) as pool:
        for (e, role), path in jobs.items():
            data = pd.concat(pool.map(process, sorted(path.glob("*.parquet"))), ignore_index=True)
            assert len(data) == 6703 and not data.duplicated(["dataset", "source_id", "sample_index"]).any()
            print(e, role, len(data), flush=True)
            parts.append(data.assign(arm=e, role=role))
    root.mkdir(exist_ok=True, parents=True)
    pd.concat(parts, ignore_index=True).to_csv(root / "domains.csv", index=False)


def summarize(src, out):
    data = pd.read_csv(src / "domains.csv")
    data["stop"] = data.finish_reason.eq("stop")
    data["strict"] = data.score * data.stop
    result = []
    for (arm, role, name), g in data.groupby(["arm", "role", "dataset"]):
        parsed = g.parsed.astype("boolean").fillna(False).astype(bool) if name == "GPQA-Diamond" else g.nonempty
        stat = dict(
            arm=arm,
            role=role,
            dataset=name,
            n=len(g),
            questions=g.source_id.nunique(),
            score=g.score.mean(),
            strict=g.strict.mean(),
            stop=g.stop.mean(),
            nonempty=g.nonempty.mean(),
            length=g.response_tokens.mean(),
        )
        if name == "GPQA-Diamond":
            stat.update(
                parsed=parsed.mean(),
                score_if_parsed=g.loc[parsed, "score"].mean(),
                unparsed_correct=int(g.loc[~parsed, "score"].sum()),
            )
        result.append(stat)
    table = pd.DataFrame(result)
    table.to_csv(out / "domains.csv", index=False)
    print(table.query('dataset=="GPQA-Diamond"').round(4).to_string(index=False))
    stats = []
    rng = np.random.default_rng(20261216)
    for label, left, right in [
        ("E73-E72", "E73", "E72"),
        ("E93-E91", "E93", "E91"),
        ("JustRL-50-25", "JustRL", "JustRL"),
    ]:
        for role in ["student"] if left == right else ["student", "teacher", "initial"]:
            lhs = data[(data.arm == left) & (data.role == role)]
            rhs = data[(data.arm == right) & (data.role == ("mid" if left == right else role))]
            diffs = {}
            for name, g in lhs.groupby("dataset"):

                def per_question(a):
                    return a.groupby("source_id")[["score", "strict", "nonempty", "stop"]].mean()

                d = per_question(g) - per_question(rhs[rhs.dataset == name])
                assert d.notna().all().all()
                weights = rng.multinomial(len(d), np.full(len(d), 1 / len(d)), size=10000)
                diffs[name] = np.vstack([d.mean().values, weights @ d.values / len(d)]) * 100
            diffs["Math5"] = np.mean(
                [v for k, v in diffs.items() if k in ["AIME24", "AIME25", "AIME26", "MATH-500", "AMC23"]], axis=0
            )
            for name, v in diffs.items():
                record = dict(contrast=label, role=role, dataset=name)
                for i, col in enumerate(["score", "strict", "nonempty", "stop"]):
                    record[col] = v[0, i]
                    record[col + "_lo"], record[col + "_hi"] = np.quantile(v[1:, i], [0.025, 0.975])
                stats.append(record)
    pd.DataFrame(stats).to_csv(out / "domain-contrasts.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--inputs", type=Path, default=Path("inputs"))
    cli.add_argument("--out", type=Path, default=Path("tables"))
    cli.add_argument("--extract", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.extract:
        extract(args.inputs)
    summarize(args.inputs, args.out)
