# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only recomputation of repo endpoint audit from local frozen sources."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path.cwd()
BASE = ROOT / "examples/mirroropd/docs/experiments/teacher-transfer"
OUT = Path(__file__).resolve().parent
OVERVIEW = BASE / "transfer-mechanism/data/overview-20261029"


def canonical(student):
    return "q3-1.7" if student.startswith("q3-1.7") else student


@lru_cache(maxsize=128)
def raw(path):
    return json.loads(Path(path).read_text())


def main():
    risks = pd.read_csv(OVERVIEW / "risks.csv")
    ranking = pd.read_csv(OVERVIEW / "heldout-ranking.csv")
    points = pd.read_csv(BASE / "fixed-state-results/figures/correlations/points.csv")
    ends = pd.read_csv(BASE / "figures/fixed-state-clean-20261107/endpoints.csv")
    records = []
    for (student, teacher, arm), sub in risks[risks.metric == "rkl"].groupby(["student", "teacher", "arm"]):
        record = dict(student=student, teacher=teacher, arm=arm, canonical_student=canonical(student))
        for row in sub.itertuples():
            record["steps"] = row.steps
            for field in ["initial", "final", "drop_percent", "recent_drop_percent"]:
                record[f"{row.panel}_{field}"] = getattr(row, field)
        init = sum(record[f"held_{d}_initial"] * w for d, w in [("math", 0.5), ("code", 0.25), ("if", 0.25)])
        final = sum(record[f"held_{d}_final"] * w for d, w in [("math", 0.5), ("code", 0.25), ("if", 0.25)])
        record.update(held_initial=init, held_final=final, held_drop_percent=100 * (1 - final / init))
        record["train_seen_minus_held_drop_pp"] = record["train_seen_drop_percent"] - record["held_drop_percent"]
        records.append(record)
    all_conditions = pd.DataFrame(records)
    assert len(all_conditions) == 50
    all_conditions.to_csv(OUT / "repo_50_conditions.csv", index=False)
    pair = all_conditions.groupby(["canonical_student", "teacher"]).agg(
        conditions=("arm", "count"),
        held_drop_min=("held_drop_percent", "min"),
        held_drop_max=("held_drop_percent", "max"),
        held_initial_min=("held_initial", "min"),
        held_initial_max=("held_initial", "max"),
        held_final_min=("held_final", "min"),
        held_final_max=("held_final", "max"),
    )
    assert len(pair) == 42
    pair.to_csv(OUT / "repo_42_weight_pairs.csv")
    rank_index = ranking.set_index(["student", "teacher"])
    assert len(rank_index) == 50
    for row in all_conditions.itertuples():
        r = rank_index.loc[(row.student, row.teacher)]
        assert abs(r.initial - row.held_initial) < 1e-12
        assert abs(r.final - row.held_final) < 1e-12
    # Independently check CSV values against the local original per-question logs.
    verification = []
    for row in risks.itertuples():
        for stage in ["initial", "final"]:
            source = getattr(row, f"{stage}_source")
            try:
                data = raw(source)
                if row.panel.startswith("held_"):
                    domain = row.panel.removeprefix("held_")
                    selected = [x for x in data if x["split"] == "heldout" and x["domain"] == domain]
                else:
                    selected = [x for x in data if x["split"] == "train"]
                    n = 64 if row.panel == "old_train_ad" else row.prompts
                    groups = sorted({x["group"] for x in selected})[: n // 16]
                    selected = [x for x in selected if x["group"] in groups]
                value = sum(x["stats"]["all"][row.metric] for x in selected) / (len(selected) * 1024)
                error = abs(value - getattr(row, stage))
                verification.append(
                    dict(
                        arm=row.arm,
                        panel=row.panel,
                        metric=row.metric,
                        stage=stage,
                        n=len(selected),
                        error=error,
                        source=source,
                        status="ok" if error < 1e-10 and len(selected) == row.prompts else "mismatch",
                    )
                )
            except (OSError, KeyError, TypeError, ZeroDivisionError) as e:
                verification.append(
                    dict(
                        arm=row.arm,
                        panel=row.panel,
                        metric=row.metric,
                        stage=stage,
                        source=source,
                        status=type(e).__name__,
                    )
                )
    verified = pd.DataFrame(verification)
    verified.to_csv(OUT / "repo_raw_source_checks.csv", index=False)
    clean = ends[ends.band == "all"].copy()
    merged = points.merge(clean, on=["run_id", "panel"], suffixes=("_point", "_end"), validate="one_to_one")
    assert len(merged) == 235
    assert np.max(abs(merged.initial_point - merged.fixed_h_initial)) < 1e-12
    assert np.max(abs(merged.final_point - merged.fixed_h_final)) < 1e-12
    p = points.pivot(index="run_id", columns="panel", values="relative")
    meta = points[points.panel == "All held-out"].set_index("run_id")
    joined = meta[["student", "teacher", "step", "initial", "final"]].join(p)
    joined["gap_pp"] = joined["Training scored"] - joined["All held-out"]
    joined.to_csv(OUT / "repo_clean_47_conditions.csv")
    correlations = []

    def corr(scope, frame, a, b):
        if len(frame) < 3:
            return
        correlations.append(
            dict(
                scope=scope,
                n=len(frame),
                x=a,
                y=b,
                pearson=pearsonr(frame[a], frame[b]).statistic,
                spearman=spearmanr(frame[a], frame[b]).statistic,
            )
        )

    for name, frame in [("clean47", joined), ("clean320", joined[joined.step == 320])]:
        for domain in ["All held-out", "Math", "Code", "IF"]:
            corr(name, frame, "Training scored", domain)
        corr(name, frame, "initial", "All held-out")
        corr(name, frame, "initial", "final")
        corr(name, frame, "initial", "gap_pp")
    for student, frame in joined.groupby("student"):
        corr(student, frame, "Training scored", "All held-out")
        corr(student, frame, "initial", "All held-out")
    for domain in ["held_drop_percent", "held_math_drop_percent", "held_code_drop_percent", "held_if_drop_percent"]:
        corr("overview50", all_conditions, "train_seen_drop_percent", domain)
    corr("overview50", all_conditions, "held_initial", "held_drop_percent")
    # Pair-balanced sensitivity: average input conditions within each weight pair.
    # This average is descriptive; it is not a common-bank risk estimate.
    balanced = all_conditions.groupby(["canonical_student", "teacher"]).mean(numeric_only=True)
    corr("pair_balanced42_descriptive", balanced, "train_seen_drop_percent", "held_drop_percent")
    corr("pair_balanced42_descriptive", balanced, "held_initial", "held_drop_percent")
    pd.DataFrame(correlations).to_csv(OUT / "repo_correlations.csv", index=False)
    groups = []
    for name, frame in [
        ("high_ge90", joined[joined["All held-out"] >= 90]),
        ("low_le40", joined[joined["All held-out"] <= 40]),
        ("middle", joined[(joined["All held-out"] > 40) & (joined["All held-out"] < 90)]),
    ]:
        groups.append(
            dict(
                group=name,
                n=len(frame),
                train_drop_median=frame["Training scored"].median(),
                held_drop_median=frame["All held-out"].median(),
                gap_median=frame.gap_pp.median(),
                initial_median=frame.initial.median(),
                math_median=frame.Math.median(),
                code_median=frame.Code.median(),
                if_median=frame.IF.median(),
            )
        )
    pd.DataFrame(groups).to_csv(OUT / "repo_absorption_groups.csv", index=False)
    sources = [
        OVERVIEW / "risks.csv",
        OVERVIEW / "heldout-ranking.csv",
        OVERVIEW / "inventory.json",
        BASE / "fixed-state-results/figures/correlations/points.csv",
        BASE / "figures/fixed-state-clean-20261107/endpoints.csv",
    ]
    manifest = dict(
        weight_pairs=42,
        overview_conditions=50,
        clean_conditions=47,
        clean_excludes=["r1/polaris", "r7/polaris", "q3-1.7/polaris-4"],
        raw_checks=verified.status.value_counts().to_dict(),
        clean_csv_matches=235,
        sources={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
    )
    (OUT / "repo_audit_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(pd.DataFrame(correlations).round(6).to_string(index=False))
    print(pd.DataFrame(groups).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
