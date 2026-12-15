# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pair early raw prefix ESS with later fixed-bank RKL changes, offline only.

Sixty unique start/method branches share just three adjacent rollout batches.
Method interventions change both drift and risk; associations are descriptive.
"""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
EVIDENCE = REPO / "examples/mirroropd/docs/experiments/reuse-budget/inner-bank/interventions/data"
OUTPUT = REPO / "examples/mirroropd/docs/experiments/reuse-budget/inner-bank/stopping-signals/ess-analysis"


def family(method):
    if method == "none":
        return "none"
    if method.startswith(("behavior_kl", "anchor_kl")):
        return "anchor_regularizer"
    if method.startswith("mdpo_"):
        return "weighted_target"
    return "state_or_sequence_weighting"


def correlation(x, y):
    if len(x) < 3 or np.std(x) < 1e-15 or np.std(y) < 1e-15:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def ranks(x):
    values = np.asarray(x)
    return np.array([sum(values < v) + (sum(values == v) - 1) / 2 for v in values])


def summarize(rows):
    x = [r["raw_prefix_ess_fraction"] for r in rows]
    y = [r["future_rkl_change"] for r in rows]
    result = dict(
        n=len(rows),
        rebound_count=sum(v > 0 for v in y),
        rebound_rate=float(np.mean(np.array(y) > 0)),
        pearson=correlation(x, y),
        spearman=correlation(ranks(x), ranks(y)),
        mean_future_change=float(np.mean(y)),
    )
    for threshold in (0.05, 0.1):
        low = [r for r in rows if r["raw_prefix_ess_fraction"] < threshold]
        high = [r for r in rows if r["raw_prefix_ess_fraction"] >= threshold]
        result[f"threshold_{threshold}"] = dict(
            low_n=len(low),
            low_rebound_count=sum(r["future_rkl_change"] > 0 for r in low),
            low_rebound_rate=float(np.mean([r["future_rkl_change"] > 0 for r in low])) if low else None,
            high_n=len(high),
            high_rebound_count=sum(r["future_rkl_change"] > 0 for r in high),
            high_rebound_rate=float(np.mean([r["future_rkl_change"] > 0 for r in high])) if high else None,
        )
    return result


def bank_value(heldout, bank, panel):
    values = [value for key, value in heldout["question_rkl"].items() if key.startswith(bank + "/")]
    if panel == "math500_4":
        return heldout["question_rkl"][bank + "/MATH-500"]
    return float(np.mean(values))


def main():
    branches, origins = {}, []
    for name in ("state-weight-branches.json", "weighted-teacher-branches.json"):
        source = EVIDENCE / name
        content = source.read_bytes()
        origins.append(dict(path=str(source.relative_to(REPO)), sha256=hashlib.sha256(content).hexdigest()))
        for b in json.loads(content)["branches"]:
            key = (b["outer"], b["method"])
            if key not in branches:
                branches[key] = b
    if len(branches) != 60:
        raise ValueError(("Expected 60 unique start/method branches", len(branches)))
    records, sources = {}, []
    for key, branch in sorted(branches.items()):
        path = REPO / branch["folder"] / "metrics.jsonl"
        raw = path.read_bytes()
        events = [json.loads(line) for line in raw.splitlines()]
        weights = {r["step"]: r for r in events if r["kind"] == "weights"}
        heldout = {r["step"]: r for r in events if r["kind"] == "heldout"}
        alignment = next(r for r in events if r["kind"] == "alignment")
        if set(weights) != set(range(17)) or set(heldout) != {0, 4, 8, 16} or alignment["different"] != 0:
            raise ValueError((key, "Coverage or alignment failure"))
        records[key] = (weights, heldout)
        sources.append(
            dict(
                outer=key[0],
                method=key[1],
                family=family(key[1]),
                path=str(path.relative_to(REPO)),
                sha256=hashlib.sha256(raw).hexdigest(),
                weight_steps=sorted(weights),
                heldout_steps=sorted(heldout),
                alignment=alignment,
            )
        )
    rows = []
    for (outer, method), (weights, heldout) in sorted(records.items()):
        baseline = records[(outer, "none")][1]
        for horizon in (1024, 4096):
            for decision, before, after in ((4, 4, 8), (4, 8, 16), (8, 8, 16)):
                p = weights[decision]["positions"][str(horizon)]
                for bank in ("initial", "teacher"):
                    for panel in ("math24_six_sources", "math500_4"):
                        change = bank_value(heldout[after], bank, panel) - bank_value(heldout[before], bank, panel)
                        control = bank_value(baseline[after], bank, panel) - bank_value(baseline[before], bank, panel)
                        rows.append(
                            dict(
                                outer=outer,
                                method=method,
                                family=family(method),
                                horizon=horizon,
                                decision_inner=decision,
                                label_start=before,
                                label_end=after,
                                bank=bank,
                                panel=panel,
                                survivor_n=p["n"],
                                raw_prefix_ess_fraction=p["prefix"]["ess_fraction"],
                                token_ess_fraction=p["token"]["ess_fraction"],
                                applied_weight_ess_fraction=p["applied"]["ess_fraction"],
                                prefix_log_mean=p["prefix"]["log_mean"],
                                prefix_max_share=p["prefix"]["max_share"],
                                future_rkl_change=change,
                                none_future_rkl_change=control,
                                future_change_vs_none=change - control,
                            )
                        )
    grouped = defaultdict(list)
    for row in rows:
        base = (row["horizon"], row["decision_inner"], row["label_start"], row["label_end"], row["bank"], row["panel"])
        for suffix in (("all_methods",), ("outer", row["outer"]), ("family", row["family"])):
            grouped[base + suffix].append(row)
    statistics = []
    for key, selected in grouped.items():
        statistics.append(
            dict(
                horizon=key[0],
                decision_inner=key[1],
                label_start=key[2],
                label_end=key[3],
                bank=key[4],
                panel=key[5],
                group=list(key[6:]),
                statistics=summarize(selected),
            )
        )
    examples = []
    for outer in (30, 31, 32):
        selected = [
            r
            for r in rows
            if r["outer"] == outer
            and r["horizon"] == 4096
            and r["decision_inner"] == 8
            and r["label_start"] == 8
            and r["bank"] == "initial"
            and r["panel"] == "math24_six_sources"
        ]
        pairs = [
            (a, b)
            for i, a in enumerate(selected)
            for b in selected[i + 1 :]
            if a["future_rkl_change"] * b["future_rkl_change"] < 0
        ]
        if pairs:
            a, b = min(
                pairs, key=lambda pair: abs(pair[0]["raw_prefix_ess_fraction"] - pair[1]["raw_prefix_ess_fraction"])
            )
            examples.append(dict(outer=outer, first=a, second=b))
    csv_path = OUTPUT / "ess-branches.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        definitions=dict(
            branches=60,
            independent_rollout_batches=3,
            source_outer=[30, 31, 32],
            raw_ess="weights.positions[horizon].prefix.ess_fraction; exclusive prefix [0,h), normalized by survivor n",
            denominator="Initial same-scorer learner; verified bitwise equal to saved actual behavior for each branch",
            applied_ess=(
                "weights.positions[horizon].applied.ess_fraction; transformed training coefficient, kept separate"
            ),
            positive_label="Heldout question-mean RKL at label_end minus label_start; positive means rebound",
            panel=(
                "math24_six_sources is equal mean of six source question means (4 questions each); "
                "math500_4 only MATH-500"
            ),
            dedup=(
                "Keep primary 39; add absent (outer,method) from weighted-teacher 27; "
                "exclude 3 behavior repeats and 3 bitwise-identical none reruns"
            ),
        ),
        limitations=[
            "Only three correlated checkpoint starts and one fixed 48-response initial/teacher panel",
            "Methods intervene on both ESS and objective; cross-method associations are confounded",
            "No 21-outer/50-outer intermediate ESS; 21 means rollout31 methods or original 3x7 score calls",
            "No counterfactual refreshed rollout and no causal claim that low ESS causes rebound",
            "No threshold fitting, independence-based p-values or confidence intervals",
            "Only fixed-length survivor ESS; effective gradient sample size is not identified",
            "Bank panel differs from old full128 Math; do not pool their raw means",
        ],
        source_evidence=origins,
        source_metrics=sources,
        statistics=statistics,
        closest_ess_opposite_rebound_examples=examples,
        csv=dict(
            path=str(csv_path.relative_to(REPO)),
            sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            rows=len(rows),
        ),
    )
    (OUTPUT / "ess-branches.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            [
                s
                for s in statistics
                if s["group"] == ["all_methods"] and s["bank"] == "initial" and s["panel"] == "math24_six_sources"
            ],
            indent=2,
        )
    )
    print("OPPOSITE_REBOUND_EXAMPLES", json.dumps(examples, ensure_ascii=False))


if __name__ == "__main__":
    main()
