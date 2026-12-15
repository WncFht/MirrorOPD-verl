# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Recompute prefix ESS and pair current measurements with future bank changes.

Historical three-outer fixed16 probe only; no new optimization or refresh.
Thresholds are a descriptive sensitivity grid, not fitted decision rules.
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[5]
ROOT = REPO / "examples/mirroropd/docs/experiments/reuse-budget/inner-bank"
DATA = ROOT / "policy-drift/probe-data"
OUTPUT = ROOT / "stopping-signals/ess-analysis"
HORIZONS = (128, 512, 1024, 4096)
INNERS = (0, 1, 2, 4, 8, 12, 16)
BANKS = ("public_initial", "public_teacher")


def ess(log_weights):
    log_weights = np.asarray(log_weights, dtype=np.float64)
    weights = np.exp(log_weights - log_weights.max())
    return float(weights.sum() ** 2 / np.square(weights).sum() / len(weights))


def main():
    hashes = {}
    validated = json.loads((DATA / "validated-summary.json").read_text())["source_sha256"]

    def load(path):
        raw = path.read_bytes()
        relative = str(path.relative_to(DATA))
        digest = hashlib.sha256(raw).hexdigest()
        if relative in validated and digest != validated[relative]:
            raise ValueError(f"Historical input changed: {relative}")
        hashes[relative] = digest
        return json.loads(raw)

    observations, risks, max_error = [], {}, 0.0
    for batch in (1, 2, 3):
        directory = DATA / f"outer-{batch:02d}"
        trajectories = load(directory / "trajectories.json")
        behavior = trajectories["behavior_log_probs"]
        anchor = load(directory / "inner-00.json")["current_log_probs"]
        if len(behavior) != 64 or len(anchor) != 64:
            raise ValueError("Expected 64 training trajectories")
        for inner in INNERS:
            record = load(directory / f"inner-{inner:02d}.json")
            current = record["current_log_probs"]
            for denominator, reference in (("same_scorer_anchor", anchor), ("actual_behavior", behavior)):
                for horizon in HORIZONS:
                    values = []
                    for now, previous in zip(current, reference, strict=True):
                        if len(now) != len(previous):
                            raise ValueError("Token identity length changed")
                        if len(now) > horizon:
                            values.append(
                                float(
                                    np.sum(
                                        np.asarray(now[:horizon], dtype=np.float64)
                                        - np.asarray(previous[:horizon], dtype=np.float64)
                                    )
                                )
                            )
                    measured = ess(values)
                    reported = record[denominator][str(horizon)]
                    if len(values) != reported["n"]:
                        raise ValueError("Surviving trajectory count mismatch")
                    max_error = max(max_error, abs(measured - reported["ess_fraction"]))
                    observations.append(
                        dict(
                            batch=batch,
                            inner=inner,
                            denominator=denominator,
                            horizon=horizon,
                            n=len(values),
                            ess_fraction=measured,
                            log_mean_weight=reported["log_mean_weight"],
                        )
                    )
        for inner in (0, 4, 8, 12, 16):
            pattern = (
                ("banks-initial-*.json" if batch == 1 else f"banks-b{batch - 1}-i16-*.json")
                if inner == 0
                else f"banks-b{batch}-i{inner:02d}-*.json"
            )
            paths = list(DATA.glob(pattern))
            if len(paths) != 1:
                raise ValueError(f"Ambiguous bank state: {pattern}")
            metrics = load(paths[0])["metrics"]
            for bank in BANKS:
                risks[batch, inner, bank] = metrics[f"eval/rkl/{bank}/math/question_mean"]
    if max_error > 1e-10:
        raise ValueError(f"Raw ESS did not reproduce saved statistic: {max_error}")
    paired = []
    for observation in observations:
        k, b = observation["inner"], observation["batch"]
        if k not in (0, 4, 8, 12):
            continue
        for bank in BANKS:
            paired.append(
                dict(
                    **observation,
                    bank=bank,
                    risk_now=risks[b, k, bank],
                    next4_delta=risks[b, k + 4, bank] - risks[b, k, bank],
                    remaining_delta=risks[b, 16, bank] - risks[b, k, bank],
                )
            )
    thresholds = []
    for denominator in ("same_scorer_anchor", "actual_behavior"):
        for horizon in HORIZONS:
            for bank in BANKS:
                sample = [
                    r
                    for r in paired
                    if r["denominator"] == denominator and r["horizon"] == horizon and r["bank"] == bank
                ]
                for cutoff in (0.05, 0.1, 0.2):
                    low = [r for r in sample if r["ess_fraction"] < cutoff]
                    high = [r for r in sample if r["ess_fraction"] >= cutoff]
                    thresholds.append(
                        dict(
                            denominator=denominator,
                            horizon=horizon,
                            bank=bank,
                            cutoff=cutoff,
                            low_n=len(low),
                            low_next4_rebound=sum(r["next4_delta"] > 0 for r in low),
                            high_n=len(high),
                            high_next4_rebound=sum(r["next4_delta"] > 0 for r in high),
                            base_n=len(sample),
                            base_next4_rebound=sum(r["next4_delta"] > 0 for r in sample),
                            caution="12 repeated checkpoints across only 3 consecutive outers; inner confounding",
                        )
                    )
    stopping = []
    for horizon in HORIZONS:
        for cutoff in (0.05, 0.1, 0.2):
            selected = []
            for batch in (1, 2, 3):
                eligible = [
                    r
                    for r in observations
                    if r["batch"] == batch
                    and r["denominator"] == "same_scorer_anchor"
                    and r["horizon"] == horizon
                    and r["inner"] in (4, 8, 12)
                    and r["ess_fraction"] < cutoff
                ]
                k = min((r["inner"] for r in eligible), default=16)
                selected.append(
                    dict(
                        batch=batch,
                        used=k,
                        initial_delta_vs16=risks[batch, k, "public_initial"] - risks[batch, 16, "public_initial"],
                        teacher_delta_vs16=risks[batch, k, "public_teacher"] - risks[batch, 16, "public_teacher"],
                    )
                )
            stopping.append(dict(horizon=horizon, cutoff=cutoff, rows=selected))
    OUTPUT.mkdir(exist_ok=True)
    result = dict(
        setting="Original platform update480-528, three consecutive fixed16 outers, 64 trajectories each",
        definition="ESS/N=(sum exp(logw))^2/(N*sum exp(2logw)); strict prefix excludes current action",
        predictor="ESS measured at k; next4 label K(k+4)-K(k), remaining label K16-Kk; positive is rebound",
        horizons=list(HORIZONS),
        thresholds=[0.05, 0.1, 0.2],
        raw_statistic_max_error=max_error,
        source_sha256=hashes,
        observations=observations,
        pairs=paired,
        threshold_tables=thresholds,
        retrospective_stops=stopping,
        limitations=[
            "Three consecutive correlated outer batches, not independent seeds",
            "Only k=0,4,8,12,16 bank states; cannot locate first rebound at inner1 or2",
            "ESS varies with inner and prefix length; pooled association is confounded by inner",
            "Same-scorer anchor controls engine mismatch but has no independent zero-update repeat",
            "Survivor-only N at each horizon; finite N floors and rare-tail undercoverage",
            "No changed rollout, counterfactual optimization, controller cost or causal claim",
            "Threshold grid is sensitivity analysis; no threshold selected as an established controller",
        ],
    )
    (OUTPUT / "ess-rebound.json").write_text(json.dumps(result, indent=2) + "\n")
    with (OUTPUT / "ess-rebound-pairs.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True, layout="constrained")
    colors = {128: "#0072B2", 1024: "#E69F00", 4096: "#009E73"}
    for col, batch in enumerate((1, 2, 3)):
        ax = axes[0, col]
        for horizon, color in colors.items():
            obs = [
                r
                for r in observations
                if r["batch"] == batch and r["denominator"] == "same_scorer_anchor" and r["horizon"] == horizon
            ]
            ax.plot(
                [r["inner"] for r in obs],
                [r["ess_fraction"] * 100 for r in obs],
                marker="o",
                ms=4,
                color=color,
                label=f"{horizon}-token prefix",
            )
        ax.axhline(10, color="0.55", linestyle=":", linewidth=1)
        ax.set(yscale="log", ylim=(1, 120), title=f"Outer {batch}", ylabel="Same-scorer ESS / N (%)")
        ax.set_yticks([1, 5, 10, 50, 100], labels=["1", "5", "10", "50", "100"])
        ax.grid(alpha=0.15)
        ax = axes[1, col]
        for bank, color, label in (
            ("public_initial", "#CC3311", "Initial Math"),
            ("public_teacher", "#0072B2", "Teacher Math"),
        ):
            positions = [0, 4, 8, 12, 16]
            ax.plot(
                positions,
                [(risks[batch, k, bank] - risks[batch, 0, bank]) * 1000 for k in positions],
                marker="o",
                ms=4,
                color=color,
                label=label,
            )
        for k in (0, 4, 8, 12):
            if risks[batch, k + 4, "public_initial"] > risks[batch, k, "public_initial"]:
                ax.axvspan(k, k + 4, color="#CC3311", alpha=0.07)
        ax.axhline(0, color="0.55", linewidth=0.8)
        ax.set(xlabel="Inner optimizer updates", ylabel="Math RKL change from inner0 (x1000)", xticks=[0, 4, 8, 12, 16])
        ax.grid(alpha=0.15)
    axes[0, 0].legend(fontsize=8, loc="lower left")
    axes[1, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle(
        "Low prefix ESS versus later rebound: three historical training batches\n"
        "Lower RKL is better; pale red = next 4 updates worsen Initial Math",
        fontsize=12,
    )
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"ess-rebound.{extension}", dpi=180)
    plt.close(fig)
    print(
        json.dumps(
            dict(
                raw_statistic_max_error=max_error,
                pairs=len(paired),
                main_1024=[
                    r
                    for r in thresholds
                    if r["horizon"] == 1024
                    and r["bank"] == "public_initial"
                    and r["denominator"] == "same_scorer_anchor"
                ],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
