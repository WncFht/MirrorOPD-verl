# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the auditable u160 accuracy-and-geometry figure specification."""

from __future__ import annotations

import csv
import json

from examples.mirroropd import paths

ROOT = paths.REPO_ROOT
WORKSPACE = ROOT.parent
RESULTS = ROOT / "runs/diagnosis-20261214/metrics/lr-accuracy"
WEIGHTS = ROOT / "runs/diagnosis-20261214/metrics/lr-long-geometry"
ACTIVATION = WORKSPACE / "mirroropd_store/analyses/lr-plateau-20261214/geometry/act-u160"
OUT = ROOT / "examples/mirroropd/docs/experiments/learning-signal/loss-gradient/data/lr-accuracy-2026-12-14"

RATES = ("1e-6", "2e-6", "3e-6")
DOMAINS = {
    "Math5": "rkl-{rate}-u160-vs-rkl-1e-6-u160-math5.json",
    "OOD3": "rkl-{rate}-u160-vs-rkl-1e-6-u160-ood3-only.json",
}


def accuracy_rows() -> list[dict]:
    rows = []
    position = {rate: index for index, rate in enumerate(RATES)}
    for domain, template in DOMAINS.items():
        rows.append(
            dict(
                domain=domain,
                rate="1e-6",
                position=position["1e-6"],
                delta_pp=0.0,
                err_low_pp=0.0,
                err_high_pp=0.0,
            )
        )
        for rate in RATES[1:]:
            name = template.format(rate="2e-6" if rate == "2e-6" else "3e-6")
            path = RESULTS / name
            if not path.is_file():
                # The 2e-6 Math result uses the canonical paired full-suite file.
                if domain == "Math5" and rate == "2e-6":
                    path = RESULTS / "rkl-2e-6-u160-vs-rkl-1e-6-u160-math5.json"
            payload = json.loads(path.read_text())
            effect = payload["paired_equal_task_macro"]["score"]
            delta = effect["delta"] * 100
            low, high = (x * 100 for x in effect["ci95"])
            rows.append(
                dict(
                    domain=domain,
                    rate=rate,
                    position=position[rate],
                    delta_pp=delta,
                    err_low_pp=delta - low,
                    err_high_pp=high - delta,
                )
            )
    return rows


def geometry_rows() -> list[dict]:
    weight_by_rate = {
        "1e-6": WEIGHTS / "rkl-1e-6/layerwise-weight-dynamics.csv",
        "2e-6": WEIGHTS / "rkl-2e-6/layerwise-weight-dynamics.csv",
        "3e-6": WEIGHTS / "rkl-3e-6/layerwise-weight-dynamics.csv",
    }
    weight = {}
    for rate, path in weight_by_rate.items():
        rows = list(csv.DictReader(path.open()))
        row = next(
            item
            for item in rows
            if item["step"] == "160" and item["scope"] == "cumulative" and item["group"] == "all/all"
        )
        weight[rate] = {
            "net_displacement_pct": float(row["relative_update_l2"]) * 100,
            "bf16_changed_pct": float(row["bf16_changed_fraction"]) * 100,
            "coordinates_with_delta_le_1e-6_pct": float(row["sparsity_le_1e-06"]) * 100,
        }

    activation_path = ACTIVATION / "activation-feature-learning.csv"
    activation = list(csv.DictReader(activation_path.open()))
    metrics = {}
    for rate in RATES:
        label = f"rkl-{rate}-u160"
        subset = [
            row
            for row in activation
            if row["model"] == label and row["panel"] == "heldout_math5_s0" and row["rank"] == "64"
        ]
        if len(subset) != 5:
            raise ValueError(f"Expected five layer MPA rows for {label}, found {len(subset)}")
        metrics[rate] = {
            "mpa64_degrees": sum(float(row["mpa_degrees"]) for row in subset) / len(subset),
            "activation_cka": sum(float(row["activation_linear_cka"]) for row in subset) / len(subset),
        }

    return [dict(rate=rate, position=RATES.index(rate), **weight[rate], **metrics[rate]) for rate in RATES]


def make_spec(scores: list[dict], geometry: list[dict]) -> dict:
    registry = {"1e-6": "vgray", "2e-6": "vblue", "3e-6": "vcoral"}
    accuracy_panel = lambda domain, title, limits: {
        "title": title,
        "xaxis": {"label": "paired accuracy change (pp)", "lim": limits},
        "yaxis": {"label": "LR", "ticks": [0, 1, 2], "tick_labels": ["1e-6", "2e-6", "3e-6"], "lim": [-0.35, 2.35]},
        "grid": "x-only",
        "series": [
            {
                "kind": "scatter",
                "from": "accuracy",
                "where": {"domain": domain},
                "by": "rate",
                "x": "delta_pp",
                "y": "position",
                "xerr": {"lo": "err_low_pp", "hi": "err_high_pp"},
                "errprops": {"capsize": 2.0, "elinewidth": 0.8},
                "color": "rate",
                "s": 24,
                "alpha": 0.95,
                "label": {rate: rate for rate in RATES},
            },
            {"kind": "ref", "dir": "v", "at": 0, "color": "vink", "ls": "--", "lw": 0.7},
        ],
    }

    def metric_panel(
        title: str,
        metric: str,
        label: str,
        limits: list[float],
        ticks: list[float] | None = None,
        tick_labels: list[str] | None = None,
    ) -> dict:
        xaxis = {"label": label, "lim": limits}
        if ticks is not None:
            xaxis["ticks"] = ticks
        if tick_labels is not None:
            xaxis["tick_labels"] = tick_labels
        return {
            "title": title,
            "xaxis": xaxis,
            "yaxis": {"label": "LR", "ticks": [0, 1, 2], "tick_labels": ["1e-6", "2e-6", "3e-6"], "lim": [-0.35, 2.35]},
            "grid": "x-only",
            "series": [
                {
                    "kind": "scatter",
                    "from": "geometry",
                    "by": "rate",
                    "x": metric,
                    "y": "position",
                    "color": "rate",
                    "s": 24,
                    "alpha": 0.95,
                }
            ],
        }

    return {
        "version": 1,
        "theme": "paper",
        "rc": {"font": "serif", "base": 7.6},
        "size": {"slot": "full", "height": 7.5},
        "colors": {"registries": {"rate": registry}},
        "data": {"accuracy": scores, "geometry": geometry},
        "meta": {
            "ledger": (
                "Panels a-b show equal-task Math5/OOD3 score differences from same-update 1e-6 RKL, "
                "with paired-question 95% bootstrap x-intervals. Panels c-f show u160 FP32 master-weight "
                "displacement, BF16 coordinate changes, and fixed-prefix activation MPA/CKA. Each point is one LR."
            ),
            "caption": "u160, one seed, question-only bootstrap intervals",
        },
        "layout": {
            "kind": "grid",
            "shape": [3, 2],
            "cells": [["math", "ood"], ["displacement", "bf16"], ["mpa", "cka"]],
            "tags": True,
        },
        "panels": {
            "math": accuracy_panel("Math5", "Math5 accuracy", [-3.5, 3.5]),
            "ood": accuracy_panel("OOD3", "OOD3 accuracy", [-1, 6]),
            "displacement": metric_panel(
                "Net weight displacement", "net_displacement_pct", "relative L2 (%)", [0, 0.19]
            ),
            "bf16": metric_panel(
                "BF16-visible weight coordinates", "bf16_changed_pct", "changed coordinates (%)", [0, 55]
            ),
            "mpa": metric_panel(
                "Activation subspace drift", "mpa64_degrees", "MPA (deg)", [5, 12], ticks=[6, 8, 10, 12]
            ),
            "cka": metric_panel(
                "Activation similarity",
                "activation_cka",
                "CKA",
                [0.985, 1.0],
                ticks=[0.985, 0.99, 0.995, 1.0],
                tick_labels=["0.985", "0.990", "0.995", "1.000"],
            ),
        },
        "legend": {"where": "below", "from": ["math"], "ncol": 3, "fontsize": 6.8},
        "arrange": {"engine": "tight", "rect": [0, 0.12, 1, 1], "w_pad": 0.35, "h_pad": 0.4},
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scores = accuracy_rows()
    geometry = geometry_rows()
    spec = make_spec(scores, geometry)
    (OUT / "lr-u160-accuracy-geometry.spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")
    with (OUT / "lr-u160-accuracy-effects.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)
    with (OUT / "lr-u160-weight-activation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=geometry[0].keys())
        writer.writeheader()
        writer.writerows(geometry)
    print(f"wrote {OUT / 'lr-u160-accuracy-geometry.spec.json'}", flush=True)


if __name__ == "__main__":
    main()
