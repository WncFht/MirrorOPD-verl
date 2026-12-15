# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay clean completion deadlines and summarize run-level cap performance."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import orjson

from examples.mirroropd.paths import MIRROROPD_ROOT, REPO_ROOT, analysis_dir, eval_dir

CAPS = (2048, 4096, 6144, 8192, 12288, 16384, 20480, 24576)
LONG_CAPS = (*CAPS, 28672, 32768)
LONG_SOURCES = {
    "RKL rst-m (arm-1b) u160 (32K eval)": REPO_ROOT
    / "runs/eval-32k-aime24-25-26-sharded-20261210/arm1b-u160-32k-2gpu/results",
    "R512 globalnorm u160 (32K eval)": REPO_ROOT
    / "runs/eval-32k-aime24-25-26-sharded-20261210/r512-globalnorm-u160-32k-3gpu/results",
}
MATH = ("MATH-500", "AMC23", "AIME24", "AIME25", "AIME26")
BINS = ("0-4K", "4K-8K", "8K-16K", "16K-24K", ">24K cap")
RUNS = REPO_ROOT / "runs/eval-math5-n32-20261210"
BASE = "baseline-u160"
ORIGINAL = {
    BASE: [RUNS / BASE / "results"],
    "s0-4k-u60": [eval_dir("rkl-s0-4k-b128-r1", 60, "all")],
    "s0-7k-u80": [eval_dir("rkl-s0-7k", 80, "math5_n32"), RUNS / "rkl-s0-7k-u80-ood3/results"],
    "ema-u80": [RUNS / "rkl-ema-tau0p05-u80/results"],
    "ema-u240": [RUNS / "rkl-ema-tau0p05-u240/results"],
}
EXTRA = (
    "rkl-s0-4k-u80",
    "r512-globalnorm-u80",
    "r512-globalnorm-u160",
    "r512-soft-u160",
    "fixedcap-u160",
    "full-fkl-u80",
    "full-fkl-u160",
    "full-fkl-u240",
    "full-fkl-u320",
    "fkl-rstm-wu-u160",
    "fkl-rstm-wu-u320",
)
SOURCES = {**ORIGINAL, **{name: [RUNS / name / "results"] for name in EXTRA}}


def _contrast_text_color(rgb):
    """Choose white or ink text by contrast against a colormap cell."""
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb[:3]]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    dark_ratio = (luminance + 0.05) / 0.101
    light_ratio = 1.05 / (luminance + 0.05)
    return "#FFFFFF" if light_ratio >= dark_ratio else "#3A3F45"


def family(name):
    """Map evaluation run IDs to the family separators used by the score matrix."""
    if "s0-" in name:
        return "S0"
    if "ema" in name:
        return "EMA"
    if "r512" in name:
        return "R512"
    if name.startswith("fixedcap"):
        return "FixedCap"
    if name.startswith("fkl-to-rkl"):
        return "FKL→RKL"
    if name.startswith("full-fkl") or "fkl-rstm" in name:
        return "FKL"
    if name.startswith("eopd"):
        return "EOPD"
    if name.startswith("topq"):
        return "TopQ-Rescue"
    if name.startswith("full-tv"):
        return "TV"
    return "RKL"


def discover_math5_sources():
    """Add every complete, five-dataset n=32 result in the canonical eval batch."""
    expected = set(MATH)
    seen_paths = {folder.resolve() for folders in SOURCES.values() for folder in folders}
    for folder in sorted(RUNS.glob("*/results")):
        if not all((folder / name).is_file() for name in ("responses.jsonl", "scores.jsonl", "metrics.json")):
            continue
        metrics = json.loads((folder / "metrics.json").read_text())
        datasets = {
            key.removeprefix("eval/accuracy/").removesuffix("/samples")
            for key in metrics
            if key.startswith("eval/accuracy/") and key.endswith("/samples")
        }
        if datasets == expected:
            resolved = folder.resolve()
            if resolved not in seen_paths:
                SOURCES.setdefault(folder.parent.name, [folder])
                seen_paths.add(resolved)

    # A few S0 runs are stored outside the centralized eval batch. Include
    # complete n=32 suites there too, but do not duplicate an existing row.
    for folder in sorted((REPO_ROOT.parent / "mirroropd_store/models").glob("*/evals/u*/math5_n32")):
        if not all((folder / name).is_file() for name in ("responses.jsonl", "scores.jsonl", "metrics.json")):
            continue
        resolved = folder.resolve()
        if resolved in seen_paths:
            continue
        model, _, step, _ = folder.parts[-4:]
        SOURCES.setdefault(f"{model}-u{step.removeprefix('u')}", [folder])
        seen_paths.add(resolved)


discover_math5_sources()


def read(folder):
    fields = ("dataset", "source_id", "sample_index", "response_tokens", "finish_reason")
    responses = {}
    with (folder / "responses.jsonl").open("rb") as f:
        for line in f:
            row = orjson.loads(line)
            if row["id"] in responses or row["response_tokens"] != len(row["response_ids"]):
                raise ValueError(f"Invalid response {row['id']}")
            responses[row["id"]] = tuple(row[k] for k in fields)
    data = defaultdict(list)
    with (folder / "scores.jsonl").open("rb") as f:
        for line in f:
            row = orjson.loads(line)
            key = responses.pop(row["id"])
            if key != tuple(row[k] for k in fields) or row["score"] not in (0, 1):
                raise ValueError(f"Invalid score {row['id']}")
            dataset, _, _, tokens, reason = key
            data[dataset].append((tokens, reason, row["score"]))
    if responses:
        raise ValueError(f"Missing scores in {folder}")
    metrics = json.loads((folder / "metrics.json").read_text())
    for name, rows in data.items():
        prefix = f"eval/accuracy/{name}/"
        if (
            len(rows) != metrics[prefix + "samples"]
            or sum(r[2] for r in rows) / len(rows) != metrics[prefix + "avg_at_n"]
        ):
            raise ValueError(f"Saved accuracy mismatch in {folder}/{name}")
    return data


def summarize(data):
    tokens, reason, score = map(np.asarray, zip(*data, strict=True))
    hit = reason == "length"
    repeat = reason == "repetition"
    if not np.isin(reason, ["length", "stop", "repetition"]).all():
        raise ValueError(f"Unexpected finish reasons: {np.unique(reason)}")
    if tokens.max() > CAPS[-1] or not np.isin(tokens[hit], [8192, CAPS[-1]]).all():
        raise ValueError("Unexpected generation limit")
    correct = (reason == "stop") & (score == 1)
    hist = np.bincount(tokens[correct], minlength=CAPS[-1] + 1).cumsum()
    bins = np.where(hit & (tokens == CAPS[-1]), 4, np.searchsorted([4096, 8192, 16384], tokens))
    caps = {}
    for c in CAPS:
        # A repetition after the deadline would already have been truncated.
        truncated = (tokens > c) | hit
        repeated = repeat & (tokens <= c)
        caps[str(c)] = {
            "accuracy": hist[c] / len(data),
            "over_cap": (tokens > c).mean(),
            "truncated": truncated.mean(),
            "repetition": repeated.mean(),
            "truncated_correct": (truncated & (score == 1)).mean(),
            "repetition_correct": (repeated & (score == 1)).mean(),
            "late_clean_correct": (hist[-1] - hist[c]) / len(data),
        }
    return {
        "raw_accuracy": score.mean(),
        "mean_tokens": tokens.mean(),
        "cap_hit": hit.mean(),
        "length_at_8192": (hit & (tokens == 8192)).mean(),
        "repetition": (reason == "repetition").mean(),
        "caps": caps,
        "bins": {
            name: {
                "samples": (bins == i).mean(),
                "correct_mass": ((bins == i) & correct).mean(),
                "repetition_mass": ((bins == i) & repeat).mean(),
            }
            for i, name in enumerate(BINS)
        },
    }, hist


def average(rows):
    if isinstance(rows[0], dict):
        return {k: average([r[k] for r in rows]) for k in rows[0]}
    return math.fsum(rows) / len(rows)


def analyze():
    models = {}
    curves = {}
    for model, folders in SOURCES.items():
        # TOP-D is intentionally out of scope for this cap-controlled analysis.
        if model.startswith("topd-"):
            continue
        data = {k: v for folder in folders for k, v in read(folder).items()}
        results = {}
        counts = {}
        for name, rows in data.items():
            results[name], counts[name] = summarize(rows)
        results["Math5"] = average([results[d] for d in MATH])
        # Integer weights preserve exact ties at every deadline.
        sizes = {d: len(data[d]) for d in MATH}
        if model == BASE:
            reference = sizes
        if sizes != reference:
            raise ValueError("Math5 sample counts differ")
        scale = math.lcm(*sizes.values())
        counts["Math5"] = sum(counts[d] * (scale // sizes[d]) for d in MATH)
        curves[model] = counts
        for name, result in results.items():
            result["n"] = len(data[name]) if name in data else sum(sizes.values())
            for b in result["bins"].values():
                b["correct_share"] = b["correct_mass"] / result["caps"]["24576"]["accuracy"]
                b["repetition"] = b["repetition_mass"] / b["samples"] if b["samples"] else None
            if model != BASE and name in curves[BASE]:
                lead = counts[name] > curves[BASE][name]
                result["first_grid_win"] = next((c for c in CAPS if lead[c]), None)
                result["sustained_win_from"] = int(np.flatnonzero(~lead)[-1] + 1) if lead[-1] else None
        models[model] = results
        print(model, results["Math5"]["raw_accuracy"], flush=True)
    return models


def plot_families(models, output_dir):
    import fvstyle as fv

    labels = {
        BASE: "RKL u160",
        "s0-4k-u60": "S0 4K b128 u60",
        "rkl-s0-4k-u80": "S0 4K u80",
        "s0-7k-u80": "S0 7K u80",
        "r512-globalnorm-u80": "R512 hard u80",
        "r512-globalnorm-u160": "R512 hard u160",
        "r512-soft-u160": "R512 soft u160",
        "fixedcap-u160": "FixedCap u160",
        **{f"full-fkl-u{u}": f"FKL u{u}" for u in (80, 160, 240, 320)},
        **{f"fkl-rstm-wu-u{u}": f"FKL rst-m WU u{u}" for u in (160, 320)},
        "ema-u80": "EMA u80",
        "ema-u240": "EMA u240",
    }
    labels.update(
        {
            "arm1a-u160": "RKL β₁=0 u160",
            "arm1b-u80": "RKL rst-m u80",
            "arm1b-u160": "RKL rst-m u160",
            "baseline-u80": "RKL current u80",
            "baseline-u240": "RKL current u240",
            "baseline-u320": "RKL current u320",
            **{f"eopd-u{u}": f"EOPD u{u}" for u in (80, 144, 192, 240, 320)},
            **{f"full-tv-u{u}": f"TV u{u}" for u in (80, 160, 240)},
            **{f"p0a-local-bc-u{u}": f"RKL rst-m noWU u{u}" for u in (80, 160)},
            **{f"p0b-warmup-u{u}": f"RKL rst-m WU u{u}" for u in (80, 160, 240)},
            "fkl-to-rkl-sw80-u160": "FKL→RKL switch u160",
            "rkl-s0-4k-u160": "S0 4K u160",
            "rkl-s0-7k-u80": "S0 7K u80 (eval batch)",
            "rkl-s0-7k-u160": "S0 7K u160",
            **{f"topq-rescue-u{u}": f"TopQ-Rescue u{u}" for u in (80, 160, 240)},
            "u0-qwen3-1.7b": "Student u0",
            "rkl-ema-tau0p05-u160": "EMA τ=.05 u160",
            "rkl-ema-tau0p15-u240": "EMA τ=.15 u240",
            "rkl-s0-4k-b128-r1-u80": "S0 4K b128/r1 u80",
        }
    )
    for name in models:
        labels.setdefault(name, name)
    {
        BASE: (fv.NEUTRALS["vink"], "o"),
        "s0-4k-u60": (fv.HUES["vcoral"], "s"),
        "r512-globalnorm-u160": (fv.HUES["vblue"], "^"),
        "full-fkl-u160": (fv.HUES["vviolet"], "D"),
        "ema-u240": (fv.HUES["vteal"], "v"),
    }
    # Ledger: each cell is one model's strict clean Math5 accuracy at an
    # offline replay deadline; delta cells subtract the same RKL-u160 rows.
    order = [key for key in labels if key in models and not key.startswith("topd-")]
    rows = {k: models[k]["Math5"] for k in order}
    score = np.array([[100 * row["caps"][str(c)]["accuracy"] for c in CAPS] for row in rows.values()])
    delta = score - score[order.index(BASE)]
    ylabels = [labels[k] for k in order]
    fig, (absolute, relative) = plt.subplots(
        1,
        2,
        figsize=(13.6, max(14.5, 4.2 + len(rows) * 0.31)),
        gridspec_kw={"width_ratios": (1, 1)},
    )
    fig.subplots_adjust(left=0.20, right=0.90, top=0.94, bottom=0.04, wspace=0.48)
    trained_runs = sum(not key.startswith("u0-") for key in rows)
    fig.text(
        0.55,
        0.987,
        "Training caps: S0 4K/7K and EMA 7K; other arms 16K.\n"
        f"{trained_runs} trained runs plus the untrained student; same saved 24K responses replayed. TOP-D excluded.",
        ha="center",
        va="top",
        fontsize=9,
        color=fv.HUES["vgray"],
    )
    image = absolute.imshow(score, cmap="viridis", vmin=20, vmax=55, aspect="auto")
    dimage = relative.imshow(delta, cmap="RdBu_r", vmin=-8, vmax=8, aspect="auto")
    caplabels = [f"{c // 1024}K" for c in CAPS]
    for ax, title in (
        (absolute, "A   Strict clean Math5 accuracy (%)"),
        (relative, "B   Difference from RKL u160 (pp)"),
    ):
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=12)
        ax.set_xticks(range(len(CAPS)), caplabels)
        ax.set_yticks(range(len(order)), ylabels, fontsize=9.5)
        ax.tick_params(axis="x", labelsize=10, length=0, pad=8)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_xticks(np.arange(-0.5, len(CAPS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.1)
        ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(len(order)):
        for j in range(len(CAPS)):
            absolute.text(
                j,
                i,
                f"{score[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=8.2,
                color=_contrast_text_color(plt.cm.viridis(np.clip((score[i, j] - 20) / 35, 0, 1))),
            )
            relative.text(
                j,
                i,
                f"{delta[i, j]:+.1f}" if i else "—",
                ha="center",
                va="center",
                fontsize=8.2,
                color=_contrast_text_color(plt.cm.RdBu_r(np.clip((delta[i, j] + 8) / 16, 0, 1))),
            )
    last_family = None
    for i, name in enumerate(order):
        current_family = "Untrained" if name.startswith("u0-") else family(name)
        if last_family is not None and current_family != last_family:
            for ax in (absolute, relative):
                ax.axhline(i - 0.5, color=fv.HUES["vgray"], lw=0.8, alpha=0.8)
        last_family = current_family
    cb1 = fig.colorbar(image, ax=absolute, fraction=0.045, pad=0.025)
    cb1.set_label("Accuracy (%)", fontsize=9)
    cb2 = fig.colorbar(dimage, ax=relative, fraction=0.045, pad=0.025)
    cb2.set_label("Percentage points", fontsize=9)
    fig.text(
        0.55,
        0.012,
        "Math5 n=32/4. Strict score requires finish_reason=stop, correct answer, and"
        " response length within the shown cap. Cell values are percentages / percentage-point differences.",
        ha="center",
        va="center",
        fontsize=9,
        color=fv.HUES["vgray"],
        wrap=True,
    )

    # The audit cannot infer imshow cell backgrounds for embedded value labels;
    # contrast is selected from the actual colormap luminance above.
    audit_issues = fv.audit(fig, ignore=["print-fit", "low-contrast"])
    if audit_issues:
        print("Figure audit (all-run cap matrix):", audit_issues)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "evaluation_all_runs_24k.png", dpi=350)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=analysis_dir("cap_controlled_score_analysis") / "summary.json")
    parser.add_argument("--output-dir", type=Path, default=MIRROROPD_ROOT / "docs/paper/figures/exp/cap-study")
    args = parser.parse_args()
    models = analyze()
    long_horizon = {}
    for label, folder in LONG_SOURCES.items():
        datasets = read(folder)
        selected = [datasets[name] for name in ("AIME24", "AIME25", "AIME26")]
        per_dataset = {}
        for name, rows in zip(("AIME24", "AIME25", "AIME26"), selected, strict=True):
            per_dataset[name] = {
                "n": len(rows),
                "accuracy": {
                    str(c): sum(reason == "stop" and score == 1 and tokens <= c for tokens, reason, score in rows)
                    / len(rows)
                    for c in LONG_CAPS
                },
                "raw_accuracy": sum(score for _, _, score in rows) / len(rows),
            }
        if len({row["n"] for row in per_dataset.values()}) != 1:
            raise ValueError(f"32K evaluation sample counts differ: {folder}")
        long_horizon[label] = {
            "source": str(folder),
            "cap_tokens": 32768,
            "datasets": per_dataset,
            "macro_accuracy": {
                str(c): math.fsum(per_dataset[name]["accuracy"][str(c)] for name in per_dataset) / 3 for c in LONG_CAPS
            },
        }
    summary = {
        "sources": {k: list(map(str, v)) for k, v in SOURCES.items()},
        "definitions": [
            "Rates are fractions. Math5 weights datasets equally. Raw accuracy matches eval/accuracy/*/avg_at_n.",
            "Accuracy requires stop, score 1 and tokens <= cap. over_cap counts observed tokens strictly above cap.",
            "Bins include their upper edge. >24K cap denotes length censoring at 24576, with unknown latent length.",
            "IFEval length finishes at 8192 stay in the 4K-8K bin. Larger caps replay available records only.",
            "correct_mass is the fraction of all samples correct in a bin. correct_share normalizes by clean accuracy.",
            "Bin repetition is repetition_mass / samples after weighting, null for empty bins.",
            "Truncated includes over_cap and all length finishes. Repetition counts only finishes by cap.",
            "Raw minus clean accuracy equals truncated_correct plus repetition_correct (fractions of all responses).",
            "late_clean_correct is clean accuracy lost to the shorter deadline relative to 24576.",
            "Wins compare clean accuracy to baseline-u160. Sustained wins hold at every integer through 24576.",
        ],
        "models": models,
        "long_horizon_32k": long_horizon,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    plot_families(models, args.output_dir)


if __name__ == "__main__":
    main()
