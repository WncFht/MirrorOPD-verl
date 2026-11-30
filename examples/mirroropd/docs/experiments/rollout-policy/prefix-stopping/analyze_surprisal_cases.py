# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen trajectory-length, signed-delta and stopping diagnostics for this report.

CPU-only; run with .venv-vllm028/bin/python from the repository root.
"""

import json
from pathlib import Path

import analyze_surprisal as base
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import PowerNorm
from matplotlib.ticker import PercentFormatter
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures/teacher-surprisal"
DATA = ROOT / "data/teacher-surprisal"
SELECTED = (1, 9, 18)
RULES = ("e", "B", "H", "U", "abs_delta_sum")
COLORS = (*base.COLORS, "#64748b")


def repetition_audit(ids, maximum_period):
    """Offline exact contiguous token periods; semantic repetition can be broader."""
    best_count, best_period, first_trigger = 0, None, None
    for period in range(16, maximum_period + 1):
        equal = ids[:-period] == ids[period:]
        changes = np.diff(np.r_[False, equal, False].astype(int))
        starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
        for start, end in zip(starts, ends, strict=True):
            count = int((end - start) // period) + 1
            if count > best_count:
                best_count, best_period = count, period
            if count >= 8:
                trigger = int(start + 8 * period)
                first_trigger = trigger if first_trigger is None else min(first_trigger, trigger)
    return {
        "maximum_period": maximum_period,
        "min_period": 16,
        "min_count": 8,
        "maximum_observed_count": best_count,
        "period_of_maximum_count": best_period,
        "first_trigger_token": first_trigger,
    }


def main():
    arm = Path(base.DEFAULT_RUN) / "seed42"
    sources = []
    batches = {o: base.load_outer(arm, o, sources)[0] for o in range(1, 19)}
    thresholds = json.loads((DATA / "provenance.json").read_text())["thresholds"]
    config = yaml.safe_load((arm / "config.yaml").read_text())
    tokenizer_path = Path(config["actor_rollout_ref"]["model"]["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    result = {"selected": SELECTED, "batch_distributions": [], "cases": [], "delta": [], "position": []}
    source_hashes = [*sources, {"path": str(tokenizer_path), "sha256": base.digest(tokenizer_path)}]

    # Full-batch endpoints, including untriggered paths; point masses remain explicit.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained", sharey=True)
    for ax, outer in zip(axes, SELECTED, strict=True):
        rows = batches[outer]
        for field, color in zip(("T", *RULES), ("#172b45", *COLORS), strict=True):
            stops = [
                (r["T"], False) if field == "T" else base.crossing(r["v"][field], thresholds[field]["50"]) for r in rows
            ]
            values = np.array([v for v, _ in stops])
            ordered = np.sort(values)
            ax.step(
                ordered, np.arange(1, 65) / 64, where="post", color=color, label=field, lw=2 if field == "T" else 1.5
            )
            if field != "T":
                item = {
                    "outer": outer,
                    "metric": field,
                    "threshold": thresholds[field]["50"],
                    "q0_q25_q50_q75_q100": np.quantile(values, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                    "crossed": sum(flag for _, flag in stops),
                    "not_crossed": sum(not flag for _, flag in stops),
                    "mean": float(values.mean()),
                }
                result["batch_distributions"].append(item)
        ax.set(
            xscale="log", xlim=(1, 40000), title=f"Outer {outer} | all 64 paths", xlabel="Endpoint token (log scale)"
        )
        ax.set_xticks([10, 100, 1000, 10000, 32768], ["10", "100", "1k", "10k", "32k"])
        ax.grid(axis="y")
    axes[0].set_ylabel("Fraction ending at or before token")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[-1].legend(loc="upper left")
    fig.suptitle(
        "Within-batch length distributions | frozen outer-1 P50 thresholds\n"
        "Curve endpoints include original ends; crossing / non-crossing counts are reported separately"
    )
    base.finish(fig, FIGURES / "cases-batch-length-cdf.png")

    # Show all paths: row ordering matches the original batch heatmaps.
    matrices = []
    for o in SELECTED:
        end = int(np.ceil(max(r["T"] for r in batches[o]) / 64))
        matrix = np.full((64, end), np.nan)
        for i, r in enumerate(batches[o]):
            bins = base.bin_path(r["v"]["d"], 64, "mean")
            matrix[i, : len(bins)] = bins
        matrices.append(matrix)
    pooled = np.concatenate([m[np.isfinite(m)] for m in matrices])
    hi = float(np.quantile(pooled, 0.99))
    fig, axes = plt.subplots(1, 3, figsize=(16, 7), layout="constrained", sharey=True)
    for ax, o, matrix in zip(axes, SELECTED, matrices, strict=True):
        cmap = plt.get_cmap("YlOrRd").copy()
        cmap.set_bad("#e2e8f0")
        im = ax.imshow(
            matrix,
            origin="upper",
            aspect="auto",
            interpolation="nearest",
            extent=(0, matrix.shape[1] * 64, 64.5, 0.5),
            cmap=cmap,
            norm=PowerNorm(0.5, vmin=0, vmax=hi, clip=True),
        )
        clipped = np.mean(matrix[np.isfinite(matrix)] > hi)
        ax.set(title=f"Outer {o} | {100 * clipped:.2f}% bins above color limit", xlabel="Response token")
        ax.tick_params(axis="x", labelrotation=30)
    axes[0].set_ylabel("Trajectory # (original ID order)")
    fig.colorbar(
        im,
        ax=list(axes),
        orientation="horizontal",
        shrink=0.65,
        extend="max",
        ticks=[0, hi * 0.1, hi * 0.4, hi],
        format="%.2g",
        label="64-token mean d (nats); pooled P99 color ceiling; values are not changed",
    )
    fig.suptitle(
        "d is mostly small, with a long upper tail\n"
        "Light = near zero; red = higher; gray = ended; original full-range plots remain available"
    )
    base.finish(fig, FIGURES / "cases-d-readable.png")
    result["d_color"] = {
        "pooled_bin_mean_p50_p90_p99_max": np.quantile(pooled, [0.5, 0.9, 0.99, 1]).tolist(),
        "power": 0.5,
    }

    # Explicit extrema: shortest and longest in each displayed batch, plus every cap hit.
    selected_cases = []
    for outer in SELECTED:
        ordered = sorted(batches[outer], key=lambda r: r["T"])
        selected_cases.extend([(outer, "shortest", ordered[0]), (outer, "longest", ordered[-1])])
    selected_cases.extend(
        (o, "cap", r) for o, rows in batches.items() for r in rows if r["T"] == 32768 and o not in SELECTED
    )
    fig, axes = plt.subplots(6, 3, figsize=(16, 16), layout="constrained")
    for case_index, (outer, kind, row) in enumerate(selected_cases):
        v, length = row["v"], row["T"]
        trace = arm / "student-traces" / f"before-update-{(outer - 1) * 16:06d}" / f"{row['id']}.npz"
        with np.load(trace) as archive:
            ids = archive["response_token_ids"].tolist()
            prompt = tokenizer.decode(archive["prompt_token_ids"].tolist(), skip_special_tokens=False)
        text = tokenizer.decode(ids, skip_special_tokens=False)
        # Keep full local evidence, rather than selecting only snippets supporting an interpretation.
        stem = f"length-case-o{outer:03d}-{row['id'][:8]}"
        (DATA / f"{stem}.txt").write_text(f"PROMPT\n{prompt}\n\nRESPONSE ({length} tokens)\n{text}\n")
        item = {
            "outer": outer,
            "kind": kind,
            "id": row["id"],
            "T": length,
            "prompt": prompt,
            "head": text[:1300],
            "tail": text[-1600:],
            "first8192": {k: float(v[k][:8192].mean()) for k in ("H", "e", "d", "delta")},
            "full": {k: float(v[k].mean()) for k in ("H", "e", "d", "delta")},
            "tail1024": {k: float(v[k][-1024:].mean()) for k in ("H", "e", "d", "delta")},
            "tail1024_H_below_1e_4": float(np.mean(v["H"][-1024:] < 1e-4)),
            "boxed_count": text.count("\\boxed"),
            "ends_with_im_end": text.endswith("<|im_end|>"),
            "repetition_audits": [repetition_audit(np.asarray(ids), 128)],
            "stops": {},
        }
        # Quantify a stable repetition marker without claiming it is the exact semantic onset.
        if length == 32768:
            needle = "\\boxed{" + {9: "14", 13: "123", 17: "198765"}[outer] + "}"
            decoded_prefix = tokenizer.decode(ids, skip_special_tokens=False)
            char_offset = decoded_prefix.find(needle)
            # Full-prefix decode gives exact character coordinates; map by prefix search, not byte-token concatenation.
            low, high = 1, length
            while low < high:
                mid = (low + high) // 2
                if needle in tokenizer.decode(ids[:mid], skip_special_tokens=False):
                    high = mid
                else:
                    low = mid + 1
            first_box_token = low
            item["repetition_audits"].append(repetition_audit(np.asarray(ids), 512))
            item["repeated_answer"] = needle
            item["repeated_answer_first_token"] = first_box_token
            item["repeated_answer_count"] = text.count(needle)
            item["first_answer_char"] = char_offset
        for field in base.METRICS:
            threshold = thresholds[field]["50"]
            stop, crossed = base.crossing(v[field], threshold)
            start, end = max(0, stop - 33), min(length, stop + 32)
            item["stops"][field] = {
                "token": stop,
                "crossed": crossed,
                "threshold": threshold,
                "value": float(v[field][stop - 1]),
                "context": tokenizer.decode(ids[start:end], skip_special_tokens=False),
                "selected_token": tokenizer.decode(ids[stop - 1 : stop], skip_special_tokens=False),
            }
        result["cases"].append(item)
        if case_index < 6:
            for col, fields in enumerate((("H",), ("e", "d"), ("C", "B"))):
                ax = axes[case_index, col]
                for f, color in zip(fields, base.COLORS, strict=False):
                    ax.plot(np.arange(1, length + 1), v[f], color=color, lw=0.8, label=f)
                ax.set_title(f"o{outer} {kind}: {length:,} tokens | {row['id'][:8]}", fontsize=10)
                ax.legend(ncol=2, fontsize=8)
                ax.grid(axis="y")
                if case_index == 5:
                    ax.set_xlabel("Response token")
                ax.set_ylabel("nats")
    fig.suptitle(
        "Shortest and longest response in each batch | full path, no peak clipping\n"
        "A low-entropy tail can be a repetitive continuation; inspect saved text alongside these curves"
    )
    base.finish(fig, FIGURES / "cases-short-long-paths.png")

    cap_cases = [c for c in result["cases"] if c["T"] == 32768]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), layout="constrained")
    for index, case in enumerate(cap_cases):
        row = next(r for r in batches[case["outer"]] if r["id"] == case["id"])
        for col in (0, 1):
            ax = axes[index, col]
            for field, color in zip(("H", "d", "delta"), base.COLORS, strict=False):
                values = np.abs(row["v"][field])
                if col == 0:
                    values = base.bin_path(values, 256, "mean")
                    x = np.minimum(np.arange(1, len(values) + 1) * 256, row["T"])
                else:
                    values = values[-128:]
                    x = np.arange(row["T"] - 127, row["T"] + 1)
                ax.plot(
                    x, np.maximum(values, 1e-12), color=color, lw=1, label="abs(delta)" if field == "delta" else field
                )
            ax.set(yscale="log", ylabel="nats (log scale)", xlabel="Response token")
            ax.set_title(
                f"Outer {case['outer']} | " + ("256-token means over full path" if col == 0 else "Raw last 128 tokens")
            )
            ax.grid(axis="y")
            ax.legend(fontsize=8, ncol=3)
    fig.suptitle(
        "Three 32k responses: repetitive tails become predictable to both models\n"
        "Log display floor 1e-12; low entropy is not evidence that the repeated answer is correct"
    )
    base.finish(fig, FIGURES / "cases-cap-tails.png")

    # Signed delta matters: delta < 0 is teacher rejection relative to student.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    for ax, outer in zip(axes, SELECTED, strict=True):
        delta = np.concatenate([r["v"]["delta"] for r in batches[outer]])
        e = np.concatenate([r["v"]["e"] for r in batches[outer]])
        h = np.concatenate([r["v"]["H"] for r in batches[outer]])
        student = np.concatenate([r["v"]["student_surprisal"] for r in batches[outer]])
        np.testing.assert_allclose(e, -delta + student - h, atol=1e-12)
        ax.hexbin(delta, e, gridsize=90, bins="log", mincnt=1, cmap="viridis")
        xx = np.array([delta.min(), delta.max()])
        ax.plot(xx, -xx, color="#e76f28", ls="--", lw=1, label="e = -delta (reference)")
        ax.axvline(0, color="#64748b", lw=0.6)
        ax.axhline(0, color="#64748b", lw=0.6)
        ax.set(title=f"Outer {outer} | all tokens", xlabel="delta = log q(y) - log p(y)", ylabel="e (nats)")
        ax.legend(fontsize=8)
        for condition, mask in (
            ("delta<-8", delta < -8),
            ("delta>8", delta > 8),
            ("abs(delta)>8", np.abs(delta) > 8),
            ("e>8", e > 8),
        ):
            result["delta"].append(
                {
                    "outer": outer,
                    "condition": condition,
                    "count": int(mask.sum()),
                    "fraction_e_gt8": float(np.mean(e[mask] > 8)) if mask.any() else None,
                    "fraction_delta_lt_minus8": float(np.mean(delta[mask] < -8)) if mask.any() else None,
                    "mean_e": float(e[mask].mean()) if mask.any() else None,
                }
            )
        # Preserve distinct counterexamples and their text windows.
        conditions = {
            "negative_delta_without_large_e": (delta < -8) & (e <= 8),
            "large_positive_delta": delta > 8,
            "large_e_small_delta": (e > 8) & (np.abs(delta) < 1),
        }
        offset = 0
        for row in batches[outer]:
            for name, mask in conditions.items():
                local = np.flatnonzero(mask[offset : offset + row["T"]])
                if len(local) and not any(
                    c.get("kind") == name and c["outer"] == outer for c in result.get("counterexamples", [])
                ):
                    i = int(local[0])
                    trace = arm / "student-traces" / f"before-update-{(outer - 1) * 16:06d}" / f"{row['id']}.npz"
                    with np.load(trace) as archive:
                        ids = archive["response_token_ids"].tolist()
                    result.setdefault("counterexamples", []).append(
                        {
                            "outer": outer,
                            "id": row["id"],
                            "kind": name,
                            "token": i + 1,
                            "e": float(row["v"]["e"][i]),
                            "delta": float(row["v"]["delta"][i]),
                            "H": float(row["v"]["H"][i]),
                            "context": tokenizer.decode(ids[max(0, i - 32) : i + 33], skip_special_tokens=False),
                        }
                    )
            offset += row["T"]
    fig.suptitle(
        "Signed delta and excess share -log q, but are not equivalent\n"
        "Hexagon color = log token count within each panel; dashed line is a reference, not a fit"
    )
    base.finish(fig, FIGURES / "cases-delta-excess.png")

    # Matched path cohorts prevent later blocks silently dropping shorter responses.
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), layout="constrained", sharex="col")
    for column, outer in enumerate(SELECTED):
        ax = axes[0, column]
        cohort = [r for r in batches[outer] if r["T"] >= 2048]
        for field, color in zip(("d", "e"), base.COLORS, strict=False):
            arrays = np.array([r["v"][field][:2048].reshape(8, 256) for r in cohort])
            ax.plot(np.arange(8) * 256 + 128, arrays.mean(axis=(0, 2)), marker="o", color=color, label=f"mean {field}")
            axes[1, column].plot(
                np.arange(8) * 256 + 128,
                (arrays > 1).mean(axis=(0, 2)),
                marker="o",
                color=color,
                label=f"fraction {field} > 1",
            )
        first = np.array([r["v"]["d"][:256].mean() for r in cohort])
        late = np.array([r["v"]["d"][1792:2048].mean() for r in cohort])
        for r in cohort:
            v = r["v"]["d"]
            result["position"].append(
                {
                    "outer": outer,
                    "id": r["id"],
                    "T": r["T"],
                    "first256_mean_e": float(r["v"]["e"][:256].mean()),
                    "tokens1793_2048_mean_e": float(r["v"]["e"][1792:2048].mean()),
                    "first256_mean_d": float(v[:256].mean()),
                    "tokens1793_2048_mean_d": float(v[1792:2048].mean()),
                    "last256_mean_d": float(v[-256:].mean()),
                    "first_half_gt1_rate": float(np.mean(v[: len(v) // 2] > 1)),
                    "second_half_gt1_rate": float(np.mean(v[len(v) // 2 :] > 1)),
                }
            )
        ax.set(
            title=f"Outer {outer}: same {len(cohort)} paths in all blocks\n"
            f"Block 8 d lower than block 1: {np.sum(late < first)}/{len(cohort)}",
            xlabel="Response token (256-token blocks)",
            ylabel="nats/token",
        )
        ax.grid(axis="y")
        ax.legend()
        lower = axes[1, column]
        lower.set(xlabel="Response token (256-token blocks)", ylabel="Fraction above 1 nat")
        lower.yaxis.set_major_formatter(PercentFormatter(1))
        lower.grid(axis="y")
        lower.legend()
    fig.suptitle(
        "Is d concentrated near the start? | matched paths with T >= 2048\n"
        "Position and task-stage effects remain; this is not a universal per-path monotonic law"
    )
    base.finish(fig, FIGURES / "cases-d-position-matched.png")
    base.write_csv(DATA / "cases-d-position.csv", result["position"])
    result["sources"] = source_hashes
    result["script_sha256"] = base.digest(Path(__file__))
    result["formula_generator_sha256"] = base.digest(Path(base.__file__))
    (DATA / "cases-analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ["sources", "cases", "position"]}, ensure_ascii=False, indent=2
        )
    )
    for case in result["cases"]:
        print(
            "CASE",
            case["outer"],
            case["kind"],
            case["id"][:8],
            case["T"],
            case["tail1024"],
            "boxed",
            case["boxed_count"],
            "first",
            case.get("repeated_answer_first_token"),
            "stops",
            {k: v["token"] for k, v in case["stops"].items()},
        )


if __name__ == "__main__":
    main()
