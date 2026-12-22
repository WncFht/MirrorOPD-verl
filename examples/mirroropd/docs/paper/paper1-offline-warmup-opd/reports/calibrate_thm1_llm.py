# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Recompute Math5 EOS branch masses from existing evaluations. No model execution."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

DATASETS = {"AMC23": (40, 32), "AIME24": (30, 32), "AIME25": (30, 32), "AIME26": (30, 32), "MATH-500": (500, 4)}
OFFLINE = "offline-full-fkl-qwen3-1.7b-base-4x-lr1e"
BASE = "math5_n32/results"
REPEAT_U160 = Path("base-lr1e6-u160-to-opd-rkl/evals/u0") / BASE
SOURCES = [
    ("Cold", "base-u0-to-opd-rkl-r16-u640", (0, 320, 640)),
    ("Warm", "base-warmup-u960-to-opd-rkl-r16-u640", (0, 320, 640)),
    ("Offline 1e-5", OFFLINE + "5", (160, 320, 480, 640, 800, 960)),
    ("Offline 1e-6", OFFLINE + "6", (160, 480, 640, 800, 960)),
    ("Inst 1e-5", "qwen-rkl-lr1e-5-u160-20261215", (32, 80, 160)),
    ("Inst 1e-6", "qwen-rkl-lr1e-6-baseline-20261214", (32, 160)),
]


def checkpoints():
    for label, run, steps in SOURCES:
        for step in steps:
            folder = BASE
            model, update = run, step
            if step == 0:
                model, update = OFFLINE + "5", 960 if label == "Warm" else 0
            if label.startswith("Inst"):
                folder = "math5_n32" if label == "Inst 1e-6" and step == 160 else "all"
            yield label, step, Path(model) / "evals" / f"u{update}" / folder


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_math5(path):
    """Validate the balanced per-question grid before assigning per-response weights."""
    protocol = json.loads((path / "inputs.json").read_text())["protocols"]["math"]
    metrics = json.loads((path / "metrics.json").read_text())
    require(protocol["max_new_tokens"] == 24576, f"unexpected cap at {path}")
    digest = hashlib.sha256()
    groups = {ds: {} for ds in DATASETS}
    with (path / "scores.jsonl").open("rb") as stream:
        for line in stream:
            digest.update(line)
            r = json.loads(line)
            ds = r["dataset"]
            if ds not in groups:
                continue
            key = (r["source_id"], r["sample_index"])
            reason, length, score = r["finish_reason"], r["response_tokens"], r["score"]
            require(key not in groups[ds] and key[1] in range(DATASETS[ds][1]), f"invalid index {ds} {key}")
            require(reason in {"stop", "repetition", "length"}, f"unexpected finish {reason}")
            require(score in (0, 1) and 0 < length <= 24576, f"invalid score or length {path} {key}")
            groups[ds][key] = (reason, length, score)
    rows = []
    for ds, (questions, n) in DATASETS.items():
        grid = groups[ds]
        require(len(grid) == questions * n and len({k[0] for k in grid}) == questions, f"incomplete {path} {ds}")
        prefix = f"eval/accuracy/{ds}/"
        counts = Counter(r for r, _, _ in grid.values())
        checks = {
            "samples": len(grid),
            "questions": questions,
            "response_tokens_mean": sum(length for _, length, _ in grid.values()) / len(grid),
            "avg_at_n": sum(y for _, _, y in grid.values()) / len(grid),
        }
        for reason in ("stop", "repetition", "length"):
            checks[f"finish_reason/{reason}_count"] = counts[reason]
        for field, value in checks.items():
            require(
                math.isclose(value, metrics[prefix + field], abs_tol=1e-10), f"metrics mismatch {path} {ds} {field}"
            )
        rows.extend((1 / (len(DATASETS) * len(grid)), *obs) for obs in grid.values())
    return rows, digest.hexdigest(), protocol


def summary(rows, pooled=False, cap=24576):
    """At a smaller cap hold the original branch label fixed, clipping only token weights."""

    def total(func):
        return math.fsum(
            (1 / len(rows) if pooled else w) * func(reason, min(length, cap), score)
            for w, reason, length, score in rows
        )

    good = total(lambda r, length, y: r == "stop")
    bad = total(lambda r, length, y: r != "stop")
    gt = total(lambda r, length, y: length if r == "stop" else 0)
    bt = total(lambda r, length, y: length if r != "stop" else 0)
    lg, lb = gt / good if good else None, bt / bad if bad else None
    share = gt / (gt + bt)
    kappa = lb / lg if good and bad else None
    if kappa is not None:
        require(math.isclose(good / (good + kappa * bad), share, abs_tol=1e-12), "Möbius identity failed")
    return {
        "stop": good,
        "strict": total(lambda r, length, y: y if r == "stop" else 0),
        "raw": total(lambda r, length, y: y),
        "rep": total(lambda r, length, y: r == "repetition"),
        "length": total(lambda r, length, y: r == "length"),
        "LG": lg,
        "LB": lb,
        "kappa": kappa,
        "good_token_share": share,
    }


def checked_source(root, rel):
    """Job 666 evaluates the missing offline model again as its *pre-update* u0."""
    if rel != Path(OFFLINE + "6") / "evals/u160" / BASE or (root / rel / "scores.jsonl").is_file():
        return rel
    path = root / REPEAT_U160
    if not all((path / f).is_file() for f in ("inputs.json", "metrics.json", "scores.jsonl", "complete.json")):
        return rel
    model = json.loads((path.parent / "evaluation.json").read_text())["model"]
    expected = Path(OFFLINE + "6") / "ckpts/u160/hf"
    require(Path(model["path"]).parts[-4:] == expected.parts, "unexpected offline model for job 666")
    require(
        model["identity"] == json.loads((path / "inputs.json").read_text())["inputs"]["model"],
        "u0 evaluation identity mismatch",
    )
    return REPEAT_U160


def calibrate(root):
    cache = {}
    protocols = {}
    output = []
    for label, step, primary in checkpoints():
        rel = checked_source(root, primary)
        entry = {"arm": label, "u": step, "path": str(rel)}
        output.append(entry)
        path = root / rel
        if not (path / "scores.jsonl").is_file():
            entry["missing"] = "scores.jsonl"
            if label == "Offline 1e-6" and step == 160:
                entry["pending_alternative"] = str(REPEAT_U160)
            continue
        if rel not in cache:
            rows, digest, protocol = read_math5(path)
            key = ",".join(map(str, protocol["stop_token_ids"]))
            require(protocols.setdefault(key, protocol) == protocol, f"mixed protocols for {key}")
            cache[rel] = {
                "sha256": digest,
                "protocol": key,
                "counts": dict(Counter(r for _, r, _, _ in rows)),
                "macro": summary(rows),
                "pooled": summary(rows, pooled=True),
                "clip16384": summary(rows, cap=16384),
            }
        entry.update(cache[rel])
    return {"protocols": protocols, "checkpoints": output}


def plot(data, path):
    """Show the certified example separately from the Math5 measurements."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FuncFormatter

    teal, red, blue = "#06796c", "#b64229", "#255887"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    x = np.linspace(0.65, 1, 1201)
    m = x**2 * (3 - 2 * x)
    for g, color, label in [(1, blue, "Sequence mean"), (8, red, "Token mean")]:
        drift = 0.58 + 0.4 * m / (m + g * (1 - m)) - x
        left.plot(x, drift, color=color, lw=2, label=label)
        for i in np.flatnonzero(np.diff(np.signbit(drift))):
            stable = drift[i] > 0
            root = x[i] - drift[i] * (x[i + 1] - x[i]) / (drift[i + 1] - drift[i])
            left.scatter(root, 0, facecolor=color if stable else "white", edgecolor=color, s=38, zorder=5)
            if g == 8:
                left.annotate(
                    f"{root:.3f}",
                    (root, 0),
                    xytext=(-34 if root > 0.95 else -18, -18 if stable else 11),
                    textcoords="offset points",
                    color=color,
                )
    left.axhline(0, color="#728294", lw=0.8)
    left.set(xlim=(0.65, 1.005), ylim=(-0.022, 0.032), xlabel="State x", ylabel="Drift T(x) − x")
    left.set_title("A   Cubic response near the roots", loc="left", weight="bold")
    left.legend(frameon=False, loc="upper center", ncols=2, fontsize=9)

    points = [
        (r["arm"], r["u"], r["macro"])
        for r in data["checkpoints"]
        if "macro" in r and r["u"] and r["arm"] in {"Cold", "Warm", "Inst 1e-5"}
    ]
    for i, (_, _, obs) in enumerate(points):
        values = [100 * obs["good_token_share"], 100 * obs["stop"]]
        right.plot(values, [i, i], color="#a1b0bc", lw=2, zorder=1)
        for value, color, label in zip(values, (red, teal), ("Token share", "Stop rate"), strict=True):
            right.scatter(value, i, color=color, label=label if i == 0 else None, zorder=2)
    right.set_yticks(range(len(points)), [f"{arm}  u{u}" for arm, u, _ in points])
    right.set(xscale="log", xlim=(0.016, 110), ylim=(len(points) - 0.45, -1.55), xlabel="Math5 share (%, log scale)")
    right.set_xticks([0.02, 0.1, 0.5, 2, 10, 50, 100])
    right.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    right.set_title("B   Qwen3-1.7B completions", loc="left", weight="bold")
    right.legend(frameon=False, loc="upper center", ncols=2, fontsize=9)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[7] / "mirroropd_store/models")
    parser.add_argument("--output", type=Path, default=Path("thm1_math5.json"))
    parser.add_argument("--plot", type=Path, help="Optional figure, requires NumPy and Matplotlib.")
    args = parser.parse_args()
    require(args.models.is_dir(), f"missing models directory {args.models}")
    data = calibrate(args.models)
    for row in data["checkpoints"]:
        print(row["arm"], row["u"], row.get("macro", "MISSING " + row["path"]))
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if args.plot:
        plot(data, args.plot)


if __name__ == "__main__":
    main()
