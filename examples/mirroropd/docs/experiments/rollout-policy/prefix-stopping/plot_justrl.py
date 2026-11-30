# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Plot JustRL heldout readouts and outer-start prefix agreement lengths."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
DOCS = ROOT / "examples/mirroropd/docs/experiments"


def readouts(run, arm):
    rows = [json.loads(line) for line in (ROOT / "runs" / run / arm / "metrics.jsonl").read_text().splitlines()]
    return rows


def main():
    run = "r1-justrl-unweighted-reuse16-480u-20261128-bsud-quicksilver-glrm-7"
    rows = readouts(run, "reuse8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for bank, label in [("public_initial", "Initial256"), ("public_teacher", "Teacher64")]:
        key = f"eval/rkl_256_64/{bank}/all/question_mean"
        points = [(r["step"], r["data"][key]) for r in rows if key in r["data"]]
        axes[0].semilogy(*zip(*points, strict=True), label=label)
    agreement = [r for r in rows if "prefix_agreement/responses" in r["data"]]
    # Only outer starts; every record describes the actor BEFORE its logged update.
    if len(agreement) != 480 or any(r["data"]["prefix_agreement/responses"] != 64 for r in agreement):
        raise ValueError("Expected 480 agreement records, each with 64 responses")
    agreement = [r for r in agreement if (r["step"] - 1) % 16 == 0]
    if len(agreement) != 30:
        raise ValueError("Expected 30 complete outer-start readouts")
    for mode, label in [
        ("one_sided", "One-sided"),
        ("two_sided", "Two-sided"),
        ("absolute_increments", "Absolute increments"),
    ]:
        key = f"prefix_agreement/native/{mode}/a4/retained_mean"
        axes[1].plot([(r["step"] - 1) // 16 + 1 for r in agreement], [r["data"][key] for r in agreement], label=label)
    axes[0].set(xlabel="Applied optimizer updates", ylabel="Heldout reverse KL", title="R1 student / JustRL teacher")
    axes[1].set(
        xlabel="Outer (before inner0)", ylabel="Mean agreement length (tokens)", title="Threshold a=4; native support"
    )
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    folder = DOCS / "rollout-policy/prefix-stopping/figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "justrl-agreement.png", dpi=170)
    plt.close(fig)

    # Keep the three criteria separate so signed cancellation does not hide A_n.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    exported = []
    x = [(r["step"] - 1) // 16 + 1 for r in agreement]
    for ax, mode, title in zip(
        axes,
        ("one_sided", "two_sided", "absolute_increments"),
        ("One-sided: S < -a", "Two-sided: |S| > a", "Absolute increments: A > a"),
        strict=True,
    ):
        for threshold, color in [(1, "C0"), (4, "C1"), (16, "C2")]:
            stem = f"prefix_agreement/native/{mode}/a{threshold}"
            y = [r["data"][f"{stem}/retained_mean"] for r in agreement]
            ax.plot(x, y, color=color, label=f"a={threshold}")
            if threshold == 4:
                ax.fill_between(
                    x,
                    [r["data"][f"{stem}/retained_p25"] for r in agreement],
                    [r["data"][f"{stem}/retained_p75"] for r in agreement],
                    color=color,
                    alpha=0.17,
                    label="a=4: response IQR",
                )
            for outer, record, value in zip(x, agreement, y, strict=True):
                exported.append(
                    dict(
                        outer=outer,
                        before_update=record["step"] - 1,
                        mode=mode,
                        threshold=threshold,
                        mean=value,
                        hit_fraction=record["data"][f"{stem}/hit_fraction"],
                        full_length_mean=record["data"]["prefix_agreement/full_length_mean"],
                    )
                )
        ax.set(title=title, xlabel="Outer (fresh rollout, inner0)", yscale="log")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Teacher–student prefix agreement length (tokens)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"justrl-prefix-agreement.{ext}", dpi=180)
    plt.close(fig)
    data_folder = folder.parent / "data"
    data_folder.mkdir(exist_ok=True)
    import hashlib

    source = ROOT / "runs" / run / "reuse8/metrics.jsonl"
    (data_folder / "justrl-agreement.json").write_text(
        json.dumps(
            dict(
                source=str(source.relative_to(ROOT)),
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                rows=exported,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
