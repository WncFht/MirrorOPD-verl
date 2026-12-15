# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytic prefix kernels, using the figure-viz palette and render audit.

Semantic ledger: omega>0 is the exclusive current/behavior prefix density ratio;
h is the raw detached multiplier of token KL, with no batch normalization.
Each line is an analytic kernel, not a training observation. Color denotes a
kernel family; dash pattern denotes its parameter. Geometry ledger: equal-width
panels compare identical omega ranges within each figure; matched panels share
both log axes. Sequence kernels have the same scalar shape but their argument
is the FULL trajectory ratio, not omega. Conditional budgets depend on a path
and therefore have no single-valued h(omega) curve.
"""

import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def figure_style(skill):
    """Load the explicitly requested shared figure-viz skill assets."""
    spec = importlib.util.spec_from_file_location("fvstyle", skill / "assets/mpl/fvstyle.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.apply_rc("paper")
    return module


def power(w, alpha):
    return np.exp(alpha * np.log(w))


def rational(w, strength):
    return (1 + strength) * w / (1 + strength * w)


def vespo(w, shape, rate):
    return np.exp(shape * np.log(w) + rate * (1 - w))


def decorate(ax, title, *, logx=False, logy=False):
    ax.set_title(title, loc="left", pad=10)
    ax.set_xlabel(r"Prefix density ratio $\omega=p_t/\nu_t$")
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, which="major", linewidth=0.45)
    ax.margins(x=0.015, y=0.05)


def export(fig, output, stem, fv, caption):
    fig.text(0.5, 0.025, caption, ha="center", fontsize=9, color=fv.NEUTRALS["baseline"])
    fig.canvas.draw()
    # The overview has ten curves but only four family hues plus two neutral
    # references; dash patterns encode parameters, not ten independent colors.
    problems = fv.audit(fig, ignore=["palette-overflow"] if stem == "weight-kernel-mechanisms" else [])
    (output / f"{stem}.audit.json").write_text(json.dumps(problems, indent=2, default=str) + "\n")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"{stem}.{extension}", dpi=210)
    plt.close(fig)
    print(stem, problems)


def comparison(output, fv):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.5))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.22, top=0.65, wspace=0.3)
    colors = fv.HUES
    kernels = [
        ("Exact IS", lambda w: w, fv.NEUTRALS["baseline"], ":"),
        ("No correction", lambda w: np.ones_like(w), fv.NEUTRALS["vink"], "--"),
        (r"Power $\alpha=0.25$", lambda w: power(w, 0.25), colors["vteal"], "-"),
        (r"Power $\alpha=0.5$", lambda w: power(w, 0.5), colors["vteal"], "--"),
        (r"Power $\alpha=0.75$", lambda w: power(w, 0.75), colors["vteal"], "-."),
        (r"Rational $\lambda=1/3$", lambda w: rational(w, 1 / 3), colors["vorange"], "-"),
        (r"Rational $\lambda=1$", lambda w: rational(w, 1), colors["vorange"], "--"),
        (r"Rational $\lambda=3$", lambda w: rational(w, 3), colors["vorange"], "-."),
        (r"VESPO $(c,d)=(2,3)$", lambda w: vespo(w, 2, 3), colors["vviolet"], "-"),
        (r"Geometric $n=16$", lambda w: power(w, 1 / 16), colors["vblue"], "-"),
    ]
    for i, ax in enumerate(axes):
        w = np.linspace(0.1 if i else 0.0001, 4, 1200)
        for label, kernel, color, style in kernels:
            h = kernel(w)
            ax.plot(w, h / w if i else h, label=label, color=color, linestyle=style)
        decorate(ax, "(a) Raw KL multiplier" if not i else "(b) Relative to exact IS")
        ax.set_ylabel(r"$h(\omega)$" if not i else r"$h(\omega)/\omega$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False)
    export(
        fig,
        output,
        "weight-kernel-mechanisms",
        fv,
        "Analytic kernels; detached raw weights; no batch normalization. Relative panel starts at omega=0.1.",
    )


def parameters(output, fv):
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.9))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.13, top=0.8, hspace=0.95, wspace=0.3)
    w = np.geomspace(1e-3, 10, 1600)
    styles = ["-", "--", "-.", ":"]
    panels = [
        (r"Power: $h=\omega^\alpha$", fv.HUES["vteal"], [(rf"$\alpha={a:g}$", power(w, a)) for a in (0.25, 0.5, 0.75)]),
        (
            r"Rational: $h=(1+\lambda)\omega/(1+\lambda\omega)$",
            fv.HUES["vorange"],
            [(rf"$\lambda={label}$", rational(w, a)) for a, label in [(1 / 3, "1/3"), (1, "1"), (3, "3")]],
        ),
        (
            r"VESPO: $h=\omega^c e^{d(1-\omega)}$",
            fv.HUES["vviolet"],
            [(rf"$(c,d)=({c},{d})$", vespo(w, c, d)) for c, d in [(1, 1), (2, 1), (2, 3), (3, 2)]],
        ),
        (
            r"Geometric-prefix: $h=\omega^{1/n}$",
            fv.HUES["vblue"],
            [(rf"$n={n}$", power(w, 1 / n)) for n in (2, 8, 16, 64)],
        ),
    ]
    for i, (ax, (title, color, curves)) in enumerate(zip(axes.flat, panels, strict=True)):
        for j, (label, h) in enumerate(curves):
            ax.plot(w, h, color=color, linestyle=styles[j], label=label)
        ax.plot(w, np.ones_like(w), color=fv.NEUTRALS["vink"], linestyle="--", label="No correction")
        ax.plot(w, w, color=fv.NEUTRALS["baseline"], linestyle=":", label="Exact IS")
        decorate(ax, f"({chr(97 + i)}) {title}", logx=True)
        if i < 2:
            ax.set_xlabel("")
        ax.set_ylabel(r"Raw weight $h(\omega)$")
        ax.set_ylim(0, 10.5)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.23), ncol=2, frameon=False, handlelength=2.8)
    export(
        fig,
        output,
        "weight-kernel-parameters",
        fv,
        "Analytic parameter scans. VESPO (1,1) is a reference; the actual sweep also includes (3,2).",
    )


def matched(output, fv):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.24, top=0.74, wspace=0.13)
    w = np.geomspace(1e-6, 1e3, 1800)
    for i, (ax, alpha, strength) in enumerate(zip(axes, [0.25, 0.5, 0.75], [3, 1, 1 / 3], strict=True)):
        ax.plot(w, power(w, alpha), color=fv.HUES["vteal"], label="Power")
        ax.plot(w, rational(w, strength), color=fv.HUES["vorange"], label="Rational")
        ax.plot(w, np.ones_like(w), color=fv.NEUTRALS["vink"], linestyle="--", label="No correction")
        ax.plot(w, w, color=fv.NEUTRALS["baseline"], linestyle=":", label="Exact IS")
        label = "1/3" if i == 2 else str(strength)
        decorate(ax, rf"({chr(97 + i)}) $\alpha={alpha},\ \lambda={label}$", logx=True, logy=True)
        ax.set_xticks([1e-6, 1e-3, 1, 1e3])
        ax.set_yticks([1e-6, 1e-3, 1, 1e3])
        ax.label_outer()
    axes[0].set_ylabel(r"Raw weight $h(\omega)$")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False
    )
    export(
        fig,
        output,
        "weight-kernel-matched-strength",
        fv,
        "Same value and slope at omega=1: alpha=1/(1+lambda). Tail behavior remains different.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--skill",
        type=Path,
        default=Path(
            os.environ.get("FIGURE_VIZ_SKILL", Path(__file__).resolve().parents[6] / ".agents/skills/figure-viz")
        ),
    )
    args = parser.parse_args()
    fv = figure_style(args.skill)
    args.output.mkdir(parents=True, exist_ok=True)
    comparison(args.output, fv)
    parameters(args.output, fv)
    matched(args.output, fv)
    with (args.output / "kernel-values.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["omega", "power25", "power50", "power75", "rationalthird", "rational1", "rational3"])
        for w in np.geomspace(1e-6, 1e3, 1801):
            writer.writerow([w, *(power(w, a) for a in [0.25, 0.5, 0.75]), *(rational(w, a) for a in [1 / 3, 1, 3])])


if __name__ == "__main__":
    main()
