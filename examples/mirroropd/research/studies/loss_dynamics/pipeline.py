"""Run matched CPU loss-geometry probes on saved full-vocabulary distributions."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .objectives import SPECS, Objective, common_metrics, reference_rate

ROOT = Path(__file__).resolve().parents[5]
DOC = ROOT / "examples/mirroropd/docs/experiments/learning-signal"
OUT = DOC / "data/loss-dynamics"
FIG = DOC / "figures/loss-dynamics"
EVIDENCE = ROOT / "runs/qwen-forward-kl-full-160u-20261203/forensics"
RUN = ROOT / "runs/loss-dynamics-20261204"
INPUTS = set()


def save(rows, name):
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / f"{name}.csv", index=False)
    return frame


def check():
    torch.manual_seed(913)
    records = []
    for vocab in [7, 37]:
        teacher = torch.randn(3, vocab, dtype=torch.float64).log_softmax(-1)
        anchor = torch.randn_like(teacher).log_softmax(-1)
        for spec in SPECS:
            objective = Objective(spec, teacher, anchor)
            z = torch.randn_like(teacher).requires_grad_()
            loss, analytic = objective.evaluate(z)
            automatic = torch.autograd.grad(loss.sum(), z)[0]
            assert torch.allclose(objective.contributions(z).sum(-1), loss, atol=1e-11, rtol=1e-11)
            error = (automatic - analytic).abs().max().item()
            assert error < 2e-11, (spec.name, error)
            before = objective.evaluate(z.detach())[0]
            shifted = Objective(spec, teacher - 7, anchor + 5).evaluate(z.detach() + 13)[0]
            invariant = (before - shifted).abs().max().item()
            if spec.family != "logit_mse":
                assert invariant < 1e-10, (spec.name, invariant)
                assert analytic.sum(-1).abs().max() < 2e-11
            optimum = objective.evaluate(objective.fit_point())[1].abs().max().item()
            assert optimum < 2e-11, (spec.name, optimum)
            if spec.eta == 1 and spec.family == "rkl":
                assert torch.allclose(objective.target.exp(), teacher.exp())
            records.append(
                dict(
                    loss=spec.name,
                    vocab=vocab,
                    autograd_error=error,
                    shift_loss_error=invariant,
                    gradient_at_fit_point=optimum,
                )
            )
    # Check that vocabulary-mean centered MSE reconstructs exactly from log probabilities.
    z, teacher = torch.randn(2, 37, dtype=torch.float64), torch.randn(2, 37, dtype=torch.float64)
    spec = next(s for s in SPECS if s.family == "center_mse")
    direct = Objective(spec, teacher).evaluate(z)[0]
    normalized = Objective(spec, teacher.log_softmax(-1)).evaluate(z.log_softmax(-1))[0]
    assert torch.allclose(direct, normalized, atol=1e-12, rtol=0)
    # Equal first gradients do not imply equal targets or equal inner dynamics.
    anchor = torch.randn_like(teacher).log_softmax(-1)
    direct_r = Objective(next(s for s in SPECS if s.name == "RKL"), teacher).evaluate(anchor)[1]
    direct_f = Objective(next(s for s in SPECS if s.name == "FKL"), teacher).evaluate(anchor)[1]
    names = ["MDPO-R-k0-e0.1", "Target-F-k1-e0.1", "MDPO-R-k1-e0.1", "CurrentJ-k1-e0.1"]
    gradients = {
        name: Objective(next(s for s in SPECS if s.name == name), teacher, anchor).evaluate(anchor)[1] for name in names
    }
    assert torch.allclose(gradients[names[0]], direct_r, atol=1e-12, rtol=0)
    assert torch.allclose(gradients[names[1]], direct_f, atol=1e-12, rtol=0)
    assert torch.allclose(gradients[names[2]], gradients[names[3]], atol=1e-12, rtol=0)
    save(records, "checks")
    return records


def toy():
    rows = []
    margins = torch.linspace(0, 40, 81, dtype=torch.float64)
    z = torch.stack([margins, torch.zeros_like(margins)], -1)
    teacher = torch.tensor([0.001, 0.999], dtype=torch.float64).log().expand_as(z)
    for spec in SPECS:
        objective = Objective(spec, teacher, z)
        loss, gradient = objective.evaluate(z)
        eps = 1e-4
        direction = z.new_tensor([-1, 1]) / math.sqrt(2)
        gp = objective.evaluate(z + eps * direction)[1]
        gm = objective.evaluate(z - eps * direction)[1]
        curvature = ((gp - gm) * direction).sum(-1) / (2 * eps)
        for i, margin in enumerate(margins.tolist()):
            rows.append(
                dict(
                    loss=spec.name,
                    wrong_logit_margin=margin,
                    own_loss=loss[i].item(),
                    gradient_l2=gradient[i].norm().item(),
                    calibrated_step_l2=reference_rate(spec, 2) * gradient[i].norm().item(),
                    curvature_toward_teacher=curvature[i].item(),
                )
            )
    save(rows, "binary-saturation")
    # A different experiment: keeping vs refreshing the anchor at a reuse boundary.
    rows = []
    for name in ["MDPO-R-k0-e0.1", "MDPO-R-k1-e0.1", "Target-F-k1-e0.1"]:
        spec = next(s for s in SPECS if s.name == name)
        for refresh in [0, 16]:
            z = torch.tensor([[2.0, 0.0]], dtype=torch.float64)
            teacher = torch.tensor([[0.001, 0.999]], dtype=torch.float64).log()
            objective = Objective(spec, teacher, z)
            rate = reference_rate(spec, 2)
            for step in range(129):
                # Read the old target at each boundary before constructing the next block.
                loss, gradient = objective.evaluate(z)
                metrics = common_metrics(z, teacher)
                rows.append(
                    dict(
                        loss=name,
                        refresh_every=refresh,
                        step=step,
                        own_loss=loss.item(),
                        rkl=metrics["rkl"].item(),
                        fkl=metrics["fkl"].item(),
                        tv=metrics["tv"].item(),
                    )
                )
                if step == 128:
                    break
                if step and refresh and step % refresh == 0:
                    objective = Objective(spec, teacher, z)
                    _, gradient = objective.evaluate(z)
                z -= rate * gradient
    save(rows, "anchor-refresh")


def fixtures(label, per_bank):
    path = EVIDENCE / f"{label}.pt"
    INPUTS.add(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    selected = []
    for bank in ["public_initial", "public_teacher"]:
        selected.extend(sorted([r for r in data if r["id"].startswith(bank + ":")], key=lambda r: r["id"])[:per_bank])
    z = torch.cat([r["student_lp"] for r in selected]).double().log_softmax(-1)
    teacher = torch.cat([r["teacher_lp"] for r in selected]).double().log_softmax(-1)
    metadata = [(r["id"], p) for r in selected for p in r["positions"].tolist()]
    return z, teacher, metadata


def groups(z, teacher):
    p, q = z.softmax(-1), teacher.softmax(-1)
    metrics = common_metrics(z, teacher)
    same = p.argmax(-1) == q.argmax(-1)
    names = np.select(
        [
            ((metrics["rkl"] > 1) & (metrics["reverse_l1"] < 0.01)).numpy(),
            (metrics["rkl"] < 0.01).numpy(),
            ((~same) & (p.max(-1).values >= 0.99)).numpy(),
            same.numpy(),
        ],
        ["highR_weakR", "aligned", "confident_disagreement", "same_top1"],
        default="other_disagreement",
    )
    return names


def real(per_bank=4, steps=16):
    records, initial, tails = [], [], []
    base, base_teacher, base_meta = fixtures("Initial-u000", per_bank)
    fixed_groups = groups(base, base_teacher)
    for state in ["Initial-u000", "Forward-Full-u064", "Reverse-Full-u064"]:
        start, teacher, metadata = fixtures(state, per_bank)
        assert metadata == base_meta
        assert torch.allclose(teacher, base_teacher, atol=1e-6, rtol=0)
        for spec in SPECS:
            objective = Objective(spec, teacher, start)
            _, g0 = objective.evaluate(start)
            contributions = objective.contributions(start)
            prob = teacher.exp()
            for i, (ident, position) in enumerate(metadata):
                initial.append(
                    dict(
                        state=state,
                        loss=spec.name,
                        id=ident,
                        position=position,
                        bank=ident.split(":")[0],
                        initial_group=fixed_groups[i],
                        l1=g0[i].abs().sum().item(),
                        l2=g0[i].norm().item(),
                    )
                )
                for low, high in [(0, 1e-6), (1e-6, 1e-4), (1e-4, 0.01), (0.01, 1.0001)]:
                    mask = (prob[i] >= low) & (prob[i] < high)
                    tails.append(
                        dict(
                            state=state,
                            loss=spec.name,
                            id=ident,
                            position=position,
                            bank=ident.split(":")[0],
                            low=low,
                            high=high,
                            candidate_fraction=mask.double().mean().item(),
                            teacher_mass=prob[i][mask].sum().item(),
                            own_loss_signed=contributions[i][mask].sum().item(),
                            own_loss_positive=contributions[i][mask].clamp_min(0).sum().item(),
                            own_loss_negative=contributions[i][mask].clamp_max(0).sum().item(),
                            gradient_l1=g0[i][mask].abs().sum().item(),
                            gradient_l1_share=(g0[i][mask].abs().sum() / g0[i].abs().sum().clamp_min(1e-30)).item(),
                        )
                    )
            rate = reference_rate(spec, start.shape[-1])
            for regime in ["reference_lr", "unit_logit_step"]:
                z = start.clone()
                for step in range(steps + 1):
                    loss, gradient = objective.evaluate(z)
                    if step in [0, 1, 4, 8, steps]:
                        metrics = common_metrics(z, teacher)
                        for i, (ident, position) in enumerate(metadata):
                            records.append(
                                dict(
                                    state=state,
                                    loss=spec.name,
                                    regime=regime,
                                    step=step,
                                    id=ident,
                                    bank=ident.split(":")[0],
                                    position=position,
                                    initial_group=fixed_groups[i],
                                    reference_lr=rate,
                                    own_loss=loss[i].item(),
                                    gradient_l2=gradient[i].norm().item(),
                                    **{k: v[i].item() for k, v in metrics.items()},
                                )
                            )
                    if step == steps:
                        break
                    if regime == "reference_lr":
                        delta = rate * gradient
                    else:
                        delta = 0.05 * gradient / gradient.norm(dim=-1, keepdim=True).clamp_min(1e-14)
                    if not torch.isfinite(delta).all():
                        raise RuntimeError(f"Nonfinite {state} {spec.name} {regime}")
                    z -= delta
                print(state, spec.name, regime, flush=True)
    save(records, "real-trajectories")
    save(initial, "initial-gradients")
    save(tails, "candidate-gradient-attribution")


def transfers():
    rows, floors = [], []
    for state in ["Initial-u000", "Forward-Full-u064", "Reverse-Full-u064"]:
        z, teacher, metadata = fixtures(state, 4)
        references = {
            name: Objective(next(s for s in SPECS if s.name == name), teacher).evaluate(z)[1] for name in ["RKL", "FKL"]
        }
        for spec in SPECS:
            objective = Objective(spec, teacher, z)
            _, gradient = objective.evaluate(z)
            rate = reference_rate(spec, z.shape[-1])
            if spec.eta < 1 and spec.family != "current_j":
                fit = objective.fit_point()
                floor_metrics = common_metrics(fit, teacher)
                excess = objective.evaluate(fit)[0]
                assert excess.abs().max() < 1e-11
                for i, (ident, position) in enumerate(metadata):
                    floors.append(
                        dict(
                            state=state,
                            loss=spec.name,
                            id=ident,
                            position=position,
                            raw_offset=(-objective.logz[i] / spec.eta).item(),
                            excess_at_target=excess[i].item(),
                            **{k: v[i].item() for k, v in floor_metrics.items()},
                        )
                    )
            for i, (ident, position) in enumerate(metadata):
                row = dict(state=state, loss=spec.name, id=ident, position=position, bank=ident.split(":")[0])
                for name, ref in references.items():
                    dot = (gradient[i] * ref[i]).sum().item()
                    denominator = gradient[i].norm().item() * ref[i].norm().item()
                    row[name.lower() + "_dot"] = dot
                    row[name.lower() + "_cosine"] = dot / denominator if denominator > 1e-25 else float("nan")
                    row[name.lower() + "_slope_reference_lr"] = -rate * dot
                rows.append(row)
    save(rows, "directional-transfer")
    save(floors, "target-floors")


def sensitivity():
    z0, teacher, metadata = fixtures("Initial-u000", 4)
    spec = next(s for s in SPECS if s.name == "FKL-T4")
    objective = Objective(spec, teacher)
    rate = reference_rate(spec, z0.shape[-1])
    rows = []
    for factor in [1, 0.1, 0.01, 0.001]:
        z = z0.clone()
        for step in range(17):
            loss, gradient = objective.evaluate(z)
            metrics = common_metrics(z, teacher)
            for i, (ident, position) in enumerate(metadata):
                rows.append(
                    dict(
                        factor=factor,
                        step=step,
                        id=ident,
                        position=position,
                        own_loss=loss[i].item(),
                        proposed_step_l2=(factor * rate * gradient[i]).norm().item(),
                        **{k: v[i].item() for k, v in metrics.items()},
                    )
                )
            if step < 16:
                z -= factor * rate * gradient
    save(rows, "temperature-step-sensitivity")


def shared_control():
    rows = []
    for rho in [0, 0.9, 1]:
        features = torch.tensor([[1.0, 0.0], [rho, math.sqrt(1 - rho * rho)]], dtype=torch.float64)
        teacher = torch.tensor([[0.99, 0.01], [0.01, 0.99]], dtype=torch.float64).log()
        for name in ["RKL", "FKL", "CenteredMSE", "TeacherCenteredMSE"]:
            spec = next(s for s in SPECS if s.name == name)
            objective = Objective(spec, teacher)
            theta = torch.zeros(2, dtype=torch.float64)
            for step in range(129):
                margin = features @ theta
                z = torch.stack([margin / 2, -margin / 2], -1)
                loss, gradient = objective.evaluate(z)
                per_position = features * ((gradient[:, 0] - gradient[:, 1]) / 2)[:, None]
                total = per_position.mean(0)
                if step in [0, 1, 4, 16, 64, 128]:
                    metrics = common_metrics(z, teacher)
                    rows.append(
                        dict(
                            loss=name,
                            feature_cosine=rho,
                            step=step,
                            own_loss=loss.mean().item(),
                            rkl=metrics["rkl"].mean().item(),
                            tv=metrics["tv"].mean().item(),
                            local_logit_gradient_mean=gradient.norm(dim=-1).mean().item(),
                            parameter_gradient_norm=total.norm().item(),
                            cancellation_ratio=(
                                total.norm() / per_position.norm(dim=-1).mean().clamp_min(1e-30)
                            ).item(),
                        )
                    )
                if step == 0:
                    test_theta = theta.clone().requires_grad_()
                    test_margin = features @ test_theta
                    test_z = torch.stack([test_margin / 2, -test_margin / 2], -1)
                    automatic = torch.autograd.grad(objective.evaluate(test_z)[0].mean(), test_theta)[0]
                    assert torch.allclose(total, automatic, atol=1e-12, rtol=0)
                theta -= reference_rate(spec, 2) * total
    save(rows, "shared-parameter-control")


def plots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = {
        "RKL": "#2673a6",
        "FKL": "#d2643b",
        "JS": "#8a65a3",
        "Alpha0.5": "#bd9b32",
        "ProbMSE": "#838383",
        "CenteredMSE": "#3b8e7b",
        "TeacherCenteredMSE": "#ab5580",
    }
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def finish(fig, name):
        for ext in ["png", "svg"]:
            fig.savefig(FIG / f"{name}.{ext}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    d = pd.read_csv(OUT / "binary-saturation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for name, color in palette.items():
        g = d[d.loss == name]
        for ax, metric in zip(axes, ["own_loss", "calibrated_step_l2", "curvature_toward_teacher"], strict=True):
            ax.plot(g.wrong_logit_margin, g[metric], label=name, c=color)
    axes[0].set(ylabel="Native per-position loss")
    axes[1].set(yscale="log", ylabel="L2 step at fixed reference-calibrated LR", ylim=(1e-16, 1e2))
    axes[2].set_yscale("symlog", linthresh=1e-5)
    axes[2].set_ylabel("Directional curvature toward teacher")
    for ax in axes:
        ax.set_xlabel("Student wrong-token logit margin")
        ax.grid(alpha=0.15)
    axes[0].legend(fontsize=8, frameon=False)
    finish(fig, "binary-saturation")
    d = pd.read_csv(OUT / "real-trajectories.csv")
    names = ["RKL", "FKL", "JS", "ProbMSE", "CenteredMSE", "TeacherCenteredMSE", "MDPO-R-k1-e0.1", "Target-F-k1-e0.1"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for row, regime in enumerate(["reference_lr", "unit_logit_step"]):
        for col, metric in enumerate(["rkl", "fkl", "tv"]):
            ax = axes[row, col]
            for name in names:
                g = d[(d.state == "Initial-u000") & (d.regime == regime) & (d.loss == name)]
                g = g.groupby("step")[metric].mean()
                ax.plot(
                    g.index, g, label=name, c=palette.get(name), ls="--" if name.startswith(("MDPO", "Target")) else "-"
                )
            ax.set(title=regime, ylabel=f"Mean {metric.upper()} (24 contexts)", xlabel="Independent logit updates")
            ax.grid(alpha=0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    finish(fig, "real-dynamics")
    d = pd.read_csv(OUT / "candidate-gradient-attribution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    allnames = [s.name for s in SPECS]
    for ax, bank in zip(axes, ["public_initial", "public_teacher"], strict=True):
        g = d[(d.state == "Initial-u000") & (d.bank == bank)]
        # Sum absolute gradients, rather than averaging per-context percentages.
        p = g.groupby(["loss", "low"]).gradient_l1.sum().unstack(fill_value=0).reindex(allnames)
        p = p.div(p.sum(axis=1), axis=0) * 100
        p.plot.bar(stacked=True, ax=ax, color=["#755a9e", "#c58baa", "#e7b04e", "#4a91a5"])
        ax.set(title=bank.removeprefix("public_"), ylabel="Share of local logit-gradient L1 (%)", xlabel="Loss")
        ax.tick_params(axis="x", labelsize=8, rotation=65)
        ax.get_legend().remove()
    handles, _ = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        ["q < 1e-6", "1e-6 <= q < 1e-4", "1e-4 <= q < .01", "q >= .01"],
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    finish(fig, "candidate-gradients")
    d = pd.read_csv(OUT / "anchor-refresh.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for name in d.loss.unique():
        for refresh, ls in [(0, "--"), (16, "-")]:
            g = d[(d.loss == name) & (d.refresh_every == refresh)]
            for ax, metric in zip(axes, ["rkl", "tv"], strict=True):
                ax.plot(g.step, g[metric], ls=ls, label=f"{name}: " + ("frozen" if not refresh else "refresh16"))
    for ax, metric in zip(axes, ["RKL to original teacher", "TV to original teacher"], strict=True):
        ax.set(xlabel="Logit updates (fixed history)", ylabel=metric)
        ax.grid(alpha=0.15)
    axes[0].legend(fontsize=7, frameon=False)
    finish(fig, "anchor-refresh")
    transfer = pd.read_csv(OUT / "directional-transfer.csv")
    transfer = (
        transfer[transfer.state == "Initial-u000"]
        .groupby("loss")[["rkl_cosine", "fkl_cosine"]]
        .mean()
        .reindex(allnames)
    )
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    transfer.plot.barh(ax=ax, color=["#2673a6", "#d2643b"])
    ax.set(xlim=(-1, 1), xlabel="Mean per-context local gradient cosine (24 contexts)", ylabel="Loss")
    ax.legend(["With RKL gradient", "With FKL gradient"], frameon=False)
    ax.axvline(0, c="#555555", lw=0.7)
    finish(fig, "directional-transfer")
    rates = pd.read_csv(OUT / "temperature-step-sensitivity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for factor, g in rates.groupby("factor"):
        g = g.groupby("step")[["own_loss", "rkl", "tv"]].mean()
        for ax, metric in zip(axes, ["own_loss", "rkl", "tv"], strict=True):
            ax.plot(g.index, g[metric], label=f"reference LR x {factor:g}")
            ax.set(xlabel="Independent logit updates", ylabel=metric)
            ax.grid(alpha=0.15)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8, frameon=False)
    finish(fig, "temperature-step-sensitivity")
    coupled = pd.read_csv(OUT / "shared-parameter-control.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for name, color in [("RKL", "#2673a6"), ("FKL", "#d2643b")]:
        for rho, ls in [(0, "-"), (0.9, "--"), (1, ":")]:
            part = coupled[(coupled.loss == name) & (coupled.feature_cosine == rho)]
            axes[0].plot(part.step, part.rkl, c=color, ls=ls, label=f"{name}: feature cosine {rho:g}")
            axes[1].plot(part.step, part.cancellation_ratio, c=color, ls=ls)
    axes[0].set(xlabel="Shared-parameter updates", ylabel="Mean RKL to original teachers")
    axes[1].set(
        xlabel="Shared-parameter updates",
        ylabel="Norm(mean parameter gradients) / mean(norms)",
        ylim=(-0.02, 1.02),
    )
    axes[0].legend(fontsize=8, frameon=False)
    finish(fig, "shared-parameter-control")
    summary = d.groupby(["loss", "refresh_every"]).last().reset_index()
    save(summary, "anchor-endpoints")


def summaries():
    d = pd.read_csv(OUT / "real-trajectories.csv")
    summary = d.groupby(["state", "loss", "regime", "step", "bank"], as_index=False)[
        ["own_loss", "rkl", "fkl", "tv", "gradient_l2"]
    ].mean()
    save(summary, "real-summary")
    grads = pd.read_csv(OUT / "initial-gradients.csv")
    groups = grads.groupby(["state", "loss", "bank", "initial_group"], as_index=False).agg(
        positions=("id", "size"), l1=("l1", "sum"), l2_squared=("l2", lambda x: (x * x).sum())
    )
    groups["l1_share"] = groups.l1 / groups.groupby(["state", "loss", "bank"]).l1.transform("sum")
    save(groups, "group-gradient-summary")
    endpoint = (
        d[(d.state == "Initial-u000") & (d.step == 16)]
        .groupby(["loss", "regime"])[["own_loss", "rkl", "fkl", "tv"]]
        .mean()
    )
    ref = endpoint.xs("reference_lr", level="regime").reindex([s.name for s in SPECS])
    unit = endpoint.xs("unit_logit_step", level="regime").reindex(ref.index)
    result = ref[["rkl", "fkl", "tv"]].copy()
    result["TV_equal_L2"] = unit.tv
    result = result.reset_index()
    result.columns = ["Loss", "RKL（参考率）", "FKL（参考率）", "TV（参考率）", "TV（等幅logit步）"]
    from ..rkl_optimizers.loss_report_paths import refresh_rq_reports, report_input

    page = report_input("geometry.md")
    if page.exists():
        start, end = "<!-- loss-dynamics:endpoints -->", "<!-- /loss-dynamics:endpoints -->"
        text = page.read_text()
        if start in text:
            before, tail = text.split(start, 1)
            _, after = tail.split(end, 1)
            table = result.to_markdown(index=False, floatfmt=".4f")
            page.write_text(before + start + "\n\n" + table + "\n\n" + end + after)
            refresh_rq_reports()


def publish():
    import swanlab
    import yaml

    config = yaml.safe_load((EVIDENCE.parent / "qwen4bi-forward-kl-full/config.yaml").read_text())
    key = config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"].get("SWANLAB_API_KEY")
    if key:
        swanlab.login(api_key=key)
    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name="Unified loss geometry: saved-state CPU probes",
        id="lossgeometry20261204",
        resume="allow",
        mode="online",
        on_online_error="raise",
        log_dir=str(RUN / "swanlog"),
        config={"actual_model_training": False, "losses": len(SPECS)},
    )
    for i, name in enumerate(
        [
            "binary-saturation",
            "real-dynamics",
            "candidate-gradients",
            "anchor-refresh",
            "directional-transfer",
            "temperature-step-sensitivity",
            "shared-parameter-control",
        ]
    ):
        swanlab.log({f"geometry/{name}": swanlab.Image(str(FIG / f"{name}.png"))}, step=i)
    url = run.url
    swanlab.finish()
    (RUN / "swanlab.json").write_text(json.dumps({"state": "complete", "url": url}, indent=2) + "\n")
    print("SwanLab", url, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    for path in [OUT, FIG, RUN]:
        path.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if not args.render_only:
        checks = check()
        toy()
        real()
        inputs = INPUTS | {
            Path(__file__),
            Path(__file__).with_name("objectives.py"),
            ROOT / "verl/trainer/distillation/targets.py",
        }
        manifest = dict(
            inputs=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(inputs)],
            losses=[vars(s) for s in SPECS],
            vocabulary=151936,
            questions_per_bank=4,
            positions=[1, 10, 100],
            states=["Initial-u000", "Forward-Full-u064", "Reverse-Full-u064"],
            regimes=["reference_lr", "unit_logit_step"],
            steps=16,
            scope="Independent CPU logits; no shared neural parameters or new heldout scoring",
            maximum_gradient_error=max(r["autograd_error"] for r in checks),
        )
        (OUT / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shared_control()
    transfers()
    sensitivity()
    plots()
    summaries()
    if args.upload:
        publish()


if __name__ == "__main__":
    main()
