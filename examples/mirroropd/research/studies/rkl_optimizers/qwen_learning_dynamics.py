# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired loss attribution, prefix survival and CPU logit interventions on saved Qwen evidence."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..reuse_budget.loss_report_paths import OWNER as REPORT

ROOT = Path(__file__).resolve().parents[5]
OWNER = ROOT / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"
OLD = ROOT / "runs/qwen-forward-kl-full-160u-20261203"
EARLY = ROOT / "runs/qwen-early-alignment-20261203"
AUDIT = ROOT / "runs/qwen-early-token-audit-20261203/retry1"
OUT = OWNER / "data/prefix-alignment/learning-dynamics"
FIG = OWNER / "figures/prefix-alignment"
SOURCES = set()
CONSUMED = {}


def frame(path):
    SOURCES.add(path)
    return pd.read_parquet(path)


def save(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"{name}.csv", index=False)
    return d


def prefixes():
    files = [("RKL", p) for p in sorted((EARLY / "task-0").glob("*.parquet"))]
    files += [("FKL", p) for p in sorted((OLD / "early-alignment/task-0").glob("*.parquet"))]
    records = []
    for method, path in files:
        for r in frame(path).itertuples():
            agree = np.asarray(r.top1_agree, dtype=bool)
            kl = np.asarray(r.rkl)
            for name, n in [
                ("first10", 10),
                ("first100", 100),
                ("first5percent", int(np.count_nonzero((2 * np.arange(r.full_length) + 1) * 20 < 2 * r.full_length))),
            ]:
                if n == 0 or n > len(agree):
                    continue
                a = agree[:n]
                mismatch = np.flatnonzero(~a)
                prefix = int(mismatch[0]) if len(mismatch) else n
                records.append(
                    dict(
                        method=method,
                        update=r.update,
                        id=r.id,
                        bank=r.bank,
                        dataset=r.dataset,
                        window=name,
                        n=n,
                        rkl=kl[:n].mean(),
                        agreement=a.mean(),
                        continuous_prefix=prefix,
                        full_window_agreement=prefix == n,
                        mean_entropy=np.mean(r.student_entropy[:n]),
                        action_nll=-np.mean(r.student_action_lp[:n]),
                    )
                )
    d = save(records, "prefix-question")
    rows = []
    for key, g in d.groupby(["method", "update", "bank", "window"]):
        rows.append(
            dict(zip(["method", "update", "bank", "window"], key, strict=True))
            | dict(
                questions=len(g),
                rkl=g.rkl.mean(),
                agreement=g.agreement.mean(),
                continuous_prefix_mean=g.continuous_prefix.mean(),
                continuous_prefix_median=g.continuous_prefix.median(),
                full_window_agreement=g.full_window_agreement.mean(),
                entropy=g.mean_entropy.mean(),
                action_nll=g.action_nll.mean(),
            )
        )
    return save(rows, "prefix-summary")


def token_attribution():
    from transformers import AutoTokenizer

    plan = json.loads((EARLY / "plan.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(plan["initial"], local_files_only=True)
    initial = frame(AUDIT / "task-0/u000.parquet")
    initial = initial[initial.full_length >= 100].set_index(["id", "position"])
    # Freeze group membership at initial; never select a new group at each checkpoint.
    same = initial.student_top_id == initial.teacher_top_id
    initial["initial_group"] = np.select(
        [
            (initial.rkl > 1) & (initial.reverse_gradient_l1 < 0.01),
            initial.rkl < 0.01,
            ~same & (initial.student_top_prob >= 0.99),
            same,
        ],
        ["highKL_weakR", "already_aligned", "confident_wrong", "same_top1"],
        default="other_disagreement",
    )
    ids = initial.teacher_top_id.unique()

    def lexical(i):
        t = tokenizer.decode([int(i)]).strip()
        if not t:
            return "whitespace"
        if any(c.isdigit() for c in t):
            return "contains_digit"
        if t.isalpha():
            return "word"
        return "punctuation_or_mixed"

    mapping = {i: lexical(i) for i in ids}
    initial["lexical"] = initial.teacher_top_id.map(mapping)
    files = [("Initial", 0, AUDIT / "task-0/u000.parquet")]
    files += [("RKL", u, AUDIT / f"task-0/u{u:03d}.parquet") for u in [80, 160]]
    files += [("FKL", u, OLD / f"token-audit/task-0/u{u:03d}.parquet") for u in [80, 160]]
    rows, concentration = [], []
    for method, update, path in files:
        d = frame(path)
        d = d[d.full_length >= 100].set_index(["id", "position"])
        assert set(d.index) == set(initial.index)
        d = d.join(initial[["rkl", "initial_group", "lexical"]], rsuffix="_initial")
        middle_path = path.with_name("u080.parquet")
        if update == 160:
            middle = frame(middle_path).set_index(["id", "position"])
            d["rkl_mid"] = middle.rkl
        else:
            d["rkl_mid"] = d.rkl_initial
        d["position_bin"] = pd.cut(
            d.index.get_level_values("position"), [0, 10, 30, 100], labels=["1-10", "11-30", "31-100"]
        )
        for bank, bankdata in d.groupby("bank"):
            total = bankdata.rkl.sum()
            values = bankdata.rkl.sort_values(ascending=False)
            concentration.append(
                dict(
                    method=method,
                    update=update,
                    bank=bank,
                    tokens=len(values),
                    rkl_sum=total,
                    top1percent_share=values.iloc[: int(np.ceil(0.01 * len(values)))].sum() / total,
                    top10percent_share=values.iloc[: int(np.ceil(0.1 * len(values)))].sum() / total,
                )
            )
            for grouping in ["initial_group", "lexical", "position_bin"]:
                for group, part in bankdata.groupby(grouping, observed=True):
                    rows.append(
                        dict(
                            method=method,
                            update=update,
                            bank=bank,
                            grouping=grouping,
                            group=str(group),
                            tokens=len(part),
                            token_fraction=len(part) / len(bankdata),
                            rkl=part.rkl.mean(),
                            initial_rkl=part.rkl_initial.mean(),
                            loss_share=part.rkl.sum() / total,
                            delta_rkl_sum=(part.rkl - part.rkl_initial).sum(),
                            delta_phase_rkl_sum=(part.rkl - part.rkl_mid).sum(),
                            reverse_gradient_l1_sum=part.reverse_gradient_l1.sum(),
                            forward_gradient_l1_sum=part.forward_gradient_l1.sum(),
                            reverse_gradient_l1_share=part.reverse_gradient_l1.sum()
                            / bankdata.reverse_gradient_l1.sum(),
                            forward_gradient_l1_share=part.forward_gradient_l1.sum()
                            / bankdata.forward_gradient_l1.sum(),
                            reverse_gradient_l2_squared_share=(part.reverse_gradient_l2**2).sum()
                            / (bankdata.reverse_gradient_l2**2).sum(),
                            phase_improvement_sum=(part.rkl_mid - part.rkl).clip(lower=0).sum(),
                            phase_regression_sum=(part.rkl - part.rkl_mid).clip(lower=0).sum(),
                            reverse_gradient_median=part.reverse_gradient_l1.median(),
                            forward_gradient_median=part.forward_gradient_l1.median(),
                            top1_agreement=(part.student_top_id == part.teacher_top_id).mean(),
                        )
                    )
    save(concentration, "loss-concentration")
    return save(rows, "token-attribution")


def outer_panels():
    roots = [(f"control/{p.name}", p, 16) for p in (ROOT / "runs/qwen-kl-outer-heldout-20261204").glob("qwen4bi-*")]
    roots += [("longrun/RKL", ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204/qwen4bi-rkl-full-b256-r16", 16)]
    rows = []
    for label, root, reuse in roots:
        for path in sorted((root / "evaluation-256-64/events").glob("outer-*/rkl.parquet")):
            d = frame(path)
            outer = int(path.parent.name.split("-")[1])
            for bank, g in d.groupby("bank"):
                for metric in ["rkl", "fkl"]:
                    sums = np.stack(g[f"{metric}_position_sum"])
                    counts = np.stack(g.rkl_position_count)
                    question_total = (g[f"{metric}_sum"] / g.tokens).mean()
                    for decile in range(10):
                        # Contributions sum to question-mean KL; not pooled token weighting.
                        contribution = (sums[:, decile] / g.tokens.to_numpy()).mean()
                        rows.append(
                            dict(
                                run=label,
                                outer=outer,
                                update=outer * reuse,
                                bank=bank,
                                metric=metric,
                                decile=decile + 1,
                                mean=(sums[:, decile] / counts[:, decile]).mean(),
                                contribution=contribution,
                                total=question_total,
                                share=contribution / question_total,
                                questions=len(g),
                            )
                        )
    return save(rows, "outer-deciles")


def forensic():
    all_rows = pd.concat([frame(p) for p in sorted((OLD / "forensics").glob("*-u*.parquet"))])
    rows, attributions = [], []
    initial = all_rows[all_rows.method == "Initial"].set_index(["id", "position"])
    initial["group"] = np.select(
        [
            (initial.rkl > 1) & (initial.reverse_gradient_l1 < 0.01),
            initial.rkl < 0.01,
            (initial.student_top != initial.teacher_top) & (initial.student_max >= 0.99),
            initial.student_top == initial.teacher_top,
        ],
        ["highKL_weakR", "already_aligned", "confident_wrong", "same_top1"],
        default="other_disagreement",
    )
    for key, g in all_rows.groupby(["method", "update", "bank"]):
        paired = g.set_index(["id", "position"]).join(initial[["group", "fkl"]], rsuffix="_initial")
        for name, part in paired.groupby("group"):
            attributions.append(
                dict(zip(["method", "update", "bank"], key, strict=True))
                | dict(
                    group=name,
                    tokens=len(part),
                    rkl_mean=part.rkl.mean(),
                    fkl_mean=part.fkl.mean(),
                    rkl_share=part.rkl.sum() / paired.rkl.sum(),
                    fkl_share=part.fkl.sum() / paired.fkl.sum(),
                    delta_fkl_sum=(part.fkl - part.fkl_initial).sum(),
                )
            )
        for limit in [10, 100]:
            p = g[g.position <= limit]
            rows.append(
                dict(zip(["method", "update", "bank"], key, strict=True))
                | dict(
                    window=limit,
                    questions=p.id.nunique(),
                    rkl=p.rkl.mean(),
                    fkl=p.fkl.mean(),
                    low_teacher_mass=p.low_teacher_mass.mean(),
                    low_teacher_rkl=p.low_teacher_rkl.mean(),
                    entropy=p.student_entropy.mean(),
                    tv=p.tv.mean(),
                    teacher_top_student_prob=p.teacher_top_student_prob.mean(),
                )
            )
    save(attributions, "independent-cpu-groups")
    return save(rows, "independent-cpu")


def interventions():
    """Independent logits are an isolation control, not a neural-network update replay."""
    import torch

    torch.set_num_threads(4)
    paths = [
        OLD / "forensics" / f"{label}-u{u:03d}.pt"
        for label, u in [("Initial", 0), ("Forward-Full", 32), ("Reverse-Full", 32)]
    ]
    records, selected = [], []
    for path in paths:
        SOURCES.add(path)
        fixtures = torch.load(path, map_location="cpu", weights_only=True)
        # Deterministic full set: 16 histories x positions 1/10/100, no severity selection.
        lp = torch.cat([r["student_lp"] for r in fixtures]).double()
        lq = torch.cat([r["teacher_lp"] for r in fixtures]).double().log_softmax(-1)
        for objective in ["RKL", "FKL"]:
            for radius in [0.05, 0.5]:
                z = lp.clone()
                for step in range(17):
                    p, q = z.softmax(-1), lq.exp()
                    logp = z.log_softmax(-1)
                    rkl = (p * (logp - lq)).sum(-1)
                    fkl = (q * (lq - logp)).sum(-1)
                    agree = p.argmax(-1) == q.argmax(-1)
                    for i in range(len(fixtures)):
                        for j, pos in enumerate(fixtures[i]["positions"].tolist()):
                            k = i * 3 + j
                            if step in [0, 1, 4, 16]:
                                records.append(
                                    dict(
                                        state=path.stem,
                                        objective=objective,
                                        radius=radius,
                                        step=step,
                                        id=fixtures[i]["id"],
                                        position=pos,
                                        rkl=rkl[k].item(),
                                        fkl=fkl[k].item(),
                                        top1_agreement=agree[k].item(),
                                    )
                                )
                    if step == 16:
                        break
                    grad = p * (logp - lq - rkl[:, None]) if objective == "RKL" else p - q
                    norm = grad.norm(dim=-1, keepdim=True)
                    # Equal per-context logit L2 movement, excluding numerical zero gradients.
                    z -= radius * grad / norm.clamp_min(1e-12)
        selected.append(dict(state=path.stem, contexts=len(lp), vocabulary=lp.shape[-1]))
    save(records, "logit-interventions")
    return selected


def vocabulary_attribution():
    import torch

    torch.set_num_threads(4)
    records = []
    for path in sorted((OLD / "forensics").glob("*-u*.pt")):
        SOURCES.add(path)
        fixtures = torch.load(path, map_location="cpu", weights_only=True)
        for row in fixtures:
            lp = row["student_lp"].double().log_softmax(-1)
            lq = row["teacher_lp"].double().log_softmax(-1)
            p, q = lp.exp(), lq.exp()
            cr, cf = p * (lp - lq), q * (lq - lp)
            for low, high in [(0, 1e-6), (1e-6, 1e-4), (1e-4, 0.01), (0.01, 1.00001)]:
                mask = (q >= low) & (q < high)
                for j, position in enumerate(row["positions"].tolist()):
                    records.append(
                        dict(
                            state=path.stem,
                            id=row["id"],
                            position=position,
                            teacher_prob_low=low,
                            teacher_prob_high=high,
                            rkl_contribution=cr[j][mask[j]].sum().item(),
                            fkl_contribution=cf[j][mask[j]].sum().item(),
                            student_mass=p[j][mask[j]].sum().item(),
                            teacher_mass=q[j][mask[j]].sum().item(),
                        )
                    )
    return save(records, "vocabulary-attribution")


def gradient_checks():
    import torch

    path = OLD / "forensics/Initial-u000.pt"
    SOURCES.add(path)
    fixture = torch.load(path, map_location="cpu", weights_only=True)[0]
    z = fixture["student_lp"].double().clone().requires_grad_(True)
    lq = fixture["teacher_lp"].double().log_softmax(-1)
    lp = z.log_softmax(-1)
    p, q = lp.exp(), lq.exp()
    r = (p * (lp - lq)).sum(-1)
    f = (q * (lq - lp)).sum(-1)
    gr = torch.autograd.grad(r.sum(), z, retain_graph=True)[0]
    gf = torch.autograd.grad(f.sum(), z)[0]
    errors = dict(
        reverse_max_error=(gr - p * (lp - lq - r[:, None])).abs().max().item(),
        forward_max_error=(gf - (p - q)).abs().max().item(),
    )
    assert max(errors.values()) < 1e-12
    (OUT / "gradient-check.json").write_text(json.dumps(errors, indent=2) + "\n")


def plots(prefix, tokens, deciles):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for i, bank in enumerate(["public_initial", "public_teacher"]):
        for j, window in enumerate(["first10", "first100", "first5percent"]):
            for method in ["RKL", "FKL"]:
                d = prefix[(prefix.bank == bank) & (prefix.window == window) & (prefix.method == method)]
                if method == "FKL":
                    d = pd.concat(
                        [prefix[(prefix.bank == bank) & (prefix.window == window) & (prefix["update"] == 0)], d]
                    )
                axes[i, j].plot(d["update"], d.continuous_prefix_mean, "o-", label=method)
            axes[i, j].set(
                title=f"{bank}: {window}", xlabel="Applied updates", ylabel="Mean teacher-forced matching prefix"
            )
            axes[i, j].legend()
            axes[i, j].grid(alpha=0.2)
    fig.savefig(FIG / "qwen-learning-prefix.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, bank in zip(axes, ["public_initial", "public_teacher"], strict=True):
        d = tokens[(tokens.bank == bank) & (tokens.grouping == "initial_group") & (tokens["update"] == 160)]
        pivot = d.pivot(index="group", columns="method", values="loss_share") * 100
        pivot.plot.bar(ax=ax)
        ax.set(title=bank, ylabel="Share of residual first100 RKL (%)", xlabel="Initial token group")
        ax.tick_params(axis="x", rotation=25)
    fig.savefig(FIG / "qwen-learning-residual.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for ax, bank in zip(axes, ["public_initial", "public_teacher"], strict=True):
        d = deciles[(deciles.run == "longrun/RKL") & (deciles.bank == bank) & (deciles.metric == "rkl")]
        for k in [1, 2, 5, 10]:
            g = d[d.decile == k]
            ax.plot(g.outer, g["mean"], label=f"Decile {k}")
        ax.set(title=bank, xlabel="Completed outer", ylabel="Question mean RKL in decile")
        ax.legend()
        ax.grid(alpha=0.2)
    fig.savefig(FIG / "qwen-learning-longrun.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for suffix, method in [
        ("fkl-outer-lr1e6", "FKL1e-6"),
        ("fkl-outer-lr3e7", "FKL3e-7"),
        ("rkl-outer-lr1e6", "RKL1e-6"),
    ]:
        for ax, metric in zip(axes, ["rkl", "fkl"], strict=True):
            d = deciles[
                (deciles.run == "control/qwen4bi-" + suffix)
                & (deciles.bank == "public_initial")
                & (deciles.metric == metric)
                & (deciles.decile == 1)
            ]
            ax.plot(d["update"], d.total, "o-", label=method)
            ax.set(xlabel="Applied updates", ylabel=f"Fixed-history {metric.upper()} (question mean)")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle("Batch64 controls: fixed initial histories, both KL directions")
    fig.savefig(FIG / "qwen-learning-objectives.png", dpi=160)
    plt.close(fig)


def paired_prefix_uncertainty():
    d = pd.read_csv(OUT / "prefix-question.csv")
    rows = []
    rng = np.random.default_rng(42)
    for bank in d.bank.unique():
        for window in ["first10", "first100", "first5percent"]:
            a = d[(d.bank == bank) & (d.window == window) & (d["update"] == 160)]
            r = a[a.method == "RKL"].set_index("id")
            f = a[a.method == "FKL"].set_index("id").loc[r.index]
            for metric in ["continuous_prefix", "agreement", "rkl"]:
                delta = (f[metric] - r[metric]).to_numpy()
                strata = [np.flatnonzero(r.dataset.to_numpy() == k) for k in r.dataset.unique()]
                samples = np.concatenate([rng.choice(k, (2000, len(k))) for k in strata], axis=1)
                lo, hi = np.quantile(delta[samples].mean(1), [0.025, 0.975])
                rows.append(
                    dict(
                        bank=bank,
                        window=window,
                        metric=metric,
                        questions=len(r),
                        fkl_minus_rkl=delta.mean(),
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
    return save(rows, "paired-prefix-ci")


def training_batches():
    roots = list((ROOT / "runs/qwen-kl-outer-heldout-20261204").glob("qwen4bi-*"))
    roots += [ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204/qwen4bi-rkl-full-b256-r16"]
    rows = []
    for root in roots:
        path = root / "metrics.jsonl"
        SOURCES.add(path)
        merged = {}
        payload = path.read_bytes()
        CONSUMED[path] = dict(sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
        for line in payload.decode().splitlines():
            try:
                z = json.loads(line)
            except ValueError:
                continue
            merged.setdefault(z["step"], {}).update(z.get("data", {}))
        for step, d in sorted(merged.items()):
            if not d.get("optim/actor/update_applied"):
                continue
            for metric, prefix in [("rkl", "full_kl"), ("fkl", "full_forward_kl")]:
                sums, counts = [], []
                for k in range(10):
                    key = f"distill/{prefix}_position/p{k * 10:02d}_{(k + 1) * 10:02d}"
                    sums.append(d.get(key + "/sum"))
                    counts.append(d.get(key + "/token_count"))
                if any(v is None for v in sums + counts):
                    continue
                total = sum(sums)
                for k in range(10):
                    rows.append(
                        dict(
                            run=root.name,
                            update=step,
                            outer=(step - 1) // 16 + 1,
                            inner_preupdate=(step - 1) % 16,
                            metric=metric,
                            decile=k + 1,
                            total_mean=total / sum(counts),
                            mean=sums[k] / counts[k],
                            loss_share=sums[k] / total,
                            token_count=counts[k],
                            student_entropy=d.get("distill/student_entropy"),
                            teacher_entropy=d.get("distill/teacher_entropy"),
                        )
                    )
    return save(rows, "training-batches")


def report(prefix, tokens, deciles):
    from .qwen_alignment_synthesis import render

    render()


def publish():
    import swanlab
    import yaml

    from .qwen_early_alignment import write

    root = ROOT / "runs/qwen-learning-dynamics-20261204"
    root.mkdir(exist_ok=True)
    config = yaml.safe_load((OLD / "qwen4bi-forward-kl-full/config.yaml").read_text())
    key = config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"].get("SWANLAB_API_KEY")
    if key:
        swanlab.login(api_key=key)
    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name="Qwen learning dynamics: loss and prefix",
        id="qwenlearningdynamics20261204",
        resume="allow",
        mode="online",
        on_online_error="raise",
        log_dir=str(root / "swanlog"),
        config=dict(
            scope="Saved evidence reanalysis and independent CPU logit interventions",
            real_model_training=False,
            report=str(REPORT / "training.md"),
        ),
    )
    write(root / "swanlab.json", dict(state="uploading", url=run.url))
    for i, stem in enumerate(["prefix", "residual", "longrun", "tradeoff"]):
        swanlab.log({f"dynamics/{stem}": swanlab.Image(str(FIG / f"qwen-learning-{stem}.png"))}, step=i)
    swanlab.finish()
    write(root / "swanlab.json", dict(state="complete", url=run.url))
    print("SwanLab", run.url, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-interventions", action="store_true")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = prefixes()
    print("prefixes complete", flush=True)
    tokens = token_attribution()
    print("attribution complete", flush=True)
    deciles = outer_panels()
    forensic()
    paired_prefix_uncertainty()
    training_batches()
    print("panels complete", flush=True)
    probes = [] if args.skip_interventions else interventions()
    vocabulary_attribution()
    gradient_checks()
    print("interventions complete", flush=True)
    plots(prefix, tokens, deciles)
    report(prefix, tokens, deciles)
    manifest = dict(
        sources=[
            dict(path=str(p), **CONSUMED.get(p, dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
            for p in sorted(SOURCES)
        ],
        interventions=probes,
        scope="CPU analysis of saved evidence; no live model or frozen source changed",
    )
    (OUT / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("complete", OUT, flush=True)
    if args.upload:
        publish()


if __name__ == "__main__":
    main()
