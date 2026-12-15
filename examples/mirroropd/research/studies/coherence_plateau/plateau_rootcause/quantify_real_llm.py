# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only FP64 CPU audit of paired frozen Qwen full-vocabulary states."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LOSSES = ("RKL", "FKL", "TV", "Linear_Bhatt", "RProx_Bhatt", "TOP_D")


def gradients(lp, lq):
    p, q = lp.exp(), lq.exp()
    ratio = lp - lq
    rkl = (p * ratio).sum(-1)
    affinity = ((lp + lq) / 2).exp()
    c = affinity.sum(-1)
    b = (-4 * c.log()).clamp_min(0)
    sign = (p - q).sign()
    anchor = torch.logaddexp(lp + math.log(0.5), lq + math.log(0.5))
    d = lp - anchor
    gb = 2 * (p - affinity / c[:, None])
    return dict(
        zip(
            LOSSES,
            (
                p * (ratio - rkl[:, None]),
                p - q,
                0.5 * p * (sign - (p * sign).sum(-1, keepdim=True)),
                gb,
                gb / (2 * b + 0.01).sqrt()[:, None],
                2 * p * (d - (p * d).sum(-1, keepdim=True)),
            ),
            strict=True,
        )
    ), rkl


def concentration(w, aligned):
    n = len(w)
    s = np.sort(w)
    total = s.sum()
    return dict(
        n=n,
        ess_ratio=total**2 / (n * (w @ w)),
        gini=2 * (np.arange(1, n + 1) @ s) / (n * total) - (n + 1) / n,
        **{f"top{int(100 * f)}_share": s[-math.ceil(f * n) :].sum() / total for f in (0.01, 0.05, 0.1)},
        aligned50_share=w[aligned].sum() / total,
    )


def attribution(root, out):
    docs = root / "examples/mirroropd/docs"
    plateau = docs / "experiments/learning-signal/loss-gradient/data/plateau-essence"
    absorption = docs / "experiments/teacher-transfer/absorption/data"
    rows, sources = [], {}

    def read(path):
        sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        d = pd.read_csv(path)
        d.to_csv(out / ("source_" + path.name), index=False)
        return d

    def add(mechanism, condition, value, unit, denominator, source):
        rows.append(
            dict(
                mechanism=mechanism,
                condition=condition,
                value=value,
                unit=unit,
                denominator=denominator,
                source=str(source.relative_to(root)),
            )
        )

    p = plateau / "p1_reuse_endpoint_contrasts.csv"
    d = read(p)
    for _, r in d.iterrows():
        add(
            "reuse shallow lift",
            f"{r.bank}: {r.from_run} -> {r.to_run}",
            r.additional_reduction,
            "nats",
            "fork8 endpoint KL; intervention difference, not total residual share",
            p,
        )
        add(
            "reuse shallow lift",
            f"{r.bank}: {r.from_run} -> {r.to_run}",
            r.relative_reduction_percent,
            "percent",
            "fork8 endpoint KL",
            p,
        )
    p = plateau / "p2_aligned_endpoints.csv"
    d = read(p)
    d = d[(d.axis == "absolute") & d.available]
    for run_name in ("reuse8", "long0"):
        g = d[d.run == run_name].sort_values("update")
        for bank in ("initial256_rkl", "teacher64_rkl"):
            add(
                "residual remaining",
                f"Qwen/{run_name}/{bank}/u{g.iloc[-1]['update']}",
                100 * g.iloc[-1][bank] / g.iloc[0][bank],
                "percent",
                "same run/bank u0 KL",
                p,
            )
    for arm, start, end, startarm in [
        ("teacher_rollout", 480, 560, "teacher_rollout"),
        ("teacher_to_current", 560, 640, "teacher_rollout"),
    ]:
        a = d[(d.run == startarm) & (d["update"] == start)].iloc[0]
        z = d[(d.run == arm) & (d["update"] == end)].iloc[0]
        for bank in ["initial256_rkl", "teacher64_rkl"]:
            delta = z[bank] - a[bank]
            add(
                "reversible rollout seesaw",
                f"{arm} u{start}->u{end} {bank}",
                delta,
                "nats",
                "signed endpoint difference",
                p,
            )
            add(
                "reversible rollout seesaw",
                f"{arm} u{start}->u{end} {bank}",
                100 * delta / a[bank],
                "percent",
                "same-bank start KL",
                p,
            )
    for name, metric, col in [
        ("p1_adjacent_cancellation", "tv", "cancellation_ratio"),
        ("p1_sign_flips", "tv", "sign_flip_rate"),
    ]:
        p = plateau / (name + ".csv")
        d = read(p)
        d = d[(d.metric == metric) & (d.to_update == 960)]
        for _, r in d.iterrows():
            add(
                name,
                f"{r.arm}/{r.weighting} u{r.from_update}->u960",
                r[col] * 100,
                "percent",
                "1-|net|/(gross gain+gross harm)" if "cancellation" in name else "previously improved position mass",
                p,
            )
    for p in [
        docs / "progress/data/20261101/rq3-heldout.csv",
        docs / "experiments/rollout-policy/data/qwen-prefix-final-20261103/fixed-risk.csv",
    ]:
        d = read(p)
        for pair, group in d.groupby("pair") if "pair" in d else [("Qwen", d)]:
            for bank, g in group[(group.domain == "math") & (group.arm.isin(["S0", "T"]))].groupby("bank"):
                if bank == "balanced":
                    continue
                endpoint = g[g.outer == g.outer.max()].set_index("arm")
                add(
                    "rollout-source tradeoff",
                    f"{pair} {bank} Math T minus S0",
                    endpoint.loc["T", "rkl"] - endpoint.loc["S0", "rkl"],
                    "nats",
                    "matched final outer",
                    p,
                )
        if "pair" not in d:
            d["pair"] = "Qwen"
        if "pair" in d:
            for (pair, arm, bank, domain), g in d.groupby(["pair", "arm", "bank", "domain"]):
                g = g.sort_values("outer")
                add(
                    "residual remaining",
                    f"{pair}/{arm}/{bank}/{domain}",
                    100 * g.iloc[-1].rkl / g.iloc[0].rkl,
                    "percent",
                    "same run/bank/domain initial KL",
                    p,
                )
    read(docs / "progress/data/20261101/rq3-accuracy.csv")
    p = absorption / "synthesis/learning-dynamics.csv"
    d = read(p)
    for (branch, panel), g in d.groupby(["branch", "panel"]):
        r = g.sort_values("step").iloc[-1]
        add(
            "residual remaining",
            f"{branch}/{panel}/u{r.step}",
            100 * r.remaining,
            "percent",
            "same branch/panel initial KL",
            p,
        )
    p = absorption / "teacher-difference/teacher-difference-logit-20261109/trajectory/analysis/factor-comparison.csv"
    for _, r in read(p).iterrows():
        add(
            "Jacobian accessibility",
            f"JustRL/Polaris u{r.stage}",
            r.A_ratio,
            "ratio",
            "cross-teacher A ratio, NOT temporal drop",
            p,
        )
    p = absorption / "teacher-difference/teacher-difference-logit-20261109/trajectory/analysis/transfer-components.csv"
    for _, r in read(p).iterrows():
        components = r[["parallel", "source_parallel", "held_parallel", "residual"]].to_numpy(float)
        assert np.isclose(components.sum(), r.D)
        add(
            "cross-batch net propagation",
            f"{r.branch} u{r.stage}",
            100 * r.D / abs(components).sum(),
            "percent",
            "sum absolute four propagation components",
            p,
        )
    for name in [
        "synthesis/model-absorption.csv",
        "teacher-spectrum-20261110/report-clean-v1/exact-spectral-summary.csv",
        "teacher-difference/teacher-difference-stages-20261109/analysis/pac.csv",
    ]:
        evidence = read(absorption / name)
        if name == "synthesis/model-absorption.csv":
            evidence["missing_off_gain_nats"] = evidence.endpoint - evidence["missing-off-beta-1.0"]
            evidence["missing_off_gain_fraction_of_endpoint"] = evidence.missing_off_gain_nats / evidence.endpoint
            evidence["endpoint_fraction_of_initial"] = evidence.endpoint / evidence.base
            evidence.to_csv(out / "missing_off_quantification.csv", index=False)
        if name.endswith("exact-spectral-summary.csv"):
            spectral = evidence.pivot_table(
                index=["run_id", "teacher", "student"],
                columns="role",
                values=["rho_sigma", "delta_sigma", "kappa_spec"],
            )
            spectral.to_csv(out / "spectral_quantification.csv")
    p = absorption / "teacher-difference/teacher-difference-stages-20261109/analysis/historical-span.json"
    sources[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    historical = json.loads(p.read_text())
    for r in historical["rows"]:
        add(
            "Held64 train-span capture",
            f"{r['target']}/{r['stage']}",
            100 * (1 - r["outside_span_energy"]),
            "percent",
            "heldout gradient squared norm captured by 32-batch span; oracle cosine squared",
            p,
        )
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in historical["rows"]]).to_csv(
        out / "historical_span_capture.csv", index=False
    )
    # The main-panel full-precision decomposition is absent from this checkout.
    # Its published table is available as frozen evidence; keep its given precision.
    p = docs / "experiments/teacher-transfer/absorption/附录-实验细节.md"
    sources[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    for line in p.read_text().splitlines():
        cells = [v.strip() for v in line.split("|")[1:-1]]
        if len(cells) == 7 and cells[0] in ("主 / JustRL", "主 / Polaris", "补充 / JustRL", "补充 / Polaris"):
            add(
                "cross-batch net propagation (published main/complement)",
                cells[0],
                float(cells[-1].rstrip("%")),
                "percent",
                "published rounded net / sum absolute four components; raw main panel absent",
                p,
            )
        result = pd.DataFrame(rows)
    result.to_csv(out / "quantitative_attribution.csv", index=False)
    selected_residual = result.condition.str.match(r"(?:J|P)/S0/balanced/math|Qwen/(?:S0/(?:S0|Q)/math|reuse8/|long0/)")
    summary = result[(~result.mechanism.eq("residual remaining")) | selected_residual]
    summary.to_csv(out / "quantitative_attribution_summary.csv", index=False)
    return result, sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/MirrorOPD-verl")
    )
    parser.add_argument("--out", type=Path, default=Path("/tmp/deep-plateau-study"))
    args = parser.parse_args()
    out, root = args.out, args.root
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    base = root / "runs/qwen-b256-fixed-prefix-transitions"
    pool = json.loads((base / "pool.json").read_text())
    selected = [(i, r) for i, r in enumerate(pool) if r["source"] in ("initial", "teacher", "rkl-u960", "fkl-u960")]
    assert len(selected) == 120
    states, cosines, receipts = [], [], {}
    for i, row in selected:
        qp = base / "teacher" / f"{i:04d}.pt"
        lq = torch.load(qp, map_location="cpu", weights_only=True, mmap=True)["selected_logq"].double().log_softmax(-1)
        for state in ["initial", "rkl-u960"]:
            path = base / state / "tokens" / f"{i:04d}.pt"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == json.loads(path.with_name(path.name + ".receipt.json").read_text())["sha256"]
            receipts[str(path.relative_to(root))] = digest
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            assert payload["positions"] == row["selected_positions"]
            lp = payload["logp"].double().log_softmax(-1)
            assert lp.shape == lq.shape and lp.shape[1] == 151936
            receipts[str(qp.relative_to(root)) + ":selected_logq"] = hashlib.sha256(lq.numpy().tobytes()).hexdigest()
            gs, rkl = gradients(lp, lq)
            if i == selected[0][0] and state == "initial":
                zz = lp[:2].detach().requires_grad_()
                lpp = zz.log_softmax(-1)
                pp, qq = lpp.exp(), lq[:2].exp()
                bb = -4 * torch.logsumexp((lpp + lq[:2]) / 2, -1)
                anchor = torch.logaddexp(lp[:2] + math.log(0.5), lq[:2] + math.log(0.5)).detach()
                objectives = [
                    (pp * (lpp - lq[:2])).sum(-1),
                    (qq * (lq[:2] - lpp)).sum(-1),
                    0.5 * (pp - qq).abs().sum(-1),
                    bb,
                    (2 * bb + 0.01).sqrt() - 0.1,
                    2 * (pp * (lpp - anchor)).sum(-1),
                ]
                errors = {}
                for name, objective in zip(LOSSES, objectives, strict=True):
                    auto = torch.autograd.grad(objective.sum(), zz, retain_graph=True)[0]
                    errors[name] = (auto - gs[name][:2]).abs().max().item()
                    assert errors[name] < 1e-12
                (out / "gradient_autograd_checks.json").write_text(json.dumps(errors, indent=2))
            p, q = lp.exp(), lq.exp()
            qmax = q.max(-1).values
            deficit = (p.max(-1).values > 0.8) & (q.gather(1, p.argmax(-1)[:, None])[:, 0] < 0.2)
            for j, pos in enumerate(payload["positions"]):
                common = dict(
                    state=state,
                    record=i,
                    position=pos,
                    question=row["question"],
                    source=row["source"],
                    rkl=rkl[j].item(),
                    qmax=qmax[j].item(),
                    deficit=bool(deficit[j]),
                )
                for loss, g in gs.items():
                    states.append(dict(common, loss=loss, l2=g[j].norm().item(), l1=g[j].abs().sum().item()))
            for a, b in itertools.combinations(LOSSES, 2):
                ga, gb = gs[a], gs[b]
                den = ga.norm(dim=-1) * gb.norm(dim=-1)
                cosine = (ga * gb).sum(-1) / den.clamp_min(1e-300)
                for j in range(len(lp)):
                    cosines.append(
                        dict(
                            state=state,
                            record=i,
                            position=payload["positions"][j],
                            loss1=a,
                            loss2=b,
                            cosine=cosine[j].item() if den[j] > 1e-25 else np.nan,
                            aligned=bool(qmax[j] >= 0.99),
                            multimodal=bool(qmax[j] < 0.5),
                            deficit=bool(deficit[j]),
                        )
                    )
        if len(states) % 1920 == 0:
            print(f"processed record {i}", flush=True)
    d = pd.DataFrame(states)
    d.to_csv(out / "per_state_gradients.csv", index=False)
    summaries, corr = [], []
    for state, group in d.groupby("state"):
        pivot = group.pivot(index=["record", "position"], columns="loss", values="l2")
        meta = group[group.loss == "RKL"].set_index(["record", "position"]).loc[pivot.index]
        order = np.argsort(meta.rkl.to_numpy(), kind="stable")
        aligned = np.zeros(len(meta), bool)
        aligned[order[: len(meta) // 2]] = True
        for loss in LOSSES:
            for norm in ["l2", "l1"]:
                w = group[group.loss == loss].set_index(["record", "position"]).loc[pivot.index, norm].to_numpy()
                summaries.append(dict(state=state, loss=loss, norm=norm, **concentration(w, aligned)))
        for a, b in itertools.combinations(LOSSES, 2):
            corr.append(
                dict(
                    state=state,
                    loss1=a,
                    loss2=b,
                    pearson=pivot[a].corr(pivot[b]),
                    spearman=pivot[a].rank().corr(pivot[b].rank()),
                )
            )
    s = pd.DataFrame(summaries)
    s.to_csv(out / "concentration.csv", index=False)
    pd.DataFrame(corr).to_csv(out / "state_weight_correlations.csv", index=False)
    c = pd.DataFrame(cosines)
    cr = []
    for (state, a, b), g in c.groupby(["state", "loss1", "loss2"]):
        for regime, mask in [
            ("all", np.ones(len(g), bool)),
            ("Aligned_qmax_ge_099", g.aligned),
            ("Multimodal_qmax_lt_05", g.multimodal),
            ("Deficit", g.deficit),
        ]:
            v = g.loc[mask, "cosine"]
            cr.append(
                dict(state=state, loss1=a, loss2=b, regime=regime, n=len(v), n_valid=v.count(), mean_cosine=v.mean())
            )
    pd.DataFrame(cr).to_csv(out / "within_state_gradient_cosines.csv", index=False)
    attr, sources = attribution(root, out)
    (out / "provenance.json").write_text(
        json.dumps(
            dict(
                inputs=receipts,
                attribution_sources=sources,
                selection_records=[i for i, _ in selected],
                torch=torch.__version__,
            ),
            indent=2,
        )
    )
    text = [
        "# Frozen real Qwen quantitative audit",
        "",
        (
            "All gradients are FP64, exact 151,936-way softmax logit gradients; 960 "
            "positions per checkpoint, 120 trajectories from 30 questions, initial and "
            "RKL-u960. The same paired states are used for every loss. No training or "
            "tracker was run."
        ),
        (
            "The span teacher-only cache cannot supply student logits. Instead this audit "
            "uses frozen fixed-prefix-transitions paired full-vocabulary exports, with "
            "student receipts and tensor hashes in provenance.json. Positions are a fixed "
            "diagnostic sample, not an unbiased estimate of production token frequency."
        ),
        (
            "Aligned-50% means the lowest-RKL half of positions separately at each "
            "checkpoint; qmax>=.99 is a separate teacher-confidence regime and does not "
            "imply student agreement. State measure is uniform over sampled positions. Top"
            " shares use ceil(f*N). Gini is population Gini."
        ),
        (
            "B=-4 log sum sqrt(p*q); RProx derivative is g_B/sqrt(2B+.01). TOP-D eta=.5 "
            "uses detached anchor m=.5p+.5q and loss KL(p||m)/eta. TV uses sign(0)=0. "
            "Zero-gradient cosines are undefined and excluded (counts saved)."
        ),
        "",
        s[s.norm == "l2"].to_markdown(index=False, floatfmt=".9f"),
        "",
        "## Prediction check",
    ]
    for state, g in s[s.norm == "l2"].groupby("state"):
        z = g.set_index("loss")
        a = z.loc["Linear_Bhatt"]
        b = z.loc["RProx_Bhatt"]
        text.append(
            f"{state}: Linear ESS/N={a.ess_ratio:.9f}, RProx={b.ess_ratio:.9f}; "
            f"Linear/RProx ESS={a.ess_ratio / b.ess_ratio:.9f}; "
            f"top1 shares={a.top1_share:.9f}/{b.top1_share:.9f}."
        )
    text += [
        (
            "A state-gradient concentration difference cannot establish the cause of 48.4%"
            " versus 14.1–15.6% shared-parameter aligned harm: those require cross-state "
            "Jacobian/optimizer interactions. Both Bhattacharyya variants have identical "
            "within-state direction; only state weights differ. The supplied harm figures "
            "are not recomputed by this logit-space audit."
        ),
        "",
        "## Quantitative attribution (heterogeneous denominators; not additive causal shares)",
        attr[~attr.mechanism.eq("residual remaining")].to_markdown(index=False, floatfmt=".9f"),
        "",
        "## All measured initial-to-endpoint residuals",
        attr[attr.mechanism.eq("residual remaining")].to_markdown(index=False, floatfmt=".9f"),
        "",
        (
            "The 5.91x accessibility contrast is JustRL versus Polaris at u240, not a "
            "measured 5.91x temporal Jacobian collapse. Sign flips and cancellation "
            "quantify observed motion, not an independently identified causal fraction of "
            "plateau KL. Spectral and missing-off source tables are exported intact; "
            "removing parameter components is not a causal estimate of residual share. See"
            " source_* CSVs for spectral, PAC, missing-off and accuracy evidence. All "
            "correlation and regime cosine values are in their CSVs; empty regimes remain "
            "NaN."
        ),
    ]
    (out / "real_llm_quantification.md").write_text("\n\n".join(text) + "\n")
    print(s[s.norm == "l2"].to_string(index=False))


if __name__ == "__main__":
    main()
