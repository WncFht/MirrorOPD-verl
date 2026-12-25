# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only replay of HQ669 from its token IDs and Gram matrices. Print diagnostics as JSON.

Run with OPENBLAS_NUM_THREADS=1 python3 hq669_replay.py. No model weights are needed.
Rows are indexed by arm, seed group and prompt. The final Gram coordinate is the direction.
"""

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parents[3] / "experiments/offline-fkl-warmup"
ARMS = ("plus", "minus", "h")
EOS = (151645, 151643)
N = 32
B = 2000
TRIALS = 32768


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def summary(x):
    return [float(x[0]), *interval(x[1 : B + 1])]


def check_summary(values, stored):
    for name, x in values.items():
        m = stored[name]
        ok = np.isfinite(x[1:])
        assert int((~ok).sum()) == m["undefined_draws"]
        if m["estimate"] is None:
            assert np.isnan(x[0])
        else:
            np.testing.assert_allclose(x[0], m["estimate"], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(interval(x[1:][ok]), m["ci95"], rtol=1e-9, atol=1e-9)
    assert stored["restoring_curvature_supported"] == (interval(values["v_dot_h"][1:])[0] > 0)


def design(c, lengths, eps, sequence=False):
    """A row acts on a Gram factor to give one of gamma1, gamma2, H1, H2, v."""
    n = len(c)
    d = np.zeros((n, 5, 6 * N + 1))
    d[:, 4, -1] = 1
    for arm in range(3):
        for group in range(2):
            start = (2 * arm + group) * N
            length = lengths[arm, group]
            if sequence:
                weight = c / c.sum(1)[:, None] / length
            else:
                weight = c / (c @ length)[:, None]
            d[:, group + 2 * (arm == 2), start : start + N] = weight * (-1 if arm == 1 else 1) / (2 * eps)
    return d


def metrics(product, length_diff):
    g = product[:, 0, 1]
    h = product[:, 2, 3]
    x = (product[:, 0, 3] + product[:, 1, 2]) / 2
    vg = product[:, 4, :2].mean(1)
    vh = product[:, 4, 2:4].mean(1)
    assert np.all(h > 0)
    cos = np.divide(x, np.sqrt(g.clip(0) * h), out=np.full_like(g, np.nan), where=g > 0)
    return {
        "S_gamma": g,
        "S_H": h,
        "S_gamma_H": x,
        "v_dot_gamma": vg,
        "v_dot_h": vh,
        "R_gamma_split": np.sqrt(g.clip(0) / h),
        "kappa": -vg / vh,
        "cos_gamma_h": cos,
        "plus_minus_length_diff": length_diff,
    }


def seed_stats(p, i):
    u, v, c = p[i, i], p[i + 1, i + 1], p[i, i + 1]
    noise = (u + v - 2 * c) / 4
    return {
        "norm_per_group": np.sqrt([u, v]).tolist(),
        "mean_norm": np.sqrt((u + v + 2 * c) / 4),
        "seed_cosine": c / np.sqrt(u * v),
        "noise_power_of_mean": noise,
        "signed_power_ratio": c / noise,
        "v_dot_per_group": p[4, i : i + 2].tolist(),
        "v_dot_half_diff": abs(p[4, i] - p[4, i + 1]) / 2,
    }


def response_rows(arms, names, ref):
    result = []
    for arm in names:
        rows = [a for pair in arms[arm] for a in pair]
        assert len(rows) == 2 * N and len(arms[arm]) == N and all(len(pair) == 2 for pair in arms[arm])
        assert all(1 <= len(a) <= 512 and all(t not in EOS for t in a[:-1]) for a in rows)
        assert all(len(a) == 512 or a[-1] in EOS for a in rows)
        old = [a for pair in ref[arm] for a in pair] if ref is not None else None
        result.append(
            {
                "arm": arm,
                "tokens": sum(map(len, rows)),
                "at_cap": sum(len(a) == 512 for a in rows),
                "eos_at_cap": sum(len(a) == 512 and a[-1] in EOS for a in rows),
                "end_ids": [sum(a[-1] == t for a in rows) for t in EOS],
                "outside_tokenizer_1based": [
                    [i + 1, j + 1, k + 1, t]
                    for i, pair in enumerate(arms[arm])
                    for j, a in enumerate(pair)
                    for k, t in enumerate(a)
                    if not 0 <= t <= 151668
                ],
                "early_2_tokens": sum(len(a) <= 2 for a in rows),
                "v2_exact": sum(a == b for a, b in zip(rows, old, strict=True)) if old is not None else None,
            }
        )
    return result


def reweight(d, gram, lengths, eps):
    """Decompose changing token weights vs changing per-sequence mean gradients."""
    # For fixed opposite H, project per-answer mean gradients before averaging.
    y = (gram[:-1] @ d[[3, 2]].T).reshape(3, 2, N, 2)
    a = np.stack([y[:2, g, :, g] for g in range(2)], axis=1) / lengths[:2]
    w = lengths[:2] / lengths[:2].sum(2, keepdims=True)
    within = ((a[0] - a[1]) * w.mean(0)).sum(1) / (2 * eps)
    weights = ((w[0] - w[1]) * a.mean(0)).sum(1) / (2 * eps)
    x = (d[0] @ gram @ d[3] + d[1] @ gram @ d[2]) / 2
    np.testing.assert_allclose((within + weights).mean(), x)
    # Suppress the same-prompt diagonal without changing denominators. Diagnostic only.
    g = d[:2, :-1].reshape(2, 6, N)
    h = d[[3, 2], :-1].reshape(2, 6, N)
    diag = np.einsum("gai,aibi,gbi->g", g, gram[:-1, :-1].reshape(6, N, 6, N), h).mean()
    return {
        "within": within.mean(),
        "weight_change": weights.mean(),
        "same_prompt_terms": diag,
        "per_group_within": within.tolist(),
        "per_group_weight_change": weights.tolist(),
    }


def randomization(gram, d, lengths, eps):
    """Change seed splits within arm/prompt, then separately swap +/- under a sharp null."""
    rng = np.random.default_rng(669)
    # Permute entire sampled gradients, never lengths alone. H is fixed in the +/- test.
    power = []
    cross = []
    tests = []
    for _ in range(TRIALS // 256):
        switches = rng.integers(0, 2, size=(256, 3, 1, N))
        w = np.zeros((256, 4, len(gram)))
        for j in range(2):
            sel = switches == (np.arange(2)[None, None, :, None] ^ j)
            for arm in range(3):
                k = slice(2 * arm * N, (2 * arm + 2) * N)
                den = (sel[:, arm] * lengths[arm]).sum((1, 2))
                w[:, j + 2 * (arm == 2), k] = (
                    sel[:, arm].reshape(-1, N * 2) * (-1 if arm == 1 else 1) / (2 * eps * den[:, None])
                )
        p = (w @ gram) @ w.transpose(0, 2, 1)
        power.extend(p[:, 0, 1])
        cross.extend((p[:, 0, 3] + p[:, 1, 2]) / 2)
        # Strong null: arm labels exchangeable within each prompt and seed group.
        # Compute each projected arm's token mean with the swapped denominator.
        swap = rng.integers(0, 2, size=(256, 2, N)).astype(bool)
        proj = (gram[: 4 * N] @ d[[3, 2]].T).reshape(2, 2, N, 2)
        vals = np.stack([proj[:, g, :, g] for g in range(2)], axis=1)
        lp = np.where(swap, lengths[1], lengths[0]).sum(2)
        lm = np.where(swap, lengths[0], lengths[1]).sum(2)
        yp = np.where(swap, vals[1], vals[0]).sum(2)
        ym = np.where(swap, vals[0], vals[1]).sum(2)
        tests.extend(np.column_stack((((yp / lp - ym / lm) / (2 * eps)).mean(1), (lp - lm).mean(1) / N)))
    obs = [(d[0] @ gram @ d[3] + d[1] @ gram @ d[2]) / 2, (lengths[0] - lengths[1]).mean()]
    return {
        "resplit_power": [np.mean(power), *interval(power), np.mean(np.array(power) > 0)],
        "resplit_cross": [np.mean(cross), *interval(cross), np.mean(np.array(cross) > 0)],
        "sharp_null_two_sided_cross_length": ((1 + (np.abs(tests) >= np.abs(obs)).sum(0)) / (1 + TRIALS)).tolist(),
    }


def analyze(m, scale, c):
    eps = float(scale)
    rec = m["scales"][scale]
    a = rec["replay"]
    assert tuple(a["arm_order"]) == ARMS
    arms = {**m["responses"][scale], "h": m["responses"]["h"]}
    lengths = np.array([[[len(r) for r in pair] for pair in arms[k]] for k in ARMS]).transpose(0, 2, 1)
    np.testing.assert_array_equal(lengths, [a["token_counts"][k] for k in ARMS])
    gram = np.asarray(a["gram"])
    assert gram.shape == (193, 193) and np.isfinite(gram).all()
    np.testing.assert_array_equal(gram, gram.T)
    factor = np.linalg.cholesky(gram)
    d = design(c, lengths, eps)
    vec = d @ factor
    p = vec @ vec.transpose(0, 2, 1)
    diff = lengths[0] - lengths[1]
    ld = c @ diff.mean(0) / c.sum(1)
    values = metrics(p, ld)
    check_summary({k: x[: B + 1] for k, x in values.items()}, rec["metrics"])
    values["a_h"] = values["S_gamma_H"] / values["S_H"]
    values["net"] = values["v_dot_h"] + values["v_dot_gamma"]
    values["all_pair_cross"] = p[:, :2, 2:4].mean((1, 2))
    values["raw_cos"] = values["all_pair_cross"] / np.sqrt(p[:, :2, :2].mean((1, 2)) * p[:, 2:4, 2:4].mean((1, 2)))
    values["projected_perp"] = values["S_gamma_H"] - (p[:, 0, 4] * p[:, 3, 4] + p[:, 1, 4] * p[:, 2, 4]) / (
        2 * gram[-1, -1]
    )
    # Recombine denominators to recover the original pooled v2-style token means.
    pool = np.array([lengths[k].sum(1) / lengths[k].sum() for k in range(3)])
    pooled_d = d[0, :4, :-1].reshape(4, 3, 2, N).sum(0) * pool[:, :, None]
    pooled = np.zeros((2, len(gram)))
    pooled[0, : 4 * N] = pooled_d[:2].ravel()
    pooled[1, 4 * N : -1] = pooled_d[2].ravel()
    pv = pooled @ gram @ pooled.T
    seq = design(c, lengths, eps, True) @ factor
    ss = metrics(seq @ seq.transpose(0, 2, 1), ld)
    rank = {}
    for k in ("S_gamma_H", "S_gamma", "plus_minus_length_diff", "v_dot_gamma"):
        z = values[k][1 + B :]
        rank[k] = [float(z.min()), float(z.max()), int(z.argmin() + 1), int(z.argmax() + 1)]
    cos = values["cos_gamma_h"][1 : B + 1]
    blocks = np.clip(lengths[:2, :, :, None] - np.arange(0, 512, 128), 0, 128)
    area = (blocks[0] - blocks[1]).mean((0, 1))
    np.testing.assert_allclose(area.sum(), ld[0])
    signs = np.sign(diff.mean(0))
    atypical = {i for arm in arms.values() for i, pair in enumerate(arm) if any(max(a) > 151668 for a in pair)}
    eig = np.linalg.eigvalsh(gram)
    return {
        "gram_extremes": [eig[0], eig[-1]],
        "exclude_prompt_with_unmapped_id": {
            i + 1: {k: v[B + 1 + i] for k, v in values.items() if k in rank} for i in sorted(atypical)
        },
        "length_gap_by_128": area.tolist(),
        "length_gap_signs": [int((signs == j).sum()) for j in (1, 0, -1)],
        "exact_plus_minus": sum(
            x == y for a, b in zip(arms["plus"], arms["minus"], strict=True) for x, y in zip(a, b, strict=True)
        ),
        "v_sq": gram[-1, -1],
        "gamma": seed_stats(p[0], 0),
        "h": seed_stats(p[0], 2),
        "g_by_h": p[0, :2, 2:4].tolist(),
        "length_diff_seeds": diff.mean(1).tolist(),
        "length_diff_sd_prompts": diff.mean(0).std(ddof=1),
        "nonzero_length_prompts": int(np.count_nonzero(diff.mean(0))),
        "bootstrap": {k: summary(x) for k, x in values.items() if k != "cos_gamma_h"},
        "bootstrap_sd": {k: float(x[1 : B + 1].std(ddof=1)) for k, x in values.items() if k != "cos_gamma_h"},
        "cos_invalid_outside": [int(np.isnan(cos).sum()), int((abs(cos) > 1).sum())],
        "paired_boot_corr_cross_length": np.corrcoef(ld[1 : B + 1], values["S_gamma_H"][1 : B + 1])[0, 1],
        "leave_one_out": rank,
        "pooled_gram": pv.tolist(),
        "pooled_vproj": (pooled @ gram[:, -1]).tolist(),
        "seq_mean_cross": summary(ss["S_gamma_H"]),
        "seq_mean_len_decomp": reweight(d[0], gram, lengths, eps),
        "randomization": randomization(gram, d[0], lengths, eps),
    }, values


def plot(audit, records, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.25), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.17]})
    colors = ["#115c98", "#b14b16"]
    pairs = [(k, s) for k in ("Base_u0", "Inst_u0") for s in ("0.05", "0.1")]
    for ax, key, title in zip(
        axes[:2],
        ["S_gamma_H", "v_dot_gamma"],
        [r"(a)  Alignment  $S_{\Gamma H}$", r"(b)  Radial term  $v^\top\Gamma v$"],
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=10, fontsize=12)
        ax.axvline(0, color="#5c6778", ls="--", lw=1)
        for i, (k, s) in enumerate(pairs):
            est, lo, hi = audit[k][s]["bootstrap"][key]
            color = colors[i // 2]
            ax.plot([lo, hi], [i, i], color=color, lw=2, solid_capstyle="round")
            ax.scatter(est, i, c=color, s=44, zorder=3, marker="o" if i < 2 else "s")
        ax.set(yticks=range(4), ylim=(3.55, -0.55), xlabel="Paired prompt bootstrap (95%)")
        ax.set_yticklabels(["Base  0.05", "Base  0.10", "Inst  0.05", "Inst  0.10"] if ax == axes[0] else [])
        ax.tick_params(axis="y", length=0)
    ax = axes[2]
    ax.set_title(r"(c)  Length at $\epsilon=0.10$", loc="left", pad=10, fontsize=12)
    t = np.arange(1, 513)
    for i, key in enumerate(("Base_u0", "Inst_u0")):
        lens = records[key]["scales"]["0.1"]["replay"]["token_counts"]
        for arm, style, sign in [("plus", "-", "+"), ("minus", "--", "−")]:
            y = (np.array(lens[arm])[:, :, None] >= t).mean((0, 1))
            ax.step(t, y, where="post", lw=1.8, color=colors[i], ls=style, label=key[:-3] + " " + sign)
    ax.set(
        xlim=(0, 512),
        ylim=(0, 1.04),
        xticks=[0, 128, 256, 384, 512],
        xlabel="Token position  t",
        ylabel=r"Fraction reaching $t$",
    )
    ax.legend(loc="lower left", frameon=False, ncol=2, fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#d3dbe2", lw=0.6)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Optional output path for the diagnostic figure")
    args = parser.parse_args()
    path = SOURCE / "data/gamma_feedback_probe_v3_results.json"
    r = json.loads(path.read_text())
    v2_path = SOURCE / "data/gamma_feedback_probe_v2_results.json"
    old = json.loads(v2_path.read_text()) if v2_path.is_file() else None
    if old is not None:
        assert r["prompts"] == old["prompts"]
    assert len(set(map(tuple, r["prompts"]))) == N
    assert all(p[-6:] == [77091, 198, 151667, 271, 151668, 271] for p in r["prompts"])
    assert r["bootstrap_seed"] == 732 and r["settings"]["bootstrap"] == B
    assert r["settings"]["max_new_tokens"] == 512 and r["settings"]["native_teacher_rope"]
    assert (
        r["checkpoints"]["Base0"]["resolved_generation_config"]
        == r["checkpoints"]["Inst0"]["resolved_generation_config"]
    )
    guard_path = SOURCE / "logs/probe_gamma_feedback_v3.guard.log"
    guard = guard_path.read_text() if guard_path.is_file() else None
    log_stats = [ast.literal_eval(z) for z in re.findall(r"^0\.(?:05|1) (\{.*\})$", guard, re.M)] if guard else None
    log_tokens = re.findall(r"^(h|plus|minus) tokens (\d+)$", guard, re.M) if guard else None
    replay_tokens, replay_stats = [], []
    draws = np.random.default_rng(732).multinomial(N, np.full(N, 1 / N), size=B)
    counts = np.vstack((np.ones(N), draws, 1 - np.eye(N)))
    audit = {"source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    compare = {}
    for label, m in r["results"].items():
        arms = m["responses"]
        ref = old["results"][label]["responses"] if old is not None else None
        rows = response_rows(arms, ["h"], ref)
        audit[label] = {"responses": rows, "cross_scale": {}}
        audit[label]["same_across_scales"] = {
            k: sum(
                x == y for a, b in zip(arms["0.05"][k], arms["0.1"][k], strict=True) for x, y in zip(a, b, strict=True)
            )
            for k in ARMS[:2]
        }
        for k, x in m["scale_comparison"].items():
            ratio = x["norm_ratio_large_over_small"]
            audit[label]["cross_scale"][k] = [x["cosine"], ratio, np.sqrt(1 + ratio**2 - 2 * ratio * x["cosine"])]
        for scale in ("0.05", "0.1"):
            rows.extend(response_rows(arms[scale], ARMS[:2], ref[scale] if ref is not None else None))
            replay_stats.append(m["scales"][scale]["metrics"])
            audit[label][scale], compare[label, scale] = analyze(m, scale, counts)
            if label == "Base_u0" and old is not None:
                v2 = old["results"][label]["scales"][scale]["metrics"]
                p = np.array(audit[label][scale]["pooled_gram"])
                np.testing.assert_allclose(
                    np.sqrt(p.diagonal()), [v2[k]["estimate"] for k in ("gamma_norm", "h_norm")], rtol=5e-4
                )
                np.testing.assert_allclose(
                    p[0, 1] / np.sqrt(p[0, 0] * p[1, 1]), v2["cos_gamma_h"]["estimate"], atol=5e-4
                )
        for name, field in (("gamma", "gamma"), ("h", "h")):
            ratio = audit[label]["0.1"][field]["mean_norm"] / audit[label]["0.05"][field]["mean_norm"]
            audit[label]["cross_scale"][name].append(ratio)
            np.testing.assert_allclose(ratio, audit[label]["cross_scale"][name][1], rtol=1e-3)
        replay_tokens.extend((z["arm"], str(z["tokens"])) for z in rows)
    if guard is not None:
        assert replay_tokens == log_tokens and replay_stats == log_stats
    for key, left, right in [
        ("Base_minus_Inst_05", ("Base_u0", "0.05"), ("Inst_u0", "0.05")),
        ("Base_minus_Inst_10", ("Base_u0", "0.1"), ("Inst_u0", "0.1")),
        ("Base_10_minus_05", ("Base_u0", "0.1"), ("Base_u0", "0.05")),
        ("Inst_10_minus_05", ("Inst_u0", "0.1"), ("Inst_u0", "0.05")),
    ]:
        audit[key] = {
            k: summary(compare[left][k] - compare[right][k])
            for k in ("S_gamma", "S_gamma_H", "a_h", "v_dot_gamma", "plus_minus_length_diff")
        }
    if args.plot:
        plot(audit, r["results"], args.plot)
    print(json.dumps(audit, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
