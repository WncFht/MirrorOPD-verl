# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Question-level U statistics, paired jackknife and GRPO permutation controls."""

import csv

import numpy as np
from panel import ROOT


def indices(meta, arm, bank=None):
    ix = np.flatnonzero((meta[:, 0] == arm) & ((meta[:, 1] == bank) if bank else True))
    q = meta[ix, 2].astype(int)
    j = meta[ix, 3].astype(int)
    ix = ix[np.lexsort((j, q))]
    n = len(set(q))
    assert n and len(ix) % n == 0
    y = ix.reshape(n, -1)
    assert np.all(meta[y, 3].astype(int) == np.arange(y.shape[1]))
    assert np.all(meta[y, 2] == meta[y, 2][:, :1])
    return y


def means(a):
    return np.r_[a.mean(), (a.sum() - a) / (len(a) - 1)]


def pair_mean(H):
    n = len(H)
    s = H.sum()
    return np.r_[s / n**2, (s - H.sum(0) - H.sum(1) + H.diagonal()) / (n - 1) ** 2]


def cross(H):
    n = len(H)
    d = H.diagonal()
    tot = H.sum() - d.sum()
    return np.r_[tot / (n * (n - 1)), (tot - H.sum(0) - H.sum(1) + 2 * d) / ((n - 1) * (n - 2))]


def stats(K):
    n, k, _, _ = K.shape
    Q = K.mean((1, 3))
    dx = np.diagonal(K.reshape(n * k, n * k)).reshape(n, k)
    raw = means(dx.mean(1))
    score2 = cross(Q)
    roll_x = means((k * Q.diagonal() - dx.mean(1)) / (k - 1))
    vroll = raw - roll_x
    vq = roll_x - score2
    return dict(
        signal=score2,
        prompt=vq,
        rollout=vroll,
        moment=raw,
        D=score2 / raw,
        D4=score2 / (score2 + vq + vroll / 4),
        D16=score2 / (score2 + vq + vroll / 16),
        rollout_share=vroll / (raw - score2),
        mean_norm=np.sqrt(pair_mean(Q)),
    )


def paired_cos(A, B, C):
    a, b, c = [k.mean((1, 3)) for k in [A, B, C]]
    with np.errstate(invalid="ignore", divide="ignore"):
        cs = cross(c) / np.sqrt(cross(a) * cross(b))
    return dict(
        cos_batch=pair_mean(c) / np.sqrt(pair_mean(a) * pair_mean(b)),
        inner_population=cross(c),
        cos_moments=cs,
        signal_diff=cross(a + b - c - c.T),
        mse_group=means((a + b - c - c.T).diagonal()),
    )


def within(K):
    return K[np.arange(len(K)), :, np.arange(len(K)), :]


def score_metrics(K):
    """Input has indices [question,sample,question,sample]."""
    n, g, _, _ = K.shape
    H = within(K)
    q = H.mean((1, 2))
    diag = H.diagonal(axis1=1, axis2=2)
    raw = diag.mean(1)
    delta = diag - 2 * H.mean(1) + q[:, None]
    assert delta.min() > -1e-4
    residual = np.sqrt(delta.clip(0)).mean(1)
    qavg = K.mean((1, 3))
    norm = np.sqrt(q)
    normalized = qavg / np.outer(norm, norm)
    n_raw = means(np.sqrt(diag).mean(1))
    n_res = means(residual)
    n_bar = means(norm)
    return dict(
        raw_norm=n_raw,
        group_norm=n_bar,
        residual_norm=n_res,
        residual_to_group=n_res / n_bar,
        residual_to_single=n_res / n_raw,
        residual_fraction=1 - means(q) / means(raw),
        question_fraction=means(1 - q / raw),
        offdiag_share=means((g * q - raw) / (g - 1)) / means(raw),
        group_cos=cross(normalized),
        group_cos_abs=cross(abs(normalized)),
        single_D=cross(qavg) / means(raw),
    )


def add_labels(K, noise):
    est = stats(K)
    e = np.mean([stats(N)["moment"] for N in noise], axis=0)
    s, v = est["signal"], est["moment"] - est["signal"]
    return dict(
        **est,
        label=e,
        label_share=e / (e + v),
        prompt_share=est["prompt"] / (v + e),
        path_share=est["rollout"] / (v + e),
        predicted_D1=s / (s + v + e),
        predicted_D4=s / (s + v + e / 4),
        predicted_D16=s / (s + v + e / 16),
        variance_ratio=(v + e) / v,
    )


def block(G, x, y=None):
    return G[x[:, :, None, None], (x if y is None else y)[None, None, :, :]].astype(float)


def hard_labels(G, x, e):
    A = block(G, x)
    C = block(G, x, e)
    return A + C + C.transpose(2, 3, 0, 1) + block(G, e)


def table(rows, stem):
    fields = ["condition", "metric", "value", "lo", "hi", "se", "half0", "half1"]
    with (ROOT / (stem + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for q in rows:
            w.writerow(q)


def summarize(fun, halves):
    full = fun(halves.mean(axis=0))
    parts = [fun(g) for g in halves]
    rows = []
    for cond, d in full.items():
        for metric, v in d.items():
            n = len(v) - 1
            se = np.std(v[1:]) * np.sqrt(n - 1)
            rows.append(
                dict(
                    condition=cond,
                    metric=metric,
                    value=v[0],
                    lo=v[0] - 1.96 * se,
                    hi=v[0] + 1.96 * se,
                    se=se,
                    half0=parts[0][cond][metric][0],
                    half1=parts[1][cond][metric][0],
                )
            )
    return rows


def opd(G, meta, ck, kl):
    out = {}
    for b in ["u0", "u320"]:
        x = indices(meta, "soft", b)
        r = indices(meta, "rkl", b)
        assert x.shape == r.shape
        soft = block(G, x)
        reverse = block(G, r)
        errs = [indices(meta, e, b) for e in ("eps0", "eps1")]
        noise = [block(G, i) for i in errs]
        out[b + "_soft"] = add_labels(soft, noise)
        out[b + "_rkl"] = stats(reverse)
        for j, err in enumerate(errs):
            out[b + "_hard" + str(j)] = stats(hard_labels(G, x, err))
        out[b + "_soft_rkl"] = paired_cos(soft, reverse, block(G, x, r))
        out[b + "_kl"] = {}
        v = kl[kl[:, 0] == b]
        v = v[np.lexsort((v[:, 2].astype(int), v[:, 1].astype(int)))]
        for j, h in [(3, "fkl"), (4, "rkl")]:
            out[b + "_kl"][h] = means(v[:, j].astype(float).reshape(x.shape).mean(1))
        sidx = indices(meta, "score", b)
        out[b + "_score"] = score_metrics(block(G, sidx))
    for a in ["soft", "rkl", "kl"]:
        out["u0_minus_u320_" + a] = {k: v - out["u320_" + a][k] for k, v in out["u0_" + a].items()}
        if a == "kl":
            continue
        x = indices(meta, a, "u0")
        y = indices(meta, a, "u320")
        out["between_" + a] = paired_cos(block(G, x), block(G, y), block(G, x, y))
    sidx = indices(meta, "score", ck)
    out["grpo"] = grpo_stats(block(G, sidx), meta[sidx, 4].astype(float))
    return out


def grpo_stats(K, r):
    g = r.shape[1]
    mean = r.mean(1)
    scale = r.std(1)
    valid = scale > 0
    a = (r - mean[:, None]) / np.where(valid, scale, 1.0)[:, None]
    assert np.allclose(a.mean(1), 0)
    Q = np.einsum("ikjl,ik,jl->ij", K, a, a, optimize=True) / g**2
    H = within(K)
    delta = H.diagonal(axis1=1, axis2=2).mean(1) - H.mean((1, 2))
    random = delta * valid / (g - 1)
    assert np.max(Q.diagonal() - valid * delta) < 1e-5
    # Finite sample equality. Averaging the successful score alone adds the group mean.
    good = r / np.maximum(1, r.sum(1, keepdims=True))
    factor = np.divide(scale, 1 - mean, out=np.zeros_like(mean), where=valid)
    assert np.allclose(a / g, factor[:, None] * (good - 1 / g))
    M = K.mean((1, 3))
    cross_mat = np.einsum("ikjl,ik->ij", K, a) / (g * g)
    norm = np.sqrt(np.outer(Q.diagonal(), Q.diagonal()))
    cos = np.divide(Q, norm, out=np.zeros_like(Q), where=norm > 0)
    nm = M / np.sqrt(np.outer(M.diagonal(), M.diagonal()))
    num = means(valid.astype(float))
    denom = cross(np.outer(valid, valid).astype(float))
    return dict(
        nonzero=num,
        raw_group_D=cross(M) / means(M.diagonal()),
        grpo_D=cross(Q) / means(Q.diagonal()),
        grpo_signal=cross(Q),
        grpo_moment=means(Q.diagonal()),
        shuf_moment=means(random),
        energy_over_permuted=means(Q.diagonal()) / means(random),
        used_residual=means(Q.diagonal()) / means(valid * delta),
        signed_pair_cos=cross(cos) / denom,
        abs_pair_cos=cross(abs(cos)) / denom,
        bar_vs_grpo_cos=pair_mean(cross_mat) / np.sqrt(pair_mean(M) * pair_mean(Q)),
        group_cos_matching=cross(nm * np.outer(valid, valid)) / denom,
    )


def r1(G, meta):
    out = {}
    for name in np.unique(meta[:, 0]):
        x = indices(meta, name)
        K = block(G, x)
        out[name] = score_metrics(K)
        domain = meta[x[:, 0], 1]
        a, b = (domain == "math"), (domain == "science")
        assert a.sum() == b.sum()
        M = K.mean((1, 3))
        N = M / np.sqrt(np.outer(M.diagonal(), M.diagonal()))

        def cross_domains(H, a=a, b=b):
            A = H[np.ix_(a, b)]
            return np.r_[A.mean(), (A.sum() - A.sum(0)) / (A.size - len(A)), (A.sum() - A.sum(1)) / (A.size - len(A))]

        out[name]["math_sci_cos"] = cross_domains(N)
        out[name]["math_sci_abs"] = cross_domains(abs(N))
        for d, idx in [("math", a), ("science", b)]:
            out[name + "_" + d] = score_metrics(K[idx][:, :, idx])
    return out


def labels(G, meta):
    out = {}
    x = indices(meta, "soft")
    K = block(G, x)
    soft = stats(K)
    out["soft"] = soft
    for arm in ["recorded", "independent"]:
        y = indices(meta, arm)
        Y = block(G, y)
        C = block(G, x, y)
        E = Y + K - C - C.transpose(2, 3, 0, 1)
        err = stats(E)
        hard = stats(Y)
        out[arm] = hard
        out[arm + "_minus_soft"] = err
        d = {k: hard[k] - soft[k] for k in hard}
        V = soft["moment"] - soft["signal"]
        W = hard["moment"] - hard["signal"]
        innov = err["moment"] - err["signal"]
        d.update(paired_cos(K, Y, C))
        d.update(
            var_ratio=W / V,
            innovation=innov,
            twice_cov=W - V - innov,
            twice_cov_over_noise=(W - V - innov) / innov,
            twice_cov_path=hard["rollout"] - soft["rollout"] - err["rollout"],
            excess_share=(W - V) / W,
            noise_share_iid=innov / (innov + V),
        )
        out[arm + "_contrast"] = d
    out["recorded_minus_independent"] = {
        k: v - out["independent_contrast"][k] for k, v in out["recorded_contrast"].items()
    }
    return out


def main():
    for f in sorted(ROOT.glob("*.npz")):
        if f.stem.startswith("moments-"):
            ck = f.stem.split("-")[1]
            x = np.load(f)
            m = x["meta"]
            kl = x["kl"]
            fn = lambda g, m=m, ck=ck, kl=kl: opd(g, m, ck, kl)
        elif f.stem.startswith(("teacher-T", "r1-T")) and f.stem.endswith("-cdf"):
            x = np.load(f)
            m = x["meta"]
            fn = (lambda g, m=m: labels(g, m)) if f.stem.startswith("teacher") else (lambda g, m=m: r1(g, m))
        else:
            continue
        print("summarizing", f.name, flush=True)
        rows = summarize(fn, x["halves"])
        table(rows, f.stem)
        for q in rows:
            if q["metric"] in (
                "residual_fraction",
                "residual_to_group",
                "label_share",
                "D",
                "grpo_D",
                "var_ratio",
                "twice_cov_over_noise",
                "cos_batch",
            ):
                print(q["condition"], q["metric"], "{:.5g} [{:.5g}, {:.5g}]".format(q["value"], q["lo"], q["hi"]))


if __name__ == "__main__":
    main()
