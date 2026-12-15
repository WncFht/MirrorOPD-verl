# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Finite, fully enumerated checks. No trainable LM or quadratic approximation."""

import json
from itertools import product
from math import comb

import numpy as np
from panel import ROOT
from scipy.special import expit, rel_entr, softmax


def weights(p, G):
    k = np.arange(1, G, dtype=float)
    b = np.array([comb(G, int(j)) * p**j * (1 - p) ** (G - j) for j in k])
    h = np.sqrt(k * (G - k)) / G
    return b, h, k


def binary(p, G=16):
    b, h, k = weights(p, G)
    gamma = h @ b
    return dict(
        p=p,
        mean_grpo=gamma,
        mean_vanilla=p * (1 - p),
        mean_sft=1 - p,
        scale_to_success_sft=gamma / (1 - p),
        nonzero=b.sum(),
        group_variance=(h * h) @ b - gamma**2,
        second_moment=(h * h) @ b,
        CS_bound=(1 - 1 / G) * p * (1 - p),
    )


def enumeration(G=5):
    # A deliberately non-isotropic policy with action scores in R^3.
    p = np.array([0.12, 0.28, 0.60])
    reward = np.array([1.0, 1.0, 0.0])
    S = np.eye(3) - p
    pos = p @ reward
    m1 = (p * reward) @ S / pos
    m0 = (p * (1 - reward)) @ S / (1 - pos)
    var1 = (p * reward) @ np.square(S - m1).sum(1) / pos
    var0 = (p * (1 - reward)) @ np.square(S - m0).sum(1) / (1 - pos)
    b, h, k = weights(pos, G)
    expected = (b @ h) * (m1 - m0)
    variance = (b @ (h * h) - (b @ h) ** 2) * np.sum((m1 - m0) ** 2)
    variance += b @ ((1 - k / G) * var1 + k / G * var0) / G
    eu = np.zeros(3)
    second = 0.0
    residual = 0.0
    raw = 0.0
    for sample in product(range(len(p)), repeat=G):
        y = np.array(sample)
        s = S[y]
        r = reward[y]
        mass = p[y].prod()
        a = (r - r.mean()) / r.std() if r.std() > 0 else r - r.mean()
        g = (a @ s) / G
        d = s - s.mean(0)
        assert np.allclose(g, (a @ d) / G)
        assert g @ g <= (d * d).sum() / G + 1e-12
        eu += mass * g
        second += mass * (g @ g)
        raw += mass * (s * s).sum() / G
        residual += mass * (d * d).sum() / G
    np.testing.assert_allclose(eu, expected, atol=1e-13)
    np.testing.assert_allclose(variance, second - eu @ eu, atol=1e-13)
    np.testing.assert_allclose(residual / raw, 1 - 1 / G)
    return dict(groups=3**G, mean=eu.tolist(), variance=variance, residual_share=residual / raw)


def razor():
    # With p1>p2>0 and binary rewards (1,1,0), z1-z2 strictly increases.
    p0 = np.array([0.4, 0.1, 0.5])
    R = np.array([1.0, 1.0, 0.0])
    z = np.log(p0)
    saved = []
    for step in range(100001):
        p = softmax(z)
        if step in (0, 1, 10, 100, 1000, 10000, 100000):
            saved.append(dict(step=step, p=p.tolist(), reward=p @ R, kl=rel_entr(p, p0).sum()))
        z += 0.5 * p * (R - p @ R)
    pstar = p0 * R / (p0 @ R)
    assert p[0] > 0.99 and p @ R > 0.9999
    # Exact EM on the closure of a product Bernoulli family with R = U or V.
    u0, v0 = 0.6, 0.3
    u, v = u0, v0
    for _ in range(1000):
        Z = 1 - (1 - u) * (1 - v)
        u, v = u / Z, v / Z
    np.testing.assert_allclose([u, v], [1.0, v0 / u0])
    kl_extra = rel_entr([v, 1 - v], [v0, 1 - v0]).sum()
    # Failures in the summable-error claim, including a full-support
    # trajectory with binary reward on three actions.
    c = np.array([0.6, 0.4])
    q = pstar[:2]
    errs = []
    for j in range(1, 50):
        pn = c * (1 - 2.0 ** (-j))
        errs.append(float(rel_entr(q, pn).sum()))
        q = pn / pn.sum()
    return dict(
        ordinary_pg=saved,
        nearest=pstar.tolist(),
        minimum_kl=rel_entr(pstar, p0).sum(),
        exact_product_em=[u, v],
        product_kl_excess=kl_extra,
        inexact_total_kl_error=sum(errs),
        inexact_initial_posterior=pstar[:2].tolist(),
        inexact_limit=c.tolist(),
    )


def autoregressive():
    # One shared scalar logit. The first teacher action controls the next target.
    # At theta=0 both student conditionals are 1/2. Symmetric binary teacher.
    results = []
    for feedback in (0.0, 0.1, 0.5, 0.9, 1.0):
        first = []
        second = []
        prob = []
        for a, b in product([0, 1], repeat=2):
            q = feedback if a else 1 - feedback
            first.append(q - 0.5)
            second.append(a - 0.5 + b - q)
            prob.append(0.5 * (q if b else 1 - q))
        soft = np.array(first)
        eps = np.array(second)
        pr = np.array(prob)
        assert np.isclose(pr @ eps, 0.0)
        result = dict(
            prob_copy=feedback,
            soft_variance=pr @ (soft**2),
            innovation=pr @ (eps**2),
            twice_cov=2 * (pr @ (soft * eps)),
            hard_variance=pr @ ((soft + eps) ** 2),
        )
        assert np.isclose(result["hard_variance"], feedback)
        results.append(result)
    return results


def interference():
    t = binary(0.5)
    # Two independently sampled prompts, each reward reads the same scalar.
    step = 0.4
    up = expit(step * t["mean_grpo"])
    return dict(
        abs_cross_mean=t["mean_grpo"] ** 2,
        normalized_update_cosine=[1, -1],
        reward_after_aligned=up,
        reward_after_opposed=1 - up,
        sft_bound_reversal=binary(0.9),
        uniform_sparse_tail=lambda_tail(10000),
    )


def lambda_tail(d):
    return dict(dimension=d, prob_abs_inner_ge_half=1 / d, aligned_support=1.0)


def sparse_coverage():
    # Only a rare state has a distinct conditional. Its logit is independent of the gate.
    # Distribution-level OPD visits the state even if no minibatch observed it.
    vals = []
    for rate in (1e-2, 1e-4, 1e-6):
        for factor in [rate, 0.9]:
            z = 0.0
            q = 0.98
            for _ in range(1000):
                z += 0.2 * factor * (q - expit(z))
            vals.append(
                dict(gate=rate, exposure=factor, final_conditional=expit(z), no_visit_probability=(1 - factor) ** 1000)
            )
    return vals


if __name__ == "__main__":
    results = dict(
        enumeration=enumeration(),
        razor=razor(),
        grpo=[binary(p) for p in [0.001, 0.01, 0.1, 0.2, 0.5, 0.8, 0.9, 0.99, 0.999]],
        interference=interference(),
        sft_covariance=autoregressive(),
        exposure=sparse_coverage(),
    )
    s = json.dumps(results, indent=2)
    (ROOT / "exact.json").write_text(s + "\n")
    print(s)
