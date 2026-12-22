# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytic checks on finite trees, no optimization or language model calls."""

import numpy as np


def check_tree(rng):
    # All leaves, one prompt, three actions per stage. The covector is centered conditional on the prefix.
    index = np.indices((3, 3, 3)).reshape(3, -1).T
    p, q = rng.dirichlet(np.full(27, 2.0), size=2)
    y = rng.integers(2, size=27)
    advantage = y - p @ y
    value = advantage
    var = p @ value**2
    gap = (q - p) @ y
    score = rng.normal(size=(27, 5))
    score -= p @ score
    h = rng.normal(size=(5, 5))
    m = h.T @ h

    def inner(a, b):
        return p @ (a * b)

    def kernel(b):
        return score @ m @ score.T @ (p * b)

    w = q / p - 1
    increment = np.zeros((3, len(p)))
    prev = np.ones(len(p))
    penalty = 0
    signal = np.zeros_like(w)
    for depth in range(3):
        prefix = index[:, : depth + 1]
        match = np.all(prefix[:, None, :] == prefix[None, :, :], axis=2)
        now = (match @ q) / (match @ p)
        increment[depth] = now / prev - 1
        signal += prev * increment[depth]
        penalty += p @ (((prev - 1) * increment[depth]) ** 2)
        prev = now
    np.testing.assert_allclose(signal, w, atol=1e-11)
    diff = increment.sum(0) - w
    ka = kernel(value)
    lam = inner(ka, value) / var
    residual = w - gap * value / var
    np.testing.assert_allclose(inner(diff, diff), penalty, atol=1e-10)
    rate = inner(value, kernel(increment.sum(0)))
    rhs = lam * gap + inner(ka - lam * value, residual) + inner(ka, diff)
    np.testing.assert_allclose(rate, rhs, atol=1e-10)
    bound = np.sqrt(inner(ka - lam * value, ka - lam * value) * inner(residual, residual)) + np.sqrt(
        inner(ka, ka) * penalty
    )
    assert abs(rate - lam * gap) <= bound + 1e-9
    # A zero mean local log-probability movement has a normalized exponential path.
    v = kernel(increment.sum(0))

    def task(t):
        z = p * np.exp(t * v)
        return (z @ y) / z.sum()

    eps = 1e-5 / max(1, np.abs(v).max())
    np.testing.assert_allclose((task(eps) - task(-eps)) / (2 * eps), rate, atol=1e-7)
    return abs(rate - rhs)


def check_tilt(rng):
    index = np.indices((3, 3, 3)).reshape(3, -1).T
    p = rng.dirichlet(np.full(27, 2.0))
    y = rng.integers(2, size=len(p))
    s = p @ y
    c = np.exp(rng.uniform(-5, 5))
    q = p * (1 + c * y) / (1 + c * s)
    old = np.full(len(p), s)
    w = np.ones(len(p))
    var = fkl = sft = theory = 0.0
    for depth in range(1, 4):
        a = index[:, :depth]
        match = (a[:, None, :] == a[None, :, :]).all(axis=2)
        now = (match @ (p * y)) / (match @ p)
        ratio = (match @ q) / (match @ p)
        z = ratio / w - 1
        innovation = now - old
        fkl += p @ (z * y)
        sft += p @ (w * z * y)
        var += p @ (innovation**2)
        theory += p @ (c * innovation**2 / (1 + c * old))
        old, w = now, ratio
    assert np.isclose(var, s * (1 - s)) and np.isclose(fkl, theory)
    assert np.isclose(sft, q @ y - s) and np.isclose(sft, c * var / (1 + c * s))
    assert fkl >= c / (1 + c) * var - 1e-10
    return abs(fkl - theory)


def one_step():
    p = np.ones(3) / 3
    jac = np.array([[1.0, 5.0], [2.0, -4.0], [-3.0, -1.0]])
    results = []
    for e in [0.01, 0.1, 1.0]:
        s = jac * [1, e]
        for q in [np.array([0.5, 0.4, 0.1]), np.array([0.5, 0.1, 0.4])]:
            f = q - p
            r = p * (np.log(q / p) - p @ np.log(q / p))
            results.append([e, q[1], p[0] * s[0] @ (s.T @ f), p[0] * s[0] @ (s.T @ r)])
    assert results[2][2] > 0 and results[3][2] < 0 and results[2][3] > 0 and results[3][3] < 0
    return results


def check_path(rng):
    # Full-support 3x3x3 tree. Differentiate closed forms at a nonzero time.
    index = np.indices((3, 3, 3)).reshape(3, -1).T
    p, q = rng.dirichlet(np.full(27, 2.0), size=2)
    y = rng.integers(2, size=27)

    def conditionals(prob):
        rows = []
        prefix = np.ones_like(prob)
        for depth in range(1, 4):
            a = index[:, :depth]
            mass = (a[:, None, :] == a[None, :, :]).all(axis=2) @ prob
            rows.append(mass / prefix)
            prefix = mass
        return np.array(rows)

    def center(g, prob):
        ans = g.copy()
        for t in range(3):
            a = index[:, :t]
            match = (a[:, None, :] == a[None, :, :]).all(axis=2)
            ans[t] -= (match @ (g[t] * prob)) / (match @ prob)
        return ans

    p0 = conditionals(p)
    teacher = conditionals(q)

    def curve(u, target):
        e = np.exp(-u)
        if target == "sft":
            return e * p + (1 - e) * q
        if target == "f":
            return (e * p0 + (1 - e) * teacher).prod(0)
        logits = e * np.log(p0) + (1 - e) * np.log(teacher)
        prob = np.ones(27)
        for t in range(3):
            a = index[:, : t + 1]
            marg = (a[:, None, :] == a[None, :, :]).all(axis=2) @ p
            b = index[:, :t]
            match = (b[:, None, :] == b[None, :, :]).all(axis=2)
            unnorm = np.exp(logits[t])
            prob *= unnorm / (match @ (unnorm * p / marg))
        return prob

    u = rng.uniform(0.01, 2)
    errors = []
    for tag in ["sft", "f", "r"]:
        at = curve(u, tag)
        assert np.isclose(at.sum(), 1)
        ratio = teacher / conditionals(at)
        b = {"sft": q / at - 1, "f": (ratio - 1).sum(0), "r": center(np.log(ratio), at).sum(0)}[tag]
        h = 1e-5
        finite = (curve(u + h, tag) - curve(u - h, tag)) / (2 * h)
        errors.append(np.abs(finite - at * b).max())
        assert np.isclose(finite @ y, at @ (b * y), atol=1e-8)
    first = sum(((teacher[i] / p0[i] - 1) * p) @ y for i in range(3))
    assert np.isclose(first, sum(((p0 + (teacher - p0) * np.eye(3)[:, i, None]).prod(0) - p) @ y for i in range(3)))
    assert max(errors) < 1e-8
    return max(errors)


if __name__ == "__main__":
    rng = np.random.default_rng(20261216)
    print("Maximum decomposition error", max(check_tree(rng) for _ in range(300)))
    print("Maximum tilt error", max(check_tilt(rng) for _ in range(300)))
    print("epsilon, q2, slope under SFT/FKL, slope under RKL")
    for row in one_step():
        print(*row)
    print("Maximum finite-time path derivative error", max(check_path(rng) for _ in range(300)))
