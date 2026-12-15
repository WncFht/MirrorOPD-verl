# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exactly integrated finite-state OPD with a shared nonlinear scalar. No sampled labels."""

import json

import numpy as np
from panel import ROOT
from scipy.optimize import brentq
from scipy.special import expit as sig

X0 = -0.4


def gate(x):
    return sig(8 * x * x)


def risk(z, t):
    # Bernoulli p=sig(z), q=sig(t). Only the less likely token has excess surprisal.
    return np.maximum(0.0, (sig(t) - sig(z)) * sig(abs(t)) * t)


def mass(c, n, R):
    r = -np.expm1(-c / R)
    return np.divide(-np.expm1(-n * c / R), r, out=np.full_like(r, float(n)), where=r > 1.0e-14)


def force(z, t, loss):
    if loss == "fkl":
        return sig(t) - sig(z)
    return sig(z) * sig(-z) * (t - z)


def field(x, beh, loss, L=128, R=None, marker=0, n=512, matched=False, prob=None):
    """G=P(first token 1). Two branches have identical response length."""
    p = gate(beh) if prob is None else prob
    g = 16 * x * force(8 * x * x, 8, loss)
    z0 = 3 * (x - 2 * x**3)
    z1 = 3 * x
    v = 3 * (1 - 6 * x * x) * force(z0, -3, loss)
    w = 3 * force(z1, 3, loss)
    h = 32 * x**3 * force(8 * x**4, 8, loss)
    if R is None:
        h0 = h * L if marker == 0 else 0.0
        h1 = h * L if marker == 1 else 0.0
        return (g + (1 - p) * (n * v + h0) + p * (n * w + h1)) / (1 + n + L)
    start = np.exp(-risk(8 * x * x, 8) / R)
    c = risk(8 * x**4, 8)
    ahead = np.exp(-L * c / R)
    M = mass(c, L, R)
    m0 = mass(risk(z0, -3), n, R)
    m1 = mass(risk(z1, 3), n, R)
    if marker == 0:
        a0, a1, d0, d1 = M, float(L), m0 * ahead, m1
    elif marker == 1:
        a0, a1, d0, d1 = float(L), M, m0, m1 * ahead
    else:
        a0, a1, d0, d1 = float(L), float(L), m0, m1
    if matched:
        a0 = a1 = (1 - p) * a0 + p * a1
        d0 = d1 = (1 - p) * d0 + p * d1
    F = (1 - p) * (d0 * v + (a0 * h if marker == 0 else 0)) + p * (d1 * w + (a1 * h if marker == 1 else 0))
    T = (1 - p) * (a0 + d0) + p * (a1 + d1)
    return (g + start * F) / (1 + start * T)


def brute(x, loss, L, marker, matched):
    branches = []
    for j in (0, 1):
        z = np.array(
            [8 * x * x] + [8 * x**4 if j == marker else 0.0] * L + ([3 * x] if j else [3 * (x - 2 * x**3)]) * 512
        )
        t = np.array([8.0] + [8.0 if j == marker else 0.0] * L + ([3.0] if j else [-3.0]) * 512)
        dz = np.array(
            [16 * x] + [32 * x**3 if j == marker else 0.0] * L + ([3.0] if j else [3 * (1 - 6 * x * x)]) * 512
        )
        q = np.array([sig(t), sig(-t)])
        p = np.array([sig(z), sig(-z)])
        u = np.maximum(-np.log(q) + (q * np.log(q)).sum(0), 0)
        c = np.maximum(((p - q) * u).sum(0), 0)
        w = np.exp(-(np.cumsum(c) - c) / 512)
        branches.append((w, force(z, t, loss) * dz))
    a, b = gate(x), 1 - gate(x)
    w0, v = branches[0]
    w1, y = branches[1]
    if matched:
        w0 = w1 = w0 * b + w1 * a
    return (b * (w0 @ v) + a * (w1 @ y)) / (b * w0.sum() + a * w1.sum())


def evolve(loss, mode="S", L=128, marker=0, eta=0.05, steps=1000, x0=X0, **kw):
    z = x = x0
    prob = None
    vals = {}
    for step in range(steps):
        if mode == "S":
            z = x
        elif mode == "S0":
            z = X0
        elif mode == "teacher":
            z = 1.0
        elif mode.startswith("ema"):
            alpha = float(mode[3:])
            z = alpha * z + (1 - alpha) * x
        elif mode.startswith("prob"):
            alpha = float(mode[4:])
            prob = alpha * (gate(x0) if prob is None else prob) + (1 - alpha) * gate(x)
        elif mode.startswith("refresh"):
            period = int(mode[7:])
            if step % period == 0:
                z = x
        elif mode == "switch":
            z = x if step < 480 else X0
        elif mode == "reverse":
            z = X0 if step < 480 else x
        else:
            raise ValueError(mode)
        g = field(x, z, loss, L=L, marker=marker, prob=prob, **kw)
        if step in (0, 4, 8, 16, 32, 64, 128, 256, 479, 480, 512, 640, 999):
            vals[step] = [float(x), float(g), float(gate(z) if prob is None else prob)]
        x += eta * g
    return dict(
        loss=loss, mode=mode, L=L, marker=marker, eta=eta, x0=x0, steps=steps, args=kw, final=float(x), trace=vals
    )


def roots(loss, L=128, marker=0, R=None, mode="S", matched=False):
    def f(x):
        b = x if mode == "S" else (X0 if mode == "S0" else 1.0)
        return field(x, b, loss, L, marker=marker, R=R, matched=matched)

    grid = np.linspace(-0.4, 0.999999, 40001)
    y = f(grid)
    ix = np.flatnonzero(y[:-1] * y[1:] <= 0)
    values = sorted({round(brentq(f, grid[i], grid[i + 1]), 10) for i in ix})
    return dict(
        loss=loss,
        L=L,
        mode=mode,
        marker=marker,
        R=R,
        matched=matched,
        roots=values,
        at_zero=float(f(0.0)),
        slope0=float((f(1.0e-6) - f(-1.0e-6)) / 2e-6),
        min_ratio=float(np.min(y / (1 - grid))),
    )


def run():
    results = []
    geometry = []
    for loss in ["fkl", "rkl"]:
        for j in [0, 1, 2]:
            for matched in [False, True]:
                for x in [-0.4, -0.1, 0.0, 0.2, 0.8, 0.999]:
                    np.testing.assert_allclose(
                        brute(x, loss, 128, j, matched), field(x, x, loss, R=512, marker=j, matched=matched), atol=2e-12
                    )
                geometry.append(roots(loss, marker=j, R=512, matched=matched))
                results.append(evolve(loss, marker=j, R=512, matched=matched))
            results.append(evolve(loss, marker=j))
        for mode in ["S", "S0", "teacher"]:
            geometry.append(roots(loss, mode=mode))
        for mode in [
            "S",
            "S0",
            "teacher",
            "switch",
            "reverse",
            "refresh4",
            "refresh8",
            "refresh16",
            "refresh32",
            "refresh64",
            "refresh128",
            "ema0.5",
            "ema0.8",
            "ema0.9",
            "ema0.95",
            "ema0.98",
            "ema0.995",
            "ema0.999",
        ]:
            results.append(evolve(loss, mode))
        for coeff in [0.5, 0.8, 0.9, 0.95, 0.98, 0.995, 0.999]:
            results.append(evolve(loss, "prob" + str(coeff)))
        for eta in [0.02, 0.1]:
            for mode in ["S", "S0", "teacher"]:
                results.append(evolve(loss, mode, eta=eta, steps=2500))
        for x in [0.01, 0.1, 0.15, 0.25]:
            results.append(evolve(loss, x0=x))
    for g in geometry:
        print(g)
    for r in results:
        if r["eta"] == 0.05 and r["x0"] == X0:
            print(r["loss"], r["mode"], r["marker"], r["args"], round(r["final"], 6))
    (ROOT / "flow.json").write_text(json.dumps(dict(geometry=geometry, results=results), indent=2) + "\n")


if __name__ == "__main__":
    run()
