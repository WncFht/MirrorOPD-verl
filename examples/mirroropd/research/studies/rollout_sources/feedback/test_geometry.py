# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the necessary conditions on known centered and uncentered vectors."""

import numpy as np
from geometry import necessary


def test_unknown_mean():
    rng = np.random.default_rng(496)
    mean = rng.normal(size=(30, 1, 40))
    eps = rng.normal(size=(30, 16, 40))
    y = mean + eps
    d = necessary(y @ y.transpose(0, 2, 1))
    eta = np.linalg.norm(eps, axis=-1).max(1) / np.linalg.norm(mean, axis=-1).ravel()
    np.testing.assert_array_less(d["eta_min"], eta)
    np.testing.assert_array_less(d["eta_angular"], eta)


def test_weak_coupling():
    g = 16
    rng = np.random.default_rng(224)
    for gamma in (-0.04, 0, 0.0624):
        e = np.linalg.cholesky(np.eye(g) * (1 - gamma) + gamma)
        for eta in (0.02, 0.35, 1.0, 4.0, 7.0):
            for v in (rng.normal(size=g), -e.mean(0)):
                y = v / np.linalg.norm(v) + eta * e
                d = necessary(y @ y.T)
                assert d["eta_min"] <= d["eta_weak"] + 1.0e-9
                assert d["eta_weak"] <= eta + 1.0e-9
                assert d["gamma_min"] <= abs(gamma) + 1.0e-9
                assert d["norm_spread_min"] <= 1.0 + 1.0e-9
    assert necessary(np.diag(np.arange(1, g + 1)))["gamma_min"] > 1 / g
    np.testing.assert_allclose(necessary(np.eye(g))["residual"], 15 / 16)
    assert necessary(np.eye(g))["eta_weak"] > 1
