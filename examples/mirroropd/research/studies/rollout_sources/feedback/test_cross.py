# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
from cross_stats import BANKS, calibrated, decomposition, estimates, fit_margins, masks, summarize
from numpy.testing import assert_allclose


def test_identical_sources():
    n, k = 5, 2
    rng = np.random.default_rng(918)
    lengths = np.arange(2001, 2011)
    z = rng.uniform(size=(n * k, lengths.max(), 3, 5))
    z[:, :, 1, :] = z[:, :, 0, :] - 0.015
    z[:, :, 2, :] = z[:, :, 0, :] - 0.021
    meta = np.zeros((n * k, 8))
    meta[:, 6] = lengths
    rows, _ = summarize({b: (meta, lengths, z) for b in BANKS}, n, k, False)
    for r in rows:
        if r["measure"] in ("interaction", "drift_new", "drift_old", "gain_minus_initial", "gain_contrast"):
            assert_allclose([r["value"], r["lo"], r["hi"]], 0, atol=2.0e-12)
        if r["measure"] == "net" and r["arm"] == "full" and r["source"] == "320-480":
            assert_allclose(r["value"], 0.021)
    d = decomposition(0.3, 0.26, 0.34, 0.32)
    assert_allclose([d["old_gain"], d["drift_new"], d["net"], d["interaction"]], [0.04, 0.06, -0.02, 0.02])


def test_refit():
    rng = np.random.default_rng(130)
    n, k = 7, 2
    lengths = rng.integers(4, 15, n * k)
    z = rng.uniform(size=(n * k, lengths.max(), 3, 5)) * 250
    w = masks(lengths, z[:, :, 0, 3])
    z[np.logical_not(w["full"])] = 0
    refit = calibrated(w["full"], w["soft"], z, k)
    simple = estimates(w["soft"], z, k)
    for j in range(-1, n):
        keep = np.arange(n * k) // k != j
        m = w["full"][keep]
        v = w["soft"][keep]
        profile = m * (v.sum(0) / np.maximum(1, m.sum(0)))
        product = fit_margins(v, m)
        assert_allclose(product[~m], 0)
        for dim in [0, 1]:
            assert_allclose(product.sum(dim), v.sum(dim), atol=2.0e-8)
        for arr, weights in [(simple, v), (refit["position"], profile), (refit["both"], product)]:
            direct = (z[keep] * weights[:, :, None, None]).sum((0, 1)) / weights.sum()
            assert_allclose(arr[j + 1], direct)
