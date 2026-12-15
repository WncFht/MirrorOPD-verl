# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
from long_stats import build, collect_arms, weights
from numpy.testing import assert_allclose


def test_long():
    rng = np.random.default_rng(2612)
    meta = np.array(
        [
            (a, b, i, j)
            for b in ["initial", "current"]
            for a in ["full", "head", "soft", "position", "hard"]
            for i in range(9)
            for j in range(2)
        ]
    )
    rng.shuffle(meta)
    g = rng.normal(size=(len(meta), 30)) * 0.05
    w = rng.uniform(1, 2, len(meta))
    w[meta[:, 0] == "full"] += 2
    arms = collect_arms(meta, np.column_stack([w, w, w]))
    for mode in ["token", "answer"]:
        report = build(arms, g @ g.T, mode)
        for j in range(10):
            mask = np.arange(9) != j - 1

            def get(key, mask=mask, mode=mode):
                ix, c = arms[key]
                x = sum(g[i] * a for i, a in ix)[mask] * 2048
                count = c[mask, :, 0]
                if mode == "answer":
                    return x / count[:, :, None]
                return x / count.mean()

            def us(v):
                z = v.mean(1)
                h = z @ z.T
                return (h.sum() - h.trace()) / (len(z) * (len(z) - 1))

            x, y, z = [get(a) for a in ["initial_full", "current_full", "current_soft"]]
            assert_allclose(report["initial_full"]["D"][j], us(x) / np.square(x).sum(2).mean())
            assert_allclose(report["initial_full_vs_current_full"]["U_dist2"][j], us(x - y))
            assert_allclose(report["current_soft_minus_full_to_initial"]["U_diff"][j], us(x - z) - us(x - y))
            if mode == "token":
                assert_allclose(report["initial_tail"]["signal"][j], us(get("initial_tail")))


def test_weights():
    lengths = np.array([1, 4, 3, 5])
    obs = np.ones((lengths.sum(), 3)) * 256
    meta = np.array([["initial"], ["current"]] * 2)
    w, _ = weights(obs, lengths, meta)
    assert_allclose(w["soft"][1, :4], np.exp(-np.arange(4) / 2))
    assert_allclose(w["hard"][1, :4], [1, 1, 0, 0])
    assert_allclose((w["position"] - w["soft"])[1::2].sum(0), 0)
