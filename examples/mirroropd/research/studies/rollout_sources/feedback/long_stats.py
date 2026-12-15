# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Aggregate matched long trajectories by question. Directions are ascent on -RKL."""

import numpy as np
from stats import ROOT, block, cross, indices, means, pair_mean, summarize, table


def collect_arms(meta, checks):
    out = {}
    for b in ["initial", "current"]:
        for label in ["full", "soft", "head", "tail"] + ([] if b == "initial" else ["hard", "position"]):
            base = "full" if label == "tail" else label
            ix = indices(meta, base, b)
            components = [(ix, 1.0)]
            if label == "tail":
                components.append((indices(meta, "head", b), -1.0))
            o = sum(checks[i] * w for i, w in components)
            assert np.min(o[:, :, 0]) >= 0
            out[b + "_" + label] = (components, o)
    return out


def build(arms, G, normalization):
    # "token" averages after the sum, "answer" normalizes each response individually.
    directions = {}
    out = {}
    for name, (ix, o) in arms.items():
        n, k, _ = o.shape
        tau = means(o[:, :, 0].mean(1))
        w = np.ones((n, k))
        if normalization == "answer":
            if np.any(o[:, :, 0] == 0):
                continue
            w = 1 / o[:, :, 0]
            tau = np.ones_like(tau)
        w = w * 2048
        tok = o[:, :, 0].mean(1)
        out[name] = dict(
            mass=means(tok),
            loss=means(o[:, :, 1].mean(1)) / means(tok),
            q_ess_fraction=means(tok) ** 2 / means(tok**2),
            token_ess=means(tok) ** 2 / means(o[:, :, 2].mean(1)),
        )
        directions[name] = (ix, w, tau)

    def prod(a, b):
        i, x, tx = directions[a]
        j, y, ty = directions[b]
        K = sum(c * d * block(G, u, v) for u, c in i for v, d in j)
        return K * x[:, :, None, None] * y[None, None, :, :], tx * ty

    def dot(a, b):
        K, z = prod(a, b)
        Q = K.mean((1, 3))
        return dict(U=cross(Q) / z, batch=pair_mean(Q) / z, paired=means(Q.diagonal()) / z)

    mom = {}
    for name in directions:
        K, z = prod(name, name)
        Q = K.mean((1, 3))
        n, k = K.shape[:2]
        single = means(K.reshape(n * k, n * k).diagonal().reshape(n, k).mean(1)) / z
        group = means(Q.diagonal()) / z
        roll_x = (k * group - single) / (k - 1)
        signal = cross(Q) / z
        vroll = single - roll_x
        vq = roll_x - signal
        out[name].update(
            signal=signal,
            single=single,
            group=group,
            vroll=vroll,
            vq=vq,
            D=signal / single,
            D_group=signal / group,
            D16=signal / (signal + vq + vroll / 16),
            rollout_share=vroll / (single - signal),
            batch_norm=pair_mean(Q) ** 0.5 / np.sqrt(z),
        )
        mom[name] = dot(name, name)
    for base in ("initial_full", "current_full", "current_soft", "initial_head", "initial_tail"):
        if base not in directions:
            continue
        for name in directions:
            if name == base:
                continue
            A, B = mom[base], mom[name]
            C = dot(base, name)
            vals = {k + "_dist2": A[k] + B[k] - 2 * C[k] for k in A}
            vals.update(
                inner=C["U"],
                batch_cos=C["batch"] / np.sqrt(A["batch"] * B["batch"]),
                D_diff=out[name]["D"] - out[base]["D"],
                signal_diff=B["U"] - A["U"],
                roll_share_diff=out[name]["rollout_share"] - out[base]["rollout_share"],
            )
            out[base + "_vs_" + name] = vals

    def distance_difference(target, a, b):
        A, B = mom[a], mom[b]
        C, D = dot(a, target), dot(b, target)
        return {k + "_diff": A[k] - B[k] - 2 * (C[k] - D[k]) for k in A}

    for name in directions:
        if name.startswith("current_") and name != "current_full":
            out[name + "_minus_full_to_initial"] = distance_difference("initial_full", name, "current_full")
    out["soft_minus_position_to_initial"] = distance_difference("initial_full", "current_soft", "current_position")
    return out


def weights(obs, lengths, meta):
    # Metadata order: initial/full, current/full for each (question, rollout).
    n = len(lengths)
    cap = max(lengths)
    v = np.zeros((n, cap, 3), float)
    valid = np.arange(cap)[None, :] < lengths[:, None]
    v[valid] = obs.astype(float)
    cost = v[:, :, 0]
    cum = cost.cumsum(1)
    soft = np.exp(-(cum - cost) / 512) * valid
    hard = (cum <= 512) * valid
    cur = meta[:, 0] == "current"
    p = soft[cur].sum(0) / np.maximum(1, valid[cur].sum(0))
    position = p[None, :] * valid
    np.testing.assert_allclose(position[cur].sum(0), soft[cur].sum(0), rtol=1e-9)
    h = valid * (np.arange(cap)[None, :] < 512)
    return dict(
        full=valid * 1.0, head=h * 1.0, tail=1.0 * (valid & ~h), soft=soft, hard=hard * 1.0, position=position
    ), v


def occupancy(w, v, meta):
    base = meta[:, 0] == "initial"
    ref = w["full"][base]
    ref = ref / ref.sum()
    out = {}
    for b in ("initial", "current"):
        ii = meta[:, 0] == b
        for label, a in w.items():
            if b == "initial" and label not in ("soft", "full", "head", "tail"):
                continue
            m = a[ii] / a[ii].sum()
            d = m - ref
            n = len(set(meta[ii, 1]))
            q = d.reshape(n, -1, m.shape[-1]).sum(1)
            out[b + "_" + label] = dict(
                weight=a[ii].sum(),
                tail512=m[:, 512:].sum(),
                tail2048=m[:, 2048:].sum(),
                pos_tv=np.abs(d.sum(0)).sum() / 2,
                question_tv=np.abs(q.sum(1)).sum() / 2,
                joint_tv=np.abs(q).sum() / 2,
                rkl=(m * v[ii, :, 1]).sum(),
                cost=(m * v[ii, :, 0]).sum(),
                invalid_mass=(m * v[ii, :, 2]).sum(),
                answer_cap_share=(meta[ii, 6].astype(int) > m.shape[1]).mean(),
            )
    return out


def main():
    import csv

    x = np.load(ROOT / "long-n70-k2-L3072.npz")
    m = x["meta"]
    arms = collect_arms(m, x["checks"])
    y = m[m[:, 0] == "full"][:, [1, 2, 3, 7, 6, 4, 5]]
    w, v = weights(x["obs"], x["lengths"], y)
    occ = occupancy(w, v, y)
    with (ROOT / "long-occupancy.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", *next(iter(occ.values()))])
        writer.writeheader()
        for key, d in occ.items():
            writer.writerow(dict(condition=key, **d))
            np.testing.assert_allclose(d["weight"], arms[key][1][:, :, 0].sum(), rtol=1e-7)
            o = arms[key][1]
            np.testing.assert_allclose(d["rkl"], o[:, :, 1].sum() / d["weight"], rtol=1e-7)
    for kind in ["token", "answer"]:
        rows = summarize(lambda g, kind=kind: build(arms, g, kind), x["halves"])
        table(rows, "long-" + kind)
        for r in rows:
            if r["metric"] in ("D", "rollout_share", "U_diff", "batch_cos", "U_dist2") and (
                "_vs_" not in r["condition"] or r["condition"].startswith("initial_full_vs")
            ):
                print(kind, r["condition"], r["metric"], "{:.5g} [{:.5g} {:.5g}]".format(r["value"], r["lo"], r["hi"]))


if __name__ == "__main__":
    main()
