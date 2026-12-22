# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact G x D x function tables over every frozen state, plus transitions and retention."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STEPS = [0, 16, 32, 64, 128, 240, 400, 560, 720, 880, 960]
METS = ["rkl", "fkl", "tv", "r_l1", "f_l1"]
ROLES = ["format", "discourse", "content"]


def dcode(base, cur):
    return np.where(base, np.where(cur, 2, 1), np.where(cur, 3, 0)).astype("i4")


def extract_old(folder):
    old = folder.parents[1] / "plateau_token_anatomy_3axis/results.json"
    if not old.exists():
        return
    panel = json.loads(old.read_bytes())
    all_rows = []
    for bank, v in panel.items():
        for tag, results in v["checkpoints"].items():
            for f in ["matrix_G_x_D_rkl", "matrix_G_x_D_fkl", "matrix_G_x_F", "matrix_D_rkl_x_F"]:
                for pair, metrics in results.get(f, {}).items():
                    all_rows.append(dict(bank=bank, tag=tag, axis=f, cell=pair, **metrics))
    pd.DataFrame(all_rows).to_csv(folder / "legacy_cross.csv", index=False)


def history(folder, family):
    keys = dict(np.load(folder / "keys.npz"))
    seq = keys["seq"]
    fam = keys["family"]
    weight = np.array([1 / (4 * (fam == k).sum() * length) for k, length in zip(fam, keys["length"], strict=True)])[seq]
    role = np.load(folder / "role.npy")[keys["token"]].astype("i4")
    q = keys["q"][seq].astype("i4")
    initial = np.load(folder / "initial.npy")
    old = {}
    rowset = []
    flows = []
    for j, step in enumerate(STEPS):
        v = initial if not step else np.load(folder / f"{family}-u{step:03}.npy")
        g = v["g"].astype("i4")
        raw = {m: np.ascontiguousarray(v[m], dtype="float64") for m in METS}
        for metric in ["rkl", "fkl"]:
            hi = v[metric] >= 0.5
            base = initial[metric] >= 0.5
            d = dcode(base, hi)
            if j:
                past, always, ever = old[metric]
            else:
                always = base.copy()
                ever = base.copy()
            always = always & hi
            again = (d == 2) & ~always
            emerging = (d == 3) & ~ever
            code = g * 4 + d
            settings = {"objective": family, "step": step, "axis": metric}
            combos = code * 3 + role
            n = len(g)

            def count(weights, labels=combos):
                return np.bincount(labels, weights=weights, minlength=60).reshape(5, 4, 3)

            counts = count(None)
            qcells = np.bincount(q * 60 + combos, minlength=30 * 60).reshape(30, 5, 4, 3)
            assert counts.sum() == n and counts[0, 2:].sum() == 0
            if metric == "rkl":
                assert counts[4, :2].sum() == 0
            else:
                assert counts[4, 2:].sum() == 0
            for mode, w in [("pooled", None), ("balanced", weight)]:
                extra = dict(**settings, weight=mode)
                values = {"mass": counts / n} if w is None else {"mass": count(w)}
                denom = n if w is None else 1
                for k, val in [(k, x) for k, x in raw.items()] + [
                    ("all_high", always),
                    ("reentered", again),
                    ("first_high", emerging),
                    ("same_top", v["top1_same"]),
                    ("initial_r", initial["rkl"]),
                    ("initial_f", initial["fkl"]),
                ]:
                    values[k] = count(val if w is None else val * w) / denom
                for k in ("rkl", "fkl"):
                    den = raw[k].sum() if w is None else raw[k] @ w
                    for title, flag in [("always", always), ("reentered", again)]:
                        values[title + "_" + k] = count(raw[k] * flag if w is None else raw[k] * flag * w) / den
                np.testing.assert_allclose(values["mass"].sum(), 1, atol=1e-7)
                np.testing.assert_allclose(
                    values["all_high"] + values["reentered"],
                    values["mass"] * (np.arange(4)[None, :, None] == 2),
                    atol=1e-8,
                )
                for role_id, role_name in enumerate([*ROLES, "all"]):

                    def choose(table, role_id=role_id):
                        return table[..., role_id] if role_id < 3 else table.sum(-1)

                    c = choose(counts)
                    support = (choose(qcells) > 0).sum(0)
                    val = {k: choose(x) for k, x in values.items()}
                    for a, b in np.ndindex(5, 4):
                        mass = val["mass"][a, b]
                        r = dict(**extra, G=a, D=b, role=role_name, n=c[a, b], questions=support[a, b], mass=mass)
                        for k in METS:
                            r[k + "_share"] = val[k][a, b] / values[k].sum()
                        for k in METS + ["same_top", "initial_r", "initial_f"]:
                            r[k + "_mean"] = val[k][a, b] / mass if mass else np.nan
                        for k in [
                            "all_high",
                            "reentered",
                            "first_high",
                            "always_rkl",
                            "reentered_rkl",
                            "always_fkl",
                            "reentered_fkl",
                        ]:
                            r[k] = val[k][a, b]
                        rowset.append(r)
                if j:
                    pair = past * 20 + code
                    tab = np.bincount(pair, weights=w, minlength=400).reshape(20, 20) / denom
                    z = np.bincount(pair, weights=raw[metric] if w is None else raw[metric] * w, minlength=400).reshape(
                        20, 20
                    )
                    z /= z.sum()
                    np.testing.assert_allclose(tab.sum(0), values["mass"].sum(-1).ravel(), atol=1e-8)
                    for left, right in zip(*np.nonzero(tab), strict=True):
                        flows.append(
                            dict(
                                **extra,
                                previous=STEPS[j - 1],
                                from_g=left // 4,
                                from_d=left % 4,
                                to_g=right // 4,
                                to_d=right % 4,
                                mass=tab[left, right],
                                given_from=tab[left, right] / tab[left].sum(),
                                given_to=tab[left, right] / tab[:, right].sum(),
                                loss_share=z[left, right],
                            )
                        )
            old[metric] = code, always, ever | hi
        print(family, step, flush=True)
    groups = pd.DataFrame(rowset)
    assert len(groups) == 11 * 2 * 2 * 4 * 20
    return groups, pd.DataFrame(flows)


def main(root):
    extract_old(root)
    chunks = [history(root, f) for f in ["rkl", "fkl"]]
    for i, path in enumerate(["geometry_cross.csv", "geometry_flows.csv"]):
        pd.concat([t[i] for t in chunks], ignore_index=True).round(10).to_csv(root / path, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    main(p.parse_args().folder)
