# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Summarize matched checkpoint panels. Conditional errors use delete-one-question jackknife."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def jackknife(ss, xy):
    """Mean first-order change of omitted question at unit update norm; re-fit on delete-one."""
    n = len(ss)

    def gain(keep):
        x = ss[np.ix_(keep, keep)]
        y = xy[np.ix_(keep, keep)]
        norm2 = x.sum() - x.sum(1) - x.sum(0) + x.diagonal()
        valid = norm2 > 1e-12
        if not valid.any():
            return np.nan
        return ((y.sum(0) - y.diagonal())[valid] / np.sqrt(norm2[valid])).mean()

    ids = np.arange(n)
    effect = gain(ids)
    omit = np.array([gain(ids[ids != j]) for j in ids])
    se = np.std(omit) * np.sqrt(n - 1)
    return effect, se


def summarize(args):
    folder = args.folder
    runs = sorted(folder.glob("*.json"))
    assert len(runs) == args.expected
    panels = {}
    for p in runs:
        r = json.loads(p.read_text())
        for bank, b in r["banks"].items():
            panels.setdefault(bank, {})[r["run"]] = b
    effects = []
    transitions = []
    all_stats = []
    all_transfer = []
    for bank, meta in panels.items():
        assert len(meta) == args.expected and len({v["sha256"] for v in meta.values()}) == 1
        all_arrays = {}
        for model, desc in sorted(meta.items()):
            prefix = folder / f"{model}_{bank}"
            a = dict(np.load(prefix.with_suffix(".npz")))
            assert len(a["q"]) == desc["tokens"]
            all_arrays[model] = a
            all_stats.append(pd.read_csv(prefix.with_suffix(".stats.csv")))
            all_transfer.append(pd.read_csv(prefix.with_suffix(".transfer.csv")))
            with np.load(prefix.with_suffix(".gram.npz")) as info:
                gram = info["gram"]
                groups = info["groups"].tolist()
            assert np.allclose(gram, gram.transpose(1, 0, 4, 5, 2, 3), rtol=1e-5, atol=1e-5)
            for j, target in enumerate(("R", "F")):
                for k, group in enumerate(groups):
                    for i, direction in enumerate(("R", "F")):
                        ss = gram[i, i, :, k, :, k]
                        xy = gram[i, j, :, k, :, 0]
                        if np.count_nonzero(ss.diagonal() > 1e-12) < 3:
                            continue
                        gain, se = jackknife(ss, xy)
                        effects.append(
                            dict(
                                bank=bank,
                                model=model,
                                direction=direction,
                                target=target,
                                group=group,
                                source_questions=int((ss.diagonal() > 1e-12).sum()),
                                unit_gain=gain,
                                jackknife_se=se,
                                lo=gain - 1.96 * se,
                                hi=gain + 1.96 * se,
                            )
                        )
        for loss in ["rkl", "fkl", "S7", "C7", "S4"]:
            series = sorted([m for m in meta if m.startswith(loss + "-")], key=lambda t: int(t.split("-")[-1]))
            if len(series) < 2:
                continue
            for before, after in zip(series, series[1:], strict=False):
                x = all_arrays[before]
                y = all_arrays[after]
                for k in ("q", "position", "token", "role", "sampled"):
                    assert np.array_equal(x[k], y[k])
                for g in range(5):
                    for d in range(4):
                        pick = (x["geometry"] == g) & (x["D_R"] == d)
                        if not pick.any():
                            continue
                        start = x["rkl"][pick]
                        end = y["rkl"][pick]
                        transitions.append(
                            dict(
                                bank=bank,
                                before=before,
                                after=after,
                                group=f"G{g}_D{d}",
                                n=int(pick.sum()),
                                questions=len(np.unique(x["q"][pick])),
                                mean_rkl_start=start.mean(),
                                mean_rkl_end=end.mean(),
                                mean_fkl_start=x["fkl"][pick].mean(),
                                mean_fkl_end=y["fkl"][pick].mean(),
                                improved_fraction=(end < start).mean(),
                                end_below_half=(end < 0.5).mean(),
                                end_aligned=(y["geometry"][pick] == 0).mean(),
                                end_D2=(y["D_R"][pick] == 2).mean(),
                            )
                        )
    for k, table in [
        ("groups", pd.concat(all_stats)),
        ("transfer", pd.concat(all_transfer)),
        ("effects", pd.DataFrame(effects)),
        ("transitions", pd.DataFrame(transitions)),
    ]:
        print(k, len(table), flush=True)
        table.to_csv(folder / f"{k}.csv", index=False)
    print("Panels checked:", {bank: next(iter(meta.values()))["tokens"] for bank, meta in panels.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--expected", type=int, default=8)
    summarize(parser.parse_args())
