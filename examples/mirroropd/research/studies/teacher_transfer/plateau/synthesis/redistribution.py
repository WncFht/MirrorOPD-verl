# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Estimate squared question-level drift between windows with cross-slot products."""

import numpy as np
import pandas as pd
from curves import arr, blocks, math, out
from process import rows


def drift():
    r = []
    for p, arms, windows in [
        ("qwen3", ["rkl", "fkl"], [(160, 320), (320, 960), (640, 960)]),
        ("novR", ["J", "P"], [(240, 480)]),
    ]:
        bank = {}
        for task, m, n, f in blocks(p):
            if p == "qwen3" and "-full-b256-r16-u" not in m:
                continue
            if p == "novR" and not m[1:].isdigit():
                continue
            arm = m.split("-")[1] if p == "qwen3" else m[0]
            u = int(m.split("-u")[-1] if p == "qwen3" else m[1:])
            stop = arr(f, "reason", n) == "stop"
            y = arr(f, "original", n).astype(int)
            for b in (8, 24):
                done = stop * (arr(f, "length", n) <= 1024 * b)
                bank[task, arm, u, b] = np.stack([done * y, done * (1 - y), 1 - done], axis=2)
        for arm in arms:
            for earlier, h in windows:
                for b in (8, 24):
                    parts = []
                    for task in math[:3]:

                        def window(anchor, task=task, arm=arm, b=b, p=p, bank=bank):
                            dates = (
                                range(anchor - 144, anchor + 1, 16)
                                if p == "qwen3"
                                else range(anchor - 96, anchor + 1, 48)
                            )
                            return np.mean([bank[task, arm, u, b] for u in dates], axis=0)

                        d = window(h) - window(earlier)
                        n = d.shape[1]
                        v = (np.square(d.sum(1)) - np.square(d).sum(1)) / (n * (n - 1))
                        assert np.allclose(d.sum(2), 0)
                        parts.append(np.column_stack([d.mean(1) * 100, v * 10000]))
                    for a in rows(p, parts, ["success", "wrong", "other", "sq_success", "sq_wrong", "sq_other"]):
                        r.append(dict(model=arm, first=earlier, second=h, cap=b, **a))
    pd.DataFrame(r).to_csv(out / "drift.csv", index=False)


if __name__ == "__main__":
    drift()
