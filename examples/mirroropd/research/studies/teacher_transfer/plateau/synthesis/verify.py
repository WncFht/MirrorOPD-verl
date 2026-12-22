# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the numerical release, panel definitions, source labels and key identities."""

import numpy as np
import pandas as pd
from curves import inp, out


def main():
    t = pd.read_csv(out / "tasks.csv.gz").query("rule=='strict'")
    orig = t[t.cap == 2]
    assert orig.answers.sum() == 2543639
    assert orig[["panel", "model"]].drop_duplicates().shape[0] == 669
    assert not t.duplicated(["panel", "task", "model", "cap"]).any()
    assert np.allclose(t.avg, t.p1)
    assert np.allclose(t.avg + t.wrong, t.stop, atol=1e-6)
    ks = [1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32]
    for k in ks:
        assert t["p" + str(k)].notna().equals(t.n >= k)
        assert np.allclose(t.loc[t.n == k, "first" + str(k)], t.loc[t.n == k, "avg"])
    assert t[["p" + str(k) for k in ks]].diff(axis=1).min().min() > -1e-5
    assert t.sort_values("cap").groupby(["panel", "task", "model"]).avg.diff().min() > -1e-5
    q = pd.read_csv(inp / "qmap.csv").set_index("key")
    m = pd.read_csv(inp / "sources.csv").query("series=='qwen3'").set_index("model")
    assert q.model.nunique() == 98 and q.loc["R", "model"] == q.loc["oldR", "model"]
    for alias, src in [("R", "rkl-full-b256-r16"), ("F", "fkl-full-b256-r16"), ("oldF", "forward-kl-full")]:
        assert q.loc[alias, "model"] == m.loc["qwen4bi-" + src + "-u160", "modelsha"]
    x = pd.read_csv(out / "invariance.csv")
    assert np.allclose(x.gap, x.timing + x.single)
    assert np.allclose(x.timing, x.effect * x.joint_success / 100)
    y = pd.read_csv(out / "contrasts.csv")
    z = y[y.metric.eq("avg")].copy()
    z["cap"] = pd.to_numeric(z.cap, errors="coerce")
    key = ["panel", "group", "contrast", "cap"]
    joint = x.merge(z, on=key, validate="one_to_one")
    assert len(joint) == len(x)
    assert np.allclose(joint.gap_x, joint.gap_y, atol=1e-6)
    r = pd.read_csv(out / "simultaneous.csv")
    assert r.shape[0] == 96 and r[r.family_low > 0].model.tolist() == ["C7"]
    drift = pd.read_csv(out / "drift.csv")
    v = drift.query("second==960 and first==320 and cap==24 and metric=='success'").set_index("model")
    for a in ["rkl", "fkl"]:
        est = z.query(
            "panel=='qwen3' and group=='Math3' and cap==24 and contrast==@tag",
            local_dict={"tag": a + "960 vs " + a + "320"},
        ).gap.item()
        assert np.isclose(est, v.loc[a, "est"])
    print("Verified 669 evaluation entries, 2543639 answers, clocks, timing identities and method labels.")


if __name__ == "__main__":
    main()
