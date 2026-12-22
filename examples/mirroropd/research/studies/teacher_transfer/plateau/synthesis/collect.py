# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Build numeric input tables from the historical records and the cached prefix regrades."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson
import pandas as pd

out = Path(os.environ.get("OPD_STUDY_DIR", Path(__file__).resolve().parents[1])) / "input"
base = Path(os.environ.get("OPD_WORKSPACE", "../../../.."))
audit = Path(os.environ.get("OPD_AUDIT_DIR", "/tmp/opd_full/extract"))
qmap = pd.read_csv(out / "qmap.csv")


def archive(path):
    return orjson.loads((audit / (hashlib.sha256(orjson.dumps(path)).hexdigest() + ".json")).read_bytes())


def getq(r):
    p = base / r.source
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == r.sha256, r.key
    index = orjson.loads(p.with_name("inputs.json").read_bytes())
    assert index["inputs"]["model"] == r.model
    proto = index["protocols"]["math"]
    assert (proto["temperature"], proto["top_p"], proto["max_new_tokens"]) == (1, 0.95, 24576)
    assert r.question_panel.startswith(index["inputs"]["questions"][:64])
    rawrows = [
        (a["dataset"], a["source_id"], a["sample_index"], a["response_tokens"], a["finish_reason"], a["score"])
        for a in map(orjson.loads, raw.splitlines())
        if a["dataset"] in ["AMC23", "MATH-500", "AIME24", "AIME25", "AIME26"]
    ]
    z = pd.read_csv(Path(os.environ.get("OPD_REGRADES", "/tmp/opd_sched/scores")) / (r.key + ".csv"))
    cols = ["ds", "q", "ix", "length", "reason", "original"]
    zs = pd.DataFrame(rawrows, columns=cols)

    def ordered(x):
        return x.sort_values(cols[:3]).reset_index(drop=True)

    pd.testing.assert_frame_equal(ordered(z[cols]), ordered(zs), check_dtype=False)
    assert len(z) == 6160 and z.c24.eq(z.original).all()
    z["model"] = r.key
    print("verified", r.key, flush=True)
    return z


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        q = pd.concat(list(pool.map(getq, qmap.itertuples())))
    q.to_csv(out / "q32.gz", index=False, compression={"method": "gzip", "compresslevel": 2})
    print("n", len(q))
