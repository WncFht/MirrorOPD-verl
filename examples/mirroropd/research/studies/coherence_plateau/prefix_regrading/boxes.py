# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check whether a complete answer box is already present in the response prefix."""

import csv
import re
from concurrent.futures import ProcessPoolExecutor

import orjson
from regrade import CUTS, DEST, GOLD, ROOT, TOKENFILE, index
from tokenizers import Tokenizer

pattern = re.compile(r"\\boxed\s*\{")


def first_closed_box(text):
    for m in pattern.finditer(text):
        level = 1
        for j in range(m.end(), len(text)):
            if text[j - 1] == "\\":
                continue
            if text[j] == "{":
                level += 1
            if text[j] == "}":
                level -= 1
            if not level:
                return True
    return False


def scan(name):
    tok = Tokenizer.from_file(str(TOKENFILE))
    out = []
    source = (ROOT / index[name]["source"]).with_name("responses.jsonl")
    with source.open("rb") as f:
        for line in f:
            r = orjson.loads(line)
            if r["source_id"] not in GOLD:
                continue
            row = [r["dataset"], r["source_id"], r["sample_index"]]
            for cut in CUTS:
                s = tok.decode(r["response_ids"][: cut * 1024], skip_special_tokens=False)
                if "</think>" in s:
                    s = s.rsplit("</think>", 1)[-1]
                elif "<think>" in s:
                    s = ""
                row.append(int(first_closed_box(s)))
            out.append(row)
    assert len(out) == 6160
    with (DEST.parent / "boxes" / f"{name}.csv").open("w") as f:
        csv.writer(f).writerows([["ds", "q", "ix", *[f"b{c}" for c in CUTS]], *out])
    print(name, len(out), flush=True)


if __name__ == "__main__":
    (DEST.parent / "boxes").mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(scan, ["S7", "C7", "R", "S4", "R512", "S7early", "C7early"]))
