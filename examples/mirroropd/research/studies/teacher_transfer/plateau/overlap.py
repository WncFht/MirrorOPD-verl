# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Question overlap audit using normalized strings and character shingles.

A negative lexical screen cannot exclude translations, mathematical equivalence,
or overlap with pre-training data. Screening never consults question outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import CountVectorizer
from tokenizers import Tokenizer

from examples.mirroropd import paths

from .rollouts import ROOTS, RUNS, digest


def normalize(s):
    s = unicodedata.normalize("NFKC", s).casefold().replace("\x0crac", r"\frac")
    s = re.sub(r"\\(?:left|right|quad|,|;|!|displaystyle)", "", s)
    s = re.sub(r"\\(?:d|t)frac", r"\\frac", s)
    return re.sub(r"[^\w=+\-*/<>^|]", "", s)


def user(text):
    return text.split("user\n", 1)[1].split("<|im_end|>", 1)[0].rsplit("\nassistant\n", 1)[0]


def raw_prompts(raw, arms):
    prompts = {}
    for k in arms:
        rows = pd.read_parquet(raw / f"{k}.parquet")[["input_hash", "prompt", "outer"]]
        for outer, group in rows.groupby("outer"):
            folder = ROOTS[k] / "rollouts"
            source = [orjson.loads(line)["input"] for line in (folder / f"{outer}.jsonl").read_bytes().splitlines()]
            by_digest = {hashlib.sha256(s.encode()).hexdigest(): s for s in source}
            for r in group.itertuples():
                v = user(by_digest[r.input_hash])
                if prompts.setdefault(r.prompt, v) != v:
                    raise ValueError("Different decoded prompts for same token IDs")
    return prompts


def screen(test, train, width=7):
    # Binary counts permit a containment score against a much longer restatement.
    strings = list(map(normalize, [*test, *train]))
    tokens = CountVectorizer(analyzer="char", ngram_range=(width, width), binary=True, dtype=np.int32)
    x = tokens.fit_transform(strings)
    a, b = x[: len(test)], x[len(test) :]
    counts_a = np.maximum(a.getnnz(axis=1), 1)[:, None]
    counts_b = np.maximum(b.getnnz(axis=1), 1)[None, :]
    both = (a @ b.T).toarray()
    cos = both / np.sqrt(counts_a.astype(float) * counts_b)
    cover = both / counts_a
    return cos, cover


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--include-text", action="store_true", help="Local manual inspection only")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(
        str(paths.model_root() / "hub/Qwen--Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/tokenizer.json")
    )
    items = orjson.loads((paths.benchmarks_root() / "math5_questions.json").read_bytes())
    test = [user(tok.decode(r["prompt_ids"], skip_special_tokens=False)) for r in items]
    pool = RUNS / "tim-aligned-full-vocab-50outer-20261122/questions/train.parquet"
    source = pq.read_table(pool, columns=["prompt"]).to_pylist()
    all_train = [r["prompt"][0]["content"] for r in source]
    keys = ["C7", "I7", "T", "TC", "TC+", "EMA15", "I4R1"]
    raw = raw_prompts(a.raw, keys)
    labels = {
        f"{key}:{u}": set(t[t.outer <= u].prompt)
        for key in keys
        for t in [pd.read_parquet(a.raw / f"{key}.parquet")]
        for u in sorted({int(t.outer.max()), int(t.outer.min()), 5, 6, 10})
        if t.outer.min() <= u <= t.outer.max()
    }
    all_train.extend(raw.values())
    cos, cover = screen(test, all_train)
    selected = []
    for i, j in zip(*np.where((cos >= 0.5) | (cover >= 0.7)), strict=True):
        exact = normalize(test[i]) == normalize(all_train[j])
        row = dict(
            dataset=items[i]["dataset"],
            qid=items[i]["id"],
            test_prompt=digest(items[i]["prompt_ids"]),
            train_hash=hashlib.sha256(all_train[j].encode()).hexdigest(),
            cosine=cos[i, j],
            coverage=cover[i, j],
            exact=exact,
            pool=j < len(source),
        )
        if j >= len(source):
            prompt = list(raw)[j - len(source)]
            row.update(train_prompt=prompt, labels=",".join(k for k, v in labels.items() if prompt in v))
        if a.include_text:
            row.update(test=test[i], train=all_train[j])
        selected.append(row)
    data = pd.DataFrame(selected)
    data.to_csv(a.out / "candidates.csv", index=False)
    print("Math5, train, union of actual", len(test), len(source), len(raw))
    print("No. candidates", len(data), data.qid.nunique(), data.exact.sum())
    print("Exact token matches", len({digest(r["prompt_ids"]) for r in items} & set(raw)))
    print("Actual candidates", data[~data.pool].qid.nunique(), data[~data.pool].train_prompt.nunique())


if __name__ == "__main__":
    main()
