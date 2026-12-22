# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and verify matched evaluation inputs, never load weights or schedule inference. Run from docs."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("../../../..").resolve()
SOURCE = Path("../research-evidence/evaluation-inputs/unified-evaluation-20261031/questions-v2/public")
INVENTORY = Path("experiments/teacher-transfer/transfer-mechanism/data/overview-20261029/inventory.json")
SPECS = {
    "MATH-500": (500, 4, "math"),
    "AMC23": (40, 32, "math"),
    "AIME24": (30, 32, "math"),
    "AIME25": (30, 32, "math"),
    "AIME26": (30, 32, "math"),
    "LCBv5": (279, 10, "lcb"),
    "GPQA-Diamond": (198, 4, "gpqa"),
    "IFEval": (541, 1, "ifeval"),
}
PROFILES = {
    "r1": ("R1", "r1", None),
    "r7": ("R1", "r7", None),
    "q3-1.7": ("Qwen3", "q3-1.7", True),
    "q3-1.7-nonthinking": ("Qwen3", "q3-1.7", False),
    "q3-1.7-native-thinking2507": ("Qwen3", "q3-4-thinking2507", None),
    "q3-1.7-native-instruct2507": ("Qwen3", "q3-4-instruct2507", None),
    "llama3-3b-off": ("Llama", "student", None),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def collect():
    frozen = {}
    for f in ["math5", "ood3"]:
        for q in json.loads((ROOT / "data/benchmarks" / (f + "_questions.json")).read_bytes()):
            assert q["id"] not in frozen
            frozen[q["id"]] = q
    assert len(frozen) == 1648
    inputs = {}
    tests = {}
    for name, (n, _, _) in SPECS.items():
        rows = pq.read_table(SOURCE / (name + ".parquet")).to_pylist()
        assert len(rows) == n and len({r["id"] for r in rows}) == n
        for r in rows:
            assert r["dataset"] == name
            assert all(frozen[r["id"]][k] == r[k] for k in ["dataset", "domain", "ground_truth"])
            if name == "LCBv5":
                ref = json.loads(r["ground_truth"])["tests_ref"]
                if ref["path"] not in tests:
                    file = pq.ParquetFile(ref["path"])
                    assert "tests" in file.schema_arrow.names
                    tests[ref["path"]] = file.metadata.num_rows
                assert 0 <= ref["row"] < tests[ref["path"]]
        inputs[name] = rows
    assert len(tests) == 8
    return inputs, frozen


def main(out, write_suites):
    from transformers import AutoTokenizer

    out.mkdir(exist_ok=True, parents=True)
    old = json.loads(INVENTORY.read_bytes())["inventory"]
    paths = {(v["family"], v["key"]): Path(v["path"]) for v in old}
    inputs, frozen = collect()
    meta = []
    cases = []
    params = dict(
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        seed=42,
        repetition_penalty=1.0,
        repetition_detection=dict(min_pattern_size=16, max_pattern_size=128, min_count=8),
        answer_channel="after_thinking",
        model_family="auto",
        template_json="{}",
        prompt_limit=4096,
    )
    sheet = []
    for name, (n, k, grader) in SPECS.items():
        sheet.append(
            dict(
                dataset=name,
                questions=n,
                draws=k,
                answers=n * k,
                grader=grader,
                cap=32768 if name != "IFEval" else 8192,
                fallback_cap=28672 if name != "IFEval" else 8192,
            )
        )
    pd.DataFrame(sheet).to_csv(out / "tasks.csv", index=False)
    for profile, (family, key, think) in PROFILES.items():
        path = paths[family, key]
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        stop = {"Qwen3": [151645, 151643], "Llama": [128001, 128008, 128009], "R1": [151643]}[family]
        kw = {} if think is None else dict(enable_thinking=think)
        if family == "Llama":
            kw = dict(date_string="29 Oct 2026", tools=None)
        all_rows = []
        for name, examples in inputs.items():
            texts = []
            for r in examples:
                msgs = r["prompt"]
                if family == "Llama":
                    assert all(m["role"] != "system" for m in msgs)
                    msgs = [dict(role="system", content="detailed thinking off"), *msgs]
                texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw))
            ids = tok(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
            assert max(map(len, ids)) <= 4096
            n_equal = sum(x == frozen[r["id"]]["prompt_ids"] for r, x in zip(examples, ids, strict=True))
            meta.append(
                dict(
                    profile=profile,
                    task=name,
                    n=len(ids),
                    max_prompt=max(map(len, ids)),
                    mean_prompt=sum(map(len, ids)) / len(ids),
                    same_as_cached=n_equal,
                    ids_sha256=digest(ids),
                    stops=str(stop),
                    renderer=str(path.relative_to(ROOT)),
                )
            )
            for r, z in zip(examples, ids, strict=True):
                all_rows.append(
                    dict(id=r["id"], dataset=name, domain=r["domain"], prompt_ids=z, ground_truth=r["ground_truth"])
                )
        print(
            profile,
            max(len(q["prompt_ids"]) for q in all_rows),
            sum(x["same_as_cached"] for x in meta if x["profile"] == profile),
            flush=True,
        )
        if profile == "q3-1.7-nonthinking":
            assert all(x["prompt_ids"] == frozen[x["id"]]["prompt_ids"] for x in all_rows)
        used = {i for q in all_rows for i in q["prompt_ids"]}
        from tokenizers import Tokenizer

        ref = Tokenizer.from_file(str(path / "tokenizer.json")).get_vocab()
        for item in old:
            if item["family"] != family:
                continue
            p = Path(item["path"])
            config = json.loads((p / "config.json").read_bytes())
            tk = Tokenizer.from_file(str(p / "tokenizer.json"))
            v = tk.get_vocab()
            bad = sum(v.get(w) != i for w, i in ref.items() if i in used)
            cases.append(
                dict(
                    profile=profile,
                    model_key=item["key"],
                    context=config["max_position_embeddings"],
                    token_mapping_diffs=bad,
                    stops=[tk.id_to_token(i) for i in stop],
                    max_prompt_id=max(used),
                    input_ids_fit=max(used) < config["vocab_size"],
                    vocab_size=config["vocab_size"],
                )
            )
        if write_suites:
            for cap in (32768, 28672):
                dest = out / "profiles" / profile / str(cap) / "benchmarks"
                dest.mkdir(exist_ok=True, parents=True)
                for label in ("math5", "ood3"):
                    qs = [q for q in all_rows if (q["domain"] == "math") == (label == "math5")]
                    ds = {
                        r["dataset"]: dict(
                            name=r["dataset"],
                            domain=r["domain"],
                            verifier=SPECS[r["dataset"]][2],
                            n=SPECS[r["dataset"]][1],
                            protocol=r["domain"],
                            path=str((SOURCE / (r["dataset"] + ".parquet")).resolve()),
                        )
                        for r in qs
                    }
                    protocols = {
                        v["domain"]: dict(
                            **params, stop_token_ids=stop, max_new_tokens=8192 if v["domain"] == "if" else cap
                        )
                        for v in ds.values()
                    }
                    payload = dict(questions=qs, datasets=ds, protocols=protocols)
                    (dest / (label + "_questions.json")).write_text(json.dumps(payload, ensure_ascii=False))
    pd.DataFrame(meta).to_csv(out / "templates.csv", index=False)
    pd.DataFrame(cases).to_csv(out / "vocab.csv", index=False)
    print(Counter(v["token_mapping_diffs"] for v in cases))
    spec = dict(
        context=36864,
        cap=32768,
        short_context=32768,
        short_cap=28672,
        ifeval=8192,
        protocol=params,
        tasks=sheet,
        profiles=PROFILES,
        answers=sum(r["answers"] for r in sheet),
    )
    (out / "protocol.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--write-suites", action="store_true")
    args = cli.parse_args()
    main(args.out, args.write_suites)
