# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Common-random-number intervention: sample content first, then both stopping times."""

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import orjson

from examples.mirroropd.research.studies.coherence_plateau import prefix_handoff as h
from examples.mirroropd.research.studies.coherence_plateau import shard_resume

MODELS = ("C7", "S7")
SEED = 20261217


def prepare(out):
    from examples.mirroropd.launchers.eval import load_suite_questions

    out.mkdir(exist_ok=True, parents=True)
    qs, _, protocols, qhash = load_suite_questions("math5_n32")
    settings = h.WORK / "mirroropd_store/analyses/prefix_handoff_20261216/setup.json"
    original = orjson.loads(settings.read_bytes())
    assert qhash == original["question_hash"] and protocols["math"].top_p == 0.95
    prompts = {q["id"]: q["prompt_ids"] for q in qs}
    files = {r["key"]: h.WORK / r["source"] for r in csv.DictReader(h.PANEL.open())}
    db = {}
    for key in MODELS:
        rows = {}
        for line in files[key].with_name("responses.jsonl").open("rb"):
            r = orjson.loads(line)
            if r["source_id"] not in prompts:
                continue
            k = (r["dataset"], r["source_id"], r["sample_index"])
            assert k not in rows and r["seed"] == protocols["math"].sample_seed(*k)
            rows[k] = r["response_ids"]
        assert len(rows) == 6160
        db[key] = rows
    assert db["C7"].keys() == db["S7"].keys()
    panel = []
    for ds, q in sorted({k[:2] for k in rows}):
        base = [k for k in rows if k[:2] == (ds, q)]
        for cut in (0, 4096, 8192, 12288):
            options = [k for k in base if min(len(db[a][k]) for a in MODELS) > cut]
            if not options:
                continue
            k = min(options, key=lambda j: h.stable("order", SEED, cut, j))
            for writer in MODELS if cut else ("fresh",):
                prefix = db[writer][k][:cut] if cut else []
                panel.append(
                    dict(
                        ds=ds,
                        q=q,
                        ix=k[2],
                        writer=writer,
                        cut=cut,
                        extra=8192 if cut else 24576,
                        prompt=prompts[q],
                        prefix=prefix,
                        seed=int(h.stable(SEED, k, cut)[:15], 16),
                    )
                )
    panel.sort(key=lambda x: h.stable(x["q"], x["cut"], x["writer"]))
    for i, r in enumerate(panel):
        r["slot"] = i
    info = dict(
        models={k: original["models"][k] for k in MODELS}, protocol=protocols["math"].protocol_id, questions=qhash
    )
    info["panel"] = h.stable(panel, info)
    h.dump(out / "setup.json", info)
    (out / "panel.json").write_bytes(orjson.dumps(panel))
    print(info, len(panel), h.Counter(r["cut"] for r in panel))


def read(out):
    info = orjson.loads((out / "setup.json").read_bytes())
    rows = orjson.loads((out / "panel.json").read_bytes())
    key = info.pop("panel")
    assert key == h.stable(rows, info)
    return key, info, rows


def launch(out):
    gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(gpus)) == len(gpus) == 8
    for phase in ("generate", "replay"):
        jobs = []
        for i, gpu in enumerate(gpus):
            command = [sys.executable, "-m", __spec__.name, phase, "--out", str(out), "--rank", str(i)]
            jobs.append((gpu, command, out / "logs" / f"{phase}-{i}.log"))
        shard_resume.dispatch(jobs)


def generate(out, rank):
    from transformers import AutoTokenizer

    from examples.mirroropd.launchers.eval import BF16_FAST_GENERATION, load_suite_questions
    from verl.trainer.evaluation.offline import OfflineCheckpointEngine

    digest, info, panel = read(out)
    writer = MODELS[rank % 2]
    path = Path(info["models"][writer])
    raw = out / f"content-{rank}.jsonl"
    slots = {(r["slot"],) for r in panel if r["slot"] % 4 == rank // 2}
    binding = dict(panel=digest, content=writer)
    seen = shard_resume.completed(raw, binding, ("slot",), slots)
    if seen == slots:
        return
    _, _, protocol, qhash = load_suite_questions("math5_n32")
    assert info["questions"] == qhash and info["protocol"] == protocol["math"].protocol_id

    def requests():
        for (i,) in sorted(slots - seen, key=lambda v: -panel[v[0]]["extra"]):
            r = panel[i]
            params = protocol["math"].sampling(r["ds"], r["q"], r["ix"])
            assert params["temperature"] == 1 and params["top_k"] == -1
            params.update(seed=r["seed"], max_tokens=r["extra"], top_p=1.0)
            yield str(i), i, r["prompt"] + r["prefix"], params

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    config = replace(BF16_FAST_GENERATION, max_num_seqs=128, request_window=160, gpu_memory_utilization=0.9)
    processor = "examples.mirroropd.research.studies.coherence_plateau.conditional_content:ContinueOnly"
    engine = OfflineCheckpointEngine(path, tokenizer, config, logits_processors=[processor])
    try:
        with raw.open("ab") as f:
            for i, result in engine.generate(requests()):
                ids = list(result.token_ids)
                assert not {151643, 151645}.intersection(ids) and 0 < len(ids) <= panel[i]["extra"]
                assert result.finish_reason in ("length", "repetition")
                f.write(orjson.dumps(dict(**binding, slot=i, ids=ids, reason=result.finish_reason)) + b"\n")
                f.flush()
                seen.add((i,))
                if len(seen) % 10 == 0 or seen == slots:
                    shard_resume.progress(raw, seen, slots)
    finally:
        engine.close()
    assert seen == slots


def replay(out, rank):
    import torch
    from tokenizers import Tokenizer

    from examples.mirroropd.research.studies.coherence_plateau import token_transfer as tr
    from examples.mirroropd.research.studies.coherence_plateau.conditional_content import EOS, nucleus

    digest, info, panel = read(out)
    device = torch.device("cuda", 0)
    models = {k: tr.load(info["models"][k], device, 1000000) for k in MODELS}
    allowed = set(Tokenizer.from_file(str(Path(info["models"]["C7"]) / "tokenizer.json")).get_vocab().values())
    invalid = torch.tensor(sorted(set(range(151936)) - allowed), device=device, dtype=torch.long)
    folder = out / f"hazards-{rank}"
    folder.mkdir(exist_ok=True)
    with torch.inference_mode():
        for j, line in enumerate((out / f"content-{rank}.jsonl").open("rb")):
            a = orjson.loads(line)
            idx = a["slot"]
            r = panel[idx]
            assert a["panel"] == digest and a["content"] == MODELS[rank % 2]
            dst = folder / f"{idx}.npz"
            if dst.exists():
                with np.load(dst) as saved:
                    assert saved["key"].item() == h.stable(a)
                continue
            prompt = r["prompt"] + r["prefix"]
            tokens = torch.tensor([prompt + a["ids"][:-1]], device=device)
            arrays = {}
            for k, model in models.items():
                hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state[0, len(prompt) - 1 :]
                assert len(hidden) == len(a["ids"])
                results = []
                for block in hidden.split(256):
                    logits = model.lm_head(block).float().contiguous()
                    logits[:, invalid] = -torch.inf
                    masked = nucleus(logits)
                    mass = masked.softmax(-1)[:, EOS].sum(-1).clamp(0, 1)
                    masked[:, EOS] = -torch.inf
                    results.append(torch.stack([mass, ~masked.amax(1).isfinite()], dim=-1))
                arrays[k] = torch.cat(results).cpu().numpy()
                assert np.isfinite(arrays[k]).all()
            tmp = dst.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **arrays, key=h.stable(a))
            tmp.replace(dst)
            if j % 20 == 0:
                print(j, idx, flush=True)


def grade_one(item):
    r, ids, reason, content, arrays = item
    rng = np.random.default_rng(r["seed"] ^ 0xF10A92)
    draws = rng.random(len(ids))
    result = []
    cache = {}
    for stop in MODELS:
        hit = np.flatnonzero(draws < arrays[stop][:, 0])
        n = int(hit[0]) + 1 if hit.size else len(ids)
        end = "stop" if hit.size else reason
        used = n - int(bool(hit.size))
        fallback = bool(arrays[content][:used, 1].any())
        for cap in [4096, 8192, 12288, 16384, 24576] if r["cut"] == 0 else [r["extra"]]:
            last = min(used, cap)
            if last not in cache:
                cache[last] = h.grade_answer((r["q"], r["prefix"] + ids[:last]))
            y = cache[last]
            result.append(
                dict(
                    ds=r["ds"],
                    q=r["q"],
                    slot=r["slot"],
                    cut=r["cut"],
                    writer=r["writer"],
                    content=content,
                    stop=stop,
                    cap=cap,
                    score=y,
                    strict=int(y and end == "stop" and n <= cap),
                    done=int(end == "stop" and n <= cap),
                    tokens=min(n, cap),
                    reason=end if n <= cap else "length",
                    fallback=int(fallback and arrays[content][:last, 1].any()),
                )
            )
    return result


def grade(out):
    digest, info, panel = read(out)
    futures = []
    seen = set()
    with ProcessPoolExecutor(12, initializer=h.worker_init, initargs=(info["models"]["C7"],)) as pool:
        for rank in range(8):
            for line in (out / f"content-{rank}.jsonl").open("rb"):
                a = orjson.loads(line)
                i = a["slot"]
                assert a["panel"] == digest and a["content"] == MODELS[rank % 2] and (i, a["content"]) not in seen
                seen.add((i, a["content"]))
                with np.load(out / f"hazards-{rank}/{i}.npz") as f:
                    assert f["key"].item() == h.stable(a)
                    arrays = {k: f[k] for k in MODELS}
                futures.append(pool.submit(grade_one, (panel[i], a["ids"], a["reason"], a["content"], arrays)))
        assert len(seen) == 2 * len(panel)
        rows = [row for future in futures for row in future.result()]
    with (out / "scores.csv").open("w") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "launch", "generate", "replay", "grade"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    if args.phase in ("generate", "replay"):
        globals()[args.phase](args.out, args.rank)
    else:
        globals()[args.phase](args.out)
