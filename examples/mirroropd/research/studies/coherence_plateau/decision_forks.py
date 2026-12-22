# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replace one disagreeing action at a time in the historical FP32 panel and continue both choices."""

import argparse
import csv
import hashlib
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import orjson

from examples.mirroropd.research.studies.coherence_plateau import shard_resume

ROOT = Path(__file__).resolve().parents[5]
POOL = ROOT / "runs/qwen-b256-fixed-prefix-transitions"
TASKS = ["rkl"] * 3 + ["fkl"] * 3 + ["T"] * 2
STOPS = (151645, 151643)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def prepare(folder):
    from tokenizers import Tokenizer

    from examples.mirroropd.research.studies.coherence_plateau.plateau_token_anatomy import classify_func_role

    plan = orjson.loads((POOL / "plan.json").read_bytes())
    paths = {r["name"][:3]: r["model"]["path"] for r in plan["scorers"] if r["name"].endswith("u960")}
    paths["T"] = plan["teacher"]
    tok = Tokenizer.from_file(str(Path(paths["T"]) / "tokenizer.json"))
    for v in paths.values():
        assert Tokenizer.from_file(str(Path(v) / "tokenizer.json")).get_vocab() == tok.get_vocab()
    pool = orjson.loads((POOL / "pool.json").read_bytes())
    seen = set()
    panel = []
    skipped = Counter()
    for line in (folder.parent / "geometry_pool/manual.jsonl").open("rb"):
        obs = orjson.loads(line)
        seq, pos = obs["seq"], obs["position"]
        r = pool[seq]
        for model in ("rkl", "fkl"):
            x = obs[model + "-u960"]
            items = x["items"]
            p = int(max(items, key=lambda t: items[t][1]))
            q = int(max(items, key=lambda t: items[t][2]))
            if p == q:
                skipped["agree"] += 1
                continue
            if not pos or r["response_ids"][pos] in STOPS or p in STOPS or q in STOPS:
                skipped["empty_or_terminal"] += 1
                continue
            prefix = r["prompt_ids"] + r["response_ids"][:pos]
            if len(prefix) + 8192 > 32768:
                skipped["context_limit"] += 1
                continue
            key = digest(orjson.dumps([model, prefix, p, q]))
            if key in seen:
                skipped["duplicate"] += 1
                continue
            seen.add(key)
            a, b = items[str(p)], items[str(q)]
            rkl, fkl, tv, rl1, cos = x["metrics"][:5]
            panel.append(
                dict(
                    key=key,
                    model=model,
                    qid=r["question"],
                    seq=seq,
                    pos=pos,
                    p=p,
                    q=q,
                    ds=r["dataset"],
                    source=r["source"],
                    g=x["g"],
                    role=classify_func_role(obs["word"]),
                    student_role=classify_func_role(a[0]),
                    teacher_role=classify_func_role(b[0]),
                    rkl=rkl,
                    fkl=fkl,
                    tv=tv,
                    r_l1=rl1,
                    cos=cos,
                    r_margin=a[3] - b[3],
                    f_margin=a[4] - b[4],
                    p_at_p=a[1],
                    q_at_p=a[2],
                    p_at_q=b[1],
                    q_at_q=b[2],
                )
            )
    assert len(panel) + sum(skipped.values()) == 2 * 5279
    raw = orjson.dumps(panel)
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "logs").mkdir(exist_ok=True)
    (folder / "panel.json").write_bytes(raw)
    meta = dict(
        models=paths,
        sha=digest(raw),
        skipped=skipped,
        used=Counter(x["model"] for x in panel),
        students=8192,
        teacher=192,
    )
    (folder / "meta.json").write_bytes(orjson.dumps(meta, option=orjson.OPT_INDENT_2))
    print(meta["skipped"], meta["used"], len(set(x["qid"] for x in panel)), flush=True)


def read(folder):
    meta = orjson.loads((folder / "meta.json").read_bytes())
    raw = (folder / "panel.json").read_bytes()
    assert digest(raw) == meta["sha"]
    return meta, orjson.loads(raw), orjson.loads((POOL / "pool.json").read_bytes())


def terminal_rows(folder):
    table = folder.parent / "geometry_pool/terminal_states.csv"
    with table.open() as stream:
        rows = [v for v in csv.DictReader(stream) if v["sharp"] == "True" and v["kind"] != "end"]
    assert len(rows) == 84
    return rows


def work(folder, i):
    from transformers import AutoTokenizer

    from examples.mirroropd.launchers import run_task
    from examples.mirroropd.launchers.accuracy_protocols import protocol
    from examples.mirroropd.launchers.eval import BF16_FAST_GENERATION
    from verl.trainer.evaluation.offline import OfflineCheckpointEngine

    meta, all_rows, pool = read(folder)
    who = TASKS[i]
    model = Path(meta["models"][who])
    if not os.environ.get("VLLM_PLUGINS"):
        plugins = run_task.detect_vllm_plugins(model)
        if plugins:
            os.environ["VLLM_PLUGINS"] = plugins
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    ordered = sorted([x for x in all_rows if x["model"] == who or who == "T"], key=lambda x: x["key"])
    rows = ordered[i - TASKS.index(who) :: TASKS.count(who)]
    dest = folder / f"result_{i}.jsonl"
    all_keys = {(r["key"], c) for r in rows for c in ("p", "q")}
    final = terminal_rows(folder)[i - TASKS.index(who) :: TASKS.count(who)]
    all_keys.update(("stop-" + r["seq"], "continue") for r in final)
    seen = shard_resume.completed(dest, {"panel": meta["sha"], "who": who}, ("key", "choice"), all_keys)
    shard_resume.progress(dest, seen, all_keys)
    if seen == all_keys:
        return

    def requests():
        for entry in final:
            key = ("stop-" + entry["seq"], "continue")
            if key in seen:
                continue
            r = pool[int(entry["seq"])]
            assert r["question"] == entry["question"] and r["response_ids"][-1] in STOPS
            prompt = r["prompt_ids"] + r["response_ids"][:-1] + [int(entry["top_id"])]
            assert len(prompt) + 4095 <= 32768
            params = protocol("math").sampling(r["dataset"], r["question"], 0)
            params.update(temperature=0.0, top_p=1.0, max_tokens=4095)
            yield key[0], key, prompt, params
        for x in rows:
            r = pool[x["seq"]]
            for c in ("p", "q"):
                key = x["key"], c
                if key in seen:
                    continue
                prompt = r["prompt_ids"] + r["response_ids"][: x["pos"]] + [x[c]]
                params = protocol("math").sampling(r["dataset"], r["question"], 0)
                params.update(
                    temperature=0.0, top_p=1.0, max_tokens=(meta["teacher"] if who == "T" else meta["students"]) - 1
                )
                yield x["key"] + c, key, prompt, params

    cfg = replace(BF16_FAST_GENERATION, max_num_seqs=192, request_window=400, gpu_memory_utilization=0.9)
    engine = OfflineCheckpointEngine(model, tok, cfg)
    try:
        with dest.open("ab") as f:
            for key, gen in engine.generate(requests()):
                sid, c = key
                assert key not in seen
                assert 0 < len(gen.token_ids) <= meta["students"] and gen.finish_reason in {
                    "stop",
                    "length",
                    "repetition",
                }
                seen.add(key)
                f.write(
                    orjson.dumps(
                        dict(
                            panel=meta["sha"],
                            who=who,
                            key=sid,
                            choice=c,
                            ids=list(gen.token_ids),
                            reason=gen.finish_reason,
                        )
                    )
                    + b"\n"
                )
                f.flush()
                if len(seen) % 25 == 0 or len(seen) == len(all_keys):
                    shard_resume.progress(dest, seen, all_keys)
                if len(seen) % 50 == 0:
                    print(i, len(seen), len(all_keys), flush=True)
    finally:
        engine.close()
    assert all_keys == seen


def launch(folder):
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    assert len(gpus) == 8 and len(set(gpus)) == 8
    workers = []
    for i, gpu in enumerate(gpus):
        cmd = [sys.executable, "-m", __spec__.name, "worker", "--out", str(folder), "--rank", str(i)]
        workers.append((gpu, cmd, folder / "logs" / f"worker_{i}.log"))
    shard_resume.dispatch(workers)


def common(a, b):
    # Longest exact contiguous common block within first 192 tokens, including forced ones.
    a = a[:192]
    b = b[:192]

    def exists(n):
        options = {tuple(a[i : i + n]) for i in range(len(a) - n + 1)}
        return any(tuple(b[j : j + n]) in options for j in range(len(b) - n + 1))

    low, high = 0, min(len(a), len(b)) + 1
    while high - low > 1:
        mid = (low + high) // 2
        if exists(mid):
            low = mid
        else:
            high = mid
    return low


def init(path):
    from tokenizers import Tokenizer

    from verl.utils.reward_score.math_verify import _verify_in_subprocess

    global tokenizer, verify, gold
    tokenizer = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    verify = _verify_in_subprocess
    gold = {r["id"]: r["ground_truth"] for r in orjson.loads((POOL / "questions.json").read_bytes())}


def score(arg):
    q, ids = arg
    text = tokenizer.decode(ids, skip_special_tokens=False)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return 0
    for t in ["<|im_end|>", "<|endoftext|>"]:
        text = text.strip().removesuffix(t)
    return int(verify("\\boxed{" + str(gold[q]) + "}", text.strip())) if text.strip() else 0


def grade(folder):
    meta, rows, pool = read(folder)
    buf = {}
    for i, who in enumerate(TASKS):
        for line in (folder / f"result_{i}.jsonl").open("rb"):
            v = orjson.loads(line)
            key = (who, v["key"], v["choice"])
            assert v["who"] == who and v["panel"] == meta["sha"] and key not in buf
            buf[key] = v
    assert len(buf) == 4 * len(rows) + 3 * len(terminal_rows(folder))
    with ProcessPoolExecutor(16, initializer=init, initargs=(meta["models"]["T"],)) as executor:
        for obs in rows:
            prefix = pool[obs["seq"]]["response_ids"][: obs["pos"]]
            for solver in [obs["model"], "T"]:
                pair = []
                for c in ("p", "q"):
                    v = buf[solver, obs["key"], c]
                    extra = [obs[c]] + v["ids"]
                    pair.append(extra)
                    if solver != "T":
                        obs[c + "_reason"] = v["reason"]
                        obs[c + "_length"] = len(extra)
                        obs[c + "_score"] = executor.submit(score, (obs["qid"], prefix + extra))
                obs["teacher_match" if solver == "T" else "student_match"] = common(*pair)
        for obs in rows:
            for c in ["p", "q"]:
                obs[c + "_score"] = obs[c + "_score"].result()
        extra = []
        for x in terminal_rows(folder):
            r = pool[int(x["seq"])]
            prompt = r["response_ids"][:-1] + [int(x["top_id"])]
            for solver in ("T", "rkl", "fkl"):
                u = buf[solver, "stop-" + x["seq"], "continue"]
                extra.append(
                    dict(
                        seq=x["seq"],
                        qid=x["question"],
                        before=x["score"],
                        solver=solver,
                        source=x["source"],
                        reason=u["reason"],
                        cost=1 + len(u["ids"]),
                        kind=x["kind"],
                        after=executor.submit(score, (x["question"], prompt + u["ids"])),
                    )
                )
        for x in extra:
            x["after"] = x["after"].result()
        with (folder / "terminal_scores.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(extra[0]))
            w.writeheader()
            w.writerows(extra)
    with (folder / "scores.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "paired forced decisions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "worker", "launch", "grade"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    {"prepare": prepare, "launch": launch, "grade": grade, "worker": lambda folder: work(folder, args.rank)}[args.mode](
        args.out
    )
