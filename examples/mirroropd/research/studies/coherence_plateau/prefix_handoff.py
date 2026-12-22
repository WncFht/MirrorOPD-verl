# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed-budget crossover on identical question/sample slots, no training.

Run from the repository root. A blank source is a fresh response with the
same *remaining* budget. Only pre-cut information is used to choose slots.
"""

import argparse
import csv
import hashlib
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import orjson

from examples.mirroropd.research.studies.coherence_plateau import shard_resume

ROOT = Path(__file__).resolve().parents[5]
WORK = ROOT.parent
PANEL = ROOT / "examples/mirroropd/docs/paper/data/opd-history/cap-audit/math5_keys.csv"
PRODUCERS = ("R", "C7", "S7")
SOLVERS = (*PRODUCERS, "T")
ARMS = (*PRODUCERS, "fresh")


def stable(*x):
    return hashlib.sha256(orjson.dumps(x)).hexdigest()


def dump(f, data):
    tmp = f.with_suffix(".partial")
    tmp.write_bytes(orjson.dumps(data, option=orjson.OPT_INDENT_2))
    tmp.replace(f)


def prepare(args):
    from tokenizers import Tokenizer

    from examples.mirroropd.launchers.eval import load_suite_questions

    dest = args.out
    dest.mkdir(parents=True, exist_ok=True)
    questions, _, protocols, qhash = load_suite_questions("math5_n32")
    frozen = {q["id"]: q["prompt_ids"] for q in questions}
    assert len(frozen) == 630
    path = WORK / "mirroropd_store/analyses"
    teacher = orjson.loads((path / "plateau_token_anatomy/config.json").read_bytes())[0]["teacher"]
    variants = orjson.loads((path / "token_transfer_20261216/variants.json").read_bytes())
    models = {v["name"].split("-")[0]: v["path"] for v in variants if v["name"] in ["C7-160", "S7-160"]}
    models["T"] = teacher
    models["R"] = str(WORK / "mirroropd_store/models/qwen-rkl-lr1e-6-baseline-20261214/ckpts/u160/hf")
    if args.teacher:
        exports = WORK / "mirroropd_store/models/teacher-rollout-fkl-current-fkl-u160-20261213/exports"
        original = orjson.loads((ROOT / "runs/eval-math5-n32-20261210/full-fkl-u160/evaluation.json").read_bytes())
        models = {
            "TtoT": str(exports / "teacher-u160"),
            "TtoC": str(exports / "current-u160"),
            "oldF": original["model"]["path"],
            "T": teacher,
        }
    reference = None
    for model in models.values():
        tokenizer = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
        if reference is None:
            reference = tokenizer.get_vocab()
        assert tokenizer.get_vocab() == reference and any(Path(model).glob("model*.safetensors"))
    files = {x["key"]: WORK / x["source"] for x in csv.DictReader(PANEL.open())}
    available = {}
    for tag in PRODUCERS:
        keys = set()
        with files[tag].open("rb") as f:
            for line in f:
                r = orjson.loads(line)
                if r["source_id"] in frozen and r["response_tokens"] > args.cut:
                    keys.add((r["dataset"], r["source_id"], r["sample_index"]))
        available[tag] = keys
    groups = defaultdict(list)
    for key in set.intersection(*available.values()):
        groups[key[:2]].append(key)
    slots = []
    for ds, q in sorted(groups):
        slots.extend(sorted(groups[ds, q], key=lambda key: stable("order", args.seed, key))[: args.per_question])
    if args.limit:
        slots = slots[: args.limit]
    raw = {i: {} for i in slots}
    for tag in PRODUCERS:
        with files[tag].with_name("responses.jsonl").open("rb") as f:
            for line in f:
                r = orjson.loads(line)
                k = (r["dataset"], r["source_id"], r["sample_index"])
                if k not in raw:
                    continue
                assert tag not in raw[k] and len(r["response_ids"]) > args.cut
                assert r["seed"] == protocols["math"].sample_seed(*k)
                raw[k][tag] = r["response_ids"][: args.cut]
    assert all(len(x) == len(PRODUCERS) for x in raw.values())
    rows = []
    for i, key in enumerate(sorted(slots, key=lambda x: stable("shard", args.seed, x))):
        ds, q, ix = key
        prefix = raw[key]
        rows.append(dict(slot=i, ds=ds, q=q, ix=ix, seed=int(stable("suffix", args.seed, key)[:15], 16), prefix=prefix))
    counts = Counter(v["ds"] for v in rows)
    by_q = Counter(d for d, q in {(r["ds"], r["q"]) for r in rows})
    panel = dest / "panel.json"
    dump(panel, rows)
    meta = dict(
        cut=args.cut,
        extra=args.extra,
        seed=args.seed,
        per_question=args.per_question,
        models=models,
        question_hash=qhash,
        panel_sha=hashlib.sha256(panel.read_bytes()).hexdigest(),
        counts=counts,
        questions=by_q,
        requests=len(rows) * len(SOLVERS) * len(ARMS),
    )
    dump(dest / "setup.json", meta)
    print(meta, flush=True)


def read_panel(dest):
    meta = orjson.loads((dest / "setup.json").read_bytes())
    blob = (dest / "panel.json").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == meta["panel_sha"]
    return meta, orjson.loads(blob)


def run_worker(args):
    from transformers import AutoTokenizer

    from examples.mirroropd.launchers import run_task
    from examples.mirroropd.launchers.eval import BF16_FAST_GENERATION, load_suite_questions
    from verl.trainer.evaluation.offline import OfflineCheckpointEngine

    meta, rows = read_panel(args.out)
    model = Path(meta["models"][args.solver])
    if not os.environ.get("VLLM_PLUGINS"):
        plugins = run_task.detect_vllm_plugins(model)
        if plugins:
            os.environ["VLLM_PLUGINS"] = plugins
    rows = [row for row in rows if row["slot"] % args.shards == args.shard]
    lookup = {row["slot"]: row for row in rows}
    qs, _, protocols, qhash = load_suite_questions("math5_n32")
    assert meta["question_hash"] == qhash
    prompts = {q["id"]: q["prompt_ids"] for q in qs}
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    file = args.out / f"{args.solver}-{args.shard}.jsonl"
    keys = {(r["slot"], arm) for r in rows for arm in ARMS}
    seen = shard_resume.completed(file, {"panel": meta["panel_sha"], "solver": args.solver}, ("slot", "arm"), keys)
    shard_resume.progress(file, seen, keys)
    if seen == keys:
        return

    def requests():
        for sid, arm in sorted(keys - seen, key=lambda x: stable("admit", x)):
            r = lookup[sid]
            params = protocols["math"].sampling(r["ds"], r["q"], r["ix"])
            params.update(seed=r["seed"], max_tokens=meta["extra"])
            prefix = r["prefix"].get(arm, [])
            prompt = prompts[r["q"]] + prefix
            assert len(prompt) + params["max_tokens"] <= 32768
            yield f"{sid}-{arm}", (sid, arm), prompt, params

    generation = replace(BF16_FAST_GENERATION, max_num_seqs=256, request_window=512, gpu_memory_utilization=0.9)
    engine = OfflineCheckpointEngine(model, tokenizer, generation)
    try:
        with file.open("ab") as f:
            for (sid, arm), out in engine.generate(requests()):
                assert (sid, arm) not in seen and out.finish_reason in {"stop", "length", "repetition"}
                ids = list(out.token_ids)
                assert 0 < len(ids) <= meta["extra"]
                f.write(
                    orjson.dumps(
                        dict(
                            solver=args.solver,
                            slot=sid,
                            arm=arm,
                            ids=ids,
                            reason=out.finish_reason,
                            panel=meta["panel_sha"],
                        )
                    )
                    + b"\n"
                )
                f.flush()
                seen.add((sid, arm))
                if len(seen) % 25 == 0 or len(seen) == len(keys):
                    shard_resume.progress(file, seen, keys)
                if len(seen) % 50 == 0:
                    print(args.solver, args.shard, len(seen), "/", len(keys), flush=True)
    finally:
        engine.close()
    assert seen == keys


def launch(args):
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not gpus[0] or len(gpus) != 8 or len(set(gpus)) != 8:
        raise ValueError("Requires an HQ allocation of eight distinct GPUs")
    workers = []
    for i, gpu in enumerate(gpus):
        out = args.out / "logs" / f"worker-{i}.log"
        cmd = [
            sys.executable,
            "-m",
            __spec__.name,
            "worker",
            "--out",
            str(args.out),
            *(["--teacher"] if args.teacher else []),
            "--solver",
            SOLVERS[i % 4],
            "--shards",
            "2",
            "--shard",
            str(i // 4),
        ]
        workers.append((gpu, cmd, out))
    shard_resume.dispatch(workers)


def worker_init(model):
    global tokenizer, verify, truth
    from tokenizers import Tokenizer

    from verl.utils.reward_score.math_verify import _verify_in_subprocess

    tokenizer = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
    verify = _verify_in_subprocess
    truth = {
        x["id"]: x["ground_truth"]
        for x in orjson.loads((ROOT / "runs/eval-math5-n32-20261210/baseline-u160/questions.json").read_bytes())
    }


def grade_answer(data):
    q, ids = data
    ans = tokenizer.decode(ids, skip_special_tokens=False)
    if "</think>" in ans:
        ans = ans.rsplit("</think>", 1)[1].strip()
    elif "<think>" in ans:
        ans = ""
    else:
        ans = ans.strip()
    for token in ("<|im_end|>", "<|endoftext|>"):
        ans = ans.removesuffix(token).rstrip()
    return int(verify("\\boxed{" + str(truth[q]) + "}", ans)) if ans else 0


def grade(args):
    meta, rows = read_panel(args.out)
    keys = set()
    outs = []
    with ProcessPoolExecutor(args.jobs, initializer=worker_init, initargs=(meta["models"][PRODUCERS[0]],)) as pool:
        pre = {
            (r["slot"], arm): pool.submit(grade_answer, (r["q"], r["prefix"][arm])) for r in rows for arm in PRODUCERS
        }
        for solver in SOLVERS:
            for file in sorted(args.out.glob(solver + "-*.jsonl")):
                for line in file.open("rb"):
                    response = orjson.loads(line)
                    sid, arm = response["slot"], response["arm"]
                    assert response["solver"] == solver and response["panel"] == meta["panel_sha"]
                    key = (solver, sid, arm)
                    assert key not in keys and arm in ARMS
                    keys.add(key)
                    r = rows[sid]
                    ids = response["ids"]
                    prefix = r["prefix"].get(arm, [])
                    fut = pool.submit(grade_answer, (r["q"], prefix + ids))
                    outs.append(
                        (
                            dict(
                                ds=r["ds"],
                                q=r["q"],
                                ix=r["ix"],
                                slot=sid,
                                solver=solver,
                                arm=arm,
                                reason=response["reason"],
                                extra_tokens=len(ids),
                                prefix_tokens=len(prefix),
                            ),
                            fut,
                        )
                    )
        assert len(keys) == meta["requests"]
        with (args.out / "scores.tmp").open("w") as f:
            cols = list(outs[0][0]) + ["pre", "score", "strict"]
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            for row, fut in outs:
                a = row["arm"]
                y = fut.result()
                old = pre[row["slot"], a].result() if a != "fresh" else 0
                writer.writerow(dict(**row, pre=old, score=y, strict=int(y and row["reason"] == "stop")))
    (args.out / "scores.tmp").replace(args.out / "scores.csv")


def main():
    global PRODUCERS, SOLVERS, ARMS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "launch", "worker", "grade"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cut", default=8192, type=int)
    parser.add_argument("--extra", default=8192, type=int)
    parser.add_argument("--per-question", default=4, type=int)
    parser.add_argument("--seed", default=20261216, type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--solver")
    parser.add_argument("--teacher", action="store_true")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--shards", type=int)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    if args.teacher:
        PRODUCERS = ("TtoT", "TtoC", "oldF")
        SOLVERS = (*PRODUCERS, "T")
        ARMS = (*PRODUCERS, "fresh")
    if args.mode == "worker" and args.solver not in SOLVERS:
        parser.error("unknown continuation model")
    {"prepare": prepare, "launch": launch, "worker": run_worker, "grade": grade}[args.mode](args)


if __name__ == "__main__":
    main()
