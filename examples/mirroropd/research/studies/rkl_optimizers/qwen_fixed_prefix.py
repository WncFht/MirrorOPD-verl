# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen unseen-prompt history pool and paired full-vocabulary checkpoint transitions."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from examples.mirroropd.research.studies.rkl_optimizers import qwen_onpolicy_groups as core

RUN = core.ROOT / "runs/qwen-b256-fixed-prefix-transitions"
UPDATES = (16, 32, 64, 128, 240, 400, 560, 720, 880, 960)
EPSILONS = (0.2, 0.8, 1.5)
METRICS = (
    "tv",
    "rkl",
    "fkl",
    "r_l1",
    "f_l1",
    "action_ell",
    "entropy_p",
    "entropy_q",
    "top1_same",
    "q_top1_logp",
    "q_top1_logq",
    "p_top1_logp",
    "p_top1_logq",
    "q_abs_ell",
    "p_abs_ell",
    "q_ell2",
    "p_ell2",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def normalize(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).casefold()


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if core.read(path) != json.loads(json.dumps(value)):
            raise ValueError(f"Committed identity differs: {path}")
    else:
        core.write(path, value)


def histories():
    receipt = core.read(RUN / "pool-complete.json")
    if core.sha(RUN / "pool.json") != receipt["sha256"]:
        raise ValueError("Frozen pool changed")
    return core.read(RUN / "pool.json")


def select_positions(n):
    return sorted({min(n - 1, x) for x in (0, 9, 99, int(0.1 * n), int(0.25 * n), int(0.5 * n), int(0.75 * n), n - 1)})


def make_history(response, question, name, family):
    ids = response["response_ids"]
    if not ids or response["dataset"] != question["dataset"] or response["sample_index"] != 0:
        raise ValueError("Invalid source rollout")
    row = dict(
        source=name,
        family=family,
        question=question["id"],
        dataset=question["dataset"],
        prompt_ids=question["prompt_ids"],
        response_ids=ids,
        original_response_id=response["id"],
        seed=response["seed"],
        protocol_id=response["protocol_id"],
        finish_reason=response.get("finish_reason"),
        terminal_tokens=response.get("terminal_tokens"),
        selected_positions=select_positions(len(ids)),
    )
    row["identity"] = digest(row)
    return row


def extract(path, selected, name, family):
    found = {}
    with Path(path).open() as stream:
        for line in stream:
            response = json.loads(line)
            qid = response.get("source_id")
            if qid in selected and response["sample_index"] == 0:
                if qid in found:
                    raise ValueError("Duplicate sample0")
                found[qid] = make_history(response, selected[qid], name, family)
    if set(found) != set(selected):
        raise ValueError(f"Missing rollout coverage: {name}")
    return [found[q] for q in sorted(selected)]


def prepare():
    from examples.mirroropd.launchers.offline_evaluation import model_inventory, write_config
    from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol

    if (RUN / "plan.json").exists():
        raise FileExistsError("Resume existing committed plan")
    baseline = core.read(core.ROOT / "runs/qwen-b256-plateau-cpu-span/plan.json")
    initial = str(Path(next(m["path"] for m in baseline["models"] if m["update"] == 0)).resolve())
    teacher = str(Path(baseline["teacher"]).resolve())
    template_path = core.EVAL / "checkpoints/qwen4bi-rkl-full-b256-r16-u016/evaluation.json"
    template = core.read(template_path)
    questions = {q["id"]: q for q in core.read(Path(template["questions"]["path"]))}
    reconstruction = core.read(core.ROOT / "runs/qwen-b256-training-prompt-replay/reconstruction.json")
    train = Path(reconstruction["original_data"][0]["path"])
    if core.sha(train) != reconstruction["original_data"][0]["sha256"]:
        raise ValueError("Training pool changed")
    known = {normalize(r[0]["content"]) for r in pd.read_parquet(train).prompt}
    selected, exclusions, datasets, inputs = [], [], {}, {}
    for dataset, spec in template["datasets"].items():
        source = Path(spec["path"])
        raw = pd.read_parquet(source)
        eligible = []
        for _, row in raw.iterrows():
            text = row.prompt[0]["content"]
            record = dict(id=row.id, dataset=dataset, normalized_sha256=digest(normalize(text)))
            if normalize(text) in known:
                exclusions.append(record)
            else:
                eligible.append(record)
        # Hash selection is fixed before examining loss/accuracy or answer lengths.
        eligible.sort(key=lambda r: digest(["fixed-prefix-20261206", r["id"]]))
        for item in eligible[:10]:
            selected.append(dict(questions[item["id"]], normalized_sha256=item["normalized_sha256"]))
        if len(eligible) < 10:
            raise ValueError("Insufficient held-out questions")
        inputs[str(source)] = core.sha(source)
        datasets[dataset] = DatasetSpec(**(spec | dict(n=1)))
    selected.sort(key=lambda q: (q["dataset"], q["id"]))
    immutable(RUN / "questions.json", selected)
    immutable(
        RUN / "selection.json",
        dict(
            train_path=str(train),
            train_sha256=core.sha(train),
            train_rows=len(known),
            benchmark_inputs=inputs,
            excluded=exclusions,
            selected=selected,
            rule="NFKC, remove whitespace, casefold; exclude against entire training prompt pool; hash-select 10/bench",
            limitation="Exact normalized exclusion from this training pool, not semantic or pretraining deduplication",
        ),
    )
    generation, scorers, reused, provenance = [], [], [], {}
    for name, path in (("initial", initial), ("teacher", teacher)):
        dest = RUN / name
        if (dest / "evaluation.json").exists():
            bound = core.read(dest / "evaluation.json")
        else:
            bound = write_config(
                dest / "evaluation.json",
                model=path,
                questions=RUN / "questions.json",
                datasets=datasets,
                protocols={k: GenerationProtocol.parse(v) for k, v in template["protocols"].items()},
                output=dest / "generation",
                canonical=False,
            )
        generation.append(dict(name=name, family=name, config=str(dest / "evaluation.json"), model=bound["model"]))
        if name == "initial":
            scorers.append(dict(name=name, arm="initial", update=0, model=bound["model"]))
    for arm in ("rkl", "fkl"):
        for update in UPDATES:
            folder = core.EVAL / "checkpoints" / f"qwen4bi-{arm}-full-b256-r16-u{update:03d}"
            config = core.read(folder / "evaluation.json")
            if core.read(folder / "source.json")["optimizer_update"] != update:
                raise ValueError("Checkpoint coordinates changed")
            if config["protocols"] != template["protocols"]:
                raise ValueError("Rollout protocols differ")
            if core.sha(config["questions"]["path"]) != config["questions"]["sha256"]:
                raise ValueError("Original question file changed")
            original = {q["id"]: q for q in core.read(config["questions"]["path"])}
            for q in selected:
                if original[q["id"]]["prompt_ids"] != q["prompt_ids"]:
                    raise ValueError("Prompt/template mismatch")
            if model_inventory(config["model"]["path"]) != config["model"]["files"]:
                raise ValueError("Checkpoint snapshot changed")
            receipt = core.read(folder / "results/generation-complete.json")
            if receipt["responses"] != receipt["expected"]:
                raise ValueError("Source generation incomplete")
            name = f"{arm}-u{update:03d}"
            response_path = folder / "results/responses.jsonl"
            reused.extend(extract(response_path, {q["id"]: q for q in selected}, name, arm))
            provenance[name] = dict(
                responses=str(response_path),
                responses_sha256=core.sha(response_path),
                config=str(folder / "evaluation.json"),
                config_sha256=core.sha(folder / "evaluation.json"),
                source_sha256=core.sha(folder / "source.json"),
                completion_sha256=core.sha(folder / "results/generation-complete.json"),
            )
            scorers.append(dict(name=name, arm=arm, update=update, model=config["model"]))
            print("Bound", name, "30 committed rollouts", flush=True)
    immutable(RUN / "reused-histories.json", reused)
    immutable(RUN / "reused-provenance.json", provenance)
    # Vocab IDs must mean the same token for every distribution compared.
    from transformers import AutoTokenizer

    vocabulary = AutoTokenizer.from_pretrained(initial, local_files_only=True).get_vocab()
    for path in (teacher, scorers[-1]["model"]["path"], scorers[1]["model"]["path"]):
        if AutoTokenizer.from_pretrained(path, local_files_only=True).get_vocab() != vocabulary:
            raise ValueError("Incompatible token vocabularies")
    from examples.mirroropd.research.backends import hf_models

    dependencies = [
        Path(core.__file__),
        Path(hf_models.__file__),
        core.ROOT / "examples/mirroropd/launchers/offline_evaluation.py",
        core.ROOT / "verl/trainer/evaluation/offline.py",
    ]
    immutable(
        RUN / "plan.json",
        dict(
            updates=UPDATES,
            generation=generation,
            scorers=scorers,
            teacher=teacher,
            teacher_inventory=model_inventory(teacher),
            expected_histories=660,
            expected_sources=22,
            prompts=30,
            generation_per_source=30,
            cache_shards=4,
            projection_chunk=64,
            epsilons=EPSILONS,
            vocab_size=len(vocabulary),
            protocol=template["protocols"],
            questions_sha256=core.sha(RUN / "questions.json"),
            selection_sha256=core.sha(RUN / "selection.json"),
            reused_sha256=core.sha(RUN / "reused-histories.json"),
            source_weighting=(
                "four families equal; within-family sources equal, prompts equal, positions equal within history"
            ),
            precision="BF16 decoder/projection; full-vocabulary FP32 log_softmax/reductions; selected vectors FP32",
            dependencies={str(p): core.sha(p) for p in dependencies},
            vocabulary_sha256=digest(vocabulary),
        ),
    )
    immutable(
        RUN / "automation-policy.json",
        dict(
            user_authorized=True,
            interval_seconds=1200,
            queued="silent",
            terminal="check once; do not restart monitor",
            scope=(
                "Fixed unseen-prompt pool: 20 trained checkpoints plus initial/teacher, 30 "
                "answers each; 21 student scorers"
            ),
            preserve="All successful outputs, frozen training/evaluation source, unrelated jobs",
            tracking="SwanLab online, fail on online errors; no offline fallback",
            retry="Failed owned stages only, compatible committed inputs; verify guardian reclaim before resubmission",
            completion=(
                "Paired full-vocab TV/FKL/RKL/logratio transitions; figures, tables, theory "
                "and detailed repository report"
            ),
        ),
    )


def tracking(name, phase):
    import swanlab

    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name=f"fixed-{name}-{phase}",
        id="fixedprefix" + digest([name, phase, core.sha(RUN / "plan.json"), "fp32-efficient-revision3"])[:26],
        resume="allow",
        mode="online",
        on_online_error="raise",
        log_dir=str(RUN / "tracking" / f"{name}-{phase}"),
        config=dict(phase=phase, state=name, plan_sha256=core.sha(RUN / "plan.json")),
    )
    core.write(RUN / "tracking" / f"{name}-{phase}.json", dict(url=run.url, state="running"))
    return run, swanlab


def finish_tracking(run, swanlab, name, phase):
    swanlab.finish()
    core.write(RUN / "tracking" / f"{name}-{phase}.json", dict(url=run.url, state="complete"))


def generate(index):
    spec = core.read(RUN / "plan.json")["generation"][index]
    if (RUN / spec["name"] / "generation/generation-complete.json").exists():
        return
    run, swanlab = tracking(spec["name"], "generate")
    started = time.time()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.mirroropd.launchers.offline_evaluation",
            "--config",
            spec["config"],
            "--phase",
            "generate",
        ],
        cwd=core.ROOT,
        check=True,
    )
    swanlab.log(dict(seconds=time.time() - started, responses=30))
    finish_tracking(run, swanlab, spec["name"], "generate")


def freeze():
    plan = core.read(RUN / "plan.json")
    if (RUN / "pool-complete.json").exists():
        histories()
        return
    if (
        core.sha(RUN / "questions.json") != plan["questions_sha256"]
        or core.sha(RUN / "reused-histories.json") != plan["reused_sha256"]
    ):
        raise ValueError("Prepared pool input changed")
    selected = {q["id"]: q for q in core.read(RUN / "questions.json")}
    pool = core.read(RUN / "reused-histories.json")
    receipts = {}
    for spec in plan["generation"]:
        folder = RUN / spec["name"] / "generation"
        receipt = core.read(folder / "generation-complete.json")
        if receipt["responses"] != 30 or receipt["expected"] != 30:
            raise ValueError("Fresh generation coverage mismatch")
        pool.extend(extract(folder / "responses.jsonl", selected, spec["name"], spec["family"]))
        receipts[spec["name"]] = dict(responses_sha256=core.sha(folder / "responses.jsonl"), completion=receipt)
    pool.sort(key=lambda r: (r["source"], r["question"]))
    if len(pool) != plan["expected_histories"] or len({r["identity"] for r in pool}) != len(pool):
        raise ValueError("History pool coverage/identity mismatch")
    immutable(RUN / "pool.json", pool)
    immutable(
        RUN / "pool-complete.json",
        dict(
            sha256=core.sha(RUN / "pool.json"),
            histories=len(pool),
            sources=len({r["source"] for r in pool}),
            tokens=sum(len(r["response_ids"]) for r in pool),
            generation=receipts,
            plan_sha256=core.sha(RUN / "plan.json"),
        ),
    )


def metric_names():
    return list(METRICS) + [
        f"{field}_{eps}"
        for eps in EPSILONS
        for field in (
            "p_A",
            "p_B",
            "p_C",
            "q_A",
            "q_B",
            "q_C",
            "tv_extreme",
            "f_A",
            "f_C",
            "r_A",
            "r_C",
        )
    ]


def measure(lp, lq, ids):
    """All vocabulary coordinates, ell=log(q/p); TV extreme contributions are unnormalized."""
    import torch

    p, q = lp.exp(), lq.exp()
    ell = lq - lp
    r, f = -(p * ell).sum(-1), (q * ell).sum(-1)
    difference = (p - q).abs()
    qt, pt = q.argmax(-1, keepdim=True), p.argmax(-1, keepdim=True)

    def at(x, token):
        return x.gather(1, token)[:, 0]

    values = [
        0.5 * difference.sum(-1),
        r,
        f,
        (p * (-ell - r[:, None])).abs().sum(-1),
        difference.sum(-1),
        at(ell, ids[:, None]),
        -(p * lp).sum(-1),
        -(q * lq).sum(-1),
        (qt == pt)[:, 0].float(),
        at(lp, qt),
        at(lq, qt),
        at(lp, pt),
        at(lq, pt),
        (q * ell.abs()).sum(-1),
        (p * ell.abs()).sum(-1),
        (q * ell.square()).sum(-1),
        (p * ell.square()).sum(-1),
    ]
    for eps in EPSILONS:
        a, c = ell > eps, ell < -eps
        b = ~(a | c)
        values.extend(
            [
                (p * a).sum(-1),
                (p * b).sum(-1),
                (p * c).sum(-1),
                (q * a).sum(-1),
                (q * b).sum(-1),
                (q * c).sum(-1),
                0.5 * (difference * (a | c)).sum(-1),
                (q * ell * a).sum(-1),
                (q * ell * c).sum(-1),
                -(p * ell * a).sum(-1),
                -(p * ell * c).sum(-1),
            ]
        )
    out = torch.stack(values, -1)
    if not torch.isfinite(out).all() or (out[:, 1:3] < -1e-4).any() or (out[:, 0] > 1.00001).any():
        raise ValueError("Nonfinite/invalid full-vocab metric")
    return out


def artifact(path, payload, identity):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    immutable(path.with_name(path.name + ".receipt.json"), dict(identity=identity, sha256=core.sha(path)))


def verified(path, identity):
    receipt = path.with_name(path.name + ".receipt.json")
    if not receipt.exists():
        return False
    r = core.read(receipt)
    if r["identity"] != identity or r["sha256"] != core.sha(path):
        raise ValueError(f"Committed artifact changed: {path}")
    return True


def efficient_fp32_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Explicit GQA expansion avoids CUDA SDPA's FP32 GQA dense-math fallback."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if attention_mask is not None or dropout or query.shape[-2] != key.shape[-2]:
        raise ValueError("Only full causal singleton histories without padding/cache/dropout are audited")
    groups = module.num_key_value_groups
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    backend = SDPBackend.EFFICIENT_ATTENTION if query.is_cuda else SDPBackend.MATH
    with sdpa_kernel(backend):
        out = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=True,
            dropout_p=0.0,
            scale=scaling,
        )
    return out.transpose(1, 2).contiguous(), None


def load_scoring(path):
    """FP32 arithmetic on the original committed checkpoint values; no BF16 autocast."""
    import torch

    from examples.mirroropd.research.backends.hf_models import load

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    from transformers import AttentionInterface

    AttentionInterface.register("mirror_fixed_fp32", efficient_fp32_attention)
    model = load(path=path, attention="sdpa").float()
    model.set_attn_implementation("mirror_fixed_fp32")
    return model


def scoring_hidden(model, rows, *, pad_id):
    import torch

    if len(rows) != 1:
        raise ValueError("Audited FP32 path accepts singleton histories only")
    row = rows[0]
    ids = row["prompt_ids"] + row["response_ids"][:-1]
    output = model.get_decoder()(
        input_ids=torch.tensor([ids], device=model.get_input_embeddings().weight.device),
        use_cache=False,
    ).last_hidden_state
    return output[0, len(row["prompt_ids"]) - 1 :]


def cache(index):
    import torch

    from examples.mirroropd.launchers.offline_evaluation import model_inventory

    plan, pool = core.read(RUN / "plan.json"), histories()
    if model_inventory(plan["teacher"]) != plan["teacher_inventory"]:
        raise ValueError("Teacher changed")
    run, swanlab = tracking(f"cache-{index}", "teacher")
    started = time.time()
    teacher = load_scoring(plan["teacher"])
    shards, count = {}, 0
    headpath = RUN / "teacher/head.pt"
    # Only shard zero writes the shared head; scorers depend on all cache shards.
    if index == 0 and not verified(headpath, digest(plan["teacher_inventory"])):
        artifact(headpath, teacher.get_output_embeddings().weight.detach().cpu(), digest(plan["teacher_inventory"]))
    with torch.inference_mode():
        for number in range(index, len(pool), plan["cache_shards"]):
            row = pool[number]
            path = RUN / "teacher" / f"{number:04d}.pt"
            if not verified(path, row["identity"]):
                hq = scoring_hidden(teacher, [row], pad_id=151643)
                selected = []
                for start in range(0, len(hq), plan["projection_chunk"]):
                    end = min(len(hq), start + plan["projection_chunk"])
                    positions = [p - start for p in row["selected_positions"] if start <= p < end]
                    if positions:
                        lq = (hq[start:end] @ teacher.get_output_embeddings().weight.T).float().log_softmax(-1)
                        selected.append(lq[positions].cpu())
                artifact(path, dict(hidden=hq.cpu(), selected_logq=torch.cat(selected)), row["identity"])
            shards[str(path)] = core.read(path.with_name(path.name + ".receipt.json"))["sha256"]
            count += 1
            swanlab.log(dict(completed=count, seconds=time.time() - started), step=count)
            core.write(RUN / f"cache-{index}-progress.json", dict(histories=count, seconds=time.time() - started))
            print("teacher", index, number, flush=True)
    finish_tracking(run, swanlab, f"cache-{index}", "teacher")
    immutable(RUN / f"cache-{index}-complete.json", dict(shards=shards, pool_sha256=core.sha(RUN / "pool.json")))


def smoke():
    import torch

    plan, pool = core.read(RUN / "plan.json"), histories()
    run, swanlab = tracking("sanity", "smoke")
    teacher = load_scoring(plan["teacher"])
    actor = load_scoring(plan["scorers"][0]["model"]["path"])
    started = time.time()
    diagnostics = []
    with torch.inference_mode():
        for row in (
            min(pool, key=lambda r: len(r["response_ids"])),
            max(pool, key=lambda r: len(r["prompt_ids"]) + len(r["response_ids"])),
        ):
            qh = scoring_hidden(teacher, [row], pad_id=151643)
            ph = scoring_hidden(actor, [row], pad_id=151643)
            lq = (qh[:16] @ teacher.get_output_embeddings().weight.T).log_softmax(-1)
            lp = (ph[:16] @ actor.get_output_embeddings().weight.T).log_softmax(-1)
            ids = torch.tensor(row["response_ids"][:16], device=lp.device)
            zero = measure(lq, lq, ids)
            if zero[:, :5].abs().max() > 1e-6:
                raise ValueError("Teacher self test failed")
            short = dict(row, response_ids=row["response_ids"][:16])
            short_h = scoring_hidden(actor, [short], pad_id=151643)
            short_lp = (short_h @ actor.get_output_embeddings().weight.T).log_softmax(-1)
            causal_tv = float(0.5 * (short_lp.exp() - lp.exp()).abs().sum(-1).max())
            changed = dict(row, response_ids=row["response_ids"][:16] + [42] * (len(row["response_ids"]) - 16))
            changed_h = scoring_hidden(actor, [changed], pad_id=151643)[:16]
            changed_lp = (changed_h @ actor.get_output_embeddings().weight.T).log_softmax(-1)
            future_tv = float(0.5 * (changed_lp.exp() - lp.exp()).abs().sum(-1).max())
            if causal_tv > 0.0001 or future_tv > 0.000001:
                raise ValueError(f"FP32 prefix consistency failed: length={causal_tv}, future={future_tv}")
            values = measure(lp, lq, ids)
            if not torch.allclose(values[:, 4], 2 * values[:, 0], atol=1e-6):
                raise ValueError("TV/full FKL logit gradient identity failed")
            diagnostic = dict(
                history=row["identity"],
                tokens=len(row["response_ids"]),
                causal_max_tv=causal_tv,
                future_changed_max_tv=future_tv,
                peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                elapsed_seconds=time.time() - started,
            )
            diagnostics.append(diagnostic)
            swanlab.log({k: v for k, v in diagnostic.items() if isinstance(v, int | float)})
            del qh, ph, short_h, changed_h
            print(json.dumps(diagnostic), flush=True)
    finish_tracking(run, swanlab, "sanity", "smoke")
    immutable(
        RUN / "smoke-complete.json",
        dict(
            precision="FP32 weights/decoder/projection/normalization; TF32 disabled; original checkpoint values",
            diagnostics=diagnostics,
            causal_max_tv=max(d["causal_max_tv"] for d in diagnostics),
            teacher_self_max=0,
            seconds=time.time() - started,
        ),
    )


def score(index):
    import torch

    from examples.mirroropd.launchers.offline_evaluation import model_inventory

    plan, pool = core.read(RUN / "plan.json"), histories()
    spec = plan["scorers"][index]
    if model_inventory(spec["model"]["path"]) != spec["model"]["files"]:
        raise ValueError("Scoring snapshot changed")
    run, swanlab = tracking(spec["name"], "score")
    actor = load_scoring(spec["model"]["path"])
    headpath = RUN / "teacher/head.pt"
    if not verified(headpath, digest(plan["teacher_inventory"])):
        raise ValueError("Missing committed teacher head")
    qhead = torch.load(headpath, map_location="cuda:0", weights_only=True)
    started, shards, total = time.time(), {}, 0
    with torch.inference_mode():
        for number, row in enumerate(pool):
            identity = digest([row["identity"], spec["model"]["identity"], core.sha(RUN / "plan.json")])
            path = RUN / spec["name"] / "tokens" / f"{number:04d}.parquet"
            vector = path.with_suffix(".pt")
            if verified(path, identity) and verified(vector, identity):
                shards[str(path)] = core.sha(path)
                total += len(row["response_ids"])
                continue
            qpath = RUN / "teacher" / f"{number:04d}.pt"
            if not verified(qpath, row["identity"]):
                raise ValueError("Missing teacher history cache")
            saved = torch.load(qpath, map_location="cpu", weights_only=True)
            qh = saved["hidden"].to("cuda:0")
            ph = scoring_hidden(actor, [row], pad_id=151643)
            ids = row["response_ids"]
            if len(ph) != len(ids) or len(qh) != len(ids):
                raise ValueError("Response alignment mismatch")
            values, selected = [], []
            for start in range(0, len(ids), plan["projection_chunk"]):
                end = min(len(ids), start + plan["projection_chunk"])
                lp = (ph[start:end] @ actor.get_output_embeddings().weight.T).float().log_softmax(-1)
                lq = (qh[start:end] @ qhead.T).float().log_softmax(-1)
                token = torch.tensor(ids[start:end], device=lp.device)
                values.append(measure(lp, lq, token).cpu().numpy())
                positions = [p - start for p in row["selected_positions"] if start <= p < end]
                if positions:
                    selected.append(lp[positions].cpu())
            frame = pd.DataFrame(np.concatenate(values), columns=metric_names())
            frame["position"] = np.arange(1, len(ids) + 1, dtype=np.int32)
            frame["token_id"] = ids
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp.parquet")
            frame.to_parquet(temporary, index=False)
            temporary.replace(path)
            immutable(path.with_name(path.name + ".receipt.json"), dict(identity=identity, sha256=core.sha(path)))
            artifact(vector, dict(positions=row["selected_positions"], logp=torch.cat(selected)), identity)
            shards[str(path)] = core.sha(path)
            total += len(ids)
            del ph, qh, saved, lp, lq
            swanlab.log(
                dict(
                    responses=number + 1,
                    tokens=total,
                    mean_tv=float(frame.tv.mean()),
                    mean_rkl=float(frame.rkl.mean()),
                    mean_fkl=float(frame.fkl.mean()),
                    seconds=time.time() - started,
                ),
                step=number,
            )
            core.write(
                RUN / spec["name"] / "progress.json",
                dict(histories=number + 1, tokens=total, seconds=time.time() - started),
            )
            print(spec["name"], number + 1, "/", len(pool), flush=True)
    finish_tracking(run, swanlab, spec["name"], "score")
    immutable(
        RUN / spec["name"] / "score-complete.json",
        dict(
            shards=shards,
            histories=len(pool),
            tokens=total,
            pool_sha256=core.sha(RUN / "pool.json"),
            plan_sha256=core.sha(RUN / "plan.json"),
        ),
    )


def validate_source():
    path = Path(os.environ.get("MIRROROPD_FIXED_EXECUTION_SOURCE", str(RUN / "execution-source.json")))
    if not path.exists():
        return
    for source, expected in core.read(path)["dependencies"].items():
        if core.sha(source) != expected:
            raise ValueError(f"Frozen execution dependency changed: {source}")


def submit():
    from gpu_guard.scheduler import job_status, submit_graph

    from examples.mirroropd.launchers.evaluation_runtime import runtime_env

    if not os.environ.get("SWANLAB_API_KEY"):
        raise RuntimeError("Online tracking authentication missing")
    previous = sorted(RUN.glob("submission-*/hq-job.json"))
    if previous:
        status = job_status(core.read(previous[-1])["job_id"])
        if status["state"] not in {"complete", "failed", "canceled", "aborted"} or not status["occupancy_restored"]:
            raise RuntimeError("Owned job must be terminal and guardian reclaimed before retry")
        if any(not e.get("occupancy_restored") for e in status["executions"]):
            raise RuntimeError("Outstanding guardian execution receipts")
    output = RUN / f"submission-{len(previous) + 1:03d}"
    source_dir = output / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    own_files = [
        Path(__file__),
        Path(__file__).with_name("qwen_fixed_prefix_report.py"),
        Path(__file__).parents[1] / "reuse_budget/report_templates/fixed-prefix.md.in",
    ]
    for source in own_files:
        target = source_dir / source.relative_to(Path(__file__).parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError("Frozen study source changed; retain original execution")
        target.write_bytes(source.read_bytes())
    dependencies = core.read(RUN / "plan.json")["dependencies"]
    dependencies[str(RUN / "measurement-protocol.json")] = core.sha(RUN / "measurement-protocol.json")
    dependencies |= {str(p): core.sha(p) for p in own_files}
    dependencies |= {str(p): core.sha(p) for p in source_dir.rglob("*") if p.is_file()}
    immutable(
        output / "execution-source.json",
        dict(
            dependencies=dependencies,
            plan_sha256=core.sha(RUN / "plan.json"),
            precision="FP32 scoring; TF32 disabled",
            previous_execution=str(RUN / "execution-source.json"),
            numerical_diagnostic_sha256=core.sha(RUN / "precision-diagnostic.json"),
        ),
    )
    tasks = []

    def add(phase, index=None, deps=(), gpu=True):
        ident = len(tasks)
        command = [sys.executable, str(source_dir / Path(__file__).name), phase]
        if index is not None:
            command += ["--task", str(index)]
        if gpu:
            command = [
                sys.executable,
                "-m",
                "gpu_guard",
                "run",
                "--log",
                str(output / f"guard-{ident}.log"),
                "--",
                *command,
            ]
        tasks.append(
            dict(
                id=ident,
                phase=phase,
                deps=list(deps),
                command=command,
                log=str(output / f"hq-{ident}-{phase}.log"),
                resources={"cpus": 6 if gpu else 4, "mem": 65536 if gpu else 24576}
                | ({"gpus/nvidia": 1} if gpu else {}),
            )
        )
        return ident

    generation = [
        add("generate", i)
        for i, spec in enumerate(core.read(RUN / "plan.json")["generation"])
        if not (RUN / spec["name"] / "generation/generation-complete.json").exists()
    ]
    freeze_deps = generation
    if not (RUN / "pool-complete.json").exists():
        freeze_deps = [add("freeze", deps=generation, gpu=False)]
    sanity_deps = freeze_deps
    if not (RUN / "smoke-complete.json").exists():
        sanity_deps = [add("smoke", deps=freeze_deps)]
    cached = [add("cache", i, sanity_deps) for i in range(4) if not (RUN / f"cache-{i}-complete.json").exists()]
    scoring = [
        add("score", i, sorted(set(cached + sanity_deps)))
        for i, spec in enumerate(core.read(RUN / "plan.json")["scorers"])
        if not (RUN / spec["name"] / "score-complete.json").exists()
    ]
    if not (RUN / "report-complete.json").exists():
        add("render", deps=scoring, gpu=False)
    if not tasks:
        raise RuntimeError("All work is committed; no terminal resubmission")
    environment = runtime_env(RUN) | dict(
        VLLM_PLUGINS="",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        TOKENIZERS_PARALLELISM="false",
        SWANLAB_MODE="online",
        SWANLAB_API_KEY=os.environ["SWANLAB_API_KEY"],
        PYTHONUNBUFFERED="1",
        MPLBACKEND="Agg",
        MIRROROPD_FIXED_EXECUTION_SOURCE=str(output / "execution-source.json"),
    )
    receipt = submit_graph(tasks, name=RUN.name, cwd=core.ROOT, environment=environment, output=output)
    core.write(
        RUN / "latest-submission.json",
        dict(
            receipt=str(output / "hq-job.json"),
            job=receipt["job_id"],
            execution_source=str(output / "execution-source.json"),
            source=str(source_dir / Path(__file__).name),
        ),
    )
    print(json.dumps(dict(job_id=receipt["job_id"], server_uid=receipt["server_uid"], tasks=len(tasks))))


def watch():
    from gpu_guard import lock
    from gpu_guard.scheduler import job_status, server_dir

    monitor = Path(os.environ.get("MIRROROPD_FIXED_MONITOR_DIR", str(RUN / "monitor")))
    monitor.mkdir(parents=True, exist_ok=True)
    with lock(monitor / "observer.lock", wait=False):
        if (monitor / "terminal-delivered.json").exists():
            return
        last = (
            core.read(monitor / "hook-state.json")
            if (monitor / "hook-state.json").exists()
            else dict(last_hook=time.time())
        )
        while True:
            try:
                receipt = core.read(core.read(RUN / "latest-submission.json")["receipt"])
                if core.read(server_dir() / "hq-current/access.json")["server_uid"] != receipt["server_uid"]:
                    raise RuntimeError("HQ server identity changed")
                status = job_status(receipt["job_id"])
                terminal = status["state"] in {"complete", "failed", "canceled", "aborted"}
                gpu_ids = {t["id"] for t in receipt["tasks"] if t.get("resources", {}).get("gpus/nvidia")}
                required = {
                    f"{receipt['server_uid']}:{receipt['job_id']}:{t['id']}"
                    for t in status["tasks"]
                    if t["id"] in gpu_ids and t.get("started_at")
                }
                restored = {e["key"] for e in status["executions"] if e.get("occupancy_restored")}
                terminal = terminal and status["occupancy_restored"] and required <= restored
                active = any(t["state"] == "running" for t in status["tasks"])
                progress = {
                    s["name"]: core.read(RUN / s["name"] / "progress.json")
                    if (RUN / s["name"] / "progress.json").exists()
                    else None
                    for s in core.read(RUN / "plan.json")["scorers"]
                }
                core.write(
                    monitor / "inspection-latest.json",
                    dict(time=time.time(), status=status, progress=progress, terminal=terminal),
                )
                core.write(monitor / "hook-state.json", last)
                if terminal or (active and time.time() - last["last_hook"] >= 1200):
                    reason = "terminal" if terminal else "periodic"
                    message = (
                        f"[User-authorized 20-minute fixed-prefix transition inspection] root={RUN}; "
                        f"job={receipt['job_id']}; server_uid={receipt['server_uid']}; reason={reason}. "
                        f"Read automation-policy.json, plan.json, {monitor}/inspection-latest.json and "
                        "owned stage errors/progress. "
                        "Inspect online SwanLab, owned GPU workers and guardian reclaim; preserve "
                        "successful outputs and unrelated jobs. "
                        "Report 22-source generation, fixed-pool and 21-scorer full-token coverage. "
                        "Diagnose/retry only failed owned stages after reclaim. "
                        "Finish paired TV/FKL/RKL/logratio figures, transitions and detailed "
                        "repository loss/gradient report. Queued silent; terminal once, no monitor "
                        "restart."
                    )
                    command = [
                        "codex",
                        "queue",
                        "--thread",
                        os.environ["CODEX_THREAD_ID"],
                        "--message",
                        message,
                        "--resume",
                    ]
                    if os.environ.get("CODEX_QUEUE_REMOTE"):
                        command += ["--remote", os.environ["CODEX_QUEUE_REMOTE"]]
                    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
                    if "warning" in (result.stdout + result.stderr).lower():
                        raise RuntimeError(result.stdout + result.stderr)
                    last = dict(last_hook=time.time(), reason=reason, job=receipt["job_id"])
                    core.write(monitor / "hook-state.json", last)
                    if terminal:
                        core.write(monitor / "terminal-delivered.json", last)
                        return
            except Exception as error:
                core.write(monitor / "error.json", dict(time=time.time(), error=repr(error)))
            time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "generate", "freeze", "cache", "smoke", "score", "submit", "watch", "render")
    )
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    if args.action not in {"prepare", "submit", "watch"}:
        validate_source()
    if args.action in {"generate", "cache", "score"}:
        globals()[args.action](args.task)
    elif args.action == "render":
        # Frozen sibling is authoritative inside scheduler execution; normal module import supports local analysis.
        if (Path(__file__).parent / "qwen_fixed_prefix_report.py").exists() and "submission-" in str(__file__):
            from qwen_fixed_prefix_report import render
        else:
            from examples.mirroropd.research.studies.rkl_optimizers.qwen_fixed_prefix_report import render
        render()
    else:
        globals()[args.action]()


if __name__ == "__main__":
    main()
