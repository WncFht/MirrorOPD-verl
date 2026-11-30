# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""One bounded collection/actor case, independent of the campaign CLI."""

import concurrent.futures as cf
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from examples.mirroropd.benchmarks.common.artifacts import write_json as write
from examples.mirroropd.benchmarks.gpu_scheduling.harness.batching import Broker, ReplicaBroker
from examples.mirroropd.research.runtime.source import environment as source_environment


def trial(clients, config, prompts, output):
    capture = config.get("reuse_decoder_hidden", False)
    alignment = config.get("hidden_alignment", "token_views")
    if alignment not in ("token_views", "batched") or (alignment == "batched" and not capture):
        raise ValueError("Batched hidden alignment requires the explicit decoder capture experiment")
    if capture and (
        config.get("replay")
        or config["placement"] != "resident_round"
        or not config["score_cache"]
        or config["stats_mode"] != "paired"
        or config.get("chunk_policy", "fixed") != "fixed"
        or config.get("temperature", 1.0) != 1.0
        or config["chunk"] <= 0
    ):
        raise ValueError("Decoder-hidden experiment requires real round-based, cached raw-softmax fixed chunks")
    if config["placement"] == "phased" and (config["score_cache"] or config.get("native_session")):
        raise ValueError("Phased sleep/offload cannot preserve live rollout/scorer KV")
    if config.get("replay") and config.get("native_session"):
        raise ValueError("Fixed trace scoring does not exercise native rollout sessions")
    output.mkdir()
    ranks = list(range(8))
    tc = config["teacher_count"]
    teacher_ranks = config["teacher_ranks"]
    rollout_ranks = config["rollout_ranks"]
    if capture and math.ceil(len(prompts) / len(rollout_ranks)) * config["chunk"] > 8192:
        raise ValueError("A decode wave exceeds the bounded hidden capacity on a rollout replica")
    definition = dict(config, op="configure", rollout_ranks=rollout_ranks)
    setup_start = time.time()
    residency = clients.all(ranks, definition)
    clients.all(ranks, dict(op="reset"))
    setup_end = time.time()
    write(
        output / "config.json",
        config
        | dict(
            setup_started=setup_start, setup_ended=setup_end, setup_seconds=setup_end - setup_start, residency=residency
        ),
    )
    phase_events = []

    def event(name, fn):
        start = time.time()
        result = fn()
        phase_events.append(dict(phase=name, start=start, end=time.time()))
        return result

    tensor_parallel = config.get("teacher_parallel") == "tp"
    if config.get("teacher_parallel") == "replica":
        broker = ReplicaBroker(
            clients, teacher_ranks, config.get("score_batch_size", 1), config.get("score_wait_ms", 0)
        )
    else:
        broker = Broker(
            clients,
            teacher_ranks,
            config.get("score_batch_size", 1),
            tensor_parallel=tensor_parallel,
            wait_ms=config.get("score_wait_ms", 0),
        )
    trajectories = [
        dict(id=f"row-{i}", slot=i, prompt=p, response=[], offset=0, cumulative=0.0) for i, p in enumerate(prompts)
    ]
    replay = (
        {row["id"]: row for row in json.loads(Path(config["replay"]).read_text())} if config.get("replay") else None
    )
    if replay and any(row["prompt"] != replay[row["id"]]["prompt"] for row in trajectories):
        raise ValueError("Replay must preserve the exact prompt/token coordinates")
    generation, score_records = [], []
    cap, chunk = config["cap"], config["chunk"]
    started = time.time()
    clients.all(ranks, dict(op="case_begin", name=config["name"]))

    def generate(row):
        remaining = cap - len(row["response"])
        offset = len(row["response"])
        advance = chunk
        if config.get("chunk_policy") == "budget_rate" and offset:
            if config["budget"] is None:
                raise ValueError("Budget-rate scheduling requires a finite stopping budget")
            rate = row["recent_positive_delta_rate"]
            lower, upper = config["chunk_min"], config["chunk_max"]
            if not 0 < lower <= upper or not 0 < config["chunk_safety"] <= 1:
                raise ValueError("Invalid budget-rate chunk limits or safety fraction")
            advance = (
                int(config["chunk_safety"] * max(0, config["budget"] - row["cumulative"]) / rate) if rate > 0 else upper
            )
            advance = max(lower, min(upper, advance))
        command = dict(
            op="generate",
            prefix=row["prompt"] + row["response"],
            length=min(advance, remaining) if advance else remaining,
            request_id=f"{output.name}-{row['id']}-{offset}",
            seed=43 + row["slot"] * 100003 + offset,
            temperature=config.get("temperature", 1.0),
            ignore_eos=config.get("ignore_eos", False),
            native_session=config.get("native_session", False),
            session_id=f"{output.name}-{row['id']}",
        )
        if replay:
            tokens = replay[row["id"]]["response"][offset : offset + command["length"]]
            if not tokens:
                raise ValueError("Fixed replay does not cover requested token horizon")
            result = dict(
                tokens=tokens,
                sampled_logprobs=[],
                replay=True,
                seconds=0,
                started=time.time(),
                ended=time.time(),
                finish_reason="length",
            )
        else:
            result = clients.call(
                rollout_ranks[row["slot"] % len(rollout_ranks)],
                command,
            )
        generation.append(result | dict(id=row["id"], offset=offset))
        row["offset"] = offset
        row["response"].extend(result["tokens"])
        return result

    def consume(row, generated, scored):
        values = scored["values"]
        if (not values and config.get("stats_mode") != "labels") or not all(
            math.isfinite(v) for value in values for v in value
        ):
            raise ValueError("Invalid score statistics")
        if config.get("stats_mode") == "labels" and config["budget"] is not None:
            raise ValueError("Signal stopping requires paired statistics")
        decision = scored.get("decision")
        if config["stats_mode"] != "labels":
            if decision is None:
                raise ValueError("Current paired scoring requires an explicit GPU budget decision")
            if config["budget"] is None:
                row["cumulative"] += decision["cumulative"]
            else:
                row["cumulative"] = decision["cumulative"]
            if config.get("chunk_policy") == "budget_rate":
                row["recent_positive_delta_rate"] = decision["positive_delta_rate"]
        score_records.append(scored)
        if decision is not None and decision["stopped"]:
            row["retained"] = decision["retained"]
            row["finish"] = "signal"
            return False
        if generated["finish_reason"] == "stop" or len(row["response"]) >= cap:
            row["retained"] = len(row["response"])
            row["finish"] = "eos" if generated["finish_reason"] == "stop" else "cap"
            return False
        return True

    def release(row):
        if config.get("native_session"):
            clients.call(
                rollout_ranks[row["slot"] % len(rollout_ranks)],
                dict(op="release_session", id=f"{output.name}-{row['id']}"),
            )
        if tensor_parallel:
            clients.all(teacher_ranks, dict(op="release", id=row["id"]))
        else:
            owner = (row["slot"] // config.get("score_batch_size", 1)) % tc
            clients.call(teacher_ranks[owner], dict(op="release", id=row["id"]))

    def one(row):
        while True:
            generated = generate(row)
            scored = broker.submit(dict(row)).result()
            if not consume(row, generated, scored):
                release(row)
                return

    try:
        if config["placement"] in ("phased", "resident_round"):
            active = trajectories[:]
            while active:
                generated = event(
                    "generation",
                    lambda active=active: list(clients.pool.map(generate, active)),
                )
                score_inputs = [dict(row) for row in active]
                if capture:
                    if alignment == "batched":
                        from examples.mirroropd.benchmarks.gpu_scheduling.harness.hidden_alignment import (
                            align_chunk,
                            index_wave,
                        )
                    else:
                        from verl.workers.rollout.vllm_rollout.decoder_hidden_client import align_chunk, index_wave

                    payloads = event(
                        "decoder_hidden_drain",
                        lambda: clients.all(rollout_ranks, dict(op="drain_decoder_hidden")),
                    )

                    def align_wave(payloads=payloads, score_inputs=score_inputs):
                        lookup = index_wave(payloads)
                        for row in score_inputs:
                            owner = f"{output.name}-{row['id']}"
                            if not config.get("native_session"):
                                owner += f"-{row['offset']}"
                            row["decoder_hidden"] = align_chunk(
                                lookup,
                                owner=owner,
                                prompt_length=len(row["prompt"]),
                                offset=row["offset"],
                                actions=row["response"][row["offset"] :],
                            )
                        if lookup:
                            raise ValueError("Decoder capture returned unowned or stale positions")

                    event("decoder_hidden_align", align_wave)
                if config["placement"] == "phased":
                    event("rollout_sleep", lambda: clients.all(rollout_ranks, dict(op="sleep")))
                    event("teacher_student_load", lambda: clients.all(teacher_ranks, dict(op="load")))
                pending = [broker.submit(row) for row in score_inputs]
                scored = event("score", lambda pending=pending: [future.result() for future in pending])
                survivors = []
                for row, gen, score in zip(active, generated, scored, strict=True):
                    if consume(row, gen, score):
                        survivors.append(row)
                    else:
                        release(row)
                active = survivors
                if config["placement"] == "phased":
                    event("teacher_student_offload", lambda: clients.all(teacher_ranks, dict(op="unload")))
                    if active:
                        event("rollout_wake", lambda: clients.all(rollout_ranks, dict(op="wake")))
        else:
            with cf.ThreadPoolExecutor(max_workers=len(trajectories)) as request_pool:
                futures = [request_pool.submit(one, row) for row in trajectories]
                for future in futures:
                    future.result()
    finally:
        broker.close()
    # Either free all cards for training or explicitly test retaining the teacher
    # and rollout allocations during a real actor update. Never equate the two.
    if config.get("handoff") == "teacher_resident":
        event("handoff_rollout_sleep", lambda: clients.all(rollout_ranks, dict(op="sleep")))
        event("handoff_student_offload", lambda: clients.all(ranks, dict(op="park_student")))
    elif config.get("handoff") != "retain":
        event("handoff_rollout_sleep", lambda: clients.all(rollout_ranks, dict(op="sleep")))
        event("handoff_scorer_offload", lambda: clients.all(teacher_ranks, dict(op="unload")))
    else:
        event("handoff_trim", lambda: clients.all(ranks, dict(op="trim")))
    device_memory = clients.all(ranks, dict(op="case_end"))
    ended = time.time()
    write(output / "device-memory.json", device_memory)
    write(output / "events.json", phase_events)
    write(output / "generation.json", generation)
    write(output / "scores.json", score_records)
    write(output / "waves.json", [r for r in broker.results if "wave_start" in r])
    for row in trajectories:
        row["sha256"] = hashlib.sha256(json.dumps(row["response"]).encode()).hexdigest()
    write(output / "trajectories.json", trajectories)
    if config.get("export_labels"):
        # Benchmark handoff artifact; filesystem time is outside collection timing.
        clients.all(teacher_ranks, dict(op="export_labels", destination=str(output / "labels"), rows=trajectories))
    sampled_lp_errors = []
    for row in score_records:
        if not row["values"]:
            continue
        matching = next(g for g in generation if g["id"] == row["id"] and g["offset"] == row["offset"])
        if matching.get("replay"):
            continue
        sampled_lp_errors.extend(
            abs(lp - value[1]) for lp, value in zip(matching["sampled_logprobs"], row["values"], strict=True)
        )
    summary = dict(
        scope="fixed_trace_gpu_scoring" if replay else "real_vllm_collection",
        started=started,
        ended=ended,
        seconds=ended - started,
        activation_seconds=max(row.get("activation_seconds", 0) for row in residency),
        activation_plus_collection_seconds=(
            ended - started + max(row.get("activation_seconds", 0) for row in residency)
        ),
        retained_tokens=sum(row["retained"] for row in trajectories),
        generated_tokens=sum(len(row["response"]) for row in trajectories),
        forwarded_tokens=sum(row["forwarded_tokens"] for row in score_records),
        finish_counts={kind: sum(row["finish"] == kind for row in trajectories) for kind in ("signal", "eos", "cap")},
        behavior_verified=False,
        student_statistics_source="decoder_hidden_fp32_head" if capture else "HF_recomputed",
        behavior_note=(
            ("Decoder hidden with FP32 head. " if capture else "HF raw-distribution recomputation; same weights. ")
            + "Action agreement is not full-distribution proof. "
            "Stopping is a raw-policy proxy if decoding transforms the distribution."
        ),
        sampled_logprob_abs_error_max=max(sampled_lp_errors, default=None),
        sampled_logprob_abs_error_mean=sum(sampled_lp_errors) / len(sampled_lp_errors) if sampled_lp_errors else None,
    )
    write(output / "summary.json", summary)
    if config.get("actor_steps"):
        if not config.get("export_labels"):
            raise ValueError("A real actor validation requires exported labels from this exact collection")
        actor_start = time.time()
        actor_count = config.get("actor_count", 8)
        if actor_count == 8:
            actor_result = clients.all(
                ranks,
                dict(
                    op="train",
                    case=str(output),
                    steps=config["actor_steps"],
                    statistics=config.get("actor_statistics", "alternate"),
                    resident_updates=config.get("actor_resident_updates", True),
                ),
            )
        else:
            if config["batch"] % actor_count:
                raise ValueError("Dedicated teacher comparison needs an equal actor batch per rank")
            if config.get("handoff") not in ("retain", "teacher_resident") or actor_count + tc != 8:
                raise ValueError("Split actor validation must preserve the dedicated teacher partition")
            environment = source_environment(clients.root / "source", Path(__file__).resolve().parents[5])
            environment["CUDA_VISIBLE_DEVICES"] = ",".join(environment["CUDA_VISIBLE_DEVICES"].split(",")[:actor_count])
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={actor_count}",
                "--module",
                "examples.mirroropd.benchmarks.gpu_scheduling.harness.actor",
                "--case",
                str(output),
                "--student",
                config["student"],
                "--output",
                str(output / "actor"),
                "--steps",
                str(config["actor_steps"]),
                "--statistics",
                config.get("actor_statistics", "alternate"),
            ]
            if config.get("numa_local"):
                command.append("--numa-local")
            if not config.get("actor_resident_updates", True):
                command.append("--no-resident-updates")
            with (output / "actor.log").open("w") as log:
                result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
            actor_result = dict(returncode=result.returncode, actor_count=actor_count)
            write(output / "actor-exit.json", dict(started=actor_start, ended=time.time(), result=actor_result))
            if result.returncode:
                raise RuntimeError("Dedicated actor validation failed; inspect " + str(output / "actor.log"))
        write(output / "actor-exit.json", dict(started=actor_start, ended=time.time(), ranks=actor_result))
    return summary
