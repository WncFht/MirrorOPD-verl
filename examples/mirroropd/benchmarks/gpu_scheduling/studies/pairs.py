# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Build bounded Flash-OPD pair experiments using explicitly resolved local models.

This measures scheduling with our full-vocabulary signal, not the paper's training
accuracy or its top-k controller. Each student has an independent worker lifetime.
"""

import argparse
import json
from pathlib import Path

from examples.mirroropd.benchmarks.gpu_scheduling.harness.topology import device_roles


def cases(teacher, cap):
    common = dict(
        teacher=str(teacher.resolve()),
        teacher_parallel="fsdp",
        score_batch_size=8,
        score_wait_ms=10,
        cap=2048,
        batch=64,
        temperature=0.0,
        ignore_eos=True,
        numa_local=True,
        cuda_graph=True,
        statistics_impl="collector",
    )
    layouts = [(8, "phased"), (8, "resident_round"), (8, "resident_pipeline")]
    layouts += [(count, "split_pipeline") for count in (1, 2, 4)]
    result = []

    def add(name, count=8, placement="resident_round", **changes):
        item = common | dict(
            name=name,
            teacher_count=count,
            placement=placement,
            score_cache=False,
            stats_mode="labels",
            budget=None,
            chunk=0,
        )
        result.append(item | changes)

    for repeat in (0, 1):
        for count, placement in layouts[:: (-1 if repeat else 1)]:
            prefix = f"{placement}-{count}"
            add(f"{prefix}-labels-r{repeat}", count, placement)
            if placement != "phased":
                add(
                    f"{prefix}-stop-r{repeat}",
                    count,
                    placement,
                    stats_mode="paired",
                    chunk=512,
                    budget=512,
                    score_cache=True,
                    native_session=True,
                )
    for count in (8, 2, 4):
        placement = "resident_pipeline" if count == 8 else "split_pipeline"
        for stopping in (False, True):
            add(
                f"replica{count}-{'stop' if stopping else 'labels'}",
                count,
                placement,
                teacher_parallel="replica",
                stats_mode="paired" if stopping else "labels",
                chunk=512 if stopping else 0,
                budget=512 if stopping else None,
                score_cache=stopping,
                native_session=stopping,
            )
    for chunk in (128, 512, 2048):
        for budget in (128, 512, 2048):
            if chunk == 512 and budget == 512:
                continue
            add(
                f"chunk{chunk}-budget{budget}",
                stats_mode="paired",
                chunk=chunk,
                budget=budget,
                score_cache=True,
                native_session=True,
            )
    # Critical-path ablation: paired statistics are unchanged, but the extra
    # full-vocabulary RKL reduction is omitted.  This isolates the cost of
    # online stopping from optional diagnostics and is safe to compare with
    # the shared resident-round stop case: the state sees the same 8 fields.
    add(
        "chunk512-budget512-decision-only",
        stats_mode="paired",
        chunk=512,
        budget=512,
        score_cache=True,
        native_session=True,
        compute_rkl=False,
    )
    for cache in (False, True):
        add(
            f"chunk512-no-stop-cache{cache}",
            stats_mode="paired",
            chunk=512,
            score_cache=cache,
            native_session=True,
        )
    for count, placement, stopping in (
        (8, "phased", False),
        (8, "resident_round", False),
        (8, "resident_round", True),
        (1, "split_pipeline", False),
        (1, "split_pipeline", True),
    ):
        add(
            f"{placement}-{count}-{'stop' if stopping else 'labels'}-cpu-mirror",
            count,
            placement,
            offload_policy="cpu_mirror",
            stats_mode="paired" if stopping else "labels",
            chunk=512 if stopping else 0,
            budget=512 if stopping else None,
            score_cache=stopping,
            native_session=stopping,
        )
    for policy in ("legacy", "cpu_mirror"):
        add(
            f"phased-stop-{policy}",
            placement="phased",
            offload_policy=policy,
            stats_mode="paired",
            chunk=512,
            budget=512,
        )
    for budget in (128, 512, 2048):
        add(
            f"adaptive-budget{budget}",
            stats_mode="paired",
            chunk=128,
            budget=budget,
            score_cache=True,
            native_session=True,
            chunk_policy="budget_rate",
            chunk_min=128,
            chunk_max=2048,
            chunk_rate_window=128,
            chunk_safety=0.8,
        )
    # Greedy fixed workloads isolate scheduling; a separate raw-softmax sampler
    # checks that policy noise/natural EOS does not reverse the layout findings.
    # HF recomputation still requires numerical behavior-identity validation.
    for count, placement in ((8, "resident_round"), (2, "split_pipeline")):
        add(
            f"{placement}-{count}-sampled-full",
            count,
            placement,
            temperature=1.0,
            ignore_eos=False,
        )
        add(
            f"{placement}-{count}-sampled-stop",
            count,
            placement,
            temperature=1.0,
            ignore_eos=False,
            stats_mode="paired",
            chunk=512,
            budget=512,
            score_cache=True,
            native_session=True,
        )
    for count, placement in ((8, "phased"), (8, "resident_round"), (2, "split_pipeline")):
        add(f"{placement}-{count}-natural", count, placement, cap=cap, ignore_eos=False)
        if placement != "phased":
            add(
                f"{placement}-{count}-natural-stop",
                count,
                placement,
                cap=cap,
                ignore_eos=False,
                stats_mode="paired",
                chunk=512,
                budget=512,
                native_session=True,
                score_cache=True,
            )
    for count, placement in ((8, "phased"), (8, "resident_round"), (2, "split_pipeline")):
        add(f"{placement}-{count}-fixed-long", count, placement, cap=cap)
    # Match batch48 for 8/6/4 and batch56 for 8/7 actors. Both stopped and full
    # workloads need real updates; two consecutive outers avoid charging a
    # permanently resident teacher a fresh H2D transfer on every outer.
    for stopping in (False, True):
        for actor_count, teacher_count, batch in ((8, 8, 48), (6, 2, 48), (4, 4, 48), (8, 8, 56), (7, 1, 56)):
            for outer in (0, 1):
                add(
                    f"actor{actor_count}-teacher{teacher_count}-batch{batch}-"
                    f"{'stop' if stopping else 'full'}-outer{outer}",
                    teacher_count,
                    "resident_round" if teacher_count == 8 else "split_pipeline",
                    batch=batch,
                    stats_mode="paired" if stopping else "labels",
                    chunk=512 if stopping else 0,
                    budget=512 if stopping else None,
                    native_session=stopping,
                    score_cache=stopping,
                    handoff="teacher_resident",
                    reuse_residency=outer == 1,
                    export_labels=True,
                    actor_steps=18,
                    actor_count=actor_count,
                )
    for stopping in (False, True):
        for teacher_count in (1, 2, 4):
            for outer in (0, 1):
                add(
                    f"hybrid-actor8-teacher{teacher_count}-{'stop' if stopping else 'full'}-outer{outer}",
                    teacher_count,
                    "split_pipeline",
                    batch=48,
                    stats_mode="paired" if stopping else "labels",
                    chunk=512 if stopping else 0,
                    budget=512 if stopping else None,
                    native_session=stopping,
                    score_cache=stopping,
                    handoff="teacher_resident",
                    reuse_residency=outer == 1,
                    export_labels=True,
                    actor_steps=18,
                    actor_count=8,
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-plan", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    seed = json.loads(args.seed_plan.read_text())
    source = AutoTokenizer.from_pretrained(seed["student"], local_files_only=True)
    target = AutoTokenizer.from_pretrained(args.student, local_files_only=True)
    prompts = []
    for tokens in seed["prompts"]:
        text = source.decode(tokens, skip_special_tokens=False)
        if "<|im_start|>user\n" not in text or "<|im_end|>" not in text:
            raise ValueError("Seed requires an explicit user message, not arbitrary token reinterpretation")
        question = text.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
        # Base Qwen receives the same visible non-thinking message template;
        # R1 uses its own tokenizer's template and special-token IDs.
        if target.chat_template:
            encoded = target.apply_chat_template(
                [dict(role="user", content=question)],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
        else:
            encoded = target.encode(
                "<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False
            )
        prompts.append(encoded)
    student_config = json.loads((args.student / "config.json").read_text())
    teacher_config = json.loads((args.teacher / "config.json").read_text())
    if student_config["vocab_size"] > teacher_config["vocab_size"]:
        raise ValueError("Native statistics require teacher support to cover student")
    if source.get_vocab() != target.get_vocab() and "qwen2" not in student_config["model_type"]:
        raise ValueError("Unexpected tokenizer change requires explicit review")
    teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher, local_files_only=True)
    if teacher_tokenizer.get_vocab() != target.get_vocab():
        raise ValueError("Equal output sizes do not establish teacher/student token alignment")
    plan = dict(
        student=str(args.student.resolve()),
        prompts=prompts,
        cases=[case | dict(student=str(args.student.resolve())) for case in cases(args.teacher, args.cap)],
        numa_local=True,
        cuda_graph=True,
        prompt_preparation="Same frozen questions; student-specific user template; thinking disabled for Qwen3.",
        scope="Scheduling only; our full-vocabulary R controller, not Flash-OPD training reproduction.",
    )
    if student_config["vocab_size"] != teacher_config["vocab_size"]:
        # The laboratory scorer explicitly embeds p with zero extra support.
        # Native actor RKL already preserves the complete teacher normalizer.
        # Its prefix-statistics collector still requires equal projection widths;
        # measure genuine updates without that diagnostic, never condition q.
        for case in plan["cases"]:
            if case.get("actor_steps"):
                case["actor_statistics"] = "off"
        plan["actor_limitation"] = (
            "Unequal native head widths: actor uses full-support RKL with prefix-statistics capture disabled. "
            "Its timings do not measure the optional actor statistics overhead."
        )
    plan["cases"] = [case | device_roles(case["teacher_count"]) for case in plan["cases"]]
    args.output.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Wrote {len(plan['cases'])} cases / {len(prompts)} prompts: {args.output}")


if __name__ == "__main__":
    main()
