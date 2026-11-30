# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Guarded same-token comparison of captured decoder and replayed HF hidden states.

This is a numerical/profiling probe, not a production transport. Both paths use
raw softmax and the same FP32 output projection. Greedy rollout actions do not
make that distribution the behavior distribution.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModel

from verl.trainer.distillation.hidden import FrozenTeacherHead
from verl.trainer.distillation.prefix_statistics import FIELDS, PrefixStatisticsCollector
from verl.utils.linear import project


@torch.no_grad()
def run(args):
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Captured score probe requires guardian ownership")
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__)
    (args.output / source.name).write_bytes(source.read_bytes())
    identity = hashlib.sha256(source.read_bytes()).hexdigest()
    payload = torch.load(args.capture, map_location="cpu", weights_only=False)
    captured = {}
    for row in payload["records"]:
        for key, pos, action, hidden in zip(
            row["request_ids"], row["action_positions"], row["actions"], row["hidden"], strict=True
        ):
            owner = captured.setdefault(key, {})
            if pos in owner:
                raise ValueError("Duplicate captured action position")
            owner[pos] = (int(action[0]), hidden)
    student = (
        AutoModel.from_pretrained(
            payload["model"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        .eval()
        .cuda()
    )
    teacher = (
        AutoModel.from_pretrained(
            args.teacher, local_files_only=True, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        .eval()
        .cuda()
    )
    sh = FrozenTeacherHead(payload["model"]).get(torch.device("cuda"), torch.bfloat16)
    th = FrozenTeacherHead(args.teacher).get(torch.device("cuda"), torch.bfloat16)
    records, values = [], {}

    def timed(fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = fn()
        torch.cuda.synchronize()
        return output, time.perf_counter() - start

    def statistics(hs, ht, actions):
        sink = PrefixStatisticsCollector(actions, compute_rkl=True)
        for begin in range(0, len(actions), 64):
            p = project(hs[begin : begin + 64], sh)
            q = project(ht[begin : begin + 64], th)
            if p.shape[-1] > q.shape[-1]:
                raise ValueError("Student vocabulary exceeds teacher vocabulary")
            if p.shape[-1] < q.shape[-1]:
                p = torch.nn.functional.pad(p, (0, q.shape[-1] - p.shape[-1]), value=-torch.inf)
            sink.observe(p, q)
        return sink.finish(), sink.rkl

    for key, outputs in payload["outputs"].items():
        prompt = payload["prompts"][key]
        expected = list(range(len(prompt), len(prompt) + len(outputs)))
        if sorted(captured[key]) != expected or [captured[key][i][0] for i in expected] != outputs:
            raise ValueError("Captured owners/actions/positions do not align with replay")
        hc, h2d = timed(lambda key=key, expected=expected: torch.stack([captured[key][i][1] for i in expected]).cuda())
        ids = torch.tensor([prompt + outputs[:-1]], device="cuda")
        actions = torch.tensor(outputs, device="cuda", dtype=torch.int64)
        begin = len(prompt) - 1
        ht, teacher_seconds = timed(lambda ids=ids, begin=begin: teacher(ids).last_hidden_state[0, begin:])
        hs, student_seconds = timed(lambda ids=ids, begin=begin: student(ids).last_hidden_state[0, begin:])
        # Warm the fixed projection shape before timing either alternative.
        statistics(hc, ht, actions)
        (a, ar), reused_seconds = timed(lambda hc=hc, ht=ht, actions=actions: statistics(hc, ht, actions))
        (b, br), replayed_seconds = timed(lambda hs=hs, ht=ht, actions=actions: statistics(hs, ht, actions))
        ra, rb = a[:, 6].clamp_min(0).cumsum(0), b[:, 6].clamp_min(0).cumsum(0)
        cuts = {}
        for budget in (32, 128, 512, 2048):

            def first(curve, threshold=budget):
                found = (curve > threshold).nonzero().flatten()
                return int(found[0]) if len(found) else len(curve)

            cuts[str(budget)] = dict(captured=first(ra), replayed=first(rb))
        records.append(
            dict(
                owner=key,
                tokens=len(outputs),
                teacher_seconds=teacher_seconds,
                replayed_student_seconds=student_seconds,
                captured_h2d_seconds=h2d,
                captured_projection_statistics_seconds=reused_seconds,
                replayed_projection_statistics_seconds=replayed_seconds,
                hidden_max_absolute_error=float((hc.float() - hs.float()).abs().max()),
                field_max_absolute_error=dict(zip(FIELDS, (a - b).abs().amax(0).tolist(), strict=True)),
                rkl_max_absolute_error=float((ar - br).abs().max()),
                cumulative_R_max_absolute_error=float((ra - rb).abs().max()),
                cuts=cuts,
            )
        )
        values[key] = dict(captured=a.cpu(), replayed=b.cpu(), captured_R=ra.cpu(), replayed_R=rb.cpu())
    torch.save(values, args.output / "statistics.pt")
    summary = dict(
        source_capture=str(args.capture.resolve()),
        source_sha256=identity,
        student=payload["model"],
        teacher=args.teacher,
        distribution="raw-softmax-not-greedy-behavior",
        behavior_verified=False,
        head_dtype=payload["head_dtype"],
        records=records,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        complete=True,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
