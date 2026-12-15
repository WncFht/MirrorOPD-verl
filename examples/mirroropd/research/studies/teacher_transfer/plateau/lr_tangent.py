# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure initialization-tangent error and head/hidden-state contributions on fixed S0 prefixes.

All forwards use the exported evaluation weights, cast to FP32 on CPU. The readout swap
holds input embeddings inside the backbone even when the model normally ties its weights.
It is a functional decomposition at the output, not a causal intervention on training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.func import functional_call, jvp

from examples.mirroropd import paths
from examples.mirroropd.research.studies.feature_learning import qwen_probe

from .lr_sweep_report import DOMAINS

OFFSETS = (0, 256, 1024)
WINDOW = 8


def fixed_panel(responses, per_task):
    questions = json.loads((paths.benchmarks_root() / "math5_questions.json").read_bytes())
    prompts = {(r["dataset"], r["id"]): r["prompt_ids"] for r in questions}
    responses_by_key = {}
    with responses.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["dataset"], row["source_id"])
            if row["sample_index"] or key not in prompts or len(row["response_ids"]) < max(OFFSETS) + WINDOW:
                continue
            if key in responses_by_key:
                raise ValueError(f"Duplicate S0 sample for {key}")
            responses_by_key[key] = row["response_ids"][: max(OFFSETS) + WINDOW - 1]
    panel = []
    for task in DOMAINS["Math5"]:
        keys = sorted(k for k in responses_by_key if k[0] == task)
        if len(keys) < per_task:
            raise ValueError(f"Too few eligible sample-0 answers in {task}")
        for key in keys[:per_task]:
            tokens = prompts[key] + responses_by_key[key]
            panel.append((key, torch.tensor([tokens]), len(prompts[key])))
    return panel


def load_model(path):
    net = qwen_probe.model(path, dtype=torch.float32)
    net.requires_grad_(False)
    # Forward-mode AD needs an attention implementation with a JVP rule.
    net.set_attn_implementation("eager")
    if net.lm_head.weight.data_ptr() != net.model.embed_tokens.weight.data_ptr():
        raise ValueError("Expected tied embeddings")
    return net


def hidden(model, tokens, anchor, params=None):
    kwargs = {"input_ids": tokens, "use_cache": False, "return_dict": True}
    if params is not None:
        result = functional_call(model, params, (), kwargs, strict=False)
    else:
        result = model(**kwargs)
    # Position immediately before response j predicts token j.
    return torch.stack([result.last_hidden_state[0, anchor - 1 + j : anchor - 1 + j + WINDOW] for j in OFFSETS])


def tangent(net, params, delta, tokens, anchor):
    def evaluate(weights):
        return hidden(net.model, tokens, anchor, weights)

    return jvp(evaluate, (params,), (delta,))


def kl(log_p, log_q):
    return (log_p.exp() * (log_p - log_q)).sum(-1).mean(-1)


def rownorm(x):
    return x.square().mean(dim=(-1, -2)).sqrt()


def readout_metrics(h0, h1, dh, w0, w1, log_teacher):
    logits0 = h0 @ w0.T
    logits1 = h1 @ w1.T
    head_only = h0 @ w1.T
    features_only = h1 @ w0.T
    linear = head_only + dh @ w0.T
    log0, log1 = logits0.log_softmax(-1), logits1.log_softmax(-1)
    log_linear = linear.log_softmax(-1)
    f0, f1 = kl(log_teacher, log0), kl(log_teacher, log1)
    fh, fw = kl(log_teacher, features_only.log_softmax(-1)), kl(log_teacher, head_only.log_softmax(-1))
    shift = logits1 - logits0
    shift -= shift.mean(-1, keepdim=True)
    approx = linear - logits0
    approx -= approx.mean(-1, keepdim=True)
    eps = torch.finfo(torch.float32).eps
    # Symmetric two-factor allocation, with the interaction split equally.
    feature_gain = (f0 - fh + fw - f1) / 2
    head_gain = (f0 - fw + fh - f1) / 2
    torch.testing.assert_close(feature_gain + head_gain, f0 - f1, atol=1e-5, rtol=1e-4)
    return {
        "teacher_fkl_base": f0,
        "teacher_fkl": f1,
        "teacher_fkl_gain": f0 - f1,
        "teacher_fkl_linear": kl(log_teacher, log_linear),
        "hidden_gain": feature_gain,
        "head_gain": head_gain,
        "teacher_rkl": kl(log1, log_teacher),
        "kl_to_base": kl(log1, log0),
        "kl_to_linear": kl(log1, log_linear),
        "teacher_entropy": -(log_teacher.exp() * log_teacher).sum(-1).mean(-1),
        "entropy": -(log1.exp() * log1).sum(-1).mean(-1),
        "hidden_shift_rms": rownorm(h1 - h0),
        "hidden_tangent_error_rms": rownorm(h1 - h0 - dh),
        "centered_logit_change_rms": rownorm(shift),
        "centered_logit_tangent_error_rms": rownorm(shift - approx),
        "tangent_cosine": (shift * approx).mean(dim=(-1, -2)) / (rownorm(shift) * rownorm(approx)).clamp_min(eps),
    }


def get_models(geometry):
    for settings in sorted(geometry.glob("*/activation-feature-learning-settings.json")):
        metadata = json.loads(settings.read_text())
        for label, path in metadata["models"].items():
            yield (
                settings.parent.name,
                int(label.rsplit("-u", 1)[-1]),
                Path(path),
                metadata["model_weight_sha256"][label],
            )


def derivative_audit(net, params, delta, tokens, anchor, epsilon=0.01):
    # Keep the validation independent of any long-prefix conditioning.
    tokens = tokens[:, : anchor + WINDOW - 1]

    def fn(weights):
        return functional_call(net.model, weights, (tokens,), {"use_cache": False}).last_hidden_state[:, -WINDOW:]

    value, directional = jvp(fn, (params,), (delta,))
    torch.testing.assert_close(value, fn(params), atol=0.0002, rtol=0.0002)
    sides = [fn({k: v + alpha * delta[k] for k, v in params.items()}) for alpha in (-epsilon, epsilon)]
    finite_difference = (sides[1] - sides[0]) / (2 * epsilon)
    cosine = torch.nn.functional.cosine_similarity(finite_difference.flatten(), directional.flatten(), dim=0)
    relative_error = (finite_difference - directional).norm() / directional.norm()
    return dict(epsilon=epsilon, cosine=float(cosine), relative_error=float(relative_error))


@torch.no_grad()
def run(args):
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    panel = fixed_panel(args.responses, args.per_task)
    if args.limit:
        panel = panel[: args.limit]
    settings = {
        "base": str(args.base),
        "teacher": str(args.teacher),
        "responses": str(args.responses),
        "panel": [
            {"task": key[0], "question": key[1], "tokens_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest()}
            for key, tokens, _ in panel
        ],
        "offsets": OFFSETS,
        "window": WINDOW,
        "dtype": "float32",
        "source": "BF16 HF exports, evaluated in FP32",
    }
    identity = args.output / "panel.json"
    manifest = json.dumps(settings, indent=2) + "\n"
    if identity.exists() and identity.read_text() != manifest:
        raise ValueError("Refusing to mix fixed panels")
    identity.write_text(manifest)
    selected = [
        (run, step, path, checksum)
        for run, step, path, checksum in get_models(args.geometry)
        if (not args.run or run in args.run) and (not args.step or step in args.step)
    ]
    if not selected:
        raise ValueError("No matching checkpoint for tangent probe")
    start = time.monotonic()
    teacher = load_model(args.teacher)
    references = []
    for _, tokens, anchor in panel:
        ht = hidden(teacher.model, tokens, anchor)
        references.append(teacher.lm_head(ht).log_softmax(-1))
    del teacher
    base = load_model(args.base)
    params = dict(base.model.named_parameters())
    print(f"Teacher ready, {len(panel)} examples after {time.monotonic() - start:.1f}s", flush=True)
    for run_name, step, path, checksum in selected:
        out = args.output / f"{run_name}-u{step}.csv"
        with (path / "model.safetensors").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(f"Weight identity changed: {path}")
        model = load_model(path)
        other = dict(model.model.named_parameters())
        if params.keys() != other.keys():
            raise ValueError("Parameter mismatch")
        delta = {k: other[k] - v for k, v in params.items()}
        if args.audit:
            _, tokens, anchor = panel[0]
            test = derivative_audit(base, params, delta, tokens, anchor)
            print("Derivative audit", test, flush=True)
            out.with_suffix(".audit.json").write_text(json.dumps(test, indent=2) + "\n")
        results = []
        for ((task, qid), tokens, anchor), teacher_logprobs in zip(panel, references, strict=True):
            h0, dh = tangent(base, params, delta, tokens, anchor)
            h1 = hidden(model.model, tokens, anchor)
            values = readout_metrics(h0, h1, dh, base.lm_head.weight, model.lm_head.weight, teacher_logprobs)
            if not all(bool(torch.isfinite(val).all()) for val in values.values()):
                raise ValueError(f"Non-finite readout for {run_name}/{step}/{qid}")
            for i, j in enumerate(OFFSETS):
                results.append(
                    {
                        "run": run_name,
                        "step": step,
                        "sha256": checksum,
                        "dataset": task,
                        "source_id": qid,
                        "offset": j,
                        **{k: float(val[i]) for k, val in values.items()},
                    }
                )
        pending = out.with_suffix(".tmp")
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
        pending.replace(out)
        print(f"Completed {run_name} u{step} after {time.monotonic() - start:.1f}s", flush=True)
        del model, other, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "teacher", "responses", "geometry", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--run", action="append")
    parser.add_argument("--step", type=int, action="append")
    parser.add_argument("--per-task", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--audit", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
