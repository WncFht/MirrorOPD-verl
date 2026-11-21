# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare minimal Hopper settings with global BI in colocated model processes."""

import json
import os
import subprocess
import sys

from .paths import KERNEL, MODEL, OUTPUT, RUN


def worker(mode):
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if mode == "global" else "0"
    if mode != "native":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        os.environ["CUBLASLT_WORKSPACE_SIZE"] = "1"
    import torch
    import yaml
    from transformers import AutoModelForCausalLM
    from vllm.model_executor.layers.batch_invariant import log_softmax

    from .inputs import short_training_input
    from .trainable import install

    torch.set_num_threads(2)
    if mode == "global":
        from vllm.model_executor.layers.batch_invariant import init_batch_invariance
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        init_batch_invariance(AttentionBackendEnum.TRITON_ATTN)
    elif mode == "minimal":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, False)
        torch.backends.cuda.preferred_blas_library("cublaslt")
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    data = short_training_input()
    ids, positions = data["tokens"].cuda(1), data["positions"].cuda(1)
    config = yaml.safe_load((RUN / "config.yaml").read_text())
    teacher_path = config["distillation"]["teacher_models"]["teacher_model"]["model_path"]
    teacher = (
        AutoModelForCausalLM.from_pretrained(
            teacher_path, dtype=torch.bfloat16, attn_implementation="flash_attention_2", local_files_only=True
        )
        .to("cuda:1")
        .eval()
    )

    def teacher_hidden():
        with torch.no_grad(), torch.cuda.device(1):
            return teacher.model(ids, position_ids=positions, use_cache=False).last_hidden_state[0].cpu()

    before = teacher_hidden()
    payload = {"teacher_before": before}
    if mode != "native":
        torch.cuda.set_device(0)
        student = (
            AutoModelForCausalLM.from_pretrained(
                MODEL, dtype=torch.bfloat16, attn_implementation="flash_attention_2", local_files_only=True
            )
            .cuda(0)
            .eval()
        )
        install(student)
        with torch.no_grad():
            hidden = (
                student.model(data["tokens"].cuda(0), position_ids=data["positions"].cuda(0), use_cache=False)
                .last_hidden_state[0]
                .index_select(0, data["prediction"].cuda(0))
            )
            logits = torch.mm(hidden, student.lm_head.weight.T, out_dtype=torch.float32)
            payload["student_hidden"] = hidden.cpu()
            payload["student_scores"] = log_softmax(logits).gather(1, data["actions"].cuda(0)[:, None]).squeeze(1).cpu()
        payload["teacher_after"] = teacher_hidden()
    torch.save(payload, KERNEL / f"runtime-{mode}.pt")
    report = {
        key: {"finite": bool(torch.isfinite(value).all()), "shape": list(value.shape)} for key, value in payload.items()
    }
    (KERNEL / f"runtime-{mode}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(mode, json.dumps(report), flush=True)


def main():
    mode = os.environ.get("TIM_RUNTIME_CHILD")
    if mode:
        worker(mode)
        return
    for mode in ("native", "minimal", "global"):
        env = dict(os.environ, TIM_RUNTIME_CHILD=mode)
        with (OUTPUT / f"runtime-{mode}.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "examples.mirroropd.research",
                    "execution_consistency",
                    "runtime_probe",
                    "--run",
                    str(RUN),
                    "--output",
                    str(OUTPUT),
                    "--model",
                    str(MODEL),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    import torch

    results = {
        mode: torch.load(KERNEL / f"runtime-{mode}.pt", weights_only=False) for mode in ("native", "minimal", "global")
    }
    report = {}
    for mode, values in results.items():
        for key, value in values.items():
            reference = results["native"]["teacher_before"] if key.startswith("teacher") else results["global"][key]
            finite = torch.isfinite(value) & torch.isfinite(reference)
            report[f"{mode}/{key}"] = {
                "finite": bool(torch.isfinite(value).all()),
                "elements": value.numel(),
                "different": int((value != reference).sum()),
                "max_absolute_finite": float((value[finite].float() - reference[finite].float()).abs().max())
                if finite.any()
                else None,
            }
    (KERNEL / "runtime-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
