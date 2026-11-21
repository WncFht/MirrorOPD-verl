# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate vLLM 0.28's native FP32 projection without modifying a model."""

import json
import os
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace


def main():
    import torch

    if version("vllm") != "0.28.0":
        raise ValueError("This probe requires vLLM 0.28.0")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    report = {"vllm": version("vllm"), "torch": version("torch"), "cuda": torch.version.cuda}
    report_path = Path(os.environ["TIM_HEAD_REPORT"])
    # Check the driver before paying for model registry and service imports.
    try:
        torch.cuda.init()
    except RuntimeError as exc:
        report.update(status="cuda_initialization_failed", error=str(exc))
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        raise
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    # The config context sets native head_dtype before constructing the real processor.
    config = VllmConfig(
        model_config=ModelConfig(
            model=os.environ["TIM_MODEL"], dtype="bfloat16", hf_overrides={"head_dtype": "float32"}
        )
    )
    with set_current_vllm_config(config):
        processor = LogitsProcessor(vocab_size=151936)
    weight = torch.randn(151936, 2048, device="cuda", dtype=torch.bfloat16) * 0.01
    hidden = torch.randn(33, 2048, device="cuda", dtype=torch.bfloat16)
    head = SimpleNamespace(weight=weight, quant_method=UnquantizedEmbeddingMethod())
    records = []
    for rows in (1, 2, 33):
        actual = processor._apply_head(head, hidden[:rows], None)
        expected = torch.mm(hidden[:rows], weight.T, out_dtype=torch.float32)
        records.append({"rows": rows, "dtype": str(actual.dtype), "bitwise_equal": torch.equal(actual, expected)})
    # Refit-style in-place parameter changes must be observed without reinstalling anything.
    before = processor._apply_head(head, hidden[:2], None)
    weight[0].add_(0.01)
    after = processor._apply_head(head, hidden[:2], None)
    report.update(
        status="passed",
        projection=records,
        updated_equal=torch.equal(after, torch.mm(hidden[:2], weight.T, out_dtype=torch.float32)),
        update_visible=not torch.equal(before, after),
        peak_allocated=torch.cuda.max_memory_allocated(),
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if not all(row["bitwise_equal"] for row in records) or not report["updated_equal"] or not report["update_visible"]:
        raise ValueError("Native head contract failed")


if __name__ == "__main__":
    main()
