# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Capability-readout dataset and generation presets."""

from verl.trainer.evaluation.config import GenerationProtocol

DATASETS = {"MATH-500": (500, 4), "AMC23": (40, 16), "AIME24": (30, 16)}

SPECS = {
    "MATH-500": ("math", "math", 4),
    "AMC23": ("math", "math", 16),
    "AIME24": ("math", "math", 16),
    "AIME25": ("math", "math", 16),
    "AIME26": ("math", "math", 16),
    "GPQA-Diamond": ("science", "gpqa", 4),
    "IFEval": ("if", "ifeval", 1),
    "LCBv5": ("code", "lcb", 10),
}


def protocol(domain):
    return GenerationProtocol(
        temperature=1,
        top_p=0.95,
        max_new_tokens=8192 if domain == "if" else 24576,
        prompt_limit=8192,
        stop_token_ids=(151643,),
        answer_channel="after_thinking",
        seed=42,
    )


def extra_metrics(scored, datasets, *, canonical=True, primary_sample0=()):
    metrics = {}
    for name, spec in datasets.items():
        rows = [s for s in scored if s["dataset"] == name]
        if canonical and spec.verifier == "math":
            metrics[f"canonical/{name}/avg_at_n"] = sum(r["canonical_score"] for r in rows) / len(rows)
        if name in primary_sample0:
            first = [r for r in rows if r["sample_index"] == 0]
            metrics[f"four_domain_primary/{name}/avg_at_1"] = sum(r["score"] for r in first) / len(first)
    return metrics
