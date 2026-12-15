# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare and validate the Qwen Top16 global-token-matched R512 ablation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from examples.mirroropd.research.studies.reuse_budget.prefix_signal_report import cuts
from examples.mirroropd.research.studies.reuse_budget.reuse_compare import atomic
from examples.mirroropd.research.studies.reuse_budget.reuse_validation import validate_completion
from examples.mirroropd.research.studies.reuse_budget.topk_signal_report import digest, groups
from verl.trainer.distillation.prefix_selection import match_topk_batch

ARM = "qwen4bi-top16-match-r512"
CAPTURE = "qwen4bi-full5-signals-top16"


def bind_runtime_source(config, source):
    """Bind Ray imports too: a new driver cwd cannot override runtime_env paths.

    Retain non-repository dependencies such as cluster_tools. Call again after
    freezing a source snapshot; the snapshot path must be the driver's cwd too.
    """
    source = Path(source).resolve()
    marker = Path("verl/trainer/ppo/v1/trainer_base.py")
    if not (source / marker).is_file():
        raise ValueError(f"Training source is incomplete: {source}")
    key = "ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH"
    previous = OmegaConf.select(config, key, default="") or ""
    dependencies = [p for p in previous.split(":") if p and not (Path(p) / marker).is_file()]
    path = ":".join(dict.fromkeys([str(source), *dependencies]))
    OmegaConf.update(config, key, path, force_add=True)
    return path


def short_ray_temp(root, arm):
    """Keep Ray session socket paths below Linux's 107-byte AF_UNIX limit."""
    identity = f"{Path(root).resolve()}:{arm}".encode()
    return f"/tmp/r-{hashlib.sha256(identity).hexdigest()[:12]}"


def prepare(root):
    """Clone the actual R512 conditions, changing only selection and output paths."""
    root = Path(root).resolve()
    baseline = root / "qwen4bi-budget512"
    run = root / ARM
    if run.exists():
        raise FileExistsError(f"Refuse to overwrite {run}")
    config = OmegaConf.load(baseline / "config.yaml")
    setting = json.loads((baseline / "setting.json").read_text())
    panel = Path(setting["heldout_panel"])
    if hashlib.sha256(panel.read_bytes()).hexdigest() != setting["heldout_panel_sha256"]:
        raise ValueError("R512 heldout identity changed")
    overrides = {
        "distillation.distillation_loss.full_vocab.training_prefix_signal": "topk_match_r",
        "distillation.distillation_loss.full_vocab.training_prefix_topk": 16,
        "distillation.distillation_loss.full_vocab.training_prefix_overlap": 0.7,
        "distillation.distillation_loss.full_vocab.training_prefix_max_relative_residual": 0.01,
        "distillation.distillation_loss.full_vocab.prefix_statistics": False,
        "distillation.distillation_loss.full_vocab.prefix_statistics_topk": [],
        "trainer.experiment_name": f"{ARM}-20261201",
        "trainer.default_local_dir": str(run / "checkpoints"),
        "trainer.evaluation.output": str(run / "evaluation-256-64"),
        "trainer.resume_mode": "disable",
        "trainer.resume_from_path": None,
        "ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH": str(run / "metrics.jsonl"),
        "ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR": str(run / "tracking"),
        "ray_kwargs.ray_init._temp_dir": short_ray_temp(root, ARM),
    }
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, force_add=True)
    source = Path(__file__).resolve().parents[5]
    overrides["ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH"] = bind_runtime_source(config, source)
    for name in ("topk_budget", "target_tokens", "residual_tokens", "relative_residual"):
        config.trainer.swanlab_metrics[f"distill/prefix_selection/{name}"] = {"name": f"prefix/{name}"}
    run.mkdir()
    OmegaConf.save(config, run / "config.yaml")
    setting.update(
        name=ARM,
        baseline="qwen4bi-budget512",
        budget=512,
        budget_role="counterfactual R on this arm's own fresh rollout; not TopK count budget",
        selection=dict(
            rule="topk_global_match_r_v1",
            k=16,
            eta=0.7,
            reference_budget=512,
            threshold="one shared integer per full logical batch; nearest token total; lower budget breaks ties",
            crossing="strictly greater; crossing token excluded",
            max_relative_residual=0.01,
            fail_on_unreachable=True,
            frozen_across_reuse=True,
        ),
        interpretation="allocation-rule ablation; on-policy trajectories diverge after updates; not standalone TopK",
        preflight=dict(capture=CAPTURE, outers=5, rows_per_outer=64, gate="preflight.json"),
        config_overrides=overrides,
        runtime_source=str(source),
        runtime_source_policy="bind again to frozen execution snapshot before submission; driver cwd must agree",
    )
    atomic(run / "setting.json", setting)
    return run


def preflight(root):
    """Use the production integer matcher on five complete independent full batches."""
    root = Path(root).resolve()
    source = root / CAPTURE / "checkpoints/prefix-statistics"
    validate_completion(root / CAPTURE, origin=0, target=80, banks={"public_initial": 256, "public_teacher": 64})
    evidence = {}
    for outer, rows in groups(source):
        lengths, candidates, paths = [], [], []
        for _, row in rows:
            n = len(row["response_ids"])
            intersection = row["topk_intersection_k16"]
            delta = row["expected_delta"]
            if (
                len(intersection) != n
                or len(delta) != n
                or not np.isfinite(intersection).all()
                or not np.isfinite(delta).all()
                or not np.isin(intersection, np.arange(17)).all()
            ):
                raise ValueError(f"Invalid complete Top16/R coverage: {outer}")
            lengths.append(n)
            candidates.append(torch.tensor(np.r_[np.flatnonzero(intersection < 16 * 0.7), n], dtype=torch.int64))
            paths.append(np.cumsum(np.maximum(delta, 0), dtype=np.float64))
        reference = cuts(paths, 512)
        selected, match = match_topk_batch(candidates, lengths, int(reference.sum()), max_relative_residual=0.01)
        evidence[outer] = dict(
            **match,
            rows=len(rows),
            generated_tokens=sum(lengths),
            retained_lengths=selected.tolist(),
            reference_lengths=reference.tolist(),
        )
    if len(evidence) != 5:
        raise ValueError(f"Expected all five full5 outers; found {len(evidence)}")
    receipt = dict(
        status="passed",
        capture=str(source),
        batches=evidence,
        source_sha256={
            str(p.relative_to(source)): digest(p) for p in sorted(source.glob("outer-*/*/statistics.parquet"))
        },
        interpretation="feasibility gate only; no threshold fitted to downstream scores",
    )
    atomic(root / ARM / "preflight.json", receipt)
    return receipt


def validate(root, arm=ARM):
    root = Path(root).resolve()
    run = root / arm
    evidence = validate_completion(run, origin=0, target=160, banks={"public_initial": 256, "public_teacher": 64})
    receipts = sorted((run / "checkpoints/prefix-selections").glob("outer-*.json"))
    if len(receipts) != 10:
        raise ValueError("Expected ten frozen outer prefix selections")
    for outer, path in enumerate(receipts, 1):
        record = json.loads(path.read_text())
        match = record["matching"]
        if (
            record["rule"] != "topk_global_match_r_v1"
            or record["optimizer_step_before"] != (outer - 1) * 16
            or len(record["keys"]) != 64
            or len(set(record["keys"])) != 64
            or sum(record["retained_lengths"]) - sum(match["reference_lengths"]) != match["residual_tokens"]
            or match["relative_residual"] > 0.01
        ):
            raise ValueError(f"Invalid global prefix matching receipt: {path}")
    return dict(**evidence, selection_outers=len(receipts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("action", choices=("prepare", "preflight", "validate"))
    args = parser.parse_args()
    result = {"prepare": prepare, "preflight": preflight, "validate": validate}[args.action](args.root)
    print(json.dumps(str(result) if isinstance(result, Path) else result, ensure_ascii=False))


if __name__ == "__main__":
    main()
