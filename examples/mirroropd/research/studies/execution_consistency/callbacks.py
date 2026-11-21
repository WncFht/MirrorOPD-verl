# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Run-specific detailed heldout metrics, probability capture and sparse retention."""

import json
import shutil
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import transfer_queue as tq
from omegaconf import open_dict

from verl.trainer.evaluation.coordinator import EvaluationCoordinator
from verl.trainer.evaluation.trajectory import select_panel, trajectory_index
from verl.trainer.ppo.checkpoint_callback import CheckpointCallback

FULL = {29, 30, 31, 50}
MODEL = {10, 20, 40}


class SparseCheckpoints(CheckpointCallback):
    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        if async_save:
            raise ValueError("Retention requires synchronous durable checkpoints")
        root = Path(checkpoint_dir).parent
        for kind in ("model", "optim", "extra_state"):
            if len(list((Path(checkpoint_dir) / "actor").glob(f"{kind}_world_size*"))) != 8:
                raise RuntimeError(f"Checkpoint has incomplete {kind} shards; refuse pruning")
        for folder in root.glob("global_step_*"):
            step = int(folder.name.removeprefix("global_step_"))
            if step in FULL or step == global_step:
                continue
            if step in MODEL:
                for pattern in ("actor/optim_world_size*", "actor/extra_state_world_size*"):
                    for path in folder.glob(pattern):
                        path.unlink()
                continue
            shutil.rmtree(folder)
        with (root.parent / "checkpoint-events.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(outer=global_step, path=checkpoint_dir)) + "\n")


class DetailedReadout(EvaluationCoordinator):
    def __init__(self, *, config, options):
        self.root = Path(options["output"]).parent
        # Restart uses the same immutable banks and new event files. The native
        # trainer still restores model, optimizer and data-loader progress.
        saved_resume = config.trainer.resume_mode
        with open_dict(config):
            config.trainer.resume_mode = "disable"
        try:
            super().__init__(config=config, options=options)
        finally:
            with open_dict(config):
                config.trainer.resume_mode = saved_resume
        # Each prepared file already contains exactly the accepted heldout panel.
        # Bind those IDs after validating the existing immutable bootstrap contract.
        self.specifications = [
            (replace(spec, panel_ids=tuple(row["id"] for row in rows)), rows) for spec, rows in self.specifications
        ]
        self.options = replace(self.options, datasets=tuple(spec for spec, _ in self.specifications))
        for bank, child in (("public_initial", "initial"), ("public_teacher", "teacher")):
            self.fixed[bank] = select_panel(
                trajectory_index(type(self.bootstrap)(self.bootstrap.root / child), bank=bank), self.options.datasets
            )
            if len(self.fixed[bank]) != 514:
                raise ValueError(f"Expected 514 heldout trajectories in {bank}")
        baseline = self.root / "evaluation/events/outer-000/rkl.parquet"
        if baseline.exists():
            for row in pq.read_table(baseline).to_pylist():
                self.baselines.setdefault(row["bank"], []).append(row)

    def on_before_weight_sync(self, trainer, batch, outer):
        data = tq.kv_batch_get(
            keys=list(batch.keys),
            partition_id=batch.partition_id,
            select_fields=["prompts", "responses", "response_mask", "rollout_log_probs", "extra_info"],
        )
        output = self.root / "rollouts"
        output.mkdir(exist_ok=True)
        payload = dict(
            outer=outer,
            keys=list(batch.keys),
            tags=list(batch.tags),
            fields={
                key: [row.detach().cpu().clone() for row in value.unbind()]
                if isinstance(value, torch.Tensor)
                else list(value)
                for key, value in data.items()
            },
        )
        tmp = output / f"outer-{outer:03d}.tmp"
        torch.save(payload, tmp)
        tmp.replace(output / f"outer-{outer:03d}.pt")
        if outer in {29, 31}:
            trainer._save_checkpoint()
        return super().on_before_weight_sync(trainer, batch, outer)

    def validate(self, trainer, *, live_payload_bytes=0):
        if self.pending_outer == 0 and trainer.global_steps > 0:
            if trainer.config.trainer.get("val_only", False) and trainer.global_steps == 50:
                self.pending_outer = 50
            else:
                return {"eval/resume_boundary": float(trainer.global_steps)}
        # Fresh generation is only the fixed MATH panel; fixed-bank scoring
        # remains all 514 questions from both producers on every outer.
        specifications = self.specifications
        options = self.options
        self.specifications = [(spec, rows) for spec, rows in specifications if spec.name == "MATH-500"]
        self.options = replace(options, datasets=tuple(spec for spec, _ in self.specifications))
        try:
            metrics = super().validate(trainer, live_payload_bytes=live_payload_bytes)
        finally:
            self.specifications = specifications
            self.options = options
        outer = self.pending_outer
        event = self.store.root / f"events/outer-{outer:03d}/rkl.parquet"
        if not event.exists():
            return metrics
        rows = pq.read_table(event).to_pylist()
        groups = defaultdict(list)
        for row in rows:
            groups[(row["dataset"], row["bank"])].append(row)
        baseline = {row["id"]: row for bank in self.baselines.values() for row in bank}
        for (dataset, bank), panel in groups.items():
            label = bank.removeprefix("public_")
            prefix = f"heldout/{dataset}/{label}"
            valid = [row for row in panel if row["tokens"] > 0 and np.isfinite(row["rkl_sum"])]
            metrics[prefix + "/rows"] = len(panel)
            metrics[prefix + "/invalid_rows"] = len(panel) - len(valid)
            if len(valid) != len(panel):
                continue
            values = [row["rkl_sum"] / row["tokens"] for row in panel]
            metrics[prefix + "/rkl_question_mean"] = float(np.mean(values))
            metrics[prefix + "/rkl_median"] = float(np.median(values))
            metrics[prefix + "/rkl_p90"] = float(np.quantile(values, 0.9))
            metrics[prefix + "/rkl_token_mean"] = sum(row["rkl_sum"] for row in panel) / sum(
                row["tokens"] for row in panel
            )
            metrics[prefix + "/tokens"] = sum(row["tokens"] for row in panel)
            paired = [row for row in panel if row["id"] in baseline]
            if paired:
                changes = [
                    row["rkl_sum"] / row["tokens"] - baseline[row["id"]]["rkl_sum"] / baseline[row["id"]]["tokens"]
                    for row in paired
                ]
                metrics[prefix + "/paired_change_from_initial"] = float(np.mean(changes))
                metrics[prefix + "/improved_fraction"] = float(np.mean(np.array(changes) < 0))
            for index in range(10):
                count = sum(row["rkl_position_count"][index] for row in panel)
                if count:
                    metrics[prefix + f"/position_{index:02d}"] = (
                        sum(row["rkl_position_sum"][index] for row in panel) / count
                    )
        if outer in self.pending_events:
            self.pending_events[outer][1]["metrics"].update(metrics)
        with (self.root / "heldout-metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(outer=outer, metrics=metrics), allow_nan=False) + "\n")
        if trainer.config.trainer.get("val_only", False) and outer == 50:
            self.store.finish(metadata=dict(completed_outer=50, optimizer_steps=trainer.actor_optimizer_step))
        return metrics
