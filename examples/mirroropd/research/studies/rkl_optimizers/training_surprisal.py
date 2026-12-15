# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Training-path teacher moments, persisted once per fresh rollout and logged online."""

import json
from pathlib import Path

import numpy as np

from examples.mirroropd.research.studies.reuse_budget.prefix_stopping_metrics import PrefixStoppingReadout
from verl.trainer.evaluation.surprisal import (
    PrefixScoreConfig,
    TeacherStatisticsBudget,
    capture_teacher_statistics,
    surprisal_metrics,
)


class TrainingSurprisalReadout(PrefixStoppingReadout):
    """A fixed teacher/path has fixed moments across all reuse updates.

    Score once after the fresh batch's first update, while rollout is parked.
    Keep T+1 states for post-token uncertainty. Subsequent inner updates log the
    same immutable teacher/path diagnostics alongside changing student metrics.
    """

    def __init__(self, *, config, options):
        options = dict(options)
        spec = options.pop("teacher_surprisal")
        self.surprisal_teacher_identity = dict(spec["teacher_identity"])
        self.statistics_budget = TeacherStatisticsBudget(**spec["budget"])
        self.prefix_config = PrefixScoreConfig(**spec["prefix"])
        self.surprisal_outer = None
        self.surprisal_scalars = None
        super().__init__(config=config, options=options)

    def on_optimizer_update(self, trainer):
        metrics = super().on_optimizer_update(trainer)
        before = trainer.actor_optimizer_step - 1
        reuse = trainer.reuse_controller.current
        outer, inner = before // reuse + 1, before % reuse
        run = Path(trainer.config.trainer.default_local_dir).parent
        if inner == 0:
            paths = sorted((run / "student-traces" / f"before-update-{before:06d}").glob("*.npz"))
            expected = int(trainer.config.data.train_batch_size)
            if len(paths) != expected:
                raise ValueError(f"Teacher statistics need all {expected} training trajectories")
            rows = []
            for path in paths:
                with np.load(path) as trace:
                    if int(trace["optimizer_step_before"]) != before:
                        raise ValueError("Teacher statistics trajectory/update mismatch")
                    rows.append(
                        dict(
                            id=path.stem,
                            prompt_ids=trace["prompt_token_ids"].tolist(),
                            response_ids=trace["response_token_ids"].tolist(),
                        )
                    )
            output = run / "teacher-surprisal" / f"outer-{outer:03d}"
            store = capture_teacher_statistics(
                trainer,
                rows,
                output=output,
                teacher_identity=self.surprisal_teacher_identity,
                budget=self.statistics_budget,
            )
            manifest = store.manifest(complete=True)
            statistics = [row for name in manifest["files"] for row in store.iter_rows(name)]
            if len(statistics) != expected or {r["id"] for r in statistics} != {r["id"] for r in rows}:
                raise ValueError("Teacher statistics lost or duplicated training trajectories")
            self.surprisal_scalars = surprisal_metrics(statistics, config=self.prefix_config)
            if self.surprisal_scalars["eval/teacher_surprisal/full_paths"] != expected:
                raise ValueError("Incomplete teacher prefix statistics")
            self.surprisal_scalars.update(
                {
                    "eval/teacher_surprisal/outer": outer,
                    "eval/teacher_surprisal/trajectory_optimizer_step_before": before,
                    "eval/teacher_surprisal/capture_seconds": manifest["metadata"]["seconds"],
                }
            )
            (output / "metrics.json").write_text(json.dumps(self.surprisal_scalars, indent=2, allow_nan=False) + "\n")
            self.surprisal_outer = outer
        if self.surprisal_outer != outer or self.surprisal_scalars is None:
            raise ValueError("Missing teacher statistics for the current training outer")
        metrics.update(self.surprisal_scalars)
        return metrics
