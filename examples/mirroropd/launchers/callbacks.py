# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean driver readout callback supporting explicit outer or inner heldout cadence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from verl.trainer.evaluation.coordinator import EvaluationCoordinator

RETIRED_OPTIONS = frozenset({"compact_panel", "branch_start_update"})
VALID_HELDOUT_CADENCES = frozenset({"outer", "inner"})


class _UpdateTracking:
    """Remap tracking transport step to optimizer update progress while preserving coordinates."""

    def __init__(self, tracking: Any) -> None:
        self.tracking = tracking

    def __getattr__(self, name: str) -> Any:
        return getattr(self.tracking, name)

    def log(self, data: Mapping[str, Any], step: int, backend: Any = None) -> Any:
        mapped_step = int(data.get("step/optimizer", step))
        return self.tracking.log(data=data, step=mapped_step, backend=backend)


class PerInnerReadout(EvaluationCoordinator):
    """Fixed-bank heldout evaluation once per outer by default; inner diagnostics are explicit."""

    requires_optimizer_update_readout = False
    requires_full_vocab_readout = True

    def __init__(self, *, config: Any, options: Mapping[str, Any]) -> None:
        if not isinstance(options, Mapping):
            raise ValueError("PerInnerReadout requires an options mapping")
        opts = dict(options)
        retired = sorted(RETIRED_OPTIONS & set(opts))
        if retired:
            raise ValueError(f"Retired PerInnerReadout options are not supported: {retired}")

        heldout_cadence = opts.pop("heldout_cadence", "outer")
        if heldout_cadence not in VALID_HELDOUT_CADENCES:
            raise ValueError(f"heldout_cadence must be 'outer' or 'inner', got {heldout_cadence!r}")

        self.heldout_cadence = heldout_cadence
        self.requires_optimizer_update_readout = heldout_cadence == "inner"
        self.requires_full_vocab_readout = True
        self._current_outer_step: int | None = None
        self._inner_step: int = 0
        self._suppress_outer_validate: bool = False
        super().__init__(config=config, options=opts)

    def validate(self, trainer: Any, **kwargs: Any) -> dict[str, Any]:
        if self._suppress_outer_validate:
            return {}
        logger = getattr(trainer, "logger", None)
        if logger is not None and not isinstance(logger, _UpdateTracking):
            trainer.logger = _UpdateTracking(logger)
        return super().validate(trainer, **kwargs)

    def on_before_weight_sync(self, trainer: Any, batch: Any, outer: int) -> dict[str, Any]:
        if self.heldout_cadence == "outer":
            return super().on_before_weight_sync(trainer, batch, outer)
        # Preserve the full native coordinator trajectory/history lifecycle at outer boundaries
        # while avoiding duplicate validation already performed at each inner optimizer update.
        self._current_outer_step = None
        self._inner_step = 0
        self._suppress_outer_validate = True
        try:
            return super().on_before_weight_sync(trainer, batch, outer)
        finally:
            self._suppress_outer_validate = False

    def on_optimizer_update(self, trainer: Any) -> dict[str, Any]:
        if not self.requires_optimizer_update_readout:
            return {}
        outer_step = int(trainer.global_steps)
        if self._current_outer_step != outer_step:
            self._current_outer_step = outer_step
            self._inner_step = 1
        else:
            self._inner_step += 1

        step = trainer.actor_optimizer_step
        self.pending_outer = step
        self.before_sync = True
        try:
            metrics = self.validate(trainer)
        finally:
            self.before_sync = False
        if step in self.pending_events:
            event, metadata = self.pending_events.pop(step)
            event.finish(metadata=metadata)
            self.completed.add(step)
        reuse_controller = getattr(trainer, "reuse_controller", None)
        if reuse_controller is not None:
            metrics["step/reuse"] = float(reuse_controller.current)
        metrics["step/inner"] = float(self._inner_step)
        metrics["step/outer"] = float(outer_step)
        metrics["step/rollout_batch"] = float(outer_step)
        return metrics

    def on_readout(self, trainer: Any, outer: int) -> dict[str, Any]:
        metrics = super().on_readout(trainer, outer)
        budget = getattr(trainer, "update_budget", None)
        if (
            budget is not None
            and trainer.actor_optimizer_step == budget.total
            and self.store.manifest()["status"] == "active"
        ):
            self.store.finish(metadata={"completed_updates": budget.total, "rollout_batches": trainer.global_steps})
        elif (
            self.requires_optimizer_update_readout
            and outer == trainer.total_training_steps
            and trainer.actor_optimizer_step in self.completed
            and self.store.manifest()["status"] == "active"
        ):
            self.store.finish(metadata={"completed_outer": outer, "optimizer_steps": trainer.actor_optimizer_step})
        return metrics
