# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean driver readout callback supporting explicit outer or inner heldout cadence."""

from __future__ import annotations

import dataclasses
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
        self._captured_live_bytes: int = 0
        self._exported_destinations: set[str] = set()
        self._update_record_seq: dict[tuple[str, int], int] = {}
        super().__init__(config=config, options=opts)

    def _expected_inner_epochs(self, trainer: Any) -> int:
        reuse_controller = getattr(trainer, "reuse_controller", None)
        if reuse_controller is not None:
            return max(1, int(reuse_controller.current))
        cfg = getattr(trainer, "config", None) or self.config
        if isinstance(cfg, Mapping):
            epochs = ((cfg.get("actor_rollout_ref") or {}).get("actor") or {}).get("ppo_epochs")
        else:
            actor = getattr(getattr(cfg, "actor_rollout_ref", None), "actor", None)
            epochs = getattr(actor, "ppo_epochs", None)
        return max(1, int(epochs)) if epochs else 1

    def validate(self, trainer: Any, **kwargs: Any) -> dict[str, Any]:
        if self._suppress_outer_validate:
            self._captured_live_bytes = int(kwargs.get("live_payload_bytes", 0))
            return {}
        if self.heldout_cadence == "inner":
            logger = getattr(trainer, "logger", None)
            if logger is not None and not isinstance(logger, _UpdateTracking):
                trainer.logger = _UpdateTracking(logger)
        return super().validate(trainer, **kwargs)

    def on_update_records(self, events: Any, role: str) -> None:
        if self.heldout_cadence == "outer":
            return super().on_update_records(events, role)
        import pyarrow as pa

        outer_idx = self.pending_outer + 1
        key = (role, outer_idx)
        inner_idx = self._update_record_seq.get(key, 0) + 1
        self._update_record_seq[key] = inner_idx
        schema = pa.schema([("step", pa.int64()), ("metrics", pa.map_(pa.string(), pa.float64()))])
        self.store.write_rows(
            f"updates/{role}-outer-{outer_idx:03d}-inner-{inner_idx:03d}.parquet",
            [{"step": step, "metrics": [(k, float(v)) for k, v in values.items()]} for values, step in events],
            schema=schema,
        )

    def on_before_weight_sync(self, trainer: Any, batch: Any, outer: int) -> dict[str, Any]:
        if self.heldout_cadence == "outer":
            return super().on_before_weight_sync(trainer, batch, outer)
        # Preserve native trajectory/history lifecycle at outer boundaries while suppressing
        # duplicate bank scoring already executed on each inner optimizer update.
        self._current_outer_step = None
        self._inner_step = 0
        self._captured_live_bytes = 0
        self._suppress_outer_validate = True
        try:
            metrics = super().on_before_weight_sync(trainer, batch, outer)
        finally:
            self._suppress_outer_validate = False

        # Perform outer-boundary model export (final_export / export_outers) using the true outer step,
        # parking rollout_service and forwarding live_payload_bytes exactly like EvaluationCoordinator.validate.
        if dataclasses.is_dataclass(self.options):
            budget = getattr(trainer, "update_budget", None)
            is_final = (
                trainer.actor_optimizer_step == budget.total
                if budget is not None
                else outer == getattr(trainer, "total_training_steps", -1)
            )
            export_due = outer in self.options.export_outers or (is_final and self.options.final_export)
            if export_due:
                dest_rel = "final-model" if is_final else f"snapshots/outer-{outer:03d}"
                if dest_rel not in self._exported_destinations:
                    from verl.trainer.evaluation.checkpoint import final_model_export

                    service = getattr(trainer, "rollout_service", None)
                    if service is not None:
                        service.park()
                    self._exported_destinations.add(dest_rel)
                    metrics = dict(metrics)
                    metrics.update(
                        final_model_export(
                            trainer,
                            self.checkpoint_references(),
                            hidden_size=self.hidden_size,
                            budget=self.options.score,
                            destination=self.store.root / dest_rel,
                            verify=self.options.verify_export,
                            live_payload_bytes=self._captured_live_bytes,
                            max_ckpt_to_keep=None if self.options.export_outers else 1,
                        )
                    )
        return metrics

    def on_optimizer_update(self, trainer: Any) -> dict[str, Any]:
        if not self.requires_optimizer_update_readout:
            return {}
        outer_step = int(trainer.global_steps)
        if self._current_outer_step != outer_step:
            self._current_outer_step = outer_step
            self._inner_step = 1
        else:
            self._inner_step += 1

        step = int(trainer.actor_optimizer_step)
        prev_pending_outer = self.pending_outer
        prev_options = self.options
        budget = getattr(trainer, "update_budget", None)
        has_total = hasattr(trainer, "total_training_steps")
        prev_total = getattr(trainer, "total_training_steps", None)

        self.pending_outer = step
        self.before_sync = True
        if dataclasses.is_dataclass(self.options):
            self.options = dataclasses.replace(self.options, final_export=False, export_outers=())
        if budget is None and has_total and type(prev_total) is int:
            is_final_inner = outer_step == prev_total and self._inner_step >= self._expected_inner_epochs(trainer)
            trainer.total_training_steps = max(prev_total, step) if is_final_inner else max(prev_total, step + 1)
        try:
            metrics = self.validate(trainer)
        finally:
            self.pending_outer = prev_pending_outer
            self.before_sync = False
            self.options = prev_options
            if budget is None and has_total:
                trainer.total_training_steps = prev_total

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
        budget = getattr(trainer, "update_budget", None)
        if self.heldout_cadence == "outer" and budget is None:
            return super().on_readout(trainer, outer)

        # Control store.finish() explicitly under inner cadence or update_budget so an outer index
        # colliding with an earlier optimizer step in self.completed can never close self.store early.
        if outer in self.pending_events:
            event, metadata = self.pending_events.pop(outer)
            event.finish(metadata=metadata)
            self.completed.add(outer)
        if outer == 0 and 0 not in self.completed:
            return self.validate(trainer)
        if budget is not None:
            if trainer.actor_optimizer_step == budget.total and self.store.manifest()["status"] == "active":
                self.store.finish(metadata={"completed_updates": budget.total, "rollout_batches": trainer.global_steps})
        elif (
            outer == trainer.total_training_steps
            and trainer.actor_optimizer_step in self.completed
            and self.store.manifest()["status"] == "active"
        ):
            self.store.finish(metadata={"completed_outer": outer, "optimizer_steps": trainer.actor_optimizer_step})
        return {}
