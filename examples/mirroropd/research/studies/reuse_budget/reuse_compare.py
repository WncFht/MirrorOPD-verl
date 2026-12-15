# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Run matched-update reuse arms with Math RKL after every optimizer update."""

import argparse
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from gpu_guard.scheduler import submit_gpu
from omegaconf import OmegaConf

from examples.mirroropd.research.studies.reuse_budget.reuse_inspection import summarize
from verl.trainer.evaluation.config import DatasetSpec
from verl.trainer.evaluation.coordinator import EvaluationCoordinator, read_questions
from verl.trainer.ppo.checkpoint_callback import CheckpointCallback

ROOT = Path(__file__).resolve().parents[5]
BASE_RUN = ROOT / "runs/tim-aligned-full-vocab-50outer-20261122"
ARMS = (("reuse8", 8), ("fork8", 8), ("reuse2", 2), ("online", 1), ("reuse16", 16))
SOURCES = (("MATH-500", 500), ("AMC23", 40), ("AIME24", 30), ("AIME25", 30), ("AIME26", 30), ("DAPO", 256))


def campaign_arms(root):
    path = Path(root) / "campaign-plan.json"
    return [tuple(arm) for arm in json.loads(path.read_text())["arms"]] if path.exists() else ARMS


class UpdateTracking:
    """Use successful updates for transport steps, retaining rollout coordinates."""

    def __init__(self, tracking):
        self.tracking = tracking

    def __getattr__(self, name):
        return getattr(self.tracking, name)

    def log(self, data, step, backend=None):
        return self.tracking.log(data=data, step=int(data.get("step/optimizer", step)), backend=backend)


def atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


class PerInnerReadout(EvaluationCoordinator):
    """Fixed-bank readouts once per outer by default; inner diagnostics are explicit."""

    requires_optimizer_update_readout = False
    requires_full_vocab_readout = True

    def __init__(self, *, config, options):
        options = dict(options)
        self.heldout_cadence = options.pop("heldout_cadence", "outer")
        if self.heldout_cadence not in {"outer", "inner"}:
            raise ValueError("heldout_cadence must be outer or inner")
        self.requires_optimizer_update_readout = self.heldout_cadence == "inner"
        self.branch_start_update = options.pop("branch_start_update", 480)
        panel_path = options.pop("compact_panel", None)
        self.compact_panel = json.loads(Path(panel_path).read_text()) if panel_path else None
        original = config
        if panel_path and config.trainer.resume_mode != "disable":
            # The study resumes training into a fresh evaluation artifact; the
            # shared coordinator's fresh-artifact check still applies there.
            config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
            config.trainer.resume_mode = "disable"
        super().__init__(config=config, options=options)
        self.config = original
        self.replayed = False
        self.panel_root = Path(panel_path).parent.parent if panel_path else None
        if self.compact_panel:
            import pandas as pd

            from .reuse_panel import select_rows

            for bank, ids in self.compact_panel["banks"].items():
                self.fixed[bank] = [ref for ref in self.fixed[bank] if ref["source_id"] in set(ids)]
                if len(self.fixed[bank]) != len(ids):
                    raise ValueError(f"Compact panel not covered by bootstrap: {bank}")
            if "baseline" in self.compact_panel:
                baseline = select_rows(
                    pd.read_parquet(self.panel_root / "reuse8/evaluation/events/outer-000/rkl.parquet"),
                    self.compact_panel,
                )
                self.baselines = {bank: group.to_dict("records") for bank, group in baseline.groupby("bank")}

    def validate(self, trainer, **kwargs):
        if not isinstance(trainer.logger, UpdateTracking):
            trainer.logger = UpdateTracking(trainer.logger)
        if self.compact_panel:
            self.pending_outer = (
                trainer.actor_optimizer_step if self.heldout_cadence == "inner" else trainer.global_steps
            )
            if not self.replayed:
                history = self.panel_root / "shared/heldout-256-64-history.jsonl"
                is_parent = Path(self.config.trainer.default_local_dir).parent.name == "reuse8"
                if trainer.actor_optimizer_step and history.exists() and is_parent:
                    for line in history.read_text().splitlines():
                        record = json.loads(line)
                        if record["step"] < trainer.actor_optimizer_step:
                            trainer.logger.log(record["data"], step=record["step"], backend=["swanlab"])
                self.replayed = True
        return super().validate(trainer, **kwargs)

    def transform_metrics(self, metrics):
        if self.compact_panel and metrics:
            from .reuse_panel import PREFIX, weighted_forward_metrics, weighted_means

            weighted_means(metrics)
            if any(key.startswith("eval/fkl/") for key in metrics):
                weighted_forward_metrics(metrics, self.baselines)
            if "baseline" not in self.compact_panel:
                # Fresh model pairs establish their own measured inner0 baseline.
                self.compact_panel["baseline"] = {
                    f"{PREFIX}/{bank}/all/question_mean": metrics[f"eval/rkl/{bank}/all/question_mean"]
                    for bank in self.compact_panel["banks"]
                }
            if "baseline" in self.compact_panel:
                for bank in self.compact_panel["banks"]:
                    baseline = self.compact_panel["baseline"][f"{PREFIX}/{bank}/all/question_mean"]
                    for domain in ("all", "math"):
                        stem = f"eval/rkl/{bank}/{domain}"
                        metrics[f"{stem}/absolute_reduction"] = baseline - metrics[f"{stem}/question_mean"]
                        metrics[f"{stem}/reduction_percent"] = 100 * (1 - metrics[f"{stem}/question_mean"] / baseline)
            for key in list(metrics):
                if key.startswith("eval/rkl/"):
                    metrics[key.replace("eval/rkl/", PREFIX + "/", 1)] = metrics.pop(key)
                elif key.startswith("eval/fkl/"):
                    metrics[key.replace("eval/fkl/", "eval/fkl_256_64/", 1)] = metrics.pop(key)
            metrics["eval/panel/initial_questions"] = 256
            metrics["eval/panel/teacher_questions"] = 64
            metrics["eval/panel/version"] = 2
        return metrics

    def on_before_weight_sync(self, trainer, batch, outer):
        if self.heldout_cadence == "outer":
            self.pending_outer = outer
            self.before_sync = True
            try:
                return self.validate(trainer)
            finally:
                self.before_sync = False
        return {}

    def on_optimizer_update(self, trainer):
        if not self.requires_optimizer_update_readout:
            return {}
        step = trainer.actor_optimizer_step
        self.pending_outer = step
        self.before_sync = True
        try:
            metrics = self.validate(trainer)
        finally:
            self.before_sync = False
        event, metadata = self.pending_events.pop(step)
        event.finish(metadata=metadata)
        self.completed.add(step)
        metrics["step/inner"] = float(step % trainer.reuse_controller.current or trainer.reuse_controller.current)
        metrics["step/reuse"] = float(trainer.reuse_controller.current)
        metrics["step/rollout_batch"] = float(trainer.global_steps)
        if Path(trainer.config.trainer.default_local_dir).parent.name != "reuse8":
            metrics["step/branch_update"] = step - self.branch_start_update
        return metrics

    def on_readout(self, trainer, outer):
        metrics = super().on_readout(trainer, outer)
        budget = trainer.update_budget
        if (
            budget is not None
            and trainer.actor_optimizer_step == budget.total
            and self.store.manifest()["status"] == "active"
        ):
            self.store.finish(metadata={"completed_updates": budget.total, "rollout_batches": trainer.global_steps})
        return metrics


class KeepRecentCheckpoints(CheckpointCallback):
    """Keep the two newest complete model, optimizer and RNG checkpoints."""

    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        if async_save:
            raise ValueError("Reuse comparison requires synchronous checkpoints")
        for kind in ("model", "optim", "extra_state"):
            if len(list((Path(checkpoint_dir) / "actor").glob(f"{kind}_world_size*"))) != 8:
                raise RuntimeError(f"Incomplete checkpoint {kind}; refuse to prune")
        folders = sorted(
            Path(checkpoint_dir).parent.glob("global_step_*"),
            key=lambda path: int(path.name.removeprefix("global_step_")),
        )
        for folder in folders[:-2]:
            shutil.rmtree(folder)


class KeepModelSnapshots(CheckpointCallback):
    """Retain all model snapshots and only the latest committed recovery state.

    Workers first save a native full checkpoint. Prune older recovery payloads
    only after the trainer has atomically published the new complete point.
    This saves retained disk space, not optimizer serialization bandwidth.
    """

    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        if async_save:
            raise ValueError("Model snapshot retention requires synchronous checkpoints")
        reuse_control = trainer.config.trainer.get("reuse_control")
        retain_model_snapshots(Path(checkpoint_dir), global_step, require_reuse_control=reuse_control is not None)


def retain_model_snapshots(checkpoint, outer, *, world_size=8, require_reuse_control=True):
    """Verify the newly committed recovery point before demoting older points."""
    checkpoint = Path(checkpoint)
    parent = checkpoint.parent
    marker = parent / "latest_checkpointed_iteration.txt"
    if int(marker.read_text()) != outer or checkpoint.name != f"global_step_{outer}":
        raise RuntimeError("Latest recovery pointer does not identify the new checkpoint")
    for kind in ("model", "optim", "extra_state"):
        expected = {f"{kind}_world_size_{world_size}_rank_{rank}.pt" for rank in range(world_size)}
        files = list((checkpoint / "actor").glob(f"{kind}_world_size*"))
        if {path.name for path in files} != expected or any(path.stat().st_size == 0 for path in files):
            raise RuntimeError(f"Incomplete new checkpoint {kind}; retain previous recovery state")
    required = (
        ("data.pt", "reuse_control.json", "trainer_state.json")
        if require_reuse_control
        else ("data.pt", "trainer_state.json")
    )
    for name in required:
        if not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size == 0:
            raise RuntimeError(f"Missing recovery payload {name}; retain previous recovery state")
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    atomic(checkpoint / "snapshot.json", {"kind": "full", "applied_update": state["actor_optimizer_step"]})
    for folder in parent.glob("global_step_*"):
        if not folder.is_dir() or int(folder.name.removeprefix("global_step_")) >= outer:
            continue
        old_state = folder / "trainer_state.json"
        if old_state.exists():
            prior = json.loads(old_state.read_text())
            snapshot = {"kind": "model_only", "applied_update": prior["actor_optimizer_step"]}
            if "global_step" in prior:
                if folder.name != f"global_step_{prior['global_step']}":
                    raise RuntimeError(f"Checkpoint outer step disagrees with folder: {folder}")
                snapshot["global_step"] = prior["global_step"]
            # Mark the point non-resumable before removing any recovery bytes.
            atomic(folder / "snapshot.json", snapshot)
        elif not (folder / "snapshot.json").exists():
            raise RuntimeError(f"Missing checkpoint identity: {folder}")
        for kind in ("optim", "extra_state"):
            for path in (folder / "actor").glob(f"{kind}_world_size*"):
                path.unlink()
        for name in ("data.pt", "reuse_control.json", "trainer_state.json"):
            (folder / name).unlink(missing_ok=True)
        transfer_queue = folder / "transfer_queue"
        if transfer_queue.exists():
            shutil.rmtree(transfer_queue)


def _dataset_specs(panel_dir):
    specs = []
    for source, _ in SOURCES:
        path = panel_dir / f"{source}.parquet"
        spec = DatasetSpec(source, "math", str(path), "math", protocol="public")
        rows = read_questions(spec)
        specs.append(
            dict(
                name=source,
                domain="math",
                path=str(path),
                verifier="math",
                n=1,
                protocol="public",
                panel_ids=[row["id"] for row in rows],
            )
        )
    return specs


def prepare(root):
    root = Path(root).resolve()
    questions = root / "shared/questions"
    from examples.mirroropd.research.studies.reuse_budget.prepare_reuse_compare import prepare as prepare_panel

    panel = prepare_panel(questions)
    base = OmegaConf.load(BASE_RUN / "config.yaml")
    for name, reuse in ARMS:
        run = root / name
        run.mkdir(parents=True, exist_ok=True)
        config = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
        config.trainer.total_training_steps = 800
        config.trainer.total_epochs = 1
        config.trainer.update_budget = {"total": 800, "eval_every": 800, "save_every": 160}
        config.trainer.reuse_control = {
            "mode": "fixed",
            "minimum": 1,
            "window": 5,
            "patience": 2,
            "threshold": 0.9,
            "warmup_updates": 0,
            "min_drop": 1e-8,
        }
        config.trainer.experiment_name = f"math-inner-{name}-800u-20261124"
        config.trainer.save_freq = 160
        config.trainer.checkpoint_callback_class = (
            "examples.mirroropd.research.studies.reuse_budget.reuse_compare.KeepRecentCheckpoints"
        )
        config.trainer.default_local_dir = str(run / "checkpoints")
        config.trainer.rollout_data_dir = str(run / "rollouts")
        config.trainer.resume_mode = "disable"
        config.trainer.resume_from_path = None
        config.trainer.val_before_train = True
        config.trainer.val_only = False
        config.trainer.test_freq = -1
        config.trainer.logger = ["console", "swanlab", "file"]
        config.trainer.n_gpus_per_node = 8
        config.actor_rollout_ref.actor.ppo_epochs = reuse
        config.actor_rollout_ref.actor.fsdp_config.forward_implementation = "vllm_aligned"
        config.actor_rollout_ref.actor.fsdp_config.forward_precision = "bf16"
        evaluation = config.trainer.evaluation
        evaluation._target_ = "examples.mirroropd.research.studies.reuse_budget.reuse_compare.PerInnerReadout"
        evaluation.output = str(run / "evaluation")
        evaluation.bootstrap = str(root / "shared/bootstrap")
        evaluation.datasets = _dataset_specs(questions)
        evaluation.accuracy_enabled = False
        evaluation.source_enabled = False
        evaluation.history_enabled = False
        evaluation.fixed_banks = {}
        evaluation.final_export = False
        evaluation.verify_export = False
        evaluation.export_outers = []
        evaluation.schedules = {
            "source": {"at": [], "every": None, "final": False},
            "history": {"at": [], "every": None, "final": False},
            "banks": {"at": [0], "every": 1, "start": 1, "final": False},
            "bench": {"at": [], "every": None, "final": False},
        }
        config.ray_kwargs.ray_init.runtime_env.py_executable = str(ROOT / ".venv-vllm028/bin/python")
        config.ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR = str(run / "tracking")
        config.ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
        config.ray_kwargs.ray_init._temp_dir = f"/tmp/{name}-math-inner-20261124"
        OmegaConf.save(config, run / "config.yaml")
        atomic(run / "setting.json", {"name": name, "reuse": reuse, "updates": 800, "heldout": panel})
    atomic(root / "campaign-status.json", {"state": "prepared", "arms": [name for name, _ in ARMS]})
    return panel


def _env(root, log_dir=None):
    env = dict(os.environ)
    env.update(
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        RAY_ADDRESS="local",
        RAY_enable_worker_prestart="0",
        RAY_prestart_worker_first_driver="0",
        SWANLAB_MODE="cloud",
        SWANLAB_LOG_DIR=str(log_dir or root / "swanlog"),
        SWANLAB_LAUNCHER=sys.executable,
        SMOKE_RAY_TMPDIR=f"/tmp/{Path(log_dir or root).name}",
        VLLM_CACHE_ROOT=str(root / "cache/vllm"),
        TRITON_CACHE_DIR=str(root / "cache/triton"),
        TORCHINDUCTOR_CACHE_DIR=str(root / "cache/inductor"),
        HF_DATASETS_CACHE=str(root / "cache/datasets"),
        PYTHONPATH=str(ROOT),
        LD_LIBRARY_PATH=str(ROOT / ".venv-vllm028/cuda-compat/usr/local/cuda-13.0/compat")
        + ":/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
    )
    return env


def bootstrap_config(config):
    """Project study-only readout options out of standalone bank generation."""
    from examples.mirroropd.research.studies.reuse_budget.reuse_compare import PerInnerReadout as StudyReadout
    from verl.trainer.evaluation.config import EvaluationConfig
    from verl.trainer.ppo.readout_callback import readout_definition

    callback, options = readout_definition(config)
    if not issubclass(callback, StudyReadout):
        return config
    options.pop("branch_start_update", None)
    options.pop("compact_panel", None)
    options.pop("heldout_cadence", None)
    EvaluationConfig.parse(options)
    projected = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    projected.trainer.evaluation = {
        "_target_": "verl.trainer.evaluation.coordinator.EvaluationCoordinator",
        **options,
    }
    return projected


def _phase(root, stage, producer=None, arm=None):
    config_path = root / (arm or "reuse8") / "config.yaml"
    env = _env(root, root / arm if arm else root / "shared")
    ray_directory = OmegaConf.select(OmegaConf.load(config_path), "ray_kwargs.ray_init._temp_dir")
    if ray_directory:
        env["SMOKE_RAY_TMPDIR"] = ray_directory
    if stage == "bootstrap":
        # Keep the historical training config unchanged. Standalone tools use
        # the shared coordinator schema rather than the per-inner study extras.
        bootstrap_path = root / "shared/bootstrap-config.yaml"
        OmegaConf.save(bootstrap_config(OmegaConf.load(config_path)), bootstrap_path)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "verl.trainer.evaluation.bootstrap",
                "--config",
                str(bootstrap_path),
                "--producer",
                producer,
            ],
            check=True,
            env=env,
        )
    else:
        if arm == "reuse16_lr5x":
            from .reuse_lr import initialize

            initialize(root)
        elif arm in {"initial_rollout", "teacher_rollout", "teacher_to_current"}:
            from .reuse_sources import initialize

            initialize(root, arm)
        elif arm.startswith("exact"):
            from .reuse_prefix import initialize

            initialize(root, arm)
        elif arm.startswith(("long", "geometric", "sweep")):
            from .reuse_long import initialize

            initialize(root, arm)
        elif (root / "fork-plan.json").exists():
            from .reuse_forks import initialize_arm

            initialize_arm(root, arm)
        subprocess.run(
            [sys.executable, "-m", __spec__.name, "--root", str(root), "train", "--arm", arm],
            check=True,
            env=env,
        )
        from .reuse_validation import validate_completion

        config = OmegaConf.load(config_path)
        setting = json.loads((root / arm / "setting.json").read_text())
        evidence = validate_completion(
            root / arm,
            origin=setting.get("branch_start_update", 0),
            target=config.trainer.update_budget.total,
            banks={"public_initial": 256, "public_teacher": 64}
            if Path(OmegaConf.select(config, "trainer.evaluation.output", default="")).name == "evaluation-256-64"
            else None,
        )
        atomic(root / arm / "training-completed.json", dict(evidence, time=time.time()))


def run_campaign(root):
    root = Path(root).resolve()
    state_file = root / "campaign-status.json"
    try:
        if importlib.metadata.version("vllm") != "0.28.0":
            raise RuntimeError("Reuse comparison requires the pinned vLLM 0.28.0 environment")
        bootstrap = root / "shared/bootstrap/manifest.json"
        if not bootstrap.exists() or json.loads(bootstrap.read_text()).get("status") != "complete":
            for producer in ("initial", "teacher", "finalize"):
                atomic(state_file, {"state": "bootstrap", "producer": producer, "time": time.time()})
                _phase(root, "bootstrap", producer=producer)
        for name, reuse in campaign_arms(root):
            if (root / name / "training-completed.json").exists():
                continue
            atomic(state_file, {"state": "training", "arm": name, "reuse": reuse, "time": time.time()})
            _phase(root, "train", arm=name)
            atomic(state_file, {"state": "arm_complete", "arm": name, "reuse": reuse, "time": time.time()})
        atomic(
            state_file, {"state": "complete", "arms": [name for name, _ in campaign_arms(root)], "time": time.time()}
        )
    except BaseException as exc:
        atomic(state_file, {"state": "failed", "error": repr(exc), "time": time.time()})
        raise


def inspect(root, *, sweep_only=False):
    root = Path(root).resolve()
    state_file = root / ("weight-sweep-status.json" if sweep_only else "campaign-status.json")
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    from .reuse_monitor import owned_trainers

    live = owned_trainers(root)
    if live:
        state = dict(state, state="training", arm=live[0]["arm"], trainer=live[0])
    arm = state.get("arm")
    if arm is None and state.get("state") in {"waiting_for_gpus", "acquiring_gpus"}:
        arm = next(
            (name for name, _ in campaign_arms(root) if not (root / name / "training-completed.json").exists()), None
        )
        if arm:
            state = dict(state, arm=arm, reuse=dict(campaign_arms(root))[arm])
    latest = {}
    metric_rows = []
    if arm:
        metrics = root / arm / "metrics.jsonl"
        if metrics.exists():
            for line in metrics.read_text().splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get("data"):
                    metric_rows.append(entry)
                    latest = entry
    evaluation = {}
    checkpoints = []
    if arm:
        compact = root / arm / "evaluation-256-64"
        evaluation_root = compact if compact.exists() else root / arm / "evaluation"
        history = root / "shared/heldout-256-64-history.jsonl"
        if arm == "reuse8" and history.exists():
            metric_rows = [json.loads(line) for line in history.read_text().splitlines()] + metric_rows
        manifests = sorted((evaluation_root / "events").glob("outer-*/manifest.json"))
        if manifests:
            latest_event = manifests[-1].parent.name
            manifest = manifests[-1]
            for candidate in reversed(manifests):
                if json.loads(candidate.read_text())["status"] == "complete":
                    manifest = candidate
                    break
            value = json.loads(manifest.read_text())
            evaluation = {
                "latest_started_event": latest_event,
                "event": manifest.parent.name,
                "status": value["status"],
                "coverage": value.get("metadata", {}).get("coverage", {}),
                "by_source": {
                    key: metric
                    for key, metric in value.get("metadata", {}).get("metrics", {}).items()
                    if "/dataset/" in key and key.endswith(("/question_mean", "/valid_rows", "/invalid_rows"))
                },
            }
        checkpoints = sorted(path.name for path in (root / arm / "checkpoints").glob("global_step_*"))
    budget = 800
    origin = 0
    future_updates = None
    if (root / "fork-plan.json").exists() and arm:
        budget = 480 if arm == "reuse8" else 640
        origin = 0 if arm == "reuse8" else 480
        future_updates = 160
    if arm and (root / arm / "setting.json").exists():
        setting = json.loads((root / arm / "setting.json").read_text())
        origin = setting["branch_start_update"]
        budget = setting["updates"]
    arm_list = campaign_arms(root)
    sweep = root / "weight-sweep-plan.json"
    if sweep.exists():
        from .reuse_weight_sweep import sweep_arms

        selected = sweep_arms(json.loads(sweep.read_text()))
        arm_list = selected if sweep_only else arm_list + [v for v in selected if v[0] not in dict(arm_list)]
    if sweep_only and arm not in dict(arm_list):
        arm = None
    arm_list = [(name, reuse) for name, reuse in arm_list if (root / name / "setting.json").exists()]
    future_budgets = {
        name: json.loads((root / name / "setting.json").read_text()).get("additional_updates", future_updates or budget)
        for name, _ in arm_list
    }
    progress_summary = (
        summarize(metric_rows, arm, arm_list, time.time(), budget=budget, origin=origin, future_updates=future_budgets)
        if arm and metric_rows
        else {}
    )
    if sweep_only and progress_summary:
        from .reuse_inspection import sweep_eta

        progress_summary["eta"] = sweep_eta(root, arm_list, arm, time.time())
    if state.get("state") in {"waiting_for_gpus", "acquiring_gpus"} and progress_summary:
        progress_summary["eta"] = {
            "status": "waiting_for_gpus",
            "reason": "Reservation held by another job; completion time cannot include an unknown queue delay",
        }
    return {
        "campaign": state,
        "latest_metrics": latest,
        "latest_evaluation": evaluation,
        "checkpoints": checkpoints,
        "swanlab_local_runs": sum(1 for _ in root.glob("*/run-*/files/swanlab-metadata.json")),
        "time": time.time(),
        "progress_summary": progress_summary,
        "panel_transition": json.loads((root / "panel-switch.json").read_text())
        if (root / "panel-switch.json").exists()
        else None,
    }


def launch(root):
    """Submit the scientific campaign without a waiting wrapper or legacy watch."""
    root = Path(root).resolve()
    receipt = submit_gpu(
        [str(ROOT / ".venv-vllm028/bin/python"), "-m", __spec__.name, "--root", str(root), "run"],
        output=root,
        cwd=ROOT,
        environment=_env(root),
        gpu_count=8,
        cpus=120,
        memory_mib=1048576,
    )
    atomic(root / "launch.json", receipt)
    atomic(root / "campaign-status.json", dict(state="queued", job_id=receipt["job_id"], time=time.time()))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("action", choices=("prepare", "run", "launch", "inspect", "train"))
    parser.add_argument("--arm")
    parser.add_argument("--sweep-only", action="store_true", help="Inspect only the selected sweep queue")
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(prepare(args.root), indent=2))
    elif args.action == "run":
        run_campaign(args.root)
    elif args.action == "launch":
        launch(args.root)
    elif args.action == "inspect":
        print(json.dumps(inspect(args.root, sweep_only=args.sweep_only), indent=2, ensure_ascii=False))
    elif args.action == "train":
        if args.arm is None:
            parser.error("train requires --arm")
        from .reuse_lr import run_pending

        run_pending(args.root, args.arm)
        from verl.trainer.main_ppo import main as train

        train(OmegaConf.load(args.root / args.arm / "config.yaml"))


if __name__ == "__main__":
    main()
