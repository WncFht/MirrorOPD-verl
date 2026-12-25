# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified HyperQueue workflow validator, DAG builder, submitter, resume, and status CLI."""

from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.launchers import checkpoints, policy, runtime
from examples.mirroropd.launchers import eval as evaluation

WORKER6_MAX_CPUS = 12
VALID_EVAL_GPUS = {1, 2, 4, 8}
VALID_MODES = {"train_eval", "train_only", "train_export", "eval_only"}
RUNTIME_MODULE = "examples.mirroropd.launchers.runtime"


def _hq_python() -> str:
    """Return the shared cross-node virtualenv Python (avoid baking node-local ``/tmp`` paths into HQ TOML)."""
    shared = runtime.default_venv_src() / "bin" / "python"
    return str(shared) if shared.exists() else sys.executable


def hq_python() -> str:
    """Public accessor for the shared cross-node HQ Python executable."""
    return _hq_python()


def default_hq_dir() -> Path | None:
    """Resolve the active HyperQueue server directory via pure-stdlib ``launchers.runtime``."""
    return runtime.default_hq_dir()


def is_artifact_complete(artifact_dir: str | os.PathLike[str]) -> bool:
    """Return True iff ``artifact_dir/manifest.json`` exists with schema_version==1 and status=='complete'."""
    manifest_path = Path(artifact_dir).expanduser() / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        return isinstance(payload, dict) and payload.get("schema_version") == 1 and payload.get("status") == "complete"
    except (OSError, json.JSONDecodeError):
        return False


def assert_clean_bootstrap_target(child_dir: Path, producer: str) -> None:
    """Refuse scheduling a bootstrap producer over a non-empty incomplete directory."""
    if child_dir.exists() and (not child_dir.is_dir() or any(e.name != ".writer.lock" for e in child_dir.iterdir())):
        raise RuntimeError(
            f"Cannot schedule bootstrap producer {producer!r}: {child_dir} is already non-empty; "
            "clean that incomplete child or pass a fresh --eval-bootstrap root."
        )


def _max_cpu_worker_cpus(max_worker_cpus: int | None = None) -> int:
    if max_worker_cpus is not None:
        return int(max_worker_cpus)
    env_val = os.environ.get("MIRROROPD_HQ_MAX_CPU_WORKERS", "").strip()
    if env_val:
        parsed = int(env_val)
        if parsed < 1:
            raise ValueError(f"MIRROROPD_HQ_MAX_CPU_WORKERS must be positive, got {env_val!r}")
        return parsed
    return WORKER6_MAX_CPUS


def _unique_stamp() -> str:
    return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"


unique_stamp = _unique_stamp


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _normalize_steps(steps: Sequence[str | int] | str | int | None = None) -> list[int]:
    if steps is None:
        raw: list[str | int] = []
    elif isinstance(steps, str):
        raw = [part.strip() for part in steps.split(",") if part.strip()]
    elif isinstance(steps, int):
        raw = [steps]
    else:
        raw = list(steps)

    parsed: list[int] = []
    for item in raw:
        val_str = str(item).strip().removeprefix("u")
        if not val_str.isdecimal() or int(val_str) <= 0:
            raise ValueError(f"HQ export/eval requires positive update steps, got {item!r}")
        val = int(val_str)
        if val not in parsed:
            parsed.append(val)
    return parsed


def _parse_steps_arg(raw: str | None) -> list[int]:
    if not raw:
        return []
    return _normalize_steps(raw)


def _load_gpu_guard_submodule(submodule: str) -> Any | None:
    """Import ``gpu_guard.<submodule>`` cleanly via ``importlib`` without mutating process import paths."""
    full_name = f"gpu_guard.{submodule}"
    if full_name in sys.modules:
        return sys.modules[full_name]

    pkg_dir = paths.workspace_root() / "cluster_tools" / "gpu_guard"
    init_file = pkg_dir / "__init__.py"
    sub_file = pkg_dir / f"{submodule}.py"
    if init_file.is_file() and sub_file.is_file():
        try:
            if "gpu_guard" not in sys.modules:
                pkg_spec = importlib.util.spec_from_file_location(
                    "gpu_guard",
                    init_file,
                    submodule_search_locations=[str(pkg_dir)],
                )
                if pkg_spec is None or pkg_spec.loader is None:
                    return None
                pkg_module = importlib.util.module_from_spec(pkg_spec)
                sys.modules["gpu_guard"] = pkg_module
                pkg_spec.loader.exec_module(pkg_module)
            return importlib.import_module(full_name)
        except Exception:
            return None

    try:
        return importlib.import_module(full_name)
    except ImportError:
        return None


def _compose_job_config(path: Path) -> dict[str, Any]:
    """Compose YAML/JSON training config via Hydra; fail explicitly if PyYAML is missing for YAML."""
    if path.suffix.lower() != ".json":
        try:
            import yaml  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                f"PyYAML is required to load YAML config {path}; install PyYAML to validate YAML workflows"
            ) from exc
    return policy.compose_training_config(path)


def _train_gpus_from_config(
    config_yaml: Path | None,
    config_json: Path | None,
    *,
    composed_cfg: dict[str, Any] | None = None,
) -> int:
    cfg = composed_cfg
    if cfg is None:
        cfg_path = config_yaml or config_json
        if cfg_path is None or not cfg_path.expanduser().is_file():
            return 8
        try:
            cfg = _compose_job_config(cfg_path.expanduser())
        except Exception:
            return 8
    trainer = cfg.get("trainer")
    if isinstance(trainer, dict):
        n_gpus = trainer.get("n_gpus_per_node")
        if type(n_gpus) is int and n_gpus > 0:
            return n_gpus
    return 8


def _is_training_complete(
    exp_name: str,
    *,
    config_yaml: Path | None = None,
    config_json: Path | None = None,
    composed_cfg: dict[str, Any] | None = None,
    tmp: bool = False,
) -> bool:
    exp_dir = paths.model_dir(exp_name, tmp=tmp).resolve()
    marker = exp_dir / checkpoints.TRAIN_COMPLETE_FILENAME
    if not marker.is_file():
        return False
    cfg_source = composed_cfg
    if cfg_source is None:
        cfg_path = config_yaml or config_json
        if cfg_path is not None and cfg_path.expanduser().is_file():
            try:
                cfg_source = _compose_job_config(cfg_path.expanduser())
            except Exception:
                return False
    if cfg_source is not None:
        from examples.mirroropd.launchers import train

        try:
            normalized = train.normalize_effective_config(copy.deepcopy(cfg_source), exp_dir, tmp=tmp)
            if not train.is_train_complete(exp_dir, exp_name=exp_name, config=normalized):
                return False
            trainer = normalized["trainer"]
            ckpts_dir = Path(str(trainer["default_local_dir"])).expanduser().resolve()
            checkpoints.verify_train_complete_artifacts(exp_dir, trainer, ckpts_dir)
            return True
        except Exception:
            return False
    return True


def validate_job_spec(
    *,
    exp_name: str,
    steps: Sequence[str | int] = (),
    mode: str = "train_eval",
    eval_gpus: int = 8,
    export_cpus: int = 12,
    score_cpus: int = 12,
    max_worker_cpus: int | None = None,
    config_json: Path | None = None,
    config_yaml: Path | None = None,
    composed_cfg: dict[str, Any] | None = None,
    tmp: bool = False,
    check_paths: bool = False,
) -> list[str]:
    """Pure, side-effect-free pre-flight validator. Returns a list of error strings."""
    errors: list[str] = []
    max_cpus = _max_cpu_worker_cpus(max_worker_cpus)
    if not exp_name or not str(exp_name).strip():
        errors.append("exp_name must be non-empty")
    if mode not in VALID_MODES:
        errors.append(f"Invalid mode {mode!r}; expected one of {sorted(VALID_MODES)}")
    if eval_gpus not in VALID_EVAL_GPUS:
        errors.append(f"eval_gpus must be one of {sorted(VALID_EVAL_GPUS)}, got {eval_gpus}")
    if export_cpus > max_cpus:
        errors.append(f"export_cpus={export_cpus} exceeds CPU worker capacity ({max_cpus})")
    if score_cpus > max_cpus:
        errors.append(f"score_cpus={score_cpus} exceeds CPU worker capacity ({max_cpus})")
    if config_json is not None and config_yaml is not None:
        errors.append("--config-json and --config-yaml are mutually exclusive")

    try:
        parsed_steps = _normalize_steps(steps)
    except ValueError as exc:
        errors.append(str(exc))
        parsed_steps = []

    if mode != "train_only" and not parsed_steps:
        errors.append(f"mode={mode!r} requires at least one positive update step")

    cfg = composed_cfg
    cfg_path = config_yaml or config_json
    if cfg is None and cfg_path is not None:
        resolved_cfg = cfg_path.expanduser()
        if not resolved_cfg.is_file():
            if check_paths:
                errors.append(f"Config file not found: {resolved_cfg}")
        else:
            try:
                cfg = _compose_job_config(resolved_cfg)
            except ImportError:
                raise
            except Exception as exc:
                errors.append(f"Failed to compose config {resolved_cfg}: {exc}")

    if cfg is not None:
        data_cfg = cfg.get("data") if isinstance(cfg.get("data"), dict) else {}
        actor_cfg = cfg.get("actor_rollout_ref") if isinstance(cfg.get("actor_rollout_ref"), dict) else {}
        actor_inner = actor_cfg.get("actor") if isinstance(actor_cfg.get("actor"), dict) else {}
        max_prompt = data_cfg.get("max_prompt_length")
        max_resp = data_cfg.get("max_response_length")
        max_tok = actor_inner.get("ppo_max_token_len_per_gpu")
        if isinstance(max_prompt, int) and isinstance(max_resp, int) and isinstance(max_tok, int):
            required = max_prompt + max_resp
            if max_tok < required:
                errors.append(
                    f"ppo_max_token_len_per_gpu={max_tok} < max_prompt_length + max_response_length ({required})"
                )
        trainer_cfg = cfg.get("trainer") if isinstance(cfg.get("trainer"), dict) else {}
        resume_path = trainer_cfg.get("resume_from_path")
        budget_cfg = trainer_cfg.get("update_budget")
        if isinstance(resume_path, str) and resume_path:
            rp = Path(resume_path)
            if check_paths and not rp.exists():
                errors.append(f"resume_from_path does not exist: {rp}")
            rc_path = rp / "reuse_control.json"
            if rc_path.is_file() and isinstance(budget_cfg, dict) and isinstance(budget_cfg.get("total"), int):
                saved = json.loads(rc_path.read_text(encoding="utf-8"))
                saved_total = saved.get("budget", {}).get("total")
                if isinstance(saved_total, int) and budget_cfg["total"] < saved_total:
                    errors.append(
                        f"trainer.update_budget.total={budget_cfg['total']} < saved checkpoint total={saved_total}"
                    )
        if mode != "eval_only":
            try:
                policy.validate_run_policy(cfg, mode="tmp" if tmp else "formal")
            except ValueError as exc:
                errors.append(f"Run policy violation: {exc}")

    if check_paths and mode == "eval_only" and parsed_steps:
        missing = [s for s in parsed_steps if not _step_dir(exp_name, s, tmp=tmp).exists()]
        if len(missing) == len(parsed_steps):
            errors.append(f"No checkpoints found for {exp_name} at steps {parsed_steps}")

    return errors


def _wrap_gpu_guard(cmd: list[str], *, log_path: Path, use_gpu_guard: bool) -> list[str]:
    if not use_gpu_guard:
        return cmd
    return [_hq_python(), "-m", "gpu_guard", "run", "--log", str(log_path), "--", *cmd]


def _task_block(
    *,
    name: str,
    task_id: int,
    command: list[str],
    cpus: int,
    gpus: int = 0,
    deps: Sequence[int] = (),
    env: dict[str, str] | None = None,
    log_dir: Path,
    log_path: str | Path | None = None,
    priority: int = 0,
) -> str:
    # Match gpu_guard.scheduler TOML semantics (.log/.log.err, crash_limit, pin).
    stdout_path = str(log_path) if log_path is not None else str(log_dir / f"{name}.log")
    stderr_path = f"{stdout_path}.err"
    lines = [
        "[[task]]",
        f"id = {task_id}",
        f"cwd = {_toml_str(str(paths.REPO_ROOT))}",
        f"command = [{', '.join(_toml_str(c) for c in command)}]",
        f"stdout = {_toml_str(stdout_path)}",
        f"stderr = {_toml_str(stderr_path)}",
        'crash_limit = "never-restart"',
        'pin = "taskset"',
        f"priority = {priority}",
        f"deps = [{', '.join(str(d) for d in deps)}]",
        "[[task.request]]",
    ]
    resources = f'"cpus" = {cpus}'
    if gpus > 0:
        resources += f', "gpus/nvidia" = {gpus}'
    lines.append(f"resources = {{ {resources} }}")
    if env:
        lines.append("[task.env]")
        for key, val in env.items():
            lines.append(f"{key} = {_toml_str(val)}")
    return "\n".join(lines)


def _worker_environment() -> dict[str, str]:
    """Carry local workspace, model root, CUDA loader, and guard state through HQ without secrets."""
    env = {
        "PYTHONPATH": os.pathsep.join([str(paths.REPO_ROOT), str(paths.workspace_root() / "cluster_tools")]),
        "PYTHONUNBUFFERED": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "MIRROROPD_WORKSPACE": str(paths.workspace_root()),
        "MODEL_ROOT": str(paths.pretrained_model_root()),
    }
    for key in ("LD_LIBRARY_PATH", "GPU_GUARD_STATE", "MIRROROPD_STORE", "DATA_ROOT"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def build_workflow_tasks(
    *,
    exp_name: str,
    steps: Sequence[str | int] = (),
    mode: str = "train_eval",
    suite: str = "all",
    config_json: Path | None = None,
    config_yaml: Path | None = None,
    composed_cfg: dict[str, Any] | None = None,
    tmp: bool = False,
    train_cpus: int = 64,
    train_gpus: int | None = None,
    export_cpus: int = 12,
    eval_cpus: int = 64,
    score_cpus: int = 12,
    max_worker_cpus: int | None = None,
    eval_gpus: int = 8,
    priority: int = 0,
    use_gpu_guard: bool = False,
    include_train: bool = True,
    skip_completed: bool = False,
) -> list[dict[str, Any]]:
    """Build per-checkpoint independent DAG tasks using the late-bound ``launchers.runtime`` entrypoint."""
    parsed_steps = _normalize_steps(steps)
    resolved_cfg = composed_cfg
    if resolved_cfg is None:
        cfg_path = config_yaml or config_json
        if cfg_path is not None and cfg_path.expanduser().is_file():
            try:
                resolved_cfg = _compose_job_config(cfg_path.expanduser())
            except ImportError:
                raise
            except Exception:
                resolved_cfg = None
    errors = validate_job_spec(
        exp_name=exp_name,
        steps=parsed_steps,
        mode=mode,
        eval_gpus=eval_gpus,
        export_cpus=export_cpus,
        score_cpus=score_cpus,
        max_worker_cpus=max_worker_cpus,
        config_json=config_json,
        config_yaml=config_yaml,
        composed_cfg=resolved_cfg,
        tmp=tmp,
        check_paths=False,
    )
    if errors:
        raise ValueError("; ".join(errors))

    exp_dir = paths.model_dir(exp_name, tmp=tmp)
    log_dir = exp_dir / "logs" / "hq"
    py = _hq_python()
    resolved_train_gpus = (
        int(train_gpus)
        if train_gpus is not None
        else _train_gpus_from_config(config_yaml, config_json, composed_cfg=resolved_cfg)
    )

    common_env = _worker_environment()
    cpu_env = {**common_env, "CUDA_VISIBLE_DEVICES": ""}
    gen_env = dict(common_env)

    tasks: list[dict[str, Any]] = []
    next_id = 0
    train_task_id: int | None = None

    should_schedule_train = mode in {"train_eval", "train_only", "train_export"} and include_train
    if (
        should_schedule_train
        and skip_completed
        and _is_training_complete(
            exp_name, config_yaml=config_yaml, config_json=config_json, composed_cfg=resolved_cfg, tmp=tmp
        )
    ):
        should_schedule_train = False

    if should_schedule_train:
        train_cmd = [py, "-m", RUNTIME_MODULE, "train", "--name", exp_name]
        if config_yaml is not None:
            train_cmd.extend(["--config-yaml", str(config_yaml.expanduser().resolve())])
        elif config_json is not None:
            train_cmd.extend(["--config-json", str(config_json.expanduser().resolve())])
        if tmp:
            train_cmd.append("--tmp")
        train_task_id = next_id
        next_id += 1
        tasks.append(
            {
                "id": train_task_id,
                "name": "train",
                "command": _wrap_gpu_guard(
                    train_cmd, log_path=log_dir / "train.guard.log", use_gpu_guard=use_gpu_guard
                ),
                "cpus": train_cpus,
                "gpus": resolved_train_gpus,
                "deps": [],
                "env": common_env,
                "log": str(log_dir / "train.log"),
                "priority": priority,
                "resources": {"cpus": train_cpus, "gpus/nvidia": resolved_train_gpus},
            }
        )

    if mode == "train_only":
        return tasks

    single_step = len(parsed_steps) == 1
    for s in parsed_steps:
        ckpt_dir = _step_dir(exp_name, s, tmp=tmp)
        hf_dir = checkpoints.canonical_hf_dir(ckpt_dir)
        eval_dir = paths.eval_dir(exp_name, s, suite, tmp=tmp)
        suffix = "" if single_step else f"_u{s}"

        # Strictly separate HF export completion from evaluation completion:
        # NEVER skip an HF export step based on an existing evaluation directory!
        export_done = checkpoints.is_hf_export_complete(ckpt_dir, hf_dir)
        skip_export = skip_completed and train_task_id is None and export_done
        export_id: int | None = None
        if not skip_export:
            export_cmd = [
                py,
                "-m",
                RUNTIME_MODULE,
                "export",
                "--src",
                str(ckpt_dir),
                "--dst",
                str(hf_dir),
            ]
            export_id = next_id
            next_id += 1
            tasks.append(
                {
                    "id": export_id,
                    "name": f"export{suffix}",
                    "command": export_cmd,
                    "cpus": export_cpus,
                    "gpus": 0,
                    "deps": [train_task_id] if train_task_id is not None else [],
                    "env": cpu_env,
                    "log": str(log_dir / f"export{suffix}.log"),
                    "priority": priority,
                    "resources": {"cpus": export_cpus},
                }
            )

        if mode == "train_export":
            continue

        # Only skip evaluation when the current HF export is already complete and its content
        # identity matches the authoritatively verified evaluation directory!
        eval_done = False
        if skip_export and evaluation.has_eval_completion_markers(eval_dir):
            current_model_id = evaluation.resolve_expected_model_identity(hf_dir)
            if current_model_id is not None:
                eval_done = evaluation.is_eval_complete(
                    eval_dir,
                    suite=suite,
                    expected_model=current_model_id,
                )
        if eval_done:
            continue

        # Internal single-step eval invocation uses --step <s_update> for the runtime eval subcommand.
        eval_base = [
            py,
            "-m",
            RUNTIME_MODULE,
            "eval",
            "--model",
            str(hf_dir),
            "--suite",
            suite,
            "--name",
            exp_name,
            "--step",
            str(s),
        ]
        if tmp:
            eval_base.append("--tmp")

        gen_id = next_id
        next_id += 1
        gen_cmd = [*eval_base, "--phase", "generate", "--gpus", str(eval_gpus)]
        tasks.append(
            {
                "id": gen_id,
                "name": f"eval_generate{suffix}",
                "command": _wrap_gpu_guard(
                    gen_cmd, log_path=log_dir / f"eval_generate{suffix}.guard.log", use_gpu_guard=use_gpu_guard
                ),
                "cpus": eval_cpus if eval_gpus > 1 else score_cpus,
                "gpus": eval_gpus,
                "deps": [export_id] if export_id is not None else ([] if train_task_id is None else [train_task_id]),
                "env": gen_env,
                "log": str(log_dir / f"eval_generate{suffix}.log"),
                "priority": priority,
                "resources": {"cpus": eval_cpus if eval_gpus > 1 else score_cpus, "gpus/nvidia": eval_gpus},
            }
        )

        score_id = next_id
        next_id += 1
        tasks.append(
            {
                "id": score_id,
                "name": f"eval_score{suffix}",
                "command": [*eval_base, "--phase", "score", "--workers", str(score_cpus)],
                "cpus": score_cpus,
                "gpus": 0,
                "deps": [gen_id],
                "env": cpu_env,
                "log": str(log_dir / f"eval_score{suffix}.log"),
                "priority": priority,
                "resources": {"cpus": score_cpus},
            }
        )

    return tasks


def wrap_gpu_guard(cmd: list[str], *, log_path: Path, use_gpu_guard: bool = True) -> list[str]:
    return _wrap_gpu_guard(cmd, log_path=log_path, use_gpu_guard=use_gpu_guard)


def worker_environment() -> dict[str, str]:
    return _worker_environment()


def eval_pool_task(
    *,
    task_id: int,
    name: str,
    targets: Sequence[str],
    deps: Sequence[int],
    log_dir: Path,
    priority: int,
    tmp: bool = False,
    gpus: int = 8,
    cpus: int = 64,
    workers: int = 32,
    use_gpu_guard: bool = True,
) -> dict[str, Any]:
    """Build one multi-GPU ``runtime eval-pool`` HQ task dictionary."""
    cmd = [_hq_python(), "-m", RUNTIME_MODULE, "eval-pool", "--gpus", str(gpus), "--workers", str(workers)]
    for target in targets:
        cmd.extend(["--target", target])
    if tmp:
        cmd.append("--tmp")
    return {
        "id": task_id,
        "name": name,
        "command": _wrap_gpu_guard(cmd, log_path=log_dir / f"{name}.guard.log", use_gpu_guard=use_gpu_guard),
        "cpus": cpus,
        "gpus": gpus,
        "deps": list(deps),
        "env": _worker_environment(),
        "log": str(log_dir / f"{name}.log"),
        "priority": priority,
        "resources": {"cpus": cpus, "gpus/nvidia": gpus},
    }


def append_tiered_eval_tasks(
    tasks: list[dict[str, Any]],
    *,
    next_id: int,
    exp_name: str,
    run_dir: Path,
    save_steps: Sequence[int],
    milestone_steps: set[int],
    milestone_suites: Sequence[str],
    curve_suite: str | None,
    deps: Sequence[int],
    log_dir: Path,
    arm_priority: int,
    milestone_task_name: str = "eval_milestones",
    curve_task_name: str = "eval_curve",
    curve_priority_offset: int = 15,
    tmp: bool = False,
    use_gpu_guard: bool = True,
) -> int:
    """Append decoupled milestone + intermediate-curve eval-pool tasks to ``tasks``."""
    milestones = [int(s) for s in save_steps if int(s) in milestone_steps]
    intermediates = [int(s) for s in save_steps if int(s) not in milestone_steps]

    if milestones and milestone_suites:
        milestone_targets = [
            f"{exp_name}:{s}:{run_dir / 'ckpts' / f'u{s}' / 'hf'}:{suite}"
            for s in milestones
            for suite in milestone_suites
        ]
        tasks.append(
            eval_pool_task(
                task_id=next_id,
                name=milestone_task_name,
                targets=milestone_targets,
                deps=deps,
                log_dir=log_dir,
                priority=max(1, arm_priority - 1),
                tmp=tmp,
                use_gpu_guard=use_gpu_guard,
            )
        )
        next_id += 1

    if intermediates and curve_suite:
        curve_targets = [f"{exp_name}:{s}:{run_dir / 'ckpts' / f'u{s}' / 'hf'}:{curve_suite}" for s in intermediates]
        tasks.append(
            eval_pool_task(
                task_id=next_id,
                name=curve_task_name,
                targets=curve_targets,
                deps=deps,
                log_dir=log_dir,
                priority=max(1, arm_priority - curve_priority_offset),
                tmp=tmp,
                use_gpu_guard=use_gpu_guard,
            )
        )
        next_id += 1
    return next_id


def prepend_bootstrap_tasks(
    base_tasks: Sequence[dict[str, Any]],
    *,
    exp_name: str,
    config_yaml: Path,
    cfg: Mapping[str, Any],
    mode: str = "formal",
    use_gpu_guard: bool = True,
    priority: int = 0,
    bootstrap_via_runtime: bool = False,
    teacher_tp: int = 1,
    teacher_resume: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Prepend ``verl.trainer.evaluation.bootstrap`` producer tasks ahead of ``train`` when incomplete."""
    eval_cfg = cfg.get("trainer", {}).get("evaluation") if mode == "formal" else None
    bootstrap_raw = eval_cfg.get("bootstrap") if isinstance(eval_cfg, Mapping) else None
    if not bootstrap_raw or is_artifact_complete(bootstrap_raw):
        return [copy.deepcopy(t) for t in base_tasks]

    bootstrap_root = Path(str(bootstrap_raw)).expanduser()
    resolved_cfg_path = Path(config_yaml).expanduser().resolve()
    log_dir = paths.model_dir(exp_name, tmp=False) / "logs" / "hq"
    py = _hq_python()
    common_env = _worker_environment()
    if extra_env:
        common_env = {**common_env, **{str(k): str(v) for k, v in extra_env.items()}}
    cpu_env = {**common_env, "CUDA_VISIBLE_DEVICES": ""}

    source_enabled = bool(eval_cfg.get("source_enabled", False))
    accuracy_enabled = bool(eval_cfg.get("accuracy_enabled", True))
    initial_complete = is_artifact_complete(bootstrap_root / "initial")
    teacher_complete = is_artifact_complete(bootstrap_root / "teacher")

    producers_to_run: list[str] = []
    if not initial_complete:
        assert_clean_bootstrap_target(bootstrap_root / "initial", "initial")
        if accuracy_enabled:
            assert_clean_bootstrap_target(bootstrap_root / "initial-accuracy", "initial")
        if source_enabled:
            assert_clean_bootstrap_target(bootstrap_root / "source", "initial")
        producers_to_run.append("initial")
    elif accuracy_enabled and not is_artifact_complete(bootstrap_root / "initial-accuracy"):
        raise RuntimeError(f"Missing required accuracy artifact {bootstrap_root / 'initial-accuracy'}")
    if not teacher_complete:
        assert_clean_bootstrap_target(bootstrap_root / "teacher", "teacher")
        if accuracy_enabled:
            assert_clean_bootstrap_target(bootstrap_root / "teacher-accuracy", "teacher")
        producers_to_run.append("teacher")
    elif accuracy_enabled and not is_artifact_complete(bootstrap_root / "teacher-accuracy"):
        raise RuntimeError(f"Missing required accuracy artifact {bootstrap_root / 'teacher-accuracy'}")
    if source_enabled and initial_complete and not is_artifact_complete(bootstrap_root / "source"):
        assert_clean_bootstrap_target(bootstrap_root / "source", "source")
        producers_to_run.append("source")

    bootstrap_tasks: list[dict[str, Any]] = []
    prev_id: int | None = None
    for producer in producers_to_run:
        tid = len(bootstrap_tasks)
        if bootstrap_via_runtime:
            b_cmd = [
                py,
                "-m",
                RUNTIME_MODULE,
                "bootstrap",
                "--config",
                str(resolved_cfg_path),
                "--producer",
                producer,
                "--tensor-parallel",
                str(int(teacher_tp) if producer == "teacher" else 1),
            ]
            if producer == "teacher" and teacher_resume is not None:
                b_cmd.extend(["--resume-generation", str(teacher_resume.expanduser().resolve())])
        else:
            b_cmd = [
                py,
                "-m",
                "verl.trainer.evaluation.bootstrap",
                "--config",
                str(resolved_cfg_path),
                "--producer",
                producer,
            ]
            if producer == "teacher" and int(teacher_tp) > 1:
                b_cmd.extend(["--tensor-parallel", str(int(teacher_tp))])
            if producer == "teacher" and teacher_resume is not None:
                b_cmd.extend(["--resume-generation", str(teacher_resume.expanduser().resolve())])
        bootstrap_tasks.append(
            {
                "id": tid,
                "name": f"bootstrap_{producer}",
                "command": _wrap_gpu_guard(
                    b_cmd, log_path=log_dir / f"bootstrap_{producer}.guard.log", use_gpu_guard=use_gpu_guard
                ),
                "cpus": 64,
                "gpus": 8,
                "deps": [prev_id] if prev_id is not None else [],
                "env": common_env,
                "log": str(log_dir / f"bootstrap_{producer}.log"),
                "priority": priority,
                "resources": {"cpus": 64, "gpus/nvidia": 8},
            }
        )
        prev_id = tid

    finalize_id = len(bootstrap_tasks)
    finalize_cmd = (
        [
            py,
            "-m",
            RUNTIME_MODULE,
            "bootstrap",
            "--config",
            str(resolved_cfg_path),
            "--producer",
            "finalize",
        ]
        if bootstrap_via_runtime
        else [
            py,
            "-m",
            "verl.trainer.evaluation.bootstrap",
            "--config",
            str(resolved_cfg_path),
            "--producer",
            "finalize",
        ]
    )
    bootstrap_tasks.append(
        {
            "id": finalize_id,
            "name": "bootstrap_finalize",
            "command": finalize_cmd,
            "cpus": 12,
            "gpus": 0,
            "deps": [prev_id] if prev_id is not None else [],
            "env": cpu_env,
            "log": str(log_dir / "bootstrap_finalize.log"),
            "priority": priority,
            "resources": {"cpus": 12},
        }
    )

    offset = len(bootstrap_tasks)
    shifted_tasks: list[dict[str, Any]] = []
    for task in base_tasks:
        shifted = copy.deepcopy(task)
        shifted["id"] = int(task["id"]) + offset
        shifted_deps = [int(dep) + offset for dep in task.get("deps", ())]
        if task.get("name") == "train":
            shifted_deps = [finalize_id, *shifted_deps]
        shifted["deps"] = shifted_deps
        shifted_tasks.append(shifted)
    return [*bootstrap_tasks, *shifted_tasks]


def submit_named_workflow(
    job_name: str,
    tasks: Sequence[dict[str, Any]],
    *,
    work_dir: Path,
    hq_dir: Path | None = None,
    dry_run: bool = False,
) -> Path:
    """Render an HQ workflow TOML under ``work_dir/logs/hq/`` and optionally submit it."""
    log_dir = work_dir / "logs" / "hq"
    log_dir.mkdir(parents=True, exist_ok=True)
    toml_text = render_workflow_toml(job_name, tasks, log_dir=log_dir)
    toml_path = log_dir / (f"{job_name}.dry_run.toml" if dry_run else f"{job_name}.toml")
    runtime.write_text_atomic(toml_path, toml_text)
    if not dry_run:
        resolved_hq_dir = hq_dir if hq_dir is not None else default_hq_dir()
        if resolved_hq_dir is None:
            raise RuntimeError("HQ server directory not found")
        receipt_dir = log_dir / f"submit_{_unique_stamp()}"
        submit_workflow(
            toml_path,
            hq_dir=resolved_hq_dir,
            dry_run=False,
            tasks=tasks,
            exp_name=job_name,
            receipt_dir=receipt_dir,
        )
    return toml_path


def _step_dir(exp_name: str, step: int, *, tmp: bool = False) -> Path:
    """Return the published update alias or locate its native checkpoint directory."""
    alias = paths.ckpt_dir(exp_name, step, tmp=tmp)
    if alias.exists():
        return alias
    try:
        return checkpoints.resolve_checkpoint(alias)
    except FileNotFoundError:
        return alias
    except ValueError as exc:
        if "found 0" in str(exc):
            return alias
        raise


def render_workflow_toml(exp_name: str, tasks: Sequence[dict[str, Any]], *, log_dir: Path) -> str:
    blocks = [f"name = {_toml_str(exp_name)}"]
    for task in tasks:
        blocks.append(
            _task_block(
                name=task["name"],
                task_id=task["id"],
                command=task["command"],
                cpus=task["cpus"],
                gpus=task.get("gpus", 0),
                deps=task.get("deps", ()),
                env=task.get("env"),
                log_dir=log_dir,
                log_path=task.get("log"),
                priority=task.get("priority", 0),
            )
        )
    return "\n\n".join(blocks) + "\n"


def build_workflow_toml(
    *,
    exp_name: str,
    steps: Sequence[str | int] = (),
    mode: str = "train_eval",
    suite: str = "all",
    config_json: Path | None = None,
    config_yaml: Path | None = None,
    tmp: bool = False,
    train_cpus: int = 64,
    export_cpus: int = 12,
    eval_cpus: int = 64,
    score_cpus: int = 12,
    eval_gpus: int = 8,
    priority: int = 0,
    use_gpu_guard: bool = False,
    include_train: bool = True,
    skip_completed: bool = False,
) -> str:
    """Generate an HQ workflow TOML with per-checkpoint independent export/eval DAGs."""
    tasks = build_workflow_tasks(
        exp_name=exp_name,
        steps=steps,
        mode=mode,
        suite=suite,
        config_json=config_json,
        config_yaml=config_yaml,
        tmp=tmp,
        train_cpus=train_cpus,
        export_cpus=export_cpus,
        eval_cpus=eval_cpus,
        score_cpus=score_cpus,
        eval_gpus=eval_gpus,
        priority=priority,
        use_gpu_guard=use_gpu_guard,
        include_train=include_train,
        skip_completed=skip_completed,
    )
    log_dir = paths.model_dir(exp_name, tmp=tmp) / "logs" / "hq"
    return render_workflow_toml(exp_name, tasks, log_dir=log_dir)


def _try_cluster_scheduler() -> Any | None:
    return _load_gpu_guard_submodule("scheduler")


def submit_workflow(
    toml_path: Path,
    *,
    hq_dir: Path | None = None,
    dry_run: bool = False,
    tasks: Sequence[dict[str, Any]] | None = None,
    exp_name: str | None = None,
    receipt_dir: Path | None = None,
) -> list[str]:
    cmd = ["hq"]
    if hq_dir is not None:
        cmd.extend(["--server-dir", str(hq_dir)])
    cmd.extend(["job", "submit-file", str(toml_path)])
    if dry_run:
        return cmd

    scheduler = _try_cluster_scheduler()
    if scheduler is not None and tasks is not None and exp_name is not None and receipt_dir is not None:
        previous = os.environ.get("HQ_SERVER_DIR")
        try:
            if hq_dir is not None:
                os.environ["HQ_SERVER_DIR"] = str(hq_dir)
            receipt = scheduler.submit_graph(
                list(tasks),
                name=exp_name,
                cwd=paths.REPO_ROOT,
                environment=_worker_environment(),
                output=receipt_dir,
            )
        finally:
            if hq_dir is not None:
                if previous is None:
                    os.environ.pop("HQ_SERVER_DIR", None)
                else:
                    os.environ["HQ_SERVER_DIR"] = previous
        submitted_toml = receipt_dir / "workflow.toml"
        if submitted_toml.is_file():
            runtime.write_text_atomic(toml_path, submitted_toml.read_text(encoding="utf-8"))
        print(f"[hq] Submitted job_id={receipt['job_id']} ({exp_name}), receipt={receipt_dir / 'hq-job.json'}")
        return cmd

    if receipt_dir is not None and tasks is not None and exp_name is not None:
        receipt_dir.mkdir(parents=True, exist_ok=True)
        receipt_toml = receipt_dir / "workflow.toml"
        runtime.write_text_atomic(receipt_toml, toml_path.read_text(encoding="utf-8"))
        json_cmd = ["hq"]
        if hq_dir is not None:
            json_cmd.extend(["--server-dir", str(hq_dir)])
        json_cmd.extend(["--output-mode=json", "job", "submit-file", str(receipt_toml)])
        result = subprocess.run(json_cmd, cwd=str(paths.REPO_ROOT), capture_output=True, text=True, check=True)
        parsed = json.loads(result.stdout) if result.stdout.strip() else {}
        server_path = hq_dir or (Path(os.environ["HQ_SERVER_DIR"]) if os.environ.get("HQ_SERVER_DIR") else None)
        server_uid = ""
        if server_path is not None and (server_path / "hq-current" / "access.json").is_file():
            server_uid = json.loads((server_path / "hq-current" / "access.json").read_text(encoding="utf-8")).get(
                "server_uid", ""
            )
        metadata = [{k: v for k, v in task.items() if k != "env"} for task in tasks]
        receipt = {
            "job_id": parsed.get("id") if isinstance(parsed, dict) else None,
            "server_uid": server_uid,
            "server_dir": str(server_path.resolve()) if server_path is not None else "",
            "tasks": metadata,
        }
        runtime.write_json_atomic(receipt_dir / "hq-job.json", receipt)
        return json_cmd

    subprocess.run(cmd, cwd=str(paths.REPO_ROOT), check=True)
    return cmd


def _hq_json(hq_dir: Path | None, *args: str) -> Any:
    cmd = ["hq"]
    if hq_dir is not None:
        cmd.extend(["--server-dir", str(hq_dir)])
    cmd.extend(["--output-mode=json", *args])
    out = subprocess.check_output(cmd, text=True, timeout=30)
    return json.loads(out) if out.strip() else None


def evaluation_progress(directory: Path) -> str:
    """Read small atomic markers only via ``eval.eval_status`` (never parses full responses)."""
    return str(evaluation.eval_status(directory)["summary"])


def show_evaluation_progress(manifest: Path) -> None:
    """Summarize the outputs of one or more eval-pool target lists."""
    targets = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(targets, list) or not targets:
        raise ValueError("Expected a JSON list of evaluation targets")
    completed = 0
    seen = set()
    for target in targets:
        name, step, suite = target["name"], target["step"], target["suite"]
        directory = paths.eval_dir(name, step, suite, tmp=target.get("tmp", False))
        if directory in seen:
            raise ValueError(f"Repeated evaluation target: {directory}")
        seen.add(directory)
        try:
            status = evaluation_progress(directory)
        except (OSError, ValueError, TypeError) as exc:
            status = f"cannot read progress ({exc})"
        completed += status.startswith("graded ")
        print(f"  {name} u{step} {suite} | {status}")
    print(f"Complete evaluation markers: {completed}/{len(targets)}")


def _priorities(detail: dict[str, Any]) -> str:
    values = {
        task["priority"]
        for submit in detail.get("submits", [])
        for task in submit.get("graph", [submit.get("array", {})])
        if "priority" in task
    }
    return ",".join(map(str, sorted(values))) or "?"


def _warn_journal(hq_dir: Path | None) -> None:
    if hq_dir is None:
        hq_dir = Path(os.environ.get("HQ_SERVER_DIR", "~/.hq-server")).expanduser()
    for journal in (hq_dir.parent / "hq.journal", hq_dir / "hq.journal"):
        try:
            size = journal.stat().st_size
        except FileNotFoundError:
            continue
        except OSError as exc:
            print(f"[status] cannot stat {journal} ({exc})", file=sys.stderr)
            continue
        if size > 200 * 2**20:
            print(f"[warning] {journal} is {size / 2**20:.1f} MiB (>200 MiB)", file=sys.stderr)
        break


def _receipt_tasks(hq_dir: Path, uid: str, detail: dict[str, Any]) -> tuple[Path, list[dict[str, Any]]]:
    """Only replay a launcher graph backed by its server-specific submission receipt."""
    info = detail["info"]
    matches = []
    for tmp in (False, True):
        root = paths.model_dir(info["name"], tmp=tmp) / "logs/hq"
        for path in root.glob("submit_*/hq-job.json"):
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if receipt["job_id"] == info["id"] and receipt["server_uid"] == uid:
                matches.append((path, receipt))
    if len(matches) != 1:
        raise SystemExit("Expected exactly one matching HQ receipt for this server and job")
    path, receipt = matches[0]
    workflow = _load_toml(path.with_name("workflow.toml"))
    tasks = receipt["tasks"]
    submits = detail["submits"]
    graph = submits[0].get("graph", []) if len(submits) == 1 else []
    programs = {item["program"]["stdout"]: item["program"] for item in graph}
    if (
        Path(receipt["server_dir"]).resolve() != hq_dir
        or workflow["name"] != info["name"]
        or len(tasks) != len(workflow["task"])
        or len(tasks) != info["task_count"]
        or len(tasks) != len(programs)
        or len(graph) != len(tasks)
        or {t["id"] for t in tasks} != {t["id"] for t in detail["tasks"]}
    ):
        raise SystemExit("Receipt does not match HQ graph")
    seen = set()
    for task, saved in zip(tasks, workflow["task"], strict=True):
        cmd = task["command"]
        program = programs.pop(task["log"], {})
        if (
            cmd != program.get("args")
            or cmd != saved["command"]
            or saved["cwd"] != str(paths.REPO_ROOT)
            or saved["stdout"] != task["log"]
            or saved["id"] != task["id"]
            or saved.get("deps", []) != task["deps"]
            or not seen.issuperset(task["deps"])
            or saved["request"] != [{"resources": task["resources"]}]
            or saved["env"] != program.get("env")
        ):
            raise SystemExit("Receipt command or task definition does not match HQ")
        seen.add(task["id"])
        task["env"] = dict(saved["env"])
        task["env"].pop("HQ_SERVER_DIR", None)  # Re-injected by submit_graph.
    return path, tasks


def _parse_runtime_action(cmd: Sequence[str]) -> str:
    """Recognize canonical launcher commands (with optional gpu_guard wrap)."""
    unwrapped = list(cmd)
    if unwrapped[1:4] == ["-m", "gpu_guard", "run"] and unwrapped[4:5] == ["--log"] and unwrapped[6:7] == ["--"]:
        unwrapped = unwrapped[7:]
    if unwrapped[1:3] == ["-m", "verl.trainer.evaluation.bootstrap"]:
        return "bootstrap"
    if unwrapped[1:3] != ["-m", RUNTIME_MODULE] or len(unwrapped) < 4:
        raise SystemExit("Refusing unknown launcher command")
    action_idx = 4 if unwrapped[3] == "--no-local-venv" else 3
    if len(unwrapped) <= action_idx or unwrapped[action_idx] not in {
        "train",
        "export",
        "eval",
        "eval-pool",
        "bootstrap",
    }:
        raise SystemExit("Refusing unknown launcher command")
    return unwrapped[action_idx]


def _reprioritize(args: argparse.Namespace) -> int:
    if args.job_id <= 0 or not -(2**31) <= args.priority < 2**31:
        raise SystemExit("Expected a positive job ID and signed 32-bit priority")
    directory = args.hq_dir or os.environ.get("HQ_SERVER_DIR")
    if not directory:
        raise SystemExit("Specify --hq-dir or HQ_SERVER_DIR")
    hq_dir = Path(directory).expanduser().resolve()
    job_id = str(args.job_id)

    access = hq_dir / "hq-current/access.json"
    uid = json.loads(access.read_text(encoding="utf-8"))["server_uid"]

    def inspect_job():
        rows = _hq_json(hq_dir, "job", "info", job_id)
        if json.loads(access.read_text(encoding="utf-8"))["server_uid"] != uid:
            raise SystemExit("HQ server changed during reprioritization")
        if not rows or len(rows) != 1 or rows[0]["info"]["id"] != args.job_id:
            raise SystemExit(f"HQ job {job_id} not found")
        return rows[0]

    detail = inspect_job()
    info = detail["info"]
    states = {t["id"]: t["state"] for t in detail["tasks"]}
    force = args.force_resubmit_only
    allowed = {"waiting", "running", "finished"} if force else {"waiting"}
    if info["is_open"] or not states or len(states) != info["task_count"] or not allowed.issuperset(states.values()):
        raise SystemExit(f"Refusing HQ {job_id} with open, incomplete or unsafe tasks {set(states.values())}")
    path, tasks = _receipt_tasks(hq_dir, uid, detail)
    pending = {}
    for task in tasks:
        if states[task["id"]] != "waiting":
            continue
        cmd = task["command"]
        action_name = _parse_runtime_action(cmd)
        deps = [dep for dep in task["deps"] if states[dep] != "finished"]
        if force and (
            action_name not in {"export", "eval"} or "--no-skip-if-done" in cmd or not set(deps) <= pending.keys()
        ):
            continue  # Never duplicate training or detach a consumer from running work.
        pending[task["id"]] = dict(task, deps=deps, priority=args.priority)
    if not pending:
        raise SystemExit("No independently replayable waiting tasks")
    action = "keep" if force else "cancel"
    print(f"[hq] {action} HQ {job_id}, resubmit tasks {list(pending)} priority={args.priority}, receipt={path}")
    if force:
        print("[warning] Both jobs can run before completion markers exist", file=sys.stderr)
    if args.dry_run:
        return 0

    scheduler = _try_cluster_scheduler()
    if scheduler is None:
        raise SystemExit("Receipt-backed submission requires gpu_guard.scheduler")
    output = path.parent.with_name(f"submit_reprioritize_{uid}_{job_id}")
    if output.exists():
        raise SystemExit(f"Previous attempt found, reconcile {output} before retrying")
    if inspect_job() != detail:
        raise SystemExit("HQ job changed before resubmission")
    output.mkdir(mode=0o700, exist_ok=False)
    if not force:
        _hq_json(hq_dir, "job", "cancel", job_id)
        canceled = inspect_job()["tasks"]
        if {t["id"]: t["state"] for t in canceled} != dict.fromkeys(states, "canceled"):
            raise SystemExit("HQ cancellation unconfirmed, inspect the original job before retrying")
    previous = os.environ.get("HQ_SERVER_DIR")
    try:
        os.environ["HQ_SERVER_DIR"] = str(hq_dir)
        receipt = scheduler.submit_graph(
            list(pending.values()), name=info["name"], cwd=paths.REPO_ROOT, environment={}, output=output
        )
    except Exception as exc:
        state = "kept" if force else "canceled"
        raise SystemExit(f"HQ {job_id} {state}. Submission unconfirmed, reconcile {output} before retrying") from exc
    finally:
        if previous is None:
            os.environ.pop("HQ_SERVER_DIR", None)
        else:
            os.environ["HQ_SERVER_DIR"] = previous
    print(f"[hq] Submitted job_id={receipt['job_id']}, receipt={output / 'hq-job.json'}")
    return 0


def show_status(*, hq_dir: Path | None = None, job_ids: Sequence[str] = ()) -> int:
    jobs = _hq_json(hq_dir, "job", "list", "--all") or []
    if job_ids:
        wanted = set(map(str, job_ids))
        jobs = [j for j in jobs if str(j.get("id")) in wanted]
    else:
        jobs = jobs[-15:]
    _warn_journal(hq_dir)
    ids = [str(j["id"]) for j in jobs if any(j["task_stats"].get(k) for k in ("waiting", "running", "failed"))]
    rows = _hq_json(hq_dir, "job", "info", ",".join(ids)) if ids else []
    details = {row["info"]["id"]: row for row in rows or []}
    print("=== HyperQueue Jobs ===")
    for job in jobs:
        stats = job.get("task_stats", {})
        active = stats.get("waiting") or stats.get("running")
        priority = f" | priority={_priorities(details.get(job['id'], {}))}" if active else ""
        print(f"  HQ {job.get('id'):>4} | {job.get('name', ''):<36}{priority} | {stats}")

    status_mod = _load_gpu_guard_submodule("status")
    if status_mod is not None:
        try:
            g = status_mod.status()
            print("=== GPU Guard Devices ===")
            for dev in sorted(g.get("devices", {}).values(), key=lambda d: d.get("index", 0)):
                print(
                    f"  GPU {dev.get('index')} | phase={dev.get('phase')} | util={dev.get('utilization')}% | "
                    f"mem={dev.get('memory_mib')} MiB | err={dev.get('error')}"
                )
        except Exception as exc:
            print(f"[status] gpu_guard unavailable: {exc}")
    else:
        print("[status] gpu_guard unavailable: module not found")

    for job in jobs:
        stats = job.get("task_stats", {})
        if stats.get("failed", 0) > 0:
            for task in details.get(job["id"], {}).get("tasks", []):
                if task.get("state") == "failed":
                    print(f"--- Failed HQ {job['id']} task {task.get('id')}: {task.get('error')} ---")
    return 0


def _resolve_job_entries(args: argparse.Namespace) -> list[dict[str, Any]]:
    if getattr(args, "jobs_toml", None):
        return list(_load_toml(args.jobs_toml).get("job", []))
    return [{"name": args.name}]


def _run_submit_or_resume(args: argparse.Namespace, *, resume: bool) -> int:
    hq_dir = args.hq_dir or (Path(os.environ["HQ_SERVER_DIR"]) if os.environ.get("HQ_SERVER_DIR") else None)
    jobs = _resolve_job_entries(args)
    if not jobs or not jobs[0].get("name"):
        raise SystemExit("--name or --jobs-toml with [[job]] name is required")

    for job in jobs:
        exp_name = job["name"]
        if "steps" in job:
            steps = _normalize_steps(job["steps"])
        else:
            steps = _parse_steps_arg(args.steps)
        mode = job.get("mode", args.mode)
        suite = job.get("suite", args.suite)
        eval_gpus = int(job.get("eval_gpus", args.eval_gpus))
        priority = int(job.get("priority", args.priority))
        tmp = bool(job.get("tmp", args.tmp))
        cfg_json = Path(job["config_json"]) if job.get("config_json") else args.config_json
        cfg_yaml = Path(job["config_yaml"]) if job.get("config_yaml") else args.config_yaml

        composed_cfg: dict[str, Any] | None = None
        cfg_path = cfg_yaml or cfg_json
        if cfg_path is not None and cfg_path.expanduser().is_file() and not (cfg_yaml and cfg_json):
            try:
                composed_cfg = _compose_job_config(cfg_path.expanduser())
            except ImportError:
                raise
            except Exception:
                composed_cfg = None

        errors = validate_job_spec(
            exp_name=exp_name,
            steps=steps,
            mode=mode,
            eval_gpus=eval_gpus,
            config_json=cfg_json,
            config_yaml=cfg_yaml,
            composed_cfg=composed_cfg,
            tmp=tmp,
            check_paths=True,
        )
        if errors:
            raise SystemExit("Pre-flight validation failed:\n  - " + "\n  - ".join(errors))

        include_train = not resume or bool(getattr(args, "include_train", False))
        if resume and not include_train and mode in {"train_eval", "train_export", "train_only"}:
            train_done = _is_training_complete(
                exp_name, config_yaml=cfg_yaml, config_json=cfg_json, composed_cfg=composed_cfg, tmp=tmp
            )
            if mode == "train_only":
                if train_done:
                    print(f"[hq] Training for {exp_name} is already complete; skipping.")
                    continue
                raise SystemExit(f"Training for {exp_name} is not complete; pass --include-train to re-run training")
            if not train_done and not any(_step_dir(exp_name, s, tmp=tmp).exists() for s in steps):
                raise SystemExit(
                    f"Training for {exp_name} is incomplete and no requested checkpoints ({steps}) exist; "
                    "pass --include-train to resume training first"
                )

        tasks = build_workflow_tasks(
            exp_name=exp_name,
            steps=steps,
            mode=mode,
            suite=suite,
            config_json=cfg_json,
            config_yaml=cfg_yaml,
            composed_cfg=composed_cfg,
            tmp=tmp,
            eval_gpus=eval_gpus,
            priority=priority,
            use_gpu_guard=not args.no_gpu_guard,
            include_train=include_train,
            skip_completed=resume,
        )
        if not tasks:
            print(f"[hq] All requested tasks for {exp_name} ({steps}) are already complete; skipping.")
            continue

        log_dir = paths.model_dir(exp_name, tmp=tmp) / "logs" / "hq"
        toml_text = render_workflow_toml(exp_name, tasks, log_dir=log_dir)
        if args.dry_run:
            print(f"# --- dry-run workflow for {exp_name} (no files written) ---")
            print(toml_text)
            continue

        stamp = _unique_stamp()
        receipt_dir = log_dir / f"submit_{stamp}"
        log_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.out_toml or (paths.model_dir(exp_name, tmp=tmp) / "workflow.toml")
        runtime.write_text_atomic(out_path, toml_text)
        submit_workflow(
            out_path,
            hq_dir=hq_dir,
            dry_run=False,
            tasks=tasks,
            exp_name=exp_name,
            receipt_dir=receipt_dir,
        )
    return 0


def _add_common_submit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--jobs-toml", type=Path, default=None, help="Optional jobs.toml describing [[job]] entries")
    parser.add_argument("--name", default=None, help="Experiment name")
    parser.add_argument("--steps", default=None, help="Comma-separated positive update steps, e.g. 80 or 80,160,240")
    parser.add_argument("--mode", choices=sorted(VALID_MODES), default="train_eval")
    parser.add_argument("--suite", choices=list(evaluation.VALID_SUITES), default="all")
    parser.add_argument("--eval-gpus", type=int, default=8)
    parser.add_argument("--priority", type=int, default=0)
    parser.add_argument("--config-json", type=Path, default=None)
    parser.add_argument("--config-yaml", type=Path, default=None)
    parser.add_argument("--tmp", action="store_true")
    parser.add_argument("--hq-dir", type=Path, default=None)
    parser.add_argument("--out-toml", type=Path, default=None)
    parser.add_argument("--no-gpu-guard", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def _submit_eval_pool(args: argparse.Namespace) -> int:
    if not args.target:
        raise SystemExit("eval-pool requires at least one --target name:step:model:suite")
    if args.workers < 1 or args.cpus < 1:
        raise SystemExit("eval-pool requires positive worker and CPU counts")
    if args.gpus not in VALID_EVAL_GPUS:
        raise SystemExit(f"eval-pool --gpus must be one of {sorted(VALID_EVAL_GPUS)}, got {args.gpus}")
    command = [_hq_python(), "-m", RUNTIME_MODULE, "eval-pool", "--gpus", str(args.gpus)]
    outputs = set()
    for target in args.target:
        if len(target.split(":")) != 4:
            raise SystemExit(f"Invalid --target {target!r}; expected name:step:model:suite")
        name, step, model, suite = target.split(":")
        if not model or suite not in set(evaluation.VALID_SUITES):
            raise SystemExit(f"Missing model or invalid suite in {target!r}")
        output = paths.eval_dir(name, step, suite, tmp=args.tmp).resolve()
        if output in outputs:
            raise SystemExit(f"Duplicate evaluation output: {output}")
        outputs.add(output)
        command.extend(["--target", target])
    if args.tmp:
        command.append("--tmp")
    if args.workers:
        command.extend(["--workers", str(args.workers)])
    log_dir = paths.model_dir(args.name, tmp=args.tmp) / "logs" / "hq"
    env = _worker_environment()
    task = {
        "id": 0,
        "name": "eval_pool",
        "command": _wrap_gpu_guard(
            command, log_path=log_dir / "eval_pool.guard.log", use_gpu_guard=not args.no_gpu_guard
        ),
        "cpus": args.cpus,
        "gpus": args.gpus,
        "deps": [],
        "env": env,
        "log": str(log_dir / "eval_pool.log"),
        "priority": args.priority,
        "resources": {"cpus": args.cpus, "gpus/nvidia": args.gpus},
    }
    text = render_workflow_toml(args.name, [task], log_dir=log_dir)
    if args.dry_run:
        print(text)
        return 0
    stamp = _unique_stamp()
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_toml or (log_dir / f"eval_pool_{stamp}.toml")
    runtime.write_text_atomic(out_path, text)
    submit_workflow(
        out_path, hq_dir=args.hq_dir, tasks=[task], exp_name=args.name, receipt_dir=log_dir / f"submit_{stamp}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv or raw_argv[0] not in {"submit", "resume", "status", "reprioritize", "eval-pool", "-h", "--help"}:
        raw_argv = ["submit", *raw_argv]

    parser = argparse.ArgumentParser(description="MirrorOPD unified HyperQueue orchestrator", allow_abbrev=False)
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_submit = sub.add_parser("submit", help="Validate and submit HQ workflows", allow_abbrev=False)
    _add_common_submit_args(p_submit)

    p_resume = sub.add_parser(
        "resume",
        help="Skip completed checkpoints/evals and submit remaining DAG",
        allow_abbrev=False,
    )
    _add_common_submit_args(p_resume)
    p_resume.add_argument("--include-train", action="store_true", help="Also re-run train before remaining exports")

    p_status = sub.add_parser("status", help="Show HQ queue and gpu_guard device status")
    p_status.add_argument("job_ids", nargs="*")
    p_status.add_argument("--hq-dir", type=Path, default=None)
    p_status.add_argument("--eval-targets", type=Path, help="JSON list of {name,step,suite} evaluation outputs")

    p_change = sub.add_parser("reprioritize", help="Replace a waiting receipt-backed job at a new priority")
    p_change.add_argument("--job-id", type=int, required=True)
    p_change.add_argument("--priority", type=int, required=True)
    p_change.add_argument("--hq-dir", type=Path)
    p_change.add_argument("--dry-run", action="store_true")
    p_change.add_argument(
        "--force-resubmit-only",
        action="store_true",
        help="Keep original job and copy independent waiting export/eval tasks only. Concurrent copies can race.",
    )

    p_pool = sub.add_parser("eval-pool", help="Submit several evaluations as one atomic multi-GPU job")
    p_pool.add_argument("--name", default="eval-pool", help="HQ job and log directory name")
    p_pool.add_argument("--target", action="append", default=[], help="name:step:model:suite")
    p_pool.add_argument("--tmp", action="store_true")
    p_pool.add_argument("--gpus", type=int, default=8)
    p_pool.add_argument("--workers", type=int, default=16)
    p_pool.add_argument("--cpus", type=int, default=64)
    p_pool.add_argument("--priority", type=int, default=0)
    p_pool.add_argument("--hq-dir", type=Path, default=None)
    p_pool.add_argument("--out-toml", type=Path, default=None)
    p_pool.add_argument("--no-gpu-guard", action="store_true")
    p_pool.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(raw_argv)
    if args.subcmd == "reprioritize":
        try:
            return _reprioritize(args)
        except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
            raise SystemExit(
                f"Cannot verify HQ job {args.job_id}, check job and receipt before retrying ({exc})"
            ) from exc
    if args.subcmd == "status":
        hq_dir = args.hq_dir or (Path(os.environ["HQ_SERVER_DIR"]) if os.environ.get("HQ_SERVER_DIR") else None)
        result = show_status(hq_dir=hq_dir, job_ids=args.job_ids)
        if args.eval_targets:
            show_evaluation_progress(args.eval_targets)
        return result
    if args.subcmd == "eval-pool":
        return _submit_eval_pool(args)
    return _run_submit_or_resume(args, resume=(args.subcmd == "resume"))


if __name__ == "__main__":
    raise SystemExit(main())
