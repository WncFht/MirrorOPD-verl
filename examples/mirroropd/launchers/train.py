# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical training launcher unifying YAML/JSON configs, policy gates, receipts, and checkpoints."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from examples.mirroropd import paths
from examples.mirroropd.assets import registry
from examples.mirroropd.launchers import checkpoints, policy, runtime

DEFAULT_SMOKE_STUDENT_ALIAS = "Qwen3-1.7B"
META_FIELDS = ("name", "git_commit", "swanlab_url", "parent", "created_at", "model_path")

# Canonical delegations so callers importing from train.py share the single Wave-1 implementations.
clean_ray_env = runtime.clean_ray_env
resolve_checkpoint = checkpoints.resolve_checkpoint
publish_checkpoints = checkpoints.publish_checkpoints
fork_checkpoint = checkpoints.fork_checkpoint
export_hf = checkpoints.export_hf


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(paths.REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _dump_yaml(data: Mapping[str, Any]) -> str:
    try:
        import yaml

        return yaml.safe_dump(dict(data), sort_keys=False, allow_unicode=True)
    except ImportError:
        return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _write_text_atomic(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:12]}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def _resolve_optional_model_alias(value: str | os.PathLike[str]) -> str:
    raw = str(value)
    candidate = Path(raw).expanduser()
    if candidate.exists() or candidate.is_absolute() or raw.startswith((".", "~")):
        return raw
    try:
        registry.model_entry(raw)
    except ValueError:
        return raw
    return str(registry.available_model(raw))


def build_tmp_smoke_config(
    profile: str,
    *,
    name: str,
    student_model: str | os.PathLike[str] | None = None,
    teacher_model: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Build a policy-validated ``--tmp`` smoke config for ``sampled|full_rkl|full_fkl|mirror``."""
    student = (
        str(registry.available_model(DEFAULT_SMOKE_STUDENT_ALIAS))
        if student_model is None
        else _resolve_optional_model_alias(student_model)
    )
    teacher = None if teacher_model is None else _resolve_optional_model_alias(teacher_model)
    return policy.smoke_profile_config(profile, name=name, student_model=student, teacher_model=teacher)


def _infer_final_update(config: Mapping[str, Any]) -> int | None:
    trainer = config.get("trainer")
    if not isinstance(trainer, Mapping):
        return None
    budget = trainer.get("update_budget")
    if isinstance(budget, Mapping) and type(budget.get("total")) is int:
        return int(budget["total"])
    total_steps = trainer.get("total_training_steps")
    if type(total_steps) is int:
        return int(total_steps)
    return None


def is_train_complete(
    exp_dir: str | os.PathLike[str],
    *,
    exp_name: str,
    config: Mapping[str, Any],
    final_update: int | None = None,
) -> bool:
    """Verify ``TRAIN_COMPLETE`` exists and matches ``(exp_name, config_sha256, budget)``."""
    resolved_final = _infer_final_update(config) if final_update is None else final_update
    expected_binding = checkpoints.train_complete_binding(exp_name, config, resolved_final)
    return checkpoints.is_train_complete(exp_dir, expected_binding=expected_binding)


def _known_shared_pythons(run_env: Mapping[str, str]) -> set[Path]:
    candidates = [
        runtime.default_venv_src(run_env) / "bin" / "python",
        paths.REPO_ROOT / ".venv-vllm028" / "bin" / "python",
    ]
    known: set[Path] = set()
    for path in candidates:
        known.add(path.expanduser().absolute())
        try:
            known.add(path.expanduser().resolve())
        except OSError:
            pass
    return known


def _maybe_rewrite_ray_py_executable(config: dict[str, Any], run_env: Mapping[str, str]) -> bool:
    """Overwrite ``ray_kwargs.ray_init.runtime_env.py_executable`` only after real local-venv re-exec.

    Custom worker interpreters are preserved untouched; only known shared default venv paths are
    rewritten, and only when ``MIRROROPD_LOCAL_VENV_REEXEC=1`` confirms re-exec occurred.
    """
    if run_env.get("MIRROROPD_LOCAL_VENV_REEXEC") != "1":
        return False
    local_python = (runtime.default_venv_dst(run_env) / "bin" / "python").expanduser().absolute()
    current_python = Path(sys.executable).expanduser().absolute()
    if current_python != local_python:
        return False

    ray_kwargs = config.get("ray_kwargs")
    if not isinstance(ray_kwargs, dict):
        return False
    ray_init = ray_kwargs.get("ray_init")
    if not isinstance(ray_init, dict):
        return False
    runtime_env = ray_init.get("runtime_env")
    if not isinstance(runtime_env, dict):
        return False
    configured = runtime_env.get("py_executable")
    if not isinstance(configured, str) or not configured.strip():
        return False

    configured_path = Path(configured).expanduser()
    configured_variants = {configured_path.absolute()}
    try:
        configured_variants.add(configured_path.resolve())
    except OSError:
        pass

    if configured_variants & _known_shared_pythons(run_env):
        runtime_env["py_executable"] = str(current_python)
        return True
    return False


def _inject_ray_receipt(config: dict[str, Any], receipt_path: Path | None) -> None:
    """Inject or clear ``MIRROROPD_RUN_RECEIPT`` inside Ray ``runtime_env.env_vars``."""
    ray_kwargs = config.get("ray_kwargs")
    if receipt_path is None:
        if isinstance(ray_kwargs, dict):
            ray_init = ray_kwargs.get("ray_init")
            if isinstance(ray_init, dict):
                runtime_env = ray_init.get("runtime_env")
                if isinstance(runtime_env, dict):
                    env_vars = runtime_env.get("env_vars")
                    if isinstance(env_vars, dict):
                        env_vars.pop("MIRROROPD_RUN_RECEIPT", None)
        return

    if not isinstance(ray_kwargs, dict):
        ray_kwargs = {}
        config["ray_kwargs"] = ray_kwargs
    ray_init = ray_kwargs.get("ray_init")
    if not isinstance(ray_init, dict):
        ray_init = {}
        ray_kwargs["ray_init"] = ray_init
    runtime_env = ray_init.get("runtime_env")
    if not isinstance(runtime_env, dict):
        runtime_env = {}
        ray_init["runtime_env"] = runtime_env
    env_vars = runtime_env.get("env_vars")
    if not isinstance(env_vars, dict):
        env_vars = {}
        runtime_env["env_vars"] = env_vars
    env_vars["MIRROROPD_RUN_RECEIPT"] = str(receipt_path)


def _verify_swanlab_receipt(receipt_path: Path) -> dict[str, Any]:
    """Verify the per-attempt SwanLab cloud upload receipt written by ``verl/utils/tracking.py``."""
    if not receipt_path.is_file():
        raise RuntimeError(f"SwanLab online upload receipt missing for this attempt: {receipt_path}")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"SwanLab online upload receipt unreadable: {receipt_path}") from exc
    if not isinstance(receipt, dict):
        raise RuntimeError(f"SwanLab online upload receipt must be a JSON object: {receipt_path}")

    url = receipt.get("url")
    parsed = urlparse(url) if isinstance(url, str) else None
    if (
        receipt.get("mode") != "cloud"
        or receipt.get("uploaded") is not True
        or parsed is None
        or parsed.scheme != "https"
        or not parsed.netloc
    ):
        raise RuntimeError(f"SwanLab online upload receipt incomplete or non-cloud: {receipt_path}")
    if "rows" in receipt and (type(receipt["rows"]) is not int or receipt["rows"] <= 0):
        raise RuntimeError(f"SwanLab online upload receipt reported zero uploaded rows: {receipt_path}")
    return receipt


def _hydra_override_value(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _select_config_source(
    *,
    exp_name: str,
    config: str | os.PathLike[str] | Mapping[str, Any] | None,
    config_json: str | os.PathLike[str] | None,
    config_yaml: str | os.PathLike[str] | None,
    smoke_profile: str | None,
    tmp: bool,
    model_path: str | None,
    teacher_model_path: str | None,
) -> tuple[str | os.PathLike[str] | Mapping[str, Any], Path | None]:
    if config_json is not None and config_yaml is not None:
        raise ValueError("--config-json and --config-yaml are mutually exclusive")

    provided = sum(item is not None for item in (config, config_json, config_yaml, smoke_profile))
    if provided > 1:
        raise ValueError("Provide exactly one of config, --config-json, --config-yaml, or --smoke-profile")
    if provided == 0:
        raise ValueError("Training requires one of config, --config-json, --config-yaml, or --tmp --smoke-profile")

    if smoke_profile is not None:
        if not tmp:
            raise ValueError("--smoke-profile requires --tmp")
        smoke_cfg = build_tmp_smoke_config(
            smoke_profile,
            name=exp_name,
            student_model=model_path,
            teacher_model=teacher_model_path,
        )
        return smoke_cfg, None

    if config_yaml is not None:
        yaml_path = Path(config_yaml).expanduser().resolve()
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Training config YAML not found: {yaml_path}")
        return yaml_path, yaml_path

    if config_json is not None:
        json_path = Path(config_json).expanduser().resolve()
        if not json_path.is_file():
            raise FileNotFoundError(f"Training config JSON not found: {json_path}")
        return json_path, json_path

    assert config is not None
    if isinstance(config, str | os.PathLike):
        src_path = Path(config).expanduser().resolve()
        return src_path, src_path
    return config, None


def run_train(
    exp_name: str,
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    *,
    config_json: str | os.PathLike[str] | None = None,
    config_yaml: str | os.PathLike[str] | None = None,
    smoke_profile: str | None = None,
    tmp: bool = False,
    parent: str | None = None,
    model_path: str | None = None,
    teacher_model_path: str | None = None,
    swanlab_url: str | None = None,
    local_guard: bool = False,
    allow_inner_readout: bool = False,
    overrides: Sequence[str] = (),
    skip_if_done: bool = True,
    dry_run: bool = False,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Compose effective config, enforce run policy, launch training, verify checkpoints, and seal completion."""
    run_env = dict(os.environ if env is None else env)
    runtime.clean_ray_env(run_env, local_guard=local_guard)

    source, plugin_target = _select_config_source(
        exp_name=exp_name,
        config=config,
        config_json=config_json,
        config_yaml=config_yaml,
        smoke_profile=smoke_profile,
        tmp=tmp,
        model_path=model_path,
        teacher_model_path=teacher_model_path,
    )
    runtime.apply_runtime_env(plugin_target, env=run_env)

    mode = "tmp" if tmp else "formal"
    if tmp:
        run_env.pop("SWANLAB_API_KEY", None)
        run_env.pop("MIRROROPD_RUN_RECEIPT", None)
        run_env["SWANLAB_MODE"] = "disabled"
    else:
        run_env.setdefault("SWANLAB_MODE", "cloud")

    exp_dir = paths.model_dir(exp_name, tmp=tmp).resolve()
    compose_overrides: list[str] = []
    if model_path is not None and smoke_profile is None:
        resolved_model_arg = _resolve_optional_model_alias(model_path)
        compose_overrides.append(f"++actor_rollout_ref.model.path={_hydra_override_value(resolved_model_arg)}")
    if teacher_model_path is not None and smoke_profile is None:
        resolved_teacher_arg = _resolve_optional_model_alias(teacher_model_path)
        compose_overrides.append(
            f"++distillation.teacher_models.teacher_model.model_path={_hydra_override_value(resolved_teacher_arg)}"
        )
    compose_overrides.extend(str(item) for item in overrides)

    # Compose directly from YAML parent directory (preserving defaults/searchpath/interpolations) or JSON/mapping.
    effective_cfg = policy.compose_training_config(source, overrides=compose_overrides, env=run_env)

    trainer = effective_cfg.get("trainer")
    if trainer is None:
        trainer = {}
        effective_cfg["trainer"] = trainer
    if not isinstance(trainer, dict):
        raise ValueError("config.trainer must be a mapping")

    if "default_local_dir" not in trainer:
        trainer["default_local_dir"] = str(exp_dir / "ckpts")
    if tmp and "rollout_data_dir" not in trainer:
        trainer["rollout_data_dir"] = str(exp_dir / "rollouts")

    if trainer.get("resume_mode") == "resume_path" and trainer.get("resume_from_path"):
        trainer["resume_from_path"] = str(checkpoints.resolve_checkpoint(trainer["resume_from_path"]))

    # Always enforce run policy on the FINAL composed effective configuration.
    policy.validate_run_policy(
        effective_cfg,
        mode=mode,
        env=run_env,
        allow_inner_readout=allow_inner_readout,
    )

    for key in ("default_local_dir", "rollout_data_dir", "validation_data_dir"):
        val = trainer.get(key)
        if val and not Path(val).expanduser().resolve().is_relative_to(exp_dir):
            raise ValueError(f"trainer.{key}={val!r} must be inside {exp_dir}")

    hydra_cfg = effective_cfg.get("hydra")
    if isinstance(hydra_cfg, Mapping) and isinstance(hydra_cfg.get("run"), Mapping) and hydra_cfg["run"].get("dir"):
        hydra_run_dir = Path(str(hydra_cfg["run"]["dir"])).expanduser().resolve()
        if not hydra_run_dir.is_relative_to(exp_dir):
            raise ValueError(f"hydra.run.dir={str(hydra_run_dir)!r} must be inside {exp_dir}")

    # Deterministic completion binding uses the composed immutable input config ONLY
    # (before per-attempt MIRROROPD_RUN_RECEIPT or node-local py_executable overrides).
    expected_final_update = _infer_final_update(effective_cfg)
    expected_binding = checkpoints.train_complete_binding(exp_name, effective_cfg, expected_final_update)

    if skip_if_done and not dry_run and checkpoints.is_train_complete(exp_dir, expected_binding=expected_binding):
        ckpts_dir = Path(str(trainer["default_local_dir"])).expanduser().resolve()
        checkpoints.verify_train_complete_artifacts(exp_dir, trainer, ckpts_dir)
        print(f"[train] skip train (binding and checkpoints verified): {exp_dir / checkpoints.TRAIN_COMPLETE_FILENAME}")
        return exp_dir

    # Dry-run validates composition, policy, containment, and binding with ZERO disk side effects.
    if dry_run:
        return exp_dir

    # Load SwanLab secret only after policy checks pass and never serialize it into launch configs.
    if not tmp:
        run_env["SWANLAB_API_KEY"] = paths.load_swanlab_key(run_env)

    # Probe vLLM plugins from resolved student model path if not already discovered from config.
    actor_model = ((effective_cfg.get("actor_rollout_ref") or {}).get("model") or {}).get("path", "")
    if actor_model and not run_env.get("VLLM_PLUGINS"):
        detected = runtime.detect_vllm_plugins(str(actor_model))
        if detected:
            run_env["VLLM_PLUGINS"] = detected

    launch_cfg = copy.deepcopy(effective_cfg)
    _maybe_rewrite_ray_py_executable(launch_cfg, run_env)
    if "hydra" not in launch_cfg:
        launch_cfg["hydra"] = {"run": {"dir": str(exp_dir / "logs")}}

    attempt_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:12]}"
    attempt_dir = exp_dir / "attempts" / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=False)

    receipt_path: Path | None = None
    if not tmp:
        receipt_path = attempt_dir / "swanlab_receipt.json"
        if receipt_path.exists():
            raise RuntimeError(f"Attempt receipt path already exists: {receipt_path}")
        run_env["MIRROROPD_RUN_RECEIPT"] = str(receipt_path)
        _inject_ray_receipt(launch_cfg, receipt_path)
    else:
        _inject_ray_receipt(launch_cfg, None)

    for sub in ("logs", "rollouts", "ckpts"):
        (exp_dir / sub).mkdir(parents=True, exist_ok=True)
    ckpts_dir = Path(str(trainer["default_local_dir"])).expanduser().resolve()
    ckpts_dir.mkdir(parents=True, exist_ok=True)

    # Serialize per-attempt launch config in its own directory; NEVER overwrite immutable exp_dir/config.yaml.
    launch_config_path = attempt_dir / "launch_config.yaml"
    _write_text_atomic(launch_config_path, _dump_yaml(launch_cfg))

    meta: dict[str, Any] = {
        "name": exp_name,
        "git_commit": _git_commit(),
        "swanlab_url": swanlab_url or "",
        "parent": parent,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path or actor_model),
        "attempt_id": attempt_id,
        "launch_config": str(launch_config_path),
        "config_sha256": expected_binding["config_sha256"],
    }
    _write_text_atomic(exp_dir / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    cmd = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        "--config-path",
        str(attempt_dir),
        "--config-name",
        "launch_config",
    ]
    subprocess.run(cmd, cwd=str(paths.REPO_ROOT), env=run_env, check=True)

    verified_url = swanlab_url or ""
    if not tmp:
        assert receipt_path is not None
        receipt = _verify_swanlab_receipt(receipt_path)
        verified_url = str(receipt["url"])
        meta["swanlab_url"] = verified_url
        _write_text_atomic(
            exp_dir / "swanlab_receipt.json",
            json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
        )

    verification = checkpoints.verify_scheduled_checkpoints(trainer, ckpts_dir)
    checkpoints.publish_checkpoints(ckpts_dir)

    meta["verified_checkpoints"] = {
        "mode": verification["mode"],
        "expected": verification["expected"],
        "terminal_update": verification["terminal_update"],
    }
    _write_text_atomic(exp_dir / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    checkpoints.write_train_complete(exp_dir, binding=expected_binding, swanlab_url=verified_url)
    return exp_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MirrorOPD canonical training/fork/export CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("run", help="Run training under paths.model_dir")
    p_train.add_argument("--name", required=True, help="Experiment name")
    config_group = p_train.add_mutually_exclusive_group()
    config_group.add_argument("--config-json", type=Path, default=None, help="JSON training config file")
    config_group.add_argument("--config-yaml", type=Path, default=None, help="YAML/Hydra training config file")
    config_group.add_argument(
        "--smoke-profile",
        choices=sorted(policy.SMOKE_PROFILES),
        default=None,
        help="Built-in --tmp smoke profile (sampled, full_rkl, full_fkl, mirror)",
    )
    p_train.add_argument("--tmp", action="store_true", help="Write under tmp_root with console-only logging")
    p_train.add_argument("--parent", default=None, help="Parent experiment/checkpoint name")
    p_train.add_argument("--model-path", default=None, help="Base student model path or registry alias")
    p_train.add_argument("--teacher-model-path", default=None, help="Optional teacher model path or registry alias")
    p_train.add_argument("--local-guard", action="store_true", help="Preserve local Ray guard env vars")
    p_train.add_argument("--allow-inner-readout", action="store_true", help="Explicitly allow inner heldout readout")
    p_train.add_argument("--skip-if-done", action=argparse.BooleanOptionalAction, default=True)
    p_train.add_argument("--dry-run", action="store_true", help="Validate without writing files or launching")
    p_train.add_argument("overrides", nargs="*", help="Extra Hydra overrides")

    p_fork = sub.add_parser("fork", help="Fork FSDP checkpoint via hardlinks")
    p_fork.add_argument("--src", type=Path, required=True)
    p_fork.add_argument("--dst", type=Path, required=True)
    p_fork.add_argument("--expected-update", type=int, default=None)
    p_fork.add_argument("--target-total-steps", type=int, default=None)

    p_export = sub.add_parser("export", help="Idempotently export FSDP checkpoint to canonical HF")
    p_export.add_argument("--src", type=Path, required=True)
    p_export.add_argument("--dst", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "run":
        if args.smoke_profile is not None and not args.tmp:
            parser.error("--smoke-profile requires --tmp")
        if args.config_json is None and args.config_yaml is None and args.smoke_profile is None:
            parser.error("run requires --config-yaml, --config-json, or --tmp --smoke-profile")
        run_train(
            args.name,
            config_json=args.config_json,
            config_yaml=args.config_yaml,
            smoke_profile=args.smoke_profile,
            tmp=args.tmp,
            parent=args.parent,
            model_path=args.model_path,
            teacher_model_path=args.teacher_model_path,
            local_guard=args.local_guard,
            allow_inner_readout=args.allow_inner_readout,
            overrides=args.overrides,
            skip_if_done=args.skip_if_done,
            dry_run=args.dry_run,
        )
        return 0
    if args.command == "fork":
        checkpoints.fork_checkpoint(
            args.src,
            args.dst,
            expected_update=args.expected_update,
            target_total_steps=args.target_total_steps,
        )
        return 0
    if args.command == "export":
        checkpoints.export_hf(args.src, args.dst)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
