# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical training launcher, checkpoint forking, and HF export."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.launchers.config_builder import validate_run_policy

RAY_AMBIENT_VARS = ("RAY_ADDRESS", "RAY_NAMESPACE", "RAY_JOB_ID")
META_FIELDS = ("name", "git_commit", "swanlab_url", "parent", "created_at", "model_path")


def clean_ray_env(env: dict[str, str], *, local_guard: bool = False) -> dict[str, str]:
    """Strip ambient Ray cluster variables unless explicit local-guard mode is active."""
    if not local_guard:
        for key in RAY_AMBIENT_VARS:
            env.pop(key, None)
    return env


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


def _has_hf_weights(hf_dir: Path) -> bool:
    from verl.experimental.rollout_policy.identity import checkpoint_files

    try:
        files = checkpoint_files(hf_dir)
        return all(p.stat().st_size > 0 for p in files) and any(p.suffix in {".safetensors", ".bin"} for p in files)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def resolve_checkpoint(path: str | Path) -> Path:
    """Resolve update aliases through saved optimizer progress, never reuse arithmetic."""
    requested = Path(path).expanduser().absolute()
    if not re.fullmatch(r"u[0-9]+", requested.name):
        if requested.is_dir():
            return requested.resolve()
        raise FileNotFoundError(requested)
    update = int(requested.name[1:])
    if requested.is_dir() and (requested.is_symlink() or (requested / "actor").is_dir()):
        if _checkpoint_update(requested) != update:
            raise ValueError(f"Update alias points at a different checkpoint: {requested}")
        return requested.resolve()
    # Some historical exports create uN/hf next to the native global_step_M.
    # That directory contains inference weights, not a resumable checkpoint.
    matches = []
    for candidate in requested.parent.glob("global_step_*"):
        try:
            if _checkpoint_update(candidate) == update:
                matches.append(candidate)
        except FileNotFoundError:
            continue
    if len(matches) != 1:
        raise ValueError(f"Expected one saved checkpoint for u{update}, found {len(matches)}")
    return matches[0].resolve()


def _checkpoint_update(src: Path) -> int:
    """Read actual optimizer progress from checkpoint identity metadata."""
    identities = []
    for filename, key in (("trainer_state.json", "actor_optimizer_step"), ("snapshot.json", "applied_update")):
        path = src / filename
        if path.is_file():
            value = json.loads(path.read_text()).get(key)
            if type(value) is not int or value < 0:
                raise ValueError(f"Missing or invalid {key} in {filename}")
            identities.append(value)
    if not identities:
        raise FileNotFoundError(src)
    if len(set(identities)) != 1:
        raise ValueError(f"Checkpoint identity metadata disagrees: {src}")
    return identities[0]


def publish_checkpoints(directory: Path) -> None:
    for checkpoint in directory.glob("global_step_*"):
        if not (checkpoint / "trainer_state.json").is_file() and not (checkpoint / "snapshot.json").is_file():
            continue
        update = _checkpoint_update(checkpoint)
        _validate_checkpoint(checkpoint)
        alias = directory / f"u{update}"
        if alias.is_symlink() and alias.resolve() == checkpoint.resolve():
            continue
        if alias.is_dir() and not alias.is_symlink() and (alias / "hf" / "export_source.json").is_file():
            receipt = json.loads((alias / "hf" / "export_source.json").read_text())
            if receipt.get("source") == str(checkpoint.resolve()) and resolve_checkpoint(alias) == checkpoint.resolve():
                continue
        if alias.exists() or alias.is_symlink():
            raise FileExistsError(alias)
        alias.symlink_to(checkpoint.name, target_is_directory=True)


def _source_manifest(directory: Path) -> dict:
    return {
        str(p.relative_to(directory)): [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(directory.rglob("*.pt"))
    }


def export_hf(fsdp_ckpt_dir: str | Path, out_hf_dir: str | Path) -> Path:
    """Publish a complete export atomically, bound to the checkpoint shard inventory."""
    src = resolve_checkpoint(fsdp_ckpt_dir)
    local_dir = src / "actor" if (src / "actor").is_dir() else src
    manifest = dict(source=str(src), files=_source_manifest(local_dir))
    if not manifest["files"] or any(size <= 0 for size, _ in manifest["files"].values()):
        raise ValueError(f"Missing or empty checkpoint shards: {src}")
    dst = Path(out_hf_dir).expanduser().absolute()
    receipt = dst / "export_source.json"
    if dst.exists():
        if _has_hf_weights(dst) and receipt.is_file() and json.loads(receipt.read_text()) == manifest:
            return dst
        raise ValueError(f"Incomplete or unbound existing HF export: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dst.name}.", dir=dst.parent))
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "verl.model_merger",
                "merge",
                "--backend",
                "fsdp",
                "--local_dir",
                str(local_dir),
                "--target_dir",
                str(staging),
            ],
            cwd=str(paths.REPO_ROOT),
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            check=True,
        )
        if not _has_hf_weights(staging) or _source_manifest(local_dir) != manifest["files"]:
            raise ValueError("HF export is incomplete or source shards changed")
        (staging / "export_source.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(dst)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return dst


def _validate_checkpoint(src: Path) -> dict:
    update = _checkpoint_update(src)
    state_file = src / "trainer_state.json"
    if not state_file.is_file():
        _validate_model_only_checkpoint(src, update)
        return {"actor_optimizer_step": update}
    state = json.loads(state_file.read_text())
    from verl.trainer.ppo.v1.progress import load_optimizer_progress

    if type(state.get("global_step")) is not int:
        raise ValueError("Missing global_step in trainer state")
    load_optimizer_progress(src, state["global_step"])
    if (
        re.fullmatch(r"global_step_[0-9]+", src.name)
        and int(src.name.removeprefix("global_step_")) != state["global_step"]
    ):
        raise ValueError("Checkpoint name and saved outer progress disagree")
    if not (src / "data.pt").is_file() or not (src / "data.pt").stat().st_size:
        raise ValueError("Missing or empty dataloader state data.pt")
    for role in ("actor", "critic"):
        folder = src / role
        if role == "critic" and not folder.exists():
            continue
        models = list(folder.glob("model_world_size_*_rank_*.pt"))
        worlds = {int(p.name.split("_")[3]) for p in models}
        if len(worlds) != 1:
            raise ValueError(f"Missing or ambiguous {role} model shards")
        world = worlds.pop()
        for kind in ("model", "optim", "extra_state"):
            expected = {folder / f"{kind}_world_size_{world}_rank_{r}.pt" for r in range(world)}
            if (
                world < 1
                or set(folder.glob(f"{kind}_world_size_*_rank_*.pt")) != expected
                or any(not p.is_file() or not p.stat().st_size for p in expected)
            ):
                raise ValueError(f"Incomplete or empty {role} {kind} shards")
    return state


def _validate_model_only_checkpoint(src: Path, update: int) -> None:
    """Validate model-only snapshot identity and complete actor model shards."""
    snapshot = json.loads((src / "snapshot.json").read_text())
    if snapshot.get("kind") != "model_only" or snapshot.get("applied_update") != update:
        raise ValueError(f"Invalid model-only checkpoint: {src}")
    if re.fullmatch(r"global_step_[0-9]+", src.name):
        outer = int(src.name.removeprefix("global_step_"))
        # Earlier retained snapshots recorded only the optimizer update. Their
        # directory suffix counts outer steps, which can differ under reuse.
        if "global_step" in snapshot and (type(snapshot["global_step"]) is not int or snapshot["global_step"] != outer):
            raise ValueError("Checkpoint name and saved outer step disagree")
    folder = src / "actor"
    models = list(folder.glob("model_world_size_*_rank_*.pt"))
    coordinates = [re.fullmatch(r"model_world_size_(\d+)_rank_(\d+)\.pt", path.name) for path in models]
    worlds = {int(match[1]) for match in coordinates if match}
    if (
        len(worlds) != 1
        or {int(match[2]) for match in coordinates if match} != set(range(next(iter(worlds), 0)))
        or any(path.stat().st_size == 0 for path in models)
    ):
        raise ValueError(f"Incomplete or ambiguous actor model shards: {src}")


def fork_checkpoint(
    src_ckpt: str | Path,
    dst_ckpt: str | Path,
    *,
    expected_update: int | None = None,
    target_total_steps: int | None = None,
) -> Path:
    """Hardlink all FSDP rank shards and optimizer/extra states, updating reuse_control.json."""
    src = resolve_checkpoint(src_ckpt)
    state = _validate_checkpoint(src)
    completed = state["actor_optimizer_step"]
    if expected_update is not None and completed != expected_update:
        raise ValueError(f"Expected actor_optimizer_step={expected_update}, found {completed}")
    if target_total_steps is not None and target_total_steps <= completed:
        raise ValueError("Target budget must exceed completed optimizer progress")
    src_reuse = src / "reuse_control.json"
    reuse_data = json.loads(src_reuse.read_text()) if src_reuse.is_file() else None
    if target_total_steps is not None or reuse_data is not None:
        if (
            not reuse_data
            or reuse_data.get("version") != 1
            or reuse_data.get("completed") != completed
            or not isinstance(reuse_data.get("controller"), dict)
        ):
            raise ValueError("Missing or invalid reuse controller state")
        from verl.trainer.ppo.v1.reuse import ReuseController, ReuseOptions, UpdateBudget

        UpdateBudget(**reuse_data["budget"])
        controller_state = reuse_data["controller"]
        controller = ReuseController(controller_state["initial"], ReuseOptions(**controller_state["options"]))
        controller.load_state_dict(controller_state)
        if target_total_steps is not None:
            reuse_data["budget"]["total"] = int(target_total_steps)
    dst = Path(dst_ckpt).expanduser().absolute()
    alias = None
    if re.fullmatch(r"u[0-9]+", dst.name):
        if int(dst.name[1:]) != completed or not re.fullmatch(r"global_step_[0-9]+", src.name):
            raise ValueError("Update alias must match checkpoint progress and native outer name")
        alias, dst = dst, dst.with_name(src.name)
    if dst.exists() or (alias is not None and (alias.exists() or alias.is_symlink())):
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dst.name}.", dir=dst.parent))
    try:
        for src_file in sorted(src.rglob("*")):
            if not src_file.is_file() or src_file == src_reuse:
                continue
            target = staging / src_file.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(src_file, target)
        if reuse_data is not None:
            (staging / "reuse_control.json").write_text(json.dumps(reuse_data, indent=2, allow_nan=False) + "\n")
        _validate_checkpoint(staging)
        staging.rename(dst)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    if alias is not None:
        alias.symlink_to(dst.name, target_is_directory=True)
    return dst


def run_train(
    exp_name: str,
    config: Mapping[str, Any],
    *,
    tmp: bool = False,
    parent: str | None = None,
    model_path: str | None = None,
    swanlab_url: str | None = None,
    local_guard: bool = False,
    overrides: Sequence[str] = (),
    dry_run: bool = False,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Prepare run directory, enforce policy, inject runtime secrets, and launch training."""
    run_env = dict(os.environ if env is None else env)
    clean_ray_env(run_env, local_guard=local_guard)

    mode = "tmp" if tmp else "formal"
    if tmp:
        run_env.pop("SWANLAB_API_KEY", None)
    else:
        run_env["SWANLAB_MODE"] = "cloud"
        run_env["SWANLAB_API_KEY"] = paths.load_swanlab_key(run_env)

    from unittest.mock import patch

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    exp_dir = paths.model_dir(exp_name, tmp=tmp).resolve()
    base = OmegaConf.create(config)
    if model_path is not None:
        OmegaConf.update(base, "actor_rollout_ref.model.path", model_path, force_add=True)
    for key, value in {
        "trainer.default_local_dir": str(exp_dir / "ckpts"),
        "trainer.rollout_data_dir": str(exp_dir / "rollouts"),
    }.items():
        OmegaConf.update(base, key, value, force_add=True)
    with tempfile.TemporaryDirectory() as temporary:
        OmegaConf.save(base, Path(temporary) / "config.yaml")
        with (
            patch.dict(os.environ, run_env, clear=True),
            initialize_config_dir(config_dir=temporary, version_base=None),
        ):
            composed = compose(config_name="config", overrides=list(overrides))
            config = OmegaConf.to_container(composed, resolve=True)
    config["hydra"] = {"run": {"dir": str(exp_dir / "logs")}}
    trainer = config["trainer"]
    if trainer.get("resume_mode") == "resume_path":
        trainer["resume_from_path"] = str(resolve_checkpoint(trainer["resume_from_path"]))
    validate_run_policy(config, mode=mode, env=run_env)
    for key in ("default_local_dir", "rollout_data_dir", "validation_data_dir"):
        if trainer.get(key) and not Path(trainer[key]).resolve().is_relative_to(exp_dir):
            raise ValueError(f"trainer.{key} must be inside {exp_dir}")
    for sub in ("logs", "rollouts", "ckpts"):
        (exp_dir / sub).mkdir(parents=True, exist_ok=True)

    config_path = exp_dir / "config.yaml"
    config_path.write_text(_dump_yaml(config), encoding="utf-8")

    meta = {
        "name": exp_name,
        "git_commit": _git_commit(),
        "swanlab_url": swanlab_url or "",
        "parent": parent,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path or (config.get("actor_rollout_ref") or {}).get("model", {}).get("path", "")),
    }
    (exp_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not dry_run:
        cmd = [
            sys.executable,
            "-m",
            "verl.trainer.main_ppo",
            "--config-path",
            str(exp_dir),
            "--config-name",
            "config",
        ]
        run_env["MIRROROPD_RUN_RECEIPT"] = str(exp_dir / "swanlab_receipt.json")
        subprocess.run(cmd, cwd=str(paths.REPO_ROOT), env=run_env, check=True)
        publish_checkpoints(exp_dir / "ckpts")
        if not tmp:
            receipt = json.loads((exp_dir / "swanlab_receipt.json").read_text())
            if not receipt.get("url") or receipt.get("mode") != "cloud" or not receipt.get("uploaded"):
                raise RuntimeError("SwanLab online upload receipt missing or incomplete")
            meta["swanlab_url"] = receipt["url"]
            (exp_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return exp_dir


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MirrorOPD canonical training/fork/export CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("run", help="Run training under paths.model_dir")
    p_train.add_argument("--name", required=True, help="Experiment name")
    p_train.add_argument("--config-json", type=Path, help="Optional JSON config file")
    p_train.add_argument("--tmp", action="store_true", help="Write under tmp_root with console-only logging")
    p_train.add_argument("--parent", default=None, help="Parent experiment/checkpoint name")
    p_train.add_argument("--model-path", default=None, help="Base student model path")
    p_train.add_argument("--local-guard", action="store_true", help="Preserve local Ray guard env vars")
    p_train.add_argument("--dry-run", action="store_true", help="Write artifacts without launching training")
    p_train.add_argument("overrides", nargs="*", help="Extra Hydra overrides")

    p_fork = sub.add_parser("fork", help="Fork FSDP checkpoint via hardlinks")
    p_fork.add_argument("--src", type=Path, required=True)
    p_fork.add_argument("--dst", type=Path, required=True)
    p_fork.add_argument("--expected-update", type=int, default=None)
    p_fork.add_argument("--target-total-steps", type=int, default=None)

    p_export = sub.add_parser("export", help="Idempotently export FSDP checkpoint to HF")
    p_export.add_argument("--src", type=Path, required=True)
    p_export.add_argument("--dst", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "run":
        if args.config_json:
            cfg = json.loads(args.config_json.read_text(encoding="utf-8"))
        else:
            exp_dir = paths.model_dir(args.name, tmp=args.tmp)
            if not args.tmp:
                parser.error("formal training requires --config-json with trainer.evaluation")
            cfg = {
                "trainer": {
                    "logger": ["console"] if args.tmp else ["console", "swanlab"],
                    "default_local_dir": str(exp_dir / "ckpts"),
                    "rollout_data_dir": str(exp_dir / "rollouts"),
                },
                "evaluation": {"schedules": {"source": {"at": [0], "every": 1}}},
            }
        run_train(
            args.name,
            cfg,
            tmp=args.tmp,
            parent=args.parent,
            model_path=args.model_path,
            local_guard=args.local_guard,
            overrides=args.overrides,
            dry_run=args.dry_run,
        )
    elif args.command == "fork":
        fork_checkpoint(
            args.src,
            args.dst,
            expected_update=args.expected_update,
            target_total_steps=args.target_total_steps,
        )
    elif args.command == "export":
        export_hf(args.src, args.dst)


if __name__ == "__main__":
    main()
