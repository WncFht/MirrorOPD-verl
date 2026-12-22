# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Late-bound task runner for HyperQueue: resolves local venv, plugins, secrets, and idempotent skip."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from examples.mirroropd import paths
from examples.mirroropd.launchers import eval as evaluation
from examples.mirroropd.launchers import local_venv, train


def detect_vllm_plugins(target: Path | None) -> str:
    """Infer required VLLM_PLUGINS from an HF config.json or training YAML/JSON."""
    if target is None:
        return ""
    candidate = Path(target)
    if candidate.is_dir():
        for name in ("config.json", "hf/config.json", "huggingface/config.json"):
            if (candidate / name).is_file():
                candidate = candidate / name
                break
        else:
            return ""
    if not candidate.is_file():
        return ""
    text = candidate.read_text(encoding="utf-8", errors="ignore")
    if candidate.suffix == ".json":
        try:
            payload = json.loads(text)
            archs = payload.get("architectures") or []
            if any("MirrorOPDFusion" in str(a) for a in archs):
                return "mirroropd_fusion"
        except json.JSONDecodeError:
            pass
    if "MirrorOPDFusion" in text or "mirroropd_fusion" in text:
        return "mirroropd_fusion"
    return ""


def _apply_runtime_env(plugin_target: Path | None = None) -> None:
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("PYTHONPATH", str(paths.REPO_ROOT))
    os.environ.setdefault("RAY_enable_worker_prestart", "1")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if not os.environ.get("VLLM_PLUGINS"):
        detected = detect_vllm_plugins(plugin_target)
        if detected:
            os.environ["VLLM_PLUGINS"] = detected


def _maybe_reexec_local_venv(argv: Sequence[str], *, no_local_venv: bool) -> None:
    if no_local_venv or os.environ.get("MIRROROPD_LOCAL_VENV_ACTIVE") == "1":
        return
    resolved = local_venv.resolve_python()
    if resolved != Path(sys.executable):
        env = dict(os.environ, MIRROROPD_LOCAL_VENV_ACTIVE="1")
        os.execve(str(resolved), [str(resolved), "-m", "examples.mirroropd.launchers.run_task", *argv], env)


def _run_train_yaml(name: str, config_yaml: Path, *, tmp: bool) -> None:
    if not config_yaml.is_file():
        raise FileNotFoundError(f"Training config YAML not found: {config_yaml}")
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(config_yaml)
    env = dict(os.environ)
    for key in list(env):
        if key == "RAY_ADDRESS" or key.startswith("RAY_ADDRESS_"):
            env.pop(key, None)
    if tmp:
        env["SWANLAB_MODE"] = "disabled"
    else:
        env.setdefault("SWANLAB_MODE", "cloud")
        env["SWANLAB_API_KEY"] = paths.load_swanlab_key(env)
    cmd = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        f"--config-path={config_yaml.parent.resolve()}",
        f"--config-name={config_yaml.stem}",
    ]
    # A copied YAML can still point Ray workers at the shared virtualenv.
    if Path(sys.executable) == local_venv.DEFAULT_DST / "bin/python":
        key = "ray_kwargs.ray_init.runtime_env.py_executable"
        configured = OmegaConf.select(cfg, key)
        if configured == str(local_venv.DEFAULT_SRC / "bin/python"):
            cmd.append(f"{key}={sys.executable}")
    receipt = OmegaConf.select(cfg, "ray_kwargs.ray_init.runtime_env.env_vars.MIRROROPD_RUN_RECEIPT")
    if receipt and not tmp:
        env["MIRROROPD_RUN_RECEIPT"] = str(receipt)
    subprocess.run(cmd, cwd=str(paths.REPO_ROOT), env=env, check=True)
    if not tmp and receipt and OmegaConf.select(cfg, "trainer.update_budget.save_at") is not None:
        _confirm_scheduled_snapshots(cfg.trainer, Path(receipt))


def _confirm_scheduled_snapshots(trainer, receipt: Path) -> None:
    """Publish success only after verifying all requested updates, recovery state and cloud receipt."""
    metadata = json.loads(receipt.read_text())
    if not metadata.get("url") or metadata.get("mode") != "cloud" or not metadata.get("uploaded"):
        raise RuntimeError("SwanLab upload receipt missing or incomplete")
    directory = Path(trainer.default_local_dir)
    final = trainer.update_budget.total
    for update in sorted({*trainer.update_budget.save_at, final}):
        path = train.resolve_checkpoint(directory / f"u{update}")
        state = train._validate_checkpoint(path)
        if state["actor_optimizer_step"] != update or (update == final and not (path / "trainer_state.json").is_file()):
            raise RuntimeError(f"Missing optimizer progress for checkpoint u{update}")
    train.publish_checkpoints(directory)
    marker = directory.parent / "TRAIN_COMPLETE"
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps({"final_update": final, "swanlab_url": metadata["url"]}) + "\n")
    temporary.replace(marker)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Late-bound runtime wrapper for MirrorOPD HQ tasks")
    parser.add_argument("--no-local-venv", action="store_true", help="Do not re-exec into /tmp local venv")
    sub = parser.add_subparsers(dest="action", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--name", required=True)
    p_train.add_argument("--config-json", type=Path, default=None)
    p_train.add_argument("--config-yaml", type=Path, default=None)
    p_train.add_argument("--tmp", action="store_true")
    p_train.add_argument("--skip-if-done", action=argparse.BooleanOptionalAction, default=True)

    p_export = sub.add_parser("export")
    p_export.add_argument("--src", type=Path, required=True)
    p_export.add_argument("--dst", type=Path, required=True)
    p_export.add_argument("--skip-if-done", action=argparse.BooleanOptionalAction, default=True)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--model", type=Path, required=True)
    p_eval.add_argument("--suite", choices=["math5_n32", "ood3", "all"], required=True)
    p_eval.add_argument("--name", required=True)
    p_eval.add_argument("--step", required=True)
    p_eval.add_argument("--phase", choices=["all", "generate", "score"], default="all")
    p_eval.add_argument("--gpus", type=int, default=1)
    p_eval.add_argument("--workers", type=int, default=16)
    p_eval.add_argument("--seed-from", type=Path, default=None)
    p_eval.add_argument("--tmp", action="store_true")
    p_eval.add_argument("--skip-if-done", action=argparse.BooleanOptionalAction, default=True)

    p_pool = sub.add_parser("eval-pool")
    p_pool.add_argument("--gpus", type=int, default=8)
    p_pool.add_argument("--target", action="append", default=[])
    p_pool.add_argument("--targets-json", type=Path, default=None)
    p_pool.add_argument("--workers", type=int, default=16)
    p_pool.add_argument("--tmp", action="store_true")

    args = parser.parse_args(raw_argv)
    if args.action == "train" and args.skip_if_done:
        marker = paths.model_dir(args.name, tmp=args.tmp) / "TRAIN_COMPLETE"
        if marker.is_file():
            print(f"[run_task] skip train (already complete): {marker}")
            return 0
    _maybe_reexec_local_venv(raw_argv, no_local_venv=args.no_local_venv)

    if args.action == "export":
        _apply_runtime_env()
        if args.skip_if_done and train._has_hf_weights(args.dst):
            print(f"[run_task] skip export (already complete): {args.dst}")
            return 0
        train.export_hf(args.src, args.dst)
        return 0

    if args.action == "eval":
        _apply_runtime_env(args.model)
        out_dir = paths.eval_dir(args.name, args.step, args.suite, tmp=args.tmp)
        if args.skip_if_done and (out_dir / "summary.json").is_file():
            print(f"[run_task] skip eval (already complete): {out_dir / 'summary.json'}")
            return 0
        evaluation.run_eval(
            model=args.model,
            suite=args.suite,
            name=args.name,
            step=args.step,
            phase=args.phase,
            seed_from=args.seed_from,
            tmp=args.tmp,
            workers=args.workers,
            gpus=args.gpus,
        )
        return 0

    if args.action == "eval-pool":
        _apply_runtime_env()
        from examples.mirroropd.launchers import eval_pool

        pool_args = ["--gpus", str(args.gpus), "--workers", str(args.workers)]
        for target in args.target:
            pool_args.extend(["--target", target])
        if args.targets_json is not None:
            pool_args.extend(["--targets-json", str(args.targets_json)])
        if args.tmp:
            pool_args.append("--tmp")
        eval_pool.main(pool_args)
        return 0

    if args.action == "train":
        _apply_runtime_env(args.config_yaml or args.config_json)
        if args.config_yaml is not None:
            _run_train_yaml(args.name, args.config_yaml, tmp=args.tmp)
            return 0
        cfg = json.loads(args.config_json.read_text(encoding="utf-8")) if args.config_json else {}
        train.run_train(args.name, cfg, tmp=args.tmp)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
