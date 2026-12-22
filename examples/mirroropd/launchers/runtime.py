# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Late-bound runtime wrapper, node-local virtualenv sync, environment hygiene, and cross-process locks."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from examples.mirroropd import paths

RAY_AMBIENT_EXACT_VARS = frozenset({"RAY_ADDRESS", "RAY_NAMESPACE", "RAY_JOB_ID"})
RAY_ADDRESS_PREFIX = "RAY_ADDRESS_"


@contextmanager
def exclusive_lock(path: str | os.PathLike[str]) -> Iterator[Path]:
    """Acquire an advisory exclusive ``flock`` on ``path`` without truncating existing content."""
    lock_path = Path(path).expanduser()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield lock_path
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def default_venv_src(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the shared project virtualenv source directory."""
    env_map = os.environ if env is None else env
    raw = env_map.get("MIRROROPD_VENV_SRC", "").strip()
    if raw:
        return Path(raw).expanduser()
    return paths.REPO_ROOT / ".venv-vllm028"


def default_venv_dst(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the node-local virtualenv mirror destination directory."""
    env_map = os.environ if env is None else env
    raw = env_map.get("MIRROROPD_VENV_DST", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path("/tmp/venv-vllm028")


def _build_venv_stamp(src: Path) -> str:
    parts: list[str] = []
    for candidate in (src / "pyvenv.cfg", paths.REPO_ROOT / "uv.lock"):
        if candidate.exists():
            st = candidate.stat()
            parts.append(f"{candidate.name}:{st.st_mtime_ns}:{st.st_size}")
    return "|".join(parts)


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def ensure_local_venv(
    src: str | os.PathLike[str] | None = None,
    dst: str | os.PathLike[str] | None = None,
) -> Path:
    """Sync ``src`` virtualenv to node-local ``dst`` when missing or stale; fall back to ``src`` on error."""
    src_path = default_venv_src() if src is None else Path(src).expanduser()
    dst_path = default_venv_dst() if dst is None else Path(dst).expanduser()
    if not (src_path / "bin" / "python").exists():
        return src_path

    stamp = _build_venv_stamp(src_path)
    stamp_file = dst_path / ".sync_stamp"
    if (
        (dst_path / "bin" / "python").exists()
        and stamp_file.is_file()
        and stamp_file.read_text(encoding="utf-8").strip() == stamp
    ):
        return dst_path

    lock_path = dst_path.parent / f"{dst_path.name}.sync.lock"
    try:
        with exclusive_lock(lock_path):
            if (
                (dst_path / "bin" / "python").exists()
                and stamp_file.is_file()
                and stamp_file.read_text(encoding="utf-8").strip() == stamp
            ):
                return dst_path
            dst_path.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["rsync", "-a", "--delete", "--info=stats1", f"{src_path}/", f"{dst_path}/"],
                check=True,
            )
            _write_text_atomic(stamp_file, stamp + "\n")
        return dst_path
    except Exception as exc:
        print(f"[runtime] Warning: failed to sync {src_path} -> {dst_path} ({exc}); falling back to {src_path}")
        return src_path


def resolve_python(
    src: str | os.PathLike[str] | None = None,
    dst: str | os.PathLike[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Return the node-local virtualenv Python if enabled and available, else the current interpreter."""
    env_map = os.environ if env is None else env
    if env_map.get("MIRROROPD_DISABLE_LOCAL_VENV", "").strip().lower() in {"1", "true", "yes"}:
        return Path(sys.executable)
    src_path = default_venv_src(env_map) if src is None else Path(src).expanduser()
    dst_path = default_venv_dst(env_map) if dst is None else Path(dst).expanduser()
    venv_dir = ensure_local_venv(src=src_path, dst=dst_path)
    candidate = venv_dir / "bin" / "python"
    return candidate if candidate.exists() else Path(sys.executable)


def clean_ray_env(env: dict[str, str] | Mapping[str, str], *, local_guard: bool = False) -> dict[str, str]:
    """Strip ambient Ray cluster variables unless explicit ``local_guard=True`` is active."""
    result = env if isinstance(env, dict) else dict(env)
    if not local_guard:
        for key in list(result):
            if key in RAY_AMBIENT_EXACT_VARS or key.startswith(RAY_ADDRESS_PREFIX):
                result.pop(key, None)
    return result


def detect_vllm_plugins(target: str | os.PathLike[str] | None) -> str:
    """Infer required ``VLLM_PLUGINS`` from an HF model directory, ``config.json``, or training config."""
    if target is None:
        return ""
    candidate = Path(target).expanduser()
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
    if candidate.suffix.lower() == ".json":
        try:
            payload = json.loads(text)
            if isinstance(payload, dict):
                archs = payload.get("architectures") or []
                if any("MirrorOPDFusion" in str(arch) for arch in archs):
                    return "mirroropd_fusion"
        except json.JSONDecodeError:
            pass
    if "MirrorOPDFusion" in text or "mirroropd_fusion" in text:
        return "mirroropd_fusion"
    return ""


def apply_runtime_env(
    plugin_target: str | os.PathLike[str] | None = None,
    *,
    env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Apply standard runtime environment defaults and inferred vLLM plugins."""
    target_env = os.environ if env is None else env
    target_env.setdefault("PYTHONUNBUFFERED", "1")
    target_env.setdefault("PYTHONPATH", str(paths.REPO_ROOT))
    target_env.setdefault("RAY_enable_worker_prestart", "1")
    target_env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if not target_env.get("VLLM_PLUGINS"):
        detected = detect_vllm_plugins(plugin_target)
        if detected:
            target_env["VLLM_PLUGINS"] = detected
    return dict(target_env) if target_env is os.environ else target_env


def maybe_reexec_local_venv(
    argv: Sequence[str],
    *,
    no_local_venv: bool = False,
    module: str = "examples.mirroropd.launchers.runtime",
) -> bool:
    """Re-exec into the node-local virtualenv if needed, marking active and reexec env flags."""
    if no_local_venv or os.environ.get("MIRROROPD_LOCAL_VENV_ACTIVE") == "1":
        return False
    resolved = resolve_python()
    if resolved.absolute() != Path(sys.executable).absolute():
        reexec_env = dict(
            os.environ,
            MIRROROPD_LOCAL_VENV_ACTIVE="1",
            MIRROROPD_LOCAL_VENV_REEXEC="1",
        )
        os.execve(str(resolved), [str(resolved), "-m", module, *argv], reexec_env)
        return True
    return False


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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Late-bound runtime CLI for MirrorOPD train/export/eval tasks")
    parser.add_argument("--no-local-venv", action="store_true", help="Do not re-exec into the node-local virtualenv")
    sub = parser.add_subparsers(dest="action", required=True)

    p_train = sub.add_parser("train", help="Compose config, check completion binding, and delegate to train.run_train")
    p_train.add_argument("--name", required=True)
    p_train.add_argument("--config-json", type=Path, default=None)
    p_train.add_argument("--config-yaml", type=Path, default=None)
    p_train.add_argument("--tmp", action="store_true")
    p_train.add_argument("--parent", default=None)
    p_train.add_argument("--model-path", default=None)
    p_train.add_argument("--local-guard", action="store_true")
    p_train.add_argument("--dry-run", action="store_true")
    p_train.add_argument("--skip-if-done", action=argparse.BooleanOptionalAction, default=True)
    p_train.add_argument("overrides", nargs="*", help="Extra Hydra overrides")

    p_export = sub.add_parser("export", help="Idempotently export an FSDP checkpoint to canonical HF weights")
    p_export.add_argument("--src", type=Path, required=True)
    p_export.add_argument("--dst", type=Path, default=None)
    p_export.add_argument("--skip-if-done", action=argparse.BooleanOptionalAction, default=True)

    p_eval = sub.add_parser("eval", help="Delegate single-target evaluation to launchers.eval")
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

    p_pool = sub.add_parser("eval-pool", help="Delegate multi-target evaluation to launchers.eval_pool")
    p_pool.add_argument("--gpus", type=int, default=8)
    p_pool.add_argument("--target", action="append", default=[])
    p_pool.add_argument("--targets-json", type=Path, default=None)
    p_pool.add_argument("--workers", type=int, default=16)
    p_pool.add_argument("--tmp", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    args = parser.parse_args(raw_argv)

    if args.action == "train" and args.config_json is not None and args.config_yaml is not None:
        parser.error("--config-json and --config-yaml are mutually exclusive")

    maybe_reexec_local_venv(raw_argv, no_local_venv=args.no_local_venv)

    if args.action == "export":
        apply_runtime_env()
        from examples.mirroropd.launchers import checkpoints

        dst = args.dst if args.dst is not None else checkpoints.canonical_hf_dir(args.src)
        if args.skip_if_done and checkpoints.is_hf_export_complete(args.src, dst):
            print(f"[runtime] skip export (already complete): {dst}")
            return 0
        checkpoints.export_hf(args.src, dst)
        return 0

    if args.action == "eval":
        apply_runtime_env(args.model)
        from examples.mirroropd.launchers import eval as evaluation

        out_dir = paths.eval_dir(args.name, args.step, args.suite, tmp=args.tmp)
        if args.skip_if_done and (out_dir / "summary.json").is_file():
            print(f"[runtime] skip eval (already complete): {out_dir / 'summary.json'}")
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
        apply_runtime_env()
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
        config_source = args.config_yaml or args.config_json
        apply_runtime_env(config_source)
        from examples.mirroropd.launchers import checkpoints, policy, train

        exp_dir = paths.model_dir(args.name, tmp=args.tmp).resolve()
        if config_source is not None:
            composed_cfg = policy.compose_training_config(config_source, overrides=args.overrides)
        elif args.tmp:
            composed_cfg = policy.compose_training_config(
                {
                    "trainer": {
                        "logger": ["console"],
                        "default_local_dir": str(exp_dir / "ckpts"),
                        "rollout_data_dir": str(exp_dir / "rollouts"),
                    }
                },
                overrides=args.overrides,
            )
        else:
            parser.error("formal training requires --config-yaml or --config-json")

        if args.skip_if_done:
            expected_binding = checkpoints.train_complete_binding(
                args.name,
                composed_cfg,
                _infer_final_update(composed_cfg),
            )
            if checkpoints.is_train_complete(exp_dir, expected_binding=expected_binding):
                print(f"[runtime] skip train (binding verified): {exp_dir / checkpoints.TRAIN_COMPLETE_FILENAME}")
                return 0

        train.run_train(
            args.name,
            composed_cfg,
            tmp=args.tmp,
            parent=args.parent,
            model_path=args.model_path,
            local_guard=args.local_guard,
            dry_run=args.dry_run,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
