# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Single owner for FSDP checkpoint validation, forking, HF export, scheduling, and retention."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from verl.trainer.ppo.checkpoint_callback import CheckpointCallback

CANONICAL_HF_SUBDIR = "hf"
TRAIN_COMPLETE_FILENAME = "TRAIN_COMPLETE"
TRAIN_COMPLETE_SCHEMA = 2

_GLOBAL_STEP_RE = re.compile(r"global_step_([0-9]+)")
_UPDATE_ALIAS_RE = re.compile(r"u([0-9]+)")


def _to_plain(obj: Any) -> Any:
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(obj):
            return OmegaConf.to_container(obj, resolve=True)
    except ImportError:
        pass
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_to_plain(v) for v in obj]
    return obj


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path = Path(path)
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
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
        return path
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _read_json_mapping(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def canonical_hf_dir(ckpt_dir: str | os.PathLike[str]) -> Path:
    """Return the canonical HF export directory ``<ckpt_dir>/hf``."""
    return Path(ckpt_dir).expanduser().absolute() / CANONICAL_HF_SUBDIR


def has_hf_weights(hf_dir: str | os.PathLike[str]) -> bool:
    """Return True iff ``hf_dir`` contains complete, nonempty HF weight files."""
    from verl.experimental.rollout_policy.identity import checkpoint_files

    try:
        files = checkpoint_files(Path(hf_dir))
        return all(p.stat().st_size > 0 for p in files) and any(p.suffix in {".safetensors", ".bin"} for p in files)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def model_inventory(model_dir: str | os.PathLike[str]) -> list[list[str | int]]:
    """Return deterministic sorted ``[rel_path, size, mtime_ns, ino]`` entries over HF model files."""
    from verl.experimental.rollout_policy.identity import checkpoint_files

    root = Path(model_dir).expanduser().resolve()
    entries: list[list[str | int]] = []
    for file_path in checkpoint_files(root):
        st = file_path.stat()
        entries.append([str(file_path.relative_to(root)), st.st_size, st.st_mtime_ns, st.st_ino])
    entries.sort(key=lambda item: str(item[0]))
    return entries


def checkpoint_update(src: str | os.PathLike[str]) -> int:
    """Read actual optimizer progress from ``trainer_state.json`` and/or ``snapshot.json``."""
    src_path = Path(src).expanduser()
    identities: list[int] = []
    for filename, key in (("trainer_state.json", "actor_optimizer_step"), ("snapshot.json", "applied_update")):
        meta_path = src_path / filename
        if meta_path.is_file():
            value = _read_json_mapping(meta_path).get(key)
            if type(value) is not int or value < 0:
                raise ValueError(f"Missing or invalid {key} in {meta_path}")
            identities.append(value)
    if not identities:
        raise FileNotFoundError(src_path)
    if len(set(identities)) != 1:
        raise ValueError(f"Checkpoint identity metadata disagrees: {src_path}")
    return identities[0]


def _validate_role_shards(
    folder: Path,
    kinds: Sequence[str],
    *,
    world_size: int | None = None,
    role: str = "actor",
) -> int:
    """Validate complete, consistent, nonempty FSDP shards across all requested ``kinds``."""
    if not folder.is_dir():
        raise ValueError(f"Missing {role} checkpoint directory: {folder}")

    discovered_world: int | None = world_size
    if discovered_world is not None and (type(discovered_world) is not int or discovered_world < 1):
        raise ValueError(f"world_size must be a positive integer, got {discovered_world!r}")

    for kind in kinds:
        pattern = re.compile(rf"^{re.escape(kind)}_world_size_([0-9]+)_rank_([0-9]+)\.pt$")
        found = list(folder.glob(f"{kind}_world_size_*_rank_*.pt"))
        parsed: list[tuple[Path, int, int]] = []
        for path in found:
            match = pattern.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Unexpected {role} {kind} shard filename: {path}")
            parsed.append((path, int(match.group(1)), int(match.group(2))))

        worlds = {world for _, world, _ in parsed}
        if len(worlds) != 1:
            raise ValueError(f"Missing or ambiguous {role} {kind} shards in {folder}")
        world = worlds.pop()
        if world < 1:
            raise ValueError(f"Invalid world_size={world} for {role} {kind} shards in {folder}")
        if discovered_world is None:
            discovered_world = world
        elif world != discovered_world:
            raise ValueError(f"Inconsistent {role} {kind} world_size={world}; expected {discovered_world} in {folder}")

        expected = {folder / f"{kind}_world_size_{discovered_world}_rank_{rank}.pt" for rank in range(discovered_world)}
        actual = {path for path, _, _ in parsed}
        if actual != expected or any(not path.is_file() or path.stat().st_size <= 0 for path in expected):
            raise ValueError(f"Incomplete or empty {role} {kind} shards in {folder}")

    assert discovered_world is not None
    return discovered_world


def _validate_model_only_checkpoint(src: Path, update: int) -> dict[str, Any]:
    snapshot = _read_json_mapping(src / "snapshot.json")
    if snapshot.get("kind") != "model_only" or snapshot.get("applied_update") != update:
        raise ValueError(f"Invalid model-only checkpoint: {src}")
    step_match = _GLOBAL_STEP_RE.fullmatch(src.name)
    if step_match and "global_step" in snapshot:
        outer = int(step_match.group(1))
        if type(snapshot["global_step"]) is not int or snapshot["global_step"] != outer:
            raise ValueError(f"Checkpoint name and saved outer step disagree: {src}")
    _validate_role_shards(src / "actor", ("model",), role="actor")
    result: dict[str, Any] = {"kind": "model_only", "actor_optimizer_step": update}
    if "global_step" in snapshot:
        result["global_step"] = snapshot["global_step"]
    return result


def validate_checkpoint(src: str | os.PathLike[str]) -> dict[str, Any]:
    """Validate a full recovery checkpoint or a ``model_only`` snapshot for arbitrary world_size."""
    src_path = Path(src).expanduser().resolve()
    update = checkpoint_update(src_path)
    state_file = src_path / "trainer_state.json"
    if not state_file.is_file():
        return _validate_model_only_checkpoint(src_path, update)

    state = _read_json_mapping(state_file)
    from verl.trainer.ppo.v1.progress import load_optimizer_progress

    global_step = state.get("global_step")
    if type(global_step) is not int:
        raise ValueError(f"Missing global_step in trainer state: {state_file}")
    load_optimizer_progress(src_path, global_step)

    step_match = _GLOBAL_STEP_RE.fullmatch(src_path.name)
    if step_match and int(step_match.group(1)) != global_step:
        raise ValueError(f"Checkpoint name and saved outer progress disagree: {src_path}")

    data_file = src_path / "data.pt"
    if not data_file.is_file() or data_file.stat().st_size <= 0:
        raise ValueError(f"Missing or empty dataloader state data.pt: {src_path}")

    _validate_role_shards(src_path / "actor", ("model", "optim", "extra_state"), role="actor")
    critic_dir = src_path / "critic"
    if critic_dir.exists():
        _validate_role_shards(critic_dir, ("model", "optim", "extra_state"), role="critic")
    return state


def resolve_checkpoint(path: str | os.PathLike[str]) -> Path:
    """Resolve ``uN`` aliases through saved optimizer progress, never reuse arithmetic."""
    requested = Path(path).expanduser().absolute()
    alias_match = _UPDATE_ALIAS_RE.fullmatch(requested.name)
    if alias_match is None:
        if requested.is_dir():
            return requested.resolve()
        raise FileNotFoundError(requested)

    update = int(alias_match.group(1))
    if requested.is_dir() and (requested.is_symlink() or (requested / "actor").is_dir()):
        if checkpoint_update(requested) != update:
            raise ValueError(f"Update alias points at a different checkpoint: {requested}")
        return requested.resolve()

    matches: list[Path] = []
    if requested.parent.is_dir():
        for candidate in sorted(requested.parent.glob("global_step_*")):
            if not candidate.is_dir():
                continue
            try:
                if checkpoint_update(candidate) == update:
                    matches.append(candidate)
            except FileNotFoundError:
                continue
    if len(matches) != 1:
        raise ValueError(f"Expected one saved checkpoint for u{update}, found {len(matches)}")
    return matches[0].resolve()


def publish_checkpoints(directory: str | os.PathLike[str]) -> dict[int, Path]:
    """Validate and publish ``u{update}`` symlinks for all native ``global_step_*`` checkpoints."""
    root = Path(directory).expanduser().resolve()
    published: dict[int, Path] = {}
    for checkpoint in sorted(root.glob("global_step_*")):
        if not checkpoint.is_dir():
            continue
        if not (checkpoint / "trainer_state.json").is_file() and not (checkpoint / "snapshot.json").is_file():
            continue
        update = checkpoint_update(checkpoint)
        validate_checkpoint(checkpoint)
        alias = root / f"u{update}"
        if alias.is_symlink() and alias.resolve() == checkpoint.resolve():
            published[update] = checkpoint.resolve()
            continue
        if alias.is_dir() and not alias.is_symlink() and (alias / CANONICAL_HF_SUBDIR / "export_source.json").is_file():
            receipt = _read_json_mapping(alias / CANONICAL_HF_SUBDIR / "export_source.json")
            if receipt.get("source") == str(checkpoint.resolve()) and resolve_checkpoint(alias) == checkpoint.resolve():
                published[update] = checkpoint.resolve()
                continue
        if alias.exists() or alias.is_symlink():
            raise FileExistsError(alias)
        alias.symlink_to(checkpoint.name, target_is_directory=True)
        published[update] = checkpoint.resolve()
    return published


def fork_checkpoint(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    expected_update: int | None = None,
    target_total_steps: int | None = None,
) -> Path:
    """Atomically hardlink a full recovery checkpoint, updating ``reuse_control.json`` if requested."""
    src_path = resolve_checkpoint(src)
    state = validate_checkpoint(src_path)
    if not (src_path / "trainer_state.json").is_file():
        raise ValueError(f"Cannot fork model-only checkpoint without full recovery state: {src_path}")

    completed = state["actor_optimizer_step"]
    if expected_update is not None and completed != expected_update:
        raise ValueError(f"Expected actor_optimizer_step={expected_update}, found {completed}")
    if target_total_steps is not None and target_total_steps <= completed:
        raise ValueError("Target budget must exceed completed optimizer progress")

    src_reuse = src_path / "reuse_control.json"
    reuse_data = _read_json_mapping(src_reuse) if src_reuse.is_file() else None
    if target_total_steps is not None or reuse_data is not None:
        if (
            not reuse_data
            or reuse_data.get("version") != 1
            or reuse_data.get("completed") != completed
            or not isinstance(reuse_data.get("controller"), dict)
            or not isinstance(reuse_data.get("budget"), dict)
        ):
            raise ValueError("Missing or invalid reuse controller state")
        from verl.trainer.ppo.v1.reuse import ReuseController, ReuseOptions, UpdateBudget

        UpdateBudget(**reuse_data["budget"])
        controller_state = reuse_data["controller"]
        controller = ReuseController(controller_state["initial"], ReuseOptions(**controller_state["options"]))
        controller.load_state_dict(controller_state)
        if target_total_steps is not None:
            reuse_data["budget"]["total"] = int(target_total_steps)

    dst_path = Path(dst).expanduser().absolute()
    alias: Path | None = None
    alias_match = _UPDATE_ALIAS_RE.fullmatch(dst_path.name)
    if alias_match is not None:
        if int(alias_match.group(1)) != completed or _GLOBAL_STEP_RE.fullmatch(src_path.name) is None:
            raise ValueError("Update alias must match checkpoint progress and native outer name")
        alias = dst_path
        dst_path = dst_path.with_name(src_path.name)

    if dst_path.exists() or (alias is not None and (alias.exists() or alias.is_symlink())):
        raise FileExistsError(dst_path)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dst_path.name}.", dir=dst_path.parent))
    try:
        for src_file in sorted(src_path.rglob("*")):
            if not src_file.is_file() or src_file == src_reuse:
                continue
            target = staging / src_file.relative_to(src_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(src_file, target)
        if reuse_data is not None:
            _write_json_atomic(staging / "reuse_control.json", reuse_data)
        validate_checkpoint(staging)
        staging.rename(dst_path)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    if alias is not None:
        alias.symlink_to(dst_path.name, target_is_directory=True)
    return dst_path


def _source_manifest(directory: Path) -> dict[str, list[int]]:
    manifest: dict[str, list[int]] = {}
    for shard in sorted(directory.rglob("*.pt")):
        st = shard.stat()
        manifest[str(shard.relative_to(directory))] = [st.st_size, st.st_mtime_ns, st.st_ino]
    return manifest


def _export_manifest(src: Path) -> dict[str, Any]:
    local_dir = src / "actor" if (src / "actor").is_dir() else src
    return {"source": str(src), "files": _source_manifest(local_dir)}


def is_hf_export_complete(src_ckpt: str | os.PathLike[str], out_hf_dir: str | os.PathLike[str]) -> bool:
    """Return True iff ``out_hf_dir`` holds valid HF weights bound to ``src_ckpt``'s current shards."""
    try:
        src = resolve_checkpoint(src_ckpt)
        manifest = _export_manifest(src)
    except (OSError, ValueError):
        return False

    files = manifest["files"]
    if not files or any(entry[0] <= 0 for entry in files.values()):
        return False

    dst = Path(out_hf_dir).expanduser().absolute()
    receipt = dst / "export_source.json"
    if not dst.is_dir() or not receipt.is_file() or not has_hf_weights(dst):
        return False
    try:
        return _read_json_mapping(receipt) == manifest
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def export_hf(
    fsdp_ckpt_dir: str | os.PathLike[str],
    out_hf_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Atomically export an FSDP checkpoint to HuggingFace format bound to source shards."""
    src = resolve_checkpoint(fsdp_ckpt_dir)
    local_dir = src / "actor" if (src / "actor").is_dir() else src
    manifest = _export_manifest(src)
    if not manifest["files"] or any(entry[0] <= 0 for entry in manifest["files"].values()):
        raise ValueError(f"Missing or empty checkpoint shards: {src}")

    dst = Path(out_hf_dir).expanduser().absolute() if out_hf_dir is not None else canonical_hf_dir(fsdp_ckpt_dir)
    if dst.exists():
        if is_hf_export_complete(src, dst):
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
        if not has_hf_weights(staging) or _export_manifest(src) != manifest:
            raise ValueError("HF export is incomplete or source shards changed during merge")
        _write_json_atomic(staging / "export_source.json", manifest)
        staging.rename(dst)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return dst


def _trim_retained(steps: list[int], max_keep: Any) -> list[int]:
    if type(max_keep) is int and max_keep > 0 and len(steps) > max_keep:
        return steps[-max_keep:]
    return steps


def _verify_terminal_recovery(ckpt_path: Path, label: str) -> None:
    if not (ckpt_path / "trainer_state.json").is_file():
        raise ValueError(f"Terminal checkpoint {label} lacks full recovery state (trainer_state.json): {ckpt_path}")


def verify_scheduled_checkpoints(
    trainer_cfg: Mapping[str, Any] | Any,
    ckpts_dir: str | os.PathLike[str],
) -> dict[str, Any]:
    """Verify all expected scheduled checkpoints and full recoverability at the terminal step."""
    cfg = _to_plain(trainer_cfg)
    if not isinstance(cfg, Mapping):
        raise ValueError("trainer_cfg must be a mapping or DictConfig")

    ckpts_path = Path(ckpts_dir).expanduser().resolve()
    save_freq = cfg.get("save_freq")
    max_keep = cfg.get("max_actor_ckpt_to_keep")
    budget = cfg.get("update_budget")

    if budget is not None:
        if not isinstance(budget, Mapping):
            raise ValueError("trainer.update_budget must be a mapping")
        total = budget.get("total")
        if type(total) is not int or total < 1:
            raise ValueError(f"trainer.update_budget.total must be a positive integer, got {total!r}")

        save_at = budget.get("save_at")
        if save_at is not None:
            if not isinstance(save_at, Sequence) or isinstance(save_at, str | bytes):
                raise ValueError("trainer.update_budget.save_at must be a sequence of positive integers")
            save_at_steps = list(save_at)
            for entry in save_at_steps:
                if type(entry) is not int or entry < 1 or entry > total:
                    raise ValueError(f"Invalid update_budget.save_at entry {entry!r} for total={total}")
        else:
            save_at_steps = None

        if save_freq is not None and int(save_freq) <= 0:
            if save_at_steps:
                raise ValueError("Cannot schedule update_budget.save_at when trainer.save_freq <= 0")
            return {"mode": "disabled", "expected": [], "verified": {}, "terminal_update": None}

        if save_at_steps is not None:
            expected_updates = sorted({*save_at_steps, total})
        else:
            save_every = budget.get("save_every")
            period = save_every if (type(save_every) is int and save_every > 0) else None
            if period is None and type(save_freq) is int and save_freq > 0:
                period = save_freq
            if period is not None:
                expected_updates = sorted({*range(period, total + 1, period), total})
            else:
                expected_updates = [total]

        expected_updates = _trim_retained(expected_updates, max_keep)
        verified: dict[int, Path] = {}
        for update in expected_updates:
            ckpt_path = resolve_checkpoint(ckpts_path / f"u{update}")
            state = validate_checkpoint(ckpt_path)
            if state["actor_optimizer_step"] != update:
                raise ValueError(
                    f"Checkpoint {ckpt_path} reports actor_optimizer_step={state['actor_optimizer_step']}, "
                    f"expected {update}"
                )
            if update == total:
                _verify_terminal_recovery(ckpt_path, f"u{update}")
            reuse_file = ckpt_path / "reuse_control.json"
            if reuse_file.is_file():
                reuse_state = _read_json_mapping(reuse_file)
                if reuse_state.get("completed") != update:
                    raise ValueError(f"reuse_control.json completed progress disagrees at u{update}: {ckpt_path}")
            verified[update] = ckpt_path
        return {
            "mode": "update_budget",
            "expected": expected_updates,
            "verified": verified,
            "terminal_update": total,
        }

    # No update_budget: standard outer-step periodic save_freq contract.
    if save_freq is None or int(save_freq) <= 0:
        return {"mode": "disabled", "expected": [], "verified": {}, "terminal_update": None}

    period = int(save_freq)
    total_steps = cfg.get("total_training_steps")
    if total_steps is not None:
        if type(total_steps) is not int or total_steps < 1:
            raise ValueError(f"trainer.total_training_steps must be a positive integer, got {total_steps!r}")
        expected_outers = _trim_retained(sorted({*range(period, total_steps + 1, period), total_steps}), max_keep)
        verified_outers: dict[int, Path] = {}
        terminal_update: int | None = None
        for outer in expected_outers:
            ckpt_path = ckpts_path / f"global_step_{outer}"
            if not ckpt_path.is_dir():
                raise ValueError(f"Missing scheduled checkpoint global_step_{outer} in {ckpts_path}")
            state = validate_checkpoint(ckpt_path)
            if outer == total_steps:
                _verify_terminal_recovery(ckpt_path, f"global_step_{outer}")
                terminal_update = state["actor_optimizer_step"]
            verified_outers[outer] = ckpt_path.resolve()
        return {
            "mode": "step_schedule",
            "expected": expected_outers,
            "verified": verified_outers,
            "terminal_update": terminal_update,
        }

    # Periodic save_freq without explicit total_training_steps: verify latest committed terminal point.
    latest_marker = ckpts_path / "latest_checkpointed_iteration.txt"
    if latest_marker.is_file():
        raw_latest = latest_marker.read_text(encoding="utf-8").strip()
        if not raw_latest.isdecimal() or int(raw_latest) < 1:
            raise ValueError(f"Invalid latest_checkpointed_iteration.txt: {latest_marker}")
        latest_step = int(raw_latest)
    else:
        step_dirs = [
            int(match.group(1))
            for candidate in ckpts_path.glob("global_step_*")
            if candidate.is_dir() and (match := _GLOBAL_STEP_RE.fullmatch(candidate.name)) is not None
        ]
        if not step_dirs:
            raise ValueError(f"No saved checkpoints found in {ckpts_path} with save_freq={period}")
        latest_step = max(step_dirs)

    latest_path = ckpts_path / f"global_step_{latest_step}"
    if not latest_path.is_dir():
        raise ValueError(f"Missing latest checkpoint global_step_{latest_step} in {ckpts_path}")
    state = validate_checkpoint(latest_path)
    _verify_terminal_recovery(latest_path, f"global_step_{latest_step}")
    return {
        "mode": "latest_step",
        "expected": [latest_step],
        "verified": {latest_step: latest_path.resolve()},
        "terminal_update": state["actor_optimizer_step"],
    }


def train_complete_binding(
    exp_name: str,
    config: Mapping[str, Any] | Any,
    final_update: int | None,
) -> dict[str, Any]:
    """Compute a deterministic completion binding over experiment name, resolved config, and budget."""
    if not isinstance(exp_name, str) or not exp_name.strip():
        raise ValueError(f"exp_name must be a non-empty string, got {exp_name!r}")
    if final_update is not None and (type(final_update) is not int or final_update < 0):
        raise ValueError(f"final_update must be None or a non-negative integer, got {final_update!r}")

    plain_cfg = _to_plain(config)
    if not isinstance(plain_cfg, Mapping):
        raise ValueError("config must be a mapping or DictConfig")

    canonical = json.dumps(plain_cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    config_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    trainer = plain_cfg.get("trainer") if isinstance(plain_cfg.get("trainer"), Mapping) else {}
    budget_summary = {
        "update_budget": trainer.get("update_budget"),
        "total_training_steps": trainer.get("total_training_steps"),
        "save_freq": trainer.get("save_freq"),
    }
    return {
        "schema": TRAIN_COMPLETE_SCHEMA,
        "exp_name": exp_name,
        "config_sha256": config_sha256,
        "final_update": final_update,
        "budget": budget_summary,
    }


def write_train_complete(
    exp_dir: str | os.PathLike[str],
    *,
    binding: Mapping[str, Any],
    swanlab_url: str = "",
) -> Path:
    """Atomically write ``TRAIN_COMPLETE`` bound to the exact run binding."""
    if not isinstance(binding, Mapping) or binding.get("schema") != TRAIN_COMPLETE_SCHEMA:
        raise ValueError("binding must be produced by train_complete_binding()")
    exp_path = Path(exp_dir).expanduser().resolve()
    marker = exp_path / TRAIN_COMPLETE_FILENAME
    payload = {
        "schema": TRAIN_COMPLETE_SCHEMA,
        "binding": dict(binding),
        "final_update": binding.get("final_update"),
        "swanlab_url": str(swanlab_url),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    return _write_json_atomic(marker, payload)


def is_train_complete(
    exp_dir: str | os.PathLike[str],
    *,
    expected_binding: Mapping[str, Any],
) -> bool:
    """Return True iff ``TRAIN_COMPLETE`` exists and matches ``expected_binding`` exactly."""
    marker = Path(exp_dir).expanduser().resolve() / TRAIN_COMPLETE_FILENAME
    if not marker.is_file():
        return False
    try:
        payload = _read_json_mapping(marker)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return (
        payload.get("schema") == TRAIN_COMPLETE_SCHEMA
        and isinstance(payload.get("binding"), dict)
        and payload["binding"] == dict(expected_binding)
    )


def verify_train_complete_artifacts(
    exp_dir: str | os.PathLike[str],
    trainer_cfg: Mapping[str, Any] | Any,
    ckpts_dir: str | os.PathLike[str],
) -> dict[str, Any]:
    """Revalidate scheduled checkpoints and terminal recovery state before trusting ``TRAIN_COMPLETE``."""
    exp_path = Path(exp_dir).expanduser().resolve()
    ckpts_path = Path(ckpts_dir).expanduser().resolve()
    try:
        return verify_scheduled_checkpoints(trainer_cfg, ckpts_path)
    except (ValueError, FileNotFoundError) as exc:
        raise RuntimeError(
            f"TRAIN_COMPLETE at {exp_path} matches config binding, but recovery artifact verification failed: {exc}"
        ) from exc


def _normalize_preserve_updates(values: Iterable[int] | None) -> frozenset[int]:
    if values is None:
        return frozenset()
    result: set[int] = set()
    for item in values:
        if type(item) is not int or item < 0:
            raise ValueError(f"preserve_optimizer_at entries must be non-negative integers, got {item!r}")
        result.add(item)
    return frozenset(result)


def retain_model_snapshots(
    checkpoint: str | os.PathLike[str],
    outer: int,
    *,
    world_size: int | None = None,
    require_reuse_control: bool = True,
    preserve_optimizer_at: Iterable[int] = (),
) -> None:
    """Verify a newly committed full checkpoint before demoting older recovery payloads.

    Infers ``world_size`` automatically from actor shards when omitted, and skips pruning
    any older checkpoint whose ``applied_update`` is in ``preserve_optimizer_at``.
    """
    ckpt_path = Path(checkpoint).expanduser().resolve()
    parent = ckpt_path.parent
    marker = parent / "latest_checkpointed_iteration.txt"
    if not marker.is_file() or int(marker.read_text(encoding="utf-8").strip()) != outer:
        raise RuntimeError("Latest recovery pointer does not identify the new checkpoint")
    if ckpt_path.name != f"global_step_{outer}":
        raise RuntimeError(f"Checkpoint directory name {ckpt_path.name!r} disagrees with outer={outer}")

    try:
        _validate_role_shards(
            ckpt_path / "actor",
            ("model", "optim", "extra_state"),
            world_size=world_size,
            role="actor",
        )
        if (ckpt_path / "critic").exists():
            _validate_role_shards(ckpt_path / "critic", ("model", "optim", "extra_state"), role="critic")
    except ValueError as exc:
        raise RuntimeError(f"Incomplete new checkpoint; retain previous recovery state: {exc}") from exc

    required = (
        ("data.pt", "reuse_control.json", "trainer_state.json")
        if require_reuse_control
        else ("data.pt", "trainer_state.json")
    )
    for name in required:
        req_path = ckpt_path / name
        if not req_path.is_file() or req_path.stat().st_size <= 0:
            raise RuntimeError(f"Missing recovery payload {name}; retain previous recovery state")

    state = validate_checkpoint(ckpt_path)
    _write_json_atomic(
        ckpt_path / "snapshot.json",
        {"kind": "full", "global_step": outer, "applied_update": state["actor_optimizer_step"]},
    )

    preserve_set = _normalize_preserve_updates(preserve_optimizer_at)
    for folder in sorted(parent.glob("global_step_*")):
        if not folder.is_dir():
            continue
        match = _GLOBAL_STEP_RE.fullmatch(folder.name)
        if match is None:
            continue
        folder_outer = int(match.group(1))
        if folder_outer >= outer:
            continue

        old_state_path = folder / "trainer_state.json"
        old_snapshot_path = folder / "snapshot.json"
        if old_state_path.is_file():
            prior = _read_json_mapping(old_state_path)
            prior_update = prior.get("actor_optimizer_step")
            if type(prior_update) is not int or prior_update < 0:
                raise RuntimeError(f"Invalid actor_optimizer_step in {old_state_path}")
            if "global_step" in prior and (
                type(prior["global_step"]) is not int or prior["global_step"] != folder_outer
            ):
                raise RuntimeError(f"Checkpoint outer step disagrees with folder: {folder}")
            if prior_update in preserve_set:
                continue
            snapshot_payload: dict[str, Any] = {"kind": "model_only", "applied_update": prior_update}
            if "global_step" in prior:
                snapshot_payload["global_step"] = prior["global_step"]
            # Mark non-resumable before deleting any recovery payload.
            _write_json_atomic(old_snapshot_path, snapshot_payload)
        elif old_snapshot_path.is_file():
            prior_snapshot = _read_json_mapping(old_snapshot_path)
            if prior_snapshot.get("applied_update") in preserve_set:
                continue
        else:
            raise RuntimeError(f"Missing checkpoint identity: {folder}")

        for role in ("actor", "critic"):
            role_dir = folder / role
            if not role_dir.is_dir():
                continue
            for kind in ("optim", "extra_state"):
                for shard in role_dir.glob(f"{kind}_world_size_*_rank_*.pt"):
                    shard.unlink()
        for name in ("data.pt", "reuse_control.json", "trainer_state.json"):
            (folder / name).unlink(missing_ok=True)
        transfer_queue = folder / "transfer_queue"
        if transfer_queue.exists():
            shutil.rmtree(transfer_queue)


def _extract_trainer_cfg(config: Any) -> Mapping[str, Any] | None:
    if config is None:
        return None
    plain = _to_plain(config)
    if isinstance(plain, Mapping):
        trainer_cfg = plain.get("trainer")
        return trainer_cfg if isinstance(trainer_cfg, Mapping) else None
    trainer_attr = getattr(config, "trainer", None)
    plain_trainer = _to_plain(trainer_attr)
    return plain_trainer if isinstance(plain_trainer, Mapping) else None


class KeepModelSnapshots(CheckpointCallback):
    """Retain all model snapshots while keeping full recovery state at latest and preserved updates."""

    def __init__(
        self,
        config: Any = None,
        *,
        world_size: int | None = None,
        preserve_optimizer_at: Iterable[int] | None = None,
    ) -> None:
        super().__init__(config=config)
        self.world_size = world_size
        if preserve_optimizer_at is not None:
            self.preserve_optimizer_at = tuple(sorted(_normalize_preserve_updates(preserve_optimizer_at)))
        else:
            trainer_cfg = _extract_trainer_cfg(config)
            configured = trainer_cfg.get("preserve_optimizer_at") if trainer_cfg is not None else None
            self.preserve_optimizer_at = tuple(sorted(_normalize_preserve_updates(configured)))

    def on_save(
        self,
        trainer: Any,
        global_step: int,
        checkpoint_dir: str,
        async_save: bool = False,
        **kwargs: Any,
    ) -> None:
        if async_save:
            raise ValueError("Model snapshot retention requires synchronous checkpoints")
        trainer_cfg = _extract_trainer_cfg(getattr(trainer, "config", None)) or _extract_trainer_cfg(self.config)
        reuse_control = trainer_cfg.get("reuse_control") if trainer_cfg is not None else None
        preserve = self.preserve_optimizer_at
        if not preserve and trainer_cfg is not None and trainer_cfg.get("preserve_optimizer_at"):
            preserve = tuple(sorted(_normalize_preserve_updates(trainer_cfg["preserve_optimizer_at"])))
        retain_model_snapshots(
            Path(checkpoint_dir),
            global_step,
            world_size=self.world_size,
            require_reuse_control=reuse_control is not None,
            preserve_optimizer_at=preserve,
        )
