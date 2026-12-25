# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline FSDP2 full-vocabulary / sampled-token distillation trainer.

Reuses MirrorOPD mainline primitives:
- ``verl.models.transformers.full_vocab.install_full_vocab_adapter``
- ``verl.trainer.distillation.{forward_vocab,reverse_vocab}``
- ``verl.utils.fsdp_utils.apply_fsdp2``
- ``verl.workers.config.optimizer.build_optimizer``
- ``examples.mirroropd.paths.{file_sha256,load_swanlab_key,write_json_atomic}``
- ``examples.mirroropd.launchers.train.verify_swanlab_receipt``

Pure-stdlib at module import time (passes ``python3 -S``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import tempfile
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from examples.mirroropd import paths
from examples.mirroropd.launchers import offline_data

if TYPE_CHECKING:
    import torch


def _dist_ready() -> bool:
    import torch.distributed as dist

    return dist.is_available() and dist.is_initialized()


def _rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if _dist_ready() else 0


def _world_size() -> int:
    import torch.distributed as dist

    return dist.get_world_size() if _dist_ready() else 1


def _init_distributed() -> tuple[int, int, int, torch.device]:
    import torch
    import torch.distributed as dist

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        backend = "nccl" if use_cuda else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        return rank, world_size, local_rank, device
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    return 0, 1, 0, device


def build_packed_inputs(
    records: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    pad_token_id: int,
    packed: bool,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Construct model inputs and flat indices of valid response prediction positions."""
    import torch

    if not records:
        ids = torch.tensor([[pad_token_id]], dtype=torch.long, device=device)
        pos = torch.tensor([[0]], dtype=torch.long, device=device)
        if packed:
            return {"input_ids": ids, "position_ids": pos}, torch.empty(0, dtype=torch.long, device=device)
        mask = torch.tensor([[1]], dtype=torch.long, device=device)
        return {"input_ids": ids, "attention_mask": mask, "position_ids": pos}, torch.empty(
            0, dtype=torch.long, device=device
        )

    if packed:
        flat_ids: list[int] = []
        flat_pos: list[int] = []
        pred_indices: list[int] = []
        offset = 0
        for rec in records:
            p_ids = rec["prompt_ids"]
            r_ids = rec["response_ids"]
            r_mask = rec["response_mask"]
            seq = p_ids + r_ids
            p_len = len(p_ids)
            flat_ids.extend(seq)
            flat_pos.extend(range(len(seq)))
            for j, m in enumerate(r_mask):
                if m:
                    pred_indices.append(offset + p_len - 1 + j)
            offset += len(seq)
        inputs = {
            "input_ids": torch.tensor([flat_ids], dtype=torch.long, device=device),
            "position_ids": torch.tensor([flat_pos], dtype=torch.long, device=device),
        }
        return inputs, torch.tensor(pred_indices, dtype=torch.long, device=device)

    seqs = [rec["prompt_ids"] + rec["response_ids"] for rec in records]
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    pos_ids = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    pred_indices = []
    for row_idx, (rec, seq) in enumerate(zip(records, seqs, strict=True)):
        seq_len = len(seq)
        input_ids[row_idx, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
        attn_mask[row_idx, :seq_len] = 1
        pos_ids[row_idx, :seq_len] = torch.arange(seq_len, dtype=torch.long, device=device)
        p_len = len(rec["prompt_ids"])
        for j, m in enumerate(rec["response_mask"]):
            if m:
                pred_indices.append(row_idx * max_len + p_len - 1 + j)
    inputs = {"input_ids": input_ids, "attention_mask": attn_mask, "position_ids": pos_ids}
    return inputs, torch.tensor(pred_indices, dtype=torch.long, device=device)


def _select_hidden(last_hidden: torch.Tensor, pred_indices: torch.Tensor) -> torch.Tensor:
    flat = last_hidden.reshape(-1, last_hidden.shape[-1])
    if len(pred_indices) == 0:
        return flat[:0]
    return flat.index_select(0, pred_indices)


def _select_target_ids(input_ids: torch.Tensor, pred_indices: torch.Tensor) -> torch.Tensor:
    flat = input_ids.reshape(-1)
    if len(pred_indices) == 0:
        return flat[:0]
    return flat.index_select(0, pred_indices + 1)


def compute_microbatch_loss(
    student: torch.nn.Module,
    teacher_backbone: torch.nn.Module,
    teacher_head_weight: torch.Tensor,
    model_inputs: dict[str, torch.Tensor],
    pred_indices: torch.Tensor,
    *,
    loss_scale: float,
    backend: str,
    loss_type: str = "fkl",
    token_chunk: int = 512,
    use_autocast_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Run frozen teacher hidden extraction + student distillation forward (fkl / rkl / sampled_rkl).

    Returns ``(scaled_loss, diag_vec, teacher_seconds)`` with zero host sync inside the loop.
    """
    import torch

    from verl.trainer.distillation.forward_vocab import full_forward_kl_result
    from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result, sampled_reverse_kl_result

    if loss_type not in {"fkl", "rkl", "sampled_rkl"}:
        raise ValueError(f"Unsupported loss_type={loss_type!r}; expected 'fkl', 'rkl', or 'sampled_rkl'")

    device = model_inputs["input_ids"].device
    t_start = time.monotonic()
    with torch.no_grad():
        teacher_out = teacher_backbone(**model_inputs, use_cache=False, return_dict=True)
        ht = _select_hidden(teacher_out.last_hidden_state, pred_indices).detach()
    teacher_seconds = time.monotonic() - t_start

    diag_vec = torch.zeros(4, dtype=torch.float64, device=device)

    def _on_student_hidden(last_hidden: torch.Tensor, head: torch.nn.Module) -> torch.Tensor:
        hs = _select_hidden(last_hidden, pred_indices)
        target_ids = _select_target_ids(model_inputs["input_ids"], pred_indices) if loss_type == "sampled_rkl" else None

        def _compute(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            with torch.autocast(device_type=h.device.type, enabled=False):
                if loss_type == "rkl":
                    res = full_reverse_kl_result(
                        h,
                        w.to(h.dtype),
                        ht.to(h.dtype),
                        teacher_head_weight.to(h.dtype),
                        backend=backend,
                        token_chunk=token_chunk,
                    )
                elif loss_type == "sampled_rkl":
                    assert target_ids is not None
                    res = sampled_reverse_kl_result(
                        h,
                        w.to(h.dtype),
                        ht.to(h.dtype),
                        teacher_head_weight.to(h.dtype),
                        target_ids,
                        backend=backend,
                        token_chunk=token_chunk,
                    )
                else:
                    res = full_forward_kl_result(
                        h,
                        w.to(h.dtype),
                        ht.to(h.dtype),
                        teacher_head_weight.to(h.dtype),
                        backend=backend,
                        token_chunk=token_chunk,
                        teacher_support="equal",
                    )
            if res.objective_rows is not None and len(res.objective_rows):
                if loss_type == "rkl":
                    diag_vec[1] = res.objective_rows.detach().double().sum()
                elif loss_type == "sampled_rkl":
                    diag_vec[0] = res.objective_rows.detach().double().sum()
                    diag_vec[1] = res.token_diagnostics["k1_rkl"].detach().double().sum()
                    diag_vec[2] = res.token_diagnostics["pos_adv"].detach().double().sum()
                else:
                    diag_vec[0] = res.objective_rows.detach().double().sum()
                    diag_vec[1] = res.token_diagnostics["full_kl"].detach().double().sum()
                    diag_vec[2] = res.token_diagnostics["student_entropy"].detach().double().sum()
                    diag_vec[3] = res.token_diagnostics["teacher_entropy"].detach().double().sum()
            return res.loss_sum * loss_scale

        return head(hs, full_vocab_callback=_compute)

    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_autocast_bf16 else nullcontext()
    with amp_ctx:
        scaled_loss = student(**model_inputs, use_cache=False, full_vocab_callback=_on_student_hidden)
    return scaled_loss, diag_vec, teacher_seconds


def _wrap_fsdp2(
    model: torch.nn.Module,
    *,
    bf16_mixed: bool = True,
    reshard_after_forward: bool = False,
    forward_prefetch: bool = False,
) -> torch.nn.Module:
    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from verl.utils.fsdp_utils import apply_fsdp2

    mp = (
        MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        if bf16_mixed and torch.cuda.is_available()
        else None
    )
    layers = getattr(model, "layers", None)
    if layers is None:
        layers = getattr(getattr(model, "model", None), "layers", None)
    wrap_cfg: dict[str, Any] = {"forward_prefetch": forward_prefetch}
    if layers:
        wrap_cfg["wrap_policy"] = {"transformer_layer_cls_to_wrap": sorted({type(layer).__name__ for layer in layers})}
    apply_fsdp2(
        model,
        {"mp_policy": mp, "reshard_after_forward": reshard_after_forward},
        wrap_cfg,
    )
    return model


def save_hf_checkpoint(
    student: torch.nn.Module,
    tokenizer: Any,
    output_dir: Path,
    step: int,
    *,
    use_fsdp2: bool,
) -> Path:
    """Export an evaluation-ready BF16 HF checkpoint (handles tied embeddings cleanly)."""
    import torch
    import torch.distributed as dist

    ckpt_root = output_dir / "ckpts" / f"u{step}"
    hf_dir = ckpt_root / "hf"
    if use_fsdp2 and _dist_ready():
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        state_dict = get_model_state_dict(
            student,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
    else:
        state_dict = {k: v.detach().cpu() for k, v in student.state_dict().items()}

    if _rank() == 0:
        ckpt_root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".hf.", dir=ckpt_root))
        try:
            bf16_sd = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in state_dict.items()}
            if getattr(student.config, "tie_word_embeddings", False) and "model.embed_tokens.weight" in bf16_sd:
                bf16_sd.pop("lm_head.weight", None)
            student.save_pretrained(staging, state_dict=bf16_sd, safe_serialization=True)
            prev_torch_dtype = getattr(student.config, "torch_dtype", None)
            prev_dtype = getattr(student.config, "dtype", None)
            student.config.torch_dtype = torch.bfloat16
            student.config.dtype = torch.bfloat16
            try:
                student.config.save_pretrained(staging)
            finally:
                student.config.torch_dtype = prev_torch_dtype
                if prev_dtype is not None:
                    student.config.dtype = prev_dtype
            tokenizer.save_pretrained(staging)
            if hf_dir.exists():
                shutil.rmtree(hf_dir)
            staging.rename(hf_dir)
            paths.write_json_atomic(
                ckpt_root / "trainer_state.json", {"actor_optimizer_step": step, "format": "hf_bf16"}
            )
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
    if _dist_ready():
        dist.barrier()
    return hf_dir


def save_resume_state(
    student: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    output_dir: Path,
    step: int,
    *,
    use_fsdp2: bool,
    fingerprint: dict[str, Any] | None = None,
) -> Path:
    """Persist versioned resumable model+optimizer state and atomically flip latest_resume.json."""
    import torch
    import torch.distributed as dist

    ckpts_root = output_dir / "ckpts"
    resume_dir = ckpts_root / f"resume_u{step}"
    staging_dir = ckpts_root / f".resume_u{step}.staging"
    pointer_path = ckpts_root / "latest_resume.json"

    prev_resume_name: str | None = None
    if _rank() == 0:
        if pointer_path.is_file():
            prev_resume_name = json.loads(pointer_path.read_text(encoding="utf-8")).get("resume_dir")
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
    if _dist_ready():
        dist.barrier()

    if use_fsdp2 and _dist_ready():
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict

        model_sd, optim_sd = get_state_dict(student, optimizer)
        dcp.save({"model": model_sd, "optimizer": optim_sd}, checkpoint_id=str(staging_dir))
    elif _rank() == 0:
        torch.save({"model": student.state_dict(), "optimizer": optimizer.state_dict()}, staging_dir / "state.pt")

    if _dist_ready():
        dist.barrier()
    if _rank() == 0:
        if resume_dir.exists():
            shutil.rmtree(resume_dir)
        staging_dir.rename(resume_dir)
        paths.write_json_atomic(
            pointer_path,
            {
                "step": step,
                "resume_dir": resume_dir.name,
                "fingerprint": fingerprint or {},
            },
        )
        if prev_resume_name and prev_resume_name != resume_dir.name:
            old_dir = ckpts_root / prev_resume_name
            if old_dir.is_dir():
                shutil.rmtree(old_dir, ignore_errors=True)
    if _dist_ready():
        dist.barrier()
    return resume_dir


def load_resume_state(
    student: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    output_dir: Path,
    *,
    use_fsdp2: bool,
    expected_fingerprint: dict[str, Any] | None = None,
) -> int:
    """Restore model+optimizer state from atomic latest_resume.json and verify exact fingerprint."""
    import torch
    import torch.distributed as dist

    ckpts_root = output_dir / "ckpts"
    pointer_path = ckpts_root / "latest_resume.json"
    meta = json.loads(pointer_path.read_text(encoding="utf-8"))
    if expected_fingerprint is not None and meta.get("fingerprint") != expected_fingerprint:
        raise RuntimeError(
            f"Resume fingerprint mismatch in {pointer_path}: refusing to resume on different data/config.\n"
            f"Saved:    {meta.get('fingerprint')}\nExpected: {expected_fingerprint}"
        )
    step = int(meta["step"])
    resume_dir = ckpts_root / str(meta["resume_dir"])
    if use_fsdp2 and _dist_ready():
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

        model_sd, optim_sd = get_state_dict(student, optimizer)
        state = {"model": model_sd, "optimizer": optim_sd}
        dcp.load(state, checkpoint_id=str(resume_dir))
        set_state_dict(student, optimizer, model_state_dict=state["model"], optim_state_dict=state["optimizer"])
    else:
        payload = torch.load(resume_dir / "state.pt", map_location="cpu", weights_only=False)
        student.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
    if _dist_ready():
        dist.barrier()
    return step


def compute_scheduled_lr(
    step_idx: int,
    *,
    total_steps: int,
    schedule_start: int,
    lr: float,
    min_lr: float,
    lr_schedule: str,
) -> float:
    """Compute step LR anchored to fixed ``schedule_start`` (never reset by ``--resume``)."""
    if lr_schedule == "constant":
        return float(lr)
    schedule_total = max(int(total_steps) - int(schedule_start), 1)
    frac = min(1.0, max(0.0, float(step_idx - schedule_start - 1) / float(max(schedule_total - 1, 1))))
    if lr_schedule == "linear":
        return float(lr + (min_lr - lr) * frac)
    if lr_schedule == "cosine":
        return float(min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * frac)))
    raise ValueError(f"Unsupported lr_schedule={lr_schedule!r}")


def _parquet_sha256(parquet_path: Path) -> str | None:
    resolved = parquet_path.resolve()
    if not resolved.is_file():
        return None
    manifest = resolved.parent / "manifest.json"
    if manifest.is_file():
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            if (
                isinstance(meta, dict)
                and meta.get("parquet_path") == str(resolved)
                and isinstance(meta.get("parquet_sha256"), str)
                and meta["parquet_sha256"]
            ):
                return str(meta["parquet_sha256"])
        except (OSError, json.JSONDecodeError):
            pass
    return paths.file_sha256(resolved)


def build_resume_fingerprint(args: argparse.Namespace, num_rows: int) -> dict[str, Any]:
    """Bind all data, content hash, objective, schedule, and execution invariants to resume state."""
    pq_path = Path(args.trajectories_parquet).resolve()
    pq_sha = _parquet_sha256(pq_path)
    fp: dict[str, Any] = {
        "student_model": str(Path(args.student_model).resolve()),
        "teacher_model": str(Path(args.teacher_model).resolve()),
        "trajectories_parquet": str(pq_path),
        "num_rows": int(num_rows),
        "global_batch_size": int(args.global_batch_size),
        "max_token_len_per_gpu": int(args.max_token_len_per_gpu),
        "epochs": int(args.epochs),
        "max_steps": int(args.max_steps) if args.max_steps is not None else None,
        "shuffle_seed": int(args.shuffle_seed),
        "start_batch_idx": int(args.start_batch_idx),
        "loss": str(args.loss),
        "lr": float(args.lr),
        "lr_schedule": str(args.lr_schedule),
        "min_lr": float(args.min_lr),
        "weight_decay": float(args.weight_decay),
        "grad_clip": float(args.grad_clip),
        "backend": str(args.backend),
        "shard_teacher": bool(args.shard_teacher),
        "packed": not bool(args.no_packed),
    }
    if pq_sha is not None:
        fp["trajectories_parquet_sha256"] = pq_sha
    if args.embedding_eps is not None:
        fp["embedding_eps"] = float(args.embedding_eps)
    return fp


def build_step_metrics_row(
    *,
    step_idx: int,
    batch_size: int,
    valid_tokens: int,
    microbatches: int,
    dummy_mbs_rank0: int,
    loss_type: str,
    sum_fkl: float,
    sum_rkl: float,
    sum_sent: float,
    sum_tent: float,
    grad_norm: float,
    lr: float,
    step_seconds: float,
    teacher_seconds: float,
    optim_seconds: float,
    cum_tokens: int,
    e2e_seconds: float,
    peak_mem_gib: float,
    peak_reserved_gib: float,
    sum_pos_adv: float | None = None,
    sum_sampled_surrogate: float | None = None,
) -> dict[str, Any]:
    """Build per-step metrics row without falsifying unavailable objective fields as 0.0."""
    is_fkl = loss_type == "fkl"
    row: dict[str, Any] = {
        "step": int(step_idx),
        "batch_size": int(batch_size),
        "valid_tokens": int(valid_tokens),
        "microbatches": int(microbatches),
        "dummy_mbs_rank0": int(dummy_mbs_rank0),
        "train_fkl": (sum_fkl / valid_tokens) if is_fkl else None,
        "train_rkl_diag": sum_rkl / valid_tokens,
        "student_entropy": (sum_sent / valid_tokens) if is_fkl else None,
        "teacher_entropy": (sum_tent / valid_tokens) if is_fkl else None,
        "grad_norm": float(grad_norm),
        "lr": float(lr),
        "step_seconds": float(step_seconds),
        "teacher_seconds": float(teacher_seconds),
        "optim_seconds": float(optim_seconds),
        "tokens_per_second": valid_tokens / step_seconds,
        "e2e_tokens_per_second": cum_tokens / e2e_seconds,
        "peak_mem_gib": float(peak_mem_gib),
        "peak_reserved_gib": float(peak_reserved_gib),
    }
    if loss_type == "sampled_rkl":
        row["sampled_k1_logratio"] = sum_rkl / valid_tokens
        row["sampled_pos_adv_frac"] = (sum_pos_adv / valid_tokens) if sum_pos_adv is not None else None
        row["sampled_surrogate_loss"] = (
            (sum_sampled_surrogate / valid_tokens) if sum_sampled_surrogate is not None else None
        )
    return row


def resolve_save_steps(
    total_steps: int,
    save_every: int,
    explicit_steps: Sequence[int] | None,
    *,
    start_batch_idx: int = 0,
) -> set[int]:
    if start_batch_idx < 0:
        raise ValueError(f"start_batch_idx must be >= 0, got {start_batch_idx}")
    if total_steps <= start_batch_idx:
        raise ValueError(
            f"start_batch_idx ({start_batch_idx}) >= total_steps ({total_steps}); "
            "remember --max-steps caps the total batch index before skipping."
        )
    steps: set[int] = set()
    if explicit_steps:
        for raw in explicit_steps:
            val = int(raw)
            if val <= start_batch_idx or val > total_steps:
                raise ValueError(f"Explicit save step {val} out of valid range ({start_batch_idx}, {total_steps}]")
            steps.add(val)
        if total_steps >= 1:
            steps.add(total_steps)
    elif save_every > 0:
        steps.update(s for s in range(save_every, total_steps + 1, save_every) if s > start_batch_idx)
        if total_steps >= 1:
            steps.add(total_steps)
    return steps


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline FSDP2 full-vocab / sampled-token distillation trainer.")
    p.add_argument("--student-model", required=True)
    p.add_argument("--teacher-model", required=True)
    p.add_argument("--trajectories-parquet", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--global-batch-size", type=int, default=64)
    p.add_argument("--max-token-len-per-gpu", type=int, default=65536)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--shuffle-seed", type=int, default=42)
    p.add_argument("--loss", choices=("fkl", "rkl", "sampled_rkl"), default="fkl")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--lr-schedule", choices=("constant", "linear", "cosine"), default="constant")
    p.add_argument("--min-lr", type=float, default=0.0)
    p.add_argument("--start-batch-idx", type=int, default=0)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--embedding-eps", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--token-chunk-size", type=int, default=1024)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--backend", choices=("auto", "precompute_fused", "precompute", "dense"), default="auto")
    p.add_argument("--allow-dense-cuda", action="store_true")
    p.add_argument("--shard-teacher", action="store_true")
    p.add_argument("--save-every", type=int, default=160)
    p.add_argument("--save-steps", type=int, nargs="*", default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--no-packed", action="store_true")
    p.add_argument("--formal", action="store_true")
    p.add_argument("--tmp", action="store_true")
    p.add_argument("--swanlab-project", default=None)
    p.add_argument("--swanlab-name", default=None)
    return p.parse_args(argv)


def verify_and_write_swanlab_receipt(
    swanlab_run: Any,
    *,
    uploaded_rows: int,
    receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Verify completed SwanLab cloud upload (aligned with ``verl.utils.tracking``) and write receipt."""
    url = getattr(swanlab_run, "url", None)
    parsed = urlparse(url) if isinstance(url, str) else None
    if parsed is None or parsed.scheme != "https" or not parsed.netloc or uploaded_rows <= 0:
        raise RuntimeError("SwanLab did not publish an online run with metrics")

    mode = getattr(swanlab_run, "mode", None)
    if mode is not None and str(mode) not in {"online", "cloud"}:
        raise RuntimeError(f"SwanLab formal run must use online/cloud mode, got {mode!r}")

    core = getattr(swanlab_run, "_core", None)
    if core is None or not hasattr(core, "get_operation_stats"):
        raise RuntimeError("SwanLab run missing upload telemetry (_core.get_operation_stats); online receipt withheld")

    response = core.get_operation_stats()
    stats = getattr(response, "stats", None)
    if (
        not getattr(response, "success", False)
        or stats is None
        or stats.total_records <= 0
        or stats.uploaded_records != stats.total_records
        or stats.uploaded_number != stats.total_number
        or stats.uploaded_size != stats.total_size
    ):
        raise RuntimeError("SwanLab upload did not complete; online receipt withheld")

    payload: dict[str, Any] = {
        "mode": "cloud",
        "url": url,
        "uploaded": True,
        "rows": int(uploaded_rows),
        "uploaded_records": int(stats.uploaded_records),
        "total_records": int(stats.total_records),
    }
    if receipt_path is not None:
        paths.write_json_atomic(receipt_path, payload)
    return payload


def build_adamw_optimizer(
    student: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float,
    eps: float = 1e-8,
    embedding_eps: float | None = None,
    fused: bool = False,
) -> torch.optim.Optimizer:
    """Build AdamW via mainline ``verl.workers.config.optimizer.build_optimizer`` with optional ``embedding_eps``."""
    from verl.workers.config.optimizer import FSDPOptimizerConfig, build_optimizer

    cfg = FSDPOptimizerConfig(
        optimizer="AdamW",
        optimizer_impl="torch.optim",
        lr=float(lr),
        betas=(0.9, 0.999),
        weight_decay=float(weight_decay),
        embedding_eps=float(embedding_eps) if embedding_eps is not None else None,
        override_optimizer_config={"eps": float(eps), "fused": bool(fused)},
    )
    opt = build_optimizer(student.parameters(), cfg, model=student)
    if embedding_eps is not None and len(opt.param_groups) != 2:
        raise RuntimeError(
            f"Expected both embedding and non-embedding trainable params when embedding_eps={embedding_eps}, "
            f"got {len(opt.param_groups)} param group(s)"
        )
    return opt


def validate_tracking_policy(args: argparse.Namespace) -> None:
    """Enforce explicit mutually exclusive ``--formal`` / ``--tmp`` tracking policy."""
    if args.formal and args.tmp:
        raise ValueError("--formal and --tmp are mutually exclusive")
    if not args.formal and not args.tmp:
        raise ValueError("Explicit tracking policy required: pass either --formal (with --swanlab-project) or --tmp")
    if args.tmp and args.swanlab_project:
        raise ValueError("--swanlab-project is forbidden in --tmp smoke/diagnostic runs")
    if args.formal and not args.swanlab_project:
        raise ValueError("--formal runs require --swanlab-project")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    validate_tracking_policy(args)

    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from verl.models.transformers.full_vocab import install_full_vocab_adapter

    rank, world_size, _, device = _init_distributed()
    random.seed(args.shuffle_seed + rank)
    torch.manual_seed(args.shuffle_seed + rank)

    use_cuda = device.type == "cuda"
    backend = ("precompute_fused" if use_cuda else "dense") if args.backend == "auto" else args.backend
    if use_cuda and backend == "dense" and not args.allow_dense_cuda:
        raise ValueError("Refusing dense full-vocab logits on CUDA without --allow-dense-cuda; use precompute_fused")

    if args.formal and rank == 0:
        os.environ["SWANLAB_API_KEY"] = paths.load_swanlab_key()
        os.environ["SWANLAB_MODE"] = "cloud"

    output_dir = Path(args.output_dir).expanduser().resolve()
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths.write_json_atomic(output_dir / "train_config.json", vars(args))
    if _dist_ready():
        dist.barrier()

    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    store = offline_data.TrajectoryStore(args.trajectories_parquet)
    use_packed = (not args.no_packed) and use_cuda
    attn_impl = "flash_attention_2" if use_packed else "sdpa"

    student = AutoModelForCausalLM.from_pretrained(
        args.student_model,
        dtype=torch.float32,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    )
    if not args.no_gradient_checkpointing:
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    install_full_vocab_adapter(student)

    teacher_dtype = torch.bfloat16 if use_cuda else torch.float32
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        dtype=teacher_dtype,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    )
    teacher.eval()
    teacher.requires_grad_(False)
    teacher_head_weight = teacher.lm_head.weight.detach().to(device=device, dtype=teacher_dtype).clone()
    teacher_backbone = teacher.model
    del teacher

    use_fsdp2 = use_cuda and world_size > 1
    if use_fsdp2:
        student = _wrap_fsdp2(student, bf16_mixed=True, reshard_after_forward=False, forward_prefetch=True)
        if args.shard_teacher:
            teacher_backbone = _wrap_fsdp2(
                teacher_backbone, bf16_mixed=True, reshard_after_forward=True, forward_prefetch=True
            )
        else:
            teacher_backbone = teacher_backbone.to(device)
    else:
        student = student.to(device)
        teacher_backbone = teacher_backbone.to(device)

    optimizer = build_adamw_optimizer(
        student,
        lr=args.lr,
        weight_decay=args.weight_decay,
        eps=1e-8,
        embedding_eps=args.embedding_eps,
        fused=use_cuda,
    )
    if args.embedding_eps is not None and rank == 0:
        n_emb = sum(p.numel() for p in optimizer.param_groups[1]["params"])
        print(
            f"[offline_train] AdamW embedding_eps={args.embedding_eps:g} on "
            f"{len(optimizer.param_groups[1]['params'])} embedding tensors ({n_emb:,} params)",
            flush=True,
        )

    resume_fingerprint = build_resume_fingerprint(args, len(store))
    start_step = 0
    pointer_path = output_dir / "ckpts" / "latest_resume.json"
    if args.resume and pointer_path.is_file():
        start_step = load_resume_state(
            student,
            optimizer,
            output_dir,
            use_fsdp2=use_fsdp2,
            expected_fingerprint=resume_fingerprint,
        )
        if rank == 0:
            print(f"[offline_train] Resumed from step {start_step} ({pointer_path})", flush=True)

    all_index_batches: list[list[int]] = []
    for ep in range(args.epochs):
        ep_seed = None if ep == 0 else args.shuffle_seed + ep
        all_index_batches.extend(
            offline_data.build_global_index_batches(
                len(store), global_batch_size=args.global_batch_size, shuffle_seed=ep_seed
            )
        )
    if args.max_steps is not None:
        all_index_batches = all_index_batches[: args.max_steps]

    total_steps = len(all_index_batches)
    save_steps = resolve_save_steps(
        total_steps, args.save_every, args.save_steps, start_batch_idx=int(args.start_batch_idx)
    )
    receipt_env = os.environ.get("MIRROROPD_RUN_RECEIPT", "").strip()
    swanlab_receipt_path = Path(receipt_env).expanduser() if receipt_env else (output_dir / "swanlab_receipt.json")
    if start_step > total_steps:
        if _dist_ready():
            dist.destroy_process_group()
        raise RuntimeError(f"Resume step {start_step} exceeds total_steps {total_steps}")
    if start_step == total_steps:
        if args.formal and not args.tmp:
            from examples.mirroropd.launchers import train as train_launcher

            try:
                train_launcher.verify_swanlab_receipt(swanlab_receipt_path)
            except RuntimeError as exc:
                if _dist_ready():
                    dist.destroy_process_group()
                raise RuntimeError(
                    f"Resumed completed formal run at step {start_step}/{total_steps} without verified "
                    f"SwanLab upload receipt: {exc}"
                ) from exc
        if rank == 0:
            print(
                f"[offline_train] Already completed through step {start_step}/{total_steps}; nothing to do.", flush=True
            )
        if _dist_ready():
            dist.destroy_process_group()
        return

    swanlab_run = None
    swanlab_uploaded_rows = 0
    if rank == 0 and args.swanlab_project:
        import swanlab

        api_key = os.environ.get("SWANLAB_API_KEY", "").strip()
        if api_key and hasattr(swanlab, "login"):
            swanlab.login(api_key)
        swanlab_run = swanlab.init(
            project=args.swanlab_project,
            experiment_name=args.swanlab_name,
            config=vars(args),
            mode="online",
            on_online_error="raise",
        )
        run_mode = getattr(swanlab_run, "mode", None)
        if run_mode not in {"online", "cloud"} or not getattr(swanlab_run, "url", None):
            raise RuntimeError("SwanLab online initialization failed to produce an online URL")

    metrics_path = output_dir / "metrics.jsonl"
    metrics_fp = metrics_path.open("a", encoding="utf-8") if rank == 0 else None
    use_single_gpu_autocast = use_cuda and not use_fsdp2
    run_error: BaseException | None = None

    try:
        try:
            student.train()
            run_started = time.monotonic()
            cum_tokens = 0
            schedule_start = int(args.start_batch_idx)
            resume_skip = max(start_step, schedule_start)
            for step_idx, global_indices in enumerate(all_index_batches, start=1):
                if step_idx <= resume_skip:
                    continue
                current_lr = compute_scheduled_lr(
                    step_idx,
                    total_steps=total_steps,
                    schedule_start=schedule_start,
                    lr=args.lr,
                    min_lr=args.min_lr,
                    lr_schedule=args.lr_schedule,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr
                t0 = time.monotonic()
                rank_idx_buckets = offline_data.partition_indices_lpt(global_indices, store.seq_lengths, world_size)
                my_records = [store.get_record(i) for i in rank_idx_buckets[rank]]
                my_mbs = offline_data.pack_rank_microbatches(
                    my_records, max_token_len_per_gpu=args.max_token_len_per_gpu, padded=(not use_packed)
                )
                real_mb_count = len(my_mbs)

                local_valid_tokens = sum(sum(r["response_mask"]) for r in my_records)
                if _dist_ready():
                    tok_tensor = torch.tensor([local_valid_tokens], dtype=torch.long, device=device)
                    dist.all_reduce(tok_tensor, op=dist.ReduceOp.SUM)
                    global_valid_tokens = int(tok_tensor.item())
                    mb_tensor = torch.tensor([real_mb_count], dtype=torch.long, device=device)
                    dist.all_reduce(mb_tensor, op=dist.ReduceOp.MAX)
                    max_mb = int(mb_tensor.item())
                else:
                    global_valid_tokens = local_valid_tokens
                    max_mb = real_mb_count

                if global_valid_tokens == 0 or max_mb == 0:
                    raise RuntimeError(f"Empty global batch at step {step_idx}; refusing to skip optimizer step")

                dummy_mbs = max_mb - real_mb_count
                while len(my_mbs) < max_mb:
                    my_mbs.append([])

                loss_scale = float(world_size) / float(global_valid_tokens)
                optimizer.zero_grad(set_to_none=True)
                diag_accum = torch.zeros(4, dtype=torch.float64, device=device)
                teacher_s = 0.0

                for mb_idx, mb_records in enumerate(my_mbs):
                    if use_fsdp2 and hasattr(student, "set_requires_gradient_sync"):
                        student.set_requires_gradient_sync(mb_idx == max_mb - 1)
                    model_inputs, pred_indices = build_packed_inputs(
                        mb_records, device=device, pad_token_id=pad_token_id, packed=use_packed
                    )
                    scaled_loss, diag_vec, t_sec = compute_microbatch_loss(
                        student,
                        teacher_backbone,
                        teacher_head_weight,
                        model_inputs,
                        pred_indices,
                        loss_scale=loss_scale,
                        backend=backend,
                        loss_type=args.loss,
                        token_chunk=args.token_chunk_size,
                        use_autocast_bf16=use_single_gpu_autocast,
                    )
                    teacher_s += t_sec
                    scaled_loss.backward()
                    diag_accum += diag_vec

                t_opt = time.monotonic()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip).item())
                if not torch.isfinite(torch.tensor(grad_norm)):
                    raise RuntimeError(f"Non-finite grad_norm={grad_norm} at step {step_idx}")
                optimizer.step()
                optim_s = time.monotonic() - t_opt

                if _dist_ready():
                    dist.all_reduce(diag_accum, op=dist.ReduceOp.SUM)
                sum_d0, sum_d1, sum_d2, sum_d3 = diag_accum.tolist()
                cum_tokens += global_valid_tokens

                dt = max(time.monotonic() - t0, 1e-6)
                e2e_dt = max(time.monotonic() - run_started, 1e-6)
                if use_cuda:
                    mem_t = torch.tensor(
                        [
                            torch.cuda.max_memory_allocated(device) / (1024**3),
                            torch.cuda.max_memory_reserved(device) / (1024**3),
                        ],
                        dtype=torch.float64,
                        device=device,
                    )
                    if _dist_ready():
                        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
                    peak_gib, peak_reserved_gib = mem_t.tolist()
                else:
                    peak_gib, peak_reserved_gib = 0.0, 0.0
                if rank == 0:
                    row = build_step_metrics_row(
                        step_idx=step_idx,
                        batch_size=len(global_indices),
                        valid_tokens=global_valid_tokens,
                        microbatches=max_mb,
                        dummy_mbs_rank0=dummy_mbs,
                        loss_type=args.loss,
                        sum_fkl=sum_d0 if args.loss == "fkl" else 0.0,
                        sum_rkl=sum_d1,
                        sum_sent=sum_d2 if args.loss == "fkl" else 0.0,
                        sum_tent=sum_d3 if args.loss == "fkl" else 0.0,
                        grad_norm=grad_norm,
                        lr=current_lr,
                        step_seconds=dt,
                        teacher_seconds=teacher_s,
                        optim_seconds=optim_s,
                        cum_tokens=cum_tokens,
                        e2e_seconds=e2e_dt,
                        peak_mem_gib=peak_gib,
                        peak_reserved_gib=peak_reserved_gib,
                        sum_pos_adv=sum_d2 if args.loss == "sampled_rkl" else None,
                        sum_sampled_surrogate=sum_d0 if args.loss == "sampled_rkl" else None,
                    )
                    assert metrics_fp is not None
                    metrics_fp.write(json.dumps(row) + "\n")
                    metrics_fp.flush()
                    if swanlab_run is not None:
                        swanlab_run.log({k: v for k, v in row.items() if v is not None}, step=step_idx)
                        swanlab_uploaded_rows += 1
                    if step_idx == 1 or step_idx % 10 == 0 or step_idx in save_steps:
                        if args.loss == "sampled_rkl":
                            pos_s = (
                                f"{row['sampled_pos_adv_frac']:.3f}"
                                if row.get("sampled_pos_adv_frac") is not None
                                else "n/a"
                            )
                            obj_s = f"pos_adv={pos_s}"
                        else:
                            fkl_s = "n/a" if row["train_fkl"] is None else f"{row['train_fkl']:.4f}"
                            obj_s = f"fkl={fkl_s}"
                        print(
                            f"[step {step_idx}/{total_steps}] {obj_s} "
                            f"rkl_diag={row['train_rkl_diag']:.4f} gnorm={grad_norm:.3f} "
                            f"mb={max_mb} toks={global_valid_tokens} ({row['tokens_per_second']:.0f} tok/s)",
                            flush=True,
                        )

                if step_idx in save_steps:
                    save_hf_checkpoint(student, tokenizer, output_dir, step_idx, use_fsdp2=use_fsdp2)
                    save_resume_state(
                        student,
                        optimizer,
                        output_dir,
                        step_idx,
                        use_fsdp2=use_fsdp2,
                        fingerprint=resume_fingerprint,
                    )
        except BaseException as exc:
            run_error = exc
            raise
        finally:
            if metrics_fp is not None:
                metrics_fp.close()
            if swanlab_run is not None:
                if run_error is not None:
                    swanlab_run.finish(state="crashed", error=str(run_error))
                else:
                    swanlab_run.finish()
                    if args.formal and not args.tmp:
                        verify_and_write_swanlab_receipt(
                            swanlab_run,
                            uploaded_rows=swanlab_uploaded_rows,
                            receipt_path=swanlab_receipt_path,
                        )
    finally:
        if _dist_ready():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
