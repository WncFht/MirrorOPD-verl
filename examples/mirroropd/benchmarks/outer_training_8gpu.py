# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone shared-pool 8-GPU outer-loop timing benchmark; dry runs never start the trainer."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.assets.registry import available_model
from examples.mirroropd.launchers.policy import REWARD_FUNC_NAME, REWARD_PKG_PATH
from examples.mirroropd.launchers.runtime import resolve_python

ROLLOUT_MODEL_RESOLVER = "examples.mirroropd.assets.registry.rollout_model_path"

PROFILES: dict[str, tuple[str, str, str, bool, str, int, int]] = {
    "rprox_legacy_tii": ("rprox_renyi", "streaming", "vllm_aligned", True, "auto", 0, 32768),
    "rprox_opt_tii": ("rprox_renyi", "precompute", "vllm_aligned", True, "least_inflight", 4294967296, 32768),
    "rprox_opt_native": ("rprox_renyi", "precompute", "native", False, "least_inflight", 4294967296, 65536),
    "rkl_opt_tii": ("mirror", "precompute_fused", "vllm_aligned", True, "least_inflight", 4294967296, 32768),
    "rkl_opt_native": ("mirror", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    "rprox_opt_native_fast": ("rprox_renyi", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    "rkl_opt_native_fast": ("mirror", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    "fkl_opt_native": ("full_forward_kl", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    "sampled_opt_native": ("mirror", "streaming", "native", False, "least_inflight", 0, 65536),
    "sampled_opt_behavior": ("mirror", "streaming", "native", False, "least_inflight", 0, 65536),
    "sampled_opt_anchor": ("mirror", "streaming", "native", False, "least_inflight", 0, 65536),
}
NATIVE_FAST_PROFILES = frozenset(("rprox_opt_native_fast", "rkl_opt_native_fast", "fkl_opt_native"))


def default_train_file() -> Path:
    """Resolve the default training dataset under ``paths.data_root()``."""
    return paths.data_root() / "math/DAPO/train.parquet"


def default_val_file() -> Path:
    """Resolve the default validation dataset under ``paths.data_root()``."""
    return paths.data_root() / "math/MATH-500/test.parquet"


def safe_output(
    path: str | os.PathLike[str],
    *,
    allowed_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Validate benchmark output directory; rejects ``/tmp`` unless explicitly scoped via ``allowed_root``."""
    resolved = Path(path).expanduser().resolve()
    if allowed_root is not None:
        root = Path(allowed_root).expanduser().resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Output {resolved} must be inside allowed_root {root}")
        return resolved
    if resolved.is_relative_to(Path("/tmp").resolve()):
        raise ValueError("Output must be outside the system temporary directory")
    return resolved


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=sorted(PROFILES), required=True)
    p.add_argument("--outers", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--reuse", type=int, default=16)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-file", type=Path, default=None, help="Explicit training parquet file override")
    p.add_argument("--val-file", type=Path, default=None, help="Explicit validation parquet file override")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--disable-heldout", action="store_true", default=True)
    p.add_argument("--archive-rollout", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--token-budget", type=int, help="Candidate actor/inference packing cap; requires GPU memory validation"
    )
    p.add_argument("--behavior-logprob", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--mirror-eta", type=float, help="MDPO eta; below one prepares a proximal anchor")
    p.add_argument("--mirror-kappa", type=float, default=0.0)
    p.add_argument(
        "--rprox-lambda", type=float, default=None, help="Robust-prox anchor coefficient; zero disables anchor"
    )
    p.add_argument("--fused-backend", choices=("none", "torch", "triton", "liger"), default="none")
    p.add_argument("--use-liger", action="store_true", help="Independent transformer operator patches")
    p.add_argument("--torch-compile", action="store_true", help="Compile unfused entropy helper only")
    p.add_argument("--timeline", action="store_true", help="Local JSONL host spans; no CUDA synchronization")
    p.add_argument("--torch-profile", action="store_true", help="Rank 0 CUDA trace of first outer")
    return p


def hydra_value(value: Any) -> str:
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{hydra_value(v)}" for k, v in value.items()) + "}"
    return json.dumps(value, separators=(",", ":"))


def _build_ld_library_path(python_exe: Path) -> str:
    entries: list[str] = []
    compat_dir = python_exe.parent.parent / "cuda-compat/usr/local/cuda-13.0/compat"
    if compat_dir.is_dir():
        entries.append(str(compat_dir))
    entries.extend(["/usr/local/nvidia/lib", "/usr/local/nvidia/lib64"])
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    if existing:
        entries.append(existing)
    return ":".join(part for part in entries if part)


def build_plan(
    args: argparse.Namespace,
    *,
    allowed_output_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    if min(args.outers, args.batch_size, args.reuse) < 1 or not math.isfinite(args.lr) or args.lr < 0:
        raise ValueError("Budgets must be positive and learning rate finite and nonnegative")
    gpus = args.gpus.split(",")
    if len(gpus) != 8 or len(set(gpus)) != 8 or not all(g.isdecimal() for g in gpus):
        raise ValueError("Select exactly eight distinct GPU indices")

    loss, backend, forward, deterministic, routing, cache, token_budget = PROFILES[args.profile]
    sampled = args.profile.startswith("sampled_")
    token_budget = args.token_budget if args.token_budget is not None else token_budget
    eta = args.mirror_eta if args.mirror_eta is not None else (0.3 if args.profile == "sampled_opt_anchor" else 1.0)
    behavior = args.behavior_logprob if args.behavior_logprob is not None else (sampled or deterministic)
    if token_budget < 1:
        raise ValueError("Token budget must be positive")
    if (
        not math.isfinite(eta)
        or not 0 < eta <= 1
        or not math.isfinite(args.mirror_kappa)
        or not 0 <= args.mirror_kappa <= 1
    ):
        raise ValueError("Mirror requires eta in (0,1] and kappa in [0,1]")
    if loss != "mirror" and (args.mirror_eta is not None or args.mirror_kappa != 0):
        raise ValueError("Mirror controls require an MDPO profile")
    if sampled and not behavior:
        raise ValueError("Sampled MDPO/token_is requires generation-time behavior log-probabilities")
    if args.fused_backend != "none" and not sampled:
        raise ValueError("Fused PPO forward is only supported by sampled benchmark profiles")
    if args.rprox_lambda is not None and (
        loss != "rprox_renyi" or not math.isfinite(args.rprox_lambda) or args.rprox_lambda < 0
    ):
        raise ValueError("rprox-lambda requires a robust-prox profile and a finite nonnegative value")

    output = safe_output(args.output, allowed_root=allowed_output_root)
    python_path = resolve_python()
    python = str(python_path)
    train_file = (
        Path(args.train_file).expanduser().resolve()
        if getattr(args, "train_file", None) is not None
        else default_train_file()
    )
    val_file = (
        Path(args.val_file).expanduser().resolve()
        if getattr(args, "val_file", None) is not None
        else default_val_file()
    )

    ray_dir = f"/dev/shm/ray-bench-{args.profile}"
    short_tmp = (
        f"/dev/shm/m-tr-{args.profile}"
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)
        else str(output / "temporary")
    )
    env = {
        "CUDA_VISIBLE_DEVICES": args.gpus,
        "PYTHONPATH": str(paths.REPO_ROOT),
        "PYTHONUNBUFFERED": "1",
        "TMPDIR": short_tmp,
        "TMP": short_tmp,
        "TEMP": short_tmp,
        "RAY_TMPDIR": ray_dir,
        "MIRROROPD_HIDDEN_CACHE_MAX_BYTES": str(cache),
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_PLUGINS": "",
        "RAY_enable_worker_prestart": "0",
        "RAY_prestart_worker_first_driver": "0",
        "TRITON_CACHE_DIR": str(output / "cache/triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(output / "cache/inductor"),
        "VLLM_CACHE_ROOT": str(output / "cache/vllm"),
        "LD_LIBRARY_PATH": _build_ld_library_path(python_path),
    }
    if args.timeline:
        env["VERL_E2E_TIMELINE_DIR"] = str(output / "timeline")

    overrides: dict[str, Any] = {
        "data.train_files": [str(train_file)],
        "data.val_files": [str(val_file)],
        "data.train_batch_size": args.batch_size,
        "data.max_prompt_length": 4096,
        "data.max_response_length": 16384,
        "data.filter_overlong_prompts": True,
        "data.filter_overlong_prompts_workers": 4,
        "data.truncation": "error",
        "data.shuffle": True,
        "data.seed": 42,
        "data.dataloader_num_workers": 0,
        "data.continuous_token.model_family": "qwen3",
        "data.apply_chat_template_kwargs": {"enable_thinking": False},
        "data.cache_dir": str(output / "cache/data"),
        "actor_rollout_ref.model.path": str(available_model("Qwen3-1.7B")),
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.model.use_fused_kernels": args.fused_backend != "none",
        "actor_rollout_ref.model.fused_kernel_options.impl_backend": (
            args.fused_backend if args.fused_backend != "none" else "triton"
        ),
        "actor_rollout_ref.model.use_liger": args.use_liger,
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.actor.strategy": "fsdp2",
        "actor_rollout_ref.actor.use_torch_compile": args.torch_compile,
        "actor_rollout_ref.actor.fsdp_config.use_torch_compile": args.torch_compile,
        "actor_rollout_ref.actor.calculate_entropy": False,
        "actor_rollout_ref.actor.calculate_sum_pi_squared": False,
        "actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering": False,
        "actor_rollout_ref.actor.use_dynamic_bsz": True,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": token_budget,
        "actor_rollout_ref.actor.ppo_mini_batch_size": args.batch_size,
        "actor_rollout_ref.actor.ppo_epochs": args.reuse,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
        "actor_rollout_ref.actor.optim.lr": args.lr,
        "actor_rollout_ref.actor.optim.betas": [0.9, 0.999],
        "actor_rollout_ref.actor.optim.weight_decay": 0.01,
        "actor_rollout_ref.actor.optim.lr_scheduler_type": "constant",
        "actor_rollout_ref.actor.optim.clip_grad": 1.0,
        "actor_rollout_ref.actor.optim.override_optimizer_config": {"eps": 1e-8},
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.fsdp_config.param_offload": True,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": True,
        "actor_rollout_ref.actor.fsdp_config.forward_implementation": forward,
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
        "actor_rollout_ref.rollout.gpu_memory_utilization": 0.65,
        "actor_rollout_ref.rollout.max_num_seqs": 64,
        "actor_rollout_ref.rollout.max_num_batched_tokens": 16384,
        "actor_rollout_ref.rollout.max_model_len": 20480,
        "actor_rollout_ref.rollout.prompt_length": 4096,
        "actor_rollout_ref.rollout.response_length": 16384,
        "actor_rollout_ref.rollout.enforce_eager": False,
        "actor_rollout_ref.rollout.cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64],
        "actor_rollout_ref.rollout.n": 1,
        "actor_rollout_ref.rollout.temperature": 1.0,
        "actor_rollout_ref.rollout.top_p": 1.0,
        "actor_rollout_ref.rollout.top_k": -1,
        "actor_rollout_ref.rollout.seed": 42,
        "actor_rollout_ref.rollout.full_determinism": deterministic,
        "actor_rollout_ref.rollout.routing_policy": routing,
        "actor_rollout_ref.rollout.repetition_detection": {
            "min_pattern_size": 16,
            "max_pattern_size": 128,
            "min_count": 8,
        },
        "actor_rollout_ref.rollout.calculate_log_probs": behavior,
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz": True,
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu": token_budget,
        "actor_rollout_ref.rollout.engine_kwargs.vllm": (
            {
                "attention_config": {"backend": "TRITON_ATTN"},
                "hf_overrides": {"head_dtype": "float32"},
                "compilation_config": {"mode": 0, "cudagraph_mode": "FULL", "custom_ops": ["all"]},
            }
            if forward == "vllm_aligned"
            else {
                "attention_config": {"backend": "FLASH_ATTN"},
                "compilation_config": {"mode": 0, "cudagraph_mode": "FULL"},
            }
        ),
        "distillation.enabled": True,
        "distillation.execution_mode": "shared_sync",
        "distillation.nnodes": 0,
        "distillation.n_gpus_per_node": 0,
        "distillation.teacher_models.teacher_model.model_path": str(available_model("Qwen3-4B-Instruct-2507")),
        "distillation.shared_teacher.infer_max_token_len_per_gpu": 32768,
        "distillation.shared_teacher.model_dtype": "bfloat16",
        "distillation.shared_teacher.mixed_precision": {"param_dtype": "bfloat16", "reduce_dtype": "float32"},
        "distillation.distillation_loss.loss_mode": loss,
        "distillation.distillation_loss.mirror": (
            dict(
                objective="mdpo",
                estimator="sampled" if sampled else "full_vocab",
                kappa=args.mirror_kappa,
                eta=eta,
                diagnostics=False,
            )
            if loss == "mirror"
            else None
        ),
        "distillation.distillation_loss.full_vocab.backend": backend,
        "distillation.distillation_loss.full_vocab.token_chunk_size": (
            512 if args.profile in NATIVE_FAST_PROFILES else 256
        ),
        "distillation.distillation_loss.full_vocab.vocab_chunk_size": 8192,
        "distillation.distillation_loss.full_vocab.async_write": True,
        "distillation.distillation_loss.full_vocab.prefetch": True,
        "distillation.distillation_loss.rprox_alpha": 0.5,
        "distillation.distillation_loss.rprox_lambda": args.rprox_lambda if args.rprox_lambda is not None else 1.0,
        "distillation.distillation_loss.rprox_power": 1.0,
        "distillation.distillation_loss.rprox_eps": 0.1,
        "distillation.distillation_loss.rprox_decoupled": False,
        "distillation.distillation_loss.use_task_rewards": False,
        "distillation.distillation_loss.use_policy_gradient": sampled,
        "distillation.distillation_loss.policy_loss_mode": "token_is" if sampled else "vanilla",
        "algorithm.adv_estimator": "grpo",
        "algorithm.use_kl_in_reward": False,
        "algorithm.rollout_correction.bypass_mode": False,
        "algorithm.rollout_correction.rollout_is": None,
        "algorithm.rollout_correction.rollout_rs": None,
        "reward.custom_reward_function.path": REWARD_PKG_PATH,
        "reward.custom_reward_function.name": REWARD_FUNC_NAME,
        "reward.num_workers": 8,
        "reward.reward_manager.source": "register",
        "reward.reward_manager.name": "naive",
        "reward.reward_model.enable": False,
        "reward.reward_model.enable_resource_pool": False,
        "rollout_model_resolver": ROLLOUT_MODEL_RESOLVER,
        "trainer.use_v1": True,
        "trainer.v1.trainer_mode": "sync",
        "trainer.nnodes": 1,
        "trainer.n_gpus_per_node": 8,
        "trainer.total_epochs": 1,
        "trainer.total_training_steps": args.outers * args.reuse,
        "trainer.update_budget": dict(
            total=args.outers * args.reuse, eval_every=args.outers * args.reuse, save_every=args.outers * args.reuse
        ),
        "trainer.reuse_control": dict(mode="fixed", minimum=1),
        "trainer.save_freq": -1,
        "trainer.test_freq": -1,
        "trainer.val_before_train": False,
        "trainer.resume_mode": "disable",
        "trainer.logger": ["console"],
        "trainer.project_name": "infra-benchmark",
        "trainer.experiment_name": args.profile,
        "trainer.default_local_dir": str(output / "checkpoints"),
        "trainer.evaluation": None,
        "trainer.rollout_data_dir": str(output / "rollouts") if args.archive_rollout else None,
        "hydra.run.dir": str(output / "hydra"),
        "ray_kwargs.ray_init.num_cpus": 64,
        "ray_kwargs.ray_init.object_store_memory": 8589934592,
        "ray_kwargs.ray_init._temp_dir": ray_dir,
        "ray_kwargs.ray_init.include_dashboard": False,
        "ray_kwargs.ray_init.runtime_env.py_executable": python,
        "ray_kwargs.ray_init.runtime_env.env_vars": env,
    }
    if args.torch_profile:
        overrides.update(
            {
                "global_profiler.tool": "torch",
                "global_profiler.steps": [1],
                "actor_rollout_ref.actor.profiler.enable": True,
                "actor_rollout_ref.actor.profiler.tool": "torch",
                "actor_rollout_ref.actor.profiler.ranks": [0],
                "actor_rollout_ref.actor.profiler.save_path": str(output / "torch-profile"),
                "actor_rollout_ref.actor.profiler.tool_config.torch.contents": ["cpu", "cuda"],
                "actor_rollout_ref.actor.profiler.tool_config.torch.schedule.active": 1,
            }
        )
    if forward == "vllm_aligned":
        overrides.update(
            {
                "actor_rollout_ref.model.use_liger": False,
                "actor_rollout_ref.model.lora_rank": 0,
                "actor_rollout_ref.model.mtp.enable": False,
                "actor_rollout_ref.actor.ulysses_sequence_parallel_size": 1,
                "actor_rollout_ref.actor.fsdp_config.strategy": "fsdp2",
                "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size": 1,
                "actor_rollout_ref.actor.fsdp_config.forward_precision": "bf16",
                "actor_rollout_ref.actor.fsdp_config.model_dtype": "fp32",
                "actor_rollout_ref.actor.fsdp_config.mixed_precision": {
                    "param_dtype": "bfloat16",
                    "reduce_dtype": "float32",
                    "buffer_dtype": "float32",
                },
                "actor_rollout_ref.actor.fsdp_config.pad_to_length": False,
                "actor_rollout_ref.actor.fsdp_config.qat.enable": False,
                "actor_rollout_ref.rollout.dtype": "bfloat16",
                "actor_rollout_ref.rollout.repetition_penalty": 1.0,
                "actor_rollout_ref.rollout.quantization": None,
            }
        )

    command = [python, "-m", "verl.trainer.main_ppo", *[f"++{k}={hydra_value(v)}" for k, v in overrides.items()]]
    return dict(
        command=command,
        shell_command=shlex.join(command),
        env=env,
        unset_env=["RAY_ADDRESS"],
        overrides=overrides,
    )


def parse_trainer_log(text: str) -> dict[str, Any]:
    """Read only completed outer records, retaining all raw and canonical timers."""
    rows: dict[int, dict[str, Any]] = {}
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    for line in text.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        values = {k: float(v) for k, v in re.findall(rf"([\w/.-]+):\s*({number})(?=\s|$)", line)}
        timers = {k: v for k, v in values.items() if k.startswith(("timing_s/", "perf/timing/"))}
        if not any(k in timers for k in ("timing_s/step", "perf/timing/outer_step_seconds")):
            continue
        outer = values.get("step/outer", values.get("training/global_step", values.get("step")))
        if outer is not None and outer >= 1:
            rows[int(outer)] = dict(outer=int(outer), metrics=timers)
    first, second = (rows.get(i, {}).get("metrics", {}) for i in (1, 2))
    comparison = {
        k: dict(outer_1_seconds=first[k], outer_2_seconds=second[k], outer_2_over_outer_1=second[k] / first[k])
        for k in sorted(first.keys() & second.keys())
        if first[k] > 0
    }
    return dict(outers=[rows[i] for i in sorted(rows)], outer_1_vs_outer_2=comparison)


def main(
    argv: Sequence[str] | None = None,
    *,
    allowed_output_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    args = parser().parse_args(argv)
    output = safe_output(args.output, allowed_root=allowed_output_root)
    args.output = output
    plan = build_plan(args, allowed_output_root=allowed_output_root)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return plan
    output.mkdir(parents=True, exist_ok=False)
    Path(plan["env"]["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    (output / "launch.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.pop("RAY_ADDRESS", None)
    env.update(plan["env"])
    start = time.monotonic()
    with (output / "trainer.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(plan["command"], env=env, cwd=paths.REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
    summary = parse_trainer_log((output / "trainer.log").read_text(encoding="utf-8"))
    summary.update(profile=args.profile, returncode=result.returncode, wall_seconds=time.monotonic() - start)
    summary["complete"] = len(summary["outers"]) == args.outers and result.returncode == 0
    (output / "benchmark-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if result.returncode or not summary["complete"]:
        sys.exit(result.returncode or 1)
    return summary


if __name__ == "__main__":
    main()
