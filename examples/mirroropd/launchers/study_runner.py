# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative multi-arm distillation study runner backed by mainline ``launchers.*`` primitives.

Eliminates per-study boilerplate for offline pool generation, offline FSDP2 distillation,
online OPD training, bootstrap DAG prepending, tiered BF16 evaluation, and HQ submission.
Pure-stdlib at module import time (passes ``python3 -S``).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.assets import registry
from examples.mirroropd.launchers import offline_data, policy

OFFLINE_POOL_MODULE = "examples.mirroropd.launchers.offline_pool"
OFFLINE_TRAIN_MODULE = "examples.mirroropd.launchers.offline_train"


@dataclass(frozen=True)
class PoolSpec:
    source: str
    model_alias: str
    output_subdir: str
    samples_per_prompt: int = 2
    max_prompt_tokens: int = 2048
    max_response_tokens: int = 16384
    enable_thinking: bool = False
    generation_prompt_suffix_ids: tuple[int, ...] = ()
    stop_token_ids: tuple[int, ...] = policy.STOP_TOKEN_IDS
    repetition_detection: Mapping[str, int] | None = field(
        default_factory=lambda: {"min_pattern_size": 16, "max_pattern_size": 128, "min_count": 8}
    )
    epoch_stratified_shuffle: bool = True
    tensor_parallel_size: int = 1
    max_num_seqs: int = 128
    request_window: int = 256
    max_num_batched_tokens: int = 32768
    gpu_memory_utilization: float = 0.94
    compilation_mode: int = 0
    kv_cache_dtype: str = "auto"
    base_seed: int = 42
    shuffle_seed: int = 42
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    expected_parquet_sha256: str = offline_data.CLEANED_DAPO_TRAIN_SHA256
    expected_prompts: int = offline_data.CLEANED_DAPO_NUM_QUESTIONS
    priority: int = 98


@dataclass(frozen=True)
class OfflineArmSpec:
    key: str
    exp_name: str
    source: str
    loss: str  # "rkl" | "fkl" | "sampled_rkl"
    lr: float
    priority: int
    description: str
    parent_online_key: str | None = None
    parent_offline_key: str | None = None
    switch_step: int | None = None
    start_batch_idx: int = 0
    max_steps: int = 220
    save_steps: tuple[int, ...] = ()
    ood_steps: tuple[int, ...] = ()
    default_include_eval: bool = True


@dataclass(frozen=True)
class OnlineArmSpec:
    key: str
    exp_name: str
    short_tag: str
    description: str
    objective_kind: str = "rkl"  # "rkl" | "fkl" | "term_rkl"
    init_model_path: str | Callable[[], Path] | None = None
    parent_offline_key: str | None = None
    parent_online_key: str | None = None
    switch_step: int | None = None
    total_updates: int = 48
    total_epochs: int | None = None
    save_steps: tuple[int, ...] = (16, 32, 48)
    ppo_epochs: int = 1
    batch_size: int | None = None
    lr: float | None = None
    data_seed: int = 42
    priority: int = 0
    default_include_eval: bool = True
    milestone_steps: tuple[int, ...] = ()


@dataclass(frozen=True)
class StudySpec:
    name: str
    description: str
    student_model_alias: str
    teacher_model_alias: str
    analysis_subdir: str
    profile: str = "native_fast"  # "native_fast" | "tii_aligned"
    global_batch_size: int = 128
    max_prompt_tokens: int = 2048
    max_response_tokens: int = 16384
    enable_thinking: bool = False
    default_lr: float = 1e-6
    default_switch_step: int = 110
    swanlab_project: str = "MirrorOPD"
    u0_eval_exp_name: str | None = None
    math_suite: str | None = None
    math_curve_suite: str | None = None
    ood_suite: str | None = None
    eval_panel_size: int | None = None
    eval_max_new_tokens: int = 4096
    shared_teacher_forward_prefetch: bool = False
    online_extra_env: tuple[tuple[str, str], ...] = ()
    bootstrap_via_runtime: bool = False
    bootstrap_teacher_tp: int = 1
    offline_shard_teacher: bool = True
    offline_max_token_len_per_gpu: int = 98304
    pools: Mapping[str, PoolSpec] = field(default_factory=dict)
    offline_arms: Mapping[str, OfflineArmSpec] = field(default_factory=dict)
    online_arms: Mapping[str, OnlineArmSpec] = field(default_factory=dict)


def resolve_resume_fork_hf(resume_from: str | os.PathLike[str], *, require_exists: bool = False) -> str:
    """Resolve an exported HF checkpoint directory for fresh-fork continuation."""
    from examples.mirroropd.launchers import checkpoints

    src = Path(resume_from).expanduser()
    if not src.exists():
        if src.name.startswith("u"):
            try:
                src = checkpoints.resolve_checkpoint(src)
            except (FileNotFoundError, ValueError) as exc:
                if require_exists:
                    raise FileNotFoundError(f"Resume checkpoint not found: {resume_from}") from exc
                return str(src)
        elif require_exists:
            raise FileNotFoundError(f"Resume checkpoint not found: {src}")
        else:
            return str(src)

    resolved = src.resolve()
    if checkpoints.has_hf_weights(resolved):
        return str(resolved)
    ckpt_dir = checkpoints.resolve_checkpoint(resolved)
    hf_dir = checkpoints.canonical_hf_dir(ckpt_dir)
    if checkpoints.is_hf_export_complete(ckpt_dir, hf_dir) or checkpoints.has_hf_weights(hf_dir):
        return str(hf_dir.resolve())
    raise ValueError(f"Fresh-fork continuation requires exported HF checkpoint at {hf_dir}")


class StudyRunner:
    """Unified runtime & HQ orchestrator for a declarative :class:`StudySpec`."""

    def __init__(self, spec: StudySpec) -> None:
        self.spec = spec

    def student_model_path(self) -> Path:
        return registry.registered_model(self.spec.student_model_alias).resolve()

    def teacher_model_path(self) -> Path:
        return registry.registered_model(self.spec.teacher_model_alias).resolve()

    def analysis_root(self) -> Path:
        return paths.analysis_dir(self.spec.analysis_subdir).resolve()

    def pool_dir(self, source: str) -> Path:
        if source not in self.spec.pools:
            raise ValueError(f"Unsupported pool source {source!r}; valid: {sorted(self.spec.pools)}")
        return self.analysis_root() / self.spec.pools[source].output_subdir

    def pool_parquet(self, source: str) -> Path:
        return self.pool_dir(source) / "trajectories_shuffled.parquet"

    def resolve_init_hf(
        self,
        *,
        parent_offline_key: str | None = None,
        parent_online_key: str | None = None,
        explicit_init: str | Callable[[], Path] | os.PathLike[str] | None = None,
        switch_step: int | None = None,
    ) -> Path:
        if parent_offline_key is not None and parent_online_key is not None:
            raise ValueError("parent_offline_key and parent_online_key are mutually exclusive")
        step = self.spec.default_switch_step if switch_step is None else int(switch_step)
        if parent_offline_key is not None:
            parent_exp = self.spec.offline_arms[parent_offline_key].exp_name
            return paths.model_dir(parent_exp, tmp=False).resolve() / "ckpts" / f"u{step}" / "hf"
        if parent_online_key is not None:
            parent_exp = self.spec.online_arms[parent_online_key].exp_name
            return paths.model_dir(parent_exp, tmp=False).resolve() / "ckpts" / f"u{step}" / "hf"
        if explicit_init is not None:
            resolved = explicit_init() if callable(explicit_init) else Path(explicit_init)
            return Path(resolved).expanduser()
        return self.student_model_path()

    def submit_u0_eval(self, *, priority: int = 100, dry_run: bool = False) -> Path:
        from examples.mirroropd.launchers import hq

        exp_name = self.spec.u0_eval_exp_name or f"{self.spec.name}-u0"
        suites = [s for s in (self.spec.math_suite, self.spec.ood_suite) if s]
        if not suites:
            raise ValueError(f"Study {self.spec.name!r} defines no evaluation suites for submit_u0_eval")
        work_dir = paths.model_dir(exp_name, tmp=False).resolve()
        model = str(self.student_model_path())
        targets = [f"{exp_name}:0:{model}:{suite}" for suite in suites]
        tasks = [
            hq.eval_pool_task(
                task_id=0,
                name="eval_u0",
                targets=targets,
                deps=[],
                log_dir=work_dir / "logs" / "hq",
                priority=priority,
            )
        ]
        return hq.submit_named_workflow(f"{exp_name}-eval", tasks, work_dir=work_dir, dry_run=dry_run)

    def submit_pool(
        self,
        source: str,
        *,
        priority: int | None = None,
        max_prompts: int | None = None,
        dry_run: bool = False,
    ) -> Path:
        from examples.mirroropd.launchers import hq

        pool = self.spec.pools[source]
        out_dir = self.pool_dir(source)
        py = hq.hq_python()
        gen_model = str(registry.registered_model(pool.model_alias).resolve())
        cmd = [
            py,
            "-m",
            OFFLINE_POOL_MODULE,
            "--mode",
            "pool",
            "--teacher-model",
            gen_model,
            "--prompt-tokenizer",
            str(self.student_model_path()),
            "--prompt-parquet",
            str(policy.default_train_parquet()),
            "--output-dir",
            str(out_dir),
            "--gpus",
            "auto",
            "--samples-per-prompt",
            str(pool.samples_per_prompt),
            "--base-seed",
            str(pool.base_seed),
            "--shuffle-seed",
            str(pool.shuffle_seed),
            "--temperature",
            f"{pool.temperature:g}",
            "--top-p",
            f"{pool.top_p:g}",
            "--top-k",
            str(pool.top_k),
            "--max-prompt-tokens",
            str(pool.max_prompt_tokens),
            "--max-response-tokens",
            str(pool.max_response_tokens),
            "--stop-token-ids",
            ",".join(str(x) for x in pool.stop_token_ids),
            "--tensor-parallel-size",
            str(pool.tensor_parallel_size),
            "--expected-parquet-sha256",
            pool.expected_parquet_sha256,
            "--expected-prompts",
            str(pool.expected_prompts),
            "--max-num-seqs",
            str(pool.max_num_seqs),
            "--request-window",
            str(pool.request_window),
            "--max-num-batched-tokens",
            str(pool.max_num_batched_tokens),
            "--gpu-memory-utilization",
            f"{pool.gpu_memory_utilization:g}",
            "--compilation-mode",
            str(pool.compilation_mode),
            "--kv-cache-dtype",
            pool.kv_cache_dtype,
        ]
        if pool.enable_thinking:
            cmd.append("--enable-thinking")
        if pool.epoch_stratified_shuffle:
            cmd.append("--epoch-stratified-shuffle")
        if pool.repetition_detection is not None:
            cmd.extend(["--repetition-detection-json", json.dumps(dict(pool.repetition_detection))])
        if pool.generation_prompt_suffix_ids:
            cmd.extend(["--generation-prompt-suffix-ids", ",".join(str(x) for x in pool.generation_prompt_suffix_ids)])
        expected_total = (max_prompts if max_prompts is not None else pool.expected_prompts) * pool.samples_per_prompt
        if max_prompts is not None:
            cmd.extend(["--max-prompts", str(max_prompts)])
        cmd.extend(["--expected-total", str(expected_total)])

        log_dir = out_dir / "logs" / "hq"
        prio = pool.priority if priority is None else int(priority)
        tasks = [
            {
                "id": 0,
                "name": f"generate_pool_{source}",
                "command": hq.wrap_gpu_guard(
                    cmd, log_path=log_dir / f"generate_pool_{source}.guard.log", use_gpu_guard=True
                ),
                "cpus": 64,
                "gpus": 8,
                "deps": [],
                "env": hq.worker_environment(),
                "log": str(log_dir / f"generate_pool_{source}.log"),
                "priority": prio,
                "resources": {"cpus": 64, "gpus/nvidia": 8},
            }
        ]
        return hq.submit_named_workflow(
            f"{self.spec.name}-pool-{source}-{pool.samples_per_prompt}x", tasks, work_dir=out_dir, dry_run=dry_run
        )

    def submit_offline_arm(
        self,
        arm_key: str,
        *,
        max_token_len_per_gpu: int | None = None,
        max_steps: int | None = None,
        save_steps: tuple[int, ...] | None = None,
        include_eval: bool | None = None,
        ood_steps: tuple[int, ...] | None = None,
        qualify_cuda: bool = False,
        tmp: bool = False,
        dry_run: bool = False,
    ) -> Path:
        from examples.mirroropd.launchers import checkpoints, hq

        arm = self.spec.offline_arms[arm_key]
        exp_name = f"{arm.exp_name}-smoke" if tmp else arm.exp_name
        out_dir = paths.model_dir(exp_name, tmp=tmp).resolve()
        log_dir = out_dir / "logs" / "hq"
        pq = self.pool_parquet(arm.source)
        if not dry_run and not pq.is_file():
            raise FileNotFoundError(f"Offline trajectory pool not found yet: {pq}")

        init_hf = self.resolve_init_hf(
            parent_offline_key=arm.parent_offline_key,
            parent_online_key=arm.parent_online_key,
            switch_step=arm.switch_step,
        )
        if not dry_run and not checkpoints.has_hf_weights(init_hf):
            raise FileNotFoundError(
                f"Parent HF weights not ready for offline arm {arm_key!r}: {init_hf}. "
                "Export the parent checkpoint to canonical HF weights before submitting."
            )

        resolved_max_steps = arm.max_steps if max_steps is None else int(max_steps)
        if resolved_max_steps <= arm.start_batch_idx:
            raise ValueError(
                f"max_steps ({resolved_max_steps}) must be > start_batch_idx ({arm.start_batch_idx}) for arm {arm_key}"
            )
        resolved_save_steps = arm.save_steps if save_steps is None else save_steps
        resolved_ood_steps = arm.ood_steps if ood_steps is None else ood_steps
        resolved_include_eval = arm.default_include_eval if include_eval is None else include_eval
        token_cap = (
            self.spec.offline_max_token_len_per_gpu if max_token_len_per_gpu is None else int(max_token_len_per_gpu)
        )

        py = hq.hq_python()
        torchrun_bin = str(Path(py).parent / "torchrun")
        save_list = [str(s) for s in resolved_save_steps if arm.start_batch_idx < s <= resolved_max_steps]
        if str(resolved_max_steps) not in save_list:
            save_list.append(str(resolved_max_steps))

        cmd = [
            torchrun_bin,
            "--standalone",
            "--nproc_per_node=8",
            "-m",
            OFFLINE_TRAIN_MODULE,
            "--student-model",
            str(init_hf),
            "--teacher-model",
            str(self.teacher_model_path()),
            "--trajectories-parquet",
            str(pq),
            "--output-dir",
            str(out_dir),
            "--global-batch-size",
            str(self.spec.global_batch_size),
            "--max-token-len-per-gpu",
            str(token_cap),
            "--epochs",
            "1",
            "--max-steps",
            str(resolved_max_steps),
            "--loss",
            arm.loss,
            "--lr",
            f"{arm.lr:g}",
            "--lr-schedule",
            "constant",
            "--weight-decay",
            "0.01",
            "--grad-clip",
            "1.0",
            "--token-chunk-size",
            "1024",
            "--save-steps",
            *save_list,
            "--resume",
        ]
        if self.spec.offline_shard_teacher:
            cmd.append("--shard-teacher")
        if arm.start_batch_idx > 0:
            cmd.extend(["--start-batch-idx", str(arm.start_batch_idx)])
        if tmp:
            cmd.append("--tmp")
        else:
            cmd.extend(["--formal", "--swanlab-project", self.spec.swanlab_project, "--swanlab-name", exp_name])

        env = hq.worker_environment()
        env["NCCL_ASYNC_ERROR_HANDLING"] = "1"
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        tasks: list[dict[str, Any]] = []
        train_id = 0
        train_deps: list[int] = []
        if qualify_cuda:
            gpu_test = str(paths.REPO_ROOT / "tests" / "utils" / "test_stable_logprobs_on_gpu.py")
            tasks.append(
                {
                    "id": 0,
                    "name": "qualify_sampled_cuda_parity",
                    "command": hq.wrap_gpu_guard(
                        [py, "-m", "pytest", "-q", gpu_test],
                        log_path=log_dir / "qualify_sampled_cuda_parity.guard.log",
                        use_gpu_guard=True,
                    ),
                    "cpus": 8,
                    "gpus": 1,
                    "deps": [],
                    "env": env,
                    "log": str(log_dir / "qualify_sampled_cuda_parity.log"),
                    "priority": arm.priority,
                    "resources": {"cpus": 8, "gpus/nvidia": 1},
                }
            )
            train_id = 1
            train_deps = [0]
        tasks.append(
            {
                "id": train_id,
                "name": "train_offline",
                "command": hq.wrap_gpu_guard(cmd, log_path=log_dir / "train_offline.guard.log", use_gpu_guard=True),
                "cpus": 64,
                "gpus": 8,
                "deps": train_deps,
                "env": env,
                "log": str(log_dir / "train_offline.log"),
                "priority": arm.priority,
                "resources": {"cpus": 64, "gpus/nvidia": 8},
            }
        )
        if resolved_include_eval and not tmp:
            save_ints = [int(s) for s in save_list]
            milestone_set = {s for s in resolved_ood_steps if s in save_ints} | {save_ints[-1]}
            milestone_suites = tuple(s for s in (self.spec.math_suite, self.spec.ood_suite) if s)
            hq.append_tiered_eval_tasks(
                tasks,
                next_id=train_id + 1,
                exp_name=exp_name,
                run_dir=out_dir,
                save_steps=save_ints,
                milestone_steps=milestone_set,
                milestone_suites=milestone_suites,
                curve_suite=self.spec.math_curve_suite,
                deps=[train_id],
                log_dir=log_dir,
                arm_priority=arm.priority,
                tmp=tmp,
            )
        return hq.submit_named_workflow(exp_name, tasks, work_dir=out_dir, dry_run=dry_run)

    def build_online_arm_config(
        self,
        arm_key: str,
        *,
        mode: str = "formal",
        exp_name_override: str | None = None,
        init_hf_path: str | os.PathLike[str] | None = None,
        resume_from: str | os.PathLike[str] | None = None,
        teacher_path: str | os.PathLike[str] | None = None,
        train_file: str | os.PathLike[str] | None = None,
        eval_bootstrap: str | os.PathLike[str] | None = None,
        eval_dataset_path: str | os.PathLike[str] | None = None,
        total_updates_override: int | None = None,
        save_steps_override: Sequence[int] | None = None,
        ppo_epochs_override: int | None = None,
        overrides: Sequence[str] = (),
        evaluation: Mapping[str, Any] | None = None,
        validate_distillation: bool = True,
        validate_policy: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        if init_hf_path is not None and resume_from is not None:
            raise ValueError("Specify either init_hf_path or resume_from, not both")
        arm = self.spec.online_arms[arm_key]
        is_tmp = mode == "tmp"
        exp_name = exp_name_override or (f"{arm.exp_name}-smoke" if is_tmp else arm.exp_name)

        if resume_from is not None:
            init_hf: Path | str = resolve_resume_fork_hf(resume_from)
        elif init_hf_path is not None:
            init_hf = Path(init_hf_path).expanduser()
        else:
            init_hf = self.resolve_init_hf(
                parent_offline_key=arm.parent_offline_key,
                parent_online_key=arm.parent_online_key,
                explicit_init=arm.init_model_path,
                switch_step=arm.switch_step,
            )

        total_u = arm.total_updates if total_updates_override is None else int(total_updates_override)
        saves = arm.save_steps if save_steps_override is None else tuple(int(s) for s in save_steps_override)
        ppo_epochs = arm.ppo_epochs if ppo_epochs_override is None else int(ppo_epochs_override)
        batch_size = self.spec.global_batch_size if arm.batch_size is None else int(arm.batch_size)
        lr = self.spec.default_lr if arm.lr is None else float(arm.lr)
        total_epochs = (
            arm.total_epochs if arm.total_epochs is not None else (2 if total_u > 130 and ppo_epochs == 1 else 1)
        )

        cfg = policy.build_training_config(
            exp_name=exp_name,
            short_tag=arm.short_tag,
            init_model_path=init_hf,
            teacher_model_path=teacher_path if teacher_path is not None else self.teacher_model_path(),
            objective_kind=arm.objective_kind,
            profile=self.spec.profile,
            mode=mode,
            train_file=train_file,
            batch_size=batch_size,
            total_updates=total_u,
            total_epochs=total_epochs,
            save_steps=saves,
            ppo_epochs=ppo_epochs,
            lr=lr,
            data_seed=arm.data_seed,
            max_prompt_length=self.spec.max_prompt_tokens,
            max_response_length=self.spec.max_response_tokens,
            enable_thinking=self.spec.enable_thinking,
            evaluation=evaluation,
            eval_bootstrap=eval_bootstrap,
            eval_dataset_path=eval_dataset_path,
            eval_panel_size=self.spec.eval_panel_size,
            eval_max_new_tokens=self.spec.eval_max_new_tokens,
            shared_teacher_forward_prefetch=self.spec.shared_teacher_forward_prefetch,
            extra_env_vars=dict(self.spec.online_extra_env) if self.spec.online_extra_env else None,
            overrides=overrides,
            validate_distillation=validate_distillation,
            validate_policy=validate_policy,
        )
        return exp_name, cfg

    def build_online_hq_tasks(
        self,
        exp_name: str,
        config_yaml: Path,
        cfg: Mapping[str, Any],
        *,
        mode: str = "formal",
        priority: int = 0,
        use_gpu_guard: bool = True,
        workflow_mode: str = "train_export",
        teacher_bootstrap_resume: Path | None = None,
    ) -> list[dict[str, Any]]:
        if mode not in {"formal", "tmp"}:
            raise ValueError(f"Unsupported mode {mode!r}")
        from examples.mirroropd.launchers import hq

        base_tasks = hq.build_workflow_tasks(
            exp_name=exp_name,
            steps=list(cfg["trainer"]["update_budget"]["save_at"]),
            mode=workflow_mode,
            config_yaml=config_yaml,
            composed_cfg=cfg,
            tmp=(mode == "tmp"),
            priority=priority,
            use_gpu_guard=use_gpu_guard,
            skip_completed=False,
        )
        extra_env = dict(self.spec.online_extra_env) if self.spec.online_extra_env else None
        return hq.prepend_bootstrap_tasks(
            base_tasks,
            exp_name=exp_name,
            config_yaml=config_yaml,
            cfg=cfg,
            mode=mode,
            use_gpu_guard=use_gpu_guard,
            priority=priority,
            bootstrap_via_runtime=self.spec.bootstrap_via_runtime,
            teacher_tp=self.spec.bootstrap_teacher_tp,
            teacher_resume=teacher_bootstrap_resume,
            extra_env=extra_env,
        )

    def submit_online_arm(
        self,
        arm_key: str,
        *,
        mode: str = "formal",
        teacher_bootstrap_resume: Path | None = None,
        include_eval: bool | None = None,
        total_updates_override: int | None = None,
        save_steps_override: tuple[int, ...] | None = None,
        eval_dataset_path: str | os.PathLike[str] | None = None,
        dry_run: bool = False,
    ) -> Path:
        import yaml

        from examples.mirroropd.launchers import checkpoints, hq

        arm = self.spec.online_arms[arm_key]
        resolved_include_eval = arm.default_include_eval if include_eval is None else include_eval
        is_tmp = mode == "tmp"
        init_hf = self.resolve_init_hf(
            parent_offline_key=arm.parent_offline_key,
            parent_online_key=arm.parent_online_key,
            explicit_init=arm.init_model_path,
            switch_step=arm.switch_step,
        )
        if not dry_run and not checkpoints.has_hf_weights(init_hf):
            raise FileNotFoundError(
                f"Parent HF weights not ready for online arm {arm_key!r}: {init_hf}. "
                "Export the parent checkpoint to canonical HF weights before submitting."
            )
        exp_name, cfg = self.build_online_arm_config(
            arm_key,
            mode=mode,
            total_updates_override=total_updates_override,
            save_steps_override=save_steps_override,
            eval_dataset_path=eval_dataset_path,
            validate_policy=True,
        )
        run_dir = paths.model_dir(exp_name, tmp=is_tmp).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = run_dir / ("config.dry_run.yaml" if dry_run else "config.yaml")
        yaml_text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        if not dry_run:
            if (run_dir / "TRAIN_COMPLETE").is_file():
                raise FileExistsError(f"Completed run already exists at {run_dir}")
            if cfg_path.is_file() and cfg_path.read_text(encoding="utf-8") != yaml_text:
                raise FileExistsError(f"Immutable config conflict at {cfg_path}")
        paths.write_text_atomic(cfg_path, yaml_text)

        tasks = self.build_online_hq_tasks(
            exp_name,
            cfg_path,
            cfg,
            mode=mode,
            priority=arm.priority,
            use_gpu_guard=True,
            workflow_mode="train_only" if is_tmp else "train_export",
            teacher_bootstrap_resume=teacher_bootstrap_resume,
        )
        if resolved_include_eval and not is_tmp:
            saves = [int(s) for s in cfg["trainer"]["update_budget"]["save_at"]]
            milestone_set = (
                {s for s in saves if s in arm.milestone_steps}
                if arm.milestone_steps
                else {s for s in saves if s in {self.spec.default_switch_step, saves[-1]}}
            )
            milestone_suites = tuple(s for s in (self.spec.math_suite, self.spec.ood_suite) if s)
            export_ids = [int(t["id"]) for t in tasks if str(t["name"]).startswith("export")]
            next_id = max((int(t["id"]) for t in tasks), default=-1) + 1
            hq.append_tiered_eval_tasks(
                tasks,
                next_id=next_id,
                exp_name=exp_name,
                run_dir=run_dir,
                save_steps=saves,
                milestone_steps=milestone_set,
                milestone_suites=milestone_suites,
                curve_suite=self.spec.math_curve_suite,
                deps=export_ids,
                log_dir=run_dir / "logs" / "hq",
                arm_priority=arm.priority,
                tmp=is_tmp,
            )
        return hq.submit_named_workflow(exp_name, tasks, work_dir=run_dir, dry_run=dry_run)

    def select_online_arms(self, spec: str = "all") -> list[OnlineArmSpec]:
        if spec == "all":
            return list(self.spec.online_arms.values())
        names = [s.strip() for s in spec.split(",") if s.strip()]
        if not names or any(n not in self.spec.online_arms for n in names):
            raise ValueError(f"Invalid arm selection {spec!r}; valid arms: {sorted(self.spec.online_arms)}")
        return [self.spec.online_arms[n] for n in names]

    def prepare_online_runs(self, args: argparse.Namespace) -> list[dict[str, Any]]:
        """Materialize immutable configs + HQ workflows for one or more online arms (P0-style)."""
        import yaml

        from examples.mirroropd.launchers import hq

        mode = "tmp" if (args.tmp or args.diagnostic) else "formal"
        is_tmp = mode == "tmp"
        arms = self.select_online_arms(args.arms)
        save_steps = sorted({int(x.strip()) for x in args.save_at.split(",") if x.strip()}) if args.save_at else None
        suffix = f"-{args.run_suffix.strip()}" if args.run_suffix.strip() else ""
        resolved_hq_dir = Path(args.hq_dir).expanduser() if args.hq_dir else hq.default_hq_dir()

        resume_from_arg = str(getattr(args, "resume_from", "") or "").strip() or None
        if resume_from_arg is not None and (len(arms) != 1 or not args.run_suffix.strip()):
            raise ValueError("--resume-from requires selecting a single arm via --arms and a non-empty --run-suffix")
        eval_bootstrap_arg = str(getattr(args, "eval_bootstrap", "") or "").strip() or None
        if eval_bootstrap_arg is not None and len(arms) != 1:
            raise ValueError("--eval-bootstrap requires selecting a single arm via --arms <arm>")

        prepared = []
        seen_bootstraps: dict[Path, str] = {}
        for arm in arms:
            resolved_resume_hf = (
                resolve_resume_fork_hf(resume_from_arg, require_exists=not args.dry_run) if resume_from_arg else None
            )
            init_hf = self.resolve_init_hf(
                parent_offline_key=arm.parent_offline_key,
                parent_online_key=arm.parent_online_key,
                explicit_init=arm.init_model_path,
                switch_step=arm.switch_step,
            )
            if resolved_resume_hf is None and not args.dry_run and not init_hf.is_dir():
                raise FileNotFoundError(f"Init HF checkpoint missing for {arm.key}: {init_hf}")
            exp_name = f"{arm.exp_name}{suffix}"
            run_dir = paths.model_dir(exp_name, tmp=is_tmp).resolve()
            _, arm_cfg = self.build_online_arm_config(
                arm.key,
                mode=mode,
                exp_name_override=exp_name,
                resume_from=resolved_resume_hf,
                teacher_path=args.teacher_model or None,
                train_file=args.train_file or None,
                total_updates_override=args.total_updates,
                save_steps_override=save_steps,
                ppo_epochs_override=args.ppo_epochs,
                overrides=args.override or (),
                eval_bootstrap=eval_bootstrap_arg,
                validate_distillation=True,
                validate_policy=True,
            )
            eval_cfg = arm_cfg.get("trainer", {}).get("evaluation")
            if isinstance(eval_cfg, Mapping) and eval_cfg.get("bootstrap"):
                resolved_boot = Path(str(eval_cfg["bootstrap"])).expanduser().resolve()
                if resolved_boot in seen_bootstraps:
                    raise ValueError(f"Multiple arms share trainer.evaluation.bootstrap={resolved_boot}")
                seen_bootstraps[resolved_boot] = exp_name

            cfg_path = run_dir / "config.yaml"
            yaml_text = yaml.safe_dump(arm_cfg, sort_keys=False, allow_unicode=True)
            if not args.dry_run:
                if (run_dir / "TRAIN_COMPLETE").is_file():
                    raise FileExistsError(f"Completed run already exists at {run_dir}; pass a fresh --run-suffix")
                if cfg_path.is_file() and cfg_path.read_text(encoding="utf-8") != yaml_text:
                    raise FileExistsError(f"Immutable config conflict at {cfg_path}; pass a fresh --run-suffix")

            log_dir = run_dir / "logs" / "hq"
            tasks = self.build_online_hq_tasks(
                exp_name,
                cfg_path,
                arm_cfg,
                mode=mode,
                priority=args.priority,
                use_gpu_guard=not args.no_gpu_guard,
            )
            toml_text = hq.render_workflow_toml(exp_name, tasks, log_dir=log_dir)
            prepared.append((arm, exp_name, run_dir, arm_cfg, cfg_path, yaml_text, log_dir, tasks, toml_text))

        manifest: list[dict[str, Any]] = []
        sub_stamp = f"sub-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        for arm, exp_name, run_dir, arm_cfg, cfg_path, yaml_text, log_dir, tasks, toml_text in prepared:
            toml_path = run_dir / "workflow.toml"
            submitted_cmd = None
            if not args.dry_run:
                run_dir.mkdir(parents=True, exist_ok=True)
                log_dir.mkdir(parents=True, exist_ok=True)
                paths.write_text_atomic(cfg_path, yaml_text)
                paths.write_text_atomic(toml_path, toml_text)
                if args.submit:
                    receipt_dir = log_dir / sub_stamp
                    receipt_dir.mkdir(parents=True, exist_ok=True)
                    submitted_cmd = hq.submit_workflow(
                        toml_path,
                        hq_dir=resolved_hq_dir,
                        dry_run=False,
                        tasks=tasks,
                        exp_name=exp_name,
                        receipt_dir=receipt_dir,
                    )
            elif args.submit:
                submitted_cmd = hq.submit_workflow(toml_path, hq_dir=resolved_hq_dir, dry_run=True)

            norm_saves = list(arm_cfg["trainer"]["update_budget"]["save_at"])
            manifest.append(
                {
                    "arm_key": arm.key,
                    "exp_name": exp_name,
                    "mode": mode,
                    "objective_kind": arm.objective_kind,
                    "init_hf_path": arm_cfg["actor_rollout_ref"]["model"]["path"],
                    "continuation_mode": "fresh_fork" if resume_from_arg is not None else "fresh",
                    "resume_from": resume_from_arg,
                    "config_yaml": str(cfg_path),
                    "workflow_toml": str(toml_path),
                    "save_steps": norm_saves,
                    "dry_run": bool(args.dry_run),
                    "submitted": bool(args.submit and not args.dry_run),
                    "submit_cmd": submitted_cmd,
                }
            )
        if args.manifest_out and not args.dry_run:
            paths.write_json_atomic(Path(args.manifest_out), {"arms": manifest})
        return manifest

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=self.spec.description)
        sub = parser.add_subparsers(dest="cmd", required=True)

        sub.add_parser("list", help="List declared pools, offline arms, and online arms as JSON")

        if self.spec.math_suite or self.spec.ood_suite:
            p_u0 = sub.add_parser("submit-u0-eval", help="Submit u0 baseline evaluation")
            p_u0.add_argument("--priority", type=int, default=100)
            p_u0.add_argument("--dry-run", action="store_true")

        if self.spec.pools:
            p_pool = sub.add_parser("submit-pool", help="Submit offline trajectory pool generation")
            p_pool.add_argument("--source", choices=sorted(self.spec.pools), required=True)
            p_pool.add_argument("--priority", type=int, default=None)
            p_pool.add_argument("--max-prompts", type=int, default=None)
            p_pool.add_argument("--dry-run", action="store_true")

        if self.spec.offline_arms:
            p_off = sub.add_parser("submit-offline", help="Submit an offline distillation arm")
            p_off.add_argument("--arm", choices=sorted(self.spec.offline_arms), required=True)
            p_off.add_argument("--max-token-len-per-gpu", type=int, default=self.spec.offline_max_token_len_per_gpu)
            p_off.add_argument("--max-steps", type=int, default=None)
            p_off.add_argument("--qualify-cuda", action="store_true")
            p_off.add_argument("--no-eval", action="store_true")
            p_off.add_argument("--tmp", action="store_true")
            p_off.add_argument("--dry-run", action="store_true")

        if self.spec.online_arms:
            p_on = sub.add_parser("submit-online", help="Submit an online OPD arm")
            p_on.add_argument("--arm", choices=sorted(self.spec.online_arms), required=True)
            p_on.add_argument("--teacher-bootstrap-resume", type=Path, default=None)
            p_on.add_argument("--max-steps", type=int, default=None)
            p_on.add_argument("--no-eval", action="store_true")
            p_on.add_argument("--tmp", action="store_true")
            p_on.add_argument("--dry-run", action="store_true")

            p_prep = sub.add_parser("prepare-runs", help="Generate policy-validated online arm configs & HQ workflows")
            p_prep.add_argument("--arms", default="all")
            p_prep.add_argument("--total-updates", type=int, default=None)
            p_prep.add_argument("--save-at", default=None)
            p_prep.add_argument("--ppo-epochs", type=int, default=None)
            p_prep.add_argument("--tmp", action="store_true")
            p_prep.add_argument("--diagnostic", action="store_true")
            p_prep.add_argument("--run-suffix", default="")
            p_prep.add_argument("--resume-from", default="")
            p_prep.add_argument("--teacher-model", default="")
            p_prep.add_argument("--train-file", default="")
            p_prep.add_argument("--eval-bootstrap", default="")
            p_prep.add_argument("--override", action="append", default=[])
            p_prep.add_argument("--no-gpu-guard", action="store_true")
            p_prep.add_argument("--priority", type=int, default=0)
            p_prep.add_argument("--hq-dir", default="")
            p_prep.add_argument("--submit", action="store_true")
            p_prep.add_argument("--dry-run", action="store_true")
            p_prep.add_argument("--manifest-out", default="")

        return parser

    def run_cli(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        if args.cmd == "list":
            payload = {
                "study": self.spec.name,
                "pools": {k: asdict(v) for k, v in self.spec.pools.items()},
                "offline": {k: asdict(v) for k, v in self.spec.offline_arms.items()},
                "online": {
                    k: {fk: (str(fv()) if callable(fv) else fv) for fk, fv in asdict(v).items()}
                    for k, v in self.spec.online_arms.items()
                },
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
            return 0
        if args.cmd == "submit-u0-eval":
            self.submit_u0_eval(priority=args.priority, dry_run=args.dry_run)
            return 0
        if args.cmd == "submit-pool":
            self.submit_pool(args.source, priority=args.priority, max_prompts=args.max_prompts, dry_run=args.dry_run)
            return 0
        if args.cmd == "submit-offline":
            arm = self.spec.offline_arms[args.arm]
            eff_max = arm.max_steps if args.max_steps is None else args.max_steps
            saves = (
                tuple(s for s in arm.save_steps if arm.start_batch_idx < s <= eff_max) or (eff_max,)
                if args.max_steps is not None
                else None
            )
            self.submit_offline_arm(
                args.arm,
                max_token_len_per_gpu=args.max_token_len_per_gpu,
                max_steps=args.max_steps,
                save_steps=saves,
                include_eval=False if args.no_eval else None,
                qualify_cuda=args.qualify_cuda,
                tmp=args.tmp,
                dry_run=args.dry_run,
            )
            return 0
        if args.cmd == "submit-online":
            saves = (args.max_steps,) if args.max_steps is not None else None
            self.submit_online_arm(
                args.arm,
                mode="tmp" if args.tmp else "formal",
                teacher_bootstrap_resume=args.teacher_bootstrap_resume,
                include_eval=False if args.no_eval else None,
                total_updates_override=args.max_steps,
                save_steps_override=saves,
                dry_run=args.dry_run,
            )
            return 0
        if args.cmd == "prepare-runs":
            self.prepare_online_runs(args)
            return 0
        return 1
