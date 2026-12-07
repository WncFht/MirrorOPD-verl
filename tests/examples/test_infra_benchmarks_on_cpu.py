# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for isolated training plans and decoupled evaluation shards."""

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir

from examples.mirroropd.benchmarks.evaluation import benchmark_offline_gpu as evaluation
from examples.mirroropd.benchmarks.full_vocab import benchmark_training_outer_8gpu as training

EXPECTED = [
    ("rprox_legacy_tii", "rprox_renyi", "streaming", "vllm_aligned", True, "auto", 0, 32768),
    ("rprox_opt_tii", "rprox_renyi", "precompute", "vllm_aligned", True, "least_inflight", 4294967296, 32768),
    ("rprox_opt_native", "rprox_renyi", "precompute", "native", False, "least_inflight", 4294967296, 65536),
    ("rkl_opt_tii", "mirror", "precompute_fused", "vllm_aligned", True, "least_inflight", 4294967296, 32768),
    ("rkl_opt_native", "mirror", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    ("rprox_opt_native_fast", "rprox_renyi", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    ("rkl_opt_native_fast", "mirror", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    ("fkl_opt_native", "full_forward_kl", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    ("sampled_opt_native", "mirror", "streaming", "native", False, "least_inflight", 0, 65536),
    ("sampled_opt_behavior", "mirror", "streaming", "native", False, "least_inflight", 0, 65536),
    ("sampled_opt_anchor", "mirror", "streaming", "native", False, "least_inflight", 0, 65536),
]


@pytest.mark.parametrize("profile,loss,backend,forward,deterministic,routing,cache,budget", EXPECTED)
def test_training_dry_run(tmp_path, profile, loss, backend, forward, deterministic, routing, cache, budget):
    output = tmp_path / profile
    result = subprocess.run(
        [sys.executable, str(Path(training.__file__)), "--profile", profile, "--output", str(output), "--dry-run"],
        cwd=training.REPOSITORY,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", RAY_ADDRESS="existing-cluster"),
        text=True,
        capture_output=True,
        check=True,
    )
    plan = json.loads(result.stdout)
    assert not output.exists()
    env, overrides = plan["env"], plan["overrides"]
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
    assert env["RAY_TMPDIR"] == f"/dev/shm/ray-bench-{profile}"
    assert plan["unset_env"] == ["RAY_ADDRESS"]
    assert env["MIRROROPD_HIDDEN_CACHE_MAX_BYTES"] == str(cache)
    assert env["LD_LIBRARY_PATH"].startswith(
        str(training.REPOSITORY / ".venv-vllm028/cuda-compat/usr/local/cuda-13.0/compat")
        + ":/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
    )
    assert env["PYTHONPATH"] == str(training.REPOSITORY)
    expected_tmp = (
        f"/dev/shm/m-tr-{profile}"
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)
        else str(output / "temporary")
    )
    assert env["TMPDIR"] == expected_tmp
    assert overrides["distillation.distillation_loss.loss_mode"] == loss
    assert overrides["distillation.distillation_loss.full_vocab.backend"] == backend
    assert overrides["actor_rollout_ref.actor.fsdp_config.forward_implementation"] == forward
    assert overrides["actor_rollout_ref.rollout.full_determinism"] is deterministic
    assert overrides["actor_rollout_ref.rollout.routing_policy"] == routing
    assert overrides["actor_rollout_ref.actor.ppo_max_token_len_per_gpu"] == budget
    assert overrides["actor_rollout_ref.model.use_fused_kernels"] is False
    assert overrides["actor_rollout_ref.actor.use_torch_compile"] is False
    assert overrides["actor_rollout_ref.actor.fsdp_config.use_torch_compile"] is False
    assert overrides["distillation.distillation_loss.full_vocab.token_chunk_size"] == (
        512 if profile in {"rprox_opt_native_fast", "rkl_opt_native_fast", "fkl_opt_native"} else 256
    )
    assert overrides["trainer.total_training_steps"] == 32
    assert overrides["trainer.update_budget"]["total"] == 32
    assert overrides["trainer.logger"] == ["console"]
    assert overrides["trainer.evaluation"] is None
    assert overrides["trainer.rollout_data_dir"] is None
    assert overrides["trainer.val_before_train"] is False
    assert overrides["trainer.save_freq"] == overrides["trainer.test_freq"] == -1
    assert overrides["data.train_batch_size"] == overrides["actor_rollout_ref.actor.ppo_mini_batch_size"] == 256
    assert overrides["actor_rollout_ref.actor.ppo_epochs"] == 16
    assert overrides["data.max_response_length"] == overrides["actor_rollout_ref.rollout.response_length"] == 16384
    assert overrides["data.train_files"][0].endswith("questions/train.parquet")
    assert overrides["distillation.execution_mode"] == "shared_sync"
    assert "Qwen3-1.7B" in overrides["actor_rollout_ref.model.path"]
    assert "Qwen3-4B-Instruct-2507" in overrides["distillation.teacher_models.teacher_model.model_path"]
    if loss == "mirror":
        assert overrides["distillation.distillation_loss.mirror"] == dict(
            objective="mdpo",
            estimator="sampled" if profile.startswith("sampled_") else "full_vocab",
            kappa=0.0,
            eta=0.3 if profile == "sampled_opt_anchor" else 1.0,
            diagnostics=False,
        )
    # Compose the actual launch arguments on CPU; catches malformed Hydra mappings and missing schemas.
    with initialize_config_dir(config_dir=str(training.REPOSITORY / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=plan["command"][3:])
    from verl.trainer.ppo.v1.reuse import build_training_control
    from verl.utils.config import validate_sampled_token_distillation

    validate_sampled_token_distillation(config)

    update_budget, controller = build_training_control(config)
    assert update_budget.total == 32
    assert update_budget.epochs(0, controller.current) == 16
    assert update_budget.epochs(16, controller.current) == 16
    assert config.ray_kwargs.ray_init.runtime_env.env_vars.MIRROROPD_HIDDEN_CACHE_MAX_BYTES == str(cache)
    config.trainer.resume_mode = "auto"
    with pytest.raises(ValueError, match="resumable checkpoints"):
        build_training_control(config)


@pytest.mark.parametrize("backend", ["none", "torch", "triton", "liger"])
def test_sampled_profiling_and_fused_plan(tmp_path, backend):
    from verl.utils import omega_conf_to_dataclass
    from verl.utils.config import validate_sampled_token_distillation

    args = training.parser().parse_args(
        [
            "--profile",
            "sampled_opt_anchor",
            "--output",
            str(tmp_path / backend),
            "--token-budget",
            "98304",
            "--fused-backend",
            backend,
            "--use-liger",
            "--torch-compile",
            "--timeline",
            "--torch-profile",
        ]
    )
    plan = training.build_plan(args)
    with initialize_config_dir(config_dir=str(training.REPOSITORY / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=plan["command"][3:])
    validate_sampled_token_distillation(config)
    distillation = omega_conf_to_dataclass(config.distillation)
    distillation.validate_shared_sync(config)
    assert distillation.distillation_loss.loss_settings.anchor_payload == "scalar"
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    assert actor.engine.use_torch_compile is True
    assert config.actor_rollout_ref.actor.ppo_max_token_len_per_gpu == 98304
    assert config.actor_rollout_ref.model.use_fused_kernels == (backend != "none")
    assert config.actor_rollout_ref.model.use_liger is True
    assert config.actor_rollout_ref.rollout.calculate_log_probs is True
    assert config.actor_rollout_ref.rollout.engine_kwargs.vllm.attention_config.backend == "FLASH_ATTN"
    assert plan["env"]["VERL_E2E_TIMELINE_DIR"] == str(tmp_path / backend / "timeline")
    profiler = omega_conf_to_dataclass(config.actor_rollout_ref.actor.profiler)
    assert profiler.enable and profiler.ranks == [0]
    assert profiler.tool_config["torch"].schedule.active == 1


@pytest.mark.parametrize(
    "profile,extra,message",
    [
        ("sampled_opt_native", ["--no-behavior-logprob"], "behavior"),
        ("rkl_opt_native_fast", ["--fused-backend", "triton"], "sampled"),
        ("sampled_opt_native", ["--token-budget", "0"], "positive"),
        ("sampled_opt_anchor", ["--mirror-eta", "0"], "eta"),
    ],
)
def test_training_rejects_invalid_sampled_variants(tmp_path, profile, extra, message):
    args = training.parser().parse_args(["--profile", profile, "--output", str(tmp_path / "invalid"), *extra])
    with pytest.raises(ValueError, match=message):
        training.build_plan(args)


def test_training_custom_budgets_and_archiving(tmp_path):
    args = training.parser().parse_args(
        [
            "--profile",
            "rkl_opt_native",
            "--output",
            str(tmp_path / "custom"),
            "--outers",
            "3",
            "--batch-size",
            "128",
            "--reuse",
            "4",
            "--lr",
            "0",
            "--archive-rollout",
        ]
    )
    plan = training.build_plan(args)
    assert plan["overrides"]["trainer.total_training_steps"] == 12
    assert plan["overrides"]["trainer.rollout_data_dir"] == str(tmp_path / "custom/rollouts")
    assert plan["overrides"]["actor_rollout_ref.actor.optim.lr"] == 0
    args.gpus = "0,1"
    with pytest.raises(ValueError, match="eight"):
        training.build_plan(args)


@pytest.mark.parametrize("answer,expected_score", [("34", 1.0), ("35", 0.0)])
def test_training_reward_loop(tmp_path, monkeypatch, answer, expected_score):
    import numpy as np
    import torch

    from verl import DataProto
    from verl.experimental.reward_loop import reward_loop

    args = training.parser().parse_args(["--profile", "rprox_legacy_tii", "--output", str(tmp_path / "reward")])
    plan = training.build_plan(args)
    with initialize_config_dir(config_dir=str(training.REPOSITORY / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=plan["command"][3:])
    assert config.custom_reward_function == {"path": None, "name": None}
    config = reward_loop.migrate_legacy_reward_impl(config)
    assert config.reward.custom_reward_function.name == "reward_func"
    assert config.reward.num_workers == 8
    assert config.reward.reward_model.enable is False
    # Exercise the actual loader, manager and DAPO verifier without model weights or Ray actors.
    tokenizer = SimpleNamespace(decode=lambda *args, **kwargs: rf"\boxed{{{answer}}}")
    monkeypatch.setattr(reward_loop, "copy_to_local", lambda path: path)
    monkeypatch.setattr(reward_loop, "hf_tokenizer", lambda *args, **kwargs: tokenizer)
    data = DataProto.from_dict(
        tensors={"responses": torch.tensor([[1]]), "attention_mask": torch.tensor([[1, 1]])},
        non_tensors={
            "data_source": np.array(["DAPO"], dtype=object),
            "reward_model": np.array([{"ground_truth": "34", "style": "rule"}], dtype=object),
        },
    )

    async def score():
        # This contract exercises routing/loading/scoring, not thread scheduling.
        # Keep it independent of executor wakeup sockets in restricted runners.
        loop = asyncio.get_running_loop()

        def inline_executor(executor, function, *args):
            result = loop.create_future()
            try:
                result.set_result(function(*args))
            except Exception as error:
                result.set_exception(error)
            return result

        monkeypatch.setattr(loop, "run_in_executor", inline_executor)
        worker = reward_loop.RewardLoopWorker(config)
        return await worker.compute_score(data)

    assert asyncio.run(score())["reward_score"] == expected_score


def test_training_reuses_temporary_directory(tmp_path, monkeypatch):
    short_tmp = tmp_path / "nested" / "temporary"

    def run(command, **kwargs):
        assert short_tmp.is_dir()
        kwargs["stdout"].write("step:1 - step/outer:1 - timing_s/step:1\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(training.subprocess, "run", run)
    for index in range(2):
        output = tmp_path / f"run-{index}"
        args = SimpleNamespace(output=output, profile="rprox_legacy_tii", outers=1, dry_run=False)
        monkeypatch.setattr(training, "parser", lambda args=args: SimpleNamespace(parse_args=lambda: args))
        monkeypatch.setattr(training, "build_plan", lambda args: {"env": {"TMPDIR": str(short_tmp)}, "command": []})
        training.main()
        assert json.loads((output / "benchmark-summary.json").read_text())["complete"] is True


@pytest.mark.parametrize("profile", [name for name, values in training.PROFILES.items() if values[2] == "vllm_aligned"])
def test_training_aligned_execution_config(tmp_path, monkeypatch, profile):
    from unittest.mock import Mock

    from omegaconf import OmegaConf
    from transformers import Qwen3Config

    from verl.models.transformers import vllm_aligned
    from verl.utils import omega_conf_to_dataclass
    from verl.workers.config.execution import prepare_execution

    args = training.parser().parse_args(["--profile", profile, "--output", str(tmp_path / profile)])
    plan = training.build_plan(args)
    with initialize_config_dir(config_dir=str(training.REPOSITORY / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=plan["command"][3:])

    # Restore process environment after prepare_execution sets its CUDA launch contract.
    for key in (
        "CUBLAS_WORKSPACE_CONFIG",
        "CUBLASLT_WORKSPACE_SIZE",
        "VLLM_BATCH_INVARIANT",
        "VLLM_USE_V2_MODEL_RUNNER",
    ):
        monkeypatch.delenv(key, raising=False)
    prepare_execution(config)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    assert os.environ["CUBLASLT_WORKSPACE_SIZE"] == os.environ["VLLM_BATCH_INVARIANT"] == "1"

    engine = omega_conf_to_dataclass(config.actor_rollout_ref.actor.fsdp_config)
    # Real Qwen3 architecture config, without loading weights/tokenizers or using the network.
    model = SimpleNamespace(**OmegaConf.to_container(config.actor_rollout_ref.model, resolve=True))
    model.hf_config = Qwen3Config()
    configure_math = Mock()
    monkeypatch.setattr(vllm_aligned, "configure_math", configure_math)
    vllm_aligned.validate(model, engine)
    configure_math.assert_called_once_with()
    assert engine.model_dtype == "fp32"
    assert engine.mixed_precision == {
        "param_dtype": "bfloat16",
        "reduce_dtype": "float32",
        "buffer_dtype": "float32",
    }


def test_trainer_metric_parser():
    text = (
        "unrelated startup line\n"
        "step:0 - step/outer:0 - eval/heldout:1\n"
        "step:1 - step/outer:1 - step/update:1 - optim/actor/loss:3\n"
        "(TaskRunner pid=12) step:1 - timing_s/gen:20.0 - timing_s/teacher_forward:4 - timing_s/anchor:2"
        " - timing_s/update_actor:30 - timing_s/step:60 - training/global_step:1\n"
        "step:2 - timing_s/gen:10 - timing_s/teacher_forward:3 - timing_s/anchor:1"
        " - timing_s/update_actor:15 - timing_s/step:30 - training/global_step:2\n"
    )
    summary = training.parse_trainer_log(text)
    assert [r["outer"] for r in summary["outers"]] == [1, 2]
    assert summary["outer_1_vs_outer_2"]["timing_s/step"]["outer_2_over_outer_1"] == 0.5
    assert summary["outers"][0]["metrics"]["timing_s/teacher_forward"] == 4
    current = (
        "\x1b[36m(TaskRunner pid=7) step:16 - step/outer:1 - perf/timing/rollout_pipeline_seconds:2e1"
        " - perf/timing/teacher_forward_seconds:4 - perf/timing/anchor_seconds:2"
        " - perf/timing/update_actor_seconds:30 - perf/timing/outer_step_seconds:60\x1b[0m\n"
        "step:32 - step/outer:2 - perf/timing/rollout_pipeline_seconds:10"
        " - perf/timing/teacher_forward_seconds:3 - perf/timing/anchor_seconds:1"
        " - perf/timing/update_actor_seconds:15 - perf/timing/outer_step_seconds:30\n"
    )
    summary = training.parse_trainer_log(current)
    assert [r["outer"] for r in summary["outers"]] == [1, 2]
    assert summary["outer_1_vs_outer_2"]["perf/timing/outer_step_seconds"]["outer_2_over_outer_1"] == 0.5
    assert training.parse_trainer_log("startup failed")["outers"] == []


def test_variants_and_slice():
    bf16 = asdict(evaluation.VARIANTS["bf16_grouped_094_s256"])
    fp8 = asdict(evaluation.VARIANTS["fp8_grouped_094_s256"])
    assert bf16.pop("kv_cache_dtype") == "auto"
    assert fp8.pop("kv_cache_dtype") == "fp8"
    assert bf16 == fp8
    assert bf16["max_num_seqs"] == 256
    assert bf16["gpu_memory_utilization"] == 0.94
    questions = [dict(dataset=ds, id=i) for ds in ["b", "a"] for i in [3, 1, 2]]
    assert evaluation.select_slice(questions, {}, None) is questions
    assert evaluation.select_slice(questions, {}, 2) == [
        dict(dataset="a", id=1),
        dict(dataset="a", id=2),
        dict(dataset="b", id=1),
        dict(dataset="b", id=2),
    ]
    with pytest.raises(ValueError):
        evaluation.select_slice(questions, {}, 0)


def evaluation_args(tmp_path):
    return SimpleNamespace(
        config=tmp_path / "config.json",
        output=tmp_path / "output",
        variant="bf16_grouped_094_s256",
        max_per_dataset=2,
        workers=32,
        lcb_max_batch_size=5,
        gpus="4,5",
        num_shards=2,
    )


@pytest.mark.parametrize("failure", [False, True])
def test_shard_launch_and_failure(tmp_path, monkeypatch, failure):
    args = evaluation_args(tmp_path)
    launched, merged = [], []

    class Process:
        def __init__(self, command, **kwargs):
            self.args = command
            self.index = len(launched)
            launched.append((command, kwargs))

        def poll(self):
            return 7 if failure and self.index == 1 else 0

        def wait(self):
            return self.poll()

    monkeypatch.setattr(evaluation.subprocess, "Popen", Process)
    monkeypatch.setattr(evaluation, "merge_generation_shards", lambda *args: merged.append(args))
    if failure:
        with pytest.raises(subprocess.CalledProcessError):
            evaluation.run_shards(args, [], {}, {}, {})
        assert not merged
    else:
        timings, makespan = evaluation.run_shards(args, [], {}, {}, {})
        assert len(timings) == 2
        assert makespan >= 0
        assert len(merged) == 1
        assert merged[0][0] == [args.output / "shards/shard-0-of-2", args.output / "shards/shard-1-of-2"]
    assert [entry[1]["env"]["CUDA_VISIBLE_DEVICES"] for entry in launched] == ["4", "5"]
    for index, (command, kwargs) in enumerate(launched):
        assert command[command.index("--shard-index") + 1] == str(index)
        assert command[command.index("--num-shards") + 1] == "2"
        assert kwargs["env"]["TMPDIR"] == str(evaluation._short_tmpdir(args.output))
    assert evaluation.child_environment(args, "")["CUDA_VISIBLE_DEVICES"] == ""


def test_evaluation_all_dry_run(tmp_path):
    args = evaluation_args(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            evaluation.__name__,
            "--config",
            str(args.config),
            "--variant",
            args.variant,
            "--output",
            str(args.output),
            "--phase",
            "all",
            "--gpus",
            args.gpus,
            "--num-shards",
            "2",
            "--dry-run",
        ],
        cwd=training.REPOSITORY,
        text=True,
        capture_output=True,
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )
    plan = json.loads(result.stdout)
    assert [p["gpu"] for p in plan["processes"]] == ["4", "5", ""]
    score = plan["processes"][-1]["command"]
    assert score[score.index("--phase") + 1] == "score"
    assert score[score.index("--workers") + 1] == "32"
    assert not args.output.exists()


def test_all_phase_scores_after_merge_and_records_summary(tmp_path, monkeypatch):
    args = evaluation_args(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--config",
            str(args.config),
            "--variant",
            args.variant,
            "--output",
            str(args.output),
            "--phase",
            "all",
            "--gpus",
            "4,5",
            "--num-shards",
            "2",
        ],
    )
    for key in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.setenv(key, os.environ.get(key, str(tmp_path)))
    monkeypatch.setattr(evaluation.tempfile, "tempdir", evaluation.tempfile.tempdir)
    config = dict(model=dict(path="unused"), canonical=True, primary_sample0=[])
    monkeypatch.setattr(evaluation, "workload", lambda path: (config, [], {}, {}, {}))
    events = []

    def shards(*unused):
        events.append("merged")
        args.output.mkdir(parents=True, exist_ok=True)
        rows = [dict(dataset="math", source_id="one", sample_index=i, response_tokens=10) for i in range(2)]
        (args.output / "responses.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        (args.output / "generation-timing.json").write_text(json.dumps(dict(makespan_seconds=2, shards=[])))
        return [dict(index=0, wall_seconds=1), dict(index=1, wall_seconds=2)], 2.0

    def score(command, **kwargs):
        assert events == ["merged"]
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert command[command.index("--phase") + 1] == "score"
        assert command[command.index("--workers") + 1] == "32"
        (args.output / "metrics.json").write_text('{"accuracy": 0.5}')
        events.append("scored")

    monkeypatch.setattr(evaluation, "run_shards", shards)
    monkeypatch.setattr(evaluation.subprocess, "run", score)
    evaluation.main()
    summary = json.loads((args.output / "benchmark-all.json").read_text())
    assert events == ["merged", "scored"]
    assert summary["makespan_seconds"] == 2.0
    assert summary["responses"] == summary["unique_slots"] == 2
    assert summary["output_tokens"] == 20
    assert summary["e2e_tok_per_s"] > 0
    assert len(summary["shards"]) == 2
    assert summary["metrics"] == dict(accuracy=0.5)
