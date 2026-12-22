# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit and contract tests for examples.mirroropd.benchmarks."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from hydra import compose, initialize_config_dir

from examples.mirroropd import paths
from examples.mirroropd.benchmarks import (
    _cuda,
    offline_eval_gpu,
    operators_cuda,
    outer_training_8gpu,
    replay_eval_pool,
    replay_packing,
)
from examples.mirroropd.launchers.policy import REWARD_FUNC_NAME, REWARD_PKG_PATH

EXPECTED_PROFILES = [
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


# ---------------------------------------------------------------------------
# 1. outer_training_8gpu Tests
# ---------------------------------------------------------------------------


def test_outer_training_safe_output_injectable_root(tmp_path: Path) -> None:
    candidate = tmp_path / "run_out"
    with pytest.raises(ValueError, match="temporary directory"):
        outer_training_8gpu.safe_output(candidate)
    assert outer_training_8gpu.safe_output(candidate, allowed_root=tmp_path) == candidate.resolve()
    with pytest.raises(ValueError, match="allowed_root"):
        outer_training_8gpu.safe_output(tmp_path.parent / "escape", allowed_root=tmp_path)


@pytest.mark.parametrize("profile,loss,backend,forward,deterministic,routing,cache,budget", EXPECTED_PROFILES)
def test_outer_training_all_11_profiles_and_hydra_compose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    loss: str,
    backend: str,
    forward: str,
    deterministic: bool,
    routing: str,
    cache: int,
    budget: int,
) -> None:
    monkeypatch.setenv("MIRROROPD_DISABLE_LOCAL_VENV", "1")
    output = tmp_path / profile
    plan = outer_training_8gpu.main(
        ["--profile", profile, "--output", str(output), "--dry-run"],
        allowed_output_root=tmp_path,
    )
    assert not output.exists()
    env, overrides = plan["env"], plan["overrides"]
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
    assert env["RAY_TMPDIR"] == f"/dev/shm/ray-bench-{profile}"
    assert plan["unset_env"] == ["RAY_ADDRESS"]
    assert env["MIRROROPD_HIDDEN_CACHE_MAX_BYTES"] == str(cache)
    assert env["PYTHONPATH"] == str(paths.REPO_ROOT)

    assert overrides["distillation.distillation_loss.loss_mode"] == loss
    assert overrides["distillation.distillation_loss.full_vocab.backend"] == backend
    assert overrides["actor_rollout_ref.actor.fsdp_config.forward_implementation"] == forward
    assert overrides["actor_rollout_ref.rollout.full_determinism"] is deterministic
    assert overrides["actor_rollout_ref.rollout.routing_policy"] == routing
    assert overrides["actor_rollout_ref.actor.ppo_max_token_len_per_gpu"] == budget
    assert overrides["reward.custom_reward_function.path"] == REWARD_PKG_PATH
    assert overrides["reward.custom_reward_function.name"] == REWARD_FUNC_NAME
    assert overrides["rollout_model_resolver"] == "examples.mirroropd.assets.registry.rollout_model_path"
    assert "20261122" not in overrides["data.train_files"][0]
    assert overrides["data.train_files"][0] == str(paths.data_root() / "math/DAPO/train.parquet")
    assert overrides["data.val_files"][0] == str(paths.data_root() / "math/MATH-500/test.parquet")
    assert "Qwen3-1.7B" in overrides["actor_rollout_ref.model.path"]
    assert "Qwen3-4B-Instruct-2507" in overrides["distillation.teacher_models.teacher_model.model_path"]

    with initialize_config_dir(config_dir=str(paths.REPO_ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=plan["command"][3:])
    from verl.trainer.ppo.v1.reuse import build_training_control
    from verl.utils.config import validate_sampled_token_distillation

    validate_sampled_token_distillation(config)
    update_budget, controller = build_training_control(config)
    assert update_budget.total == 32
    assert update_budget.epochs(0, controller.current) == 16


def test_outer_training_flags_reward_pkg_load_and_log_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from omegaconf import OmegaConf
    from transformers import Qwen3Config

    from verl.models.transformers import vllm_aligned
    from verl.utils import omega_conf_to_dataclass
    from verl.utils.import_utils import load_module

    monkeypatch.setenv("MIRROROPD_DISABLE_LOCAL_VENV", "1")
    custom_train = tmp_path / "custom_train.parquet"
    args = outer_training_8gpu.parser().parse_args(
        [
            "--profile",
            "sampled_opt_anchor",
            "--output",
            str(tmp_path / "sampled"),
            "--train-file",
            str(custom_train),
            "--token-budget",
            "98304",
            "--fused-backend",
            "triton",
            "--use-liger",
            "--torch-compile",
            "--timeline",
            "--torch-profile",
        ]
    )
    plan = outer_training_8gpu.build_plan(args, allowed_output_root=tmp_path)
    assert plan["overrides"]["data.train_files"] == [str(custom_train.resolve())]
    assert plan["env"]["VERL_E2E_TIMELINE_DIR"] == str((tmp_path / "sampled/timeline").resolve())

    # Dynamic reward package loading via pkg://
    reward_mod = load_module(plan["overrides"]["reward.custom_reward_function.path"])
    assert callable(getattr(reward_mod, REWARD_FUNC_NAME))

    # Invalid sampled/mirror options rejected
    for profile, extra, match in (
        ("sampled_opt_native", ["--no-behavior-logprob"], "behavior"),
        ("rkl_opt_native_fast", ["--fused-backend", "triton"], "sampled"),
        ("sampled_opt_native", ["--token-budget", "0"], "positive"),
        ("sampled_opt_anchor", ["--mirror-eta", "0"], "eta"),
    ):
        bad = outer_training_8gpu.parser().parse_args(["--profile", profile, "--output", str(tmp_path / "x"), *extra])
        with pytest.raises(ValueError, match=match):
            outer_training_8gpu.build_plan(bad, allowed_output_root=tmp_path)

    # vllm_aligned validation contract
    aligned_args = outer_training_8gpu.parser().parse_args(
        ["--profile", "rprox_opt_tii", "--output", str(tmp_path / "aligned")]
    )
    aligned_plan = outer_training_8gpu.build_plan(aligned_args, allowed_output_root=tmp_path)
    with initialize_config_dir(config_dir=str(paths.REPO_ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=aligned_plan["command"][3:])
    engine = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor.fsdp_config)
    model = SimpleNamespace(**OmegaConf.to_container(cfg.actor_rollout_ref.model, resolve=True))
    model.hf_config = Qwen3Config()
    configure_math = Mock()
    monkeypatch.setattr(vllm_aligned, "configure_math", configure_math)
    vllm_aligned.validate(model, engine)
    configure_math.assert_called_once_with()

    # Log parser handles both timing_s/ and perf/timing/
    log_text = (
        "\x1b[36mstep:16 - step/outer:1 - perf/timing/outer_step_seconds:60 "
        "- perf/timing/update_actor_seconds:30\x1b[0m\n"
        "step:32 - step/outer:2 - perf/timing/outer_step_seconds:30 - perf/timing/update_actor_seconds:15\n"
    )
    parsed = outer_training_8gpu.parse_trainer_log(log_text)
    assert [row["outer"] for row in parsed["outers"]] == [1, 2]
    assert parsed["outer_1_vs_outer_2"]["perf/timing/outer_step_seconds"]["outer_2_over_outer_1"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 2. offline_eval_gpu Tests
# ---------------------------------------------------------------------------


def test_offline_eval_variants_slice_protocol_and_safe_output(tmp_path: Path) -> None:
    bf16 = asdict(offline_eval_gpu.VARIANTS["bf16_grouped_094_s256"])
    fp8 = asdict(offline_eval_gpu.VARIANTS["fp8_grouped_094_s256"])
    assert bf16.pop("kv_cache_dtype") == "auto"
    assert fp8.pop("kv_cache_dtype") == "fp8"
    assert bf16 == fp8
    assert len(offline_eval_gpu.VARIANTS) == 6

    questions = [dict(dataset=ds, id=i) for ds in ["b", "a"] for i in [3, 1, 2]]
    assert offline_eval_gpu.select_slice(questions, {}, None) is questions
    assert offline_eval_gpu.select_slice(questions, {}, 2) == [
        dict(dataset="a", id=1),
        dict(dataset="a", id=2),
        dict(dataset="b", id=1),
        dict(dataset="b", id=2),
    ]
    with pytest.raises(ValueError):
        offline_eval_gpu.select_slice(questions, {}, 0)

    # Safe output rejects /tmp by default, accepts injectable allowed_root
    with pytest.raises(ValueError, match="temporary directory"):
        offline_eval_gpu.safe_output(tmp_path / "out")
    assert offline_eval_gpu.safe_output(tmp_path / "out", allowed_root=tmp_path) == (tmp_path / "out").resolve()

    # Exact extra_metrics protocol preservation
    from verl.trainer.evaluation.config import DatasetSpec

    datasets = {
        "MATH-500": DatasetSpec("MATH-500", "math", "math.parquet", "math", 2, "math"),
        "GPQA-Diamond": DatasetSpec("GPQA-Diamond", "science", "gpqa.parquet", "gpqa", 2, "science"),
    }
    scored = [
        {"dataset": "MATH-500", "sample_index": 0, "score": 1.0, "canonical_score": 1.0},
        {"dataset": "MATH-500", "sample_index": 1, "score": 0.0, "canonical_score": 0.5},
        {"dataset": "GPQA-Diamond", "sample_index": 0, "score": 1.0, "canonical_score": 1.0},
        {"dataset": "GPQA-Diamond", "sample_index": 1, "score": 0.0, "canonical_score": 0.0},
    ]
    metrics = offline_eval_gpu.extra_metrics(scored, datasets, canonical=True, primary_sample0=("GPQA-Diamond",))
    assert metrics == {
        "canonical/MATH-500/avg_at_n": pytest.approx(0.75),
        "four_domain_primary/GPQA-Diamond/avg_at_1": pytest.approx(1.0),
    }

    # Schema-1 config & workload integrity validation
    from verl.trainer.evaluation.artifacts import file_sha256
    from verl.trainer.evaluation.config import GenerationProtocol
    from verl.trainer.evaluation.standalone import GradingConfig

    model_dir = tmp_path / "toy_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}')
    (model_dir / "model.safetensors").write_bytes(b"stub")
    q_file = tmp_path / "questions.json"
    q_file.write_text(json.dumps([{"dataset": "MATH-500", "id": "q0", "prompt_ids": [1, 2]}]))
    cfg_file = tmp_path / "eval_cfg.json"
    cfg_payload = {
        "schema": 1,
        "model": {
            "path": str(model_dir),
            "identity": "sha-model",
            "files": offline_eval_gpu.model_inventory(model_dir),
        },
        "questions": {"path": str(q_file), "sha256": file_sha256(q_file)},
        "datasets": {"MATH-500": asdict(datasets["MATH-500"])},
        "protocols": {"math": GenerationProtocol(max_new_tokens=64, stop_token_ids=(151643,)).metadata()},
        "output": str(tmp_path / "out_eval"),
        "generation": offline_eval_gpu.VARIANTS["bf16_grouped_094_s256"].metadata(),
        "grading": asdict(GradingConfig()),
        "canonical": True,
        "primary_sample0": [],
    }
    cfg_file.write_text(json.dumps(cfg_payload))
    loaded_cfg, loaded_qs, loaded_ds, loaded_protos, loaded_inputs = offline_eval_gpu.workload(cfg_file)
    assert loaded_cfg["schema"] == 1
    assert len(loaded_qs) == 1
    assert loaded_ds["MATH-500"].verifier == "math"
    assert loaded_protos["math"].stop_token_ids == (151643,)
    assert loaded_inputs["model"] == "sha-model"


def test_offline_eval_dry_run_and_all_phase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIRROROPD_DISABLE_LOCAL_VENV", "1")
    cfg_path = tmp_path / "config.json"
    out_dir = tmp_path / "eval_out"
    plan = offline_eval_gpu.main(
        [
            "--config",
            str(cfg_path),
            "--variant",
            "bf16_grouped_094_s256",
            "--output",
            str(out_dir),
            "--phase",
            "all",
            "--gpus",
            "4,5",
            "--num-shards",
            "2",
            "--dry-run",
        ],
        allowed_output_root=tmp_path,
    )
    assert [p["gpu"] for p in plan["processes"]] == ["4", "5", ""]
    assert "examples.mirroropd.benchmarks.offline_eval_gpu" in plan["processes"][0]["command"]
    assert not out_dir.exists()

    # Run mocked all-phase end-to-end
    config = dict(model=dict(path="unused"), canonical=True, primary_sample0=[])
    monkeypatch.setattr(offline_eval_gpu, "workload", lambda path: (config, [], {}, {}, {}))
    events: list[str] = []

    def fake_shards(args, *unused):
        events.append("merged")
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = [dict(dataset="math", source_id="q0", sample_index=i, response_tokens=10) for i in range(2)]
        (out_dir / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (out_dir / "generation-timing.json").write_text(json.dumps({"makespan_seconds": 2, "shards": []}))
        return [dict(index=0, wall_seconds=1), dict(index=1, wall_seconds=2)], 2.0

    def fake_score(command, **kwargs):
        assert events == ["merged"]
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        (out_dir / "metrics.json").write_text('{"accuracy": 0.5}')
        events.append("scored")

    monkeypatch.setattr(offline_eval_gpu, "run_shards", fake_shards)
    monkeypatch.setattr(offline_eval_gpu.subprocess, "run", fake_score)
    summary = offline_eval_gpu.main(
        [
            "--config",
            str(cfg_path),
            "--variant",
            "bf16_grouped_094_s256",
            "--output",
            str(out_dir),
            "--phase",
            "all",
            "--gpus",
            "4,5",
            "--num-shards",
            "2",
        ],
        allowed_output_root=tmp_path,
    )
    assert events == ["merged", "scored"]
    assert summary["responses"] == summary["unique_slots"] == 2
    assert summary["output_tokens"] == 20
    assert summary["metrics"] == {"accuracy": 0.5}


# ---------------------------------------------------------------------------
# 3. replay_packing, replay_eval_pool, operators_cuda & _cuda Tests
# ---------------------------------------------------------------------------


def test_replay_packing_unit_and_cli(tmp_path: Path) -> None:
    groups = replay_packing.partition([100, 200, 300, 400], ranks=2)
    assert len(groups) == 2 and all(len(g) == 2 for g in groups)
    assert sorted(sum(groups, [])) == [100, 200, 300, 400]

    count, peak = replay_packing.microbatches(groups, cap=600)
    assert count >= 1 and peak <= 600
    with pytest.raises(ValueError, match="candidate cap"):
        replay_packing.microbatches(groups, cap=100)

    # Synthetic rollout directory replay
    run_dir = tmp_path / "run_a"
    raw_dir = run_dir / "rollouts/raw/outer-000001"
    raw_dir.mkdir(parents=True)
    items = [
        {"uid": "u0", "prompt_ids": [1, 2], "response_ids": [3, 4, 5], "finish_reason": "stop"},
        {"uid": "u1", "prompt_ids": [1, 2, 3], "response_ids": [4, 5, 6, 7], "finish_reason": "length"},
    ]
    for item in items:
        payload = {
            **item,
            "submission_outer": 1,
            "min_weight_version": 0,
            "max_weight_version": 0,
            "response_logprobs": [-0.1] * len(item["response_ids"]),
            "response_mask": [1] * len(item["response_ids"]),
        }
        raw = json.dumps(payload).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        (raw_dir / f"{digest}.json.gz").write_bytes(gzip.compress(raw))

    (run_dir / "rollouts/1.jsonl").write_text("\n".join(json.dumps({"uid": f"{it['uid']}_0"}) for it in items) + "\n")
    metrics = {
        "step/outer": 1,
        "step/optimizer": 2,
        "rollout/response_tokens": 7,
        "rollout/response_count": 2,
        "rollout/finish_reason/stop_count": 1,
        "rollout/finish_reason/length_count": 1,
        "perf/load_balance/balanced_min": 5,
        "perf/load_balance/balanced_max": 7,
        "perf/timing/outer_step_seconds": 12.5,
    }
    pool = SimpleNamespace(map=lambda fn, seq, chunksize=1: [fn(x) for x in seq])
    rec = replay_packing.replay(run_dir, metrics, pool, ranks=2, caps=(16,))
    assert rec["outer"] == 1 and rec["tokens"] == 7 and rec["batches_16"] == 1 and rec["peak_tokens_16"] == 7

    # Corrupt digest rejected
    bad_file = raw_dir / "deadbeef.json.gz"
    bad_file.write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError, match="Corrupt raw record"):
        replay_packing.read_file(bad_file)

    # CLI --help works cleanly
    res = subprocess.run(
        [sys.executable, "-m", "examples.mirroropd.benchmarks.replay_packing", "--help"],
        cwd=paths.REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--output" in res.stdout


def test_replay_eval_pool_end_to_end_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from verl.trainer.evaluation.artifacts import identity
    from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
    from verl.trainer.evaluation.jsonl import dump
    from verl.trainer.evaluation.standalone import input_binding, summarize

    questions = [
        {"dataset": "MATH-500", "id": "q0", "prompt_ids": [1, 2, 3]},
        {"dataset": "MATH-500", "id": "q1", "prompt_ids": [4, 5]},
    ]
    datasets = {"MATH-500": DatasetSpec("MATH-500", "math", "math.parquet", "math", 1, "math")}
    protocols = {"math": GenerationProtocol(max_new_tokens=16, stop_token_ids=(151643, 151645))}
    qhash = "qhash-synthetic"
    model_sha = "model-sha-synthetic"
    inputs = {"model": model_sha, "questions": qhash, "canonical": True, "primary_sample0": []}

    source = tmp_path / "source_eval"
    source.mkdir()
    dump(source / "inputs.json", input_binding(inputs, datasets, protocols))

    rows = []
    scores = []
    for q in questions:
        key = (q["dataset"], q["id"], 0)
        row_id = identity([model_sha, key])
        row = {
            "id": row_id,
            "dataset": q["dataset"],
            "source_id": q["id"],
            "sample_index": 0,
            "seed": protocols["math"].sample_seed(*key),
            "protocol_id": protocols["math"].protocol_id,
            "prompt_ids": q["prompt_ids"],
            "response_ids": [10, 11, 151645],
            "response_tokens": 3,
            "response_text": r"\boxed{42}",
            "finish_reason": "stop",
        }
        rows.append(row)
        scores.append(
            {
                "id": row_id,
                "dataset": q["dataset"],
                "source_id": q["id"],
                "sample_index": 0,
                "status": "ok",
                "score": 1.0,
                "canonical_score": 1.0,
                "response_tokens": 3,
                "finish_reason": "stop",
                "parsed": "42",
                "ground_truth": "42",
            }
        )
    (source / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (source / "scores.jsonl").write_text("\n".join(json.dumps(s) for s in scores) + "\n")
    assert summarize(
        source,
        questions,
        datasets,
        protocols,
        lambda sc, ds: replay_eval_pool._extra_metrics(sc, ds, canonical=True, primary_sample0=[]),
        raw=rows,
    )
    (source / "summary.json").write_text((source / "metrics.json").read_text())

    monkeypatch.setattr(
        replay_eval_pool.evaluation,
        "load_suite_questions",
        lambda suite: (questions, datasets, protocols, qhash),
    )
    out_report = tmp_path / "replay_report.json"
    result = replay_eval_pool.replay(source, out_report, workers=2, suite="math5_n32")
    assert result["rows"] == 2
    assert result["tokens"] == 6
    assert result["response_equality"] is True
    assert result["summary_equality"] is True
    assert json.loads(out_report.read_text())["rows"] == 2

    res = subprocess.run(
        [sys.executable, "-m", "examples.mirroropd.benchmarks.replay_eval_pool", "--help"],
        cwd=paths.REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--suite" in res.stdout


def test_operators_cuda_cli_help_and_cpu_helpers(tmp_path: Path) -> None:
    for sub_args in (
        ["--help"],
        ["robust-prox", "--help"],
        ["vllm-aligned", "--help"],
        ["prefix-budget", "--help"],
    ):
        res = subprocess.run(
            [sys.executable, "-m", "examples.mirroropd.benchmarks.operators_cuda", *sub_args],
            cwd=paths.REPO_ROOT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            text=True,
            capture_output=True,
            check=True,
        )
        assert "usage:" in res.stdout.lower()

    parser = operators_cuda.build_parser()
    ns_rprox = parser.parse_args(["robust-prox", "--tokens", "512"])
    assert ns_rprox.subcommand == "robust-prox" and ns_rprox.tokens == 512 and ns_rprox.vocab == 151936

    ns_aligned = parser.parse_args(["vllm-aligned", "--lengths", "1024", "512"])
    assert ns_aligned.subcommand == "vllm-aligned" and ns_aligned.lengths == [1024, 512]

    ns_prefix = parser.parse_args(["prefix-budget", "--output", str(tmp_path / "pb.json"), "--rows", "64"])
    assert ns_prefix.subcommand == "prefix-budget" and ns_prefix.rows == 64

    # CPU numerical sanity on prefix_budget_reference
    p = torch.randn(4, 16)
    q = p.clone()
    actions = torch.arange(4)
    ref = operators_cuda.prefix_budget_reference(p, q, actions)
    assert ref.shape == (4, 8)
    assert torch.isfinite(ref).all()
    # Identical p == q => col 6 ((p - q) * u).sum == 0
    assert torch.allclose(ref[:, 6], torch.zeros(4, dtype=torch.float64), atol=1e-12)

    # _cuda argument validation
    with pytest.raises(ValueError, match="warmup"):
        _cuda.sync_time_ms(lambda: None, warmup=-1)
    with pytest.raises(ValueError, match="repeats"):
        _cuda.benchmark_cuda_fn(lambda: None, repeats=0)
