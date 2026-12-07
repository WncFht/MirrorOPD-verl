# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU integration checks against local campaign inputs; never starts a GPU job."""

import json

import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from examples.mirroropd.launchers.accuracy_protocols import SPECS, protocol
from examples.mirroropd.launchers.offline_evaluation import read_config, workload
from examples.mirroropd.research.studies.rkl_optimizers import rprox_5outer_pilot as pilot


@pytest.fixture(scope="module")
def model():
    config = OmegaConf.load(pilot.BASELINE / "config.yaml")
    return config.actor_rollout_ref.model.path


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return pilot.freeze_source(pilot.REPOSITORY, tmp_path_factory.mktemp("pilot") / "source")


def test_prepare_six_fresh_arms(tmp_path, snapshot):
    root = tmp_path / "campaign"
    plan = pilot.prepare(root, source=snapshot)
    assert plan["selected_arms"] == list(pilot.ARMS)
    assert plan["heldout_updates"] == [0, 16, 32, 48, 64, 80]
    assert plan["on_online_error"] == "raise"
    baseline = OmegaConf.load(pilot.BASELINE / "config.yaml")
    for name, objective in pilot.ARMS.items():
        config = OmegaConf.load(root / name / "config.yaml")
        actor, trainer = config.actor_rollout_ref.actor, config.trainer
        assert actor.ppo_epochs == 16
        assert actor.ppo_mini_batch_size == config.data.train_batch_size == 256
        assert actor.optim.lr == 1e-6
        assert trainer.total_training_steps == trainer.update_budget.total == 80
        assert trainer.save_freq == trainer.update_budget.save_every == 16
        assert trainer.evaluation.heldout_cadence == "outer"
        assert trainer.n_gpus_per_node == 8 and trainer.nnodes == 1
        assert trainer.logger == ["console", "swanlab", "file"]
        assert trainer.resume_mode == "disable" and trainer.resume_from_path is None
        assert config.data.max_response_length == config.actor_rollout_ref.rollout.response_length == 16384
        assert config.data.train_files == baseline.data.train_files
        assert trainer.evaluation.compact_panel == baseline.trainer.evaluation.compact_panel
        assert trainer.rollout_data_dir == str(root / name / "rollouts")
        env = config.ray_kwargs.ray_init.runtime_env.env_vars
        assert env.SWANLAB_MODE == "cloud"
        assert "SWANLAB_API_KEY" not in env and "SWANLAB_RUN_ID" not in env
        assert env.PYTHONPATH.split(":")[0] == str(snapshot)
        assert config.ray_kwargs.ray_init.runtime_env.py_executable.endswith(".venv-vllm028/bin/python")
        for key, value in objective.items():
            actual = OmegaConf.select(config.distillation.distillation_loss, key)
            assert (OmegaConf.to_container(actual) if OmegaConf.is_config(actual) else actual) == value
        setting = pilot.read(root / name / "setting.json")
        assert (setting["updates"], setting["batch"], setting["reuse"], setting["outers"]) == (80, 256, 16, 5)
    with pytest.raises(FileExistsError):
        pilot.prepare(root, source=snapshot)


def test_subset_and_online_fail_fast(tmp_path, snapshot, monkeypatch):
    plan = pilot.prepare(tmp_path / "subset", source=snapshot, arms=["full-tv", "rprox-bhatt"])
    assert plan["selected_arms"] == ["full-tv", "rprox-bhatt"]
    monkeypatch.delenv("SWANLAB_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="SWANLAB_API_KEY"):
        pilot.submit(tmp_path / "subset")


def test_bind_real_multidomain_prompts(tmp_path, model):
    pilot.bind_multidomain_model(tmp_path, model)
    config, specs, protocols = read_config(tmp_path / "evaluation.json")
    assert set(specs) == set(pilot.DOMAINS)
    assert set(protocols) == {"math", "code", "if", "science"}
    assert config["primary_sample0"] == ["MATH-500"]
    _, questions, _, _, _ = workload(tmp_path / "evaluation.json")
    assert len(questions) == sum(pilot.DOMAINS.values())
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    for name, count in pilot.DOMAINS.items():
        domain, verifier, n = SPECS[name]
        spec = specs[name]
        assert (spec.domain, spec.verifier, spec.n, spec.protocol) == (domain, verifier, n, domain)
        assert protocols[domain].metadata() == protocol(domain).metadata()
        rows = pq.read_table(pilot.QUESTIONS / f"{name}.parquet").to_pylist()
        selected = [q for q in questions if q["dataset"] == name]
        assert len(selected) == count
        for original, bound in zip(rows, selected, strict=True):
            assert bound["ground_truth"] == original["ground_truth"]
            assert bound["id"] == original["id"]
            assert bound["prompt_ids"] == tokenizer.apply_chat_template(
                original["prompt"], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False
            )
            assert 0 < len(bound["prompt_ids"]) <= protocols[domain].prompt_limit


@pytest.mark.parametrize("arm", ["rkl", "fkl"])
def test_existing_u80_optimizer_identity(arm):
    checkpoint = pilot.BASE_RUN / f"qwen4bi-{arm}-full-b256-r16/checkpoints/global_step_5"
    evidence = pilot.checkpoint_step(checkpoint)
    # KeepModelSnapshots removes trainer_state when demoting to model_only.
    # snapshot.applied_update was copied from trainer_state.actor_optimizer_step.
    assert evidence and set(evidence.values()) == {80}
    if (checkpoint / "trainer_state.json").exists():
        assert pilot.read(checkpoint / "trainer_state.json")["actor_optimizer_step"] == 80
    else:
        assert pilot.read(checkpoint / "snapshot.json") == {"kind": "model_only", "applied_update": 80}


def test_score_aggregation_requires_all_samples(tmp_path):
    questions = [dict(dataset=name, id=name) for name in pilot.DOMAINS]
    scores = [
        dict(dataset=q["dataset"], source_id=q["id"], sample_index=i, score=int(i == 0))
        for q in questions
        for i in range(SPECS[q["dataset"]][2])
    ]
    path = tmp_path / "scores.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in scores))
    metrics = pilot.score_metrics(path, questions)
    for name, value in metrics.items():
        assert value["avg_at_k"] == 1 / SPECS[name][2]
        assert value["pass_at_k"] == 1
    path.write_text("\n".join(json.dumps(row) for row in scores[:-1]))
    with pytest.raises(ValueError, match="Incomplete"):
        pilot.score_metrics(path, questions)
