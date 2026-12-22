# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise canonical launch commands and real evaluation/checkpoint contracts on CPU."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from examples.mirroropd import paths
from examples.mirroropd.launchers import config_builder, hq, train
from examples.mirroropd.launchers import eval as evaluation
from verl.experimental.rollout_policy.identity import checkpoint_identity
from verl.trainer.evaluation.artifacts import identity
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
from verl.trainer.evaluation.standalone import input_binding
from verl.trainer.ppo.v1.reuse import ReuseController, ReuseOptions


def formal_config(tmp_path):
    return {
        "trainer": {
            "logger": ["console", "swanlab"],
            "use_v1": True,
            "default_local_dir": str(tmp_path / "ckpts"),
            "rollout_data_dir": str(tmp_path / "rollouts"),
            "evaluation": {
                "_target_": "verl.trainer.evaluation.coordinator.EvaluationCoordinator",
                "output": str(tmp_path / "evaluation"),
                "bootstrap": str(tmp_path / "bootstrap"),
                "datasets": [],
                "protocols": {},
                "accuracy_enabled": False,
                "schedules": {"banks": {"at": [0], "every": 1}},
            },
        },
        "actor_rollout_ref": {"model": {"path": "student"}},
    }


def checkpoint(root, update=80):
    actor = root / "actor"
    actor.mkdir(parents=True)
    for rank in range(2):
        for kind in ("model", "optim", "extra_state"):
            (actor / f"{kind}_world_size_2_rank_{rank}.pt").write_bytes(b"state")
    (root / "data.pt").write_bytes(b"loader")
    (root / "trainer_state.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "global_step": 5,
                "actor_optimizer_step_attempts": update,
                "actor_optimizer_step": update,
            }
        )
    )
    (root / "reuse_control.json").write_text(
        json.dumps(
            {
                "version": 1,
                "budget": {"total": update, "eval_every": 20, "save_every": 20},
                "completed": update,
                "controller": ReuseController(16, ReuseOptions(mode="fixed")).state_dict(),
            }
        )
    )
    return root


def model_snapshot(root, update=80):
    actor = root / "actor"
    actor.mkdir(parents=True)
    (actor / "model_world_size_1_rank_0.pt").write_bytes(b"model")
    (root / "snapshot.json").write_text(json.dumps({"kind": "model_only", "applied_update": update}))
    return root


def model(root):
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "model.safetensors").write_bytes(b"weights")
    return root


def test_paths_and_explicit_secret_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("MIRROROPD_STORE", raising=False)
    assert paths.workspace_root() == tmp_path
    assert paths.eval_dir("exp", 80, "math5_n32") == tmp_path / "mirroropd_store/models/exp/evals/u80/math5_n32"
    monkeypatch.setenv("SWANLAB_API_KEY", "ambient")
    assert paths.load_swanlab_key({"SWANLAB_API_KEY": "explicit"}) == "explicit"
    secret = tmp_path / ".secrets"
    secret.mkdir()
    (secret / "swanlab_api_key").write_text("file-key")
    assert paths.load_swanlab_key({"MIRROROPD_WORKSPACE": str(tmp_path)}) == "file-key"


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/../../escape", "", "."])
def test_storage_containment(monkeypatch, tmp_path, name):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    for resolver in (paths.model_dir, paths.analysis_dir, paths.tmp_dir):
        with pytest.raises(ValueError):
            resolver(name)
    with pytest.raises(ValueError):
        paths.eval_dir("exp", 80, name)
    with pytest.raises(ValueError):
        paths.ckpt_dir("exp", name)


def test_storage_symlink_escape(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    paths.models_root().mkdir(parents=True)
    (paths.models_root() / "escape").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        paths.model_dir("escape/child")


def test_nested_worktree_workspace(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=T",
            "-c",
            "user.email=t@example.org",
            "commit",
            "--allow-empty",
            "-m",
            "init",
        ],
        check=True,
        capture_output=True,
    )
    worktree = repo / "nested/checkouts/test"
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "--detach", str(worktree)], check=True, capture_output=True
    )
    monkeypatch.delenv("MIRROROPD_WORKSPACE", raising=False)
    monkeypatch.setattr(paths, "REPO_ROOT", worktree)
    assert paths.workspace_root() == tmp_path


def test_real_trainer_policy(tmp_path):
    cfg = formal_config(tmp_path)
    config_builder.validate_run_policy(cfg, env={"SWANLAB_MODE": "cloud"})
    for mutation, message in [
        ({"logger": ["console"]}, "swanlab"),
        ({"use_v1": False}, "raw rollout"),
        ({"evaluation": None}, "trainer.evaluation"),
    ]:
        bad = {"trainer": {**cfg["trainer"], **mutation}}
        with pytest.raises(ValueError, match=message):
            config_builder.validate_run_policy(bad)
    for value in ("inner",):
        cfg["trainer"]["evaluation"]["heldout_cadence"] = value
        with pytest.raises(ValueError, match="inner-update"):
            config_builder.validate_run_policy(cfg)
    cfg["trainer"]["evaluation"].pop("heldout_cadence")
    cfg["trainer"]["evaluation"]["schedules"]["banks"] = {"every": 1}
    with pytest.raises(ValueError, match="initially"):
        config_builder.validate_run_policy(cfg)


def test_train_executes_saved_effective_config(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    cfg = {"trainer": {"logger": ["console"]}, "actor_rollout_ref": {"model": {"path": "initial"}}, "data": {"seed": 7}}
    calls = []
    monkeypatch.setattr(train, "_git_commit", lambda: "test")
    monkeypatch.setattr(train.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    out = train.run_train(
        "smoke", cfg, tmp=True, env={"RAY_ADDRESS": "stale"}, model_path="actual", overrides=["data.seed=9"]
    )
    cmd, kw = calls[0]
    assert cmd[-4:] == ["--config-path", str(out), "--config-name", "config"]
    saved = OmegaConf.load(out / "config.yaml")
    assert saved.actor_rollout_ref.model.path == "actual" and saved.data.seed == 9
    assert saved.trainer.logger == ["console"]
    assert "RAY_ADDRESS" not in kw["env"] and "SWANLAB_API_KEY" not in kw["env"]
    assert cfg["data"]["seed"] == 7
    with pytest.raises(ValueError, match="swanlab"):
        train.run_train("bad", cfg, tmp=True, overrides=["trainer.logger=[console,swanlab]"])
    with pytest.raises(ValueError, match="must be under"):
        train.run_train("escape", cfg, tmp=True, overrides=[f"trainer.default_local_dir={tmp_path / 'outside'}"])


def test_formal_explicit_key_and_online_receipt(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    monkeypatch.setenv("SWANLAB_API_KEY", "ambient")
    monkeypatch.setattr(train, "_git_commit", lambda: "test")

    def execute(cmd, **kw):
        assert kw["env"]["SWANLAB_API_KEY"] == "explicit"
        Path(kw["env"]["MIRROROPD_RUN_RECEIPT"]).write_text(
            json.dumps({"mode": "cloud", "uploaded": True, "url": "https://swanlab.cn/run/test"})
        )

    monkeypatch.setattr(train.subprocess, "run", execute)
    out = train.run_train("formal", formal_config(tmp_path), env={"SWANLAB_API_KEY": "explicit"})
    assert json.loads((out / "meta.json").read_text())["swanlab_url"] == "https://swanlab.cn/run/test"


def test_checkpoint_fork_alias_and_atomic_failure(monkeypatch, tmp_path):
    src = checkpoint(tmp_path / "source/global_step_5")
    dst = train.fork_checkpoint(src, tmp_path / "fork/u80", expected_update=80, target_total_steps=160)
    assert dst.name == "global_step_5"
    assert train.resolve_checkpoint(tmp_path / "fork/u80") == dst
    assert (src / "data.pt").stat().st_ino == (dst / "data.pt").stat().st_ino
    assert json.loads((src / "reuse_control.json").read_text())["budget"]["total"] == 80
    assert json.loads((dst / "reuse_control.json").read_text())["budget"]["total"] == 160
    monkeypatch.setattr(train.os, "link", Mock(side_effect=OSError("hardlink failure")))
    with pytest.raises(OSError):
        train.fork_checkpoint(src, tmp_path / "failed")
    assert not (tmp_path / "failed").exists() and not list(tmp_path.glob(".failed.*"))


def test_model_snapshot_resolution_publication_and_export(monkeypatch, tmp_path):
    ckpts = tmp_path / "ckpts"
    snapshot = model_snapshot(ckpts / "global_step_80")
    assert train.resolve_checkpoint(ckpts / "u80") == snapshot.resolve()
    assert train._validate_checkpoint(snapshot)["actor_optimizer_step"] == 80
    train.publish_checkpoints(ckpts)
    assert (ckpts / "u80").resolve() == snapshot.resolve()

    (snapshot / "actor" / "model_world_size_1_rank_0.pt").write_bytes(b"weights")
    monkeypatch.setattr(train, "_has_hf_weights", lambda path: (path / "model.safetensors").is_file())

    def fake_merge(cmd, **kwargs):
        target = Path(cmd[cmd.index("--target_dir") + 1])
        (target / "model.safetensors").write_bytes(b"hf")

    monkeypatch.setattr(train.subprocess, "run", fake_merge)
    exported = train.export_hf(ckpts / "u80", tmp_path / "hf")
    assert (exported / "export_source.json").is_file()


def test_outer_step_and_update_are_independent_with_export_directory(tmp_path):
    ckpts = tmp_path / "ckpts"
    native = model_snapshot(ckpts / "global_step_2", update=32)
    hf = ckpts / "u32" / "hf"
    hf.mkdir(parents=True)
    receipt = hf / "export_source.json"
    receipt.write_text(json.dumps({"source": str(native.resolve())}))
    assert train.resolve_checkpoint(ckpts / "u32") == native
    assert train._validate_checkpoint(native)["actor_optimizer_step"] == 32
    train.publish_checkpoints(ckpts)
    assert not (ckpts / "u32").is_symlink()
    (ckpts / "u80").symlink_to(native)
    with pytest.raises(ValueError, match="different checkpoint"):
        train.resolve_checkpoint(ckpts / "u80")
    receipt.write_text(json.dumps({"source": str(tmp_path / "other")}))
    with pytest.raises(FileExistsError):
        train.publish_checkpoints(ckpts)
    (native / "snapshot.json").write_text(json.dumps({"kind": "model_only", "global_step": 3, "applied_update": 32}))
    with pytest.raises(ValueError, match="outer step"):
        train._validate_checkpoint(native)


def test_snapshot_resume_discovers_unaliased_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    ckpts = paths.model_dir("snap-resume") / "ckpts"
    model_snapshot(ckpts / "global_step_60", update=60)
    tasks = hq.build_workflow_tasks(exp_name="snap-resume", steps=[60], mode="eval_only", include_train=False)
    export = next(task for task in tasks if task["name"] == "export")
    assert export["command"][export["command"].index("--src") + 1] == str((ckpts / "global_step_60").resolve())


@pytest.mark.parametrize(
    "missing",
    [
        "data.pt",
        "actor/model_world_size_2_rank_1.pt",
        "actor/optim_world_size_2_rank_0.pt",
        "actor/extra_state_world_size_2_rank_1.pt",
    ],
)
def test_fork_rejects_incomplete_states(tmp_path, missing):
    src = checkpoint(tmp_path / "global_step_5")
    (src / missing).write_bytes(b"")
    with pytest.raises(ValueError):
        train.fork_checkpoint(src, tmp_path / "dst")
    assert not (tmp_path / "dst").exists()


def test_fork_requires_controller_and_remaining_budget(tmp_path):
    src = checkpoint(tmp_path / "global_step_5")
    with pytest.raises(ValueError, match="budget"):
        train.fork_checkpoint(src, tmp_path / "dst", target_total_steps=80)
    (src / "reuse_control.json").unlink()
    with pytest.raises(ValueError, match="controller"):
        train.fork_checkpoint(src, tmp_path / "dst", target_total_steps=160)


def test_hf_export_rejects_index_only_and_unbound_outputs(monkeypatch, tmp_path):
    src = checkpoint(tmp_path / "global_step_5")
    hf = tmp_path / "hf"
    hf.mkdir()
    (hf / "config.json").write_text("{}")
    (hf / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "missing.safetensors"}}))
    assert not train._has_hf_weights(hf)
    with pytest.raises(ValueError, match="existing HF"):
        train.export_hf(src, hf)

    def merge(cmd, **kw):
        out = Path(cmd[-1])
        (out / "config.json").write_text("{}")
        (out / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setattr(train.subprocess, "run", merge)
    dst = train.export_hf(src, tmp_path / "complete")
    assert train.export_hf(src, dst) == dst
    (src / "actor/model_world_size_2_rank_0.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="existing HF"):
        train.export_hf(src, dst)


def test_list_benchmark_contract(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    root = paths.benchmarks_root()
    root.mkdir()
    groups = {
        "math5": {"MATH-500": 4, "AMC23": 32, "AIME24": 32, "AIME25": 32, "AIME26": 32},
        "ood3": {"LCBv5": 10, "GPQA-Diamond": 4, "IFEval": 1},
    }
    for suite, budgets in groups.items():
        (root / f"{suite}_questions.json").write_text(json.dumps([{"id": name, "dataset": name} for name in budgets]))
    qs, ds, ps, _ = evaluation.load_suite_questions("all")
    assert len(qs) == 8
    assert {k: spec.n for k, spec in ds.items()} == groups["math5"] | groups["ood3"]
    assert ps["if"].max_new_tokens == 8192 and ps["math"].max_new_tokens == 24576
    assert all(p.stop_token_ids == (151643, 151645) for p in ps.values())


def workload(tmp_path):
    hf = model(tmp_path / "model")
    questions = [{"id": "q1", "dataset": "MATH-500", "domain": "math", "prompt_ids": [1]}]
    datasets = {"MATH-500": DatasetSpec("MATH-500", "math", "math.parquet", "math", 4, "math")}
    protocols = {"math": GenerationProtocol()}
    inputs = {"model": checkpoint_identity(hf), "questions": "hash", "canonical": True, "primary_sample0": []}
    return hf, dict(questions=questions, datasets=datasets, protocols=protocols, inputs=inputs)


def test_donor_uses_real_slots_binding_and_content(tmp_path):
    hf, kw = workload(tmp_path)
    donor = tmp_path / "donor"
    donor.mkdir()
    (donor / "inputs.json").write_text(json.dumps(input_binding(kw["inputs"], kw["datasets"], kw["protocols"])))
    proto = kw["protocols"]["math"]
    row = {
        "dataset": "MATH-500",
        "source_id": "q1",
        "sample_index": 0,
        "id": identity([str(hf), ("MATH-500", "q1", 0)]),
        "seed": proto.sample_seed("MATH-500", "q1", 0),
        "protocol_id": proto.protocol_id,
        "response_tokens": 1,
        "response_ids": [2],
        "response": "answer",
    }
    (donor / "responses.jsonl").write_text(json.dumps(row) + "\n")
    target = tmp_path / "target"
    assert evaluation.seed_from_donor(donor, target, hf, **kw) == 1
    assert evaluation.seed_from_donor(donor, target, hf, **kw) == 0
    assert (target / "inputs.json").is_file()
    (hf / "model.safetensors").write_bytes(b"different weights")
    with pytest.raises(ValueError, match="content changed"):
        evaluation.seed_from_donor(donor, target, hf, **kw)


def test_score_hides_cuda_and_updates_summary(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    hf, kw = workload(tmp_path)
    monkeypatch.setattr(
        evaluation, "load_suite_questions", lambda suite: (kw["questions"], kw["datasets"], kw["protocols"], "hash")
    )

    def score(**kwargs):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["inputs"]["model"] == checkpoint_identity(hf)
        (kwargs["output"] / "metrics.json").write_text('{"metric": 2}')

    monkeypatch.setattr(evaluation, "evaluate_checkpoint", score)
    out = paths.eval_dir("score", 80, "math5_n32")
    out.mkdir(parents=True)
    (out / "summary.json").write_text('{"metric": 1}')
    evaluation.run_eval(model=hf, suite="math5_n32", name="score", step=80, phase="score")
    assert json.loads((out / "summary.json").read_text()) == {"metric": 2}


def test_hq_027_schema_and_no_secrets(monkeypatch, tmp_path):
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    monkeypatch.setenv("SWANLAB_API_KEY", "never-serialize-this")
    text = hq.build_workflow_toml(exp_name="workflow", step=80, config_json=Path("relative.json"))
    assert "SWANLAB_API_KEY" not in text and "never-serialize-this" not in text
    data = tomllib.loads(text)
    assert [task["id"] for task in data["task"]] == [0, 1, 2, 3]
    for i, task in enumerate(data["task"]):
        assert set(task) <= {"id", "command", "cwd", "stdout", "stderr", "env", "request", "deps"}
        assert task.get("deps", []) == ([] if i == 0 else [i - 1])
        assert task["cwd"] == str(paths.REPO_ROOT)
        assert set(task["request"][0]) == {"resources"}
        assert "cpus" in task["request"][0]["resources"]
    assert str(Path("relative.json").resolve()) in data["task"][0]["command"]
    with pytest.raises(ValueError, match="positive"):
        hq.build_workflow_toml(exp_name="workflow", step=0)


def test_verified_completion_requires_requested_snapshots_and_online_receipt(tmp_path):
    from omegaconf import OmegaConf

    from examples.mirroropd.launchers import run_task

    ckpts = tmp_path / "ckpts"
    model_snapshot(ckpts / "global_step_2", update=32)
    trainer = OmegaConf.create({"default_local_dir": str(ckpts), "update_budget": {"save_at": [32], "total": 80}})
    receipt = tmp_path / "swanlab_receipt.json"
    marker = tmp_path / "TRAIN_COMPLETE"
    receipt.write_text(json.dumps({"mode": "cloud", "uploaded": False}))
    with pytest.raises(RuntimeError, match="SwanLab upload"):
        run_task._confirm_scheduled_snapshots(trainer, receipt)
    receipt.write_text(json.dumps({"mode": "cloud", "uploaded": True, "url": "https://example.test/run"}))
    with pytest.raises(ValueError, match="Expected one saved checkpoint"):
        run_task._confirm_scheduled_snapshots(trainer, receipt)
    assert not marker.exists()
    checkpoint(ckpts / "global_step_5", update=80)
    run_task._confirm_scheduled_snapshots(trainer, receipt)
    assert json.loads(marker.read_text())["final_update"] == 80
    assert (ckpts / "u32").resolve().name == "global_step_2"
    assert (ckpts / "u80").resolve().name == "global_step_5"
