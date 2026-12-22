# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the unified HQ orchestrator, runtime integration, and reprioritization."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.mirroropd import paths
from examples.mirroropd.launchers import checkpoints, eval_pool, hq, runtime
from examples.mirroropd.launchers import eval as evaluation
from verl.experimental.rollout_policy.identity import checkpoint_identity
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
from verl.trainer.evaluation.standalone import input_binding


def _make_full_ckpt(root: Path, *, global_step: int = 5, update: int = 80) -> Path:
    actor = root / "actor"
    actor.mkdir(parents=True, exist_ok=True)
    for rank in range(2):
        for kind in ("model", "optim", "extra_state"):
            (actor / f"{kind}_world_size_2_rank_{rank}.pt").write_bytes(f"{kind}-{rank}".encode())
    (root / "data.pt").write_bytes(b"loader")
    (root / "trainer_state.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "global_step": global_step,
                "actor_optimizer_step_attempts": update,
                "actor_optimizer_step": update,
            }
        ),
        encoding="utf-8",
    )
    return root


def _make_hf_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"hf-weights")
    return root


def _write_complete_eval(out_dir: Path, *, hf_dir: Path, suite_root: Path) -> None:
    suite_root.mkdir(parents=True, exist_ok=True)
    proto = GenerationProtocol(max_new_tokens=16, stop_token_ids=(151643, 151645))
    datasets = {"MATH-500": DatasetSpec("MATH-500", "math", str(suite_root / "MATH-500.parquet"), "math", 1, "math")}
    questions = [{"id": "q0", "dataset": "MATH-500", "domain": "math", "prompt_ids": [1, 2]}]
    payload = {
        "questions": questions,
        "datasets": {"MATH-500": datasets["MATH-500"].__dict__},
        "protocols": {"math": proto.metadata()},
    }
    (suite_root / "math5_questions.json").write_text(json.dumps(payload), encoding="utf-8")
    _, ds, ps, qhash = evaluation.load_suite_questions("math5_n32")
    model_id = checkpoint_identity(hf_dir)
    inputs = {"model": model_id, "questions": qhash, "canonical": True, "primary_sample0": []}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inputs.json").write_text(json.dumps(input_binding(inputs, ds, ps)), encoding="utf-8")
    key = ("MATH-500", "q0", 0)
    row_id = evaluation.canonical_row_id(model_id, key)
    row = {
        "id": row_id,
        "dataset": "MATH-500",
        "source_id": "q0",
        "sample_index": 0,
        "seed": proto.sample_seed(*key),
        "protocol_id": proto.protocol_id,
        "response_ids": [10, 151645],
        "response_tokens": 2,
    }
    score = {
        "id": row_id,
        "dataset": "MATH-500",
        "source_id": "q0",
        "sample_index": 0,
        "score": 1.0,
        "canonical_score": 1.0,
    }
    (out_dir / "responses.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (out_dir / "scores.jsonl").write_text(json.dumps(score) + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps({"acc": 1.0}), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"acc": 1.0}), encoding="utf-8")
    (out_dir / "complete.json").write_text(json.dumps({"expected": 1, "responses": 1, "scores": 1}), encoding="utf-8")


def test_status_distinguishes_generated_and_scored_without_parsing_responses(tmp_path):
    assert hq.evaluation_progress(tmp_path) == "no progress marker"
    pool = tmp_path / "pool-progress.json"
    pool.write_text(json.dumps(dict(phase="generate", generated=3, expected=4, elapsed=60, new_tokens=10000)))
    assert hq.evaluation_progress(tmp_path).startswith("generating 3/4")
    pool.write_text(json.dumps(dict(phase="generated", generated=4, expected=4)))
    assert "pending final scores" in hq.evaluation_progress(tmp_path)
    (tmp_path / "progress.json").write_text(json.dumps(dict(phase="score", graded=1, expected=4)))
    assert hq.evaluation_progress(tmp_path) == "grading 1/4"
    (tmp_path / "complete.json").write_text(json.dumps(dict(responses=4, scores=3, expected=4)))
    assert hq.evaluation_progress(tmp_path) == "inconsistent completion marker"
    (tmp_path / "complete.json").write_text(json.dumps(dict(responses=4, scores=4, expected=4)))
    assert hq.evaluation_progress(tmp_path) == "graded 4/4"


def test_named_eval_pool_keeps_one_gpu_guard_and_uses_runtime(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    monkeypatch.setenv("SWANLAB_API_KEY", "must-not-appear")
    args = ["eval-pool", "--name", "lr-eval", "--target", "a:32:/model-a:all", "--dry-run"]
    assert hq.main([*args, "--target", "a:80:/model-b:all"]) == 0
    text = capsys.readouterr().out
    assert text.count('"gpu_guard"') == 1 and text.count('"--target"') == 2
    assert '"examples.mirroropd.launchers.runtime"' in text
    assert "run_task" not in text
    assert 'OMP_NUM_THREADS = "1"' in text and '"gpus/nvidia" = 8' in text
    assert "MIRROROPD_WORKSPACE" in text and "MODEL_ROOT" in text
    assert 'eval_pool.log"' in text and '.out"' not in text
    assert 'name = "lr-eval"' in text and "must-not-appear" not in text
    assert not list(tmp_path.iterdir())
    with pytest.raises(SystemExit, match="Duplicate evaluation"):
        hq.main([*args, "--target", "a:u32:/model-b:all"])


def test_worker_environment_includes_workspace_and_model_root(monkeypatch, tmp_path):
    ws = tmp_path / "ws"
    mr = tmp_path / "models_dir"
    monkeypatch.setenv("MIRROROPD_WORKSPACE", str(ws))
    monkeypatch.setenv("MODEL_ROOT", str(mr))
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("SWANLAB_API_KEY", "secret-never-forwarded")
    env = hq._worker_environment()
    assert env["MIRROROPD_WORKSPACE"] == str(ws.resolve())
    assert env["MODEL_ROOT"] == str(mr.resolve())
    assert env["MIRROROPD_STORE"] == str(tmp_path / "store")
    assert env["DATA_ROOT"] == str(tmp_path / "data")
    assert "SWANLAB_API_KEY" not in env


def test_validate_job_spec_catches_common_failures(tmp_path):
    cfg = tmp_path / "config.json"
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "reuse_control.json").write_text(json.dumps({"budget": {"total": 240}}), encoding="utf-8")
    cfg.write_text(
        json.dumps(
            {
                "data": {"max_prompt_length": 4096, "max_response_length": 12373},
                "actor_rollout_ref": {"actor": {"ppo_max_token_len_per_gpu": 16384}},
                "trainer": {"resume_from_path": str(ckpt), "update_budget": {"total": 160}},
            }
        ),
        encoding="utf-8",
    )
    errors = hq.validate_job_spec(
        exp_name="bad",
        steps=[0],
        eval_gpus=3,
        export_cpus=16,
        score_cpus=16,
        config_json=cfg,
        check_paths=True,
    )
    joined = "\n".join(errors)
    assert "positive" in joined
    assert "eval_gpus" in joined
    assert "export_cpus" in joined
    assert "score_cpus" in joined
    assert "ppo_max_token_len_per_gpu" in joined
    assert "update_budget.total" in joined


def test_load_structured_config_raises_explicit_error_when_pyyaml_missing(monkeypatch, tmp_path):
    yaml_cfg = tmp_path / "train.yaml"
    yaml_cfg.write_text("trainer:\n  total_training_steps: 10\n", encoding="utf-8")

    real_import = builtins.__import__

    def fail_yaml(name, *args, **kwargs):
        if name == "yaml":
            raise ImportError("simulated missing PyYAML")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "yaml", raising=False)
    monkeypatch.setattr(builtins, "__import__", fail_yaml)

    with pytest.raises(ImportError, match="PyYAML is required"):
        hq._load_structured_config(yaml_cfg)

    with pytest.raises(ImportError, match="PyYAML is required"):
        hq.validate_job_spec(exp_name="exp", steps=[80], config_yaml=yaml_cfg)


def test_dry_run_is_side_effect_free_and_rejects_legacy_step_flag(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    monkeypatch.setenv("SWANLAB_API_KEY", "never-in-toml")
    rc = hq.main(
        [
            "submit",
            "--name",
            "dry-exp",
            "--steps",
            "80,160",
            "--eval-gpus",
            "8",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert list(tmp_path.iterdir()) == []
    out = capsys.readouterr().out
    assert "never-in-toml" not in out
    assert "export_u80" in out and "export_u160" in out
    assert '.log"' in out and '.out"' not in out

    # Legacy public --step is removed from submit & resume (use --steps instead).
    for subcmd in ("submit", "resume"):
        with pytest.raises(SystemExit):
            hq.main([subcmd, "--name", "dry-exp", "--step", "80", "--dry-run"])


def test_both_fallback_toml_and_gpu_guard_scheduler_use_consistent_log_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    tasks = hq.build_workflow_tasks(exp_name="logcheck", steps=[80], eval_gpus=8, use_gpu_guard=True)
    log_dir = paths.model_dir("logcheck") / "logs" / "hq"

    # 1. Fallback TOML renderer writes .log and .log.err (never .out).
    fallback_toml = hq.render_workflow_toml("logcheck", tasks, log_dir=log_dir)
    (tmp_path / "fallback.toml").write_text(fallback_toml, encoding="utf-8")
    parsed = hq._load_toml(tmp_path / "fallback.toml")
    assert '.out"' not in fallback_toml
    for rendered_task, orig_task in zip(parsed["task"], tasks, strict=True):
        assert rendered_task["stdout"] == orig_task["log"]
        assert rendered_task["stdout"].endswith(".log")
        assert rendered_task["stderr"] == f"{orig_task['log']}.err"

    # 2. External gpu_guard.scheduler path receives identical .log paths and submits cleanly.
    recorded: list[dict] = []

    class FakeScheduler:
        @staticmethod
        def submit_graph(graph_tasks, *, name, cwd, environment, output):
            recorded.append({"tasks": graph_tasks, "name": name, "cwd": cwd, "output": output})
            return {"job_id": 77}

    monkeypatch.setattr(hq, "_try_cluster_scheduler", lambda: FakeScheduler)
    receipt_dir = tmp_path / "receipt"
    hq.submit_workflow(
        tmp_path / "fallback.toml",
        hq_dir=tmp_path / "hq_srv",
        tasks=tasks,
        exp_name="logcheck",
        receipt_dir=receipt_dir,
    )
    assert len(recorded) == 1
    assert [t["log"] for t in recorded[0]["tasks"]] == [t["stdout"] for t in parsed["task"]]

    # 3. Fallback CLI submission path (when scheduler unavailable) invokes hq submit-file on the .log TOML.
    monkeypatch.setattr(hq, "_try_cluster_scheduler", lambda: None)
    run_calls: list[list[str]] = []
    monkeypatch.setattr(hq.subprocess, "run", lambda cmd, **kw: run_calls.append(list(cmd)))
    hq.submit_workflow(tmp_path / "fallback.toml", hq_dir=tmp_path / "hq_srv", tasks=tasks, exp_name="logcheck")
    assert run_calls == [
        ["hq", "--server-dir", str(tmp_path / "hq_srv"), "job", "submit-file", str(tmp_path / "fallback.toml")]
    ]


def test_per_checkpoint_independent_dag_uses_runtime_and_internal_eval_step():
    tasks = hq.build_workflow_tasks(exp_name="multi", steps=[80, 160, 240], eval_gpus=8, use_gpu_guard=True)
    by_name = {t["name"]: t for t in tasks}
    assert by_name["train"]["gpus"] == 8
    assert by_name["train"]["command"][:3] == [sys.executable, "-m", "gpu_guard"]
    assert "examples.mirroropd.launchers.runtime" in by_name["train"]["command"]
    for s in (80, 160, 240):
        exp_t = by_name[f"export_u{s}"]
        gen_t = by_name[f"eval_generate_u{s}"]
        scr_t = by_name[f"eval_score_u{s}"]
        assert exp_t["deps"] == [by_name["train"]["id"]]
        assert exp_t["cpus"] <= 12 and exp_t["gpus"] == 0
        assert exp_t["command"][:4] == [sys.executable, "-m", "examples.mirroropd.launchers.runtime", "export"]
        assert gen_t["deps"] == [exp_t["id"]]
        assert gen_t["gpus"] == 8
        # Internal per-step eval invocation keeps --step <s_update>.
        assert "--step" in gen_t["command"] and gen_t["command"][gen_t["command"].index("--step") + 1] == str(s)
        assert scr_t["deps"] == [gen_t["id"]]
        assert scr_t["cpus"] <= 12 and scr_t["gpus"] == 0
        assert "--step" in scr_t["command"] and scr_t["command"][scr_t["command"].index("--step") + 1] == str(s)


def test_resume_export_skip_requires_hf_and_export_source_json(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    exp = "resume-exp"

    # Step 80: complete FSDP ckpt + bound /hf + authoritatively complete eval -> skip EVERYTHING for u80!
    ckpt80 = _make_full_ckpt(paths.ckpt_dir(exp, 80), global_step=5, update=80)
    hf80 = _make_hf_dir(checkpoints.canonical_hf_dir(ckpt80))
    (hf80 / "export_source.json").write_text(json.dumps(checkpoints._export_manifest(ckpt80)), encoding="utf-8")
    _write_complete_eval(
        paths.eval_dir(exp, 80, "math5_n32"),
        hf_dir=hf80,
        suite_root=paths.benchmarks_root(),
    )

    # Step 160: complete FSDP ckpt + bound /hf + NO eval -> skip export_u160, run eval_u160!
    ckpt160 = _make_full_ckpt(paths.ckpt_dir(exp, 160), global_step=10, update=160)
    hf160 = _make_hf_dir(checkpoints.canonical_hf_dir(ckpt160))
    (hf160 / "export_source.json").write_text(json.dumps(checkpoints._export_manifest(ckpt160)), encoding="utf-8")

    # Step 240: complete FSDP ckpt + bare /hf WITHOUT export_source.json -> MUST NOT skip export_u240!
    ckpt240 = _make_full_ckpt(paths.ckpt_dir(exp, 240), global_step=15, update=240)
    _make_hf_dir(checkpoints.canonical_hf_dir(ckpt240))
    # Also legacy /huggingface dir MUST NOT cause export skip.
    _make_hf_dir(ckpt240 / "huggingface")

    tasks = hq.build_workflow_tasks(
        exp_name=exp,
        steps=[80, 160, 240],
        mode="eval_only",
        suite="math5_n32",
        include_train=False,
        skip_completed=True,
    )
    names = [t["name"] for t in tasks]
    assert names == [
        "eval_generate_u160",
        "eval_score_u160",
        "export_u240",
        "eval_generate_u240",
        "eval_score_u240",
    ]

    # Mutating a source shard of u160 invalidates export_source.json -> export_u160 re-appears!
    (ckpt160 / "actor" / "model_world_size_2_rank_0.pt").write_bytes(b"drifted-weights")
    tasks_after_drift = hq.build_workflow_tasks(
        exp_name=exp,
        steps=[160],
        mode="eval_only",
        suite="math5_n32",
        include_train=False,
        skip_completed=True,
    )
    assert [t["name"] for t in tasks_after_drift] == ["export", "eval_generate", "eval_score"]

    # P0-5 regression 1: Missing HF export MUST NEVER be skipped even if a complete historical eval exists!
    (hf80 / "model.safetensors").unlink()
    tasks_missing_export = hq.build_workflow_tasks(
        exp_name=exp,
        steps=[80],
        mode="eval_only",
        suite="math5_n32",
        include_train=False,
        skip_completed=True,
    )
    assert [t["name"] for t in tasks_missing_export] == ["export", "eval_generate", "eval_score"]

    # P0-5 regression 2: Bound HF export with CHANGED weights at the same path skips export ONLY
    # and MUST NOT skip eval_generate/eval_score based on stale historical eval!
    (hf80 / "model.safetensors").write_bytes(b"re-exported-changed-weights")
    assert checkpoints.is_hf_export_complete(ckpt80, hf80)
    tasks_changed_weights = hq.build_workflow_tasks(
        exp_name=exp,
        steps=[80],
        mode="eval_only",
        suite="math5_n32",
        include_train=False,
        skip_completed=True,
    )
    assert [t["name"] for t in tasks_changed_weights] == ["eval_generate", "eval_score"]


def test_gpu_guard_discovery_never_mutates_import_path(monkeypatch, tmp_path):
    cluster_pkg = tmp_path / "cluster_tools" / "gpu_guard"
    cluster_pkg.mkdir(parents=True)
    (cluster_pkg / "__init__.py").write_text("TAG = 'isolated'\n", encoding="utf-8")
    (cluster_pkg / "helper.py").write_text("VALUE = 42\n", encoding="utf-8")
    (cluster_pkg / "scheduler.py").write_text("from .helper import VALUE\nKIND = 'sched'\n", encoding="utf-8")
    (cluster_pkg / "status.py").write_text(
        "def status():\n"
        "    return {'devices': {'0': {'index': 0, 'phase': 'free', 'utilization': 0, 'memory_mib': 0}}}\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("MIRROROPD_WORKSPACE", str(tmp_path))
    for mod in list(sys.modules):
        if mod == "gpu_guard" or mod.startswith("gpu_guard."):
            monkeypatch.delitem(sys.modules, mod, raising=False)

    path_attr = "path"
    path_list = getattr(sys, path_attr)
    before = list(path_list)
    try:
        sched = hq._try_cluster_scheduler()
        status_mod = hq._load_gpu_guard_submodule("status")
        after = list(path_list)

        assert sched is not None and sched.VALUE == 42 and sched.KIND == "sched"
        assert status_mod is not None and status_mod.status()["devices"]["0"]["phase"] == "free"
        assert after == before
    finally:
        for mod in list(sys.modules):
            if mod == "gpu_guard" or mod.startswith("gpu_guard."):
                sys.modules.pop(mod, None)


def test_runtime_detects_fusion_plugin_and_eval_orchestration(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    monkeypatch.setenv("MIRROROPD_DISABLE_LOCAL_VENV", "1")
    hf = tmp_path / "hf_model"
    hf.mkdir()
    (hf / "config.json").write_text(json.dumps({"architectures": ["MirrorOPDFusionForCausalLM"]}), encoding="utf-8")
    (hf / "model.safetensors").write_bytes(b"weights")
    assert runtime.detect_vllm_plugins(hf) == "mirroropd_fusion"

    plain = tmp_path / "plain_model"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}), encoding="utf-8")
    assert runtime.detect_vllm_plugins(plain) == ""

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(
        evaluation,
        "load_suite_questions",
        lambda suite: ([{"id": "q1", "dataset": "MATH-500"}], {}, {}, "qh"),
    )
    monkeypatch.setattr(evaluation, "_check_output_binding", lambda *a, **kw: None)

    calls = []
    monkeypatch.setattr(eval_pool, "run_pool", lambda targets, **kwargs: calls.append((targets, kwargs)))
    for phase in ("all", "generate"):
        evaluation.run_eval(model=hf, suite="math5_n32", name="sharded", step=80, phase=phase, gpus=4)
    assert len(calls) == 2
    for (targets, options), score in zip(calls, (True, False), strict=True):
        assert targets == [eval_pool.Target("sharded", "80", str(hf.resolve()), "math5_n32")]
        assert options["gpus"] == 4 and options["score"] is score


@pytest.mark.parametrize("extra", [0, 1])
def test_status_priorities_and_journal_threshold(tmp_path, monkeypatch, capsys, extra):
    monkeypatch.setitem(sys.modules, "gpu_guard.status", SimpleNamespace(status=lambda: {}))
    with (tmp_path / "hq.journal").open("wb") as stream:
        stream.truncate(200 * 2**20 + extra)
    jobs = [{"id": i, "task_stats": {state: 1}} for i, state in enumerate(("waiting", "running", "failed"), 1)]
    details = [
        {"info": jobs[0], "submits": [{"graph": [{"priority": 0}, {"priority": -2}]}]},
        {"info": jobs[1], "submits": [{"array": {"priority": 42}}]},
        {"info": jobs[2], "tasks": [{"id": 1, "state": "failed", "error": "oops"}]},
    ]

    def query(cmd, **kwargs):
        assert cmd[1:3] == ["--server-dir", str(tmp_path / "hq")]
        if cmd[-3:] == ["job", "list", "--all"]:
            return json.dumps(jobs)
        assert cmd[-3:] == ["job", "info", "1,2,3"]
        return json.dumps(details)

    monkeypatch.setattr(hq.subprocess, "check_output", query)
    assert hq.main(["status", "--hq-dir", str(tmp_path / "hq")]) == 0
    out, err = capsys.readouterr()
    assert "priority=-2,0" in out and "priority=42" in out and "oops" in out
    assert ("hq.journal" in err) == bool(extra)


@pytest.fixture
def queued_job(tmp_path, monkeypatch):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    server = tmp_path / "hq"
    monkeypatch.setenv("HQ_SERVER_DIR", str(server))
    access = server / "hq-current/access.json"
    access.parent.mkdir(parents=True)
    access.write_text('{"server_uid":"local"}', encoding="utf-8")
    tasks = hq.build_workflow_tasks(exp_name="sample", steps=[80], mode="eval_only", use_gpu_guard=True)
    directory = paths.model_dir("sample") / "logs/hq/submit_original"
    directory.mkdir(parents=True)
    graph = []
    for task in tasks:
        task["env"] = dict(task["env"], HQ_SERVER_DIR=str(server))
        graph.append({"program": {"args": task["command"], "stdout": task["log"], "env": task["env"]}})
    # No .out -> .log workaround needed: fallback renderer natively emits .log matching scheduler!
    workflow = hq.render_workflow_toml("sample", tasks, log_dir=directory.parent)
    (directory / "workflow.toml").write_text(workflow, encoding="utf-8")
    metadata = [{k: v for k, v in task.items() if k != "env"} for task in tasks]
    receipt = dict(job_id=11, server_uid="local", server_dir=str(server), tasks=metadata)
    (directory / "hq-job.json").write_text(json.dumps(receipt), encoding="utf-8")
    detail = {
        "info": dict(id=11, name="sample", is_open=False, task_count=len(tasks)),
        "tasks": [dict(id=t["id"], state="waiting") for t in tasks],
        "submits": [{"graph": graph[::-1]}],
    }
    scheduler = Mock()
    scheduler.submit_graph.return_value = {"job_id": 12}
    monkeypatch.setattr(hq, "_try_cluster_scheduler", lambda: scheduler)
    query = Mock(return_value=json.dumps([detail]))
    monkeypatch.setattr(hq.subprocess, "check_output", query)
    args = ["reprioritize", "--job-id", "11", "--priority", "-7", "--hq-dir", str(server)]
    return args, detail, query, scheduler.submit_graph, directory


def test_reprioritize_waiting_recognizes_runtime_commands(queued_job, capsys):
    args, detail, query, submit, directory = queued_job
    assert hq.main([*args, "--dry-run"]) == 0
    assert "priority=-7" in capsys.readouterr().out
    assert list(directory.parent.iterdir()) == [directory]
    submit.assert_not_called()
    assert query.call_count == 1 and query.call_args.args[0][-2:] == ["info", "11"]
    before = json.dumps([detail])
    for task in detail["tasks"]:
        task["state"] = "canceled"
    query.side_effect = [before, before, "", json.dumps([detail])]
    assert hq.main(args) == 0
    assert query.call_args_list[-2].args[0][-3:] == ["job", "cancel", "11"]
    tasks = submit.call_args.args[0]
    assert [t["deps"] for t in tasks] == [[], [0], [1]]
    assert all(t["priority"] == -7 for t in tasks)
    assert all("examples.mirroropd.launchers.runtime" in t["command"] for t in tasks)
    assert tasks[0]["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert "HQ_SERVER_DIR" not in tasks[0]["env"]
    assert tasks[1]["command"][2] == "gpu_guard"
    assert submit.call_args.kwargs["output"] != directory


def test_reprioritize_rejects_legacy_run_task_command(queued_job):
    args, detail, query, submit, directory = queued_job
    receipt_path = directory / "hq-job.json"
    toml_path = directory / "workflow.toml"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    for task in receipt["tasks"]:
        task["command"] = [
            c.replace("examples.mirroropd.launchers.runtime", "examples.mirroropd.launchers.run_task")
            for c in task["command"]
        ]
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    toml_path.write_text(
        toml_path.read_text(encoding="utf-8").replace(
            "examples.mirroropd.launchers.runtime", "examples.mirroropd.launchers.run_task"
        ),
        encoding="utf-8",
    )
    for item in detail["submits"][0]["graph"]:
        item["program"]["args"] = [
            c.replace("examples.mirroropd.launchers.runtime", "examples.mirroropd.launchers.run_task")
            for c in item["program"]["args"]
        ]
    query.return_value = json.dumps([detail])
    with pytest.raises(SystemExit, match="unknown launcher command"):
        hq.main(args)
    submit.assert_not_called()


@pytest.mark.parametrize("state", ["running", "finished", "unknown"])
def test_reprioritize_refuses_unsafe_tasks(queued_job, state):
    args, detail, query, submit, _ = queued_job
    detail["tasks"][0]["state"] = state
    query.return_value = json.dumps([detail])
    with pytest.raises(SystemExit, match="unsafe"):
        hq.main(args)
    submit.assert_not_called()
    assert query.call_count == 1


def test_reprioritize_force_keeps_old_job(queued_job):
    args, detail, query, submit, _ = queued_job
    detail["tasks"][0]["state"] = "finished"
    query.return_value = json.dumps([detail])
    assert hq.main([*args, "--force-resubmit-only"]) == 0
    assert all(call.args[0][-2:] == ["info", "11"] for call in query.call_args_list)
    assert [(t["id"], t["deps"]) for t in submit.call_args.args[0]] == [(1, []), (2, [1])]


def test_reprioritize_force_preserves_running_dependency(queued_job):
    args, detail, query, submit, _ = queued_job
    detail["tasks"][0]["state"] = "running"
    query.return_value = json.dumps([detail])
    with pytest.raises(SystemExit, match="independently"):
        hq.main([*args, "--force-resubmit-only"])
    submit.assert_not_called()


def test_reprioritize_rechecks_and_confirms_cancellation(queued_job):
    args, detail, query, submit, _ = queued_job
    original = query.return_value
    detail["tasks"][0]["state"] = "running"
    query.side_effect = [original, json.dumps([detail])]
    with pytest.raises(SystemExit, match="changed"):
        hq.main(args)
    assert query.call_count == 2
    query.side_effect = [original, original, "", original]
    with pytest.raises(SystemExit, match="unconfirmed"):
        hq.main(args)
    submit.assert_not_called()


def test_reprioritize_rejects_command_mismatch(queued_job):
    args, detail, query, submit, _ = queued_job
    detail["submits"][0]["graph"][0]["program"]["args"] = ["other"]
    query.return_value = json.dumps([detail])
    with pytest.raises(SystemExit, match="command"):
        hq.main(args)
    assert query.call_count == 1
    submit.assert_not_called()


def test_reprioritize_refuses_stale_receipt(queued_job):
    args, _, query, submit, directory = queued_job
    path = directory / "hq-job.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text(encoding="utf-8")), server_uid="stale")))
    with pytest.raises(SystemExit, match="matching HQ receipt"):
        hq.main(args)
    assert query.call_count == 1
    submit.assert_not_called()


def test_reprioritize_ambiguous_submit_is_not_retried(queued_job):
    args, _, query, submit, _ = queued_job
    submit.side_effect = TimeoutError
    args.append("--force-resubmit-only")
    with pytest.raises(SystemExit, match="Submission unconfirmed"):
        hq.main(args)
    with pytest.raises(SystemExit, match="Previous attempt"):
        hq.main(args)
    submit.assert_called_once()
    assert all(call.args[0][-2:] == ["info", "11"] for call in query.call_args_list)
