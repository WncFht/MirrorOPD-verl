# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the unified HQ orchestrator, bootstrap DAGs, and reprioritization."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.mirroropd import paths
from examples.mirroropd.launchers import checkpoints, hq
from examples.mirroropd.launchers import eval as evaluation
from tests.examples._helpers import make_full_ckpt, make_hf_dir
from verl.experimental.rollout_policy.identity import checkpoint_identity
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
from verl.trainer.evaluation.standalone import input_binding


def _write_manifest(root: Path, status: str = "complete") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    path.write_text(json.dumps({"schema_version": 1, "status": status}), encoding="utf-8")
    return path


def _make_bound_ckpt(ckpt_dir: Path, *, global_step: int, update: int) -> tuple[Path, Path]:
    ckpt = make_full_ckpt(ckpt_dir, global_step=global_step, update=update, with_reuse=False)
    hf = make_hf_dir(checkpoints.canonical_hf_dir(ckpt))
    (hf / "export_source.json").write_text(json.dumps(checkpoints._export_manifest(ckpt)), encoding="utf-8")
    return ckpt, hf


def _make_fake_scheduler(recorded: list[dict], *, job_id: int = 77):
    class _FakeScheduler:
        @staticmethod
        def submit_graph(graph_tasks, *, name, cwd, environment, output):
            recorded.append(
                {"tasks": graph_tasks, "name": name, "cwd": cwd, "environment": dict(environment), "output": output}
            )
            return {"job_id": job_id}

    return _FakeScheduler


def _write_complete_eval(out_dir: Path, *, hf_dir: Path, suite_root: Path) -> None:
    suite_root.mkdir(parents=True, exist_ok=True)
    proto = GenerationProtocol(max_new_tokens=16, stop_token_ids=(151643, 151645))
    ds_spec = DatasetSpec("MATH-500", "math", str(suite_root / "MATH-500.parquet"), "math", 1, "math")
    payload = {
        "questions": [{"id": "q0", "dataset": "MATH-500", "domain": "math", "prompt_ids": [1, 2]}],
        "datasets": {"MATH-500": ds_spec.__dict__},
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
    for name, data in (
        ("metrics.json", {"acc": 1.0}),
        ("summary.json", {"acc": 1.0}),
        ("complete.json", {"expected": 1, "responses": 1, "scores": 1}),
    ):
        (out_dir / name).write_text(json.dumps(data), encoding="utf-8")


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
    assert '"examples.mirroropd.launchers.runtime"' in text and "run_task" not in text
    assert 'OMP_NUM_THREADS = "1"' in text and '"gpus/nvidia" = 8' in text
    assert "MIRROROPD_WORKSPACE" in text and "MODEL_ROOT" in text
    assert 'eval_pool.log"' in text and '.out"' not in text
    assert 'name = "lr-eval"' in text and "must-not-appear" not in text and not list(tmp_path.iterdir())
    with pytest.raises(SystemExit, match="Duplicate evaluation"):
        hq.main([*args, "--target", "a:u32:/model-b:all"])


def test_worker_environment_includes_workspace_and_model_root(monkeypatch, tmp_path):
    ws, mr = tmp_path / "ws", tmp_path / "models_dir"
    monkeypatch.setenv("MIRROROPD_WORKSPACE", str(ws))
    monkeypatch.setenv("MODEL_ROOT", str(mr))
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("SWANLAB_API_KEY", "secret-never-forwarded")
    env = hq._worker_environment()
    assert env["MIRROROPD_WORKSPACE"] == str(ws.resolve()) and env["MODEL_ROOT"] == str(mr.resolve())
    assert env["MIRROROPD_STORE"] == str(tmp_path / "store") and env["DATA_ROOT"] == str(tmp_path / "data")
    assert "SWANLAB_API_KEY" not in env


def test_validate_job_spec_catches_common_failures(tmp_path):
    cfg, ckpt = tmp_path / "config.json", tmp_path / "ckpt"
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
    joined = "\n".join(
        hq.validate_job_spec(
            exp_name="bad",
            steps=[0],
            eval_gpus=3,
            export_cpus=16,
            score_cpus=16,
            config_json=cfg,
            check_paths=True,
        )
    )
    for token in (
        "positive",
        "eval_gpus",
        "export_cpus",
        "score_cpus",
        "ppo_max_token_len_per_gpu",
        "update_budget.total",
    ):
        assert token in joined


def test_compose_job_config_raises_explicit_error_when_pyyaml_missing(monkeypatch, tmp_path):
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
        hq._compose_job_config(yaml_cfg)
    with pytest.raises(ImportError, match="PyYAML is required"):
        hq.validate_job_spec(exp_name="exp", steps=[80], config_yaml=yaml_cfg)


def test_dry_run_is_side_effect_free_and_rejects_legacy_step_flag(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    monkeypatch.setenv("SWANLAB_API_KEY", "never-in-toml")
    assert hq.main("submit --name dry-exp --steps 80,160 --eval-gpus 8 --dry-run".split()) == 0
    assert list(tmp_path.iterdir()) == []
    out = capsys.readouterr().out
    assert "never-in-toml" not in out and "export_u80" in out and "export_u160" in out
    assert '.log"' in out and '.out"' not in out

    for subcmd in ("submit", "resume"):
        with pytest.raises(SystemExit):
            hq.main([subcmd, "--name", "dry-exp", "--step", "80", "--dry-run"])


def test_both_fallback_toml_and_gpu_guard_scheduler_use_consistent_log_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    tasks = hq.build_workflow_tasks(exp_name="logcheck", steps=[80], eval_gpus=8, use_gpu_guard=True)
    log_dir = paths.model_dir("logcheck") / "logs" / "hq"

    fallback_toml = hq.render_workflow_toml("logcheck", tasks, log_dir=log_dir)
    (tmp_path / "fallback.toml").write_text(fallback_toml, encoding="utf-8")
    parsed = hq._load_toml(tmp_path / "fallback.toml")
    assert '.out"' not in fallback_toml
    for rendered_task, orig_task in zip(parsed["task"], tasks, strict=True):
        assert rendered_task["stdout"] == orig_task["log"] and rendered_task["stdout"].endswith(".log")
        assert rendered_task["stderr"] == f"{orig_task['log']}.err"

    recorded: list[dict] = []
    monkeypatch.setattr(hq, "_try_cluster_scheduler", lambda: _make_fake_scheduler(recorded))
    hq.submit_workflow(
        tmp_path / "fallback.toml",
        hq_dir=tmp_path / "hq_srv",
        tasks=tasks,
        exp_name="logcheck",
        receipt_dir=tmp_path / "receipt",
    )
    assert len(recorded) == 1 and [t["log"] for t in recorded[0]["tasks"]] == [t["stdout"] for t in parsed["task"]]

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
    expected_py = hq._hq_python()
    assert by_name["train"]["gpus"] == 8 and by_name["train"]["command"][:3] == [expected_py, "-m", "gpu_guard"]
    assert "examples.mirroropd.launchers.runtime" in by_name["train"]["command"]
    for s in (80, 160, 240):
        exp_t, gen_t, scr_t = by_name[f"export_u{s}"], by_name[f"eval_generate_u{s}"], by_name[f"eval_score_u{s}"]
        assert exp_t["deps"] == [by_name["train"]["id"]] and exp_t["cpus"] <= 12 and exp_t["gpus"] == 0
        assert exp_t["command"][:4] == [expected_py, "-m", "examples.mirroropd.launchers.runtime", "export"]
        assert gen_t["deps"] == [exp_t["id"]] and gen_t["gpus"] == 8
        assert gen_t["command"][gen_t["command"].index("--step") + 1] == str(s)
        assert scr_t["deps"] == [gen_t["id"]] and scr_t["cpus"] <= 12 and scr_t["gpus"] == 0
        assert scr_t["command"][scr_t["command"].index("--step") + 1] == str(s)
        assert scr_t["command"][scr_t["command"].index("--workers") + 1] == str(scr_t["cpus"])


def test_resume_export_skip_requires_hf_and_export_source_json(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    exp = "resume-exp"

    ckpt80, hf80 = _make_bound_ckpt(paths.ckpt_dir(exp, 80), global_step=5, update=80)
    _write_complete_eval(paths.eval_dir(exp, 80, "math5_n32"), hf_dir=hf80, suite_root=paths.benchmarks_root())
    ckpt160, _ = _make_bound_ckpt(paths.ckpt_dir(exp, 160), global_step=10, update=160)
    ckpt240 = make_full_ckpt(paths.ckpt_dir(exp, 240), global_step=15, update=240, with_reuse=False)
    make_hf_dir(checkpoints.canonical_hf_dir(ckpt240))
    make_hf_dir(ckpt240 / "huggingface")

    def eval_task_names(steps: list[int]) -> list[str]:
        tasks = hq.build_workflow_tasks(
            exp_name=exp, steps=steps, mode="eval_only", suite="math5_n32", include_train=False, skip_completed=True
        )
        return [t["name"] for t in tasks]

    assert eval_task_names([80, 160, 240]) == [
        "eval_generate_u160",
        "eval_score_u160",
        "export_u240",
        "eval_generate_u240",
        "eval_score_u240",
    ]

    # Source shard drift invalidates export_source.json; missing HF never skips; changed weights skip export only.
    (ckpt160 / "actor" / "model_world_size_2_rank_0.pt").write_bytes(b"drifted-weights")
    assert eval_task_names([160]) == ["export", "eval_generate", "eval_score"]

    (hf80 / "model.safetensors").unlink()
    assert eval_task_names([80]) == ["export", "eval_generate", "eval_score"]

    (hf80 / "model.safetensors").write_bytes(b"re-exported-changed-weights")
    assert checkpoints.is_hf_export_complete(ckpt80, hf80)
    assert eval_task_names([80]) == ["eval_generate", "eval_score"]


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
    for mod in [m for m in sys.modules if m == "gpu_guard" or m.startswith("gpu_guard.")]:
        monkeypatch.delitem(sys.modules, mod, raising=False)

    path_attr = "path"
    path_list = getattr(sys, path_attr)
    before = list(path_list)
    try:
        sched, status_mod = hq._try_cluster_scheduler(), hq._load_gpu_guard_submodule("status")
        assert sched is not None and sched.VALUE == 42 and sched.KIND == "sched"
        assert status_mod is not None and status_mod.status()["devices"]["0"]["phase"] == "free"
        assert list(path_list) == before
    finally:
        for mod in [m for m in sys.modules if m == "gpu_guard" or m.startswith("gpu_guard.")]:
            sys.modules.pop(mod, None)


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
    (directory / "workflow.toml").write_text(
        hq.render_workflow_toml("sample", tasks, log_dir=directory.parent), encoding="utf-8"
    )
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
    assert "priority=-7" in capsys.readouterr().out and list(directory.parent.iterdir()) == [directory]
    submit.assert_not_called()
    assert query.call_count == 1 and query.call_args.args[0][-2:] == ["info", "11"]
    before = json.dumps([detail])
    for task in detail["tasks"]:
        task["state"] = "canceled"
    query.side_effect = [before, before, "", json.dumps([detail])]
    assert hq.main(args) == 0
    assert query.call_args_list[-2].args[0][-3:] == ["job", "cancel", "11"]
    tasks = submit.call_args.args[0]
    assert [t["deps"] for t in tasks] == [[], [0], [1]] and all(t["priority"] == -7 for t in tasks)
    assert all("examples.mirroropd.launchers.runtime" in t["command"] for t in tasks)
    assert tasks[0]["env"]["CUDA_VISIBLE_DEVICES"] == "" and "HQ_SERVER_DIR" not in tasks[0]["env"]
    assert tasks[1]["command"][2] == "gpu_guard" and submit.call_args.kwargs["output"] != directory


def test_reprioritize_rejects_legacy_run_task_command(queued_job):
    args, detail, query, submit, directory = queued_job
    old, new = "examples.mirroropd.launchers.runtime", "examples.mirroropd.launchers.run_task"
    for fname in ("hq-job.json", "workflow.toml"):
        p = directory / fname
        p.write_text(p.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    for item in detail["submits"][0]["graph"]:
        item["program"]["args"] = [c.replace(old, new) for c in item["program"]["args"]]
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


def test_hq_shared_python_unified_toml_config_gpus_and_resume_edges(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))

    # 1. Cross-node HQ TOML uses shared venv python, never node-local /tmp/.../python.
    shared_venv = tmp_path / "shared_venv"
    (shared_venv / "bin").mkdir(parents=True)
    shared_py = shared_venv / "bin" / "python"
    shared_py.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("MIRROROPD_VENV_SRC", str(shared_venv))
    monkeypatch.setattr(hq.sys, "executable", "/tmp/mirroropd-venv-vllm028/bin/python")
    assert hq._hq_python() == str(shared_py)

    # 2. Rendered TOML includes crash_limit and pin; unique stamp never collides within 1s.
    tasks = hq.build_workflow_tasks(exp_name="u-toml", steps=[80], mode="eval_only")
    toml_text = hq.render_workflow_toml("u-toml", tasks, log_dir=tmp_path / "logs")
    assert 'crash_limit = "never-restart"' in toml_text and 'pin = "taskset"' in toml_text
    assert hq._unique_stamp() != hq._unique_stamp()

    # 3. Fallback CLI submission with receipt_dir writes workflow.toml AND hq-job.json.
    monkeypatch.setattr(hq, "_try_cluster_scheduler", lambda: None)
    hq_srv = tmp_path / "hq_srv"
    (hq_srv / "hq-current").mkdir(parents=True)
    (hq_srv / "hq-current" / "access.json").write_text('{"server_uid": "srv-1"}', encoding="utf-8")
    out_toml = tmp_path / "workflow.toml"
    out_toml.write_text(toml_text, encoding="utf-8")
    receipt_dir = tmp_path / "receipt_fallback"
    monkeypatch.setattr(
        hq.subprocess, "run", lambda cmd, **kw: SimpleNamespace(returncode=0, stdout=json.dumps({"id": 99}))
    )
    hq.submit_workflow(out_toml, hq_dir=hq_srv, tasks=tasks, exp_name="u-toml", receipt_dir=receipt_dir)
    assert (receipt_dir / "workflow.toml").read_text(encoding="utf-8") == toml_text
    saved_receipt = json.loads((receipt_dir / "hq-job.json").read_text(encoding="utf-8"))
    assert saved_receipt["job_id"] == 99 and saved_receipt["server_uid"] == "srv-1"

    # 4. Reads trainer.n_gpus_per_node from config, supports --gpus in eval-pool, and MIRROROPD_HQ_MAX_CPU_WORKERS.
    cfg_yaml = tmp_path / "train_4gpu.yaml"
    tmp_exp = paths.model_dir("cfg-4gpu", tmp=True)
    cfg_yaml.write_text(
        "base_gpus: 4\ntrainer:\n  logger: [console]\n  n_gpus_per_node: ${base_gpus}\n"
        f"  default_local_dir: {tmp_exp / 'ckpts'}\n  rollout_data_dir: {tmp_exp / 'rollouts'}\n",
        encoding="utf-8",
    )
    assert hq.validate_job_spec(exp_name="cfg-4gpu", mode="train_only", config_yaml=cfg_yaml, tmp=True) == []
    bad_yaml = tmp_path / "bad_formal.yaml"
    bad_yaml.write_text("trainer:\n  logger: [console]\n", encoding="utf-8")
    assert any(
        "Run policy violation" in err
        for err in hq.validate_job_spec(exp_name="bad-formal", mode="train_only", config_yaml=bad_yaml, tmp=False)
    )

    tasks_4g = hq.build_workflow_tasks(exp_name="cfg-4gpu", mode="train_only", config_yaml=cfg_yaml, tmp=True)
    assert tasks_4g[0]["gpus"] == 4 and tasks_4g[0]["resources"]["gpus/nvidia"] == 4

    monkeypatch.setenv("MIRROROPD_HQ_MAX_CPU_WORKERS", "24")
    assert hq.validate_job_spec(exp_name="big-cpu", steps=[80], mode="eval_only", export_cpus=20, score_cpus=20) == []
    monkeypatch.delenv("MIRROROPD_HQ_MAX_CPU_WORKERS", raising=False)

    assert hq.main("eval-pool --gpus 4 --target a:32:/m:all --dry-run".split()) == 0
    pool_out = capsys.readouterr().out
    assert '"--gpus", "4"' in pool_out and '"gpus/nvidia" = 4' in pool_out

    # 5. hq resume edge cases: missing --include-train errors; already complete run skips all tasks.
    with pytest.raises(SystemExit, match="--include-train"):
        hq.main("resume --name unstarted-exp --steps 80 --mode train_eval --dry-run".split())

    done_exp = "already-done-exp"
    done_dir = paths.model_dir(done_exp, tmp=True)
    done_dir.mkdir(parents=True, exist_ok=True)
    (done_dir / checkpoints.TRAIN_COMPLETE_FILENAME).write_text("{}", encoding="utf-8")
    _, hf80 = _make_bound_ckpt(paths.ckpt_dir(done_exp, 80, tmp=True), global_step=5, update=80)
    _write_complete_eval(
        paths.eval_dir(done_exp, 80, "math5_n32", tmp=True), hf_dir=hf80, suite_root=paths.benchmarks_root()
    )
    assert (
        hq.build_workflow_tasks(
            exp_name=done_exp,
            steps=[80],
            mode="train_eval",
            suite="math5_n32",
            tmp=True,
            include_train=True,
            skip_completed=True,
        )
        == []
    )


def test_hq_config_sha256_parity_single_compose_and_scheduler_env(monkeypatch, tmp_path):
    from examples.mirroropd.launchers import policy, train

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("MIRROROPD_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setattr(train, "_git_commit", lambda: "abc123")
    monkeypatch.setattr(train.subprocess, "run", lambda *a, **kw: None)

    exp_name = "parity-exp"
    parent_ckpts = tmp_path / "parent_ckpts"
    parent_step = make_full_ckpt(parent_ckpts / "global_step_2", global_step=2, update=16, with_reuse=False)
    alias = parent_ckpts / "u16"
    alias.symlink_to(parent_step.name, target_is_directory=True)

    cfg_yaml = tmp_path / "parity.yaml"
    cfg_yaml.write_text(
        "trainer:\n  logger: [console]\n  save_freq: -1\n  total_training_steps: 4\n"
        f"  resume_mode: resume_path\n  resume_from_path: {alias}\n",
        encoding="utf-8",
    )
    train.run_train(exp_name, config_yaml=cfg_yaml, tmp=True)
    assert hq._is_training_complete(exp_name, config_yaml=cfg_yaml, tmp=True) is True

    compose_calls: list[Path] = []
    real_compose = policy.compose_training_config
    monkeypatch.setattr(
        policy,
        "compose_training_config",
        lambda source, **kw: compose_calls.append(Path(source)) or real_compose(source, **kw),
    )
    assert hq.main(f"resume --name {exp_name} --mode train_only --config-yaml {cfg_yaml} --tmp --dry-run".split()) == 0
    assert compose_calls == [cfg_yaml]

    recorded: list[dict] = []
    monkeypatch.setattr(hq, "_try_cluster_scheduler", lambda: _make_fake_scheduler(recorded, job_id=123))
    tasks = hq.build_workflow_tasks(exp_name="env-check", steps=[80], mode="eval_only")
    out_toml = tmp_path / "env.toml"
    out_toml.write_text(hq.render_workflow_toml("env-check", tasks, log_dir=tmp_path / "logs"), encoding="utf-8")
    hq.submit_workflow(
        out_toml, hq_dir=tmp_path / "hq", tasks=tasks, exp_name="env-check", receipt_dir=tmp_path / "receipt_env"
    )
    assert len(recorded) == 1
    seen_env = recorded[0]["environment"]
    assert str(paths.workspace_root() / "cluster_tools") in seen_env["PYTHONPATH"]
    assert seen_env["MIRROROPD_WORKSPACE"] == str(paths.workspace_root())
    assert seen_env["MODEL_ROOT"] == str(paths.pretrained_model_root())


# ---------------------------------------------------------------------------
# p0_runs HQ Bootstrap DAG & Interruption Safety
# ---------------------------------------------------------------------------


def test_p0_runs_hq_bootstrap_dag_and_partial_resume(monkeypatch, tmp_path):
    from examples.mirroropd.research.studies.offline_fkl import p0_base_study

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path / "models"))

    runner = p0_base_study.RUNNER
    arm = runner.select_online_arms("weak_rkl")[0]
    boot_dir = tmp_path / "bootstrap"
    exp_name, cfg = runner.build_online_arm_config(
        arm.key, mode="formal", eval_bootstrap=boot_dir, validate_distillation=True, validate_policy=True
    )
    cfg_yaml = tmp_path / "weak_rkl.yaml"

    # Case 1: Fresh bootstrap -> initial(0) -> teacher(1) -> finalize(2) -> train(3) -> exports(4,5,6).
    tasks_fresh = runner.build_online_hq_tasks(exp_name, cfg_yaml, cfg, mode="formal", use_gpu_guard=True)
    assert [t["name"] for t in tasks_fresh] == [
        "bootstrap_initial",
        "bootstrap_teacher",
        "bootstrap_finalize",
        "train",
        "export_u16",
        "export_u32",
        "export_u48",
    ]
    assert [t["id"] for t in tasks_fresh] == [0, 1, 2, 3, 4, 5, 6]
    assert [t["deps"] for t in tasks_fresh] == [[], [0], [1], [2], [3], [3], [3]]
    assert [t["gpus"] for t in tasks_fresh] == [8, 8, 0, 8, 0, 0, 0]
    for idx, prod in ((0, "initial"), (1, "teacher"), (2, "finalize")):
        assert "--producer" in tasks_fresh[idx]["command"] and prod in tasks_fresh[idx]["command"]
    assert "gpu_guard" in tasks_fresh[0]["command"] and "gpu_guard" in tasks_fresh[1]["command"]
    assert "gpu_guard" not in tasks_fresh[2]["command"]
    toml_text = hq.render_workflow_toml(exp_name, tasks_fresh, log_dir=tmp_path / "logs")
    assert "bootstrap_initial" in toml_text and "bootstrap_finalize" in toml_text

    # Case 2: initial complete -> teacher -> finalize -> train -> exports.
    _write_manifest(boot_dir / "initial")
    tasks_after_init = runner.build_online_hq_tasks(exp_name, cfg_yaml, cfg, mode="formal")
    assert [t["name"] for t in tasks_after_init[:3]] == ["bootstrap_teacher", "bootstrap_finalize", "train"]
    assert [t["deps"] for t in tasks_after_init[:3]] == [[], [0], [1]] and all(
        t["deps"] == [2] for t in tasks_after_init[3:]
    )

    # Case 3: initial + teacher complete -> finalize -> train -> exports.
    _write_manifest(boot_dir / "teacher")
    tasks_after_both = runner.build_online_hq_tasks(exp_name, cfg_yaml, cfg, mode="formal")
    assert [t["name"] for t in tasks_after_both[:2]] == ["bootstrap_finalize", "train"]
    assert [t["deps"] for t in tasks_after_both[:2]] == [[], [0]] and all(
        t["deps"] == [1] for t in tasks_after_both[2:]
    )

    # Case 4: top-level bootstrap complete -> train -> exports.
    _write_manifest(boot_dir)
    tasks_done = runner.build_online_hq_tasks(exp_name, cfg_yaml, cfg, mode="formal", use_gpu_guard=True)
    assert [t["name"] for t in tasks_done] == ["train", "export_u16", "export_u32", "export_u48"]
    assert [t["id"] for t in tasks_done] == [0, 1, 2, 3] and [t["deps"] for t in tasks_done] == [[], [0], [0], [0]]


def test_p0_runs_hq_bootstrap_source_and_interrupted_artifact_guards(monkeypatch, tmp_path):
    from examples.mirroropd.research.studies.offline_fkl import p0_base_study

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path / "models"))
    runner = p0_base_study.RUNNER
    arm = runner.select_online_arms("weak_rkl")[0]

    # 1. source_enabled=True: fresh bootstrap omits duplicate bootstrap_source;
    #    standalone bootstrap_source is scheduled ONLY when initial is complete and source is missing.
    source_boot = tmp_path / "source_bootstrap"
    exp_name, cfg_src = runner.build_online_arm_config(
        arm.key,
        mode="formal",
        eval_bootstrap=source_boot,
        overrides=(
            "trainer.evaluation.source_enabled=true",
            f"+trainer.evaluation.source_file={tmp_path / 'src.parquet'}",
            "+trainer.evaluation.protocols.source.prompt_limit=2048",
            "+trainer.evaluation.protocols.source.max_new_tokens=4096",
        ),
        validate_distillation=True,
        validate_policy=True,
    )
    cfg_src_yaml = tmp_path / "weak_rkl_src.yaml"
    tasks_src_fresh = runner.build_online_hq_tasks(exp_name, cfg_src_yaml, cfg_src, mode="formal")
    assert [t["name"] for t in tasks_src_fresh[:4]] == [
        "bootstrap_initial",
        "bootstrap_teacher",
        "bootstrap_finalize",
        "train",
    ]
    assert "bootstrap_source" not in [t["name"] for t in tasks_src_fresh]

    _write_manifest(source_boot / "initial")
    tasks_src_after_init = runner.build_online_hq_tasks(exp_name, cfg_src_yaml, cfg_src, mode="formal")
    assert [t["name"] for t in tasks_src_after_init[:4]] == [
        "bootstrap_teacher",
        "bootstrap_source",
        "bootstrap_finalize",
        "train",
    ]
    assert [t["deps"] for t in tasks_src_after_init[:4]] == [[], [0], [1], [2]]

    # 2. Interrupted non-empty child artifact (status="active") fails loudly while preserving the directory.
    interrupted_boot = tmp_path / "interrupted_bootstrap"
    active_manifest = _write_manifest(interrupted_boot / "initial", status="active")
    _, cfg_interrupted = runner.build_online_arm_config(
        arm.key, mode="formal", eval_bootstrap=interrupted_boot, validate_distillation=True, validate_policy=True
    )
    with pytest.raises(RuntimeError, match="already non-empty"):
        runner.build_online_hq_tasks(exp_name, tmp_path / "interrupted.yaml", cfg_interrupted, mode="formal")
    assert active_manifest.is_file()

    # 3. accuracy_enabled=True: incomplete initial-accuracy or missing teacher-accuracy fails fast before GPU work.
    acc_boot = tmp_path / "interrupted_acc_bootstrap"
    _write_manifest(acc_boot / "initial")
    _write_manifest(acc_boot / "initial-accuracy", status="active")
    _, cfg_acc = runner.build_online_arm_config(
        arm.key,
        mode="formal",
        eval_bootstrap=acc_boot,
        overrides=("trainer.evaluation.accuracy_enabled=true",),
        validate_distillation=True,
        validate_policy=True,
    )
    with pytest.raises(RuntimeError, match="initial-accuracy"):
        runner.build_online_hq_tasks(exp_name, tmp_path / "interrupted_acc.yaml", cfg_acc, mode="formal")

    _write_manifest(acc_boot / "initial-accuracy")
    _write_manifest(acc_boot / "teacher")
    with pytest.raises(RuntimeError, match="teacher-accuracy"):
        runner.build_online_hq_tasks(exp_name, tmp_path / "interrupted_acc.yaml", cfg_acc, mode="formal")
