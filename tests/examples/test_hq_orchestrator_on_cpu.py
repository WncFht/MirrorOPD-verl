# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the unified HQ orchestrator, late-bound run_task, and multi-GPU eval sharding."""

from __future__ import annotations

import json
import sys

import pytest

from examples.mirroropd import paths
from examples.mirroropd.launchers import eval as evaluation
from examples.mirroropd.launchers import hq, run_task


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


def test_named_eval_pool_keeps_one_gpu_guard_and_limits_worker_threads(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    monkeypatch.setenv("SWANLAB_API_KEY", "must-not-appear")
    args = ["eval-pool", "--name", "lr-eval", "--target", "a:32:/model-a:all", "--dry-run"]
    assert hq.main([*args, "--target", "a:80:/model-b:all"]) == 0
    text = capsys.readouterr().out
    assert text.count('"gpu_guard"') == 1 and text.count('"--target"') == 2
    assert 'OMP_NUM_THREADS = "1"' in text and '"gpus/nvidia" = 8' in text
    assert 'name = "lr-eval"' in text and "must-not-appear" not in text
    assert not list(tmp_path.iterdir())
    with pytest.raises(SystemExit, match="Duplicate evaluation"):
        hq.main([*args, "--target", "a:u32:/model-b:all"])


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


def test_dry_run_is_side_effect_free(monkeypatch, tmp_path, capsys):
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


def test_per_checkpoint_independent_dag():
    tasks = hq.build_workflow_tasks(exp_name="multi", steps=[80, 160, 240], eval_gpus=8, use_gpu_guard=True)
    by_name = {t["name"]: t for t in tasks}
    assert by_name["train"]["gpus"] == 8
    assert by_name["train"]["command"][:3] == [sys.executable, "-m", "gpu_guard"]
    for s in (80, 160, 240):
        exp_t = by_name[f"export_u{s}"]
        gen_t = by_name[f"eval_generate_u{s}"]
        scr_t = by_name[f"eval_score_u{s}"]
        assert exp_t["deps"] == [by_name["train"]["id"]]
        assert exp_t["cpus"] <= 12 and exp_t["gpus"] == 0
        assert gen_t["deps"] == [exp_t["id"]]
        assert gen_t["gpus"] == 8
        assert scr_t["deps"] == [gen_t["id"]]
        assert scr_t["cpus"] <= 12 and scr_t["gpus"] == 0


def test_resume_skips_completed_steps(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    exp = "resume-exp"
    for s in (80, 160):
        ckpt = paths.ckpt_dir(exp, s)
        hf = ckpt / "hf"
        hf.mkdir(parents=True)
        (hf / "config.json").write_text("{}")
        (hf / "model.safetensors").write_bytes(b"ok")
    ev80 = paths.eval_dir(exp, 80, "all")
    ev80.mkdir(parents=True)
    (ev80 / "summary.json").write_text('{"ok": true}')

    tasks = hq.build_workflow_tasks(
        exp_name=exp,
        steps=[80, 160],
        mode="eval_only",
        suite="all",
        include_train=False,
        skip_completed=True,
    )
    names = [t["name"] for t in tasks]
    assert names == ["eval_generate_u160", "eval_score_u160"]


def test_run_task_detects_fusion_plugin_and_skips_completed(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    monkeypatch.setenv("MIRROROPD_DISABLE_LOCAL_VENV", "1")
    hf = tmp_path / "hf_model"
    hf.mkdir()
    (hf / "config.json").write_text(json.dumps({"architectures": ["MirrorOPDFusionForCausalLM"]}))
    (hf / "model.safetensors").write_bytes(b"weights")
    assert run_task.detect_vllm_plugins(hf) == "mirroropd_fusion"

    plain = tmp_path / "plain_model"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
    assert run_task.detect_vllm_plugins(plain) == ""

    assert run_task.main(["export", "--src", str(tmp_path / "missing_ckpt"), "--dst", str(hf)]) == 0

    ev = paths.eval_dir("done-exp", 80, "all")
    ev.mkdir(parents=True)
    (ev / "summary.json").write_text('{"ok": true}')
    assert run_task.main(["eval", "--model", str(hf), "--suite", "all", "--name", "done-exp", "--step", "80"]) == 0


@pytest.mark.parametrize("tmp", [False, True])
def test_train_skips_completed_model(monkeypatch, tmp_path, capsys, tmp):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    marker = paths.model_dir("done", tmp=tmp) / "TRAIN_COMPLETE"
    marker.parent.mkdir(parents=True)
    marker.touch()
    monkeypatch.setattr(run_task, "_maybe_reexec_local_venv", lambda *a, **kw: pytest.fail("unexpected setup"))
    args = ["train", "--name", "done", "--config-yaml", "unused.yaml"]
    assert run_task.main([*args, "--tmp"] if tmp else args) == 0
    assert f"[run_task] skip train (already complete): {marker}" in capsys.readouterr().out


@pytest.mark.parametrize("override", [False, True])
def test_train_runs_without_marker_or_with_skip_disabled(monkeypatch, tmp_path, override):
    from unittest.mock import Mock

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    launch = Mock()
    monkeypatch.setattr(run_task.train, "run_train", launch)
    args = ["--no-local-venv", "train", "--name", "sample"]
    if override:
        directory = paths.model_dir("sample")
        directory.mkdir(parents=True)
        (directory / "TRAIN_COMPLETE").touch()
        args.append("--no-skip-if-done")
    assert run_task.main(args) == 0
    launch.assert_called_once_with("sample", {}, tmp=False)


def test_eval_multi_gpu_pool_orchestration(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    hf = tmp_path / "hf"
    hf.mkdir()
    (hf / "config.json").write_text("{}")
    (hf / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setattr(
        evaluation,
        "load_suite_questions",
        lambda suite: ([{"id": "q1", "dataset": "MATH-500"}], {}, {}, "qh"),
    )
    monkeypatch.setattr(evaluation, "checkpoint_identity", lambda p: "cid")
    monkeypatch.setattr(evaluation, "model_inventory", lambda p: {"model.safetensors": 7})
    monkeypatch.setattr(evaluation, "_check_output_binding", lambda *a, **kw: None)

    from examples.mirroropd.launchers import eval_pool

    calls = []
    monkeypatch.setattr(eval_pool, "run_pool", lambda targets, **kwargs: calls.append((targets, kwargs)))
    for phase in ("all", "generate"):
        evaluation.run_eval(model=hf, suite="math5_n32", name="sharded", step=80, phase=phase, gpus=4)
    assert len(calls) == 2
    for (targets, options), score in zip(calls, (True, False), strict=True):
        assert targets == [eval_pool.Target("sharded", "80", str(hf), "math5_n32")]
        assert options["gpus"] == 4 and options["score"] is score


def test_local_ray_python_override(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    local = str(run_task.local_venv.DEFAULT_DST / "bin/python")
    shared = str(run_task.local_venv.DEFAULT_SRC / "bin/python")
    monkeypatch.setattr(run_task.sys, "executable", local)
    calls = []
    monkeypatch.setattr(run_task.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    for configured in (shared, "/custom/python"):
        cfg.write_text(f"ray_kwargs:\n  ray_init:\n    runtime_env:\n      py_executable: {configured}\n")
        run_task._run_train_yaml("test", cfg, tmp=True)
    override = f"ray_kwargs.ray_init.runtime_env.py_executable={local}"
    assert override in calls[0] and override not in calls[1]


@pytest.mark.parametrize("extra", [0, 1])
def test_status_priorities_and_journal_threshold(tmp_path, monkeypatch, capsys, extra):
    from types import SimpleNamespace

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
    from unittest.mock import Mock

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    server = tmp_path / "hq"
    monkeypatch.setenv("HQ_SERVER_DIR", str(server))
    access = server / "hq-current/access.json"
    access.parent.mkdir(parents=True)
    access.write_text('{"server_uid":"local"}')
    tasks = hq.build_workflow_tasks(exp_name="sample", steps=[80], mode="eval_only", use_gpu_guard=True)
    directory = paths.model_dir("sample") / "logs/hq/submit_original"
    directory.mkdir(parents=True)
    graph = []
    for task in tasks:
        task["env"] = dict(task["env"], HQ_SERVER_DIR=str(server))
        graph.append({"program": {"args": task["command"], "stdout": task["log"], "env": task["env"]}})
    workflow = hq.render_workflow_toml("sample", tasks, log_dir=directory.parent)
    (directory / "workflow.toml").write_text(workflow.replace('.out"', '.log"'))
    metadata = [{k: v for k, v in task.items() if k != "env"} for task in tasks]
    receipt = dict(job_id=11, server_uid="local", server_dir=str(server), tasks=metadata)
    (directory / "hq-job.json").write_text(json.dumps(receipt))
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


def test_reprioritize_waiting(queued_job, capsys):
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
    assert tasks[0]["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert "HQ_SERVER_DIR" not in tasks[0]["env"]
    assert tasks[1]["command"][2] == "gpu_guard"
    assert submit.call_args.kwargs["output"] != directory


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
    path.write_text(json.dumps(dict(json.loads(path.read_text()), server_uid="stale")))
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
