# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit and contract tests for unified train.py, eval.py, and runtime.py launchers."""

from __future__ import annotations

import copy
import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml
from omegaconf import OmegaConf

from examples.mirroropd import paths
from examples.mirroropd.launchers import checkpoints, policy, runtime, train
from examples.mirroropd.launchers import eval as evaluation
from tests.examples._helpers import (
    formal_cfg,
    make_full_ckpt,
    make_hf_dir,
    make_model_only_ckpt,
    readonly_model_dir,
)
from verl.experimental.rollout_policy.identity import checkpoint_identity
from verl.trainer.evaluation.artifacts import identity
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
from verl.trainer.evaluation.standalone import input_binding

_REAL_SUBPROCESS_RUN = subprocess.run
_FLOCK_PROBE = (
    "import fcntl, sys\n"
    "fh = open(sys.argv[1], 'a+')\n"
    "try:\n"
    "    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
    "    sys.exit(0)\n"
    "except BlockingIOError:\n"
    "    sys.exit(2)\n"
)


def _flock_is_held(lock_file: Path, *, python_exe: str = sys.executable) -> bool:
    res = _REAL_SUBPROCESS_RUN([python_exe, "-c", _FLOCK_PROBE, str(lock_file)], check=False)
    assert res.returncode in (0, 2)
    return res.returncode == 2


def _make_venv(root: Path, *, with_cfg: bool = True, managed: bool = False, stamp: str | None = None) -> Path:
    (root / "bin").mkdir(parents=True, exist_ok=True)
    py = root / "bin" / "python"
    py.write_text("#!/bin/sh\n", encoding="utf-8")
    if with_cfg:
        (root / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    if managed:
        (root / runtime.VENV_MANAGED_SENTINEL).write_text("mirroropd-managed-venv\n", encoding="utf-8")
    if stamp is not None:
        (root / ".sync_stamp").write_text(stamp + "\n", encoding="utf-8")
    return py


def _write_cloud_receipt(path: Path, url: str, *, rows: int = 1) -> None:
    path.write_text(json.dumps({"mode": "cloud", "uploaded": True, "url": url, "rows": rows}), encoding="utf-8")


def _load_launch_cfg(cmd: list[str]) -> tuple[Path, str, dict[str, Any]]:
    cfg_dir = Path(cmd[cmd.index("--config-path") + 1])
    cfg_name = cmd[cmd.index("--config-name") + 1]
    return cfg_dir, cfg_name, OmegaConf.to_container(OmegaConf.load(cfg_dir / f"{cfg_name}.yaml"), resolve=True)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _build_all_suite_fixture(tmp_path: Path) -> tuple[Path, Path]:
    hf = make_hf_dir(tmp_path / "hf_model", with_tokenizer_config=True)
    bench = tmp_path / "data" / "benchmarks"
    bench.mkdir(parents=True)
    math_proto = GenerationProtocol(max_new_tokens=32, stop_token_ids=(151643, 151645))
    ood_proto = GenerationProtocol(max_new_tokens=16, stop_token_ids=(151643, 151645))
    m_ds = DatasetSpec("MATH-500", "math", str(bench / "MATH-500.parquet"), "math", 2, "math")
    o_ds = DatasetSpec("IFEval", "if", str(bench / "IFEval.parquet"), "ifeval", 1, "if")
    (bench / "math5_questions.json").write_text(
        json.dumps(
            {
                "questions": [{"id": "m0", "dataset": "MATH-500", "domain": "math", "prompt_ids": [1, 2]}],
                "datasets": {"MATH-500": m_ds.__dict__},
                "protocols": {"math": math_proto.metadata()},
            }
        ),
        encoding="utf-8",
    )
    (bench / "ood3_questions.json").write_text(
        json.dumps(
            {
                "questions": [{"id": "o0", "dataset": "IFEval", "domain": "if", "prompt_ids": [3, 4]}],
                "datasets": {"IFEval": o_ds.__dict__},
                "protocols": {"if": ood_proto.metadata()},
            }
        ),
        encoding="utf-8",
    )
    return hf, tmp_path / "data"


def _populate_complete_eval_dir(
    out_dir: Path, *, hf: Path, suite: str
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    questions, datasets, protocols, qhash = evaluation.load_suite_questions(suite)
    model_id = checkpoint_identity(hf)
    inputs = {"model": model_id, "questions": qhash, "canonical": True, "primary_sample0": []}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inputs.json").write_text(json.dumps(input_binding(inputs, datasets, protocols)), encoding="utf-8")
    rows, scores = [], []
    for q in questions:
        spec = datasets[q["dataset"]]
        proto = protocols[spec.protocol]
        for idx in range(spec.n):
            key = (q["dataset"], q["id"], idx)
            rid = evaluation.canonical_row_id(model_id, key)
            rows.append(
                {
                    "id": rid,
                    "dataset": q["dataset"],
                    "source_id": q["id"],
                    "sample_index": idx,
                    "seed": proto.sample_seed(*key),
                    "protocol_id": proto.protocol_id,
                    "response_ids": [10, 11],
                    "response_tokens": 2,
                }
            )
            scores.append(
                {
                    "id": rid,
                    "dataset": q["dataset"],
                    "source_id": q["id"],
                    "sample_index": idx,
                    "score": 1.0,
                    "canonical_score": 1.0,
                }
            )
    _write_jsonl(out_dir / "responses.jsonl", rows)
    _write_jsonl(out_dir / "scores.jsonl", scores)
    for name, data in (
        ("metrics.json", {"acc": 1.0}),
        ("summary.json", {"acc": 1.0}),
        ("complete.json", {"expected": len(rows), "responses": len(rows), "scores": len(scores)}),
    ):
        (out_dir / name).write_text(json.dumps(data), encoding="utf-8")
    return model_id, rows, scores


# ---------------------------------------------------------------------------
# 1. runtime.py Contracts
# ---------------------------------------------------------------------------


def test_exclusive_lock_preserves_content_and_blocks_contenders(tmp_path: Path) -> None:
    lock_file = tmp_path / "nested" / "dir" / "pool.lock"
    lock_file.parent.mkdir(parents=True)
    lock_file.write_text("existing-payload\n", encoding="utf-8")

    with runtime.exclusive_lock(lock_file) as acquired:
        assert acquired == lock_file and lock_file.read_text(encoding="utf-8") == "existing-payload\n"
        with lock_file.open("a+", encoding="utf-8") as contender:
            with pytest.raises(BlockingIOError):
                fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    with lock_file.open("a+", encoding="utf-8") as contender:
        fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(contender.fileno(), fcntl.LOCK_UN)
    assert lock_file.read_text(encoding="utf-8") == "existing-payload\n"


def test_clean_ray_env_and_detect_vllm_plugins(tmp_path: Path) -> None:
    env = {
        "RAY_ADDRESS": "10.0.0.1:6379",
        "RAY_ADDRESS_FOO": "bar",
        "RAY_NAMESPACE": "ns",
        "RAY_JOB_ID": "job1",
        "KEEP_ME": "yes",
    }
    assert runtime.clean_ray_env(dict(env), local_guard=True) == env
    assert runtime.clean_ray_env(dict(env), local_guard=False) == {"KEEP_ME": "yes"}

    fusion_q2 = make_hf_dir(tmp_path / "f_q2", model_type="qwen2", architectures=["Qwen2MirrorOPDFusionForCausalLM"])
    fusion_gen = make_hf_dir(tmp_path / "f_gen", architectures=["MirrorOPDFusionForCausalLM"])
    plain_q2 = make_hf_dir(tmp_path / "p_q2", model_type="qwen2", architectures=["Qwen2ForCausalLM"])
    plain_q3 = make_hf_dir(tmp_path / "p_q3", architectures=["Qwen3ForCausalLM"])
    yaml_cfg = tmp_path / "train.yaml"
    yaml_cfg.write_text("vllm_plugin: mirroropd_fusion\n", encoding="utf-8")
    comment_yaml = tmp_path / "comment_only.yaml"
    comment_yaml.write_text("# MirrorOPDFusion / mirroropd_fusion is disabled\nmodel: qwen3\n", encoding="utf-8")

    assert runtime.detect_vllm_plugins(fusion_q2) == "mirroropd_fusion"
    assert runtime.detect_vllm_plugins(fusion_gen) == "mirroropd_fusion"
    assert runtime.detect_vllm_plugins(yaml_cfg) == "mirroropd_fusion"
    for no_plugin in (plain_q2, plain_q3, comment_yaml, None):
        assert runtime.detect_vllm_plugins(no_plugin) == ""
    assert paths.pretrained_model_root() == paths.model_root()

    target_env: dict[str, str] = {}
    runtime.apply_runtime_env(fusion_q2, env=target_env)
    assert target_env["VLLM_PLUGINS"] == "mirroropd_fusion" and target_env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


def test_resolve_python_env_overrides_and_reexec_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src, dst = tmp_path / "src_venv", tmp_path / "dst_venv"
    _make_venv(src)
    dst_py = _make_venv(dst, with_cfg=False, managed=True, stamp=runtime._build_venv_stamp(src))

    env = {"MIRROROPD_VENV_SRC": str(src), "MIRROROPD_VENV_DST": str(dst)}
    assert runtime.default_venv_src(env) == src and runtime.default_venv_dst(env) == dst
    assert runtime.resolve_python(env={**env, "MIRROROPD_DISABLE_LOCAL_VENV": "1"}) == Path(sys.executable)
    assert runtime.resolve_python(env=env) == dst_py

    exec_calls: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.delenv("MIRROROPD_LOCAL_VENV_ACTIVE", raising=False)
    monkeypatch.setattr(runtime, "resolve_python", lambda: dst_py)
    monkeypatch.setattr(runtime.os, "execve", lambda exe, argv, e: exec_calls.append((exe, list(argv), dict(e))))

    assert runtime.maybe_reexec_local_venv(["export", "--src", "x"], no_local_venv=True) is False and exec_calls == []
    assert runtime.maybe_reexec_local_venv(["export", "--src", "x"], no_local_venv=False) is True
    assert len(exec_calls) == 1
    exe, cmd, reexec_env = exec_calls[0]
    assert exe == str(dst_py) and cmd[:3] == [str(dst_py), "-m", "examples.mirroropd.launchers.runtime"]
    assert reexec_env["MIRROROPD_LOCAL_VENV_ACTIVE"] == "1" and reexec_env["MIRROROPD_LOCAL_VENV_REEXEC"] == "1"


def test_default_venv_dst_unmanaged_fallback_and_stable_py_executable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from examples.mirroropd.launchers import policy
    from examples.mirroropd.research.studies.offline_fkl import p0_base_study

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path / "models"))

    assert runtime.default_venv_dst({}) == Path("/tmp/mirroropd-venv-vllm028")
    validated_src, validated_dst = runtime.validate_venv_sync_paths(
        runtime.default_venv_src({}), runtime.default_venv_dst({})
    )
    assert validated_dst == Path("/tmp/mirroropd-venv-vllm028").resolve()
    assert validated_src == runtime.default_venv_src({}).resolve()

    src = tmp_path / "shared_venv"
    shared_py = _make_venv(src)
    unmanaged = tmp_path / "unmanaged_venv"
    unmanaged.mkdir()
    (unmanaged / "existing.txt").write_text("keep-me", encoding="utf-8")

    # Explicit unmanaged dst fails closed in validate, ensure, and resolve_python.
    for fn in (
        lambda: runtime.validate_venv_sync_paths(src, unmanaged),
        lambda: runtime.ensure_local_venv(src=src, dst=unmanaged),
        lambda: runtime.resolve_python(src=src, dst=unmanaged, env={}),
        lambda: runtime.resolve_python(env={"MIRROROPD_VENV_SRC": str(src), "MIRROROPD_VENV_DST": str(unmanaged)}),
    ):
        with pytest.raises(ValueError, match="unmanaged non-empty"):
            fn()
    assert not (unmanaged / runtime.VENV_MANAGED_SENTINEL).exists()

    # Implicit default destination warns and falls back safely without modifying unmanaged dir.
    monkeypatch.setattr(runtime, "default_venv_dst", lambda env=None: unmanaged)
    assert runtime.resolve_python(env={"MIRROROPD_VENV_SRC": str(src)}) == shared_py
    assert "Warning" in capsys.readouterr().err and not (unmanaged / runtime.VENV_MANAGED_SENTINEL).exists()
    assert (unmanaged / "existing.txt").read_text(encoding="utf-8") == "keep-me"
    assert runtime.resolve_python(env={"MIRROROPD_VENV_SRC": str(tmp_path / "missing_src")}) == Path(sys.executable)

    # Cold vs warm managed venv produces identical p0_runs config & train_complete_binding;
    # worker launch still rewrites per-attempt copy to local managed python.
    managed_dst = tmp_path / "managed_dst"
    monkeypatch.setattr(runtime, "default_venv_src", lambda env=None: src)
    monkeypatch.setattr(runtime, "default_venv_dst", lambda env=None: managed_dst)
    runner = p0_base_study.RUNNER
    arm = runner.select_online_arms("weak_rkl")[0]

    assert policy._default_py_executable() == str(shared_py)
    exp_name, cfg_cold = runner.build_online_arm_config(
        arm.key, mode="formal", validate_distillation=True, validate_policy=True
    )
    bind_cold = checkpoints.train_complete_binding(exp_name, cfg_cold, 48)

    managed_py = _make_venv(managed_dst, with_cfg=False, managed=True)
    assert policy._default_py_executable() == str(shared_py)
    _, cfg_warm = runner.build_online_arm_config(
        arm.key, mode="formal", validate_distillation=True, validate_policy=True
    )
    assert cfg_cold["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == str(shared_py)
    assert cfg_warm == cfg_cold and checkpoints.train_complete_binding(arm.exp_name, cfg_warm, 48) == bind_cold

    launch_copy = copy.deepcopy(cfg_cold)
    monkeypatch.setattr(train.sys, "executable", str(managed_py))
    reexec_env = {
        "MIRROROPD_LOCAL_VENV_REEXEC": "1",
        "MIRROROPD_VENV_SRC": str(src),
        "MIRROROPD_VENV_DST": str(managed_dst),
    }
    assert train._maybe_rewrite_ray_py_executable(launch_copy, reexec_env) is True
    assert launch_copy["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == str(managed_py)
    assert cfg_cold["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == str(shared_py)


def test_ensure_local_venv_ownership_guard_and_runtime_eval_pool_forwarding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from examples.mirroropd.launchers import eval_pool

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    src = tmp_path / "src_venv"
    _make_venv(src)

    rsync_calls: list[list[str]] = []
    monkeypatch.setattr(runtime.subprocess, "run", lambda cmd, **kw: rsync_calls.append(list(cmd)))

    # 1. Overlapping src/dst, dangerous roots, symlink, and file destinations all rejected before rsync.
    nested_parent = tmp_path / "venv_parent"
    nested_src = nested_parent / "src_venv"
    _make_venv(nested_src, with_cfg=False)
    for bad_dst in (nested_src, nested_src / "nested", nested_parent):
        with pytest.raises(ValueError, match="overlapping"):
            runtime.ensure_local_venv(src=nested_src, dst=bad_dst)

    dangerous_roots = (
        Path("/"),
        Path("/tmp"),
        Path.home(),
        paths.REPO_ROOT,
        paths.workspace_root(),
        paths.store_root(),
    )
    for dangerous in dangerous_roots:
        with pytest.raises(ValueError, match="unsafe MIRROROPD_VENV_DST"):
            runtime.ensure_local_venv(src=src, dst=dangerous)

    real_dir = tmp_path / "real_target"
    real_dir.mkdir()
    link_dst = tmp_path / "link_dst"
    link_dst.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        runtime.ensure_local_venv(src=src, dst=link_dst)
    file_dst = tmp_path / "regular_file"
    file_dst.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="non-directory"):
        runtime.ensure_local_venv(src=src, dst=file_dst)
    assert rsync_calls == []

    # 2. Managed sync: sentinel protection, static CUDA symlinks, dist-info stamp, shebang rewrite.
    (src / "cuda-toolkit-13.0").mkdir()
    (src / "cuda-compat").mkdir()
    site_pkg = src / "lib" / "python3.12" / "site-packages"
    (site_pkg / "nvidia").mkdir(parents=True)
    (site_pkg / "demo-1.0.dist-info").mkdir(parents=True)
    stamp_before = runtime._build_venv_stamp(src)
    (site_pkg / "demo-2.0.dist-info").mkdir(parents=True)
    assert runtime._build_venv_stamp(src) != stamp_before and "layout:cuda-symlink-v1" in runtime._build_venv_stamp(src)

    def fake_rsync_with_scripts(cmd: list[str], **kwargs) -> None:
        rsync_calls.append(list(cmd))
        dst_dir = Path(cmd[-1])
        _make_venv(dst_dir, with_cfg=False)
        tool = dst_dir / "bin" / "ray"
        tool.write_text(f"#!{src.resolve()}/bin/python3\nprint('ok')\n", encoding="utf-8")
        os.chmod(tool, 0o755)

    monkeypatch.setattr(runtime.subprocess, "run", fake_rsync_with_scripts)
    fresh_dst = tmp_path / "managed_venv"
    assert runtime.ensure_local_venv(src=src, dst=fresh_dst) == fresh_dst.resolve()
    assert (fresh_dst / runtime.VENV_MANAGED_SENTINEL).is_file() and (fresh_dst / ".sync_stamp").is_file()
    assert len(rsync_calls) == 1
    assert f"--filter=P {runtime.VENV_MANAGED_SENTINEL}" in rsync_calls[0]
    assert (
        "--exclude=/cuda-toolkit-*" in rsync_calls[0]
        and "--exclude=/lib/python*/site-packages/nvidia" in rsync_calls[0]
    )
    assert (fresh_dst / "cuda-toolkit-13.0").is_symlink()
    assert (fresh_dst / "cuda-toolkit-13.0").resolve() == (src / "cuda-toolkit-13.0").resolve()
    assert (fresh_dst / "lib" / "python3.12" / "site-packages" / "nvidia").is_symlink()
    assert (fresh_dst / "bin" / "ray").read_text(encoding="utf-8").startswith(f"#!{fresh_dst.resolve()}/bin/python3\n")

    # Cached stamp skips rsync; stale stamp on managed dir re-syncs cleanly.
    assert runtime.ensure_local_venv(src=src, dst=fresh_dst) == fresh_dst.resolve() and len(rsync_calls) == 1
    (fresh_dst / ".sync_stamp").write_text("old-stamp\n", encoding="utf-8")
    assert runtime.ensure_local_venv(src=src, dst=fresh_dst) == fresh_dst.resolve() and len(rsync_calls) == 2

    # Multi-line/symlinked shebang rewrite skips ELF binaries; stale CUDA symlink is pruned.
    src_link = tmp_path / "src_symlink"
    src_link.symlink_to(src)
    sh_wrap = fresh_dst / "bin" / "wrapped_tool"
    sh_wrap.write_text(f"#!/bin/sh\n'''exec' '{src_link}/bin/python3' \"$0\" \"$@\"\n' '''\n", encoding="utf-8")
    elf_bin = fresh_dst / "bin" / "native_bin"
    elf_bytes = b"\x7fELF" + f"{src.resolve()}/bin/python3".encode()
    elf_bin.write_bytes(elf_bytes)
    runtime._rewrite_venv_shebangs(src_link, src.resolve(), fresh_dst.resolve())
    assert f"'{fresh_dst.resolve()}/bin/python3'" in sh_wrap.read_text(encoding="utf-8")
    assert elf_bin.read_bytes() == elf_bytes

    (src / "cuda-compat").rmdir()
    assert (fresh_dst / "cuda-compat").is_symlink()
    runtime._symlink_static_cuda_dirs(src, fresh_dst)
    assert not (fresh_dst / "cuda-compat").exists() and not (fresh_dst / "cuda-compat").is_symlink()

    # runtime eval-pool CLI forwards --worker-idle-timeout and --score-timeout.
    forwarded: list[list[str]] = []
    monkeypatch.setattr(eval_pool, "main", lambda argv: forwarded.append(list(argv)) or 0)
    cli = "--no-local-venv eval-pool --gpus 4 --worker-idle-timeout 120 --score-timeout 240 --target exp:80:/m:all"
    assert runtime.main(cli.split()) == 0
    assert forwarded == [
        "--gpus 4 --workers 16 --target exp:80:/m:all --worker-idle-timeout 120.0 --score-timeout 240.0".split()
    ]


def test_runtime_cli_export_checks_export_source_receipt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src = make_full_ckpt(tmp_path / "ckpts" / "global_step_2", global_step=2, update=16, world_size=2)
    dst = make_hf_dir(tmp_path / "out_hf", model_type="qwen2")

    export_calls: list[tuple[Path, Path]] = []
    monkeypatch.setattr(checkpoints, "export_hf", lambda s, d: export_calls.append((Path(s), Path(d))) or Path(d))

    assert runtime.main(["--no-local-venv", "export", "--src", str(src), "--dst", str(dst)]) == 0
    assert export_calls == [(src, dst)]

    export_calls.clear()
    (dst / "export_source.json").write_text(json.dumps(checkpoints._export_manifest(src)), encoding="utf-8")
    assert runtime.main(["--no-local-venv", "export", "--src", str(src), "--dst", str(dst)]) == 0
    assert export_calls == []


def test_runtime_cli_train_delegates_skip_strictly_to_run_train(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    exp_dir = paths.model_dir("rt-smoke", tmp=True)
    cfg_yaml = tmp_path / "smoke.yaml"
    cfg_yaml.write_text(
        f"trainer:\n  logger: [console]\n  total_training_steps: 2\n  save_freq: -1\n"
        f"  default_local_dir: {exp_dir}/ckpts\n  rollout_data_dir: {exp_dir}/rollouts\n",
        encoding="utf-8",
    )

    composed = policy.compose_training_config(cfg_yaml)
    checkpoints.write_train_complete(exp_dir, binding=checkpoints.train_complete_binding("rt-smoke", composed, 2))
    base_argv = ["--no-local-venv", "train", "--name", "rt-smoke", "--tmp", "--config-yaml", str(cfg_yaml)]

    delegated: list[dict] = []
    with monkeypatch.context() as mp:
        mp.setattr(train, "run_train", lambda name, cfg=None, **kw: delegated.append({"name": name, **kw}) or exp_dir)
        assert runtime.main(base_argv) == 0
    assert len(delegated) == 1 and delegated[0]["config_yaml"] == cfg_yaml and delegated[0]["skip_if_done"] is True

    monkeypatch.setattr(train, "_git_commit", lambda: "abc123")
    launch_calls: list[list[str]] = []
    monkeypatch.setattr(train.subprocess, "run", lambda cmd, **kw: launch_calls.append(list(cmd)))

    assert runtime.main(base_argv) == 0 and launch_calls == []
    with pytest.raises(ValueError, match="swanlab"):
        runtime.main([*base_argv, "trainer.logger=[console,swanlab]"])
    assert runtime.main([*base_argv[:5], "--no-skip-if-done", *base_argv[5:]]) == 0 and len(launch_calls) == 1


def test_runtime_cli_eval_requires_authoritative_identity_bound_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hf, data_root = _build_all_suite_fixture(tmp_path)
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("DATA_ROOT", str(data_root))

    out_dir = paths.eval_dir("rt-eval", 16, "math5_n32", tmp=True)
    out_dir.mkdir(parents=True)
    eval_calls: list[dict] = []
    monkeypatch.setattr(evaluation, "run_eval", lambda **kw: eval_calls.append(kw) or out_dir)
    argv = f"--no-local-venv eval --model {hf} --suite math5_n32 --name rt-eval --step 16 --tmp".split()

    # Stale summary.json alone MUST NOT skip or hash weights.
    (out_dir / "summary.json").write_text(json.dumps({"acc": 0.9}), encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(
            evaluation,
            "resolve_expected_model_identity",
            lambda *a, **kw: pytest.fail("should not hash weights when completion markers are missing"),
        )
        assert runtime.main(argv) == 0 and len(eval_calls) == 1

    eval_calls.clear()
    _populate_complete_eval_dir(out_dir, hf=hf, suite="math5_n32")
    assert runtime.main(argv) == 0 and eval_calls == []

    (hf / "model.safetensors").write_bytes(b"new-changed-weights")
    assert runtime.main(argv) == 0 and len(eval_calls) == 1


# ---------------------------------------------------------------------------
# 2. Unified train.py Contracts
# ---------------------------------------------------------------------------


def test_train_config_mutual_exclusion_yaml_hydra_and_immutable_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setattr(train, "_git_commit", lambda: "cafe1234")
    exp_dir = paths.model_dir("yaml-exp", tmp=False).resolve()

    search_dir = tmp_path / "hydra_extra"
    search_dir.mkdir()
    base_cfg = {"base_seed": 11, **formal_cfg(exp_dir, save_freq=-1)}
    base_cfg["trainer"]["total_training_steps"] = 4
    (search_dir / "base_formal.yaml").write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    yaml_cfg = cfg_dir / "exp.yaml"
    yaml_cfg.write_text(
        f"hydra:\n  searchpath:\n    - file://{search_dir}\n"
        "defaults:\n  - base_formal\n  - _self_\n"
        "data:\n  seed: ${base_seed}\n"
        "actor_rollout_ref:\n  model:\n    path: initial\n",
        encoding="utf-8",
    )
    json_cfg = cfg_dir / "exp.json"
    json_cfg.write_text(json.dumps({"trainer": {"logger": ["console"]}}), encoding="utf-8")

    # 1. Mutual exclusion in API & CLI, policy enforcement on YAML, and zero-file dry-run.
    with pytest.raises(ValueError, match="mutually exclusive"):
        train.run_train("yaml-exp", config_json=json_cfg, config_yaml=yaml_cfg, dry_run=True)
    with pytest.raises(SystemExit):
        train.main(["run", "--name", "yaml-exp", "--config-json", str(json_cfg), "--config-yaml", str(yaml_cfg)])
    with pytest.raises(ValueError, match="swanlab"):
        train.run_train(
            "yaml-exp",
            config_yaml=yaml_cfg,
            overrides=["trainer.logger=[console]"],
            dry_run=True,
            env={"SWANLAB_API_KEY": "k"},
        )

    assert (
        train.run_train(
            "yaml-exp", config_yaml=yaml_cfg, overrides=["base_seed=99"], dry_run=True, env={"SWANLAB_API_KEY": "k"}
        )
        == exp_dir
    )
    assert not exp_dir.exists()

    # 2. Immutable exp_dir/config.yaml preserved across dry-run, transient failure, retry, and skip!
    exp_dir.mkdir(parents=True)
    immutable_input = exp_dir / "config.yaml"
    immutable_bytes = yaml_cfg.read_bytes()
    immutable_input.write_bytes(immutable_bytes)

    before_entries = sorted(p.name for p in exp_dir.iterdir())
    train.run_train(
        "yaml-exp", config_yaml=immutable_input, overrides=["base_seed=99"], dry_run=True, env={"SWANLAB_API_KEY": "k"}
    )
    assert (
        sorted(p.name for p in exp_dir.iterdir()) == before_entries and immutable_input.read_bytes() == immutable_bytes
    )

    seen_attempts: list[tuple[Path, str, dict[str, Any]]] = []

    def fake_fail_then_succeed(cmd: list[str], **kw: Any) -> None:
        attempt_dir, cfg_name, loaded = _load_launch_cfg(cmd)
        assert attempt_dir.parent == exp_dir / "attempts" and cfg_name == "launch_config"
        meta = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))
        seen_attempts.append((attempt_dir, meta["config_sha256"], loaded))
        if len(seen_attempts) == 1:
            raise RuntimeError("simulated transient failure")
        _write_cloud_receipt(Path(kw["env"]["MIRROROPD_RUN_RECEIPT"]), "https://swanlab.cn/run/yaml", rows=4)

    monkeypatch.setattr(train.subprocess, "run", fake_fail_then_succeed)
    with pytest.raises(RuntimeError, match="transient failure"):
        train.run_train(
            "yaml-exp", config_yaml=immutable_input, overrides=["base_seed=99"], env={"SWANLAB_API_KEY": "k"}
        )
    assert immutable_input.read_bytes() == immutable_bytes

    train.run_train("yaml-exp", config_yaml=immutable_input, overrides=["base_seed=99"], env={"SWANLAB_API_KEY": "k"})
    assert immutable_input.read_bytes() == immutable_bytes
    assert len(seen_attempts) == 2 and seen_attempts[0][0] != seen_attempts[1][0]
    assert seen_attempts[0][1] == seen_attempts[1][1]
    assert seen_attempts[1][2]["data"]["seed"] == 99 and seen_attempts[1][2]["trainer"]["use_v1"] is True

    # Attempt 3 skips cleanly against untouched immutable config.yaml.
    monkeypatch.setattr(train.subprocess, "run", lambda *a, **kw: pytest.fail("should skip verified complete run"))
    train.run_train("yaml-exp", config_yaml=immutable_input, overrides=["base_seed=99"], env={"SWANLAB_API_KEY": "k"})
    assert immutable_input.read_bytes() == immutable_bytes


def test_train_ray_env_cleaning_plugin_probing_and_selective_py_executable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    fusion_model = make_hf_dir(
        tmp_path / "fusion", architectures=["MirrorOPDFusionForCausalLM"], with_tokenizer_config=True
    )
    src_venv, dst_venv = tmp_path / "shared_venv", tmp_path / "local_venv"
    shared_py = _make_venv(src_venv, with_cfg=False)
    local_py = _make_venv(dst_venv, with_cfg=False)

    real_py = sys.executable
    monkeypatch.setattr(train.sys, "executable", str(local_py))
    monkeypatch.setattr(train, "_git_commit", lambda: "abc123")
    captured: list[tuple[dict[str, str], dict[str, Any]]] = []
    monkeypatch.setattr(
        train.subprocess, "run", lambda cmd, **kw: captured.append((dict(kw["env"]), _load_launch_cfg(cmd)[2]))
    )

    base_env = {
        "MIRROROPD_VENV_SRC": str(src_venv),
        "MIRROROPD_VENV_DST": str(dst_venv),
        "RAY_ADDRESS": "10.0.0.1:6379",
        "RAY_ADDRESS_EXTRA": "x",
        "RAY_NAMESPACE": "ns",
        "RAY_JOB_ID": "job1",
    }
    cfg1 = {
        "trainer": {"logger": ["console"], "save_freq": -1},
        "actor_rollout_ref": {"model": {"path": str(fusion_model)}},
        "ray_kwargs": {"ray_init": {"runtime_env": {"py_executable": str(shared_py)}}},
    }

    # 1. Re-exec + shared venv -> rewrite py_executable, probe plugin, scrub Ray vars.
    train.run_train("reexec-shared", cfg1, tmp=True, env={**base_env, "MIRROROPD_LOCAL_VENV_REEXEC": "1"})
    env1, written1 = captured[-1]
    assert written1["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == str(local_py)
    assert env1["VLLM_PLUGINS"] == "mirroropd_fusion"
    assert all(k not in env1 for k in ("RAY_ADDRESS", "RAY_ADDRESS_EXTRA", "RAY_NAMESPACE", "RAY_JOB_ID"))

    # 2. Custom interpreter preserved even after re-exec.
    cfg_custom = {**cfg1, "ray_kwargs": {"ray_init": {"runtime_env": {"py_executable": "/opt/custom/bin/python"}}}}
    train.run_train("reexec-custom", cfg_custom, tmp=True, env={**base_env, "MIRROROPD_LOCAL_VENV_REEXEC": "1"})
    assert captured[-1][1]["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == "/opt/custom/bin/python"

    # 3. Direct local_py rewrites shared venv; shared_py runner does NOT rewrite.
    train.run_train("direct-local-venv", cfg1, tmp=True, env=base_env)
    assert captured[-1][1]["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == str(local_py)
    monkeypatch.setattr(train.sys, "executable", str(shared_py))
    train.run_train("shared-venv-runner", cfg1, tmp=True, env=base_env)
    assert captured[-1][1]["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == str(shared_py)
    monkeypatch.setattr(train.sys, "executable", str(local_py))

    # 4. local_guard=True preserves ambient Ray vars; plugin detection happens before Hydra compose.
    cfg_interp = {
        "trainer": {"logger": ["console"], "save_freq": -1},
        "actor_rollout_ref": {"model": {"path": str(fusion_model)}},
        "plugin_seen_during_compose": "${oc.env:VLLM_PLUGINS,missing}",
    }
    train.run_train("local-guard", cfg_interp, tmp=True, local_guard=True, env=base_env)
    env4, written4 = captured[-1]
    assert env4["RAY_ADDRESS"] == "10.0.0.1:6379" and env4["RAY_NAMESPACE"] == "ns"
    assert written4["plugin_seen_during_compose"] == "mirroropd_fusion"

    # 5. Non-dry-run run_train holds exp_dir/.train.lock across processes.
    lock_file = paths.model_dir("lock-check", tmp=True).resolve() / ".train.lock"
    lock_observed: list[bool] = []
    monkeypatch.setattr(
        train.subprocess, "run", lambda cmd, **kw: lock_observed.append(_flock_is_held(lock_file, python_exe=real_py))
    )
    train.run_train("lock-check", cfg1, tmp=True, env=base_env)
    assert lock_observed == [True] and _flock_is_held(lock_file, python_exe=real_py) is False


def test_train_per_attempt_receipt_rejects_stale_and_verifies_checkpoints_and_binding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setattr(train, "_git_commit", lambda: "deadbeef")
    exp_name = "formal-v2"
    exp_dir = paths.model_dir(exp_name, tmp=False).resolve()
    exp_dir.mkdir(parents=True)

    stale_receipt = exp_dir / "swanlab_receipt.json"
    _write_cloud_receipt(stale_receipt, "https://swanlab.cn/stale", rows=5)
    cfg = formal_cfg(
        exp_dir, save_freq=1, update_budget={"total": 80, "eval_every": 16, "save_every": 16, "save_at": [32]}
    )
    key_env = {"SWANLAB_API_KEY": "secret-key"}
    seen_receipt_paths: list[Path] = []

    # Attempt 1: missing unique per-attempt receipt fails despite stale swanlab_receipt.json.
    def fake_run_no_receipt(cmd: list[str], **kw: Any) -> None:
        driver_receipt = Path(kw["env"]["MIRROROPD_RUN_RECEIPT"])
        ray_receipt = Path(
            _load_launch_cfg(cmd)[2]["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["MIRROROPD_RUN_RECEIPT"]
        )
        assert driver_receipt == ray_receipt and driver_receipt != stale_receipt and not driver_receipt.exists()
        seen_receipt_paths.append(driver_receipt)

    monkeypatch.setattr(train.subprocess, "run", fake_run_no_receipt)
    with pytest.raises(RuntimeError, match="receipt missing"):
        train.run_train(exp_name, cfg, env=key_env)
    assert not (exp_dir / checkpoints.TRAIN_COMPLETE_FILENAME).exists()

    # Attempt 2: valid receipt, unresumable model_only terminal checkpoint fails.
    def fake_run_bad_terminal(cmd: list[str], **kw: Any) -> None:
        receipt = Path(kw["env"]["MIRROROPD_RUN_RECEIPT"])
        assert receipt not in seen_receipt_paths
        seen_receipt_paths.append(receipt)
        _write_cloud_receipt(receipt, "https://swanlab.cn/run/2", rows=10)
        make_model_only_ckpt(exp_dir / "ckpts" / "global_step_2", update=32, global_step=2)
        make_model_only_ckpt(exp_dir / "ckpts" / "global_step_5", update=80, global_step=5)

    monkeypatch.setattr(train.subprocess, "run", fake_run_bad_terminal)
    with pytest.raises(ValueError, match="lacks full recovery state"):
        train.run_train(exp_name, cfg, env=key_env)
    assert not (exp_dir / checkpoints.TRAIN_COMPLETE_FILENAME).exists()

    # Attempt 3: valid receipt + full terminal checkpoint publishes u32/u80 & bound TRAIN_COMPLETE.
    def fake_run_good(cmd: list[str], **kw: Any) -> None:
        receipt = Path(kw["env"]["MIRROROPD_RUN_RECEIPT"])
        assert receipt not in seen_receipt_paths
        seen_receipt_paths.append(receipt)
        _write_cloud_receipt(receipt, "https://swanlab.cn/run/3", rows=12)
        (exp_dir / "ckpts" / "global_step_5" / "snapshot.json").unlink(missing_ok=True)
        make_full_ckpt(exp_dir / "ckpts" / "global_step_5", global_step=5, update=80)

    monkeypatch.setattr(train.subprocess, "run", fake_run_good)
    assert train.run_train(exp_name, cfg, env=key_env) == exp_dir
    assert (exp_dir / "ckpts" / "u32").is_symlink() and (exp_dir / "ckpts" / "u80").is_symlink()
    assert json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))["swanlab_url"] == "https://swanlab.cn/run/3"
    assert train.is_train_complete(exp_dir, exp_name=exp_name, config=cfg)

    # Exact replay skips subprocess; extended budget invalidates binding and reruns.
    monkeypatch.setattr(train.subprocess, "run", lambda *a, **kw: pytest.fail("should skip verified complete run"))
    assert train.run_train(exp_name, cfg, env=key_env) == exp_dir

    rerun_calls: list[int] = []

    def fake_run_changed(cmd: list[str], **kw: Any) -> None:
        rerun_calls.append(1)
        _write_cloud_receipt(Path(kw["env"]["MIRROROPD_RUN_RECEIPT"]), "https://swanlab.cn/run/4", rows=12)
        make_full_ckpt(exp_dir / "ckpts" / "global_step_6", global_step=6, update=96)

    monkeypatch.setattr(train.subprocess, "run", fake_run_changed)
    cfg_extended = formal_cfg(
        exp_dir, save_freq=1, update_budget={"total": 96, "eval_every": 16, "save_every": 16, "save_at": [32]}
    )
    assert not train.is_train_complete(exp_dir, exp_name=exp_name, config=cfg_extended)
    train.run_train(exp_name, cfg_extended, env=key_env)
    assert rerun_calls == [1]


def test_train_complete_revalidates_recovery_artifacts_before_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setattr(train, "_git_commit", lambda: "abc123")
    exp_name = "revalidate-skip"
    exp_dir = paths.model_dir(exp_name, tmp=True).resolve()
    cfg = {
        "trainer": {
            "logger": ["console"],
            "save_freq": 2,
            "total_training_steps": 4,
            "default_local_dir": str(exp_dir / "ckpts"),
            "rollout_data_dir": str(exp_dir / "rollouts"),
        }
    }

    make_model_only_ckpt(exp_dir / "ckpts" / "global_step_2", update=2, global_step=2)
    terminal_ckpt = make_full_ckpt(exp_dir / "ckpts" / "global_step_4", global_step=4, update=4, with_reuse=False)
    marker = checkpoints.write_train_complete(exp_dir, binding=checkpoints.train_complete_binding(exp_name, cfg, 4))
    marker_bytes = marker.read_bytes()

    launch_calls: list[list[str]] = []
    monkeypatch.setattr(train.subprocess, "run", lambda cmd, **kw: launch_calls.append(list(cmd)))

    assert train.run_train(exp_name, cfg, tmp=True, skip_if_done=True) == exp_dir and launch_calls == []

    state_path = terminal_ckpt / "trainer_state.json"
    orig_state = state_path.read_bytes()

    # Corrupted/deleted trainer_state.json or deleted terminal checkpoint fails fast without overwriting marker.
    for sabotage in (
        lambda: state_path.write_text("{corrupt-json", encoding="utf-8"),
        lambda: state_path.unlink(),
        lambda: (state_path.write_bytes(orig_state), shutil.rmtree(terminal_ckpt)),
    ):
        sabotage()
        with pytest.raises(RuntimeError, match="recovery artifact verification failed"):
            train.run_train(exp_name, cfg, tmp=True, skip_if_done=True)
        assert launch_calls == [] and marker.read_bytes() == marker_bytes


@pytest.mark.parametrize("profile", sorted(policy.SMOKE_PROFILES))
def test_train_cli_tmp_smoke_profiles_use_pkg_reward(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, profile: str
) -> None:
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    student = make_hf_dir(tmp_path / "student", with_tokenizer_config=True)
    teacher = make_hf_dir(tmp_path / "teacher", with_tokenizer_config=True)
    base_args = (
        f"run --name smoke-{profile} --tmp --smoke-profile {profile} "
        f"--model-path {student} --teacher-model-path {teacher}"
    ).split()

    assert train.main([*base_args, "--dry-run"]) == 0
    exp_dir = paths.model_dir(f"smoke-{profile}", tmp=True)
    assert not exp_dir.exists()

    launched: list[dict[str, Any]] = []
    monkeypatch.setattr(train, "_git_commit", lambda: "abc123")
    monkeypatch.setattr(train.subprocess, "run", lambda cmd, **kw: launched.append(_load_launch_cfg(cmd)[2]))
    assert train.main(base_args) == 0 and len(launched) == 1
    saved = launched[0]
    assert not (exp_dir / "config.yaml").exists() and saved["trainer"]["logger"] == ["console"]
    assert saved["reward"]["custom_reward_function"] == {
        "path": policy.REWARD_PKG_PATH,
        "name": policy.REWARD_FUNC_NAME,
    }
    assert "reward_model" in saved["reward"] and "transfer_queue" in saved
    assert "full_determinism" in saved["actor_rollout_ref"]["rollout"]
    assert saved["actor_rollout_ref"]["model"]["path"] == str(student)
    assert saved["distillation"]["teacher_models"]["teacher_model"]["model_path"] == str(teacher)

    oc = OmegaConf.create(saved)
    validate_config(oc, use_reference_policy=need_reference_policy(oc), use_critic=need_critic(oc))

    with pytest.raises(SystemExit):
        train.main(["run", "--name", f"bad-{profile}", "--smoke-profile", profile, "--dry-run"])


# ---------------------------------------------------------------------------
# 3. Unified eval.py Contracts
# ---------------------------------------------------------------------------


def test_is_eval_complete_read_only_slot3_seed_content_id_and_suite_all(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hf, data_root = _build_all_suite_fixture(tmp_path)
    monkeypatch.setenv("DATA_ROOT", str(data_root))

    out_all = tmp_path / "eval_all"
    model_id, rows, scores = _populate_complete_eval_dir(out_all, hf=hf, suite="all")
    assert len(rows) == 3  # 2 math5 + 1 ood3
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is True
    assert evaluation.is_eval_complete(out_all, suite="all", expected_model=model_id) is True
    assert evaluation.is_eval_complete(out_all, suite="all") is False
    assert evaluation.is_eval_complete(out_all, suite="all", expected_model="different-model-digest") is False
    assert evaluation.eval_status(out_all)["state"] == "graded"

    orig_weights = (hf / "model.safetensors").read_bytes()
    (hf / "model.safetensors").write_bytes(b"changed-weights-v2")
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False
    (hf / "model.safetensors").write_bytes(orig_weights)
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is True

    out_math = tmp_path / "eval_math"
    _populate_complete_eval_dir(out_math, hf=hf, suite="math5_n32")
    assert evaluation.is_eval_complete(out_math, suite="math5_n32", model=hf) is True
    assert evaluation.is_eval_complete(out_math, suite="all", model=hf) is False

    # 1. Path-derived row ID, 2. bad seed, 3. duplicate row, 4. forged score ID, 5. summary != metrics.
    bad_id = identity([str(hf), ("MATH-500", "m0", 0)])
    _write_jsonl(out_all / "responses.jsonl", [dict(rows[0], id=bad_id), *rows[1:]])
    _write_jsonl(out_all / "scores.jsonl", [dict(scores[0], id=bad_id), *scores[1:]])
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False

    _write_jsonl(out_all / "responses.jsonl", [dict(rows[0], seed=rows[0]["seed"] + 1), *rows[1:]])
    _write_jsonl(out_all / "scores.jsonl", scores)
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False

    _write_jsonl(out_all / "responses.jsonl", [*rows, dict(rows[0])])
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False

    _write_jsonl(out_all / "responses.jsonl", rows)
    _write_jsonl(out_all / "scores.jsonl", [dict(scores[0], id="forged-score-id"), *scores[1:]])
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False

    _write_jsonl(out_all / "scores.jsonl", scores)
    (out_all / "summary.json").write_text(json.dumps({"acc": 0.5}), encoding="utf-8")
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False
    (out_all / "summary.json").write_text(json.dumps({"acc": 1.0}), encoding="utf-8")
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is True

    # 6. Strictly read-only on truncated responses.jsonl (never writes append-repair.json).
    truncated_bytes = ("".join(json.dumps(r) + "\n" for r in rows) + '{"id":').encode("utf-8")
    (out_all / "responses.jsonl").write_bytes(truncated_bytes)
    before_files = sorted(p.name for p in out_all.iterdir())
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False
    assert (out_all / "responses.jsonl").read_bytes() == truncated_bytes
    assert sorted(p.name for p in out_all.iterdir()) == before_files and not (out_all / "append-repair.json").exists()
    assert evaluation.eval_status(out_all)["state"] == "graded" and model_id == checkpoint_identity(hf)


def test_seed_from_donor_verifies_original_identities_and_rejects_corrupted_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hf, data_root = _build_all_suite_fixture(tmp_path)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    questions, datasets, protocols, qhash = evaluation.load_suite_questions("math5_n32")
    model_id = checkpoint_identity(hf)
    inputs = {"model": model_id, "questions": qhash, "canonical": True, "primary_sample0": []}

    donor = tmp_path / "donor"
    donor.mkdir()
    donor_ds = {"MATH-500": DatasetSpec("MATH-500", "math", datasets["MATH-500"].path, "math", 1, "math")}
    (donor / "inputs.json").write_text(json.dumps(input_binding(inputs, donor_ds, protocols)), encoding="utf-8")

    key0 = ("MATH-500", "m0", 0)
    proto = protocols["math"]
    valid_row = {
        "id": evaluation.canonical_row_id(model_id, key0),
        "dataset": "MATH-500",
        "source_id": "m0",
        "sample_index": 0,
        "seed": proto.sample_seed(*key0),
        "protocol_id": proto.protocol_id,
        "response_ids": [5, 6],
        "response_tokens": 2,
    }
    seed_kw = dict(questions=questions, datasets=datasets, protocols=protocols, inputs=inputs)

    _write_jsonl(donor / "responses.jsonl", [dict(valid_row, id=identity([str(hf), key0]))])
    target = tmp_path / "target"
    with pytest.raises(ValueError, match="Row ID mismatch"):
        evaluation.seed_from_donor(donor, target, hf, **seed_kw)
    assert not (target / "responses.jsonl").exists()

    _write_jsonl(donor / "responses.jsonl", [valid_row])
    assert evaluation.seed_from_donor(donor, target, hf, **seed_kw) == 1
    assert evaluation.seed_from_donor(donor, target, hf, **seed_kw) == 0
    saved_rows = [json.loads(line) for line in (target / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(saved_rows) == 1 and saved_rows[0]["id"] == evaluation.canonical_row_id(model_id, key0)


def test_immutable_model_manifest_single_hash_and_drift_detection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hf = make_hf_dir(tmp_path / "hf", with_tokenizer_config=True)
    model_id, inventory = evaluation.compute_immutable_model_manifest(hf)
    assert model_id == checkpoint_identity(hf) and evaluation.is_immutable_model_dir(hf) is False
    assert [e[0] for e in inventory] == ["config.json", "model.safetensors", "tokenizer_config.json"]
    assert all(len(e) == 4 for e in inventory)

    hash_calls: list[Path] = []
    real_cid = evaluation.checkpoint_identity
    monkeypatch.setattr(evaluation, "checkpoint_identity", lambda p: hash_calls.append(Path(p)) or real_cid(p))

    mutable_id, _ = evaluation.resolve_model_identity(hf, immutable_manifest=(model_id, inventory), immutable=True)
    assert mutable_id == model_id and len(hash_calls) == 1

    hash_calls.clear()
    with readonly_model_dir(hf):
        assert evaluation.is_immutable_model_dir(hf) is True
        reused_id, reused_inv = evaluation.resolve_model_identity(
            hf, immutable_manifest=(model_id, inventory), immutable=True
        )
        assert reused_id == model_id and reused_inv == inventory and hash_calls == []
        fresh_id, _ = evaluation.resolve_model_identity(hf, immutable_manifest=(model_id, inventory), immutable=False)
        assert fresh_id == model_id and len(hash_calls) == 1

    tmp_weights = hf / "model.safetensors.new"
    tmp_weights.write_bytes(b"hf-weights")
    os.replace(tmp_weights, hf / "model.safetensors")
    with pytest.raises(ValueError, match="drifted"):
        evaluation.verify_model_manifest(hf, inventory)
    with readonly_model_dir(hf):
        with pytest.raises(ValueError, match="drifted"):
            evaluation.resolve_model_identity(hf, immutable_manifest=(model_id, inventory), immutable=True)

    # run_eval catches in-place same-size same-mtime tampering during evaluate_checkpoint via full content rehash.
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    hf2, data_root = _build_all_suite_fixture(tmp_path / "run_eval_case")
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mid2, inv2 = evaluation.compute_immutable_model_manifest(hf2)

    def mutating_eval_inplace(**kwargs: Any) -> None:
        wpath = hf2 / "model.safetensors"
        st = wpath.stat()
        with wpath.open("r+b") as fh:
            fh.write(b"XF-WEIGHTS")
        os.utime(wpath, ns=(st.st_atime_ns, st.st_mtime_ns))

    monkeypatch.setattr(evaluation, "evaluate_checkpoint", mutating_eval_inplace)
    with pytest.raises(ValueError, match="drifted"):
        evaluation.run_eval(
            model=hf2,
            suite="math5_n32",
            name="drift-test",
            step=1,
            phase="score",
            immutable=True,
            immutable_manifest=(mid2, inv2),
        )


def test_direct_run_eval_and_seed_from_donor_acquire_common_writer_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    hf, data_root = _build_all_suite_fixture(tmp_path / "lock_case")
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    lock_file = evaluation.eval_lock_path(paths.eval_dir("locked-eval", 8, "math5_n32", tmp=False))

    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(
        evaluation, "evaluate_checkpoint", lambda **kw: (entered.set(), release.wait(timeout=10)) and None
    )
    donor = tmp_path / "donor"
    _populate_complete_eval_dir(donor, hf=hf, suite="math5_n32")

    worker = threading.Thread(
        target=lambda: evaluation.run_eval(
            model=hf, suite="math5_n32", name="locked-eval", step=8, phase="score", seed_from=donor
        )
    )
    worker.start()
    assert entered.wait(timeout=10)
    try:
        assert _flock_is_held(lock_file) is True
    finally:
        release.set()
        worker.join(timeout=10)
    assert not worker.is_alive() and _flock_is_held(lock_file) is False


def test_eval_u_prefix_model_name_and_skip_if_done_fast_precheck(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        checkpoints,
        "resolve_checkpoint",
        lambda *a, **kw: pytest.fail("resolve_checkpoint must only run for u<digits> aliases"),
    )
    assert evaluation.resolve_expected_model_identity("unsloth-qwen") is None
    assert evaluation.resolve_model_path(tmp_path / "ultra_model") == (tmp_path / "ultra_model").resolve()

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setattr(
        evaluation,
        "resolve_expected_model_identity",
        lambda *a, **kw: pytest.fail("should not hash weights when eval markers do not exist"),
    )
    called: list[dict[str, Any]] = []
    monkeypatch.setattr(evaluation, "run_eval", lambda **kw: called.append(kw) or tmp_path)
    argv = f"--model {tmp_path / 'm'} --suite math5_n32 --name fast-skip --step 16 --skip-if-done".split()
    assert evaluation.main(argv) == 0 and len(called) == 1
