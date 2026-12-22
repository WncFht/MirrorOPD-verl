# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MirrorOPD research core and runtime platform modules."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from examples.mirroropd import paths as mirroropd_paths
from examples.mirroropd.research.core import artifacts, cache, plotting, statistics
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.runtime import source, worker_pool

# ---------------------------------------------------------------------------
# Pure-stdlib top-level worker helpers (picklable under mp "spawn", zero torch)
# ---------------------------------------------------------------------------


def _worker_echo_env(payload: dict) -> dict:
    return {
        "worker_id": payload["id"],
        "custom": os.environ.get("POOL_TEST_CUSTOM"),
        "shared": os.environ.get("POOL_TEST_SHARED"),
        "unset_var": os.environ.get("POOL_TEST_REMOVE"),
    }


def _worker_fail_or_sleep(payload: dict) -> str:
    if payload["mode"] == "fail":
        raise ValueError("intentional child failure")
    if payload["mode"] == "sleep":
        time.sleep(payload["seconds"])
        return "slept"
    return "ok"


def _build_minimal_repo(repo_dir: Path) -> None:
    (repo_dir / "verl/trainer/ppo/v1").mkdir(parents=True)
    (repo_dir / "verl/__init__.py").write_text("TAG = 'frozen'\n", encoding="utf-8")
    (repo_dir / "verl/trainer/ppo/v1/trainer_base.py").write_text("# marker\n", encoding="utf-8")
    (repo_dir / "examples").mkdir(parents=True)
    (repo_dir / "examples/__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "examples/mirroropd/research").mkdir(parents=True)
    (repo_dir / "examples/mirroropd/__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "examples/mirroropd/research/__init__.py").write_text("", encoding="utf-8")
    # Copy the real paths.py into the test repo so freeze() must include it.
    real_paths = (mirroropd_paths.MIRROROPD_ROOT / "paths.py").read_text(encoding="utf-8")
    (repo_dir / "examples/mirroropd/paths.py").write_text(real_paths, encoding="utf-8")


def _sample_cache_row(seed: int = 1) -> dict:
    return {"source": "student", "id": 7, "seed": seed, "prompt_ids": [1, 2], "response_ids": [3, 4]}


def _make_fake_identity_model(model_path: Path, *, fill: float = 1.0, dtype=None, attn: str = "sdpa"):
    import torch
    import torch.nn as nn

    resolved_dtype = torch.float32 if dtype is None else dtype

    class _FakeIdentityModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(
                _name_or_path=str(model_path),
                model_type="qwen3",
                _attn_implementation=attn,
            )
            self.w = nn.Parameter(torch.full((4, 4), fill, dtype=resolved_dtype))

    return _FakeIdentityModel()


# ---------------------------------------------------------------------------
# 1. runtime/source.py: freeze(paths.py), bind_runtime_source, short_ray_temp, verify_source
# ---------------------------------------------------------------------------


def test_freeze_copies_paths_py_and_resolves_workspace_in_isolated_subprocess(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _build_minimal_repo(repo_dir)

    snapshot = source.freeze(repo_dir, tmp_path / "snapshot")
    assert (snapshot / "examples/mirroropd/paths.py").is_file()
    with pytest.raises(ValueError, match="Unknown source packages"):
        source.freeze(repo_dir, tmp_path / "bad_snapshot", packages=("rewards",))

    # Mutate original paths.py to confirm worker imports the frozen copy.
    (repo_dir / "examples/mirroropd/paths.py").write_text("raise RuntimeError('mutated')\n", encoding="utf-8")

    env = source.environment(snapshot, workspace_dir)
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "from examples.mirroropd import paths; print(paths.REPO_ROOT); print(paths.workspace_root())",
        ],
        cwd=snapshot,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [str(snapshot.resolve()), str(workspace_dir.resolve())]


def test_freeze_excludes_retired_credential_scripts(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _build_minimal_repo(repo_dir)
    (repo_dir / "examples/mirroropd/launchers").mkdir(parents=True)
    retired = (
        "run_math5_n32_eval.py",
        "run_ood3_eval.py",
        "run_remaining_queue_u160.py",
        "run_vanish_vs_tv_u240.py",
    )
    for name in retired:
        (repo_dir / "examples/mirroropd/research" / name).write_text("SECRET_TOKEN = 'leak'\n", encoding="utf-8")
        (repo_dir / "examples/mirroropd/launchers" / name).write_text("SECRET_TOKEN = 'leak'\n", encoding="utf-8")
        (repo_dir / "verl" / name).write_text("SECRET_TOKEN = 'leak'\n", encoding="utf-8")
    (repo_dir / "examples/mirroropd/research/keep_me.py").write_text("OK = True\n", encoding="utf-8")

    snapshot = source.freeze(repo_dir, tmp_path / "snapshot_clean")
    copied_names = {p.name for p in snapshot.rglob("*") if p.is_file()}
    assert "keep_me.py" in copied_names
    for name in retired:
        assert name not in copied_names, f"Retired credential script {name} leaked into frozen snapshot!"


def test_bind_runtime_source_flat_env_and_omegaconf(tmp_path: Path) -> None:
    from omegaconf import OmegaConf

    old_repo = tmp_path / "old_repo"
    new_repo = tmp_path / "new_repo"
    external = tmp_path / "cluster_tools"
    workspace_dir = tmp_path / "workspace"
    external.mkdir()
    workspace_dir.mkdir()
    for repo in (old_repo, new_repo):
        _build_minimal_repo(repo)

    # Flat environment mapping
    flat_env = {"PYTHONPATH": f"{old_repo}:{external}:{old_repo}", "KEEP": "yes"}
    expected = f"{new_repo.resolve()}:{external}"
    assert source.bind_runtime_source(flat_env, new_repo, workspace_root=workspace_dir) == expected
    assert flat_env["PYTHONPATH"] == expected
    assert flat_env["MIRROROPD_WORKSPACE"] == str(workspace_dir.resolve())
    assert flat_env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert flat_env["KEEP"] == "yes"

    # OmegaConf config (matching topk_matched_sweep semantics)
    cfg = OmegaConf.create(
        dict(ray_kwargs=dict(ray_init=dict(runtime_env=dict(env_vars=dict(PYTHONPATH=f"{old_repo}:{external}")))))
    )
    assert source.bind_runtime_source(cfg, new_repo) == expected
    assert source.bind_runtime_source(cfg, new_repo, workspace_root=workspace_dir) == expected
    assert cfg.ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH == expected
    assert cfg.ray_kwargs.ray_init.runtime_env.env_vars.MIRROROPD_WORKSPACE == str(workspace_dir.resolve())

    # Nested dict config
    nested = {"ray_kwargs": {"ray_init": {"runtime_env": {"env_vars": {"PYTHONPATH": str(external)}}}}}
    assert source.bind_runtime_source(nested, new_repo) == expected
    assert nested["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["PYTHONPATH"] == expected

    # Incomplete source directory rejected
    with pytest.raises(ValueError, match="incomplete"):
        source.bind_runtime_source(flat_env, external)


def test_short_ray_temp_stays_under_af_unix_limit(tmp_path: Path) -> None:
    p1 = source.short_ray_temp()
    p2 = source.short_ray_temp()
    assert p1.startswith("/tmp/opd-ray-")
    assert p1 != p2
    assert len(p1.encode("utf-8")) <= 40

    # Long prefix is compacted under /tmp so Ray sockets remain well under 107 bytes
    long_prefix = "very-long-experiment-name-" * 4
    compact = source.short_ray_temp(prefix=long_prefix)
    assert compact.startswith("/tmp/")
    assert len(compact.encode("utf-8")) <= 40

    # Deterministic key mode
    det1 = source.short_ray_temp(prefix="r-", base=tmp_path, key="arm-a")
    det2 = source.short_ray_temp(prefix="r-", base=tmp_path, key="arm-a")
    det3 = source.short_ray_temp(prefix="r-", base=tmp_path, key="arm-b")
    assert det1 == det2
    assert det1 != det3
    assert Path(det1).parent == tmp_path.resolve()

    with pytest.raises(ValueError, match="prefix"):
        source.short_ray_temp(prefix="bad/prefix")


def test_verify_source_accepts_regular_files_and_rejects_symlink_escapes(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _build_minimal_repo(repo_dir)
    snapshot = source.freeze(repo_dir, tmp_path / "snapshot")

    verified = source.verify_source(
        snapshot,
        required_paths=("examples/mirroropd/paths.py", "verl/trainer/ppo/v1/trainer_base.py"),
    )
    assert verified == snapshot.resolve()

    with pytest.raises(FileNotFoundError):
        source.verify_source(snapshot, required_paths=("examples/mirroropd/missing.py",))

    with pytest.raises(ValueError, match="regular file"):
        source.verify_source(snapshot, required_paths=("examples/mirroropd",))

    with pytest.raises(ValueError, match="Invalid required relative path"):
        source.verify_source(snapshot, required_paths=("../escape.py",))

    # Symlink to outside file inside snapshot must be rejected even with empty required_paths
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    escape_link = snapshot / "examples/mirroropd/escape.py"
    escape_link.symlink_to(outside)
    with pytest.raises(ValueError, match="Symlink escape"):
        source.verify_source(snapshot)
    escape_link.unlink()

    # Required file replaced with an internal symlink must still be rejected as non-regular
    paths_file = snapshot / "examples/mirroropd/paths.py"
    paths_file.unlink()
    paths_file.symlink_to(snapshot / "verl/__init__.py")
    with pytest.raises(ValueError, match="symlink"):
        source.verify_source(snapshot, required_paths=("examples/mirroropd/paths.py",))


# ---------------------------------------------------------------------------
# 2. runtime/worker_pool.py
# ---------------------------------------------------------------------------


def test_resolve_visible_gpu_tokens_indices_uuids_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2, 5, 7")
    assert worker_pool.resolve_visible_gpu_tokens() == ["2", "5", "7"]
    assert worker_pool.resolve_visible_gpu_tokens(requested=2) == ["2", "5"]
    with pytest.raises(RuntimeError, match="Requested 4 GPUs"):
        worker_pool.resolve_visible_gpu_tokens(requested=4)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1111-aaaa,GPU-2222-bbbb")
    assert worker_pool.resolve_visible_gpu_tokens(requested=2) == ["GPU-1111-aaaa", "GPU-2222-bbbb"]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,0")
    with pytest.raises(ValueError, match="Duplicate"):
        worker_pool.resolve_visible_gpu_tokens()

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert worker_pool.resolve_visible_gpu_tokens() == []
    with pytest.raises(RuntimeError, match="hides all devices"):
        worker_pool.resolve_visible_gpu_tokens(requested=1)

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert worker_pool.resolve_visible_gpu_tokens() == []
    assert worker_pool.resolve_visible_gpu_tokens(requested=3) == ["0", "1", "2"]


def test_local_cuda_device_maps_physical_tokens_and_uuids_to_visible_ordinal() -> None:
    # Physical token "5" or GPU UUID exposed via CUDA_VISIBLE_DEVICES maps to process-local cuda:0!
    assert worker_pool.local_cuda_device(0, gpu_tokens=["5"], cuda_available=True) == "cuda:0"
    assert worker_pool.local_cuda_device(0, gpu_tokens=["GPU-1111-aaaa", "GPU-2222-bbbb"], cuda_available=True) == (
        "cuda:0"
    )
    assert worker_pool.local_cuda_device(1, gpu_tokens=["GPU-1111-aaaa", "GPU-2222-bbbb"], cuda_available=True) == (
        "cuda:1"
    )
    assert worker_pool.local_cuda_device(0, gpu_tokens=[], cuda_available=True) == "cpu"
    assert worker_pool.local_cuda_device(0, gpu_tokens=["5"], cuda_available=False) == "cpu"
    with pytest.raises(ValueError, match="out of range"):
        worker_pool.local_cuda_device(2, gpu_tokens=["5", "7"], cuda_available=True)


def test_sharding_and_quadratic_lpt_deterministic() -> None:
    assert worker_pool.compute_shard_count(0, 8) == 0
    assert worker_pool.compute_shard_count(3, 8) == 3
    assert worker_pool.compute_shard_count(20, 8) == 8
    assert worker_pool.split_interleaved([], 4) == []
    assert worker_pool.split_interleaved(["a", "b", "c", "d", "e"], 3) == [["a", "d"], ["b", "e"], ["c"]]

    items = [
        ("short", 10),
        ("tie_a", 20),
        ("tie_b", 20),
        ("long", 30),
    ]
    ordered = worker_pool.sort_lpt_quadratic(items, lambda x: x[1], alpha=1.0, beta=0.0)
    assert [x[0] for x in ordered] == ["long", "tie_a", "tie_b", "short"]

    # Quadratic term flips ordering between one long sequence [10] (cost 100) vs two short [6, 6] (cost 72)
    banks = [
        ("two_medium", [6, 6]),
        ("one_long", [10]),
        ("tie_two_medium", [6, 6]),
    ]
    linear_order = worker_pool.sort_lpt_quadratic(banks, lambda x: x[1], alpha=1.0, beta=0.0)
    assert [x[0] for x in linear_order] == ["two_medium", "tie_two_medium", "one_long"]
    quad_order = worker_pool.sort_lpt_quadratic(banks, lambda x: x[1], alpha=0.0, beta=1.0)
    assert [x[0] for x in quad_order] == ["one_long", "two_medium", "tie_two_medium"]


def test_configure_worker_device_and_exclusive_lock_delegation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    orig_threads = torch.get_num_threads()
    orig_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    orig_prec = torch.get_float32_matmul_precision()
    try:
        cfg = worker_pool.configure_worker_device(allow_tf32=False, cpu_threads=2)
        assert cfg == {"allow_tf32": False, "float32_matmul_precision": "highest", "cpu_threads": 2}
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.get_num_threads() == 2

        cfg_tf32 = worker_pool.configure_worker_device(allow_tf32=True)
        assert cfg_tf32["allow_tf32"] is True
        assert cfg_tf32["float32_matmul_precision"] == "high"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
        torch.set_float32_matmul_precision(orig_prec)
        torch.set_num_threads(orig_threads)

    # Verify lazy delegation to Layer 1 launchers.runtime.exclusive_lock
    acquired: list[Path] = []
    stub_runtime = types.ModuleType("examples.mirroropd.launchers.runtime")

    @contextlib.contextmanager
    def _stub_lock(path):
        acquired.append(Path(path))
        yield Path(path)

    stub_runtime.exclusive_lock = _stub_lock
    monkeypatch.setitem(sys.modules, "examples.mirroropd.launchers.runtime", stub_runtime)
    with worker_pool.exclusive_lock(tmp_path) as locked:
        assert locked == tmp_path
    assert acquired == [tmp_path]


def test_run_pool_fail_fast_success_env_restoration_and_child_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POOL_TEST_SHARED", "parent-value")
    monkeypatch.setenv("POOL_TEST_REMOVE", "keep-in-parent")
    monkeypatch.delenv("POOL_TEST_CUSTOM", raising=False)

    # 1. Success path with per-worker env overrides
    results = worker_pool.run_pool_fail_fast(
        _worker_echo_env,
        [{"id": 0}, {"id": 1}],
        env_overrides=[
            {"POOL_TEST_CUSTOM": "w0", "POOL_TEST_SHARED": "child-0", "POOL_TEST_REMOVE": None},
            {"POOL_TEST_CUSTOM": "w1", "POOL_TEST_SHARED": "child-1"},
        ],
        start_method="spawn",
        poll_interval=0.02,
    )
    assert results == [
        {"worker_id": 0, "custom": "w0", "shared": "child-0", "unset_var": None},
        {"worker_id": 1, "custom": "w1", "shared": "child-1", "unset_var": "keep-in-parent"},
    ]
    assert "POOL_TEST_CUSTOM" not in os.environ
    assert os.environ["POOL_TEST_SHARED"] == "parent-value"
    assert os.environ["POOL_TEST_REMOVE"] == "keep-in-parent"

    # 2. Fail-fast child failure terminates sleeping sibling quickly and restores parent env
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="intentional child failure"):
        worker_pool.run_pool_fail_fast(
            _worker_fail_or_sleep,
            [{"mode": "fail"}, {"mode": "sleep", "seconds": 30.0}],
            env_overrides={"POOL_TEST_CUSTOM": "ephemeral", "POOL_TEST_SHARED": "overridden"},
            start_method="spawn",
            poll_interval=0.02,
            term_timeout=2.0,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"Fail-fast took too long ({elapsed:.2f}s); sibling was not terminated promptly"
    assert "POOL_TEST_CUSTOM" not in os.environ
    assert os.environ["POOL_TEST_SHARED"] == "parent-value"

    # 3. Mid-startup failure (unpicklable payload on worker 1 after worker 0 started) reaps worker 0 & restores env
    with pytest.raises((AttributeError, TypeError, pickle.PicklingError)):
        worker_pool.run_pool_fail_fast(
            _worker_fail_or_sleep,
            [{"mode": "sleep", "seconds": 30.0}, {"mode": "bad", "fn": lambda x: x}],
            env_overrides=[{"POOL_TEST_CUSTOM": "w0"}, {"POOL_TEST_CUSTOM": "w1"}],
            start_method="spawn",
            poll_interval=0.02,
            term_timeout=2.0,
        )
    assert "POOL_TEST_CUSTOM" not in os.environ
    assert os.environ["POOL_TEST_SHARED"] == "parent-value"


# ---------------------------------------------------------------------------
# 3. core/artifacts.py & core/io.py
# ---------------------------------------------------------------------------


def test_streaming_hash_writer_reader_and_atomic_write_hashed(tmp_path: Path) -> None:
    import torch

    raw_path = tmp_path / "payload.bin"
    chunks = [b"mirroropd-", b"streaming-" * 1024, b"digest"]
    written_path, digest = artifacts.atomic_write_hashed(raw_path, lambda w: [w.write(c) for c in chunks])
    assert written_path == raw_path
    assert digest == artifacts.file_hash(raw_path)

    # StreamingHashReader verifies matching digest and rejects mismatch
    with artifacts.StreamingHashReader(raw_path, expected_digest=digest) as reader:
        head = reader.read(16)
        buf = bytearray(32)
        n = reader.readinto(buf)
        rest = reader.read()
        assert len(head) == 16 and n == 32 and len(rest) > 0
        assert reader.hexdigest() == digest

    with pytest.raises(ValueError, match="digest mismatch"):
        with artifacts.StreamingHashReader(raw_path, expected_digest="0" * 64) as reader:
            reader.read()

    # Streaming torch.save works without backward seeks and matches file_hash
    tensor_path = tmp_path / "weights.pt"
    sample = {"w": torch.arange(12, dtype=torch.float32)}
    _, pt_digest = artifacts.atomic_write_hashed(tensor_path, lambda w: torch.save(sample, w))
    assert pt_digest == artifacts.file_hash(tensor_path)
    loaded = torch.load(tensor_path, map_location="cpu", weights_only=True)
    assert torch.equal(loaded["w"], sample["w"])

    # Failed atomic_write_hashed preserves pre-existing file and leaves no temp file
    before = raw_path.read_bytes()

    def _boom(writer):
        writer.write(b"partial-corrupt")
        raise RuntimeError("disk interrupted")

    with pytest.raises(RuntimeError, match="disk interrupted"):
        artifacts.atomic_write_hashed(raw_path, _boom)
    assert raw_path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["payload.bin", "weights.pt"]


def test_canonical_json_digest_distinct_from_compact_fingerprint_and_receipt_children(tmp_path: Path) -> None:
    sample = {"b": 1, "a": [2, 3]}
    compact = artifacts.fingerprint(sample)
    canonical = artifacts.canonical_json_digest(sample)
    expected_canonical = hashlib.sha256(
        json.dumps(sample, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()
    assert canonical == expected_canonical
    assert canonical != compact
    with pytest.raises(ValueError):
        artifacts.canonical_json_digest({"x": float("nan")})

    # Receipt with children verification
    art_dir = tmp_path / "stage"
    child_a, sha_a = artifacts.atomic_write_hashed(art_dir / "nested/a.bin", lambda w: w.write(b"alpha"))
    child_b, sha_b = artifacts.atomic_write_hashed(art_dir / "b.bin", lambda w: w.write(b"beta"))
    inputs = {"stage": "4b", "seed": 7}
    artifacts.receipt(art_dir, inputs, children={"nested/a.bin": sha_a, "b.bin": sha_b}, status="ok")

    assert artifacts.complete(art_dir, inputs) is True
    assert artifacts.complete(art_dir, inputs, verify_children=True) is True

    # Corrupt child file -> detected when verify_children=True
    child_a.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="child digest mismatch"):
        artifacts.complete(art_dir, inputs, verify_children=True)

    # Missing child file -> detected
    child_b.unlink()
    child_a.write_bytes(b"alpha")
    with pytest.raises(ValueError, match="Missing artifact child"):
        artifacts.complete(art_dir, inputs, verify_children=True)


def test_io_csv_schema_and_json_nonfinite_preservation(tmp_path: Path) -> None:
    csv_path = tmp_path / "result.csv"
    research_io.write_csv(csv_path, [dict(step=0, risk=2), dict(step=1, gain=1)])
    before = csv_path.read_bytes()
    assert before.startswith(b"step,risk,gain\r\n")
    with pytest.raises(ValueError, match="empty"):
        research_io.write_csv(csv_path, [])
    assert csv_path.read_bytes() == before

    json_dir = tmp_path / "json_atomic"
    json_dir.mkdir()
    json_path = json_dir / "result.json"
    research_io.dump(json_path, {"risk": 1.0})
    with pytest.raises(ValueError):
        research_io.dump(json_path, {"risk": float("nan")})
    assert research_io.read(json_path) == {"risk": 1.0}
    assert list(json_dir.iterdir()) == [json_path]


# ---------------------------------------------------------------------------
# 4. core/statistics.py: signed_ratio_ci, gap_recovery, paired_mean_difference, mean_ci, ratio_ci
# ---------------------------------------------------------------------------


def test_signed_ratio_ci_positive_negative_zero_crossing_and_tail_safety() -> None:
    # (a) Strictly positive denominator
    pos = statistics.signed_ratio_ci(
        [2.0, 2.2, 1.8, 2.1, 1.9, 2.0],
        [1.0, 1.1, 0.9, 1.0, 1.0, 1.0],
        n=500,
        seed=123,
    )
    assert pos["resolved"] is True
    assert pos["zero_separated"] is True
    assert pos["den_sign"] == 1
    assert pos["den_ci_low"] > 0.0
    assert pos["ratio"] == pytest.approx(2.0, rel=1e-6)
    assert pos["ci_low"] <= pos["ratio"] <= pos["ci_high"]

    # (b) Strictly negative denominator -> resolved=True with negative ratio & negative CI
    neg = statistics.signed_ratio_ci(
        [4.0, 3.8, 4.2, 4.1, 3.9, 4.0],
        [-2.0, -2.1, -1.9, -2.0, -2.0, -2.0],
        n=500,
        seed=123,
    )
    assert neg["resolved"] is True
    assert neg["zero_separated"] is True
    assert neg["den_sign"] == -1
    assert neg["den_ci_high"] < 0.0
    assert neg["ratio"] == pytest.approx(-2.0, rel=1e-6)
    assert neg["ci_low"] <= neg["ratio"] <= neg["ci_high"] < 0.0

    # (c) Zero-crossing denominator -> resolved=False, ratio/CI explicitly None
    ambiguous = statistics.signed_ratio_ci(
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [-4.0, -3.0, -2.0, 2.0, 3.0, 4.0],
        n=500,
        seed=123,
    )
    assert ambiguous["zero_separated"] is False
    assert ambiguous["resolved"] is False
    assert ambiguous["ratio"] is None
    assert ambiguous["ci_low"] is None
    assert ambiguous["ci_high"] is None
    assert ambiguous["den_ci_low"] < 0.0 < ambiguous["den_ci_high"]

    # (d) Rare extreme tail hitting exact 0.0 while 95% CI strictly > 0 -> finite without NaN
    tail_zero = statistics.signed_ratio_ci(
        [1.0, 2.0, 2.0, 2.0, 2.0],
        [0.0, 1.0, 1.0, 1.0, 1.0],
        n=2000,
        seed=42,
    )
    assert tail_zero["zero_separated"] is True
    assert tail_zero["resolved"] is True
    assert tail_zero["ratio"] is not None and tail_zero["ci_low"] is not None and tail_zero["ci_high"] is not None
    assert tail_zero["tail_zero_draws"] >= 0


def test_gap_recovery_positive_unclipped_negative_and_mapping() -> None:
    # Unclipped > 1.0 (200% recovery)
    res = statistics.gap_recovery([0.2] * 6, [0.8] * 6, [0.5] * 6, n=200, seed=7)
    assert res["resolved"] is True
    assert res["gap_recovery"] == pytest.approx(2.0)
    assert res["gap_recovery_percent"] == pytest.approx(200.0)
    assert res["ci_low"] == pytest.approx(2.0)
    assert res["ci_high"] == pytest.approx(2.0)
    assert res["interpretation"] == "positive_teacher_gap"

    # Negative teacher gap (teacher below student) via key-aligned mappings
    before = {f"q{i}": 0.6 for i in range(6)}
    after = {f"q{i}": 0.5 for i in range(6)}
    teacher = {f"q{i}": 0.4 for i in range(6)}
    neg = statistics.gap_recovery(before, after, teacher, n=200, seed=7)
    assert neg["resolved"] is True
    assert neg["gap_recovery"] == pytest.approx(0.5)
    assert neg["interpretation"] == "teacher_below_student"

    # Zero-crossing teacher gap -> unresolved CI
    crossing = statistics.gap_recovery(
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        [0.6, 0.6, 0.6, 0.6, 0.6, 0.6],
        [0.2, 0.3, 0.4, 0.6, 0.7, 0.8],
        n=400,
        seed=7,
    )
    assert crossing["zero_separated"] is False
    assert crossing["resolved"] is False
    assert crossing["ci_low"] is None
    assert crossing["ci_high"] is None


def test_paired_mean_difference_cancels_shared_variation_for_constant_shift() -> None:
    result = statistics.paired_mean_difference([1, 100, -50], [3, 102, -48])
    assert result["delta"] == result["ci_low"] == result["ci_high"] == 2
    assert result["increased_prompts"] == 3
    reverse = statistics.paired_mean_difference([3, 102, -48], [1, 100, -50])
    assert reverse["delta"] == reverse["ci_low"] == reverse["ci_high"] == -2


@pytest.mark.parametrize("before,after", [([], []), ([1], [1, 2]), ([float("nan")], [1]), ([[1]], [[2]])])
def test_paired_mean_difference_rejects_invalid_inputs(before, after) -> None:
    with pytest.raises(ValueError):
        statistics.paired_mean_difference(before, after)


def test_mean_ci_and_ratio_ci_bootstrap_validation_and_symmetry() -> None:
    # Constant series, paired ratios, determinism, and paired/denominator validation
    assert statistics.mean_ci([3.0] * 5) == [3.0, 3.0]
    assert statistics.ratio_ci([1.0, 4.0, 9.0], [2.0, 8.0, 18.0]) == [2.0, 2.0]
    assert statistics.mean_ci([1.0, 2.0, 9.0]) == statistics.mean_ci([1.0, 2.0, 9.0])
    with pytest.raises(ValueError, match="paired"):
        statistics.ratio_ci([1.0, 2.0], [2.0])
    with pytest.raises(ValueError, match="denominator"):
        statistics.ratio_ci([0.0], [1.0])

    # Non-finite and insufficient-draw rejections
    with pytest.raises(ValueError, match="finite"):
        statistics.mean_ci([1.0, float("nan"), 2.0], n=50)
    with pytest.raises(ValueError, match="finite"):
        statistics.mean_ci([1.0, float("inf")], n=50)
    with pytest.raises(ValueError, match="finite"):
        statistics.ratio_ci([1.0, 2.0], [1.0, float("nan")], n=50)
    with pytest.raises(ValueError, match="n >= 40"):
        statistics.mean_ci([1.0, 2.0], n=0)

    # Symmetric quantile check: negating data negates and swaps [ci_low, ci_high] identically!
    vals = [1.0, 2.0, 4.0, 7.0, 11.0, 16.0]
    pos = statistics.mean_ci(vals, n=40, seed=19)
    neg = statistics.mean_ci([-v for v in vals], n=40, seed=19)
    assert pos[0] == pytest.approx(-neg[1], abs=1e-12)
    assert pos[1] == pytest.approx(-neg[0], abs=1e-12)


# ---------------------------------------------------------------------------
# 5. core/plotting.py: importlib.util loading without sys.path mutation
# ---------------------------------------------------------------------------


def test_load_style_supports_file_and_package_without_mutating_sys_path(tmp_path: Path) -> None:
    before_path = list(sys.path)

    # Single-file fvstyle.py
    file_dir = tmp_path / "single"
    file_dir.mkdir()
    (file_dir / "fvstyle.py").write_text("KIND = 'file'\nNEUTRALS = {'paper': '#FFFFFF'}\n", encoding="utf-8")
    mod_file = plotting.load_style(file_dir)
    assert mod_file.KIND == "file"
    assert list(sys.path) == before_path

    # Package fvstyle/__init__.py with relative submodule import
    pkg_dir = tmp_path / "pkg_root"
    (pkg_dir / "fvstyle").mkdir(parents=True)
    (pkg_dir / "fvstyle/palette.py").write_text("NEUTRALS = {'paper': '#FAFAFA'}\n", encoding="utf-8")
    (pkg_dir / "fvstyle/__init__.py").write_text(
        "from .palette import NEUTRALS\nKIND = 'package'\n",
        encoding="utf-8",
    )
    mod_pkg = plotting.load_style(pkg_dir)
    assert mod_pkg.KIND == "package"
    assert mod_pkg.NEUTRALS["paper"] == "#FAFAFA"
    assert list(sys.path) == before_path

    # Missing fvstyle raises ValueError
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No fvstyle module"):
        plotting.load_style(empty_dir)
    assert list(sys.path) == before_path


# ---------------------------------------------------------------------------
# 6. core/cache.py: HiddenCache & BankHiddenCache guards, identity & validation
# ---------------------------------------------------------------------------


def test_hidden_cache_seed_separation_identity_and_legacy_rejection(tmp_path: Path) -> None:
    import torch

    # Separates same-prompt rollout seeds
    seed_cache = cache.HiddenCache(tmp_path / "seeds", "teacher", {"checkpoint": "q0", "precision": "bf16"})
    seed_cache.get(_sample_cache_row(1), lambda: torch.ones(2, 3))
    seed_cache.get(_sample_cache_row(2), lambda: torch.zeros(2, 3))
    assert seed_cache.path(_sample_cache_row(1)) != seed_cache.path(_sample_cache_row(2))
    assert seed_cache.load(_sample_cache_row(1)).sum() == 6
    assert seed_cache.load(_sample_cache_row(2)).sum() == 0

    # Rejects same-length changed token prefix
    prefix_cache = cache.HiddenCache(tmp_path / "prefix", "teacher", {"checkpoint": "q0"})
    prefix_cache.get(_sample_cache_row(), lambda: torch.ones(2, 3))
    changed = _sample_cache_row() | {"response_ids": [3, 5]}
    with pytest.raises(ValueError, match="identity mismatch"):
        prefix_cache.get(changed, lambda: pytest.fail("must not silently replace mismatched evidence"))

    # Rejects changed model identity and malformed tensor shape
    with pytest.raises(ValueError, match="identity mismatch"):
        cache.HiddenCache(tmp_path / "prefix", "teacher", {"checkpoint": "q1"}).load(_sample_cache_row())
    payload = torch.load(prefix_cache.path(_sample_cache_row()), weights_only=True)
    payload["hidden"] = torch.ones(1, 3)
    torch.save(payload, prefix_cache.path(_sample_cache_row()))
    with pytest.raises(ValueError, match="shape"):
        prefix_cache.load(_sample_cache_row())

    # Does not trust legacy tensor-only files
    legacy_dir = tmp_path / "legacy"
    (legacy_dir / "teacher").mkdir(parents=True)
    torch.save(torch.zeros(2, 3), legacy_dir / "teacher/student-7.pt")
    legacy_cache = cache.HiddenCache(legacy_dir, "teacher", {"checkpoint": "q0"})
    assert legacy_cache.get(_sample_cache_row(), lambda: torch.ones(2, 3)).sum() == 6


def test_bank_hidden_cache_default_root_and_rejects_analyses_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))

    model_id = {"path": "/models/qwen4b", "model_type": "qwen3", "parameter_dtype": "torch.bfloat16"}
    default_cache = cache.BankHiddenCache(namespace="teacher-4b", model=model_id, pack_cap=4096)
    expected_prefix = (store / "tmp/research-cache/validated-bank-hidden-v1/teacher-4b").resolve()
    assert default_cache.root == expected_prefix

    # Must reject analyses_root itself and any nested directory inside analyses_root
    with pytest.raises(ValueError, match="analyses_root"):
        cache.BankHiddenCache(root=mirroropd_paths.analyses_root(), namespace="teacher", model=model_id)
    with pytest.raises(ValueError, match="analyses_root"):
        cache.BankHiddenCache(
            root=mirroropd_paths.analyses_root() / "study-x/cache",
            namespace="teacher",
            model=model_id,
        )


def test_bank_hidden_cache_atomic_roundtrip_and_corruption_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    model_id = {"path": "/models/qwen4b", "model_type": "qwen3", "parameter_dtype": "torch.bfloat16"}
    bank_cache = cache.BankHiddenCache(
        root=tmp_path / "cache",
        namespace="teacher",
        model=model_id,
        hidden_protocol="packed-fa2-bf16-v1",
        pack_cap=8192,
    )

    q_ids = ["q0", "q1"]
    lengths = [3, 5]
    packed = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)

    calls = 0

    def _compute():
        nonlocal calls
        calls += 1
        return packed

    got1 = bank_cache.get("bank_init", "sha_aaa", q_ids, lengths, _compute)
    got2 = bank_cache.get("bank_init", "sha_aaa", q_ids, lengths, lambda: pytest.fail("must hit cache"))
    assert calls == 1
    assert torch.equal(got1, packed)
    assert torch.equal(got2, packed)

    # Different bank_sha256 or pack_cap yields a distinct cache key
    assert bank_cache.cache_key("bank_init", "sha_aaa", q_ids, lengths) != bank_cache.cache_key(
        "bank_init", "sha_bbb", q_ids, lengths
    )
    assert bank_cache.cache_key("bank_init", "sha_aaa", q_ids, lengths, pack_cap=4096) != bank_cache.cache_key(
        "bank_init", "sha_aaa", q_ids, lengths, pack_cap=8192
    )

    # Per-row list of 2D tensors also round-trips cleanly
    per_row = [torch.ones(3, 4), torch.full((5, 4), 2.0)]
    bank_cache.put("bank_list", "sha_ccc", q_ids, lengths, per_row)
    loaded_list = bank_cache.load("bank_list", "sha_ccc", q_ids, lengths)
    assert isinstance(loaded_list, list) and len(loaded_list) == 2
    assert torch.equal(loaded_list[0], per_row[0]) and torch.equal(loaded_list[1], per_row[1])

    # Rejects NaN on put without writing any file
    bad_tensor = packed.clone()
    bad_tensor[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        bank_cache.put("bank_nan", "sha_nan", q_ids, lengths, bad_tensor)
    assert not bank_cache.path("bank_nan", "sha_nan", q_ids, lengths).exists()

    # Rejects wrong shape on put
    with pytest.raises(ValueError, match="Invalid bank hidden shape"):
        bank_cache.put("bank_shape", "sha_shape", q_ids, lengths, torch.ones(7, 4))

    # Rejects tampered identity on load
    target = bank_cache.path("bank_init", "sha_aaa", q_ids, lengths)
    payload = torch.load(target, map_location="cpu", weights_only=True)
    payload["identity"]["bank_sha256"] = "tampered"
    torch.save(payload, target)
    with pytest.raises(ValueError, match="identity mismatch"):
        bank_cache.load("bank_init", "sha_aaa", q_ids, lengths)

    # Rejects tampered NaN tensor on load
    payload["identity"]["bank_sha256"] = "sha_aaa"
    payload["hidden"][0, 0] = float("inf")
    torch.save(payload, target)
    with pytest.raises(ValueError, match="non-finite"):
        bank_cache.load("bank_init", "sha_aaa", q_ids, lengths)


def test_model_identity_weight_digest_invalidates_hidden_and_bank_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from safetensors.torch import save_file

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))

    # 1. Disk HF checkpoint modified in-place at the SAME path -> weight_digest changes & invalidates caches!
    ckpt_dir = tmp_path / "teacher_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    save_file({"w": torch.full((4, 4), 1.0, dtype=torch.float32)}, str(ckpt_dir / "model.safetensors"))

    m1 = _make_fake_identity_model(ckpt_dir, fill=1.0)
    id1 = cache.model_identity(m1)
    assert isinstance(id1.get("weight_digest"), str) and len(id1["weight_digest"]) == 64

    row = {"source": "s", "id": "q0", "prompt_ids": [1, 2], "response_ids": [3, 4, 5]}
    hc1 = cache.HiddenCache(tmp_path / "hc", "teacher", id1)
    hc1.get(row, lambda: torch.ones(3, 4))

    bc1 = cache.BankHiddenCache(root=tmp_path / "bc", namespace="teacher", model=id1)
    bc1.put("bank0", "sha0", ["q0"], [3], torch.ones(3, 4))
    key1 = bc1.cache_key("bank0", "sha0", ["q0"], [3])

    # Modify weights at the SAME disk path
    save_file({"w": torch.full((4, 4), 2.5, dtype=torch.float32)}, str(ckpt_dir / "model.safetensors"))
    m2 = _make_fake_identity_model(ckpt_dir, fill=2.5)
    id2 = cache.model_identity(m2)
    assert id2["path"] == id1["path"]
    assert id2["weight_digest"] != id1["weight_digest"]

    # HiddenCache MUST reject stale entry under the new model identity
    hc2 = cache.HiddenCache(tmp_path / "hc", "teacher", id2)
    with pytest.raises(ValueError, match="identity mismatch"):
        hc2.load(row)

    # BankHiddenCache MUST produce a distinct cache key and miss stale disk entry
    bc2 = cache.BankHiddenCache(root=tmp_path / "bc", namespace="teacher", model=id2)
    assert bc2.cache_key("bank0", "sha0", ["q0"], [3]) != key1
    recomputed = bc2.get("bank0", "sha0", ["q0"], [3], lambda: torch.full((3, 4), 9.0))
    assert torch.equal(recomputed, torch.full((3, 4), 9.0))

    # 2. Synthetic in-memory model without disk weights also binds live tensor digest
    synth_a = _make_fake_identity_model(tmp_path / "nonexistent_synth", fill=1.0)
    synth_b = _make_fake_identity_model(tmp_path / "nonexistent_synth", fill=3.0)
    assert cache.model_identity(synth_a)["weight_digest"] != cache.model_identity(synth_b)["weight_digest"]


def test_model_identity_dirty_mutation_protocol_and_disk_only_helper(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from examples.mirroropd.research.backends import params

    ckpt_dir = tmp_path / "m_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    save_file({"w": torch.full((4, 4), 1.0, dtype=torch.bfloat16)}, str(ckpt_dir / "model.safetensors"))

    # 1. Pure CPU/disk helper matches loaded model_identity identically without loading onto CUDA!
    m_bf16 = _make_fake_identity_model(ckpt_dir, dtype=torch.bfloat16, attn="sdpa")
    id_loaded = cache.model_identity(m_bf16)
    id_disk = cache.model_identity_from_path(ckpt_dir, parameter_dtype="torch.bfloat16", attention="sdpa")
    assert id_disk == id_loaded
    assert id_loaded["hidden_protocol"] == "native-bf16-sdpa-backbone-v1"

    # 2. Dynamic hidden_protocol distinguishes FP32 and packed attention from BF16
    m_fp32 = _make_fake_identity_model(ckpt_dir, dtype=torch.float32, attn="mirror_efficient_fp32")
    id_fp32 = cache.model_identity(m_fp32)
    assert id_fp32["hidden_protocol"] != "native-bf16-backbone-v1"
    assert "fp32" in id_fp32["hidden_protocol"]
    assert id_fp32 == cache.model_identity_from_path(
        ckpt_dir, parameter_dtype="torch.float32", attention="mirror_efficient_fp32"
    )

    # 3. In-place mutation via apply_linear_weights_inplace MUST invalidate disk digest!
    base = params.snapshot_weights_cpu(m_fp32)
    delta = {"w": torch.full((4, 4), 2.0, dtype=torch.float32)}
    params.apply_linear_weights_inplace(m_fp32, base, delta, scale=0.5)
    assert getattr(m_fp32, "_mirroropd_weight_dirty", False) is True
    id_dirty = cache.model_identity(m_fp32)
    assert id_dirty["weight_digest"] != id_fp32["weight_digest"]

    # Explicit _mirroropd_weight_digest override is respected when dirty
    m_fp32._mirroropd_weight_digest = "a" * 64
    assert cache.model_identity(m_fp32)["weight_digest"] == "a" * 64

    # Tilde-prefixed paths expand consistently between model_identity and model_identity_from_path
    fake_home = tmp_path / "home"
    tilde_ckpt = fake_home / "ckpt"
    tilde_ckpt.mkdir(parents=True)
    (tilde_ckpt / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    save_file({"w": torch.ones(4, 4, dtype=torch.bfloat16)}, str(tilde_ckpt / "model.safetensors"))
    orig_home = os.environ.get("HOME")
    os.environ["HOME"] = str(fake_home)
    try:
        m_tilde = _make_fake_identity_model(Path("~/ckpt"), dtype=torch.bfloat16, attn="sdpa")
        assert cache.model_identity(m_tilde) == cache.model_identity_from_path(
            "~/ckpt", parameter_dtype="torch.bfloat16", attention="sdpa"
        )
    finally:
        if orig_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = orig_home
