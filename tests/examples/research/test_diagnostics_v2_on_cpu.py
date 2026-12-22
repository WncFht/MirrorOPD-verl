# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit and end-to-end tests for the 5 consolidated diagnostics v2 modules."""

from __future__ import annotations

import ast
import gzip
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from examples.mirroropd import paths
from examples.mirroropd.research.studies.diagnostics import (
    inventory,
    logs,
    pipeline_analysis,
    policy,
    tables,
)

DIAGNOSTICS_MODULES = (
    "pipeline_analysis",
    "policy",
    "tables",
    "inventory",
    "logs",
)

DIAGNOSTICS_DIR = paths.MIRROROPD_ROOT / "research/studies/diagnostics"

LEGACY_PREFIXES = (
    "examples.mirroropd.research.studies.diagnostics.pipeline",
    "examples.mirroropd.research.studies.diagnostics.production",
    "examples.mirroropd.research.studies.diagnostics.precision",
    "examples.mirroropd.research.studies.diagnostics.production_precision",
    "examples.mirroropd.research.studies.diagnostics.termination",
    "examples.mirroropd.research.studies.diagnostics.execution_consistency",
    "examples.mirroropd.research.core.logs",
    "examples.mirroropd.research.core.inventory",
    "examples.mirroropd.research.core.paths",
)


# ---------------------------------------------------------------------------
# 1. Pure stdlib import & --help under python3 -S
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module_name", DIAGNOSTICS_MODULES)
def test_stdlib_import_and_cli_help_under_python_s(module_name: str) -> None:
    fqn = f"examples.mirroropd.research.studies.diagnostics.{module_name}"
    import_check = (
        "import importlib, sys; "
        f"importlib.import_module({fqn!r}); "
        "heavy = {'torch', 'numpy', 'matplotlib', 'pandas', 'wandb', 'swanlab'} & set(sys.modules); "
        "assert not heavy, f'heavy imports at top level: {sorted(heavy)}'; "
        "print('IMPORT_OK')"
    )
    proc_import = subprocess.run(
        ["python3", "-S", "-c", import_check],
        cwd=str(paths.REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_import.returncode == 0, proc_import.stderr
    assert proc_import.stdout.strip() == "IMPORT_OK"

    proc_help = subprocess.run(
        ["python3", "-S", "-m", fqn, "--help"],
        cwd=str(paths.REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_help.returncode == 0, proc_help.stderr
    assert "usage:" in proc_help.stdout.lower()


# ---------------------------------------------------------------------------
# 2. Static hygiene checks across all 5 modules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module_name", DIAGNOSTICS_MODULES)
def test_static_hygiene_contracts(module_name: str) -> None:
    source = (DIAGNOSTICS_DIR / f"{module_name}.py").read_text(encoding="utf-8")
    assert "Copyright 2026 MirrorOPD-verl contributors" in source
    assert "SPDX-License-Identifier: Apache-2.0" in source
    assert ".parents[" not in source
    assert "sys.path" not in source
    for forbidden_root in ("/mnt/", "/root/", "/home/"):
        assert forbidden_root not in source, f"{module_name}.py contains forbidden path {forbidden_root!r}"
    tree = ast.parse(source)
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    for mod in imported_modules:
        for legacy_prefix in LEGACY_PREFIXES:
            assert mod != legacy_prefix and not mod.startswith(legacy_prefix + "."), (
                f"{module_name}.py imports legacy module {mod!r}"
            )


@pytest.mark.parametrize(
    "test_name",
    (
        "test_decode_trace_on_cpu.py",
        "test_run_export_cli_on_cpu.py",
        "test_pipeline_run_analysis_on_cpu.py",
        "test_experiment_catalog_on_cpu.py",
        "test_policy_run_analysis_on_cpu.py",
        "test_policy_comparison_on_cpu.py",
        "test_unified_experiment_labels_on_cpu.py",
    ),
)
def test_migrated_utils_tests_have_zero_legacy_imports(test_name: str) -> None:
    source = (paths.REPO_ROOT / "tests/utils" / test_name).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        else:
            continue
        for mod in names:
            for legacy_prefix in LEGACY_PREFIXES:
                assert mod != legacy_prefix and not mod.startswith(legacy_prefix + "."), (
                    f"{test_name} still imports legacy module {mod!r}"
                )


# ---------------------------------------------------------------------------
# 3. End-to-end policy.py producer -> consumer chain (analyze -> compare -> plot)
# ---------------------------------------------------------------------------


def _write_stub_fvstyle(style_dir: Path) -> Path:
    style_dir.mkdir(parents=True, exist_ok=True)
    (style_dir / "fvstyle.py").write_text(
        """
NEUTRALS = {"paper": "#FFFFFF", "baseline": "#4B5563", "vmist": "#E5E7EB", "vink": "#111827"}


def apply_rc(mode="paper"):
    pass


def series_colors(mode="paper", n=4):
    base = ["#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#FF7F0E"]
    return [base[i % len(base)] for i in range(n)]


def audit(fig, print_slot=None):
    return []


def format_audit_lines(problems):
    return []


def problem_severity(problem):
    return "info"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return style_dir


def _build_policy_run_export(
    run_dir: Path,
    *,
    run_id: str,
    loss_mode: str,
    score_offset: float = 0.0,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "trainer": {
            "experiment_name": f"math-opd-E13-{run_id}",
            "total_training_steps": 3,
            "n_gpus_per_node": 2,
            "test_freq": 3,
            "save_freq": 3,
        },
        "data": {"train_batch_size": 64, "seed": 42},
        "actor_rollout_ref": {
            "actor": {
                "ppo_epochs": 1,
                "optim": {"lr": 1e-5, "clip_grad": 1.0},
            }
        },
        "distillation": {
            "distillation_loss": {
                "loss_mode": loss_mode,
                "policy_loss_mode": "vanilla",
                "full_vocab": {"backend": "triton"},
            }
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "source.json").write_text(
        json.dumps(
            {
                "kind": "wandb-offline",
                "run": f"team/MirrorOPD-verl/{run_id}",
                "decoder_status": "finished",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "hardware.json").write_text(json.dumps({"gpu": "H800", "gpu_count": 2}), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({"eval/math500/acc/mean": 0.5 + score_offset}), encoding="utf-8")
    (run_dir / "package-versions.txt").write_text("torch==2.13.0\n", encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for step in (1, 2, 3):
        ts = 1000.0 + step * 100.0
        update_row: dict[str, Any] = {
            "_timestamp": ts - 20.0,
            "step/outer": step,
            "step/update": step,
            "step/optimizer": step,
            "optim/actor/update_applied": 1,
            "optim/actor/update_skipped": 0,
            "optim/actor/loss": 1.0 / step,
            "optim/actor/grad_norm_preclip": 0.8 + 0.1 * step,
            "policy/entropy/pre_update": 0.6 - 0.05 * step,
            "advantage/distillation/std": 0.4,
            "advantage/distillation/abs_mean": 0.3,
            "advantage/distillation/zero_fraction": 0.05,
            "distill/advantage/sign_flip_fraction": 0.02,
            "distill/student_teacher/sampled_log_gap_p01": -1.5,
            "distill/student_teacher/sampled_log_gap_p50": -0.2,
            "distill/student_teacher/sampled_log_gap_p99": 0.4,
            "rollout/data_reuse/update_index": 1,
            "distill/full_kl": 0.5 / step,
            "perf/actor/allocated_peak_gib": 24.0,
            "perf/actor/reserved_peak_gib": 28.0,
            "perf/actor/mfu": 0.32,
        }
        outer_row: dict[str, Any] = {
            "_timestamp": ts,
            "step/outer": step,
            "step/update": step,
            "step/optimizer": step,
            "policy/anchor_behavior/k3": 0.01 * step,
            "policy/anchor_behavior/ess_fraction": 0.99 if step != 2 else 0.95,
            "policy/anchor_behavior/log_ratio_abs_mean": 0.02,
            "policy/anchor_behavior/sequence_log_ratio_min": -0.5,
            "policy/anchor_behavior/sequence_log_ratio_mean": 0.0,
            "policy/anchor_behavior/sequence_log_ratio_max": 0.5,
            "rollout/response_count": 64,
            "rollout/response_tokens": 6400,
            "rollout/score/mean": 0.4 + 0.05 * step + score_offset,
            "rollout/response_length/mean": 100.0 + 10.0 * step,
            "rollout/finish_reason/length_count": 4,
            "rollout/finish_reason/stop_count": 60,
            "rollout/finish_reason/unknown_count": 0,
            "rollout/finish_reason/aborted_count": 0,
            "rollout/finish_reason/completed_count": 0,
            "perf/timing/outer_step_seconds": 30.0,
            "perf/timing/rollout_pipeline_seconds": 10.0,
            "perf/timing/teacher_transfer_seconds": 2.0,
            "perf/timing/teacher_forward_seconds": 4.0,
            "perf/timing/old_log_prob_seconds": 3.0,
            "perf/timing/update_actor_seconds": 6.0,
            "perf/timing/update_weights_seconds": 2.0,
            "perf/timing/adv_seconds": 1.0,
            "perf/timing/rollout_batch_seconds": 9.0,
        }
        if step == 3:
            outer_row.update(
                {
                    "perf/timing/validation_seconds": 40.0,
                    "perf/timing/validation_rollout_seconds": 35.0,
                    "perf/timing/save_checkpoint_seconds": 5.0,
                    "eval/math500/acc/mean": 0.55 + score_offset,
                    "eval/math500/acc/mean_ci_low": 0.50 + score_offset,
                    "eval/math500/acc/mean_ci_high": 0.60 + score_offset,
                    "eval/math500/acc/pass@16": 0.80 + score_offset,
                    "eval/math500/acc/majority@16": 0.65 + score_offset,
                    "eval/math500/response_count": 800,
                    "eval/math500/prompt_count": 50,
                    "eval/math500/failed_count": 0,
                    "eval/math500/acc/prediction_missing_count": 4,
                    "eval/math500/generation/response_length/mean": 512.0,
                    "eval/math500/generation/finish_reason/length_count": 8,
                }
            )
        rows.extend([update_row, outer_row])

    logs.write_rows(run_dir / "history.jsonl", rows)

    update_only_prefixes = (
        "optim/",
        "policy/entropy/",
        "advantage/",
        "distill/",
        "rollout/data_reuse/",
        "perf/actor/",
    )
    metric_defs = []
    for name in logs.metric_names(rows):
        if name.startswith("eval/"):
            axis = "step/optimizer"
        elif name.startswith(update_only_prefixes):
            axis = "step/update"
        else:
            axis = "step/outer"
        metric_defs.append({"name": name, "step_metric": axis})
    logs.write_rows(run_dir / "metric-definitions.jsonl", metric_defs)

    system_rows = [
        {
            "_timestamp": 1000.0 + offset,
            **{f"system.gpu.{i}.gpu": 70.0 + i for i in range(8)},
            **{f"system.gpu.{i}.memory": 50.0 for i in range(8)},
            **{f"system.gpu.{i}.memoryAllocatedBytes": 20 * 2**30 for i in range(8)},
            **{f"system.gpu.{i}.powerWatts": 300.0 for i in range(8)},
            **{f"system.gpu.{i}.temp": 60.0 for i in range(8)},
        }
        for offset in (85.0, 185.0, 285.0)
    ]
    logs.write_rows(run_dir / "system.jsonl.gz", system_rows)
    return run_dir


def test_policy_end_to_end_producer_to_consumer_chain(tmp_path: Path) -> None:
    exports_root = tmp_path / "exports"
    _build_policy_run_export(exports_root / "run_a", run_id="run_a", loss_mode="full_reverse_kl", score_offset=0.0)
    _build_policy_run_export(exports_root / "run_b", run_id="run_b", loss_mode="k1", score_offset=0.08)
    style_dir = _write_stub_fvstyle(tmp_path / "style")
    before_sys_path = list(sys.path)

    # 1. Single-run analyze -> plot (CLI path)
    single_dir = tmp_path / "single"
    single_figs = tmp_path / "single_figs"
    policy.main(["analyze", "--data", str(single_dir), "--snapshot-from", str(exports_root / "run_a")])
    assert (single_dir / "history.jsonl.gz").is_file()
    assert (single_dir / "series.json.gz").is_file()
    assert (single_dir / "analysis.json").is_file()
    assert (single_dir / "metric-catalog.csv").is_file()

    single_manifest = policy.plot_run(single_dir, single_figs, style_dir=style_dir)
    for expected_fig in ("training", "signal", "behavior", "evaluation", "timing", "evaluation_cost", "resources"):
        assert expected_fig in single_manifest["rendered"]
        assert (single_figs / f"{expected_fig}.png").stat().st_size > 0
        assert (single_figs / f"{expected_fig}.pdf").stat().st_size > 0
        assert (single_figs / f"{expected_fig}.audit.txt").is_file()

    # 2. Multi-run compare -> plot (CLI auto-detect path)
    comp_dir = tmp_path / "compare"
    comp_figs = tmp_path / "comp_figs"
    policy.main(
        [
            "compare",
            "--data",
            str(comp_dir),
            "--runs",
            "A=run_a",
            "B=run_b",
            "--snapshot-from",
            str(exports_root),
        ]
    )
    assert (comp_dir / "analysis.json").is_file()
    assert (comp_dir / "comparison.json.gz").is_file()
    assert (comp_dir / "config-differences.json").is_file()
    assert (comp_dir / "metric-coverage.csv").is_file()
    diffs = json.loads((comp_dir / "config-differences.json").read_text(encoding="utf-8"))
    assert "distillation.distillation_loss.loss_mode" in diffs

    policy.main(["plot", "--data", str(comp_dir), "--out", str(comp_figs), "--style-dir", str(style_dir)])
    for expected_fig in ("evaluation-outer", "evaluation-optimizer", "evaluation-accounted_hours", "cost", "training"):
        assert (comp_figs / f"{expected_fig}.png").stat().st_size > 0
        assert (comp_figs / f"{expected_fig}.pdf").stat().st_size > 0
        assert (comp_figs / f"{expected_fig}.audit.txt").is_file()

    # Plotting style loading must never mutate sys.path.
    assert list(sys.path) == before_sys_path


# ---------------------------------------------------------------------------
# 4. logs.py: axis validation, duplicate conflicts, timing, and log readers
# ---------------------------------------------------------------------------


def test_logs_axis_validation_conflicts_and_timing(tmp_path: Path) -> None:
    # Axis change within definitions fails
    with pytest.raises(ValueError, match="Axis changed"):
        logs.recorded_axes(
            [{"step/outer": 1, "loss": 1.0}],
            [{"name": "loss", "step_metric": "step/outer"}, {"name": "loss", "step_metric": "step/update"}],
        )

    # Non-finite observation rejected
    with pytest.raises(ValueError, match="Nonfinite"):
        logs.normalize([{"step/update": 1, "loss": float("nan")}], {"loss": "step/update"})

    # Missing mapping rejected
    with pytest.raises(ValueError, match="Missing axis mapping"):
        logs.normalize([{"step/update": 1, "loss": 0.5}], {})

    # Conflicting duplicate at same axis coordinate rejected, identical duplicate accepted
    dedup = logs.normalize(
        [{"step/update": 1, "loss": 0.5}, {"step/update": 1, "loss": 0.5}],
        {"loss": "step/update"},
    )
    assert dedup["loss"]["points"] == [(1, 0.5)]
    with pytest.raises(ValueError, match="Conflicting"):
        logs.normalize(
            [{"step/update": 1, "loss": 0.5}, {"step/update": 1, "loss": 0.6}],
            {"loss": "step/update"},
        )

    # Incomplete regular-step timer rejected
    incomplete_series = {
        "perf/timing/outer_step_seconds": {"axis": "step/outer", "points": [(1, 10.0), (2, 8.0)]},
        "perf/timing/validation_seconds": {"axis": "step/outer", "points": []},
        "perf/timing/rollout_pipeline_seconds": {"axis": "step/outer", "points": [(1, 4.0)]},
    }
    with pytest.raises(ValueError, match="Incomplete regular-step timer"):
        logs.timing(incomplete_series)

    # SwanLab metrics reader: tolerates truncated final line, rejects conflicts & non-final corruption
    swanlab_path = tmp_path / "metrics.jsonl"
    swanlab_path.write_text(
        '{"step": 1, "data": {"loss": 1.0, "step/outer": 1}}\n'
        '{"step": 1, "data": {"grad_norm": 0.5}}\n'
        '{"step": 2, "data": {"loss": 0.8}}\n'
        '{"step": 3, "data": {"loss": 0.7',
        encoding="utf-8",
    )
    parsed = logs.read_swanlab_metrics(swanlab_path)
    assert parsed == [
        {"_transport_step": 1, "loss": 1.0, "step/outer": 1, "grad_norm": 0.5},
        {"_transport_step": 2, "loss": 0.8},
    ]

    conflict_path = tmp_path / "conflict.jsonl"
    conflict_path.write_text(
        '{"step": 1, "data": {"loss": 1.0}}\n{"step": 1, "data": {"loss": 2.0}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting"):
        logs.read_swanlab_metrics(conflict_path)

    # Console log parser with numpy scalar wrapper
    console_log = tmp_path / "train.log"
    console_log.write_text(
        "step:1 - timing_s/step:np.float64(12.5) - perf/total_num_tokens:np.int64(640)\n",
        encoding="utf-8",
    )
    console_rows = logs.parse_console_log(console_log)
    assert console_rows == [{"training/global_step": 1, "timing_s/step": 12.5, "perf/total_num_tokens": 640.0}]

    # Eval directory reader
    eval_dir = tmp_path / "eval_out"
    eval_dir.mkdir()
    (eval_dir / "summary.json").write_text(json.dumps({"acc": 0.75}), encoding="utf-8")
    logs.write_rows(eval_dir / "scores.jsonl", [{"id": 1, "score": 1.0}])
    eval_bundle = logs.read_eval_records(eval_dir)
    assert eval_bundle["summary"] == {"acc": 0.75}
    assert eval_bundle["scores"] == [{"id": 1, "score": 1.0}]


# ---------------------------------------------------------------------------
# 5. tables.py: local wandb-logs reading & explicit write-boundary checks
# ---------------------------------------------------------------------------


def _build_local_logs_fixture(logs_root: Path) -> Path:
    raw = logs_root / "MirrorOPD-verl/wandb/offline-run-abc12345/run-abc12345.wandb"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"wandb-fixture-bytes")
    stat = raw.stat()

    decoded = logs_root / "derived/MirrorOPD-verl/offline-run-abc12345"
    decoded.mkdir(parents=True)
    meta = {
        "run": {
            "run_id": "abc12345",
            "display_name": "math-opd-E50-fixture-20261222",
            "project": "MirrorOPD-verl",
        },
        "status": "finished",
        "exit_code": 0,
        "history_rows": 2,
        "cache_key": {"source": str(raw), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns},
    }
    config = {
        "actor_rollout_ref": {
            "model": {"path": "model/Qwen3-4B"},
            "actor": {
                "ppo_epochs": 1,
                "optim": {"lr": 1e-5},
                "fsdp_config": {"forward_precision": "fp32"},
            },
            "rollout": {
                "val_kwargs": {"n": 16, "max_tokens": 4096, "temperature": 0.6, "top_p": 0.95},
            },
        },
        "distillation": {
            "teacher_models": {"teacher_model": {"model_path": "model/Qwen3-8B"}},
            "distillation_loss": {
                "loss_mode": "full_reverse_kl",
                "full_vocab": {"termination_token_ids": [151645]},
            },
        },
        "data": {"max_response_length": 4096},
    }
    history = [
        {"step/outer": 10, "step/optimizer": 10, "perf/timing/outer_step_seconds": 12.0},
        {
            "step/outer": 10,
            "step/optimizer": 10,
            "eval/math500/acc/mean": 0.72,
            "eval/math500/acc/mean_ci_low": 0.68,
            "eval/math500/acc/mean_ci_high": 0.76,
            "eval/math500/acc/pass@16": 0.91,
            "eval/math500/acc/majority@16": 0.79,
        },
    ]
    (decoded / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    (decoded / "config.json").write_text(json.dumps(config), encoding="utf-8")
    logs.write_rows(decoded / "history.jsonl", history)
    return logs_root


def test_tables_local_read_and_explicit_write_boundary(tmp_path: Path) -> None:
    logs_root = _build_local_logs_fixture(tmp_path / "wandb-logs")
    allowed_root = tmp_path / "allowed_docs"
    allowed_root.mkdir()
    target_docs = allowed_root / "experiments"

    # Dry-run validates and renders without writing any files.
    dry = tables.refresh_tables(
        logs_root,
        docs_dir=target_docs,
        allowed_docs_root=allowed_root,
        skip_decode=True,
        dry_run=True,
    )
    assert dry["runs_count"] == 1
    assert dry["evaluations_count"] == 1
    assert dry["written_files"] == []
    assert not target_docs.exists()

    # Valid bounded write succeeds atomically.
    written = tables.refresh_tables(
        logs_root,
        docs_dir=target_docs,
        allowed_docs_root=allowed_root,
        skip_decode=True,
    )
    assert (target_docs / "运行记录.md").is_file()
    assert (target_docs / "验证结果汇总.md").is_file()
    assert (logs_root / "derived/MirrorOPD-verl/inventory/inventory.json").is_file()
    runs_md = (target_docs / "运行记录.md").read_text(encoding="utf-8")
    evals_md = (target_docs / "验证结果汇总.md").read_text(encoding="utf-8")
    assert "E50 · `abc12345`" in runs_md
    assert "Full-KL" in runs_md
    assert "72.00 [68.00, 76.00]" in evals_md
    assert written["runs_count"] == 1

    # Escaping allowed_docs_root (direct or via .. or via symlink) MUST fail with zero writes!
    outside = tmp_path / "outside"
    with pytest.raises(ValueError, match="escapes allowed output root"):
        tables.refresh_tables(
            logs_root,
            docs_dir=outside,
            allowed_docs_root=allowed_root,
            skip_decode=True,
        )
    assert not outside.exists()

    traversal = allowed_root / "../escaped_dir"
    with pytest.raises(ValueError, match="escapes allowed output root"):
        tables.refresh_tables(
            logs_root,
            docs_dir=traversal,
            allowed_docs_root=allowed_root,
            skip_decode=True,
        )
    assert not (tmp_path / "escaped_dir").exists()

    symlink_escape = allowed_root / "linked_out"
    outside_target = tmp_path / "real_outside"
    outside_target.mkdir()
    symlink_escape.symlink_to(outside_target)
    with pytest.raises(ValueError, match="escapes allowed output root|symlink"):
        tables.refresh_tables(
            logs_root,
            docs_dir=symlink_escape,
            allowed_docs_root=allowed_root,
            skip_decode=True,
        )
    assert not (outside_target / "运行记录.md").exists()


# ---------------------------------------------------------------------------
# 6. pipeline_analysis.py & inventory.py CLI discovery smoke checks
# ---------------------------------------------------------------------------


def test_pipeline_analysis_and_inventory_cli_workflows(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace_file = tmp_path / "trace.json.gz"
    with gzip.open(trace_file, "wt", encoding="utf-8") as stream:
        json.dump(
            {
                "traceEvents": [
                    {"ph": "X", "cat": "kernel", "name": "k1", "ts": 0, "dur": 100, "args": {"device": 0}},
                    {"ph": "X", "cat": "kernel", "name": "k2", "ts": 50, "dur": 100, "args": {"device": 0}},
                ]
            },
            stream,
        )
    out_trace = tmp_path / "trace_summary.json"
    pipeline_analysis.main(["decode-trace", str(trace_file), "--out", str(out_trace)])
    summary = json.loads(out_trace.read_text(encoding="utf-8"))
    assert summary["devices"]["0"]["device_activity_union_ms"] == pytest.approx(0.15)
    capsys.readouterr()

    logs_root = _build_local_logs_fixture(tmp_path / "discover_logs")
    discovered = inventory.discover_local_runs(logs_root)
    assert len(discovered) == 1
    assert discovered[0]["run_id"] == "abc12345"
    assert discovered[0]["decoded"] is True
