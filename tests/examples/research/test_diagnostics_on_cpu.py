# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit and end-to-end tests for the diagnostics study modules."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from examples.mirroropd.research.studies.diagnostics import (
    inventory,
    logs,
    pipeline_analysis,
    policy,
    tables,
)

_E15_DATA = logs.resolve_logs_repo() / "MirrorOPD-verl/analysis/e15-krkmq098-20261023"


# ---------------------------------------------------------------------------
# Shared Synthetic Fixtures
# ---------------------------------------------------------------------------


def _trace_event(start: int, duration: int, device: int = 0, category: str = "kernel") -> dict[str, Any]:
    return {"ph": "X", "cat": category, "name": "test", "ts": start, "dur": duration, "args": {"device": device}}


def _pipeline_row(step: int, seconds: float = 10, tokens: int = 640) -> dict[str, Any]:
    return {
        "training/global_step": step,
        "_timestamp": 100 + step * 20,
        "timing_s/step": seconds,
        "timing_s/gen": seconds / 2,
        "perf/total_num_tokens": tokens,
        "perf/throughput": tokens / seconds / 8,
        "prompt_length/mean": 1,
        "response_length/mean": tokens / 64 - 1,
        "timing_s/testing": None,
        "timing_s/save_checkpoint": None,
    }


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


def _build_catalog_fixture(root: Path, folder: str = "one", exit_code: int = 0) -> Path:
    raw = root / f"{folder}.wandb"
    raw.write_bytes(b"fixture")
    stat = raw.stat()
    target = root / "derived/MirrorOPD-verl" / folder
    target.mkdir(parents=True)
    meta = {
        "run": {"run_id": "same-id", "display_name": "math-opd-E50-fixture", "project": "MirrorOPD-verl"},
        "status": "finished",
        "exit_code": exit_code,
        "history_rows": 0,
        "cache_key": {"source": str(raw), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns},
    }
    (target / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    (target / "config.json").write_text("{}", encoding="utf-8")
    (target / "history.jsonl").write_text("", encoding="utf-8")
    return raw


# ---------------------------------------------------------------------------
# 1. pipeline_analysis.py: Decode traces & pipeline run summaries
# ---------------------------------------------------------------------------


def test_decode_trace_overlapping_streams_count_once() -> None:
    result = pipeline_analysis.summarize_decode_trace(
        {"traceEvents": [_trace_event(0, 10), _trace_event(5, 10), _trace_event(20, 5)]}
    )
    gpu = result["devices"][0]
    assert gpu["device_activity_union_ms"] == pytest.approx(0.020)
    assert gpu["device_activity_envelope_fraction"] == pytest.approx(0.8)


def test_decode_trace_devices_and_memcpy_accounted_separately() -> None:
    result = pipeline_analysis.summarize_decode_trace(
        {
            "traceEvents": [
                _trace_event(0, 10),
                _trace_event(10, 10, category="gpu_memcpy"),
                _trace_event(0, 5, device=1),
            ]
        }
    )
    assert result["devices"][0]["kernel_union_ms"] == pytest.approx(0.010)
    assert result["devices"][0]["device_activity_union_ms"] == pytest.approx(0.020)
    assert result["devices"][1]["device_activity_union_ms"] == pytest.approx(0.005)


def test_decode_trace_rejects_cpu_only_trace() -> None:
    with pytest.raises(ValueError, match="no CUDA kernels"):
        pipeline_analysis.summarize_decode_trace({"traceEvents": [_trace_event(0, 100, category="cpu_op")]})


def test_decode_trace_cli_reads_gzipped_trace(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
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


def test_pipeline_sparse_summary_shared_teacher_without_double_counting_rollout(tmp_path: Path) -> None:
    r = _pipeline_row(2, seconds=15)
    r.update(
        {
            "timing_s/gen": 6,
            "timing_s/teacher_forward": 3,
            "timing_s/teacher_transfer": 2,
            "timing_s/update_actor": 3,
            "timing_s/rollout_batch": 100,
        }
    )
    pipeline_analysis.write_rows(tmp_path / "history.jsonl", [_pipeline_row(1), r, {"timing_s/step": None}])
    pipeline_analysis.summarize_run(tmp_path, 8, 64)
    result = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    assert result["training_rows"] == 2
    assert result["observed_testing_seconds"] == 0
    assert result["stage_seconds"] == {
        "gen": 6,
        "teacher_forward": 3,
        "teacher_transfer": 2,
        "update_actor": 3,
        "other": 1,
    }
    assert "save_checkpoint" not in result["stage_seconds"]


def test_pipeline_checkpoint_time_amortized_over_selected_steps(tmp_path: Path) -> None:
    a, b = _pipeline_row(2), _pipeline_row(3)
    a["timing_s/save_checkpoint"] = 4
    pipeline_analysis.write_rows(tmp_path / "history.jsonl", [a, b])
    pipeline_analysis.summarize_run(tmp_path, 8, 64)
    result = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    assert result["stage_seconds"]["save_checkpoint"] == 2
    assert result["stage_seconds"]["other"] == 3


def test_pipeline_aggregate_throughput_uses_ratio_of_sums(tmp_path: Path) -> None:
    pipeline_analysis.write_rows(tmp_path / "history.jsonl", [_pipeline_row(2, 1, 100), _pipeline_row(3, 3, 900)])
    result = pipeline_analysis.summarize_run(tmp_path, 8, 64)
    # mean(100/1, 900/3) would be 200; ratio of sums is 1000 / 4 = 250.
    assert result["aggregate_valid_tokens_per_second"] == pytest.approx(250.0)
    assert result["normalized_valid_tokens_per_second"] == pytest.approx(31.25)


# ---------------------------------------------------------------------------
# 2. logs.py: Axis validation, conflicts, nested timers, and log readers
# ---------------------------------------------------------------------------


def test_logs_axis_validation_conflicts_and_readers(tmp_path: Path) -> None:
    # Axis change within definitions fails
    with pytest.raises(ValueError, match="Axis changed"):
        logs.recorded_axes(
            [{"step/outer": 1, "loss": 1.0}],
            [{"name": "loss", "step_metric": "step/outer"}, {"name": "loss", "step_metric": "step/update"}],
        )

    # Non-finite observation rejected
    with pytest.raises(ValueError, match="Nonfinite"):
        logs.normalize([{"step/update": 1, "loss": float("nan")}], {"loss": "step/update"})

    # Missing axis mapping and missing axis coordinate both rejected
    with pytest.raises(ValueError, match="Missing axis mapping"):
        logs.normalize([{"step/update": 1, "loss": 0.5}], {})
    with pytest.raises(ValueError, match="Missing axis"):
        logs.normalize([{"optim/loss": 0}], {"optim/loss": "step/update"})

    # Identical duplicate accepted; conflicting duplicate at same axis coordinate rejected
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

    # SwanLab metrics reader: tolerates truncated final line, rejects conflicts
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


def test_logs_preupdate_axis_and_missing_values() -> None:
    rows = [
        {
            "step/outer": 1,
            "step/update": 0,
            "step/optimizer": 0,
            "policy/anchor_behavior/k3": 0.1,
            "optim/actor/loss": None,
        },
        {
            "step/outer": 1,
            "step/update": 1,
            "step/optimizer": 1,
            "policy/anchor_behavior/k3": None,
            "optim/actor/loss": 0.2,
        },
        {
            "step/outer": 1,
            "step/update": 1,
            "step/optimizer": 1,
            "policy/anchor_behavior/k3": None,
            "optim/actor/loss": None,
        },
    ]
    series = logs.normalize(rows, {"policy/anchor_behavior/k3": "step/outer", "optim/actor/loss": "step/update"})
    assert series["policy/anchor_behavior/k3"]["points"] == [(1, 0.1)]
    assert series["optim/actor/loss"]["points"] == [(1, 0.2)]


def test_logs_timers_do_not_double_count_nested_regions() -> None:
    prefix = "perf/timing/"
    series: dict[str, dict[str, Any]] = {}
    for name in (
        "rollout_pipeline",
        "teacher_transfer",
        "teacher_forward",
        "old_log_prob",
        "update_actor",
        "update_weights",
        "adv",
    ):
        series[prefix + name + "_seconds"] = {"points": [(1, 1), (2, 1), (3, 1)]}
    for name, points in {
        "outer_step": [(1, 15), (2, 10), (3, 12)],
        "validation": [(3, 100)],
        "save_checkpoint": [(3, 2)],
        "validation_rollout": [(3, 90)],
        "rollout_batch": [(1, 1000), (2, 1000), (3, 1000)],
    }.items():
        series[prefix + name + "_seconds"] = {"points": points}
    result = logs.timing(series)
    assert result["accounted_seconds"] == 137
    assert result["regular_steps"] == [2]
    assert result["checkpoint_seconds_included_in_outer"] == 2


# ---------------------------------------------------------------------------
# 3. policy.py: End-to-end analyze/compare/plot, cost, reuse, telemetry & E15
# ---------------------------------------------------------------------------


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


def test_policy_dynamic_eval_discovery_cli_validation_and_empty_guards(tmp_path: Path) -> None:
    export_dir = _build_policy_run_export(tmp_path / "exports" / "run_x", run_id="run_x", loss_mode="full_reverse_kl")
    rows = logs.read_rows(export_dir / "history.jsonl")
    rows[-1]["eval/aime24/acc/mean"] = 0.35
    rows[-1]["eval/custom_bench/acc/mean"] = 0.62
    logs.write_rows(export_dir / "history.jsonl", rows)
    mdefs = logs.read_rows(export_dir / "metric-definitions.jsonl")
    mdefs.extend(
        [
            {"name": "eval/aime24/acc/mean", "step_metric": "step/optimizer"},
            {"name": "eval/custom_bench/acc/mean", "step_metric": "step/optimizer"},
        ]
    )
    logs.write_rows(export_dir / "metric-definitions.jsonl", mdefs)

    out_dir = tmp_path / "single_dyn"
    result = policy.analyze_run(out_dir, snapshot_from=export_dir)
    eval_keys = set(result["evaluation"].keys())
    assert {"math500", "aime24", "custom_bench"} <= eval_keys
    assert result["evaluation"]["custom_bench"][-1]["acc/mean"] == pytest.approx(0.62)

    with pytest.raises(SystemExit):
        policy.main(["compare", "--data", str(tmp_path / "bad_cmp"), "--runs", "missing_equals"])
    with pytest.raises(SystemExit):
        policy.main(["compare", "--data", str(tmp_path / "dup_cmp"), "--runs", "A=run_x", "A=run_x"])
    with pytest.raises(ValueError, match="non-empty"):
        policy.compare_runs(tmp_path / "empty_cmp", {})

    zero_dir = tmp_path / "zero_resp"
    export_zero = _build_policy_run_export(tmp_path / "exports" / "run_zero", run_id="run_zero", loss_mode="k1")
    zrows = logs.read_rows(export_zero / "history.jsonl")
    zrows[-1]["eval/math500/response_count"] = 0
    zrows[-1]["rollout/response_count"] = 0
    logs.write_rows(export_zero / "history.jsonl", zrows)
    policy.analyze_run(zero_dir, snapshot_from=export_zero)
    style_dir = _write_stub_fvstyle(tmp_path / "style_zero")
    manifest = policy.plot_run(zero_dir, tmp_path / "zero_figs", style_dir=style_dir)
    assert "evaluation_cost" in manifest["skipped"] and "budget" in manifest["skipped"]


def test_policy_recorded_axis_preserves_within_batch_updates() -> None:
    rows = [{"step/outer": 1, "step/update": 1, "loss": 3.0}, {"step/outer": 1, "step/update": 2, "loss": 2.0}]
    axes = policy.recorded_axes(rows, [{"name": "loss", "step_metric": "step/update"}])
    assert policy.normalize(rows, axes)["loss"]["points"] == [(1, 3.0), (2, 2.0)]
    with pytest.raises(ValueError, match="lack recorded axes"):
        policy.recorded_axes(rows, [])


def test_policy_cost_does_not_add_nested_checkpoint_or_rollout_timers() -> None:
    rows = [
        {"step/outer": 1, "perf/timing/outer_step_seconds": 100},
        {"step/outer": 2, "perf/timing/outer_step_seconds": 60, "perf/timing/rollout_batch_seconds": 40},
        {
            "step/outer": 3,
            "perf/timing/outer_step_seconds": 80,
            "perf/timing/save_checkpoint_seconds": 20,
            "perf/timing/validation_seconds": 200,
            "perf/timing/validation_rollout_seconds": 190,
        },
    ]
    result = policy.cost(rows, 3)
    assert result["accounted_hours"] == pytest.approx(440 / 3600)
    assert result["regular_records"] == 1
    assert result["regular"]["perf/timing/outer_step_seconds"]["mean"] == 60


def test_policy_reuse_keeps_complete_update_group_without_outer_record() -> None:
    rows = [
        {"step/outer": 178, "step/update": 2832 + i, "rollout/data_reuse/update_index": i, "distill/full_kl": 1 / i}
        for i in range(1, 17)
    ]
    groups = policy.reuse(rows, 16)
    assert len(groups) == 1 and groups[0]["last_update"] == 2848
    assert groups[0]["relative_drop"] == 15 / 16
    assert policy.reuse(rows[:-1], 16) == []


def test_policy_missing_gpu_is_not_zero_utilization() -> None:
    system = [{"_timestamp": 20, "system.gpu.0.gpu": 50}]
    outer = [{"_timestamp": 40, "step/outer": 1, "perf/timing/outer_step_seconds": 40}]
    result = policy.telemetry(system, outer, 2)
    assert result["phases"]["train_trim10"]["gpu"] == {"count": 0}


def test_policy_gpu_missing_observations_not_zero_filled() -> None:
    full = {"_timestamp": 1, **{f"system.gpu.{i}.gpu": 50 for i in range(8)}}
    partial = {"_timestamp": 2, "system.gpu.0.gpu": 0}
    observed = policy.gpu_observations([full, partial], "gpu")
    assert observed.tolist() == [[1, 50, 50, 50]]


@pytest.mark.parametrize("system_name", ["system-sampled.jsonl.gz", "system.jsonl.gz"])
def test_policy_lossless_archive_and_no_overwrite(tmp_path: Path, system_name: str) -> None:
    source, target = tmp_path / "source", tmp_path / "snapshot"
    source.mkdir()
    raw = b'{"step/outer": 1, "value": null}\n'
    (source / "history.jsonl").write_bytes(raw)
    for name in ("config.json", "source.json", "hardware.json", "package-versions.txt", system_name):
        (source / name).write_bytes(b"fixture")
    policy.snapshot(source, target)
    assert gzip.decompress((target / "history.jsonl.gz").read_bytes()) == raw
    assert (target / system_name).read_bytes() == b"fixture"
    with pytest.raises(FileExistsError):
        policy.snapshot(source, target)


@pytest.mark.skipif(not _E15_DATA.is_dir(), reason="Optional integration evidence requires wandb-logs analysis archive")
def test_policy_frozen_e15_axes_and_accounting() -> None:
    rows = logs.read_rows(_E15_DATA / "history.jsonl.gz")
    axes = json.loads((_E15_DATA / "metric-axes.json").read_text(encoding="utf-8"))
    series = logs.normalize(rows, axes)
    result = policy.summarize(rows, series, [])
    assert (result["history_events"], result["outer_steps"], result["last_optimizer_step"]) == (600, 200, 200)
    assert result["numeric_metrics_excluding_axes_and_internal"] == 2377
    assert result["training"]["applied_updates"] == 200
    assert result["training"]["skipped_updates"] == 0
    assert result["timing"]["regular_count"] == 189
    assert result["timing"]["accounted_seconds"] == pytest.approx(28464.034, abs=0.01)
    assert sum(result["training"]["finish_reason_counts"].values()) == result["training"]["responses"] == 12800
    for dataset, expected in [("math500", 8000), ("amc23", 640), ("aime25", 480)]:
        assert len(result["evaluation"][dataset]) == 10
        assert all(row["response_count"] == expected for row in result["evaluation"][dataset])


# ---------------------------------------------------------------------------
# 4. inventory.py: Experiment catalog evidence, discovery, and run export CLI
# ---------------------------------------------------------------------------


def test_catalog_precision_run_is_not_generic_method_override() -> None:
    result = inventory.classify({"run_id": "new", "display_name": "math-opd-E51-mdpo-full_vocab-test"})
    assert result["primary_question"] == "teacher-transfer"


def test_catalog_nonstandard_qwen_name_uses_explicit_identity() -> None:
    result = inventory.classify({"run_id": "53dd553d", "display_name": "local-name"})
    assert (result["experiment"], result["primary_question"]) == ("E41", "teacher-transfer")


def test_catalog_unknown_preset_requires_question_registration() -> None:
    with pytest.raises(ValueError, match="E99"):
        inventory.classify({"run_id": "new", "display_name": "math-opd-E99-test"})
    assert inventory.classify({"run_id": "smoke", "display_name": "engineering-smoke"}) is None


def test_catalog_dataset_coordinates_do_not_follow_later_training() -> None:
    rows = [
        {"step/outer": 32, "step/optimizer": 512, "eval/aime25/acc/mean": 0.3},
        {"step/outer": 64, "step/optimizer": 1020, "eval/math500/acc/mean": 0.8},
        {"step/outer": 70, "step/optimizer": 1116},
    ]
    result = inventory.last_evaluations(rows)
    assert result["aime25"]["outer"] == 32
    assert result["aime25"]["optimizer"] == 512
    assert result["math500"]["optimizer"] == 1020


def test_catalog_missing_metrics_not_filled_from_older_checkpoint() -> None:
    result = inventory.last_evaluations(
        [
            {"step/outer": 1, "eval/aime25/acc/mean": 0.2, "eval/aime25/acc/pass@16": 0.5},
            {"step/outer": 2, "eval/aime25/acc/mean": 0.3},
        ]
    )
    assert result["aime25"]["pass16"] is None


def test_catalog_legacy_estimators_and_event_axes_keep_meaning() -> None:
    result = inventory.last_evaluations(
        [
            {"_step": 999, "val-core/MATH-500/acc/mean@16": 0.8, "val-core/MATH-500/acc/best@16": 0.9},
        ]
    )["math500"]
    assert result["outer"] is None
    assert result["optimizer"] is None
    assert result["pass16"] is None
    assert len(result["legacy_estimators"]) == 1


def test_catalog_nonzero_exit_is_not_completed_run(tmp_path: Path) -> None:
    _build_catalog_fixture(tmp_path, exit_code=1)
    assert inventory.collect(tmp_path)[0]["execution_status"] == "failed_exit"


def test_catalog_duplicate_run_ids_rejected(tmp_path: Path) -> None:
    _build_catalog_fixture(tmp_path, "one")
    _build_catalog_fixture(tmp_path, "two")
    with pytest.raises(ValueError, match="Duplicate"):
        inventory.collect(tmp_path)


def test_catalog_stale_decoder_input_rejected(tmp_path: Path) -> None:
    raw = _build_catalog_fixture(tmp_path)
    raw.write_bytes(b"new snapshot")
    with pytest.raises(ValueError, match="Stale"):
        inventory.collect(tmp_path)


def test_inventory_discover_local_runs_and_single_history_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    logs_root = _build_local_logs_fixture(tmp_path / "discover_logs")
    discovered = inventory.discover_local_runs(logs_root)
    assert len(discovered) == 1
    assert discovered[0]["run_id"] == "abc12345"
    assert discovered[0]["decoded"] is True

    # inventory.collect reads history.jsonl ONCE per run (no double read).
    history_reads: list[Path] = []
    real_read_rows = inventory.read_rows

    def _spy_read_rows(path: Path):
        if Path(path).name.startswith("history.jsonl"):
            history_reads.append(Path(path))
        return real_read_rows(path)

    monkeypatch.setattr(inventory, "read_rows", _spy_read_rows)
    collected = inventory.collect(logs_root)
    assert len(collected) == 1
    assert len(history_reads) == 1


def test_export_cli_requires_run_before_any_side_effect(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["inventory", "export", "--out", str(tmp_path / "snapshot")])
    monkeypatch.setattr(inventory, "export", lambda args: pytest.fail("Exporter must not run without an explicit run"))
    with pytest.raises(SystemExit) as error:
        inventory.main()
    assert error.value.code == 2
    assert "--run" in capsys.readouterr().err
    assert not (tmp_path / "snapshot").exists()


def test_export_cli_passes_explicit_identity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    run = "wncfht/MirrorOPD-verl/krkmq098"
    monkeypatch.setattr(sys, "argv", ["inventory", "export", "--run", run, "--out", str(tmp_path / "snapshot")])
    observed: list[str] = []
    monkeypatch.setattr(inventory, "export", lambda args: observed.append(args.run))
    inventory.main()
    assert observed == [run]


def test_export_cli_cloud_export_is_explicit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    run = "wncfht/MirrorOPD-verl/krkmq098"
    monkeypatch.setattr(sys, "argv", ["inventory", "export-cloud", "--run", run, "--out", str(tmp_path / "cloud")])
    observed: list[str] = []
    monkeypatch.setattr(inventory, "export_cloud", lambda args: observed.append(args.run))
    monkeypatch.setattr(inventory, "export", lambda args: pytest.fail("Cloud command must be explicit"))
    inventory.main()
    assert observed == [run]


def test_export_cli_local_export_never_falls_back_to_cloud(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inventory",
            "export",
            "--run",
            "team/project/missing",
            "--logs-repo",
            str(tmp_path / "logs"),
            "--out",
            str(out),
        ],
    )
    monkeypatch.setattr(inventory, "export_cloud", lambda args: pytest.fail("No implicit network fallback"))
    with pytest.raises(SystemExit, match="no cloud fallback"):
        inventory.main()
    assert not out.exists()


def test_export_environment_updates_keep_initial_fields_and_reject_mixed_writers(tmp_path: Path) -> None:
    result = inventory.environment_records_metadata(
        [
            {"writer_id": "driver", "python": "3.12", "git": {"commit": "abc"}, "host": "private"},
            {"writer_id": "driver", "gpu_type": "NVIDIA A800", "gpu_count": 8, "cuda_version": "12.8"},
        ]
    )
    inventory.write_environment(tmp_path, result, "torch==2.11.0\n")
    saved = json.loads((tmp_path / "hardware.json").read_text(encoding="utf-8"))
    assert saved["python"] == "3.12" and saved["gpu_count"] == 8
    assert saved["gpu"] == "NVIDIA A800" and saved["cuda"] == "12.8"
    assert "host" not in saved and "writer_id" not in saved
    with pytest.raises(ValueError, match="Multiple environment writers"):
        inventory.environment_records_metadata([{"writer_id": "a"}, {"writer_id": "b"}])


@pytest.mark.parametrize("status", ["finished", "snapshot", "partial_snapshot"])
def test_export_local_preserves_history_and_marks_recorded_system_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: str
) -> None:
    logs_dir = tmp_path / "logs"
    raw = logs_dir / "project/wandb/offline-run-test"
    raw.mkdir(parents=True)
    (raw / "run-test.wandb").write_bytes(b"fixture")
    for name in (".venv/bin/python", "tools/wandb_local.py"):
        file = logs_dir / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    decoded = logs_dir / "derived/project/offline-run-test"
    decoded.mkdir(parents=True)
    metadata = {
        "run": {"run_id": "test", "project": "project"},
        "status": status,
        "exit_code": 0 if status == "finished" else None,
        "history_rows": 2,
        "step_range": [0, 1],
    }
    (decoded / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
    raw_history = b'{"_step":0,"loss":0.0}\n{"_step":1,"accuracy":1.0}\n'
    (decoded / "history.jsonl").write_bytes(raw_history)
    (decoded / "config.json").write_text('{"api_key":"private", "lr":0.1}', encoding="utf-8")
    (decoded / "summary.json").write_text('{"accuracy":1.0}', encoding="utf-8")
    (decoded / "metric-definitions.jsonl").write_text("", encoding="utf-8")
    with gzip.open(decoded / "system.jsonl.gz", "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"timestamp": "2026-10-22T15:11:26.674956562Z", "metrics": {"gpu.0.gpu": 0}}) + "\n")
    calls: list[tuple[Any, Any]] = []
    monkeypatch.setattr(inventory.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(inventory, "export_cloud", lambda args: pytest.fail("No cloud read"))
    monkeypatch.setattr(
        inventory, "summarize", lambda *args: pytest.fail("Do not run legacy analysis on policy-v3 exports")
    )
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["inventory", "export", "--run", "team/project/test", "--logs-repo", str(logs_dir), "--out", str(out)],
    )
    inventory.main()
    assert len(calls) == 1
    assert calls[0][0][0][0] == str(logs_dir / ".venv/bin/python")
    assert (out / "history.jsonl").read_bytes() == raw_history
    assert json.loads((out / "config.json").read_text(encoding="utf-8")) == {"api_key": "[REDACTED]", "lr": 0.1}
    source = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert source["decoder_status"] == status
    assert source["online_history_retrieved"] is False
    assert source["system_api_sampled"] is False
    assert source["hardware_metadata_available"] is False
    system = inventory.read_rows(out / "system.jsonl.gz")
    assert system[0]["_timestamp_ns"] == 1792681886674956562
    assert system[0]["system.gpu.0.gpu"] == 0
    assert not (out / "system-sampled.jsonl.gz").exists()
    with pytest.raises(FileExistsError):
        inventory.main()


@pytest.mark.parametrize("run", [None, "wncfht/MirrorOPD-verl/krkmq098"])
def test_export_imported_log_does_not_inherit_another_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run: str | None
) -> None:
    log = tmp_path / "train.log"
    log.write_text("step:1 - timing_s/step:2 - response_length/mean:10\n", encoding="utf-8")
    out = tmp_path / "snapshot"
    argv = ["inventory", "import-log", "--log", str(log), "--out", str(out)]
    if run:
        argv += ["--run", run]
    monkeypatch.setattr(sys, "argv", argv)
    # Identity capture belongs to import_log; numerical analysis has separate tests.
    monkeypatch.setattr(inventory, "summarize", lambda *args: None)
    inventory.main()
    assert json.loads((out / "source.json").read_text(encoding="utf-8"))["run"] == run


# ---------------------------------------------------------------------------
# 5. tables.py: Unified experiment labels, table refresh, & write boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,objective,estimator,eta,expected",
    [
        ("full_reverse_kl", None, None, None, True),
        ("mirror", "mdpo", "full_vocab", 1, True),
        ("mirror", "mdpo", "full_vocab", 0.3, False),
        ("mirror", "bpo", "full_vocab", 1, False),
        ("mirror", "mdpo", "sampled", 1, False),
        ("k1", None, None, None, False),
    ],
)
def test_tables_full_kl_identity(
    mode: str, objective: str | None, estimator: str | None, eta: float | None, expected: bool
) -> None:
    cfg = {
        "distillation": {
            "distillation_loss": {
                "loss_mode": mode,
                "mirror": {"objective": objective, "estimator": estimator, "eta": eta, "kappa": 0.5},
            }
        }
    }
    assert tables.is_full_kl(cfg) is expected
    assert (tables.method_label(cfg) == "Full-KL") is expected


@pytest.mark.parametrize(
    "name,preset,role,variant",
    [
        ("math-opd-E13-20261025-123", "E13", None, None),
        ("math-opd-E13-valid-teacher-20261025-123", "E13", "valid-teacher", None),
        ("math-opd-E13-bpo-full_vocab-k0.5-eta0.3-20261025-123", "E13", None, "bpo-full_vocab-k0.5-eta0.3"),
        ("math-opd-custom-mdpo-sampled-k0.5-eta1-20261025-123", "custom", None, "mdpo-sampled-k0.5-eta1"),
        ("math-opd-E1-full_kl-20261025-123", "E1", None, "full_kl"),
    ],
)
def test_tables_run_names_keep_variants_separate(
    tmp_path: Path, name: str, preset: str, role: str | None, variant: str | None
) -> None:
    (tmp_path / "run.json").write_text(
        json.dumps(
            {"run": {"display_name": name, "run_id": "test"}, "status": "finished", "exit_code": 0, "history_rows": 0}
        ),
        encoding="utf-8",
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "distillation": {
                    "distillation_loss": {
                        "loss_mode": "mirror",
                        "mirror": {"objective": "bpo", "estimator": "full_vocab", "eta": 0.3, "kappa": 0.5},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "history.jsonl").write_text("", encoding="utf-8")
    run = tables.inspect(tmp_path, {})
    assert run["name"] == name
    assert "BPO/full_vocab" in run["method"]
    if variant:
        assert variant in run["name"]
        assert tables.family(name) == "method-overrides"


@pytest.mark.parametrize(
    "name",
    [
        "math-opd-E44-20261025-123",
        "math-opd-E45-mdpo-full_vocab-k0-eta0.3-20261025-123",
        "math-opd-E46-bpo-full_vocab-k0-eta0.3-20261025-123",
        "math-opd-E47-mdpo-full_vocab-k0.5-eta0.3-20261025-123",
    ],
)
def test_tables_registered_mirror_comparison_family(name: str) -> None:
    assert tables.family(name) == "mirror-comparison"


def test_tables_local_read_explicit_write_boundary_and_git_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    # Escaping allowed_docs_root (direct, via .., or via symlink) MUST fail with zero writes!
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

    # tables._logs_git_head falls back to "unversioned" on CalledProcessError or TimeoutExpired.
    def _raise_cpe(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.CalledProcessError(128, ["git"])

    monkeypatch.setattr(subprocess, "check_output", _raise_cpe)
    assert tables._logs_git_head(tmp_path) == "unversioned"

    def _raise_timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(["git"], 10)

    monkeypatch.setattr(subprocess, "check_output", _raise_timeout)
    assert tables._logs_git_head(tmp_path) == "unversioned"
