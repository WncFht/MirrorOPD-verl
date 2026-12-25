# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Interrupt- and restart-safe raw rollout UID & metrics analyzer.

Pure-stdlib top-level (passes ``python3 -S``; zero third-party or CUDA imports).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.launchers import policy

__all__ = [
    "build_parser",
    "cmd_analyze_raw_rollouts",
    "main",
    "parse_run_raw_rollouts",
]


def _linear_percentile(sorted_vals: Sequence[float], pct: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (n - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def _load_committed_outer_uids(run_dir: Path, outer_idx: int) -> set[str] | None:
    committed_path = run_dir / "rollouts" / f"{outer_idx}.jsonl"
    if not committed_path.is_file():
        return None
    uids: set[str] = set()
    with committed_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("uid", "id"):
                if row.get(key) is not None:
                    uids.add(str(row[key]))
                    break
    return uids or None


def _segment_metrics_by_outer(metrics_path: Path) -> dict[int, list[dict[str, Any]]]:
    """Segment ``metrics.jsonl`` at optimizer-step resets so restarts never pool executions."""
    if not metrics_path.is_file():
        return {}
    runs: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    prev_opt_step: int | None = None
    with metrics_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            data = dict(row.get("data", row))
            is_opt_event = ("optim/actor/distillation_loss" in data) or ("optim/actor/loss" in data)
            step_val = data.get("step/optimizer", row.get("step"))
            step_i = int(step_val) if step_val is not None else None
            if is_opt_event and step_i is not None:
                if prev_opt_step is not None and step_i <= prev_opt_step:
                    if cur:
                        runs.append(cur)
                    cur = []
                prev_opt_step = step_i
                data["_opt_step"] = step_i
            cur.append(data)
    if cur:
        runs.append(cur)

    best_by_outer: dict[int, tuple[int, int, int, list[dict[str, Any]]]] = {}
    for block_idx, block in enumerate(runs):
        block_outers: dict[int, list[dict[str, Any]]] = {}
        for d in block:
            o_val = d.get("step/outer")
            if o_val is not None:
                block_outers.setdefault(int(o_val), []).append(d)
        for o_idx, rows in block_outers.items():
            opt_steps = [r["_opt_step"] for r in rows if "_opt_step" in r]
            if len(opt_steps) != len(set(opt_steps)):
                raise RuntimeError(f"Duplicate optimizer steps within single execution block for outer {o_idx}")
            has_summary = any(
                r.get("perf/timing/outer_step_seconds") is not None or r.get("rollout/response_length/mean") is not None
                for r in rows
            )
            score = (int(has_summary), len(opt_steps), block_idx)
            prev = best_by_outer.get(o_idx)
            if prev is None or score > (prev[0], prev[1], prev[2]):
                best_by_outer[o_idx] = (int(has_summary), len(opt_steps), block_idx, rows)
    return {o_idx: val[3] for o_idx, val in best_by_outer.items()}


def parse_run_raw_rollouts(
    run_dir: Path,
    max_outers: int | None = None,
    *,
    mtime_gap_seconds: float = 600.0,
) -> dict[str, Any]:
    """Parse ``rollouts/raw/outer-*`` + ``metrics.jsonl`` without pooling restarted executions."""
    run_dir = Path(run_dir)
    raw_root = run_dir / "rollouts" / "raw"
    outer_metrics = _segment_metrics_by_outer(run_dir / "metrics.jsonl")
    outers_out: list[dict[str, Any]] = []

    if raw_root.is_dir():
        outer_dirs = sorted(d for d in raw_root.iterdir() if d.is_dir() and d.name.startswith("outer-"))
        if max_outers is not None:
            outer_dirs = outer_dirs[:max_outers]
        for odir in outer_dirs:
            outer_idx = int(odir.name.removeprefix("outer-"))
            files = sorted(odir.glob("*.json.gz"))
            if not files:
                continue

            committed_uids = _load_committed_outer_uids(run_dir, outer_idx)
            loaded_items: list[tuple[int, dict[str, Any]]] = []
            for fp in files:
                with gzip.open(fp, "rt", encoding="utf-8") as fh:
                    loaded_items.append((fp.stat().st_mtime_ns, json.load(fh)))

            selector = "all_single_execution"
            if committed_uids is not None:
                matched: dict[str, tuple[int, dict[str, Any]]] = {}
                for mtime, rec in loaded_items:
                    raw_uid = str(rec.get("uid", ""))
                    full_uid = f"{raw_uid}_{rec.get('session_id', 0)}_{rec.get('output_index', 0)}"
                    key = full_uid if full_uid in committed_uids else (raw_uid if raw_uid in committed_uids else None)
                    if key is not None and (key not in matched or mtime > matched[key][0]):
                        matched[key] = (mtime, rec)
                if len(matched) != len(committed_uids):
                    raise RuntimeError(
                        f"Committed rollout UID inventory mismatch in {odir}: "
                        f"matched {len(matched)}/{len(committed_uids)}"
                    )
                selected_recs = [v[1] for v in matched.values()]
                selector = "committed_jsonl_uid"
            else:
                loaded_items.sort(key=lambda x: x[0])
                clusters: list[list[tuple[int, dict[str, Any]]]] = [[loaded_items[0]]]
                gap_ns = int(mtime_gap_seconds * 1e9)
                for item in loaded_items[1:]:
                    if item[0] - clusters[-1][-1][0] > gap_ns:
                        clusters.append([item])
                    else:
                        clusters[-1].append(item)
                if len(clusters) > 1:
                    selector = f"latest_mtime_cluster({len(clusters)}_blocks)"
                by_uid: dict[str, tuple[int, dict[str, Any]]] = {}
                for mtime, rec in clusters[-1]:
                    key = f"{rec.get('uid', '')}_{rec.get('session_id', 0)}_{rec.get('output_index', 0)}"
                    if key not in by_uid or mtime > by_uid[key][0]:
                        by_uid[key] = (mtime, rec)
                selected_recs = [v[1] for v in by_uid.values()]

            n_u = len(selected_recs)
            stop_45 = stop_43 = stop_other = rep_cnt = len_cnt = other_cnt = 0
            lengths: list[float] = []
            for rec in selected_recs:
                resp = rec.get("response_ids") or []
                lengths.append(float(len(resp)))
                fr = str(rec.get("finish_reason", "unknown"))
                if fr == "stop":
                    last_tok = int(resp[-1]) if resp else -1
                    if last_tok == policy.EOS_PRIMARY_ID:
                        stop_45 += 1
                    elif last_tok == policy.EOS_ALT_ID:
                        stop_43 += 1
                    else:
                        stop_other += 1
                elif fr == "repetition":
                    rep_cnt += 1
                elif fr == "length":
                    len_cnt += 1
                else:
                    other_cnt += 1

            sorted_lens = sorted(lengths)
            m_rows = outer_metrics.get(outer_idx, [])
            losses = [
                float(r["optim/actor/distillation_loss"])
                for r in m_rows
                if r.get("optim/actor/distillation_loss") is not None
            ]
            gnorms = [
                float(r["optim/actor/grad_norm_preclip"])
                for r in m_rows
                if r.get("optim/actor/grad_norm_preclip") is not None
            ]
            sec_vals = [
                float(r["perf/timing/outer_step_seconds"])
                for r in m_rows
                if r.get("perf/timing/outer_step_seconds") is not None
            ]
            outers_out.append(
                {
                    "outer": outer_idx,
                    "pre_filter_files": len(files),
                    "n_unique": n_u,
                    "filtered_out": len(files) - n_u,
                    "execution_selector": selector,
                    "stop_total": stop_45 + stop_43 + stop_other,
                    "stop_151645": stop_45,
                    "stop_151643": stop_43,
                    "stop_other": stop_other,
                    "repetition": rep_cnt,
                    "length_cap": len_cnt,
                    "other": other_cnt,
                    "stop_rate": (stop_45 + stop_43 + stop_other) / n_u,
                    "rep_rate": rep_cnt / n_u,
                    "cap_rate": len_cnt / n_u,
                    "median_len": _linear_percentile(sorted_lens, 50.0),
                    "mean_len": sum(sorted_lens) / n_u,
                    "p90_len": _linear_percentile(sorted_lens, 90.0),
                    "first_loss": losses[0] if losses else None,
                    "last_loss": losses[-1] if losses else None,
                    "mean_grad_norm": (sum(gnorms) / len(gnorms)) if gnorms else None,
                    "outer_seconds": sec_vals[-1] if sec_vals else None,
                }
            )
    return {"run_name": run_dir.name, "run_dir": str(run_dir), "outers": outers_out}


def cmd_analyze_raw_rollouts(args: argparse.Namespace) -> list[dict[str, Any]]:
    run_paths = [Path(p) for p in args.runs]
    if not run_paths:
        raise ValueError("Provide at least one run directory via --runs")
    results: list[dict[str, Any]] = []
    for rp in run_paths:
        if not rp.is_dir():
            print(f"[analyze] skip missing run dir: {rp}")
            continue
        res = parse_run_raw_rollouts(rp, max_outers=args.max_outers)
        results.append(res)
        print(f"\n=== {res['run_name']} ===")
        print(
            f"{'outer':>5s} {'N':>4s} {'stop':>11s} {'e45':>5s} {'e43':>5s} "
            f"{'rep':>11s} {'cap':>11s} {'medL':>7s} {'loss0->last':>17s}  selector"
        )
        for o in res["outers"]:
            lstr = f"{o['first_loss']:.4f}->{o['last_loss']:.4f}" if o["first_loss"] is not None else "n/a"
            filt = f" (-{o['filtered_out']})" if o["filtered_out"] else ""
            print(
                f"{o['outer']:5d} {o['n_unique']:4d} {o['stop_total']:3d}({o['stop_rate'] * 100:4.1f}%) "
                f"{o['stop_151645']:5d} {o['stop_151643']:5d} "
                f"{o['repetition']:3d}({o['rep_rate'] * 100:4.1f}%) "
                f"{o['length_cap']:3d}({o['cap_rate'] * 100:4.1f}%) "
                f"{o['median_len']:7.0f} {lstr:>17s}  {o['execution_selector']}{filt}"
            )
    if args.out_json:
        paths.write_json_atomic(Path(args.out_json), {"runs": results})
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Interrupt-safe raw rollout UID & metrics analyzer")
    p.add_argument("--runs", nargs="+", required=True, help="Run directories containing rollouts/raw/outer-*")
    p.add_argument("--max-outers", type=int, default=None)
    p.add_argument("--out-json", default="")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cmd_analyze_raw_rollouts(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
