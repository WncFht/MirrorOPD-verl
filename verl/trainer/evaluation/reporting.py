# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Source-aware RKL/FKL aggregation with explicit fixed-bank baselines."""

from collections import defaultdict

from .metrics import position_rkl_metrics, readout_metrics, summarize_rkl


def evaluation_metrics(rows, *, baselines, previous_history=(), aliases=None, public_equal_domains=True):
    """Report both directions without inventing FKL values for legacy artifacts."""
    rows = list(rows)
    previous_history = list(previous_history)
    options = dict(aliases=aliases, public_equal_domains=public_equal_domains)
    metrics = _rkl_metrics(rows, baselines=baselines, previous_history=previous_history, **options)
    if not any(r.get("fkl_sum") is not None for r in rows):
        return metrics

    def forward(panel):
        return [
            {
                k: v
                for k, v in row.items()
                if not k.startswith(("uncoarsened_rkl", "student_excluded_mass", "teacher_excluded_mass"))
            }
            | {
                "rkl_sum": row["fkl_sum"] if row.get("fkl_sum") is not None else float("nan"),
                "rkl_position_sum": row.get("fkl_position_sum"),
            }
            for row in panel
        ]

    baseline_forward = {
        bank: forward(panel)
        for bank, panel in baselines.items()
        if panel and all(r.get("fkl_sum") is not None for r in panel)
    }
    old = [r for r in previous_history if r.get("fkl_sum") is not None]
    result = _rkl_metrics(forward(rows), baselines=baseline_forward, previous_history=forward(old), **options)
    metrics.update({key.replace("eval/rkl/", "eval/fkl/", 1): value for key, value in result.items()})
    return metrics


def _rkl_metrics(rows, *, baselines, previous_history=(), aliases=None, public_equal_domains=True):
    source_baseline = baselines.get("source_heldout")
    spaces = {r.get("measure_id") for r in rows}
    if len(spaces) > 1:
        raise ValueError("Cannot aggregate different RKL distribution identities")
    for previous in (baselines or {}).values():
        if spaces and previous and {r.get("measure_id") for r in previous} != spaces:
            raise ValueError("Cannot compare a fixed bank across different RKL distributions")
    metrics = readout_metrics(rows, baseline=source_baseline, previous_history=previous_history)
    groups = defaultdict(list)
    for row in rows:
        if row["bank"].startswith("public_"):
            groups[row["bank"]].append(row)
    for bank, selected in groups.items():
        panels = {"all": selected}
        for row in selected:
            panels.setdefault(row["domain"], []).append(row)
            if row.get("dataset"):
                panels.setdefault("dataset/" + row["dataset"], []).append(row)
        for domain, panel in panels.items():
            prefix = f"eval/rkl/{bank}/{domain}"
            group = "domain" if domain == "all" and public_equal_domains else None
            summary = summarize_rkl(panel, equal_groups=group)
            metrics.update({f"{prefix}/{k}": v for k, v in summary.items() if k != "mean"})
            if "mean" in summary:
                metrics[f"{prefix}/question_mean"] = summary["mean"]
            for diagnostic in ("student_excluded_mass", "teacher_excluded_mass"):
                if panel and all(r.get(diagnostic + "_sum") is not None for r in panel):
                    mass_rows = [dict(r, rkl_sum=r[diagnostic + "_sum"]) for r in panel]
                    summary_mass = summarize_rkl(mass_rows, equal_groups=group)
                    if "mean" in summary_mass:
                        metrics[f"{prefix}/{diagnostic}"] = summary_mass["mean"]
            baseline = baselines.get(bank)
            if baseline is not None and bank != "public_current":
                original = [
                    r
                    for r in baseline
                    if domain == "all"
                    or r["domain"] == domain
                    or (domain.startswith("dataset/") and r.get("dataset") == domain.removeprefix("dataset/"))
                ]
                if {(r["id"], r["tokens"]) for r in original} != {(r["id"], r["tokens"]) for r in panel}:
                    raise ValueError("Fixed public bank identities or masks changed")
                before = summarize_rkl(original, equal_groups=group)
                if "mean" in before and "mean" in summary:
                    metrics[f"{prefix}/absolute_reduction"] = before["mean"] - summary["mean"]
                    if before["mean"] > 0:
                        metrics[f"{prefix}/reduction_percent"] = 100 * (1 - summary["mean"] / before["mean"])
            if not public_equal_domains and panel and all(r["tokens"] > 0 for r in panel):
                metrics[f"{prefix}/fixed_h1024"] = sum(r["rkl_sum"] for r in panel) / (1024 * len(panel))
    for bank in ("source_heldout", "history"):
        panel = [r for r in rows if r["bank"] == bank]
        for diagnostic in ("student_excluded_mass", "teacher_excluded_mass"):
            if panel and all(r.get(diagnostic + "_sum") is not None for r in panel):
                summary = summarize_rkl(
                    [dict(r, rkl_sum=r[diagnostic + "_sum"]) for r in panel],
                    equal_groups="history_batch" if bank == "history" else None,
                )
                if "mean" in summary:
                    metrics[f"eval/rkl/{bank}/{diagnostic}"] = summary["mean"]
    position_panels = defaultdict(list)
    for row in rows:
        bank = row["bank"]
        position_panels[f"eval/rkl/{bank}"].append(row)
        if bank.startswith("public_"):
            position_panels[f"eval/rkl/{bank}/all"].append(row)
            position_panels[f"eval/rkl/{bank}/{row['domain']}"].append(row)
    for prefix, panel in position_panels.items():
        metrics.update(position_rkl_metrics(panel, prefix=prefix + "/position"))
        if any(r.get("uncoarsened_rkl_position_sum") is not None for r in panel):
            metrics.update(
                position_rkl_metrics(
                    panel,
                    prefix=prefix + "/uncoarsened_position",
                    field="uncoarsened_rkl_position_sum",
                    total_field="uncoarsened_rkl_sum",
                )
            )
    for alias, original in (aliases or {}).items():
        prefix = f"eval/rkl/{original}/"
        for key, value in list(metrics.items()):
            if key.startswith(prefix) and not key.endswith(("reduction_percent", "absolute_reduction")):
                metrics[key.replace(prefix, f"eval/rkl/{alias}/", 1)] = value
    return metrics
