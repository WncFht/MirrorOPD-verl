# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind candidate triplets to matched evaluation settings and validate on CPU. Does not submit jobs."""

import argparse
import json
from pathlib import Path

import pandas as pd


def build(plan, tables):
    conditions = pd.read_csv(tables / "conditions50.csv")
    fixed = pd.read_csv(tables / "fixed94.csv")
    online = pd.read_csv(tables / "online_checkpoints.csv")
    lookup = pd.read_csv(plan / "vocab.csv").set_index(["profile", "model_key"])
    tasks = pd.read_csv(plan / "tasks.csv")
    assert tasks.answers.sum() == 10283
    records = []
    for r in conditions[conditions.u320_weight].itertuples():
        assert not lookup.loc[(r.profile, r.teacher), "token_mapping_diffs"]
        cap = 32768 if r.teacher_context >= 36864 else 28672
        for role, path, u in [
            ("initial", r.student_path, 0),
            ("teacher", r.teacher_path, 0),
            ("student", r.u320_path, 320),
        ]:
            records.append(dict(panel="fixed320", arm=r.arm, profile=r.profile, role=role, step=u, path=path, cap=cap))
        if r.long_chain:
            for u in [640, 1280]:
                path = fixed.loc[(fixed.arm == r.arm) & (fixed.step == u), "path"].item()
                records.append(
                    dict(panel="extended", arm=r.arm, profile=r.profile, role="student", step=u, path=path, cap=cap)
                )
    for side in ["justrl", "polaris"]:
        ref = conditions[(conditions.profile == "r1") & (conditions.teacher == side)].iloc[0]
        for role, path in [("initial", ref.student_path), ("teacher", ref.teacher_path)]:
            records.append(dict(panel="matched480", arm=side, profile="r1", role=role, step=0, path=path, cap=32768))
        for u in [144, 192, 480]:
            path = online.loc[online.label == f"r1-{side}-update{u}", "path"].item()
            records.append(
                dict(panel="matched480", arm=side, profile="r1", role="student", step=u, path=path, cap=32768)
            )
    frame = pd.DataFrame(records)
    frame["max_model_len"] = frame.cap + 4096
    frame["answers"] = tasks.answers.sum()
    frame["input_set"] = frame.profile + "/" + frame.cap.astype(str)
    frame["eval_id"] = [f"M{i + 1:03d}" for i in frame.groupby(["profile", "cap", "path"], sort=True).ngroup()]
    frame.to_csv(tables / "triplets.csv", index=False)
    for label, section in [("fixed320", frame[frame.panel == "fixed320"]), ("all", frame)]:
        print(label, len(section), section.eval_id.nunique(), section.eval_id.nunique() * 10283)
    base = Path("../../../..").resolve()
    paths = frame.drop_duplicates("eval_id").copy()
    stats = []
    for v in paths.itertuples():
        cfg = json.loads((base / v.path / "config.json").read_bytes())
        assert cfg["max_position_embeddings"] >= v.max_model_len
        assert (base / v.path / "tokenizer.json").is_file()
        stats.append(int(cfg["max_position_embeddings"]))
    paths["native_context"] = stats
    paths.sort_values("eval_id").to_csv(tables / "candidate_inputs.csv", index=False)
    meta = []
    for side in ("justrl", "polaris"):
        parent = next((base / "MirrorOPD-verl/runs").glob("r1-" + side + "-unweighted*/reuse8"))
        plan_info = json.loads((parent / "setting.json").read_bytes())
        assert plan_info["reuse"] == 16 and plan_info["updates"] == 480
        for u in sorted({0, 160, *plan_info["expected_checkpoint_updates"]}):
            f = parent / f"evaluation-256-64/events/outer-{u:03d}/manifest.json"
            row = json.loads(f.read_bytes())["metadata"]
            assert row["optimizer_steps"] == u
            key = "eval/rkl_256_64/public_"
            meta.append(
                dict(
                    teacher=side,
                    u=u,
                    initial_rkl=row["metrics"][key + "initial/all/question_mean"],
                    teacher_rkl=row["metrics"][key + "teacher/all/question_mean"],
                    source=str(f.relative_to(base)),
                )
            )
    pd.DataFrame(meta).to_csv(tables / "r1_heldout.csv", index=False)


def validate(plan):
    from examples.mirroropd.launchers.eval import _load_suite_payload
    from verl.trainer.evaluation.offline import OfflineGenerationConfig
    from verl.trainer.evaluation.standalone import validate_rows

    audit = []
    for folder in sorted((plan / "profiles").glob("*/*/benchmarks")):
        config = OfflineGenerationConfig(max_model_len=int(folder.parent.name) + 4096)
        for data in sorted(folder.glob("*questions.json")):
            qs, ds, ps = _load_suite_payload(data)
            _, slots = validate_rows([], qs, ds, ps)
            n = len(slots)
            assert all(len(q["prompt_ids"]) <= 4096 for q in qs)
            assert all(v.prompt_limit + v.max_new_tokens <= config.max_model_len for v in ps.values())
            assert n == sum(ds[q["dataset"]].n for q in qs)
            audit.append(
                dict(
                    profile=folder.parents[1].name, context=config.max_model_len, file=data.name, questions=len(qs), n=n
                )
            )
    assert len(audit) == 28
    pd.DataFrame(audit).to_csv(plan / "loader_check.csv", index=False)
    print("Validated", len(audit), "question sets without inference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    build(args.plan, args.tables)
    if args.validate:
        validate(args.plan)
