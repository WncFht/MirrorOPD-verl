"""Qwen Full FKL/RKL, batch256 reuse16, 60 outers and 960 applied updates."""

import argparse
import hashlib
import time
from pathlib import Path

from omegaconf import OmegaConf

from . import qwen_kl_outer as campaign

MODULE = "examples.mirroropd.research.studies.rkl_optimizers.qwen_kl_batch256"


def configure():
    campaign.MODULE = MODULE
    campaign.BATCH = 256
    campaign.UPDATES = 960
    campaign.ARMS = (
        ("qwen4bi-rkl-full-b256-r16", "mirror", 1e-6),
        ("qwen4bi-fkl-full-b256-r16", "full_forward_kl", 1e-6),
    )


def prepare(args):
    import pyarrow.parquet as pq

    config = OmegaConf.load(args.baseline / "config.yaml")
    paths = [Path(path) for path in config.data.train_files]
    rows = sum(pq.ParquetFile(path).metadata.num_rows for path in paths)
    if rows < 15360:
        raise ValueError("Not enough raw training examples for 60 complete outers")
    campaign.prepare(args.root, args.baseline, args.source, args.repository)
    plan = campaign.read(args.root / "campaign-plan.json")
    plan.update(
        after_jobs=args.after_job,
        question="Matched full-vocabulary reverse versus forward KL over nearly one DAPO epoch",
        raw_training_rows=rows,
        train_data=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
        outers=60,
        generated_trajectories_per_arm=15360,
        full_batches_per_epoch_before_prompt_filter=rows // 256,
        remainder_before_prompt_filter=rows % 256,
        optimizer_mini_batch=256,
        reuse=16,
        save_every_applied_updates=16,
        model_snapshots_per_arm=60,
        filtered_sample_requirement=15360,
        data_passes=1,
        tracking="SwanLab online",
    )
    for name in ("campaign-plan.json", "weight-sweep-plan.json"):
        campaign.atomic(args.root / name, plan)
    policy = campaign.read(args.root / "automation-policy.json")
    policy["instructions"] = policy["instructions"].replace(
        "Qwen FKL/RKL learning-rate control and its 30 checkpoint evaluations",
        "Qwen batch256 reuse16 Full RKL/FKL at lr1e-6, 60 outer/960 updates per arm and 120 checkpoint evaluations",
    )
    campaign.atomic(args.root / "automation-policy.json", policy)


def wait_prior(root):
    from gpu_guard.scheduler import job_status

    for job in campaign.read(root / "campaign-plan.json")["after_jobs"]:
        while True:
            state = job_status(job)
            if state["state"] not in {"running", "queued", "waiting"}:
                if state["state"] != "complete" or not state["occupancy_restored"]:
                    receipt_path = root / "prior-job-reconciliation.json"
                    receipt = campaign.read(receipt_path) if receipt_path.exists() else {}
                    if receipt.get("prior_job") != job:
                        raise RuntimeError(f"Prior owned job {job} needs reconciliation before starting")
                    replacement = job_status(receipt["replacement_evaluation_job"])
                    evaluation_root = Path(receipt["evaluation_root"])
                    snapshot = campaign.read(evaluation_root / "inspection-latest.json")
                    progress = snapshot["progress"]
                    if (
                        replacement["state"] != "complete"
                        or not replacement["occupancy_restored"]
                        or snapshot["job"] != receipt["replacement_evaluation_job"]
                        or snapshot["server_uid"] != receipt["server_uid"]
                        or snapshot["state"] != "terminal"
                        or len(progress) != receipt["expected_checkpoints"]
                        or not all(v["complete"] and v["responses"] == v["scores"] for v in progress.values())
                    ):
                        raise RuntimeError(f"Prior job {job} reconciliation is incomplete; preserve queued work")
                break
            time.sleep(30)
    campaign.atomic(root / "prior-job-gate.json", dict(state="complete", time=time.time()))


def run_arm(root, arm):
    from transformers import AutoTokenizer

    from verl.trainer.ppo.utils import create_rl_dataset

    config = OmegaConf.load(root / arm / "config.yaml")
    tokenizer = AutoTokenizer.from_pretrained(config.actor_rollout_ref.model.path, trust_remote_code=False)
    dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, None, is_train=True, max_samples=-1)
    if len(dataset) // 256 < 60:
        raise ValueError("Filtered DAPO has fewer than 60 complete batches; refuse partial epoch")
    campaign.atomic(
        root / arm / "dataset-coverage.json", dict(filtered_rows=len(dataset), full_batches=len(dataset) // 256)
    )
    del dataset, tokenizer
    campaign.run_arm(root, arm)


def main():
    configure()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("action", choices=["prepare", "submit", "wait-prior", "preflight", "run-arm", "handoff"])
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--after-job", type=int, action="append", default=[])
    parser.add_argument("--arm")
    args = parser.parse_args()
    args.root = args.root.resolve()
    for key in ("baseline", "source", "repository"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    if args.action == "prepare":
        prepare(args)
    elif args.action == "wait-prior":
        wait_prior(args.root)
    elif args.action == "run-arm":
        run_arm(args.root, args.arm)
    else:
        {"submit": campaign.submit, "preflight": campaign.preflight, "handoff": campaign.handoff}[args.action](
            args.root
        )


if __name__ == "__main__":
    main()
