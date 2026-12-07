"""Independent CPU checkpoint readouts for the anomalous Qwen forward run."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .qwen_early_alignment import write


def prepare(root):
    from examples.mirroropd.launchers import checkpoint_accuracy as evaluation

    manifest = json.loads((root / "checkpoint-manifest.json").read_text())
    for item in manifest["checkpoints"]:
        if item["update"] not in (16, 32, 64):
            continue
        target = Path(manifest["output"]) / "checkpoints" / item["label"]
        if not (target / "evaluation.json").exists():
            evaluation.prepare(
                target, Path(item["checkpoint"]), item["update"], item["label"], Path(manifest["dataset_root"])
            )
        source = json.loads((target / "source.json").read_text())
        if source["optimizer_update"] != item["update"] or source["checkpoint"] != item["checkpoint"]:
            raise ValueError("Export identity differs")


def worker(root, *, threads=8):
    import torch

    from examples.mirroropd.research.backends.hf_models import load

    torch.set_num_threads(threads)
    output = root / "forensics"
    output.mkdir(exist_ok=True)
    bound = Path(json.loads((root / "comparison-plan.json").read_text())["fixed_histories"])
    original = json.loads((bound / "plan.json").read_text())
    histories = pd.read_parquet(bound / "histories.parquet")
    # Deterministic question sample, independent of observed deterioration.
    rows = histories.sort_values("id").groupby("bank", group_keys=False).head(8).to_dict("records")
    for row in rows:
        row["prompt_ids"] = list(row["prompt_ids"])
        row["response_ids"] = list(row["response_ids"][:100])
    write(
        output / "cohort.json",
        dict(
            ids=[r["id"] for r in rows],
            selection="first8 sorted question IDs per bank, independent of change; first100 response tokens",
            execution="CPU FP32 parameters, eager attention, FP32 logits, direct log_softmax formulas",
            caveat="CPU readouts are compared with their own initial; not numerically identical to BF16 GPU scoring",
        ),
    )

    def logits(model, row):
        ids = row["prompt_ids"] + row["response_ids"][:-1]
        hs = model.get_decoder()(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state
        return hs[0, len(row["prompt_ids"]) - 1 :] @ model.get_output_embeddings().weight.T

    teacher_path = output / "teacher-logprobs.pt"
    if teacher_path.exists():
        teacher_lp = torch.load(teacher_path, weights_only=True)
    else:
        teacher = load(path=original["teacher"], device="cpu", attention="eager")
        with torch.inference_mode():
            teacher_lp = {r["id"]: logits(teacher, r).log_softmax(-1) for r in rows}
        torch.save(teacher_lp, teacher_path)
        del teacher
        gc.collect()
    manifest = json.loads((root / "checkpoint-manifest.json").read_text())
    models = [("Initial", 0, original["initial"])]
    for update in (16, 32, 64):
        item = next(x for x in manifest["checkpoints"] if x["update"] == update)
        models.append(("Forward Full", update, str(Path(manifest["output"]) / "checkpoints" / item["label"] / "model")))
        models.append(
            (
                "Reverse Full",
                update,
                str(
                    bound.parent
                    / f"prefix-budget-followup-20261201/qwen50-evaluations/checkpoints/qwen4bi-full-u{update:03d}/model"
                ),
            )
        )
    for label, update, path in models:
        destination = output / f"{label.replace(' ', '-')}-u{update:03d}.parquet"
        fixture = destination.with_suffix(".pt")
        if destination.exists() and fixture.exists():
            continue
        model = load(path=path, device="cpu", attention="eager")
        records = []
        fixtures = []
        started = time.time()
        with torch.inference_mode():
            for index, row in enumerate(rows):
                lp = logits(model, row).log_softmax(-1)
                lq = teacher_lp[row["id"]]
                p, q = lp.exp(), lq.exp()
                lm = torch.logaddexp(lp, lq) - np.log(2)
                rkl = (p * (lp - lq)).sum(-1)
                fkl = (q * (lq - lp)).sum(-1)
                tv = (p - q).abs().sum(-1) / 2
                js = (p * (lp - lm) + q * (lq - lm)).sum(-1) / 2
                values = dict(
                    rkl=rkl,
                    fkl=fkl,
                    tv=tv,
                    js=js,
                    student_entropy=-(p * lp).sum(-1),
                    teacher_entropy=-(q * lq).sum(-1),
                    student_max=p.max(-1).values,
                    teacher_max=q.max(-1).values,
                    student_top=lp.argmax(-1),
                    teacher_top=lq.argmax(-1),
                    teacher_top_student_prob=p.gather(-1, lq.argmax(-1)[:, None])[:, 0],
                    student_top_teacher_prob=q.gather(-1, lp.argmax(-1)[:, None])[:, 0],
                    reverse_gradient_l1=(p * (lp - lq - rkl[:, None])).abs().sum(-1),
                    forward_gradient_l1=2 * tv,
                    low_teacher_mass=(p * (q < 1e-4)).sum(-1),
                    low_teacher_rkl=(p * (lp - lq) * (q < 1e-4)).sum(-1),
                    supported_student_mass=(p * (q >= 0.1)).sum(-1),
                )
                top_p, top_ids = p.topk(5, dim=-1)
                indices = torch.tensor([0, 9, 99])
                fixtures.append(
                    dict(
                        id=row["id"],
                        positions=indices + 1,
                        student_lp=lp[indices].clone(),
                        teacher_lp=lq[indices].clone(),
                    )
                )
                for position in range(len(lp)):
                    record = dict(
                        method=label,
                        update=update,
                        id=row["id"],
                        bank=row["bank"],
                        dataset=row["dataset"],
                        position=position + 1,
                        response_id=int(row["response_ids"][position]),
                    )
                    record.update({k: v[position].item() for k, v in values.items()})
                    record["top_ids"] = top_ids[position].tolist()
                    record["top_probabilities"] = top_p[position].tolist()
                    records.append(record)
                write(
                    output / "progress.json",
                    dict(method=label, update=update, rows=index + 1, total=len(rows), seconds=time.time() - started),
                )
        pd.DataFrame(records).to_parquet(destination, index=False)
        torch.save(fixtures, fixture)
        del model
        gc.collect()
    write(output / "complete.json", dict(time=time.time(), models=models, questions=len(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("action", choices=("prepare", "worker", "all", "gpu-audit", "reference-audit"))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action in ("prepare", "all"):
        prepare(root)
    if args.action in ("worker", "all"):
        worker(root, threads=args.threads)
    if args.action == "gpu-audit":
        gpu_audit(root)
    if args.action == "reference-audit":
        gpu_audit(root, device="cpu")


def gpu_audit(root, *, device="cuda"):
    """Check the production kernel against independent FP64 on actual peaked distributions."""
    import torch

    from verl.trainer.distillation.forward_vocab import forward_rows, full_forward_kl_result

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    fused = device == "cuda"
    if not (root / "forensics/complete.json").exists():
        raise RuntimeError("Independent CPU fixtures are incomplete")
    records = []
    for path in sorted((root / "forensics").glob("*-u*.pt")):
        fixtures = torch.load(path, weights_only=True)
        for fixture in fixtures:
            z, t = fixture["student_lp"].to(device), fixture["teacher_lp"].to(device)
            lp, lq = z.double().log_softmax(-1), t.double().log_softmax(-1)
            reference = (lq.exp() * (lq - lp)).sum(-1)
            gradient = lp.exp() - lq.exp()
            for offset in (0.0, 1024.0):
                # Recompute reference after FP32 offset rounding.
                zz, tt = z + offset, t - offset
                llp, llq = zz.double().log_softmax(-1), tt.double().log_softmax(-1)
                expected = (llq.exp() * (llq - llp)).sum(-1)
                expected_gradient = llp.exp() - llq.exp()
                actual = forward_rows(zz, tt, fused=fused)
                torch.testing.assert_close(actual[0].double(), expected, atol=2e-6, rtol=5e-5)
                torch.testing.assert_close(actual[1].double(), expected_gradient, atol=2e-6, rtol=5e-5)
                records.append(
                    dict(
                        state=path.stem,
                        id=fixture["id"],
                        offset=offset,
                        loss_max_error=(actual[0].double() - expected).abs().max().item(),
                        gradient_max_error=(actual[1].double() - expected_gradient).abs().max().item(),
                    )
                )
            # A factorization reproducing these distributions also exercises hidden/head VJP.
            h = torch.eye(len(z), device=device, requires_grad=True)
            w = z.T.contiguous().detach().requires_grad_()
            result = full_forward_kl_result(
                h, w, h.detach(), t.T.contiguous(), backend="precompute_fused" if fused else "precompute", token_chunk=2
            )
            result.loss_sum.backward()
            torch.testing.assert_close(result.loss_sum.double(), reference.sum(), atol=1e-5, rtol=5e-5)
            torch.testing.assert_close(w.grad.double(), gradient.T, atol=2e-6, rtol=5e-5)
            hidden_reference = gradient @ w.detach().double()
            hidden_error = (h.grad.double() - hidden_reference).abs()
            # Long FP32 dot products can cancel; scale by the sum of absolute
            # products rather than by a nearly zero signed reference output.
            product_scale = gradient.abs() @ w.detach().double().abs()
            scaled_error = hidden_error / product_scale.clamp_min(1e-10)
            if scaled_error.max().item() > 5e-4:
                raise AssertionError(f"Hidden VJP backward error: {scaled_error.max().item()}")
            records[-1].update(
                hidden_vjp_max_error=hidden_error.max().item(), hidden_vjp_scaled_error=scaled_error.max().item()
            )
    write(
        root / f"forensics/{'gpu' if fused else 'reference'}-audit.json",
        dict(
            state="passed",
            checks=records,
            caveat="Actual CPU-FP32 history distributions; factorized head VJP, not full FSDP/Adam training replay",
        ),
    )


if __name__ == "__main__":
    main()
