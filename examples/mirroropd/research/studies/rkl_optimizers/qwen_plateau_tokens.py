"""CPU-only token and direct output-projection gradient audit of the B256 run."""

import argparse
import gc
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
TRAIN = ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204"
EVAL = TRAIN.with_name(TRAIN.name + "-evaluations")
OUT = ROOT / "runs/qwen-b256-plateau-cpu"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def lexical(text):
    if not text.strip():
        return "space"
    if re.fullmatch(r"\s*[\d.,]+\s*", text):
        return "number"
    if any(c in text for c in "=+-*/^<>\\{}[]()∑√"):
        return "math_or_structure"
    if re.fullmatch(r"\W+", text):
        return "punctuation"
    return "text"


def prepare(span=False):
    import yaml

    from verl.trainer.evaluation.artifacts import ArtifactStore
    from verl.trainer.evaluation.trajectory import load_trajectories, trajectory_index

    config = yaml.safe_load((TRAIN / "qwen4bi-rkl-full-b256-r16/config.yaml").read_text())
    panel = pd.read_parquet(TRAIN / "qwen4bi-rkl-full-b256-r16/evaluation-256-64/events/outer-000/rkl.parquet")
    selected = panel[panel.tokens >= 100].sort_values("id").groupby("bank", group_keys=False).head(4)
    bootstrap = Path(config["trainer"]["evaluation"]["bootstrap"])
    refs = []
    for bank, child in (("public_initial", "initial"), ("public_teacher", "teacher")):
        refs.extend(
            r for r in trajectory_index(ArtifactStore(bootstrap / child), bank=bank) if r["id"] in set(selected.id)
        )
    rows = load_trajectories(refs)
    if {r["id"] for r in rows} != set(selected.id) or len(rows) != 8:
        raise ValueError("Incomplete fixed-bank cohort")
    old_root = ROOT / "runs/qwen-early-alignment-20261203"
    old_plan = json.loads((old_root / "plan.json").read_text())
    old = pd.read_parquet(old_root / "histories.parquet").set_index("id")
    prepared = []
    for r in sorted(rows, key=lambda r: r["id"]):
        previous = old.loc[r["id"]]
        if list(previous.prompt_ids) != r["prompt_ids"] or list(previous.response_ids[:100]) != r["response_ids"][:100]:
            raise ValueError("Cached teacher histories do not match current histories")
        if len(r["response_ids"]) != int(selected.set_index("id").loc[r["id"], "tokens"]) or not all(
            r["response_mask"]
        ):
            raise ValueError("Fixed history mask/length mismatch")
        prepared_row = {k: r[k] for k in ("id", "source_id", "bank", "dataset", "prompt_ids")} | {
            "full_length": len(r["response_ids"]),
            "response_ids": r["response_ids"][:100],
        }
        if span:
            n = len(r["response_ids"])
            bins = ((2 * np.arange(n) + 1) * 10) // (2 * n)
            rng = np.random.default_rng(int(hashlib.sha256(r["id"].encode()).hexdigest()[:16], 16))
            positions = sorted(
                np.concatenate([rng.choice(np.flatnonzero(bins == k), 10, replace=False) for k in range(10)]).tolist()
            )
            prepared_row.update(
                response_ids=r["response_ids"][: positions[-1] + 1],
                positions=positions,
                sample_weights=[float(np.count_nonzero(bins == bins[p]) / (10 * n)) for p in positions],
            )
        prepared.append(prepared_row)
    teacher = config["distillation"]["teacher_models"]["teacher_model"]["model_path"]
    if Path(teacher).resolve() != Path(old_plan["teacher"]).resolve():
        raise ValueError("Teacher changed")
    models = [{"arm": "initial", "update": 0, "path": config["actor_rollout_ref"]["model"]["path"]}]
    for arm in ("rkl", "fkl"):
        for u in (160, 960):
            c = EVAL / f"checkpoints/qwen4bi-{arm}-full-b256-r16-u{u:03d}/evaluation.json"
            model = json.loads(c.read_text())["model"]
            models.append(
                {"arm": arm, "update": u, "path": model["path"], "evaluation_model_identity": model["identity"]}
            )
    plan = {
        "selection": "first4 sorted fixed history IDs per bank with >=100 response tokens; first100 only",
        "history_scope": "8 of 320 fixed histories, 800 short-prefix positions; not full-population token attribution",
        "execution": "CPU FP32 model weights and eager attention; FP32 logits renormalized in FP64",
        "teacher": teacher,
        "teacher_cache": str(ROOT / "runs/qwen-forward-kl-full-160u-20261203/forensics/teacher-logprobs.pt"),
        "models": models,
        "histories": prepared,
        "not_measured": "full-model per-token Jacobians, actual Adam update projections, response positions >100",
    }
    if span:
        plan.update(
            selection=(
                "first4 sorted fixed history IDs per bank; 10 random positions without replacement "
                "in each full-response decile; fixed ID-derived seeds"
            ),
            history_scope=(
                "8 of 320 fixed histories; 800 positions spanning full responses; weighted within each history"
            ),
            execution="CPU FP32 weights, SDPA attention, FP32 logits renormalized in FP64",
            teacher_cache=str(OUT / "teacher-logprobs.pt"),
            not_measured=(
                "full-model per-token Jacobians and actual Adam update projections; unselected questions and positions"
            ),
        )
    if (OUT / "plan.json").exists() and json.loads((OUT / "plan.json").read_text()) != plan:
        raise ValueError("Existing diagnostic plan differs; preserve prior outputs")
    write(OUT / "plan.json", plan)
    return plan


def check_gradients():
    import torch

    z = torch.tensor([2.0, -1.0, 0.5, -4.0], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([0.1, 0.3, 0.5, 0.1], dtype=torch.float64)
    lp = z.log_softmax(0)
    p = lp.exp()
    r = (p * (lp - q.log())).sum()
    f = (q * (q.log() - lp)).sum()
    gr = torch.autograd.grad(r, z, retain_graph=True)[0]
    gf = torch.autograd.grad(f, z)[0]
    assert torch.allclose(gr, p * (lp - q.log() - r), atol=1e-12)
    assert torch.allclose(gf, p - q, atol=1e-12)
    h = torch.arange(15, dtype=torch.float64).reshape(3, 5) / 10
    g = torch.arange(12, dtype=torch.float64).reshape(3, 4) / 7
    direct = (g[:, :, None] * h[:, None, :]).reshape(3, -1)
    assert torch.allclose(direct @ direct.T, (g @ g.T) * (h @ h.T), atol=1e-12)


def selected_hidden(model, row):
    import torch

    ids = row["prompt_ids"] + row["response_ids"][:-1]
    hs = model.get_decoder()(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[
        0, len(row["prompt_ids"]) - 1 :
    ]
    return hs[row.get("positions", list(range(100)))]


def worker(threads, span=False):
    import torch
    from transformers import AutoTokenizer

    from examples.mirroropd.research.backends.hf_models import load

    if torch.cuda.is_available():
        raise RuntimeError("Launch with CUDA_VISIBLE_DEVICES='' to bind this audit to CPU")
    torch.set_num_threads(threads)
    check_gradients()
    plan = prepare(span)
    if span and not Path(plan["teacher_cache"]).exists():
        print("loading span teacher", flush=True)
        teacher = load(path=plan["teacher"], device="cpu", attention="sdpa")
        cached = {}
        with torch.inference_mode():
            for ri, row in enumerate(plan["histories"]):
                cached[row["id"]] = (
                    selected_hidden(teacher, row) @ teacher.get_output_embeddings().weight.T
                ).log_softmax(-1)
                print("span teacher history", ri + 1, flush=True)
        torch.save(cached, plan["teacher_cache"])
        del teacher, cached
        gc.collect()
    teacher_cache = torch.load(plan["teacher_cache"], map_location="cpu", weights_only=True)
    tokenizer = AutoTokenizer.from_pretrained(plan["models"][0]["path"], local_files_only=True)
    cache_digest = hashlib.sha256(Path(plan["teacher_cache"]).read_bytes()).hexdigest()
    write(
        OUT / "provenance.json",
        {
            "teacher_cache_sha256": cache_digest,
            "plan_sha256": hashlib.sha256((OUT / "plan.json").read_bytes()).hexdigest(),
        },
    )
    for spec in plan["models"]:
        name = f"{spec['arm']}-u{spec['update']:03d}"
        destination = OUT / f"{name}.parquet"
        if destination.exists() and (OUT / f"{name}-complete.json").exists():
            continue
        started = time.time()
        print("loading", name, flush=True)
        model = load(path=spec["path"], device="cpu", attention="sdpa" if span else "eager")
        weight = model.get_output_embeddings().weight
        records, gram_payload = [], {}
        gradients = {b: {k: [] for k in ("r", "f", "h")} for b in ("public_initial", "public_teacher")}
        for ri, row in enumerate(plan["histories"]):
            with torch.inference_mode():
                hs = selected_hidden(model, row)
                lp = (hs @ weight.T).double().log_softmax(-1)
                lq = teacher_cache[row["id"]].double().log_softmax(-1)
                if lp.shape != lq.shape or lp.shape[0] != 100:
                    raise ValueError("Cached teacher vocabulary/position mismatch")
                p, q = lp.exp(), lq.exp()
                rt, ft = p * (lp - lq), q * (lq - lp)
                r, f = rt.sum(-1), ft.sum(-1)
                gr, gf = p * (lp - lq - r[:, None]), p - q
                if gr.sum(-1).abs().max() > 1e-10 or gf.sum(-1).abs().max() > 1e-10 or min(r.min(), f.min()) < -1e-9:
                    raise ValueError("Gradient sum or KL validity check failed")
                gradients[row["bank"]]["r"].append(gr)
                gradients[row["bank"]]["f"].append(gf)
                gradients[row["bank"]]["h"].append(hs.double())
                for pos in range(100):
                    coordinate = row.get("positions", list(range(100)))[pos]
                    action = row["response_ids"][coordinate]
                    candidate_ids = set()
                    for values in (p[pos], q[pos], rt[pos], ft[pos], gr[pos].abs(), gf[pos].abs()):
                        candidate_ids.update(values.topk(2).indices.tolist())
                    candidates = [
                        {
                            "id": v,
                            "text": tokenizer.decode([v]),
                            "p": p[pos, v].item(),
                            "q": q[pos, v].item(),
                            "r_term": rt[pos, v].item(),
                            "f_term": ft[pos, v].item(),
                            "r_gradient": gr[pos, v].item(),
                            "f_gradient": gf[pos, v].item(),
                        }
                        for v in sorted(candidate_ids)
                    ]
                    support = []
                    for lower, upper in ((0.1, 1.01), (0.01, 0.1), (0.0001, 0.01), (0, 0.0001)):
                        mask = (q[pos] >= lower) & (q[pos] < upper)
                        support.append(
                            {
                                "lower": lower,
                                "upper": upper,
                                "r_signed": rt[pos][mask].sum().item(),
                                "f_signed": ft[pos][mask].sum().item(),
                                "r_l1": gr[pos][mask].abs().sum().item(),
                                "f_l1": gf[pos][mask].abs().sum().item(),
                            }
                        )
                    rec = {k: row[k] for k in ("id", "source_id", "bank", "dataset", "full_length")}
                    rec.update(
                        arm=spec["arm"],
                        update=spec["update"],
                        position=coordinate + 1,
                        sample_weight=row.get("sample_weights", [0.01] * 100)[pos],
                        action_id=action,
                        action_text=tokenizer.decode([action]),
                        lexical=lexical(tokenizer.decode([action])),
                        rkl=r[pos].item(),
                        fkl=f[pos].item(),
                        r_l1=gr[pos].abs().sum().item(),
                        f_l1=gf[pos].abs().sum().item(),
                        r_l2=gr[pos].norm().item(),
                        f_l2=gf[pos].norm().item(),
                        student_top=p[pos].argmax().item(),
                        teacher_top=q[pos].argmax().item(),
                        student_max=p[pos].max().item(),
                        student_at_teacher_top=p[pos, q[pos].argmax()].item(),
                        teacher_at_student_top=q[pos, p[pos].argmax()].item(),
                        candidates=json.dumps(candidates, ensure_ascii=False),
                        support=json.dumps(support),
                    )
                    records.append(rec)
            write(
                OUT / "progress.json",
                {"model": name, "histories": ri + 1, "total": 8, "seconds": time.time() - started},
            )
            print(name, "history", ri + 1, "seconds", round(time.time() - started, 1), flush=True)
        del model, weight, hs, lp, lq, p, q, rt, ft, gr, gf
        gc.collect()
        # Direct output projection component with hidden vectors held fixed:
        # <g_i h_i^T, g_j h_j^T> = <g_i,g_j><h_i,h_j>.
        for bank, values in gradients.items():
            h = torch.cat(values["h"])
            for direction in ("r", "f"):
                g = torch.cat(values[direction])
                gram_payload[f"{bank}_{direction}"] = ((g @ g.T) * (h @ h.T)).numpy()
                del g
        np.savez_compressed(OUT / f"{name}-head-gram.npz", **gram_payload)
        pd.DataFrame(records).to_parquet(destination, index=False)
        write(
            OUT / f"{name}-complete.json",
            {
                "rows": len(records),
                "seconds": time.time() - started,
                "parquet_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            },
        )
        del gradients, records, gram_payload
        gc.collect()
    write(
        OUT / "complete.json",
        {
            "models": len(plan["models"]),
            "positions_per_model": 800,
            "device": "cpu",
            "training": False,
            "generation": False,
        },
    )


def main():
    global OUT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--span", action="store_true")
    args = parser.parse_args()
    if args.span:
        OUT = OUT.with_name(OUT.name + "-span")
    worker(args.threads, args.span)


if __name__ == "__main__":
    main()
