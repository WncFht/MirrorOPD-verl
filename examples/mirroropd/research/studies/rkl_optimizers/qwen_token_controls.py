# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check native forwards, fused gradients, and prompt-template sensitivity on audit cases."""

import gc
import json

import pandas as pd

from ..reuse_budget.prefix_alignment_report import ROOT
from .qwen_early_alignment import write
from .qwen_token_probe import RUN as PROBE
from .qwen_token_probe import SOURCE

RUN = ROOT / "runs/qwen-early-token-controls-20261203/retry1"


def worker():
    import torch
    from transformers import AutoTokenizer

    from examples.mirroropd.research.backends.hf_models import hidden, load
    from verl.trainer.distillation.full_vocab_triton import difference, weighted_rows
    from verl.utils.linear import project

    plan = json.loads((PROBE / "plan.json").read_text())
    histories = pd.read_parquet(SOURCE / "histories.parquet").set_index("id")
    tokenizer = AutoTokenizer.from_pretrained(plan["initial"], local_files_only=True)
    teacher_tokenizer = AutoTokenizer.from_pretrained(plan["teacher"], local_files_only=True)
    rows = []
    for c in plan["cases"]:
        r = histories.loc[c["id"]]
        prompt = tokenizer.decode(r.prompt_ids)
        text = prompt.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
        native_text = teacher_tokenizer.apply_chat_template(
            [dict(role="user", content=text)], tokenize=False, add_generation_prompt=True
        )
        native = teacher_tokenizer.encode(native_text, add_special_tokens=False)
        for name, pids in [("original", r.prompt_ids.tolist()), ("teacher_native", native)]:
            rows.append(
                dict(**c, template=name, prompt_ids=pids, response_ids=r.response_ids[: c["position"]].tolist())
            )
    outputs = {}
    checks = []
    for role, path in [("teacher", plan["teacher"]), ("student", plan["checkpoint"])]:
        model = load(path=path)
        with torch.inference_mode():
            for ri, r in enumerate(rows):
                h = hidden(model, [r], pad_id=151643)[-1:]
                z = project(h, model.get_output_embeddings().weight)
                outputs[(role, ri)] = z.cpu()
                if r["template"] == "original":
                    ids = torch.tensor([r["prompt_ids"] + r["response_ids"][:-1]], device="cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        direct = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1:].float()
                    p = z.double().softmax(-1)
                    q = direct.double().softmax(-1)
                    checks.append(
                        dict(
                            id=r["id"],
                            position=r["position"],
                            role=role,
                            top1_equal=(p.argmax() == q.argmax()).item(),
                            max_probability_error=(p - q).abs().max().item(),
                            centered_logit_error=((z - z.max()) - (direct - direct.max())).abs().max().item(),
                        )
                    )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    records = []
    for ri, r in enumerate(rows):
        zs = outputs[("student", ri)].cuda()
        zt = outputs[("teacher", ri)].cuda()
        lp, lq = zs.double().log_softmax(-1), zt.double().log_softmax(-1)
        p, q = lp.exp(), lq.exp()
        delta = lp - lq[:, : p.shape[-1]]
        kl = (p * delta).sum(-1)
        gradient = p * (delta - kl[:, None])
        value, dz, _ = weighted_rows(zs, difference(zs, zt), torch.float32)
        records.append(
            dict(
                id=r["id"],
                position=r["position"],
                template=r["template"],
                role=r["role"],
                rkl=kl.item(),
                teacher_entropy=-(q * lq).sum().item(),
                student_entropy=-(p * lp).sum().item(),
                student_top_id=lp.argmax().item(),
                teacher_top_id=lq.argmax().item(),
                fused_value_error=abs(value.item() - kl.item()),
                fused_gradient_max_error=(dz - gradient).abs().max().item(),
                prompt_tail=tokenizer.decode(r["prompt_ids"][-25:]),
            )
        )
    pd.DataFrame(records).to_parquet(RUN / "templates.parquet", index=False)
    write(RUN / "native-forward-checks.json", checks)
    write(RUN / "complete.json", dict(rows=len(rows), cases=len(plan["cases"])))


if __name__ == "__main__":
    worker()
