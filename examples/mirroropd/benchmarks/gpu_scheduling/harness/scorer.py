# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen model residency, teacher supervision and per-owner scoring KV.

Collective order belongs to the caller; this object never drives the decoder,
launches an actor or decides the rollout stopping rule.
"""

import gc
import os
import time

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from verl.trainer.distillation.hidden import FrozenTeacherHead
from verl.trainer.distillation.prefix_budget import PrefixBudgetState
from verl.trainer.distillation.prefix_statistics import PrefixStatisticsCollector
from verl.utils.fsdp_utils import load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from verl.utils.linear import project


class Scorer:
    def __init__(self, args, rank, lock, stage):
        from transformers import AutoModel

        self.rank, self.lock, self.stage = rank, lock, stage
        self.models, self.caches, self.labels = {}, {}, {}
        self.budgets = {}
        self.student = AutoModel.from_pretrained(
            args.student, local_files_only=True, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        ).eval()
        self.student.requires_grad_(False)
        self.student_head = FrozenTeacherHead(args.student)
        self.teacher = None
        self.teacher_head = None
        self.current = None

    def configure(self, command):
        from transformers import AutoModel

        parallel = command.get("teacher_parallel", "fsdp")
        key = (command["teacher"], tuple(command["teacher_ranks"]), parallel)
        teacher_ranks = command["teacher_ranks"]
        if key not in self.models:
            mesh = DeviceMesh("cuda", teacher_ranks, mesh_dim_names=("tp" if parallel == "tp" else "dp",))
            if self.rank in teacher_ranks:
                options = dict(tp_plan="auto", device_mesh=mesh) if parallel == "tp" else {}
                # HF's explicit-mesh TP loader still indexes LOCAL_RANK.
                # Every laboratory process intentionally sees one CUDA GPU.
                os.environ["LOCAL_RANK"] = "0"
                model = AutoModel.from_pretrained(
                    command["teacher"],
                    local_files_only=True,
                    dtype=torch.bfloat16,
                    attn_implementation="flash_attention_2",
                    **options,
                ).eval()
                os.environ.pop("LOCAL_RANK", None)
                model.requires_grad_(False)
                # Engines are asleep during cold construction. A full BF16 30B
                # fits the 80GiB laboratory card; forward placement is sharded.
                if parallel != "tp":
                    model.cuda()
                    if parallel == "fsdp":
                        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
                        for layer in model.layers:
                            fully_shard(layer, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
                        fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
                    elif parallel != "replica":
                        raise ValueError(f"Unknown teacher parallel mode: {parallel}")
                offload_fsdp_model_to_cpu(model)
                self.models[key] = (model, FrozenTeacherHead(command["teacher"]))
            else:
                self.models[key] = (None, None)
        self.teacher, self.teacher_head = self.models[key]
        if command.get("offload_policy") in ("cpu_mirror", "cpu_alias") and self.teacher is not None:
            from examples.mirroropd.benchmarks.gpu_scheduling.harness.frozen import FrozenCPUImage

            if not hasattr(self.teacher, "_benchmark_cpu_image"):
                self.teacher._benchmark_cpu_image = FrozenCPUImage(self.teacher)
        self.current = command
        self.tp_follower = parallel == "tp" and self.rank != teacher_ranks[0]

    def unload(self):
        self.caches.clear()
        self.budgets.clear()
        if self.teacher is not None:
            if hasattr(self.teacher, "reshard"):
                self.teacher.reshard()
            if self.current.get("offload_policy") == "cpu_alias":
                self.teacher._benchmark_cpu_image.restore_alias(self.teacher)
            elif self.current.get("offload_policy") == "cpu_mirror":
                self.teacher._benchmark_cpu_image.restore(self.teacher)
            else:
                offload_fsdp_model_to_cpu(self.teacher)
        self.student.cpu()
        self.student_head.release()
        if self.teacher_head is not None:
            self.teacher_head.release()
        gc.collect()
        torch.cuda.empty_cache()

    def load(self):
        if self.teacher is not None:
            load_fsdp_model_to_gpu(self.teacher)
            if self.current.get("stats_mode") != "labels" and not self.tp_follower:
                if not self.current.get("reuse_decoder_hidden"):
                    self.student.cuda()
                self.student_head.get(torch.device("cuda", torch.cuda.current_device()), torch.bfloat16)
                self.teacher_head.get(torch.device("cuda", torch.cuda.current_device()), torch.bfloat16)

    @torch.no_grad()
    def statistics(self, hs, ht, actions):
        from verl.trainer.distillation.full_vocab_triton import difference, fused_rows, weighted_rows
        from verl.trainer.distillation.prefix_statistics import paired_statistics

        direct = self.current.get("statistics_impl") == "direct"
        outputs = []
        # RKL is an offline/diagnostic signal.  The online prefix decision only
        # needs the paired rows (H, a, b, delta and sampling variance).  Keeping
        # this switch explicit prevents an accidental full-vocabulary reduction
        # from becoming part of the chunk-stop critical path.
        compute_rkl = self.current.get("compute_rkl", True)
        rkl_impl = self.current.get("rkl_impl", "fused")
        if rkl_impl not in ("fused", "separate"):
            raise ValueError("rkl_impl must be fused or separate")
        fused_rkl = compute_rkl and not direct and rkl_impl == "fused"
        collector = PrefixStatisticsCollector(actions, compute_rkl=fused_rkl)
        rkl = torch.zeros((), device="cuda", dtype=torch.float64)
        with self.stage("heads_statistics"):
            prior = (self.student_head.weight, self.teacher_head.weight)
            sw = self.student_head.get(torch.device("cuda", torch.cuda.current_device()), torch.bfloat16)
            tw = self.teacher_head.get(torch.device("cuda", torch.cuda.current_device()), torch.bfloat16)
            if any(before is not after for before, after in zip(prior, (sw, tw), strict=True)):
                raise RuntimeError("Scoring must reuse the heads loaded during activation, without repeated H2D")
            for at in range(0, len(actions), 256):
                p = project(hs[at : at + 256], sw)
                q = project(ht[at : at + 256], tw)
                if p.shape[1] < q.shape[1]:
                    # Explicit native union: absent student head rows have zero
                    # probability. Keep the complete teacher normalization and
                    # background; truncating q would change H, b and the budget.
                    padded = torch.nn.functional.pad(p, (0, q.shape[1] - p.shape[1]), value=-torch.inf)
                    if direct:
                        outputs.append(paired_statistics(padded, q, actions[at : at + 256]))
                    else:
                        collector.observe(padded, q)
                    if compute_rkl and not fused_rkl:
                        # The original standalone weighted kernel assumes finite
                        # native student logits. Keep its historical wider-head
                        # control: student support plus FULL teacher normalizer.
                        lp = p.log_softmax(-1)
                        lq = q.log_softmax(-1)[:, : p.shape[1]]
                        rkl += (lp.exp() * (lp - lq)).sum(dtype=torch.float64)
                    continue
                if p.shape[1] > q.shape[1]:
                    raise ValueError("Native statistics require teacher support to cover student")
                if direct:
                    outputs.append(paired_statistics(p, q, actions[at : at + 256]))
                    if compute_rkl:
                        loss, _ = fused_rows(p, q, torch.float32)
                else:
                    collector.observe(p, q)
                    if compute_rkl and not fused_rkl:
                        loss, _, _ = weighted_rows(p, difference(p, q), torch.float32, gradient=False)
                if compute_rkl and not fused_rkl:
                    rkl += loss.sum(dtype=torch.float64)
        values = torch.cat(outputs) if direct and outputs else collector.finish()
        if fused_rkl:
            rkl = collector.rkl.sum(dtype=torch.float64)
        return values, rkl

    def decision(self, row, values):
        """Advance one scorer-owned GPU state; transfer only the chunk decision."""
        if self.current["stats_mode"] == "labels":
            if self.current["budget"] is not None:
                raise ValueError("Signal stopping requires paired statistics")
            return None
        if values.shape != (len(row["response"]) - row["offset"], 8):
            raise ValueError("Stopping statistics/action alignment failure")
        if not torch.isfinite(values).all().item():
            raise ValueError("Invalid score statistics")
        budget = self.current["budget"]
        if budget is None:
            return dict(cumulative=float(values[:, 6].double().clamp_min(0).sum().item()), stopped=False)
        measure = f"{self.current['name']}:{row['id']}"
        state = self.budgets.get(row["id"])
        if state is None:
            state = self.budgets[row["id"]] = PrefixBudgetState(measure=measure, budget=budget, device=values.device)
        state.advance(values, offset=row["offset"], measure=measure)
        window = values[-self.current.get("chunk_rate_window", len(values)) :, 6].double().clamp_min(0)
        scalars = torch.stack((state.totals[0], state.retained_tokens.double(), state.stopped.double(), window.mean()))
        cumulative, retained, stopped, rate = scalars.cpu().tolist()
        return dict(cumulative=cumulative, retained=int(retained), stopped=bool(stopped), positive_delta_rate=rate)

    @torch.no_grad()
    def score(self, command):
        with self.lock, self.stage("paired_score"):
            start = time.time()
            row = command.get("row")
            if row is None:
                # FSDP ranks need identical forward counts. Dummy work is reported,
                # never counted as useful tokens or a real trajectory.
                row = dict(id="padding", prompt=[1, 2], response=[3], offset=0)
            offset = row["offset"]
            response = row["response"]
            cached = self.current["score_cache"] and offset > 0
            previous = self.caches.get(row["id"]) if cached else None
            if cached and (previous is None or previous[0] != offset):
                raise ValueError("Scorer KV owner/offset mismatch")
            if cached:
                sequence = response[offset - 1 : -1]
                begin = 0
            else:
                sequence = row["prompt"] + response[:-1]
                begin = len(row["prompt"]) - 1 + offset
            ids = torch.tensor([sequence], dtype=torch.int64, device="cuda")
            with self.stage("teacher_backbone"):
                teacher = self.teacher(
                    input_ids=ids,
                    use_cache=self.current["score_cache"],
                    past_key_values=previous[1] if cached else None,
                )
            if self.tp_follower:
                if self.current["score_cache"]:
                    self.caches[row["id"]] = (len(response), teacher.past_key_values, None)
                return {}
            if self.current.get("stats_mode") == "labels":
                if self.current["score_cache"]:
                    raise ValueError("Label-only control uses full prefixes without paired scorer KV")
                ht = teacher.last_hidden_state[0, begin:]
                if command.get("row") is not None:
                    self.labels[(row["id"], offset)] = ht.detach().cpu()
                return dict(
                    id=row["id"],
                    offset=offset,
                    values=[],
                    rkl_sum=None,
                    rkl_computed=False,
                    gpu=self.rank,
                    seconds=time.time() - start,
                    started=start,
                    ended=time.time(),
                    forwarded_tokens=len(sequence),
                    useful_tokens=len(ht),
                    label_bytes=ht.numel() * ht.element_size(),
                )
            with self.stage("student_backbone"):
                student = self.student(
                    input_ids=ids,
                    use_cache=self.current["score_cache"],
                    past_key_values=previous[2] if cached else None,
                )
            hs, ht = student.last_hidden_state[0, begin:], teacher.last_hidden_state[0, begin:]
            actions = torch.tensor(response[offset:], device="cuda", dtype=torch.int64)
            if len(hs) != len(actions):
                raise ValueError("Score/action alignment failure")
            values, rkl = self.statistics(hs, ht, actions)
            if self.current["score_cache"] and command.get("row") is not None:
                self.caches[row["id"]] = (len(response), teacher.past_key_values, student.past_key_values)
            if command.get("row") is not None:
                # Publish the same teacher forward's BF16 labels to host memory.
                # The probe excludes actor update; labels can be consumed without
                # rerunning the teacher. No full logits cross the device boundary.
                self.labels[(row["id"], offset)] = ht.detach().cpu()
            torch.cuda.synchronize()
            return dict(
                id=row["id"],
                offset=offset,
                decision=self.decision(row, values) if command.get("row") is not None else None,
                values=values.cpu().tolist(),
                rkl_sum=rkl.item() if self.current.get("compute_rkl", True) else None,
                seconds=time.time() - start,
                started=start,
                ended=time.time(),
                forwarded_tokens=len(sequence),
                useful_tokens=0 if command.get("row") is None else len(actions),
                rkl_computed=bool(self.current.get("compute_rkl", True)),
                label_bytes=0 if command.get("row") is None else ht.numel() * ht.element_size(),
                gpu=self.rank,
                allocated_gib=torch.cuda.memory_allocated() / 2**30,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            )

    @torch.no_grad()
    def score_batch(self, command):
        """Packed independent prefixes, one FSDP forward per rank/wave; no scorer KV."""
        if self.current["score_cache"]:
            return self.score_cached_batch(command)
        with self.lock, self.stage("paired_score"):
            start = time.time()
            rows = command["rows"] or [dict(id="padding", prompt=[1, 2], response=[3], offset=0)]
            sequences = [r["prompt"] + r["response"][:-1] for r in rows]
            lengths = list(map(len, sequences))
            ids = torch.tensor([[t for seq in sequences for t in seq]], dtype=torch.int64, device="cuda")
            positions = torch.tensor([[i for n in lengths for i in range(n)]], device="cuda")
            cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
            inputs = dict(
                input_ids=ids,
                position_ids=positions,
                use_cache=False,
                cu_seq_lens_q=cu,
                cu_seq_lens_k=cu,
                max_length_q=max(lengths),
                max_length_k=max(lengths),
            )
            with self.stage("teacher_backbone"):
                teacher = self.teacher(**inputs).last_hidden_state[0].split(lengths)
            if self.tp_follower:
                return []
            th = [h[len(r["prompt"]) - 1 + r["offset"] :] for h, r in zip(teacher, rows, strict=True)]
            if self.current.get("stats_mode") == "labels":
                chunks = [[] for _ in rows]
                rkl = torch.zeros(())
            else:
                with self.stage("student_backbone"):
                    student = self.student(**inputs).last_hidden_state[0].split(lengths)
                sh = [h[len(r["prompt"]) - 1 + r["offset"] :] for h, r in zip(student, rows, strict=True)]
                actions = torch.tensor([t for r in rows for t in r["response"][r["offset"] :]], device="cuda")
                values, rkl = self.statistics(torch.cat(sh), torch.cat(th), actions)
                chunks = values.split([len(h) for h in th])
            rkl_computed = self.current.get("stats_mode") != "labels" and self.current.get("compute_rkl", True)
            result = []
            for row, h, value, length in zip(rows, th, chunks, lengths, strict=True):
                if command["rows"]:
                    self.labels[(row["id"], row["offset"])] = h.detach().cpu()
                result.append(
                    dict(
                        id=row["id"],
                        offset=row["offset"],
                        decision=self.decision(row, value) if command["rows"] else None,
                        values=value.cpu().tolist() if isinstance(value, torch.Tensor) else value,
                        forwarded_tokens=length,
                        useful_tokens=len(h) if command["rows"] else 0,
                        label_bytes=h.numel() * h.element_size() if command["rows"] else 0,
                        gpu=self.rank,
                        started=start,
                        ended=time.time(),
                        seconds=time.time() - start,
                        batch_rows=len(rows),
                        batch_rkl_sum=rkl.item() if rkl_computed else None,
                        rkl_computed=bool(rkl_computed),
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    )
                )
            return result if command["rows"] else []

    @torch.no_grad()
    def score_cached_batch(self, command):
        """Padded cohort KV; regrouping invalidates overlapping cohorts and replays.

        This deliberately avoids copying/padding old KV to merge unrelated owners.
        Stable round cohorts reuse KV. Asynchronous regrouping may recompute;
        hit/miss and forwarded token counts expose that cost rather than hide it.
        """
        with self.lock, self.stage("paired_score"):
            start = time.time()
            rows = command["rows"] or [dict(id="padding", prompt=[1, 2], response=[3], offset=0)]
            key = ("batch", tuple(row["id"] for row in rows))
            previous = self.caches.get(key)
            hit = previous is not None and previous[0] == tuple(row["offset"] for row in rows)
            sequences = [
                row["response"][row["offset"] - 1 : -1] if hit else row["prompt"] + row["response"][:-1] for row in rows
            ]
            width = max(map(len, sequences))
            ids = torch.tensor([[0] * (width - len(seq)) + seq for seq in sequences], device="cuda")
            mask = torch.tensor([[0] * (width - len(seq)) + [1] * len(seq) for seq in sequences], device="cuda")
            if hit:
                mask = torch.cat((previous[3], mask), dim=1)
            positions = (mask.cumsum(-1) - 1).clamp_min(0)[:, -width:]
            inputs = dict(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True)
            with self.stage("teacher_backbone"):
                teacher = self.teacher(**inputs, past_key_values=previous[1] if hit else None)
            reuse_hidden = self.current.get("reuse_decoder_hidden", False)
            if not self.tp_follower and self.current.get("stats_mode") != "labels" and not reuse_hidden:
                with self.stage("student_backbone"):
                    student = self.student(**inputs, past_key_values=previous[2] if hit else None)
            else:
                student = None
            if command["rows"]:
                # A trajectory has exactly one cache owner. Cohort changes are a
                # correctness-preserving miss, never duplicate retained KV.
                for old in list(self.caches):
                    if isinstance(old, tuple) and old[0] == "batch" and set(old[1]) & set(key[1]):
                        self.caches.pop(old)
                self.caches[key] = (
                    tuple(len(row["response"]) for row in rows),
                    teacher.past_key_values,
                    student.past_key_values if student else None,
                    mask,
                )
            if self.tp_follower:
                return []
            if reuse_hidden and not command["rows"]:
                return []
            begins = [
                width - len(seq) + (0 if hit else len(row["prompt"]) - 1 + row["offset"])
                for seq, row in zip(sequences, rows, strict=True)
            ]
            th = [teacher.last_hidden_state[i, begin:] for i, begin in enumerate(begins)]
            if reuse_hidden:
                with self.stage("decoder_hidden_h2d"):
                    sh = [row["decoder_hidden"].to("cuda") for row in rows]
                if any(len(h) != len(t) for h, t in zip(sh, th, strict=True)):
                    raise ValueError("Decoder hidden/teacher scoring length mismatch")
                actions = torch.tensor(
                    [token for row in rows for token in row["response"][row["offset"] :]], device="cuda"
                )
                values, rkl = self.statistics(torch.cat(sh), torch.cat(th), actions)
                chunks = values.split([len(h) for h in th])
            elif student is None:
                chunks, rkl = [[] for _ in rows], torch.zeros(())
            else:
                sh = [student.last_hidden_state[i, begin:] for i, begin in enumerate(begins)]
                actions = torch.tensor(
                    [token for row in rows for token in row["response"][row["offset"] :]], device="cuda"
                )
                values, rkl = self.statistics(torch.cat(sh), torch.cat(th), actions)
                chunks = values.split([len(h) for h in th])
            rkl_computed = (student is not None or reuse_hidden) and self.current.get("compute_rkl", True)
            result = []
            for row, h, value, sequence in zip(rows, th, chunks, sequences, strict=True):
                if len(h) != len(row["response"]) - row["offset"]:
                    raise ValueError("Cohort cached score/action alignment failure")
                if command["rows"]:
                    self.labels[(row["id"], row["offset"])] = h.detach().cpu()
                result.append(
                    dict(
                        id=row["id"],
                        offset=row["offset"],
                        gpu=self.rank,
                        decision=self.decision(row, value) if command["rows"] else None,
                        values=value.cpu().tolist() if isinstance(value, torch.Tensor) else value,
                        started=start,
                        ended=time.time(),
                        seconds=time.time() - start,
                        forwarded_tokens=len(sequence),
                        padded_forwarded_tokens=width,
                        useful_tokens=len(h) if command["rows"] else 0,
                        label_bytes=h.numel() * h.element_size() if command["rows"] else 0,
                        score_cache_hit=hit,
                        batch_rows=len(rows),
                        batch_rkl_sum=rkl.item() if rkl_computed else None,
                        rkl_computed=bool(rkl_computed),
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    )
                )
            return result if command["rows"] else []
