# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Authoritative full-vocabulary objective dispatch; normalization belongs to the loss layer."""

from functools import partial

import torch

from verl.trainer.distillation.distribution import CompiledDistribution, DistributionSpec
from verl.trainer.distillation.execution import validate_fused_backend
from verl.trainer.distillation.results import FullVocabObjectiveResult
from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result, validate_reverse_kl_inputs
from verl.trainer.distillation.rows import _MIRROR_DIAGNOSTICS, prepare_conditional, prepare_objective
from verl.trainer.distillation.termination import TerminationActionMap
from verl.trainer.distillation.validation import validate_mirror_inputs
from verl.trainer.distillation.vjp import precompute_rows, run_blocks


def full_vocab_objective_result(*args, full_vocab_config=None, **kwargs):
    """Apply opt-in controls without changing historical objective/metric contracts."""
    diagnostics = {}
    if full_vocab_config is not None:
        from verl.trainer.distillation.directional import validate_options

        validate_options(full_vocab_config)
        if full_vocab_config.row_grad_norm_mode != "none" and kwargs.get("backend", "precompute") not in (
            "precompute",
            "precompute_fused",
        ):
            raise ValueError("row_grad_norm requires precompute/precompute_fused")
    result = _full_vocab_objective_result(
        *args, full_vocab_config=full_vocab_config, norm_diagnostics=diagnostics, **kwargs
    )
    return result._replace(token_diagnostics={**result.token_diagnostics, **diagnostics})


def _full_vocab_objective_result(
    hs,
    ws,
    ht,
    wt,
    *,
    spec,
    hq=None,
    wq=None,
    backend="precompute",
    token_chunk=512,
    vocab_chunk=8192,
    termination_token_ids=(),
    forward_teacher_support="equal",
    distribution=None,
    reduction=None,
    statistics=None,
    full_vocab_config=None,
    norm_diagnostics=None,
    rollout_labels=None,
    student_bias=None,
    teacher_bias=None,
    anchor_bias=None,
):
    """Dispatch teacher KL, MDPO and BPO; MDPO EOS diagnostics use coarsened actions."""
    from verl.trainer.distillation.execution import resolve_execution

    future = "none" if reduction is None else reduction.future_config.mode
    objective = "reverse_kl" if spec.teacher_only_kl else spec.objective
    declared_space = (
        distribution.spec
        if isinstance(distribution, CompiledDistribution)
        else DistributionSpec.parse(distribution or {})
    )
    if statistics is not None and (not spec.teacher_only_kl or future != "none" or declared_space.mode != "native"):
        raise ValueError("Paired statistics currently require native teacher-only reverse KL without future credit")
    plan = resolve_execution(
        backend,
        objective=objective,
        future=future,
        distribution=declared_space.mode,
        termination=bool(termination_token_ids),
        aggregate="token-mean" if reduction is None else reduction.mode,
        reference=True,
    )
    validate_fused_backend(backend, hs)
    if reduction is not None and sum(reduction.counts) != len(hs):
        raise ValueError("Packed reduction must match hidden rows")
    if plan.future:
        validation = dict(
            backend=backend,
            token_chunk=token_chunk,
            vocab_chunk=vocab_chunk,
            termination_token_ids=termination_token_ids,
        )
        if spec.teacher_only_kl:
            validate_reverse_kl_inputs(hs, ws, ht, wt, **validation)
        else:
            validate_mirror_inputs(hs, ws, ht, wt, spec=spec, hq=hq, wq=wq, **validation)
        actions = (
            TerminationActionMap.create(len(ws), termination_token_ids, hs.device) if termination_token_ids else None
        )
        return execute_objective(
            hs,
            ws,
            ht,
            wt,
            hq,
            wq,
            spec=spec,
            plan=plan,
            reduction=reduction,
            token_chunk=token_chunk,
            actions=actions,
            full_vocab_config=full_vocab_config,
            norm_diagnostics=norm_diagnostics,
        )
    row_weights = (
        None
        if reduction is None
        else reduction.row_weights(torch.float64 if hs.dtype == torch.float64 else torch.float32)
    )
    if distribution is not None:
        space = (
            distribution
            if isinstance(distribution, CompiledDistribution)
            else DistributionSpec.parse(distribution).compile(len(ws), len(wt), termination_token_ids)
        )
        if space.spec.mode != "native":
            if not spec.teacher_only_kl:
                raise ValueError("Conditional distributions require teacher-only reverse KL")
            if backend in ("precompute", "precompute_fused"):
                names = ("student_excluded_mass", "teacher_excluded_mass")
                actions = (
                    TerminationActionMap.create(len(space.student_ids), space.termination_ids, hs.device)
                    if space.termination_ids
                    else None
                )
                fused = backend == "precompute_fused"
                prepare = partial(prepare_conditional, space=space, actions=actions, fused=fused)
                total, raw, objective_rows, info, _, _ = precompute_rows(
                    hs,
                    ws,
                    ht.detach(),
                    wt.detach(),
                    token_chunk,
                    prepare,
                    row_grad_norm=full_vocab_config,
                    norm_diagnostics=norm_diagnostics,
                    diagnostic_count=len(names),
                    row_weights=row_weights,
                )
                return FullVocabObjectiveResult(
                    total, raw, {k: info[:, i] for i, k in enumerate(names)}, objective_rows, objective_rows.sum()
                )
            result = _full_vocab_objective_result(
                hs,
                space.select(ws, "student"),
                ht,
                space.select(wt, "teacher"),
                spec=spec,
                backend=backend,
                token_chunk=token_chunk,
                vocab_chunk=vocab_chunk,
                termination_token_ids=space.termination_ids,
                reduction=reduction,
                full_vocab_config=full_vocab_config,
                norm_diagnostics=norm_diagnostics,
            )
            diagnostics = dict(result.token_diagnostics)
            for role, h, w in (("student", hs, ws), ("teacher", ht, wt)):
                diagnostics[role + "_excluded_mass"] = space.excluded_mass(
                    h, w, role, token_chunk=token_chunk, vocab_chunk=vocab_chunk
                )
            return result._replace(token_diagnostics=diagnostics)
    if objective in ("rprox_renyi", "rprox_fkl", "full_tv", "full_eopd", "full_topq_rescue"):
        from verl.trainer.distillation.robust_prox import robust_prox_result

        if full_vocab_config is not None and full_vocab_config.row_grad_norm_mode != "none":
            raise ValueError("robust proximal/TV/EOPD objectives require row_grad_norm_mode=none")
        return robust_prox_result(
            hs,
            ws,
            ht,
            wt,
            spec=spec,
            hq=hq,
            wq=wq,
            backend=backend,
            token_chunk=token_chunk,
            vocab_chunk=vocab_chunk,
            row_weights=row_weights,
            student_bias=student_bias,
            teacher_bias=teacher_bias,
            anchor_bias=anchor_bias,
        )
    if any(b is not None for b in (student_bias, teacher_bias, anchor_bias)):
        raise ValueError("Explicit biases currently require a robust proximal/TV objective")
    from verl.workers.config.distillation_spec import LABEL_CONTROLS

    if objective in LABEL_CONTROLS:
        from verl.trainer.distillation.label_controls import label_result

        return label_result(hs, ws, ht, wt, objective, rollout_labels, token_chunk, row_weights)
    if objective in ("sym_kl", "deadzone_smooth"):
        from verl.trainer.distillation.directional import prepare_directional
        from verl.workers.config.distillation import FullVocabConfig

        config = full_vocab_config or FullVocabConfig(backend=backend)
        validate_reverse_kl_inputs(
            hs,
            ws,
            ht,
            wt,
            backend=backend,
            token_chunk=token_chunk,
            vocab_chunk=vocab_chunk,
            termination_token_ids=(),
        )
        if len(ws) != len(wt):
            raise ValueError("directional objectives require equal vocabulary supports")
        if config.aligned_anchor_coef > 0 and (hq is None or wq is None):
            raise ValueError("aligned anchor requires frozen hq/wq")
        prepare = partial(prepare_directional, objective=objective, config=config)
        common = dict(diagnostic_count=1, row_weights=row_weights)
        if backend == "dense":
            outputs, _, _ = run_blocks(
                hs, ws, ht.detach(), wt.detach(), hq, wq, chunk=token_chunk, prepare=prepare, **common
            )
        else:
            outputs = precompute_rows(
                hs,
                ws,
                ht.detach(),
                wt.detach(),
                token_chunk,
                prepare,
                hq=hq,
                wq=wq,
                row_grad_norm=config,
                norm_diagnostics=norm_diagnostics,
                **common,
            )
        total, raw, costs, info, _, _ = outputs
        return FullVocabObjectiveResult(total, raw, {"tv": info[:, 0]}, costs, costs.sum())
    if spec.teacher_only_forward_kl:
        if termination_token_ids:
            raise ValueError("forward KL does not support termination equivalence")
        from verl.trainer.distillation.forward_vocab import full_forward_kl_result

        return full_forward_kl_result(
            hs,
            ws,
            ht,
            wt,
            backend=backend,
            token_chunk=token_chunk,
            teacher_support=forward_teacher_support,
            row_grad_norm=full_vocab_config,
            norm_diagnostics=norm_diagnostics,
            row_weights=row_weights,
        )
    if spec.teacher_only_kl:
        result = full_reverse_kl_result(
            hs,
            ws,
            ht,
            wt,
            backend=backend,
            token_chunk=token_chunk,
            vocab_chunk=vocab_chunk,
            termination_token_ids=termination_token_ids,
            row_weights=row_weights,
            statistics=statistics,
            row_grad_norm=full_vocab_config,
            norm_diagnostics=norm_diagnostics,
        )
        return FullVocabObjectiveResult(
            result.loss_sum,
            result.token_kl,
            {},
            result.objective_rows if result.objective_rows is not None else result.token_kl,
            result.loss_sum.detach() if row_weights is None else result.objective_rows.sum(),
        )
    validate_mirror_inputs(
        hs,
        ws,
        ht,
        wt,
        spec=spec,
        hq=hq,
        wq=wq,
        backend=backend,
        token_chunk=token_chunk,
        vocab_chunk=vocab_chunk,
        termination_token_ids=termination_token_ids,
    )
    ht, wt, hq, wq = (x.detach() for x in (ht, wt, hq, wq))
    if len(hs) == 0:
        zero = hs.sum() * 0 + ws.sum() * 0
        rows = hs.new_empty(0)
        return FullVocabObjectiveResult(zero, rows, {}, rows, zero.detach())
    actions = TerminationActionMap.create(len(ws), termination_token_ids, hs.device) if termination_token_ids else None
    return execute_objective(
        hs,
        ws,
        ht,
        wt,
        hq,
        wq,
        spec=spec,
        plan=plan,
        reduction=reduction,
        token_chunk=token_chunk,
        actions=actions,
        row_weights=row_weights,
        full_vocab_config=full_vocab_config,
        norm_diagnostics=norm_diagnostics,
    )


def execute_objective(
    hs,
    ws,
    ht,
    wt,
    hq,
    wq,
    *,
    spec,
    plan,
    reduction,
    token_chunk,
    actions,
    row_weights=None,
    full_vocab_config=None,
    norm_diagnostics=None,
):
    """Choose autograd storage once; all local/future blocks use the same loop."""
    prepare = partial(prepare_objective, spec=spec, fused=plan.fused, actions=actions, future=plan.future)
    diagnostic_count = len(_MIRROR_DIAGNOSTICS) if spec.diagnostics and not spec.teacher_only_kl else 0
    ht, wt = ht.detach(), wt.detach()
    hq, wq = (None if x is None else x.detach() for x in (hq, wq))
    if plan.strategy == "dense":
        outputs, _, _ = run_blocks(
            hs,
            ws,
            ht,
            wt,
            hq,
            wq,
            chunk=token_chunk,
            prepare=prepare,
            diagnostic_count=diagnostic_count,
            reduction=reduction,
            row_weights=row_weights,
            actions=actions,
        )
    else:
        outputs = precompute_rows(
            hs,
            ws,
            ht,
            wt,
            token_chunk,
            prepare,
            hq=hq,
            wq=wq,
            diagnostic_count=diagnostic_count,
            reduction=reduction,
            row_weights=row_weights,
            row_grad_norm=full_vocab_config,
            norm_diagnostics=norm_diagnostics,
            fused=plan.fused,
            actions=actions,
        )
    total, raw, costs, info, coefficients, score_sum = outputs
    diagnostics = {k: info[:, i] for i, k in enumerate(_MIRROR_DIAGNOSTICS)} if diagnostic_count else {}
    mass = mean_cost = None
    if plan.future:
        from dataclasses import replace

        from verl.trainer.distillation.reduction import suffix_credit

        config = reduction.future_config
        mass_config = replace(config, mode="sum" if config.gamma == 1 else "discounted_sum")
        mass, _ = suffix_credit(torch.ones_like(costs), reduction.times, reduction.segments, mass_config)
        mean_cost = (
            coefficients
            if config.mode in ("mean", "discounted_mean")
            else torch.where(mass > 0, coefficients / mass.clamp_min(torch.finfo(costs.dtype).tiny), 0)
        )
    return FullVocabObjectiveResult(
        total,
        raw,
        diagnostics,
        costs,
        costs.sum(),
        coefficients if plan.future else None,
        score_sum if plan.future else None,
        mass,
        mean_cost,
    )
