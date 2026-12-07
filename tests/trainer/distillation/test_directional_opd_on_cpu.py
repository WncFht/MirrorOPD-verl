# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent FP64 VJPs, block-local norm controls and launcher/config contracts."""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from verl.trainer.distillation.directional import directional_rows
from verl.trainer.distillation.full_vocab import full_vocab_objective_result
from verl.trainer.distillation.output import FullVocabOutput
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config.distillation import DistillationLossConfig, FullVocabConfig
from verl.workers.config.distillation_spec import MirrorConfig


def config(mode="full_sym_kl", **options):
    return DistillationLossConfig(
        loss_mode=mode,
        full_vocab=FullVocabConfig(backend="precompute", **options),
        use_policy_gradient=False,
        use_task_rewards=False,
        loss_max_clamp=None,
        log_prob_min_clamp=None,
    )


def logits():
    g = torch.Generator().manual_seed(1337)
    return [torch.randn(5, 7, generator=g, dtype=torch.float64) for _ in range(3)]


def sym_reference(z, teacher, beta, anchor=None, coef=0, threshold=0.05):
    lp, lq = z.log_softmax(-1), teacher.detach().log_softmax(-1)
    value = beta * (lp.exp() * (lp - lq)).sum(-1) + (1 - beta) * (lq.exp() * (lq - lp)).sum(-1)
    if anchor is not None:
        la = anchor.detach().log_softmax(-1)
        aligned = 0.5 * (la.exp() - lq.exp()).abs().sum(-1) < threshold
        value = value + coef * aligned * (la.exp() * (la - lp)).sum(-1)
    return value


@pytest.mark.parametrize("beta", [0, 0.2, 0.5, 1])
def test_sym_vjp_matches_independent_autograd(beta):
    z, teacher, _ = logits()
    z.requires_grad_()
    c = config(sym_kl_beta=beta).full_vocab
    value, dz, _ = directional_rows(z, teacher, objective="sym_kl", config=c)
    expected = sym_reference(z, teacher, beta)
    torch.testing.assert_close(value, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(dz, torch.autograd.grad(expected.sum(), z)[0], atol=1e-12, rtol=1e-12)


def test_aligned_anchor_strict_gate_and_exact_vjp():
    z, teacher, anchor = logits()
    anchor[:2] = teacher[:2]
    z.requires_grad_()
    c = config(aligned_anchor_coef=0.7, aligned_anchor_tv_threshold=0.05)
    assert c.loss_settings.anchor_payload == "hidden"
    assert config().loss_settings.anchor_payload is None
    value, dz, _ = directional_rows(z, teacher, objective="sym_kl", config=c.full_vocab, anchor=anchor)
    expected = sym_reference(z, teacher, 0.5, anchor, 0.7)
    torch.testing.assert_close(value, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(dz, torch.autograd.grad(expected.sum(), z)[0], atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="anchor"):
        directional_rows(z, teacher, objective="sym_kl", config=c.full_vocab)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("extreme", [False, True])
@pytest.mark.parametrize("mix", [0.0, 0.5, 1.0])
def test_deadzone_independent_formula_zero_sum_bounds_and_extremes(dtype, extreme, mix):
    z, teacher, _ = [x.to(dtype) for x in logits()]
    if extreme:
        z, teacher = z * 10000, teacher * 10000
    z.requires_grad_()
    c = config("full_deadzone_smooth", deadzone_mix_lambda=mix).full_vocab
    values, dz, _ = directional_rows(z, teacher, objective="deadzone_smooth", config=c)
    lp, lq = z.detach().log_softmax(-1), teacher.log_softmax(-1)
    r = (lq - lp).clamp(-50, 50)
    t = r.sign() * torch.tanh(torch.relu(r.abs() - 0.3))
    mu = mix * lp.exp() + (1 - mix) * lq.exp()
    expected = -mu * (t - (mu * t).sum(-1, keepdim=True) / mu.sum(-1, keepdim=True))
    tol = 1e-6 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(dz, expected, atol=tol, rtol=tol)
    torch.testing.assert_close(dz.sum(-1), torch.zeros(5, dtype=dtype), atol=tol, rtol=0)
    assert torch.isfinite(dz).all() and torch.isfinite(values).all()
    assert (dz.abs() <= 2 * mu + tol).all()
    torch.testing.assert_close(torch.autograd.grad(values.sum(), z)[0], dz, atol=tol, rtol=tol)


def tensors():
    g = torch.Generator().manual_seed(34)
    return [
        torch.randn(*shape, dtype=torch.float64, generator=g).requires_grad_()
        for shape in ((5, 3), (7, 3), (5, 4), (7, 4), (5, 3), (7, 3))
    ]


@pytest.mark.parametrize(
    "objective", ["full_sym_kl", "full_deadzone_smooth", "full_forward_kl", "reverse_kl", "mdpo", "bpo"]
)
@pytest.mark.parametrize("norm", ["none", "power", "clip", "quantile"])
@pytest.mark.parametrize("renorm", [False, True])
def test_block_vjp_exact_explicit_row_jacobian_scaling(objective, norm, renorm):
    options = {"row_grad_norm_mode": "clip" if norm == "quantile" else norm, "row_grad_norm_renorm": renorm}
    if norm == "clip":
        options["row_grad_norm_clip"] = 0.3
    if norm == "quantile":
        options["row_grad_norm_clip_quantile"] = 0.6
    c = config(**options)
    if objective in ("reverse_kl", "mdpo", "bpo"):
        c = DistillationLossConfig(
            loss_mode="mirror",
            mirror=MirrorConfig(
                objective="bpo" if objective == "bpo" else "mdpo", eta=1.0 if objective == "reverse_kl" else 0.3
            ),
            full_vocab=c.full_vocab,
            use_policy_gradient=False,
            use_task_rewards=False,
            loss_max_clamp=None,
            log_prob_min_clamp=None,
        )
    else:
        c = config(objective, **options)
    hs, ws, ht, wt, hq, wq = tensors()
    result = full_vocab_objective_result(
        hs,
        ws,
        ht,
        wt,
        hq=hq,
        wq=wq,
        spec=c.loss_settings,
        backend="precompute",
        token_chunk=2,
        full_vocab_config=c.full_vocab,
    )
    actual = torch.autograd.grad(result.loss_sum, (hs, ws))
    expected_h, expected_w = torch.zeros_like(hs), torch.zeros_like(ws)
    for start in range(0, len(hs), 2):
        stop = min(start + 2, len(hs))
        # Dense autograd provides each row's independent full head Jacobian.
        row_h, row_w = [], []
        for i in range(start, stop):
            dense = full_vocab_objective_result(
                hs[i : i + 1], ws, ht[i : i + 1], wt, hq=hq[i : i + 1], wq=wq, spec=c.loss_settings, backend="dense"
            )
            dh, dw = torch.autograd.grad(dense.loss_sum, (hs, ws), retain_graph=True)
            row_h.append(dh[i])
            row_w.append(dw)
        n = torch.stack([dw.norm() for dw in row_w])
        if norm == "none":
            w = torch.ones_like(n)
        elif norm == "power":
            w = (n + 1e-6).pow(-0.5)
        else:
            threshold = 0.3 if norm == "clip" else n.quantile(0.6)
            w = (threshold / (n + 1e-6)).clamp(max=1)
        if norm != "none" and renorm:
            w = w / (w.mean() + 1e-12)
        expected_h[start:stop] = torch.stack(row_h) * w[:, None]
        expected_w += (torch.stack(row_w) * w[:, None, None]).sum(0)
    for a, b in zip(actual, (expected_h, expected_w), strict=True):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    assert ht.grad is None and wt.grad is None and hq.grad is None and wq.grad is None
    if norm != "none":
        for name in ("row_grad_norm/ess_fraction", "row_grad_norm/top10_mass_fraction"):
            assert name in result.token_diagnostics
            assert not result.token_diagnostics[name].requires_grad
        output = FullVocabOutput.from_result(result, c.loss_settings, len(hs))
        assert "distillation/row_grad_norm/ess_fraction" in output.observations


@pytest.mark.parametrize("backend", ["dense", "precompute"])
def test_anchor_end_to_end_dense_and_precompute(backend):
    hs, ws, ht, wt, hq, wq = tensors()
    c = config(aligned_anchor_coef=0.4, aligned_anchor_tv_threshold=0.8, sym_kl_beta=0.3)
    out = full_vocab_objective_result(
        hs, ws, ht, wt, hq=hq, wq=wq, spec=c.loss_settings, backend=backend, full_vocab_config=c.full_vocab
    )
    expected = sym_reference(hs @ ws.T, ht @ wt.T, 0.3, hq @ wq.T, 0.4, 0.8).sum()
    torch.testing.assert_close(out.loss_sum, expected)
    for a, b in zip(
        torch.autograd.grad(out.loss_sum, (hs, ws), retain_graph=True),
        torch.autograd.grad(expected, (hs, ws)),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "options",
    [
        {"row_grad_norm_mode": "bad"},
        {"row_grad_norm_power": 0},
        {"row_grad_norm_power": 1.1},
        {"row_grad_norm_power": float("nan")},
        {"row_grad_norm_eps": 0},
        {"row_grad_norm_eps": float("inf")},
        {"row_grad_norm_mode": "clip"},
        {"row_grad_norm_mode": "clip", "row_grad_norm_clip": -1},
        {"row_grad_norm_mode": "clip", "row_grad_norm_clip_quantile": 1},
        {"row_grad_norm_mode": "clip", "row_grad_norm_clip": 1, "row_grad_norm_clip_quantile": 0.5},
        {"row_grad_norm_clip": 1},
        {"row_grad_norm_renorm": "true"},
        {"sym_kl_beta": 1.1},
        {"deadzone_tau": 0},
        {"deadzone_eps": -1},
        {"deadzone_mix_lambda": -0.1},
        {"aligned_anchor_coef": -1},
        {"aligned_anchor_tv_threshold": float("nan")},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        FullVocabConfig(backend="precompute", **options)


@pytest.mark.parametrize("mode", ["full_sym_kl", "full_deadzone_smooth"])
def test_hydra_roundtrip_and_invalid_loss_contract(mode):
    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        cfg = compose(
            config_name="ppo_trainer",
            overrides=[
                f"distillation.distillation_loss.loss_mode={mode}",
                "distillation.distillation_loss.full_vocab.backend=precompute",
                "distillation.distillation_loss.full_vocab.row_grad_norm_mode=power",
                "distillation.distillation_loss.use_task_rewards=False",
            ],
        )
    parsed = omega_conf_to_dataclass(cfg.distillation.distillation_loss)
    assert parsed.loss_settings.objective == mode.removeprefix("full_")
    assert parsed.full_vocab.row_grad_norm_mode == "power"
    with pytest.raises(ValueError):
        DistillationLossConfig(loss_mode=mode)
    with pytest.raises(ValueError):
        DistillationLossConfig(loss_mode=mode, full_vocab={"backend": "recompute"})


def test_rejected_incompatible_norm_anchor_and_backend():
    with pytest.raises(ValueError, match="row_grad_norm"):
        FullVocabConfig(row_grad_norm_mode="power")
    with pytest.raises(ValueError, match="full-vocabulary"):
        DistillationLossConfig(full_vocab=FullVocabConfig(backend="precompute", row_grad_norm_mode="power"))
    with pytest.raises(ValueError, match="aligned_anchor"):
        config("full_forward_kl", aligned_anchor_coef=1)
    with pytest.raises(ValueError, match="Unsupported loss"):
        config("unknown")


@pytest.mark.parametrize("mode", ["power", "clip"])
@pytest.mark.parametrize("renorm", [False, True])
def test_run_blocks_excludes_zero_weight_rows_from_block_statistics(mode, renorm):
    from verl.trainer.distillation.vjp import run_blocks

    hs, ws, ht, wt, _, _ = tensors()
    c = config(
        row_grad_norm_mode=mode,
        row_grad_norm_renorm=renorm,
        **({"row_grad_norm_clip_quantile": 0.4} if mode == "clip" else {}),
    ).full_vocab
    row_weights = hs.new_tensor([0, 0.2, 1, 3, 0])
    g = hs.new_tensor([0.1, -0.2, 0.4, -0.3, 0.5, -0.6, 0.1])

    def prepare(h, w, t, tw, q, qw):
        values = ((h @ w.T) * g).sum(-1)
        return values, g.expand(len(h), -1), values, h.new_empty((len(h), 0)), None

    diagnostics = {}
    with torch.no_grad():
        _, dh, dw = run_blocks(
            hs,
            ws,
            ht,
            wt,
            None,
            None,
            chunk=3,
            prepare=prepare,
            row_weights=row_weights,
            accumulate=True,
            row_grad_norm=c,
            norm_diagnostics=diagnostics,
        )
    expected_h, expected_w = torch.zeros_like(hs), torch.zeros_like(ws)
    for start in range(0, len(hs), 3):
        stop = min(start + 3, len(hs))
        local_g = row_weights[start:stop, None] * g
        per_row_head = local_g[:, :, None] * hs.detach()[start:stop, None, :]
        n = per_row_head.flatten(1).norm(dim=-1)
        valid = row_weights[start:stop] != 0
        selected = n[valid]
        w = (
            (selected + 1e-6).pow(-0.5)
            if mode == "power"
            else (selected.quantile(0.4) / (selected + 1e-6)).clamp(max=1)
        )
        if renorm:
            w = w / (w.mean() + 1e-12)
        weights = torch.ones_like(n)
        weights[valid] = w
        expected_h[start:stop] = (local_g @ ws.detach()) * weights[:, None]
        expected_w += (per_row_head * weights[:, None, None]).sum(0)
    torch.testing.assert_close(dh, expected_h, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(dw, expected_w, atol=1e-12, rtol=1e-12)
    assert diagnostics["row_grad_norm/ess_fraction"][[0, 4]].eq(0).all()


@pytest.mark.parametrize("mode", ["full_sym_kl", "full_deadzone_smooth"])
@pytest.mark.parametrize("backend", ["dense", "precompute"])
def test_empty_rank_keeps_zero_student_vjp(mode, backend):
    hs, ws, ht, wt, _, _ = tensors()
    c = config(mode)
    result = full_vocab_objective_result(
        hs[:0], ws, ht[:0], wt, spec=c.loss_settings, backend=backend, full_vocab_config=c.full_vocab
    )
    dh, dw = torch.autograd.grad(result.loss_sum, (hs, ws))
    assert dh.eq(0).all() and dw.eq(0).all()
    assert result.objective_rows.numel() == 0


@pytest.mark.parametrize("variant", ["future", "conditional", "termination"])
@pytest.mark.parametrize("mode", ["power", "clip"])
def test_norm_control_composes_with_existing_full_vocab_transforms(variant, mode):
    from verl.trainer.distillation.reduction import PackedReduction
    from verl.workers.config.distillation_spec import FutureCreditConfig

    z, teacher, _ = logits()
    hs = z.detach().requires_grad_()
    ws = torch.eye(z.shape[1], dtype=z.dtype, requires_grad=True)
    ht = teacher.detach()
    wt = torch.eye(z.shape[1], dtype=z.dtype)
    c = config(row_grad_norm_mode=mode, **({"row_grad_norm_clip": 0.3} if mode == "clip" else {})).full_vocab
    spec = DistillationLossConfig(
        loss_mode="mirror",
        mirror=MirrorConfig(eta=1),
        full_vocab=c,
        use_policy_gradient=False,
        use_task_rewards=False,
        loss_max_clamp=None,
        log_prob_min_clamp=None,
    ).loss_settings
    kwargs = {}
    reduction = None
    if variant == "future":
        reduction = PackedReduction(
            (2, 3),
            torch.tensor([0, 2, 0, 1, 3]),
            torch.tensor([0, 1, 2, 3, 4]),
            future=FutureCreditConfig(mode="discounted_mean", gamma=0.8),
        )
        kwargs["reduction"] = reduction
    if variant == "conditional":
        kwargs["distribution"] = {"mode": "common_conditioned", "common_vocab_size": 4}
    if variant == "termination":
        kwargs["termination_token_ids"] = [0, 1]
        p, q = (hs @ ws.T).softmax(-1), teacher.softmax(-1)
        cp = torch.cat([p[:, :2].sum(-1, keepdim=True), p[:, 2:]], -1)
        cq = torch.cat([q[:, :2].sum(-1, keepdim=True), q[:, 2:]], -1)
        reference = (cp * (cp.log() - cq.log())).sum()
    else:
        reference = full_vocab_objective_result(
            hs, ws, ht, wt, spec=spec, backend="dense", token_chunk=2, **kwargs
        ).loss_sum
    # With W=I, autograd's H VJP is the exact native-coordinate logit VJP.
    dz = torch.autograd.grad(reference, hs, retain_graph=True)[0]
    scaled = dz.detach().clone()
    blocks = reduction.blocks(2) if reduction is not None else ((i, min(i + 2, len(hs))) for i in range(0, len(hs), 2))
    for start, stop in blocks:
        n = dz[start:stop].detach().norm(dim=-1) * hs[start:stop].detach().norm(dim=-1)
        weights = (n + 1e-6).pow(-0.5) if mode == "power" else (0.3 / (n + 1e-6)).clamp(max=1)
        weights = weights / (weights.mean() + 1e-12)
        scaled[start:stop] *= weights[:, None]
    result = full_vocab_objective_result(
        hs, ws, ht, wt, spec=spec, backend="precompute", token_chunk=2, full_vocab_config=c, **kwargs
    )
    dh, dw = torch.autograd.grad(result.loss_sum, (hs, ws))
    torch.testing.assert_close(dh, scaled, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(dw, scaled.T @ hs.detach(), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_deadzone_near_dtype_limit_and_zero_deadzone_field(dtype):
    z, teacher, _ = [x.to(dtype).sign() * (torch.finfo(dtype).max * 0.9) for x in logits()]
    z.requires_grad_()
    c = config("full_deadzone_smooth").full_vocab
    value, dz, _ = directional_rows(z, teacher, objective="deadzone_smooth", config=c)
    assert torch.isfinite(value).all() and torch.isfinite(dz).all()
    torch.testing.assert_close(dz.sum(-1), torch.zeros(5, dtype=dtype), atol=1e-6, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(value.sum(), z)[0], dz)
    _, same, _ = directional_rows(z, z.detach(), objective="deadzone_smooth", config=c)
    assert same.eq(0).all()
