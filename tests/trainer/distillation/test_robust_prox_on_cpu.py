# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent dense/autograd, central differences and bounded-workspace checks."""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl.trainer.distillation.execution import resolve_execution
from verl.trainer.distillation.full_vocab import full_vocab_objective_result
from verl.trainer.distillation.robust_prox import potential, robust_prox_result
from verl.workers.config.distillation import DistillationLossConfig
from verl.workers.config.distillation_spec import resolve_distillation_spec


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def spec_for(mode, **options):
    return resolve_distillation_spec(dict(loss_mode=mode, **options))


def inputs(tokens=2, vocab=29):
    generator = torch.Generator().manual_seed(173)
    return [
        torch.randn(n, d, generator=generator, dtype=torch.float64).requires_grad_()
        for n, d in ((tokens, 2), (vocab, 2), (tokens, 3), (vocab, 3), (tokens, 2), (vocab, 2))
    ]


def reference(z, teacher, anchor, spec):
    lp, lq = z.log_softmax(-1), teacher.detach().log_softmax(-1)
    if spec.objective == "full_tv":
        return 0.5 * (lp.exp() - lq.exp()).abs().sum(-1)
    if spec.objective == "full_eopd":
        p, q = lp.exp(), lq.exp()
        rkl_q = (p * (lp - lq)).sum(-1).clamp_min(0)
        fkl_q = (q * (lq - lp)).sum(-1).clamp_min(0)
        hq = (-(q * lq).sum(-1)).clamp_min(0)
        gate = (hq > spec.eopd_entropy_threshold).to(rkl_q.dtype)
        out = rkl_q + spec.eopd_fkl_weight * gate * fkl_q
        if spec.rprox_lambda:
            la = anchor.detach().log_softmax(-1)
            out = out + spec.rprox_lambda * (p * (lp - la)).sum(-1).clamp_min(0)
        return out

    def divergence(lt):
        if spec.objective == "rprox_fkl":
            return (lt.exp() * (lt - lp)).sum(-1)
        a = spec.rprox_alpha
        return -torch.logsumexp(a * lp + (1 - a) * lt, -1) / (a * (1 - a))

    fq = divergence(lq).clamp_min(0)
    fa = divergence(anchor.detach().log_softmax(-1)).clamp_min(0) if spec.rprox_lambda else torch.zeros_like(fq)

    def rho(x):
        r, eps = spec.rprox_power, spec.rprox_eps
        return ((2 * x + eps**2).pow(r / 2) - eps**r) / r

    return rho(fq) + spec.rprox_lambda * fa if spec.rprox_decoupled else rho(fq + spec.rprox_lambda * fa)


CASES = (
    [
        ("rprox_renyi", dict(rprox_alpha=a, rprox_lambda=lam, rprox_power=r, rprox_decoupled=dec))
        for a in (0.25, 0.5, 0.75)
        for lam in (0, 1)
        for r, dec in ((1, False), (2, False), (1, True))
    ]
    + [
        ("rprox_fkl", dict(rprox_lambda=lam, rprox_power=r, rprox_decoupled=dec))
        for lam in (0, 1)
        for r, dec in ((1, False), (2, False), (1, True), (1.4, False))
    ]
    + [("full_tv", {}), ("rprox_renyi", dict(rprox_power=1.4))]
    + [
        ("full_eopd", dict(rprox_lambda=lam, eopd_entropy_threshold=thr, eopd_fkl_weight=wt))
        for lam in (0, 1)
        for thr, wt in ((0.0, 1.0), (3.4, 0.5), (100.0, 1.0))
    ]
)


@pytest.mark.parametrize("mode,options", CASES)
def test_dense_autograd_and_all_hidden_head_finite_differences(mode, options):
    spec = spec_for(mode, **options)
    hs, ws, ht, wt, ha, wa = inputs()
    weights = torch.tensor([0.3, 1.2], dtype=torch.float64)
    expected = (reference(hs @ ws.T, ht @ wt.T, ha @ wa.T, spec) * weights).sum()
    actual = robust_prox_result(
        hs, ws, ht, wt, hq=ha, wq=wa, spec=spec, token_chunk=1, vocab_chunk=13, row_weights=weights
    ).loss_sum
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    expected_grad = torch.autograd.grad(expected * 0.37, (hs, ws))
    actual_grad = torch.autograd.grad(actual * 0.37, (hs, ws, ht, wt, ha, wa), allow_unused=True)
    assert actual_grad[2:] == (None, None, None, None)
    for variable, grad, dense in zip((hs, ws), actual_grad[:2], expected_grad, strict=True):
        torch.testing.assert_close(grad, dense, atol=3e-12, rtol=3e-11)
        finite = torch.empty_like(variable)
        with torch.no_grad():
            for index in range(variable.numel()):
                flat = variable.view(-1)
                old = flat[index].item()
                flat[index] = old + 1e-5
                plus = (reference(hs @ ws.T, ht @ wt.T, ha @ wa.T, spec) * weights).sum()
                flat[index] = old - 1e-5
                minus = (reference(hs @ ws.T, ht @ wt.T, ha @ wa.T, spec) * weights).sum()
                flat[index] = old
                finite.view(-1)[index] = 0.37 * (plus - minus) / 2e-5
        torch.testing.assert_close(grad, finite, atol=3e-9, rtol=3e-7)


def config(mode, **kwargs):
    return DistillationLossConfig(
        loss_mode=mode,
        use_task_rewards=False,
        use_policy_gradient=False,
        loss_max_clamp=None,
        log_prob_min_clamp=None,
        full_vocab=dict(backend="precompute"),
        **kwargs,
    )


@pytest.mark.parametrize("mode", ["rprox_renyi", "rprox_fkl", "full_tv", "full_eopd"])
@pytest.mark.parametrize("lam", [0, 1])
@pytest.mark.parametrize("backend", ["precompute", "streaming"])
def test_dispatch_anchor_bias_and_weight_hooks(mode, lam, backend):
    c = config(mode, rprox_lambda=lam)
    spec = c.loss_settings
    assert spec.anchor_payload == ("hidden" if mode != "full_tv" and lam else None)
    assert spec.payload_kind == "hidden"
    assert resolve_execution(backend, objective=mode).strategy == backend
    hs, ws, ht, wt, ha, wa = inputs(tokens=5)
    biases = [torch.linspace(-0.2, 0.3, len(ws), dtype=torch.float64).requires_grad_() for _ in range(3)]
    expected = reference(hs @ ws.T + biases[0], ht @ wt.T + biases[1], ha @ wa.T + biases[2], spec).sum()
    hook = []
    handle = ws.register_hook(lambda grad: hook.append(grad.clone()))
    result = full_vocab_objective_result(
        hs,
        ws,
        ht,
        wt,
        spec=spec,
        hq=ha,
        wq=wa,
        backend=backend,
        token_chunk=2,
        vocab_chunk=13,
        full_vocab_config=c.full_vocab,
        student_bias=biases[0],
        teacher_bias=biases[1],
        anchor_bias=biases[2],
    )
    actual = torch.autograd.grad(result.loss_sum, (hs, ws, *biases), allow_unused=True)
    assert len(hook) == 1
    handle.remove()
    dense = torch.autograd.grad(expected, (hs, ws, biases[0]))
    for a, b in zip(actual[:3], dense, strict=True):
        torch.testing.assert_close(a, b, atol=3e-12, rtol=3e-11)
    assert actual[3:] == (None, None)
    torch.testing.assert_close(result.local_objective_sum, expected.detach())
    if spec.anchor_payload:
        with pytest.raises(ValueError, match="anchor"):
            full_vocab_objective_result(hs, ws, ht, wt, spec=spec)


@pytest.mark.parametrize("mode", ["rprox_renyi", "rprox_fkl", "full_tv", "full_eopd"])
@pytest.mark.parametrize("tokens", [0, 3])
def test_empty_equal_and_zero_weight_rows(mode, tokens):
    hs, ws, *_ = inputs(tokens=tokens)
    spec = spec_for(mode)
    result = robust_prox_result(
        hs, ws, hs, ws, hq=hs, wq=ws, spec=spec, token_chunk=2, vocab_chunk=13, row_weights=hs.new_zeros(tokens)
    )
    gh, gw = torch.autograd.grad(result.loss_sum, (hs, ws))
    assert result.loss_sum == 0
    assert gh.count_nonzero() == gw.count_nonzero() == 0
    torch.testing.assert_close(result.objective_rows, hs.new_zeros(tokens), atol=1e-12, rtol=0)


@pytest.mark.parametrize("mode,passes", [("rprox_renyi", 2), ("rprox_fkl", 2), ("full_tv", 3), ("full_eopd", 2)])
def test_real_vocabulary_streaming_workspace_and_pass_count(monkeypatch, mode, passes):
    import verl.trainer.distillation.robust_prox as module

    hs, ws, ht, wt, ha, wa = inputs(tokens=3, vocab=151936)
    original = module.project
    shapes = []

    def bounded(h, w):
        assert len(h) <= 2 and len(w) <= 8192
        shapes.append((len(h), len(w)))
        return original(h, w)

    monkeypatch.setattr(module, "project", bounded)
    spec = spec_for(mode)
    result = full_vocab_objective_result(
        hs, ws, ht, wt, hq=ha, wq=wa, spec=spec, token_chunk=2, vocab_chunk=8192, backend="streaming"
    )
    assert len(shapes) == 2 * 19 * passes * (3 if spec.anchor_payload else 2)
    torch.autograd.grad(result.loss_sum, (hs, ws))
    expected = reference(hs @ ws.T, ht @ wt.T, ha @ wa.T, spec).sum()
    torch.testing.assert_close(result.loss_sum, expected, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize(
    "key,value",
    [
        ("rprox_alpha", 0),
        ("rprox_alpha", 1),
        ("rprox_alpha", float("nan")),
        ("rprox_lambda", -1),
        ("rprox_lambda", float("inf")),
        ("rprox_power", 0.9),
        ("rprox_power", 2.1),
        ("rprox_eps", 0),
        ("rprox_decoupled", "false"),
        ("eopd_entropy_threshold", -0.1),
        ("eopd_fkl_weight", -1.0),
    ],
)
def test_parameter_validation(key, value):
    with pytest.raises(ValueError, match=key):
        config("rprox_renyi", **{key: value})


@pytest.mark.parametrize("mode", ["rprox_renyi", "rprox_fkl", "full_tv", "full_eopd"])
def test_yaml_cli_and_generated_schema(mode):
    directory = Path(__file__).resolve().parents[3] / "verl/trainer/config"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        cfg = compose(
            config_name="ppo_trainer",
            overrides=[
                f"distillation.distillation_loss.loss_mode={mode}",
                "distillation.distillation_loss.use_task_rewards=false",
                "distillation.distillation_loss.full_vocab.backend=streaming",
                "distillation.distillation_loss.rprox_alpha=0.25",
                "distillation.distillation_loss.rprox_power=1.5",
                "distillation.distillation_loss.rprox_decoupled=true",
            ],
        )
    loss = OmegaConf.to_container(cfg.distillation.distillation_loss, resolve=True)
    loss.pop("_target_")
    c = DistillationLossConfig(**loss)
    assert c.loss_settings.rprox_alpha == 0.25
    assert c.loss_settings.rprox_decoupled
    for path in directory.glob("_generated_ppo*_trainer.yaml"):
        generated = OmegaConf.load(path).distillation.distillation_loss
        for key in (
            "rprox_alpha",
            "rprox_lambda",
            "rprox_power",
            "rprox_eps",
            "rprox_decoupled",
            "eopd_entropy_threshold",
            "eopd_fkl_weight",
        ):
            assert generated[key] == getattr(spec_for(mode), key)


def test_potential_close_to_zero_and_general_power():
    x = torch.tensor([0, 1e-24, 1e-12, 1, 1e6], dtype=torch.float64, requires_grad=True)
    for power in (1, 1.4, 2):
        rho, weight = potential(x, power, 0.1)
        (derivative,) = torch.autograd.grad(rho.sum(), (x,), retain_graph=True)
        torch.testing.assert_close(derivative, weight)
        assert rho[0] == 0 and (rho[1:] > 0).all()


def test_peaked_gradient_scale_report():
    """A reproducible scale probe; these are illustrative, not training LR guarantees."""
    generator = torch.Generator().manual_seed(2026)
    vocab, rows = 151936, 8
    base = 1.2 * torch.randn(rows, vocab, generator=generator, dtype=torch.float64)
    base[:, :32] += 10
    z = (base + 0.7 * torch.randn(rows, vocab, generator=generator, dtype=torch.float64)).requires_grad_()
    teacher = base + 0.9 * torch.randn(rows, vocab, generator=generator, dtype=torch.float64)
    anchor = base + 0.2 * torch.randn(rows, vocab, generator=generator, dtype=torch.float64)
    lp, lq = z.log_softmax(-1), teacher.log_softmax(-1)
    rkl = (lp.exp() * (lp - lq)).sum()
    fkl = (lq.exp() * (lq - lp)).sum()
    rms = lambda x: x.square().mean().sqrt().item()
    rnorm = rms(torch.autograd.grad(rkl, z, retain_graph=True)[0])
    fnorm = rms(torch.autograd.grad(fkl, z, retain_graph=True)[0])
    print(f"\nPeaked probe V={vocab}, rows={rows}, FKL/RKL RMS={fnorm / rnorm:.6f}")
    for mode in ("rprox_renyi", "rprox_fkl", "full_tv"):
        for power in (1, 2) if mode != "full_tv" else (1,):
            spec = spec_for(mode, rprox_power=power)
            value = reference(z, teacher, anchor, spec).sum()
            norm = rms(torch.autograd.grad(value, z, retain_graph=True)[0])
            print(f"{mode} r={power}: RMS={norm:.9g}, /RKL={norm / rnorm:.6f}, /FKL={norm / fnorm:.6f}")
            assert norm > 0


@pytest.mark.parametrize("mode", ["rprox_renyi", "rprox_fkl", "full_tv", "full_eopd"])
@pytest.mark.parametrize("lam", [0, 1])
def test_actual_anchor_scope_capture_and_cleanup(mode, lam):
    from types import SimpleNamespace

    from tensordict import TensorDict

    from verl.trainer.distillation.anchor import FrozenAnchorHead, anchor_scope
    from verl.utils import tensordict_utils as tu

    def nested(values):
        return torch.nested.nested_tensor(values, layout=torch.jagged)

    data = TensorDict(
        {
            "input_ids": nested([torch.tensor([1, 2])]),
            "position_ids": nested([torch.arange(2)]),
            "loss_mask": nested([torch.ones(1)]),
            "response_mask": nested([torch.ones(1)]),
        },
        batch_size=[1],
    )
    tu.assign_non_tensor(data, mirror_anchor_version=(5, 0))
    engine = SimpleNamespace(module=torch.nn.Linear(2, 2))
    captured = []

    def infer(prepared):
        assert tu.get_non_tensor_data(prepared, "full_vocab_capture", default=None) == "anchor"
        captured.append(True)
        engine.mirror_anchor_head = FrozenAnchorHead(engine.module.weight, (5, 0))
        return TensorDict(
            {
                "anchor_hidden": nested([torch.ones(1, 2)]),
                "anchor_positions": nested([torch.tensor([0])]),
                "anchor_version": torch.tensor([[5, 0]]),
            },
            batch_size=[1],
        )

    spec = config(mode, rprox_lambda=lam).loss_settings
    with anchor_scope(SimpleNamespace(engine=engine, infer_batch=infer), data, spec):
        if spec.anchor_payload:
            assert "anchor_hidden" in data
            assert engine.mirror_anchor_head.get("cpu", torch.float32).shape == (2, 2)
            assert tu.get_non_tensor_data(data, "full_vocab_sources", default=None) == ("teacher", "anchor")
    assert bool(captured) == bool(spec.anchor_payload)
    assert "anchor_hidden" not in data
    assert getattr(engine, "mirror_anchor_head", None) is None


@pytest.mark.parametrize("mode", ["rprox_renyi", "rprox_fkl", "full_tv", "full_eopd"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_peaked_and_independently_shifted_logits(mode, dtype):
    hs, ws, ht, wt, ha, wa = [x.detach().to(dtype).requires_grad_() for x in inputs(tokens=3)]
    spec = spec_for(mode)
    student_bias = torch.full((len(ws),), -1000, dtype=dtype)
    student_bias[:3] = torch.tensor([1, 2, 3], dtype=dtype)
    teacher_bias, anchor_bias = student_bias + 300, student_bias - 200
    result = full_vocab_objective_result(
        hs,
        ws,
        ht,
        wt,
        hq=ha,
        wq=wa,
        spec=spec,
        token_chunk=2,
        vocab_chunk=13,
        student_bias=student_bias,
        teacher_bias=teacher_bias,
        anchor_bias=anchor_bias,
    )
    # Project at the actual operand precision, then evaluate the independent
    # reference in FP64 to distinguish projection rounding from reduction error.
    expected = reference(
        (hs @ ws.T).double() + student_bias.double(),
        (ht @ wt.T).double() + teacher_bias.double(),
        (ha @ wa.T).double() + anchor_bias.double(),
        spec,
    ).sum()
    tolerance = 2e-6 if dtype == torch.float32 else 2e-11
    torch.testing.assert_close(result.loss_sum.double(), expected, atol=tolerance, rtol=tolerance)
    for actual, dense in zip(
        torch.autograd.grad(result.loss_sum, (hs, ws)), torch.autograd.grad(expected, (hs, ws)), strict=True
    ):
        torch.testing.assert_close(actual, dense, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("mode", ["rprox_renyi", "rprox_fkl", "full_tv", "full_eopd"])
def test_packed_sequence_reduction_and_loss_layer(mode):
    from types import SimpleNamespace

    from tensordict import TensorDict

    from verl.trainer.distillation.losses import distillation_loss
    from verl.trainer.distillation.output import FullVocabOutput
    from verl.trainer.distillation.reduction import PackedReduction
    from verl.utils import tensordict_utils as tu
    from verl.workers.config.distillation import DistillationConfig

    hs, ws, ht, wt, ha, wa = inputs(tokens=5)
    c = config(mode)
    reduction = PackedReduction(
        counts=(2, 3),
        times=torch.tensor([0, 1, 0, 1, 2]),
        actions=torch.zeros(5, dtype=torch.long),
        mode="seq-mean-token-mean",
    )
    result = full_vocab_objective_result(
        hs, ws, ht, wt, hq=ha, wq=wa, spec=c.loss_settings, reduction=reduction, token_chunk=2, vocab_chunk=13
    )
    data = TensorDict({}, batch_size=[])
    tu.assign_non_tensor(data, dp_size=2, batch_num_tokens=5, full_vocab_num_sequences=2)
    loss, _ = distillation_loss(
        SimpleNamespace(loss_agg_mode="seq-mean-token-mean"),
        DistillationConfig(distillation_loss=c),
        {"full_vocab": FullVocabOutput.from_result(result, c.loss_settings, 5)},
        data,
    )
    rows = reference(hs @ ws.T, ht @ wt.T, ha @ wa.T, c.loss_settings)
    expected = rows[:2].mean() + rows[2:].mean()
    torch.testing.assert_close(loss, expected)
    for actual, dense in zip(torch.autograd.grad(loss, (hs, ws)), torch.autograd.grad(expected, (hs, ws)), strict=True):
        torch.testing.assert_close(actual, dense, atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize("mode", ["rprox_renyi", "rprox_fkl", "full_eopd", "full_tv"])
@pytest.mark.parametrize("lam,power,decoupled,bias", [(0, 1, True, False), (1, 2, False, True), (1, 1.5, True, True)])
def test_single_projection_and_tiled_parity(monkeypatch, mode, lam, power, decoupled, bias):
    import verl.trainer.distillation.robust_prox as module

    hs, ws, ht, wt, ha, wa = inputs(tokens=5, vocab=31)
    spec = spec_for(mode, rprox_lambda=lam, rprox_power=power, rprox_decoupled=decoupled, rprox_eps=0.03)
    biases = [torch.randn_like(ws[:, 0]).requires_grad_() if bias else None for _ in range(3)]
    weights = torch.linspace(0, 1.5, 5, dtype=hs.dtype)
    params = dict(
        spec=spec,
        hq=ha,
        wq=wa,
        token_chunk=3,
        vocab_chunk=7,
        row_weights=weights,
        student_bias=biases[0],
        teacher_bias=biases[1],
        anchor_bias=biases[2],
    )
    variables = (hs, ws, biases[0]) if bias else (hs, ws)
    ref = robust_prox_result(hs, ws, ht, wt, backend="streaming", **params)
    expected = torch.autograd.grad(ref.loss_sum, variables)
    calls = []
    project = module.project

    def record(h, w):
        calls.append(len(w))
        return project(h, w)

    monkeypatch.setattr(module, "project", record)
    for cap in (768 << 20, 4500):
        monkeypatch.setattr(module, "_WORKSPACE_BYTES", cap)
        result = robust_prox_result(hs, ws, ht, wt, **params)
        torch.testing.assert_close(result.loss_sum, ref.loss_sum)
        torch.testing.assert_close(result.objective_rows, ref.objective_rows)
        torch.testing.assert_close(result.token_diagnostics, ref.token_diagnostics)
        torch.testing.assert_close(torch.autograd.grad(result.loss_sum, variables), expected)
        if cap > 4500:
            assert calls == [len(ws)] * (2 * (2 + bool(spec.anchor_payload)))
        else:
            assert max(calls) <= 7
            # At least one cached tile is reused across passes.
            assert len(calls) < 2 * 5 * (3 if mode == "full_tv" else 2) * (2 + bool(spec.anchor_payload))
        calls.clear()


def test_negative_check_is_deferred(monkeypatch):
    import verl.trainer.distillation.robust_prox as module

    original = module.nonnegative
    flags = []

    def inject(x, magnitude, *, bad_flag, **kwargs):
        flags.append(bad_flag)
        return original(x if len(flags) > 1 else x.new_full(x.shape, -1), magnitude, bad_flag=bad_flag, **kwargs)

    monkeypatch.setattr(module, "nonnegative", inject)
    hs, ws, ht, wt, *_ = inputs(tokens=3)
    with pytest.raises(FloatingPointError, match="Materially negative"):
        robust_prox_result(hs, ws, ht, wt, spec=spec_for("rprox_fkl", rprox_lambda=0), token_chunk=1)
    assert len(flags) == 3 and all(f is flags[0] for f in flags)
