"""Controls distinguish local output geometry from a shared empirical function span."""

import numpy as np
import torch

from examples.mirroropd.research.studies.rkl_optimizers.qwen_rq_experiments import (
    geometry,
    gradients,
    metrics,
    normalize,
    solve,
)


def test_tv_logit_gradient_and_probability_oracle():
    z = torch.tensor([[2.0, -1.0, 0.4, -5.0]], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([[0.1, 0.5, 0.3, 0.1]], dtype=torch.float64)
    lp = z.log_softmax(-1)
    value = (lp.exp() - q).abs().sum() / 2
    derivative = torch.autograd.grad(value, z)[0].numpy()
    np.testing.assert_allclose(gradients(lp.detach().numpy(), q.log().numpy())["TV"], derivative, atol=1e-12)
    start = metrics(lp.detach().numpy(), q.log().numpy())
    for alpha in (0.0, 0.1, 0.3, 1.0):
        updated = np.log((1 - alpha) * lp.detach().exp().numpy() + alpha * q.numpy())
        observed = metrics(updated, q.log().numpy())
        np.testing.assert_allclose(observed["tv"], (1 - alpha) * start["tv"], atol=1e-12)
        assert all((observed[m] <= start[m] + 1e-12).all() for m in ("rkl", "fkl"))


def test_weighted_span_and_shared_conflict_are_distinct():
    lp = normalize(np.array([[0.5, -0.5], [0.5, -0.5]]))
    lq = normalize(np.array([[2.0, -2.0], [-1.0, 1.0]]))
    basis = np.array([[[1.0, -1.0], [1.0, -1.0]]])
    x, mass, gram, target, yy = geometry(lp, lq, basis)
    local = solve(gram, target)
    delta = np.einsum("nk,knv->nv", local, x)
    y = lq - lp
    y -= (mass * y).sum(-1, keepdims=True)
    local_error = (mass * (y - delta) ** 2).sum(-1)
    assert local_error.max() < 1e-6
    shared = solve(gram.mean(0), target.mean(0))
    shared_error = (mass * (y - np.einsum("k,knv->nv", shared, x)) ** 2).sum(-1)
    assert shared_error.mean() > yy.mean() * 0.5
    np.testing.assert_allclose(gram, np.swapaxes(gram, -1, -2), atol=1e-12)


def test_report_routes_preserve_rq_prose_when_a_legacy_publisher_updates(tmp_path, monkeypatch):
    from examples.mirroropd.research.studies.rkl_optimizers import loss_report_paths as paths

    owner = tmp_path / "loss-gradient"
    owner.mkdir()
    page = owner / "geometry.md"
    page.write_text("# RQ4\n\nEditorial conclusions must survive.\n")
    source = tmp_path / "rq-evidence" / "geometry.md.in"
    source.parent.mkdir()
    source.write_text("Historical setting\n<!-- audit:start -->\nold\n<!-- audit:end -->\n")
    refreshed = []
    monkeypatch.setattr(paths, "OWNER", owner)
    monkeypatch.setattr(paths, "report_input", lambda name: source)
    monkeypatch.setattr(paths, "refresh_rq_reports", lambda: refreshed.append(True))
    paths.replace_report_section(page, "audit", "New measured evidence")
    assert "New measured evidence" in source.read_text()
    assert "Historical setting" in source.read_text()
    assert page.read_text() == "# RQ4\n\nEditorial conclusions must survive.\n"
    assert refreshed == [True]


def test_report_headings_do_not_route_generated_response_text():
    from examples.mirroropd.research.studies.rkl_optimizers.qwen_rq_report import headings

    text = "# Study\n```text\n## A generated answer\n```\n## Evidence\n~~~\n### Another answer\n~~~\n"
    assert [title for _, title in headings(text)] == ["Study", "Evidence"]


def test_probability_path_and_variational_common_descent():
    from examples.mirroropd.research.studies.rkl_optimizers.qwen_direction_controls import common_direction

    p = np.array([0.0556, 0.9418, 0.0026])
    q = np.array([0.000124, 0.011529, 0.988347])
    g = gradients(np.log(p), np.log(q))
    matrix = np.stack([g[m] for m in ("RKL", "FKL", "TV")])
    # A real directional conflict, even for independent logits at one prefix.
    assert g["RKL"] @ g["FKL"] < 0
    fisher = np.diag(p) - np.outer(p, p)
    assert (fisher @ -g["FKL"])[0] > 0  # Already overestimated candidate gains more mass.
    direction, coefficients, margin = common_direction(matrix)
    np.testing.assert_allclose(np.linalg.norm(direction), 1, atol=1e-10)
    np.testing.assert_allclose(coefficients.sum(), 1, atol=1e-10)
    assert margin > 0
    assert (matrix @ direction < 0).all()
    path = q / p - 1
    np.testing.assert_allclose(fisher @ path, q - p, atol=1e-13)
    start = metrics(np.log(p), np.log(q))
    np.testing.assert_allclose(g["RKL"] @ path, -start["rkl"] - start["fkl"], atol=1e-12)
    np.testing.assert_allclose(g["FKL"] @ path, 1 - np.sum(q * q / p), atol=1e-12)
    np.testing.assert_allclose(g["TV"] @ path, -start["tv"], atol=1e-12)


def test_common_direction_is_invariant_to_positive_objective_scales():
    from examples.mirroropd.research.studies.rkl_optimizers.qwen_direction_controls import common_direction

    rows = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.2, 0.8, -1.0]])
    a, _, _ = common_direction(rows)
    b, _, _ = common_direction(rows * np.array([0.01, 100, 3])[:, None])
    np.testing.assert_allclose(a, b, atol=1e-8)
