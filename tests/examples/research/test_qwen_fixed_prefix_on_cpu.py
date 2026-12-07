"""Analytic invariants for the full-vocabulary fixed-position transition experiment."""

import numpy as np
import torch

from examples.mirroropd.research.studies.rkl_optimizers import qwen_fixed_prefix as study
from examples.mirroropd.research.studies.rkl_optimizers.qwen_fixed_prefix_report import paired_stats, weight


def test_full_vocabulary_metrics_and_logit_gradients():
    p = torch.tensor([[0.70, 0.20, 0.10], [0.10, 0.20, 0.70]], dtype=torch.float64)
    q = torch.tensor([[0.50, 0.40, 0.10], [0.40, 0.20, 0.40]], dtype=torch.float64)
    logits = p.log().requires_grad_()
    lp = logits.log_softmax(-1)
    values = study.measure(lp, q.log(), torch.tensor([0, 2]))
    d = dict(zip(study.metric_names(), values.T, strict=True))
    f = (q * (q.log() - lp)).sum(-1)
    r = (lp.exp() * (lp - q.log())).sum(-1)
    gf = torch.autograd.grad(f.sum(), logits, retain_graph=True)[0]
    gr = torch.autograd.grad(r.sum(), logits)[0]
    torch.testing.assert_close(d["fkl"], f)
    torch.testing.assert_close(d["rkl"], r)
    torch.testing.assert_close(d["f_l1"], gf.abs().sum(-1))
    torch.testing.assert_close(d["r_l1"], gr.abs().sum(-1))
    torch.testing.assert_close(d["tv"], 0.5 * (p - q).abs().sum(-1))
    for eps in study.EPSILONS:
        torch.testing.assert_close(d[f"p_A_{eps}"] + d[f"p_B_{eps}"] + d[f"p_C_{eps}"], torch.ones(2, dtype=p.dtype))
        torch.testing.assert_close(d[f"q_A_{eps}"] + d[f"q_B_{eps}"] + d[f"q_C_{eps}"], torch.ones(2, dtype=p.dtype))
        assert (d[f"tv_extreme_{eps}"] <= d["tv"] + 1e-10).all()


def test_kl_improvement_does_not_imply_tv_improvement_at_fixed_q():
    q = torch.tensor([[0.98, 0.01, 0.01]], dtype=torch.float64)
    p0 = torch.tensor([[0.99, 0.009999, 0.000001]], dtype=torch.float64)
    p1 = torch.tensor([[0.96, 0.02, 0.02]], dtype=torch.float64)
    a = study.measure(p0.log(), q.log(), torch.tensor([0]))
    b = study.measure(p1.log(), q.log(), torch.tensor([0]))
    assert b[0, 0] > a[0, 0]
    assert b[0, 1] < a[0, 1]
    assert b[0, 2] < a[0, 2]


def test_identity_has_unique_receipt_for_vectors_and_tables(tmp_path):
    table = tmp_path / "test.parquet"
    vector = tmp_path / "test.pt"
    study.artifact(vector, torch.tensor([1]), "vector")
    table.write_text("table evidence")
    study.immutable(table.with_name(table.name + ".receipt.json"), dict(identity="table", sha256=study.core.sha(table)))
    assert study.verified(table, "table")
    assert study.verified(vector, "vector")


def test_balanced_pool_weights_and_paired_gain_harm():
    pool = []
    for family, sources in [("initial", 1), ("teacher", 1), ("rkl", 10), ("fkl", 10)]:
        for source in range(sources):
            for question in range(30):
                pool.append(dict(family=family, source=f"{family}-{source}", response_ids=[0] * (question + 1)))
    total = sum(weight(r, pool) * len(r["response_ids"]) for r in pool)
    assert np.isclose(total, 1)
    for family in ("initial", "teacher", "rkl", "fkl"):
        assert np.isclose(sum(weight(r, pool) * len(r["response_ids"]) for r in pool if r["family"] == family), 0.25)
    stats = paired_stats(np.array([0.4, 0.1, 0.2, 0.3]), np.array([0.2, 0.2, 0.2, 0.3001]), 0.25, 0.001)
    assert np.isclose(stats["improved"] + stats["stable"] + stats["regressed"], 1)
    assert np.isclose(stats["gross_gain"] - stats["gross_harm"], stats["net_reduction"])
    assert study.select_positions(1) == [0]
    assert study.select_positions(5) == [0, 1, 2, 3, 4]


def test_report_pipeline_with_paired_synthetic_histories(tmp_path, monkeypatch):
    from examples.mirroropd.research.studies.rkl_optimizers import qwen_fixed_prefix_report as report

    pool = [
        dict(
            family=f,
            source=f,
            question=f"q{i}",
            dataset="math",
            response_ids=[0, 1],
            selected_positions=[0, 1],
            finish_reason="stop",
        )
        for i, f in enumerate(report.FAMILIES)
    ]
    specs = [dict(name="initial", arm="initial", update=0, model=dict(path="unused"))]
    for arm in ("rkl", "fkl"):
        specs.extend(dict(name=f"{arm}-u{u:03d}", arm=arm, update=u, model=dict(path="unused")) for u in study.UPDATES)
    plan = dict(scorers=specs)
    run = tmp_path / "run"
    owner = tmp_path / "owner"
    data = owner / "data/fixed-prefix"
    fig = owner / "figures/fixed-prefix"
    data.mkdir(parents=True)
    fig.mkdir(parents=True)
    monkeypatch.setattr(report, "RUN", run)
    monkeypatch.setattr(report, "OWNER", owner)
    monkeypatch.setattr(report, "DATA", data)
    monkeypatch.setattr(report, "FIG", fig)
    monkeypatch.setattr(report, "weight", lambda row, pool: 0.125)
    study.core.write(run / "plan.json", plan)
    study.core.write(run / "pool.json", pool)
    study.core.write(
        run / "pool-complete.json", dict(sha256=study.core.sha(run / "pool.json"), histories=4, sources=4, tokens=8)
    )
    study.core.write(run / "selection.json", {})
    study.core.write(run / "execution-source.json", {})
    (owner / "controls.md").write_text("<!-- fixed-prefix-transitions:start -->\n<!-- fixed-prefix-transitions:end -->")
    q = torch.tensor([[0.5, 0.3, 0.2], [0.3, 0.3, 0.4]], dtype=torch.float32).log()
    frames = {}
    for spec in specs:
        p = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]], dtype=torch.float32)
        alpha = spec["update"] / 1200
        p = (1 - alpha) * p + alpha * q.exp()
        lp = p.log()
        values = study.measure(lp, q, torch.tensor([0, 1])).numpy()
        import pandas as pd

        frame = pd.DataFrame(values, columns=study.metric_names())
        frame["position"] = [1, 2]
        frame["token_id"] = [0, 1]
        frames[spec["name"]] = frame
        study.core.write(run / spec["name"] / "score-complete.json", dict(histories=4, tokens=8))
        for number in range(4):
            path = run / spec["name"] / "tokens" / f"{number:04d}.pt"
            study.artifact(path, dict(positions=[0, 1], logp=lp), "synthetic")
    for number in range(4):
        study.artifact(run / "teacher" / f"{number:04d}.pt", dict(selected_logq=q), "synthetic")
    monkeypatch.setattr(report, "read_frame", lambda spec, number: frames[spec["name"]])
    from types import SimpleNamespace

    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: SimpleNamespace(decode=lambda v: str(v))
    )
    report.render()
    content = (owner / "controls.md").read_text()
    assert "{{" not in content
    assert "gross gain" in content
    assert (fig / "trajectories.png").exists()
    assert (run / "report-complete.json").exists()


def test_grouped_query_efficient_attention_matches_causal_reference():
    from types import SimpleNamespace

    torch.manual_seed(810)
    q = torch.randn(1, 4, 23, 8, dtype=torch.float32)
    k = torch.randn(1, 2, 23, 8, dtype=torch.float32)
    v = torch.randn(1, 2, 23, 8, dtype=torch.float32)
    actual, _ = study.efficient_fp32_attention(SimpleNamespace(num_key_value_groups=2), q, k, v, None, 8**-0.5)
    kk, vv = k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)
    logits = q @ kk.transpose(-1, -2) * 8**-0.5
    mask = torch.ones(23, 23, dtype=torch.bool).tril()
    expected = (logits.masked_fill(~mask, -torch.inf).softmax(-1) @ vv).transpose(1, 2)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    changed = v.clone()
    changed[:, :, 12:] = 100
    future, _ = study.efficient_fp32_attention(SimpleNamespace(num_key_value_groups=2), q, k, changed, None, 8**-0.5)
    torch.testing.assert_close(actual[:, :12], future[:, :12])
