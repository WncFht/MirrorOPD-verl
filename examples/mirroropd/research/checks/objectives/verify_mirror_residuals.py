"""CPU/FP64 checks for training-only mirror-descent residual identities.

Finite positive categorical policies, fixed state weights, natural logarithms.
These checks verify algebra and counterexamples, not a reuse stopping threshold.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def softmax(z):
    weights = np.exp(z - z.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(2411)
    errors = {}
    comparisons = 0

    def check(name, actual, expected, tolerance=1e-10):
        nonlocal comparisons
        error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
        errors[name] = max(errors.get(name, 0.0), error)
        comparisons += 1
        if error > tolerance:
            raise AssertionError((name, error, tolerance))

    for _ in range(64):
        state = rng.dirichlet(np.ones(3))
        anchor, teacher, policy, other, following = [softmax(rng.normal(size=(3, 7))) for _ in range(5)]
        eta = 1.0 if _ % 4 == 0 else float(rng.uniform(0.1, 1.0))
        c = 1 / eta
        target = softmax((1 - eta) * np.log(anchor) + eta * np.log(teacher))

        def expectation(p, value, state=state):
            return float(state @ np.sum(p * value, axis=-1))

        def divergence(p, q, expectation=expectation):
            return expectation(p, np.log(p / q))

        def objective(p, teacher=teacher, c=c, anchor=anchor, divergence=divergence):
            return divergence(p, teacher) + (c - 1) * divergence(p, anchor)

        raw = np.log(policy / target)
        residual = raw - np.sum(policy * raw, axis=-1, keepdims=True)
        error = c * residual
        r2 = expectation(policy, residual**2)
        frozen_gradient = np.log(anchor / teacher)
        md_value = expectation(policy, frozen_gradient) + c * divergence(policy, anchor)
        check("MD_objective_equivalence", md_value, objective(policy))
        check("gap", objective(policy) - objective(target), c * divergence(policy, target))
        log_residual = np.log(policy) - (1 - eta) * np.log(anchor) - eta * np.log(teacher)
        log_residual -= np.sum(policy * log_residual, axis=-1, keepdims=True)
        check("residual_without_target_normalizer", log_residual, residual)
        check("centered", np.sum(policy * residual, axis=-1), np.zeros(3))
        check(
            "prox_three_point",
            divergence(policy, teacher) - divergence(other, teacher),
            (c - 1) * (divergence(other, anchor) - divergence(policy, anchor))
            - c * divergence(other, policy)
            + float(state @ np.sum(error * (policy - other), axis=-1)),
        )
        check(
            "MD_three_point",
            float(state @ np.sum(frozen_gradient * (policy - other), axis=-1)),
            c * (divergence(other, anchor) - divergence(other, policy) - divergence(policy, anchor))
            + float(state @ np.sum(error * (policy - other), axis=-1)),
        )
        check(
            "outer_descent",
            divergence(anchor, teacher) - divergence(policy, teacher),
            (c - 1) * divergence(policy, anchor)
            + c * divergence(anchor, policy)
            - float(state @ np.sum(error * (policy - anchor), axis=-1)),
        )
        check(
            "adjacent_policy_identity",
            objective(following) - objective(policy),
            c * (divergence(following, policy) + expectation(following, residual)),
        )
        cross_norm = np.sqrt(expectation(policy, (other / policy - 1) ** 2))
        inner = abs(float(state @ np.sum(error * (policy - other), axis=-1)))
        if inner > c * np.sqrt(r2) * cross_norm + 1e-10:
            raise AssertionError("Fisher residual Cauchy-Schwarz bound")
        z = np.log(policy)
        analytic = state[:, None] * c * policy * residual
        h = 1e-6
        numeric = np.empty_like(z)
        for index in np.ndindex(z.shape):
            direction = np.zeros_like(z)
            direction[index] = h
            numeric[index] = (objective(softmax(z + direction)) - objective(softmax(z - direction))) / (2 * h)
        check("logit_gradient_finite_difference", numeric, analytic, tolerance=5e-8)
        natural_direction = -c * residual
        derivative = (objective(softmax(z + h * natural_direction)) - objective(softmax(z - h * natural_direction))) / (
            2 * h
        )
        check("natural_flow_dissipation", derivative, -(c**2) * r2, tolerance=5e-7)
        nearby = softmax(np.log(target) + 1e-5 * rng.normal(size=target.shape))
        near_raw = np.log(nearby / target)
        near_r = near_raw - np.sum(nearby * near_raw, axis=-1, keepdims=True)
        check("local_gap_expansion", expectation(nearby, near_r**2), 2 * divergence(nearby, target), tolerance=2e-13)
        if divergence(policy, target) > divergence(policy, target) + divergence(target, policy) + 1e-12:
            raise AssertionError("Symmetric divergence gap certificate")

    saturation = []
    for epsilon in (1e-3, 1e-6, 1e-9):
        p = np.array([1 - epsilon, epsilon])
        target = np.array([0.5, 0.5])
        log_ratio = np.log(p / target)
        gap = float(p @ log_ratio)
        r2 = float(p @ (log_ratio - gap) ** 2)
        saturation.append(dict(epsilon=epsilon, gap=gap, residual_squared=r2))
    if not (saturation[-1]["gap"] > 0.69 and saturation[-1]["residual_squared"] < 1e-6):
        raise AssertionError("Small Fisher residual does not imply small gap globally")

    beta0, p0 = np.array([0.4, 0.6]), np.array([0.7, 0.3])
    beta1 = np.array([[0.2, 0.8], [0.9, 0.1]])
    p1 = np.array([[0.6, 0.4], [0.5, 0.5]])
    beta_joint, p_joint = beta0[:, None] * beta1, p0[:, None] * p1
    prefix_kl = float(np.sum(beta_joint * np.log(beta_joint / p_joint)))
    chain = float(beta0 @ np.log(beta0 / p0) + beta0 @ np.sum(beta1 * np.log(beta1 / p1), axis=-1))
    check("prefix_KL_chain_rule", prefix_kl, chain)
    tv = float(np.abs(beta_joint - p_joint).sum() / 2)
    loss = np.array([[0.1, 0.5], [0.7, 1.0]])
    expectation_gap = abs(float(np.sum((p_joint - beta_joint) * loss)))
    if expectation_gap > tv + 1e-12 or tv > np.sqrt(prefix_kl / 2) + 1e-12:
        raise AssertionError("Bounded state cost and prefix Pinsker bound")

    result = dict(
        scope="Fixed-state finite positive distributions; no neural optimizer, GPU or stopping-rule validation",
        comparisons=comparisons,
        max_absolute_errors=errors,
        saturation_counterexample=saturation,
        prefix_example=dict(prefix_kl=prefix_kl, chain_kl=chain, tv=tv, bounded_cost_gap=expectation_gap),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
