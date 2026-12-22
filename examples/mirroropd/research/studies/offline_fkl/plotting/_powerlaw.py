# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared log reader and nonnegative residual-floor model for the two FSL extrapolations."""

import json

import numpy as np
from scipy.optimize import curve_fit

from examples.mirroropd.paths import models_root


def metrics(run):
    with (models_root() / run / "metrics.jsonl").open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def powerlaw(x, floor, amplitude, exponent):
    return floor + amplitude * x ** (-exponent)


def fit(x, y):
    params, _ = curve_fit(powerlaw, x, y, p0=(0.04, 0.2, 0.15), bounds=(0, np.inf))
    r2 = 1 - np.sum((y - powerlaw(x, *params)) ** 2) / np.sum((y - y.mean()) ** 2)
    return params, r2
