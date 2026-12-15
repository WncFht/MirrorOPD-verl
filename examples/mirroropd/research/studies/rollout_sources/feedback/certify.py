# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Computer-assisted proof of the one-dimensional dynamics using interval enclosures."""

import json
from fractions import Fraction

from mpmath import iv
from panel import ROOT

iv.dps = 28


class Dual:
    def __init__(self, v, d=0):
        self.v = iv.mpf(v)
        self.d = iv.mpf(d)

    def __add__(self, a):
        a = dual(a)
        return Dual(self.v + a.v, self.d + a.d)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.v, -self.d)

    def __sub__(self, a):
        return self + (-a)

    def __rsub__(self, a):
        return (-self) + a

    def __mul__(self, a):
        a = dual(a)
        return Dual(self.v * a.v, self.d * a.v + self.v * a.d)

    __rmul__ = __mul__

    def __truediv__(self, a):
        a = dual(a)
        return Dual(self.v / a.v, (self.d * a.v - self.v * a.d) / (a.v**2))

    def __rtruediv__(self, a):
        return dual(a) / self

    def __pow__(self, n):
        assert n >= 1 and isinstance(n, int)
        return Dual(self.v**n, n * (self.v ** (n - 1)) * self.d)


def dual(a):
    return a if isinstance(a, Dual) else Dual(a)


def exp(a):
    a = dual(a)
    t = iv.exp(a.v)
    return Dual(t, t * a.d)


def sigmoid(x):
    return 1 / (1 + exp(-x))


def dyadic(c, k):
    a = exp(-c / 512)
    r = Dual(1)
    for _ in range(k):
        r = r * (1 + a)
        a = a**2
    return r, a


def field(x, loss, mode):
    p = sigmoid(8 * x**2)
    if mode == "S0":
        p = sigmoid(Dual(32) / 25)
    if mode == "teacher":
        p = sigmoid(8)

    def d(z, t):
        q = sigmoid(z)
        return sigmoid(t) - q if loss == "fkl" else q * (1 - q) * (t - z)

    def c(z, t):
        # On [-1,1], |3(x-2x^3)|<=3 and all other logits lie inside their targets.
        return (sigmoid(t) - sigmoid(z)) * sigmoid(abs(t)) * t

    F = 16 * x * d(8 * x**2, 8)
    h = 32 * x**3 * d(8 * x**4, 8)
    u = 3 * (x - 2 * x**3)
    v = 3 * (1 - 6 * x**2) * d(u, -3)
    w = 3 * d(3 * x, 3)
    if mode in ["S", "S0", "teacher"]:
        return (F + (1 - p) * (512 * v + 128 * h) + p * 512 * w) / 641
    start = exp(-c(8 * x**2, 8) / 512)
    a0, s = dyadic(c(8 * x**4, 8), 7)
    a1 = Dual(128)
    m0, _ = dyadic(c(u, -3), 9)
    m1, _ = dyadic(c(3 * x, 3), 9)
    b0, b1 = m0 * s, m1
    h0, h1 = h, Dual(0)
    if mode == "reverse":
        h0, h1 = h1, h0
        b0, b1 = m0, m1 * s
        a0, a1 = a1, a0
    elif mode == "position":
        a0 = a1 = (1 - p) * a0 + p * a1
        b0 = b1 = (1 - p) * b0 + p * b1
    else:
        assert mode == "soft"
    return (F + start * ((1 - p) * (a0 * h0 + b0 * v) + p * (a1 * h1 + b1 * w))) / (
        1 + start * ((1 - p) * (a0 + b0) + p * (a1 + b1))
    )


def number(q):
    return iv.mpf(q.numerator) / q.denominator


def bound(loss, mode):
    # F(target)=0 by exact cancellation for S/position, or identical teacher logits at 1.
    target = 0 if mode in ["S", "position", "reverse"] else 1
    pending = [(Fraction(-2, 5) if mode != "reverse" else Fraction(-1), Fraction(target))]
    if mode == "positive":
        pending = [(Fraction(1, 4), Fraction(1))]
    count = 0
    lower = 20.0
    upper = -20.0
    while pending:
        a, b = pending.pop()
        lo, hi = number(a), number(b)
        x = Dual(iv.mpf([lo.a, hi.b]), 1)
        f = field(x, loss, "S" if mode == "positive" else mode)
        if mode == "reverse":
            y = x + f / 20
            ok = y.v.a > -1 and y.v.b < 0
            r = y.v
        else:
            # On the cell touching the target use the mean value theorem.
            r = -f.d if b == target else f.v / (target - x.v)
            ok = r.a > 0 and r.b < 20
        if ok:
            count += 1
            lower = min(lower, float(r.a))
            upper = max(upper, float(r.b))
            continue
        if b - a < Fraction(1, 2**24):
            raise RuntimeError([loss, mode, a, b, r])
        m = (a + b) / 2
        pending.extend([(a, m), (m, b)])
    return dict(
        loss=loss,
        mode=mode,
        cells=count,
        lower=lower,
        upper=upper,
        quantity="next_state" if mode == "reverse" else "field_over_target_gap",
    )


if __name__ == "__main__":
    result = []
    for loss in ["fkl", "rkl"]:
        for mode in ["S", "S0", "teacher", "soft", "position", "reverse", "positive"]:
            v = bound(loss, mode)
            print(v, flush=True)
            result.append(v)
    (ROOT / "intervals.json").write_text(json.dumps(result, indent=2) + "\n")
