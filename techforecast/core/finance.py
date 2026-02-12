from __future__ import annotations

import math


def crf(r: float, L: float) -> float:
    """Capital recovery factor."""
    if L <= 0:
        raise ValueError("L must be positive")
    if abs(r) < 1e-12:
        return 1.0 / L
    if r <= -1.0:
        raise ValueError("r must be > -1")
    a = (1.0 + r) ** L
    return r * a / (a - 1.0)


def pv_factor(r: float, t: float) -> float:
    """Present value factor for a cashflow at year t (t>=0)."""
    if t < 0:
        raise ValueError("t must be >=0")
    if r <= -1.0:
        raise ValueError("r must be > -1")
    return 1.0 / ((1.0 + r) ** t)


def pv_sum_uniform(r: float, L: int) -> float:
    """Sum_{t=1..L} 1/(1+r)^t."""
    if L <= 0:
        return 0.0
    if abs(r) < 1e-12:
        return float(L)
    return (1.0 - (1.0 + r) ** (-L)) / r


def pv_sum_degrading(r: float, L: int, d: float) -> float:
    """Sum_{t=1..L} (1-d)^{t-1} /(1+r)^t."""
    if L <= 0:
        return 0.0
    if r <= -1.0:
        raise ValueError("r must be > -1")
    # Closed form for geometric series:
    # term_t = (1-d)^{t-1} /(1+r)^t = (1/(1+r)) * ((1-d)/(1+r))^{t-1}
    ratio = (1.0 - d) / (1.0 + r)
    first = 1.0 / (1.0 + r)
    if abs(ratio - 1.0) < 1e-12:
        return first * float(L)
    return first * (1.0 - ratio ** L) / (1.0 - ratio)
