"""Sampled-variance error allowances of Proposition 6.1 and the quantity d_n of (6.7)."""

import math
from typing import Sequence

import numpy as np


def e1_allowance(gaps: Sequence[float], nu_plus: float) -> float:
    """e_1(T) = nu_+^{3/2} sum d_i^{3/2} + (1/4) nu_+^2 sum d_i^2 (Proposition 6.1)."""
    d = np.asarray(gaps, dtype=float)
    return float(nu_plus ** 1.5 * np.sum(d ** 1.5) + 0.25 * nu_plus ** 2 * np.sum(d ** 2))


def e2_allowance(gaps: Sequence[float], nu_plus: float) -> float:
    """e_2(T) = e_1(T) + sqrt(2) nu_+ (sum d_i^2)^{1/2} (Proposition 6.1)."""
    d = np.asarray(gaps, dtype=float)
    return e1_allowance(d, nu_plus) + math.sqrt(2.0) * nu_plus * math.sqrt(float(np.sum(d ** 2)))


def d_n_bound(gaps: Sequence[float], nu_plus: float) -> float:
    """d_n = e_1 + 2 sqrt(2) nu_+ (sum d_i^2)^{1/2} + nu_+ delta_n, delta_n = max gap (formula (6.7))."""
    d = np.asarray(gaps, dtype=float)
    return e1_allowance(d, nu_plus) + 2.0 * math.sqrt(2.0) * nu_plus * math.sqrt(float(np.sum(d ** 2))) \
        + nu_plus * float(d.max())


def uniform_gaps(T: float, n: int) -> np.ndarray:
    """n equal fixing gaps on [0, T]."""
    assert n >= 1 and T > 0
    return np.full(n, T / n)


def uniform_allowances(T: float, n: int, nu_plus: float) -> dict:
    """Closed forms for equal gaps d = T/n: sum d^{3/2} = n d^{3/2}, sum d^2 = n d^2."""
    g = uniform_gaps(T, n)
    return {"e1": e1_allowance(g, nu_plus), "e2": e2_allowance(g, nu_plus), "d_n": d_n_bound(g, nu_plus)}
