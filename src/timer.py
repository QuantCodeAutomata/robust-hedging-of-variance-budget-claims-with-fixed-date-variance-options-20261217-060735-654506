"""Finite-date timer claims: deadline lattice (Theorem 3.1, (3.4)), backward recursion with maturity
penalties (Theorem 3.2, (3.5)-(3.6)) and the measure-splitting program of Proposition 3.1 on an x-grid (d = 1)."""

from fractions import Fraction as Fr
from functools import lru_cache
from typing import Callable, Sequence

import cvxpy as cp
import numpy as np
from scipy.optimize import minimize

from src import config as cfg


def deadline_lattice(B: Fr, alpha: Fr, beta: Fr, dates: Sequence[Fr]) -> tuple:
    """Exact s_ij = B - (r_j - r_i)/ell and c_ij = r_i - alpha (B - s_ij) for i <= j ((3.4)); (s_ii, c_ii) = (B, r_i)."""
    ell = beta - alpha
    assert 0 < alpha < beta and B > 0
    r = list(dates)
    assert all(r[i] < r[i + 1] for i in range(len(r) - 1)), "dates must increase"
    assert alpha * B <= r[0] and r[-1] <= beta * B, "dates must lie in [alpha B, beta B]"
    n = len(r)
    s = {(i, j): B - (r[j] - r[i]) / ell for i in range(n) for j in range(i, n)}
    c = {(i, j): r[i] - alpha * (B - s[i, j]) for i in range(n) for j in range(i, n)}
    return s, c


def make_grid(half_width: float, step: float) -> np.ndarray:
    """Uniform x-grid with nodes at (k + 1/2) step, so that jumps at x = 0 fall between nodes."""
    k = int(round(half_width / step))
    return (np.arange(-k, k) + 0.5) * step


@lru_cache(maxsize=None)
def _transition_cached(key: tuple, t_key: float) -> np.ndarray:
    half_width, step = key
    x = make_grid(half_width, step)
    if t_key <= 1e-14:
        return np.eye(len(x))
    w = np.exp(-0.5 * (x[None, :] - x[:, None]) ** 2 / t_key)
    return w / w.sum(axis=1, keepdims=True)


def transition_matrix(x: np.ndarray, t: float) -> np.ndarray:
    """Row-stochastic discretization of the Gaussian semigroup P_t (variance t) on the grid x."""
    step = float(x[1] - x[0])
    return _transition_cached((float(round(x[-1] + step / 2, 12)), step), round(float(t), 14))


def root_weights(x: np.ndarray, t: float) -> np.ndarray:
    """Grid weights of gamma_t, the law of W_t started at 0 (used for P_t g(0))."""
    if t <= 1e-14:
        w = np.zeros_like(x)
        w[np.argsort(np.abs(x))[:2]] = 0.5
        return w
    w = np.exp(-0.5 * x ** 2 / t)
    return w / w.sum()


def increasing_majorant(h: np.ndarray) -> np.ndarray:
    """h^up(x) = sup_{y <= x} h(y) on an increasing grid (long-only variant)."""
    return np.maximum.accumulate(h)


def penalized_recursion(h: Sequence[np.ndarray], lam: Sequence[float], s: dict, x: np.ndarray) -> float:
    """P_{s_1n} J_1n(0) for the recursion J_ii = h_i - lambda_i, J_ij = max{P J_{i,j-1}, P J_{i+1,j}} ((3.5))."""
    n = len(h)
    J = {(i, i): np.asarray(h[i], float) - lam[i] for i in range(n)}
    for length in range(1, n):
        for i in range(n - length):
            j = i + length
            left = transition_matrix(x, float(s[i, j - 1] - s[i, j])) @ J[i, j - 1]
            right = transition_matrix(x, float(s[i + 1, j] - s[i, j])) @ J[i + 1, j]
            J[i, j] = np.maximum(left, right)
    return float(root_weights(x, float(s[0, n - 1])) @ J[0, n - 1])


def seller_price(h: Sequence[np.ndarray], p: Sequence[float], s: dict, x: np.ndarray) -> tuple:
    """V_nu(h) = min_lambda { sum p_i lambda_i + P_{s_1n} J_1n(0) } ((3.6)); lambda_1 = 0 normalizes the
    translation invariance. Returns (value, lambda)."""
    n = len(h)
    p = np.asarray(p, float)
    assert abs(p.sum() - 1.0) < 1e-12 and (p > 0).all()

    def objective(free: np.ndarray) -> float:
        lam = np.concatenate([[0.0], free])
        return float(p @ lam + penalized_recursion(h, lam, s, x))

    if n == 1:
        return objective(np.array([])), np.zeros(1)
    best = None
    for start in (np.zeros(n - 1), np.full(n - 1, 0.1)):
        res = minimize(objective, start, method="Nelder-Mead",
                       options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 4000, "maxfev": 8000, "adaptive": True})
        res = minimize(objective, res.x, method="Nelder-Mead",
                       options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 4000, "maxfev": 8000, "adaptive": True})
        if best is None or res.fun < best.fun:
            best = res
    return float(best.fun), np.concatenate([[0.0], best.x])


def measure_split_value(h: Sequence[np.ndarray], p: Sequence[float], s: dict, x: np.ndarray) -> tuple:
    """Maximum of sum_i int h_i dm_ii over the splits of Proposition 3.1 with leaf masses p_i (linear program).
    Returns (value, leaf measures m_ii as arrays)."""
    n = len(h)
    N = len(x)
    incoming = {(0, n - 1): root_weights(x, float(s[0, n - 1]))}
    left_vars, constraints = {}, []
    for length in range(n - 1, 0, -1):
        for i in range(n - length):
            j = i + length
            m_ij = incoming[i, j]
            mL = cp.Variable(N, nonneg=True)
            left_vars[i, j] = mL
            constraints += [mL <= m_ij]
            mR = m_ij - mL
            PL = transition_matrix(x, float(s[i, j - 1] - s[i, j])).T
            PR = transition_matrix(x, float(s[i + 1, j] - s[i, j])).T
            for key, contrib in (((i, j - 1), PL @ mL), ((i + 1, j), PR @ mR)):
                incoming[key] = incoming[key] + contrib if key in incoming else contrib
    leaves = [incoming[i, i] for i in range(n)] if n > 1 else [incoming[0, 0]]
    constraints += [cp.sum(leaves[i]) == p[i] for i in range(n)]
    problem = cp.Problem(cp.Maximize(sum(np.asarray(h[i], float) @ leaves[i] for i in range(n))), constraints)
    problem.solve(solver=cp.CLARABEL)
    assert problem.status == "optimal", problem.status
    return float(problem.value), [np.asarray(l.value if hasattr(l, "value") else l, float) for l in leaves]


def recursion_price(make_h: Callable, dates: Sequence[float], p: Sequence[float], B: float, alpha: float,
                    beta: float, long_only: bool = False) -> float:
    """Seller price of the endpoint payoff make_h(r, x) by recursion (3.5)-(3.6) on two x-grid steps, with first-order
    Richardson extrapolation 2 v(fine) - v(coarse) (jump payoffs converge at first order in the grid step)."""
    s, _ = deadline_lattice(Fr(B), Fr(alpha), Fr(beta), [Fr(d) for d in dates])
    sf = {k: float(v) for k, v in s.items()}
    vals = []
    for step in cfg.E1_RICHARDSON_STEPS:
        x = make_grid(cfg.E1_GRID_HALF_WIDTH, step)
        h = [make_h(r, x) for r in dates]
        if long_only:
            h = [increasing_majorant(hi) for hi in h]
        vals.append(seller_price(h, p, sf, x)[0])
    return 2.0 * vals[1] - vals[0] if cfg.E1_RICHARDSON else vals[1]
