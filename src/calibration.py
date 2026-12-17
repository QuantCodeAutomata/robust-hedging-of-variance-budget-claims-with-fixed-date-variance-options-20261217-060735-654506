"""Fixed-date variance quotes and the finite vertex linear programs of Section 5
(Proposition 5.1 for duration claims, program (5.7) for a finite date set)."""

from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.optimize import linprog

from src import config as cfg

TOL = 1e-10


@dataclass(frozen=True)
class Market:
    """Variance budget, rate bounds and the quoted settlement tenors (Section 5.5)."""

    B: float
    nu_minus: float
    nu_plus: float
    tenors: tuple
    kappas: tuple
    rel_bid: tuple
    rel_ask: tuple

    @property
    def alpha(self) -> float:
        return 1.0 / self.nu_plus

    @property
    def beta(self) -> float:
        return 1.0 / self.nu_minus

    @property
    def ell(self) -> float:
        return self.beta - self.alpha

    @property
    def maturity_interval(self) -> tuple:
        return (self.B / self.nu_plus, self.B / self.nu_minus)


def february_market(vol_low: float = cfg.VOL_LOW, vol_high: float = cfg.VOL_HIGH,
                    B: float = cfg.B_SPX) -> Market:
    """February 2009 SPX market with kappa_j = T_j (k_j/100)^2 (Section 5.5).

    Relative straddle quotes are 2 q_j / k_j from the quoted volatility points (the
    Table 1 decimals are these ratios rounded to five places)."""
    tenors = (cfg.T1, cfg.T2)
    kappas = (cfg.T1 * (cfg.K1 / 100) ** 2, cfg.T2 * (cfg.K2 / 100) ** 2)
    return Market(B, vol_low ** 2, vol_high ** 2, tenors, kappas,
                  (2 * cfg.STRADDLE_BID_1 / cfg.K1, 2 * cfg.STRADDLE_BID_2 / cfg.K2),
                  (2 * cfg.STRADDLE_ASK_1 / cfg.K1, 2 * cfg.STRADDLE_ASK_2 / cfg.K2))


def quote_box(market: Market, refs: Sequence[bool] = (True, True),
              straddles: Sequence[bool] = (True, True), eps: float = 0.0,
              spread_scale: float = 1.0) -> tuple:
    """Box (lo, hi) for the payoff vector (Z_1..Z_m, |Z_1-1|..|Z_m-1|).

    Swap references give E Z_j in [1-eps, 1+eps]; straddles give the normalized bid/ask,
    with the spread scaled around its midpoint by `spread_scale`. Unquoted
    coordinates are unconstrained (+-inf)."""
    m = len(market.tenors)
    lo, hi = np.full(2 * m, -np.inf), np.full(2 * m, np.inf)
    for j in range(m):
        if refs[j]:
            lo[j], hi[j] = 1.0 - eps, 1.0 + eps
        if straddles[j]:
            mid = 0.5 * (market.rel_bid[j] + market.rel_ask[j])
            half = 0.5 * (market.rel_ask[j] - market.rel_bid[j]) * spread_scale
            lo[m + j], hi[m + j] = mid - half, mid + half
    return lo, hi


def payoff_vectors(z: np.ndarray, kappas: Sequence[float]) -> np.ndarray:
    """Rows (Z_1..Z_m, |Z_1-1|..|Z_m-1|) for total variances z of shape (n, m)."""
    Z = z / np.asarray(kappas)[None, :]
    return np.hstack([Z, np.abs(Z - 1.0)])


def _knot_rows(market: Market, r_position: int, origin: Optional[tuple] = None) -> list:
    """Rows (a, b) with a . x <= b for x = (r, z_1..z_m) from rate inequalities (5.9).

    Knots in chronological order are (0,0), (T_j, z_j) and (r, B), with r placed after
    `r_position` of the tenors. An optional `origin` (t_0, a_0) adds the known knot reached
    before the continuation (Appendix C.3 feasible policies)."""
    m = len(market.tenors)
    nvar = 1 + m
    knots = [(("c", 0.0), np.zeros(nvar), 0.0)]  # (time, value-coefficients, constant)
    if origin is not None:
        knots.append((("c", origin[0]), np.zeros(nvar), origin[1]))
    for j in range(m):
        if j == r_position:
            knots.append((("r",), np.zeros(nvar), market.B))
        coef = np.zeros(nvar)
        coef[1 + j] = 1.0
        knots.append((("c", market.tenors[j]), coef, 0.0))
    if r_position == m:
        knots.append((("r",), np.zeros(nvar), market.B))

    def time_coef(t: tuple) -> tuple:
        coef = np.zeros(nvar)
        if t[0] == "r":
            coef[0] = 1.0
            return coef, 0.0
        return coef, t[1]

    rows = []
    for (t0, v0, c0), (t1, v1, c1) in zip(knots[:-1], knots[1:]):
        tc0, tk0 = time_coef(t0)
        tc1, tk1 = time_coef(t1)
        dt_coef, dt_const = tc1 - tc0, tk1 - tk0
        da_coef, da_const = v1 - v0, c1 - c0
        # nu_- dt <= da <= nu_+ dt
        rows.append((market.nu_minus * dt_coef - da_coef, da_const - market.nu_minus * dt_const))
        rows.append((da_coef - market.nu_plus * dt_coef, market.nu_plus * dt_const - da_const))
    return rows


def _vertices(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vertices of {x : A x <= b} by enumeration of active constraint triples (bounded cells)."""
    n = A.shape[1]
    found = []
    for idx in combinations(range(len(A)), n):
        sub = A[list(idx)]
        if abs(np.linalg.det(sub)) < 1e-12:
            continue
        x = np.linalg.solve(sub, b[list(idx)])
        if np.all(A @ x <= b + 1e-9):
            found.append(x)
    if not found:
        return np.zeros((0, n))
    arr = np.array(found)
    keys = np.round(arr / 1e-9).astype(np.int64)
    _, unique = np.unique(keys, axis=0, return_index=True)
    return arr[np.sort(unique)]


def cell_vertices(market: Market, r_lo: float, r_hi: float,
                  origin: Optional[tuple] = None) -> np.ndarray:
    """Vertices (r, z_1..z_m) of the polytope of knots for r in [r_lo, r_hi], subdivided at
    the payoff faces z_j = kappa_j (Proposition 5.1). The piece must not straddle a tenor."""
    m = len(market.tenors)
    mid = 0.5 * (r_lo + r_hi)
    position = sum(1 for T in market.tenors if T <= mid)
    base = _knot_rows(market, position, origin)
    out = []
    for signs in np.ndindex(*(2,) * m):
        rows = list(base)
        for j, s in enumerate(signs):
            coef = np.zeros(1 + m)
            coef[1 + j] = 1.0 if s == 0 else -1.0
            kap = market.kappas[j]
            rows.append((coef, kap if s == 0 else -kap))
        coef = np.zeros(1 + m)
        coef[0] = 1.0
        rows.append((coef.copy(), r_hi))
        coef[0] = -1.0
        rows.append((coef, -r_lo))
        A = np.array([r[0] for r in rows])
        b = np.array([r[1] for r in rows])
        v = _vertices(A, b)
        if len(v):
            out.append(v)
    return np.vstack(out) if out else np.zeros((0, 1 + m))


def duration_vertices(market: Market, extra_breaks: Sequence[float] = (),
                      origin: Optional[tuple] = None) -> np.ndarray:
    """Union of cell vertices over the whole maturity interval I (Proposition 5.1); with an
    `origin` (t_0, a_0) the interval of reachable maturities is shifted accordingly."""
    if origin is None:
        lo, hi = market.maturity_interval
    else:
        lo = origin[0] + (market.B - origin[1]) / market.nu_plus
        hi = origin[0] + (market.B - origin[1]) / market.nu_minus
    breaks = sorted({lo, hi, *[x for x in (*market.tenors, *extra_breaks) if lo < x < hi]})
    return np.vstack([cell_vertices(market, a, b, origin) for a, b in zip(breaks[:-1], breaks[1:])])


def date_vertices(market: Market, dates: Sequence[float]) -> tuple:
    """Vertices of D(r_i) for each imposed date; returns (vertices, date index per vertex)."""
    parts, idx = [], []
    for i, r in enumerate(dates):
        v = cell_vertices(market, r, r)
        parts.append(v)
        idx.extend([i] * len(v))
    return np.vstack(parts), np.array(idx)


def solve_vertex_lp(vertices: np.ndarray, kappas: Sequence[float], box: tuple,
                    objective: np.ndarray, sense: str = "max",
                    extra_eq: Optional[tuple] = None) -> Optional[float]:
    """Optimize sum_v x_v objective_v over probability weights x with quote constraints
    lo <= sum_v x_v g(z_v) <= hi. Returns None when infeasible."""
    g = payoff_vectors(vertices[:, 1:], kappas)
    lo, hi = box
    A_ub, b_ub = [], []
    for k in range(g.shape[1]):
        if np.isfinite(hi[k]):
            A_ub.append(g[:, k])
            b_ub.append(hi[k])
        if np.isfinite(lo[k]):
            A_ub.append(-g[:, k])
            b_ub.append(-lo[k])
    A_eq = [np.ones(len(vertices))]
    b_eq = [1.0]
    if extra_eq is not None:
        A_eq.append(extra_eq[0])
        b_eq.append(extra_eq[1])
    c = -objective if sense == "max" else objective
    res = linprog(c, A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                  A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=(0, None), method="highs")
    if res.status == 2:
        return None
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    return float(-res.fun if sense == "max" else res.fun)


def duration_interval(market: Market, box: tuple, f: Callable[[np.ndarray], np.ndarray],
                      extra_breaks: Sequence[float] = ()) -> tuple:
    """Sharp (lower, upper) price of f(R) over all maturities in I (Proposition 5.1)."""
    verts = duration_vertices(market, extra_breaks)
    obj = f(verts[:, 0])
    lo = solve_vertex_lp(verts, market.kappas, box, obj, "min")
    hi = solve_vertex_lp(verts, market.kappas, box, obj, "max")
    return lo, hi


def probability_interval(market: Market, box: tuple, dates: Sequence[float], late: int = -1) -> tuple:
    """Feasible range of the mass of the date `late` under program (5.7), or (None, None)."""
    verts, idx = date_vertices(market, dates)
    ind = (idx == (late % len(dates))).astype(float)
    lo = solve_vertex_lp(verts, market.kappas, box, ind, "min")
    hi = solve_vertex_lp(verts, market.kappas, box, ind, "max")
    return lo, hi


def compatible_polytope_rows(market: Market, box: tuple, dates: Sequence[float]) -> tuple:
    """Vertex data for embedding (5.7) in a larger LP: (payoff matrix g, date index)."""
    verts, idx = date_vertices(market, dates)
    return payoff_vectors(verts[:, 1:], market.kappas), idx, verts
