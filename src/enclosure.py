"""Numerical enclosures for the equity accrual H = R 1{W_B >= 0} under the February quotes
(Appendix C.2: three dates with binned Gaussian innovations; Appendix C.3: full maturity
interval, outer bounds U(m) and feasible-policy inner bounds)."""

from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.integrate import quad
from scipy.optimize import linprog
from scipy.special import erfcx
from scipy.stats import norm

from src import config as cfg
from src.calibration import (Market, date_vertices, duration_vertices, payoff_vectors,
                             quote_box)

# ---------------------------------------------------------------------------
# Part A: three-date binned linear programs (Appendix C.2)
# ---------------------------------------------------------------------------


def cell_edges(n: int) -> np.ndarray:
    """Normal-quantile edges z_0 = -inf < z_1 < ... < z_n = +inf of n equal-probability cells."""
    return norm.ppf(np.linspace(0.0, 1.0, n + 1))


def success_probability_bounds(market: Market, r1: float, r3: float, n: int) -> tuple:
    """Lower/upper bounds Phi((sqrt(s) z_i + sqrt(v-s) z_j)/sqrt(B-v)) on the terminal success
    probability in cell (i, j), with s = s_13 and v = s_12 = s_23 (Appendix C.2)."""
    ell, B = market.ell, market.B
    s = B - (r3 - r1) / ell
    v = B - (0.5 * (r3 - r1)) / ell
    assert 0.0 < s < v < B
    z = cell_edges(n)
    zl, zu = z[:-1], z[1:]
    lo = norm.cdf((np.sqrt(s) * zl[:, None] + np.sqrt(v - s) * zl[None, :]) / np.sqrt(B - v))
    hi = norm.cdf((np.sqrt(s) * zu[:, None] + np.sqrt(v - s) * zu[None, :]) / np.sqrt(B - v))
    return lo, hi


def three_date_lp(market: Market, box: tuple, dates: Sequence[float], n: int, sense: str,
                  favourable: bool) -> float:
    """One cell-mass linear program of Appendix C.2.

    Variables: a_i (mass of first cell i routed to [1,2]), b_ij / c_ij (masses sent to dates 1 / 3
    in cell (i,j)) and vertex masses at the three dates, tied to the leaf totals and constrained by
    the quote box (5.7). The objective is r_2/2 + sum (r_1-r_2) b_ij P_ij + (r_3-r_2) c_ij P_ij with
    P_ij the lower or upper bound of the success probability, chosen by the sign of the increment
    and `favourable` (True: the bound that enlarges the optimum, giving the outer functional)."""
    r1, r2, r3 = dates
    lo_p, hi_p = success_probability_bounds(market, r1, r3, n)
    verts, idx = date_vertices(market, dates)
    g = payoff_vectors(verts[:, 1:], market.kappas)
    nv, n2 = len(verts), n * n
    na = n
    off_b, off_c, off_x = na, na + n2, na + 2 * n2
    nvar = off_x + nv
    maximize = sense == "max"

    def pick(coef: float) -> np.ndarray:
        want_high = (coef > 0) == (maximize == favourable)
        return hi_p if want_high else lo_p

    obj = np.zeros(nvar)
    obj[off_b:off_c] = ((r1 - r2) * pick(r1 - r2)).ravel()
    obj[off_c:off_x] = ((r3 - r2) * pick(r3 - r2)).ravel()
    base = 0.5 * r2

    rows_i = np.repeat(np.arange(n), n)
    cols_j = np.arange(n2)
    # b_ij - a_i/n <= 0 ; c_ij + a_i/n <= 1/n^2
    A_b = sp.hstack([sp.csr_matrix((-np.ones(n2) / n, (cols_j, rows_i)), shape=(n2, na)),
                     sp.identity(n2, format="csr"), sp.csr_matrix((n2, n2 + nv))])
    A_c = sp.hstack([sp.csr_matrix((np.ones(n2) / n, (cols_j, rows_i)), shape=(n2, na)),
                     sp.csr_matrix((n2, n2)), sp.identity(n2, format="csr"), sp.csr_matrix((n2, nv))])
    ub_blocks, b_ub = [A_b, A_c], [np.zeros(n2), np.full(n2, 1.0 / n2)]
    lo, hi = box
    quote_rows, quote_rhs = [], []
    for k in range(g.shape[1]):
        row = np.zeros(nvar)
        row[off_x:] = g[:, k]
        if np.isfinite(hi[k]):
            quote_rows.append(row)
            quote_rhs.append(hi[k])
        if np.isfinite(lo[k]):
            quote_rows.append(-row)
            quote_rhs.append(-lo[k])
    if quote_rows:
        ub_blocks.append(sp.csr_matrix(np.array(quote_rows)))
        b_ub.append(np.array(quote_rhs))
    A_ub, b_ub = sp.vstack(ub_blocks, format="csr"), np.concatenate(b_ub)

    eq = np.zeros((3, nvar))
    eq[0, off_x:][idx == 0] = 1.0
    eq[0, off_b:off_c] = -1.0  # date-1 vertex mass = sum b
    eq[1, off_x:][idx == 2] = 1.0
    eq[1, off_c:off_x] = -1.0  # date-3 vertex mass = sum c
    eq[2, off_x:] = 1.0  # total mass one
    b_eq = np.array([0.0, 0.0, 1.0])
    bounds = [(0.0, 1.0 / n)] * na + [(0.0, None)] * (2 * n2 + nv)
    res = linprog(-obj if maximize else obj, A_ub=A_ub, b_ub=b_ub, A_eq=sp.csr_matrix(eq),
                  b_eq=b_eq, bounds=bounds, method="highs")
    if res.status == 2:
        raise ValueError("three-date program infeasible")
    assert res.status == 0, res.message
    return base + (-res.fun if maximize else res.fun)


def three_date_enclosures(market: Market, box: tuple, dates: Sequence[float], n: int) -> dict:
    """Enclosures {buyer: (lo, hi), seller: (lo, hi)} from the four linear programs; the outer
    ends are the favourable-bound programs and the inner ends the unfavourable-bound ones."""
    out = {}
    for name, sense in (("buyer", "min"), ("seller", "max")):
        inner = three_date_lp(market, box, dates, n, sense, favourable=False)
        outer = three_date_lp(market, box, dates, n, sense, favourable=True)
        out[name] = (min(inner, outer), max(inner, outer))
    return out


# ---------------------------------------------------------------------------
# Part B: outer bound U(m) (Theorem 4.4 and Appendix C.3)
# ---------------------------------------------------------------------------


def tail_prob_Z(y: np.ndarray) -> np.ndarray:
    """P(Z > y) for Z = Phi(sqrt(V/(1-V)) N): for y >= 1/2 and z = Phi^{-1}(y),
    int_0^inf w^2 phi(w)/(w^2+z^2) dw = 1/2 - (z/2) sqrt(pi/2) erfcx(z/sqrt 2); symmetry for y < 1/2."""
    y = np.asarray(y, dtype=float)
    yy = np.maximum(y, 1.0 - y)
    z = norm.ppf(yy)
    with np.errstate(invalid="ignore"):
        upper = 0.5 - 0.5 * np.sqrt(np.pi / 2.0) * z * erfcx(z / np.sqrt(2.0))
    upper = np.where(np.isinf(z), 0.0, upper)
    return np.where(y >= 0.5, upper, 1.0 - upper)


def tail_prob_Z_quad(y: float) -> float:
    """Direct quadrature of the w-integral of Appendix C.3 (cross-check of `tail_prob_Z`)."""
    yy = max(y, 1.0 - y)
    z = norm.ppf(yy)
    val, _ = quad(lambda w: w * w * norm.pdf(w) / (w * w + z * z) if (w or z) else 0.0, 0.0, np.inf,
                  epsabs=1e-13, epsrel=1e-13)
    return val if y >= 0.5 else 1.0 - val


def riemann_integral_min(q: float, cells: int) -> tuple:
    """Left and right Riemann sums of int_0^1 min{q, P(Z>y)} dy on `cells` equal cells; the
    integrand is decreasing so they bracket the integral (gap <= q/cells)."""
    y = np.linspace(0.0, 1.0, cells + 1)
    f = np.minimum(q, tail_prob_Z(y))
    return float(f[1:].sum() / cells), float(f[:-1].sum() / cells)  # right (lower), left (upper)


def U_of_m(market: Market, m: float, cells: int = cfg.E5_RIEMANN_CELLS) -> tuple:
    """Bounds (lower, upper) on U(m) = r_0/2 + D int_0^1 min{q, P(Z>y)} dy (Theorem 4.4)."""
    r0, D = market.alpha * market.B, market.ell * market.B
    q = (m - r0) / D
    assert 0.0 <= q <= 1.0
    lo, hi = riemann_integral_min(q, cells)
    return r0 / 2.0 + D * lo, r0 / 2.0 + D * hi


# ---------------------------------------------------------------------------
# Part B: feasible 32-cell policies (Appendix C.3)
# ---------------------------------------------------------------------------


def cell_mean_success(u: float, B: float, cells: int) -> np.ndarray:
    """Cell means of Phi(W_u/sqrt(B-u)) over `cells` equal-probability cells of W_u/sqrt(u),
    using E[Phi(a N); N in (c_lo, c_hi)] with the bivariate-normal identity evaluated by quadrature."""
    z = cell_edges(cells)
    a = np.sqrt(u / (B - u))
    out = np.empty(cells)
    for k in range(cells):
        val, _ = quad(lambda x: norm.cdf(a * x) * norm.pdf(x), max(z[k], -12.0), min(z[k + 1], 12.0),
                      epsabs=1e-14, epsrel=1e-12)
        out[k] = val * cells
    return out


def feasible_policy_value(market: Market, box: tuple, u: float, v0: float, cells: int,
                          sense: str) -> Optional[float]:
    """Optimum of the finite cell program of Appendix C.3 for the fixed rate v_0 until variance
    time u: in each cell k (mass 1/cells) a mixture x_kv over continuation vertices of the polytope
    (5.9) with origin (u/v_0, u); payoff sum_k Phibar_k sum_v x_kv r_v; quote constraints on the
    aggregate. Returns None if the quotes cannot be met."""
    origin = (u / v0, u)
    assert origin[0] < market.tenors[0], "u/v_0 must precede the first settlement"
    verts = duration_vertices(market, origin=origin)
    g = payoff_vectors(verts[:, 1:], market.kappas)
    nv = len(verts)
    phibar = cell_mean_success(u, market.B, cells)
    c = np.concatenate([phibar[k] * verts[:, 0] for k in range(cells)])
    if sense == "max":
        c = -c
    lo, hi = box
    A_ub, b_ub = [], []
    for kk in range(g.shape[1]):
        row = np.tile(g[:, kk], cells)
        if np.isfinite(hi[kk]):
            A_ub.append(row)
            b_ub.append(hi[kk])
        if np.isfinite(lo[kk]):
            A_ub.append(-row)
            b_ub.append(-lo[kk])
    A_eq = sp.kron(sp.identity(cells), np.ones((1, nv)), format="csr")
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq,
                  b_eq=np.full(cells, 1.0 / cells), bounds=(0, None), method="highs")
    if res.status == 2:
        return None
    assert res.status == 0, res.message
    return float(-res.fun if sense == "max" else res.fun)
