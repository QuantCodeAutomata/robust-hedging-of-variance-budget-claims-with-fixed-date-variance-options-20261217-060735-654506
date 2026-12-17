"""Exact rational certificate of the interior condition (6.10) for the February two-date
portfolio (Section 6.4, Table 5)."""

from fractions import Fraction as Fr
from typing import Sequence

from src import config as cfg
from src.two_date import rational_market, solve_exact


def central_vector(rm: dict, decimals: bool = False) -> list:
    """z_* = (1, 1, (b_1+a_1)/2, (b_2+a_2)/2) in exact arithmetic; `decimals` uses the
    five-place normalized quotes printed in Table 1 instead of the ratios 2q/k."""
    if decimals:
        b1, a1 = Fr(str(cfg.REL_BID_1)), Fr(str(cfg.REL_ASK_1))
        b2, a2 = Fr(str(cfg.REL_BID_2)), Fr(str(cfg.REL_ASK_2))
    else:
        b1, a1 = 2 * Fr("14.70") / Fr("41.5"), 2 * Fr("16.00") / Fr("41.5")
        b2, a2 = rm["bid2"], rm["ask2"]
    return [Fr(1), Fr(1), (b1 + a1) / 2, (b2 + a2) / 2]


def table5_paths(rm: dict) -> list:
    """Knots (R, A_T1, A_T2) of Table 5 as exact rationals."""
    out = []
    for r, a1, a2 in cfg.E8_PATHS:
        out.append((Fr(r), Fr(a1), rm["kappa2"] if a2 == "kappa2" else Fr(a2)))
    return out


def admissible(rm: dict, path: tuple) -> bool:
    """Rate inequalities of the knots (5.9): A_T1 in [B+nu_-(T1-R), B+nu_+(T1-R)] and
    A_T2 - A_T1 in [nu_-(T2-T1), nu_+(T2-T1)]."""
    R, a1, a2 = path
    lo1, hi1 = rm["B"] + rm["nu_m"] * (rm["T1"] - R), rm["B"] + rm["nu_p"] * (rm["T1"] - R)
    DT = rm["T2"] - rm["T1"]
    return lo1 <= a1 <= hi1 and rm["nu_m"] * DT <= a2 - a1 <= rm["nu_p"] * DT


def payoff_matrix(rm: dict, paths: Sequence[tuple]) -> list:
    """5x5 matrix whose columns are (1, Z_1, Z_2, |Z_1-1|, |Z_2-1|) of each path."""
    cols = []
    for _, a1, a2 in paths:
        z1, z2 = a1 / rm["kappa1"], a2 / rm["kappa2"]
        cols.append([Fr(1), z1, z2, abs(z1 - 1), abs(z2 - 1)])
    return [[cols[j][k] for j in range(len(cols))] for k in range(5)]


def invert_exact(M: list) -> list:
    """Exact inverse by solving M x = e_k for each unit vector."""
    n = len(M)
    cols = [solve_exact(M, [Fr(int(i == k)) for i in range(n)]) for k in range(n)]
    return [[cols[k][i] for k in range(n)] for i in range(n)]


def run_certificate(rho: Fr = Fr(cfg.E8_RHO), decimals: bool = False) -> dict:
    """Weights w = M^{-1}(1, z_*), admissibility, strict cube inequalities and mixture checks."""
    rm = rational_market()
    paths = table5_paths(rm)
    M = payoff_matrix(rm, paths)
    zstar = central_vector(rm, decimals)
    rhs = [Fr(1)] + zstar
    w = solve_exact(M, rhs)
    Minv = invert_exact(M)
    margins = [w[i] - rho * sum(abs(Minv[i][j]) for j in range(1, 5)) for i in range(5)]
    mix = [sum(M[k][i] * w[i] for i in range(5)) for k in range(5)]
    return {
        "paths": paths, "weights": w, "margins": margins, "mixture": mix, "rhs": rhs,
        "admissible": [admissible(rm, p) for p in paths],
        "weights_sum_one": sum(w) == 1,
        "positive": all(x > 0 for x in w),
        "strict_cube": all(m > 0 for m in margins),
        "inverse": Minv,
    }
