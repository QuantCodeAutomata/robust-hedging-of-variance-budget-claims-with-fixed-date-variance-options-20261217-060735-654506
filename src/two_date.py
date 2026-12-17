"""Two-date equity-contingent accrual H = R 1{W_B >= 0}: conditional prices (5.10), analytic
probability bounds (C.1), affine reference-uncertainty formulas (Table 4) and the exact
rational certificates of Appendix C.1."""

from fractions import Fraction as Fr
from typing import Sequence

import numpy as np
from scipy import integrate
from scipy.stats import norm

from src import config as cfg
from src.calibration import Market


def decision_time(market: Market, r1: float, r2: float) -> float:
    """Latest decision time s = B - (r_2 - r_1)/ell (formula (3.4))."""
    return market.B - (r2 - r1) / market.ell


def price_given_p(market: Market, r1: float, r2: float, p: float, sign: int) -> float:
    """Sharp conditional price of H for late-date probability p, formula (5.10):
    r_1/2 + (r_2 - r_1) int_{Phi^{-1}(1-p)}^inf Phi(sign z sqrt(s/(B-s))) phi(z) dz.
    sign=+1 is the seller's (upper) price and sign=-1 the buyer's (lower) price."""
    assert sign in (1, -1) and 0.0 <= p <= 1.0
    s = decision_time(market, r1, r2)
    a = np.sqrt(s / (market.B - s))
    lower = norm.ppf(1.0 - p) if p < 1.0 else -np.inf
    val, _ = integrate.quad(lambda z: norm.cdf(sign * a * z) * norm.pdf(z), max(lower, -12.0), 12.0,
                            epsabs=1e-13, epsrel=1e-13, limit=200)
    return r1 / 2.0 + (r2 - r1) * val


def price_interval(market: Market, r1: float, r2: float, p_min: float, p_max: float) -> tuple:
    """Calibrated price interval [lower(p_min), upper(p_max)]; both prices increase in p."""
    return price_given_p(market, r1, r2, p_min, -1), price_given_p(market, r1, r2, p_max, +1)


def chord_constants(market: Market, dates: Sequence[float]) -> dict:
    """l_i, u_i, k_*, d of Appendix C.1 for the near tenor T_1."""
    k1 = market.kappas[0]
    l = [(market.B + market.nu_minus * (market.tenors[0] - r)) / k1 for r in dates]
    u = [(market.B + market.nu_plus * (market.tenors[0] - r)) / k1 for r in dates]
    k_star = (u[0] - 1.0) / (u[0] - l[0])
    d = 0.5 * market.rel_bid[0]
    return {"l": l, "u": u, "k_star": k_star, "d": d}


def analytic_probability_bounds(market: Market, dates: Sequence[float], eps: float = 0.0) -> tuple:
    """Endpoints (C.1) of the late-date probability and their affine extension in the
    half-width eps of the swap references (Table 4)."""
    c = chord_constants(market, dates)
    l1, l2, u1, ks, d = c["l"][0], c["l"][1], c["u"][0], c["k_star"], c["d"]
    p_lo0 = (d / ks - (1.0 - l1)) / (l1 - l2)
    p_hi0 = 1.0 - d / (u1 - 1.0)
    p_lo = p_lo0 - abs(1.0 / (2.0 * ks) - 1.0) / (l1 - l2) * eps
    p_hi = p_hi0 + eps / (2.0 * (u1 - 1.0))
    return p_lo, p_hi


def chord_straddle_bound(market: Market, r_early: float, r_late: float) -> float:
    """Chord bound E|Z_1 - 1| <= 2(1-L)(U-1)/(U-L) under either structural date (Appendix C.1)."""
    k1 = market.kappas[0]
    L = (market.B + market.nu_minus * (market.tenors[0] - r_late)) / k1
    U = (market.B + market.nu_plus * (market.tenors[0] - r_early)) / k1
    if not (L <= 1.0 <= U):
        raise ValueError("chord bound requires L <= 1 <= U")
    return 2.0 * (1.0 - L) * (U - 1.0) / (U - L)


# ----------------------------------------------------------------------------
# Exact rational certificates (Appendix C.1)
# ----------------------------------------------------------------------------

def _fr(x: str) -> Fr:
    return Fr(x)


def rational_market() -> dict:
    """All February inputs as exact rationals."""
    B, nm, npl = _fr("0.07"), _fr("0.04"), _fr("0.49")
    T1, T2 = _fr("0.8685"), _fr("1.8675")
    k1, k2 = _fr("0.415"), _fr("0.395")
    kap1, kap2 = T1 * k1 ** 2, T2 * k2 ** 2
    return {
        "B": B, "nu_m": nm, "nu_p": npl, "T1": T1, "T2": T2, "kappa1": kap1, "kappa2": kap2,
        "d": _fr("14.70") / _fr("41.5"), "bid2": 2 * _fr("13.85") / _fr("39.5"),
        "ask2": 2 * _fr("15.50") / _fr("39.5"), "r": (_fr("0.25"), _fr("0.75")),
    }


def solve_exact(M: list, rhs: list) -> list:
    """Gauss-Jordan elimination over Fractions; raises on a singular matrix."""
    n = len(M)
    A = [list(row) + [rhs[i]] for i, row in enumerate(M)]
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] != 0), None)
        if piv is None:
            raise ZeroDivisionError("singular matrix")
        A[col], A[piv] = A[piv], A[col]
        inv = 1 / A[col][col]
        A[col] = [v * inv for v in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [a - f * b for a, b in zip(A[r], A[col])]
    return [A[i][n] for i in range(n)]


def path_columns(rm: dict, paths: Sequence[tuple]) -> tuple:
    """Columns (1, Z_1, Z_2, |Z_1-1|, |Z_2-1|) for paths (i, a-kind, w-kind); returns
    (matrix rows, early/late index per path)."""
    B, T1, T2 = rm["B"], rm["T1"], rm["T2"]
    DT = T2 - T1
    cols, dates = [], []
    for i, akind, w in paths:
        r = rm["r"][i - 1]
        a = B + (rm["nu_m"] if akind == "-" else rm["nu_p"]) * (T1 - r)
        A2 = rm["kappa2"] if w == "*" else a + (rm["nu_m"] if w == "-" else rm["nu_p"]) * DT
        z1, z2 = a / rm["kappa1"], A2 / rm["kappa2"]
        cols.append([Fr(1), z1, z2, abs(z1 - 1), abs(z2 - 1)])
        dates.append(i)
    M = [[cols[j][k] for j in range(len(cols))] for k in range(5)]
    return M, dates


LOWER_PATHS = ((1, "-", "-"), (1, "-", "*"), (1, "+", "-"), (1, "+", "+"), (2, "-", "-"))
UPPER_PATHS = ((1, "+", "-"), (1, "+", "+"), (2, "-", "-"), (2, "-", "+"), (2, "+", "-"))


def certificate(eps: Fr, lower: bool) -> dict:
    """Weights of the five-path certificate for the lower (True) or upper probability endpoint
    at reference half-width eps; the right side is (1, 1+t, 1, 2d, a_2^str), t = +-eps."""
    rm = rational_market()
    paths = LOWER_PATHS if lower else UPPER_PATHS
    M, dates = path_columns(rm, paths)
    t = eps if lower else -eps
    rhs = [Fr(1), 1 + t, Fr(1), 2 * rm["d"], rm["ask2"]]
    w = solve_exact(M, rhs)
    return {"weights": w, "late_mass": sum(wi for wi, i in zip(w, dates) if i == 2), "matrix": M,
            "dates": dates, "paths": paths, "rhs": rhs}


def certificate_checks(eps: Fr, lower: bool) -> dict:
    """Positivity (> 1/50), chord equality (lower list) and early-call property (upper list)."""
    rm = rational_market()
    cert = certificate(eps, lower)
    kap1 = rm["kappa1"]
    l = [(rm["B"] + rm["nu_m"] * (rm["T1"] - r)) / kap1 for r in rm["r"]]
    u = [(rm["B"] + rm["nu_p"] * (rm["T1"] - r)) / kap1 for r in rm["r"]]
    ks = (u[0] - 1) / (u[0] - l[0])
    z1 = cert["matrix"][1]
    early_call = [max(z - 1, Fr(0)) for z, i in zip(z1, cert["dates"]) if i == 1]
    late_call = [max(z - 1, Fr(0)) for z, i in zip(z1, cert["dates"]) if i == 2]
    ok_pos = all(w > Fr(1, 50) for w in cert["weights"])
    if lower:
        chord_eq = all(
            max(z - 1, Fr(0)) == (ks * (z - l[i - 1]) if i == 1 else Fr(0))
            or (i == 2 and max(z - 1, Fr(0)) == 0)
            for z, i in zip(z1, cert["dates"]))
        chord_tight = all(
            (ks * (z - l[0]) if i == 1 else ks * (z - l[1])) >= max(z - 1, Fr(0))
            for z, i in zip(z1, cert["dates"]))
        return {"positive": ok_pos, "chord_equality": chord_eq, "chord_valid": chord_tight,
                "late_mass": cert["late_mass"]}
    return {"positive": ok_pos, "early_call_is_u1_minus_1": all(c == u[0] - 1 for c in early_call),
            "late_calls_zero": all(c == 0 for c in late_call), "late_mass": cert["late_mass"]}
