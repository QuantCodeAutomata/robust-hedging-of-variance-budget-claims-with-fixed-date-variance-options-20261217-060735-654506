"""Exp 1: backward recursion and measure splits for timer claims with finitely many admissible maturities
(Theorems 3.1-3.2, Proposition 3.1, formulas (4.6)-(4.7), Appendix C.2, Corollary 2.1)."""

import math
from fractions import Fraction as Fr

import numpy as np
import QuantLib as ql
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from src import config as cfg
from src.report import save_rows
from src.timer import deadline_lattice, make_grid, measure_split_value, recursion_price, seller_price

TOL = 5e-4  # numerical tolerance for agreement with closed forms after Richardson extrapolation


def check(group: str, name: str, value: float, ref: float, tol: float = TOL, **extra) -> dict:
    """Comparison row against a closed-form value (paper formula)."""
    err = abs(value - ref)
    return {"group": group, "metric": name, "value": float(value), "paper": float(ref), "abs_error": float(err),
            "verdict": "reproduced" if err <= tol else "not reproduced", **extra}


def lattice_rows() -> list:
    """Exact rational check of (3.4): c_ij = r_i - alpha(B - s_ij) = r_j - beta(B - s_ij)."""
    B, a, b = Fr(1), Fr(1, 2), Fr(3, 2)
    dates = [Fr(1, 2), Fr(5, 8), Fr(1), Fr(5, 4), Fr(3, 2)]
    s, c = deadline_lattice(B, a, b, dates)
    ok = all(c[i, j] == dates[j] - b * (B - s[i, j]) for i in range(5) for j in range(i, 5))
    ok_s = all(s[i, j - 1] >= s[i, j] and s[i + 1, j] >= s[i, j] for i in range(5) for j in range(i + 1, 5))
    return [{"group": "lattice", "metric": "c_ij_identity_exact", "value": float(ok), "paper": 1.0, "verdict": "reproduced" if ok else "not reproduced"},
            {"group": "lattice", "metric": "child_deadlines_not_before_parent", "value": float(ok_s), "paper": 1.0,
             "verdict": "reproduced" if ok_s else "not reproduced"}]


def digital_rows() -> list:
    """Two-date digital timer coupon vs (4.7): sup = m/2 + b/(2 pi) arcsin sqrt(1 - b/D), inf with reversed sign."""
    rows = []
    for B in cfg.E1_BUDGETS:
        a, bt = cfg.E1_ALPHA, cfg.E1_BETA
        D = (bt - a) * B
        for frac in cfg.E1_SPACING_FRACTIONS:
            b = frac * D
            rm = a * B + 0.5 * (D - b)
            rp = rm + b
            m = 0.5 * (rm + rp)
            sup = recursion_price(lambda r, x: r * (x >= 0), [rm, rp], [.5, .5], B, a, bt)
            inf = -recursion_price(lambda r, x: -r * (x >= 0), [rm, rp], [.5, .5], B, a, bt)
            prem = b / (2 * math.pi) * math.asin(math.sqrt(1 - b / D))
            rows += [check("digital_4.7", "sup", sup, m / 2 + prem, B=B, b=b, D=D),
                     check("digital_4.7", "inf", inf, m / 2 - prem, B=B, b=b, D=D)]
    return rows


def two_date_general_rows() -> list:
    """Two-date bounded smooth payoffs vs formula (4.6) evaluated by Gauss-Hermite quadrature."""
    B, a, bt = cfg.E1_B, cfg.E1_ALPHA, cfg.E1_BETA
    ell = bt - a
    rm, rp = 0.6, 1.1
    b = rp - rm
    s = B - b / ell
    p = 0.35
    hm = lambda x: 0.2 * np.cos(x) + 0.1
    hp = lambda x: np.tanh(x) + 0.5
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(120)
    gh_w = gh_w / gh_w.sum()
    ed = lambda f, t: float(np.sum(gh_w * f(math.sqrt(t) * gh_x)))
    g = lambda y: ed(lambda w: hp(y + w) - hm(y + w), B - s)  # g = P_{B-s}(h_+ - h_-)
    gamma_s = lambda f: quad(lambda y: f(y) * norm.pdf(y, scale=math.sqrt(s)), -12, 12, limit=400, epsabs=1e-13)[0]
    inner = lambda z: p * z + gamma_s(lambda y: max(g(y) - z, 0.0))
    res = minimize_scalar(inner, bounds=(-2.0, 2.0), method="bounded", options={"xatol": 1e-12})
    closed = ed(hm, B) + res.fun
    vals = []
    for step in cfg.E1_RICHARDSON_STEPS:
        x = make_grid(cfg.E1_GRID_HALF_WIDTH, step)
        sf = {(0, 0): B, (1, 1): B, (0, 1): s}
        vals.append(seller_price([hm(x), hp(x)], [1 - p, p], sf, x)[0])
    rows = [check("two_date_4.6", "general_payoffs_seller", vals[1], closed, tol=1e-4, value_coarse_grid=vals[0])]
    return rows


def three_date_rows() -> list:
    """Appendix C.2 three-date benchmark: upper price m/2 + D/16, between m/2 and m/2 + D/8."""
    rows = []
    for B in cfg.E1_BUDGETS:
        a, bt = cfg.E1_ALPHA, cfg.E1_BETA
        D = (bt - a) * B
        d = [a * B, 0.5 * (a + bt) * B, bt * B]
        m = d[1]
        v = recursion_price(lambda r, x: r * (x >= 0), d, [.25, .5, .25], B, a, bt)
        rows.append(check("three_date_C.2", "upper_price", v, m / 2 + D / 16, B=B, D=D))
        rows.append({"group": "three_date_C.2", "metric": "between_two_extreme_and_mean_only", "value": v, "paper": None,
                     "verdict": "reproduced" if m / 2 < v < m / 2 + D / 8 else "not reproduced", "B": B})
    return rows


def timer_call_rows() -> list:
    """Corollary 2.1: timer call value is the Black-Scholes value with total variance B, for any maturity law."""
    rows = []
    B, a, bt = cfg.E1_B, cfg.E1_ALPHA, cfg.E1_BETA
    laws = {"two_dates": ([0.55, 1.2], [.5, .5]), "three_dates": ([0.5, 0.9, 1.5], [.2, .5, .3])}
    for K in cfg.E1_BS_STRIKES:
        payoff = ql.PlainVanillaPayoff(ql.Option.Call, K)
        bs = ql.BlackCalculator(payoff, cfg.E1_BS_SPOT, math.sqrt(B), 1.0).value()
        for name, (d, p) in laws.items():
            call = lambda r, x: np.maximum(cfg.E1_BS_SPOT * np.exp(x - B / 2) - K, 0.0)
            for lo in (False, True):
                v = recursion_price(call, d, p, B, a, bt, long_only=lo)
                rows.append(check("timer_call_cor2.1", f"{name}_{'long_only' if lo else 'unrestricted'}", v, bs, tol=2e-3, K=K))
    return rows


def long_only_rows() -> list:
    """Long-only price of the decreasing coupon r Phi(-x/sqrt(B)) equals int r nu(dr) (majorant h^up = r)."""
    B, a, bt = cfg.E1_B, cfg.E1_ALPHA, cfg.E1_BETA
    d, p = [0.55, 0.9, 1.4], [.3, .4, .3]
    mean = float(np.dot(d, p))
    hbar = lambda r, x: r * norm.cdf(-x / math.sqrt(B))
    hup = recursion_price(hbar, d, p, B, a, bt, long_only=True)
    unres = recursion_price(hbar, d, p, B, a, bt)
    inc = recursion_price(lambda r, x: r * norm.cdf(x / math.sqrt(B)), d, p, B, a, bt)
    return [check("long_only", "long_only_price_decreasing_coupon", hup, mean, tol=2e-3),
            check("long_only", "symmetry_unrestricted_prices_equal", unres, inc, tol=2e-3)]


def duality_rows() -> list:
    """Recursion (3.6) vs split program of Proposition 3.1 on the same discretization."""
    rows = []
    B, a, bt = cfg.E1_B, cfg.E1_ALPHA, cfg.E1_BETA
    x = make_grid(cfg.E1_LP_GRID_HALF_WIDTH, cfg.E1_LP_GRID_STEP)
    cases = {
        "two_date_digital": ([0.6, 1.1], [.5, .5], lambda r, x: r * (x >= 0)),
        "three_date_digital": ([0.5, 1.0, 1.5], [.25, .5, .25], lambda r, x: r * (x >= 0)),
        "three_date_smooth": ([0.5, 0.9, 1.5], [.2, .5, .3], lambda r, x: np.tanh(x + r) * r),
        "four_date_ramp": ([0.5, 0.8, 1.2, 1.5], [.1, .4, .3, .2], lambda r, x: r * np.clip(x, -1, 1)),
    }
    for name, (d, p, f) in cases.items():
        s, _ = deadline_lattice(Fr(B), Fr(a), Fr(bt), [Fr(v) for v in d])
        sf = {k: float(v) for k, v in s.items()}
        h = [f(r, x) for r in d]
        v_rec, _ = seller_price(h, p, sf, x)
        v_lp, leaves = measure_split_value(h, p, sf, x)
        masses = [float(l.sum()) for l in leaves]
        rows.append(check("duality_prop3.1", name, v_rec, v_lp, tol=1e-5, lp_value=v_lp,
                          max_leaf_mass_error=float(np.max(np.abs(np.array(masses) - p)))))
    return rows


if __name__ == "__main__":
    all_rows = lattice_rows() + digital_rows() + two_date_general_rows() + three_date_rows() + timer_call_rows() \
        + long_only_rows() + duality_rows()
    for r in all_rows:
        print(r)
    save_rows("exp1_validation.csv", all_rows)
    bad = [r for r in all_rows if r["verdict"] != "reproduced"]
    print("not reproduced:", len(bad), "of", len(all_rows))
