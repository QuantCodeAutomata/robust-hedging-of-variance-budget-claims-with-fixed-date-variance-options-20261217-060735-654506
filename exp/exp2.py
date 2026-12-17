"""Exp 2: extremal maturity laws under a mean-duration constraint (Theorems 4.1, 4.3, 4.4, Example 4.1,
Corollary 4.1)."""

import math
import resource

import numpy as np
from scipy.stats import norm

from data.generate_synthetic import brownian_path_chunks
from src import config as cfg
from src.extremal import (arcsine_cdf, digital_martingale, digital_premium_exact, digital_two_date_price, gauss_expect,
                          theorem44_inner, two_date_price, wasserstein1_to_arcsine)
from src.report import save_rows
from src.timer import recursion_price

B, ALPHA, BETA = cfg.E2_B, cfg.E2_ALPHA, cfg.E2_BETA
ELL = BETA - ALPHA
D = ELL * B
LO = ALPHA * B
M_MEAN = 0.5 * (ALPHA + BETA) * B


def entry(group: str, metric: str, value: float, ref, tol: float, **extra) -> dict:
    """Row comparing a computed value with a closed form or bound; verdict by absolute tolerance."""
    err = None if ref is None else abs(value - ref)
    return {"group": group, "metric": metric, "value": float(value), "paper": None if ref is None else float(ref),
            "abs_error": err, "tolerance": tol, "verdict": "reproduced" if err is not None and err <= tol else "not reproduced",
            **extra}


def bound_entry(group: str, metric: str, lhs: float, rhs: float, **extra) -> dict:
    """Row for an inequality lhs <= rhs."""
    return {"group": group, "metric": metric, "value": float(lhs), "paper": float(rhs), "abs_error": None,
            "tolerance": None, "verdict": "reproduced" if lhs <= rhs + 1e-12 else "not reproduced", **extra}


def h_example(r: float, sign: int = 1):
    """Example 4.1 payoff h(r, x) = r Phi(sign x / sqrt(B)) as a function of x."""
    return lambda y: r * norm.cdf(sign * np.asarray(y) / math.sqrt(B))


def pi_two_atom(r_minus: float, r_plus: float, p: float, sign: int = 1) -> float:
    """pi_nu(h) for nu = (1-p) delta_{r_-} + p delta_{r_+} via (4.6), h = r Phi(sign x/sqrt(B))."""
    if r_plus - r_minus < 1e-12:
        return 0.5 * r_minus
    return two_date_price(h_example(r_minus, sign), h_example(r_plus, sign), p, B, B - (r_plus - r_minus) / ELL)


def occupation_rows(rng: np.random.Generator) -> list:
    """Theorem 4.3: occupation-time maturity R* has the arcsine law and E[R* 1_{W_B>=0}] = m/2 + D/8."""
    n, steps = cfg.E2_MC_PATHS, cfg.E2_MC_STEPS
    dt = B / steps
    r_all, payoff = [], []
    for w in brownian_path_chunks(n, steps, B, rng):
        r = LO + ELL * (w[:, :-1] > 0).sum(axis=1) * dt
        r_all.append(r)
        payoff.append(r * (w[:, -1] >= 0))
    r_all, payoff = np.concatenate(r_all), np.concatenate(payoff)
    grid = np.linspace(LO, LO + D, 201)[1:-1]
    emp = np.array([(r_all <= g).mean() for g in grid])
    ks = float(np.max(np.abs(emp - arcsine_cdf(grid, LO, D))))
    se = float(payoff.std(ddof=1) / math.sqrt(n))
    mc = float(payoff.mean())
    exact = digital_premium_exact(B, ELL)
    return [
        entry("theorem4.3", "KS_distance_R*_vs_arcsine_cdf", ks, 0.0, 0.01, n_paths=n, n_steps=steps),
        entry("theorem4.3", "mean_R*", float(r_all.mean()), M_MEAN, 4 * float(r_all.std(ddof=1)) / math.sqrt(n)),
        entry("theorem4.3", "MC_E[R* 1{W_B>=0}]", mc, M_MEAN / 2 + D / 8, 4 * se + 0.5 * ELL * dt ** 0.5, std_error=se),
        entry("theorem4.3", "premium_integral_equals_D/8", exact, D / 8, 1e-10),
    ]


def competitor_laws(rng: np.random.Generator) -> list:
    """Random laws on I with mean m: two-atom laws and three-atom laws (atoms, probabilities)."""
    laws = []
    while len(laws) < cfg.E2_COMPETITOR_COUNT:
        n_atoms = 2 if len(laws) < (3 * cfg.E2_COMPETITOR_COUNT) // 4 else 3
        atoms = np.sort(rng.uniform(LO, LO + D, n_atoms))
        if n_atoms == 2:
            if not atoms[0] < M_MEAN < atoms[1] or atoms[1] - atoms[0] < 0.02 * D:
                continue
            p = (M_MEAN - atoms[0]) / (atoms[1] - atoms[0])
            probs = np.array([1 - p, p])
        else:
            if not atoms[0] < M_MEAN < atoms[2]:
                continue
            p2 = rng.uniform(0.05, 0.6)
            p3 = (M_MEAN - atoms[0] - p2 * (atoms[1] - atoms[0])) / (atoms[2] - atoms[0])
            probs = np.array([1 - p2 - p3, p2, p3])
            if probs.min() < 0.02:
                continue
        laws.append((atoms, probs))
    return laws


def price_digital_law(atoms: np.ndarray, probs: np.ndarray) -> float:
    """pi_nu(h) for h = r 1_{x>=0}: closed form (4.6) for two atoms, recursion (3.5)-(3.6) otherwise."""
    if len(atoms) == 2:
        return digital_two_date_price(atoms[0], atoms[1], probs[1], B, ELL)
    return recursion_price(lambda r, x: r * (x >= 0), list(atoms), list(probs), B, ALPHA, BETA)


def loss_bound_rows(rng: np.random.Generator) -> list:
    """Theorem 4.3 inequality (4.9): m/2 + D/8 - pi_nu(h) >= W_1(nu, nu_*)^2 / (16 D) for laws of mean m."""
    rows = []
    for k, (atoms, probs) in enumerate(competitor_laws(rng)):
        price = price_digital_law(atoms, probs)
        loss = M_MEAN / 2 + D / 8 - price
        w1 = wasserstein1_to_arcsine(atoms, probs, LO, D)
        rows.append({"group": "loss_bound_4.9", "metric": f"law_{k}_n_atoms_{len(atoms)}", "value": float(loss),
                     "paper": float(w1 ** 2 / (16 * D)), "abs_error": None, "tolerance": None, "W1": float(w1),
                     "price": float(price), "slack": float(loss - w1 ** 2 / (16 * D)),
                     "verdict": "reproduced" if loss >= w1 ** 2 / (16 * D) - 2e-4 else "not reproduced"})
    return rows


def theorem44_rows(rng: np.random.Generator) -> list:
    """Theorem 4.4 for the digital psi = 1_{x>=K}: inf over lambda and simulation of the moving-boundary clock."""
    rows = []
    K = cfg.E2_STRIKE
    m_fn = digital_martingale(K, B)
    steps, n = cfg.E2_MC_STEPS, cfg.E2_MC_PATHS
    dt = B / steps
    u = np.arange(steps) * dt
    sd_rest = np.sqrt(B - u)
    for q in cfg.E2_QUANTILES:
        inner, lam = theorem44_inner(m_fn, B, q)
        price = LO * (1 - norm.cdf(K / math.sqrt(B))) + D * inner
        boundary = K + sd_rest * norm.ppf(lam)
        mass, val, mismatch = [], [], 0
        for w in brownian_path_chunks(n, steps, B, rng):
            m_u = norm.cdf((w[:, :-1] - K) / sd_rest)
            fast = m_u > lam
            mismatch += int((fast != (w[:, :-1] > boundary)).sum())
            r = LO + ELL * fast.sum(axis=1) * dt
            mass.append(r)
            val.append(r * (w[:, -1] >= K))
        mass, val = np.concatenate(mass), np.concatenate(val)
        se = float(val.std(ddof=1) / math.sqrt(n))
        rows += [
            entry("theorem4.4", f"q={q}_mean_duration_R*", float(mass.mean()), LO + q * D,
                  4 * float(mass.std(ddof=1)) / math.sqrt(n) + 0.01, lam=lam),
            entry("theorem4.4", f"q={q}_price_MC_vs_inf_lambda", float(val.mean()), price,
                  4 * se + ELL * dt ** 0.5 * 0.5, std_error=se, lam=lam),
            {"group": "theorem4.4", "metric": f"q={q}_boundary_rule_mismatches", "value": float(mismatch), "paper": 0.0,
             "abs_error": float(mismatch), "tolerance": 0.0, "verdict": "reproduced" if mismatch == 0 else "not reproduced"},
        ]
    return rows


def example41_rows() -> list:
    """Example 4.1: formula (4.8) and the sqrt(delta) rate; decreasing coupon symmetry and long-only prices."""
    rows = []
    base = pi_two_atom(LO, LO + D, 0.5)
    ratios = []
    for rel in cfg.E2_DELTAS_REL:
        delta = rel * D
        diff = pi_two_atom(LO + delta, LO + D - delta, 0.5) - base
        closed = (D - 2 * delta) / (2 * math.pi) * math.asin(math.sqrt(delta / D))
        ratios.append((delta, diff / math.sqrt(delta)))
        rows.append(entry("example4.1", f"formula_4.8_delta/D={rel}", diff, closed, 1e-9, delta=delta,
                          ratio_to_sqrt_delta=diff / math.sqrt(delta)))
    c_limit = math.sqrt(D) / (2 * math.pi)
    d_small, r_small = ratios[-1]
    rows.append(entry("example4.1", "ratio_diff_over_sqrt_delta_at_smallest_delta_vs_C", r_small, c_limit,
                      0.02 * c_limit, C=c_limit))
    slope = np.polyfit(np.log([r[0] for r in ratios[-4:]]),
                       np.log([r[1] * math.sqrt(r[0]) for r in ratios[-4:]]), 1)[0]
    rows.append(entry("example4.1", "loglog_rate_exponent_small_delta", float(slope), 0.5, 0.02))
    law = lambda d: ([LO + d, LO + D - d], [0.5, 0.5])
    for rel in (0.1, 0.4):
        d = rel * D
        a, p = law(d)
        mean = float(np.dot(a, p))
        hbar = lambda r, x: r * norm.cdf(-x / math.sqrt(B))
        hup = lambda r, x: r * norm.cdf(x / math.sqrt(B))
        rows.append(entry("example4.1", f"hbar_unrestricted_equals_h_delta/D={rel}",
                          pi_two_atom(a[0], a[1], .5, sign=-1), pi_two_atom(a[0], a[1], .5), 1e-9))
        rows.append(entry("example4.1", f"hbar_long_only_equals_mean_delta/D={rel}",
                          recursion_price(hbar, a, p, B, ALPHA, BETA, long_only=True), mean, 1e-3))
        rows.append(entry("example4.1", f"h_long_only_equals_unrestricted_delta/D={rel}",
                          recursion_price(hup, a, p, B, ALPHA, BETA, long_only=True), pi_two_atom(a[0], a[1], .5), 2e-3))
    return rows


def stability_rows() -> list:
    """Theorem 4.1 bound (4.3) on the Example 4.1 laws and Corollary 4.1 bound (4.4) for grid rounding."""
    rows = []
    l_t = cfg.E2_LIP_T
    l_x = BETA * B / math.sqrt(2 * math.pi * B)  # sup |d_x h| = beta B phi(0) / sqrt(B)
    base = pi_two_atom(LO, LO + D, 0.5)
    for rel in cfg.E2_DELTAS_REL:
        delta = rel * D
        gap = abs(pi_two_atom(LO + delta, LO + D - delta, 0.5) - base)
        bound = l_t * delta + l_x * math.sqrt(2 * min(B, 2 * delta / ELL))
        rows.append(bound_entry("stability_4.3", f"delta/D={rel}", gap, bound, ratio=gap / bound))
    nu_atoms = (LO + 0.1 * D, LO + 0.9 * D)
    ref = pi_two_atom(nu_atoms[0], nu_atoms[1], 0.5)
    for n_cells in cfg.E2_GRID_CELLS:
        step = D / n_cells
        rounded = [LO + round((a - LO) / step) * step for a in nu_atoms]
        gap = abs(pi_two_atom(rounded[0], rounded[1], 0.5) - ref)
        bound = l_t * step / 2 + l_x * math.sqrt(2 * step / ELL)
        rows.append(bound_entry("grid_rounding_4.4", f"largest_gap={step:.4f}", gap, bound, ratio=gap / bound))
    return rows


def run() -> list:
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    return (occupation_rows(rng) + loss_bound_rows(rng) + theorem44_rows(rng) + example41_rows() + stability_rows())


if __name__ == "__main__":
    rows = run()
    for r in rows:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    save_rows("exp2_validation.csv", rows)
    print("not reproduced:", sum(r["verdict"] != "reproduced" for r in rows), "of", len(rows))
    print("peak RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
