"""Exact and simulated moments of sampled variance for deterministic-clock branches (Section 6.2)."""

from typing import Sequence

import numpy as np



def _log_cf_squared_gaussian(t: np.ndarray, v: float) -> np.ndarray:
    """log E exp(i t X) for X = (Delta log S)^2 with Delta log S ~ N(-v/2, v), i.e. X = v (Z - sqrt(v)/2)^2."""
    mu2 = v / 4.0
    den = 1.0 - 2j * v * t
    return -0.5 * np.log(den) + 1j * v * t * mu2 / den


def expected_abs_sampled_minus_strike(variances: Sequence[float], counts: Sequence[int], k: float,
                                      points: int = 600000) -> float:
    """E|A_hat - k| for A_hat = sum of squared independent log-increments with variances `variances`
    (each repeated `counts` times), via E|Y| = (2/pi) int_0^inf (1 - Re phi_Y(t)) / t^2 dt (Y = A_hat - k)."""
    assert len(variances) == len(counts) and k >= 0
    t_max = 1.0e6
    u = np.linspace(np.log(1e-7), np.log(t_max), points)
    t = np.exp(u)
    log_phi = sum(n * _log_cf_squared_gaussian(t, v) for v, n in zip(variances, counts))
    phi_y = np.exp(log_phi - 1j * t * k)
    f = (1.0 - phi_y.real) / t ** 2 * t  # integrate in u = log t
    integral = np.trapz(f, u)
    return float(2.0 / np.pi * integral)


def branch_variances(r_i: float, B: float, nu0: float, T: float, n: int) -> tuple:
    """Per-fixing log-variances on a branch with constant rate B/r_i up to the timer and nu0 afterwards,
    on the uniform grid with n intervals on [0, T] (r_i must be a grid point)."""
    d = T / n
    n_pre = round(r_i / d)
    assert abs(n_pre * d - r_i) < 1e-9, "timer date must lie on the fixing grid"
    return (B / r_i * d, nu0 * d), (n_pre, n - n_pre)


def simulate_sampled_vs_continuous(gaps: np.ndarray, nu_minus: float, nu_plus: float, paths: int,
                                   rng: np.random.Generator, policy: str = "feedback", chunk: int = 5000) -> tuple:
    """Monte Carlo of E(A_hat - A) and E|A_hat - A| for a clock whose rate on each fixing interval is chosen
    from the information at its start ('feedback': nu_plus if the last log-return was negative, else nu_minus;
    'max': constant nu_plus). Returns (mean difference, mean absolute difference, standard errors)."""
    diffs = []
    for start in range(0, paths, chunk):
        m = min(chunk, paths - start)
        last = np.zeros(m)
        a_hat = np.zeros(m)
        a = np.zeros(m)
        for d in gaps:
            rate = np.full(m, nu_plus) if policy == "max" else np.where(last < 0, nu_plus, nu_minus)
            v = rate * d
            dlog = -0.5 * v + np.sqrt(v) * rng.standard_normal(m)
            a_hat += dlog ** 2
            a += v
            last = dlog
        diffs.append(a_hat - a)
    x = np.concatenate(diffs)
    return float(x.mean()), float(np.abs(x).mean()), float(x.std() / np.sqrt(len(x))), float(np.abs(x).std() / np.sqrt(len(x)))
