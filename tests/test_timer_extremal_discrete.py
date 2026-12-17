"""Tests for the timer recursion, extremal-law formulas, sampled-variance allowances and mesh recursion."""

import math
from fractions import Fraction as Fr

import numpy as np
import pytest
from scipy.stats import norm

from data.generate_synthetic import brownian_path_chunks
from src import config as cfg
from src.calibration import february_market, quote_box
from src.discrete import d_n_bound, e1_allowance, e2_allowance, uniform_allowances, uniform_gaps
from src.enclosure import riemann_integral_min, tail_prob_Z, tail_prob_Z_quad
from src.extremal import (arcsine_cdf, arcsine_quantile, digital_premium_exact, digital_two_date_price,
                          wasserstein1_to_arcsine)
from src.mesh_dp import grid_value, interior_distance, make_mesh
from src.sampled import expected_abs_sampled_minus_strike
from src.timer import deadline_lattice, increasing_majorant, recursion_price

B, ALPHA, BETA = 1.0, 0.5, 1.5
ELL = BETA - ALPHA


def test_deadline_lattice_identities():
    dates = [Fr(1, 2), Fr(1), Fr(3, 2)]
    s, c = deadline_lattice(Fr(B), Fr(ALPHA), Fr(BETA), dates)
    assert s[(0, 0)] == 1 and s[(0, 2)] == 1 - (Fr(3, 2) - Fr(1, 2)) / Fr(ELL)
    for (i, j), sij in s.items():
        assert c[(i, j)] == dates[i] - Fr(ALPHA) * (1 - sij) == dates[j] - Fr(BETA) * (1 - sij)


def test_increasing_majorant_is_running_max():
    h = np.array([0.0, 2.0, 1.0, 3.0, 0.0])
    assert increasing_majorant(h).tolist() == [0.0, 2.0, 2.0, 3.0, 3.0]


@pytest.mark.parametrize("b", [0.2, 0.5])
def test_two_date_digital_matches_closed_form_4_7(b):
    p = 0.5
    r_minus, r_plus = ALPHA * B, ALPHA * B + b
    D = ELL * B
    m = 0.5 * (r_minus + r_plus)
    sup = digital_two_date_price(r_minus, r_plus, p, B, ELL)
    expected = m / 2 + b / (2 * math.pi) * math.asin(math.sqrt(1 - b / D))
    assert sup == pytest.approx(expected, abs=1e-8)


def test_recursion_two_date_digital_close_to_closed_form():
    dates, p = [0.5, 0.7], [0.5, 0.5]
    h = lambda r, x: r * (x >= 0)
    val = recursion_price(h, dates, p, B, ALPHA, BETA)
    assert val == pytest.approx(digital_two_date_price(0.5, 0.7, 0.5, B, ELL), abs=2e-3)


def test_timer_call_is_black_scholes_independent_of_dates():
    K = 1.0
    bs = norm.cdf(0.5) - K * norm.cdf(-0.5)  # s=1, total variance B=1
    call = lambda r, x: np.maximum(np.exp(x - 0.5) - K, 0.0)
    for dates, p in (([0.5, 0.8], [0.5, 0.5]), ([0.5, 1.0, 1.5], [0.25, 0.5, 0.25])):
        assert recursion_price(call, dates, p, B, ALPHA, BETA) == pytest.approx(bs, abs=2e-3)


def test_arcsine_law_and_exact_premium():
    lo, D = 0.3, 0.8
    u = np.linspace(0.01, 0.99, 50)
    assert arcsine_cdf(arcsine_quantile(u, lo, D), lo, D) == pytest.approx(u)
    assert digital_premium_exact(1.0, 0.8) == pytest.approx(0.8 / 8, abs=1e-10)
    assert wasserstein1_to_arcsine([lo + 0.5 * D], [1.0], lo, D) > 0


def test_riemann_sums_bracket_and_tail_probability():
    lo, hi = riemann_integral_min(0.4, 2 ** 12)
    assert lo <= hi and hi - lo <= 0.4 / 2 ** 12 + 1e-12
    for y in (0.1, 0.5, 0.8, 0.95):
        assert tail_prob_Z(np.array([y]))[0] == pytest.approx(tail_prob_Z_quad(y), abs=1e-9)
    assert tail_prob_Z(np.array([0.5]))[0] == pytest.approx(0.5, abs=1e-12)


def test_allowances_closed_forms_and_ordering():
    nu_plus, T, n = 0.49, 0.8685, 219
    g = uniform_gaps(T, n)
    a = uniform_allowances(T, n, nu_plus)
    assert a["e1"] == pytest.approx(e1_allowance(g, nu_plus))
    assert a["e1"] < a["e2"] < a["d_n"] + 1e-12 or a["e2"] < a["d_n"]
    assert a["e1"] / (T * 0.415 ** 2) == pytest.approx(0.12680, abs=5e-6)
    assert e2_allowance(g, nu_plus) / (T * 0.415 ** 2) == pytest.approx(0.39869, abs=5e-6)
    assert d_n_bound(uniform_gaps(2.0, 504), 0.16) < 0.0491


def test_expected_abs_sampled_minus_strike_matches_monte_carlo():
    rng = np.random.default_rng(1)
    v, n, k = 0.01, 10, 0.12
    x = -0.5 * v + math.sqrt(v) * rng.standard_normal((400000, n))
    mc = np.abs((x ** 2).sum(axis=1) - k).mean()
    assert expected_abs_sampled_minus_strike([v], [n], k) == pytest.approx(mc, abs=2e-4)


def test_brownian_chunks_have_correct_variance():
    rng = np.random.default_rng(0)
    w = np.concatenate(list(brownian_path_chunks(50000, 8, 2.0, rng, chunk=20000)))
    assert w.shape == (50000, 9) and np.all(w[:, 0] == 0)
    assert w[:, -1].var() == pytest.approx(2.0, rel=0.03)


def test_mesh_dp_date_coupon_reproduces_table2_upper_and_sandwich():
    m = february_market()
    box = quote_box(m)
    mesh = make_mesh(m, 3, 3)
    assert grid_value(mesh, box, "date") == pytest.approx(1.11263, abs=2e-5)
    lower = -grid_value(mesh, box, "date", -1.0)
    assert lower >= 0.29343 - 1e-6  # grid value is below the continuous sup, so the lower end is above


def test_mesh_dp_empty_class_and_interior_distance():
    m = february_market()
    lo, hi = quote_box(m)
    lo, hi = lo.copy(), hi.copy()
    lo[0] = hi[0] = cfg.E6_INFEASIBLE_REF
    assert grid_value(make_mesh(m, 3, 3), (lo, hi), "date") is None
    assert interior_distance(m, quote_box(m, eps=0.05)) == pytest.approx(0.0313, abs=1e-3)
    assert interior_distance(m, (lo, hi)) is None
