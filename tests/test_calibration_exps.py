"""Tests for the February-market calibration, two-date prices and rational certificates."""

from fractions import Fraction as Fr

import numpy as np
import pytest

from src import config as cfg
from src.calibration import duration_interval, february_market, probability_interval, quote_box
from src.certificate import run_certificate
from src.discrete import uniform_allowances
from src.two_date import (analytic_probability_bounds, certificate_checks, chord_straddle_bound,
                          price_given_p, price_interval)

R1, R2 = cfg.STRUCTURAL_DATES


def test_maturity_interval_and_kappa():
    m = february_market()
    assert m.maturity_interval == pytest.approx((0.07 / 0.49, 1.75))
    assert m.kappas[1] == pytest.approx(cfg.KAPPA_2_EXACT, abs=1e-12)


def test_no_quote_duration_interval_is_full_interval():
    m = february_market()
    lo, hi = duration_interval(m, quote_box(m, refs=(False, False), straddles=(False, False)), lambda r: r)
    assert (lo, hi) == pytest.approx((0.07 / 0.49, 1.75))


def test_table2_mean_duration_with_references_and_straddles():
    m = february_market()
    lo, hi = duration_interval(m, quote_box(m), lambda r: r)
    assert lo == pytest.approx(0.29343, abs=1e-5)
    assert hi == pytest.approx(1.11263, abs=1e-5)


def test_late_probability_matches_lp_and_closed_form():
    m = february_market()
    lo, hi = probability_interval(m, quote_box(m), (R1, R2))
    alo, ahi = analytic_probability_bounds(m, (R1, R2))
    assert (lo, hi) == pytest.approx((alo, ahi), abs=1e-9)
    assert alo == pytest.approx(0.55729462, abs=1e-8) and ahi == pytest.approx(0.76292714, abs=1e-8)


def test_conditional_price_monotone_in_p_and_bounds():
    m = february_market()
    for sign in (1, -1):
        vals = [price_given_p(m, R1, R2, p, sign) for p in (0.0, 0.3, 0.6, 1.0)]
        assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))
    assert price_given_p(m, R1, R2, 0.0, 1) == pytest.approx(R1 / 2)
    assert price_given_p(m, R1, R2, 1.0, -1) == pytest.approx(R2 / 2, abs=1e-9)
    assert price_interval(m, R1, R2, 0.0, 1.0) == pytest.approx((0.125, 0.375), abs=1e-9)


def test_infeasible_band_and_chord_bound():
    m = february_market(0.22, 0.65)
    assert probability_interval(m, quote_box(m), (R1, R2))[0] is None
    assert chord_straddle_bound(m, R1, R2) == pytest.approx(0.70208, abs=1e-5)
    assert chord_straddle_bound(m, R1, R2) < m.rel_bid[0]


def test_affine_reference_formulas_match_lp():
    m = february_market()
    for eps in (0.01, 0.05):
        lo, hi = probability_interval(m, quote_box(m, eps=eps), (R1, R2))
        alo, ahi = analytic_probability_bounds(m, (R1, R2), eps)
        assert (lo, hi) == pytest.approx((alo, ahi), abs=1e-8)


@pytest.mark.parametrize("lower,late", [(True, Fr(5314066377483, 9535470400000)), (False, Fr(22733966, 29798345))])
def test_exact_certificate_late_masses(lower, late):
    chk = certificate_checks(Fr(0), lower)
    assert chk["late_mass"] == late and chk["positive"]


def test_table5_certificate():
    cert = run_certificate()
    assert cert["strict_cube"] and cert["positive"] and cert["weights_sum_one"] and all(cert["admissible"])
    assert float(cert["weights"][0]) == pytest.approx(0.04926824, abs=1e-8)
    assert cert["mixture"] == cert["rhs"]


def test_sampled_allowances_february():
    m = february_market()
    e = [uniform_allowances(T, int(np.ceil(252 * T)), m.nu_plus) for T in m.tenors]
    assert e[0]["e1"] / m.kappas[0] == pytest.approx(0.12680, abs=1e-5)
    assert e[1]["e1"] / m.kappas[1] == pytest.approx(0.13995, abs=1e-5)
    assert e[0]["e2"] / m.kappas[0] == pytest.approx(0.39869, abs=1e-5)
    assert e[1]["e2"] / m.kappas[1] == pytest.approx(0.34460, abs=1e-5)
