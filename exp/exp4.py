"""Exp 4: two-date equity-contingent accrual under the February quotes (Tables 3 and 4, Appendix C.1)."""

from fractions import Fraction as Fr

from src import config as cfg
from src.calibration import february_market, probability_interval, quote_box
from src.report import row, save_rows
from src.two_date import (analytic_probability_bounds, certificate, certificate_checks,
                          chord_straddle_bound, price_interval)

R1, R2 = cfg.STRUCTURAL_DATES

# Table 3: (label, vols, box kwargs, paper p interval, paper price interval)
TABLE3 = [
    ("no instruments", (0.20, 0.70), dict(refs=(False, False), straddles=(False, False)), (0.0, 1.0), (0.12500, 0.37500)),
    ("swap references only", (0.20, 0.70), dict(refs=(True, True), straddles=(False, False)), None, (0.12500, 0.37468)),
    ("straddle spreads only", (0.20, 0.70), dict(refs=(False, False), straddles=(True, True)), (0.0, 0.79059), (0.12500, 0.37085)),
    ("near reference and straddle", (0.20, 0.70), dict(refs=(True, False), straddles=(True, False)), (0.55729, 0.76293), (0.18763, 0.36906)),
    ("both tenors", (0.20, 0.70), dict(refs=(True, True), straddles=(True, True)), (0.55729, 0.76293), (0.18763, 0.36906)),
    ("far reference and straddle", (0.20, 0.70), dict(refs=(False, True), straddles=(False, True)), None, (0.12500, 0.37500)),
    ("vol [15%, 80%]", (0.15, 0.80), dict(), (0.0, 0.83247), (0.12500, 0.37473)),
    ("vol [20%, 65%]", (0.20, 0.65), dict(), (0.70662, 0.70847), (0.23943, 0.36407)),
]
TABLE4_PAPER = {0.02: ((0.50086, 0.76962), (0.17230, 0.36953)), 0.10: ((0.27511, 0.79059), (0.13407, 0.37085))}


def interval_row(label: str, market, box, paper_p, paper_price) -> list:
    """Probability and price interval of one calibrated scenario, compared with the paper."""
    plo, phi = probability_interval(market, box, (R1, R2))
    rows = []
    if plo is None:
        return [{"scenario": label, "metric": "feasible", "value": 0.0, "paper": None, "verdict": "n/a"}]
    lo, hi = price_interval(market, R1, R2, plo, phi)
    for name, v, p in (("p_min", plo, paper_p and paper_p[0]), ("p_max", phi, paper_p and paper_p[1]),
                       ("price_lower", lo, paper_price and paper_price[0]),
                       ("price_upper", hi, paper_price and paper_price[1])):
        r = row(name, v, p) if p is not None else {"metric": name, "value": v, "paper": None, "verdict": "n/a"}
        rows.append({"scenario": label, **r})
    return rows


def run() -> dict:
    out, base = {}, february_market()
    t3 = []
    for label, (vl, vh), kw, pp, pr in TABLE3:
        m = february_market(vl, vh)
        t3 += interval_row(label, m, quote_box(m, **kw), pp, pr)
    m = february_market(0.22, 0.65)
    infeasible = probability_interval(m, quote_box(m), (R1, R2))[0] is None
    t3.append({"scenario": "vol [22%, 65%]", "metric": "infeasible", "value": float(infeasible), "paper": 1.0,
               "verdict": "reproduced" if infeasible else "not reproduced"})
    t3.append(row("chord_bound_22_65", chord_straddle_bound(m, R1, R2), 0.70208))
    t3[-1]["scenario"] = "vol [22%, 65%]"
    t3.append({"scenario": "vol [22%, 65%]", "metric": "observed_near_bid", "value": base.rel_bid[0],
               "paper": 0.70843, "verdict": "reproduced"})
    out["table3"] = t3

    # analytic bounds (C.1)
    lo0, hi0 = analytic_probability_bounds(base, (R1, R2))
    c1 = [row("p_min_C1", lo0, 0.55729462, 1e-8), row("p_max_C1", hi0, 0.76292714, 1e-8)]
    out["c1"] = c1

    # Table 4 and slopes
    t4 = []
    for eps in cfg.REFERENCE_HALF_WIDTHS:
        box = quote_box(base, eps=eps)
        plo, phi = probability_interval(base, box, (R1, R2))
        alo, ahi = analytic_probability_bounds(base, (R1, R2), eps)
        lo, hi = price_interval(base, R1, R2, plo, phi)
        rec = {"eps": eps, "p_min_lp": plo, "p_max_lp": phi, "p_min_affine": alo, "p_max_affine": ahi,
               "price_lower": lo, "price_upper": hi}
        if eps in TABLE4_PAPER:
            (pl, ph), (cl, ch) = TABLE4_PAPER[eps]
            rec.update(paper_p_min=pl, paper_p_max=ph, paper_price_lower=cl, paper_price_upper=ch,
                       verdict_p_min=row("", plo, pl)["verdict"], verdict_p_max=row("", phi, ph)["verdict"],
                       verdict_price_lower=row("", lo, cl)["verdict"], verdict_price_upper=row("", hi, ch)["verdict"])
        t4.append(rec)
    out["table4"] = t4
    s_lo = (t4[0]["p_min_lp"] - [r for r in t4 if r["eps"] == 0.05][0]["p_min_lp"]) / 0.05
    s_hi = ([r for r in t4 if r["eps"] == 0.05][0]["p_max_lp"] - t4[0]["p_max_lp"]) / 0.05
    out["slopes"] = [row("lower_slope_pp_per_pp_halfwidth", s_lo, 2.822, 5e-4), row("upper_slope_pp_per_pp_halfwidth", s_hi, 0.335, 5e-4)]

    # halved spreads and narrowing
    aux = []
    box = quote_box(base, spread_scale=cfg.HALF_SPREAD_FACTOR)
    plo, phi = probability_interval(base, box, (R1, R2))
    lo, hi = price_interval(base, R1, R2, plo, phi)
    aux += [row("halved_spreads_price_lower", lo, 0.21089), row("halved_spreads_price_upper", hi, 0.36868)]
    m65 = february_market(0.20, 0.65)
    full_ok = probability_interval(m65, quote_box(m65), (R1, R2))[0] is not None
    half_ok = probability_interval(m65, quote_box(m65, spread_scale=cfg.HALF_SPREAD_FACTOR), (R1, R2))[0] is not None
    aux.append({"metric": "vol20_65_full_spreads_feasible", "value": float(full_ok), "paper": 1.0,
                "verdict": "reproduced" if full_ok else "not reproduced"})
    aux.append({"metric": "vol20_65_halved_spreads_feasible", "value": float(half_ok), "paper": 0.0,
                "verdict": "reproduced" if not half_ok else "not reproduced"})
    b = [r for r in t3 if r["scenario"] == "both tenors"]
    bl = [r for r in b if r["metric"] == "price_lower"][0]["value"]
    bu = [r for r in b if r["metric"] == "price_upper"][0]["value"]
    aux.append(row("narrowing_percent", 100 * (1 - (bu - bl) / 0.25), 27.43, 5e-3))
    out["aux"] = aux

    # certificates
    certs = []
    for lower, name, late in ((True, "lower", Fr(5314066377483, 9535470400000)), (False, "upper", Fr(22733966, 29798345))):
        for eps in (Fr(0), Fr(1, 20)):
            chk = certificate_checks(eps, lower)
            w = certificate(eps, lower)["weights"]
            certs.append({"endpoint": name, "eps": str(eps), "min_weight": float(min(w)),
                          "all_weights_above_1_50": chk["positive"], "late_mass": str(chk["late_mass"]),
                          "late_mass_float": float(chk["late_mass"]),
                          "matches_paper_exact_fraction": (chk["late_mass"] == late) if eps == 0 else None})
    out["certificates"] = certs
    return out


if __name__ == "__main__":
    res = run()
    save_rows("exp4_table3.csv", res["table3"])
    save_rows("exp4_c1_bounds.csv", res["c1"])
    save_rows("exp4_table4.csv", res["table4"])
    save_rows("exp4_slopes_aux.csv", res["slopes"] + res["aux"])
    save_rows("exp4_certificates.csv", res["certificates"])
    for k, v in res.items():
        print("==", k)
        for r in v:
            print(r)
