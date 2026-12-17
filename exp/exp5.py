"""Exp 5: three-date and full-interval numerical enclosures for the equity accrual under the
February SPX quotes (Appendices C.2 and C.3)."""

import itertools
import time

from src import config as cfg
from src.calibration import february_market, quote_box
from src.enclosure import U_of_m, feasible_policy_value, three_date_enclosures
from src.report import row, save_rows

PAPER_A = {"buyer": (0.17928, 0.18177), "seller": (0.36993, 0.37323)}  # Appendix C.2, n = 128
PAPER_B = {"inf_outer": 0.07273, "inf_inner": 0.12609, "sup_inner": 0.60790, "sup_outer": 0.75121}  # C.3
TWO_DATE = (0.18763, 0.36906)  # Table 3 (two-date calibrated interval)
MEAN_DURATION = (0.29343, 1.11263)  # Table 2, last row (sharp bounds on E R)


def part_a(sequence: tuple) -> tuple:
    m = february_market()
    box = quote_box(m)
    dates = (*cfg.STRUCTURAL_DATES[:1], cfg.EXTRA_DATE, *cfg.STRUCTURAL_DATES[1:])
    rows, gaps = [], []
    for n in sequence:
        t0 = time.time()
        enc = three_date_enclosures(m, box, dates, n)
        for who in ("buyer", "seller"):
            gaps.append({"n": n, "who": who, "lower_end": enc[who][0], "upper_end": enc[who][1],
                         "width": enc[who][1] - enc[who][0], "seconds": round(time.time() - t0, 2)})
        if n == cfg.E5_CELLS:
            for who in ("buyer", "seller"):
                for k, name in enumerate(("lower end", "upper end")):
                    rows.append({**row(f"A_{who}_{name}_n{n}", enc[who][k], PAPER_A[who][k], 5e-4),
                                 "group": "three-date enclosure"})
            p_lo, p_hi = TWO_DATE
            disjoint_b = enc["buyer"][1] < p_lo or enc["buyer"][0] > p_lo
            disjoint_s = enc["seller"][1] < p_hi or enc["seller"][0] > p_hi
            rows.append({"group": "three-date enclosure", "metric": "A_buyer_disjoint_from_two_date",
                         "value": float(disjoint_b), "paper": 1.0, "verdict": "reproduced" if disjoint_b else "not reproduced"})
            rows.append({"group": "three-date enclosure", "metric": "A_seller_disjoint_from_two_date",
                         "value": float(disjoint_s), "paper": 1.0, "verdict": "reproduced" if disjoint_s else "not reproduced"})
            rows.append({"group": "three-date enclosure", "metric": "A_interval_wider_than_two_date",
                         "value": float(enc["seller"][1] - enc["buyer"][0] > p_hi - p_lo), "paper": 1.0,
                         "verdict": "reproduced" if enc["seller"][1] - enc["buyer"][0] > p_hi - p_lo else "not reproduced"})
    return rows, gaps


def part_b(cells: int, riemann_cells: int) -> tuple:
    m = february_market()
    box = quote_box(m)
    lo_m, hi_m = MEAN_DURATION
    inf_outer = lo_m - U_of_m(m, lo_m, riemann_cells)[0]  # m - U(m); conservative end of the Riemann bracket
    sup_outer = U_of_m(m, hi_m, riemann_cells)[1]
    inf_vals, sup_vals, configs = [], [], []
    for ratio, v0 in itertools.product(cfg.E5_INNER_U_OVER_B, cfg.E5_INNER_RATES):
        u = ratio * m.B
        lo = feasible_policy_value(m, box, u, v0, cells, "min")
        hi = feasible_policy_value(m, box, u, v0, cells, "max")
        configs.append({"u_over_B": ratio, "nu_0": v0, "inner_inf": lo, "inner_sup": hi})
        if lo is not None:
            inf_vals.append(lo)
        if hi is not None:
            sup_vals.append(hi)
    ref = {"inf_outer": inf_outer, "inf_inner": min(inf_vals), "sup_inner": max(sup_vals), "sup_outer": sup_outer}
    rows = [{**row(f"B_{k}", ref[k], PAPER_B[k], 5e-4), "group": "full-interval bracket"} for k in PAPER_B]
    ok = ref["inf_outer"] <= ref["inf_inner"] <= ref["sup_inner"] <= ref["sup_outer"]
    rows.append({"group": "full-interval bracket", "metric": "B_ordering_outer<=inner", "value": float(ok),
                 "paper": 1.0, "verdict": "reproduced" if ok else "not reproduced"})
    return rows, configs


if __name__ == "__main__":
    seq = cfg.E5_CELL_SEQUENCE
    rows_a, gaps = part_a(seq)
    rows_b, configs = part_b(cfg.E5_INNER_CELLS, cfg.E5_RIEMANN_CELLS)
    print(save_rows("exp5_validation.csv", rows_a + rows_b))
    save_rows("exp5_gap_study.csv", gaps)
    save_rows("exp5_inner_policies.csv", configs)
    for r in rows_a + rows_b:
        print(f"{r['metric']:40s} {r['value']:.5f} paper {r['paper']:.5f} {r['verdict']}")
    for g in gaps:
        print(g)
    print(*configs, sep="\n")
