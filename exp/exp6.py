"""Exp 6: variance-mesh dynamic-programming recursion for interleaved fixed-date variance quotes
(Theorem 5.2, recursion (5.4), sandwich (5.5) and the interior-condition bound)."""

import argparse
import time

import numpy as np

from src import config as cfg
from src.calibration import duration_interval, february_market, quote_box
from src.mesh_dp import grid_value, interior_distance, make_mesh
from src.report import save_rows

PAPER_B = {"inf_outer": 0.07273, "inf_inner": 0.12609, "sup_inner": 0.60790, "sup_outer": 0.75121}  # Appendix C.3
SLACK = 1e-7  # tolerance for the sandwich inequalities (cutting-plane gap)


def widen(box: tuple, eps: float) -> tuple:
    """Q^eps = prod_j [b_j - eps, a_j + eps]."""
    return box[0] - eps, box[1] + eps


def date_study(m, box, exponents: tuple, levels: int, tag: str, bound_e: float = None) -> list:
    """Grid values of the duration coupon h(r, x) = r on both sides and the sandwich (5.5)."""
    ref_lo, ref_hi = duration_interval(m, box, lambda r: r)
    rows = []
    for k in exponents:
        t0 = time.time()
        mesh = make_mesh(m, k, levels)
        Delta = mesh.Delta
        e0 = 2 * m.ell * Delta  # date modulus of h = r at 2 ell Delta
        eps = max(2 * m.ell * Delta / m.alpha / kap for kap in m.kappas)  # moduli of Z_j, |Z_j - 1|
        up = grid_value(mesh, box, "date")
        up_eps = grid_value(mesh, widen(box, eps), "date")
        lo = -grid_value(mesh, box, "date", -1.0)
        lo_eps = -grid_value(mesh, widen(box, eps), "date", -1.0)
        rec = {"study": tag, "m": k, "Delta": Delta, "e0": e0, "eps": eps,
               "V_ref_upper": ref_hi, "V_grid_upper": up, "V_grid_upper_eps_plus_e0": up_eps + e0,
               "V_ref_lower": ref_lo, "V_grid_lower": lo, "V_grid_lower_eps_minus_e0": lo_eps - e0,
               "sandwich_upper_holds": up <= ref_hi + SLACK <= up_eps + e0 + 2 * SLACK,
               "sandwich_lower_holds": lo >= ref_lo - SLACK >= lo_eps - e0 - 2 * SLACK,
               "error_upper": ref_hi - up, "error_lower": lo - ref_lo, "seconds": round(time.time() - t0, 2)}
        if bound_e is not None:
            hmax = m.beta * m.B  # sup |h| = beta*B
            ok = eps < bound_e
            rec["interior_e"] = bound_e
            rec["interior_bound_applicable"] = ok
            if ok:
                bound = e0 + 2 * hmax * eps / (bound_e - eps)
                rec["interior_bound"] = bound
                rec["interior_bound_holds"] = bool(0 <= rec["error_upper"] + SLACK and rec["error_upper"] <= bound
                                                   and rec["error_lower"] <= bound)
        rows.append(rec)
        print(tag, k, round(up, 6), round(lo, 6), rec["sandwich_upper_holds"], rec["sandwich_lower_holds"], flush=True)
    return rows


def rate_rows(rows: list, tag: str) -> list:
    """Least-squares slope of log(error) on log(Delta) over meshes with a positive error."""
    out = []
    for side in ("upper", "lower"):
        d = np.array([r["Delta"] for r in rows if r[f"error_{side}"] > 1e-9])
        e = np.array([r[f"error_{side}"] for r in rows if r[f"error_{side}"] > 1e-9])
        if len(d) >= 3:
            slope = float(np.polyfit(np.log(d), np.log(e), 1)[0])
            out.append({"study": tag, "side": side, "fitted_order_in_Delta": slope,
                        "error_first": float(e[0]), "error_last": float(e[-1]),
                        "monotone_nonincreasing": bool(np.all(np.diff(e) <= 1e-9))})
    return out


def speed_study(m, box) -> list:
    k = cfg.E6_SPEED_STUDY_EXPONENT
    ref_lo, ref_hi = duration_interval(m, box, lambda r: r)
    rows = []
    for L in cfg.E6_SPEED_STUDY_LEVELS:
        mesh = make_mesh(m, k, L)
        rows.append({"m": k, "speed_levels": L, "V_grid_upper": grid_value(mesh, box, "date"),
                     "V_grid_lower": -grid_value(mesh, box, "date", -1.0),
                     "V_ref_upper": ref_hi, "V_ref_lower": ref_lo})
    return rows


def empty_class(m, k: int) -> dict:
    """An impossible exact reference mark makes the grid class empty (V_Delta = -infinity)."""
    lo, hi = quote_box(m)
    lo, hi = lo.copy(), hi.copy()
    lo[0] = hi[0] = cfg.E6_INFEASIBLE_REF
    mesh = make_mesh(m, k, cfg.E6_SPEED_LEVELS)
    v = grid_value(mesh, (lo, hi), "date")
    return {"mesh_exponent": k, "mark": cfg.E6_INFEASIBLE_REF, "grid_value": v, "reported_infeasible": v is None}


def digital_study(m, box, exponents: tuple, levels: int) -> list:
    """Coupon h(r, x) = r 1_{x >= 0}: grid values against the brackets of Appendix C.3."""
    rows = []
    free = (np.full(2 * len(m.tenors), -50.0), np.full(2 * len(m.tenors), 50.0))
    for k in exponents:
        t0 = time.time()
        mesh = make_mesh(m, k, levels, with_x=True, x_step_factor=cfg.E6_X_STEP_FACTOR,
                         x_half_width_mult=cfg.E6_X_HALF_WIDTH)
        sup = grid_value(mesh, box, "digital")
        inf = -grid_value(mesh, box, "digital", -1.0)
        sup_free = grid_value(mesh, free, "digital")
        inf_free = -grid_value(mesh, free, "digital", -1.0)
        e0 = 2 * m.ell * mesh.Delta
        eps = max(2 * m.ell * mesh.Delta / m.alpha / kap for kap in m.kappas)
        sup_eps = grid_value(mesh, widen(box, eps), "digital") + e0
        rows.append({"m": k, "x_nodes": len(mesh.x), "sup_grid": sup, "inf_grid": inf,
                     "sup_grid_eps_plus_e0": sup_eps,
                     "sup_inside_paper_bracket": PAPER_B["sup_inner"] - 5e-5 <= sup <= PAPER_B["sup_outer"] + 5e-5,
                     "inf_inside_paper_bracket": PAPER_B["inf_outer"] - 5e-5 <= inf <= PAPER_B["inf_inner"] + 5e-5,
                     "sup_without_quotes": sup_free, "inf_without_quotes": inf_free,
                     "seconds": round(time.time() - t0, 2)})
        print("digital", k, round(sup, 5), round(inf, 5), flush=True)
    return rows


def main(full: bool) -> None:
    m = february_market()
    exps = cfg.E6_MESH_EXPONENTS_PAPER if full else cfg.E6_MESH_EXPONENTS_RUN
    dexps = cfg.E6_DIGITAL_EXPONENTS_PAPER if full else cfg.E6_DIGITAL_EXPONENTS_RUN
    exact = quote_box(m)
    banded = quote_box(m, eps=cfg.E6_REF_HALF_WIDTH)
    e = interior_distance(m, banded)
    print("interior distance of the banded box:", e)

    exact_rows = date_study(m, exact, exps, cfg.E6_SPEED_LEVELS, "exact_references")
    band_rows = date_study(m, banded, exps, cfg.E6_SPEED_LEVELS, "reference_band", bound_e=e)
    save_rows("exp6_date_coupon_convergence.csv", exact_rows + band_rows)
    save_rows("exp6_convergence_orders.csv", rate_rows(exact_rows, "exact_references") + rate_rows(band_rows, "reference_band"))
    save_rows("exp6_speed_grid_sensitivity.csv", speed_study(m, exact))
    save_rows("exp6_empty_class.csv", [empty_class(m, 4)])
    save_rows("exp6_digital_coupon.csv", digital_study(m, exact, dexps, cfg.E6_DIGITAL_SPEED_LEVELS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's mesh exponents")
    main(ap.parse_args().full)
