"""Exp 8: rational certificate of the attainable quote cube and fine-grid limiting intervals
(Section 6.4, Theorem 6.3, Table 5, formula (6.17))."""


from src import config as cfg
from src.calibration import february_market, probability_interval, quote_box
from src.certificate import run_certificate
from src.discrete import uniform_allowances
from src.report import row, save_rows
from src.two_date import price_interval

R1, R2 = cfg.STRUCTURAL_DATES
MESH0 = 0.0015  # gcd of T_1 and T_2: common grid containing both settlement dates


def grid_study(m) -> list:
    """epsilon_n and L d_n on common nested grids with mesh MESH0 / 2^k (Theorem 6.3, (6.11)-(6.12))."""
    L = max(1.0 / k for k in m.kappas)
    rho = float(cfg.E8_RHO)
    out = []
    for k in range(0, 16):
        mesh = MESH0 / 2 ** k
        eps_n = L * max(uniform_allowances(T, round(T / mesh), m.nu_plus)["e2"] for T in m.tenors)
        Ld = L * uniform_allowances(m.tenors[-1], round(m.tenors[-1] / mesh), m.nu_plus)["d_n"]
        out.append({"mesh": mesh, "fixings_to_T2": round(m.tenors[-1] / mesh), "epsilon_n": eps_n, "L_d_n": Ld,
                    "calibration_condition_eps_lt_rho": eps_n < rho, "hedging_condition_Ld_le_rho": Ld <= rho})
    return out


def run() -> dict:
    cert = run_certificate()
    paper_w = cfg.E8_WEIGHTS_TABLE
    rows = [{"metric": f"weight_{i + 1}", "value": float(w), "paper": pw, "verdict": row("", float(w), pw, 5e-9)["verdict"]}
            for i, (w, pw) in enumerate(zip(cert["weights"], paper_w))]
    for name in ("weights_sum_one", "positive", "strict_cube"):
        rows.append({"metric": name, "value": float(cert[name]), "paper": 1.0,
                     "verdict": "reproduced" if cert[name] else "not reproduced"})
    rows.append({"metric": "all_paths_admissible", "value": float(all(cert["admissible"])), "paper": 1.0,
                 "verdict": "reproduced" if all(cert["admissible"]) else "not reproduced"})
    rows.append({"metric": "mixture_matches_central_vector", "value": float(cert["mixture"] == cert["rhs"]), "paper": 1.0,
                 "verdict": "reproduced" if cert["mixture"] == cert["rhs"] else "not reproduced"})
    for i, mg in enumerate(cert["margins"]):
        rows.append({"metric": f"cube_margin_row_{i + 1}", "value": float(mg), "paper": None, "verdict": "n/a (must be > 0)"})
    m = february_market()
    box = quote_box(m)
    plo, phi = probability_interval(m, box, (R1, R2))
    cont = price_interval(m, R1, R2, plo, phi)
    stock_only = price_interval(m, R1, R2, 0.0, 1.0)
    iv = [row("continuous_lower", cont[0], 0.18763), row("continuous_upper", cont[1], 0.36906),
          row("sampled_calibrated_limit_lower", cont[0], 0.18763), row("sampled_calibrated_limit_upper", cont[1], 0.36906),
          row("fine_grid_sampled_hedging_lower", stock_only[0], 0.12500),
          row("fine_grid_sampled_hedging_upper", stock_only[1], 0.37500)]
    iv.append({"metric": "limiting_excess_seller", "value": stock_only[1] - cont[1], "paper": None, "verdict": "n/a"})
    iv.append({"metric": "limiting_excess_buyer", "value": cont[0] - stock_only[0], "paper": None, "verdict": "n/a"})
    return {"certificate": rows, "intervals": iv, "grids": grid_study(m)}


if __name__ == "__main__":
    res = run()
    save_rows("exp8_certificate.csv", res["certificate"])
    save_rows("exp8_intervals.csv", res["intervals"])
    save_rows("exp8_grid_study.csv", res["grids"])
    for k, v in res.items():
        print("==", k)
        for r in v:
            print(r)
