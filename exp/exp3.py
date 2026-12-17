"""Exp 3: sharp duration-claim price intervals over the full maturity interval (Table 2)."""

import numpy as np

from src import config as cfg
from src.calibration import duration_interval, february_market, quote_box
from src.report import row, save_rows

CLAIMS = {
    "R": lambda r: r,
    "(R-.75)^+": lambda r: np.maximum(r - cfg.DURATION_CALL_STRIKE, 0.0),
    "ramp": lambda r: (np.maximum(0.8 - r, 0) - np.maximum(0.7 - r, 0)) / 0.1,
}
SETS = {
    "no quotes": dict(refs=(False, False), straddles=(False, False)),
    "swap references": dict(refs=(True, True), straddles=(False, False)),
    "references and straddles": dict(refs=(True, True), straddles=(True, True)),
}
PAPER = {  # Table 2
    ("no quotes", "R"): (0.14286, 1.75000), ("no quotes", "(R-.75)^+"): (0.0, 1.0),
    ("no quotes", "ramp"): (0.0, 1.0),
    ("swap references", "R"): (0.14286, 1.27777), ("swap references", "(R-.75)^+"): (0.0, 0.70617),
    ("swap references", "ramp"): (0.14290, 1.0),
    ("references and straddles", "R"): (0.29343, 1.11263),
    ("references and straddles", "(R-.75)^+"): (0.0, 0.50217),
    ("references and straddles", "ramp"): (0.19198, 1.0),
}


def run() -> list:
    m = february_market()
    rows = []
    for sname, kw in SETS.items():
        box = quote_box(m, **kw)
        for cname, f in CLAIMS.items():
            lo, hi = duration_interval(m, box, f, extra_breaks=(0.7, 0.75, 0.8))
            plo, phi = PAPER[(sname, cname)]
            rows.append({**row("lower", lo, plo), "set": sname, "claim": cname})
            rows.append({**row("upper", hi, phi), "set": sname, "claim": cname})
    return rows


if __name__ == "__main__":
    rows = run()
    print(save_rows("exp3_table2.csv", rows))
    for r in rows:
        print(f"{r['set']:26s} {r['claim']:10s} {r['metric']:6s} {r['value']:.5f} paper {r['paper']:.5f} {r['verdict']}")
