"""Comparison of computed metrics with the paper's reported values and aggregate-table output."""

import csv
from pathlib import Path
from typing import Iterable, Optional

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
ROUNDING = 1.5e-5  # one-and-a-half units of the paper's fifth printed decimal


def verdict(value: Optional[float], paper: float, rounding: float = ROUNDING) -> str:
    """'reproduced' if within the paper's rounding or 10% of its value, 'partially reproduced'
    if within 50%, otherwise 'not reproduced'."""
    if value is None:
        return "not reproduced"
    err = abs(value - paper)
    if err <= rounding or err <= 0.10 * abs(paper):
        return "reproduced"
    if err <= 0.50 * abs(paper):
        return "partially reproduced"
    return "not reproduced"


def row(name: str, value: Optional[float], paper: float, rounding: float = ROUNDING) -> dict:
    """One comparison row: metric name, computed value, paper value, verdict."""
    return {"metric": name, "value": None if value is None else float(value), "paper": paper,
            "verdict": verdict(value, paper, rounding)}


def save_rows(filename: str, rows: Iterable[dict]) -> Path:
    """Write aggregate rows (never date-indexed series) to results/<filename> as CSV."""
    rows = list(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / filename
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path
