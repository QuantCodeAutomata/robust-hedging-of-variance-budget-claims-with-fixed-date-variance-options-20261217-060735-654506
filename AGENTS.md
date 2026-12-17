# Guide for coding agents

Implements Wenqing Zhang, "Robust hedging of variance-budget claims with fixed-date variance options" (arXiv:2612.26659).
See README.md for the experiment table and `results/RESULTS.md` for findings.

## Layout
- `src/` flat library modules: `timer` (lattice, recursion, measure splits), `extremal` (Section 4), `calibration`
  (vertex LPs of Section 5), `two_date`, `enclosure` (App. C.2-C.3), `mesh_dp` (Theorem 5.2), `discrete`/`sampled`
  (Section 6), `certificate` (Table 5), `report` (paper comparison tables), `config` (all parameters).
- `exp/exp1.py` ... `exp8.py`: experiment scripts, run as `python -m exp.expN` from the repository root.
- `tests/`: pytest tests; `data/generate_synthetic.py`: synthetic inputs. `results/`: aggregate CSV tables and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -q` (also `python -m pytest -m "not market_data"`; there are no market-data tests)
- Experiments: `python -m exp.exp1` ... `exp8`; the paper configuration of exp6 is `python -m exp.exp6 --full`;
  `bash reproduce.sh` runs everything.

## Conventions
- Parameters only in `src/config.py` (module-level variables with meaning, unit and source).
- Data only through `data/`; no market data is used. Keep API keys, if ever needed, in an uncommitted `.env`.
- No raw or date-indexed series in the repository; `results/` holds aggregate tables only.
- After a rerun the experiment commands overwrite the files in `results/`; the numbers and verdicts in
  `results/RESULTS.md` must be checked against the new files and updated by hand.
