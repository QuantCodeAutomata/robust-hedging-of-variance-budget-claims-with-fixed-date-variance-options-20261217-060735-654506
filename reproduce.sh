#!/usr/bin/env bash
# Runs the tests and every experiment; results are written to results/.
set -e
python -m pytest -q
for e in exp1 exp2 exp3 exp4 exp5 exp7 exp8; do python -m exp.$e; done
python -m exp.exp6 --full
