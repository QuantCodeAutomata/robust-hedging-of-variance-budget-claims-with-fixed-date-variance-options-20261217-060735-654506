# Robust hedging of variance-budget claims with fixed-date variance options

Replication of Wenqing Zhang, *Robust hedging of variance-budget claims with fixed-date variance options*,
arXiv:2612.26659 [q-fin.MF], 16 Dec 2026.

The paper prices claims on a stock whose trading stops when accumulated variance reaches a budget B (a timer claim),
when variance options with fixed settlement dates are available as static hedges. The repository implements:

| Experiment | Content | Paper reference |
|---|---|---|
| `exp1` | Deadline lattice, backward recursion with maturity penalties, measure-splitting program, closed-form checks | Thms 3.1-3.2, Prop 3.1, (4.6)-(4.7), Cor 2.1, App. C.2 |
| `exp2` | Arcsine extremal law, moving-boundary rule, sharpness of the square-root rate, stability bounds | Thms 4.1, 4.3, 4.4, Ex. 4.1, Cor 4.1 |
| `exp3` | Sharp duration-claim intervals under the February 2009 SPX quotes | Prop 5.1, Table 2 |
| `exp4` | Two-date accrual: probability endpoints, conditional prices, sensitivity, rational certificates | Tables 3-4, App. C.1 |
| `exp5` | Three-date enclosure and full-interval brackets | App. C.2, C.3 |
| `exp6` | Variance-mesh dynamic programming with interleaved settlements | Thm 5.2, (5.4)-(5.5) |
| `exp7` | Discrete monitoring: allowances, two-date fine-grid example, spread gap | Prop 6.1, Ex. 6.1, (6.7)-(6.9) |
| `exp8` | Rational certificate of the attainable quote cube, limiting intervals | Sec. 6.4, Thm 6.3, Table 5, (6.17) |

No market data is downloaded: every experiment uses synthetic model parameters or the quote levels printed in Table 1
of the paper (no API key is needed). `data/generate_synthetic.py` holds the synthetic inputs.

## Usage

```bash
pip install -r requirements.txt
python -m pytest -q                 # unit and integration tests
python -m exp.exp1                  # ... likewise exp2, exp3, exp4, exp5, exp7, exp8
python -m exp.exp6                  # reduced mesh exponents (m = 3..9, digital 3..6)
python -m exp.exp6 --full           # paper mesh exponents (m = 3..10, digital 3..8)
bash reproduce.sh                   # tests plus all experiments (paper configuration)
```

Parameters are module-level variables in `src/config.py`. Each experiment writes aggregate tables to `results/`;
`results/RESULTS.md` compares them with the paper.

Run times on 4 CPUs: exp1 9 s, exp2 111 s, exp3 1 s, exp4 1 s, exp5 42 s, exp7 3 s, exp8 7 s,
`exp6 --full` about 25 min (peak memory 0.31 GiB).
