# Results: Robust hedging of variance-budget claims with fixed-date variance options

Paper: Wenqing Zhang, *Robust hedging of variance-budget claims with fixed-date variance options*,
arXiv:2612.26659 [q-fin.MF], 16 Dec 2026.

All numbers below are read from the CSV files in this directory, written by `python -m exp.exp1 ... exp8`
(exp6 with `--full`). Verdict rule: *reproduced* if within the paper's displayed rounding (or 10% of the value,
same sign) and the qualitative statement holds; *partially reproduced* / *not reproduced* otherwise.
Data: no market data is used. Quote levels are those printed in the paper's Table 1 (February 2009 SPX variance
straddles, taken from Carr et al. 2011 by the paper); all other inputs are synthetic model parameters.

## Exp 1 - Backward recursion and measure splits for timer claims (`exp1_validation.csv`, 37 rows)

Tests the deadline lattice (Theorem 3.1, (3.4)), recursion (3.5)-(3.6), the measure-split program of
Proposition 3.1 and closed forms. In this experiment the "paper" column holds the closed-form value of the paper's
formula evaluated exactly (the paper reports no decimals for these synthetic cases).

| Metric | Computed | Closed form | Verdict |
|---|---|---|---|
| Two-date digital (4.7), B=1, b=.2: sup / inf | .535212 / .464788 | .535242 / .464758 | reproduced |
| Two-date digital (4.7), B=1, b=.5: sup / inf | .562450 / .437550 | .562500 / .437500 | reproduced |
| Two-date digital (4.7), B=1, b=.8: sup / inf | .558953 / .441047 | .559033 / .440967 | reproduced |
| Same for B=.5 (b=.1,.25,.4) | max abs error 8.1e-5 | | reproduced |
| Two-date general payoffs (4.6), seller | .490003 | .490083 | reproduced |
| Three-date benchmark C.2 upper price, B=1 | .562599 | m/2 + D/16 = .5625 | reproduced |
| Three-date benchmark, B=.5 | .281349 | .28125 | reproduced |
| Value lies between m/2 and m/2 + D/8 | holds | | reproduced |
| Timer call, 2 and 3 dates, K=.8/1/1.2, unrestricted and long-only | max abs error 8.2e-4 vs Black-Scholes (QuantLib `BlackCalculator`, variance B) | | reproduced |
| Long-only price of decreasing coupon h_bar | .945000 | .945 | reproduced |
| Recursion (3.6) vs split LP (Prop. 3.1), 4 cases | max abs difference 9.9e-9 | | reproduced |

Grid errors are first order in the x-spacing; the values above use a Richardson
extrapolation of spacings 0.1 and 0.05.

## Exp 2 - Extremal maturity laws, sharpness and stability (`exp2_validation.csv`, 81 rows)

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| KS distance of R* occupation-time law vs arcsine CDF (200k paths, 1000 steps) | .0068 | 0 | reproduced |
| E[R* 1{W_B>=0}] (Monte Carlo, s.e. .0015) | .6231 | m/2 + D/8 = .625 | reproduced |
| Exact premium integral | .125000 | D/8 = .125 | reproduced |
| Loss bound (4.9), 40 random competitor laws | holds for all 40 (smallest slack .0489) | | reproduced |
| Thm 4.4 mean duration of R*, q = .3/.5/.7 | .7995 / 1.0000 / 1.2003 | .8 / 1.0 / 1.2 | reproduced |
| Thm 4.4 boundary-rule mismatches | 0 | 0 | reproduced |
| Example 4.1 formula (4.8), delta/D = .001 | .005024 | .005024 | reproduced |
| ratio difference/sqrt(delta) at smallest delta | .15886 | C = sqrt(D)/(2 pi) = .15915 | reproduced |
| Log-log exponent for small delta | .489 | .5 | reproduced |
| h_bar unrestricted = h; h_bar long-only = mean | holds | | reproduced |
| Stability bound (4.3) and grid bound (4.4) | holds for all deltas / gaps | | reproduced |

## Exp 3 - Sharp duration-claim intervals (Table 2, `exp3_table2.csv`)

All 18 endpoints match Table 2 to the displayed five decimals: no quotes R in [.14286, 1.75000]; swap
references R in [.14286, 1.27777], (R-.75)^+ in [0, .70617], ramp in [.14290, 1]; references and straddles
R in [.29343, 1.11263], (R-.75)^+ in [0, .50217], ramp in [.19198, 1]. Verdict: reproduced.

## Exp 4 - Two-date accrual (Tables 3 and 4, `exp4_table3.csv`, `exp4_table4.csv`, `exp4_slopes_aux.csv`, `exp4_c1_bounds.csv`, `exp4_certificates.csv`)

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| Baseline p interval | [.557295, .762927] | [.55729, .76293] | reproduced |
| Baseline price interval | [.187628, .369065] | [.18763, .36906] | reproduced |
| Straddles only: p_max, price | .79059, [.12500, .37085] | .79059, [.12500, .37085] | reproduced |
| Vol [15%, 80%]: p_max, price | .83247, [.12500, .37473] | .83247, [.12500, .37473] | reproduced |
| Vol [20%, 65%]: p, price | [.70662, .70847], [.23943, .36407] | same | reproduced |
| Vol [22%, 65%] | infeasible; chord bound .70208 < bid .70843 | same | reproduced |
| Table 4, eps = 2%: p, price | [.50086, .76962], [.17230, .36953] | same | reproduced |
| Table 4, eps = 10%: p, price | [.27511, .79059], [.13407, .37085] | same | reproduced |
| Slopes (pp per pp half-width, 0-5%) | -2.822 / +.335 | -2.822 / +.335 | reproduced |
| Halved spreads at baseline | [.21089, .36868] | same | reproduced |
| [20%,65%] feasible with full spreads, infeasible with halved | yes / yes | same | reproduced |
| Narrowing of the baseline interval | 27.43% | 27.43% | reproduced |
| Rational certificates, late masses | 5314066377483/9535470400000 and 22733966/29798345 | same | reproduced |
| Certificate weights all > 1/50 | min .030481 | > .02 | reproduced |

Table 4 rows for eps = 0, .5%, 1%, 5% are computed but the paper's rows for them are not in the specification used;
no verdict is assigned to them. At eps = 10% the affine upper-endpoint formula (.79639) exceeds the LP value
(.79059); the LP equals the paper's value.

## Exp 5 - Three-date and full-interval enclosures (App. C.2, C.3; `exp5_validation.csv`, `exp5_gap_study.csv`, `exp5_inner_policies.csv`)

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| Buyer enclosure, n = 128 | [.179287, .181766] | [.17928, .18177] | reproduced |
| Seller enclosure, n = 128 | [.369937, .373229] | [.36993, .37323] | reproduced |
| Disjoint from two-date values, wider interval | yes | yes | reproduced |
| inf E H outer / inner | .072738 / .126081 | .07273 / .12609 | reproduced |
| sup E H inner / outer | .607908 / .751209 | .60790 / .75121 | reproduced |

Gap study: enclosure width halves with each doubling of n (buyer .0194, .0098, .0049, .0025 for n = 16..128).
Inner policies: the (u/B = .70, nu_0 = .10) case has no feasible policy (reported as empty). These are
numerical values, not interval-arithmetic certificates.

## Exp 6 - Variance-mesh dynamic programming (Theorem 5.2; `exp6_*.csv`)

Executed with `python -m exp.exp6 --full` (mesh exponents m = 3..10 for the duration coupon, 3..8 for the
digital coupon). No numerical example is reported in the paper; references are the exact LP values of
Section 5 (R in [.293428, 1.112628] for the two-quote February market).

- Sandwich (5.5): holds at all 16 meshes (exact-reference and reference-band studies). The left-hand lower bound V_Delta(Q^eps) - e_0 is negative for m <= 4, so the sandwich is informative on the lower side only from m = 5.
- Lower-side error V - V_Delta decreases from 1.13e-3 (m = 3) to 8.6e-5 (m = 10); fitted order in Delta .53
  (`exp6_convergence_orders.csv`). The upper side is exact on the duration coupon (error ~1e-16).
  The error is monotone nonincreasing but the fitted rate is about one half, not the linear rate stated for
  date-Lipschitz coupons; the cause was not identified (the speed-grid sensitivity check does not explain it), so the
  linear rate is only partially confirmed.
- Interior-condition bound: applicable (e > eps) from m = 9 in the reference-band study and holds (bound 6.70 at m = 9, 1.71 at m = 10).
- Digital coupon h = r 1{x>=0}: grid sup .691056, .702262, .707413, .709760, .711003, .711610 and
  inf .095686, .092131, .090289, .089372, .088905, .088669 for m = 3..8; monotone convergence, all inside
  the bracket of Exp 5 (.0727-.1261 / .6079-.7512).
- Empty grid class (impossible exact mark) is reported infeasible. Speed-grid sensitivity at m = 6: 3 levels shift the lower value by 6.0e-4; 5, 9 and 17 levels give identical values (.293954 vs reference .293428), so the remaining lower-side error is not due to the speed grid.
Verdicts: sandwich reproduced; convergence rate partially reproduced; interleaved convergence reproduced.

## Exp 7 - Discrete monitoring (Prop. 6.1, Example 6.1, (6.9); `exp7_part_a.csv`, `exp7_part_a_montecarlo.csv`, `exp7_part_b.csv`, `exp7_part_c.csv`)

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| e1/kappa for T1, T2 | .12680, .13995 | .12680, .13995 | reproduced |
| e2/kappa for T1, T2 | .39869, .34460 | .39869, .34460 | reproduced |
| Enlarged box: p_max, price | .938779, [.12500, .37490] | .93878, [.12500, .37490] | reproduced |
| Monte Carlo check of e1, e2 bounds (200k paths) | hold | | reproduced |
| q_1, q_2, q | .1675, .1000, .13375 | same | reproduced |
| Replication cost of early digital | .5 | .5 | reproduced |
| e2(T), d_n on 504 grid | .028272, .049065 | < .0283, < .0491 | reproduced |
| q_n - e2 - (B-k) - d_n, 504 / 1008 | .0464 / .0692 | > 0 | reproduced |
| Sampled superhedging price / continuous price | 1 / .5 | 1 / .5 | reproduced |
| Part C: excess at eta = .003, cost at .003, cost at .015 | .4, .6, 1.0 | .4, .6, 1 | reproduced |
| Point-quote condition on 1008 fixings; smallest multiple of 504 | holds; 1008 | 1008 | reproduced |

The condition `q - e_2 > (B-k)^+ + d_n` as printed in `exp7_part_c.csv` is shown as the difference q - e2 - (B-k) - d_n
(negative, -.0223, at 504 fixings, positive, +.0005, at 1008).

## Exp 8 - Rational certificate and limiting intervals (`exp8_certificate.csv`, `exp8_intervals.csv`, `exp8_grid_study.csv`)

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| Weights M^{-1}(1, z*) | .049268, .128654, .118901, .612712, .090464 | Table 5, same | reproduced |
| Positivity, sum one, five strict cube inequalities (rho = .006), admissibility | all hold (smallest margin .0044) | hold | reproduced |
| Continuous interval | [.187628, .369065] | [.18763, .36906] | reproduced |
| Limit of sampled calibrated expectations | [.187628, .369065] | [.18763, .36906] | reproduced |
| Fine-grid sampled hedging interval | [.125, .375] | [.12500, .37500] | reproduced |

Grid study: epsilon_n = L max e2,n < rho = .006 first at about 1.02e7 fixings up to T2, and L d_n <= rho from about 2.04e7
fixings; the paper gives only the asymptotic statement and a conservative threshold, so there is no paper value to
compare (consistent with the paper's remark that daily monitoring is not covered).

## Deviations from the paper

- Data: the paper's quotes (Carr et al. 2011, via Table 1) are used as printed; no market-data download is performed.
  A live check of the market-data API for SPX option data returned empty results and a NOT_AUTHORIZED error (the account is not
  entitled), so the 2009 variance quotes could not be rebuilt from market data.
  The historical fixing calendars are unavailable, so, as in the paper, quotes are applied to continuously monitored variance.
- Synthetic parameters for Exp 1 and Exp 2 (B, alpha, beta, strikes, number of competitor laws, Monte Carlo sizes) are not
  specified in the paper; values are in `src/config.py`.
- Exp 1: the d = 1 recursion is computed on a truncated x-grid with first-order Richardson extrapolation (jump payoffs);
  the split program is a discretized LP solved with cvxpy. Corollary 2.1 is checked with QuantLib's `BlackCalculator`.
- Exp 5: enclosures are numerical (solver and quadrature tolerances), not interval-arithmetic certificates, as in the paper.
- Exp 6: the sup over speeds in recursion (5.4) is taken on a finite speed grid (9 levels for the duration coupon, 5 for the
  digital); the paper gives no numerical values for this recursion; the
  reference is the LP of Section 5. The observed convergence order of the exact-reference lower side is about one half.
- Exp 4: at half-width 10% the affine formula for p_+(eps) (.79639) differs from the LP value (.79059); the paper's 10% value matches the LP.

## Not reproduced

- Paper Appendix C.4 replication files are not available, so tolerances of the reported decimals could not be compared with the authors' code.
- Linear convergence rate of Theorem 5.2 in the variance mesh is only partially reproduced (fitted order .53 on the duration coupon with exact marks).
- No other result of the selected experiments is missing.
