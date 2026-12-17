"""All experiment parameters (module-level variables only).

Each variable carries its meaning, unit and source. Quote levels are the published
SPX variance-straddle figures of the paper's Table 1 (taken by the paper from
Carr, Geman, Madan and Yor 2011, Section 4); no market-data download is involved.
"""

import math

RANDOM_SEED = 20260217  # RNG seed for every Monte Carlo check; not specified in the paper

# ----------------------------------------------------------------------------
# Common market: February 2009 SPX variance quotes (Section 5.5, Table 1)
# ----------------------------------------------------------------------------
B_SPX = 0.07  # variance budget B (Section 5.5.1)
VOL_LOW = 0.20  # lower annual volatility bound (Section 5.5.1)
VOL_HIGH = 0.70  # upper annual volatility bound (Section 5.5.1)
NU_MINUS = VOL_LOW ** 2  # lower calendar variance rate nu_- per year (Section 5.3)
NU_PLUS = VOL_HIGH ** 2  # upper calendar variance rate nu_+ per year (Section 5.3)
T1 = 0.8685  # near settlement tenor T_1 in years (Table 1)
T2 = 1.8675  # far settlement tenor T_2 in years (Table 1)
K1 = 41.5  # near variance-swap reference level k_1 in volatility points (Table 1)
K2 = 39.5  # far variance-swap reference level k_2 in volatility points (Table 1)
STRADDLE_BID_1 = 14.70  # near straddle bid in volatility points (Table 1)
STRADDLE_ASK_1 = 16.00  # near straddle ask in volatility points (Table 1)
STRADDLE_BID_2 = 13.85  # far straddle bid in volatility points (Table 1)
STRADDLE_ASK_2 = 15.50  # far straddle ask in volatility points (Table 1)
REL_BID_1 = 0.70843  # normalized near straddle bid 2 q / k (Table 1)
REL_ASK_1 = 0.77108  # normalized near straddle ask (Table 1)
REL_BID_2 = 0.70127  # normalized far straddle bid (Table 1)
REL_ASK_2 = 0.78481  # normalized far straddle ask (Table 1)
REL_BID_JAN = 0.67010  # normalized January straddle bid (Table 1), separate check only
REL_ASK_JAN = 0.75258  # normalized January straddle ask (Table 1), separate check only
T_JAN = 0.4247  # January tenor in years (Table 1)
K_JAN = 48.5  # January swap reference level in volatility points (Table 1)
KAPPA_2_EXACT = 0.2913766875  # kappa_2 = T_2 (k_2/100)^2 quoted in the paper (Table 5 caption)

# Duration claims (Section 5.5.1)
DURATION_CALL_STRIKE = 0.75  # strike of the duration call (R - .75)^+ in years
RAMP_KNOTS = (0.7, 0.8)  # ramp f(r) = ((.8-r)^+ - (.7-r)^+)/.1 kink dates in years

# ----------------------------------------------------------------------------
# Exp 1: backward recursion and measure splits (Section 3, Appendix C.2)
# ----------------------------------------------------------------------------
E1_B = 1.0  # variance budget of the synthetic validation market (not specified in the paper)
E1_ALPHA = 0.5  # lower clock speed bound alpha (not specified in the paper)
E1_BETA = 1.5  # upper clock speed bound beta (not specified in the paper)
E1_GRID_HALF_WIDTH = 7.0  # x-grid half width in Brownian units (numerical truncation, not in the paper)
E1_RICHARDSON_STEPS = (0.1, 0.05)  # coarse and fine x-grid spacings used for first-order extrapolation (numerical, not in the paper)
E1_RICHARDSON = True  # extrapolate 2 v(fine) - v(coarse) because jump payoffs converge at first order (numerical)
E1_BUDGETS = (1.0, 0.5)  # variance budgets B of the validation runs (not in the paper)
E1_SPACING_FRACTIONS = (0.2, 0.5, 0.8)  # b/D of the two-date spacings (not in the paper); b = D gives s = 0
E1_LP_GRID_HALF_WIDTH = 5.0  # x-grid half width of the measure-split LP (numerical)
E1_LP_GRID_STEP = 0.1  # x-grid spacing of the measure-split LP (numerical)
E1_BS_STRIKES = (0.8, 1.0, 1.2)  # timer-call strikes K for Corollary 2.1 check (not in the paper)
E1_BS_SPOT = 1.0  # initial stock s (not in the paper)

# ----------------------------------------------------------------------------
# Exp 2: extremal maturity laws (Section 4.3, Example 4.1)
# ----------------------------------------------------------------------------
E2_B = 1.0  # variance budget (not specified in the paper)
E2_ALPHA = 0.5  # lower clock speed bound (not specified in the paper)
E2_BETA = 1.5  # upper clock speed bound (not specified in the paper)
E2_MC_PATHS = 200000  # Monte Carlo paths for the occupation-time law (not specified in the paper)
E2_MC_STEPS = 1000  # time steps per path (not specified in the paper)
E2_DELTAS_REL = (0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001)  # delta/D values for Example 4.1
E2_COMPETITOR_COUNT = 40  # random competitor laws for the loss bound (4.9) (not in the paper)
E2_GH_ORDER = 80  # Gauss-Hermite order for P_{B-u} psi (not in the paper)
E2_QUANTILES = (0.3, 0.5, 0.7)  # mean-duration fractions q for Theorem 4.4 (not in the paper)
E2_STRIKE = 0.3  # digital strike K for the moving-boundary rule (not in the paper)
E2_LIP_T = 1.0  # date-Lipschitz constant L_t of h = r Phi(x/sqrt(B)) is sup Phi = 1 (Section 4.2)
E2_GRID_CELLS = (4, 8, 16, 32)  # number of calendar-grid cells D/Delta for the rounding bound (4.4) (not in the paper)

# ----------------------------------------------------------------------------
# Exp 3/4/5/8: calibration of the February market
# ----------------------------------------------------------------------------
STRUCTURAL_DATES = (0.25, 0.75)  # imposed two-date market G (Section 5.5.2)
EXTRA_DATE = 0.50  # intermediate date of the three-date market (Appendix C.2)
REFERENCE_HALF_WIDTHS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.10)  # Table 4 half-widths epsilon
TABLE3_ALT_VOLS = ((0.15, 0.80), (0.20, 0.65), (0.22, 0.65))  # volatility sensitivity rows (Table 3)
HALF_SPREAD_FACTOR = 0.5  # factor applied to straddle spreads in the halved-spread check (Section 5.5.2)

# Exp 5 Part A / B (Appendix C.2, C.3)
E5_CELLS = 128  # n equal-probability cells per innovation (Appendix C.2)
E5_CELL_SEQUENCE = (16, 32, 64, 128)  # resolutions of the gap study (dyadic, Appendix C.2)
E5_RIEMANN_CELLS = 2 ** 18  # equal cells of the Riemann sums for U(m) (Appendix C.3)
E5_INNER_CELLS = 32  # normal-quantile cells of the feasible policies (Appendix C.3)
E5_INNER_U_OVER_B = (0.20, 0.45, 0.70)  # u/B values of the feasible policies (Appendix C.3)
E5_INNER_RATES = (0.10, 0.415 ** 2, 0.30)  # fixed calendar variance rates nu_0 (Appendix C.3)

# ----------------------------------------------------------------------------
# Exp 6: variance-mesh dynamic programming (Theorem 5.2)
# ----------------------------------------------------------------------------
E6_MESH_EXPONENTS_PAPER = (3, 4, 5, 6, 7, 8, 9, 10)  # mesh Delta = B/2^m, date-coupon convergence study (Theorem 5.2, Step 4)
E6_MESH_EXPONENTS_RUN = (3, 4, 5, 6, 7, 8, 9)  # executed exponents of the date coupon (m = 10 only with --full)
E6_DIGITAL_EXPONENTS_PAPER = (3, 4, 5, 6, 7, 8)  # exponents of the digital-coupon recursion with the x-grid
E6_DIGITAL_EXPONENTS_RUN = (3, 4, 5, 6)  # executed exponents of the digital coupon (cost grows about 3x per exponent)
E6_SPEED_LEVELS = 9  # speeds {alpha + l*ell/(L-1)} in the sup over nu (numerical; the paper takes sup over [alpha, beta])
E6_DIGITAL_SPEED_LEVELS = 5  # speed levels for the digital coupon (numerical; not specified in the paper)
E6_X_STEP_FACTOR = 0.5  # x-grid spacing as a multiple of sqrt(Delta) (numerical; not specified in the paper)
E6_X_HALF_WIDTH = 6.0  # x-grid half width in units of sqrt(B) (numerical; not specified in the paper)
E6_REF_HALF_WIDTH = 0.05  # half width of the swap-reference band in the interior-condition study (not specified in the paper)
E6_SPEED_STUDY_LEVELS = (3, 5, 9, 17)  # speed-grid sizes of the sensitivity check (numerical)
E6_SPEED_STUDY_EXPONENT = 6  # mesh exponent of the speed-grid sensitivity check
E6_INFEASIBLE_REF = 3.0  # impossible exact mark E Z_1 = 3 used to test an empty grid class

# ----------------------------------------------------------------------------
# Exp 7: discrete monitoring (Section 6, Example 6.1)
# ----------------------------------------------------------------------------
E7_TRADING_DAYS = 252  # fixings per year: ceil(252 T_j) (Section 6)
E7_B = 0.04  # variance budget of Example 6.1
E7_VOL_LOW = 0.20  # lower annual volatility of Example 6.1
E7_VOL_HIGH = 0.40  # upper annual volatility of Example 6.1
E7_T = 2.0  # settlement of the straddle in Example 6.1 (years)
E7_NU0 = 0.09  # post-timer constant calendar variance rate (Example 6.1)
E7_K = 0.03  # straddle strike (Example 6.1)
E7_R1 = 0.25  # early date alpha B (Example 6.1)
E7_R2 = 1.0  # late date beta B (Example 6.1)
E7_GRID_N = (504, 1008)  # numbers of fixing intervals on [0, T] (Example 6.1, Section 6.2.2)
E7_HALF_SPREADS = (0.0, 0.003, 0.006, 0.009, 0.012, 0.015, 0.018)  # eta values (Section 6.2.2)
E7_MC_PATHS = 200000  # Monte Carlo paths for the allowance cross-check (not in the paper)

# ----------------------------------------------------------------------------
# Exp 8: rational certificate (Section 6.4, Table 5)
# ----------------------------------------------------------------------------
E8_RHO = "0.006"  # certified cube radius rho (Section 6.4), kept as decimal string for exact arithmetic
E8_PATHS = (  # Table 5 knots (R, A_T1, A_T2); A_T2 = "kappa2" stands for kappa_2
    ("0.25", "0.09474", "kappa2"),
    ("0.25", "0.373065", "0.413025"),
    ("0.25", "0.373065", "0.862575"),
    ("0.75", "0.07474", "0.1147"),
    ("0.75", "0.07474", "0.56425"),
)
E8_WEIGHTS_TABLE = (0.04926824, 0.12865438, 0.11890130, 0.61271226, 0.09046382)  # Table 5 weights (rounded)
E8_GRID_SIZES = (504, 1008, 2016, 4032, 8064)  # common fixing grids for (6.11)-(6.12) (not in the paper)

PI = math.pi  # constant used in closed forms
