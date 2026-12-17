"""Mean-duration extremal laws and two-date prices (Section 4: formulas (4.6)-(4.9), Theorems 4.1, 4.3, 4.4,
Example 4.1)."""

import math
from typing import Callable, Sequence

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.stats import norm

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(150)
_GH_W = _GH_W / _GH_W.sum()


def gauss_expect(f: Callable[[np.ndarray], np.ndarray], mean: float, variance: float) -> float:
    """E f(mean + sqrt(variance) N) by Gauss-Hermite quadrature."""
    return float(np.sum(_GH_W * f(mean + math.sqrt(variance) * _GH_X)))


def two_date_price(h_minus: Callable, h_plus: Callable, p: float, B: float, s: float) -> float:
    """Sharp seller price (4.6): int h_- dgamma_B + inf_z {p z + int (g - z)^+ dgamma_s}, g = P_{B-s}(h_+ - h_-),
    for p = nu({r_+}); s = B - b/ell is the deadline."""
    base = gauss_expect(h_minus, 0.0, B)
    if s <= 1e-14:
        return base + p * gauss_expect(lambda y: h_plus(y) - h_minus(y), 0.0, B)
    g = lambda y: gauss_expect(lambda w: h_plus(w) - h_minus(w), y, B - s)
    dens = lambda y: norm.pdf(y, scale=math.sqrt(s))
    pts = np.linspace(-8 * math.sqrt(s), 8 * math.sqrt(s), 401)
    gv = np.array([g(y) for y in pts])
    gamma_s = lambda f: quad(lambda y: f(y) * dens(y), pts[0], pts[-1], limit=400, epsabs=1e-13, epsrel=1e-12)[0]
    obj = lambda z: p * z + gamma_s(lambda y: max(g(y) - z, 0.0))
    res = minimize_scalar(obj, bounds=(gv.min() - 1e-9, gv.max() + 1e-9), method="bounded", options={"xatol": 1e-13})
    return base + float(res.fun)


def arcsine_cdf(r: np.ndarray, lo: float, D: float) -> np.ndarray:
    """CDF (2/pi) arcsin sqrt((r - lo)/D) of the arcsine law on (lo, lo + D) (Theorem 4.3)."""
    u = np.clip((np.asarray(r, float) - lo) / D, 0.0, 1.0)
    return 2.0 / math.pi * np.arcsin(np.sqrt(u))


def arcsine_quantile(u: np.ndarray, lo: float, D: float) -> np.ndarray:
    """Inverse CDF lo + D sin^2(pi u / 2) of the arcsine law."""
    return lo + D * np.sin(0.5 * math.pi * np.asarray(u, float)) ** 2


def wasserstein1_to_arcsine(atoms: Sequence[float], probs: Sequence[float], lo: float, D: float,
                            n: int = 200001) -> float:
    """W_1(nu, nu_*) = int_0^1 |F_nu^{-1}(u) - F_*^{-1}(u)| du by quantile coupling (midpoint rule, n cells)."""
    order = np.argsort(atoms)
    a, c = np.asarray(atoms, float)[order], np.cumsum(np.asarray(probs, float)[order])
    u = (np.arange(n) + 0.5) / n
    q_nu = a[np.minimum(np.searchsorted(c, u, side="left"), len(a) - 1)]
    return float(np.mean(np.abs(q_nu - arcsine_quantile(u, lo, D))))


def digital_premium_exact(B: float, ell: float) -> float:
    """ell * int_0^B arcsin(sqrt(u/B))/(2 pi) du = D/8 (proof of Theorem 4.3), by quadrature."""
    return ell * quad(lambda u: math.asin(math.sqrt(u / B)) / (2 * math.pi), 0, B)[0]


def digital_martingale(K: float, B: float) -> Callable:
    """M(u, w) = Phi((w - K)/sqrt(B - u)) = P_{B-u} 1_{[K, inf)}(w) (Theorem 4.4, digital case)."""
    return lambda u, w: norm.cdf((w - K) / math.sqrt(B - u))


def smooth_martingale(psi: Callable, B: float) -> Callable:
    """M(u, w) = E psi(w + sqrt(B - u) N) by Gauss-Hermite quadrature (psi smooth)."""
    return lambda u, w: (_GH_W[None, :] * psi(w[:, None] + math.sqrt(B - u) * _GH_X[None, :])).sum(axis=1)


def martingale_cloud(m_fn: Callable, B: float, n_u: int = 400, n_w: int = 2000) -> tuple:
    """Weighted cloud of Z = M_U, U uniform on (0, B), W_u ~ N(0, u): returns (values, weights). U is integrated by
    Gauss-Legendre in v with u = B sin^2(pi v / 2) (clusters nodes at both ends); W_u by equal-probability nodes
    sqrt(u) Phi^{-1}((j + 1/2)/n_w)."""
    t, wt = np.polynomial.legendre.leggauss(n_u)
    v, wv = 0.5 * (t + 1), 0.5 * wt
    u = B * np.sin(0.5 * math.pi * v) ** 2
    w_u = wv * 0.5 * math.pi * np.sin(math.pi * v)
    nodes = norm.ppf((np.arange(n_w) + 0.5) / n_w)
    vals = np.vstack([m_fn(ui, math.sqrt(ui) * nodes) for ui in u])
    return vals.ravel(), np.repeat(w_u / n_w, n_w)


def theorem44_inner(m_fn: Callable, B: float, q: float, n_u: int = 400, n_w: int = 2000) -> tuple:
    """inf_lambda {q lambda + E (Z - lambda)^+}, Z = M_U (Theorem 4.4), and the minimizing lambda. The objective is
    convex piecewise linear on the cloud, so a minimizer is the weighted (1 - q)-quantile of Z."""
    z, w = martingale_cloud(m_fn, B, n_u, n_w)
    order = np.argsort(z)
    z, w = z[order], w[order]
    lam = float(z[min(np.searchsorted(np.cumsum(w), 1.0 - q), len(z) - 1)])
    return float(q * lam + np.sum(w * np.maximum(z - lam, 0.0))), lam


def digital_two_date_price(r_minus: float, r_plus: float, p: float, B: float, ell: float) -> float:
    """Formula (4.6) for h(r, x) = r 1_{x >= 0} and p = nu({r_+}): r_-/2 + inf_z {p z + int (b Phi(y/sqrt(B-s)) - z)^+
    dgamma_s(y)}, b = r_+ - r_-, s = B - b/ell (closed-form conditional payoff, so no quadrature on a jump)."""
    b = r_plus - r_minus
    s = B - b / ell
    sig = math.sqrt(B - s)
    if s <= 1e-14:
        return 0.5 * r_minus + p * b * 0.5
    dens = lambda y: norm.pdf(y, scale=math.sqrt(s))

    def obj(z: float) -> float:
        zc = min(max(z / b, 1e-300), 1.0 - 1e-16)
        y_star = sig * norm.ppf(zc)
        tail = quad(lambda y: (b * norm.cdf(y / sig) - z) * dens(y), y_star, 12 * math.sqrt(s), limit=400,
                    epsabs=1e-14, epsrel=1e-13)[0]
        return p * z + tail

    res = minimize_scalar(obj, bounds=(1e-12, b * (1 - 1e-12)), method="bounded", options={"xatol": 1e-13})
    return 0.5 * r_minus + min(float(res.fun), obj(1e-12), obj(b * (1 - 1e-12)))
