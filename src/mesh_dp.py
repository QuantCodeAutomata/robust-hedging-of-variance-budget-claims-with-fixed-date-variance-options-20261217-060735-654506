"""Variance-mesh dynamic programming for fixed-date variance quotes (paper Theorem 5.2, recursion (5.4)).

State: calendar reading c of the clock and the Brownian coordinate x (d = 1). On the mesh
u_k = k*Delta the speed is chosen from the finite set nu_l = alpha + l*ell/(L-1), l = 0..L-1, so
readings lie on the lattice c = alpha*u_k + i*delta with delta = ell*Delta/(L-1) and no
interpolation in c is needed. Quote payoffs are, per settlement tenor T_j, the normalized
variance Z_j = A_{T_j}/kappa_j and the straddle |Z_j - 1|; the static positions theta enter the
recursion through D_k(c, nu).

The value V_Delta(Q) = inf_theta {q(theta) + U_0(0,0)} is computed by cutting planes in theta:
every evaluation of the recursion also yields the optimal Markov policy, whose expected coupon
and quote vector give one cut (column generation of the equivalent primal program).
"""

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from src.calibration import Market, duration_vertices, payoff_vectors
from src.timer import make_grid

THETA_BOUND = 1.0e3  # box on the static positions in the cutting-plane program (numerical)
GAP_TOL = 1.0e-6  # upper-minus-lower bound tolerance of the cutting-plane loop (numerical)


@dataclass
class Mesh:
    """Precomputed mesh, lattice and settlement windows."""

    market: Market
    m: int
    levels: int
    Delta: float
    N_B: int
    delta_c: float
    nus: np.ndarray
    n: list            # lattice sizes n_k, k = 0..k_end (n[k_end] = 0)
    x: np.ndarray      # x-grid (one dummy node when the coupon does not depend on x)
    K: sparse.csr_matrix
    windows: dict      # (k, l, j) -> (i_lo, i_hi, Z values) for tenor j


def make_mesh(market: Market, m: int, levels: int = 5, with_x: bool = False,
              x_step_factor: float = 0.5, x_half_width_mult: float = 6.0) -> Mesh:
    """Mesh Delta = B/2^m, B_bar = integer multiple of B with alpha*B_bar >= max T_j."""
    B, alpha, beta, ell = market.B, market.alpha, market.beta, market.ell
    Tmax = max(market.tenors)
    mult = int(np.ceil(Tmax / (alpha * B) - 1e-12))
    N_B = 2 ** m
    Delta = B / N_B
    N = mult * N_B
    assert alpha * N * Delta >= Tmax - 1e-12
    delta_c = ell * Delta / (levels - 1)
    nus = alpha + np.arange(levels) * ell / (levels - 1)

    n = []
    for k in range(N + 1):
        full = (levels - 1) * k + 1
        if k <= N_B:
            n.append(full)
            continue
        keep = int(np.ceil((Tmax - alpha * k * Delta) / delta_c - 1e-9))
        keep = min(full, max(keep, 0))
        n.append(keep)
        if keep == 0:
            break
    assert n[-1] == 0

    if with_x:
        step = x_step_factor * np.sqrt(Delta)
        x = make_grid(x_half_width_mult * np.sqrt(B), step)
        z = (x[None, :] - x[:, None]) / np.sqrt(Delta)
        w = np.where(np.abs(z) <= 5.0, np.exp(-0.5 * z ** 2), 0.0)
        K = sparse.csr_matrix(w / w.sum(axis=1, keepdims=True))
    else:
        x = np.zeros(1)
        K = sparse.identity(1, format="csr")

    windows = {}
    for k in range(len(n) - 1):
        c0 = alpha * k * Delta
        u = k * Delta
        for l in range(levels):
            nu = nus[l]
            for j, T in enumerate(market.tenors):
                i_hi = min(int(np.ceil((T - c0) / delta_c - 1e-9)), n[k])
                i_lo = max(int(np.ceil((T - nu * Delta - c0) / delta_c - 1e-9)), 0)
                if i_hi > i_lo:
                    c = c0 + np.arange(i_lo, i_hi) * delta_c
                    A = u + (T - c) / nu
                    windows[(k, l, j)] = (i_lo, i_hi, A / market.kappas[j])
    return Mesh(market, m, levels, Delta, N_B, delta_c, nus, n, x, K, windows)


def coupon_values(mesh: Mesh, kind: str) -> np.ndarray:
    """h(c, x) on the lattice at u = B (rows) and the x-grid (columns)."""
    c = mesh.market.alpha * mesh.N_B * mesh.Delta + np.arange(mesh.n[mesh.N_B]) * mesh.delta_c
    if kind == "date":
        return np.repeat(c[:, None], len(mesh.x), axis=1)
    if kind == "digital":  # r * 1_{x >= 0}
        return c[:, None] * (mesh.x[None, :] >= 0.0)
    raise ValueError(kind)


def _penalty(mesh: Mesh, k: int, l: int, theta: np.ndarray) -> np.ndarray:
    """D_k(c, nu_l) on the lattice of step k; theta = (Z_1, ..., Z_J, |Z_1-1|, ..., |Z_J-1|)."""
    d = np.zeros(mesh.n[k])
    J = len(mesh.market.tenors)
    for j in range(J):
        w = mesh.windows.get((k, l, j))
        if w is not None:
            i_lo, i_hi, Zv = w
            i_hi = min(i_hi, mesh.n[k])
            Zv = Zv[: i_hi - i_lo]
            d[i_lo:i_hi] += theta[j] * Zv + theta[J + j] * np.abs(Zv - 1.0)
    return d


def _padded(U: np.ndarray, size: int) -> np.ndarray:
    if U.shape[0] >= size:
        return U[:size]
    pad = np.zeros((size - U.shape[0],) + U.shape[1:])
    return np.concatenate([U, pad], axis=0)


def backward(mesh: Mesh, theta: np.ndarray, h: np.ndarray) -> tuple:
    """Recursion (5.4). Returns (U_0(0,0), policy) with policy = (post-B list, pre-B list)."""
    L = mesh.levels
    k_end = len(mesh.n) - 1
    U = np.zeros(0)
    post = {}
    for k in range(k_end - 1, mesh.N_B - 1, -1):
        nk = mesh.n[k]
        Up = _padded(U, nk + L - 1)
        cand = np.stack([Up[l: l + nk] - _penalty(mesh, k, l, theta) for l in range(L)])
        post[k] = cand.argmax(axis=0).astype(np.int8)
        U = cand.max(axis=0)
    # U now equals U_{N_B}(c) without the coupon; add h(c, x) at u = B
    Ux = h + U[:, None]
    pre = {}
    for k in range(mesh.N_B - 1, -1, -1):
        nk = mesh.n[k]
        PU = (mesh.K @ Ux.T).T
        cand = np.stack([PU[l: l + nk] - _penalty(mesh, k, l, theta)[:, None] for l in range(L)])
        pre[k] = cand.argmax(axis=0).astype(np.int8)
        Ux = cand.max(axis=0)
    mid = len(mesh.x) // 2
    value = 0.5 * (Ux[0, mid - 1] + Ux[0, mid]) if len(mesh.x) > 1 else Ux[0, 0]
    return float(value), (post, pre)


def forward(mesh: Mesh, policy: tuple, h: np.ndarray) -> tuple:
    """Expected coupon and quote vector (E Z_j, E|Z_j - 1|) of the Markov policy."""
    post, pre = policy
    L, J = mesh.levels, len(mesh.market.tenors)
    G = np.zeros(2 * J)
    nx = len(mesh.x)
    mu = np.zeros((1, nx))
    if nx > 1:
        mid = nx // 2
        mu[0, mid - 1] = mu[0, mid] = 0.5
    else:
        mu[0, 0] = 1.0

    def accumulate(k: int, l: int, w: np.ndarray) -> None:
        for j in range(J):
            win = mesh.windows.get((k, l, j))
            if win is not None:
                i_lo, i_hi, Zv = win
                i_hi = min(i_hi, mesh.n[k])
                Zv = Zv[: i_hi - i_lo]
                ww = w[i_lo:i_hi]
                G[j] += float(ww @ Zv)
                G[J + j] += float(ww @ np.abs(Zv - 1.0))

    for k in range(mesh.N_B):
        nxt = np.zeros((mesh.n[k + 1], nx))
        pol = pre[k]
        for l in range(L):
            ml = mu * (pol == l)
            accumulate(k, l, ml.sum(axis=1))
            nxt[l: l + mesh.n[k]] += ml
        mu = (nxt @ mesh.K) if nx > 1 else nxt
    Eh = float((mu * h).sum())
    w = mu.sum(axis=1)
    for k in range(mesh.N_B, len(mesh.n) - 1):
        pol = post[k]
        nxt = np.zeros(mesh.n[k + 1])
        for l in range(L):
            wl = w * (pol == l)
            accumulate(k, l, wl)
            m_ = min(mesh.n[k], max(mesh.n[k + 1] - l, 0))
            nxt[l: l + m_] += wl[:m_]
        w = nxt
    return Eh, G


def q_of_theta(theta: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """q(theta) = sum_j (a_j theta_j^+ - b_j theta_j^-)."""
    return float(np.sum(hi * np.maximum(theta, 0.0) - lo * np.maximum(-theta, 0.0)))


def grid_value(mesh: Mesh, box: tuple, coupon: str, sign: float = 1.0, max_iter: int = 400) -> Optional[float]:
    """V_Delta(Q) for the coupon `sign * h`; None when the grid class is empty (V = -inf).

    `box` = (lo, hi) arrays of length 2J for (Z_j, |Z_j-1|), all finite."""
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo <= hi)
    h = sign * coupon_values(mesh, coupon)
    dim = len(lo)
    cuts_G, cuts_h = [], []
    theta = np.zeros(dim)
    best_ub, lb = np.inf, -np.inf
    for _ in range(max_iter):
        U0, policy = backward(mesh, theta, h)
        ub = q_of_theta(theta, lo, hi) + U0
        Eh, G = forward(mesh, policy, h)
        assert abs(Eh - theta @ G - U0) < 1e-6 * (1 + abs(U0)), (Eh - theta @ G, U0)
        best_ub = min(best_ub, ub)
        cuts_G.append(G)
        cuts_h.append(Eh)
        # variables: theta^+ (dim), theta^- (dim), z ; cut: q(theta) + Eh - theta.G <= z
        Gm = np.array(cuts_G)
        A = np.hstack([hi[None, :] - Gm, -lo[None, :] + Gm, -np.ones((len(Gm), 1))])
        b = -np.array(cuts_h)
        c = np.zeros(2 * dim + 1)
        c[-1] = 1.0
        bounds = [(0, THETA_BOUND)] * (2 * dim) + [(None, None)]
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        assert res.status == 0, res.message
        lb = res.x[-1]
        theta = res.x[:dim] - res.x[dim:2 * dim]
        if best_ub - lb <= GAP_TOL * max(1.0, abs(best_ub)):
            break
    else:
        raise RuntimeError(f"cutting planes did not converge: ub={best_ub}, lb={lb}")
    if np.max(np.abs(theta)) >= 0.99 * THETA_BOUND or best_ub > 1.0e3:
        return None
    return float(best_ub)


def interior_distance(market: Market, box: tuple) -> Optional[float]:
    """Largest e such that a continuous-clock model has quote vector at distance >= e from every
    side of the (finite) box, the interior condition after (5.5); None if infeasible."""
    verts = duration_vertices(market)
    g = payoff_vectors(verts[:, 1:], market.kappas)
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    nv, dim = g.shape
    A = np.vstack([np.hstack([-g.T, np.ones((dim, 1))]), np.hstack([g.T, np.ones((dim, 1))])])
    b = np.concatenate([-lo, hi])
    res = linprog(np.r_[np.zeros(nv), -1.0], A_ub=A, b_ub=b,
                  A_eq=np.r_[np.ones(nv), 0.0][None, :], b_eq=[1.0],
                  bounds=[(0, None)] * nv + [(None, None)], method="highs")
    if res.status != 0 or res.x[-1] < 0:
        return None
    return float(res.x[-1])
