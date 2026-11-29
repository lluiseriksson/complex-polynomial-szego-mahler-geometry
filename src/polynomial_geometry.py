"""Szego-Toeplitz Mahler hierarchies, annihilation root ceilings, and Blaschke-Jensen zero counting.

Reference verification code for ARR-2026-2HG5A06S8H96HT1W (Track AY).
Author: Lluis Eriksson (Independent Researcher, Ostersund, Sweden).
License: MIT.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
from numpy.linalg import det, solve


# Convention throughout: a = [a_0, a_1, ..., a_{n-1}] for monic p(z) = z^n + sum_{k=0}^{n-1} a_k z^k.

def poly_roots(a: np.ndarray) -> np.ndarray:
    """Roots of monic polynomial p(z) = z^n + sum_{k=0}^{n-1} a_k z^k."""
    coeffs = np.concatenate([[1.0 + 0j], np.asarray(a, dtype=complex)[::-1]])
    return np.roots(coeffs)


def mahler_measure_exact(a: np.ndarray) -> float:
    """Exact Mahler measure M(p) = prod_{j=1}^n max(1, |zeta_j|)."""
    rts = poly_roots(a)
    return float(np.prod(np.maximum(1.0, np.abs(rts))))


def poly_l2_norm(a: np.ndarray) -> float:
    """Hardy/Euclidean L2 norm ||p||_2 = sqrt(1 + sum_{k=0}^{n-1} |a_k|^2) (Landau / Carmichael-Mason)."""
    a_arr = np.asarray(a, dtype=complex)
    return float(math.sqrt(1.0 + float(np.sum(np.abs(a_arr) ** 2))))


def cauchy_1_plus_M(a: np.ndarray) -> float:
    """Classical Cauchy (1829) root ceiling: 1 + max_k |a_k|."""
    return float(1.0 + float(np.max(np.abs(a))))


def cauchy_positive_root(a: np.ndarray) -> float:
    """Cauchy's positive root rho_C(p): unique positive solution of r^n = sum_{k=0}^{n-1} |a_k| r^k."""
    a_abs = np.abs(np.asarray(a, dtype=complex))
    if np.all(a_abs == 0.0):
        return 0.0
    coeffs = np.concatenate([[1.0], -a_abs[::-1]])
    rts = np.roots(coeffs)
    reals = np.real(rts[np.abs(np.imag(rts)) < 1e-8])
    return float(np.max(reals[reals >= 0.0]))


def fujiwara_bound(a: np.ndarray) -> float:
    """Classical Fujiwara (1916) root ceiling."""
    a_arr = np.asarray(a, dtype=complex)
    n = len(a_arr)
    vals = []
    for k in range(1, n + 1):
        coeff = abs(a_arr[n - k])
        if k == n:
            vals.append((0.5 * coeff) ** (1.0 / n))
        else:
            vals.append(coeff ** (1.0 / k))
    return float(2.0 * max(vals))


# ---------------------------------------------------------------------------
# Theorem 2.1: Szego-Toeplitz-Levinson Hierarchy sigma_m(p)
# ---------------------------------------------------------------------------

def autocorrelation(a: np.ndarray, max_lag: int) -> List[complex]:
    """Autocorrelation gamma_k(p) = sum_{j=0}^{n-k} a_j conj(a_{j+k}) with a_n = 1."""
    p = np.concatenate([np.asarray(a, dtype=complex), [1.0 + 0j]])
    n = len(a)
    out: List[complex] = []
    for k in range(max_lag + 1):
        if k <= n:
            out.append(complex(np.sum(p[: n + 1 - k] * np.conj(p[k:]))))
        else:
            out.append(0.0 + 0j)
    return out


def szego_hierarchy(a: np.ndarray, max_m: int) -> Tuple[List[float], List[float], List[complex]]:
    """Return (sigmas[0..max_m], r0_abs[0..max_m], kappas[1..max_m]) for monic p."""
    ac = autocorrelation(a, max_m)
    sigmas: List[float] = []
    r0_abs: List[float] = []
    kappas: List[complex] = []
    for m in range(max_m + 1):
        G = np.zeros((m + 1, m + 1), dtype=complex)
        for i in range(m + 1):
            for j in range(m + 1):
                G[i, j] = ac[j - i] if j >= i else np.conj(ac[i - j])
        if m == 0:
            sigmas.append(float(math.sqrt(max(0.0, float(np.real(G[0, 0]))))))
            r0_abs.append(1.0)
        else:
            c = solve(G[:m, :m], -G[:m, m])
            val_sq = float(np.real(G[m, m] + np.vdot(G[:m, m], c)))
            sigmas.append(float(math.sqrt(max(0.0, val_sq))))
            r0_abs.append(float(abs(c[0])))
            kappas.append(complex(c[0]))
    return sigmas, r0_abs, kappas


def sigma_1_closed(a: np.ndarray) -> float:
    """Closed-form 1-step Szego bound ||p||_2 * sqrt(1 - |rho_1(p)|^2)."""
    ac = autocorrelation(a, 1)
    g0 = float(np.real(ac[0]))
    g1 = ac[1]
    rho1_sq = (abs(g1) ** 2) / (g0 * g0)
    return float(math.sqrt(max(0.0, g0 * (1.0 - rho1_sq))))


def outer_reflected_eval(rts: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Evaluate h(z) = prod_{|zeta|>1}(z-zeta) * prod_{|zeta|<=1}(1 - conj(zeta) z)."""
    val = np.ones_like(z, dtype=complex)
    for r in rts:
        if abs(r) > 1.0:
            val = val * (z - r)
        else:
            val = val * (1.0 - np.conj(r) * z)
    return val


def szego_geometric_rate_bound(a: np.ndarray, m: int, rho: float | None = None, n_grid: int = 4096) -> Tuple[float, float]:
    """Explicit non-asymptotic bound on sigma_m(p)^2 - M(p)^2 for unit-circle-free p."""
    rts = poly_roots(a)
    gaps = [abs(r) if abs(r) > 1.0 else (1.0 / abs(r) if abs(r) > 0 else float("inf")) for r in rts]
    tau = float(min(gaps))
    if tau <= 1.0 + 1e-12:
        raise ValueError("Polynomial has a zero on or near the unit circle")
    if rho is None:
        rho = 0.5 * (1.0 + tau)
    if not (1.0 < rho < tau):
        raise ValueError(f"rho={rho} must satisfy 1 < rho < tau={tau}")
    M = mahler_measure_exact(a)
    th = np.linspace(0.0, 2.0 * math.pi, n_grid, endpoint=False)
    p_inf = float(np.max(np.abs(outer_reflected_eval(rts, np.exp(1j * th)))))
    m_rho = float(np.min(np.abs(outer_reflected_eval(rts, rho * np.exp(1j * th)))))
    bound = (M * M * p_inf * p_inf) / (m_rho * m_rho * (rho * rho - 1.0)) * (rho ** (-2 * m))
    return float(bound), float(tau)


# ---------------------------------------------------------------------------
# Theorem 3.1: Szego-Boosted Vicente-Goncalves Bound G_m(p)
# ---------------------------------------------------------------------------

def szego_goncalves_bound(sigma_m: float, r0_abs: float, a0: complex) -> float:
    """G_m(p) = sqrt((sigma_m^2 + sqrt(sigma_m^4 - 4 |r_m^*(0) a_0|^2)) / 2)."""
    s2 = sigma_m * sigma_m
    disc = max(0.0, s2 * s2 - 4.0 * ((r0_abs * abs(a0)) ** 2))
    return float(math.sqrt(0.5 * (s2 + math.sqrt(disc))))


# ---------------------------------------------------------------------------
# Theorem 4.1: Leading-Term Annihilation Root Ceiling
# ---------------------------------------------------------------------------

def annihilation_poly(a: np.ndarray) -> np.ndarray:
    """Coefficients of q(z) = (z - a_{n-1}) p(z) = z^{n+1} + 0*z^n + sum_{k=0}^{n-1} b_k z^k."""
    a_arr = np.asarray(a, dtype=complex)
    n = len(a_arr)
    an1 = a_arr[-1]
    b = np.zeros(n + 1, dtype=complex)
    b[0] = -an1 * a_arr[0]
    for k in range(1, n):
        b[k] = a_arr[k - 1] - an1 * a_arr[k]
    b[n] = 0.0
    return b


def annihilation_closed_bound(a: np.ndarray) -> float:
    """Universal closed-form ceiling (1 + sqrt(1 + 4 M_ann(p))) / 2 <= 1 + M."""
    b = annihilation_poly(a)
    m_ann = float(np.max(np.abs(b[:-1])))
    return float(0.5 * (1.0 + math.sqrt(1.0 + 4.0 * m_ann)))


def annihilation_cauchy_root(a: np.ndarray) -> float:
    """Exact Cauchy positive root rho_C(q_{a_{n-1}}) of the annihilated polynomial."""
    return cauchy_positive_root(annihilation_poly(a))


# ---------------------------------------------------------------------------
# Theorem 5.1: Szego-Tightened Blaschke-Jensen Zero Counting & Ostrowski Stability
# ---------------------------------------------------------------------------

def rescaled_monic(a: np.ndarray, R: float) -> np.ndarray:
    """Coefficients of p_R(z) = R^{-n} p(R z) = z^n + sum_{k=0}^{n-1} (a_k R^{k-n}) z^k."""
    a_arr = np.asarray(a, dtype=complex)
    n = len(a_arr)
    scales = np.array([R ** (k - n) for k in range(n)], dtype=float)
    return a_arr * scales


def jensen_zero_bounds(a: np.ndarray, r: float, R: float, m: int = 4, n_grid: int = 4096) -> dict:
    """Compute exact N_p(r) and hierarchy of upper bounds: G_m <= sigma_m <= H2(R) <= classical M_R."""
    a_arr = np.asarray(a, dtype=complex)
    n = len(a_arr)
    a0 = abs(a_arr[0])
    if a0 == 0.0:
        raise ValueError("p(0) must be nonzero for Jensen zero counting")
    rts = poly_roots(a_arr)
    exact_N = int(np.sum(np.abs(rts) <= r + 1e-10))
    a_R = rescaled_monic(a_arr, R)
    sigs, r0s, _ = szego_hierarchy(a_R, m)
    g_m = szego_goncalves_bound(sigs[m], r0s[m], a_R[0])
    h2_R = (R ** n) * sigs[0]
    th = np.linspace(0.0, 2.0 * math.pi, n_grid, endpoint=False)
    z_R = R * np.exp(1j * th)
    p_vals = z_R ** n + sum(a_arr[k] * (z_R ** k) for k in range(n))
    M_R = float(np.max(np.abs(p_vals)))
    denom = math.log(R / r)
    return {
        "exact_N": exact_N,
        "bound_G_m": math.log((R ** n) * g_m / a0) / denom,
        "bound_sigma_m": math.log((R ** n) * sigs[m] / a0) / denom,
        "bound_H2": math.log(h2_R / a0) / denom,
        "bound_classical_MR": math.log(M_R / a0) / denom,
    }


def ostrowski_szego_perturbation_bound(a_tilde: np.ndarray, delta: np.ndarray, m: int = 4) -> Tuple[float, float]:
    """Compare Szego-annihilation root perturbation radius vs classical Cauchy 1+M radius."""
    n = len(a_tilde)
    sigs, _, _ = szego_hierarchy(a_tilde, m)
    R_ours = min(sigs[m], annihilation_closed_bound(a_tilde))
    R_cauchy = cauchy_1_plus_M(a_tilde)
    d_abs = np.abs(np.asarray(delta, dtype=complex))
    b_ours = float(sum(d_abs[k] * (R_ours ** k) for k in range(n)) ** (1.0 / n))
    b_cauchy = float(sum(d_abs[k] * (R_cauchy ** k) for k in range(n)) ** (1.0 / n))
    return b_ours, b_cauchy
