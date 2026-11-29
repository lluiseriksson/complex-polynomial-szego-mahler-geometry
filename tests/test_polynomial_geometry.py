"""Deterministic test suite verifying Theorems 2.1, 3.1, 4.1, and 5.1 of ARR-2026-2HG5A06S8H96HT1W."""

import math
import numpy as np

from src.polynomial_geometry import (
    annihilation_cauchy_root,
    annihilation_closed_bound,
    cauchy_1_plus_M,
    cauchy_positive_root,
    jensen_zero_bounds,
    mahler_measure_exact,
    ostrowski_szego_perturbation_bound,
    poly_l2_norm,
    poly_roots,
    sigma_1_closed,
    szego_geometric_rate_bound,
    szego_goncalves_bound,
    szego_hierarchy,
)


def test_theorem_2_1_szego_hierarchy_and_geometric_rate():
    """Verify max|zeta| <= M(p) <= sigma_4 <= sigma_2 <= sigma_1 <= ||p||_2 and explicit geometric rate."""
    rng = np.random.default_rng(20261290)
    for _ in range(400):
        n = int(rng.integers(2, 8))
        a = rng.normal(size=n) + 1j * rng.normal(size=n)
        rmax = float(np.max(np.abs(poly_roots(a))))
        M = mahler_measure_exact(a)
        sigs, _, _ = szego_hierarchy(a, 4)
        assert abs(sigs[0] - poly_l2_norm(a)) < 1e-11
        assert abs(sigs[1] - sigma_1_closed(a)) < 1e-11
        assert rmax <= M + 1e-9
        assert M <= sigs[4] + 1e-9
        for k in range(4):
            assert sigs[k + 1] <= sigs[k] + 1e-10

    # Explicit non-asymptotic geometric convergence rate on unit-circle-free polynomial
    a_free = np.poly([-0.5 + 0.4j, -0.5 - 0.4j, 1.8, -1.6, 0.3])[1:][::-1]
    M_free = mahler_measure_exact(a_free)
    sigs_free, _, _ = szego_hierarchy(a_free, 8)
    for m in (1, 2, 4, 6, 8):
        rhs, tau = szego_geometric_rate_bound(a_free, m)
        assert tau > 1.5
        assert 0.0 <= sigs_free[m] ** 2 - M_free ** 2 <= rhs + 1e-10


def test_theorem_3_1_szego_goncalves():
    """Verify M(p) <= G_m(p) <= sigma_m(p) and strict improvement over classical Vicente-Goncalves G_0."""
    rng = np.random.default_rng(20261291)
    beat_g0 = 0
    for _ in range(400):
        n = int(rng.integers(2, 8))
        a = rng.normal(size=n) + 1j * rng.normal(size=n)
        M = mahler_measure_exact(a)
        sigs, r0s, _ = szego_hierarchy(a, 4)
        g0 = szego_goncalves_bound(sigs[0], 1.0, a[0])
        g4 = szego_goncalves_bound(sigs[4], r0s[4], a[0])
        assert M <= g4 + 1e-9
        assert g4 <= sigs[4] + 1e-9
        if g4 < g0 - 1e-9:
            beat_g0 += 1
    assert beat_g0 >= 390


def test_theorem_4_1_annihilation_dominates_cauchy():
    """Verify universal bound max|zeta| <= rho_C(q) <= B_ann(p) <= 1 + M across 500 complex + positive polynomials."""
    rng = np.random.default_rng(20261292)
    for idx in range(500):
        n = int(rng.integers(2, 8))
        if idx % 3 == 0:
            a = np.abs(rng.normal(size=n)) + 0.1  # strictly positive real coefficients
        else:
            a = rng.normal(size=n) + 1j * rng.normal(size=n)
        rmax = float(np.max(np.abs(poly_roots(a))))
        r_ann_c = annihilation_cauchy_root(a)
        b_ann = annihilation_closed_bound(a)
        b_cau = cauchy_1_plus_M(a)
        assert rmax <= r_ann_c + 1e-9
        assert r_ann_c <= b_ann + 1e-9
        assert b_ann <= b_cau + 1e-10
        if idx % 3 == 0:
            assert b_ann < b_cau - 1e-9

    # Exactness on cyclotomic and alternating geometric polynomials
    a_cyc = np.ones(8, dtype=complex)
    assert abs(annihilation_cauchy_root(a_cyc) - 1.0) < 1e-10
    assert cauchy_positive_root(a_cyc) > 1.99
    a_alt = np.array([(-0.8) ** k for k in range(8, 0, -1)], dtype=complex)
    assert abs(annihilation_cauchy_root(a_alt) - 0.8) < 1e-10
    assert cauchy_positive_root(a_alt) > 1.59


def test_theorem_5_1_jensen_and_ostrowski():
    """Verify N_p(r) <= B(G_m) <= B(sigma_m) <= B(H2) <= B(M_R) and tightened Ostrowski perturbation."""
    # Hurwitz-like polynomial with 4 roots inside D(0, 0.9) and 2 roots outside
    a = np.poly([0.3 + 0.4j, 0.3 - 0.4j, -0.5, 0.6, 1.8, -2.1])[1:][::-1]
    res = jensen_zero_bounds(a, r=0.9, R=1.5, m=4)
    assert res["exact_N"] == 4
    assert res["exact_N"] <= res["bound_G_m"] + 1e-9
    assert res["bound_G_m"] <= res["bound_sigma_m"] + 1e-9
    assert res["bound_sigma_m"] <= res["bound_H2"] + 1e-9
    assert res["bound_H2"] <= res["bound_classical_MR"] + 1e-9

    # Perturbation test on binomial (z+1)^6
    a_p = np.array([1, 6, 15, 20, 15, 6], dtype=complex)
    delta = np.array([1e-3, -1e-3, 2e-3, -1e-3, 1e-3, 0.0], dtype=complex)
    a_tilde = a_p + delta
    b_ours, b_cauchy = ostrowski_szego_perturbation_bound(a_tilde, delta, m=4)
    rts_p = poly_roots(a_p)
    rts_t = poly_roots(a_tilde)
    max_shift = max(float(np.min(np.abs(z - rts_p))) for z in rts_t)
    assert max_shift <= b_ours + 1e-9
    assert b_ours < b_cauchy
