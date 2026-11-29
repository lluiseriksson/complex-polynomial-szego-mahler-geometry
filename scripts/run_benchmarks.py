"""Deterministic benchmarks and publication figures for ARR-2026-2HG5A06S8H96HT1W (Track AY)."""

from __future__ import annotations

import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.polynomial_geometry import (
    annihilation_cauchy_root,
    annihilation_closed_bound,
    cauchy_1_plus_M,
    cauchy_positive_root,
    fujiwara_bound,
    jensen_zero_bounds,
    mahler_measure_exact,
    ostrowski_szego_perturbation_bound,
    poly_l2_norm,
    poly_roots,
    szego_geometric_rate_bound,
    szego_goncalves_bound,
    szego_hierarchy,
)


def main() -> None:
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    rng = np.random.default_rng(20261290)

    # --- Benchmark 1 & 2: Szego-Toeplitz & Szego-Goncalves on 4 showcase families ---
    families = [
        ("All-ones ($n=8$)", np.ones(8, dtype=complex)),
        ("Binomial $(z+1)^6$", np.array([1, 6, 15, 20, 15, 6], dtype=complex)),
        ("Hurwitz ($n=6$)", np.poly([-0.5 + 1j, -0.5 - 1j, -0.8 + 0.6j, -0.8 - 0.6j, -1.0, -0.4])[1:][::-1]),
        ("Mixed ($n=6$)", np.poly([1.8, -1.3, 0.7 + 0.5j, 0.7 - 0.5j, -0.5, 0.4])[1:][::-1]),
    ]
    fam_rows = []
    for name, a in families:
        M = mahler_measure_exact(a)
        rmax = float(np.max(np.abs(poly_roots(a))))
        sigs, r0s, _ = szego_hierarchy(a, 8)
        g0 = szego_goncalves_bound(sigs[0], 1.0, a[0])
        g6 = szego_goncalves_bound(sigs[6], r0s[6], a[0])
        fam_rows.append({
            "name": name,
            "rmax": rmax,
            "M_exact": M,
            "landau_cm": sigs[0],
            "G0": g0,
            "sigma1": sigs[1],
            "sigma2": sigs[2],
            "sigma6": sigs[6],
            "G6": g6,
            "sigmas_0_to_8": sigs,
            "gain_vs_landau": sigs[0] / g6,
        })

    # Geometric convergence curve on unit-circle-free n=5 polynomial
    a_free = np.poly([-0.5 + 0.4j, -0.5 - 0.4j, 1.8, -1.6, 0.3])[1:][::-1]
    M_free = mahler_measure_exact(a_free)
    sigs_free, _, _ = szego_hierarchy(a_free, 10)
    ms_geo = list(range(1, 11))
    geo_err = [max(1e-16, sigs_free[m] ** 2 - M_free ** 2) for m in ms_geo]
    geo_bnd = []
    tau_free = 0.0
    for m in ms_geo:
        b, tau_free = szego_geometric_rate_bound(a_free, m)
        geo_bnd.append(b)

    # --- Benchmark 3: Leading-Term Annihilation vs Cauchy 1+M, Cauchy rho_C, Fujiwara ---
    ann_cases = [
        ("All-ones n=8", np.ones(8, dtype=complex)),
        ("Binomial (z+1)^6", np.array([1, 6, 15, 20, 15, 6], dtype=complex)),
        ("Alt. geom c=0.8", np.array([(-0.8) ** k for k in range(8, 0, -1)], dtype=complex)),
        ("Hurwitz n=6", np.poly([-0.5 + 1j, -0.5 - 1j, -0.8 + 0.6j, -0.8 - 0.6j, -1.0, -0.4])[1:][::-1]),
    ]
    ann_rows = []
    for name, a in ann_cases:
        rmax = float(np.max(np.abs(poly_roots(a))))
        ann_rows.append({
            "name": name,
            "rmax": rmax,
            "cauchy_1M": cauchy_1_plus_M(a),
            "cauchy_pos": cauchy_positive_root(a),
            "fujiwara": fujiwara_bound(a),
            "B_ann": annihilation_closed_bound(a),
            "rho_ann": annihilation_cauchy_root(a),
        })

    # 1000 random positive-coefficient polynomials audit
    ratios_pos = []
    for _ in range(1000):
        n = int(rng.integers(3, 9))
        a = np.abs(rng.normal(size=n)) + 0.2
        ratios_pos.append(cauchy_1_plus_M(a) / annihilation_closed_bound(a))

    # --- Benchmark 4: Blaschke-Jensen Zero Counting & Ostrowski Perturbation ---
    a_jen = np.poly([0.3 + 0.4j, 0.3 - 0.4j, -0.5, 0.6, 1.8, -2.1])[1:][::-1]
    R_grid = np.linspace(1.15, 2.5, 28)
    jensen_curves = [jensen_zero_bounds(a_jen, r=0.9, R=float(R), m=4) for R in R_grid]
    jensen_R15 = jensen_zero_bounds(a_jen, r=0.9, R=1.5, m=4)

    a_bin6 = np.array([1, 6, 15, 20, 15, 6], dtype=complex)
    delta6 = np.array([1e-3, -1e-3, 2e-3, -1e-3, 1e-3, 0.0], dtype=complex)
    a_bin6_t = a_bin6 + delta6
    ost_ours, ost_cauchy = ostrowski_szego_perturbation_bound(a_bin6_t, delta6, m=6)
    rts_p = poly_roots(a_bin6)
    rts_t = poly_roots(a_bin6_t)
    ost_exact = max(float(np.min(np.abs(z - rts_p))) for z in rts_t)

    summary = {
        "seed": 20261290,
        "szego_families": [{k: v for k, v in r.items() if k != "sigmas_0_to_8"} for r in fam_rows],
        "geometric_rate": {
            "M": M_free,
            "tau": tau_free,
            "m1_err": geo_err[0],
            "m8_err": geo_err[7],
            "m8_bound": geo_bnd[7],
        },
        "annihilation_cases": ann_rows,
        "positive_random_1000": {
            "strict_beat_count": int(sum(1 for x in ratios_pos if x > 1.0 + 1e-9)),
            "median_gain": float(np.median(ratios_pos)),
            "max_gain": float(np.max(ratios_pos)),
        },
        "jensen_R15": jensen_R15,
        "ostrowski_bin6": {
            "exact_shift": ost_exact,
            "ours_m6": ost_ours,
            "cauchy_1M": ost_cauchy,
            "gain_vs_cauchy": ost_cauchy / ost_ours,
        },
    }
    with open(os.path.join(ROOT, "results", "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ---------------- Publication Figures (300 DPI) ----------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Figure 1: (a) Szego hierarchy sigma_m(p) convergence to M(p); (b) Geometric rate sigma_m^2 - M^2 vs rho^{-2m}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8), dpi=300)
    ms = list(range(9))
    colors = ["#2563eb", "#b91c1c", "#059669", "#7c3aed"]
    markers = ["o", "s", "^", "D"]
    for row, col, mk in zip(fam_rows, colors, markers):
        ax1.semilogy(ms, row["sigmas_0_to_8"], f"{mk}-", color=col, lw=1.7, ms=4.5, label=row["name"])
        ax1.axhline(row["M_exact"], color=col, ls=":", lw=1.1, alpha=0.8)
    ax1.set_xlabel("Szeg\u0151 multiplier degree $m$ ($m=0$: Landau / CM)")
    ax1.set_ylabel(r"Upper bound $\sigma_m(p)$ and exact $M(p)$ (dotted)")
    ax1.set_title(" (a) Szeg\u0151\u2013Toeplitz Hierarchy $\\sigma_m(p) \\downarrow M(p)$")
    ax1.set_xticks(ms)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    ax2.semilogy(ms_geo, geo_bnd, "s--", color="#b91c1c", lw=1.6, ms=4.8, label=rf"Thm. 2.1 explicit bound ($\rho={0.5*(1+tau_free):.2f}$)")
    ax2.semilogy(ms_geo, geo_err, "o-", color="#2563eb", lw=1.9, ms=5.0, label=r"Exact gap $\sigma_m(p)^2 - M(p)^2$")
    ax2.set_xlabel(r"Multiplier degree $m$")
    ax2.set_ylabel(r"Squared Mahler gap (log scale)")
    ax2.set_title(rf"(b) Geometric Convergence ($\tau={tau_free:.2f} > 1$)")
    ax2.set_xticks(ms_geo)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "fig1_szego_mahler.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(ROOT, "figures", "fig1_szego_mahler.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: (a) Annihilation root ceiling vs Cauchy/Fujiwara bar chart; (b) Szego-tightened Jensen zero-counting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8), dpi=300)
    labels = ["All-ones\n(n=8)", "Binomial\n(z+1)^6", "Alt. geom\n(c=0.8)", "Hurwitz\n(n=6)"]
    x = np.arange(len(labels))
    w = 0.19
    ax1.bar(x - 1.5 * w, [r["cauchy_1M"] for r in ann_rows], w, color="#dc2626", label=r"Cauchy $1+M$")
    ax1.bar(x - 0.5 * w, [r["cauchy_pos"] for r in ann_rows], w, color="#f59e0b", label=r"Cauchy pos. $\rho_{\mathrm{C}}(p)$")
    ax1.bar(x + 0.5 * w, [r["B_ann"] for r in ann_rows], w, color="#2563eb", label=r"Thm. 4.1 $B_{\mathrm{ann}}(p)$")
    ax1.bar(x + 1.5 * w, [r["rho_ann"] for r in ann_rows], w, color="#059669", label=r"Thm. 4.1 $\rho_{\mathrm{C}}(q_{a_{n-1}})$")
    ax1.plot(x, [r["rmax"] for r in ann_rows], "ko", ms=5.5, label=r"Exact $\max|\zeta|$")
    ax1.set_yscale("log")
    ax1.set_ylim(0.6, 80.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel(r"Root radius / upper bound (log)")
    ax1.set_title(r"(a) Annihilation Bounds vs. Cauchy")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2)

    ax2.plot(R_grid, [c["bound_classical_MR"] for c in jensen_curves], "s--", color="#b91c1c", lw=1.6, ms=3.5, label=r"Classical Jensen ($M_R$)")
    ax2.plot(R_grid, [c["bound_H2"] for c in jensen_curves], "^-.", color="#d97706", lw=1.6, ms=3.5, label=r"Hardy $H^2(R)$ Jensen")
    ax2.plot(R_grid, [c["bound_sigma_m"] for c in jensen_curves], "o-", color="#2563eb", lw=1.8, ms=3.8, label="Thm. 5.1 Szeg\u0151 $\\sigma_4(p_R)$")
    ax2.plot(R_grid, [c["bound_G_m"] for c in jensen_curves], "D-", color="#059669", lw=1.8, ms=3.5, label="Thm. 5.1 Szeg\u0151\u2013Gon\u00e7alves $G_4$")
    ax2.axhline(4.0, color="k", ls=":", lw=1.7, label=r"Exact $N_p(0.9) = 4$")
    ax2.set_xlabel(r"Outer circle radius $R$ ($r = 0.9$)")
    ax2.set_ylabel(r"Zero-count ceiling inside $\overline{D(0,0.9)}$")
    ax2.set_title("(b) Szeg\u0151-Tightened Blaschke\u2013Jensen Counting")
    ax2.set_ylim(3.5, 16.0)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "fig2_annihilation_jensen.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(ROOT, "figures", "fig2_annihilation_jensen.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("BENCHMARK_TRACK_AY_OK")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
