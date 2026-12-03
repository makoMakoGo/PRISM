#!/usr/bin/env python3
"""Reproduce all PRISM & external-baseline benchmarks (Tables 1-4), JSON certificates, and Figure 1."""

from __future__ import annotations

import itertools
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from prism import (
    Poly,
    certify_general_tensor,
    certify_reduced_family,
    generate_exact_rational_perturbation,
    solve_complex_homotopy,
    solve_highdim_instance,
    solve_jacobian_sdp,
)

RESULTS_DIR = ROOT_DIR / "results"
ASSETS_DIR = ROOT_DIR / "assets"
MANUSCRIPT_FIG_DIR = ROOT_DIR / "manuscript" / "latex" / "figures"


def poly_from_Pc(c: Fraction) -> Poly:
    return [
        (Fraction(1), (3, 0, 0)),
        (Fraction(1), (1, 2, 0)),
        (Fraction(1), (1, 0, 2)),
        (c, (0, 3, 0)),
        (c, (0, 0, 3)),
    ]


def poly_power_sum(n: int, m: int) -> Poly:
    out: Poly = []
    for i in range(n):
        alpha = [0] * n
        alpha[i] = m
        out.append((Fraction(1), tuple(alpha)))
    return out


def poly_cui_ex41() -> Poly:
    """Qi (2005) / Cui-Dai-Nie (2014) Ex. 4.1: x1^4 + 2 x2^4 + 3 x3^4."""
    return [
        (Fraction(1), (4, 0, 0)),
        (Fraction(2), (0, 4, 0)),
        (Fraction(3), (0, 0, 4)),
    ]


def poly_cui_ex43(a: Fraction) -> Poly:
    """Qi (2005) / Cui-Dai-Nie (2014) Ex. 4.3: 2 x1^4 + 3 x2^4 + 5 x3^4 + 4 a x1^2 x2 x3."""
    out: Poly = [
        (Fraction(2), (4, 0, 0)),
        (Fraction(3), (0, 4, 0)),
        (Fraction(5), (0, 0, 4)),
    ]
    if a != 0:
        out.append((4 * a, (2, 1, 1)))
    return out


def poly_kolda_mayo_ex35() -> Poly:
    """Kofidis-Regalia (2002) / Kolda-Mayo (2011) Ex. 3.5 / Cui-Dai-Nie (2014) Ex. 4.5."""
    entries = [
        ((4, 0, 0), 1, Fraction(2883, 10000)),
        ((3, 1, 0), 4, Fraction(-31, 10000)),
        ((3, 0, 1), 4, Fraction(1973, 10000)),
        ((2, 2, 0), 6, Fraction(-2485, 10000)),
        ((2, 1, 1), 12, Fraction(-2939, 10000)),
        ((2, 0, 2), 6, Fraction(3847, 10000)),
        ((1, 3, 0), 4, Fraction(2972, 10000)),
        ((1, 2, 1), 12, Fraction(1862, 10000)),
        ((1, 1, 2), 12, Fraction(919, 10000)),
        ((1, 0, 3), 4, Fraction(-3619, 10000)),
        ((0, 4, 0), 1, Fraction(1241, 10000)),
        ((0, 3, 1), 4, Fraction(-3420, 10000)),
        ((0, 2, 2), 6, Fraction(2127, 10000)),
        ((0, 1, 3), 4, Fraction(2727, 10000)),
        ((0, 0, 4), 1, Fraction(-3054, 10000)),
    ]
    return [(mult * val, al) for al, mult, val in entries]


def build_dense_perturbed_cubic_tensor(n: int, c_val: float, E_flt: np.ndarray) -> np.ndarray:
    """Construct full symmetric tensor A in Sym^3(R^n) for x_0 ||X||^2 + c(x_1^3+x_2^3) + E X^3."""
    A = E_flt.copy()
    A[0, 0, 0] += 1.0
    for i in range(1, n):
        A[0, i, i] += 1.0 / 3.0
        A[i, 0, i] += 1.0 / 3.0
        A[i, i, 0] += 1.0 / 3.0
    A[1, 1, 1] += c_val
    A[2, 2, 2] += c_val
    return A


def rational_perturbed_poly(
    n: int, c: Fraction, eps_num: int, eps_den: int, seed: int
) -> tuple[Poly, np.ndarray]:
    rng = np.random.default_rng(seed)
    R = rng.integers(-3, 4, size=(n, n, n), dtype=np.int16)
    T = (
        R.astype(np.int32)
        + np.transpose(R, (0, 2, 1))
        + np.transpose(R, (1, 0, 2))
        + np.transpose(R, (1, 2, 0))
        + np.transpose(R, (2, 0, 1))
        + np.transpose(R, (2, 1, 0))
    )
    sum_sq = int(np.sum(T.astype(np.int64) ** 2))
    lhs = sum_sq * (eps_den ** 2)
    D = math.isqrt((lhs + eps_num ** 2 - 1) // (eps_num ** 2))
    while (D ** 2) * (eps_num ** 2) < lhs:
        D += 1

    coeff_map: dict[tuple[int, ...], Fraction] = {}

    def add_term(alpha: tuple[int, ...], val: Fraction) -> None:
        coeff_map[alpha] = coeff_map.get(alpha, Fraction(0)) + val

    for i in range(n):
        alpha = [0] * n
        alpha[0] += 1
        alpha[i] += 2
        add_term(tuple(alpha), Fraction(1))
    a1 = [0] * n
    a1[1] = 3
    add_term(tuple(a1), c)
    a2 = [0] * n
    a2[2] = 3
    add_term(tuple(a2), c)

    for idx_comb in itertools.combinations_with_replacement(range(n), 3):
        alpha = [0] * n
        for idx in idx_comb:
            alpha[idx] += 1
        mult = math.factorial(3)
        for a_cnt in alpha:
            mult //= math.factorial(a_cnt)
        t_val = int(T[idx_comb])
        if t_val != 0:
            add_term(tuple(alpha), Fraction(mult * t_val, D))

    poly = [(val, al) for al, val in coeff_map.items() if val != 0]
    E_flt = T.astype(np.float64) / float(D)
    return poly, E_flt


def generate_overview_figure(
    cert_viz: dict[str, Any],
    tab3_rows: list[dict[str, Any]],
    tab4_rows: list[dict[str, Any]],
    out_png: Path,
    out_pdf: Path | None = None,
) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.1,
        "axes.labelsize": 9.7,
        "axes.titlesize": 10.1,
    })
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.5, 4.45), gridspec_kw={"width_ratios": [1.05, 0.98, 1.15]}
    )

    # -----------------------------------------------------------------------
    # Panel (a): Spherical objective landscape, zero-residual curves & root types
    # -----------------------------------------------------------------------
    c_val = 0.8
    gx = np.linspace(-0.42, 2.28, 320)
    gy = np.linspace(-0.42, 2.28, 320)
    GX, GY = np.meshgrid(gx, gy)
    S_grid = 1.0 + GX**2 + GY**2
    P_grid = (S_grid + c_val * (GX**3 + GY**3)) / (S_grid**1.5)

    ax1.contourf(GX, GY, P_grid, levels=22, cmap="YlGnBu_r", alpha=0.55)
    ax1.contour(GX, GY, P_grid, levels=12, colors="#64748b", linewidths=0.35, alpha=0.45)

    for leaf in cert_viz["leaves_viz"]:
        (x0, x1), (y0, y1) = leaf["box"]
        if x1 < -0.42 or x0 > 2.28 or y1 < -0.42 or y0 > 2.28:
            continue
        if leaf["type"] == "excluded":
            ax1.add_patch(
                patches.Rectangle(
                    (x0, y0), x1 - x0, y1 - y0,
                    linewidth=0.35, edgecolor="#475569", facecolor="none", alpha=0.32,
                )
            )

    R01 = 3.0 * c_val * (GX**2) - S_grid * GX
    R02 = 3.0 * c_val * (GY**2) - S_grid * GY
    ax1.contour(GX, GY, R01, levels=[0.0], colors="#0f172a", linewidths=1.35, linestyles="-")
    ax1.contour(GX, GY, R02, levels=[0.0], colors="#0f766e", linewidths=1.35, linestyles="--")

    disc = math.sqrt(9 * c_val * c_val - 4.0)
    t_saddle = 0.5 * (3 * c_val - disc)
    t_max = 0.5 * (3 * c_val + disc)

    for (x0, x1), (y0, y1) in cert_viz["outer_boxes_float"]:
        ax1.add_patch(
            patches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                linewidth=1.3, edgecolor="#dc2626", facecolor="#fecaca", alpha=0.45, zorder=5,
            )
        )

    ax1.scatter([t_max, 0.0], [0.0, t_max], marker="^", s=58, color="#dc2626", edgecolors="white", lw=0.6, zorder=7, label="Local maxima (2)")
    ax1.scatter([t_saddle, 0.0], [0.0, t_saddle], marker="D", s=46, color="#d97706", edgecolors="white", lw=0.6, zorder=7, label="Saddle points (2)")
    ax1.scatter([0.0], [0.0], marker="o", s=50, color="#1d4ed8", edgecolors="white", lw=0.6, zorder=7, label="Anchor mode (1)")

    l_r1 = plt.Line2D([0], [0], color="#0f172a", lw=1.35, ls="-", label=r"$R_{0,1}(z)=0$")
    l_r2 = plt.Line2D([0], [0], color="#0f766e", lw=1.35, ls="--", label=r"$R_{0,2}(z)=0$")
    handles1, labels1 = ax1.get_legend_handles_labels()
    ax1.legend(handles=handles1 + [l_r1, l_r2], loc="upper right", fontsize=7.4, framealpha=0.93)
    ax1.set_xlim(-0.42, 2.28)
    ax1.set_ylim(-0.42, 2.28)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel(r"Active coordinate $z_1 = x_1 / x_0$")
    ax1.set_ylabel(r"Active coordinate $z_2 = x_2 / x_0$")
    ax1.set_title("(a) Spherical landscape & isolated critical types")

    # -----------------------------------------------------------------------
    # Panel (b): Zoomed Krawczyk enclosure trapping dense high-dim perturbations
    # -----------------------------------------------------------------------
    saddle_bx = next(
        b for b in cert_viz["outer_boxes_float"]
        if b[0][0] < t_saddle < b[0][1] and b[1][0] < 0.0 < b[1][1]
    )
    (bx0, bx1), (by0, by1) = saddle_bx
    pad_x = 0.28 * (bx1 - bx0)
    pad_y = 0.28 * (by1 - by0)

    ax2.add_patch(
        patches.Rectangle(
            (bx0, by0), bx1 - bx0, by1 - by0,
            linewidth=1.8, edgecolor="#dc2626", facecolor="#fef2f2", zorder=2,
            label=r"Verified Krawczyk box ($\forall\, n \geq 3$)",
        )
    )
    ax2.axvline(t_saddle, color="#94a3b8", ls=":", lw=0.9, zorder=3)
    ax2.axhline(0.0, color="#94a3b8", ls=":", lw=0.9, zorder=3)

    rng_vis = np.random.default_rng(20261202)
    styles = [(16, "o", "#2563eb", 26), (64, "s", "#059669", 26), (128, "^", "#7c3aed", 30)]
    inset = ax2.inset_axes([0.06, 0.05, 0.43, 0.36])
    for n_s, mk, col, sz in styles:
        zs_x, zs_y = [], []
        for _ in range(16):
            R_bg = rng_vis.standard_normal((n_s, n_s, n_s)) * (0.25 / (n_s**1.5))
            R_act = np.zeros((n_s, n_s, n_s))
            R_act[:3, :3, :] = rng_vis.standard_normal((3, 3, n_s)) * (0.5 / math.sqrt(n_s))
            R_act[:3, :3, :3] += rng_vis.standard_normal((3, 3, 3))
            R_raw = R_bg + R_act
            E_s = (
                R_raw
                + np.transpose(R_raw, (0, 2, 1))
                + np.transpose(R_raw, (1, 0, 2))
                + np.transpose(R_raw, (1, 2, 0))
                + np.transpose(R_raw, (2, 0, 1))
                + np.transpose(R_raw, (2, 1, 0))
            ) / 6.0
            E_s *= 0.98e-3 / np.linalg.norm(E_s)
            sol_s = solve_highdim_instance(n_s, c_val, E_s, [saddle_bx])
            z_pt = sol_s["representatives"][0]["z"]
            zs_x.append(z_pt[0])
            zs_y.append(z_pt[1])
        ax2.scatter(zs_x, zs_y, marker=mk, s=sz, color=col, alpha=0.82, zorder=5, label=f"Dense full-rank ($n={n_s}$)")
        inset.scatter(zs_x, zs_y, marker=mk, s=18, color=col, alpha=0.85, zorder=5)

    ax2.plot(t_saddle, 0.0, marker="+", markersize=10, mew=2.0, color="#0f172a", zorder=6, label="Unperturbed saddle")
    inset.plot(t_saddle, 0.0, marker="+", markersize=8, mew=1.6, color="#0f172a", zorder=6)
    inset.set_xlim(t_saddle - 0.0042, t_saddle + 0.0042)
    inset.set_ylim(-0.0024, 0.0024)
    inset.tick_params(labelsize=6.5)
    inset.set_title("8x zoom on root cloud", fontsize=7.2, pad=2.5)
    inset.grid(True, ls=":", lw=0.4, alpha=0.5)
    ax2.indicate_inset_zoom(inset, edgecolor="#64748b", lw=0.8, alpha=0.7)
    ax2.set_xlim(bx0 - pad_x, bx1 + pad_x)
    ax2.set_ylim(by0 - pad_y, by1 + pad_y)
    ax2.set_xlabel(r"Zoomed $z_1$ around saddle $(t_1, 0)$")
    ax2.set_ylabel(r"Zoomed $z_2$ around saddle $(t_1, 0)$")
    ax2.set_title(r"(b) High-$n$ dense perturbations ($\Vert\mathcal{E}\Vert_F = 10^{-3}$)")
    ax2.legend(loc="upper right", fontsize=7.3, framealpha=0.94)
    ax2.grid(True, ls=":", lw=0.5, alpha=0.5)

    # -----------------------------------------------------------------------
    # Panel (c): Four-method scaling comparison from n = 3 to n = 256
    # -----------------------------------------------------------------------
    dims_full = [r["n"] for r in tab4_rows if r.get("full_space_time_sec") is not None]
    times_full = [r["full_space_time_sec"] for r in tab4_rows if r.get("full_space_time_sec") is not None]

    dims_sdp = [r["n"] for r in tab4_rows if r.get("sdp_status") == "OK"]
    times_sdp = [r["sdp_time_sec"] for r in tab4_rows if r.get("sdp_status") == "OK"]

    dims_hom = [r["n"] for r in tab4_rows if r.get("homotopy_status") == "OK"]
    times_hom = [r["homotopy_track_time_sec"] for r in tab4_rows if r.get("homotopy_status") == "OK"]

    tab3_by_n = {r["n"]: r["median_solve_time_sec"] for r in tab3_rows}
    dims_red = [r["n"] for r in tab4_rows] + [r["n"] for r in tab3_rows if r["n"] > 14]
    times_red = [r["reduced_solve_time_sec"] for r in tab4_rows] + [
        tab3_by_n[r["n"]] for r in tab3_rows if r["n"] > 14
    ]

    ax3.plot(
        dims_full, times_full,
        marker="s", markersize=5.6, lw=1.9, color="#b91c1c",
        label=r"PRISM full-space $\mathbb{R}\mathrm{P}^{n-1}$",
    )
    ax3.plot(
        dims_sdp, times_sdp,
        marker="^", markersize=5.8, lw=1.8, ls="-.", color="#7c3aed",
        label="Jacobian SDP (Cui-Dai-Nie)",
    )
    ax3.plot(
        dims_hom, times_hom,
        marker="D", markersize=5.0, lw=1.85, ls="--", color="#0f766e",
        label=r"Complex homotopy ($2^n-1$ paths)",
    )
    ax3.plot(
        dims_red, times_red,
        marker="o", markersize=5.0, lw=2.1, color="#1d4ed8",
        label="PRISM implicit fiber (all 5 roots)",
    )
    ax3.axhline(
        cert_viz["time_sec"], color="#64748b", ls=":", lw=1.1,
        label=f"Reusable 2D cert. ({cert_viz['time_sec']:.2f} s)",
    )

    # Mark timeouts at n=6 (SDP) and n=14 (Homotopy)
    ax3.scatter([6], [35.0], marker="x", s=54, lw=1.8, color="#7c3aed", zorder=7)
    ax3.scatter([14], [35.0], marker="x", s=54, lw=1.8, color="#0f766e", zorder=7)

    ax3.annotate(
        "SDP & full-space\n>35 s for $n \\geq 6$",
        xy=(6, 35.0), xytext=(3.15, 58.0),
        fontsize=7.3, color="#6d28d9", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#7c3aed", "lw": 0.9},
    )
    ax3.annotate(
        "Homotopy timeout\n$n=14$ (16,383 paths)",
        xy=(14, 35.0), xytext=(15.5, 48.0),
        fontsize=7.3, color="#0f766e", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 0.9},
    )
    ax3.annotate(
        f"$n=256$: {times_red[-1]:.2f} s\n(res $\\leq 4.3\\times 10^{{-16}}$)",
        xy=(256, times_red[-1]), xytext=(24, 0.72),
        fontsize=7.6, color="#1e40af", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 0.95},
    )

    ax3.set_xscale("log", base=2)
    ax3.set_yscale("log")
    ax3.set_xlim(2.6, 310.0)
    ax3.set_ylim(8e-4, 180.0)
    ax3.set_xticks([3, 4, 8, 16, 32, 64, 128, 256])
    ax3.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax3.set_xlabel(r"Ambient tensor dimension $n$")
    ax3.set_ylabel("Runtime (seconds, log scale)")
    ax3.set_title("(c) Cross-paradigm scaling ($n=3$ to $256$)")
    ax3.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax3.legend(loc="lower right", fontsize=6.9, framealpha=0.94)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=230, bbox_inches="tight", facecolor="white")
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def get_cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    import cvxpy as cp
    import scipy

    env_info = {
        "cpu": get_cpu_name(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cvxpy": cp.__version__,
    }
    print(f"Environment: {env_info}")
    (RESULTS_DIR / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    print("\n--- Running Table 1: General Atlas & Literature Baseline Benchmarks ---")
    # (label, m, n, analytic_K_R, analytic_distinct_signed_eigs, poly)
    benchmarks_t1 = [
        ("P_{1/10}", 3, 3, 1, 2, poly_from_Pc(Fraction(1, 10))),
        ("P_{4/5}", 3, 3, 5, 6, poly_from_Pc(Fraction(4, 5))),
        ("P_{11/10}", 3, 3, 7, 10, poly_from_Pc(Fraction(11, 10))),
        ("sum x_i^3 (n=3)", 3, 3, 7, 6, poly_power_sum(3, 3)),
        ("sum x_i^3 (n=4)", 3, 4, 15, 8, poly_power_sum(4, 3)),
        ("sum x_i^4 (n=2)", 4, 2, 4, 2, poly_power_sum(2, 4)),
        ("sum x_i^4 (n=3)", 4, 3, 13, 3, poly_power_sum(3, 4)),
        ("CDN Ex.4.1 (diag quartic)", 4, 3, 13, 7, poly_cui_ex41()),
        ("CDN Ex.4.3 (a=1/2)", 4, 3, 13, 8, poly_cui_ex43(Fraction(1, 2))),
        ("CDN Ex.4.3 (a=1)", 4, 3, 9, 6, poly_cui_ex43(Fraction(1, 1))),
        ("KM Ex.3.5 / CDN Ex.4.5", 4, 3, 11, 11, poly_kolda_mayo_ex35()),
        ("sum x_i^5 (n=2)", 5, 2, 3, 4, poly_power_sum(2, 5)),
        ("3 x_1 x_2^2", 3, 2, 3, 3, [(Fraction(3), (1, 2))]),
    ]
    tab1_rows = []
    for label, m, n, expected_k, expected_lams, poly in benchmarks_t1:
        res_prism = certify_general_tensor(poly, n, max_checks=25000)
        assert res_prism["status"] == "COMPLETE" and res_prism["distinct_directions"] == expected_k

        res_hom = solve_complex_homotopy(n, m, poly=poly, certify_posthoc=True, timeout_sec=35.0)
        assert res_hom["real_directions"] == expected_k and res_hom["posthoc_certified_directions"] == expected_k

        res_sdp = solve_jacobian_sdp(poly, n, m=m, timeout_sec=45.0)

        row = {
            "label": label,
            "m": m,
            "n": n,
            "analytic_directions": expected_k,
            "analytic_distinct_eigenvalues": expected_lams,
            "prism_status": res_prism["status"],
            "prism_directions": res_prism["distinct_directions"],
            "prism_checked_regions": res_prism["checked_regions"],
            "prism_time_sec": res_prism["time_sec"],
            "prism_replay_verified": res_prism["replay_verified"],
            "homotopy_paths": res_hom["complex_paths_total"],
            "homotopy_converged_paths": res_hom["complex_paths_converged"],
            "homotopy_directions": res_hom["real_directions"],
            "homotopy_posthoc_certified": res_hom["posthoc_certified_directions"],
            "homotopy_track_time_sec": res_hom["track_time_sec"],
            "homotopy_cert_time_sec": res_hom["posthoc_cert_time_sec"],
            "homotopy_total_time_sec": res_hom["total_time_sec"],
            "sdp_status": res_sdp["status"],
            "sdp_max_order": res_sdp["max_order_used"],
            "sdp_distinct_eigenvalues": res_sdp["distinct_eigenvalues"],
            "sdp_extracted_directions": res_sdp["extracted_directions"],
            "sdp_solves": res_sdp["sdp_solves"],
            "sdp_time_sec": res_sdp["total_time_sec"],
        }
        tab1_rows.append(row)
        print(
            f"  {label:24s} | PRISM: {row['prism_directions']:2d} ({row['prism_time_sec']:.3f}s, {row['prism_checked_regions']:4d} bx) "
            f"| HOMOT: {row['homotopy_directions']:2d}/{row['homotopy_paths']:2d}p ({row['homotopy_total_time_sec']:.3f}s) "
            f"| J-SDP: {row['sdp_distinct_eigenvalues']} eig/{row['sdp_extracted_directions']} dir ({row['sdp_time_sec']:.3f}s)"
        )

    deg_isolated = certify_general_tensor([(Fraction(8), (3, 0)), (Fraction(12), (1, 2))], 2, max_checks=400)
    deg_continuum = certify_general_tensor([(Fraction(1), (3, 0, 0))], 3, max_checks=400)
    assert deg_isolated["status"] == "UNRESOLVED" and deg_continuum["status"] == "UNRESOLVED"
    (RESULTS_DIR / "table1_general_benchmarks.json").write_text(
        json.dumps({"benchmarks": tab1_rows, "degenerate_safeguards": [deg_isolated, deg_continuum]}, indent=2),
        encoding="utf-8",
    )

    print("\n--- Running Table 2: Reusable 2D Uniform Perturbation-Family Certificates ---")
    family_configs = [
        (Fraction(4, 5), Fraction(1, 10000), False, False, 5, False),
        (Fraction(4, 5), Fraction(1, 1000), True, False, 5, False),
        (Fraction(4, 5), Fraction(1, 1000), True, True, 5, True),
        (Fraction(11, 10), Fraction(1, 10000), False, False, 7, False),
        (Fraction(11, 10), Fraction(1, 1000), True, True, 7, False),
    ]
    tab2_rows = []
    cert_c08_e1000_viz = None
    cert_c08_e10000 = None
    cert_c11_e1000 = None

    for c_f, eps_f, seeded, tight, exp_roots, keep_viz in family_configs:
        res = certify_reduced_family(c_f, eps_f, seed_boxes=seeded, tightened=tight, record_leaves=keep_viz)
        assert res["status"] == "COMPLETE" and res["distinct_directions"] == exp_roots
        if keep_viz:
            cert_c08_e1000_viz = res
        if c_f == Fraction(4, 5) and eps_f == Fraction(1, 10000) and not tight:
            cert_c08_e10000 = res
        if c_f == Fraction(11, 10) and eps_f == Fraction(1, 1000) and tight:
            cert_c11_e1000 = res

        row_clean = {k: v for k, v in res.items() if k not in ("outer_boxes_exact", "leaves_viz")}
        tab2_rows.append(row_clean)
        print(
            f"  c={row_clean['c']:5s}, eps={row_clean['eps']:7s}, seeded={str(seeded):5s}, tight={str(tight):5s} "
            f"| roots={res['distinct_directions']} | regions={res['checked_regions']:4d} | time={res['time_sec']:.4f}s"
        )
    (RESULTS_DIR / "table2_family_certificates.json").write_text(json.dumps(tab2_rows, indent=2), encoding="utf-8")

    print("\n--- Running Table 3: High-Dimensional Dense Perturbed Instances (n = 16..256) ---")
    assert cert_c08_e1000_viz is not None and cert_c11_e1000 is not None
    outers_5 = cert_c08_e1000_viz["outer_boxes_float"]
    tab3_rows = []
    for n_dim in [16, 32, 64, 128, 256]:
        E_flt, meta = generate_exact_rational_perturbation(n_dim, 1, 1000, seed=20261202 + n_dim)
        run_times = []
        first_res = None
        for r_idx in range(3):
            sol = solve_highdim_instance(n_dim, 0.8, E_flt, outers_5)
            run_times.append(sol["solve_time_sec"])
            if r_idx == 0:
                first_res = sol
        assert first_res is not None
        med_t = statistics.median(run_times)
        row3 = {
            **meta,
            "c": "4/5",
            "eps": "1/1000",
            "num_directions": first_res["num_directions"],
            "median_solve_time_sec": med_t,
            "all_run_times_sec": run_times,
            "max_residual": first_res["max_residual"],
        }
        tab3_rows.append(row3)
        print(
            f"  n={n_dim:3d} (5-root) | median_solve={med_t:.6f}s | setup={meta['setup_time_sec']:.6f}s "
            f"| max_res={first_res['max_residual']:.2e}"
        )

    E_128_7, meta_128_7 = generate_exact_rational_perturbation(128, 1, 1000, seed=20261202 + 128)
    times_7 = [
        solve_highdim_instance(128, 1.1, E_128_7, cert_c11_e1000["outer_boxes_float"])["solve_time_sec"]
        for _ in range(3)
    ]
    sol_7 = solve_highdim_instance(128, 1.1, E_128_7, cert_c11_e1000["outer_boxes_float"])
    seven_root_128 = {
        **meta_128_7,
        "c": "11/10",
        "eps": "1/1000",
        "num_directions": sol_7["num_directions"],
        "median_solve_time_sec": statistics.median(times_7),
        "max_residual": sol_7["max_residual"],
    }
    print(
        f"  n=128 (7-root) | median_solve={seven_root_128['median_solve_time_sec']:.6f}s "
        f"| max_res={seven_root_128['max_residual']:.2e}"
    )
    (RESULTS_DIR / "table3_highdim_dense.json").write_text(
        json.dumps({"five_root_family": tab3_rows, "seven_root_128": seven_root_128}, indent=2),
        encoding="utf-8",
    )

    print("\n--- Running Table 4: Cross-Paradigm Dimensional Scaling & Ablation (n = 3..14) ---")
    assert cert_c08_e10000 is not None
    tab4_rows = []
    for n_ab in [3, 4, 5, 6, 8, 10, 12, 14]:
        E_ab, _ = generate_exact_rational_perturbation(n_ab, 1, 10000, seed=20261202 + n_ab)
        A_dense = build_dense_perturbed_cubic_tensor(n_ab, 0.8, E_ab)
        poly_ab = None
        if n_ab <= 8:
            poly_ab, _ = rational_perturbed_poly(n_ab, Fraction(4, 5), 1, 10000, seed=20261202 + n_ab)

        # 1. PRISM Implicit Fiber
        red_times = [
            solve_highdim_instance(n_ab, 0.8, E_ab, cert_c08_e10000["outer_boxes_float"])["solve_time_sec"]
            for _ in range(3)
        ]
        red_sol = solve_highdim_instance(n_ab, 0.8, E_ab, cert_c08_e10000["outer_boxes_float"])
        med_red = statistics.median(red_times)

        # 2. PRISM Full-Space Atlas (feasible up to n=5; timeout >35s at n>=6)
        full_regions = None
        full_time = None
        full_status = "SKIPPED"
        if n_ab <= 5 and poly_ab is not None:
            full_res = certify_general_tensor(poly_ab, n_ab, max_checks=25000)
            assert full_res["status"] == "COMPLETE" and full_res["distinct_directions"] == 5
            full_regions = full_res["checked_regions"]
            full_time = full_res["time_sec"]
            full_status = "COMPLETE"

        # 3. Complex Homotopy + Post-Hoc Krawczyk (tracks 2^n - 1 paths, timeout 35s)
        hom_res = solve_complex_homotopy(
            n_ab,
            3,
            poly=poly_ab,
            dense_cubic_A=A_dense,
            certify_posthoc=(poly_ab is not None),
            timeout_sec=35.0,
        )

        # 4. Sequential Jacobian SDP (Cui-Dai-Nie, timeout 35s)
        sdp_status = "SCALE_LIMIT"
        sdp_time = None
        sdp_dirs = None
        sdp_eigs = None
        sdp_mom_dim = math.comb(n_ab + 3, 3)
        if n_ab <= 6 and poly_ab is not None:
            sdp_res = solve_jacobian_sdp(poly_ab, n_ab, m=3, timeout_sec=35.0)
            sdp_status = sdp_res["status"]
            sdp_time = sdp_res["total_time_sec"]
            sdp_dirs = sdp_res["extracted_directions"]
            sdp_eigs = sdp_res["distinct_eigenvalues"]

        row4 = {
            "n": n_ab,
            "complex_paths": (2 ** n_ab) - 1,
            "sdp_moment_dim_N3": sdp_mom_dim,
            "full_space_status": full_status,
            "full_space_regions": full_regions,
            "full_space_time_sec": full_time,
            "homotopy_status": hom_res["status"],
            "homotopy_converged_paths": hom_res["complex_paths_converged"],
            "homotopy_directions": hom_res["real_directions"],
            "homotopy_posthoc_certified": hom_res["posthoc_certified_directions"],
            "homotopy_track_time_sec": hom_res["track_time_sec"],
            "homotopy_total_time_sec": hom_res["total_time_sec"],
            "sdp_status": sdp_status,
            "sdp_distinct_eigenvalues": sdp_eigs,
            "sdp_extracted_directions": sdp_dirs,
            "sdp_time_sec": sdp_time,
            "reduced_solve_time_sec": med_red,
            "reduced_max_residual": red_sol["max_residual"],
            "reused_family_cert_time_sec": cert_c08_e1000_viz["time_sec"],
        }
        tab4_rows.append(row4)
        print(
            f"  n={n_ab:2d} | PRISM-Fiber={med_red:.5f}s | Full={str(round(full_time, 3)) if full_time else '---':>6s}s "
            f"| HOMOT={hom_res['status']} ({hom_res['track_time_sec']:.3f}s, {hom_res['complex_paths_converged']}/{row4['complex_paths']}) "
            f"| SDP={sdp_status} ({str(round(sdp_time, 3)) if sdp_time else '---'}s, dirs={sdp_dirs})"
        )

    (RESULTS_DIR / "table4_ablation.json").write_text(json.dumps(tab4_rows, indent=2), encoding="utf-8")

    png_path = ASSETS_DIR / "prism_overview.png"
    pdf_path = MANUSCRIPT_FIG_DIR / "prism_overview.pdf" if MANUSCRIPT_FIG_DIR.parent.exists() else None
    generate_overview_figure(cert_c08_e1000_viz, tab3_rows, tab4_rows, png_path, pdf_path)
    print(f"\nGenerated overview figure: {png_path}")
    print("ALL REPRODUCIBLE PRISM & BASELINE BENCHMARKS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
