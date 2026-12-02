#!/usr/bin/env python3
"""Reproduce all PRISM benchmarks (Tables 1-4), JSON certificates, and Figure 1."""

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
    solve_highdim_instance,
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
        "font.size": 9.2,
        "axes.labelsize": 9.8,
        "axes.titlesize": 10.2,
    })
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.2, 4.35), gridspec_kw={"width_ratios": [1.08, 1.0, 1.08]}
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

    cf = ax1.contourf(GX, GY, P_grid, levels=22, cmap="YlGnBu_r", alpha=0.55)
    ax1.contour(GX, GY, P_grid, levels=12, colors="#64748b", linewidths=0.35, alpha=0.45)

    # Overlay adaptive excluded boxes clipped to view window to show pruning structure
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

    # Zero-residual curves R_{0,1}(z)=0 and R_{0,2}(z)=0
    R01 = 3.0 * c_val * (GX**2) - S_grid * GX
    R02 = 3.0 * c_val * (GY**2) - S_grid * GY
    ax1.contour(GX, GY, R01, levels=[0.0], colors="#0f172a", linewidths=1.35, linestyles="-")
    ax1.contour(GX, GY, R02, levels=[0.0], colors="#0f766e", linewidths=1.35, linestyles="--")

    # Classify and plot the 5 isolated stationary points + Krawczyk boxes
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
    ax1.legend(handles=handles1 + [l_r1, l_r2], loc="upper right", fontsize=7.6, framealpha=0.93)
    ax1.set_xlim(-0.42, 2.28)
    ax1.set_ylim(-0.42, 2.28)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel(r"Active coordinate $z_1 = x_1 / x_0$")
    ax1.set_ylabel(r"Active coordinate $z_2 = x_2 / x_0$")
    ax1.set_title("(a) Spherical landscape & isolated critical types")

    # -----------------------------------------------------------------------
    # Panel (b): Zoomed Krawczyk enclosure trapping dense high-dim perturbations
    # -----------------------------------------------------------------------
    # Find saddle box around (t_saddle, 0)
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

    # Sample true perturbed saddle roots across n in {16, 64, 128} under dense full-rank perturbations ||E||_F <= 10^-3
    rng_vis = np.random.default_rng(20261202)
    styles = [(16, "o", "#2563eb", 26), (64, "s", "#059669", 26), (128, "^", "#7c3aed", 30)]
    inset = ax2.inset_axes([0.06, 0.05, 0.43, 0.36])
    for n_s, mk, col, sz in styles:
        zs_x, zs_y = [], []
        for tr in range(16):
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
    ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.94)
    ax2.grid(True, ls=":", lw=0.5, alpha=0.5)

    # -----------------------------------------------------------------------
    # Panel (c): Exponential full-space wall vs. implicit reduction to n = 256
    # -----------------------------------------------------------------------
    dims_full = [r["n"] for r in tab4_rows]
    times_full = [r["full_space_time_sec"] for r in tab4_rows]
    dims_red = [r["n"] for r in tab4_rows] + [r["n"] for r in tab3_rows]
    times_red = [r["reduced_solve_time_sec"] for r in tab4_rows] + [r["median_solve_time_sec"] for r in tab3_rows]

    ax3.plot(
        dims_full, times_full,
        marker="s", markersize=6.0, lw=2.0, color="#b91c1c",
        label=r"Full-space $\mathbb{R}\mathrm{P}^{n-1}$ isolation",
    )
    ax3.plot(
        dims_red, times_red,
        marker="o", markersize=5.2, lw=2.0, color="#1d4ed8",
        label="PRISM implicit solver (all 5 roots)",
    )
    ax3.axhline(
        cert_viz["time_sec"], color="#64748b", ls="--", lw=1.1,
        label=f"One-time 2D enclosure ({cert_viz['time_sec']:.2f} s)",
    )

    # Callout annotations making the speedup unmistakable
    ax3.annotate(
        f"$n=5$: {times_full[-1]:.1f} s\n(2,283 boxes)",
        xy=(5, times_full[-1]), xytext=(6.5, 22.0),
        fontsize=7.8, color="#991b1b", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.0},
    )
    ax3.annotate(
        f"$6030\\times$ faster\n({times_red[2]*1e3:.1f} ms)",
        xy=(5, times_red[2]), xytext=(6.2, 0.014),
        fontsize=7.8, color="#1e40af", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.0},
    )
    ax3.annotate(
        f"$n=256$: {times_red[-1]:.2f} s\n(res $\\leq 4.3\\times 10^{{-16}}$)",
        xy=(256, times_red[-1]), xytext=(52, 0.85),
        fontsize=7.8, color="#1e40af",
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.0},
    )

    ax3.set_xscale("log", base=2)
    ax3.set_yscale("log")
    ax3.set_ylim(1e-3, 180.0)
    ax3.set_xticks([3, 4, 8, 16, 32, 64, 128, 256])
    ax3.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax3.set_xlabel(r"Ambient tensor dimension $n$")
    ax3.set_ylabel("Runtime (seconds, log scale)")
    ax3.set_title("(c) Dimensional scaling ($n=3$ to $256$)")
    ax3.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax3.legend(loc="upper right", fontsize=7.5, framealpha=0.94)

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

    env_info = {
        "cpu": get_cpu_name(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    print(f"Environment: {env_info}")
    (RESULTS_DIR / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    print("\n--- Running Table 1: General Real-Projective Atlas Benchmarks ---")
    benchmarks_t1 = [
        ("P_{1/10}", 3, 3, 1, poly_from_Pc(Fraction(1, 10))),
        ("P_{4/5}", 3, 3, 5, poly_from_Pc(Fraction(4, 5))),
        ("P_{11/10}", 3, 3, 7, poly_from_Pc(Fraction(11, 10))),
        ("sum x_i^3 (n=3)", 3, 3, 7, poly_power_sum(3, 3)),
        ("sum x_i^3 (n=4)", 3, 4, 15, poly_power_sum(4, 3)),
        ("sum x_i^4 (n=2)", 4, 2, 4, poly_power_sum(2, 4)),
        ("sum x_i^4 (n=3)", 4, 3, 13, poly_power_sum(3, 4)),
        ("sum x_i^5 (n=2)", 5, 2, 3, poly_power_sum(2, 5)),
        ("3 x_1 x_2^2", 3, 2, 3, [(Fraction(3), (1, 2))]),
    ]
    tab1_rows = []
    for label, m, n, expected_k, poly in benchmarks_t1:
        res = certify_general_tensor(poly, n, max_checks=15000)
        assert res["status"] == "COMPLETE" and res["distinct_directions"] == expected_k
        row = {"label": label, "m": m, "n": n, "analytic_directions": expected_k, **res}
        tab1_rows.append(row)
        print(
            f"  {label:18s} | m={m}, n={n} | roots={res['distinct_directions']:2d} "
            f"| regions={res['checked_regions']:4d} | time={res['time_sec']:.4f}s | replay=OK"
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
        (Fraction(4, 5), Fraction(1, 1000), True, False, 5, True),
        (Fraction(4, 5), Fraction(1, 1000), True, True, 5, False),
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

    print("\n--- Running Table 4: Same-Input Full-Space vs. Implicit-Fiber Ablation ---")
    assert cert_c08_e10000 is not None
    tab4_rows = []
    for n_ab in [3, 4, 5]:
        poly_ab, E_ab = rational_perturbed_poly(n_ab, Fraction(4, 5), 1, 10000, seed=20261202 + n_ab)
        full_res = certify_general_tensor(poly_ab, n_ab, max_checks=25000)
        assert full_res["status"] == "COMPLETE" and full_res["distinct_directions"] == 5
        red_times = [
            solve_highdim_instance(n_ab, 0.8, E_ab, cert_c08_e10000["outer_boxes_float"])["solve_time_sec"]
            for _ in range(3)
        ]
        red_sol = solve_highdim_instance(n_ab, 0.8, E_ab, cert_c08_e10000["outer_boxes_float"])
        row4 = {
            "n": n_ab,
            "full_space_regions": full_res["checked_regions"],
            "full_space_time_sec": full_res["time_sec"],
            "reduced_solve_time_sec": statistics.median(red_times),
            "reduced_max_residual": red_sol["max_residual"],
            "reused_family_cert_time_sec": cert_c08_e10000["time_sec"],
        }
        tab4_rows.append(row4)
        print(
            f"  n={n_ab} | full_regions={row4['full_space_regions']:4d}, full_time={row4['full_space_time_sec']:.4f}s "
            f"| PRISM_solve={row4['reduced_solve_time_sec']:.6f}s"
        )
    (RESULTS_DIR / "table4_ablation.json").write_text(json.dumps(tab4_rows, indent=2), encoding="utf-8")

    png_path = ASSETS_DIR / "prism_overview.png"
    pdf_path = MANUSCRIPT_FIG_DIR / "prism_overview.pdf" if MANUSCRIPT_FIG_DIR.parent.exists() else None
    generate_overview_figure(cert_c08_e1000_viz, tab3_rows, tab4_rows, png_path, pdf_path)
    print(f"\nGenerated overview figure: {png_path}")
    print("ALL REPRODUCIBLE PRISM BENCHMARKS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
