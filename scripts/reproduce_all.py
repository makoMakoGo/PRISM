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
FIG_DIR = ROOT_DIR / "latex" / "figures"
ASSETS_DIR = ROOT_DIR / "assets"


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
    out_pdf: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.05, 1.0]})

    B_s = cert_viz["B_star"]
    for leaf in cert_viz["leaves_viz"]:
        (x0, x1), (y0, y1) = leaf["box"]
        if leaf["type"] == "excluded":
            rect = patches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                linewidth=0.22, edgecolor="#94a3b8", facecolor="#f1f5f9", alpha=0.9,
            )
        else:
            rect = patches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                linewidth=0.35, edgecolor="#f59e0b", facecolor="#fef3c7", alpha=0.95,
            )
        ax1.add_patch(rect)

    for (x0, x1), (y0, y1) in cert_viz["outer_boxes_float"]:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        u_rect = patches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            linewidth=1.2, edgecolor="#dc2626", facecolor="none", zorder=5,
        )
        ax1.add_patch(u_rect)
        ax1.plot(cx, cy, marker="o", markersize=4.2, color="#dc2626", zorder=6)

    ax1.set_xlim(-B_s, B_s)
    ax1.set_ylim(-B_s, B_s)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel(r"Active projective coordinate $z_1 = x_1 / x_0$")
    ax1.set_ylabel(r"Active projective coordinate $z_2 = x_2 / x_0$")
    ax1.set_title(r"(a) Reusable 2D family certificate ($c=4/5,\ \varepsilon=10^{-3}$)")

    p_excl = patches.Patch(facecolor="#f1f5f9", edgecolor="#94a3b8", label="Excluded leaf")
    p_cov = patches.Patch(facecolor="#fef3c7", edgecolor="#f59e0b", label="Covered leaf")
    p_uniq = plt.Line2D([0], [0], color="#dc2626", marker="o", markersize=4, lw=1.2, label="Certified root box (5)")
    ax1.legend(handles=[p_excl, p_cov, p_uniq], loc="lower left", fontsize=8, framealpha=0.92)

    dims_full = [r["n"] for r in tab4_rows]
    times_full = [r["full_space_time_sec"] for r in tab4_rows]
    dims_red = [r["n"] for r in tab4_rows] + [r["n"] for r in tab3_rows]
    times_red = [r["reduced_solve_time_sec"] for r in tab4_rows] + [r["median_solve_time_sec"] for r in tab3_rows]

    ax2.plot(
        dims_full, times_full,
        marker="s", markersize=5.5, lw=1.8, color="#1e293b",
        label=r"Full-space $\mathbb{R}\mathrm{P}^{n-1}$ subdivision",
    )
    ax2.plot(
        dims_red, times_red,
        marker="o", markersize=5.0, lw=1.8, color="#2563eb",
        label="PRISM implicit fiber solver (reusing 2D cert.)",
    )
    ax2.axhline(
        cert_viz["time_sec"], color="#dc2626", ls="--", lw=1.1,
        label=f"One-time 2D family cert. ({cert_viz['time_sec']:.2f} s, all $n\\geq 3$)",
    )

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-3, 180.0)
    ax2.set_xticks([3, 4, 8, 16, 32, 64, 128, 256])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel(r"Ambient tensor dimension $n$")
    ax2.set_ylabel("Wall-clock runtime (seconds, log scale)")
    ax2.set_title("(b) Dimensional scaling up to $n=256$")
    ax2.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.94)

    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS_DIR / "prism_overview.png", dpi=220, bbox_inches="tight", facecolor="white")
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
    FIG_DIR.mkdir(parents=True, exist_ok=True)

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

    fig_path = FIG_DIR / "prism_overview.pdf"
    generate_overview_figure(cert_c08_e1000_viz, tab3_rows, tab4_rows, fig_path)
    print(f"\nGenerated vector figure: {fig_path}")
    print("ALL REPRODUCIBLE PRISM BENCHMARKS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
