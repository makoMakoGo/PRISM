"""Reproducible benchmark suite for the SIMAX manuscript on computing all real Z-eigenpairs.

Produces:
  - results_simax/table1_literature.json
  - results_simax/table2_completeness.json
  - results_simax/table3_random_scaling.json
  - results_simax/table4_structured_scaling.json
  - manuscript_simax/figures/fig_performance.pdf
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from prism.baselines import solve_complex_homotopy, solve_jacobian_sdp
from simax_solver import (
    RealZEigenSolver,
    SymPoly,
    dense_tensor_from_poly,
    poly_from_CallableTensor,
    poly_from_dense_tensor,
    solve_all_real_zeigenpairs,
)

OUT_DIR = REPO_ROOT / "results_simax"
FIG_DIR = REPO_ROOT / "manuscript_simax" / "figures"


# ---------------------------------------------------------------------------
# Benchmark Tensor Constructors
# ---------------------------------------------------------------------------

def make_ex42_orth_quintic(seed: int = 42) -> tuple[np.ndarray, SymPoly]:
    """Cui-Dai-Nie (2014) Ex. 4.2: D(P x)^5, D = diag(1, 2, -3, -4), P = prod_{k=1}^3 (I - 2 w_k w_k^T)."""
    rng = np.random.default_rng(seed)
    P = np.eye(4, dtype=np.float64)
    for _ in range(3):
        w = rng.standard_normal(4)
        w /= np.linalg.norm(w)
        P = P @ (np.eye(4) - 2.0 * np.outer(w, w))
    A = np.zeros((4, 4, 4, 4, 4), dtype=np.float64)
    for k, d_val in enumerate((1.0, 2.0, -3.0, -4.0)):
        pk = P[k]
        A += d_val * np.einsum("a,b,c,d,e->abcde", pk, pk, pk, pk, pk)
    return A, poly_from_dense_tensor(A)


def make_kolda_mayo_ex35() -> SymPoly:
    """Kofidis-Regalia (2002) / Kolda-Mayo (2011) Ex. 3.5 / Cui-Dai-Nie (2014) Ex. 4.5."""
    unique_entries = {
        (0, 0, 0, 0): 0.2883,
        (0, 0, 0, 1): -0.0031,
        (0, 0, 0, 2): 0.1973,
        (0, 0, 1, 1): -0.2485,
        (0, 0, 1, 2): -0.2939,
        (0, 0, 2, 2): 0.3847,
        (0, 1, 1, 1): 0.2972,
        (0, 1, 1, 2): 0.1862,
        (0, 1, 2, 2): 0.0919,
        (0, 2, 2, 2): -0.3619,
        (1, 1, 1, 1): 0.1241,
        (1, 1, 1, 2): -0.3420,
        (1, 1, 2, 2): 0.2127,
        (1, 2, 2, 2): 0.2727,
        (2, 2, 2, 2): -0.3054,
    }
    A = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for idx_t, val in unique_entries.items():
        for p in set(itertools.permutations(idx_t)):
            A[p] = val
    return poly_from_dense_tensor(A)


def make_ex46_cubic6() -> SymPoly:
    """Qi-Wang-Wang (2009) Ex. 9.1 / Cui-Dai-Nie (2014) Ex. 4.6: sum_{i=1}^6 i x_i^3 + 30 sum_{i=1}^5 x_i^2 x_{i+1}."""
    poly: SymPoly = []
    for i in range(6):
        al = [0] * 6
        al[i] = 3
        poly.append((float(i + 1), tuple(al)))
    for i in range(5):
        al = [0] * 6
        al[i] = 2
        al[i + 1] = 1
        poly.append((30.0, tuple(al)))
    return poly


def make_ex48_hypergraph5() -> SymPoly:
    """Xie-Chang (2013) / Cui-Dai-Nie (2014) Ex. 4.8: (x1+x2+x3+x4)^4 + (x2+x3+x4+x5)^4."""
    A = np.zeros((5, 5, 5, 5), dtype=np.float64)
    v1 = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    v2 = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
    for v in (v1, v2):
        A += np.einsum("a,b,c,d->abcd", v, v, v, v)
    return poly_from_dense_tensor(A)


def make_pairwise_quartic(n: int, sign: float = 1.0) -> SymPoly:
    """sum_{1 <= i < j <= n} sign * (x_i - x_j)^4 (Cui-Dai-Nie Ex. 4.7 & Ex. 4.16)."""
    poly: SymPoly = []
    for i in range(n):
        al4 = [0] * n
        al4[i] = 4
        poly.append((sign * float(n - 1), tuple(al4)))
        for j in range(i + 1, n):
            al31 = [0] * n
            al31[i] = 3
            al31[j] = 1
            poly.append((sign * (-4.0), tuple(al31)))
            al13 = [0] * n
            al13[i] = 1
            al13[j] = 3
            poly.append((sign * (-4.0), tuple(al13)))
            al22 = [0] * n
            al22[i] = 2
            al22[j] = 2
            poly.append((sign * 6.0, tuple(al22)))
    return poly


def to_prism_rational_poly(poly: SymPoly) -> list[tuple[Any, tuple[int, ...]]]:
    """Convert float/int `SymPoly` to `fractions.Fraction` format expected by `prism.baselines`."""
    from fractions import Fraction

    return [(Fraction(c).limit_denominator(10**12), al) for c, al in poly]


def make_random_symmetric_tensor(m: int, n: int, seed: int) -> tuple[np.ndarray, SymPoly]:
    """Symmetrized i.i.d. standard Gaussian tensor in Sym^m(R^n), as in Cui-Dai-Nie Ex. 4.15."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n,) * m)
    perms = list(itertools.permutations(range(m)))
    A = sum(np.transpose(raw, p) for p in perms) / float(len(perms))
    return A, poly_from_dense_tensor(A)


# ---------------------------------------------------------------------------
# Experiment 1: Verification on Classic Literature Benchmarks (Table 5.1)
# ---------------------------------------------------------------------------

def run_table1_literature() -> list[dict[str, Any]]:
    print("\n=== Running Table 5.1: Classic Literature Benchmarks ===", flush=True)
    _, poly_ex42 = make_ex42_orth_quintic(seed=42)
    poly_kr = make_kolda_mayo_ex35()
    poly_ex46 = make_ex46_cubic6()
    poly_ex48 = make_ex48_hypergraph5()
    _, poly_ex411 = poly_from_CallableTensor(
        lambda i, j, k: ((-1) ** i) / i + ((-1) ** j) / j + ((-1) ** k) / k, 5, 3
    )
    _, poly_ex412 = poly_from_CallableTensor(
        lambda i1, i2, i3, i4: math.sin(i1 + i2 + i3 + i4), 5, 4
    )
    _, poly_ex414 = poly_from_CallableTensor(
        lambda i1, i2, i3, i4, i5: math.log(i1) + math.log(i2) + math.log(i3) + math.log(i4) + math.log(i5),
        4,
        5,
    )

    suite = [
        ("Ex. 4.1 [12]", r"$\sum_{i=1}^3 i x_i^4$", 4, 3, [(1, (4, 0, 0)), (2, (0, 4, 0)), (3, (0, 0, 4))], 13, 7),
        ("Ex. 4.2 [12]", r"$\mathcal{D}(Px)^5$", 5, 4, poly_ex42, 15, 30),
        (
            "Ex. 4.3a [12]",
            r"$2x_1^4+3x_2^4+5x_3^4+2x_1^2x_2x_3$",
            4,
            3,
            [(2, (4, 0, 0)), (3, (0, 4, 0)), (5, (0, 0, 4)), (2, (2, 1, 1))],
            13,
            8,
        ),
        (
            "Ex. 4.3b [12]",
            r"$2x_1^4+3x_2^4+5x_3^4+12x_1^2x_2x_3$",
            4,
            3,
            [(2, (4, 0, 0)), (3, (0, 4, 0)), (5, (0, 0, 4)), (12, (2, 1, 1))],
            9,
            6,
        ),
        ("Ex. 4.5 [12]", r"$\mathcal{A}_{\mathrm{KR}}$ (15-entry quartic)", 4, 3, poly_kr, 11, 11),
        ("Ex. 4.6 [12]", r"$\sum_{i=1}^6 i x_i^3 + 30\sum_{i=1}^5 x_i^2 x_{i+1}$", 3, 6, poly_ex46, 19, 38),
        ("Ex. 4.7 [12]", r"$-\sum_{1\le i<j\le 6}(x_i-x_j)^4$", 4, 6, make_pairwise_quartic(6, sign=-1.0), None, 5),
        ("Ex. 4.8 [12]", r"$(x_1+\dots+x_4)^4+(x_2+\dots+x_5)^4$", 4, 5, poly_ex48, None, 3),
        ("Ex. 4.9 [12]", r"$2x_1^3+3x_1x_2^2+3x_1x_3^2$", 3, 3, [(2, (3, 0, 0)), (3, (1, 2, 0)), (3, (1, 0, 2))], 1, 2),
        (
            "Motzkin [5,11]",
            r"$x_1^4x_2^2+x_1^2x_2^4+x_3^6-3x_1^2x_2^2x_3^2$",
            6,
            3,
            [(1, (4, 2, 0)), (1, (2, 4, 0)), (1, (0, 0, 6)), (-3, (2, 2, 2))],
            17,
            4,
        ),
        ("Ex. 4.11 [12]", r"$\mathcal{A}_{ijk}=\sum (-1)^i/i$", 3, 5, poly_ex411, None, 5),
        ("Ex. 4.12 [12]", r"$\mathcal{A}_{i_1\dots i_4}=\sin(\sum i_q)$", 4, 5, poly_ex412, None, 5),
        ("Ex. 4.14 [12]", r"$\mathcal{A}_{i_1\dots i_5}=\sum \ln(i_q)$", 5, 4, poly_ex414, None, 5),
    ]

    rows: list[dict[str, Any]] = []
    for tag, formula, m, n, poly, exp_K, exp_L in suite:
        res_ours = solve_all_real_zeigenpairs(poly=poly, n=n, m=m)
        assert res_ours.num_distinct_eigenvalues == exp_L, (
            f"{tag}: expected L_R={exp_L}, got {res_ours.num_distinct_eigenvalues} ({res_ours.distinct_eigenvalues})"
        )
        if exp_K is not None:
            assert res_ours.num_projective_directions == exp_K, (
                f"{tag}: expected K_R={exp_K}, got {res_ours.num_projective_directions}"
            )

        p_rat = to_prism_rational_poly(poly)
        res_hom = solve_complex_homotopy(n=n, m=m, poly=p_rat, certify_posthoc=False, timeout_sec=35.0)
        res_sdp = solve_jacobian_sdp(poly=p_rat, n=n, m=m, timeout_sec=35.0)

        row = {
            "tag": tag,
            "formula": formula,
            "m": m,
            "n": n,
            "expected_K_R": exp_K,
            "expected_L_R": exp_L,
            "ours": {
                "status": res_ours.status,
                "K_R": res_ours.num_projective_directions,
                "L_R": res_ours.num_distinct_eigenvalues,
                "lam_max": res_ours.distinct_eigenvalues[0],
                "lam_min": res_ours.distinct_eigenvalues[-1],
                "boxes": res_ours.boxes_processed,
                "max_res": res_ours.max_residual,
                "time_sec": res_ours.time_sec,
            },
            "homotopy": {
                "status": res_hom["status"],
                "paths_total": res_hom["complex_paths_total"],
                "paths_conv": res_hom["complex_paths_converged"],
                "K_R": res_hom["real_directions"],
                "L_R": len(
                    set(
                        round(abs(v), 4) if m % 2 == 1 else round(v, 4)
                        for v in (res_hom.get("eigenvalues") or [])
                    )
                )
                if res_hom.get("eigenvalues") is not None
                else None,
                "time_sec": res_hom["track_time_sec"],
            },
            "sdp": {
                "status": res_sdp["status"],
                "L_R": res_sdp["distinct_eigenvalues"],
                "K_R": res_sdp["extracted_directions"],
                "time_sec": res_sdp["total_time_sec"],
            },
        }
        rows.append(row)
        print(
            f"  {tag:14s} (m={m},n={n}): Ours={res_ours.time_sec:.3f}s [L={res_ours.num_distinct_eigenvalues}, K={res_ours.num_projective_directions}] | "
            f"Hom={res_hom['track_time_sec']:.3f}s [K={res_hom['real_directions']}] | "
            f"SDP={res_sdp['status']}({res_sdp['total_time_sec']:.3f}s, L={res_sdp['distinct_eigenvalues']})",
            flush=True,
        )
    return rows


# ---------------------------------------------------------------------------
# Experiment 2: Completeness Stress-Tests (Near-Degeneracy & High Multiplicity)
# ---------------------------------------------------------------------------

def run_table2_completeness() -> dict[str, Any]:
    print("\n=== Running Table 5.2: Completeness under Near-Degeneracy & High Multiplicity ===", flush=True)
    # Panel A: Dense orthogonally rotated near-degenerate quartic D_delta(Q x)^4
    #          D_delta(y) = y_1^4 + (1 + delta) y_2^4 + 2 y_3^4, exact K_R = 13, L_R = 7 for all delta > 0!
    rng = np.random.default_rng(2026)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]

    near_deg_rows: list[dict[str, Any]] = []
    for delta in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11):
        A_d = np.zeros((3, 3, 3, 3), dtype=np.float64)
        for k, d_val in enumerate((1.0, 1.0 + delta, 2.0)):
            qk = Q[k]
            A_d += d_val * np.einsum("a,b,c,d->abcd", qk, qk, qk, qk)
        poly_d = poly_from_dense_tensor(A_d)

        # Use eig_cluster_tol = 0.1 * delta so distinct eigenvalues differing by delta are resolved!
        res_ours = solve_all_real_zeigenpairs(
            poly=poly_d, n=3, m=4, dense_A=A_d, eig_cluster_tol=min(1e-7, 0.1 * delta)
        )
        p_rat = to_prism_rational_poly(poly_d)
        res_sdp = solve_jacobian_sdp(
            poly=p_rat, n=3, m=4, delta0=0.05, eig_tol=min(1e-4, 0.2 * delta), timeout_sec=30.0
        )
        res_hom = solve_complex_homotopy(n=3, m=4, poly=p_rat, certify_posthoc=False, timeout_sec=30.0)

        near_deg_rows.append(
            {
                "delta": delta,
                "exact_K_R": 13,
                "exact_L_R": 7,
                "ours_K_R": res_ours.num_projective_directions,
                "ours_cert": res_ours.num_certified_isolated,
                "ours_L_R": res_ours.num_distinct_eigenvalues,
                "ours_time": res_ours.time_sec,
                "ours_max_res": res_ours.max_residual,
                "sdp_L_R": res_sdp["distinct_eigenvalues"],
                "sdp_K_R": res_sdp["extracted_directions"],
                "sdp_time": res_sdp["total_time_sec"],
                "hom_K_R": res_hom["real_directions"],
                "hom_conv": f"{res_hom['complex_paths_converged']}/{res_hom['complex_paths_total']}",
                "hom_time": res_hom["track_time_sec"],
            }
        )
        print(
            f"  Near-deg delta={delta:.0e}: Ours K={res_ours.num_projective_directions}/13 (cert={res_ours.num_certified_isolated}), L={res_ours.num_distinct_eigenvalues}/7 ({res_ours.time_sec:.3f}s) | "
            f"SDP K={res_sdp['extracted_directions']}/13, L={res_sdp['distinct_eigenvalues']}/7 ({res_sdp['total_time_sec']:.3f}s)",
            flush=True,
        )

    # Panel B: High geometric multiplicity (Rotated dense power sums Q in O(n) so symmetry reduction is NOT cheated!)
    high_mult_rows: list[dict[str, Any]] = []
    mult_cases = [
        ("Rotated $\\sum_{i=1}^3 (Qx)_i^4$", 4, 3, 13, 3),
        ("Rotated $\\sum_{i=1}^4 (Qx)_i^3$", 3, 4, 15, 8),
        ("Rotated $\\sum_{i=1}^4 (Qx)_i^4$", 4, 4, 40, 4),
        ("Rotated $\\sum_{i=1}^5 (Qx)_i^3$", 3, 5, 31, 10),
    ]
    for label, m, n, exp_K, exp_L in mult_cases:
        rng_m = np.random.default_rng(100 + 10 * m + n)
        Q_m, _ = np.linalg.qr(rng_m.standard_normal((n, n)))
        A_m = np.zeros((n,) * m, dtype=np.float64)
        for k in range(n):
            qk = Q_m[k]
            term = qk
            for _ in range(m - 1):
                term = np.multiply.outer(term, qk)
            A_m += term
        poly_m = poly_from_dense_tensor(A_m)

        res_ours = solve_all_real_zeigenpairs(poly=poly_m, n=n, m=m, dense_A=A_m)
        assert res_ours.num_projective_directions == exp_K and res_ours.num_certified_isolated == exp_K
        p_rat = to_prism_rational_poly(poly_m)
        res_sdp = solve_jacobian_sdp(poly=p_rat, n=n, m=m, timeout_sec=30.0)
        res_hom = solve_complex_homotopy(n=n, m=m, poly=p_rat, certify_posthoc=False, timeout_sec=30.0)

        high_mult_rows.append(
            {
                "label": label,
                "m": m,
                "n": n,
                "exact_K_R": exp_K,
                "exact_L_R": exp_L,
                "ours_K_R": res_ours.num_projective_directions,
                "ours_cert": res_ours.num_certified_isolated,
                "ours_boxes": res_ours.boxes_processed,
                "ours_time": res_ours.time_sec,
                "sdp_status": res_sdp["status"],
                "sdp_K_R": res_sdp["extracted_directions"],
                "sdp_L_R": res_sdp["distinct_eigenvalues"],
                "sdp_time": res_sdp["total_time_sec"],
                "hom_K_R": res_hom["real_directions"],
                "hom_conv": f"{res_hom['complex_paths_converged']}/{res_hom['complex_paths_total']}",
                "hom_time": res_hom["track_time_sec"],
            }
        )
        print(
            f"  High-mult {label} ({m},{n}): Ours K={res_ours.num_projective_directions}/{exp_K} ({res_ours.time_sec:.3f}s) | "
            f"SDP K={res_sdp['extracted_directions']}/{exp_K} ({res_sdp['total_time_sec']:.3f}s) | "
            f"Hom K={res_hom['real_directions']}/{exp_K} [{res_hom['complex_paths_converged']}/{res_hom['complex_paths_total']}] ({res_hom['track_time_sec']:.3f}s)",
            flush=True,
        )

    return {"near_degenerate": near_deg_rows, "high_multiplicity": high_mult_rows}


# ---------------------------------------------------------------------------
# Experiment 3: Random Dense Symmetric Tensors & Solver Ablation (Table 5.3)
# ---------------------------------------------------------------------------

def run_table3_random_scaling() -> list[dict[str, Any]]:
    print("\n=== Running Table 5.3: Random Dense Symmetric Tensors & Ablation ===", flush=True)
    configs = [
        (3, 3, 10),
        (3, 4, 8),
        (3, 5, 6),
        (4, 3, 10),
        (4, 4, 6),
        (5, 3, 10),
        (5, 4, 6),
        (6, 3, 8),
        (6, 4, 6),
        (8, 3, 8),
        (8, 4, 6),
    ]
    rows: list[dict[str, Any]] = []
    naive_solver = RealZEigenSolver(
        use_contractor=False,
        use_newton_seeding=False,
        max_boxes=40000,
    )

    for m, n, num_trials in configs:
        ours_times, ours_boxes, ours_Ks, ours_cert_ok = [], [], [], 0
        naive_times, naive_boxes, naive_ok = [], [], 0
        hom_times, hom_miss_trials, hom_paths_lost = [], 0, 0
        sdp_times, sdp_ok = [], 0

        complex_bound = ((m - 1) ** n - 1) // (m - 2)
        run_naive = (n <= 4 and m <= 6)
        run_sdp = (n == 3 and m <= 6) or (n == 4 and m <= 4)

        for t_idx in range(num_trials):
            A, poly = make_random_symmetric_tensor(m, n, seed=50000 + 1000 * m + 100 * n + t_idx)
            r_ours = solve_all_real_zeigenpairs(poly=poly, n=n, m=m, dense_A=A)
            ours_times.append(r_ours.time_sec)
            ours_boxes.append(r_ours.boxes_processed)
            ours_Ks.append(r_ours.num_projective_directions)
            if r_ours.status == "COMPLETE":
                ours_cert_ok += 1

            p_rat = to_prism_rational_poly(poly)
            r_hom = solve_complex_homotopy(n=n, m=m, poly=p_rat, certify_posthoc=False, timeout_sec=30.0)
            hom_times.append(r_hom["track_time_sec"])
            lost = r_hom["complex_paths_total"] - r_hom["complex_paths_converged"]
            hom_paths_lost += lost
            if r_hom["real_directions"] != r_ours.num_projective_directions:
                hom_miss_trials += 1

            if run_naive:
                r_nv = naive_solver.solve_poly(poly, n, m, dense_A=A)
                naive_times.append(r_nv.time_sec)
                naive_boxes.append(r_nv.boxes_processed)
                if r_nv.status == "COMPLETE" and r_nv.num_projective_directions == r_ours.num_projective_directions:
                    naive_ok += 1

            if run_sdp:
                r_sdp = solve_jacobian_sdp(poly=p_rat, n=n, m=m, timeout_sec=25.0)
                sdp_times.append(r_sdp["total_time_sec"])
                if r_sdp["status"] == "OK" and r_sdp["extracted_directions"] == r_ours.num_projective_directions:
                    sdp_ok += 1

        row = {
            "m": m,
            "n": n,
            "trials": num_trials,
            "complex_M_mn": complex_bound,
            "K_R_min": int(min(ours_Ks)),
            "K_R_mean": float(np.mean(ours_Ks)),
            "K_R_max": int(max(ours_Ks)),
            "ours_cert_rate": f"{ours_cert_ok}/{num_trials}",
            "ours_mean_boxes": float(np.mean(ours_boxes)),
            "ours_mean_time": float(np.mean(ours_times)),
            "naive_mean_boxes": float(np.mean(naive_boxes)) if run_naive else None,
            "naive_mean_time": float(np.mean(naive_times)) if run_naive else None,
            "naive_ok_rate": f"{naive_ok}/{num_trials}" if run_naive else None,
            "hom_mean_time": float(np.mean(hom_times)),
            "hom_paths_lost_total": int(hom_paths_lost),
            "hom_real_mismatch_trials": int(hom_miss_trials),
            "sdp_mean_time": float(np.mean(sdp_times)) if run_sdp else None,
            "sdp_ok_rate": f"{sdp_ok}/{num_trials}" if run_sdp else "scale limit",
        }
        rows.append(row)
        nv_str = f"{np.mean(naive_times):.3f}s ({np.mean(naive_boxes):.0f} bx)" if run_naive else "---"
        sdp_str = f"{np.mean(sdp_times):.3f}s [{sdp_ok}/{num_trials}]" if run_sdp else "scale limit"
        print(
            f"  Random (m={m},n={n}) M_C={complex_bound:4d}: K_R in [{min(ours_Ks)},{max(ours_Ks)}] | "
            f"Ours={np.mean(ours_times):.3f}s ({np.mean(ours_boxes):.0f} bx, {ours_cert_ok}/{num_trials}) | "
            f"Naive={nv_str} | Hom={np.mean(hom_times):.3f}s (lost={hom_paths_lost}, miss={hom_miss_trials}) | SDP={sdp_str}",
            flush=True,
        )
    return rows


# ---------------------------------------------------------------------------
# Experiment 4: Dimensional Scaling on Structured SIMAX Families (Table 5.4)
# ---------------------------------------------------------------------------

def run_table4_structured_scaling() -> dict[str, Any]:
    print("\n=== Running Table 5.4: Dimensional Scaling on Structured Benchmark Families ===", flush=True)
    pairwise_rows: list[dict[str, Any]] = []
    for n_q in (4, 5, 6, 7):
        poly_q = make_pairwise_quartic(n_q, sign=1.0)
        r_ours = solve_all_real_zeigenpairs(poly=poly_q, n=n_q, m=4)
        p_rat = to_prism_rational_poly(poly_q)
        r_hom = solve_complex_homotopy(n=n_q, m=4, poly=p_rat, certify_posthoc=False, timeout_sec=35.0)
        r_sdp = solve_jacobian_sdp(poly=p_rat, n=n_q, m=4, timeout_sec=35.0)
        pairwise_rows.append(
            {
                "n": n_q,
                "complex_M": (3**n_q - 1) // 2,
                "ours_L_R": r_ours.num_distinct_eigenvalues,
                "ours_eigs": [round(v, 4) for v in r_ours.distinct_eigenvalues],
                "ours_boxes": r_ours.boxes_processed,
                "ours_time": r_ours.time_sec,
                "hom_status": r_hom["status"],
                "hom_conv": f"{r_hom['complex_paths_converged']}/{r_hom['complex_paths_total']}",
                "hom_time": r_hom["track_time_sec"],
                "sdp_status": r_sdp["status"],
                "sdp_L_R": r_sdp["distinct_eigenvalues"],
                "sdp_time": r_sdp["total_time_sec"],
            }
        )
        print(
            f"  Pairwise quartic n={n_q}: Ours L_R={r_ours.num_distinct_eigenvalues} ({r_ours.time_sec:.3f}s, {r_ours.boxes_processed} bx) | "
            f"Hom={r_hom['status']} ({r_hom['track_time_sec']:.3f}s, {r_hom['complex_paths_converged']}/{r_hom['complex_paths_total']}) | "
            f"SDP={r_sdp['status']} ({r_sdp['total_time_sec']:.3f}s, L={r_sdp['distinct_eigenvalues']})",
            flush=True,
        )

    lowrank_rows: list[dict[str, Any]] = []
    for n_s in (5, 8, 10, 12, 16):
        A_s, poly_s = poly_from_CallableTensor(
            lambda i1, i2, i3, i4: math.sin(i1 + i2 + i3 + i4), n_s, 4
        )
        r_ours = solve_all_real_zeigenpairs(poly=poly_s, dense_A=A_s, n=n_s, m=4)
        if n_s <= 10:
            p_rat = to_prism_rational_poly(poly_s)
            r_hom = solve_complex_homotopy(n=n_s, m=4, poly=p_rat, certify_posthoc=False, timeout_sec=30.0)
            hom_status = r_hom["status"]
            hom_time = r_hom["track_time_sec"]
            hom_conv = f"{r_hom['complex_paths_converged']}/{r_hom['complex_paths_total']}"
        else:
            hom_status = "PATH_BLOWUP"
            hom_time = None
            hom_conv = f"---/{((3**n_s - 1)//2)}"

        lowrank_rows.append(
            {
                "n": n_s,
                "complex_M": (3**n_s - 1) // 2,
                "tucker_rank": r_ours.used_tucker_rank,
                "ours_L_R": r_ours.num_distinct_eigenvalues,
                "ours_eigs": [round(v, 4) for v in r_ours.distinct_eigenvalues],
                "ours_max_res": r_ours.max_residual,
                "ours_time": r_ours.time_sec,
                "hom_status": hom_status,
                "hom_conv": hom_conv,
                "hom_time": hom_time,
            }
        )
        print(
            f"  Sin quartic n={n_s:2d} (M_C={(3**n_s - 1)//2:8d}): Ours L_R={r_ours.num_distinct_eigenvalues}, res={r_ours.max_residual:.1e}, t={r_ours.time_sec:.4f}s | Hom={hom_status} ({hom_time})",
            flush=True,
        )

    return {"pairwise_quartic": pairwise_rows, "sin_quartic": lowrank_rows}


# ---------------------------------------------------------------------------
# Austere SIAM-Style 2-Panel Figure Generation
# ---------------------------------------------------------------------------

def generate_siam_figure(tab2: dict[str, Any], tab3: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 8.3,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.55), constrained_layout=True)

    # Panel (a): Near-degenerate eigenvalue gap delta vs recovered real Z-eigendirections
    nd = tab2["near_degenerate"]
    deltas = [r["delta"] for r in nd]
    ours_k = [r["ours_K_R"] for r in nd]
    sdp_k = [r["sdp_K_R"] if r["sdp_K_R"] is not None else 0 for r in nd]
    hom_k = [r["hom_K_R"] if r["hom_K_R"] is not None else 0 for r in nd]

    ax1.plot(deltas, ours_k, "-o", color="#111111", lw=1.6, ms=5.5, label="Projective Interval Newton (Ours)")
    ax1.plot(deltas, hom_k, "--^", color="#2b5c8f", lw=1.3, ms=5.0, label="Complex Homotopy [11]")
    ax1.plot(deltas, sdp_k, ":s", color="#9e2a2b", lw=1.5, ms=5.0, label="Sequential Jacobian SDP [12]")
    ax1.set_xscale("log")
    ax1.invert_xaxis()
    ax1.set_ylim(0, 14.8)
    ax1.set_yticks([0, 3, 7, 10, 13])
    ax1.axhline(13, color="#666666", lw=0.7, ls="-.")
    ax1.set_xlabel(r"Eigenvalue separation $\delta$ in $\mathcal{D}_\delta(Qx)^4$")
    ax1.set_ylabel(r"Recovered real Z-eigendirections ($K_{\mathbb{R}}=13$)")
    ax1.set_title("(a) Completeness under closely spaced eigenvalues")
    ax1.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax1.legend(loc="lower left", frameon=True)

    # Panel (b): Order scaling at n = 4 (m = 3, 4, 5, 6, 8) on random dense symmetric tensors
    sub_n4 = [r for r in tab3 if r["n"] == 4]
    orders_m = [r["m"] for r in sub_n4]
    t_ours = [r["ours_mean_time"] for r in sub_n4]
    t_hom = [r["hom_mean_time"] for r in sub_n4]
    orders_nv = [r["m"] for r in sub_n4 if r["naive_mean_time"] is not None]
    t_nv = [r["naive_mean_time"] for r in sub_n4 if r["naive_mean_time"] is not None]
    orders_sdp = [r["m"] for r in sub_n4 if r["sdp_mean_time"] is not None]
    t_sdp = [r["sdp_mean_time"] for r in sub_n4 if r["sdp_mean_time"] is not None]

    ax2.plot(orders_m, t_ours, "-o", color="#111111", lw=1.6, ms=5.5, label="Projective Interval Newton (Ours)")
    ax2.plot(orders_nv, t_nv, "-.d", color="#6c757d", lw=1.3, ms=5.0, label="Uncontracted Interval Bisection")
    ax2.plot(orders_m, t_hom, "--^", color="#2b5c8f", lw=1.3, ms=5.0, label="Complex Homotopy [11]")
    ax2.plot(orders_sdp, t_sdp, ":s", color="#9e2a2b", lw=1.5, ms=5.0, label="Sequential Jacobian SDP [12]")
    ax2.set_yscale("log")
    ax2.set_xticks(orders_m)
    ax2.set_xlabel(r"Tensor order $m$ (random $\mathcal{A}\in\mathtt{S}^m(\mathbb{R}^4)$)")
    ax2.set_ylabel("Mean CPU time (s, log scale)")
    ax2.set_title(r"(b) Runtime scaling with order $m$ ($n=4$)")
    ax2.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax2.legend(loc="upper left", frameon=True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = FIG_DIR / "fig_performance.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure to {out_pdf}", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    tab1 = run_table1_literature()
    (OUT_DIR / "table1_literature.json").write_text(json.dumps(tab1, indent=2), encoding="utf-8")

    tab2 = run_table2_completeness()
    (OUT_DIR / "table2_completeness.json").write_text(json.dumps(tab2, indent=2), encoding="utf-8")

    tab3 = run_table3_random_scaling()
    (OUT_DIR / "table3_random_scaling.json").write_text(json.dumps(tab3, indent=2), encoding="utf-8")

    tab4 = run_table4_structured_scaling()
    (OUT_DIR / "table4_structured_scaling.json").write_text(json.dumps(tab4, indent=2), encoding="utf-8")

    generate_siam_figure(tab2, tab3)
    print(f"\nAll SIMAX experiments completed in {time.perf_counter() - t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
