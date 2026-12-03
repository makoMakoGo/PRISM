"""External baseline solvers for complete real Z-eigenpair computation:

1. Complex Tensor Homotopy Continuation + Post-Hoc Krawczyk Certification
   (Cartwright & Sturmfels 2013; Chen, Han, & Zhou 2016; Breiding, Rose, & Timme 2023).
   Tracks all N_{m,n} = ((m-1)^n - 1) / (m - 2) isolated complex projective
   eigenpair classes from an optimal closed-form diagonal start tensor via
   batched adaptive predictor-corrector continuation, extracts real projective
   directions, and certifies discovered real roots a posteriori with exact
   rational Krawczyk intervals.

2. Sequential Jacobian Semidefinite Moment Relaxation
   (Cui, Dai, & Nie 2014, Algorithm 3.6 + Henrion-Lasserre GNS extraction).
   Solves Lasserre's moment hierarchy over the spherical Jacobian variety
   sequentially from lambda_max down to lambda_min with gap verification
   problems chi_k and moment-matrix eigenvector extraction.
"""

from __future__ import annotations

import itertools
import math
import time
from fractions import Fraction
from typing import Any

import numpy as np

from .atlas import ChartSystem, Poly, projector_enclosure, projectors_separated
from .intervals import Interval, krawczyk_step, shrink_inner_box


# ---------------------------------------------------------------------------
# Polynomial & symmetric tensor evaluation helpers
# ---------------------------------------------------------------------------

def poly_degree(poly: Poly) -> int:
    if not poly:
        return 0
    return sum(poly[0][1])


def poly_to_SymmetricTensor(poly: Poly, n: int, m: int) -> np.ndarray:
    """Convert a homogeneous Poly of degree m in n variables into dense Sym^m(R^n)."""
    A = np.zeros((n,) * m, dtype=np.float64)
    fact_m = math.factorial(m)
    for coeff, alpha in poly:
        multinom = fact_m
        for a_i in alpha:
            multinom //= math.factorial(a_i)
        entry_val = float(coeff) / multinom
        base_idx: list[int] = []
        for var_i, count_i in enumerate(alpha):
            base_idx.extend([var_i] * count_i)
        for perm in set(itertools.permutations(base_idx)):
            A[perm] = entry_val
    return A


class CompiledHomogeneousPoly:
    """Vectorized evaluator for P(x), A x^{m-1} = grad P(x)/m, and (m-1) A x^{m-2} = H_P(x)/m."""

    def __init__(self, poly: Poly, n: int, m: int):
        self.n = n
        self.m = m
        num_terms = len(poly)
        self.coeffs = np.array([float(c) for c, _ in poly], dtype=np.float64)
        self.exps = np.array([list(al) for _, al in poly], dtype=np.int32)  # (T, n)

        # Precompile first-derivative terms for (A x^{m-1})_i = (1/m) dP/dx_i
        self.g_terms: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(n):
            mask = self.exps[:, i] > 0
            c_i = self.coeffs[mask] * (self.exps[mask, i] / float(m))
            e_i = self.exps[mask].copy()
            e_i[:, i] -= 1
            self.g_terms.append((c_i, e_i))

        # Precompile second-derivative terms for ((m-1) A x^{m-2})_{i,j} = (1/m) d^2 P / (dx_i dx_j)
        self.h_terms: list[list[tuple[np.ndarray, np.ndarray]]] = [[None] * n for _ in range(n)]  # type: ignore
        for i in range(n):
            c_i, e_i = self.g_terms[i]
            for j in range(i, n):
                if len(c_i) == 0:
                    pair = (np.empty(0, dtype=np.float64), np.empty((0, n), dtype=np.int32))
                else:
                    mask = e_i[:, j] > 0
                    c_ij = c_i[mask] * e_i[mask, j]
                    e_ij = e_i[mask].copy()
                    e_ij[:, j] -= 1
                    pair = (c_ij, e_ij)
                self.h_terms[i][j] = pair
                self.h_terms[j][i] = pair

    @staticmethod
    def _eval_monomial_sum(X: np.ndarray, coeffs: np.ndarray, exps: np.ndarray) -> np.ndarray:
        # X: (B, n) complex or float; coeffs: (T,); exps: (T, n)
        if len(coeffs) == 0:
            return np.zeros(X.shape[0], dtype=X.dtype)
        # X[:, None, :] ** exps[None, :, :] -> (B, T, n)
        monoms = np.prod(np.power(X[:, None, :], exps[None, :, :]), axis=2)
        return monoms @ coeffs

    def eval_Ax_m1_and_jac(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (A X^{m-1}, (m-1) A X^{m-2}) for batch X of shape (B, n)."""
        B = X.shape[0]
        out_g = np.empty((B, self.n), dtype=X.dtype)
        out_H = np.empty((B, self.n, self.n), dtype=X.dtype)
        for i in range(self.n):
            c_i, e_i = self.g_terms[i]
            out_g[:, i] = self._eval_monomial_sum(X, c_i, e_i)
            for j in range(i, self.n):
                c_ij, e_ij = self.h_terms[i][j]
                vals = self._eval_monomial_sum(X, c_ij, e_ij)
                out_H[:, i, j] = vals
                if j != i:
                    out_H[:, j, i] = vals
        return out_g, out_H


class DenseCubicEvaluator:
    """Fast BLAS/einsum evaluator for dense order-3 symmetric tensors A in Sym^3(R^n)."""

    def __init__(self, A: np.ndarray):
        self.A = A.astype(np.float64, copy=False)
        self.n = A.shape[0]
        self.m = 3

    def eval_Ax_m1_and_jac(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # X: (B, n) complex or float
        # (A X)_{b, i, j} = sum_k A_{i, j, k} X_{b, k}
        AX = np.einsum("ijk,bk->bij", self.A, X, optimize=True)
        # (A X^2)_{b, i} = sum_j (AX)_{b, i, j} X_{b, j}
        AX2 = np.einsum("bij,bj->bi", AX, X, optimize=True)
        return AX2, 2.0 * AX


# ---------------------------------------------------------------------------
# Baseline 1: Optimal Complex Tensor Homotopy + Post-Hoc Krawczyk Certification
# ---------------------------------------------------------------------------

def generate_diagonal_start_solutions(
    m: int,
    n: int,
    gamma_alpha: np.ndarray,
    c_vec: np.ndarray,
) -> np.ndarray:
    """Construct all N_{m,n} = ((m-1)^n - 1)/(m - 2) exact roots (lambda, x) of:
        gamma_alpha_i * x_i^{m-1} - lambda * x_i = 0 (i=0..n-1),  c^T x = 1.
    """
    q = m - 2
    expected = ((m - 1) ** n - 1) // q
    u_start = np.zeros((expected, n + 1), dtype=np.complex128)
    idx = 0

    if q == 1:
        # m = 3: 2^n - 1 nonempty subsets, 1 solution per subset
        inv_ga = 1.0 / gamma_alpha
        c_over_ga = c_vec * inv_ga
        for mask in range(1, 1 << n):
            denom = 0.0 + 0.0j
            for i in range(n):
                if (mask >> i) & 1:
                    denom += c_over_ga[i]
            lam0 = 1.0 / denom
            u_start[idx, 0] = lam0
            for i in range(n):
                if (mask >> i) & 1:
                    u_start[idx, 1 + i] = lam0 * inv_ga[i]
            idx += 1
    else:
        base_roots = np.power(gamma_alpha, -1.0 / q)
        roots_of_unity = np.exp(2j * np.pi * np.arange(q) / q)
        for s_size in range(1, n + 1):
            for subset in itertools.combinations(range(n), s_size):
                i0 = subset[0]
                rest = subset[1:]
                for rot_choices in itertools.product(range(q), repeat=s_size - 1):
                    zeta = np.zeros(n, dtype=np.complex128)
                    zeta[i0] = base_roots[i0]
                    for r_pos, i_var in enumerate(rest):
                        zeta[i_var] = base_roots[i_var] * roots_of_unity[rot_choices[r_pos]]
                    tau = 1.0 / np.dot(c_vec, zeta)
                    u_start[idx, 0] = tau ** q
                    u_start[idx, 1:] = tau * zeta
                    idx += 1

    assert idx == expected
    return u_start


def _track_homotopy_batch(
    u_init: np.ndarray,
    m: int,
    n: int,
    gamma_alpha: np.ndarray,
    c_vec: np.ndarray,
    target_eval: CompiledHomogeneousPoly | DenseCubicEvaluator,
    init_dt: float = 0.05,
    min_dt: float = 1e-6,
    corr_tol: float = 1e-9,
    max_steps_per_batch: int = 800,
    deadline: float | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Adaptive RK2 predictor + batched Newton corrector on t in [0, 1].

    Returns (u_final, converged_mask, timed_out).
    """
    B = u_init.shape[0]
    u = u_init.copy()
    t_arr = np.zeros(B, dtype=np.float64)
    dt_arr = np.full(B, init_dt, dtype=np.float64)
    active = np.ones(B, dtype=bool)
    converged = np.zeros(B, dtype=bool)

    def eval_H_J_Ht(u_sub: np.ndarray, t_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bsz = u_sub.shape[0]
        lam = u_sub[:, 0]
        X = u_sub[:, 1:]
        AX_m1, dAX = target_eval.eval_Ax_m1_and_jac(X)

        if m == 3:
            X_m2 = X
            X_m1 = X * X
        else:
            X_m2 = np.power(X, m - 2)
            X_m1 = X_m2 * X

        gD = X_m1 * gamma_alpha[None, :]
        dgD = (m - 1) * X_m2 * gamma_alpha[None, :]

        one_m_t = (1.0 - t_sub)[:, None]
        t_col = t_sub[:, None]

        H = np.empty((bsz, n + 1), dtype=np.complex128)
        H[:, :n] = one_m_t * gD + t_col * AX_m1 - lam[:, None] * X
        H[:, n] = X @ c_vec - 1.0

        Ht = np.zeros((bsz, n + 1), dtype=np.complex128)
        Ht[:, :n] = AX_m1 - gD

        J = np.zeros((bsz, n + 1, n + 1), dtype=np.complex128)
        J[:, :n, 0] = -X
        J[:, :n, 1:] = t_sub[:, None, None] * dAX
        diag_idx = np.arange(n)
        J[:, diag_idx, 1 + diag_idx] += one_m_t * dgD - lam[:, None]
        J[:, n, 1:] = c_vec[None, :]
        return H, J, Ht

    step_iter = 0
    while np.any(active) and step_iter < max_steps_per_batch:
        if deadline is not None and time.perf_counter() > deadline:
            return u, converged, True
        step_iter += 1
        act_idx = np.flatnonzero(active)
        u_a = u[act_idx]
        t_a = t_arr[act_idx]
        dt_a = np.minimum(dt_arr[act_idx], 1.0 - t_a)

        # RK2 (midpoint) predictor
        _, J0, Ht0 = eval_H_J_Ht(u_a, t_a)
        try:
            k1 = -np.linalg.solve(J0, Ht0[..., None])[..., 0]
        except np.linalg.LinAlgError:
            k1 = np.zeros_like(u_a)
            for loc_i in range(len(act_idx)):
                try:
                    k1[loc_i] = -np.linalg.solve(J0[loc_i], Ht0[loc_i])
                except np.linalg.LinAlgError:
                    dt_a[loc_i] *= 0.5

        u_mid = u_a + 0.5 * dt_a[:, None] * k1
        t_mid = t_a + 0.5 * dt_a
        _, Jm, Htm = eval_H_J_Ht(u_mid, t_mid)
        try:
            k2 = -np.linalg.solve(Jm, Htm[..., None])[..., 0]
        except np.linalg.LinAlgError:
            k2 = k1

        u_pred = u_a + dt_a[:, None] * k2
        t_next = np.where(t_a + dt_a >= 1.0 - 1e-13, 1.0, t_a + dt_a)

        # 3 batched Newton corrector iterations
        u_corr = u_pred
        ok_step = np.zeros(len(act_idx), dtype=bool)
        for _ in range(4):
            Hc, Jc, _ = eval_H_J_Ht(u_corr, t_next)
            res = np.max(np.abs(Hc), axis=1)
            newly_ok = res <= corr_tol
            ok_step |= newly_ok
            if np.all(ok_step):
                break
            need = ~ok_step
            try:
                du = np.linalg.solve(Jc[need], Hc[need][..., None])[..., 0]
                u_corr[need] -= du
            except np.linalg.LinAlgError:
                need_idx = np.flatnonzero(need)
                for ni in need_idx:
                    try:
                        u_corr[ni] -= np.linalg.solve(Jc[ni], Hc[ni])
                    except np.linalg.LinAlgError:
                        pass
        Hc_end, _, _ = eval_H_J_Ht(u_corr, t_next)
        ok_step |= np.max(np.abs(Hc_end), axis=1) <= corr_tol

        # Guard against projective blow-up along affine hyperplane chart
        ok_step &= np.max(np.abs(u_corr[:, 1:]), axis=1) < 1e7

        # Accept successful steps
        acc_mask = ok_step
        if np.any(acc_mask):
            g_acc = act_idx[acc_mask]
            u[g_acc] = u_corr[acc_mask]
            t_arr[g_acc] = t_next[acc_mask]
            dt_arr[g_acc] = np.minimum(0.125, dt_arr[g_acc] * 1.35)
            done = t_arr[g_acc] >= 1.0 - 1e-13
            if np.any(done):
                g_done = g_acc[done]
                active[g_done] = False
                converged[g_done] = True

        # Shrink dt on rejected steps
        rej_mask = ~ok_step
        if np.any(rej_mask):
            g_rej = act_idx[rej_mask]
            dt_arr[g_rej] *= 0.5
            dead = dt_arr[g_rej] < min_dt
            if np.any(dead):
                active[g_rej[dead]] = False

    # Endgame Newton polish at t = 1 for all converged paths
    conv_idx = np.flatnonzero(converged)
    if len(conv_idx) > 0:
        u_c = u[conv_idx]
        ones_c = np.ones(len(conv_idx), dtype=np.float64)
        for _ in range(4):
            Hc, Jc, _ = eval_H_J_Ht(u_c, ones_c)
            if np.max(np.abs(Hc)) <= 1e-13:
                break
            try:
                u_c -= np.linalg.solve(Jc, Hc[..., None])[..., 0]
            except np.linalg.LinAlgError:
                for ci in range(len(conv_idx)):
                    try:
                        u_c[ci] -= np.linalg.solve(Jc[ci], Hc[ci])
                    except np.linalg.LinAlgError:
                        converged[conv_idx[ci]] = False
        Hc_fin, _, _ = eval_H_J_Ht(u_c, ones_c)
        valid_end = np.max(np.abs(Hc_fin), axis=1) <= 1e-9
        u[conv_idx] = u_c
        converged[conv_idx[~valid_end]] = False

    return u, converged, False


def solve_complex_homotopy(
    n: int,
    m: int,
    poly: Poly | None = None,
    dense_cubic_A: np.ndarray | None = None,
    certify_posthoc: bool = True,
    seed: int = 20261203,
    batch_size: int = 2048,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Solve for all real projective Z-eigendirections via optimal complex homotopy continuation.

    Tracks N_{m,n} = ((m-1)^n - 1)/(m - 2) complex paths; if certify_posthoc=True and
    `poly` is supplied, certifies discovered real endpoints using exact rational Krawczyk boxes.
    """
    if dense_cubic_A is not None:
        assert m == 3 and dense_cubic_A.shape == (n, n, n)
        evaluator: CompiledHomogeneousPoly | DenseCubicEvaluator = DenseCubicEvaluator(dense_cubic_A)
    elif poly is not None:
        evaluator = CompiledHomogeneousPoly(poly, n, m)
    else:
        raise ValueError("Either `poly` or `dense_cubic_A` must be provided.")

    N_paths = ((m - 1) ** n - 1) // (m - 2)
    t0 = time.perf_counter()
    deadline = t0 + timeout_sec

    rng = np.random.default_rng(seed)
    angles_ga = rng.uniform(0.1, 2.0 * np.pi - 0.1, size=n)
    radii_ga = rng.uniform(0.85, 1.25, size=n)
    gamma_alpha = radii_ga * np.exp(1j * angles_ga)
    angles_c = rng.uniform(0.1, 2.0 * np.pi - 0.1, size=n)
    radii_c = rng.uniform(0.75, 1.30, size=n)
    c_vec = radii_c * np.exp(1j * angles_c)

    u_start = generate_diagonal_start_solutions(m, n, gamma_alpha, c_vec)
    u_end = np.empty_like(u_start)
    conv_all = np.zeros(N_paths, dtype=bool)
    timed_out = False

    for b_start in range(0, N_paths, batch_size):
        b_stop = min(N_paths, b_start + batch_size)
        u_b, conv_b, to_b = _track_homotopy_batch(
            u_start[b_start:b_stop],
            m=m,
            n=n,
            gamma_alpha=gamma_alpha,
            c_vec=c_vec,
            target_eval=evaluator,
            deadline=deadline,
        )
        u_end[b_start:b_stop] = u_b
        conv_all[b_start:b_stop] = conv_b
        if to_b:
            timed_out = True
            break

    if timed_out:
        return {
            "status": "TIMEOUT",
            "n": n,
            "m": m,
            "complex_paths_total": N_paths,
            "complex_paths_converged": int(np.sum(conv_all)),
            "real_directions": None,
            "posthoc_certified_directions": None,
            "track_time_sec": time.perf_counter() - t0,
            "posthoc_cert_time_sec": 0.0,
            "total_time_sec": time.perf_counter() - t0,
            "completeness_guarantee": "COMPLEX_GENERIC_ONLY",
        }

    # Retry any unconverged paths with finer initial step size (Chen-Han-Zhou Strategy 2)
    failed_idx = np.flatnonzero(~conv_all)
    if len(failed_idx) > 0:
        u_ret, conv_ret, to_ret = _track_homotopy_batch(
            u_start[failed_idx],
            m=m,
            n=n,
            gamma_alpha=gamma_alpha,
            c_vec=c_vec,
            target_eval=evaluator,
            init_dt=0.01,
            min_dt=1e-8,
            max_steps_per_batch=2000,
            deadline=deadline,
        )
        u_end[failed_idx] = u_ret
        conv_all[failed_idx] = conv_ret
        if to_ret:
            return {
                "status": "TIMEOUT",
                "n": n,
                "m": m,
                "complex_paths_total": N_paths,
                "complex_paths_converged": int(np.sum(conv_all)),
                "real_directions": None,
                "posthoc_certified_directions": None,
                "track_time_sec": time.perf_counter() - t0,
                "posthoc_cert_time_sec": 0.0,
                "total_time_sec": time.perf_counter() - t0,
                "completeness_guarantee": "COMPLEX_GENERIC_ONLY",
            }

    # Extract real projective directions via max-entry normalization y = x / x_{j*}
    X_conv = u_end[conv_all, 1:]
    real_unit_reps: list[np.ndarray] = []
    real_chart_pts: list[tuple[int, np.ndarray]] = []
    real_eigenvalues: list[float] = []
    max_real_res = 0.0

    for row_x in X_conv:
        j_star = int(np.argmax(np.abs(row_x)))
        if abs(row_x[j_star]) < 1e-12:
            continue
        v_proj = row_x / row_x[j_star]
        if np.max(np.abs(v_proj.imag)) > 1e-5:
            continue

        # Polish in R^n on the unit sphere / chart j_star via real Newton
        v_real = v_proj.real.copy()
        v_real[j_star] = 1.0
        free_idx = [i for i in range(n) if i != j_star]
        for _ in range(8):
            g_r, H_r = evaluator.eval_Ax_m1_and_jac(v_real[None, :])
            g0 = g_r[0]
            H0 = H_r[0]
            F_chart = g0[free_idx] - v_real[free_idx] * g0[j_star]
            if np.linalg.norm(F_chart, np.inf) <= 1e-15:
                break
            J_chart = (
                H0[np.ix_(free_idx, free_idx)]
                - np.eye(n - 1) * g0[j_star]
                - np.outer(v_real[free_idx], H0[j_star, free_idx])
            )
            try:
                step = np.linalg.solve(J_chart, F_chart)
            except np.linalg.LinAlgError:
                break
            v_real[free_idx] -= step
            if np.linalg.norm(step, np.inf) <= 1e-15:
                break

        x_unit = v_real / np.linalg.norm(v_real)
        g_u, _ = evaluator.eval_Ax_m1_and_jac(x_unit[None, :])
        Ax_m1 = g_u[0]
        lam_r = float(np.dot(x_unit, Ax_m1))
        res_r = float(np.linalg.norm(Ax_m1 - lam_r * x_unit))
        if res_r > 1e-8:
            continue

        # Deduplicate projective directions [x_unit] in RP^{n-1}
        is_dup = any(abs(float(np.dot(x_unit, prev_u))) > 1.0 - 1e-9 for prev_u in real_unit_reps)
        if not is_dup:
            # Re-center on chart of true largest magnitude coordinate in [-1, 1]^{n-1}
            j_best = int(np.argmax(np.abs(x_unit)))
            v_best = x_unit / x_unit[j_best]
            real_unit_reps.append(x_unit)
            real_chart_pts.append((j_best, v_best[[i for i in range(n) if i != j_best]]))
            real_eigenvalues.append(lam_r)
            max_real_res = max(max_real_res, res_r)

    track_sec = time.perf_counter() - t0

    # Optional post-hoc exact rational Krawczyk certification of the discovered real roots
    t_cert0 = time.perf_counter()
    certified_count: int | None = None
    if certify_posthoc and poly is not None:
        charts = {j: ChartSystem(poly, n, j) for j, _ in real_chart_pts}
        cert_projectors: list[list[list[Interval]]] = []
        all_ok = True
        for j_best, z_flt in real_chart_pts:
            sys_j = charts[j_best]
            certified_this = False
            for rad_exp in (24, 18, 14, 10):
                rad = Fraction(1, 2 ** rad_exp)
                cand_bx = [
                    (
                        Fraction(round(float(z_c) * (2 ** 32)), 2 ** 32) - rad,
                        Fraction(round(float(z_c) * (2 ** 32)), 2 ** 32) + rad,
                    )
                    for z_c in z_flt
                ]
                ok, _, _ = krawczyk_step(sys_j.eval_F_and_J, cand_bx)
                if ok:
                    tight_bx = shrink_inner_box(sys_j.eval_F_and_J, cand_bx, steps=3)
                    cert_projectors.append(projector_enclosure(n, j_best, tight_bx))
                    certified_this = True
                    break
            if not certified_this:
                all_ok = False
                break

        if all_ok:
            for a_i in range(len(cert_projectors)):
                for b_i in range(a_i + 1, len(cert_projectors)):
                    if not projectors_separated(cert_projectors[a_i], cert_projectors[b_i]):
                        all_ok = False
                        break
        if all_ok:
            certified_count = len(cert_projectors)

    cert_sec = time.perf_counter() - t_cert0
    return {
        "status": "OK",
        "n": n,
        "m": m,
        "complex_paths_total": N_paths,
        "complex_paths_converged": int(np.sum(conv_all)),
        "real_directions": len(real_unit_reps),
        "posthoc_certified_directions": certified_count,
        "eigenvalues": sorted(real_eigenvalues, reverse=True),
        "max_residual": max_real_res,
        "track_time_sec": track_sec,
        "posthoc_cert_time_sec": cert_sec,
        "total_time_sec": track_sec + cert_sec,
        "completeness_guarantee": "POSTHOC_LOCAL_ONLY",
    }


# ---------------------------------------------------------------------------
# Baseline 2: Cui-Dai-Nie (2014) Sequential Jacobian Semidefinite Relaxation
# ---------------------------------------------------------------------------

def _generate_multi_indices_upto(n: int, max_deg: int) -> list[tuple[int, ...]]:
    """All multi-indices in Z_{>=0}^n with |alpha| <= max_deg, graded lexicographically."""
    out: list[tuple[int, ...]] = []
    for d in range(max_deg + 1):
        for comb in itertools.combinations_with_replacement(range(n), d):
            al = [0] * n
            for v in comb:
                al[v] += 1
            out.append(tuple(al))
    return out


def _poly_float_partial(poly_f: list[tuple[float, tuple[int, ...]]], var_idx: int) -> list[tuple[float, tuple[int, ...]]]:
    out: list[tuple[float, tuple[int, ...]]] = []
    for c, al in poly_f:
        e = al[var_idx]
        if e > 0:
            nal = list(al)
            nal[var_idx] = e - 1
            out.append((c * e, tuple(nal)))
    return out


def _poly_float_mul_var(poly_f: list[tuple[float, tuple[int, ...]]], var_idx: int) -> list[tuple[float, tuple[int, ...]]]:
    out: list[tuple[float, tuple[int, ...]]] = []
    for c, al in poly_f:
        nal = list(al)
        nal[var_idx] += 1
        out.append((c, tuple(nal)))
    return out


def _poly_float_add(
    p1: list[tuple[float, tuple[int, ...]]],
    p2: list[tuple[float, tuple[int, ...]]],
    scale2: float = 1.0,
) -> list[tuple[float, tuple[int, ...]]]:
    acc: dict[tuple[int, ...], float] = {}
    for c, al in p1:
        acc[al] = acc.get(al, 0.0) + c
    for c, al in p2:
        acc[al] = acc.get(al, 0.0) + scale2 * c
    return [(v, al) for al, v in acc.items() if abs(v) > 1e-15]


def _extract_eigenvectors_from_moments(
    y_val: np.ndarray,
    monom_to_idx: dict[tuple[int, ...], int],
    basis_N: list[tuple[int, ...]],
    basis_Nm1: list[tuple[int, ...]],
    n: int,
    evaluator: CompiledHomogeneousPoly,
    target_lam: float,
    svd_tol: float = 1e-4,
) -> list[np.ndarray]:
    """Henrion-Lasserre GNS multiplication-matrix extraction from M_N(y*)."""
    s_nm1 = len(basis_Nm1)
    s_n = len(basis_N)

    M_N = np.empty((s_n, s_n), dtype=np.float64)
    for r_i, a_r in enumerate(basis_N):
        for c_i in range(r_i, s_n):
            a_c = basis_N[c_i]
            val = y_val[monom_to_idx[tuple(a_r[k] + a_c[k] for k in range(n))]]
            M_N[r_i, c_i] = val
            M_N[c_i, r_i] = val

    M_sub = 0.5 * (M_N[:s_nm1, :s_nm1] + M_N[:s_nm1, :s_nm1].T)
    U, svals, _ = np.linalg.svd(M_sub)
    if len(svals) == 0 or svals[0] <= 1e-10:
        return []
    rk = int(np.sum(svals > max(svd_tol * svals[0], 1e-6)))
    rk = max(1, min(rk, 40))
    V_pinv = U[:, :rk] * (1.0 / np.sqrt(svals[:rk]))[None, :]

    mult_ops: list[np.ndarray] = []
    for k_var in range(n):
        M_xk = np.empty((s_nm1, s_nm1), dtype=np.float64)
        for r_i, a_r in enumerate(basis_Nm1):
            for c_i, a_c in enumerate(basis_Nm1):
                shifted = [a_r[j] + a_c[j] for j in range(n)]
                shifted[k_var] += 1
                M_xk[r_i, c_i] = y_val[monom_to_idx[tuple(shifted)]]
        N_k = V_pinv.T @ M_xk @ V_pinv
        mult_ops.append(0.5 * (N_k + N_k.T))

    candidates: list[np.ndarray] = []
    # Sample a few deterministic random combinations of multiplication operators
    # so degenerate eigenspaces (multiple real directions at the same lambda) separate cleanly
    rng_gns = np.random.default_rng(13579)
    for _ in range(3):
        weights = rng_gns.standard_normal(n)
        weights /= np.linalg.norm(weights)
        comb = sum(w * Nk for w, Nk in zip(weights, mult_ops))
        _, Q_eig = np.linalg.eigh(comb)

        for col in range(rk):
            q_vec = Q_eig[:, col]
            x_raw = np.array([float(q_vec.T @ mult_ops[k_var] @ q_vec) for k_var in range(n)], dtype=np.float64)
            nrm = float(np.linalg.norm(x_raw))
            if nrm < 0.15:
                continue
            x_u = x_raw / nrm
            j_best = int(np.argmax(np.abs(x_u)))
            v_r = x_u / x_u[j_best]
            free_idx = [i for i in range(n) if i != j_best]
            for _ in range(7):
                g_r, H_r = evaluator.eval_Ax_m1_and_jac(v_r[None, :])
                g0, H0 = g_r[0], H_r[0]
                F_c = g0[free_idx] - v_r[free_idx] * g0[j_best]
                if np.linalg.norm(F_c, np.inf) <= 1e-14:
                    break
                J_c = (
                    H0[np.ix_(free_idx, free_idx)]
                    - np.eye(n - 1) * g0[j_best]
                    - np.outer(v_r[free_idx], H0[j_best, free_idx])
                )
                try:
                    v_r[free_idx] -= np.linalg.solve(J_c, F_c)
                except np.linalg.LinAlgError:
                    break
            x_pol = v_r / np.linalg.norm(v_r)
            g_p, _ = evaluator.eval_Ax_m1_and_jac(x_pol[None, :])
            lam_p = float(np.dot(x_pol, g_p[0]))
            res_p = float(np.linalg.norm(g_p[0] - lam_p * x_pol))
            if res_p <= 1e-6:
                for sign_try in (1.0, -1.0):
                    lam_try = (sign_try ** evaluator.m) * lam_p
                    if abs(lam_try - target_lam) <= 2e-3:
                        if not any(abs(float(np.dot(x_pol, prev))) > 1.0 - 1e-6 for prev in candidates):
                            candidates.append(x_pol)
                        break
    return candidates


def solve_jacobian_sdp(
    poly: Poly,
    n: int,
    m: int | None = None,
    min_relax_order: int | None = None,
    max_relax_order: int | None = None,
    delta0: float = 0.05,
    eig_tol: float = 1e-4,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Solve for all real Z-eigenvalues and directions via Cui-Dai-Nie (2014) Algorithm 3.6.

    Uses the strictly feasible dual SOS formulation (Eq. 3.3 & 3.8 of Cui-Dai-Nie 2014)
    with syzygy-reduced Jacobian ideal basis, adaptive hierarchy escalation N = N_min..N_max
    when flatness/exactness is not yet attained, and GNS moment-matrix extraction.
    """
    import warnings
    import cvxpy as cp
    import scipy.sparse as sp_sparse

    if m is None:
        m = poly_degree(poly)
    if min_relax_order is None:
        min_relax_order = 3
    if max_relax_order is None:
        if n == 2 or (n <= 3 and m <= 4):
            max_relax_order = 5
        elif n <= 4:
            max_relax_order = 4
        else:
            max_relax_order = 3

    t0 = time.perf_counter()
    deadline = t0 + timeout_sec

    # Pre-check minimum relaxation scale
    n_mom_min = math.comb(n + 2 * min_relax_order, 2 * min_relax_order)
    s_N_min = math.comb(n + min_relax_order, min_relax_order)
    if n_mom_min > 4000 or s_N_min > 200:
        return {
            "status": "MEMORY_OR_SCALE_LIMIT",
            "n": n,
            "m": m,
            "max_order_used": min_relax_order,
            "max_moment_dim": s_N_min,
            "max_num_moments": n_mom_min,
            "distinct_eigenvalues": None,
            "extracted_directions": None,
            "sdp_solves": 0,
            "total_time_sec": time.perf_counter() - t0,
            "completeness_guarantee": "ASYMPTOTIC_HIERARCHY_FLOAT_SDP",
        }

    poly_f = [(float(c), al) for c, al in poly]
    evaluator = CompiledHomogeneousPoly(poly, n, m)

    # Jacobian minor-sum polynomials h_1 .. h_{2n-3} + unit sphere h_{2n-2}
    partials = [_poly_float_partial(poly_f, i) for i in range(n)]
    h_polys: list[tuple[int, list[tuple[float, tuple[int, ...]]]]] = []
    for t_sum in range(1, 2 * n - 2):
        acc_t: list[tuple[float, tuple[int, ...]]] = []
        for i in range(n):
            j = t_sum - i
            if i < j < n:
                term_ij = _poly_float_add(
                    _poly_float_mul_var(partials[i], j),
                    _poly_float_mul_var(partials[j], i),
                    scale2=-1.0,
                )
                acc_t = _poly_float_add(acc_t, term_ij, 1.0)
        if acc_t:
            h_polys.append((m, acc_t))

    sph_terms: list[tuple[float, tuple[int, ...]]] = [(-1.0, tuple([0] * n))]
    for i in range(n):
        al_2 = [0] * n
        al_2[i] = 2
        sph_terms.append((1.0, tuple(al_2)))
    h_polys.append((2, sph_terms))

    level_cache: dict[int, dict[str, Any]] = {}

    def get_level_data(N: int) -> dict[str, Any] | None:
        if N in level_cache:
            return level_cache[N]
        deg_max = 2 * N
        n_mom = math.comb(n + deg_max, deg_max)
        s_N = math.comb(n + N, N)
        if n_mom > 4000 or s_N > 200:
            return None
        basis_2N = _generate_multi_indices_upto(n, deg_max)
        m2i = {al: idx for idx, al in enumerate(basis_2N)}
        basis_N = [al for al in basis_2N if sum(al) <= N]
        basis_Nm1 = [al for al in basis_2N if sum(al) <= N - 1]

        c_f = np.zeros(n_mom, dtype=np.float64)
        for c_val, al in poly_f:
            c_f[m2i[al]] += c_val
        e0 = np.zeros(n_mom, dtype=np.float64)
        e0[0] = 1.0

        cols = []
        for dh, ht in h_polys:
            shift_deg = deg_max - dh
            for beta in basis_2N:
                if sum(beta) <= shift_deg:
                    col = np.zeros(n_mom, dtype=np.float64)
                    for ch, alh in ht:
                        col[m2i[tuple(beta[k] + alh[k] for k in range(n))]] += ch
                    cols.append(col)
        H_mat = np.column_stack(cols)
        U_h, S_h, _ = np.linalg.svd(H_mat, full_matrices=False)
        rk_h = int(np.sum(S_h > 1e-11 * S_h[0]))
        B_ideal = U_h[:, :rk_h]

        r0, c0, v0 = [], [], []
        for i, ai in enumerate(basis_N):
            for j, aj in enumerate(basis_N):
                r0.append(m2i[tuple(ai[k] + aj[k] for k in range(n))])
                c0.append(i * s_N + j)
                v0.append(1.0)
        P_Q0 = sp_sparse.csr_matrix((v0, (r0, c0)), shape=(n_mom, s_N * s_N))

        d_loc = (deg_max - m) // 2
        b_loc = [al for al in basis_2N if sum(al) <= d_loc]
        s_loc = len(b_loc)
        r1_1, c1_1, v1_1, r1_p, c1_p, v1_p = [], [], [], [], [], []
        for i, ai in enumerate(b_loc):
            for j, aj in enumerate(b_loc):
                col_ij = i * s_loc + j
                base = tuple(ai[k] + aj[k] for k in range(n))
                r1_1.append(m2i[base])
                c1_1.append(col_ij)
                v1_1.append(1.0)
                for cp_v, alp in poly_f:
                    r1_p.append(m2i[tuple(base[k] + alp[k] for k in range(n))])
                    c1_p.append(col_ij)
                    v1_p.append(cp_v)
        P_L1 = sp_sparse.csr_matrix((v1_1, (r1_1, c1_1)), shape=(n_mom, s_loc * s_loc))
        P_LP = sp_sparse.csr_matrix((v1_p, (r1_p, c1_p)), shape=(n_mom, s_loc * s_loc))

        data = {
            "N": N,
            "n_mom": n_mom,
            "s_N": s_N,
            "s_loc": s_loc,
            "m2i": m2i,
            "basis_N": basis_N,
            "basis_Nm1": basis_Nm1,
            "c_f": c_f,
            "e0": e0,
            "rk_h": rk_h,
            "B_ideal": B_ideal,
            "P_Q0": P_Q0,
            "P_L1": P_L1,
            "P_LP": P_LP,
        }
        level_cache[N] = data
        return data

    sdp_solves = 0
    max_order_used = min_relax_order

    def solve_sos_at_order(
        N: int,
        maximize: bool,
        upper_bound: float | None = None,
        lower_bound: float | None = None,
    ) -> tuple[str, float, list[np.ndarray]]:
        nonlocal sdp_solves, max_order_used
        if time.perf_counter() > deadline:
            return ("TIMEOUT", float("nan"), [])
        ld = get_level_data(N)
        if ld is None:
            return ("SCALE_LIMIT", float("nan"), [])
        max_order_used = max(max_order_used, N)

        gamma = cp.Variable()
        q = cp.Variable(ld["rk_h"])
        Q0 = cp.Variable((ld["s_N"], ld["s_N"]), symmetric=True)
        cons = [Q0 >> 0]
        rhs_poly = ld["B_ideal"] @ q + ld["P_Q0"] @ cp.vec(Q0, order="C")

        if upper_bound is not None:
            Q1 = cp.Variable((ld["s_loc"], ld["s_loc"]), symmetric=True)
            cons.append(Q1 >> 0)
            rhs_poly = rhs_poly + (upper_bound * ld["P_L1"] - ld["P_LP"]) @ cp.vec(Q1, order="C")
        if lower_bound is not None:
            Q2 = cp.Variable((ld["s_loc"], ld["s_loc"]), symmetric=True)
            cons.append(Q2 >> 0)
            rhs_poly = rhs_poly + (ld["P_LP"] - lower_bound * ld["P_L1"]) @ cp.vec(Q2, order="C")

        # maximize <P, y>: dual is min gamma s.t. gamma - P = SOS
        # minimize <P, y>: dual is max gamma s.t. P - gamma = SOS <=> min tau s.t. tau + P = SOS (val = -tau)
        if maximize:
            eq_c = (gamma * ld["e0"] - ld["c_f"] == rhs_poly)
        else:
            eq_c = (gamma * ld["e0"] + ld["c_f"] == rhs_poly)
        cons.append(eq_c)

        prob = cp.Problem(cp.Minimize(gamma), cons)
        sdp_solves += 1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                prob.solve(
                    solver=cp.CLARABEL,
                    tol_gap_abs=1e-9,
                    tol_gap_rel=1e-9,
                    tol_feas=1e-9,
                    max_iter=400,
                    verbose=False,
                )
        except Exception:
            return ("INFEASIBLE", float("nan"), [])

        if prob.status in (cp.UNBOUNDED, cp.UNBOUNDED_INACCURATE, cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
            return ("INFEASIBLE", float("nan"), [])
        if prob.value is None or not math.isfinite(float(prob.value)) or eq_c.dual_value is None:
            return ("FAILED", float("nan"), [])

        opt_val = float(prob.value) if maximize else -float(prob.value)
        y_raw = np.array(eq_c.dual_value, dtype=np.float64).ravel()
        if abs(y_raw[0]) < 1e-10:
            return ("OPTIMAL_UNEXTRACTED", opt_val, [])
        y_mom = y_raw / y_raw[0]
        dirs = _extract_eigenvectors_from_moments(
            y_mom, ld["m2i"], ld["basis_N"], ld["basis_Nm1"], n, evaluator, opt_val
        )
        # Filter directions that satisfy the active cut
        valid_dirs = []
        for u_d in dirs:
            g_d, _ = evaluator.eval_Ax_m1_and_jac(u_d[None, :])
            lam_d = float(np.dot(u_d, g_d[0]))
            for sgn in (1.0, -1.0):
                lam_s = (sgn ** m) * lam_d
                ok_ub = (upper_bound is None) or (lam_s <= upper_bound + 5e-4)
                ok_lb = (lower_bound is None) or (lam_s >= lower_bound - 5e-4)
                if ok_ub and ok_lb and abs(lam_s - opt_val) <= 2e-3:
                    valid_dirs.append(u_d)
                    break
        return ("OPTIMAL", opt_val, valid_dirs)

    def solve_hierarchy(
        maximize: bool,
        upper_bound: float | None = None,
        lower_bound: float | None = None,
    ) -> tuple[str, float, list[np.ndarray], int]:
        last_status, last_val, last_dirs, last_N = "FAILED", float("nan"), [], min_relax_order
        for N_try in range(min_relax_order, max_relax_order + 1):
            st, val, dirs = solve_sos_at_order(N_try, maximize, upper_bound, lower_bound)
            if st in ("TIMEOUT", "INFEASIBLE"):
                return (st, val, dirs, N_try)
            if st == "SCALE_LIMIT":
                break
            last_status, last_val, last_dirs, last_N = st, val, dirs, N_try
            if len(dirs) > 0:
                # Replace SOS bound by exact polished eigenvalue from extracted eigenvector(s)
                true_lams = []
                for u_d in dirs:
                    g_d, _ = evaluator.eval_Ax_m1_and_jac(u_d[None, :])
                    lam_d = float(np.dot(u_d, g_d[0]))
                    for sgn in (1.0, -1.0):
                        lam_s = (sgn ** m) * lam_d
                        if abs(lam_s - val) <= 2e-3:
                            true_lams.append(lam_s)
                exact_val = max(true_lams) if (maximize and true_lams) else (min(true_lams) if true_lams else val)
                return ("OPTIMAL", exact_val, dirs, N_try)
        return (last_status, last_val, last_dirs, last_N)

    eigenvalues_found: list[float] = []
    all_directions: list[np.ndarray] = []

    def record_step(lam_val: float, dirs: list[np.ndarray]) -> None:
        if len(dirs) > 0:
            for u_d in dirs:
                g_d, _ = evaluator.eval_Ax_m1_and_jac(u_d[None, :])
                lam_d = float(np.dot(u_d, g_d[0]))
                for sgn in (1.0, -1.0):
                    lam_s = (sgn ** m) * lam_d
                    if abs(lam_s - lam_val) <= 3e-3:
                        if not any(abs(lam_s - lv) <= eig_tol for lv in eigenvalues_found):
                            eigenvalues_found.append(lam_s)
                if not any(abs(float(np.dot(u_d, prev))) > 1.0 - 1e-5 for prev in all_directions):
                    all_directions.append(u_d)
        else:
            if not any(abs(lam_val - lv) <= eig_tol for lv in eigenvalues_found):
                eigenvalues_found.append(lam_val)

    odd_symmetry = (m % 2 == 1)

    st1, lam_curr, dirs_1, ord_curr = solve_hierarchy(maximize=True)
    if st1 != "OPTIMAL":
        return {
            "status": st1,
            "n": n,
            "m": m,
            "max_order_used": max_order_used,
            "max_moment_dim": level_cache[max_order_used]["s_N"],
            "max_num_moments": level_cache[max_order_used]["n_mom"],
            "distinct_eigenvalues": 0,
            "extracted_directions": 0,
            "sdp_solves": sdp_solves,
            "total_time_sec": time.perf_counter() - t0,
            "completeness_guarantee": "ASYMPTOTIC_HIERARCHY_FLOAT_SDP",
        }
    record_step(lam_curr, dirs_1)
    if odd_symmetry and abs(lam_curr) > eig_tol:
        for lv in list(eigenvalues_found):
            if abs(lv) > eig_tol and not any(abs(-lv - ex) <= eig_tol for ex in eigenvalues_found):
                eigenvalues_found.append(-lv)

    if not odd_symmetry:
        st_min, lam_min, dirs_min, _ = solve_hierarchy(maximize=False)
    else:
        # Check whether 0 is also a real Z-eigenvalue for odd m
        st_min, lam_min, dirs_min = "OPTIMAL", 0.0, []

    for _ in range(25):
        if time.perf_counter() > deadline:
            return {
                "status": "TIMEOUT",
                "n": n,
                "m": m,
                "max_order_used": max_order_used,
                "max_moment_dim": level_cache[max_order_used]["s_N"],
                "max_num_moments": level_cache[max_order_used]["n_mom"],
                "distinct_eigenvalues": len(eigenvalues_found),
                "extracted_directions": len(all_directions),
                "sdp_solves": sdp_solves,
                "total_time_sec": time.perf_counter() - t0,
                "completeness_guarantee": "ASYMPTOTIC_HIERARCHY_FLOAT_SDP",
            }
        if odd_symmetry and lam_curr <= eig_tol:
            break
        if not odd_symmetry and st_min == "OPTIMAL" and lam_curr <= lam_min + eig_tol:
            record_step(lam_min, dirs_min)
            break

        # Step 2 of Cui-Dai-Nie Algorithm 3.6: verify gap delta via chi_k at order ord_curr
        delta = min(delta0, 0.45 * abs(lam_curr - lam_min)) if (not odd_symmetry and st_min == "OPTIMAL") else delta0
        delta = max(delta, 1e-3)
        for _ in range(5):
            st_chi, chi_k, _ = solve_sos_at_order(ord_curr, maximize=False, lower_bound=lam_curr - delta)
            if st_chi == "TIMEOUT":
                break
            if st_chi != "OPTIMAL" or abs(lam_curr - chi_k) <= 5.0 * eig_tol:
                break
            delta = min(delta / 4.0, 0.5 * abs(lam_curr - chi_k))
            if delta < 1e-3:
                delta = 1e-3
                break

        # Step 3 of Cui-Dai-Nie Algorithm 3.6: next largest eigenvalue <= lam_curr - delta
        lb_odd = -eig_tol if odd_symmetry else None
        st_next, lam_next, dirs_next, ord_curr = solve_hierarchy(
            maximize=True, upper_bound=lam_curr - delta, lower_bound=lb_odd
        )
        if st_next == "TIMEOUT":
            return {
                "status": "TIMEOUT",
                "n": n,
                "m": m,
                "max_order_used": max_order_used,
                "max_moment_dim": level_cache[max_order_used]["s_N"],
                "max_num_moments": level_cache[max_order_used]["n_mom"],
                "distinct_eigenvalues": len(eigenvalues_found),
                "extracted_directions": len(all_directions),
                "sdp_solves": sdp_solves,
                "total_time_sec": time.perf_counter() - t0,
                "completeness_guarantee": "ASYMPTOTIC_HIERARCHY_FLOAT_SDP",
            }
        if st_next != "OPTIMAL" or math.isnan(lam_next) or len(dirs_next) == 0 or lam_next >= lam_curr - 0.5 * eig_tol:
            break

        record_step(lam_next, dirs_next)
        if odd_symmetry and abs(lam_next) > eig_tol:
            for lv in list(eigenvalues_found):
                if abs(lv) > eig_tol and not any(abs(-lv - ex) <= eig_tol for ex in eigenvalues_found):
                    eigenvalues_found.append(-lv)
        lam_curr = lam_next

    max_res = 0.0
    for u_d in all_directions:
        g_u, _ = evaluator.eval_Ax_m1_and_jac(u_d[None, :])
        lam_u = float(np.dot(u_d, g_u[0]))
        max_res = max(max_res, float(np.linalg.norm(g_u[0] - lam_u * u_d)))

    return {
        "status": "OK",
        "n": n,
        "m": m,
        "max_order_used": max_order_used,
        "max_moment_dim": level_cache[max_order_used]["s_N"],
        "max_num_moments": level_cache[max_order_used]["n_mom"],
        "distinct_eigenvalues": len(eigenvalues_found),
        "eigenvalues": sorted(eigenvalues_found, reverse=True),
        "extracted_directions": len(all_directions),
        "max_residual": max_res,
        "sdp_solves": sdp_solves,
        "total_time_sec": time.perf_counter() - t0,
        "completeness_guarantee": "ASYMPTOTIC_HIERARCHY_FLOAT_SDP",
    }
