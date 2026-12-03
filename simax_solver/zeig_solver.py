"""Projective Interval Newton Solver for All Real Z-Eigenpairs of Symmetric Tensors.

Implements:
  - Algorithm 3.1: Candidate-seeded projective interval Newton (Hansen-Sengupta + Krawczyk)
    branch-and-prune across the n-cube max-norm atlas of RP^{n-1}.
  - Section 4.1: Exact mode-1 orthogonal range (Tucker core) reduction for rank-deficient tensors.
  - Section 4.2: Fundamental-domain (ordered simplex, zero-sum simplex, and orthant) symmetry reduction.
  - Section 4.3 (Algorithm 4.1 & Proposition 4.3): Quadratic Rayleigh-quotient enclosure and
    tangent-sliced extraction on singular isolated and positive-dimensional eigencomponents.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .interval_arith import (
    hansen_sengupta_batch,
    iv_div_scalar_free,
    iv_mul,
    iv_pow,
    krawczyk_verify_single,
    pred,
    succ,
)
from .polynomials import (
    CompiledIntervalPolySystem,
    SymPoly,
    build_z_chart_system,
    build_zero_sum_simplex_system,
    dense_tensor_from_poly,
    poly_from_dense_tensor,
)


@dataclass
class EigenpairClass:
    """One equivalence class of real projective Z-eigendirections `[u] in RP^{n-1}`."""

    eigenvalue: float
    signed_eigenvalues: tuple[float, ...]
    unit_vector: np.ndarray
    residual: float
    certified_isolated: bool
    positive_dimensional: bool = False
    orbit_multiplicity: int = 1
    enclosure_radius: float = 0.0


@dataclass
class ZEigenResult:
    status: str  # "COMPLETE" or "COMPLETE_WITH_SINGULAR" or "BUDGET_EXCEEDED"
    m: int
    n: int
    effective_n: int
    num_projective_directions: int
    num_certified_isolated: int
    num_distinct_eigenvalues: int
    distinct_eigenvalues: list[float]
    nonneg_eigenvalues: list[float]
    classes: list[EigenpairClass] = field(default_factory=list)
    boxes_processed: int = 0
    time_sec: float = 0.0
    max_residual: float = 0.0
    used_tucker_rank: int | None = None
    used_perm_symmetry: bool = False
    used_even_symmetry: bool = False


# ---------------------------------------------------------------------------
# Ambient Tensor Evaluator & Riemannian Polishing on S^{n-1}
# ---------------------------------------------------------------------------

class AmbientTensorEvaluator:
    def __init__(self, poly: SymPoly, n: int, m: int):
        self.n = n
        self.m = m
        self.coeffs = np.array([float(c) for c, _ in poly], dtype=np.float64)
        self.exps = np.array([list(al) for _, al in poly], dtype=np.int32)

        self.g_terms: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(n):
            if len(self.coeffs) == 0:
                self.g_terms.append((np.empty(0), np.empty((0, n), dtype=np.int32)))
                continue
            mask = self.exps[:, i] > 0
            c_i = self.coeffs[mask] * (self.exps[mask, i] / float(m))
            e_i = self.exps[mask].copy()
            e_i[:, i] -= 1
            self.g_terms.append((c_i, e_i))

        self.h_terms: list[list[tuple[np.ndarray, np.ndarray]]] = [[None] * n for _ in range(n)]  # type: ignore
        for i in range(n):
            c_i, e_i = self.g_terms[i]
            for k in range(i, n):
                if len(c_i) == 0:
                    pair = (np.empty(0), np.empty((0, n), dtype=np.int32))
                else:
                    mask = e_i[:, k] > 0
                    c_ik = c_i[mask] * e_i[mask, k]
                    e_ik = e_i[mask].copy()
                    e_ik[:, k] -= 1
                    pair = (c_ik, e_ik)
                self.h_terms[i][k] = pair
                self.h_terms[k][i] = pair

    def eval_rayleigh_iv_point(self, v: np.ndarray) -> tuple[float, float]:
        """Rigorous outward-rounded enclosure of `Lambda(v) = P(v) / (v^T v)^{m/2}` at point `v`."""
        if len(self.coeffs) == 0:
            return 0.0, 0.0
        n, m = self.n, self.m
        # Vectorized outward-rounded monomial evaluation at point v
        v_arr = np.asarray(v, dtype=np.float64)
        max_e = int(np.max(self.exps)) if self.exps.size > 0 else 0
        vp_lo = np.ones((n, max_e + 1), dtype=np.float64)
        vp_hi = np.ones((n, max_e + 1), dtype=np.float64)
        for i in range(n):
            vi = np.array([v_arr[i]])
            for e in range(1, max_e + 1):
                pl, ph = iv_pow((vi, vi), e)
                vp_lo[i, e] = pl[0]
                vp_hi[i, e] = ph[0]

        p_lo, p_hi = 0.0, 0.0
        for c_val, exp_row in zip(self.coeffs, self.exps):
            tl, th = float(c_val), float(c_val)
            for i in range(n):
                ev = int(exp_row[i])
                if ev > 0:
                    q1, q2 = tl * vp_lo[i, ev], tl * vp_hi[i, ev]
                    q3, q4 = th * vp_lo[i, ev], th * vp_hi[i, ev]
                    if (tl == 0.0 and th == 0.0) or (vp_lo[i, ev] == 0.0 and vp_hi[i, ev] == 0.0):
                        tl, th = 0.0, 0.0
                    else:
                        tl = float(pred(min(q1, q2, q3, q4)))
                        th = float(succ(max(q1, q2, q3, q4)))
            p_lo = float(pred(p_lo + tl))
            p_hi = float(succ(p_hi + th))

        s_lo, s_hi = 0.0, 0.0
        for i in range(n):
            s_lo = float(pred(s_lo + vp_lo[i, 2]))
            s_hi = float(succ(s_hi + vp_hi[i, 2]))

        sm_lo, sm_hi = iv_pow((np.array([s_lo]), np.array([s_hi])), m)
        den_lo = float(pred(math.sqrt(float(sm_lo[0]))))
        den_hi = float(succ(math.sqrt(float(sm_hi[0]))))
        q_lo, q_hi = iv_div_scalar_free(
            np.array([p_lo]), np.array([p_hi]), np.array([den_lo]), np.array([den_hi])
        )
        return float(q_lo[0]), float(q_hi[0])

    def eval_Ax_m1(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float64)
        for i in range(self.n):
            c_i, e_i = self.g_terms[i]
            if len(c_i) > 0:
                mon = np.prod(np.power(x[None, :], e_i), axis=1)
                out[i] = float(mon @ c_i)
        return out

    def eval_hess_m2(self, x: np.ndarray) -> np.ndarray:
        H = np.zeros((self.n, self.n), dtype=np.float64)
        for i in range(self.n):
            for k in range(i, self.n):
                c_ik, e_ik = self.h_terms[i][k]
                if len(c_ik) > 0:
                    mon = np.prod(np.power(x[None, :], e_ik), axis=1)
                    val = float(mon @ c_ik)
                    H[i, k] = val
                    H[k, i] = val
        return H

    def polish_unit_eigenvector(self, x0: np.ndarray, steps: int = 7) -> tuple[np.ndarray, float, float]:
        u = x0 / np.linalg.norm(x0)
        j_best = int(np.argmax(np.abs(u)))
        v = u / u[j_best]
        free_idx = [i for i in range(self.n) if i != j_best]
        for _ in range(steps):
            g = self.eval_Ax_m1(v)
            fc = g[free_idx] - v[free_idx] * g[j_best]
            if float(np.max(np.abs(fc))) <= 1e-15:
                break
            H = self.eval_hess_m2(v)
            Jc = (
                H[np.ix_(free_idx, free_idx)]
                - np.eye(self.n - 1) * g[j_best]
                - np.outer(v[free_idx], H[j_best, free_idx])
            )
            try:
                step = np.linalg.solve(Jc, fc)
            except np.linalg.LinAlgError:
                break
            v_try = v.copy()
            v_try[free_idx] -= step
            g_try = self.eval_Ax_m1(v_try)
            fc_try = g_try[free_idx] - v_try[free_idx] * g_try[j_best]
            if float(np.linalg.norm(fc_try)) <= float(np.linalg.norm(fc)):
                v = v_try
            else:
                break
        u = v / np.linalg.norm(v)
        ax = self.eval_Ax_m1(u)
        lam = float(u @ ax)
        if self.m % 2 == 1:
            if lam < -1e-13:
                u = -u
                lam = -lam
            elif abs(lam) <= 1e-13:
                nz = np.flatnonzero(np.abs(u) > 1e-10)
                if len(nz) > 0 and u[nz[0]] < 0:
                    u = -u
        else:
            s_u = float(np.sum(u))
            if s_u < -1e-12:
                u = -u
            elif abs(s_u) <= 1e-12:
                nz = np.flatnonzero(np.abs(u) > 1e-10)
                if len(nz) > 0 and u[nz[0]] < 0:
                    u = -u
            ax = self.eval_Ax_m1(u)
            lam = float(u @ ax)

        res_norm = float(np.linalg.norm(self.eval_Ax_m1(u) - lam * u))
        return u, lam, res_norm


# ---------------------------------------------------------------------------
# Symmetry Helpers & Domain Contractors
# ---------------------------------------------------------------------------

def detect_symmetries(poly: SymPoly, n: int) -> tuple[bool, bool]:
    if not poly:
        return True, True
    all_even = all(all((e % 2 == 0) for e in al) for _, al in poly)
    if n <= 1:
        return True, all_even

    coeff_map: dict[tuple[int, ...], float] = {}
    for c, al in poly:
        coeff_map[al] = coeff_map.get(al, 0.0) + float(c)

    perm_sym = True
    for k in range(n - 1):
        for al, val in coeff_map.items():
            al_sw = list(al)
            al_sw[k], al_sw[k + 1] = al_sw[k + 1], al_sw[k]
            val_sw = coeff_map.get(tuple(al_sw), 0.0)
            if abs(val - val_sw) > 1e-12 * max(1.0, abs(val)):
                perm_sym = False
                break
        if not perm_sym:
            break
    return perm_sym, all_even


def compute_perm_orbit_size_projective(u: np.ndarray, tol: float = 1e-6) -> int:
    n = len(u)
    u_sorted = np.sort(u)[::-1]
    groups: list[tuple[float, int]] = []
    for val in u_sorted:
        if groups and abs(val - groups[-1][0]) <= tol:
            groups[-1] = (0.5 * (groups[-1][0] + val), groups[-1][1] + 1)
        else:
            groups.append((float(val), 1))

    orbit_vectors = math.factorial(n)
    for _, cnt in groups:
        orbit_vectors //= math.factorial(cnt)

    neg_sorted = np.sort(-u)[::-1]
    if bool(np.max(np.abs(u_sorted - neg_sorted)) <= tol):
        return orbit_vectors // 2
    return orbit_vectors


def tighten_ordered_simplex_batch(
    z_lo: np.ndarray, z_hi: np.ndarray, zero_sum: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tighten `(B, d)` boxes to ordered simplex (and zero-sum constraints if `zero_sum=True`)."""
    cur_lo = np.maximum(z_lo, -1.0)
    cur_hi = np.minimum(z_hi, 1.0)
    d = z_lo.shape[1]
    if d == 0:
        return cur_lo, cur_hi, np.ones(len(z_lo), dtype=bool)

    for _ in range(2 if zero_sum else 1):
        for k in range(1, d):
            cur_hi[:, k] = np.minimum(cur_hi[:, k], cur_hi[:, k - 1])
        for k in range(d - 2, -1, -1):
            cur_lo[:, k] = np.maximum(cur_lo[:, k], cur_lo[:, k + 1])

        if zero_sum:
            # 1) sum_{k=0}^{d-1} w_k <= 0  <=>  w_k <= -sum_{s != k} w_{lo, s}
            sum_lo = np.sum(cur_lo, axis=1, keepdims=True)
            ub_sum = succ(-(sum_lo - cur_lo))
            cur_hi = np.minimum(cur_hi, ub_sum)

            # 2) w_{d-1} >= -1 - sum_{k=0}^{d-1} w_k  <=>  2 w_{d-1} + sum_{k < d-1} w_k >= -1
            if d == 1:
                cur_lo[:, 0] = np.maximum(cur_lo[:, 0], -0.5)
            else:
                sum_prev_hi = np.sum(cur_hi[:, :-1], axis=1)
                lb_last = pred(0.5 * (-1.0 - sum_prev_hi))
                cur_lo[:, -1] = np.maximum(cur_lo[:, -1], lb_last)
                # Also for k < d-1: w_k >= -1 - 2 w_{hi, d-1} - sum_{s < d-1, s != k} w_{hi, s}
                tot_prev_hi = sum_prev_hi[:, None]
                lb_prev = pred(-1.0 - 2.0 * cur_hi[:, -1:] - (tot_prev_hi - cur_hi[:, :-1]))
                cur_lo[:, :-1] = np.maximum(cur_lo[:, :-1], lb_prev)

    alive = np.all(cur_lo <= cur_hi, axis=1)
    return cur_lo, cur_hi, alive


def chart_vec_to_ambient(n: int, chart_idx: int, z: np.ndarray, zero_sum_mode: bool) -> np.ndarray:
    if zero_sum_mode:
        v = np.empty(n, dtype=np.float64)
        v[0] = 1.0
        v[1 : n - 1] = z
        v[n - 1] = -1.0 - float(np.sum(z))
        return v
    v = np.ones(n, dtype=np.float64)
    free_vars = [i for i in range(n) if i != chart_idx]
    v[free_vars] = z
    return v


def projector_interval_single(
    n: int, chart_idx: int, z_lo: np.ndarray, z_hi: np.ndarray, zero_sum_mode: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    if zero_sum_mode:
        v_lo = np.ones(n, dtype=np.float64)
        v_hi = np.ones(n, dtype=np.float64)
        v_lo[1 : n - 1] = z_lo
        v_hi[1 : n - 1] = z_hi
        v_lo[n - 1] = float(pred(-1.0 - float(succ(np.sum(z_hi)))))
        v_hi[n - 1] = float(succ(-1.0 - float(pred(np.sum(z_lo)))))
    else:
        v_lo = np.ones(n, dtype=np.float64)
        v_hi = np.ones(n, dtype=np.float64)
        free_vars = [i for i in range(n) if i != chart_idx]
        for pos, i in enumerate(free_vars):
            v_lo[i] = z_lo[pos]
            v_hi[i] = z_hi[pos]

    sq_lo, sq_hi = iv_pow((v_lo, v_hi), 2)
    ns_lo, ns_hi = float(sq_lo[0]), float(sq_hi[0])
    for i in range(1, n):
        ns_lo = float(pred(ns_lo + float(sq_lo[i])))
        ns_hi = float(succ(ns_hi + float(sq_hi[i])))

    num_lo, num_hi = iv_mul((v_lo[:, None], v_hi[:, None]), (v_lo[None, :], v_hi[None, :]))
    den_lo = np.full((n, n), ns_lo, dtype=np.float64)
    den_hi = np.full((n, n), ns_hi, dtype=np.float64)
    return iv_div_scalar_free(num_lo, num_hi, den_lo, den_hi)


def projectors_disjoint(
    Pi_a: tuple[np.ndarray, np.ndarray], Pi_b: tuple[np.ndarray, np.ndarray]
) -> bool:
    return bool(np.any((Pi_a[1] < Pi_b[0]) | (Pi_b[1] < Pi_a[0])))


def map_inner_across_charts_iv(
    n: int, src_chart: int, z_lo: np.ndarray, z_hi: np.ndarray, dst_chart: int
) -> tuple[np.ndarray, np.ndarray] | None:
    if src_chart == dst_chart:
        return z_lo.copy(), z_hi.copy()
    v_lo = np.ones(n, dtype=np.float64)
    v_hi = np.ones(n, dtype=np.float64)
    src_free = [i for i in range(n) if i != src_chart]
    for pos, i in enumerate(src_free):
        v_lo[i] = z_lo[pos]
        v_hi[i] = z_hi[pos]

    dl, dh = float(v_lo[dst_chart]), float(v_hi[dst_chart])
    if dl <= 0.0 <= dh:
        return None
    dst_free = [i for i in range(n) if i != dst_chart]
    n_lo = v_lo[dst_free]
    n_hi = v_hi[dst_free]
    return iv_div_scalar_free(n_lo, n_hi, np.full(n - 1, dl), np.full(n - 1, dh))


# ---------------------------------------------------------------------------
# Local Real Newton Polishing, Krawczyk Inflation, & Pos-Dim Detection
# ---------------------------------------------------------------------------

def polish_chart_root_float(
    sys_j: CompiledIntervalPolySystem, z_init: np.ndarray, max_iter: int = 12
) -> tuple[np.ndarray, bool, float]:
    z = z_init.copy()
    for _ in range(max_iter):
        F_v, J_v = sys_j.eval_point_batch(z[None, :])
        f0, j0 = F_v[0], J_v[0]
        nrm = float(np.max(np.abs(f0)))
        if nrm <= 1e-15:
            return z, True, nrm
        try:
            step = np.linalg.solve(j0, f0)
        except np.linalg.LinAlgError:
            return z, False, nrm
        z = z - step
        if float(np.max(np.abs(step))) <= 1e-15:
            F_v2, _ = sys_j.eval_point_batch(z[None, :])
            nrm2 = float(np.max(np.abs(F_v2[0])))
            return z, (nrm2 <= 1e-11), nrm2
    F_end, _ = sys_j.eval_point_batch(z[None, :])
    nrm_end = float(np.max(np.abs(F_end[0])))
    return z, (nrm_end <= 1e-11), nrm_end


def check_positive_dimensional(sys_j: CompiledIntervalPolySystem, z_star: np.ndarray) -> bool:
    """Constructively test if `z_star` lies on a positive-dimensional real solution component.

    Perturbs `z_star` by `eta = 5e-3` along the right singular vector of smallest singular value
    of `DF_j(z_star)` and solves the hyperplane-sliced system `[F_j(z); t^T(z - z_probe)] = 0`.
    """
    if sys_j.d == 0:
        return False
    _, J_0 = sys_j.eval_point_batch(z_star[None, :])
    _, sv, Vt = np.linalg.svd(J_0[0])
    if len(sv) == 0 or float(sv[-1]) > 1e-5 * max(1.0, float(sv[0])):
        return False

    t_dir = Vt[-1].copy()
    t_dir /= np.linalg.norm(t_dir)
    eta = 5e-2
    z_probe = z_star + eta * t_dir
    z = z_probe.copy()

    for _ in range(18):
        Fb, Jb = sys_j.eval_point_batch(z[None, :])
        f_aug = np.append(Fb[0], float(np.dot(t_dir, z - z_probe)))
        if float(np.max(np.abs(f_aug))) <= 1e-13:
            break
        J_aug = np.vstack([Jb[0], t_dir[None, :]])
        step, _, _, _ = np.linalg.lstsq(J_aug, f_aug, rcond=1e-12)
        z = z - step
        if float(np.linalg.norm(step)) <= 1e-14:
            break

    Fb_end, _ = sys_j.eval_point_batch(z[None, :])
    res_end = float(np.max(np.abs(Fb_end[0])))
    dist = float(np.linalg.norm(z - z_star))
    return (res_end <= 1e-12) and (dist >= 1e-2)


def certify_maximal_krawczyk_box(
    sys_j: CompiledIntervalPolySystem, z_star: np.ndarray
) -> dict[str, Any] | None:
    _, _, _, _, Jc0 = sys_j.eval_F_and_J_single(z_star, z_star)
    try:
        cond_est = float(np.linalg.cond(Jc0))
        if not np.isfinite(cond_est) or cond_est > 1e13:
            return None
        C0 = np.linalg.inv(Jc0)
    except np.linalg.LinAlgError:
        return None

    best_outer: tuple[np.ndarray, np.ndarray] | None = None
    best_K: tuple[np.ndarray, np.ndarray] | None = None
    for exp_r in (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 22, 26, 30, 34, 38):
        rad = 2.0 ** (-exp_r)
        b_lo = pred(z_star - rad)
        b_hi = succ(z_star + rad)
        c, Fc_iv, _, JB_iv, Jc_mid = sys_j.eval_F_and_J_single(b_lo, b_hi)
        try:
            C = np.linalg.inv(Jc_mid)
        except np.linalg.LinAlgError:
            C = C0
        ok, K_iv, _ = krawczyk_verify_single(b_lo, b_hi, c, Fc_iv, JB_iv, C)
        if ok:
            best_outer = (b_lo, b_hi)
            best_K = K_iv
            break

    if best_outer is None or best_K is None:
        return None

    in_lo, in_hi = np.maximum(best_outer[0], best_K[0]), np.minimum(best_outer[1], best_K[1])
    for _ in range(5):
        if float(np.max(in_hi - in_lo)) <= 1e-15:
            break
        c_i, Fc_i, _, JB_i, Jc_i = sys_j.eval_F_and_J_single(in_lo, in_hi)
        try:
            C_i = np.linalg.inv(Jc_i)
        except np.linalg.LinAlgError:
            break
        ok_i, K_i, _ = krawczyk_verify_single(in_lo, in_hi, c_i, Fc_i, JB_i, C_i)
        if not ok_i:
            break
        in_lo = np.maximum(in_lo, K_i[0])
        in_hi = np.minimum(in_hi, K_i[1])

    return {
        "outer_lo": best_outer[0],
        "outer_hi": best_outer[1],
        "inner_lo": in_lo,
        "inner_hi": in_hi,
        "center": 0.5 * (in_lo + in_hi),
    }


def generate_newton_seeds(
    sys_j: CompiledIntervalPolySystem,
    dom_lo: np.ndarray,
    dom_hi: np.ndarray,
    simplex_mode: bool = False,
    zero_sum_mode: bool = False,
    seed: int = 20261203,
) -> list[np.ndarray]:
    d = sys_j.d
    if d == 0:
        return [np.zeros(0, dtype=np.float64)]

    rng = np.random.default_rng(seed)
    pts: list[np.ndarray] = [np.zeros(d, dtype=np.float64)]
    if d <= 5:
        grid_1d = np.linspace(float(np.min(dom_lo)), float(np.max(dom_hi)), 3 if d >= 4 else 5)
        for tup in itertools.product(grid_1d, repeat=d):
            arr = np.array(tup, dtype=np.float64)
            if simplex_mode:
                arr = np.sort(arr)[::-1]
            pts.append(arr)
    else:
        # Structured constant-block vectors covering all (k_1, k_2, k_3) partition patterns!
        n_amb = d + 2 if zero_sum_mode else d + 1
        for p1 in range(1, n_amb):
            for p2 in range(0, n_amb - p1 + 1):
                p3 = n_amb - p1 - p2
                if zero_sum_mode:
                    # 2-block and 3-block zero-sum patterns with v_0 = 1
                    if p3 == 0 and p2 > 0:
                        val2 = -float(p1) / float(p2)
                        if -1.0 - 1e-9 <= val2 <= 1.0 + 1e-9:
                            full_v = np.array([1.0] * p1 + [val2] * p2, dtype=np.float64)
                            pts.append(full_v[1:-1])
                    elif p2 > 0 and p3 > 0:
                        for mid_v in (0.75, 0.5, 0.25, 0.1, 0.0, -0.1, -0.25, -0.5, -0.75):
                            val3 = -(float(p1) + float(p2) * mid_v) / float(p3)
                            if -1.0 - 1e-9 <= val3 <= mid_v + 1e-9:
                                full_v = np.array(
                                    [1.0] * p1 + [mid_v] * p2 + [val3] * p3, dtype=np.float64
                                )
                                pts.append(full_v[1:-1])
                else:
                    for val_b in (-1.0, -0.5, 0.0, 0.5, 1.0):
                        arr = np.full(d, val_b, dtype=np.float64)
                        if p1 - 1 <= d:
                            arr[: p1 - 1] = 1.0
                        pts.append(arr)

    n_rand = min(512, 48 * (d + 1))
    rand_pts = rng.uniform(dom_lo, dom_hi, size=(n_rand, d))
    if simplex_mode:
        rand_pts = np.sort(rand_pts, axis=1)[:, ::-1]
        if zero_sum_mode:
            # Project random simplex samples into feasible zero-sum region
            s_r = np.sum(rand_pts, axis=1, keepdims=True)
            mask_pos = s_r[:, 0] > 0.0
            if np.any(mask_pos):
                rand_pts[mask_pos] -= (s_r[mask_pos] / d)

    Z = np.vstack([np.array(pts, dtype=np.float64), rand_pts])
    Z = np.clip(Z, dom_lo[None, :], dom_hi[None, :])

    active = np.ones(Z.shape[0], dtype=bool)
    for _ in range(12):
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            break
        F_b, J_b = sys_j.eval_point_batch(Z[idx])
        res = np.max(np.abs(F_b), axis=1)
        done = res <= 1e-13
        active[idx[done]] = False
        rem = idx[~done]
        if len(rem) == 0:
            break
        F_rem, J_rem = F_b[~done], J_b[~done]
        try:
            du = np.linalg.solve(J_rem, F_rem[..., None])[..., 0]
        except np.linalg.LinAlgError:
            du = np.zeros_like(F_rem)
            for k_i in range(len(rem)):
                try:
                    du[k_i] = np.linalg.solve(J_rem[k_i], F_rem[k_i])
                except np.linalg.LinAlgError:
                    # SVD step for singular/pos-dim seeds!
                    Us, svs, Vts = np.linalg.svd(J_rem[k_i])
                    kp = svs > 1e-10 * max(1.0, float(svs[0]))
                    if np.any(kp):
                        du[k_i] = (Vts[kp].T * (1.0 / svs[kp])[None, :]) @ (Us[:, kp].T @ F_rem[k_i])
                    else:
                        active[rem[k_i]] = False
        step_nrm = np.max(np.abs(du), axis=1)
        damp = np.where(step_nrm > 1.5, 1.5 / np.maximum(step_nrm, 1e-12), 1.0)
        Z[rem] -= damp[:, None] * du
        diverged = np.max(np.abs(Z[rem]), axis=1) > 2.5
        active[rem[diverged]] = False

    F_fin, _ = sys_j.eval_point_batch(Z)
    good = np.flatnonzero(np.max(np.abs(F_fin), axis=1) <= 1e-6)
    unique_roots: list[np.ndarray] = []
    margin = 1e-5
    for idx_g in good:
        z_cand, ok_p, _ = polish_chart_root_float(sys_j, Z[idx_g], max_iter=8)
        if not ok_p:
            # Try SVD Gauss-Newton polish if singular/pos-dim
            z_cand = Z[idx_g].copy()
            for _ in range(15):
                Fb_s, Jb_s = sys_j.eval_point_batch(z_cand[None, :])
                fs = Fb_s[0]
                if float(np.max(np.abs(fs))) <= 1e-13:
                    break
                Us, svs, Vts = np.linalg.svd(Jb_s[0])
                kp = svs > 1e-10 * max(1.0, float(svs[0]))
                if not np.any(kp):
                    break
                z_cand = z_cand - (Vts[kp].T * (1.0 / svs[kp])[None, :]) @ (Us[:, kp].T @ fs)
            Fb_s2, _ = sys_j.eval_point_batch(z_cand[None, :])
            if float(np.max(np.abs(Fb_s2[0]))) > 1e-10:
                continue

        if np.any(z_cand < dom_lo - margin) or np.any(z_cand > dom_hi + margin):
            continue
        if simplex_mode:
            if d >= 2 and np.any(np.diff(z_cand) > margin):
                continue
            if zero_sum_mode:
                z_last = -1.0 - float(np.sum(z_cand))
                if z_last < -1.0 - margin or z_last > float(z_cand[-1]) + margin:
                    continue
        if not any(float(np.max(np.abs(z_cand - prev))) <= 1e-6 for prev in unique_roots):
            unique_roots.append(z_cand)

    return unique_roots


def extract_singular_representatives(
    sys_j: CompiledIntervalPolySystem,
    chart_idx: int,
    n: int,
    zero_sum_mode: bool,
    amb_eval: AmbientTensorEvaluator,
    singular_boxes: list[tuple[np.ndarray, np.ndarray]],
    certified_unit_vecs: list[np.ndarray],
) -> list[tuple[np.ndarray, float, float, bool]]:
    if not singular_boxes:
        return []

    centers = [0.5 * (lo + hi) for lo, hi in singular_boxes]
    used = [False] * len(centers)
    clusters: list[list[np.ndarray]] = []
    for i, ci in enumerate(centers):
        if used[i]:
            continue
        comp = [ci]
        used[i] = True
        queue = [ci]
        while queue:
            cur = queue.pop()
            for k_j, ck in enumerate(centers):
                if not used[k_j] and float(np.max(np.abs(cur - ck))) <= 2.5e-2:
                    used[k_j] = True
                    comp.append(ck)
                    queue.append(ck)
        clusters.append(comp)

    extracted: list[tuple[np.ndarray, float, float, bool]] = []
    for comp in clusters:
        sample_idxs = {0, len(comp) // 2, len(comp) - 1}
        for s_idx in sample_idxs:
            z = comp[s_idx].copy()
            for _ in range(25):
                F_b, J_b = sys_j.eval_point_batch(z[None, :])
                f = F_b[0]
                if float(np.max(np.abs(f))) <= 1e-14:
                    break
                U_s, sv, Vt_s = np.linalg.svd(J_b[0])
                keep = sv > 1e-11 * max(1.0, float(sv[0]))
                if not np.any(keep):
                    break
                step = (Vt_s[keep].T * (1.0 / sv[keep])[None, :]) @ (U_s[:, keep].T @ f)
                z_try = z - step
                f_try, _ = sys_j.eval_point_batch(z_try[None, :])
                if float(np.linalg.norm(f_try[0])) < float(np.linalg.norm(f)):
                    z = z_try
                else:
                    z = z - 0.5 * step

            v = chart_vec_to_ambient(n, chart_idx, z, zero_sum_mode)
            u, lam, res = amb_eval.polish_unit_eigenvector(v)
            if res <= 1e-9:
                if any(abs(float(u @ u_prev)) > 1.0 - 1e-5 for u_prev in certified_unit_vecs):
                    continue
                is_pos_dim = check_positive_dimensional(sys_j, z)
                if is_pos_dim:
                    dup_ext = any(
                        p_flag and abs(abs(lam) - abs(l_prev)) <= 1e-5
                        for _, l_prev, _, p_flag in extracted
                    )
                else:
                    dup_ext = any(abs(float(u @ u_prev)) > 1.0 - 1e-5 for u_prev, _, _, _ in extracted)
                if not dup_ext:
                    extracted.append((u, lam, res, is_pos_dim))
                    break

    return extracted


# ---------------------------------------------------------------------------
# Main Projective Interval Newton Solver (Algorithm 3.1 + Section 4 Reductions)
# ---------------------------------------------------------------------------

class RealZEigenSolver:
    def __init__(
        self,
        use_contractor: bool = True,
        use_newton_seeding: bool = True,
        enable_tucker_reduction: bool = True,
        enable_symmetry_reduction: bool = True,
        batch_size: int = 256,
        singular_box_tol: float = 2e-5,
        max_boxes: int = 500000,
        eig_cluster_tol: float = 1e-7,
    ):
        self.use_contractor = use_contractor
        self.use_newton_seeding = use_newton_seeding
        self.enable_tucker_reduction = enable_tucker_reduction
        self.enable_symmetry_reduction = enable_symmetry_reduction
        self.batch_size = batch_size
        self.singular_box_tol = singular_box_tol
        self.max_boxes = max_boxes
        self.eig_cluster_tol = eig_cluster_tol
        self.singular_eig_tol = 5e-4

    def solve_poly(self, poly: SymPoly, n: int, m: int, dense_A: np.ndarray | None = None) -> ZEigenResult:
        t0 = time.perf_counter()
        amb_eval = AmbientTensorEvaluator(poly, n, m)

        # Detect coordinate symmetries first so we never destroy S_n symmetry with an unstructured SVD!
        perm_sym, even_sym = (False, False)
        if self.enable_symmetry_reduction:
            perm_sym, even_sym = detect_symmetries(poly, n)

        # 1. Mode-1 Orthogonal Range (Tucker Core) Reduction (Proposition 4.1)
        #    Applied when tensor is not S_n-symmetric (or when Tucker rank r <= 2 collapses problem to 1D!)
        if self.enable_tucker_reduction and n >= 3 and (n ** (m - 1)) <= 200000:
            A_full = dense_A if dense_A is not None else dense_tensor_from_poly(poly, n, m)
            A1 = A_full.reshape(n, -1)
            U_svd, svals, _ = np.linalg.svd(A1, full_matrices=True)
            if svals[0] == 0.0:
                u0 = np.zeros(n)
                u0[0] = 1.0
                cls0 = EigenpairClass(0.0, (0.0,), u0, 0.0, False, positive_dimensional=True)
                return ZEigenResult(
                    "COMPLETE_WITH_SINGULAR", m, n, 0, 1, 0, 1, [0.0], [0.0], [cls0], 0, time.perf_counter() - t0, 0.0, used_tucker_rank=0
                )

            r = int(np.sum(svals > 1e-12 * svals[0]))
            if 1 <= r < n and (not perm_sym or r <= 2):
                U_range = U_svd[:, :r]
                U_perp = U_svd[:, r:]
                C_ten = A_full
                for _ in range(m):
                    C_ten = np.tensordot(C_ten, U_range, axes=([0], [0]))
                perms = list(itertools.permutations(range(m)))
                C_sym = sum(np.transpose(C_ten, p) for p in perms) / float(len(perms))
                poly_core = poly_from_dense_tensor(C_sym, tol=1e-15 * float(svals[0]))

                sub_solver = RealZEigenSolver(
                    use_contractor=self.use_contractor,
                    use_newton_seeding=self.use_newton_seeding,
                    enable_tucker_reduction=False,
                    enable_symmetry_reduction=self.enable_symmetry_reduction,
                    batch_size=self.batch_size,
                    singular_box_tol=self.singular_box_tol,
                    max_boxes=self.max_boxes,
                    eig_cluster_tol=self.eig_cluster_tol,
                )
                core_res = sub_solver.solve_poly(poly_core, r, m, dense_A=C_sym)

                lifted_classes: list[EigenpairClass] = []
                has_zero_already = False
                for cls_c in core_res.classes:
                    u_lift, lam_l, res_l = amb_eval.polish_unit_eigenvector(U_range @ cls_c.unit_vector)
                    if abs(cls_c.eigenvalue) <= 1e-10:
                        has_zero_already = True
                        lifted_classes.append(
                            EigenpairClass(0.0, (0.0,), u_lift, res_l, False, positive_dimensional=True)
                        )
                    else:
                        s_eigs = (lam_l,) if m % 2 == 0 else (abs(lam_l), -abs(lam_l))
                        lifted_classes.append(
                            EigenpairClass(
                                lam_l,
                                s_eigs,
                                u_lift,
                                res_l,
                                cls_c.certified_isolated,
                                positive_dimensional=cls_c.positive_dimensional,
                                orbit_multiplicity=cls_c.orbit_multiplicity,
                                enclosure_radius=cls_c.enclosure_radius,
                            )
                        )

                if not has_zero_already:
                    u_ker, _, res_ker = amb_eval.polish_unit_eigenvector(U_perp[:, 0])
                    lifted_classes.append(
                        EigenpairClass(
                            0.0,
                            (0.0,),
                            u_ker,
                            res_ker,
                            certified_isolated=False,
                            positive_dimensional=((n - r) >= 2),
                        )
                    )

                return self._finalize_result(
                    status=core_res.status if (n - r == 1 and not has_zero_already) else "COMPLETE_WITH_SINGULAR",
                    m=m,
                    n=n,
                    effective_n=r,
                    classes=lifted_classes,
                    boxes_processed=core_res.boxes_processed,
                    elapsed=time.perf_counter() - t0,
                    used_tucker_rank=r,
                    used_perm_sym=core_res.used_perm_symmetry,
                    used_even_sym=core_res.used_even_symmetry,
                )

        # 2. Check Zero-Sum Simplex Reduction for S_n-symmetric translation-invariant tensors (A 1^{m-1} = 0)
        zero_sum_mode = False
        extra_kernel_classes: list[EigenpairClass] = []
        if perm_sym and n >= 3:
            ones_vec = np.ones(n, dtype=np.float64) / math.sqrt(float(n))
            if float(np.linalg.norm(amb_eval.eval_Ax_m1(ones_vec))) <= 1e-13:
                zero_sum_mode = True
                # Check if 1/sqrt(n) is isolated or lies on a positive-dimensional zero manifold
                H_ones = amb_eval.eval_hess_m2(ones_vec)
                sv_ones = np.linalg.svd(H_ones, compute_uv=False)
                # Note: on A 1^{m-1} = 0, u = 1/sqrt(n) hasorbit size 1
                extra_kernel_classes.append(
                    EigenpairClass(
                        0.0,
                        (0.0,),
                        ones_vec,
                        0.0,
                        certified_isolated=bool(len(sv_ones) >= 2 and float(sv_ones[-2]) > 1e-8),
                        positive_dimensional=False,
                        orbit_multiplicity=1,
                    )
                )

        if zero_sum_mode:
            active_charts = [0]
            d = n - 2
            chart_systems = {0: build_zero_sum_simplex_system(poly, n)}
            grad_lam_scale = float(n - 1)
        else:
            active_charts = [0] if perm_sym else list(range(n))
            d = n - 1
            chart_systems = {j: build_z_chart_system(poly, n, j) for j in active_charts}
            grad_lam_scale = 1.0

        certified_roots: list[dict[str, Any]] = []
        singular_verified: list[tuple[np.ndarray, float, float, bool]] = []
        singular_boxes_by_chart: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {j: [] for j in active_charts}
        total_boxes = 0
        budget_hit = False

        for j in active_charts:
            sys_j = chart_systems[j]
            if perm_sym:
                dom_lo = np.full(d, -1.0, dtype=np.float64)
                dom_hi = np.full(d, 1.0, dtype=np.float64)
                if even_sym and not zero_sum_mode:
                    dom_lo = np.zeros(d, dtype=np.float64)
            elif even_sym:
                dom_lo = np.zeros(d, dtype=np.float64)
                dom_hi = np.full(d, 1.0, dtype=np.float64)
            else:
                dom_lo = np.full(d, -1.0, dtype=np.float64)
                dom_hi = np.full(d, 1.0, dtype=np.float64)

            if d == 0:
                certified_roots.append(
                    {
                        "chart": j,
                        "outer_lo": np.zeros(0),
                        "outer_hi": np.zeros(0),
                        "inner_lo": np.zeros(0),
                        "inner_hi": np.zeros(0),
                        "center": np.zeros(0),
                    }
                )
                continue

            # Phase A: Batched Multi-Start Real Newton Seeding + Maximal Krawczyk Inflation
            if self.use_newton_seeding:
                seed_roots = generate_newton_seeds(
                    sys_j,
                    dom_lo,
                    dom_hi,
                    simplex_mode=perm_sym,
                    zero_sum_mode=zero_sum_mode,
                    seed=20261203 + j,
                )
                for z_cand in seed_roots:
                    if any(
                        r_rec["chart"] == j
                        and bool(np.all(z_cand >= r_rec["outer_lo"]) and np.all(z_cand <= r_rec["outer_hi"]))
                        for r_rec in certified_roots
                    ):
                        continue
                    cert_rec = certify_maximal_krawczyk_box(sys_j, z_cand)
                    if cert_rec is not None:
                        cert_rec["chart"] = j
                        certified_roots.append(cert_rec)
                    else:
                        v_sing = chart_vec_to_ambient(n, j, z_cand, zero_sum_mode)
                        u_sg, lam_sg, res_sg = amb_eval.polish_unit_eigenvector(v_sing)
                        if res_sg <= 1e-10:
                            is_pd = check_positive_dimensional(sys_j, z_cand)
                            singular_boxes_by_chart[j].append(
                                (np.maximum(dom_lo, z_cand - 1e-7), np.minimum(dom_hi, z_cand + 1e-7))
                            )
                            if not any(abs(lam_sg - prev[1]) <= 1e-7 for prev in singular_verified):
                                singular_verified.append((u_sg, lam_sg, res_sg, is_pd))

            # Phase B: Global Branch-and-Prune Sweep
            stack: list[tuple[np.ndarray, np.ndarray, int]] = [(dom_lo.copy(), dom_hi.copy(), 0)]

            while stack:
                if total_boxes >= self.max_boxes:
                    budget_hit = True
                    break

                pop_cnt = min(len(stack), self.batch_size)
                batch_items = [stack.pop() for _ in range(pop_cnt)]
                b_lo = np.array([it[0] for it in batch_items], dtype=np.float64)
                b_hi = np.array([it[1] for it in batch_items], dtype=np.float64)
                b_dep = np.array([it[2] for it in batch_items], dtype=np.int32)
                total_boxes += pop_cnt

                if perm_sym:
                    b_lo, b_hi, simp_ok = tighten_ordered_simplex_batch(b_lo, b_hi, zero_sum=zero_sum_mode)
                    if not np.all(simp_ok):
                        b_lo, b_hi, b_dep = b_lo[simp_ok], b_hi[simp_ok], b_dep[simp_ok]
                        if len(b_lo) == 0:
                            continue

                chart_outers = [r_rec for r_rec in certified_roots if r_rec["chart"] == j]
                if chart_outers:
                    uncov = np.ones(len(b_lo), dtype=bool)
                    for r_rec in chart_outers:
                        cov_here = np.all(b_lo >= r_rec["outer_lo"][None, :], axis=1) & np.all(
                            b_hi <= r_rec["outer_hi"][None, :], axis=1
                        )
                        uncov &= ~cov_here
                    if not np.all(uncov):
                        b_lo, b_hi, b_dep = b_lo[uncov], b_hi[uncov], b_dep[uncov]
                        if len(b_lo) == 0:
                            continue

                c_b, (Fc_lo, Fc_hi), (FB_lo, FB_hi), (JB_lo, JB_hi), Jc_mid = sys_j.eval_F_and_J_batch(b_lo, b_hi)
                excl = np.any((FB_lo > 0.0) | (FB_hi < 0.0), axis=1)
                surv = np.flatnonzero(~excl)
                if len(surv) == 0:
                    continue

                b_lo, b_hi, b_dep = b_lo[surv], b_hi[surv], b_dep[surv]
                c_b = c_b[surv]
                Fc_lo, Fc_hi = Fc_lo[surv], Fc_hi[surv]
                FB_lo, FB_hi = FB_lo[surv], FB_hi[surv]
                JB_lo, JB_hi = JB_lo[surv], JB_hi[surv]
                Jc_mid = Jc_mid[surv]
                old_widths = np.max(b_hi - b_lo, axis=1)

                extra_pieces: list[tuple[np.ndarray, np.ndarray, int]] = []
                if self.use_contractor:
                    B_s = len(b_lo)
                    C_batch = np.zeros((B_s, d, d), dtype=np.float64)
                    try:
                        C_batch = np.linalg.inv(Jc_mid)
                        bad_c = ~np.all(np.isfinite(C_batch), axis=(1, 2))
                        if np.any(bad_c):
                            C_batch[bad_c] = np.eye(d)
                    except np.linalg.LinAlgError:
                        for s_i in range(B_s):
                            try:
                                ci_inv = np.linalg.inv(Jc_mid[s_i])
                                C_batch[s_i] = ci_inv if np.all(np.isfinite(ci_inv)) else np.eye(d)
                            except np.linalg.LinAlgError:
                                C_batch[s_i] = np.eye(d)

                    new_lo, new_hi, alive_hs, splits_hs = hansen_sengupta_batch(
                        b_lo, b_hi, c_b, (Fc_lo, Fc_hi), (JB_lo, JB_hi), C_batch
                    )
                    for sp_lo, sp_hi in splits_hs:
                        extra_pieces.append((sp_lo, sp_hi, int(np.max(b_dep)) + 1))

                    keep_hs = np.flatnonzero(alive_hs)
                    if len(keep_hs) == 0 and not extra_pieces:
                        continue
                    b_lo, b_hi, b_dep = new_lo[keep_hs], new_hi[keep_hs], b_dep[keep_hs]
                    old_widths = old_widths[keep_hs]
                    Fc_mid_hs = 0.5 * (Fc_lo[keep_hs] + Fc_hi[keep_hs])
                    FB_abs_hs = np.maximum(np.abs(FB_lo[keep_hs]), np.abs(FB_hi[keep_hs]))
                    JB_abs_hs = np.maximum(np.abs(JB_lo[keep_hs]), np.abs(JB_hi[keep_hs]))
                    Jc_mid_hs = Jc_mid[keep_hs]
                else:
                    Fc_mid_hs = 0.5 * (Fc_lo + Fc_hi)
                    FB_abs_hs = np.maximum(np.abs(FB_lo), np.abs(FB_hi))
                    JB_abs_hs = np.maximum(np.abs(JB_lo), np.abs(JB_hi))
                    Jc_mid_hs = Jc_mid

                for s_i in range(len(b_lo)):
                    lo_s, hi_s, dep_s = b_lo[s_i], b_hi[s_i], int(b_dep[s_i])
                    if perm_sym:
                        lo_t, hi_t, ok_t = tighten_ordered_simplex_batch(
                            lo_s[None, :], hi_s[None, :], zero_sum=zero_sum_mode
                        )
                        if not ok_t[0]:
                            continue
                        lo_s, hi_s = lo_t[0], hi_t[0]

                    if any(
                        r_rec["chart"] == j
                        and bool(np.all(lo_s >= r_rec["outer_lo"]) and np.all(hi_s <= r_rec["outer_hi"]))
                        for r_rec in certified_roots
                    ):
                        continue

                    w_vec = hi_s - lo_s
                    max_w = float(np.max(w_vec))
                    res_mid = float(np.max(np.abs(Fc_mid_hs[s_i])))

                    if (res_mid <= 2e-2 * max(0.05, max_w) and max_w <= 0.12) or max_w <= 2e-3:
                        c_try = 0.5 * (lo_s + hi_s)
                        if self.use_newton_seeding:
                            z_pol, ok_pol, _ = polish_chart_root_float(sys_j, c_try, max_iter=7)
                            if ok_pol:
                                already_cov = any(
                                    r_rec["chart"] == j
                                    and bool(
                                        np.all(z_pol >= r_rec["outer_lo"])
                                        and np.all(z_pol <= r_rec["outer_hi"])
                                    )
                                    for r_rec in certified_roots
                                )
                                if not already_cov:
                                    cert_rec = certify_maximal_krawczyk_box(sys_j, z_pol)
                                    if cert_rec is not None:
                                        cert_rec["chart"] = j
                                        certified_roots.append(cert_rec)
                                        if bool(
                                            np.all(lo_s >= cert_rec["outer_lo"])
                                            and np.all(hi_s <= cert_rec["outer_hi"])
                                        ):
                                            continue
                            else:
                                # Try SVD Gauss-Newton polish to discover any new singular/pos-dim level!
                                z_sg = c_try.copy()
                                for _ in range(12):
                                    Fb_s, Jb_s = sys_j.eval_point_batch(z_sg[None, :])
                                    fs = Fb_s[0]
                                    if float(np.max(np.abs(fs))) <= 1e-13:
                                        break
                                    Us, svs, Vts = np.linalg.svd(Jb_s[0])
                                    kp = svs > 1e-10 * max(1.0, float(svs[0]))
                                    if not np.any(kp):
                                        break
                                    z_sg = z_sg - (Vts[kp].T * (1.0 / svs[kp])[None, :]) @ (Us[:, kp].T @ fs)
                                v_sg = chart_vec_to_ambient(n, j, z_sg, zero_sum_mode)
                                u_sg, lam_sg, res_sg = amb_eval.polish_unit_eigenvector(v_sg)
                                if res_sg <= 1e-10:
                                    j_best = 0 if (zero_sum_mode or perm_sym) else int(np.argmax(np.abs(u_sg)))
                                    cert_sg = None
                                    if j_best in chart_systems and abs(float(u_sg[j_best])) > 1e-12:
                                        v_b = u_sg / float(u_sg[j_best])
                                        if zero_sum_mode:
                                            z_b = v_b[1:-1]
                                        else:
                                            z_b = np.array([v_b[idx_c] for idx_c in range(n) if idx_c != j_best], dtype=np.float64)
                                        if perm_sym and not zero_sum_mode:
                                            z_b = np.sort(z_b)[::-1]
                                        cert_sg = certify_maximal_krawczyk_box(chart_systems[j_best], z_b)
                                    if cert_sg is not None:
                                        already_b = any(
                                            r_rec["chart"] == j_best
                                            and bool(
                                                np.all(cert_sg["center"] >= r_rec["outer_lo"])
                                                and np.all(cert_sg["center"] <= r_rec["outer_hi"])
                                            )
                                            for r_rec in certified_roots
                                        )
                                        if not already_b:
                                            cert_sg["chart"] = j_best
                                            certified_roots.append(cert_sg)
                                    elif not any(abs(lam_sg - prev[1]) <= 1e-7 for prev in singular_verified):
                                        is_pd = check_positive_dimensional(sys_j, z_sg)
                                        singular_verified.append((u_sg, lam_sg, res_sg, is_pd))
                        elif max_w <= 0.04:
                            enl_lo = np.minimum(pred(c_try - 2.0 * (c_try - lo_s)), c_try - 1e-14)
                            enl_hi = np.maximum(succ(c_try + 2.0 * (hi_s - c_try)), c_try + 1e-14)
                            c_e, Fc_e, _, JB_e, Jc_e = sys_j.eval_F_and_J_single(enl_lo, enl_hi)
                            try:
                                C_e = np.linalg.inv(Jc_e)
                                ok_e, K_e, _ = krawczyk_verify_single(enl_lo, enl_hi, c_e, Fc_e, JB_e, C_e)
                            except np.linalg.LinAlgError:
                                ok_e = False
                            if ok_e:
                                in_lo = np.maximum(enl_lo, K_e[0])
                                in_hi = np.minimum(enl_hi, K_e[1])
                                certified_roots.append(
                                    {
                                        "chart": j,
                                        "outer_lo": enl_lo,
                                        "outer_hi": enl_hi,
                                        "inner_lo": in_lo,
                                        "inner_hi": in_hi,
                                        "center": 0.5 * (in_lo + in_hi),
                                    }
                                )
                                continue

                    if max_w <= self.singular_box_tol:
                        singular_boxes_by_chart[j].append((lo_s, hi_s))
                        continue

                    # Proposition 4.3: Quadratic Rayleigh-quotient enclosure on singular/continuum boxes
                    if singular_verified and max_w <= 0.35:
                        sv_c = np.linalg.svd(Jc_mid_hs[s_i], compute_uv=False)
                        if len(sv_c) > 0 and float(sv_c[-1]) <= 8e-2 * max(1.0, float(sv_c[0])):
                            abs_z_min = np.where(
                                (lo_s <= 0.0) & (hi_s >= 0.0), 0.0, np.minimum(np.abs(lo_s), np.abs(hi_s))
                            )
                            if zero_sum_mode:
                                # Also include v_{n-1} = -1 - sum(w) in S_min
                                zn_lo = float(pred(-1.0 - float(succ(np.sum(hi_s)))))
                                zn_hi = float(succ(-1.0 - float(pred(np.sum(lo_s)))))
                                zn_min_abs = 0.0 if (zn_lo <= 0.0 <= zn_hi) else min(abs(zn_lo), abs(zn_hi))
                                S_min = float(
                                    pred(1.0 + float(pred(np.sum(abs_z_min * abs_z_min) + zn_min_abs * zn_min_abs)))
                                )
                                # Since ||Dz||_2 = sqrt(n - 1) and F_0 has ||F_0||_2 <= sqrt(n - 1)||F_red||_2,
                                # tighten via || (I - z z^T / S) F_0 ||_2 <= ||F_0||_2:
                                f_red_nrm = float(succ(math.sqrt(float(succ(np.sum(FB_abs_hs[s_i] ** 2))))))
                                f_last_abs = float(succ(np.sum(FB_abs_hs[s_i])))
                                F_full_nrm = float(succ(math.sqrt(float(succ(f_red_nrm ** 2 + f_last_abs ** 2)))))
                                h_full_nrm = float(
                                    succ(
                                        math.sqrt(
                                            float(succ(np.sum((0.5 * w_vec) ** 2) + (0.5 * float(np.sum(w_vec))) ** 2))
                                        )
                                    )
                                )
                                R_lam = float(succ((F_full_nrm * h_full_nrm) / float(pred(S_min ** (0.5 * m)))))
                            else:
                                S_min = float(pred(1.0 + float(pred(np.sum(abs_z_min * abs_z_min)))))
                                h_norm = float(succ(math.sqrt(float(succ(np.sum((0.5 * w_vec) ** 2))))))
                                F_norm = float(succ(math.sqrt(float(succ(np.sum(FB_abs_hs[s_i] ** 2))))))
                                R_lam = float(succ((F_norm * h_norm) / float(pred(S_min ** (0.5 * m)))))
                            if R_lam <= 0.5 * self.singular_eig_tol:
                                c_mid_pt = 0.5 * (lo_s + hi_s)
                                v_mid_pt = chart_vec_to_ambient(n, j, c_mid_pt, zero_sum_mode)
                                lam_c_lo, lam_c_hi = amb_eval.eval_rayleigh_iv_point(v_mid_pt)
                                box_lam_lo = float(pred(lam_c_lo - R_lam))
                                box_lam_hi = float(succ(lam_c_hi + R_lam))
                                matched_sing = any(
                                    (
                                        box_lam_lo >= sv_lam - self.singular_eig_tol
                                        and box_lam_hi <= sv_lam + self.singular_eig_tol
                                    )
                                    or (
                                        m % 2 == 1
                                        and box_lam_lo >= -sv_lam - self.singular_eig_tol
                                        and box_lam_hi <= -sv_lam + self.singular_eig_tol
                                    )
                                    for _, sv_lam, _, _ in singular_verified
                                )
                                if matched_sing:
                                    singular_boxes_by_chart[j].append((lo_s, hi_s))
                                    continue

                    if self.use_contractor and max_w <= 0.65 * float(old_widths[s_i]):
                        stack.append((lo_s, hi_s, dep_s))
                        continue

                    min_pos_w = float(np.min(w_vec[w_vec > 0.0])) if np.any(w_vec > 0.0) else 0.0
                    if (dep_s % 3 == 2) or (min_pos_w > 0.0 and max_w > 4.0 * min_pos_w):
                        split_dim = int(np.argmax(w_vec))
                    else:
                        smear = np.sum(JB_abs_hs[s_i], axis=0) * w_vec
                        split_dim = int(np.argmax(smear)) if float(np.max(smear)) > 0.0 else int(np.argmax(w_vec))

                    mid_val = 0.5 * (lo_s[split_dim] + hi_s[split_dim])
                    if mid_val <= lo_s[split_dim] or mid_val >= hi_s[split_dim]:
                        singular_boxes_by_chart[j].append((lo_s, hi_s))
                        continue

                    left_hi = hi_s.copy()
                    left_hi[split_dim] = mid_val
                    right_lo = lo_s.copy()
                    right_lo[split_dim] = mid_val
                    stack.append((right_lo, hi_s, dep_s + 1))
                    stack.append((lo_s, left_hi, dep_s + 1))

                for sp_lo, sp_hi, sp_dep in extra_pieces:
                    stack.append((sp_lo, sp_hi, sp_dep))

        classes_out = self._deduplicate_and_expand_roots(
            certified_roots=certified_roots,
            singular_boxes_by_chart=singular_boxes_by_chart,
            chart_systems=chart_systems,
            amb_eval=amb_eval,
            n=n,
            m=m,
            perm_sym=perm_sym,
            even_sym=even_sym,
            zero_sum_mode=zero_sum_mode,
            extra_kernel_classes=extra_kernel_classes,
        )

        has_singular = any(not c_item.certified_isolated for c_item in classes_out)
        if budget_hit:
            status = "BUDGET_EXCEEDED"
        elif has_singular:
            status = "COMPLETE_WITH_SINGULAR"
        else:
            status = "COMPLETE"

        return self._finalize_result(
            status=status,
            m=m,
            n=n,
            effective_n=(n - 1 if zero_sum_mode else n),
            classes=classes_out,
            boxes_processed=total_boxes,
            elapsed=time.perf_counter() - t0,
            used_tucker_rank=None,
            used_perm_sym=perm_sym,
            used_even_sym=even_sym,
        )

    def _deduplicate_and_expand_roots(
        self,
        certified_roots: list[dict[str, Any]],
        singular_boxes_by_chart: dict[int, list[tuple[np.ndarray, np.ndarray]]],
        chart_systems: dict[int, CompiledIntervalPolySystem],
        amb_eval: AmbientTensorEvaluator,
        n: int,
        m: int,
        perm_sym: bool,
        even_sym: bool,
        zero_sum_mode: bool,
        extra_kernel_classes: list[EigenpairClass],
    ) -> list[EigenpairClass]:
        num_r = len(certified_roots)
        parent = list(range(num_r))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        if not zero_sum_mode:
            for a in range(num_r):
                for b in range(a + 1, num_r):
                    if find(a) == find(b):
                        continue
                    ra, rb = certified_roots[a], certified_roots[b]
                    mapped_ab = map_inner_across_charts_iv(
                        n, ra["chart"], ra["inner_lo"], ra["inner_hi"], rb["chart"]
                    )
                    if mapped_ab is not None and bool(
                        np.all(mapped_ab[0] >= rb["outer_lo"]) and np.all(mapped_ab[1] <= rb["outer_hi"])
                    ):
                        union(a, b)
                        continue
                    mapped_ba = map_inner_across_charts_iv(
                        n, rb["chart"], rb["inner_lo"], rb["inner_hi"], ra["chart"]
                    )
                    if mapped_ba is not None and bool(
                        np.all(mapped_ba[0] >= ra["outer_lo"]) and np.all(mapped_ba[1] <= ra["outer_hi"])
                    ):
                        union(a, b)

        rep_idxs = sorted({find(i) for i in range(num_r)})
        proj_list = [
            projector_interval_single(
                n,
                certified_roots[idx]["chart"],
                certified_roots[idx]["inner_lo"],
                certified_roots[idx]["inner_hi"],
                zero_sum_mode=zero_sum_mode,
            )
            for idx in rep_idxs
        ]
        merged_reps: list[int] = []
        for pos_a, idx_a in enumerate(rep_idxs):
            if not any(not projectors_disjoint(proj_list[pos_a], proj_list[pos_b]) for pos_b in range(pos_a)):
                merged_reps.append(idx_a)

        raw_classes: list[EigenpairClass] = list(extra_kernel_classes)
        cert_unit_vecs: list[np.ndarray] = [c.unit_vector for c in extra_kernel_classes]

        for idx_r in merged_reps:
            r_rec = certified_roots[idx_r]
            j = r_rec["chart"]
            v_base = chart_vec_to_ambient(n, j, r_rec["center"], zero_sum_mode)
            enc_rad = float(0.5 * np.max(r_rec["inner_hi"] - r_rec["inner_lo"]))

            if perm_sym:
                if even_sym and not zero_sum_mode:
                    free_vars = [i for i in range(n) if i != j]
                    nz_free = [i for i in free_vars if abs(v_base[i]) > 1e-9]
                    sign_variants = []
                    for signs in itertools.product((1.0, -1.0), repeat=len(nz_free)):
                        v_s = v_base.copy()
                        for pos_nz, s_val in zip(nz_free, signs):
                            v_s[pos_nz] *= s_val
                        sign_variants.append(v_s)
                else:
                    sign_variants = [v_base]

                for v_var in sign_variants:
                    u, lam, res = amb_eval.polish_unit_eigenvector(v_var)
                    u_can = np.sort(u)[::-1]
                    u_neg_can = np.sort(-u)[::-1]
                    if any(
                        min(
                            float(np.max(np.abs(u_can - np.sort(prev.unit_vector)[::-1]))),
                            float(np.max(np.abs(u_neg_can - np.sort(prev.unit_vector)[::-1]))),
                        )
                        <= 1e-6
                        for prev in raw_classes
                    ):
                        continue
                    orb_sz = compute_perm_orbit_size_projective(u)
                    s_eigs = (lam,) if (m % 2 == 0 or abs(lam) <= 1e-12) else (abs(lam), -abs(lam))
                    raw_classes.append(
                        EigenpairClass(
                            lam,
                            s_eigs,
                            u_can if m % 2 == 0 else u,
                            res,
                            True,
                            positive_dimensional=False,
                            orbit_multiplicity=orb_sz,
                            enclosure_radius=enc_rad,
                        )
                    )
                    cert_unit_vecs.append(u)

            elif even_sym:
                free_vars = [i for i in range(n) if i != j]
                nz_free = [i for i in free_vars if abs(v_base[i]) > 1e-9]
                for signs in itertools.product((1.0, -1.0), repeat=len(nz_free)):
                    v_s = v_base.copy()
                    for pos_nz, s_val in zip(nz_free, signs):
                        v_s[pos_nz] *= s_val
                    u, lam, res = amb_eval.polish_unit_eigenvector(v_s)
                    if any(abs(float(u @ prev_u)) > 1.0 - 1e-7 for prev_u in cert_unit_vecs):
                        continue
                    s_eigs = (lam,) if (m % 2 == 0 or abs(lam) <= 1e-12) else (abs(lam), -abs(lam))
                    raw_classes.append(
                        EigenpairClass(lam, s_eigs, u, res, True, False, 1, enc_rad)
                    )
                    cert_unit_vecs.append(u)
            else:
                u, lam, res = amb_eval.polish_unit_eigenvector(v_base)
                if any(abs(float(u @ prev_u)) > 1.0 - 1e-7 for prev_u in cert_unit_vecs):
                    continue
                s_eigs = (lam,) if (m % 2 == 0 or abs(lam) <= 1e-12) else (abs(lam), -abs(lam))
                raw_classes.append(
                    EigenpairClass(lam, s_eigs, u, res, True, False, 1, enc_rad)
                )
                cert_unit_vecs.append(u)

        for j, s_boxes in singular_boxes_by_chart.items():
            if not s_boxes:
                continue
            ext_list = extract_singular_representatives(
                chart_systems[j], j, n, zero_sum_mode, amb_eval, s_boxes, cert_unit_vecs
            )
            for u_s, lam_s, res_s, is_pos_dim in ext_list:
                if perm_sym:
                    u_can = np.sort(u_s)[::-1]
                    u_neg_can = np.sort(-u_s)[::-1]
                    if any(
                        (
                            is_pos_dim
                            and prev.positive_dimensional
                            and abs(abs(lam_s) - abs(prev.eigenvalue)) <= 1e-5
                        )
                        or min(
                            float(np.max(np.abs(u_can - np.sort(prev.unit_vector)[::-1]))),
                            float(np.max(np.abs(u_neg_can - np.sort(prev.unit_vector)[::-1]))),
                        )
                        <= 1e-5
                        for prev in raw_classes
                    ):
                        continue
                    orb_sz = 1 if is_pos_dim else compute_perm_orbit_size_projective(u_s)
                    s_eigs = (lam_s,) if (m % 2 == 0 or abs(lam_s) <= 1e-12) else (abs(lam_s), -abs(lam_s))
                    raw_classes.append(
                        EigenpairClass(
                            lam_s, s_eigs, u_can if m % 2 == 0 else u_s, res_s, False, is_pos_dim, orb_sz
                        )
                    )
                    cert_unit_vecs.append(u_s)
                elif even_sym and not is_pos_dim:
                    nz_coords = [i for i in range(n) if abs(u_s[i]) > 1e-8]
                    other_nz = nz_coords[1:]
                    for signs in itertools.product((1.0, -1.0), repeat=len(other_nz)):
                        v_s = u_s.copy()
                        for idx_c, s_val in zip(other_nz, signs):
                            v_s[idx_c] *= s_val
                        u_p, lam_p, res_p = amb_eval.polish_unit_eigenvector(v_s)
                        if any(abs(float(u_p @ prev_u)) > 1.0 - 1e-5 for prev_u in cert_unit_vecs):
                            continue
                        s_eigs = (lam_p,) if (m % 2 == 0 or abs(lam_p) <= 1e-12) else (abs(lam_p), -abs(lam_p))
                        raw_classes.append(EigenpairClass(lam_p, s_eigs, u_p, res_p, False, False, 1))
                        cert_unit_vecs.append(u_p)
                else:
                    if is_pos_dim and any(
                        prev.positive_dimensional and abs(abs(lam_s) - abs(prev.eigenvalue)) <= 1e-5
                        for prev in raw_classes
                    ):
                        continue
                    if not is_pos_dim and any(
                        abs(float(u_s @ prev_u)) > 1.0 - 1e-5 for prev_u in cert_unit_vecs
                    ):
                        continue
                    s_eigs = (lam_s,) if (m % 2 == 0 or abs(lam_s) <= 1e-12) else (abs(lam_s), -abs(lam_s))
                    raw_classes.append(EigenpairClass(lam_s, s_eigs, u_s, res_s, False, is_pos_dim, 1))
                    cert_unit_vecs.append(u_s)

        raw_classes.sort(key=lambda c_it: c_it.eigenvalue, reverse=True)
        return raw_classes

    def _finalize_result(
        self,
        status: str,
        m: int,
        n: int,
        effective_n: int,
        classes: list[EigenpairClass],
        boxes_processed: int,
        elapsed: float,
        used_tucker_rank: int | None,
        used_perm_sym: bool,
        used_even_sym: bool,
    ) -> ZEigenResult:
        total_dirs = sum(c.orbit_multiplicity for c in classes)
        cert_dirs = sum(c.orbit_multiplicity for c in classes if c.certified_isolated)
        max_res = max((c.residual for c in classes), default=0.0)

        all_signed: list[float] = []
        for c in classes:
            for sv in c.signed_eigenvalues:
                val_clean = 0.0 if abs(sv) <= 1e-13 else float(sv)
                if not any(abs(val_clean - prev) <= self.eig_cluster_tol for prev in all_signed):
                    all_signed.append(val_clean)
        all_signed.sort(reverse=True)
        nonneg = [v for v in all_signed if v >= -1e-12]

        return ZEigenResult(
            status=status,
            m=m,
            n=n,
            effective_n=effective_n,
            num_projective_directions=total_dirs,
            num_certified_isolated=cert_dirs,
            num_distinct_eigenvalues=len(all_signed),
            distinct_eigenvalues=all_signed,
            nonneg_eigenvalues=nonneg,
            classes=classes,
            boxes_processed=boxes_processed,
            time_sec=elapsed,
            max_residual=max_res,
            used_tucker_rank=used_tucker_rank,
            used_perm_symmetry=used_perm_sym,
            used_even_symmetry=used_even_sym,
        )


def solve_all_real_zeigenpairs(
    poly: SymPoly | None = None,
    dense_A: np.ndarray | None = None,
    n: int | None = None,
    m: int | None = None,
    **kwargs: Any,
) -> ZEigenResult:
    if poly is None:
        assert dense_A is not None
        m = dense_A.ndim
        n = dense_A.shape[0]
        poly = poly_from_dense_tensor(dense_A)
    else:
        assert n is not None and m is not None
    solver = RealZEigenSolver(**kwargs)
    return solver.solve_poly(poly, n, m, dense_A=dense_A)
