"""Polynomial and symmetric tensor representations with Rump midpoint-radius BLAS interval evaluators."""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np

from .interval_arith import iv_mul, iv_pow, pred, succ

IntervalPoly = list[tuple[float, float, tuple[int, ...]]]
SymPoly = list[tuple[float | int | Fraction, tuple[int, ...]]]

# IEEE-754 binary64 unit roundoff and smallest positive subnormal
_U64 = 2.0 ** (-53)
_ETA64 = 5.0e-324


def _gamma_bound(k: int) -> float:
    """Higham (2002) standard error constant gamma_k = (k * u) / (1 - k * u), inflated slightly for safety."""
    if k <= 0:
        return 0.0
    ku = (k + 1) * _U64
    return ku / (1.0 - 2.0 * ku)


def to_interval_coeff(c: float | int | Fraction) -> tuple[float, float]:
    if isinstance(c, Fraction):
        f = float(c)
        if Fraction(f) == c:
            return f, f
        lo, hi = f, f
        if Fraction(lo) > c:
            lo = float(pred(lo))
        if Fraction(hi) < c:
            hi = float(succ(hi))
        return lo, hi
    f = float(c)
    return f, f


def poly_from_dense_tensor(A: np.ndarray, tol: float = 0.0) -> SymPoly:
    """Convert a symmetric dense tensor `A` of shape `(n,)*m` into `SymPoly` for `A x^m`."""
    m = A.ndim
    n = A.shape[0]
    assert A.shape == (n,) * m
    fact_m = math.factorial(m)
    out: SymPoly = []
    for comb in itertools.combinations_with_replacement(range(n), m):
        val = float(A[comb])
        if abs(val) <= tol:
            continue
        alpha = [0] * n
        for idx in comb:
            alpha[idx] += 1
        multinom = fact_m
        for a_i in alpha:
            multinom //= math.factorial(a_i)
        out.append((val * multinom, tuple(alpha)))
    return out


def dense_tensor_from_poly(poly: SymPoly, n: int, m: int) -> np.ndarray:
    """Convert homogeneous `SymPoly` of degree `m` in `n` variables into dense `Sym^m(R^n)`."""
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
            A[perm] += entry_val
    return A


def poly_from_CallableTensor(entry_fn, n: int, m: int) -> tuple[np.ndarray, SymPoly]:
    """Build dense symmetric tensor `A` and `SymPoly` from `entry_fn(i1, ..., im)` (1-based indices)."""
    A = np.zeros((n,) * m, dtype=np.float64)
    fact_m = math.factorial(m)
    poly: SymPoly = []
    for comb in itertools.combinations_with_replacement(range(n), m):
        val = float(entry_fn(*(k + 1 for k in comb)))
        for p in set(itertools.permutations(comb)):
            A[p] = val
        if val != 0.0:
            alpha = [0] * n
            for idx in comb:
                alpha[idx] += 1
            multinom = fact_m
            for a_i in alpha:
                multinom //= math.factorial(a_i)
            poly.append((val * multinom, tuple(alpha)))
    return A, poly


def _iv_poly_partial(ipoly: IntervalPoly, var_idx: int) -> IntervalPoly:
    out: IntervalPoly = []
    for c_lo, c_hi, al in ipoly:
        e = al[var_idx]
        if e > 0:
            nal = list(al)
            nal[var_idx] = e - 1
            if c_lo == c_hi:
                p = c_lo * e
                lo = float(pred(p)) if (p / e != c_lo) else p
                hi = float(succ(p)) if (p / e != c_lo) else p
            else:
                lo = float(pred(c_lo * e))
                hi = float(succ(c_hi * e))
            out.append((lo, hi, tuple(nal)))
    return out


def _iv_poly_restrict_chart(ipoly: IntervalPoly, n: int, chart_idx: int) -> IntervalPoly:
    """Substitute `v_{chart_idx} = 1` and combine like monomials with outward rounding."""
    free_vars = [i for i in range(n) if i != chart_idx]
    acc: dict[tuple[int, ...], tuple[float, float]] = {}
    for c_lo, c_hi, al in ipoly:
        ral = tuple(al[i] for i in free_vars)
        if ral in acc:
            prev_lo, prev_hi = acc[ral]
            acc[ral] = (float(pred(prev_lo + c_lo)), float(succ(prev_hi + c_hi)))
        else:
            acc[ral] = (c_lo, c_hi)
    return [(lo, hi, ral) for ral, (lo, hi) in acc.items() if not (lo == 0.0 and hi == 0.0)]


def _iv_poly_mul_var(ipoly: IntervalPoly, pos_idx: int) -> IntervalPoly:
    out: IntervalPoly = []
    for c_lo, c_hi, al in ipoly:
        nal = list(al)
        nal[pos_idx] += 1
        out.append((c_lo, c_hi, tuple(nal)))
    return out


def _iv_poly_sub(p1: IntervalPoly, p2: IntervalPoly) -> IntervalPoly:
    acc: dict[tuple[int, ...], tuple[float, float]] = {}
    for c_lo, c_hi, al in p1:
        if al in acc:
            prev_lo, prev_hi = acc[al]
            acc[al] = (float(pred(prev_lo + c_lo)), float(succ(prev_hi + c_hi)))
        else:
            acc[al] = (c_lo, c_hi)
    for c_lo, c_hi, al in p2:
        nc_lo, nc_hi = -c_hi, -c_lo
        if al in acc:
            prev_lo, prev_hi = acc[al]
            acc[al] = (float(pred(prev_lo + nc_lo)), float(succ(prev_hi + nc_hi)))
        else:
            acc[al] = (nc_lo, nc_hi)
    return [(lo, hi, al) for al, (lo, hi) in acc.items() if not (lo == 0.0 and hi == 0.0)]


class CompiledIntervalPolySystem:
    """Vectorized point and Rump midpoint-radius BLAS interval evaluator for `F_j(z)` and `DF_j(z)`."""

    def __init__(self, F_polys: list[IntervalPoly], d: int):
        self.d = d
        self.F_polys = F_polys
        self.J_polys: list[list[IntervalPoly]] = [
            [_iv_poly_partial(F_i, k) for k in range(d)] for F_i in F_polys
        ]

        unique_monoms: dict[tuple[int, ...], int] = {}
        for p in F_polys:
            for _, _, al in p:
                if al not in unique_monoms:
                    unique_monoms[al] = len(unique_monoms)
        for row in self.J_polys:
            for p in row:
                for _, _, al in p:
                    if al not in unique_monoms:
                        unique_monoms[al] = len(unique_monoms)
        if not unique_monoms:
            unique_monoms[tuple([0] * d)] = 0

        self.num_monoms = len(unique_monoms)
        self.exps = np.array(list(unique_monoms.keys()), dtype=np.int32)  # (M, d)
        self.max_exp = int(np.max(self.exps)) if self.exps.size > 0 else 0
        self.gamma_M = _gamma_bound(self.num_monoms)

        # Group monomials by number of active variable factors (0, 1, 2, 3, >=4) for vectorized evaluation!
        self.deg0_idx: list[int] = []
        self.deg1_data: list[tuple[int, int, int]] = []
        self.deg2_data: list[tuple[int, int, int, int, int]] = []
        self.deg_hi_factors: list[tuple[int, list[tuple[int, int]]]] = []
        for m_idx in range(self.num_monoms):
            facs = [(v, int(self.exps[m_idx, v])) for v in range(d) if self.exps[m_idx, v] > 0]
            if len(facs) == 0:
                self.deg0_idx.append(m_idx)
            elif len(facs) == 1:
                self.deg1_data.append((m_idx, facs[0][0], facs[0][1]))
            elif len(facs) == 2:
                self.deg2_data.append((m_idx, facs[0][0], facs[0][1], facs[1][0], facs[1][1]))
            else:
                self.deg_hi_factors.append((m_idx, facs))

        if self.deg1_data:
            self._d1_m = np.array([x[0] for x in self.deg1_data], dtype=np.int32)
            self._d1_v = np.array([x[1] for x in self.deg1_data], dtype=np.int32)
            self._d1_e = np.array([x[2] for x in self.deg1_data], dtype=np.int32)
        if self.deg2_data:
            self._d2_m = np.array([x[0] for x in self.deg2_data], dtype=np.int32)
            self._d2_v1 = np.array([x[1] for x in self.deg2_data], dtype=np.int32)
            self._d2_e1 = np.array([x[2] for x in self.deg2_data], dtype=np.int32)
            self._d2_v2 = np.array([x[3] for x in self.deg2_data], dtype=np.int32)
            self._d2_e2 = np.array([x[4] for x in self.deg2_data], dtype=np.int32)

        # Combined `(d + d*d, M)` midpoint-radius coefficient matrices so ONE BLAS `@` computes F and DF!
        total_rows = d + d * d
        C_lo = np.zeros((total_rows, self.num_monoms), dtype=np.float64)
        C_hi = np.zeros((total_rows, self.num_monoms), dtype=np.float64)
        for i, p in enumerate(F_polys):
            for c_lo, c_hi, al in p:
                m_i = unique_monoms[al]
                C_lo[i, m_i] = c_lo
                C_hi[i, m_i] = c_hi
        for i in range(d):
            for k in range(d):
                row_idx = d + i * d + k
                for c_lo, c_hi, al in self.J_polys[i][k]:
                    m_i = unique_monoms[al]
                    C_lo[row_idx, m_i] = c_lo
                    C_hi[row_idx, m_i] = c_hi

        self.FJ_mid = 0.5 * (C_lo + C_hi)
        self.FJ_abs_mid = np.abs(self.FJ_mid)
        self.FJ_rad = np.maximum(self.FJ_mid - C_lo, C_hi - self.FJ_mid)
        self.has_coeff_rad = bool(np.any(self.FJ_rad > 0.0))

        self.F_c_mid = self.FJ_mid[:d, :]
        self.J_c_mid = self.FJ_mid[d:, :].reshape(d, d, self.num_monoms)

    def eval_point_batch(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fast floating-point evaluation of `F(Z)` `(B, d)` and `DF(Z)` `(B, d, d)`."""
        B = Z.shape[0]
        if self.max_exp == 0 or self.d == 0:
            monoms = np.ones((self.num_monoms, B), dtype=np.float64)
        else:
            Z_pows = np.ones((self.d, self.max_exp + 1, B), dtype=np.float64)
            Z_T = Z.T
            Z_pows[:, 1, :] = Z_T
            for e in range(2, self.max_exp + 1):
                Z_pows[:, e, :] = Z_pows[:, e - 1, :] * Z_T
            monoms = np.ones((self.num_monoms, B), dtype=np.float64)
            if self.deg1_data:
                monoms[self._d1_m, :] = Z_pows[self._d1_v, self._d1_e, :]
            if self.deg2_data:
                monoms[self._d2_m, :] = (
                    Z_pows[self._d2_v1, self._d2_e1, :] * Z_pows[self._d2_v2, self._d2_e2, :]
                )
            for m_idx, facs in self.deg_hi_factors:
                prod = Z_pows[facs[0][0], facs[0][1], :].copy()
                for vk, ek in facs[1:]:
                    prod *= Z_pows[vk, ek, :]
                monoms[m_idx, :] = prod

        FJ = self.FJ_mid @ monoms  # (d + d*d, B)
        F_val = FJ[: self.d, :].T
        J_val = FJ[self.d :, :].T.reshape(B, self.d, self.d)
        return F_val, J_val

    def _eval_monoms_iv_batch(self, z_lo: np.ndarray, z_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized outward-rounded monomial intervals `(M, B)` on `(B, d)` boxes."""
        B = z_lo.shape[0]
        p_lo = np.ones((self.d, self.max_exp + 1, B), dtype=np.float64)
        p_hi = np.ones((self.d, self.max_exp + 1, B), dtype=np.float64)
        p_lo[:, 1, :] = z_lo.T
        p_hi[:, 1, :] = z_hi.T

        if self.max_exp >= 2:
            # e = 2: exact interval square
            xl, xh = z_lo.T, z_hi.T
            spans0 = (xl <= 0.0) & (xh >= 0.0)
            alo = np.where(spans0, 0.0, np.minimum(np.abs(xl), np.abs(xh)))
            ahi = np.maximum(np.abs(xl), np.abs(xh))
            p_lo[:, 2, :] = np.where(alo == 0.0, 0.0, pred(alo * alo))
            p_hi[:, 2, :] = np.where(ahi == 0.0, 0.0, succ(ahi * ahi))

        if self.max_exp >= 3:
            # e = 3: monotone x^3 = x * x^2
            xl, xh = z_lo.T, z_hi.T
            axl, axh = np.abs(xl), np.abs(xh)
            l2_lo = np.where(axl == 0.0, 0.0, pred(axl * axl))
            l2_hi = np.where(axl == 0.0, 0.0, succ(axl * axl))
            h2_lo = np.where(axh == 0.0, 0.0, pred(axh * axh))
            h2_hi = np.where(axh == 0.0, 0.0, succ(axh * axh))
            p_lo[:, 3, :] = np.where(
                xl == 0.0, 0.0, np.where(xl > 0.0, pred(axl * l2_lo), -succ(axl * l2_hi))
            )
            p_hi[:, 3, :] = np.where(
                xh == 0.0, 0.0, np.where(xh > 0.0, succ(axh * h2_hi), -pred(axh * h2_lo))
            )

        for e in range(4, self.max_exp + 1):
            for v in range(self.d):
                lo_e, hi_e = iv_pow((z_lo[:, v], z_hi[:, v]), e)
                p_lo[v, e, :] = lo_e
                p_hi[v, e, :] = hi_e

        m_lo = np.ones((self.num_monoms, B), dtype=np.float64)
        m_hi = np.ones((self.num_monoms, B), dtype=np.float64)
        if self.deg1_data:
            m_lo[self._d1_m, :] = p_lo[self._d1_v, self._d1_e, :]
            m_hi[self._d1_m, :] = p_hi[self._d1_v, self._d1_e, :]
        if self.deg2_data:
            lo2, hi2 = iv_mul(
                (p_lo[self._d2_v1, self._d2_e1, :], p_hi[self._d2_v1, self._d2_e1, :]),
                (p_lo[self._d2_v2, self._d2_e2, :], p_hi[self._d2_v2, self._d2_e2, :]),
            )
            m_lo[self._d2_m, :] = lo2
            m_hi[self._d2_m, :] = hi2
        for m_idx, facs in self.deg_hi_factors:
            cur_lo = p_lo[facs[0][0], facs[0][1], :].copy()
            cur_hi = p_hi[facs[0][0], facs[0][1], :].copy()
            for vk, ek in facs[1:]:
                cur_lo, cur_hi = iv_mul((cur_lo, cur_hi), (p_lo[vk, ek, :], p_hi[vk, ek, :]))
            m_lo[m_idx, :] = cur_lo
            m_hi[m_idx, :] = cur_hi

        return m_lo, m_hi

    def _rump_blas_interval_mm(
        self, X_lo: np.ndarray, X_hi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rump (1999) + Higham (2002) outward-rounded interval matrix product `FJ_iv @ [X_lo, X_hi]`."""
        X_mid = 0.5 * (X_lo + X_hi)
        X_rad = np.maximum(X_mid - X_lo, X_hi - X_mid)
        X_abs_mid = np.abs(X_mid)

        Y_mid = self.FJ_mid @ X_mid  # (R, B)
        # Rigorous rounding + interval radius bound
        g = self.gamma_M
        rad = (1.0 + 2.0 * g) * (self.FJ_abs_mid @ X_rad) + g * (self.FJ_abs_mid @ X_abs_mid)
        if self.has_coeff_rad:
            rad += (1.0 + 2.0 * g) * (self.FJ_rad @ (X_abs_mid + X_rad))
        rad += (self.num_monoms + 2) * _ETA64

        Y_lo = pred(Y_mid - rad)
        Y_hi = succ(Y_mid + rad)
        return Y_lo, Y_hi, Y_mid

    def eval_F_and_J_batch(
        self, z_lo: np.ndarray, z_hi: np.ndarray
    ) -> tuple[
        np.ndarray,
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        np.ndarray,
    ]:
        """Batched rigorous interval evaluation on `(B, d)` boxes via Rump BLAS + centered form."""
        B = z_lo.shape[0]
        d = self.d
        c = np.minimum(np.maximum(0.5 * (z_lo + z_hi), z_lo), z_hi)

        mc_lo, mc_hi = self._eval_monoms_iv_batch(c, c)
        FJc_lo, FJc_hi, FJc_mid = self._rump_blas_interval_mm(mc_lo, mc_hi)
        Fc_lo = FJc_lo[:d, :].T
        Fc_hi = FJc_hi[:d, :].T
        Jc_mid = FJc_mid[d:, :].T.reshape(B, d, d)

        mB_lo, mB_hi = self._eval_monoms_iv_batch(z_lo, z_hi)
        FJB_lo, FJB_hi, _ = self._rump_blas_interval_mm(mB_lo, mB_hi)
        Fn_lo = FJB_lo[:d, :].T
        Fn_hi = FJB_hi[:d, :].T
        JB_lo = FJB_lo[d:, :].T.reshape(B, d, d)
        JB_hi = FJB_hi[d:, :].T.reshape(B, d, d)

        # Centered mean-value form: Fc + JB @ (z - c)
        dx_lo = pred(z_lo - c)
        dx_hi = succ(z_hi - c)
        Fmv_lo = Fc_lo.copy()
        Fmv_hi = Fc_hi.copy()
        for k in range(d):
            jik_lo = JB_lo[:, :, k]
            jik_hi = JB_hi[:, :, k]
            xk_lo = dx_lo[:, k : k + 1]
            xk_hi = dx_hi[:, k : k + 1]
            p1 = jik_lo * xk_lo
            p2 = jik_lo * xk_hi
            p3 = jik_hi * xk_lo
            p4 = jik_hi * xk_hi
            prod_lo = pred(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)))
            prod_hi = succ(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4)))
            z_m = ((jik_lo == 0.0) & (jik_hi == 0.0)) | ((xk_lo == 0.0) & (xk_hi == 0.0))
            prod_lo = np.where(z_m, 0.0, prod_lo)
            prod_hi = np.where(z_m, 0.0, prod_hi)
            Fmv_lo = pred(Fmv_lo + prod_lo)
            Fmv_hi = succ(Fmv_hi + prod_hi)

        FB_lo = np.maximum(Fn_lo, Fmv_lo)
        FB_hi = np.minimum(Fn_hi, Fmv_hi)
        return c, (Fc_lo, Fc_hi), (FB_lo, FB_hi), (JB_lo, JB_hi), Jc_mid

    def eval_F_and_J_single(
        self, z_lo: np.ndarray, z_hi: np.ndarray
    ) -> tuple[
        np.ndarray,
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        np.ndarray,
    ]:
        c, (Fc_lo, Fc_hi), (FB_lo, FB_hi), (JB_lo, JB_hi), Jc = self.eval_F_and_J_batch(
            z_lo[None, :], z_hi[None, :]
        )
        return c[0], (Fc_lo[0], Fc_hi[0]), (FB_lo[0], FB_hi[0]), (JB_lo[0], JB_hi[0]), Jc[0]


def build_z_chart_system(poly_A: SymPoly, n: int, chart_idx: int) -> CompiledIntervalPolySystem:
    """Build the `(n-1) x (n-1)` projective Z-eigenpair system on chart `v_{chart_idx} = 1`:

        `F_{j,i}(z) = dP/dv_i(v) - v_i dP/dv_j(v) = m [ (A v^{m-1})_i - v_i (A v^{m-1})_j ] = 0`.
    """
    d = n - 1
    free_vars = [i for i in range(n) if i != chart_idx]
    ipoly_A: IntervalPoly = [(*to_interval_coeff(c), al) for c, al in poly_A]
    dP_j = _iv_poly_restrict_chart(_iv_poly_partial(ipoly_A, chart_idx), n, chart_idx)
    F_polys: list[IntervalPoly] = []
    for a_pos, a_var in enumerate(free_vars):
        dP_a = _iv_poly_restrict_chart(_iv_poly_partial(ipoly_A, a_var), n, chart_idx)
        sub_term = _iv_poly_mul_var(dP_j, a_pos)
        F_polys.append(_iv_poly_sub(dP_a, sub_term))
    return CompiledIntervalPolySystem(F_polys, d)


def _subst_last_var_zero_sum(ipoly: IntervalPoly, d_new: int) -> IntervalPoly:
    """Substitute `z_{d_new} = -1 - z_0 - ... - z_{d_new - 1}` into an `IntervalPoly` over `d_new + 1` vars."""
    # Expand (-1)^{c_0} * (-1)^{c_1+...+c_{d_new}}? Since z_last = -(1 + z_0 + ... + z_{d_new-1}),
    # (z_last)^q = (-1)^q * sum_{|beta| <= q} (q! / ((q - |beta|)! beta_0! ...)) z^beta
    acc: dict[tuple[int, ...], tuple[float, float]] = {}
    for c_lo, c_hi, al in ipoly:
        q = al[d_new]
        base_al = al[:d_new]
        if q == 0:
            if base_al in acc:
                pl, ph = acc[base_al]
                acc[base_al] = (float(pred(pl + c_lo)), float(succ(ph + c_hi)))
            else:
                acc[base_al] = (c_lo, c_hi)
            continue

        # Enumerate compositions of q into (d_new + 1) parts: (k_const, b_0, ..., b_{d_new-1})
        fact_q = math.factorial(q)
        sgn = -1.0 if (q % 2 == 1) else 1.0
        for comb in itertools.combinations_with_replacement(range(d_new + 1), q):
            counts = [0] * (d_new + 1)
            for idx_c in comb:
                counts[idx_c] += 1
            mult = fact_q
            for cnt in counts:
                mult //= math.factorial(cnt)
            factor = sgn * float(mult)
            p1, p2 = c_lo * factor, c_hi * factor
            tl = float(pred(min(p1, p2)))
            th = float(succ(max(p1, p2)))
            nal = tuple(base_al[k] + counts[k + 1] for k in range(d_new))
            if nal in acc:
                pl, ph = acc[nal]
                acc[nal] = (float(pred(pl + tl)), float(succ(ph + th)))
            else:
                acc[nal] = (tl, th)

    return [(lo, hi, nal) for nal, (lo, hi) in acc.items() if not (lo == 0.0 and hi == 0.0)]


def build_zero_sum_simplex_system(poly_A: SymPoly, n: int) -> CompiledIntervalPolySystem:
    """Build the `(n-2) x (n-2)` system on `v_0 = 1, v_{n-1} = -1 - sum_{k=1}^{n-2} v_k` when `A 1^{m-1} = 0`."""
    assert n >= 3
    d_full = n - 1
    d_red = n - 2
    ipoly_A: IntervalPoly = [(*to_interval_coeff(c), al) for c, al in poly_A]
    dP_0 = _iv_poly_restrict_chart(_iv_poly_partial(ipoly_A, 0), n, 0)
    F_red: list[IntervalPoly] = []
    for a_pos in range(d_red):
        a_var = a_pos + 1
        dP_a = _iv_poly_restrict_chart(_iv_poly_partial(ipoly_A, a_var), n, 0)
        F_full_a = _iv_poly_sub(dP_a, _iv_poly_mul_var(dP_0, a_pos))
        F_red.append(_subst_last_var_zero_sum(F_full_a, d_red))
    return CompiledIntervalPolySystem(F_red, d_red)
