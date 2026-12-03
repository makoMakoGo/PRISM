"""Outward-rounded IEEE-754 binary64 vectorized interval arithmetic and contractors.

Every elementary interval operation uses `np.nextafter(..., -np.inf)` and
`np.nextafter(..., +np.inf)` so that true real values are rigorously enclosed
under standard IEEE-754 round-to-nearest-even floating-point evaluation.
"""

from __future__ import annotations

import numpy as np

NEG_INF = -np.inf
POS_INF = np.inf


def pred(x: np.ndarray | float) -> np.ndarray:
    return np.nextafter(x, NEG_INF)


def succ(x: np.ndarray | float) -> np.ndarray:
    return np.nextafter(x, POS_INF)


def iv_add(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return pred(a[0] + b[0]), succ(a[1] + b[1])


def iv_sub(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return pred(a[0] - b[1]), succ(a[1] - b[0])


def iv_mul(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    lo = pred(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)))
    hi = succ(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4)))
    zero_mask = ((a[0] == 0.0) & (a[1] == 0.0)) | ((b[0] == 0.0) & (b[1] == 0.0))
    if np.any(zero_mask):
        lo = np.where(zero_mask, 0.0, lo)
        hi = np.where(zero_mask, 0.0, hi)
    return lo, hi


def iv_div_scalar_free(
    n_lo: np.ndarray, n_hi: np.ndarray, d_lo: np.ndarray, d_hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rigorous interval division when `0` is strictly outside `[d_lo, d_hi]`."""
    q1 = n_lo / d_lo
    q2 = n_lo / d_hi
    q3 = n_hi / d_lo
    q4 = n_hi / d_hi
    lo = pred(np.minimum(np.minimum(q1, q2), np.minimum(q3, q4)))
    hi = succ(np.maximum(np.maximum(q1, q2), np.maximum(q3, q4)))
    zero_num = (n_lo == 0.0) & (n_hi == 0.0)
    if np.any(zero_num):
        lo = np.where(zero_num, 0.0, lo)
        hi = np.where(zero_num, 0.0, hi)
    return lo, hi


def iv_pow(a: tuple[np.ndarray, np.ndarray], exp: int) -> tuple[np.ndarray, np.ndarray]:
    """Rigorous interval power `[a_lo, a_hi]^exp` without dependency inflation."""
    if exp == 0:
        ones = np.ones_like(a[0])
        return ones, ones
    if exp == 1:
        return a[0].copy(), a[1].copy()

    if exp % 2 == 0:
        spans_zero = (a[0] <= 0.0) & (a[1] >= 0.0)
        abs_lo = np.where(spans_zero, 0.0, np.minimum(np.abs(a[0]), np.abs(a[1])))
        abs_hi = np.maximum(np.abs(a[0]), np.abs(a[1]))
        res_lo = np.ones_like(abs_lo)
        res_hi = np.ones_like(abs_hi)
        b_lo = abs_lo
        b_hi = abs_hi
        e = exp
        while e > 0:
            if e & 1:
                res_lo = np.where(b_lo == 0.0, 0.0, pred(res_lo * b_lo))
                res_hi = np.where(b_hi == 0.0, 0.0, succ(res_hi * b_hi))
            e >>= 1
            if e > 0:
                b_lo = np.where(b_lo == 0.0, 0.0, pred(b_lo * b_lo))
                b_hi = np.where(b_hi == 0.0, 0.0, succ(b_hi * b_hi))
        return res_lo, res_hi
    else:
        def _odd_pow_bound(x: np.ndarray, is_lower: bool) -> np.ndarray:
            ax = np.abs(x)
            res_lo_abs = np.ones_like(ax)
            res_hi_abs = np.ones_like(ax)
            b_lo = ax
            b_hi = ax
            e = exp
            while e > 0:
                if e & 1:
                    res_lo_abs = np.where(b_lo == 0.0, 0.0, pred(res_lo_abs * b_lo))
                    res_hi_abs = np.where(b_hi == 0.0, 0.0, succ(res_hi_abs * b_hi))
                e >>= 1
                if e > 0:
                    b_lo = np.where(b_lo == 0.0, 0.0, pred(b_lo * b_lo))
                    b_hi = np.where(b_hi == 0.0, 0.0, succ(b_hi * b_hi))
            if is_lower:
                return np.where(x >= 0.0, res_lo_abs, -res_hi_abs)
            else:
                return np.where(x >= 0.0, res_hi_abs, -res_lo_abs)

        return _odd_pow_bound(a[0], True), _odd_pow_bound(a[1], False)


def iv_matvec(
    M: tuple[np.ndarray, np.ndarray],
    x: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Rigorous outward-rounded interval matrix-vector product.

    Supports `(d, d) @ (d,)` or batched `(B, d, d) @ (B, d)`.
    """
    m_lo, m_hi = M
    x_lo, x_hi = x
    if m_lo.ndim == 2:
        p1 = m_lo * x_lo[None, :]
        p2 = m_lo * x_hi[None, :]
        p3 = m_hi * x_lo[None, :]
        p4 = m_hi * x_hi[None, :]
        t_lo = pred(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)))
        t_hi = succ(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4)))
        zero_m = ((m_lo == 0.0) & (m_hi == 0.0)) | ((x_lo[None, :] == 0.0) & (x_hi[None, :] == 0.0))
        t_lo = np.where(zero_m, 0.0, t_lo)
        t_hi = np.where(zero_m, 0.0, t_hi)
        acc_lo = t_lo[:, 0].copy()
        acc_hi = t_hi[:, 0].copy()
        for k in range(1, m_lo.shape[1]):
            acc_lo = pred(acc_lo + t_lo[:, k])
            acc_hi = succ(acc_hi + t_hi[:, k])
        return acc_lo, acc_hi
    else:
        p1 = m_lo * x_lo[:, None, :]
        p2 = m_lo * x_hi[:, None, :]
        p3 = m_hi * x_lo[:, None, :]
        p4 = m_hi * x_hi[:, None, :]
        t_lo = pred(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)))
        t_hi = succ(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4)))
        zero_m = ((m_lo == 0.0) & (m_hi == 0.0)) | ((x_lo[:, None, :] == 0.0) & (x_hi[:, None, :] == 0.0))
        t_lo = np.where(zero_m, 0.0, t_lo)
        t_hi = np.where(zero_m, 0.0, t_hi)
        acc_lo = t_lo[:, :, 0].copy()
        acc_hi = t_hi[:, :, 0].copy()
        for k in range(1, m_lo.shape[2]):
            acc_lo = pred(acc_lo + t_lo[:, :, k])
            acc_hi = succ(acc_hi + t_hi[:, :, k])
        return acc_lo, acc_hi


def iv_premul_point_mat(
    C: np.ndarray,
    J: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Rigorous outward-rounded product `C @ [J_lo, J_hi]` for point matrix `C`.

    Supports `(d, d) @ (d, d)` or batched `(B, d, d) @ (B, d, d)`.
    """
    j_lo, j_hi = J
    if C.ndim == 2:
        c_exp = C[:, :, None]
        p1 = c_exp * j_lo[None, :, :]
        p2 = c_exp * j_hi[None, :, :]
        t_lo = pred(np.minimum(p1, p2))
        t_hi = succ(np.maximum(p1, p2))
        zero_m = (c_exp == 0.0) | ((j_lo[None, :, :] == 0.0) & (j_hi[None, :, :] == 0.0))
        t_lo = np.where(zero_m, 0.0, t_lo)
        t_hi = np.where(zero_m, 0.0, t_hi)
        acc_lo = t_lo[:, 0, :].copy()
        acc_hi = t_hi[:, 0, :].copy()
        for k in range(1, C.shape[1]):
            acc_lo = pred(acc_lo + t_lo[:, k, :])
            acc_hi = succ(acc_hi + t_hi[:, k, :])
        return acc_lo, acc_hi
    else:
        c_exp = C[:, :, :, None]
        p1 = c_exp * j_lo[:, None, :, :]
        p2 = c_exp * j_hi[:, None, :, :]
        t_lo = pred(np.minimum(p1, p2))
        t_hi = succ(np.maximum(p1, p2))
        zero_m = (c_exp == 0.0) | ((j_lo[:, None, :, :] == 0.0) & (j_hi[:, None, :, :] == 0.0))
        t_lo = np.where(zero_m, 0.0, t_lo)
        t_hi = np.where(zero_m, 0.0, t_hi)
        acc_lo = t_lo[:, :, 0, :].copy()
        acc_hi = t_hi[:, :, 0, :].copy()
        for k in range(1, C.shape[2]):
            acc_lo = pred(acc_lo + t_lo[:, :, k, :])
            acc_hi = succ(acc_hi + t_hi[:, :, k, :])
        return acc_lo, acc_hi


def krawczyk_verify_single(
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    c: np.ndarray,
    Fc_iv: tuple[np.ndarray, np.ndarray],
    JB_iv: tuple[np.ndarray, np.ndarray],
    C: np.ndarray,
) -> tuple[bool, tuple[np.ndarray, np.ndarray], float]:
    """Verify existence, uniqueness, and nonsingularity on `[z_lo, z_hi]` via Krawczyk."""
    d = len(z_lo)
    w = 0.5 * (z_hi - z_lo)
    if np.any(w <= 0.0):
        return False, (z_lo, z_hi), POS_INF

    CF_lo, CF_hi = iv_matvec((C, C), Fc_iv)
    M_lo, M_hi = iv_premul_point_mat(C, JB_iv)

    eye = np.eye(d, dtype=np.float64)
    R_lo = pred(eye - M_hi)
    R_hi = succ(eye - M_lo)

    dx_lo = pred(z_lo - c)
    dx_hi = succ(z_hi - c)
    Rdx_lo, Rdx_hi = iv_matvec((R_lo, R_hi), (dx_lo, dx_hi))

    K_lo = pred(pred(c - CF_hi) + Rdx_lo)
    K_hi = succ(succ(c - CF_lo) + Rdx_hi)

    R_abs = np.maximum(np.abs(R_lo), np.abs(R_hi))
    w_hi = succ(w)
    w_lo = pred(w)
    if np.any(w_lo <= 0.0):
        return False, (K_lo, K_hi), POS_INF

    row_sums = np.zeros(d, dtype=np.float64)
    for k in range(d):
        row_sums = succ(row_sums + succ(R_abs[:, k] * w_hi[k]))
    scaled_norms = succ(row_sums / w_lo)
    norm_w = float(np.max(scaled_norms))

    inside = bool(np.all(K_lo > z_lo) and np.all(K_hi < z_hi) and norm_w < 1.0)
    return inside, (K_lo, K_hi), norm_w


def hansen_sengupta_batch(
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    c: np.ndarray,
    Fc_iv: tuple[np.ndarray, np.ndarray],
    JB_iv: tuple[np.ndarray, np.ndarray],
    C: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Vectorized Gauss-Seidel / Hansen-Sengupta contractor across a batch `(B, d)`.

    Returns `(cur_lo, cur_hi, alive_mask, extra_split_boxes)`.
    Every zero in `[z_lo[b], z_hi[b]]` is rigorously contained in `[cur_lo[b], cur_hi[b]]`
    (if `alive_mask[b]` is True) union any secondary piece appended to `extra_split_boxes`.
    """
    B, d = z_lo.shape
    CF_lo, CF_hi = iv_matvec((C, C), Fc_iv)
    r_lo, r_hi = -CF_hi, -CF_lo
    M_lo, M_hi = iv_premul_point_mat(C, JB_iv)

    cur_lo = z_lo.copy()
    cur_hi = z_hi.copy()
    dx_lo = pred(cur_lo - c)
    dx_hi = succ(cur_hi - c)
    alive = np.ones(B, dtype=bool)
    extra_splits: list[tuple[np.ndarray, np.ndarray]] = []

    for i in range(d):
        if not np.any(alive):
            break

        # R_i = r_i - sum_{k != i} M_{i,k} * dx_k across all B boxes
        ri_lo = r_lo[:, i].copy()
        ri_hi = r_hi[:, i].copy()
        for k in range(d):
            if k == i:
                continue
            mik_lo = M_lo[:, i, k]
            mik_hi = M_hi[:, i, k]
            xk_lo = dx_lo[:, k]
            xk_hi = dx_hi[:, k]
            p1 = mik_lo * xk_lo
            p2 = mik_lo * xk_hi
            p3 = mik_hi * xk_lo
            p4 = mik_hi * xk_hi
            prod_lo = pred(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)))
            prod_hi = succ(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4)))
            z_mask = ((mik_lo == 0.0) & (mik_hi == 0.0)) | ((xk_lo == 0.0) & (xk_hi == 0.0))
            prod_lo = np.where(z_mask, 0.0, prod_lo)
            prod_hi = np.where(z_mask, 0.0, prod_hi)
            ri_lo = pred(ri_lo - prod_hi)
            ri_hi = succ(ri_hi - prod_lo)

        mii_lo = M_lo[:, i, i]
        mii_hi = M_hi[:, i, i]
        ci = c[:, i]

        nonzero_diag = alive & ((mii_lo > 0.0) | (mii_hi < 0.0))
        if np.any(nonzero_diag):
            idx = np.flatnonzero(nonzero_diag)
            q_lo, q_hi = iv_div_scalar_free(ri_lo[idx], ri_hi[idx], mii_lo[idx], mii_hi[idx])
            n_lo = np.maximum(cur_lo[idx, i], pred(ci[idx] + q_lo))
            n_hi = np.minimum(cur_hi[idx, i], succ(ci[idx] + q_hi))
            dead_sub = n_lo > n_hi
            alive[idx[dead_sub]] = False
            ok_sub = idx[~dead_sub]
            cur_lo[ok_sub, i] = n_lo[~dead_sub]
            cur_hi[ok_sub, i] = n_hi[~dead_sub]
            dx_lo[ok_sub, i] = pred(cur_lo[ok_sub, i] - ci[ok_sub])
            dx_hi[ok_sub, i] = succ(cur_hi[ok_sub, i] - ci[ok_sub])

        # Extended interval division when 0 in [mii_lo, mii_hi] and 0 not in [ri_lo, ri_hi]
        ext_mask = alive & (~nonzero_diag) & ((ri_lo > 0.0) | (ri_hi < 0.0))
        if np.any(ext_mask):
            for b in np.flatnonzero(ext_mask):
                ml, mh = float(mii_lo[b]), float(mii_hi[b])
                rl, rh = float(ri_lo[b]), float(ri_hi[b])
                cb = float(ci[b])
                if ml == 0.0 and mh == 0.0:
                    alive[b] = False
                    continue

                has_left, left_cap = False, NEG_INF
                has_right, right_cap = False, POS_INF
                if rl > 0.0:
                    if ml < 0.0:
                        has_left, left_cap = True, float(succ(cb + float(succ(rl / ml))))
                    if mh > 0.0:
                        has_right, right_cap = True, float(pred(cb + float(pred(rl / mh))))
                else:
                    if mh > 0.0:
                        has_left, left_cap = True, float(succ(cb + float(succ(rh / mh))))
                    if ml < 0.0:
                        has_right, right_cap = True, float(pred(cb + float(pred(rh / ml))))

                cl_i, ch_i = float(cur_lo[b, i]), float(cur_hi[b, i])
                v1 = has_left and cl_i <= min(ch_i, left_cap)
                v2 = has_right and max(cl_i, right_cap) <= ch_i
                if not v1 and not v2:
                    alive[b] = False
                elif v1 and not v2:
                    cur_hi[b, i] = min(ch_i, left_cap)
                    dx_hi[b, i] = float(succ(cur_hi[b, i] - cb))
                elif v2 and not v1:
                    cur_lo[b, i] = max(cl_i, right_cap)
                    dx_lo[b, i] = float(pred(cur_lo[b, i] - cb))
                else:
                    if left_cap < right_cap:
                        # Keep left piece in batch, emit right piece to extra_splits
                        right_lo = cur_lo[b].copy()
                        right_hi = cur_hi[b].copy()
                        right_lo[i] = max(cl_i, right_cap)
                        extra_splits.append((right_lo, right_hi))
                        cur_hi[b, i] = min(ch_i, left_cap)
                        dx_hi[b, i] = float(succ(cur_hi[b, i] - cb))

    return cur_lo, cur_hi, alive, extra_splits
