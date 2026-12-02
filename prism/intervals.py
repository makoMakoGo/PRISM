"""Exact rational interval arithmetic and Krawczyk verification primitives."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Callable

import numpy as np

Interval = tuple[Fraction, Fraction]
EvalSystemFn = Callable[[list[Interval]], tuple[list[Interval], list[list[Interval]]]]


def iv_const(c: Fraction | int) -> Interval:
    f = Fraction(c)
    return (f, f)


def iv_add(a: Interval, b: Interval) -> Interval:
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a: Interval, b: Interval) -> Interval:
    return (a[0] - b[1], a[1] - b[0])


def iv_mul(a: Interval, b: Interval) -> Interval:
    p1, p2, p3, p4 = a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]
    return (min(p1, p2, p3, p4), max(p1, p2, p3, p4))


def iv_pow(a: Interval, k: int) -> Interval:
    if k == 0:
        return (Fraction(1), Fraction(1))
    if k == 1:
        return a
    if k % 2 == 0:
        if a[0] <= 0 <= a[1]:
            return (Fraction(0), max(a[0] ** k, a[1] ** k))
        p1, p2 = a[0] ** k, a[1] ** k
        return (min(p1, p2), max(p1, p2))
    return (a[0] ** k, a[1] ** k)


def iv_div(a: Interval, b: Interval) -> Interval:
    if b[0] <= 0 <= b[1]:
        raise ZeroDivisionError("Interval division by an interval containing 0.")
    return iv_mul(a, (Fraction(1) / b[1], Fraction(1) / b[0]))


def iv_contains_zero(a: Interval) -> bool:
    return a[0] <= 0 <= a[1]


def iv_disjoint(a: Interval, b: Interval) -> bool:
    return a[1] < b[0] or b[1] < a[0]


def rat_round_outward(iv: Interval, denom: int = 10**12) -> Interval:
    """Outward directed rounding to bound rational denominator growth soundly."""
    lo = Fraction(math.floor(iv[0] * denom), denom)
    hi = Fraction(math.ceil(iv[1] * denom), denom)
    return (lo, hi)


def rat_ceil_sqrt(q: Fraction, denom: int = 10**9) -> Fraction:
    """Guaranteed rational upper bound >= sqrt(q) for q >= 0."""
    if q <= 0:
        return Fraction(0)
    cand = Fraction(int(math.ceil(math.sqrt(float(q)) * denom)), denom)
    while cand * cand < q:
        cand += Fraction(1, denom)
    return cand


def rat_floor_sqrt(q: Fraction, denom: int = 10**9) -> Fraction:
    """Guaranteed rational lower bound <= sqrt(q) for q >= 0."""
    if q <= 0:
        return Fraction(0)
    cand = Fraction(int(math.floor(math.sqrt(float(q)) * denom)), denom)
    while cand * cand > q:
        cand -= Fraction(1, denom)
    return cand


def box_in_box(inner: list[Interval], outer: list[Interval]) -> bool:
    return all(o[0] <= i[0] and i[1] <= o[1] for i, o in zip(inner, outer))


def boxes_disjoint(b1: list[Interval], b2: list[Interval]) -> bool:
    return any(iv_disjoint(a, b) for a, b in zip(b1, b2))


def enlarge_box(bx: list[Interval], factor: Fraction = Fraction(2)) -> list[Interval]:
    out: list[Interval] = []
    for lo, hi in bx:
        c = (lo + hi) / 2
        r = (hi - lo) / 2
        out.append((c - factor * r, c + factor * r))
    return out


def invert_rational_matrix(A: list[list[Fraction]]) -> list[list[Fraction]] | None:
    """Exact Gauss-Jordan matrix inversion over Q; returns None if singular."""
    d = len(A)
    aug = [
        [Fraction(A[i][j]) for j in range(d)]
        + [Fraction(1 if i == j else 0) for j in range(d)]
        for i in range(d)
    ]
    for col in range(d):
        piv = next((row for row in range(col, d) if aug[row][col] != 0), None)
        if piv is None:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        piv_val = aug[col][col]
        for j in range(2 * d):
            aug[col][j] /= piv_val
        for row in range(d):
            if row != col and aug[row][col] != 0:
                fac = aug[row][col]
                for j in range(2 * d):
                    aug[row][j] -= fac * aug[col][j]
    return [row[d:] for row in aug]


def krawczyk_step(
    eval_fn: EvalSystemFn,
    bx: list[Interval],
) -> tuple[bool, list[Interval] | None, Fraction]:
    """Evaluate interval Krawczyk operator on bx.

    Returns (certified_unique, K(bx), max_inf_norm_of_I_minus_CJ).
    """
    d = len(bx)
    centers = [(iv[0] + iv[1]) / 2 for iv in bx]
    pt_bx = [(c, c) for c in centers]
    Fc, Jc_iv = eval_fn(pt_bx)
    Jc_mid = [[(Jc_iv[i][j][0] + Jc_iv[i][j][1]) / 2 for j in range(d)] for i in range(d)]

    try:
        J_flt = np.array([[float(x) for x in row] for row in Jc_mid], dtype=float)
        if abs(np.linalg.det(J_flt)) < 1e-13:
            return (False, None, Fraction(1))
        C_flt = np.linalg.inv(J_flt)
        C = [[Fraction(C_flt[i, j]).limit_denominator(10**9) for j in range(d)] for i in range(d)]
    except np.linalg.LinAlgError:
        C_exact = invert_rational_matrix(Jc_mid)
        if C_exact is None:
            return (False, None, Fraction(1))
        C = C_exact

    _, JB = eval_fn(bx)

    M: list[list[Interval]] = [[(Fraction(0), Fraction(0))] * d for _ in range(d)]
    max_row_sum = Fraction(0)
    for i in range(d):
        row_sum = Fraction(0)
        for j in range(d):
            s = (Fraction(0), Fraction(0))
            for l in range(d):
                if C[i][l] != 0:
                    s = iv_add(s, iv_mul((C[i][l], C[i][l]), JB[l][j]))
            ident = Fraction(1) if i == j else Fraction(0)
            m_ij = iv_sub((ident, ident), s)
            M[i][j] = m_ij
            row_sum += max(abs(m_ij[0]), abs(m_ij[1]))
        if row_sum > max_row_sum:
            max_row_sum = row_sum

    if max_row_sum >= 1:
        return (False, None, max_row_sum)

    dx = [(bx[i][0] - centers[i], bx[i][1] - centers[i]) for i in range(d)]
    K_bx: list[Interval] = []
    strictly_inside = True
    for i in range(d):
        cf = (Fraction(0), Fraction(0))
        md = (Fraction(0), Fraction(0))
        for l in range(d):
            if C[i][l] != 0:
                cf = iv_add(cf, iv_mul((C[i][l], C[i][l]), Fc[l]))
            md = iv_add(md, iv_mul(M[i][l], dx[l]))
        k_i = rat_round_outward(iv_add(iv_sub((centers[i], centers[i]), cf), md), 10**12)
        K_bx.append(k_i)
        if not (bx[i][0] < k_i[0] and k_i[1] < bx[i][1]):
            strictly_inside = False

    return (strictly_inside, K_bx, max_row_sum)


def shrink_inner_box(eval_fn: EvalSystemFn, outer_bx: list[Interval], steps: int = 5) -> list[Interval]:
    curr = outer_bx
    for _ in range(steps):
        ok, k_bx, _ = krawczyk_step(eval_fn, curr)
        if not ok or k_bx is None:
            break
        curr = [(max(curr[i][0], k_bx[i][0]), min(curr[i][1], k_bx[i][1])) for i in range(len(curr))]
    return curr
