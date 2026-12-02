"""Dimension-free implicit fiber reduction, uniform perturbation certificates, and high-dim solver."""

from __future__ import annotations

import hashlib
import math
import time
from fractions import Fraction
from typing import Any

import numpy as np

from .intervals import (
    EvalSystemFn,
    Interval,
    box_in_box,
    boxes_disjoint,
    enlarge_box,
    iv_add,
    iv_contains_zero,
    iv_mul,
    iv_pow,
    iv_sub,
    krawczyk_step,
    rat_ceil_sqrt,
    rat_floor_sqrt,
)


def make_family_evaluator(
    c: Fraction, eps: Fraction, tightened: bool = True
) -> tuple[Fraction, EvalSystemFn]:
    """Interval evaluator for R_0(z) + [-e_0, e_0] and DR_0(z) + [-e_1, e_1] on [-B_*, B_*]^2."""
    B_star = (1 + 3 * c + 3 * eps) / (1 - 3 * eps)
    r_f = (3 * eps) / (1 - 3 * eps)
    if tightened:
        L_w = (6 * eps) / ((1 - 3 * eps) ** 3)
        L_z = (12 * eps) / ((1 - 3 * eps) ** 2)
        d_f_global = L_z / (1 - L_w)
    else:
        L_f = (12 * eps) / ((1 - 3 * eps) ** 2)
        L_w = L_f
        L_z = L_f
        d_f_global = L_f / (1 - L_f)

    def eval_fn(bx: list[Interval]) -> tuple[list[Interval], list[list[Interval]]]:
        z1, z2 = bx
        m1 = max(abs(z1[0]), abs(z1[1]))
        m2 = max(abs(z2[0]), abs(z2[1]))
        B_up = rat_ceil_sqrt(m1 * m1 + m2 * m2, 10**8)
        U = 1 + B_up * B_up + r_f * r_f

        if tightened:
            l1 = Fraction(0) if z1[0] <= 0 <= z1[1] else min(abs(z1[0]), abs(z1[1]))
            l2 = Fraction(0) if z2[0] <= 0 <= z2[1] else min(abs(z2[0]), abs(z2[1]))
            S_lo_sqrt = rat_floor_sqrt(1 + l1 * l1 + l2 * l2, 10**8)
            d_loc = (L_z / S_lo_sqrt) / (1 - L_w / S_lo_sqrt)
            sqrt_U = rat_ceil_sqrt(U, 10**8)
            sqrt_1B2 = rat_ceil_sqrt(1 + B_up * B_up, 10**8)
            sqrt_1d2 = rat_ceil_sqrt(1 + d_loc * d_loc, 10**8)
            e0 = r_f * r_f * B_up + 3 * eps * U * sqrt_1B2
            e1 = r_f * r_f + 2 * r_f * B_up * d_loc + 6 * eps * sqrt_U * sqrt_1d2 * sqrt_1B2 + 3 * eps * U
        else:
            e0 = r_f * r_f * B_up + 3 * eps * U * (1 + B_up)
            e1 = (
                r_f * r_f
                + 2 * r_f * B_up * d_f_global
                + 6 * eps * (1 + B_up + r_f) * (1 + d_f_global) * (1 + B_up)
                + 3 * eps * U
            )

        e0 = Fraction(math.ceil(e0 * 10**12), 10**12)
        e1 = Fraction(math.ceil(e1 * 10**12), 10**12)

        z1_sq = iv_pow(z1, 2)
        z2_sq = iv_pow(z2, 2)
        opn = iv_add((Fraction(1), Fraction(1)), iv_add(z1_sq, z2_sq))

        R1 = iv_sub(iv_mul((3 * c, 3 * c), z1_sq), iv_mul(opn, z1))
        R2 = iv_sub(iv_mul((3 * c, 3 * c), z2_sq), iv_mul(opn, z2))
        R1 = (R1[0] - e0, R1[1] + e0)
        R2 = (R2[0] - e0, R2[1] + e0)

        J11 = iv_sub(
            iv_mul((6 * c, 6 * c), z1),
            iv_add((Fraction(1), Fraction(1)), iv_add(iv_mul((Fraction(3), Fraction(3)), z1_sq), z2_sq)),
        )
        J12 = iv_mul((Fraction(-2), Fraction(-2)), iv_mul(z1, z2))
        J22 = iv_sub(
            iv_mul((6 * c, 6 * c), z2),
            iv_add((Fraction(1), Fraction(1)), iv_add(z1_sq, iv_mul((Fraction(3), Fraction(3)), z2_sq))),
        )
        J = [
            [(J11[0] - e1, J11[1] + e1), (J12[0] - e1, J12[1] + e1)],
            [(J12[0] - e1, J12[1] + e1), (J22[0] - e1, J22[1] + e1)],
        ]
        return [R1, R2], J

    return B_star, eval_fn


def unperturbed_seed_centers(c: Fraction) -> list[tuple[Fraction, Fraction]]:
    pts: list[tuple[Fraction, Fraction]] = [(Fraction(0), Fraction(0))]
    c_flt = float(c)
    if 9 * c_flt * c_flt > 4:
        d1 = math.sqrt(9 * c_flt * c_flt - 4.0)
        for sign in (-1.0, 1.0):
            t = (3 * c_flt + sign * d1) / 2.0
            tf = Fraction(round(t * 10**6), 10**6)
            pts.append((tf, Fraction(0)))
            pts.append((Fraction(0), tf))
    if 9 * c_flt * c_flt > 8:
        d2 = math.sqrt(9 * c_flt * c_flt - 8.0)
        for sign in (-1.0, 1.0):
            t = (3 * c_flt + sign * d2) / 4.0
            tf = Fraction(round(t * 10**6), 10**6)
            pts.append((tf, tf))
    return pts


def certify_reduced_family(
    c: Fraction,
    eps: Fraction,
    seed_boxes: bool = False,
    tightened: bool = True,
    max_checks: int = 10000,
    record_leaves: bool = False,
) -> dict[str, Any]:
    """Construct a reusable 2D rational certificate for ||E||_F <= eps across all n >= 3."""
    t0 = time.perf_counter()
    B_star, eval_fn = make_family_evaluator(c, eps, tightened=tightened)

    outers: list[list[Interval]] = []
    if seed_boxes:
        for s1, s2 in unperturbed_seed_centers(c):
            for k_pow in range(2, 13):
                rad = Fraction(1, 2**k_pow)
                cand = [(s1 - rad, s1 + rad), (s2 - rad, s2 + rad)]
                ok, _, _ = krawczyk_step(eval_fn, cand)
                if ok:
                    outers.append(cand)
                    break

    init_bx = [(-B_star, B_star), (-B_star, B_star)]
    stack = [init_bx]
    checked = 0
    leaves_viz: list[dict[str, Any]] = []

    while stack and checked < max_checks:
        bx = stack.pop()
        checked += 1

        if any(box_in_box(bx, u_bx) for u_bx in outers):
            if record_leaves:
                leaves_viz.append(
                    {"type": "covered", "box": [[float(bx[0][0]), float(bx[0][1])], [float(bx[1][0]), float(bx[1][1])]]}
                )
            continue

        R_iv, _ = eval_fn(bx)
        if not iv_contains_zero(R_iv[0]) or not iv_contains_zero(R_iv[1]):
            if record_leaves:
                leaves_viz.append(
                    {"type": "excluded", "box": [[float(bx[0][0]), float(bx[0][1])], [float(bx[1][0]), float(bx[1][1])]]}
                )
            continue

        if not seed_boxes:
            enl = enlarge_box(bx, Fraction(2))
            ok, _, _ = krawczyk_step(eval_fn, enl)
            if ok:
                outers.append(enl)
                if record_leaves:
                    leaves_viz.append(
                        {"type": "covered", "box": [[float(bx[0][0]), float(bx[0][1])], [float(bx[1][0]), float(bx[1][1])]]}
                    )
                continue

        r1 = bx[0][1] - bx[0][0]
        r2 = bx[1][1] - bx[1][0]
        if r1 >= r2:
            mid = (bx[0][0] + bx[0][1]) / 2
            stack.append([(mid, bx[0][1]), bx[1]])
            stack.append([(bx[0][0], mid), bx[1]])
        else:
            mid = (bx[1][0] + bx[1][1]) / 2
            stack.append([bx[0], (mid, bx[1][1])])
            stack.append([bx[0], (bx[1][0], mid)])

    complete = len(stack) == 0

    distinct_outers: list[list[Interval]] = []
    for u_bx in outers:
        if any(not boxes_disjoint(u_bx, d_bx) for d_bx in distinct_outers):
            continue
        distinct_outers.append(u_bx)

    for i in range(len(distinct_outers)):
        for j in range(i + 1, len(distinct_outers)):
            assert boxes_disjoint(distinct_outers[i], distinct_outers[j])

    elapsed = time.perf_counter() - t0
    out_dict: dict[str, Any] = {
        "c": f"{c.numerator}/{c.denominator}",
        "eps": f"{eps.numerator}/{eps.denominator}",
        "eps_float": float(eps),
        "seeded": seed_boxes,
        "tightened_bounds": tightened,
        "B_star": float(B_star),
        "status": "COMPLETE" if complete else "UNRESOLVED",
        "distinct_directions": len(distinct_outers) if complete else None,
        "checked_regions": checked,
        "unresolved_regions": len(stack),
        "time_sec": elapsed,
        "outer_boxes_float": [
            [[float(b[0][0]), float(b[0][1])], [float(b[1][0]), float(b[1][1])]]
            for b in distinct_outers
        ],
        "outer_boxes_exact": distinct_outers,
    }
    if record_leaves:
        out_dict["leaves_viz"] = leaves_viz
    return out_dict


def generate_exact_rational_perturbation(
    n: int, eps_num: int, eps_den: int, seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct exact rational symmetric tensor E = T / D satisfying ||E||_F <= eps_num / eps_den."""
    t0 = time.perf_counter()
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
    assert sum_sq * (eps_den ** 2) <= (D ** 2) * (eps_num ** 2)

    E_flt = T.astype(np.float64) / float(D)
    digest = hashlib.sha256(T.tobytes()).hexdigest()[:16]
    setup_sec = time.perf_counter() - t0
    return E_flt, {
        "n": n,
        "seed": seed,
        "sum_T_sq": sum_sq,
        "D": D,
        "frob_norm": math.sqrt(sum_sq) / D,
        "sha256_prefix": digest,
        "setup_time_sec": setup_sec,
    }


def solve_highdim_instance(
    n: int,
    c_val: float,
    E: np.ndarray,
    outer_boxes_flt: list[list[list[float]]],
) -> dict[str, Any]:
    """Recover all real Z-eigenpairs in R^n via contractive fiber iteration and 2D Newton."""
    t0 = time.perf_counter()

    def contract_E_v(v: np.ndarray) -> np.ndarray:
        return np.tensordot(E, v, axes=([2], [0]))

    def contract_E_v2(v: np.ndarray) -> np.ndarray:
        return contract_E_v(v) @ v

    def eval_fiber_and_R_and_DR(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = np.zeros(n - 3, dtype=np.float64)
        for _ in range(30):
            v = np.empty(n, dtype=np.float64)
            v[0] = 1.0
            v[1:3] = z
            v[3:] = w
            S = float(v @ v)
            p = contract_E_v2(v)
            w_next = (3.0 * p[3:]) / (S + 3.0 * p[0])
            if np.linalg.norm(w_next - w) <= 1e-15:
                w = w_next
                break
            w = w_next

        v = np.empty(n, dtype=np.float64)
        v[0] = 1.0
        v[1:3] = z
        v[3:] = w
        S = float(v @ v)
        Ev = contract_E_v(v)
        p = Ev @ v
        D_val = S + 3.0 * p[0]

        dN_dz = 6.0 * Ev[3:, 1:3]
        dN_dw = 6.0 * Ev[3:, 3:]
        dD_dz = 2.0 * z + 6.0 * Ev[0, 1:3]
        dD_dw = 2.0 * w + 6.0 * Ev[0, 3:]

        N_vec = 3.0 * p[3:]
        inv_D = 1.0 / D_val
        inv_D2 = inv_D * inv_D
        DzT = inv_D * dN_dz - inv_D2 * np.outer(N_vec, dD_dz)
        DwT = inv_D * dN_dw - inv_D2 * np.outer(N_vec, dD_dw)

        W = DzT.copy()
        for _ in range(25):
            W_next = DzT + DwT @ W
            if np.linalg.norm(W_next - W) <= 1e-15:
                W = W_next
                break
            W = W_next

        R_z = 3.0 * c_val * (z ** 2) - D_val * z + 3.0 * p[1:3]

        dv_dz = np.zeros((n, 2), dtype=np.float64)
        dv_dz[1:3, :] = np.eye(2)
        dv_dz[3:, :] = W
        dp_dz = 2.0 * (Ev @ dv_dz)
        dD_total = 2.0 * z + 2.0 * (w @ W) + 3.0 * dp_dz[0, :]
        DR_z = np.diag(6.0 * c_val * z - D_val) - np.outer(z, dD_total) + 3.0 * dp_dz[1:3, :]
        return w, R_z, DR_z

    reps_out = []
    matched_box_ids = set()
    max_z_res = 0.0

    for box_id, bx in enumerate(outer_boxes_flt):
        z = np.array([(bx[0][0] + bx[0][1]) * 0.5, (bx[1][0] + bx[1][1]) * 0.5], dtype=np.float64)
        w = np.zeros(n - 3, dtype=np.float64)
        for _ in range(12):
            w, R_z, DR_z = eval_fiber_and_R_and_DR(z)
            if np.linalg.norm(R_z) <= 1e-15:
                break
            step = np.linalg.solve(DR_z, R_z)
            z = z - step
            if np.linalg.norm(step) <= 1e-15:
                w, _, _ = eval_fiber_and_R_and_DR(z)
                break

        assert bx[0][0] < z[0] < bx[0][1] and bx[1][0] < z[1] < bx[1][1], "Root escaped certified box."
        matched_box_ids.add(box_id)

        v = np.concatenate([[1.0], z, w])
        x = v / np.linalg.norm(v)

        Ex2 = contract_E_v2(x)
        Ax2 = (2.0 / 3.0) * x[0] * x + Ex2
        Ax2[0] += (1.0 / 3.0) * float(x @ x)
        Ax2[1] += c_val * (x[1] ** 2)
        Ax2[2] += c_val * (x[2] ** 2)
        lam = float(x @ Ax2)
        res_norm = float(np.linalg.norm(Ax2 - lam * x, 2))
        max_z_res = max(max_z_res, res_norm)
        reps_out.append({"box_id": box_id, "z": z.tolist(), "lambda": lam, "residual": res_norm})

    solve_sec = time.perf_counter() - t0
    assert len(matched_box_ids) == len(outer_boxes_flt)
    return {
        "solve_time_sec": solve_sec,
        "num_directions": len(reps_out),
        "max_residual": max_z_res,
        "representatives": reps_out,
    }
