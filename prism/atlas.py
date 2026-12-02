"""Algorithm 1: General real-projective atlas subdivision and replay verification."""

from __future__ import annotations

import time
from fractions import Fraction
from typing import Any

from .intervals import (
    Interval,
    box_in_box,
    enlarge_box,
    iv_add,
    iv_const,
    iv_contains_zero,
    iv_disjoint,
    iv_div,
    iv_mul,
    iv_pow,
    krawczyk_step,
    shrink_inner_box,
)

# Homogeneous polynomial P(x_0, ..., x_{n-1}) represented as (coeff, exponent_tuple)
Poly = list[tuple[Fraction, tuple[int, ...]]]


def poly_partial(poly: Poly, var_idx: int) -> Poly:
    out: Poly = []
    for coeff, alpha in poly:
        e = alpha[var_idx]
        if e > 0:
            new_alpha = list(alpha)
            new_alpha[var_idx] = e - 1
            out.append((coeff * e, tuple(new_alpha)))
    return out


def poly_restrict_chart(poly: Poly, n: int, chart_idx: int) -> Poly:
    """Substitute v_{chart_idx} = 1 and combine like monomials over the remaining n-1 variables."""
    free_vars = [i for i in range(n) if i != chart_idx]
    acc: dict[tuple[int, ...], Fraction] = {}
    for coeff, alpha in poly:
        red_alpha = tuple(alpha[i] for i in free_vars)
        acc[red_alpha] = acc.get(red_alpha, Fraction(0)) + coeff
    return [(val, al) for al, val in acc.items() if val != 0]


def poly_mul_var(poly: Poly, var_idx: int) -> Poly:
    out: Poly = []
    for coeff, alpha in poly:
        new_alpha = list(alpha)
        new_alpha[var_idx] += 1
        out.append((coeff, tuple(new_alpha)))
    return out


def poly_combine(p1: Poly, p2: Poly, sign2: int = -1) -> Poly:
    acc: dict[tuple[int, ...], Fraction] = {}
    for coeff, al in p1:
        acc[al] = acc.get(al, Fraction(0)) + coeff
    for coeff, al in p2:
        acc[al] = acc.get(al, Fraction(0)) + sign2 * coeff
    return [(val, al) for al, val in acc.items() if val != 0]


def eval_poly_iv(poly: Poly, v_iv: list[Interval]) -> Interval:
    acc = (Fraction(0), Fraction(0))
    for coeff, alpha in poly:
        term = iv_const(coeff)
        for idx, exp in enumerate(alpha):
            if exp > 0:
                term = iv_mul(term, iv_pow(v_iv[idx], exp))
        acc = iv_add(acc, term)
    return acc


class ChartSystem:
    """Fixed projective chart v_{chart_idx} = 1 with combined polynomials and mean-value enclosures."""

    def __init__(self, poly: Poly, n: int, chart_idx: int):
        self.n = n
        self.d = n - 1
        self.chart_idx = chart_idx
        self.free_vars = [i for i in range(n) if i != chart_idx]
        dP_j = poly_restrict_chart(poly_partial(poly, chart_idx), n, chart_idx)
        self.F_polys: list[Poly] = []
        self.J_polys: list[list[Poly]] = []
        for a_pos, a in enumerate(self.free_vars):
            dP_a = poly_restrict_chart(poly_partial(poly, a), n, chart_idx)
            F_a = poly_combine(dP_a, poly_mul_var(dP_j, a_pos), sign2=-1)
            self.F_polys.append(F_a)
            self.J_polys.append([poly_partial(F_a, b_pos) for b_pos in range(self.d)])

    def eval_F_and_J(self, bx: list[Interval]) -> tuple[list[Interval], list[list[Interval]]]:
        F_naive = [eval_poly_iv(F_a, bx) for F_a in self.F_polys]
        J_out = [[eval_poly_iv(J_ab, bx) for J_ab in row] for row in self.J_polys]

        if any(iv[0] != iv[1] for iv in bx):
            centers = [(iv[0] + iv[1]) / 2 for iv in bx]
            pt_bx = [(c, c) for c in centers]
            dx = [(bx[b][0] - centers[b], bx[b][1] - centers[b]) for b in range(self.d)]
            F_out: list[Interval] = []
            for a_pos in range(self.d):
                mv = eval_poly_iv(self.F_polys[a_pos], pt_bx)
                for b_pos in range(self.d):
                    mv = iv_add(mv, iv_mul(J_out[a_pos][b_pos], dx[b_pos]))
                lo = max(F_naive[a_pos][0], mv[0])
                hi = min(F_naive[a_pos][1], mv[1])
                F_out.append((lo, hi) if lo <= hi else F_naive[a_pos])
            return F_out, J_out
        return F_naive, J_out


def projector_enclosure(n: int, chart_idx: int, inner_bx: list[Interval]) -> list[list[Interval]]:
    """Interval enclosure of scale/sign-invariant rank-1 projector Pi(v) = v v^T / (v^T v)."""
    v_iv: list[Interval] = [(Fraction(1), Fraction(1))] * n
    free_vars = [i for i in range(n) if i != chart_idx]
    for pos, i in enumerate(free_vars):
        v_iv[i] = inner_bx[pos]
    norm_sq = (Fraction(0), Fraction(0))
    for i in range(n):
        norm_sq = iv_add(norm_sq, iv_pow(v_iv[i], 2))
    return [[iv_div(iv_mul(v_iv[i], v_iv[j]), norm_sq) for j in range(n)] for i in range(n)]


def projectors_separated(Pi_a: list[list[Interval]], Pi_b: list[list[Interval]]) -> bool:
    n = len(Pi_a)
    for i in range(n):
        for j in range(i, n):
            if iv_disjoint(Pi_a[i][j], Pi_b[i][j]):
                return True
    return False


def map_inner_across_charts(
    n: int, src_chart: int, src_inner: list[Interval], dst_chart: int
) -> list[Interval] | None:
    if src_chart == dst_chart:
        return src_inner
    v_iv: list[Interval] = [(Fraction(1), Fraction(1))] * n
    src_free = [i for i in range(n) if i != src_chart]
    for pos, i in enumerate(src_free):
        v_iv[i] = src_inner[pos]
    denom = v_iv[dst_chart]
    if iv_contains_zero(denom):
        return None
    dst_free = [i for i in range(n) if i != dst_chart]
    return [iv_div(v_iv[i], denom) for i in dst_free]


def certify_general_tensor(
    poly: Poly,
    n: int,
    max_checks: int = 20000,
) -> dict[str, Any]:
    """Certify all real projective Z-eigendirections across the n-chart atlas of RP^{n-1}."""
    t0 = time.perf_counter()
    d = n - 1
    charts = [ChartSystem(poly, n, j) for j in range(n)]

    roots: list[dict[str, Any]] = []
    tree_nodes_checked = 0
    unresolved_count = 0
    chart_trees: list[dict[str, Any]] = []

    for j in range(n):
        sys_j = charts[j]
        init_bx = [(Fraction(-1), Fraction(1)) for _ in range(d)]
        root_node: dict[str, Any] = {"box": init_bx}
        stack = [root_node]

        while stack:
            if tree_nodes_checked >= max_checks:
                unresolved_count += len(stack)
                for rem in stack:
                    rem["type"] = "unresolved"
                stack.clear()
                break

            node = stack.pop()
            bx = node["box"]
            tree_nodes_checked += 1

            covered_by = next(
                (r_id for r_id, r_rec in enumerate(roots) if r_rec["chart"] == j and box_in_box(bx, r_rec["outer"])),
                None,
            )
            if covered_by is not None:
                node["type"] = "covered"
                node["root_id"] = covered_by
                continue

            F_iv, _ = sys_j.eval_F_and_J(bx)
            excluded_coord = next(
                (coord_idx for coord_idx, f_iv in enumerate(F_iv) if not iv_contains_zero(f_iv)),
                None,
            )
            if excluded_coord is not None:
                node["type"] = "excluded"
                node["coord"] = excluded_coord
                continue

            enl_bx = enlarge_box(bx, Fraction(2))
            ok, _, norm_inf = krawczyk_step(sys_j.eval_F_and_J, enl_bx)
            if ok:
                inner_bx = shrink_inner_box(sys_j.eval_F_and_J, enl_bx, steps=5)
                r_id = len(roots)
                roots.append(
                    {
                        "id": r_id,
                        "chart": j,
                        "outer": enl_bx,
                        "inner": inner_bx,
                        "krawczyk_norm": float(norm_inf),
                    }
                )
                node["type"] = "covered"
                node["root_id"] = r_id
                continue

            widths = [iv[1] - iv[0] for iv in bx]
            split_dim = int(max(range(d), key=lambda k_i: widths[k_i]))
            lo, hi = bx[split_dim]
            mid = (lo + hi) / 2
            left_bx = list(bx)
            right_bx = list(bx)
            left_bx[split_dim] = (lo, mid)
            right_bx[split_dim] = (mid, hi)
            left_node: dict[str, Any] = {"box": left_bx}
            right_node: dict[str, Any] = {"box": right_bx}
            node["type"] = "split"
            node["split_dim"] = split_dim
            node["children"] = [left_node, right_node]
            stack.append(right_node)
            stack.append(left_node)

        chart_trees.append(root_node)

    if unresolved_count > 0:
        return {
            "status": "UNRESOLVED",
            "n": n,
            "checked_regions": tree_nodes_checked,
            "unresolved_regions": unresolved_count,
            "raw_roots": len(roots),
            "distinct_directions": None,
            "time_sec": time.perf_counter() - t0,
        }

    parent = list(range(len(roots)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a in range(len(roots)):
        for b in range(a + 1, len(roots)):
            if find(a) == find(b):
                continue
            mapped_ab = map_inner_across_charts(n, roots[a]["chart"], roots[a]["inner"], roots[b]["chart"])
            if mapped_ab is not None and box_in_box(mapped_ab, roots[b]["outer"]):
                union(a, b)
                continue
            mapped_ba = map_inner_across_charts(n, roots[b]["chart"], roots[b]["inner"], roots[a]["chart"])
            if mapped_ba is not None and box_in_box(mapped_ba, roots[a]["outer"]):
                union(a, b)

    reps = sorted({find(i) for i in range(len(roots))})
    for idx_a in range(len(reps)):
        for idx_b in range(idx_a + 1, len(reps)):
            ra, rb = reps[idx_a], reps[idx_b]
            Pi_a = projector_enclosure(n, roots[ra]["chart"], roots[ra]["inner"])
            Pi_b = projector_enclosure(n, roots[rb]["chart"], roots[rb]["inner"])
            if not projectors_separated(Pi_a, Pi_b):
                roots[ra]["inner"] = shrink_inner_box(charts[roots[ra]["chart"]].eval_F_and_J, roots[ra]["inner"], 4)
                roots[rb]["inner"] = shrink_inner_box(charts[roots[rb]["chart"]].eval_F_and_J, roots[rb]["inner"], 4)
                Pi_a = projector_enclosure(n, roots[ra]["chart"], roots[ra]["inner"])
                Pi_b = projector_enclosure(n, roots[rb]["chart"], roots[rb]["inner"])
                assert projectors_separated(Pi_a, Pi_b), "Failed to separate distinct root projectors."

    elapsed = time.perf_counter() - t0
    t_rep0 = time.perf_counter()
    replay_ok = replay_verify_general(charts, chart_trees, roots, reps)
    replay_sec = time.perf_counter() - t_rep0
    assert replay_ok, "Certificate replay verification failed."

    return {
        "status": "COMPLETE",
        "n": n,
        "checked_regions": tree_nodes_checked,
        "unresolved_regions": 0,
        "raw_roots": len(roots),
        "distinct_directions": len(reps),
        "time_sec": elapsed,
        "replay_verified": replay_ok,
        "replay_time_sec": replay_sec,
    }


def replay_verify_general(
    charts: list[ChartSystem],
    chart_trees: list[dict[str, Any]],
    roots: list[dict[str, Any]],
    reps: list[int],
) -> bool:
    """Independently replay-verify all uniqueness regions, covering leaves, and projector separations."""
    n = len(charts)
    for r in roots:
        ok, _, _ = krawczyk_step(charts[r["chart"]].eval_F_and_J, r["outer"])
        if not ok or not box_in_box(r["inner"], r["outer"]):
            return False

    for j, root_node in enumerate(chart_trees):
        stack = [root_node]
        while stack:
            nd = stack.pop()
            tp = nd.get("type")
            bx = nd["box"]
            if tp == "excluded":
                F_iv, _ = charts[j].eval_F_and_J(bx)
                if iv_contains_zero(F_iv[nd["coord"]]):
                    return False
            elif tp == "covered":
                r_rec = roots[nd["root_id"]]
                if r_rec["chart"] != j or not box_in_box(bx, r_rec["outer"]):
                    return False
            elif tp == "split":
                s_dim = nd["split_dim"]
                ch0, ch1 = nd["children"]
                mid = (bx[s_dim][0] + bx[s_dim][1]) / 2
                if ch0["box"][s_dim] != (bx[s_dim][0], mid) or ch1["box"][s_dim] != (mid, bx[s_dim][1]):
                    return False
                stack.append(ch0)
                stack.append(ch1)
            else:
                return False

    for i in range(len(reps)):
        for k in range(i + 1, len(reps)):
            ra, rb = reps[i], reps[k]
            Pi_a = projector_enclosure(n, roots[ra]["chart"], roots[ra]["inner"])
            Pi_b = projector_enclosure(n, roots[rb]["chart"], roots[rb]["inner"])
            if not projectors_separated(Pi_a, Pi_b):
                return False
    return True
