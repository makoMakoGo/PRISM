# Lean 4 Formalization of *PRISM*

This directory contains a complete, machine-checked **Lean 4 + Mathlib (`v4.36.0`)** formalization of the main algebraic, geometric, and fixed-point theorem chain of **PRISM** (*Projective Root Isolation and Submanifold Mapping*), verified with **zero `sorry`** and **zero custom axioms**.

---

## Module Structure & Theorem Crosswalk

| Module | Theorem / Identity | Lean Declaration |
| :--- | :--- | :--- |
| `PrismFormal/ProjectiveResidual.lean` | **Proposition 3.1**: Exact projective residual equivalence without dividing by $\lambda$ | `projective_residual_zero_iff` |
| `PrismFormal/ProjectiveResidual.lean` | **Proposition 3.1 (Eq. 3.4)**: Strict positive-definiteness of the gnomonic metric matrix $I - zz^\top/(1+\Vert z\Vert^2)$ | `gnomonic_metric_quadratic_lower_bound` |
| `PrismFormal/ProjectiveResidual.lean` | **Lemma 3.2 (Eq. 3.8)**: Exact universal remainder binomial identity $(1+r)^m - 1 - mr$ | `universal_remainder_poly_identity` |
| `PrismFormal/ProjectiveResidual.lean` | **Eq. (3.10) & Eq. (4.4)**: Orthogonal cubic block-energy identity & global angular root separation bound | `cubic_block_energy_eq`, `cubic_root_separation_bound` |
| `PrismFormal/DegeneracyDistance.lean` | **Theorem 6.1 (Eq. 6.2 & Eq. 6.7)**: Exact completion-of-squares minimization, sharp Frobenius distance lower bound $m\Vert g\Vert^2 + \frac{m}{3m-2}\sigma_{\min}(H)^2$, and explicit rank-one attainment (cubic factor $3/7$) | `hessian_perturbation_completion_of_squares`, `theorem_6_1_degeneracy_distance_lower_bound`, `theorem_6_1_explicit_minimizer_attains`, `cubic_degeneracy_distance_coeff` |
| `PrismFormal/DegeneracyDistance.lean` | **Theorem 6.2 (Eq. 6.5)**: Uniform verification radius $r_0(\Delta, M, m)$ exclusion-vs.-uniqueness dichotomy | `two_alpha_lt_one`, `theorem_6_2_uniform_radius_dichotomy` |
| `PrismFormal/ImplicitFiber.lean` | **Proposition 7.1 & Eq. (7.2)**: Weyl full multilinear rank margin $1/3 - \varepsilon > 0$ & single-chart active cube bound $B_* \ge 1$ | `prop_7_1_weyl_margin`, `single_chart_radius_ge_one` |
| `PrismFormal/ImplicitFiber.lean` | **Theorem 7.2 (Eq. 7.4–7.6)**: Quotient-rule cancellation, universal contraction $\le 32/49 < 1$ ($\varepsilon \le 1/24$), and sharpened invariant-ball contraction $6\varepsilon/(1-3\varepsilon)^3 < 1$ ($\varepsilon \le 3/40 = 0.075$) | `quotient_rule_numerator_cancel`, `theorem_7_2_universal_contraction`, `theorem_7_2_invariant_ball_identity`, `theorem_7_2_sharpened_contraction` |
| `PrismFormal/ImplicitFiber.lean` | **Theorem 7.2 & Eq. (8.1)**: Global existence, uniqueness across the entire ambient space $W$, and a posteriori error bound via Banach's fixed-point theorem (`ContractingWith`) | `global_implicit_fiber_exists_unique` |
| `PrismFormal/ImplicitFiber.lean` | **Appendix A (Eq. A.2)**: All odd higher orders $m \ge 3$ dimension-free contraction under $\varepsilon \le \frac{1}{4m(m-1)}$ | `odd_higher_order_contraction_bound` |

---

## Reproducing the Build

Toolchain: `leanprover/lean4:v4.36.0` (with Mathlib `v4.36.0`).

```bash
cd lean
lake exe cache get   # Fetches precompiled Mathlib oleans if not cached locally
lake build
```
