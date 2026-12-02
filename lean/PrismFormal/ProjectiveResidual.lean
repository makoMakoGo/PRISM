import Mathlib.Tactic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset

/-!
# Projective Residual Equivalence, Universal Remainder Identity, and Root Separation

This module machine-checks the core algebraic and analytic identities of Sections 3–4:
* **Proposition 3.1**: Projective residual equivalence (`projective_residual_zero_iff`)
  without dividing by the eigenvalue `λ`, and strict positive-definiteness of the gnomonic
  metric factor `I - z zᵀ / (1 + ‖z‖²)` (`gnomonic_metric_quadratic_lower_bound`).
* **Lemma 3.2**: Exact binomial identity (`universal_remainder_poly_identity`)
  `∑_{j=2}^{m-1} C(m-1,j) r^j + ∑_{j=1}^{m-1} C(m-1,j) r^{j+1} = (1+r)^m - 1 - m r`
  for every `m ≥ 2` and `r ∈ ℝ`.
* **Section 3.3 & Section 4.3**: Orthogonal block-energy decomposition (`cubic_block_energy_eq`)
  and global angular root-separation bound (`cubic_root_separation_bound`).
-/

open scoped BigOperators

namespace PrismFormal

/-- **Proposition 3.1 (Algebraic core)**: In an orthogonal decomposition `Av = q • u + Q(p)`
and `v = u + Q(z)` where `u` and `Q(·)` have zero intersection (`∀ w, u_part + Q_part w = 0 →
u_part = 0 ∧ w = 0`), the projective residual `p - q • z = 0` holds iff `Av = q • v`. -/
theorem projective_residual_zero_iff {V W : Type*} [AddCommGroup V] [Module ℝ V]
    [AddCommGroup W] [Module ℝ W] (u : V) (Q : W →ₗ[ℝ] V)
    (h_indep : ∀ (a : ℝ) (w : W), a • u + Q w = 0 → a = 0 ∧ w = 0)
    (p z : W) (q : ℝ) :
    p - q • z = 0 ↔ q • u + Q p = q • (u + Q z) := by
  constructor
  · intro hpz
    have hp : p = q • z := sub_eq_zero.mp hpz
    rw [hp, smul_add, LinearMap.map_smul]
  · intro heq
    have hdiff : (0 : ℝ) • u + Q (p - q • z) = 0 := by
      rw [zero_smul, zero_add, LinearMap.map_sub, LinearMap.map_smul, sub_eq_zero]
      have h1 : q • u + Q p = q • u + q • Q z := by simpa [smul_add] using heq
      exact add_left_cancel h1
    exact (h_indep 0 (p - q • z) hdiff).2

/-- **Proposition 3.1 (Metric positivity, Eq. 3.4)**: For any `z, w : Fin d → ℝ`,
the quadratic form of `I - z zᵀ / (1 + ∑ z_i²)` satisfies
`∑ w_i² - (∑ z_i w_i)² / (1 + ∑ z_i²) ≥ (∑ w_i²) / (1 + ∑ z_i²)`. -/
theorem gnomonic_metric_quadratic_lower_bound {d : ℕ} (z w : Fin d → ℝ) :
    (∑ i, w i ^ 2) / (1 + ∑ i, z i ^ 2) ≤
      (∑ i, w i ^ 2) - (∑ i, z i * w i) ^ 2 / (1 + ∑ i, z i ^ 2) := by
  have hz_nonneg : 0 ≤ ∑ i, z i ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg (z i))
  have hden_pos : 0 < 1 + ∑ i, z i ^ 2 := by linarith
  have hcs : (∑ i, z i * w i) ^ 2 ≤ (∑ i, z i ^ 2) * (∑ i, w i ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ z w
  rw [le_sub_iff_add_le, ← add_div, div_le_iff₀ hden_pos]
  nlinarith

/-- **Lemma 3.2 (Universal remainder identity, Eq. 3.8)**: For every `m ≥ 2` and `r ∈ ℝ`,
`∑_{j=2}^{m-1} (m-1).choose j * r^j + ∑_{j=1}^{m-1} (m-1).choose j * r^{j+1}
  = (1 + r)^m - 1 - m * r`. -/
theorem universal_remainder_poly_identity (m : ℕ) (hm : 2 ≤ m) (r : ℝ) :
    (∑ j ∈ Finset.Ico 2 m, ((m - 1).choose j : ℝ) * r ^ j) +
      (∑ j ∈ Finset.Ico 1 m, ((m - 1).choose j : ℝ) * r ^ (j + 1)) =
      (1 + r) ^ m - 1 - (m : ℝ) * r := by
  set d := m - 1 with hd_def
  have hm_eq : m = d + 1 := (Nat.sub_add_cancel (by omega : 1 ≤ m)).symm
  have hd_pos : 1 ≤ d := by omega
  -- Binomial expansion of (1 + r)^d = ∑_{j ∈ range (d+1)} d.choose j * r^j
  have hbinom : (1 + r) ^ d = ∑ j ∈ Finset.range (d + 1), (d.choose j : ℝ) * r ^ j := by
    rw [add_comm, add_pow]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    ring
  -- Split range (d + 1) = {0} ∪ Ico 1 (d + 1) and {0, 1} ∪ Ico 2 (d + 1)
  have h_range_1 :
      ∑ j ∈ Finset.range (d + 1), (d.choose j : ℝ) * r ^ j =
        1 + ∑ j ∈ Finset.Ico 1 (d + 1), (d.choose j : ℝ) * r ^ j := by
    rw [Finset.range_eq_Ico, Finset.sum_eq_sum_Ico_succ_bot (by omega : 0 < d + 1)]
    simp
  have h_range_2 :
      ∑ j ∈ Finset.Ico 1 (d + 1), (d.choose j : ℝ) * r ^ j =
        (d : ℝ) * r + ∑ j ∈ Finset.Ico 2 (d + 1), (d.choose j : ℝ) * r ^ j := by
    rw [Finset.sum_eq_sum_Ico_succ_bot (by omega : 1 < d + 1)]
    simp [Nat.choose_one_right]
  have h_sum1 :
      ∑ j ∈ Finset.Ico 2 (d + 1), (d.choose j : ℝ) * r ^ j =
        (1 + r) ^ d - 1 - (d : ℝ) * r := by
    linarith [hbinom, h_range_1, h_range_2]
  have h_sum2 :
      ∑ j ∈ Finset.Ico 1 (d + 1), (d.choose j : ℝ) * r ^ (j + 1) =
        r * ((1 + r) ^ d - 1) := by
    have hfactor :
        ∑ j ∈ Finset.Ico 1 (d + 1), (d.choose j : ℝ) * r ^ (j + 1) =
          r * ∑ j ∈ Finset.Ico 1 (d + 1), (d.choose j : ℝ) * r ^ j := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      ring
    rw [hfactor]
    have hsub : ∑ j ∈ Finset.Ico 1 (d + 1), (d.choose j : ℝ) * r ^ j = (1 + r) ^ d - 1 := by
      linarith [hbinom, h_range_1]
    rw [hsub]
  rw [hm_eq]
  rw [h_sum1, h_sum2]
  push_cast
  ring

/-- **Section 3.3 (Cubic orthogonal block-energy identity, Eq. 3.10)**. -/
theorem cubic_block_energy_eq (M a b_norm B_frob K : ℝ)
    (h_orth : M ^ 2 = a ^ 2 + 3 * b_norm ^ 2 + 3 * B_frob ^ 2 + K ^ 2) :
    K ^ 2 = M ^ 2 - a ^ 2 - 3 * b_norm ^ 2 - 3 * B_frob ^ 2 := by
  linarith

/-- **Section 4.3 (Global angular root separation bound, Eq. 4.4)**:
If `σ > 0`, `K ≥ 0`, `L_B ≥ 0`, `K + L_B > 0`, `t > 0`, and `σ ≤ K * t + L_B * t²`, then
`2 * σ / (K + √(K² + 4 * L_B * σ)) ≤ t`. -/
theorem cubic_root_separation_bound (σ K L_B t : ℝ)
    (hσ : 0 < σ) (hK : 0 ≤ K) (hL : 0 ≤ L_B) (hKL : 0 < K + L_B)
    (ht : 0 < t) (hineq : σ ≤ K * t + L_B * t ^ 2) :
    2 * σ / (K + Real.sqrt (K ^ 2 + 4 * L_B * σ)) ≤ t := by
  set S := Real.sqrt (K ^ 2 + 4 * L_B * σ)
  have hrad_nonneg : 0 ≤ K ^ 2 + 4 * L_B * σ := by positivity
  have hS_sq : S ^ 2 = K ^ 2 + 4 * L_B * σ := Real.sq_sqrt hrad_nonneg
  have hS_ge_K : K ≤ S := by
    rw [← Real.sqrt_sq hK]
    exact Real.sqrt_le_sqrt (by nlinarith)
  have hden_pos : 0 < K + S := by
    by_cases hK0 : K = 0
    · subst hK0
      have hL_pos : 0 < L_B := by linarith
      have hrad_pos : 0 < 0 ^ 2 + 4 * L_B * σ := by positivity
      linarith [Real.sqrt_pos.mpr hrad_pos]
    · have hK_pos : 0 < K := lt_of_le_of_ne hK (Ne.symm hK0)
      linarith [Real.sqrt_nonneg (K ^ 2 + 4 * L_B * σ)]
  rw [div_le_iff₀ hden_pos]
  by_cases hL0 : L_B = 0
  · subst hL0
    have hK_pos : 0 < K := by linarith
    have hS_eq : S = K := by
      dsimp [S]
      simp [Real.sqrt_sq hK]
    rw [hS_eq]
    nlinarith
  · have hL_pos : 0 < L_B := lt_of_le_of_ne hL (Ne.symm hL0)
    -- Multiply (S - K) ≥ 0 against (2 * L_B * t + K + S) > 0:
    -- 4 * L_B * σ = S² - K² ≤ 4 * L_B * (K * t + L_B * t²) = (2 * L_B * t + K)² - K²
    have hsq_le : S ^ 2 ≤ (2 * L_B * t + K) ^ 2 := by
      rw [hS_sq]
      nlinarith
    have hlin_pos : 0 ≤ 2 * L_B * t + K := by positivity
    have hS_le : S ≤ 2 * L_B * t + K := by
      have habs := abs_le_of_sq_le_sq' hsq_le hlin_pos
      exact habs.2
    -- Note 2 * σ * L_B * 2 = S² - K² = (S - K) * (K + S) ≤ 2 * L_B * t * (K + S)
    have hprod : 4 * L_B * σ ≤ 2 * L_B * t * (K + S) := by
      have hdiff : S ^ 2 - K ^ 2 = (S - K) * (K + S) := by ring
      have h4 : 4 * L_B * σ = (S - K) * (K + S) := by linarith [hS_sq, hdiff]
      rw [h4]
      exact mul_le_mul_of_nonneg_right (by linarith) (le_of_lt hden_pos)
    nlinarith

end PrismFormal
