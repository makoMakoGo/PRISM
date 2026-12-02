import Mathlib.Tactic
import Mathlib.Topology.MetricSpace.Contracting

/-!
# Dimension-Free Global Implicit Function Reduction (Section 7 & Appendix A)

This module machine-checks the core contraction bounds and global fixed-point theorems of
Section 7 and Appendix A:
* **Proposition 7.1**: Weyl full-rank singular value margin `1 / 3 - ε > 0` for `ε < 1 / 3`.
* **Theorem 7.2 (Eq. 7.4–7.6)**:
  - Exact quotient-rule numerator cancellation `6ε(1 - 3ε) + 6ε(1 + 3ε) = 12ε`;
  - Universal `(z, w)` contraction `12ε / (1 - 3ε)² ≤ 32 / 49 < 1` for `0 ≤ ε ≤ 1 / 24`;
  - Sharpened invariant-ball contraction identity and strict bound
    `6ε / (1 - 3ε)³ ≤ 28800 / 29791 < 1` for `0 ≤ ε ≤ 3 / 40` (and `≤ 128 / 343` at `ε ≤ 1 / 24`);
  - Global existence, uniqueness across the **entire** ambient space `W` (e.g. `ℝ^{n-k-1}`), and
    a posteriori error bound (Eq. 8.1) via Mathlib's Banach fixed-point theorem (`ContractingWith`).
* **Appendix A (Eq. A.2)**: Odd higher-order contraction `2m(m - 1)ε / (1 - mε)² ≤ 32 / 49 < 1`
  for every `m ≥ 3` and `0 ≤ ε ≤ 1 / (4m(m - 1))`.
-/

namespace PrismFormal

/-- **Proposition 7.1 (Full multilinear rank Weyl margin)**: For `ε < 1 / 3`, `0 < 1 / 3 - ε`. -/
theorem prop_7_1_weyl_margin (ε : ℝ) (hε : ε < 1 / 3) : 0 < 1 / 3 - ε := by linarith

/-- **Section 7.2 (Single-chart active domain bound `B_* ≥ 1`, Eq. 7.2)**. -/
theorem single_chart_radius_ge_one (Γ ε : ℝ) (hΓ : 0 ≤ Γ) (hε0 : 0 ≤ ε) (hε : ε < 1 / 3) :
    1 ≤ (1 + 3 * Γ + 3 * ε) / (1 - 3 * ε) := by
  rw [one_le_div (by linarith)]
  linarith

/-- **Theorem 7.2 (Quotient-rule numerator quadratic cancellation, Eq. 7.6)**. -/
theorem quotient_rule_numerator_cancel (ε : ℝ) :
    6 * ε * (1 - 3 * ε) + 6 * ε * (1 + 3 * ε) = 12 * ε := by ring

/-- **Theorem 7.2 (Universal global contraction bound `L_z ≤ 32 / 49 < 1` for `0 ≤ ε ≤ 1 / 24`)**. -/
theorem theorem_7_2_universal_contraction (ε : ℝ) (_h0 : 0 ≤ ε) (h24 : ε ≤ 1 / 24) :
    12 * ε / (1 - 3 * ε) ^ 2 ≤ 32 / 49 ∧ (32 : ℝ) / 49 < 1 := by
  have hden_ge : 7 / 8 ≤ 1 - 3 * ε := by linarith
  have hden_pos : 0 < (1 - 3 * ε) ^ 2 := by positivity
  constructor
  · rw [div_le_iff₀ hden_pos]
    have hsq : (7 / 8 : ℝ) ^ 2 ≤ (1 - 3 * ε) ^ 2 :=
      pow_le_pow_left₀ (by norm_num) hden_ge 2
    nlinarith
  · norm_num

/-- **Theorem 7.2 (Invariant-ball algebraic simplification)**:
`6ε / (1 - 3ε)² + 18ε² / (1 - 3ε)³ = 6ε / (1 - 3ε)³` whenever `1 - 3ε ≠ 0`. -/
theorem theorem_7_2_invariant_ball_identity (ε : ℝ) (h : 1 - 3 * ε ≠ 0) :
    6 * ε / (1 - 3 * ε) ^ 2 + 18 * ε ^ 2 / (1 - 3 * ε) ^ 3 = 6 * ε / (1 - 3 * ε) ^ 3 := by
  have _ := h
  field_simp
  ring

/-- **Theorem 7.2 (Sharpened invariant-ball contraction for `0 ≤ ε ≤ 3 / 40 = 0.075`)**:
Proves `L_w(ε) = 6ε / (1 - 3ε)³ ≤ 28800 / 29791 < 1` for all `0 ≤ ε ≤ 3 / 40`, and
`L_w(ε) ≤ 128 / 343 < 1` for `0 ≤ ε ≤ 1 / 24`. -/
theorem theorem_7_2_sharpened_contraction (ε : ℝ) (_h0 : 0 ≤ ε) (h40 : ε ≤ 3 / 40) :
    6 * ε / (1 - 3 * ε) ^ 3 ≤ 28800 / 29791 ∧ (28800 : ℝ) / 29791 < 1 := by
  have hden_ge : 31 / 40 ≤ 1 - 3 * ε := by linarith
  have hden_pos : 0 < (1 - 3 * ε) ^ 3 := by positivity
  constructor
  · rw [div_le_iff₀ hden_pos]
    have hcube : (31 / 40 : ℝ) ^ 3 ≤ (1 - 3 * ε) ^ 3 :=
      pow_le_pow_left₀ (by norm_num) hden_ge 3
    nlinarith
  · norm_num

theorem theorem_7_2_sharpened_at_one_twentyfourth (ε : ℝ) (_h0 : 0 ≤ ε) (h24 : ε ≤ 1 / 24) :
    6 * ε / (1 - 3 * ε) ^ 3 ≤ 128 / 343 := by
  have hden_ge : 7 / 8 ≤ 1 - 3 * ε := by linarith
  have hden_pos : 0 < (1 - 3 * ε) ^ 3 := by positivity
  rw [div_le_iff₀ hden_pos]
  have hcube : (7 / 8 : ℝ) ^ 3 ≤ (1 - 3 * ε) ^ 3 :=
    pow_le_pow_left₀ (by norm_num) hden_ge 3
  nlinarith

/-- **Theorem 7.2 & Equation (8.1) (Global unique fixed point on a complete metric space)**:
If `T : W → W` maps the entire ambient space `W` into a nonempty closed subset `B ⊆ W`
(representing the invariant closed ball `ℬ_{r_f} ⊆ ℝ^{n-k-1}`) and is `K`-contractive on `B`
with `K < 1`, then `T` admits a **unique** fixed point `w_*` in the **entire** space `W`, and
every `w ∈ B` satisfies the a posteriori error bound `dist w w_* ≤ dist w (T w) / (1 - K)`. -/
theorem global_implicit_fiber_exists_unique {W : Type*} [MetricSpace W] [CompleteSpace W]
    (B : Set W) (hB_closed : IsClosed B) (hB_nonempty : B.Nonempty)
    (T : W → W) (hT_into : ∀ w : W, T w ∈ B)
    (K : NNReal) (hK : (K : ℝ) < 1)
    (h_lip : ∀ x ∈ B, ∀ y ∈ B, dist (T x) (T y) ≤ (K : ℝ) * dist x y) :
    ∃! w_star : W, T w_star = w_star ∧ w_star ∈ B ∧
      ∀ w ∈ B, dist w w_star ≤ dist w (T w) / (1 - (K : ℝ)) := by
  have : CompleteSpace B := hB_closed.completeSpace_coe
  have : Nonempty B := hB_nonempty.to_subtype
  let T_sub : B → B := fun x => ⟨T x.1, hT_into x.1⟩
  have hK_nn : K < 1 := by exact_mod_cast hK
  have h_contract : ContractingWith K T_sub := by
    refine ⟨hK_nn, ?_⟩
    rw [lipschitzWith_iff_dist_le_mul]
    intro x y
    exact h_lip x.1 x.2 y.1 y.2
  let x_star : B := ContractingWith.fixedPoint T_sub h_contract
  have hx_fixed_sub : T_sub x_star = x_star := ContractingWith.fixedPoint_isFixedPt h_contract
  have hx_fixed : T x_star.1 = x_star.1 := congr_arg Subtype.val hx_fixed_sub
  refine ⟨x_star.1, ⟨hx_fixed, x_star.2, ?_⟩, ?_⟩
  · intro w hw
    have h1mc : 0 < 1 - (K : ℝ) := sub_pos.mpr hK
    rw [le_div_iff₀ h1mc]
    have htri : dist w x_star.1 ≤ dist w (T w) + dist (T w) x_star.1 :=
      dist_triangle w (T w) x_star.1
    have hlip_w : dist (T w) x_star.1 ≤ (K : ℝ) * dist w x_star.1 := by
      simpa [hx_fixed] using h_lip w hw x_star.1 x_star.2
    nlinarith
  · intro y hy
    have hy_in_B : y ∈ B := hy.1 ▸ hT_into y
    have hy_sub : T_sub ⟨y, hy_in_B⟩ = ⟨y, hy_in_B⟩ := Subtype.ext hy.1
    have heq_sub : (⟨y, hy_in_B⟩ : B) = x_star :=
      ContractingWith.fixedPoint_unique h_contract hy_sub
    exact congr_arg Subtype.val heq_sub

/-- **Appendix A (Odd higher-order global contraction, Eq. A.2)**:
For every `m ≥ 3` and `0 ≤ ε ≤ 1 / (4 * m * (m - 1))`, we have `1 - m * ε ≥ 7 / 8 > 0`
and `2 * m * (m - 1) * ε / (1 - m * ε)² ≤ 32 / 49 < 1`. -/
theorem odd_higher_order_contraction_bound (m ε : ℝ) (hm : 3 ≤ m)
    (h0 : 0 ≤ ε) (heps : ε ≤ 1 / (4 * m * (m - 1))) :
    7 / 8 ≤ 1 - m * ε ∧ 2 * m * (m - 1) * ε / (1 - m * ε) ^ 2 ≤ 32 / 49 := by
  have hm_pos : 0 < m := by linarith
  have hm1_pos : 0 < m - 1 := by linarith
  have h4mm1_pos : 0 < 4 * m * (m - 1) := by positivity
  have hprod_raw := (le_div_iff₀ h4mm1_pos).mp heps
  have hprod_le : 4 * m * (m - 1) * ε ≤ 1 := by linarith
  have hnum_le : 2 * m * (m - 1) * ε ≤ 1 / 2 := by linarith
  have hmeps_le : m * ε ≤ 1 / 8 := by
    have h2 : 2 ≤ m - 1 := by linarith
    have hcmp : 8 * (m * ε) ≤ 4 * m * (m - 1) * ε := by
      have h_nonneg : 0 ≤ m * ε := by positivity
      nlinarith
    linarith
  have hden_ge : 7 / 8 ≤ 1 - m * ε := by linarith
  refine ⟨hden_ge, ?_⟩
  have hden_pos : 0 < (1 - m * ε) ^ 2 := by positivity
  rw [div_le_iff₀ hden_pos]
  have hsq : (7 / 8 : ℝ) ^ 2 ≤ (1 - m * ε) ^ 2 :=
    pow_le_pow_left₀ (by norm_num) hden_ge 2
  nlinarith

end PrismFormal
