import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Tightened Conditional Stability Certificate & Sign/Rotation Counterexamples

Formalizes §2.2 and §2.3 of `ASTRA_XHIGH_AUDIT_REPORT.md` (Cor 1 Fix):
1. Tightened contraction factor: if `0 < μ ≤ L`, `0 ≤ γ < μ`, and `0 < η < 2 / (L + γ)`,
   then `max |1 - η * μ| |1 - η * L| + η * γ < 1`.
2. Recovery of `2 / L` when `γ = 0`.
3. Old Cor 1 bound `2(μ - γ)/(L + γ)^2` is strictly looser than `2/(L + γ)`.
4. Worst-case step-size ratio `(2 / L) / (2 / (L + γ)) < 2`.
5. Three sign/rotation counterexamples:
   - `H = 1, Γ = 2`: `|Γ| > μ` yet `J_G = 3` contracts for `η ∈ (0, 2/3)`.
   - `H = 1, Γ = -9/10`: restoring force shrinks, yet discrete step-size limit grows from `2` to `20`.
   - 2D rotation `H = h I, Γ = [[0, -a], [a, 0]]`: exact contraction iff `0 < η < 2h / (h^2 + a^2)`.
-/

namespace Paper1Theory.Stability

/-- **Tightened Conditional Stability Certificate (Cor 1 Fix)**.
If `0 < μ ≤ L`, `0 ≤ γ < μ`, and `0 < η < 2 / (L + γ)`, then the worst-case
online contraction factor `max |1 - η * μ| |1 - η * L| + η * γ` is strictly less than `1`. -/
theorem tightened_stability_bound {μ L γ η : ℝ}
    (hμ : 0 < μ) (hμL : μ ≤ L) (hγ0 : 0 ≤ γ) (hγμ : γ < μ)
    (hη0 : 0 < η) (hη : η < 2 / (L + γ)) :
    max |1 - η * μ| |1 - η * L| + η * γ < 1 := by
  have hLg_pos : 0 < L + γ := by linarith
  have hηLg : η * (L + γ) < 2 := (lt_div_iff₀ hLg_pos).mp hη
  have hημg : η * (μ + γ) < 2 := by nlinarith
  have hμ_bound : |1 - η * μ| + η * γ < 1 := by
    have h1 : 1 - η * μ + η * γ < 1 := by nlinarith
    have h2 : -(1 - η * μ) + η * γ < 1 := by nlinarith
    rcases le_or_gt 0 (1 - η * μ) with hpos | hneg
    · rw [abs_of_nonneg hpos]; exact h1
    · rw [abs_of_neg hneg]; exact h2
  have hL_bound : |1 - η * L| + η * γ < 1 := by
    have h1 : 1 - η * L + η * γ < 1 := by nlinarith
    have h2 : -(1 - η * L) + η * γ < 1 := by nlinarith
    exact by
      rcases le_or_gt 0 (1 - η * L) with hpos | hneg
      · rw [abs_of_nonneg hpos]; exact h1
      · rw [abs_of_neg hneg]; exact h2
  linarith [max_lt (by linarith : |1 - η * μ| < 1 - η * γ) (by linarith : |1 - η * L| < 1 - η * γ)]

/-- Sharpness: at the boundary `η = 2 / (L + γ)` (with `0 ≤ γ < L`), the upper endpoint
reaches equality `|1 - η * L| + η * γ = 1`, so strict contraction fails. -/
theorem tightened_stability_sharp {L γ : ℝ} (hγ0 : 0 ≤ γ) (hγL : γ < L) :
    let η := 2 / (L + γ)
    |1 - η * L| + η * γ = 1 := by
  intro η
  have hLg_pos : 0 < L + γ := by linarith
  have hneg : 1 - η * L ≤ 0 := by
    dsimp [η]
    have h : 2 * L ≥ L + γ := by linarith
    have : 2 / (L + γ) * L = 2 * L / (L + γ) := by ring
    rw [this, sub_nonpos, le_div_iff₀ hLg_pos]
    linarith
  rw [abs_of_nonpos hneg]
  dsimp [η]
  field_simp [hLg_pos.ne']
  ring

/-- Setting `γ = 0` recovers the exact offline step-size threshold `0 < η < 2 / L`. -/
theorem recovers_offline_bound {μ L η : ℝ} (hμ : 0 < μ) (hμL : μ ≤ L)
    (hη0 : 0 < η) (hη : η < 2 / L) :
    max |1 - η * μ| |1 - η * L| < 1 := by
  have h := tightened_stability_bound (γ := 0) hμ hμL le_rfl hμ hη0 (by simpa using hη)
  simpa using h

/-- The old Cor 1 bound `2(μ - γ)/(L + γ)^2` is strictly looser than `2/(L + γ)`. -/
theorem old_cor1_strictly_looser {μ L γ : ℝ} (hμ : 0 < μ) (hμL : μ ≤ L)
    (hγ0 : 0 ≤ γ) (hγμ : γ < μ) (hstrict : γ > 0 ∨ μ < L) :
    2 * (μ - γ) / (L + γ) ^ 2 < 2 / (L + γ) := by
  have hLg_pos : 0 < L + γ := by linarith
  rw [div_lt_div_iff₀ (pow_pos hLg_pos 2) hLg_pos]
  rcases hstrict with hγpos | hlt <;> nlinarith

/-- Worst-case safe step-size ratio between offline (`2/L`) and tightened online (`2/(L+γ)`)
is strictly less than `2` whenever `γ < μ ≤ L`. -/
theorem step_size_ratio_lt_two {μ L γ : ℝ} (hμ : 0 < μ) (hμL : μ ≤ L)
    (hγ0 : 0 ≤ γ) (hγμ : γ < μ) :
    (2 / L) / (2 / (L + γ)) < 2 := by
  have hL : 0 < L := lt_of_lt_of_le hμ hμL
  have hLg : 0 < L + γ := by linarith
  have hratio : (2 / L) / (2 / (L + γ)) = (L + γ) / L := by
    field_simp [hL.ne', hLg.ne']
  rw [hratio, div_lt_iff₀ hL]
  linarith

/-- Counterexample 1: `H = 1`, `Γ = 2`. Here `|Γ| > μ = 1`, yet `J_G = 3` contracts
strictly for all `η ∈ (0, 2/3)`. -/
theorem counterexample_large_positive_feedback {η : ℝ} (hη0 : 0 < η) (hη : η < 2 / 3) :
    let H : ℝ := 1
    let Γ : ℝ := 2
    |Γ| > H ∧ |1 - η * (H + Γ)| < 1 := by
  refine ⟨by norm_num, ?_⟩
  rw [abs_lt]
  constructor <;> linarith

/-- Counterexample 2: `H = 1`, `Γ = -9/10`. Negative feedback weakens the restoring force
from `1` to `1/10`, yet enlarges the discrete stability limit from `2` to `20`. -/
theorem counterexample_negative_feedback_widens_step {η : ℝ} (hη0 : 0 < η) (hη : η < 20) :
    let H : ℝ := 1
    let Γ : ℝ := -(9 / 10)
    H + Γ < H ∧ |1 - η * (H + Γ)| < 1 := by
  refine ⟨by norm_num, ?_⟩
  rw [abs_lt]
  constructor <;> linarith

/-- Counterexample 3 (2D skew-symmetric rotation): for `H = h I` and `Γ = [[0, -a], [a, 0]]`,
the squared operator norm of `I - η (H + Γ)` equals `(1 - η h)^2 + η^2 a^2`, and
it is strictly less than `1` iff `0 < η < 2h / (h^2 + a^2)`. -/
theorem rotation_squared_norm_eq (h a η x y : ℝ) :
    let x' := x - η * (h * x - a * y)
    let y' := y - η * (a * x + h * y)
    x' ^ 2 + y' ^ 2 = ((1 - η * h) ^ 2 + η ^ 2 * a ^ 2) * (x ^ 2 + y ^ 2) := by
  dsimp
  ring

/-- Exact discrete stability window for the 2D rotation feedback:
`(1 - η h)^2 + η^2 a^2 < 1 ↔ 0 < η ∧ η < 2 h / (h^2 + a^2)`. -/
theorem rotation_stability_iff {h a η : ℝ} (hh : 0 < h) :
    (1 - η * h) ^ 2 + η ^ 2 * a ^ 2 < 1 ↔ 0 < η ∧ η < 2 * h / (h ^ 2 + a ^ 2) := by
  have hden : 0 < h ^ 2 + a ^ 2 := by positivity
  have hfac : (1 - η * h) ^ 2 + η ^ 2 * a ^ 2 - 1 = η * (η * (h ^ 2 + a ^ 2) - 2 * h) := by
    ring
  constructor
  · intro hlt
    have hprod : η * (η * (h ^ 2 + a ^ 2) - 2 * h) < 0 := by linarith
    rcases mul_neg_iff.mp hprod with ⟨hpos, hneg⟩ | ⟨hneg, hpos⟩
    · exact ⟨hpos, (lt_div_iff₀ hden).mpr (by linarith)⟩
    · exfalso; nlinarith
  · rintro ⟨hpos, hlt⟩
    have hneg : η * (h ^ 2 + a ^ 2) - 2 * h < 0 := by
      have := (lt_div_iff₀ hden).mp hlt
      linarith
    have hprod : η * (η * (h ^ 2 + a ^ 2) - 2 * h) < 0 := mul_neg_of_pos_of_neg hpos hneg
    linarith

end Paper1Theory.Stability
