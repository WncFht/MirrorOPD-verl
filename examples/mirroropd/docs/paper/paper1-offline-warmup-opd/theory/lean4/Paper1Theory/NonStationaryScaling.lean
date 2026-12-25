import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

namespace NonStationaryScaling

open Finset

variable {ι : Type*} (s : Finset ι) (q r f g : ι → ℝ)

theorem riskChange :
    (∑ i ∈ s, r i * g i) - (∑ i ∈ s, q i * f i) =
      (∑ i ∈ s, q i * (g i - f i)) + ∑ i ∈ s, (r i - q i) * g i := by
  rw [← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

theorem driftBound (B : ℝ) (h : ∀ i ∈ s, |g i| ≤ B) :
    |∑ i ∈ s, (r i - q i) * g i| ≤ (∑ i ∈ s, |r i - q i|) * B := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rw [sum_mul]
  apply sum_le_sum
  intro i hi
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (h i hi) (abs_nonneg _)

theorem reversal (a b d e : ℝ) :
    (b < a ∧ a + d < b + e) ↔ (0 < a - b ∧ a - b < e - d) := by
  constructor <;> rintro ⟨h, k⟩ <;> constructor <;> linarith

theorem scoreDrop (p t h k : ℝ) :
    t * k < p * h ↔ (p - t) * k > p * (k - h) := by
  constructor <;> intro h1 <;> nlinarith

-- a,b are two positive envelope values; d,e are signed excesses.
theorem slopeCorrection (a b d e w : ℝ) (ha : 0 < a) (hb : 0 < b)
    (hd : 0 < a + d) (he : 0 < b + e) :
    (Real.log (a + d) - Real.log (b + e)) / w =
      (Real.log a - Real.log b) / w +
      (Real.log ((a + d) / a) - Real.log ((b + e) / b)) / w := by
  rw [Real.log_div hd.ne' ha.ne', Real.log_div he.ne' hb.ne']
  ring

theorem flatter (a b d e w : ℝ) (ha : 0 < a) (hb : 0 < b)
    (hd : 0 < a + d) (he : 0 < b + e) (hw : 0 < w) :
    (Real.log (a + d) - Real.log (b + e)) / w < (Real.log a - Real.log b) / w ↔
      d / a < e / b := by
  rw [slopeCorrection a b d e w ha hb hd he, add_lt_iff_neg_left,
    div_lt_iff₀ hw, zero_mul, sub_neg, Real.log_lt_log_iff (div_pos hd ha) (div_pos he hb)]
  rw [add_div, add_div, div_self ha.ne', div_self hb.ne', add_lt_add_iff_left]

-- x is log time and z is log LR. k is the log relative excess.
theorem clock (A α x z₀ z₁ k₀ k₁ : ℝ) (hα : 0 < α) (hz : z₀ < z₁) :
    let p := ((A - α * (x + z₀) + k₀) - (A - α * (x + z₁) + k₁)) /
      (α * (z₁ - z₀))
    p = 1 - (k₁ - k₀) / (α * (z₁ - z₀)) ∧ (p < 1 ↔ k₀ < k₁) := by
  have h := mul_pos hα (sub_pos.mpr hz)
  dsimp
  constructor
  · field_simp
    ring
  · rw [div_lt_iff₀ h]
    constructor <;> intro h1 <;> nlinarith

-- A batch-specific bias is held fixed throughout one outer.
theorem reuseBlock (x : ℕ → ℝ) (a η b : ℝ)
    (h : ∀ j, x (j + 1) = a * x j - η * b) (n : ℕ) :
    x n = a ^ n * x 0 - η * b * ∑ j ∈ range n, a ^ j := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [h, ih, pow_succ, sum_range_succ']
    simp_rw [pow_succ, ← Finset.sum_mul]
    ring

theorem riskExcess (a x b d v : ℝ) :
    (a * x - b - d)^2 + v = a^2 * x^2 + (b + d)^2 - 2 * a * x * (b + d) + v := by
  ring

theorem correlatedNoise (n σ ρ : ℝ) (hn : 0 < n) :
    (n * σ + n * (n - 1) * ρ * σ) / n^2 = σ * (ρ + (1 - ρ) / n) := by
  field_simp
  ring

theorem positiveFloor (a b c w : ℝ) (hb : 0 < b) (h : b < a)
    (hc : 0 < c) (hw : 0 < w) :
    (Real.log (a + c) - Real.log (b + c)) / w < (Real.log a - Real.log b) / w := by
  have ha := hb.trans h
  rw [flatter a b c c w ha hb (by positivity) (by positivity) hw]
  exact div_lt_div_of_pos_left hc hb h

-- Finite weighted second moment with zero-mean noise, no independence assumption.
theorem centeredRisk (x : ℝ) (mass : ∑ i ∈ s, q i = 1)
    (center : ∑ i ∈ s, q i * f i = 0) :
    (∑ i ∈ s, q i * (x + f i)^2) = x^2 + ∑ i ∈ s, q i * f i ^ 2 := by
  calc
    _ = ∑ i ∈ s, (q i * x^2 + (2*x) * (q i * f i) + q i * f i^2) :=
      sum_congr rfl fun i _ => by ring
    _ = _ := by rw [sum_add_distrib, sum_add_distrib, ← sum_mul, ← mul_sum, mass, center]; ring

theorem fixedBankChange (a b c d : ℝ) :
    (d - c) = (b - a) + ((d - b) - (c - a)) := by ring

#print axioms positiveFloor
#print axioms centeredRisk
#print axioms fixedBankChange
#print axioms riskChange
#print axioms driftBound
#print axioms reversal
#print axioms scoreDrop
#print axioms slopeCorrection
#print axioms flatter
#print axioms clock
#print axioms reuseBlock
#print axioms riskExcess
#print axioms correlatedNoise

end NonStationaryScaling
