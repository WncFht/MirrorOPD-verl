import Mathlib.MeasureTheory.Measure.Basic
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.Tactic

/-!
# Strict-Completion Decomposition

Formalizes the exact identity `A_strict = R - U` from §19 of `ASTRA_XHIGH_AUDIT_REPORT.md`
and `stopping.tex` Eq. `\eqref{eq:strict}`, together with the difference decomposition
`ΔA_strict = ΔR - ΔU`.
-/

namespace Paper1Theory.StrictCompletion

open MeasureTheory

/-- Measure-theoretic additive identity: for any events `Y` and `N`,
`μ(Y ∩ N) + μ(Y ∩ Nᶜ) = μ(Y)` whenever `N` is measurable (in fact `NullMeasurableSet`). -/
theorem strict_add_unfinished {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    {Y N : Set Ω} (hN : MeasurableSet N) :
    μ (Y ∩ N) + μ (Y ∩ Nᶜ) = μ Y := by
  have h := measure_inter_add_sdiff (μ := μ) Y hN
  simpa [Set.diff_eq] using h

/-- Real-valued probability identity: `A_strict = R - U`. -/
theorem strict_eq_raw_sub_unfinished {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    {Y N : Set Ω} (hN : MeasurableSet N) (hY : μ Y ≠ ⊤) :
    (μ (Y ∩ N)).toReal = (μ Y).toReal - (μ (Y ∩ Nᶜ)).toReal := by
  have hadd := strict_add_unfinished μ (Y := Y) hN
  have h1 : μ (Y ∩ N) ≠ ⊤ :=
    ne_top_of_le_ne_top hY (measure_mono Set.inter_subset_left)
  have h2 : μ (Y ∩ Nᶜ) ≠ ⊤ :=
    ne_top_of_le_ne_top hY (measure_mono Set.inter_subset_left)
  have hreal : (μ (Y ∩ N)).toReal + (μ (Y ∩ Nᶜ)).toReal = (μ Y).toReal := by
    rw [← ENNReal.toReal_add h1 h2, hadd]
  linarith

/-- Probability-measure specialization of `A_strict = R - U`. -/
theorem strict_eq_raw_sub_unfinished_prob {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] {Y N : Set Ω} (hN : MeasurableSet N) :
    (μ (Y ∩ N)).toReal = (μ Y).toReal - (μ (Y ∩ Nᶜ)).toReal :=
  strict_eq_raw_sub_unfinished μ hN (measure_ne_top μ Y)

/-- Difference decomposition: `ΔA_strict = ΔR - ΔU`. -/
theorem delta_strict_eq_delta_raw_sub_delta_unfinished
    (A_c A_w R_c R_w U_c U_w : ℝ)
    (hc : A_c = R_c - U_c) (hw : A_w = R_w - U_w) :
    A_w - A_c = (R_w - R_c) - (U_w - U_c) := by
  linarith

/-- Audited arithmetic check for Qwen3-1.7B Base u320 (Math5, percentage points):
`ΔR = 5.0865`, `ΔU = -27.6385`, `ΔA_strict = 32.7250`, and `-ΔU / ΔA_strict ∈ (0.8445, 0.8447)`. -/
theorem base_u320_decomposition_check :
    let dR : ℝ := 5.0865
    let dU : ℝ := -27.6385
    let dA : ℝ := dR - dU
    dA = 32.7250 ∧ 0.8445 < -dU / dA ∧ -dU / dA < 0.8447 := by
  norm_num

end Paper1Theory.StrictCompletion
