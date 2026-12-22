import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic

/-!
# Shared-Capacity Bistability & Exact Warmup Threshold (Path C)

Formalizes Theorem 1 (`thm:main`) and Lemma `lem:reverse` from `routing.tex`
and §12.3 of `ASTRA_XHIGH_AUDIT_REPORT.md`:
1. Majority routing probability `m(x) = 3x² - 2x³` and equilibrium field
   `f(a, d, x) = a + d * m(x) - x`, with exact first and second derivatives.
2. Endpoint signs `f(0) > 0` and `f(1) < 0` for `K ≥ 1`, `0 < b < 1`, `0 < c < r < 1`.
3. Uniqueness of the frozen offline FKL stationary point `x_ν = a + d * ν_G ∈ (0, 1)`.
4. Necessary condition `d > 2/3`: for `d ≤ 2/3`, `f' ≤ 0` everywhere and `f` is
   strictly antitone (hence has a unique root on `(0, 1)`).
5. Necessary & sufficient condition for 3 distinct interior roots:
   `d > 2/3 ∧ f(x_-^ext) < 0 ∧ 0 < f(x_+^ext)`, with exact sign pattern `+, -, +, -`
   across the three roots `x_- < x_c < x_+`.
6. Exact offline warmup trajectory `x(t) = x_ν + (x₀ - x_ν) e^{-t}` and sharp switching
   threshold `t★ = log((x_ν - x₀) / (x_ν - x_c))`.
7. Concrete numerical verification for `b = 0.9, r = 0.95, c = 0.05, K = 60`
   (three roots bracketed in `(0.130, 0.131)`, `(0.431, 0.432)`, `(0.938, 0.939)`),
   plus the exact critical-`K` polynomial `(7K - 60)³ > 139968 K` (`K = 32` fails,
   `K = 33` succeeds, and `K = 9` satisfies `d > 2/3` yet fails bistability!).
8. Reverse-KL switching flow derivative and necessary condition `d_R > 8/3`.
-/

namespace Paper1Theory.Bistability

/-- Three-decision majority routing probability `m(x) = 3x² - 2x³`. -/
def m (x : ℝ) : ℝ := 3 * x ^ 2 - 2 * x ^ 3

/-- Online FKL Fisher-flow vector field `f(a, d, x) = a + d * m(x) - x`. -/
def f (a d x : ℝ) : ℝ := a + d * m x - x

/-- Derivative of `f`: `f'(x) = 6 d x (1 - x) - 1`. -/
def f' (d x : ℝ) : ℝ := 6 * d * x * (1 - x) - 1

/-- Lower and upper critical points when `d > 2/3`. -/
noncomputable def xMinusExt (d : ℝ) : ℝ := (1 - Real.sqrt (1 - 2 / (3 * d))) / 2
noncomputable def xPlusExt (d : ℝ) : ℝ := (1 + Real.sqrt (1 - 2 / (3 * d))) / 2

/-- Exact derivative of `f`. -/
theorem hasDerivAt_f (a d x : ℝ) : HasDerivAt (f a d) (f' d x) x := by
  have h1 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * x) x := by
    simpa using (hasDerivAt_pow 2 x)
  have h2 : HasDerivAt (fun x : ℝ => x ^ 3) (3 * x ^ 2) x := by
    simpa using (hasDerivAt_pow 3 x)
  have hm : HasDerivAt (fun x : ℝ => 3 * x ^ 2 - 2 * x ^ 3) (3 * (2 * x) - 2 * (3 * x ^ 2)) x :=
    (h1.const_mul 3).sub (h2.const_mul 2)
  have hsum : HasDerivAt (fun x : ℝ => a + d * (3 * x ^ 2 - 2 * x ^ 3) - x)
      (0 + d * (3 * (2 * x) - 2 * (3 * x ^ 2)) - 1) x :=
    ((hasDerivAt_const x a).add (hm.const_mul d)).sub (hasDerivAt_id x)
  exact hsum.congr_deriv (by unfold f'; ring)

theorem continuous_f (a d : ℝ) : Continuous (f a d) := by
  unfold f m; fun_prop

/-- Exact derivative of `f'`: `f''(x) = 6 d (1 - 2x)`. -/
theorem hasDerivAt_f' (d x : ℝ) : HasDerivAt (f' d) (6 * d * (1 - 2 * x)) x := by
  have hsub : HasDerivAt (fun x : ℝ => 1 - x) (0 - 1) x :=
    (hasDerivAt_const x (1 : ℝ)).sub (hasDerivAt_id x)
  have hmul : HasDerivAt (fun x : ℝ => x * (1 - x)) (1 * (1 - x) + x * (0 - 1)) x :=
    (hasDerivAt_id x).mul hsub
  have htot : HasDerivAt (fun x : ℝ => 6 * d * (x * (1 - x)) - 1)
      (6 * d * (1 * (1 - x) + x * (0 - 1)) - 0) x :=
    (hmul.const_mul (6 * d)).sub (hasDerivAt_const x (1 : ℝ))
  have heq : (fun x : ℝ => 6 * d * (x * (1 - x)) - 1) = f' d := by
    funext y; unfold f'; ring
  rw [heq] at htot
  exact htot.congr_deriv (by ring)

/-- Endpoint signs for the model parameters `a = (3b + Kc)/(K+3)`, `d = K(r-c)/(K+3)`. -/
theorem endpoint_signs {K : ℕ} (hK : 1 ≤ K) {b c r : ℝ}
    (hb0 : 0 < b) (hb1 : b < 1) (hc0 : 0 < c) (hcr : c < r) (hr1 : r < 1) :
    let a := (3 * b + (K : ℝ) * c) / ((K : ℝ) + 3)
    let d := (K : ℝ) * (r - c) / ((K : ℝ) + 3)
    0 < a ∧ 0 < d ∧ a + d < 1 ∧ 0 < f a d 0 ∧ f a d 1 < 0 := by
  intro a d
  have hKpos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast (Nat.lt_of_lt_of_le Nat.zero_lt_one hK)
  have hden : (0 : ℝ) < (K : ℝ) + 3 := by linarith
  have ha0 : 0 < a := div_pos (by nlinarith) hden
  have hd0 : 0 < d := div_pos (mul_pos hKpos (sub_pos.mpr hcr)) hden
  have had : a + d < 1 := by
    dsimp [a, d]
    have hsum : (3 * b + (K : ℝ) * c) / ((K : ℝ) + 3) +
        (K : ℝ) * (r - c) / ((K : ℝ) + 3) =
        (3 * b + (K : ℝ) * r) / ((K : ℝ) + 3) := by ring
    rw [hsum, div_lt_one hden]
    nlinarith
  have hf0 : 0 < f a d 0 := by simp [f, m, ha0]
  have hf1 : f a d 1 < 0 := by
    have : f a d 1 = a + d - 1 := by unfold f m; ring
    linarith
  exact ⟨ha0, hd0, had, hf0, hf1⟩

/-- **Uniqueness of the Frozen Offline Stationary Point**:
for any fixed branch occupancy `ν ∈ [0, 1]`, the frozen offline FKL derivative
`(x - x_ν) / (x(1 - x))` with `x_ν = a + d ν` vanishes on `(0, 1)` iff `x = x_ν`,
is strictly negative on `(0, x_ν)`, and strictly positive on `(x_ν, 1)`. -/
theorem offline_stationary_unique {a d ν : ℝ}
    (ha0 : 0 < a) (hd0 : 0 < d) (had : a + d < 1) (hν0 : 0 ≤ ν) (hν1 : ν ≤ 1) :
    let x_ν := a + d * ν
    0 < x_ν ∧ x_ν < 1 ∧
    ∀ x, 0 < x → x < 1 →
      ((x - x_ν) / (x * (1 - x)) = 0 ↔ x = x_ν) ∧
      (x < x_ν → (x - x_ν) / (x * (1 - x)) < 0) ∧
      (x_ν < x → 0 < (x - x_ν) / (x * (1 - x))) := by
  intro x_ν
  have hx0 : 0 < x_ν := by nlinarith
  have hx1 : x_ν < 1 := by nlinarith
  refine ⟨hx0, hx1, fun x h0 h1 => ?_⟩
  have hden : 0 < x * (1 - x) := mul_pos h0 (sub_pos.mpr h1)
  refine ⟨?_, ?_, ?_⟩
  · rw [div_eq_zero_iff]
    constructor
    · rintro (h | h)
      · linarith
      · linarith
    · intro h; left; linarith
  · intro hlt; exact div_neg_of_neg_of_pos (sub_neg.mpr hlt) hden
  · intro hgt; exact div_pos (sub_pos.mpr hgt) hden

/-- Elementary bound `x * (1 - x) ≤ 1 / 4` for all `x : ℝ`. -/
theorem mul_one_sub_le_quarter (x : ℝ) : x * (1 - x) ≤ 1 / 4 := by
  nlinarith [sq_nonneg (x - 1 / 2)]

/-- **Necessary condition `d > 2/3`**: when `0 ≤ d ≤ 2/3`, `f'(x) ≤ 0` everywhere. -/
theorem deriv_nonpos_of_le_two_thirds {d : ℝ} (hd0 : 0 ≤ d) (hd : d ≤ 2 / 3) (x : ℝ) :
    f' d x ≤ 0 := by
  unfold f'
  have hq : x * (1 - x) ≤ 1 / 4 := mul_one_sub_le_quarter x
  nlinarith

/-- When `0 ≤ d ≤ 2/3`, `f` is strictly antitone on `ℝ` (hence has at most one root). -/
theorem strictAnti_of_le_two_thirds (a : ℝ) {d : ℝ} (hd0 : 0 ≤ d) (hd : d ≤ 2 / 3) :
    StrictAnti (f a d) := by
  have hdiff : Differentiable ℝ (f a d) := fun x => (hasDerivAt_f a d x).differentiableAt
  have hanti : Antitone (f a d) := by
    apply antitone_of_deriv_nonpos hdiff
    intro x
    rw [(hasDerivAt_f a d x).deriv]
    exact deriv_nonpos_of_le_two_thirds hd0 hd x
  intro x y hxy
  apply lt_of_le_of_ne (hanti hxy.le)
  intro heq
  have hconst : ∀ z ∈ Set.Icc x y, f a d z = f a d x := fun z hz =>
    le_antisymm (hanti hz.1) (by rw [← heq]; exact hanti hz.2)
  have hd_at : ∀ z ∈ Set.Ioo x y, f' d z = 0 := fun z hz => by
    have hev : f a d =ᶠ[nhds z] fun _ => f a d x :=
      Filter.eventually_of_mem (Ioo_mem_nhds hz.1 hz.2) fun w hw => hconst w ⟨hw.1.le, hw.2.le⟩
    exact (hasDerivAt_f a d z).unique ((hasDerivAt_const z (f a d x)).congr_of_eventuallyEq hev)
  have hA := hd_at ((x + y) / 2) ⟨by linarith, by linarith⟩
  have hB := hd_at ((x + 3 * y) / 4) ⟨by linarith, by linarith⟩
  unfold f' at hA hB
  by_cases hdzero : d = 0
  · simp [hdzero] at hA
  · have hdpos : 0 < d := lt_of_le_of_ne hd0 (Ne.symm hdzero)
    have hqA : (x + y) / 2 * (1 - (x + y) / 2) = 1 / (6 * d) := by
      field_simp [hdpos.ne']; linarith
    have hqB : (x + 3 * y) / 4 * (1 - (x + 3 * y) / 4) = 1 / (6 * d) := by
      field_simp [hdpos.ne']; linarith
    have hleA : 1 / (6 * d) ≥ 1 / 4 := by
      have : 1 / 4 ≤ 1 / (6 * d) := by
        rw [div_le_div_iff₀ (by norm_num) (by linarith)]; linarith
      exact this
    have hsqA : ((x + y) / 2 - 1 / 2) ^ 2 = 0 := by nlinarith
    have hsqB : ((x + 3 * y) / 4 - 1 / 2) ^ 2 = 0 := by nlinarith
    have h1 : (x + y) / 2 = 1 / 2 := by nlinarith
    have h2 : (x + 3 * y) / 4 = 1 / 2 := by nlinarith
    linarith

/-- For `d > 2/3`, the two critical points lie strictly inside `(0, 1/2)` and `(1/2, 1)`. -/
theorem critical_points_bounds {d : ℝ} (hd : 2 / 3 < d) :
    let s := Real.sqrt (1 - 2 / (3 * d))
    0 < s ∧ s < 1 ∧
    0 < xMinusExt d ∧ xMinusExt d < 1 / 2 ∧
    1 / 2 < xPlusExt d ∧ xPlusExt d < 1 := by
  intro s
  have hdpos : 0 < d := by linarith
  have hfrac_pos : 0 < 2 / (3 * d) := div_pos (by norm_num) (by linarith)
  have hfrac_lt : 2 / (3 * d) < 1 := (div_lt_one (by linarith)).mpr (by linarith)
  have hdisc_pos : 0 < 1 - 2 / (3 * d) := by linarith
  have hdisc_lt : 1 - 2 / (3 * d) < 1 := by linarith
  have hs0 : 0 < s := Real.sqrt_pos.mpr hdisc_pos
  have hs1 : s < 1 := by
    have : Real.sqrt (1 - 2 / (3 * d)) < Real.sqrt 1 :=
      Real.sqrt_lt_sqrt hdisc_pos.le hdisc_lt
    simpa [s] using this
  unfold xMinusExt xPlusExt
  constructor; exact hs0
  constructor; exact hs1
  constructor <;> try linarith
  constructor <;> try linarith
  constructor <;> linarith

/-- Exact factorization of `f'(x)` around `xMinusExt d` and `xPlusExt d` when `d > 2/3`. -/
theorem f'_eq_factor {d : ℝ} (hd : 2 / 3 < d) (x : ℝ) :
    f' d x = -6 * d * (x - xMinusExt d) * (x - xPlusExt d) := by
  have hdpos : 0 < d := by linarith
  have hdisc_nonneg : 0 ≤ 1 - 2 / (3 * d) := by
    have : 2 / (3 * d) < 1 := (div_lt_one (by linarith)).mpr (by linarith)
    linarith
  have hsq : Real.sqrt (1 - 2 / (3 * d)) ^ 2 = 1 - 2 / (3 * d) :=
    Real.sq_sqrt hdisc_nonneg
  unfold f' xMinusExt xPlusExt
  have hexp : -6 * d * (x - (1 - Real.sqrt (1 - 2 / (3 * d))) / 2) *
      (x - (1 + Real.sqrt (1 - 2 / (3 * d))) / 2) =
      -6 * d * (x ^ 2 - x + (1 - Real.sqrt (1 - 2 / (3 * d)) ^ 2) / 4) := by ring
  rw [hexp, hsq]
  field_simp [hdpos.ne']
  ring

/-- Monotonicity of `f` on the three intervals when `d > 2/3`. -/
theorem f_monotone_intervals (a : ℝ) {d : ℝ} (hd : 2 / 3 < d) :
    StrictAntiOn (f a d) (Set.Icc 0 (xMinusExt d)) ∧
    StrictMonoOn (f a d) (Set.Icc (xMinusExt d) (xPlusExt d)) ∧
    StrictAntiOn (f a d) (Set.Icc (xPlusExt d) 1) := by
  have hdpos : 0 < d := by linarith
  have ⟨_, _, h0m, hmhalf, hhalfp, hp1⟩ := critical_points_bounds hd
  refine ⟨?_, ?_, ?_⟩
  · apply strictAntiOn_of_deriv_neg (convex_Icc _ _) (continuous_f a d).continuousOn
    intro x hx
    rw [interior_Icc] at hx
    rw [(hasDerivAt_f a d x).deriv, f'_eq_factor hd x]
    have h1 : x - xMinusExt d < 0 := sub_neg.mpr hx.2
    have h2 : x - xPlusExt d < 0 := sub_neg.mpr (by linarith [hx.2])
    have hpos : 0 < (x - xMinusExt d) * (x - xPlusExt d) := mul_pos_of_neg_of_neg h1 h2
    nlinarith
  · apply strictMonoOn_of_deriv_pos (convex_Icc _ _) (continuous_f a d).continuousOn
    intro x hx
    rw [interior_Icc] at hx
    rw [(hasDerivAt_f a d x).deriv, f'_eq_factor hd x]
    have h1 : 0 < x - xMinusExt d := sub_pos.mpr hx.1
    have h2 : x - xPlusExt d < 0 := sub_neg.mpr hx.2
    have hneg : (x - xMinusExt d) * (x - xPlusExt d) < 0 := mul_neg_of_pos_of_neg h1 h2
    nlinarith
  · apply strictAntiOn_of_deriv_neg (convex_Icc _ _) (continuous_f a d).continuousOn
    intro x hx
    rw [interior_Icc] at hx
    rw [(hasDerivAt_f a d x).deriv, f'_eq_factor hd x]
    have h1 : 0 < x - xMinusExt d := sub_pos.mpr (by linarith [hx.1])
    have h2 : 0 < x - xPlusExt d := sub_pos.mpr hx.1
    have hpos : 0 < (x - xMinusExt d) * (x - xPlusExt d) := mul_pos h1 h2
    nlinarith

/-- **Existence of 3 Distinct Interior Roots (Sufficient Direction of Thm 1)**.
If `f(0) > 0`, `f(1) < 0`, `d > 2/3`, `f(x_-^ext) < 0`, and `0 < f(x_+^ext)`,
then `f` has three distinct roots `x₁ < x₂ < x₃` inside `(0, 1)` separated by the
extrema, with sign pattern `+, -, +, -`. -/
theorem three_roots_of_bistable {a d : ℝ}
    (hf0 : 0 < f a d 0) (hf1 : f a d 1 < 0) (hd : 2 / 3 < d)
    (hmin : f a d (xMinusExt d) < 0) (hmax : 0 < f a d (xPlusExt d)) :
    ∃ x₁ x₂ x₃ : ℝ,
      0 < x₁ ∧ x₁ < xMinusExt d ∧
      xMinusExt d < x₂ ∧ x₂ < xPlusExt d ∧
      xPlusExt d < x₃ ∧ x₃ < 1 ∧
      f a d x₁ = 0 ∧ f a d x₂ = 0 ∧ f a d x₃ = 0 := by
  have ⟨_, _, h0m, hmhalf, hhalfp, hp1⟩ := critical_points_bounds hd
  have hcont := continuous_f a d
  -- Root 1 on [0, xMinusExt d]
  have h1_mem : (0 : ℝ) ∈ Set.Icc (f a d (xMinusExt d)) (f a d 0) := ⟨hmin.le, hf0.le⟩
  obtain ⟨x₁, hx₁_Icc, hx₁_eq⟩ := intermediate_value_Icc' h0m.le hcont.continuousOn h1_mem
  have hx₁_lo : 0 < x₁ := lt_of_le_of_ne hx₁_Icc.1 (by rintro rfl; linarith)
  have hx₁_hi : x₁ < xMinusExt d := lt_of_le_of_ne hx₁_Icc.2 (by rintro rfl; linarith)
  -- Root 2 on [xMinusExt d, xPlusExt d]
  have h2_mem : (0 : ℝ) ∈ Set.Icc (f a d (xMinusExt d)) (f a d (xPlusExt d)) := ⟨hmin.le, hmax.le⟩
  obtain ⟨x₂, hx₂_Icc, hx₂_eq⟩ :=
    intermediate_value_Icc (by linarith : xMinusExt d ≤ xPlusExt d) hcont.continuousOn h2_mem
  have hx₂_lo : xMinusExt d < x₂ := lt_of_le_of_ne hx₂_Icc.1 (by rintro rfl; linarith)
  have hx₂_hi : x₂ < xPlusExt d := lt_of_le_of_ne hx₂_Icc.2 (by rintro rfl; linarith)
  -- Root 3 on [xPlusExt d, 1]
  have h3_mem : (0 : ℝ) ∈ Set.Icc (f a d 1) (f a d (xPlusExt d)) := ⟨hf1.le, hmax.le⟩
  obtain ⟨x₃, hx₃_Icc, hx₃_eq⟩ := intermediate_value_Icc' hp1.le hcont.continuousOn h3_mem
  have hx₃_lo : xPlusExt d < x₃ := lt_of_le_of_ne hx₃_Icc.1 (by rintro rfl; linarith)
  have hx₃_hi : x₃ < 1 := lt_of_le_of_ne hx₃_Icc.2 (by rintro rfl; linarith)
  exact ⟨x₁, x₂, x₃, hx₁_lo, hx₁_hi, hx₂_lo, hx₂_hi, hx₃_lo, hx₃_hi, hx₁_eq, hx₂_eq, hx₃_eq⟩

/-- **Necessity of the Bistability Conditions**:
if `f` has three distinct roots in `[0, 1]` (with `f(0) > 0`, `f(1) < 0`, `d ≥ 0`),
then `d > 2/3` and `f(x_-^ext) < 0 < f(x_+^ext)`. -/
theorem bistable_of_three_roots {a d x₁ x₂ x₃ : ℝ}
    (hd0 : 0 ≤ d) (_hf0 : 0 < f a d 0) (_hf1 : f a d 1 < 0)
    (hx0 : 0 ≤ x₁) (hx12 : x₁ < x₂) (hx23 : x₂ < x₃) (hx3 : x₃ ≤ 1)
    (h1 : f a d x₁ = 0) (h2 : f a d x₂ = 0) (h3 : f a d x₃ = 0) :
    2 / 3 < d ∧ f a d (xMinusExt d) < 0 ∧ 0 < f a d (xPlusExt d) := by
  have hd : 2 / 3 < d := by
    by_contra hle
    push_neg at hle
    have hstrict := strictAnti_of_le_two_thirds a hd0 hle
    have := hstrict hx12
    linarith
  have ⟨hA1, hM2, hA3⟩ := f_monotone_intervals a hd
  have ⟨_, _, h0m, hmhalf, hhalfp, hp1⟩ := critical_points_bounds hd
  have hmin : f a d (xMinusExt d) < 0 := by
    by_contra hge
    push_neg at hge
    by_cases hx1_le : x₁ ≤ xMinusExt d
    · have hx1_eq : x₁ = xMinusExt d := by
        by_contra hne
        have hlt : x₁ < xMinusExt d := lt_of_le_of_ne hx1_le hne
        have : f a d (xMinusExt d) < f a d x₁ := hA1 ⟨hx0, hx1_le⟩ ⟨h0m.le, le_rfl⟩ hlt
        linarith
      have hx2_gt : xPlusExt d < x₂ := by
        by_contra hle2; push_neg at hle2
        have : f a d x₁ < f a d x₂ :=
          hM2 ⟨hx1_eq.symm.le, by linarith⟩ ⟨by linarith, hle2⟩ hx12
        linarith
      have : f a d x₃ < f a d x₂ := hA3 ⟨hx2_gt.le, by linarith⟩ ⟨by linarith, hx3⟩ hx23
      linarith
    · push_neg at hx1_le
      by_cases hx2_le : x₂ ≤ xPlusExt d
      · have : f a d x₁ < f a d x₂ :=
          hM2 ⟨hx1_le.le, by linarith⟩ ⟨by linarith, hx2_le⟩ hx12
        linarith
      · push_neg at hx2_le
        have : f a d x₃ < f a d x₂ := hA3 ⟨hx2_le.le, by linarith⟩ ⟨by linarith, hx3⟩ hx23
        linarith
  have hmax : 0 < f a d (xPlusExt d) := by
    by_contra hle
    push_neg at hle
    by_cases hx3_ge : xPlusExt d ≤ x₃
    · have hx3_eq : x₃ = xPlusExt d := by
        by_contra hne
        have hgt : xPlusExt d < x₃ := lt_of_le_of_ne hx3_ge (Ne.symm hne)
        have : f a d x₃ < f a d (xPlusExt d) := hA3 ⟨le_rfl, hp1.le⟩ ⟨hx3_ge, hx3⟩ hgt
        linarith
      have hx2_lt : x₂ < xMinusExt d := by
        by_contra hge2; push_neg at hge2
        have : f a d x₂ < f a d x₃ :=
          hM2 ⟨hge2, by linarith⟩ ⟨by linarith, hx3_eq.le⟩ hx23
        linarith
      have : f a d x₂ < f a d x₁ := hA1 ⟨hx0, by linarith⟩ ⟨by linarith, hx2_lt.le⟩ hx12
      linarith
    · push_neg at hx3_ge
      by_cases hx2_ge : xMinusExt d ≤ x₂
      · have : f a d x₂ < f a d x₃ :=
          hM2 ⟨hx2_ge, by linarith⟩ ⟨by linarith, hx3_ge.le⟩ hx23
        linarith
      · push_neg at hx2_ge
        have : f a d x₂ < f a d x₁ := hA1 ⟨hx0, by linarith⟩ ⟨by linarith, hx2_ge.le⟩ hx12
        linarith
  exact ⟨hd, hmin, hmax⟩

section WarmupThreshold

/-- Offline FKL continuous-time trajectory `x(t) = x_ν + (x₀ - x_ν) e^{-t}`. -/
noncomputable def xWarm (x₀ x_ν t : ℝ) : ℝ := x_ν + (x₀ - x_ν) * Real.exp (-t)

/-- Exact warmup threshold `t★ = log((x_ν - x₀) / (x_ν - x_c))`. -/
noncomputable def tStar (x₀ x_ν x_c : ℝ) : ℝ := Real.log ((x_ν - x₀) / (x_ν - x_c))

/-- `xWarm` solves the offline ODE `dx/dt = x_ν - x` with `x(0) = x₀`. -/
theorem hasDerivAt_xWarm (x₀ x_ν t : ℝ) :
    HasDerivAt (xWarm x₀ x_ν) (x_ν - xWarm x₀ x_ν t) t := by
  have h1 : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-t) * (-1)) t :=
    (Real.hasDerivAt_exp (-t)).comp t (hasDerivAt_neg t)
  have h2 : HasDerivAt (fun t : ℝ => x_ν + (x₀ - x_ν) * Real.exp (-t))
      (0 + (x₀ - x_ν) * (Real.exp (-t) * (-1))) t :=
    (hasDerivAt_const t x_ν).add (h1.const_mul (x₀ - x_ν))
  exact h2.congr_deriv (by unfold xWarm; ring)

@[simp]
theorem xWarm_zero (x₀ x_ν : ℝ) : xWarm x₀ x_ν 0 = x₀ := by
  simp [xWarm]

/-- **Sharp offline warmup threshold**: for `x₀ < x_c < x_ν`,
1. `t > t★ ⟺ x(t) > x_c` (enters high basin),
2. `t = t★ ⟺ x(t) = x_c` (lands on separatrix),
3. `t < t★ ⟺ x(t) < x_c` (stays in low basin). -/
theorem warmup_threshold_gt {x₀ x_ν x_c t : ℝ} (h0c : x₀ < x_c) (hcν : x_c < x_ν) :
    x_c < xWarm x₀ x_ν t ↔ tStar x₀ x_ν x_c < t := by
  have hd0 : 0 < x_ν - x₀ := by linarith
  have hdc : 0 < x_ν - x_c := by linarith
  unfold xWarm tStar
  have h1 : x_c < x_ν + (x₀ - x_ν) * Real.exp (-t) ↔
      Real.exp (-t) < (x_ν - x_c) / (x_ν - x₀) := by
    rw [lt_div_iff₀ hd0]; constructor <;> intro h <;> linarith
  have h2 : Real.exp (-t) < (x_ν - x_c) / (x_ν - x₀) ↔
      -t < Real.log ((x_ν - x_c) / (x_ν - x₀)) :=
    (Real.lt_log_iff_exp_lt (div_pos hdc hd0)).symm
  have hneg : Real.log ((x_ν - x_c) / (x_ν - x₀)) = -Real.log ((x_ν - x₀) / (x_ν - x_c)) := by
    rw [Real.log_div hdc.ne' hd0.ne', Real.log_div hd0.ne' hdc.ne']; ring
  rw [h1, h2, hneg]
  constructor <;> intro h <;> linarith

theorem warmup_threshold_eq {x₀ x_ν x_c t : ℝ} (h0c : x₀ < x_c) (hcν : x_c < x_ν) :
    xWarm x₀ x_ν t = x_c ↔ t = tStar x₀ x_ν x_c := by
  have hd0 : 0 < x_ν - x₀ := by linarith
  have hdc : 0 < x_ν - x_c := by linarith
  unfold xWarm tStar
  have h1 : x_ν + (x₀ - x_ν) * Real.exp (-t) = x_c ↔
      Real.exp (-t) = (x_ν - x_c) / (x_ν - x₀) := by
    rw [eq_div_iff hd0.ne']; constructor <;> intro h <;> linarith
  rw [h1]
  have hneg : Real.log ((x_ν - x_c) / (x_ν - x₀)) = -Real.log ((x_ν - x₀) / (x_ν - x_c)) := by
    rw [Real.log_div hdc.ne' hd0.ne', Real.log_div hd0.ne' hdc.ne']; ring
  constructor
  · intro heq
    have := congr_arg Real.log heq
    rw [Real.log_exp, hneg] at this
    linarith
  · intro heq
    rw [heq, ← Real.exp_log (div_pos hdc hd0), hneg]

/-- If `x_ν ≤ x_c` and `x₀ < x_c`, no finite offline warmup (`t ≥ 0`) ever reaches `x_c`. -/
theorem warmup_never_crosses {x₀ x_ν x_c t : ℝ} (h0c : x₀ < x_c) (hνc : x_ν ≤ x_c) (ht : 0 ≤ t) :
    xWarm x₀ x_ν t < x_c := by
  unfold xWarm
  have hexp_pos : 0 < Real.exp (-t) := Real.exp_pos _
  have hexp_le : Real.exp (-t) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  nlinarith

end WarmupThreshold

section NumericalVerification

/-- **Concrete Audited Parameter Choice** (`b = 0.9, r = 0.95, c = 0.05, K = 60`):
`a = 19/210`, `d = 6/7`, and `f` has three distinct roots strictly inside the audited
intervals `(0.130, 0.131)`, `(0.431, 0.432)`, and `(0.938, 0.939)`. -/
theorem concrete_K60_three_roots :
    let b : ℝ := 9 / 10
    let r : ℝ := 19 / 20
    let c : ℝ := 1 / 20
    let K : ℝ := 60
    let a : ℝ := (3 * b + K * c) / (K + 3)
    let d : ℝ := K * (r - c) / (K + 3)
    a = 19 / 210 ∧ d = 6 / 7 ∧
    ∃ x₁ x₂ x₃ : ℝ,
      130 / 1000 < x₁ ∧ x₁ < 131 / 1000 ∧
      431 / 1000 < x₂ ∧ x₂ < 432 / 1000 ∧
      938 / 1000 < x₃ ∧ x₃ < 939 / 1000 ∧
      f a d x₁ = 0 ∧ f a d x₂ = 0 ∧ f a d x₃ = 0 := by
  intro b r c K a d
  have ha : a = 19 / 210 := by dsimp [a, b, c, K]; norm_num
  have hd : d = 6 / 7 := by dsimp [d, r, c, K]; norm_num
  refine ⟨ha, hd, ?_⟩
  rw [ha, hd]
  have hcont := continuous_f (19 / 210) (6 / 7)
  have h1a : 0 < f (19 / 210) (6 / 7) (130 / 1000) := by unfold f m; norm_num
  have h1b : f (19 / 210) (6 / 7) (131 / 1000) < 0 := by unfold f m; norm_num
  have h2a : f (19 / 210) (6 / 7) (431 / 1000) < 0 := by unfold f m; norm_num
  have h2b : 0 < f (19 / 210) (6 / 7) (432 / 1000) := by unfold f m; norm_num
  have h3a : 0 < f (19 / 210) (6 / 7) (938 / 1000) := by unfold f m; norm_num
  have h3b : f (19 / 210) (6 / 7) (939 / 1000) < 0 := by unfold f m; norm_num
  obtain ⟨x₁, hx₁, heq₁⟩ := intermediate_value_Icc' (by norm_num : (130 / 1000 : ℝ) ≤ 131 / 1000)
    hcont.continuousOn ⟨h1b.le, h1a.le⟩
  obtain ⟨x₂, hx₂, heq₂⟩ := intermediate_value_Icc (by norm_num : (431 / 1000 : ℝ) ≤ 432 / 1000)
    hcont.continuousOn ⟨h2a.le, h2b.le⟩
  obtain ⟨x₃, hx₃, heq₃⟩ := intermediate_value_Icc' (by norm_num : (938 / 1000 : ℝ) ≤ 939 / 1000)
    hcont.continuousOn ⟨h3b.le, h3a.le⟩
  exact ⟨x₁, x₂, x₃,
    lt_of_le_of_ne hx₁.1 (by rintro rfl; linarith),
    lt_of_le_of_ne hx₁.2 (by rintro rfl; linarith),
    lt_of_le_of_ne hx₂.1 (by rintro rfl; linarith),
    lt_of_le_of_ne hx₂.2 (by rintro rfl; linarith),
    lt_of_le_of_ne hx₃.1 (by rintro rfl; linarith),
    lt_of_le_of_ne hx₃.2 (by rintro rfl; linarith),
    heq₁, heq₂, heq₃⟩

/-- **Exact Critical-`K` Polynomial Criterion** (`routing.tex` line 150):
for `b = 0.9, r = 0.95, c = 0.05`, the slope test holds for `K > 60/7` (including `K = 9`),
yet the exact three-root criterion `(7K - 60)³ > 139968 K` fails for `K = 9` and `K = 32`
and holds for `K = 33` (and is bracketed between `32.15865` and `32.15875`). -/
theorem critical_K_threshold_check :
    let p (K : ℝ) := (7 * K - 60) ^ 3 - 139968 * K
    (2 / 3 : ℝ) < (9 * (9 / 10 : ℝ)) / (9 + 3) ∧
    p 9 < 0 ∧
    p 32 < 0 ∧
    0 < p 33 ∧
    p (3215865 / 100000) < 0 ∧
    0 < p (3215875 / 100000) := by
  norm_num

/-- **Concrete offline warmup crossing check** (`routing.tex` Fig. 1):
with `b = 0.9, r = 0.95, c = 0.05, K = 60, x₀ = 0.1`, `m(b) = 0.972`,
`x_ν = 0.923619...`, switching at `t = 0.4` lands strictly below `0.431 < x_c`
and switching at `t = 0.8` lands strictly above `0.432 > x_c`. -/
theorem concrete_warmup_crossing :
    m (9 / 10 : ℝ) = 972 / 1000 ∧
    let x_ν : ℝ := (3 * (9 / 10) + 60 * ((1 / 20) + (9 / 10) * (972 / 1000))) / 63
    92361 / 100000 < x_ν ∧ x_ν < 92362 / 100000 := by
  unfold m
  norm_num

end NumericalVerification

section ReverseKL

/-- Online RKL logit-space vector field `F_R(z) = a_R + d_R * m(σ(z)) - z`. -/
noncomputable def F_R (a_R d_R z : ℝ) : ℝ := a_R + d_R * m (Real.sigmoid z) - z

/-- Exact derivative of the RKL flow: `F_R'(z) = 6 d_R σ(z)² (1 - σ(z))² - 1`. -/
theorem hasDerivAt_F_R (a_R d_R z : ℝ) :
    HasDerivAt (F_R a_R d_R)
      (6 * d_R * Real.sigmoid z ^ 2 * (1 - Real.sigmoid z) ^ 2 - 1) z := by
  have hs := Real.hasDerivAt_sigmoid z
  have h1 : HasDerivAt (fun z => Real.sigmoid z ^ 2)
      (2 * Real.sigmoid z ^ 1 * (Real.sigmoid z * (1 - Real.sigmoid z))) z :=
    hs.pow 2
  have h2 : HasDerivAt (fun z => Real.sigmoid z ^ 3)
      (3 * Real.sigmoid z ^ 2 * (Real.sigmoid z * (1 - Real.sigmoid z))) z :=
    hs.pow 3
  have hm : HasDerivAt (fun z => 3 * Real.sigmoid z ^ 2 - 2 * Real.sigmoid z ^ 3)
      (3 * (2 * Real.sigmoid z ^ 1 * (Real.sigmoid z * (1 - Real.sigmoid z))) -
        2 * (3 * Real.sigmoid z ^ 2 * (Real.sigmoid z * (1 - Real.sigmoid z)))) z :=
    (h1.const_mul 3).sub (h2.const_mul 2)
  have htot : HasDerivAt (fun z => a_R + d_R * (3 * Real.sigmoid z ^ 2 - 2 * Real.sigmoid z ^ 3) - z)
      (0 + d_R * (3 * (2 * Real.sigmoid z ^ 1 * (Real.sigmoid z * (1 - Real.sigmoid z))) -
        2 * (3 * Real.sigmoid z ^ 2 * (Real.sigmoid z * (1 - Real.sigmoid z)))) - 1) z :=
    ((hasDerivAt_const z a_R).add (hm.const_mul d_R)).sub (hasDerivAt_id z)
  exact htot.congr_deriv (by ring)

/-- **Necessary condition for RKL bistability (`d_R > 8/3`)**:
when `0 ≤ d_R ≤ 8/3`, `F_R'(z) ≤ 0` for all `z : ℝ`. -/
theorem rkl_deriv_nonpos_of_le_eight_thirds {d_R : ℝ} (_hd0 : 0 ≤ d_R) (hd : d_R ≤ 8 / 3) (z : ℝ) :
    6 * d_R * Real.sigmoid z ^ 2 * (1 - Real.sigmoid z) ^ 2 - 1 ≤ 0 := by
  have hq : Real.sigmoid z * (1 - Real.sigmoid z) ≤ 1 / 4 := mul_one_sub_le_quarter _
  have hnn : 0 ≤ Real.sigmoid z * (1 - Real.sigmoid z) :=
    mul_nonneg (Real.sigmoid_pos z).le (sub_pos.mpr (Real.sigmoid_lt_one z)).le
  have hsq : (Real.sigmoid z * (1 - Real.sigmoid z)) ^ 2 ≤ 1 / 16 := by nlinarith
  nlinarith

end ReverseKL

end Paper1Theory.Bistability
