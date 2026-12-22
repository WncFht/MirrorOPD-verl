module

public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Sigmoid
public import Mathlib.Algebra.Order.Chebyshev
public import Mathlib.Tactic

/-!
Finite-window distillation models. All assumptions about the measured trajectories
are kept outside the theorems. In particular, no identification of an empirical
optimizer with the scalar recursions is assumed.
-/
public section
namespace Paper1Theory.UnifiedTheory

open Finset Real
noncomputable section

/-- Three geometrically spaced budgets remove a constant offset exactly. -/
theorem ratio_without_floor (f A r : ℝ) (hA : A ≠ 0) (hr : r ≠ 1) :
    ((f + A*r) - (f + A*r^2)) / ((f + A) - (f + A*r)) = r := by
  apply (div_eq_iff (by
    rw [show f + A - (f + A*r) = A*(1-r) by ring]
    exact mul_ne_zero hA (sub_ne_zero.mpr (Ne.symm hr)))).2
  ring

/-- The same two measurements allow arbitrary geometric factors with
a nonnegative floor up to the observed ratio. -/
theorem two_point_ambiguity {x y r : ℝ} (hy : y < x) (hr : r < 1)
    (h : x*r ≤ y) :
    ∃ f A : ℝ, 0 ≤ f ∧ 0 < A ∧ f + A = x ∧ f + A*r = y := by
  refine ⟨(y-x*r)/(1-r), (x-y)/(1-r), div_nonneg (by linarith) (by linarith),
    div_pos (by linarith) (by linarith), ?_, ?_⟩ <;>
    have hne : 1-r ≠ 0 := by linarith
  all_goals field_simp; ring

/-- Rank bands with rate exp(-a*j), mass exp(-c*j), and log time x.
The number of bands is finite. -/
def spectrum (a c x : ℝ) (N : ℕ) : ℝ :=
  ∑ j ∈ range N, exp (-c*j - exp (x-a*j))

def scaled (a c v : ℝ) (k n : ℕ) : ℝ :=
  ∑ j ∈ range (n+1+k), exp (c*(k-(j:ℝ)) - exp (a*(k-(j:ℝ))+v))

theorem spectrum_scale (a c v : ℝ) (k n : ℕ) :
    scaled a c v k n = exp (c*k) * spectrum a c (a*k+v) (n+1+k) := by
  unfold scaled spectrum
  rw [Finset.mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [← Real.exp_add]
  congr 1
  ring_nf

theorem scaled_shift (a c v : ℝ) (k n : ℕ) :
    scaled a c v (k+1) n =
      scaled a c v k n + exp (c*(k+1:ℝ)-exp (a*(k+1:ℝ)+v)) := by
  unfold scaled
  rw [← Nat.add_assoc, sum_range_succ']
  simp only [Nat.cast_add, Nat.cast_one, Nat.cast_zero, sub_zero, add_sub_add_right_eq_sub]

theorem exp_tail_sum {c : ℝ} (hc : 0 < c) (n : ℕ) :
    (∑ j ∈ range n, exp (-c*j)) ≤ 1/(1-exp (-c)) := by
  have he : 0 < 1-exp (-c) := sub_pos.mpr (Real.exp_lt_one_iff.mpr (by linarith))
  apply (le_div_iff₀ he).mpr
  have e : (∑ j ∈ range n, exp (-c*j)) * (1-exp (-c)) = 1-exp (-c*n) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ, add_mul, ih, Nat.cast_succ, mul_add, mul_one, Real.exp_add]
      ring
  rw [e]
  exact sub_le_self _ (exp_pos _).le

/-- A tangent to exp gives a summable bound for the already learned bands. -/
theorem fast_band {a c v i : ℝ} (ha : 0 < a) (hc : 0 < c) (hv : 0 ≤ v) :
    exp (c*i - exp (a*i+v)) ≤
      exp (((c+1)/a)*(log ((c+1)/a)-1)) * exp (-1*i) := by
  let q := (c+1)/a
  have hq : 0 < q := by unfold q; positivity
  have hqa : q*a = c+1 := div_mul_cancel₀ _ ha.ne'
  have h := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (a*i+v-log q)) hq.le
  rw [Real.exp_sub, Real.exp_log hq, mul_div_cancel₀ _ hq.ne'] at h
  rw [← Real.exp_add, Real.exp_le_exp]
  change c*i - _ ≤ q*(log q-1)+ _
  nlinarith [mul_nonneg hq.le hv, congrArg (fun z : ℝ => z*i) hqa]

def fastConst (a c : ℝ) := exp (((c+1)/a)*(log ((c+1)/a)-1))

theorem scaled_bounds {a c v : ℝ} (ha : 0 < a) (hc : 0 < c)
    (hv : 0 ≤ v) (hva : v ≤ a) (k n : ℕ) :
    exp (-exp a) ≤ scaled a c v k n ∧
    scaled a c v k n ≤ 1/(1-exp (-c)) +
      fastConst a c * ∑ i ∈ range (k+1), exp (-1*i) := by
  induction k with
  | zero =>
    constructor
    · unfold scaled
      rw [sum_range_succ']
      simp only [Nat.cast_zero, sub_self, mul_zero, zero_add, zero_sub]
      have h : exp (-exp a) ≤ exp (-exp v) := by gcongr
      exact le_add_of_nonneg_of_le (sum_nonneg fun _ _ => (exp_pos _).le) h
    · have h : scaled a c v 0 n ≤ ∑ j ∈ range (n+1), exp (-c*j) := by
        unfold scaled
        refine sum_le_sum fun j _ => ?_
        simp only [Nat.cast_zero, zero_sub, mul_neg, neg_mul]
        exact Real.exp_le_exp.mpr (sub_le_self _ (exp_pos _).le)
      refine (h.trans (exp_tail_sum hc _)).trans (le_add_of_nonneg_right ?_)
      exact mul_nonneg (exp_pos _).le (sum_nonneg fun _ _ => (exp_pos _).le)
  | succ k ih =>
    rw [scaled_shift]
    constructor
    · exact ih.1.trans (le_add_of_nonneg_right (exp_pos _).le)
    · rw [sum_range_succ, mul_add (fastConst a c), ← add_assoc, Nat.cast_succ]
      exact add_le_add ih.2 (fast_band ha hc hv)

/-- Power-law sandwich on every log-time cell, including at the cutoff.
The constants are independent of both the cell and the truncation. -/
theorem spectral_window {a c v : ℝ} (ha : 0 < a) (hc : 0 < c)
    (hv : 0 ≤ v) (hva : v ≤ a) (k n : ℕ) :
    let x := a*k+v
    let S := spectrum a c x (n+1+k)
    exp (-exp a) ≤ exp ((c/a)*x) * S ∧
    exp ((c/a)*x) * S ≤ exp c * (1/(1-exp (-c)) + fastConst a c * (1/(1-exp (-1)))) := by
  dsimp only
  rw [show c/a*(a*k+v) = c/a*v+c*k by field_simp; ring,
    Real.exp_add, mul_assoc, ← spectrum_scale]
  obtain ⟨hl, hu⟩ := scaled_bounds ha hc hv hva k n
  have hn := (Real.exp_pos _).le.trans hl
  constructor
  · exact hl.trans (le_mul_of_one_le_left hn (Real.one_le_exp_iff.mpr (by positivity)))
  · have hm : c/a*v ≤ c := by
      calc
        _ ≤ c/a*a := by gcongr
        _ = c := div_mul_cancel₀ _ ha.ne'
    exact mul_le_mul (Real.exp_le_exp.mpr hm)
      (hu.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left
        (exp_tail_sum (by norm_num : (0:ℝ) < 1) _) (exp_pos _).le))) hn (exp_pos _).le

/-- Variation of constants, even if both the clock and the disturbance
are determined by the realized trajectory. -/
theorem rescaled_path (e T d : ℕ → ℝ) (h0 : T 0 = 0)
    (step : ∀ t, e (t+1) = exp (T t - T (t+1)) * e t + d t) (n : ℕ) :
    exp (T n) * e n = e 0 + ∑ t ∈ range n, exp (T (t+1)) * d t := by
  induction n with
  | zero => simp [h0]
  | succ n ih =>
    rw [step n, mul_add, ← mul_assoc, ← Real.exp_add, add_sub_cancel,
      ih, sum_range_succ, add_assoc]

/-- If the transported disturbance is relatively small, each mode
retains its reference energy up to explicit factors. -/
theorem mode_transport (e T d : ℕ → ℝ) (h0 : T 0 = 0)
    (step : ∀ t, e (t+1) = exp (T t - T (t+1)) * e t + d t)
    (n : ℕ) {δ : ℝ} (hδ : δ ≤ 1)
    (small : |∑ t ∈ range n, exp (T (t+1)) * d t| ≤ δ * |e 0|) :
    (1-δ)^2 * (e 0 ^ 2 * exp (-(2*T n))) ≤ e n ^ 2 ∧
    e n ^ 2 ≤ (1+δ)^2 * (e 0 ^ 2 * exp (-(2*T n))) := by
  have hb : |exp (T n) * e n - e 0| ≤ δ * |e 0| := by
    rw [rescaled_path e T d h0 step, add_sub_cancel_left]; exact small
  have hl : (1-δ)*|e 0| ≤ |exp (T n) * e n| := by
    linarith [abs_sub_abs_le_abs_sub (e 0) (exp (T n)*e n), abs_sub_comm (e 0) (exp (T n)*e n)]
  have hu : |exp (T n)*e n| ≤ (1+δ)*|e 0| := by
    linarith [abs_sub_abs_le_abs_sub (exp (T n)*e n) (e 0)]
  have hlo := pow_le_pow_left₀ (mul_nonneg (sub_nonneg.mpr hδ) (abs_nonneg _)) hl 2
  have hhi := pow_le_pow_left₀ (abs_nonneg _) hu 2
  simp only [mul_pow, sq_abs, ← Real.exp_natCast_mul, Nat.cast_ofNat] at hlo hhi
  rw [Real.exp_neg, ← div_eq_mul_inv, ← mul_div_assoc, ← mul_div_assoc]
  constructor
  · exact (div_le_iff₀ (exp_pos _)).mpr (by linarith)
  · exact (le_div_iff₀ (exp_pos _)).mpr (by linarith)

/-- Aggregate non-identical bands and transfer the spectral envelope.
The factors can include both mode transport and source-energy mismatch. -/
theorem spectral_transfer {a c v l h : ℝ} (ha : 0 < a) (hc : 0 < c)
    (hv : 0 ≤ v) (hva : v ≤ a) (k n : ℕ) (E : ℕ → ℝ)
    (hl : 0 ≤ l) (hh : 0 ≤ h)
    (bands : ∀ j ∈ range (n+1+k),
      let w := exp (-c*j - exp (a*k+v-a*j))
      l*w ≤ E j ∧ E j ≤ h*w) :
    let P := exp ((c/a)*(a*k+v))
    l * exp (-exp a) ≤ P * ∑ j ∈ range (n+1+k), E j ∧
    P * ∑ j ∈ range (n+1+k), E j ≤
      h * (exp c * (1/(1-exp (-c)) + fastConst a c * (1/(1-exp (-1))))) := by
  obtain ⟨lo, hi⟩ := spectral_window ha hc hv hva k n
  dsimp only
  constructor
  · refine (mul_le_mul_of_nonneg_left lo hl).trans ?_
    rw [mul_left_comm, spectrum]
    refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
    rw [mul_sum]
    exact sum_le_sum fun j hj => (bands j hj).1
  · refine le_trans ?_ (mul_le_mul_of_nonneg_left hi hh)
    rw [mul_left_comm h, spectrum]
    refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
    rw [mul_sum]
    exact sum_le_sum fun j hj => (bands j hj).2

/-- Linear contrasts include the log-update and log-rate coefficients of
a fixed-design regression. The offset need not be known. -/
def contrast {ι : Type*} (s : Finset ι) (w y : ι → ℝ) := ∑ i ∈ s, w i * y i

theorem slope_shift {ι : Type*} (s : Finset ι) (w x y : ι → ℝ) (c : ℝ)
    (hw : ∑ i ∈ s, w i = 0) :
    contrast s w y - contrast s w x = contrast s w (fun i => y i-x i-c) := by
  unfold contrast
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, hw, zero_mul, sub_zero]

theorem slope_bound {ι : Type*} (s : Finset ι) (w x y : ι → ℝ) {c ε : ℝ}
    (hw : ∑ i ∈ s, w i = 0) (hr : ∀ i ∈ s, |y i-x i-c| ≤ ε) :
    |contrast s w y - contrast s w x| ≤ (∑ i ∈ s, |w i|) * ε := by
  rw [slope_shift s w x y c hw, sum_mul]
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hr i hi) (abs_nonneg _))

/-- Two strata shared by two evaluation banks. A source can win on one
bank and lose on another even when neither law depends on the student. -/
theorem bank_crossover (A B w : ℝ) (h : 0 < A+B) :
    0 < w*A - (1-w)*B ↔ B/(A+B) < w := by
  rw [div_lt_iff₀ h]
  constructor <;> intro H <;> linarith

/-- The scalar quadratic optimum on a fixed mixture. -/
theorem source_projection (x w t₁ t₂ : ℝ) :
    w*(x-t₁)^2 + (1-w)*(x-t₂)^2 =
    (x-(w*t₁+(1-w)*t₂))^2 + w*(1-w)*(t₁-t₂)^2 := by ring

/-- Binary logit gradients agree in linear response at a matched target.
The conditional shape correction in a grouped RKL must vanish here. -/
theorem matched_response (z : ℝ) :
    HasDerivAt (fun x => sigmoid x - sigmoid z) (sigmoid z * (1-sigmoid z)) z ∧
    HasDerivAt (fun x => sigmoid x * (1-sigmoid x) * (x-z))
      (sigmoid z * (1-sigmoid z)) z := by
  have hs := Real.hasDerivAt_sigmoid z
  refine ⟨hs.sub_const _, ?_⟩
  simpa using! (hs.mul (hs.const_sub 1)).mul ((hasDerivAt_id' z).sub_const z)

/-- A suppressed local correction can be overcome by increasing exposure,
or by changing the loss at the same exposure. -/
theorem stop_split {l h R F : ℝ} (hl : 0 < l) (hh : l < h)
    (hr : 0 < R) (hf : R < F) :
    ∃ C : ℝ, l*R-C < 0 ∧ 0 < h*R-C ∧ 0 < l*F-C := by
  have hm : l*R < min (h*R) (l*F) :=
    lt_min (mul_lt_mul_of_pos_right hh hr) (mul_lt_mul_of_pos_left hf hl)
  obtain ⟨C,h₁,h₂⟩ := exists_between hm
  exact ⟨C, sub_neg.mpr h₁, sub_pos.mpr (lt_min_iff.mp h₂).1, sub_pos.mpr (lt_min_iff.mp h₂).2⟩

/-- Captivity below a threshold under one route and escape under another,
assuming uniform signed drift only below the threshold. -/
theorem stop_passage (cold warm : ℕ → ℝ) {z δ : ℝ} (h₀ : cold 0 ≤ z)
    (hc : ∀ t, cold t ≤ z → cold (t+1) ≤ cold t)
    (hw : ∀ t, warm t ≤ z → warm t + δ ≤ warm (t+1))
    (n : ℕ) (time : z < warm 0 + n * δ) :
    cold n ≤ z ∧ ∃ t ≤ n, z < warm t := by
  constructor
  · clear time
    induction n with
    | zero => exact h₀
    | succ n ih => exact (hc n ih).trans ih
  · by_contra! h
    have bound : ∀ t ≤ n, warm 0 + t * δ ≤ warm t := by
      intro t
      induction t with
      | zero => simp
      | succ t ih =>
        intro ht
        rw [Nat.cast_succ, add_mul, one_mul, ← add_assoc]
        exact (add_le_add (ih (by omega)) (le_refl δ)).trans (hw t (h t (by omega)))
    exact (not_lt.mpr ((bound n le_rfl).trans (h n le_rfl))) time

/-- Survival beyond H opportunities. Conditional hazards may depend on time,
with no independence assumption. -/
theorem survival_bounds (U s : ℕ → ℝ) {l h : ℝ}
    (unit : U 0 = 1) (step : ∀ t, U (t+1) = U t * (1-s t))
    (_hl : 0 ≤ l) (hh : h ≤ 1) (bounds : ∀ t, l ≤ s t ∧ s t ≤ h) (n : ℕ) :
    (1-h)^n ≤ U n ∧ U n ≤ (1-l)^n := by
  induction n with
  | zero => simp [unit]
  | succ n ih =>
    rw [step, pow_succ, pow_succ]
    have hp := pow_nonneg (sub_nonneg.mpr hh) n
    have hs := sub_nonneg.mpr ((bounds n).2.trans hh)
    exact ⟨mul_le_mul ih.1 (sub_le_sub_left (bounds n).2 _) (sub_nonneg.mpr hh) (hp.trans ih.1),
      mul_le_mul ih.2 (sub_le_sub_left (bounds n).1 _) hs ((hp.trans ih.1).trans ih.2)⟩

/-- Learnability of a scalar direction under a preconditioned update,
measured on the evaluation center rather than the training center. -/
theorem quadratic_progress (x d η m : ℝ) :
    x^2 - (x-η*m*d)^2 = η*m*d*(2*x-η*m*d) := by ring

/-- The scalar model carries the EMA across rollout boundaries. -/
def ema (β m g : ℝ) := β*m+(1-β)*g
def direction (β ν m g : ℝ) := (1-ν)*g+ν*ema β m g

/-- ν = 1 uses the new EMA; ν = β gives the Nesterov input before
orthogonalization. D is the step including the frozen scalar gain. -/
def inner (β ν D h f : ℝ) (v : ℝ × ℝ) : ℝ × ℝ :=
  (v.1-D*direction β ν v.2 (h*v.1+f), ema β v.2 (h*v.1+f))

def block (β ν D h f : ℝ) (v : ℝ × ℝ) : ℕ → ℝ × ℝ
  | 0 => v
  | n+1 => inner β ν D h f (block β ν D h f v n)

/-- A whole block, including stale deployment response and held noise,
is a linear combination of three impulse responses. No division by h. -/
theorem block_response (β ν D h γ x m ξ : ℝ) (n : ℕ) :
    let A := block β ν D h 0 (1,0) n
    let B := block β ν D h 0 (0,1) n
    let C := block β ν D h 1 (0,0) n
    block β ν D h (γ*x+ξ) (x,m) n =
      ((A.1+γ*C.1)*x + B.1*m + C.1*ξ, (A.2+γ*C.2)*x + B.2*m + C.2*ξ) := by
  dsimp only
  induction n with
  | zero => simp [block]
  | succ n ih =>
    simp only [block, ih, inner, direction, ema]
    apply Prod.ext <;> simp only <;> ring

/-- Constant input baseline for the old state retained in a block. -/
theorem memory_trace (β ν g : ℝ) (m : ℕ → ℝ)
    (step : ∀ i, m (i+1) = ema β (m i) g) (k : ℕ) :
    m k - g = β^k*(m 0-g) ∧
    direction β ν (m k) g - g = ν*β^(k+1)*(m 0-g) := by
  have h : m k - g = β^k*(m 0-g) := by
    induction k with
    | zero => simp
    | succ k ih => rw [step, pow_succ, mul_right_comm, ← ih]; unfold ema; ring
  refine ⟨h, ?_⟩
  rw [pow_succ]
  unfold direction ema
  linear_combination ν*β*h

/-- The exact tracking error splits into old memory, stale sampling
and the innovation. The target g may move at every step. -/
theorem stale_decomposition (β ν m gold g lag ξ : ℝ) :
    direction β ν m (g+lag+ξ) - g =
    ν*β*((m-gold) - (g-gold)) + (1-ν*β)*(lag+ξ) := by
  unfold direction ema
  ring

/-- Weighted second moment on a finite outcome space. This uses raw
cross-moments. Centering the inputs gives the variance interpretation. -/
theorem response_moment {ι Ω : Type*} (s : Finset ι) (o : Finset Ω)
    (p : Ω → ℝ) (w : ι → ℝ) (ξ : ι → Ω → ℝ) :
    (∑ z ∈ o, p z * (∑ i ∈ s, w i * ξ i z)^2) =
      ∑ i ∈ s, ∑ j ∈ s, w i * w j * ∑ z ∈ o, p z * (ξ i z * ξ j z) := by
  simp only [sq, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun z _ => ?_
  ring

theorem reuse_moment {ι : Type*} [DecidableEq ι] (s : Finset ι)
    (w : ι → ℝ) (v ρ : ℝ) :
    (∑ i ∈ s, ∑ j ∈ s, w i * w j * (if i = j then v else ρ*v)) =
    v*((1-ρ)*(∑ i ∈ s, w i ^ 2) + ρ*(∑ i ∈ s, w i)^2) := by
  have h : ∀ i ∈ s, (∑ j ∈ s, w i*w j*(if i = j then v else ρ*v)) =
      w i^2*((1-ρ)*v) + w i*(∑ j ∈ s, w j)*(ρ*v) := by
    intro i hi
    rw [Finset.mul_sum, Finset.sum_mul]
    calc
      _ = ∑ j ∈ s, ((if i = j then w i ^ 2*((1-ρ)*v) else 0) + w i*w j*(ρ*v)) := by
        refine sum_congr rfl fun j _ => ?_
        by_cases he : i = j
        · subst j; simp; ring
        · simp [he]
      _ = _ := by rw [sum_add_distrib]; simp [hi]
  rw [sum_congr rfl h, sum_add_distrib, ← sum_mul, ← sum_mul, ← sum_mul]
  ring

theorem reuse_inflation {ι : Type*} (s : Finset ι) (w : ι → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) :
    (∑ i ∈ s, w i^2) ≤ (∑ i ∈ s, w i)^2 ∧
    (∑ i ∈ s, w i)^2 ≤ s.card * ∑ i ∈ s, w i^2 := by
  constructor
  · rw [sq, Finset.mul_sum]
    exact sum_le_sum fun i hi => by
      rw [sq]
      exact mul_le_mul_of_nonneg_right (single_le_sum hw hi) (hw i hi)
  · exact sq_sum_le_card_mul_sum_sq

/-- A reversal of the signed response can cancel the reused input. -/
theorem alternating_response (w : ℝ) (hw : w ≠ 0) :
    (w + -w)^2 < w^2 + (-w)^2 := by
  rw [add_neg_cancel, zero_pow (by decide)]
  positivity

/-- Without momentum and with fixed scalar preconditioning, the same
noise and deployment offset are used on every step of the block. -/
theorem frozen_block (h γ D x ξ : ℝ) (e : ℕ → ℝ) (start : e 0 = x)
    (step : ∀ t, e (t+1) = e t - D*(h*e t+γ*x+ξ)) (r : ℕ) :
    h*e r = ((h+γ)*(1-D*h)^r-γ)*x - (1-(1-D*h)^r)*ξ := by
  induction r with
  | zero => rw [start, pow_zero]; ring
  | succ r ih =>
    rw [step, pow_succ]
    linear_combination (1-D*h)*ih

def gain (c y : ℝ) := (1+c)*(1-y)

theorem gain_form {h γ D x ξ out : ℝ} (hh : h ≠ 0) (hg : h+γ ≠ 0)
    (r : ℕ) (step : h*out = ((h+γ)*(1-D*h)^r-γ)*x - (1-(1-D*h)^r)*ξ) :
    let g := gain (γ/h) ((1-D*h)^r)
    out = (1-g)*x - g*(ξ/(h+γ)) := by
  dsimp only [gain]
  field_simp
  linear_combination step

theorem gain_stability (g : ℝ) : |1-g| < 1 ↔ 0 < g ∧ g < 2 := by
  rw [abs_lt]
  constructor <;> rintro ⟨h₁,h₂⟩ <;> constructor <;> linarith

/-- Outer-boundary second-moment balance, retaining the cross term. -/
theorem boundary_balance {Ω : Type*} (o : Finset Ω)
    (p x z : Ω → ℝ) (g : ℝ) :
    (∑ i ∈ o, p i * ((1-g)*x i - g*z i)^2) =
    (1-g)^2*(∑ i ∈ o, p i*x i^2) + g^2*(∑ i ∈ o, p i*z i^2)
      - 2*(1-g)*g*(∑ i ∈ o, p i*(x i*z i)) := by
  simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by ring

def noiseEnergy (K g : ℝ) := K*g/(2-g)

theorem boundary_equilibrium {V K g : ℝ} (hg : 0 < g) (hu : g < 2) :
    V = (1-g)^2*V + g^2*K ↔ V = noiseEnergy K g := by
  unfold noiseEnergy
  rw [eq_div_iff (by linarith : 2-g ≠ 0)]
  constructor
  · intro h
    apply mul_left_cancel₀ hg.ne'
    linear_combination h
  · intro h
    linear_combination g*h

/-- Exact pre-asymptotic relaxation for uncorrelated boundary noise. -/
theorem transient_energy {g K : ℝ} (hg : 0 < g) (hu : g < 2) (V : ℕ → ℝ)
    (step : ∀ n, V (n+1) = (1-g)^2*V n + g^2*K) (n : ℕ) :
    V n - noiseEnergy K g = ((1-g)^2)^n * (V 0 - noiseEnergy K g) := by
  have h := (boundary_equilibrium (K:=K) hg hu (V:=noiseEnergy K g)).mpr rfl
  induction n with
  | zero => simp
  | succ n ih =>
    rw [step, pow_succ' ((1-g)^2) n, mul_assoc ((1-g)^2) _ (V 0 - _), ← ih]
    linear_combination -h

theorem energy_increases {K g₁ g₂ : ℝ} (hk : 0 < K) (h : g₁ < g₂) (hu : g₂ < 2) :
    noiseEnergy K g₁ < noiseEnergy K g₂ := by
  unfold noiseEnergy
  rw [div_lt_div_iff₀ (by linarith) (by linarith)]
  nlinarith [mul_lt_mul_of_pos_left h hk]


theorem gain_increases {c y : ℝ} (hc : 0 < 1+c) (hy : 0 < y) (hu : y < 1)
    (r : ℕ) : gain c (y^r) < gain c (y^(r+1)) := by
  unfold gain
  apply mul_lt_mul_of_pos_left _ hc
  rw [pow_succ]
  exact sub_lt_sub_left (mul_lt_of_lt_one_right (pow_pos hy r) hu) _

/-- Exact derivative of the equilibrium contribution with respect to a
log-rate variable, given the derivative of the gain. -/
theorem energy_derivative {g : ℝ → ℝ} {u b : ℝ} (K : ℝ)
    (hg : HasDerivAt g b u) (hu : g u < 2) :
    HasDerivAt (fun y => noiseEnergy K (g y)) (2*K*b/(2-g u)^2) u := by
  have h := (hg.const_mul K).div (hg.const_sub 2) (by linarith : 2 - g u ≠ 0)
  convert h using 1
  · rfl
  · ring

/-- Log update and log learning rate enter the signal through x + p*y.
The disturbance can change with either variable. -/
def logRisk (A F α p : ℝ) (N : ℝ → ℝ → ℝ) (x y : ℝ) :=
  log (F + A*exp (-α*(x+p*y)) + N x y)

theorem clock_derivatives {A F α p x y u v : ℝ} {N : ℝ → ℝ → ℝ}
    (hx : HasDerivAt (fun t => N t y) u x)
    (hy : HasDerivAt (N x) v y)
    (hn : F + A*exp (-α*(x+p*y)) + N x y ≠ 0) :
    let S := A*exp (-α*(x+p*y))
    let L := F + S + N x y
    HasDerivAt (fun t => logRisk A F α p N t y) ((-α*S+u)/L) x ∧
    HasDerivAt (logRisk A F α p N x) ((-α*p*S+v)/L) y := by
  have h₁ := (((hasDerivAt_id' x).add_const (p*y)).const_mul (-α)).exp
  have h₂ := ((((hasDerivAt_id' y).const_mul p).const_add x).const_mul (-α)).exp
  constructor
  · have h := ((((h₁.const_mul A).const_add F).add hx).log hn)
    convert h using 1
    · rfl
    · dsimp
      ring
  · have h := ((((h₂.const_mul A).const_add F).add hy).log hn)
    convert h using 1
    · rfl
    · dsimp
      ring

theorem clock_ratio {α p S u v L : ℝ} (hl : 0 < L) (hd : u < α*S) :
    ((-α*p*S+v)/L) / ((-α*S+u)/L) = p - (v-p*u)/(α*S-u) := by
  rw [show -α*S+u = -(α*S-u) by ring]
  have h' : α*S-u ≠ 0 := by linarith
  field_simp
  ring

theorem compression_order {p a u₁ u₂ v₁ v₂ : ℝ} (h₁ : u₁ < a) (h₂ : u₂ < a) :
    p - (v₂-p*u₂)/(a-u₂) < p - (v₁-p*u₁)/(a-u₁) ↔
      (v₁-p*u₁)*(a-u₂) < (v₂-p*u₂)*(a-u₁) := by
  rw [sub_lt_sub_iff_left, div_lt_div_iff₀ (by linarith) (by linarith)]

/-- In a balanced stationary approximation, compression increases when
the gain and its log-rate sensitivity both rise. -/
theorem equilibrium_compression {a K p g₁ g₂ b₁ b₂ : ℝ} (ha : 0 < a) (hk : 0 < K)
    (h₁ : g₁ < g₂) (h₂ : g₂ < 2) (hb : 0 < b₁) (h : b₁ ≤ b₂) :
    p - (2*K*b₂/(2-g₂)^2)/a < p - (2*K*b₁/(2-g₁)^2)/a := by
  rw [sub_lt_sub_iff_left]
  apply div_lt_div_of_pos_right _ ha
  have hlt : 0 < 2-g₂ := by linarith
  have hle : 0 < 2-g₁ := by linarith
  exact lt_of_lt_of_le (div_lt_div_of_pos_left (by positivity) (by positivity)
    (show (2-g₂)^2 < (2-g₁)^2 by gcongr))
    (div_le_div_of_nonneg_right (by gcongr) (by positivity))

/-- Dual weights select one column of the linear fit. This holds for
non-rectangular designs as well as complete sweeps. -/
theorem contrast_plane {ι : Type*} (s : Finset ι) (w x y r : ι → ℝ)
    (c a p : ℝ) (hw : ∑ i ∈ s, w i = 0) :
    contrast s w (fun i => c-a*(x i+p*y i)+r i) =
    -a*(contrast s w x+p*contrast s w y)+contrast s w r := by
  unfold contrast
  rw [← zero_add (-a*_), ← zero_mul c, ← hw, add_assoc]
  simp only [mul_sum, sum_mul, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

theorem fitted_clock {ι : Type*} (s : Finset ι) (w z x y r : ι → ℝ)
    (c a p : ℝ) (hw : ∑ i ∈ s, w i = 0) (hz : ∑ i ∈ s, z i = 0)
    (wx : contrast s w x = 1) (wy : contrast s w y = 0)
    (zx : contrast s z x = 0) (zy : contrast s z y = 1)
    (ha : contrast s w r < a) :
    let L := fun i => c-a*(x i+p*y i)+r i
    contrast s z L / contrast s w L =
      p - (contrast s z r - p*contrast s w r)/(a-contrast s w r) := by
  dsimp only
  rw [contrast_plane s z x y r c a p hz, contrast_plane s w x y r c a p hw,
    wx, wy, zx, zy, mul_zero, zero_add, add_zero, mul_one, mul_one]
  have h₁ : -a + contrast s w r ≠ 0 := by linarith
  have h₂ : a - contrast s w r ≠ 0 := by linarith
  field_simp
  ring

/-- Fixed-bank transport with an explicit cost for uncovered prefixes.
The bound is one-sided and does not require population full support. -/
theorem coverage_transfer {ι : Type*} (s : Finset ι) (p q loss : ι → ℝ)
    (C M : ℝ) (hp : ∀ i ∈ s, 0 ≤ loss i ∧ loss i ≤ M) :
    (∑ i ∈ s, p i*loss i) ≤ C*(∑ i ∈ s, q i*loss i) +
      M*∑ i ∈ s, max (p i-C*q i) 0 := by
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun i hi => ?_
  have h := mul_le_mul (le_max_left (p i-C*q i) 0) (hp i hi).2
    (hp i hi).1 (le_max_right _ _)
  linarith

/-- Two fixed training laws, common low-dimensional coordinate, one
evaluation law. The target discrepancy rescales the cost of mismatch. -/
theorem projection_penalty (w v t₁ t₂ : ℝ) :
    let x := v*t₁+(1-v)*t₂
    w*(x-t₁)^2 + (1-w)*(x-t₂)^2 - w*(1-w)*(t₁-t₂)^2 =
      (v-w)^2*(t₁-t₂)^2 := by
  dsimp only
  ring

/-- Precisely the relative factor required by spectral_transfer when the
reference energy matches the bands. -/
theorem band_energy {a c x : ℝ} (j : ℕ) {e₀ T : ℝ}
    (source : e₀^2 = exp (-c*j)) (clock : 2*T = exp (x-a*j)) :
    e₀^2 * exp (-(2*T)) = exp (-c*j - exp (x-a*j)) := by
  rw [source, clock, ← exp_add, sub_eq_add_neg (-c*_ : ℝ)]

/-- Exact comparison of old-memory bias and innovation variance at a
refresh. The old and new noise terms have equal second moments and
zero cross-moment. -/
theorem tracking_mse {Ω : Type*} (s : Finset Ω) (p X Y : Ω → ℝ)
    (d q V : ℝ) (hp : ∑ i ∈ s, p i = 1)
    (hx : ∑ i ∈ s, p i*X i = 0) (hy : ∑ i ∈ s, p i*Y i = 0)
    (hvx : ∑ i ∈ s, p i*(X i)^2 = V) (hvy : ∑ i ∈ s, p i*(Y i)^2 = V)
    (hc : ∑ i ∈ s, p i*(X i*Y i) = 0) :
    (∑ i ∈ s, p i*(q*(X i-d)+(1-q)*Y i)^2) =
      q^2*d^2 + (q^2+(1-q)^2)*V := by
  calc
    _ = q^2*d^2*(∑ i ∈ s, p i) + q^2*(∑ i ∈ s, p i*(X i)^2) +
        (1-q)^2*(∑ i ∈ s, p i*(Y i)^2) + 2*q*(1-q)*(∑ i ∈ s, p i*(X i*Y i)) -
        2*q^2*d*(∑ i ∈ s, p i*X i) - 2*q*(1-q)*d*(∑ i ∈ s, p i*Y i) := by
      simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
      exact sum_congr rfl fun i _ => by ring
    _ = _ := by rw [hp,hx,hy,hvx,hvy,hc]; ring

theorem memory_tradeoff {q₁ q₂ : ℝ} (d V : ℝ) (h : q₁ < q₂) :
    q₁^2*d^2 + (q₁^2+(1-q₁)^2)*V < q₂^2*d^2 + (q₂^2+(1-q₂)^2)*V ↔
    2*V < (q₁+q₂)*(d^2+2*V) := by
  conv_lhs => rw [← sub_pos]
  conv_rhs => rw [← sub_pos]
  have he : q₂^2*d^2 + (q₂^2+(1-q₂)^2)*V - (q₁^2*d^2 + (q₁^2+(1-q₁)^2)*V) =
      (q₂-q₁)*((q₁+q₂)*(d^2+2*V)-2*V) := by ring
  rw [he, mul_pos_iff_of_pos_left (sub_pos.mpr h)]

/-- A necessary sign test for the restricted signal-plus-stationary-noise
model: absolute progress between two budgets cannot rise with LR when
the signal amplitude falls. -/
theorem absolute_progress {A₁ A₂ s₁ s₂ : ℝ} (F₁ F₂ : ℝ)
    (h : A₂ ≤ A₁) (hs : s₂ ≤ s₁) :
    F₂+A₂*s₁-(F₂+A₂*s₂) ≤ F₁+A₁*s₁-(F₁+A₁*s₂) := by
  nlinarith [mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr hs)]

/-- A finite path theorem for the learnable part of a diagonal risk.
The trajectory may be adaptive, non-autonomous and noisy. Only the final
exposure and the transported (signed) perturbation are constrained. -/
theorem unified_window {a c v δ : ℝ} (ha : 0 < a) (hc : 0 < c)
    (hv : 0 ≤ v) (hva : v ≤ a) (hδ : δ ≤ 1) (k n u : ℕ)
    (e T d : ℕ → ℕ → ℝ)
    (path : ∀ j ∈ range (n+1+k),
      T j 0 = 0 ∧ (∀ t, e j (t+1) = exp (T j t - T j (t+1))*e j t + d j t) ∧
      e j 0 ^ 2 = exp (-c*j) ∧ 2*T j u = exp (a*k+v-a*j) ∧
      |∑ t ∈ range u, exp (T j (t+1)) * d j t| ≤ δ * |e j 0|) :
    let P := exp ((c/a)*(a*k+v))
    (1-δ)^2 * exp (-exp a) ≤ P * ∑ j ∈ range (n+1+k), e j u ^ 2 ∧
    P * ∑ j ∈ range (n+1+k), e j u ^ 2 ≤
      (1+δ)^2 * (exp c * (1/(1-exp (-c)) + fastConst a c * (1/(1-exp (-1))))) := by
  apply spectral_transfer ha hc hv hva k n (fun j => e j u ^ 2) (sq_nonneg _) (sq_nonneg _)
  intro j hj
  obtain ⟨start, step, source, clk, small⟩ := path j hj
  have h := mode_transport (e j) (T j) (d j) start step u hδ small
  rw [band_energy j source clk] at h
  exact h

/-- A clock with non-unit update elasticity changes the apparent exponent
even if the source has not changed. -/
theorem clock_rescaling (a c κ x y p : ℝ) :
    exp (-(c/a)*(κ*(x+p*y))) = exp (-(κ*(c/a))*x) * exp (-(κ*(c/a))*p*y) := by
  rw [← exp_add]
  congr 1
  ring

/-- Log-rate derivative of the frozen gain when the inner fraction
removed per step is locally proportional to learning rate. -/
theorem gain_derivative {t : ℝ → ℝ} {z : ℝ}
    (c : ℝ) (r : ℕ) (ht : HasDerivAt t (t z) z) :
    HasDerivAt (fun y => gain c ((1-t y)^(r+1)))
      ((1+c)*(r+1)*t z*(1-t z)^r) z := by
  have h := ((((ht.const_sub 1).pow (r+1)).const_sub 1).const_mul (1+c))
  convert h using 1
  · rfl
  · simp only [Nat.cast_add, Nat.cast_one, Nat.add_sub_cancel]
    ring

/-- Sufficient condition for adjacent reuse levels to compress the local
clock, for the equilibrium term alone. The signal slope is held fixed. -/
theorem reuse_compresses {a K p c t : ℝ} (r : ℕ) (ha : 0 < a) (hk : 0 < K)
    (hc : 0 < 1+c) (ht : 0 < t) (hu : t < 1)
    (small : ((r:ℝ)+2)*t ≤ 1) (stable : gain c ((1-t)^(r+2)) < 2) :
    let b := fun j : ℕ => (1+c)*((j:ℝ)+1)*t*(1-t)^j
    let speed := fun j : ℕ => p - (2*K*b j/(2-gain c ((1-t)^(j+1)))^2)/a
    speed (r+1) < speed r := by
  dsimp only
  have hp := sub_pos.mpr hu
  apply equilibrium_compression ha hk (gain_increases hc hp (by linarith) (r+1))
    stable (by positivity)
  rw [Nat.cast_succ, pow_succ]
  have h := mul_nonneg (mul_nonneg (mul_nonneg hc.le ht.le) (pow_pos hp r).le)
    (sub_nonneg.mpr small)
  linarith

/-- The raw-risk spectrum at three equally spaced times is convex.
A constant floor cancels without estimating it. -/
theorem mixture_convex {ι : Type*} (s : Finset ι) (E r : ι → ℝ)
    (F : ℝ) (h : ∀ j ∈ s, 0 ≤ E j) :
    0 ≤ (F + ∑ j ∈ s, E j) - 2*(F + ∑ j ∈ s, E j*r j) +
      (F + ∑ j ∈ s, E j*(r j)^2) := by
  have hpos : 0 ≤ ∑ j ∈ s, E j*(1-r j)^2 :=
    sum_nonneg fun j hj => mul_nonneg (h j hj) (sq_nonneg _)
  have e : (∑ j ∈ s, E j*(1-r j)^2) =
      (∑ j ∈ s, E j) - 2*(∑ j ∈ s, E j*r j) + ∑ j ∈ s, E j*(r j)^2 := by
    rw [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  linarith

theorem convex_residual {a b c x y z ε : ℝ} (h : 0 ≤ a-2*b+c)
    (hx : |x-a| ≤ ε) (hy : |y-b| ≤ ε) (hz : |z-c| ≤ ε) :
    (2*y-x-z)/4 ≤ ε := by
  linarith [(abs_le.mp hx).1, (abs_le.mp hy).2, (abs_le.mp hz).1]

/-- Error energy summed over bands, allowing large *relative* errors in
almost extinguished modes. No independence or common signs needed. -/
theorem aggregate_transport {ι : Type*} (s : Finset ι) (A D : ι → ℝ) {δ : ℝ}
    (hd : 0 < δ) (hu : δ ≤ 1)
    (small : (∑ j ∈ s, D j ^ 2) ≤ δ^2 * ∑ j ∈ s, A j ^ 2) :
    (1-δ)^2*(∑ j ∈ s, A j ^ 2) ≤ ∑ j ∈ s, (A j+D j)^2 ∧
    (∑ j ∈ s, (A j+D j)^2) ≤ (1+δ)^2*(∑ j ∈ s, A j ^ 2) := by
  have aux (q : ℝ) :
      0 ≤ q^2*(∑ j ∈ s, A j^2) + 2*q*(∑ j ∈ s, A j*D j) + ∑ j ∈ s, D j^2 := by
    rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_nonneg fun j _ => by nlinarith [sq_nonneg (q*A j+D j)]
  have e : (∑ j ∈ s, (A j+D j)^2) =
      (∑ j ∈ s, A j^2) + 2*(∑ j ∈ s, A j*D j) + ∑ j ∈ s, D j^2 := by
    rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by ring
  rw [e]
  constructor
  · apply le_of_mul_le_mul_left _ hd
    linarith [aux δ, mul_le_mul_of_nonneg_left small (sub_nonneg.mpr hu)]
  · apply le_of_mul_le_mul_left _ hd
    linarith [aux (-δ), mul_le_mul_of_nonneg_left small (show 0 ≤ 1+δ by linarith)]

/-- Source convention: exp(j) modes of energy exp(-b*j) in the
continuous-rank band model. -/
theorem rank_band (b j : ℝ) :
    exp j * exp (-b*j) = exp (-(b-1)*j) := by
  rw [← exp_add]
  congr 1
  ring

/-- A decrease in the source exponent or an increase in the decay of
the effective rates can each lower the envelope exponent. -/
theorem source_order {a₁ a₂ b₁ b₂ : ℝ} (h₁ : 0 < a₁) (h₂ : 0 < a₂) :
    (b₂-1)/a₂ < (b₁-1)/a₁ ↔ (b₂-1)*a₁ < (b₁-1)*a₂ :=
  div_lt_div_iff₀ h₂ h₁

/-- An offset attenuates the log-time slope, with the instantaneous
signal fraction, not a ratio of endpoint losses. -/
theorem floor_slope {F A α x : ℝ} (h : 0 < F+A*exp (-α*x)) :
    HasDerivAt (fun t => log (F+A*exp (-α*t))) (-α*(1-F/(F+A*exp (-α*x)))) x := by
  have H := (((((hasDerivAt_id' x).const_mul (-α)).exp).const_mul A).const_add F).log h.ne'
  convert H using 1
  rw [show 1 - F/(F+A*exp (-α*x)) = (A*exp (-α*x))/(F+A*exp (-α*x)) by
    let y := A*exp (-α*x)
    change 1 - F/(F+y) = y/(F+y)
    have hn : F+y ≠ 0 := h.ne'
    rw [sub_eq_iff_eq_add, ← add_div, add_comm y F, div_self hn]]
  ring

/-- At a matched full-vocabulary prefix, the derivatives of the two
logit-gradient vectors coincide along every differentiable probability
path with zero total tangent. -/
theorem matched_full {ι : Type*} (s : Finset ι) (p : ι → ℝ → ℝ)
    (q v : ι → ℝ) (t : ℝ) (hp : ∀ i ∈ s, p i t = q i)
    (hq : ∀ i ∈ s, 0 < q i) (hv : ∀ i ∈ s, HasDerivAt (p i) (v i) t)
    (ht : ∑ i ∈ s, v i = 0) (i : ι) (hi : i ∈ s) :
    HasDerivAt (fun u => p i u - q i) (v i) t ∧
    HasDerivAt (fun u => p i u * (log (p i u / q i) -
      ∑ j ∈ s, p j u * log (p j u / q j))) (v i) t := by
  have l (j : ι) (hj : j ∈ s) : HasDerivAt (fun u => log (p j u / q j)) (v j / q j) t := by
    have e : p j t / q j = 1 := by rw [hp j hj, div_self (hq j hj).ne']
    simpa [e] using! ((hv j hj).div_const (q j)).log (by simp [e])
  have k (j : ι) (hj : j ∈ s) : HasDerivAt (fun u => p j u * log (p j u / q j)) (v j) t := by
    simpa [hp j hj, div_self (hq j hj).ne', mul_div_cancel₀ _ (hq j hj).ne'] using!
      (hv j hj).mul (l j hj)
  have hs : HasDerivAt (fun u => ∑ j ∈ s, p j u * log (p j u / q j)) 0 t := by
    rw [← ht]
    exact HasDerivAt.fun_sum k
  have hzero : (∑ j ∈ s, p j t * log (p j t / q j)) = 0 := by
    exact sum_eq_zero fun j hj => by simp [hp j hj, (hq j hj).ne']
  refine ⟨(hv i hi).sub_const _, ?_⟩
  simpa [Pi.sub_apply, hzero, hp i hi, div_self (hq i hi).ne',
    mul_div_cancel₀ _ (hq i hi).ne'] using! (hv i hi).mul ((l i hi).sub hs)

/-- Occupancy–stop coupling with an assumed adverse cross-prefix drive.
The warm branch may use a different loss. Bounds need only hold while
the corresponding stopping logit lies below the threshold. -/
theorem route_to_stop (z₀ z₁ w₀ w₁ g₀ g₁ C₀ C₁ : ℕ → ℝ) {z δ : ℝ}
    (start : z₀ 0 ≤ z)
    (cold : ∀ t, z₀ t ≤ z → z₀ (t+1) = z₀ t + w₀ t*g₀ t - C₀ t ∧ w₀ t*g₀ t ≤ C₀ t)
    (warm : ∀ t, z₁ t ≤ z → z₁ (t+1) = z₁ t + w₁ t*g₁ t - C₁ t ∧ C₁ t+δ ≤ w₁ t*g₁ t)
    (n : ℕ) (time : z < z₁ 0 + n*δ) :
    z₀ n ≤ z ∧ ∃ t ≤ n, z < z₁ t := by
  apply stop_passage z₀ z₁ start _ _ n time
  · intro t h
    obtain ⟨he,hc⟩ := cold t h
    linarith
  · intro t h
    obtain ⟨he,hc⟩ := warm t h
    linarith


/-- Finite-step moving-gradient tracking, allowing correlated held noise.
The coefficients below are for a raw EMA, before bias correction. -/
theorem tracking_envelope {β G L ε : ℝ} (hb : 0 ≤ β) (hu : β ≤ 1)
    (m g stale ξ : ℕ → ℝ)
    (step : ∀ i, m (i+1) = ema β (m i) (g (i+1)+stale i+ξ i))
    (drift : ∀ i, |g (i+1)-g i| ≤ G)
    (lag : ∀ i, |stale i| ≤ L) (noise : ∀ i, |ξ i| ≤ ε) (k : ℕ) :
    |m k-g k| ≤ β^k * |m 0-g 0| +
      (β*G+(1-β)*(L+ε)) * ∑ i ∈ range k, β^i := by
  induction k with
  | zero => simp
  | succ k ih =>
    have h : |m (k+1)-g (k+1)| ≤ β*(|m k-g k|+G) + (1-β)*(L+ε) := by
      rw [step, ema, show β*m k+(1-β)*(g (k+1)+stale k+ξ k)-g (k+1) =
        β*((m k-g k)-(g (k+1)-g k)) + (1-β)*(stale k+ξ k) by ring]
      apply (abs_add_le _ _).trans
      rw [abs_mul, abs_mul, abs_of_nonneg hb, abs_of_nonneg (sub_nonneg.mpr hu)]
      exact add_le_add (mul_le_mul_of_nonneg_left
        ((abs_sub _ _).trans (add_le_add le_rfl (drift k))) hb)
        (mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (add_le_add (lag k) (noise k)))
          (sub_nonneg.mpr hu))
    rw [sum_range_succ', pow_succ]
    simp only [pow_succ', ← mul_sum, pow_zero]
    linarith [mul_le_mul_of_nonneg_left ih hb]

/-- With a fixed denominator the two losses can receive opposite net
updates on the same stopping coordinate even at positive occupancy. -/
theorem stop_gap {s t w z C : ℝ} (h : w*(s*(1-s)*z) < C) (h' : C < w*(t-s)) :
    w*(s*(1-s)*z)-C < 0 ∧ 0 < w*(t-s)-C :=
  ⟨sub_neg.mpr h, sub_pos.mpr h'⟩

/-- Exact finite-horizon amplification of a persistent hazard gap.
Both hazards are constant for this specialization. -/
theorem hazard_gap (s t : ℝ) (n : ℕ) :
    (1-s)^n - (1-t)^n = (t-s)*∑ i ∈ range n, (1-s)^i*(1-t)^(n-1-i) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ']
    simp only [Nat.succ_sub_one, pow_zero, one_mul]
    have h : (∑ i ∈ range n, (1-s)^(i+1)*(1-t)^(n-(i+1))) =
        (1-s)*∑ i ∈ range n, (1-s)^i*(1-t)^(n-1-i) := by
      rw [mul_sum]
      refine sum_congr rfl fun i _ => ?_
      rw [show n-(i+1)=n-1-i by omega, pow_succ', mul_assoc]
    rw [h, pow_succ (1-s), pow_succ (1-t)]
    linear_combination (1-s)*ih


/-- Exact rational bracket for the two Muon pre-orthogonalization
coefficients at the last reuse in a 16-step constant-input block. -/
theorem muon_crossover :
    let q := ((4:ℝ)/5)^17 + ((19:ℝ)/20)^17
    2.53886 < 2/q - 2 ∧ 2/q - 2 < 2.53888 := by
  norm_num

theorem normalized_tradeoff {q₁ q₂ d V : ℝ} (hq : q₁ < q₂) (hs : 0 < q₁+q₂)
    (hv : 0 < V) :
    q₁^2*d^2 + (q₁^2+(1-q₁)^2)*V < q₂^2*d^2 + (q₂^2+(1-q₂)^2)*V ↔
    2/(q₁+q₂) - 2 < d^2/V := by
  rw [memory_tradeoff d V hq, sub_lt_iff_lt_add, div_lt_iff₀ hs]
  rw [show d^2/V + 2 = (d^2 + 2*V)/V by field_simp, div_mul_eq_mul_div, lt_div_iff₀ hv,
    mul_comm (q₁+q₂)]

/-- Even when the within-batch gradients are not constant, the
contribution of the incoming state can be isolated by replaying
the same realized input stream from a different state. -/
theorem memory_replay (β ν : ℝ) (m m' g : ℕ → ℝ)
    (h : ∀ i, m (i+1) = ema β (m i) (g i))
    (h' : ∀ i, m' (i+1) = ema β (m' i) (g i)) (k : ℕ) :
    direction β ν (m k) (g k) - direction β ν (m' k) (g k) =
      ν*β^(k+1)*(m 0-m' 0) := by
  have he : m k-m' k = β^k*(m 0-m' 0) := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [h, h', pow_succ', mul_assoc, ← ih]
      unfold ema
      ring
  rw [pow_succ]
  unfold direction ema
  linear_combination ν*β*he

/-- Distinguish a common additive floor from a relative signal loss. -/
theorem proxy_counterexample {α r : ℝ} (ha : 0 < α) (hr : 0 < r) (hu : r < 1) :
    α < α/(1-r) := by
  rw [lt_div_iff₀ (by linarith)]
  nlinarith

#print axioms ratio_without_floor
#print axioms two_point_ambiguity
#print axioms spectrum_scale
#print axioms scaled_shift
#print axioms exp_tail_sum
#print axioms fast_band
#print axioms scaled_bounds
#print axioms spectral_window
#print axioms rescaled_path
#print axioms mode_transport
#print axioms spectral_transfer
#print axioms slope_shift
#print axioms slope_bound
#print axioms bank_crossover
#print axioms source_projection
#print axioms matched_response
#print axioms stop_split
#print axioms stop_passage
#print axioms survival_bounds
#print axioms quadratic_progress
#print axioms block_response
#print axioms memory_trace
#print axioms stale_decomposition
#print axioms response_moment
#print axioms reuse_moment
#print axioms reuse_inflation
#print axioms alternating_response
#print axioms frozen_block
#print axioms gain_form
#print axioms gain_stability
#print axioms boundary_balance
#print axioms boundary_equilibrium
#print axioms transient_energy
#print axioms energy_increases
#print axioms gain_increases
#print axioms energy_derivative
#print axioms clock_derivatives
#print axioms clock_ratio
#print axioms compression_order
#print axioms equilibrium_compression
#print axioms contrast_plane
#print axioms fitted_clock
#print axioms coverage_transfer
#print axioms projection_penalty
#print axioms band_energy
#print axioms tracking_mse
#print axioms memory_tradeoff
#print axioms absolute_progress
#print axioms unified_window
#print axioms clock_rescaling
#print axioms gain_derivative
#print axioms reuse_compresses
#print axioms mixture_convex
#print axioms convex_residual
#print axioms aggregate_transport
#print axioms rank_band
#print axioms source_order
#print axioms floor_slope
#print axioms matched_full
#print axioms route_to_stop
#print axioms tracking_envelope
#print axioms stop_gap
#print axioms hazard_gap
#print axioms muon_crossover
#print axioms normalized_tradeoff
#print axioms memory_replay
#print axioms proxy_counterexample
end
end Paper1Theory.UnifiedTheory
