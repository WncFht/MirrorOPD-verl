module

public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
public import Mathlib.Tactic

/-! Dynamic log-time slopes. Rates r include the factor two and the learning rate.
A constant residual is an atom at r = 0. All spectra here have finite support. -/

public section
noncomputable section
namespace Paper1Theory.DynamicAlpha
open Finset Real
variable {ι : Type*} [Fintype ι]

def alpha (L : ℝ → ℝ) (t : ℝ) := -t * deriv (fun x => log (L x)) t

theorem alpha_eq {L : ℝ → ℝ} {d t : ℝ} (h : HasDerivAt L d t) (hp : 0 < L t) :
    alpha L t = -t * (d / L t) := by
  rw [alpha, (h.log hp.ne').deriv]

/-- Log-time curvature of any differentiable positive loss with slope derivative b. -/
theorem log_clock {L : ℝ → ℝ} {x b : ℝ} (h : HasDerivAt (alpha L) b (exp x)) :
    HasDerivAt (fun y => -alpha L (exp y)) (-(exp x * b)) x := by
  rw [mul_comm]
  exact (h.comp x (Real.hasDerivAt_exp x)).neg

def mass (w r : ι → ℝ) (t : ℝ) (i : ι) := w i * exp (-r i * t)
def loss (w r : ι → ℝ) (t : ℝ) := ∑ i, mass w r t i
def moment (a r : ι → ℝ) := ∑ i, a i * r i
def mean (a r : ι → ℝ) := moment a r / ∑ i, a i
def variance (a r : ι → ℝ) := (∑ i, a i * (r i - mean a r)^2) / ∑ i, a i

theorem variance_nonneg {a r : ι → ℝ} (ha : ∀ i, 0 ≤ a i) : 0 ≤ variance a r :=
  div_nonneg (sum_nonneg fun i _ => mul_nonneg (ha i) (sq_nonneg _))
    (sum_nonneg fun i _ => ha i)

theorem variance_eq (a r : ι → ℝ) (h : 0 < ∑ i, a i) :
    variance a r = (∑ i, a i * (r i)^2) / (∑ i, a i) - (mean a r)^2 := by
  have e : ∀ i, a i * (r i - mean a r)^2 =
      a i * (r i)^2 - a i * r i * (2 * mean a r) + a i * (mean a r)^2 := by
    intro i
    ring
  simp only [variance, e, sum_add_distrib, sum_sub_distrib, ← sum_mul]
  unfold mean moment
  field_simp
  ring

/-- Time-varying rates in a common basis. No assumption on the signs of their speeds. -/
theorem rate_flow {a r : ℝ → ι → ℝ} {v : ι → ℝ} {t : ℝ}
    (ha : ∀ i, HasDerivAt (fun x => a x i) (-(a t i * r t i)) t)
    (hr : ∀ i, HasDerivAt (fun x => r x i) (v i) t) (h : 0 < ∑ i, a t i) :
    HasDerivAt (fun x => mean (a x) (r x)) (mean (a t) v - variance (a t) (r t)) t := by
  have h₁ := HasDerivAt.fun_sum (u := univ) fun i _ => (ha i).fun_mul (hr i)
  have h₀ := HasDerivAt.fun_sum (u := univ) fun i _ => ha i
  convert h₁.fun_div h₀ h.ne' using 1 <;> try rfl
  rw [variance_eq _ _ h]
  have e : ∀ i, -(a t i * r t i) * r t i = -(a t i * (r t i)^2) := by intro i; ring
  simp only [e, sum_add_distrib, sum_neg_distrib, mean, moment]
  field_simp
  ring

theorem alignment_threshold {a r : ℝ → ι → ℝ} {v : ι → ℝ} {t : ℝ}
    (ha : ∀ i, HasDerivAt (fun x => a x i) (-(a t i * r t i)) t)
    (hr : ∀ i, HasDerivAt (fun x => r x i) (v i) t) (h : 0 < ∑ i, a t i) :
    (0 < deriv (fun x => mean (a x) (r x)) t ↔ variance (a t) (r t) < mean (a t) v) ∧
    (0 < deriv (fun x => x * mean (a x) (r x)) t ↔
      t * variance (a t) (r t) < mean (a t) (r t) + t * mean (a t) v) := by
  have d := rate_flow ha hr h
  rw [d.deriv, ((hasDerivAt_id' t).fun_mul d).deriv]
  constructor <;> constructor <;> intro <;> linarith

omit [Fintype ι] in
theorem mass_flow (w r : ι → ℝ) (t : ℝ) (i : ι) :
    HasDerivAt (fun x => mass w r x i) (-(mass w r t i * r i)) t := by
  convert (((hasDerivAt_id' t).const_mul (-r i)).exp.const_mul (w i)) using 1 <;> try rfl
  unfold mass
  ring

theorem spectral_alpha (w r : ι → ℝ) {t : ℝ} (h : 0 < loss w r t) :
    alpha (loss w r) t = t * mean (mass w r t) r := by
  have d := HasDerivAt.fun_sum (u := univ) fun i _ => mass_flow w r t i
  rw [alpha_eq (L := loss w r) d h, sum_neg_distrib]
  unfold mean moment loss
  ring

theorem fixed_rate (w r : ι → ℝ) {t : ℝ} (hw : ∀ i, 0 ≤ w i) (h : 0 < loss w r t) :
    HasDerivAt (fun x => mean (mass w r x) r) (-variance (mass w r t) r) t ∧
    deriv (fun x => mean (mass w r x) r) t ≤ 0 := by
  have d := rate_flow (a := mass w r) (r := fun _ => r) (v := fun _ => 0)
    (mass_flow w r t) (fun i => hasDerivAt_const t (r i)) h
  have z : mean (mass w r t) (fun _ => 0) = 0 := by simp [mean, moment]
  rw [z, zero_sub] at d
  refine ⟨d, ?_⟩
  rw [d.deriv]
  exact neg_nonpos.mpr (variance_nonneg fun i => mul_nonneg (hw i) (exp_pos _).le)

theorem fixed_curvature (w r : ι → ℝ) {t : ℝ} (hw : ∀ i, 0 ≤ w i)
    (h : ∀ x, 0 < loss w r x) :
    -t * deriv (alpha (loss w r)) t =
      t * (t * variance (mass w r t) r - mean (mass w r t) r) := by
  have e : alpha (loss w r) = fun x => x * mean (mass w r x) r :=
    funext fun x => spectral_alpha w r (h x)
  rw [e, ((hasDerivAt_id' t).fun_mul (fixed_rate w r hw (h t)).1).deriv]
  ring

/-- The comparison kernel is invariant in sign under common positive tilting. -/
def gap (a b f : ι → ℝ) (i j : ι) :=
  (a i * b j - a j * b i) * (f j - f i)

theorem gap_sum (a b f : ι → ℝ) :
    (∑ i, ∑ j, gap a b f i j) =
      2 * ((∑ i, a i) * moment b f - (∑ i, b i) * moment a f) := by
  have e : ∀ i j, gap a b f i j =
      a i * (b j * f j) - (a i * f i) * b j -
      b i * (a j * f j) + (b i * f i) * a j := by
    intro i j
    unfold gap
    ring
  simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, moment]
  ring

theorem mean_order {a b f : ι → ℝ} (ha : 0 < ∑ i, a i) (hb : 0 < ∑ i, b i)
    (weak : ∀ i j, 0 ≤ gap a b f i j) :
    mean a f ≤ mean b f ∧
    ((∃ i j, 0 < gap a b f i j) → mean a f < mean b f) := by
  have n := fun i => sum_nonneg (s := univ) fun j _ => weak i j
  unfold mean
  constructor
  · rw [div_le_div_iff₀ ha hb]
    have h := sum_nonneg (s := univ) fun i _ => n i
    rw [gap_sum] at h
    linarith
  · rintro ⟨i, j, hj⟩
    rw [div_lt_div_iff₀ ha hb]
    have hi := sum_pos' (s := univ) (fun k _ => weak i k) ⟨j, mem_univ _, hj⟩
    have h := sum_pos' (s := univ) (fun k _ => n k) ⟨i, mem_univ _, hi⟩
    rw [gap_sum] at h
    linarith

omit [Fintype ι] in
theorem gap_tilt (a b r : ι → ℝ) (t : ℝ) (i j : ι) :
    gap (mass a r t) (mass b r t) r i j =
      gap a b r i j * (exp (-r i * t) * exp (-r j * t)) := by
  unfold gap mass
  ring

/-- Any increasing test, including the indicator of the fast tail, loses weight. -/
theorem fast_tail {w r f : ι → ℝ} {t u : ℝ} (hw : ∀ i, 0 ≤ w i)
    (ht : t ≤ u) (pt : 0 < loss w r t) (pu : 0 < loss w r u)
    (hf : ∀ i j, r i ≤ r j → f i ≤ f j) :
    mean (mass w r u) f ≤ mean (mass w r t) f := by
  have aux : ∀ i j, r i ≤ r j → 0 ≤ gap (mass w r u) (mass w r t) f i j := by
    intro i j hij
    apply mul_nonneg _ (sub_nonneg.mpr (hf i j hij))
    unfold mass
    rw [mul_mul_mul_comm, mul_mul_mul_comm (w j), mul_comm (w j), ← exp_add, ← exp_add]
    exact sub_nonneg.mpr (mul_le_mul_of_nonneg_left
      (exp_le_exp.mpr (by nlinarith [mul_nonneg (sub_nonneg.mpr hij) (sub_nonneg.mpr ht)]))
      (mul_nonneg (hw i) (hw j)))
  apply (mean_order pu pt (f := f) ?_).1
  intro i j
  rcases le_total (r i) (r j) with h|h
  · exact aux i j h
  · convert aux j i h using 1
    unfold gap
    ring

/-- Strict monotone likelihood ratio order gives both comparisons at every positive time. -/
theorem source_order {a b r : ι → ℝ} {t : ℝ} (ht : 0 < t)
    (ha : ∑ i, a i = 1) (hb : ∑ i, b i = 1)
    (pa : 0 < loss a r t) (pb : 0 < loss b r t)
    (weak : ∀ i j, 0 ≤ gap a b r i j) (strict : ∃ i j, 0 < gap a b r i j) :
    loss b r t < loss a r t ∧ alpha (loss a r) t < alpha (loss b r) t := by
  obtain ⟨i,j,hij⟩ := strict
  have z := fun k l => mul_pos (exp_pos (-r k * t)) (exp_pos (-r l * t))
  constructor
  · let f := fun k => -exp (-r k * t)
    have e : ∀ k l, ∃ c : ℝ, 0 < c ∧ gap a b f k l = gap a b r k l * c := by
      intro k l
      by_cases h : r k = r l
      · exact ⟨1, one_pos, by simp [gap, f, h]⟩
      refine ⟨(f l - f k) / (r l - r k), ?_, ?_⟩
      · unfold f
        rcases lt_or_gt_of_ne h with hl|hl
        · exact div_pos (sub_pos.mpr (neg_lt_neg (exp_lt_exp.mpr (by nlinarith))))
            (sub_pos.mpr hl)
        · exact div_pos_of_neg_of_neg (sub_neg.mpr (neg_lt_neg (exp_lt_exp.mpr (by nlinarith))))
            (sub_neg.mpr hl)
      · unfold gap
        rw [mul_assoc, mul_div_cancel₀ _ (sub_ne_zero.mpr (Ne.symm h))]
    have g : ∀ k l, 0 ≤ gap a b f k l := by
      intro k l
      obtain ⟨c,hc,eq⟩ := e k l
      rw [eq]
      exact mul_nonneg (weak k l) hc.le
    obtain ⟨c,hc,eq⟩ := e i j
    have H := (mean_order (by rw [ha]; exact one_pos) (by rw [hb]; exact one_pos) g).2
      ⟨i,j,eq.symm ▸ mul_pos hij hc⟩
    simpa [mean, ha, hb, moment, f, loss, mass, sum_neg_distrib] using H
  · rw [spectral_alpha a r pa, spectral_alpha b r pb]
    apply mul_lt_mul_of_pos_left _ ht
    exact (mean_order pa pb (f := r) (fun k l => by
      rw [gap_tilt]; exact mul_nonneg (weak k l) (z k l).le)).2
      ⟨i,j,by rw [gap_tilt]; exact mul_pos hij (z i j)⟩

/-- Energy below a rate cutoff gives a lower bound at any finite budget. -/
theorem residual_bound {w r : ι → ℝ} (hw : ∀ i, 0 ≤ w i) {t c : ℝ} (ht : 0 ≤ t)
    (s : Finset ι) (hs : ∀ i ∈ s, r i ≤ c) :
    (∑ i ∈ s, w i) * exp (-c*t) ≤ loss w r t := by
  rw [sum_mul]
  exact le_trans (sum_le_sum fun i hi => mul_le_mul_of_nonneg_left
    (exp_le_exp.mpr (mul_le_mul_of_nonneg_right (neg_le_neg (hs i hi)) ht)) (hw i))
    (sum_le_sum_of_subset_of_nonneg (subset_univ s)
      fun i _ _ => mul_nonneg (hw i) (exp_pos _).le)

/-- Adding a floor to an arbitrary signal damps the slope and adds positive curvature. -/
theorem floor_law {S : ℝ → ℝ} {t F b : ℝ} (hF : 0 ≤ F) (hs : 0 < S t)
    (hd : ∀ x, 0 < S x → DifferentiableAt ℝ S x) (db : HasDerivAt (alpha S) b t) :
    let q := S t / (F + S t)
    alpha (fun x => F + S x) t = alpha S t * q ∧
    -t * deriv (alpha (fun x => F + S x)) t =
      q * (-t*b) + q * (1-q) * (alpha S t)^2 := by
  have eq : ∀ x, 0 < S x → alpha (fun y => F + S y) x = alpha S x * (S x / (F + S x)) := by
    intro x hx
    have hx' := add_pos_of_nonneg_of_pos hF hx
    have d := (hd x hx).hasDerivAt
    rw [alpha_eq (d.const_add F) hx', alpha_eq d hx]
    field_simp
  have d := (hd t hs).hasDerivAt
  have hp := add_pos_of_nonneg_of_pos hF hs
  have D := db.fun_mul (d.fun_div (d.const_add F) hp.ne')
  have E : alpha (fun x => F + S x) =ᶠ[nhds t] fun x => alpha S x * (S x / (F + S x)) :=
    (d.continuousAt.eventually (lt_mem_nhds hs)).mono eq
  refine ⟨eq t hs, ?_⟩
  rw [(D.congr_of_eventuallyEq E).deriv, alpha_eq d hs]
  field_simp
  ring

def power (A s p x : ℝ) := A * (x+s) ^ (-p)

theorem power_flow {A s p t : ℝ} (ht : 0 < t+s) :
    HasDerivAt (power A s p) (-p * power A s p t / (t+s)) t := by
  convert (((hasDerivAt_id' t).add_const s).rpow_const (p := -p)
    (.inl ht.ne')).const_mul A using 1 <;> try rfl
  rw [rpow_sub ht, rpow_one]
  unfold power
  ring

theorem shifted_power {A s p t : ℝ} (hA : 0 < A) (ht : 0 < t+s) :
    alpha (power A s p) t = p*t/(t+s) ∧
    HasDerivAt (alpha (power A s p)) (p*s/(t+s)^2) t := by
  have eq : ∀ x, 0 < x+s → alpha (power A s p) x = p*x/(x+s) := by
    intro x hx
    have h : 0 < power A s p x := mul_pos hA (rpow_pos_of_pos hx _)
    rw [alpha_eq (power_flow hx) h]
    field_simp
  have E : alpha (power A s p) =ᶠ[nhds t] fun x => p*x/(x+s) :=
    (((hasDerivAt_id' t).add_const s).continuousAt.eventually (lt_mem_nhds ht)).mono eq
  refine ⟨eq t ht, HasDerivAt.congr_of_eventuallyEq ?_ E⟩
  convert ((hasDerivAt_id' t).const_mul p).fun_div ((hasDerivAt_id' t).add_const s)
    ht.ne' using 1
  ring

theorem floor_turn {p t s q : ℝ} (hp : 0 < p) (ht : 0 < t) (hs : 0 ≤ s) (hq : 0 < q) :
    let k := q * (-t * (p*s/(t+s)^2)) + q * (1-q) * (p*t/(t+s))^2
    k = q*p*t/(t+s)^2 * (p*t*(1-q)-s) ∧ (0 < k ↔ s < p*t*(1-q)) := by
  dsimp
  have e : q * (-t * (p*s/(t+s)^2)) + q * (1-q) * (p*t/(t+s))^2 =
      q*p*t/(t+s)^2 * (p*t*(1-q)-s) := by
    have h : 0 < t+s := by positivity
    field_simp
    ring
  rw [e, mul_pos_iff_of_pos_left (by positivity : 0 < q*p*t/(t+s)^2), sub_pos]
  exact ⟨rfl, Iff.rfl⟩

def monoLoss (A r t : ℝ) := A * exp (-r*t)

theorem mono_flow (A r t : ℝ) :
    HasDerivAt (monoLoss A r) (-r * monoLoss A r t) t := by
  convert (((hasDerivAt_id' t).const_mul (-r)).exp.const_mul A) using 1 <;> try rfl
  unfold monoLoss
  ring

theorem mono_alpha {A : ℝ} (hA : 0 < A) (r : ℝ) :
    alpha (monoLoss A r) = fun t => r*t := by
  funext t
  have h : 0 < monoLoss A r t := mul_pos hA (exp_pos _)
  rw [alpha_eq (mono_flow A r t) h]
  field_simp

/-- A single interpolating mode and an invisible held-out component. -/
theorem memory_split {A r F t : ℝ} (hA : 0 < A) (hr : 0 < r) (hF : 0 ≤ F) (ht : 0 < t) :
    let S := monoLoss A r;
    -t * deriv (alpha S) t < 0 ∧
    (0 < -t * deriv (alpha (fun x => F + S x)) t ↔ F + S t < r*t*F) := by
  have d : HasDerivAt (alpha (monoLoss A r)) r t := by
    rw [mono_alpha hA]
    simpa using (hasDerivAt_id' t).const_mul r
  have h : 0 < monoLoss A r t := mul_pos hA (exp_pos _)
  have h' := add_pos_of_nonneg_of_pos hF h
  have g := floor_law hF h (fun x _ => (mono_flow A r x).differentiableAt) d
  refine ⟨by rw [d.deriv]; exact mul_neg_of_neg_of_pos (neg_neg_of_pos ht) hr, ?_⟩
  rw [g.2, mono_alpha hA]
  have e : ∀ y : ℝ, 0 < F+y →
      y/(F+y)*(-t*r) + y/(F+y)*(1-y/(F+y))*(r*t)^2 =
      (y*r*t/(F+y)^2) * (r*t*F-(F+y)) := by
    intro y hy
    field_simp
    ring
  rw [e _ h', mul_pos_iff_of_pos_left (by positivity : 0 < monoLoss A r t*r*t/(F+monoLoss A r t)^2),
    sub_pos]

/-- More variance and more mass at zero need not raise the residual.
Even moving all the positive mass to a slower rate can raise the local slope. -/
theorem source_counterexamples :
    let t := log 2
    (1:ℝ)/4 + 3/4 * exp (-2*t) < exp (-t) ∧
    (1:ℝ)/2 + exp (-2*(2*t))/2 < 1/2 + exp (-(2*t))/2 ∧
    alpha (fun x => 1/2 + monoLoss (1/2) 2 x) (2*t) <
      alpha (fun x => 1/2 + monoLoss (1/2) 1 x) (2*t) := by
  have h : 0 < log 2 := log_pos (by norm_num)
  have e : exp (-(2*log 2)) = 1/4 := by
    rw [exp_neg, two_mul, exp_add, exp_log (by norm_num : (0:ℝ)<2)]
    norm_num
  have f : exp (-2*(2*log 2)) = 1/16 := by
    rw [neg_mul, two_mul, neg_add, exp_add, e]
    norm_num
  have a : ∀ r : ℝ, alpha (fun x => 1/2 + monoLoss (1/2) r x) (2*log 2) =
      (2*log 2) * r * exp (-r*(2*log 2))/(1 + exp (-r*(2*log 2))) := by
    intro r
    have hp : 0 < 1/2 + monoLoss (1/2) r (2*log 2) := by unfold monoLoss; positivity
    rw [alpha_eq ((mono_flow (1/2) r (2*log 2)).const_add (1/2)) hp]
    unfold monoLoss
    field_simp
  dsimp
  rw [a, a, f, neg_one_mul, e, neg_mul, e, exp_neg, exp_log (by norm_num : (0:ℝ)<2)]
  norm_num
  linarith

section MovingKernel
open scoped RealInnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- For e' = -K e and y = K e, z = K' e and u = K y.
Only the indicated symmetry identity is needed, even for rotating eigenspaces. -/
theorem rotating_rate {e y : ℝ → E} {z u : E} {t : ℝ}
    (he : HasDerivAt e (-(y t)) t) (hy : HasDerivAt y (z-u) t)
    (symm : ⟪e t,u⟫ = ‖y t‖^2) (hp : 0 < ‖e t‖^2) :
    let m := ⟪e t,y t⟫ / ‖e t‖^2
    HasDerivAt (fun x => 2 * ⟪e x,y x⟫ / ‖e x‖^2)
      (2 * ⟪e t,z⟫ / ‖e t‖^2 - 4 * ‖y t - m • e t‖^2 / ‖e t‖^2) t := by
  dsimp only
  convert ((he.inner ℝ hy).const_mul 2).fun_div he.norm_sq hp.ne' using 1
  rw [inner_sub_right, symm, inner_neg_left, inner_neg_right, real_inner_self_eq_norm_sq,
    norm_sub_sq_real, real_inner_smul_right, real_inner_comm (y t) (e t), norm_smul,
    mul_pow, Real.norm_eq_abs, sq_abs]
  have hn : ‖e t‖ ≠ 0 := by intro heq; rw [heq] at hp; norm_num at hp
  field_simp
  ring

end MovingKernel

def mixture (p l : ι → ℝ → ℝ) (x : ℝ) := ∑ i, p i x * l i x

/-- The first term freezes the occupancy at t, not at initialization. -/
theorem online_split {p l : ι → ℝ → ℝ} {t : ℝ} {dp dl : ι → ℝ}
    (hp : ∀ i, HasDerivAt (p i) (dp i) t) (hl : ∀ i, HasDerivAt (l i) (dl i) t)
    (h : 0 < mixture p l t) :
    alpha (mixture p l) t = alpha (mixture (fun i _ => p i t) l) t +
      (-t * ((∑ i, dp i * l i t) / mixture p l t)) := by
  have d := HasDerivAt.fun_sum (u := univ) fun i _ => (hp i).fun_mul (hl i)
  have d' := HasDerivAt.fun_sum (u := univ) fun i _ => (hl i).const_mul (p i t)
  rw [alpha_eq (L := mixture p l) d h,
    alpha_eq (L := mixture (fun i _ => p i t) l) d' h, sum_add_distrib]
  unfold mixture
  ring

theorem routing_positive {t v H B L : ℝ} (ht : 0 < t) (hv : v < 0)
    (hl : B < H) (hp : 0 < L) : 0 < -t * ((v*H + -v*B)/L) := by
  rw [neg_mul v B, ← sub_eq_add_neg, ← mul_sub]
  exact mul_pos_of_neg_of_neg (neg_lt_zero.mpr ht)
    (div_neg_of_neg_of_pos (mul_neg_of_neg_of_pos hv (sub_pos.mpr hl)) hp)

/-- Symmetric two-checkpoint decomposition using the four crossed risks. -/
theorem crossed_split (a b c d : ℝ) :
    log a - log d = ((log a - log c) + (log b - log d))/2 +
      ((log a - log b) + (log c - log d))/2 := by ring

def baseSignal (x : ℝ) := 1 + 1/x
def highShare (x : ℝ) := 1/(1+x^4)
def routed (x : ℝ) := baseSignal x * (1 + 64*highShare x)

theorem routed_slope {t : ℝ} (ht : 0 < t) :
    alpha baseSignal t = 1/(1+t) ∧
    alpha routed t = 1/(1+t) + 256*t^4/((1+t^4)*(65+t^4)) := by
  have d : HasDerivAt baseSignal (-(1/t^2)) t := by
    convert ((hasDerivAt_const t (1:ℝ)).fun_div (hasDerivAt_id' t) ht.ne').const_add 1
      using 1 <;> try rfl
    ring
  have v : HasDerivAt highShare (-(4*t^3)/(1+t^4)^2) t := by
    convert (hasDerivAt_const t (1:ℝ)).fun_div (((hasDerivAt_id' t).fun_pow 4).const_add 1)
      (by dsimp; positivity) using 1 <;> try rfl
    norm_num
  have H : 0 < baseSignal t := by unfold baseSignal; positivity
  have J : 0 < routed t := by unfold routed highShare; positivity
  rw [alpha_eq d H, alpha_eq (L := routed) (d.fun_mul ((v.const_mul 64).const_add 1)) J]
  unfold routed baseSignal highShare
  constructor <;> field_simp <;> ring

theorem routing_peak :
    alpha baseSignal 4 < alpha baseSignal 2 ∧ alpha baseSignal 2 < alpha baseSignal (1/2) ∧
    alpha routed (1/2) < alpha routed 2 ∧ alpha routed 4 < alpha routed 2 ∧
    3 < alpha routed 2 := by
  have a := routed_slope (by norm_num : (0:ℝ)<1/2)
  have b := routed_slope (by norm_num : (0:ℝ)<2)
  have c := routed_slope (by norm_num : (0:ℝ)<4)
  rw [a.1, a.2, b.1, b.2, c.1, c.2]
  norm_num

open Filter

/-- Weighted moments vanish even after multiplying by one power of time. -/
theorem moment_limit {w r f : ι → ℝ} (hr : ∀ i, 0 ≤ r i) (hf : ∀ i, r i = 0 → f i = 0) :
    Tendsto (fun t => t * moment (mass w r t) f) atTop (nhds 0) := by
  have h : ∀ i ∈ (univ : Finset ι),
      Tendsto (fun t => t * (mass w r t i * f i)) atTop (nhds (0:ℝ)) := by
    intro i _
    rcases (hr i).eq_or_lt with e|p
    · simp [hf i e.symm]
    · have H := (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 1 _ p).mul_const (w i * f i)
      simp only [rpow_one, zero_mul] at H
      exact H.congr fun t => by unfold mass; ring
  simpa only [sum_const_zero, ← mul_sum, moment] using
    tendsto_finsetSum (a := fun _ => 0) univ h

theorem floor_limit {w r : ι → ℝ} (hr : ∀ i, 0 ≤ r i) {F : ℝ} (hp : 0 < F)
    (h : ∀ t, F ≤ loss w r t) :
    Tendsto (alpha (loss w r)) atTop (nhds 0) := by
  have H := moment_limit (w := w) hr (f := r) fun _ e => e
  have B := H.abs.div_const F
  rw [abs_zero, zero_div] at B
  rw [tendsto_zero_iff_norm_tendsto_zero]
  simp only [Real.norm_eq_abs]
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds B
    (.of_forall fun _ => abs_nonneg _) (.of_forall fun t => ?_)
  have p := hp.trans_le (h t)
  unfold loss at p
  rw [spectral_alpha w r p, mean, ← mul_div_assoc, abs_div, abs_of_pos p]
  exact div_le_div_of_nonneg_left (abs_nonneg _) hp (h t)

/-- A gap above the floor forces positive curvature once the mean rate is small. -/
theorem held_gap {a r : ι → ℝ} {t δ : ℝ} (ha : ∀ i, 0 ≤ a i)
    (hp : 0 < ∑ i, a i) (hg : ∀ i, r i = 0 ∨ δ ≤ r i) (hd : 0 < δ)
    (ht : 0 < t) (hm : 0 < mean a r) (late : 1 < t * (δ - mean a r)) :
    0 < t * (t * variance a r - mean a r) := by
  have H : δ * moment a r ≤ ∑ i, a i * (r i)^2 := by
    unfold moment
    rw [mul_sum]
    apply sum_le_sum
    intro i _
    rw [mul_left_comm, sq]
    rcases hg i with e|e
    · simp [e]
    · exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right e (hd.trans_le e).le) (ha i)
  have V : mean a r * (δ - mean a r) ≤ variance a r := by
    rw [variance_eq _ _ hp, mul_sub, mul_comm (mean a r) δ, ← sq]
    refine sub_le_sub ?_ le_rfl
    unfold mean
    rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right H hp.le
  apply mul_pos ht
  have H' := mul_lt_mul_of_pos_left late hm
  nlinarith [mul_le_mul_of_nonneg_left V ht.le]

/-- Factoring out the slowest exponential turns the empirical tail into a floor. -/
theorem shift_alpha {w r : ι → ℝ} {t : ℝ} (g : ℝ) (h : 0 < loss w r t) :
    alpha (loss w (fun i => g + r i)) t = g*t + alpha (loss w r) t := by
  have e : ∀ i, mass w (fun i => g + r i) t i = exp (-g*t) * mass w r t i := by
    intro i
    unfold mass
    rw [neg_add, add_mul, exp_add]
    ring
  have D : loss w (fun i => g + r i) t = exp (-g*t) * loss w r t := by
    simp only [loss, e, mul_sum]
  have M : moment (mass w (fun i => g + r i) t) (fun i => g + r i) =
      exp (-g*t) * (g * loss w r t + moment (mass w r t) r) := by
    simp only [moment, loss, e, mul_sum, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    ring
  rw [spectral_alpha _ _ (D.symm ▸ mul_pos (exp_pos _) h : 0 < loss w (fun i => g+r i) t),
    spectral_alpha w r h, mean, mean, M]
  unfold loss at D h ⊢
  rw [D]
  field_simp

theorem training_tail {w r : ι → ℝ} (hw : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ r i)
    {F g : ℝ} (hp : 0 < F) (hg : 0 < g) (h : ∀ t, F ≤ loss w r t) :
    ∀ᶠ t in atTop, -t * deriv (alpha (loss w (fun i => g + r i))) t < 0 := by
  have p := fun t => hp.trans_le (h t)
  have E : alpha (loss w (fun i => g + r i)) = fun x => g*x + alpha (loss w r) x :=
    funext fun x => shift_alpha g (p x)
  have e : alpha (loss w r) = fun x => x * mean (mass w r x) r :=
    funext fun x => spectral_alpha w r (p x)
  have H := moment_limit (w := w) hr (f := fun i => (r i)^2) (by intro i hi; simp [hi])
  filter_upwards [H.eventually_lt_const (mul_pos hg hp), eventually_gt_atTop 0] with t ht ht'
  have v := (fixed_rate w r hw (p t)).1
  rw [E, e, (((hasDerivAt_id' t).const_mul g).fun_add ((hasDerivAt_id' t).fun_mul v)).deriv]
  have b : t * variance (mass w r t) r < g := by
    rw [variance_eq _ _ (p t), mul_sub, ← mul_div_assoc]
    apply lt_of_le_of_lt (sub_le_self _ (mul_nonneg ht'.le (sq_nonneg _)))
    exact (div_lt_iff₀ (p t)).mpr (ht.trans_le (mul_le_mul_of_nonneg_left (h t) hg.le))
  have m : 0 ≤ mean (mass w r t) r := div_nonneg (sum_nonneg fun i _ =>
    mul_nonneg (mul_nonneg (hw i) (exp_pos _).le) (hr i)) (p t).le
  exact mul_neg_of_neg_of_pos (neg_neg_of_pos ht') (by linarith)


/-- After an initial offset, slope and curvature of the full floored power law. -/
theorem power_floor {A s p F t : ℝ} (hA : 0 < A) (hp : 0 < p)
    (hs : 0 ≤ s) (hF : 0 ≤ F) (ht : 0 < t) :
    let S := power A s p
    let q := S t / (F + S t)
    let L := fun x => F + S x
    alpha L t = p*t/(t+s)*q ∧
    -t * deriv (alpha L) t = q*p*t/(t+s)^2 * (p*t*(1-q)-s) ∧
    (0 < -t * deriv (alpha L) t ↔ s < p*t*(1-q)) := by
  have h : 0 < t+s := by positivity
  have hS : 0 < power A s p t := mul_pos hA (rpow_pos_of_pos h _)
  have d : ∀ x, 0 < power A s p x → DifferentiableAt ℝ (power A s p) x := by
    intro x hx
    have hn : x+s ≠ 0 := by
      intro eq
      simp [power, eq, zero_rpow (neg_ne_zero.mpr hp.ne')] at hx
    exact ((((hasDerivAt_id' x).add_const s).rpow_const (p := -p)
      (.inl hn)).const_mul A).differentiableAt
  have b := shifted_power (p := p) hA h
  have g := floor_law hF hS d b.2
  have hq := div_pos hS (add_pos_of_nonneg_of_pos hF hS)
  dsimp only
  rw [g.1, g.2, b.1]
  exact ⟨rfl, floor_turn hp ht hs hq⟩

theorem held_tail {w r : ι → ℝ} (hw : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ r i)
    {F δ : ℝ} (hp : 0 < F) (hd : 0 < δ) (h : ∀ t, F ≤ loss w r t)
    (hg : ∀ i, r i = 0 ∨ δ ≤ r i) (active : ∃ i, 0 < w i ∧ 0 < r i) :
    ∀ᶠ t in atTop, 0 < -t * deriv (alpha (loss w r)) t := by
  obtain ⟨i,hi,hi'⟩ := active
  have p := fun t => hp.trans_le (h t)
  filter_upwards [(floor_limit hr hp h).eventually_lt_const one_pos,
    eventually_gt_atTop (2 / δ)] with t ht ht'
  have pt : 0 < t := lt_trans (by positivity) ht'
  have a : ∀ j, 0 ≤ mass w r t j := fun j => mul_nonneg (hw j) (exp_pos _).le
  have m : 0 < mean (mass w r t) r :=
    div_pos (sum_pos' (fun j _ => mul_nonneg (a j) (hr j))
      ⟨i,mem_univ _,mul_pos (mul_pos hi (exp_pos _)) hi'⟩) (p t)
  rw [fixed_curvature _ _ hw p]
  rw [spectral_alpha w r (p t)] at ht
  exact held_gap a (p t) hg hd pt m (by linarith [(div_lt_iff₀ hd).mp ht'])

/-- Any common linear log-fit, including OLS with fixed windows and intercept. -/
theorem window_product {a b : ι → ℝ} (c : ι → ℝ) (ha : ∀ i, 0 < a i) (hb : ∀ i, 0 < b i) :
    (∑ i, c i * log (a i * b i)) =
      (∑ i, c i * log (a i)) + ∑ i, c i * log (b i) := by
  simp only [Real.log_mul (ha _).ne' (hb _).ne', mul_add, sum_add_distrib]

theorem log_time_slope {L : ℝ → ℝ} {x d : ℝ}
    (hd : HasDerivAt L d (exp x)) (hp : 0 < L (exp x)) :
    HasDerivAt (fun y => log (L (exp y))) (-alpha L (exp x)) x := by
  rw [alpha_eq hd hp]
  rw [neg_mul, neg_neg, mul_comm]
  exact (hd.log hp.ne').comp x (Real.hasDerivAt_exp x)

theorem normalized_source {w r : ι → ℝ} (h : 0 < ∑ i, w i) (t : ℝ) :
    let a := fun i => w i / ∑ j, w j
    (∑ i, a i) = 1 ∧ loss a r t = loss w r t / loss w r 0 := by
  dsimp only
  rw [← sum_div, div_self h.ne']
  simp only [loss, mass, mul_zero, exp_zero, mul_one, div_mul_eq_mul_div, sum_div, and_self]

theorem loss_positive {w r : ι → ℝ} (h : ∑ i, w i = 1) (hw : ∀ i, 0 ≤ w i) (t : ℝ) :
    0 < loss w r t := by
  have e : ∃ i, 0 < w i := by
    by_contra! hn
    have z := sum_nonpos (s := univ) fun i _ => hn i
    linarith
  obtain ⟨i,hi⟩ := e
  exact sum_pos' (fun j _ => mul_nonneg (hw j) (exp_pos _).le)
    ⟨i, mem_univ _, mul_pos hi (exp_pos _)⟩

/-- The same-batch term is observed for reuse two. The boundary term also
contains the second update and cannot be interpreted as routing alone. -/
theorem reuse_two (a b : ℕ → ℝ) (n : ℕ) :
    log (a 0) - log (b n) =
      (∑ i ∈ range (n+1), (log (a i) - log (b i))) +
      ∑ i ∈ range n, (log (b i) - log (a (i+1))) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ (fun i => log (b i) - log (a (i+1)))]
    linarith

#print axioms alpha_eq
#print axioms log_clock
#print axioms variance_nonneg
#print axioms variance_eq
#print axioms rate_flow
#print axioms alignment_threshold
#print axioms mass_flow
#print axioms spectral_alpha
#print axioms fixed_rate
#print axioms fixed_curvature
#print axioms gap_sum
#print axioms mean_order
#print axioms gap_tilt
#print axioms fast_tail
#print axioms source_order
#print axioms residual_bound
#print axioms floor_law
#print axioms power_flow
#print axioms shifted_power
#print axioms floor_turn
#print axioms mono_flow
#print axioms mono_alpha
#print axioms memory_split
#print axioms source_counterexamples
#print axioms rotating_rate
#print axioms online_split
#print axioms routing_positive
#print axioms crossed_split
#print axioms routed_slope
#print axioms routing_peak
#print axioms moment_limit
#print axioms floor_limit
#print axioms held_gap
#print axioms shift_alpha
#print axioms training_tail
#print axioms power_floor
#print axioms held_tail
#print axioms window_product
#print axioms log_time_slope
#print axioms normalized_source
#print axioms loss_positive
#print axioms reuse_two

end Paper1Theory.DynamicAlpha
