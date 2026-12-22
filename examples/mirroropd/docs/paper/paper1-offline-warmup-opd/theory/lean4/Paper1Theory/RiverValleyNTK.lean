module

public import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Tactic.Convert
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.GCongr
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.Positivity

/-! Conditional results for a local spectral model. All loss derivatives use
fixed prefixes. A separate rational certificate treats a periodic polar orbit. -/

public section
namespace Paper1Theory.RiverValleyNTK
open Real MeasureTheory Finset Filter
open scoped RealInnerProductSpace Topology
noncomputable section

/-- The continuum model on the whole positive rank axis, including its constant. -/
theorem continuum {a b r : ℝ} (ha : 0 < a) (hb : 1 < b) (hr : 0 < r) (c : ℝ) :
    (∫ k : ℝ in Set.Ioi 0, c * k ^ (-b) * exp (-(r * k ^ (-a)))) =
    c / a * r ^ (-((b-1)/a)) * Gamma ((b-1)/a) := by
  let s := (b-1)/a
  have hs : 0 < s := div_pos (sub_pos.mpr hb) ha
  have H := integral_comp_rpow_Ioi (fun y : ℝ => y ^ (s-1) * exp (-(r*y)))
    (neg_ne_zero.mpr ha.ne')
  rw [integral_rpow_mul_exp_neg_mul_Ioi hs hr] at H
  rw [rpow_neg hr.le, ← inv_rpow hr.le, ← one_div, mul_assoc, ← H, ← integral_const_mul]
  refine setIntegral_congr_fun measurableSet_Ioi fun k hk => ?_
  change 0 < k at hk
  rw [smul_eq_mul, abs_neg, abs_of_pos ha, ← rpow_mul hk.le]
  have he : k ^ (-b) = k ^ (-a - 1) * k ^ (-a * (s - 1)) := by
    rw [← rpow_add hk]
    congr 1
    dsimp [s]
    field_simp
    ring
  rw [he]
  field_simp

theorem amplitude_scale {r t : ℝ} (hr : 0 < r) (ht : 0 < t) (c a s : ℝ) :
    c/a * (r*t) ^ (-s) * Gamma s = (c/a * r ^ (-s) * Gamma s) * t ^ (-s) := by
  rw [Real.mul_rpow hr.le ht.le]
  ring

theorem mode_flow (e l t : ℝ) :
    HasDerivAt (fun v => e * exp (-2*l*v)) (-2*l*(e * exp (-2*l*t))) t := by
  convert (((hasDerivAt_id' t).const_mul (-2*l)).exp.const_mul e) using 1
  ring

variable {ι : Type*} [Fintype ι]

theorem fisher_psd (p v : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (h : ∑ i, p i = 1) :
    0 ≤ ∑ i, p i * (v i)^2 - (∑ i, p i * v i)^2 := by
  let m := ∑ i, p i * v i
  have H : 0 ≤ ∑ i, p i * (v i - m)^2 :=
    sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)
  simp_rw [show ∀ i, p i * (v i - m)^2 =
    p i * v i ^ 2 - p i * v i * (2*m) + p i * m^2 from fun i => by ring] at H
  rw [sum_add_distrib, sum_sub_distrib, ← sum_mul, ← sum_mul, h] at H
  change 0 ≤ _ - m ^ 2
  change 0 ≤ _ - m * (2*m) + 1 * m^2 at H
  linarith

theorem fisher_trace [Nonempty ι] (p : ι → ℝ) (h : ∑ i, p i = 1) :
    (∑ i, (p i - (p i)^2)) = 1 - ∑ i, (p i)^2 ∧
    (∑ i, (p i - (p i)^2)) ≤ 1 - (univ.sup' univ_nonempty p)^2 ∧
    1 - (univ.sup' univ_nonempty p)^2 ≤ 2 * (1 - univ.sup' univ_nonempty p) := by
  obtain ⟨i, hi, he⟩ := exists_mem_eq_sup' univ_nonempty p
  rw [sum_sub_distrib, h, he]
  exact ⟨rfl, sub_le_sub_left (single_le_sum (f := fun j => p j ^ 2)
    (fun j _ => sq_nonneg _) hi) _, by nlinarith [sq_nonneg (1 - p i)]⟩

theorem change_bank (p w f : ι → ℝ) (q : ι → ℝ) (h : ∀ i, q i = p i * w i) :
    ∑ i, q i * f i = ∑ i, p i * (w i * f i) := by
  simp_rw [h, mul_assoc]

variable [DecidableEq ι]

/-- Perturb logit j by t, starting from a strictly positive softmax p. -/
def tilt (p : ι → ℝ) (j : ι) (t : ℝ) (i : ι) :=
  p i * exp ((if i = j then (1:ℝ) else 0) * t) / (1 - p j + p j * exp t)

omit [Fintype ι] in
@[simp] theorem tilt_zero (p : ι → ℝ) (j : ι) : tilt p j 0 = p := by
  ext i
  simp [tilt]

def fisher (p : ι → ℝ) (i j : ι) := p i * ((if i = j then 1 else 0) - p j)
def rkl (p q : ι → ℝ) := ∑ i, p i * (log (p i) - log (q i))
def grad (p q : ι → ℝ) (i : ι) := p i * (log (p i) - log (q i) - rkl p q)

omit [Fintype ι] in
theorem tilt_deriv (p : ι → ℝ) (i j : ι) :
    HasDerivAt (fun t => tilt p j t i) (fisher p i j) 0 := by
  let d : ℝ := if i = j then 1 else 0
  have H := (((hasDerivAt_id' (0:ℝ)).const_mul d).exp.const_mul (p i)).div
    (((hasDerivAt_id' (0:ℝ)).exp.const_mul (p j)).const_add (1 - p j)) (by simp)
  convert H using 1
  · rfl
  by_cases h : i = j <;> simp [fisher, d, h]
  ring

omit [Fintype ι] in
theorem log_tilt_deriv {p : ι → ℝ} (hp : ∀ i, 0 < p i) (i j : ι) :
    HasDerivAt (fun t => log (tilt p j t i)) ((if i = j then 1 else 0) - p j) 0 := by
  convert (tilt_deriv p i j).log (by simpa using (hp i).ne') using 1
  simp only [tilt_zero, fisher]
  field_simp [(hp i).ne']

theorem fkl_grad {p q : ι → ℝ} (hp : ∀ i, 0 < p i) (hq : ∑ i, q i = 1) (j : ι) :
    HasDerivAt (fun t => rkl q (tilt p j t)) (p j - q j) 0 := by
  unfold rkl
  convert HasDerivAt.fun_sum (u := univ) (fun i _ =>
    ((log_tilt_deriv hp i j).const_sub (log (q i))).const_mul (q i)) using 1
  simp [mul_sub, mul_ite, ← sum_mul, hq]

omit [Fintype ι] in
theorem fkl_hessian (p q : ι → ℝ) (i j : ι) :
    HasDerivAt (fun t => tilt p j t i - q i) (fisher p i j) 0 :=
  (tilt_deriv p i j).sub_const _

theorem rkl_grad {p : ι → ℝ} (hp : ∀ i, 0 < p i) (h : ∑ i, p i = 1)
    (q : ι → ℝ) (j : ι) :
    HasDerivAt (fun t => rkl (tilt p j t) q) (grad p q j) 0 := by
  unfold rkl
  convert HasDerivAt.fun_sum (u := univ) (fun i _ =>
    (tilt_deriv p i j).mul ((log_tilt_deriv hp i j).sub_const (log (q i)))) using 1
  simp only [tilt_zero, fisher, sum_add_distrib, mul_sub (p _) (ite _ _ _) _]
  simp_rw [sub_mul, mul_right_comm (p _) (p j) _, sum_sub_distrib]
  simp [mul_ite, ite_mul, ← sum_mul, h, grad, rkl]
  ring

/-- Entry (i,j) is a derivative of the actual KL gradient along the softmax path. -/
theorem rkl_hessian {p : ι → ℝ} (hp : ∀ i, 0 < p i) (h : ∑ i, p i = 1)
    (q : ι → ℝ) (i j : ι) :
    HasDerivAt (fun t => grad (tilt p j t) q i)
      (fisher p i j + (if i = j then grad p q i else 0) -
        grad p q i * p j - p i * grad p q j) 0 := by
  convert (tilt_deriv p i j).mul (((log_tilt_deriv hp i j).sub_const
    (log (q i))).sub (rkl_grad hp h q j)) using 1
  · rfl
  simp only [Pi.sub_apply, tilt_zero, grad, fisher]
  split <;> ring

/-- Binary log-odds offset -3 and p=1/4 yield negative diagonal curvature. -/
theorem negative_curvature {g : ℝ} (hg : g = 1/4 * (1-1/4) * (-3)) :
    (1/4:ℝ)*(1-1/4) + g - g*(1/4) - (1/4)*g < 0 := by
  rw [hg]
  norm_num

/-! The independent variables are log update count and log learning rate. -/
def sig (A a p x y : ℝ) := A * exp (-a * (x+p*y))
def risk (F A a p : ℝ) (N : ℝ → ℝ → ℝ) (x y : ℝ) := F + sig A a p x y + N x y
def clock (L : ℝ → ℝ → ℝ) (x y : ℝ) :=
  deriv (fun v => log (L x v)) y / deriv (fun v => log (L v y)) x

theorem local_slopes {F A a p x y dx dy : ℝ} {N : ℝ → ℝ → ℝ}
    (hx : HasDerivAt (fun v => N v y) dx x) (hy : HasDerivAt (N x) dy y)
    (hl : 0 < risk F A a p N x y) :
    deriv (fun v => log (risk F A a p N v y)) x =
      (-a * sig A a p x y + dx) / risk F A a p N x y ∧
    deriv (fun v => log (risk F A a p N x v)) y =
      (-a * p * sig A a p x y + dy) / risk F A a p N x y := by
  have h₁ : HasDerivAt (fun v => sig A a p v y) (-a * sig A a p x y) x := by
    convert ((((hasDerivAt_id' x).add_const (p*y)).const_mul (-a)).exp.const_mul A) using 1
    · rfl
    unfold sig
    ring
  have h₂ : HasDerivAt (sig A a p x) (-a*p * sig A a p x y) y := by
    convert (((((hasDerivAt_id' y).const_mul p).const_add x).const_mul (-a)).exp.const_mul A) using 1
    · rfl
    unfold sig
    ring
  exact ⟨(((h₁.const_add F).add hx).log hl.ne').deriv,
    (((h₂.const_add F).add hy).log hl.ne').deriv⟩

theorem general_clock {F A a p x y dx dy : ℝ} {N : ℝ → ℝ → ℝ}
    (hx : HasDerivAt (fun v => N v y) dx x) (hy : HasDerivAt (N x) dy y)
    (hl : 0 < risk F A a p N x y) (hd : dx < a * sig A a p x y) :
    clock (risk F A a p N) x y =
    p - (dy - p*dx) / (a * sig A a p x y - dx) := by
  obtain ⟨h₁,h₂⟩ := local_slopes hx hy hl
  have hn : -(a * sig A a p x y) + dx ≠ 0 := by linarith
  rw [clock, h₁, h₂]
  field_simp [hl.ne', hn, (sub_pos.mpr hd).ne']
  ring

def wall (C k _x y : ℝ) := C * exp (k*y)

theorem clock_identity {F A a k C x y : ℝ} (ha : 0 < a)
    (hs : 0 < sig A a 1 x y) (hl : 0 < risk F A a 1 (wall C k) x y) :
    clock (risk F A a 1 (wall C k)) x y =
      1 - k/a * (wall C k x y / sig A a 1 x y) := by
  have hy : HasDerivAt (wall C k x) (k * wall C k x y) y := by
    convert (((hasDerivAt_id' y).const_mul k).exp.const_mul C) using 1
    · rfl
    unfold wall
    ring
  rw [general_clock (N := wall C k) (hasDerivAt_const x (wall C k x y)) hy hl (mul_pos ha hs)]
  simp only [mul_zero, sub_zero]
  ring

theorem clock_negative {a k n : ℝ} (ha : 0 < a) (hk : 0 < k) :
    1 - k/a*n < 0 ↔ a/k < n := by
  rw [sub_neg, div_lt_iff₀ hk, div_mul_eq_mul_div, lt_div_iff₀ ha]
  ring_nf

theorem clock_order {a k n₁ n₂ : ℝ} (ha : 0 < a) (hk : 0 < k) (h : n₁ < n₂) :
    1 - k/a*n₂ < 1 - k/a*n₁ :=
  sub_lt_sub_left (mul_lt_mul_of_pos_left h (div_pos hk ha)) _

/-- The local sign of the bias due to inverse-square lag is opposite to noise. -/
theorem lag_bias {a s d k n : ℝ} (ha : 0 < a*s) (hd : k*n < 2*d) :
    1 < 1 - (k*n - 2*d)/(a*s) := by
  have := div_neg_of_neg_of_pos (sub_neg.mpr hd) ha
  linarith

/-! A fixed-preconditioner quadratic wall. The noise is held for one block. -/
def heldStep (r e z : ℝ) : ℕ → ℝ
  | 0 => e
  | n+1 => r * heldStep r e z n - (1-r) * z

theorem held_block (r e z : ℝ) (n : ℕ) :
    heldStep r e z n = r^n * e - (1-r^n)*z := by
  induction n with
  | zero => simp [heldStep]
  | succ n ih => rw [heldStep, ih, pow_succ]; ring

omit [DecidableEq ι] in
theorem block_second (w e z : ι → ℝ) (r : ℝ) (n : ℕ)
    (h : ∑ i, w i * (e i * z i) = 0) :
    ∑ i, w i * heldStep r (e i) (z i) n ^ 2 =
      (r^n)^2 * ∑ i, w i * e i ^ 2 + (1-r^n)^2 * ∑ i, w i * z i ^ 2 := by
  simp_rw [held_block, show ∀ i, w i * (r^n * e i - (1-r^n)*z i)^2 =
    (r^n)^2 * (w i * e i ^ 2) + (1-r^n)^2 * (w i * z i ^ 2) -
    (2*r^n*(1-r^n)) * (w i * (e i * z i)) from fun i => by ring]
  rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum, h]
  ring

def variance (b v : ℝ) := v * (1-b) / (1+b)

theorem equilibrium {b v V : ℝ} (hb : |b| < 1) :
    V = b^2*V + (1-b)^2*v ↔ V = variance b v := by
  have hl := (abs_lt.mp hb).1
  have hu := (abs_lt.mp hb).2
  unfold variance
  rw [eq_div_iff (by linarith : 1+b ≠ 0)]
  constructor
  · intro h
    apply mul_left_cancel₀ (by linarith : 1-b ≠ 0)
    linarith
  · intro h
    linarith [congrArg (fun t : ℝ => (1-b)*t) h]

theorem reuse_order {r v : ℝ} {m n : ℕ} (hr : 0 < r) (hu : r < 1)
    (hv : 0 < v) (hm : m < n) : variance (r^m) v < variance (r^n) v := by
  have hp : r^n < r^m := pow_right_strictAnti₀ hr hu hm
  unfold variance
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  nlinarith [mul_lt_mul_of_pos_left hp hv]

theorem variance_limit {b v : ℝ} (hb : |b| < 1) (V : ℕ → ℝ)
    (h : ∀ n, V (n+1) = b^2 * V n + (1-b)^2*v) :
    Tendsto V atTop (𝓝 (variance b v)) := by
  have hfix := (equilibrium (V := variance b v) hb).mpr rfl
  have he : V = fun n => (b^2)^n * (V 0 - variance b v) + variance b v := by
    ext n
    induction n with
    | zero => simp
    | succ n ih => rw [h, ih, pow_succ (b^2)]; linarith
  rw [he]
  have ht := tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg b)
    (by nlinarith [sq_abs b, abs_nonneg b] : b^2 < 1)
  simpa using ((ht.mul_const (V 0 - variance b v)).add_const (variance b v))

def advance (r d e : ℝ) := r * e - d
def track (r d : ℝ) := -d/(1-r)

theorem tracking_2d (r s d f : ℝ) (hr : r ≠ 1) (hs : s ≠ 1) :
    (advance r d (track r d), advance s f (track s f)) = (track r d, track s f) := by
  unfold advance track
  ext <;> field_simp [sub_ne_zero.mpr hr.symm, sub_ne_zero.mpr hs.symm] <;> ring

theorem tracking_transient {r : ℝ} (d : ℝ) (hr : r ≠ 1) (e : ℕ → ℝ)
    (he : ∀ n, e (n+1) = advance r d (e n)) (n : ℕ) :
    e n - track r d = r^n * (e 0 - track r d) := by
  have h := congrArg Prod.fst (tracking_2d r r d d hr hr)
  change advance r d (track r d) = track r d at h
  induction n with
  | zero => simp
  | succ n ih =>
    rw [he, pow_succ, mul_comm (r^n), mul_assoc, ← ih]
    unfold advance at *
    linarith

theorem ema_ramp (β l d η m : ℝ) (hl : l ≠ 0) (he : η ≠ 0)
    (hm : m = -d/η) :
    let e := -d/(η*l)
    let u := β*m+(1-β)*l*e
    u = m ∧ e - η*u - d = e := by
  dsimp
  rw [hm]
  constructor <;> field_simp <;> ring

theorem memory_16 :
    (1:ℝ)/(1-0.8) = 5 ∧ (1:ℝ)/(1-0.95) = 20 ∧
    (0.8:ℝ)^16 < 0.029 ∧ (0.95:ℝ)^16 > 0.44 := by norm_num

/-! Exact scalar polar descent with a moving minimizer. No floating point
evaluation or external decision procedure enters the certificates. -/
structure Orbit where
  x : ℚ
  m : ℚ
  loss : ℚ
  wrong : ℕ
deriving DecidableEq

def polarStep (β target : ℚ) (v : Orbit) : Orbit :=
  let e := v.x - target
  let m := β * v.m + (1-β)*e
  let u : ℚ := if m > 0 then 1 else if m < 0 then -1 else 0
  ⟨v.x-u, m, v.loss + e^2, v.wrong + if u*target > 0 then 1 else 0⟩

def half (β d : ℚ) (v : Orbit) := (polarStep β d)^[16] v
def cycle32 (β : ℚ) (v : Orbit) := half β (-10) (half β 10 v)
def b80 : ℚ := 4/5
def b95 : ℚ := 19/20
def m80 : ℚ := 1115476426248/156882857921
def m95 : ℚ := 4803056756001316173767/943801413567621167681

set_option maxRecDepth 10000 in
set_option maxHeartbeats 2000000 in
theorem periodic_polar :
    cycle32 b80 ⟨-7,m80,0,0⟩ = ⟨-7,m80,32*149,2⟩ ∧
    cycle32 b95 ⟨-3,m95,0,0⟩ = ⟨-3,m95,32*194,10⟩ := by
  decide +kernel

/-- A constant-norm sign step in a stationary eigendirection can overshoot forever. -/
def signMove (h x : ℝ) := if 0 < x then x-h else if x < 0 then x+h else x

theorem polar_floor {h x : ℝ} (hx : 0 < x) (hh : x < h) :
    signMove h (signMove h x) = x ∧ h^2/4 ≤ (x^2+(signMove h x)^2)/2 := by
  have hf : signMove h x = x - h := ite_eq_left hx
  rw [hf, signMove, ite_eq_right (not_lt.mpr (sub_nonpos.mpr hh.le)),
    ite_eq_left (sub_neg.mpr hh)]
  exact ⟨by ring, by nlinarith [sq_nonneg (x - h/2)]⟩

omit [DecidableEq ι] in
theorem polar_stable_rank (s : ι → ℝ) (h : ∀ i, s i = 1) :
    ∑ i, s i ^ 2 = (Fintype.card ι : ℝ) := by simp [h]

/-- At equal norm, uniform singular values put more squared mass on
the tail than any reference with smaller average tail power. -/
theorem polar_share {r n head tail : ℝ} (hr : 0 < r) (hn : 0 < n)
    (hs : 0 < head + tail) (he : tail * r < head * n) :
    tail / (head + tail) < n / (r+n) := by
  rw [div_lt_div_iff₀ hs (by positivity)]
  nlinarith

theorem wall_cost {s₁ s₂ gap : ℝ} (h : s₁ < s₂) (hg : 0 < gap) (base : ℝ) :
    base + gap*s₁ < base + gap*s₂ := by gcongr

/-! Accumulation along an independently chosen unit direction. -/
section Coherence
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem net_energy (v z : E) (r : ℝ) (hv : ‖v‖ = 1) (hz : ⟪v,z⟫ = 0) :
    ‖r • v + z‖^2 = r^2 + ‖z‖^2 := by
  rw [norm_add_sq_real, real_inner_smul_left, hz, norm_smul, hv, mul_one,
    Real.norm_eq_abs, sq_abs]
  ring

theorem drift_bound (v z d : E) (r : ℝ) (hv : ‖v‖ = 1)
    (hz : ⟪v,z⟫ = 0) (hr : ‖z‖ + 2 * ‖d‖ < r) :
    ‖z + d‖ < ⟪v, r • v + z + d⟫ := by
  rw [inner_add_right, inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
    hv, hz]
  have hd := abs_real_inner_le_norm v d
  rw [hv, one_mul] at hd
  linarith [(abs_le.mp hd).1, norm_add_le z d]

omit [DecidableEq ι] in
theorem updates_sq (u : ι → E) :
    ‖∑ i, u i‖^2 = ∑ i, ∑ j, ⟪u i, u j⟫ := by
  rw [← real_inner_self_eq_norm_sq, sum_inner]
  simp_rw [inner_sum]

theorem alignment_threshold {T μ V D S : ℝ} (ht : 0 < T) (hv : 0 < V) :
    T*S*V + D^2 < (T*μ)^2 ↔ S + D^2/(T*V) < T*(μ^2/V) := by
  field_simp

theorem reuse_covariance {Ω : Type*} [Fintype Ω] (w : Ω → ℝ)
    (z : Ω → ι → E) (V : ℝ)
    (h : ∀ i j, ∑ ω, w ω * ⟪z ω i, z ω j⟫ = if i = j then V else 0) (S : ℝ) :
    ∑ ω, w ω * ‖∑ i, S • z ω i‖ ^ 2 = (Fintype.card ι : ℝ) * S^2 * V := by
  simp_rw [← Finset.smul_sum, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, updates_sq,
    mul_left_comm (w _) (S^2), ← mul_sum]
  simp_rw [mul_sum]
  rw [sum_comm]
  simp_rw [sum_comm (s := (univ : Finset Ω))]
  simp_rw [← mul_sum, h]
  simp
  ring

theorem two_intervals (u v : E) :
    ‖u+v‖^2 = ‖u‖^2 + 2*⟪u,v⟫ + ‖v‖^2 := norm_add_sq_real _ _

end Coherence

theorem stationary_wall_slope {r : ℝ → ℝ} {x : ℝ} (v : ℝ) (n : ℕ)
    (hr : HasDerivAt r (-(1-r x)) x) (hp : 0 < r x) :
    HasDerivAt (fun y => variance (r y ^ n) v)
      (2*v*n*(1-r x)*r x^(n-1) / (1+r x^n)^2) x := by
  have hh := hr.pow n
  convert (((hh.const_sub 1).const_mul v).div (hh.const_add 1) (by simp only [Pi.pow_apply]; positivity)) using 1
  · rfl
  simp only [Pi.pow_apply]
  ring

theorem attenuation {μ σ : ℝ} (hs : 0 < σ) :
    (μ / √(μ^2 + σ^2))^2 = (μ^2 / σ^2)/(1+μ^2 / σ^2) := by
  rw [div_pow, Real.sq_sqrt (by positivity)]
  field_simp
  ring

theorem denominator_floor {F L α : ℝ} (h : 0 < L) :
    -((-α * (L-F))/L) = α*(1-F/L) := by field_simp

theorem gram_transport {X Y : Type*} [AddCommGroup X] [Module ℝ X]
    [AddCommGroup Y] [Module ℝ Y] (A : X →ₗ[ℝ] Y) (B : Y →ₗ[ℝ] X)
    (x : X) (l : ℝ) (hx : x ≠ 0) (hl : l ≠ 0) (he : B (A x) = l • x) :
    A x ≠ 0 ∧ A (B (A x)) = l • A x := by
  constructor
  · intro h
    rw [h, map_zero] at he
    exact (smul_ne_zero hl hx) he.symm
  · rw [he, map_smul]

theorem quadratic_step (x h d l : ℝ) :
    l/2*(x-h*d)^2 - l/2*x^2 = -h*(l*x)*d + h^2/2*(l*d^2) := by ring

theorem momentum_boundary (β z : ℝ) (hb : β < 1) :
    1 + (1+β-(1-β)*z) + β = 0 ↔ z = 2*(1+β)/(1-β) := by
  rw [eq_div_iff (sub_pos.mpr hb).ne']
  constructor <;> intro h <;> linarith

theorem balanced_angle {s w d t : ℝ} (hp : 0 < s^2 + w^2) (hd : d < 1) :
    (s^2 + d*w^2)/(s^2+w^2) = d + (1-d) * (s^2/(s^2+w^2)) ∧
    ((s^2 + d*w^2)/(s^2+w^2) < d+(1-d)*t ↔ s^2/(s^2+w^2) < t) := by
  have h : (s^2 + d*w^2)/(s^2+w^2) = d + (1-d) * (s^2/(s^2+w^2)) := by
    field_simp
    ring
  rw [h, add_lt_add_iff_left, mul_lt_mul_iff_right₀ (sub_pos.mpr hd)]
  simp

/- Finite sum derivative of the bank risk under an effective clock exp(x). -/
omit [DecidableEq ι] in
theorem finite_slope (E l : ι → ℝ) (x : ℝ) :
    HasDerivAt (fun y => ∑ i, E i * exp (-2*l i*exp y))
      (∑ i, -2*l i * exp x * (E i * exp (-2*l i*exp x))) x := by
  apply HasDerivAt.fun_sum
  intro i _
  convert (mode_flow (E i) (l i) (exp x)).comp x (Real.hasDerivAt_exp x) using 1
  · rfl
  ring

/-- The reuse derivative increases under a sufficient short-block condition. -/
def sensitivity (r : ℝ) (n : ℕ) := (n:ℝ)*r^(n-1)/(1+r^n)^2

theorem sensitivity_step {r : ℝ} {n : ℕ} (hn : 0 < n) (hp : 0 < r) (hu : r < 1)
    (h : (n:ℝ) < (n+1:ℝ)*r) : sensitivity r n < sensitivity r (n+1) := by
  have he : r^n = r^(n-1)*r := by rw [← pow_succ, Nat.sub_add_cancel hn]
  have ht : (n:ℝ)*r^(n-1) < (n+1:ℝ)*r^n := by
    conv_rhs => rw [he]
    nlinarith [mul_lt_mul_of_pos_right h (show 0 < r^(n-1) by positivity)]
  have hs : r^(n+1) < r^n := pow_right_strictAnti₀ hp hu (Nat.lt_succ_self n)
  unfold sensitivity
  rw [Nat.add_sub_cancel, Nat.cast_add, Nat.cast_one]
  apply lt_of_lt_of_le (div_lt_div_of_pos_right ht (by positivity : 0 < (1+r^n)^2))
  exact div_le_div_of_nonneg_left (by positivity) (by positivity) (by gcongr)

/-- The direction of the cross-bank influence on a linearized update. -/
theorem linear_influence {X Y : Type*} [AddCommGroup X] [Module ℝ X]
    [AddCommGroup Y] [Module ℝ Y] (J : X →ₗ[ℝ] Y) (P : X →ₗ[ℝ] X)
    (g : X) (η : ℝ) :
    J ((-η) • P g) = (-η) • J (P g) := by rw [map_smul]

theorem low_rank_gain {e₁ e₂ δ l₁ l₂ t₁ t₂ : ℝ}
    (hd : 0 < δ) (ht : t₁ < t₂) :
    (e₁+δ)*t₁ + (e₂-δ)*t₂ < e₁*t₁ + e₂*t₂ ∧
    (l₁*e₁+l₂*e₂) + δ*(l₁-l₂) = l₁*(e₁+δ) + l₂*(e₂-δ) := by
  exact ⟨by nlinarith [mul_pos hd (sub_pos.mpr ht)], by ring⟩

theorem proxy_ambiguity :
    (1:ℝ) + 2 = 0 + 3 ∧ (1:ℝ) + 2*(1/4) = 0 + 3*(1/2) ∧
    (1:ℝ)/4 ≠ 1/2 := by norm_num


/-! Geometric diagnostics: the entropy comparison assumes a flat orthogonal tail. -/
def flatEntropy (n f : ℝ) := -f*log f - (1-f)*log ((1-f)/n)

theorem entropy_deriv {n f : ℝ} (hn : 0 < n) (hf : 0 < f) (hu : f < 1) :
    HasDerivAt (flatEntropy n) (log ((1-f)/n) - log f) f := by
  have a := hasDerivAt_id' f
  have c := a.const_sub 1
  have hp := sub_pos.mpr hu
  convert (a.neg.fun_mul (a.log hf.ne')).sub
    (c.fun_mul ((c.div_const n).log (div_pos hp hn).ne')) using 1
  · rfl
  simp only [Pi.neg_apply]
  field_simp
  ring

theorem flatter_rank {n : ℝ} (hn : 0 < n) :
    StrictAntiOn (fun f => exp (flatEntropy n f)) (Set.Ioo (1/(n+1)) 1) := by
  have hd : ∀ f ∈ Set.Ioo (1/(n+1)) 1, HasDerivAt (flatEntropy n)
      (log ((1-f)/n) - log f) f := fun f hf =>
    entropy_deriv hn (lt_trans (by positivity) hf.1) hf.2
  have H : StrictAntiOn (flatEntropy n) (Set.Ioo (1/(n+1)) 1) := by
    apply strictAntiOn_of_deriv_neg (convex_Ioo _ _) (fun x hx => (hd x hx).continuousAt.continuousWithinAt)
    intro x hx
    have hm := interior_subset hx
    rw [(hd x hm).deriv]
    apply sub_neg.mpr
    exact Real.log_lt_log (div_pos (sub_pos.mpr hm.2) hn) ((div_lt_iff₀ hn).mpr
      (by linarith [(div_lt_iff₀ (by positivity : 0 < n+1)).mp hm.1]))
  intro x hx y hy h
  exact Real.exp_lt_exp.mpr (H hx hy h)

/-- Advance and wall components are separated before measuring the secant elasticity. -/
theorem displacement_elasticity {η₁ η₂ b₁ b₂ : ℝ}
    (h₁ : 0 < η₁) (h₂ : η₁ < η₂) (hb : 0 < b₁) (hc : 0 < b₂) :
    (log (η₂*b₂) - log (η₁*b₁))/(log η₂ - log η₁) =
      1 + (log b₂ - log b₁)/(log η₂ - log η₁) ∧
    ((log (η₂*b₂) - log (η₁*b₁))/(log η₂ - log η₁) < 1 ↔ b₂ < b₁) := by
  have h := sub_pos.mpr (Real.log_lt_log h₁ h₂)
  rw [log_mul (h₁.trans h₂).ne' hc.ne', log_mul h₁.ne' hb.ne']
  constructor
  · field_simp
    ring
  · rw [div_lt_iff₀ h, ← Real.log_lt_log_iff hc hb]
    constructor <;> intro h' <;> linarith

section Feature
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

omit [InnerProductSpace ℝ E] in
/-- The new increment outside a fixed subspace is bounded if the
linear map barely reaches it and the actual Taylor remainder is small. -/
theorem local_barrier (res move nonlinear : E) (a R L ε : ℝ)
    (h : ‖move‖ ≤ a*R) (h' : ‖nonlinear‖ ≤ L*R^2/2)
    (ht : a*R + L*R^2/2 + ε < ‖res‖) : ε < ‖res - (move + nonlinear)‖ := by
  linarith [norm_sub_norm_le res (move + nonlinear), norm_add_le move nonlinear]

theorem readout_step (v response : E) (hv : ‖v‖ = 1) :
    ‖v-response‖^2 < 1 ↔ ‖response‖^2 < 2*⟪v,response⟫ := by
  rw [norm_sub_sq_real, hv]
  constructor <;> intro h <;> linarith

theorem coherent_escape (v z d : E) (s ε : ℝ) (hv : ‖v‖ = 1)
    (hz : ⟪v,z⟫ = 0) (hs : ε + ‖d‖ < s) :
    ε < ⟪v, s • v + z + d⟫ := by
  rw [inner_add_right, inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hv, hz]
  have h := (abs_le.mp (abs_real_inner_le_norm v d)).1
  rw [hv, one_mul] at h
  linarith

omit [DecidableEq ι] in
theorem drift_energy (w : ι → ℝ) (z : ι → E) (d : E)
    (hw : ∑ i, w i = 1) (hz : ∑ i, w i * ⟪z i,d⟫ = 0) :
    ∑ i, w i * ‖z i + d‖^2 = (∑ i, w i * ‖z i‖^2) + ‖d‖^2 := by
  simp_rw [norm_add_sq_real, mul_add, mul_left_comm (w _) (2:ℝ), sum_add_distrib]
  rw [← mul_sum, hz, ← sum_mul, hw]
  ring
end Feature

theorem longer_reuse_clock {a s C r : ℝ} {n : ℕ} (ha : 0 < a) (hs : 0 < s)
    (hc : 0 < C) (hn : 0 < n) (hp : 0 < r) (hu : r < 1) (h : (n:ℝ) < (n+1:ℝ)*r) :
    1 - C*sensitivity r (n+1)/(a*s) < 1 - C*sensitivity r n/(a*s) := by
  exact sub_lt_sub_left (div_lt_div_of_pos_right
    (mul_lt_mul_of_pos_left (sensitivity_step hn hp hu h) hc) (mul_pos ha hs)) _

theorem wall_reversal {g x : ℝ} (h : 1 < g) (hu : g < 2) (hx : x ≠ 0) :
    x*((1-g)*x) < 0 ∧ |1-g| < 1 := by
  constructor
  · nlinarith [mul_neg_of_neg_of_pos (sub_neg.mpr h) (sq_pos_of_ne_zero hx)]
  · rw [abs_lt]
    constructor <;> linarith


section Bank
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem rank_one_rate (y u ky : E) (δ : ℝ) :
    ⟪y, ky + (δ * ⟪u,y⟫) • u⟫ = ⟪y,ky⟫ + δ * ⟪y,u⟫^2 := by
  rw [inner_add_right, real_inner_smul_right, real_inner_comm u y]
  ring

omit [DecidableEq ι] in
theorem noise_decompose (w : ι → ℝ) (g : ι → E) (μ : E)
    (hw : ∑ i, w i = 1) (hm : ∑ i, w i • g i = μ) :
    ∑ i, w i * ‖g i - μ‖^2 = (∑ i, w i * ‖g i‖^2) - ‖μ‖^2 := by
  have hi : ∑ i, w i * ⟪g i,μ⟫ = ‖μ‖^2 := by
    simp_rw [← real_inner_smul_left, ← sum_inner, hm, real_inner_self_eq_norm_sq]
  simp_rw [norm_sub_sq_real, mul_add, mul_sub, mul_left_comm (w _) (2:ℝ),
    sum_add_distrib, sum_sub_distrib]
  rw [← mul_sum, hi, ← sum_mul, hw]
  ring

theorem effective_batch {B V M : ℝ} (hb : 0 < B) (hv : 0 < V) (hm : 0 < M) :
    M / (V/B) = B / (V/M) := by field_simp

theorem signal_advantage {l₁ l₂ t : ℝ} (ht : 0 < t) (h : l₂ < l₁) :
    exp (-2*l₁*t) < exp (-2*l₂*t) := by
  rw [Real.exp_lt_exp]
  nlinarith [mul_lt_mul_of_pos_right h ht]

theorem transient_lag {r : ℝ} (hr : 0 < r) (hu : r < 1) (d : ℝ) (e : ℕ → ℝ)
    (he : ∀ n, e (n+1) = advance r d (e n)) :
    Tendsto e atTop (𝓝 (track r d)) := by
  have ht := (tendsto_pow_atTop_nhds_zero_of_lt_one hr.le hu).mul_const (e 0 - track r d)
  have eq : e = fun n => r^n * (e 0 - track r d) + track r d := by
    ext n
    linarith [tracking_transient d hu.ne e he n]
  rw [eq]
  simpa using ht.add_const (track r d)

theorem polar_cost {l h x : ℝ} (hl : 0 < l) (hx : 0 < x) (hh : x < h) :
    l*h^2/8 ≤ l/4*(x^2 + (signMove h x)^2) := by
  nlinarith [mul_le_mul_of_nonneg_left (polar_floor hx hh).2 hl.le]

theorem block_clock {F A a C x y : ℝ} {r : ℝ → ℝ} (n : ℕ)
    (hr : HasDerivAt r (-(1-r y)) y) (hp : 0 < r y)
    (hl : 0 < risk F A a 1 (fun _ t => variance (r t ^ n) C) x y)
    (hs : 0 < a * sig A a 1 x y) :
    clock (risk F A a 1 (fun _ t => variance (r t ^ n) C)) x y =
      1 - (2*C*(1-r y))*sensitivity (r y) n / (a*sig A a 1 x y) := by
  rw [general_clock (N := fun _ t => variance (r t ^ n) C)
    (hasDerivAt_const x _) (stationary_wall_slope C n hr hp) hl hs]
  unfold sensitivity
  simp only [mul_zero, sub_zero]
  ring

theorem radius_cannot_align {s w : ℝ} (hs : s^2 ≤ w^2) :
    s^2/(s^2+w^2) ≤ 1/2 := by
  by_cases hz : s^2+w^2 = 0
  · rw [hz, div_zero]; norm_num
  rw [div_le_iff₀ (lt_of_le_of_ne (by positivity) (Ne.symm hz))]
  linarith


/-- With equal weights and uncorrelated draws the mean gradient has variance V/B. -/
theorem mean_second {Ω : Type*} [Fintype Ω] (w : Ω → ℝ)
    (z : Ω → ι → E) (V : ℝ) (hc : 0 < (Fintype.card ι : ℝ))
    (h : ∀ i j, ∑ ω, w ω * ⟪z ω i, z ω j⟫ = if i = j then V else 0) :
    ∑ ω, w ω * ‖∑ i, (1/(Fintype.card ι : ℝ)) • z ω i‖ ^ 2 =
      V/(Fintype.card ι : ℝ) := by
  rw [reuse_covariance w z V h]
  field_simp

/-- The complete threshold starts from noise draws, not their aggregated variance. -/
theorem block_alignment {Ω : Type*} [Fintype Ω] (w : Ω → ℝ)
    (z : Ω → ι → E) (d : E) (μ S T V : ℝ) (ht : 0 < T) (hv : 0 < V)
    (hT : T = (Fintype.card ι : ℝ)*S) (hw : ∑ i, w i = 1)
    (h : ∀ i j, ∑ ω, w ω * ⟪z ω i, z ω j⟫ = if i = j then V else 0)
    (hd : ∑ ω, w ω * ⟪∑ i, S • z ω i,d⟫ = 0) :
    (∑ ω, w ω * ‖(∑ i, S • z ω i) + d‖^2) < (T*μ)^2 ↔
      S + ‖d‖^2/(T*V) < T*(μ^2/V) := by
  rw [drift_energy w (fun ω => ∑ i, S • z ω i) d hw hd, reuse_covariance w z V h,
      ← alignment_threshold ht hv, hT]
  ring_nf

/-- For slowly moving input gradients a stationary upper envelope is
β Δ/(1-β). This is a bound on the filter, not on closed-loop optimization. -/
theorem ema_lag {β Δ : ℝ} (hb : 0 ≤ β) (hu : β < 1)
    (m g : ℕ → E) (h0 : ‖m 0 - g 0‖ ≤ β*Δ/(1-β))
    (hd : ∀ k, ‖g k - g (k+1)‖ ≤ Δ)
    (hm : ∀ k, m (k+1) = β • m k + (1-β) • g (k+1)) (n : ℕ) :
    ‖m n - g n‖ ≤ β*Δ/(1-β) := by
  induction n with
  | zero => exact h0
  | succ n ih =>
    have he : m (n+1) - g (n+1) = β • ((m n - g n) + (g n - g (n+1))) := by
      rw [hm, sub_smul, one_smul, sub_add_sub_cancel, smul_sub]
      abel
    rw [he, norm_smul, Real.norm_eq_abs, abs_of_nonneg hb]
    calc
      _ ≤ β * (β*Δ/(1-β) + Δ) :=
        mul_le_mul_of_nonneg_left ((norm_add_le _ _).trans <| add_le_add ih (hd n)) hb
      _ = _ := by field_simp [sub_pos.mpr hu]; ring

theorem lag_envelopes (Δ : ℝ) :
    0.80*Δ/(1-0.80) = 4*Δ ∧ 0.95*Δ/(1-0.95) = 19*Δ := by
  constructor <;> ring

theorem momentum_mode (e prev m η β l : ℝ) (h : e = prev - η*m) :
    e - η*(β*m+(1-β)*l*e) = (1+β-(1-β)*(η*l))*e - β*prev := by
  rw [h]
  ring

theorem binary_gradient (p q : Fin 2 → ℝ) (hp : p 0 = 1/4) (hp' : p 1 = 3/4)
    (h : (log (p 0) - log (q 0)) - (log (p 1) - log (q 1)) = -3) :
    grad p q 0 = -9/16 ∧
    fisher p 0 0 + grad p q 0 - grad p q 0 * p 0 - p 0 * grad p q 0 = -3/32 := by
  have hg : grad p q 0 = -9/16 := by
    unfold grad rkl
    rw [Fin.sum_univ_two, hp, hp']
    rw [hp, hp'] at h
    linarith
  exact ⟨hg, by rw [hg, fisher, hp]; norm_num⟩

theorem source_formula {a b l t u : ℝ} (ha : 0 < a) (hb : 1 < b) (hl : 0 < l)
    (ht : 0 < t) (hu : 0 < u) (c : ℝ) :
    (∫ k : ℝ in Set.Ioi 0, c * k ^ (-b) * exp (-((2*l*t*u) * k ^ (-a)))) =
    (c/a * (2*l*t) ^ (-((b-1)/a)) * Gamma ((b-1)/a)) * u ^ (-((b-1)/a)) := by
  rw [continuum ha hb (by positivity), amplitude_scale (by positivity) hu]

end Bank

/-! No power law is needed to read out an elasticity from a finite spectrum.
The time sensitivities are local hypotheses at one evaluation point. -/
def modeWeight (E l t : ℝ) := 2 * l * t * (E * exp (-2*l*t))

def finiteRisk (F : ℝ) (E l : ι → ℝ) (t : ι → ℝ → ℝ → ℝ)
    (N : ℝ → ℝ → ℝ) (x y : ℝ) :=
  F + (∑ i, E i * exp (-2*l i * t i x y)) + N x y

omit [DecidableEq ι] in
theorem modal_clock {F x y dx dy : ℝ} {E l p : ι → ℝ}
    {t : ι → ℝ → ℝ → ℝ} {N : ℝ → ℝ → ℝ}
    (tx : ∀ i, HasDerivAt (fun z => t i z y) (t i x y) x)
    (ty : ∀ i, HasDerivAt (t i x) (p i * t i x y) y)
    (nx : HasDerivAt (fun z => N z y) dx x) (ny : HasDerivAt (N x) dy y)
    (hl : 0 < finiteRisk F E l t N x y)
    (hd : dx < ∑ i, modeWeight (E i) (l i) (t i x y)) :
    clock (finiteRisk F E l t N) x y =
      ((∑ i, p i * modeWeight (E i) (l i) (t i x y)) - dy) /
      ((∑ i, modeWeight (E i) (l i) (t i x y)) - dx) := by
  let w := fun i => modeWeight (E i) (l i) (t i x y)
  have hx : HasDerivAt (fun z => ∑ i, E i * exp (-2*l i * t i z y))
      (-(∑ i, w i)) x := by
    rw [← sum_neg_distrib]
    apply HasDerivAt.fun_sum
    intro i _
    convert (mode_flow (E i) (l i) (t i x y)).comp x (tx i) using 1
    · rfl
    unfold w modeWeight
    ring
  have hy : HasDerivAt (fun z => ∑ i, E i * exp (-2*l i * t i x z))
      (-(∑ i, p i * w i)) y := by
    rw [← sum_neg_distrib]
    apply HasDerivAt.fun_sum
    intro i _
    convert (mode_flow (E i) (l i) (t i x y)).comp y (ty i) using 1
    · rfl
    unfold w modeWeight
    ring
  have dx' : deriv (fun z => log (finiteRisk F E l t N z y)) x =
      (-(∑ i, w i) + dx) / finiteRisk F E l t N x y :=
    (((hx.const_add F).add nx).log hl.ne').deriv
  have dy' : deriv (fun z => log (finiteRisk F E l t N x z)) y =
      (-(∑ i, p i * w i) + dy) / finiteRisk F E l t N x y :=
    (((hy.const_add F).add ny).log hl.ne').deriv
  change dx < ∑ i, w i at hd
  have hn : -(∑ i, w i) + dx ≠ 0 := by linarith
  rw [clock, dx', dy']
  change _ = ((∑ i, p i * w i) - dy) / ((∑ i, w i) - dx)
  field_simp [hl.ne', hn, (sub_pos.mpr hd).ne']
  ring

omit [DecidableEq ι] in
theorem modal_band (p w : ι → ℝ) (lo hi : ℝ) (hw : ∀ i, 0 ≤ w i)
    (hs : 0 < ∑ i, w i) (hp : ∀ i, lo ≤ p i ∧ p i ≤ hi) :
    lo ≤ (∑ i, p i * w i) / (∑ i, w i) ∧ (∑ i, p i * w i) / (∑ i, w i) ≤ hi := by
  rw [le_div_iff₀ hs, div_le_iff₀ hs, mul_sum, mul_sum]
  exact ⟨sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hp i).1 (hw i),
    sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hp i).2 (hw i)⟩

/-- Compare two steps of the same length on a common held-out bank.
Keep the Taylor remainders, so the comparison need not assume a quadratic model. -/
def stepChange (h gain curvature remainder : ℝ) :=
  -h * gain + h^2/2 * curvature + remainder

theorem matched_direction {h : ℝ} (hh : 0 < h) (g₁ g₂ c₁ c₂ r₁ r₂ : ℝ) :
    stepChange h g₁ c₁ r₁ < stepChange h g₂ c₂ r₂ ↔
    g₁ - g₂ > h/2 * (c₁-c₂) + (r₁-r₂)/h := by
  unfold stepChange
  conv_rhs => rw [gt_iff_lt, ← lt_sub_iff_add_lt', div_lt_iff₀ hh]
  constructor <;> intro hyp <;> linarith

theorem tail_penalty {h gap s₁ s₂ g₁ g₂ r₁ r₂ : ℝ} (hh : 0 < h)
    (hg : 0 < gap) (hs : s₁ < s₂) (ha : g₂ ≤ g₁) (hr : r₁ ≤ r₂) (base : ℝ) :
    stepChange h g₁ (base + gap*s₁) r₁ < stepChange h g₂ (base + gap*s₂) r₂ := by
  rw [matched_direction hh]
  have hc := wall_cost hs hg base
  have hn := mul_neg_of_pos_of_neg (half_pos hh) (sub_neg.mpr hc)
  have he := div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hr) hh.le
  linarith
end
end Paper1Theory.RiverValleyNTK
#print axioms Paper1Theory.RiverValleyNTK.continuum
#print axioms Paper1Theory.RiverValleyNTK.amplitude_scale
#print axioms Paper1Theory.RiverValleyNTK.mode_flow
#print axioms Paper1Theory.RiverValleyNTK.fisher_psd
#print axioms Paper1Theory.RiverValleyNTK.fisher_trace
#print axioms Paper1Theory.RiverValleyNTK.change_bank
#print axioms Paper1Theory.RiverValleyNTK.tilt_zero
#print axioms Paper1Theory.RiverValleyNTK.tilt_deriv
#print axioms Paper1Theory.RiverValleyNTK.log_tilt_deriv
#print axioms Paper1Theory.RiverValleyNTK.fkl_grad
#print axioms Paper1Theory.RiverValleyNTK.fkl_hessian
#print axioms Paper1Theory.RiverValleyNTK.rkl_grad
#print axioms Paper1Theory.RiverValleyNTK.rkl_hessian
#print axioms Paper1Theory.RiverValleyNTK.negative_curvature
#print axioms Paper1Theory.RiverValleyNTK.local_slopes
#print axioms Paper1Theory.RiverValleyNTK.general_clock
#print axioms Paper1Theory.RiverValleyNTK.clock_identity
#print axioms Paper1Theory.RiverValleyNTK.clock_negative
#print axioms Paper1Theory.RiverValleyNTK.clock_order
#print axioms Paper1Theory.RiverValleyNTK.lag_bias
#print axioms Paper1Theory.RiverValleyNTK.held_block
#print axioms Paper1Theory.RiverValleyNTK.block_second
#print axioms Paper1Theory.RiverValleyNTK.equilibrium
#print axioms Paper1Theory.RiverValleyNTK.reuse_order
#print axioms Paper1Theory.RiverValleyNTK.variance_limit
#print axioms Paper1Theory.RiverValleyNTK.tracking_2d
#print axioms Paper1Theory.RiverValleyNTK.tracking_transient
#print axioms Paper1Theory.RiverValleyNTK.ema_ramp
#print axioms Paper1Theory.RiverValleyNTK.memory_16
#print axioms Paper1Theory.RiverValleyNTK.periodic_polar
#print axioms Paper1Theory.RiverValleyNTK.polar_floor
#print axioms Paper1Theory.RiverValleyNTK.polar_stable_rank
#print axioms Paper1Theory.RiverValleyNTK.polar_share
#print axioms Paper1Theory.RiverValleyNTK.wall_cost
#print axioms Paper1Theory.RiverValleyNTK.net_energy
#print axioms Paper1Theory.RiverValleyNTK.drift_bound
#print axioms Paper1Theory.RiverValleyNTK.updates_sq
#print axioms Paper1Theory.RiverValleyNTK.alignment_threshold
#print axioms Paper1Theory.RiverValleyNTK.reuse_covariance
#print axioms Paper1Theory.RiverValleyNTK.two_intervals
#print axioms Paper1Theory.RiverValleyNTK.stationary_wall_slope
#print axioms Paper1Theory.RiverValleyNTK.attenuation
#print axioms Paper1Theory.RiverValleyNTK.denominator_floor
#print axioms Paper1Theory.RiverValleyNTK.gram_transport
#print axioms Paper1Theory.RiverValleyNTK.quadratic_step
#print axioms Paper1Theory.RiverValleyNTK.momentum_boundary
#print axioms Paper1Theory.RiverValleyNTK.balanced_angle
#print axioms Paper1Theory.RiverValleyNTK.finite_slope
#print axioms Paper1Theory.RiverValleyNTK.sensitivity_step
#print axioms Paper1Theory.RiverValleyNTK.linear_influence
#print axioms Paper1Theory.RiverValleyNTK.low_rank_gain
#print axioms Paper1Theory.RiverValleyNTK.proxy_ambiguity
#print axioms Paper1Theory.RiverValleyNTK.entropy_deriv
#print axioms Paper1Theory.RiverValleyNTK.flatter_rank
#print axioms Paper1Theory.RiverValleyNTK.displacement_elasticity
#print axioms Paper1Theory.RiverValleyNTK.local_barrier
#print axioms Paper1Theory.RiverValleyNTK.readout_step
#print axioms Paper1Theory.RiverValleyNTK.coherent_escape
#print axioms Paper1Theory.RiverValleyNTK.drift_energy
#print axioms Paper1Theory.RiverValleyNTK.longer_reuse_clock
#print axioms Paper1Theory.RiverValleyNTK.wall_reversal
#print axioms Paper1Theory.RiverValleyNTK.rank_one_rate
#print axioms Paper1Theory.RiverValleyNTK.noise_decompose
#print axioms Paper1Theory.RiverValleyNTK.effective_batch
#print axioms Paper1Theory.RiverValleyNTK.signal_advantage
#print axioms Paper1Theory.RiverValleyNTK.transient_lag
#print axioms Paper1Theory.RiverValleyNTK.polar_cost
#print axioms Paper1Theory.RiverValleyNTK.block_clock
#print axioms Paper1Theory.RiverValleyNTK.radius_cannot_align
#print axioms Paper1Theory.RiverValleyNTK.mean_second
#print axioms Paper1Theory.RiverValleyNTK.block_alignment
#print axioms Paper1Theory.RiverValleyNTK.ema_lag
#print axioms Paper1Theory.RiverValleyNTK.lag_envelopes
#print axioms Paper1Theory.RiverValleyNTK.momentum_mode
#print axioms Paper1Theory.RiverValleyNTK.binary_gradient
#print axioms Paper1Theory.RiverValleyNTK.source_formula
#print axioms Paper1Theory.RiverValleyNTK.modal_clock
#print axioms Paper1Theory.RiverValleyNTK.modal_band
#print axioms Paper1Theory.RiverValleyNTK.matched_direction
#print axioms Paper1Theory.RiverValleyNTK.tail_penalty
