module

public import Mathlib.Analysis.SpecialFunctions.Sigmoid
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecificLimits.Normed
public import Mathlib.Tactic

/-! Reuse with frozen prefix sampling. The sign convention is r = -Γ/h,
where Γ is the derivative in the sampling argument. A first crossing need
not be the supremum over the entire stability set. -/

public section
noncomputable section
namespace Paper1Theory.NonStationaryLR
open Real Filter Topology Finset

def mult (r a : ℝ) (S : ℕ) := r + (1-r)*a^S
def root (q : ℝ) (S : ℕ) := q ^ (S : ℝ)⁻¹
def cut (h q : ℝ) (S : ℕ) := (1 - root q S) / h
def critical (r : ℝ) := (-1-r)/(1-r)

theorem frozen_block (x : ℕ → ℝ) (η h r : ℝ)
    (step : ∀ i, x (i+1) = x i - η * (h * x i - h * r * x 0)) (S : ℕ) :
    x S = mult r (1-η*h) S * x 0 := by
  induction S with
  | zero => simp [mult]
  | succ n ih => rw [step, ih]; unfold mult; rw [pow_succ]; ring

theorem signed_test {r : ℝ} (hr : r < 1) (a : ℝ) (S : ℕ) :
    |mult r a S| < 1 ↔ critical r < a^S ∧ a^S < 1 := by
  have h := sub_pos.mpr hr
  rw [abs_lt, critical, div_lt_iff₀ h, ← mul_lt_mul_iff_right₀ h (b := a^S) (c := 1)]
  unfold mult
  constructor <;> rintro ⟨l,u⟩ <;> constructor <;> linarith

theorem benign {r a : ℝ} (hr : r ∈ Set.Ico (-1 : ℝ) 1) (ha : a ∈ Set.Ioo (0 : ℝ) 1)
    {S : ℕ} (hs : S ≠ 0) : |mult r a S| < 1 := by
  rw [signed_test hr.2]
  exact ⟨lt_of_le_of_lt (div_nonpos_of_nonpos_of_nonneg (by linarith [hr.1])
    (sub_nonneg.mpr hr.2.le)) (pow_pos ha.1 _), pow_lt_one₀ ha.1.le ha.2 hs⟩

theorem nonnegative {r a : ℝ} (hr : r ∈ Set.Ico (0 : ℝ) 1) (ha : |a| < 1)
    {S : ℕ} (hs : S ≠ 0) : |mult r a S| < 1 := by
  have h := pow_lt_one₀ (abs_nonneg a) ha hs
  rw [← abs_pow, abs_lt] at h
  rw [signed_test hr.2]
  refine ⟨lt_of_le_of_lt ?_ h.1, h.2⟩
  rw [critical, div_le_iff₀ (sub_pos.mpr hr.2)]
  linarith [hr.1]

theorem no_small_step {r a : ℝ} (hr : 1 ≤ r) (ha : a ∈ Set.Ioo (0 : ℝ) 1)
    {S : ℕ} (hs : S ≠ 0) : 1 ≤ mult r a S := by
  unfold mult
  nlinarith [mul_nonneg (sub_nonneg.mpr hr) (sub_nonneg.mpr (pow_lt_one₀ ha.1.le ha.2 hs).le)]

theorem neutral (a : ℝ) (S : ℕ) : mult 1 a S = 1 := by simp [mult]

theorem positive_excess {r : ℝ} (hr : 1 < r) (a : ℝ) (S : ℕ) :
    |mult r a S| < 1 ↔ 1 < a^S ∧ a^S < (1+r)/(r-1) := by
  have h := sub_pos.mpr hr
  rw [abs_lt, lt_div_iff₀ h, ← mul_lt_mul_iff_right₀ h (b := 1) (c := a^S)]
  unfold mult
  constructor <;> rintro ⟨l,u⟩ <;> constructor <;> linarith

theorem even_benign {r a : ℝ} (hr : r ∈ Set.Ioo (-1 : ℝ) 1)
    {S : ℕ} (hs : S ≠ 0) (ev : Even S) : |mult r a S| < 1 ↔ |a| < 1 := by
  have hn : critical r < 0 := div_neg_of_neg_of_pos (by linarith [hr.1]) (sub_pos.mpr hr.2)
  rw [signed_test hr.2, ← ev.pow_abs, and_iff_right (hn.trans_le (pow_nonneg (abs_nonneg a) S))]
  simpa using pow_lt_pow_iff_left₀ (abs_nonneg a) (show (0:ℝ) ≤ 1 by norm_num) hs

theorem odd_benign {r a : ℝ} (hr : r ∈ Set.Ioo (-1 : ℝ) 1)
    {S : ℕ} (odd : Odd S) :
    |mult r a S| < 1 ↔ -root ((1+r)/(1-r)) S < a ∧ a < 1 := by
  have hp : 0 < (1+r)/(1-r) := div_pos (by linarith [hr.1]) (sub_pos.mpr hr.2)
  have h : (-root ((1+r)/(1-r)) S)^S = critical r := by
    rw [odd.neg_pow, root, rpow_inv_natCast_pow hp.le (by obtain ⟨j,hj⟩ := odd; omega), critical]
    ring
  rw [signed_test hr.2, ← h]
  exact and_congr (odd.strictMono_pow.lt_iff_lt)
    (by simpa using (odd.strictMono_pow.lt_iff_lt (a := a) (b := (1 : ℝ))))

theorem edge_case (a : ℝ) (S : ℕ) :
    |mult (-1) a S| < 1 ↔ 0 < a^S ∧ a^S < 1 := by
  rw [signed_test (by norm_num : (-1:ℝ)<1)]
  norm_num [critical]

theorem critical_range {r : ℝ} (hr : r < -1) : critical r ∈ Set.Ioo (0 : ℝ) 1 := by
  have den : 0 < 1-r := by linarith
  exact ⟨div_pos (by linarith) den, (div_lt_one den).mpr (by linarith)⟩

theorem root_range {q : ℝ} (hq : q ∈ Set.Ioo (0 : ℝ) 1) {S : ℕ} (hs : S ≠ 0) :
    root q S ∈ Set.Ioo (0 : ℝ) 1 := by
  have hp := rpow_pos_of_pos hq.1 (S : ℝ)⁻¹
  refine ⟨hp, (pow_lt_pow_iff_left₀ hp.le zero_le_one hs).mp ?_⟩
  rw [rpow_inv_natCast_pow hq.1.le hs, one_pow]
  exact hq.2

theorem anti_odd {r a : ℝ} (hr : r < -1) {S : ℕ} (odd : Odd S) :
    |mult r a S| < 1 ↔ root (critical r) S < a ∧ a < 1 := by
  have h : root (critical r) S ^ S = critical r :=
    rpow_inv_natCast_pow (critical_range hr).1.le (by obtain ⟨j,hj⟩ := odd; omega)
  rw [signed_test (by linarith : r < 1)]
  refine and_congr ?_ ?_
  · simpa only [h] using (odd.strictMono_pow.lt_iff_lt (a := root (critical r) S) (b := a))
  · simpa using (odd.strictMono_pow.lt_iff_lt (a := a) (b := (1 : ℝ)))

theorem anti_even {r a : ℝ} (hr : r < -1) {S : ℕ} (hs : S ≠ 0) (ev : Even S) :
    |mult r a S| < 1 ↔ root (critical r) S < |a| ∧ |a| < 1 := by
  rw [signed_test (by linarith : r < 1), ← ev.pow_abs]
  refine and_congr ?_ ?_
  · have hp := (root_range (critical_range hr) hs).1
    simpa only [root, rpow_inv_natCast_pow (critical_range hr).1.le hs] using
      (pow_lt_pow_iff_left₀ hp.le (abs_nonneg a) hs)
  · simpa using pow_lt_pow_iff_left₀ (abs_nonneg a) (show (0:ℝ) ≤ 1 by norm_num) hs

theorem first_boundary {h η r : ℝ} (hh : 0 < h) (hr : r < -1)
    (hl : 0 < η*h) (hu : η*h ≤ 1) {S : ℕ} (hs : S ≠ 0) :
    |mult r (1-η*h) S| < 1 ↔ η < cut h (critical r) S := by
  have hp := (root_range (critical_range hr) hs).1
  have hq : root (critical r) S ^ S = critical r := rpow_inv_natCast_pow (critical_range hr).1.le hs
  rw [signed_test (by linarith : r < 1), and_iff_left (pow_lt_one₀ (sub_nonneg.mpr hu)
    (by linarith : 1-η*h < 1) hs), cut, lt_div_iff₀ hh]
  conv_lhs => lhs; rw [← hq]
  rw [pow_lt_pow_iff_left₀ hp.le (sub_nonneg.mpr hu) hs]
  constructor <;> intro H <;> linarith

theorem first_flip {h r : ℝ} (hh : 0 < h) (hr : r < -1) {S : ℕ} (hs : S ≠ 0) :
    mult r (1 - cut h (critical r) S * h) S = -1 := by
  rw [cut, div_mul_cancel₀ _ hh.ne', sub_sub_cancel, mult, root,
    rpow_inv_natCast_pow (critical_range hr).1.le hs, critical,
    mul_div_cancel₀ _ (by linarith : 1-r ≠ 0)]
  ring


/-- Quantitative two-sided Θ(1/S) and a tighter lower bound for the limit. -/
theorem cut_bounds {q h : ℝ} (hh : 0 < h) (hq : q ∈ Set.Ioo (0 : ℝ) 1)
    {S : ℕ} (hs : S ≠ 0) :
    (1-q)/h ≤ S * cut h q S ∧
    -log q * root q S / h ≤ S * cut h q S ∧ S * cut h q S ≤ -log q / h := by
  have hS : 0 < (S:ℝ) := by positivity
  have hp := (root_range hq hs).1
  have hpow : root q S ^ S = q := rpow_inv_natCast_pow hq.1.le hs
  have he : exp (log q / S) = root q S := by
    rw [root, rpow_def_of_pos hq.1, div_eq_mul_inv]
  have h1 := Real.add_one_le_exp (log q / S)
  rw [he] at h1
  have h2 := Real.add_one_le_exp (-(log q / S))
  rw [exp_neg, he, ← one_div, le_div_iff₀ hp] at h2
  have h3 := one_add_mul_le_pow (by linarith : -2 ≤ root q S - 1) S
  rw [show 1 + (root q S - 1) = root q S by ring, hpow] at h3
  have h4 := mul_le_mul_of_nonneg_left h1 hS.le
  have h5 := mul_le_mul_of_nonneg_left h2 hS.le
  field_simp at h4 h5
  unfold cut
  rw [← mul_div_assoc]
  refine ⟨?_, ?_, ?_⟩ <;> apply (div_le_div_iff_of_pos_right hh).mpr <;> linarith

theorem cut_limit {q h : ℝ} (hh : 0 < h) (hq : q ∈ Set.Ioo (0 : ℝ) 1) :
    Tendsto (fun S : ℕ => S * cut h q S) atTop (𝓝 (-log q / h)) := by
  have ht : Tendsto (fun S : ℕ => root q S) atTop (𝓝 1) := by
    have hm := tendsto_natCast_atTop_atTop (R := ℝ) |>.const_div_atTop (log q)
    simpa only [root, rpow_def_of_pos hq.1, div_eq_mul_inv, Function.comp_def] using
      tendsto_exp_nhds_zero_nhds_one.comp hm
  have hl := (ht.const_mul (-log q)).div_const h
  rw [mul_one] at hl
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' hl tendsto_const_nhds
    ((eventually_gt_atTop 0).mono fun _ hs => (cut_bounds hh hq hs.ne').2.1)
    ((eventually_gt_atTop 0).mono fun _ hs => (cut_bounds hh hq hs.ne').2.2)

theorem spectral_limit {r h : ℝ} (hh : 0 < h) (hr : r < -1) :
    Tendsto (fun S : ℕ => S * cut h (critical r) S) atTop
      (𝓝 (log ((1-r)/(-1-r))/h)) := by
  rw [show (1-r)/(-1-r) = (critical r)⁻¹ by rw [critical, inv_div], log_inv]
  exact cut_limit hh (critical_range hr)

/-! Full-vocabulary two-decision model, summing both positions. -/

def bern (z t : ℝ) :=
  sigmoid z * log (sigmoid z / sigmoid t) +
    (1-sigmoid z) * log ((1-sigmoid z)/(1-sigmoid t))

def fisher (z : ℝ) := sigmoid z * (1-sigmoid z)

theorem sigmoid_odds (z : ℝ) : log (sigmoid z / (1-sigmoid z)) = z := by
  have h : sigmoid z / (1-sigmoid z) = exp z := by
    rw [div_eq_iff (sub_pos.mpr (sigmoid_lt_one z)).ne', sigmoid_def, exp_neg]
    have hp := exp_pos z
    field_simp
    ring
  rw [h, log_exp]

theorem bern_gradient (z t : ℝ) : HasDerivAt (fun y => bern y t) (fisher z * (z-t)) z := by
  have ps := sigmoid_pos z
  have pt := sigmoid_pos t
  have qs := sub_pos.mpr (sigmoid_lt_one z)
  have qt := sub_pos.mpr (sigmoid_lt_one t)
  have ds := hasDerivAt_sigmoid z
  have dc := (hasDerivAt_const z (1:ℝ)).sub ds
  have l := (ds.div_const (sigmoid t)).log (div_pos ps pt).ne'
  have u := (dc.div_const (1-sigmoid t)).log (div_pos qs qt).ne'
  have h : log (sigmoid z / sigmoid t) - log ((1-sigmoid z)/(1-sigmoid t)) = z-t := by
    have hz := sigmoid_odds z
    have ht := sigmoid_odds t
    rw [log_div ps.ne' qs.ne'] at hz
    rw [log_div pt.ne' qt.ne'] at ht
    rw [log_div ps.ne' pt.ne', log_div qs.ne' qt.ne']
    linarith
  refine ((ds.fun_mul l).add (dc.fun_mul u)).congr_deriv ?_
  unfold fisher
  simp only [Pi.sub_apply]
  rw [← h]
  field_simp
  ring

def bank (k c x y : ℝ) := bern (k*y) 0 + sigmoid (k*x)*bern y (-c) +
  (1-sigmoid (k*x))*bern y c

def field (k c x y : ℝ) := k^2 * fisher (k*y) * y +
  fisher y * (y + c * (2*sigmoid (k*x)-1))

theorem frozen_rkl (k c x y : ℝ) :
    HasDerivAt (bank k c x) (field k c x y) y := by
  have d := (bern_gradient (k*y) 0).comp y ((hasDerivAt_id' y).const_mul k)
  refine ((d.add ((bern_gradient y (-c)).const_mul (sigmoid (k*x)))).add
    ((bern_gradient y c).const_mul (1-sigmoid (k*x)))).congr_deriv ?_
  unfold field
  ring

theorem origin_jacobian (k c : ℝ) :
    field k c 0 0 = 0 ∧
    HasDerivAt (field k c 0) ((k^2+1)/4) 0 ∧
    HasDerivAt (fun x => field k c x 0) (c*k/8) 0 := by
  have f : HasDerivAt fisher 0 0 := by
    have dh := hasDerivAt_sigmoid 0
    refine (dh.fun_mul ((hasDerivAt_const 0 (1:ℝ)).sub dh)).congr_deriv ?_
    norm_num [sigmoid_zero]
  have id := hasDerivAt_id' (0:ℝ)
  have sc := id.const_mul k
  have fk := (show HasDerivAt fisher 0 (k*0) by simpa using f).comp 0 sc
  have sk := (hasDerivAt_sigmoid (k*0)).comp 0 sc
  refine ⟨by norm_num [field, sigmoid_zero], ?_, ?_⟩
  · refine ((((fk.const_mul (k^2)).fun_mul id)).add
      (f.fun_mul (id.add_const (c * (2*sigmoid (k*0)-1))))).congr_deriv ?_
    norm_num [fisher, sigmoid_zero, Function.comp_def]
    ring
  · have h := (((sk.const_mul 2).sub_const 1).const_mul c).const_add 0
    refine ((h.const_mul (fisher 0)).const_add (k^2 * fisher (k*0) * 0)).congr_deriv ?_
    norm_num [fisher, sigmoid_zero, Function.comp_def]
    ring

theorem rkl_anti {k c : ℝ} (hk : 0 < k) (hc : 2*(k^2+1)/k < c) :
    -(c*k/8)/((k^2+1)/4) = -c*k/(2*(k^2+1)) ∧ -(c*k/8)/((k^2+1)/4) < -1 := by
  rw [div_lt_iff₀ hk] at hc
  constructor
  · field_simp
    ring
  rw [div_lt_iff₀ (by positivity : 0 < (k^2+1)/4)]
  linarith

theorem binary_example :
    field 1 6 0 0 = 0 ∧ HasDerivAt (field 1 6 0) (1/2) 0 ∧
    HasDerivAt (fun x => field 1 6 x 0) (3/4) 0 ∧
    Tendsto (fun S : ℕ => S * cut (1/2) (critical (-((3/4)/(1/2)))) S)
      atTop (𝓝 (2*log 5)) := by
  have h := origin_jacobian 1 6
  have t := spectral_limit (by norm_num : (0:ℝ) < 1/2) (by norm_num : (-((3/4)/(1/2)):ℝ) < -1)
  norm_num at h t ⊢
  exact ⟨h.1,h.2.1,h.2.2,by convert t using 2; ring⟩


/-- The nonlinear block uses the same behavior parameter x at every step. -/
def train (η : ℝ) : ℕ → ℝ → ℝ
  | 0 => fun x => x
  | n+1 => fun x => train η n x - η * field 1 6 x (train η n x)

theorem example_block (η : ℝ) (S : ℕ) :
    train η S 0 = 0 ∧ HasDerivAt (train η S) (mult (-3/2) (1-η/2) S) 0 := by
  induction S with
  | zero => simpa [train, mult] using (hasDerivAt_id' (0:ℝ))
  | succ n ih =>
    have f : HasDerivAt fisher 0 (train η n 0) := by
      rw [ih.1]
      have d := hasDerivAt_sigmoid 0
      refine (d.fun_mul ((hasDerivAt_const 0 (1:ℝ)).sub d)).congr_deriv ?_
      norm_num [sigmoid_zero]
    have df := f.comp 0 ih.2
    have ds := (((hasDerivAt_sigmoid 0).const_mul 2).sub_const 1).const_mul 6
    have d := (df.fun_mul ih.2).add (df.fun_mul (ih.2.add ds))
    constructor
    · simp [train, ih.1, binary_example.1]
    · simp only [train, field, one_mul, one_pow]
      refine (ih.2.sub (d.const_mul η)).congr_deriv ?_
      simp only [Function.comp_apply, ih.1, fisher, sigmoid_zero, mult, pow_succ]
      ring

/-! Reuse of an additive innovation. ν is the variance of the random
frozen optimum, equal to σ²/(Bh²) in the gradient model. -/

def variance (ν u : ℝ) := ν * (1-u) / (1+u)

theorem stationary {u : ℝ} (hu : |u| < 1) (ν v : ℝ) :
    v = u^2*v + (1-u)^2*ν ↔ v = variance ν u := by
  obtain ⟨l,h⟩ := abs_lt.mp hu
  unfold variance
  rw [eq_div_iff (by linarith : 1+u ≠ 0)]
  constructor
  · intro hv
    apply mul_left_cancel₀ (by linarith : 1-u ≠ 0)
    linarith
  · intro hv
    linarith [congrArg (fun x => (1-u)*x) hv]

theorem variance_flow {u ν : ℝ} (hu : |u| < 1) (v : ℕ → ℝ)
    (hv : ∀ n, v (n+1) = u^2*v n + (1-u)^2*ν) :
    Tendsto v atTop (𝓝 (variance ν u)) := by
  have eq := (stationary hu ν (variance ν u)).mpr rfl
  have sol (n : ℕ) : v n = (u^2)^n * (v 0 - variance ν u) + variance ν u := by
    induction n with
    | zero => ring
    | succ n ih => rw [hv, ih, pow_succ (u^2) n]; linarith
  have h2 : u^2 < 1 := by simpa using pow_lt_one₀ (abs_nonneg u) hu (by decide : 2 ≠ 0)
  have ht := ((tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg u) h2).mul_const
    (v 0 - variance ν u)).add_const (variance ν u)
  rw [zero_mul, zero_add] at ht
  exact ht.congr (fun n => (sol n).symm)

def ratio (a : ℝ) (S : ℕ) := (1+a)/(1-a)*((1-a^S)/(1+a^S))

theorem noise_ratio {a ν : ℝ} (ha : |a| < 1) (hν : 0 < ν) (S : ℕ) :
    variance ν (a^S) / variance ν a = ratio a S := by
  have hm := sub_pos.mpr (abs_lt.mp ha).2
  have hp : 0 < 1+a := by linarith [(abs_lt.mp ha).1]
  unfold variance ratio
  rw [div_div_eq_mul_div, div_mul_div_comm]
  field_simp

theorem small_step_ratio (S : ℕ) :
    Tendsto (fun a : ℝ => ratio a S) (𝓝[≠] (1:ℝ)) (𝓝 (S:ℝ)) := by
  let f := fun a : ℝ => (1+a) * (∑ j ∈ range S, a^j) / (1+a^S)
  have hf : ContinuousAt f 1 := by
    unfold f
    fun_prop (disch := norm_num)
  have one : f 1 = S := by simp [f]
  have ht := hf.continuousWithinAt (s := ({1}ᶜ : Set ℝ))
  rw [ContinuousWithinAt, one] at ht
  refine ht.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with a ha
  have h : 1 - a ≠ 0 := sub_ne_zero.mpr (Ne.symm (show a ≠ 1 from ha))
  unfold f ratio
  rw [← geom_sum_mul_neg a S]
  by_cases hden : 1 + a^S = 0
  · simp [hden]
  field_simp

theorem noise_budget {a t ν : ℝ} (ha : a ∈ Set.Ioo (0:ℝ) 1) (hν : 0 < ν)
    (ht : t ∈ Set.Ioo (0:ℝ) 1) {S : ℕ} (hs : S ≠ 0) :
    variance ν (a^S) ≤ t*ν ↔ root ((1-t)/(1+t)) S ≤ a := by
  have hp := pow_pos ha.1 S
  have ht1 : 0 < 1+t := by linarith [ht.1]
  have hq := div_pos (sub_pos.mpr ht.2) ht1
  have hr := rpow_pos_of_pos hq (S : ℝ)⁻¹
  rw [root, ← pow_le_pow_iff_left₀ hr.le ha.1.le hs, rpow_inv_natCast_pow hq.le hs,
    div_le_iff₀ ht1, variance, div_le_iff₀ (by linarith : 0 < 1+a^S)]
  rw [show t*ν*(1+a^S) = ν*(t*(1+a^S)) by ring, mul_le_mul_iff_right₀ hν]
  constructor <;> intro h <;> linarith

theorem noise_cut {η h t ν : ℝ} (hh : 0 < h) (ha : 1 - η*h ∈ Set.Ioo (0:ℝ) 1)
    (hν : 0 < ν) (ht : t ∈ Set.Ioo (0:ℝ) 1) {S : ℕ} (hs : S ≠ 0) :
    variance ν ((1-η*h)^S) ≤ t*ν ↔ η ≤ cut h ((1-t)/(1+t)) S := by
  rw [noise_budget ha hν ht hs, cut, le_div_iff₀ hh]
  constructor <;> intro h <;> linarith


/-! Directional distances can be projections on a chosen outward normal.
The hypotheses are only imposed while inside the region. -/
theorem safe_block (x : ℕ → ℝ) {η R D : ℝ} (hη : 0 < η) (hD : 0 < D)
    {S : ℕ} (hs : S ≠ 0)
    (step : ∀ j < S, x j < R → x (j+1) - x j ≤ η*D)
    (budget : η < (R-x 0)/(D*S)) : ∀ j ≤ S, x j < R := by
  have h := (lt_div_iff₀ (by positivity : 0 < D*(S:ℝ))).mp budget
  have go (j : ℕ) (hj : j ≤ S) : x j ≤ x 0 + η*D*j ∧ x j < R := by
    induction j with
    | zero => simp; nlinarith [show (0:ℝ) < η*(D*S) by positivity]
    | succ n ih =>
      obtain ⟨a,b⟩ := ih (by omega)
      have e := step n hj b
      have l : x (n+1) ≤ x 0 + η*D*(n.succ:ℝ) := by push_cast; linarith
      have u := mul_le_mul_of_nonneg_left (Nat.cast_le.mpr hj : (n.succ:ℝ) ≤ S) (mul_pos hη hD).le
      exact ⟨l,by linarith⟩
  exact fun j hj => (go j hj).2

theorem forced_exit (x : ℕ → ℝ) {η R d : ℝ} (hd : 0 < d)
    {S : ℕ} (hs : S ≠ 0)
    (step : ∀ j < S, x j < R → η*d ≤ x (j+1) - x j)
    (budget : (R-x 0)/(d*S) ≤ η) : ∃ j ≤ S, R ≤ x j := by
  have h := (div_le_iff₀ (by positivity : 0 < d*(S:ℝ))).mp budget
  by_contra! safe
  have go (j : ℕ) (hj : j ≤ S) : x 0 + η*d*j ≤ x j := by
    induction j with
    | zero => simp
    | succ n ih =>
      have e := step n hj (safe n (by omega))
      push_cast
      linarith [ih (by omega)]
  linarith [go S le_rfl, safe S le_rfl]

/-- Below R the frozen target is r*x. At and above R it is L.
u = (1-ηh)^S and m = r+(1-r)u. -/
def gated (m u R L x : ℝ) := if x < R then m*x else L + u*(x-L)

theorem no_escape {m u R L b : ℝ} (hm : |m| < 1) (hb : 0 < b) (hR : 0 < R)
    (low : m * (-b) < R) :
    (∀ n : ℕ, (gated m u R L)^[n] (-b) < R) ∧
      Tendsto (fun n : ℕ => (gated m u R L)^[n] (-b)) atTop (𝓝 0) := by
  have bound (n : ℕ) : m^n * (-b) < R := by
    rcases le_total 0 m with h | h
    · exact lt_of_le_of_lt (mul_nonpos_of_nonneg_of_nonpos (pow_nonneg h _) (by linarith)) hR
    cases n with
    | zero => simpa using (show -b < R by linarith)
    | succ j =>
      have hn := pow_le_one₀ (abs_nonneg m) hm.le (n := j)
      calc
        _ ≤ |m^(j+1) * (-b)| := le_abs_self _
        _ = |m|^j * (m * (-b)) := by
          rw [abs_mul, abs_pow, pow_succ, abs_neg, abs_of_pos hb, abs_of_nonpos h]
          ring
        _ ≤ m * (-b) := mul_le_of_le_one_left
          (mul_nonneg_of_nonpos_of_nonpos h (by linarith)) hn
        _ < R := low
  have formula (n : ℕ) : (gated m u R L)^[n] (-b) = m^n * (-b) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Function.iterate_succ_apply', ih, gated, ite_eq_left (bound n), pow_succ', mul_assoc]
  constructor
  · intro n; rw [formula]; exact bound n
  · simp_rw [formula]
    simpa using (tendsto_pow_atTop_nhds_zero_of_abs_lt_one hm).mul_const (-b)

theorem capture {m u R L b : ℝ} (hu : u ∈ Set.Ioo (0:ℝ) 1)
    (hb : 0 < b) (hR : 0 < R) (hL : R < L) (hit : R ≤ m * (-b)) :
    (∀ n : ℕ, R ≤ (gated m u R L)^[n+1] (-b)) ∧
      Tendsto (fun n : ℕ => (gated m u R L)^[n+1] (-b)) atTop (𝓝 L) := by
  have formula (n : ℕ) : (gated m u R L)^[n+1] (-b) = L + u^n * (m*(-b) - L) ∧
      R ≤ (gated m u R L)^[n+1] (-b) := by
    induction n with
    | zero =>
      simp only [Nat.zero_add, Function.iterate_one, gated, ite_eq_left (by linarith : -b < R), pow_zero, one_mul]
      exact ⟨by ring,hit⟩
    | succ n ih =>
      rw [Function.iterate_succ_apply' _ (n+1), gated, ite_eq_right (not_lt.mpr ih.2)]
      constructor
      · rw [ih.1, pow_succ]; ring
      · nlinarith [mul_nonneg hu.1.le (sub_nonneg.mpr ih.2),
          mul_nonneg (sub_nonneg.mpr hu.2.le) (sub_nonneg.mpr hL.le)]
  refine ⟨fun n => (formula n).2, ?_⟩
  have ht := ((tendsto_pow_atTop_nhds_zero_of_lt_one hu.1.le hu.2).mul_const
    (m*(-b)-L)).const_add L
  rw [zero_mul, add_zero] at ht
  exact ht.congr fun n => (formula n).1.symm

def gateRatio (r R b : ℝ) := (-r - R/b)/(1-r)

theorem gate_range {r R b : ℝ} (hr : r < 0) (hb : 0 < b) (hR : 0 < R)
    (reach : R < -r*b) : gateRatio r R b ∈ Set.Ioo (0:ℝ) 1 := by
  have d : 0 < 1-r := by linarith
  have h := (div_lt_iff₀ hb).mpr reach
  exact ⟨div_pos (by linarith) d, (div_lt_one d).mpr (by linarith [div_pos hR hb])⟩

theorem gate_cut {r R b h η : ℝ} (hr : r ∈ Set.Ioo (-1 : ℝ) 0) (hb : 0 < b)
    (hR : 0 < R) (reach : R < -r*b) (hh : 0 < h) (ha : 1-η*h ∈ Set.Ioo (0:ℝ) 1)
    {S : ℕ} (hs : S ≠ 0) :
    |mult r (1-η*h) S| < 1 ∧
      (R ≤ mult r (1-η*h) S * (-b) ↔ cut h (gateRatio r R b) S ≤ η) := by
  have d : 0 < 1-r := by linarith [hr.2]
  have hq := gate_range hr.2 hb hR reach
  have hp := (root_range hq hs).1
  have test : cut h (gateRatio r R b) S ≤ η ↔ (1-η*h)^S ≤ gateRatio r R b := by
    rw [cut, div_le_iff₀ hh]
    have eq := pow_le_pow_iff_left₀ ha.1.le hp.le hs
    rw [show root (gateRatio r R b) S ^ S = gateRatio r R b from
      rpow_inv_natCast_pow hq.1.le hs] at eq
    rw [eq]
    constructor <;> intro h <;> linarith
  refine ⟨benign ⟨hr.1.le, by linarith [hr.2]⟩ ha hs, ?_⟩
  rw [test, gateRatio, le_div_iff₀ d]
  unfold mult
  field_simp
  constructor <;> intro h <;> linarith

/-- If anchoring mixes the frozen response with zero at the same curvature,
the dangerous excursion is impossible as soon as -(1-β)r b ≤ R. -/
theorem anchor_barrier {r R b β a : ℝ} (hr : r < 0) (hb : 0 < b)
    (hβ : β ∈ Set.Icc (0:ℝ) 1) (ha : 0 < a) (S : ℕ)
    (safe : -(1-β)*r*b ≤ R) : mult ((1-β)*r) a S * (-b) < R := by
  have hr' := mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hβ.2) hr.le
  have hp := mul_pos (sub_pos.mpr (lt_of_le_of_lt hr' zero_lt_one)) (pow_pos ha S)
  unfold mult
  linarith [mul_pos hp hb]

/-- A constant target T is held for the whole block, even if a threshold
is crossed internally. Only the next refresh changes T. -/
theorem target_block (x : ℕ → ℝ) (a T : ℝ)
    (step : ∀ i, x (i+1) = a*x i + (1-a)*T) (S : ℕ) :
    x S = T + a^S*(x 0 - T) := by
  induction S with
  | zero => ring
  | succ n ih => rw [step, ih, pow_succ]; ring

theorem noise_scale {h t : ℝ} (hh : 0 < h) (ht : t ∈ Set.Ioo (0:ℝ) 1)
    {S : ℕ} (hs : S ≠ 0) :
    2*t/((1+t)*h) ≤ S * cut h ((1-t)/(1+t)) S ∧
    S * cut h ((1-t)/(1+t)) S ≤ 2*t/((1-t)*h) := by
  have hp : 0 < 1+t := by linarith [ht.1]
  have hm := sub_pos.mpr ht.2
  have hq : (1-t)/(1+t) ∈ Set.Ioo (0:ℝ) 1 :=
    ⟨div_pos hm hp, (div_lt_one hp).mpr (by linarith [ht.1])⟩
  have b := cut_bounds hh hq hs
  constructor
  · convert b.1 using 1
    field_simp
    ring
  apply b.2.2.trans
  rw [← log_inv, inv_div]
  apply (div_le_div_of_nonneg_right (Real.log_le_sub_one_of_pos (div_pos hp hm)) hh.le).trans
  field_simp
  linarith

/-! One common block coordinate d = 1-a^S and p = 1-r. With additive
target noise the innovation coefficient is d, while the restoring
coefficient is p*d. The stationary calculation applies before switching. -/
theorem response_coordinate (r a : ℝ) (S : ℕ) :
    mult r a S = 1 - (1-r)*(1-a^S) := by unfold mult; ring

theorem joint_stability {p d : ℝ} (hp : 0 < p) (hd : 0 < d) :
    |1-p*d| < 1 ↔ d < 2/p := by
  rw [abs_lt, lt_div_iff₀ hp]
  constructor
  · rintro ⟨l,_⟩; linarith
  · intro h; constructor <;> linarith [mul_pos hp hd]

theorem joint_variance {p d : ℝ} (hp : 0 < p) (hd : 0 < d) (stable : d < 2/p)
    (ν v : ℝ) :
    v = (1-p*d)^2*v + d^2*ν ↔ v = ν*d/(p*(2-p*d)) := by
  have h := mul_pos hp (sub_pos.mpr (show p*d < 2 by
    rw [lt_div_iff₀ hp] at stable; linarith))
  rw [eq_div_iff h.ne']
  constructor
  · intro hv
    apply mul_left_cancel₀ hd.ne'
    linarith
  · intro hv
    linarith [congrArg (fun x => d*x) hv]

/-- The noise amplitude is d rather than p*d, so the equivalent
target variance for the scalar contraction is ν / p². -/
theorem joint_flow {p d ν : ℝ} (hp : 0 < p) (hd : 0 < d) (stable : d < 2/p)
    (v : ℕ → ℝ) (recurrence : ∀ n, v (n+1) = (1-p*d)^2*v n + d^2*ν) :
    Tendsto v atTop (𝓝 (ν*d/(p*(2-p*d)))) := by
  have hu := (joint_stability hp hd).mpr stable
  have scale : (1-(1-p*d))^2 * (ν/p^2) = d^2*ν := by
    rw [sub_sub_cancel]
    field_simp
  have h := variance_flow (ν := ν/p^2) hu v (by simpa only [scale] using recurrence)
  have e := (stationary hu (ν/p^2) (variance (ν/p^2) (1-p*d))).mpr rfl
  rw [scale] at e
  rw [(joint_variance hp hd stable ν _).mp e] at h
  exact h

def noiseLimit (p t : ℝ) := 2*p*t/(1+p^2*t)
def exitLimit (p b R : ℝ) := (1+R/b)/p

theorem joint_noise {p d t ν : ℝ} (hp : 0 < p) (ht : 0 < t) (hv : 0 < ν)
    (stable : d < 2/p) :
    ν*d/(p*(2-p*d)) ≤ t*ν ↔ d ≤ noiseLimit p t := by
  rw [lt_div_iff₀ hp] at stable
  have h := mul_pos hp (sub_pos.mpr (show p*d < 2 by linarith))
  rw [div_le_iff₀ h, noiseLimit, le_div_iff₀ (by positivity)]
  rw [show t*ν*(p*(2-p*d)) = ν*(t*(p*(2-p*d))) by ring, mul_le_mul_iff_right₀ hv]
  constructor <;> intro h <;> linarith

theorem joint_exit {p b : ℝ} (hp : 0 < p) (hb : 0 < b) (d R : ℝ) :
    R ≤ (1-p*d)*(-b) ↔ exitLimit p b R ≤ d := by
  rw [exitLimit, div_le_iff₀ hp, ← le_sub_iff_add_le', div_le_iff₀ hb]
  constructor <;> intro h <;> linarith

theorem which_first {p t b R : ℝ} (hp : 0 < p) (ht : 0 < t)
    (hb : 0 < b) (hR : R < b) :
    noiseLimit p t < 2/p ∧ exitLimit p b R < 2/p ∧
    (exitLimit p b R ≤ noiseLimit p t ↔ (b+R)/(p^2*(b-R)) ≤ t) := by
  have hq := sub_pos.mpr hR
  unfold noiseLimit exitLimit
  refine ⟨?_, ?_, ?_⟩
  · field_simp; linarith
  · field_simp; linarith
  field_simp
  constructor <;> intro h <;> linarith

/-- Convert the first crossing in d back to an exact learning rate. -/
theorem coordinate_cut {h η D : ℝ} (hh : 0 < h) (ha : 0 ≤ 1-η*h)
    (hD : D ∈ Set.Ioo (0:ℝ) 1) {S : ℕ} (hs : S ≠ 0) :
    D ≤ 1-(1-η*h)^S ↔ cut h (1-D) S ≤ η := by
  have hq : 1-D ∈ Set.Ioo (0:ℝ) 1 := ⟨sub_pos.mpr hD.2, by linarith [hD.1]⟩
  have h := pow_le_pow_iff_left₀ ha (root_range hq hs).1.le hs
  rw [show root (1-D) S ^ S = 1-D from rpow_inv_natCast_pow hq.1.le hs] at h
  rw [le_sub_comm, h, cut, div_le_iff₀ hh]
  constructor <;> intro h <;> linarith

/-- Compare the first boundary with the frozen limit 2/h at the same
curvature. This comparison refers only to the branch next to zero. -/
theorem gap_test {h r K : ℝ} (hh : 0 < h) (hr : r < -1) (hk : 2 < K)
    {S : ℕ} (hs : S ≠ 0) :
    K * cut h (critical r) S ≤ 2/h ↔ (1-2/K)^S ≤ critical r := by
  have hp : 0 < K := by linarith
  have hx : 0 ≤ 1-2/K := sub_nonneg.mpr ((div_le_iff₀ hp).mpr (by linarith))
  have hy := (root_range (critical_range hr) hs).1
  have e := pow_le_pow_iff_left₀ hx hy.le hs
  rw [show root (critical r) S ^ S = critical r from
    rpow_inv_natCast_pow (critical_range hr).1.le hs] at e
  rw [e, cut, ← mul_div_assoc, div_le_div_iff_of_pos_right hh, sub_le_comm,
    le_div_iff₀ hp, mul_comm K]

/-! A finite-horizon certificate. The tail premise is marginal in time.
The innovations need not be independent across rollout boundaries. -/
theorem tail_radius {N : ℕ} (hn : N ≠ 0) {δ v : ℝ} (hδ : δ ∈ Set.Ioo (0:ℝ) 1)
    (hv : 0 < v) :
    let z := sqrt (2*v*log (2*N/δ))
    0 < z ∧ 2*exp (-(z^2)/(2*v)) = δ/N := by
  have hN : (1:ℝ) ≤ N := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hn
  have hp : 1 < 2*N/δ := (lt_div_iff₀ hδ.1).mpr (by linarith [hδ.2])
  have hl := log_pos hp
  dsimp only
  refine ⟨by positivity, ?_⟩
  rw [sq_sqrt (by positivity), neg_div, mul_div_cancel_left₀ _ (by positivity : 2*v ≠ 0),
    exp_neg, exp_log (by linarith : 0 < 2*N/δ)]
  have hd := hδ.1
  field_simp

theorem boundary_guard {Ω : Type*} [Fintype Ω] {N : ℕ} (hn : N ≠ 0)
    (p : Ω → ℝ) (hp : ∀ i, 0 ≤ p i) (one : ∑ i, p i = 1)
    (X : Fin N → Ω → ℝ) (μ : Fin N → ℝ)
    {δ v R A : ℝ} (hδ : δ ∈ Set.Ioo (0:ℝ) 1) (hv : 0 < v)
    (drift : ∀ j, |μ j| ≤ A)
    (tail : ∀ j, ∀ z : ℝ, 0 < z →
      (∑ i, if z ≤ |X j i - μ j| then p i else 0) ≤ 2*exp (-(z^2)/(2*v)))
    (budget : A + sqrt (2*v*log (2*N/δ)) ≤ R) :
    1 - δ ≤ ∑ i, if ∀ j, |X j i| < R then p i else 0 := by
  classical
  let z := sqrt (2*v*log (2*N/δ))
  have hz := tail_radius hn hδ hv
  let bad (j : Fin N) (i : Ω) := if z ≤ |X j i - μ j| then p i else 0
  have hbad (j : Fin N) : (∑ i, bad j i) ≤ δ/N :=
    (tail j z hz.1).trans_eq hz.2
  have total : (∑ i, ∑ j, bad j i) ≤ δ := by
    rw [Finset.sum_comm]
    apply (Finset.sum_le_sum (fun j _ => hbad j)).trans
    simp [mul_div_cancel₀, hn]
  have point (i : Ω) :
      p i ≤ (if ∀ j, |X j i| < R then p i else 0) + ∑ j, bad j i := by
    have nn (j : Fin N) (_ : j ∈ Finset.univ) : 0 ≤ bad j i := by
      unfold bad
      split <;> simp [hp]
    split
    · exact le_add_of_nonneg_right (Finset.sum_nonneg nn)
    · next h =>
      push Not at h
      obtain ⟨j,hj⟩ := h
      have up : |X j i| ≤ |X j i - μ j| + |μ j| := by
        simpa using abs_add_le (X j i - μ j) (μ j)
      have hit : z ≤ |X j i - μ j| := by unfold z; linarith [drift j]
      rw [zero_add]
      apply le_trans _ (Finset.single_le_sum nn (Finset.mem_univ j))
      simp [bad, hit]
  have h := Finset.sum_le_sum (s := Finset.univ) (fun i _ => point i)
  rw [one, Finset.sum_add_distrib] at h
  linarith

theorem split_budget {D K B R τ η L : ℝ} {S : ℕ} (hs : S ≠ 0)
    (hd : 0 < D) (hk : 0 < K) (hb : 0 < B) (hr : 0 < R)
    (ht : τ ∈ Set.Ioo (0:ℝ) 1) (hl : 0 < L)
    (hη : η ≤ min (τ*R/(D*S)) ((1-τ)^2*R^2*B/(2*K*S*L))) :
    D*S*η + sqrt (2*(K*S*η/B)*L) ≤ R := by
  obtain ⟨a,b⟩ := le_min_iff.mp hη
  rw [le_div_iff₀ (by positivity)] at a b
  have h : sqrt (2*(K*S*η/B)*L) ≤ (1-τ)*R := by
    apply sqrt_le_iff.mpr
    refine ⟨mul_nonneg (sub_nonneg.mpr ht.2.le) hr.le, ?_⟩
    field_simp
    linarith
  linarith

/-- A fixed continuation map with nonnegative low multiplier has the
exact basin (-∞, R) for zero. The high branch includes the boundary. -/
theorem reference_basin {m u R L : ℝ} (hm : m ∈ Set.Ico (0:ℝ) 1)
    (hu : u ∈ Set.Ioo (0:ℝ) 1) (hR : 0 < R) (hL : R < L) (x : ℝ) :
    Tendsto (fun n : ℕ => (gated m u R L)^[n] x) atTop
      (𝓝 (if x < R then 0 else L)) := by
  split
  · next hx =>
    have low (n : ℕ) : (gated m u R L)^[n] x = m^n*x ∧ (gated m u R L)^[n] x < R := by
      induction n with
      | zero => simpa using hx
      | succ n ih =>
        rw [Function.iterate_succ_apply', gated, ite_eq_left ih.2]
        refine ⟨by rw [ih.1,pow_succ',mul_assoc], ?_⟩
        exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left ih.2.le hm.1)
          (mul_lt_of_lt_one_left hR hm.2)
    simp_rw [fun n => (low n).1]
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hm.1 hm.2).mul_const x
  · next hx =>
    have high (n : ℕ) : (gated m u R L)^[n] x = L + u^n*(x-L) ∧
        R ≤ (gated m u R L)^[n] x := by
      induction n with
      | zero => simpa using le_of_not_gt hx
      | succ n ih =>
        rw [Function.iterate_succ_apply', gated, ite_eq_right (not_lt.mpr ih.2)]
        constructor
        · rw [ih.1,pow_succ]; ring
        · nlinarith [mul_nonneg hu.1.le (sub_nonneg.mpr ih.2),
            mul_nonneg (sub_nonneg.mpr hu.2.le) (sub_nonneg.mpr hL.le)]
    simp_rw [fun n => (high n).1]
    simpa using ((tendsto_pow_atTop_nhds_zero_of_lt_one hu.1.le hu.2).mul_const
      (x-L)).const_add L

/-- Change the step for precisely one block. Every arm then uses the
same continuation, so the pulse crosses a fixed basin boundary. -/
theorem pulse_selection {r R b h η m u L : ℝ} (hr : r ∈ Set.Ioo (-1 : ℝ) 0)
    (hb : 0 < b) (hR : 0 < R) (reach : R < -r*b) (hh : 0 < h)
    (ha : 1-η*h ∈ Set.Ioo (0:ℝ) 1) {S : ℕ} (hs : S ≠ 0)
    (hm : m ∈ Set.Ico (0:ℝ) 1) (hu : u ∈ Set.Ioo (0:ℝ) 1) (hL : R < L) :
    let y := mult r (1-η*h) S * (-b)
    Tendsto (fun n : ℕ => (gated m u R L)^[n] y) atTop
      (𝓝 (if η < cut h (gateRatio r R b) S then 0 else L)) := by
  intro y
  have test : y < R ↔ η < cut h (gateRatio r R b) S :=
    lt_iff_lt_of_le_iff_le (gate_cut hr hb hR reach hh ha hs).2
  simpa only [test] using reference_basin hm hu hR hL y

end Paper1Theory.NonStationaryLR

#print axioms Paper1Theory.NonStationaryLR.frozen_block
#print axioms Paper1Theory.NonStationaryLR.signed_test
#print axioms Paper1Theory.NonStationaryLR.benign
#print axioms Paper1Theory.NonStationaryLR.nonnegative
#print axioms Paper1Theory.NonStationaryLR.no_small_step
#print axioms Paper1Theory.NonStationaryLR.neutral
#print axioms Paper1Theory.NonStationaryLR.positive_excess
#print axioms Paper1Theory.NonStationaryLR.even_benign
#print axioms Paper1Theory.NonStationaryLR.odd_benign
#print axioms Paper1Theory.NonStationaryLR.edge_case
#print axioms Paper1Theory.NonStationaryLR.critical_range
#print axioms Paper1Theory.NonStationaryLR.root_range
#print axioms Paper1Theory.NonStationaryLR.anti_odd
#print axioms Paper1Theory.NonStationaryLR.anti_even
#print axioms Paper1Theory.NonStationaryLR.first_boundary
#print axioms Paper1Theory.NonStationaryLR.first_flip
#print axioms Paper1Theory.NonStationaryLR.cut_bounds
#print axioms Paper1Theory.NonStationaryLR.cut_limit
#print axioms Paper1Theory.NonStationaryLR.spectral_limit
#print axioms Paper1Theory.NonStationaryLR.sigmoid_odds
#print axioms Paper1Theory.NonStationaryLR.bern_gradient
#print axioms Paper1Theory.NonStationaryLR.frozen_rkl
#print axioms Paper1Theory.NonStationaryLR.origin_jacobian
#print axioms Paper1Theory.NonStationaryLR.rkl_anti
#print axioms Paper1Theory.NonStationaryLR.binary_example
#print axioms Paper1Theory.NonStationaryLR.example_block
#print axioms Paper1Theory.NonStationaryLR.stationary
#print axioms Paper1Theory.NonStationaryLR.variance_flow
#print axioms Paper1Theory.NonStationaryLR.noise_ratio
#print axioms Paper1Theory.NonStationaryLR.small_step_ratio
#print axioms Paper1Theory.NonStationaryLR.noise_budget
#print axioms Paper1Theory.NonStationaryLR.noise_cut
#print axioms Paper1Theory.NonStationaryLR.safe_block
#print axioms Paper1Theory.NonStationaryLR.forced_exit
#print axioms Paper1Theory.NonStationaryLR.no_escape
#print axioms Paper1Theory.NonStationaryLR.capture
#print axioms Paper1Theory.NonStationaryLR.gate_range
#print axioms Paper1Theory.NonStationaryLR.gate_cut
#print axioms Paper1Theory.NonStationaryLR.anchor_barrier
#print axioms Paper1Theory.NonStationaryLR.target_block
#print axioms Paper1Theory.NonStationaryLR.noise_scale
#print axioms Paper1Theory.NonStationaryLR.response_coordinate
#print axioms Paper1Theory.NonStationaryLR.joint_stability
#print axioms Paper1Theory.NonStationaryLR.joint_variance
#print axioms Paper1Theory.NonStationaryLR.joint_flow
#print axioms Paper1Theory.NonStationaryLR.joint_noise
#print axioms Paper1Theory.NonStationaryLR.joint_exit
#print axioms Paper1Theory.NonStationaryLR.which_first
#print axioms Paper1Theory.NonStationaryLR.coordinate_cut
#print axioms Paper1Theory.NonStationaryLR.gap_test
#print axioms Paper1Theory.NonStationaryLR.tail_radius
#print axioms Paper1Theory.NonStationaryLR.boundary_guard
#print axioms Paper1Theory.NonStationaryLR.split_budget
#print axioms Paper1Theory.NonStationaryLR.reference_basin
#print axioms Paper1Theory.NonStationaryLR.pulse_selection
