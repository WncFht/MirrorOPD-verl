module

public import Paper1Theory.TeacherBasin

/-!
# Constant teacher anchoring and periodic teacher refresh

Local survival for a fixed mixture, the nonlinear Bernoulli model from TeacherBasin,
and deployment risk along an endogenous two-source response.
-/

@[expose] public noncomputable section
namespace Paper1Theory.TeacherAnchor

open Paper1Theory.TeacherBasin Filter Topology Metric Set
open scoped RealInnerProductSpace NNReal

variable {β η : ℝ}

def avg (β p q : ℝ) := (1 - β) * p + β * q

section Fields
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {G T : E → E} {c : E} {A B Γ : E →L[ℝ] E}

def blend (β : ℝ) (G T : E → E) (x : E) := (1 - β) • G x + β • T x

def curvature (β : ℝ) (A B : E →L[ℝ] E) := (1 - β) • A + β • B

theorem teacher_optimum [CompleteSpace E] {ι : Type*} [Fintype ι]
    (w : ι → ℝ) {loss : ι → E → ℝ} {g : ι → E → E}
    (hm : IsLocalMin (fun x => ∑ i, w i * loss i x) c)
    (hg : ∀ i, HasGradientAt (loss i) (g i c) c) :
    field (fun i _ => w i) g c c = 0 :=
  offline_stationary w hm hg

theorem source_weights {ι : Type*} [Fintype ι] (d : ι → E → ℝ) (w : ι → ℝ)
    (g : ι → E → E) (x y : E) :
    field (fun i u => avg β (d i u) (w i)) g x y =
      blend β (field d g x) (field (fun i _ => w i) g c) y := by
  simp only [field, blend, avg, add_smul, mul_smul, Finset.sum_add_distrib, Finset.smul_sum]

theorem bias_norm (ht : T c = 0) (hβ : β ≤ 1) :
    ‖blend β G T c‖ = (1 - β) * ‖G c‖ := by
  simp [blend, ht, norm_smul, Real.norm_of_nonneg (sub_nonneg.mpr hβ)]

theorem feedback_scale {ι : Type*} [Fintype ι] (D : ι → E →L[ℝ] ℝ) (g : ι → E) :
    feedback (fun i => (1 - β) • D i) g = (1 - β) • feedback D g := by
  unfold feedback
  rw [Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ext x
  simp [smul_smul]

theorem source_derivative {d : E → ℝ} {D : E →L[ℝ] ℝ} (w : ℝ)
    (hd : HasFDerivAt d D c) :
    HasFDerivAt (fun x => avg β (d x) w) ((1 - β) • D) c := by
  simpa only [avg, smul_eq_mul, Pi.smul_apply] using
    (hd.const_smul (1 - β)).add_const (β * w)

theorem anchored_jacobian (hg : HasFDerivAt G (A + Γ) c) (ht : HasFDerivAt T B c) :
    HasFDerivAt (blend β G T) (curvature β A B + (1 - β) • Γ) c := by
  unfold curvature blend
  rw [add_right_comm, ← smul_add]
  exact (hg.const_smul (1 - β)).add (ht.const_smul β)

theorem strict_scaling (hβ : β ∈ Ioc (0 : ℝ) 1) (ht : T c = 0)
    (hb : G c ≠ 0) (hg : Γ ≠ 0) :
    ‖blend β G T c‖ < ‖G c‖ ∧ ‖(1 - β) • Γ‖ < ‖Γ‖ := by
  rw [bias_norm ht hβ.2, norm_smul, Real.norm_of_nonneg (sub_nonneg.mpr hβ.2)]
  exact ⟨mul_lt_of_lt_one_left (norm_pos_iff.mpr hb) (sub_lt_self _ hβ.1),
    mul_lt_of_lt_one_left (norm_pos_iff.mpr hg) (sub_lt_self _ hβ.1)⟩

theorem mixed_near {r e d : ℝ} (hβ : β ∈ Icc (0 : ℝ) 1)
    (ho : Near G A c r e) (ht : Near T B c r d) :
    Near (blend β G T) (curvature β A B) c r (avg β e d) := by
  intro x hx y hy
  have eq : blend β G T x - blend β G T y - curvature β A B (x - y) =
      (1 - β) • (G x - G y - A (x - y)) + β • (T x - T y - B (x - y)) := by
    rw [show curvature β A B (x - y) = (1 - β) • A (x-y) + β • B (x-y) from rfl]
    simp only [blend, smul_sub]
    abel
  rw [eq]
  apply (norm_add_le _ _).trans
  rw [norm_smul, norm_smul, Real.norm_of_nonneg hβ.1, Real.norm_of_nonneg (sub_nonneg.mpr hβ.2),
    avg, add_mul, mul_assoc, mul_assoc β]
  exact add_le_add (mul_le_mul_of_nonneg_left (ho x hx y hy) (sub_nonneg.mpr hβ.2))
    (mul_le_mul_of_nonneg_left (ht x hx y hy) hβ.1)

theorem mixed_symmetry (ha : A.IsSymmetric) (hb : B.IsSymmetric) :
    (curvature β A B).IsSymmetric := by
  intro x y
  change ⟪(1 - β) • A x + β • B x, y⟫ = ⟪x, (1 - β) • A y + β • B y⟫
  simp only [inner_add_left, inner_add_right, real_inner_smul_left, real_inner_smul_right,
    show ⟪A x, y⟫ = ⟪x, A y⟫ from ha x y, show ⟪B x, y⟫ = ⟪x, B y⟫ from hb x y]

end Fields

theorem avg_mono {a b c d : ℝ} (hβ : β ∈ Icc (0 : ℝ) 1) (ha : a ≤ c) (hb : b ≤ d) :
    avg β a b ≤ avg β c d :=
  add_le_add (mul_le_mul_of_nonneg_left ha (sub_nonneg.mpr hβ.2))
    (mul_le_mul_of_nonneg_left hb hβ.1)

theorem avg_self (β x : ℝ) : avg β x x = x := by unfold avg; ring

/-- D is unanchored outward excess, P is the strictly positive teacher margin. -/
def critical (D P : ℝ) := max 0 D / (max 0 D + P)

theorem critical_range {D P : ℝ} (hp : 0 < P) : critical D P ∈ Ico (0 : ℝ) 1 := by
  have hd := le_max_left (0 : ℝ) D
  unfold critical
  exact ⟨by positivity, (div_lt_iff₀ (by positivity)).mpr (by linarith)⟩

theorem critical_iff {D P : ℝ} (hp : 0 < P) (hβ : 0 ≤ β) (hb : β ≤ 1) :
    (1 - β) * D < β * P ↔ D < 0 ∨ critical D P < β := by
  rcases lt_or_ge D 0 with h | h
  · rcases hβ.eq_or_lt with rfl | hpos
    · simp [h]
    · exact iff_of_true (lt_of_le_of_lt
        (mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hb) h.le) (mul_pos hpos hp)) (Or.inl h)
  · rw [or_iff_right (not_lt.mpr h), critical, max_eq_right h, div_lt_iff₀ (by positivity)]
    constructor <;> intro <;> linarith

section Local
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {G T : E → E} {c : E} {A B : E →L[ℝ] E} {r e d μ ν M N : ℝ}

theorem mixed_bounds (hβ : β ∈ Icc (0 : ℝ) 1)
    (ha : ∀ v, ⟪v, A v⟫ ∈ Icc (μ * ‖v‖ ^ 2) (M * ‖v‖ ^ 2))
    (hb : ∀ v, ⟪v, B v⟫ ∈ Icc (ν * ‖v‖ ^ 2) (N * ‖v‖ ^ 2)) (v : E) :
    ⟪v, curvature β A B v⟫ ∈ Icc (avg β μ ν * ‖v‖ ^ 2) (avg β M N * ‖v‖ ^ 2) := by
  change ⟪v, (1 - β) • A v + β • B v⟫ ∈ _
  rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]
  have lo := avg_mono hβ (ha v).1 (hb v).1
  have hi := avg_mono hβ (ha v).2 (hb v).2
  constructor
  · convert lo using 1 <;> unfold avg <;> ring
  · convert hi using 1 <;> unfold avg <;> ring

theorem margin_iff {b : ℝ} (hr : 0 < r) (ht : d < ν) (hβ : β ∈ Icc (0 : ℝ) 1) :
    (1 - β) * b < (avg β μ ν - avg β e d) * r ↔
    b - (μ - e) * r < 0 ∨ critical (b - (μ - e) * r) ((ν - d) * r) < β := by
  rw [← critical_iff (mul_pos (sub_pos.mpr ht) hr) hβ.1 hβ.2]
  unfold avg
  constructor <;> intro <;> linarith

/-- Threshold for this local certificate, not a necessary bifurcation threshold. -/
theorem anchor_survival [CompleteSpace E] (hβ : β ∈ Icc (0 : ℝ) 1) (hr : 0 < r)
    (ho : Near G A c r e) (ht : Near T B c r d) (hz : T c = 0)
    (he : 0 ≤ e) (hd : 0 ≤ d) (hp : d < ν)
    (sa : A.IsSymmetric) (sb : B.IsSymmetric) (hm : μ ≤ M) (hn : ν ≤ N)
    (ha : ∀ v, ⟪v, A v⟫ ∈ Icc (μ * ‖v‖ ^ 2) (M * ‖v‖ ^ 2))
    (hb : ∀ v, ⟪v, B v⟫ ∈ Icc (ν * ‖v‖ ^ 2) (N * ‖v‖ ^ 2))
    (hη : 0 < η) (hstep : η * (avg β μ ν + avg β M N) ≤ 2)
    (hc : ‖G c‖ - (μ - e) * r < 0 ∨ critical (‖G c‖ - (μ - e) * r) ((ν - d) * r) < β) :
    let m := avg β μ ν - avg β e d
    ∃ z ∈ ball c r, blend β G T z = 0 ∧ dist z c ≤ (1 - β) * ‖G c‖ / m ∧
      (∀ y ∈ closedBall c r, blend β G T y = 0 → y = z) ∧
      Basin (step η (blend β G T)) (closedBall c r) z (1 - η * m) := by
  have hbias := (margin_iff hr hp hβ).mpr hc
  rw [← bias_norm hz hβ.2] at hbias
  have hpos : avg β e d < avg β μ ν := by
    have h := (norm_nonneg _).trans_lt hbias
    exact sub_pos.mp (pos_of_mul_pos_left h hr.le)
  have hnon : 0 ≤ avg β e d := by simpa only [avg_self] using avg_mono hβ he hd
  have hspec := mixed_bounds hβ ha hb
  have h := residual_survival (mixed_near hβ ho ht) hnon hpos hr (avg_mono hβ hm hn)
    hη hstep (mixed_symmetry sa sb) (fun v => (hspec v).1) (fun v => (hspec v).2) hbias
  rw [bias_norm hz hβ.2] at h
  exact h

/-- Differentiate the coefficient as well when the trigger is a smooth state feedback. -/
theorem moving_weight {w : E → ℝ} {D : E →L[ℝ] ℝ}
    (hw : HasFDerivAt w D c) (hg : HasFDerivAt G A c) (ht : HasFDerivAt T B c) :
    HasFDerivAt (fun x => blend (w x) G T x)
      (curvature (w c) A B + D.smulRight (T c - G c)) c := by
  have h := ((hw.const_sub 1).fun_smul hg).add (hw.fun_smul ht)
  convert h using 1
  · rfl
  · ext v
    simp [curvature, smul_sub]
    abel

end Local

theorem token_mean {n m : ℝ} (hn : 0 < n) (hm : 0 < m) (x y : ℝ) :
    avg (m / (n + m)) x y = (n * x + m * y) / (n + m) ∧
    (m / (n + m) = 1 / 2 ↔ m = n) := by
  have h : 0 < n + m := by positivity
  constructor
  · unfold avg; field_simp; ring
  · rw [div_eq_div_iff h.ne' (by norm_num : (2 : ℝ) ≠ 0)]
    constructor <;> intro <;> linarith

section Bernoulli

/-- Interval between the current-only and the teacher-only equilibrium. -/
def segment := Icc low projection

def center (β : ℝ) := (4 + 45 * β) / (16 * (1 + 3 * β))
def gain (β : ℝ) := (1 + 3 * β) / 4
def model (β : ℝ) := blend β (fun x => drift x x) (drift (15 / 16))
def update (β : ℝ) := step (1 / 32) (model β)

theorem model_formula (hβ : 0 ≤ β) (x : ℝ) :
    model β x = gain β * grad (center β) x := by
  have h : 0 < 1 + 3 * β := by positivity
  simp only [model, blend, drift, grad, gain, target, center, smul_eq_mul, ← mul_div_assoc,
    ← add_div]
  congr 1
  field_simp
  ring

theorem gap_id (hβ : 0 ≤ β) :
    projection - center β = (33 / 64) * (1 - β) / (1 + 3 * β) := by
  have h : 0 < 1 + 3 * β := by positivity
  unfold projection center
  field_simp
  ring

theorem center_range (hβ : β ∈ Icc (0 : ℝ) 1) : center β ∈ segment := by
  have h : 0 < 1 + 3 * β := by linarith [hβ.1]
  unfold segment center low projection
  have hp : 0 < 16 * (1 + 3 * β) := by positivity
  exact ⟨(le_div_iff₀ hp).mpr (by linarith [hβ.1]), (div_le_iff₀ hp).mpr (by linarith [hβ.2])⟩

theorem center_increases : StrictMonoOn center (Icc (0 : ℝ) 1) := by
  intro x hx y hy hxy
  unfold center
  rw [div_lt_div_iff₀ (by linarith [hx.1]) (by linarith [hy.1])]
  linarith

theorem endpoints : center 0 = low ∧ center 1 = projection ∧ center (1 / 2) = 53 / 80 := by
  norm_num [center, low, projection]

theorem exact_tolerance (hβ : β ∈ Icc (0 : ℝ) 1) {r : ℝ} (hr : 0 < r) :
    dist (center β) projection < r ↔ (33 - 64 * r) / (33 + 192 * r) < β := by
  rw [dist_comm, Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr (center_range hβ).2),
    gap_id hβ.1, div_lt_iff₀ (by linarith [hβ.1]), div_lt_iff₀ (by positivity)]
  constructor <;> intro <;> linarith

theorem only_equilibrium (hβ : 0 ≤ β) {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) :
    model β x = 0 ↔ x = center β := by
  have h : 0 < gain β := by unfold gain; positivity
  have hd := mul_pos hx.1 (sub_pos.mpr hx.2)
  rw [model_formula hβ, grad, mul_eq_zero, or_iff_right h.ne',
    div_eq_zero_iff, or_iff_left hd.ne', sub_eq_zero]

theorem fixed_deployment_cost (hβ : β ∈ Ioc (0 : ℝ) 1) :
    risk low low < risk low (center β) := by
  have hi : β ∈ Icc (0 : ℝ) 1 := ⟨hβ.1.le, hβ.2⟩
  have h := center_range hi
  have hl : low < center β := endpoints.1 ▸ center_increases (by norm_num) hi hβ.1
  have he : target low = low := by norm_num [target, low]
  have hx : center β ∈ Ioo (0 : ℝ) 1 := ⟨(by norm_num [low] : (0 : ℝ) < low).trans hl,
    h.2.trans_lt (by norm_num [projection])⟩
  have hm := risk_minimal (w := low) (by norm_num [target, low]) hx (by rw [he]; exact hl.ne')
  rwa [he] at hm

theorem segment_inside {x : ℝ} (h : x ∈ segment) : x ∈ Ioo (0 : ℝ) 1 :=
  ⟨lt_of_lt_of_le (by norm_num [low]) h.1, h.2.trans_lt (by norm_num [projection])⟩

def secant (z x y : ℝ) := z / (x * y) + (1 - z) / ((1 - x) * (1 - y))

theorem secant_formula {x y : ℝ} (hx : x ∈ segment) (hy : y ∈ segment) (z : ℝ) :
    grad z x - grad z y = secant z x y * (x - y) := by
  obtain ⟨hx0, hx1⟩ := segment_inside hx
  obtain ⟨hy0, hy1⟩ := segment_inside hy
  have hx' := sub_pos.mpr hx1
  have hy' := sub_pos.mpr hy1
  unfold grad secant
  field_simp
  ring

theorem secant_bounds {x y z : ℝ} (hx : x ∈ segment) (hy : y ∈ segment)
    (hz : z ∈ segment) : secant z x y ∈ Icc (1 : ℝ) 25 := by
  have interval {u : ℝ} (hu : u ∈ segment) :
      u ∈ Icc (1 / 5 : ℝ) 1 ∧ 1 - u ∈ Icc (1 / 5 : ℝ) 1 := by
    unfold segment low projection at hu
    constructor <;> constructor <;> linarith [hu.1, hu.2]
  have term {u v t : ℝ} (hu : u ∈ Icc (1 / 5 : ℝ) 1)
      (hv : v ∈ Icc (1 / 5 : ℝ) 1) (ht : 0 ≤ t) :
      t ≤ t / (u * v) ∧ t / (u * v) ≤ 25 * t := by
    have h0 : 0 < u := by linarith [hu.1]
    have h1 : 0 < v := by linarith [hv.1]
    have hp := mul_pos h0 h1
    have hi := mul_le_mul hu.2 hv.2 h1.le zero_le_one
    have lo := mul_le_mul hu.1 hv.1 (by norm_num) h0.le
    rw [le_div_iff₀ hp, div_le_iff₀ hp]
    constructor <;> linarith [mul_le_mul_of_nonneg_left hi ht, mul_le_mul_of_nonneg_left lo ht]
  have h := term (interval hx).1 (interval hy).1 (segment_inside hz).1.le
  have g := term (interval hx).2 (interval hy).2 (sub_pos.mpr (segment_inside hz).2).le
  unfold secant
  constructor <;> linarith [h.1, h.2, g.1, g.2]

theorem secant_update (hβ : β ∈ Icc (0 : ℝ) 1) {x y : ℝ}
    (hx : x ∈ segment) (hy : y ∈ segment) :
    ∃ k ∈ Ioc (0 : ℝ) (127 / 128), update β x - update β y = k * (x - y) := by
  have h := secant_bounds hx hy (center_range hβ)
  have hg : gain β ∈ Icc (1 / 4 : ℝ) 1 := by
    unfold gain
    constructor <;> linarith [hβ.1, hβ.2]
  refine ⟨1 - gain β * secant (center β) x y / 32, ⟨?_, ?_⟩, ?_⟩
  · nlinarith [h.1, h.2, hg.1, hg.2]
  · nlinarith [h.1, hg.1]
  · simp only [update, step, model_formula hβ.1, smul_eq_mul]
    linarith [congrArg (gain β * ·) (secant_formula hx hy (center β))]

theorem update_fix (hβ : β ∈ Icc (0 : ℝ) 1) : update β (center β) = center β := by
  simp [update, step, model_formula hβ.1, grad]

theorem update_maps (hβ : β ∈ Icc (0 : ℝ) 1) : MapsTo (update β) segment segment := by
  intro x hx
  have hz := center_range hβ
  obtain ⟨k, hk, he⟩ := secant_update hβ hx hz
  rw [update_fix hβ] at he
  have h1 : 0 ≤ 1 - k := by linarith [hk.2]
  rw [show update β x = k • x + (1 - k) • center β by simp only [smul_eq_mul]; linarith]
  exact convex_Icc low projection hx hz hk.1.le h1 (by ring)

theorem update_secant_iter (hβ : β ∈ Icc (0 : ℝ) 1) {x y : ℝ}
    (hx : x ∈ segment) (hy : y ∈ segment) (n : ℕ) :
    ∃ k ∈ Ioc (0 : ℝ) ((127 / 128) ^ n),
      (update β)^[n] x - (update β)^[n] y = k * (x - y) := by
  induction n with
  | zero => exact ⟨1, by norm_num, by simp⟩
  | succ n ih =>
    obtain ⟨k, hk, he⟩ := ih
    obtain ⟨q, hq, hu⟩ := secant_update hβ ((update_maps hβ).iterate n hx)
      ((update_maps hβ).iterate n hy)
    refine ⟨q * k, ⟨mul_pos hq.1 hk.1, ?_⟩, ?_⟩
    · rw [pow_succ']
      exact mul_le_mul hq.2 hk.2 hk.1.le (by norm_num)
    · rw [Function.iterate_succ_apply', Function.iterate_succ_apply', hu, he, mul_assoc]

theorem update_dist (hβ : β ∈ Icc (0 : ℝ) 1) {x y : ℝ} (hx : x ∈ segment)
    (hy : y ∈ segment) (n : ℕ) :
    dist ((update β)^[n] x) ((update β)^[n] y) ≤ (127 / 128) ^ n * dist x y := by
  obtain ⟨k, hk, he⟩ := update_secant_iter hβ hx hy n
  rw [Real.dist_eq, Real.dist_eq, he, abs_mul, abs_of_pos hk.1]
  exact mul_le_mul_of_nonneg_right hk.2 (abs_nonneg _)

theorem model_attracts (hβ : β ∈ Icc (0 : ℝ) 1) :
    Basin (update β) segment (center β) (127 / 128) := by
  refine geometric (update_fix hβ) (by norm_num) (by norm_num) fun x hx => ⟨update_maps hβ hx, ?_⟩
  simpa only [Function.iterate_one, pow_one, update_fix hβ] using
    update_dist hβ hx (center_range hβ) 1

/-- S refreshed current steps followed by K pure teacher steps. -/
def period (S K : ℕ) := (update 1)^[K] ∘ (update 0)^[S]

variable {S K : ℕ}

theorem period_maps (S K : ℕ) : MapsTo (period S K) segment segment :=
  ((update_maps (β := 1) (by norm_num)).iterate K).comp
    ((update_maps (β := 0) (by norm_num)).iterate S)

theorem period_dist (S K : ℕ) {x y : ℝ} (hx : x ∈ segment) (hy : y ∈ segment) :
    dist (period S K x) (period S K y) ≤ (127 / 128) ^ (S + K) * dist x y := by
  have hs := (update_maps (β := 0) (by norm_num)).iterate S
  rw [add_comm S, pow_add, mul_assoc]
  exact (update_dist (β := 1) (by norm_num) (hs hx) (hs hy) K).trans
    (mul_le_mul_of_nonneg_left (update_dist (β := 0) (by norm_num) hx hy S) (by positivity))

theorem periodic_attractor (hS : 0 < S) (hK : 0 < K) :
    ∃ p ∈ segment, Basin (period S K) segment p ((127 / 128) ^ (S + K)) ∧
      ∀ y ∈ segment, period S K y = y → y = p := by
  let q := (127 / 128 : ℝ) ^ (S + K)
  have hq : 0 ≤ q := by unfold q; positivity
  have hlt : q < 1 := pow_lt_one₀ (by norm_num) (by norm_num) (by omega)
  have hp := period_maps S K
  have hcon : ContractingWith (⟨q, hq⟩ : ℝ≥0) (hp.restrict _ _ _) :=
    ⟨hlt, LipschitzWith.of_dist_le_mul fun x y => period_dist S K x.property y.property⟩
  have h0 : low ∈ segment := by norm_num [low, projection, segment]
  obtain ⟨p, hpm, hfix, _⟩ := ContractingWith.exists_fixedPoint'
    isClosed_Icc.isComplete hp hcon h0 (edist_ne_top _ _)
  change period S K p = p at hfix
  have distp (x) (hx : x ∈ segment) : dist (period S K x) p ≤ q * dist x p := by
    have h := period_dist S K hx hpm
    rwa [hfix] at h
  refine ⟨p, hpm, geometric hfix hq hlt (fun x hx => ⟨hp hx, distp x hx⟩), ?_⟩
  intro y hy he
  have h := distp y hy
  rw [he] at h
  exact dist_le_zero.mp (by nlinarith)

theorem current_segment {x : ℝ} (hx : x ∈ segment) (hS : 0 < S) :
    low ≤ (update 0)^[S] x ∧ (update 0)^[S] x ≤ x ∧
      (low < x → low < (update 0)^[S] x ∧ (update 0)^[S] x < x) := by
  have h0 : (0 : ℝ) ∈ Icc (0 : ℝ) 1 := by norm_num
  obtain ⟨k, hk, he⟩ := update_secant_iter h0 hx (center_range h0) S
  have hlt := hk.2.trans_lt (pow_lt_one₀ (by norm_num) (by norm_num) hS.ne')
  rw [show (update 0)^[S] (center 0) = center 0 from
    Function.IsFixedPt.iterate (update_fix h0) S, endpoints.1] at he
  have h := hx.1
  refine ⟨by nlinarith [hk.1], by nlinarith, fun hu => ⟨?_, ?_⟩⟩ <;> nlinarith [hk.1]

theorem teacher_segment {x : ℝ} (hx : x ∈ segment) (hK : 0 < K) :
    x ≤ (update 1)^[K] x ∧ (update 1)^[K] x ≤ projection ∧
      (x < projection → x < (update 1)^[K] x ∧ (update 1)^[K] x < projection) := by
  have h1 : (1 : ℝ) ∈ Icc (0 : ℝ) 1 := by norm_num
  obtain ⟨k, hk, he⟩ := update_secant_iter h1 hx (center_range h1) K
  have hlt := hk.2.trans_lt (pow_lt_one₀ (by norm_num) (by norm_num) hK.ne')
  rw [show (update 1)^[K] (center 1) = center 1 from
    Function.IsFixedPt.iterate (update_fix h1) K, endpoints.2.1] at he
  have h := hx.2
  refine ⟨by nlinarith [hk.1], by nlinarith [hk.1], fun hu => ⟨?_, ?_⟩⟩ <;> nlinarith [hk.1]

theorem sawtooth (hS : 0 < S) (hK : 0 < K) {p : ℝ}
    (hp : p ∈ segment) (hfix : period S K p = p) :
    low < (update 0)^[S] p ∧ (update 0)^[S] p < p ∧ p < projection := by
  have hv := (update_maps (β := 0) (by norm_num)).iterate S hp
  have hc := current_segment hp hS
  have ht := teacher_segment hv hK
  change (update 1)^[K] ((update 0)^[S] p) = p at hfix
  rw [hfix] at ht
  have hl : low < projection := by norm_num [low, projection]
  have hx : (update 0)^[S] p < projection := by
    rcases hp.1.eq_or_lt with he | he
    · linarith [hc.2.1]
    · exact (hc.2.2 he).2.trans_le hp.2
  obtain ⟨hu, hw⟩ := ht.2.2 hx
  exact ⟨(hc.2.2 (hc.1.trans_lt hu)).1, hu, hw⟩

theorem release {x : ℝ} (hx : x ∈ segment) (hl : low < x) :
    update 0 x < x ∧ Tendsto (fun n : ℕ => (update 0)^[n] x) atTop (𝓝 low) := by
  have h := ((model_attracts (β := 0) (by norm_num)).2.2.2 x hx).2
  rw [endpoints.1] at h
  exact ⟨((current_segment hx (S := 1) (by decide)).2.2 hl).2, h⟩

/-- At each fixed phase all initial states converge to the same periodic trajectory. -/
theorem phase_convergence {x p : ℝ} (hx : x ∈ segment) (hp : p ∈ segment)
    (h : Basin (period S K) segment p ((127 / 128) ^ (S + K))) (i j : ℕ) :
    Tendsto (fun n : ℕ => period i j ((period S K)^[n] x)) atTop (𝓝 (period i j p)) := by
  have he := tendsto_iff_dist_tendsto_zero.mp (h.2.2.2 x hx).2
  apply tendsto_iff_dist_tendsto_zero.mpr
  exact squeeze_zero (fun _ => dist_nonneg)
    (fun n => period_dist i j ((period_maps S K).iterate n hx) hp)
    (by simpa using he.const_mul ((127 / 128 : ℝ) ^ (i + j)))

theorem equal_duty_not_equal (x : ℝ) (hx : x = center (1 / 2)) :
    period 1 1 x ≠ x := by
  rw [hx, endpoints.2.2]
  norm_num [period, update, step, model, blend, drift, grad, target]

end Bernoulli

section Response

/-- Fraction of the displacement to the teacher equilibrium in a rank-one response model. -/
def fraction (ρ β : ℝ) := β / (1 - (1 - β) * ρ)
def dose (ρ t : ℝ) := (1 - ρ) * t / (1 - ρ * t)

variable {ρ t u : ℝ}

theorem fraction_den (hρ : ρ < 1) (hβ : β ∈ Icc (0 : ℝ) 1) : 0 < 1 - (1 - β) * ρ := by
  have h := mul_le_mul_of_nonneg_left hρ.le (sub_nonneg.mpr hβ.2)
  rcases hβ.1.eq_or_lt with rfl | hpos
  · linarith
  · linarith

theorem dose_den (hρ : ρ < 1) (ht : t ∈ Icc (0 : ℝ) 1) : 0 < 1 - ρ * t := by
  rcases ht.1.eq_or_lt with rfl | hp
  · simp
  · linarith [mul_lt_mul_of_pos_right hρ hp, ht.2]

theorem fraction_range (hρ : ρ < 1) (hβ : β ∈ Icc (0 : ℝ) 1) :
    fraction ρ β ∈ Icc (0 : ℝ) 1 := by
  have h := fraction_den hρ hβ
  exact ⟨div_nonneg hβ.1 h.le, (div_le_iff₀ h).mpr
    (by nlinarith [mul_nonneg (sub_nonneg.mpr hβ.2) (sub_nonneg.mpr hρ.le)])⟩

theorem dose_range (hρ : ρ < 1) (ht : t ∈ Icc (0 : ℝ) 1) :
    dose ρ t ∈ Icc (0 : ℝ) 1 := by
  have h := dose_den hρ ht
  exact ⟨div_nonneg (mul_nonneg (sub_nonneg.mpr hρ.le) ht.1) h.le,
    (div_le_iff₀ h).mpr (by linarith [ht.2])⟩

theorem dose_fraction (hρ : ρ < 1) (hβ : β ∈ Icc (0 : ℝ) 1) :
    dose ρ (fraction ρ β) = β := by
  have h := dose_den hρ (fraction_range hρ hβ)
  rw [dose, div_eq_iff h.ne']
  have hp := fraction_den hρ hβ
  unfold fraction
  linarith [div_mul_cancel₀ β hp.ne']

theorem fraction_dose (hρ : ρ < 1) (ht : t ∈ Icc (0 : ℝ) 1) :
    fraction ρ (dose ρ t) = t := by
  have h := fraction_den hρ (dose_range hρ ht)
  rw [fraction, div_eq_iff h.ne']
  have hp := dose_den hρ ht
  unfold dose
  field_simp
  ring

theorem dose_increasing (hρ : ρ < 1) : StrictMonoOn (dose ρ) (Icc (0 : ℝ) 1) := by
  intro x hx y hy hxy
  unfold dose
  rw [div_lt_div_iff₀ (dose_den hρ hx) (dose_den hρ hy)]
  linarith [mul_pos (sub_pos.mpr hρ) (sub_pos.mpr hxy)]

theorem fraction_increasing (hρ : ρ < 1) : StrictMonoOn (fraction ρ) (Icc (0 : ℝ) 1) := by
  intro x hx y hy hxy
  unfold fraction
  rw [div_lt_div_iff₀ (fraction_den hρ hx) (fraction_den hρ hy)]
  linarith [mul_pos (sub_pos.mpr hρ) (sub_pos.mpr hxy)]

theorem fraction_interior (hρ : ρ < 1) (hβ : β ∈ Ioo (0 : ℝ) 1) :
    fraction ρ β ∈ Ioo (0 : ℝ) 1 := by
  have h := fraction_den hρ (Ioo_subset_Icc_self hβ)
  exact ⟨div_pos hβ.1 h, (div_lt_iff₀ h).mpr
    (by linarith [mul_pos (sub_pos.mpr hβ.2) (sub_pos.mpr hρ)])⟩

theorem bernoulli_fraction (hβ : 0 ≤ β) :
    center β = low + fraction (3 / 4) β * (projection - low) := by
  have h : 0 < 1 + 3 * β := by positivity
  have h' : 1 - (1 - β) * (3 / 4) = (1 + 3 * β) / 4 := by ring
  unfold center fraction projection low
  rw [h']
  field_simp
  ring

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- F(w,y) = A(y-u) - (w-w₀)C with W(x)-w₀ = L(x-u).
The only requirement on the linear solver is injectivity and a solution A d = C. -/
def affineField (A : E →L[ℝ] E) (u C : E) (w : ℝ) (y : E) :=
  A (y - u) - w • C

theorem equilibrium_iff {A : E →L[ℝ] E} (hA : Function.Injective A)
    {d C : E} (hd : A d = C) (L : E →L[ℝ] ℝ) (u x : E) (Δ : ℝ)
    (hρ : L d < 1) (hβ : β ∈ Icc (0 : ℝ) 1) :
    blend β (fun y => affineField A u C (L (y-u)) y) (affineField A u C Δ) x = 0 ↔
    x = u + fraction (L d) β • (Δ • d) := by
  let a := 1 - (1 - β) * L d
  have ha : 0 < a := fraction_den hρ hβ
  have eq : blend β (fun y => affineField A u C (L (y-u)) y) (affineField A u C Δ) x =
      A (x-u) - avg β (L (x-u)) Δ • C := by
    unfold blend affineField avg
    module
  rw [eq, sub_eq_zero, ← hd, ← map_smul, hA.eq_iff]
  constructor
  · intro he
    have hl := congrArg L he
    rw [map_smul, smul_eq_mul] at hl
    have hs : avg β (L (x-u)) Δ = fraction (L d) β * Δ := by
      rw [fraction, div_mul_eq_mul_div, eq_div_iff ha.ne']
      unfold avg at *
      linarith [congrArg ((1 - β) * ·) hl]
    rw [← mul_smul, ← hs, ← he]
    abel
  · intro he
    rw [he, add_sub_cancel_left, map_smul, map_smul, smul_eq_mul, smul_eq_mul, ← mul_smul]
    congr 1
    unfold avg fraction
    have h := fraction_den hρ hβ
    field_simp
    ring

theorem line_distance (u v : E) (ht : t ≤ 1) :
    dist (u + t • v) (u + v) = (1 - t) * ‖v‖ := by
  rw [dist_comm, dist_eq_norm, add_sub_add_left_eq_sub,
    show v - t • v = (1 - t) • v by rw [sub_smul, one_smul],
    norm_smul, Real.norm_of_nonneg (sub_nonneg.mpr ht)]

theorem line_risk (h u v : E) (t : ℝ) :
    ‖h - (u + t • v)‖ ^ 2 - ‖h - u‖ ^ 2 =
      ‖v‖ ^ 2 * t ^ 2 - 2 * ⟪h - u, v⟫ * t := by
  rw [← sub_sub, norm_sub_sq_real (h - u), real_inner_smul_right,
    norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  ring

end Response

section Risk
variable {a k τ ρ r D t : ℝ}

def cost (a k t : ℝ) := k * t ^ 2 - 2 * a * t
def cap (a k τ : ℝ) := (a + Real.sqrt (a ^ 2 + k * τ)) / k

theorem harmful_iff (ht : 0 < t) : 0 < cost a k t ↔ 2 * a < k * t := by
  rw [cost, show k * t ^ 2 - 2 * a * t = (k * t - 2 * a) * t by ring,
    mul_pos_iff_of_pos_right ht, sub_pos]

theorem half_harmful (hρ : ρ < 1) :
    0 < cost a k (fraction ρ (1 / 2)) ↔ 2 * a * (2 - ρ) < k := by
  rw [harmful_iff (fraction_interior hρ (by norm_num : (1 / 2 : ℝ) ∈ Ioo 0 1)).1]
  unfold fraction
  rw [← mul_div_assoc, lt_div_iff₀ (by linarith)]
  constructor <;> intro <;> linarith

theorem price_iff (hk : 0 < k) (hτ : 0 ≤ τ) (ht : 0 < t) :
    cost a k t < τ ↔ t < cap a k τ := by
  let s := Real.sqrt (a ^ 2 + k * τ)
  have hs : s ^ 2 = a ^ 2 + k * τ := Real.sq_sqrt (by positivity)
  have hab : |a| ≤ s := by
    have hn : 0 ≤ s := Real.sqrt_nonneg _
    nlinarith [sq_abs a, mul_nonneg hk.le hτ]
  have hp : 0 < k * t - a + s := by linarith [le_trans (le_abs_self a) hab, mul_pos hk ht]
  have he : (k * t - a - s) * (k * t - a + s) = k * (cost a k t - τ) := by
    unfold cost
    linarith
  rw [cap, lt_div_iff₀ hk]
  change _ ↔ t * k < a + s
  rw [← sub_neg, ← mul_lt_mul_iff_right₀ hk, mul_zero, ← he,
    show (0 : ℝ) = 0 * (k * t - a + s) by ring, mul_lt_mul_iff_left₀ hp]
  constructor <;> intro <;> linarith

def lower (D r : ℝ) := max 0 (1 - r / D)
def upper (a k τ : ℝ) := min 1 (cap a k τ)
def safe (ρ D r a k τ β : ℝ) : Prop :=
  β ∈ Ioo (0 : ℝ) 1 ∧ (1 - fraction ρ β) * D < r ∧ cost a k (fraction ρ β) < τ

theorem lower_range (hD : 0 < D) (hr : 0 < r) : lower D r ∈ Ico (0 : ℝ) 1 :=
  ⟨le_max_left _ _, max_lt zero_lt_one (sub_lt_self _ (div_pos hr hD))⟩

theorem upper_range (a : ℝ) (hk : 0 < k) (hτ : 0 ≤ τ) : upper a k τ ∈ Icc (0 : ℝ) 1 := by
  have h : |a| ≤ Real.sqrt (a ^ 2 + k * τ) := by
    nlinarith [Real.sq_sqrt (show 0 ≤ a ^ 2 + k * τ by positivity),
      Real.sqrt_nonneg (a ^ 2 + k * τ), sq_abs a, mul_nonneg hk.le hτ]
  exact ⟨le_min zero_le_one (div_nonneg (by linarith [neg_le_abs a]) hk.le), min_le_left _ _⟩

theorem safe_fraction (hρ : ρ < 1) (hD : 0 < D) (hk : 0 < k) (hτ : 0 ≤ τ)
    (hβ : β ∈ Ioo (0 : ℝ) 1) :
    safe ρ D r a k τ β ↔ fraction ρ β ∈ Ioo (lower D r) (upper a k τ) := by
  have hi := fraction_interior hρ hβ
  rw [safe, and_iff_right hβ, price_iff hk hτ hi.1, mem_Ioo, lower, upper,
    max_lt_iff, lt_min_iff, and_iff_right hi.1, and_iff_right hi.2]
  rw [← lt_div_iff₀ hD]
  constructor <;> rintro ⟨hl, hu⟩ <;> exact ⟨by linarith, hu⟩

theorem safe_iff (hρ : ρ < 1) (hD : 0 < D) (hr : 0 < r) (hk : 0 < k) (hτ : 0 ≤ τ) :
    safe ρ D r a k τ β ↔ β ∈ Ioo (dose ρ (lower D r)) (dose ρ (upper a k τ)) := by
  have hlo := Ico_subset_Icc_self (lower_range hD hr)
  have hhi := upper_range a hk hτ
  have aux (hb : β ∈ Ioo (0 : ℝ) 1) :
      safe ρ D r a k τ β ↔ β ∈ Ioo (dose ρ (lower D r)) (dose ρ (upper a k τ)) := by
    have ht := fraction_range hρ (Ioo_subset_Icc_self hb)
    rw [safe_fraction hρ hD hk hτ hb, mem_Ioo,
      ← (dose_increasing hρ).lt_iff_lt hlo ht, ← (dose_increasing hρ).lt_iff_lt ht hhi,
      dose_fraction hρ (Ioo_subset_Icc_self hb), mem_Ioo]
  exact ⟨fun hs => (aux hs.1).mp hs, fun h => (aux
    ⟨(dose_range hρ hlo).1.trans_lt h.1, h.2.trans_le (dose_range hρ hhi).2⟩).mpr h⟩

theorem window_nonempty (hρ : ρ < 1) (hD : 0 < D) (hr : 0 < r) (hk : 0 < k) (hτ : 0 ≤ τ) :
    (∃ β, safe ρ D r a k τ β) ↔ lower D r < upper a k τ := by
  simp_rw [safe_iff hρ hD hr hk hτ]
  exact Set.nonempty_Ioo.trans ((dose_increasing hρ).lt_iff_lt
    (Ico_subset_Icc_self (lower_range hD hr)) (upper_range a hk hτ))

theorem empty_at_optimum (hρ : ρ < 1) (hk : 0 < k) (ha : a ≤ 0) :
    ¬ ∃ β, safe ρ D r a k 0 β := by
  rintro ⟨β, hβ, _, h⟩
  have ht := (fraction_interior hρ hβ).1
  exact h.not_ge ((harmful_iff ht).mpr (by linarith [mul_pos hk ht])).le

/-- A closed interval inside a strict safety window avoids boundary nonattainment. -/
def objective (a k pen t : ℝ) := cost a k t + pen * (1 - t) ^ 2
def minimizer (a k pen l u : ℝ) := max l (min u ((a + pen) / (k + pen)))

variable {l u pen : ℝ}

theorem minimizer_mem (a k pen : ℝ) (h : l ≤ u) :
    minimizer a k pen l u ∈ Icc l u :=
  ⟨le_max_left _ _, max_le h (min_le_left _ _)⟩

theorem minimizer_strict (hk : 0 < k) (hpen : 0 ≤ pen) (ht : t ∈ Icc l u)
    (hne : t ≠ minimizer a k pen l u) :
    objective a k pen (minimizer a k pen l u) < objective a k pen t := by
  let m := minimizer a k pen l u
  let p := (a + pen) / (k + pen)
  have hpos : 0 < k + pen := by positivity
  have hsign : 0 ≤ (t - m) * ((k + pen) * m - (a + pen)) := by
    rcases le_total p l with h | h
    · have hm : m = l := max_eq_left ((min_le_right u p).trans h)
      rw [hm]
      apply mul_nonneg (sub_nonneg.mpr ht.1)
      rw [sub_nonneg, mul_comm]
      exact (div_le_iff₀ hpos).mp h
    rcases le_total u p with hu | hu
    · have hm : m = u := by
        unfold m minimizer
        rw [min_eq_left hu, max_eq_right (ht.1.trans ht.2)]
      rw [hm]
      apply mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr ht.2)
      rw [sub_nonpos, mul_comm]
      exact (le_div_iff₀ hpos).mp hu
    · have hm : m = p := by
        unfold m minimizer
        rw [min_eq_right hu, max_eq_right h]
      rw [hm, show (k + pen) * p = a + pen from mul_div_cancel₀ _ hpos.ne', sub_self, mul_zero]
  change objective a k pen m < _
  unfold objective cost
  linarith [mul_pos hpos (sq_pos_of_ne_zero (sub_ne_zero.mpr (show t ≠ m from hne)))]

theorem optimal_anchor (hρ : ρ < 1) (hk : 0 < k) (hpen : 0 ≤ pen)
    (hb : Icc l u ⊆ Icc (0 : ℝ) 1) (hlu : l ≤ u) (a : ℝ) :
    let βₛ := dose ρ (minimizer a k pen l u)
    βₛ ∈ Icc (0 : ℝ) 1 ∧ fraction ρ βₛ ∈ Icc l u ∧
      ∀ y ∈ Icc (0 : ℝ) 1, fraction ρ y ∈ Icc l u → y ≠ βₛ →
        objective a k pen (fraction ρ βₛ) < objective a k pen (fraction ρ y) := by
  have hm := minimizer_mem a k pen hlu
  have h := fraction_dose hρ (hb hm)
  dsimp only
  rw [h]
  refine ⟨dose_range hρ (hb hm), hm, fun y hy ht hne => minimizer_strict hk hpen ht ?_⟩
  intro he
  apply hne
  rw [← he, dose_fraction hρ hy]

theorem example_window :
    (∀ β : ℝ, safe (3 / 4) (33 / 64) (33 / 128) (1 / 3) 1 0 β ↔
      β ∈ Ioo (1 / 5 : ℝ) (1 / 3)) ∧
    (¬ ∃ β, safe (3 / 4) (33 / 64) (11 / 64) (1 / 3) 1 0 β) ∧
    dose (3 / 4) (minimizer (1 / 3) 1 (1 / 2) 0 1) = 5 / 21 := by
  have hc : upper (1 / 3) 1 0 = 2 / 3 := by
    unfold upper cap
    rw [mul_zero, add_zero, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 1 / 3)]
    norm_num
  refine ⟨fun β => ?_, ?_, by norm_num [dose, minimizer]⟩
  · rw [safe_iff (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num), hc]
    norm_num [dose, lower]
  · rw [window_nonempty (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num), hc]
    norm_num [lower]

end Risk

section RiskGeometry

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Old and new visible projections p,q in nested evaluation spaces. -/
theorem nested_price (h x y p q : E) (hu : ⟪h - p, p - x⟫ = 0)
    (hw : ⟪h - q, q - y⟫ = 0) (hn : ⟪h - q, q - p⟫ = 0) :
    ‖h - x‖ ^ 2 - ‖h - y‖ ^ 2 = ‖q - p‖ ^ 2 + ‖p - x‖ ^ 2 - ‖q - y‖ ^ 2 ∧
    (‖h - x‖ ^ 2 < ‖h - y‖ ^ 2 ↔ ‖q - p‖ ^ 2 + ‖p - x‖ ^ 2 < ‖q - y‖ ^ 2) := by
  have aux (u v : E) (he : ⟪h - u, u - v⟫ = 0) :
      ‖h - v‖ ^ 2 = ‖h - u‖ ^ 2 + ‖u - v‖ ^ 2 := by
    rw [show h - v = (h - u) + (u - v) by abel, norm_add_sq_real, he]
    ring
  rw [aux p x hu, aux q y hw, aux q p hn]
  exact ⟨by ring, by constructor <;> intro <;> linarith⟩

end RiskGeometry

section Reuse
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {F : E → E → E} {T : E → E} {c z : E} {A B : E →L[ℝ] E}
variable {μ ν M N r e a d : ℝ}

/-- The extra frozen-step test at an equilibrium supplied by anchor_survival. -/
theorem anchor_reuse (hβ : β ∈ Icc (0 : ℝ) 1)
    (ho : Near (fun x => F x x) A c r e) (ht : Near T B c r d)
    (hf : ∀ x ∈ closedBall c r, Near (F x) A c r a)
    (hz : z ∈ ball c r) (h0 : blend β (fun x => F x x) T z = 0)
    (he : 0 ≤ e) (ha' : 0 ≤ a) (hd : 0 ≤ d)
    (sa : A.IsSymmetric) (sb : B.IsSymmetric) (hm : μ ≤ M) (hn : ν ≤ N)
    (ha : ∀ v, ⟪v, A v⟫ ∈ Icc (μ * ‖v‖ ^ 2) (M * ‖v‖ ^ 2))
    (hb : ∀ v, ⟪v, B v⟫ ∈ Icc (ν * ‖v‖ ^ 2) (N * ‖v‖ ^ 2))
    (hη : 0 < η) (hstep : η * (avg β μ ν + avg β M N) ≤ 2)
    (hsmall : avg β e d + 2 * avg β a d < avg β μ ν) {n : ℕ} (hn' : 0 < n) :
    0 < r - dist z c ∧ Basin (block η (fun x => blend β (F x) T) n)
      (closedBall z (r - dist z c)) z
      (1 - η * (avg β μ ν - (avg β e d + 2 * avg β a d))) := by
  have hspec := mixed_bounds hβ ha hb
  exact residual_blocks (F := fun x => blend β (F x) T) (mixed_near hβ ho ht)
    (fun x hx => mixed_near hβ (hf x hx) ht) hz h0
    (by simpa only [avg_self] using avg_mono hβ ha' hd)
    (by simpa only [avg_self] using avg_mono hβ he hd) hsmall (avg_mono hβ hm hn)
    hη hstep (mixed_symmetry sa sb) (fun v => (hspec v).1) (fun v => (hspec v).2) hn'

theorem reuse_threshold (hβ : β ∈ Icc (0 : ℝ) 1) (hp : 3 * d < ν) :
    avg β e d + 2 * avg β a d < avg β μ ν ↔
    e + 2 * a - μ < 0 ∨ critical (e + 2 * a - μ) (ν - 3 * d) < β := by
  rw [← critical_iff (sub_pos.mpr hp) hβ.1 hβ.2]
  unfold avg
  constructor <;> intro <;> linarith

end Reuse


section Checkpoint

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The warm checkpoint need not be stationary for the online choice of KL. -/
theorem checkpoint_bound (G T : E → E) (x : E) (hβ : β ∈ Icc (0 : ℝ) 1) :
    |‖blend β G T x‖ - (1 - β) * ‖G x‖| ≤ β * ‖T x‖ := by
  have h := abs_norm_sub_norm_le (blend β G T x) ((1 - β) • G x)
  rw [blend, add_sub_cancel_left, norm_smul, norm_smul,
    Real.norm_of_nonneg hβ.1, Real.norm_of_nonneg (sub_nonneg.mpr hβ.2)] at h
  exact h

/-- Price at the *original* evaluation mixture for quadratic frozen losses. -/
theorem conflict_price {A : E →L[ℝ] E} {d C : E} (hd : A d = C) (Δ t : ℝ) :
    let v := t • (Δ • d)
    ⟪v, A v⟫ / 2 = t ^ 2 * Δ ^ 2 * ⟪d, C⟫ / 2 := by
  simp only [map_smul, hd, real_inner_smul_left, real_inner_smul_right]
  ring

theorem conflict_positive {A : E →L[ℝ] E} {d C : E} (hd : A d = C) (hc : C ≠ 0)
    (hp : ∀ v : E, v ≠ 0 → 0 < ⟪v, A v⟫) {Δ t : ℝ} (hΔ : Δ ≠ 0) (ht : 0 < t) :
    0 < t ^ 2 * Δ ^ 2 * ⟪d, C⟫ / 2 := by
  have hn : d ≠ 0 := fun he => hc (by rw [← hd, he, map_zero])
  have hh : 0 < ⟪d, C⟫ := hd ▸ hp d hn
  positivity

end Checkpoint

/-- Intersection when the two sufficient local tests and the exact response model apply. -/
theorem combined_window {ρ D r a k τ : ℝ} (hρ : ρ < 1) (hD : 0 < D) (hr : 0 < r)
    (hk : 0 < k) (hτ : 0 ≤ τ) (b₁ b₂ : ℝ) :
    (∃ β, safe ρ D r a k τ β ∧ b₁ < β ∧ b₂ < β) ↔
    max (dose ρ (lower D r)) (max b₁ b₂) < dose ρ (upper a k τ) := by
  simp_rw [safe_iff hρ hD hr hk hτ, mem_Ioo]
  constructor
  · rintro ⟨β, ⟨hl, hu⟩, h₁, h₂⟩
    exact (max_lt hl (max_lt h₁ h₂)).trans hu
  · intro h
    obtain ⟨β, hl, hu⟩ := exists_between h
    rw [max_lt_iff, max_lt_iff] at hl
    exact ⟨β, ⟨hl.1, hu⟩, hl.2⟩

theorem amplification {ρ : ℝ} (hρ : ρ ∈ Ioo (0 : ℝ) 1) (hβ : β ∈ Ioo (0 : ℝ) 1) :
    β < fraction ρ β := by
  rw [fraction, lt_div_iff₀ (fraction_den hρ.2 (Ioo_subset_Icc_self hβ))]
  exact mul_lt_of_lt_one_right hβ.1 (sub_lt_self _ (mul_pos (sub_pos.mpr hβ.2) hρ.1))

section Trigger
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {G T : E → E} {c x : E} {r s t : ℝ}

/-- The scalar upper bound for a mixed step. -/
theorem mixed_step_dist (hβ : β ∈ Icc (0 : ℝ) 1) :
    dist (step η (blend β G T) x) c ≤
    avg β (dist (step η G x) c) (dist (step η T x) c) := by
  have he : step η (blend β G T) x - c =
      (1 - β) • (step η G x - c) + β • (step η T x - c) := by
    unfold step blend
    module
  rw [dist_eq_norm, he, dist_eq_norm, dist_eq_norm]
  apply (norm_add_le _ _).trans
  rw [norm_smul, norm_smul, Real.norm_of_nonneg (sub_nonneg.mpr hβ.2),
    Real.norm_of_nonneg hβ.1, avg]

/-- Exact minimum weight for the scalar bound, which may overestimate the true norm. -/
theorem guard_iff (hβ : β ∈ Icc (0 : ℝ) 1) (ht : t < r) :
    avg β s t ≤ r ↔ critical (s - r) (r - t) ≤ β := by
  unfold avg critical
  by_cases h : s ≤ r
  · rw [max_eq_left (sub_nonpos.mpr h), zero_div]
    have hi := avg_mono hβ h ht.le
    rw [avg_self] at hi
    exact iff_of_true hi hβ.1
  · rw [max_eq_right (by linarith : 0 ≤ s - r), div_le_iff₀ (by linarith)]
    constructor <;> intro <;> linarith

/-- A time- or history-dependent choice can keep the state inside a ball, even if
pure current can leave it near the boundary. This conclusion says nothing about a limit. -/
theorem guarded_path {X : ℕ → E} {w : ℕ → ℝ}
    (hinit : X 0 ∈ closedBall c r)
    (hstep : ∀ n, X (n+1) = step η (blend (w n) G T) (X n))
    (hrule : ∀ n, X n ∈ closedBall c r →
      w n ∈ Icc (0 : ℝ) 1 ∧ dist (step η T (X n)) c < r ∧
      critical (dist (step η G (X n)) c - r) (r - dist (step η T (X n)) c) ≤ w n) :
    ∀ n, X n ∈ closedBall c r := by
  intro n
  induction n with
  | zero => exact hinit
  | succ n ih =>
    obtain ⟨hβ, ht, hw⟩ := hrule n ih
    rw [hstep, mem_closedBall]
    exact (mixed_step_dist hβ).trans ((guard_iff hβ ht).mpr hw)

end Trigger

end Paper1Theory.TeacherAnchor

end

#print axioms Paper1Theory.TeacherAnchor.teacher_optimum
#print axioms Paper1Theory.TeacherAnchor.source_weights
#print axioms Paper1Theory.TeacherAnchor.bias_norm
#print axioms Paper1Theory.TeacherAnchor.feedback_scale
#print axioms Paper1Theory.TeacherAnchor.source_derivative
#print axioms Paper1Theory.TeacherAnchor.anchored_jacobian
#print axioms Paper1Theory.TeacherAnchor.strict_scaling
#print axioms Paper1Theory.TeacherAnchor.mixed_near
#print axioms Paper1Theory.TeacherAnchor.mixed_symmetry
#print axioms Paper1Theory.TeacherAnchor.avg_mono
#print axioms Paper1Theory.TeacherAnchor.avg_self
#print axioms Paper1Theory.TeacherAnchor.critical_range
#print axioms Paper1Theory.TeacherAnchor.critical_iff
#print axioms Paper1Theory.TeacherAnchor.mixed_bounds
#print axioms Paper1Theory.TeacherAnchor.margin_iff
#print axioms Paper1Theory.TeacherAnchor.anchor_survival
#print axioms Paper1Theory.TeacherAnchor.moving_weight
#print axioms Paper1Theory.TeacherAnchor.token_mean
#print axioms Paper1Theory.TeacherAnchor.model_formula
#print axioms Paper1Theory.TeacherAnchor.gap_id
#print axioms Paper1Theory.TeacherAnchor.center_range
#print axioms Paper1Theory.TeacherAnchor.center_increases
#print axioms Paper1Theory.TeacherAnchor.endpoints
#print axioms Paper1Theory.TeacherAnchor.exact_tolerance
#print axioms Paper1Theory.TeacherAnchor.only_equilibrium
#print axioms Paper1Theory.TeacherAnchor.fixed_deployment_cost
#print axioms Paper1Theory.TeacherAnchor.segment_inside
#print axioms Paper1Theory.TeacherAnchor.secant_formula
#print axioms Paper1Theory.TeacherAnchor.secant_bounds
#print axioms Paper1Theory.TeacherAnchor.secant_update
#print axioms Paper1Theory.TeacherAnchor.update_fix
#print axioms Paper1Theory.TeacherAnchor.update_maps
#print axioms Paper1Theory.TeacherAnchor.update_secant_iter
#print axioms Paper1Theory.TeacherAnchor.update_dist
#print axioms Paper1Theory.TeacherAnchor.model_attracts
#print axioms Paper1Theory.TeacherAnchor.period_maps
#print axioms Paper1Theory.TeacherAnchor.period_dist
#print axioms Paper1Theory.TeacherAnchor.periodic_attractor
#print axioms Paper1Theory.TeacherAnchor.current_segment
#print axioms Paper1Theory.TeacherAnchor.teacher_segment
#print axioms Paper1Theory.TeacherAnchor.sawtooth
#print axioms Paper1Theory.TeacherAnchor.release
#print axioms Paper1Theory.TeacherAnchor.phase_convergence
#print axioms Paper1Theory.TeacherAnchor.equal_duty_not_equal
#print axioms Paper1Theory.TeacherAnchor.fraction_den
#print axioms Paper1Theory.TeacherAnchor.dose_den
#print axioms Paper1Theory.TeacherAnchor.fraction_range
#print axioms Paper1Theory.TeacherAnchor.dose_range
#print axioms Paper1Theory.TeacherAnchor.dose_fraction
#print axioms Paper1Theory.TeacherAnchor.fraction_dose
#print axioms Paper1Theory.TeacherAnchor.dose_increasing
#print axioms Paper1Theory.TeacherAnchor.fraction_increasing
#print axioms Paper1Theory.TeacherAnchor.fraction_interior
#print axioms Paper1Theory.TeacherAnchor.bernoulli_fraction
#print axioms Paper1Theory.TeacherAnchor.equilibrium_iff
#print axioms Paper1Theory.TeacherAnchor.line_distance
#print axioms Paper1Theory.TeacherAnchor.line_risk
#print axioms Paper1Theory.TeacherAnchor.harmful_iff
#print axioms Paper1Theory.TeacherAnchor.half_harmful
#print axioms Paper1Theory.TeacherAnchor.price_iff
#print axioms Paper1Theory.TeacherAnchor.lower_range
#print axioms Paper1Theory.TeacherAnchor.upper_range
#print axioms Paper1Theory.TeacherAnchor.safe_fraction
#print axioms Paper1Theory.TeacherAnchor.safe_iff
#print axioms Paper1Theory.TeacherAnchor.window_nonempty
#print axioms Paper1Theory.TeacherAnchor.empty_at_optimum
#print axioms Paper1Theory.TeacherAnchor.minimizer_mem
#print axioms Paper1Theory.TeacherAnchor.minimizer_strict
#print axioms Paper1Theory.TeacherAnchor.optimal_anchor
#print axioms Paper1Theory.TeacherAnchor.example_window
#print axioms Paper1Theory.TeacherAnchor.nested_price
#print axioms Paper1Theory.TeacherAnchor.anchor_reuse
#print axioms Paper1Theory.TeacherAnchor.reuse_threshold
#print axioms Paper1Theory.TeacherAnchor.checkpoint_bound
#print axioms Paper1Theory.TeacherAnchor.conflict_price
#print axioms Paper1Theory.TeacherAnchor.conflict_positive
#print axioms Paper1Theory.TeacherAnchor.combined_window
#print axioms Paper1Theory.TeacherAnchor.amplification
#print axioms Paper1Theory.TeacherAnchor.mixed_step_dist
#print axioms Paper1Theory.TeacherAnchor.guard_iff
#print axioms Paper1Theory.TeacherAnchor.guarded_path
