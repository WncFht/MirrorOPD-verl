module

public import Mathlib

/-!
# Teacher neighbourhoods for stop-gradient on-policy distillation

The first argument of a frozen field chooses the data, the second is trained.
All bounds concern population dynamics in a real Hilbert space.
-/

@[expose] public noncomputable section

namespace Paper1Theory.TeacherBasin

open Filter Topology Metric Set
open scoped RealInnerProductSpace NNReal

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι V : Type*} [Fintype ι] [Fintype V]

section Prefix

def Law (p : V → ℝ) : Prop := (∀ i, 0 < p i) ∧ ∑ i, p i = 1

def kl (p q : V → ℝ) : ℝ := ∑ i, p i * (Real.log (p i) - Real.log (q i))

theorem kl_nonneg {p q : V → ℝ} (hp : Law p) (hq : Law q) : 0 ≤ kl p q := by
  calc
    0 = ∑ i, (p i - q i) := by rw [Finset.sum_sub_distrib, hp.2, hq.2, sub_self]
    _ ≤ kl p q := by
      apply Finset.sum_le_sum
      intro i _
      have h := Real.log_le_sub_one_of_pos (div_pos (hq.1 i) (hp.1 i))
      rw [Real.log_div (hq.1 i).ne' (hp.1 i).ne'] at h
      have hh := (le_div_iff₀ (hp.1 i)).mp (show Real.log (q i) - Real.log (p i) + 1 ≤ q i / p i by linarith)
      linarith

/-- Covers either ordering of KL, including distributions specified only locally. -/
theorem matched_gradient [CompleteSpace E] {p q : E → V → ℝ} {c v : E}
    (hp : ∀ᶠ x in 𝓝 c, Law (p x)) (hq : ∀ᶠ x in 𝓝 c, Law (q x))
    (heq : p c = q c) (hd : HasGradientAt (fun x => kl (p x) (q x)) v c) :
    v = 0 := by
  have hm : IsLocalMin (fun x => kl (p x) (q x)) c := by
    filter_upwards [hp, hq] with x hx hy
    simpa [heq, kl] using kl_nonneg hx hy
  apply (InnerProductSpace.toDual ℝ E).injective
  rw [map_zero]
  exact hm.hasFDerivAt_eq_zero hd.hasFDerivAt

def field (d : ι → E → ℝ) (g : ι → E → E) (x y : E) : E :=
  ∑ i, d i x • g i y

def feedback (D : ι → E →L[ℝ] ℝ) (v : ι → E) : E →L[ℝ] E :=
  ∑ i, (D i).smulRight (v i)

theorem score_identity {d : ι → E → ℝ} {D : ι → E →L[ℝ] ℝ} {c : E}
    (hd : ∀ i, HasFDerivAt (d i) (D i) c) (hp : ∀ i, 0 < d i c) (v : ι → E) :
    feedback D v = ∑ i, d i c •
      (fderiv ℝ (fun x => Real.log (d i x)) c).smulRight (v i) := by
  apply Finset.sum_congr rfl
  intro i _
  rw [((hd i).log (hp i).ne').fderiv]
  ext u
  simp [smul_smul, (hp i).ne']

theorem online_derivative {d : ι → E → ℝ} {g : ι → E → E} {c : E}
    {D : ι → E →L[ℝ] ℝ} {B : ι → E →L[ℝ] E}
    (hd : ∀ i, HasFDerivAt (d i) (D i) c) (hg : ∀ i, HasFDerivAt (g i) (B i) c) :
    HasFDerivAt (fun x => field d g x x)
      ((∑ i, d i c • B i) + feedback D (fun i => g i c)) c := by
  unfold feedback field
  rw [← Finset.sum_add_distrib]
  exact HasFDerivAt.fun_sum fun i _ => (hd i).fun_smul (hg i)

theorem frozen_derivative {d : ι → E → ℝ} {g : ι → E → E} {x y : E}
    {B : ι → E →L[ℝ] E} (hg : ∀ i, HasFDerivAt (g i) (B i) y) :
    HasFDerivAt (field d g x) (∑ i, d i x • B i) y := by
  unfold field
  simpa only [Pi.smul_apply] using
    (HasFDerivAt.fun_sum (u := Finset.univ) fun i _ => (hg i).const_smul (d i x))

theorem matched_jacobian {d : ι → E → ℝ} {g : ι → E → E} {c : E}
    {D : ι → E →L[ℝ] ℝ} {B : ι → E →L[ℝ] E}
    (hd : ∀ i, HasFDerivAt (d i) (D i) c) (hg : ∀ i, HasFDerivAt (g i) (B i) c)
    (h0 : ∀ i, g i c = 0) :
    (∀ x, field d g x c = 0) ∧ feedback D (fun i => g i c) = 0 ∧
    fderiv ℝ (fun x => field d g x x) c = ∑ i, d i c • B i := by
  have h : feedback D (fun i => g i c) = 0 := by simp [feedback, h0]
  exact ⟨by simp [field, h0], h, by rw [(online_derivative hd hg).fderiv, h, add_zero]⟩

theorem residual_bounds {d : ι → E → ℝ} {g : ι → E → E} {c : E}
    (D : ι → E →L[ℝ] ℝ) (w : ι → ℝ) {ε : ℝ}
    (hstat : ∑ i, w i • g i c = 0) (hres : ∀ i, ‖g i c‖ ≤ ε) :
    ‖field d g c c‖ ≤ (∑ i, |d i c - w i|) * ε ∧
    ‖feedback D (fun i => g i c)‖ ≤ (∑ i, ‖D i‖) * ε := by
  constructor
  · unfold field
    rw [← sub_zero (∑ i, d i c • g i c), ← hstat, ← Finset.sum_sub_distrib, Finset.sum_mul]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [← sub_smul, norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (hres i) (abs_nonneg _)
  · rw [Finset.sum_mul]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [ContinuousLinearMap.norm_smulRight_apply]
    exact mul_le_mul_of_nonneg_left (hres i) (norm_nonneg _)

theorem offline_stationary [CompleteSpace E] {c : E} (w : ι → ℝ)
    {ℓ : ι → E → ℝ} {v : ι → E}
    (hm : IsLocalMin (fun x => ∑ i, w i * ℓ i x) c)
    (hg : ∀ i, HasGradientAt (ℓ i) (v i) c) :
    ∑ i, w i • v i = 0 := by
  have hd : HasFDerivAt (fun x => ∑ i, w i * ℓ i x)
      (∑ i, w i • InnerProductSpace.toDual ℝ E (v i)) c :=
    HasFDerivAt.fun_sum fun i _ => (hg i).hasFDerivAt.const_smul (w i)
  apply (InnerProductSpace.toDual ℝ E).injective
  rw [map_zero, map_sum]
  simp only [map_smul]
  exact hm.hasFDerivAt_eq_zero hd

/-- This term has to be paid if curvature is measured on the teacher bank. -/
theorem curvature_change (p w : ι → ℝ) (B : ι → E →L[ℝ] E) :
    ‖(∑ i, p i • B i) - ∑ i, w i • B i‖ ≤ ∑ i, |p i - w i| * ‖B i‖ := by
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  rw [← sub_smul, norm_smul, Real.norm_eq_abs]

end Prefix

section Bounds

variable {A : E →L[ℝ] E} {μ M η q R r δ b K : ℝ} {c x y : E} {f : E → E}

/-- A local linearization error, uniform in both endpoints. -/
def Near (f : E → E) (A : E →L[ℝ] E) (c : E) (r δ : ℝ) : Prop :=
  ∀ x ∈ closedBall c r, ∀ y ∈ closedBall c r,
    ‖f x - f y - A (x - y)‖ ≤ δ * dist x y

theorem near_of_derivative {D : E → E →L[ℝ] E}
    (hd : ∀ x ∈ closedBall c r, HasFDerivAt f (D x) x)
    (hD : ∀ x ∈ closedBall c r, ‖D x - A‖ ≤ δ) : Near f A c r δ := by
  intro x hx y hy
  rw [dist_eq_norm]
  exact (convex_closedBall c r).norm_image_sub_le_of_norm_hasFDerivWithin_le'
    (fun u hu => (hd u hu).hasFDerivWithinAt) hD hy hx

theorem online_near {H Γ : E → E →L[ℝ] E} {Lh Lg γ : ℝ}
    (hr : r ≤ R) (hl : 0 ≤ Lh) (hg : 0 ≤ Lg)
    (hd : ∀ x ∈ closedBall c R, HasFDerivAt f (H x + Γ x) x)
    (hH : ∀ x ∈ closedBall c R, ‖H x - A‖ ≤ Lh * dist x c)
    (hΓ : ∀ x ∈ closedBall c R, ‖Γ x‖ ≤ γ + Lg * dist x c) :
    Near f A c r (γ + (Lh + Lg) * r) := by
  have sub := closedBall_subset_closedBall (x := c) hr
  apply near_of_derivative (fun u hu => hd u (sub hu))
  intro u hu
  rw [add_sub_right_comm]
  refine (norm_add_le _ _).trans ?_
  have h := mem_closedBall.mp hu
  linarith [hH u (sub hu), hΓ u (sub hu), mul_le_mul_of_nonneg_left h hl,
    mul_le_mul_of_nonneg_left h hg]

theorem Near.coercive (hn : Near f A c r δ)
    (hμ : ∀ v, μ * ‖v‖ ^ 2 ≤ ⟪v, A v⟫)
    (hx : x ∈ closedBall c r) (hy : y ∈ closedBall c r) :
    (μ - δ) * ‖x - y‖ ^ 2 ≤ ⟪x - y, f x - f y⟫ := by
  have h := hn x hx y hy
  rw [dist_eq_norm] at h
  have he := (abs_le.mp (abs_real_inner_le_norm (x - y) (f x - f y - A (x - y)))).1
  rw [inner_sub_right] at he
  linarith [hμ (x - y), mul_le_mul_of_nonneg_left h (norm_nonneg (x - y))]

theorem Near.lip (hn : Near f A c r δ) (hx : x ∈ closedBall c r)
    (hy : y ∈ closedBall c r) : dist (f x) (f y) ≤ (‖A‖ + δ) * dist x y := by
  rw [dist_eq_norm, add_mul]
  refine (norm_le_norm_sub_add _ (A (x - y))).trans ?_
  rw [add_comm (‖A‖ * _)]
  exact add_le_add (hn x hx y hy) (by rw [dist_eq_norm]; exact A.le_opNorm _)

/-- No division by a Lipschitz constant, including in the constant-field limit. -/
def radius (R b K : ℝ) := R * b / (b + 2 * K * R)

theorem radius_spec (hR : 0 < R) (hb : 0 < b) (hK : 0 ≤ K) :
    0 < radius R b K ∧ radius R b K ≤ R ∧ K * radius R b K ≤ b / 2 := by
  have hd : 0 < b + 2 * K * R := by positivity
  unfold radius
  refine ⟨by positivity, (div_le_iff₀ hd).mpr ?_, ?_⟩
  · nlinarith [mul_nonneg hK (sq_nonneg R)]
  · rw [← mul_div_assoc, div_le_iff₀ hd]
    nlinarith [sq_nonneg b]

def factor (μ M η : ℝ) := max |1 - η * μ| |1 - η * M|

theorem factor_spec (hμ : 0 < μ) (hM : μ ≤ M) (hη : 0 < η) (hstep : η * M < 2) :
    0 ≤ factor μ M η ∧ factor μ M η < 1 := by
  unfold factor
  refine ⟨(abs_nonneg _).trans (le_max_left _ _), max_lt ?_ ?_⟩ <;>
    rw [abs_lt] <;> constructor <;> nlinarith

theorem spectral_bound (hs : A.IsSymmetric) (hη : 0 ≤ η)
    (hμ : ∀ v, μ * ‖v‖ ^ 2 ≤ ⟪v, A v⟫) (hM : ∀ v, ⟪v, A v⟫ ≤ M * ‖v‖ ^ 2) :
    ‖ContinuousLinearMap.id ℝ E - η • A‖ ≤ factor μ M η := by
  let T := ContinuousLinearMap.id ℝ E - η • A
  have hT : T.IsSymmetric := by
    intro u v
    change ⟪u - η • A u, v⟫ = ⟪u, v - η • A v⟫
    have e : ⟪A u, v⟫ = ⟪u, A v⟫ := hs u v
    rw [inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right, e]
  rw [T.norm_eq_iSup_rayleighQuotient hT]
  apply ciSup_le
  intro v
  by_cases hv : v = 0
  · simp [hv, factor]
  have hv' : 0 < ‖v‖ ^ 2 := by positivity
  rw [ContinuousLinearMap.rayleighQuotient, abs_div, abs_sq, div_le_iff₀ hv']
  change |⟪v - η • A v, v⟫| ≤ _
  rw [inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq, real_inner_comm v (A v)]
  have hu : 1 - η * μ ≤ factor μ M η := (le_abs_self _).trans (le_max_left _ _)
  have hl : -(1 - η * M) ≤ factor μ M η := (neg_le_abs _).trans (le_max_right _ _)
  rw [abs_le]
  constructor
  · linarith [mul_le_mul_of_nonneg_right hl hv'.le, mul_le_mul_of_nonneg_left (hM v) hη]
  · linarith [mul_le_mul_of_nonneg_right hu hv'.le, mul_le_mul_of_nonneg_left (hμ v) hη]

def step (η : ℝ) (f : E → E) (x : E) := x - η • f x

theorem Near.step_le (hn : Near f A c r δ) (hη : 0 ≤ η)
    (hq : ‖ContinuousLinearMap.id ℝ E - η • A‖ ≤ q)
    (hx : x ∈ closedBall c r) (hy : y ∈ closedBall c r) :
    dist (step η f x) (step η f y) ≤ (q + η * δ) * dist x y := by
  let T := ContinuousLinearMap.id ℝ E - η • A
  have he : step η f x - step η f y = T (x - y) - η • (f x - f y - A (x - y)) := by
    change _ = x - y - η • A (x - y) - _
    unfold step
    simp only [smul_sub]
    abel
  rw [dist_eq_norm, he, add_mul, mul_assoc η]
  apply (norm_sub_le _ _).trans
  apply add_le_add
  · rw [dist_eq_norm]
    exact (T.le_opNorm _).trans (mul_le_mul_of_nonneg_right hq (norm_nonneg _))
  · rw [norm_smul, Real.norm_of_nonneg hη]
    exact mul_le_mul_of_nonneg_left (hn x hx y hy) hη

end Bounds

section Discrete

variable {A : E →L[ℝ] E} {μ M η q R r δ a β : ℝ} {c z x : E} {f : E → E}

/-- A quantitative basin includes trapping and a limit, in addition to a one-step bound. -/
def Basin (f : E → E) (s : Set E) (z : E) (q : ℝ) : Prop :=
  f z = z ∧ 0 ≤ q ∧ q < 1 ∧ ∀ x ∈ s,
    (∀ n : ℕ, f^[n] x ∈ s ∧ dist (f^[n] x) z ≤ q ^ n * dist x z) ∧
    Tendsto (fun n : ℕ => f^[n] x) atTop (𝓝 z)

omit [InnerProductSpace ℝ E] in
theorem geometric {s : Set E} (hz : f z = z) (hq : 0 ≤ q) (hlt : q < 1)
    (hb : ∀ x ∈ s, f x ∈ s ∧ dist (f x) z ≤ q * dist x z) :
    Basin f s z q := by
  refine ⟨hz, hq, hlt, fun x hx => ?_⟩
  have h : ∀ n : ℕ, f^[n] x ∈ s ∧ dist (f^[n] x) z ≤ q ^ n * dist x z := by
    intro n
    induction n with
    | zero => simpa using hx
    | succ n ih =>
      rw [Function.iterate_succ_apply', pow_succ', mul_assoc]
      exact ⟨(hb _ ih.1).1, (hb _ ih.1).2.trans (mul_le_mul_of_nonneg_left ih.2 hq)⟩
  refine ⟨h, tendsto_iff_dist_tendsto_zero.mpr ?_⟩
  exact squeeze_zero (fun _ => dist_nonneg) (fun n => (h n).2)
    (by simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hq hlt).mul_const (dist x z))

omit [InnerProductSpace ℝ E] in
theorem centered (hz : f z = z) (hq : 0 ≤ q) (hlt : q < 1)
    (hb : ∀ x ∈ closedBall z r, dist (f x) z ≤ q * dist x z) :
    Basin f (closedBall z r) z q := by
  apply geometric hz hq hlt
  intro u hu
  exact ⟨mem_closedBall.mpr ((hb u hu).trans
    ((mul_le_of_le_one_left dist_nonneg hlt.le).trans (mem_closedBall.mp hu))), hb u hu⟩

theorem one_step (hn : Near f A c r δ) (hz : f c = 0) (hη : 0 ≤ η)
    (hq : ‖ContinuousLinearMap.id ℝ E - η • A‖ ≤ q) (hr : 0 ≤ r)
    (ha : 0 ≤ q + η * δ) (hlt : q + η * δ < 1) :
    Basin (step η f) (closedBall c r) c (q + η * δ) := by
  have fix : step η f c = c := by simp [step, hz]
  apply centered fix ha hlt
  intro u hu
  simpa only [fix] using hn.step_le hη hq hu (mem_closedBall_self hr)

/-- Online existence and displacement from the offline centre. -/
theorem survival [CompleteSpace E] (hn : Near f A c r δ) (hη : 0 < η)
    (hq : ‖ContinuousLinearMap.id ℝ E - η • A‖ ≤ q) (hr : 0 < r)
    (ha : 0 ≤ q + η * δ) (hlt : q + η * δ < 1)
    (hb : η * ‖f c‖ < (1 - (q + η * δ)) * r) :
    ∃ z ∈ ball c r, f z = 0 ∧ dist z c ≤ η * ‖f c‖ / (1 - (q + η * δ)) ∧
      (∀ y ∈ closedBall c r, f y = 0 → y = z) ∧
      Basin (step η f) (closedBall c r) z (q + η * δ) := by
  let u := step η f
  let k := q + η * δ
  have hc : c ∈ closedBall c r := mem_closedBall_self hr.le
  have h0 : dist (u c) c = η * ‖f c‖ := by
    simp [u, step, norm_smul, Real.norm_of_nonneg hη.le]
  have hmap : MapsTo u (closedBall c r) (closedBall c r) := by
    intro y hy
    apply mem_closedBall.mpr
    have h := (dist_triangle (u y) (u c) c).trans
      (add_le_add (hn.step_le hη.le hq hy hc) h0.le)
    linarith [mul_le_mul_of_nonneg_left (mem_closedBall.mp hy) ha]
  have hcon : ContractingWith (⟨k, ha⟩ : ℝ≥0) (hmap.restrict _ _ _) := by
    refine ⟨hlt, LipschitzWith.of_dist_le_mul fun x y => ?_⟩
    exact hn.step_le hη.le hq x.property y.property
  obtain ⟨z, hz, fix, _⟩ := ContractingWith.exists_fixedPoint'
    isClosed_closedBall.isComplete hmap hcon hc (edist_ne_top _ _)
  change u z = z at fix
  have hzero : f z = 0 := by
    have he : η • f z = 0 := sub_eq_self.mp fix
    exact (smul_eq_zero.mp he).resolve_left hη.ne'
  have hdist (y) (hy : y ∈ closedBall c r) : dist (u y) z ≤ k * dist y z := by
    have h : dist (u y) (u z) ≤ k * dist y z := hn.step_le hη.le hq hy hz
    rwa [fix] at h
  have bound : dist z c * (1 - k) ≤ η * ‖f c‖ := by
    have h := hdist c hc
    rw [dist_comm (u c), dist_comm c] at h
    linarith [dist_triangle z (u c) c]
  have hpos : 0 < 1 - k := sub_pos.mpr hlt
  refine ⟨z, mem_ball.mpr ((mul_lt_mul_iff_left₀ hpos).mp ?_), hzero,
    (le_div_iff₀ hpos).mpr bound, ?_, geometric fix ha hlt fun y hy => ⟨hmap hy, hdist y hy⟩⟩
  · rw [mul_comm r]
    exact bound.trans_lt hb
  · intro y hy he
    have h := hdist y hy
    rw [show u y = y by simp [u, step, he]] at h
    exact dist_le_zero.mp (by nlinarith [show k < 1 from hlt])

def block (η : ℝ) (F : E → E → E) (S : ℕ) (x : E) :=
  (step η (F x))^[S] x

variable {F : E → E → E}

/-- Even a very long frozen block shares the same centre when every prefix matches. -/
theorem matched_reuse (hfix : ∀ x, F x c = 0)
    (hn : ∀ x ∈ closedBall c r, Near (F x) A c r δ)
    (hη : 0 ≤ η) (hq : ‖ContinuousLinearMap.id ℝ E - η • A‖ ≤ q) (hr : 0 ≤ r)
    (ha : 0 ≤ q + η * δ) (hlt : q + η * δ < 1) {S : ℕ} (hS : 0 < S) :
    Basin (block η F S) (closedBall c r) c ((q + η * δ) ^ S) := by
  have fix : step η (F c) c = c := by simp [step, hfix]
  refine centered (Function.IsFixedPt.iterate fix S) (pow_nonneg ha _)
    (pow_lt_one₀ ha hlt hS.ne') ?_
  intro u hu
  exact (((one_step (hn u hu) (hfix u) hη hq hr ha hlt).2.2.2 u hu).1 S).2

/-- Off-diagonal forcing at a shifted equilibrium from two secant bounds. -/
theorem frozen_bias (ho : Near (fun u => F u u) A c R δ)
    (hf : ∀ u ∈ closedBall c R, Near (F u) A c R a)
    (hz : z ∈ closedBall c R) (h0 : F z z = 0) (hx : x ∈ closedBall c R) :
    ‖F x z‖ ≤ (δ + a) * dist x z := by
  have h := ho x hx z hz
  dsimp only at h
  rw [h0, sub_zero] at h
  rw [add_mul]
  have he : F x z = (F x x - A (x - z)) - (F x x - F x z - A (x - z)) := by abel
  nth_rw 1 [he]
  exact (norm_sub_le _ _).trans (add_le_add h (hf x hx x hx z hz))

theorem shifted_reuse (hfix : F z z = 0)
    (hn : ∀ x ∈ closedBall z r, Near (F x) A z r δ)
    (hb : ∀ x ∈ closedBall z r, ‖F x z‖ ≤ β * dist x z)
    (hη : 0 ≤ η) (hq : ‖ContinuousLinearMap.id ℝ E - η • A‖ ≤ q) (hr : 0 ≤ r)
    (ha : 0 ≤ q + η * δ) (hk : 0 ≤ q + η * δ + η * β)
    (hlt : q + η * δ + η * β < 1) {S : ℕ} (hS : 0 < S) :
    Basin (block η F S) (closedBall z r) z (q + η * δ + η * β) := by
  have fix : step η (F z) z = z := by simp [step, hfix]
  refine centered (Function.IsFixedPt.iterate fix S) hk hlt ?_
  intro u hu
  let T := step η (F u)
  have h0 : dist (T z) z ≤ η * β * dist u z := by
    rw [mul_assoc]
    simpa [T, step, dist_eq_norm, norm_smul, Real.norm_of_nonneg hη] using
      mul_le_mul_of_nonneg_left (hb u hu) hη
  have h (v) (hv : dist v z ≤ dist u z) :
      dist (T v) z ≤ (q + η * δ + η * β) * dist u z := by
    have hmem := mem_closedBall.mpr (hv.trans (mem_closedBall.mp hu))
    rw [add_mul]
    exact (dist_triangle (T v) (T z) z).trans (add_le_add
      (((hn u hu).step_le hη hq hmem (mem_closedBall_self hr)).trans
        (mul_le_mul_of_nonneg_left hv ha)) h0)
  have stay (n : ℕ) : dist (T^[n] u) z ≤ dist u z := by
    induction n with
    | zero => exact le_rfl
    | succ n ih =>
      rw [Function.iterate_succ_apply']
      exact (h _ ih).trans (mul_le_of_le_one_left dist_nonneg hlt.le)
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hS.ne'
  unfold block
  rw [Function.iterate_succ_apply']
  exact h _ (stay n)

end Discrete

section Flow

variable {v : E → E} {z x : E} {r m a b : ℝ} {K : ℝ≥0} {y : ℝ → E}

/-- The local differential inequality only needs to hold up to the edge of the ball. -/
def Inward (v : E → E) (z : E) (r m : ℝ) : Prop :=
  ∀ u ∈ closedBall z r, ⟪u - z, v u⟫ ≤ -m * ‖u - z‖ ^ 2

theorem Near.inward {f : E → E} {A : E →L[ℝ] E} {δ μ : ℝ}
    (hn : Near f A z r δ) (hr : 0 ≤ r) (hz : f z = 0)
    (hμ : ∀ u, μ * ‖u‖ ^ 2 ≤ ⟪u, A u⟫) :
    Inward (fun u => -f u) z r (μ - δ) := by
  intro u hu
  have h := hn.coercive hμ hu (mem_closedBall_self hr)
  rw [hz, sub_zero] at h
  simpa only [inner_neg_right, neg_mul] using neg_le_neg h

def Solves (v : E → E) (y : ℝ → E) (a b : ℝ) : Prop :=
  ∀ t ∈ Icc a b, HasDerivWithinAt y (v (y t)) (Icc a b) t

theorem Solves.right (h : Solves v y a b) {t : ℝ} (ht : t ∈ Ico a b) :
    HasDerivWithinAt y (v (y t)) (Ici t) t :=
  ((h t ⟨ht.1, ht.2.le⟩).mono (Icc_subset_Icc ht.1 le_rfl)).mono_of_mem_nhdsWithin
    (Icc_mem_nhdsGE ht.2)

theorem trap (h : Solves v y a b) (hi : Inward v z r m) (hm : 0 < m)
    {s : ℝ} (hs : 0 < s) (hsr : s ≤ r) (ha : y a ∈ closedBall z s) :
    ∀ t ∈ Icc a b, y t ∈ closedBall z s := by
  have hc : ContinuousOn y (Icc a b) := fun t ht => (h t ht).continuousWithinAt
  have hsq : ‖y a - z‖ ≤ s := by simpa [mem_closedBall, dist_eq_norm] using ha
  have hb : ∀ t ∈ Icc a b, ‖y t - z‖ ^ 2 ≤ s ^ 2 := by
    refine fun t ht => image_le_of_deriv_right_lt_deriv_boundary
      (f := fun t => ‖y t - z‖ ^ 2) (B := fun _ => s ^ 2)
      (f' := fun t => 2 * ⟪y t - z, v (y t)⟫) (B' := fun _ => 0)
      ((hc.sub continuousOn_const).norm.pow 2)
      (fun u hu => ((h.right hu).sub_const z).norm_sq)
      (pow_le_pow_left₀ (norm_nonneg _) hsq 2) (fun u => hasDerivAt_const u _)
      (fun u _ he => ?_) ht
    have hu : ‖y u - z‖ ≤ s := by nlinarith [norm_nonneg (y u - z)]
    have hmem : y u ∈ closedBall z r := by rw [mem_closedBall, dist_eq_norm]; exact hu.trans hsr
    nlinarith [hi _ hmem, mul_pos hm (sq_pos_of_pos hs), congrArg (m * ·) he]
  intro t ht
  rw [mem_closedBall, dist_eq_norm]
  nlinarith [hb t ht]

theorem decay (h : Solves v y a b) (hi : Inward v z r m)
    (hmem : ∀ t ∈ Icc a b, y t ∈ closedBall z r) (hab : a ≤ b) :
    Real.exp (2 * m * b) * ‖y b - z‖ ^ 2 ≤ Real.exp (2 * m * a) * ‖y a - z‖ ^ 2 := by
  let V (u : ℝ) := Real.exp (2 * m * u) * ‖y u - z‖ ^ 2
  let D (u : ℝ) := Real.exp (2 * m * u) * (2 * m * 1) * ‖y u - z‖ ^ 2 +
    Real.exp (2 * m * u) * (2 * ⟪y u - z, v (y u)⟫)
  have hd (u) (hu : u ∈ Icc a b) : HasDerivWithinAt V (D u) (Icc a b) u := by
    exact (((hasDerivAt_id' u).const_mul (2 * m)).exp.hasDerivWithinAt).mul
      (((h u hu).sub_const z).norm_sq)
  apply image_le_of_deriv_right_le_deriv_boundary (f := V) (f' := D)
    (B := fun _ => V a) (B' := fun _ => 0)
    (fun u hu => (hd u hu).continuousWithinAt)
    (fun u hu => ((hd u ⟨hu.1, hu.2.le⟩).mono (Icc_subset_Icc hu.1 le_rfl)).mono_of_mem_nhdsWithin
      (Icc_mem_nhdsGE hu.2)) le_rfl continuousOn_const
    (fun u _ => (hasDerivAt_const u _).hasDerivWithinAt) _ (right_mem_Icc.mpr hab)
  intro u hu
  have he := hi _ (hmem u ⟨hu.1, hu.2.le⟩)
  unfold D
  linarith [mul_le_mul_of_nonneg_left he (Real.exp_pos (2 * m * u)).le]

theorem join_solutions {w : ℝ → E} {d : ℝ}
    (h : Solves v y a b) (g : Solves v w b d) (hab : a ≤ b) (hbd : b ≤ d)
    (he : y b = w b) :
    ∃ u, u a = y a ∧ Solves v u a d := by
  let u (t : ℝ) := if t ≤ b then y t else w t
  have hl (t) (ht : t ∈ Icc a b) : u t = y t := ite_eq_left ht.2
  have hr (t) (ht : t ∈ Icc b d) : u t = w t := by
    rcases ht.1.eq_or_lt with rfl | hlt
    · simp [u, he]
    · exact ite_eq_right hlt.not_ge
  have left (t) (ht : t ∈ Icc a b) : HasDerivWithinAt u (v (u t)) (Icc a b) t := by
    rw [hl t ht]
    exact (h t ht).congr hl (hl t ht)
  have right (t) (ht : t ∈ Icc b d) : HasDerivWithinAt u (v (u t)) (Icc b d) t := by
    rw [hr t ht]
    exact (g t ht).congr hr (hr t ht)
  refine ⟨u, hl a ⟨le_rfl, hab⟩, fun t ht => ?_⟩
  rcases lt_trichotomy t b with lt | rfl | gt
  · apply (left t ⟨ht.1, lt.le⟩).mono_of_mem_nhdsWithin
    filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Iic_mem_nhds lt)]
      with s hs hsb using ⟨hs.1, hsb⟩
  · rw [← Icc_union_Icc_eq_Icc hab hbd]
    exact (left t ⟨hab, le_rfl⟩).union (right t ⟨le_rfl, hbd⟩)
  · apply (right t ⟨gt.le, ht.2⟩).mono_of_mem_nhdsWithin
    filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Ici_mem_nhds gt)]
      with s hs hsb using ⟨hsb, hs.2⟩

/-- Uniform Picard time on a smaller closed ball, followed by continuation. -/
theorem finite_flow [CompleteSpace E] (hl : LipschitzOnWith K v (closedBall z r))
    (hz : v z = 0) (hi : Inward v z r m) (hm : 0 < m)
    (hx : x ∈ ball z r) (T : ℝ) :
    ∃ y, y 0 = x ∧ Solves v y 0 T := by
  obtain ⟨s, hsx, hsr⟩ := exists_between (mem_ball.mp hx)
  have hs := dist_nonneg.trans_lt hsx
  have hr := hs.trans hsr
  let L : ℝ := K * r + 1
  have hL : 0 < L := by unfold L; positivity
  let τ := (r - s) / L
  have hτ : 0 < τ := div_pos (sub_pos.mpr hsr) hL
  have localSol (t : ℝ) (u : E) (hu : u ∈ closedBall z s) :
      ∃ w, w t = u ∧ Solves v w t (t + τ) := by
    let t₀ : Icc t (t + τ) := ⟨t, le_rfl, by linarith⟩
    have P : IsPicardLindelof (fun _ => v) t₀ z ⟨r, hr.le⟩ ⟨s, hs.le⟩ ⟨L, hL.le⟩ K := by
      refine ⟨fun _ _ => hl, fun _ _ => continuousOn_const, ?_, ?_⟩
      · intro _ _ p hp
        change ‖v p‖ ≤ ↑K * r + 1
        have h := (hl.dist_le_mul p hp z (mem_closedBall_self hr.le)).trans
          (mul_le_mul_of_nonneg_left (mem_closedBall.mp hp) K.coe_nonneg)
        rw [hz, dist_zero_right] at h
        exact h.trans (le_add_of_nonneg_right zero_le_one)
      · change L * max (t + τ - t) (t - t) ≤ r - s
        rw [add_sub_cancel_left, sub_self, max_eq_left hτ.le]
        exact (mul_div_cancel₀ (r - s) hL.ne').le
    exact P.exists_eq_forall_mem_Icc_hasDerivWithinAt hu
  have allN (n : ℕ) : ∃ y, y 0 = x ∧ Solves v y 0 (n * τ) := by
    induction n with
    | zero =>
      obtain ⟨y, hy, h⟩ := localSol 0 x (mem_closedBall.mpr hsx.le)
      have hsub : Icc (0 : ℝ) ((0 : ℕ) * τ) ⊆ Icc 0 (0 + τ) :=
        Icc_subset_Icc le_rfl (by simpa using hτ.le)
      exact ⟨y, hy, fun t ht => (h t (hsub ht)).mono hsub⟩
    | succ n ih =>
      obtain ⟨y, hy, h⟩ := ih
      have ht : 0 ≤ (n : ℝ) * τ := by positivity
      have hu := trap h hi hm hs hsr.le (by rw [hy]; exact mem_closedBall.mpr hsx.le)
        _ (right_mem_Icc.mpr ht)
      obtain ⟨w, hw, hw'⟩ := localSol _ _ hu
      obtain ⟨p, hp, hsol⟩ := join_solutions h hw' ht (by linarith) hw.symm
      rw [Nat.cast_succ, add_mul, one_mul]
      exact ⟨p, hp.trans hy, hsol⟩
  obtain ⟨n, hn⟩ := exists_nat_gt (T / τ)
  have hsub := Icc_subset_Icc (le_refl (0 : ℝ)) ((div_lt_iff₀ hτ).mp hn).le
  obtain ⟨y, hy, h⟩ := allN n
  exact ⟨y, hy, fun t ht => (h t (hsub ht)).mono hsub⟩

theorem flow_agrees (hl : LipschitzOnWith K v (closedBall z r)) (hi : Inward v z r m)
    (hm : 0 < m) (hx : x ∈ ball z r) {w : ℝ → E} (hy : y 0 = x) (hw : w 0 = x)
    (h : Solves v y 0 a) (g : Solves v w 0 b) {t : ℝ} (ht : 0 ≤ t)
    (ha : t ≤ a) (hb : t ≤ b) : y t = w t := by
  have hr := dist_nonneg.trans_lt (mem_ball.mp hx)
  have hmem := trap h hi hm hr le_rfl (hy.symm ▸ ball_subset_closedBall hx : y 0 ∈ closedBall z r)
  have gmem := trap g hi hm hr le_rfl (hw.symm ▸ ball_subset_closedBall hx : w 0 ∈ closedBall z r)
  have ya : Icc (0 : ℝ) t ⊆ Icc 0 a := Icc_subset_Icc le_rfl ha
  have wb : Icc (0 : ℝ) t ⊆ Icc 0 b := Icc_subset_Icc le_rfl hb
  exact ODE_solution_unique_of_mem_Icc_right (v := fun _ => v) (s := fun _ => closedBall z r)
    (fun _ _ => hl) (fun u hu => ((h u (ya hu)).mono ya).continuousWithinAt)
    (fun _ hu => h.right ⟨hu.1, hu.2.trans_le ha⟩)
    (fun u hu => hmem u (ya (Ico_subset_Icc_self hu)))
    (fun u hu => ((g u (wb hu)).mono wb).continuousWithinAt)
    (fun _ hu => g.right ⟨hu.1, hu.2.trans_le hb⟩)
    (fun u hu => gmem u (wb (Ico_subset_Icc_self hu))) (hy.trans hw.symm) (right_mem_Icc.mpr ht)

def Forward (v : E → E) (x : E) (y : ℝ → E) : Prop :=
  y 0 = x ∧ ∀ t ∈ Ici (0 : ℝ), HasDerivWithinAt y (v (y t)) (Ici 0) t

theorem Forward.seg (h : Forward v x y) (T : ℝ) : Solves v y 0 T :=
  fun t ht => (h.2 t ht.1).mono Icc_subset_Ici_self

theorem global_flow [CompleteSpace E] (hl : LipschitzOnWith K v (closedBall z r))
    (hz : v z = 0) (hi : Inward v z r m) (hm : 0 < m) (hx : x ∈ ball z r) :
    ∃ y, Forward v x y ∧ ∀ w, Forward v x w → EqOn w y (Ici 0) := by
  choose p hp hsol using finite_flow hl hz hi hm hx
  let u (t : ℝ) := p (t + 1) t
  have h : Forward v x u := by
    refine ⟨hp _, fun t ht => ?_⟩
    have ht' : 0 ≤ t := ht
    have hloc : Icc (0 : ℝ) (t + 1) ∈ 𝓝[Ici (0 : ℝ)] t := by
      filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds
        (Iic_mem_nhds (show t < t + 1 by linarith))] with s hs hst using ⟨hs, hst⟩
    apply ((hsol (t + 1) t ⟨ht', by linarith⟩).mono_of_mem_nhdsWithin hloc).congr_of_eventuallyEq (f₁ := u) _ rfl
    filter_upwards [hloc] with s hs
    exact flow_agrees hl hi hm hx (hp (s + 1)) (hp (t + 1)) (hsol _) (hsol _) hs.1 (by linarith) hs.2
  exact ⟨u, h, fun w hw t ht =>
    flow_agrees hl hi hm hx hw.1 h.1 (hw.seg t) (h.seg t) ht le_rfl le_rfl⟩

theorem forward_limit (hi : Inward v z r m) (hm : 0 < m) (hx : x ∈ ball z r)
    (h : Forward v x y) :
    (∀ t ≥ 0, dist (y t) z ≤ Real.exp (-(m * t)) * dist x z) ∧ Tendsto y atTop (𝓝 z) := by
  have hr := dist_nonneg.trans_lt (mem_ball.mp hx)
  have hest (t : ℝ) (ht : 0 ≤ t) : dist (y t) z ≤ Real.exp (-(m * t)) * dist x z := by
    have hmem := trap (h.seg t) hi hm hr le_rfl
      (by rw [h.1]; exact ball_subset_closedBall hx)
    have hdec := decay (h.seg t) hi hmem ht
    rw [h.1, mul_zero, Real.exp_zero, one_mul] at hdec
    rw [dist_eq_norm, dist_eq_norm]
    apply le_of_sq_le_sq _ (by positivity)
    rw [mul_pow, ← Real.exp_natCast_mul, show (↑(2 : ℕ) : ℝ) * -(m * t) = -(2 * m * t) by push_cast; ring,
      Real.exp_neg, inv_mul_eq_div, le_div_iff₀ (Real.exp_pos _), mul_comm]
    exact hdec
  refine ⟨hest, tendsto_iff_dist_tendsto_zero.mpr ?_⟩
  have he := Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hm)
  apply squeeze_zero' (Eventually.of_forall fun _ => dist_nonneg)
    (eventually_ge_atTop (0 : ℝ) |>.mono fun t ht => hest t ht)
  simpa [Function.comp_def, mul_comm] using he.mul_const (dist x z)

theorem flow_basin [CompleteSpace E] {f : E → E} {A : E →L[ℝ] E} {δ μ : ℝ}
    (hn : Near f A z r δ) (hz : f z = 0) (hδ : 0 ≤ δ) (hlt : δ < μ)
    (hμ : ∀ u, μ * ‖u‖ ^ 2 ≤ ⟪u, A u⟫) (hx : x ∈ ball z r) :
    ∃ y, Forward (fun u => -f u) x y ∧
      (∀ w, Forward (fun u => -f u) x w → EqOn w y (Ici 0)) ∧
      (∀ t ≥ 0, dist (y t) z ≤ Real.exp (-((μ - δ) * t)) * dist x z) ∧
      Tendsto y atTop (𝓝 z) := by
  have hi := hn.inward (dist_nonneg.trans (mem_ball.mp hx).le) hz hμ
  have hl : LipschitzOnWith (⟨‖A‖ + δ, by positivity⟩ : ℝ≥0) (fun u => -f u) (closedBall z r) :=
    LipschitzOnWith.of_dist_le_mul fun u hu w hw => by
      rw [dist_neg_neg]
      exact hn.lip hu hw
  obtain ⟨y, hy, hu⟩ := global_flow hl (by simp [hz]) hi (sub_pos.mpr hlt) hx
  exact ⟨y, hy, hu, forward_limit hi (sub_pos.mpr hlt) hx hy⟩

end Flow

section Certificates

variable {A : E →L[ℝ] E} {f : E → E} {F : E → E → E} {c x : E}
variable {μ M η R r Lh Lg : ℝ} {H Γ : E → E →L[ℝ] E}

theorem teacher_flow [CompleteSpace E] (hR : 0 < R) (hμ : 0 < μ)
    (hl : 0 ≤ Lh) (hg : 0 ≤ Lg) (hz : f c = 0)
    (hA : ∀ v, μ * ‖v‖ ^ 2 ≤ ⟪v, A v⟫)
    (hd : ∀ x ∈ closedBall c R, HasFDerivAt f (H x + Γ x) x)
    (hH : ∀ x ∈ closedBall c R, ‖H x - A‖ ≤ Lh * dist x c)
    (hΓ : ∀ x ∈ closedBall c R, ‖Γ x‖ ≤ Lg * dist x c)
    (hx : x ∈ ball c (radius R μ (Lh + Lg))) :
    ∃ y, Forward (fun u => -f u) x y ∧
      (∀ w, Forward (fun u => -f u) x w → EqOn w y (Ici 0)) ∧
      (∀ t ≥ 0, dist (y t) c ≤ Real.exp (-(μ / 2 * t)) * dist x c) ∧
      Tendsto y atTop (𝓝 c) := by
  obtain ⟨hr, hrR, hk⟩ := radius_spec hR hμ (add_nonneg hl hg)
  have hn := online_near (γ := 0) hrR hl hg hd hH (by simpa using hΓ)
  obtain ⟨y, hy, hu, he, ht⟩ := flow_basin hn hz (by positivity) (by linarith) hA hx
  refine ⟨y, hy, hu, fun t ht => (he t ht).trans ?_, ht⟩
  exact mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr
    (neg_le_neg (mul_le_mul_of_nonneg_right (by linarith) ht))) dist_nonneg

def margin (μ M η : ℝ) := (1 - factor μ M η) / η

theorem discrete_radius (hR : 0 < R) (hμ : 0 < μ) (hM : μ ≤ M)
    (hη : 0 < η) (he : η * M < 2) {K : ℝ} (hK : 0 ≤ K) :
    let r := radius R (margin μ M η) K
    0 < r ∧ r ≤ R ∧ 0 ≤ factor μ M η + η * (K * r) ∧ factor μ M η + η * (K * r) < 1 := by
  obtain ⟨hq, hq1⟩ := factor_spec hμ hM hη he
  have hb : 0 < margin μ M η := div_pos (sub_pos.mpr hq1) hη
  obtain ⟨hr, hrR, hk⟩ := radius_spec hR hb hK
  refine ⟨hr, hrR, by positivity, ?_⟩
  have h := mul_le_mul_of_nonneg_left hk hη.le
  rw [← mul_div_assoc, margin, mul_div_cancel₀ _ hη.ne'] at h
  unfold margin
  linarith

theorem teacher_step (hR : 0 < R) (hμ : 0 < μ) (hM : μ ≤ M)
    (hη : 0 < η) (he : η * M < 2) (hl : 0 ≤ Lh) (hg : 0 ≤ Lg) (hz : f c = 0)
    (hs : A.IsSymmetric) (hlo : ∀ v, μ * ‖v‖ ^ 2 ≤ ⟪v, A v⟫)
    (hhi : ∀ v, ⟪v, A v⟫ ≤ M * ‖v‖ ^ 2)
    (hd : ∀ x ∈ closedBall c R, HasFDerivAt f (H x + Γ x) x)
    (hH : ∀ x ∈ closedBall c R, ‖H x - A‖ ≤ Lh * dist x c)
    (hΓ : ∀ x ∈ closedBall c R, ‖Γ x‖ ≤ Lg * dist x c) :
    let r := radius R (margin μ M η) (Lh + Lg)
    0 < r ∧ Basin (step η f) (closedBall c r) c (factor μ M η + η * ((Lh + Lg) * r)) := by
  obtain ⟨hr, hrR, ha, hlt⟩ := discrete_radius hR hμ hM hη he (add_nonneg hl hg)
  have hn := online_near (γ := 0) hrR hl hg hd hH (by simpa using hΓ)
  rw [zero_add] at hn
  exact ⟨hr, one_step hn hz hη.le (spectral_bound hs hη.le hlo hhi) hr.le ha hlt⟩

/-- On the product ball the two distances enter via their maximum. No score bound needed. -/
theorem teacher_blocks {B : E → E → E →L[ℝ] E}
    (hR : 0 < R) (hμ : 0 < μ) (hM : μ ≤ M) (hη : 0 < η) (he : η * M < 2)
    (hl : 0 ≤ Lh) (hz : ∀ x, F x c = 0) (hs : A.IsSymmetric)
    (hlo : ∀ v, μ * ‖v‖ ^ 2 ≤ ⟪v, A v⟫) (hhi : ∀ v, ⟪v, A v⟫ ≤ M * ‖v‖ ^ 2)
    (hd : ∀ x ∈ closedBall c R, ∀ y ∈ closedBall c R, HasFDerivAt (F x) (B x y) y)
    (hB : ∀ x ∈ closedBall c R, ∀ y ∈ closedBall c R,
      ‖B x y - A‖ ≤ Lh * max (dist x c) (dist y c)) {S : ℕ} (hS : 0 < S) :
    let r := radius R (margin μ M η) Lh
    0 < r ∧ Basin (block η F S) (closedBall c r) c ((factor μ M η + η * (Lh * r)) ^ S) := by
  obtain ⟨hr, hrR, ha, hlt⟩ := discrete_radius hR hμ hM hη he hl
  have sub := closedBall_subset_closedBall (x := c) hrR
  refine ⟨hr, matched_reuse hz ?_ hη.le (spectral_bound hs hη.le hlo hhi) hr.le ha hlt hS⟩
  intro u hu
  apply near_of_derivative (fun w hw => hd u (sub hu) w (sub hw))
  exact fun w hw => (hB u (sub hu) w (sub hw)).trans (mul_le_mul_of_nonneg_left
    (max_le (mem_closedBall.mp hu) (mem_closedBall.mp hw)) hl)

theorem moderate_step (hη : 0 < η) (hM : μ ≤ M) (he : η * (μ + M) ≤ 2) :
    factor μ M η = 1 - η * μ := by
  have h : 0 ≤ 1 - η * μ := by nlinarith
  unfold factor
  rw [abs_of_nonneg h, max_eq_left]
  rw [abs_le]
  constructor <;> nlinarith

theorem residual_survival [CompleteSpace E] {δ : ℝ}
    (hn : Near f A c r δ) (hδ : 0 ≤ δ) (hlt : δ < μ) (hr : 0 < r)
    (hM : μ ≤ M) (hη : 0 < η) (he : η * (μ + M) ≤ 2)
    (hs : A.IsSymmetric) (hlo : ∀ v, μ * ‖v‖ ^ 2 ≤ ⟪v, A v⟫)
    (hhi : ∀ v, ⟪v, A v⟫ ≤ M * ‖v‖ ^ 2) (hb : ‖f c‖ < (μ - δ) * r) :
    ∃ z ∈ ball c r, f z = 0 ∧ dist z c ≤ ‖f c‖ / (μ - δ) ∧
      (∀ y ∈ closedBall c r, f y = 0 → y = z) ∧
      Basin (step η f) (closedBall c r) z (1 - η * (μ - δ)) := by
  have hq := spectral_bound hs hη.le hlo hhi
  rw [moderate_step hη hM he] at hq
  have ha := add_nonneg ((norm_nonneg _).trans hq) (mul_nonneg hη.le hδ)
  have hsmall : η * ‖f c‖ < (1 - (1 - η * μ + η * δ)) * r := by
    linarith [mul_lt_mul_of_pos_left hb hη]
  have h := survival hn hη hq hr ha (by nlinarith) hsmall
  rwa [show 1 - η * μ + η * δ = 1 - η * (μ - δ) by ring, sub_sub_cancel,
    mul_div_mul_left _ _ hη.ne'] at h

theorem Near.recenter {δ : ℝ} {z : E} (hn : Near f A c r δ) :
    Near f A z (r - dist z c) δ := by
  have incl : closedBall z (r - dist z c) ⊆ closedBall c r := fun u hu =>
    mem_closedBall.mpr ((dist_triangle u z c).trans
      (by linarith [mem_closedBall.mp hu]))
  exact fun u hu w hw => hn u (incl hu) w (incl hw)

theorem residual_blocks {δ a : ℝ} {z : E}
    (ho : Near (fun u => F u u) A c r δ) (hf : ∀ u ∈ closedBall c r, Near (F u) A c r a)
    (hz : z ∈ ball c r) (h0 : F z z = 0) (ha : 0 ≤ a) (hδ : 0 ≤ δ)
    (hsmall : δ + 2 * a < μ) (hM : μ ≤ M) (hη : 0 < η) (he : η * (μ + M) ≤ 2)
    (hs : A.IsSymmetric) (hlo : ∀ v, μ * ‖v‖ ^ 2 ≤ ⟪v, A v⟫)
    (hhi : ∀ v, ⟪v, A v⟫ ≤ M * ‖v‖ ^ 2) {S : ℕ} (hS : 0 < S) :
    0 < r - dist z c ∧ Basin (block η F S) (closedBall z (r - dist z c)) z
      (1 - η * (μ - (δ + 2 * a))) := by
  have hq := spectral_bound hs hη.le hlo hhi
  rw [moderate_step hη hM he] at hq
  have hpos := sub_pos.mpr (mem_ball.mp hz)
  have incl : closedBall z (r - dist z c) ⊆ closedBall c r := fun u hu =>
    mem_closedBall.mpr ((dist_triangle u z c).trans (by linarith [mem_closedBall.mp hu]))
  have hn := add_nonneg ((norm_nonneg _).trans hq) (mul_nonneg hη.le ha)
  rw [show 1 - η * (μ - (δ + 2 * a)) = 1 - η * μ + η * a + η * (δ + a) by ring]
  exact ⟨hpos, shifted_reuse h0 (fun u hu => (hf u (incl hu)).recenter)
    (fun _ hu => frozen_bias ho hf (ball_subset_closedBall hz) h0 (incl hu))
    hη.le hq hpos.le hn (add_nonneg hn (by positivity)) (by nlinarith) hS⟩

end Certificates

section Projection

/-- Bernoulli forward KL, with the teacher argument first. -/
def bern (t y : ℝ) := t * (Real.log t - Real.log y) +
  (1 - t) * (Real.log (1 - t) - Real.log (1 - y))

def grad (t y : ℝ) := (y - t) / (y * (1 - y))

theorem bern_derivative (t : ℝ) {y : ℝ} (hy : y ∈ Ioo (0 : ℝ) 1) :
    HasDerivAt (bern t) (grad t y) y := by
  have h0 := hy.1.ne'
  have h1 := (sub_pos.mpr hy.2).ne'
  have h := hasDerivAt_id' y
  have d := (((h.log h0).const_sub (Real.log t)).const_mul t).add
    (((((h.const_sub 1).log h1).const_sub (Real.log (1 - t)))).const_mul (1 - t))
  convert d using 1 <;> try rfl
  unfold grad
  field_simp
  ring

/-- A stationary residual can even vanish pointwise in a parameter-blind model. -/
theorem flat_student :
    (∀ x : ℝ, (fun _ : ℝ => (1 : ℝ) / 4) x ≠ 3 / 4) ∧
    ∀ x : ℝ, HasDerivAt (fun _ : ℝ => bern (3 / 4) (1 / 4)) 0 x :=
  ⟨by norm_num, fun x => hasDerivAt_const x _⟩

/-- Equal routing with incompatible last-token targets. -/
theorem cancellation :
    grad (1 / 4) (1 / 2) ≠ 0 ∧ grad (3 / 4) (1 / 2) ≠ 0 ∧
    (grad (1 / 4) (1 / 2) + grad (3 / 4) (1 / 2)) / 2 = 0 ∧
    HasDerivAt (fun _ : ℝ => (1 : ℝ) / 2) 0 (1 / 2) := by
  refine ⟨?_, ?_, ?_, hasDerivAt_const _ _⟩ <;> norm_num [grad]

/-- A root token routes all fifteen suffix tokens. Every student conditional uses y. -/
def risk (w y : ℝ) :=
  (bern (15 / 16) y + 15 * (w * bern (193 / 240) y + (1 - w) * bern (1 / 240) y)) / 16

def target (w : ℝ) := 1 / 16 + 3 / 4 * w

def drift (w y : ℝ) := grad (target w) y

theorem risk_derivative (w : ℝ) {y : ℝ} (hy : y ∈ Ioo (0 : ℝ) 1) :
    HasDerivAt (risk w) (drift w y) y := by
  have d := ((bern_derivative (15 / 16) hy).add
    ((((bern_derivative (193 / 240) hy).const_mul w).add
      ((bern_derivative (1 / 240) hy).const_mul (1 - w))).const_mul 15)).div_const 16
  convert d using 1 <;> try rfl
  unfold drift grad target
  ring

theorem minimal_of_grad {f : ℝ → ℝ} {t y : ℝ}
    (hdiff : ∀ u ∈ Ioo (0 : ℝ) 1, HasDerivAt f (grad t u) u)
    (hw : t ∈ Ioo (0 : ℝ) 1) (hy : y ∈ Ioo (0 : ℝ) 1) (hne : y ≠ t) :
    f t < f y := by
  have aux {a b : ℝ} (ha : 0 < a) (hb : b < 1) (hab : a < b) :
      ∃ u ∈ Ioo a b, (f b - f a) = grad t u * (b - a) := by
    obtain ⟨u, hu, he⟩ := exists_hasDerivAt_eq_slope (f) (grad t) hab
      (fun p hp => (hdiff p ⟨ha.trans_le hp.1, hp.2.trans_lt hb⟩).continuousAt.continuousWithinAt)
      (fun p hp => hdiff p ⟨ha.trans hp.1, hp.2.trans hb⟩)
    exact ⟨u, hu, ((eq_div_iff (sub_pos.mpr hab).ne').mp he).symm⟩
  rcases hne.lt_or_gt with lt | gt
  · obtain ⟨u, hu, he⟩ := aux hy.1 hw.2 lt
    have hd : grad t u < 0 := div_neg_of_neg_of_pos (sub_neg.mpr hu.2)
      (mul_pos (hy.1.trans hu.1) (sub_pos.mpr (hu.2.trans hw.2)))
    linarith [mul_neg_of_neg_of_pos hd (sub_pos.mpr lt)]
  · obtain ⟨u, hu, he⟩ := aux hw.1 hy.2 gt
    have hd : 0 < grad t u := div_pos (sub_pos.mpr hu.1)
      (mul_pos (hw.1.trans hu.1) (sub_pos.mpr (hu.2.trans hy.2)))
    linarith [mul_pos hd (sub_pos.mpr gt)]

theorem risk_minimal {w y : ℝ} (hw : target w ∈ Ioo (0 : ℝ) 1)
    (hy : y ∈ Ioo (0 : ℝ) 1) (hne : y ≠ target w) :
    risk w (target w) < risk w y := by
  exact minimal_of_grad (fun _ h => risk_derivative w h) hw hy hne

def twoTargets (x : ℝ) := (bern (1 / 4) x + bern (3 / 4) x) / 2

theorem twoTargets_gradient {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) :
    HasDerivAt twoTargets (grad (1 / 2) x) x := by
  have d := ((bern_derivative (1 / 4) hx).add (bern_derivative (3 / 4) hx)).div_const 2
  convert d using 1 <;> try rfl
  unfold grad
  ring

theorem cancellation_minimum {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) (hne : x ≠ 1 / 2) :
    twoTargets (1 / 2) < twoTargets x :=
  minimal_of_grad (fun _ h => twoTargets_gradient h) (by norm_num) hx hne

def projection : ℝ := 49 / 64
def low : ℝ := 1 / 4

theorem offline_unique {y : ℝ} (hy : y ∈ Ioo (0 : ℝ) 1) (hne : y ≠ projection) :
    risk (15 / 16) projection < risk (15 / 16) y := by
  have he : projection = target (15 / 16) := by norm_num [projection, target]
  rw [he] at hne ⊢
  exact risk_minimal (by norm_num [target]) hy hne

theorem projection_facts :
    drift (15 / 16) projection = 0 ∧ projection ≠ 15 / 16 ∧
    grad (193 / 240) projection < 0 ∧ 0 < grad (1 / 240) projection ∧
    0 < drift projection projection ∧ projection - low = 33 / 64 ∧
    risk (15 / 16) projection < risk (15 / 16) low := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, offline_unique (by norm_num [low]) (by norm_num [low, projection])⟩ <;>
    norm_num [projection, low, drift, grad, target]

theorem projection_feedback :
    HasDerivAt (fun w => drift w projection)
      (-(3 / 4) / (projection * (1 - projection))) projection ∧
    HasDerivAt (drift (15 / 16)) (1 / (projection * (1 - projection))) projection := by
  constructor
  · have d := (((hasDerivAt_id' projection).const_mul (3 / 4)).const_add (1 / 16)).const_sub projection
    simpa [drift, grad, target] using d.div_const (projection * (1 - projection))
  · have h := hasDerivAt_id' projection
    have d := (h.sub_const (target (15 / 16))).div (h.mul (h.const_sub 1))
      (by norm_num [projection])
    convert d using 1 <;> try rfl
    norm_num [projection, target, Pi.mul_apply]

theorem only_root {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) : drift x x = 0 ↔ x = low := by
  have hd := mul_pos hx.1 (sub_pos.mpr hx.2)
  unfold drift grad target low
  rw [div_eq_zero_iff, or_iff_left hd.ne']
  constructor <;> intro <;> linarith

def region := Icc (1 / 16 : ℝ) (15 / 16)
def weight (y : ℝ) := 1 / (32 * (y * (1 - y)))

theorem mix_identity (x y : ℝ) :
    step (1 / 32) (drift x) y = (1 - weight y) * y + weight y * target x := by
  simp only [step, drift, grad, target, weight, smul_eq_mul, div_eq_mul_inv, mul_inv_rev]
  ring

theorem weight_range {y : ℝ} (hy : y ∈ region) : weight y ∈ Icc (1 / 8 : ℝ) (8 / 15) := by
  have h : 15 / 256 ≤ y * (1 - y) := by nlinarith [hy.1, hy.2]
  have hpos : 0 < 32 * (y * (1 - y)) := by linarith
  exact ⟨(le_div_iff₀ hpos).mpr (by nlinarith [sq_nonneg (y - 1 / 2)]),
    (div_le_iff₀ hpos).mpr (by linarith)⟩

theorem inner_mix {x y : ℝ} (hx : x ∈ region) (hy : y ∈ region)
    (he : dist y low ≤ dist x low) :
    step (1 / 32) (drift x) y ∈ region ∧
      dist (step (1 / 32) (drift x) y) low ≤ 31 / 32 * dist x low := by
  have hw := weight_range hy
  have hw0 : 0 ≤ weight y := by linarith [hw.1]
  have hw1 : 0 ≤ 1 - weight y := by linarith [hw.2]
  have ht : target x ∈ region := by
    unfold target
    constructor <;> linarith [hx.1, hx.2]
  rw [mix_identity]
  constructor
  · exact convex_Icc _ _ hy ht hw1 hw0 (by ring)
  · rw [Real.dist_eq, show (1 - weight y) * y + weight y * target x - low =
        (1 - weight y) * (y - low) + weight y * (3 / 4 * (x - low)) by unfold low target; ring]
    apply (abs_add_le _ _).trans
    rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg hw1, abs_of_nonneg hw0,
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 4), ← Real.dist_eq, ← Real.dist_eq]
    linarith [mul_le_mul_of_nonneg_left he hw1, mul_le_mul_of_nonneg_right hw.1
      (dist_nonneg (x := x) (y := low))]

theorem collapse {S : ℕ} (hS : 0 < S) :
    Basin (block (1 / 32) drift S) region low (31 / 32) := by
  have h0 : step (1 / 32) (drift low) low = low := by
    norm_num [low, step, drift, grad, target]
  refine geometric (Function.IsFixedPt.iterate h0 S) (by norm_num) (by norm_num) ?_
  intro x hx
  let T := step (1 / 32) (drift x)
  have stay (n : ℕ) : T^[n] x ∈ region ∧ dist (T^[n] x) low ≤ dist x low := by
    induction n with
    | zero => exact ⟨hx, le_rfl⟩
    | succ n ih =>
      rw [Function.iterate_succ_apply']
      have h := inner_mix hx ih.1 ih.2
      exact ⟨h.1, h.2.trans (mul_le_of_le_one_left dist_nonneg (by norm_num))⟩
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hS.ne'
  unfold block
  rw [Function.iterate_succ_apply']
  exact inner_mix hx (stay n).1 (stay n).2

theorem leave_projection {S : ℕ} (hS : 0 < S) :
    block (1 / 32) drift S projection < projection ∧
    Tendsto (fun n : ℕ => (block (1 / 32) drift S)^[n] projection) atTop (𝓝 low) ∧
    (∀ y ∈ region, block (1 / 32) drift S y = y → y = low) := by
  have h := (collapse hS).2.2.2
  have hp := h projection (by norm_num [projection, region])
  refine ⟨?_, hp.2, ?_⟩
  · have he := (hp.1 1).2
    rw [Function.iterate_one, pow_one, Real.dist_eq, Real.dist_eq] at he
    norm_num [projection, low, abs_le] at he
    unfold projection
    linarith
  · intro y hy he
    have hc := (h y hy).2
    have hfix (n : ℕ) : (block (1 / 32) drift S)^[n] y = y :=
      Function.IsFixedPt.iterate he n
    simp only [hfix] at hc
    exact tendsto_nhds_unique tendsto_const_nhds hc

end Projection

section ScalarTest

/-- A two-sided attracting fixed point on a specified open interval. -/
def Attracts (T : ℝ → ℝ) (l z u : ℝ) : Prop :=
  T z = z ∧ ∀ x ∈ Ioo l u, Tendsto (fun n : ℕ => T^[n] x) atTop (𝓝 z)

variable {T : ℝ → ℝ} {l z u : ℝ}

theorem left_drift (hm : MonotoneOn T (Icc l u)) (hc : ContinuousOn T (Icc l u))
    (hfix : T z = z) (hz : z ∈ Ioo l u) (hd : ∀ x ∈ Ioo l z, x < T x)
    {x : ℝ} (hx : x ∈ Ioo l z) :
    Tendsto (fun n : ℕ => T^[n] x) atTop (𝓝 z) := by
  have sub : Icc x z ⊆ Icc l u := Icc_subset_Icc hx.1.le hz.2.le
  have step' (y) (hy : y ∈ Icc x z) : y ≤ T y ∧ T y ≤ z := by
    constructor
    · rcases hy.2.eq_or_lt with rfl | hlt
      · exact hfix.ge
      · exact (hd _ ⟨hx.1.trans_le hy.1, hlt⟩).le
    · exact (hm (sub hy) (Ioo_subset_Icc_self hz) hy.2).trans hfix.le
  have stay (n : ℕ) : T^[n] x ∈ Icc x z := by
    induction n with
    | zero => exact ⟨le_rfl, hx.2.le⟩
    | succ n ih =>
      rw [Function.iterate_succ_apply']
      exact ⟨ih.1.trans (step' _ ih).1, (step' _ ih).2⟩
  have mono : Monotone (fun n : ℕ => T^[n] x) := monotone_nat_of_le_succ fun n => by
    rw [Function.iterate_succ_apply']
    exact (step' _ (stay n)).1
  have hlim := tendsto_atTop_ciSup mono ⟨z, by rintro _ ⟨n, rfl⟩; exact (stay n).2⟩
  have hmem := isClosed_Icc.mem_of_tendsto hlim (Eventually.of_forall stay)
  have he := (hc _ (sub hmem)).tendsto.comp
    (tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ hlim
      (Eventually.of_forall fun n => sub (stay n)))
  have he' := hlim.comp (tendsto_add_atTop_nat 1)
  simp only [Function.comp_def, Function.iterate_succ_apply'] at he he'
  have hf := tendsto_nhds_unique he he'
  have eq : (⨆ n : ℕ, T^[n] x) = z := by
    exact hmem.2.eq_or_lt.resolve_right fun hlt =>
      (hd _ ⟨hx.1.trans_le hmem.1, hlt⟩).ne hf.symm
  rwa [eq] at hlim

theorem right_drift (hm : MonotoneOn T (Icc l u)) (hc : ContinuousOn T (Icc l u))
    (hfix : T z = z) (hz : z ∈ Ioo l u) (hd : ∀ x ∈ Ioo z u, T x < x)
    {x : ℝ} (hx : x ∈ Ioo z u) :
    Tendsto (fun n : ℕ => T^[n] x) atTop (𝓝 z) := by
  let U := fun t => -T (-t)
  have sub : MapsTo (fun t => -t) (Icc (-u) (-l)) (Icc l u) := by
    intro t ht
    constructor <;> dsimp <;> linarith [ht.1, ht.2]
  have hm' : MonotoneOn U (Icc (-u) (-l)) := fun _ ha _ hb hab =>
    neg_le_neg (hm (sub hb) (sub ha) (neg_le_neg hab))
  have hc' : ContinuousOn U (Icc (-u) (-l)) := (hc.comp continuous_neg.continuousOn sub).neg
  have hd' : ∀ a ∈ Ioo (-u) (-z), a < U a := by
    intro a ha
    unfold U
    linarith [hd (-a) ⟨by linarith [ha.2], by linarith [ha.1]⟩]
  have h := left_drift hm' hc' (z := -z) (x := -x) (by simp [U, hfix])
    ⟨neg_lt_neg hz.2, neg_lt_neg hz.1⟩ hd' ⟨neg_lt_neg hx.2, neg_lt_neg hx.1⟩
  have he (n : ℕ) : U^[n] (-x) = -(T^[n] x) := by
    induction n with
    | zero => rfl
    | succ n ih => rw [Function.iterate_succ_apply', ih, Function.iterate_succ_apply']; simp [U]
  simpa only [he, neg_neg] using h.neg

/-- Exact two-sided test. Monotonicity prevents overshoot and cyclic returns. -/
theorem attracts_iff (hm : MonotoneOn T (Icc l u)) (hc : ContinuousOn T (Icc l u))
    (hs : MapsTo T (Icc l u) (Icc l u)) (hz : z ∈ Ioo l u) :
    Attracts T l z u ↔ T z = z ∧ (∀ x ∈ Ioo l z, x < T x) ∧ (∀ x ∈ Ioo z u, T x < x) := by
  constructor
  · rintro ⟨hfix, hlim⟩
    refine ⟨hfix, fun x hx => ?_, fun x hx => ?_⟩
    · have ha : x ∈ Ioo l u := ⟨hx.1, hx.2.trans hz.2⟩
      by_contra! he
      have hle (n : ℕ) : T^[n] x ≤ x := by
        induction n with
        | zero => exact le_rfl
        | succ n ih =>
          rw [Function.iterate_succ_apply']
          exact (hm (hs.iterate n (Ioo_subset_Icc_self ha)) (Ioo_subset_Icc_self ha) ih).trans he
      exact hx.2.not_ge (le_of_tendsto (hlim x ha) (Eventually.of_forall hle))
    · have ha : x ∈ Ioo l u := ⟨hz.1.trans hx.1, hx.2⟩
      by_contra! he
      have hle (n : ℕ) : x ≤ T^[n] x := by
        induction n with
        | zero => exact le_rfl
        | succ n ih =>
          rw [Function.iterate_succ_apply']
          exact he.trans (hm (Ioo_subset_Icc_self ha) (hs.iterate n (Ioo_subset_Icc_self ha)) ih)
      exact hx.1.not_ge (ge_of_tendsto (hlim x ha) (Eventually.of_forall hle))
  · rintro ⟨hfix, hleft, hright⟩
    refine ⟨hfix, fun x hx => ?_⟩
    rcases lt_trichotomy x z with lt | rfl | gt
    · exact left_drift hm hc hfix hz hleft ⟨hx.1, lt⟩
    · have he (n : ℕ) : T^[n] x = x := Function.IsFixedPt.iterate hfix n
      simp only [he]
      exact tendsto_const_nhds
    · exact right_drift hm hc hfix hz hright ⟨gt, hx.2⟩

theorem intervening_root {a b : ℝ} (hab : a < b) (hc : ContinuousOn T (Icc a b))
    (ha : T a < a) (hb : b < T b) : ∃ t ∈ Ioo a b, T t = t := by
  obtain ⟨t, ht, he⟩ := intermediate_value_Icc hab.le (hc.sub continuousOn_id)
    (show (0 : ℝ) ∈ Icc (T a - a) (T b - b) from
      ⟨(sub_neg.mpr ha).le, (sub_pos.mpr hb).le⟩)
  change T t - t = 0 at he
  have h := sub_eq_zero.mp he
  refine ⟨t, ⟨ht.1.lt_of_ne ?_, ht.2.lt_of_ne ?_⟩, h⟩ <;> rintro rfl <;> linarith

end ScalarTest

/-- The boundary learning rate already fails for a realizable Bernoulli. -/
theorem boundary_step {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) :
    HasDerivAt (grad (1 / 2)) 4 (1 / 2) ∧
    dist x (1 / 2) ≤ dist (step (1 / 2) (grad (1 / 2)) x) (1 / 2) := by
  constructor
  · have h := hasDerivAt_id' ((1 : ℝ) / 2)
    have d := (h.sub_const (1 / 2)).div (h.mul (h.const_sub 1)) (by norm_num)
    convert d using 1 <;> first | rfl | norm_num [Pi.mul_apply]
  · rw [Real.dist_eq, Real.dist_eq,
      show step (1 / 2) (grad (1 / 2)) x - 1 / 2 =
        (1 - (1 / 2) / (x * (1 - x))) * (x - 1 / 2) by
          simp only [step, grad, smul_eq_mul, div_eq_mul_inv]; ring, abs_mul]
    apply le_mul_of_one_le_left (abs_nonneg _)
    have h : 2 ≤ (1 / 2) / (x * (1 - x)) := by
      rw [le_div_iff₀ (mul_pos hx.1 (sub_pos.mpr hx.2))]
      nlinarith [sq_nonneg (x - 1 / 2)]
    exact (show 1 ≤ -(1 - (1 / 2) / (x * (1 - x))) by linarith).trans (neg_le_abs _)

/-- Matching minimizes KL even though this boundary step cannot attract. -/
theorem boundary_no_return {x : ℝ} (hx : x ≠ 1 / 2)
    (hvalid : ∀ n : ℕ, (step (1 / 2) (grad (1 / 2)))^[n] x ∈ Ioo (0 : ℝ) 1) :
    ¬ Tendsto (fun n : ℕ => (step (1 / 2) (grad (1 / 2)))^[n] x) atTop (𝓝 (1 / 2)) := by
  intro h
  have hb (n : ℕ) : dist x (1 / 2) ≤ dist ((step (1 / 2) (grad (1 / 2)))^[n] x) (1 / 2) := by
    induction n with
    | zero => exact le_rfl
    | succ n ih =>
      rw [Function.iterate_succ_apply']
      exact ih.trans (boundary_step (hvalid n)).2
  exact hx (dist_le_zero.mp (ge_of_tendsto (tendsto_iff_dist_tendsto_zero.mp h)
    (Eventually.of_forall hb)))

theorem no_nearby_zero {c : E} {f : E → E} {r δ : ℝ} {A : E →L[ℝ] E}
    (hn : Near f A c r δ) (hδ : 0 ≤ δ) (h : (‖A‖ + δ) * r < ‖f c‖) :
    ∀ x ∈ closedBall c r, f x ≠ 0 := by
  intro x hx he
  have h0 := (mem_closedBall.mp hx)
  have hl := hn.lip hx (mem_closedBall_self (dist_nonneg.trans h0))
  rw [he, dist_zero_left] at hl
  exact h.not_ge (hl.trans (mul_le_mul_of_nonneg_left h0 (by positivity)))

theorem drift_down {x : ℝ} (hx : x ∈ region) (h : low < x) {S : ℕ} (hS : 0 < S) :
    low < block (1 / 32) drift S x ∧ block (1 / 32) drift S x < x := by
  let T := step (1 / 32) (drift x)
  have ht : low < target x ∧ target x < x := by
    unfold target low at *
    constructor <;> linarith
  have aux {y : ℝ} (hy : low < y ∧ y ≤ x) : low < T y ∧ T y < x := by
    have hy' : y ∈ region := ⟨by unfold low at hy; linarith [hy.1], hy.2.trans hx.2⟩
    have hw := weight_range hy'
    have hw0 : 0 < weight y := by linarith [hw.1]
    have hw1 : 0 < 1 - weight y := by linarith [hw.2]
    unfold T
    rw [mix_identity]
    constructor
    · linarith [mul_lt_mul_of_pos_left ht.1 hw0, mul_lt_mul_of_pos_left hy.1 hw1]
    · linarith [mul_lt_mul_of_pos_left ht.2 hw0, mul_le_mul_of_nonneg_left hy.2 hw1.le]
  have stay (n : ℕ) : low < T^[n] x ∧ T^[n] x ≤ x := by
    induction n with
    | zero => exact ⟨h, le_rfl⟩
    | succ n ih =>
      rw [Function.iterate_succ_apply']
      exact ⟨(aux ih).1, (aux ih).2.le⟩
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hS.ne'
  unfold block
  rw [Function.iterate_succ_apply']
  exact aux (stay n)

theorem projection_descent {S : ℕ} (hS : 0 < S) :
    StrictAnti (fun n : ℕ => (block (1 / 32) drift S)^[n] projection) := by
  have h := ((collapse hS).2.2.2 projection (by norm_num [region, projection])).1
  have hb (n : ℕ) : low < (block (1 / 32) drift S)^[n] projection := by
    induction n with
    | zero => norm_num [projection, low]
    | succ n ih =>
      rw [Function.iterate_succ_apply']
      exact (drift_down (h n).1 ih hS).1
  apply strictAnti_nat_of_succ_lt
  intro n
  rw [Function.iterate_succ_apply']
  exact (drift_down (h n).1 (hb n) hS).2

/-- Without a quantitative modulus, continuity of the two-argument Hessian suffices
for a positive (unspecified) radius, simultaneously for all positive block lengths. -/
theorem reuse_by_continuity {F : E → E → E} {c : E} {B : E → E → E →L[ℝ] E}
    {η μ M R : ℝ} (hR : 0 < R) (hμ : 0 < μ) (hM : μ ≤ M)
    (hη : 0 < η) (he : η * M < 2) (hz : ∀ x, F x c = 0)
    (hs : (B c c).IsSymmetric) (hlo : ∀ v, μ * ‖v‖ ^ 2 ≤ ⟪v, B c c v⟫)
    (hhi : ∀ v, ⟪v, B c c v⟫ ≤ M * ‖v‖ ^ 2)
    (hd : ∀ x ∈ closedBall c R, ∀ y ∈ closedBall c R, HasFDerivAt (F x) (B x y) y)
    (hc : ContinuousAt (Function.uncurry B) (c, c)) :
    ∃ r > 0, ∃ q : ℝ, ∀ S : ℕ, 0 < S → Basin (block η F S) (closedBall c r) c (q ^ S) := by
  obtain ⟨hq, hq1⟩ := factor_spec hμ hM hη he
  let δ := (1 - factor μ M η) / (2 * η)
  have hδ : 0 < δ := div_pos (sub_pos.mpr hq1) (by positivity)
  obtain ⟨s, hsp, hsc⟩ := Metric.continuousAt_iff.mp hc δ hδ
  let r := min R (s / 2)
  have hr : 0 < r := lt_min hR (half_pos hsp)
  have hrR : r ≤ R := min_le_left _ _
  have hrs : r < s := (min_le_right _ _).trans_lt (half_lt_self hsp)
  have sub := closedBall_subset_closedBall (x := c) hrR
  have hn (u) (hu : u ∈ closedBall c r) : Near (F u) (B c c) c r δ := by
    apply near_of_derivative (fun w hw => hd u (sub hu) w (sub hw))
    intro w hw
    have h : dist (u, w) (c, c) < s := max_lt ((mem_closedBall.mp hu).trans_lt hrs)
      ((mem_closedBall.mp hw).trans_lt hrs)
    simpa only [Function.uncurry_apply_pair, dist_eq_norm] using (hsc h).le
  have ht : factor μ M η + η * δ < 1 := by
    have e : η * δ = (1 - factor μ M η) / 2 := by unfold δ; field_simp
    linarith
  exact ⟨r, hr, _, fun _ hS => matched_reuse hz hn hη.le
    (spectral_bound hs hη.le hlo hhi) hr.le (by positivity) ht hS⟩

end Paper1Theory.TeacherBasin

end

-- Keep the kernel dependency audit reproducible with the build target.
#print axioms Paper1Theory.TeacherBasin.kl_nonneg
#print axioms Paper1Theory.TeacherBasin.matched_gradient
#print axioms Paper1Theory.TeacherBasin.score_identity
#print axioms Paper1Theory.TeacherBasin.online_derivative
#print axioms Paper1Theory.TeacherBasin.frozen_derivative
#print axioms Paper1Theory.TeacherBasin.matched_jacobian
#print axioms Paper1Theory.TeacherBasin.residual_bounds
#print axioms Paper1Theory.TeacherBasin.offline_stationary
#print axioms Paper1Theory.TeacherBasin.curvature_change
#print axioms Paper1Theory.TeacherBasin.near_of_derivative
#print axioms Paper1Theory.TeacherBasin.online_near
#print axioms Paper1Theory.TeacherBasin.Near.coercive
#print axioms Paper1Theory.TeacherBasin.Near.lip
#print axioms Paper1Theory.TeacherBasin.radius_spec
#print axioms Paper1Theory.TeacherBasin.factor_spec
#print axioms Paper1Theory.TeacherBasin.spectral_bound
#print axioms Paper1Theory.TeacherBasin.Near.step_le
#print axioms Paper1Theory.TeacherBasin.geometric
#print axioms Paper1Theory.TeacherBasin.centered
#print axioms Paper1Theory.TeacherBasin.one_step
#print axioms Paper1Theory.TeacherBasin.survival
#print axioms Paper1Theory.TeacherBasin.matched_reuse
#print axioms Paper1Theory.TeacherBasin.frozen_bias
#print axioms Paper1Theory.TeacherBasin.shifted_reuse
#print axioms Paper1Theory.TeacherBasin.Near.inward
#print axioms Paper1Theory.TeacherBasin.Solves.right
#print axioms Paper1Theory.TeacherBasin.trap
#print axioms Paper1Theory.TeacherBasin.decay
#print axioms Paper1Theory.TeacherBasin.join_solutions
#print axioms Paper1Theory.TeacherBasin.finite_flow
#print axioms Paper1Theory.TeacherBasin.flow_agrees
#print axioms Paper1Theory.TeacherBasin.Forward.seg
#print axioms Paper1Theory.TeacherBasin.global_flow
#print axioms Paper1Theory.TeacherBasin.forward_limit
#print axioms Paper1Theory.TeacherBasin.flow_basin
#print axioms Paper1Theory.TeacherBasin.teacher_flow
#print axioms Paper1Theory.TeacherBasin.discrete_radius
#print axioms Paper1Theory.TeacherBasin.teacher_step
#print axioms Paper1Theory.TeacherBasin.teacher_blocks
#print axioms Paper1Theory.TeacherBasin.moderate_step
#print axioms Paper1Theory.TeacherBasin.residual_survival
#print axioms Paper1Theory.TeacherBasin.Near.recenter
#print axioms Paper1Theory.TeacherBasin.residual_blocks
#print axioms Paper1Theory.TeacherBasin.bern_derivative
#print axioms Paper1Theory.TeacherBasin.flat_student
#print axioms Paper1Theory.TeacherBasin.cancellation
#print axioms Paper1Theory.TeacherBasin.risk_derivative
#print axioms Paper1Theory.TeacherBasin.minimal_of_grad
#print axioms Paper1Theory.TeacherBasin.risk_minimal
#print axioms Paper1Theory.TeacherBasin.twoTargets_gradient
#print axioms Paper1Theory.TeacherBasin.cancellation_minimum
#print axioms Paper1Theory.TeacherBasin.offline_unique
#print axioms Paper1Theory.TeacherBasin.projection_facts
#print axioms Paper1Theory.TeacherBasin.projection_feedback
#print axioms Paper1Theory.TeacherBasin.only_root
#print axioms Paper1Theory.TeacherBasin.mix_identity
#print axioms Paper1Theory.TeacherBasin.weight_range
#print axioms Paper1Theory.TeacherBasin.inner_mix
#print axioms Paper1Theory.TeacherBasin.collapse
#print axioms Paper1Theory.TeacherBasin.leave_projection
#print axioms Paper1Theory.TeacherBasin.left_drift
#print axioms Paper1Theory.TeacherBasin.right_drift
#print axioms Paper1Theory.TeacherBasin.attracts_iff
#print axioms Paper1Theory.TeacherBasin.intervening_root
#print axioms Paper1Theory.TeacherBasin.boundary_step
#print axioms Paper1Theory.TeacherBasin.boundary_no_return
#print axioms Paper1Theory.TeacherBasin.no_nearby_zero
#print axioms Paper1Theory.TeacherBasin.drift_down
#print axioms Paper1Theory.TeacherBasin.projection_descent
#print axioms Paper1Theory.TeacherBasin.reuse_by_continuity
