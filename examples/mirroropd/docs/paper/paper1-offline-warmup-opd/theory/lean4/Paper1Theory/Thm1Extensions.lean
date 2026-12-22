module

public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.Convex.SpecificFunctions.Deriv
public import Mathlib.Analysis.Convex.Slope
public import Mathlib.Analysis.Convex.Deriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Dynamics.FixedPoints.Topology
public import Mathlib.Topology.MetricSpace.Contracting
public import Mathlib.Order.FixedPoints
public import Mathlib.Tactic

/-!
# Occupancy feedback, horizon and trapping boxes

Companion to Theorem 1 of routing.tex. The scalar gain is the sharp Lipschitz
constant of the frozen-law response, not a generic smoothness upper bound.
The all-success gate and nested majority have different root diagrams.

For cooperative updates we separate Tarski existence, convergence of the
corners by monotone iteration, and the additional condition for convergence
of every orbit. See the companion report for literature and scope.
-/

@[expose] public section
noncomputable section
namespace Paper1Theory.Thm1Extensions
open Set Filter Topology Function
open scoped NNReal

abbrev unitSeg := Icc (0 : ℝ) 1

def response (a d : ℝ) (m : ℝ → ℝ) (x : ℝ) := a + d * m x

def peak (m : ℝ → ℝ) := sSup (deriv m '' unitSeg)

structure Gate (m : ℝ → ℝ) : Prop where
  mono : MonotoneOn m unitSeg
  zero : m 0 = 0
  one : m 1 = 1
  diff : ∀ x ∈ unitSeg, DifferentiableAt ℝ m x
  smooth : ContinuousOn (deriv m) unitSeg

section Gain
variable {m : ℝ → ℝ} {a d : ℝ}

theorem Gate.selfMap (h : Gate m) (ha : 0 ≤ a) (hd : 0 ≤ d) (had : a + d ≤ 1) :
    MapsTo (response a d m) unitSeg unitSeg := by
  intro x hx
  have lo := h.mono (left_mem_Icc.mpr zero_le_one) hx hx.1
  have hi := h.mono hx (right_mem_Icc.mpr zero_le_one) hx.2
  rw [h.zero] at lo
  rw [h.one] at hi
  exact ⟨add_nonneg ha (mul_nonneg hd lo),
    (add_le_add_right (mul_le_of_le_one_right hd hi) a).trans had⟩

theorem peak_attained (h : Gate m) :
    IsGreatest (deriv m '' unitSeg) (peak m) := by
  obtain ⟨x, hx, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr zero_le_one) h.smooth
  have hg : IsGreatest (deriv m '' unitSeg) (deriv m x) := by
    refine ⟨mem_image_of_mem _ hx, ?_⟩
    rintro _ ⟨y, hy, rfl⟩
    exact hmax hy
  rwa [peak, hg.csSup_eq]

theorem response_deriv (h : Gate m) (a d : ℝ) {x : ℝ} (hx : x ∈ unitSeg) :
    HasDerivAt (response a d m) (d * deriv m x) x :=
  (((h.diff x hx).hasDerivAt.const_mul d).const_add a)

theorem response_peak (h : Gate m) (a : ℝ) (hd : 0 ≤ d) :
    peak (response a d m) = d * peak m := by
  apply IsGreatest.csSup_eq
  obtain ⟨⟨x, hx, he⟩, ub⟩ := peak_attained h
  refine ⟨⟨x, hx, by rw [(response_deriv h a d hx).deriv, he]⟩, ?_⟩
  rintro _ ⟨y, hy, rfl⟩
  rw [(response_deriv h a d hy).deriv]
  exact mul_le_mul_of_nonneg_left (ub (mem_image_of_mem _ hy)) hd

/-- Sharp on the closed interval, including a maximum slope at either endpoint. -/
theorem sharp_gain (h : Gate m) (a : ℝ) (hd : 0 ≤ d) (k : ℝ≥0) :
    LipschitzOnWith k (response a d m) unitSeg ↔ d * peak m ≤ k := by
  obtain ⟨⟨x, hx, he⟩, ub⟩ := peak_attained h
  have hu := uniqueDiffOn_Icc (show (0 : ℝ) < 1 by norm_num)
  constructor
  · intro hl
    have mono : MonotoneOn (fun t => (k : ℝ) * t - response a d m t) unitSeg := by
      intro y hy z hz hyz
      have hdist := hl.dist_le_mul z hz y hy
      rw [Real.dist_eq, Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr hyz)] at hdist
      linarith [le_trans (le_abs_self _) hdist]
    have hh := ((hasDerivAt_id' x).const_mul (k : ℝ)).sub (response_deriv h a d hx)
    have hp := mono.derivWithin_nonneg (x := x)
    erw [hh.hasDerivWithinAt.derivWithin (hu x hx), he] at hp
    linarith
  · intro hk
    apply LipschitzOnWith.of_dist_le_mul
    intro y hy z hz
    rw [dist_eq_norm, dist_eq_norm]
    apply Convex.norm_image_sub_le_of_norm_deriv_le
      (fun t ht => (response_deriv h a d ht).differentiableAt) _ (convex_Icc _ _) hz hy
    intro t ht
    have hp := h.mono.derivWithin_nonneg (x := t)
    rw [(h.diff t ht).hasDerivAt.hasDerivWithinAt.derivWithin (hu t ht)] at hp
    rw [(response_deriv h a d ht).deriv, Real.norm_eq_abs, abs_of_nonneg (mul_nonneg hd hp)]
    exact (mul_le_mul_of_nonneg_left (ub (mem_image_of_mem _ ht)) hd).trans hk

theorem contraction_iff (h : Gate m) (a : ℝ) (hd : 0 ≤ d) :
    (∃ k : ℝ≥0, k < 1 ∧ LipschitzOnWith k (response a d m) unitSeg) ↔ d * peak m < 1 := by
  constructor
  · rintro ⟨k, hk, hl⟩
    exact lt_of_le_of_lt ((sharp_gain h a hd k).mp hl) (NNReal.coe_lt_coe.mpr hk)
  · intro hg
    let k : ℝ≥0 := ⟨max (d * peak m) 0, le_max_right _ _⟩
    exact ⟨k, NNReal.coe_lt_coe.mp (max_lt hg zero_lt_one),
      (sharp_gain h a hd k).mpr (le_max_left _ _)⟩

/-- Banach's theorem on the invariant interval. -/
theorem global_response (h : Gate m) (ha : 0 ≤ a) (hd : 0 ≤ d) (had : a + d ≤ 1)
    (hg : d * peak m < 1) :
    ∃ p ∈ unitSeg, response a d m p = p ∧
      (∀ y ∈ unitSeg, response a d m y = y → y = p) ∧
      ∀ x ∈ unitSeg, Tendsto (fun n => (response a d m)^[n] x) atTop (𝓝 p) := by
  obtain ⟨k, hk, hl⟩ := (contraction_iff h a hd).mpr hg
  have hm := h.selfMap ha hd had
  have hc : ContractingWith k (hm.restrict _ _ _) :=
    ⟨hk, LipschitzWith.of_dist_le_mul fun x y => hl.dist_le_mul x x.property y y.property⟩
  have ex (x : ℝ) (hx : x ∈ unitSeg) := ContractingWith.exists_fixedPoint'
    isClosed_Icc.isComplete hm hc hx (edist_ne_top _ _)
  obtain ⟨p, hp, he, _⟩ := ex 0 (left_mem_Icc.mpr zero_le_one)
  have uniq : ∀ y ∈ unitSeg, response a d m y = y → y = p := by
    intro y hy ey
    exact congrArg Subtype.val (hc.fixedPoint_unique' (x := ⟨y, hy⟩) (y := ⟨p, hp⟩)
      (Subtype.ext ey) (Subtype.ext he))
  refine ⟨p, hp, he, uniq, fun x hx => ?_⟩
  obtain ⟨y, hy, ey, ht, _⟩ := ex x hx
  rwa [← uniq y hy ey]

/-- A rise of the drift (in particular a negative-to-positive crossing)
requires strictly superunit gain. A flat interval of zeros does not suffice. -/
theorem rising_drift (h : Gate m) (hd : 0 ≤ d) {x y : ℝ}
    (hx : x ∈ unitSeg) (hy : y ∈ unitSeg) (hxy : x < y)
    (hr : response a d m x - x < response a d m y - y) : 1 < d * peak m := by
  by_contra! hle
  have hl := (sharp_gain h a hd 1).mpr hle
  have hi := hl.dist_le_mul y hy x hx
  rw [Real.dist_eq, Real.dist_eq, abs_of_pos (sub_pos.mpr hxy), NNReal.coe_one] at hi
  linarith [le_trans (le_abs_self _) hi]

end Gain

section AllSuccess
variable {L : ℕ} {a d : ℝ}

theorem power_gate (hL : 2 ≤ L) : Gate (fun x => x ^ L) := by
  refine ⟨fun _ hx _ _ hxy => pow_le_pow_left₀ hx.1 hxy _, zero_pow (by omega),
    one_pow _, fun x _ => (hasDerivAt_pow L x).differentiableAt, ?_⟩
  rw [show deriv (fun x : ℝ => x ^ L) = fun x => (L : ℝ) * x ^ (L - 1) from
    funext fun x => (hasDerivAt_pow L x).deriv]
  fun_prop

theorem power_peak (_hL : 2 ≤ L) : peak (fun x => x ^ L) = L := by
  apply IsGreatest.csSup_eq
  refine ⟨⟨1, right_mem_Icc.mpr zero_le_one, by simp [(hasDerivAt_pow L _).deriv]⟩, ?_⟩
  rintro _ ⟨x, hx, rfl⟩
  rw [(hasDerivAt_pow L x).deriv]
  exact mul_le_of_le_one_right (Nat.cast_nonneg _) (pow_le_one₀ hx.1 hx.2)

theorem power_threshold (hL : 2 ≤ L) (a : ℝ) (hd : 0 ≤ d) :
    peak (response a d (fun x => x ^ L)) = d * L ∧
    (1 < peak (response a d (fun x => x ^ L)) ↔ 1 / (L : ℝ) < d) ∧
    1 / ((L : ℝ) + 1) < 1 / (L : ℝ) := by
  have hp : 0 < (L : ℝ) := by exact_mod_cast (show 0 < L by omega)
  rw [response_peak (power_gate hL) a hd, power_peak hL]
  exact ⟨rfl, (div_lt_iff₀ hp).symm, one_div_lt_one_div_of_lt hp (by linarith)⟩

/-- Two roots force a strictly positive drift everywhere to their right.
Use the adjacent-secant inequality for the strictly convex power. -/
theorem power_after_pair (hL : 2 ≤ L) (hd : 0 ≤ d) {x y z : ℝ}
    (hx : 0 ≤ x) (hxy : x < y) (hyz : y < z)
    (ex : a + d * x ^ L = x) (ey : a + d * y ^ L = y) :
    z < a + d * z ^ L := by
  have hpos : 0 < d := hd.lt_of_ne (by rintro rfl; simp_all)
  have hs := (strictConvexOn_pow hL).slope_strict_mono_adjacent
    (mem_Ici.mpr hx) (mem_Ici.mpr (hx.trans (hxy.trans hyz).le)) hxy hyz
  have hmul := mul_lt_mul_of_pos_left hs hpos
  rw [← mul_div_assoc, ← mul_div_assoc, mul_sub, mul_sub,
    show d * y ^ L - d * x ^ L = y - x by linarith, div_self (sub_pos.mpr hxy).ne',
    one_lt_div (sub_pos.mpr hyz)] at hmul
  linarith

theorem power_no_three (hL : 2 ≤ L) (a : ℝ) (hd : 0 ≤ d) :
    ¬ ∃ x y z : ℝ, 0 ≤ x ∧ x < y ∧ y < z ∧ z ≤ 1 ∧
      a + d * x ^ L = x ∧ a + d * y ^ L = y ∧ a + d * z ^ L = z := by
  rintro ⟨_, _, _, hx, hxy, hyz, _, ex, ey, ez⟩
  exact (power_after_pair hL hd hx hxy hyz ex ey).ne ez.symm

theorem power_unique (hL : 2 ≤ L) (ha : 0 < a) (hd : 0 ≤ d) (had : a + d < 1) :
    ∃ x ∈ Ioo (0 : ℝ) 1, a + d * x ^ L = x ∧
      ∀ y ∈ unitSeg, a + d * y ^ L = y → y = x := by
  have hn : L ≠ 0 := by omega
  let f := fun x : ℝ => a + d * x ^ L - x
  have h0 : 0 < f 0 := by simp [f, zero_pow hn, ha]
  have h1 : f 1 < 0 := by simpa [f] using sub_neg.mpr had
  obtain ⟨x, hx, he⟩ := intermediate_value_Icc' (show (0 : ℝ) ≤ 1 by norm_num)
    (show ContinuousOn f unitSeg by unfold f; fun_prop) (show 0 ∈ Icc (f 1) (f 0) from ⟨h1.le, h0.le⟩)
  have inside (t : ℝ) (ht : t ∈ unitSeg) (e : f t = 0) : t ∈ Ioo (0 : ℝ) 1 :=
    ⟨ht.1.lt_of_ne (by rintro rfl; linarith), ht.2.lt_of_ne (by rintro rfl; linarith)⟩
  have hi := inside x hx he
  have ex := sub_eq_zero.mp he
  refine ⟨x, hi, ex, fun y hy ey => ?_⟩
  have hj := inside y hy (sub_eq_zero.mpr ey)
  rcases lt_trichotomy y x with h | h | h
  · have := power_after_pair hL hd hy.1 h hi.2 ey ex
    simp only [one_pow, mul_one] at this
    linarith
  · exact h
  · have := power_after_pair hL hd hx.1 h hj.2 ex ey
    simp only [one_pow, mul_one] at this
    linarith

/-- The only way to have two distinct fixed points for a power self-map.
The right one is the endpoint 1, with slope strictly greater than one. -/
theorem power_two_iff (hL : 2 ≤ L) (ha : 0 ≤ a) (hd : 0 ≤ d) (had : a + d ≤ 1) :
    (∃ x y : ℝ, 0 ≤ x ∧ x < y ∧ y ≤ 1 ∧ a + d * x ^ L = x ∧ a + d * y ^ L = y) ↔
    a + d = 1 ∧ 1 < d * L := by
  constructor
  · rintro ⟨x, y, hx, hxy, hy, ex, ey⟩
    have eq : y = 1 := hy.eq_or_lt.resolve_right (by
      intro h
      have := power_after_pair hL hd hx hxy h ex ey
      simp only [one_pow, mul_one] at this
      linarith)
    subst y
    simp only [one_pow, mul_one] at ey
    refine ⟨ey, ?_⟩
    obtain ⟨c, hc, hs⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => t ^ L)
      (fun t => (L : ℝ) * t ^ (L - 1)) hxy (continuous_pow _).continuousOn
      (fun t _ => hasDerivAt_pow L t)
    have hc1 := pow_lt_one₀ (hx.trans hc.1.le) hc.2 (n := L - 1) (by omega)
    have hp : 0 < d := hd.lt_of_ne (by intro hz; rw [← hz] at ex ey; linarith)
    have hl : 0 < (L : ℝ) := by exact_mod_cast (show 0 < L by omega)
    calc
      1 = d * (L * c ^ (L - 1)) := by
        rw [hs, one_pow, ← mul_div_assoc, eq_div_iff (sub_pos.mpr hxy).ne']
        linarith
      _ < d * L := mul_lt_mul_of_pos_left (mul_lt_of_lt_one_right hl hc1) hp
  · rintro ⟨he, hg⟩
    let f := fun x : ℝ => a + d * x ^ L - x
    have h1 : f 1 = 0 := by simp [f, he]
    have h0 : 0 ≤ f 0 := by simp [f, zero_pow (show L ≠ 0 by omega), ha]
    have diff : HasDerivAt f (d * L - 1) 1 := by
      simpa only [one_pow, mul_one] using!
        (((hasDerivAt_pow L (1 : ℝ)).const_mul d).const_add a).sub (hasDerivAt_id' 1)
    have ht := (hasDerivAt_iff_tendsto_slope_left_right.mp diff).1
    obtain ⟨t, hpos, ht0, ht1⟩ := ((ht.eventually (lt_mem_nhds (sub_pos.mpr hg))).and
      ((eventually_nhdsWithin_of_eventually_nhds (lt_mem_nhds (zero_lt_one : (0 : ℝ) < 1))).and
        (self_mem_nhdsWithin (s := Iio (1 : ℝ))))).exists
    change t < 1 at ht1
    change 0 < slope f 1 t at hpos
    rw [slope_def_field, h1, sub_zero, lt_div_iff_of_neg (sub_neg.mpr ht1), zero_mul] at hpos
    obtain ⟨x, hx, ex⟩ := intermediate_value_Icc' (show (0 : ℝ) ≤ t from le_of_lt ht0)
      (show ContinuousOn f (Icc 0 t) by unfold f; fun_prop)
      (show 0 ∈ Icc (f t) (f 0) from ⟨hpos.le, h0⟩)
    exact ⟨x, 1, hx.1, hx.2.trans_lt ht1, le_rfl, sub_eq_zero.mp ex, sub_eq_zero.mp h1⟩

end AllSuccess


abbrev Vec (ι : Type*) := ι → ℝ
abbrev cube (ι : Type*) := Icc (0 : Vec ι) 1

section Boxes
variable {ι : Type*} {T : Vec ι → Vec ι} {l u v : Vec ι}

/-- Order and forward invariance are local to the given box. -/
structure Box (T : Vec ι → Vec ι) (l u : Vec ι) : Prop where
  ordered : l ≤ u
  mono : MonotoneOn T (Icc l u)
  maps : MapsTo T (Icc l u) (Icc l u)

def coupled [Fintype ι] (a : Vec ι) (D : ι → ι → ℝ) (m : ι → ℝ → ℝ) (x : Vec ι) : Vec ι :=
  fun i => a i + ∑ j, D i j * m j (x j)

theorem coupled_mono [Fintype ι] (a : Vec ι) {D : ι → ι → ℝ} {m : ι → ℝ → ℝ}
    (hD : ∀ i j, 0 ≤ D i j) (hm : ∀ j, MonotoneOn (m j) unitSeg) :
    MonotoneOn (coupled a D m) (cube ι) := by
  intro x hx y hy hxy i
  exact add_le_add le_rfl (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left
    (hm j ⟨hx.1 j, hx.2 j⟩ ⟨hy.1 j, hy.2 j⟩ (hxy j)) (hD i j))

theorem coupled_box [Fintype ι] {a : Vec ι} {D : ι → ι → ℝ} {m : ι → ℝ → ℝ}
    (ha : 0 ≤ a) (hD : ∀ i j, 0 ≤ D i j) (rows : ∀ i, a i + ∑ j, D i j ≤ 1)
    (hm : ∀ j, MonotoneOn (m j) unitSeg) (hr : ∀ j, MapsTo (m j) unitSeg unitSeg) :
    Box (coupled a D m) 0 1 := by
  refine ⟨zero_le_one, coupled_mono a hD hm, ?_⟩
  intro x hx
  have h (j : ι) := hr j (show x j ∈ unitSeg from ⟨hx.1 j, hx.2 j⟩)
  exact ⟨fun i => add_nonneg (ha i) (Finset.sum_nonneg fun j _ => mul_nonneg (hD i j) (h j).1),
    fun i => (add_le_add le_rfl (Finset.sum_le_sum fun j _ =>
      mul_le_of_le_one_right (hD i j) (h j).2)).trans (rows i)⟩

theorem coupled_continuous [Fintype ι] (a : Vec ι) (D : ι → ι → ℝ) {m : ι → ℝ → ℝ}
    (hm : ∀ j, ContinuousOn (m j) unitSeg) :
    ContinuousOn (coupled a D m) (cube ι) := by
  refine continuousOn_pi.mpr fun i => continuousOn_const.add ?_
  exact continuousOn_finsetSum _ fun j _ => continuousOn_const.mul
    ((hm j).comp (continuous_apply j).continuousOn fun _ hx => ⟨hx.1 j, hx.2 j⟩)

theorem split_boxes (H : Box T 0 1) (hu : u ∈ cube ι) (hv : v ∈ cube ι)
    (hlo : T u ≤ u) (hhi : v ≤ T v) : Box T 0 u ∧ Box T v 1 := by
  have lo : Icc 0 u ⊆ cube ι := Icc_subset_Icc le_rfl hu.2
  have hi : Icc v 1 ⊆ cube ι := Icc_subset_Icc hv.1 le_rfl
  exact ⟨⟨hu.1, H.mono.mono lo, fun _ hx =>
    ⟨(H.maps (lo hx)).1, (H.mono (lo hx) hu hx.2).trans hlo⟩⟩,
    ⟨hv.2, H.mono.mono hi, fun _ hx =>
    ⟨hhi.trans (H.mono hv (hi hx) hx.1), (H.maps (hi hx)).2⟩⟩⟩

/-- Knaster–Tarski on a closed order interval. Continuity is unnecessary. -/
theorem Box.fixed (H : Box T l u) : ∃ p ∈ Icc l u, T p = p := by
  let _ : Fact (l ≤ u) := ⟨H.ordered⟩
  let F : Icc l u →o Icc l u := ⟨H.maps.restrict _ _ _,
    fun _ _ h => H.mono (Subtype.property _) (Subtype.property _) h⟩
  exact ⟨F.lfp, F.lfp.property, congrArg Subtype.val F.map_lfp⟩

theorem separated_fixed (H : Box T 0 1) (hu : u ∈ cube ι) (hv : v ∈ cube ι)
    (huv : u < v) (hlo : T u ≤ u) (hhi : v ≤ T v) :
    ∃ p q, p ∈ Icc 0 u ∧ q ∈ Icc v 1 ∧ p < q ∧ T p = p ∧ T q = q := by
  obtain ⟨A, B⟩ := split_boxes H hu hv hlo hhi
  obtain ⟨p, hp, ep⟩ := A.fixed
  obtain ⟨q, hq, eq⟩ := B.fixed
  exact ⟨p, q, hp, hq, hp.2.trans_lt (huv.trans_le hq.1), ep, eq⟩

theorem Box.iterates (H : Box T l u) (n : ℕ) : Box (T^[n]) l u := by
  refine ⟨H.ordered, ?_, H.maps.iterate n⟩
  induction n with
  | zero => exact fun _ _ _ _ h => h
  | succ n ih =>
    intro x hx y hy hxy
    rw [iterate_succ_apply', iterate_succ_apply']
    exact H.mono (H.maps.iterate n hx) (H.maps.iterate n hy) (ih hx hy hxy)

theorem Box.limit_fixed (H : Box T l u) (hc : ContinuousOn T (Icc l u))
    {x p : Vec ι} (hx : x ∈ Icc l u)
    (ht : Tendsto (fun n => T^[n] x) atTop (𝓝 p)) : p ∈ Icc l u ∧ T p = p := by
  have hm : ∀ᶠ n in atTop, T^[n] x ∈ Icc l u :=
    Eventually.of_forall fun n => H.maps.iterate n hx
  have hp := isClosed_Icc.mem_of_tendsto ht hm
  refine ⟨hp, tendsto_nhds_unique (Tendsto.comp (hc p hp) (tendsto_nhdsWithin_iff.mpr ⟨ht, hm⟩)) ?_⟩
  exact (ht.comp (tendsto_add_atTop_nat 1)).congr'
    (Eventually.of_forall fun n => iterate_succ_apply' T n x)

/-- Increasing and decreasing bounding orbits. This makes no monotonicity
claim for a start that is incomparable to its first update. -/
theorem Box.corners (H : Box T l u) (hc : ContinuousOn T (Icc l u)) :
    Monotone (fun n => T^[n] l) ∧ Antitone (fun n => T^[n] u) ∧
    ∃ p q, p ∈ Icc l u ∧ q ∈ Icc l u ∧ T p = p ∧ T q = q ∧
      Tendsto (fun n => T^[n] l) atTop (𝓝 p) ∧ Tendsto (fun n => T^[n] u) atTop (𝓝 q) := by
  have hl := left_mem_Icc.mpr H.ordered
  have hu := right_mem_Icc.mpr H.ordered
  have up : Monotone (fun n => T^[n] l) := monotone_nat_of_le_succ fun n =>
    (H.iterates n).mono hl (H.maps hl) (H.maps hl).1
  have down : Antitone (fun n => T^[n] u) := antitone_nat_of_succ_le fun n =>
    (H.iterates n).mono (H.maps hu) hu (H.maps hu).2
  have hp := tendsto_atTop_ciSup up ⟨u, forall_mem_range.mpr fun n => (H.maps.iterate n hl).2⟩
  have hq := tendsto_atTop_ciInf down ⟨l, forall_mem_range.mpr fun n => (H.maps.iterate n hu).1⟩
  obtain ⟨mp, ep⟩ := H.limit_fixed hc hl hp
  obtain ⟨mq, eq⟩ := H.limit_fixed hc hu hq
  exact ⟨up, down, _, _, mp, mq, ep, eq, hp, hq⟩

/-- The order sandwich gives convergence from *every* start if the box has
a unique fixed point. It does not require a Lipschitz bound. -/
theorem Box.attracts (H : Box T l u) (hc : ContinuousOn T (Icc l u))
    (uniq : ∀ p ∈ Icc l u, ∀ q ∈ Icc l u, T p = p → T q = q → p = q) :
    ∃ p ∈ Icc l u, T p = p ∧
      ∀ x ∈ Icc l u, Tendsto (fun n => T^[n] x) atTop (𝓝 p) := by
  obtain ⟨_, _, p, q, mp, mq, ep, eq, hp, hq⟩ := H.corners hc
  obtain rfl := uniq p mp q mq ep eq
  refine ⟨p, mp, ep, fun x hx => tendsto_pi_nhds.mpr fun i => ?_⟩
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le (tendsto_pi_nhds.mp hp i)
    (tendsto_pi_nhds.mp hq i)
    (fun n => (H.iterates n).mono (left_mem_Icc.mpr H.ordered) hx hx.1 i)
    (fun n => (H.iterates n).mono hx (right_mem_Icc.mpr H.ordered) hx.2 i)
end Boxes

section Reuse
variable {ι : Type*} {T : Vec ι → Vec ι} {l u v : Vec ι} {η : ℝ} {S : ℕ}

/-- One relaxation toward a specified vector. -/
def relax (η : ℝ) (z x : Vec ι) : Vec ι := fun i => (1 - η) * x i + η * z i

def online (η : ℝ) (T : Vec ι → Vec ι) (x : Vec ι) := relax η (T x) x

/-- The inner target is evaluated exactly once at the outer boundary. -/
def reuse (η : ℝ) (S : ℕ) (T : Vec ι → Vec ι) (x : Vec ι) :=
  (relax η (T x))^[S] x

def effective (η : ℝ) (S : ℕ) := 1 - (1 - η) ^ S

theorem frozen_steps (η : ℝ) (S : ℕ) (z x : Vec ι) (i : ι) :
    (relax η z)^[S] x i = (1 - η) ^ S * x i + (1 - (1 - η) ^ S) * z i := by
  induction S with
  | zero => simp
  | succ n ih =>
    rw [iterate_succ_apply', relax, ih, pow_succ]
    ring

theorem reuse_formula (η : ℝ) (S : ℕ) (T : Vec ι → Vec ι) :
    reuse η S T = online (effective η S) T := by
  funext x i
  rw [reuse, frozen_steps, online, relax, effective]
  ring

theorem effective_range (hη : η ∈ Ioc (0 : ℝ) 1) (hS : 1 ≤ S) :
    effective η S ∈ Ioc (0 : ℝ) 1 := by
  have h0 := sub_nonneg.mpr hη.2
  exact ⟨sub_pos.mpr (pow_lt_one₀ h0 (sub_lt_self _ hη.1) (by omega)),
    sub_le_self _ (pow_nonneg h0 _)⟩

theorem online_mono (hη : η ∈ unitSeg) (hm : MonotoneOn T (Icc l u)) :
    MonotoneOn (online η T) (Icc l u) := by
  intro x hx y hy hxy i
  exact add_le_add (mul_le_mul_of_nonneg_left (hxy i) (sub_nonneg.mpr hη.2))
    (mul_le_mul_of_nonneg_left (hm hx hy hxy i) hη.1)

theorem online_fixed (hη : 0 < η) (T : Vec ι → Vec ι) (x : Vec ι) :
    online η T x = x ↔ T x = x := by
  constructor
  · intro h
    funext i
    have hi := congrFun h i
    unfold online relax at hi
    exact mul_left_cancel₀ hη.ne' (show η * T x i = η * x i by linarith)
  · intro h
    funext i
    rw [online, h, relax]
    ring

theorem Box.online (H : Box T l u) (hη : η ∈ unitSeg) :
    Box (online η T) l u := by
  refine ⟨H.ordered, online_mono hη H.mono, ?_⟩
  intro x hx
  have w := sub_nonneg.mpr hη.2
  constructor
  · intro i
    change l i ≤ (1 - η) * x i + η * T x i
    linarith [mul_le_mul_of_nonneg_left (hx.1 i) w,
      mul_le_mul_of_nonneg_left ((H.maps hx).1 i) hη.1]
  · intro i
    change (1 - η) * x i + η * T x i ≤ u i
    linarith [mul_le_mul_of_nonneg_left (hx.2 i) w,
      mul_le_mul_of_nonneg_left ((H.maps hx).2 i) hη.1]

theorem online_continuous (η : ℝ) (hc : ContinuousOn T (Icc l u)) :
    ContinuousOn (online η T) (Icc l u) := by
  refine continuousOn_pi.mpr fun i => ?_
  exact (continuousOn_const.mul (continuous_apply i).continuousOn).add
    (continuousOn_const.mul (continuousOn_pi.mp hc i))

theorem reuse_fixed (hη : η ∈ Ioc (0 : ℝ) 1) (hS : 1 ≤ S) (T : Vec ι → Vec ι) (x : Vec ι) :
    reuse η S T x = x ↔ T x = x := by
  rw [reuse_formula, online_fixed (effective_range hη hS).1]

theorem Box.reuse (H : Box T l u) (hη : η ∈ Ioc (0 : ℝ) 1) (hS : 1 ≤ S) :
    Box (reuse η S T) l u := by
  rw [reuse_formula]
  have he := effective_range hη hS
  exact H.online ⟨he.1.le, he.2⟩

theorem reuse_traps (H : Box T 0 1) (hu : u ∈ cube ι) (hv : v ∈ cube ι)
    (hlo : T u ≤ u) (hhi : v ≤ T v) (hη : η ∈ Ioc (0 : ℝ) 1) (hS : 1 ≤ S) (n : ℕ) :
    MonotoneOn (reuse η S T) (cube ι) ∧
    MapsTo (reuse η S T)^[n] (Icc 0 u) (Icc 0 u) ∧
    MapsTo (reuse η S T)^[n] (Icc v 1) (Icc v 1) := by
  obtain ⟨A, B⟩ := split_boxes H hu hv hlo hhi
  exact ⟨(H.reuse hη hS).mono, (A.reuse hη hS).maps.iterate n,
    (B.reuse hη hS).maps.iterate n⟩

theorem reuse_corners (H : Box T l u) (hc : ContinuousOn T (Icc l u))
    (hη : η ∈ Ioc (0 : ℝ) 1) (hS : 1 ≤ S) :
    Monotone (fun n => (reuse η S T)^[n] l) ∧ Antitone (fun n => (reuse η S T)^[n] u) ∧
    ∃ p q, p ∈ Icc l u ∧ q ∈ Icc l u ∧ T p = p ∧ T q = q ∧
      Tendsto (fun n => (reuse η S T)^[n] l) atTop (𝓝 p) ∧
      Tendsto (fun n => (reuse η S T)^[n] u) atTop (𝓝 q) := by
  have hcont : ContinuousOn (reuse η S T) (Icc l u) := by
    rw [reuse_formula]
    exact online_continuous _ hc
  simpa only [reuse_fixed hη hS] using (H.reuse hη hS).corners hcont

theorem reuse_attracts (H : Box T l u) (hc : ContinuousOn T (Icc l u))
    (uniq : ∀ p ∈ Icc l u, ∀ q ∈ Icc l u, T p = p → T q = q → p = q)
    (hη : η ∈ Ioc (0 : ℝ) 1) (hS : 1 ≤ S) :
    ∃ p ∈ Icc l u, T p = p ∧ ∀ x ∈ Icc l u,
      Tendsto (fun n => (reuse η S T)^[n] x) atTop (𝓝 p) := by
  have hcont : ContinuousOn (reuse η S T) (Icc l u) := by
    rw [reuse_formula]
    exact online_continuous _ hc
  obtain ⟨p, mp, ep, hp⟩ := (H.reuse hη hS).attracts hcont (fun y hy z hz ey ez =>
    uniq y hy z hz ((reuse_fixed hη hS T y).mp ey) ((reuse_fixed hη hS T z).mp ez))
  exact ⟨p, mp, (reuse_fixed hη hS T p).mp ep, hp⟩

end Reuse

section Crossing
variable {ι : Type*} {x z u v : Vec ι} {η : ℝ}

def coordSteps (η x z v : ℝ) : ℕ :=
  if x < v then
    if η = 1 then 1 else ⌈Real.log ((z - v) / (z - x)) / Real.log (1 - η)⌉₊
  else 0

def steps [Fintype ι] (η : ℝ) (x z v : Vec ι) : ℕ :=
  Finset.univ.sup fun i => coordSteps η (x i) (z i) (v i)

theorem coord_crossing {x z v : ℝ} (hη : η ∈ Ioc (0 : ℝ) 1) (hz : v < z) (k : ℕ) :
    v ≤ (1 - η) ^ k * x + (1 - (1 - η) ^ k) * z ↔ coordSteps η x z v ≤ k := by
  have h0 := sub_nonneg.mpr hη.2
  have h1 : 1 - η < 1 := sub_lt_self _ hη.1
  unfold coordSteps
  split_ifs with hx he
  · subst η
    cases k <;> simp [hx.not_ge, hz.le]
  · have hq : 0 < 1 - η := sub_pos.mpr (hη.2.lt_of_ne he)
    have hxz := sub_pos.mpr (hx.trans hz)
    have hratio := div_pos (sub_pos.mpr hz) hxz
    rw [Nat.ceil_le, div_le_iff_of_neg (Real.log_neg hq h1), ← Real.log_pow,
      Real.log_le_log_iff (pow_pos hq k) hratio, le_div_iff₀ hxz]
    constructor <;> intro h <;> linarith
  · have hx' := not_lt.mp hx
    have hp := pow_nonneg h0 k
    have hs := sub_nonneg.mpr (pow_le_one₀ (n := k) h0 h1.le)
    exact iff_of_true (by linarith [mul_le_mul_of_nonneg_left hx' hp,
      mul_le_mul_of_nonneg_left hz.le hs]) (Nat.zero_le _)

/-- Exact first entry into a *closed* box, including ties and full steps. -/
theorem warmup_iff [Fintype ι] (hη : η ∈ Ioc (0 : ℝ) 1) (hx : x ≤ 1) (hz : z ≤ 1)
    (hv : ∀ i, v i < z i) (k : ℕ) :
    (relax η z)^[k] x ∈ Icc v 1 ↔ steps η x z v ≤ k := by
  have htop : (relax η z)^[k] x ≤ 1 := by
    intro i
    rw [frozen_steps]
    have h0 := sub_nonneg.mpr hη.2
    have hp := pow_nonneg h0 k
    have hq := sub_nonneg.mpr (pow_le_one₀ (n := k) h0 (sub_le_self _ hη.1.le))
    have hi : x i ≤ 1 := hx i
    have hj : z i ≤ 1 := hz i
    change _ ≤ (1 : ℝ)
    linarith [mul_le_mul_of_nonneg_left hi hp, mul_le_mul_of_nonneg_left hj hq]
  simp only [mem_Icc, htop, and_true, steps, Finset.sup_le_iff, Finset.mem_univ, forall_const]
  exact forall_congr' fun i => by rw [frozen_steps, coord_crossing hη (hv i)]

/-- Crossing is exact for the certificate. The region between the boxes
has no assigned asymptotic outcome. -/
theorem warm_switch [Fintype ι] {T : Vec ι → Vec ι}
    (H : Box T 0 1) (hu : u ∈ cube ι) (hv : v ∈ cube ι) (huv : u < v)
    (hlo : T u ≤ u) (hhi : v ≤ T v)
    (hc : ContinuousOn T (Icc v 1))
    (uniq : ∀ p ∈ Icc v 1, ∀ q ∈ Icc v 1, T p = p → T q = q → p = q)
    (hx : x ∈ Icc 0 u) (hz : z ≤ 1) (hgoal : ∀ i, v i < z i)
    {α : ℝ} (hα : α ∈ Ioc (0 : ℝ) 1) (hη : η ∈ Ioc (0 : ℝ) 1) {S : ℕ} (hS : 1 ≤ S) :
    0 < steps α x z v ∧
    (∀ n, (reuse η S T)^[n] x ∈ Icc 0 u) ∧
    ∃ p ∈ Icc v 1, T p = p ∧ ∀ k ≥ steps α x z v,
      (∀ n, (reuse η S T)^[n] ((relax α z)^[k] x) ∈ Icc v 1) ∧
      Tendsto (fun n => (reuse η S T)^[n] ((relax α z)^[k] x)) atTop (𝓝 p) := by
  obtain ⟨A, B⟩ := split_boxes H hu hv hlo hhi
  obtain ⟨p, hp, ep, conv⟩ := reuse_attracts B hc uniq hη hS
  have hit := warmup_iff hα (hx.2.trans hu.2) hz hgoal
  refine ⟨lt_of_not_ge (fun h => huv.not_ge (((hit 0).mpr h).1.trans hx.2)),
    fun n => (A.reuse hη hS).maps.iterate n hx, p, hp, ep, fun k hk => ?_⟩
  exact ⟨fun n => (B.reuse hη hS).maps.iterate n ((hit k).mpr hk), conv _ ((hit k).mpr hk)⟩

end Crossing

section Cycle

/-- A two-skill swap is cooperative even though it has two-cycles.
The orbit lies wholly above the upper barrier. -/
def swapSkills (x : Vec Bool) : Vec Bool := fun i => x (!i)

theorem swap_cycle :
    swapSkills = coupled 0 (fun i j : Bool => if j = !i then 1 else 0) (fun _ => id) ∧
    Box swapSkills 0 1 ∧ Continuous swapSkills ∧
    ∃ u v x : Vec Bool, u ∈ cube Bool ∧ v ∈ cube Bool ∧ u < v ∧
      swapSkills u ≤ u ∧ v ≤ swapSkills v ∧ x ∈ Icc v 1 ∧
      swapSkills (swapSkills x) = x ∧ swapSkills x ≠ x ∧
      ¬ ∃ p, Tendsto (fun n => swapSkills^[n] x) atTop (𝓝 p) := by
  let u : Vec Bool := fun _ => 1 / 4
  let v : Vec Bool := fun _ => 3 / 4
  let x : Vec Bool := fun i => if i then 1 else 7 / 8
  have ht : ∀ i, u i < v i := by intro i; norm_num [u, v]
  have hne : swapSkills x ≠ x := by
    intro h
    have := congrFun h true
    norm_num [swapSkills, x] at this
  have h2 : swapSkills (swapSkills x) = x := by funext i; simp [swapSkills]
  refine ⟨?_, ⟨zero_le_one, fun _ _ _ _ h i => h (!i),
    fun _ h => ⟨fun i => h.1 (!i), fun i => h.2 (!i)⟩⟩,
    continuous_pi fun i => continuous_apply (!i), u, v, x, ?_, ?_,
    ⟨fun i => (ht i).le, fun h => (ht true).not_ge (h true)⟩, le_rfl, le_rfl,
    ?_, h2, hne, ?_⟩
  · funext y i
    simp [coupled, swapSkills]
  · constructor <;> intro i <;> norm_num [u]
  · constructor <;> intro i <;> norm_num [v]
  · constructor <;> intro i <;> cases i <;> norm_num [v, x]
  · rintro ⟨p, hp⟩
    have even (n : ℕ) : swapSkills^[2 * n] x = x := by
      rw [iterate_mul]
      exact iterate_fixed (f := swapSkills^[2]) (x := x) h2 n
    have htop : Tendsto (fun n : ℕ => 2 * n) atTop atTop :=
      tendsto_atTop_mono (fun n => show n ≤ 2 * n by omega) tendsto_id
    have e : p = x := tendsto_nhds_unique (hp.comp htop)
      (tendsto_const_nhds.congr (fun n => (even n).symm))
    have o : p = swapSkills x := tendsto_nhds_unique
      (hp.comp ((tendsto_add_atTop_nat 1).comp htop))
      (tendsto_const_nhds.congr (fun n => by
        change swapSkills x = swapSkills^[2 * n + 1] x
        rw [iterate_succ_apply', even]))
    exact hne (o.symm.trans e)

end Cycle

section Majority

/-- One three-way majority gate. Iterating this polynomial corresponds to
nesting majority gates on disjoint groups with the same success probability. -/
def majority (x : ℝ) := 3 * x ^ 2 - 2 * x ^ 3

abbrev halfSeg := Icc (0 : ℝ) (1 / 2)

theorem majority_deriv (x : ℝ) : HasDerivAt majority (6 * x * (1 - x)) x := by
  have h := ((hasDerivAt_pow 2 x).const_mul (3 : ℝ)).sub ((hasDerivAt_pow 3 x).const_mul (2 : ℝ))
  exact h.congr_deriv (by norm_num; ring)

theorem majority_mono : StrictMonoOn majority unitSeg := by
  apply strictMonoOn_of_deriv_pos (convex_Icc _ _) (by unfold majority; fun_prop)
  intro x hx
  rw [interior_Icc] at hx
  rw [(majority_deriv x).deriv]
  exact mul_pos (mul_pos (by norm_num) hx.1) (sub_pos.mpr hx.2)

theorem majority_center (r : ℕ) : majority^[r] (1 / 2) = 1 / 2 :=
  iterate_fixed (by norm_num [majority]) r

theorem majority_symmetry (r : ℕ) (x : ℝ) : majority^[r] (1 - x) = 1 - majority^[r] x := by
  have h : Semiconj (fun y : ℝ => 1 - y) majority majority := by
    intro y
    unfold majority
    ring
  exact (h.iterate_right r x).symm

theorem majority_gate (r : ℕ) : Gate (majority^[r]) := by
  have hsm : ContDiff ℝ 1 (majority^[r]) := by
    induction r with
    | zero => exact contDiff_id
    | succ n ih =>
      rw [iterate_succ']
      exact (show ContDiff ℝ 1 majority by unfold majority; fun_prop).comp ih
  have hm : MapsTo majority unitSeg unitSeg := by
    simpa [show majority 0 = 0 by norm_num [majority], show majority 1 = 1 by norm_num [majority], unitSeg] using
      majority_mono.monotoneOn.mapsTo_Icc
  refine ⟨?_, iterate_fixed (by norm_num [majority]) r, iterate_fixed (by norm_num [majority]) r,
    fun x _ => hsm.differentiable one_ne_zero x, (hsm.continuous_deriv le_rfl).continuousOn⟩
  clear hsm
  induction r with
  | zero => exact fun _ _ _ _ h => h
  | succ n ih =>
    intro x hx y hy hxy
    rw [iterate_succ_apply, iterate_succ_apply]
    exact ih (hm hx) (hm hy) (majority_mono.monotoneOn hx hy hxy)

theorem majority_peak (r : ℕ) :
    peak (majority^[r]) = (3 / 2 : ℝ) ^ r ∧
    deriv (majority^[r]) (1 / 2) = (3 / 2 : ℝ) ^ r := by
  have hc : HasDerivAt majority (3 / 2) (1 / 2) :=
    (majority_deriv _).congr_deriv (by norm_num)
  have he := (hc.iterate (1 / 2) (by norm_num [majority]) r).deriv
  refine ⟨IsGreatest.csSup_eq ⟨⟨1 / 2, by norm_num [unitSeg], he⟩, ?_⟩, he⟩
  rintro _ ⟨x, hx, rfl⟩
  clear he
  induction r with
  | zero => simp
  | succ n ih =>
    have hm := (majority_gate n).mono.derivWithin_nonneg (x := x)
    have hd := ((majority_gate n).diff x hx).hasDerivAt
    erw [hd.hasDerivWithinAt.derivWithin (uniqueDiffOn_Icc zero_lt_one x hx)] at hm
    rw [iterate_succ', ((majority_deriv _).comp x hd).deriv, pow_succ']
    exact mul_le_mul (by nlinarith [sq_nonneg (majority^[n] x - 1 / 2)]) ih hm (by norm_num)

theorem majority_gain (r : ℕ) {d : ℝ} (hd : 0 ≤ d) (a : ℝ) :
    (1 < peak (response a d (majority^[r])) ↔ (2 / 3 : ℝ) ^ r < d) ∧
    (2 / 3 : ℝ) ^ (r + 1) < (2 / 3 : ℝ) ^ r := by
  rw [response_peak (majority_gate r) a hd, (majority_peak r).1]
  have hi : (2 / 3 : ℝ) ^ r = 1 / (3 / 2 : ℝ) ^ r := by
    rw [← one_div_pow]; congr 1; norm_num
  refine ⟨by rw [hi, div_lt_iff₀ (by positivity : 0 < (3 / 2 : ℝ) ^ r)], ?_⟩
  rw [pow_succ]
  exact mul_lt_of_lt_one_right (by positivity) (by norm_num)

/-- The derivative is strictly increasing on the open lower half. -/
theorem majority_left (r : ℕ) :
    (∀ x ∈ Ioo (0 : ℝ) (1 / 2), 0 < deriv (majority^[r]) x) ∧
    (0 < r → StrictMonoOn (deriv (majority^[r])) (Ioo 0 (1 / 2))) := by
  have ho : StrictMonoOn majority halfSeg :=
    majority_mono.mono (Icc_subset_Icc le_rfl (by norm_num))
  have hs : MapsTo majority (Ioo 0 (1 / 2)) (Ioo 0 (1 / 2)) := by
    convert ho.mapsTo_Ioo using 2 <;> norm_num [majority]
  have hf : ∀ x ∈ Ioo (0 : ℝ) (1 / 2), 0 < 6 * x * (1 - x) :=
    fun _ hx => mul_pos (mul_pos (by norm_num) hx.1) (by linarith [hx.2])
  induction r with
  | zero => exact ⟨fun x _ => by simp, by omega⟩
  | succ n ih =>
    have chain (x : ℝ) (hx : x ∈ Ioo (0 : ℝ) (1 / 2)) :
        deriv (majority^[n + 1]) x = deriv (majority^[n]) (majority x) * (6 * x * (1 - x)) := by
      have ht : majority x ∈ unitSeg := ⟨(hs hx).1.le, by linarith [(hs hx).2]⟩
      rw [iterate_succ, ((((majority_gate n).diff _ ht).hasDerivAt).comp x (majority_deriv x)).deriv]
    constructor
    · intro x hx
      rw [chain x hx]
      exact mul_pos (ih.1 _ (hs hx)) (hf x hx)
    · intro _ x hx y hy hxy
      rw [chain x hx, chain y hy]
      have hle : deriv (majority^[n]) (majority x) ≤ deriv (majority^[n]) (majority y) := by
        by_cases hn : n = 0
        · simp [hn]
        · exact (ih.2 (Nat.pos_of_ne_zero hn) (hs hx) (hs hy)
            (ho (Ioo_subset_Icc_self hx) (Ioo_subset_Icc_self hy) hxy)).le
      apply mul_lt_mul_of_pos_of_nonneg hle _ (ih.1 _ (hs hx)) (hf y hy).le
      nlinarith [mul_pos (sub_pos.mpr hxy) (show 0 < 1 - x - y by linarith [hy.2])]


def drift (r : ℕ) (d x : ℝ) := response ((1 - d) / 2) d (majority^[r]) x - x

theorem drift_deriv (r : ℕ) (d : ℝ) {x : ℝ} (hx : x ∈ unitSeg) :
    HasDerivAt (drift r d) (d * deriv (majority^[r]) x - 1) x :=
  (response_deriv (majority_gate r) _ d hx).sub (hasDerivAt_id' x)

theorem drift_center (r : ℕ) (d : ℝ) : drift r d (1 / 2) = 0 := by
  rw [drift, response, majority_center]
  ring

theorem drift_symmetry (r : ℕ) (d x : ℝ) : drift r d (1 - x) = -drift r d x := by
  unfold drift response
  rw [majority_symmetry]
  ring

theorem drift_convex {r : ℕ} (hr : 0 < r) {d : ℝ} (hd : 0 < d) :
    StrictConvexOn ℝ halfSeg (drift r d) := by
  have hs : halfSeg ⊆ unitSeg := Icc_subset_Icc le_rfl (by norm_num)
  apply StrictMonoOn.strictConvexOn_of_deriv (convex_Icc _ _)
    (fun x hx => (drift_deriv r d (hs hx)).continuousAt.continuousWithinAt)
  rw [interior_Icc]
  intro x hx y hy hxy
  rw [(drift_deriv r d (hs (Ioo_subset_Icc_self hx))).deriv,
    (drift_deriv r d (hs (Ioo_subset_Icc_self hy))).deriv]
  linarith [mul_lt_mul_of_pos_left ((majority_left r).2 hr hx hy hxy) hd]

theorem center_threshold (r : ℕ) (d : ℝ) :
    0 < deriv (drift r d) (1 / 2) ↔ (2 / 3 : ℝ) ^ r < d := by
  have hi : (2 / 3 : ℝ) ^ r = 1 / (3 / 2 : ℝ) ^ r := by
    rw [← one_div_pow]; congr 1; norm_num
  rw [(drift_deriv r d (by norm_num [unitSeg] : (1 / 2 : ℝ) ∈ unitSeg)).deriv,
    (majority_peak r).2, hi, div_lt_iff₀ (by positivity : 0 < (3 / 2 : ℝ) ^ r), sub_pos]

/-- Exact phase portrait. The inequalities also exclude extra zeros. -/
def Split (f : ℝ → ℝ) (p : ℝ) : Prop :=
  p ∈ Ioo (0 : ℝ) (1 / 2) ∧ f p = 0 ∧ f (1 / 2) = 0 ∧ f (1 - p) = 0 ∧
  (∀ x ∈ Ico 0 p, 0 < f x) ∧ (∀ x ∈ Ioo p (1 / 2), f x < 0) ∧
  (∀ x ∈ Ioo (1 / 2) (1 - p), 0 < f x) ∧ (∀ x ∈ Ioc (1 - p) 1, f x < 0)

theorem majority_split {r : ℕ} (hr : 0 < r) {d : ℝ} (hd : 0 < d) (hd1 : d < 1) :
    (∃ p, Split (drift r d) p) ↔ (2 / 3 : ℝ) ^ r < d := by
  let f := drift r d
  have hc : StrictConvexOn ℝ halfSeg f := drift_convex hr hd
  have hz : f (1 / 2) = 0 := drift_center r d
  have h0 : 0 < f 0 := by
    dsimp [f, drift, response]
    rw [(majority_gate r).zero]
    linarith
  have hm : (1 / 2 : ℝ) ∈ halfSeg := by norm_num [halfSeg]
  have diff : DifferentiableAt ℝ f (1 / 2) :=
    (drift_deriv r d (by norm_num [unitSeg])).differentiableAt
  rw [← center_threshold]
  constructor
  · rintro ⟨p, hp, he, _⟩
    have h := hc.slope_lt_deriv (Ioo_subset_Icc_self hp) hm hp.2 diff
    change f p = 0 at he
    rwa [slope_def_field, he, hz, sub_zero, zero_div] at h
  · intro hg
    have ht := (hasDerivAt_iff_tendsto_slope_left_right.mp diff.hasDerivAt).1
    obtain ⟨t, hpos, ht0, ht1⟩ := ((ht.eventually (lt_mem_nhds hg)).and
      ((eventually_nhdsWithin_of_eventually_nhds (lt_mem_nhds (by norm_num : (0 : ℝ) < 1 / 2))).and
        (self_mem_nhdsWithin (s := Iio (1 / 2 : ℝ))))).exists
    change t < 1 / 2 at ht1
    change 0 < t at ht0
    change 0 < slope f (1 / 2) t at hpos
    rw [slope_def_field, hz, sub_zero, lt_div_iff_of_neg (sub_neg.mpr ht1), zero_mul] at hpos
    have hcont : ContinuousOn f (Icc 0 t) := fun x hx =>
      (drift_deriv r d ⟨hx.1, by linarith [hx.2]⟩).continuousAt.continuousWithinAt
    obtain ⟨p, hp, he⟩ := intermediate_value_Icc' ht0.le hcont
      (show 0 ∈ Icc (f t) (f 0) from ⟨hpos.le, h0.le⟩)
    have hp' : p ∈ Ioo (0 : ℝ) (1 / 2) :=
      ⟨hp.1.lt_of_ne (by rintro rfl; linarith), hp.2.trans_lt ht1⟩
    have pos : ∀ x ∈ Ico 0 p, 0 < f x := by
      intro x hx
      have h := hc.slope_strict_mono_adjacent ⟨hx.1, (hx.2.trans hp'.2).le⟩ hm hx.2 hp'.2
      rw [he, hz, sub_zero, zero_div, div_lt_iff₀ (sub_pos.mpr hx.2), zero_mul] at h
      linarith
    have neg : ∀ x ∈ Ioo p (1 / 2), f x < 0 := by
      intro x hx
      have h := hc.slope_strict_mono_adjacent (Ioo_subset_Icc_self hp') hm hx.1 hx.2
      rw [he, hz, div_lt_div_iff₀ (sub_pos.mpr hx.1) (sub_pos.mpr hx.2)] at h
      by_contra! hnon
      nlinarith [mul_nonneg hnon (sub_pos.mpr hp'.2).le]
    have ref (x : ℝ) : f x = -f (1 - x) := by rw [show f (1 - x) = -f x from drift_symmetry r d x, neg_neg]
    refine ⟨p, hp', he, hz, ?_, pos, neg, ?_, ?_⟩
    · rw [drift_symmetry, show drift r d p = 0 from he, neg_zero]
    · intro x hx
      rw [show drift r d x = -f (1 - x) from ref x]
      exact neg_pos.mpr (neg _ ⟨by linarith [hx.2], by linarith [hx.1]⟩)
    · intro x hx
      rw [show drift r d x = -f (1 - x) from ref x]
      exact neg_neg_of_pos (pos _ ⟨by linarith [hx.2], by linarith [hx.1]⟩)

theorem majority_unique {r : ℕ} (hr : 0 < r) {d : ℝ} (hd : 0 < d)
    (hsub : d ≤ (2 / 3 : ℝ) ^ r) {x : ℝ} (hx : x ∈ unitSeg) :
    drift r d x = 0 ↔ x = 1 / 2 := by
  have no (y : ℝ) (hy : y ∈ Ico (0 : ℝ) (1 / 2)) (he : drift r d y = 0) : False := by
    have h := (drift_convex hr hd).slope_lt_deriv (Ico_subset_Icc_self hy)
      (right_mem_Icc.mpr (by norm_num)) hy.2
      (drift_deriv r d (by norm_num [unitSeg])).differentiableAt
    rw [slope_def_field, he, drift_center, sub_zero, zero_div] at h
    exact hsub.not_gt ((center_threshold r d).mp h)
  refine ⟨fun he => ?_, fun h => h.symm ▸ drift_center r d⟩
  rcases lt_trichotomy x (1 / 2) with h | h | h
  · exact False.elim (no x ⟨hx.1, h⟩ he)
  · exact h
  · exact False.elim (no (1 - x) ⟨sub_nonneg.mpr hx.2, by linarith⟩
      (by rw [drift_symmetry, he, neg_zero]))

end Majority

section Lift

variable {ι : Type*}
def flat (ι : Type*) (t : ℝ) : Vec ι := fun _ => t

/-- A scalar drift certificate on a constant-coordinate interval. -/
structure Inward (f : ℝ → ℝ) (l p u : ℝ) : Prop where
  left : 0 ≤ l
  right : u ≤ 1
  lp : l < p
  pu : p < u
  fixed : f p = 0
  below : ∀ t ∈ Ico l p, 0 < f t
  above : ∀ t ∈ Ioc p u, f t < 0

variable {T : Vec ι → Vec ι} {f : ℝ → ℝ} {l p u : ℝ}

theorem diagonal_box (H : Box T 0 1) (diag : ∀ t, T (flat ι t) = flat ι (t + f t))
    (h : Inward f l p u) : Box T (flat ι l) (flat ι u) := by
  have sub : Icc (flat ι l) (flat ι u) ⊆ cube ι :=
    Icc_subset_Icc (fun _ => h.left) (fun _ => h.right)
  have lu : flat ι l ≤ flat ι u := fun _ => (h.lp.trans h.pu).le
  refine ⟨lu, H.mono.mono sub, fun x hx => ?_⟩
  have lo := H.mono (sub (left_mem_Icc.mpr lu)) (sub hx) hx.1
  have hi := H.mono (sub hx) (sub (right_mem_Icc.mpr lu)) hx.2
  rw [diag] at lo hi
  exact ⟨le_trans (fun _ => le_add_of_nonneg_right (h.below l ⟨le_rfl, h.lp⟩).le) lo,
    le_trans hi (fun _ => add_le_of_nonpos_right (h.above u ⟨h.pu, le_rfl⟩).le)⟩

/-- Compare a fixed vector with its smallest and largest coordinates.
No symmetry or irreducibility of the coupling matrix is needed. -/
theorem diagonal_unique [Fintype ι] [Nonempty ι]
    (H : Box T 0 1) (diag : ∀ t, T (flat ι t) = flat ι (t + f t))
    (h : Inward f l p u) {x : Vec ι} (hx : x ∈ Icc (flat ι l) (flat ι u)) (he : T x = x) :
    x = flat ι p := by
  obtain ⟨i, _, hmin⟩ := Finset.univ.exists_min_image x Finset.univ_nonempty
  obtain ⟨j, _, hmax⟩ := Finset.univ.exists_max_image x Finset.univ_nonempty
  have lo : flat ι (x i) ≤ x := fun k => hmin k (Finset.mem_univ k)
  have hi : x ≤ flat ι (x j) := fun k => hmax k (Finset.mem_univ k)
  have B := diagonal_box H diag h
  have a := B.mono ⟨fun _ => hx.1 i, lo.trans hx.2⟩ hx lo i
  have b := B.mono hx ⟨hx.1.trans hi, fun _ => hx.2 j⟩ hi j
  change T (flat ι (x i)) i ≤ T x i at a
  rw [diag, he, flat] at a b
  have hp : p ≤ x i := le_of_not_gt fun hlt => by
    linarith [h.below (x i) ⟨hx.1 i, hlt⟩]
  have hq : x j ≤ p := le_of_not_gt fun hlt => by
    linarith [h.above (x j) ⟨hlt, hx.2 j⟩]
  exact le_antisymm (fun k => (hi k).trans hq) (fun k => hp.trans (lo k))

/-- Lyapunov stability in the coordinate sup metric, together with attraction
on the full closed box. The invariant smaller boxes work for every reuse count. -/
def Basin (F : Vec ι → Vec ι) (l p u : ℝ) : Prop :=
  Box F (flat ι l) (flat ι u) ∧ F (flat ι p) = flat ι p ∧
  (∀ x ∈ Icc (flat ι l) (flat ι u), Tendsto (fun n => F^[n] x) atTop (𝓝 (flat ι p))) ∧
  ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x : Vec ι, (∀ i, |x i - p| < δ) →
    ∀ n : ℕ, ∀ i, |F^[n] x i - p| < ε

theorem diagonal_basin [Fintype ι] [Nonempty ι] (H : Box T 0 1)
    (hc : ContinuousOn T (cube ι)) (diag : ∀ t, T (flat ι t) = flat ι (t + f t))
    (h : Inward f l p u) {η : ℝ} (hη : η ∈ Ioc (0 : ℝ) 1) {S : ℕ} (hS : 1 ≤ S) :
    Basin (reuse η S T) l p u := by
  have B := diagonal_box H diag h
  have sub : Icc (flat ι l) (flat ι u) ⊆ cube ι :=
    Icc_subset_Icc (fun _ => h.left) (fun _ => h.right)
  obtain ⟨q, hq, eq, ht⟩ := reuse_attracts B (hc.mono sub)
    (fun _ hx _ hy ex ey => (diagonal_unique H diag h hx ex).trans
      (diagonal_unique H diag h hy ey).symm) hη hS
  have idq := diagonal_unique H diag h hq eq
  rw [idq] at eq ht
  refine ⟨B.reuse hη hS, (reuse_fixed hη hS T _).mpr eq, ht, ?_⟩
  intro ε hε
  let δ := min (ε / 2) (min (p - l) (u - p))
  have hδ : 0 < δ := lt_min (by positivity) (lt_min (sub_pos.mpr h.lp) (sub_pos.mpr h.pu))
  have he : δ < ε := lt_of_le_of_lt (min_le_left _ _) (by linarith)
  have hl : l ≤ p - δ := by linarith [show δ ≤ p - l from
    (min_le_right _ _).trans (min_le_left _ _)]
  have hu : p + δ ≤ u := by linarith [show δ ≤ u - p from
    (min_le_right _ _).trans (min_le_right _ _)]
  have small : Inward f (p - δ) p (p + δ) :=
    ⟨h.left.trans hl, hu.trans h.right, by linarith, by linarith, h.fixed,
      fun t ht => h.below t ⟨hl.trans ht.1, ht.2⟩, fun t ht => h.above t ⟨ht.1, ht.2.trans hu⟩⟩
  refine ⟨δ, hδ, fun x hx n i => ?_⟩
  have mx : x ∈ Icc (flat ι (p - δ)) (flat ι (p + δ)) := by
    constructor <;> intro j <;> unfold flat <;> linarith [(abs_lt.mp (hx j)).1, (abs_lt.mp (hx j)).2]
  have mn := ((diagonal_box H diag small).reuse hη hS).maps.iterate n mx
  have lower : p - δ ≤ (reuse η S T)^[n] x i := mn.1 i
  have upper : (reuse η S T)^[n] x i ≤ p + δ := mn.2 i
  exact abs_lt.mpr ⟨by linarith, by linarith⟩

theorem coupled_diagonal [Fintype ι] {D : ι → ι → ℝ} {d : ℝ}
    (rows : ∀ i, ∑ j, D i j = d) (a : ℝ) (m : ℝ → ℝ) (t : ℝ) :
    coupled (flat ι a) D (fun _ => m) (flat ι t) = flat ι (t + (response a d m t - t)) := by
  funext i
  unfold coupled flat response
  rw [← Finset.sum_mul, rows]
  ring


theorem split_lift [Fintype ι] [Nonempty ι] (H : Box T 0 1)
    (hc : ContinuousOn T (cube ι)) (diag : ∀ t, T (flat ι t) = flat ι (t + f t))
    (h : Split f p) {w : ℝ} (hw : w ∈ Ioo p (1 / 2))
    {η : ℝ} (hη : η ∈ Ioc (0 : ℝ) 1) {S : ℕ} (hS : 1 ≤ S) :
    Basin (reuse η S T) 0 p w ∧ Basin (reuse η S T) (1 - w) (1 - p) 1 := by
  obtain ⟨⟨hp, _⟩, ep, _, eq, h₁, h₂, h₃, h₄⟩ := h
  obtain ⟨hpw, hwc⟩ := hw
  exact ⟨diagonal_basin H hc diag
    ⟨le_rfl, by linarith, hp, hpw, ep, h₁,
      fun x hx => h₂ x ⟨hx.1, hx.2.trans_lt hwc⟩⟩ hη hS,
    diagonal_basin H hc diag
      ⟨by linarith, le_rfl, by linarith, by linarith, eq,
        fun x hx => h₃ x ⟨by linarith [hx.1], hx.2⟩, h₄⟩ hη hS⟩

/-- Above threshold, two asymptotically stable interior consensus states.
Below or at threshold the entire cube is attracted to its centre. -/
theorem majority_lift [Fintype ι] [Nonempty ι] {r : ℕ} (hr : 0 < r)
    {d : ℝ} (hd : 0 < d) (hd1 : d < 1) {D : ι → ι → ℝ}
    (hD : ∀ i j, 0 ≤ D i j) (rows : ∀ i, ∑ j, D i j = d)
    {η : ℝ} (hη : η ∈ Ioc (0 : ℝ) 1) {S : ℕ} (hS : 1 ≤ S) :
    let G := coupled (flat ι ((1 - d) / 2)) D (fun _ => majority^[r])
    let F := reuse η S G
    F (flat ι (1 / 2)) = flat ι (1 / 2) ∧
    (d ≤ (2 / 3 : ℝ) ^ r → Basin F 0 (1 / 2) 1) ∧
    ((2 / 3 : ℝ) ^ r < d → ∃ p, Split (drift r d) p ∧
      ∀ w ∈ Ioo p (1 / 2), Basin F 0 p w ∧ Basin F (1 - w) (1 - p) 1) := by
  intro G F
  have gate := majority_gate r
  have H : Box G 0 1 := by
    apply coupled_box (fun _ => by unfold flat; change (0 : ℝ) ≤ _; linarith) hD
      (fun i => by rw [rows, flat]; linarith) (fun _ => gate.mono)
    intro j
    simpa only [gate.zero, gate.one] using gate.mono.mapsTo_Icc
  have hc : ContinuousOn G (cube ι) :=
    coupled_continuous _ _ (fun _ x hx => (gate.diff x hx).continuousAt.continuousWithinAt)
  have diag : ∀ t, G (flat ι t) = flat ι (t + drift r d t) :=
    coupled_diagonal rows _ _
  refine ⟨(reuse_fixed hη hS G _).mpr (by rw [diag, drift_center, add_zero]), ?_, ?_⟩
  · intro hsub
    have neg := not_lt.mp (mt (center_threshold r d).mp hsub.not_gt)
    have pos (t : ℝ) (ht : t ∈ Ico (0 : ℝ) (1 / 2)) : 0 < drift r d t := by
      have h := (drift_convex hr hd).slope_lt_deriv (Ico_subset_Icc_self ht)
        (right_mem_Icc.mpr (by norm_num)) ht.2
        (drift_deriv r d (by norm_num [unitSeg])).differentiableAt
      have hs := h.trans_le neg
      rw [slope_def_field, drift_center, div_lt_iff₀ (sub_pos.mpr ht.2), zero_mul] at hs
      linarith
    refine diagonal_basin H hc diag
      ⟨le_rfl, le_rfl, by norm_num, by norm_num, drift_center r d, pos, ?_⟩ hη hS
    intro x hx
    have ht := pos (1 - x) ⟨sub_nonneg.mpr hx.2, by linarith [hx.1]⟩
    rw [drift_symmetry] at ht
    exact neg_pos.mp ht
  · intro hsup
    obtain ⟨q, hq⟩ := (majority_split hr hd hd1).mpr hsup
    exact ⟨q, hq, fun _ hw => split_lift H hc diag hq hw hη hS⟩

end Lift

section Boundaries

/-- The exact distinction between expansion and failure of strict contraction. -/
theorem gain_iff_rise {m : ℝ → ℝ} (h : Gate m) (a : ℝ) {d : ℝ} (hd : 0 ≤ d) :
    1 < d * peak m ↔ ∃ x ∈ unitSeg, ∃ y ∈ unitSeg,
      x < y ∧ response a d m x - x < response a d m y - y := by
  refine ⟨fun hg => ?_, ?_⟩
  · by_contra! hn
    have hl : LipschitzOnWith 1 (response a d m) unitSeg := by
      have bound (x : ℝ) (hx : x ∈ unitSeg) (y : ℝ) (hy : y ∈ unitSeg) (hxy : x ≤ y) :
          dist (response a d m x) (response a d m y) ≤ dist x y := by
        have hu : response a d m x ≤ response a d m y :=
          add_le_add le_rfl (mul_le_mul_of_nonneg_left (h.mono hx hy hxy) hd)
        rw [Real.dist_eq, Real.dist_eq, abs_of_nonpos (sub_nonpos.mpr hu),
          abs_of_nonpos (sub_nonpos.mpr hxy)]
        rcases hxy.eq_or_lt with e | e
        · subst y; simp
        · linarith [hn x hx y hy e]
      apply LipschitzOnWith.of_dist_le_mul
      intro x hx y hy
      rw [NNReal.coe_one, one_mul]
      rcases le_total x y with e | e
      · exact bound x hx y hy e
      · rw [dist_comm, dist_comm x]
        exact bound y hy x hx e
    exact hg.not_ge ((sharp_gain h a hd 1).mp hl)
  · rintro ⟨x, hx, y, hy, hxy, hlt⟩
    exact rising_drift h hd hx hy hxy hlt

theorem two_isolated_require_gain {m : ℝ → ℝ} (h : Gate m) {a d : ℝ} (hd : 0 ≤ d)
    {x t y : ℝ} (hx : x ∈ unitSeg) (hy : y ∈ unitSeg) (ht : t ∈ Ioo x y)
    (ex : response a d m x = x) (ey : response a d m y = y) (et : response a d m t ≠ t) :
    1 < d * peak m := by
  have mt : t ∈ unitSeg := ⟨hx.1.trans ht.1.le, ht.2.le.trans hy.2⟩
  rcases lt_or_gt_of_ne et with e | e
  · exact rising_drift (a := a) h hd mt hy ht.2 (by linarith)
  · exact rising_drift (a := a) h hd hx mt ht.1 (by linarith)

/-- Strict crossing of a known scalar separatrix. A tie requires one more step. -/
theorem strict_crossing {x z c α : ℝ} (hx : x < c) (hz : c < z) (hα : α ∈ Ioo (0 : ℝ) 1)
    (k : ℕ) :
    c < (1 - α) ^ k * x + (1 - (1 - α) ^ k) * z ↔
      ⌊Real.log ((z - c) / (z - x)) / Real.log (1 - α)⌋₊ + 1 ≤ k := by
  have hq := sub_pos.mpr hα.2
  have hlog := Real.log_neg hq (sub_lt_self _ hα.1)
  have hden := sub_pos.mpr (hx.trans hz)
  have hratio := div_pos (sub_pos.mpr hz) hden
  have hn := Real.log_neg hratio ((div_lt_one hden).mpr (by linarith))
  rw [Nat.succ_le_iff, Nat.floor_lt (div_nonneg_of_nonpos hn.le hlog.le),
    div_lt_iff_of_neg hlog, ← Real.log_pow, Real.log_lt_log_iff (pow_pos hq k) hratio,
    lt_div_iff₀ hden]
  constructor <;> intro h <;> linarith

/-- At a tie with the middle fixed point no online relaxation can move the state. -/
theorem reuse_tie {ι : Type*} {T : Vec ι → Vec ι} {x : Vec ι} (h : T x = x)
    (η : ℝ) (S n : ℕ) : (reuse η S T)^[n] x = x := by
  apply iterate_fixed
  rw [reuse_formula, online, h]
  funext i
  rw [relax]
  ring

end Boundaries

section ConsensusSwitch

variable {ι : Type*} [Nonempty ι] {F : Vec ι → Vec ι} {p : ℝ}

/-- When the diagonal is invariant, the middle state is an exact
separatrix for consensus starts. No such claim is made for mixed starts. -/
theorem consensus_iff (hp : p ∈ Ioo (0 : ℝ) (1 / 2))
    (mid : F (flat ι (1 / 2)) = flat ι (1 / 2))
    (basins : ∀ w ∈ Ioo p (1 / 2), Basin F 0 p w ∧ Basin F (1 - w) (1 - p) 1)
    {t : ℝ} (ht : t ∈ unitSeg) :
    Tendsto (fun n => F^[n] (flat ι t)) atTop (𝓝 (flat ι (1 - p))) ↔ 1 / 2 < t := by
  constructor
  · intro h
    by_contra! hle
    obtain ⟨i⟩ := ‹Nonempty ι›
    have hn : ¬ (flat ι (1 - p) = flat ι (1 / 2)) := by
      intro e
      have he : 1 - p = 1 / 2 := congrFun e i
      linarith [hp.2]
    rcases hle.eq_or_lt with he | hlt
    · subst t
      exact hn (tendsto_nhds_unique h (tendsto_const_nhds.congr fun n => (iterate_fixed mid n).symm))
    · obtain ⟨w, hw, hw'⟩ := exists_between (max_lt hp.2 hlt)
      have low := (basins w ⟨(le_max_left _ _).trans_lt hw, hw'⟩).1
      have ht' : flat ι t ∈ Icc (flat ι 0) (flat ι w) :=
        ⟨fun _ => ht.1, fun _ => (le_max_right _ _).trans hw.le⟩
      have e : 1 - p = p := congrFun (tendsto_nhds_unique h (low.2.2.1 _ ht')) i
      linarith [hp.2]
  · intro h
    obtain ⟨w, hw, hw'⟩ := exists_between (max_lt hp.2 (show 1 - t < 1 / 2 by linarith))
    have hi := (basins w ⟨(le_max_left _ _).trans_lt hw, hw'⟩).2
    apply hi.2.2.1
    exact ⟨fun _ => show 1 - w ≤ t by linarith [(le_max_right _ _).trans_lt hw], fun _ => ht.2⟩

theorem consensus_switch (hp : p ∈ Ioo (0 : ℝ) (1 / 2))
    (mid : F (flat ι (1 / 2)) = flat ι (1 / 2))
    (basins : ∀ w ∈ Ioo p (1 / 2), Basin F 0 p w ∧ Basin F (1 - w) (1 - p) 1)
    {x z α : ℝ} (hx : x ∈ Ico (0 : ℝ) (1 / 2)) (hz : z ∈ Ioc (1 / 2 : ℝ) 1)
    (hα : α ∈ Ioo (0 : ℝ) 1) (k : ℕ) :
    Tendsto (fun n => F^[n] ((relax α (flat ι z))^[k] (flat ι x))) atTop (𝓝 (flat ι (1 - p))) ↔
      ⌊Real.log ((z - 1 / 2) / (z - x)) / Real.log (1 - α)⌋₊ + 1 ≤ k := by
  let t := (1 - α) ^ k * x + (1 - (1 - α) ^ k) * z
  have eq : (relax α (flat ι z))^[k] (flat ι x) = flat ι t := by
    funext i
    exact frozen_steps _ _ _ _ i
  have ha := sub_nonneg.mpr hα.2.le
  have hq := pow_nonneg ha k
  have hw := sub_nonneg.mpr (pow_le_one₀ (n := k) ha (sub_le_self _ hα.1.le))
  have ht : t ∈ unitSeg := by
    refine ⟨add_nonneg (mul_nonneg hq hx.1) (mul_nonneg hw (by linarith [hz.1])), ?_⟩
    unfold t
    linarith [mul_le_mul_of_nonneg_left (show x ≤ 1 by linarith [hx.2]) hq,
      mul_le_mul_of_nonneg_left hz.2 hw]
  rw [eq, consensus_iff hp mid basins ht, ← strict_crossing hx.2 hz.1 hα]

end ConsensusSwitch

theorem reuse_one {ι : Type*} (T : Vec ι → Vec ι) (η : ℝ) :
    reuse η 1 T = online η T := rfl

/-- Converting the normalized conflict threshold back to equal position
weights. Deeper routing also dilutes the weight of a fixed suffix. -/
theorem equal_weight_threshold (r : ℕ) {K gap : ℝ} (hK : 0 < K) :
    (2 / 3 : ℝ) ^ r < K * gap / (K + 3 ^ r) ↔
      (2 / 3 : ℝ) ^ r + 2 ^ r / K < gap := by
  rw [div_pow, lt_div_iff₀ (by positivity : 0 < K + (3 : ℝ) ^ r)]
  have hp : 0 < (3 : ℝ) ^ r := by positivity
  field_simp

theorem power_equal_weight (L : ℕ) {K gap : ℝ} (hK : 0 < K) :
    1 < K * gap / (K + L) * L ↔ K + L < K * gap * L := by
  rw [div_mul_eq_mul_div, one_lt_div (by positivity : 0 < K + (L : ℝ))]

/-- The balanced family with a shared bias strictly inside the probability
interval gives a supercritical counterexample to sufficiency of the gain. -/
theorem power_counterexample :
    1 < peak (response (1 / 8) (3 / 4) (fun x => x ^ 2)) ∧
      ∃ x ∈ Ioo (0 : ℝ) 1, 1 / 8 + 3 / 4 * x ^ 2 = x ∧
        ∀ y ∈ unitSeg, 1 / 8 + 3 / 4 * y ^ 2 = y → y = x := by
  constructor
  · rw [(power_threshold (L := 2) le_rfl (1 / 8) (d := 3 / 4) (by norm_num)).1]
    norm_num
  · exact power_unique le_rfl (by norm_num) (by norm_num) (by norm_num)

/-- Deterministic scalar observation z and squared loss give a
response-equivalent instance of Perdomo et al. (2020, Thm. 3.5).
These smoothness constants apply to this representation only. -/
def squareLoss (z y : ℝ) := (y - z) ^ 2 / 2

theorem quadratic_model (z y w t : ℝ) :
    HasDerivAt (squareLoss z) (y - z) y ∧
    squareLoss z w = squareLoss z y + (y - z) * (w - y) + (w - y) ^ 2 / 2 ∧
    |(y - z) - (w - z)| = |y - w| ∧ |(y - z) - (y - t)| = |z - t| ∧
    (squareLoss z y ≤ squareLoss z z ↔ y = z) := by
  refine ⟨?_, by unfold squareLoss; ring, by ring_nf, ?_, ?_⟩
  · have h := (((hasDerivAt_id' y).sub_const z).pow 2).div_const (2 : ℝ)
    exact h.congr_deriv (by norm_num)
  · rw [show y - z - (y - t) = t - z by ring, abs_sub_comm]
  · unfold squareLoss
    constructor
    · intro h
      nlinarith [sq_nonneg (y - z)]
    · rintro rfl; exact le_rfl

theorem power_pair_endpoint {L : ℕ} (hL : 2 ≤ L) {a d x y : ℝ}
    (ha : 0 ≤ a) (hd : 0 ≤ d) (had : a + d ≤ 1) (hx : 0 ≤ x) (hxy : x < y) (hy : y ≤ 1)
    (ex : a + d * x ^ L = x) (ey : a + d * y ^ L = y) :
    y = 1 ∧ 1 < deriv (response a d (fun t => t ^ L)) y := by
  have eq : y = 1 := hy.eq_or_lt.resolve_right (by
    intro h
    have := power_after_pair hL hd hx hxy h ex ey
    simp only [one_pow, mul_one] at this
    linarith)
  subst y
  have hg := ((power_two_iff hL ha hd had).mp
    ⟨x, 1, hx, hxy, le_rfl, ex, ey⟩).2
  rw [(response_deriv (power_gate hL) a d (right_mem_Icc.mpr zero_le_one)).deriv,
    (hasDerivAt_pow L _).deriv, one_pow, mul_one]
  exact ⟨rfl, hg⟩

/-- Weighted row test on a single box. The coordinates can have different
occupancies and local Lipschitz constants. No global contraction is needed. -/
theorem weighted_unique {ι : Type*} [Fintype ι] {l u a w L : Vec ι}
    {D : ι → ι → ℝ} {m : ι → ℝ → ℝ}
    (hD : ∀ i j, 0 ≤ D i j) (hw : ∀ i, 0 < w i) (hL : ∀ i, 0 ≤ L i)
    (hlip : ∀ i, ∀ x ∈ Icc (l i) (u i), ∀ y ∈ Icc (l i) (u i),
      |m i x - m i y| ≤ L i * |x - y|)
    (rows : ∀ i, ∑ j, D i j * (L j * w j) < w i) :
    ∀ x ∈ Icc l u, ∀ y ∈ Icc l u, coupled a D m x = x → coupled a D m y = y → x = y := by
  intro x hx y hy ex ey
  by_contra hne
  obtain ⟨k, hk⟩ := Function.ne_iff.mp hne
  let err := fun j => |x j - y j| / w j
  obtain ⟨i, _, hi⟩ := Finset.univ.exists_max_image err ⟨k, Finset.mem_univ k⟩
  have hp : 0 < err i := (div_pos (abs_pos.mpr (sub_ne_zero.mpr hk)) (hw k)).trans_le
    (hi k (Finset.mem_univ k))
  have hdif : x i - y i = ∑ j, D i j * (m j (x j) - m j (y j)) := by
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    have xx := congrFun ex i
    have yy := congrFun ey i
    unfold coupled at xx yy
    linarith
  have hbound : |x i - y i| ≤ (∑ j, D i j * (L j * w j)) * err i := by
    rw [hdif, Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    have hj := (div_le_iff₀ (hw j)).mp (hi j (Finset.mem_univ j))
    rw [abs_mul, abs_of_nonneg (hD i j)]
    calc
      _ ≤ D i j * (L j * (err i * w j)) := mul_le_mul_of_nonneg_left
        ((hlip j _ ⟨hx.1 j, hx.2 j⟩ _ ⟨hy.1 j, hy.2 j⟩).trans
          (mul_le_mul_of_nonneg_left hj (hL j))) (hD i j)
      _ = _ := by ring
  have he : w i * err i = |x i - y i| := mul_div_cancel₀ _ (hw i).ne'
  exact (hbound.trans_lt (mul_lt_mul_of_pos_right (rows i) hp)).ne he.symm

/-- Robust invariance under time-varying outer steps. The update must stay
in the cube. Residuals can have either sign and need no stochastic model. -/
theorem robust_traps {ι : Type*} {T : Vec ι → Vec ι} (H : Box T 0 1)
    {u v : Vec ι} (hu : u ∈ cube ι) (hv : v ∈ cube ι)
    {η : ℕ → ℝ} {S : ℕ → ℕ} (hη : ∀ n, η n ∈ Ioc (0 : ℝ) 1) (hS : ∀ n, 1 ≤ S n)
    {x : ℕ → Vec ι} (hx : ∀ n, x n ∈ cube ι)
    (err : ∀ n i, |x (n + 1) i - reuse (η n) (S n) T (x n) i| ≤
      effective (η n) (S n) * min (u i - T u i) (T v i - v i)) (n : ℕ) :
    (x 0 ≤ u → x n ≤ u) ∧ (v ≤ x 0 → v ≤ x n) := by
  induction n with
  | zero => exact ⟨id, id⟩
  | succ n ih =>
    have he := effective_range (hη n) (hS n)
    have hm := online_mono (η := effective (η n) (S n)) ⟨he.1.le, he.2⟩ H.mono
    have hbound (i : ι) := err n i
    simp_rw [reuse_formula] at hbound
    constructor
    · intro h i
      have cmp := hm (hx n) hu (ih.1 h) i
      have hb := (abs_le.mp (hbound i)).2.trans
        (mul_le_mul_of_nonneg_left (min_le_left _ _) he.1.le)
      unfold online relax at cmp hb
      linarith
    · intro h i
      have cmp := hm hv (hx n) (ih.2 h) i
      have hb := (abs_le.mp (hbound i)).1
      have hb' := mul_le_mul_of_nonneg_left
        (min_le_right (u i - T u i) (T v i - v i)) he.1.le
      unfold online relax at cmp hb
      linarith

-- Audit every declaration, including auxiliary results.
#print axioms Gate.selfMap
#print axioms peak_attained
#print axioms response_deriv
#print axioms response_peak
#print axioms sharp_gain
#print axioms contraction_iff
#print axioms global_response
#print axioms rising_drift
#print axioms power_gate
#print axioms power_peak
#print axioms power_threshold
#print axioms power_after_pair
#print axioms power_no_three
#print axioms power_unique
#print axioms power_two_iff
#print axioms coupled_mono
#print axioms coupled_box
#print axioms coupled_continuous
#print axioms split_boxes
#print axioms Box.fixed
#print axioms separated_fixed
#print axioms Box.iterates
#print axioms Box.limit_fixed
#print axioms Box.corners
#print axioms Box.attracts
#print axioms frozen_steps
#print axioms reuse_formula
#print axioms effective_range
#print axioms online_mono
#print axioms online_fixed
#print axioms Box.online
#print axioms online_continuous
#print axioms reuse_fixed
#print axioms Box.reuse
#print axioms reuse_traps
#print axioms reuse_corners
#print axioms reuse_attracts
#print axioms coord_crossing
#print axioms warmup_iff
#print axioms warm_switch
#print axioms swap_cycle
#print axioms majority_deriv
#print axioms majority_mono
#print axioms majority_center
#print axioms majority_symmetry
#print axioms majority_gate
#print axioms majority_peak
#print axioms majority_gain
#print axioms majority_left
#print axioms drift_deriv
#print axioms drift_center
#print axioms drift_symmetry
#print axioms drift_convex
#print axioms center_threshold
#print axioms majority_split
#print axioms majority_unique
#print axioms diagonal_box
#print axioms diagonal_unique
#print axioms diagonal_basin
#print axioms coupled_diagonal
#print axioms split_lift
#print axioms majority_lift
#print axioms gain_iff_rise
#print axioms two_isolated_require_gain
#print axioms strict_crossing
#print axioms reuse_tie
#print axioms consensus_iff
#print axioms consensus_switch
#print axioms reuse_one
#print axioms equal_weight_threshold
#print axioms power_equal_weight
#print axioms power_counterexample
#print axioms quadratic_model
#print axioms power_pair_endpoint
#print axioms weighted_unique
#print axioms robust_traps

end Paper1Theory.Thm1Extensions
end
end
