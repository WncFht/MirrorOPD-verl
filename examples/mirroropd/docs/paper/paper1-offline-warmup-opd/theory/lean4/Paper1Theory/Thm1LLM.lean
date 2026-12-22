module

public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.Convex.Deriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
public import Mathlib.Topology.MetricSpace.Contracting
public import Mathlib.Dynamics.FixedPoints.Topology
public import Mathlib.Tactic

/-!
Length-weighted occupancy in a frozen-law model. The scalar field describes
a probability response, not the full Transformer parameter update.
-/
@[expose] public section
noncomputable section
namespace Paper1Theory.Thm1LLM
open Set Filter Function Topology

abbrev I := Icc (0 : ℝ) 1
def D (g v : ℝ) := v + g * (1-v)
def phi (g v : ℝ) := v / D g v
def warp (k α : ℝ) (m : ℝ → ℝ) (x : ℝ) := phi (k ^ α) (m x)
def gain (d : ℝ) (m : ℝ → ℝ) := d * sSup (deriv m '' I)

variable {g h v x y z a d : ℝ}

/- L1. Branch weights, derivatives and peak gain. -/
theorem exponent_range (hk : 1 ≤ g) (ha : a ∈ I) :
    1 ≤ g ^ a ∧ g ^ a ≤ g := by
  exact ⟨Real.one_le_rpow hk ha.1, by simpa using Real.rpow_le_rpow_of_exponent_le hk ha.2⟩

theorem exponent_mono (hk : 1 ≤ g) (hab : a ≤ d) : g ^ a ≤ g ^ d :=
  Real.rpow_le_rpow_of_exponent_le hk hab

theorem branch_share (G B : ℝ) (hG : 0 < G) :
    G*v / (G*v + B*(1-v)) = phi (B/G) v := by
  have e : D (B/G) v = (G*v + B*(1-v))/G := by
    unfold D
    field_simp
  rw [phi, e, div_div_eq_mul_div, mul_comm v]

theorem weighted_share {G B : ℝ} (hG : 0 < G) (hB : G ≤ B) (m : ℝ → ℝ) (x α : ℝ) :
    G^α*m x / (G^α*m x + B^α*(1-m x)) = warp (B/G) α m x := by
  rw [branch_share _ _ (Real.rpow_pos_of_pos hG α),warp,
    Real.div_rpow (hG.le.trans hB) hG.le]

theorem den (hg : 1 ≤ g) (hv : v ∈ I) : 0 < D g v := by
  unfold D
  nlinarith [hv.2]

theorem phi_ends (g : ℝ) : phi g 0 = 0 ∧ phi g 1 = 1 := by simp [phi, D]
theorem phi_one (v : ℝ) : phi 1 v = v := by simp [phi, D]

theorem length_warp (hg : 1 ≤ g) (hv : v ∈ I) :
    HasDerivAt (phi g) (g / D g v ^ 2) v := by
  have hD : HasDerivAt (D g) (1 + g * -1) v :=
    (hasDerivAt_id' v).add (((hasDerivAt_id' v).const_sub 1).const_mul g)
  apply ((hasDerivAt_id' v).div hD (den hg hv).ne').congr_deriv
  unfold D
  ring

theorem phi_strict (hg : 1 ≤ g) : StrictMonoOn (phi g) I := by
  apply strictMonoOn_of_deriv_pos (convex_Icc ..)
    (fun v hv => (length_warp hg hv).continuousAt.continuousWithinAt)
  intro v hv
  have hi := interior_subset hv
  rw [(length_warp hg hi).deriv]
  exact div_pos (by linarith) (pow_pos (den hg hi) _)

theorem phi_range (hg : 1 ≤ g) (hv : v ∈ I) : phi g v ∈ I := by
  have m := (phi_strict hg).monotoneOn
  exact ⟨(phi_ends g).1.ge.trans (m (by constructor <;> norm_num) hv hv.1),
    (m hv (by constructor <;> norm_num) hv.2).trans (phi_ends g).2.le⟩

theorem phi_convex (hg : 1 < g) : StrictConvexOn ℝ I (phi g) := by
  apply StrictMonoOn.strictConvexOn_of_deriv (convex_Icc ..)
    (fun v hv => (length_warp hg.le hv).continuousAt.continuousWithinAt)
  intro x hx y hy hxy
  have u := interior_subset hx
  have w := interior_subset hy
  rw [(length_warp hg.le u).deriv, (length_warp hg.le w).deriv]
  have lt : D g y < D g x := by unfold D; nlinarith
  exact div_lt_div_of_pos_left (by linarith) (pow_pos (den hg.le w) _)
    (pow_lt_pow_left₀ lt (den hg.le w).le (by decide))

theorem phi_peak (hg : 1 ≤ g) :
    deriv (phi g) 1 = g ∧ IsGreatest (deriv (phi g) '' I) g := by
  have one : (1 : ℝ) ∈ I := ⟨zero_le_one, le_rfl⟩
  have e := (length_warp hg one).deriv
  simp [D] at e
  refine ⟨e, ⟨1, one, e⟩, ?_⟩
  rintro _ ⟨v, hv, rfl⟩
  rw [(length_warp hg hv).deriv]
  have b : 1 ≤ D g v := by unfold D; nlinarith [hv.2]
  exact div_le_self (by linarith) (one_le_pow₀ b)

theorem linear_gain (hg : 1 ≤ g) (d : ℝ) : gain d (phi g) = d*g := by
  rw [gain, (phi_peak hg).2.csSup_eq]

theorem half_shift (hg : 1 ≤ g) (hv : v ∈ I) :
    phi g v = 1/2 ↔ v = g/(g+1) := by
  rw [phi, div_eq_iff (den hg hv).ne', eq_div_iff (by linarith : g+1 ≠ 0)]
  unfold D
  constructor <;> intro <;> linarith

theorem shape_at_half : phi 8 (8/9) = 1/2 := by norm_num [phi,D]

theorem phi_drop (hg : 1 ≤ g) (hh : g < h) (hv : v ∈ Ioo (0:ℝ) 1) :
    phi h v < phi g v := by
  apply div_lt_div_of_pos_left hv.1 (den hg (Ioo_subset_Icc_self hv))
  unfold D
  exact add_lt_add_right (mul_lt_mul_of_pos_right hh (sub_pos.mpr hv.2)) _

/-- Composition can *reduce* peak gain for a different smooth gate. -/
def undo (v : ℝ) := 2*v/(1+v)

theorem general_counterexample :
    gain 1 (phi 2 ∘ undo) = 1 ∧ gain 1 undo = 2 := by
  have hd (u : ℝ) (hu : u ∈ I) : HasDerivAt undo (2/(1+u)^2) u := by
    have h : 0 < 1+u := by linarith [hu.1]
    apply (((hasDerivAt_id' u).const_mul 2).div ((hasDerivAt_id' u).const_add 1)
      h.ne').congr_deriv
    ring
  have he (u : ℝ) (hu : u ∈ I) : deriv (phi 2 ∘ undo) u = 1 := by
    have h : 0 < 1+u := by linarith [hu.1]
    have r : undo u ∈ I := ⟨div_nonneg (by linarith [hu.1]) h.le,
      (div_le_one h).mpr (by linarith [hu.2])⟩
    rw [((length_warp (by norm_num : (1:ℝ) ≤ 2) r).comp u (hd u hu)).deriv]
    have e : D 2 (undo u) = 2/(1+u) := by unfold D undo; field_simp; ring
    rw [e]
    field_simp
  have z : (0:ℝ) ∈ I := left_mem_Icc.mpr zero_le_one
  have pk : IsGreatest (deriv undo '' I) 2 := by
    refine ⟨⟨_,z,by rw [(hd _ z).deriv]; norm_num⟩,?_⟩
    rintro _ ⟨u,hu,rfl⟩
    rw [(hd u hu).deriv]
    exact div_le_self (by norm_num) (one_le_pow₀ (by linarith [hu.1]))
  have pk' : IsGreatest (deriv (phi 2 ∘ undo) '' I) 1 := by
    refine ⟨⟨_,z,he _ z⟩,?_⟩
    rintro _ ⟨u,hu,rfl⟩
    exact (he _ hu).le
  simp [gain,pk.csSup_eq,pk'.csSup_eq]

/- L2. Linear obstruction and a cubic majority certificate. -/
theorem linear_warp_no_three (hg : 1 < g) (hx : x ∈ I) (hy : y ∈ I) (hz : z ∈ I)
    (hxy : x < y) (hyz : y < z)
    (ex : a + d*phi g x = x) (ey : a + d*phi g y = y) (ez : a + d*phi g z = z) :
    False := by
  have pair (u w : ℝ) (hu : u ∈ I) (hw : w ∈ I) (lt : u < w)
      (eu : a + d*phi g u = u) (ew : a + d*phi g w = w) :
      D g u * D g w = d*g := by
    have bu := (den hg.le hu).ne'
    have bw := (den hg.le hw).ne'
    unfold phi at eu ew
    field_simp at eu ew
    apply mul_left_cancel₀ (sub_ne_zero.mpr lt.ne)
    unfold D at *
    linear_combination (u + g * (1-u)) * ew - (w + g * (1-w)) * eu
  have e := mul_right_cancel₀ (den hg.le hy).ne'
    ((pair x y hx hy hxy ex ey).trans ((pair y z hy hz hyz ey ez).symm.trans (mul_comm _ _)))
  unfold D at e
  nlinarith

def M (x : ℝ) := 3*x^2 - 2*x^3
def q (x : ℝ) := x*(1-x)
def W (g x : ℝ) := phi g (M x)
def T (g x : ℝ) := 29/50 + 2/5 * W g x
def f (g x : ℝ) := T g x - x

theorem M_deriv (x : ℝ) : HasDerivAt M (6*q x) x := by
  apply ((((hasDerivAt_id' x).pow 2).const_mul 3).sub
    (((hasDerivAt_id' x).pow 3).const_mul 2)).congr_deriv
  unfold q
  ring

theorem M_strict : StrictMonoOn M I := by
  apply strictMonoOn_of_deriv_pos (convex_Icc ..)
    (fun x _ => (M_deriv x).continuousAt.continuousWithinAt)
  intro x hx
  rw [interior_Icc] at hx
  rw [(M_deriv x).deriv]
  exact mul_pos (by norm_num) (mul_pos hx.1 (sub_pos.mpr hx.2))

theorem M_range (hx : x ∈ I) : M x ∈ I := by
  have m := M_strict.monotoneOn
  exact ⟨le_trans (by norm_num [M]) (m (left_mem_Icc.mpr zero_le_one) hx hx.1),
    le_trans (m hx (right_mem_Icc.mpr zero_le_one) hx.2) (by norm_num [M])⟩

theorem M_inside (hx : x ∈ Ioo (0:ℝ) 1) : M x ∈ Ioo (0:ℝ) 1 := by
  have u := Ioo_subset_Icc_self hx
  exact ⟨lt_of_le_of_lt (by norm_num [M]) (M_strict (left_mem_Icc.mpr zero_le_one) u hx.1),
    lt_of_lt_of_le (M_strict u (right_mem_Icc.mpr zero_le_one) hx.2) (by norm_num [M])⟩

theorem W_deriv (hg : 1 ≤ g) (hx : x ∈ I) :
    HasDerivAt (W g) (g / D g (M x)^2 * (6*q x)) x :=
  (length_warp hg (M_range hx)).comp x (M_deriv x)

theorem W_strict (hg : 1 ≤ g) : StrictMonoOn (W g) I :=
  fun _ hx _ hy lt => phi_strict hg (M_range hx) (M_range hy) (M_strict hx hy lt)

theorem W_cont (hg : 1 ≤ g) : ContinuousOn (W g) I :=
  fun _ hx => (W_deriv hg hx).continuousAt.continuousWithinAt

theorem W_peak (hg : 1 ≤ g) :
    IsGreatest (deriv (W g) '' I) (sSup (deriv (W g) '' I)) := by
  have hc : ContinuousOn (deriv (W g)) I := by
    have hn : ∀ x ∈ I, D g (M x)^2 ≠ 0 := fun _ hx => pow_ne_zero _ (den hg (M_range hx)).ne'
    refine ContinuousOn.congr (f := fun x => g / D g (M x)^2 * (6*q x)) ?_
      (fun _ hx => (W_deriv hg hx).deriv)
    have hc : ContinuousOn (fun x => D g (M x)^2) I := by unfold D M; fun_prop
    exact (continuousOn_const.div hc hn).mul (by unfold q; fun_prop)
  obtain ⟨x, hx, hm⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr zero_le_one) hc
  have e : IsGreatest (deriv (W g) '' I) (deriv (W g) x) := by
    refine ⟨mem_image_of_mem _ hx, ?_⟩
    rintro _ ⟨y, hy, rfl⟩
    exact hm hy
  rwa [e.csSup_eq]

theorem W_reflect (hg : 1 ≤ g) (hx : x ∈ I) (hhalf : x ≤ 1/2) :
    deriv (W g) x ≤ deriv (W g) (1-x) := by
  have hi : 1-x ∈ I := ⟨by linarith [hx.2], by linarith [hx.1]⟩
  have e : q (1-x) = q x := by unfold q; ring
  have hm := M_strict.monotoneOn hx hi (by linarith)
  have hd : D g (M (1-x)) ≤ D g (M x) := by unfold D; nlinarith
  rw [(W_deriv hg hx).deriv, (W_deriv hg hi).deriv, e]
  exact mul_le_mul_of_nonneg_right
    (div_le_div_of_nonneg_left (by linarith) (pow_pos (den hg (M_range hi)) _)
      (pow_le_pow_left₀ (den hg (M_range hi)).le hd _))
    (mul_nonneg (by norm_num) (mul_nonneg hx.1 (sub_nonneg.mpr hx.2)))

def shape (x : ℝ) := q x * (3 + 4*q x)

theorem slope_identity (hg : 1 ≤ g) (hx : x ∈ I) :
    deriv (W g) x * shape x = 6 * W g x * (1 - W g x) := by
  have hn := (den hg (M_range hx)).ne'
  rw [(W_deriv hg hx).deriv]
  unfold W phi
  field_simp
  unfold shape q D M
  ring

theorem slope_rise (hg : 1 ≤ g) (hh : g < h) (hx : x ∈ I) (hx' : x < 1)
    (hm : 1/2 ≤ x) : ∃ y ∈ I, deriv (W g) x < deriv (W h) y := by
  have hi := hg.trans hh.le
  have hM := M_inside (x := x) ⟨by linarith, hx'⟩
  have lo : W h x < W g x := phi_drop hg hh hM
  have endW (k : ℝ) : W k 1 = 1 := by norm_num [W, M, phi, D]
  have top : W g x < W h 1 := by
    rw [endW, ← endW g]
    exact W_strict hg hx (right_mem_Icc.mpr zero_le_one) hx'
  obtain ⟨y, hy, he⟩ := intermediate_value_Ioo hx.2
    ((W_cont hi).mono (Icc_subset_Icc hx.1 le_rfl)) (show W g x ∈ Ioo _ _ from ⟨lo, top⟩)
  have uy : y ∈ I := ⟨hx.1.trans hy.1.le, hy.2.le⟩
  have qy : 0 < q y := mul_pos (hx.1.trans_lt hy.1) (sub_pos.mpr hy.2)
  have l : q y < q x := by
    unfold q
    nlinarith [hy.1, mul_pos (sub_pos.mpr hy.1) (show 0 < y+x-1 by linarith [hy.1])]
  have s : shape y < shape x := by unfold shape; nlinarith
  have sp : 0 < shape y := by unfold shape; positivity
  have dx : 0 < deriv (W g) x := by
    rw [(W_deriv hg hx).deriv]
    exact mul_pos (div_pos (by linarith) (pow_pos (den hg (M_range hx)) _))
      (mul_pos (by norm_num) (qy.trans l))
  have e := slope_identity hi uy
  rw [he, ← slope_identity hg hx] at e
  exact ⟨y, uy, lt_of_mul_lt_mul_right
    ((mul_lt_mul_of_pos_left s dx).trans_eq e.symm) sp.le⟩

/-- Strict growth of the actual supremum for the cubic gate, with d positive. -/
theorem gain_amplification (hd : 0 < d) (hg : 1 ≤ g) (hh : g < h) :
    gain d (W g) < gain d (W h) := by
  obtain ⟨⟨x, hx, eq⟩, ub⟩ := W_peak hg
  apply mul_lt_mul_of_pos_left _ hd
  have half : (1/2 : ℝ) ∈ I := by constructor <;> norm_num
  have pos : 0 < deriv (W g) (1/2) := by
    rw [(W_deriv hg half).deriv]
    exact mul_pos (div_pos (by linarith) (pow_pos (den hg (M_range half)) _)) (by norm_num [q])
  have p := pos.trans_le (ub (mem_image_of_mem _ half))
  have aux (u : ℝ) (hu : u ∈ I) (hm : 1/2 ≤ u)
      (hu' : sSup (deriv (W g) '' I) ≤ deriv (W g) u) :
      sSup (deriv (W g) '' I) < sSup (deriv (W h) '' I) := by
    have lt : u < 1 := by
      refine lt_of_le_of_ne hu.2 ?_
      rintro rfl
      have := p.trans_le hu'
      rw [(W_deriv hg hu).deriv] at this
      simp [q] at this
    obtain ⟨y, hy, l⟩ := slope_rise hg hh hu lt hm
    exact (hu'.trans_lt l).trans_le ((W_peak (hg.trans hh.le)).2 (mem_image_of_mem _ hy))
  rcases le_total (1/2) x with l|l
  · exact aux x hx l eq.ge
  · exact aux (1-x) ⟨by linarith [hx.2], by linarith [hx.1]⟩ (by linarith)
      (eq.ge.trans (W_reflect hg hx l))

theorem square_slope (hg : 1 ≤ g) (hx : x ∈ I) :
    deriv (W g) x ^ 2 * (3 + 4*q x) * D g (M x)^2 =
    36*g * W g x * (1-W g x) := by
  have hn := (den hg (M_range hx)).ne'
  have e : q x ^ 2 * (3+4*q x) = M x*(1-M x) := by unfold q M; ring
  rw [(W_deriv hg hx).deriv]
  unfold W phi
  field_simp
  unfold D
  linear_combination 36*g*e

theorem cubic_peak_bounds (hg : 1 ≤ g) :
    9*g/16 ≤ (sSup (deriv (W g) '' I))^2 ∧ (sSup (deriv (W g) '' I))^2 ≤ 3*g := by
  obtain ⟨⟨x,hx,e⟩,ub⟩ := W_peak hg
  constructor
  · have a0 : W g 0 = 0 := by norm_num [W,M,phi,D]
    have a1 : W g 1 = 1 := by norm_num [W,M,phi,D]
    obtain ⟨y,hy,eq⟩ := intermediate_value_Icc zero_le_one (W_cont hg)
      (show (1/2:ℝ) ∈ Icc _ _ by rw [a0,a1]; constructor <;> norm_num)
    have s := square_slope hg hy
    rw [eq] at s
    have d := den hg (M_range hy)
    unfold W phi at eq
    have ed := (div_eq_iff d.ne').mp eq
    have hd : D g (M y) ≤ 2 := by linarith [(M_range hy).2]
    have q1 : q y ≤ 1/4 := by unfold q; nlinarith [sq_nonneg (y-1/2)]
    have dp : 0 ≤ deriv (W g) y := by
      rw [(W_deriv hg hy).deriv]
      exact mul_nonneg (div_nonneg (by linarith) (sq_nonneg _))
        (mul_nonneg (by norm_num) (mul_nonneg hy.1 (sub_nonneg.mpr hy.2)))
    have k : (3+4*q y)*D g (M y)^2 ≤ 16 := by
      calc
        _ ≤ 4*D g (M y)^2 := by gcongr; linarith
        _ ≤ 16 := by nlinarith
    apply le_trans _ (pow_le_pow_left₀ dp (ub (mem_image_of_mem _ hy)) 2)
    nlinarith only [s,mul_le_mul_of_nonneg_left k (sq_nonneg (deriv (W g) y))]
  · rw [← e]
    have h1 : 1 ≤ D g (M x) := by unfold D; nlinarith [(M_range hx).2]
    have hq : 0 ≤ q x := mul_nonneg hx.1 (sub_nonneg.mpr hx.2)
    have hk : 3 ≤ (3+4*q x)*D g (M x)^2 :=
      le_trans (by linarith : (3:ℝ) ≤ 3+4*q x)
        (le_mul_of_one_le_right (by linarith) (one_le_pow₀ h1))
    nlinarith only [square_slope hg hx,
      mul_le_mul_of_nonneg_left hk (sq_nonneg (deriv (W g) x)),
      mul_nonneg (by linarith : 0 ≤ g) (sq_nonneg (W g x-1/2))]

theorem seq_gain : gain (2/5) (W 1) = 3/5 := by
  have pk : IsGreatest (deriv (W 1) '' I) (3/2) := by
    have e (u : ℝ) (hu : u ∈ I) : deriv (W 1) u = 6*q u := by
      rw [(W_deriv le_rfl hu).deriv]
      simp [D]
    have h : (1/2 : ℝ) ∈ I := by constructor <;> norm_num
    refine ⟨⟨_, h, by rw [e _ h]; norm_num [q]⟩, ?_⟩
    rintro _ ⟨u, hu, rfl⟩
    rw [e _ hu]
    unfold q
    nlinarith [sq_nonneg (u-1/2)]
  rw [gain, pk.csSup_eq]
  norm_num

theorem T_mono (hg : 1 ≤ g) : MonotoneOn (T g) I := by
  intro x hx y hy xy
  unfold T
  gcongr
  exact (W_strict hg).monotoneOn hx hy xy

theorem T_maps (hg : 1 ≤ g) : MapsTo (T g) I I := by
  intro x hx
  have h : W g x ∈ I := phi_range hg (M_range hx)
  unfold T
  constructor <;> linarith [h.1, h.2]

theorem T_cont (hg : 1 ≤ g) : ContinuousOn (T g) I :=
  continuousOn_const.add (continuousOn_const.mul (W_cont hg))

theorem f_drop (hg : 1 ≤ g) (hh : g < h) (hx : x ∈ Ioo (0:ℝ) 1) :
    f h x < f g x := by
  have e : W h x < W g x := phi_drop hg hh (M_inside hx)
  unfold f T
  linarith

open scoped NNReal

theorem sharp_gain (hg : 1 ≤ g) (k : ℝ≥0) :
    LipschitzOnWith k (T g) I ↔ gain (2/5) (W g) ≤ k := by
  have td (x : ℝ) (hx : x ∈ I) :
      HasDerivAt (T g) (2/5 * deriv (W g) x) x :=
    ((W_deriv hg hx).differentiableAt.hasDerivAt.const_mul (2/5:ℝ)).const_add (29/50:ℝ)
  obtain ⟨⟨x,hx,e⟩,ub⟩ := W_peak hg
  constructor
  · intro hl
    have mono : MonotoneOn (fun t => (k:ℝ)*t - T g t) I := by
      intro y hy z hz hyz
      have h := hl.dist_le_mul z hz y hy
      rw [Real.dist_eq,Real.dist_eq,abs_of_nonneg (sub_nonneg.mpr hyz)] at h
      linarith [le_trans (le_abs_self _) h]
    have dif := ((hasDerivAt_id' x).const_mul (k:ℝ)).sub (td x hx)
    have hp := mono.derivWithin_nonneg (x := x)
    have u := uniqueDiffOn_Icc (show (0:ℝ) < 1 by norm_num)
    erw [dif.hasDerivWithinAt.derivWithin (u x hx),e] at hp
    rw [mul_one] at hp
    exact sub_nonneg.mp hp
  · intro h
    apply LipschitzOnWith.of_dist_le_mul
    intro y hy z hz
    rw [dist_eq_norm,dist_eq_norm]
    apply Convex.norm_image_sub_le_of_norm_deriv_le
      (fun t ht => (td t ht).differentiableAt) _ (convex_Icc _ _) hz hy
    intro t ht
    have pn : 0 ≤ deriv (W g) t := by
      rw [(W_deriv hg ht).deriv]
      exact mul_nonneg (div_nonneg (by linarith) (sq_nonneg _))
        (mul_nonneg (by norm_num) (mul_nonneg ht.1 (sub_nonneg.mpr ht.2)))
    rw [(td _ ht).deriv,Real.norm_eq_abs,abs_of_nonneg (by positivity)]
    exact (mul_le_mul_of_nonneg_left (ub (mem_image_of_mem _ ht))
      (show (0:ℝ) ≤ 2/5 by norm_num)).trans h

theorem token_supercritical : 1 < gain (2/5) (W 8) := by
  have h := (W_peak (show (1:ℝ) ≤ 8 by norm_num)).2
    (mem_image_of_mem _ (show (7/8:ℝ) ∈ I by constructor <;> norm_num))
  unfold gain
  apply lt_of_lt_of_le _ (mul_le_mul_of_nonneg_left h (show (0:ℝ) ≤ 2/5 by norm_num))
  rw [(W_deriv (by norm_num : (1:ℝ) ≤ 8)
    (by constructor <;> norm_num : (7/8:ℝ) ∈ I)).deriv]
  norm_num [D,M,q]

theorem seq_lipschitz : LipschitzOnWith (3/5) (T 1) I := by
  apply LipschitzOnWith.of_dist_le_mul
  intro x hx y hy
  have h (u : ℝ) : T 1 u = 29/50 + 2/5 * M u := by rw [T, W, phi_one]
  wlog l : y ≤ x generalizing x y
  · rw [dist_comm, dist_comm x]
    exact this y hy x hx (le_of_not_ge l)
  rw [Real.dist_eq, Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr (T_mono le_rfl hy hx l)),
    abs_of_nonneg (sub_nonneg.mpr l), h, h]
  norm_num
  unfold M
  have b : 0 ≤ (x-y) * (2*(x-1/2)^2 + 2*(y-1/2)^2 + (x+y-1)^2) :=
    mul_nonneg (sub_nonneg.mpr l) (by positivity)
  nlinarith [mul_nonneg (sub_nonneg.mpr l) (sq_nonneg (x+y-1))]

theorem seq_global :
    ∃ p ∈ I, T 1 p = p ∧ (∀ y ∈ I, T 1 y = y → y = p) ∧
      ∀ x ∈ I, Tendsto (fun n => (T 1)^[n] x) atTop (𝓝 p) := by
  have hm := T_maps (g := 1) le_rfl
  have hc : ContractingWith (3/5) (hm.restrict _ _ _) :=
    ⟨by norm_num, LipschitzWith.of_dist_le_mul fun x y =>
      seq_lipschitz.dist_le_mul x x.property y y.property⟩
  have ex (x : ℝ) (hx : x ∈ I) := ContractingWith.exists_fixedPoint'
    isClosed_Icc.isComplete hm hc hx (edist_ne_top _ _)
  obtain ⟨p, hp, he, _⟩ := ex 0 (left_mem_Icc.mpr zero_le_one)
  have uniq : ∀ y ∈ I, T 1 y = y → y = p := by
    intro y hy ey
    exact congrArg Subtype.val (hc.fixedPoint_unique' (x := ⟨y, hy⟩) (y := ⟨p, hp⟩)
      (Subtype.ext ey) (Subtype.ext he))
  refine ⟨p, hp, he, uniq, fun x hx => ?_⟩
  obtain ⟨y, hy, ey, ht, _⟩ := ex x hx
  rwa [← uniq y hy ey]

def P (g x : ℝ) := (29/50-x)*D g (M x) + 2/5*M x

theorem clear_den (hg : 1 ≤ g) (hx : x ∈ I) : f g x * D g (M x) = P g x := by
  have hn := (den hg (M_range hx)).ne'
  unfold P f T W phi
  field_simp
  ring

structure Triple (g p c r : ℝ) : Prop where
  big : 1 < g
  low : 0 < p
  pc : p < c
  cr : c < r
  high : r < 1
  fp : f g p = 0
  fc : f g c = 0
  fr : f g r = 0

variable {p c r : ℝ}

theorem warp_signs :
    f 8 0 = 29/50 ∧ f 8 (7/10) = 19/3925 ∧ f 8 (4/5) = -17/1350 ∧
    f 8 (9/10) = 38/7475 ∧ f 8 (49/50) = -592/157545 ∧ f 8 1 = -1/50 := by
  norm_num [f,T,W,phi,D,M]

theorem warp_bistable_cert :
    ∃ p c r, Triple 8 p c r ∧ p ∈ Ioo (7/10) (4/5) ∧
      c ∈ Ioo (4/5) (9/10) ∧ r ∈ Ioo (9/10) (49/50) := by
  obtain ⟨_, e1,e2,e3,e4,_⟩ := warp_signs
  have hc : ContinuousOn (f 8) I := (T_cont (by norm_num : (1:ℝ) ≤ 8)).sub continuousOn_id
  obtain ⟨p, hp, ep⟩ := intermediate_value_Ioo' (show (7/10:ℝ) ≤ 4/5 by norm_num)
    (hc.mono (Icc_subset_Icc (by norm_num) (by norm_num))) (show (0:ℝ) ∈ Ioo _ _ by
      constructor <;> linarith)
  obtain ⟨c, hc', ec⟩ := intermediate_value_Ioo (show (4/5:ℝ) ≤ 9/10 by norm_num)
    (hc.mono (Icc_subset_Icc (by norm_num) (by norm_num))) (show (0:ℝ) ∈ Ioo _ _ by
      constructor <;> linarith)
  obtain ⟨r, hr, er⟩ := intermediate_value_Ioo' (show (9/10:ℝ) ≤ 49/50 by norm_num)
    (hc.mono (Icc_subset_Icc (by norm_num) (by norm_num))) (show (0:ℝ) ∈ Ioo _ _ by
      constructor <;> linarith)
  exact ⟨p,c,r, ⟨by norm_num, by linarith [hp.1], hp.2.trans hc'.1, hc'.2.trans hr.1,
    by linarith [hr.2],ep,ec,er⟩,hp,hc',hr⟩

theorem Triple.inside (t : Triple g p c r) :
    p ∈ Ioo (0:ℝ) 1 ∧ c ∈ Ioo (0:ℝ) 1 ∧ r ∈ Ioo (0:ℝ) 1 := by
  rcases t with ⟨_,_,_,_,_,_,_,_⟩
  simp only [mem_Ioo]
  exact ⟨⟨by linarith,by linarith⟩,⟨by linarith,by linarith⟩,by linarith,by linarith⟩

/-- Synthetic division three times. The fourth factor is positive on the entire interval. -/
theorem Triple.factor (t : Triple g p c r) :
    ∃ b > 0, ∀ u, P g u = (p-u)*(c-u)*(r-u)*(2*(g-1)*u+b) := by
  let A := -2*(g-1)
  let B := (3+2*(29/50))*(g-1) - 4/5
  let C := 6/5 - 3*(29/50)*(g-1)
  let L := B + A*p
  let N := C + L*p
  let U := L + A*c
  let Q := fun u => A*u^3 + L*u^2 + N*u + (N*p-g)
  let R := fun u => A*u^2 + U*u + (N+U*c)
  have e1 (u) : P g u = P g p + (u-p)*Q u := by
    dsimp [P,D,M,Q,N,L,A,B,C]
    ring
  have e2 (u) : Q u = Q c + (u-c)*R u := by dsimp [Q,R,U]; ring
  have e3 (u) : R u = R r + (u-r)*(A*u+(U+A*r)) := by dsimp [R]; ring
  have root (u) (hu : u ∈ Ioo (0:ℝ) 1) (e : f g u = 0) : P g u = 0 := by
    rw [← clear_den t.big.le (Ioo_subset_Icc_self hu), e, zero_mul]
  have ep := root p t.inside.1 t.fp
  have ec := root c t.inside.2.1 t.fc
  have er := root r t.inside.2.2 t.fr
  rw [e1, ep, zero_add] at ec er
  have qc := (mul_eq_zero.mp ec).resolve_left (sub_ne_zero.mpr t.pc.ne')
  have qr := (mul_eq_zero.mp er).resolve_left (sub_ne_zero.mpr (t.pc.trans t.cr).ne')
  rw [e2, qc, zero_add] at qr
  have rr := (mul_eq_zero.mp qr).resolve_left (sub_ne_zero.mpr t.cr.ne')
  have eq (u) : P g u = (p-u)*(c-u)*(r-u)*(2*(g-1)*u+ -(U+A*r)) := by
    rw [e1, ep, e2, qc, e3, rr]
    dsimp [A]
    ring
  refine ⟨_, ?_, eq⟩
  have pos : 0 < P g 0 := by
    have := t.big
    norm_num [P,D,M]
    linarith
  rw [eq] at pos
  simp only [sub_zero, mul_zero, zero_add] at pos
  exact pos_of_mul_pos_right pos (mul_nonneg (mul_nonneg t.low.le t.inside.2.1.1.le)
    t.inside.2.2.1.le)

theorem Triple.sign (t : Triple g p c r) (hx : x ∈ I) :
    ∃ k > 0, f g x = (p-x)*(c-x)*(r-x)*k := by
  obtain ⟨b,hb,eq⟩ := t.factor
  have hd := den t.big.le (M_range hx)
  refine ⟨(2*(g-1)*x+b)/D g (M x),
    div_pos (add_pos_of_nonneg_of_pos (mul_nonneg (by linarith [t.big]) hx.1) hb) hd, ?_⟩
  rw [← mul_div_assoc, eq_div_iff hd.ne', clear_den t.big.le hx, eq]

theorem Triple.exact_roots (t : Triple g p c r) (hx : x ∈ I) :
    T g x = x ↔ x = p ∨ x = c ∨ x = r := by
  obtain ⟨k,hk,e⟩ := t.sign hx
  rw [← sub_eq_zero, ← f, e]
  simp only [mul_eq_zero, sub_eq_zero, hk.ne', or_false, or_assoc, eq_comm]

theorem Triple.directions (t : Triple g p c r) (hx : x ∈ I) :
    (x < p → x < T g x) ∧ (p < x → x < c → T g x < x) ∧
    (c < x → x < r → x < T g x) ∧ (r < x → T g x < x) := by
  obtain ⟨k,hk,e⟩ := t.sign hx
  unfold f at e
  refine ⟨fun l => sub_pos.mp ?_, fun l u => sub_neg.mp ?_,
    fun l u => sub_pos.mp ?_, fun l => sub_neg.mp ?_⟩ <;> rw [e]
  · have := (l.trans t.pc).trans t.cr
    exact mul_pos (mul_pos (mul_pos (sub_pos.mpr l) (sub_pos.mpr (l.trans t.pc)))
      (sub_pos.mpr this)) hk
  · exact mul_neg_of_neg_of_pos (mul_neg_of_neg_of_pos
      (mul_neg_of_neg_of_pos (sub_neg.mpr l) (sub_pos.mpr u)) (sub_pos.mpr (u.trans t.cr))) hk
  · exact mul_pos (mul_pos (mul_pos_of_neg_of_neg (sub_neg.mpr (t.pc.trans l))
      (sub_neg.mpr l)) (sub_pos.mpr u)) hk
  · exact mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (mul_pos_of_neg_of_neg
      (sub_neg.mpr (t.pc.trans (t.cr.trans l))) (sub_neg.mpr (t.cr.trans l))) (sub_neg.mpr l)) hk

/-- A bounded orbit moving toward its only possible fixed point. -/
theorem attracts {F : ℝ → ℝ} (hm : MonotoneOn F I) (hc : ContinuousOn F I)
    (hs : MapsTo F I I) (hx : x ∈ I) (hp : p ∈ I) (ep : F p = p)
    (left : ∀ u ∈ I, x ≤ u → u < p → u < F u)
    (right : ∀ u ∈ I, p < u → u ≤ x → F u < u) :
    Tendsto (fun n => F^[n] x) atTop (𝓝 p) ∧ ∀ n, |F^[n] x - p| ≤ |x-p| := by
  let s := fun n : ℕ => F^[n] x
  have step (n : ℕ) : s (n+1) = F (s n) := iterate_succ_apply' F n x
  have mem (n) : s n ∈ I := hs.iterate n hx
  have finish {u v l : ℝ} (bd : ∀ n, s n ∈ Icc u v) (lim : Tendsto s atTop (𝓝 l)) :
      l ∈ Icc u v ∧ F l = l := by
    have b := isClosed_Icc.mem_of_tendsto lim (Eventually.of_forall bd)
    have inI := Eventually.of_forall (f := (atTop : Filter ℕ)) mem
    have hl : l ∈ I := isClosed_Icc.mem_of_tendsto lim inI
    have tl := (hc l hl).tendsto.comp (tendsto_nhdsWithin_iff.mpr ⟨lim,inI⟩)
    exact ⟨b,tendsto_nhds_unique tl (((tendsto_add_atTop_iff_nat 1).mpr lim).congr
      (fun n => step n))⟩
  rcases le_total x p with xp|px
  · have bd (n) : s n ∈ Icc x p ∧ s n ≤ s (n+1) := by
      induction n with
      | zero =>
        refine ⟨⟨le_rfl,xp⟩, ?_⟩
        rw [step]
        change x ≤ F x
        rcases xp.eq_or_lt with e|e
        · rw [e,ep]
        · exact (left x hx le_rfl e).le
      | succ n ih =>
        have up := hm (mem n) hp ih.1.2
        rw [ep, ← step] at up
        exact ⟨⟨ih.1.1.trans ih.2,up⟩, by
          simpa only [step (n+1), step n] using hm (mem n) (mem (n+1)) ih.2⟩
    have lim := tendsto_atTop_ciSup (monotone_nat_of_le_succ fun n => (bd n).2)
      (show BddAbove (range s) from ⟨p,by rintro _ ⟨n,rfl⟩; exact (bd n).1.2⟩)
    obtain ⟨b,e⟩ := finish (fun n => (bd n).1) lim
    have eq := b.2.eq_or_lt.resolve_right fun l =>
      (left _ ⟨hx.1.trans b.1,b.2.trans hp.2⟩ b.1 l).ne e.symm
    rw [eq] at lim
    refine ⟨lim,fun n => ?_⟩
    change |s n-p| ≤ _
    rw [abs_of_nonpos (sub_nonpos.mpr (bd n).1.2),abs_of_nonpos (sub_nonpos.mpr xp)]
    linarith [(bd n).1.1]
  · have bd (n) : s n ∈ Icc p x ∧ s (n+1) ≤ s n := by
      induction n with
      | zero =>
        refine ⟨⟨px,le_rfl⟩, ?_⟩
        rw [step]
        change F x ≤ x
        rcases px.eq_or_lt with e|e
        · rw [← e,ep]
        · exact (right x hx e le_rfl).le
      | succ n ih =>
        have lo := hm hp (mem n) ih.1.1
        rw [ep, ← step] at lo
        exact ⟨⟨lo,ih.2.trans ih.1.2⟩, by
          simpa only [step (n+1), step n] using hm (mem (n+1)) (mem n) ih.2⟩
    have lim := tendsto_atTop_ciInf (antitone_nat_of_succ_le fun n => (bd n).2)
      (show BddBelow (range s) from ⟨p,by rintro _ ⟨n,rfl⟩; exact (bd n).1.1⟩)
    obtain ⟨b,e⟩ := finish (fun n => (bd n).1) lim
    have eq := b.1.eq_or_lt.resolve_right fun l =>
      (right _ ⟨hp.1.trans b.1,b.2.trans hx.2⟩ l b.2).ne e
    rw [← eq] at lim
    refine ⟨lim,fun n => ?_⟩
    change |s n-p| ≤ _
    rw [abs_of_nonneg (sub_nonneg.mpr (bd n).1.1),abs_of_nonneg (sub_nonneg.mpr px)]
    linarith [(bd n).1.2]

def Approaches (g x p : ℝ) := Tendsto (fun n => (T g)^[n] x) atTop (𝓝 p) ∧
    ∀ n, |(T g)^[n] x - p| ≤ |x-p|

theorem Triple.basins (t : Triple g p c r) (hx : x ∈ I) :
    (x < c → Approaches g x p) ∧ (x = c → ∀ n, (T g)^[n] x = c) ∧
    (c < x → Approaches g x r) := by
  have h := t.big.le
  refine ⟨fun l => attracts (T_mono h) (T_cont h) (T_maps h) hx
    (Ioo_subset_Icc_self t.inside.1) (sub_eq_zero.mp t.fp) ?_ ?_,
    fun e n => ?_, fun l => attracts (T_mono h) (T_cont h) (T_maps h) hx
    (Ioo_subset_Icc_self t.inside.2.2) (sub_eq_zero.mp t.fr) ?_ ?_⟩
  · exact fun _ hu _ lt => (t.directions hu).1 lt
  · exact fun _ hu lt le => (t.directions hu).2.1 lt (le.trans_lt l)
  · rw [e]
    exact iterate_fixed (sub_eq_zero.mp t.fc) n
  · exact fun _ hu le lt => (t.directions hu).2.2.1 (l.trans_le le) lt
  · exact fun _ hu lt _ => (t.directions hu).2.2.2 lt

/-- At a root, the sign of the drift derivative depends only on its position. -/
def H (x : ℝ) := 6*(x-29/50)*(49/50-x) - 2/5 * shape x

theorem H_root (hg : 1 ≤ g) (hx : x ∈ Ioo (0:ℝ) 1) (e : f g x = 0) :
    ∃ k > 0, H x = deriv (P g) x * k := by
  have u := Ioo_subset_Icc_self hx
  have hq : 0 < q x := mul_pos hx.1 (sub_pos.mpr hx.2)
  have hs : 0 < shape x := by unfold shape; positivity
  have hn := den hg (M_range u)
  have hd := ((W_deriv hg u).differentiableAt.hasDerivAt.const_mul (2/5 : ℝ)).const_add (29/50 : ℝ)
  have hf : HasDerivAt (f g) (2/5*deriv (W g) x - 1) x := hd.sub (hasDerivAt_id' x)
  have hD : DifferentiableAt ℝ (fun y => D g (M y)) x := by unfold D M; fun_prop
  have hp := (hf.fun_mul hD.hasDerivAt).congr_of_eventuallyEq (f₁ := P g) (by
    filter_upwards [Ioo_mem_nhds hx.1 hx.2] with y hy using
      (clear_den hg (Ioo_subset_Icc_self hy)).symm)
  refine ⟨(2/5*shape x)/D g (M x), div_pos (by positivity) hn, ?_⟩
  rw [hp.deriv, e, zero_mul, add_zero]
  have ex : x - 29/50 = 2/5 * W g x := by unfold f T at e; linarith
  have ey : 49/50 - x = 2/5 * (1 - W g x) := by linarith
  rw [H,ex,ey]
  field_simp
  linear_combination -2 * slope_identity hg u

theorem Triple.H_signs (t : Triple g p c r) : H p < 0 ∧ 0 < H c := by
  obtain ⟨b,hb,e⟩ := t.factor
  have dd (u : ℝ) := ((((hasDerivAt_id' u).const_sub p).fun_mul
    ((hasDerivAt_id' u).const_sub c)).fun_mul ((hasDerivAt_id' u).const_sub r)).fun_mul
      (((hasDerivAt_id' u).const_mul (2*(g-1))).add_const b)
  have pos (u : ℝ) (hu : 0 < u) : 0 < 2*(g-1)*u+b := by
    have := sub_pos.mpr t.big
    positivity
  obtain ⟨k,hk,ep⟩ := H_root t.big.le t.inside.1 t.fp
  obtain ⟨l,hl,ec⟩ := H_root t.big.le t.inside.2.1 t.fc
  have eq := funext e
  rw [ep,ec,eq,(dd p).deriv,(dd c).deriv]
  simp only [sub_self, zero_mul, mul_zero, add_zero, zero_add, neg_mul, one_mul, mul_one, mul_neg, neg_zero]
  constructor
  · rw [← neg_mul]; exact mul_neg_of_neg_of_pos (neg_neg_of_pos (mul_pos
      (mul_pos (sub_pos.mpr t.pc) (sub_pos.mpr (t.pc.trans t.cr))) (pos _ t.low))) hk
  · rw [← neg_mul]; exact mul_pos (neg_pos.mpr (mul_neg_of_neg_of_pos
      (mul_neg_of_neg_of_pos (sub_neg.mpr t.pc) (sub_pos.mpr t.cr)) (pos _ t.inside.2.1.1))) hl

theorem H_between (l : x < y) (u : y < z) (a1 : 0 < H x) (a2 : 0 < H z) : 0 < H y := by
  have e : (z-x)*H y = (z-y)*H x + (y-x)*H z + (y-x)*(z-y)*(z-x)*
      (4 + 4/5*((x-1/2)^2+(y-1/2)^2+(z-1/2)^2+(x+y+z-3/2)^2)) := by
    unfold H shape q
    ring
  have t := sub_pos.mpr l
  have v := sub_pos.mpr u
  have w := sub_pos.mpr (l.trans u)
  exact pos_of_mul_pos_right (by rw [e]; positivity : 0 < (z-x)*H y) w.le

theorem middle_moves {p' c' r' : ℝ} (t : Triple g p c r) (t' : Triple h p' c' r')
    (lt : g < h) : c < c' := by
  have up := f_drop t.big.le lt t'.inside.2.1
  rw [t'.fc] at up
  have cp : p < c' := by
    rcases lt_trichotomy p c' with l|e|l
    · exact l
    · rw [← e,t.fp] at up
      exact absurd up (lt_irrefl _)
    · exact absurd (H_between l t.pc t'.H_signs.2 t.H_signs.2)
        (not_lt.mpr t.H_signs.1.le)
  rcases lt_trichotomy c c' with l|e|l
  · exact l
  · rw [← e,t.fc] at up
    exact absurd up (lt_irrefl _)
  · exact absurd (sub_pos.mp up) (not_lt.mpr
      ((t.directions (Ioo_subset_Icc_self t'.inside.2.1)).2.1 cp l).le)

def warm (x z t : ℝ) := z - (z-x)*Real.exp (-t)
def threshold (x z c : ℝ) := Real.log ((z-x)/(z-c))

theorem warm_solution (x z t : ℝ) :
    warm x z 0 = x ∧ HasDerivAt (warm x z) (z - warm x z t) t := by
  constructor
  · simp [warm]
  · apply ((((hasDerivAt_id' t).neg.exp).const_mul (z-x)).const_sub z).congr_deriv
    simp [warm]

theorem warm_iff (hx : x < c) (hz : c < z) (t : ℝ) :
    c < warm x z t ↔ threshold x z c < t := by
  have b := sub_pos.mpr hz
  have u := sub_pos.mpr (hx.trans hz)
  rw [threshold, Real.log_lt_iff_lt_exp (div_pos u b), div_lt_iff₀ b,
    warm, Real.exp_neg, ← div_eq_mul_inv, lt_sub_comm, div_lt_iff₀ (Real.exp_pos t)]
  rw [mul_comm (Real.exp t)]

theorem warm_domain (hx : x ∈ I) (hz : z ∈ I) (l : x < z) {t : ℝ} (ht : 0 ≤ t) :
    warm x z t ∈ I := by
  have h := Real.exp_le_one_iff.mpr (neg_nonpos.mpr ht)
  unfold warm
  constructor
  · nlinarith [hx.1]
  · nlinarith [hz.2, Real.exp_pos (-t)]

theorem switch_iff (tr : Triple g p c r) (hx : x ∈ I) (hz : z ∈ I)
    (lo : x < c) (hi : c < z) {t : ℝ} (ht : 0 ≤ t) :
    Tendsto (fun n => (T g)^[n] (warm x z t)) atTop (𝓝 r) ↔ threshold x z c < t := by
  rw [← warm_iff lo hi]
  have b := tr.basins (warm_domain hx hz (lo.trans hi) ht)
  refine ⟨fun lim => ?_, fun h => (b.2.2 h).1⟩
  rcases lt_trichotomy (warm x z t) c with l|e|l
  · exact absurd (tendsto_nhds_unique (b.1 l).1 lim) (tr.pc.trans tr.cr).ne
  · have lc : Tendsto (fun n => (T g)^[n] (warm x z t)) atTop (𝓝 c) :=
      tendsto_const_nhds.congr fun n => (b.2.1 e n).symm
    exact absurd (tendsto_nhds_unique lc lim) tr.cr.ne
  · exact l

theorem threshold_increases {p' c' r' : ℝ} (t : Triple g p c r) (t' : Triple h p' c' r')
    (lt : g < h) (hx : x < c) (hz : c' < z) :
    0 < threshold x z c ∧ threshold x z c < threshold x z c' := by
  have e := middle_moves t t' lt
  have a := sub_pos.mpr (e.trans hz)
  have b := sub_pos.mpr (hx.trans (e.trans hz))
  exact ⟨Real.log_pos ((one_lt_div a).mpr (by linarith)),Real.log_lt_log (div_pos b a)
    (div_lt_div_of_pos_left b (sub_pos.mpr hz) (by linarith))⟩

theorem threshold_example : ∃ p c r, Triple 8 p c r ∧ 0 < threshold 0 1 c ∧
    Approaches 8 (warm 0 1 0) p ∧ Approaches 8 (warm 0 1 (Real.log 10)) r := by
  obtain ⟨p,c,r,t,_,hc,_⟩ := warp_bistable_cert
  have l : 0 < c := t.inside.2.1.1
  have u : c < 1 := t.inside.2.1.2
  have e : warm 0 1 (Real.log 10) = 9/10 := by
    rw [warm,Real.exp_neg,Real.exp_log (by norm_num)]
    norm_num
  refine ⟨p,c,r,t, Real.log_pos ((one_lt_div (sub_pos.mpr u)).mpr (by linarith)),?_,?_⟩
  · rw [(warm_solution 0 1 0).1]
    exact (t.basins (left_mem_Icc.mpr zero_le_one)).1 l
  · rw [e]
    exact (t.basins (by constructor <;> norm_num)).2.2 hc.2

def capped (G B C : ℝ) := min B C / min G C

theorem cap_mono {G B C C' : ℝ} (hg : 0 < G) (hb : G ≤ B) (hc : 0 < C) (le : C ≤ C') :
    1 ≤ capped G B C ∧ capped G B C ≤ capped G B C' := by
  unfold capped
  have b (u) (hu : 0 < u) : 1 ≤ min B u / min G u :=
    (one_le_div (lt_min hg hu)).mpr (min_le_min_right u hb)
  refine ⟨b _ hc, ?_⟩
  rcases le_total C G with l|l
  · rw [min_eq_right (l.trans hb), min_eq_right l, div_self hc.ne']
    exact b C' (hc.trans_le le)
  · rw [min_eq_left l, min_eq_left (l.trans le)]
    exact div_le_div_of_nonneg_right (min_le_min_left B le) hg.le

theorem cap_eliminates : capped 1 8 8 = 8 ∧ capped 1 8 1 = 1 ∧
    (∃ p c r, Triple (capped 1 8 8) p c r) ∧
    (∃ p ∈ I, ∀ x ∈ I, Tendsto (fun n => (T (capped 1 8 1))^[n] x) atTop (𝓝 p)) := by
  obtain ⟨p,c,r,t,_⟩ := warp_bistable_cert
  obtain ⟨u,hu,_,_,l⟩ := seq_global
  have a : capped 1 8 8 = 8 := by norm_num [capped]
  have b : capped 1 8 1 = 1 := by norm_num [capped]
  exact ⟨a,b,by rw [a]; exact ⟨p,c,r,t⟩, by rw [b]; exact ⟨u,hu,l⟩⟩

/- L3. Decaying suppression, including entry into the low basin at any time. -/
section Shock

variable {F : ℝ → ℝ} {μ b : ℝ}

def barrier (μ b : ℝ) (n : ℕ) := μ^n*b

def state (F : ℝ → ℝ) (μ b x : ℝ) : ℕ → ℝ
  | 0 => x
  | n+1 => max 0 (F (state F μ b x n) - barrier μ b n)

theorem barrier_step (μ b : ℝ) (n : ℕ) : barrier μ b (n+1) = μ * barrier μ b n := by
  unfold barrier
  ring

theorem decay (hm : 0 ≤ μ) (hl : μ < 1) (b : ℝ) :
    Tendsto (barrier μ b) atTop (𝓝 0) := by
  change Tendsto (fun n : ℕ => μ^n*b) atTop (𝓝 0)
  simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hm hl).mul_const b

theorem shock_zero (hs : MapsTo F I I) (hx : x ∈ I) (hb : 1 ≤ b) (μ : ℝ) :
    state F μ b x 1 = 0 := by
  simp [state,barrier,sub_nonpos.mpr ((hs hx).2.trans hb)]

theorem shock_range (hs : MapsTo F I I) (hx : x ∈ I) (hm : 0 ≤ μ) (hb : 0 ≤ b) (n : ℕ) :
    state F μ b x n ∈ I := by
  induction n with
  | zero => exact hx
  | succ n ih =>
    rw [state]
    exact ⟨le_max_left ..,max_le zero_le_one
      ((sub_le_self _ (mul_nonneg (pow_nonneg hm n) hb)).trans (hs ih).2)⟩

theorem shock_lock (ho : MonotoneOn F I) (hs : MapsTo F I I)
    (hx : x ∈ I) (hm : 0 ≤ μ) (hb : 0 ≤ b) (hu : y ∈ I) (hy : F y ≤ y)
    {N : ℕ} (inBox : state F μ b x N ≤ y) :
    ∀ n ≥ N, state F μ b x n ∈ Icc 0 y := by
  intro n hn
  induction n,hn using Nat.le_induction with
  | base => exact ⟨(shock_range hs hx hm hb _).1,inBox⟩
  | succ n _ ih =>
    have h := ho (shock_range hs hx hm hb n) hu ih.2
    rw [state]
    exact ⟨le_max_left .., max_le hu.1
      ((sub_le_self _ (mul_nonneg (pow_nonneg hm n) hb)).trans (h.trans hy))⟩

/-- Once a step rises, every later step rises weakly as suppression decays. -/
theorem shock_limit (ho : MonotoneOn F I) (hc : ContinuousOn F I) (hs : MapsTo F I I)
    (hx : x ∈ I) (hm : 0 ≤ μ) (hl : μ < 1) (hb : 0 ≤ b) :
    ∃ l ∈ I, F l = l ∧ Tendsto (state F μ b x) atTop (𝓝 l) := by
  let s := state F μ b x
  have mem : ∀ n, s n ∈ I := shock_range hs hx hm hb
  have step (n : ℕ) : s (n+1) = max 0 (F (s n) - barrier μ b n) := by dsimp [s]; rw [state]
  have ex : ∃ l, Tendsto s atTop (𝓝 l) := by
    by_cases h : ∃ N, s N ≤ s (N+1)
    · obtain ⟨N,hN⟩ := h
      have up (n : ℕ) : s (n+N) ≤ s (n+1+N) := by
        induction n with
        | zero => simpa [Nat.add_comm] using hN
        | succ n ih =>
          have le := ho (mem _) (mem _) ih
          have bd : barrier μ b (n+1+N) ≤ barrier μ b (n+N) := by
            rw [Nat.add_right_comm n 1 N,barrier_step]
            exact mul_le_of_le_one_left (mul_nonneg (pow_nonneg hm _) hb) hl.le
          rw [Nat.add_right_comm (n+1) 1 N,step]
          apply le_trans _ (max_le_max le_rfl (sub_le_sub le bd))
          rw [Nat.add_right_comm n 1 N, step]
      have hlim := tendsto_atTop_ciSup (monotone_nat_of_le_succ up)
        (show BddAbove (range (fun n => s (n+N))) from
          ⟨1,by rintro _ ⟨n,rfl⟩; exact (mem _).2⟩)
      exact ⟨_,(tendsto_add_atTop_iff_nat N).mp hlim⟩
    · push Not at h
      exact ⟨_,tendsto_atTop_ciInf (antitone_nat_of_succ_le fun n => (h n).le)
        (show BddBelow (range s) from ⟨0,by rintro _ ⟨n,rfl⟩; exact (mem _).1⟩)⟩
  obtain ⟨l,lim⟩ := ex
  have inI := Eventually.of_forall (f := (atTop : Filter ℕ)) mem
  have hi : l ∈ I := isClosed_Icc.mem_of_tendsto lim inI
  have tf := (hc l hi).tendsto.comp (tendsto_nhdsWithin_iff.mpr ⟨lim,inI⟩)
  have tl := (tendsto_const_nhds (x := (0:ℝ))).max (tf.sub (decay hm hl b))
  rw [sub_zero, max_eq_right (hs hi).1] at tl
  exact ⟨l,hi,tendsto_nhds_unique tl (((tendsto_add_atTop_iff_nat 1).mpr lim).congr
    (fun n => step n)),lim⟩

theorem excitable_vs_bistable (ho : MonotoneOn F I) (hc : ContinuousOn F I)
    (hs : MapsTo F I I) (hx : x ∈ I) (hm : 0 ≤ μ) (hl : μ < 1) (hb : 0 ≤ b) :
    Tendsto (barrier μ b) atTop (𝓝 0) ∧
    (∀ p ∈ I, F p = p → (∀ l ∈ I, F l = l → l = p) →
      Tendsto (state F μ b x) atTop (𝓝 p)) ∧
    (∀ u ∈ I, F u ≤ u → ∀ N, state F μ b x N ≤ u →
      ∀ n ≥ N, state F μ b x n ∈ Icc 0 u) := by
  refine ⟨decay hm hl b,fun p _ _ unique => ?_,fun _ hu he _ en =>
    shock_lock ho hs hx hm hb hu he en⟩
  obtain ⟨l,hi,e,lim⟩ := shock_limit ho hc hs hx hm hl hb
  rwa [← unique l hi e]

theorem recovery_threshold (hc : ContinuousOn F I) (hs : MapsTo F I I)
    (unique : ∀ l ∈ I, F l = l → l = p) (hy : y ∈ I) (lt : y < p)
    (hm : 0 ≤ μ) (hl : μ < 1) (b : ℝ) :
    ∃ crit > 0, (∃ v ∈ Icc 0 y, crit = F v - v) ∧
      ∀ᶠ n in atTop, barrier μ b n < crit ∧
        ∀ s ∈ Icc 0 y, s < max 0 (F s - barrier μ b n) := by
  have sub := Icc_subset_Icc (le_refl (0:ℝ)) hy.2
  have cts : ContinuousOn (fun v => F v - v) I := hc.sub continuousOn_id
  obtain ⟨v,hv,minv⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hy.1) (cts.mono sub)
  have pos : 0 < F v - v := by
    by_contra! he
    have h0 : 0 ≤ F 0 - 0 := sub_nonneg.mpr (hs (left_mem_Icc.mpr zero_le_one)).1
    obtain ⟨l,hl',e⟩ := intermediate_value_Icc' hv.1
      (cts.mono (Icc_subset_Icc le_rfl (hv.2.trans hy.2))) (show (0:ℝ) ∈ Icc _ _ from ⟨he,h0⟩)
    exact (hl'.2.trans_lt (hv.2.trans_lt lt)).ne
      (unique l (sub ⟨hl'.1,hl'.2.trans hv.2⟩) (sub_eq_zero.mp e))
  refine ⟨_,pos,⟨v,hv,rfl⟩,?_⟩
  filter_upwards [(decay hm hl b).eventually (gt_mem_nhds pos)] with n hn
  refine ⟨hn,fun s h => lt_max_of_lt_right ?_⟩
  have e : F v-v ≤ F s-s := minv h
  linarith

end Shock

theorem shock_selects_low (tr : Triple g p c r) (hx : x ∈ I)
    (hm : 0 ≤ a) (hl : a < 1) (hb : 0 ≤ d) {N : ℕ} (entry : state (T g) a d x N < c) :
    Tendsto (state (T g) a d x) atTop (𝓝 p) := by
  let u := max p (state (T g) a d x N)
  have h := tr.big.le
  have lt : u < c := max_lt tr.pc entry
  have hu : u ∈ I := ⟨tr.low.le.trans (le_max_left ..), (lt.trans tr.inside.2.1.2).le⟩
  have down : T g u ≤ u := by
    rcases (show p ≤ u from le_max_left ..).eq_or_lt with e|l
    · rw [← e, sub_eq_zero.mp tr.fp]
    · exact ((tr.directions hu).2.1 l lt).le
  have lock := shock_lock (T_mono h) (T_maps h) hx hm hb hu down
    (show state (T g) a d x N ≤ u from le_max_right ..)
  obtain ⟨l,hi,e,lim⟩ := shock_limit (T_mono h) (T_cont h) (T_maps h) hx hm hl hb
  have below := (le_of_tendsto lim (eventually_atTop.mpr ⟨N,fun n hn => (lock n hn).2⟩)).trans_lt lt
  rcases (tr.exact_roots hi).mp e with eq|eq|eq
  · rwa [← eq]
  · exact absurd eq below.ne
  · exact absurd eq (below.trans tr.cr).ne

/- L4. Local grouped KL calculation adapted from Paper1Theory/Stopping.lean.
   These lemmas are included under a separate namespace for standalone use. -/
namespace EOS
open BigOperators
/-- Bernoulli KL divergence `D_KL(Bern(u) ‖ Bern(v))`. -/
noncomputable def bernKL (u v : ℝ) : ℝ :=
  u * Real.log (u / v) + (1 - u) * Real.log ((1 - u) / (1 - v))

/-- Log-odds function `logit(x) = log(x / (1 - x))`. -/
noncomputable def logit (x : ℝ) : ℝ := Real.log (x / (1 - x))

/-- Exact derivative of forward Bernoulli KL w.r.t. student mass `s ∈ (0, 1)`. -/
theorem hasDerivAt_bernKL_snd {t s : ℝ} (ht0 : 0 < t) (ht1 : t < 1) (hs0 : 0 < s) (hs1 : s < 1) :
    HasDerivAt (fun s => bernKL t s) ((s - t) / (s * (1 - s))) s := by
  have h1s : 0 < 1 - s := sub_pos.mpr hs1
  have h1t : 0 < 1 - t := sub_pos.mpr ht1
  have hlog1 : HasDerivAt (fun s => Real.log (t / s)) (-(1 / s)) s := by
    have hdiv : HasDerivAt (fun s => t / s) (-(t / s ^ 2)) s := by
      have := (hasDerivAt_const s t).div (hasDerivAt_id s) hs0.ne'
      exact this.congr_deriv (by simp only [id]; ring)
    have h := hdiv.log (div_pos ht0 hs0).ne'
    exact h.congr_deriv (by field_simp [ht0.ne', hs0.ne'])
  have hlog2 : HasDerivAt (fun s => Real.log ((1 - t) / (1 - s))) (1 / (1 - s)) s := by
    have hsub : HasDerivAt (fun s => 1 - s) (-1) s :=
      ((hasDerivAt_const s (1 : ℝ)).sub (hasDerivAt_id s)).congr_deriv (by ring)
    have hdiv : HasDerivAt (fun s => (1 - t) / (1 - s)) ((1 - t) / (1 - s) ^ 2) s := by
      have := (hasDerivAt_const s (1 - t)).div hsub h1s.ne'
      exact this.congr_deriv (by ring)
    have h := hdiv.log (div_pos h1t h1s).ne'
    exact h.congr_deriv (by field_simp [h1t.ne', h1s.ne'])
  have hcomb : HasDerivAt
      (fun s => t * Real.log (t / s) + (1 - t) * Real.log ((1 - t) / (1 - s)))
      (t * -(1 / s) + (1 - t) * (1 / (1 - s))) s :=
    (hlog1.const_mul t).add (hlog2.const_mul (1 - t))
  refine hcomb.congr_deriv ?_
  field_simp [hs0.ne', h1s.ne']
  ring

/-- Exact derivative of reverse Bernoulli KL w.r.t. student mass `s ∈ (0, 1)`. -/
theorem hasDerivAt_bernKL_fst {t s : ℝ} (ht0 : 0 < t) (ht1 : t < 1) (hs0 : 0 < s) (hs1 : s < 1) :
    HasDerivAt (fun s => bernKL s t) (logit s - logit t) s := by
  have h1s : 0 < 1 - s := sub_pos.mpr hs1
  have h1t : 0 < 1 - t := sub_pos.mpr ht1
  have hlog1 : HasDerivAt (fun s => Real.log (s / t)) (1 / s) s := by
    have hdiv : HasDerivAt (fun s => s / t) (1 / t) s := (hasDerivAt_id s).div_const t
    have h := hdiv.log (div_pos hs0 ht0).ne'
    convert h using 1
    field_simp [hs0.ne', ht0.ne']
  have hsub : HasDerivAt (fun s => 1 - s) (-1) s :=
    ((hasDerivAt_const s (1 : ℝ)).sub (hasDerivAt_id s)).congr_deriv (by ring)
  have hlog2 : HasDerivAt (fun s => Real.log ((1 - s) / (1 - t))) (-(1 / (1 - s))) s := by
    have hdiv : HasDerivAt (fun s => (1 - s) / (1 - t)) (-1 / (1 - t)) s := hsub.div_const (1 - t)
    have h := hdiv.log (div_pos h1s h1t).ne'
    convert h using 1
    field_simp [h1s.ne', h1t.ne']
  have hterm1 : HasDerivAt (fun s => s * Real.log (s / t))
      (1 * Real.log (s / t) + s * (1 / s)) s :=
    (hasDerivAt_id s).mul hlog1
  have hterm2 : HasDerivAt (fun s => (1 - s) * Real.log ((1 - s) / (1 - t)))
      (-1 * Real.log ((1 - s) / (1 - t)) + (1 - s) * -(1 / (1 - s))) s :=
    hsub.mul hlog2
  refine (hterm1.add hterm2).congr_deriv ?_
  unfold logit
  rw [Real.log_div hs0.ne' ht0.ne', Real.log_div h1s.ne' h1t.ne',
    Real.log_div hs0.ne' h1s.ne', Real.log_div ht0.ne' h1t.ne']
  field_simp [hs0.ne', h1s.ne']
  ring

section EOSBias

/-- EOS stopping mass under common bias `a`: `s(a) = e^a Z_E / (e^a Z_E + Z_C)`. -/
noncomputable def stopMass (Z_E Z_C a : ℝ) : ℝ :=
  Real.exp a * Z_E / (Real.exp a * Z_E + Z_C)

theorem stopMass_pos {Z_E Z_C : ℝ} (hZE : 0 < Z_E) (hZC : 0 < Z_C) (a : ℝ) :
    0 < stopMass Z_E Z_C a :=
  div_pos (mul_pos (Real.exp_pos a) hZE) (add_pos (mul_pos (Real.exp_pos a) hZE) hZC)

theorem stopMass_lt_one {Z_E Z_C : ℝ} (hZE : 0 < Z_E) (hZC : 0 < Z_C) (a : ℝ) :
    stopMass Z_E Z_C a < 1 := by
  unfold stopMass
  rw [div_lt_one (add_pos (mul_pos (Real.exp_pos a) hZE) hZC)]
  linarith

/-- `∂_a s(a) = s(a) * (1 - s(a))`. -/
theorem hasDerivAt_stopMass {Z_E Z_C : ℝ} (hZE : 0 < Z_E) (hZC : 0 < Z_C) (a : ℝ) :
    HasDerivAt (stopMass Z_E Z_C) (stopMass Z_E Z_C a * (1 - stopMass Z_E Z_C a)) a := by
  unfold stopMass
  have hden : Real.exp a * Z_E + Z_C ≠ 0 := (add_pos (mul_pos (Real.exp_pos a) hZE) hZC).ne'
  have hnum : HasDerivAt (fun a => Real.exp a * Z_E) (Real.exp a * Z_E) a :=
    (Real.hasDerivAt_exp a).mul_const Z_E
  refine (hnum.div (hnum.add_const Z_C) hden).congr_deriv ?_
  field_simp [hden]

/-- **Grouped FKL & RKL Directional Derivatives w.r.t. Common EOS Bias `a`**:
- `∂_a ℓ_F(a) = s(a) - t`
- `∂_a ℓ_R(a) = s(a)(1 - s(a)) [logit(s(a)) - logit(t) + D_E - D_C]`. -/
theorem hasDerivAt_eos_fkl {Z_E Z_C t : ℝ} (hZE : 0 < Z_E) (hZC : 0 < Z_C)
    (ht0 : 0 < t) (ht1 : t < 1) (c_cond : ℝ) (a : ℝ) :
    HasDerivAt (fun a => bernKL t (stopMass Z_E Z_C a) + c_cond)
      (stopMass Z_E Z_C a - t) a := by
  have hs0 := stopMass_pos hZE hZC a
  have hs1 := stopMass_lt_one hZE hZC a
  have hcomp := (hasDerivAt_bernKL_snd ht0 ht1 hs0 hs1).comp a (hasDerivAt_stopMass hZE hZC a)
  have hadd : HasDerivAt (fun a => bernKL t (stopMass Z_E Z_C a) + c_cond)
      ((stopMass Z_E Z_C a - t) / (stopMass Z_E Z_C a * (1 - stopMass Z_E Z_C a)) *
        (stopMass Z_E Z_C a * (1 - stopMass Z_E Z_C a))) a :=
    hcomp.add_const c_cond
  refine hadd.congr_deriv ?_
  have hne : stopMass Z_E Z_C a * (1 - stopMass Z_E Z_C a) ≠ 0 :=
    mul_ne_zero hs0.ne' (sub_pos.mpr hs1).ne'
  exact div_mul_cancel₀ _ hne

theorem hasDerivAt_eos_rkl {Z_E Z_C t D_E D_C : ℝ} (hZE : 0 < Z_E) (hZC : 0 < Z_C)
    (ht0 : 0 < t) (ht1 : t < 1) (a : ℝ) :
    HasDerivAt
      (fun a => bernKL (stopMass Z_E Z_C a) t + stopMass Z_E Z_C a * D_E +
        (1 - stopMass Z_E Z_C a) * D_C)
      (stopMass Z_E Z_C a * (1 - stopMass Z_E Z_C a) *
        (logit (stopMass Z_E Z_C a) - logit t + D_E - D_C)) a := by
  have hs0 := stopMass_pos hZE hZC a
  have hs1 := stopMass_lt_one hZE hZC a
  have hs := hasDerivAt_stopMass hZE hZC a
  have hk := (hasDerivAt_bernKL_fst ht0 ht1 hs0 hs1).comp a hs
  have h1 := hs.mul_const D_E
  have h2 := ((hasDerivAt_const a (1 : ℝ)).sub hs).mul_const D_C
  have hsum : HasDerivAt
      (fun a => bernKL (stopMass Z_E Z_C a) t + stopMass Z_E Z_C a * D_E +
        (1 - stopMass Z_E Z_C a) * D_C)
      ((logit (stopMass Z_E Z_C a) - logit t) * (stopMass Z_E Z_C a * (1 - stopMass Z_E Z_C a)) +
        stopMass Z_E Z_C a * (1 - stopMass Z_E Z_C a) * D_E +
        (0 - stopMass Z_E Z_C a * (1 - stopMass Z_E Z_C a)) * D_C) a :=
    (hk.add h1).add h2
  refine hsum.congr_deriv ?_
  ring

end EOSBias

section GroupingIdentity

variable {ι : Type*} [DecidableEq ι]

/-- Finite KL divergence on a subset `S`. -/
noncomputable def klOn (S : Finset ι) (p q : ι → ℝ) : ℝ :=
  ∑ i ∈ S, p i * Real.log (p i / q i)

/-- Exact finite-vocabulary multi-EOS grouping decomposition (works in both FKL and RKL directions). -/
theorem kl_grouping_identity {E C : Finset ι} (hdisj : Disjoint E C)
    (p q p_E p_C q_E q_C : ι → ℝ) (s t : ℝ)
    (hs0 : 0 < s) (hs1 : s < 1) (ht0 : 0 < t) (ht1 : t < 1)
    (hpE : ∀ i ∈ E, p i = s * p_E i) (hpC : ∀ i ∈ C, p i = (1 - s) * p_C i)
    (hqE : ∀ i ∈ E, q i = t * q_E i) (hqC : ∀ i ∈ C, q i = (1 - t) * q_C i)
    (hpE_pos : ∀ i ∈ E, 0 < p_E i) (hpC_pos : ∀ i ∈ C, 0 < p_C i)
    (hqE_pos : ∀ i ∈ E, 0 < q_E i) (hqC_pos : ∀ i ∈ C, 0 < q_C i)
    (hsum_pE : ∑ i ∈ E, p_E i = 1) (hsum_pC : ∑ i ∈ C, p_C i = 1) :
    klOn (E ∪ C) p q = bernKL s t + s * klOn E p_E q_E + (1 - s) * klOn C p_C q_C := by
  have h1s : 0 < 1 - s := sub_pos.mpr hs1
  have h1t : 0 < 1 - t := sub_pos.mpr ht1
  have hsplitE : klOn E p q = s * Real.log (s / t) + s * klOn E p_E q_E := by
    unfold klOn
    calc ∑ i ∈ E, p i * Real.log (p i / q i)
        = ∑ i ∈ E, (s * p_E i) * (Real.log (s / t) + Real.log (p_E i / q_E i)) := by
            apply Finset.sum_congr rfl
            intro i hi
            rw [hpE i hi, hqE i hi]
            have hfrac : s * p_E i / (t * q_E i) = (s / t) * (p_E i / q_E i) := by ring
            rw [hfrac, Real.log_mul (div_pos hs0 ht0).ne' (div_pos (hpE_pos i hi) (hqE_pos i hi)).ne']
      _ = ∑ i ∈ E, (p_E i * (s * Real.log (s / t)) + s * (p_E i * Real.log (p_E i / q_E i))) := by
            apply Finset.sum_congr rfl; intro i _; ring
      _ = (∑ i ∈ E, p_E i) * (s * Real.log (s / t)) +
            s * ∑ i ∈ E, p_E i * Real.log (p_E i / q_E i) := by
            rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum]
      _ = s * Real.log (s / t) + s * ∑ i ∈ E, p_E i * Real.log (p_E i / q_E i) := by
            rw [hsum_pE, one_mul]
  have hsplitC : klOn C p q = (1 - s) * Real.log ((1 - s) / (1 - t)) + (1 - s) * klOn C p_C q_C := by
    unfold klOn
    calc ∑ i ∈ C, p i * Real.log (p i / q i)
        = ∑ i ∈ C, ((1 - s) * p_C i) * (Real.log ((1 - s) / (1 - t)) + Real.log (p_C i / q_C i)) := by
            apply Finset.sum_congr rfl
            intro i hi
            rw [hpC i hi, hqC i hi]
            have hfrac : (1 - s) * p_C i / ((1 - t) * q_C i) =
                ((1 - s) / (1 - t)) * (p_C i / q_C i) := by
              rw [div_mul_div_comm]
            rw [hfrac, Real.log_mul (div_pos h1s h1t).ne' (div_pos (hpC_pos i hi) (hqC_pos i hi)).ne']
      _ = ∑ i ∈ C, (p_C i * ((1 - s) * Real.log ((1 - s) / (1 - t))) +
            (1 - s) * (p_C i * Real.log (p_C i / q_C i))) := by
            apply Finset.sum_congr rfl; intro i _; ring
      _ = (∑ i ∈ C, p_C i) * ((1 - s) * Real.log ((1 - s) / (1 - t))) +
            (1 - s) * ∑ i ∈ C, p_C i * Real.log (p_C i / q_C i) := by
            rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum]
      _ = (1 - s) * Real.log ((1 - s) / (1 - t)) +
            (1 - s) * ∑ i ∈ C, p_C i * Real.log (p_C i / q_C i) := by
            rw [hsum_pC, one_mul]
  change (∑ i ∈ E ∪ C, p i * Real.log (p i / q i)) = _
  rw [Finset.sum_union hdisj]
  change klOn E p q + klOn C p q = _
  rw [hsplitE, hsplitC]
  unfold bernKL
  ring

end GroupingIdentity

section Asymptotics
theorem fkl_stop_deriv_tendsto (t : ℝ) :
    Tendsto (fun s : ℝ => s - t) (nhdsWithin 0 (Set.Ioi 0)) (nhds (-t)) := by
  have h : Tendsto (fun s : ℝ => s - t) (nhds 0) (nhds (0 - t)) :=
    tendsto_id.sub tendsto_const_nhds
  simpa using h.mono_left nhdsWithin_le_nhds

theorem rkl_stop_deriv_tendsto {t M : ℝ} (δ : ℝ → ℝ) (hbound : ∀ s, |δ s| ≤ M) :
    Tendsto (fun s : ℝ => s * (1 - s) * (logit s - logit t + δ s))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
  have hs : Tendsto (fun s : ℝ => s) (𝓝[>] 0) (𝓝 0) :=
    tendsto_id.mono_left nhdsWithin_le_nhds
  have ho : Tendsto (fun s : ℝ => 1 - s) (𝓝[>] 0) (𝓝 1) := by
    simpa using (tendsto_const_nhds (x := (1:ℝ))).sub hs
  have hlog : Tendsto (fun s : ℝ => s * Real.log s) (𝓝[>] 0) (𝓝 0) := by
    simpa [Function.comp_def] using Real.continuous_mul_log.continuousAt.tendsto.comp hs
  have hlog' : Tendsto (fun s : ℝ => Real.log (1-s)) (𝓝[>] 0) (𝓝 0) := by
    simpa [Function.comp_def] using (Real.continuousAt_log (by norm_num : (1:ℝ) ≠ 0)).tendsto.comp ho
  have err : Tendsto (fun s => s * δ s) (𝓝[>] 0) (𝓝 0) := by
    refine squeeze_zero_norm' ?_ (by simpa using hs.mul_const M)
    filter_upwards [self_mem_nhdsWithin] with s (h : 0 < s)
    rw [Real.norm_eq_abs, abs_mul, abs_of_pos h]
    exact mul_le_mul_of_nonneg_left (hbound s) h.le
  have sum := ho.mul (((hlog.sub (hs.mul hlog')).sub (hs.mul_const (logit t))).add err)
  simp only [zero_mul, sub_zero, add_zero, mul_zero] at sum
  refine sum.congr' ?_
  filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with s h
  unfold logit
  rw [Real.log_div h.1.ne' (sub_pos.mpr h.2).ne']
  ring

end Asymptotics
end EOS
open EOS

def rev (t : ℝ) (δ : ℝ → ℝ) (s : ℝ) := s*(1-s)*(logit s - logit t + δ s)
def mix (w u v : ℝ) := w*u+(1-w)*v


/-- Exact branch mass from weighted token totals, allowing unequal lengths
within each group. The same denominator weights a signed gradient coordinate. -/
theorem batch_mass {v G B : ℝ} (hv : v ∈ Ioo (0:ℝ) 1) (hG : 0 < G) (hB : 0 < B)
    (u w : ℝ) :
    let k := (B/(1-v)) / (G/v)
    phi k v = G/(G+B) ∧ (u+w)/(G+B) = mix (phi k v) (u/G) (w/B) := by
  have hg := div_pos hG hv.1
  have hn := sub_pos.mpr hv.2
  dsimp only
  rw [← branch_share _ _ hg, div_mul_cancel₀ _ hv.1.ne', div_mul_cancel₀ _ hn.ne']
  refine ⟨rfl,?_⟩
  unfold mix
  field_simp
  ring

theorem finite_token_mean {ι : Type*} [DecidableEq ι] (G B : Finset ι) (hd : Disjoint G B)
    (mass len total : ι → ℝ) (hv : (∑ i ∈ G, mass i) ∈ Ioo (0:ℝ) 1)
    (hn : ∑ i ∈ G ∪ B, mass i = 1)
    (hG : 0 < ∑ i ∈ G, mass i * len i) (hB : 0 < ∑ i ∈ B, mass i * len i) :
    let L := fun (S : Finset ι) => ∑ i ∈ S, mass i * len i
    let A := fun (S : Finset ι) => ∑ i ∈ S, mass i * total i
    let v := ∑ i ∈ G, mass i
    let k := (L B / (∑ i ∈ B, mass i)) / (L G / v)
    phi k v = L G / L (G ∪ B) ∧
      A (G ∪ B) / L (G ∪ B) = mix (phi k v) (A G / L G) (A B / L B) := by
  rw [Finset.sum_union hd] at hn
  have hb : ∑ i ∈ B, mass i = 1 - ∑ i ∈ G, mass i := by linarith
  dsimp only
  rw [Finset.sum_union hd,Finset.sum_union hd,hb]
  exact batch_mass hv hG hB _ _

theorem mix_deriv {F G : ℝ → ℝ} {u v : ℝ} (hf : HasDerivAt F u a) (hg : HasDerivAt G v a)
    (w : ℝ) : HasDerivAt (fun z => mix w (F z) (G z)) (mix w u v) a :=
  (hf.const_mul w).add (hg.const_mul (1-w))

theorem frozen_fkl (g x s : ℝ) :
    -mix (W g x) (s-49/50) (s-29/50) = T g x-s := by unfold mix T; ring

/-- Projected EOS-row SGD on two frozen prefix features. -/
theorem head_step {ι : Type*} [Fintype ι] (row G B probe : ι → ℝ)
    (w η u v : ℝ) :
    (∑ i, (row i - η*mix w (u*G i) (v*B i))*probe i) - (∑ i, row i*probe i) =
      -η*mix w (u*∑ i, G i*probe i) (v*∑ i, B i*probe i) := by
  unfold mix
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intros
  ring

/-- No continuity or upper bound is needed on the length ratio. -/
theorem warp_vanish (k : ℝ → ℝ) (hk : ∀ s, 1 ≤ k s) :
    Tendsto (fun s => W (k s) s) (𝓝[>] 0) (𝓝 0) := by
  have hm : Tendsto M (𝓝[>] 0) (𝓝 0) := by
    simpa [M] using (M_deriv 0).continuousAt.tendsto.mono_left
      (nhdsWithin_le_nhds (s := Ioi (0:ℝ)))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hm ?_ ?_
  · filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with s hs
    exact (phi_range (hk s) (M_range (Ioo_subset_Icc_self hs))).1
  · filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with s hs
    unfold W
    rcases (hk s).eq_or_lt with e|e
    · rw [← e,phi_one]
    · exact (phi_drop le_rfl e (M_inside hs)).le.trans (phi_one _).le

def fieldF (k : ℝ → ℝ) (tG tB β s : ℝ) :=
  -mix (W (k s) s) (s-tG) (s-tB) - β*(1-W (k s) s)

def fieldR (k δG δB : ℝ → ℝ) (tG tB β s : ℝ) :=
  -mix (W (k s) s) (rev tG δG s) (rev tB δB s) - β*(1-W (k s) s)

theorem stopping_coupling {k δG δB : ℝ → ℝ} {K : ℝ}
    (hk : ∀ s, 1 ≤ k s) (hG : ∀ s, |δG s| ≤ K) (hB : ∀ s, |δB s| ≤ K)
    (tG tB β : ℝ) :
    Tendsto (fieldF k tG tB β) (𝓝[>] 0) (𝓝 (tB-β)) ∧
    Tendsto (fieldR k δG δB tG tB β) (𝓝[>] 0) (𝓝 (-β)) := by
  have w := warp_vanish k hk
  have o := (tendsto_const_nhds (x := (1:ℝ))).sub w
  have drag := o.const_mul β
  have rG := rkl_stop_deriv_tendsto (t := tG) δG hG
  have rB := rkl_stop_deriv_tendsto (t := tB) δB hB
  constructor
  · have l := ((w.mul (fkl_stop_deriv_tendsto tG)).add
      (o.mul (fkl_stop_deriv_tendsto tB))).neg.sub drag
    simp only [zero_mul,sub_zero,one_mul,zero_add,neg_neg,mul_one] at l
    exact l
  · have l := ((w.mul rG).add (o.mul rB)).neg.sub drag
    simp only [mul_zero,add_zero,neg_zero,sub_zero,zero_sub,mul_one] at l
    exact l

theorem opposite_drift {k δG δB : ℝ → ℝ} {K tG tB β : ℝ}
    (hk : ∀ s, 1 ≤ k s) (hG : ∀ s, |δG s| ≤ K) (hB : ∀ s, |δB s| ≤ K)
    (hb : 0 < β) (ht : β < tB) :
    ∀ᶠ s in 𝓝[>] 0, 0 < fieldF k tG tB β s ∧ fieldR k δG δB tG tB β s < 0 := by
  obtain ⟨u,v⟩ := stopping_coupling hk hG hB tG tB β
  exact (u.eventually (lt_mem_nhds (sub_pos.mpr ht))).and
    (v.eventually (gt_mem_nhds (neg_neg_of_pos hb)))

theorem drag_increases {β : ℝ} (hb : 0 < β) (hg : 1 ≤ g) (hh : g < h)
    (hx : x ∈ Ioo (0:ℝ) 1) : β*(1-W g x) < β*(1-W h x) :=
  mul_lt_mul_of_pos_left (sub_lt_sub_left (phi_drop hg hh (M_inside hx)) 1) hb


theorem fkl_floor {k : ℝ → ℝ} (hk : ∀ s, 1 ≤ k s) {tB : ℝ} (ht : 0 < tB) (tG : ℝ) :
    ∀ᶠ s in 𝓝[>] 0, tB/2 < fieldF k tG tB 0 s := by
  have hd : ∀ _ : ℝ, |(0:ℝ)| ≤ 0 := fun _ => by norm_num
  have l := (stopping_coupling hk hd hd tG tB 0).1
  exact l.eventually (lt_mem_nhds (by linarith : tB/2 < tB-0))

theorem cap_mean_counterexample :
    let ratio := fun C : ℝ => min 8 C / ((min 1 C + min 11 C)/2)
    ratio 11 = 4/3 ∧ ratio 8 = 16/9 ∧ ratio 11 < ratio 8 := by
  norm_num

theorem spike_and_recovery (hx : x ∈ I) (hm : 0 ≤ a) (hl : a < 1) (hb : 1 ≤ d) :
    ∃ p ∈ I, 9/10 < p ∧ T 1 p = p ∧ state (T 1) a d x 1 = 0 ∧
      Tendsto (state (T 1) a d x) atTop (𝓝 p) := by
  obtain ⟨p,hp,e,u,_⟩ := seq_global
  have c : ContinuousOn (f 1) I := (T_cont le_rfl).sub continuousOn_id
  obtain ⟨r,hr,er⟩ := intermediate_value_Ioo' (show (9/10:ℝ) ≤ 1 by norm_num)
    (c.mono (Icc_subset_Icc (by norm_num) le_rfl))
    (show (0:ℝ) ∈ Ioo _ _ by norm_num [f,T,W,M,phi,D])
  have eq := u r ⟨by linarith [hr.1],hr.2.le⟩ (sub_eq_zero.mp er)
  exact ⟨p,hp,hr.1.trans_eq eq,e,shock_zero (T_maps le_rfl) hx hb _,
    (excitable_vs_bistable (T_mono le_rfl) (T_cont le_rfl) (T_maps le_rfl) hx hm hl
      (zero_le_one.trans hb)).2.1 p hp e u⟩

-- audit
#print axioms exponent_range
#print axioms exponent_mono
#print axioms branch_share
#print axioms weighted_share
#print axioms den
#print axioms phi_ends
#print axioms phi_one
#print axioms length_warp
#print axioms phi_strict
#print axioms phi_range
#print axioms phi_convex
#print axioms phi_peak
#print axioms linear_gain
#print axioms half_shift
#print axioms shape_at_half
#print axioms phi_drop
#print axioms general_counterexample
#print axioms linear_warp_no_three
#print axioms M_deriv
#print axioms M_strict
#print axioms M_range
#print axioms M_inside
#print axioms W_deriv
#print axioms W_strict
#print axioms W_cont
#print axioms W_peak
#print axioms W_reflect
#print axioms slope_identity
#print axioms slope_rise
#print axioms gain_amplification
#print axioms square_slope
#print axioms cubic_peak_bounds
#print axioms seq_gain
#print axioms T_mono
#print axioms T_maps
#print axioms T_cont
#print axioms f_drop
#print axioms sharp_gain
#print axioms token_supercritical
#print axioms seq_lipschitz
#print axioms seq_global
#print axioms clear_den
#print axioms warp_signs
#print axioms warp_bistable_cert
#print axioms Triple.inside
#print axioms Triple.factor
#print axioms Triple.sign
#print axioms Triple.exact_roots
#print axioms Triple.directions
#print axioms attracts
#print axioms Triple.basins
#print axioms H_root
#print axioms Triple.H_signs
#print axioms H_between
#print axioms middle_moves
#print axioms warm_solution
#print axioms warm_iff
#print axioms warm_domain
#print axioms switch_iff
#print axioms threshold_increases
#print axioms threshold_example
#print axioms cap_mono
#print axioms cap_eliminates
#print axioms barrier_step
#print axioms decay
#print axioms shock_zero
#print axioms shock_range
#print axioms shock_lock
#print axioms shock_limit
#print axioms excitable_vs_bistable
#print axioms recovery_threshold
#print axioms shock_selects_low
#print axioms EOS.hasDerivAt_bernKL_snd
#print axioms EOS.hasDerivAt_bernKL_fst
#print axioms EOS.stopMass_pos
#print axioms EOS.stopMass_lt_one
#print axioms EOS.hasDerivAt_stopMass
#print axioms EOS.hasDerivAt_eos_fkl
#print axioms EOS.hasDerivAt_eos_rkl
#print axioms EOS.kl_grouping_identity
#print axioms EOS.fkl_stop_deriv_tendsto
#print axioms EOS.rkl_stop_deriv_tendsto
#print axioms batch_mass
#print axioms finite_token_mean
#print axioms mix_deriv
#print axioms frozen_fkl
#print axioms head_step
#print axioms warp_vanish
#print axioms stopping_coupling
#print axioms opposite_drift
#print axioms drag_increases
#print axioms fkl_floor
#print axioms cap_mean_counterexample
#print axioms spike_and_recovery

end Paper1Theory.Thm1LLM
end
