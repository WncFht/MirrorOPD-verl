module

public import Mathlib.Analysis.Matrix.Order
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Module
import Mathlib.Tactic.NoncommRing
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
Finite-dimensional identities for a linear diffusion with drift -B and noise covariance 2D.
The stochastic interpretation is separate from the matrix hypotheses below.
All transposes and diffusion weights are in one fixed real coordinate system.
-/

noncomputable section
open Matrix
open scoped MatrixOrder Matrix.Norms.L2Operator

namespace Paper1Theory.OPDThermodynamics

variable {n : Type*} [Fintype n] [DecidableEq n]
variable {B D V H Ω X Y : Matrix n n ℝ}

/-- The certificate is just the two positive definite matrices and the Lyapunov identity. -/
structure OU (B D V : Matrix n n ℝ) : Prop where
  diff : D.PosDef
  cov : V.PosDef
  lyap : B * V + V * Bᵀ = D + D

def Q (B D V : Matrix n n ℝ) : Matrix n n ℝ := B * V - D

def epr (B D V : Matrix n n ℝ) : ℝ := trace ((Q B D V)ᵀ * D⁻¹ * Q B D V * V⁻¹)

def violation (B D V : Matrix n n ℝ) : Matrix n n ℝ := V - B⁻¹ * D

omit [Fintype n] [DecidableEq n] in
lemma sym (h : X.PosDef) : Xᵀ = X := by
  simpa only [conjTranspose_eq_transpose_of_trivial] using h.isHermitian.eq

lemma unitDet (h : X.PosDef) : IsUnit X.det := (isUnit_iff_isUnit_det _).mp h.isUnit

omit [DecidableEq n] in
lemma skewTrace (hx : Xᵀ = X) (hy : Yᵀ = -Y) : trace (X * Y) = 0 := by
  have h := trace_transpose_mul X Y
  rw [hx, hy, mul_neg, trace_neg] at h
  linarith

omit [DecidableEq n] in
lemma skewDot (hy : Yᵀ = -Y) (v : n → ℝ) : v ⬝ᵥ Y *ᵥ v = 0 := by
  have h : v ⬝ᵥ Y *ᵥ v = -(v ⬝ᵥ Y *ᵥ v) := by
    calc
      _ = (Yᵀ *ᵥ v) ⬝ᵥ v := by rw [mulVec_transpose, dotProduct_mulVec]
      _ = _ := by rw [hy, neg_mulVec, neg_dotProduct, dotProduct_comm]
  linarith

/-- A trace square weighted on both sides is faithful, even for a singular X. -/
lemma weightedSquare (hd : D.PosDef) (hv : V.PosDef) (X : Matrix n n ℝ) :
    0 ≤ trace (Xᵀ * D * X * V) ∧ (trace (Xᵀ * D * X * V) = 0 ↔ X = 0) := by
  obtain ⟨U, hu, eu⟩ := CStarAlgebra.isStrictlyPositive_iff_eq_star_mul_self.mp hd.isStrictlyPositive
  obtain ⟨W, hw, ew⟩ := CStarAlgebra.isStrictlyPositive_iff_eq_star_mul_self.mp hv.isStrictlyPositive
  have eq : trace (Xᵀ * D * X * V) = trace ((U * X * Wᴴ)ᴴ * (U * X * Wᴴ)) := by
    rw [eu, ew, star_eq_conjTranspose, star_eq_conjTranspose, ← Matrix.mul_assoc,
      trace_mul_comm _ W]
    simp only [transpose_mul, transpose_transpose, Matrix.mul_assoc,
      conjTranspose_eq_transpose_of_trivial]
  rw [eq, trace_conjTranspose_mul_self_eq_zero_iff]
  refine ⟨(posSemidef_conjTranspose_mul_self _).trace_nonneg, ?_⟩
  have hw' : IsUnit Wᴴ := hw.star
  constructor
  · intro h
    apply hu.mul_right_inj.mp
    apply hw'.mul_left_inj.mp
    rw [h, mul_zero, zero_mul]
  · rintro rfl
    rw [mul_zero, zero_mul]


theorem T1 (p : OU B D V) :
    (Q B D V)ᵀ = -Q B D V ∧ B = (D + Q B D V) * V⁻¹ ∧
    B * Q B D V + Q B D V * Bᵀ = B * D - D * Bᵀ := by
  have e : V * Bᵀ = D + D - B * V := by rw [← p.lyap]; abel
  unfold Q
  refine ⟨?_, ?_, ?_⟩
  · rw [transpose_sub, transpose_mul, sym p.cov, sym p.diff, e]
    abel
  · rw [add_sub_cancel, mul_nonsing_inv_cancel_right _ _ (unitDet p.cov)]
  · rw [sub_mul, Matrix.mul_assoc B V, e]
    noncomm_ring

/-- The SPD certificate already forces B to be a unit. -/
lemma driftUnit (p : OU B D V) : IsUnit B := by
  have unit : IsUnit (B * V) := by
    apply mulVec_injective_iff_isUnit.mp
    intro x y h
    by_contra hne
    have hz : (B * V) *ᵥ (x - y) = 0 := by rw [mulVec_sub, h, sub_self]
    have hp := p.diff.dotProduct_mulVec_pos (sub_ne_zero.mpr hne)
    have he := skewDot (T1 p).1 (x - y)
    simp only [Q, sub_mulVec, hz, zero_sub, dotProduct_neg] at he
    simp only [star_trivial] at hp
    linarith
  exact (IsUnit.mul_iff.mp unit).1

theorem T3_positive (p : OU B D V) :
    0 ≤ epr B D V ∧ (epr B D V = 0 ↔ Q B D V = 0) :=
  weightedSquare p.diff.inv p.cov.inv _

theorem T3_trace (p : OU B D V) :
    epr B D V = trace (Bᵀ * D⁻¹ * Q B D V) := by
  have h : V⁻¹ * (Q B D V)ᵀ = Bᵀ - V⁻¹ * D := by
    rw [Q, transpose_sub, transpose_mul, sym p.cov, sym p.diff, mul_sub,
      nonsing_inv_mul_cancel_left _ _ (unitDet p.cov)]
  unfold epr
  rw [trace_mul_comm _ V⁻¹, ← Matrix.mul_assoc, ← Matrix.mul_assoc, h,
    sub_mul, sub_mul, trace_sub, mul_nonsing_inv_cancel_right _ _ (unitDet p.diff),
    skewTrace (sym p.cov.inv) (T1 p).1, sub_zero]

theorem T3_negativeTrace (p : OU B D V) :
    epr B D V = -trace (D⁻¹ * B * Q B D V) := by
  rw [T3_trace p, ← trace_transpose, transpose_mul, transpose_mul, transpose_transpose,
    sym p.diff.inv, (T1 p).1, neg_mul, trace_neg, trace_mul_comm, Matrix.mul_assoc]

theorem T3_FDT (p : OU B D V) :
    violation B D V = B⁻¹ * Q B D V ∧
    epr B D V = trace (Bᵀ * D⁻¹ * B * violation B D V) := by
  have hb := (isUnit_iff_isUnit_det _).mp (driftUnit p)
  have hi : violation B D V = B⁻¹ * Q B D V := by
    rw [violation, Q, mul_sub, nonsing_inv_mul_cancel_left _ _ hb]
  refine ⟨hi, ?_⟩
  rw [hi, ← Matrix.mul_assoc, mul_nonsing_inv_cancel_right _ _ hb, T3_trace p]

theorem T3_covariance (p : OU B D V) :
    epr B D V = trace (D⁻¹ * B * V * Bᵀ) - trace B := by
  rw [T3_trace p, Q, mul_sub, trace_sub, nonsing_inv_mul_cancel_right _ _ (unitDet p.diff),
    trace_transpose, trace_mul_comm _ Bᵀ, Matrix.mul_assoc Bᵀ D⁻¹, Matrix.mul_assoc D⁻¹]

theorem T3_commutator (p : OU B D V) :
    epr B D V = (1 / 2 : ℝ) * trace ((B * D - D * Bᵀ) * D⁻¹ * (Q B D V)ᵀ * D⁻¹) := by
  rw [trace_mul_comm _ D⁻¹, (T1 p).1, mul_neg, mul_neg, trace_neg, ← Matrix.mul_assoc,
    ← Matrix.mul_assoc, mul_sub, sub_mul, nonsing_inv_mul_cancel_left _ _ (unitDet p.diff),
    ← Matrix.mul_assoc D⁻¹ B D, mul_nonsing_inv_cancel_right _ _ (unitDet p.diff),
    sub_mul, trace_sub, ← T3_trace p, ← neg_eq_iff_eq_neg.mpr (T3_negativeTrace p)]
  ring

/-- Detailed balance uses no postulated uniqueness or invertibility of the drift. -/
theorem T2 (p : OU B D V) :
    (Q B D V = 0 ↔ B * V = V * Bᵀ) ∧
    (Q B D V = 0 ↔ B * D = D * Bᵀ) ∧
    (Q B D V = 0 ↔ V = B⁻¹ * D) := by
  refine ⟨⟨fun hz => ?_, fun h => ?_⟩, ⟨fun hz => ?_, fun h => ?_⟩, ?_⟩
  · have e := congrArg Matrix.transpose hz
    rw [Q, transpose_sub, transpose_mul, sym p.cov, sym p.diff, transpose_zero, sub_eq_zero] at e
    exact (sub_eq_zero.mp hz).trans e.symm
  · apply sub_eq_zero.mpr
    ext i j
    have he := p.lyap
    rw [← h] at he
    have a : (B * V + B * V) i j = (D + D) i j := congrArg (fun Z : Matrix n n ℝ => Z i j) he
    simp only [Matrix.add_apply] at a
    linarith
  · apply sub_eq_zero.mp
    rw [← (T1 p).2.2, hz, zero_mul, mul_zero, add_zero]
  · have he : D⁻¹ * B = Bᵀ * D⁻¹ := by
      apply p.diff.isUnit.mul_left_inj.mp
      rw [nonsing_inv_mul_cancel_right _ _ (unitDet p.diff), Matrix.mul_assoc, h,
        nonsing_inv_mul_cancel_left _ _ (unitDet p.diff)]
    apply (T3_positive p).2.mp
    rw [T3_trace p]
    exact skewTrace (by rw [transpose_mul, transpose_transpose, sym p.diff.inv, he]) (T1 p).1
  · rw [← sub_eq_zero (a := V), ← show violation B D V = V - B⁻¹ * D from rfl,
      (T3_FDT p).1]
    have hi : IsUnit B⁻¹ := IsUnit.of_mul_eq_one B
      (nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).mp (driftUnit p)))
    rw [← hi.mul_right_inj (b := Q B D V) (c := 0), mul_zero]

section TwoDimensional

local notation "Plane" => Matrix (Fin 2) (Fin 2) ℝ

/-- Elimination in the full plane, including correlated noise. -/
theorem T4_det {B D V : Plane} (p : OU B D V) (hb : 0 < trace B) :
    epr B D V = (B * D - D * Bᵀ).det / (D.det * trace B) := by
  have hq := (T1 p).1
  have ha (i j : Fin 2) : Q B D V j i = -Q B D V i j :=
    congrArg (fun Z : Plane => Z i j) hq
  have h0 (i : Fin 2) : Q B D V i i = 0 := by linarith [ha i i]
  have hd : D 1 0 = D 0 1 := congrArg (fun Z : Plane => Z 0 1) (sym p.diff)
  have h : (B * Q B D V + Q B D V * Bᵀ) 0 1 = (B * D - D * Bᵀ) 0 1 :=
    congrArg (fun Z : Plane => Z 0 1) (T1 p).2.2
  simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two, h0] at h
  have htr : trace B * Q B D V 0 1 = (B * D - D * Bᵀ) 0 1 := by
    simp only [trace_fin_two, Matrix.sub_apply, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two]
    linarith
  have he : epr B D V = (B * D - D * Bᵀ) 0 1 * Q B D V 0 1 / D.det := by
    rw [T3_trace p, inv_def, Ring.inverse_eq_inv, adjugate_fin_two]
    simp [trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two, h0, ha 0 1, hd]
    ring
  have hdet : (B * D - D * Bᵀ).det = (B * D - D * Bᵀ) 0 1 ^ 2 := by
    simp only [det_fin_two, Matrix.sub_apply, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two, hd]
    ring
  rw [he, hdet, ← htr]
  have hd' := p.diff.det_pos
  field_simp

def drift2 (a b g w : ℝ) : Plane := !![a, g + w; g - w, b]
def noise2 (d f : ℝ) : Plane := !![d, 0; 0, f]

variable {a b d f g w : ℝ} {W : Plane}

theorem T4 (p : OU (drift2 a b g w) (noise2 d f) W) (ht : 0 < a + b) :
    epr (drift2 a b g w) (noise2 d f) W =
      (w * (d + f) + g * (f - d)) ^ 2 / (d * f * (a + b)) := by
  rw [T4_det p (by simpa [drift2, trace_fin_two] using ht)]
  simp only [trace_fin_two, det_fin_two, Matrix.sub_apply, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two]
  simp [drift2, noise2]
  ring

theorem T4_isotropic (p : OU (drift2 a b g w) (noise2 d d) W) (ht : 0 < a + b)
    (hd : 0 < d) (hw : w ≠ 0) :
    epr (drift2 a b g w) (noise2 d d) W = 4 * w ^ 2 / (a + b) ∧
    0 < epr (drift2 a b g w) (noise2 d d) W := by
  have eq : epr (drift2 a b g w) (noise2 d d) W = 4 * w ^ 2 / (a + b) := by
    rw [T4 p ht]
    field_simp
    ring
  rw [eq]
  exact ⟨rfl, by positivity⟩

theorem T4_noCurl (p : OU (drift2 a b g 0) (noise2 d f) W) (ht : 0 < a + b)
    (hd : 0 < d) (hf : 0 < f) :
    0 < epr (drift2 a b g 0) (noise2 d f) W ↔ g ≠ 0 ∧ f ≠ d := by
  rw [T4 p ht, zero_mul, zero_add, div_pos_iff_of_pos_right (by positivity), sq_pos_iff,
    mul_ne_zero_iff, sub_ne_zero]

end TwoDimensional

section Spectral

/-- Squared Frobenius norm, distinct from the scoped Euclidean operator norm. -/
def fro2 (X : Matrix n n ℝ) : ℝ := trace (Xᵀ * X)

omit [DecidableEq n] in
lemma fro_nonneg (X : Matrix n n ℝ) : 0 ≤ fro2 X := by
  simpa only [fro2, conjTranspose_eq_transpose_of_trivial] using
    (posSemidef_conjTranspose_mul_self X).trace_nonneg

omit [DecidableEq n] in
lemma pairSwap (X Y : Matrix n n ℝ) : trace (Xᵀ * Y) = trace (Yᵀ * X) := by
  rw [← trace_transpose, transpose_mul, transpose_transpose]

omit [DecidableEq n] in
lemma squareBound (X Y : Matrix n n ℝ) (a : ℝ) :
    2 * a * trace (Yᵀ * X) ≤ fro2 X + a ^ 2 * fro2 Y := by
  have h := fro_nonneg (X - a • Y)
  simp only [fro2, transpose_sub, transpose_smul, sub_mul, mul_sub, Matrix.smul_mul,
    Matrix.mul_smul, trace_sub, trace_smul, smul_eq_mul, pairSwap X Y] at h
  unfold fro2
  linarith

/-- Sum the Euclidean operator inequality over the columns. -/
lemma opBound (B X : Matrix n n ℝ) : fro2 (B * X) ≤ ‖B‖ ^ 2 * fro2 X := by
  have colSum (A : Matrix n n ℝ) :
      fro2 A = ∑ j, ‖WithLp.toLp 2 (A.col j)‖ ^ 2 := by
    simp only [EuclideanSpace.norm_sq_eq]
    simp [fro2, Matrix.trace, Matrix.diag, Matrix.mul_apply,
      Matrix.col, Real.norm_eq_abs, sq]
  rw [colSum, colSum, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [← mul_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) (B.l2_opNorm_mulVec (X.col i)) _

lemma coercive {l : ℝ} (hl : (H - l • (1 : Matrix n n ℝ)).PosSemidef)
    (X : Matrix n n ℝ) : l * fro2 X ≤ trace (Xᵀ * H * X) := by
  have h := (hl.conjTranspose_mul_mul_same X).trace_nonneg
  rw [conjTranspose_eq_transpose_of_trivial, mul_sub, sub_mul, trace_sub, Matrix.mul_smul,
    mul_one, Matrix.smul_mul, trace_smul, smul_eq_mul] at h
  exact sub_nonneg.mp h

omit [DecidableEq n] in
/-- Pair the skew part of B X with an arbitrary skew test matrix. -/
lemma skewPair (hx : Xᵀ = -X) (hy : Yᵀ = -Y)
    (he : B * X + X * Bᵀ = Ω + Ω) :
    trace (Yᵀ * (B * X)) = trace (Yᵀ * Ω) := by
  have h : trace (Yᵀ * (X * Bᵀ)) = trace (Yᵀ * (B * X)) := by
    rw [pairSwap Y (X * Bᵀ), transpose_mul, transpose_transpose, hx, mul_neg, neg_mul,
      trace_neg, hy, neg_mul, trace_neg, trace_mul_comm]
  have hh : trace (Yᵀ * (B * X + X * Bᵀ)) = trace (Yᵀ * (Ω + Ω)) := by rw [he]
  rw [mul_add, mul_add, trace_add, trace_add, h] at hh
  linarith

omit [DecidableEq n] in
lemma splitTrace (ho : Ωᵀ = -Ω) (X H : Matrix n n ℝ) :
    trace (Xᵀ * ((H + Ω) * X)) = trace (Xᵀ * H * X) := by
  have h : trace (Xᵀ * (Ω * X)) = 0 := by
    rw [trace_mul_cycle', ← Matrix.mul_assoc]
    exact skewTrace (by rw [transpose_mul, transpose_transpose]) ho
  rw [add_mul, mul_add, trace_add, h, add_zero, Matrix.mul_assoc]

/-- Rescale the physical circulation by the scalar diffusion s = σ². -/
def normalized (B V : Matrix n n ℝ) (s : ℝ) : Matrix n n ℝ :=
  s⁻¹ • Q B (s • 1) V

variable {s l : ℝ}

theorem T5_normalized (p : OU (H + Ω) (s • 1) V) (hs : 0 < s)
    (hh : Hᵀ = H) (ho : Ωᵀ = -Ω) :
    let P := normalized (H + Ω) V s
    Pᵀ = -P ∧ (H + Ω) * P + P * (H + Ω)ᵀ = Ω + Ω ∧
    epr (H + Ω) (s • 1) V = trace (Ωᵀ * P) := by
  dsimp only [normalized]
  refine ⟨by rw [transpose_smul, (T1 p).1, smul_neg], ?_, ?_⟩
  · rw [Matrix.mul_smul, Matrix.smul_mul, ← smul_add, (T1 p).2.2, Matrix.mul_smul,
      Matrix.smul_mul, mul_one, one_mul, ← smul_sub, inv_smul_smul₀ hs.ne',
      transpose_add, hh, ho]
    abel
  · have hi : (s • (1 : Matrix n n ℝ))⁻¹ = s⁻¹ • (1 : Matrix n n ℝ) := by
      apply inv_eq_right_inv
      rw [Matrix.mul_smul, mul_one, inv_smul_smul₀ hs.ne']
    rw [T3_trace p, hi, Matrix.mul_smul, mul_one, Matrix.smul_mul, Matrix.mul_smul,
      transpose_add, hh, add_mul, trace_smul, trace_add, skewTrace hh (T1 p).1, zero_add,
      trace_smul]

theorem T5_traces (p : OU (H + Ω) (s • 1) V) (hs : 0 < s)
    (hh : Hᵀ = H) (ho : Ωᵀ = -Ω) :
    let Z := Q (H + Ω) (s • 1) V
    epr (H + Ω) (s • 1) V = trace (Ωᵀ * Z) / s ∧
    epr (H + Ω) (s • 1) V = trace (H * Z * Zᵀ) / s ^ 2 := by
  obtain ⟨hp, he, hr⟩ := T5_normalized p hs hh ho
  have h := skewPair hp hp he
  rw [splitTrace ho, pairSwap _ Ω] at h
  refine ⟨?_, ?_⟩
  · rw [hr, normalized, Matrix.mul_smul, trace_smul, smul_eq_mul, div_eq_inv_mul]
  · rw [hr, ← h, normalized, transpose_smul, Matrix.smul_mul, Matrix.smul_mul,
      Matrix.mul_smul, trace_smul, trace_smul, smul_eq_mul, smul_eq_mul,
      ← trace_mul_cycle H, div_eq_inv_mul, ← inv_pow, sq, mul_assoc (s⁻¹)]

/-- The lower curvature bound gives uniqueness of the skew solution, hence exact
invariance under a change in scalar diffusion, not only uniform bounds. -/
theorem T5_noiseInvariant {t : ℝ} {W : Matrix n n ℝ}
    (p : OU (H + Ω) (s • 1) V) (q : OU (H + Ω) (t • 1) W)
    (hs : 0 < s) (ht : 0 < t) (hh : Hᵀ = H) (ho : Ωᵀ = -Ω)
    (hl : 0 < l) (hc : (H - l • (1 : Matrix n n ℝ)).PosSemidef) :
    epr (H + Ω) (s • 1) V = epr (H + Ω) (t • 1) W := by
  obtain ⟨hp, he, hr⟩ := T5_normalized p hs hh ho
  obtain ⟨hq, hf, hu⟩ := T5_normalized q ht hh ho
  let Z := normalized (H + Ω) V s - normalized (H + Ω) W t
  have hz : Zᵀ = -Z := by rw [show Z = _ - _ from rfl, transpose_sub, hp, hq]; abel
  have heq : (H + Ω) * Z + Z * (H + Ω)ᵀ = (0 : Matrix n n ℝ) + 0 := by
    unfold Z
    rw [mul_sub, sub_mul, sub_add_sub_comm, he, hf, sub_self, add_zero]
  have hh' := skewPair hz hz heq
  rw [splitTrace ho, mul_zero, trace_zero] at hh'
  have hfro : fro2 Z = 0 := by
    have h := coercive hc Z
    exact le_antisymm (nonpos_of_mul_nonpos_right (h.trans_eq hh') hl) (fro_nonneg Z)
  have hez : Z = 0 := trace_conjTranspose_mul_self_eq_zero_iff.mp
    (by rw [conjTranspose_eq_transpose_of_trivial]; exact hfro)
  rw [hr, hu, sub_eq_zero.mp hez]

theorem T5_sandwich [Nonempty n] (p : OU (H + Ω) (s • 1) V) (hs : 0 < s)
    (hh : Hᵀ = H) (ho : Ωᵀ = -Ω) (hl : 0 < l)
    (hc : (H - l • (1 : Matrix n n ℝ)).PosSemidef) :
    l / ‖H + Ω‖ ^ 2 * fro2 Ω ≤ epr (H + Ω) (s • 1) V ∧
    epr (H + Ω) (s • 1) V ≤ (1 / l) * fro2 Ω := by
  let P := normalized (H + Ω) V s
  obtain ⟨hp, he, hr⟩ := T5_normalized p hs hh ho
  have h := skewPair hp hp he
  rw [splitTrace ho, pairSwap _ Ω] at h
  have he' : l * fro2 P ≤ trace (Ωᵀ * P) := (coercive hc P).trans_eq h
  rw [hr]
  constructor
  · have heo := squareBound ((H + Ω) * P) Ω 1
    rw [skewPair hp ho he] at heo
    have low : fro2 Ω ≤ fro2 ((H + Ω) * P) := by unfold fro2 at *; linarith only [heo]
    have hn : 0 < ‖H + Ω‖ ^ 2 := pow_pos (norm_pos_iff.mpr (driftUnit p).ne_zero) _
    rw [div_mul_eq_mul_div, div_le_iff₀ hn]
    calc
      _ ≤ l * (‖H + Ω‖ ^ 2 * fro2 P) :=
        mul_le_mul_of_nonneg_left (low.trans (opBound _ _)) hl.le
      _ = l * fro2 P * ‖H + Ω‖ ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right he' hn.le
  · have hu := squareBound Ω P l
    rw [pairSwap P Ω] at hu
    rw [div_mul_eq_mul_div, le_div_iff₀ hl]
    linarith only [hu, mul_le_mul_of_nonneg_left he' hl.le]

theorem T5_scalar {h : ℝ} (p : OU (h • (1 : Matrix n n ℝ) + Ω) (s • 1) V)
    (hs : 0 < s) (ho : Ωᵀ = -Ω) (hh : 0 < h) :
    epr (h • 1 + Ω) (s • 1) V = (1 / h) * fro2 Ω := by
  obtain ⟨hp, he, hr⟩ := T5_normalized p hs (by rw [transpose_smul, transpose_one]) ho
  have ht := skewPair hp ho he
  rw [add_mul, Matrix.smul_mul, one_mul, mul_add, Matrix.mul_smul, trace_add, trace_smul,
    smul_eq_mul, ← Matrix.mul_assoc Ωᵀ Ω,
    skewTrace (X := Ωᵀ * Ω) (by rw [transpose_mul, transpose_transpose]) hp, add_zero] at ht
  rw [hr, div_mul_eq_mul_div, eq_div_iff hh.ne', mul_comm, ht, one_mul, fro2]

end Spectral

section Transient

variable {C R L A : Matrix n n ℝ}

def moment (μ : n → ℝ) := vecMulVec μ μ

/-- A bilinear velocity pairing, evaluated against a second moment R. -/
def flux (D X Y R : Matrix n n ℝ) := trace (Xᵀ * D⁻¹ * Y * R)

def total (B D C : Matrix n n ℝ) (μ : n → ℝ) :=
  flux D (-B + D * C⁻¹) (-B + D * C⁻¹) C + flux D (-B) (-B) (moment μ)

def excess (D V C : Matrix n n ℝ) (μ : n → ℝ) :=
  trace ((C⁻¹ - V⁻¹) * D * (C⁻¹ - V⁻¹) * C) +
  trace (V⁻¹ * D * V⁻¹ * moment μ)

def house (B D V C : Matrix n n ℝ) (μ : n → ℝ) :=
  trace (V⁻¹ * (Q B D V)ᵀ * D⁻¹ * Q B D V * V⁻¹ * (C + moment μ))

def current (B D V : Matrix n n ℝ) := -(Q B D V * V⁻¹)

omit [Fintype n] [DecidableEq n] in
lemma momentSym (μ : n → ℝ) : (moment μ)ᵀ = moment μ := transpose_vecMulVec _ _

omit [DecidableEq n] in
lemma rankOne (X Y : Matrix n n ℝ) (μ : n → ℝ) :
    trace (Xᵀ * Y * moment μ) = (X *ᵥ μ) ⬝ᵥ (Y *ᵥ μ) := by
  rw [moment, mul_vecMulVec, trace_vecMulVec, dotProduct_comm, ← mulVec_mulVec,
    dotProduct_mulVec, vecMul_transpose]

lemma fluxMean (D X : Matrix n n ℝ) (μ : n → ℝ) :
    flux D X X (moment μ) = (X *ᵥ μ) ⬝ᵥ D⁻¹ *ᵥ (X *ᵥ μ) := by
  rw [flux, Matrix.mul_assoc Xᵀ, rankOne, mulVec_mulVec]

lemma fluxSwap (hd : D.PosDef) (hr : Rᵀ = R) (X Y : Matrix n n ℝ) :
    flux D X Y R = flux D Y X R := by
  unfold flux
  rw [← trace_transpose, transpose_mul, transpose_mul, transpose_mul, transpose_transpose,
    sym hd.inv, hr, trace_mul_comm, ← Matrix.mul_assoc Yᵀ]

lemma fluxGrad (hd : D.PosDef) (hl : Lᵀ = L) (X R : Matrix n n ℝ) :
    flux D (D * L) X R = trace (L * X * R) := by
  rw [flux, transpose_mul, hl, sym hd, mul_nonsing_inv_cancel_right _ _ (unitDet hd)]

lemma fluxSplit (hd : D.PosDef) (hr : Rᵀ = R) (hl : Lᵀ = L)
    (hz : flux D (D * L) A R = 0) :
    flux D (A + D * L) (A + D * L) R =
      trace (L * D * L * R) + flux D A A R := by
  have h : flux D (D * L) (D * L) R = trace (L * D * L * R) := by
    rw [fluxGrad hd hl, Matrix.mul_assoc L D]
  have hi : flux D A (D * L) R = 0 := by rw [fluxSwap hd hr, hz]
  unfold flux at *
  simp only [transpose_add, add_mul, mul_add, trace_add]
  linarith

lemma currentCross (p : OU B D V) (hl : Lᵀ = L)
    (hs : (V⁻¹ * R * L)ᵀ = V⁻¹ * R * L) :
    flux D (D * L) (current B D V) R = 0 := by
  rw [fluxGrad p.diff hl, current, mul_neg, neg_mul, trace_neg, ← Matrix.mul_assoc,
    Matrix.mul_assoc (L * Q B D V), trace_mul_comm, ← Matrix.mul_assoc,
    skewTrace hs (T1 p).1, neg_zero]

theorem T6_cross (p : OU B D V) (hc : C.PosDef) (μ : n → ℝ) :
    flux D (D * (C⁻¹ - V⁻¹)) (current B D V) C = 0 ∧
    flux D (D * (-V⁻¹)) (current B D V) (moment μ) = 0 := by
  constructor
  · apply currentCross p (by rw [transpose_sub, sym hc.inv, sym p.cov.inv])
    rw [mul_sub, mul_nonsing_inv_cancel_right _ _ (unitDet hc), transpose_sub,
      transpose_mul, transpose_mul, sym hc, sym p.cov.inv, Matrix.mul_assoc]
  · apply currentCross p (by rw [transpose_neg, sym p.cov.inv])
    rw [mul_neg, transpose_neg, transpose_mul, transpose_mul, sym p.cov.inv,
      momentSym, Matrix.mul_assoc]

lemma currentIdentities (p : OU B D V) (C : Matrix n n ℝ) :
    -B + D * C⁻¹ = current B D V + D * (C⁻¹ - V⁻¹) ∧
    -B = current B D V + D * (-V⁻¹) := by
  have h : -B = current B D V + D * (-V⁻¹) := by
    unfold current
    calc
      -B = -((D + Q B D V) * V⁻¹) := congrArg Neg.neg (T1 p).2.1
      _ = _ := by rw [add_mul, mul_neg]; abel
  exact ⟨by rw [h, mul_neg, mul_sub]; abel, h⟩

lemma houseFlux (p : OU B D V) (C : Matrix n n ℝ) (μ : n → ℝ) :
    house B D V C μ = flux D (current B D V) (current B D V) C +
      flux D (current B D V) (current B D V) (moment μ) := by
  unfold house flux current
  rw [transpose_neg, transpose_mul, sym p.cov.inv, neg_mul, neg_mul_neg,
    ← Matrix.mul_assoc, mul_add, trace_add]

/-- Independent total and two components for a non-centred Gaussian. -/
theorem T6_split (p : OU B D V) (hc : C.PosDef) (μ : n → ℝ) :
    total B D C μ = excess D V C μ + house B D V C μ := by
  obtain ⟨hz, hy⟩ := T6_cross p hc μ
  obtain ⟨hx, hm⟩ := currentIdentities p C
  have h1 := fluxSplit p.diff (sym hc) (by rw [transpose_sub, sym hc.inv, sym p.cov.inv]) hz
  have h2 := fluxSplit p.diff (momentSym μ) (by rw [transpose_neg, sym p.cov.inv]) hy
  rw [neg_mul, neg_mul_neg] at h2
  rw [total, hx, hm, h1, h2, houseFlux p, excess]
  abel

theorem T6_nonneg (p : OU B D V) (hc : C.PosDef) (μ : n → ℝ) :
    0 ≤ excess D V C μ ∧ 0 ≤ house B D V C μ := by
  constructor
  · unfold excess
    apply add_nonneg
    · have h := (weightedSquare p.diff hc (C⁻¹ - V⁻¹)).1
      rwa [transpose_sub, sym hc.inv, sym p.cov.inv] at h
    · have h := p.diff.posSemidef.dotProduct_mulVec_nonneg (V⁻¹ *ᵥ μ)
      rw [star_trivial, mulVec_mulVec, ← rankOne, sym p.cov.inv, ← Matrix.mul_assoc] at h
      exact h
  · rw [houseFlux p, fluxMean]
    refine add_nonneg (weightedSquare p.diff.inv hc _).1 ?_
    simpa only [star_trivial] using
      p.diff.inv.posSemidef.dotProduct_mulVec_nonneg (current B D V *ᵥ μ)

/-- Exact directional quadratic increment and its null space. -/
theorem T6_mean (p : OU B D V) (C : Matrix n n ℝ) (μ : n → ℝ) (t : ℝ) :
    let u := (Q B D V * V⁻¹) *ᵥ μ
    house B D V C (t • μ) = house B D V C 0 + t ^ 2 * (u ⬝ᵥ D⁻¹ *ᵥ u) ∧
    (0 < u ⬝ᵥ D⁻¹ *ᵥ u ↔ u ≠ 0) := by
  dsimp only
  constructor
  · rw [houseFlux p, houseFlux p, fluxMean, fluxMean, current, mulVec_zero,
      zero_dotProduct, add_zero, neg_mulVec, mulVec_smul, mulVec_neg, mulVec_smul,
      neg_dotProduct, dotProduct_neg, neg_neg, smul_dotProduct, dotProduct_smul,
      smul_eq_mul, smul_eq_mul, sq, mul_assoc]
  · constructor
    · intro h he
      rw [he, zero_dotProduct] at h
      exact (lt_irrefl _) h
    · intro h
      simpa only [star_trivial] using p.diff.inv.dotProduct_mulVec_pos h

/-- Even at zero mean a full-rank transient has nonzero housekeeping whenever Q is nonzero. -/
theorem T6_houseZero (p : OU B D V) (hc : C.PosDef) (μ : n → ℝ) :
    house B D V C μ = 0 ↔ Q B D V = 0 := by
  rw [houseFlux p, fluxMean]
  constructor
  · intro h
    have ha := weightedSquare p.diff.inv hc (current B D V)
    have hb := p.diff.inv.posSemidef.dotProduct_mulVec_nonneg (current B D V *ᵥ μ)
    rw [star_trivial] at hb
    have he : current B D V = 0 := ha.2.mp (le_antisymm (by unfold flux at h; linarith) ha.1)
    rw [current, neg_eq_zero] at he
    apply p.cov.inv.isUnit.mul_left_inj.mp
    rw [he, zero_mul]
  · intro h
    simp [flux, current, h]

theorem T6_stationary (p : OU B D V) :
    excess D V V 0 = 0 ∧ house B D V V 0 = epr B D V := by
  have h0 : moment (0 : n → ℝ) = 0 := by ext i j; simp [moment, vecMulVec]
  constructor
  · simp [excess, h0]
  · unfold house epr
    rw [h0, add_zero, nonsing_inv_mul_cancel_right _ _ (unitDet p.cov)]
    simp only [Matrix.mul_assoc]
    rw [trace_mul_comm V⁻¹]
    simp only [Matrix.mul_assoc]

lemma relax (p : OU B D V) (hl : Lᵀ = L) (hz : flux D (D * L) (current B D V) R = 0)
    (hx : X = current B D V + D * L) :
    trace (L * X * R) = trace (L * D * L * R) := by
  rw [fluxGrad p.diff hl] at hz
  rw [hx, mul_add, add_mul, trace_add, hz, zero_add, Matrix.mul_assoc L D]

def covRate (B D C : Matrix n n ℝ) := -B * C - C * Bᵀ + (D + D)

/-- Algebraic Gaussian KL differential evaluated on the OU moment equations. -/
theorem T6_KL (p : OU B D V) (hc : C.PosDef) (μ : n → ℝ) :
    excess D V C μ = -(1 / 2 : ℝ) * (trace ((V⁻¹ - C⁻¹) * covRate B D C) +
      2 * (μ ⬝ᵥ V⁻¹ *ᵥ ((-B) *ᵥ μ))) := by
  let X := -B + D * C⁻¹
  let L := C⁻¹ - V⁻¹
  have hl : Lᵀ = L := by rw [show L = _ - _ from rfl, transpose_sub, sym hc.inv, sym p.cov.inv]
  have eq : covRate B D C = X * C + C * Xᵀ := by
    unfold covRate X
    rw [add_mul, nonsing_inv_mul_cancel_right _ _ (unitDet hc), transpose_add, transpose_mul,
      sym hc.inv, sym p.diff, mul_add, mul_nonsing_inv_cancel_left _ _ (unitDet hc),
      transpose_neg, mul_neg]
    abel
  have eq' : trace (L * (C * Xᵀ)) = trace (L * X * C) := by
    rw [← trace_transpose, transpose_mul, transpose_mul, sym hc, hl, transpose_transpose,
      trace_mul_cycle]
  obtain ⟨hz, hy⟩ := T6_cross p hc μ
  obtain ⟨hx, hm⟩ := currentIdentities p C
  have ha : trace (L * X * C) = trace (L * D * L * C) := relax p hl hz hx
  have hb := relax p (by rw [transpose_neg, sym p.cov.inv]) hy hm
  rw [neg_mul, neg_mul, trace_neg, neg_mul, neg_mul_neg, moment, mul_vecMulVec,
    trace_vecMulVec, dotProduct_comm, ← mulVec_mulVec] at hb
  have hL : V⁻¹ - C⁻¹ = -L := (neg_sub _ _).symm
  rw [eq, hL, neg_mul L, trace_neg, mul_add L, trace_add, eq', ← Matrix.mul_assoc, ha]
  unfold excess L moment
  linarith

end Transient

section Discrete

variable {J : Matrix n n ℝ} {h w η : ℝ}

def lengthSq (v : n → ℝ) := v ⬝ᵥ v

omit [DecidableEq n] in
lemma lengthPos {v : n → ℝ} (hv : v ≠ 0) : 0 < lengthSq v := by
  apply lt_of_le_of_ne _ (Ne.symm (mt dotProduct_self_eq_zero.mp hv))
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

lemma rotation (hj : Jᵀ = -J) (hj2 : J * J = -1) (v : n → ℝ) :
    lengthSq (J *ᵥ v) = lengthSq v := by
  have he : Jᵀ * J = 1 := by rw [hj, neg_mul, hj2, neg_neg]
  unfold lengthSq
  rw [← vecMul_transpose J v, ← dotProduct_mulVec, vecMul_transpose, mulVec_mulVec, he, one_mulVec]

lemma radial (hj : Jᵀ = -J) (hj2 : J * J = -1) (v : n → ℝ) (a b : ℝ) :
    lengthSq ((a • (1 : Matrix n n ℝ) + b • J) *ᵥ v) =
      (a ^ 2 + b ^ 2) * lengthSq v := by
  have hr := rotation hj hj2 v
  have hz := skewDot hj v
  have hz' := (dotProduct_comm _ _).trans hz
  simp only [lengthSq] at hr ⊢
  simp only [add_mulVec, smul_mulVec, one_mulVec, add_dotProduct, dotProduct_add, smul_dotProduct,
    dotProduct_smul, smul_eq_mul, hr, hz, hz']
  ring

def spin (J : Matrix n n ℝ) (h w : ℝ) := h • (1 : Matrix n n ℝ) + w • J
def euler (B : Matrix n n ℝ) (η : ℝ) := 1 - η • B

theorem T7_norm (hj : Jᵀ = -J) (hj2 : J * J = -1) (v : n → ℝ) (h w η : ℝ) :
    lengthSq (euler (spin J h w) η *ᵥ v) =
      ((1 - η * h) ^ 2 + η ^ 2 * w ^ 2) * lengthSq v := by
  have h1 : euler (spin J h w) η = spin J (1 - η * h) (-(η * w)) := by
    unfold euler spin
    rw [smul_add, smul_smul, smul_smul, sub_smul, one_smul, neg_smul]
    abel
  rw [h1, spin, radial hj hj2, neg_sq, mul_pow]

theorem T7_window (hj : Jᵀ = -J) (hj2 : J * J = -1) {v : n → ℝ} (hv : v ≠ 0)
    (hh : 0 < h) (w η : ℝ) :
    lengthSq (euler (spin J h w) η *ᵥ v) < lengthSq v ↔
    0 < η ∧ η < 2 * h / (h ^ 2 + w ^ 2) := by
  have hd : 0 < h ^ 2 + w ^ 2 := by positivity
  rw [T7_norm hj hj2, mul_lt_iff_lt_one_left (lengthPos hv), lt_div_iff₀ hd]
  constructor
  · intro hlt
    have hp : 0 < η := by
      by_contra! hn
      nlinarith only [hlt, mul_nonpos_of_nonpos_of_nonneg hn hh.le,
        sq_nonneg (η * h), sq_nonneg (η * w)]
    exact ⟨hp, lt_of_mul_lt_mul_left (by nlinarith only [hlt]) hp.le⟩
  · rintro ⟨hp, hm⟩
    nlinarith only [mul_lt_mul_of_pos_left hm hp]

theorem T7_fraction (hj : Jᵀ = -J) (hj2 : J * J = -1) {v : n → ℝ} (hv : v ≠ 0)
    (hh : 0 < h) (w : ℝ) :
    ((-h) • v) ⬝ᵥ ((-w) • (J *ᵥ v)) = 0 ∧
    0 < lengthSq (spin J h w *ᵥ v) ∧
    lengthSq (w • (J *ᵥ v)) / lengthSq (spin J h w *ᵥ v) = w ^ 2 / (h ^ 2 + w ^ 2) := by
  constructor
  · rw [smul_dotProduct, dotProduct_smul, skewDot hj, smul_zero, smul_zero]
  refine ⟨?_, ?_⟩
  · rw [spin, radial hj hj2]
    exact mul_pos (by positivity) (lengthPos hv)
  · have ha : lengthSq (w • (J *ᵥ v)) = w ^ 2 * lengthSq v := by
      rw [← rotation hj hj2 v, lengthSq, smul_dotProduct, dotProduct_smul, smul_eq_mul,
        smul_eq_mul, sq, mul_assoc]
      rfl
    rw [ha, spin, radial hj hj2, mul_div_mul_right _ _ (lengthPos hv).ne']

/-- Inner Jacobian with the sampling parameter frozen at the start of the block. -/
def block (H G : Matrix n n ℝ) (η : ℝ) : ℕ → Matrix n n ℝ
  | 0 => 1
  | k + 1 => euler H η * block H G η k - η • G

theorem T7_sum (H G : Matrix n n ℝ) (η : ℝ) (S : ℕ) :
    block H G η S = euler H η ^ S - (η • ∑ j ∈ Finset.range S, euler H η ^ j) * G := by
  induction S with
  | zero => simp [block]
  | succ S ih =>
    rw [block, ih, pow_succ', Finset.sum_range_succ', pow_zero]
    simp only [pow_succ', ← Finset.mul_sum, smul_add, add_mul, mul_sub,
      Matrix.mul_smul, Matrix.smul_mul, one_mul, Matrix.mul_assoc]
    abel

theorem T7_inverse (hu : IsUnit H) (G : Matrix n n ℝ) (η : ℝ) (S : ℕ) :
    block H G η S = euler H η ^ S - H⁻¹ * (1 - euler H η ^ S) * G := by
  have hg : H * (η • ∑ j ∈ Finset.range S, euler H η ^ j) = 1 - euler H η ^ S := by
    rw [Matrix.mul_smul, ← Matrix.smul_mul, ← show 1 - euler H η = η • H by
      rw [euler, sub_sub_cancel]]
    exact mul_neg_geom_sum (euler H η) S
  rw [T7_sum, ← hg, nonsing_inv_mul_cancel_left _ _ ((isUnit_iff_isUnit_det _).mp hu)]

def blockTime (a η : ℝ) (S : ℕ) := (1 - (1 - η * a) ^ S) / a

/-- Scalar frozen curvature a, with feedback (h - a) I + w J.
The effective curvature h and the frozen curvature need not coincide. -/
theorem T7_block (J : Matrix n n ℝ) {a : ℝ} (ha : 0 < a) (h w η : ℝ) (S : ℕ) :
    block (a • (1 : Matrix n n ℝ)) (spin J (h - a) w) η S =
      euler (spin J h w) (blockTime a η S) := by
  have hinv : (a • (1 : Matrix n n ℝ)) * (a⁻¹ • (1 : Matrix n n ℝ)) = 1 := by
    rw [Matrix.mul_smul, mul_one, inv_smul_smul₀ ha.ne']
  have hu := IsUnit.of_mul_eq_one _ hinv
  have hstep : euler (a • (1 : Matrix n n ℝ)) η = (1 - η * a) • (1 : Matrix n n ℝ) := by
    rw [euler, sub_smul, one_smul, smul_smul]
  rw [T7_inverse hu, hstep, inv_eq_right_inv hinv, smul_pow, one_pow,
    Matrix.smul_mul, one_mul, Matrix.smul_mul, sub_mul, one_mul, Matrix.smul_mul, one_mul]
  have ht : (1 - (1 - η * a) ^ S) / a * a = 1 - (1 - η * a) ^ S := div_mul_cancel₀ _ ha.ne'
  have hg : spin J (h - a) w = spin J h w - a • (1 : Matrix n n ℝ) := by
    unfold spin
    rw [sub_smul]
    abel
  rw [hg, euler, blockTime]
  generalize (1 - η * a) ^ S = r at *
  have hz : ((1 - r) / a) • (a • (1 : Matrix n n ℝ)) = (1 - r) • (1 : Matrix n n ℝ) := by
    rw [smul_smul, ht]
  calc
    _ = r • (1 : Matrix n n ℝ) - ((1 - r) / a) • (spin J h w - a • 1) := by
      rw [div_eq_mul_inv]
      module
    _ = _ := by rw [smul_sub, hz, sub_smul, one_smul]; abel

theorem T7_blockWindow (hj : Jᵀ = -J) (hj2 : J * J = -1) {v : n → ℝ} (hv : v ≠ 0)
    {a : ℝ} (ha : 0 < a) (hh : 0 < h) (w η : ℝ) (S : ℕ) :
    lengthSq (block (a • (1 : Matrix n n ℝ)) (spin J (h - a) w) η S *ᵥ v) < lengthSq v ↔
    0 < blockTime a η S ∧ blockTime a η S < 2 * h / (h ^ 2 + w ^ 2) := by
  rw [T7_block J ha, T7_window hj hj2 hv hh]

theorem T7_blockFraction (hj : Jᵀ = -J) (hj2 : J * J = -1) {v : n → ℝ} (hv : v ≠ 0)
    {a : ℝ} (ha : 0 < a) (hh : 0 < h) (w η : ℝ) (S : ℕ) (ht : blockTime a η S ≠ 0) :
    let M := block (a • (1 : Matrix n n ℝ)) (spin J (h - a) w) η S
    lengthSq (blockTime a η S • (w • (J *ᵥ v))) / lengthSq (v - M *ᵥ v) =
      w ^ 2 / (h ^ 2 + w ^ 2) := by
  have scale (t : ℝ) (x : n → ℝ) : lengthSq (t • x) = t ^ 2 * lengthSq x := by
    rw [lengthSq, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, sq, mul_assoc]
    rfl
  dsimp only
  rw [T7_block J ha, euler, sub_mulVec, one_mulVec, sub_sub_cancel, smul_mulVec,
    scale, scale (blockTime a η S) (spin J h w *ᵥ v), mul_div_mul_left _ _ (pow_ne_zero 2 ht)]
  exact (T7_fraction hj hj2 hv hh w).2.2

end Discrete

section Stein

variable {M W J : Matrix n n ℝ}

/-- Antisymmetric lag-one covariance for a stationary linear chain. -/
def lag (M V : Matrix n n ℝ) := M * V - V * Mᵀ

/-- Covariance of x_k - M x_{k+1} when Cov(x_{k+1}, x_k) = M V. -/
def reverseResidual (M V : Matrix n n ℝ) :=
  V - M * M * V - V * Mᵀ * Mᵀ + M * V * Mᵀ

/-- The quadratic part of forward versus reversed log transition density.
For iid Gaussian innovations W this is the stationary pair KL per block. -/
def stepEpr (M V W : Matrix n n ℝ) :=
  (1 / 2 : ℝ) * trace (W⁻¹ * (reverseResidual M V - W))

omit [DecidableEq n] in
theorem T7_Stein (hv : V.PosDef) (hs : V - M * V * Mᵀ = W) :
    (lag M V)ᵀ = -lag M V ∧
    lag M V - M * lag M V * Mᵀ = M * W - W * Mᵀ ∧
    reverseResidual M V - W = lag M V * Mᵀ - M * lag M V := by
  unfold lag reverseResidual
  rw [← hs, transpose_sub, transpose_mul, transpose_mul, transpose_transpose, sym hv]
  constructor
  · abel
  constructor <;> noncomm_ring

theorem T7_stepEpr (hv : V.PosDef) (hw : W.PosDef) (hs : V - M * V * Mᵀ = W) :
    stepEpr M V W = -trace (W⁻¹ * M * lag M V) := by
  obtain ⟨hk, _, hr⟩ := T7_Stein hv hs
  have h : trace (W⁻¹ * (lag M V * Mᵀ)) = -trace (W⁻¹ * M * lag M V) := by
    rw [← trace_transpose, transpose_mul, transpose_mul, transpose_transpose, sym hw.inv,
      hk, mul_neg, neg_mul, trace_neg, trace_mul_cycle]
  rw [stepEpr, hr, mul_sub, trace_sub, h, ← Matrix.mul_assoc W⁻¹ M]
  ring

/-- Explicit stationary covariance test and arrow of time for a scaled rotation. -/
theorem T7_spinStein (hj : Jᵀ = -J) (hj2 : J * J = -1) (a b v : ℝ) :
    let M := spin J a b
    let V := v • (1 : Matrix n n ℝ)
    V - M * V * Mᵀ = (v * (1 - (a ^ 2 + b ^ 2))) • (1 : Matrix n n ℝ) ∧
    lag M V = (2 * v * b) • J := by
  dsimp only [spin, lag]
  rw [transpose_add, transpose_smul, transpose_smul, transpose_one, hj]
  simp only [Matrix.mul_smul, Matrix.smul_mul, mul_one, one_mul, add_mul, mul_add,
    mul_neg, hj2]
  constructor <;> module

theorem T7_spinEpr (hj : Jᵀ = -J) (hj2 : J * J = -1) {a b v z : ℝ}
    (hv : (v • (1 : Matrix n n ℝ)).PosDef) (hw : (z • (1 : Matrix n n ℝ)).PosDef)
    (hz : 0 < z) (hs : v * (1 - (a ^ 2 + b ^ 2)) = z) :
    stepEpr (spin J a b) (v • 1) (z • 1) =
      2 * (Fintype.card n : ℝ) * b ^ 2 / (1 - (a ^ 2 + b ^ 2)) := by
  obtain ⟨he, hk⟩ := T7_spinStein hj hj2 a b v
  rw [hs] at he
  have hi : (z • (1 : Matrix n n ℝ))⁻¹ = z⁻¹ • (1 : Matrix n n ℝ) := by
    apply inv_eq_right_inv
    rw [Matrix.mul_smul, mul_one, inv_smul_smul₀ hz.ne']
  have htr : trace J = 0 := by simpa using skewTrace (X := 1) transpose_one hj
  rw [T7_stepEpr hv hw he, hk, hi, Matrix.smul_mul, one_mul, Matrix.smul_mul,
    Matrix.mul_smul, spin, add_mul, Matrix.smul_mul, Matrix.smul_mul, one_mul, hj2,
    trace_smul, trace_smul, trace_add, trace_smul, htr, trace_smul, trace_neg, trace_one]
  simp only [smul_eq_mul]
  have hn : 1 - (a ^ 2 + b ^ 2) ≠ 0 := right_ne_zero_of_mul (hs.trans_ne hz.ne')
  field_simp
  rw [← hs]
  ring

/-- For C_j = M^j V and a state impulse response M^j, use half the covariance of
a stationary one-step increment. No continuous-time approximation is needed. -/
theorem T7_discreteFDT (M V : Matrix n n ℝ) (j : ℕ) :
    let Dstep := V - (1 / 2 : ℝ) • (M * V + V * Mᵀ)
    M ^ j * V - M ^ (j + 1) * V - M ^ j * Dstep =
      -(1 / 2 : ℝ) • (M ^ j * lag M V) := by
  dsimp only [lag]
  rw [pow_succ, Matrix.mul_assoc, mul_sub, Matrix.mul_smul, mul_add, mul_sub]
  module

end Stein

omit [DecidableEq n] in
/-- A single directional derivative cannot discriminate symmetric coupling from
a skew response of the same size. -/
theorem probeAmbiguity {u v : n → ℝ} (hv : v ⬝ᵥ v = 1) (hu : u ⬝ᵥ v = 0) :
    let S := vecMulVec u v + vecMulVec v u
    let A := vecMulVec u v - vecMulVec v u
    Sᵀ = S ∧ Aᵀ = -A ∧ S *ᵥ v = u ∧ A *ᵥ v = u := by
  have act (x y : n → ℝ) : vecMulVec x y *ᵥ v = (y ⬝ᵥ v) • x := by
    funext i
    simp only [mulVec, dotProduct, vecMulVec_apply, Pi.smul_apply, smul_eq_mul,
      Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro j _
    ring
  dsimp only
  rw [transpose_add, transpose_sub, transpose_vecMulVec, transpose_vecMulVec, neg_sub,
    add_mulVec, sub_mulVec, act, act, hv, hu, one_smul, zero_smul, add_zero, sub_zero]
  exact ⟨add_comm _ _, rfl, rfl, rfl⟩

-- Audit all results, including the supporting lemmas.
#print axioms sym
#print axioms unitDet
#print axioms skewTrace
#print axioms skewDot
#print axioms weightedSquare
#print axioms T1
#print axioms driftUnit
#print axioms T3_positive
#print axioms T3_trace
#print axioms T3_negativeTrace
#print axioms T3_FDT
#print axioms T3_covariance
#print axioms T3_commutator
#print axioms T2
#print axioms T4_det
#print axioms T4
#print axioms T4_isotropic
#print axioms T4_noCurl
#print axioms fro_nonneg
#print axioms pairSwap
#print axioms squareBound
#print axioms opBound
#print axioms coercive
#print axioms skewPair
#print axioms splitTrace
#print axioms T5_normalized
#print axioms T5_traces
#print axioms T5_noiseInvariant
#print axioms T5_sandwich
#print axioms T5_scalar
#print axioms momentSym
#print axioms rankOne
#print axioms fluxMean
#print axioms fluxSwap
#print axioms fluxGrad
#print axioms fluxSplit
#print axioms currentCross
#print axioms T6_cross
#print axioms currentIdentities
#print axioms houseFlux
#print axioms T6_split
#print axioms T6_nonneg
#print axioms T6_mean
#print axioms T6_houseZero
#print axioms T6_stationary
#print axioms relax
#print axioms T6_KL
#print axioms lengthPos
#print axioms rotation
#print axioms radial
#print axioms T7_norm
#print axioms T7_window
#print axioms T7_fraction
#print axioms T7_sum
#print axioms T7_inverse
#print axioms T7_block
#print axioms T7_blockWindow
#print axioms T7_blockFraction
#print axioms T7_Stein
#print axioms T7_stepEpr
#print axioms T7_spinStein
#print axioms T7_spinEpr
#print axioms T7_discreteFDT
#print axioms probeAmbiguity

end Paper1Theory.OPDThermodynamics
