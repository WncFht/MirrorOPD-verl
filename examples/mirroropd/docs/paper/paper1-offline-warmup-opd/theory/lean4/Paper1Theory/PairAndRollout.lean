module

public import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.Tactic

/-! Finite, conditional certificates for transfer between distillation prefix sources. -/
public section
noncomputable section
namespace PairAndRollout
open Finset Real
open scoped RealInnerProductSpace Matrix

section Geometry
variable {E V : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [AddCommGroup V] [Module ℝ V]
  (U : Submodule ℝ E) [U.HasOrthogonalProjection]

/-- Any consistent Gram solve works, including the minimum-norm solve for singular G. -/
theorem gramCapture {ι : Type} [Fintype ι] (g : ι → E) (c : ι → ℝ) (h : E)
    (span : U = Submodule.span ℝ (Set.range g))
    (solve : ∀ i, ∑ j, ⟪g i, g j⟫ * c j = ⟪g i, h⟫) :
    U.starProjection h = ∑ j, c j • g j ∧
    ‖U.starProjection h‖^2 = ∑ j, ⟪g j, h⟫ * c j := by
  let p := ∑ j, c j • g j
  have hp : p ∈ U := by
    rw [span]
    exact Submodule.sum_mem _ fun j _ =>
      Submodule.smul_mem _ _ (Submodule.subset_span (Set.mem_range_self j))
  have he : U.starProjection h = p := by
    refine Submodule.eq_starProjection_of_mem_of_inner_eq_zero hp ?_
    intro w hw
    rw [span] at hw
    induction hw using Submodule.span_induction with
    | mem x hx =>
      obtain ⟨i, rfl⟩ := hx
      rw [real_inner_comm, inner_sub_right, sub_eq_zero, ← solve]
      simp only [p, inner_sum, real_inner_smul_right, mul_comm]
    | zero => simp
    | add x y _ _ hx hy => rw [inner_add_right, hx, hy, add_zero]
    | smul a x _ hx => rw [real_inner_smul_right, hx, mul_zero]
  have ho := Submodule.starProjection_inner_eq_zero h p hp
  rw [he, inner_sub_left, sub_eq_zero, real_inner_self_eq_norm_sq] at ho
  refine ⟨he, ?_⟩
  rw [he, ← ho, real_inner_comm]
  simp only [p, sum_inner, real_inner_smul_left, mul_comm]

/-- Exact regret for any feasible displacement, in risk-whitened coordinates. -/
theorem riskSplit (h x : E) (hx : x ∈ U) :
    ‖h‖^2 - ‖h - x‖^2 = ‖U.starProjection h‖^2 - ‖U.starProjection h - x‖^2 := by
  have ho := Submodule.starProjection_inner_eq_zero h x hx
  rw [inner_sub_left, sub_eq_zero] at ho
  rw [norm_sub_sq_real, norm_sub_sq_real, ho]
  ring

/-- For fixed target and span, signed errors from all steps interfere before squaring. -/
theorem finiteTransfer (h : E) (x b : ℕ → E) (q : ℝ)
    (inside : ∀ t, x t ∈ U) (start : x 0 = 0)
    (step : ∀ t, x (t+1) = q • x t + (1-q) • U.starProjection h + b t) (n : ℕ) :
    ‖h‖^2 - ‖h - x n‖^2 = ‖U.starProjection h‖^2 -
      ‖q^n • U.starProjection h - ∑ t ∈ range n, q^(n-1-t) • b t‖^2 := by
  rw [riskSplit U h (x n) (inside n)]
  have path : U.starProjection h - x n = q^n • U.starProjection h -
      ∑ t ∈ range n, q^(n-1-t) • b t := by
    induction n with
    | zero => simp [start]
    | succ n ih =>
      have hs : ∑ t ∈ range n, q^(n+1-1-t) • b t =
          q • ∑ t ∈ range n, q^(n-1-t) • b t := by
        rw [Finset.smul_sum]
        refine sum_congr rfl fun t ht => ?_
        have := mem_range.mp ht
        rw [show n+1-1-t = n-1-t+1 by omega, pow_succ', mul_smul]
      rw [sum_range_succ, hs, show n+1-1-n = 0 by omega, pow_zero, one_smul,
        step, pow_succ', mul_smul, ← sub_sub, ← sub_sub, ← sub_sub, ← smul_sub, ← ih]
      module
  rw [path]

theorem transferBand (h x a b : E) (hx : x ∈ U) (path : U.starProjection h - x = a - b) :
    ‖U.starProjection h‖^2 - (‖a‖ + ‖b‖)^2 ≤ ‖h‖^2 - ‖h - x‖^2 ∧
    ‖h‖^2 - ‖h - x‖^2 ≤ ‖U.starProjection h‖^2 - (‖a‖ - ‖b‖)^2 := by
  rw [riskSplit U h x hx, path]
  have hl := norm_sub_norm_le a b
  have hr := norm_sub_norm_le b a
  rw [norm_sub_rev b a] at hr
  constructor
  · exact sub_le_sub_left (pow_le_pow_left₀ (norm_nonneg _) (norm_sub_le a b) 2) _
  · apply sub_le_sub_left
    nlinarith [mul_nonneg (sub_nonneg.mpr hl) (sub_nonneg.mpr hr)]

/-- Transfer of capture between pairs requires controlling both rotation and target drift. -/
theorem captureDrift (W : Submodule ℝ E) [W.HasOrthogonalProjection] (h k : E) :
    |‖U.starProjection h‖ - ‖W.starProjection k‖| ≤
      ‖h-k‖ + ‖U.starProjection k - W.starProjection k‖ := by
  refine (abs_norm_sub_norm_le _ _).trans ?_
  rw [← sub_add_sub_cancel (U.starProjection h) (U.starProjection k) (W.starProjection k)]
  refine (norm_add_le _ _).trans (add_le_add ?_ le_rfl)
  rw [← map_sub]
  exact U.norm_starProjection_apply_le _

/-- B maps parameters to evaluation residual coordinates. S is the train-visible span.
The lift a solves the restricted normal equations, not the training problem. -/
theorem supportConflict (B : V →ₗ[ℝ] E) (S : Submodule ℝ V) (θ a z : V)
    (ha : a ∈ S) (hz : z ∈ S)
    (normal : ∀ w ∈ S, ⟪B (θ - a), B w⟫ = 0) :
    ‖B (θ-z)‖^2 = ‖B (θ-a)‖^2 + ‖B (a-z)‖^2 ∧
    ‖B (θ-a)‖^2 = ‖B θ‖^2 - ‖B a‖^2 := by
  constructor
  · have eq : B (θ-z) = B (θ-a) + B (a-z) := by rw [← map_add, sub_add_sub_cancel]
    rw [eq, norm_add_sq_real, normal _ (S.sub_mem ha hz)]
    ring
  · have eq : B θ = B (θ-a) + B a := by rw [← map_add, sub_add_cancel]
    rw [eq, norm_add_sq_real, normal _ ha]
    ring

/-- Remove a nuisance block by a Schur complement, retaining the exact cross term. -/
theorem schurResidual (visible missing : E) (hv : visible ∈ U) :
    ‖visible + missing‖^2 = (‖missing‖^2 - ‖U.starProjection missing‖^2) +
      ‖visible + U.starProjection missing‖^2 := by
  have h := Submodule.starProjection_inner_eq_zero missing visible hv
  rw [inner_sub_left, sub_eq_zero, real_inner_comm visible missing,
    real_inner_comm visible (U.starProjection missing)] at h
  rw [norm_add_sq_real, norm_add_sq_real, h]
  ring

/-- At the restricted optimum, any positive teacher weight with nonzero projected
score strictly hurts if the evaluation map detects every train-visible displacement. -/
theorem teacherHurts (B : V →ₗ[ℝ] E) (S : Submodule ℝ V) (θ a z : V)
    (ha : a ∈ S) (hz : z ∈ S) (normal : ∀ w ∈ S, ⟪B (θ-a), B w⟫ = 0)
    (detect : ∀ w ∈ S, B w = 0 → w = 0)
    (score : V → V → ℝ) {wt : ℝ} (hwt : 0 < wt) (w : V) (hw : w ∈ S)
    (conflict : score a w ≠ 0)
    (mix : ∀ v ∈ S, ⟪B (z-a), B v⟫ + wt * score z v = 0) :
    ‖B (θ-a)‖^2 < ‖B (θ-z)‖^2 := by
  have ne : B (a-z) ≠ 0 := by
    intro he
    have heq := sub_eq_zero.mp (detect _ (S.sub_mem ha hz) he)
    subst z
    have hm := mix w hw
    simp only [sub_self, map_zero, inner_zero_left, zero_add] at hm
    exact (mul_ne_zero hwt.ne' conflict) hm
  rw [(supportConflict B S θ a z ha hz normal).1]
  exact lt_add_of_pos_right _ (pow_pos (norm_pos_iff.mpr ne) _)

end Geometry


section Modes
variable {ι : Type} [Fintype ι]

def curve (F : ℝ) (e r : ι → ℝ) (k : ℕ) : ℝ := F + ∑ i, e i * r i ^ k
def diff (L : ℕ → ℝ) (k : ℕ) := L k - L (k+1)
def minor (L : ℕ → ℝ) (k : ℕ) :=
  diff L k * diff L (k+2) - diff L (k+1)^2

theorem removeFloor (F : ℝ) (e r : ι → ℝ) (k j : ℕ) :
    diff (curve F e r) (k+j) = ∑ i, (e i * (1-r i) * r i^k) * r i^j := by
  unfold curve diff
  rw [add_sub_add_left_eq_sub, ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [pow_succ, pow_add]
  ring

theorem hankelIdentity (F : ℝ) (e r : ι → ℝ) (k : ℕ) :
    let w := fun i => e i * (1-r i) * r i^k
    2 * minor (curve F e r) k = ∑ i, ∑ j, w i * w j * (r i - r j)^2 := by
  intro w
  have hd : diff (curve F e r) k = ∑ i, w i := by
    simpa [w] using removeFloor F e r k 0
  unfold minor
  rw [hd, removeFloor F e r k 2, removeFloor F e r k 1]
  change 2 * ((∑ i, w i) * (∑ i, w i * r i^2) - (∑ i, w i * r i^1)^2) = _
  have h (a b c : ℝ) : 2*(a*b-c^2) = a*b + b*a - 2*(c*c) := by ring
  rw [h, sum_mul_sum, sum_mul_sum, sum_mul_sum, mul_sum, ← sum_add_distrib,
    ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl fun j _ => by ring

theorem hankelPSD (F : ℝ) (e r : ι → ℝ) (k : ℕ)
    (he : ∀ i, 0 ≤ e i) (hr : ∀ i, r i ∈ Set.Icc (0 : ℝ) 1) :
    0 ≤ minor (curve F e r) k := by
  apply nonneg_of_mul_nonneg_right _ (by norm_num : (0 : ℝ) < 2)
  rw [hankelIdentity]
  have hw (i : ι) : 0 ≤ e i * (1-r i) * r i^k :=
    mul_nonneg (mul_nonneg (he i) (sub_nonneg.mpr (hr i).2)) (pow_nonneg (hr i).1 _)
  exact sum_nonneg fun i _ => sum_nonneg fun j _ =>
    mul_nonneg (mul_nonneg (hw i) (hw j)) (sq_nonneg _)

theorem singleRate (F : ℝ) (e r : ι → ℝ) (k : ℕ) (hr : ∀ i j, r i = r j) :
    minor (curve F e r) k = 0 := by
  have h := hankelIdentity F e r k
  dsimp only at h
  rw [sum_eq_zero (fun i _ => sum_eq_zero fun j _ => by rw [hr i j, sub_self]; ring)] at h
  linarith

/-- A single alternating perturbation of four levels increases both diagonals
and decreases the positive off-diagonal. This avoids a generic spectral norm bound. -/
theorem hankelViolation (L M : ℕ → ℝ) (k : ℕ) (ε : ℝ)
    (close : ∀ i ∈ range 4, |L (k+i) - M (k+i)| ≤ ε)
    (psd : 0 ≤ minor M k) (left : 0 ≤ diff M k) (right : 0 ≤ diff M (k+2))
    (signal : 2*ε ≤ diff L (k+1)) :
    -minor L k ≤ 2*ε*(diff L k + 2*diff L (k+1) + diff L (k+2)) := by
  have h0 := abs_le.mp (close 0 (by decide))
  simp only [Nat.add_zero] at h0
  have h1 := abs_le.mp (close 1 (by decide))
  have h2 := abs_le.mp (close 2 (by decide))
  have h3 := abs_le.mp (close 3 (by decide))
  have ha : diff M k ≤ diff L k + 2*ε := by unfold diff; linarith
  have hc : diff M (k+2) ≤ diff L (k+2) + 2*ε := by unfold diff; linarith
  have hb : diff L (k+1)-2*ε ≤ diff M (k+1) := by unfold diff; linarith
  have hs := pow_le_pow_left₀ (sub_nonneg.mpr signal) hb 2
  have hp := mul_le_mul ha hc right (left.trans ha)
  unfold minor at *
  linarith

theorem minorStability (x y z a b c δ : ℝ)
    (hx : |x-a| ≤ δ) (hy : |y-b| ≤ δ) (hz : |z-c| ≤ δ) :
    |(x*z-y^2)-(a*c-b^2)| ≤ δ*(|x|+2*|y|+|z|+2*δ) := by
  have hd := (abs_nonneg _).trans hx
  have ha : |a| ≤ |x|+δ := by
    apply sub_le_iff_le_add'.mp
    rw [abs_sub_comm] at hx
    exact (abs_sub_abs_le_abs_sub a x).trans hx
  have hb : |b| ≤ |y|+δ := by
    apply sub_le_iff_le_add'.mp
    rw [abs_sub_comm y b] at hy
    exact (abs_sub_abs_le_abs_sub b y).trans hy
  rw [show x*z-y^2-(a*c-b^2) = ((x-a)*z+a*(z-c)) - (y-b)*(y+b) by ring]
  refine (abs_sub _ _).trans ?_
  refine (add_le_add (abs_add_le _ _) le_rfl).trans ?_
  rw [abs_mul, abs_mul, abs_mul]
  refine (add_le_add (add_le_add (mul_le_mul_of_nonneg_right hx (abs_nonneg _))
    (mul_le_mul ha hz (abs_nonneg _) (by positivity)))
    (mul_le_mul hy ((abs_add_le _ _).trans (add_le_add le_rfl hb)) (abs_nonneg _) hd)).trans ?_
  exact le_of_eq (by ring)
end Modes


section Fisher
variable {ι : Type} [Fintype ι]

def columns (f g h : ι → ℝ) : Matrix ι (Fin 3) ℝ :=
  Matrix.of fun i => ![f i, g i, h i]

def jac (x : ι → ℝ) (A a : ℝ) := columns (fun _ => 1)
  (fun i => exp (-(a*x i))) (fun i => -A*x i*exp (-(a*x i)))

def volume (J : Matrix ι (Fin 3) ℝ) := (Jᵀ * J).det

/-- The small column obtained after eliminating the linear trend. -/
theorem expRemainder {t : ℝ} (ht : 0 ≤ t) :
    0 ≤ 1-(1+t)*exp (-t) ∧ 1-(1+t)*exp (-t) ≤ t^2 := by
  have h := mul_le_mul_of_nonneg_right (add_one_le_exp t) (exp_pos (-t)).le
  rw [← Real.exp_add, add_neg_cancel, exp_zero] at h
  constructor
  · linarith
  · nlinarith [mul_le_mul_of_nonneg_left (add_one_le_exp (-t)) (by linarith : 0 ≤ 1+t)]

theorem gramEntry (J : Matrix ι (Fin 3) ℝ) (b : Fin 3 → ℝ)
    (h : ∀ i j, J i j ∈ Set.Icc (0 : ℝ) (b j)) (j k : Fin 3) :
    (Jᵀ * J) j k ∈ Set.Icc (0 : ℝ) ((Fintype.card ι:ℝ)*b j*b k) := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  constructor
  · exact sum_nonneg fun i _ => mul_nonneg (h i j).1 (h i k).1
  · calc
      _ ≤ ∑ _i : ι, b j * b k := sum_le_sum fun i _ =>
        mul_le_mul (h i j).2 (h i k).2 (h i k).1 ((h i j).1.trans (h i j).2)
      _ = _ := by simp [mul_assoc]

theorem gramVolume (J : Matrix ι (Fin 3) ℝ) (b : Fin 3 → ℝ)
    (h : ∀ i j, J i j ∈ Set.Icc (0 : ℝ) (b j)) :
    volume J ≤ 3 * (Fintype.card ι:ℝ)^3 * (b 0 * b 1 * b 2)^2 := by
  let M := Jᵀ * J
  have H := gramEntry J b h
  have pos (i j k l m n : Fin 3) : 0 ≤ M i j * M k l * M m n :=
    mul_nonneg (mul_nonneg (H _ _).1 (H _ _).1) (H _ _).1
  let N := (Fintype.card ι:ℝ)
  have up (i j k l m n : Fin 3) :
      M i j * M k l * M m n ≤ (N*b i*b j) * (N*b k*b l) * (N*b m*b n) := by
    have pair := mul_le_mul (H i j).2 (H k l).2 (H k l).1 ((H i j).1.trans (H i j).2)
    exact mul_le_mul pair (H m n).2 (H m n).1
      ((mul_nonneg (H _ _).1 (H _ _).1).trans pair)
  change M.det ≤ 3 * N^3 * _
  rw [Matrix.det_fin_three]
  linarith only [pos 0 0 1 2 2 1, pos 0 1 1 0 2 2, pos 0 2 1 1 2 0,
    up 0 0 1 1 2 2, up 0 1 1 2 2 0, up 0 2 1 0 2 1]

/-- s is the derivative of the rate with respect to the chosen rate coordinate. -/
theorem fisherWindow (x : ι → ℝ) (A a W s : ℝ) (ha : 0 ≤ a) (_hW : 0 ≤ W)
    (hx : ∀ i, x i ∈ Set.Icc (0 : ℝ) W) :
    volume (jac x (A*s) a) ≤ 3 * (Fintype.card ι:ℝ)^3 * (A*s)^2 * W^2 * (a*W)^4 := by
  let J := columns (fun _ : ι => (1:ℝ))
    (fun i => 1 - (1+a*x i)*exp (-(a*x i))) (fun i => x i*exp (-(a*x i)))
  let B : Matrix (Fin 3) (Fin 3) ℝ := !![1,1,0; 0,-1,0; 0,-a,-(A*s)]
  have factor : jac x (A*s) a = J * B := by
    ext i j
    fin_cases j <;> norm_num [jac, columns, J, B, Matrix.mul_apply, Fin.sum_univ_three] <;> ring
  have db : B.det = A*s := by norm_num [B, Matrix.det_fin_three]
  have vol : volume (jac x (A*s) a) = (A*s)^2 * volume J := by
    rw [factor, volume, Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Jᵀ J B,
      Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, db, volume]
    ring
  have bound : ∀ i j, J i j ∈ Set.Icc (0:ℝ) (![1,(a*W)^2,W] j) := by
    intro i j
    have hi := hx i
    have hp := mul_nonneg ha hi.1
    have hr := expRemainder hp
    fin_cases j
    · norm_num [J, columns]
    · exact ⟨hr.1, hr.2.trans (pow_le_pow_left₀ hp (mul_le_mul_of_nonneg_left hi.2 ha) 2)⟩
    · exact ⟨mul_nonneg hi.1 (exp_pos _).le,
        (mul_le_of_le_one_right hi.1 (exp_le_one_iff.mpr (neg_nonpos.mpr hp))).trans hi.2⟩
  rw [vol]
  refine (mul_le_mul_of_nonneg_left (gramVolume J _ bound) (sq_nonneg (A*s))).trans ?_
  norm_num
  exact le_of_eq (by ring)

theorem fisherLogRate (x : ι → ℝ) (A a W : ℝ) (ha : 0 ≤ a) (hw : 0 ≤ W)
    (hx : ∀ i, x i ∈ Set.Icc (0:ℝ) W) :
    volume (jac x (A*a) a) ≤ 3*(Fintype.card ι:ℝ)^3*A^2*(a*W)^6 := by
  exact (fisherWindow x A a W a ha hw hx).trans (le_of_eq (by ring))

theorem fisherThree (a : ℝ) :
    volume (jac ![0,1,2] 1 a) = (exp (-a) * (1-exp (-a))^2)^2 := by
  rw [volume, Matrix.det_mul, Matrix.det_transpose, ← sq, Matrix.det_fin_three]
  norm_num [jac, columns]
  have h : exp (-(a*2)) = exp (-a) * exp (-a) := by rw [← Real.exp_add]; congr 1; ring
  rw [h]
  ring

theorem fisherObstruction (a C : ℝ) (ha : 0 < a) (hs : a ≤ 1/2)
    (hc : volume (jac ![0,1,2] 1 a) ≤ C * 2^4 * (a*2)^6) :
    1 ≤ 65536*C*a^2 := by
  have hl : 1/2 ≤ exp (-a) := by linarith [add_one_le_exp (-a)]
  have hu : a/2 ≤ 1-exp (-a) := by
    nlinarith [(expRemainder ha.le).1]
  have hb := mul_le_mul hl (pow_le_pow_left₀ (by positivity : 0 ≤ a/2) hu 2)
    (sq_nonneg _) (exp_pos _).le
  have hp := pow_le_pow_left₀ (by positivity : 0 ≤ (1:ℝ)/2 * (a/2)^2) hb 2
  rw [fisherThree] at hc
  apply le_of_mul_le_mul_left _ (show 0 < a^4 by positivity)
  linarith

end Fisher


section Prefix
variable {I A : Type} [Fintype I] [Fintype A]

def cost (p l : I → ℝ) := ∑ i, p i * l i
def kl (p q : I → ℝ) := cost p fun i => log (p i / q i)
def gap (p q : I → ℝ) (C : ℝ) := ∑ i, max (p i-C*q i) 0
def excess (p q : I → ℝ) (s : Bool) :=
  ∑ i, if decide (q i < p i) = s then p i * log (p i / q i) - p i + q i else 0

def kish (w : I → ℝ) := (∑ i, w i)^2 / ∑ i, w i^2
def entropyESS (w : I → ℝ) := exp (-∑ i, (w i / ∑ j, w j) * log (w i / ∑ j, w j))
def secondMoment (q w : I → ℝ) := ∑ i, q i * (w i)^2

theorem splitKL (p q : I → ℝ) (mass : ∑ i, p i = ∑ i, q i) :
    excess p q true + excess p q false = kl p q := by
  unfold excess kl cost
  rw [← sum_add_distrib]
  calc
    _ = ∑ i, (p i * log (p i / q i) - p i + q i) := by
      refine sum_congr rfl fun i _ => ?_
      by_cases h : q i < p i <;> simp [h]
    _ = _ := by rw [sum_add_distrib, sum_sub_distrib, mass, sub_add_cancel]

theorem nonnegativePart (p q : I → ℝ) (s : Bool) (hp : ∀ i, 0 ≤ p i)
    (hq : ∀ i, 0 ≤ q i) (ac : ∀ i, p i ≠ 0 → q i ≠ 0) : 0 ≤ excess p q s := by
  apply sum_nonneg
  intro i _
  split
  · by_cases h : p i = 0
    · simpa [h] using hq i
    have p0 := (hp i).lt_of_ne (Ne.symm h)
    have q0 := (hq i).lt_of_ne (Ne.symm (ac i h))
    have hl := mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos q0 p0)) (hp i)
    rw [mul_sub, mul_div_cancel₀ _ h, ← inv_div, Real.log_inv] at hl
    linarith
  · exact le_rfl

/-- Branch kernels may vanish. Absolute continuity is needed only for the KL comparison. -/
structure Law (X : ℕ → Type) [∀ t, Fintype (X t)] (A : Type) [Fintype A]
    (next : ∀ t, X t × A ≃ X (t+1)) where
  mass : ∀ t, X t → ℝ
  ker : ∀ t, X t → A → ℝ
  pos : ∀ t i, 0 ≤ mass t i
  norm : ∀ t, ∑ i, mass t i = 1
  nn : ∀ t i a, 0 ≤ ker t i a
  prob : ∀ t i, ∑ a, ker t i a = 1
  push : ∀ t i a, mass (t+1) (next t (i,a)) = mass t i * ker t i a

variable {X : ℕ → Type} [∀ t, Fintype (X t)] {next : ∀ t, X t × A ≃ X (t+1)}
    (P Q : Law X A next)

theorem chainKL (start : P.mass 0 = Q.mass 0)
    (ac : ∀ t i, P.mass t i ≠ 0 → Q.mass t i ≠ 0)
    (absCont : ∀ t i a, P.ker t i a ≠ 0 → Q.ker t i a ≠ 0) (d : ℕ) :
    kl (P.mass d) (Q.mass d) =
      ∑ t ∈ range d, cost (P.mass t) (fun i => kl (P.ker t i) (Q.ker t i)) := by
  induction d with
  | zero =>
    rw [start, sum_range_zero]
    apply sum_eq_zero
    intro i _
    by_cases h : Q.mass 0 i = 0 <;> simp [h]
  | succ d ih =>
    rw [sum_range_succ, ← ih]
    unfold kl cost
    rw [← Equiv.sum_comp (next d), Fintype.sum_prod_type, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [← mul_one (P.mass d i * _), ← P.prob d i, mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun a _ => ?_
    dsimp only
    rw [P.push, Q.push]
    by_cases hp : P.mass d i = 0
    · simp [hp]
    by_cases hk : P.ker d i a = 0
    · simp [hk]
    rw [mul_div_mul_comm, Real.log_mul (div_ne_zero hp (ac d i hp))
      (div_ne_zero hk (absCont d i a hk))]
    ring

theorem branchGap (p q a b c : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) :
    max (p*a - q*(c*b)) 0 ≤ max (p-q) 0 * a + min p q * max (a-c*b) 0 := by
  have aux := mul_le_mul_of_nonneg_left (le_max_left (a-c*b) 0) (le_min hp hq)
  refine max_le ?_ (add_nonneg (mul_nonneg (le_max_right _ _) ha)
    (mul_nonneg (le_min hp hq) (le_max_right _ _)))
  rcases le_total p q with h|h
  · rw [min_eq_left h, max_eq_right (sub_nonpos.mpr h)] at *
    nlinarith [mul_le_mul_of_nonneg_right h (mul_nonneg hc hb)]
  · rw [min_eq_right h, max_eq_left (sub_nonneg.mpr h)] at *
    linarith

def localMiss (t : ℕ) (C c : ℝ) :=
  ∑ i, min (P.mass t i) (C * Q.mass t i) * gap (P.ker t i) (Q.ker t i) c

theorem treeStep (t : ℕ) (C c : ℝ) (hC : 0 ≤ C) (hc : 0 ≤ c) :
    gap (P.mass (t+1)) (Q.mass (t+1)) (C*c) ≤
      gap (P.mass t) (Q.mass t) C + localMiss P Q t C c := by
  unfold gap localMiss
  rw [← Equiv.sum_comp (next t), Fintype.sum_prod_type, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  unfold gap
  rw [← mul_one (max _ _), ← P.prob t i, mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun a _ => ?_
  rw [P.push, Q.push, show C*c*(Q.mass t i * Q.ker t i a) =
    C*Q.mass t i*(c*Q.ker t i a) by ring]
  exact branchGap _ _ _ _ _ (P.pos t i) (mul_nonneg hC (Q.pos t i))
    (P.nn t i a) (Q.nn t i a) hc

def scale (c : ℕ → ℝ) (t : ℕ) := ∏ j ∈ range t, c j

theorem treeCoverage (start : P.mass 0 = Q.mass 0)
    (c : ℕ → ℝ) (hc : ∀ t, 0 ≤ c t) (d : ℕ) :
    gap (P.mass d) (Q.mass d) (scale c d) ≤
      ∑ t ∈ range d, localMiss P Q t (scale c t) (c t) := by
  induction d with
  | zero => simp [gap, start, scale]
  | succ d ih =>
    rw [sum_range_succ, show scale c (d+1) = scale c d * c d by
      exact prod_range_succ c d]
    exact (treeStep P Q d _ _ (prod_nonneg fun i _ => hc i) (hc d)).trans
      (add_le_add ih le_rfl)


def clip (l : I → ℝ) (τ : ℝ) (i : I) := min (l i) τ
def tail (p l : I → ℝ) (τ : ℝ) := cost p fun i => l i - clip l τ i

theorem c2Identity (q w : I → ℝ) (hq : ∑ i, q i = 1)
    (hp : ∑ i, q i * w i = 1) :
    secondMoment q w = 1 + ∑ i, q i * (w i - 1)^2 := by
  have eq : ∑ i, q i * (w i - 1)^2 =
      (∑ i, q i * (w i)^2) - 2*(∑ i, q i*w i) + ∑ i, q i := by
    rw [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [eq, hp, hq, secondMoment]
  ring

/-- w can be a censored ratio. The missing mass need not be absolutely continuous. -/
theorem censoredTransfer (p q w l : I → ℝ) (τ : ℝ)
    (hq : ∀ i, 0 ≤ q i) (hw : ∀ i, q i * w i ≤ p i) :
    cost p l ≤ tail p l τ + τ * (∑ i, (p i - q i*w i)) +
      √(secondMoment q w * cost q (fun i => (clip l τ i)^2)) := by
  have cs : (∑ i, (q i * w i) * clip l τ i)^2 ≤
      secondMoment q w * cost q (fun i => (clip l τ i)^2) := by
    unfold secondMoment cost
    apply sum_sq_le_sum_mul_sum_of_sq_le_mul
    · exact fun i _ => mul_nonneg (hq i) (sq_nonneg _)
    · exact fun i _ => mul_nonneg (hq i) (sq_nonneg _)
    · intro i _
      exact le_of_eq (by ring)
  refine le_trans ?_ (add_le_add le_rfl (Real.le_sqrt_of_sq_le cs))
  unfold tail cost
  rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  dsimp only
  have hm : clip l τ i ≤ τ := min_le_right _ _
  linarith [mul_le_mul_of_nonneg_left hm (sub_nonneg.mpr (hw i))]

theorem tailTransfer (p q l : I → ℝ) (τ C : ℝ)
    (_hp : ∀ i, 0 ≤ p i) (_hq : ∀ i, 0 ≤ q i)
    (hl : ∀ i, 0 ≤ l i) (ht : 0 ≤ τ) (_hc : 0 ≤ C) :
    cost p l ≤ tail p l τ + τ * gap p q C + C * cost q (clip l τ) := by
  unfold tail cost gap
  rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  have hn : 0 ≤ clip l τ i := le_min (hl i) ht
  have hm : clip l τ i ≤ τ := min_le_right _ _
  have hk := mul_le_mul_of_nonneg_left (le_max_left (p i-C*q i) 0) hn
  have hu := mul_le_mul_of_nonneg_right hm (le_max_right (p i-C*q i) 0)
  dsimp only
  linarith

/-- Select the tighter blanket or second-moment payment on the surviving mass. -/
theorem exposure (start : P.mass 0 = Q.mass 0)
    (c : ℕ → ℝ) (hc : ∀ t, 0 ≤ c t) (d : ℕ)
    (l w : X d → ℝ) (τ : ℝ) (ht : 0 ≤ τ) (hl : ∀ i, 0 ≤ l i)
    (ratio : ∀ i, Q.mass d i * w i = min (P.mass d i) (scale c d * Q.mass d i)) :
    cost (P.mass d) l ≤ tail (P.mass d) l τ +
      τ * (∑ t ∈ range d, localMiss P Q t (scale c t) (c t)) +
      min (scale c d * cost (Q.mass d) (clip l τ))
        √(secondMoment (Q.mass d) w * cost (Q.mass d) (fun i => (clip l τ i)^2)) := by
  have h := treeCoverage P Q start c hc d
  have eq : ∑ i, (P.mass d i - Q.mass d i * w i) =
      gap (P.mass d) (Q.mass d) (scale c d) := by
    refine sum_congr rfl fun i _ => ?_
    rw [ratio]
    rcases le_total (P.mass d i) (scale c d * Q.mass d i) with hi|hi
    · rw [min_eq_left hi, sub_self, max_eq_right (sub_nonpos.mpr hi)]
    · rw [min_eq_right hi, max_eq_left (sub_nonneg.mpr hi)]
  rw [← min_add_add_left]
  apply le_min
  · exact (tailTransfer _ _ _ _ _ (P.pos d) (Q.pos d) hl ht
      (prod_nonneg fun i _ => hc i)).trans
        (add_le_add (add_le_add le_rfl (mul_le_mul_of_nonneg_left h ht)) le_rfl)
  · have hk := censoredTransfer (P.mass d) _ w l τ (Q.pos d)
      (fun i => (ratio i).le.trans (min_le_left _ _))
    rw [eq] at hk
    exact hk.trans (add_le_add (add_le_add le_rfl (mul_le_mul_of_nonneg_left h ht)) le_rfl)

end Prefix


section Frontier
variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U W : Submodule ℝ E) [U.HasOrthogonalProjection] [W.HasOrthogonalProjection]

/-- The signed alignment bonus in Gaussian evidence, for arbitrary ridge d. -/
theorem ridgeEvidence {ι : Type} [Fintype ι] (g : ι → E) (c : ι → ℝ) (h : E) (d : ℝ)
    (solve : ∀ i, (∑ j, ⟪g i, g j⟫ * c j) + d*c i = ⟪g i, h⟫) :
    let p := ∑ i, c i • g i
    ‖h‖^2 - ‖h-p‖^2 - d*(∑ i, c i^2) = ∑ i, ⟪g i, h⟫ * c i := by
  intro p
  have hp (i : ι) : ⟪g i, p⟫ + d*c i = ⟪g i, h⟫ := by
    simpa only [p, inner_sum, real_inner_smul_right, mul_comm] using solve i
  have eq : ‖p‖^2 + d * (∑ i, c i^2) = ∑ i, ⟪g i, h⟫ * c i := by
    rw [← real_inner_self_eq_norm_sq, show ⟪p,p⟫ = ∑ i, c i * ⟪g i, p⟫ by
      simp only [p, sum_inner, real_inner_smul_left], mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by rw [← hp]; ring
  have cross : ⟪h,p⟫ = ∑ i, ⟪g i, h⟫ * c i := by
    rw [real_inner_comm]
    simp only [p, sum_inner, real_inner_smul_left, mul_comm]
  rw [norm_sub_sq_real, cross]
  linarith

/-- Optimization over a genuine span, with a fixed shrinkage step and a measured perturbation. -/
theorem oneStep (h b : E) (η : ℝ) (hb : b ∈ U) :
    ‖h‖^2 - ‖h - (η • U.starProjection h + b)‖^2 =
      η*(2-η)*‖U.starProjection h‖^2 +
      2*(1-η)*⟪U.starProjection h, b⟫ - ‖b‖^2 := by
  rw [riskSplit U h _ (U.add_mem (U.smul_mem η (U.starProjection_apply_mem h)) hb),
    ← sub_sub, norm_sub_sq_real, norm_sub_sq_real, inner_sub_left,
    real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq, norm_smul,
    mul_pow, Real.norm_eq_abs, sq_abs]
  ring

theorem optimalStep (h : E) :
    IsGreatest {r : ℝ | ∃ x ∈ U, r = ‖h‖^2 - ‖h-x‖^2} (‖U.starProjection h‖^2) := by
  constructor
  · exact ⟨_, U.starProjection_apply_mem h, by
      rw [riskSplit U h _ (U.starProjection_apply_mem h), sub_self, norm_zero]; ring⟩
  · rintro _ ⟨x,hx,rfl⟩
    rw [riskSplit U h x hx]
    exact sub_le_self _ (sq_nonneg _)

/-- A new source can open directions AND move the fit away from the new oracle.
The exact test works at any stopping time and allows both fits to be suboptimal. -/
theorem expansionFrontier (nest : U ≤ W) (h x y : E) (hx : x ∈ U) (hy : y ∈ W) :
    ‖h-x‖^2 - ‖h-y‖^2 =
      ‖W.starProjection h - U.starProjection h‖^2 +
      ‖U.starProjection h-x‖^2 - ‖W.starProjection h-y‖^2 := by
  have pu := U.starProjection_apply_mem h
  have old := riskSplit U h _ pu
  rw [sub_self, norm_zero] at old
  linarith [riskSplit W h _ (nest pu), riskSplit U h x hx, riskSplit W h y hy]

theorem teacherThreshold (nest : U ≤ W) (h x y : E) (hx : x ∈ U) (hy : y ∈ W) :
    ‖h-x‖^2 < ‖h-y‖^2 ↔
    ‖W.starProjection h - U.starProjection h‖^2 + ‖U.starProjection h-x‖^2 <
      ‖W.starProjection h-y‖^2 := by
  have eq := expansionFrontier U W nest h x y hx hy
  constructor <;> intro hh <;> linarith

/-- Residualizing one additional feature gives the exact break-even price. -/
theorem schurPrice (h g : E) (r : E) (t : ℝ)
    (res : r = g - U.starProjection g)
    (normal : t*‖r‖^2 = ⟪h,r⟫) (nz : r ≠ 0)
    (aug : W.starProjection h = U.starProjection h + t • r) :
    ‖W.starProjection h-U.starProjection h‖^2 =
      ⟪h-U.starProjection h,g⟫^2 / (‖g‖^2 - ‖U.starProjection g‖^2) := by
  have hr : ‖r‖^2 = ‖g‖^2 - ‖U.starProjection g‖^2 := by
    have hp := riskSplit U g _ (U.starProjection_apply_mem g)
    rw [sub_self, norm_zero] at hp
    rw [res]
    linarith
  have inh : ⟪h-U.starProjection h,g⟫ = ⟪h,r⟫ := by
    rw [res, inner_sub_left, inner_sub_right, Submodule.inner_starProjection_left_eq_right]
  rw [aug, add_sub_cancel_left, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, inh, ← normal, ← hr]
  exact (eq_div_iff (pow_ne_zero 2 (norm_ne_zero_iff.mpr nz))).mpr (by ring)

end Frontier

/-- Exact repair for a positive descending triple with a negative minor.
The two differences adjacent to the central one move up, the central one moves down. -/
theorem sharpRepair (x y z : ℝ) (hz : 0 < z) (hy : z ≤ y) (hx : y ≤ x)
    (bad : x*z < y^2) :
    let δ := (y^2-x*z)/(x+2*y+z)
    0 < δ ∧ δ < y ∧ (x+δ)*(z+δ) = (y-δ)^2 ∧
      0 < (y-δ)/(x+δ) ∧ (y-δ)/(x+δ) < 1 := by
  intro δ
  have yp := hz.trans_le hy
  have xp := yp.trans_le hx
  have hp : 0 < δ := div_pos (sub_pos.mpr bad) (by positivity)
  have eq : δ*(x+2*y+z) = y^2-x*z := div_mul_cancel₀ _ (by positivity)
  have lt : δ < y := by
    apply lt_of_mul_lt_mul_right _ (show 0 ≤ x+2*y+z by positivity)
    nlinarith [mul_pos xp hz, mul_pos yp xp, mul_pos yp hz]
  refine ⟨hp, lt, by linarith, div_pos (sub_pos.mpr lt) (by positivity), ?_⟩
  exact (div_lt_one (by positivity : 0 < x+δ)).mpr (by linarith)


section Sequence
variable {A : Type} [Fintype A] {X : ℕ → Type} [∀ t, Fintype (X t)]
    {next : ∀ t, X t × A ≃ X (t+1)} (P Q N : Law X A next)

def layerLoss (d : ℕ) (i : X d) := kl (P.ker d i) (Q.ker d i)
def frozen (H : ℕ) := ∑ t ∈ range H, cost (N.mass t) (layerLoss P Q t)

/-- N is the bank and Q the teacher. Their kernels need not coincide. -/
theorem trajectoryCertificate (common : P.mass 0 = Q.mass 0) (bank : P.mass 0 = N.mass 0)
    (ac : ∀ t i, P.mass t i ≠ 0 → Q.mass t i ≠ 0)
    (ker : ∀ t i a, P.ker t i a ≠ 0 → Q.ker t i a ≠ 0)
    (c τ : ℕ → ℝ) (hc : ∀ t, 0 ≤ c t) (ht : ∀ t, 0 ≤ τ t)
    (w : ∀ t, X t → ℝ)
    (ratio : ∀ d i, N.mass d i * w d i = min (P.mass d i) (scale c d * N.mass d i)) (H : ℕ) :
    kl (P.mass H) (Q.mass H) - frozen P Q N H ≤
      ∑ d ∈ range H, (tail (P.mass d) (layerLoss P Q d) (τ d) +
        τ d * (∑ t ∈ range d, localMiss P N t (scale c t) (c t)) +
        min (scale c d * cost (N.mass d) (clip (layerLoss P Q d) (τ d)))
          √(secondMoment (N.mass d) (w d) *
            cost (N.mass d) (fun i => (clip (layerLoss P Q d) (τ d) i)^2)) -
        cost (N.mass d) (layerLoss P Q d)) := by
  rw [chainKL P Q common ac ker, frozen, ← sum_sub_distrib]
  refine sum_le_sum fun d _ => sub_le_sub (exposure P N bank c hc d _ _
    _ (ht d) ?_ (ratio d)) le_rfl
  intro i
  have hn := nonnegativePart _ _ true (P.nn d i) (Q.nn d i) (ker d i)
  have hm := nonnegativePart _ _ false (P.nn d i) (Q.nn d i) (ker d i)
  rw [← splitKL _ _ ((P.prob d i).trans (Q.prob d i).symm)]
  exact add_nonneg hn hm

/-- Exact propagation of the second moment under uncensored branch ratios. -/
theorem c2Tree (d : ℕ) (w : X d → ℝ) (u : X (d+1) → ℝ) (v : X d → A → ℝ)
    (path : ∀ i a, u (next d (i,a)) = w i * v i a) :
    secondMoment (N.mass (d+1)) u =
      ∑ i, N.mass d i * w i^2 * secondMoment (N.ker d i) (v i) := by
  unfold secondMoment
  rw [← Equiv.sum_comp (next d), Fintype.sum_prod_type]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun a _ => ?_
  rw [N.push, path]
  ring
end Sequence


section Sharp

/-- The repair uses the same four level errors in the three overlapping differences. -/
theorem repairedLevels (a b c d ε : ℝ) (x y z : ℝ)
    (hx : x = a-b+2*ε) (hy : y = b-c-2*ε) (hz : z = c-d+2*ε)
    (psd : x*z = y^2) (hp : 0 < y) (hl : y < x) :
    ∃ F A r : ℝ, 0 < A ∧ 0 < r ∧ r < 1 ∧
      F+A = a+ε ∧ F+A*r = b-ε ∧ F+A*r^2 = c+ε ∧ F+A*r^3 = d-ε := by
  have xx := hp.trans hl
  let r := y/x
  have rp : 0 < r := div_pos hp xx
  have rl : r < 1 := (div_lt_one xx).mpr hl
  let A := x/(1-r)
  have hA : A*(1-r) = x := div_mul_cancel₀ _ (sub_ne_zero.mpr rl.ne')
  have hr : r*x = y := div_mul_cancel₀ _ xx.ne'
  have hr' : r*y = z := by
    apply mul_right_cancel₀ xx.ne'
    linear_combination y*hr - psd
  refine ⟨a+ε-A,A,r,div_pos xx (sub_pos.mpr rl),rp,rl,?_,?_,?_,?_⟩
  · ring
  · linarith
  · linarith [congrArg (fun t => r*t) hA]
  · have hh : r^2*x = z := by linear_combination r*hr + hr'
    linarith [congrArg (fun t => r*t) hA, congrArg (fun t => r^2*t) hA]

/-- A gap threshold specific to each parent, including exact loss of support. -/
theorem adaptiveGap {A : Type} [Fintype A] {X : ℕ → Type} [∀ t, Fintype (X t)]
    {next : ∀ t, X t × A ≃ X (t+1)} (P Q : Law X A next)
    (d : ℕ) (C : ℝ) (hc : 0 ≤ C) :
    gap (P.mass (d+1)) (Q.mass (d+1)) C =
    ∑ i, P.mass d i * gap (P.ker d i) (Q.ker d i) (C * Q.mass d i / P.mass d i) := by
  unfold gap
  rw [← Equiv.sum_comp (next d), Fintype.sum_prod_type]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun a _ => ?_
  rw [P.push, Q.push]
  by_cases h : P.mass d i = 0
  · rw [h, zero_mul, zero_mul, max_eq_right (sub_nonpos.mpr
      (mul_nonneg hc (mul_nonneg (Q.pos _ _) (Q.nn _ _ _))))]
  · rw [mul_max_of_nonneg _ _ (P.pos d i), mul_zero, mul_sub, ← mul_assoc (P.mass d i),
      mul_div_cancel₀ _ h, ← mul_assoc C]

/-- Only tail on undercovered mass costs extra if the uncapped bank risk is available. -/
theorem deficitTail {I : Type} [Fintype I] (p q l : I → ℝ) (τ C : ℝ)
    (hl : ∀ i, 0 ≤ l i) :
    cost p l ≤ C*cost q l + τ * gap p q C +
      tail (fun i => max (p i-C*q i) 0) l τ := by
  unfold tail cost gap
  rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  dsimp only
  have hm : clip l τ i ≤ τ := min_le_right _ _
  linarith [mul_le_mul_of_nonneg_right (le_max_left (p i-C*q i) 0) (hl i),
    mul_le_mul_of_nonneg_left hm (le_max_right (p i-C*q i) 0)]

/-- Perfect agreement even on the same deterministic looping policy is possible. -/
theorem blindAgreement {I : Type} [Fintype I] (p : I → ℝ) :
    kl p p = 0 ∧ excess p p true = 0 ∧ excess p p false = 0 := by
  unfold kl cost excess
  refine ⟨sum_eq_zero ?_,sum_eq_zero ?_,sum_eq_zero ?_⟩ <;>
    intro i _ <;> by_cases h : p i = 0 <;> simp [h]

variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Two orthogonal components give an exact tenfold finite-horizon separation
when only one is visible and the larger space contains the entire target. -/
theorem tenfold (U W : Submodule ℝ E) [U.HasOrthogonalProjection] [W.HasOrthogonalProjection]
    (u v : E) (hu : u ∈ U) (hv : ∀ x ∈ U, ⟪v,x⟫ = 0)
    (hw : u+v ∈ W) (ratio : ‖v‖ = 3*‖u‖) (s : ℝ) :
    ‖u+v‖^2 - ‖(u+v) - s • W.starProjection (u+v)‖^2 =
    10 * (‖u+v‖^2 - ‖(u+v) - s • U.starProjection (u+v)‖^2) := by
  have hp : U.starProjection (u+v) = u := by
    apply Submodule.eq_starProjection_of_mem_of_inner_eq_zero hu
    simpa only [add_sub_cancel_left] using hv
  have e := oneStep U (u+v) 0 s U.zero_mem
  have f := oneStep W (u+v) 0 s W.zero_mem
  have h : ⟪u,v⟫ = 0 := by rw [real_inner_comm]; exact hv _ hu
  simp only [inner_zero_right, norm_zero, add_zero, mul_zero, hp,
    Submodule.starProjection_eq_self_iff.mpr hw] at e f
  rw [hp, Submodule.starProjection_eq_self_iff.mpr hw, f, e, norm_add_sq_real, h, ratio]
  ring

/-- A low loss on the old span leaves little room for a change in source weights.
This uses the score at the old solution and an upper curvature control on the
mixture operator, without assuming its two Hessians commute. -/
theorem conflictLower (H : E →ₗ[ℝ] E) (x z g : E) (w L : ℝ)
    (mix : H (z-x) = -(w • g)) (smooth : ∀ u, ‖H u‖ ≤ L*‖u‖) :
    w^2*‖g‖^2 ≤ L^2*‖z-x‖^2 := by
  have h := pow_le_pow_left₀ (norm_nonneg _) (smooth (z-x)) 2
  rw [mix, norm_neg, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, mul_pow] at h
  exact h
end Sharp



theorem fisherLogWide (x : ι → ℝ) [Fintype ι] (A a W : ℝ) (ha : 0 ≤ a) (hw : 1 ≤ W)
    (hx : ∀ i, x i ∈ Set.Icc (0:ℝ) W) :
    volume (jac x (A*a) a) ≤ 3*(Fintype.card ι:ℝ)^3*A^2*W^4*(a*W)^6 := by
  refine (fisherLogRate x A a W ha (by linarith) hx).trans ?_
  have h := one_le_pow₀ hw (n := 4)
  exact mul_le_mul_of_nonneg_right (le_mul_of_one_le_right (by positivity) h) (by positivity)

theorem noUniformSixth (C : ℝ) :
    ∃ a : ℝ, 0 < a ∧ a*2 ≤ 1 ∧
      C*2^4*(a*2)^6 < volume (jac ![0,1,2] 1 a) := by
  let a := 1 / (2 + 65536*|C|)
  have ha : 0 < a := by unfold a; positivity
  have e : a*(2+65536*|C|) = 1 := one_div_mul_cancel (by positivity)
  have h : a ≤ 1/2 := by nlinarith [mul_nonneg ha.le (abs_nonneg C)]
  refine ⟨a,ha,by linarith,lt_of_not_ge ?_⟩
  intro hh
  have hc := fisherObstruction a C ha h hh
  have he : 65536*C*a^2 ≤ 65536*|C| * a^2 := by gcongr; exact le_abs_self _
  nlinarith [congrArg (fun t => a*t) e, sq_nonneg a]

/-- Sharp sup-norm distance for the descending, log-concave difference case. -/
theorem repairMinimum (L M : ℕ → ℝ) (k : ℕ) (ε : ℝ)
    (close : ∀ i ∈ range 4, |L (k+i) - M (k+i)| ≤ ε)
    (psd : 0 ≤ minor M k) (left : 0 ≤ diff M k) (right : 0 ≤ diff M (k+2))
    (hz : 0 < diff L (k+2)) (hy : diff L (k+2) ≤ diff L (k+1))
    (hx : diff L (k+1) ≤ diff L k) (bad : minor L k < 0) :
    -minor L k / (2*(diff L k + 2*diff L (k+1) + diff L (k+2))) ≤ ε := by
  have yp := hz.trans_le hy
  have xp := yp.trans_le hx
  apply (div_le_iff₀ (by positivity)).mpr
  by_cases hh : 2*ε ≤ diff L (k+1)
  · linarith [hankelViolation L M k ε close psd left right hh]
  · have hs := sharpRepair _ _ _ hz hy hx (sub_neg.mp bad)
    have hlt := hs.2.1
    have he := (div_lt_iff₀ (by positivity)).mp hlt
    have ht := mul_le_mul_of_nonneg_right (le_of_not_ge hh)
      (show 0 ≤ diff L k + 2*diff L (k+1) + diff L (k+2) by positivity)
    unfold minor
    linarith

section Coupling
variable {E V : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [AddCommGroup V] [Module ℝ V]

/-- When the invisible parameter component only acts on missing prefixes, its
evaluation norm upper bounds the Schur residual. The bound is one-sided. -/
theorem supportUpper {I : Type} [Fintype I] (B : V →ₗ[ℝ] E) (S : Submodule ℝ V)
    (θ a v : V) (ha : a ∈ S) (hv : v ∈ S)
    (normal : ∀ w ∈ S, ⟪B (θ-a), B w⟫ = 0)
    (p q l : I → ℝ) (C τ : ℝ) (hl : ∀ i, 0 ≤ l i)
    (invisible : cost q l = 0) (measured : ‖B (θ-v)‖^2 = cost p l) :
    ‖B (θ-a)‖^2 ≤ τ * gap p q C + tail (fun i => max (p i-C*q i) 0) l τ := by
  have h := deficitTail p q l τ C hl
  rw [invisible, mul_zero, zero_add, ← measured,
    (supportConflict B S θ a v ha hv normal).1] at h
  exact (le_add_of_nonneg_right (sq_nonneg _)).trans h

/-- A conditioned direction with nonzero projected teacher force has a finite
break-even threshold even when adding teacher samples opens new directions. -/
theorem forceThreshold (U W : Submodule ℝ E) [U.HasOrthogonalProjection] [W.HasOrthogonalProjection]
    (nest : U ≤ W) (h x y g : E) (hx : x ∈ U) (hy : y ∈ W)
    (H : E →ₗ[ℝ] E) (w L : ℝ)
    (mix : H (y-W.starProjection h) = -(w • g)) (smooth : ∀ v, ‖H v‖ ≤ L*‖v‖)
    (large : L^2*(‖W.starProjection h-U.starProjection h‖^2 +
      ‖U.starProjection h-x‖^2) < w^2*‖g‖^2) :
    ‖h-x‖^2 < ‖h-y‖^2 := by
  apply (teacherThreshold U W nest h x y hx hy).mpr
  have hp := large.trans_le (conflictLower H _ _ g w L mix smooth)
  rw [norm_sub_rev y] at hp
  exact lt_of_mul_lt_mul_left hp (sq_nonneg _)

/-- Best update on the ray generated by a fixed nonzero aggregate gradient. -/
theorem rayOracle (h g : E) (hg : g ≠ 0) :
    IsGreatest {r : ℝ | ∃ t : ℝ, 0 ≤ t ∧ r = ‖h‖^2 - ‖h-t • g‖^2}
      ((max ⟪h,g⟫ 0)^2 / ‖g‖^2) := by
  have hp : 0 < ‖g‖^2 := pow_pos (norm_pos_iff.mpr hg) _
  have gain (t : ℝ) : ‖h‖^2 - ‖h-t • g‖^2 = 2*t*⟪h,g⟫ - t^2*‖g‖^2 := by
    rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
    ring
  constructor
  · rcases le_total ⟪h,g⟫ 0 with he|he
    · exact ⟨0,le_rfl,by simp [max_eq_right he]⟩
    · refine ⟨⟪h,g⟫/‖g‖^2,div_nonneg he hp.le,?_⟩
      rw [gain, max_eq_left he]
      field_simp
      ring
  · rintro _ ⟨t,ht,rfl⟩
    rw [gain, le_div_iff₀ hp]
    have h1 := mul_le_mul_of_nonneg_left (le_max_left ⟪h,g⟫ 0)
      (show 0 ≤ 2*t*‖g‖^2 by positivity)
    nlinarith [sq_nonneg (t*‖g‖^2-max ⟪h,g⟫ 0)]
end Coupling


section Sampling
variable {I : Type} [Fintype I]

/-- Importance-free, single-action readout for either KL part, with common positive support. -/
theorem actionSplit (p q : I → ℝ) (s : Bool)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) :
    cost p (fun i => if decide (q i < p i) = s then
      exp (log (q i / p i)) - 1 - log (q i / p i) else 0) = excess p q s := by
  unfold cost excess
  refine sum_congr rfl fun i _ => ?_
  dsimp only
  split
  · rw [Real.exp_log (div_pos (hq i) (hp i)), mul_sub, mul_sub, mul_div_cancel₀ _ (hp i).ne',
      ← inv_div, Real.log_inv]
    ring
  · ring

/-- Kish and entropy effective counts for the empirical law with multiplicities. -/
theorem empiricalESS (w : I → ℝ) (_hw : ∀ i, 0 ≤ w i)
    (mass : ∑ i, w i = (Fintype.card I:ℝ)) (n : 0 < (Fintype.card I:ℝ)) :
    kish w / (Fintype.card I:ℝ) =
      1 / secondMoment (fun _ => 1/(Fintype.card I:ℝ)) w ∧
    entropyESS w / (Fintype.card I:ℝ) =
      exp (-kl (fun i => w i/(Fintype.card I:ℝ)) (fun _ => 1/(Fintype.card I:ℝ))) := by
  let N := (Fintype.card I:ℝ)
  constructor
  · rw [kish, mass, secondMoment, ← mul_sum, div_mul_eq_mul_div, one_mul]
    by_cases h : (∑ i, w i^2) = 0
    · simp [h]
    field_simp
  · rw [entropyESS, mass, kl, cost]
    have norm : ∑ i, w i / N = 1 := by rw [← sum_div, mass]; exact div_self n.ne'
    have shift : ∑ i, w i/N * log (w i/N/(1/N)) =
        (∑ i, w i/N * log (w i/N)) + log N := by
      calc
        _ = ∑ i, (w i/N * log (w i/N) + w i/N * log N) := by
          refine sum_congr rfl fun i _ => ?_
          by_cases h : w i = 0
          · simp [h]
          have hn : 0 < N := n
          rw [one_div, div_inv_eq_mul, Real.log_mul (div_ne_zero h hn.ne') hn.ne', mul_add]
        _ = _ := by rw [sum_add_distrib, ← sum_mul, norm, one_mul]
    rw [shift, neg_add, Real.exp_add, Real.exp_neg (log N), Real.exp_log n, div_eq_mul_inv]
end Sampling


section Identification
/-- Four consecutive differences recover the two coefficients of the characteristic
polynomial. No level or floor enters the linear system. -/
theorem pronyTwo (x y z t r s : ℝ) (u v : ℝ)
    (hx : x = u+v) (hy : y = u*r+v*s) (hz : z = u*r^2+v*s^2)
    (ht : t = u*r^3+v*s^3) (hu : 0 < u) (hv : 0 < v) (hrs : r ≠ s) :
    0 < x*z-y^2 ∧ (x*t-y*z)/(x*z-y^2) = r+s ∧ (y*t-z^2)/(x*z-y^2) = r*s := by
  have h : 0 < x*z-y^2 := by
    rw [show x*z-y^2 = u*v*(r-s)^2 by rw [hx,hy,hz]; ring]
    exact mul_pos (mul_pos hu hv) (sq_pos_of_ne_zero (sub_ne_zero.mpr hrs))
  exact ⟨h, (div_eq_iff h.ne').mpr (by rw [hx,hy,hz,ht]; ring),
    (div_eq_iff h.ne').mpr (by rw [hx,hy,hz,ht]; ring)⟩

/-- Residual test of any proposed rate pair, retaining the shared errors
between the four input levels. -/
theorem pronyResidual (L M : ℕ → ℝ) (k : ℕ) (r s ε : ℝ)
    (hr : 0 ≤ r) (hs : 0 ≤ s)
    (close : ∀ i ∈ range 4, |L (k+i) - M (k+i)| ≤ ε)
    (recurs : diff M (k+2) - (r+s)*diff M (k+1) + r*s*diff M k = 0) :
    |diff L (k+2) - (r+s)*diff L (k+1) + r*s*diff L k| ≤
      2*(1+r)*(1+s)*ε := by
  have hd (i : ℕ) (hi : i ≤ 2) : |diff L (k+i) - diff M (k+i)| ≤ 2*ε := by
    have h := abs_le.mp (close i (mem_range.mpr (by omega)))
    have h' := abs_le.mp (close (i+1) (mem_range.mpr (by omega)))
    rw [← Nat.add_assoc] at h'
    unfold diff
    rw [abs_le]
    constructor <;> linarith
  have h := abs_le.mp (hd 0 (by decide))
  simp only [Nat.add_zero] at h
  have h1 := abs_le.mp (hd 1 (by decide))
  have h2 := abs_le.mp (hd 2 (by decide))
  have hu := mul_le_mul_of_nonneg_left h.2 (mul_nonneg hr hs)
  have hl := mul_le_mul_of_nonneg_left h.1 (mul_nonneg hr hs)
  have hv := mul_le_mul_of_nonneg_left h1.2 (add_nonneg hr hs)
  have hw := mul_le_mul_of_nonneg_left h1.1 (add_nonneg hr hs)
  rw [abs_le]
  constructor <;> linarith
end Identification

section Budget
variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Submodule ℝ E) [U.HasOrthogonalProjection]

/-- The clean residual and transported source bias use the same ordered maps.
No symmetry, simultaneous diagonalization, scalar learning rate, or commutation. -/
theorem orderedBudget (h : E) (x a b e : ℕ → E) (D : ℕ → E →ₗ[ℝ] E)
    (hx : ∀ t, x t ∈ U) (x0 : x 0 = 0) (a0 : a 0 = U.starProjection h) (b0 : b 0 = 0)
    (step : ∀ t, x (t+1) = U.starProjection h - D t (U.starProjection h-x t) + e t)
    (clean : ∀ t, a (t+1) = D t (a t)) (bias : ∀ t, b (t+1) = D t (b t) + e t) (n : ℕ) :
    (‖h‖^2 - ‖h-x n‖^2 = ‖U.starProjection h‖^2 - ‖a n - b n‖^2) ∧
    ‖U.starProjection h‖^2 - (‖a n‖+‖b n‖)^2 ≤ ‖h‖^2 - ‖h-x n‖^2 ∧
    ‖h‖^2 - ‖h-x n‖^2 ≤ ‖U.starProjection h‖^2 - (‖a n‖-‖b n‖)^2 := by
  have eq : U.starProjection h-x n = a n - b n := by
    induction n with
    | zero => rw [x0,a0,b0]
    | succ n ih =>
      rw [step, clean, bias, ih, map_sub]
      abel
  exact ⟨by rw [riskSplit U h _ (hx n), eq],transferBand U h _ _ _ (hx n) eq⟩

/-- Certified worsening without observing the new fit. The clean and biased
paths can each be bounded by applying the previous identity to their own source. -/
theorem budgetThreshold (W : Submodule ℝ E) [W.HasOrthogonalProjection] (nest : U ≤ W)
    (h x y a b c d : E) (hx : x ∈ U) (hy : y ∈ W)
    (old : U.starProjection h-x = a-b) (new : W.starProjection h-y = c-d)
    (sep : ‖W.starProjection h-U.starProjection h‖^2 + (‖a‖+‖b‖)^2 < (‖c‖-‖d‖)^2) :
    ‖h-x‖^2 < ‖h-y‖^2 := by
  apply (teacherThreshold U W nest h x y hx hy).mpr
  linarith [(transferBand U h x a b hx old).1, (transferBand W h y c d hy new).2,
    riskSplit U h x hx, riskSplit W h y hy]
end Budget

section SharedPrefixes

def binary (s : ℝ) : Fin 2 → ℝ := ![s, 1-s]
def binaryKL (s r : ℝ) := kl (binary s) (binary r)

theorem binaryNonneg {s r : ℝ} (hs : s ∈ Set.Ioo (0:ℝ) 1) (hr : r ∈ Set.Ioo (0:ℝ) 1) :
    0 ≤ binaryKL s r := by
  have pos (x : ℝ) (hx : x ∈ Set.Ioo (0:ℝ) 1) : ∀ i, 0 < binary x i := by
    intro i
    fin_cases i
    · exact hx.1
    · exact sub_pos.mpr hx.2
  have side (b : Bool) := nonnegativePart (binary s) (binary r) b
    (fun i => (pos _ hs i).le) (fun i => (pos _ hr i).le) (fun i _ => (pos _ hr i).ne')
  unfold binaryKL
  rw [← splitKL _ _ (by simp [Fin.sum_univ_two, binary])]
  exact add_nonneg (side _) (side _)

/-- Reversing the teacher on one of two equally likely tied prefixes
leaves a policy-independent residual and a KL to the uniform student. -/
theorem tiedPrefixes {s r : ℝ} (hs : s ∈ Set.Ioo (0:ℝ) 1) (hr : r ∈ Set.Ioo (0:ℝ) 1) :
    (binaryKL s r + binaryKL s (1-r))/2 =
      binaryKL (1/2) r + binaryKL s (1/2) := by
  have h : (1:ℝ) - 1/2 = 1/2 := by norm_num
  simp only [binaryKL, kl, cost, Fin.sum_univ_two, binary, Matrix.cons_val_zero,
    Matrix.cons_val_one, sub_sub_cancel, h]
  have hs' := (sub_pos.mpr hs.2).ne'
  have hr' := (sub_pos.mpr hr.2).ne'
  have hh : (1:ℝ)/2 ≠ 0 := by norm_num
  simp only [Real.log_div hs.1.ne' hr.1.ne', Real.log_div hs' hr',
    Real.log_div hs.1.ne' hr', Real.log_div hs' hr.1.ne', Real.log_div hh hr.1.ne',
    Real.log_div hh hr', Real.log_div hs.1.ne' hh, Real.log_div hs' hh]
  ring

def tiedRisk (s t r : ℝ) :=
  binaryKL s r / 10 + 9/10 * ((binaryKL t r + binaryKL t (1-r))/2)

/-- Two independent blocks of shared logits, with masses 1/10 and 9/10.
For the aligned teacher both blocks can use the same update. For the conflicting
teacher optimizing the second block cannot improve upon leaving it uniform. -/
theorem tenfoldKL {s t r : ℝ} (ht : t ∈ Set.Ioo (0:ℝ) 1) (hr : r ∈ Set.Ioo (0:ℝ) 1) :
    tiedRisk (1/2) (1/2) r = binaryKL (1/2) r ∧
    binaryKL (1/2) r - binaryKL s r =
      10 * (binaryKL (1/2) r - tiedRisk s (1/2) r) ∧
    tiedRisk s (1/2) r ≤ tiedRisk s t r := by
  have half : (1:ℝ)/2 ∈ Set.Ioo (0:ℝ) 1 := by constructor <;> norm_num
  have eq : binaryKL (1/2) (1/2) = 0 := (blindAgreement (binary (1/2))).1
  unfold tiedRisk
  rw [tiedPrefixes half hr, tiedPrefixes ht hr, eq]
  refine ⟨by ring, by ring, ?_⟩
  linarith [binaryNonneg ht half]

def oddsLog (x : ℝ) := log x - log (1-x)
def pairLoss (w s r : ℝ) := w * binaryKL s r + (1-w) * binaryKL s (1-r)

theorem binaryStrict {s r : ℝ} (hs : s ∈ Set.Ioo (0:ℝ) 1) (hr : r ∈ Set.Ioo (0:ℝ) 1)
    (ne : s ≠ r) : 0 < binaryKL s r := by
  have p := hs.1
  have q := sub_pos.mpr hs.2
  have a := mul_lt_mul_of_pos_left (Real.log_lt_sub_one_of_pos (div_pos hr.1 p)
    (fun h => ne ((div_eq_one_iff_eq p.ne').mp h).symm)) p
  have b := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos (sub_pos.mpr hr.2) q)) q.le
  rw [mul_sub, mul_div_cancel₀ _ p.ne', ← inv_div, Real.log_inv] at a
  rw [mul_sub, mul_div_cancel₀ _ q.ne', ← inv_div, Real.log_inv] at b
  simp only [binaryKL, kl, cost, Fin.sum_univ_two, binary, Matrix.cons_val_zero, Matrix.cons_val_one]
  linarith

/-- The mixture optimum is interior for either sign and at every source weight. -/
theorem oddsSolution (u : ℝ) :
    ∃ t ∈ Set.Ioo (0:ℝ) 1, oddsLog t = u := by
  have hp := exp_pos u
  have hp' : 0 < 1 + exp u := by positivity
  let t := exp u / (1 + exp u)
  have ht : 0 < t := div_pos hp hp'
  have eq : 1-t = 1 / (1 + exp u) := by
    dsimp [t]
    field_simp
    ring
  have hq : 0 < 1-t := eq.symm ▸ div_pos one_pos hp'
  refine ⟨t, ⟨ht,sub_pos.mp hq⟩, ?_⟩
  rw [oddsLog, ← Real.log_div ht.ne' hq.ne', eq]
  simp [t, div_mul_cancel₀ _ hp'.ne']

theorem pairOptimum {s r t : ℝ} (w : ℝ) (hs : s ∈ Set.Ioo (0:ℝ) 1)
    (hr : r ∈ Set.Ioo (0:ℝ) 1) (ht : t ∈ Set.Ioo (0:ℝ) 1)
    (balance : oddsLog t = (2*w-1)*oddsLog r) :
    pairLoss w s r - pairLoss w t r = binaryKL s t ∧ pairLoss w t r ≤ pairLoss w s r := by
  have eq : pairLoss w s r - pairLoss w t r = binaryKL s t := by
    have hs' := (sub_pos.mpr hs.2).ne'
    have hr' := (sub_pos.mpr hr.2).ne'
    have ht' := (sub_pos.mpr ht.2).ne'
    simp only [pairLoss, binaryKL, kl, cost, Fin.sum_univ_two, binary, Matrix.cons_val_zero,
      Matrix.cons_val_one, sub_sub_cancel]
    simp only [Real.log_div hs.1.ne' hr.1.ne', Real.log_div hs' hr',
      Real.log_div hs.1.ne' hr', Real.log_div hs' hr.1.ne',
      Real.log_div ht.1.ne' hr.1.ne', Real.log_div ht' hr',
      Real.log_div ht.1.ne' hr', Real.log_div ht' hr.1.ne',
      Real.log_div hs.1.ne' ht.1.ne', Real.log_div hs' ht']
    unfold oddsLog at balance
    linear_combination (s-t)*balance
  exact ⟨eq,sub_nonneg.mp (eq.symm ▸ binaryNonneg hs ht)⟩

/-- Exact joint coverage and conflict law. Target prefixes are balanced, the
fixed source has weights w and 1-w. Both supports are full. -/
theorem coverageConflict {r t w : ℝ} (hw : w ∈ Set.Ioo (0:ℝ) 1)
    (hr : r ∈ Set.Ioo (0:ℝ) 1) (ht : t ∈ Set.Ioo (0:ℝ) 1)
    (balance : oddsLog t = (2*w-1)*oddsLog r) (force : (2*w-1)*oddsLog r ≠ 0) :
    let c₂ := secondMoment (binary w) ![(1/2)/w,(1/2)/(1-w)]
    (oddsLog t)^2 = (1 - 1/c₂)*(oddsLog r)^2 ∧
    pairLoss (1/2) t r - pairLoss (1/2) (1/2) r = binaryKL t (1/2) ∧
    pairLoss (1/2) (1/2) r < pairLoss (1/2) t r := by
  intro c₂
  have hp := hw.1
  have hq := sub_pos.mpr hw.2
  have c : c₂ = 1 / (4*w*(1-w)) := by
    simp only [c₂, secondMoment, Fin.sum_univ_two, binary, Matrix.cons_val_zero, Matrix.cons_val_one]
    field_simp
    ring
  have half : (1:ℝ)/2 ∈ Set.Ioo (0:ℝ) 1 := by constructor <;> norm_num
  have hz : oddsLog (1/2) = 0 := by
    rw [oddsLog, show (1:ℝ)-1/2 = 1/2 by norm_num, sub_self]
  have ne : t ≠ 1/2 := fun h => force (balance.symm.trans ((congrArg oddsLog h).trans hz))
  have e := (pairOptimum (1/2) ht hr half (by rw [hz]; ring)).1
  refine ⟨?_, e, sub_pos.mp (e.symm ▸ binaryStrict ht half ne)⟩
  rw [balance,c,one_div_one_div]
  ring

variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def rayGain (h g : E) := (max ⟪h,g⟫ 0)^2 / ‖g‖^2

/-- A source can have positive alignment and still hurt at every positive weight.
The test uses only the old and incremental gradient Gram, before any refit. -/
theorem weightSwitch (h g t : E) (w : ℝ) (hw : 0 < w)
    (ha : 0 < ⟪h,g⟫) (hb : 0 ≤ ⟪h,t⟫) :
    let a := ⟪h,g⟫
    let b := ⟪h,t⟫
    rayGain h (g + w • t) < rayGain h g ↔
      2*a*(b*‖g‖^2 - a*⟪g,t⟫) < w*(a^2*‖t‖^2 - b^2*‖g‖^2) := by
  have pos : 0 < ⟪h,g + w • t⟫ := by
    rw [inner_add_right, real_inner_smul_right]
    exact add_pos_of_pos_of_nonneg ha (mul_nonneg hw.le hb)
  have nn (x : E) (hx : 0 < ⟪h,x⟫) : 0 < ‖x‖^2 := by
    have nz : x ≠ 0 := by intro e; simp [e] at hx
    exact pow_pos (norm_pos_iff.mpr nz) _
  dsimp only [rayGain]
  rw [max_eq_left pos.le, max_eq_left ha.le, div_lt_div_iff₀ (nn _ pos) (nn _ ha),
    inner_add_right, real_inner_smul_right, norm_add_sq_real, real_inner_smul_right,
    norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  conv_rhs => rw [← mul_lt_mul_iff_right₀ hw]
  constructor <;> intro e <;> linarith
end SharedPrefixes

#print axioms binaryNonneg
#print axioms tiedPrefixes
#print axioms tenfoldKL
#print axioms binaryStrict
#print axioms oddsSolution
#print axioms pairOptimum
#print axioms coverageConflict
#print axioms weightSwitch

#print axioms gramCapture
#print axioms riskSplit
#print axioms finiteTransfer
#print axioms transferBand
#print axioms captureDrift
#print axioms supportConflict
#print axioms schurResidual
#print axioms teacherHurts
#print axioms removeFloor
#print axioms hankelIdentity
#print axioms hankelPSD
#print axioms singleRate
#print axioms hankelViolation
#print axioms minorStability
#print axioms expRemainder
#print axioms gramEntry
#print axioms gramVolume
#print axioms fisherWindow
#print axioms fisherLogRate
#print axioms fisherThree
#print axioms fisherObstruction
#print axioms splitKL
#print axioms nonnegativePart
#print axioms chainKL
#print axioms branchGap
#print axioms treeStep
#print axioms treeCoverage
#print axioms c2Identity
#print axioms censoredTransfer
#print axioms tailTransfer
#print axioms exposure
#print axioms ridgeEvidence
#print axioms oneStep
#print axioms optimalStep
#print axioms expansionFrontier
#print axioms teacherThreshold
#print axioms schurPrice
#print axioms sharpRepair
#print axioms trajectoryCertificate
#print axioms c2Tree
#print axioms repairedLevels
#print axioms adaptiveGap
#print axioms deficitTail
#print axioms blindAgreement
#print axioms tenfold
#print axioms conflictLower
#print axioms fisherLogWide
#print axioms noUniformSixth
#print axioms repairMinimum
#print axioms supportUpper
#print axioms forceThreshold
#print axioms rayOracle
#print axioms actionSplit
#print axioms empiricalESS
#print axioms pronyTwo
#print axioms pronyResidual
#print axioms orderedBudget
#print axioms budgetThreshold

end PairAndRollout
