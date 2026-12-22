import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Topology.Algebra.Module.Basic
import Mathlib.Tactic

/-!
# S-Step Finite-Reuse Outer Map Recurrence & Non-Potential Counterexample

Formalizes Proposition 1 (`prop:feedback`) from `feedback.tex` and §1.3 of
`ASTRA_XHIGH_AUDIT_REPORT.md`:
1. Linear recurrence `e (s + 1) = A *ᵥ e s - η • (Γ *ᵥ e 0)` has closed form
   `e S = M_S *ᵥ e 0` with `M_S = A^S - η • (∑ j ∈ range S, A^j) * Γ`.
2. Geometric telescoping `(1 - A) * (∑ j ∈ range S, A^j) = 1 - A^S`.
3. Inverse form `M_S = A^S - H⁻¹ * (1 - A^S) * Γ` without commuting `Γ` past `H`.
4. Special case `M_1 = 1 - η • (H + Γ)` and asymptotic limit `M_S → -H⁻¹ * Γ` as `S → ∞`
   when `A^S → 0`.
5. Two-decision non-potential counterexample: `∂_v G_1 ≠ ∂_u G_2` for `u ≠ 0`.
-/

namespace Paper1Theory.OuterMap

open Matrix BigOperators Filter Topology

section Recurrence

variable {n R : Type*} [Fintype n] [DecidableEq n] [CommRing R]

/-- The `S`-step outer Jacobian `M_S = A^S - η • (∑ j < S, A^j) * Γ`. -/
def outerMap (A Γ : Matrix n n R) (η : R) (S : ℕ) : Matrix n n R :=
  A ^ S - η • ((∑ j ∈ Finset.range S, A ^ j) * Γ)

/-- Base case `M_0 = I`. -/
@[simp]
theorem outerMap_zero (A Γ : Matrix n n R) (η : R) :
    outerMap A Γ η 0 = 1 := by
  simp [outerMap]

/-- One-step outer map `M_1 = I - η • (H + Γ)` when `A = I - η • H`. -/
theorem outerMap_one (H Γ : Matrix n n R) (η : R) :
    outerMap (1 - η • H) Γ η 1 = 1 - η • (H + Γ) := by
  simp [outerMap, smul_add, sub_sub]

/-- Matrix recurrence satisfied by `outerMap`: `M_{S+1} = A * M_S - η • Γ`. -/
theorem outerMap_succ (A Γ : Matrix n n R) (η : R) (S : ℕ) :
    outerMap A Γ η (S + 1) = A * outerMap A Γ η S - η • Γ := by
  unfold outerMap
  rw [Finset.sum_range_succ', pow_zero, add_mul, one_mul]
  have hsum : (∑ j ∈ Finset.range S, A ^ (j + 1)) * Γ =
      A * ((∑ j ∈ Finset.range S, A ^ j) * Γ) := by
    rw [← Matrix.mul_assoc, Finset.mul_sum]
    congr 1
    ext i j
    simp [pow_succ']
  rw [hsum, pow_succ', Matrix.mul_sub, Matrix.mul_smul, smul_add]
  abel

/-- Solution of the linearized inner recurrence `e_{s+1} = A e_s - η Γ e_0`. -/
theorem recurrence_solution (A Γ : Matrix n n R) (η : R) (e : ℕ → n → R)
    (hrec : ∀ s, e (s + 1) = A *ᵥ e s - η • (Γ *ᵥ e 0)) (S : ℕ) :
    e S = outerMap A Γ η S *ᵥ e 0 := by
  induction S with
  | zero =>
    simp [outerMap]
  | succ s ih =>
    rw [hrec s, ih, outerMap_succ, Matrix.sub_mulVec, Matrix.mulVec_mulVec,
      Matrix.smul_mulVec]

/-- Telescoping geometric sum identity: `(I - A) * (∑_{j=0}^{S-1} A^j) = I - A^S`. -/
theorem geom_sum_matrix (A : Matrix n n R) (S : ℕ) :
    (1 - A) * (∑ j ∈ Finset.range S, A ^ j) = 1 - A ^ S := by
  induction S with
  | zero => simp
  | succ s ih =>
    rw [Finset.sum_range_succ, Matrix.mul_add, ih, pow_succ',
      Matrix.sub_mul, Matrix.one_mul]
    abel

end Recurrence

section InverseForm

variable {n R : Type*} [Fintype n] [DecidableEq n] [Field R]

/-- Inverse closed form `M_S = A^S - H⁻¹ * (I - A^S) * Γ` for `A = I - η • H`
with invertible `H` and `η ≠ 0`, without requiring `H` and `Γ` to commute. -/
theorem outerMap_inv_form (H Γ : Matrix n n R) (η : R) (hη : η ≠ 0)
    (hH : IsUnit H.det) (S : ℕ) :
    let A := 1 - η • H
    outerMap A Γ η S = A ^ S - H⁻¹ * (1 - A ^ S) * Γ := by
  intro A
  have h1A : 1 - A = η • H := by simp [A]
  have htel : η • (H * (∑ j ∈ Finset.range S, A ^ j)) = 1 - A ^ S := by
    have h := geom_sum_matrix A S
    rw [h1A, Matrix.smul_mul] at h
    exact h
  have hsum : η • (∑ j ∈ Finset.range S, A ^ j) = H⁻¹ * (1 - A ^ S) := by
    have hinv : H⁻¹ * H = 1 := Matrix.nonsing_inv_mul H hH
    calc η • (∑ j ∈ Finset.range S, A ^ j)
        = η • ((H⁻¹ * H) * (∑ j ∈ Finset.range S, A ^ j)) := by rw [hinv, Matrix.one_mul]
      _ = H⁻¹ * (η • (H * (∑ j ∈ Finset.range S, A ^ j))) := by
            rw [Matrix.mul_assoc, Matrix.mul_smul]
      _ = H⁻¹ * (1 - A ^ S) := by rw [htel]
  unfold outerMap
  rw [← Matrix.smul_mul, hsum]

end InverseForm

section LimitForm

/-- Infinite-reuse Jacobian limit: if `A^S → 0` as `S → ∞` (entrywise), then
`M_S = A^S - H⁻¹ * (I - A^S) * Γ → - H⁻¹ * Γ` (entrywise). -/
theorem outerMap_tendsto_limit {n : Type*} [Fintype n] [DecidableEq n]
    (H Γ : Matrix n n ℝ) (η : ℝ) (hη : η ≠ 0) (hH : IsUnit H.det)
    (hlim : ∀ i j, Tendsto (fun S => (((1 - η • H) ^ S : Matrix n n ℝ) i j)) atTop (nhds 0)) :
    ∀ i j, Tendsto (fun S => outerMap (1 - η • H) Γ η S i j) atTop (nhds ((-(H⁻¹ * Γ)) i j)) := by
  intro i j
  have heq : (fun S => outerMap (1 - η • H) Γ η S i j) =
      fun S => ((1 - η • H) ^ S : Matrix n n ℝ) i j -
        ((H⁻¹ * (1 - (1 - η • H) ^ S) * Γ : Matrix n n ℝ) i j) := by
    funext S
    rw [outerMap_inv_form H Γ η hη hH S]
    rfl
  rw [heq]
  have hmid : Tendsto (fun S => ((H⁻¹ * (1 - (1 - η • H) ^ S) * Γ : Matrix n n ℝ) i j))
      atTop (nhds ((H⁻¹ * Γ) i j)) := by
    have hrew : (fun S => ((H⁻¹ * (1 - (1 - η • H) ^ S) * Γ : Matrix n n ℝ) i j)) =
        fun S => ∑ l, ∑ k, H⁻¹ i k *
          (((1 : Matrix n n ℝ) k l - ((1 - η • H) ^ S : Matrix n n ℝ) k l) * Γ l j) := by
      funext S
      simp only [Matrix.mul_apply, Matrix.sub_apply, Finset.sum_mul, mul_assoc]
    rw [hrew]
    have hgoal : (H⁻¹ * Γ) i j =
        ∑ l, ∑ k, H⁻¹ i k * (((1 : Matrix n n ℝ) k l - 0) * Γ l j) := by
      simp [Matrix.mul_apply, Matrix.one_apply, mul_assoc]
    rw [hgoal]
    have hsum_tendsto : ∀ (s : Finset n) (g : n → ℕ → ℝ) (c : n → ℝ),
        (∀ a ∈ s, Tendsto (g a) atTop (nhds (c a))) →
        Tendsto (fun S => ∑ a ∈ s, g a S) atTop (nhds (∑ a ∈ s, c a)) := by
      intro s g c hg
      induction s using Finset.cons_induction with
      | empty => simpa using tendsto_const_nhds
      | cons a s ha ih =>
        simp_rw [Finset.sum_cons]
        exact (hg a (Finset.mem_cons_self a s)).add (ih fun b hb => hg b (Finset.mem_cons_of_mem hb))
    refine hsum_tendsto Finset.univ _ _ fun l _ => hsum_tendsto Finset.univ _ _ fun k _ => ?_
    exact ((tendsto_const_nhds.sub (hlim k l)).mul_const (Γ l j)).const_mul (H⁻¹ i k)
  simpa using (hlim i j).sub hmid

/-- Scalar version: for `|1 - η * h| < 1` and `h ≠ 0`, `M_S → -γ / h`. -/
theorem outerMap_scalar_tendsto (h γ η : ℝ) (hh : h ≠ 0) (hη : η ≠ 0)
    (hrho : |1 - η * h| < 1) :
    Tendsto (fun S => (1 - η * h) ^ S - (1 - (1 - η * h) ^ S) * (γ / h))
      atTop (nhds (-γ / h)) := by
  have hpow : Tendsto (fun S : ℕ => (1 - η * h) ^ S) atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_abs_lt_one hrho
  have h1 : Tendsto (fun S : ℕ => (1 - (1 - η * h) ^ S) * (γ / h)) atTop
      (nhds ((1 - 0) * (γ / h))) :=
    (tendsto_const_nhds.sub hpow).mul_const (γ / h)
  have h2 := hpow.sub h1
  convert h2 using 1
  ring

end LimitForm

section NonPotentialCounterexample

/-- Two-decision routing vector field from `feedback.tex`:
`G₁(u, v) = (1/2) σ(v) (σ(u) - 1/2)`, `G₂(u, v) = (1/2) (σ(v) - 1/2)`. -/
noncomputable def G₁ (u v : ℝ) : ℝ := (1 / 2) * Real.sigmoid v * (Real.sigmoid u - 1 / 2)
noncomputable def G₂ (_u v : ℝ) : ℝ := (1 / 2) * (Real.sigmoid v - 1 / 2)

/-- `∂_v G₁(u, v) = (1/2) σ(v)(1 - σ(v)) (σ(u) - 1/2)`. -/
theorem hasDerivAt_G₁_v (u v : ℝ) :
    HasDerivAt (fun v => G₁ u v)
      ((1 / 2) * (Real.sigmoid v * (1 - Real.sigmoid v)) * (Real.sigmoid u - 1 / 2)) v := by
  unfold G₁
  have hs := Real.hasDerivAt_sigmoid v
  simpa [mul_assoc] using (hs.const_mul (1 / 2 : ℝ)).mul_const (Real.sigmoid u - 1 / 2)

/-- `∂_u G₂(u, v) = 0`. -/
theorem hasDerivAt_G₂_u (u v : ℝ) :
    HasDerivAt (fun u => G₂ u v) 0 u := by
  unfold G₂
  exact hasDerivAt_const u _

/-- Asymmetry of the Jacobian: for every `u ≠ 0` and every `v`, `∂_v G₁(u, v) ≠ ∂_u G₂(u, v)`.
Hence `G` does not admit any `C²` scalar potential on any open set containing `(u, v)`. -/
theorem jacobian_asymmetric {u : ℝ} (hu : u ≠ 0) (v : ℝ) :
    deriv (fun v => G₁ u v) v ≠ deriv (fun u => G₂ u v) u := by
  rw [(hasDerivAt_G₁_v u v).deriv, (hasDerivAt_G₂_u u v).deriv]
  have hsv : 0 < Real.sigmoid v := Real.sigmoid_pos v
  have hsv1 : 0 < 1 - Real.sigmoid v := sub_pos.mpr (Real.sigmoid_lt_one v)
  have hsu : Real.sigmoid u ≠ 1 / 2 := by
    intro h
    have h0 : Real.sigmoid 0 = 1 / 2 := by rw [Real.sigmoid_zero]; norm_num
    rw [← h0] at h
    exact hu (by
      have hpos : 0 < Real.exp (-u) := Real.exp_pos (-u)
      have heq : Real.exp (-u) = 1 := by
        rw [Real.sigmoid_def, h0] at h
        have hden : 1 + Real.exp (-u) ≠ 0 := by linarith
        field_simp [hden] at h
        linarith
      have := congr_arg Real.log heq
      rw [Real.log_exp, Real.log_one] at this
      linarith)
  have hne : Real.sigmoid u - 1 / 2 ≠ 0 := sub_ne_zero.mpr hsu
  exact mul_ne_zero (mul_ne_zero (by norm_num) (mul_ne_zero hsv.ne' hsv1.ne')) hne

end NonPotentialCounterexample

end Paper1Theory.OuterMap
