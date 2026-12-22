module

public import Mathlib.LinearAlgebra.Matrix.SchurComplement
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Tactic

/-! Signed feedback, constrained length weighting and terminal guarantees.
The bridge is finite quadrature. The resolvent argument uses whitened coordinates.
The probability space in the terminal guarantee is an arbitrary finite law. -/

public section
noncomputable section
namespace Paper1Theory.UnifiedBridge
open Finset Matrix

section Matrices
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def feedback (w : ℝ) (c b : ι → ℝ) :=
  replicateCol Unit ((-(w * (1-w))) • c) * replicateRow Unit b

def gain (H : Matrix ι ι ℝ) (w : ℝ) (c b : ι → ℝ) :=
  w * (1-w) * (b ⬝ᵥ (H⁻¹ *ᵥ c))

theorem rank_one (H : Matrix ι ι ℝ) (hH : IsUnit H.det) (w : ℝ) (c b : ι → ℝ) :
    (H + feedback w c b).det / H.det = 1 - gain H w c b := by
  have col (u : ι → ℝ) : H⁻¹ * replicateCol Unit u = replicateCol Unit (H⁻¹ *ᵥ u) := by
    ext i j
    rfl
  unfold feedback gain
  rw [det_add_mul _ _ hH, Matrix.mul_assoc, col, Matrix.mulVec_smul,
    det_unique (n := Unit), Matrix.add_apply, Matrix.one_apply_eq, replicateRow_mul_replicateCol_apply,
    dotProduct_smul, smul_eq_mul]
  field_simp [hH.ne_zero]
  ring

/-- Use the actual finite polynomial, without commuting Γ through the Hessian. -/
def block (P Γ : Matrix ι ι ℝ) (η : ℝ) (S : ℕ) :=
  P ^ S - η • ((∑ j ∈ range S, P ^ j) * Γ)

theorem block_factor (H Γ : Matrix ι ι ℝ) (hH : IsUnit H.det) (η : ℝ) (S : ℕ) :
    let P := 1 - η • H
    1 - block P Γ η S = (1 - P ^ S) * H⁻¹ * (H + Γ) := by
  intro P
  have h : (1 - P ^ S) * H⁻¹ = η • (∑ j ∈ range S, P ^ j) := by
    rw [← geom_sum_mul_neg P S, show 1 - P = η • H by simp [P],
      Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_assoc, mul_nonsing_inv H hH, Matrix.mul_one]
  rw [Matrix.mul_add, Matrix.mul_assoc, nonsing_inv_mul H hH, Matrix.mul_one, h, Matrix.smul_mul]
  unfold block
  abel

theorem reuse_ratio (H : Matrix ι ι ℝ) (hH : IsUnit H.det) (w : ℝ) (c b : ι → ℝ)
    (η : ℝ) (S : ℕ) (hd : (1 - (1 - η • H) ^ S).det ≠ 0) :
    let P := 1 - η • H
    (1 - block P (feedback w c b) η S).det / (1 - P ^ S).det = 1 - gain H w c b := by
  dsimp only
  rw [block_factor H _ hH, det_mul, det_mul, Matrix.det_nonsing_inv, Ring.inverse_eq_inv,
    ← rank_one H hH w c b]
  field_simp [hd, hH.ne_zero]

theorem unit_crossing (H : Matrix ι ι ℝ) (hH : IsUnit H.det) (w : ℝ) (c b : ι → ℝ)
    (η : ℝ) (S : ℕ) (hd : (1 - (1 - η • H) ^ S).det ≠ 0) :
    (1 - block (1 - η • H) (feedback w c b) η S).det = 0 ↔ gain H w c b = 1 := by
  have h := reuse_ratio H hH w c b η S hd
  dsimp only at h
  have eq := congrArg (fun z : ℝ => z = 0) h
  simpa only [div_eq_zero_iff, or_iff_left hd, sub_eq_zero, eq_comm (a := (1 : ℝ))] using (Iff.of_eq eq)

theorem drift_factor (H E : Matrix ι ι ℝ) (hH : IsUnit H.det) (he : IsUnit (H + E).det)
    (w : ℝ) (c b : ι → ℝ) :
    (H + E + feedback w c b).det / H.det =
      (1 + H⁻¹ * E).det * (1 - gain (H + E) w c b) := by
  have heq : 1 + H⁻¹ * E = H⁻¹ * (H + E) := by
    rw [Matrix.mul_add, nonsing_inv_mul H hH]
  rw [heq, det_mul, det_nonsing_inv, Ring.inverse_eq_inv, ← rank_one _ he w c b]
  field_simp [hH.ne_zero, he.ne_zero]

end Matrices

/-- x = H^(-1/2)c, y = H^(-1/2)b, z solves (I+Q)z=x.
No symmetry of the within-branch perturbation Q is used. -/
theorem drift_bound {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (x y z : V) (Q : V →L[ℝ] V) (solve : z + Q z = x)
    {ε w : ℝ} (hq : ‖Q‖ ≤ ε) (he : ε < 1) (hw : w ∈ Set.Icc (0 : ℝ) 1) :
    |w*(1-w)*inner ℝ y z - w*(1-w)*inner ℝ y x| ≤
      w*(1-w)*Real.sqrt (‖x‖^2 * ‖y‖^2) * (ε/(1-ε)) := by
  have hw' := mul_nonneg hw.1 (sub_nonneg.mpr hw.2)
  have hε := le_trans (norm_nonneg Q) hq
  have sub : z - x = - Q z := by rw [← solve]; abel
  have bound : ‖z - x‖ ≤ ε * ‖z‖ := by
    rw [sub, norm_neg]
    exact (Q.le_opNorm z).trans (mul_le_mul_of_nonneg_right hq (norm_nonneg z))
  have dist : ‖z - x‖ ≤ ‖x‖ * (ε/(1-ε)) := by
    rw [← mul_div_assoc, le_div_iff₀ (by linarith : 0 < 1-ε)]
    nlinarith [mul_le_mul_of_nonneg_left (norm_le_norm_sub_add z x) hε]
  rw [← mul_sub, ← inner_sub_right, abs_mul, abs_of_nonneg hw',
      Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)]
  calc
    _ ≤ w*(1-w)*(‖y‖*(‖x‖*(ε/(1-ε)))) :=
      mul_le_mul_of_nonneg_left ((abs_real_inner_le_norm y (z-x)).trans
        (mul_le_mul_of_nonneg_left dist (norm_nonneg y))) hw'
    _ = _ := by ring

/-- Index the mesh and the whitened coordinate jointly. Weights already
include the square root of the cell width in x and y. -/
theorem switch_bridge {ι : Type*} [Fintype ι] (x y u : ι → ℝ)
    {v w L : ℝ} (hv : v < w) (endpoints : L = ∑ i, x i * y i) :
    let f := ∑ i, (u i - v) * (x i)^2
    let g := ∑ i, (w - u i) * (x i)^2
    L^2 ≤ ((∑ i, (y i)^2) / (w - v)) * (f + g) := by
  dsimp only
  have h : (∑ i, (u i - v) * (x i)^2) + (∑ i, (w - u i) * (x i)^2) =
      (w - v) * ∑ i, (x i)^2 := by
    rw [← sum_add_distrib, Finset.mul_sum]
    exact sum_congr rfl fun i _ => by ring
  rw [h, endpoints, ← mul_assoc, div_mul_cancel₀ _ (sub_pos.mpr hv).ne', mul_comm]
  exact sum_mul_sq_le_sq_mul_sq univ x y


/-- Convergence of quadrature data suffices. No interchange of derivatives
and integrals is implicit here. -/
theorem bridge_limit (l b d e : ℕ → ℝ) {L B D E : ℝ}
    (h : ∀ n, l n ^ 2 ≤ b n * (d n + e n))
    (hl : Filter.Tendsto l Filter.atTop (nhds L)) (hb : Filter.Tendsto b Filter.atTop (nhds B))
    (hd : Filter.Tendsto d Filter.atTop (nhds D)) (he : Filter.Tendsto e Filter.atTop (nhds E)) :
    L ^ 2 ≤ B * (D + E) :=
  le_of_tendsto_of_tendsto (hl.pow 2) (hb.mul (hd.add he)) (Filter.Eventually.of_forall h)

section Length

def risk (C G B t w : ℝ) := C * (w-t)^2 + G*w^2 + B*(1-w)^2
def free (C G B t : ℝ) := (C*t+B)/(C+G+B)
def clip (l u x : ℝ) := max l (min u x)

theorem risk_gap {C G B : ℝ} (hp : 0 < C+G+B) (t w u : ℝ) :
    risk C G B t w - risk C G B t u =
      (C+G+B)*((w-free C G B t)^2 - (u-free C G B t)^2) := by
  unfold risk free
  field_simp
  ring

theorem clip_spec {l u : ℝ} (h : l ≤ u) (x : ℝ) :
    clip l u x ∈ Set.Icc l u :=
  ⟨le_max_left _ _, max_le h (min_le_left _ _)⟩

theorem projected_optimum {C G B l u w : ℝ} (hp : 0 < C+G+B)
    (t : ℝ) (hw : w ∈ Set.Icc l u) :
    let z := clip l u (free C G B t)
    (C+G+B)*(w-z)^2 ≤ risk C G B t w - risk C G B t z := by
  intro z
  rw [risk_gap hp]
  apply mul_le_mul_of_nonneg_left _ hp.le
  have h : 0 ≤ (w-z)*(z-free C G B t) := by
    dsimp [z, clip]
    rcases le_total u (free C G B t) with hu | hu
    · rw [min_eq_left hu, max_eq_right (hw.1.trans hw.2)]
      exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr hw.2) (sub_nonpos.mpr hu)
    rw [min_eq_right hu]
    rcases le_total l (free C G B t) with hl | hl
    · rw [max_eq_right hl, sub_self, mul_zero]
    rw [max_eq_left hl]
    exact mul_nonneg (sub_nonneg.mpr hw.1) (sub_nonneg.mpr hl)
  nlinarith

def mass (m κ α : ℝ) := m / (m + κ ^ α * (1-m))
def odds (w : ℝ) := Real.log (w / (1-w))
def exponent (m κ w : ℝ) := (odds m - odds w) / Real.log κ

theorem mass_interior {m κ : ℝ} (hm : m ∈ Set.Ioo (0 : ℝ) 1) (hk : 1 < κ) (a : ℝ) :
    mass m κ a ∈ Set.Ioo (0 : ℝ) 1 := by
  have h := hm.1
  have g := mul_pos (Real.rpow_pos_of_pos (by linarith : 0 < κ) a) (sub_pos.mpr hm.2)
  exact ⟨div_pos h (by linarith), (div_lt_one (by linarith : 0 < m + κ^a*(1-m))).mpr
    (by linarith)⟩

theorem mass_order {m κ : ℝ} (hm : m ∈ Set.Ioo (0 : ℝ) 1) (hk : 1 < κ) {a b : ℝ} :
    mass m κ a ≤ mass m κ b ↔ b ≤ a := by
  have h := hm.1
  have h' := sub_pos.mpr hm.2
  have hk' : 0 < κ := by linarith
  unfold mass
  rw [div_le_div_iff₀ (by positivity) (by positivity), mul_le_mul_iff_right₀ h,
    add_le_add_iff_left, mul_le_mul_iff_left₀ h', Real.rpow_le_rpow_left_iff hk]

theorem mass_inverse {m κ w : ℝ} (hm : m ∈ Set.Ioo (0 : ℝ) 1)
    (hk : 1 < κ) (hw : w ∈ Set.Ioo (0 : ℝ) 1) (a : ℝ) :
    mass m κ a = w ↔ a = exponent m κ w := by
  have hm0 := hm.1
  have hw0 := hw.1
  have hm1 := sub_pos.mpr hm.2
  have hw1 := sub_pos.mpr hw.2
  have hk0 : 0 < κ := by linarith
  have ha := Real.rpow_pos_of_pos hk0 a
  have hr := div_pos (div_pos hm0 hm1) (div_pos hw0 hw1)
  unfold mass exponent odds
  rw [eq_div_iff (Real.log_pos hk).ne', ← Real.log_div (div_pos hm0 hm1).ne'
    (div_pos hw0 hw1).ne', ← Real.log_rpow hk0,
    Real.log_injOn_pos.eq_iff (show κ^a ∈ Set.Ioi (0 : ℝ) from ha) hr,
    div_eq_iff (by positivity : m+κ^a*(1-m) ≠ 0)]
  field_simp
  constructor <;> intro h <;> linarith

/-- Attainment, feasibility and strict optimality in exponent space. -/
theorem length_optimum {m κ A C G B : ℝ} (t : ℝ)
    (hm : m ∈ Set.Ioo (0 : ℝ) 1) (hk : 1 < κ) (ha : 0 ≤ A) (hp : 0 < C+G+B) :
    let z := clip (mass m κ A) m (free C G B t)
    let a := exponent m κ z
    a ∈ Set.Icc 0 A ∧ mass m κ a = z ∧
      ∀ b ∈ Set.Icc (0 : ℝ) A, b ≠ a → risk C G B t z < risk C G B t (mass m κ b) := by
  intro z a
  have zero : mass m κ 0 = m := by simp [mass]
  have hi : mass m κ A ≤ m := (mass_order hm hk).mpr ha |>.trans zero.le
  have hz : z ∈ Set.Icc (mass m κ A) m := clip_spec hi _
  have hz' : z ∈ Set.Ioo (0 : ℝ) 1 :=
    ⟨(mass_interior hm hk A).1.trans_le hz.1, hz.2.trans_lt hm.2⟩
  have h := mass_inverse hm hk hz'
  have ea : mass m κ a = z := (h a).mpr rfl
  refine ⟨⟨(mass_order hm hk).mp (ea.le.trans (hz.2.trans zero.ge)),
    (mass_order hm hk).mp (hz.1.trans ea.ge)⟩, ea, ?_⟩
  intro b hb ne
  have hb' : mass m κ b ∈ Set.Icc (mass m κ A) m :=
    ⟨(mass_order hm hk).mpr hb.2, ((mass_order hm hk).mpr hb.1).trans zero.le⟩
  have diff : mass m κ b ≠ z := mt (h b).mp ne
  exact sub_pos.mp ((mul_pos hp (sq_pos_of_ne_zero (sub_ne_zero.mpr diff))).trans_le
    (projected_optimum hp t hb'))

end Length

/-- Limits of mesh sums. Each n has its own list of cell-coordinate pairs.
The hypotheses identify the four limits from the smooth branch calculation. -/
theorem equilibrium_bridge {v w B D E : ℝ} (hv : v < w)
    {size : ℕ → ℕ} (x y u : (n : ℕ) → Fin (size n) → ℝ)
    (hl : Filter.Tendsto (fun n => ∑ i, x n i * y n i) Filter.atTop (nhds (odds w - odds v)))
    (hb : Filter.Tendsto (fun n => (∑ i, y n i ^ 2)/(w-v)) Filter.atTop (nhds B))
    (hd : Filter.Tendsto (fun n => ∑ i, (u n i - v)*x n i^2) Filter.atTop (nhds D))
    (he : Filter.Tendsto (fun n => ∑ i, (w - u n i)*x n i^2) Filter.atTop (nhds E)) :
    (odds w - odds v)^2 ≤ B * (D+E) :=
  bridge_limit _ _ _ _ (fun n => switch_bridge (x n) (y n) (u n) hv rfl) hl hb hd he


def effective (r : ℝ) (J : ℕ) :=
  (∑ k ∈ range J, r^k)^2 / (∑ k ∈ range J, r^(2*k))

theorem neutral_count (J : ℕ) : effective 1 J = J := by
  by_cases h : J = 0
  · simp [h, effective]
  simp [effective, sq, h]

theorem geometric_count {r : ℝ} (hr : 1 < r) {J : ℕ} (hj : J ≠ 0) :
    effective r J = (r+1)/(r-1) * ((r^J-1)/(r^J+1)) ∧
    effective r J < (r+1)/(r-1) := by
  have h := one_lt_pow₀ hr hj
  have hr2 : 1 < r^2 := by nlinarith
  have hs : (∑ k ∈ range J, r^(2*k)) = ((r^J)^2-1)/(r^2-1) := by
    simp_rw [pow_mul]
    rw [geom_sum_eq hr2.ne' J, ← pow_mul, mul_comm 2 J, pow_mul]
  have eq : effective r J = (r+1)/(r-1) * ((r^J-1)/(r^J+1)) := by
    rw [effective, hs, geom_sum_eq hr.ne' J]
    have h2 : 0 < (r^J)^2 - 1 := by nlinarith
    have h3 := sub_pos.mpr hr
    have h4 : 0 < r^J + 1 := by linarith
    field_simp
    ring
  refine ⟨eq, ?_⟩
  rw [eq]
  have hp : 0 < (r+1)/(r-1) := div_pos (by linarith) (by linarith)
  exact mul_lt_of_lt_one_right hp ((div_lt_one (by linarith : 0 < r^J+1)).mpr (by linarith))

section Terminal
variable {ι : Type*} [Fintype ι]

/-- X can include an arbitrary, even noise-dependent, terminal error ≥ -D.
Z is centered and s is the remaining margin after allowing for that error. -/
theorem cantelli (p Z X : ι → ℝ) {s v : ℝ}
    (hp : ∀ i, 0 ≤ p i) (one : ∑ i, p i = 1)
    (center : ∑ i, p i * Z i = 0) (var : ∑ i, p i * (Z i)^2 = v)
    (hs : 0 < s) (err : ∀ i, s + Z i ≤ X i) :
    1 - v/(v+s^2) ≤ ∑ i, if 0 < X i then p i else 0 := by
  have hv : 0 ≤ v := var ▸ sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)
  let b := v/s
  have hb : 0 ≤ b := div_nonneg hv hs.le
  have hsb := add_pos_of_pos_of_nonneg hs hb
  have mom : (∑ i, p i * (Z i - b)^2) = v + b^2 := by
    calc
      _ = ∑ i, (p i * (Z i)^2 - (p i * Z i)*(2*b) + p i*b^2) :=
        sum_congr rfl fun i _ => by ring
      _ = _ := by rw [sum_add_distrib, sum_sub_distrib, ← Finset.sum_mul,
        ← Finset.sum_mul, var, center, one]; ring
  have bound : (1 - ∑ i, if 0 < X i then p i else 0) * (s+b)^2 ≤ v + b^2 := by
    rw [← one, ← sum_sub_distrib, Finset.sum_mul, ← mom]
    refine sum_le_sum fun i _ => ?_
    split_ifs with h
    · rw [sub_self, zero_mul]
      exact mul_nonneg (hp i) (sq_nonneg _)
    rw [sub_zero]
    apply mul_le_mul_of_nonneg_left _ (hp i)
    have hz : s+b ≤ -(Z i-b) := by linarith [err i]
    simpa only [neg_sq] using pow_le_pow_left₀ hsb.le hz 2
  have exact_ratio : (v+b^2)/(s+b)^2 = v/(v+s^2) := by
    rw [div_eq_div_iff (by positivity) (by positivity)]
    unfold b
    field_simp
    ring
  linarith [(le_div_iff₀ (by positivity : 0 < (s+b)^2)).mpr bound]

theorem terminal_guard (p Z X : ι → ℝ) {m D v δ : ℝ}
    (hp : ∀ i, 0 ≤ p i) (one : ∑ i, p i = 1)
    (center : ∑ i, p i * Z i = 0) (var : ∑ i, p i * (Z i)^2 = v)
    (err : ∀ i, |X i - (m + Z i)| ≤ D) (hd : δ ∈ Set.Ioo (0 : ℝ) 1)
    (gap : D + Real.sqrt ((1-δ)/δ*v) < m) :
    1 - δ ≤ ∑ i, if 0 < X i then p i else 0 := by
  have hv : 0 ≤ v := var ▸ sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)
  have hδ := hd.1
  have hq := mul_nonneg (div_nonneg (sub_nonneg.mpr hd.2.le) hd.1.le) hv
  have hs : 0 < m-D := by linarith [Real.sqrt_nonneg ((1-δ)/δ*v)]
  have sq : (1-δ)/δ*v < (m-D)^2 := by
    nlinarith [Real.sq_sqrt hq, Real.sqrt_nonneg ((1-δ)/δ*v)]
  have prob : v/(v+(m-D)^2) ≤ δ := by
    rw [div_mul_eq_mul_div, div_lt_iff₀ hδ] at sq
    rw [div_le_iff₀ (by positivity)]
    linarith
  exact (sub_le_sub_left prob 1).trans (cantelli p Z X hp one center var hs
    fun i => by linarith [(abs_le.mp (err i)).1])

end Terminal

end Paper1Theory.UnifiedBridge

#print axioms Paper1Theory.UnifiedBridge.rank_one
#print axioms Paper1Theory.UnifiedBridge.block_factor
#print axioms Paper1Theory.UnifiedBridge.reuse_ratio
#print axioms Paper1Theory.UnifiedBridge.unit_crossing
#print axioms Paper1Theory.UnifiedBridge.drift_factor
#print axioms Paper1Theory.UnifiedBridge.drift_bound
#print axioms Paper1Theory.UnifiedBridge.switch_bridge
#print axioms Paper1Theory.UnifiedBridge.bridge_limit
#print axioms Paper1Theory.UnifiedBridge.risk_gap
#print axioms Paper1Theory.UnifiedBridge.clip_spec
#print axioms Paper1Theory.UnifiedBridge.projected_optimum
#print axioms Paper1Theory.UnifiedBridge.mass_interior
#print axioms Paper1Theory.UnifiedBridge.mass_order
#print axioms Paper1Theory.UnifiedBridge.mass_inverse
#print axioms Paper1Theory.UnifiedBridge.length_optimum
#print axioms Paper1Theory.UnifiedBridge.equilibrium_bridge
#print axioms Paper1Theory.UnifiedBridge.neutral_count
#print axioms Paper1Theory.UnifiedBridge.geometric_count
#print axioms Paper1Theory.UnifiedBridge.cantelli
#print axioms Paper1Theory.UnifiedBridge.terminal_guard
