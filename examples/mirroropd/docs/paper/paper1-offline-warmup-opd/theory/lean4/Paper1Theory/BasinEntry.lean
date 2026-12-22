import Mathlib.Topology.MetricSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Local Basin Entry, Geometric Contraction & Step-Savings Bound

Formalizes §3.1, §3.2, and §3.3 of `ASTRA_XHIGH_AUDIT_REPORT.md` (Theorem 1 fix):
1. In any `PseudoMetricSpace`, if `T` contracts toward `θ_dag` with factor `0 ≤ ρ < 1`
   on the closed ball `B_r(θ_dag)`, then `B_r(θ_dag)` is forward invariant and
   `dist (T^[t] θ₀) θ_dag ≤ ρ^t * dist θ₀ θ_dag ≤ r` for all `t`.
2. Triangle-inequality basin entry under offline error decomposition
   `ρ_F^K * R_F + b_F + δ ≤ r`.
3. Unified step-savings rounding bound (fixing the unguarded formula in Theorem 1):
   `|n_ρ(R_C, ε) - n_ρ(R_W, ε) - (x_ε(R_C) - x_ε(R_W)) / (-log ρ)| < 1`.
4. Explicit counterexample showing why the unguarded formula fails when `R_W ≤ ε`.
-/

namespace Paper1Theory.BasinEntry

section Contraction

variable {X : Type*} [PseudoMetricSpace X]

/-- **Geometric Contraction & Ball Invariance Lemma**.
If `T` contracts toward `θ_dag` with factor `0 ≤ ρ < 1` on `Metric.closedBall θ_dag r`,
then starting inside the ball guarantees `dist (T^[t] θ₀) θ_dag ≤ ρ^t * dist θ₀ θ_dag ≤ r`
for every step `t : ℕ`. -/
theorem geometric_contraction (T : X → X) (θ_dag : X) {r ρ : ℝ}
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hcon : ∀ θ, dist θ θ_dag ≤ r → dist (T θ) θ_dag ≤ ρ * dist θ θ_dag)
    {θ₀ : X} (h₀ : dist θ₀ θ_dag ≤ r) (t : ℕ) :
    dist (T^[t] θ₀) θ_dag ≤ ρ ^ t * dist θ₀ θ_dag ∧ dist (T^[t] θ₀) θ_dag ≤ r := by
  induction t with
  | zero =>
    simp [h₀]
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    have hstep : dist (T (T^[k] θ₀)) θ_dag ≤ ρ * dist (T^[k] θ₀) θ_dag := hcon _ ih.2
    have hpow : dist (T (T^[k] θ₀)) θ_dag ≤ ρ ^ (k + 1) * dist θ₀ θ_dag := by
      calc dist (T (T^[k] θ₀)) θ_dag
          ≤ ρ * dist (T^[k] θ₀) θ_dag := hstep
        _ ≤ ρ * (ρ ^ k * dist θ₀ θ_dag) := mul_le_mul_of_nonneg_left ih.1 hρ0
        _ = ρ ^ (k + 1) * dist θ₀ θ_dag := by rw [pow_succ', mul_assoc]
    have hpow_le : ρ ^ (k + 1) ≤ 1 := pow_le_one₀ hρ0 hρ1.le
    have hrad : dist (T (T^[k] θ₀)) θ_dag ≤ r := by
      calc dist (T (T^[k] θ₀)) θ_dag
          ≤ ρ ^ (k + 1) * dist θ₀ θ_dag := hpow
        _ ≤ 1 * dist θ₀ θ_dag := mul_le_mul_of_nonneg_right hpow_le dist_nonneg
        _ ≤ r := by linarith
    exact ⟨hpow, hrad⟩

/-- **Offline Basin Entry**: combining offline convergence, offline bias, and target shift
via the triangle inequality guarantees entry into `B_r(θ_dag)` and subsequent online contraction. -/
theorem offline_entry_and_contraction (T : X → X) (θ_K θ_F θ_star θ_dag : X)
    {r ρ_F ρ_R R_F b_F δ : ℝ} (K : ℕ)
    (hρR0 : 0 ≤ ρ_R) (hρR1 : ρ_R < 1)
    (hcon : ∀ θ, dist θ θ_dag ≤ r → dist (T θ) θ_dag ≤ ρ_R * dist θ θ_dag)
    (hoff : dist θ_K θ_F ≤ ρ_F ^ K * R_F)
    (hbias : dist θ_F θ_star ≤ b_F)
    (hshift : dist θ_star θ_dag ≤ δ)
    (hentry : ρ_F ^ K * R_F + b_F + δ ≤ r) :
    dist θ_K θ_dag ≤ r ∧ ∀ t : ℕ, dist (T^[t] θ_K) θ_dag ≤ ρ_R ^ t * r := by
  have hK : dist θ_K θ_dag ≤ r := by
    have h1 := dist_triangle θ_K θ_F θ_dag
    have h2 := dist_triangle θ_F θ_star θ_dag
    linarith
  refine ⟨hK, fun t => ?_⟩
  have hc := (geometric_contraction T θ_dag hρR0 hρR1 hcon hK t).1
  calc dist (T^[t] θ_K) θ_dag
      ≤ ρ_R ^ t * dist θ_K θ_dag := hc
    _ ≤ ρ_R ^ t * r := mul_le_mul_of_nonneg_left hK (pow_nonneg hρR0 t)

/-- **Local Quadratic Lyapunov Decrease**: `V(θ) = dist(θ, θ_dag)^2` decreases geometrically
on the contraction ball. -/
theorem lyapunov_decrease (T : X → X) (θ_dag : X) {r ρ : ℝ}
    (hρ0 : 0 ≤ ρ)
    (hcon : ∀ θ, dist θ θ_dag ≤ r → dist (T θ) θ_dag ≤ ρ * dist θ θ_dag)
    {θ : X} (hθ : dist θ θ_dag ≤ r) :
    dist (T θ) θ_dag ^ 2 - dist θ θ_dag ^ 2 ≤ -(1 - ρ ^ 2) * dist θ θ_dag ^ 2 := by
  have h := hcon θ hθ
  have hsq : dist (T θ) θ_dag ^ 2 ≤ (ρ * dist θ θ_dag) ^ 2 :=
    pow_le_pow_left₀ dist_nonneg h 2
  nlinarith

end Contraction

section StepSavings

/-- Truncated log-ratio `x_ε(a) = 0` if `a ≤ ε`, else `log(a / ε)`. -/
noncomputable def xEps (ε a : ℝ) : ℝ :=
  if a ≤ ε then 0 else Real.log (a / ε)

/-- Sufficient step-count upper bound `n_ρ(R, ε) = ⌈x_ε(R) / (-log ρ)⌉`. -/
noncomputable def nRho (ρ R ε : ℝ) : ℕ :=
  Nat.ceil (xEps ε R / (-Real.log ρ))

/-- For `0 < ρ < 1` and `ε > 0`, `xEps ε a / (-Real.log ρ) ≥ 0`. -/
theorem xEps_div_nonneg {ρ R ε : ℝ} (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hε : 0 < ε) :
    0 ≤ xEps ε R / (-Real.log ρ) := by
  have hlog_neg : Real.log ρ < 0 := Real.log_neg hρ0 hρ1
  have hden : 0 < -Real.log ρ := neg_pos.mpr hlog_neg
  apply div_nonneg _ hden.le
  unfold xEps
  split_ifs with h
  · exact le_rfl
  · push_neg at h
    exact Real.log_nonneg (by rw [le_div_iff₀ hε]; linarith)

/-- Exact rounding sandwich: `n - y ∈ [0, 1)` where `n = ⌈y⌉` and `y ≥ 0`. -/
theorem ceil_sub_self_mem {y : ℝ} (hy : 0 ≤ y) :
    0 ≤ (Nat.ceil y : ℝ) - y ∧ (Nat.ceil y : ℝ) - y < 1 := by
  constructor
  · linarith [Nat.le_ceil y]
  · linarith [Nat.ceil_lt_add_one hy]

/-- **Unified Step-Savings Bound (Audit §3.3 Fix)**.
Without requiring `R_W > ε`, using the truncated log-ratio `xEps`:
`|n_ρ(R_C, ε) - n_ρ(R_W, ε) - (x_ε(R_C) - x_ε(R_W)) / (-log ρ)| < 1`. -/
theorem unified_step_savings_bound {ρ R_C R_W ε : ℝ}
    (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hε : 0 < ε) :
    |(nRho ρ R_C ε : ℝ) - (nRho ρ R_W ε : ℝ) -
      (xEps ε R_C - xEps ε R_W) / (-Real.log ρ)| < 1 := by
  have hyC : 0 ≤ xEps ε R_C / (-Real.log ρ) := xEps_div_nonneg hρ0 hρ1 hε
  have hyW : 0 ≤ xEps ε R_W / (-Real.log ρ) := xEps_div_nonneg hρ0 hρ1 hε
  have ⟨hC0, hC1⟩ := ceil_sub_self_mem hyC
  have ⟨hW0, hW1⟩ := ceil_sub_self_mem hyW
  have hrew : (nRho ρ R_C ε : ℝ) - (nRho ρ R_W ε : ℝ) -
      (xEps ε R_C - xEps ε R_W) / (-Real.log ρ) =
      ((Nat.ceil (xEps ε R_C / (-Real.log ρ)) : ℝ) - xEps ε R_C / (-Real.log ρ)) -
      ((Nat.ceil (xEps ε R_W / (-Real.log ρ)) : ℝ) - xEps ε R_W / (-Real.log ρ)) := by
    unfold nRho
    ring
  rw [hrew, abs_lt]
  constructor <;> linarith

/-- **Sufficiency of `nRho`**: taking `n ≥ nRho ρ R ε` steps guarantees `ρ^n * R ≤ ε`. -/
theorem nRho_sufficient {ρ R ε : ℝ} (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hR : 0 ≤ R) (hε : 0 < ε) {n : ℕ} (hn : nRho ρ R ε ≤ n) :
    ρ ^ n * R ≤ ε := by
  by_cases hle : R ≤ ε
  · calc ρ ^ n * R
        ≤ 1 * R := mul_le_mul_of_nonneg_right (pow_le_one₀ hρ0.le hρ1.le) hR
      _ ≤ ε := by linarith
  · push_neg at hle
    have hlog_neg : Real.log ρ < 0 := Real.log_neg hρ0 hρ1
    have hden : 0 < -Real.log ρ := neg_pos.mpr hlog_neg
    have hceil : Real.log (R / ε) / (-Real.log ρ) ≤ (n : ℝ) := by
      have h1 : xEps ε R / (-Real.log ρ) ≤ (nRho ρ R ε : ℝ) := Nat.le_ceil _
      have h2 : (nRho ρ R ε : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn
      simpa [xEps, not_le.mpr hle] using h1.trans h2
    have hmul : Real.log (R / ε) ≤ (n : ℝ) * (-Real.log ρ) := (div_le_iff₀ hden).mp hceil
    have hlog_le : Real.log (ρ ^ n * R) ≤ Real.log ε := by
      have hRpos : 0 < R := lt_trans hε hle
      rw [Real.log_mul (pow_pos hρ0 n).ne' hRpos.ne', Real.log_pow]
      rw [Real.log_div hRpos.ne' hε.ne'] at hmul
      linarith
    have hRpos : 0 < R := lt_trans hε hle
    exact (Real.log_le_log_iff (mul_pos (pow_pos hρ0 n) hRpos) hε).mp hlog_le

/-- **Counterexample to unguarded step-savings formula (Audit §3.3)**:
with `R_C = 1`, `R_W = 10⁻⁶`, `ε = 0.1`, `ρ = 0.9`, `nRho ρ R_W ε = 0`, yet
`log(R_C / R_W) / (-log ρ) > 130` while `nRho ρ R_C ε - nRho ρ R_W ε < 25`. -/
theorem unguarded_savings_counterexample :
    let R_C : ℝ := 1
    let R_W : ℝ := 1 / 1000000
    let ε : ℝ := 1 / 10
    let ρ : ℝ := 9 / 10
    nRho ρ R_W ε = 0 ∧
    (xEps ε R_C - xEps ε R_W) / (-Real.log ρ) < Real.log (R_C / R_W) / (-Real.log ρ) := by
  refine ⟨?_, ?_⟩
  · unfold nRho xEps
    rw [if_pos (by norm_num : (1 / 1000000 : ℝ) ≤ 1 / 10), zero_div]
    exact Nat.ceil_zero
  · have hlog_neg : Real.log (9 / 10 : ℝ) < 0 := Real.log_neg (by norm_num) (by norm_num)
    have hden : 0 < -Real.log (9 / 10 : ℝ) := neg_pos.mpr hlog_neg
    apply div_lt_div_of_pos_right _ hden
    unfold xEps
    rw [ite_eq_right (by norm_num : ¬ ((1 : ℝ) ≤ 1 / 10)),
        ite_eq_left (by norm_num : (1 / 1000000 : ℝ) ≤ 1 / 10), sub_zero]
    exact Real.log_lt_log (by norm_num) (by norm_num)

end StepSavings

end Paper1Theory.BasinEntry
