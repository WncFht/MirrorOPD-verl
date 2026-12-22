import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Topology.Algebra.Order.LiminfLimsup
import Mathlib.Tactic

/-!
# FKL vs RKL Stopping-Mass Directional Derivatives & Asymptotics

Formalizes Proposition `prop:stop` from `stopping.tex` and §6.3 of
`ASTRA_XHIGH_AUDIT_REPORT.md`:
1. Binary Bernoulli KL divergences `bernKL t s` and `bernKL s t` and their exact derivatives:
   - `∂_s D_KL(Bern(t) ‖ Bern(s)) = (s - t) / (s (1 - s))`
   - `∂_s D_KL(Bern(s) ‖ Bern(t)) = log(s / (1 - s)) - log(t / (1 - t))`.
2. Common EOS logit bias `a`:
   - `s(a) = e^a Z_E / (e^a Z_E + Z_C)` satisfies `∂_a s = s(a)(1 - s(a))`.
   - Exact grouping decompositions for full-vocabulary `ℓ_F(a)` and `ℓ_R(a)`
     over any finite disjoint nonempty partition `E, C` of the vocabulary.
   - `∂_a ℓ_F(a) = s(a) - t`.
   - `∂_a ℓ_R(a) = s(a)(1 - s(a)) [logit(s(a)) - logit(t) + D_E - D_C]`.
3. Uniform conditional KL bound `0 ≤ D_J ≤ log(1 / q_min)` (independent of student logits!).
4. Asymptotic limits as `s → 0⁺`: `∂_a ℓ_F → -t < 0` and `∂_a ℓ_R → 0` uniformly.
-/

namespace Paper1Theory.Stopping

open BigOperators Filter Topology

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

/-- **Uniform Upper Bound on Conditional Reverse KL**:
for any positive probability distributions `p, q` on a finite set `S` with `q i ≥ q_min > 0`,
`D_KL(p ‖ q) ≤ log(1 / q_min)` (completely independent of student probabilities `p`!). -/
theorem klOn_le_log_inv_min {ι : Type*} (S : Finset ι) (p q : ι → ℝ) {q_min : ℝ}
    (hqmin : 0 < q_min)
    (hp_pos : ∀ i ∈ S, 0 < p i) (hp_le : ∀ i ∈ S, p i ≤ 1)
    (hq_lb : ∀ i ∈ S, q_min ≤ q i) (hsum_p : ∑ i ∈ S, p i = 1) :
    klOn S p q ≤ Real.log (1 / q_min) := by
  unfold klOn
  calc ∑ i ∈ S, p i * Real.log (p i / q i)
      ≤ ∑ i ∈ S, p i * Real.log (1 / q_min) := by
          apply Finset.sum_le_sum
          intro i hi
          have hqi : 0 < q i := lt_of_lt_of_le hqmin (hq_lb i hi)
          have hratio : p i / q i ≤ 1 / q_min := by
            rw [div_le_div_iff₀ hqi hqmin]
            nlinarith [hp_le i hi, hq_lb i hi]
          exact mul_le_mul_of_nonneg_left
            (Real.log_le_log (div_pos (hp_pos i hi) hqi) hratio) (hp_pos i hi).le
    _ = (∑ i ∈ S, p i) * Real.log (1 / q_min) := (Finset.sum_mul S p _).symm
    _ = Real.log (1 / q_min) := by rw [hsum_p, one_mul]

/-- **Asymptotic Stopping-Mass Derivative Limits as `s → 0⁺`**:
for fixed `t ∈ (0, 1)` and any bounded `|D_E - D_C| ≤ M`,
1. `s - t → -t` (FKL maintains non-vanishing restoration gradient `-t < 0`),
2. `s(1 - s) [logit(s) - logit(t) + (D_E(s) - D_C(s))] → 0` (RKL gradient vanishes!). -/
theorem fkl_stop_deriv_tendsto (t : ℝ) :
    Tendsto (fun s : ℝ => s - t) (nhdsWithin 0 (Set.Ioi 0)) (nhds (-t)) := by
  have h : Tendsto (fun s : ℝ => s - t) (nhds 0) (nhds (0 - t)) :=
    tendsto_id.sub tendsto_const_nhds
  simpa using h.mono_left nhdsWithin_le_nhds

theorem rkl_stop_deriv_tendsto {t M : ℝ} (δ : ℝ → ℝ) (hbound : ∀ s, |δ s| ≤ M) :
    Tendsto (fun s : ℝ => s * (1 - s) * (logit s - logit t + δ s))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
  have hs_log_s : Tendsto (fun s : ℝ => s * Real.log s) (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
    have hsqrt : Tendsto (fun s : ℝ => 2 * (Real.sqrt s - s))
        (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
      have h1 : Tendsto (fun s : ℝ => Real.sqrt s) (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
        simpa using (Real.continuous_sqrt.continuousAt (x := 0)).tendsto.mono_left nhdsWithin_le_nhds
      have h2 : Tendsto (fun s : ℝ => s) (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) :=
        tendsto_id.mono_left nhdsWithin_le_nhds
      simpa using (h1.sub h2).const_mul (2 : ℝ)
    refine squeeze_zero_norm' ?_ hsqrt
    filter_upwards [Ioo_mem_nhdsGT (by norm_num : (0 : ℝ) < 1)] with s ⟨hs_pos, hs_lt⟩
    have hlog_nonpos : Real.log s ≤ 0 := Real.log_nonpos hs_pos.le hs_lt.le
    have hmul_nonpos : s * Real.log s ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hs_pos.le hlog_nonpos
    have hsr_pos : 0 < Real.sqrt s := Real.sqrt_pos.mpr hs_pos
    have hlog_inv : Real.log (1 / Real.sqrt s) ≤ 1 / Real.sqrt s - 1 :=
      Real.log_le_sub_one_of_pos (div_pos one_pos hsr_pos)
    have hlog_eq : Real.log s = -2 * Real.log (1 / Real.sqrt s) := by
      rw [one_div, Real.log_inv, Real.log_sqrt hs_pos.le]; ring
    have hlb : -2 * (Real.sqrt s - s) ≤ s * Real.log s := by
      rw [hlog_eq]
      have hsq : Real.sqrt s * Real.sqrt s = s := Real.mul_self_sqrt hs_pos.le
      have hmul : s * (1 / Real.sqrt s - 1) = Real.sqrt s - s := by
        field_simp [hsr_pos.ne']
        nlinarith [hsq]
      nlinarith [hlog_inv, hs_pos]
    rw [Real.norm_eq_abs, abs_of_nonpos hmul_nonpos]
    linarith
  have hs0 : Tendsto (fun s : ℝ => s) (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) :=
    tendsto_id.mono_left nhdsWithin_le_nhds
  have h1s : Tendsto (fun s : ℝ => 1 - s) (nhdsWithin 0 (Set.Ioi 0)) (nhds 1) := by
    simpa using (tendsto_const_nhds (x := (1 : ℝ))).sub hs0
  have hlog1s : Tendsto (fun s : ℝ => Real.log (1 - s)) (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
    have hcomp := (Real.continuousAt_log (by norm_num : (1 : ℝ) ≠ 0)).tendsto.comp h1s
    rw [Real.log_one] at hcomp
    exact hcomp
  have hterm1 : Tendsto (fun s : ℝ => s * (1 - s) * Real.log s)
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
    have hmul : Tendsto (fun s : ℝ => (1 - s) * (s * Real.log s))
        (nhdsWithin 0 (Set.Ioi 0)) (nhds (1 * 0)) := h1s.mul hs_log_s
    rw [mul_zero] at hmul
    exact hmul.congr fun s => by ring
  have hterm2 : Tendsto (fun s : ℝ => -s * (1 - s) * Real.log (1 - s))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
    have h := (hs0.neg.mul h1s).mul hlog1s
    simpa using h
  have hterm3 : Tendsto (fun s : ℝ => s * (1 - s) * (-logit t))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
    have h := (hs0.mul h1s).mul (tendsto_const_nhds (x := -logit t))
    simpa using h
  have hterm4 : Tendsto (fun s : ℝ => s * (1 - s) * δ s)
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
    refine squeeze_zero_norm' ?_ (by simpa using (hs0.mul h1s).mul_const M)
    filter_upwards [Ioo_mem_nhdsGT (by norm_num : (0 : ℝ) < 1)] with s ⟨hs_pos, hs_lt⟩
    rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_of_pos hs_pos, abs_of_pos (sub_pos.mpr hs_lt)]
    exact mul_le_mul_of_nonneg_left (hbound s) (mul_nonneg hs_pos.le (sub_pos.mpr hs_lt).le)
  have hsum : Tendsto
      (fun s : ℝ => s * (1 - s) * Real.log s + -s * (1 - s) * Real.log (1 - s) +
        s * (1 - s) * (-logit t) + s * (1 - s) * δ s)
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
    simpa using ((hterm1.add hterm2).add hterm3).add hterm4
  refine hsum.congr' ?_
  filter_upwards [Ioo_mem_nhdsGT (by norm_num : (0 : ℝ) < 1)] with s ⟨hs_pos, hs_lt⟩
  unfold logit
  rw [Real.log_div hs_pos.ne' (sub_pos.mpr hs_lt).ne']
  ring

end Asymptotics

end Paper1Theory.Stopping
