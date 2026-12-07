# Robust Proximal Bhattacharyya Distillation: First-Principles Fisher–Rao Geometry without Natural Gradients for High-Reuse On-Policy Distillation

> **Manuscript Format & Bilingual Sync (ICML Style)**: Complete ICML-formatted English manuscript paired 1-to-1 with its Chinese counterpart [2026-12-06-RProx-Renyi 论文初稿.md](2026-12-06-RProx-Renyi论文初稿.md) and backed by the standalone living derivation and literature compendium [2026-12-07-RProx-Bhatt 理论推导与文献脉络综述.md](2026-12-07-RProx-Bhatt理论推导与文献脉络综述.md). Motivating 8×H800 measurements in Section 3 and FP64 proof/kernel verifications in Appendix B are audited from completed runs and exact numerical checks; full-scale multi-pair tables in Section 6 remain explicitly marked `[PENDING 8×H800]` with zero fabricated numbers.

---

## Abstract

Full-vocabulary on-policy distillation (OPD) eliminates both the exposure bias of offline supervised fine-tuning and the token-action sampling variance of policy-gradient distillation, yet its wall-clock cost is dominated by autoregressive rollout generation. Reusing each rollout batch across many inner gradient updates ($K \gg 1$) directly amortizes rollout cost, but standard proximal objectives exhibit a sharp failure trade-off under high reuse: reverse-KL (RKL) anchors suppress missed teacher modes and plateau early, whereas forward-KL (FKL) updates inflict substantial collateral distributional degradation on already-aligned tokens. We show from first principles that this barrier arises from coupling asymmetric per-token divergences with linear batch averaging and uniform anchor stiffness over shared neural parameters. Rather than introducing parameter-space natural gradient descent (NGD/K-FAC)—which is prohibitive at LLM scale—we derive **Robust Proximal Bhattacharyya Distillation (`RProx-Bhatt`)** directly from four axiomatic requirements on the output probability simplex $\Delta_V$:
$$\mathcal{L}_{\mathrm{RProx\text{-}Bhatt}}(\theta;\theta_m)=\frac{1}{N}\sum_{s=1}^{N}\left(\sqrt{\,2B(p_{\theta,s},q_s)+2\lambda B(p_{\theta,s},p_{\theta_m,s})+\varepsilon^2\,}-\varepsilon\right),\qquad B(p,t)=-4\log\sum_{v=1}^{V}\sqrt{p_v t_v}.$$
We prove why the logarithm in $B=-4\log C$ is essential for first-order optimizers (AdamW): unlike squared Hellinger or exact Fisher–Rao distance—whose Euclidean logit gradients vanish as $O(C)$ at low overlap unless preconditioned by NGD—$B$ analytically cancels $C$ inside the scalar loss while inducing an exact output-Fisher pullback trust region $\lambda w_s J_s^\top S(a_{m,s}) J_s$ through ordinary backpropagation. Wrapping the matched proximal sum jointly inside a Charbonnier/pseudo-Huber square root preserves every position's unique spherical-geodesic Bhattacharyya centroid (exact Fisher–Rao midpoint at $\lambda=1$), caps heavy-tailed outlier gradients, and automatically amplifies restoring anchor curvature on already-aligned positions. We establish exact uniqueness, dual-norm low-overlap geometry, emergent selective anchor stiffness, unconditional fixed-state outer descent, vocabulary-cardinality consistency, and an exact two-pass, five-`logsumexp` vocabulary-streaming kernel, paired with a full-scale multi-pair 8×H800 evaluation protocol across three model families and four task domains.

---

## 1. Introduction

On-policy distillation (OPD) is widely used in post-training compact reasoning and coding large language models, combining the dense token-level supervision of knowledge distillation with the exposure-bias-free trajectory exploration of reinforcement learning. In the full-vocabulary multi-step reuse regime studied in this paper, OPD is formulated as an outer–inner nonlinear proximal point optimization problem over shared neural parameters $\theta$:
$$\theta_{m+1} \approx \arg\min_{\theta} \; \frac{1}{N} \sum_{s \in \mathcal{S}_m} \Phi\big(p_{\theta,s}, q_s, p_{\theta_m, s}\big), \qquad \mathcal{S}_m \sim \pi_{\theta_m}, \tag{1}$$
where each refreshed rollout batch $\mathcal{S}_m$ is reused across $K \ge 1$ inner gradient updates. In (1), $p_{\theta,s} = \operatorname{softmax}(z_s(\theta)) \in \Delta_V$ is the student next-token distribution over vocabulary size $V$, $q_s \in \Delta_V$ is the frozen full-vocabulary teacher distribution, $a_{m,s} = p_{\theta_m, s}$ is the frozen outer-start policy anchor, and $\Phi$ couples teacher–student discrepancy with an anchor penalty controlling off-policy drift across the $K$ reused inner steps. Solving (1) generally follows a two-timescale proximal policy-iteration loop that alternates autoregressive rollout sampling and teacher scoring at outer step $m$ with $K$ minibatch stochastic gradient steps that re-forward $p_{\theta^{(k)}, s}$ against the frozen outer surrogate.

Existing approaches to (1) have evolved along four primary methodological paradigms. First, divergence-geometry methods redesign the per-state discrepancy $D$—ranging from mode-seeking reverse KL (RKL) and mode-covering forward KL (FKL) to bounded Jensen–Shannon, skew-KL, and $\alpha$-$\beta$ divergences—to balance precision against mode coverage on individual token distributions. Second, mirror-descent and information-geometric trust-region methods import proximal policy updates into distillation, introducing explicit KL anchors, frozen mixture teachers, sampled log-partition approximations, or Hellinger/Fisher–Rao self-distillation penalties with natural-gradient preconditioners to stabilize repeated updates. Third, cross-position weighting and gradient-control methods modulate token influence across a batch via entropy/disagreement routing, selective token masks, pure sign rewards, or per-example gradient clipping to prevent extreme residuals from destabilizing shared weights. Fourth, trajectory-layer off-policy methods alter the sampling distribution itself through mixture rollout proposals, replay prioritization, or prefix importance-sampling corrections.

Despite their diverse designs, prior full-vocabulary proximal OPD objectives share a common structural pattern—treating _per-position proximal geometry_ and _cross-position shared-parameter aggregation_ as decoupled axes via linear averaging of asymmetric KL divergences and a position-independent anchor weight $\lambda$—however, this separation creates an acute trade-off precisely when high rollout reuse ($K \gg 1$) is required to amortize the dominant autoregressive generation cost of OPD. Specifically, standard RKL proximal anchors induce geometric targets $p_v^+ \propto a_v^{\lambda/(1+\lambda)} q_v^{1/(1+\lambda)}$ that attenuate missed teacher modes ($a_v \approx 0$) while leaving wrong-tail log-ratio gradients unbounded, yielding incomplete missed-mode recovery and diminishing late-stage returns. Conversely, FKL proximal anchors induce arithmetic mixtures that linearly spread probability mass across large off-support vocabulary tails, driving substantial reverse-KL inflation and collateral distributional regression on already-aligned tokens. Across positions, linear batch averaging lets a small heavy-tailed subset of extreme-discrepancy tokens—including harmless formatting or tokenization-boundary disagreements—monopolize pre-aggregation batch gradients before optimizer preconditioning. Meanwhile, a uniform anchor $\lambda$ under-protects already-aligned tokens (which degrade via second-order Fisher drift rather than first-order error) while over-braking misaligned tokens, whereas detached gradient clipping, discrete masks, or zero-magnitude sign rewards forfeit either scalar integrability or the discrepancy scale needed for adaptive open-loop trust regions.

Our key insight is that **moving a matched, log-overlap Bhattacharyya proximal sum directly inside a Charbonnier square root—$\sqrt{2B(p_s, q_s) + 2\lambda B(p_s, a_{m,s}) + \varepsilon^2}$—unifies output-simplex Fisher–Rao geometry, non-vanishing first-order missed-mode gradients, and cross-position shared-parameter trust regions inside a single differentiable scalar with zero parameter-space natural-gradient overhead**. Concretely, we derive **Robust Proximal Bhattacharyya Distillation (`RProx-Bhatt`)** from first principles: (i) on the output simplex $\Delta_V$, $B(p,t) = -4\log\sum_v\sqrt{p_v t_v}$ matches the local Fisher–Rao metric while analytically cancelling the low-overlap factor $C = \sum_v\sqrt{p_v t_v}$ that otherwise causes Hellinger and exact Fisher–Rao logit gradients to vanish under plain AdamW; (ii) wrapping $h_s = B(p_s, q_s) + \lambda B(p_s, a_{m,s})$ jointly inside a strictly increasing concave square root leaves each position's unique spherical-geodesic Bhattacharyya centroid unchanged (exact Fisher–Rao midpoint at $\lambda=1$) while performing median-like ($\ell_{2,1}$ / Weiszfeld) aggregation across shared-parameter positions; and (iii) ordinary backpropagation automatically pulls the output Fisher matrix back to parameters as $\lambda w_s(d_s) J_s^\top S(a_{m,s}) J_s$, amplifying restoring curvature on already-aligned tokens without forming or inverting any parameter-space Fisher matrix. We implement `RProx-Bhatt` (and its general $(\alpha, r)$ Alpha–Rényi family) via an exact two-pass, five-`logsumexp` vocabulary-streaming kernel that avoids `[B, L, V]` workspace materialization at $V \ge 150\text{k}$, establish rigorous theoretical guarantees with explicit scope and limitations, and construct a full-scale multi-pair 8×H800 evaluation protocol with orthogonal causal ablations.

Our contributions are summarized as follows:

1. **First-Principles Formulation (`RProx-Bhatt`) and No-NGD Fisher–Rao Mechanism**: We derive `RProx-Bhatt` axiomatically for high-reuse full-vocabulary OPD under standard first-order optimizers (AdamW), proving why $-\log C$ avoids the low-overlap Euclidean gradient collapse of Hellinger/exact Fisher–Rao losses (eliminating the need for K-FAC/NGD) while ordinary backpropagation yields an exact, discrepancy-adaptive output-Fisher pullback trust region.
2. **Rigorous Theoretical Analysis with Explicit Scope**: Under explicit interiority and fixed-state assumptions, we prove probability-space proximal uniqueness, strict missed-mode positivity, and the exact spherical-geodesic closed form at $\alpha=1/2$ (exact Fisher–Rao midpoint at $\lambda=1$); establish the dual Euclidean-vs-Fisher low-overlap norm theorem, emergent aligned-selective anchor curvature, and global self-bounded logit gradients ($\le \sqrt{1+\lambda}$ even as $\varepsilon \to 0$); prove unconditional fixed-state shared-parameter outer monotonic descent for arbitrary nonlinear networks; and prove vocabulary-cardinality consistency.
3. **Exact Two-Pass Streaming Kernel and Full-Scale Evaluation Design**: We design an exact two-pass, five-`logsumexp` streaming kernel achieving $O(KC)$ peak workspace memory (`214.6 ms` / `3.87 GB` on 1×H800 at $V=151{,}936$, `< 3.2×10⁻¹⁷` FP64 error), and specify a multi-pair 8×H800 protocol with `2×3` orthogonal ablations isolating inner geometry, calibrated scale, and coupled vs. hybrid anchor structure.

---

## 2. Related Work

We organize prior literature along the three structural paradigms governing full-vocabulary multi-step OPD.

### 2.1 On-Policy Distillation and Mirror-Descent / Proximal Trust Regions

Bridging **on-policy exploration** (eliminating exposure bias) with **off-policy reuse** (amortizing rollout cost) is central to LLM distillation. GKD (Agarwal et al., 2024) and MiniLLM (Gu et al., 2024) established student-rollout distillation via conditional divergences and policy gradients, while DistiLLM (Ko et al., 2024) and DistiLLM-2 (Ko et al., 2025) introduced skew-KL objectives with off-policy replay buffers. To stabilize multi-step reuse on fixed rollouts, policy mirror descent (PMD) and proximal trust-region methods trace from Rockafellar (1976), Teboulle (1992), TRPO (Schulman et al., 2015), PPO (Schulman et al., 2017), and MDPO (Tomar et al., 2020) to Fisher–Rao PPO (FR-PPO; Lascu et al., 2025) and LLM sequence-level approximations such as PMD-mean (Xu et al., 2026). Whereas outcome-reward MDPO requires action-level importance sampling over a frozen advantage vector and PMD-mean approximates intractable sequence-level $\log Z$ via average reward (inducing implicit KL–$\chi^2$ regularization), token-level full-vocabulary OPD enumerates all $V$ actions analytically and computes exact conditional $\log Z_\alpha$ in two streaming passes. Within OPD, TOP-D (Xie et al., 2026) forms a frozen arithmetic proximal mixture teacher, TrOPD (Xing et al., 2026) partitions decoding-agreement trust regions, and REVO / AsyncOPD / Semi-OPD (2026) manage trajectory staleness at the sampling layer.

### 2.2 Information-Geometric Divergences and Recent Geometric OPD

A second paradigm generalizes the per-token discrepancy $D(p,q)$ beyond asymmetric KL: f-DISTILL (Wen et al., 2023) studied $f$-divergences (KL, RKL, JS, TVD); AKL (Wu et al., 2025) mixed FKL and RKL by head/tail mass; and ABKD (Wang et al., 2025) introduced two-parameter $\alpha$-$\beta$ divergences (recovering squared Hellinger at $\alpha=\beta=0.5$) in offline KD. In information geometry, the unit-Fisher Alpha–Rényi family $B_\alpha$ was formalized by Cichocki & Amari (2010), building on Bhattacharyya (1943), Rao (1945), and Bhattacharyya centroid optimization (Nielsen & Boltz, 2011).

Two concurrent 2026 works are closely related in geometric vocabulary and require explicit structural differentiation:

- **GeoSD (Jukić & Titov, 2026, arXiv:2607.06855)** addresses predictive drift in privileged-context _self-distillation_ by combining a **squared Hellinger teacher loss**, a **Fisher–Rao proximal penalty** to a refreshed checkpoint, and a **K-FAC natural-gradient preconditioner**. Our method differs in three fundamental respects: (i) GeoSD's squared Hellinger intentionally attenuates low-overlap pulls ($O(C)$ Euclidean logit gradient) to reject ungrounded self-teacher hints and relies on K-FAC to remain well-conditioned, whereas external-teacher OPD under plain AdamW requires $-\log C$ to preserve $O(1)$ missed-mode logit gradients without NGD; (ii) GeoSD linearly sums teacher and anchor terms, whereas `RProx-Bhatt` couples both inside a single square root to modulate cross-position influence; and (iii) we derive exact two-pass streaming without second-order optimizer overhead.
- **SR-OPSD (Sun et al., 2026, arXiv:2608.09745)** constructs a single normalized geometric target blending an EMA self-teacher with a _frozen initial policy_ $\pi_0$, then minimizes forward Rényi divergence $D_\rho$. By contrast, we anchor to the _rolling outer policy_ $p_{\theta_m}$ via a matched symmetric Bhattacharyya sum (which stays well-defined under disjoint support, unlike geometric RKL mixtures) and explicitly retain joint teacher–anchor disagreement inside the cross-position weight $w_s$.

### 2.3 Robust M-Estimation, Cross-Position Reweighting, and Sign Control

Robust M-estimation (Huber, 1964), Charbonnier / pseudo-Huber penalties (Charbonnier et al., 1994), Weiszfeld IRLS (Weiszfeld, 1937), and Riemannian geometric medians (Fletcher et al., 2009) replace quadratic $L_2$ aggregation with $L_1$-like robust aggregation; in generative distillation, Song & Dhariwal (2024) demonstrated that pseudo-Huber losses stabilize consistency distillation against high-variance outliers. Within LLM OPD, entropy/disagreement gates (EOPD, TIDE, TIP, 2026) mask or reweight hard tokens heuristically, while **BinaryOPD (Lin et al., 2026, arXiv:2609.33791)** removes divergence magnitude altogether via binary directional rewards $\operatorname{sign}(\log(q/p)) \in \{-1,+1\}$ (whose detached categorical score gradient yields a variational Total Variation descent direction away from ties). Conceptually, `RProx-Bhatt` sits between unbounded linear divergence averaging and zero-magnitude sign rewards: like BinaryOPD, it compresses extreme outlier magnitudes via its $O(h^{-1/2})$ derivative, yet it retains smooth discrepancy scale near zero so open-loop multi-step reuse ($K \gg 1$) can distinguish already-aligned positions from misaligned ones without discrete gates or non-integrable per-row gradient clipping.

---

## 3. Preliminaries and Audited Empirical Diagnosis

### 3.1 Formal Setup and Linearized Mirror Descent vs. Nonlinear PPM

At outer iteration $m \in \{0, \dots, M-1\}$, we freeze $\theta_m$, sample trajectories $\mathcal{D}_m = \{(x,y)\}$ from $\pi_{\theta_m}$, and collect visited token states $\mathcal{S}_m$ ($|\mathcal{S}_m|=N$) with frozen teacher distributions $q_s \in \Delta_V$ and frozen outer-start anchor distributions $a_{m,s} = p_{\theta_m, s} \in \Delta_V$. During the inner loop, we perform $K \ge 1$ minibatch AdamW updates that re-forward $p_{\theta^{(k)}, s}$ against the fixed outer surrogate (1). Throughout, let $S(u) = \operatorname{diag}(u) - uu^\top$ denote the categorical Fisher information matrix in logit coordinates, and reserve $r \in [1, 2]$ for the outer robust exponent.

**Relation to Linearized MDPO.** For any differentiable Bregman generator $F$ with Bregman divergence $D_F(p,t) = F(p) - F(t) - \langle \nabla F(t), p - t\rangle$, the nonlinear proximal sum $D_F(p,q) + \lambda D_F(p, a_m)$ is algebraically equivalent to a linearized mirror-descent subproblem with frozen linear reward $\nabla F(q) - \nabla F(a_m)$:
$$D_F(p,q) + \lambda D_F(p, a_m) \;=\; (1+\lambda) D_F(p, a_m) - \big\langle p,\, \nabla F(q) - \nabla F(a_m) \big\rangle + \mathrm{const}(q, a_m).$$
Taking the negative entropy $F(p) = \sum_v p_v\log p_v$ yields the categorical reverse-KL identity $\mathrm{KL}(p\|q) + \lambda\mathrm{KL}(p\|a_m) \equiv -\langle p, \log q - \log a_m\rangle + (1+\lambda)\mathrm{KL}(p\|a_m)$, where MDPO (Tomar et al., 2020) and nonlinear PPM coincide. Once we depart from Bregman divergences (e.g., to symmetric Bhattacharyya $B$) or wrap the sum inside a nonlinear outer potential $\rho_\varepsilon$, re-forwarding $p_{\theta^{(k)}, s}$ at each inner step constitutes a **generalized nonlinear proximal point method (PPM)** (Rockafellar, 1976; Teboulle, 1992): it eliminates relative-smoothness step-size conditions ($\eta \le 1/L$) and guarantees fixed-state majorization descent for every $\lambda > 0$ (Theorem 3).

### 3.2 Motivating Long-Horizon Evidence: Cost, Plateau, and Collateral Degradation

Table 1 summarizes verified long-horizon 8×H800 measurements on a representative reasoning pair (`Qwen3-1.7B ← Qwen3-4B-Instruct-2507`, `batch=256`, `K=16`, `LR=1e-6`, `60 outer / 960 updates`, $V=151{,}936$; evaluation: MATH-500×4, AMC23×16, AIME24×16, temperature `1.0`, top-p `0.95`, response cap `24,576`).

**Table 1: Verified real 8×H800 `Qwen3-1.7B ← Qwen3-4B-Instruct-2507` long-horizon diagnostics.**

| Checkpoint / Setting         | MATH-500 |  AMC23 | AIME24 |      Macro | Held-out RKL (init / teach) | Held-out FKL (init / teach) | Verified Empirical Finding                                         |
| ---------------------------- | -------: | -----: | -----: | ---------: | --------------------------: | --------------------------: | ------------------------------------------------------------------ |
| Initial `Qwen3-1.7B` (`u0`)  |   73.00% | 44.06% | 15.62% |     44.23% |             0.3880 / 0.4053 |             0.3832 / 0.2644 | Baseline student                                                   |
| Teacher `Qwen3-4B-Inst-2507` |   93.85% | 93.28% | 59.58% |     82.24% |                       0 / 0 |                       0 / 0 | +38.01 pp headroom                                                 |
| Full-RKL `K=16` (`u160`)     |   85.40% | 72.19% | 32.08% |     63.22% |             0.2679 / 0.3097 |             0.3047 / 0.2550 | Rapid early gain                                                   |
| Full-RKL `K=16` (`u480`)     |   87.35% | 72.97% | 33.33% |     64.55% |             0.2435 / 0.2687 |             0.2870 / 0.2398 | Diminishing returns                                                |
| Full-RKL `K=16` (`u960`)     |   86.95% | 73.91% | 32.92% | **64.59%** |             0.2287 / 0.2500 |             0.2754 / 0.2273 | **+0.04 pp after u480; 48.57% initial missed modes still `<0.01`** |
| Full-FKL `K=16` (`u160`)     |   87.00% | 75.00% | 31.25% |     64.42% |             0.4350 / 0.5830 |             0.1900 / 0.1991 | **Early RKL spikes to 0.519 / 0.697 at u32 (+39.15% pool RKL)**    |
| Full-FKL `K=16` (`u480`)     |   87.55% | 75.62% | 32.92% |     65.36% |             0.3611 / 0.4783 |             0.1673 / 0.1709 | Leads RKL at u80–u480 despite RKL inflation                        |
| Full-FKL `K=16` (`u960`)     |   86.20% | 74.53% | 31.67% | **64.13%** |             0.3284 / 0.4197 |             0.1567 / 0.1553 | **26.23% dual-KL harm (vs. 10.11% RKL); macro retreats −1.23 pp**  |

Timing logs from the same 8×H800 stack quantify the systems pressure for high reuse:

- Under online (`K=1`) profiling, rollout generation takes **89.25%** of outer time (`62.62 s / 70.16 s`) while actor updates take **5.63%**.
- Under common-checkpoint 8×H800 RKL (`u480 + 160 updates`), `K=2` runs **1.76×** faster and `K=8` runs **4.00×** faster (`4,416 s` vs. `17,676 s`), yet worsens final held-out RKL (`0.2450 / 0.2701` vs. `0.2407 / 0.2638`); in an earlier `batch=64 / 4-GPU` inner-bank reuse probe, `13/20` late outer blocks reversed on held-out RKL between inner steps `8→16`.
- Even at `K=16` (`batch=256`), rollout generation still consumes **44.41%** (RKL, `10.27 h`) and **39.24%** (FKL, `12.02 h`) of cluster wall-clock time.

### 3.3 Audited Position-Level Diagnosis: Three Coupled Mechanisms

Auditing a 3.486M-position fixed-prefix pool from the runs in Table 1 together with FP64 full-vocabulary and LM-head Gram diagnostics isolates three empirical facts (with explicit scope regarding AdamW):

1. **Incomplete Missed-Mode Recovery (RKL) vs. Severe Collateral Damage on Aligned Positions (FKL).** On the 76,554-position initial missed-mode cohort ($p_0(v^*) < 0.01, q(v^*) > 0.3$), RKL repairs over half by `u960` (mean probability `0.0026 → 0.1428`), yet **48.57%** still remain below `0.01`—more than **3×** FKL's `15.85%` survival rate (`0.0026 → 0.1600`). Conversely, while FKL's logit gradient $p-q$ is bounded and leads math macro through `u480`, its arithmetic-mixture tail pull severely degrades the **60.94%** initially aligned positions (`initial TV < 0.01`): their conditional mean RKL jumps **44×** (`0.00226 → 0.09922` at `u32`) and remains **22×** elevated (`0.05104`) at `u960` (vs. `0.00467` for RKL), accounting for `35.28%` of `u32` net RKL inflation and `58.82%` of terminal dual-KL harm under real AdamW (`clip_grad=1.0`, triggered `<5.5%` and `0` times after `u160`).
2. **Pre-Aggregation Cross-Position Concentration.** Across the 3.486M-position pool, **14.09%** of positions (`initial TV ≥ 0.4`) carry **74.01%** of terminal RKL—mixing genuine reasoning forks (`q_max < 0.9`, 22.27% of positions) with formatting/tokenization-boundary outliers producing 10–20 nat RKL spikes—while `95.7%–95.9%` of terminal RKL retains strong local gradients. Before AdamW receives $g_t = \frac{1}{N}\sum_s J_s^\top \delta_s$, the top 10% largest-norm positions carry **72.3%–74.9%** of LM-head gradient norm (`CV(||h_s||) = 12.7%–17.6%`, confirming concentration stems from $(p_s, q_s)$ rather than hidden-state scale). Because AdamW preconditions updates coordinate-wise across steps, single-step LM-head SGD harm (`28%–43%`) does not directly equal full-network AdamW harm; Section 6 tests causal impact under full AdamW training.
3. **Uniform Anchor Stiffness Mismatch.** Already-aligned tokens have $g_j \approx 0$ and degrade via **second-order Fisher drift** $\frac{1}{2}\Delta z_j^\top S(a_j)\Delta z_j$ driven by shared-weight updates from misaligned tokens. Preserving aligned tokens across $K \gg 1$ steps without over-braking misaligned reasoning forks requires high second-order anchor curvature where $a_{m,j} \approx q_j$ and low curvature where $a_{m,i}$ is far from $q_i$.

---

## 4. First-Principles Derivation and Methodology (`RProx-Bhatt`)

We derive our objective step by step from first principles for a standard first-order LLM optimizer (AdamW) operating on large vocabularies ($V \ge 150\text{k}$).

### 4.1 Step 1: Output-Simplex Fisher–Rao Geometry without Natural Gradients

Direct parameter-space natural gradient descent ($\Delta\theta = -\eta F(\theta)^{-1} g$) or K-FAC preconditioners are prohibitively expensive or brittle at LLM scale. Crucially, however, the **output probability simplex** $\Delta_V^\circ$ of each token position already carries a closed-form canonical Riemannian geometry—the **Fisher–Rao metric** $g_p^{\mathrm{FR}}(\delta p, \delta p) = \sum_{v=1}^V (\delta p_v)^2 / p_v$—that requires **zero matrix inversion**. Under the square-root embedding $x = 2\sqrt{p}$ into the positive orthant of the radius-2 sphere ($\|x\|_2 = 2$),
$$\|dx\|_2^2 = \sum_{v=1}^{V} \frac{(dp_v)^2}{p_v} = g_p^{\mathrm{FR}}(dp, dp), \tag{2}$$
so $p \mapsto 2\sqrt{p}$ is a global isometry with exact geodesic distance $d_{\mathrm{FR}}(p, t) = 2\arccos C(p, t)$, where $C(p, t) = \sum_{v=1}^V \sqrt{p_v t_v}$ is the Bhattacharyya coefficient (Bhattacharyya, 1943; Rao, 1945).

In logit coordinates $z \in \mathbb{R}^V$, the softmax Jacobian equals the exact categorical Fisher information matrix $S(p) = \operatorname{diag}(p) - pp^\top = \partial p / \partial z$. Therefore, if we embed a Fisher-calibrated anchor divergence $D(p_{\theta,s}, a_{m,s})$ (satisfying $\nabla_z^2 D|_{p=a} = S(a)$) directly inside the **scalar proximal loss**, ordinary first-order backpropagation pulls the output Fisher matrix back into parameter space automatically: at $\theta = \theta_m$, $\nabla_z D(p, a_m)|_{p=a_m} = 0$ annihilates network second derivatives $\nabla_\theta^2 z_s$, yielding the exact parameter-space Hessian increment $\frac{1}{N}\sum_s \lambda w_s J_s^\top S(a_{m,s}) J_s$ with zero parameter-space Fisher formation or inversion.

### 4.2 Step 2: Deriving the Inner Divergence $B(p,t) = -4\log C$ from Four Axioms

Starting from the nonlinear proximal template $\mathcal{L}(\theta;\theta_m) = \frac{1}{N}\sum_s \rho\big(D(p_{\theta,s}, q_s) + \lambda D(p_{\theta,s}, a_{m,s})\big)$, we require the per-state divergence $D(p,t)$ to satisfy four first-principles axioms:

1. **Axiom A1 (Unit-Fisher Calibration & Symmetry)**: $\nabla_z^2 D(p,t)|_{p=t} = S(t)$ and $D(p,t) = D(t,p)$, placing teacher and anchor on the same intrinsic Fisher scale without directional asymmetry.
2. **Axiom A2 (Missed-Mode Positivity & Disjoint-Support Finiteness)**: The single-state proximal minimizer $p^+ = \arg\min_{p\in\Delta_V}[D(p,q)+\lambda D(p,a)]$ strictly retains missed teacher modes ($a_i = 0 < q_i \Rightarrow p_i^+ > 0$) and remains finite when $\operatorname{supp}(a) \cap \operatorname{supp}(q) = \emptyset$. _(Rules out RKL.)_
3. **Axiom A3 (Non-Vanishing, Uniformly Bounded Euclidean Logit Gradients for AdamW)**: $\|\nabla_z D(p,t)\|_1 \le M < \infty$ everywhere _(rules out RKL's unbounded wrong-tail log-ratio gradient)_, **and** $\nabla_z D$ must not suffer uniform $O(C)$ Euclidean collapse as overlap $C \downarrow 0$.
4. **Axiom A4 (Vocabulary-Cardinality Invariance & Exact Two-Pass $O(1)$-Vocab Streaming)**: Strict invariance under zero-mass augmentation and proportional event refinement _(rules out Euclidean logit penalties)_, and exact evaluation via unnormalized online log-sum-exp reductions without a third normalization pass _(rules out mixture-log divergences such as JSD and mixture skew-KL in fused two-pass kernels)_.

**Why Axiom A3 rules out Squared Hellinger and Exact Fisher–Rao under plain AdamW.** Consider _any_ differentiable function $f(C)$ of the overlap $C = \sum_v \sqrt{p_v t_v}$, with spherical escort distribution $m_v = \sqrt{p_v t_v}/C$. By the chain rule (Proposition 1 below),
$$\nabla_z f(C) = \frac{1}{2} C f'(C)(m - p), \qquad \|\nabla_z f(C)\|_{F^+} = \frac{1}{2}|f'(C)|\sqrt{1 - C^2}, \tag{3}$$
where $\|g\|_{F^+} = \sqrt{g^\top S(p)^+ g}$ is the intrinsic Fisher dual norm. For squared Hellinger $H^2 = 2(1-C)$ and exact Fisher–Rao $d_{\mathrm{FR}} = 2\arccos C$, the _intrinsic Fisher norm_ stays $O(1)$ as $C \downarrow 0$—which is why an NGD/K-FAC optimizer (such as GeoSD) can still move low-overlap positions—but the **Euclidean logit gradient** fed into plain AdamW carries the vanishing factor $C$ and collapses to $O(10^{-7})$ at $C=10^{-6}$!

To eliminate the vanishing $C$ prefactor analytically inside the scalar loss itself, $C f'(C)$ must remain a nonzero constant as $C \downarrow 0$, which uniquely solves the ODE $C f'(C) = -\kappa \implies f(C) = -\kappa \log C$ (up to an additive constant). More generally, for any power-overlap affinity $Z_\alpha(p,t) = \sum_v p_v^\alpha t_v^{1-\alpha}$ ($\alpha \in (0,1)$, satisfying Axiom A4 via online log-sum-exp), calibrating $-\kappa\log Z_\alpha$ to unit Fisher curvature (Axiom A1) uniquely fixes $\kappa = \frac{1}{\alpha(1-\alpha)}$, yielding the unit-Fisher Alpha–Rényi family $B_\alpha(p,t) = -\frac{1}{\alpha(1-\alpha)}\log Z_\alpha(p,t)$ (Cichocki & Amari, 2010). Imposing symmetry $B_\alpha(p,t)=B_\alpha(t,p)$ uniquely selects $\alpha = 1/2$, the **canonical symmetric Bhattacharyya divergence**:
$$B(p, t) \;=\; -4 \log Z_{1/2}(p, t), \qquad Z_{1/2}(p, t) \;=\; \sum_{v=1}^{V} \sqrt{p_v t_v}, \tag{4}$$
which satisfies $B(p,t) = -4\log\cos(d_{\mathrm{FR}}/2) = \frac{1}{2} d_{\mathrm{FR}}(p,t)^2 + \frac{1}{48} d_{\mathrm{FR}}(p,t)^4 + O(d_{\mathrm{FR}}^6)$, has uniformly bounded Euclidean logit gradient $\nabla_z B(p,t) = 2(p - m_t)$ ($\|\nabla_z B\|_1 \le 4$), and completely removes the $C$ prefactor without NGD.

### 4.3 Step 3: Deriving the Coupled Square-Root Potential from Cross-Position Aggregation

Let $h_s(\theta) = B(p_{\theta,s}, q_s) + \lambda B(p_{\theta,s}, a_{m,s})$ denote the matched proximal energy at state $s$. Linear averaging $\frac{1}{N}\sum_s h_s$ allows heavy-tailed outlier states to dominate shared-parameter updates and imposes a constant outer-start anchor stiffness $\lambda S(a_{m,s})$ on both already-aligned and severely misaligned states. To resolve both issues inside a single integrable scalar $\frac{1}{N}\sum_s \rho(h_s)$ (avoiding non-integrable detached clipping or discrete masks), we impose three criteria on $\rho$:

1. **Single-State Target Invariance**: $\rho'(h) > 0$ strictly, so $\arg\min_p \rho(h_s(p)) = \arg\min_p h_s(p)$ at every state $s$ without deadzone bias;
2. **Emergent Aligned-Selective Stiffness & Outlier Attenuation**: $\rho''(h) < 0$ strictly, so outer-start anchor curvature $\lambda \rho'(B(a_s,q_s)) S(a_s)$ strictly increases on aligned states ($B \approx 0$) while large-$h_s$ outliers are damped by $\rho'(h_s) \downarrow 0$;
3. **Fisher–Rao Distance Homogeneity ($r=1$) with Smooth Origin**: Since $2h_s = d_{\mathrm{FR}}(p_s, q_s)^2 + \lambda d_{\mathrm{FR}}(p_s, a_{m,s})^2 + O(d_{\mathrm{FR}}^4)$ has squared-length scale, converting squared energy to first-order length scale via the smooth Charbonnier / pseudo-Huber potential (Charbonnier et al., 1994; variational Weiszfeld form $\sqrt{2h+\varepsilon^2} = \min_{\eta>0}[\frac{2h+\varepsilon^2}{2\eta} + \frac{\eta}{2}]$) uniquely yields **`RProx-Bhatt`**:
   $$\mathcal{L}_{\mathrm{RProx\text{-}Bhatt}}(\theta;\theta_m) \;=\; \frac{1}{N}\sum_{s \in \mathcal{S}_m} \left(\sqrt{\,2B(p_{\theta,s}, q_s) + 2\lambda B(p_{\theta,s}, a_{m,s}) + \varepsilon^2\,} - \varepsilon\right), \qquad \lambda > 0, \tag{5}$$
   evaluated via the cancellation-free form $\frac{2h_s}{\sqrt{2h_s+\varepsilon^2}+\varepsilon}$ (defaults $\lambda=1, \varepsilon=0.1$). Defining $m_{q,s,v} = \sqrt{p_{s,v} q_{s,v}}/Z_{1/2}(p_s, q_s)$, $m_{a,s,v} = \sqrt{p_{s,v} a_{m,s,v}}/Z_{1/2}(p_s, a_{m,s})$, and $w_s(\theta) = (2h_s(\theta)+\varepsilon^2)^{-1/2}$, its exact logit gradient is:
   $$\nabla_{z_s} \mathcal{L}_{\mathrm{RProx\text{-}Bhatt}} \;=\; \frac{2 w_s(\theta)}{N}\Big((1+\lambda)p_s - m_{q,s} - \lambda m_{a,s}\Big). \tag{6}$$

**Remark 1 (Geometric Precision: Per-State Centroid vs. Cross-State Median-Like Aggregation).** _A true two-point Riemannian geometric median (Fletcher et al., 2009) minimizing $d_{\mathrm{FR}}(p,q)+\lambda d_{\mathrm{FR}}(p,a)$ degenerates to $q$ ($\lambda<1$), $a$ ($\lambda>1$), or the entire geodesic arc ($\lambda=1$). By contrast, `RProx-Bhatt` solves a unique interior **weighted Bhattacharyya centroid** per state (exact Fisher–Rao midpoint at $\lambda=1$) while performing **median-like ($\ell_{2,1}$ / Weiszfeld) robust aggregation across states sharing parameters $\theta$**._

**Remark 2 (Calibrated Role of $\varepsilon$ and Coupled vs. Hybrid Anchor Trade-Off).** _Two structural properties deserve explicit empirical scrutiny in Section 6. First, because $w(h) = (2h+\varepsilon^2)^{-1/2}$, the calibrated pseudo-Huber objective $\delta^2(\sqrt{1+2h/\delta^2}-1) = \delta(\sqrt{2h+\delta^2}-\delta)$ differs from (5) only by a global constant factor $\delta=\varepsilon$; at $\varepsilon=0.1$, rows with $h < 0.495$ receive $w > 1$ (up to $10\times$ at $h \to 0$) relative to unscaled linear $h$, so fair comparisons against linear `Prox-Bhatt` must control effective learning rate or include calibrated/Huber controls. Second, when anchor drift $B(p_s, a_{m,s})$ becomes large late in inner reuse, coupled `RProx-Bhatt` attenuates **both** teacher and anchor forces by $w_s$ (downweighting badly drifted rows in the shared update), whereas the **Hybrid (`Decoupled`)** alternative $\sqrt{2B(p_s,q_s)+\varepsilon^2}+\lambda B(p_s,a_{m,s})$ keeps a constant scalar anchor coefficient $\lambda$ at the cost of altering the per-row optimum and removing aligned-selective outer-start stiffness. Our orthogonal ablation tests this exact scientific trade-off._

### 4.4 Unified $(\alpha, r)$ Generalization and Exact Two-Pass Vocabulary-Streaming Algorithm

Equations (4)–(5) embed cleanly into the two-parameter Alpha–Rényi robust proximal family ($\alpha \in (0,1), r \in [1,2]$):
$$B_\alpha(p,t) = -\frac{1}{\alpha(1-\alpha)}\log\sum_{v=1}^{V} p_v^\alpha t_v^{1-\alpha}, \qquad \rho_{\varepsilon, r}(x) = \frac{(2x+\varepsilon^2)^{r/2}-\varepsilon^r}{r}, \qquad \mathcal{L}_{\alpha, r}(\theta;\theta_m) = \frac{1}{N}\sum_{s\in\mathcal{S}_m}\rho_{\varepsilon,r}\big(B_\alpha(p_{\theta,s},q_s)+\lambda B_\alpha(p_{\theta,s},a_{m,s})\big). \tag{7}$$
Here $r=2$ recovers linear proximal averaging (`Prox-Bhatt`/`Prox-Rényi`), $\alpha \to 1$ recovers RKL, $\alpha \to 0$ recovers FKL, and $\alpha=0.25$ provides a higher-coverage challenger (7.5× stronger missed-mode logit pull than $\alpha=0.5$ at $p_1=10^{-4}, q_1=0.8$, while preserving the exact same two-pass kernel).

Materializing `[B, L, V]` logits for student, teacher, and anchor requires `296.75 MiB` per FP32 tile of `K=512` tokens at $V=151{,}936$. Accumulating five unnormalized online log-sum-exp scalars per token enables exact execution in **two vocabulary passes** with $O(KC)$ peak workspace (`16 MiB` per tile at $C=8192$):

```text
Algorithm 1: Two-Pass Exact Vocabulary-Streaming RProx-Bhatt / RProx-Rényi (per token block of size K)
Input: Student hidden H_p, frozen teacher hidden H_q, frozen anchor hidden H_a;
       head matrices W_p, W_q, W_a partitioned into V-chunks of size C; hyperparameters (lambda, eps; default alpha=0.5, r=1).
Pass 1 (Online Log-Sum-Exp Five-Reduction in FP32 tiles + FP64 1D accumulators):
  Initialize C_p, C_q, C_a, T_q, T_a = -inf (each shape [K])
  For each vocabulary chunk c = 1, ..., ceil(V / C):
    z = H_p @ W_{p,c}^T;  t = H_q @ W_{q,c}^T;  b = H_a @ W_{a,c}^T     // [K, C], FP32
    C_p = logaddexp(C_p, lse(z));   C_q = logaddexp(C_q, lse(t));   C_a = logaddexp(C_a, lse(b))
    T_q = logaddexp(T_q, lse(alpha * z + (1 - alpha) * t))
    T_a = logaddexp(T_a, lse(alpha * z + (1 - alpha) * b))
  B_q = -(T_q - alpha * C_p - (1 - alpha) * C_q) / (alpha * (1 - alpha))
  B_a = -(T_a - alpha * C_p - (1 - alpha) * C_a) / (alpha * (1 - alpha))
  h   = clamp_tiny_roundoff(B_q) + lambda * clamp_tiny_roundoff(B_a)
  w   = (2 * h + eps^2)^(r / 2 - 1)                                     // [K], exact rho'_eps(h)
Pass 2 (Fused Tile Gradient, Free teacher_rkl Diagnostic, & BF16 TensorCore VJP):
  Initialize dH_p = 0, dW_p = 0
  For each vocabulary chunk c = 1, ..., ceil(V / C):
    Recompute z, t, b                                                   // [K, C]
    p_c   = exp(z - C_p)
    m_q,c = exp(alpha * z + (1 - alpha) * t - T_q)
    m_a,c = exp(alpha * z + (1 - alpha) * b - T_a)
    dZ_c  = (scale_s * w / (1 - alpha)) * ((1 + lambda) * p_c - m_q,c - lambda * m_a,c)
    dH_p += dZ_c @ W_{p,c};   dW_{p,c} += dZ_c^T @ H_p
Return: exact scalar loss (via cancellation-free rho_eps(h)), dH_p, dW_p.
```

Verified against dense FP64 NumPy at $V=151{,}936$, Algorithm 1 achieves maximum absolute error `2.26 × 10⁻¹⁷` on logit gradients and `3.12 × 10⁻¹⁷` on LM-head weight gradients, and runs on a single H800 (`N=4096, D=2048, V=151,936, BF16`) in `214.6 ms` with `3.87 GB` peak memory.

---

## 5. Theoretical Analysis

We state our explicit regularity assumptions before establishing our theoretical guarantees. All step-by-step proofs are in Appendix A and independently verified to `< 10⁻¹⁴` in FP64 (Appendix B).

**Assumption 1 (Interiority and Positive Overlap).** _For finite softmax logits $z_s \in \mathbb{R}^V$, $p_{\theta,s} = \operatorname{softmax}(z_s) \in \Delta_V^\circ$, so $Z_\alpha(p_{\theta,s}, t) > 0$ for every nonempty reference $t \in \Delta_V$._

**Assumption 2 (Fixed Outer State Bank).** _Within outer iteration $m$, the visited state bank $\mathcal{S}_m$, frozen teachers $\{q_s\}$, and frozen anchors $\{a_{m,s} = p_{\theta_m, s}\}$ are held fixed across the $K$ inner updates._

**Proposition 1 (Exact Logit Geometry and Low-Overlap Dual-Norm Dichotomy).** _Under Assumption 1, for any $\alpha \in (0,1)$ and $t \in \Delta_V$, $\nabla_z B_\alpha(p,t) = \frac{1}{1-\alpha}(p - m_t)$ and $\nabla_z^2 B_\alpha(p,t) = \frac{1}{1-\alpha}(S(p) - \alpha S(m_t))$. Consequently:_

1. _Sharp uniform Euclidean bounds: $\|\nabla_z B_\alpha\|_1 \le \frac{2}{1-\alpha}$ and $\|\nabla_z B_\alpha\|_2 \le \frac{\sqrt{2}}{1-\alpha}$ everywhere._
2. _Exact unit-Fisher calibration at equality: $\nabla_z^2 B_\alpha(p,t)\big|_{p=t} = S(t)$, independent of $\alpha$._
3. _Uniform Hessian spectrum: $-\frac{\alpha}{2(1-\alpha)} I \preceq \nabla_z^2 B_\alpha \preceq \frac{1}{2(1-\alpha)} I$. ($B_\alpha$ is **not** globally convex in raw logits $z$; at $\alpha=1/2, p=(0.99,0.01), t=(0.01,0.99)$, the nonzero eigenvalue is $-0.4604$.)_
4. _Dual-norm dichotomy for overlap losses $f(C)$ ($C = Z_{1/2}(p,t)$): $\nabla_z f(C) = \frac{1}{2} C f'(C)(m_t - p)$ and $\|\nabla_z f(C)\|_{F^+} = \frac{1}{2}|f'(C)|\sqrt{1-C^2}$. Thus squared Hellinger $2(1-C)$ and exact Fisher–Rao $2\arccos C$ maintain unit intrinsic Fisher norm as $C \downarrow 0$ while their Euclidean logit gradient collapses uniformly as $O(C)$; by contrast, $B = -4\log C$ cancels $C$ to keep $\|\nabla_z B\|_2 = O(1)$ on low-overlap opposing modes while its intrinsic Fisher norm scales as $2\sqrt{1-C^2}/C$._

**Theorem 1 (Exact Probability-Space Proximal Uniqueness, Missed-Mode Positivity, and Spherical Closed Form).** _Let $\alpha \in (0,1)$, $\lambda > 0$, and $U = \operatorname{supp}(q) \cup \operatorname{supp}(a)$. Then $h(p) = B_\alpha(p,q) + \lambda B_\alpha(p,a)$ is strictly convex on $\operatorname{relint}(\Delta_U)$, and both $h(p)$ and $\rho_{\varepsilon, r}(h(p))$ admit a **unique global minimizer** $p^+ \in \Delta_V$ supported on $U$ satisfying:_
$$(p_i^+)^{1-\alpha} \;=\; \frac{1}{1+\lambda}\left(\frac{q_i^{1-\alpha}}{Z_\alpha(p^+, q)} + \lambda \frac{a_i^{1-\alpha}}{Z_\alpha(p^+, a)}\right), \qquad i \in U. \tag{8}$$
_In particular:_

1. _**Strict missed-mode positivity for all $\alpha \in (0,1)$**: Whenever $a_i = 0 < q_i$, $p_i^+ = \frac{q_i}{((1+\lambda) Z_\alpha(p^+, q))^{1/(1-\alpha)}} > 0$ (unlike RKL mirror descent, where $p_i^+ = 0$). If $\operatorname{supp}(a) \cap \operatorname{supp}(q) = \emptyset$, then $p^+ = \frac{q + \lambda a}{1+\lambda}$ for every $\alpha \in (0,1)$ (whereas RKL mirror descent is identically $+\infty$)._
2. _**Closed-form spherical-geodesic centroid at $\alpha = 1/2$**: Writing $c = \sum_v \sqrt{a_v q_v}$ and $\tau = \lambda^{-1}$,_
   $$p_i^+ \;=\; \frac{(\sqrt{a_i} + k\sqrt{q_i})^2}{1 + k^2 + 2kc}, \qquad k \;=\; \frac{c(\tau-1) + \sqrt{c^2(\tau-1)^2 + 4\tau}}{2}. \tag{9}$$
   _At $\lambda=1$ ($k=1$), $p^+$ is the **exact Fisher–Rao geodesic midpoint** even for arbitrarily distant distributions; for $\lambda \neq 1$, $p^+$ lies on the shortest spherical arc at angle $\phi$ satisfying $\tan\phi = \lambda\tan(\Theta-\phi)$ ($\Theta = \arccos c$)._

**Theorem 2 (Emergent Aligned-Selective Fisher Pullback without NGD and Redescending Outlier Bound).** _At the outer start $\theta = \theta_m$ ($p_{\theta_m, s} = a_{m,s}$) with teacher discrepancy $d_s = B_\alpha(a_{m,s}, q_s)$:_

1. _**Exact output-Fisher pullback Hessian increment**: Adding $\lambda B_\alpha(p, a)$ increases the logit Hessian by exactly $\Delta H_{\mathrm{anchor}, s} = \lambda w(d_s) S(a_{m,s})$ and the parameter-space Hessian by $\Delta H_{\mathrm{anchor}}(\theta_m) = \frac{1}{N}\sum_s \lambda w(d_s) J_s^\top S(a_{m,s}) J_s$ (with zero second-derivative network terms $\nabla_\theta^2 z_s$), where $\kappa(d) = \lambda (2d + \varepsilon^2)^{-(2-r)/2}$. Between any aligned state ($d_A \le \delta_0$) and hard state ($d_H \ge M$),_
   $$\frac{\kappa(d_A)}{\kappa(d_H)} \;\ge\; \left(\frac{2M + \varepsilon^2}{2\delta_0 + \varepsilon^2}\right)^{(2-r)/2}. \tag{10}$$
2. _**Global redescending logit-gradient bound**: For every state $s$ and $r \in [1, 2)$,_
   $$\|\nabla_{z_s} \rho_{\varepsilon, r}(h_s)\|_1 \;\le\; \frac{2(1+\lambda)}{1-\alpha}(2 h_s + \varepsilon^2)^{-(2-r)/2}, \qquad \|\nabla_{z_s} \rho_{\varepsilon, r}(h_s)\|_2 \;\le\; \frac{\sqrt{2}(1+\lambda)}{1-\alpha}(2 h_s + \varepsilon^2)^{-(2-r)/2}. \tag{11}$$
   _At $r=1$, logit gradients vanish as $O(h_s^{-1/2})$ as $h_s \to \infty$ and remain globally self-bounded ($\|\nabla_z \sqrt{2h}\|_2 \le \sqrt{\frac{1+\lambda}{2(1-\alpha)}}$) even as $\varepsilon \to 0$. Scope: parameter gradients remain modulated by $\|J_s^\top\|$, and when other tokens retain support, a missed coordinate's inner gradient scales as $O(p_v^\alpha)$ (slower decay than RKL's $O(p_v)$, weaker than FKL's $O(1)$)._

**Theorem 3 (Fixed-State Shared-Parameter Outer Descent and Landscape).** _Under Assumptions 1–2, define the fixed-state robust teacher risk $F_\rho(\theta) = \frac{1}{N}\sum_{s \in \mathcal{S}_m} \rho_{\varepsilon, r}(B_\alpha(p_{\theta,s}, q_s))$. For **any** differentiable nonlinear shared-parameter network $\theta$:_

1. _**Majorization outer descent**: Whenever inner optimization yields $\mathcal{L}_{\alpha, r}(\theta_{m+1}; \theta_m) \le \mathcal{L}_{\alpha, r}(\theta_m; \theta_m)$, we have $F_\rho(\theta_{m+1}) \le F_\rho(\theta_m)$, with equality iff $p_{\theta_{m+1},s} = p_{\theta_m,s}$ for all $s \in \mathcal{S}_m$._
2. _**Simplex quasiconvexity vs. logit non-quasiconvexity**: Each row objective $\rho_{\varepsilon, r}(h(p))$ is quasiconvex on $\Delta_V$ with no spurious interior logit minima for independently optimized rows (though $\rho_{\varepsilon, r}(h(p(z)))$ is **not** quasiconvex in raw logits $z$; counterexample in Appendix A.4)._
3. _**Refreshed-visitation scope**: Refreshing outer rollouts from $d_m$ to $d_{m+1}$ satisfies $\mathbb{E}_{d_{m+1}}[f_{m+1}] = \mathbb{E}_{d_m}[f_{m+1}] + \langle d_{m+1} - d_m, f_{m+1} \rangle$, introducing the standard occupancy-shift remainder bounded by $\operatorname{span}(f_{m+1})\,\mathrm{TV}(d_{m+1}, d_m)$ when bounded._

**Theorem 4 (Vocabulary-Cardinality Consistency vs. Uniform Logit-Space Failure).** _`RProx-Bhatt` / `RProx-Rényi` is strictly invariant to zero-mass vocabulary augmentation $(p,0), (q,0), (a,0)$ and any common proportional event refinement $p'_{ij}=p_i r_{j|i}, q'_{ij}=q_i r_{j|i}, a'_{ij}=a_i r_{j|i}$. By contrast, for any uniform centered logit-space proximal objective $\frac{1}{r}(\|C(z - z_{\rm old}) + \eta\delta\|_2^2 + \varepsilon^2)^{r/2}$ partitioned into active tokens $A$ and dead tokens $B$, the residual energy ratio satisfies $E_B / E_A = \frac{|B|}{|A|} \frac{\sigma_B^2}{\rho_A^2}$, so dead-token RMS drift of just $1.54\%$ of active RMS dominates at $|A|=36, |B|=151{,}900$._

---

## 6. Large-Scale Multi-Pair Experiments

> **Experimental Principle**: Every primary result and causal ablation is a **formal, full-scale end-to-end LLM training run on 8×H800 GPUs** structured around a lean, non-redundant **P0 → P1 → P2** experimental matrix where every baseline tests one distinct competing hypothesis. Token-level distribution audits and concrete problem case studies (Section 6.5) run directly on checkpoints saved from these formal runs to verify the motivation mechanisms at individual token granularity.

### 6.1 Research Questions

- **RQ1 (Main Performance, Mode Coverage, and Multi-Pair Generalization)**: Across three clean full-scale pairs spanning math (`1.7B ← 4B`), cross-domain code (`1.5B ← DeepCoder`), and scale-up (`4B ← 32B`), does `RProx-Bhatt` consistently outperform standard KL, proximal mirror descent (`Prox-RKL`), direction-only distillation (`BinaryOPD / Full-TV`), and proximal target capping (`TOP-D` / row clipping) on both `Avg@k` and `Pass@k`?
- **RQ2 (Rollout-Reuse Compute Pareto Frontier)**: Across $K \in \{1, 4, 16\}$ under matched **8×H800 GPU-hours** and **fresh rollout budgets**, does `RProx-Bhatt` expand the quality-per-compute frontier?
- **RQ3 (Surgical Causal Ablations)**: Under full-scale `K=16` training, are _both_ symmetric Bhattacharyya geometry and _coupled_ square-root anchoring necessary (testing `RProx-Bhatt` vs. linear `Prox-Bhatt`, `Hybrid / Decoupled`, and `RProx-FKL`)?
- **RQ4 (Out-of-Domain Transfer and Capability Retention)**: After math or code distillation, does `RProx-Bhatt` avoid collateral regression on `GPQA-Diamond`, `LCBv5`, `IFEval`, and `MATH-500`?
- **RQ5 (Quantitative & Token-Level Motivation Verification)**: On saved formal checkpoints across `Full-RKL`, `Full-FKL`, `Prox-RKL`, `Full-TV (BinaryOPD)`, `TOP-D`, and `RProx-Bhatt`, do held-out cohort metrics and concrete problem-level token probability trajectories confirm aligned-token drift, missed-mode stalling, BinaryOPD bang-bang oscillation, and TOP-D tail spreading?

### 6.2 Multi-Pair Portfolio and Evaluation Protocol

| ID     | Priority / Role                     | Student ← Teacher                               | Vocab / Lineage       | Training Corpus (Contamination-Free)                                | Primary & OOD Evaluation                                                                      |
| ------ | ----------------------------------- | ----------------------------------------------- | --------------------- | ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| **P1** | Primary Math & Ablation Anchor      | `Qwen3-1.7B ← Qwen3-4B-Instruct-2507`           | 151,936 / Qwen3       | Cleaned deduped DAPO-Math (`16,919` unique prompts; 0 test overlap) | **Math**: `MATH-500`, `AMC23`, `AIME24`, `AIME25`; **OOD**: `LCBv5`, `GPQA-Diamond`, `IFEval` |
| **P2** | Scale-Up Confirmation (32B Teacher) | `Qwen3-4B ← Qwen3-32B`                          | 151,936 / Qwen3       | Same cleaned DAPO-Math (`16,919` prompts)                           | Same Math + OOD suite                                                                         |
| **P3** | Cross-Domain Code & R1 Lineage      | `R1-Distill-Qwen-1.5B ← DeepCoder-1.5B-Preview` | 152,064 / DeepSeek-R1 | Prepared DeepCoder corpus (`6,400` prompts)                         | **Code**: `LCBv5` (279); **Retention**: `MATH-500`, `IFEval`                                  |

**Evaluation & Budget Protocol.** Math benchmarks report both `Avg@k` and `Pass@k` (`MATH-500`: $k=4$; `AMC23`, `AIME24`, `AIME25`: $k=16$; temperature `1.0`, top-p `0.95`, response cap `24,576`). `LCBv5` (279), `GPQA-Diamond` (198), and `IFEval` (541) use deterministic verifiers. All methods share identical prompt ordering, rollout engine, response cap, AdamW settings, global token normalization, gradient clipping, outer-boundary held-out dual-KL (`RKL` and `FKL`), and full unpadded rollout archives. Execution proceeds in three focused stages: **P0** (5-outer `K=16` `u80` full 7-domain + token-level motivation audit on P1), **P1** (20-outer `u320` main table + $K\in\{1,4,16\}$ compute frontier on P1 for the core methods), and **P2** (top-4 generalization confirmation on P3 Code and P2 Scale-Up).

### 6.3 Core Baselines and Main Results (RQ1)

Each baseline maps to one distinct competing hypothesis—eliminating redundant legacy divergences:

1. **`Full-RKL`** & **`Full-FKL`**: Unanchored standard full-vocabulary OPD baselines (mode-seeking vs. mode-covering).
2. **`MirrorOPD / Prox-RKL`**: Standard linear proximal mirror descent ($\mathrm{RKL}(p\|q) + \lambda\mathrm{RKL}(p\|a_m)$).
3. **`Full-TV` (`BinaryOPD`)**: Direction-only equal-vote baseline (tests whether magnitude and anchor are unnecessary).
4. **`TOP-D-full`** _(arithmetic proximal target $m=(1-\eta)a_m+\eta q$, plus optional `Prox-RKL + Row Clip`)_: Pure ceiling-capping rival (tests whether capping teacher target/gradient alone matches `RProx-Bhatt`).
5. **`RProx-FKL`**: Strongest falsification control (coupled square root on FKL; tests whether symmetric Bhattacharyya geometry is needed).

**Table 2: Lean Core Baseline Comparison on Pair P1 (`Qwen3-1.7B ← Qwen3-4B-Instruct-2507`, 8×H800, `K=16`; 5-Outer Pilot `u80` & 20-Outer Main `u320`).**

| Method                       | Rival Hypothesis Tested            | MATH-500 (`Avg@4 / Pass@4`) | AMC23 (`Avg@16`) | AIME24 (`Avg@16`) | AIME25 (`Avg@16`) | LCBv5 / GPQA / IFEval |   Held-out RKL (init/teach) |   Held-out FKL (init/teach) |
| ---------------------------- | ---------------------------------- | --------------------------: | ---------------: | ----------------: | ----------------: | --------------------: | --------------------------: | --------------------------: |
| Initial `Qwen3-1.7B` (`u0`)  | Base student _(verified)_          |            73.00 / `[PEND]` |            44.06 |             15.62 |          `[PEND]` |              `[PEND]` |             0.3880 / 0.4053 |             0.3832 / 0.2644 |
| Teacher `Qwen3-4B-Inst-2507` | Teacher ceiling _(verified)_       |            93.85 / `[PEND]` |            93.28 |             59.58 |          `[PEND]` |              `[PEND]` |                       0 / 0 |                       0 / 0 |
| Full-RKL (`K=16`)            | Unanchored mode-seeking            |          `[PENDING 8×H800]` |         `[PEND]` |          `[PEND]` |          `[PEND]` |              `[PEND]` |                    `[PEND]` |                    `[PEND]` |
| Full-FKL (`K=16`)            | Unanchored mode-covering           |          `[PENDING 8×H800]` |         `[PEND]` |          `[PEND]` |          `[PEND]` |              `[PEND]` |                    `[PEND]` |                    `[PEND]` |
| MirrorOPD / Prox-RKL         | Linear KL mirror descent           |          `[PENDING 8×H800]` |         `[PEND]` |          `[PEND]` |          `[PEND]` |              `[PEND]` |                    `[PEND]` |                    `[PEND]` |
| Full-TV (`BinaryOPD`)        | Direction-only equal vote          |          `[PENDING 8×H800]` |         `[PEND]` |          `[PEND]` |          `[PEND]` |              `[PEND]` |     0.3053 / 0.3693 _(u80)_ |     0.2849 / 0.2512 _(u80)_ |
| TOP-D-full (`κ=1, η=0.5`)    | Arithmetic target capping          |          `[PENDING 8×H800]` |         `[PEND]` |          `[PEND]` |          `[PEND]` |              `[PEND]` |                    `[PEND]` |                    `[PEND]` |
| RProx-FKL                    | Coupled sqrt without Bhatt         |          `[PENDING 8×H800]` |         `[PEND]` |          `[PEND]` |          `[PEND]` |              `[PEND]` |                    `[PEND]` |                    `[PEND]` |
| **`RProx-Bhatt` (Ours)**     | **Symmetric Bhatt + coupled sqrt** |      **`[PENDING 8×H800]`** |     **`[PEND]`** |      **`[PEND]`** |      **`[PEND]`** |          **`[PEND]`** | **0.2979 / 0.3673 _(u80)_** | **0.2500 / 0.2251 _(u80)_** |

**Table 3: Top-4 Cross-Domain & Scale-Up Generalization (Pairs P3 & P2, 8×H800, 20 Outer, `K=16`).**

| Method (Top-4 Core)                                 | P3 Code: `R1-1.5B ← DeepCoder-1.5B` (`LCBv5` / `MATH-500` / `IFEval`) | P2 Scale-Up: `Qwen3-4B ← 32B` (Math Macro / `Pass@k` / OOD) |
| --------------------------------------------------- | --------------------------------------------------------------------: | ----------------------------------------------------------: |
| Student (`u0`) / Teacher                            |                                                           `[PENDING]` |                                                 `[PENDING]` |
| Full-RKL (`K=16`)                                   |                                                    `[PENDING 8×H800]` |                                          `[PENDING 8×H800]` |
| MirrorOPD / Prox-RKL                                |                                                    `[PENDING 8×H800]` |                                          `[PENDING 8×H800]` |
| Strongest Ceiling/Sign Rival (`Full-TV` or `TOP-D`) |                                                    `[PENDING 8×H800]` |                                          `[PENDING 8×H800]` |
| **`RProx-Bhatt` (Ours)**                            |                                                **`[PENDING 8×H800]`** |                                      **`[PENDING 8×H800]`** |

### 6.4 Surgical Causal Ablations (RQ3)

Rather than an unfocused grid, Table 4 isolates the **three decisive causal questions** on P1 under identical `K=16` training: (1) does removing the square root (`Prox-Bhatt`, $r=2$) degrade performance; (2) should the proximal anchor sit inside (`RProx-Bhatt`) or outside (`Hybrid / Decoupled`, $\sqrt{2B_q+\varepsilon^2}+\lambda B_a$) the square root (Remark 2); and (3) does replacing symmetric Bhattacharyya with FKL inside the same coupled square root (`RProx-FKL`) still suffer aligned-token degradation? Conditional follow-ups (`α=0.25`, exact single-target midpoint $\rho_\varepsilon(B(p, p_s^*))$, or calibrated Huber) are triggered strictly if the P0 diagnostic indicates missed-mode under-recovery or origin-scale confounding.

**Table 4: Surgical Causal Decomposition on Pair P1 (8×H800, `K=16`).**

| Variant                                  | Inner Divergence      | Outer Aggregation                                        | Causal Question Isolated        | Math Macro / OOD / Dual-KL |
| ---------------------------------------- | --------------------- | -------------------------------------------------------- | ------------------------------- | -------------------------: |
| `Prox-Bhatt` ($r=2$)                     | Bhattacharyya $B$     | Linear mean $B_q + \lambda B_a$                          | Is the square root necessary?   |         `[PENDING 8×H800]` |
| `Hybrid-RProx-Bhatt` (`rprox_decoupled`) | Bhattacharyya $B$     | $\sqrt{2B_q+\varepsilon^2} + \lambda B_a$                | Anchor inside vs. outside sqrt? |         `[PENDING 8×H800]` |
| `RProx-FKL`                              | Forward KL            | Coupled $\sqrt{2F_q + 2\lambda F_a + \varepsilon^2}$     | Is symmetric $B$ necessary?     |         `[PENDING 8×H800]` |
| **`RProx-Bhatt` (Ours)**                 | **Bhattacharyya $B$** | **Coupled $\sqrt{2B_q + 2\lambda B_a + \varepsilon^2}$** | **Full coupled mechanism**      |     **`[PENDING 8×H800]`** |

### 6.5 Compute Frontier, OOD Retention, and Token-Level Motivation Case Studies (RQ2, RQ4, RQ5)

1. **Rollout-Reuse Compute Frontier (RQ2)**: Across $K \in \{1, 4, 16\}$ on P1, compare the top-4 methods under matched cumulative 8×H800 GPU-hours and fresh rollout counts.
2. **Out-of-Domain Retention (RQ4)**: Evaluate math-trained checkpoints on `LCBv5`, `GPQA-Diamond`, and `IFEval`, and code-trained P3 on `MATH-500` and `IFEval`.
3. **Quantitative Cohort & Concrete Token-Level Case Studies (RQ5)**: Directly on saved `u80` (and outer-step `u16–u80`) checkpoints of `Full-RKL`, `Full-FKL`, `Prox-RKL`, `Full-TV (BinaryOPD)`, `TOP-D`, and `RProx-Bhatt`, we quantify: (i) aligned-token collateral drift (`initial TV < 0.01`); (ii) missed-mode cohort survival (`p_0(v^*) < 0.01, q(v^*) > 0.3`); (iii) cross-outer sign flips and overshoots (`u16→u80`, isolating BinaryOPD bang-bang chattering); and (iv) concrete problem-and-token probability trajectories showing exactly how individual reasoning, missed-mode, and formatting tokens evolve under each objective.

---

## 7. Conclusion and Limitations

We derived **Robust Proximal Bhattacharyya Distillation (`RProx-Bhatt`)** from first principles to resolve the core optimization trade-off of high-reuse full-vocabulary on-policy distillation under standard first-order optimizers (AdamW). By combining the symmetric log-overlap Bhattacharyya divergence $B = -4\log C$—which preserves output-simplex Fisher–Rao geometry and $O(1)$ low-overlap Euclidean logit gradients without parameter-space NGD—with a coupled Charbonnier square-root proximal sum, `RProx-Bhatt` achieves unique spherical-geodesic proximal targets, automatic aligned-selective Fisher pullback curvature, unconditional fixed-state outer descent, and exact two-pass vocabulary streaming.

**Limitations.** First, Theorem 3 governs fixed-state proximal surrogates; refreshing rollouts introduces a state-visitation remainder bounded by total variation shift. Second, coupled `RProx-Bhatt` attenuates both teacher and anchor gradients at very large drift and applies a $1/\varepsilon$ origin multiplier relative to linear $h$; our orthogonal ablation explicitly benchmarks it against the Hybrid linear-anchor variant, exact midpoint distillation, and scale-calibrated Huber controls. Third, `RProx-Bhatt` bounds logit gradients rather than Jacobian-multiplied parameter gradients, and at $\alpha=0.5$ its missed-mode gradient still decays as $O(p_v^{1/2})$ when other tokens retain mass. Fourth, full-scale multi-pair 8×H800 tables in Section 6 remain staged behind our active 5-outer pilot and 20-/60-outer confirmation runs; final empirical conclusions will be bound strictly to completed H800 measurements.

---

## Impact Statement

This paper presents foundational algorithmic and theoretical work aimed at improving the computational efficiency and optimization stability of full-vocabulary on-policy distillation for language models. Reducing autoregressive rollout requirements during post-training can lower GPU energy consumption and make compact reasoning models more accessible. Because distillation transfers capabilities from a teacher model to a smaller student, any biases or safety limitations present in the teacher or training prompts may also be inherited, and standard safety alignment and evaluation remain necessary before deployment.

---

## References

- Agarwal, R., Vieillard, N., Zhou, Y., Stanczyk, P., Garea, S. R., Geist, M., & Bachem, O. (2024). On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. _ICLR_.
- Bhattacharyya, A. (1943). On a measure of divergence between two statistical populations defined by their probability distributions. _Bulletin of the Calcutta Mathematical Society_, 35, 99–109.
- Charbonnier, P., Blanc-Féraud, L., Aubert, G., & Barlaud, M. (1994). Two deterministic half-quadratic regularization algorithms for computed imaging. _ICIP_.
- Cichocki, A., & Amari, S. (2010). Families of Alpha- Beta- and Gamma-Divergences: Flexible and Robust Measures of Similarities. _Entropy_, 12(6), 1532–1568.
- Fletcher, P. T., Venkatasubramanian, S., & Joshi, S. (2009). The geometric median on Riemannian manifolds with application to robust atlas estimation. _NeuroImage_, 45(1), S143–S152.
- Gu, Y., Dong, L., Wei, F., & Huang, M. (2024). MiniLLM: Knowledge Distillation of Large Language Models. _ICLR_.
- Huber, P. J. (1964). Robust Estimation of a Location Parameter. _Annals of Mathematical Statistics_, 35(1), 73–101.
- Jukić, J., & Titov, I. (2026). Geometric Self-Distillation for Reasoning Generalization (GeoSD). _arXiv:2607.06855_.
- Ko, J., Kim, S., Chen, T., & Yun, S.-Y. (2024). DistiLLM: Towards Streamlined Distillation for Large Language Models. _ICML_.
- Ko, J., et al. (2025). DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs. _arXiv_.
- Lascu, R.-A., Šiška, D., & Szpruch, Ł. (2025). PPO in the Fisher-Rao Geometry. _arXiv:2506.03757_.
- Lin, et al. (2026). BinaryOPD: Directional Rewards for On-Policy Distillation. _arXiv:2609.33791_.
- Nielsen, F., & Boltz, S. (2011). The Burbea-Rao and Bhattacharyya Centroids. _IEEE Transactions on Information Theory_, 57(8), 5455–5466.
- Rao, C. R. (1945). Information and the accuracy attainable in the estimation of statistical parameters. _Bulletin of the Calcutta Mathematical Society_, 37, 81–91.
- Rockafellar, R. T. (1976). Monotone Operators and the Proximal Point Algorithm. _SIAM Journal on Control and Optimization_, 14(5), 877–898.
- Schulman, J., Levine, S., Abbeel, P., Jordan, M., & Moritz, P. (2015). Trust Region Policy Optimization. _ICML_.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. _arXiv:1707.06347_.
- Song, Y., & Dhariwal, P. (2024). Improved Techniques for Training Consistency Models. _ICLR_.
- Sun, et al. (2026). SR-OPSD: Self-Referenced On-Policy Self-Distillation. _arXiv:2608.09745_.
- Teboulle, M. (1992). Entropic Proximal Mappings with Applications to Nonlinear Programming. _Mathematics of Operations Research_, 17(3), 670–690.
- Tomar, M., Shani, L., Efroni, Y., & Ghavamzadeh, M. (2020). Mirror Descent Policy Optimization. _ICLR 2022_ (_arXiv:2005.09814_).
- Wang, G., Yang, Z., Wang, Z., Wang, S., Xu, Q., & Huang, Q. (2025). ABKD: Pursuing a Proper Allocation of the Probability Mass in Knowledge Distillation via $\alpha$-$\beta$-Divergence. _ICML (Oral)_.
- Weiszfeld, E. (1937). Sur le point pour lequel la somme des distances de $n$ points donnés est minimum. _Tohoku Mathematical Journal_, 43, 355–386.
- Wen, Y., Li, Z., Du, W., & Mou, L. (2023). $f$-Divergence Minimization for Sequence-Level Knowledge Distillation. _ACL_.
- Wu, et al. (2025). Adaptive Kullback-Leibler Divergence for Knowledge Distillation (AKL). _ICLR_.
- Xie, et al. (2026). TOP-D: Proximal Arithmetic Target On-Policy Distillation. _arXiv_.
- Xu, et al. (2026). Policy Mirror Descent with Mean-Reward Log-Partition Approximation (PMD-mean). _arXiv:2602.05933_.

---

## Appendix A: Complete Step-by-Step Proofs

### A.1 Proof of Proposition 1 (Logit Geometry and Low-Overlap Dual-Norm Dichotomy)

Write $C_{\mathrm{lse}}(z) = \operatorname{LSE}(z) = \log\sum_v e^{z_v}$ and $T_t(z) = \operatorname{LSE}(\alpha z + (1-\alpha)\log t)$ (with $-\infty$ where $t_v = 0$). Since $p_v = e^{z_v - C_{\mathrm{lse}}(z)}$, we have $\log Z_\alpha(p,t) = T_t(z) - \alpha C_{\mathrm{lse}}(z)$, hence
$$B_\alpha(p(z), t) = \frac{\alpha C_{\mathrm{lse}}(z) - T_t(z)}{\alpha(1-\alpha)}.$$
Using $\nabla_z C_{\mathrm{lse}}(z) = p$ and $\nabla_z T_t(z) = \alpha m_t$ where $m_{t,v} = \exp(\alpha z_v + (1-\alpha)\log t_v - T_t(z)) = p_v^\alpha t_v^{1-\alpha}/Z_\alpha(p,t)$, we obtain $\nabla_z B_\alpha(p,t) = \frac{1}{1-\alpha}(p - m_t)$. Differentiating once more using $\nabla_z p = S(p)$ and $\nabla_z m_t = \alpha S(m_t)$ gives $\nabla_z^2 B_\alpha(p,t) = \frac{1}{1-\alpha}(S(p) - \alpha S(m_t))$.

For any $u,v \in \Delta_V$, $\|u-v\|_1 \le 2$ and $\|u-v\|_2^2 = \|u\|_2^2 + \|v\|_2^2 - 2u^\top v \le 2$, establishing parts 1–2 (since $m_t = t$ at $p=t$). Since $0 \preceq S(u) \preceq \frac{1}{2}I$ on $\Delta_V$, $-\frac{\alpha}{2(1-\alpha)}I \preceq \nabla_z^2 B_\alpha \preceq \frac{1}{2(1-\alpha)}I$. At $\alpha=1/2$, $p=(0.99,0.01)$, $t=(0.01,0.99)$, $m_t=(1/2,1/2)$, yielding Hessian eigenvalues $\{0, -0.4604\}$ (part 3).

For part 4, let $C = Z_{1/2}(p,t) = \sum_v \sqrt{p_v t_v}$. Since $\nabla_z \log C = \frac{1}{2}(m_t - p)$, we have $\nabla_z C = \frac{1}{2} C (m_t - p)$ and $\nabla_z f(C) = \frac{1}{2} C f'(C)(m_t - p)$. For any zero-sum covector $g = \gamma(m_t - p)$ with interior $p \in \Delta_V^\circ$, the pseudoinverse $S(p)^+$ acts on zero-sum vectors via $g^\top S(p)^+ g = \sum_v g_v^2 / p_v$, giving
$$\|\nabla_z f(C)\|_{F^+}^2 = \frac{1}{4} C^2 f'(C)^2 \sum_{v=1}^{V} \frac{(m_{t,v} - p_v)^2}{p_v} = \frac{1}{4} C^2 f'(C)^2 \left(\sum_{v=1}^{V} \frac{p_v t_v / C^2}{p_v} - 1\right) = \frac{1}{4} f'(C)^2 (1 - C^2),$$
so $\|\nabla_z f(C)\|_{F^+} = \frac{1}{2}|f'(C)|\sqrt{1 - C^2}$. Substituting $f(C)=2(1-C)$ ($|f'|=2$), $f(C)=2\arccos C$ ($|f'|=2/\sqrt{1-C^2}$), and $f(C)=-4\log C$ ($|f'|=4/C$) proves the dual-norm dichotomy. $\square$

### A.2 Proof of Theorem 1 (Exact Probability-Space Proximal Target)

Let $U = \operatorname{supp}(q) \cup \operatorname{supp}(a)$. Since $\frac{1}{2}(q+a)$ has finite $h$, compactness of $\Delta_V$ and lower semicontinuity guarantee a finite minimizer $p^+$.

1. **Support equals $U$.** If $p(U) = b < 1$, renormalizing $\bar{p}_i = p_i / b$ ($i \in U$) multiplies both $Z_\alpha(p,q)$ and $Z_\alpha(p,a)$ by $b^{-\alpha}$, strictly decreasing $h$ by $\frac{1+\lambda}{1-\alpha}\log b < 0$; hence $p^+(U)=1$. Conversely, if $p_i = 0$ for some $i \in U$, moving mass $t > 0$ onto $i$ via $p(t) = (1-t)p + t e_i$ increases at least one affinity by $\Omega(t^\alpha)$ while shrinking existing terms by $(1-t)^\alpha = 1 - O(t)$; since $t^\alpha/t \to \infty$ as $t \downarrow 0$, $p_i^+ > 0$ for all $i \in U$.
2. **Strict convexity and uniqueness on $\operatorname{relint}(\Delta_U)$.** Writing $b_i = t_i^{1-\alpha}$ and $Z = \sum_i b_i p_i^\alpha$, differentiating $B_\alpha(p,t) = -\frac{1}{\alpha(1-\alpha)}\log Z$ twice in $p$ gives
   $$\nabla_p^2 B_\alpha(p,t) = \operatorname{diag}\!\left(\frac{b_i p_i^{\alpha-2}}{Z}\right) + \frac{\alpha}{(1-\alpha)Z^2} u u^\top \succeq 0, \qquad u_i = b_i p_i^{\alpha-1}.$$
   Summing teacher and anchor terms makes every diagonal entry strictly positive on $U$, proving strict convexity and a unique minimizer $p^+$. Strict monotonicity of $\rho_{\varepsilon, r}$ preserves the exact same global minimizer.
3. **KKT equation and missed-mode positivity.** Maximizing $\log Z_q + \lambda \log Z_a$ on $\Delta_U$ yields $\frac{\alpha q_i^{1-\alpha} p_i^{\alpha-1}}{Z_q} + \lambda \frac{\alpha a_i^{1-\alpha} p_i^{\alpha-1}}{Z_a} = \mu$. Multiplying by $p_i$ and summing over $i \in U$ gives $\mu = \alpha(1+\lambda)$, yielding (8). When $a_i = 0 < q_i$, solving immediately gives $p_i^+ = q_i / ((1+\lambda)Z_q)^{1/(1-\alpha)} > 0$. When $\operatorname{supp}(a) \cap \operatorname{supp}(q) = \emptyset$, summing over $\operatorname{supp}(q)$ yields $p^+(\operatorname{supp}(q)) = ((1+\lambda)Z_q)^{-1/(1-\alpha)}$ and $Z_q = (p^+(\operatorname{supp}(q)))^\alpha$, whence $p^+(\operatorname{supp}(q)) = \frac{1}{1+\lambda}$ and $p^+ = \frac{q+\lambda a}{1+\lambda}$.
4. **Closed form at $\alpha = 1/2$.** Setting $x_i = \sqrt{p_i}, u_i = \sqrt{q_i}, v_i = \sqrt{a_i}, c = u^\top v$, spherical stationarity gives $\frac{u}{u^\top x} + \lambda\frac{v}{v^\top x} = (1+\lambda)x$, so $x \propto v + k u$ with $k = \frac{v^\top x}{\lambda u^\top x} > 0$. Substituting $x = t(v+ku)$ yields $k = \tau\frac{1+kc}{c+k}$ ($\tau = \lambda^{-1}$), i.e., $k^2 + c(1-\tau)k - \tau = 0$, whose positive root gives (9) (computed via $k = 2\tau/(D-d)$ when $d = c(\tau-1) < 0, D = \operatorname{hypot}(d, 2\sqrt{\tau})$). Writing $u^\top x = \cos\phi$ and $v^\top x = \cos(\Theta-\phi)$, stationarity gives $\sin\phi / \cos\phi = \lambda\sin(\Theta-\phi)/\cos(\Theta-\phi)$, i.e., $\tan\phi = \lambda\tan(\Theta-\phi)$; at $\lambda=1$, $\phi = \Theta/2$ (exact geodesic midpoint). $\square$

### A.3 Proof of Theorem 2 (Emergent Fisher Pullback & Outlier Bound)

At $p = a$, $B_\alpha(p,a) = 0$, $\nabla_z B_\alpha(p,a) = 0$, and $\nabla_z^2 B_\alpha(p,a) = S(a)$. Differentiating $\rho_{\varepsilon, r}(h(p(z)))$ twice at $p=a$ gives $\nabla_z^2 \rho_{\varepsilon, r}(h) = w(d)(\nabla_z^2 B_\alpha(a,q) + \lambda S(a)) + \rho_{\varepsilon, r}''(d) gg^\top$, isolating $\Delta H_{\mathrm{anchor}, s} = \lambda w(d_s) S(a_{m,s})$. Pulling back via $z_s(\theta)$, the chain rule gives $\nabla_\theta^2 B_\alpha(p_{\theta,s}, a_{m,s})|_{p=a} = J_s^\top S(a_{m,s}) J_s + \sum_v (\nabla_z B_\alpha)_v \nabla_\theta^2 z_{s,v} = J_s^\top S(a_{m,s}) J_s$, proving the exact parameter-space Fisher pullback increment without NGD. Dividing $\kappa(d_A)$ by $\kappa(d_H)$ yields (10). Combining Proposition 1's bounds with $w(h) = (2h+\varepsilon^2)^{-(2-r)/2}$ gives (11). For $\varepsilon=0, r=1$, $\nabla_z^2 h \preceq \frac{1+\lambda}{2(1-\alpha)} I$ and $h \ge 0$ imply by the descent lemma $\|\nabla_z h\|_2^2 \le \frac{1+\lambda}{1-\alpha} h$, so $\|\nabla_z \sqrt{2h}\|_2 = \frac{\|\nabla_z h\|_2}{\sqrt{2h}} \le \sqrt{\frac{1+\lambda}{2(1-\alpha)}}$. $\square$

### A.4 Proof of Theorem 3 (Fixed-State Outer Descent & Landscape)

Since $B_\alpha(p, a) \ge 0$ (equality iff $p=a$) and $\rho_{\varepsilon, r}$ is strictly increasing, $F_\rho(\theta) \le \mathcal{L}_{\alpha, r}(\theta; \theta_m)$ for all $\theta$ with equality at $\theta = \theta_m$. Hence $\mathcal{L}_{\alpha, r}(\theta_{m+1};\theta_m) \le \mathcal{L}_{\alpha, r}(\theta_m;\theta_m)$ implies
$$F_\rho(\theta_m) - F_\rho(\theta_{m+1}) = \big(\mathcal{L}(\theta_m;\theta_m) - \mathcal{L}(\theta_{m+1};\theta_m)\big) + \frac{1}{N}\sum_{s} \big[\rho_{\varepsilon, r}(b_s + \lambda d_s) - \rho_{\varepsilon, r}(b_s)\big] \ge 0,$$
vanishing iff $d_s = B_\alpha(p_{\theta_{m+1},s}, a_{m,s}) = 0$ for all $s$. In $\Delta_V$, sublevel sets $\{p : \rho_{\varepsilon, r}(h(p)) \le c\} = \{p : h(p) \le \rho_{\varepsilon, r}^{-1}(c)\}$ are convex by convexity of $h$. Non-quasiconvexity in raw logits is witnessed at $\alpha=1/2, a=q=(1/2,1/2,0), z_A=(0,-20,-5), z_B=(-20,0,-5)$, where $B(z_A,q)=B(z_B,q)=1.3995$ but $B(\frac{z_A+z_B}{2}, q)=8.6405$ (preserved when replacing $0$ by $10^{-8}$). Expanding $\mathbb{E}_{d_{m+1}}[f_{m+1}] - \mathbb{E}_{d_m}[f_{m+1}] = \langle d_{m+1}-d_m, f_{m+1}\rangle$ and applying Hölder gives the refreshed-state remainder. $\square$

### A.5 Proof of Theorem 4 (Vocabulary-Cardinality Consistency)

Zero-mass augmentation adds $0^\alpha 0^{1-\alpha} = 0$ to $Z_\alpha$. Under common proportional refinement $p'_{ij}=p_i r_{j|i}, q'_{ij}=q_i r_{j|i}, a'_{ij}=a_i r_{j|i}$ ($\sum_j r_{j|i} = 1$), $\sum_j (p_i r_{j|i})^\alpha (q_i r_{j|i})^{1-\alpha} = p_i^\alpha q_i^{1-\alpha}$, leaving $Z_\alpha$, $h$, and $\rho_{\varepsilon, r}(h)$ strictly invariant. For centered logit residuals partitioned into $A \cup B$, $E_B/E_A = (|B|\sigma_B^2)/(|A|\rho_A^2)$ is immediate. $\square$

---

## Appendix B: Verified FP64 Numerical Audits and Candidate Design Comparisons

All theoretical identities, low-overlap dual-norm contrasts, and real-Qwen 151,936-vocabulary diagnostics have been independently verified in FP64:

1. **Theorem & Kernel Verification**: 400 random geometry checks (`max grad err 4.00e-15`, `max Hessian err 2.78e-15`); 303 spherical closed-form proximal checks (`max prob err 3.4e-16`, stationarity `1.4e-15`); 100 FP64 dense PyTorch autograd checks across linear, coupled, two-root, hybrid, calibrated pseudo-Huber, Cauchy, and overlap losses (`max err 1.4e-15`); two-pass streaming vs. dense NumPy at $V=151{,}936$ (`logit grad 2.26e-17`, `head grad 3.12e-17`); 9/9 H800 BF16 exact-equality (`p==a`) stability checks passed.
2. **Low-Overlap Dual-Norm Audit (Mirrored Binary $p=(x,1-x), t=(1-x,x)$; Euclidean Logit Norm / Intrinsic Fisher Norm)**:
    - At $C = 10^{-6}$: Squared Hellinger $2(1-C)$ gives `7.07e-7 / 1.000`; exact Fisher–Rao $2\arccos C$ gives `7.07e-7 / 1.000`; linear Bhattacharyya $-4\log C$ gives **`1.414 / 2.00e6`**; coupled `RProx-Bhatt` ($\varepsilon=0.1$) gives **`0.135 / 1.90e5`**.
3. **Four-Regime Coupled vs. Hybrid Audit ($\lambda=1, \varepsilon=0.1$; Euclidean $\ell_2$ logit norm)**:
    - Outer-start ($p=a$): Coupled, Two-Root, and Hybrid have identical first-step gradients (`0.139` aligned, `0.718` moderate, `0.455` disjoint missed mode).
    - Late anchor drift (`p=.99, q=.98, a=.01`, $(B_q, B_a)=(0.0035, 6.458)$): Coupled `RProx-Bhatt` yields `0.389` vs. Hybrid (`rprox_decoupled`) `1.476` (3.8× stronger anchor restoring pull).
4. **Missed-Mode Inner Divergence Audit ($p_1=10^{-4}, q_1=0.8$, $\partial D/\partial z_1$)**:
    - `FKL`: `-0.7999`; `Rényi (α=0.25)`: **`-0.2939`**; `Bhattacharyya (α=0.5)`: `-0.0390`; `Rényi (α=0.75)`: `-0.00525`; `RKL`: `-0.00106`; `Skew-KL`: `-0.00088`; `JSD`: `-0.00044`.
5. **Real 151,936-Vocab Qwen Diagnostics**: Across `initial`, `rkl-u960`, and `fkl-u960` (960 positions each, 17 strictly integrable divergences, worst FD error `1.77e-9`), `Sqrt-Rényi (α=0.5)` ranks #1 in TV reduction on all three states (`55.2% / 62.2% / 72.5%`), reduces `max/median` norm concentration by `65×–91×`, and reduces `top-10%` norm share by `−23.1 pp` (`72.3% → 49.2%`).
