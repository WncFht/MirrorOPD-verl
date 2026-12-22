# Paper 2 论文蓝图与正文/附录文稿：Rollout Reuse, Momentum, and Compute Allocation in On-Policy Distillation

本文档为 **MirrorOPD Paper 2** 的论文蓝图、正文与附录文稿（含中英双语 Abstract、Introduction、五大核心定理、自适应调度算法与数学证明）。全文聚焦 **无 token 级重要性采样（importance sampling, IS）的全词表在策略蒸馏（full-vocabulary on-policy distillation, OPD）** 设定，参照 [writing.md](../writing.md) 组织叙事结构，并将精确线性模型定理（Exact）、条件安全与非线性推广（Conditional）以及历史实证与待执行判别实验（Empirical）区分为三个独立证据层级。

---

## 一、论文定位与核心主线

### 1.1 标题与科学问题

**主标题**：

> **Rollout Reuse and Momentum in On-Policy Distillation: Dynamics, Stability, and Compute Allocation**

**核心科学问题（English）**：

> _In full-vocabulary on-policy distillation (without token-level importance sampling) under a fixed compute budget, how do prefix occupancy staleness ($S\eta$, under coherent updates or strong anti-phase feedback), within-batch correlated noise ($S\eta/B$, steady-state variance scaling vs. $S\eta/\sqrt{B}$ pre-mixing RMS), and optimizer temporal memory ($\beta_1/\mu$ within batches and $\lambda_n$ across outer boundaries) jointly govern generalization, stability boundaries, and compute allocation?_

**核心科学问题（中文）**：
在**无 token-IS 的全词表 OPD** 与固定算力预算下，**前缀占用漂移（$S\eta$，对应相干位移或强反相反馈区）**、**同批相关噪声（稳态方差 $S\eta/B$ 与未混合 RMS $S\eta/\sqrt{B}$）**与**优化器时间记忆（批内 $\beta_1/\mu$ 与跨 outer $\lambda_n$）**如何共同决定同批拟合、留出泛化、生成稳定边界以及算力分配？

| 理论主线与保证层级                                                                 | 核心数学对象                                                                                                           | 主要预测与判别实验                                                                                                     |
| :--------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------- |
| **Theorem 1: Finite-Horizon Reuse Variance**（Exact）                              | $R(S,a)=\frac{1+a}{1-a}\frac{1-a^S}{1+a^S}$、$R_\gamma(S,N)$、$S_{\mathrm{eff}}$                                       | 小步长稳态 $V_r \sim S\eta/B$、大 $S$ 饱和、$a<0$ 振荡抵消与早/稳态尺度区分（E1, E2）                                  |
| **Theorem 2: Momentum Memory and State Dynamics**（Exact / Conditional）           | $N_{\mathrm{batch}}^{\mathrm{eff}}=\frac{1+\beta^S}{1-\beta^S}$、$M_{S,\lambda}$、$(\mu_n, V_n, b_n^{\mathrm{reuse}})$ | 针对降 $\beta_1$ 同批快 `3.34×` 而跨批跌 `46.9% / 51.5%` 提供可检验机制（E1, E4）                                      |
| **Theorem 3: Frozen-Feedback Stability**（Exact + Realizability）                  | $M_S = r + (1-r)a^S$、二元自回归 RKL 构造、2D 非正规反例                                                               | $0 \le r < 1$ 时 $\eta_{\sup}\ge 2/h$（$-1 \le r < 1$ 统一稳定区间 $0<\eta<1/h$）；$r<-1$ 时无 IS 精确导出 $1/S$（E3） |
| **Theorem 4: Conditional Generation Safety**（Conditional）                        | $\Theta(S\eta)$、$\eta_{\mathrm{cert}}(S,B,N,\delta)$、监控量 $\chi_D$                                                 | 线性次高斯桥接与条件安全证书，拆解 $S\eta$、$S\eta/B$ 与 $\eta$（E3 匹配尺度设计）                                     |
| **Theorem 5: Boundary Momentum Retention**（Exact under Fixed Norm / Conditional） | $\lambda^\star = \operatorname{clip}_{[0,1]}(A_n/C_n)$、$q_{n,s}$、Muon Fréchet 线性化                                 | 固定归一化下精确仿射最优；质量校正与 Muon 仅作非线性代理或候选初始化（E4, E5）                                         |

### 1.2 核心贡献与防撞车先例边界

本文锁定两条克制且边界清晰的核心贡献：

1. **全词表 OPD 的五定理动力学理论**：在重新计算学生条件梯度、冻结 rollout 前缀占用的两参数半梯度场内，建立精确有限时间方差比与动量有效批数（Theorems 1–2）、无动作 IS 的冻结反馈谱分类与 $r<-1$ 可实现构造及非正规反例（Theorem 3），以及面向相干位移与条件次高斯波动的三边界生成安全证书（Theorem 4）。
2. **跨 outer 动量保留判据与预算调度框架**：在固定预条件器与固定归一化下建立跨批部分保留二次闭式判据 $\lambda^\star$，界定其在 AdamW 有效质量校正 $q_{n,s}$ 与 Muon `msign` Fréchet 线性化下的近似边界（Theorem 5），在显式算力预算 $\mathcal{C} \le \mathcal{B}$ 下导出静态分配与候选 $(S_n, \lambda_n)$ 调度算法及成对证伪实验方案。

**严格先例边界声明**：

- 本文**不宣称**“首次提出清零一阶矩 $m$ 并保留二阶矩 $v$”。离线单步诊断清 $m$ 保 $v,t$ 与完整训练 SGD/Adam 对比已有 Zhu et al. (2026)[^gradcap26]，深度强化学习与非平稳训练中的选择性矩重置（包括仅清 $m$、仅清 $v$、双清与不重置的比较）与局部时钟亦有 Asadi et al. (2023)[^asadi23]、Ellis et al. (2024)[^ellis24]（`Adam-Rel` 保留 $m,v$ 重置 $t$；`Adam-MR` 全清 $m,v,t$）、Huang et al. (2025)[^spam25]（SPAM 周期双矩重置配合裁剪与预热）及 MoRE[^more25]（OpenReview 持续学习任务边界投稿）等先例。
- 针对异步组相对策略优化（GRPO）的 $S\eta$ 崩塌缩放律已有 Song et al. (2026)[^song26] 提出。本文的增量在于聚焦 **无动作 IS 的全词表 OPD**，通过精确反例否定无条件 $1/S$ 谱界，构造无需 IS 的 $r<-1$ 失稳实例，并将确定性漂移 $S\eta$、相关噪声 $S\eta/B$、单步曲率 $\eta$ 与跨 outer 保留 $\lambda_n$ 纳入统一分析。

### 1.3 概念因果链与三层证据边界（Figure 1 设计稿）

```text
             Full-Vocabulary OPD (Exact vocabulary expectation; no action IS)
                                           │
                        Rollout Refresh (every S_n steps)
                                           │
                 ┌─────────────────────────┼─────────────────────────┐
                 ▼                         ▼                         ▼
    Prefix Staleness (Sη)       Correlated Noise (Sη/B)    Optimizer Memory (β₁/μ, λₙ)
 [Exact] M_S=r+(1-r)a^S (Thm 3)  [Exact] R, R_γ (Thm 1)     [Exact] N_eff_batch & M_{S,λ} (Thm 2)
                 │                         │                         │
                 └─────────────────────────┼─────────────────────────┘
                                           ▼
              [Conditional] Three-Boundary Safety Certificate & Drift χ_D (Thm 4)
                  η_cert(S,B,N,δ) = min{C_drift/S, B·C_noise/S, C_step^-}
                                           │
                                           ▼
              Cross-Outer Retention λ* = clip(Aₙ/Cₙ) & Mass q_{n,s} (Thm 5)
       [Exact] Fixed-P/Norm  ──►  [Conditional] AdamW q(λ) & Muon Fréchet Linearization
                                           │
                                           ▼
      Compute Budget C ≤ B  ──►  [Exact/Scalar] Static S* & [Empirical] Level 2 (Sₙ, λₙ)
```

---

## Abstract

### English Version

> Full-vocabulary on-policy distillation (OPD) repeatedly updates a student on prefixes sampled from an earlier policy. While analytical vocabulary summation avoids token-level importance sampling (IS) ratios, rollout reuse still couples correlated sampling noise, prefix occupancy feedback, and optimizer memory. Historical diagnostics show that disabling first-moment momentum accelerates early same-batch loss drop by 3.34× while halving per-outer held-out improvement, and higher learning rates trigger severe transient repetition spikes. We develop a finite-horizon state-space model separating reuse noise, momentum memory, and frozen-prefix feedback. We derive exact variance ratios and classify when scalar feedback admits reuse-independent stability ($0\le r<1$) versus an inverse-reuse threshold ($r<-1$), realized constructively by a two-token autoregressive reverse Kullback–Leibler example without IS weights. We further prove conditional generation-safety certificates for coherent drift and sub-Gaussian fluctuations. For linearized optimizers with fixed normalization, we derive a closed-form cross-outer retention criterion $\lambda^\star$, analyze its limitations under AdamW effective-mass correction and Muon orthogonalization, and propose a compute-budgeted scheduler with paired falsification protocols.

### 中文版

> 全词表在策略蒸馏（OPD）在旧策略采样的前缀上多次复用更新学生模型。虽然词表解析求和避免了 token 级重要性采样（IS）比值，但 rollout 复用仍将同批相关噪声、前缀占用反馈与优化器记忆紧耦合在一起。历史诊断显示，关闭一阶动量使早期同批损失降幅增至 3.34 倍，却使固定留出前缀上的每轮改善减少约一半；提高学习率则会诱发剧烈的瞬时复读尖峰。本文建立有限时间状态空间模型，分别刻画复用噪声、动量记忆与冻结前缀反馈。我们推导精确方差比，分类标量反馈何时保持与复用次数无关的稳定区间（$0\le r<1$）或产生按复用次数倒数缩小的失稳阈值（$r<-1$），并通过二元自回归反向 Kullback–Leibler（KL）模型构造无需 IS 权重的失稳实例。进一步地，我们建立相干位移与次高斯扰动下的条件生成安全证书；在固定归一化的线性优化器中导出跨批动量保留的闭式判据 $\lambda^\star$，分析其在 AdamW 有效质量校正与 Muon 正交化下的局限，并提出固定算力预算下的调度算法与成对证伪实验方案。

---

## 1. Introduction

### English Version

On-policy distillation (OPD) is widely used to transfer reasoning capabilities from large teacher language models to compact students along student-generated prefixes[^gkd24] [^minillm24] [^distillm24]. Under a finite compute budget, OPD is commonly referenced against an expected trajectory-level Kullback–Leibler (KL) objective,
$$\mathcal{J}(\theta) := \mathbb{E}_{x \sim \mathcal{D},\, y \sim P_\theta(\cdot \mid x)}\!\left[\ell(\theta; x, y)\right], \qquad \ell(\theta; x, y) := \frac{1}{Z(x, y)}\sum_{t=1}^{T(x, y)} D\!\big(p_\theta(\cdot \mid x, y_{<t}),\, q(\cdot \mid x, y_{<t})\big),$$
where $P_\theta(\cdot \mid x)$ is the student trajectory distribution of length $T(x,y)$, $Z(x,y)$ is a normalization factor, and $p_\theta$ and $q$ denote the student and frozen teacher next-token policies. Because $P_\theta$ depends on $\theta$, post-training updates in practice follow a stop-gradient semi-gradient field using preconditioned momentum across $S$ inner reuse steps per rollout batch, while analytical vocabulary summation avoids token-level importance sampling (IS) ratios[^decouple26] [^opdsurvey26].

Existing studies address sequential policy distillation along four main directions. One line modifies local divergences and sequence-level credit assignment to balance mode-seeking and mode-covering behavior[^gkd24] [^minillm24] [^distillm24] [^eopd26] [^topd26]. A second line adjusts prefix visitation, truncation horizons, or anchored multi-step reuse via mixed proposals, frozen initial students, or inverse-probability weighting[^ropd26] [^stopd26] [^encore26] [^revo26] [^asyncopd26]. A third line analyzes optimization dynamics under performative feedback, asynchronous staleness, and large-batch variance scaling[^srikant19] [^perdomo20] [^wu22] [^drusvyatskiy23] [^bansal26]. A fourth line investigates optimizer memory, selective resets, output-layer damping, and spectral orthogonalization[^asadi23] [^ellis24] [^spam25] [^deafening26] [^pion26] [^minimax26].

However, empirical diagnostics in full-vocabulary OPD expose sharp trade-offs that standard IS-based or single-scale analyses cannot resolve. Even without token-level IS weights, reusing a finite batch induces correlated sampling noise and prefix staleness, yet scalar drift bounds alone cannot determine when stable step sizes scale inversely with $S$ or remain independent of $S$. Meanwhile, disabling first-order momentum accelerates early same-batch loss drop by 3.34× while cutting per-outer held-out improvement by 46.9% and 51.5%. Similarly, raising the learning rate triggers a 95.0% transient repetition spike under reverse KL (RKL) at update 32 (`u32`) while forward KL (FKL) shows no analogous spike at that evaluation point. Without a dynamical account linking prefix feedback, correlated batch noise, and within- versus cross-outer optimizer memory under realistic token-mean normalization and compute costs, choosing reuse counts and boundary momentum policies remains ad hoc.

Our central insight is that full-vocabulary OPD can be analyzed by decoupling three mechanisms—prefix occupancy staleness, within-batch correlated noise, and within- versus cross-outer optimizer memory—inside a single finite-horizon state-space model. Thus, we present a discrete-time stochastic framework and adaptive scheduler that unify rollout reuse, cross-outer momentum retention, and compute allocation. Specifically, we first quantify how batch reuse amplifies sampling variance and reduces the effective independent batch count of momentum within a conditional Lyapunov recursion. We next classify frozen-feedback spectral stability without IS weights, separating reuse-independent stability from realizable inverse-reuse collapse, and establish conditional generation-safety certificates across coherent drift, stochastic fluctuations, and single-step curvature. Finally, we derive a closed-form quadratic retention criterion under fixed normalization, characterize its approximation boundaries under AdamW mass correction and Muon orthogonalization, and embed these dynamics into an explicit compute budget for static allocation and adaptive scheduling.

The main contributions of this work are as follows:

1. **Reuse–momentum dynamical theory for full-vocabulary OPD**: We establish exact finite-horizon variance ratios and effective-batch-count recursions (Theorems 1–2), an exact frozen-feedback stability classification with $1/S$ counterexamples and an IS-free realizable construction (Theorem 3), and conditional three-boundary safety certificates (Theorem 4).
2. **Cross-outer momentum retention and budgeted scheduling**: Under fixed normalization, we derive an exact quadratic boundary-retention criterion, analyze its nonlinear boundaries under AdamW effective-mass correction and Muon local linearization (Theorem 5), and formulate compute-budgeted static allocation, an adaptive scheduler, and paired falsification protocols.

The remainder of this paper formalizes the semi-gradient field and evaluation protocol (Section 2), develops the dynamical theory (Section 3), derives boundary retention and compute-budgeted scheduling (Section 4), presents empirical anchors, falsification protocols, and failure boundaries (Section 5), reviews related work (Section 6), and concludes with limitations (Section 7).

### 中文版

在策略蒸馏（OPD）通过在学生自身生成的前缀上训练，将大参数教师模型的推理能力迁移至紧凑学生模型[^gkd24] [^minillm24] [^distillm24]。在有限算力预算下，OPD 常以学生轨迹分布上的期望 Kullback–Leibler（KL）散度作为参考目标：
$$\mathcal{J}(\theta) := \mathbb{E}_{x \sim \mathcal{D},\, y \sim P_\theta(\cdot \mid x)}\!\left[\ell(\theta; x, y)\right], \qquad \ell(\theta; x, y) := \frac{1}{Z(x, y)}\sum_{t=1}^{T(x, y)} D\!\big(p_\theta(\cdot \mid x, y_{<t}),\, q(\cdot \mid x, y_{<t})\big),$$
其中 $P_\theta(\cdot \mid x)$ 为长度为 $T(x,y)$ 的学生轨迹分布，$Z(x,y)$ 为显式归一化因子，$p_\theta$ 与 $q$ 分别为学生与冻结教师的下一 token 策略。由于 $P_\theta$ 依赖参数 $\theta$，实际后训练通常沿 stop-gradient 半梯度场在每批 rollout 上执行 $S$ 个复用预条件动量步，而词表解析求和消除了 token 级重要性采样（IS）比值[^decouple26] [^opdsurvey26]。

现有研究沿四个主要方向推进序列策略蒸馏。第一类改写局部散度与序列级信用分配以平衡寻模与覆模行为[^gkd24] [^minillm24] [^distillm24] [^eopd26] [^topd26]。第二类通过混合提议、初始学生回放、逆概率加权截断或锚定复用调节前缀访问与采样视界[^ropd26] [^stopd26] [^encore26] [^revo26] [^asyncopd26]。第三类分析施为反馈、异步滞后与大批量方差缩放下的优化动力学[^srikant19] [^perdomo20] [^wu22] [^drusvyatskiy23] [^bansal26]。第四类研究优化器记忆、选择性重置、输出层阻尼与谱正交化机制[^asadi23] [^ellis24] [^spam25] [^deafening26] [^pion26] [^minimax26]。

然而，全词表 OPD 的实证诊断揭示了现有基于 IS 或单标度律分析无法解答的尖锐权衡。即便没有 token 级 IS 权重，复用同一有限批仍会诱发相关采样噪声与前缀滞后，而仅靠漂移上界无法判断稳定步长何时按 $1/S$ 缩小、何时与 $S$ 无关。另一方面，关闭一阶动量使早期同批损失降幅增至 3.34×，却令每轮留出改善下跌 46.9% 与 51.5%。同样，提高学习率会在反向 KL（RKL）的第 32 次更新（`u32`）诱发 95.0% 的瞬时复读尖峰，而前向 KL（FKL）在该评测点未出现同类尖峰。缺乏在真实 token-mean 归一化与算力成本下联结前缀反馈、相关批噪声与批内/跨批优化器记忆的动力学理论，使复用步数与边界动量策略仍依赖经验试错。

本文的核心洞察在于，可在单一有限时间状态空间模型中解耦全词表 OPD 的三项机制——前缀占用滞后、同批相关噪声与批内/跨批优化器记忆。为此，我们提出统一 rollout 复用、跨 outer 动量保留与算力分配的离散时间随机框架与自适应调度器。具体而言，我们首先在条件 Lyapunov 递推中量化批复用如何放大采样方差并折损动量有效独立批数；其次在无 IS 条件下完成冻结反馈谱稳定性的精确分类，区分复用无关稳定区与可实现的 $1/S$ 崩塌区，并建立融合相干漂移、次高斯扰动与单步曲率的条件生成安全证书；最后在固定归一化下导出跨 outer 动量保留的闭式二次判据，界定其在 AdamW 质量校正与 Muon 正交化下的近似边界，并将动力学嵌入显式算力预算以实现静态分配与自适应调度。

本文的主要贡献如下：

1. **全词表 OPD 的复用—动量动力学理论**：建立精确有限时间方差比与有效批数递推（Theorems 1–2）、含 $1/S$ 反例与无 IS 可实现构造的冻结反馈稳定性分类（Theorem 3），以及三边界条件生成安全证书（Theorem 4）。
2. **跨 outer 动量保留与预算调度体系**：在固定归一化下导出跨批保留闭式判据并分析 AdamW 有效质量校正与 Muon 局部线性化边界（Theorem 5），在显式算力预算下建立静态最优分配、自适应调度算法与成对证伪实验方案。

全文其余部分依次定义半梯度场与评测协议（第 2 节），建立噪声、记忆、反馈与安全动力学（第 3 节），推导边界动量保留与算力调度（第 4 节），汇总实证锚点、证伪实验与失效边界（第 5 节），梳理相关工作（第 6 节），并总结局限与展望（第 7 节）。

---

## 2. Problem Setup

### 2.1 Full-Vocabulary Field

Let outer iteration $n \in \{0,\dots,N-1\}$ perform $S_n \ge 1$ inner updates on a single rollout batch. Denote the student parameters prior to inner step $s \in \{0,\dots,S_n-1\}$ by $\theta_{n,s} \in \mathbb{R}^d$, with outer boundaries $\phi_n := \theta_{n,0}$ and $\theta_{n+1,0} := \theta_{n,S_n}$. Let $P_{\phi_n}$ be the trajectory distribution induced jointly by the prompt distribution and the frozen behavioral policy $\pi_{\phi_n}$, and let $\mu_{\phi_n}$ be its induced prefix occupancy measure. At the start of outer $n$, we sample a fresh batch $\mathcal{D}_n \sim P_{\phi_n}^{\otimes B}$ of $B$ trajectories.

Unlike token-sampled policy gradients in GRPO or Proximal Policy Optimization (PPO), full-vocabulary OPD analytically sums the divergence $D(p_\theta(\cdot \mid h_t) \,\|\, q(\cdot \mid h_t))$ (or its forward counterpart) over the entire vocabulary at every visited prefix $h_t = (x, y_{<t})$. Consequently, full-vocabulary OPD eliminates action-level importance sampling (IS) weights $\pi_\theta(a \mid h_t)/\pi_{\phi_n}(a \mid h_t)$ at the current token position. Nevertheless, because $\mathcal{D}_n$ is sampled once at $\phi_n$, three coupled dynamical mechanisms remain active: **prefix occupancy staleness** ($S\eta$), **within-batch correlated sampling noise** ($S\eta/B$), and **optimizer temporal memory** ($\beta_1/\mu$ within batches and $\lambda_n$ across boundaries).

Let $g(\theta; z) := \nabla_\theta \ell(\theta; z)$ denote the stop-gradient semi-gradient on a fixed trajectory $z = (x,y)$ with normalization $Z(x,y)$. Define the two-argument expected semi-gradient field and its online specialization:
$$G(\theta, \phi) := \mathbb{E}_{z \sim P_\phi}\!\left[g(\theta; z)\right], \qquad F(\theta) := G(\theta, \theta).$$
The online field $F(\theta)$ differs from $\nabla \mathcal{J}(\theta) = F(\theta) + \mathbb{E}_{z \sim P_\theta}[\ell(\theta; z)\nabla_\theta \log P_\theta(z)]$ by the trajectory score-function term; hence $F(\theta^\star) = 0$ characterizes a semi-gradient equilibrium rather than a stationary point of $\mathcal{J}$. At inner step $s$ on the reused batch $\mathcal{D}_n$, the per-sequence normalized empirical semi-gradient $\widehat{g}_{n,s}^{\mathrm{seq}} := \frac{1}{B}\sum_{z \in \mathcal{D}_n} g(\theta_{n,s}; z)$ with sampling residual $\xi_{n,s} := \widehat{g}_{n,s}^{\mathrm{seq}} - G(\theta_{n,s}, \phi_n)$ satisfies the exact decomposition:
$$\widehat{g}_{n,s}^{\mathrm{seq}} = F(\theta_{n,s}) + \underbrace{\big[G(\theta_{n,s}, \phi_n) - G(\theta_{n,s}, \theta_{n,s})\big]}_{\delta_{n,s}^{\mathrm{stale}}\;\text{(prefix occupancy staleness)}} + \underbrace{\xi_{n,s}}_{\text{sampling error}}. \tag{1}$$

**Normalization choice (`seq` vs. `token-mean`) and statistical boundary.** Practical implementations often use batch `token-mean` aggregation $\widehat{g}_{n,s}^{\mathrm{tok}} := (\sum_{i=1}^B \sum_{t=1}^{T_i} g_{it}(\theta_{n,s})) / (\sum_{i=1}^B T_i)$, whose population limit is the ratio of expectations $\mathbb{E}_{P_\phi}[\sum_t g_t] / \mathbb{E}_{P_\phi}[T]$ and whose random denominator $\sum_{i=1}^B T_i$ introduces $O(B^{-1})$ finite-batch ratio bias and length-distribution coupling when length caps shift $T_i$. Our state-space derivations adopt per-sequence normalization $\widehat{g}_{n,s} := \widehat{g}_{n,s}^{\mathrm{seq}}$ so that $\mathbb{E}[\xi_{n,0} \mid \phi_n] = 0$, while treating `token-mean` ratio bias as a diagnostic correction when response lengths drift. Moreover, because $\theta_{n,s}$ depends on $\mathcal{D}_n$ for all $s \ge 1$, $\mathbb{E}[\xi_{n,s} \mid \theta_{n,s}] \neq 0$ and the aggregated innovation bias $b_n^{\mathrm{reuse}} := \mathbb{E}[\zeta_n \mid \mathcal{F}_n]$ need not vanish. Rather than imposing a false martingale-difference assumption across reused steps, our analysis separates (i) pathwise drift bounds for general nonlinear fields and (ii) local linearization with frozen additive innovations, explicitly modeling $b_n^{\mathrm{reuse}}$ for empirical measurement.

### 2.2 Momentum and Protocol

We parameterize first-order optimizer memory via two distinct controls: $\beta \in [0,1)$ governs **within-outer** exponential moving averaging (EMA; $\beta_1$ in AdamW or $\mu$ in Muon), while $\lambda_n \in [0,1]$ governs **cross-outer** retention at boundary $n$ (producing the direct scalar carryover factor $\lambda_n \beta^{S_n}$ on the prior outer's buffer at the end of outer $n$). Initializing $m_{-1, S_{-1}} = 0$, the locally preconditioned linear recursion is:
$$m_{n,0} = \lambda_n m_{n-1, S_{n-1}}, \qquad m_{n,s+1} = \beta m_{n,s} + (1-\beta)\widehat{g}_{n,s}, \qquad \theta_{n,s+1} = \theta_{n,s} - \eta P m_{n,s+1}, \tag{2}$$
where $P \succ 0$ is a locally frozen symmetric positive-definite preconditioner. Theorems 4 and 5 address distinct normalization regimes separately: fixed-$P$ linear updates, effective-mass bias correction $q_{n,s}$ for AdamW, and the nonlinear matrix-sign update $\operatorname{msign}(d_{n,s})$ for Nesterov Muon. This protocol spans four core configurations:

| Configuration      | Within-Outer ($\beta_1$ / $\mu$) | Cross-Outer ($\lambda_n$) | Dynamical Role                                                      |
| :----------------- | :------------------------------: | :-----------------------: | :------------------------------------------------------------------ |
| No momentum (`M0`) |              $0.0$               |            any            | Removes both within-batch smoothing and cross-batch memory          |
| Persistent (`M1`)  |         $0.90$ / $0.95$          |           $1.0$           | Carries full within-batch and cross-outer gradient history          |
| Decayed (`M2`)     |         $0.90$ / $0.95$          |         $(0, 1)$          | Preserves within-batch smoothing; attenuates cross-outer direction  |
| Reset (`M3`)       |         $0.90$ / $0.95$          |           $0.0$           | Preserves within-batch smoothing; zeroes first moment at boundaries |

To prevent conflating optimization speed with generalization or generation stability, all empirical claims and preregistered protocols separate three parallel readouts:

1. **Same-batch fitting**: training KL/loss drop across inner steps $s = 0, \dots, S_n - 1$ on $\mathcal{D}_n$.
2. **Fixed held-out risk**: $R_\nu(\theta) := \mathbb{E}_{h \sim \nu}[\ell(\theta; h)]$ on frozen Initial and Teacher prefix banks, with primary endpoint $R_{\mathrm{primary}} := \frac{1}{2}(R_{\mathrm{Initial}}^{\mathrm{RKL}} + R_{\mathrm{Teacher}}^{\mathrm{RKL}})$.
3. **Free-generation capability and collapse**: strict accuracy under natural end-of-sequence (`EOS`) termination, repetition termination rate, length-cap rate, and run-level collapse probability $p_{\mathrm{collapse}}(\eta, S)$.

---

## 3. Reuse, Memory, and Stability

### 3.1 Reuse Noise Amplification

Before introducing policy feedback or momentum, we isolate how reusing a finite batch $\mathcal{D}_n$ amplifies parameter variance. Along any fixed unit direction $u \in \mathbb{R}^d$, let $e_s := u^\top \xi_{n,s}$ be second-order stationary within an outer with $\operatorname{Var}(e_s) = \sigma_u^2 / B > 0$ and positive semidefinite correlation matrix $\operatorname{Corr}(e_s, e_{s+k}) = \rho_k$. The variance of the averaged inner innovation $\operatorname{Var}(\frac{1}{S}\sum_{s=0}^{S-1} e_s) = \frac{\sigma_u^2}{BS} S_{\mathrm{eff}}$ defines the **effective reuse factor**:
$$S_{\mathrm{eff}} := 1 + 2\sum_{k=1}^{S-1}\left(1 - \frac{k}{S}\right)\rho_k \in [0, S], \tag{3}$$
giving effective sample size $N_{\mathrm{eff}} = BS / S_{\mathrm{eff}}$ whenever $S_{\mathrm{eff}} > 0$ (and $N_{\mathrm{eff}} = \infty$ in the degenerate zero-variance cancellation limit $S_{\mathrm{eff}} = 0$, e.g., $S=2, \rho_1=-1$). Independent steps give $S_{\mathrm{eff}} = 1$, identical noise gives $S_{\mathrm{eff}} = S$, and negative correlation along oscillatory directions can produce $S_{\mathrm{eff}} < 1$.

**Theorem 1 (Finite-Horizon Reuse Variance).** _Consider the 1D stable scalar recursion $x_{t+1} = a x_t - \eta \xi_t$ ($\Gamma=0, \beta=0, P=1$, $a := 1-\eta h$ with $|a| < 1$) initialized at deterministic $x_0$, where $\xi_t$ has zero mean, variance $\sigma^2/B > 0$, and independence across outers. Comparing **Fresh** (independent $\xi_t$ every step) against **Reuse** (fixed $\xi_n$ over $S$ steps per outer) at any common outer boundary $t = NS$ ($N \ge 1$):_

1. _(Exact finite-horizon variance ratio) Both schemes share the mean $\mathbb{E}[x_{NS}] = a^{NS} x_0$, while their variance ratio satisfies the exact identity_
   $$\frac{V_r(NS)}{V_f(NS)} = R(S, a) := \frac{1+a}{1-a}\cdot\frac{1-a^S}{1+a^S}, \qquad R(S, a) - 1 = \frac{2(a - a^S)}{(1-a)(1+a^S)}. \tag{4}$$
   _The steady-state ratio ($N \to \infty$) takes the identical expression. Moreover, $R(S,a) > 1$ for $0 < a < 1, S \ge 2$; $R(S,a) < 1$ for $-1 < a < 0, S \ge 2$ (oscillatory cancellation); and $R(S,a) = 1$ whenever $a = 0$ or $S = 1$._
2. _(Scaling regimes) For $0 < a < 1$: in the small-step regime ($S\eta h \ll 1$), $R(S, a)/S \to 1$ and $V_r(NS) \approx \frac{\eta\sigma^2}{2Bh} S(1-a^{2NS})$, yielding steady-state variance $O(S\eta/B)$ only after mixing ($a^{2NS} \ll 1$), whereas in the pre-mixing transient ($NS\eta h \ll 1$), $V_r(NS) \approx \frac{N(S\eta)^2\sigma^2}{B}$ scales as $N(S\eta)^2/B$. For fixed $0 < a < 1$, $\lim_{S\to\infty} R(S,a) = \frac{1+a}{1-a}$ saturates at $V_{r,\infty} = \frac{\sigma^2}{Bh^2}$._
3. _(Frozen-feedback correction) With nonzero scalar policy feedback $\Gamma = \gamma \neq 0$, let $r := \gamma/h$, $M_S := r + (1-r)a^S$, and $M_1 := 1 - \eta(h-\gamma)$. Whenever $|M_1|<1$ and $|M_S|<1$, the exact finite-horizon variance ratio jointly captures innovation accumulation and altered state contraction:_
   $$R_\gamma(S, N) := \frac{V_r^\gamma(NS)}{V_f^\gamma(NS)} = \frac{(1-a^S)^2}{(1-a)^2}\cdot\frac{1-M_S^{2N}}{1-M_S^2}\cdot\frac{1-M_1^2}{1-M_1^{2NS}} = R(S,a)\cdot \frac{1-a^{2S}}{1-a^2}\cdot\frac{1-M_S^{2N}}{1-M_S^2}\cdot\frac{1-M_1^2}{1-M_1^{2NS}}. \tag{5}$$

Theorem 1 delivers three direct takeaways. First, maintaining a constant steady-state noise variance requires $S\eta/B \approx \mathrm{const}$; for a fixed outer horizon $N$, the pre-mixing root-mean-square (RMS) fluctuation scales as $S\eta\sqrt{N/B}$ (or $\eta_{\mathrm{RMS}} \propto \sqrt{B/(TS)}$ at fixed update count $T = NS$), which under additional distributional/tail assumptions suggests a fixed-quantile escape scale of order $\sqrt{B/N}/S$ (noting that $N=2$ at $S=16, u32$ alone does not establish pre-mixing without measuring the local contraction rate). Second, raising $B$ lowers noise variance $V_r$ but does not remove deterministic policy drift $S\eta$. Third, matching learning rate and total steps alone cannot separate feedback contraction $M_S$ from within-batch noise accumulation in $(5)$, motivating the three-arm separation in Section 5.2.

### 3.2 Momentum and Augmented Recursion

Classical EMA theory under i.i.d. gradients yields $\operatorname{Var}(m_t) = \frac{1-\beta}{1+\beta}\frac{\sigma^2}{B}$ and effective sample count $(1+\beta)/(1-\beta)$ (19.0 batches at $\beta_1 = 0.9$). Under correlated reuse, this intuition breaks down sharply.

**Theorem 2 (Momentum Memory and State Dynamics).**

1. _(Pure-noise EMA under reuse and tracking-noise trade-off) Suppose within-outer noise is identical ($\xi_{n,s} \equiv \xi_n$, $\operatorname{Var}(\xi_n) = \sigma^2/B$, or total noise energy $\sigma^2 = \operatorname{tr}(\Sigma)$ in vector form) and independent across outers, with $\lambda_n = 1$. Then the pure-noise filtered component $m_{n,s+1}^{(\xi)} := \beta m_{n,s}^{(\xi)} + (1-\beta)\xi_n$ satisfies $m_{n,S}^{(\xi)} = \beta^S m_{n-1,S}^{(\xi)} + (1-\beta^S)\xi_n$, an outer-level EMA with effective decay $\beta^S$, steady-state variance, and effective independent batch count:_
   $$\operatorname{Var}\!\big(m_{n,S}^{(\xi)}\big) = \frac{1-\beta^S}{1+\beta^S}\frac{\sigma^2}{B}, \qquad N_{\mathrm{batch}}^{\mathrm{eff}} := \frac{1+\beta^S}{1-\beta^S}. \tag{6}$$
   _When the mean gradient drifts linearly by $d$ per inner step ($u_{n,s} = u_0 + (nS+s)d$), the end-of-outer MSE combines the reused variance factor with the inner phase lag $\beta/(1-\beta)$: $\operatorname{MSE}_{\mathrm{end}}(\beta, S) = \frac{1-\beta^S}{1+\beta^S}\frac{\sigma^2}{B} + (\frac{\beta}{1-\beta})^2 \|d\|^2$ (whereas per-outer mean drift $d_{\mathrm{out}}$ yields outer lag $(\frac{\beta^S}{1-\beta^S})^2 \|d_{\mathrm{out}}\|^2$, contrasting with the i.i.d. variance factor $\frac{1-\beta}{1+\beta}$). Closed-loop total momentum variance coupled through $H x_{n,s}$ follows $(7)$._
2. _(Unified augmented state transition and conditional Lyapunov recursion) Around a reference $\theta_{\mathrm{ref}}$ with $x_{n,s} := \theta_{n,s} - \theta_{\mathrm{ref}}$, $b := F(\theta_{\mathrm{ref}})$, $H := \partial_1 G(\theta_{\mathrm{ref}}, \theta_{\mathrm{ref}})$, $\Gamma := -\partial_2 G(\theta_{\mathrm{ref}}, \theta_{\mathrm{ref}})$ ($DF = H-\Gamma$), and $c := 1-\beta$, let the linearized semi-gradient be $\widehat{g}_{n,s} = b + H x_{n,s} - \Gamma x_{n,0} + \xi_{n,s}$. Define $y_n := [x_{n,0}^\top, m_{n-1,S_{n-1}}^\top]^\top$ and matrices_
   $$A := \begin{bmatrix} I - \eta c P H & -\eta \beta P \\ c H & \beta I \end{bmatrix}, \quad E := \begin{bmatrix} \eta c P \Gamma \\ -c \Gamma \end{bmatrix}, \quad L := \begin{bmatrix} -\eta c P \\ c I \end{bmatrix}, \quad R_\lambda := \begin{bmatrix} I & 0 \\ 0 & \lambda I \end{bmatrix}, \quad J := \begin{bmatrix} I & 0 \end{bmatrix}.$$
   _Then the cross-outer state satisfies the finite-dimensional recursion:_
   $$y_{n+1} = M_{S_n,\lambda_n} y_n + d_{S_n} + \zeta_n, \qquad \zeta_n := \sum_{s=0}^{S_n-1} K_{S_n, s} \xi_{n,s}, \tag{7}$$
   _where $M_{S,\lambda} := A^S R_\lambda + \sum_{j=0}^{S-1} A^j E J$, $K_{S,s} := A^{S-1-s} L$, and $d_S := \sum_{j=0}^{S-1} A^j L b$. Let $\mathcal{F}_n$ be the filtration prior to $\mathcal{D}_n$ such that $y_n, S_n, \lambda_n, M_n, d_{S_n}, K_{n,s}$ are $\mathcal{F}_n$-measurable. Define the conditional reuse innovation bias $b_n^{\mathrm{reuse}} := \mathbb{E}[\zeta_n \mid \mathcal{F}_n]$, centered innovation $\widetilde{\zeta}_n := \zeta_n - b_n^{\mathrm{reuse}}$, and $Q_n^{\mathcal{F}} := \operatorname{Cov}(\zeta_n \mid \mathcal{F}_n) = \sum_{s,t=0}^{S_n-1} K_{n,s} C_{n,st}^{\mathcal{F}} K_{n,t}^\top$ with $C_{n,st}^{\mathcal{F}} := \operatorname{Cov}(\xi_{n,s}, \xi_{n,t} \mid \mathcal{F}_n)$. Then:_
    - _(State-dependent schedules) $\mathbb{E}[y_{n+1} \mid \mathcal{F}_n] = M_n y_n + d_{S_n} + b_n^{\mathrm{reuse}}$, $\operatorname{Cov}(y_{n+1} \mid \mathcal{F}_n) = Q_n^{\mathcal{F}}$, and $V_{n+1} = \mathbb{E}[Q_n^{\mathcal{F}}] + \operatorname{Cov}(M_n y_n + d_{S_n} + b_n^{\mathrm{reuse}})$._
    - _(Open-loop schedules under frozen innovations $b_n^{\mathrm{reuse}} = 0$) $\mu_{n+1} = M_n \mu_n + d_{S_n}$ and $V_{n+1} = M_n V_n M_n^\top + Q_n$ ($Q_n := \mathbb{E}[Q_n^{\mathcal{F}}]$), yielding for static $(S,\lambda)$ the finite-horizon solution $V_N = M^N V_0 (M^\top)^N + \sum_{k=0}^{N-1} M^{N-1-k} Q_k (M^\top)^{N-1-k}$._

At $S=16$, $(6)$ provides a testable mechanism for why lowering AdamW $\beta_1$ can weaken cross-batch transfer while accelerating same-batch fitting:

| Within-Outer $\beta_1$ | i.i.d. Batch Count | $\beta_1^{16}$ | $N_{\mathrm{batch}}^{\mathrm{eff}}$ ($S=16$) | End-of-Outer Variance Ratio |
| :--------------------: | :----------------: | :------------: | :------------------------------------------: | :-------------------------: |
|         $0.00$         |       $1.0$        |    $0.000$     |                    $1.00$                    |          $100.0\%$          |
|         $0.80$         |       $9.0$        |    $0.028$     |                  **$1.06$**                  |          $94.5\%$           |
|         $0.90$         |       $19.0$       |    $0.185$     |                  **$1.45$**                  |          $68.7\%$           |
|         $0.95$         |       $39.0$       |    $0.440$     |                  **$2.57$**                  |          $38.9\%$           |

Reducing $\beta_1$ from $0.90$ to $0.80$ cuts $N_{\mathrm{batch}}^{\mathrm{eff}}$ from $1.45$ to $1.06$, removing most pure-noise cross-batch smoothing, while removing $\beta_1$ (`0.90 → 0.0`) eliminates EMA phase lag, making the first three same-batch updates `3.34×` faster in `u80–u160` (`10.24` vs `3.07` m-nats) alongside `-46.9%` Initial and `-51.5%` Teacher per-outer held-out improvement. Because gradient clipping, step displacement, state-dependent noise, and prefix shifts may also contribute to this held-out drop, E1 and E4 isolate this mechanism directly. Similarly, for fixed $\beta=0.90$, reducing $S$ from $16$ to $4$ or $1$ restores $N_{\mathrm{batch}}^{\mathrm{eff}}$ from $1.45$ to $4.82$ or $19.00$.

Projecting the finite-horizon noise matrix $W_N := \sum_{k=0}^{N-1} M^{N-1-k} Q_k (M^\top)^{N-1-k}$ along direction $u$ defines the **dynamical variance amplification factor** $\mathcal{A}_u(S,\beta,\lambda,N) := \frac{u^\top J W_{N,\mathrm{corr}} J^\top u}{u^\top J W_{N,\mathrm{ind}} J^\top u}$, directly matching the Arm A vs Arm B counterfactual (where $M$ is held fixed under linear dynamics). For step-varying $\beta_{n,s}$ or dynamic $P_{n,s}$, $A^S$ is replaced by the ordered product $\Phi_n(S_n, 0) := A_{n,S_n-1}\cdots A_{n,0}$, and when $v_t$ depends on current-step noise, $\mathcal{F}_n$-measurability of $P_{n,s}$ holds only as an approximation.

### 3.3 Frozen-Feedback Stability

Under $L_\phi$-Lipschitz behavioral dependence ($\|G(\theta,\phi)-G(\theta,\phi')\| \le L_\phi\|\phi-\phi'\|$) and bounded step norm $\|P m_{n,s+1}\| \le D$, the pathwise staleness term in $(1)$ satisfies $\|\delta_{n,s}^{\mathrm{stale}}\| \le L_\phi \eta s D$. While this envelope scales as $S\eta$, a norm upper bound alone cannot establish whether the stable learning-rate boundary obeys $\eta_{\max} \propto 1/S$. Theorem 3 classifies the linear IS-free scalar regime.

**Theorem 3 (Frozen-Feedback Stability).** _Consider the local scalar frozen-feedback system $x_{n,s+1} = x_{n,s} - \eta(h x_{n,s} - \gamma x_{n,0})$ with $h > 0$, $\eta > 0$, $a := 1 - \eta h$, and feedback ratio $r := \gamma/h$. Its outer-boundary map is $x_{n+1,0} = M_S x_{n,0}$ with $M_S = r + (1-r)a^S$._

1. _(Damped/benign feedback, $-1 \le r < 1$: refutation of unconditional $1/S$) For every $-1 \le r < 1$ and $0 < \eta h < 1$, $-1 < M_S < 1$ holds for **every** $S \ge 1$ (giving uniform $S$-independent stability on $(0, 1/h)$, with $r=-1$ attaining $M_S = -1$ at $\eta h = 1$). Specifically, for $0 \le r < 1$, the exact spectral stability supremum is_
   $$\eta_{\sup}(S) = \begin{cases} \dfrac{2}{h}, & S \text{ even}, \\[6pt] \dfrac{1 + \left(\frac{1+r}{1-r}\right)^{1/S}}{h}, & S \text{ odd}, \end{cases} \implies \eta_{\sup}(S) \ge \frac{2}{h} \quad (\text{exact } \frac{2}{h} \text{ for } r = 0), \tag{8}$$
   _whereas for $-1 < r < 0$ and odd $S$, $\eta_{\sup}(S) = \frac{1 + (\frac{1+r}{1-r})^{1/S}}{h} < \frac{2}{h}$ (e.g., $r = -\frac{1}{2}, S=1$ yields $\eta_{\sup} = \frac{4}{3h}$). With within-outer momentum at $\gamma=0, \lambda=1$, Jury's criterion yields the $S$-independent threshold $0 < \eta p h < \frac{2(1+\beta)}{1-\beta}$._
2. _(Strong anti-phase feedback, $r < -1$: exact $1/S$ without IS or noise) Along the non-oscillatory branch $0 < \eta h < 1$, spectral stability $|M_S| < 1$ holds if and only if $\eta < \eta_c(S)$, where $\eta_c(S)$ is the first instability threshold starting from $\eta = 0$:_
   $$\eta_c(S) := \frac{1}{h}\left[1 - \left(\frac{-1-r}{1-r}\right)^{1/S}\right], \qquad S \eta_c(S) \xrightarrow{S \to \infty} \frac{1}{h}\log\frac{1-r}{-1-r}. \tag{9}$$
   _For fixed $\beta \in [0,1)$ bounded away from $1$, $\lambda \in [0,1]$, and $p > 0$ in the product limit $\eta = q/S$ ($S \to \infty$), $M_{S,\lambda}(q/S) = \begin{bmatrix} f(q) & 0 \\ hf(q)-\gamma & 0 \end{bmatrix} + O(S^{-1})$ uniformly over bounded $q$ intervals and unit initial states, with $f(q) = r + (1-r)e^{-phq}$ and no earlier instability for $q \in (0, q_c)$, preserving first critical threshold $\eta_c(S) = \frac{1}{phS}\log\frac{1-r}{-1-r} + O(S^{-2})$._
3. _(Neutral and unstable continuous fields, $r \ge 1$) For $r = 1$ ($DF = 0$), $M_S \equiv 1$ for all $\eta, S$ (neutral stability without strict contraction). For $r > 1$ ($DF = h(1-r) < 0$), $M_S > 1$ throughout the non-oscillatory branch $0 < \eta h < 1$, so no stable interval adjacent to $\eta = 0$ exists ($\eta_c = 0$), although disconnected outer-stable windows ($|M_S| < 1$) can occur for even $S$ outside $(0, 1/h)$ (e.g., $r=2, h=1, S=2, \eta=2.5$ gives $a=-1.5$ and $M_2 = -0.25$)._
4. _(Realizability in IS-free Full-Vocab RKL and non-normal transient separation) There exists a 2-token binary autoregressive Full-Vocab RKL model (with no IS weights) attaining $r = -\frac{ck}{2(k^2+1)} < -1$ for $k > 0$ and $c > 2(k^2+1)/k$, realizing $\eta_c(S) = \Theta(1/S)$ near the origin purely from prefix occupancy feedback (e.g., $k=1, c=6$ gives $H=\frac{1}{2}, r=-\frac{3}{2}$, and $\lim_{S\to\infty} S\eta_c(S) = 2\log 5$). Conversely, a 2D non-normal system ($H = hI$, $\Gamma = h\begin{bmatrix} 0 & K \\ 0 & 0 \end{bmatrix}$, $h>0, 0<\eta h<1$) maintains $\rho(M_S) = a^S < 1$ for all $S$ while $M_S^n = \begin{bmatrix} a^{Sn} & n K a^{S(n-1)}(1-a^S) \\ 0 & a^{Sn} \end{bmatrix}$ amplifies $(0,b)^\top$ transiently to $Kb(1-a^S) \ge R$ ($0 < R < Kb$) at $\eta_c(S) = \frac{-\log(1-R/(Kb))}{hS} + O(S^{-2})$ before decaying asymptotically._

Theorem 3 resolves an apparent paradox: when $-1 \le r < 1$ along the non-oscillatory branch $0 < \eta h < 1$, real-time curvature damping $H$ absorbs inner displacement so outer displacement saturates at $|1-r||x_{n,0}|$, refuting any universal $\eta_{\max} \propto 1/S$ spectral law. Yet when autoregressive prefix feedback turns strongly anti-phase ($r < -1$), an exact $S\eta_c(S)$ limit emerges **without any IS ratio or noise**. Furthermore, part 4 shows how transient shocks can occur inside the spectrally stable region $\rho(M_{S,\lambda}) < 1$ and subsequently recover.

### 3.4 Coherent Displacement and Safety

Beyond spectral feedback, normalized optimizers such as AdamW and Muon can generate coherent parameter displacement $\Theta(S\eta)$ even when $r = 0$, driving trajectories out of a finite generation-safe domain. For an inner update $\theta_{n,s+1} = \theta_{n,s} - \eta u_{n,s}$, define the average step norm $\bar{D}_S$ and directional coherence $\kappa_S$ (with $\kappa_S := 0$ if $\sum_{s=0}^{S-1} \|u_{n,s}\| = 0$):
$$\kappa_S := \frac{\left\|\sum_{s=0}^{S-1} u_{n,s}\right\|}{\sum_{s=0}^{S-1} \|u_{n,s}\|}, \qquad \bar{D}_S := \frac{1}{S}\sum_{s=0}^{S-1}\|u_{n,s}\|, \qquad \|\theta_{n,S} - \theta_{n,0}\| = S \eta \bar{D}_S \kappa_S. \tag{10}$$
When $\bar{D}_S = \Theta(1)$ and $\kappa_S = \Theta(1)$, outer displacement scales as $\Theta(S\eta)$, whereas uncorrelated zero-mean steps yield $\mathbb{E}\|\sum_{s=0}^{S-1} u_{n,s}\|^2 = \Theta(S)$ (giving typical $\kappa_S = \Theta(S^{-1/2})$ and $\Theta(\eta\sqrt{S})$ root-mean-square displacement under non-degenerate covariance and moment conditions). Crucially, for AdamW (omitting decoupled weight decay or absorbing it into $u_{n,s}$), frozen second moments alone ($\beta_2 = 0.999 \implies 1 - 0.999^{16} \approx 0.0159$) do **not** guarantee uniform-in-$S$ persistent linear drift: with $\beta_1 = 0$ and $g_s = h x_s$, a frozen preconditioner $P = p I$ still contracts exponentially as $x_S = (1 - \eta p h)^S x_0$ rather than growing linearly across large $S\eta p h$; persistent $\Theta(S\eta)$ requires both sustained post-normalization magnitude and directional coherence. For idealized Muon ($W_{s+1} = W_s - \eta c_\ell \operatorname{msign}(M_s)$), $\|Q_s\|_2 = 1$ enforces $c_\ell \kappa S\eta \le \|\Delta W\|_2 \le c_\ell S\eta$ whenever $a^\top Q_s b \ge \kappa > 0$ for unit vectors $\|a\|_2 = \|b\|_2 = 1$.

When coherent displacement aligns with depressing EOS log-odds $z_\theta(h) = \log\frac{\pi_\theta(\mathrm{EOS}\mid h)}{1 - \pi_\theta(\mathrm{EOS}\mid h)}$, a one-sided bound $z_\theta(h) \le z_0 - k_{\mathrm{EOS}} q$ ($q = S\eta$) only gives the lower survival bound $\Pr_\theta(T > L) \ge [1 - \sigma(z_0 - k_{\mathrm{EOS}} q)]^L$. Under two-sided hazard bounds $p_-(q) \le \pi_\theta(\mathrm{EOS}\mid h) \le p_+(q)$ on reachable non-terminal prefixes, $(1-p_+(q))^L \le \Pr_\theta(T > L) \le (1-p_-(q))^L$, which reduces to the steep double-exponential law $p_{\mathrm{cap}}(q) \approx \exp[-L e^{z_0 - k_{\mathrm{EOS}} q}]$ when EOS hazard concentrates in the rare-EOS regime. Note that EOS survival directly models **length-cap termination**; explaining early **repetition termination** (such as the 95.0% spike) requires a competing-risks hazard model $(p_{\mathrm{EOS},t}, p_{\mathrm{rep},t}, p_{\mathrm{other},t})$[^crater26], which remains an empirical hypothesis tested in E3. Combining coherent drift, sub-Gaussian noise, and curvature yields conditional safety certificates.

**Theorem 4 (Conditional Generation Safety).**

1. _(Directional collapse geometry) Fix a dual unit vector $\|v\|_* = 1$ and safe set where $\theta \notin \mathcal{C}$ for $\|\theta - \theta_0\| < R_{\mathrm{in}}$ and $\theta \in \mathcal{C}$ whenever $-\langle v, \theta - \theta_0\rangle \ge R_{\mathrm{out}}$. Define $\eta_c(S) := \inf\{\eta > 0 : \exists k \le S,\; \theta_k(\eta) \in \mathcal{C}\}$. If updates satisfy $\|u_s\| \le D$ and $\langle v, u_s\rangle \ge d > 0$ uniformly over $\eta$ and $s \le S$ prior to exiting the safe set, then $d k\eta \le \|\theta_k - \theta_0\| \le D k\eta$ and $\frac{R_{\mathrm{in}}}{DS} \le \eta_c(S) \le \frac{R_{\mathrm{out}}}{dS}$ (i.e., $\eta_c(S) = \Theta(1/S)$)._
2. _(Three-boundary conditional rollout-boundary safety certificate) Along a hazardous scalar coordinate evaluated at outer rollout boundaries $n = 1,\dots,N$, decompose $X_n = \mu_n + Z_n$. Assume for a given horizon $N$ and batch size $B$ that: (i) single-step curvature stability holds ($\eta < C_{\mathrm{step}}$), (ii) deterministic drift satisfies $|\mu_n| \le D S \eta$ for $1 \le n \le N$ (via contraction or horizon-indexed $D = D_N$), (iii) zero-mean fluctuations $Z_n$ satisfy the sub-Gaussian MGF bound $\mathbb{E}[e^{t Z_n}] \le \exp(t^2 v_n^2 / 2)$ with variance proxy $v_n^2 \le K \frac{S\eta}{B}$, and (iv) rollout-boundary safety requires $|X_n| < R$. Then:_
   $$D S \eta + \sqrt{\frac{2 K S \eta}{B}\log\frac{2N}{\delta}} < R, \quad \eta < C_{\mathrm{step}} \implies \Pr\!\left(\max_{1\le n\le N} |X_n| \ge R\right) \le \delta. \tag{11}$$
   _For any margin split $\alpha \in (0,1)$, any $\eta$ satisfying $\eta < C_{\mathrm{step}}$ and the sufficient certificate_
   $$\eta \le \eta_{\mathrm{cert}}(S,B,N,\delta) := \min\!\left\{\underbrace{\frac{\alpha R}{DS}}_{C_{\mathrm{drift}}/S},\; \underbrace{\frac{(1-\alpha)^2 R^2 B}{2 K S \log(2N/\delta)}}_{B C_{\mathrm{noise}}/S}\right\} \quad \text{together with } \eta < C_{\mathrm{step}} \tag{12}$$
   _ensures rollout-boundary safety with probability at least $1-\delta$._

Appendix A.4 proves an internal linear-model bridge Lemma showing how Theorems 1–3 induce $(11)$–$(12)$ under contracting scalar dynamics with conditionally sub-Gaussian innovations; for general nonlinear AdamW and Muon, $(D, K, C_{\mathrm{step}})$ remain conditional model parameters that may depend on $B$ (e.g., $V_{\mathrm{Adam,freeze}} \propto S\eta/\sqrt{B}$ in Appendix B.2), optimizer geometry, and horizon $N$, making $(12)$ a sufficient safety certificate rather than a necessity claim.

**Cross-optimizer unified monitor and delta vs. Song et al. (2026).** To compare SGD, AdamW, and Muon on a common scale, we monitor behavioral drift via the Fisher norm frozen at outer start $\phi_n$ along the trajectory distribution $P$ (computed via the KL chain rule over recorded behavioral prefixes):
$$\chi_D := \sqrt{2 D_{\mathrm{KL}}(P_{\phi_n} \Vert P_{\theta_{n,S}})} \approx \sqrt{\sum_{s=0}^{S-1} d_s^2 + 2\sum_{0 \le s < t \le S-1} d_s d_t \rho_{st}^F}, \qquad d_s := \eta \|U_s\|_{\mathcal{I}(\phi_n)}, \tag{13}$$
where $\rho_{st}^F$ is the pairwise Fisher cosine (simplifying to $d\sqrt{S[1+(S-1)\bar{\rho}_F]}$ when $d_s \equiv d$), and second-order Taylor error under large shifts can be calibrated directly against empirical KL on recorded prefixes. Relative to Song et al. (2026)[^song26], which studied collapse scaling in asynchronous GRPO with action IS ratios, Theorems 3 and 4 isolate full-vocabulary OPD without action IS, prove that frozen prefix occupancy alone does not force $1/S$ spectral bounds, construct an IS-free $r < -1$ mechanism, and separate $S\eta$, $S\eta/B$, and $\eta$ into conditional axes alongside $(\beta_1/\mu, \lambda_n)$.

---

## 4. Boundary Momentum and Scheduling

### 4.1 Optimal Boundary Retention

Tuning global $\beta_1$ confounds within-batch noise smoothing with cross-outer gradient persistence. To decouple these effects, we fix all conditions at outer entrance $\mathcal{F}_n$ and vary only the boundary retention $\lambda \in [0,1]$, comparing $x_{n+1}(\lambda)$ against full reset $x_0^+ := x_{n+1}(0)$.

**Theorem 5 (Boundary Momentum Retention, Effective Mass, and Muon Linearization).**

1. _(Closed-form quadratic retention criterion under fixed normalization) Under a locally frozen preconditioner $P$, fixed normalization, and the linearized dynamics $(7)$, the outer endpoint for a fixed innovation sequence $\{\xi_{n,s}\}$ is exact affine in $\lambda$: $x_{n+1}(\lambda) = x_0^+ + \lambda d_n$, where $d_n := J A^S [0,\; m_{n-1,S_{n-1}}^\top]^\top$. Under a quadratic held-out risk surrogate with positive semidefinite (PSD) matrix $\widehat{K}_\nu \succeq 0$ (e.g., Gauss–Newton or Fisher surrogate, since exact KL Hessians need not be globally PSD), define conditional alignment gain $A_n := -\mathbb{E}[\langle \nabla R_\nu(x_0^+), d_n\rangle \mid \mathcal{F}_n]$ and curvature cost $C_n := \mathbb{E}[d_n^\top \widehat{K}_\nu d_n \mid \mathcal{F}_n] \ge 0$. Then:_
   $$\mathbb{E}\big[R_\nu(x_{n+1}(\lambda)) - R_\nu(x_0^+) \mid \mathcal{F}_n\big] \approx -\lambda A_n + \frac{\lambda^2}{2} C_n, \implies \lambda_{\mathrm{quad}, n}^\star = \operatorname{clip}_{[0,1]}\!\left(\frac{A_n}{C_n}\right) \quad (C_n > 0), \tag{14}$$
   _with exact surrogate minimizers $\{1\}$ if $C_n=0, A_n>0$, $\{0\}$ if $C_n=0, A_n<0$, and $[0,1]$ if $A_n=C_n=0$. Full retention ($\lambda=1$) improves the quadratic surrogate over reset ($\lambda=0$) iff $A_n > C_n/2$. On true smooth risk with $L_K$-Lipschitz Hessian, replacing $\nabla^2 R_\nu(x_0^+)$ by $\widehat{K}_\nu$ incurs second-order approximation error $\frac{\lambda^2}{2}\mathbb{E}[\|\nabla^2 R_\nu(x_0^+) - \widehat{K}_\nu\| \|d_n\|^2 \mid \mathcal{F}_n]$ plus third-order remainder $|\mathcal{R}_3(\lambda)| \le \frac{L_K}{6}\lambda^3 \mathbb{E}[\|d_n\|^3 \mid \mathcal{F}_n]$._
2. _(Effective-mass bias correction for AdamW) To prevent cross-outer resets from injecting an implicit per-outer learning-rate warmup, track the **effective gradient mass** $q_{n,s}$ initialized at $q_{-1,S_{-1}} = 0$ while keeping second moments $v_t$ and global step count $t$ intact:_
   $$q_{n,0} = \lambda_n q_{n-1, S_{n-1}}, \qquad q_{n,s+1} = \beta q_{n,s} + (1-\beta), \qquad \widehat{m}_{n,s+1} := \frac{m_{n,s+1}}{q_{n,s+1}}, \tag{15}$$
   _so that before step $s$, $q_{n,s} = 1 - \beta^s + \beta^s \lambda_n q_{n-1,S_{n-1}}$, and the update-step mass $q_{n,s+1} = 1 - \beta^{s+1} + \beta^{s+1}\lambda_n q_{n-1,S_{n-1}}$ recovers global correction $1-\beta^t$ when $\lambda_k \equiv 1$ and pure local correction $1-\beta^{s+1}$ (`noWU`) when $\lambda_n = 0$. Relative to `noWU`, retaining global $1-\beta^t$ after zeroing $m$ (`WU`) shrinks step $s$ by $\frac{1 - \beta^{s+1}}{1 - \beta^t}$, which in the mature global-clock regime ($1-\beta^t \approx 1$) averages $\frac{1}{16}\sum_{k=1}^{16}(1-0.9^k) = 0.542$ across $S=16$ at $\beta=0.90$._
3. _(Extension to Nesterov Muon) In Nesterov Muon ($m_{n,s+1} = \mu m_{n,s} + (1-\mu)\widehat{g}_{n,s}$, $d_{n,s} = (1-\mu)\widehat{g}_{n,s} + \mu m_{n,s+1}$, matrix update $-\eta c_\ell \operatorname{msign}(d_{n,s})$), applying cross-outer decay $m_{n,0} = \lambda_n m_{n-1,S_{n-1}}$ yields_
   $$d_{n,s} = \lambda_n \mu^{s+2} m_{n-1,S_{n-1}} + (1-\mu^2)\widehat{g}_{n,s} + (1-\mu)\sum_{j=0}^{s-1} \mu^{s+1-j} \widehat{g}_{n,j}. \tag{16}$$
   _Keeping $\mu = 0.95$ within outers while decaying $\lambda_n$ differs from MiniMax-M4's global $\mu: 0.95 \to 0.80$[^minimax26]: at $S=16$, matching step-16 buffer decay ($0.80^{16} = 0.0281$ vs $0.95^{16} = 0.4401$) requires $\lambda = (0.80/0.95)^{16} = 0.0640$, yet step-1 pre-orthogonalization old-direction scalar weights differ by $11.1\times$ ($0.80^2 = 0.6400$ vs $0.0640 \times 0.95^2 = 0.0577$). Because `msign` removes global scaling, this $11.1\times$ ratio measures pre-orthogonalization buffer attenuation rather than post-`msign` update norm or angular displacement._

**Three-tier status of $\lambda^\star$ under AdamW mass normalization and Muon `msign`.** Equation $(14)$ holds exactly only in Tier 1 (fixed normalization, fixed $P$, linear dynamics $(7)$). In Tier 2 (mass-corrected AdamW under $(15)$), $q_{n,s+1}$ depends on $\lambda_n$: even on the first step with fixed gradient $g$, $\widehat{m}_{n,1}(\lambda) = \frac{\beta\lambda m_{\mathrm{prev}} + (1-\beta)g}{\beta\lambda q_{\mathrm{prev}} + (1-\beta)}$ is a rational function of $\lambda$ (for example, $\beta=0.9, m_{\mathrm{prev}}=q_{\mathrm{prev}}=1, g=0$ gives $\widehat{m}_{n,1}(0.5)=0.818$ versus linear endpoint interpolation $0.45$). Consequently, $(14)$ is **not** exact when $(15)$ is active; instead, $q(\lambda)$ induces a 1D nonlinear surrogate problem for which $\lambda_{\mathrm{quad},n}^\star$ serves only as an initialization or anchor. In Tier 3 (dynamic $v_t$ and Muon), $\operatorname{polar}(M) = Q$ ($M = QH, H=(M^\top M)^{1/2} \succ 0$ for full-column-rank $M$) satisfies $\operatorname{msign}(cM)=\operatorname{msign}(M)$ only for $c>0$, has Fréchet derivative sensitivity $\|D\operatorname{polar}_M[E]\| \lesssim \|E\|/\sigma_0$ when $\sigma_{\min}(M) \ge \sigma_0 > 0$ (Appendix A.5), lacks uniform smoothness near rank deficiency, and incurs finite-step Newton–Schulz error. Moreover, for any nonlinear endpoint $x(\lambda) = x(0) + \lambda d + \frac{1}{2}\lambda^2 e + o(\lambda^2)$, expanding $R_\nu(x(\lambda)) - R_\nu(x(0)) = \lambda \nabla R_\nu^\top d + \frac{1}{2}\lambda^2(d^\top K_\nu d + \nabla R_\nu^\top e) + o(\lambda^2)$ shows that $(14)$ omits the same-order second-order endpoint term $\nabla R_\nu^\top e$. Thus, for mass-corrected AdamW and Muon, $(14)$ is strictly a **first-order endpoint surrogate** requiring candidate evaluation or empirical validation.

### 4.2 Static Compute Allocation

Because $S\eta/B$ is invariant under joint rescaling, optimal reuse requires an explicit compute model. Let outer $n$ incur measured compute cost $c_n(S_n) := C_{\mathrm{roll},n} + C_{\mathrm{teacher},n} + S_n C_{\mathrm{update},n}$ subject to $\mathcal{C} := \sum_{n=0}^{N-1} c_n(S_n) \le \mathcal{B}$ (in GPU-seconds). Under static costs $c(S) = c_0 + c_1 S$, $N(S) = \lfloor \mathcal{B}/(c_0 + c_1 S)\rfloor$ outers yield $T_{\mathrm{int}}(S) = S N(S)$ updates.

**Proposition 1 (Static Compute Allocation and Risk-Difference Decomposition).** _Under a quadratic held-out surrogate $R_\nu(x) = R_0 + b_\nu^\top x + \frac{1}{2} x^\top K_\nu x$ and safe feasible set $\mathcal{S}_{\mathrm{safe}} \subseteq \{S \in \mathbb{N}_+ : c_0 + c_1 S \le \mathcal{B}\}$, Theorem 2 gives expected risk:_
$$\mathcal{J}_{\mathcal{B}}(S) = R_0 + b_\nu^\top J\mu_{N(S)} + \frac{1}{2}\mu_{N(S)}^\top \widetilde{K} \mu_{N(S)} + \frac{1}{2}\operatorname{tr}\!\big(\widetilde{K} V_{N(S)}\big) = R_0 + b_\nu^\top J\mu_{N(S)} + \frac{1}{2}\mu_{N(S)}^\top \widetilde{K} \mu_{N(S)} + \frac{1}{2}\operatorname{tr}\!\big(K_\nu J V_{N(S)} J^\top\big),$$
_where $\widetilde{K} := J^\top K_\nu J \in \mathbb{R}^{2d \times 2d}$. For any two static schemes $i, j$ sharing $(\mu_0, V_0, N, M, d)$, $\Delta\mathcal{J}_{i-j} = \frac{1}{2}\operatorname{tr}[\widetilde{K}(V_i - V_j)]$ isolates pure innovation-covariance differences. Moreover, in the non-oscillatory scalar model ($0<a<1, \Gamma=0, \beta=0$) with deterministic $x_0$, risk proportional to $x^2$ centered at the recursion equilibrium (no affine offset), $V_{f,\infty} = \frac{\eta^2\sigma^2}{B(1-a^2)}$, $W(S) = V_{f,\infty} R(S,a)$, and $k = -2\log a$:_

1. _(Continuous relaxation) With $T(S) = \frac{\mathcal{B}S}{c_0+c_1 S}$ and $D(S) = e^{-k T(S)}$, any interior stationary point $S^\star$ satisfies_
   $$k T'(S) D(S)\big[x_0^2 - W(S)\big] = W'(S)\big[1 - D(S)\big]. \tag{17}$$
   _This stationary condition does not guarantee global uniqueness, and discrete $T_{\mathrm{int}}(S)$ may be non-monotone due to the floor operator. Once residual distance falls below the noise floor ($x_0^2 \le W(S)$ under $V_{f,\infty}>0, D(S)<1$), $\mathcal{J}'(S) > 0$ favors smaller $S$._
2. _(Exact discrete pairwise criterion and compute-optimal batch) Under exact integer steps $D_i = a^{2 T_{\mathrm{int}}(S_i)}$ with $D_2 < D_1$, $S_2$ outperforms $S_1$ iff $x_0^2 > \frac{W(S_2)(1-D_2) - W(S_1)(1-D_1)}{D_1 - D_2}$. Analogously, for single-step risk gain $\eta A - \frac{\eta^2}{2}(C + D/B)$ under step cost $c_{\mathrm{step}}(B) = c_0 + c_1 B$ with $A, C, D, c_0, c_1 > 0$, continuous interior $B$, and inactive safety constraints, defining $\eta_\infty^\star := A/C$ and $B_{\mathrm{crit}} := D/C$ gives $\eta^\star(B) = \eta_\infty^\star \frac{B}{B + B_{\mathrm{crit}}}$ and compute-optimal batch $B_{\mathrm{compute}}^\star = \sqrt{\frac{c_0}{c_1} B_{\mathrm{crit}}}$._

### 4.3 Practical Rules and Scheduler

Synthesizing Theorems 1–5 and Proposition 1 suggests **five tuning rules** (combining analytical scaling with empirical candidate regimes for full-vocabulary OPD):

1. **Early high-SNR phase (prioritize update counts)**: When $B \gg B_{\mathrm{noise}} := \operatorname{tr}\operatorname{Cov}(g)/\|\mathbb{E}[g]\|^2$, raising $B$ yields diminishing statistical gains per sample; as an empirical candidate rule, moderate-to-high reuse ($S \in \{8, 16\}$) with smaller $B$ increases updates per compute budget.
2. **Late plateau (reduce reuse $S$ first)**: When same-batch KL continues dropping while held-out improvement stalls and gradient coherence drops, step down $S$ ($16 \to 8 \to 4$) to reduce correlated noise ($S\eta/B$), prefix staleness ($S\eta$), and direction lag.
3. **Preserve within-batch smoothing ($\beta_1/\mu$); adapt cross-outer $\lambda_n$**: Maintain $\beta_1 = 0.90$ (AdamW) or $\mu = 0.95$ (Muon) against within-batch noise; reduce $\lambda_n$ at outer boundaries via $(14)$ (or nonlinear candidate search under $q_{n,s}$ / Muon) when historical momentum alignment $A_n$ weakens relative to curvature cost $C_n$.
4. **Near generation collapse (cut drift, not just noise)**: Lower $\eta$, reduce $S$, raise $\epsilon$ on low-RMS vocabulary/output rows[^deafening26] [^regeps26], or damp negative-transfer $\lambda_n$; enlarging $B$ alone cannot prevent deterministic coherent drift $S\eta$.
5. **Choose $B$ jointly with budget and $B_{\mathrm{noise}}$**: Larger $B$ lowers variance per update, whereas smaller $B$ achieves more updates under fixed total response evaluations; increasing $B$ is most effective late in training when $B_{\mathrm{noise}}$ rises sharply[^mccandlish18] [^bansal26].

| Training Stage | AdamW $\beta_1$ | Muon $\mu$ |                  Cross-Outer $\lambda_n$                   |  Reuse $S_n$   |     Batch $B$     |        AdamW LR $\eta$         |
| :------------- | :-------------: | :--------: | :--------------------------------------------------------: | :------------: | :---------------: | :----------------------------: |
| Early high-SNR |     $0.90$      |   $0.95$   |                           $1.0$                            | $8\text{--}16$ | $64\text{--}256$  |  $1\text{--}3 \times 10^{-6}$  |
| Mid transition |     $0.90$      |   $0.95$   |                     $0.5\text{--}1.0$                      | $4\text{--}8$  |       $256$       |       $1 \times 10^{-6}$       |
| Late low-SNR   |     $0.90$      |   $0.95$   | $\operatorname{clip}_{[0,1]}(\widehat{A}_n/\widehat{C}_n)$ | $1\text{--}4$  | $256\text{--}512$ | $0.5\text{--}1 \times 10^{-6}$ |

_Note:_ Muon backbone learning-rate (LR) anchors near $3 \times 10^{-6}$ should be calibrated against AdamW via $\chi_D$ rather than copied directly.

To operationalize Level 2 scheduling without solving intractable global stochastic control (Level 3), **Algorithm 1** performs receding-horizon selection of $(S_n, \lambda_n)$ in a low-rank projection subspace $U \in \mathbb{R}^{d \times r}$ ($r \ll d$) using an isolated calibration buffer $\mathcal{D}_{\mathrm{cal}}$ (accounting for Hessian–vector product, HVP, behavioral sampling, and scoring costs).

**Algorithm 1: Adaptive `(S_n, \lambda_n)` Scheduler (Level 2)**

```text
Input: Budget B_total, candidates S_cand = {1,2,4,8,16}, lookahead cap B_look,
       uncertainty weight α ≥ 0, cost margin δ_cost ≥ 0, drift limit τ_χ,
       safety thresholds (R, C_step, δ), LR reduction policy
Initialize θ_{0,0}, (m, v, q, t) = 0, y_0 = 0, φ_0 = θ_{0,0}, S_{-1} = 1,
           B_rem ← B_total, conservative upper cost bounds ĉ_upper(S) & ĉ_cal,
           isolated calibration buffer D_cal
while B_rem ≥ (1 + δ_cost) * (ĉ_cal + min_{S ∈ S_cand} ĉ_upper(S)):
  1. Run calibration on D_cal (subspace U, H_U, Γ_U, P_U, C_{st,U}, b_U, b_{ν,U},
     PSD K̂_{ν,U}, safety estimates D̂, K̂, and cost estimates ĉ_0, ĉ_1, ĉ_cal);
     deduct actual calibration GPU-sec from B_rem and set B_avail ← B_rem - ĉ_res
  2. Candidate generation: for each S ∈ S_cand:
       Estimate candidate-dependent (Â_n(S), Ĉ_n(S)) via (7)/(14);
       set λ_quad(S) ← 1 if (Ĉ_n(S) ≤ 0 and Â_n(S) > 0), 0 if (Ĉ_n(S) ≤ 0 and Â_n(S) ≤ 0),
       else clip_{[0,1]}(Â_n(S) / Ĉ_n(S));
       form Λ_cand(S) = {0, λ_quad(S), 1} (plus local grid around λ_quad(S) for AdamW q/Muon)
  3. Filter feasible pairs (S, λ) ∈ F_feas passing:
       (a) cost (1 + δ_cost)·ĉ_upper(S) ≤ B_avail and horizon N_S^look := ⌊min(B_look, B_avail)/ĉ_upper(S)⌋ ≥ 1,
       (b) Theorem 4 three-boundary certificate (with confidence margins) and χ_D(S, λ) ≤ τ_χ
  4. For each (S, λ) ∈ F_feas:
       Propagate optimizer-specific surrogate dynamics over N_S^look outers (Theorem 2 / q_{n,s} / Muon)
       Score Ĵ_n(S, λ) + α·SE_n(S, λ) (Proposition 1; SE via paired calibration replicates)
  5. If F_feas = ∅:
       Invoke LR reduction & recalibration policy (or stop cleanly and return checkpoint)
     Else:
       Select (S_n, λ_n) ← argmin_{(S, λ) ∈ F_feas} [Ĵ_n(S, λ) + α·SE_n(S, λ)]
  6. Sample fresh D_n ~ P_{φ_n}^{⊗B}; set boundary state:
       m_{n,0} ← λ_n m_{n-1, S_{n-1}} (AdamW & Muon);
       if AdamW: q_{n,0} ← λ_n q_{n-1, S_{n-1}}
  7. Execute S_n updates on D_n:
       AdamW: update m, v, q, t and step using m̂_{n,s+1} = m_{n,s+1} / q_{n,s+1}
       Muon:  update Nesterov d_{n,s} and step using msign(d_{n,s})
     Update φ_{n+1} ← θ_{n, S_n}, y_{n+1}, n ← n + 1, and deduct measured total GPU-sec from B_rem
Return final feasible checkpoint (reporting any statistical soft-budget overrun and budget-truncated score)
```

Because $\widehat{c}_{\mathrm{upper}}(S)$ is a statistical upper bound rather than a deterministic hardware cap, Algorithm 1 is classified as **soft-budgeted** and reports overrun rate, overrun magnitude, and budget-truncated checkpoint comparisons alongside final checkpoints.

**Proposition 2 (One-Decision Suboptimality and Linear Moment Perturbation).** _Consider a single candidate decision at outer $n$ over lookahead horizon $L \ge 1$. If surrogate errors satisfy $|\widehat{\mathcal{J}}(S,\lambda) - \mathcal{J}(S,\lambda)| \le \varepsilon$ on $\mathcal{F}_{\mathrm{feas}}$, penalized selection $(\widehat{S}, \widehat{\lambda})$ incurs one-decision suboptimality at most $\mathcal{J}(\widehat{S},\widehat{\lambda}) - \min_{(S,\lambda) \in \mathcal{F}_{\mathrm{feas}}} \mathcal{J}(S,\lambda) \le 2\varepsilon + \alpha\,\mathrm{SE}_{\max}$. Furthermore, for possibly non-normal transition matrices satisfying $\|M^j\|_2, \|\widehat{M}^j\|_2 \le \kappa r^j$ ($\kappa \ge 1, r \in (0,1)$) with $\Delta M := \widehat{M} - M$ and $\Delta Q := \widehat{Q} - Q$, $\|\widehat{M}^L - M^L\|_2 \le \kappa^2 L r^{L-1} \|\Delta M\|_2$ and $\|\widehat{W}_L - W_L\|_2 \le \kappa^2 \sum_{j=0}^{L-1} r^{2j} \|\Delta Q\|_2 + 2\kappa^3 \|Q\|_2 \sum_{j=1}^{L-1} j r^{2j-1} \|\Delta M\|_2$._

Note that Proposition 2 controls only single-decision moment perturbation in $(M, Q, W_L)$ (exposing the non-normal amplification constant $\kappa$); cumulative multi-step regret, errors in $(d, \mu_0, V_0, K_\nu, b_\nu)$, low-rank projection residuals, optimizer nonlinearity, and runtime cost variance remain unmodeled and motivate restricting $B_{\mathrm{look}}$ and retaining $\alpha\,\mathrm{SE}_n$.

---

## 5. Experiments and Failure Boundaries

### 5.1 Historical Empirical Anchors

All historical measurements below come from verified repository logs on `Qwen3-1.7B ← Qwen3-4B-Instruct-2507` (unless otherwise noted), strictly separated from the planned causal experiments in Section 5.2. Mathematical accuracy uses `Math5` (equal-weight macro average over MATH-500, AMC23, AIME24/25/26 at `24K` eval cap vs. `16K` training cap), where `strict` accuracy counts only natural `EOS` termination with a correct answer and all responses remain in the denominator; `95% CIs` are `10,000`-resample within-task paired question bootstraps on single training runs (not cross-seed intervals).

1. **Same-batch vs. held-out separation (`u80–u160`, $B=256, S=16, \epsilon=10^{-6}$)**: In [momentum archive](../archive/03-momentum/README.md) (`runs/qwen-full-rkl-momentum-u160-20261209/arm-1a-b1-0.0-u160`), removing first-order momentum ($\beta_1: 0.90 \to 0.0$) accelerated 3-step same-batch RKL drop by **3.34×** (`10.24` vs `3.07` m-nats), while reducing per-outer held-out improvement by **46.9%** on Initial prefixes (`3.10` vs `5.83` m-nats) and **51.5%** on Teacher prefixes (`3.67` vs `7.57` m-nats; strict pass@4 `-2.30 pp`). Likewise, lowering $\beta_1$ from `0.90` (`qwen-rkl-lr1e-6-baseline-20261214`) to `0.80` (`qwen-rkl-adamw-m80-u160-20261216`) at `u160` ($\epsilon=10^{-8}$) raised same-batch drop by `28.8%` (`0.0334` vs `0.0259`) while lowering strict 24K accuracy by **-1.44 pp** (`47.1%` vs `48.5%`, paired CI `[-2.54, -0.36] pp`, simultaneous CI `[-2.84, -0.05] pp`).
2. **Outer boundary resets (`noWU` vs. `WU`, `u160`, $\epsilon=10^{-8}$)**: Verified reset runs (`first_moment_reset_tensors = 310`) in [momentum archive](../archive/03-momentum/README.md) show that relative to the `A90` baseline (`0.2679 / 0.3097`), `noWU` (local bias correction) slightly lowered Initial RKL (`0.2673`) while raising Teacher RKL (`0.3179`, $R_{\mathrm{primary}}$ `+0.0038`), whereas `WU` (global clock retention, shrinking inner steps by `0.542×`) degraded both (`0.2816 / 0.3317`). In the unrounded single-outer `u160` replay probe (`runs/p0p5-single-outer-u160-20261210/v2/unweighted_keep_m.json` vs `unweighted_reset_m.json`, batch 10), `keep_m` aligned negatively with held-out directions (`-0.034` to `-0.018`) and amplified Initial RKL degradation by **2.10×** (`+0.8936` vs `+0.4249` m-nats).
3. **11-run LR sweep & RKL vs. FKL divergence (`B=256, S=16`, cap 16K)**: In [lr-and-solutions.md](../../experiments/learning-signal/loss-gradient/lr-and-solutions.md), the December 15 RKL run at $\eta = 10^{-5}$ (`qwen-rkl-lr1e-5-u160-20261215`) jumped from `0.6%` repetition (`47.0%` strict 24K at $\eta = 5 \times 10^{-6}$) to **95.0%** macro-averaged repetition across 6,160 Math5 responses (`5,781` repetition, `261` stop, `118` length; `2.5%` strict accuracy) at `u32`, yet recovered to **44.7%** strict (`17.8%` repetition) by `u160`. At identical nominal $B, S, \eta = 10^{-5}$, FKL exhibited `0.3%` repetition and `48.1%` strict accuracy at `u32` (rising later to `25.8%` and `22.5%` repetition at `u80` and `u160`), consistent with objective-dependent dynamics at `u32` while leaving direct measurement of feedback operators and Fisher geometry to E3. Note that `95.0%` measures per-response repetition termination, not run-level collapse probability $p_{\mathrm{collapse}}$.
4. **Late-stage noise explosion and batch-vs-updates trade-off**: Gradient probes in [coherence.csv](../../theory/data/outcome-response/coherence.csv) show $B_{\mathrm{noise}}$ rising **32.9×** from `12.7` (`u16`) to `419.0` (`u960`), driven by a `95.2%` drop in signal squared norm (`41.84 → 1.99`) and a `56.4%` rise in variance trace (`533.0 → 833.6`). In [weighted-targets.md](../../experiments/learning-signal/weighted-targets.md) (`Qwen3-1.7B-Base ← 30B-A3B`, MDPO `κ=1, η=0.1`, `Math5 n=16`, `cap=31,744`), equal response evaluations favored smaller batches with more updates (`E57 B=64`, 1,600 updates, no repetition stop: `29.9%` vs `E81 B=256`, 400 updates, repetition stop enabled: `26.5%`), while equal update counts favored `E82 B=256` (`31.2%` at 4× responses, single run per condition with execution-version differences preserved). In [switch.csv](../../manuscript/kl-diagnostics/data/switch.csv) (`u480 → u640`, $B=64$), held-out risk ordered as $R_{S=1} < R_{S=2} < R_{S=8}$ (`+4.83 m-nats` gap for $S=8$ vs online).
5. **Muon `.95` vs. `.80`**: At `u160` (backbone LR $3 \times 10^{-6}$, `qwen-rkl-muon-m95-u160-20261216` vs `qwen-rkl-muon-m80-u160-20261216`), lowering $\mu: 0.95 \to 0.80$ cut late gradient clipping by `51.4%` (`37 → 18`), reduced median gradient norm by `25.9%` (`1.82 → 1.35`), and yielded `46.5%` vs `45.5%` strict accuracy (`+1.03 pp`, paired CI `[-0.53, +2.48] pp`), directionally consistent with MiniMax-M4[^minimax26] while remaining statistically inconclusive without displacement matching.

### 5.2 Falsification Protocols (Preregistered Future Experiments)

To test each theoretical mechanism causally without confounding, five preregistered experiments will be executed (all reporting same-batch KL, $R_{\mathrm{primary}}$, and strict free-generation metrics):

- **E1 (Three-arm reuse vs. refresh separation)**: Starting from a unified `u480` checkpoint ($B=64$, $T=8$ updates, 8 independent rollout seeds, identical optimizer state), E1 will compare **Arm A (Reuse)** (refresh every 8 steps, reuse 1 batch 8×), **Arm B (Frozen-policy fresh)** (refresh every 8 steps, resample an independent batch from $\pi_{\phi_0}$ every step), and **Arm C (Fully fresh)** (refresh and resample every step), across both frozen-$P$ and dynamic-AdamW branches. Because nonlinear dynamics can alter $M$ across histories, E1 will decompose and report $(\Delta_{\mathrm{mean}}, \Delta_{\mathrm{cov}}, \Delta_{\mathrm{nonlinear}})$ alongside $\Delta_{\mathrm{reuse}}$ and $\Delta_{\mathrm{refresh}}$ (noting Arms B/C consume more rollouts to isolate mechanism; compute efficiency is tested in E5).
- **E2 (Variance law and Lyapunov validation)**: (i) _L0 synthetic suite_ (high-replicate cheap Monte Carlo): will test $(4)$ and $(5)$ ($r \neq 0$), nonzero initial covariance, $S \times \beta$ EMA grids, state-dependent vs. open-loop schedules, 2D non-normal transient amplification, and the nonlinear binary RKL construction; (ii) _L1/L2 LLM short window_: will use the 8-seed E1 trajectories with shrinkage covariance along preregistered directions to diagnose $(3)$ and $(7)$. Recognizing that 8 Gaussian seeds carry $\approx 53.5\%$ variance RSE ($\sqrt{2/7}$), the LLM component serves as an early diagnostic with wide confidence intervals.
- **E3 (Matched-Scale Falsification Design and multi-$B$ grid)**: Let $x_1 = \eta, x_2 = S\eta, x_3 = S\eta/B, x_4 = S\eta/\sqrt{B}$. Because three controls $(\eta, S, B)$ satisfy the exact algebraic identity $x_4^2 = x_2 x_3$ ($\log x_4 = \frac{1}{2}(\log x_2 + \log x_3)$), four mutually orthogonal interventions are algebraically impossible. Instead, at anchor $A$ ($\eta=10^{-5}, S=16, B=256$), E3 will run five matched-scale arms with pre-registered model rankings: $B$ ($\eta=5\times 10^{-6}, S=32, B=256$; $\eta \times 0.5$ only), $C$ ($\eta=10^{-5}, S=8, B=128$; $S\eta \times 0.5$, $S\eta/\sqrt{B} \times 1/\sqrt{2}$), $D$ ($\eta=10^{-5}, S=16, B=512$; $S\eta/B \times 0.5$, $S\eta/\sqrt{B} \times 1/\sqrt{2}$), and $E$ ($\eta=10^{-5}, S=8, B=64$; fixing $S\eta/\sqrt{B}$ while shifting $S\eta \times 0.5$ and $S\eta/B \times 2$). E3 will pair these arms with a 19-point 2D $\eta \times S$ grid augmented by multi-$B$ validation points and cross-$B$ held-out predictions (separating fixed-outer vs. fixed-update endpoints) while logging $\bar{D}_S, \kappa_S, \chi_D$, and EOS/repetition competing-risk hazards.
- **E4 (Boundary momentum arms, $S \times \lambda$ interaction, and Muon decay)**: At $\epsilon=10^{-6}, S=16$ ($\ge 3$ seeds), E4 will test M0–M3 separately on (a) a **fixed-normalization branch** comparing empirical $f(\lambda)$ against the theoretical quadratic curve $(14)$ on a fine $\lambda$ grid, and (b) a **mass-corrected $(15)$ / dynamic-AdamW branch** quantifying regret between $\lambda_{\mathrm{quad}}^\star$ and empirical optima, plus `WU` comparison, $S \in \{1,4,16\} \times \{\text{M1, M3}\}$ interaction, component-swap intervention, and **Muon $\mu=0.95$ with $\lambda_n \in \{0.064, 0.5, 1.0\}$ vs. global $\mu=0.80$** while reporting polar direction shifts, $\sigma_{\min}$/effective rank, Newton–Schulz error, and matched $\chi_D$.
- **E5 (Compute-budgeted static $S^\star$ and adaptive `(S_n, \lambda_n)` schedules)**: Across three budgets $\mathcal{B}_1 < \mathcal{B}_2 < \mathcal{B}_3$ ($\ge 3$ seeds; 5 seeds on primary runs + second model family), E5 will test Proposition 1 against static $S \in \{1,2,4,8,16\}$ and evaluate a 7-arm Level 2 suite using an isolated $\mathcal{D}_{\mathrm{cal}}$ buffer and charging all calibration, HVP, teacher, rollout, and scoring GPU-seconds: pre-selected $S_{\mathrm{static}}^\star$ (from held-out validation, separated from post-hoc `Best static` oracle), High→Low ($16\to 8\to 4\to 2$), Low→High, **Simple Heuristic** (adjusting $S$ solely from recent held-out gain and $\chi_D$ threshold), **Algorithm 1**, **Reversed Algorithm 1**, and **Shuffled Algorithm 1** (permuting full $(S_n, \lambda_n)$ pairs), reporting matched-histogram, matched-GPU-seconds, and budget-truncated paired comparisons.

### 5.3 Failure Cases and Boundaries

Following `writing.md` S.10, we foreground observed failures, analytical counterexamples, and pre-registered failure hypotheses:

**Observed generation and transfer failures (with cross-run separation).** In the December 15 RKL run at $\eta=10^{-5}$ (`qwen-rkl-lr1e-5-u160-20261215`), the first outer reduced Initial and Teacher RKL from `0.3880` and `0.4053` to `0.2983` and `0.3840`, the subsequent training rollout hit the 16K cap on `57.8%` of responses, and independent 24K evaluation at `u32` recorded `95.0%` repetition termination and `2.5%` strict accuracy. A separate December 7 short-run probe at the same nominal $(\eta=10^{-5}, S=16, B=256)$ (`runs/qwen-lr-probe-20261207/full-rkl-lr1e-5`) showed `0.3007 / 0.3871` at `u16` and `62.9%` training cap hits, yet only `6.3%` repetition (`46.3%` strict) at `u32`. This wide divergence (`6.3%` vs `95.0%`) under identical nominal hyperparameters reinforces modeling run-level collapse probability $p_{\mathrm{collapse}}$ rather than assuming a single deterministic threshold (while requiring configuration/implementation audits before attributing the gap to seed variance alone). Conversely, Muon `.80` achieved `0.4%` repetition (`46.5%` strict) while AdamW `.90` achieved `48.5%` strict despite `5.6%` repetition, and global $\epsilon=10^{-6}$ cut repetition termination by `76.8%` (`6.37% → 1.48%`) at `u160` while worsening Teacher RKL (`0.3097 → 0.3202`).

**Analytical counterexamples.** Theorems 1, 3, and 4 establish three analytical boundaries for naive scaling rules: (i) in oscillatory directions ($-1 < a < 0, S \ge 2$), $R(S,a) < 1$ so reuse _reduces_ variance; (ii) under benign feedback ($0 \le r < 1$), $\eta_{\sup}(S) \ge 2/h$ for all $S$ (and $-1 \le r < 1$ remains stable on $0 < \eta < 1/h$), refuting unconditional $\eta_{\max} \propto 1/S$; and (iii) frozen second moments with $\beta_1 = 0$ contract exponentially rather than guaranteeing uniform-in-$S$ persistent linear drift.

**Scheduler failure hypotheses.** In E3, high-$(\eta, S)$ regions may exhibit spectral-stability versus sequence-level collapse decoupling ($\rho(M_{S,\lambda}) < 1$ alongside generation collapse). In E5, if $\mathcal{D}_{\mathrm{cal}}$ mismatches the live trajectory during rapid phase transitions, if weak contraction ($r \to 1^-$) maximizes $\kappa^2 L r^{L-1}\|\Delta M\|_2$ in Proposition 2, or if Algorithm 1 fails to beat the Simple Heuristic or static baselines under matched GPU-seconds, Level 2 claims will be retracted in favor of Level 1 and the five-theorem dynamical analysis.

---

## 6. Related Work

**On-policy distillation and rollout reuse.** On-policy distillation aligns a student with a frozen teacher along student-generated prefixes to mitigate exposure bias relative to static supervision[^gkd24] [^minillm24] [^distillm24] [^decouple26] [^opdsurvey26]. Recent methods explore entropy-aware weighting, truncated horizons, mixed proposals, variance-guided reuse, asynchronous caching, and anchored multi-step reuse to lower rollout costs[^eopd26] [^ropd26] [^stopd26] [^encore26] [^revo26] [^asyncopd26] [^savor26] [^lspd26] [^topd26] [^mpopd26] [^esr26] [^sh26] [^dropd26] [^gammaopd26]. In parallel, Song et al. (2026)[^song26] analyze $S\eta$-driven collapse in asynchronous GRPO with action importance sampling. By contrast, full-vocabulary OPD computes analytical expectations over the vocabulary without action-level IS weights, leaving prefix occupancy staleness, correlated batch noise, and optimizer memory as the governing mechanisms unified here.

**Performative dynamics, asynchronous delays, and variance scaling.** Training on policy-dependent prefix distributions connects OPD to performative prediction, delayed stochastic approximation, random reshuffling, and OPD learning dynamics[^srikant19] [^perdomo20] [^drusvyatskiy23] [^whyopd26] [^opddyn26] [^whichtok26] [^faillearn26] [^dd26] [^rr20] [^rrmom24] [^domingo22]. While Wu et al. (2022)[^wu22] establish delay-adaptive step sizes under asynchronous gradient lags, full-vocabulary OPD recomputes student logits at every inner step while freezing only prefix visitation, yielding a two-argument operator $H - \Gamma$ that permits $S$-independent stability when $-1 \le r < 1$; we identify strong anti-phase feedback ($r < -1$), non-normal transient amplification, and coherent normalized displacement as distinct sufficient mechanisms that can produce inverse-reuse safety scales. Separately, gradient-noise-scale, critical-batch-size, and competing-risks studies characterize stationary, RLVR, and length-budget scaling[^mccandlish18] [^malladi22] [^cbs25] [^bansal26] [^noneucgns26] [^varrlvr26] [^muoncbs25] [^powerlines25] [^ownval26] [^eos26] [^stable26] [^crater26]; we couple correlated within-batch noise directly with policy feedback via $R_\gamma(S,N)$ and formulate conditional three-boundary safety certificates.

**Non-stationary optimizer memory and post-training preconditioning.** Momentum restarts, selective resets, output-layer $\epsilon$ damping, and spectral preconditioning have been studied across convex optimization, deep RL, continual learning, and LLM post-training[^kingma15] [^loshchilov19] [^balles18] [^odono15] [^lucas19] [^zhuang20] [^asadi23] [^lyle23] [^dohare24] [^ellis24] [^liang24] [^xie24] [^taniguchi24] [^pagliardini25] [^spam25] [^more25] [^kunstner24] [^zhang24] [^rofin26]. In particular, Asadi et al. (2023)[^asadi23] §4.3 systematically compare $m$-only, $v$-only, dual, and no resets (finding $v$-reset drives gains in offline Rainbow DQN); Ellis et al. (2024)[^ellis24] contrast `Adam-Rel` (retaining $m,v$, resetting $t$) against `Adam-MR` (resetting $m,v,t$); Huang et al. (2025)[^spam25] reset both moments periodically with clipping and warmup; Zhu et al. (2026)[^gradcap26] pair single-step `Reset-m` diagnostics with full-training SGD/Adam benchmarks; and heavy-tail output-embedding works explain why global $\epsilon$ trades backbone speed against unseen-token drift[^deafening26] [^regeps26] [^rocktok26] [^mols26] [^mukherjee26] [^anhuo26] [^pion26] [^poetx26] [^minimax26] [^rloptim26]. Rather than discarding $v_t$, resetting $t$ while keeping stale $m_t$, or lowering global $\beta_1/\mu$, we isolate cross-outer retention $\lambda_n$ with effective-mass normalization $q_{n,s}$, derive $\lambda^\star$ under fixed normalization, and delineate its nonlinear approximation boundaries under mass-corrected AdamW and Muon.

---

## 7. Conclusion and Discussion

Reframing full-vocabulary OPD around prefix occupancy staleness, within-batch correlated noise, and within- versus cross-outer optimizer memory separates exact linear state-space predictions from conditional optimizer extensions and empirical hypotheses. Within our exact linear analysis, $R(S,a)$ and $M_{S,\lambda}$ explain why batch size $B$ regulates stochastic fluctuations without eliminating coherent drift, why benign frozen feedback ($-1 \le r < 1$) refutes unconditional $1/S$ spectral laws while strong anti-phase feedback ($r < -1$) induces $1/S$ thresholds without IS weights, and why decoupling within-batch smoothing ($\beta_1/\mu$) from cross-outer retention ($\lambda_n$) avoids trading same-batch variance smoothing for stale cross-batch carryover.

Three limitations define open directions. First, Theorems 2 and 5 are exact only under local linearization and fixed normalization; extending finite-horizon Lyapunov guarantees to coupled dynamic second moments $v_t$, AdamW mass-dependent denominators $q_{n,s}(\lambda)$, and multi-step nonlinear polar dynamics $\operatorname{msign}$ in Muon remains open. Second, generation failures such as transient repetition spikes depend on nonlinear autoregressive competing-risk hazards that linear spectral stability $\rho(M_{S,\lambda}) < 1$ alone cannot detect, motivating sequence-level diagnostics paired with $\chi_D$. Third, executing E1–E5 across model families under matched GPU-seconds is required to determine empirically where the adaptive Level 2 scheduler improves over tuned static reuse and simple drift-based heuristics.

---

## Appendix A: Mathematical Proofs

**Appendix Contents:** [A.1 Theorem 1 Proof](#a1-theorem-1-proof) · [A.2 Theorem 2 Proof](#a2-theorem-2-proof) · [A.3 Theorem 3 Proof](#a3-theorem-3-proof) · [A.4 Theorem 4 Proof](#a4-theorem-4-proof) · [A.5 Theorem 5 Proof](#a5-theorem-5-proof) · [A.6 Propositions 1–2 Proofs](#a6-propositions-12-proofs) · [B.1 Prefix IS](#b1-prefix-importance-sampling) · [B.2 AdamW Scaling & Subspace](#b2-adamw-scaling-and-subspace)

| Evidence Tier   | Claims Included                                                                                                                                   | Mathematical Status                                                                       |
| :-------------- | :------------------------------------------------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------- |
| **Exact**       | $R(S,a)$, $R_\gamma(S,N)$, pure-noise EMA, augmented matrix $M_{S,\lambda}$, scalar spectral classification, fixed-norm quadratic $\lambda^\star$ | Exact within linearized discrete-time state-space model                                   |
| **Conditional** | Three-boundary certificate $(11)$–$(12)$, AdamW three-regime scaling, Muon Fréchet linearization, Algorithm 1 surrogate error                     | Valid under explicit sub-Gaussian, frozen-$v$, or $\sigma_{\min} \ge \sigma_0$ hypotheses |
| **Empirical**   | Repetition-spike mechanism, held-out transfer loss attribution, dynamic optimal $\lambda_n$, compute scheduling gains                             | Historical anchors (Section 5.1) + planned falsification suite (Section 5.2)              |

### A.1 Theorem 1 Proof

**Effective reuse bound $(3)$.** Let $\bar{e} := \frac{1}{S}\sum_{s=0}^{S-1} e_s$. Under second-order stationarity ($\operatorname{Var}(e_s) = \sigma_u^2/B$, $\operatorname{Cov}(e_s, e_t) = \frac{\sigma_u^2}{B}\rho_{|s-t|}$),
$$\operatorname{Var}(\bar{e}) = \frac{1}{S^2}\left[\sum_{s=0}^{S-1}\operatorname{Var}(e_s) + 2\sum_{0 \le s < t \le S-1}\operatorname{Cov}(e_s, e_t)\right] = \frac{\sigma_u^2}{BS}\left[1 + 2\sum_{k=1}^{S-1}\left(1 - \frac{k}{S}\right)\rho_k\right] = \frac{\sigma_u^2}{BS} S_{\mathrm{eff}}.$$
Non-negativity of variance gives $S_{\mathrm{eff}} \ge 0$ (attained e.g. at $S=2, \rho_1=-1$, where $N_{\mathrm{eff}} = \infty$), and $|\rho_k| \le 1$ gives $S_{\mathrm{eff}} \le 1 + 2\sum_{k=1}^{S-1}(1 - k/S) = S$.

**Scalar finite-horizon ratio $(4)$.** In $x_{t+1} = a x_t - \eta \xi_t$ ($|a|<1$), unrolling **Fresh** ($S=1$) over $NS$ steps yields $x_{NS}^{\mathrm{fresh}} = a^{NS} x_0 - \eta \sum_{j=0}^{NS-1} a^{NS-1-j} \xi_j$. By independence across steps,
$$V_f(NS) = \frac{\eta^2 \sigma^2}{B}\sum_{j=0}^{NS-1} a^{2j} = \frac{\eta^2 \sigma^2}{B}\cdot\frac{1 - a^{2NS}}{1 - a^2}.$$
Under **Reuse**, holding $\xi_n$ fixed for $S$ steps gives $x_{n+1,0} = a^S x_{n,0} - \eta \frac{1-a^S}{1-a}\xi_n$, and unrolling $N$ independent outers gives $x_{N,0}^{\mathrm{reuse}} = a^{NS} x_0 - \eta \frac{1-a^S}{1-a}\sum_{n=0}^{N-1} a^{S(N-1-n)}\xi_n$. By independence across outers,
$$V_r(NS) = \frac{\eta^2 \sigma^2}{B}\cdot\frac{(1-a^S)^2}{(1-a)^2}\sum_{n=0}^{N-1} a^{2Sn} = \frac{\eta^2 \sigma^2}{B}\cdot\frac{(1-a^S)^2}{(1-a)^2}\cdot\frac{1 - a^{2NS}}{1 - a^{2S}}.$$
Dividing cancels $1 - a^{2NS} > 0$ identically; factoring $1 - a^{2S} = (1-a^S)(1+a^S)$ and $1 - a^2 = (1-a)(1+a)$ yields $R(S,a) = \frac{1+a}{1-a}\frac{1-a^S}{1+a^S}$. Taking $N\to\infty$ preserves the same ratio since $a^{2NS} \to 0$. Subtracting $1$ gives
$$R(S,a) - 1 = \frac{2(a - a^S)}{(1-a)(1+a^S)}.$$
Since $|a| < 1$, $(1-a)(1+a^S) > 0$. Clearly $a = 0$ or $S = 1$ gives $R(S,a) = 1$. For $S \ge 2$: if $0 < a < 1$, $a > a^S$ so $R(S,a) > 1$; if $-1 < a < 0$, then $a < 0$ while $a^S > 0$ (even $S$) or $a < a^S < 0$ (odd $S \ge 3$), giving $a - a^S < 0$ and $R(S,a) < 1$.

**Regime asymptotics.** For $0 < a < 1$: when $S\eta h = S(1-a) \ll 1$, $a^S = 1 - S\eta h + O((S\eta h)^2)$ yields $R(S,a)/S \to 1$ and $V_r(NS) = \frac{\eta^2\sigma^2}{B(1-a^2)}(1-a^{2NS})R(S,a) \approx \frac{\eta\sigma^2}{2Bh}S(1-a^{2NS})$; in the pre-mixing limit $NS\eta h \ll 1$, $1 - a^{2NS} \approx 2NS\eta h$, giving $V_r(NS) \approx \frac{N(S\eta)^2\sigma^2}{B}$. Conversely, fixing $a \in (0,1)$ and taking $S \to \infty$ gives $a^S \to 0$, hence $R(S,a) \to \frac{1+a}{1-a}$ and $V_{r,\infty} \to \frac{\eta^2\sigma^2}{B(1-a^2)}\frac{1+a}{1-a} = \frac{\eta^2\sigma^2}{B(1-a)^2} = \frac{\sigma^2}{Bh^2}$.

**Feedback correction $(5)$.** When $\Gamma = \gamma \neq 0$, Fresh obeys $x_{t+1} = M_1 x_t - \eta \xi_t$ ($M_1 = 1-\eta(h-\gamma)$) and Reuse obeys $x_{n+1,0} = M_S x_{n,0} - \eta \frac{1-a^S}{1-a}\xi_n$ ($M_S = r + (1-r)a^S$). For $|M_1|, |M_S| < 1$, repeating the geometric sums gives $V_f^\gamma(NS) = \frac{\eta^2\sigma^2}{B}\frac{1-M_1^{2NS}}{1-M_1^2}$ and $V_r^\gamma(NS) = \frac{\eta^2\sigma^2}{B}\frac{(1-a^S)^2}{(1-a)^2}\frac{1-M_S^{2N}}{1-M_S^2}$. Dividing and substituting $\frac{(1-a^S)^2}{(1-a)^2} = R(S,a)\frac{1-a^{2S}}{1-a^2}$ yields $(5)$. $\blacksquare$

### A.2 Theorem 2 Proof

**Part 1 (Pure-noise EMA, batch count, and three drift-noise MSE models).** For identical within-outer noise $\xi_{n,s} \equiv \xi_n$ and $\lambda_n = 1$, unrolling $m_{n,s+1}^{(\xi)} = \beta m_{n,s}^{(\xi)} + (1-\beta)\xi_n$ over $s=0,\dots,S-1$ gives
$$m_{n,S}^{(\xi)} = \beta^S m_{n-1,S}^{(\xi)} + (1-\beta)\left(\sum_{j=0}^{S-1}\beta^j\right)\xi_n = \beta^S m_{n-1,S}^{(\xi)} + (1-\beta^S)\xi_n.$$
Taking stationary variance ($\operatorname{Var}(m_{n,S}^{(\xi)}) = \operatorname{Var}(m_{n-1,S}^{(\xi)})$) via cross-outer independence of $\xi_n$ yields $\operatorname{Var}(m_{n,S}^{(\xi)}) = \beta^{2S}\operatorname{Var}(m_{n,S}^{(\xi)}) + (1-\beta^S)^2\frac{\sigma^2}{B}$, hence $\operatorname{Var}(m_{n,S}^{(\xi)}) = \frac{1-\beta^S}{1+\beta^S}\frac{\sigma^2}{B}$ (with $\sigma^2 = \operatorname{tr}(\Sigma)$ for vectors). Equating this to $\frac{\sigma^2}{B N_{\mathrm{batch}}^{\mathrm{eff}}}$ defines $N_{\mathrm{batch}}^{\mathrm{eff}} = \frac{1+\beta^S}{1-\beta^S}$. For linear inner mean drift $u_t = u_0 + td$, steady-state EMA expectation $\mathbb{E}[m_t] = (1-\beta)\sum_{k=0}^\infty \beta^k (u_t - kd) = u_t - \frac{\beta}{1-\beta}d$ gives squared bias $(\frac{\beta}{1-\beta})^2 \|d\|^2$; adding the outer-end reused noise variance gives $\operatorname{MSE}_{\mathrm{end}}(\beta, S) = \frac{1-\beta^S}{1+\beta^S}\frac{\sigma^2}{B} + (\frac{\beta}{1-\beta})^2\|d\|^2$ (whereas i.i.d. per-step noise gives variance factor $\frac{1-\beta}{1+\beta}$, and outer-boundary mean drift $d_{\mathrm{out}}$ gives lag $(\frac{\beta^S}{1-\beta^S})^2 \|d_{\mathrm{out}}\|^2$).

**Part 2 (Augmented transition and conditional Lyapunov recursion).** Substituting $\widehat{g}_{n,s} = b + H x_{n,s} - \Gamma x_{n,0} + \xi_{n,s}$ and $c = 1-\beta$ into $(2)$ yields
$$m_{n,s+1} = c H x_{n,s} + \beta m_{n,s} - c\Gamma x_{n,0} + c(b + \xi_{n,s}),$$
$$x_{n,s+1} = (I - \eta c P H) x_{n,s} - \eta\beta P m_{n,s} + \eta c P \Gamma x_{n,0} - \eta c P (b + \xi_{n,s}).$$
In terms of $z_{n,s} = [x_{n,s}^\top, m_{n,s}^\top]^\top$, $z_{n,s+1} = A z_{n,s} + E x_{n,0} + L(b + \xi_{n,s})$. Applying $z_{n,0} = R_{\lambda_n} y_n$ and $x_{n,0} = J y_n$, unrolling $s = 0,\dots,S_n-1$ gives $(7)$. By $\mathcal{F}_n$-measurability of $y_n, M_n, d_{S_n}, K_{n,s}$ and decomposition $\zeta_n = b_n^{\mathrm{reuse}} + \widetilde{\zeta}_n$ with $\mathbb{E}[\widetilde{\zeta}_n \mid \mathcal{F}_n] = 0$, we obtain $\mathbb{E}[y_{n+1} \mid \mathcal{F}_n] = M_n y_n + d_{S_n} + b_n^{\mathrm{reuse}}$ and $\operatorname{Cov}(y_{n+1} \mid \mathcal{F}_n) = \operatorname{Cov}(\zeta_n \mid \mathcal{F}_n) = Q_n^{\mathcal{F}}$.

- For state-dependent schedules, applying the law of total covariance gives $V_{n+1} = \mathbb{E}[\operatorname{Cov}(y_{n+1}\mid\mathcal{F}_n)] + \operatorname{Cov}(\mathbb{E}[y_{n+1}\mid\mathcal{F}_n]) = \mathbb{E}[Q_n^{\mathcal{F}}] + \operatorname{Cov}(M_n y_n + d_{S_n} + b_n^{\mathrm{reuse}})$.
- For open-loop schedules with $b_n^{\mathrm{reuse}} = 0$, $M_n, d_{S_n}, K_{n,s}$ are deterministic and $\operatorname{Cov}(y_n, \zeta_n) = \mathbb{E}[(y_n-\mu_n)\mathbb{E}[\zeta_n^\top \mid \mathcal{F}_n]] = 0$, giving $\mu_{n+1} = M_n \mu_n + d_{S_n}$ and $V_{n+1} = M_n V_n M_n^\top + Q_n$; iterating static $(S,\lambda)$ $N$ times gives $V_N$. $\blacksquare$

### A.3 Theorem 3 Proof

**Staleness norm note.** Unrolling $(2)$ gives $\theta_{n,s} - \phi_n = -\eta \sum_{j=0}^{s-1} P m_{n,j+1}$, so $\|\theta_{n,s}-\phi_n\| \le \eta s D$ and $L_\phi$-Lipschitzness of $G(\theta, \cdot)$ gives $\|\delta_{n,s}^{\mathrm{stale}}\| \le L_\phi \eta s D$.

**Parts 1–3 (Scalar classification).** Unrolling $x_{n,s+1} = a x_{n,s} + \eta\gamma x_{n,0}$ over $S$ steps with $1-a = \eta h$ and $r = \gamma/h$ gives $x_{n,S} = [a^S + \frac{\eta\gamma}{1-a}(1-a^S)]x_{n,0} = [r + (1-r)a^S]x_{n,0} = M_S x_{n,0}$.

- _Case $-1 \le r < 1$:_ For $0 < \eta h < 1$, $0 < a^S < 1$, so $M_S$ is a strict convex combination of $r \ge -1$ and $1$, hence $-1 < M_S < 1$ for every $S \ge 1$ (with $r=-1$ hitting $M_S = -1$ at $\eta h = 1$). When $0 \le r < 1$, $|M_S| < 1 \iff -\frac{1+r}{1-r} < a^S < 1$. For even $S$, $a^S \ge 0 > -\frac{1+r}{1-r}$ holds automatically, so $|M_S| < 1 \iff -1 < a < 1 \iff 0 < \eta < 2/h$. For odd $S$, $a < 1$ ensures $a^S < 1$, while $a^S > -\frac{1+r}{1-r}$ gives $0 < \eta < \frac{1 + (\frac{1+r}{1-r})^{1/S}}{h} \ge \frac{2}{h}$. For $-1 < r < 0$ and odd $S$, $0 < \frac{1+r}{1-r} < 1$ yields $\eta_{\sup}(S) = \frac{1 + (\frac{1+r}{1-r})^{1/S}}{h} < \frac{2}{h}$ (e.g., $r=-1/2, S=1 \implies \eta_{\sup} = \frac{4}{3h}$). For momentum with $\gamma=0, \lambda=1$, $M_{S,1} = A^S$ has $\rho(M_{S,1}) < 1 \iff \rho(A) < 1$; the characteristic polynomial $z^2 - [1+\beta-\eta p(1-\beta)h]z + \beta = 0$ satisfies Jury's conditions ($1-\mathrm{tr}+\det = \eta p(1-\beta)h > 0$, $1-\det = 1-\beta > 0$, $1+\mathrm{tr}+\det = 2(1+\beta) - \eta p(1-\beta)h > 0$) iff $0 < \eta p h < \frac{2(1+\beta)}{1-\beta}$, independent of $S$.
- _Case $r < -1$:_ Along $0 < \eta h < 1$ ($0 < a^S < 1$), $M_S < 1$ holds automatically while $M_S > -1 \iff a^S > \frac{-1-r}{1-r} \in (0,1)$, yielding $\eta < \eta_c(S) = \frac{1}{h}[1 - (\frac{-1-r}{1-r})^{1/S}]$. Writing $(\frac{-1-r}{1-r})^{1/S} = e^{-c_r/S}$ with $c_r = \log\frac{1-r}{-1-r} > 0$ gives $S\eta_c(S) = \frac{S(1-e^{-c_r/S})}{h} \to \frac{c_r}{h}$. With fixed $\beta < 1$ bounded away from $1$ and $\eta = q/S$ ($q \in (0, q_{\max}]$), let $e_s := m_s - (hx_s - \gamma x_0)$. Then $e_{s+1} = \beta e_s + h\eta p m_{s+1}$. By discrete Grönwall boundedness on $x_s, m_s$ uniformly over $q \in (0, q_{\max}]$ and unit initial states, $|e_s| \le \beta^s |e_0| + O(\frac{\eta}{1-\beta})$, so $\eta\sum_{s=0}^{S-1}|e_s| = O(S^{-1})$ uniformly. Substituting $m_{s+1}$ into $x_{s+1} = x_s - \eta p(h x_s - \gamma x_0) - \eta p \beta e_s$ yields $x_S = [r+(1-r)(1-qph/S)^S]x_0 + O(S^{-1}) = f(q)x_0 + O(S^{-1})$ and $m_S = (hf(q)-\gamma)x_0 + O(S^{-1})$, giving the uniform limit $M_{S,\lambda}(q/S)$. The limiting matrix has eigenvalues $\{0, f(q)\}$; since $f(q)$ decreases strictly from $f(0) = 1$ through $(-1, 1)$ on $0 < q < q_c := \frac{1}{ph}\log\frac{1-r}{-1-r}$ and $f(q_c) = -1$ with $f'(q_c) \neq 0$, eigenvalues remain strictly inside the unit disk on every compact subinterval of $(0, q_c)$ for sufficiently large $S$ (while near $q=0$, $f'(0) = -(1-r)ph < 0$ ensures $|1 + q f'(0)| < 1$), ruling out earlier instability and yielding first critical threshold $\eta_c(S) = q_c/S + O(S^{-2})$.
- _Case $r \ge 1$:_ If $r=1$, $M_S = 1 + 0 = 1$ identically. If $r > 1$, for $0 < \eta h < 1$, $0 < a^S < 1$ implies $M_S = 1 + (r-1)(1-a^S) > 1$, so no stable interval adjacent to $\eta = 0$ exists ($\eta_c = 0$). Outside $(0, 1/h)$ for even $S$, disconnected outer-stable intervals can still appear, as verified by $r=2, h=1, S=2, \eta=2.5$ ($a=-1.5$, $M_2 = 2 - (-1.5)^2 = -0.25$).

**Part 4 (IS-free RKL construction & non-normal counterexample).** Consider a 2-token binary sequence with step-1 student logit $k\theta$ ($k > 0$, teacher logit $0$), step-1 action $A \in \{-1, +1\}$ with $\Pr_\phi(A=+1) = \sigma(k\phi)$, and step-2 student logit $\theta$ with conditional teacher logit $z_T(A) = -c A$. Using the Bernoulli RKL derivative $\partial_z D_{\mathrm{KL}}(\mathrm{Bern}(\sigma(z))\,\|\,\mathrm{Bern}(\sigma(z_T))) = \sigma'(z)(z - z_T)$, summing over $t=1,2$ under behavioral $\phi$ gives
$$G(\theta,\phi) = k^2\sigma'(k\theta)\theta + \sigma'(\theta)\big[\theta + c\tanh(k\phi/2)\big].$$
At $(0,0)$, $G(0,0) = 0$, $H = \partial_1 G(0,0) = \frac{k^2+1}{4}$, and $\Gamma = -\partial_2 G(0,0) = -\frac{ck}{8}$, so $r = \Gamma/H = -\frac{ck}{2(k^2+1)}$. Choosing $c > \frac{2(k^2+1)}{k}$ yields $r < -1$ and hence $\eta_c(S) = \Theta(1/S)$ without IS weights (e.g., $k=1, c=6 \implies H=\frac{1}{2}, r=-\frac{3}{2}, \lim_{S\to\infty} S\eta_c(S) = 2\log 5$). Finally, for the 2D non-normal system $H=hI, \Gamma = h\begin{bmatrix} 0 & K \\ 0 & 0 \end{bmatrix}$ ($h>0, 0<\eta h<1, \beta=0$), $M_S = \begin{bmatrix} a^S & K(1-a^S) \\ 0 & a^S \end{bmatrix}$ has $\rho(M_S) = a^S < 1$ and $M_S^n = \begin{bmatrix} a^{Sn} & n K a^{S(n-1)}(1-a^S) \\ 0 & a^{Sn} \end{bmatrix}$, which amplifies $x_0 = (0, b)^\top$ transiently to $x_{S,1} = Kb(1-a^S) \ge R$ ($0 < R < Kb$) when $\eta \ge \frac{1 - (1-R/(Kb))^{1/S}}{h} = \frac{-\log(1-R/(Kb))}{hS} + O(S^{-2})$ before decaying exponentially as $n \to \infty$. $\blacksquare$

### A.4 Theorem 4 Proof

**Part 1 (Coherent displacement and directional collapse).** From $\theta_k - \theta_0 = -\eta\sum_{s=0}^{k-1} u_s$ and $\|v\|_* = 1$, the triangle inequality gives $\|\theta_k - \theta_0\| \le \eta\sum_{s=0}^{k-1}\|u_s\| \le D k\eta$, while $-\langle v, \theta_k - \theta_0\rangle = \eta\sum_{s=0}^{k-1}\langle v, u_s\rangle \ge d k\eta$ implies $\|\theta_k - \theta_0\| \ge -\langle v, \theta_k - \theta_0\rangle \ge d k\eta$. If $D S\eta < R_{\mathrm{in}}$, all $k \le S$ satisfy $\|\theta_k - \theta_0\| < R_{\mathrm{in}}$, preventing collapse. If no step $k < S$ exits, $-\langle v, \theta_S - \theta_0\rangle \ge d S\eta$; thus $d S\eta \ge R_{\mathrm{out}}$ forces $\theta_S \in \mathcal{C}$, yielding $\frac{R_{\mathrm{in}}}{DS} \le \eta_c(S) \le \frac{R_{\mathrm{out}}}{dS}$. For Muon with $\|a\|_2 = \|b\|_2 = 1$, $\|Q_s\|_2 = 1$ gives $\|\Delta W\|_2 \le c_\ell S\eta$, and $a^\top Q_s b \ge \kappa > 0$ gives $\|\Delta W\|_2 \ge |a^\top \Delta W b| \ge c_\ell \kappa S\eta$. For EOS hazard survival, if $\pi_\theta(\mathrm{EOS}\mid h) \le p_+(q)$ on all reachable non-terminal prefixes, iterating conditional expectations over $L$ tokens yields the one-sided lower bound $\Pr_\theta(T > L) \ge (1 - p_+(q))^L$; adding the lower hazard bound $p_-(q) \le \pi_\theta(\mathrm{EOS}\mid h)$ gives $(1 - p_+(q))^L \le \Pr_\theta(T > L) \le (1 - p_-(q))^L$, which approximates $p_{\mathrm{cap}}(q) \approx \exp[-L e^{z_0 - k_{\mathrm{EOS}} q}]$ when EOS hazard concentrates tightly in the rare-EOS regime.

**Internal Linear-Model Bridge Lemma (connecting Theorems 1–3 to Theorem 4).** _Consider the contracting scalar recursion $X_{n+1} = m X_n + b_n + \zeta_n$ ($|m| < 1$) initialized at deterministic $X_0$, with deterministic drift inputs $|b_j| \le b_{\max}$ and conditionally sub-Gaussian innovations $\mathbb{E}[e^{t \zeta_n} \mid \mathcal{F}_n] \le \exp(t^2 q_S / 2)$. Iterating expectations gives $|\mathbb{E} X_n| \le |m|^n |X_0| + \sum_{j=0}^{n-1} |m|^{n-1-j} |b_j|$, and iterating $\mathbb{E}[e^{t Z_{n+1}}] = \mathbb{E}[e^{t m Z_n} \mathbb{E}[e^{t \zeta_n} \mid \mathcal{F}_n]] \le e^{t^2 q_S/2} \mathbb{E}[e^{t m Z_n}]$ for $Z_n := X_n - \mathbb{E} X_n$ yields sub-Gaussian variance proxy $v_n^2 \le q_S \frac{1 - |m|^{2n}}{1 - |m|^2}$. Setting $m = a^S$ ($a = 1-\eta h$), $b_n = 0$, and $q_S = \frac{\eta^2\sigma^2}{B}(\frac{1-a^S}{1-a})^2$ strictly recovers Theorem 1's unmixed ($v_n^2 \lesssim n(S\eta)^2\sigma^2/B$) and mixed ($v_n^2 \lesssim S\eta\sigma^2/(2Bh)$) sub-Gaussian proxies for $(11)$–$(12)$._

**Part 2 (Three-boundary safety certificate).** By the triangle inequality, $|X_n| \ge R$ and $|\mu_n| \le D S\eta$ imply $|Z_n| \ge R - D S\eta$ (valid for $D S\eta < R$). Since $Z_n$ is zero-mean sub-Gaussian with variance proxy $v_n^2 \le K \frac{S\eta}{B}$, Chernoff's bound gives for each $n \in \{1,\dots,N\}$:
$$\Pr(|X_n| \ge R) \le \Pr(|Z_n| \ge R - D S\eta) \le 2\exp\!\left(-\frac{(R - D S\eta)^2 B}{2 K S\eta}\right).$$
Applying a union bound over $n = 1,\dots,N$ yields $\Pr(\max_{1\le n\le N}|X_n| \ge R) \le 2N\exp(-\frac{(R-DS\eta)^2 B}{2KS\eta})$, which is at most $\delta$ whenever $D S\eta + \sqrt{\frac{2 K S\eta}{B}\log\frac{2N}{\delta}} < R$ (alongside $\eta < C_{\mathrm{step}}$). Choosing any $\alpha \in (0,1)$ and requiring $D S\eta \le \alpha R$ and $\sqrt{\frac{2KS\eta}{B}\log\frac{2N}{\delta}} \le (1-\alpha)R$ together with $\eta < C_{\mathrm{step}}$ immediately yields $(12)$. $\blacksquare$

### A.5 Theorem 5 Proof

**Part 1 (Quadratic criterion $\lambda^\star$ and surrogate error).** Under fixed preconditioner, fixed normalization, and $(7)$, substituting $z_{n,0} = [x_{n,0}^\top, (\lambda m_{n-1,S_{n-1}})^\top]^\top$ into $x_{n+1} = J z_{n,S}$ separates $x_{n+1}(\lambda) = x_{n+1}(0) + \lambda J A^S [0,\; m_{n-1,S_{n-1}}^\top]^\top = x_0^+ + \lambda d_n$ for a fixed innovation realization. Expanding $R_\nu(x_0^+ + \lambda d_n)$ around $x_0^+$ with PSD surrogate $\widehat{K}_\nu \succeq 0$ and taking conditional expectation given $\mathcal{F}_n$ yields surrogate objective $f_{\mathrm{surr}}(\lambda) = -\lambda A_n + \frac{\lambda^2}{2} C_n$, minimized on $[0,1]$ at $\lambda_{\mathrm{quad},n}^\star = \operatorname{clip}_{[0,1]}(A_n / C_n)$ ($C_n > 0$), with $f_{\mathrm{surr}}(1) < f_{\mathrm{surr}}(0) \iff A_n > C_n/2$ and boundary solutions $\{1\}$ ($C_n=0, A_n>0$), $\{0\}$ ($C_n=0, A_n<0$), or $[0,1]$ ($A_n=C_n=0$). On smooth $R_\nu$ with $L_K$-Lipschitz Hessian, $\mathbb{E}[R_\nu(x_0^+ + \lambda d_n) - R_\nu(x_0^+) \mid \mathcal{F}_n]$ differs from $f_{\mathrm{surr}}(\lambda)$ by at most $\frac{\lambda^2}{2}\mathbb{E}[\|\nabla^2 R_\nu(x_0^+) - \widehat{K}_\nu\| \|d_n\|^2 \mid \mathcal{F}_n] + \frac{L_K}{6}\lambda^3\mathbb{E}[\|d_n\|^3 \mid \mathcal{F}_n]$.

**Part 2 (Effective-mass closed form).** Unrolling $q_{n,s+1} = \beta q_{n,s} + (1-\beta)$ from $q_{n,0} = \lambda_n q_{n-1,S_{n-1}}$ yields $q_{n,s} = 1 - \beta^s + \beta^s \lambda_n q_{n-1,S_{n-1}}$ prior to step $s$, and $q_{n,s+1} = 1 - \beta^{s+1} + \beta^{s+1}\lambda_n q_{n-1,S_{n-1}}$ for the update denominator of $m_{n,s+1}$. By induction, $q_{n,s+1}$ equals the exact scalar sum of weights on all historical and current gradients in $m_{n,s+1}$. Setting $\lambda_k \equiv 1$ with $q_{0,0}=0$ recovers $1 - \beta^t$; setting $\lambda_n = 0$ recovers $1 - \beta^{s+1}$. Relative to `noWU`, `WU` multiplies step $s$ by $\frac{1-\beta^{s+1}}{1-\beta^t}$, averaging $\frac{1}{16}\sum_{k=1}^{16}(1-0.9^k) = 0.542$ in the mature global-clock limit $1-\beta^t \to 1$.

**Part 3 (Nesterov Muon expansion).** From $m_{n,s+1} = \mu m_{n,s} + (1-\mu)\widehat{g}_{n,s}$ and $m_{n,0} = \lambda_n m_{n-1,S_{n-1}}$,
$$m_{n,s+1} = \lambda_n \mu^{s+1} m_{n-1,S_{n-1}} + (1-\mu)\sum_{j=0}^s \mu^{s-j}\widehat{g}_{n,j}.$$
Substituting this into $d_{n,s} = (1-\mu)\widehat{g}_{n,s} + \mu m_{n,s+1}$ isolates $(1-\mu) + \mu(1-\mu) = 1-\mu^2$, giving
$$d_{n,s} = \lambda_n \mu^{s+2} m_{n-1,S_{n-1}} + (1-\mu^2)\widehat{g}_{n,s} + (1-\mu)\sum_{j=0}^{s-1}\mu^{s+1-j}\widehat{g}_{n,j}.$$

**Part 4 (Polar Fréchet derivative and nonlinear endpoint remainder).** Let $M \in \mathbb{R}^{m \times n}$ with $m \ge n$ (wide matrices follow by transpose) have full column rank and polar decomposition $M = Q H$, where $Q^\top Q = I_n$ and $H = (M^\top M)^{1/2} \succ 0$ with $\sigma_{\min}(M) \ge \sigma_0 > 0$. Differentiating $M = QH$ and $Q^\top Q = I_n$ along perturbation $E$ gives $E = D Q \cdot H + Q \cdot D H$ and $Q^\top D Q + (D Q)^\top Q = 0$. Writing $D Q = (I - Q Q^\top) D Q + Q \Omega$ with skew-symmetric $\Omega = Q^\top D Q$ ($\Omega^\top = -\Omega$), left-multiplying $E = D Q \cdot H + Q \cdot D H$ by $(I - QQ^\top)$ yields $(I - QQ^\top) D Q = (I - QQ^\top) E H^{-1}$, while multiplying by $Q^\top$ and subtracting the transpose eliminates symmetric $DH$ to yield the Sylvester equation $H\Omega + \Omega H = Q^\top E - E^\top Q$. Hence
$$D\operatorname{polar}_M[E] = (I - Q Q^\top) E H^{-1} + Q \Omega,$$
which satisfies $\|D\operatorname{polar}_M[E]\| \lesssim \|E\|/\sigma_0$ and local second-order remainder $\|\operatorname{polar}(M+E) - \operatorname{polar}(M) - D\operatorname{polar}_M[E]\| \lesssim \|E\|^2/\sigma_0^2$ in Frobenius/spectral norm whenever $\|E\| \ll \sigma_0$. Near rank-deficient points ($\sigma_0 \to 0$) uniform smoothness fails; moreover, $\operatorname{msign}(cM) = \operatorname{msign}(M)$ requires $c > 0$, finite-step Newton–Schulz incurs truncation error, and multi-step composition yields a nonlinear endpoint $x(\lambda) = x(0) + \lambda d + \frac{1}{2}\lambda^2 e + o(\lambda^2)$ whose risk expansion $R_\nu(x(\lambda)) - R_\nu(x(0)) = \lambda\nabla R_\nu^\top d + \frac{1}{2}\lambda^2(d^\top K_\nu d + \nabla R_\nu^\top e) + o(\lambda^2)$ contains the omitted $\nabla R_\nu^\top e$ term. $\blacksquare$

### A.6 Propositions 1–2 Proofs

**Proposition 1.** Substituting $x = J y_N$ into $R_\nu(x) = R_0 + b_\nu^\top x + \frac{1}{2}x^\top K_\nu x$ and using $\mathbb{E}[x^\top K_\nu x] = \mathbb{E}[x]^\top K_\nu \mathbb{E}[x] + \operatorname{tr}(K_\nu \operatorname{Cov}(x))$ alongside $\operatorname{tr}(K_\nu J V_N J^\top) = \operatorname{tr}(J^\top K_\nu J V_N) = \operatorname{tr}(\widetilde{K} V_N)$ yields $\mathcal{J}_{\mathcal{B}}(S)$; subtracting two schemes $i, j$ cancels identical $(\mu_0, V_0, N, M, d)$ terms, leaving $\frac{1}{2}\operatorname{tr}[\widetilde{K}(V_i - V_j)]$. In the scalar continuous relaxation (with deterministic $x_0$, quadratic risk $x^2$ centered at equilibrium, no affine offset), $\mathcal{J}(S) = x_0^2 D(S) + W(S)[1 - D(S)]$ with $D'(S) = -k T'(S) D(S)$ differentiates to $\mathcal{J}'(S) = -k T'(S) D(S)[x_0^2 - W(S)] + W'(S)[1 - D(S)]$, where $W'(S) = V_{f,\infty}\frac{1+a}{1-a}\frac{-2a^S \log a}{(1+a^S)^2} > 0$ ($V_{f,\infty}>0$). Setting $\mathcal{J}'(S) = 0$ gives $(17)$, and $x_0^2 \le W(S)$ makes $\mathcal{J}'(S) > 0$. The discrete pairwise condition follows directly by differencing $\mathcal{J}(S_2) - \mathcal{J}(S_1)$. For compute-optimal batch size under $A, C, D, c_0, c_1 > 0$, interior $B$, and inactive LR safety constraints, maximizing per-cost gain $\frac{\eta A - \frac{\eta^2}{2}(C + D/B)}{c_0 + c_1 B}$ at $\eta = \eta^\star(B) = \frac{A}{C + D/B} = \eta_\infty^\star \frac{B}{B + B_{\mathrm{crit}}}$ ($\eta_\infty^\star := A/C$) yields $\frac{A^2}{2C}\frac{B}{(B+B_{\mathrm{crit}})(c_0+c_1 B)}$; minimizing $(B + B_{\mathrm{crit}})(c_0 + c_1 B)/B = c_1 B + c_0 B_{\mathrm{crit}}/B + c_0 + c_1 B_{\mathrm{crit}}$ gives $B_{\mathrm{compute}}^\star = \sqrt{\frac{c_0}{c_1} B_{\mathrm{crit}}}$.

**Proposition 2.** (i) Let $(S^\star, \lambda^\star) \in \arg\min_{(S,\lambda) \in \mathcal{F}_{\mathrm{feas}}} \mathcal{J}(S,\lambda)$. From $\widehat{\mathcal{J}}(\widehat{S},\widehat{\lambda}) + \alpha\widehat{\mathrm{SE}}(\widehat{S},\widehat{\lambda}) \le \widehat{\mathcal{J}}(S^\star,\lambda^\star) + \alpha\widehat{\mathrm{SE}}(S^\star,\lambda^\star)$ and $|\widehat{\mathcal{J}} - \mathcal{J}| \le \varepsilon$, $\mathcal{J}(\widehat{S},\widehat{\lambda}) - \mathcal{J}(S^\star,\lambda^\star) \le 2\varepsilon + \alpha\,\mathrm{SE}_{\max}$. (ii) Under non-normal power bounds $\|M^l\|_2, \|\widehat{M}^l\|_2 \le \kappa r^l$ ($\kappa \ge 1, r \in (0,1)$), the telescoping identity $\widehat{M}^j - M^j = \sum_{l=0}^{j-1} \widehat{M}^l \Delta M M^{j-1-l}$ gives $\|\widehat{M}^j - M^j\|_2 \le \sum_{l=0}^{j-1} \kappa^2 r^{j-1}\|\Delta M\|_2 = \kappa^2 j r^{j-1}\|\Delta M\|_2$. Decomposing $\widehat{M}^j \widehat{Q} (\widehat{M}^\top)^j - M^j Q (M^\top)^j = \widehat{M}^j \Delta Q (\widehat{M}^\top)^j + (\widehat{M}^j - M^j) Q (\widehat{M}^\top)^j + M^j Q (\widehat{M}^j - M^j)^\top$ and summing $j=0,\dots,L-1$ yields the covariance propagation bound with prefactors $\kappa^2$ and $\kappa^3$. $\blacksquare$

---

## Appendix B: Conditional Extensions

### B.1 Prefix Importance Sampling

Full-vocabulary OPD eliminates action-level IS weights at the current token position. If an off-policy extension explicitly reweights trajectories using historical prefix probabilities, **provided the target policy $\pi_\theta$ is fixed inside the expectation, support coverage holds ($\pi_\phi(y_j \mid h_j) > 0$ whenever $\pi_\theta(y_j \mid h_j) > 0$), and prefixes $h_j$ are sequentially measurable**, the exact unbiased prefix weight at depth $t$ is $w_t = \prod_{j<t} \frac{\pi_\theta(y_j \mid h_j)}{\pi_\phi(y_j \mid h_j)}$, whose variance equals $\chi^2(P_t \Vert B_t) = \exp(D_2(P_t \Vert B_t)) - 1$ with asymptotic $\mathrm{ESS}/N = \exp(-D_2(P_t \Vert B_t))$ (see [prefix-is.md](../../theory/prefix-is.md)). Because the main Paper 2 theory and algorithms operate purely in the IS-free regime ($w_t \equiv 1$), prefix-IS degradation lies outside our primary scope and is tracked only as a secondary diagnostic.

### B.2 AdamW Scaling and Subspace

**Conditional three-regime AdamW batch scaling.** For a coordinate gradient $\widehat{g} = \mu + \frac{\sigma}{\sqrt{B}}Z$ ($\mathbb{E}[Z]=0, \operatorname{Var}(Z)=1$), **assuming stationary mixed second moments and a locally frozen denominator** $\sqrt{\widehat{v}}+\epsilon \approx \sqrt{\mu^2 + \sigma^2/B} + \epsilon$ (and noting $\beta_1$-dependent temporal smoothing):

1. _Noise-dominated ($\sigma/\sqrt{B} \gg \max(|\mu|, \epsilon)$)_: With $\beta_1 = 0$ and frozen $P \approx \sqrt{B}/\sigma$, $\Delta\theta \approx -\eta(\frac{\mu\sqrt{B}}{\sigma} + Z)$ gives expected signal displacement $\propto \eta\sqrt{B}$ and per-step variance $\approx \eta^2$ (yielding $V_{\mathrm{Adam,freeze}} \approx \frac{S\eta\sigma}{2h\sqrt{B}}$, i.e., $S\eta/\sqrt{B}$ variance scaling under frozen noise-dominated $P$, rather than unconditional $\eta \propto 1/\sqrt{B}$).
2. _Signal-dominated ($|\mu| \gg \max(\sigma/\sqrt{B}, \epsilon)$)_: $\Delta\theta \approx -\eta\,\mathrm{sign}(\mu)$, independent of $B$ in expectation.
3. _Damping-dominated ($\epsilon \gg \max(|\mu|, \sigma/\sqrt{B})$)_: In `exp.md` §4.2, $93.1\%$ of shared `embed_tokens/lm_head` vocabulary rows were unseen across 21.05M tokens, and on those unseen rows the median second moment was $\sqrt{\widehat{v}_t} = 2.31 \times 10^{-11}$, reducing updates to linear SGD with step $\eta/\epsilon$ and motivating selective $\epsilon$ damping on output rows (47.5%–65.2% of displacement energy concentrated on unseen tokens at $\epsilon=10^{-8}$)[^deafening26] [^regeps26].

**Low-rank subspace estimation for Algorithm 1.** For billion-parameter LLMs, $U \in \mathbb{R}^{d\times r}$ ($r \ll d$) is constructed via online QR over recent calibration gradients, parameter displacements, and Rademacher probes on $\mathcal{D}_{\mathrm{cal}}$. Curvature $H_U \in \mathbb{R}^{r \times r}$ is estimated via central-difference HVPs along columns of $U$; feedback $\widehat{\Gamma}_U \in \mathbb{R}^{r \times r}$ is estimated at fixed $\theta_{\mathrm{ref}}$ from $m \ge r$ behavioral shifts stacked as $\Delta G, \Delta\Phi \in \mathbb{R}^{r \times m}$ ($\Delta G = U^\top[G(\theta_{\mathrm{ref}}, \phi^{(k)}) - G(\theta_{\mathrm{ref}}, \theta_{\mathrm{ref}})]_{k=1}^m$, $\Delta\Phi = U^\top[\phi^{(k)} - \theta_{\mathrm{ref}}]_{k=1}^m$) via ridge regression $\widehat{\Gamma}_U = -\Delta G\,\Delta\Phi^\top(\Delta\Phi\,\Delta\Phi^\top + \tau I_r)^{-1}$ ($\tau > 0$, requiring full-rank excitation $\operatorname{rank}(\Delta\Phi) = r$ for identifiability); and $C_{st,U} \in \mathbb{R}^{r \times r}$ is estimated from independent batch replicates with PSD projection.

---

## 交付规划与审稿防线（Internal Blueprint Notes; Remove Before Submission）

### 图表布局与执行顺序

**主文精简图表布局（5 图 + 2 表）**：

|     编号     | 图表内容                                                                                                  | 核心论证功能                                         |
| :----------: | :-------------------------------------------------------------------------------------------------------- | :--------------------------------------------------- |
| **Figure 1** | 全词表 OPD 因果链（标注 Exact/Conditional/Empirical）+ $\beta_1$ 去动量分离图                             | 建立动机：批内拟合与留出改善分离                     |
| **Figure 2** | E1 三臂分离（A/B/C）+ $(\Delta_{\mathrm{mean}}, \Delta_{\mathrm{cov}}, \Delta_{\mathrm{nonlinear}})$ 分解 | 解耦策略刷新与同批复用效应                           |
| **Figure 3** | Theorem 1 $R(S,a)$（含 $a<0$ 振荡区）+ $R_\gamma(S,N)$ + 实测 $y=x$ 散点                                  | 验证精确方差律与 $N_{\mathrm{batch}}^{\mathrm{eff}}$ |
| **Figure 4** | E3 匹配尺度五臂 / 2D $\eta \times S$ + multi-$B$ 网格 + E4 AdamW/Muon 边界干预                            | 检验 Theorem 3–4 条件安全与 Theorem 5 边界           |
| **Figure 5** | 固定算力静态 $S^\star$ + Algorithm 1 vs Simple Heuristic / Reversed / Shuffled                            | 验证 Level 1 理论与 Level 2 调度价值                 |
| **Table 1**  | E4 动量四臂（M0–M3）、$S\times\lambda$ 交互与 Muon `.95` 边界衰减总表                                     | 检验 Theorem 5 固定归一化 vs 质量校正与 Muon 边界    |
| **Table 2**  | E5 静态最优、启发式、Algorithm 1、反向/打乱调度与自由生成能力总表                                         | 汇总算力效率、预算超支率与多 seed 统计显著性         |

**三阶段最小执行顺序**：(1) 在 `u480` 上完成 E1 三臂、E2 合成与 8-seed 方差诊断、以及 E4 固定归一化与动态 AdamW/Muon 边界衰减对照；(2) 完成 E3 匹配尺度五臂、19 点二维 $\eta \times S$ + multi-$B$ 网格与 $S\times\lambda$ 交互；(3) 在三档预算与第二模型家族上执行 E5 静态、简单启发式与自适应 $(S_n, \lambda_n)$ 调度对照。

### 审稿防线预案

| 潜在审稿质疑                                          | 内置精确防线                                                                                                                                                                                                                                               |
| :---------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| “已有 `Song et al. (2026)` 的 $S\eta$ 崩塌律。”       | 本文锁定 **无动作 IS 的全词表 OPD**，用 Theorem 3 证伪无条件 $1/S$ 谱界，构造无 IS 可实现例，并用 Theorem 4 条件拆解 $S\eta$、$S\eta/B$ 与 $\eta$。                                                                                                        |
| “清 $m$ 保 $v$ 并非首次提出。”                        | 第 1.2 节与第 6 节正面引用 `Zhu et al. (2026)`（含完整训练对照）、`Asadi et al. (2023)`（§4.3 选择性重置）、`Ellis et al. (2024)`（`Adam-Rel` vs `Adam-MR`）、`SPAM`、`MoRE`，将贡献钉死在跨 outer 部分保留 $\lambda^\star$ 二次判据与有效质量 $q_{n,s}$。 |
| “复用 batch 的梯度并非鞅差无偏。”                     | 第 2.1 节与 Theorem 2 主动排除鞅差假设，显式引入聚合创新条件偏差 $b_n^{\mathrm{reuse}}$，并在 E1/E2 实测外推残差。                                                                                                                                         |
| “Muon 非线性 `msign` 与质量校正打破闭式仿射。”        | 第 4.1 节与 Appendix A.5 明确三层级区分，给出 $q(\lambda)$ 分式反例、polar Fréchet 导数（$\sigma_{\min} \ge \sigma_0$）及省略二阶端点项 $\nabla R_\nu^\top e$，仅将 $(14)$ 作为非线性代理初始化。                                                          |
| “自适应调度胜出可能只是选对了平均 $S$ 或靠复杂估计。” | 第 5.2 节设置同直方图 **Reversed / Shuffled**、**Simple Heuristic** 与同 GPU-seconds / 预算截断多重对照，并按第 5.3 节预设 Level 2 退化收缩规则。                                                                                                          |

---

## References

[^gkd24]: Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, Olivier Bachem. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)

[^minillm24]: Yuxian Gu, Li Dong, Furu Wei, Minlie Huang. MiniLLM: Knowledge Distillation of Large Language Models. ICLR 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)

[^distillm24]: Jongwoo Ko, Sungnyun Kim, Tianyi Chen, Se-Young Yun. DistiLLM: Towards Streamlined Distillation for Large Language Models. ICML 2024. [arXiv:2402.03898](https://arxiv.org/abs/2402.03898)

[^decouple26]: Decoupling KL and Trajectories in On-Policy Distillation. arXiv 2026. [arXiv:2605.16826](https://arxiv.org/abs/2605.16826)

[^opdsurvey26]: A Formula-Driven Survey and Research Agenda for On-Policy Distillation. arXiv 2026. [arXiv:2606.22793](https://arxiv.org/abs/2606.22793)

[^eopd26]: Woogyeol Jin et al. Entropy-Aware On-Policy Distillation of Language Models (EOPD). ICML 2026. [arXiv:2603.07079](https://arxiv.org/abs/2603.07079)

[^topd26]: Trust Region Policy Distillation (TOP-D). arXiv 2026. [arXiv:2607.04751](https://arxiv.org/abs/2607.04751)

[^ropd26]: Hu et al. Teaching a Moving Student: Rethinking the Curriculum of On-Policy Distillation (R-OPD). arXiv 2026. [arXiv:2609.25048](https://arxiv.org/abs/2609.25048)

[^stopd26]: STOPD: Unbiased Truncated On-Policy Distillation. arXiv 2026. [arXiv:2610.21337](https://arxiv.org/abs/2610.21337)

[^encore26]: Yu Fei et al. Why Use Rollouts Only Once? Encore: Efficient On-Policy Distillation with Anchored Rollout Reuse. arXiv 2026. [arXiv:2612.20324](https://arxiv.org/abs/2612.20324)

[^revo26]: Yang et al. REVO: Rollout-Efficient Off-Policy Distillation via Variance-Guided Reuse. arXiv 2026. [arXiv:2609.37500](https://arxiv.org/abs/2609.37500)

[^asyncopd26]: AsyncOPD: Asynchronous On-Policy Distillation. arXiv 2026. [arXiv:2606.24143](https://arxiv.org/abs/2606.24143)

[^savor26]: SAVOR: Anchored Multi-Step Distillation. arXiv 2026. [arXiv:2609.24141](https://arxiv.org/abs/2609.24141)

[^lspd26]: LSPD / LSPD-RB: Least-Squares Policy Distillation with Replay. arXiv 2026. [arXiv:2609.35505](https://arxiv.org/abs/2609.35505)

[^mpopd26]: Chen et al. Proposing Better Rollouts for On-Policy Distillation (MPOPD). arXiv 2026. [arXiv:2610.36477](https://arxiv.org/abs/2610.36477)

[^esr26]: Zhou et al. Less is More (ESR). arXiv 2026. [arXiv:2605.27028](https://arxiv.org/abs/2605.27028)

[^sh26]: Rethinking Supervision Scaling in On-Policy Distillation (SH-OPD). arXiv 2026. [arXiv:2611.20687](https://arxiv.org/abs/2611.20687)

[^dropd26]: Dr. OPD: High-Rollout On-Policy Distillation. arXiv 2026. [arXiv:2609.38025](https://arxiv.org/abs/2609.38025)

[^gammaopd26]: GammaOPD: Discounted Temporal Credit Assignment in On-Policy Distillation. arXiv 2026. [arXiv:2609.16937](https://arxiv.org/abs/2609.16937)

[^song26]: Song et al. Scaling Laws for Collapse in Asynchronous GRPO. arXiv 2026. [arXiv:2607.01083](https://arxiv.org/abs/2607.01083)

[^srikant19]: R. Srikant, Lei Ying. Finite-Time Error Bounds For Linear Stochastic Approximation and TD Learning. COLT 2019. [arXiv:1902.00923](https://arxiv.org/abs/1902.00923)

[^perdomo20]: Juan C. Perdomo, Tijana Zrnic, Celestine Mendler-Dünner, Moritz Hardt. Performative Prediction. ICML 2020. [arXiv:2002.06673](https://arxiv.org/abs/2002.06673)

[^wu22]: Xuyang Wu, Sindri Magnússon, Hamid Reza Feyzmahdavian, Mikael Johansson. Delay-adaptive Step-sizes for Asynchronous Learning. ICML 2022.

[^drusvyatskiy23]: Dmitriy Drusvyatskiy, Lin Xiao. Stochastic Optimization with Decision-Dependent Distributions. Mathematics of Operations Research, 2023. [arXiv:2011.11173](https://arxiv.org/abs/2011.11173)

[^whyopd26]: Zhao, Zhao, Zuo, Zhan. Why On-Policy Distillation Sometimes Fails: Vanishing Learning Signals. arXiv 2026. [arXiv:2610.11247](https://arxiv.org/abs/2610.11247)

[^opddyn26]: Hong et al. Learning Dynamics of On-Policy Distillation. arXiv 2026. [arXiv:2611.08016](https://arxiv.org/abs/2611.08016)

[^whichtok26]: Which Tokens, in What Order, and How Fast? arXiv 2026. [arXiv:2611.23397](https://arxiv.org/abs/2611.23397)

[^faillearn26]: When Students Fail to Learn from Teachers. arXiv 2026. [arXiv:2611.27125](https://arxiv.org/abs/2611.27125)

[^dd26]: Piskorz, Berthon, van der Schaar. On-Policy or Off-Policy Learning? A Systematic Study of Distillation Dynamics. arXiv 2026. [arXiv:2609.35259](https://arxiv.org/abs/2609.35259)

[^rr20]: Konstantin Mishchenko, Ahmed Khaled, Peter Richtárik. Random Reshuffling: Simple Analysis with Vast Improvements. NeurIPS 2020. [arXiv:2006.05988](https://arxiv.org/abs/2006.05988)

[^rrmom24]: Random Reshuffling with Momentum. arXiv 2024. [arXiv:2404.18452](https://arxiv.org/abs/2404.18452)

[^domingo22]: Carles Domingo-Enrich. Power Spectral Density Analysis of SGD, Random Reshuffling, and Momentum. arXiv 2022. [arXiv:2206.00632](https://arxiv.org/abs/2206.00632)

[^mccandlish18]: Sam McCandlish, Jared Kaplan, Dario Amodei, OpenAI Dota Team. An Empirical Model of Large-Batch Training. arXiv 2018. [arXiv:1812.06162](https://arxiv.org/abs/1812.06162)

[^malladi22]: Sadhika Malladi, Kaifeng Lyu, Abhishek Panigrahi, Sanjeev Arora. On the SDEs and Scaling Rules for Adaptive Gradient Algorithms. NeurIPS 2022. [arXiv:2205.10287](https://arxiv.org/abs/2205.10287)

[^cbs25]: Merrill et al. Critical Batch Size Revisited. arXiv 2025. [arXiv:2505.23971](https://arxiv.org/abs/2505.23971)

[^bansal26]: Bansal, Mohri, Abreu, Alvarez-Melis, Kakade. Critical Batch Size for LLM Policy Optimization. arXiv 2026. [arXiv:2612.07110](https://arxiv.org/abs/2612.07110)

[^noneucgns26]: Non-Euclidean Gradient Noise Scales. arXiv 2026. [arXiv:2602.03001](https://arxiv.org/abs/2602.03001)

[^varrlvr26]: Variance-Aware Baselines and Adaptive Learning Rates for RLVR. arXiv 2025. [arXiv:2511.23310](https://arxiv.org/abs/2511.23310)

[^muoncbs25]: Sato et al. Convergence Bounds for Muon and Critical Batch Size Scaling. arXiv 2025. [arXiv:2507.01598](https://arxiv.org/abs/2507.01598)

[^powerlines25]: Bergsma et al. Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training. arXiv 2025. [arXiv:2505.13738](https://arxiv.org/abs/2505.13738)

[^ownval26]: Every Batch Is Its Own Validation Set. arXiv 2026. [arXiv:2610.00436](https://arxiv.org/abs/2610.00436)

[^eos26]: Yang et al. When EOS Tokens Disagree. arXiv 2026. [arXiv:2609.20511](https://arxiv.org/abs/2609.20511)

[^stable26]: Luo et al. Demystifying OPD / Stable-OPD. arXiv 2026. [arXiv:2604.08527](https://arxiv.org/abs/2604.08527)

[^crater26]: Jiang, Fang, Yu. Right, Wrong, or Unfinished: A Competing Risks Framework for Language-Model Reasoning under Token Budgets (CRATER). arXiv 2026. [arXiv:2611.05860](https://arxiv.org/abs/2611.05860)

[^kingma15]: Diederik P. Kingma, Jimmy Ba. Adam: A Method for Stochastic Optimization. ICLR 2015. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)

[^loshchilov19]: Ilya Loshchilov, Frank Hutter. Decoupled Weight Decay Regularization. ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)

[^balles18]: Lukas Balles, Philipp Hennig. Dissecting Adam: The Sign, Magnitude and Variance of Stochastic Gradients. ICML 2018. [arXiv:1705.07774](https://arxiv.org/abs/1705.07774)

[^odono15]: Brendan O'Donoghue, Emmanuel Candès. Adaptive Restart for Accelerated Gradient Schemes. Foundations of Computational Mathematics, 2015. [arXiv:1204.3982](https://arxiv.org/abs/1204.3982)

[^lucas19]: James Lucas, Shengyang Sun, Richard Zemel, Roger Grosse. Aggregated Momentum: Stability Through Passive Damping. ICLR 2019. [arXiv:1804.00325](https://arxiv.org/abs/1804.00325)

[^zhuang20]: Juntang Zhuang, Tommy Tang, Yifan Ding, Sekhar Tatikonda, Nicha Dvornek, Xenophon Papademetris, James Duncan. AdaBelief Optimizer: Adapting Stepsizes by the Belief in Observed Gradients. NeurIPS 2020. [arXiv:2010.07468](https://arxiv.org/abs/2010.07468)

[^asadi23]: Kavosh Asadi, Rasool Fakoor, Shoham Sabach. Resetting the Optimizer in Deep RL: An Empirical Study. NeurIPS 2023. [arXiv:2306.17833](https://arxiv.org/abs/2306.17833)

[^lyle23]: Clare Lyle, Zeyu Zheng, Evgenii Nikishin, Bernardo Avila Pires, Razvan Pascanu, Will Dabney. Understanding Plasticity in Neural Networks. ICML 2023. [arXiv:2303.01486](https://arxiv.org/abs/2303.01486)

[^dohare24]: Shibhansh Dohare, J. Fernando Hernandez-Garcia, Qingfeng Lan, Parash Rahman, A. Rupam Mahmood, Richard S. Sutton. Loss of Plasticity in Deep Continual Learning. Nature 2024.

[^ellis24]: Benjamin Ellis, Matthew T. Jackson, Chris Lu, Jakob N. Foerster. Adam on Local Time: Addressing Nonstationarity in RL with Relative Adam Timesteps. arXiv 2024. [arXiv:2412.17113](https://arxiv.org/abs/2412.17113)

[^liang24]: Kaizhao Liang, Lizhang Chen, Bo Liu, Qiang Liu. Cautious Optimizers: Improving Training with One Line of Code. arXiv 2024. [arXiv:2411.16085](https://arxiv.org/abs/2411.16085)

[^xie24]: Xingyu Xie, Pan Zhou, Huan Li, Zhouchen Lin, Shuicheng Yan. Adan: Adaptive Nesterov Momentum Algorithm for Faster Optimizing Deep Models. IEEE TPAMI 2024. [arXiv:2208.06677](https://arxiv.org/abs/2208.06677)

[^taniguchi24]: Shohei Taniguchi et al. ADOPT: Modified Adam Can Converge with Any $\beta_2$ with the Optimal Rate. NeurIPS 2024. [arXiv:2411.02853](https://arxiv.org/abs/2411.02853)

[^pagliardini25]: Matteo Pagliardini, Pierre Ablin, David Grangier. The AdEMAMix Optimizer: Better, Faster, Older. ICLR 2025. [arXiv:2409.03137](https://arxiv.org/abs/2409.03137)

[^spam25]: Tianjin Huang, Shiwei Liu, et al. SPAM: Spike-Aware Adam with Momentum Reset for Stable LLM Training. arXiv 2025. [arXiv:2501.06842](https://arxiv.org/abs/2501.06842)

[^more25]: Reset or Reuse? Understanding How Optimizer Memory Shapes Continual Mixture-of-Experts Learning (MoRE). OpenReview submission `iSadNiakMc` (public abstract/TLDR verified; full implementation details unverified locally).

[^kunstner24]: Frederik Kunstner, Robin Yadav, Alan Milligan, Mark Schmidt, Alberto Bietti. Heavy-Tailed Class Imbalance and Why Adam Outperforms Gradient Descent on Language Models. NeurIPS 2024. [arXiv:2402.19449](https://arxiv.org/abs/2402.19449)

[^zhang24]: Zhang et al. Why Transformers Need Adam: A Hessian Perspective. arXiv 2024. [arXiv:2402.16788](https://arxiv.org/abs/2402.16788)

[^rofin26]: Rofin, Varre, Flammarion. (How) Learning Rates Regulate Catastrophic Overtraining. COLM 2026. [arXiv:2604.13627](https://arxiv.org/abs/2604.13627)

[^gradcap26]: Siqi Zhu et al. From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation. arXiv 2026. [arXiv:2610.02179](https://arxiv.org/abs/2610.02179)

[^deafening26]: Han, Song, Park. A Deafening Silence: Catastrophic Forgetting Lives in the Output Embeddings of Tokens the Data Never Speaks. arXiv 2026. [arXiv:2610.09835](https://arxiv.org/abs/2610.09835)

[^regeps26]: A Registered Test of the Fixed-Trajectory Account of Adam's $\varepsilon$. arXiv 2026. [arXiv:2610.38169](https://arxiv.org/abs/2610.38169)

[^rocktok26]: Jiang et al. Cornerstones or Stumbling Blocks? Deciphering the Rock Tokens in On-Policy Distillation. arXiv 2026. [arXiv:2605.09253](https://arxiv.org/abs/2605.09253)

[^mols26]: Wen et al. MoLS: Module-wise Learning Rate Scaling via Gradient SNR. arXiv 2026. [arXiv:2605.05794](https://arxiv.org/abs/2605.05794)

[^mukherjee26]: Sagnik Mukherjee et al. Do We Need Adam? Surprisingly Strong and Sparse Reinforcement Learning with SGD in LLMs. arXiv 2026. [arXiv:2602.07729](https://arxiv.org/abs/2602.07729)

[^anhuo26]: Sunyoung An, Xiaoming Huo. Adaptive Optimizers Can Get a Policy Ranking Wrong: Momentum, Dependent Data, and a Two-Run Remedy. arXiv 2026. [arXiv:2611.01216](https://arxiv.org/abs/2611.01216)

[^pion26]: Shi, Li, Qiu, Wen, Buchholz, Liu. Pion: A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation. NeurIPS 2026. [arXiv:2605.12492](https://arxiv.org/abs/2605.12492)

[^poetx26]: Qiu et al. POET-X: Scalable Orthogonal Equivalence Training. ICML 2026. [arXiv:2603.05500](https://arxiv.org/abs/2603.05500)

[^minimax26]: MiniMax Team. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints. arXiv 2026. [arXiv:2612.11484](https://arxiv.org/abs/2612.11484)

[^rloptim26]: RLOptimBench: Is Your Optimizer Properly Designed for RLVR? OpenReview / ACL ARR 2026 (bibliographic details pending local full-text verification).
