# MirrorOPD 顶层论文选题、数学问题抽象与投稿蓝图（重构版）

2026-12-19（基于 `2026-12-18/19` 多轮数学与实证审计全面重构） · 资产索引：[科学问题追踪表](../experiments/offline-fkl-warmup/2026-12-19-OPD核心科学问题与理论解释追踪表.md) · [泛函缩放与平台机理报告](../experiments/offline-fkl-warmup/2026-12-18-OPD与离线FKL的泛函缩放律、噪声地板与滞后崩塌深度分析报告.md) · [稳态与非稳态文献深度综述](../experiments/offline-fkl-warmup/2026-12-19-稳态缩放律与非稳态OPD动力学理论文献深度综述.md) · [后训练统一几何理论与证明](theory/2026-12-17-后训练统一几何理论与证明.md) · [写作规范](writing.md)

本文面向顶会/顶刊投稿（ICML / NeurIPS / IEEE Trans. / SIAM），严格遵循 [writing.md](writing.md) 中的 **20 句优化/控制引言模板** 与 **Zhuang Liu Lab 写作准则**（读者优先、零过度声称、明确假设、Related Work 置于 Conclusion 之前、1 位小数精简精度、正面呈现反例与失败案例）。全文先按最新经审计通过的**三层条件统一理论**盘点实证与反例资产，再梳理四条正交范式与防撞车边界，对比三个论文方案，并给出最推荐方案的 **Abstract 草案、20 句 Introduction 骨架、完整章节布局（含图表与 P0 判决实验映射）**。

---

## 一、全仓研究资产与三层条件统一理论总盘点

过去两天的多轮数学重推与原始数据复算，清除了早期若干过度归因（例如将含崩塌档的 `24×` 拟合值当成普适噪声地板、将 16 条短前缀的 Rayleigh 商当成全模型凸盆地相变、将外生漂移 $\Delta^2/\eta^2$ 误套至内生 OPD），将全仓跨家族实验收束为一个更扎实、假设清晰、可直接证伪的**三层条件统一架构**（五条核心数学关系）：

1. **第一层（有限预算可迁移性与局部梯度异质性）**：由共同微观对象（条件残差 $g_h$、参数 Jacobian $J_h$、占用分布 $\mu_\theta$）定义局部梯度 $a_h = J_h^\top g_h$ 与二阶协方差 $\Sigma_a = \mathbb{E}_\mu[w_h^2 v_h v_h^\top] - FF^\top$；用逐检查点留出梯度投影能量捕获率 $\gamma_\nu(\mathcal{U}) = \|\Pi_{\mathcal{U}}g_\nu\|^2/\|g_\nu\|^2$ 与相对泄漏 $\epsilon$ 约束有限位移留出改善上界，并用矩阵 Rao–Blackwell 分解 $\Sigma_{\mathrm{CE}} - \Sigma_{\mathrm{FKL}} = \mathbb{E}_h[J_h^\top F(q_h)J_h] \succeq 0$ 刻画条件动作采样方差消除。
2. **第二层（有限时间随机半梯度与离散 `reuse` 动力学）**：在驻点邻域（$F(\theta_*)=0$）建立非对称半梯度雅可比 $DF(\theta_*) = H - \Gamma$（$\Gamma = -\operatorname{Cov}_{\mu_*}(a, s)$）、Cauchy–Schwarz 耦合界 $\|\Gamma\|_2 \le \sqrt{\|\Sigma_a\|_2 \|I_\mu\|_2}$，以及多轮外循环离散递推 $m_{n+1} = P_S m_n,\; V_{n+1} = P_S V_n P_S^\top + Q_S$；在附加稳定、充分混合与小步长条件下导出同批复用 $O(S\eta/B)$ 线性稳态噪声放大（分离部署频率与同批相关性）及噪声主导 AdamW 的 $1/\sqrt{B}$ 推论。
3. **第三层（固定留出与自由生成并行双读出）**：**3A 固定留出读出** $\Delta\bar{R}_\nu \approx r_\nu^\top m_N + \frac{1}{2}m_N^\top K_\nu m_N + \frac{1}{2}\operatorname{tr}(K_\nu V_N)$；**3B 自由生成任务读出** $\Delta J_C \approx -\eta \nabla J_C^\top M F$ 与严格预算分解 $A_\pi(C) = A_\pi(c) + W_\pi(c) Q_\pi(c, C)$，辅以自回归 KL 链式法则与 `Stop-Swap` 诊断。

| 理论层                          | 已有硬实证（1 位小数精简精度）                                                                                                                                                                                                                                                                                                                                                                                | 必须正面展示的反例与失败案例（`writing.md` S.10）                                                                                                                                                                                                                                                                                                                                                      |
| :------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **L1：可迁移性与异质性**        | 3 家族 41 组静态配对（39 条收敛）拟合残差比中位数：同尺寸纯 RL `1.5%`（`u320` 实际 `4.6%`）、同尺寸追加 SFT `9.9%`、跨尺寸 `35.9%–66.8%`；`JustRL` 方差降 `11.0×`；捕获率 $\gamma_\nu$ 在 `u0` 同处高位（`97.2%` vs `91.8%`），至 `warm128` 才分化为 `77.7%` vs `26.2%`；`u0` $S_0$ 同权重 FKL 比 RKL 的 $B_{\mathrm{simple}}$ 低 `9.2×`（`3.4` vs `31.8`）；`embedding_eps=1e-4` 砍掉 `12.7×` 未生成词漂移。 | **“大装小”照样卡平台**（`R1-7B ← 1.5B` 剩 `70.4%–79.8%`、`Qwen 1.7B ← 0.6B` 剩 `61.2%`）；固定 $S_0/T$ 跑 RKL 方差仍高达 `1,327.0 / 3,405.1`；后期同权重 `axis3` RKL/FKL 方差比仅 **`1.7×`**（否定 `12×` 为散度本征倍率）；外源 `30B MoE` 方差降 `>100×`；强 Capability Filter 被随机表 `100.0%` 记忆证伪。                                                                                            |
| **L2：半梯度与 `reuse` 动力学** | `67.7K` 离线 Full-FKL（`reuse=1`）在 `1e-5` 平滑压至 `train_fkl = 0.12`；小 LR `reuse=8→1` 占总 KL 仅 `1.8%` 却占续训边际降幅 **`86.3%`**，`S=2` 偏离线性插值仅 `+0.3 / -0.2 m-nats`（CI 含 0）；`reuse=16` 下 Online RKL 在 `1e-5` 爆发 `95.0%` 复读休克；等访问量下 `B256` 输给 `B64` `3.4–5.8 pp`（呼应 AdamW $1/\sqrt{B}$）。                                                                             | WSD `cd98` 末 10 批仅降 `1.3 m-nats`（占线性外推 `11.1%`，符合动态遗忘而非瞬时归零）；固定 `S=16` 扫 LR 不能单独区分 $f(\eta)$ 与 $g(S\eta)$；稳定区 RKL 噪声指数具严重预算依赖（`0.08` vs `0.28`）；`16×` 新轨迹覆盖（固定 16 步刷新）未见稳定收益（`4.7%` vs `4.5%`）；常驻降动量 `β1=0.9→0.8` 加快批内拟合却令 `Math5 -1.4 pp`、停机率跌 `11.5 pp`。                                                |
| **L3：双读出与两阶段边界**      | 41 组静态配对早期（`u≤128`）预测 `u320` 留出 RKL：三参数锚定式 MAE `6.2 m-nats`（降 `45.2%`），公平重参数化四参数 MAE `6.0 m-nats`；`Base` 起点离线 FKL 预热将在线 RKL（`u320`）从 `0.8%` 拉至 `33.5%`（`+32.7 pp`，`u640` 达 `34.6%`）；`cap=7K` 取得最低波动（`9.3e-3`）与最高 SNR（`+0.4`）。                                                                                                              | **`Inst` 离线 FKL 脱钩**：`train_fkl` 最低（`0.12`）但 `s24K` 仅 `38.1%–41.7%`、复读 `22.5%`（`1e-5` 内部 `s8K +2.7 pp` 而 `Late8 -1.5 pp`）；**`S_0` 预算反转**：单次 `s24K = 52.6%` 最高，但在 `s8K`（`39.7% vs 44.2%`）与 `Shared-24K`（`56.6% vs 59.0%`）输给 `Current`；`Stop-Swap` 统一停止概率后仍留 `90.3%` 差距；`Base Cold` 与 `Inst Cold` 短前缀 `SAM=0.9` 与负曲率几乎相同却差 `47.8 pp`。 |

---

## 二、领域范式脉络与防撞车边界（四条正交分支，拒绝报菜名）

策略耦合的序列知识蒸馏问题在有限一阶预算 $T$ 下可统一表述为：

$$\min_{\theta \in \Theta}\; \mathcal{J}(\theta) := \mathbb{E}_{x \sim \mathcal{D}}\,\mathbb{E}_{y \sim \mu_\theta(\cdot \mid x)}\!\left[\sum_{t=1}^{T_{\max}} D\!\big(p_\theta(\cdot \mid x, y_{<t}),\, q(\cdot \mid x, y_{<t})\big)\right]$$

庞杂的文献按公式中四个数学部件自然分化为四条正交范式：

1. **局部散度 $D$、估计器与信用分配**：对比前向与逆向 KL、广义 $f$-散度与熵/分歧路由变体[^gkd24][^minillm24][^distillm24][^eopd26][^topd26][^binaryopd26]，并指出逐 token 半梯度缺失完整序列未来项 $G_{\mathrm{future}}$[^decouple26][^states26][^gammaopd26][^whichtok26]。
2. **状态访问测度 $\mu_\theta$ 与视界控制**：沿模仿学习与表现性预测脉络[^dagger11][^perdomo20][^arora22]，对比固定初始学生缓存 $S_0$、动态在线轨迹 $S$、混合提案与截断视界[^semi26][^ropd26b][^stopd26][^stable26][^eos26]。
3. **一阶迭代动力学、缩放律与复用**：涵括 Source–Capacity 谱与泛函缩放律[^bahri24][^paquette24][^li25][^busbridge25]、自适应优化器 SDE 与临界批大小[^mccandlish18][^malladi22][^compagnoni24][^kunstner24][^bansal26]、表现性半梯度与 TD 稳定性[^drusvyatskiy23][^mendler20][^srikant19][^cutler23]，以及离策略复用与异步滞后[^encore26][^revo26][^song26]。
4. **师生几何兼容性与多阶段协同**：刻画流形可达性、子空间残差与遗忘边界[^reach26][^whyopd26][^opddyn26][^geomopd26][^opdarena26][^rlrazor25]，以及离线预热与多阶段配比[^qwen3tech25][^simpleopd26][^seqjoint26][^crater26]。

### 第一优先级防撞车边界表（严格对齐审计红线）

| 第一优先级先例（正面引用作为起点）                                                                                                                                                 | 先例已建立的边界                                                                   | 我们经审计确认的原创边界                                                                                                                                                                                                                                                                          |
| :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `2605.16826`[^decouple26]、`2605.22731`[^states26]、`2609.36262`[^fishersparse26]                                                                                                  | 形式化前缀测度 $\mu$ 与散度 $D$ 解耦及通用 Fisher 梯度界。                         | 不声称首次解耦 $\mu$ 与 $D$；以此为微观接口，建立 L1→L2→L3 三层条件统一架构，并补齐 Full-FKL 相对未筛选 SFT-CE 的矩阵 Rao–Blackwell 分解。                                                                                                                                                        |
| `2612.11322`[^reach26]、`2610.11247`[^whyopd26]、`2611.08016`[^opddyn26]、`2606.07082`[^geomopd26]                                                                                 | 提出流形可达性、连续流信号消失、PAC 相干度与 rank-16 子空间。                      | 补齐逐检查点可测的带泄漏有限预算迁移上界（揭示捕获率在训练期而非初始点塌缩：`91.8% → 26.2%`），并结合“大装小”反例排除单一容量解释。                                                                                                                                                               |
| Perdomo[^perdomo20]、Drusvyatskiy & Xiao[^drusvyatskiy23]、Mendler-Dünner[^mendler20]、Srikant & Ying[^srikant19]、McCandlish[^mccandlish18]、Bansal[^bansal26]、Cutler[^cutler23] | 建立表现性最佳响应、Lazy Deploy 频率、非对称 Lyapunov 工具、GNS/CBS 与外生漂移界。 | ① 给出反馈–残差耦合界 $\|\Gamma\|_2 \le \sqrt{\|\Sigma_a\|_2 \|I_\mu\|_2}$ 并用反例纠偏内生 OPD 无外生 $\Delta^2/\eta^2$ 地板；② 闭合多轮离散 Lyapunov 方程 $V_{n+1}=P_S V_n P_S^\top + Q_S$，首次严格分离部署频率与同批相关噪声的 $O(S\eta/B)$ 线性放大（吻合 `reuse=8→1` 占续训降幅 `86.3%`）。 |
| CRATER[^crater26]、OPDArena[^opdarena26]、Semi-OPD[^semi26]、Simple-OPD[^simpleopd26]、Rethinking II[^rethink2]                                                                    | 提出竞争风险预算评估、学习–遗忘评测与单点 $S_0$ / 预热优势。                       | 严格并行分离固定留出读出 $\Delta\bar{R}_\nu$ 与自由生成任务读出 $\Delta J_C$ / $A_\pi(C)$，结合 `Stop-Swap`、等预算反转与 `Base` vs `Inst` 对比，揭示条件 KL 改善与长程生成脱钩的边界。                                                                                                           |

---

## 三、三个论文方案对比与选型决策

遵循 `writing.md` G.2（核心贡献 2–3 句话讲清）与 G.3（绝大多数实验直接服务核心 claims），将全仓资产收敛为三个聚焦方案：

| 维度                   | **方案 A（最推荐 · 理论与机制主线）**<br/>**What Limits On-Policy Distillation? Separating Transferability, Distribution Feedback, and Reuse Noise**                                                                                                                                                                                                                                                                                                | **方案 B（聚焦动力学与复用拆解）**<br/>**Finite-Batch Reuse and Feedback Dynamics in On-Policy Distillation**                                                               | **方案 C（算法与预热导向）**<br/>**When Does Offline Warmup Help On-Policy Distillation?**                                                                           |
| :--------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **切入视角**           | Optimization & Stochastic Dynamics（ICML / NeurIPS / IEEE Trans. 双强）                                                                                                                                                                                                                                                                                                                                                                             | Stochastic Approximation & RL Optimization（NeurIPS / ICML 理论偏重）                                                                                                       | Post-Training Recipe & Empirical Analysis（ICLR / ICML 应用偏重）                                                                                                    |
| **核心问题（2 句话）** | 为何在线 OPD 在跨谱系蒸馏中早早撞上平台且无法靠提高学习率突破？我们将有限预算可迁移性、非对称半梯度分布反馈与同批复用相关噪声分离进一个条件统一框架。                                                                                                                                                                                                                                                                                               | 在 `reuse = S` 的在线 OPD 中，策略刷新频率与同批有限样本相关性分别如何决定稳态噪声与后期推进效率？                                                                          | 稳态离线 Full-FKL 预热在什么条件下能改善后续在线 RKL，又在什么条件下触发条件 KL 与自由生成脱钩？                                                                     |
| **2 条克制贡献**       | 1. **三层条件统一理论**：在局部光滑与线性化假设下，建立逐检查点捕获率上界、反馈–残差耦合界与多轮离散 `reuse` 方程 $V_{n+1}=P_S V_n P_S^\top + Q_S$（导出同批复用 $O(S\eta/B)$ 放大），并将固定留出与自由生成拆为并行双读出。<br/>2. **跨家族实证与正交判决**：在 3 家族 41 组静态配对、`MiMo` 阶段链、11 路在线 LR 与 4 路离线 2×2 实验上验证各机制边界，展示反例（“大装小”、`1.7×` 同权重方差比、`Inst` 脱钩），并以最小 P0 正交实验拆解核心因果。 | 1. 闭合多轮离散 Lyapunov 方程与标量精确比值，分离 Mendler-Dünner 部署频率与同批相关性放大。<br/>2. 用 `u480` 三臂对照与二维 `LR × S` 网格验证同批噪声与策略刷新的各自贡献。 | 1. 揭示 Full-FKL 在 $p_{\mathrm{EOS}}\to 0$ 处的局部修复优势与长序列暴露偏差脱钩边界。<br/>2. 在 `Base` 与 `Inst` 上完成同协议 Warm vs Cold 对比并给出算力配比建议。 |
| **风险与稳健性**       | **最稳健**：无论 `Inst` Warm vs Cold 最终是否超越 `48.5%`，均构成双读出与单吸引子边界的正面或负面完整闭环。                                                                                                                                                                                                                                                                                                                                         | **中**：理论最干净，但格局相对偏窄，较难容纳跨家族残差阶梯与 `Base/Inst` 预热对比。                                                                                         | **高**：若 `Inst` Warm 未超越 Cold，算法卖点明显变弱。                                                                                                               |
| **尚缺最小 P0 实验**   | **P0-1**（多检查点 $\gamma_{\nu,k}$ + 子空间 $H_U,\Gamma_U,K_U$ + 同权重双散度）+ **P0-2**（`u480` 补 1 臂 Arm B）+ **P0-3**（精简 3 起点 `Inst` Warm/Cold）。                                                                                                                                                                                                                                                                                      | **P0-2**（补 Arm B + 多 seed 协方差）+ **P0-4**（二维 `LR × S` 网格）。                                                                                                     | **P0-3**（`Inst` 3 起点 + 多家族复现）+ **P1-1**（`S_0 67K + Full-FKL`）。                                                                                           |

**选型结论**：锁定 **方案 A**。它以 5 条清晰数学关系串联全仓最强实证与反例，零过度声称，且只需补完 P0-1 至 P0-3 即可形成无懈可击的因果闭环。

---

## 四、方案 A 写作骨架（严格遵循 `writing.md`）

### 4.1 Abstract 草案（12 行，符合 `writing.md` S.3 / G.2 / G.4 / L.5 / N.1）

> On-policy distillation (OPD) trains a compact student language model to match a frozen teacher on student-generated prefixes. While effective for same-origin teachers, OPD often stalls on a persistent plateau when distilling external teachers, and raising the learning rate triggers repetition collapse rather than faster progress. We develop a conditional three-layer framework to separate the mechanisms behind this limit. First, we express per-prefix gradients via the student parameter Jacobian and establish a finite-budget transfer upper bound governed by checkpoint-level subspace capture, showing that transferability degrades during training rather than being fixed solely by model capacity. Second, we linearize the online semi-gradient around a stationary point to obtain the asymmetric Jacobian $H - \Gamma$, prove a Cauchy–Schwarz coupling bound linking distribution feedback $\Gamma$ to cross-prefix gradient variance $\Sigma_a$, and solve a multi-outer discrete Lyapunov recursion that separates policy refresh frequency from an $O(S\eta/B)$ noise amplification caused by reusing the same finite batch for $S$ inner steps. Third, we separate fixed held-out risk from free-generation task accuracy as parallel readouts of the resulting parameter distribution. Across 41 cross-family static pairs, multi-stage chains, online learning-rate sweeps, and offline full-vocabulary forward-KL comparisons, we validate where each mechanism holds and document concrete failure cases, including larger students stalling on smaller teachers and low offline training loss decoupling from long-horizon accuracy. Controlled diagnostics further show that reducing reuse from 8 to 1 accounts for 86.3% of marginal late-stage held-out progress while explaining only 1.8% of total residual KL, pointing directly to orthogonal refresh-versus-reuse and warmup interventions.

### 4.2 20 句 Introduction 骨架（严格对齐 `writing.md` 顶层模板与 G.1/G.4/S.6/L.9）

- **S1（对象与作用）**：Policy-coupled sequential distillation, most notably on-policy distillation (OPD), is widely used to transfer reasoning capabilities from large teacher language models to smaller students.
- **S2（抽象数学模型与边界）**：Under a finite first-order optimization budget $T$, this task is formulated as minimizing an expected token-level divergence under a policy-dependent prefix measure $\mu_\theta$:
  $$\min_{\theta \in \Theta}\; \mathcal{J}(\theta) := \mathbb{E}_{x \sim \mathcal{D}}\,\mathbb{E}_{y \sim \mu_\theta(\cdot \mid x)}\!\left[\sum_{t=1}^{T_{\max}} D\!\big(p_\theta(\cdot \mid x, y_{<t}),\, q(\cdot \mid x, y_{<t})\big)\right],$$
  where $p_\theta$ and $q$ are the student and frozen teacher next-token distributions, and $\mu_\theta$ ranges from stationary off-policy laws ($\mu \equiv q$ or $p_{\theta_0}$) to the evolving on-policy law ($\mu_\theta = p_\theta$).
- **S3（解释模型）**：Because $\mu_\theta$ depends on the iterate $\theta$ and all prefixes share parameters through the student Jacobian, local token matching is coupled with prefix visitation drift and cross-prompt gradient interference.
- **S4（通用求解方法）**：In practice, post-training applies preconditioned first-order updates $\theta_{k+1} = \theta_k - \eta_k M_k m_k$ to the stop-gradient semi-gradient $F(\theta) = \mathbb{E}_{\mu_\theta}[\nabla_\theta \ell(\theta, h)]$, typically reusing each rollout batch for $S \ge 1$ inner steps to amortize generation cost.
- **S5–S8（四条正交分支，对应 S2 四个部件，不报菜名）**：
    - _S5（目标 $D$ 与信用分配）_：One branch modifies the local divergence $D$ and credit assignment, contrasting forward KL, reverse KL, hybrid targets, and sequence-level future-cost terms.
    - _S6（访问测度 $\mu_\theta$ 与视界）_：A second branch adjusts the visitation distribution $\mu_\theta$ and truncation horizon $T_{\max}$ via teacher trajectories, frozen initial-student rollouts, or truncated prefixes.
    - _S7（一阶算子、缩放与复用）_：A third branch studies optimization dynamics, including functional scaling laws, critical batch sizes, adaptive preconditioning, and multi-step rollout reuse.
    - _S8（师生几何与多阶段协同）_：A fourth branch examines teacher–student compatibility and multi-stage schedules, pairing offline distillation warmup with online refinement.
- **S9–S13（总结共性 + However 切入本质痛点）**：
    - _S9_：Across these branches, empirical progress relies heavily on tuning loss shapes, rollout sources, and schedules.
    - _S10（However）_：However, when distilling external teachers under realistic budgets, purely on-policy runs quickly reach a plateau even while continuing to reduce loss on the current batch.
    - _S11_：This barrier is not simply a lack of model capacity: students up to 4.7 times larger than their teachers still stall at high held-out residuals, and stationary rollouts still exhibit substantial cross-prompt gradient variance.
    - _S12_：At the same time, increasing the learning rate under multi-step reuse does not accelerate generalization, instead triggering severe repetition collapse in reverse-KL training.
    - _S13_：Conversely, stationary offline forward-KL distillation scales smoothly at ten times larger learning rates, yet can decouple low training loss from long-horizon free-generation accuracy on aligned students.
- **S14（Core Insight）**：Our central insight is that the limits of OPD arise from three separable layers: residual gradient heterogeneity projected through the student Jacobian governs finite-budget transferability, endogenous distribution feedback and finite-batch reuse correlation jointly shape local stochastic dynamics, and fixed held-out risk and free-generation accuracy act as distinct readouts of the resulting parameter distribution.
- **S15（核心框架）**：We therefore present a conditional three-layer theoretical and empirical framework that decouples transferability, semi-gradient reuse dynamics, and dual evaluation readouts.
- **S16–S18（具体技术路线：先做什么、后做什么、验证什么）**：
    - _S16_：We first connect per-prefix residuals to parameter gradient covariance and derive checkpoint-level transfer upper bounds based on subspace capture and leakage.
    - _S17_：We next linearize the online semi-gradient around a stationary point to obtain the asymmetric Jacobian $H - \Gamma$, bound distribution feedback by residual variance via Cauchy–Schwarz, and solve a multi-outer discrete Lyapunov recursion that isolates an $O(S\eta/B)$ variance amplification from reusing the same finite batch.
    - _S18_：Finally, we separate fixed held-out quadratic risk from free-generation task readouts and test every boundary across 41 cross-family pairs, multi-stage chains, online learning-rate sweeps, and offline forward-KL comparisons.
- **S19（仅 2 条克制、显式标明假设的贡献）**：The main contributions of this work are as follows:
    1. **A conditional three-layer theory of OPD dynamics**: Under local smoothness, linearization, and frozen-preconditioner assumptions, we establish finite-budget subspace capture bounds, a feedback–residual coupling bound $\|\Gamma\|_2 \le \sqrt{\|\Sigma_a\|_2 \|I_\mu\|_2}$, a multi-outer discrete Lyapunov recursion separating policy refresh from $O(S\eta/B)$ same-batch reuse noise amplification, and parallel held-out versus task readouts.
    2. **Cross-family empirical audit and falsifiable diagnostics**: Across three model families (41 static pairs), multi-stage chains, learning-rate sweeps, and offline versus online comparisons, we test each mechanism, document explicit failure cases, and show how orthogonal refresh-versus-reuse and warmup interventions separate competing explanations.
- **S20（全文组织，严格遵循 `writing.md` S.1：Related Work 置于 Conclusion 之前）**：The rest of this paper is organized as follows. Section 2 introduces preliminaries and notation. Section 3 develops the three-layer theoretical framework. Section 4 tests transferability and finite-budget scaling across model families. Section 5 audits online feedback, reuse noise, and optimizer dynamics. Section 6 reviews related work, and Section 7 concludes with limitations and open questions.

### 4.3 正文章节与图表布局（遵循 `writing.md` S.1 / S.4 / S.7 / S.11）

> 标题全部控制在 1–4 词或短问句，无孤立 subsection，无 subsubsection，每节紧扣核心贡献与显式反例。

1. **Section 1: Introduction**（按 4.2 骨架，不放超参细节，配 1 张概念概览图）。
2. **Section 2: Preliminaries**（统一符号表：$a_h = J_h^\top g_h$、$\Sigma_a$、$\mu_\theta$、$F(\theta)$、外/内 `reuse = S` 协议、严格 `s8K/s24K/Late8` 与 `Initial/Teacher-bank` 评测口径）。
3. **Section 3: Three-Layer OPD Dynamics**
    - _3.1 Transferability and Residual Heterogeneity_（定理 1(a) 逐窗捕获率 $\gamma_\nu$、二阶矩恒等式 $\Sigma_a = \mathbb{E}[w_h^2 v_h v_h^\top] - FF^\top$、矩阵 Rao–Blackwell 分解）。
    - _3.2 Semi-Gradient Feedback and Reuse_（$DF = H - \Gamma$、Cauchy–Schwarz 界、内生 1D 反例排除 $\Delta^2/\eta^2$、有限时间 $(m_N, V_N)$ 与多轮离散 Lyapunov $O(S\eta/B)$、AdamW $1/\sqrt{B}$ 推论）。
    - _3.3 Dual Evaluation Readouts_（3A 固定留出 $\Delta\bar{R}_\nu$ vs 3B 自由生成 $\Delta J_C$ 与 $A_\pi(C)=A_\pi(c)+W_\pi(c)Q_\pi(c,C)$、EOS 局部梯度不对称性）。
4. **Section 4: When Do Teachers Transfer?**
    - _4.1 Cross-Family Residuals and Capture_（图 15 + 41 组三参数/四参数预测 + “大装小”反例 + `u0 → warm128` 捕获率分化）。
    - _4.2 Stationary Versus Dynamic Variance_（图 12、14、18：固定 $S_0/T$ 高方差、`axis3` 同权重 `1.7×` vs 跨路径 `12×–15×`、`JustRL` 与 `30B MoE` 衰减对照）。
5. **Section 5: Feedback, Reuse, and Readouts**
    - _5.1 Disentangling Reuse and Refresh_（`u480` 三臂 **P0-2** + `S=1/2/8` 线性检验 `86.3%` 边际降幅 + 图 9–11 在线 LR 扫描与二维 `LR × S` **P0-4**）。
    - _5.2 When Low Loss Fails Generation_（图 3–6、17：`Inst` 离线 FKL 短程 `s8K` 涨 vs 长程 `Late8` 跌、`S_0` 预算反转与 `Stop-Swap`、`Base` vs `Inst` Warm/Cold **P0-3** 判决）。
    - _5.3 Failure Cases and Boundaries_（显式集中呈现反例：`cd98` 动态遗忘、短前缀 `SAM` 曲率反证、强 Capability Filter 证伪、Prefix-IS ESS 退化与 `behavior_kl1` 反例）。
6. **Section 6: Related Work**（3 个 `\paragraph{}` 扎实段落，每段 6–8 行，按 `writing.md` C.2/C.7 编排：_Divergences and Sequence Credit_、_Performative Dynamics and Scaling Laws_、_Teacher Reachability and Multi-Stage Post-Training_）。
7. **Section 7: Conclusion and Discussion**（超越 Abstract：讨论从静态捕获率耗尽到在线吸引域控制的理论含义、显式局限性与二次 RLVR 可塑性等开放问题）。

---

## 五、投稿前必须补完的最小 P0 判决实验清单

|  优先级  | 实验内容                                                                                                                                                                       | 解决的核心审稿质疑                                                         |   预计成本   |
| :------: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------- | :----------: |
| **P0-1** | 多检查点（`u0 / warm128 / 后期`）逐窗捕获率 $(\gamma_{\nu,k}, \epsilon_k, -g_{\nu,k}^\top d_k)$ + 纯 RKL/FKL 同权重交叉测 $(H_U, \Gamma_U, K_U, \Sigma_{a,U})$ 与分段 EOS 梯度 | 实测 $\kappa_{\mathrm{eff}}$ 与 $K_U$；剥离 `1.7×` 到 `12×–15×` 的轨迹分化 |    低至中    |
| **P0-2** | `u480` 三臂拆解（以 8 步为共同窗口、`B=64`，**仅需补跑 Arm B**：每 8 步刷新策略 + 每步独立新批）                                                                               | 彻底拆开 `B−A`（同批复用综合效应）与 `C−B`（策略刷新频率）                 | 中低（1 臂） |
| **P0-3** | 精简 3 起点 `Inst` 同协议在线 RKL（`Cold` / `Offline FKL 1e-6 u160` / `1e-5 u960`，报等更新与等总算力双轴）                                                                    | 判决离线预热在 `Inst` 上是加速暂态还是改变长期吸引域                       |     中等     |
| **P0-4** | 固定 $S\eta = 8\times 10^{-5}$ 基础上补同 LR、不同 $S$ 的局部二维交叉点                                                                                                        | 区分高 LR 复读崩塌由 $\eta$ 还是 $S\eta$ 主导                              |     中等     |

---

### 核心参考文献（精简去重并补齐三层理论数学母本）

[^gkd24]: Agarwal et al. On-Policy Distillation of Language Models (GKD). ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)

[^minillm24]: Gu, Dong, Wei, Huang. MiniLLM: Knowledge Distillation of Large Language Models. ICLR 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)

[^distillm24]: Ko, Kim, Chen, Yun. DistiLLM: Towards Streamlined Distillation for Large Language Models. ICML 2024. [arXiv:2402.03898](https://arxiv.org/abs/2402.03898)

[^eopd26]: Jin et al. Entropy-Aware On-Policy Distillation of Language Models (EOPD). ICML 2026. [arXiv:2603.07079](https://arxiv.org/abs/2603.07079)

[^topd26]: Xie et al. Trust Region Policy Distillation (TOP-D). arXiv 2026. [arXiv:2607.04751](https://arxiv.org/abs/2607.04751)

[^binaryopd26]: BinaryOPD: Direction Matters More Than Magnitude in On-Policy Distillation. arXiv 2026. [arXiv:2609.33791](https://arxiv.org/abs/2609.33791)

[^decouple26]: Zhao et al. Decoupling KL and Trajectories. arXiv 2026. [arXiv:2605.16826](https://arxiv.org/abs/2605.16826)

[^states26]: Post-Training is About States, Not Tokens. arXiv 2026. [arXiv:2605.22731](https://arxiv.org/abs/2605.22731)

[^gammaopd26]: GammaOPD. arXiv 2026. [arXiv:2609.16937](https://arxiv.org/abs/2609.16937)

[^whichtok26]: Which Tokens, in What Order, and How Fast? arXiv 2026. [arXiv:2611.23397](https://arxiv.org/abs/2611.23397)

[^fishersparse26]: Understanding LLM Parameter Update Sparsity through the Lens of Fisher Information. arXiv 2026. [arXiv:2609.36262](https://arxiv.org/abs/2609.36262)

[^dagger11]: Ross, Gordon, Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger). AISTATS 2011.

[^perdomo20]: Perdomo, Zrnic, Mendler-Dünner, Hardt. Performative Prediction. ICML 2020. [arXiv:2002.06673](https://arxiv.org/abs/2002.06673)

[^arora22]: Arora, El Asri, Bahuleyan, Cheung. Why Exposure Bias Matters: An Imitation Learning Perspective of Error Accumulation in Language Generation. ACL 2022. [arXiv:2204.01171](https://arxiv.org/abs/2204.01171)

[^semi26]: Zhao et al. When Do We Need On-Policy Distillation? (Semi-OPD). arXiv 2026. [arXiv:2610.11291](https://arxiv.org/abs/2610.11291)

[^ropd26b]: Hu et al. Teaching a Moving Student (R-OPD). arXiv 2026. [arXiv:2609.25048](https://arxiv.org/abs/2609.25048)

[^stopd26]: STOPD: Unbiased Truncated On-Policy Distillation. arXiv 2026. [arXiv:2610.21337](https://arxiv.org/abs/2610.21337)

[^stable26]: Luo et al. Demystifying OPD / Stable-OPD. arXiv 2026. [arXiv:2604.08527](https://arxiv.org/abs/2604.08527)

[^eos26]: Yang et al. When EOS Tokens Disagree. arXiv 2026. [arXiv:2609.20511](https://arxiv.org/abs/2609.20511)

[^bahri24]: Bahri, Dyer, Kaplan, Lee, Sharma. Explaining Neural Scaling Laws. PNAS 2024. [arXiv:2102.06701](https://arxiv.org/abs/2102.06701)

[^paquette24]: Paquette, Paquette, Xiao, Pennington. 4+3 Phases of Compute-Optimal Neural Scaling Laws. NeurIPS 2024. [arXiv:2405.15074](https://arxiv.org/abs/2405.15074)

[^li25]: Li et al. Functional Scaling Laws in Kernel Regression: Loss Dynamics and Learning Rate Schedules. NeurIPS 2025. [arXiv:2509.19189](https://arxiv.org/abs/2509.19189)

[^busbridge25]: Busbridge et al. Distillation Scaling Laws. ICML 2025. [arXiv:2502.08606](https://arxiv.org/abs/2502.08606)

[^mccandlish18]: McCandlish et al. An Empirical Model of Large-Batch Training. arXiv 2018. [arXiv:1812.06162](https://arxiv.org/abs/1812.06162)

[^malladi22]: Malladi, Lyu, Panigrahi, Arora. On the SDEs and Scaling Rules for Adaptive Gradient Algorithms. NeurIPS 2022. [arXiv:2205.10287](https://arxiv.org/abs/2205.10287)

[^compagnoni24]: Compagnoni et al. Adaptive Methods through the Lens of SDEs: Theoretical Insights on the Role of Noise. ICLR 2024. [arXiv:2411.15958](https://arxiv.org/abs/2411.15958)

[^kunstner24]: Kunstner, Yadav, Milligan, Schmidt, Bietti. Heavy-Tailed Class Imbalance and Why Adam Outperforms Gradient Descent on Language Models. NeurIPS 2024. [arXiv:2402.19449](https://arxiv.org/abs/2402.19449)

[^bansal26]: Bansal et al. Critical Batch Size for LLM Policy Optimization. arXiv 2026. [arXiv:2612.07110](https://arxiv.org/abs/2612.07110)

[^drusvyatskiy23]: Drusvyatskiy, Xiao. Stochastic Optimization with Decision-Dependent Distributions. Mathematics of Operations Research, 2023. [arXiv:2011.11173](https://arxiv.org/abs/2011.11173)

[^mendler20]: Mendler-Dünner, Perdomo, Zrnic, Hardt. Stochastic Optimization for Performative Prediction. NeurIPS 2020. [arXiv:2006.06887](https://arxiv.org/abs/2006.06887)

[^srikant19]: Srikant, Ying. Finite-Time Error Bounds For Linear Stochastic Approximation and TD Learning. COLT 2019. [arXiv:1902.00923](https://arxiv.org/abs/1902.00923)

[^cutler23]: Cutler, Drusvyatskiy, Harchaoui. Stochastic Optimization under Time Drift. JMLR 2023. [arXiv:2108.07356](https://arxiv.org/abs/2108.07356)

[^encore26]: Fei et al. Encore: Efficient On-Policy Distillation with Anchored Rollout Reuse. arXiv 2026. [arXiv:2612.20324](https://arxiv.org/abs/2612.20324)

[^revo26]: Yang et al. REVO: Rollout-Efficient Off-Policy Distillation via Variance-Guided Reuse. arXiv 2026. [arXiv:2609.37500](https://arxiv.org/abs/2609.37500)

[^song26]: Song et al. Scaling Laws for Collapse in Asynchronous GRPO. arXiv 2026. [arXiv:2607.01083](https://arxiv.org/abs/2607.01083)

[^reach26]: Jing et al. Not All Teachers Are Reachable: A Statistical Manifold View of OPD. arXiv 2026. [arXiv:2612.11322](https://arxiv.org/abs/2612.11322)

[^whyopd26]: Zhao et al. Why On-Policy Distillation Sometimes Fails: Vanishing Learning Signals. arXiv 2026. [arXiv:2610.11247](https://arxiv.org/abs/2610.11247)

[^opddyn26]: Hong et al. Learning Dynamics of On-Policy Distillation. arXiv 2026. [arXiv:2611.08016](https://arxiv.org/abs/2611.08016)

[^geomopd26]: Shen et al. On the Geometry of On-Policy Distillation. arXiv 2026. [arXiv:2606.07082](https://arxiv.org/abs/2606.07082)

[^opdarena26]: OPDArena: A Benchmark for Learning and Forgetting in Post-Training. arXiv 2026. [arXiv:2610.25651](https://arxiv.org/abs/2610.25651)

[^rlrazor25]: Shenfeld et al. RL's Razor: Why Online Reinforcement Learning Forgets Less. ICLR 2026. [arXiv:2509.04259](https://arxiv.org/abs/2509.04259)

[^qwen3tech25]: Qwen Team. Qwen3 Technical Report. arXiv 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)

[^simpleopd26]: Liu et al. Simple-OPD: Demystifying Warm-up for On-policy Distillation. arXiv 2026. [arXiv:2608.06802](https://arxiv.org/abs/2608.06802)

[^seqjoint26]: Li et al. Sequential Beats Joint: On the Interplay between OPD and RLVR. EMNLP 2026 Findings. [arXiv:2609.04108](https://arxiv.org/abs/2609.04108)

[^crater26]: Jiang, Fang, Yu. Right, Wrong, or Unfinished: A Competing Risks Framework for Language-Model Reasoning under Token Budgets (CRATER). arXiv 2026. [arXiv:2611.05860](https://arxiv.org/abs/2611.05860)

[^rethink2]: Fu, He, Zuo et al. Rethinking On-Policy Distillation of Large Language Models II: One Training Example. arXiv 2026. [arXiv:2609.04172](https://arxiv.org/abs/2609.04172)
