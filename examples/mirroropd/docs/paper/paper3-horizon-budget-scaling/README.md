# Paper 3 投稿级论文蓝图与正文/附录架构稿：训练视界、预算反转与停止决策

> **定位声明**：本文档为 MirrorOPD 系列 **Paper 3** 的完整中文投稿级论文蓝图与正文/附录架构稿，依据 [写作规范](../writing.md) 组织结构并整合仓内多预算审计（[cap-audit](../cap-audit/README.md)、[02-budget](../archive/02-budget/README.md)、[前缀重判](../archive/02-budget/训练长度调度与前缀重判.md)、[统一理论第 6 节](../theory/2026-12-17-后训练统一几何理论与证明.md#6-命题-4有效状态测度任务投影分解与双口径多预算分解)、[噪声地板报告](../../experiments/offline-fkl-warmup/2026-12-18-OPD与离线FKL的泛函缩放律、噪声地板与滞后崩塌深度分析报告.md)）与审计修订意见。
>
> **核心主线**：Paper 3 研究**训练视界（Training Horizon / Cap）如何通过前缀重加权、条件停止规则与续写状态塑造推理策略**。固定 rollout 来源时，改变训练视界可以反转不同测试预算下的严格准确率排序；内部 SNR 最优视界需依赖显式信号饱和与方差模型；多预算分解与固定历史干预进一步区分了生存者组成、停止概率规则与续写策略的各自贡献。
>
> $$\text{Training Horizon } (C) \longrightarrow \text{Prefix Weighting \& Marginal SNR } (S_C, \operatorname{SNR}_C) \longrightarrow \text{Stopping \& Continuation } (s_i, r_j, \nu_i) \longrightarrow \text{Budget-Dependent Accuracy } (A_\pi(B), P_\pi(B))$$

---

## 第一部分：论文定位、增量边界与规范自检

### 1.1 推荐标题与条件备选

| 适用情形                | 英文标题                                                                                                     | 中文标题                                                       | 选用条件与边界                                                               |
| :---------------------- | :----------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------- | :--------------------------------------------------------------------------- |
| **首选（现阶段采用）**  | **How Long Should We Distill? Training Horizons Shape When Language Models Stop and What They Solve**        | **应该蒸馏多长？训练视界如何塑造语言模型的停止决策与解题能力** | 直接提出设计问题，同时容纳训练长度、推理预算与停止机制，不预先承诺普适最优点 |
| 若剂量响应验证内部峰    | **The Sweet Spot of On-Policy Distillation: Training Horizons, Stopping, and Reasoning Quality**             | 在策略蒸馏的甜点：训练视界、停止决策与推理质量                 | 仅当 `P0-2` 多种子剂量响应同时在预注册效用上显著优于左右两端时启用           |
| 若剂量响应不支持倒 U 型 | **Training Horizons in On-Policy Distillation: When Shorter Training Trajectories Lead to Longer Reasoning** | 在策略蒸馏中的训练视界：为何更短训练轨迹反而带来更长推理       | 贴合现有 `C7 vs R` 历史反转现象，仍需独立训练种子复现                        |

**现阶段红线**：严禁在标题或摘要中宣称存在“普适的 `7K` 最优规律”。由第 2.1 节部署效用定义可知，部署最优训练视界 $C^\star_{\mathrm{deploy}}$ 依赖部署预算权重 $\omega_b$、推理成本系数 $\lambda$、优化器与师生分布；现阶段 `7K` 尚未被证明为内部部署甜点，任务投影 SNR 的样本外预测与 `C7 vs R` 的固定历史因果拆分仍属待验证假说。

### 1.2 核心科学问题与贡献边界

**核心问题**：_When does extending the training horizon improve reasoning, and when does it merely change when a model stops?_（何时延长训练视界真正改善推理，何时只是改变了模型何时停止？）

| 研究问题                                                                          | 数学工具（精简后主文架构）                                                                                                                                            | 现有可信实证锚点与统计边界                                                                                                                                                                                                     | 最小补全判决实验                                                                           |
| :-------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------- |
| **RQ1（梯度几何与甜点）**：训练多保留一段轨迹何时有益？                           | 截断测度、`token-mean` 长度权重 $\mathbb{E}[T_C^2]/\mathbb{E}[T_C]$、边际信号与 $\operatorname{SNR}^2(C)$ 判据（Proposition 1、Theorem 1）、模型 M1 甜点（Theorem 2） | `cap=7K` 在所列动态截断对照中外轮损失波动最低（`9.3e-3`）且 signed $\mathrm{SNR}_{\mathrm{outer}}$ 为 `+0.39`，`cap=1K` 升至 `17.3e-3`（SNR `-0.08`）。注：外轮损失波动仅启发假说 M1，尚非任务投影梯度 SNR 的直接实测          | `P0-2`（5 档 cap × ≥3 seeds）、`P0-3`（静态梯度探针与样本外后悔）、`P0-4`（题间×题内正交） |
| **RQ2（多预算反转与双口径）**：为何缩短训练视界会提高长预算表现却压低短预算表现？ | 严格自然完成与竞争风险分解、对称偏差分解、前缀重判与题级共同支持分解（Proposition 2）                                                                                 | `C7 vs R` 13 预算同时带严格反转（8K `-1.8 pp`，24K `+2.3 pp`）；`S7 - C7` 条件项对聚合口径敏感（总体为正 `+0.9 / +0.7 pp`，题级共同支持为负 `-0.7 / -0.5 pp`，区间均跨零）；`TC - TT` 4K→12K `+7.4 = +2.2 + +5.1 + +0.1 pp`    | `P0-2` 多种子双口径重算、`P0-1` 匹配全题分布                                               |
| **RQ3（停止边界 vs 续写质量）**：收益来自停止规则、历史选择还是续写策略？         | 固定历史 Stop-Swap 非参数识别、top-p 分布无关部分识别界（Theorem 3）、停止优势引理（Lemma 1）、五项桥接主定理（Main Theorem）                                         | `C7/S7` 8K 固定历史自然停止率差 `35.0 pp` 中，单向换停止规则恢复 `+3.4 pp` `[+0.2, +6.6]`，内容/状态差 `+31.6 pp` `[+23.6, +39.7]`；反向 `C7/S7` 真实未定义续写需求质量 $\rho = 48.0\%$，自然停止率部分识别界 `[11.3%, 59.3%]` | `P0-1`（`C7 vs R` 8K+16K 与 0+24K Stop-Swap 四格干预）                                     |

### 1.3 竞品文献边界（R-OPD / CRATER / Semi-OPD 等）

**四条绝对禁止作为首创的主张**：(1) 测试预算曲线会交叉；(2) 截断训练长度可能改善结果；(3) EOS 监督影响生成长度；(4) 预算内准确率可通过生存概率做乘法分解。

| 先行工作                                             | 已覆盖范围                                                                                            | Paper 3 的精确增量边界                                                                                                                                                                                            |
| :--------------------------------------------------- | :---------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **R-OPD** [^ropd]                                    | 改变训练轨迹来源（Current vs Initial）、4K–32K 多预算反转、EOS token 损失掩码消融、按梯度漂移切换来源 | **固定训练来源**比较**训练视界 $C$** 的差异；**固定推理历史**并沿新生成轨迹动态重算停止概率 $s_i(h)$，在识别条件与 top-p 无支持部分界下分离停止规则、历史组成与条件续写                                           |
| **CRATER** [^crater]                                 | 将预算推理建模为正确完成、错误完成、未完成的竞争风险问题，建立多预算评估框架                          | 将**测试时竞争风险分解**反向连接到**训练时截断前缀分布与边际梯度 SNR**，并通过固定历史干预而非仅观测风险率来区分后续停止与续写贡献                                                                                |
| **Semi-OPD** [^semi]                                 | 讨论初始策略重叠度与训练 cap 的相关现象（含跨表 cap 差异）                                            | 推导训练 cap 延长的精确边际信号与方差判据（不假设 token 独立），分离训练期与评测期长度耦合                                                                                                                        |
| **SH-OPD / Prefix / STOPD** [^sh] [^prefix] [^stopd] | 随机采样监督视界、前缀截断或逆存活校正早停                                                            | 量化 `token-mean` 的长度偏置平均轨迹长度 $\mathbb{E}[T_C^2]/\mathbb{E}[T_C]$（及题间权重 $\mathbb{E}[T_C \mid x]/Z_C$），提出基于早期静态梯度拟合预测 M1 模型 SNR 最优点 $z^\star_{\mathrm{SNR,M1}}$ 的可证伪检验 |
| **StableOPD / EOS Disagreement** [^stable] [^eos]    | 训练长度失稳与多 EOS 词元概率失配                                                                     | 用交叉协方差 $\operatorname{Cov}(U_C, X_{C+1})$ 刻画正相关尾部如何通过有效方差指数 $\beta$ 左移 M1 模型 SNR 最优点，并用停止优势引理证明统一提高 EOS 概率未必改善准确率                                           |

### 1.4 规范合规性核对表

| 规范条目             | 核对要点                                                                                   | 本文档执行情况                                                                                                                                                                       |
| :------------------- | :----------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **G.1–G.5**          | 读者优先、少生造术语、2–3 句讲清贡献、实验全数服务核心 claim、零 overclaim、主贡献留足篇幅 | 正文精简压缩为 **2 个 Proposition、3 个 Theorem、1 个 Lemma 与 1 个 Main Theorem**（其余技术引理入附录 A），严格区分分布无关恒等式与模型假设 M1 / 机制假说 H2                        |
| **S.1 / C.2 / C.7**  | Related Work 置于 Conclusion 之前，用 3 个加粗段落（每段 6–8 行），不用 subsection         | 第 6 节为 Related Work（3 个加粗段落），第 7 节为 Conclusion and Discussion                                                                                                          |
| **S.3**              | Abstract 不宜过长（单栏标准 ≤ 15–17 行）                                                   | 英文 Abstract 控制在 **186 词**（无 LaTeX 宏与引用）；Markdown 阶段仅控词数，最终单栏行数以 LaTeX 排版为准                                                                           |
| **S.4 / S.7 / S.11** | 1–4 词具体标题或短问句，禁用 subsubsection，无单 subsection                                | 论文主体直接使用 `##`（Section）与 `###`（Subsection），全文 **零 `####` 级标题**，每节包含 0 个或 ≥ 2 个 subsection                                                                 |
| **S.6 / S.8**        | Introduction 不写具体超参或公式堆砌；Conclusion 必须超越 Abstract                          | Introduction 仅保留部署效用概念与高层动机（将具体优化目标与半梯度更新公式移至 §2）；第 7 节深入讨论固定历史干预边界、Future Term 与局限性                                            |
| **S.10**             | 正面展示 Failure Cases                                                                     | 专设第 5.3 节 `Failure Cases and Boundaries`，系统呈现五类反例与边界                                                                                                                 |
| **C.1–C.13**         | 规范引用与完整参考文献表                                                                   | 正文与 Related Work 补充真实可查文献及经典理论归属（含文末 `参考文献` 列表）；投稿前须按目标会议补足 60+ 条完整 `.bib`                                                               |
| **N.1 / N.2**        | 合适且一致的数值精度                                                                       | 准确率、停止率、百分点与区间保留 **1 位小数**；SNR 保留 **2 位小数**；标准差统一 $\times 10^{-3}$ 保留 **1 位小数**；token 数为**整数**；理论常数与高精度复算注记保留 **3–6 位小数** |
| **图表规范**         | 仅使用标准 LaTeX 公式、Markdown 表格与纯文本结构示意                                       | 本文档不使用 Mermaid 代码块（团队内部写作约定）                                                                                                                                      |

---

## Abstract（中英文投稿版）

### 英文投稿版

On-policy distillation (OPD) trains a student reasoning model on prefixes sampled from its own policy, yet practitioners rarely know how long training rollouts should be. Truncating training trajectories alters both the tokens supervised and the implicit weight placed on long responses, and can reverse test-time accuracy rankings across evaluation budgets. We develop a theoretical and empirical framework connecting training horizons, prefix reweighting, stopping decisions, and budget-dependent accuracy. First, we derive exact marginal signal and covariance-aware signal-to-noise conditions for extending the training cap, showing that truncation alone does not imply an interior optimum, whereas signal saturation and power-law tail variance yield a unique interior SNR sweet spot under an explicit phenomenological model. Second, we separate strict natural completion from prefix regrading using competing-risks and common-support decompositions, showing how prompt composition alters conditional continuation estimates. Third, we formulate fixed-history Stop-Swap interventions with distribution-free partial identification bounds under top-p support deficits, and specialize the performance-difference lemma to stopping rules. Across audited checkpoints, shortening the horizon from 16K to 7K reverses strict 8K versus 24K rankings (-1.8 pp to +2.3 pp), while fixed-history swaps isolate stopping rules from continuation states.

### 中文对照

在策略蒸馏（OPD）中，学生模型在自身采样的前缀上接受教师监督，但训练轨迹究竟应当保留多长仍缺乏系统依据。截断训练轨迹既改变受监督的前缀分布，又经长度归一化重排长短样本的隐式权重，甚至会在不同测试预算下反转模型排序。本文建立连接训练视界、前缀重加权、停止决策与多预算准确率的统一框架。首先，我们推导延长训练上限的精确边际信号与协方差感知信噪比判据，证明仅靠截断与归一化无法推出内部最优点，而在显式信号饱和与幂律尾部方差模型下存在唯一的模型 SNR 内部甜点。其次，我们通过竞争风险与共同支持分解严格区分“自然答完”与“前缀重判”，揭示样本构成如何改变条件续写估计。再次，我们构造固定历史的 Stop-Swap 干预与 top-p 支持缺失下的分布无关部分识别界，并将性能差引理特化至停止规则。在仓内审计检查点上，将训练上限从 16K 缩短至 7K 使严格 8K 与 24K 排序发生反转（-1.8 pp 转为 +2.3 pp），而固定历史交换进一步分离了停止规则与续写状态的各自贡献。

---

## 1. Introduction

### English Version

On-policy distillation (OPD) transfers multi-step reasoning capabilities from strong teacher language models to compact students by supervising student-generated trajectories [^gkd24] [^minillm24]. Under a finite training horizon $C$ and deployment budget set $\mathcal{B}$, selecting a training truncation cap can be formulated as maximizing expected deployment utility:
$$\max_{C \in \mathcal{C}}\; \mathbb{E}_{\xi}\!\left[\sum_{b \in \mathcal{B}} \omega_b\Big(A_{\pi_C}(b) - \lambda\,\mathbb{E}_{\pi_C}[\mathrm{Cost}_b]\Big)\right],$$
where $\pi_C = \mathrm{Train}(C; \xi)$ denotes the student policy trained with trajectories truncated at $T_C = T \wedge C$, $A_\pi(b)$ is strict natural-completion accuracy within budget $b$, $\mathrm{Cost}_b$ is realized inference cost under deployment budget $b$, $\omega_b \ge 0$ weights deployment budgets, and $\lambda \ge 0$ penalizes inference cost. Here the training cap $C$ simultaneously governs which prefix depths enter training, how token-level normalization weights long versus short responses, and how often late-stage termination states are observed.

Existing work addresses rollout distribution and length control from two complementary angles. One line of research modifies rollout sources—switching between moving students, frozen initial policies, and teacher trajectories—or truncates supervision spans via random horizons, prefix cutting, and survival-weighted early stopping [^ropd] [^semi] [^sh] [^stopd]. A second line investigates length inflation, end-of-sequence (EOS) token disagreement, and budget-dependent evaluation via competing-risks survival curves and paired pass@$k$ inference [^eos] [^stable] [^crater] [^cross]. Across these branches, practitioners adjust training horizons and stopping rules to balance token cost against final accuracy.

However, changing the training horizon does not shift all test-time budgets uniformly, and can reverse accuracy rankings between tight and generous evaluation limits. Shorter training trajectories can induce longer test-time outputs that underperform under tight budgets yet overtake full-horizon baselines under generous budgets, contradicting naive length-imitation intuition. Meanwhile, strict natural-completion accuracy and prefix-regrading accuracy treat unfinished or repetitive responses differently, and conditional continuation estimates can even flip signs depending on prompt-composition aggregation. Crucially, observational survival decompositions cannot separate whether late-budget gains come from altered stopping probabilities, surviving prompt selection, or genuine improvements in conditional continuation quality.

Our central insight is that the training horizon acts simultaneously as a prefix-gradient filter and a stopping-boundary shaper, and these roles can be linked through marginal signal-to-noise conditions and fixed-history interventions. Thus, we present a unified horizon-budget framework connecting truncated prefix geometry, dual-protocol budget decomposition, and fixed-history Stop-Swap identification. We first characterize how trajectory truncation reweights prefix measures under token-mean aggregation and derive exact marginal signal and covariance-aware variance criteria alongside a falsifiable saturating-signal model for an interior SNR sweet spot. We next establish exact budget-gain identities under both strict completion and prefix regrading, and finally formulate fixed-history Stop-Swap interventions with distribution-free partial bounds and a stopping-advantage performance-difference lemma, yielding an exact five-term decomposition combining observational components with identifiable fixed-history intervention contrasts.

The main contributions of this work are as follows:

1. **Horizon-dependent gradient geometry and conditional sweet-spot theory**: We derive exact marginal signal and covariance-aware SNR conditions for extending the training cap $C$, prove that truncation alone does not imply an interior optimum, and establish falsifiable comparative statics under explicit signal-saturation and tail-variance assumptions.
2. **Dual-protocol budget decompositions and fixed-history identification**: We prove exact decompositions separating strict completion from negative-flip prefix regrading, formulate fixed-history Stop-Swap interventions with distribution-free partial identification bounds under top-p support deficits, and specialize the performance-difference lemma to stopping rules.

The remainder of this paper is organized as follows. Section 2 formalizes the training horizon setup, `token-mean` length bias, and gradient decompositions. Section 3 establishes when longer horizons improve optimization. Section 4 derives multi-budget identities, fixed-history Stop-Swap identification, and the stopping-advantage lemma. Section 5 presents empirical audits, diagnostic checks, and failure cases. Section 6 reviews related work, and Section 7 concludes with implications and limitations.

### 中文版

在策略蒸馏（OPD）中，研究者通过在学生模型自身生成的轨迹上施加监督，将强教师语言模型的多步推理能力迁移至轻量学生模型 [^gkd24] [^minillm24]。在有限训练视界 $C$ 与部署预算集合 $\mathcal{B}$ 下，选择训练截断上限可表述为最大化期望部署效用：
$$\max_{C \in \mathcal{C}}\; \mathbb{E}_{\xi}\!\left[\sum_{b \in \mathcal{B}} \omega_b\Big(A_{\pi_C}(b) - \lambda\,\mathbb{E}_{\pi_C}[\mathrm{Cost}_b]\Big)\right],$$
其中 $\pi_C = \mathrm{Train}(C; \xi)$ 表示使用在 $T_C = T \wedge C$ 处截断的轨迹训练得到的学生策略，$A_\pi(b)$ 为预算 $b$ 内的严格自然完成准确率，$\mathrm{Cost}_b$ 为部署预算 $b$ 下的实耗推理代价，$\omega_b \ge 0$ 为各部署预算的权重，$\lambda \ge 0$ 为推理代价惩罚系数。在此设定下，训练上限 $C$ 同时决定了哪些前缀深度进入训练、词元级归一化如何权衡长短回答，以及晚期终止状态被观测到的频率。

现有工作从两个互补角度处理采样轨迹分布与长度控制问题。一条研究脉络改变采样轨迹来源——在动态更新的学生策略、冻结的初始策略与教师轨迹之间切换——或通过随机视界、前缀裁剪与存活加权早停来截断监督跨度 [^ropd] [^semi] [^sh] [^stopd]。另一条脉络研究长度膨胀、序列结束（EOS）词元分歧，以及借助竞争风险生存曲线与配对 pass@$k$ 推断开展的多预算评测 [^eos] [^stable] [^crater] [^cross]。在这些研究分支中，实践者通过调整训练视界与停止规则来权衡 token 开销与最终准确率。

然而，改变训练视界并不会对所有测试期预算产生一致的影响，甚至可能在紧凑与充裕的评测上限之间反转准确率排序。更短的训练轨迹可能诱导出更长的测试期输出，使其在紧凑预算下表现落后，却在充裕预算下反超完整视界基线，这与朴素的长度模仿直觉相悖。同时，严格自然完成准确率与前缀重判准确率对未完成或重复回答的处理方式不同，而条件续写估计甚至可能随题目构成聚合方式的不同而发生符号翻转。关键在于，观测性的生存分解无法区分长预算收益究竟源自停止概率的改变、存活题目的选择效应，还是条件续写质量的真实提升。

我们的核心洞察在于，训练视界同时充当前缀梯度过滤器与停止边界塑造器，而这两种角色可以通过边际信噪比条件与固定历史干预相互关联。为此，我们提出一个统一的视界—预算框架，连接截断前缀几何、双口径预算分解与固定历史 Stop-Swap 识别。我们首先刻画轨迹截断如何在 `token-mean` 聚合下重加权前缀测度，并推导精确的边际信号判据与协方差感知方差判据，同时给出用于刻画内部 SNR 甜点的可证伪饱和信号模型。接着，我们在严格完成与前缀重判两种口径下建立精确的预算增益恒等式；最后构造带有分布无关部分界的固定历史 Stop-Swap 干预，并推导停止优势性能差引理，给出结合观测分量与可识别固定历史干预对比的五项精确分解。

本文的主要贡献如下：

1. **视界依赖的梯度几何与条件甜点理论**：我们推导了延长训练上限 $C$ 的精确边际信号与协方差感知 SNR 条件，证明仅靠截断本身不足以推出内部最优点，并在显式信号饱和与尾部方差假设下建立了可证伪的比较静态结论。
2. **双口径预算分解与固定历史识别**：我们证明了将严格完成与允许负向翻转的前缀重判区分开来的精确分解，构造了在 top-p 支持缺失下具备分布无关部分识别界的固定历史 Stop-Swap 干预，并将性能差引理特化至停止规则。

本文其余部分组织如下：第 2 节形式化定义训练视界设定、`token-mean` 长度偏置与梯度分解；第 3 节建立更长视界何时改善优化的条件；第 4 节推导多预算恒等式、固定历史 Stop-Swap 识别与停止优势引理；第 5 节展示实证审计、诊断检验与失败案例；第 6 节评述相关工作；第 7 节总结本文启示与局限性。

---

## 2. Horizon Bias

### 2.1 Notation and Deployment Utility

令 $x \sim P_{\mathrm{train}}$ 与 $x \sim P_{\mathrm{eval}}$ 分别表示训练与评测题目分布（一般共同理论表述中简记为 $P_X$），$p_\theta(\cdot \mid h_t)$ 为学生策略，$q(\cdot \mid h_t)$ 为冻结教师策略，其中 $h_t = (x, a_{<t})$ 表示第 $t$ 个词元之前的历史。令 $T$ 为无训练截断时的吸收终止时间（包含自然 EOS 停止或外部重复终止），令 $C \in \mathcal{C} \subset \mathbb{N}_+$（$\mathcal{C}$ 为有限正整数候选视界集合）为训练视界（Training Cap），则实际参与训练的截断长度为 $T_C = T \wedge C$。测试阶段考察短预算 $c$ 与长预算 $B > c$。定义策略 $\pi_C = \mathrm{Train}(C; \xi)$（固定算力与数据协议、随机因素记为 $\xi$）的部署效用为：

$$\mathcal{U}(\pi) = \sum_{b \in \mathcal{B}} \omega_b\Big(A_\pi(b) - \lambda\,\mathbb{E}_\pi[\mathrm{Cost}_b]\Big), \qquad \omega_b \ge 0,\; \sum_{b \in \mathcal{B}} \omega_b = 1,\; \lambda \ge 0,$$

其中 $\mathrm{Cost}_b$ 表示给定部署预算协议下的实耗推理代价（如输出 token 数或按预算加权的端到端延迟/算力成本）。在有限候选集 $\mathcal{C}$ 上，由此定义真实的部署最优训练视界：

$$C^\star_{\mathrm{deploy}} \in \arg\max_{C \in \mathcal{C}} \mathbb{E}_\xi\big[\mathcal{U}(\mathrm{Train}(C; \xi))\big].$$

该定义本身不蕴含存在普适的绝对长度常数（如无条件 `7K` 定律）：最优训练视界本质上取决于部署权重 $\omega_b$、成本惩罚 $\lambda$、师生分布与优化协议。

### 2.2 Truncated Prefix Measure

令单前缀局部散度为 $\ell_\theta(h) = D_{\mathrm{KL}}(p_\theta(\cdot \mid h) \,\|\, q(\cdot \mid h))$（一般可推广至任意前缀可微散度）。定义截断总损失 $N_C(\theta) = \mathbb{E}_\theta[\sum_{t=1}^{T_C} \ell_\theta(h_t)]$ 与期望有效长度 $Z_C(\theta) = \mathbb{E}_\theta[T_C]$，则常规 `token-mean` OPD 的大样本归一化 active-prefix 目标与预条件半梯度更新分别为：

$$\mathcal{L}_C(\theta) = \frac{N_C(\theta)}{Z_C(\theta)}, \qquad \theta^+ = \theta - \eta M \widehat{G}_C,$$

其中 $\widehat{G}_C$ 仅对局部损失求导并阻断采样分布对 $\theta$ 的梯度回传，$M \succ 0$ 为对称正定预条件矩阵。设位置生存概率为 $w_t(\theta) = \Pr_\theta(T \ge t)$，在 $w_t(\theta) > 0$ 时定义深度 $t$ 的条件前缀分布 $\mu_{t,\theta} = \mathcal{L}_\theta(h_t \mid T \ge t)$（遇到 $w_t(\theta) = 0$ 则跳过对应位置），以及归一化混合前缀测度 $\bar{\mu}_{C,\theta}(h) = \sum_{t=1}^C \frac{w_t(\theta)}{Z_C(\theta)} \mu_{t,\theta}(h)$。同时设词表划分为停止词元集 $E$ 与继续词元集 $N$，并记自然停止事件为 $\mathcal{E}_{\mathrm{nat}} = \{F = \mathrm{stop}\}$。

**题目层级的长度偏置权重**：假设 $T_C \ge 1$ 几乎处处成立以保证轨迹内均值有定义。增大训练 cap $C$ 同时触发两项耦合效应——向目标引入更深层前缀 $t \in (C_1, C_2]$，并通过分母 $Z_C$ 重新稀释所有早期短前缀的相对权重；同时，`token-mean` 聚合按各题期望有效长度重加权题目分布：

$$P_C^{\mathrm{token}}(x) = \frac{P_X(x)\,\mathbb{E}_\theta[T_C \mid x]}{\mathbb{E}_\theta[T_C]}.$$

二阶矩比 $\mathbb{E}_\theta[T_C^2]/\mathbb{E}_\theta[T_C]$ 刻画了由此产生的长度偏置轨迹分布下的平均轨迹长度（Proposition 1）；需要强调的是，各题对实际参数更新的影响还取决于梯度范数、方向对齐与抵消、预条件矩阵及梯度裁剪。在仓内 `TT` 与 `TC` 训练端核验中，即使离线同截断至 `7K`，两组仅因每题激活长度不同导致的题间 token 权重总变差距离仍达 `0.193`——该数值刻画相同 cap 下的静态题间权重分布差异，不能直接视作改变训练 cap 的独立因果效应。

### 2.3 Length Bias and Gradients

记动作得分函数 $\psi_t = \nabla_\theta \log p_\theta(a_t \mid h_t)$ 与固定历史局部梯度 $g_t = \nabla_\theta \ell_\theta(h_t)$。综合截断测度、商法则与 likelihood-ratio 恒等式 [^williams92] 及全词表 KL 链式分解，可得本文第一项基础命题（完整证明见附录 A.1）。

> **Proposition 1（截断前缀重加权、完整梯度分解与停止 KL 链式恒等式）**
> 设 $C < \infty$、$T_C \ge 1$ 几乎处处成立（从而 $Z_C > 0$）；假设轨迹由当前可微策略 $p_\theta$ 采样生成，停止与截断规则在给定历史和动作后不显式依赖 $\theta$，条件分布支持在求导邻域内固定，教师在学生正概率动作上保持正支持，且相关乘积满足可积性与求导 - 期望可交换条件。则：
>
> 1. **前缀重加权与 `token-mean` 大小偏置**：$\mathcal{L}_C(\theta) = \mathbb{E}_{h \sim \bar{\mu}_{C,\theta}}[\ell_\theta(h)] = \sum_{t=1}^{C} \frac{w_t(\theta)}{Z_C(\theta)}\,\mathbb{E}_{h \sim \mu_{t,\theta}}[\ell_\theta(h)]$，其中 $Z_C(\theta) = \sum_{t=1}^{C} w_t(\theta)$（跳过 $w_t=0$ 项）。若定义单条轨迹均值 $\bar{\ell}_i = \frac{1}{T_{i,C}}\sum_{t=1}^{T_{i,C}} \ell_\theta(h_{i,t})$，则 $\mathcal{L}_C(\theta) = \mathbb{E}_{Q_{\mathrm{len}}}[\bar{\ell}]$，其中大小偏置测度 $dQ_{\mathrm{len}}/dP_\theta = T_C / \mathbb{E}_\theta[T_C]$ 对应的有效轨迹长度为：
>    $$\mathbb{E}_{Q_{\mathrm{len}}}[T_C] = \frac{\mathbb{E}_\theta[T_C^2]}{\mathbb{E}_\theta[T_C]} = \mathbb{E}_\theta[T_C] + \frac{\operatorname{Var}_\theta(T_C)}{\mathbb{E}_\theta[T_C]}.$$
> 2. **完整梯度与半梯度分解**：
>    $$\nabla_\theta \mathcal{L}_C = \underbrace{\frac{1}{Z_C}\mathbb{E}_\theta\!\left[\sum_{t=1}^{T_C} g_t\right]}_{G_{\mathrm{local}, C}} + \underbrace{\frac{1}{Z_C}\mathbb{E}_\theta\!\left[\sum_{t=1}^{T_C} \psi_t \sum_{k=t+1}^{T_C} \ell_\theta(h_k)\right]}_{G_{\mathrm{future}, C}} - \underbrace{\mathcal{L}_C \nabla_\theta \log Z_C}_{\text{length normalization}} = G_{\mathrm{local}, C} + \frac{1}{Z_C}\mathbb{E}_\theta\!\left[\sum_{t=1}^{T_C} \psi_t \sum_{k=t+1}^{T_C} \big(\ell_\theta(h_k) - \mathcal{L}_C\big)\right].$$
> 3. **自然停止覆盖与 KL 链式分解**：自然停止事件覆盖率 $p_{\mathrm{EOS}}(C) = \Pr_\theta(T \le C, \mathcal{E}_{\mathrm{nat}})$ 满足 $p_{\mathrm{EOS}}(C+1) - p_{\mathrm{EOS}}(C) = \Pr_\theta(T = C+1, \mathcal{E}_{\mathrm{nat}}) \ge 0$；在固定历史 $h$ 上（边界处设 $0\log 0 = 0$ 并要求 $s_p \in (0, 1)$ 或在相应退化子集上跳过零概率分支），
>    $$D_{\mathrm{KL}}(p_\theta\|q) = D_{\mathrm{KL}}\big(\mathrm{Ber}(s_p)\|\mathrm{Ber}(s_q)\big) + (1 - s_p) D_{\mathrm{KL}}(r_p \| r_q) + s_p D_{\mathrm{KL}}(e_p \| e_q),$$
>    其中 $s_p = \sum_{a \in E} p_\theta(a \mid h)$ 为停止概率，$r_p$ 为非停止条件分布，$e_p$ 为停止集内部分布。

**两项关键纠偏**：第一，比值目标长度归一化项的系数是 $\mathcal{L}_C$（仅在对数目标 $\nabla\log\mathcal{L}_C$ 中系数才为 $1$）；第二，常规 detached-rollout 在线 OPD（`token-mean` 估计量 $\widehat{G}_C^{\mathrm{OPD}} = \sum_i \sum_{t\le T_{i,C}} g_{i,t} / \sum_i T_{i,C}$）的大样本极限是半梯度 $G_{\mathrm{local}, C}$ [^sutton18]，同时省略了 $G_{\mathrm{future}, C}$ 与分母导数项（且若轨迹来自冻结 $S_0$、教师或 replay 缓冲区，score-function 展开不直接适用于当前参数 $\theta$）。因此，**不能把完整梯度的长度归一化项误称为现行 OPD 代码已施加的 EOS 惩罚**。

**Future Term 的候选机制定位**：我们在本文中将 $G_{\mathrm{future}, C}$ 严格定位为“视界依赖信用分配的候选机制”：记给定历史 $h_t$ 上继续生成的中心化未来超额损失为 $F_{\mathrm{cont}}^{\mathrm{centered}}(h_t) = \mathbb{E}_\theta[\sum_{k=t+1}^{T_C} (\ell_\theta(h_k) - \mathcal{L}_C) \mid h_t, a_t \in N] - \mathbb{E}_\theta[\sum_{k=t+1}^{T_C} (\ell_\theta(h_k) - \mathcal{L}_C) \mid h_t, a_t \in E]$（其中第二项为零），则固定历史 $h_t$ 与固定条件非停止分布下的局部停止 logit 导数贡献为 $-\frac{s_p(1-s_p)}{Z_C} F_{\mathrm{cont}}^{\mathrm{centered}}(h_t)$（其对总体目标的净贡献还须按历史访问概率加权）。当继续生成后的条件 KL 低于全均损失 $\mathcal{L}_C$（例如低熵复读尾部）时，中心化未来项可能赋予停止决策与常规局部监督不同的激励；但由于现有 `C7` 与 `R` 均省略了该项，只有通过补充 `cap × {Local, Local+Future_centered}` 交互实验（见附录 B）才能检验其因果作用。

---

## 3. When Is Longer Better?

### 3.1 Limits of Truncation

固定当前参数与采样分布，记位置条件期望梯度 $m_t = \mathbb{E}[g_t \mid T \ge t]$，总体半梯度为 $G_C = \frac{\sum_{t=1}^C w_t m_t}{\sum_{t=1}^C w_t}$。引入任务损失 $R(\theta)$ 及其固定参数梯度 $d = \nabla_\theta R(\theta)$ 与对称正定预条件矩阵 $M \succ 0$，定义**归一化平均任务投影** $S_C = d^\top M G_C$、第 $t$ 位置的边际任务投影 $b_t^{\mathrm{sig}} = d^\top M m_t$，以及单步轨迹投影贡献 $X_t = \mathbf{1}_{\{T \ge t\}} d^\top M g_t$。进一步定义截断累计任务投影 $U_C = \sum_{t=1}^C X_t$、累计均值 $a_C = \mathbb{E}[U_C]$、累计方差 $v_C = \operatorname{Var}(U_C)$、第 $C+1$ 步的边际累计均值增量 $\Delta a_C = \mathbb{E}[X_{C+1}]$，以及边际累计方差增量 $\delta v_{C+1} = \operatorname{Var}(X_{C+1}) + 2\operatorname{Cov}(U_C, X_{C+1})$。

### 3.2 Marginal Signal and SNR

合并负面基线反例、边际一阶信号条件与协方差感知信噪比判据，我们得到延长训练视界的完整边际准则（证明见附录 A.2）。

> **Theorem 1（延长训练视界的负面基线与边际信号 / SNR 判据）**
>
> 1. **负面基线（截断本身不蕴含内部最优）**：(a) 若对任意 $t$ 有 $m_t = v \neq 0$，则 $G_C = v$ 恒定；(b) 若 $m_t = t v$ 且 $w_t = 1$，则 $S_C = \frac{C+1}{2} d^\top M v$（当 $d^\top M v > 0$ 时标量投影 $b_t^{\mathrm{sig}}$ 与 $S_C$ 严格递增，当 $d^\top M v < 0$ 时两者严格递减，当 $d^\top M v = 0$ 时两者恒为零）；(c) 若标量投影 $b_t^{\mathrm{sig}}$ 严格单调递减且后续位置生存概率 $w_{C+1} > 0$，则 $S_C$ 亦严格单调下降（若 $w_{C+1} = 0$ 则均值保持不变）。故截断和归一化本身不足以保证内部最优点；内部最优点需要额外的深度结构，例如边际任务信号的单交叉，或累计信号与方差增长之间的权衡（例如确定性边际信号 $b_1^{\mathrm{sig}}=1, b_2^{\mathrm{sig}}=3, b_3^{\mathrm{sig}}=0$ 在无随机噪声时亦可产生内部最大点 $S_2=2$）。
> 2. **精确边际信号条件**：设 $\alpha_C = w_{C+1} / (Z_C + w_{C+1}) > 0$，则：
>    $$G_{C+1} - G_C = \alpha_C (m_{C+1} - G_C), \qquad S_{C+1} - S_C = \alpha_C (b_{C+1}^{\mathrm{sig}} - S_C).$$
>    因此 $S_{C+1} > S_C \iff b_{C+1}^{\mathrm{sig}} > S_C$。若存在 $C_0$ 使 $C < C_0$ 时 $b_{C+1}^{\mathrm{sig}} > S_C$ 且 $C \ge C_0$ 时 $b_{C+1}^{\mathrm{sig}} < S_C$（$w_{C+1} > 0$），则 $S_C$ 在 $C^\star_{\mathrm{signal}} = C_0$ 取得唯一全局最大值：新增尾段即便带有正向任务信号（$b_{C+1}^{\mathrm{sig}} > 0$），只要低于当前均值 $S_C$，仍会通过分母稀释拉低单次归一化更新的任务对齐度。
> 3. **无独立性假设的任务相关 SNR 判据**：当 $a_C > 0, v_C > 0, v_{C+1} > 0$ 时，定义累计任务投影信噪比平方 $\operatorname{SNR}_{\mathrm{task}}^2(C) = a_C^2 / v_C$，则：
>    $$\operatorname{SNR}_{\mathrm{task}}^2(C+1) > \operatorname{SNR}_{\mathrm{task}}^2(C) \iff 2\frac{\Delta a_C}{a_C} + \left(\frac{\Delta a_C}{a_C}\right)^2 > \frac{\delta v_{C+1}}{v_C}.$$

**数学价值与无独立性假设说明**：Theorem 1(3) **未假设 token 梯度相互独立**。当长尾陷入高重复状态时，新位置梯度与历史累计量可能产生正协方差 $\operatorname{Cov}(U_C, X_{C+1}) > 0$，使 $\delta v_{C+1}$ 超过独立线性累积（但“重复率升高”本身不足以自动证明 SNR 下降，仍取决于 $\Delta a_C$ 与协方差的相对大小）。

**三重 SNR 统计对象的严格区分**：正文与实验必须区分以下三种不同 SNR 统计对象，不可混用：

| 统计对象                        | 定义与表达式                                                                    | 核心属性与使用边界                                                                                                                                                                                                                                                                   |
| :------------------------------ | :------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **累计任务投影 SNR**            | $\operatorname{SNR}_{\mathrm{task}}^2(C) = a_C^2 / v_C$                         | Theorem 1(3) 与模型 M1 所研究对象；由于平方量在负方向信号极强时也会增大，解释为任务改善必须同时满足 $a_C > 0, a_{C+1} > 0$（或报告带符号 SNR）                                                                                                                                       |
| **有限 batch 比值更新渐近 SNR** | $\propto n a_C^2 / \operatorname{Var}(U_C - S_C T_C)$                           | 对 i.i.d. 轨迹下的有限样本估计 $\widehat{S}_C = \sum_{i=1}^n U_{i,C} / \sum_{i=1}^n T_{i,C}$，附录 A.4 给出渐近方差 $\operatorname{Var}(U_C - S_C T_C)/Z_C^2$；因一般 $\operatorname{Var}(U_C - S_C T_C) \neq v_C$，其最优点未必等同于 $\operatorname{SNR}_{\mathrm{task}}^2$ 最优点 |
| **外轮损失 SNR**                | $\mathrm{SNR}_{\mathrm{outer}} = \text{mean loss drop} / \text{outer loss std}$ | 第 5.2 节实测诊断指标，允许取负值，与理论梯度 $\operatorname{SNR}_{\mathrm{task}}^2 \ge 0$ 不属同一物理量                                                                                                                                                                            |

### 3.3 When Signal Saturates

为探讨样本外可检验的甜点条件，我们**显式引入一条连续唯象模型假设（与上述分布无关严格定理严格区隔）**，并与一条机制假说明确区分：

- **Model Assumption M1（有效信号饱和与幂律方差累积）**：令视界尺度 $z > 0$（单位 $\mathrm{K} = 1024$ tokens），假设累计有效信号满足饱和增长 $a(z) = a_\infty (1 - e^{-z/\tau_s})$，累计方差满足 $v(z) = \sigma^2 z^\beta$，参数域为 $a_\infty > 0$、$\sigma > 0$、$\tau_s > 0$、$0 < \beta < 2$。这里 $\tau_s$ 为长链信息特征尺度，$\beta$ 为**有效累计方差指数**：需要指出，即使不同位置独立，若单步方差按 $\operatorname{Var}(X_t) \propto t^{\beta - 1}$ 增长，累计方差仍呈 $z^\beta$，因此 $\beta = 1$ 不能反推出位置独立性，$\beta > 1$ 也不能单凭幂律指数唯一识别正协方差或复读放大（需通过位置方差与交叉协方差分解进一步检验来源）。
- **Mechanistic Hypothesis H2（竞争风险与三区经验机制假说）**：在风险集条件化与互斥假设下，位置生存概率恒等式满足 $w_t = \prod_{k<t}(1 - \lambda_k^+ - \lambda_k^- - \lambda_k^r)$（正确停止风险 $\lambda_k^+$、错误停止 $\lambda_k^-$、重复吸收 $\lambda_k^r$）。需要强调的是，令 $I_t = \mathbf{1}_{\{T \ge t\}}$ 与 $Y_t = d^\top M g_t$，单步方差分解为 $\operatorname{Var}(I_t Y_t) = w_t\operatorname{Var}(Y_t \mid I_t = 1) + w_t(1-w_t)\mathbb{E}[Y_t \mid I_t = 1]^2$，因此仅知道生存率 $w_t$ 并不能推出方差幂律或跨位置协方差，亦不能必然推出 $\tau_s$ 随难度增大或必然存在 SNR 峰值。我们仅将以下三区描述作为待检验的**经验机制假说**：(i) **极短缺样本区**（$z \ll \tau_s$）：有效样本统计量 $Z_C$ 过小且长链关键步骤被截除（如 `cap=1K` 下外轮损失波动升至 `17.3e-3`，signed $\mathrm{SNR}_{\mathrm{outer}} = -0.08$）；(ii) **中度甜点区**（$z \approx z^\star_{\mathrm{SNR,M1}}$）：覆盖主要有效推理步骤同时切去高方差长尾；(iii) **退化尾部区**（$z \gg z^\star_{\mathrm{SNR,M1}}$）：高深度下有效题数萎缩、不可恢复错误与复读风险 $\lambda_k^r$ 上升，使 $\delta v_{C+1}/v_C$ 超过边际信号增益。

> **Theorem 2（模型假设 M1 下的条件 SNR 甜点与参数边界）**
> 在 Model Assumption M1（$a_\infty > 0, \sigma > 0, \tau_s > 0, 0 < \beta < 2$）下，连续信噪比函数 $\mathcal{R}_\beta(z) = \frac{a_\infty^2}{\sigma^2}\frac{(1 - e^{-z/\tau_s})^2}{z^\beta}$ 在 $z > 0$ 上存在唯一全局最大值：
> $$z^\star_{\mathrm{SNR,M1}} = \tau_s\, u^\star(\beta), \qquad u^\star(\beta) = -W_{-1}\!\left(-\frac{\beta}{2}e^{-\beta/2}\right) - \frac{\beta}{2},$$
> 其中 $W_{-1}$ 为 Lambert $W$ 函数的负分支（主分支 $W_0$ 对应零根），$u^\star(\beta)$ 亦是超越方程 $e^{u^\star} = 1 + \frac{2u^\star}{\beta}$ 的唯一正根（当 $\beta = 1$ 时，$u^\star(1) = \kappa \approx 1.256431$）。模型进一步满足比较静态单调性 $\frac{\partial z^\star_{\mathrm{SNR,M1}}}{\partial \tau_s} > 0$ 与 $\frac{\partial z^\star_{\mathrm{SNR,M1}}}{\partial \beta} < 0$；而在边界外，$\beta = 0$ 时 $\mathcal{R}_0(z)$ 单调递增，$\beta = 2$ 时 $\mathcal{R}_2(z)$ 在 $z > 0$ 上严格递减（其上确界在 $z \to 0^+$ 时取得极限），$\beta > 2$ 时在 $z \to 0^+$ 发散。

**条件前瞻预测与不可混同边界**：在固定离散候选网格 $\mathcal{C}$ 上，模型对应的离散格点最优点记为 $C^\star_{\mathrm{grid}} \in \arg\max_{C \in \mathcal{C}} \mathcal{R}_\beta(C / 1024)$（连续唯一性不保证离散网格唯一性，亦不保证落在既定扫描端点内）。M1 导出两条条件预测：**Prediction P1**（有效信息特征尺度 $\tau_s$ 越大，$z^\star_{\mathrm{SNR,M1}}$ 越长）；**Prediction P2**（当有效方差指数 $\beta$ 增大时，$z^\star_{\mathrm{SNR,M1}}$ 左移；在其他模型参数受控、预测位移超过测量与离散网格分辨率、且统计区间排除模型预测位移的情况下，观测结果构成对 M1 比较静态预测的反证，须严格区分“离散网格下未观测到右移”与“排除预测右移”）。需要明确：在 $\beta = 1$ 下若要预测 `7K`，须独立测得 $\tau_s \approx 7 / 1.256431 \approx 5.57\mathrm{K}$，现有工作尚未提供该独立估计。

**从 SNR 到任务改善的桥接与“四最优点”边界**：SNR 最优并不自动等价于最终任务准确率最优，必须区分四个最优点：$C^\star_{\mathrm{signal}}$、$z^\star_{\mathrm{SNR,M1}}$（或真实梯度 $C^\star_{\mathrm{SNR}}$）、$C^\star_{\mathrm{step}}$（单步期望任务改善最优）与 $C^\star_{\mathrm{deploy}}$。在附录 A.4 中，我们证明了 $L$-光滑单步任务改善下界（对固定 $\eta > 0$ 与固定/条件化预条件 $M$，期望单步改善下界提高当且仅当 $\Delta S_C > \frac{L\eta}{2}\Delta D_C$；注意实际有限 batch 比值估计一般有偏，即 $\mathbb{E}[\sum_i U_i / \sum_i T_i] \neq \mathbb{E}[U]/\mathbb{E}[T]$）。

**一维二次等价特例及其条件边界**：附录 A.4 进一步给出固定一维更新方向 $H_C$（$\mathbb{E}[H_C] = a_C > 0, \operatorname{Var}(H_C) = v_C > 0$）下的精确二次等价特例：若沿该方向任务损失在所有允许步长上精确满足二次模型，或局部有效邻域包含最优步长 $\eta_C^\star$，且允许逐 cap 优化步长 $\eta_C \ge 0$，则 $\max_{\eta_C \ge 0}\mathbb{E}[\Delta R_C] = \frac{d^2}{2h}\frac{[a_C]_+^2}{a_C^2 + v_C}$ 从而 $C^\star_{\mathrm{step}} = C^\star_{\mathrm{SNR}}$。然而在真实多步、固定学习率与 AdamW 训练中，两者仍可分离，且任务投影 SNR 与更新方向余弦 $\cos_C$ 亦属不同测度，因此实际部署最优点必须经多 cap 剂量响应实验确认。

### 3.4 Termination Coverage Versus Gradients

截断还会减少模型在训练期直接观测到的自然停止事件覆盖率 $p_{\mathrm{EOS}}(C) = \Pr_\theta(T \le C, \mathcal{E}_{\mathrm{nat}})$。然而由 Proposition 1(3) 可知，**丢失晚期自然停止覆盖不等同于总 EOS 梯度下降，更不能直接推出学生一定更晚停止**：即使轨迹被截断而未抵达自然停止，所有未被截断的中间前缀上仍包含二元停止 KL 监督项 $D_{\mathrm{KL}}(\mathrm{Ber}(s_p)\|\mathrm{Ber}(s_q))$（局部梯度在 $s_p = s_q$ 时可为零）；真实停止行为的偏移取决于被删去的晚期前缀通过共享参数究竟向测试状态投射了何种方向的停止梯度。

---

## 4. Budgets, Reversals, and Interventions

### 4.1 Strict Completion Versus Regrading

为避免混用评估规则，我们严格区分同一生成轨迹（保持提示、解码策略与提前停止规则不变）上的两套多预算分解（均以实际吸收终止时间 $T$ 与终止原因 $F \in \{\mathrm{stop}, \mathrm{repetition}, \mathrm{length}\}$ 刻画，证明见附录 A.5）。

> **Proposition 2（严格自然完成与允许负向翻转的前缀重判双口径分解）**
> 设短预算为 $c$、长预算为 $B > c$。
>
> 1. **严格自然完成与竞争风险分解**：定义 $A_\pi(c) = \Pr_\pi(T \le c, F=\mathrm{stop}, Y=1)$、生存概率 $W_\pi(c) = \Pr_\pi(T > c)$，以及在 $W_\pi(c) > 0$ 时的条件续写成功率 $Q_\pi(c, B) = \Pr_\pi(T \le B, F=\mathrm{stop}, Y=1 \mid T > c) \in [0, 1]$（当 $W_\pi(c) = 0$ 时联合概率项 $W_\pi(c)Q_\pi(c,B)$ 直接取 $0$）。则精确成立 $A_\pi(B) = A_\pi(c) + W_\pi(c) Q_\pi(c, B)$；在 $c < B$ 且以条件瞬时风险 $\lambda_t^+$（正确停止）、$\lambda_t^-$（错误停止）与 $\lambda_t^r$（重复吸收）表征时（外部预算截断发生于评测终点 $B$，故不影响 $c < B$ 之前的生存乘积），$W_\pi(c) = \prod_{t=1}^c (1 - \lambda_t^+ - \lambda_t^- - \lambda_t^r)$ 且 $A_\pi(B) = \sum_{t=1}^B W_\pi(t-1)\lambda_t^+$。
> 2. **对称策略差与排序反转充要条件（Kitagawa–Oaxaca–Blinder 类分解）** [^kitagawa55] [^oaxaca73]：记 $\Delta X = X_1 - X_0$、$\overline{X} = \frac{1}{2}(X_1 + X_0)$，在双方 $W_i(c) > 0$ 下：
>    $$\Delta A(B) = \Delta A(c) + \Delta W\,\overline{Q} + \overline{W}\,\Delta Q.$$
>    若短预算下 $\Delta A(c) < 0$，则策略 1 在长预算 $B$ 反超当且仅当 $\Delta W\,\overline{Q} + \overline{W}\,\Delta Q > -\Delta A(c)$。
> 3. **前缀重判（Prefix Regrading）与题级共同支持**：设 $Y_c = f(x, a_{\le c \wedge T}) \in \{0, 1\}$ 为截短文本评分，$P_\pi(c) = \mathbb{E}_\pi[Y_c]$。若已吸收轨迹评分不再变化，则 $P_\pi(B) - P_\pi(c) = \Pr(Y_c=0, Y_B=1) - \Pr(Y_c=1, Y_B=0) = W_\pi(c) J_\pi(c, B)$，其中在 $W_\pi(c) > 0$ 时 $J_\pi(c, B) = \mathbb{E}_\pi[Y_B - Y_c \mid T > c] \in [-1, 1]$ 可取负值（当 $W_\pi(c) = 0$ 时联合增量项 $W_\pi(c) J_\pi(c, B)$ 直接取 $0$）。设题级总体共同支持集为 $\mathcal{X}_+ = \{x : W_1(x) W_0(x) > 0\}$、$G_i(x) = \mathbb{E}_i[Y_B - Y_c \mid x]$ 且 $\Delta G = \mathbb{E}_X[G_1(X) - G_0(X)]$，则：
>    $$\Delta G = \mathbb{E}_X\!\left[\mathbf{1}_{\mathcal{X}_+}\big(\Delta W(x)\overline{J}(x) + \overline{W}(x)\Delta J(x)\big)\right] + \mathbb{E}_X\!\left[\mathbf{1}_{\mathcal{X}_+^c}\big(G_1(x) - G_0(x)\big)\right].$$

**两套口径与聚合层级的边界**：第一，$Q_\pi \in [0, 1]$ 始终非负，而 $J_\pi \in [-1, 1]$ 扣除了“短预算已写对、长预算改错或格式损坏”的负向翻转；第二，总体聚合条件项 $\overline{W}(\frac{\mathbb{E}[G_1]}{\mathbb{E}[W_1]} - \frac{\mathbb{E}[G_0]}{\mathbb{E}[W_0]})$ 与题级共同支持条件项 $\mathbb{E}_X[\mathbf{1}_{\mathcal{X}_+} \overline{W}(x)\Delta J(x)]$ 一般不相等，且每题有限样本（如 4 或 32 答）下经验无存活样本不代表总体 $W_i(x) = 0$。第 5.1 节显示，比较两套口径时必须严格保持同一聚合层级。

### 4.2 Identifying Stopping and Continuation

Proposition 2 中的描述项 $\overline{W}\Delta Q$ 仍混杂了生存题群选择、前缀质量、停止规则与条件续写能力。为分离给定历史上的策略差异，我们将任意策略 $p_i(\cdot \mid h)$ 非参数因子化为**停止概率规则（stopping rule / stopping probability）** $s_i(h) = \sum_{a \in E} p_i(a \mid h)$ 与非停止内容条件分布 $r_i(a \mid h) = p_i(a \mid h) / (1 - s_i(h))$（$a \in N, s_i(h) < 1$）。对内容策略 $j$ 与停止策略 $i$，定义混合干预策略核：

$$K_{j,i}(\mathrm{STOP} \mid h) = s_i(h), \qquad K_{j,i}(a \mid h) = \big(1 - s_i(h)\big) r_j(a \mid h).$$

关键实现要求：**停止概率 $s_i(h)$ 是完整解码分布的函数，必须在混合策略实际访问的每一个新生成历史 $h$ 上动态重算**，而非仅在交接起点交换一次。同时在应用 top-p 截断解码时，若内容模型 $j$ 的 nucleus 内仅余停止词元（$s_j(h) = 1$），而停止模型 $i$ 要求继续（$s_i(h) < 1$），则 $r_j(a \mid h)$ 未定义，任何核外补全规则均属人为外推。

> **Theorem 3（固定历史 Stop-Swap 非参数识别、Shapley 归因与部分识别界）**
>
> 1. **固定历史因果识别**：给定事先固定的共同历史分布 $H \sim \nu$ 与剩余预算 $b$，在满足（A1）一致历史与状态（含跨交接点保留重复检测缓存）、（A2）停止概率与非停止内容分布可独立查询、（A3）正支持条件 $1 - s_i(h) > 0 \Rightarrow 1 - s_j(h) > 0$、（A4）一致解码与重复规则、（A5）停止动作等价类一致、（A6）无跨样本干扰的条件下，反事实期望价值 $V_{j,i}^\nu(b) = \mathbb{E}_{H \sim \nu}\mathbb{E}_{K_{j,i}}[Y \mid H, b]$ 由 $(\nu, s_i, r_j)$ 与边界协议通过有限视界 Bellman 递推唯一非参数识别：
>    $$V_{j,i}(h, b) = s_i(h) y_{\mathrm{stop}}(h) + (1 - s_i(h))\sum_{a \in N} r_j(a \mid h) V_{j,i}(ha, b-1).$$
> 2. **2×2 对称 Shapley 归因与单向条件路径** [^shapley53]：在干预网格 $\{V_{00}, V_{01}, V_{10}, V_{11}\}$ 上，定义四个条件对比 $\delta_S^{(0)} = V_{01}-V_{00}$、$\delta_S^{(1)} = V_{11}-V_{10}$、$\delta_R^{(0)} = V_{10}-V_{00}$、$\delta_R^{(1)} = V_{11}-V_{01}$，则对称停止效应 $\phi_S = \frac{1}{2}(\delta_S^{(0)} + \delta_S^{(1)})$、对称续写效应 $\phi_R = \frac{1}{2}(\delta_R^{(0)} + \delta_R^{(1)})$ 与交互项 $I = V_{11} - V_{10} - V_{01} + V_{00}$ 精确满足 $V_{11} - V_{00} = \phi_S + \phi_R$ 且 $\delta_S^{(1)} - \delta_S^{(0)} = \delta_R^{(1)} - \delta_R^{(0)} = I$。当存在支持缺失时，单向可识别分解仅在相应交叉格可识别时成立：
>    $$V_{11} - V_{00} = \begin{cases} (V_{01} - V_{00}) + (V_{11} - V_{01}), & V_{01}\text{ 可识别时},\\ (V_{10} - V_{00}) + (V_{11} - V_{10}), & V_{10}\text{ 可识别时}; \end{cases}$$
>    若两个交叉格均无支持，则两条路径均不能宣称点识别。
> 3. **支持不足下的分布无关部分识别界** [^manski90]：令 $U$ 表示在已知子概率核下首次需要未定义续写动作的事件，定义未定义需求概率质量 $\rho_{j,i}$ 与安全事件观测均值 $m_{j,i} = \mathbb{E}[Y \mathbf{1}_{U^c}]$。对任意 $Y \in [0, 1]$，一切与已知支持核相容的补全策略均满足 $m_{j,i} \le V_{j,i} \le m_{j,i} + \rho_{j,i}$，两单元差值满足保守界 $V_a - V_b \in [L_a - U_b,\; U_a - L_b]$。

**识别对象边界与实践报告要求**：Theorem 3 精确识别的是“给定历史分布 $\nu$ 上混合核的反事实价值”及“有支持路径下替换停止规则带来的策略价值变化”，**并不直接识别**训练视界 $C$ 通过某个内部模块导致性能变化的自然中介效应。实践中必须同时报告“经过无支持状态的轨迹比例”与“真实触发未定义续写的概率质量 $\rho_{j,i}$”，前者通常高于后者且不可替代。

### 4.3 Stopping Advantage

进一步，为解释交换停止概率何时有效、何时无效，我们将强化学习中经典的性能差引理（Performance-Difference Lemma）[^kakade02] 特化至停止决策。固定非停止内容策略 $r$ 与基准停止规则 $s_0$，对非吸收活跃状态 $(h, b)$（$b \ge 1$）定义基准价值 $V_0(h, b)$、立即停止回报 $R_{\mathrm{stop}}(h)$ 与单步继续回报 $V_{\mathrm{cont}, 0}(h, b) = \sum_{a \in N} r(a \mid h) V_0(ha, b-1)$，称其差为**停止优势（Stopping Advantage）**：

$$D_0(h, b) = R_{\mathrm{stop}}(h) - V_{\mathrm{cont}, 0}(h, b).$$

> **Lemma 1（停止规则的精确性能差引理，证明见附录 A.7）**
> 在共同支持、共同边界评分协议与固定内容策略 $r$ 下，比较停止规则 $s_1$ 与 $s_0$ 的价值差精确等于沿 $(\nu, r, s_1)$ 生成轨迹的停止优势加权和：
> $$V_{r, s_1}^\nu - V_{r, s_0}^\nu = \mathbb{E}_{\nu, r, s_1}\!\left[\sum_{t:\,\mathrm{active}} \big(s_1(h_t) - s_0(h_t)\big)\, D_0(h_t, b_t)\right].$$

**机制边界**：记 $d_{s_1}$ 为目标策略 $(\nu, r, s_1)$ 下的活跃状态占用测度（与 Lemma 1 中对活跃步求和的期望仅差正归一化因子），引理给出的改善充要条件是 $\mathbb{E}_{d_{s_1}}[\Delta s(h_t) D_0(h_t, b_t)] > 0$，既不要求每个状态都逐点对齐，也不要求两者协方差为正（例如若所有访问状态的 $D_0 > 0$，统一提高 EOS 概率完全可能提升准确率）。因此，Lemma 1 解释了为何**统一提高全局 EOS 概率并不保证改善任务准确率**——其效果取决于停止概率增量 $\Delta s(h_t)$ 与状态依赖停止优势 $D_0(h_t, b_t)$ 的加权内积符号；现阶段尚无直接估计 $D_0$ 的实验，故不足以断言全局 EOS 校准方法已经普遍失效。

### 4.4 Budget Attribution

最后，定义在预算 $c$ 仍在继续的事件 $D_c = \{T > c\}$ 上，策略 $i$ 的生存历史分布 $\nu_i(h) = \Pr_{\pi_i}(H_c = h \mid D_c)$ 及给定历史在总预算 $B$ 内的条件成功率 $q_i(h)$，从而 $Q_i(c, B) = \int q_i(h)\, d\nu_i(h)$。记平均历史分布 $\bar{\nu} = \frac{1}{2}(\nu_1 + \nu_0)$ 与平均条件成功率 $\bar{q} = \frac{1}{2}(q_1 + q_0)$。将 Proposition 2(2)、Theorem 3(2) 与双线性历史组成拆分合并（见附录 A.7），得到本文连接观测多预算表现与固定历史干预的**五项桥接主定理**：

> **Main Theorem（多预算表现差的五项精确分解）**
> 设双方均满足 $W_i(c) > 0$，在严格自然完成口径下采用一致预算、判题器、停止词元集合、外部终止协议与历史状态定义（含重复检测状态），且 $q_i(h)$ 在 $\nu_1, \nu_0$ 并集上均可求值、混合核在平均历史 $\bar{\nu}$ 上满足 A1–A6 支持条件、对角格重现原策略条件分布时：
> $$\Delta A(B) = \underbrace{\Delta A(c)}_{\Delta_{\mathrm{early}}\text{（观测早停差）}} + \underbrace{\Delta W\,\overline{Q}}_{\Delta_{\mathrm{survival}}\text{（观测存活率差）}} + \underbrace{\overline{W}\int \bar{q}\, d(\nu_1 - \nu_0)}_{\Delta_{\mathrm{history}}\text{（历史组成差）}} + \underbrace{\overline{W}\,\phi_S^{\bar{\nu}}}_{\Delta_{\mathrm{stop}}\text{（固定历史停止差）}} + \underbrace{\overline{W}\,\phi_R^{\bar{\nu}}}_{\Delta_{\mathrm{content}}\text{（固定历史内容差）}}.$$

**因果与实验对接边界**：上述五项是精确恒等式，但不能把全部五项统称为“训练因果效应”——前两项为观测预算分解项，$\Delta_{\mathrm{history}}$ 刻画生存者历史组成差异，后两项 $\Delta_{\mathrm{stop}}, \Delta_{\mathrm{content}}$ 则是固定历史 $\bar{\nu}$ 上的非参数干预对比。要使上述恒等式与原始 `8K → 24K` 总体预算差精确闭合，固定历史干预必须使用原始 `8K` 生存分布 $\bar{\nu}$、剩余预算 `16K` 并**跨交接点保留重复检测器缓存状态**与原任务权重；既有 `C7/S7` 的“固定 8K 后再给 8K（交接处重置重复检测）”与“共同存活题筛查”属独立机制诊断，不可直接代入总体 24K 恒等式。

---

## 5. Empirical Evidence and Failures

> **数据口径注记**：本节中 $1\mathrm{K} = 1024$ tokens。主面板为 Qwen3-1.7B ← Qwen3-4B-Instruct-2507 在 Math5 共 `630` 题、`6,160` 条回答上的 `u160` 单训练种子审计检查点（MATH-500 每题 4 答，AMC23、AIME24/25/26 每题 32 答；聚合方式为先题内样本等权均值，再任务内题目等权均值，最后五任务等权宏平均；评测统一为温度 `1.0`、top-p `0.95`、输出上限 `24,576` tokens）。
>
> **训练协议与精度注记**：不同分组存在明确训练协议差异：`C7`、`R`、`S7`、`S4` 采用 `B256` RKL（复用 16 次）；`TC`、`TT` 采用 `B64` 全词表 FKL（16K 上限、复用 16 次、学习率 $10^{-6}$，前 80 步由教师生成后从同一权重与优化器状态分叉，`TC` 切回 Current、`TT` 继续教师轨迹）；`C` 为同一 `B64` 全词表 FKL 配方下从头使用 Current 轨迹的独立对照；`R512` 采用 `B64`、16K 训练上限与全局超额惊异软加权。因此**跨协议行间对比不能孤立归因于 FKL vs RKL 或 batch 大小**。数值精度遵循 `writing.md` N.1：准确率、停止率、百分点与区间保留 1 位小数，SNR 保留 2 位小数，标准差统一 $\times 10^{-3}$ 保留 1 位小数，token 数为整数，高精度复算注记保留 3–6 位小数。

### 5.1 Budget Reversals

**表 1：同来源改训练视界（`C7 vs R`）与同视界改来源（`S7 vs C7`）的多预算严格分解与同口径对照（Math5，百分点）**

| 对比组与协议（来源 / 训练 cap）              |     严格 8K 差（同时带）     |    严格 24K 差（同时带）     |   共享 24K（逐点区间）   | 8K→24K 严格分解：$\Delta_{\mathrm{late}} = \Delta W\overline{Q} + \overline{W}\Delta Q$ |  8K→24K 条件项同口径对照（总体严格 / 题级严格 / 总体重判 / 题级重判）  |
| :------------------------------------------- | :--------------------------: | :--------------------------: | :----------------------: | :-------------------------------------------------------------------------------------: | :--------------------------------------------------------------------: |
| **`C7 − R`**（B256 RKL，Cur 7K vs 16K）      | **`-1.8 pp`** `[-3.2, -0.3]` | **`+2.3 pp`** `[+0.6, +3.9]` | `-0.4 pp` `[-1.5, +0.7]` |                        `+4.0 = +1.0 + +3.0`（条件项占 `74.8%`）                         |                  `+3.0` / `+2.6` / `+2.5` / `+2.2 pp`                  |
| **`S7 − C7`**（B256 RKL，Init 7K vs Cur 7K） |   `-3.0 pp` `[-4.9, -1.0]`   |   `-0.5 pp` `[-2.6, +1.5]`   | `-4.0 pp` `[-5.4, -2.7]` |                                  `+2.4 = +1.5 + +0.9`                                   | **`+0.9`** / **`-0.7`** / **`+0.7`** / **`-0.5 pp`**（四者区间均跨零） |
| **`TC − TT`**（B64 FKL，切回 Cur vs 教师）   |   `+4.4 pp` `[+2.5, +6.3]`   |   `+6.6 pp` `[+4.4, +8.8]`   | `+5.4 pp` `[+3.6, +7.3]` |          `+2.2 ≈ +0.2 + +1.9`（4K→12K 重判为 **`+7.4 = +2.2 + +5.1 + +0.1`**）          |                  `+1.9` / `+1.7` / `+1.8` / `+1.7 pp`                  |

_高精度复算注（各项独立舍入，故一位小数分量之和可与总差相差 0.1 pp）：`C7` 严格 8K/24K 为 `42.660% / 50.794%`（`W=45.801%`, `Q=17.758%`, 均长 `9,145`），`R` 为 `44.448% / 48.544%`（`W=38.618%`, `Q=10.606%`, 均长 `5,979`），六位小数精确分解为 `+2.250417 = -1.787500 + 1.018740 + 3.019177`（8K 十三预算同时带原值为 `[-3.249479, -0.325521]`）。_

_`S7 − C7` 统一按五任务等权、任务内题级配对、10,000 次分层 bootstrap（随机种子 `20261216`）计算四个 `8K→24K` 条件项：严格总体条件项为 `+0.932 pp`（95% CI `[-0.222, +2.054]`），严格题级共同支持条件项为 `-0.697 pp`（`[-1.636, +0.212]`），重判总体条件项为 `+0.741 pp`（`[-0.306, +1.789]`，即一位小数 `[-0.3, +1.8]`），重判题级共同支持条件项为 `-0.466 pp`（`[-1.413, +0.463]`，即 `[-1.4, +0.5]`；无共同支持余项 `+0.148 pp`）；24K 端点 `S7 − C7` 原判差为 `+0.651 pp` vs 严格完成差 `-0.547 pp`（区间均跨零）。_

_`TC − TT` 4K→12K 净增量差高精度复算为 `+7.398750 = +2.245637`（未结束比例）`+ +5.076446`（题级条件净得分，`[+3.465387, +6.821172]`）`+ +0.076667`（无共同支持余项），实际 4K→12K 增量 token 差 `-16.433`（`[-133.546, +110.673]`），24K 均长反少 `532` tokens（`7,046` vs `7,578`）；表 1 三组（`C7−R`、`S7−C7` 与 `TC−TT`）的严格分同时置信带均按 13 预算联合构造。_

由表 1 可得三项关键机制事实：

1. **固定来源的训练视界交叉反转**：在不改变训练来源（均为 B256 Current RKL）的前提下，把训练上限从 `16K` 缩短到 `7K` 使测试均长由 `5,979` 增至 `9,145`，并在 13 预算同时置信带下产生严格交叉：24K 优势为 `+2.3 pp`，而 8K 劣势、生存项与条件项分别为 `-1.8`、`+1.0` 与 `+3.0 pp`（各项独立舍入）。这直接否定了“测试均长只是训练均长的单调模仿”以及“长预算反超必须依赖初始来源 $S_0$”的简单假设。
2. **条件续写估计对样本构成（聚合层级）敏感（`S7 - C7`）**：在统一聚合层级后，两套评分口径并未出现“同口径条件项符号反转”——在 `8K → 24K` 上，总体聚合条件项在两套口径下均为正（严格 `+0.9 pp` vs 重判 `+0.7 pp`），而题级共同支持条件项在两套口径下均为负（严格 `-0.7 pp` vs 重判 `-0.5 pp`），且四个估计的置信区间均跨越零。这实证了第 4.1 节关于“总体生存者构成可反转条件项符号”的理论警示；两套口径的真实点估计符号分歧出现在 24K 端点本身（原判 `+0.7 pp` vs 严格 `-0.5 pp`，两者置信区间亦均跨零），原因是 `S7` 24K 原分中含 `0.8 pp`（`0.845625 pp`）触顶得分与 `0.4 pp`（`0.352083 pp`）重复得分。
3. **未检测到额外输出长度成本下的质量主导增益（`Teacher → Current`）**：`TC - TT` 在 `4K → 12K` 收获 `+7.4 pp` 净增量差，分解为 `+2.2 pp` 未结束比例差、`+5.1 pp` 题级共同支持条件净得分提升与 `+0.1 pp` 无共同支持余项；同一区间的全样本答案框转换统计显示“无框后首次提交正确框”净增 `+7.3 pp`（属不同分解口径，不直接嵌套于 `+5.1 pp` 内）。同时该区间增量输出 token 差为 `-16`（95% CI `[-134, +111]` 跨零），表明未检测到平均增量输出 token 差异（严格等成本认证还需预设等价界并计入 prefill、调度与训练开销）。

### 5.2 Stop-Swap Diagnostics

**表 2：截断训练的外轮损失 SNR 审计与 `C7 / S7` 固定 8K（+8K）Stop-Swap 拆分**

| 审计维度与条件                                                  | 核心读数                                                                                                                                                                                                                                                                                                                                                                                                                          | 机制含义与统计边界                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| :-------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **训练外轮损失 SNR 审计（图 12 Panel C & D）**                  | `16K Moving S`: std `11.3e-3`, $\mathrm{SNR}_{\mathrm{outer}} = +0.24$<br>`cap=1K`: std **`17.3e-3`**, $\mathrm{SNR}_{\mathrm{outer}} = -0.08$<br>`R512`: std **`16.4e-3`**, $\mathrm{SNR}_{\mathrm{outer}} = +0.26$<br>`cap=7K`: 所列截断对照中最低 std **`9.3e-3`**, 最高截断 $\mathrm{SNR}_{\mathrm{outer}} = +0.39$<br> 静态 `Fixed T` (FKL 16K) / `Fixed S_0`: std `8.1e-3`, $\mathrm{SNR}_{\mathrm{outer}} = +0.79 / +0.78$ | 上述外轮损失波动（$\mathrm{SNR}_{\mathrm{outer}}$，可取负值）与第 3.2 节任务投影梯度 $\operatorname{SNR}_{\mathrm{task}}^2$ 属不同统计对象；极短截断（`1K`）的高波动与 `7K` 的较低波动启发了信号饱和假说 M1，但对 M1 的直接检验仍需实测任务梯度 SNR（`P0-3`）                                                                                                                                                                                                     |
| **固定 8K (+8K) Stop-Swap（`163` 共同未完题，`C7 − S7` 方向）** | `C7 / C7`: 停 `60.2%`, 原 `27.8%`, 严 `25.4%`, 长 `5,408`<br>`S7 / C7`: 停 `28.6%`, 原 `20.1%`, 严 `16.3%`, 长 `6,783`<br>`S7 / S7`: 停 `25.2%`, 原 `20.0%`, 严 `14.5%`, 长 `6,904`<br>`C7 / S7`（反向格，以下三项点估计均为核外补全规则下的敏感性点估计，非点识别结果）: 停 `55.9%`, 原 `28.0%`, 严 `25.5%`, 经过无支持 **`48.3%`**, 真实未定义质量 $\rho = \mathbf{48.0\%}$, 自然停止率部分识别界 **`[11.3%, 59.3%]`**          | 单向路径下，总自然停止率差 **`+35.0 pp`** = 换停止规则 **`+3.4 pp`** `[+0.2, +6.6]` + 内容/状态差 **`+31.6 pp`** `[+23.6, +39.7]`；严格分差 **`+10.9 pp`** = 停止规则 **`+1.8 pp`** **`[-0.9, +4.5]`** + 内容/状态差 **`+9.1 pp`** **`[+4.1, +14.1]`**（停止规则严格分差区间跨零，尚不能确认换停止规则可改善严格准确率；反向格括号区间为自然停止率的分布无关部分识别界，非抽样 CI，从头 `0K+24K` 经过无支持 `70.6%`、$\rho=69.1\%$、部分识别界 `[24.9%, 94.0%]`） |

_表 2 精确复算注：按实际抽样停止计算，总自然停止差为 `35.00 pp`，单向替换停止规则恢复 `3.39 pp`；按沿路径积分自然停止概率计算，总差为 `34.78 pp`，单向替换停止规则恢复 `3.06 pp`。_

**从固定结尾探针到动态交互的区分**：在固定 `R` 的 100 条自然结尾上直接读取原生停止概率时，`C7` 与 `S7` 相差 `70.8 pp`（`90.7%` vs `19.8%`），在 `C7` 自己结尾上相差 `80.9 pp`（`90.7%` vs `9.8%`）。然而在动态续写中，沿路径扫描停止概率显示（在统一使用 `C7` 停止规则下，该指标刻画路径上至少一次达到 `50%` 停止概率的阈值到达率，与下述积分自然停止率属不同统计量）：`C7` 内容路径有 `59.7%` 至少一次达到 `50%` 停止概率，而 `S7` 内容路径仅 `28.4%` 到达该高停止概率状态（注意：达到 `50%` 停止概率并不等同于已完成正确解答）。按**实际抽样停止**计算，总自然停止差为 `35.0 pp`，单向替换停止规则恢复 `3.4 pp`；按**沿路径积分自然停止概率**计算，总差为 `34.8 pp`，替换停止规则恢复 `3.1 pp`（两位小数精确值见表 2 注）。两者分开报告均表明：静态结尾的巨大 EOS 差距无法直接等同于自由生成中的完成率或准确率增益，从而凸显了状态依赖停止优势 $D_0(h_t, b_t)$（Lemma 1）的重要性（对 $D_0$ 的直接探针实测留待后续工作）。

### 5.3 Failure Cases and Boundaries

遵循 `writing.md` S.10 与 G.4，我们正面集中呈现已观测到的五类失败案例与理论边界：

1. **跨教师 - 学生不存在普适反转（`R1 ← JustRL` 反例）**：在旧 `31K` 协议下，`R1 ← JustRL` 的 $S_0 - S$ 在 `8K / 16K / 24K / 31K` 分别为 `-0.3 / -0.7 / -0.5 / -0.5 pp`（`[-2.9, +1.9]`），全程未出现长预算反超；而在 `R1 ← Polaris` 上，$S_0$ 均长（`14,746`）甚至略短于 $S$（`15,154`）却在 24K 点估计领先 `+1.4 pp`。这些历史点估计不支持“平均长度更长”和“来源必引发长预算反转”作为普遍定律成立。
2. **多次交叉与非单调排序（`Hard R512` 反例）**：在 `B64 Math3` 协议下，`Qwen Hard R512` 相对 `Full 16K` 在 `2K / 8K / 24K` 点估计依次为 `+3.1 / -3.0 / +2.1 pp`（其中后两点同时置信带跨零），点估计呈现两次交叉，说明单一的“变慢系数”或单调阈值无法刻画全部多预算曲线。
3. **短截断信息饥饿与长尾触顶恶化（`cap=1K` 与 `S7/S4` 反例）**：`cap=1K` 截断伴随更高的外轮损失波动（std 升至 `17.3e-3`，signed $\mathrm{SNR}_{\mathrm{outer}} = -0.08$）；而 `S7 / S4` 虽在 24K 原判高分，却付出了 `30.9% / 33.2%` 的 24K 触顶率与 `47.1% / 46.3%` 的低四次各 6K 覆盖率，在共享 24K 上显著输给 `R` 与 `C7`（分别报告：`S7 − C7` 为 `-4.0 pp`，`S4 − C7` 约 `-4.0 pp`，`S7 − R` 为 `-4.4 pp`，`S4 − R` 为 `-4.5 pp`）。
4. **Top-p 支持缺失阻止对称归因（`C7 / S7` 反例）**：在 `C7 / S7` 反向交叉格中，8K 交接有 `48.3%` 样本经过无支持位置（真实未定义需求质量 $\rho = 48.0\%$，自然停止率部分识别界 `[11.3%, 59.3%]`），从头 `0K+24K` 经过无支持位置达 `70.6%`（$\rho = 69.1\%$，部分识别界 `[24.9%, 94.0%]`），因此不能基于对称 Shapley 公式宣称已把 `C7 vs S7` 交互项精确拆净。
5. **观测证据到因果声称的待补边界**：`C7 vs R` 的 `+3.0 pp` 严格条件项尚属描述性分解，`C7` 与 `R` 的 `Stop-Swap`（`P0-1`）与 5 档训练 cap 多随机种子剂量响应（`P0-2`）尚未完成，故本文不将 `7K` 宣称为已验证的通用最优超参。

---

## 6. Related Work

**Horizon truncation and rollout sources in on-policy distillation.** Prior work modifies the state visitation distribution of sequential distillation [^gkd24] [^minillm24] by changing who generates training prefixes or how far trajectories are rolled out. R-OPD [^ropd] shows that switching between moving-student and initial-student rollouts reverses test accuracy rankings between 16K and 32K budgets under a fixed 16K training cap, and explores gradient-drift-triggered switching alongside EOS loss masking. Semi-OPD [^semi] analyzes initial-policy overlap and training spans, while prefix distillation [^prefix], POPD [^popd], ESR [^esr], SH-OPD [^sh], ADWIN [^adwin], and STOPD [^stopd] alter supervision horizons via prefix cutting, progressive or random horizon sampling, or survival-weighted early stopping, and StableOPD [^stable] addresses length inflation and collapse. Our work complements these studies by holding the rollout source fixed to isolate the training horizon itself, quantifying the `token-mean` length-weighting bias, and formulating falsifiable marginal SNR conditions for interior horizon optima.

**Budget-dependent evaluation and competing risks.** Standard fixed-horizon averages obscure whether gains stem from solving harder prompts or simply writing longer outputs. Building on classical competing-risks cumulative incidence analysis [^kalbfleisch02] and Kitagawa–Oaxaca–Blinder decompositions [^kitagawa55] [^oaxaca73], recent frameworks model reasoning under token budgets through competing risks of correct completion, incorrect completion, and censoring (CRATER) [^crater], establish simultaneous inference for pass@$k$ crossovers [^cross], and benchmark equal-compute restart baselines against long continuation [^restart]. Extending this competing-risks foundation, we formalize a two-protocol decomposition contrasting strict natural completion against negative-flip-permitting prefix regrading, showing that conditional continuation estimates can switch signs across prompt-composition aggregation levels while endpoint raw and strict rankings can diverge.

**Stopping calibration and sequence-level credit assignment.** Several studies examine why distilled students fail to terminate properly, linking length inflation to multi-EOS probability disagreement [^eos], missing sequence-level future-cost terms in semi-gradient OPD [^gammaopd26] [^whichtok26] [^williams92] [^sutton18], and position or prefix bias [^posbias] [^decouple26]. Rather than treating stopping solely via terminal scoring or uniform logit adjustments, we formulate dynamic fixed-history Stop-Swap interventions—combining Shapley attribution [^shapley53] with Manski-style distribution-free partial identification bounds [^manski90] under top-p truncation—and specialize the performance-difference lemma [^kakade02] to stopping rules to clarify when stopping-probability shifts align with state-specific continuation value.

---

## 7. Conclusion and Discussion

**Beyond average length: horizons as dual filters.** Our theoretical and empirical audit demonstrates that the training horizon in OPD is neither a mere compute knob nor a uniform scale factor for output length. Under `token-mean` aggregation, changing the training cap $C$ reshapes the effective prefix measure, shifts prompt weights via $\mathbb{E}[T_C \mid x] / Z_C$ (yielding size-biased mean trajectory length $\mathbb{E}[T_C^2]/\mathbb{E}[T_C]$), and filters whether training updates encounter high-variance tail states. Consequently, shortening the training cap from 16K to 7K can lengthen test-time outputs while reversing strict accuracy rankings across evaluation budgets—a phenomenon governed by the interaction of early accuracy, survival to longer budgets, and conditional continuation quality.

**Why uniform EOS shifts need not improve accuracy and where future terms fit.** A key implication of Lemma 1 and our fixed-history Stop-Swap audit is that stopping behavior cannot be separated from the states visited during continuation. On fixed terminal prefixes, `C7` and `S7` differ by over 70 pp in instantaneous stopping probability, yet swapping only the stopping rule along dynamic rollouts recovers just 3.4 pp of the 35.0 pp natural-completion gap (and +1.8 pp [-0.9, +4.5] in strict accuracy); the remaining 31.6 pp remains and coincides with `S7` continuation paths visiting far fewer high-stopping states. Because Lemma 1 requires a positive weighted inner product $\mathbb{E}_{d_{s_1}}[\Delta s(h_t) D_0(h_t, b_t)] > 0$, uniformly boosting EOS logits need not improve accuracy unless $D_0$ is aligned along visited states. Similarly, omitting the sequence-level future term $G_{\mathrm{future}, C}$ and denominator gradient $-\mathcal{L}_C \nabla \log Z_C$ offers a concrete candidate mechanism for horizon-dependent credit assignment, though its causal contribution requires dedicated `Local` versus `Local+Future_centered` interaction experiments.

**Limitations and adaptive outlook.** Several critical gaps remain open before confirming universal horizon schedules. First, our strongest `C7 vs R` budget reversal rests on single-seed audited checkpoints, and the decisive `C7 vs R` fixed-history Stop-Swap intervention (`P0-1`) as well as the five-cap multi-seed dose-response curve (`P0-2`) remain to be executed. Second, top-p truncation induces substantial unsupported states (`48.3%` traversal and $\rho = 48.0\%$ undefined mass in the reverse `C7/S7` cell), constraining symmetric Shapley attribution to one-way paths or distribution-free bounds. Finally, our saturating-signal model predicts that the model SNR sweet spot $z^\star_{\mathrm{SNR,M1}}(t) = \tau_{s,t} u^\star(\beta_t)$ should evolve across training as effective reasoning depth $\tau_{s,t}$ or effective variance exponent $\beta_t$ shifts; testing whether online marginal-benefit selection outperforms tuned fixed schedules on deployment accuracy—once all probe compute is accounted for—remains our immediate next step.

---

## Appendix A: Complete Mathematical Proofs

> 若最终排版后附录超过 5 页，按 `writing.md` AP.2 在附录开头增设目录（`\minitoc` 或带 `\hyperref` 的分节索引）。以下各节保持与正文一致的符号体系。

### A.1 Proposition 1（前缀重加权、梯度分解与停止 KL 链式分解）证明

**第一部分（前缀测度与 `token-mean` 长度偏置）**：由指示函数展开 $\sum_{t=1}^{T_C} \ell_\theta(h_t) = \sum_{t=1}^C \mathbf{1}_{\{T \ge t\}} \ell_\theta(h_t)$，两边对分布 $P_\theta$ 取期望，利用 Fubini 定理与 $w_t(\theta) = \Pr_\theta(T \ge t)$（跳过 $w_t(\theta)=0$ 的零概率位置，并在 $w_t(\theta)>0$ 时取 $\mu_{t,\theta} = \mathcal{L}_\theta(h_t \mid T \ge t)$），得：

$$N_C(\theta) = \sum_{t=1}^C \mathbb{E}_\theta\big[\mathbf{1}_{\{T \ge t\}} \ell_\theta(h_t)\big] = \sum_{\substack{1 \le t \le C \\ w_t(\theta) > 0}} w_t(\theta)\, \mathbb{E}_{h \sim \mu_{t,\theta}}[\ell_\theta(h)], \qquad Z_C(\theta) = \mathbb{E}_\theta[T_C] = \sum_{t=1}^C w_t(\theta).$$

两式相除即得 $\mathcal{L}_C(\theta) = \mathbb{E}_{h \sim \bar{\mu}_{C,\theta}}[\ell_\theta(h)]$。对任意满足 $T_{i,C} \ge 1$ 的截断轨迹，定义轨迹内平均损失 $\bar{\ell}_i := \frac{1}{T_{i,C}} \sum_{t=1}^{T_{i,C}} \ell_\theta(h_{i,t})$，则 $\mathcal{L}_C(\theta) = \frac{\mathbb{E}_\theta[T_C \bar{\ell}]}{\mathbb{E}_\theta[T_C]} = \mathbb{E}_{Q_{\mathrm{len}}}[\bar{\ell}]$，其中合法概率测度 $dQ_{\mathrm{len}}/dP_\theta = T_C / \mathbb{E}_\theta[T_C]$ 给出有效平均长度：

$$\mathbb{E}_{Q_{\mathrm{len}}}[T_C] = \frac{\mathbb{E}_\theta[T_C^2]}{\mathbb{E}_\theta[T_C]} = \mathbb{E}_\theta[T_C] + \frac{\operatorname{Var}_\theta(T_C)}{\mathbb{E}_\theta[T_C]}.$$

**第二部分（完整梯度与半梯度分解）**：由商法则，$\nabla_\theta \mathcal{L}_C = \frac{\nabla_\theta N_C}{Z_C} - \mathcal{L}_C \nabla_\theta \log Z_C$。显式写出题目分布与截断轨迹概率（要求轨迹由当前可微策略 $p_\theta$ 采样生成；若使用冻结 $S_0$、教师、旧策略或 replay 数据，下述 score-function 展开不直接适用）：

$$N_C(\theta) = \mathbb{E}_{x \sim P_X}\!\left[\sum_{\tau_C} P_\theta(\tau_C \mid x) \sum_{k=1}^{|\tau_C|} \ell_\theta(h_k)\right].$$

在条件分布支持于求导邻域内固定、停止/截断规则在给定 $(h, a)$ 后不显式依赖 $\theta$、且满足可积性与求导 - 期望可交换条件下，对 $P_\theta(\tau_C \mid x)$ 求导并利用 $\mathbb{E}_\theta[\psi_m \mid h_m] = 0$（对 $m \ge k$ 的当前或未来得分项条件期望为零），得：

$$\nabla_\theta N_C(\theta) = \mathbb{E}_\theta\!\left[\sum_{k=1}^{T_C} \left(g_k + \ell_\theta(h_k)\sum_{t=1}^{k-1} \psi_t\right)\right] = \mathbb{E}_\theta\!\left[\sum_{t=1}^{T_C} g_t\right] + \mathbb{E}_\theta\!\left[\sum_{t=1}^{T_C} \psi_t \sum_{k=t+1}^{T_C} \ell_\theta(h_k)\right].$$

将 $\ell_\theta(h_k)$ 替换为常数 $1$（此时 $g_k = 0$），得 $\nabla_\theta Z_C(\theta) = \mathbb{E}_\theta[\sum_{t=1}^{T_C} \psi_t (T_C - t)]$。代入 $\mathcal{L}_C \nabla_\theta \log Z_C = \frac{\mathcal{L}_C}{Z_C}\nabla_\theta Z_C$ 合并即得中心化表达。

**第三部分（自然停止覆盖与 KL 链式分解）**：覆盖单调性由事件不交并 $\{T \le C+1, \mathcal{E}_{\mathrm{nat}}\} = \{T \le C, \mathcal{E}_{\mathrm{nat}}\} \dot{\cup} \{T = C+1, \mathcal{E}_{\mathrm{nat}}\}$ 直接得到。对固定历史 $h$，设 $s_p = \sum_{a \in E} p_\theta(a \mid h) \in (0, 1)$、$s_q = \sum_{a \in E} q(a \mid h)$（教师正支持保证 $s_q > 0$ 且当 $1 - s_p > 0$ 时 $1 - s_q > 0$；边界处按 $0\log 0 = 0$ 约定在相应退化分支跳过零概率项），定义条件分布 $r_p(a) = \frac{p_\theta(a \mid h)}{1-s_p}$（$a \in N$）与 $e_p(a) = \frac{p_\theta(a \mid h)}{s_p}$（$a \in E$），直接按 $E$ 与 $N$ 拆分 KL 求和即得三项链式分解。$\square$

### A.2 Theorem 1（负面基线、边际信号与协方差感知 SNR 判据）证明

**第一部分（负面基线）**：直接代入 $G_C = \sum_{t=1}^C w_t m_t / \sum_{t=1}^C w_t$。(a) $m_t = v \Rightarrow G_C = v$；(b) $m_t = t v, w_t = 1 \Rightarrow G_C = \frac{C+1}{2}v$，从而 $S_C = \frac{C+1}{2} d^\top M v$（当 $d^\top M v > 0$ 时严格递增，当 $d^\top M v < 0$ 时严格递减，当 $d^\top M v = 0$ 时恒为零）；(c) 若标量投影 $b_t^{\mathrm{sig}}$ 严格单调递减且 $w_{C+1} > 0$（从而 $\alpha_C > 0$），由 $S_{C+1} - S_C = \alpha_C (b_{C+1}^{\mathrm{sig}} - S_C)$ 与 $b_{C+1}^{\mathrm{sig}} < b_t^{\mathrm{sig}}$（$\forall t \le C$）可得 $b_{C+1}^{\mathrm{sig}} < S_C$，故 $S_C$ 严格单调下降（若 $w_{C+1} = 0$ 则 $\alpha_C = 0$ 且 $S_{C+1} = S_C$）；而反例 $w_t=1$、确定性信号 $b_1^{\mathrm{sig}}=1, b_2^{\mathrm{sig}}=3, b_3^{\mathrm{sig}}=0$ 给出 $S_1=1, S_2=2, S_3=4/3$，无噪声亦有内部最大点。

**第二部分（边际信号条件）**：由 $Z_{C+1} = Z_C + w_{C+1}$ 与 $Z_{C+1} G_{C+1} = Z_C G_C + w_{C+1} m_{C+1}$，移项整理得 $G_{C+1} - G_C = \alpha_C (m_{C+1} - G_C)$。两边左乘 $d^\top M$ 得 $S_{C+1} - S_C = \alpha_C(b_{C+1}^{\mathrm{sig}} - S_C)$。当 $w_{C+1} > 0$ 时 $\alpha_C > 0$，充要条件与单峰推论随之成立。

**第三部分（无独立性假设的边际 SNR 判据）**：因 $U_{C+1} = U_C + X_{C+1}$，有 $a_{C+1} = a_C + \Delta a_C$ 且 $v_{C+1} = v_C + \delta v_{C+1}$，其中 $\delta v_{C+1} = \operatorname{Var}(X_{C+1}) + 2\operatorname{Cov}(U_C, X_{C+1})$。在 $a_C > 0, v_C > 0, v_{C+1} > 0$ 下，不等式 $\frac{a_{C+1}^2}{v_{C+1}} > \frac{a_C^2}{v_C}$ 等价于 $(a_C + \Delta a_C)^2 v_C > a_C^2 (v_C + \delta v_{C+1})$，整理并同除以 $a_C^2 v_C > 0$ 即证。$\square$

### A.3 Theorem 2（模型假设 M1 下的条件 SNR 甜点与参数边界）证明

令 $u = z / \tau_s > 0$，则 $\mathcal{R}_\beta(z) = \frac{a_\infty^2}{\sigma^2 \tau_s^\beta}\frac{(1 - e^{-u})^2}{u^\beta}$。当 $0 < \beta < 2$ 时，对数求导得：

$$\frac{d}{du}\log \mathcal{R}_\beta(u\tau_s) = \frac{2 e^{-u}}{1 - e^{-u}} - \frac{\beta}{u} = \frac{2u - \beta(e^u - 1)}{u(e^u - 1)}.$$

因分母在 $u > 0$ 恒正，导数符号由分子 $f_\beta(u) := 2u + \beta - \beta e^u$ 决定。注意到 $f_\beta(0) = 0$、$f_\beta'(0) = 2 - \beta > 0$、$f_\beta''(u) = -\beta e^u < 0$（在 $(0, \infty)$ 严格凹）且 $\lim_{u \to \infty} f_\beta(u) = -\infty$，故存在唯一正根 $u^\star(\beta)$ 满足 $e^{u^\star} = 1 + \frac{2 u^\star}{\beta}$，且 $f_\beta(u) > 0$ 对 $u \in (0, u^\star(\beta))$ 成立、$f_\beta(u) < 0$ 对 $u \in (u^\star(\beta), \infty)$ 成立。

将超越方程等价改写为 $\left(u + \frac{\beta}{2}\right)e^{-u} = \frac{\beta}{2}$。作变量替换 $y = u + \frac{\beta}{2}$，则 $y e^{-y} = \frac{\beta}{2} e^{-\beta/2}$，进而 $(-y)e^{-y} = -\frac{\beta}{2} e^{-\beta/2}$。因 $0 < \frac{\beta}{2} < 1$，主分支对应 $W_0\!\left(-\frac{\beta}{2} e^{-\beta/2}\right) = -\frac{\beta}{2}$ 从而给出零根 $u = 0$；唯一正根 $u^\star(\beta)$ 只能来自负分支 $W_{-1}$：
$$u^\star(\beta) = -W_{-1}\!\left(-\frac{\beta}{2}e^{-\beta/2}\right) - \frac{\beta}{2}.$$
结合 $\lim_{z \to 0^+} \mathcal{R}_\beta(z) = 0$（由 $1 - e^{-u} \sim u$ 且 $2 - \beta > 0$）与 $\lim_{z \to \infty} \mathcal{R}_\beta(z) = 0$，$z^\star_{\mathrm{SNR,M1}} = \tau_s u^\star(\beta)$ 为唯一全局最大值。

比较静态：$\partial z^\star_{\mathrm{SNR,M1}} / \partial \tau_s = u^\star(\beta) > 0$；写 $\psi(u^\star) := \frac{2u^\star}{e^{u^\star} - 1} = \beta$，因 $\psi'(u) = \frac{2(e^u - 1 - u e^u)}{(e^u - 1)^2} < 0$（$\forall u > 0$），故 $\partial z^\star_{\mathrm{SNR,M1}} / \partial \beta = \tau_s \frac{du^\star}{d\beta} < 0$。边界情形：$\beta = 0$ 时 $\mathcal{R}_0(z) = \frac{a_\infty^2}{\sigma^2}(1 - e^{-z/\tau_s})^2$ 严格单增；$\beta = 2$ 时 $f_2(u) = 2(u + 1 - e^u) < 0$（$\forall u > 0$），$\mathcal{R}_2(z)$ 在 $z > 0$ 上严格递减，其上确界在 $z \to 0^+$ 时取得极限；$\beta > 2$ 时 $\lim_{z \to 0^+} \mathcal{R}_\beta(z) = +\infty$。$\square$

### A.4 单步改善下界、局部二次等价性与比值估计量渐近方差

**引理 A.1（$L$-光滑单步任务改善下界）**：设任务损失 $R$ 为 $L$-光滑，固定步长 $\eta > 0$ 与固定（或条件于当前优化器状态的）对称正定预条件 $M \succ 0$，随机更新 $\theta^+ = \theta - \eta M \widehat{G}_C$ 满足 $\mathbb{E}[\widehat{G}_C] = G_C$、$\operatorname{Cov}(\widehat{G}_C) = \Sigma_C$。由 $L$-光滑不等式：

$$R(\theta - \eta M \widehat{G}_C) \le R(\theta) - \eta d^\top M \widehat{G}_C + \frac{L\eta^2}{2}\|M\widehat{G}_C\|^2.$$

两边取期望并代入 $\mathbb{E}\|M\widehat{G}_C\|^2 = \|MG_C\|^2 + \operatorname{tr}(M\Sigma_C M) =: D_C$，得 $\mathbb{E}[R(\theta) - R(\theta^+)] \ge \mathcal{B}_C := \eta S_C - \frac{L\eta^2}{2} D_C$，该下界提高当且仅当 $\Delta S_C > \frac{L\eta}{2}\Delta D_C$。注意实际有限 batch 比值估计一般满足 $\mathbb{E}[\sum_i U_i / \sum_i T_i] \neq \mathbb{E}[U]/\mathbb{E}[T]$，应用于有限 batch 时应替换为 $\widetilde{G}_C = \mathbb{E}[\widehat{G}_C]$ 或保留显式比值偏差项。$\square$

**引理 A.2（一维二次模型等价性）**：令 $H_C$ 为一维随机更新方向，满足 $\mathbb{E}[H_C] = a_C$、$\operatorname{Var}(H_C) = v_C > 0$（从而 $a_C^2 + v_C > 0$；退化情形 $a_C = v_C = 0$ 时改善恒为零）。假设沿更新方向 $u = \eta_C H_C$ 的任务损失在所有允许步长 $\eta_C \ge 0$ 上精确满足二次模型 $R(\theta - u) = R(\theta) - du + \frac{h}{2}u^2$（$d, h > 0$；若仅为局部 Taylor 近似，最大化必须限制在近似有效且余项可控的步长邻域内），并允许对每个 cap 单独优化 $\eta_C \ge 0$。则 $\mathbb{E}[\Delta R_C] = \eta_C d a_C - \frac{h \eta_C^2}{2}(a_C^2 + v_C)$。当 $a_C > 0$ 时唯一最优步长 $\eta_C^\star = \frac{d a_C}{h(a_C^2 + v_C)} > 0$；当 $a_C \le 0$ 时受非负约束 $\eta_C^\star = 0$。统一写为：

$$\max_{\eta_C \ge 0} \mathbb{E}[\Delta R_C] = \frac{d^2}{2h}\frac{[a_C]_+^2}{a_C^2 + v_C}, \qquad \text{其中 } [a_C]_+ = \max(a_C, 0).$$

当 $a_C > 0$ 时上式等于 $\frac{d^2}{2h}\frac{\operatorname{SNR}_{\mathrm{task}}^2(C)}{1 + \operatorname{SNR}_{\mathrm{task}}^2(C)}$，由 $x \mapsto \frac{x}{1+x}$ 在 $x > 0$ 严格递增，最大化单步改善等价于最大化 $\operatorname{SNR}_{\mathrm{task}}^2(C)$。$\square$

**引理 A.3（有限 Batch 随机比值估计量渐近正态性）**：设 $(U_{i,C}, T_{i,C})_{i=1}^n$ 为独立同分布轨迹样本且具有有限二阶矩，$Z_C = \mathbb{E}[T_C] > 0$，记 $\bar{U}_n = \frac{1}{n}\sum_i U_{i,C}$、$\bar{T}_n = \frac{1}{n}\sum_i T_{i,C}$、$S_C = \mathbb{E}[U_C]/Z_C$。由代数分解：

$$\sqrt{n}(\widehat{S}_C - S_C) = \sqrt{n}\left(\frac{\bar{U}_n}{\bar{T}_n} - S_C\right) = \frac{1}{\bar{T}_n} \cdot \frac{1}{\sqrt{n}}\sum_{i=1}^n (U_{i,C} - S_C T_{i,C}).$$

因 $\mathbb{E}[U_C - S_C T_C] = 0$，由大数定律 $\bar{T}_n \xrightarrow{p} Z_C > 0$、中心极限定理与 Slutsky 定理，即得 $\sqrt{n}(\widehat{S}_C - S_C) \Rightarrow \mathcal{N}\big(0, \operatorname{Var}(U_C - S_C T_C)/Z_C^2\big)$。$\square$

### A.5 Proposition 2（双口径多预算恒等式与共同支持分解）证明

**第一部分（严格自然完成与竞争风险）**：将事件 $\{T \le B, F=\mathrm{stop}, Y=1\}$ 拆为 $\{T \le c, F=\mathrm{stop}, Y=1\} \dot{\cup} \{T > c, T \le B, F=\mathrm{stop}, Y=1\}$，取概率并用条件概率定义（当 $W_\pi(c) = 0$ 时第二项联合概率为 $0$）即得 $A_\pi(B) = A_\pi(c) + W_\pi(c)Q_\pi(c, B)$。在 $c < B$ 的共同评测终点之前，由条件概率链式法则（无需 Markov 假设）得 $\Pr(T > c) = \prod_{t=1}^c \Pr(T > t \mid T \ge t) = \prod_{t=1}^c (1 - \lambda_t^+ - \lambda_t^- - \lambda_t^r)$，且按首次自然正确停止时刻互斥求和得 $A_\pi(B) = \sum_{t=1}^B W_\pi(t-1)\lambda_t^+$。

**第二部分（对称策略差）**：对 $W_1 Q_1 - W_0 Q_0$ 应用双线性恒等式 $(W_1 - W_0)\frac{Q_1 + Q_0}{2} + \frac{W_1 + W_0}{2}(Q_1 - Q_0)$ 并代入两策略差即证。

**第三部分（前缀重判分解）**：由 $Y_c, Y_B \in \{0, 1\}$ 及“已吸收轨迹不再变分”（$T \le c \Rightarrow Y_B = Y_c$），有 $Y_B - Y_c = \mathbf{1}_{\{Y_c=0, Y_B=1\}} - \mathbf{1}_{\{Y_c=1, Y_B=0\}} = \mathbf{1}_{\{T > c\}}(Y_B - Y_c)$。两边取期望（当 $W_\pi(c) = 0$ 时联合增量项 $W_\pi(c) J_\pi(c, B)$ 直接取 $0$）得 $P_\pi(B) - P_\pi(c) = W_\pi(c) J_\pi(c, B)$。按题目 $x$ 取条件期望 $G_i(x) = W_i(x) J_i(x)$（当 $W_i(x) = 0$ 时 $G_i(x) = 0$），在共同支持集 $\mathcal{X}_+ = \{x : W_1(x)W_0(x) > 0\}$ 上逐题应用双线性恒等式，在补集 $\mathcal{X}_+^c$ 上保留 $G_1(x) - G_0(x)$，对 $P_X$ 取期望即证。$\square$

### A.6 Theorem 3（Stop-Swap 识别、单向路径与部分识别界）证明

**第一部分（向后归纳非参数识别）**：在一致历史（A1）、模块可独立查询（A2）与正支持（A3）下，任意可达状态 $(h, b)$ 的一步转移核 $K_{j,i}(\cdot \mid h)$ 均有唯一定义。当 $b = 0$ 或 $h$ 已触及外部重复吸收规则时，边界价值 $V_{j,i}(h, b)$ 由固定判题协议与停止规则（A4–A5）唯一给定。对 $b \ge 1$，由条件期望展开下一步动作得唯一 Bellman 递推式，沿 $b = 0, 1, \dots, b_{\max}$ 向后归纳即在全部可达历史上唯一识别 $V_{j,i}(h, b)$，对 $H \sim \nu$（A6）积分即得 $V_{j,i}^\nu(b)$。

**第二部分（Shapley 归因与条件单向路径）**：直接展开 $\phi_S + \phi_R = \frac{1}{2}(\delta_S^{(0)} + \delta_S^{(1)} + \delta_R^{(0)} + \delta_R^{(1)}) = V_{11} - V_{00}$，且 $\delta_S^{(1)} - \delta_S^{(0)} = \delta_R^{(1)} - \delta_R^{(0)} = I$。单向路径恒等式在 $V_{01}$ 或 $V_{10}$ 分别满足 A1–A6 可识别时由望远镜加减直接成立。

**第三部分（分布无关部分识别界）**：将任何与已知支持核相容的补全策略之期望回报分解为 $V_{j,i} = \mathbb{E}[Y \mathbf{1}_{U^c}] + \mathbb{E}[Y \mathbf{1}_U]$。在首次触发未定义续写事件 $U$ 之前的所有轨迹转移完全由已知子概率核确定，故安全事件均值 $m_{j,i} = \mathbb{E}[Y \mathbf{1}_{U^c}]$ 与未定义需求质量 $\rho_{j,i} = \Pr(U)$ 均被已知子核点识别。因 $Y \in [0, 1]$，直接成立 $0 \le \mathbb{E}[Y \mathbf{1}_U] \le \Pr(U) = \rho_{j,i}$（无需对 $\rho_{j,i} = 0$ 情形定义条件期望），故 $m_{j,i} \le V_{j,i} \le m_{j,i} + \rho_{j,i}$，两单元差保守界随之成立。$\square$

### A.7 Lemma 1、Main Theorem 与单轮自适应选择界证明

**Lemma 1（停止优势性能差引理，重写边界证明）**：对所有非吸收活跃状态 $(h, b)$（$b \ge 1$），定义价值差 $\Delta V(h, b) := V_{r, s_1}(h, b) - V_{r, s_0}(h, b)$。由两者的 Bellman 方程：

$$ \begin{aligned}
V_{r, s_1}(h, b) &= s_1(h) R_{\mathrm{stop}}(h) + \big(1 - s_1(h)\big)\sum_{a \in N} r(a \mid h) V_{r, s_1}(ha, b-1), \\
V_{r, s_0}(h, b) &= s_0(h) R_{\mathrm{stop}}(h) + \big(1 - s_0(h)\big)\sum_{a \in N} r(a \mid h) V_{r, s_0}(ha, b-1),
\end{aligned}$$

相减并加减 $\big(1 - s_1(h)\big)\sum_{a \in N} r(a \mid h) V_{r, s_0}(ha, b-1) = \big(1 - s_1(h)\big) V_{\mathrm{cont}, 0}(h, b)$，利用 $D_0(h, b) = R_{\mathrm{stop}}(h) - V_{\mathrm{cont}, 0}(h, b)$ 得：

$$\Delta V(h, b) = \big(s_1(h) - s_0(h)\big) D_0(h, b) + \big(1 - s_1(h)\big)\sum_{a \in N} r(a \mid h)\,\Delta V(ha, b-1).$$

在所有共享的已吸收边界（自然停止、外部重复吸收）以及预算耗尽边界（$b = 0$）上，$s_1$ 与 $s_0$ 采用同一边界评分协议，故 $\Delta V(h, b) = 0$ 在所有终止边界精确成立。沿 $(\nu, r, s_1)$ 生成过程自初始状态 $(H, b_0)$（$H \sim \nu$）逐层递归展开至终止边界，即得：

$$V_{r, s_1}^\nu - V_{r, s_0}^\nu = \mathbb{E}_{\nu, r, s_1}\!\left[\sum_{t:\,\mathrm{active}} \big(s_1(h_t) - s_0(h_t)\big)\, D_0(h_t, b_t)\right].\quad\square$$

**Main Theorem**：展开 $\int (q_1 - q_0)\, d\frac{\nu_1 + \nu_0}{2} + \int \frac{q_1 + q_0}{2}\, d(\nu_1 - \nu_0)$，交叉项 $\frac{1}{2}\int q_1 d\nu_0 - \frac{1}{2}\int q_0 d\nu_1$ 精确抵消，余下 $\int q_1 d\nu_1 - \int q_0 d\nu_0 = Q_1 - Q_0$。在对角格重现原策略条件分布且 $\bar{\nu}$ 满足 A1–A6 支持条件时，由 Theorem 3(2) 将固定平均历史上的策略差 $\int(q_1 - q_0)d\bar{\nu}$ 对应为 $V_{11}^{\bar{\nu}} - V_{00}^{\bar{\nu}} = \phi_S^{\bar{\nu}} + \phi_R^{\bar{\nu}}$，再代入 Proposition 2(2) 即得五项主分解。$\square$

**单轮自适应局部选择界（附录 B 调度依据）**：若在给定迭代轮 $t$ 对有限候选集合 $\mathcal{C}$ 以至少 $1 - \delta$ 概率满足 $\sup_{C \in \mathcal{C}} |\widehat{J}_t(C) - J_t(C)| \le \epsilon_t$，令 $\widehat{C}_t = \arg\max_C \widehat{J}_t(C)$、$C_t^\star = \arg\max_C J_t(C)$，则：

$$J_t(C_t^\star) - J_t(\widehat{C}_t) = \big(J_t(C_t^\star) - \widehat{J}_t(C_t^\star)\big) + \big(\widehat{J}_t(C_t^\star) - \widehat{J}_t(\widehat{C}_t)\big) + \big(\widehat{J}_t(\widehat{C}_t) - J_t(\widehat{C}_t)\big) \le \epsilon_t + 0 + \epsilon_t = 2\epsilon_t.\quad\square$$

需要明确：该式仅为**单轮静态选择误差界**，不能直接推出跨多轮动态训练的累计 regret 界、参数轨迹稳定性或最终部署准确率保证。

---

## Appendix B: Experimental Plan, Proposed Pre-Registration, and Figure List

> **状态声明**：以下矩阵与判据为拟提交的**待冻结预注册实验计划（Proposed Pre-Registration Protocol）**；当前尚无已冻结时间戳或公开注册号，所有主文结论均严守第 5 节已审计证据边界。

### B.1 最小补实验执行矩阵（按对核心主张重要度排序）

| 优先级 | 实验代号与名称 | 具体设计（固定控制与采样配额） | 直接验证的理论与判别机制 | 成本评估 |
| :---: | :--- | :--- | :--- | :---: |
| **P0-1** | **`C7 vs R` 固定历史 Stop-Swap** | **无需重训**。主面板：`8K` 历史 + `16K` 剩余预算（精确对接 `8K→24K`）与 `0K + 24K` 端到端交换；备选强化：`4K+8K`、`8K+8K`、`12K+8K`。按面板 A（总体混合分布 $\bar{\nu} = \frac{1}{2}(\nu_{\mathrm{C7}} + \nu_R)$）与面板 B（共同存活题诊断）采样四格 $\{R/R, R/C7, C7/R, C7/C7\}$；**跨交接点保留重复检测器缓存状态**，同步核验对角格相对原策略自然续写的复现误差，独立记录无支持经过率、真实 $\rho_{j,i}$、$m_{j,i}$ 与五项闭合残差及抽样不确定性 | 分离 Main Theorem 中的 $\Delta_{\mathrm{history}}$、$\Delta_{\mathrm{stop}}$ 与 $\Delta_{\mathrm{content}}$；判断 `C7 - R` 的 `+3.0 pp` 条件项究竟由停止规则、历史选择还是续写策略主导 | **最低（纯推理，优先级 #1）** |
| **P0-2** | **训练 Cap 剂量响应与多 Seed 复现** | 最小五点扫描 $C \in \{4, 7, 10, 13, 16\}\mathrm{K}$ × **$\ge 3$ 独立训练种子**（主扫描**至少 `15` runs**，Current RKL；等计算量对照与第二对师生复核另计）。预先固定 $\omega_b$、$\lambda$ 与 $\mathrm{Cost}_b$ 单位，指定主检验（等更新 vs 等计算量）、观察结果前确定内部候选点的规则、多 cap/多预算/多检查点选择偏差控制，并分别量化训练种子方差与评测题目抽样不确定性 | 检验内部甜点 H1 与多预算倒 U 型；区分等更新学习动态与等计算效率收益 | **中高** |
| **P0-3** | **同轨迹静态梯度与样本外 $\widehat{C}^\star$ 预测** | 选取共同母点 $u \in \{0, 32, 80, 160\}$，对同一批 16K rollout 做嵌套截断 $C \in \{2, 4, 7, 10, 13, 16\}\mathrm{K}$。明确定义独立可微任务代理梯度 $d$（例如留出验证集正确解答交叉熵或平滑策略梯度代理，而非不可微离散判题器），实测 $w_t, b_t^{\mathrm{sig}}, S_C, \delta v_t, \operatorname{SNR}_{\mathrm{task}}(C), \cos_C$ 与重复前缀协方差；用早期检查点拟合 $(\hat{\tau}_s, \hat{\beta})$ 冻结预测 $\widehat{C}^\star_{\mathrm{M1}}$，并按顺序逐级评估 $\widehat{C}^\star_{\mathrm{M1}} \to C^\star_{\mathrm{gradient\,SNR}} \to C^\star_{\mathrm{step}} \to C^\star_{\mathrm{deploy}}$ 及其各自后悔值 | 逐层检验 Theorem 1、Theorem 2 与预测 P1/P2：第一层失败直接挑战 M1 对梯度 SNR 的预测，第二/三层失败揭示单步与部署桥接局限 | **中（虽复用生成缓存，仍需逐位置梯度投影与协方差反传开销）** |
| **P0-4** | **题间权重 × 题内跨度正交 $2 \times 2$** | 同一批 16K rollout 显式定义四格 `A=(Token-mean, 16K)`、`B=(Seq-mean, 16K)`、`C=(Token-mean, Prefix 7K)`、`D=(Seq-mean, Prefix 7K)` 及题内/题间权重，比较交互效应 `(D-C)-(B-A)`（明确交互项仅检验线性可加性偏离，不等同于完全机制识别） | 检验截断收益究竟源于削弱 `token-mean` 长度偏置 $\mathbb{E}[T_C^2]/\mathbb{E}[T_C]$，还是源于切除题内低质量尾部 | **中低** |
| **P1-1** | **Future Term 交互探针与短程分叉** | 在 `7K` 与 `16K` 静态区分比较 $G_{\mathrm{local}}$、仅加未中心化 $G_{\mathrm{future}}$、与完整中心化三项梯度（含 action-independent baseline 控制方差）；仅当静态显示稳定交互时启动 `2×2`（`A=(7K, Local)`, `B=(7K, Local+Future_centered)`, `C=(16K, Local)`, `D=(16K, Local+Future_centered)`）短程分叉——明确检验包含 $-\mathcal{L}_C\nabla\log Z_C$ 项的**完整中心化序列未来项**（若静态探针显示未中心化 $G_{\mathrm{future}}$ 与完整中心化项存在显著分歧，则加测未中心化对照臂） | 检验 H6：缺失完整中心化 $G_{\mathrm{future}}$ 与分母项是否真实解释训练视界差异，防止对未施加项过度归因 | **低至中** |
| **P1-2** | **自适应与分阶段 Cap 调度对照** | 对比 `Fixed 16K`、`Fixed 7K`、`Best fixed cap`（开发集调优冻结）、`Short→Long (7K→16K)`、`Long→Short (16K→7K)`、`Matched random` 与基于边际效用 $\widehat{\mathcal{B}}_t(C) - \lambda\mathrm{Cost} - \gamma\mathrm{Uncertainty}$ 的双向自适应选择器（预设 $\lambda, \gamma$ 与适应性选择偏差控制，探针开销全部计入总算力） | 检验 H7：动态调节训练视界能否在等总算力下稳定超越充分调优的固定/两阶段基线 | **中（依赖 P0-2）** |
| **P1-3** | **恢复晚期停止监督对照** | 在 `7K` 训练中增设“恢复晚期停止监督”干预臂：对超过 `7K` 截断点的轨迹历史（如来自 `16K` 参考轨迹或仅保留 $t > 7\mathrm{K}$ 历史上的二元停止 KL 项 $D_{\mathrm{KL}}(\mathrm{Ber}(s_p)\|\mathrm{Ber}(s_q))$ 而屏蔽非停止内容词元梯度），对比基线 `7K` 与 `16K` 在固定历史探针与 `P0-1` 停止矩阵中的停止分布变化 | 检验 H3：分离“丢失晚期自然停止监督”与“丢失晚期内容词元监督”对停止边界漂移的独立因果贡献 | **低至中** |

### B.2 待冻结预注册可证伪性判据（Proposed Pre-Registered Falsifiability Criteria）

| 核心假说 | 支持性实证标准 | 证伪或迫使修正理论的观测结果 |
| :--- | :--- | :--- |
| **H1. 存在内部训练甜点** | 预注册部署效用 $\mathcal{U}(C_m) - \mathcal{U}(C_l) > 0$ 且 $\mathcal{U}(C_m) - \mathcal{U}(C_r) > 0$（配对多种子区间排零；注：内部点高于两端仅证明端点优势，不自动证明连续单峰） | 等计算或等更新下效用单调变化，或最优点始终落于端点（`4K` 或 `16K`） |
| **H2. 尾部方差与低 SNR 驱动退化** | 尾部 $\delta v_{C+1}/v_C$ 超越边际信号贡献；在其他模型参数受控且模型预测位移超过测量与离散网格分辨率下，压低 $\hat{\beta}$ 后实测梯度 SNR 最优点按 P2 显著右移并与预测位移相容 | 尾部实测梯度 SNR 高于均值，或在其他模型参数受控、模型预测位移超过测量与离散网格分辨率的前提下，统计区间排除了 M1 预测的最优视界右移（严格区分“网格下未观测到右移”与“排除预测右移”） |
| **H3. 短 Cap 丢失晚期停止监督** | 晚期停止梯度覆盖下降，且在 `P1-3` 增设“恢复晚期停止监督”的干预臂后固定历史停止行为显著回升 | `P1-3` 恢复晚期停止监督后停止分布基本不变 |
| **H4 / H5. 停止边界 vs 续写质量** | `P0-1` 中预先指定等价边界（Equivalence Margin）$\Delta_{\mathrm{eq}}$：若固定停止规则后内容差的整个规定置信区间落入 $[-\Delta_{\mathrm{eq}}, +\Delta_{\mathrm{eq}}]$ 且 $\Delta_{\mathrm{stop}}$ 主导，支持停止主导；反之若统一停止后 `C7` 内容仍显著占优，支持续写主导；若优势主要在 $\Delta_{\mathrm{history}}$，支持生存历史选择主导 | 绝不将“未显著/区间跨零”混同为“两机制等价”，必须以整个区间落入预设等价带为准 |
| **H6. Future Term 交互作用** | 明确四格 `A=(7K, Local)`、`B=(7K, Local+Future_centered)`、`C=(16K, Local)`、`D=(16K, Local+Future_centered)` 后，`P1-1` 中交互项 `(D-C)-(B-A)` 的多种子区间稳定排零 | `7K` 与 `16K` 受补回完整中心化 $G_{\mathrm{future}}$ 的影响落入等价带或跨种子方向不稳定 |
| **H7. 自适应 Cap 独立价值** | 预先规定超越调优基线的最小有意义效应量，计入全部探针算力后，在独立师生与留出测试集上的统计区间整体超过该阈值 | 计入探针成本或强化固定基线后优势消失或未达最小效应门槛 |

### B.3 核心图表规划清单（Main Text Figures & Tables）

1. **Figure 1（概览与实证锚点）**：左侧为“训练视界 $\to$ 前缀重加权与边际 SNR $\to$ 停止/续写 $\to$ 多预算表现”概念链（示意）；右侧为**已完成实证面板**：`C7 vs R` 的 13 预算同时置信带反转曲线（8K `-1.8 pp` `[-3.2, -0.3]` 至 24K `+2.3 pp` `[+0.6, +3.9]`）。
2. **Figure 2（甜点机理与外轮噪声审计）**：Panel A 为 Theorem 1/2 与模型 M1 的理论曲线示意（饱和信号 $a(z)$、幂律方差 $v(z)$ 与 $\mathcal{R}_\beta(z)$ 内部峰）；Panel B 为**已完成外轮损失审计面板**（`cap=1K`、`R512`、`cap=7K`、`16K Moving S` 的外轮 std 与 signed $\mathrm{SNR}_{\mathrm{outer}}$），并**明确预留 `P0-3` 计划面板槽位**（直接实测的任务投影梯度 SNR 与样本外后悔）。
3. **Figure 3（多预算双口径与聚合层级敏感性瀑布图）**：**已完成实证面板**，并列展示 `C7 − R`、`S7 − C7` 与 `TC − TT` 在严格自然完成与前缀重判、以及总体聚合与题级共同支持下的条件项对比（重点凸显 `S7 − C7` 对样本构成敏感：总体为正 `+0.9 / +0.7 pp` vs 题级为负 `-0.7 / -0.5 pp`）。
4. **Figure 4（固定历史 Stop-Swap 与部分识别界）**：Panel A 为**已完成诊断面板**，展示 `C7/S7` 8K+8K 固定历史四格自然停止率（`+35.0 = +3.4 + +31.6 pp`）与严格准确率分解（`+10.9 = +1.8 + +9.1 pp`），附反向交叉格无支持经过率（`48.3%`）、真实未定义质量（$\rho = 48.0\%$）及 Theorem 3(3) 自然停止率部分识别界（`[11.3%, 59.3%]`）；Panel B 为**计划中 `P0-1`（`C7 vs R` 8K+16K）占位面板**。
5. **Tables 1–3**：Table 1 为 `C7/R/S7/TC/TT` 多预算双口径与同聚合层级审计汇总（已完成）；Table 2 为训练 cap 外轮噪声审计与 `C7/S7` Stop-Swap 四格定量表（已完成）；Table 3 为 `Failure Cases`（`R1 ← JustRL`、`R1 ← Polaris`、`Hard R512`、`cap=1K`、`S7/S4`）反例与理论边界对照表（数据已完备并列于第 5.3 节，独立表格待最终排版）。

---

## 参考文献

[^gkd24]: Agarwal et al. *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD). ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)
[^minillm24]: Gu, Dong, Wei, Huang. MiniLLM: Knowledge Distillation of Large Language Models. ICLR 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)
[^ropd]: Hu, Xia et al. Teaching a Moving Student: Rethinking the Curriculum of On-Policy Distillation (R-OPD). arXiv 2026. [arXiv:2609.25048](https://arxiv.org/abs/2609.25048)
[^semi]: Zhao, Fu et al. *When Do We Need On-Policy Distillation? Distilling on Offline Student Rollouts Is Often Better* (Semi-OPD). arXiv 2026. [arXiv:2610.11291](https://arxiv.org/abs/2610.11291)
[^prefix]: Zhang et al. Fast and Effective On-policy Distillation from Reasoning Prefixes. arXiv 2026. [arXiv:2602.15260](https://arxiv.org/abs/2602.15260)
[^popd]: Zhang et al. Are Full Rollouts Necessary for On-Policy Distillation? arXiv 2026. [arXiv:2605.31490](https://arxiv.org/abs/2605.31490)
[^esr]: Zhou et al. Less is More: Early Stopping Rollout for On-Policy Distillation. arXiv 2026. [arXiv:2605.27028](https://arxiv.org/abs/2605.27028)
[^stopd]: Zhang, Tang, Wang, Li et al. Does On-Policy Distillation Need to Complete Every Rollout? (STOPD). arXiv 2026. [arXiv:2610.21337](https://arxiv.org/abs/2610.21337)
[^sh]: Yao et al. Rethinking Supervision Scaling in On-Policy Distillation: From Dense Supervision to Stochastic Horizons (SH-OPD). arXiv 2026. [arXiv:2611.20687](https://arxiv.org/abs/2611.20687)
[^adwin]: Liang, Tang et al. ADWIN: Adaptive Windows for Horizon-Aware On-Policy Distillation. arXiv 2026. [arXiv:2605.28396](https://arxiv.org/abs/2605.28396)
[^stable]: Luo et al. Demystifying OPD: Length Inflation and Stabilization Strategies for Large Language Models (StableOPD). arXiv 2026. [arXiv:2604.08527](https://arxiv.org/abs/2604.08527)
[^eos]: Yang, Yu, Li, Zhao et al. When EOS Tokens Disagree: Understanding Length Inflation in On-Policy Distillation. arXiv 2026. [arXiv:2609.20511](https://arxiv.org/abs/2609.20511)
[^posbias]: Xie, Zhu et al. On the Position Bias of On-Policy Distillation. arXiv 2026. [arXiv:2606.22600](https://arxiv.org/abs/2606.22600)
[^decouple26]: Zhao et al. Decoupling KL and Trajectories: A Unified Perspective for SFT, DAgger, Offline RL, and OPD in LLM Distillation. arXiv 2026. [arXiv:2605.16826](https://arxiv.org/abs/2605.16826)
[^gammaopd26]: GammaOPD. arXiv 2026. [arXiv:2609.16937](https://arxiv.org/abs/2609.16937)
[^whichtok26]: Which Tokens, in What Order, and How Fast? arXiv 2026. [arXiv:2611.23397](https://arxiv.org/abs/2611.23397)
[^crater]: Jiang, Fang, Yu. Right, Wrong, or Unfinished: A Competing Risks Framework for Language-Model Reasoning under Token Budgets (CRATER). arXiv 2026. [arXiv:2611.05860](https://arxiv.org/abs/2611.05860)
[^cross]: Yang. When Pass@k Crossovers Are Real—and Why. arXiv 2026. [arXiv:2609.22547](https://arxiv.org/abs/2609.22547)
[^restart]: Bulut et al. It's the Problem, Not the Path. arXiv 2026. [arXiv:2609.03436](https://arxiv.org/abs/2609.03436)
[^williams92]: Ronald J. Williams. Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning. Machine Learning, 1992.
[^sutton18]: Richard S. Sutton, Andrew G. Barto. Reinforcement Learning: An Introduction (2nd ed.). MIT Press, 2018.
[^kakade02]: Sham Kakade, John Langford. Approximately Optimal Approximate Reinforcement Learning. ICML 2002.
[^kalbfleisch02]: John D. Kalbfleisch, Ross L. Prentice. The Statistical Analysis of Failure Time Data (2nd ed.). Wiley, 2002.
[^kitagawa55]: Evelyn M. Kitagawa. Components of a Difference Between Two Rates. Journal of the American Statistical Association, 1955.
[^oaxaca73]: Ronald Oaxaca. Male-Female Wage Differentials in Urban Labor Markets. International Economic Review, 1973.
[^shapley53]: Lloyd S. Shapley. A Value for n-Person Games. Contributions to the Theory of Games, 1953.
[^manski90]: Charles F. Manski. Nonparametric Bounds on Treatment Effects. American Economic Review, 1990.
$$
