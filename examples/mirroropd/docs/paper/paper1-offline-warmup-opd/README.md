# When Does Offline Warmup Help On-Policy Distillation?

> **文稿定位**：两阶段蒸馏（Stationary Offline Warmup → Short Online OPD）论文主稿与技术附录 · **关联文档**：[writing.md](../writing.md) · [离线预热实验主报告](../../experiments/offline-fkl-warmup/README.md) · [预算审计协议](../cap-audit/README.md)

本文研究有限计算预算下的两阶段解耦蒸馏框架（Stationary Offline Warmup → Short Online OPD），并在附录 A 与附录 B 分别给出全部数学命题的逐步证明与实验/算力审计协议。

| 章节结构                          | 英文短标题                    | 核心内容                                                     |
| :-------------------------------- | :---------------------------- | :----------------------------------------------------------- |
| Abstract                          | Abstract                      | 问题瓶颈、非平稳—平稳分工洞见、理论条件与验证主线            |
| 1. 引言                           | 1. Introduction               | 问题建模、四条脉络、核心洞见、两条贡献与全文导航             |
| 2. 实证诊断：在线蒸馏的邻域平台   | 2. Empirical Diagnosis        | 形式化符号、冷启动邻域平台、调 KL/rollout 的局限与高 lr 崩塌 |
| 3. 理论分析：分布反馈与大位移对齐 | 3. Theoretical Analysis       | Prop 1–4、Lemma 1、Theorem 1、Corollary 1–2 的逻辑闭环       |
| 4. 两阶段解耦框架与主实验验证     | 4. Framework and Verification | Algorithm 1、评测口径、初步实证与等总算力确认性协议          |
| 5. 机理探针、消融与失败边界       | 5. Probes and Failure Cases   | 局部损失/轨迹来源/停机消融、大位移与表征探针、失败案例       |
| 6. 相关工作                       | 6. Related Work               | 三个加粗话题段落，界定与既有先例边界                         |
| 7. 结论与讨论                     | 7. Conclusion and Discussion  | 科学含义、理论–实践差距与开放问题                            |

---

## Abstract

### 中文摘要

在线策略蒸馏（On-Policy Distillation, OPD）在训练初期能够快速提升语言模型表现，但面对不可实现的外源大教师时，往往在距离教师仍有显著差距处陷入平台。我们首先通过受控诊断发现，单纯更换局部蒸馏损失或微调在线采样配置只能小幅平移平台，而强行拉高在线学习率则会破坏生成稳定性，这表明纯在线 OPD 在有限预算内被困在初始点附近的局部邻域。从动力学上看，标准 OPD 对学生诱导的前缀分布施加停止梯度，构成缺少全局标量势函数的非平稳半梯度系统；其内生分布反馈收紧了稳定步长窗口，使其难以独自完成大幅度参数位移。本文据此提出两阶段解耦框架（Offline Warmup → Short Online OPD）：第一阶段在固定离线轨迹上以单遍遍历执行全词表蒸馏，消除分布反馈并借助较大步长跨越平台进入教师对齐邻域；第二阶段切回当前学生采样前缀上的短程在线蒸馏，在邻域内校准自由生成与停机行为。理论上，我们分解在线更新雅可比中的分布反馈项，刻画全词表匹配相对采样交叉熵的条件方差缩减，并导出离线初始化进入在线吸引域、缩短到达上界及取得总算力优势的充分条件。初步实验与受控验证协议表明，在基座压力测试与指令微调设定下，平稳大步长预热能够有效打破冷启动在线 OPD 的平台与停机崩塌，而后续短程在线校准进一步提升自由生成质量。

### 英文摘要（150 words，目标控制在单栏 15 行以内，待 LaTeX 排版核验）

> On-policy distillation (OPD) improves language models rapidly early in training, yet often stalls in suboptimal plateaus far from an unrealizable external teacher. Controlled diagnosis reveals that changing the local distillation loss or tweaking rollout configurations shifts this plateau only marginally, whereas raising the online learning rate destabilizes generation, confining cold-start OPD to a local neighborhood of its initialization. Dynamically, stopping gradients through the student-induced prefix distribution turns OPD into a non-stationary semi-gradient system without a global potential, where endogenous distribution feedback tightens the stable step-size window. We therefore decouple large-displacement alignment from local calibration via a two-stage framework: Stage I runs stationary full-vocabulary distillation on fixed offline rollouts with a larger step size to enter a teacher-aligned neighborhood, and Stage II applies short online OPD to calibrate free-running generation. Theoretically, we decompose distribution feedback, analyze full-vocabulary variance reduction, and derive sufficient conditions for basin entry, tighter reachability, and compute break-even.

---

## 1. 引言

### 中文版

在线策略蒸馏（On-Policy Distillation, OPD）广泛用于将大型教师语言模型的推理与指令遵循能力迁移至轻量级学生模型[^gkd24] [^minillm24] [^distillm24]。序列蒸馏通常建模为在指定前缀访问分布上最小化师生条件散度 $\mathbb{E}_{h \sim d_\theta}[D(q(\cdot \mid h),\, p_\theta(\cdot \mid h))]$，其中在线方法使前缀分布 $d_\theta$ 随当前学生参数 $\theta$ 动态演化[^gkd24]。在该模型中，$q(\cdot \mid h)$ 与 $p_\theta(\cdot \mid h)$ 分别表示冻结教师与当前学生在前缀 $h$ 处的下一词条件分布，$D$ 度量局部散度，$d_\theta$ 决定参数更新覆盖的状态支撑。实际训练采用带预条件器的一阶随机迭代，沿采得前缀上的局部监督梯度更新学生参数，并对前缀采样分布本身停止梯度，从而构成一个非平稳半梯度系统[^perdomo20] [^drusvyatskiy23]。

围绕上述框架，现有研究主要沿四条脉络展开：第一类改进局部蒸馏损失，比较前向与逆向 Kullback–Leibler（KL）散度、总变差与 Hellinger 等 $f$-散度、全词表匹配以及熵或信任域整形目标在支撑覆盖和方差上的差异[^minillm24] [^decouple26] [^eopd26] [^topd26]。第二类调节前缀访问分布，在离线教师轨迹、冻结初始学生轨迹与当前学生动态轨迹之间权衡状态覆盖与分布偏移[^gkd24] [^semi26] [^states26]。第三类分析一阶优化动力学，研究批大小、学习率与多步轨迹复用对稳定性和稳态噪声的影响[^cui26] [^bansal26] [^stable26]。第四类在在线蒸馏前引入离线预热，以改善学生输出格式与教师接口的兼容性[^simpleopd26] [^zhu26]。上述分支的共同特征在于，均试图在有限计算预算内平衡监督信号质量、状态覆盖与优化稳定性。

然而，在面对不可实现的外源教师与有限训练预算时，纯冷启动在线 OPD 往往过早陷入次优平台，距离教师能力仍有显著差距[^reach26] [^whyopd26]。我们在受控诊断中发现，只要维持非平稳在线更新，单纯更换局部蒸馏损失或微调采样配置只能小幅平移平台，而拉高学习率则会迅速诱发长度膨胀与复读崩塌[^stable26] [^eos26]。从动力学上看，非平稳半梯度场缺少全局标量势函数，其更新雅可比同时耦合局部曲率与内生分布反馈[^perdomo20] [^drusvyatskiy23]，因此仅在局部吸引域与较窄步长窗口内保证收缩，难以独自完成长程参数位移。反过来，仅依靠固定离线轨迹进行全程平稳蒸馏虽可安全承载较大步长并跨越大位移，却会因训练前缀与自由生成轨迹失配而累积暴露偏差[^ross11] [^semi26]。

我们的核心洞察是，平稳离线训练与非平稳在线训练在优化上具有互补分工：前者消除分布反馈，适合以较大步长跨过平台进入教师对齐邻域；后者适合在邻域内校准自由生成行为。据此，本文提出一种两阶段解耦蒸馏框架（Offline Warmup → Short Online OPD），将平稳大位移对齐与非平稳在策略校准显式分离。

在第一阶段，我们在固定离线轨迹上以较大步长执行单遍全词表蒸馏，消除分布反馈导数项并保留教师完整的词表级监督。在第二阶段，我们从预热终点切回当前学生采样前缀上的短程在线蒸馏，使更新权重重新对准自由生成中暴露的高风险停机与复读状态。理论上，我们分解在线更新雅可比中的分布反馈项，证明全词表匹配相对采样交叉熵消除下一词标签采样条件方差，并给出离线预热进入在线吸引域、缩短到达上界及取得总算力优势的充分条件。

本文的主要贡献概括如下：

1. **邻域平台诊断与两阶段动力学理论**：揭示冷启动在线 OPD 跨不同局部损失均陷入次优平台的动力学根源，建立分布反馈分解、全词表条件方差缩减以及两阶段到达时间与总算力盈亏平衡的理论框架；
2. **两阶段解耦方法与受控实证边界**：提出“平稳离线全词表预热 → 短程在线 OPD”两阶段策略，在基座防崩塌压力测试与指令模型受控评估体系下验证其破除平台、稳定停机与算力效率优势，并系统刻画其消融机理与失败边界。

本文其余部分安排如下：第 2 节形式化问题并诊断在线 OPD 的邻域平台；第 3 节给出分布反馈、方差缩减与到达时间理论；第 4 节阐述两阶段框架、实证结果与总算力核算；第 5 节报告消融分析、机理探针与失败案例；第 6 节评述相关工作；第 7 节总结全文并讨论局限性与未来方向。

### English Version

On-policy distillation (OPD) is widely used to transfer reasoning and instruction-following capabilities from large teacher language models to lightweight students[^gkd24] [^minillm24] [^distillm24]. Sequence distillation is commonly formulated as minimizing a conditional teacher-student divergence $\mathbb{E}_{h \sim d_\theta}[D(q(\cdot \mid h),\, p_\theta(\cdot \mid h))]$ over a prefix visitation distribution, where on-policy methods let $d_\theta$ evolve with the current student parameters $\theta$[^gkd24]. In this model, $q(\cdot \mid h)$ and $p_\theta(\cdot \mid h)$ denote the next-token conditional distributions of the frozen teacher and current student at prefix $h$, $D$ measures the local divergence, and $d_\theta$ specifies the state support covered by updates. Practical training applies preconditioned first-order stochastic updates along local supervision gradients and stops gradients through the prefix distribution, which forms a non-stationary semi-gradient system[^perdomo20] [^drusvyatskiy23].

Within this framework, existing work follows four main directions: the first refines the local distillation loss across forward and reverse Kullback–Leibler (KL) divergences, other $f$-divergences such as total variation and Hellinger, full-vocabulary matching, and entropy- or trust-region-shaped objectives[^minillm24] [^decouple26] [^eopd26] [^topd26]. The second adjusts the prefix distribution across offline teacher trajectories, frozen initial-student trajectories, and dynamic student rollouts to balance state coverage against distribution shift[^gkd24] [^semi26] [^states26]. The third studies first-order optimization dynamics, examining how batch size, step size, and multi-step trajectory reuse govern stability and steady-state noise[^cui26] [^bansal26] [^stable26]. The fourth adds an offline warmup stage before online distillation to improve output format compatibility with the teacher[^simpleopd26] [^zhu26]. A shared feature of these directions is the effort to balance supervision quality, state coverage, and optimization stability under a finite compute budget.

However, under an unrealizable external teacher and a finite compute budget, cold-start online OPD often stalls in suboptimal plateaus far from teacher performance[^reach26] [^whyopd26]. In controlled diagnostics, replacing the local distillation loss or tweaking rollout configurations shifts this plateau only marginally under non-stationary updates, whereas raising the online learning rate triggers length inflation and repetition collapse[^stable26] [^eos26]. Dynamically, a non-stationary semi-gradient field lacks a global scalar potential and couples local curvature with endogenous distribution feedback[^perdomo20] [^drusvyatskiy23], which confines contraction to a narrow step-size window and prevents large parameter displacements from a distant initialization. Conversely, distilling solely on fixed offline trajectories supports larger step sizes and long-range displacement, yet accumulates exposure bias in free-running generation[^ross11] [^semi26].

Our core insight is that stationary offline training and non-stationary online training play complementary optimization roles: stationary updates eliminate distribution feedback and support large steps into a teacher-aligned neighborhood, whereas online updates calibrate free-running generation inside that neighborhood. We therefore present a two-stage decoupled framework (Offline Warmup → Short Online OPD) that explicitly separates large-displacement alignment from on-policy calibration.

In Stage I, we run single-pass, full-vocabulary distillation on fixed offline trajectories with a larger step size, which removes distribution feedback and preserves full vocabulary-level supervision. In Stage II, we switch from the warmup endpoint to short online OPD on prefixes generated by the current student, so updates realign with high-risk termination and repetition states in free-running generation. Theoretically, we decompose distribution feedback in the online Jacobian, prove that full-vocabulary matching removes next-token label-sampling variance relative to sampled cross-entropy, and derive sufficient conditions for basin entry, tighter reachability bounds, and total-compute break-even.

The main contributions of this work are as follows:

1. **Plateau diagnosis and two-stage dynamics theory:** we uncover the non-stationary semi-gradient bottleneck behind finite-budget OPD plateaus across local distillation losses, and establish a theoretical framework covering distribution feedback, full-vocabulary variance reduction, reachability bounds, and total-compute break-even;
2. **Decoupled two-stage framework and empirical boundaries:** we propose stationary full-vocabulary offline warmup followed by short online OPD, verify its ability to break cold-start collapse and improve free-running generation under controlled and equal-compute evaluations, and characterize its mechanism probes and failure boundaries.

The remainder of this paper is organized as follows: Section 2 formalizes the problem and diagnoses the local plateau of online OPD; Section 3 develops the theory of distribution feedback, variance reduction, and reachability; Section 4 presents the two-stage framework, empirical results, and compute accounting; Section 5 reports ablations, mechanism probes, and failure cases; Section 6 reviews related work; and Section 7 concludes with limitations and future directions.

> **Figure 1（引言概念与诊断总览图，双栏置顶设计规范）**：正式排版采用矢量图，包含四部分布局：
>
> - **左侧概念示意面板**：二维参数空间示意图，展示冷启动学生 $\theta_0$ 直接执行在线 OPD 时受限于窄步长窗口而滞留于局部邻域平台（更换局部损失仅微调平台位置）；而两阶段路线先经平稳离线大步长预热跨入教师对齐邻域，再经短程在线 OPD 精调至目标解 $\theta^\dagger$（图注明确标注“概念示意图，不代表真实二维损失地形”）。
> - **Panel A（实证诊断）**：冷启动在线 OPD 在不同局部损失（FKL/RKL、TV/Hellinger、EOPD/TOP-D）、轨迹来源与学习率下的留出教师 KL 与自由生成平台对比（展示高在线 lr 崩塌与低 lr 平台）。
> - **Panel B（两阶段验证）**：累计总算力（FLOPs / GPU-h）与严格自然停机准确率（`s24K`）对比曲线。
> - **Panel C（分叉切换）**：从同一预热终点出发，继续离线训练与切换回 Current 在线蒸馏的分叉对比曲线。

---

## 2. 实证诊断：在线蒸馏的邻域平台

### 2.1 问题设定与形式化符号

考虑输入分布 $x \sim \mathcal{D}$ 与最大生成长度 $H$。令 $h = (x, y_{<t})$ 表示第 $t$ 步的生成前缀，冻结教师模型与参数化学生模型在前缀 $h$ 处的下一词条件概率分布分别为 $q(\cdot \mid h)$ 与 $p_\theta(\cdot \mid h)$，对应的学生输出 logits 为 $z_\theta(h) \in \mathbb{R}^{|\mathcal{V}|}$。记任意固定前缀分布为 $\nu$（主要取离线教师轨迹分布 $d_q$ 或冻结初始学生轨迹分布 $d_{\theta_0}$），记当前参数 $\theta$ 诱导的时间平均在策略（on-policy）前缀访问分布为 $d_\theta(h) := \frac{1}{H}\sum_{t=1}^H d_{\theta, t}(h)$（其中 $d_{\theta,t}$ 为第 $t$ 步前缀边际分布，部分文献记作 $\mu_\theta$）。

在任意给定前缀 $h$ 上，定义全词表前向 KL（Full-FKL）与全词表逆向 KL（Full-RKL）局部损失：

$$\ell_F(\theta; h) := D_{\mathrm{KL}}\!\left(q(\cdot \mid h) \,\Vert\, p_\theta(\cdot \mid h)\right), \qquad \ell_R(\theta; h) := D_{\mathrm{KL}}\!\left(p_\theta(\cdot \mid h) \,\Vert\, q(\cdot \mid h)\right)$$

一般地，令 $\ell_{\mathrm{off}}, \ell_{\mathrm{on}} \in \{\ell_F, \ell_R\}$ 分别表示离线与在线阶段选用的全词表局部散度（两者均可作为具体实例化；下文在需要区分具体散度性质时仍显式标注下标 $F$ 与 $R$）。在固定前缀分布 $\nu$ 上，离线蒸馏优化静态标量目标函数：

$$F_\nu(\theta) := \mathbb{E}_{h \sim \nu}\!\left[\ell_{\mathrm{off}}(\theta; h)\right]$$

而在当前学生前缀分布 $d_\theta$ 上，在线策略蒸馏（OPD）沿半梯度向量场更新：

$$G(\theta) := \mathbb{E}_{h \sim d_\theta}\!\left[\nabla_\theta \ell_{\mathrm{on}}(\theta; h)\right]$$

需要严格区分半梯度更新场与静态目标梯度。由于标准 OPD 实现对前向采样的前缀分布 $d_\theta$ 施加停止梯度（stop-gradient），通常情形下：

$$G(\theta) \neq \nabla_\theta \mathbb{E}_{h \sim d_\theta}\!\left[\ell_{\mathrm{on}}(\theta; h)\right]$$

### 2.2 诊断现象：为何冷启动在线 OPD 被困在局部邻域

在提出解决方案之前，我们先通过受控诊断刻画冷启动在线 OPD 面对不可实现外源教师时的三个核心现象，从而明确问题的真正根源：

1. **保守步长下的邻域平台**：在标准保守在线步长（如 `lr = 1e-6`）下，冷启动在线 OPD 在训练初期迅速压低学生当前轨迹上的局部散度，但随后在固定留出教师散度与熵比上迅速进入平台，难以继续向外部教师分布大步靠拢。
2. **仅更换局部蒸馏损失或微调采样配置收益有限**：在保持非平稳在线更新的前提下，替换局部蒸馏损失（包括前向/逆向 KL、TV/Hellinger 等 $f$-散度，以及 EOPD[^eopd26]、TOP-D[^topd26] 等熵/信任域整形目标）或微调采样策略，虽会小幅改变梯度方差与平台高度，但**无法消除平台本身**——在线更新依然受制于当前学生轨迹附近的局部邻域，难以把初始点推离原有参数盆地。
3. **拉高在线学习率触发失稳与崩塌，而平稳离线分布允许大步长持续推进**：当试图通过增大在线步长（如提升至 `1e-5`）来强行突破平台时，动态前缀采样带来的分布反馈会迅速放大长度膨胀、停机失灵与复读崩塌；相反，在固定离线前缀分布 $\nu$ 上使用同样的大步长（`1e-5`）时，训练保持优化稳定，能够持续压低留出教师散度并打破熵比平台，实现显著更大的参数与函数空间位移。

这一组诊断直接引出本文的核心科学问题：**为何平稳离线分布能够安全承载大位移对齐，而非平稳在线更新只能停留在局部邻域？两者应如何组合以兼顾大位移对齐与自由生成校准？** 第 3 节从动力学与优化几何给出理论回答，第 4 节据此构造两阶段解耦框架。

---

## 3. 理论分析：分布反馈与大位移对齐

本节从优化动力学与统计学角度回答第 2.2 节揭示的核心矛盾：**为何固定轨迹可改善局部稳定性条件（第 3.1 节）**、**为何采用全词表分布匹配以及 FKL/RKL 的关系（第 3.2 节）**、**为何平稳离线大位移初始化可缩短在线到达上界与算力开销（第 3.3 节）**以及**何时需要切回 Current 在线采样（第 3.4 节）**。全部定理的逐步证明与正则条件见附录 A。

### 3.1 分布反馈分解与稳定条件

在线更新与离线更新的首要动力学差异来自前缀访问分布是否随参数漂移。对一般局部损失梯度 $g(\theta, h) = \nabla_\theta \ell(\theta; h)$（$\ell \in \{\ell_F, \ell_R\}$ 均适用）与期望更新场 $G(\theta) = \mathbb{E}_{h \sim d_\theta}[g(\theta, h)]$，其局部雅可比存在如下精确分解。

> **Proposition 1（Distribution Feedback Decomposition）**：在有限生成长度与有限词表条件下，设局部损失 $\ell(\theta; h)$ 关于 $\theta$ 二阶连续可微，输入分布 $\mathcal{D}$ 具有有限支撑（或对一般输入分布存在允许交换积分与求导的可积支配函数），且前缀访问分布 $d_\theta$ 在研究区域内具有共同支撑并关于 $\theta$ 连续可微，则期望更新场 $G(\theta)$ 的雅可比矩阵满足：
> $$J_G(\theta) = H(\theta) + \Gamma(\theta),$$
> 其中 $H(\theta) = \mathbb{E}_{d_\theta}[\nabla_\theta^2 \ell(\theta; h)]$ 为条件损失的平均 Hessian，$\Gamma(\theta) = \mathbb{E}_{d_\theta}[g(\theta, h)\,\nabla_\theta \log d_\theta(h)^\top]$ 为前缀分布反馈矩阵。在固定离线分布 $\nu$ 上，$\partial_\theta \nu = 0$，因此 $\Gamma_\nu(\theta) = 0$ 恒成立。

Proposition 1 揭示：无论局部散度取前向 KL 还是逆向 KL，在线 OPD 的局部每步变化均由“固定前缀上监督梯度变化”（$H$）与“参数变化导致未来采集到的前缀发生转移”（$\Gamma$）两项耦合决定。由于 $\Gamma(\theta)$ 通常是**非对称矩阵**，在线向量场可能产生固定标量损失梯度场 $\nabla F_\nu(\theta)$（其 Hessian $H_\nu(\theta)$ 对称）所不具备的局部旋转与失稳动力学。需要补充的是，在实际 `reuse = S` 的在线训练中，每个 outer 周期 $j$ 内采集的前缀固定为 $d_{\theta_j}$，即内循环满足 $G_j(\theta) = \mathbb{E}_{h \sim d_{\theta_j}}[g(\theta, h)]$；跨 outer 刷新时的理想化期望场差由双参数反馈矩阵 $\Gamma(\vartheta, \theta_j)$ 控制（详见附录 A.1），而实际同批复用下内循环参数已依赖当批样本，故真实训练仅近似遵循该分段耦合模型。

> **Corollary 1（Conditional Stability Certificate）**：若在包含在线不动点 $\theta^\dagger$ 的局部凸研究邻域内满足 $H(\theta) \succeq \mu I$、$\Vert H(\theta) \Vert_2 \le L$ 且分布反馈满足 $\Vert \Gamma(\theta) \Vert_2 \le \gamma < \mu$，则 $\operatorname{sym}(J_G) \succeq (\mu - \gamma)I$ 且 $\Vert J_G \Vert_2 \le L + \gamma$，确定性在线更新收缩的一个充分步长区间为 $0 < \eta < \frac{2(\mu - \gamma)}{(L + \gamma)^2}$；而在固定分布 $\nu$ 下，若在包含离线局部极小点 $\theta_{\mathrm{off}}^\star$ 的凸邻域内（且迭代保持在该区域内）满足 $0 < \mu_{\mathrm{off}} \le L_{\mathrm{off}} < \infty$ 使得 $\mu_{\mathrm{off}} I \preceq H_{\mathrm{off}} \preceq L_{\mathrm{off}} I$，梯度下降的充分收缩步长区间为 $0 < \eta_{\mathrm{off}} < \frac{2}{L_{\mathrm{off}}}$。

**严谨界定**：上述推论仅表明当分布反馈 $\Gamma$ 足够不利时，消除 $\Gamma$ 可改善充分稳定性证书；**决不能从 $\Gamma = 0$ 无条件推出离线阶段可以安全使用 $10\times$ 学习率**。原因有四：其一，$\Gamma$ 在局部方向上既可能恶化也可能有助于收缩；其二，不同散度与前缀分布下的局部 Hessian 本身不同；其三，两种证书采用了不同的矩阵结构信息（在线通用非对称证书即便在 $\Gamma = 0$ 时也只给出 $2\mu/L^2$，而利用 Hessian 对称性的证书给出 $2/L_{\mathrm{off}}$），因此其数值差距不能直接解释为分布反馈造成的稳定步长损失；其四，AdamW 的实际数值与行为稳定性同时依赖二阶预条件器尺度、动量状态及 `reuse` 滞后。因此，离线大步长相对于在线保守步长的实际稳定收益仍必须作为独立经验命题接受实验检验。

### 3.2 全词表条件方差缩减与散度选择

确定了固定前缀分布后，Stage I 需回答两个局部目标选择问题：为何使用**全词表分布匹配**而非单采样交叉熵（SFT-CE）？以及全词表前向 KL（Full-FKL）与全词表逆向 KL（Full-RKL）之间究竟是什么关系？

> **Proposition 2（Conditional Gradient Variance Reduction）**：令学生在前缀 $h$ 处的 logits 雅可比为 $J_h = \frac{\partial z_\theta(h)}{\partial \theta}$，教师与学生下一词概率向量分别为 $q_h$ 与 $p_h$。在监督标签服从目标教师分布（$Y \mid h \sim q_h$）的条件下，采样 SFT-CE 梯度 $g_{\mathrm{CE}}(h, Y) = J_h^\top(p_h - e_Y)$ 与全词表前向 KL 梯度 $g_F(h) = J_h^\top(p_h - q_h)$ 满足条件无偏性 $\mathbb{E}[g_{\mathrm{CE}} \mid h] = g_F(h)$；全词表前向 KL 消除了下一词标签采样引起的条件方差，并保证梯度协方差在 **Loewner 半正定序（Rao–Blackwell 分解）**下不增：
> $$\operatorname{Cov}(g_{\mathrm{CE}}) = \operatorname{Cov}(g_F) + \mathbb{E}_h\!\left[J_h^\top \big(\operatorname{Diag}(q_h) - q_h q_h^\top\big) J_h\right] \succeq \operatorname{Cov}(g_F).$$
> 从而对任意参数方向 $v$，恒有 $\operatorname{Var}(v^\top g_F) \le \operatorname{Var}(v^\top g_{\mathrm{CE}})$；当且仅当 $\mathbb{E}_h[\operatorname{Var}_{Y \sim q_h}((J_h v)_Y)] > 0$（方向非退化）时，该方向上成立严格不等号。

**严格成立条件（防止过度推广）**：Proposition 2 的矩阵 Rao–Blackwell 结论严格限定在 Full-FKL 对比同分布采样 SFT-CE，且依赖三项前提：

1. 下一词采样分布必须与计算 KL 的教师目标分布完全一致（例如标准无截断教师采样 `T = 1.0, top_p = 1.0`；若经温度缩放或重加权，CE 的条件期望将对应另一个修正分布）。
2. 若在初始学生轨迹 $h \sim d_{\theta_0}$ 上对比 SFT-CE，CE 的下一词标签必须从教师分布 $q_h$ 重新采样；若直接沿用学生自身轨迹的下一词作为 CE 标签，则退化为自克隆（behavior cloning），不构成该 Rao–Blackwell 对照。
3. 上述方差序对单随机前缀 $h$ 成立。若考察整条自回归生成序列，一方面当序列长度 $T$ 为依赖生成动作的随机停止时间时，$1/T$ 归一化梯度甚至不能保证一阶期望相等；另一方面即便在固定最大长度 $H$ 的吸收态扩展下，跨时步交叉协方差一般没有确定符号。因此整批序列平均的 Rao–Blackwell 排序例如在**固定前缀库上独立重采样教师标签**或满足额外跨步协方差条件时成立（详见附录 A.2）。

**短引理（Lemma 1：Full-FKL 与 Full-RKL 的等价地位与支撑差异）**：Full-RKL 同样完成了词表解析求和（不含下一词硬标签采样方差），因此 **Full-FKL 与 Full-RKL 在消除分布反馈与消除标签采样方差方面处于同等地位**，两者之间不构成 Rao–Blackwell 排序。两者在 logits 空间中的主要差异在于低概率支撑区：

$$\nabla_z \ell_F = p - q, \qquad [\nabla_z \ell_R]_i = p_i\!\left(\log\frac{p_i}{q_i} - D_{\mathrm{KL}}(p \Vert q)\right)$$

当存在教师高概率词元满足 $q_i > 0$ 而学生当前几乎不分配概率（$p_i \to 0^+$）时，在固定有限词表及 $q_{\min} > 0$ 条件下有 $[\nabla_z \ell_F]_i \to -q_i$，而 $[\nabla_z \ell_R]_i \to 0$。这说明：当学生初始分布已与教师有较好支撑重叠（如指令微调模型）时，Full-FKL 与 Full-RKL 在预热与在线阶段均可作为有效实例化；仅当学生初始几乎未覆盖教师关键支撑（如基座模型的对话终止符）时，Full-FKL 能在 logits 空间提供更直接的支撑拉回信号。参数空间的实际净位移与性能排序仍需通过消融实验直接比较。

### 3.3 两阶段到达时间与迁移偏差

由于跨尺寸师生通常不共享参数维数，不能直接定义 $\Vert \theta - \theta_{\mathrm{teacher}} \Vert$。本文引入两个互补层次的“教师邻域”：

- **层次 A（可观测函数邻域）**：在预设权重冻结留出参考前缀分布 $\nu_{\mathrm{ref}} = w_T \nu_T + w_0 \nu_{S_0} + w_C \nu_C$ 上定义教师函数散度 $D_{\mathrm{ref}}(\theta) := \mathbb{E}_{h \sim \nu_{\mathrm{ref}}}[D_{\mathrm{KL}}(q_h \Vert p_{\theta,h})]$，以及邻域 $\mathcal{N}_{\epsilon_D} = \{\theta : D_{\mathrm{ref}}(\theta) \le \epsilon_D\}$（或考虑教师不可实现性的超额邻域 $\mathcal{N}_{\epsilon_D}^{\mathrm{excess}} = \{\theta : D_{\mathrm{ref}}(\theta) - D_{\mathrm{ref}}^\star \le \epsilon_D\}$）。
- **层次 B（在线局部吸引域）**：设 $\theta^\dagger$ 为具有良好教师对齐性质的在线不动点（$G(\theta^\dagger) = 0$），定义局部球形邻域 $\mathcal{B}_r(\theta^\dagger) = \{\theta : \Vert \theta - \theta^\dagger \Vert \le r\}$。低留出散度并不自动保证 $\theta \in \mathcal{B}_r(\theta^\dagger)$，而参数球收敛到可观测函数邻域的映射由如下主定理的第四条结论通过局部 Lipschitz 条件建立桥梁。

> **Theorem 1（Offline Initialization and Online Reachability，全文理论中心）**：以下定理研究确定性总体半梯度动力系统（或满足所列路径误差界的训练过程），其结论不直接构成对有限批 AdamW 与多步轨迹复用训练的收敛保证。设 $\theta_F^\star$ 为离线目标 $F_\nu$ 的局部最优点（下标 $F$ 仅作 Stage I 离线解记号，不限于前向 KL），记 $R_F = \Vert \theta_0 - \theta_F^\star \Vert$、$R_C = \Vert \theta_0 - \theta^\dagger \Vert$、离线–在线解偏差 $\delta = \Vert \theta_F^\star - \theta^\dagger \Vert$，令 $K, t \in \mathbb{N}_0$、目标半径 $\epsilon > 0$，并作三项假设：
>
> - **(A1 离线线性推进)** 经 $K$ 步离线预热后，$\Vert \theta_K - \theta_F^\star \Vert \le \rho_F^K R_F + b_F$（其中 $0 < \rho_F < 1$，$b_F \ge 0$ 为有限样本与随机优化残余误差）；
> - **(A2 有限解偏差)** $\delta + b_F < r$；
> - **(A3 在线局部收缩)** 在 $\mathcal{B}_r(\theta^\dagger)$ 内，在线映射 $T_R(\theta) = \theta - \eta_R G_R(\theta)$ 满足 $\Vert T_R(\theta) - \theta^\dagger \Vert \le \rho_R \Vert \theta - \theta^\dagger \Vert$（$0 < \rho_R < 1$）。
>
> 则以下四条结论成立：
>
> 1. **进入局部吸引域**：定义 $K_{\min} = 0$（若 $R_F \le r - \delta - b_F$），否则 $K_{\min} = \left\lceil \frac{\log[R_F / (r - \delta - b_F)]}{-\log \rho_F} \right\rceil$；只要 $K \ge K_{\min}$，必有 $\theta_K \in \mathcal{B}_r(\theta^\dagger)$。
> 2. **有效初始距离缩短**：记 $R_W(K) := \rho_F^K R_F + b_F + \delta$，当 $R_W(K) < R_C$ 时，预热起点到 $\theta^\dagger$ 的距离严格小于冷启动起点。
> 3. **在线充分更新步数缩减**：在 $\theta_K \in \mathcal{B}_r(\theta^\dagger)$ 成立的前提下，进入半径 $\epsilon > 0$ 目标邻域的在线充分步数上界为 $N_W(\epsilon) = 0$（若 $R_W(K) \le \epsilon$），否则 $N_W(\epsilon) = \left\lceil \frac{\log(R_W(K)/\epsilon)}{-\log \rho_R} \right\rceil$。若冷启动满足 $\theta_0 \in \mathcal{B}_r(\theta^\dagger)$（或存在覆盖其轨迹的同收缩率条件）且 $R_C, R_W(K) > \epsilon$，则 $R_W(K) < R_C$ 保证 $N_W(\epsilon) \le N_C(\epsilon)$（受向上取整影响两者可能相等），且严格步数差界为：
>    $$\left| N_C(\epsilon) - N_W(\epsilon) - \frac{\log(R_C / R_W(K))}{-\log \rho_R} \right| < 1.$$
> 4. **向可观测函数邻域的局部桥梁**：在 $\theta_K \in \mathcal{B}_r(\theta^\dagger)$ 的前提下，若在 $\mathcal{B}_r(\theta^\dagger)$ 内进一步成立 $D_{\mathrm{ref}}(\theta^\dagger) \le d_\dagger$ 与局部梯度界 $\Vert \nabla D_{\mathrm{ref}}(\theta) \Vert \le L_D$，则 $\theta_{K+t}$ 满足 $D_{\mathrm{ref}}(\theta_{K+t}) \le d_\dagger + L_D \rho_R^t R_W(K)$；从而对任意 $\epsilon_D > d_\dagger$，进入可观测函数邻域 $\mathcal{N}_{\epsilon_D}$ 的充分在线步数上界为
>    $$N_W^{\mathrm{ref}}(\epsilon_D) = \begin{cases} 0, & L_D R_W(K) \le \epsilon_D - d_\dagger, \\ \left\lceil \dfrac{\log\!\left(\frac{L_D R_W(K)}{\epsilon_D - d_\dagger}\right)}{-\log \rho_R} \right\rceil, & \text{其他情况}. \end{cases}$$

Theorem 1 说明，当在线局部收缩较慢（$\rho_R \to 1^-$）时，平稳大步长预热带来的初始化距离缩短能够被放大为在线充分步数上界的显著缩减；但需严格区分**在线充分步数上界**（$N_W$）、**真实首次到达时间**（$\tau_W$）与**实际评测准确率命中时间**（$C_{\mathrm{hit}}(a)$）：即便有了 $D_{\mathrm{ref}}$ 的局部上界，固定留出前缀上的 KL 仍不等同于自由生成任务准确率。为将充分上界与冷启动的真实首次到达时间及总算力对接，给出如下推论与迁移偏差分解：

> **Corollary 2（Finite-Speed Lower Bound and Total Compute Break-Even）**：设冷启动在线轨迹在到达目标 $\epsilon$-球之前单步位移受限（$\Vert \theta_{t+1} - \theta_t \Vert \le v_C$，其中 $v_C > 0$），并令 $L_C := \left\lceil \frac{(R_C - \epsilon)_+}{v_C} \right\rceil$。则冷启动的真实首次到达时间满足 $\tau_C(\epsilon) \ge L_C$（若轨迹永远未命中，则 $\tau_C(\epsilon) = \infty$，下界平凡成立）。从而若预热组满足 $N_W(\epsilon) < L_C$，则预热组的真实在线首次到达时间严格短于冷启动组（$\tau_W(\epsilon) < \tau_C(\epsilon)$）。进一步，若两组在线单位更新成本均为 $c_R > 0$，且计入离线数据生成成本 $C_{\mathrm{data}}$ 与离线单步成本 $c_F$，则
> $$C_{\mathrm{data}} + K c_F + N_W(\epsilon) c_R < c_R L_C$$
> 是两阶段方案取得严格总算力优势的**充分条件**（而非充要条件）。更一般地，当两阶段轨迹因回答长度不同而具有异质单步成本上界 $\bar c_{W,t}$ 与下界 $\underline c_{C,t}$ 时，该充分条件推广为 $C_{\mathrm{data}} + C_F(K) + \sum_{t=1}^{N_W(\epsilon)} \bar c_{W,t} < \sum_{t=1}^{L_C} \underline c_{C,t}$。
>
> **Proposition 3（Offline-to-Online Transfer Gap Decomposition）**：若 $G_R$ 在包含 $\theta_F^\star$ 与 $\theta^\dagger$ 的凸邻域内满足 $m$-强单调性（$\langle G_R(\theta) - G_R(\theta'), \theta - \theta' \rangle \ge m \Vert \theta - \theta' \Vert^2$，$m > 0$）且 $\sup_h \Vert g_R(\theta_F^\star, h) \Vert \le M$，则解偏差 $\delta$ 可上界分解为前缀分布失配与散度目标失配之和：
> $$\delta \le \frac{2M\,\operatorname{TV}(d_{\theta_F^\star}, \nu) + \mathbb{E}_\nu \Vert g_R(\theta_F^\star, h) - g_F(\theta_F^\star, h) \Vert}{m}.$$
> 类似地，对任意有限步预热终点 $\theta_K$（无需假设已收敛至 $\theta_F^\star$），只要在该凸邻域内满足相同强单调与有界条件（$\sup_h \Vert g_R(\theta_K, h) \Vert \le M$），则有：
> $$\Vert \theta_K - \theta^\dagger \Vert \le \frac{\Vert \nabla F_\nu(\theta_K) \Vert + 2M\,\operatorname{TV}(d_{\theta_K}, \nu) + \mathbb{E}_\nu \Vert g_R(\theta_K, h) - g_F(\theta_K, h) \Vert}{m}.$$

Proposition 3 同时解释了两个关键现象：其一，当 Stage I 与 Stage II 选用相同局部散度（$\ell_{\mathrm{off}} = \ell_{\mathrm{on}}$）时，第二项散度目标失配直接归零，解偏差完全由前缀分布失配 $\operatorname{TV}(d_{\theta_K}, \nu)$ 主导；其二，它赋予了轨迹来源对比（Teacher $T$ vs 初始学生 $S_0$）清晰的理论检验价值——两者在 $\operatorname{TV}(d_{\theta_K}, \nu)$ 与教师方向覆盖上存在权衡，必须通过受控实验直接判决。同时需要指出，基于本文设定，离线预热不会改变第二阶段确定性在线动力系统自身的吸引域结构，而是通过大步长改变在线起始位置（在存在多吸引域时可能跨越吸引域边界）以及缩短到目标吸引区域的距离，改善有限预算下的可达性。

### 3.4 切回在线轨迹的生成误差界

如果平稳离线全词表蒸馏本身已经能不断压低固定前缀损失，何时以及为何仍需要第二阶段切回 Current 在线策略？

> **Proposition 4（On-Policy Generation Error Bound）**：在相同 prompt 分布 $\mathcal{D}$、相同停止规则、固定最大长度 $H$ 与适当绝对连续性条件下，将生成序列视作在 EOS 后进入吸收状态的马氏轨迹，记无截断（`top_p = 1.0`）采样下学生与教师的完整轨迹分布分别为 $P_{\theta, H}$ 与 $Q_H$，定义归一化 Current 逆向 KL 为 $R_{\mathrm{cur}}(\theta) := \frac{1}{H}\sum_{t=1}^H \mathbb{E}_{h_t \sim d_{\theta, t}}[\ell_R(\theta; h_t)]$。对任意有界生成指标 $f(\tau) \in [0, 1]$（如严格自然停机准确率、复读触发率），由 KL 链式法则与 Pinsker 不等式可得：
> $$\left| \mathbb{E}_{P_\theta}[f] - \mathbb{E}_{Q}[f] \right| \le \sqrt{\frac{H}{2}\, R_{\mathrm{cur}}(\theta)}.$$

**对称结论、定量松紧与 Stage II 的可检验假说**：在完全相同的链式法则与 Pinsker 推导下，基于完整 Teacher 轨迹的前向 KL 损失 $F_T(\theta) := \frac{1}{H}\sum_{t=1}^H \mathbb{E}_{h_t \sim d_{q, t}}[\ell_F(\theta; h_t)]$ 同样满足对称上界 $|\mathbb{E}_{P_\theta}[f] - \mathbb{E}_Q[f]| \le \sqrt{\frac{H}{2} F_T(\theta)}$（证明见附录 A.4）。因此，**KL 链式法则本身不能单独证明必须切回在线阶段**。同时必须指出，该界在真实长序列上非常宽松（在 $H = 24,576$ 下仅适合作为定性一致性说明），且实际评测采用 `top_p = 0.95` 会改变采样支撑。从覆盖失配角度看，**当有限离线样本未能充分覆盖学生高频访问的错误前缀（如 $\nu(A) \ll d_{\theta_K}(A)$）时，刷新当前学生轨迹可能改善这些状态的监督覆盖；该机制是一项可检验假设，其实际净收益必须通过同起点分叉对照实验直接评估**。

---

## 4. 两阶段解耦框架与主实验验证

### 4.1 两阶段解耦协议与评测口径

基于第 2–3 节的诊断与理论分析，我们构造两阶段解耦框架（**Stationary Offline Warmup → Short Online OPD**），将平稳大位移对齐与非平稳自由生成校准显式分离。其理想化分段更新规则可写为（$K$ 为第一阶段更新步数，$\eta_{\mathrm{off}}, \eta_{\mathrm{on}}$ 为两阶段步长）：

$$\theta_{k+1} = \begin{cases} \theta_k - \eta_{\mathrm{off}} \widehat{\nabla F_\nu}(\theta_k), & k < K, \\ \theta_k - \eta_{\mathrm{on}} \widehat{G}(\theta_k), & k \ge K. \end{cases}$$

| 设计维度                | Stage I：平稳离线全词表预热                                                       | Stage II：短程在线策略蒸馏                                                       |
| :---------------------- | :-------------------------------------------------------------------------------- | :------------------------------------------------------------------------------- |
| **核心功能**            | 切断分布反馈，借助较大步长跨越大位移进入教师邻域                                  | 在教师邻域内校准自由生成分布与停机行为                                           |
| **前缀来源**            | 固定离线轨迹池（Teacher $T$ 或初始学生 $S_0$）                                    | 当前学生动态采样（Current student）                                              |
| **监督目标**            | 全词表散度 $\ell_{\mathrm{off}} \in \{\ell_F, \ell_R\}$（默认 FKL，消融对照 RKL） | 全词表散度 $\ell_{\mathrm{on}} \in \{\ell_R, \ell_F\}$（默认 RKL，消融对照 FKL） |
| **样本复用（`reuse`）** | `reuse = 1`（单遍遍历，避免批内显式重复复用）                                     | `reuse = 16`（沿用标准在线外/内循环协议）                                        |
| **学习率与批大小**      | 较大步长（如 `1e-5`）与对照 `1e-6`，`B = 64`                                      | 保守稳态步长（`1e-6`），`B = 256`                                                |
| **优化器切换**          | 恒定 AdamW（`wd = 0.01`）                                                         | 切换时重置优化器状态（另设保留状态消融）                                         |
| **核心监测指标**        | 固定留出集 KL、参数与表征位移                                                     | 严格自然停机准确率、复读率、Current KL                                           |

特别指出，`reuse = 1` 与“固定前缀分布 $\nu$”是两个相互独立的设计选择：固定访问分布消除采样分布随参数漂移产生的反馈导数项（$\Gamma_\nu = 0$），而单遍遍历避免在同一有限批上显式重复迭代造成的批内滞后。

```text
Algorithm 1: Two-Stage Decoupled Distillation (Stationary Warmup -> Short Online OPD)
Input:  Student initialization theta_0, frozen teacher q, prompt set D,
        offline budget K, online outer iterations J, reuse S,
        learning rates (eta_off, eta_on), prefix source nu in {d_q, d_{theta_0}},
        full-vocab divergences (l_off, l_on) in {Full-FKL, Full-RKL}^2.
Output: Refined student parameters theta_{K + J*S}.

# Stage I: Stationary Offline Full-Vocab Warmup (single-pass)
1. Sample offline rollouts from fixed source nu (T=1.0, top_p=1.0).
2. Shuffle trajectories once and partition into mini-batches of size B_off (reuse = 1).
3. For k = 0, ..., K - 1:
4.     Compute full-vocabulary divergence l_off on batch prefixes h ~ nu.
5.     Update theta_{k+1} <- AdamWStep(theta_k, grad l_off, eta_off).
6. End For
7. Save warmup checkpoint theta_K and re-initialize optimizer state (ablation: retain state).

# Stage II: Short Online OPD Refinement (on-policy calibration)
8. Set theta <- theta_K.
9. For outer j = 0, ..., J - 1:
10.    Roll out current student d_theta on prompt batch of size B_on (stop-gradient on prefix).
11.    For inner s = 0, ..., S - 1:
12.        Compute full-vocabulary divergence gradient g_on on sampled prefixes.
13.        Update theta <- AdamWStep(theta, g_on, eta_on).
14.    End For
15. End For
16. Return theta.
```

**两类并行评测口径**：为避免传统宽松打分（只要文本中出现正确最终答案即判对）掩盖自由生成中的停机崩塌与死循环，本文同时报告：

1. **条件分布对齐读出**：在冻结留出前缀库 $\nu_{\mathrm{ref}}$（混合 Teacher、$S_0$ 与参考学生前缀）上测量静态教师散度 $D_{\mathrm{ref}}(\theta)$，并在当前学生回答上测量动态 Current KL（严格区分理论吸收态归一化、训练词元平均、逐序列平均与 `top_p = 0.95` 截断解码四种口径）。
2. **自由生成任务读出**：统一自然停机与复读检测规则，区分宽松提取率 `Raw`、严格自然停机准确率 `s8K / s24K`（必须正确作答且自然停机，触顶 `Cap%` 或复读 `Rep%` 计 `0.0%`）、四次独立 24K 覆盖率 `4×24K`（`pass@4`）以及共享 `24K` 预算覆盖率 `Shared 24K`（按 [预算审计协议](../cap-audit/README.md) 标注为 oracle coverage）。

### 4.2 初步实证与主确认性实验协议

当前实验正按“先诊断与压力测试、再确认性主判决”的节奏推进；完整多预算读数与详细算力分项见附录 B.2（Table 1），本节聚焦核心趋势与待补确认性矩阵：

1. **基座防崩塌压力测试（已完成，同在线步数对照）**：在 `Qwen3-1.7B-Base ← Qwen3-4B-Instruct-2507` 上，冷启动在线 RKL 虽能推高宽松提取分，但陷入严重停机崩塌（非自然停机率高于 `99%`，严格 24K 准确率长期锁死在 `1%` 以下）；引入平稳大步长离线预热后，同在线更新步数下的严格 24K 准确率跃升超过 `30 pp`（非自然停机率骤降近 `70 pp`），且后续短程在线阶段在预热终点基础上进一步带来约 `8–9 pp` 的严格准确率增益（同时伴随轻微自然停机回落，构成重要行为权衡）。由于 `Base` 存在格式与停机接口冷启动因素，本文将其严格定位为压力测试。
2. **指令微调起点探索与确认性主判决（`Inst`，核心主实验队列）**：在已具备成熟对话与停机接口的 `Qwen3-1.7B`（`Inst`）上，前期探索已观测到离线大步长（`1e-5`）可显著压低留出/训练教师 KL 并打破熵比平台，而其单独自由生成严格分反而低于低步长短预热检查点（且复读率升高）。这构成核心可检验假说——**验证集锁定的平稳大位移终点在进入短程在线校准后，是否能反超低步长短预热与强冷启动在线基线**（**Figure 2：Inst 三起点排名反转实验**）：
    - **Cold**（`u0` 直接在线）；
    - **Short Warm**（验证集锁定的低步长短预热起点）；
    - **Large Warm**（验证集锁定的高步长大位移预热终点）。

    确认性主实验将在独立验证集上锁定预热步数 $K$ 与学习率，再在未查看的独立测试面板上盲测对比上述三起点（并拓展至第二组独立非 Qwen 后训练师生对），以检验在有限候选集合上是否稳定成立排名反转：
    $$J_{\mathrm{offline}}(\theta_H) < J_{\mathrm{offline}}(\theta_L) \quad \text{但} \quad J_{\mathrm{online}, t}(\theta_H) > J_{\mathrm{online}, t}(\theta_L),$$
    同时在等总算力下超越强 Cold 基线。

### 4.3 等总算力核算框架

仅在相同在线更新步数下对比只能回答初始化效应，不能主张总计算效率提升。本文采用如下严格的总算力核算方程：

$$C_{\mathrm{two}} = C_{\mathrm{roll}}^{\mathrm{off}} + C_{\mathrm{teacher}}^{\mathrm{off}} + C_{\mathrm{student}}^{\mathrm{off}} + C_{\mathrm{online}}, \qquad C_{\mathrm{online}} = \sum_{j} \left( C_{\mathrm{roll}, j}^{S} + C_{\mathrm{teacher}, j} + C_{\mathrm{update}, j} + C_{\mathrm{sync}, j} \right)$$

主实验强制按单次完整计费（不默认离线轨迹池免费），其中 GPU-h 严格定义为 $\mathrm{GPU\text{-}h} = N_{\mathrm{GPU}} \times t_{\mathrm{wall}}$，并在等算力分析（**Figure 1** 与 **Table 1**）中分别对齐三个独立坐标轴：**等在线更新步数**、**等总 FLOPs** 与**等总 GPU-h**。进一步定义命中预设目标准确率 $a$ 所需的总算力 $C_{\mathrm{hit}}(a) := \inf \{ C : J(\theta_C) \ge a \}$ 与加速比 $\mathrm{Speedup}(a) := C_{\mathrm{hit}}^{\mathrm{Cold}}(a) / C_{\mathrm{hit}}^{\mathrm{Warm}}(a)$（预算内未达标者按右删失处理）。当同一离线轨迹池被复用至 $M$ 个学生训练时，仅在附录 B 单独报告分摊成本 $C_{\mathrm{amortized}} = C_{\mathrm{roll}}^{\mathrm{off}}/M + C_{\mathrm{remaining}}$。

---

## 5. 机理探针、消融与失败边界

### 5.1 受控消融设计

围绕两阶段解耦框架的关键设计维度及外部先例边界（如 Simple-OPD[^simpleopd26] 与 Semi-OPD[^semi26]），主实验矩阵（**Table 2**，完整 A–J 配置见附录 B.1）通过受控对比给出判决：

- **局部蒸馏损失消融（覆盖 Stage I 与 Stage II）**：检验两阶段解耦框架的收益是否独立于具体局部损失选择——对比标准全词表 FKL/RKL、TV/Hellinger 等散度以及 EOPD/TOP-D 等在线整形损失，并在 Stage II 分叉对比不同在线损失（如 `B vs J`），验证“平稳大步长破平台 + 非平稳局部校准”是比单一局部损失设计更根本的机制。
- **全词表匹配 vs 采样 SFT-CE（B vs C，回应 Simple-OPD）**：严格锁定完全相同的教师轨迹池、prompt 序列、截断长度、response 掩码、起始权重与训练 token 数，检验全词表蒸馏消除下一词条件方差的净收益是否转化为更高的自由生成质量。
- **轨迹来源与切回 Current 的独立价值（B vs D、D vs G、B vs E/F，回应 Semi-OPD）**：从同一预热检查点分叉对比继续离线（E）、固定来源续训（F/G）与切换 Current 在线蒸馏（B/D），并列报告等更新步数、等训练 token 预算与等总算力三组对齐结果。
- **超越停机格式修复（B vs I1/I2：三层 Stop-only 对照）**：将词表中的全部终止符集合 $\mathcal{E}$ 归为停止类，构造二元停止损失 $\ell_{\mathrm{stop}} := D_{\mathrm{KL}}(\operatorname{Bern}(s_q)\Vert\operatorname{Bern}(s_\theta))$（$s_q = \sum_{v \in \mathcal{E}} q(v\mid h)$）。由附录 A.2 证明的多 EOS 精确三项分解 $\ell_F = \ell_{\mathrm{stop}} + s_q D_{\mathrm{KL}}(q_{\mathcal{E}} \Vert p_{\theta, \mathcal{E}}) + (1 - s_q) D_{\mathrm{KL}}(q_{\mathrm{cont}} \Vert p_{\theta, \mathrm{cont}})$，细分为 **I1**（仅 $\ell_{\mathrm{stop}}$）、**I2**（$\ell_{\mathrm{stop}} + s_q D_{\mathrm{KL}}(q_{\mathcal{E}} \Vert p_{\theta, \mathcal{E}})$）与 **B**（完整全词表蒸馏），以 `B vs I2` 量化内容监督的增量贡献。

### 5.2 反馈、方差与大位移表征探针

为检验第 3 节机制而非仅仅观测端到端分数，我们在 `Inst` 上设计三组短程机制探针（**Figure 3** 与附录 B.1 机制矩阵）：

1. **短程全因子正交稳定矩阵（`12` 格，`reuse = 1` 起步）**：固定初始权重、唯一训练 token 量、`B = 64` 与优化器设置，在 `{Fixed S_0, Current} × {Full-FKL, Full-RKL} × {1e-6, 3e-6, 1e-5}` 网格上（起点具有完全相同的初始访问分布），平行记录**数值稳定**、**优化稳定**（heldout KL 持续下降）与**行为稳定**（停机率与复读率不退化）三层判据，并在关键四格补充 `reuse = 16` 对照。
2. **分布反馈的方向估计**：利用中心差分方向投影 $\widehat{\Gamma v} = \frac{\widehat{\mathbb{E}}_{d_{\theta + \epsilon v}}[g(\theta, h)] - \widehat{\mathbb{E}}_{d_{\theta - \epsilon v}}[g(\theta, h)]}{2\epsilon}$（保持梯度求值权重固定为 $\theta$，仅扰动采样策略），构造 $\Gamma v$ 的蒙特卡洛方向估计，并显式报告采样方差及扰动步长 $\epsilon$ 敏感性。
3. **大位移、表征演化与同权重方差探针**：沿累计训练算力同步测量参数相对净位移 $D_{\mathrm{par}}(k) = \Vert \theta_k - \theta_0 \Vert_2 / \Vert \theta_0 \Vert_2$、函数位移 $D_{\mathrm{func}}(k) = \mathbb{E}_{\nu_{\mathrm{ref}}}[D_{\mathrm{KL}}(p_{\theta_0} \Vert p_{\theta_k})]$、教师方向进展 $P_T(k) = D_{\mathrm{ref}}(\theta_0) - D_{\mathrm{ref}}(\theta_k)$，以及辅助隐状态表征变化（如跨层 CKA 与冻结特征线性探针偏移），用于直接检验平稳大步长预热是否相比受步长限制的在线 OPD 诱导了显著更深的表征与参数演化（而不将小步长直接等同于严格的 NTK 极限）。同时，在现有同权重方差探针上我们已观察到 Full-FKL 与 Full-RKL 的同权重方差比随权重与前缀显著变化（起点 `u0` 约为 `2.4×`，后期同权重仅约 `1.7×`），远小于跨路径混杂比较的倍数，进一步印证了将两类散度视作对称可比实例化的必要性。

### 5.3 失败案例与理论边界

遵循审稿透明原则，本节集中呈现当前已验证的反例与失败边界，以明确本方法及理论解释的适用范围：

1. **纯离线大步长与续训的暴露偏差退化（`Inst` 脱钩案例）**：在 `Inst` 上以大步长执行纯离线预热虽能持续压低训练 KL 并打破熵比平台，却伴随自由生成复读率显著上升与单阶段严格准确率回落；同样地，在低步长离线路径上继续延长训练也会出现训练 KL 下降而自由生成严格分反降、复读率翻倍的同路径脱钩。这表明纯平稳离线对齐无法独自消除自由生成暴露偏差，亦与 Proposition 4 中高频错误前缀覆盖不足的假设相容。
2. **冷启动基座的停机崩塌与暖启动在线停机缓降（`Base` 双向边界）**：在 `Base` 压力测试上，冷启动在线 RKL 陷入近乎完全的非自然停机崩塌；而预热后进入在线阶段虽显著提升严格准确率，自然停机率仍从离线终点略微回落，说明离线预热虽可跨越冷启动崩塌边界，后续在线更新仍需控制触顶与复读回升。
3. **短前缀局部 Hessian 曲率不可作为崩塌充分判据（探针反证）**：我们在短教师前缀的 response NLL 损失上测得，`Base Cold RKL` 与 `Inst Cold RKL` 具有几乎一致的 SAM 锐度与相近的 Empirical Fisher Trace，严格准确率与不停机率却相差悬殊（详见 [hessian_sharpness_results.json](../../experiments/offline-fkl-warmup/data/hessian_sharpness_results.json)）。因此，短前缀 NLL 曲率探针不能单独解释停机崩塌或充当吸引域判定工具。
4. **静态 $S_0$ 轨迹在短预算与共享预算下的排序反转（历史预算敏感性案例）**：在历史 `Inst` 预算审计中，固定 $S_0$ 轨迹配置虽在单次长预算 `s24K` 上占优，却以回答拉长与高触顶率为代价，在严格短预算 `s8K` 与共享预算 `Shared 24K` 下反被在线基线反超。这提示前缀来源评估必须在多测试预算下联合审计。

---

## 6. 相关工作

**离线预热与在线策略蒸馏** 早期序列蒸馏通过混合学生生成轨迹与教师监督缓解暴露偏差[^ross11]，GKD[^gkd24]、MiniLLM[^minillm24] 与 DistiLLM[^distillm24] 分别考察了前向/逆向 KL 及自适应混合目标的作用。面向大推理模型的工作在预热必要性上存在分歧：Simple-OPD[^simpleopd26]、Cui 等[^cui26] 与 Zhu 等[^zhu26] 指出前置离线 SFT 有助于抑制未对齐学生的长度与复读崩塌，而 Zhao 等[^whyopd26] 与 Shen 等[^geomopd26] 报告强外源教师下的少量 SFT 预热仍可能陷入早停平台。另一方面，Semi-OPD[^semi26] 与 R-OPD[^ropd26b] 探讨了固定初始学生轨迹 $S_0$ 及动态与静态来源随测试预算的交叉现象。本文则从非平稳—平稳优化几何分工的视角，研究平稳全词表离线预热如何重塑后续短程在线蒸馏的初始化位置，并提出受控同起点分叉与等总算力验证协议以分离预热与切换贡献。

**分布反馈与非平稳优化动力学** 当时间平均访问分布 $d_\theta$（文献亦记为 $\mu_\theta$）随优化参数演变时，在线策略蒸馏对应表现性预测[^perdomo20] 与决策依赖随机优化[^drusvyatskiy23]：局部更新场的雅可比包含策略敏感度诱导的非对称分布反馈项 $\Gamma$，而多步复用近似于分段固定分布下的迟滞更新[^mendler20]。在语言模型蒸馏中，近期研究从分布与状态占有解耦[^decouple26] [^states26]、流形可达性[^reach26]及临界批大小[^mccandlish18] [^bansal26] 视角剖析收敛障碍。本文将分布反馈分解、全词表相对采样 CE 的条件方差消除与解偏差 $\delta$ 分解整合入到达时间框架，且到达时间和迁移偏差结论分别依赖相应的局部收缩与强单调充分条件。

**监督目标、停止行为与多预算评测** 序列蒸馏的实证表现高度依赖局部散度选择与停止边界处理：EOPD[^eopd26] 与 TOP-D[^topd26] 抑制逆向 KL 的尾部方差与模式坍缩；Yang 等[^eos26] 与 Stable-OPD[^stable26] 分析了 EOS 语义不一致与长度失控；CRATER[^crater26] 与 Yang[^cross26] 揭示宽松提取分与多预算严格完成率、pass@k 之间可能发生排序反转。本文吸收多预算严格审计准则[^crater26]，提出结合多 EOS 三项分解的 `I1 / I2 / B` 对照以剥离停止概率与停止词选择监督，并将多预算交叉机制的完整理论建模留作独立后续工作。

---

## 7. 结论与讨论

### 科学含义与核心洞见

本文在诊断、理论与受控协议层面重新定位了平稳离线蒸馏在序列后训练中的作用：离线全词表蒸馏不应仅被视作与在线 OPD 竞争的独立终端配方，而应与在线 OPD 构成互补的优化分工——非平稳在线半梯度受限于分布反馈 $\Gamma$ 与窄稳定步长窗口，擅长教师邻域内的自由生成校准却难以独自跨越远端平台；平稳离线分布消除分布反馈并支持大步长推进，擅长跨越大位移进入教师对齐邻域却会累积暴露偏差。将两者解耦为“平稳离线大步长预热 → 短程在线校准”的两阶段框架，为有限预算下突破外源大教师蒸馏平台提供了清晰的第一性原理路径。

### 局限性与开放问题

本研究仍存在四项明确的边界与局限：

1. **理论条件与实际优化器差距**：第 3 节的收缩与强单调分析针对确定性总体半梯度系统（或满足路径误差界的理想过程），未覆盖有限批随机梯度、AdamW 自适应二阶预条件、动量状态以及 `reuse = 16` 造成的批内参数依赖，亦不能从 $\Gamma = 0$ 直接推出安全大步长。
2. **局部性与非凸景观边界**：Proposition 3 与 Theorem 1 属于局部充分条件，实际大模型非凸景观中高学习率离线推进何时会不可逆地损害生成能力仍需跨检查点迁移测量与表征探针加以刻画。
3. **待完成的确认性实证矩阵**：当前 `Base` 结果匹配的是在线步数而非总算力；决定主方法一般性的 `Inst` 邻域平台诊断、等总算力三起点排名反转、跨模型家族复现以及局部蒸馏损失、`SFT-CE`（C）、分叉切换（E/F/G）与三层 `Stop-only`（I1/I2）消融均在预注册执行队列中，论文最终方法主张强度将严格遵循其盲测结果确定。
4. **多预算权衡**：如第 5.3 节所示，不同训练配置在短预算（`s8K`）、长预算（`s24K`）与共享预算（`Shared 24K`）下可能发生排序反转，如何联合控制输出长度分布与在线 `reuse` 滞后仍需更精细的序列控制方法。

---

## 附录 A：核心理论命题完整证明

本附录给出正文第 3 节中 **Proposition 1、Corollary 1、Proposition 2、Lemma 1（含 EOS 分解）、Theorem 1、Corollary 2、Proposition 3 与 Proposition 4** 的完整逐步推导与适用边界。

### A.1 分布反馈分解与条件稳定证书（Proposition 1 与 Corollary 1）

**设定与正则假设**：考虑最大长度为 $H < \infty$、有限词表 $|\mathcal{V}| < \infty$ 上的自回归生成模型。假设 prompt 分布 $\mathcal{D}$ 具有有限支撑，从而所有可达前缀集合 $\mathcal{H}_{\le H}$ 为有限集；对于一般输入分布 $\mathcal{D}$，则额外假设存在允许交换积分与求导的可积支配函数。设局部损失函数 $\ell(\theta; h)$ 与策略概率 $p_\theta(\cdot \mid h)$ 在开区域 $\Theta_0 \subset \mathbb{R}^p$ 上关于 $\theta$ 二阶连续可微，且对于所有 $\theta \in \Theta_0$ 与 $h \in \mathcal{H}_{\le H}$，访问概率严格为正（$d_\theta(h) > 0$，保证共同支撑与 $\log d_\theta(h)$ 可微）。令 $g(\theta, h) := \nabla_\theta \ell(\theta; h) \in \mathbb{R}^p$，$G(\theta) := \sum_{h \in \mathcal{H}_{\le H}} d_\theta(h)\, g(\theta, h)$。

**Proposition 1 的证明**：在有限支撑条件下（或由支配收敛定理保障的一般情形），求导与期望可交换。对 $G(\theta)$ 关于 $\theta$ 求雅可比矩阵 $J_G(\theta) := \frac{\partial G(\theta)}{\partial \theta} \in \mathbb{R}^{p \times p}$，逐分量应用乘积求导法则：

$$[J_G(\theta)]_{i,j} = \frac{\partial}{\partial \theta_j} \sum_{h \in \mathcal{H}_{\le H}} d_\theta(h)\, g_i(\theta, h) = \sum_{h \in \mathcal{H}_{\le H}} d_\theta(h)\,\frac{\partial^2 \ell(\theta; h)}{\partial \theta_i \partial \theta_j} + \sum_{h \in \mathcal{H}_{\le H}} g_i(\theta, h)\,\frac{\partial d_\theta(h)}{\partial \theta_j}.$$

利用对数求导恒等式 $\frac{\partial d_\theta(h)}{\partial \theta_j} = d_\theta(h)\,\frac{\partial \log d_\theta(h)}{\partial \theta_j}$（因 $d_\theta(h) > 0$），写回矩阵形式即得：

$$J_G(\theta) = \mathbb{E}_{h \sim d_\theta}\!\left[\nabla_\theta^2 \ell(\theta; h)\right] + \mathbb{E}_{h \sim d_\theta}\!\left[g(\theta, h)\,\nabla_\theta \log d_\theta(h)^\top\right] = H(\theta) + \Gamma(\theta).$$

当使用固定外部前缀分布 $\nu$ 时，$\nu(h)$ 不依赖于优化参数 $\theta$，即 $\nabla_\theta \nu(h) \equiv 0$，故第二项恒为零：$\Gamma_\nu(\theta) = 0$。

**有限复用分段动力系统的补充说明**：定义双参数期望向量场与分布反馈矩阵：

$$\mathcal{G}(\vartheta, \phi) := \mathbb{E}_{h \sim d_\phi}\!\left[g(\vartheta, h)\right], \qquad \Gamma(\vartheta, \phi) := \mathbb{E}_{h \sim d_\phi}\!\left[g(\vartheta, h)\,\nabla_\phi \log d_\phi(h)^\top\right],$$

其中原定义对应对角情形 $\Gamma(\theta) = \Gamma(\theta, \theta)$。在理想化分段总体模型中，第 $j$ outer 周期的更新场为 $G_j(\vartheta) := \mathcal{G}(\vartheta, \theta_j)$。单个 outer 内 $\theta_j$ 冻结，故 $\nabla_\vartheta G_j(\vartheta) = \mathbb{E}_{d_{\theta_j}}[\nabla_\vartheta^2 \ell(\vartheta; h)]$ 不含当步分布反馈；跨 outer 刷新时，在固定梯度求值权重 $\vartheta$ 下对采样参数展开一阶泰勒公式得：

$$G_{j+1}(\vartheta) - G_j(\vartheta) = \mathcal{G}(\vartheta, \theta_{j+1}) - \mathcal{G}(\vartheta, \theta_j) = \Gamma(\vartheta, \theta_j)(\theta_{j+1} - \theta_j) + o(\Vert \theta_{j+1} - \theta_j \Vert).$$

需强调：实际同批复用时内循环参数 $\theta$ 已经依赖当批样本，上述期望场是理想化总体模型，不能直接宣称实际复用梯度相对于该总体场条件无偏。$\square$

**Corollary 1 的证明**：设在包含在线不动点 $\theta^\dagger$ 的凸研究邻域 $\mathcal{U} \subset \Theta_0$ 上成立 $H(\theta) \succeq \mu I$、$\Vert H(\theta) \Vert_2 \le L$ 且 $\Vert \Gamma(\theta) \Vert_2 \le \gamma < \mu$。对任意向量 $u \in \mathbb{R}^p$，由于 $\operatorname{sym}(\Gamma) := \frac{1}{2}(\Gamma + \Gamma^\top)$ 满足 $\Vert \operatorname{sym}(\Gamma) \Vert_2 \le \frac{1}{2}(\Vert \Gamma \Vert_2 + \Vert \Gamma^\top \Vert_2) = \Vert \Gamma \Vert_2 \le \gamma$，故：

$$u^\top \operatorname{sym}(J_G(\theta))\,u = u^\top H(\theta)\,u + u^\top \operatorname{sym}(\Gamma(\theta))\,u \ge \mu \Vert u \Vert_2^2 - \gamma \Vert u \Vert_2^2 = (\mu - \gamma)\Vert u \Vert_2^2,$$

同时由三角不等式得 $\Vert J_G(\theta) \Vert_2 \le \Vert H(\theta) \Vert_2 + \Vert \Gamma(\theta) \Vert_2 \le L + \gamma$。

考虑 $\theta^\dagger \in \mathcal{U}$（$G(\theta^\dagger) = 0$）与任意 $\theta \in \mathcal{U}$，记 $\Delta := \theta - \theta^\dagger$ 与线段 $\theta(s) := \theta^\dagger + s\Delta$（$s \in [0, 1]$）。由微积分基本定理，$G(\theta) - G(\theta^\dagger) = \left(\int_0^1 J_G(\theta(s))\,ds\right)\Delta$。于是：

$$\langle \Delta, G(\theta) - G(\theta^\dagger) \rangle = \int_0^1 \Delta^\top \operatorname{sym}(J_G(\theta(s)))\,\Delta\,ds \ge (\mu - \gamma)\Vert \Delta \Vert_2^2,$$

$$\Vert G(\theta) - G(\theta^\dagger) \Vert_2 \le \left(\int_0^1 \Vert J_G(\theta(s)) \Vert_2\,ds\right)\Vert \Delta \Vert_2 \le (L + \gamma)\Vert \Delta \Vert_2.$$

对于确定性更新 $T(\theta) = \theta - \eta G(\theta)$，展开欧氏范数平方得：

$$\Vert T(\theta) - \theta^\dagger \Vert_2^2 = \Vert \Delta \Vert_2^2 - 2\eta \langle \Delta, G(\theta) - G(\theta^\dagger) \rangle + \eta^2 \Vert G(\theta) - G(\theta^\dagger) \Vert_2^2 \le \left[1 - 2\eta(\mu - \gamma) + \eta^2(L + \gamma)^2\right]\Vert \Delta \Vert_2^2.$$

要使括号内收缩系数严格小于 $1$，需 $-2\eta(\mu - \gamma) + \eta^2(L + \gamma)^2 < 0$，即得充分收缩区间 $0 < \eta < \frac{2(\mu - \gamma)}{(L + \gamma)^2}$。

对比固定分布 $\nu$ 的情景：设在包含离线驻点 $\theta_F^\star$（$\nabla F_\nu(\theta_F^\star) = 0$）的凸研究邻域 $\mathcal{U}_F \subset \Theta_0$ 上迭代保持在 $\mathcal{U}_F$ 内，且 $\Gamma_\nu = 0$、$J_G = H_F$ 为对称矩阵并满足 $0 < \mu_F I \preceq H_F(\theta) \preceq L_F I$（$0 < \mu_F \le L_F < \infty$）。取离线积分路径 $\theta_F(s) := \theta_F^\star + s(\theta - \theta_F^\star)$（$s \in [0, 1]$），对映射 $T_F(\theta) = \theta - \eta_F \nabla F_\nu(\theta)$ 应用中值形式 $T_F(\theta) - \theta_F^\star = \left(I - \eta_F \bar{H}\right)(\theta - \theta_F^\star)$，其中 $\bar{H} := \int_0^1 H_F(\theta_F(s))\,ds$ 对称且全部特征值 $\sigma(\bar{H}) \subset [\mu_F, L_F]$。其谱范数满足：

$$\Vert I - \eta_F \bar{H} \Vert_2 = \max_{\lambda \in \sigma(\bar{H})} |1 - \eta_F \lambda| \le \max\!\left\{|1 - \eta_F \mu_F|,\, |1 - \eta_F L_F|\right\}.$$

当 $0 < \eta_F < \frac{2}{L_F}$ 时，由 $\mu_F > 0$ 与 $\eta_F L_F < 2$ 得 $-1 < 1 - \eta_F L_F \le 1 - \eta_F \mu_F < 1$，从而 $\Vert T_F(\theta) - \theta_F^\star \Vert_2 \le \rho_F \Vert \theta - \theta_F^\star \Vert_2$（$\rho_F = \max(|1 - \eta_F \mu_F|，|1 - \eta_F L_F|) < 1$）。

再次明确：因为上述仅给出各自邻域内的充分条件，两种证书利用的矩阵结构信息不同（在线通用证书在 $\Gamma=0$ 时亦仅给 $2\mu/L^2$），且在线 $H_R$ 与离线 $H_F$ 不同、$\Gamma$ 方向未先验限定、AdamW 二阶预条件器及动量状态亦重塑有效步长矩阵，故 $\Gamma_\nu = 0$ 无法推出 $\eta_F = 10\,\eta_R$。$\square$

---

### A.2 全词表方差缩减与停止分解（Proposition 2 与 Lemma 1）

**Proposition 2 的证明**：给定前缀 $h$，记学生 logits 向量为 $z = z_\theta(h) \in \mathbb{R}^{|\mathcal{V}|}$，概率向量 $p_h = \operatorname{softmax}(z)$，参数雅可比 $J_h = \frac{\partial z_\theta(h)}{\partial \theta} \in \mathbb{R}^{|\mathcal{V}| \times p}$。对全词表前向 KL 损失 $\ell_F(z; h) = \sum_{v \in \mathcal{V}} q_{h,v}\log q_{h,v} - \sum_{v \in \mathcal{V}} q_{h,v} z_v + \log\sum_{u \in \mathcal{V}} e^{z_u}$ 关于 $z_v$ 求导：

$$\frac{\partial \ell_F}{\partial z_v} = -q_{h,v} + \frac{e^{z_v}}{\sum_u e^{z_u}} = p_{h,v} - q_{h,v} \implies \nabla_z \ell_F = p_h - q_h.$$

由链式法则，Full-FKL 的参数梯度为 $g_F(h) = J_h^\top (p_h - q_h)$。对于单标签 $Y \in \mathcal{V}$，交叉熵损失 $-\log p_{h,Y} = -z_Y + \log\sum_u e^{z_u}$ 关于 logits 的梯度为 $p_h - e_Y$（$e_Y$ 为第 $Y$ 维标准基向量），故其参数梯度为 $g_{\mathrm{CE}}(h, Y) = J_h^\top (p_h - e_Y)$。

当 $Y \sim q_h$ 与监督分布严格同分布采样时，$\mathbb{E}[e_Y \mid h] = q_h$，故条件期望满足：

$$\mathbb{E}_{Y \sim q_h}\!\left[g_{\mathrm{CE}}(h, Y) \mid h\right] = J_h^\top (p_h - \mathbb{E}[e_Y \mid h]) = J_h^\top (p_h - q_h) = g_F(h).$$

由随机向量的全协方差公式（Law of Total Covariance），总协方差矩阵分解为：

$$\operatorname{Cov}_{h, Y}\!\left(g_{\mathrm{CE}}(h, Y)\right) = \operatorname{Cov}_h\!\left(\mathbb{E}[g_{\mathrm{CE}}(h, Y) \mid h]\right) + \mathbb{E}_h\!\left[\operatorname{Cov}_{Y \sim q_h}\!\left(g_{\mathrm{CE}}(h, Y) \mid h\right)\right].$$

第一项正是 $\operatorname{Cov}_h(g_F(h))$。在第二项中，固定 $h$ 后 $J_h^\top p_h$ 为确定性向量，故：

$$\operatorname{Cov}_{Y \sim q_h}\!\left(g_{\mathrm{CE}}(h, Y) \mid h\right) = \operatorname{Cov}_{Y \sim q_h}\!\left(-J_h^\top e_Y \mid h\right) = J_h^\top \operatorname{Cov}(e_Y \mid h) J_h.$$

由于 $\mathbb{E}[e_Y e_Y^\top \mid h] = \operatorname{Diag}(q_h)$ 且 $\mathbb{E}[e_Y \mid h]\mathbb{E}[e_Y \mid h]^\top = q_h q_h^\top$，得 $\operatorname{Cov}(e_Y \mid h) = \operatorname{Diag}(q_h) - q_h q_h^\top$。该矩阵对任意 $w \in \mathbb{R}^{|\mathcal{V}|}$ 满足 $w^\top(\operatorname{Diag}(q_h) - q_h q_h^\top)w = \sum_v q_{h,v} w_v^2 - (\sum_v q_{h,v} w_v)^2 = \operatorname{Var}_{Y \sim q_h}(w_Y) \ge 0$，即半正定矩阵；进一步 $J_h^\top (\operatorname{Diag}(q_h) - q_h q_h^\top) J_h \succeq 0$，对 $h$ 取期望保持 Loewner 半正定序，故：

$$\operatorname{Cov}(g_{\mathrm{CE}}) = \operatorname{Cov}(g_F) + \mathbb{E}_h\!\left[J_h^\top \big(\operatorname{Diag}(q_h) - q_h q_h^\top\big) J_h\right] \succeq \operatorname{Cov}(g_F).$$

**整条自回归序列分析与随机长度反例**：若考察由生成动作决定停止时刻 $T$ 的随机长度序列并作 $1/T$ 归一化（$\bar{g}_{\mathrm{CE}, T} = \frac{1}{T}\sum_{t=1}^T g_{\mathrm{CE}}(h_t, Y_t)$），即便在每一步满足 $\mathbb{E}[e_{Y_t} \mid h_t] = q_{h_t}$，由于随机归一化因子 $1/T$ 可能与标签梯度误差相关，逐步条件无偏性不足以保证序列平均梯度无偏。例如设第 1 步教师以 $1/2$ 概率停止（$T=1$，标签梯度误差为 $+1/2$）、以 $1/2$ 概率继续至第 2 步（$T=2$，第 1 步误差为 $-1/2$，第 2 步误差为 $0$），则第 1 步条件误差均值为零，但 $\mathbb{E}\!\left[\frac{1}{T}\sum_{t=1}^T (g_{\mathrm{CE},t} - g_{F,t})\right] = \frac{1}{2}\cdot\frac{1/2}{1} + \frac{1}{2}\cdot\frac{-1/2}{2} = \frac{1}{8} \neq 0$。

因此，在序列级分析中需采用固定最大长度 $H$ 的吸收态归一化（EOS 后梯度置零），定义：

$$A := \frac{1}{H}\sum_{t=1}^H g_F(h_t), \qquad B := \frac{1}{H}\sum_{t=1}^H \xi_t, \qquad \xi_t := g_{\mathrm{CE}}(h_t, Y_t) - g_F(h_t).$$

在教师自回归采样 $Y_t \mid h_t \sim q_{h_t}$ 下，$\mathbb{E}[e_{Y_t} \mid h_t] = q_{h_t}$ 使 $\xi_t$ 构成鞅差序列（$\mathbb{E}[\xi_t \mid h_t] = 0$），从而 $\mathbb{E}[B] = 0$ 与 $\mathbb{E}[A + B] = \mathbb{E}[A]$ 成立；但对二阶协方差：

$$\operatorname{Cov}(A + B) - \operatorname{Cov}(A) = \operatorname{Cov}(B) + \operatorname{Cov}(A, B) + \operatorname{Cov}(B, A).$$

由于第 $s$ 步的采样结果 $Y_s$ 同时决定后续前缀 $h_t$（$t > s$），一般情形下交叉协方差 $\operatorname{Cov}(A, B) + \operatorname{Cov}(B, A)$ 无确定符号，故整条自回归轨迹的平均梯度协方差排序无法仅由单前缀 Rao–Blackwell 结论直接推出。**在冻结前缀库 $\{h\}$ 上独立重采样教师标签 $Y_h \sim q_h$** 是将该方差排序推广至整批平均梯度的一种充分条件（此时不同前缀的条件采样误差彼此条件独立，可直接应用全协方差分解）。$\square$

**Lemma 1（FKL 与 RKL 的 logits 梯度及多 EOS 停止概率分解）的证明**：

1. 利用 softmax 导数恒等式 $\frac{\partial p_u}{\partial z_i} = p_u(\delta_{ui} - p_i)$ 对 $\ell_R(z) = \sum_{u \in \mathcal{V}} p_u \log \frac{p_u}{q_u}$ 求偏导：
   $$\frac{\partial \ell_R}{\partial z_i} = \sum_{u \in \mathcal{V}} \left(\log\frac{p_u}{q_u} + 1\right) p_u (\delta_{ui} - p_i) = p_i\left(\log\frac{p_i}{q_i} + 1\right) - p_i \sum_{u \in \mathcal{V}} p_u\left(\log\frac{p_u}{q_u} + 1\right) = p_i\left(\log\frac{p_i}{q_i} - D_{\mathrm{KL}}(p \Vert q)\right).$$
   在矩阵形式下即为 $\nabla_z \ell_R = (\operatorname{Diag}(p) - pp^\top)\log\frac{p}{q}$。当词表有限且教师支撑满足 $q_{\min} := \min_u q_u > 0$ 时，对任意概率分布 $p$ 恒有 $0 \le D_{\mathrm{KL}}(p \Vert q) \le \log(1/q_{\min}) < \infty$。若某教师支持词元 $i$ 满足 $q_i > 0$ 且学生概率 $p_i \to 0^+$，由 $\lim_{p_i \to 0^+} p_i \log p_i = 0$ 得 $[\nabla_z \ell_R]_i \to 0$，而 $[\nabla_z \ell_F]_i = p_i - q_i \to -q_i \neq 0$。
2. 将词表划分为停止符集合 $\mathcal{E}$ 与非停止续写词元集合 $\mathcal{C}$（$\mathcal{V} = \mathcal{E} \sqcup \mathcal{C}$），令 $s_q := \sum_{v \in \mathcal{E}} q_v$、$s_\theta := \sum_{v \in \mathcal{E}} p_{\theta, v}$（假设边界 $s_q, s_\theta \in (0, 1)$），并定义条件分布 $q_{\mathcal{E}}(v) := q_v / s_q$（$v \in \mathcal{E}$）与 $q_{\mathrm{cont}}(v) := q_v / (1 - s_q)$（$v \in \mathcal{C}$），$p_{\theta, \mathcal{E}}$ 与 $p_{\theta, \mathrm{cont}}$ 同理。直接拆分求和得：
    $$ \begin{aligned}
    \ell_F(\theta; h) &= \sum_{v \in \mathcal{E}} s_q q_{\mathcal{E}}(v)\log\frac{s_q q_{\mathcal{E}}(v)}{s_\theta p_{\theta, \mathcal{E}}(v)} + \sum_{v \in \mathcal{C}} (1-s_q) q_{\mathrm{cont}}(v)\log\frac{(1-s_q) q_{\mathrm{cont}}(v)}{(1-s_\theta) p_{\theta, \mathrm{cont}}(v)} \\
    &= \underbrace{\left[s_q\log\frac{s_q}{s_\theta} + (1-s_q)\log\frac{1-s_q}{1-s_\theta}\right]}_{\ell_{\mathrm{stop}} = D_{\mathrm{KL}}(\operatorname{Bern}(s_q)\Vert\operatorname{Bern}(s_\theta))} + s_q D_{\mathrm{KL}}(q_{\mathcal{E}}\Vert p_{\theta,\mathcal{E}}) + (1-s_q) D_{\mathrm{KL}}(q_{\mathrm{cont}}\Vert p_{\theta,\mathrm{cont}}).
    \end{aligned}$$
    在实际存在多个终止符（如 Qwen3 中的 `<|endoftext|>` 与 `<|im_end|>`，即 $|\mathcal{E}| > 1$）时，将所有 EOS 合并为单一分布 $(\bar q, \bar p)$ 会得到 $D_{\mathrm{KL}}(\bar q \Vert \bar p) = \ell_{\mathrm{stop}} + (1 - s_q) D_{\mathrm{KL}}(q_{\mathrm{cont}} \Vert p_{\theta, \mathrm{cont}})$，其与原始 Full-FKL 相差停止词内部分布迁移项 $s_q D_{\mathrm{KL}}(q_{\mathcal{E}} \Vert p_{\theta, \mathcal{E}})$。这在理论上严格奠定了第 5.1 节三层消融（`I1` 仅含 $\ell_{\mathrm{stop}}$、`I2` 含 $\ell_{\mathrm{stop}} + s_q D_{\mathrm{KL}}(q_{\mathcal{E}} \Vert p_{\theta, \mathcal{E}})$、与 `B` 原始 Full-FKL）的分解基础。$\square$
    $$

---

### A.3 两阶段到达时间与迁移偏差（Theorem 1、Corollary 2 与 Proposition 3）

**Theorem 1 的证明**：令 $K, t \in \mathbb{N}_0$、$\epsilon > 0$。

1. **进入局部吸引域**：由假设 (A1) 与 $\delta = \Vert \theta_F^\star - \theta^\dagger \Vert$ 定义，应用三角不等式得预热终点到在线固定点 $\theta^\dagger$ 的距离上界：
   $$\Vert \theta_K - \theta^\dagger \Vert \le \Vert \theta_K - \theta_F^\star \Vert + \Vert \theta_F^\star - \theta^\dagger \Vert \le \rho_F^K R_F + b_F + \delta =: R_W(K).$$
   为确保 $\theta_K \in \mathcal{B}_r(\theta^\dagger)$，只需 $R_W(K) \le r$，即 $\rho_F^K R_F \le r - \delta - b_F$。由假设 (A2) 知 $r - \delta - b_F > 0$。若 $R_F \le r - \delta - b_F$（包含 $R_F = 0$），则 $K_{\min} = 0$ 已满足；若 $R_F > r - \delta - b_F$，两边取自然对数（利用 $0 < \rho_F < 1 \implies \log \rho_F < 0$）得 $K \ge \frac{\log[R_F / (r - \delta - b_F)]}{-\log \rho_F}$。故只要 $K \ge K_{\min}$ 必有 $\theta_K \in \mathcal{B}_r(\theta^\dagger)$。
2. **有效初始距离缩短与充分步数缩减**：当 $R_W(K) < R_C = \Vert \theta_0 - \theta^\dagger \Vert$ 时，显然有 $\Vert \theta_K - \theta^\dagger \Vert \le R_W(K) < R_C$。以 $\theta_K \in \mathcal{B}_r(\theta^\dagger)$ 为前提，由假设 (A3) 在 $\mathcal{B}_r(\theta^\dagger)$ 内 $\Vert T_R(\theta) - \theta^\dagger \Vert \le \rho_R \Vert \theta - \theta^\dagger \Vert < r$（故每步迭代始终留在球 $\mathcal{B}_r(\theta^\dagger)$ 内），对 $t \ge 0$ 数学归纳得：
   $$\Vert \theta_{K+t} - \theta^\dagger \Vert \le \rho_R^t \Vert \theta_K - \theta^\dagger \Vert \le \rho_R^t R_W(K).$$
   若 $R_W(K) \le \epsilon$，则 $N_W(\epsilon) = 0$；若 $R_W(K) > \epsilon > 0$，令右端 $\le \epsilon$ 取对数得充分步数上界 $N_W(\epsilon) = \left\lceil \frac{\log(R_W(K)/\epsilon)}{-\log \rho_R} \right\rceil$。同理若冷启动满足 $\theta_0 \in \mathcal{B}_r(\theta^\dagger)$（或存在覆盖其轨迹的同收缩率条件）且 $R_C > \epsilon$，其充分步数为 $N_C(\epsilon) = \left\lceil \frac{\log(R_C/\epsilon)}{-\log \rho_R} \right\rceil$。在 $R_C > R_W(K) > \epsilon > 0$ 时，因向上取整单调不减有 $N_W(\epsilon) \le N_C(\epsilon)$；记非取整值 $x_C = \frac{\log(R_C/\epsilon)}{-\log \rho_R}$ 与 $x_W = \frac{\log(R_W(K)/\epsilon)}{-\log \rho_R}$，利用 $0 \le \lceil x \rceil - x < 1$ 即得严格取整误差界：
   $$\left| N_C(\epsilon) - N_W(\epsilon) - \frac{\log(R_C / R_W(K))}{-\log \rho_R} \right| = \left| (\lceil x_C \rceil - x_C) - (\lceil x_W \rceil - x_W) \right| < 1.$$
3. **向可观测函数邻域的局部桥梁**：在 $\theta_K \in \mathcal{B}_r(\theta^\dagger)$ 的前提下（由上一步知对所有 $t \ge 0$ 均有 $\theta_{K+t} \in \mathcal{B}_r(\theta^\dagger)$），由于 $\mathcal{B}_r(\theta^\dagger)$ 为凸集，连接 $\theta^\dagger$ 与 $\theta_{K+t}$ 的线段完全落于 $\mathcal{B}_r(\theta^\dagger)$ 内。由中值定理与局部梯度界 $\Vert \nabla D_{\mathrm{ref}}(\theta) \Vert \le L_D$：
   $$D_{\mathrm{ref}}(\theta_{K+t}) \le D_{\mathrm{ref}}(\theta^\dagger) + \int_0^1 \Vert \nabla D_{\mathrm{ref}}(\theta^\dagger + s(\theta_{K+t} - \theta^\dagger)) \Vert\,\Vert \theta_{K+t} - \theta^\dagger \Vert\,ds \le d_\dagger + L_D \rho_R^t R_W(K).$$
   对于任意 $\epsilon_D > d_\dagger$，若 $L_D R_W(K) \le \epsilon_D - d_\dagger$（包含 $L_D = 0$ 或 $R_W(K) = 0$），则 $t = 0$ 已满足 $D_{\mathrm{ref}}(\theta_K) \le \epsilon_D$，故 $N_W^{\mathrm{ref}}(\epsilon_D) = 0$；否则令 $L_D \rho_R^t R_W(K) \le \epsilon_D - d_\dagger$ 取对数解出最小整数步数，即得：
   $$N_W^{\mathrm{ref}}(\epsilon_D) = \begin{cases} 0, & L_D R_W(K) \le \epsilon_D - d_\dagger, \\ \left\lceil \dfrac{\log\!\left(\frac{L_D R_W(K)}{\epsilon_D - d_\dagger}\right)}{-\log \rho_R} \right\rceil, & \text{其他情况}. \end{cases}$$ $\square$

**Corollary 2 的证明**：记冷启动在线轨迹首次到达目标球 $\mathcal{B}_\epsilon(\theta^\dagger)$ 的时刻为 $\tau_C(\epsilon) := \inf\{t \ge 0 : \Vert \theta_t - \theta^\dagger \Vert \le \epsilon\}$（若永不命中则 $\tau_C(\epsilon) = \infty$，下界平凡成立）。假设 $v_C > 0$，若 $R_C \le \epsilon$，则 $\tau_C(\epsilon) = 0$，下界同样平凡成立。若 $R_C > \epsilon$ 且 $\tau_C(\epsilon) < \infty$，对于任意 $0 \le t \le \tau_C(\epsilon)$，由重复应用三角不等式与步长有界假设 $\Vert \theta_{s+1} - \theta_s \Vert \le v_C$，得：

$$\Vert \theta_t - \theta^\dagger \Vert \ge \Vert \theta_0 - \theta^\dagger \Vert - \sum_{s=0}^{t-1} \Vert \theta_{s+1} - \theta_s \Vert \ge R_C - t v_C.$$

在到达时刻 $t = \tau_C(\epsilon)$ 处必须有 $\epsilon \ge \Vert \theta_{\tau_C(\epsilon)} - \theta^\dagger \Vert \ge R_C - \tau_C(\epsilon) v_C$，移项并取整即得 $\tau_C(\epsilon) \ge L_C := \left\lceil \frac{(R_C - \epsilon)_+}{v_C} \right\rceil$。结合 Theorem 1 给出的预热在线到达上界 $\tau_W(\epsilon) \le N_W(\epsilon)$，若 $N_W(\epsilon) < L_C$，则必有 $\tau_W(\epsilon) \le N_W(\epsilon) < L_C \le \tau_C(\epsilon)$。进一步，若离线成本满足
$$C_{\mathrm{data}} + K c_F < c_R\left(L_C - N_W(\epsilon)\right),$$
则结合上述到达时间上下界，可以得到以下成本不等式：

$$C_{\mathrm{two}} \le C_{\mathrm{data}} + K c_F + N_W(\epsilon) c_R < c_R L_C \le C_{\mathrm{cold}},$$

故 $C_{\mathrm{data}} + K c_F + N_W(\epsilon) c_R < c_R L_C$ 是两阶段方案严格节省总算力的**充分条件**（由于 $\tau_W$ 可严格小于上界 $N_W$ 且 $\tau_C$ 可严格大于下界 $L_C$，反向蕴含一般不成立）。同理，若两阶段具有时变异质单步成本上界 $\bar c_{W,t}$ 与下界 $\underline c_{C,t}$，由 $\tau_W \le N_W$ 与 $\tau_C \ge L_C$ 立刻得到推广充分条件 $C_{\mathrm{data}} + C_F(K) + \sum_{t=1}^{N_W(\epsilon)} \bar c_{W,t} < \sum_{t=1}^{L_C} \underline c_{C,t}$。$\square$

**Proposition 3 的证明**：假设 $G_R$ 在包含 $\theta_F^\star$（或 $\theta_K$）与 $\theta^\dagger$ 的凸域上满足 $m$-强单调性（$m > 0$）。因为 $G_R(\theta^\dagger) = 0$，对任意该凸域中的点 $\theta$ 代入强单调不等式并使用 Cauchy–Schwarz 不等式：

$$m\Vert \theta - \theta^\dagger \Vert^2 \le \langle G_R(\theta) - G_R(\theta^\dagger),\, \theta - \theta^\dagger \rangle = \langle G_R(\theta),\, \theta - \theta^\dagger \rangle \le \Vert G_R(\theta) \Vert \, \Vert \theta - \theta^\dagger \Vert,$$

消去 $\Vert \theta - \theta^\dagger \Vert$（相等时平凡成立）得 $\Vert \theta - \theta^\dagger \Vert \le \frac{\Vert G_R(\theta) \Vert}{m}$。在 $G_R(\theta) = \mathbb{E}_{h \sim d_\theta}[g_R(\theta, h)]$ 中加减 $\mathbb{E}_{h \sim \nu}[g_R(\theta, h)]$ 与 $\nabla F_\nu(\theta) = \mathbb{E}_{h \sim \nu}[g_F(\theta, h)]$：

$$G_R(\theta) = \nabla F_\nu(\theta) + \left(\mathbb{E}_{d_\theta}\!\left[g_R(\theta, h)\right] - \mathbb{E}_\nu\!\left[g_R(\theta, h)\right]\right) + \mathbb{E}_\nu\!\left[g_R(\theta, h) - g_F(\theta, h)\right].$$

对分布差项应用一致有界假设 $\sup_h \Vert g_R(\theta, h) \Vert \le M$ 与全变差距离定义 $\operatorname{TV}(d, \nu) = \frac{1}{2}\sum_h |d(h) - \nu(h)|$：

$$\left\Vert \mathbb{E}_{d_\theta}[g_R] - \mathbb{E}_\nu[g_R] \right\Vert \le \sum_h |d_\theta(h) - \nu(h)|\, \Vert g_R(\theta, h) \Vert \le 2M\,\operatorname{TV}(d_\theta, \nu).$$

结合三角不等式与 Jensen 不等式，取 $\theta = \theta_F^\star$（利用驻点条件 $\nabla F_\nu(\theta_F^\star) = 0$）即得 $\delta$ 上界；取任意有限步终点 $\theta = \theta_K$ 即得含 $\Vert \nabla F_\nu(\theta_K) \Vert$ 的有限步迁移误差界。

需要显式指出：Proposition 3 要求在连接离线解与在线不动点的区域内满足两点强单调性。该条件与 (A3) 的固定点收缩假设作用不同，二者不能在缺少额外光滑性及步长条件时直接互换，亦不可用于循环证明 (A3)。$\square$

---

### A.4 在线生成误差与对称轨迹界（Proposition 4）

**Proposition 4 的证明**：在相同 prompt 分布 $\mathcal{D}$、相同停止规则、固定最大长度 $H$ 与适当绝对连续性条件下，引入占位吸收符号 $\bot$：一旦模型在前序步骤生成了停止符 $\mathrm{EOS}$，此后所有步 $t \le H$ 下教师与学生均以概率 $1$ 转移至 $\bot$。在此吸收态扩展下，所有完整生成轨迹 $\tau = (x, y_1, \dots, y_H)$ 具有统一长度 $H$，且吸收步的局部 KL 恒为零。记**无截断（`top_p = 1.0`）**解码下教师与学生在完整轨迹上的联合概率测度分别为 $Q_H$ 与 $P_{\theta, H}$，在位置 $t$ 处的前缀边际分布分别为 $d_{q, t}$ 与 $d_{\theta, t}$（若采用 `top_p = 0.95` 截断解码，截断改变实际支撑，须将条件分布替换为对应截断后策略才能应用链式法则）。

根据概率乘积法则 $P_{\theta, H}(x, y_{1:H}) = \mathcal{D}(x)\prod_{t=1}^H p_\theta(y_t \mid x, y_{<t})$ 与 $Q_H(x, y_{1:H}) = \mathcal{D}(x)\prod_{t=1}^H q(y_t \mid x, y_{<t})$，按 KL 散度链式法则直接展开：

$$ \begin{aligned}
D_{\mathrm{KL}}(P_{\theta, H} \Vert Q_H) &= \mathbb{E}_{(x, y_{1:H}) \sim P_{\theta, H}}\!\left[\sum_{t=1}^H \log \frac{p_\theta(y_t \mid x, y_{<t})}{q(y_t \mid x, y_{<t})}\right] \\
&= \sum_{t=1}^H \mathbb{E}_{h_t \sim d_{\theta, t}}\!\left[\mathbb{E}_{y_t \sim p_\theta(\cdot \mid h_t)} \log \frac{p_\theta(y_t \mid h_t)}{q(y_t \mid h_t)}\right] = \sum_{t=1}^H \mathbb{E}_{h_t \sim d_{\theta, t}}\!\left[\ell_R(\theta; h_t)\right] = H R_{\mathrm{cur}}(\theta).
\end{aligned}$$

对任意取值在 $[0, 1]$ 的有界生成评估指标 $f(\tau) \in [0, 1]$（如“是否正确回答且自然停止”、“是否触发复读事件”等指示函数），由全变差距离的变分刻画 $\operatorname{TV}(P, Q) = \sup_{f: \mathcal{T} \to [0, 1]} |\mathbb{E}_P[f] - \mathbb{E}_Q[f]|$ 与经典 Pinsker 不等式 $\operatorname{TV}(P, Q) \le \sqrt{\frac{1}{2} D_{\mathrm{KL}}(P \Vert Q)}$ 得：

$$\left| \mathbb{E}_{P_\theta}[f] - \mathbb{E}_Q[f] \right| \le \operatorname{TV}(P_{\theta, H}, Q_H) \le \sqrt{\frac{1}{2}\,D_{\mathrm{KL}}(P_{\theta, H} \Vert Q_H)} = \sqrt{\frac{H}{2}\, R_{\mathrm{cur}}(\theta)}.$$

**对称前向 KL 界、定量尺度与覆盖假说**：完全对称地交换 $P_{\theta, H}$ 与 $Q_H$，展开 $D_{\mathrm{KL}}(Q_H \Vert P_{\theta, H})$ 可得：

$$D_{\mathrm{KL}}(Q_H \Vert P_{\theta, H}) = \sum_{t=1}^H \mathbb{E}_{h_t \sim d_{q, t}}\!\left[\ell_F(\theta; h_t)\right] = H F_T(\theta).$$

由于全变差距离具有对称性（$\operatorname{TV}(P_{\theta, H}, Q_H) = \operatorname{TV}(Q_H, P_{\theta, H})$），对同一指标 $f \in [0, 1]$ 立刻有对称不等式：

$$\left| \mathbb{E}_{P_\theta}[f] - \mathbb{E}_Q[f] \right| \le \operatorname{TV}(Q_H, P_{\theta, H}) \le \sqrt{\frac{1}{2}\,D_{\mathrm{KL}}(Q_H \Vert P_{\theta, H})} = \sqrt{\frac{H}{2}\, F_T(\theta)}.$$

这表明在理想覆盖与无穷小误差极限（$F_T(\theta) \to 0$）下，纯离线教师全词表 FKL 本身亦能控制该轨迹界；在真实长序列 $H = 24,576$ 下，该界极为宽松（需 $R_{\mathrm{cur}} < 2/H \approx 8.14 \times 10^{-5}$ 才能使上界低于 $1$），因此主要作为定性一致性说明。当有限离线样本未能充分覆盖学生高频访问的错误前缀（如 $\nu(A) \ll d_{\theta_K}(A)$）时，刷新当前学生轨迹可能改善这些状态的监督覆盖；该机制是一项可检验假设，其实际净收益必须通过同起点分叉实验直接评估。$\square$

---

## 附录 B：等总算力核算、实验矩阵与统计规范

### B.1 主实验与机制消融完整矩阵

**Table 2（核心主判决矩阵 A–J，第一优先级聚焦 `Inst: Qwen3-1.7B ← Qwen3-4B-Instruct-2507`）**：Stage I 默认 `lr = 1e-5, B = 64, reuse = 1` 至由独立验证集锁定的步数 $K$（探索阶段基准为 `u960`；`H` 组为低步长短预热，探索阶段基准为 `1e-6, u160`）；Stage II 默认 `B = 256, reuse = 16, lr = 1e-6`，预注册 `u80, u160, u320, u640` 读出；所有 Stage I 终点天然作为 Offline-only 基线。B/E/F/J 从同一 Teacher Full-FKL 预热检查点分叉，D/G 从同一 $S_0$ Full-FKL 预热检查点分叉；I1/I2 与 B 共享初始学生权重、Teacher 轨迹、掩码及训练预算，分别采用不同 Stage I 监督目标独立训练，再接入相同的 Current Full-RKL 协议。

| 组别 | Stage I 配置 | Stage II 配置 | 关键对比与科学判决问题 | 优先级 |
| :---: | :--- | :--- | :--- | :---: |
| **A** | 无 | Current Full-RKL | 强 Cold 在线基准（`B vs A`：预热是否改善 OPD？） | P0 |
| **B** | Teacher Full-FKL | Current Full-RKL | **完整主方法** | P0 |
| **C** | Teacher SFT-CE | Current Full-RKL | 严格同轨迹/掩码（`B vs C`：Full-FKL 是否优于采样 CE？） | P0 |
| **D** | $S_0$ Full-FKL | Current Full-RKL | 轨迹来源（`B vs D`：Teacher 或 $S_0$ 更适合预热？） | P0 |
| **E** | Teacher Full-FKL | Teacher Full-FKL | 续训对照（`B vs E`：切换是否优于继续离线？） | P0 |
| **F** | Teacher Full-FKL | Teacher Full-RKL | 固定教师 RKL（`B vs F`：Current 分布的独立价值？） | P0 |
| **G** | $S_0$ Full-FKL | $S_0$ Full-RKL | 固定学生对照（`D vs G`：仅改访问分布，正面回应 Semi-OPD） | P0 |
| **H** | Teacher Full-FKL (`1e-6` 验证集锁定) | Current Full-RKL | 短程低步长起点（`B vs H`：大位移预热是否反超离线最优？） | P0 |
| **I1** | 二元停止损失 $\ell_{\mathrm{stop}}$ | Current Full-RKL | 停止概率剥离（`I1 vs A`：仅学停止概率的贡献） | P0 |
| **I2** | $\ell_{\mathrm{stop}} + s_q D_{\mathrm{KL}}(q_{\mathcal{E}}\Vert p_{\theta,\mathcal{E}})$ | Current Full-RKL | 多 EOS 内部分布补齐（`B vs I2`：内容监督对 `B` 的增量贡献） | P0 |
| **J** | Teacher Full-FKL | Current Full-FKL | Stage II 目标（`B vs J`：切回后 RKL 是否优于 FKL？） | P1 |

*固定来源续训（E/F/G）协议约定*：为消除歧义，E/F/G 的 Stage II 统一规定从同一固定来源（$T$ 或 $S_0$）**新采集独立批次轨迹**并匹配与 Stage II 在线组相同的每轨迹复用次数（`reuse = 16`），另增一组继续复用 Stage I 已消耗旧池的敏感性对照（以区分“继续离线”与“旧池耗尽”）；同时分别报告等更新步数、等训练 token 预算与等总算力对照，并在各对照中记录实际唯一 token 数与复用后的更新 token 数。除上述受控变体外，另补充 Simple-OPD[^simpleopd26] 与 Semi-OPD[^semi26] 原论文推荐配方的规范复现对照、保留与重置优化器状态消融（区分权重初始化与优化器重置效应）、`12` 格短程正交机制矩阵（`{Fixed S_0, Current} × {Full-FKL, Full-RKL} × {1e-6, 3e-6, 1e-5}`，统一 `reuse = 1` 起步并选关键四格补 `reuse = 16`），以及跨模型外部有效性验证（`Base` 压力测试、`Inst` 主判决与第二组独立后训练师生对）。

### B.2 多预算评测读数与总算力核算表

**Table 1（多模型多预算实测与成本核算表 + 已审计基线实测读数）**：准确率及比例统一保留一位小数，差值在舍入前计算；损失保留 3–4 位小数，熵比保留 2 位小数，`GPU-h` 按 `卡数 × wall-clock 小时` 保留 1–2 位小数并明确区分“有效训练路径步耗”与“含中断重跑/启动保存的 HQ 实测全耗时”。历史异构协议（如 `T80 → Online FKL`）不混入同协议主表。

| 模型与方法 | Math5 s8K ↑ | Math5 s24K ↑ | 4×24K ↑ *(pass@4)* | Shared 24K ↑ *(oracle)* | Natural Stop ↑ | Rep ↓ | GPU-h ↓ *(计费范围)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Base`：Cold Online RKL (`u320`)** | `0.8%` | `0.8%` | `2.1%` | `2.1%` | `0.8%` | `72.7%` | `36.26` *(有效在线步耗；HQ 全耗时 `36.90`)* |
| **`Base`：Cold Online RKL (`u640`)** | `0.9%` | `0.9%` | `2.5%` | `2.4%` | `0.9%` | `73.4%` | `73.76` *(有效在线步耗；HQ 全耗时 `75.06`)* |
| **`Base`：Offline Full-FKL (`u960`)** | `24.3%` | `25.4%` | `37.9%` | `34.6%` | `75.2%` | `19.5%` | `7.1` *(Stage I 训)* / `29.2` *(+P0)* |
| **`Base`：Teacher FKL → OPD (`u320`)** | `31.2%` | **`33.5%`** | `45.5%` | `41.2%` | `69.3%` | `20.6%` | `30.64` *(有效在线)* / `59.81` *(估算全成本)* |
| **`Base`：Teacher FKL → OPD (`u640`)** | `32.4%` | **`34.6%`** | `46.9%` | `41.8%` | `66.8%` | `20.7%` | `60.56` *(有效在线)* / `89.73` *(估算全成本)* |
| **`Inst`：初始学生 `u0`（离线报告基准）** | — | `36.8%` | — | — | `98.6%` | `1.2%` | `0.0` |
| **`Inst`：初始学生 `init`（历史 `cap-audit`）** | `29.7%` | `29.7%` | `43.8%` | `43.8%` | — | — | `0.0` |
| **`Inst`：Offline FKL (`1e-6 u160`)** | `37.3%` | `41.7%` | `58.8%` | `53.3%` | `92.5%` | `5.3%` | 待补核验 |
| **`Inst`：Offline FKL (`1e-5 u960`)** | `36.7%` | `38.7%` | `54.7%` | `50.1%` | `80.2%` | `15.1%` | `7.1` *(Stage I 训)* / `29.2` *(+P0)* |
| **`Inst`：Offline FKL (`1e-5 u1058`)** | `37.3%` | `39.2%` | `54.9%` | `49.5%` | `69.5%` | `22.5%` | `9.1` *(Stage I HQ)* / `31.2` *(+P0)* |
| **`Inst`：历史 Cold RKL (`u160`, R)** | `44.4%` | `48.5%` | `63.6%` | `59.5%` | `94.0%` | `5.6%` | 待补同轴 |
| **`Inst`：A–J 完整同协议矩阵** | *待补测* | *待补测* | *待补测* | *待补测* | *待补测* | *待补测* | *全成本核算* |

**总算力分项核算明细（8×H800 实测记录）**：

| 成本项 | Wall-clock (h) | GPU 数 | GPU-h | 计费与数据口径说明 |
| :--- | :---: | :---: | :---: | :--- |
| P0 离线轨迹生成（`67,676` 条 / `298.4M` tok） | `2.77` | `8` | `22.1` | 主结果单次全额计费；$M$ 次复用时附录另报 $22.1/M$ |
| Stage I `Base` 离线预热（`u960` 训 / `u1058` HQ） | `0.88` / `1.06` | `8` | `7.07` / `8.50` | 含冻结 4B 教师前向；FSDP2 `27.1 GiB`、`86.3k tok/s` |
| Stage I `Inst` 离线预热（`u960` 训 / `u1058` HQ） | `0.88` / `1.13` | `8` | `7.06` / `9.06` | `u960` 为 `metrics.jsonl` 步耗之和；`u1058` 为 HQ 实测全耗时 |
| Stage II `Base Cold` 在线（`u320` / `u640` 累计） | `4.53` / `9.22` | `8` | `36.26` / `73.76` | 按 `perf/timing/outer_step_seconds` 统一统计有效步耗（HQ 含启动/保存全耗时为 `36.90 / 75.06`）；训练 rollout 均长 `9,512 / 9,886` tok，其中 rollout 管线 `13.23 / 26.42`、教师前向 `0.56 / 1.17`、参数更新 `22.24 / 45.69 GPU-h` |
| Stage II `Base Warm` 在线（`u320` / `u640` 累计） | `3.83` / `7.57` | `8` | `30.64` / `60.56` | 补计 `outer 1–10`（`15.50`）+ 续训 `11–20`（`15.14`）+ `21–40`（`29.91`）；加 P0（`22.1`）与 Stage I（`7.07`）估算全成本为 `59.81 / 89.73 GPU-h`。训练 rollout 均长较 Cold 更短（`7,712 / 7,652` vs `9,512 / 9,886` tok），节省主要来自参数更新（`17.01 / 33.42` vs `22.24 / 45.69 GPU-h`）与教师前向（`0.45 / 0.88` vs `0.56 / 1.17 GPU-h`），rollout 管线耗时相近（`12.97 / 25.77` vs `13.23 / 26.42 GPU-h`）。仅计有效路径步耗，未计中断重跑（首轮被覆盖 `outer 11–17` 为 `10.73 GPU-h`）及启动/保存等 HQ 调度开销 |

*注*：完整总成本报告还将同步补充各运行对应的 FLOPs 账本（包含 Offline rollout tokens、Online rollout tokens、Teacher forward tokens 与唯一/复用 Student 训练 tokens），并分别对齐等在线更新步数、等总 FLOPs 与等 GPU-h 三个比较坐标轴。在多预算保留评测中，`s8K` 与 `s24K` 统一采用 `T = 1.0, top_p = 0.95, cap = 24,576`，`MATH-500` 每题 `4` 答、`AMC23 / AIME24 / AIME25 / AIME26` 各 `32` 答，复读检测参数固定为 `min_pattern = 16, max_pattern = 128, min_count = 8`。

### B.3 统计检验与确认性实验规范

**统计推断与预注册规范**：
1. **多种子覆盖**：主方法（B）与核心比较臂（A, C, D, E, F, G, H 及停机消融 I1/I2）均运行至少 `3` 个独立训练随机种子，同时刻画跨训练种子方差与评测题目采样不确定性（分层不确定性）。
2. **分层聚类重采样与多重比较控制**：同题配对比较采用按数据集分层、按题聚类（problem-clustered）的 bootstrap 重采样构造置信区间，严禁把同一道题的 `4` 次或 `32` 次采样当作独立样本；跨多预算与多检查点的检验预先指定主比较对象、主预算（`s24K`）与显著性水平（$\alpha = 0.05$），并辅以 Holm–Bonferroni 或同时置信带控制族错误率。若涉及“等效性”判断，需预先指定等效边界（如 $|\Delta| < 1.0\text{ pp}$），不以差异不显著直接推断等效。
3. **验证集锁定、盲测隔离与删失规则**：本文第 4.2 节中已查看的 Math5 结果明确标记为探索性分析；确认性主实验的预热步数 $K$、学习率与阶段二检查点选择均由独立验证集根据预注册规则锁定，并在未查看的独立测试面板上执行最终盲测。命中加速比 $\mathrm{Speedup}(a)$ 报告基于聚类重采样的置信区间，预算内未命中目标者按右删失处理。

---

## 参考文献

> *注*：以下为正文与附录直接引用的 `25` 篇核心参考文献（已核对题名与作者信息）；完整版本将进一步扩充领域文献覆盖。

[^gkd24]: Agarwal, Vieillard, Zhou, Stanczyk, Ramos, Geist, Bachem. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD). ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)
[^minillm24]: Gu, Dong, Wei, Huang. MiniLLM: Knowledge Distillation of Large Language Models. ICLR 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)
[^distillm24]: Ko, Kim, Chen, Yun. DistiLLM: Towards Streamlined Distillation for Large Language Models. ICML 2024. [arXiv:2402.03898](https://arxiv.org/abs/2402.03898)
[^simpleopd26]: Liu et al. Simple-OPD: Demystifying Warm-up for On-policy Distillation. arXiv 2026. [arXiv:2608.06802](https://arxiv.org/abs/2608.06802)
[^semi26]: Zhao et al. When Do We Need On-Policy Distillation? Distilling on Offline Student Rollouts Is Often Better (Semi-OPD). arXiv 2026. [arXiv:2610.11291](https://arxiv.org/abs/2610.11291)
[^cui26]: Cui, Yan, Luo et al. Gains and Collapse in On-Policy Distillation: A Reinforcement Learning Perspective. arXiv 2026. [arXiv:2610.03185](https://arxiv.org/abs/2610.03185)
[^zhu26]: Zhu, Ye, Lu et al. The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes. arXiv 2026. [arXiv:2605.11182](https://arxiv.org/abs/2605.11182)
[^whyopd26]: Zhao, Zhao et al. Why On-Policy Distillation Sometimes Fails: Vanishing Learning Signals. arXiv 2026. [arXiv:2610.11247](https://arxiv.org/abs/2610.11247)
[^geomopd26]: Shen et al. On the Geometry of On-Policy Distillation. arXiv 2026. [arXiv:2606.07082](https://arxiv.org/abs/2606.07082)
[^ropd26b]: Hu et al. Teaching a Moving Student (R-OPD). arXiv 2026. [arXiv:2609.25048](https://arxiv.org/abs/2609.25048)
[^perdomo20]: Perdomo, Zrnic, Mendler-Dünner, Hardt. Performative Prediction. ICML 2020. [arXiv:2002.06673](https://arxiv.org/abs/2002.06673)
[^drusvyatskiy23]: Drusvyatskiy, Xiao. Stochastic Optimization with Decision-Dependent Distributions. Mathematics of Operations Research, 2023. [arXiv:2011.11173](https://arxiv.org/abs/2011.11173)
[^mendler20]: Mendler-Dünner, Perdomo, Zrnic, Hardt. Stochastic Optimization for Performative Prediction. NeurIPS 2020. [arXiv:2006.06887](https://arxiv.org/abs/2006.06887)
[^decouple26]: Zhao et al. Decoupling KL and Trajectories. arXiv 2026. [arXiv:2605.16826](https://arxiv.org/abs/2605.16826)
[^states26]: Nie. Post-Training is About States, Not Tokens: A State Distribution View of SFT, RL, and On-Policy Distillation. arXiv 2026. [arXiv:2605.22731](https://arxiv.org/abs/2605.22731)
[^reach26]: Jing et al. Not All Teachers Are Reachable: A Statistical Manifold View of OPD. arXiv 2026. [arXiv:2612.11322](https://arxiv.org/abs/2612.11322)
[^mccandlish18]: McCandlish, Kaplan, Amodei, OpenAI Dota Team. An Empirical Model of Large-Batch Training. arXiv 2018. [arXiv:1812.06162](https://arxiv.org/abs/1812.06162)
[^bansal26]: Bansal, Mohri, Abreu, Alvarez-Melis, Kakade. Critical Batch Size for LLM Policy Optimization. arXiv 2026. [arXiv:2612.07110](https://arxiv.org/abs/2612.07110)
[^eopd26]: Jin et al. Entropy-Aware On-Policy Distillation of Language Models (EOPD). ICML 2026. [arXiv:2603.07079](https://arxiv.org/abs/2603.07079)
[^topd26]: Xie et al. Trust Region Policy Distillation (TOP-D). arXiv 2026. [arXiv:2607.04751](https://arxiv.org/abs/2607.04751)
[^eos26]: Yang et al. When EOS Tokens Disagree. arXiv 2026. [arXiv:2609.20511](https://arxiv.org/abs/2609.20511)
[^stable26]: Luo, Chuang, Wang, Xu, Han, Zhang, Braverman. Demystifying OPD: Length Inflation and Stabilization Strategies for Large Language Models (Stable-OPD). arXiv 2026. [arXiv:2604.08527](https://arxiv.org/abs/2604.08527)
[^crater26]: Jiang, Fang, Yu. Right, Wrong, or Unfinished: A Competing Risks Framework for Language-Model Reasoning under Token Budgets (CRATER). arXiv 2026. [arXiv:2611.05860](https://arxiv.org/abs/2611.05860)
[^cross26]: Yang. When Pass@k Crossovers Are Real—and Why. arXiv 2026. [arXiv:2609.22547](https://arxiv.org/abs/2609.22547)
[^ross11]: Ross, Gordon, Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger). AISTATS 2011. [arXiv:1011.0686](https://arxiv.org/abs/1011.0686)
$$
