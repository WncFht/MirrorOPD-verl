# LLM 蒸馏中的 KL 方向、$f$-散度族与在线策略蒸馏损失变体文献综述

更新日期：2026-12-10。本文系统梳理 2023—2026 年大语言模型知识蒸馏（Knowledge Distillation, KD）与在线策略蒸馏（On-Policy Distillation, OPD）中围绕 **前向 KL（Forward KL, FKL）**、**反向 KL（Reverse KL, RKL）**、**广义 $f$-散度族** 及 **EOPD、TOP-D、TrOPD、DrOPD 等现代 OPD 损失变体** 的理论推导与实证结论，重点回答三个核心问题：① 文献如何比较 FKL、RKL 与其他 $f$-散度？② 哪些权威论文明确得出过“FKL 优于 RKL”的结论，其成立条件是什么？③ 综合梯度几何、高复用稳定性与实证表现，哪类损失函数最优？

---

## 1. 统一数学框架：轨迹分布与逐位置散度的正交解耦

设输入问题为 $x$，给定前缀 $s = (x, y_{<t})$，冻结教师在全词表 $\mathcal{V}$ 上的条件分布为 $q(\cdot \mid s)$，当前学生在 logits $z \in \mathbb{R}^{|\mathcal{V}|}$ 下的 softmax 分布为 $p_\theta(\cdot \mid s)$，当前 rollout 轮次起点（outer 边界）冻结的行为策略分布为 $a(\cdot \mid s)$。

早期生成式蒸馏文献常将“离策略（off-policy）固定数据”等同于 FKL，将“在线策略（on-policy）学生采样”等同于 RKL。_GKD_[^gkd24]、_Decoupling KL and Trajectories_[^decouple26]、_Distillation Dynamics_[^distill-dyn26] 与 _Understanding Off- vs On-Policy Distillation_[^off-on26] 证明，蒸馏目标必须沿两个正交轴拆解：

$$\mathcal{L}(\theta) = \mathbb{E}_{s \sim \mu_{\text{traj}}} \Big[ \mathcal{D}_{\text{tok}}\!\big(q(\cdot \mid s),\; p_\theta(\cdot \mid s);\; a(\cdot \mid s)\big) \Big].$$

其中第一轴是**前缀访问分布 $\mu_{\text{traj}}$**（教师/SFT 数据、学生自身 rollout、师生混合前缀或退火引导前缀），第二轴是**给定前缀上的逐位置散度 $\mathcal{D}_{\text{tok}}$**。当对采样轨迹施加 stop-gradient（即冻结前缀的条件半梯度 OPD，如 GKD[^gkd24]、EOPD[^eopd26] 与本仓全词表 OPD）时，逐位置 logit 梯度 $d_v = \partial \mathcal{D}_{\text{tok}} / \partial z_v$ 完全决定了单步更新对五类典型词表位置——已对齐位 `G0`、教师低熵但学生猜错位 `G1`、同首选置信度失配位 `G2`、教师高熵多峰分叉位 `G3`、学生独占假分支 `G4` 以及长尾缺席词 `Tail`——的施力方向与幅度。

```mermaid
flowchart TD
    Root["LLM 蒸馏损失设计空间<br/>E_{s ~ μ_traj} [ D_tok(q, p_θ ; a) ]"] --> F1["一、基础 KL 与对称/偏斜 f-散度族<br/>FKL / RKL / GKD (JSD_β) / f-Distill (TVD)<br/>DistiLLM & DistiLLM-2 (Skew KL) / ABKD (α-β)"]
    Root --> F2["二、不确定度与分歧条件路由族<br/>EOPD (教师熵 H(q)>τ 叠 FKL)<br/>DrOPD (JSD 路由) / AOPD / SEAD / ToDi"]
    Root --> F3["三、近端信任域与中间目标重构族<br/>TOP-D (概率插值近端教师 + PPO reuse)<br/>TrOPD / Veto / TAID / RProx-FKL / 概率预算投影"]
    Root --> F4["四、熵解耦、有界代理与稀疏尾桶族<br/>AED / IDA-OPD / BinaryOPD<br/>TA-OPD / ReTaCo / ResOPD"]
```

---

## 2. FKL、RKL 与 $f$-散度族的梯度几何对比

对任意可微凸生成函数 $f:(0,\infty)\to\mathbb{R}$（满足 $f(1)=0$），条件 $f$-散度定义为 $D_f(q \Vert p) = \sum_{v \in \mathcal{V}} p_v f(q_v / p_v)$。下表给出蒸馏文献中最核心的六类散度在学生 logits $z_v$ 上的精确梯度及其在两类极端失配区——**学生盲区漏模（$q_v \gg 0,\ p_v \to 0^+$）**与**学生幻觉假峰（$q_v \to 0^+,\ p_v \gg 0$）**——的渐近行为：

| 散度名称与代表文献                                                          | 逐位置目标 $\mathcal{D}_{\text{tok}}(q, p)$                                                                                                 | 对学生 logit $z_v$ 的精确梯度 $\partial \mathcal{D}/\partial z_v$                                                       | 学生盲区漏模（$q_v \gg 0,\ p_v \to 0^+$）                                                                                | 学生幻觉假峰（$q_v \to 0^+,\ p_v \gg 0$）                                  |
| :-------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------- |
| **Forward KL (FKL)**<br>SeqKD[^kim16] / GKD[^gkd24]                         | $\mathrm{KL}(q \Vert p) = \sum_v q_v \log \frac{q_v}{p_v}$                                                                                  | $p_v - q_v$                                                                                                             | **恒定强拉力 $-q_v$**<br>（不随 $p_v\to 0$ 消失，零回避）                                                                | 有界正推力 $+p_v$<br>（抑制假峰温和，整体 $\ell_1 \le 2$）                 |
| **Reverse KL (RKL)**<br>MiniLLM[^minillm24] / 标准 OPD                      | $\mathrm{KL}(p \Vert q) = \sum_v p_v \log \frac{p_v}{q_v}$                                                                                  | $p_v \!\left(\log \frac{p_v}{q_v} - \mathrm{KL}(p \Vert q)\right)$                                                      | **梯度消失 $O(p_v \log p_v) \to 0$**<br>（拉不起学生零概率盲区）                                                         | **对数比尖峰 $p_v \log(p_v/q_v) \gg 1$**<br>（强力清零，但错前缀易爆梯度） |
| **广义 JSD ($\mathrm{JSD}_\beta$)**<br>GKD[^gkd24] / f-Distill[^fdistill23] | $\beta\,\mathrm{KL}(q \Vert m_\beta) + (1-\beta)\mathrm{KL}(p \Vert m_\beta)$，$m_\beta = \beta q + (1-\beta)p$                             | $(1-\beta)p_v \!\left(\log\frac{p_v}{m_{\beta,v}} - \mathrm{KL}(p\Vert m_\beta)\right)$                                 | 当 $\beta \to 1$ 退化为 $(1-\beta)(p_v-q_v)$，恢复非零拉力；固定 $\beta<1$ 时在 $p_v\to 0$ 仍受 $p_v\log(1/\beta)$ 衰减  | 对数比被上界 $\log\frac{1}{1-\beta}$ 截断，消除 RKL 无界尖峰               |
| **Skew KL / Skew RKL**<br>DistiLLM[^distillm24] / DistiLLM-2[^distillm2-25] | $\mathrm{SKL}_\alpha = \mathrm{KL}(q \Vert \alpha q + (1-\alpha)p)$<br>$\mathrm{SRKL}_\alpha = \mathrm{KL}(p \Vert (1-\alpha)q + \alpha p)$ | $\mathrm{SKL}_\alpha$ 在分母掺入 $\alpha q$ 阻尼极小 $p_v$；$\mathrm{SRKL}_\alpha$ 在分母掺入 $\alpha p$ 截断极小 $q_v$ | $\mathrm{SKL}_\alpha$ 保留 $-\frac{1-\alpha}{\alpha}q_v$ 量级有界漏模拉力                                                | $\mathrm{SRKL}_\alpha$ 将最大对数比严格限制在 $\log(1/\alpha)$ 以内        |
| **$\alpha$-$\beta$ 散度**<br>ABKD[^abkd25]                                  | $D^{(\alpha,\beta)}(q \Vert p)$，涵盖 FKL $(1,0)$、RKL $(0,1)$、Hellinger $(0.5,0.5)$                                                       | 正比于 $p_v \!\left(\sum_u q_u^\alpha p_u^{\beta} - q_v^\alpha p_v^{\beta-1}\right)$                                    | 仅当 $\beta \le 0$（含 FKL）在 $p_v \to 0$ 保持非零拉力；Hellinger/Bhattacharyya ($\beta=0.5$) 按 $\sqrt{p_v}\to 0$ 衰减 | $\alpha > 0$ 时自动把 $q_v \to 0$ 处的奇异对数比压为零或常数               |
| **总变差距离 (TVD)**<br>f-Distill[^fdistill23]                              | $\frac{1}{2}\sum_v \lvert p_v - q_v \rvert$                                                                                                 | $\frac{1}{2} p_v \!\left(\operatorname{sign}(p_v - q_v) - \sum_u p_u \operatorname{sign}(p_u - q_u)\right)$             | 梯度随 $p_v \to 0$ 线性归零（无漏模拉起力）                                                                              | 有界阶跃惩罚 $\le p_v$，对概率幅度变化不敏感                               |

从上表可以直接读出离散大词表蒸馏的一条底层定理：**在所有可微 $f$-散度中，凡要在学生当前赋予极低概率的盲区分支（$p_v \approx 0,\ q_v \gg 0$）上产生不随 $p_v \to 0$ 消失的 logit 拉力，目标函数必须包含 FKL 型线性交叉熵分量（$\beta \le 0$ 或目标分布线性混合 $\ge c \cdot q_v$）**。无论是纯 RKL、TVD，还是对称的 Hellinger / Bhattacharyya 散度（$\beta = 0.5$，梯度带 $\sqrt{p_v q_v}$ 因子），一旦学生初始策略对某条推理技巧的概率 $p_v \approx 10^{-5}$，其盲区恢复梯度都会坍缩数个数量级。

---

## 3. 文献中 FKL 与 RKL 的胜负演变：有哪些论文证明了“FKL 比 RKL 更好”？

围绕“LLM 蒸馏究竟该用 FKL 还是 RKL”，过去四年的文献经历了清晰的**三阶段认知反转**。早期“RKL 全面优于 FKL”的印象主要源于把“on-policy 采样消除暴露偏差”的功劳误算在了 RKL 头上；一旦固定采样轨迹或进入多步推理场景，**已有多篇顶会与理论工作明确报告了 FKL 优于（或早中期显著优于）RKL 的结论**。

### 3.1 第一阶段（2023—2024 初）：早期“RKL 占优”叙事及其混杂变量

- **MiniLLM**[^minillm24]（Gu et al., ICLR 2024）指出，在开放式文本生成与指令问答（Dolly、Self-Instruct）中，离线 SFT（FKL）会迫使容量受限的小学生模型去覆盖教师分布的所有低概率尾部（mass-covering），从而向零质量过渡区分配概率、引发幻觉；改用序列级在线 RKL（配合策略梯度、当前步全词表期望与 teacher-mixed 采样）能聚焦教师主峰（mode-seeking），提升生成精确度与长文本评估胜率。
- **f-Distill**[^fdistill23]（Wen et al., ACL 2023）对比序列级 FKL、RKL、JSD 与 TVD 后指出，FKL 存在模式平均（mode-averaging），而纯 RKL 同样存在严重的模式坍缩（mode-collapse，丢失多解多样性），因此在机器翻译和摘要上对称散度（TVD / JSD）整体优于单侧 FKL 或单侧 RKL。

这一阶段的比较大多将 **离线教师前缀 + FKL** 与 **在线学生前缀 + RKL** 捆绑对比，并未回答“同样在 on-policy 学生轨迹上，FKL 与 RKL 谁更强”。

### 3.2 第二阶段（2024—2025）：受控对照推翻“RKL 普适最优”，明确给出 FKL 赢过 RKL 的四类证据

当后续研究把采样分布与散度方向拆开后，文献在四类场景下明确给出了 **FKL 优于纯 RKL（或必须以 FKL 为主干）** 的实证与理论结果：

1. **多步数学推理与低熵确定性映射（GKD[^gkd24], Agarwal et al., ICLR 2024）**：
   _GKD_ 首次在统一 on-policy 采样比例 $\lambda=1$ 下正面对照了 FKL、RKL 与 $\mathrm{JSD}(\beta)$。实验表明散度优劣高度依赖任务模态结构：在高度发散的抽象摘要（XSum）上 RKL 与 $\mathrm{JSD}(0.9)$ 占优；但在 **GSM8K 数学推理与 WMT 机器翻译上，On-Policy FKL 及偏向 FKL 的广义 JSD 追平乃至反超纯 RKL**。原因在于数学推导存在多条合法中间变形，纯 RKL 的零强制（zero-forcing）特性过早剪断次优合法路径，使学生陷入窄局部解。
2. **有限步训练下的头部主模式对齐与长链生成（AKL[^akl24], Wu et al., COLING 2025）**：
   _Rethinking Kullback-Leibler Divergence in Knowledge Distillation for Large Language Models_[^akl24] 从理论与 LLaMA 系列实证上指出，在大词表有限轮次蒸馏中，传统连续高斯混合玩具图上的“FKL 求均值 vs RKL 寻单峰”并不直接成立，两者的真实差异体现在词频谱系的时间先后上：**FKL 的梯度 $p_v - q_v$ 按教师绝对概率差施力，在训练早中期优先高速对齐高频头部主模式（Head tokens）与推理结构框架；而 RKL 的梯度含 $\log(p_v/q_v)$，在早期把大量梯度预算消耗在压制低概率长尾词（Tail tokens）上**。该文实验显示，在长链生成与复杂知识迁移基准上，纯 FKL 在主干能力对齐速度与多样性上优于纯 RKL，而动态组合两者的 AKL 进一步超越单侧散度。
3. **吸收大容量教师的暗知识与对比协同（Revisiting KD[^revisiting24], Zhong et al., ACL 2024；DistiLLM-2[^distillm2-25], Ko et al., ICML 2025）**：
   _Revisiting KD_[^revisiting24] 将 token 级 FKL 拆解为目标词蒸馏（TKD）与非目标词多样性蒸馏（DKD），证明大容量教师的核心增益恰恰藏在非首选候选的相对概率结构中，纯 mode-seeking 目标会抹除这层多样性信号。_DistiLLM-2_[^distillm2-25]（ICML 2025）进一步发现，对高质量教师轨迹使用 **Skew FKL（质量覆盖、抬升完整推理支撑集）** 并仅对学生自生成错误轨迹使用 **Skew RKL（质量收缩、压低幻觉）** 的非对称组合，在数学、代码与指令遵循上全面击败全用 RKL 的 _MiniLLM_ / _GKD-RKL_ 与 _DistiLLM-1_。
4. **弱到强泛化与防模式坍缩理论（Weak-to-Strong RKL vs FKL[^w2s25]；KL-Regularized RL Mode Collapse[^kl-collapse25]）**：
   _Revisiting Weak-to-Strong Generalization: Reverse KL vs. Forward KL_[^w2s25] 与 _KL-Regularized RL is Designed to Mode Collapse_[^kl-collapse25] 从统计决策角度证明，RKL 目标在多峰目标分布上具有内生的模式丢弃偏置（mode-dropping bias），在需要多路径采样覆盖率（`Pass@k`）或跨分布鲁棒性的任务上，FKL 的最小最大风险界与支撑集保持能力严格优于 RKL。

### 3.3 第三阶段（2026）：OPD 动力学与收敛界理论彻底闭合“为何 FKL 破平台、又为何后期起重复”

2026 年针对全词表与采样 OPD 的四组理论工作，把本仓库实测到的现象（`FKL @ u80/u160` 在 `Math5 n=32` 上以 `49.13% / 50.20%`、`0.00% Cap` 显著击败 `RKL` 的 `47.65% / 48.63%`，但后期重复率升至 `8.07%`）从数学机理上彻底讲透：

- **RKL 的大差距梯度消失定理与统计下界**：_Which Tokens, in What Order, and How Fast?_[^which-tok26]（2026）严格证明，即使师生分布之间的散度很大，只要学生在教师高概率词上的当前概率 $p_v$ 极小，**RKL 的梯度便会发生消失（vanishing gradient under large divergence）**，导致训练停滞在高残差平台；_Reverse-KL Policy Distillation: Statistical Guarantees and Limits_[^rkl-lim26]（2026）同样给出极小极大下界，证明在线 RKL 因受限于学生当前采样支撑集而无法观测教师未覆盖分支，存在固有样本效率瓶颈。
- **FKL 对前缀分布的鲁棒性与熵控制律**：_Distillation Dynamics_[^distill-dyn26]（2026）在 Llama-3 与 Qwen2.5 上对“采样策略 × KL 方向 × 学习率”做正交全因子实验后得出三条硬结论：① **FKL 对前缀来源高度鲁棒**，无论在 off-policy 还是 on-policy rollout 上都能稳定高效对齐能力；而 RKL 极度依赖 on-policy 前缀，一旦存在复用陈旧度或跨批分布偏移就容易失稳；② **遗忘主要由过大学习率与步长位移驱动，而非 on-policy 本身天然防遗忘**；③ _Divergence Controls Entropy_[^div-ent26]（2026）进一步证明，**决定蒸馏后学生输出熵的是散度方向而非采样方式**——FKL 天然抬升学生熵（算数平均聚合），RKL 天然压缩学生熵（几何平均聚合）。
- **无约束纯 FKL 的唯一软肋——错前缀误差传播与后期熵过冲**：_ErrOPD_[^erropd26]（2026）与 _SPOD_[^spod26]（2026）指出，当学生在长链推理中途走入错误前缀（off-manifold states）或教师自身给出高熵噪声分布时，无约束 FKL 会强迫学生在所有位置做全词表概率铺平，经共享骨干与输出头耦合后损伤原本已对齐的低熵确定位（即本仓解剖出的 `full-fkl u032` `G0` 比例从 `66.7%` 跌至 `52.9%` 及后期 `lm_head` 位移膨胀、重复率上升）。

---

## 4. 现代 OPD 损失变体全景分类与优劣审计（EOPD、TOP-D、TrOPD、DrOPD 等）

为克服“纯 RKL 盲区锁死/熵坍缩”与“纯 FKL 错前缀熵膨胀”的两难，2025—2026 年的 OPD 损失变体演化出四条技术路线。

### 4.1 路线一：位置与词表分歧条件路由族（EOPD、DrOPD、AOPD、SEAD、ToDi）

核心思想是在保留 RKL 锐化底座的同时，仅在“需要模式覆盖”的位置或词表坐标上注入 FKL：

1. **EOPD (Entropy-Aware OPD)**[^eopd26]（Jin et al., ICML 2026, `arXiv:2603.07079`）：
   $$\mathcal{L}_t^{\mathrm{EOPD}} = \mathcal{L}_t^{\mathrm{RKL}} + \alpha\,\mathbf{1}\!\left[H(q_t) > \tau\right]\mathcal{L}_t^{\mathrm{FKL}}.$$
    - **机制与实证**：当教师条件熵 $H(q_t) > \tau$（原版采样实现取 $\tau=0.8$、Top-16 重归一 FKL；本仓全词表精确版取 $\tau=0.5$ 全词表 FKL）时，判定该步为多解法推理分叉点（`G3`），叠加 FKL 拉住多分支覆盖。原论文在 `Qwen3-8B → 0.6B/1.7B/4B-Base` 六项数学基准上 `Avg@8 / Pass@8` 提升 `+0.99 ~ +1.80 pp` / `+1.37 ~ +5.05 pp`；本仓同超参实测中，`EOPD` 在 `u80 Math5 n=32` 赢纯 `RKL` **`+1.33 ± 1.24 pp`**（`48.98% vs 47.65%`），在 `u320 Math3` 反超纯 `FKL` **`+1.28 pp`**（`66.63% vs 65.35%`）。
    - **结构性缺陷**：门控只看教师单侧熵 $H(q_t)$，完全看不到学生 $p_\theta$。当教师极其确信某步关键变形（$H(q_t) \approx 0$）而学生完全不会（$p_{\theta,v^*} \approx 10^{-4}$，即本仓占 `30.7%` 残余 RKL 的 **`G1` 尖锐猜错位**）时，EOPD 退化回纯 RKL，陷入梯度消失盲区；反之当高熵位长程无锚累加 FKL 时，后期重复率仍会升至 `12.18%`。
2. **DrOPD（Divergence-Routed OPD）**[^dropd26]（Peng et al., `arXiv:2610.19572`）与 **SEAD**[^sead26]（`arXiv:2606.28562`）：
   _DrOPD_ 将路由条件从单侧教师熵改为**师生联合 Jensen-Shannon 散度** $\mathbf{1}[\mathrm{JSD}(q_t \Vert p_{\theta,t}) > \tau]$，直接捕获了“教师低熵但学生漏模（高 JSD）”的 `G1` 位置，在六项数学基准上一致优于 OPD 与 EOPD。_SEAD_ 则联合师生双侧熵做能力分区课程退火。
3. **AOPD**[^aopd26]（Jia et al., `arXiv:2605.06387`）与 **ToDi**[^todi25]（EMNLP 2025, `arXiv:2505.16297`）：
   _AOPD_ 按采样 token 的优势符号路由（正优势强化利用，负优势切教师支持集 FKL 模仿），`Pass@4` 较 EOPD 提升 `+1.30 pp`，但 `Pass@1` 仅 `+0.42 pp`。_ToDi_ 则深入到**词表坐标级**按师生概率比自适应插值 FKL 与 RKL，避免整行一刀切硬阈值。

### 4.2 路线二：近端信任域与中间教师重构族（TOP-D、TrOPD、Veto、TAID、RProx）

核心思想是不靠启发式硬阈值拼接两套损失，而是**在当前旧学生策略 $a$ 的信任域邻域内构造平滑的近端教师目标（Proximal Teacher）**，从源头同时限制单轮分布跳变、消除对数比爆炸并保留非零漏模拉力：

1. **TOP-D (Trust Region Policy Distillation)**[^topd26]（Xie et al., `arXiv:2607.04751`）：
   $$m_t = (1 - \eta) a_t + \eta q_t, \qquad \tilde{r}(y_t) = \log \frac{m_t(y_t)}{a_t(y_t)} = \log\!\big(1 - \eta + \eta \tfrac{q_t(y_t)}{a_t(y_t)}\big).$$
    - **本质揭示——小 $\eta$ 下的“截断版 FKL”**：尽管 TOP-D 表面写作采样策略梯度或对近端教师的反向 KL $\frac{1}{\eta}\mathrm{KL}(p_\theta \Vert m_t)$，但对其步进信号积分得到的原空间目标函数为重标度广义 JSD $J_{1,\eta}(p; q) = \frac{\mathrm{JS}_\eta(p, q)}{\eta(1-\eta)}$：当 $\eta \to 1^-$ 时退化为纯 RKL $\mathrm{KL}(p \Vert q)$，而**当 $\eta \to 0^+$（官方取 $\eta = 0.1$ 靠近该端点）时严格收敛于纯 FKL $\mathrm{KL}(q \Vert p)$**！在锚点 $p_\theta = a_t$ 处展开 logit 梯度 $-\frac{a_v}{\eta}\log(1 + \eta(\frac{q_v}{a_v}-1))$ 可见：
        - **常规区与错尾区（$\eta q_v / a_v \ll 1$，含 $q_v \to 0$ 的学生假峰 `G4`）**：分母 $a_v$ 与外部权重 $a_v$ 一阶对消，梯度变成 $a_v - q_v$（例如 $q_v=0, \eta=0.1$ 时为 $+1.054 a_v \approx +a_v$），**100% 等价于 FKL**，彻底根除了纯 RKL 在 $q_v\to 0$ 处的对数比爆炸；
        - **极深盲区（$a_v \ll \eta q_v$，如 $q_v=0.5, a_v=10^{-5}$）的唯一差异**：对 $\frac{1}{\eta}\mathrm{KL}(p_\theta \Vert m_t)$ 求导时梯度退化为 $-\frac{a_v}{\eta}\log(\frac{\eta q_v}{a_v}) \to 0$（原版采样实现更采不到 $a_v=10^{-5}$ 的词），即在极深零概率盲区仍带软化的 RKL 衰减；而若将内层拟合方向翻转为前向交叉熵 $\frac{1}{\eta}\mathrm{KL}(m_t \Vert p_\theta)$，起点梯度则处处恒等于精确 FKL $a_v - q_v$，同时在 `reuse=16` 内层保留 $m_t = 0.9a_t + 0.1q_t$ 的近端弹簧刹车。
2. **TrOPD（Trust Region OPD）**[^tropd26]（Xing et al., `arXiv:2606.01249`）：
   在师生概率比落入可信区间时用 RKL，对离群（outlier）token 切为 Top-$k$ FKL，并叠加**退火的教师前缀引导**将学生拉回有效状态流形，在 `DeepSeek-1.5B` 与 `Qwen3-1.7B` 上较 EOPD 稳健提升 **`+2.63 ~ +2.87 pp`**（注意其增益同时包含损失信任域与前缀分布引导两部分）。
3. **Veto**[^veto26]（ACL Findings 2026, `arXiv:2601.07155`）与 **TAID**[^taid25]（ICLR 2025, `arXiv:2501.16937`）：
   _Veto_ 采用师生**几何乘积专家（Product-of-Experts）** $r_v \propto q_v^\alpha a_v^{1-\alpha}$ 充当共识滤波器——能强力屏蔽教师在错前缀上的孤立噪声，但致命代价是当学生完全漏模（$a_v \approx 0$）时乘积 $q_v^\alpha a_v^{1-\alpha} \approx 0$，**同样丧失了把新推理分支从零拉起的能力**。_TAID_ 则按训练进度让插值权重 $\eta_t$ 从近学生端自适应退火至近教师端，防止早期能力鸿沟引发表示坍缩。
4. **逆向近端锚定 FKL（`RProx-FKL`）与概率预算投影（本仓库理论线）**：
    - 本仓实测的 **`RProx-FKL`**（$\mathrm{KL}(q \Vert p_\theta) + \lambda_{\mathrm{prox}}\mathrm{KL}(p_\theta \Vert a)$）用对旧策略 $a$ 的 RKL 惩罚锁住 `reuse=16` 期间的熵膨胀，在 `u320` 拿下全场最高 `AIME25 (27.29%)` 与 `GPQA-D (24.87%)`。
    - 进一步地，污染邻域下的**精确概率预算投影** $r^* = \arg\min_{r \ge (1-b)a}\mathrm{KL}(q \Vert r) \implies r_v^* = \max\{(1-b)a_v, \lambda q_v\}$（单超参 $b=0.10$）无需任何熵阈值即可证明三条硬界：冻结点梯度总变差 $\|d\|_1 \le 2b$（压平 `G1` 尖峰 `9.5×`）、任意漏模分支保底目标质量 $r_v^* \ge b q_v$（保留非零 FKL 拉力）、每轮刷新 FKL 上界按 $(1-b)^k$ 指数收敛至真实教师 $q$。

### 4.3 路线三：熵解耦与非 KL 有界奖励族（AED、IDA-OPD、BinaryOPD）

1. **AED（Adaptive Entropy Distillation）**[^aed26]（Li et al., `arXiv:2608.14685`）：将 $\mathrm{KL}(p_\theta \Vert q) = H(p_\theta, q) - H(p_\theta)$ 拆成交叉熵项与学生自熵项并赋予动态相对权重，在 `Qwen3-4B → 0.6B` `MATH-500 Avg@8` 上较 EOPD 提升 `+7.15 pp`，但稳态不动点变为温度缩放后的教师 $q^{1/\tau_{\text{eff}}}$（改变了零散度驻点）。
2. **IDA-OPD**[^ida26]（`arXiv:2608.29846`）：通过一阶熵影响符号检测衰减导致学生熵收缩的更新步，在 8B 数学基准上令 `AIME24/25 Pass@16` 提升 `+2.5 / +4.1 pp`，但 **`AIME24 Pass@1` 反而下跌 `-2.3 pp`**——揭示了“人为托底高熵以换取大采样 `Pass@k`，会牺牲单次采样准确率 `Avg@k / Pass@1`”的硬权衡。
3. **BinaryOPD**[^binaryopd26]（`arXiv:2609.33791`）：
    - **本质揭示——全变差距离 `2·TV(p_θ, q)` 的精确采样策略梯度**：全变差距离 $\mathrm{TV}(p_\theta, q) = \frac{1}{2}\sum_{v \in \mathcal{V}} |p_\theta(v) - q(v)|$ 对应 $f$-散度生成元 $f_{\mathrm{TV}}(u) = \frac{1}{2}|u - 1|$，对 $\theta$ 求导立得：
      $$\nabla_\theta \big(-2\,\mathrm{TV}(p_\theta, q)\big) = -\sum_{v \in \mathcal{V}} \operatorname{sign}\!\big(p_\theta(v) - q(v)\big)\,\nabla_\theta p_\theta(v) = \mathbb{E}_{y \sim p_\theta}\!\Big[\underbrace{\operatorname{sign}\!\big(q(y) - p_\theta(y)\big)}_{r_t \in \{+1, -1, 0\}} \nabla_\theta \log p_\theta(y)\Big].$$
      这证明 BinaryOPD 的二值符号奖励正是最小化 $2\,\mathrm{TV}(p_\theta, q)$ 的无偏 REINFORCE 估计子；其全词表解析期望 logit 梯度为 $g_v^{\mathrm{TV}} = p_v\big(\operatorname{sign}(p_v - q_v) - \bar{s}\big)$（其中 $\bar{s} = \sum_u p_u \operatorname{sign}(p_u - q_u)$）。
    - **作用边界（“预防挤死”而非“救活死模”）**：由于 $|\operatorname{sign}(p_v - q_v)| \le 1$ 有界，在学生已经跌入极深盲区（$p_v \to 0^+, q_v \gg 0$）的坐标上，$g_v^{\mathrm{TV}} = O(p_v) \to 0$ 依然严格梯度消失，无法把零概率教师分支直接拉起；它的真实增益来自**错尾封顶**——将纯 RKL 在 $q_v \to 0^+$ 处的无界排斥尖峰 $+p_v \log(p_v/q_v) \to +\infty$ 截断为 $\le 2p_v$，从而阻止单步剧烈排斥把尚未死透的次优分支提前挤压进 $p_v \to 0$ 死区。

### 4.4 路线四：稀疏 Top-$k$ 尾部残差无偏化族（TA-OPD、ReTaCo、ResOPD）

当工程上无法传输全词表 logits、仅能缓存教师 Top-$k$（如 Top-16）概率时，直接将 Top-$k$ 重归一化会系统性高估头部概率、扭曲尾部质量：

- **TA-OPD（Tail-Aware Top-$k$ OPD）**[^taopd26]（`arXiv:2608.14728`）引入第 $k+1$ 个“聚合尾桶（aggregate-tail bucket）”$q_{\text{tail}} = 1 - \sum_{v \in S_k} q_v$，精确匹配头部总质量与尾部总质量（舍去尾内部形状散度）。
- **ReTaCo**[^retaco26]（`arXiv:2609.39275`）与 **ResOPD**[^resopd26]（`arXiv:2610.04882`）进一步用残差目标控制与控制变量法（control variate）消除稀疏采样偏差。对于本仓库已经采用 **151,936 全词表精确解析梯度** 的架构而言，这类重归一化偏置从根源上已不存在，无需额外引入尾桶近似。

---

## 5. 横向综合评判：到底什么 Loss 最好？

### 5.1 核心损失函数在五大机制维度上的计分矩阵

固定**同一前缀分布与全词表观测**（剥离额外教师续写或多分支采样预算的混杂），各主流损失在五个决定最终准确率的机制维度上表现如下：

| 损失函数 / 变体                                                                           |           ① `G3` 高熵分叉多路径覆盖            |                                                   ② `G1` 低熵盲区（$p_v\to 0$）拉起力                                                   |         ③ `G1/G4` 错前缀尖峰有界性          |              ④ 长程防熵过冲与低重复率               | ⑤ $p_\theta = q$ 唯一无偏不动点 | 综合梯队与适用定位                                              |
| :---------------------------------------------------------------------------------------- | :--------------------------------------------: | :-------------------------------------------------------------------------------------------------------------------------------------: | :-----------------------------------------: | :-------------------------------------------------: | :-----------------------------: | :-------------------------------------------------------------- |
| **纯 RKL**                                                                                |                 差（寻模剪枝）                 |                                                          **极差（梯度消失）**                                                           |           差（$\log(p/q)$ 尖峰）            |             **优**（配 `rst-m` 极干净）             |               是                | **第三梯队**：锐化守成强，独自破平台弱                          |
| **纯 FKL**                                                                                |               **优**（完整覆盖）               |                                                          **优（恒定 $-q_v$）**                                                          |       中（$\ell_1 \le 2$ 但全位施力）       |        **差**（`u032` 损 `G0`，后期高重复）         |               是                | **第二梯队**：早中期破平台极猛，长程需刹住熵膨胀                |
| **全词表 EOPD**[^eopd26]                                                                  |          **优**（$H(q)>\tau$ 开 FKL）          |                                                  **差**（$H(q)\le\tau$ 退回 RKL 盲区）                                                  |                     中                      |            中（`u320` 重复率仍达 `12%`）            |               是                | **第二梯队前列**：长程 `acc` 稳赢纯 FKL/RKL，漏 `G1` 且需硬阈值 |
| **DrOPD**[^dropd26] / **ToDi**[^todi25]                                                   |                     **优**                     |                                                        **良**（高 JSD 触发 FKL）                                                        |                     中                      |                 中（仍需阈值调参）                  |               是                | **第二梯队前列**：修补了 EOPD 的 `G1` 低熵盲区                  |
| **Veto**[^veto26]（几何乘积 $q^\alpha a^{1-\alpha}$）                                     |                       中                       |                                                   **差（$a_v=0 \Rightarrow r_v=0$）**                                                   |            **优**（错尾强清零）             |                       **优**                        |          迭代刷新下是           | **特定防噪基线**：防错前缀极稳，但拉不起零概率新技能            |
| **AED**[^aed26] / **IDA-OPD**[^ida26]                                                     |                     **优**                     |                                                                   中                                                                    |                     中                      |          中（保 `Pass@16` 易伤 `Pass@1`）           |   **否**（偏移至温度化驻点）    | **大采样探索基线**：适合 `Pass@k` 优先场景，非 `Avg@k` 最优     |
| **全词表 TOP-D**[^topd26]（$\frac{1}{\eta}\mathrm{KL}(p\Vert m),\ m=(1-\eta)a+\eta q$）   | **良—优**（$a_v \gtrsim \eta q_v$ 处近似 FKL） | **中**（$a_v \ll \eta q_v$ 极深盲区仍按 $a_v\log\frac{1}{a_v}\to 0$ 软衰减；若改前向 $\frac{1}{\eta}\mathrm{KL}(m\Vert p)$ 则为**优**） | **优**（$q_v=0$ 处化为 $+1.05a_v$，同 FKL） | **优**（内层锚定 $0.9a+0.1q$，天然适配 `reuse=16`） |          迭代刷新下是           | **第一梯队**：“小 $\eta$ 软截断版 FKL”，高复用极稳              |
| **阶段切换 `FKL→RKL` / 近端 `RProx-FKL` / 概率预算 $r_v^*=\max\{(1-b)a_v,\lambda q_v\}$** |                     **优**                     |                                                       **优（保底 $\ge b q_v$）**                                                        |  **优（$\|d\|_1 \le 2b$ 压尖峰 `9.5×`）**   |         **优**（锁住旧支撑或后段 RKL 收敛）         |          迭代刷新下是           | **第一梯队（推荐主线）**：理论性质最闭合，与本仓实证完全吻合    |

### 5.2 结合文献与本仓实证的四条明确结论

1. **为什么之前纯 `RKL` 怎么调优化器都卡在 `48.6%` 附近，而 `FKL` 一上来就冲破 `50.20%`？**
   文献（_GKD_[^gkd24]、_AKL_[^akl24]、_Which Tokens_[^which-tok26]、_Reverse-KL Limits_[^rkl-lim26]）与本仓 3 轴解剖给出了完全一致的答案：异源模型（`Qwen3-1.7B ← 4B`）存在大量 `G3` 多解法分叉（占残余 RKL `55.2%`）与 `G1` 低熵盲区（占 `30.7%`）。纯 `RKL` 在 $p_v \to 0$ 处梯度消失，永远拉不起学生原本不会的解题分支；只有引入 **FKL 的算术质量注入**，才能把盲区和分叉支撑集打开。
2. **为什么长程（`u320`）`EOPD` 的纯准确率（`66.63%`）又反超了纯 `FKL`（`65.35%`）？**
   印证了 _Divergence Controls Entropy_[^div-ent26]、_ErrOPD_[^erropd26] 与 _SPOD_[^spod26]：无约束纯 `FKL` 在已经对齐的低熵确定性 token（`G0/G2`）上也无差别做全词表铺平，在 `u032` 造成熵过冲并持续推高 `lm_head` 漂移；`EOPD` 在低熵位退回 `RKL` 守住了确定性推理链精度。
3. **同信息、同采样分布下，当前理论上最强的两类 Loss 方案是什么？**
    - **时间轴解耦（课程切换 `FKL → RKL` / `TAID`[^taid25] 思想）**：前半程（如 `u0 → u80`，此时 `FKL` 已达 `49.13%` 且 `Cap 0.00%, Rep 0.24%` 尚未发生长程退化）利用 `FKL` 的高跨题相干度与非零盲区拉力打开教师支撑集；后半程（`u80 → u160`）切换回 `RKL`（配合跨 outer 动量重置 `rst-m`），对已打开的推理分支做零强制锐化、消除尾部熵膨胀与重复率。
    - **步内信任域重构（全词表算术近端教师 `TOP-D`[^topd26] $m = (1-\eta)a + \eta q$、`RProx-FKL` 或概率预算投影 $r_v^* = \max\{(1-b)a_v, \lambda q_v\}$）**：每个 outer 刷新一次冻结近端目标 $m$ 或 $r^*$，在 `reuse=16` 内层仅最小化交叉熵 $\mathrm{KL}(r^* \Vert p_\theta)$。它彻底去掉了 `EOPD / DrOPD` 的手工路由阈值，同时在数学上保住了 **$O(\eta q_v)$ 盲区非零拉力**（优于 `RKL` 和几何乘积 `Veto`[^veto26]）与 **单轮总变差上界 $\mathrm{TV} \le \eta$**（优于无约束纯 `FKL`）。
4. **如果要进一步突破 `+3 ~ +6 pp` 的更高上限，必须联动“前缀状态分布”**：
   如 _TrOPD_[^tropd26]、_MPOPD_[^mpopd26] 与 _AC-OPD_[^acopd26] 所示，当师生能力差距更大时，单改逐位置散度公式的同前缀增益天花板约为 `+1.5 ~ +2.5 pp`；将第一梯队近端损失与**早期退火的 Logit Fusion / 教师引导采样**结合，才能把学生从未访问过的正确前缀状态也纳入有效监督流形。

### 5.3 第一性原理抽象与最小证伪消融：破平台的本质是“稀疏漏模梯度救援”，而非“FKL 全面优于 RKL”

将 `RKL`、`FKL`、`EOPD`、`TOP-D` 与 `BinaryOPD (2·TV)` 放在本仓平台期四象限（`G1` 尖锐盲区占残差 `30.7%`、`G3` 多峰分叉占 `47.5%`、`G4` 错尾假峰）下做统一代数抽象，可以提炼出一条支配所有逐位置蒸馏损失的**第一性原理（Softmax 雅可比死锁律）**：

$$\frac{\partial \mathcal{L}(q, p)}{\partial z_v} = p_v \left(\frac{\partial \mathcal{L}}{\partial p_v} - \sum_{u \in \mathcal{V}} p_u \frac{\partial \mathcal{L}}{\partial p_u}\right).$$

由于 Softmax 雅可比自带乘法因子 $p_v$，当学生在教师支撑词上跌入盲区 $p_v \to 0^+$ 时，**任何对 $p_v$ 导数有界或仅对数发散的目标都会发生梯度消失**；唯一能精确抵消前缀因子 $p_v$、在 $p_v \to 0^+$ 处保留非零拉力的代数结构，只有含 **$-w_v \log p_v$（即 $\partial/\partial p_v = -w_v / p_v$ 奇点）** 的项：

| Token 概率区间                                   |               **纯 RKL**               |     **BinaryOPD (`2·TV`)**     |                         **TOP-D ($\eta=0.1$)**                          |       **EOPD ($H(q)>\tau$)**       |           **纯 FKL**           |    **稀疏漏模救援 `RKL+TopQ-Rescue`**    |
| :----------------------------------------------- | :------------------------------------: | :----------------------------: | :---------------------------------------------------------------------: | :--------------------------------: | :----------------------------: | :--------------------------------------: |
| **极深盲区漏模**（$q_v \ge 0.05,\ p_v \to 0^+$） | $O(p_v\log p_v)\to 0$<br/>（**消失**） | $O(p_v)\to 0$<br/>（**消失**） | $O(\frac{p_v}{\eta}\log\frac{\eta q_v}{p_v})\to 0$<br/>（极深处仍衰减） | `G3` 为 $-q_v$<br/>**`G1` 仍消失** | **$-q_v \neq 0$**<br/>（救活） | **$-q_v \neq 0$**<br/>（`G1+G3` 全救活） |
| **弱覆盖次峰**（$q_v=0.30,\ p_v=0.03$）          |          $-0.069$（对数压缩）          |  $\approx -0.05$（仅保符号）   |                       **$-0.192$**（近线性拉升）                        |         `G3`: **$-0.339$**         |          **$-0.270$**          |         **$-0.339$ / $-0.069$**          |
| **学生错尾假峰**（$q_v \to 0^+,\ p_v=0.30$）     |         $+\infty$（对数爆炸）          |    **$\le +0.60$（封顶）**     |                          **$+0.316$（封顶）**                           |       $+\infty$（保留 RKL）        |      **$+0.30$（封顶）**       |             保持 RKL 强清零              |
| **其余 `99.999%` 长尾噪声词**（$q_v < 0.05$）    |               **零铺平**               |           **零铺平**           |                               **零铺平**                                |        高熵位**全词表铺平**        |     **全位置 15 万词铺平**     |           **零铺平（纯 RKL）**           |

由此得到一个极其干净、可严格证伪的核心假说——**`FKL / EOPD` 在准确率上击败 `RKL`，绝不是因为 FKL 在全词表上优于 RKL（纯 FKL 对其余 `99.999%` 长尾微概率词的无差别铺平恰恰是后期重复率暴涨至 `8.07%–15.51%` 的祸首），唯一真正起作用的机制只是“救回了极少数 $q_v$ 显著但 $p_v \ll q_v$ 的教师分支上的消失梯度”**。

为剥离一切混杂变量、一锤定音检验该假说，只需固定同一干净优化器底座 `rst-m, WU`（`u0 → u160`），做一组 **3 行代码的单因子最小消融**：

1. **`RKL + TopQ-Rescue`（稀疏漏模梯度救援，仅唤醒消失梯度）**：
   $$\mathcal{L}_t^{\text{Rescue}}(p_\theta) = \mathrm{KL}(p_{\theta,t} \Vert q_t) \;-\; \sum_{v \in \mathcal{V}} \mathbf{1}\!\big[q_{t,v} \ge 0.05 \;\wedge\; a_{t,v} < 0.1\, q_{t,v}\big]\, q_{t,v} \log p_{\theta,t,v}.$$
   由于 $\sum_v q_{t,v}=1$，满足 $q_{t,v} \ge 0.05$ 且学生失锁 $a_{t,v} < 0.1 q_{t,v}$ 的坐标在 `(T, 151936)` 张量中占比**不足 `0.0003%`（百万分之三）**，其余 **`99.9997%` 的词表坐标 100% 保持纯 RKL**（同时由于它是合法标量凸函数，自动满足全词表梯度守恒 $\sum_v \partial \mathcal{L}/\partial z_v = 0$）。
2. **`Full-Vocab TV`（$\mathcal{L}_t^{\mathrm{TV}} = \sum_{v \in \mathcal{V}} |p_{\theta,t,v} - q_{t,v}|$，零采样方差的解析版 `BinaryOPD`）**：
   它单独执行“错尾排斥封顶（防提前挤死）”，但在 $p_v \to 0^+$ 盲区梯度仍按 $O(p_v) \to 0$ 消失。
3. **判决准则**：
    - 若仅干预 **`< 0.0003%` 坐标** 的 `RKL + TopQ-Rescue` 即可追平甚至超越全词表 `FKL` 的 `50.20%` 数学准确率（因为它比 `EOPD` 额外救回了占残差 `30.7%` 的 `G1` 低熵盲区），**同时把重复率压回 `RKL(rst-m)` 的 `~3%` 并保住 `OOD3`（`~38%`）**，而 `Full-Vocab TV` 无法单独打开同等上限，则**在因果上彻底坐实**：破平台的充分必要机制就是**防止教师有效支撑词梯度消失**，而非全词表 FKL 覆盖。

---

### 参考文献

[^kim16]: Yoon Kim, Alexander M. Rush. Sequence-Level Knowledge Distillation. EMNLP 2016. [arXiv:1606.07947](https://arxiv.org/abs/1606.07947)

[^fdistill23]: Yuqiao Wen, Zichao Li, Wenyu Du, Lili Mou. f-Divergence Minimization for Sequence-Level Knowledge Distillation. ACL 2023. [arXiv:2307.15190](https://arxiv.org/abs/2307.15190)

[^minillm24]: Yuxian Gu, Li Dong, Furu Wei, Minlie Huang. MiniLLM: Knowledge Distillation of Large Language Models. ICLR 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)

[^gkd24]: Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, Olivier Bachem. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD). ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)

[^distillm24]: Jongwoo Ko, Sungnyun Kim, Tianyi Chen, Se-Young Yun. DistiLLM: Towards Streamlined Distillation for Large Language Models. ICML 2024. [arXiv:2402.03898](https://arxiv.org/abs/2402.03898)

[^revisiting24]: Qihuang Zhong, Liang Ding, Li Shen, Juhua Liu, Bo Du, Dacheng Tao. Revisiting Knowledge Distillation for Autoregressive Language Models. ACL 2024. [ACL Anthology 2024.acl-long.587](https://aclanthology.org/2024.acl-long.587/)

[^akl24]: Taiqiang Wu, Chaofan Tao, Jiahao Wang, Runming Yang, Zhe Zhao, Ngai Wong. Rethinking Kullback-Leibler Divergence in Knowledge Distillation for Large Language Models (AKL). COLING 2025. [arXiv:2404.02657](https://arxiv.org/abs/2404.02657)

- SinKD: Sinkhorn Distance Minimization for Knowledge Distillation. IEEE TNNLS 2024. [DOI:10.1109/tnnls.2024.3501335](https://doi.org/10.1109/tnnls.2024.3501335)

[^taid25]: TAID: Temporally Adaptive Interpolated Distillation for Efficient Knowledge Transfer in Language Models. ICLR 2025. [arXiv:2501.16937](https://arxiv.org/abs/2501.16937)

[^w2s25]: Revisiting Weak-to-Strong Generalization in Theory and Practice: Reverse KL vs. Forward KL. arXiv 2025. [arXiv:2502.11107](https://arxiv.org/abs/2502.11107)

[^distillm2-25]: Jongwoo Ko et al. DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs. ICML 2025. [arXiv:2503.07067](https://arxiv.org/abs/2503.07067)

[^abkd25]: GH Wang et al. ABKD: Pursuing a Proper Allocation of the Probability Mass in Knowledge Distillation via $\alpha$-$\beta$-Divergence. ICML 2025. [arXiv:2505.04560](https://arxiv.org/abs/2505.04560)

[^todi25]: ToDi: Token-wise Distillation via Fine-Grained Divergence Control. EMNLP 2025. [arXiv:2505.16297](https://arxiv.org/abs/2505.16297)

[^kl-collapse25]: KL-Regularized Reinforcement Learning is Designed to Mode Collapse. arXiv 2025. [arXiv:2510.20817](https://arxiv.org/abs/2510.20817)

[^veto26]: Stable On-Policy Distillation through Adaptive Target Reformulation (Veto). Findings of ACL 2026. [arXiv:2601.07155](https://arxiv.org/abs/2601.07155)

[^eopd26]: Woogyeol Jin, Taywon Min, Yongjin Yang, Dennis Wei, Yi Zhou, Swanand Ravindra Kadhe, Nathalie Baracaldo, Kimin Lee. Entropy-Aware On-Policy Distillation of Language Models (EOPD). ICML 2026. [arXiv:2603.07079](https://arxiv.org/abs/2603.07079)

[^aopd26]: Jia et al. Asymmetric On-Policy Distillation: Bridging Exploitation and Imitation at the Token Level (AOPD). arXiv 2026. [arXiv:2605.06387](https://arxiv.org/abs/2605.06387)

[^erropd26]: ErrOPD: Error-Aware On-Policy Distillation. arXiv 2026. [arXiv:2605.08737](https://arxiv.org/abs/2605.08737)

[^decouple26]: Zhao et al. Decoupling KL and Trajectories: A Unified Perspective for SFT, DAgger, Offline RL, and OPD in LLM Distillation. arXiv 2026. [arXiv:2605.16826](https://arxiv.org/abs/2605.16826)

[^tropd26]: Xingrun Xing et al. Trust Region On-Policy Distillation (TrOPD). arXiv 2026. [arXiv:2606.01249](https://arxiv.org/abs/2606.01249)

[^sead26]: SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision. arXiv 2026. [arXiv:2606.28562](https://arxiv.org/abs/2606.28562)

[^topd26]: Xie et al. Trust Region Policy Distillation (TOP-D). arXiv 2026. [arXiv:2607.04751](https://arxiv.org/abs/2607.04751)

[^aed26]: Li et al. Rethinking Reverse KL as Adaptive Entropy Distillation (AED). arXiv 2026. [arXiv:2608.14685](https://arxiv.org/abs/2608.14685)

[^taopd26]: Tail-Aware Top-$k$ On-Policy Distillation (TA-OPD). arXiv 2026. [arXiv:2608.14728](https://arxiv.org/abs/2608.14728)

[^ida26]: Influence-Directed Distillation: Solving the Diversity Bottleneck in Sampled-Token On-Policy Distillation (IDA-OPD). arXiv 2026. [arXiv:2608.29846](https://arxiv.org/abs/2608.29846)

[^acopd26]: Zhou et al. Teacher Should Think Ahead: Adaptive Continuations for Reliable On-Policy Distillation (AC-OPD). arXiv 2026. [arXiv:2609.22254](https://arxiv.org/abs/2609.22254)

[^binaryopd26]: Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models? (BinaryOPD). arXiv 2026. [arXiv:2609.33791](https://arxiv.org/abs/2609.33791)

[^distill-dyn26]: On-Policy or Off-Policy Learning? A Systematic Study of Distillation Dynamics. arXiv 2026. [arXiv:2609.35259](https://arxiv.org/abs/2609.35259)

[^off-on26]: Di et al. Understanding Off- vs On-Policy Distillation: A Tale of Distinct Training Objectives. arXiv 2026. [arXiv:2609.38666](https://arxiv.org/abs/2609.38666)

[^retaco26]: Ni et al. ReTaCo: Residual-Target Control for On-Policy Distillation. arXiv 2026. [arXiv:2609.39275](https://arxiv.org/abs/2609.39275)

[^div-ent26]: Divergence Controls Entropy in Distillation. arXiv 2026. [arXiv:2610.03529](https://arxiv.org/abs/2610.03529)

[^resopd26]: ResOPD: Tail Residualization for Sparse On-Policy Distillation. arXiv 2026. [arXiv:2610.04882](https://arxiv.org/abs/2610.04882)

- WASD: Wasserstein-based Knowledge Distillation for Large Language Models. arXiv 2026. [arXiv:2610.07706](https://arxiv.org/abs/2610.07706)

[^dropd26]: Peng et al. Divergence-Routed On-Policy Distillation for Language Models (DrOPD). arXiv 2026. [arXiv:2610.19572](https://arxiv.org/abs/2610.19572)

[^spod26]: SPOD: Stabilizing Policy Optimization and Distillation. arXiv 2026. [arXiv:2610.25034](https://arxiv.org/abs/2610.25034)

[^rkl-lim26]: Reverse-KL Policy Distillation: Statistical Guarantees and Limits. arXiv 2026. [arXiv:2610.30844](https://arxiv.org/abs/2610.30844)

[^mpopd26]: Sirui Chen et al. Proposing Better Rollouts for On-Policy Distillation (MPOPD). arXiv 2026. [arXiv:2610.36477](https://arxiv.org/abs/2610.36477)

[^which-tok26]: Which Tokens, in What Order, and How Fast? A Theoretical Analysis of On-Policy Distillation Objectives. arXiv 2026. [arXiv:2611.23397](https://arxiv.org/abs/2611.23397)
