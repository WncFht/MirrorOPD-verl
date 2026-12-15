# 异源全词表 On-Policy Distillation：Related Work 全景综述、论文故事线与核心补齐实验规划

更新日期：2026-12-12。本文档基于联网核查（`search_web`）与 `gpt-6.1-sol` 先例边界审计结果整理，系统梳理 **On-Policy Distillation（OPD）**、**采样分布漂移与表现性预测**、**非平稳优化器动量/Muon**、**重尾词表与 AdamW $\varepsilon$ 病理**、**Lazy/NTK 切空间几何** 五大方向的最新文献脉络，在此基础上明确本工作的贡献边界、整篇论文的叙事故事线（Narrative Arc），以及对照审稿标准的后续核心补齐实验清单。

---

## 第一部分：论文级 Related Work 全景综述

### 1.1 On-Policy Distillation 与 Token 级散度选择

经典离线序列级或前向 KL 蒸馏（Word-level KD）在自回归生成中面临 **Exposure Bias**（训练仅见教师前缀，推理时暴露于学生自生成前缀）。**GKD**（Agarwal et al., ICLR 2024）系统提出在学生自采样轨迹上利用教师 token 级概率反馈进行 On-Policy 蒸馏，并允许灵活替换散度；**MiniLLM**（Gu et al., ICLR 2024）指出前向 KL（FKL）的 mode-covering 特性会导致学生把概率质量摊薄到教师低概率尾区，因而提出基于策略梯度的逆向 KL（RKL）蒸馏；**DistiLLM-2**（Ko et al., ICML/arXiv）则通过对比式配对教师与学生响应进一步缓解分布失配。

进入 2026 年的推理模型全词表/采样 OPD 浪潮后，工作集中于“为何 RKL 在多域/长链推理中过早停滞”：

- **EOPD**（_Entropy-Aware On-Policy Distillation of Language Models_, arXiv:2603.07079）：指出纯 RKL 的 mode-seeking 会抹杀教师高熵分支的探索能力，通过在教师高熵 token 位置混入 FKL 信号恢复多样性（本仓 `u240` 实测 `Math5 49.54%`，但伴随 `19.27%` 高重复率）。
- **TOP-D**（_Trust Region Policy Distillation_, arXiv:2607.04751）：针对 OPD 高方差问题，动态构造近端教师混合分布 $m = (1-\eta) q_{\text{old}} + \eta T$ 以建立单调改进的信赖域界（本仓实测官方 `η=0.1` 在 `u160` 严重欠收敛 `41.80%`, `bb_D_Q=0.0624`，正续训至 `u480` 验证真实平台）。
- **TA-OPD**（_Tail-Aware Top-$k$ On-Policy Distillation_, arXiv:2608.14728）与 _Not All Disagreement Is Learnable_（arXiv:2605.26844）：关注 Top-$k$ RKL 截断尾部导致熵膨胀及非可学分歧位置的过滤。
- **Semi-OPD**（_When Do We Need On-Policy Distillation? Distilling on Offline Student Rollouts Is Often Better_, arXiv:2610.11291）：发现在师生初始对齐度不高时，直接在静态初始学生离线轨迹 $S_0$ 上蒸馏反而比动态 On-Policy 蒸馏更准更稳。
- **Learning Dynamics of OPD**（arXiv:2611.08016）：从信号转换与广播阶段机械拆解 OPD 反馈闭环，提出 PAC 梯度相干度概念解释“学生无响应”与退化现象，但未展开优化器状态病理与采样尾段漂移的实证解剖。

**本工作与上述工作的核心差异**：既有文献多把 OPD 平台归因于“RKL 缺少 mode coverage”或“采样方差大”。我们通过全词表闭环实验（`TopQ-Rescue` vs `Full-Vocab TV` vs `FKL` vs `EOPD`）证明：**即使在全词表解析求和（零采样方差、解析 Score Centering）下，异源 OPD 依然锁死在后期平台**；决定平台与 OOD 泛化的不仅有散度形状，更有 **采样分布的自回归尾段表现性漂移** 与 **AdamW 优化器在非平稳外循环下的双病理**。

---

### 1.2 采样分布移动、表现性预测与自回归尾段漂移

动态更新采样策略 $\mu_t = d_{\pi_{\theta_t}}$ 引入的分布移动噪声，在理论上横跨三条经典脉络：

1. **自回归累积误差与保守更新**：**DAgger**（Ross et al., AISTATS 2011）指出只在专家分布上训练会产生自回归复合误差；**CPI**（Kakade & Langford, ICML 2002）通过限制策略混合步长保证单调改进。但在异源大模型 OPD 中，教师本身无法提供学生可对齐的高胜率完整轨迹，反而引发“在教师身上还是在学生身上采样”的逆向困境。
2. **表现性预测（Performative Prediction）**：**Perdomo et al.**（ICML 2020）与 **Mendler-Dünner et al.**（NeurIPS 2020）形式化了“部署/采样策略本身改变未来数据分布”的反馈闭环（$\nabla_\theta \mu \neq 0$），证明 Repeated Gradient Descent 只有在分布敏感度 $\varepsilon$ 低于收缩阈值时才收敛至稳定点。
3. **策略抖动（Policy Churn）与视野截断**：**Policy Churn**（Schaul et al., NeurIPS 2022）揭示了微小的参数更新就会在批外状态上引发动作分布剧烈抖动；**MiniMax-M4**（Forge V2.0 技术报告 §6.3.4）在多教师 MOPD 中首次明确报告：**学生长尾轨迹会漂移到专家 OOD 区域，使专家 logprob 出现系统性上下文偏置而非零均值噪声**，从而提出 **Staged Horizon Expansion（分阶段视野扩展）** 屏蔽早期长尾偏置。
4. **局部引导混合**：**Guided-OPD**（_On-Policy Distillation with Curriculum Turn-level Guidance_）在多轮智能体中用教师/学生轮次混合退火过渡到纯 on-policy。

**本工作的推进**：我们首次在长链数学/科学推理 OPD 中**同时拆解了静态轨迹 $S_0$ 优于动态 $S$、固定前缀截断 `R512-hard`、以及纯教师 $T$ 的三机理闭环**（见第二部分），直接观测到动态 `current S` 从第 2 批 rollout（`u=17`）起尾/头 KL 比即反弹至 `1.23×–1.44×`（`u=33` 炸至 `0.5084`），而静态 $S_0$ 单调降至 `0.78×`；并进一步设计了 `S0 (7K)` vs `Rollout-EMA (τ=0.05/0.15/0.35)`（`HQ 488–491`）来剥离 `4K` 视野截断与 `∇_θ μ = 0` 的各自因果贡献。

---

### 1.3 非平稳 RL/OPD 中的优化器动量动力学：AdamW 重置、局部时间与 Muon

在非平稳强化学习与后训练中，优化器动量（一阶矩 $m_t$、二阶矩 $v_t$、时间步 $t$）如何与策略分布切换耦合，已有重要先例：

- **Resetting the Optimizer in Deep RL**（Asadi et al., NeurIPS 2023, arXiv:2306.17833）：研究深度 RL 值函数目标周期切换时的优化器重置，证明周期性重置 Adam 状态能消除陈旧梯度污染。
- **Adam on Local Time**（Ellis et al., NeurIPS 2024, arXiv:2412.17113）：针对 RL 中目标网络硬切换引起的梯度量级突变，提出使用局部/相对时间步重置偏差修正（`Adam-Rel` / `Adam-MR`），防止更新步长在分布切换边界发生过冲。
- **From Gradients to Capabilities / MOPD**（arXiv:2606.30406）：分析了多教师 MOPD 中梯度冲突与能力失衡，并在外部分析中涉及单步 checkpoint 诊断时重置 $m$。
- **MiniMax-M4 §6.3.3（Muon 动量与噪声漂移）**：在异步 MOPD 中发现默认 Muon 动量 $\mu=0.95$ 导致严重的早期过冲和更差的稳态平台（`-0.060`），将其降至 $\mu=0.80$ 后利用 Nesterov 前瞻把当步方差占比提至 `74%`、将 100 步噪声随机游走位移压至 `0.464×`（理论预测 `0.466×`），显著改善稳态 gap。
- **Muon-RT**（arXiv:2610.41104）：针对 LLM 自蒸馏，提出复用教师 - 学生位移替代隐藏层矩阵的独立 Muon 动量缓存。
- **Central Flows**（Cohen et al., ICLR 2025）：用中心流微分方程刻画深度学习在 Edge of Stability 震荡区的有效平滑轨迹，为我们审计优化器与 Hessian 最大特征值 $\lambda_{\max}$ 的耦合提供了连续时间视角。

**本工作的精准边界**：① 不同于整套重置或每步无记忆 SGD（会丢失二阶矩预处理或破坏 outer 内 `reuse=16` 的方差平滑），我们发现**仅在跨 outer rollout 边界单行执行 `exp_avg.zero_()`（保留 `exp_avg_sq` 与 `step`）**即可将跨 outer 动量翻负率从 **`45.5%` 直接压至 `0%`**、将 Hessian 曲率 $\lambda_{\max}$ 从 `1619 → 1008`（`RKL`）与 `1501 → 823`（`FKL`）；② 同时直接对比 AdamW 降低 $\beta_1$（`0.64`）、跨 outer `rst-m`、以及 `Muon(0.95 vs 0.80)` 在全主干步长压缩（`0.598×`）与噪声层自相关上的物理差异。

---

### 1.4 重尾词表、输出头未见词漂移与 AdamW $\varepsilon$ 病理

语言模型词表的 Zipf 长尾分布导致极度不均衡的梯度统计量：

- **Heavy-Tailed Class Imbalance**（Kunstner et al., NeurIPS 2024）：从理论上证明语言任务的重尾类别不平衡使标准 GD 在低频词上停滞，而 Adam 类自适应方法通过对梯度幅值归一化得以均衡更新。
- **A Deafening Silence: Catastrophic Forgetting Lives in the Output Embeddings of Tokens the Data Never Speaks**（arXiv:2610.09835）：揭示了这一自适应机制的致命副作用——在词汇覆盖有限的微调/继续预训练中，从未出现在标签中的词仍会通过 softmax 收到微弱但持续的单侧零均值/微偏梯度；由于这些未见词的二阶矩 $\sqrt{\hat v_t}$ 极小，Adam 的 `1 / (√v̂_t + ε)` 分母会将其噪声放大，从而引发严重灾难性遗忘。作者提出**仅提高输出投影层（output projection）的 Adam $\varepsilon = 10^{-4}$** 来抑制未见词漂移。
- **Coordinatewise Epsilon for Adam under Heavy-Tailed Noise**（OpenReview）：从理论层面分析重尾噪声下按坐标/层尺度适配 $\varepsilon$ 对收敛的影响。

**本工作的实证拓展与边界**：我们首次在 **151,936 词表的全词表 OPD** 中直接测出该病理的惊人量级——单次训练回答仅覆盖 **`1,585` 个词（`1.04%`）**，其余 **`98.96%` 未见词**的 $\sqrt{\hat v_t}$ 中位数仅 **`2.31e-11`**（`98.3% < 1e-6`），在默认 `ε=1e-8` 下竟**吞噬了整个 `embed/lm_head` 矩阵 `49.2%–55.5%` 的位移能量**！更关键的是，我们证伪了“全局调大 `ε`”和“单降 `β₁=0.64`”（`β₁=0.64` 反而把未见词漂移放大至 `0.0925 / 55.5%`），并验证**仅在共享 `embed/lm_head` 组设 `embedding_eps=1e-4` 即可将未见词位移暴降 `12.7×`（`0.04870 → 0.00383`）而主干位移零损失（`1.0582 vs 1.0588`）**。

---

### 1.5 后训练惰性核区（Lazy/NTK）与梯度相干度几何

- **Lazy Training**（Chizat, Oyallon & Bach, NeurIPS 2019）：刻画了参数更新停留在初始化邻域、表征近似线性化（NTK 核区）的动力学机制。
- **CKA**（Kornblith et al., ICML 2019）：提供了跨层表征相似度度量。我们跨 25 个 OPD 检查点测得 **`mean_CKA(vs u0) = 0.9908–0.9987`** 而 **`mean_CKA(vs Teacher) ≈ 0.533`**，首次用硬数据证实异源 OPD 全程锁死在学生初始 Lazy/NTK 切空间内——这正是“纯教师 rollout 失败而学生切空间内 rollout 有效”的几何根基。

---

### 1.6 严格先例对照与贡献边界矩阵

| 研究维度           | 既有先例已证明什么                                                                                     | 先例尚未解决什么                                                                 | 本工作的原创贡献边界                                                                                                                        |
| ------------------ | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| **OPD 平台归因**   | RKL 缺少 mode coverage（EOPD, TOP-D）；PAC 相干度概念（`2611.08016`）                                  | 未解释为何全词表零方差 OPD 仍锁死在平台                                          | 给出“9.4% D2 + 跨题 `D_Q ≤ 0.002` + Lazy/NTK (`CKA>0.99`)”三层闭合解剖，并证明跨目标/后期须用静态 `heldout fkl_t / fkl_i` 判平台            |
| **采样分布移动**   | Performative Prediction 一般收缩界；MiniMax-M4 指出多轮 tail OOD 偏置；Semi-OPD 发现 `S0` 有时优于 `S` | 未能统一解释 `S0(4K)` 为何与 `R512` 在 `Math5` 相似却在 `GPQA-D` 相差 `+12.1 pp` | 提出 **三机理误差分解（流形对齐 × 表现性尾漂移 × 视野截断 TTC）**，并用 `u=17` 尾/头 KL 反弹（`1.23×–1.44×`）与 `S0-7K vs EMA` 完成因果解耦 |
| **优化器动量治理** | RL 周期重置（`2306.17833`）；局部时间修正（`2412.17113`）；MiniMax-M4 Muon `0.80` 降噪                 | 未在全词表 OPD 中分离“跨 outer 脏动量”与“降低 `β₁` 放大未见词漂移”的耦合         | 证明单行跨 outer `exp_avg.zero_()` 将动量翻负率压至 `0%`、曲率降 `38%–45%`；同时揭示降 `β₁` 与 `Muon` 各自对主干/词表层的正交效应           |
| **重尾词表 `eps`** | _A Deafening Silence_（`2610.09835`）在 SFT/CPT 中设输出投影 `ε=1e-4` 降遗忘                           | 未在全词表 OPD（98.96% 未见词）与 `AdamW/Muon` 耦合下定量测算位移能量占比        | 证伪全局 `eps` 路线，直接测出 `embed/lm_head` 未见词占 `49%–55%` 能量，并验证仅输出组 `embedding_eps=1e-4` 压缩 `12.7×` 而主干零损失        |

---

## 第二部分：整篇论文的故事线设计（Narrative Arc）

整篇论文建议围绕一个清晰、反直觉且层层递进的科学问题展开：**“为什么在全词表、零采样方差的异源 On-Policy Distillation（OPD）中，学生模型仍会迅速锁死在低于教师的平台期，而看似‘更不 on-policy’的静态初始采样 $S_0$ 或局部优化器重置反而能打开帕累托前沿？”**

故事线分为四幕（对应论文章节 2–5）：

1. **第一幕（立题与判据）：异源 OPD 的平台假象与 Lazy/NTK 锁死**
    - 打破直觉：即使使用解析全词表 KL（消除采样方差与 Score Centering 误差），异源 OPD（如 `Qwen3-1.7B ← 4B`）仍在 `u80–u160` 迅速平台化。
    - 机制解剖：不是全序列学不动，而是 **9.4% 顽固位置 + 跨题相干度塌陷（`D_Q ≤ 0.002`）+ Lazy/NTK 切空间锁死（`CKA(vs u0) > 0.99`）**。
    - 度量贡献：指出 `train RKL` 与 `heldout rkl_i` 在跨目标和后期平台区失效，确立 **`heldout fkl_t / fkl_i`** 作为真实平台收敛的黄金代理指标。

2. **第二幕（采样侧核心理论）：为什么 $S_0$ 优于 $S$、`R512` 与 $T$？——三机理误差分解**
    - 提出核心公式 $\mathcal{E}(\mu) = \mathcal{E}_{\text{shift}}(\mu, \pi_\theta) + \mathcal{E}_{\text{perf}}(\nabla_\theta \mu) + \mathcal{E}_{\text{horizon}}(L_\mu)$。
    - 用同一理论一次性解释全部四种采样体制的实验现象：
        - $T$ 失败因为超出学生 Lazy/NTK 切空间（$\mathcal{E}_{\text{shift}}$ 极大）；
        - 动态 $S$ 在 `u=17` 就爆发自回归尾段 OOD 漂移（$\mathcal{E}_{\text{perf}}$ 主导，`p90/p00` 跳至 `1.44×`）；
        - `R512-hard` 靠屏蔽 `>512` 教师早停释放了 `10.3k` TTC（`Math5 50.27%`），却切掉了 `512–4096` 推演导致 `GPQA-D` 暴跌至 `13.13%`；
        - **`S0 (4K)` 同时吃到了 `4K` 释放 TTC（`Math5 52.82%`）+ 保留 `0–4K` 科学推理（`GPQA-D 25.25%`）+ 零表现性漂移（$\mathcal{E}_{\text{perf}}=0$）**。
    - 用 `S0 (7K)` vs `Rollout-EMA (τ=0.05/0.15/0.35)`（`HQ 488–491`）给出 `4K` 视野与静态 `S0` 的洁净因果剥离。

3. **第三幕（优化器侧核心病理）：非平稳 OPD 下 AdamW 的“双重背叛”与精准外科手术**
    - 揭示标准 AdamW 在外循环切换下的两个结构性缺陷：**① 跨 Outer 脏动量过冲**（`45.5%` 边界翻负，放大长尾垃圾轨）；**② 98.96% 未见词漂移**（$\sqrt{\hat v_t} \sim 2.31\times 10^{-11}$ 吃掉半数 `embed/lm_head` 位移能量，污染 `GPQA-D` 稀有科学词）。
    - 揭示“单改 `β₁=0.64` 虽降噪却把未见词漂移放大到 `55.5%`”的耦合陷阱；对比 **`rst-m`（`exp_avg.zero_()`，0% 翻负、曲率降 38%）**、**仅输出组 `embedding_eps=1e-4`（未见词漂移降 `12.7×`）** 与 **`Muon(0.80 vs 0.95)`**（主干压缩 `0.598×` 但辅助 AdamW 仍留未见词漂移）。

4. **第四幕（终局闭环）：极简正交治理刷新帕累托前沿**
    - 采样分布治理（`S0 / EMA`）× 动量治理（`rst-m` / `Muon(0.80)`）× 输出层 `eps` 治理（`embedding_eps=1e-4`）三者正交，同时结合 `FKL / EOPD / TOP-D` 的散度谱系对照，在不靠长度投机（`Cap ≈ 0%`）或可控 TTC 下取得最优 Math5 × OOD3 双赢前沿。

---

## 第三部分：对照 Related Work 后的核心补齐实验清单

### P0：已在队列中运行 / 排队的必要实验（无需重复提交）

1. **Group A（`HQ 488–491`）**：`rkl-s0-7k-u240` vs `rkl-ema-tau0p05/0p15/0p35-u240` —— 在统一 `cap=7,168` 下裁决静态 `S0` 与 EMA 阻尼的真实长程平台，剥离 `4K` 截断混杂。
2. **Group B（`HQ 492–495`）**：`rkl-adamw-b1-0p64`、`rkl-adamw-emb-e1e4`、`rkl-muon-m0p95`、`rkl-muon-m0p80` —— 同口径 `u240` 验证三大优化器单因子干预在 `Math5 + OOD3` 上的端到端收益。
3. **欠收敛续训（`HQ 496–497`）**：`topd-eta0p1-cont-u480` 与 `fkl-rstm-wu-cont-u320`。
4. **退火 Logit Fusion（`HQ 498`）**：`rkl-lf0p2-to-0-u160`（验证混合轨迹退火归零是否回弹）。

### P1：为论文投稿无审稿死角建议补充的 4 个核心实验（按优先级排序）

1. **`current-4K` 补齐 `2×2` 因果解耦矩阵（最高优先级）**：
    - **缺口**：目前有 `current (7K)`、`S0 (4K)` 和正在跑的 `S0 (7K)`，唯独缺少 **`current (4K)`**。
    - **作用**：补齐 `{S0, current} × {4K, 7K}` 完整 `2×2` 因子表，用交互效应直接证明 `Math5 52.8%` 里有多少归因于 `4K` 视野截断、有多少归因于静态 $S_0$（$\mathcal{E}_{\text{perf}}=0$），堵死审稿人对“只是长度截断效应”的质疑。
2. **正交组合终局配方（`rst-m + embedding_eps=1e-4` 与 `Muon(0.80) + aux_embedding_eps=1e-4`）**：
    - **缺口**：Group B 测的是单因子效应；而第 4 章物理指标已经预测 `rst-m`（解决跨 outer 翻负）与 `embedding_eps=1e-4`（解决 98.96% 未见词漂移）完全正交，`Muon(0.80)` 若不配输出组 `embedding_eps=1e-4` 仍留 `49%` 词表漂移。
    - **作用**：在 Group B 跑出最优单因子后，补 1–2 条联合配方，验证能否同时刷新 `Math5 + GPQA-D` 帕累托最优。
3. **跨异源配对泛化复现（`DeepSeek-R1-Distill-Qwen-1.5B ← Polaris-7B` 或 `Qwen3-1.7B-Base ← 30B-A3B`）**：
    - **缺口**：目前 7 域 `Math5 n=32 + OOD3` 大表与 `S0/EMA/优化器` 主干预集中在 `Qwen3-1.7B ← 4B` 一对模型上。
    - **作用**：至少在另一对异源架构/规模差距更大的配对上复现核心配方（`S0 vs current` + `rst-m + embedding_eps=1e-4`），证明理论与治理解耦不依赖特定模型对。
4. **主表最优配方的多种子稳健性（Multi-Seed Confirmation）**：
    - **作用**：对最终推荐的 1–2 个最优配置（如 `RKL(rst-m, embedding_eps=1e-4)` 与 `S0 / EMA` 最优 $\tau$）补 1–2 个独立训练 seed，给出均值 $\pm$ 标准差，满足顶会实证论文统计规范。
