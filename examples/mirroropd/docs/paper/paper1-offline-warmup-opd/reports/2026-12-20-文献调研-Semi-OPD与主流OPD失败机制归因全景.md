# 文献调研：Semi-OPD 与主流 OPD 失败机制归因全景

> **调研日期**：2026-12-20  
> **核心问题**：在线策略蒸馏（on-policy distillation，OPD）训练中出现的平台、吸收停滞与退化崩塌，主因究竟是 **(A) 教师在学生自采样前缀上离策略（OOD/off-policy）导致监督信号不可靠**、**(B) 学生容量或谱系装不下教师导致梯度冲突与不可约底板**、**(C) 在线分布反馈、暴露偏差与失停崩塌**，还是 **(D) 散度目标、估计器噪声、支持截断与局部可教性缺陷**？  
> **核验原则**：全部论文作者、提交日期、arXiv 编号及数值均核对自 arXiv 元数据、原文 HTML 正文与仓内已归档的一手文献精读笔记；未在原文查证的字段直接注明缺口。正文区分事实、论文自身假说与跨文献对照推断。

## 0. 核心结论

1. **单一病因无法解释全部 OPD 失败；A、B、C、D 分别卡在“谱系可达 → 信号保真 → 梯度估计 → 反馈演化”这条因果链的不同环节。**
    - **B（容量/谱系/流形底板）**决定学生架构与初始化附近是否存在能同时拟合多题、多域教师请求的共享参数方向，并解释自身强化学习（self-RL）教师可达而更大同族教师高残差的现象。
    - **A（教师在学生前缀上离策略）**决定教师在学生实际访问的状态上是否还能给出可靠续写与纠偏信号；SCOUT、SPTA 的续写干预实验直接证明了这种教师侧退化。
    - **D（目标/估计器/支持截断）**决定局部信号能否转化为有效更新；sampled-token 估计噪声、支持截断、反向 KL（reverse KL，RKL）梯度消失、EOS 失配与跨位置污染均属此类。
    - **C（在线分布反馈与失停崩塌）**决定局部参数更新经过跨前缀广播后，会把下一步采样分布推向可恢复区域还是重复循环、无法终止的退化区域。
2. **Semi-OPD 的核心贡献是把“单侧 student on-policy”改写为“双侧 on-policyness 权衡”，但它同时混杂了 A、B、C、D。** 在 17 对师生模型（1.5B–235B）上，Semi-OPD 以 AUC 胜出 14 对，收益与初始 top-64 重合率呈强负相关（$r=-0.73$）。不过，它的重合率指标把教师前缀退化（A）与谱系/模式/容量失配（B）揉在一起；它冻结初始学生轨迹同时切断了前缀漂移（A）与自增强反馈回路（C）；它主实验采用 sampled-token RKL，因而也未完全排除动作采样噪声与负向压制（D）。
3. **跨论文最容易混淆的实证冲突，在对齐推理模式、长度上限与评估对象后均可消解。** 例如 Semi-OPD 附录 B 显示，在非思考（non-thinking）低重合对上，OPD 的**教师熵升高**（符合 A 类“教师困惑”）；但在思考（thinking）低重合对上，OPD 在 8 对中的 7 对反而把**师生双方熵同时压低**（符合 C/D 类“高置信循环与伪一致”）。
4. **“固定静态缓存”未必胜过“动态回放”，这限制了纯粹用 A 解释失败的边界。** R-OPD 在同预算对照中表明，冻结近期策略无法复现收益，只有回放初始学生 $S_0$ 轨迹有效；Semi-OPD 图 11 也证明学生为 Base 模型时，初始轨迹质量过低会使 Semi-OPD 输给 OPD。
5. **本仓的全词表精确 RKL 恰好具备剥离 D 类混杂的实验优势。** 只要保持同一批师生模型与长度上限，在全词表下交叉操纵“轨迹来源（$S_0$/当前/教师接力）× 教师是否做学生前缀适配 × 多题梯度冲突读出 × 更新前后跨批次收益”，就能在文献盲区中正交分离 A、B、C。

---

## 1. Semi-OPD 精读与机制解剖

### 1.1 基本信息与方法定位

**Semi-OPD** 出自 Zhao 等（UCLA 与 NVIDIA，2026 年 10 月）的论文 _When Do We Need On-Policy Distillation? Distilling on Offline Student Rollouts Is Often Better_[^semi]。论文直接挑战了 OPD 的默认前提：“对任意师生配对，持续在线采样是否总是有利？”

Semi-OPD 的算法本身并**不是**在线与离线混合的 hybrid/prefix-mixed rollout 方案（混合前缀策略由下文的 IPD、CoRD、Guided-OPD、Relay-OPD、R-OPD 探索），而是一个极端简洁的静态替代：

1. 训练开始前，用**初始学生** $\pi_{\theta_0}$ 对每道 prompt 采样一次完整回答，得到固定轨迹缓存 $\mathcal{D}_0=\{(x,y)\mid y\sim \pi_{\theta_0}(\cdot\mid x)\}$。
2. 仅运行**一次**教师前向，计算缓存轨迹上各采样 token 的教师对数概率 $\log \pi_T(y_t\mid x,y_{<t})$。
3. 训练期间复用这组固定轨迹和教师分数，目标函数与标准 sampled-token RKL 完全一致；但每一步仍用**当前学生**参数 $\theta$ 重算 $\log \pi_\theta(y_t\mid x,y_{<t})$ 与即时优势 $A_t = \log \pi_T - \log \pi_\theta$（stop-gradient）。

与 **Lightning OPD**[^lightning] 相比，Semi-OPD 去掉了“先用教师轨迹做 SFT 冷启动”的阶段。作者认为，指令微调（Instruct）学生已经能产生有意义的轨迹，而先做教师 SFT 反而会拉低 Semi-OPD 的最终收益。

### 1.2 原文如何定义“teacher on-policyness”与“reliable supervision”

Semi-OPD 第 4 节明确提出**双侧在策略（two-sided on-policyness）**假说。原文核心诊断表述如下：

> "effective distillation requires training data (i.e., rollouts) to satisfy two properties: (1) on-policyness w.r.t. the student to avoid exposure bias, and (2) high-quality supervision from the teacher, which is often determined by on-policyness w.r.t. the teacher distribution, i.e., how well the rollouts align with the teacher’s own inference-time distribution. OPD prioritizes the former while struggling with the latter, especially for low-overlap teacher–student pairs; Semi-OPD trades off some student on-policyness for more effective supervision signals"[^semi]

论文采用**初始师生 top-$k$ 输出词集合重合率**（默认 $k=64$）作为教师—学生对齐度的操作化指标，在初始学生 $S_0$ 的全部响应 token 上做 token 加权平均：

$$
\mathrm{Overlap}_k = \mathbb{E}_{(x,y_{<t})\sim \pi_{\theta_0}}\left[\frac{\lvert \mathcal{S}_k^{\mathrm{stu}}(x,y_{<t}) \cap \mathcal{S}_k^{\mathrm{tea}}(x,y_{<t}) \rvert}{k}\right].
$$

作者指出，在低重合配对上，OPD 持续从演化中的学生采样会导致响应越来越长、反复出现自我纠偏循环，后段 token 对教师越来越离策略，教师监督信号随之退化或有害；而 $S_0$ 的轨迹通常更短且保留了完整的推理阶段覆盖，因此同时兼顾了相对更好的 teacher on-policyness 与基础的 student on-policyness。

### 1.3 关键实验证据与数据口径核查

实验在去重后的 14,116 条 DAPO-Math 英文 prompt 上进行，batch 128、每题 1 条 rollout、采样 $T=1.0$、top-$p=1.0$、AdamW 恒定学习率 $10^{-6}$；评测为 AIME 24/25/26 与 HMMT Feb 26 的 avg@32 宏平均（评测上限 32K，Nemotron 为 40K）[^semi]。

**主表与 17 配对全景（须严格区分训练长度上限口径）**：

- **17 对配对中 14 对 AUC 为正**（表 3，训练上限严格匹配：非思考对均 4K，思考对均 16K），初始 top-64 重合率与归一化曲线面积差（Semi-OPD 减 OPD）的 Pearson 相关系数为 **$r = -0.73$**。摘要称最高提升 +13.6% 准确率与 11.4× 训练加速；表 3 中末步最大正向差值为 `Qwen3-14B ← Qwen3-235B-A22B-Thinking` 的 **+13.1 pp**（AUC +5.85），最大 AUC 增益为 `Qwen3-1.7B ← Qwen3-30B-A3B-Thinking` 的 **+7.57 pp**（末步 +9.4 pp）。
- **典型配对对照**（摘自表 3 与仓内复核 CSV）：

| 配对（学生 ← 教师）                         | 模式 / 训练上限 | 初始 top-64 重合率 | 末步差（Semi−OPD） | 归一化 AUC 差 |
| :------------------------------------------ | :-------------: | :----------------: | :----------------: | :-----------: |
| Qwen3-1.7B ← 30B-A3B-Thinking               |     T / 16K     |       58.9%        |      +9.4 pp       |   +7.57 pp    |
| Qwen3-1.7B ← 4B-Instruct-2507               |     NT / 4K     |       62.5%        |      +9.5 pp       |   +7.09 pp    |
| Qwen3-1.7B (教师 SFT 后) ← 4B-Instruct-2507 |     NT / 4K     |       62.9%        |      +2.4 pp       |   +2.05 pp    |
| Qwen3-14B ← 235B-A22B-Thinking              |     T / 16K     |       63.4%        |      +13.1 pp      |   +5.85 pp    |
| R1-Distill-7B ← DeepCoder-14B               |     T / 16K     |       73.9%        |      +1.5 pp       |   +0.97 pp    |
| R1-Distill-1.5B ← JustRL-1.5B               |     T / 16K     |       79.7%        |      +1.4 pp       |   −1.36 pp    |
| R1-Distill-7B ← Polaris-7B                  |     T / 16K     |       86.8%        |      −2.6 pp       |   −0.68 pp    |
| Cascade-2-30B-A3B ← Math-Expert             |     T / 16K     |       89.3%        |      −0.1 pp       |   +0.09 pp    |

- **口径警示（表 1 / 表 4 vs 表 3）**：表 1（主方法对比）与表 4（GPU-hours 加速比）在两个非思考配对上，Semi-OPD 与 FastOPD 使用 **4K** 训练上限，而标准 OPD 使用 **16K** 上限；例如 `Qwen3-1.7B NT ← 4B-Instruct-2507` 耗时从 56.8 降至 5.0 H100 GPU-hours，不能把该 11.4× 速度比全部归因于冻结缓存本身。同上限公平比较应以表 3 与图 2 为准。

**六组决定机制解读的消融与附录发现**：

1. **不能简单截断前缀（图 4c–d）**：固定总训练 token 数（按比例补足每题 rollout 数），将 $S_0$ 轨迹截断至前 1/4、1/2、3/4 均弱于完整轨迹。只有开头会严重拖慢收敛并压低峰值，说明“短而完整地覆盖全部推理阶段”与“缩短长度本身”是两回事。
2. **不能直接换成教师离线轨迹（图 4a–b）**：把缓存替换为教师生成的离线轨迹后，性能低于 Semi-OPD，证明收益不仅来自缓存静态性，保留学生自身的轨迹锚点（student on-policyness）同样必要。
3. **非思考与思考配对的熵动态截然相反（附录 B，图 14–15）**：16 对轨迹统计中，OPD 在 15/16 对里将长度拉长 7%–113%，且在 15/16 对里正优势 token 占比（$A_t > 0$）低于 Semi-OPD（唯一例外均为 `R1-Distill-1.5B ← JustRL-1.5B`）。但细看熵动态：**非思考对**中双方学生熵接近，OPD 的**教师熵更高**（支持 A 类“漂入教师不确定区”）；**思考对**中，OPD 在 7/8 对里把**学生与教师双方熵同时压低**（唯一例外是 `R1-Distill-7B ← DeepCoder-14B`），说明思考模式低重合对的退化包含高置信重复与循环，不能单纯归为“教师困惑”。
4. **“由采样分布决定的均衡”（图 8–9）**：从 Semi-OPD 或教师 SFT 检查点切回 OPD 后，低重合配对会回落并收敛至从头跑 OPD 的同一水平（图 8）；高重合配对（86.8%）切回 OPD 则上升并追平从头 OPD（图 9）。这暗示在线采样反馈回路本身存在一个近似不依赖初始化的动力学吸引子。
5. **教师 SFT 冷启动反而不如无冷启动（图 3）**：对 `Qwen3-1.7B ← 4B-Instruct-2507` 做一轮教师轨迹 SFT 后，初始重合率仅从 62.5% 升至 62.9%，AUC 差值却从 +7.09 骤降至 +2.05 pp（差 5.04 pp）。同样是 62.5%–62.9% 重合率，仅差 0.4 pp 却出现 5 pp 以上差距，直接反驳“单一重合阈值可充分刻画失配”的简化说法。
6. **初始学生能力下界（图 11）**：当学生是 `Qwen3-1.7B-Base` 时，初始轨迹过弱，Semi-OPD 反而输给 OPD；换成 Instruct 学生才重新占优。

### 1.4 Semi-OPD 的四处盲区

- **A 与 B 混为一谈**：`top-64 overlap` 同时受教师前缀退化（A）、师生容量/架构/谱系差距（B）以及思考模式/提示格式差异影响，论文并未做“固定前缀更换经学生前缀适配的教师”来单独分离 A。
- **A 与 C 混为一谈**：冻结 $S_0$ 同时阻止了轨迹向教师 OOD 区域偏移（A）和在线策略反馈放大错误/失停（C）。图 8 的均衡现象本身恰恰更像 C 类动力学。
- **未隔离 D 类估计器缺陷**：主实验采用 `sampled-token RKL`（图 7 仅补充检查 top-$k$ RKL），未测 full-vocab 精确 RKL。低重合下 sampled-token 的高方差和负向压制（$A_t < 0$）被一并算进了“OPD 失败”。
- **没有回答“为何冻结近期学生不行”**：Semi-OPD 只对比了 $S_0$ 与当前学生，没有对比冻结中期或近期学生，而 R-OPD（下文第 3.3 节）补做了这一关键对照。

---

## 2. 经典 OPD 谱系（2023–2025）的病因视角

早期 OPD 工作的共同起点是**消除离线蒸馏的暴露偏差（C）**与**缓解学生表达能力不足导致的散度失配（B/D）**，几乎都隐含了 DAgger 式的强前提——“教师在学生自采样前缀上是可靠专家”。

- **DAgger（Ross, Gordon & Bagnell, AISTATS 2011）**[^dagger]：奠定在线模仿学习的理论基础，指出仅在专家状态上监督会产生误差累积（C），因此应在学习者访问分布上持续向专家查询标签。其无遗憾收敛界隐含专家在任意学习者状态均可可靠纠偏，未处理 A 类教师 OOD 问题。
- **GKD（Agarwal et al., ICLR 2024，`2306.13649v3`）**[^gkd]：首次系统将语言模型蒸馏的“轨迹来源”与“散度选择”解耦。论文认为主因是训练—推理分布不匹配（C）以及小模型缺乏复现教师全分布的表达能力（B/D），提出在学生自生成或混合序列上优化 FKL、RKL 或广义 JSD。
- **MiniLLM（Gu et al., ICLR 2024，`2306.08543v6`）**[^minillm]：归因于暴露偏差（C）与前向 KL 高估教师低概率尾部的目标缺陷（D）。从序列级 RKL 策略梯度出发，结合单步分解、teacher-mixed sampling 与长度归一化缓解退化。
- **DistiLLM（Ko et al., ICML 2024，`2402.03898v2`）**[^distillm]：指出缺少统一散度目标（D）和在线采样高昂成本（C），提出理论性质更稳健的 skew KL 与自适应离策略学生样本缓冲区。
- **DistiLLM-2（Ko et al., 2025，`2503.07067v2`）**[^distillm2]：认为此前方法对教师轨迹和学生轨迹套用同一损失，忽视了数据来源与散度的协同（D/C），提出对比式蒸馏：用 skew FKL 拉高教师轨迹概率，用 skew RKL 压低学生错误轨迹概率。
- **Thinking Machines Lab OPD（Kevin Lu et al., 2025-10 官方博客）**[^tml]：面向推理后训练，指出离线 SFT 受制于暴露偏差（C）、RL 受制于稀疏奖励低效，推广了当前学生采样 + 教师逐 token 评分的零折扣 sampled-token RKL。该文主要展示强对齐/同谱系成功案例（如数学 Qwen3-8B 及持续学习恢复），未系统剖析失配配对下的 A/B/C 崩塌边界。
- **Teacher Hacking（Tiapkin et al., ICML 2025，`2502.02671v1`）**[^hacking]：通过 oracle→teacher→student 三层设定证明，固定离线蒸馏上学生对教师的距离持续下降而对真实 oracle 的距离反而恶化（C/代理过优化），提高在线数据生成与多样性可缓解。

---

## 3. 2025–2026 核心诊断与混合策略论文按四大病因梳理

### 3.1 A 派：教师在学生前缀上离策略 / 监督保真度衰减

这一派的核心共识是：**OPD 的不对称性在于“对学生 on-policy，对教师 off-policy”。** 当学生前缀包含错误或陌生推理模式时，教师自身续写能力与置信度会随前缀长度系统性崩塌。

- **SCOUT（Huang et al., 2026-09，`2609.38360v1`）**[^scout]：直接检验“off-policy teacher”问题。在 AIME 2025 上截断 `Qwen3-1.7B` 非思考前缀（0%–100%），让 `Qwen3-4B-Instruct-2507` 独立续写 4 次：前缀越长，教师最终答对率越低，且与教师自生成前缀之间出现持续熵缺口。解法是在 OPD 共训练中定期用 RLVR（GRPO）优化教师从学生前缀继续作答的条件能力。在 `4B-Instruct-2507 → 1.7B` 与 `8B-DAPO → 1.7B` 数学六基准上，SCOUT 分别达 51.4（+2.2 over OPD）和 51.6（+2.6）。
- **SPTA（Zhang et al., 2026-11，`2611.03133v1`）**[^spta]：进一步量化教师在学生前缀上的崩溃幅度（五数学基准 avg@$k$）：在 50% 学生前缀处，`Qwen3-4B`（对 `4B-Base` 前缀）准确率从 **60.99% 暴跌至 28.91%**（90% 处仅 **22.36%**）；`R1-Distill-Qwen-7B`（对 `R1-1.5B` 前缀）从 **46.63% 跌至 37.08%**（90% 处 **36.51%**）。解法是先在随机截断学生前缀上用 RLVR 适配教师恢复能力（Adaptation 后 `4B` 50% 处升至 49.88%，25%→90% 跌幅从 10.40 缩至 2.78 pp），再冻结教师跑标准 OPD。最终学生均分：`4B → 4B-Base` 31.52→35.30（+3.78），`R1-7B → 1.5B` 30.20→33.23（+3.03），`JustRL-1.5B → 1.5B` 41.97→42.79（+0.82）。这组对比强力说明：**A 类退化真实存在且可被教师侧适配因果修复，但收益大小仍受初始谱系差距调控**。
- **SFD / LGR（Liu et al., 2026-05，`2605.30833v1`）**[^sfd]：将长前缀下教师概率变平、纠偏力减弱命名为 **Supervision Fidelity Decay（SFD）**，论证其诱导“学习沙漠”与有效监督视野收缩的恶性循环。提出 **Lookahead Group Reward（LGR）**，用候选 token 在下一步诱导出的教师置信度构造组归一化奖励，并配合熵触发树注意力；7B 学生在 6 个数学/代码基准上 mean@8 提升 2.57 pp，AIME-26（39K）提升 +4.92 pp。
- **混合前缀 / 轨迹耦合 / 接力解法（Hybrid & Prefix-Mixed Rollout）**：
    - **Guided-OPD（Li et al., EMNLP 2026，`2606.15912v3`）**[^guided]：面向多轮工具/环境智能体，指出微小误差跨轮累积把轨迹推离教师熟悉分布，PPL 随轮次飙升。提出 turn-level 师生混合 rollout，按课程调度逐步将教师接管概率衰减至 0，在 ALFWorld、ScienceWorld、WebShop 上显著胜过 vanilla OPD。
    - **Relay-OPD（Xu et al., 2026-07，`2607.26057v2`）**[^relay]：当教师首选反思词而学生 top-$K$ 缺失时触发教师短段接力，再交回学生续写。在 `Qwen3-1.7B NT ← 4B-Instruct-2507` 上改善 OPD（但在 Semi-OPD 表 1/4 中，其训练耗时达 Semi-OPD 的 35×，且精度仍落后 Semi-OPD）。
    - **IPD（Shi et al., 2026-09，`2609.37170v1`）**[^ipd]：将 off-policy（教师）与 on-policy（学生）视作策略连续体的两端，逐 token 几何插值构造中间采样策略。
    - **CoRD（Chen et al., 2026-11，`2611.07959v1`）**[^cord]：保持 on-policy loss 不变，利用 speculative decoding 的 maximal coupling 从师生几何插值分布采样，仅在学生欠权重处替换 token，定向填补教师能到达而学生到不了的状态盲区。
    - **Proposing Better Rollouts（Chen et al., 2026-10，`2610.36477v2`）**[^propose]：指出固定使用当前学生作为 rollout proposal 会引发复合师生失配，将采样推入教师难以到达的区域，需改造 proposal distribution。
    - **AC-OPD（Zhou et al., 2026-09，`2609.22254v1`）**[^ac]：发现短教师续写可恢复不确定性收缩，过长则会引入路径偏差，据此自适应控制分支续写长度。
    - **IW-OPD（Xie et al., 2026-06，`2606.22600v3`）**[^iw]：发现仅用前 30% token 的 OPD 可匹敌全文，仅用后 30% 几乎无收益；提出按前缀累计师生对数比归一化衰减的权重。

### 3.2 B 派：容量、统计流形不可达、谱系近邻性与梯度冲突

这一派的核心共识是：**并非所有强教师都装得进学生，也并非所有停滞都能靠修前缀消除。**

- **Not All Teachers Are Reachable（Jing et al., 2026-12，`2612.11322v1`）**[^manifold]：从统计流形出发定义“不可达教师”——教师输出分布落在学生架构可表示流形之外。实验给出了最锋利的同架构阳性对照：`Qwen3-1.7B` 蒸馏自身 RL 教师（必然可达），终点 top-16 重合率达 **0.9816**、KL 降至 **0.0016**；而改用 `Qwen3-4B-RL` 和 `Qwen3-8B-RL` 教师，重合率在 ~0.75 平台停滞，终点 KL 分别为 **0.2907** 与 **0.1665**（且 8B 残差低于 4B，说明参数量本身不能单调排残差）。多教师实验中，直接混合教师分布存在跨领域冲突，改用 **domain-routed** 蒸馏后平均重合率升至 **0.9759**、平均 KL 降至 **0.0036**。局限在于原文 KL 是在各检查点自访问前缀上测得的，严格说仍属有限预算平台而非跨全参数空间的全局下确界。
- **Vanishing Learning Signals（Zhao et al., 2026-10，`2610.11247v1`）**[^vanish]：在代码与数学任务上，更大教师 200 步损失仅降 **25.1%**，而 self-RL 教师降 **96.2%**。作者在连续时间小学习率极限下建立局部恢复定理（当教师在共享参数化中充分接近初始学生且满足正则条件时保证收敛），并观察到所有运行的相对参数变化仅 0.025%–0.098%、各层线性 CKA 均 **> 0.985**。作者坦诚：当前测量无法断言为何底层梯度变弱，也未计入 AdamW 实际预条件步长，且第 5 节访问项在数学任务上仅 12/20 与 13/20 检查点符合预测下降方向。
- **Proximity over Strength（Ma, 2026-11，`2611.38593v1`）**[^proximity]：对同一初始学生更换教师，比较“按教师自身 benchmark 分数选”与“按教师对初始学生推理 token 的平均对数概率（近邻度）选”。在 172 道竞赛编程题上，近邻度最高的 future-self 教师将均分从 7.10 提至 **13.55**，而两款更强教师反而让学生跌破 **4**；在竞赛数学前瞻检验上，future-self 领先更强的 32B 教师 **7.0 pp**。
- **Bao et al. Scaling Properties（2026-09，`2609.32722v1`）**[^scaling]：在 Qwen2.5 0.5B–14B 的 5×5 同家族网格上，用相对 $p_0$ 的位移坐标 $d=\sqrt{\mathrm{KL}(\pi_\theta\Vert \pi_0)}$ 刻画早期线性迁移区间 $G = c + m d$，并拟合峰值错率 $1-G_{\mathrm{peak}} = A\widetilde N_S^{-\alpha}(\widetilde N_T^{\mathrm{eff}})^{-\beta}(1-G_T^{\mathrm{eff}})^{\zeta}$。实测中 3B 学生峰值出现在 3B 教师而非 7B，0.5B 与 1.5B 学最大教师反而掉分；同时**严格区分三种后期现象**：回归（regression，过度模仿缺乏某能力的教师）、过优化（overoptimization，固定 prompt 上对教师拟合改善而任务分下跌）与崩塌（collapse，优化突发失败）。
- **Rethinking OPD（Li et al., 2026-04，`2604.13016v2`）**[^rethinking]：现象学拆分四种失败：无收益（`R1-1.5B ← R1-7B`）、负迁移（`JustRL-1.5B ← R1-7B` 回退）、思考模式不兼容（`Qwen3-1.7B-Base ← Qwen3-4B NT`）以及长窗后期失稳（`10K/15K` 后缀异常前传，兼涉 C）。核心归因是师生表征/思考模式对齐与重合度。
- **Every Coin Has Two Sides（Li et al., 2026-08，`2608.16647v3`）**[^coin]：受控实验揭示同源配对泛化更广、异源配对偏拟合训练分布，且多教师联合蒸馏存在明显的跨领域干扰（B 类多目标冲突）。

**关于“多题梯度冲突”的证据边界**：在现有 OPD 文献中，**跨领域/跨教师**（`2612.11322`、`2608.16647`）以及 **RL 奖励与蒸馏目标**（如混合训练梯度冲突）和 **跨分词器 span 对齐**的梯度冲突已有直接证据；但在**单领域、同分词器、同教师**条件下，把平台直接归因于“多题梯度冲突”的直接因果测量仍然稀缺，这正是需要与 `2611.08016` 的相干性（coherence）指标和本仓留一题跨题投影一起补齐的空白。

### 3.3 C 派：在线分布反馈、暴露偏差与失停/伪一致崩塌

这一派的核心共识是：**即使教师本身并非绝对不可达，在线自采样反馈本身也能通过跨前缀广播制造恶性正反馈，把学生推入不可恢复或高置信循环的分布陷阱。**

- **Hong et al. Learning Dynamics of OPD（2026-11，`2611.08016v1`）**[^hong]：建立最完整的 OPD 动力学反馈回路分析，将每步反馈拆成两段：**Conversion**（教师请求经切空间可达性与梯度相干性转化为参数运动）与 **Broadcast**（参数更新经跨前缀核改变其他前缀的预测与祖先访问概率）。其式 (8) 给出精确的四格交叉分解（固定状态拟合变化 vs 状态访问变化），式 (9) 将祖先访问与终局继续价值相连。核心实证包括：
    - 弱 `Qwen1.5B` 数学训练前 20 步，损失由 0.58 升至 0.85，其中访问分布变化贡献约 +0.455，固定状态拟合贡献约 −0.187（跨前缀广播压倒局部拟合）。
    - 第 100 步冻结 86 条决策前缀（表 8）：回答分支概率持续下滑，而“继续推理”分支的成功概率显著低于“直接回答”分支，两项一阶贡献同为负。
    - 第 41 批冻结前缀上损失可从 0.79 压至 0.06、熵从 4.99 降至 3.99，证明模型在退化前缀上依然能“学会拟合噪声”。
    - **Offline preparation**（离线预备）即使不显著提高即时留出准确率，也能重塑切空间几何与后续访问路径，让原本会退化的在线 OPD 转变为大幅提分。
- **R-OPD / Teaching a Moving Student（Hu et al., 2026-09，`2609.25048v2`）**[^replay]：在严格匹配轨迹与优化预算下揭示，短响应预算时当前策略采样占优，**长预算下排序反转为初始策略占优**；更关键的是，**冻结近期学生回放无效，只有切回初始学生 $S_0$ 回放有效**。作者提出梯度触发切换课程 R-OPD，在 8 个数学基准 × 3 种数据顺序上，`Qwen3-1.7B`（16K/32K）比持续在线 OPD 提升 **+2.81 / +6.15 pp**（`0.6B` +2.25 / +4.44，`8B ← 30B-A3B` 32K +4.05），且超过固定 40+20 切换 1.39–1.85 pp。
- **When Students Fail to Learn（Zhang et al., 2026-11，`2611.27125v1`）**[^whenfail]：揭示 **spurious agreement**（高重合 mass 但重复失停）、**student mode suppression**（在学会教师偏好词前先压死自身正确模态）、**EOS-token mismatch** 以及失配位置的跨位置梯度污染。提出 SFT 初始化与 **state-dependent KL routing**（按 top-$p$ 覆盖度在状态间切换 KL）。
- **KAT（Xin et al., 2026-06，`2606.09471v1`）**[^kat]：指出学生滑入不可恢复前缀后，教师也会在退化上下文上局部顺从，形成低 RKL 但无纠偏价值的 **low-KL agreement trap**。提出在线终止规则及时切断陷阱后缀。
- **When EOS Tokens Disagree（Yang et al., 2026-09，`2609.20511v1`）**[^eos]：专项定位终止动作错位导致的长度膨胀与无法停机。
- **OPSD（Zhao et al., 2026-01，`2601.18734v4`）与 AD-OPSD（Peng et al., 2026-07，`2607.10805v1`）**[^opsd][^adopsd]：OPSD 用特权真值上下文构造同参数自教师，理论上天然规避跨架构谱系差距（B）；但 AD-OPSD 证明即便在同参 OPSD 中，仍会出现 **Thinking Collapse**——原生中间推理/反思 token 密度急剧下降导致下游性能反向退化，说明**单靠消除 B 无法免除 C/D 类优化陷阱**。

### 3.4 D 派：散度目标、支持截断、估计器方差与局部可教性

这一派强调：**很多被归咎于“教师太强”或“在线采样有毒”的现象，根源在局部目标函数与估计器实现。**

- **TIDE / Mismatch Matters（Yu et al., 2026-08，`2608.09836v1`）**[^tide]：强失配配置（`Qwen3-1.7B-Base ← Qwen3-8B`）下，普通 sampled-token OPD 九基准 Avg@8 停在 **6.9%**（等于未训起点），平均长度飙至 **22,395**，无 boxed 答案率 **65.5%**；改用 TIDE 后升至 **20.3%**、长度降至 7,294、无答案率 5.4%。
- **Revisiting OPD（Fu et al., 2026-03，`2603.25562v2`）**[^revisiting]：`Qwen2.5-7B-Instruct ← OpenThinker3-7B` 上 sampled-token OPD 令 AIME24 从 13.3 降至 10.0；special-token mask 与 teacher-top-32 支持集即可显著修复（五项均分 36.4→40.7→41.5–41.7，注意开源基线与修复脚本存在 top-$p$ 1.0 vs 0.9 混杂）。
- **Systematic Study of Distillation Dynamics（Piskorz et al., 2026-09，`2609.35259v1`）**[^systematic]：在 **full-vocab** 条件下独立交叉 rollout 来源 × KL 方向 × 学习率（3 seeds）。结论是：**FKL 对 rollout 来源较稳健，RKL 对来源敏感得多**；KL 方向而非单一来源显著决定任务覆盖与遗忘。
- **Which Tokens, in What Order, and How Fast?（Strauss, Fowl & Razin, 2026-11，`2611.23397v1`）**[^order]：理论证明 sequence-level OPD 存在 **future agreement bias**（先学后段、前段甚至偏向教师低概率词）；同时证明 FKL 具有良好优化景观，而 **RKL 等 $f$-散度即使在师生相距很远时也会出现梯度消失**。
- **Token Teachability / TA-OPD（Wang et al., 2026-05，`2605.26844v1`）**[^teach]：用固定上下文诊断证明原始 KL 混杂了“学生局部支持内可学分歧”与“支持外不可兼容分歧”，提出仅在高可教性位置施加损失。
- **Reverse-KL Statistical Guarantees（Liu, Wei & Zimmert, 2026-10，`2610.30844v2`）**[^rktheory]：有限类 MDP 理论给出下界反例，证明仅凭历史学生前缀上的经验损失选策略会失败，必须同时控制动作反馈粒度（全动作 vs 采样）与轨迹重要性/损失截断。
- **FastOPD（Zhang et al., ACL Findings 2026，`2602.15260v1`）与 Flash-OPD（Chen et al., 2026-10，`2610.06105v1`）**[^fast][^flash]：前者通过截断前缀至预算上限节省 2–47× 生成 FLOPs，后者按累计师生 top-$k$ 低重合事件动态停采，将后段失效视作算力浪费与低价值监督边界。

---

## 4. 四大病因归因对照矩阵

下表按主因归属组织 24 项代表性工作。病因代码：**A** = 教师在学生前缀上 OOD/off-policy 导致监督不可靠；**B** = 容量/谱系/统计流形不可达与多教师梯度冲突；**C** = 在线分布反馈、暴露偏差与失停/伪一致崩塌；**D** = 散度方向、估计器方差、支持截断与跨位置污染。

| 论文（作者 / 年份 / 编号）                                          | 主因  | 次因 | 直接证据与关键数值                                                         | 核心 rollout / loss / teacher 解法                          | 主要盲区与混杂                                                                |
| :------------------------------------------------------------------ | :---: | :--: | :------------------------------------------------------------------------- | :---------------------------------------------------------- | :---------------------------------------------------------------------------- |
| **DAgger** (Ross et al., 2011)                                      |   C   |  —   | 无遗憾规约与误差累积界                                                     | 迭代查询当前策略访问状态上的专家标签                        | 隐含专家在任意学习者状态均可靠，忽略 A/B                                      |
| **GKD** (Agarwal et al., ICLR 2024, `2306.13649`)                   |   C   | B, D | 摘要/翻译/推理上学生自采样胜离线 KD                                        | 混合 rollout 比例 + FKL/RKL/广义 JSD                        | 未量化师生失配下教师前缀退化（A）                                             |
| **MiniLLM** (Gu et al., ICLR 2024, `2306.08543`)                    |   C   |  D   | 自由生成校准与长文本暴露偏差降低                                           | 序列级 RKL PG + teacher-mixed + 单步分解                    | 策略梯度与长度归一耦合，难分离状态与目标                                      |
| **DistiLLM** (Ko et al., ICML 2024, `2402.03898`)                   |   C   |  D   | 指令蒸馏提效达 4.3×                                                        | skew KLD + 自适应离策略学生样本缓冲                         | 聚焦效率与散度，未检验强失配崩塌                                              |
| **DistiLLM-2** (Ko et al., 2025, `2503.07067`)                      |   D   |  C   | 师生数据异构损失优于统一损失                                               | 对比式：教师 skew FKL + 学生 skew RKL                       | 需教师数据参与，未分离 A 与 B                                                 |
| **Thinking Machines OPD** (Lu et al., 2025-10)                      |   C   |  D   | 推理与个性化恢复比 RL 省算力                                               | 当前学生采样 + sampled-token RKL（零折扣）                  | 仅展示强对齐成功案例，未探失配边界                                            |
| **Teacher Hacking** (Tiapkin et al., ICML 2025, `2502.02671`)       |   C   |  —   | 固定数据上 teacher 距离降而 oracle 升                                      | 在线采样与提升数据多样性                                    | oracle 与教师分层设定难直接映射到高重合 LLM                                   |
| **Semi-OPD** (Zhao et al., 2026-10, `2610.11291`)                   | **A** | C, D | 17 对中 14 对胜，AUC 与 top-64 重合 $r=-0.73$；NT 教师熵升、T 双熵降       | 冻结初始 $S_0$ 轨迹，单次教师打分，重算当前学生 logprob     | **混杂 A/B/C/D**：重合率含谱系差，主实验为 sampled RKL，表 1/4 长度上限不对齐 |
| **SCOUT** (Huang et al., 2026-09, `2609.38360`)                     | **A** |  C   | AIME25 学生前缀越长教师续写越差且有熵缺口；数学均分 +2.2/+2.6              | 共训练中定期用 GRPO 在学生前缀上适配教师                    | 额外引入结果奖励（RLVR），与纯蒸馏信息不对等                                  |
| **SPTA** (Zhang et al., 2026-11, `2611.03133`)                      | **A** |  B   | 原教师 50% 前缀暴跌（4B: 60.99%→28.91%）；适配后学生 +3.78/+3.03/+0.82     | 蒸馏前用 RLVR 在随机学生前缀上训练教师恢复，再冻结做 OPD    | 同上引入 RLVR；且不同谱系增益差异大，未完全消除 B                             |
| **SFD / LGR** (Liu et al., 2026-05, `2605.30833`)                   | **A** |  C   | 长前缀下教师分布变平；7B 均分 +2.57、AIME26(39K) +4.92                     | LGR 奖励候选诱导的下一步教师置信度 + 熵触发树注意力         | 置信度升高可能来自教师更确信地顺着错误思路续写                                |
| **Guided-OPD** (Li et al., EMNLP 2026, `2606.15912`)                | **A** |  C   | 多轮智能体 PPL 随轮次飙升，三基准显著提分                                  | turn-level 师生混合 + 课程衰减教师接管率至 0                | 主要在多轮环境验证，单轮长 CoT 适用性待测                                     |
| **Relay-OPD** (Xu et al., 2026-07, `2607.26057`)                    | **A** |  C   | 反思词缺失触发接力，1.7B 八项均值优于 OPD/FastOPD                          | 教师接力反思段，学生续写；教师段也参与更新                  | 成本高达 Semi-OPD 的 35×，且依赖特定语言反思词                                |
| **IPD / CoRD** (Shi / Chen et al., 2026-09/11)                      | **A** |  C   | 插值与耦合 rollout 改善强弱差距下的状态覆盖                                | 逐 token 几何插值 / speculative maximal coupling            | 改变采样分布同时改变教师接触前缀，难拆 A/C                                    |
| **IW-OPD** (Xie et al., 2026-06, `2606.22600`)                      | **A** |  D   | 前 30% 匹敌全文、后 30% 几乎无收益；AIME25 最多 +6.9                       | 按累计师生 logprob 差归一化线性降权                         | 未区分后段“教师困惑”与“共同重复/无冗余价值”                                   |
| **Not All Teachers Reachable** (Jing et al., 2026-12, `2612.11322`) | **B** |  —   | self-RL KL=0.0016 (overlap 0.9816)；4B/8B KL=0.2907/0.1665；路由 KL=0.0036 | 几何混合过渡教师、多教师 domain-routed 蒸馏                 | 仅在自访问前缀上有限步估计，非全局不可表示性定理                              |
| **Vanishing Signals** (Zhao et al., 2026-10, `2610.11247`)          | **B** |  D   | 大教师损失仅降 25.1% vs self-RL 96.2%；CKA>0.985、参数变化 <0.1%           | 理论分析近邻局部恢复条件                                    | 未测 AdamW 预条件实际步长；数学访问项预测率仅 12–13/20                        |
| **Proximity over Strength** (Ma, 2026-11, `2611.38593`)             | **B** |  A   | 编程上 future-self 7.10→13.55，强教师跌破 4；数学领先 32B 教师 7.0 pp      | 按教师给初始学生 token 的平均 logprob 选教师                | 仅用对数概率代理近邻度，未拆解 A 与 B 的独立贡献                              |
| **Rethinking OPD** (Li et al., 2026-04, `2604.13016`)               | **B** | C, D | 拆分无收益、负迁移、模式不兼容与 10K/15K 长窗失稳                          | 教师轨迹 SFT 冷启动、模式与模板对齐                         | 默认实现为 student top-16 PG，混入 D 类支持截断                               |
| **Every Coin** (Li et al., 2026-08, `2608.16647`)                   | **B** |  C   | 同源迁移广、异源偏拟合，多教师有域间干扰                                   | 谱系匹配与单/多教师受控评估                                 | 以 sampled-token + top-16 overlap 为主，缺少流形级度量                        |
| **Bao et al. Scaling** (2026-09, `2609.32722`)                      | **B** |  C   | 5×5 网格 0.5B/1.5B 学最大教师掉分；幂律 $\beta<0$；区分回归/过优化/崩塌    | Delta-OPD、按有效规模选教师                                 | 共享 SFT 起点且单 seed；峰值口径不同于等步终点                                |
| **Hong et al. Dynamics** (2026-11, `2611.08016`)                    | **C** | B, A | 前 20 步访问项 +0.455 压过拟合项 −0.187；表 8 继续分支价值转负             | offline preparation 改善切空间几何与后续路径                | 离线预备改变初始化位置，未单独固定教师做 A 类干预                             |
| **R-OPD** (Hu et al., 2026-09, `2609.25048`)                        | **C** |  A   | 冻结近期回放无效、回放 $S_0$ 有效；1.7B 32K +6.15 pp                       | 梯度变化落入批内方差后切换至初始 $S_0$ 回放                 | 小题集（48 题）与重复更新，长预算效应受长度差异影响                           |
| **When Students Fail** (Zhang et al., 2026-11, `2611.27125`)        | **C** |  D   | 发现 spurious agreement、模式压制、EOS 失配与跨位置污染                    | SFT 初始化 + 按 top-$p$ 覆盖度的 state-dependent KL routing | 与 A/B 未做完全正交的因子交叉                                                 |
| **KAT / AD-OPSD** (Xin / Peng et al., 2026-06/07)                   | **C** |  D   | 低 KL 伪一致陷阱；OPSD 无谱系差仍现 Thinking Collapse                      | 在线截断陷阱后缀 / 保护原生反思行为                         | 反思词密度属启发式代理，非精确因果判据                                        |
| **TIDE / Revisiting** (Yu / Fu et al., 2026-08/03)                  | **D** |  C   | TIDE 救回 6.9%→20.3%；Revisiting mask+top-32 救回 AIME24                   | 散度重设计 / special-token mask / teacher-top-32            | Revisiting 开源基线存在 top-$p$ 混杂（1.0 vs 0.9）                            |
| **Systematic / Order / TA-OPD** (Piskorz / Strauss / Wang, 2026)    | **D** |  C   | Full-vocab 下 FKL 稳健、RKL 对来源敏感；RKL 可梯度消失                     | FKL / 避免未来一致偏置 / 过滤不可教分歧 token               | 理论与部分小模型设定尚待在长 CoT 强失配对上验证                               |

---

## 5. 共识、分歧与对看似矛盾结论的统一解释

### 5.1 领域已经形成的三项强共识

1. **“教师越强越好”在 OPD 中明确破产。** 从 `2609.32722`（负 $\beta$）、`2612.11322`（4B/8B 残差远高于 self-RL）、`2611.38593`（future-self 吊打更强教师）到 `2610.11291`（低重合 pair 大规模退化），跨多个家族与任务一致证实：**接近度/可达性优先级高于教师自身基准分数。**
2. **仅盯“当前训练前缀上的 KL 下降”是危险的误导信号。** `2611.08016` 展示退化前缀上损失仍能从 0.79 压至 0.06，`2606.09471` 与 `2611.27125` 展示低 KL 伪一致与高重合重复循环，`2609.32722` 严格区分“对 $p_0$ 位移”和“对教师拟合残差”。
3. **单纯追求“严格最新学生 on-policy”并非最优解，离线 $S_0$ 或适当预备有实质价值。** `2610.11291`、`2609.25048` 与 `2611.08016` 从三个角度汇合：在低对齐或早期阶段，先靠离线准备或回放高质量初始轨迹锚定状态分布，再视重合度/相干度切回在线更新，稳定性普遍高于从头裸跑 OPD。

### 5.2 四个看似矛盾的结论及其消解条件

| 表面冲突                                                             | 涉及论文                                 | 消解条件（对齐变量后无矛盾）                                                                                             |
| :------------------------------------------------------------------- | :--------------------------------------- | :----------------------------------------------------------------------------------------------------------------------- |
| **GKD/TML 强调在线，Semi-OPD 强调冻结 $S_0$**                        | `2306.13649`、`2025 TML` vs `2610.11291` | 对齐度与长度上限不同。高重合对（>80%）如 JustRL/Polaris/Cascade-2 在线仍占优或持平；低重合且长链失控时在线反噬           |
| **Teacher Hacking 说在线更好，Semi-OPD 说在线更差**                  | `2502.02671` vs `2610.11291`             | 评价目标与教师可靠性不同。前者固定“教师完全可靠且离线数据有限多样性”，测的是 oracle 距离；后者存在学生前缀漂移与失停循环 |
| **Semi-OPD 认为“静态短链更好”，R-OPD 认为“先在线后切回 $S_0$ 更好”** | `2610.11291` vs `2609.25048`             | R-OPD 证明冻结近期学生无效、只有初始有效，且短预算下在线占优、长预算下反转；两篇共同指向“$S_0$ 状态分布具备锚定价值”     |
| **Semi-OPD 说非思考教师熵升，思考对却双熵降**                        | `2610.11291` 附录 B                      | 思考模型存在长链重复/自我纠偏吸引子，后期主要死在 C/D 类高置信循环；非思考模型更多死在 A 类教师不确定区                  |

### 5.3 核心科学问题的直接裁决

针对“OPD 平台/吸收不动/退化崩塌到底是 A、B 还是 C”，当前最准确的证据判断是：

- **“后期退化、失停与崩塌”的主导机制是 A 与 C 的耦合，并被 D（sampled-token RKL、EOS 失配）大幅放大。** SCOUT 与 SPTA 证明了 A 的因果存在；Hong et al.、R-OPD 与 AD-OPSD（消除 B 后仍崩塌）证明了 C 的因果存在；Piskorz et al. 与 TIDE 证明 D 足以把本可学习的配对推入崩塌。
- **“早期平台与吸收不动（尤其在低噪声、固定前缀上依然留有高残差）”则更强地受 B（流形可达性、谱系近邻度与多域冲突）支配。** `2612.11322` 的同架构 self-RL 阳性对照（KL 0.0016 vs 0.2907/0.1665）是迄今最难被 A 或 C 推翻的 B 类证据。
- **当前文献最大的未决缺口在于：** 几乎所有 A 类论文（Semi-OPD、SCOUT、SPTA、SFD）都在 **sampled-token 或 top-$k$ RKL** 上实验，因而把 D 类噪声混进了 A；而绝大多数 B 类论文（`2612.11322`、`2610.11247`、`2609.32722`）都没有在**同一批学生前缀上替换为经学生前缀适配的教师**来剥离 A。

---

## 6. 给本仓（Full-Vocab OPD）的五项正交判别实验

充分利用本仓**全词表精确 RKL/FKL**（直接消去 D 类动作采样方差与支持截断偏差）的优势，在固定配对（例如 `Qwen3-1.7B ← Qwen3-4B-Instruct-2507` 与 `R1-Distill-1.5B ← JustRL-1.5B` 阳性对照）上可设计如下最小正交矩阵：

1. **剥离 A vs D（Full-vocab 下重跑 Semi-OPD 核心对照）**：严格对齐 4K/4K 与 16K/16K 训练上限，比较 `sampled-token` 与 `full-vocab RKL` 下的 `OPD vs Semi-OPD`。若换 full-vocab 后 Semi-OPD 优势大幅缩水，说明原论文相当一部分收益实为修复 D（动作采样方差与负压制）；若优势仍在，则确属 A/C 状态分布问题。
2. **因果剥离 A vs B（固定前缀 + SPTA 适配教师）**：在相同学生固定前缀银行上，对比“原教师”与“经学生前缀短程 RLVR 适配的教师”（并设任务级 RLVR 教师对照），同时测固定前缀残差与新题收益。若残差平台大幅下移，原平台主因为 A；若残差几乎不动且仍远高于 self-RL 基线，主因为 B。
3. **因果剥离 A vs C（同状态交叉评分 + 更新前后跨批次收益）**：按 `2611.08016` 式 (8) 在冻结的 $(S_0,\ S_t)$ 轨迹库上做四格交叉打分，并进一步测量“把更新 $\Delta\theta$ 同步给生成器后，下一批独立新题的净收益符号”，同时对比冻结 $S_0$、冻结中期 $S_{\mathrm{mid}}$ 与当前 $S_t$。若只有 $S_0$ 有效而 $S_{\mathrm{mid}}$ 无效，支持 R-OPD/轨迹质量退化机制；若所有前缀在教师熵不升的情况下仍触发失停，主因为 C（高置信反馈吸引子）。
4. **验证 B 类“多题梯度冲突”假说**：在单领域固定银行上，计算去同题项后的无偏跨题梯度内积估计 $\widehat C_{AG}$ 与奇异谱/相干度，对比 `self-RL`（已知可达）与 `跨规模/跨谱系强教师`。只有当“相同单位置 KL 下降可行，但跨题内积系统性转负”且在路由/分簇后显著消失时，才把平台归因于 B 类梯度冲突。
5. **验证 C 类 EOS 失停与“思考 vs 非思考”双熵分叉**：将终止动作（EOS）概率与非 EOS 条件分布拆开记录，并按 Semi-OPD 附录 B 同步追踪学生熵、教师熵与反思词密度，避免把思考模式的高置信重复误判为非思考模式的教师困惑。

---

### 参考文献

[^dagger]: Stephane Ross, Geoffrey Gordon, Drew Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS 2011. [PMLR](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)

[^gkd]: Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, Olivier Bachem. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. ICLR 2024 / arXiv:2306.13649v3. [arXiv](https://arxiv.org/abs/2306.13649)

[^minillm]: Yuxian Gu, Li Dong, Furu Wei, Minlie Huang. MiniLLM: On-Policy Distillation of Large Language Models. ICLR 2024 / arXiv:2306.08543v6 (2026-01). [arXiv](https://arxiv.org/abs/2306.08543)

[^distillm]: Jongwoo Ko, Sungnyun Kim, Tianyi Chen, Se-Young Yun. DistiLLM: Towards Streamlined Distillation for Large Language Models. ICML 2024 / arXiv:2402.03898v2. [arXiv](https://arxiv.org/abs/2402.03898)

[^distillm2]: Jongwoo Ko, Tianyi Chen, Sungnyun Kim, Tianyu Ding, Luming Liang, Ilya Zharkov, Se-Young Yun. DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs. arXiv:2503.07067v2 (2025). [arXiv](https://arxiv.org/abs/2503.07067)

[^tml]: Kevin Lu and Thinking Machines Lab. On-Policy Distillation. Thinking Machines Lab: Connectionism, 2025-10-27. [Blog](https://thinkingmachines.ai/blog/on-policy-distillation/)

[^hacking]: Daniil Tiapkin, Daniele Calandriello, Johan Ferret, Sarah Perrin, Nino Vieillard, Alexandre Ramé, Mathieu Blondel. On Teacher Hacking in Language Model Distillation. ICML 2025 / arXiv:2502.02671v1. [PMLR](https://proceedings.mlr.press/v267/tiapkin25a.html)

[^semi]: Siyan Zhao, Yonggan Fu, Jindong Jiang, Shih-Yang Liu, Song Bian, Byung-Kwan Lee, Sharath Turuvekere Sreenivas, Wenliang Dai, Hanrong Ye, Aditya Grover, Pavlo Molchanov. When Do We Need On-Policy Distillation? Distilling on Offline Student Rollouts Is Often Better. arXiv:2610.11291v1 (2026-10). [arXiv](https://arxiv.org/abs/2610.11291)

[^lightning]: Yecheng Wu, Song Han, Han Cai. Lightning OPD: Efficient Post-Training for Large Reasoning Models with Offline On-Policy Distillation. arXiv:2604.13010 (2026-04). [arXiv](https://arxiv.org/abs/2604.13010)

[^scout]: Langlin Huang, Hao Liu, Mononito Goswami, Xinyu Li, Prithwish Jana, Nikos Kanakaris, Patrick Blöbaum, Purak Jain. On the Off-Policy Teacher in On-Policy Distillation. arXiv:2609.38360v1 (2026-09). [arXiv](https://arxiv.org/abs/2609.38360)

[^spta]: Xue Zhang, Songming Zhang, Yunlong Liang, Fandong Meng, Yufeng Chen, Jinan Xu. Meet Students Where They Are: Student-Prefix Teacher Adaptation for On-Policy Distillation. arXiv:2611.03133v1 (2026-11). [arXiv](https://arxiv.org/abs/2611.03133)

[^sfd]: Yanjiang Liu, Jie Lou, Xinyan Guan, Yuqiu Ji, Hongyu Lin, Ben He, Xianpei Han, Le Sun, Xing Yu, Yaojie Lu. Your Teacher Can't Help You Here: Combating Supervision Fidelity Decay in On-Policy Distillation. arXiv:2605.30833v1 (2026-05). [arXiv](https://arxiv.org/abs/2605.30833)

[^guided]: Gengsheng Li, Mao Zheng, Mingyang Song, Ruiqi Liu, Tianyu Yang, Jie Sun, Qiyong Zhong, Haiyun Guo, Junfeng Fang, Dan Zhang, Jinqiao Wang. On-Policy Distillation with Curriculum Turn-level Guidance for Multi-turn Agents. EMNLP 2026 / arXiv:2606.15912v3. [arXiv](https://arxiv.org/abs/2606.15912)

[^relay]: Haolei Xu, Xiaowen Xu, Haiwen Hong, Zixuan Ni, Hongxing Li, Yiwen Qiu, Weiming Lu, Yongliang Shen. Pass the Baton: Trajectory-Relayed On-Policy Distillation. arXiv:2607.26057v2 (2026-07 / 2026-11). [arXiv](https://arxiv.org/abs/2607.26057)

[^ipd]: Youxu Shi, Yifan Sun, Dacheng Yin, Haomiao Tang, Guangting Wang, Fengyun Rao, Jing Lyu, Dong Liu. Interpolated Policy Distillation: A Controllable Continuum Between Off-Policy and On-Policy Distillation. arXiv:2609.37170v1 (2026-09). [arXiv](https://arxiv.org/abs/2609.37170)

[^cord]: Guhan Chen, Bohan Li, Jun Rao, Hejin Wang, Songtao Tian, Yexin Xie, Xiaojun Meng, Peng Yuan, Jiansheng Wei, Xuebo Liu, Zixiong Yu. CoRD: Coupled Rollouts Fill the Blind Spot of On-Policy Distillation. arXiv:2611.07959v1 (2026-11). [arXiv](https://arxiv.org/abs/2611.07959)

[^propose]: Sirui Chen, Yunzhe Qi, Haobo Xu, Jiaru Zou, Mengting Ai, Zihao Li, Jingrui He. Proposing Better Rollouts for On-Policy Distillation. arXiv:2610.36477v2 (2026-10). [arXiv](https://arxiv.org/abs/2610.36477)

[^ac]: Jingang Zhou, Yuyi Zhou, Haiyang Guo, Xukai Wang, Shuai Feng, Sirui Gao, Jian Xu, Qingpei Guo, Xu-Yao Zhang. Teacher Should Think Ahead: Adaptive Continuations for Reliable On-Policy Distillation. arXiv:2609.22254v1 (2026-09). [arXiv](https://arxiv.org/abs/2609.22254)

[^iw]: Yan Xie, Sijie Zhu, Tiansheng Wen, Bo Chen, Yifei Wang. On the Position Bias of On-Policy Distillation. arXiv:2606.22600v3 (2026-06). [arXiv](https://arxiv.org/abs/2606.22600)

[^manifold]: Mohan Jing, Yue Yang, Kaili Zhang, Bo Tang, Tao Liu, Weiqing Li. Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation. arXiv:2612.11322v1 (2026-12). [arXiv](https://arxiv.org/abs/2612.11322)

[^vanish]: Lei Zhao, Qichao Zhao, Bowen Zuo, Qishi Zhan. Why On-Policy Distillation Sometimes Fails: Vanishing Learning Signals. arXiv:2610.11247v1 (2026-10). [arXiv](https://arxiv.org/abs/2610.11247)

[^proximity]: Zhiyuan Ma. Proximity over Strength in On-Policy Distillation: Evidence from Teacher Swaps in Code and Math. arXiv:2611.38593v1 (2026-11). [arXiv](https://arxiv.org/abs/2611.38593)

[^scaling]: Yuntai Bao, Qinfeng Li, Guoqing Jiang, Liwei Chen, Zhiheng Qin, Xuanping Li, Wenqi Zhang, Xuhong Zhang. Scaling Properties of Same-Family On-Policy Distillation. arXiv:2609.32722v1 (2026-09). [arXiv](https://arxiv.org/abs/2609.32722)

[^rethinking]: Yaxuan Li, Yuxin Zuo, Bingxiang He, Jinqian Zhang, Chaojun Xiao, Cheng Qian, Tianyu Yu, Huan-ang Gao, Wenkai Yang, Zhiyuan Liu, Ning Ding. Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe. arXiv:2604.13016v2 (2026-04). [arXiv](https://arxiv.org/abs/2604.13016)

[^coin]: Zhaoyi Li 等。Every Coin Has Two Sides: On the Dual Nature of Generalization in On-Policy Distillation of Large Language Models. arXiv:2608.16647v3 (2026-08 / 2026-10). [arXiv](https://arxiv.org/abs/2608.16647)

[^hong]: Guan Zhe Hong, Sumeet Ramesh Motwani, Liang Chen, Yangchen Pan, Junchi Yu, Jialin Yu, Philip Torr, Yi Ren. Learning Dynamics of On-Policy Distillation. arXiv:2611.08016v1 (2026-11). [arXiv](https://arxiv.org/abs/2611.08016)

[^replay]: Lingxiang Hu, Tianle Xia, Yiding Sun, Ming Xu, Linfang Shang, Lan Xu, Ning Zheng, Wei Xu, Jie Jiang. Teaching a Moving Student: Rethinking the Curriculum of On-Policy Distillation. arXiv:2609.25048v2 (2026-09). [arXiv](https://arxiv.org/abs/2609.25048)

[^whenfail]: Xinnan Zhang, Zeyi Liao, Siliang Zeng, Zhongruo Wang, Jiaxiang Li, Xinyan Zhao, Huan Sun, Mingyi Hong. When Students Fail to Learn from Teachers: Learning Dynamics of On-Policy Distillation. arXiv:2611.27125v1 (2026-11). [arXiv](https://arxiv.org/abs/2611.27125)

[^kat]: Haoran Xin, Anhao Zhao, Ying Sun, Jin Li, Xiaoyu Shen, Hui Xiong. Escaping the KL Agreement Trap in On-Policy Distillation. arXiv:2606.09471v1 (2026-06). [arXiv](https://arxiv.org/abs/2606.09471)

[^eos]: Yuxiao Yang, Tianrun Yu, Shangzhe Li, Kaixiang Zhao, Xuchao Zhang, Chetan Bansal, Huaxiu Yao, Taylor W. Killian, Weitong Zhang. When EOS Tokens Disagree: Understanding Length Inflation in On-Policy Distillation. arXiv:2609.20511v1 (2026-09). [arXiv](https://arxiv.org/abs/2609.20511)

[^opsd]: Siyan Zhao, Zhihui Xie, Mengchen Liu, Jing Huang, Guan Pang, Feiyu Chen, Aditya Grover. Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models. arXiv:2601.18734v4 (2026-01 / 2026-11). [arXiv](https://arxiv.org/abs/2601.18734)

[^adopsd]: Keqin Peng, Chen Li, Yuanxin Ouyang, Yancheng Yuan, Liang Ding. Diagnosing and Mitigating Thinking Collapse in On-Policy Self-Distillation. arXiv:2607.10805v1 (2026-07). [arXiv](https://arxiv.org/abs/2607.10805)

[^tide]: Zichao Yu, Chengzhi Yu, Shengze Xu, Yujin Han, Bingqing Jiang, Xu Wang, Difan Zou. Mismatch Matters: On-Policy Distillation Beyond Token Agreement. arXiv:2608.09836v1 (2026-08). [arXiv](https://arxiv.org/abs/2608.09836)

[^revisiting]: Yuqian Fu, Haohuan Huang, Kaiwen Jiang, Jiacai Liu, Zhuo Jiang, Yuanheng Zhu, Dongbin Zhao. Revisiting On-Policy Distillation: Empirical Failure Modes and Simple Fixes. arXiv:2603.25562v2 (2026-03 / 2026-04). [arXiv](https://arxiv.org/abs/2603.25562)

[^systematic]: Julianna Piskorz, Antonin Berthon, Mihaela van der Schaar. On-Policy or Off-Policy Learning? A Systematic Study of Distillation Dynamics. arXiv:2609.35259v1 (2026-09). [arXiv](https://arxiv.org/abs/2609.35259)

[^order]: Hubert Strauss, Liam Fowl, Noam Razin. Which Tokens, in What Order, and How Fast? A Theoretical Analysis of On-Policy Distillation Objectives. arXiv:2611.23397v1 (2026-11). [arXiv](https://arxiv.org/abs/2611.23397)

[^teach]: Yuanyi Wang, Su Lu, Yanggan Gu, Pengkai Wang, Yifan Yang, Zhaoyi Yan, Congkai Xie, Jianmin Wu, Hongxia Yang. Not All Disagreement Is Learnable: Token Teachability in On-Policy Distillation. arXiv:2605.26844v1 (2026-05). [arXiv](https://arxiv.org/abs/2605.26844)

[^rktheory]: Haolin Liu, Chen-Yu Wei, Julian Zimmert. Reverse-KL Policy Distillation: Statistical Guarantees and Limits. arXiv:2610.30844v2 (2026-10). [arXiv](https://arxiv.org/abs/2610.30844)

[^fast]: Dongxu Zhang, Zhichao Yang, Sepehr Janghorbani, Jun Han, Andrew Ressler II, Qian Qian, Gregory D. Lyng, Sanjit Singh Batra, Robert E. Tillman. Fast and Effective On-policy Distillation from Reasoning Prefixes. ACL 2026 Findings / arXiv:2602.15260v1. [arXiv](https://arxiv.org/abs/2602.15260)

[^flash]: Wei Chen, Junle Chen, Yitong Yang, Zhaoyang Xu, Jiaxin Lin, Yuxuan Liang, Xiaofang Zhou, Kai Wang, Rui Chen. Flash-OPD: Fast On-Policy Distillation. arXiv:2610.06105v1 (2026-10). [arXiv](https://arxiv.org/abs/2610.06105)
