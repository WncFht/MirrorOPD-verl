# Token 筛选与长度截断文献综合：底层本质与跨配对框架

[总览](README.md) · [宏观动态](training.md) · [微观构成](token-composition.md) · [平台本质](plateau-essence.md) · [几何与干涉](geometry.md) · [干预验证](controls.md) · [学习率与破局](lr-and-solutions.md)

**核心结论**：围绕 OPD 的 token 筛选、加权、前缀截断与数据复用（Semi-OPD、Rethinking OPD、TIP、Prune-OPD、Flash-OPD、ADWIN、STOPD、SH-OPD 等 26 篇工作），表面上提出了五花八门的启发式，底层都在回答同一个问题——**如何在受限流形上，把有限的共享参数更新预算分配给“可纠正、可迁移、尚不冗余”的状态，同时保住完成态覆盖且不震伤已对齐位置**。结合[后期平台的本质](plateau-essence.md)中的可实现性轴（$q \in \mathcal{M}_\Theta$ vs $q \notin \mathcal{M}_\Theta$），看似矛盾的文献结论可以全部收束到同一张跨配对坐标系内。

![JustRL R128 对后段未监督位置的 95%–98% 迁移保留，以及 6 种共同前缀策略下 JustRL 与 Qwen 的绝对平台离散度对照](figures/v2/fig5_prefix_transfer_and_dispersion.png)

---

## 1. 全景分类图谱：按实际改动的优化对象分组

将固定状态代理目标写为统一坐标（用于给各论文定位，非某篇论文原式）：

$$
L(\theta)=\mathbb{E}_{h\sim d_{\rm source}}\!\left[\frac{m(h)\,w(h)}{\mathcal{Z}}\,D\bigl(p_\theta(\cdot\mid h),\, q(\cdot\mid h)\bigr)\right],
$$

其中 $d_{\rm source}$ 控制轨迹与状态来源，horizon 控制生成或监督截点，$m(h), w(h)$ 控制序列内位置掩码与权重，$D$ 控制单位置词表分布的纠错几何。各文献按主要作用层归类如下：

### A. 轨迹采样、状态覆盖与动力学诊断

| 论文与来源                        | 核心判据 / 信号                        | 具体操作或对象                                      | 主要结论                                                                            | 边界与局限                                                                           |
| :-------------------------------- | :------------------------------------- | :-------------------------------------------------- | :---------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------- |
| **Semi-OPD**[^semiopd26]          | 初始师生 output-token overlap          | 缓存初始 student 离线 rollout 替代反复在线重采样    | 14/17 师生对优于标准 OPD（最高 +13.6% acc、11.4× 加速）                             | 低重合/失配对受益最大，高重合对仍利好标准 OPD；最高分汇总跨不同 cap/ckpt，非普适优胜 |
| **Rethinking OPD I**[^rethink1]   | 高概率 overlap set、师生熵差、深度退化 | 剖析 OPD 机制并做 overlap-only 监督对照             | top-k 重合率约 72%→>91%；共享集承载 97%–99% 概率质量，仅监督共享集可追平 full top-k | 失败多因思维模式不兼容或局部支撑失配；不意味着共享集之外候选永远无用                 |
| **Rethinking OPD II**[^rethink2]  | 状态覆盖饱和度                         | 极限 one-shot OPD（仅用 1 条训练题）                | 单题早期覆盖约 71.5% 状态，可恢复 full-data 大部分收益                              | 揭示 OPD 常“数据过喂而算法受限”；状态覆盖不等于语义知识完备                          |
| **Rethinking OPSD**[^rethinkopsd] | 长视野自蒸馏稳定性                     | 剖析 thinking 模型 on-policy self-distillation 退化 | 含特权上下文的自蒸馏在长推理中仍会退化失稳                                          | 自蒸馏教师随训练漂移，不同于外部冻结教师                                             |
| **PG-OPD**[^pgopd26]              | 前缀相容性探针                         | 用早期前缀探针筛选整条高价值轨迹                    | 将长生成与密集监督集中到高重合轨迹                                                  | 属于轨迹级 sample selection，与单轨迹 horizon 截断需区分                             |

### B. 序列长度 Horizon：截断生成或监督范围

| 论文与来源                       | 核心判据 / 信号                    | 具体操作                                                               | 主要结论                                          | 边界与局限                                                                                              |
| :------------------------------- | :--------------------------------- | :--------------------------------------------------------------------- | :------------------------------------------------ | :------------------------------------------------------------------------------------------------------ |
| **Prefix OPD**[^prefixopd26]     | 推理前缀长度                       | 提前停生成，仅在推理前缀蒸馏                                           | 短前缀可追平全长 OPD，FLOPs 最高降 47×            | 加速含 rollout 节约；不同于任意位置非连续 mask                                                          |
| **ESR**[^esr26]                  | sweep 选定固定长度 $N$             | 固定仅监督前 $N$ 个 response tokens                                    | 短前缀保留主要任务收益                            | STOPD Appendix F 指出极短 ESR100 会因漏结束态引发长度与触顶率飙升                                       |
| **TOPD / POPD**[^topd26h]        | 固定长度或训练进度                 | TOPD 固定截断；POPD 随进度扩长                                         | 短到长课程可降成本                                | 与近端算法 **TOP-D**[^topdtr26] 是完全不同的论文；future log-ratio 分析不能照搬到固定历史 full-vocab KL |
| **ADWIN**[^adwin26]              | prefix/full 方向余弦 $\rho$        | 异步 full probe 审计方向，选 $\rho\ge\sqrt{2}/2\approx 0.707$ 最短窗口 | 前缀方向保留全长方向大部分局部二次效用            | 0.707 属几何 SNR 判据而非准确率保证；论文明确列出 final-answer 与 closure 等后段需求                    |
| **Prune-OPD**[^pruneopd26]       | 局部 top-k overlap 累计坏事件      | 线性衰减可靠性权重并动态伸缩长度预算                                   | 缓解长推理 prefix drift，训练时间降 37%–68%       | 含基础权重，可靠性归零不等于清零；测的是师生相容性而非 behavior 陈旧度                                  |
| **Flash-OPD**[^flashopd26]       | 累计低 overlap 事件与近期事件率    | 边生成边按预测间隔验证，达预算即单条早停                               | 2.23–7.52× 端到端加速且不掉分                     | 实际达预算才停；加速主要来自省掉后续 rollout 生成                                                       |
| **Adaptive FastOPD**[^fastopd26] | 末端 chunk 多信号 EMA 平台         | 相对基线归一化，平台且长度充分时扩长                                   | 短到长多信号自适应控制                            | 训练信号平台不保证 heldout 或任务准确率同步上升                                                         |
| **STOPD**[^stopd26]              | 逐轨迹随机 cutoff 与保留概率 $p_t$ | 随机截断 + 逆概率加权（IPW）                                           | 保留深位置曝光下加速更新 1.2–1.8×                 | 期望无偏仅针对给定梯度和，不覆盖随机分母归一化与 Adam 非线性                                            |
| **SH-OPD**[^shopd26]             | 幂律随机 horizon                   | batch 共用随机长度，低频保留深位置监督                                 | 固定 block 对照中后段自身 discrepancy 仍可降 ~92% | 无 IPW，实质重配位置权重；证明“后段可学但信号冗余”而非“后段无用”                                        |

### C. 逐位置选择与加权：保留完整上下文，重配监督权重

| 论文与来源                           | 核心判据 / 信号                    | 具体操作                                         | 主要结论                                          | 边界与局限                                                                                                              |
| :----------------------------------- | :--------------------------------- | :----------------------------------------------- | :------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------- |
| **TIP**[^tip26]                      | 学生熵 × 师生散度双轴              | Soft-OR 保留高熵与低熵高散度词，过滤低熵低散度词 | 保留 10%–50% token 持平或超越全量，降显存 47%–58% | 本仓 348.6 万位置验证显示，净 $\Delta\mathrm{TV}$ 几乎全来自高散度区（23.6% 占 98%），高熵低散度（13.6%）净贡献仅 0.39% |
| **Position Bias / IW-OPD**[^iwopd26] | 累计 sampled-token 绝对 logprob 差 | 保留基础权重的重要性重加权                       | 该设置下前 30% 追平全长，后 30% 单独训练收益极低  | 非物理裁短执行；“后 30% 单独任务收益低”不等同于固定状态下 KL 不可降                                                     |
| **SelecTKD**[^selectkd25]            | 教师对学生提议词的验证             | greedy Top-k / Spec-k 拒绝位置 mask 或降权       | 验证相容位置有直接先例                            | 仅验单个采样词，不同于全词表 TopK 交集与参数梯度效用                                                                    |
| **TSD-KD**[^tsdkd26]                 | 师生不确定性差                     | 候选重排 + 软 gate + 选择性熵正则                | 学生中心选择性监督改善传递                        | 同时改动候选与目标，收益不可全归因于 mask                                                                               |
| **NAT**[^nat26] & **Rho-1**[^rho124] | 随机保留 IPW / excess CE loss      | 非连续位置 loss mask（完整 causal forward）      | 证明任意位置 mask 在 RL 与预训练可行              | 完整前向仍需执行，mask 比例不线性等于 FLOPs 节约                                                                        |

### D. 词表级几何、方向与稳健外层：改变同一位置及跨位置的纠错力

| 论文与来源                  | 核心判据 / 信号                    | 具体操作                                                       | 主要结论                                        | 边界与局限                                                            |
| :-------------------------- | :--------------------------------- | :------------------------------------------------------------- | :---------------------------------------------- | :-------------------------------------------------------------------- |
| **ToDi**[^todi25]           | 词表项级师生概率比                 | 在词表维度混合 FKL/RKL                                         | 按词表项失配类型调节梯度                        | “token-wise”指词表候选维，不是序列位置筛选                            |
| **EOPD**[^eopd26]           | 教师熵 $H(q)>\tau$                 | 高教师熵位置补入 FKL 项                                        | 兼顾模式聚焦与覆盖                              | 教师高熵无法捕获学生低熵盲目自信错误                                  |
| **BinaryOPD**[^binaryopd26] | sampled-token log-ratio 符号       | $\pm 1$ 方向替代原始幅值（期望对应变分 TV）                    | 证明方向比极端幅值更关键                        | 仍乘 $p_v$，低 $p$ 饱和且 0 点不平滑                                  |
| **TIDE**[^tide26]           | student-excess 与 student-deficit  | 有界 Hellinger shaping + teacher top-k deficit 注入            | 强失配时只训一致位置偏弱，补缺口收益明显        | 重复错误前缀可出现 100% top-1 一致与极低 KL，局部相容性不是正确性证明 |
| **LSPD**[^lspd26]           | sampled-token log-ratio 残差 $d_t$ | 最小二乘 / Huber 惩罚 $\rho(d_t)$ − 熵正则，支持 replay buffer | off-policy 复用以 ~25% rollout 追平 vanilla OPD | 作用于单采样词标量残差，无全词表散度与滚动近端锚点                    |

---

## 2. 穿透术语的四个底层本质

剥离各论文的方法名，上述 26 篇文献与本仓实证共同指向四个相互耦合的底层机制：

### 本质一：信息稀疏发生在三个互不等价的维度

1. **词表支持稀疏**（Rethinking OPD I）：单位置上少量高概率共享词承载 97%–99% 概率质量；
2. **序列位置稀疏**（TIP、本仓[微观构成](token-composition.md)）：约 60% 位置初始已基本对齐，Qwen 上 17%–23% 的高散度强梯度位置扛走 80%–98% 净 $\Delta\mathrm{TV}$；
3. **参数更新方向冗余**（ADWIN、SH-OPD、Rethinking OPD II）：不同位置乃至不同题目推动高度重叠的共享参数子空间。

更严格的“有效学习”判据是某位置对目标的一阶效用 $s_i = g_{\rm ref}^\top P g_i$——高 KL、高熵或高局部梯度范数都不是 $s_i>0$ 的充分条件。

### 本质二：短前缀有效是四股力量叠加的结果

“只留前 1k / 前 30% 几乎不掉分”绝非单一原因，而是四股力量的不同组合：

1. **前后段方向同质化与跨位置迁移**（ADWIN、SH-OPD、顶部 Fig 5 Panel A）：后段照样可学，但大部分通用推理与措辞修正方向已被前段覆盖。本仓 JustRL `R128` 实测证明，仅监督极短预算仍能在完全未监督的 `>=1024` 后段保留 Full **`97.8%`** 的 $\Delta\mathrm{RKL}$ 和 **`95.4%`** 的 $\Delta\mathrm{TV}$；
2. **低相容路径的漂移削减**（Semi-OPD、Prune-OPD、Flash-OPD）：当师生初始重合低、长上下文使学生进入教师陌生区域时，截去漂移后缀可直接削减有害梯度；
3. **长度再分配**：在 `token-mean` 聚合下，单条回答权重正比于长度 $T_n$，少数 10k–16k 长回答垄断梯度；统一截断到 $H$ 后权重变为 $\min(T_n,H)$，即便没筛掉任何“坏 token”也把题目预算拉匀。本仓 `Top16 matched-R512` 与等总量固定 cap 的 mask Jaccard 高达 **`94.51%`**（与 R512 仅 `82.98%`），是最直接的证据；
4. **归一化与步幅变化**：分母改为仅除保留 token 数会同步改变有效步长与 AdamW 二阶矩。

### 本质三：永久删尾的共同盲区是完成状态覆盖缺口

全词表 OPD 里，早期前缀每个状态虽都有 `<eos>` 词表项的监督，但**早期学习“现在不该停”不等于在答案完成态学习“此刻应该停”**。本仓跨配对对比给出最尖锐的对照：

- **近同源 JustRL**：学生基座已共享教师收尾习惯，`R512` 的 AIME24 24k 触顶率仅 `0.42%`（Full 为 `0.21%`），仅极端 `R128` 微增至 `3.75%`；
- **跨模式 Qwen**：学生需重新习得 4B-Instruct 收尾节奏，`R256 / R512 / R1024` 在固定前缀各 decile 略胜 Full，AIME24 触顶率却从 `0.83%` 暴涨至 **`28.54% / 34.17% / 43.33%`**（与 STOPD Appendix F 对 ESR100 的观察一致）。

这也解释了 STOPD 与 SH-OPD 为何坚持以随机 horizon 保留低频深位置曝光，以及完整轨迹上的稳健降权（`RProx-Bhatt`）为何比硬删尾更安全。

### 本质四：已对齐位置不是纯噪音，而是共享参数的恢复力

在共享参数空间里，低损失已对齐位置的小梯度并非可以随手清零的冗余项——它扮演着拉住旧表示不漂移的恢复力。本仓 Head 护栏实测表明，粗暴清零对齐区再归一化（`deadzone_unit_norm`），反而使已对齐组的一阶受损率从 `16.15%` 反弹至 **`38.56%`**（详见[干预闭环](controls.md#22-真实-qwen-lm-head-护栏与单位方向基准)）。

---

## 3. 近同源 vs 跨模式统一框架：调和文献矛盾并接通平台理论

结合顶部 Fig 5 Panel B（6 种共同前缀策略 `Full / R256 / R512 / R1024 / Top16 / Soft` 在 `u160` 的跨策略绝对离散度）与[后期平台的本质](plateau-essence.md)中的可实现性轴，真正决定方法胜负的是四项可测量条件：**初始支持相容性、推理/停止模式兼容度、共享参数可迁移性、教师能力增量**。

- **跨策略平台离散度的实证对照（Fig 5 Panel B）**：在 6 种共同前缀策略上，跨模式 Qwen 的终点 RKL 绝对跨度达 **`9.6 / 19.6` milli-nats**（`initial256 / teacher64`），是近同源 JustRL（**`3.0 / 2.6` milli-nats**）的 **3.2–7.5 倍**（完整统计见 [p2_prefix_dispersion.csv](data/plateau-essence/p2_prefix_dispersion.csv)）。越接近可实现（$q \in \mathcal{M}_\Theta$），换策略 $\mu$ 对平衡点的影响越小；越远离可实现（$q \notin \mathcal{M}_\Theta$），$\theta^*(\mu,\ell)$ 对策略和预算的选择越敏感。

| 初始相容区间                      | 代表案例                                                                 | 动力学与平台表现                                                                                                                          | 最适配的方法组合                                                                                      |
| :-------------------------------- | :----------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------- |
| **高重合 + 同模式 + 明确增量**    | JustRL（初始 top-1 `91.5%`，RKL `0.069`，零饱和）                        | 更新高度同向（raw Head `cos(E,L)` `+0.19~+0.30`），160u 吸收 92%+，误伤仅 `1.5%`，跨策略绝对极差仅 `2.6–3.0` milli-nats，删尾几乎不伤 EOS | 标准 OPD 即极强；适度前缀预算（如 `R512`）因方向冗余即可省算力且几乎无副作用                          |
| **中等重合 + 跨尺寸/跨模式**      | Qwen 1.7B←4B-Instruct（初始 top-1 `84.0%`，RKL `0.471`，双高区 `17.9%`） | 后段可学但共享参数干涉剧烈（末期相消 95%–96%，误伤 11%–18%），硬删尾触发 34–52× 触顶率飙升                                                | 仅截断无法破平台且伤收尾；需有界对称几何 + 跨位置平方根降权 + 滚动近端锚点（`RProx-Bhatt`）或随机留尾 |
| **低重合 + 模式失配且随深度恶化** | Semi-OPD 低 overlap 配对、严重跨系列蒸馏                                 | 在线刷新 rollout 把学生带入教师陌生区域，后缀梯度变噪                                                                                     | Semi-OPD（离线初始 rollout）、Prune/Flash-OPD 相容性截断，或先离线 SFT 桥接                           |
| **局部高重合但陷入错误循环**      | TIDE 重复错误前缀案例                                                    | 师生一起续写错误历史，top-1 接近 100%、KL 极低                                                                                            | 单纯 overlap/KL 筛选失效，须结合任务结果、重复检测或外部正确轨迹诊断                                  |

在这一框架下，三组看似打架的文献结论瞬间调和：

- **SH-OPD（后段可降 92%）**测的是固定状态下后段分布的**直接可拟合性**；
- **IW-OPD（后 30% 单独训练收益低）**测的是特定配方下后段监督的**独立任务边际收益**；
- **Semi-OPD（缓存初始 rollout 更优）**测的是低重合对上**在线刷新访问分布是否划算**。

三件事完全可以同时成立：后段自身可拟合、其通用更新方向大部分已被前段覆盖、而低重合对继续刷新长轨迹又会引入更偏离的访问状态。

---

## 参考文献

[^semiopd26]: Siyan Zhao, Yonggan Fu, et al. When Do We Need On-Policy Distillation? Distilling on Offline Student Rollouts Is Often Better (Semi-OPD). arXiv 2026. [arXiv:2610.11291](https://arxiv.org/abs/2610.11291)

[^rethink1]: Yaxuan Li, Yuxin Zuo, Bingxiang He, Zhiyuan Liu, Ning Ding, et al. Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe. TMLR / arXiv 2026. [arXiv:2604.13016](https://arxiv.org/abs/2604.13016)

[^rethink2]: Fu, et al. Rethinking On-Policy Distillation of Large Language Models II: One Training Example. arXiv 2026. [arXiv:2609.04172](https://arxiv.org/abs/2609.04172)

[^rethinkopsd]: Rethinking On-Policy Self-Distillation for Thinking Models. arXiv 2026. [arXiv:2607.05184](https://arxiv.org/abs/2607.05184)

[^pgopd26]: Zhao, et al. Prefix-Guided On-Policy Distillation: Mining Golden Trajectories from Rollouts (PG-OPD). arXiv 2026. [arXiv:2606.21994](https://arxiv.org/abs/2606.21994)

[^prefixopd26]: Zhang, et al. Fast and Effective On-policy Distillation from Reasoning Prefixes. arXiv 2026. [arXiv:2602.15260](https://arxiv.org/abs/2602.15260)

[^esr26]: Less is More: Early Stopping Rollout for On-Policy Distillation (ESR). arXiv 2026. [arXiv:2605.27028](https://arxiv.org/abs/2605.27028)

[^topd26h]: Are Full Rollouts Necessary for On-Policy Distillation? (TOPD / POPD). arXiv 2026. [arXiv:2605.31490](https://arxiv.org/abs/2605.31490)

[^topdtr26]: Trust Region Policy Distillation (TOP-D). arXiv 2026. [arXiv:2607.04751](https://arxiv.org/abs/2607.04751)

[^adwin26]: ADWIN: Adaptive Windows for Horizon-Aware On-Policy Distillation. arXiv 2026. [arXiv:2605.28396](https://arxiv.org/abs/2605.28396)

[^pruneopd26]: Zhicheng Yang, Zhijiang Guo, Yifan Song, et al. Prune-OPD: Efficient and Reliable On-Policy Distillation for Long-Horizon Reasoning. arXiv 2026. [arXiv:2605.07804](https://arxiv.org/abs/2605.07804)

[^flashopd26]: Wei Chen, Junle Chen, Yitong Yang, et al. Flash-OPD: Fast On-Policy Distillation. arXiv 2026. [arXiv:2610.06105](https://arxiv.org/abs/2610.06105)

[^fastopd26]: Adaptive FastOPD. arXiv 2026. [arXiv:2607.29494](https://arxiv.org/abs/2607.29494)

[^stopd26]: Does On-Policy Distillation Need to Complete Every Rollout? (STOPD). arXiv 2026. [arXiv:2610.21337](https://arxiv.org/abs/2610.21337)

[^shopd26]: Rethinking Supervision Scaling in On-Policy Distillation: From Dense Supervision to Stochastic Horizons (SH-OPD). arXiv 2026. [arXiv:2611.20687](https://arxiv.org/abs/2611.20687)

[^tip26]: Yuanda Xu, Hejian Sang, Zhengze Zhou, et al. TIP: Token Importance in On-Policy Distillation. arXiv 2026. [arXiv:2604.14084](https://arxiv.org/abs/2604.14084)

[^iwopd26]: Xie, et al. On the Position Bias of On-Policy Distillation (IW-OPD). arXiv 2026. [arXiv:2606.22600](https://arxiv.org/abs/2606.22600)

[^selectkd25]: SelecTKD. arXiv 2025. [arXiv:2510.24021](https://arxiv.org/abs/2510.24021)

[^tsdkd26]: Explain in Your Own Words (TSD-KD). arXiv 2026. [arXiv:2603.13260](https://arxiv.org/abs/2603.13260)

[^nat26]: NAT: Not All Tokens are Needed. arXiv 2026. [arXiv:2603.06619](https://arxiv.org/abs/2603.06619)

[^rho124]: Zhenghao Lin, et al. Rho-1: Not All Tokens Are What You Need. NeurIPS 2024. [arXiv:2404.07965](https://arxiv.org/abs/2404.07965)

[^todi25]: ToDi: Token-wise Divergence Distillation. arXiv 2025. [arXiv:2505.16297](https://arxiv.org/abs/2505.16297)

[^eopd26]: Jin, et al. Entropy-Guided On-Policy Distillation (EOPD). ICML 2026. [arXiv:2603.07079](https://arxiv.org/abs/2603.07079)

[^binaryopd26]: BinaryOPD: Direction Matters More Than Magnitude in On-Policy Distillation. arXiv 2026. [arXiv:2609.33791](https://arxiv.org/abs/2609.33791)

[^tide26]: TIDE: Mismatch Matters: On-Policy Distillation Beyond Token Agreement. arXiv 2026. [arXiv:2608.09836](https://arxiv.org/abs/2608.09836)

[^lspd26]: Shangzhe Li, Yuxiao Yang, Tianrun Yu, et al. An RL View of OPD: Least Square Policy Distillation for Sample-Efficient LLM Reasoning (LSPD). arXiv 2026. [arXiv:2609.35505](https://arxiv.org/abs/2609.35505)
