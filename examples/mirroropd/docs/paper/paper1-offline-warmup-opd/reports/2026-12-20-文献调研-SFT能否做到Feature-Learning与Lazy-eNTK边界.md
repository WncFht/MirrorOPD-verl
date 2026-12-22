# SFT 能否做到 Feature Learning：Lazy / eNTK 边界、实证尺度与仓内数据判定

## 核心裁决

监督微调（Supervised Fine-Tuning, SFT）**既可以停留在 Lazy / 近似经验神经正切核（empirical Neural Tangent Kernel, eNTK）区，也可以跨越边界进入强特征学习（Active Feature Learning / Rich Regime）区**。决定 SFT 落在哪一档的关键变量是三个量化条件的乘积：**有效参数更新幅值**（线性层相对位移 $\Vert\Delta W\Vert_F/\Vert W_0\Vert_F$ 与主奇异子空间旋转角）、**任务与预训练分布的失配度**，以及**参数化与优化器条件**（全参数 vs 低秩、学习率 $\eta$、步数与数据信息总量）。

把 2018–2026 年的理论与实证文献放在同一把尺子上后，SFT 的动力学可以明确划分为三档：

| 动力学档位                                     | 典型设定与数据规模                                                                                                           | 线性层相对位移 $D$                 | 方向 / 主子空间旋转                                                                  | 核演化与功能特征                                                                                                  | 代表文献                                                                                                               |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| **第一档：Lazy / 近似 eNTK 与浅层 Wrapper 区** | 少样本 prompt-based 微调；1K 级风格对齐（如 LIMA）；小学习率短步数离线微调                                                   | 全模型通常 $<0.5\%$；线性层 $<1\%$ | 概念方向 $<5^\circ$；SVD 奇异值变化 $\approx 0$                                      | 一阶泰勒线性化解释 $>50\%$ 增益；eNTK 核距离 $<2$；不改写核心电路，难以注入新事实                                 | Malladi et al. 2023[^malladi23]；Zhou et al. 2023[^zhou23]；Jain et al. 2024[^jain24]；Prakash et al. 2024[^prakash24] |
| **第二档：弱特征演化与子空间旋转区**           | 几万条级领域/指令 SFT；中等学习率或非 prompt 分类；中等规模蒸馏                                                              | 线性层约 $1\%\text{–}5\%$          | 线性概念方向旋转约 $17^\circ\text{–}35^\circ$（蒸馏多在 $30^\circ\text{–}35^\circ$） | 离开严格静态核但未重建坐标系；线性探针仍可跨模型高 AUC 迁移；开始出现 OOD 退化                                    | Malladi et al. 2023[^malladi23]；Tsatsos 2026[^tsatsos26]；Jin et al. 2025[^jin25]                                     |
| **第三档：强特征学习 / 跨流域区**              | 数十万至百万级长 CoT 蒸馏或全面后训练（如 DeepSeek-R1 800K SFT、Tülu 3 939K SFT、MiMo-7B 完整 SFT）；新语言/新领域持续后训练 | 全模型约 $5\%\text{–}17\%+$        | SVD 主子空间角从 $25^\circ\text{–}30^\circ$ 连续推进至近 $90^\circ$                  | 彻底脱离初始 eNTK 流域；能把基座难以采样的推理模式拉进支撑集；密集改动 $85\%\text{–}94\%$ 参数并伴随显著 OOD 遗忘 | Mukherjee et al. 2025[^mukherjee25]；Jin et al. 2025[^jin25]；Yue et al. 2025[^yue25]；DeepSeek-AI 2025[^deepseek25]   |

对照仓内实测数据可以得到两个直接结论：

1. **仓内 67K 离线 FKL（Qwen3-1.7B，`lr=1e-6..1e-5`, `u160..u1058`，单遍无复用）处于“Lazy / 近似 eNTK 区上缘至极弱特征演化起点”。** 依据 [s1-weight-geometry.csv](s1-weight-geometry.csv) 与 [ELR 核验报告](2026-12-20-无复用S1下有效学习率ELR与时钟指数p星深度核验.md)，40 个导出点的全模型相对位移为 $0.0472\%\text{–}0.7379\%$；剔除占初始平方范数约 $67.34\%\text{–}67.97\%$ 的 RMSNorm 权重后，u1058 FP32 末步的 Attention 位移为 $0.233\%\text{–}1.252\%$，MLP 位移为 $0.234\%\text{–}1.323\%$，全模型转角仅 $0.027^\circ\text{–}0.423^\circ$（线性层 $0.050^\circ\text{–}0.764^\circ$）。低学习率档 `1e-6` 稳稳落在 Lazy/eNTK 区，高学习率档 `1e-5` 仅刚触及弱特征演化下沿。
2. **MiMo-7B 的完整 SFT 阶段处于“强特征学习 / 跨流域区”。** 依据 [多 Pair 深度归因报告](2026-12-20-全仓多Pair实验深度归因-教师OOD监督vs梯度冲突vs非稳态反馈.md)，MiMo-7B 从 Base 经完整 SFT 后的相对参数位移达到 **$16.516\%$**（比 RL-Zero 的 $0.175\%$ 大 $94.4$ 倍，比 SFT 后 RL 的 $0.336\%$ 大 $49.2$ 倍，比 67K 离线 FKL 线性层位移大 $12\text{–}70$ 倍）。同家族短步长 OPD 无法跨越这道 $16.5\%$ 的流域边界：Base 学 SFT+RL 教师仅吸收 $27.53\%$（E71），换为 SFT 起点后可吸收率反转至 **$90.02\%$**（E93）。

---

## 理论基石：Lazy 与 Feature Learning 的数学分界

神经网络训练是否进入特征学习区，取决于两项性质能否同时成立：一是**线性化（Linearization）**，二是**特征固定（Fixed Features）**[^jacot18][^chizat19]。

$$
f(\xi; \theta_t) \approx f(\xi; \theta_0) + \langle \nabla_\theta f(\xi; \theta_0),\, \theta_t - \theta_0 \rangle,
\qquad
\mathcal{K}_t(\xi, \xi') \approx \mathcal{K}_0(\xi, \xi').
$$

当一阶泰勒展开持续成立、且经验核矩阵相对距离 $\Vert \mathcal{K}_t - \mathcal{K}_0 \Vert_F / \Vert \mathcal{K}_0 \Vert_F$ 维持小值时，网络等价于在初始切空间内做核回归（Lazy / NTK 区）。一旦二阶与更高阶项不可忽略、或核谱结构发生重构，系统就进入 Feature Learning（Rich）区。

三篇奠基理论确定了控制这一相变的机制：

- **缩放与参数化控制相变（Chizat, Oyallon & Bach, NeurIPS 2019[^chizat19]；Woodworth et al., COLT 2020[^woodworth20]）**：Lazy 训练并非过参数化的必然结果，而由输出缩放系数 $\alpha$ 与初始化范数尺度控制。大初始化尺度把解限制在 RKHS 最小范数邻域（核区）；小初始化或足够大的累计更新将模型推入隐式稀疏/低秩偏置的 Rich 区。
- **宽度极限下的严格二分（Yang & Hu, ICML 2021[^yang21]）**：_Tensor Programs IV_ 证明在自然的 `abc`-参数化族中，无限宽极限存在严格二分——网络要么处于 NTK 核极限（特征冻结），要么采用 Maximal Update Parametrization（$\mu$P）实现每层特征更新为 $\Theta(1)$。在 $\mu$P 之外盲目放大宽度会强化 Lazy 倾向，这也是超大模型小步长微调更容易接近切空间的原因之一。
- **真实深层训练的两阶段核演化（Fort et al., NeurIPS 2020[^fort20]）**：从随机初始化训练时，eNTK 在前 2–3 个 epoch 的混沌瞬态内剧烈演变，性能迅速超过静态初始 NTK 约 $3$ 倍，随后才转入稳定速度推进。LLM 微调的特殊性在于起点 $\theta_0 = \theta_{\mathrm{PT}}$ 已经历海量预训练的混沌瞬态，因此在小扰动下天然更容易驻留于“预训练后核”邻域。

---

## 证据链一：SFT 停留在 Lazy / eNTK / 浅层 Wrapper 区的证据

### Malladi et al. (ICML 2023)：LLM 微调何时精确处于核区

Malladi et al.[^malladi23] 把 NTK 理论推广到**预训练语言模型 + 自适应优化器 Adam**。他们指出 Adam 在微调早期的逐坐标归一化近似 SignGD，由此推导出非对称符号核（Asymmetric SignGD Kernel）：

$$
\mathcal{K}^{(\text{A-SignGD})}(\xi, \xi')
= \langle \nabla_\theta f(\xi; \theta_0),\, \operatorname{sign}(\nabla_\theta f(\xi'; \theta_0)) \rangle.
$$

该文在 RoBERTa-base/large 上给出三条定量边界：

1. **离开与留在核区的核心条件是任务与预训练的同构性**。当下游任务被包装为带自然语言提示词（prompt）与标签词的掩码预测（如 SST-2、MR、CR）时，微调属于预训练分布的子情形，满足严格意义上的核行为。
2. **核行为的定量验证指标**。在所有 eNTK 可解任务上，一阶线性化模型能够恢复真实微调增益的 **$50\%$ 以上**；同时微调前后 $\mathcal{K}^{(\text{SGD})}$ 的平均逐元素相对距离**低于 $2$**，满足 Fixed Features 条件[^malladi23]。
3. **何时离开核区**。当任务脱离预训练提示格式（如无 prompt 新分类头）、或属于更难的自然语言推理/细粒度分类（TREC、MNLI、SNLI、QNLI、MPQA）时，微调不再呈现核行为。另外在 AG News 上，虽然初始 eNTK 本身足以解出任务，但网格搜索选出的最优 Adam 微调使用了**更大的学习率**，实际优化轨迹同样离开了严格核区[^malladi23]。

2025–2026 年的后续工作进一步强化了“预训练后核近似可用”的结论：Lin[^lin25] 表明在 Gemma-3-270M 等模型上对 eNTK 做特征分解能提取比激活 PCA 更贴近语法与语义的特征方向；Wang et al.[^wang25] 利用低资源 LoRA 微调中的近似 NTK 性质，用 Jacobian-free 近似筛选辅助数据显著降低过拟合；Sun & Raskutti[^sun26] 从非随机初始化的注意力 NTK + 早停理论证明，少量 epoch 即可收敛的速率由初始经验核特征值衰减谱决定。

### 浅层对齐与 Wrapper 假说：风格、电路与新知识

在生成式 LLM 指令微调场景中，四组独立证据支持“小规模 SFT 主要是浅层重路由”：

1. **LIMA（Zhou et al., NeurIPS 2023[^zhou23]）**：在 LLaMA-65B 上仅用 **1,000 条**人工精选问答做 SFT（无 RLHF），盲测中 $43\%$ 的回答被评为优于或持平 GPT-4，优于 Alpaca-65B。作者据此提出浅层对齐假说（Superficial Alignment Hypothesis）：知识与推理能力几乎全部来自预训练，小规模 SFT 主要学习交互格式与回答风格。
2. **URIAL（Lin et al., ICLR 2024[^lin24]）**：对比 Base 与 Aligned LLM 的逐 token 分布变化后发现，分布偏移高度集中在**风格词、话语标记与安全免责声明**上；无需任何梯度更新，仅靠系统提示词加 **3 条**固定少样本风格示例（URIAL），即可在 JUST-EVAL-INSTRUCT 上追平或超过部分 SFT/RLHF 模型。
3. **Wrapper 假说（Jain et al., ICLR 2024[^jain24]）**：在 Tracr 与 PCFG 合成任务以及 TinyStories 上结合剪枝与探针分析证明，微调很少抹除或重写预训练的核心计算机制，而是学出一个最小化的外层“包装器（wrapper）”。当后续任务重新需要被隐藏的能力时，仅需极少量梯度步就能高样本效率地“复活”旧能力；这也解释了安全对齐为何容易被少量下游微调击穿。
4. **增强既有电路而非新建电路（Prakash et al., ICLR 2024[^prakash24]）**：以实体追踪（entity tracking）为案例，用 DCM 与跨模型激活修补（CMAP）比较基座与其数学/代码/指令微调变体，发现两者调用的是**同一套底层神经电路**，微调增益源于增强位置信息在该电路中的传递信噪比，而非构建新计算图。

### 知识注入边界：Gekhman et al. (EMNLP 2024)

Gekhman et al.[^gekhman24] 直接测试了 SFT 能否“学会新事实”。实验显示，包含模型预训练未知新事实的样本收敛速度显著慢于已知知识样本；一旦继续加大训练强制模型拟合这些新知识，模型在既有知识测试上的**幻觉率呈线性上升**。这为“小到中等规模 SFT 难以在不破坏原有几何的情况下稳定写入新特征/新知识”提供了直接因果证据。

### 表征与权重几何解剖：CKA、奇异值与极稀疏掩码

近年来的机制解剖从四个测量维度描绘了常规 SFT 的“低变形”特征：

- **层间 CKA 相似性**：基座与常规指令微调模型在浅层与中层通常保持极高线性 CKA（常见于 $0.85\text{–}0.95$ 区间），明显下降主要集中在承担输出格式与对话适配的末层（可降至 $0.7$ 左右）。
- **奇异值几乎不动（Jin et al., 2025[^jin25]）**：对 SFT 与 RL 权重矩阵做 SVD 分解并逐一恢复原始奇异值后，ID 与 OOD 性能几乎无变化；微调导致的奇异值偏移仅在 **$0\text{–}0.005$** 之间波动，近似零均值噪声。
- **线性探针跨模型可迁移（Tsatsos, 2026[^tsatsos26]）**：在 Qwen2.5-Math-7B、Llama-3.1-8B、Qwen2.5-14B/32B 上比较基座、DeepSeek-R1 蒸馏模型与指令微调模型，虽然安全方向发生 **$17.1^\circ\text{–}33.6^\circ$**（指令微调）乃至 **$30.5^\circ\text{–}35.1^\circ$**（蒸馏）的旋转，但 38 条无关控制方向旋转幅度相当（甚至按长度划分的方向旋转更大），且在基座上训练的线性探针直接迁移到后继模型时，XSTest 上的 AUC 仅变化 **$-0.011$ 至 $+0.027$**。这说明 SFT 与蒸馏会整体旋转坐标系，但并未摧毁预训练线性特征结构。
- **极端权重删除实验（Lu et al., 2026[^lu26]）**：仅冻结预训练权重并学习二值掩码关闭**不到 $0.05\%$** 的 gate 投影参数（Deletion Tuning），即可在部分 SFT、RLVR 与同策略蒸馏基准上追平全参数微调。这一事实反证了当目标能力已潜伏于基座电路时，任务适配只需对现有特征通路做微小剪裁与重加权，无需大幅度重写权重特征。

---

## 证据链二：SFT 在什么条件下能突破 eNTK 实现 Feature Learning

前述证据容易让人误推“SFT 永远只是 Wrapper”。下面四组独立证据明确划出了 SFT 真正突破 Lazy / eNTK 的门槛与代价。

### 门槛一：规模、步数、学习率与新任务密度

打破静态核近似的条件来自二阶变化项与总位移的累积：

- 在 Malladi et al.[^malladi23] 的自身实验中，只要把任务推离预训练提示分布（MNLI、SNLI、TREC 等）或提高 Adam 学习率（如 AG News），核近似即告失效。
- 在现代推理后训练配方中，SFT 数据量跨越了 **2–3 个数量级**：从 LIMA 的 $1\text{K}$、s1（Muennighoff et al., 2025[^muennighoff25]）的 $1\text{K}$ 精选长推理轨迹，到 DeepSeek-R1[^deepseek25] 蒸馏所用的约 **$800\text{K}$** 样本（约 $600\text{K}$ 长 CoT 推理 + $200\text{K}$ 非推理）以及 Tülu 3[^lambert24] 的 **$939,344$** 条 SFT 混合数据。
- 当训练跨越数十万条高信息密度轨迹并执行多 epoch 优化时，全模型权重相对位移不再停留在 $<1\%$。以仓内实测的 MiMo-7B 完整 SFT 阶段为例，总位移达到 **$16.516\%$**，此时不仅一阶切空间近似早已失效，连后续在线 OPD 的有效可达域都已切换到新的参数流域。
- 需要注意 s1-32B（1K 样本 + budget forcing）[^muennighoff25] 是一个关键反例对照：在**强指令基座（Qwen2.5-32B-Instruct）**上用 1K 样本即可大幅拉升 AIME24（配合预算强制从 $50\%$ 到 $57\%$），这说明“激发出已有潜能”只需极小位移，而“让弱基座从零掌握长 CoT 验证、回溯与新领域结构”才需要 DeepSeek-R1 800K 或 MiMo 完整 SFT 级别的特征学习。

### 门槛二：Full-SFT vs LoRA——有效秩与侵入维度

SFT 能否做干净的特征学习，还受参数化方式制约：

- **Biderman et al. (TMLR 2024[^biderman24])**：在代码与数学等高难度领域（同时覆盖指令微调与持续预训练），低秩 LoRA 显著逊于 Full-SFT（“learns less”），同时遗忘也显著更少（“forgets less”）。谱分析表明，**Full-SFT 学到的权重扰动有效秩是典型 LoRA（如 $r=8,16$）的 $10\text{–}100$ 倍**。换言之，低秩瓶颈本身就把 SFT 锁在了近似子空间重加权的保守区。
- **Shuttleworth et al. (NeurIPS 2025[^shuttleworth24])**：即使 LoRA 在目标任务上追平 Full-SFT，两者的内部解也并不等价。LoRA 会在权重的 SVD 谱中制造高排名、与原预训练奇异向量近似正交的新方向，即**侵入维度（intruder dimensions）**；因果干预缩放掉这些维度可恢复预训练分布性能，而 Full-SFT 不会生成此类突兀的侵入维度，而是连续旋转既有谱结构。
- **Schulman et al. (2025, _LoRA Without Regret_[^schulman25])**：补齐了上述两篇的工程边界——要让 LoRA 在高信息量 SFT 上逼近 Full-SFT，必须同时把适配器施加到 **MLP/MoE 与全部注意力层**，并将学习率提高到 Full-SFT 的 **约 $10\times$**（短程训练约 $15\times$）。相比之下，信息密度极低的 RL 任务甚至用 `rank=1` 也能匹配 Full-SFT。这一对照直接量化了 **SFT 所需更新容量显著高于 RL**。

### 门槛三：SFT 更新密度与主子空间旋转

- **Mukherjee et al. (2025[^mukherjee25])**：系统统计了跨 10 个 LLM 家族、7 种 RL 算法（PPO、GRPO、DPO、ORPO、KTO、SimPO、PRIME）的参数更新稀疏度，发现 **RL 仅改动 $4\%\text{–}31.5\%$ 的参数（稀疏度 $68.5\%\text{–}96.0\%$；例如 DeepSeek-R1-Zero 为 $86.0\%$、Tülu-3-70B-DPO 为 $95.2\%$、DeepSeek-Math-7B-RL 为 $68.5\%$），且更新矩阵接近满秩（最大可能秩的 $99.2\%\text{–}99.8\%$）**。与之形成鲜明反差的是，**SFT 产生密集更新，稀疏度仅 $6\%\text{–}15\%$（即 $85\%\text{–}94\%$ 的参数被修改）**。
- **Jin et al. (2025[^jin25])**：使用子空间主角度（Principal Angles Between Subspaces, PABS）追踪 SFT 与后续 RL 阶段发现，真正驱动 ID 提升与 OOD 遗忘 - 恢复曲线的是**奇异向量的连续旋转**而非奇异值缩放——主角度从早期约 **$25^\circ\text{–}30^\circ$** 一路平滑推进至后期接近 **$90^\circ$**。更重要的是，SFT 晚期确实会把 OOD 泛化推入下降区间，而从合适 SFT 检查点出发的 RL 往往是“修复（heal）”SFT 造成的 OOD 遗忘。
- **Bao et al. (2026, SPACE[^bao26])**：在 Qwen2.5/3/3.5、Llama-3.1、Olmo-3（2B–14B）的数学、代码与医疗 SFT 上证实，密集 SFT 更新会**扰动预训练权重的主子空间几何**；仅通过事后把主子空间分量投影回预训练权重、保留正交补分量更新，就能同时挽回 OOD 退化并进一步提高 ID 成绩。这一结果反向证明，真正的大规模 SFT 确实穿透并改写了主子空间特征方向。

### 门槛四：SFT vs RL / 蒸馏——支撑集扩展还是分布锐化

关于“SFT 还是 RL 更能创造新能力”，2025–2026 年的四篇关键论文把现象拆解到了可证伪的层次：

1. **Chu et al. (ICML 2025[^chu25])**：在 GeneralPoints 与 V-IRL 上表明，标准 SFT 容易对训练规则与视觉表面过拟合记忆，OOD 泛化弱于带结果验证器的 RL；但**没有 SFT 预热建立格式与基础策略，RL 无法启动有效收益**。
2. **Yue et al. (NeurIPS 2025[^yue25])**：提出决定性反例——用大采样预算 $\text{pass}@k$ 衡量推理能力边界时，**RLVR 显著提高 $\text{pass}@1$，但在大 $k$ 下基座模型往往持平甚至反超 RL 模型**。RLVR 的主要作用是锐化与压缩基座既有支撑集中的正确路径；**与之相反，来自更强教师的 SFT 蒸馏能把新的推理模式引入学生分布，真正扩展能力边界**。
3. **RL's Razor（Shenfeld et al., NeurIPS 2025[^shenfeld25]）**：证明遗忘程度由策略相对于基座的 KL 偏移主导。同策略 RL 天然偏向寻找满足新任务的**KL 最小解**，而离策略 SFT 可以收敛到**KL 偏移任意大**的解。这正是 SFT 既能比 RL 更彻底地改写特征分布、又比 RL 更容易破坏预训练知识的同一枚硬币两面。
4. **目标函数层面的修正（Wu et al., 2025, DFT[^wu25]；Fu et al., 2025, SRFT[^fu25]）**：DFT 证明标准交叉熵 SFT 的梯度隐式包含与模型置信度成反比的病态奖励权重（$1/p$ 放大了低概率噪声 token 的梯度），只需按当前 token 概率动态缩放（Dynamic Fine-Tuning）就能显著改善数学 CoT、代码与多模态的泛化；SRFT 指出 SFT 施加粗粒度全局分布变更，RL 施加细粒度选择性优化。这说明 SFT 的“只记忆不泛化”部分源于损失函数对离策略低概率 token 的过强推力，并非监督信号本身不能学特征。

---

## 四类后训练范式量化对照总表

下表将文献测得的实证尺度横向对齐，区分“能否真正改写特征/支撑集”与“只是重加权既有特征”。凡文献未直接报告统一口径 `rel_L2` 的栏目，均显式标注来源口径，不作臆测填补。

| 范式                                                             | 典型数据 / 步数尺度                                                                    | 参数相对位移 `rel_L2`                                                                   | 参数更新稀疏度 / 有效秩                                                                                                | 表征 / 奇异向量旋转                                                                                                      | eNTK 核演化状态                                                       | 新特征 / 支撑集变化                                                                                      |
| ---------------------------------------------------------------- | -------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| **常规小规模指令 SFT**（含少样本 prompt FT、LIMA）               | $10^2\text{–}10^4$ 条；$1\text{–}3$ epoch；小 $\eta$                                   | 通常 $<0.5\%$（线性层多 $<1\%$）                                                        | 稀疏度低（常规 SFT 约 $6\%\text{–}15\%$ 零更新[^mukherjee25]）；有效改变集中在少数方向或风格 token[^lin24]             | 线性 CKA 浅中层多 $>0.85\text{–}0.95$，末层下降；奇异值变化 $\approx 0\text{–}0.005$[^jin25]                             | 接近静态 eNTK（相对核距离 $<2$，线性化解释 $>50\%$ 增益[^malladi23]） | **弱 / 无**：主要为格式、风格 Wrapper 与既有电路增强[^jain24][^prakash24]                                |
| **大规模长 CoT / 领域 SFT**（持续后训练 / 强教师蒸馏）           | $10^5\text{–}10^6$ 条（R1 800K[^deepseek25]、Tülu 3 939K[^lambert24]）；多轮高信息密度 | 可达 **$\sim 5\%\text{–}17\%+$**（仓内 MiMo-7B 完整 SFT 为 **$16.516\%$**）             | **密集**（仅 $6\%\text{–}15\%$ 参数不变[^mukherjee25]）；高有效秩（比典型 LoRA 高 $10\text{–}100\times$[^biderman24]） | 线性方向旋转 **$30.5^\circ\text{–}35.1^\circ$**（蒸馏[^tsatsos26]）；SVD 主角度推进至 $25^\circ\text{–}90^\circ$[^jin25] | **显著离开初始 eNTK 流域**；扰动预训练主子空间[^bao26]                | **强**：可把基座低概率的新推理模式写入支撑集[^yue25]；代价是 KL 偏移无上界与 OOD 遗忘[^shenfeld25]       |
| **低秩 LoRA SFT**（$r=8\text{–}64$，常见仅 Att 或默认小 $\eta$） | $10^3\text{–}10^5$ 条                                                                  | 受低秩与 $\alpha/r$ 约束，通常低于 Full-SFT；全层 + $10\times$ LR 才可追平[^schulman25] | 参数量极稀疏，有效秩被硬截断在 $r$                                                                                     | 产生正交高排名**侵入维度**（intruder dimensions）[^shuttleworth24]                                                       | 常规设置近似子空间核行为，高秩全层 + 高 LR 逼近 Full-SFT              | **受限**：比 Full-SFT 学得少、忘得少[^biderman24]；侵入维度引发连续学习退化[^shuttleworth24]             |
| **在线 RL / RLVR / 同策略 OPD**                                  | $10^2\text{–}10^4$ 步（或 R1-Zero $8\text{K}+$ 步）                                    | 极小至中等（仓内 MiMo RL-Zero **$0.175\%$**，SFT 后 RL **$0.336\%$**）                  | **极稀疏但满秩**：$68.5\%\text{–}96.0\%$ 参数不变，更新矩阵达满秩 $99.2\%\text{–}99.8\%$[^mukherjee25]                 | 奇异值几乎不变（$0\text{–}0.005$），主角度平滑旋转，可修复 SFT 的 OOD 遗忘[^jin25]                                       | 低 KL 邻域优化（KL 最小解[^shenfeld25]）；近似局限于当前学生流域      | **以重加权与支撑集锐化为主**：大 $k$ 下 $\text{pass}@k$ 通常不超基座[^yue25]，极难独立跨流域吸收远距教师 |

---

## 对照仓内实测数据：两处实验的精确档位判定

### 67K 离线 FKL（Qwen3-1.7B, 单遍无复用 S1）

先交代口径差异，避免混读：

- [s1-weight-geometry.csv](s1-weight-geometry.csv) 覆盖全部 40 个 BF16/FP32 导出点（`u160..u1058`，`lr=1e-6` 与 `1e-5`），测得**全模型相对权重位移** $D=\Vert\Delta\Vert_F/\Vert W_0\Vert_F$ 为 **$0.0472\%\text{–}0.7379\%$**，全模型转角 $\theta$ 为 **$0.0271^\circ\text{–}0.4228^\circ$**。
- 由于 123,904 个 RMSNorm gain 参数虽只占参数量的 $0.0072\%$，却占初始全模型平方范数的 **$67.34\%$**（Base）与 **$67.97\%$**（Inst），且自身几乎不动（位移仅 $0.0013\%\text{–}0.0128\%$），评估特征演化应直接看线性投影层：u1058 FP32 末步的 Attention 位移为 **$0.233\%\text{–}1.252\%$**，MLP 位移为 **$0.234\%\text{–}1.323\%$**，对应角旋转为 **$0.0503^\circ\text{–}0.7636^\circ$**。
- 下表给出 u1058 FP32 主权重的完整对照（数据来源：[ELR 核验报告](2026-12-20-无复用S1下有效学习率ELR与时钟指数p星深度核验.md)）：

| 组别   | 模块      | `lr=1e-6` 位移 $D$ / 转角   | `lr=1e-5` 位移 $D$ / 转角   | 高低档净位移余弦 $c$ |
| ------ | --------- | --------------------------- | --------------------------- | -------------------- |
| BaseT  | 全模型    | $0.21049\%$ / $0.121^\circ$ | $0.73249\%$ / $0.420^\circ$ | $0.713$              |
| BaseT  | Attention | $0.32367\%$ / $0.185^\circ$ | $1.25216\%$ / $0.717^\circ$ | $0.681$              |
| BaseT  | MLP       | $0.33808\%$ / $0.194^\circ$ | $1.32255\%$ / $0.758^\circ$ | $0.699$              |
| InstS0 | 全模型    | $0.12859\%$ / $0.074^\circ$ | $0.54522\%$ / $0.312^\circ$ | $0.691$              |
| InstS0 | Attention | $0.23310\%$ / $0.134^\circ$ | $0.97326\%$ / $0.558^\circ$ | $0.648$              |
| InstS0 | MLP       | $0.23402\%$ / $0.134^\circ$ | $0.99132\%$ / $0.568^\circ$ | $0.678$              |

补充说明：关于另行统计口径中的 `0.05%–0.62%` 全模型位移与 L27 末层旋转 `0.09°–3.53°`，全模型位移区间与本仓 `s1-weight-geometry.csv` 高度一致（低端落在 `u160, lr=1e-6` 的 $0.0472\%$ 附近），而即使取末层 L27 最激进的 $3.53^\circ$ 旋转值，仍比 Tsatsos[^tsatsos26] 在标准指令微调/蒸馏中测得的 $17.1^\circ\text{–}35.1^\circ$ 小 **$5\text{–}10$ 倍**，更远低于 Jin et al.[^jin25] 报告的 SVD 主角度 $25^\circ\text{–}90^\circ$。

同时，在 $\lambda=0.01$、$\eta=10^{-5}$、$t=1058$ 下，$\eta\lambda t = 1.058\times 10^{-4}$，全模型半径缩短仅 $0.0118\%$，半径修正对有效学习率指数的贡献仅有 $0.00003\text{–}0.00004$。因此：

- **档位判定**：`lr=1e-6` 的 67K 离线 FKL 稳稳处于 **Lazy / 近似 eNTK 区**；`lr=1e-5` 的 67K 离线 FKL（线性层位移 $0.97\%\text{–}1.32\%$，两档间位移方向余弦从早期 $0.40\text{–}0.45$ 升至末步 $0.66\text{–}0.71$）刚触及 **Lazy 区上缘与弱特征演化的过渡带**。两档都远未进入强特征学习区。

### MiMo-7B 完整 SFT 阶段与可吸收性反转

对照仓内 [多 Pair 深度归因报告](2026-12-20-全仓多Pair实验深度归因-教师OOD监督vs梯度冲突vs非稳态反馈.md) 的 MiMo-7B 五分支交叉实验（固定 7B 尺寸，共同 u320 评估）：

| 分支 | 学生起点 ← 教师 | 教师相对起点的参数位移 | 教师库 RKL 降幅 |
| ---- | --------------- | ---------------------- | --------------- |
| E71  | Base ← SFT+RL   | **$16.517\%$**         | **$27.53\%$**   |
| E72  | Base ← RL-Zero  | $0.175\%$              | **$95.68\%$**   |
| E73  | Base ← SFT      | **$16.516\%$**         | **$27.13\%$**   |
| E91  | SFT ← RL-Zero   | **$16.438\%$**         | **$31.34\%$**   |
| E93  | SFT ← SFT+RL    | $0.336\%$              | **$90.02\%$**   |

这组交叉实验提供了目前最直接的“SFT 跨越 eNTK 流域”的实证证据：

1. **完整 SFT 制造了 $16.5\%$ 的流域鸿沟，而 RL 阶段只有 $0.18\%\text{–}0.34\%$**。两类后训练阶段在参数位移尺度上相差近 **50–94 倍**。
2. **短步长在线 OPD 只能在同一 eNTK 流域内高效吸收**。只要学生与教师处于同一 SFT 流域两侧（E72: Base↔RL-Zero；E93: SFT↔SFT+RL），吸收率就达到 $90.02\%\text{–}95.68\%$；一旦需要跨过完整 SFT 造成的 $16.5\%$ 位移（E71、E73、E91），吸收率立刻断崖跌至 $27.13\%\text{–}31.34\%$（即使 E71 延长到 u800 也仅降至 $29.04\%$）。
3. **对 SFT 要做到强特征学习所需门槛的量化推算**：结合本文文献与本仓两套实测，SFT 从 Lazy/eNTK 跨入强特征学习区至少需要同时越过三条门槛：
    - **累计有效位移门槛**：线性层 $\Vert\Delta W\Vert_F/\Vert W_0\Vert_F$ 需要从当前 67K 离线 FKL 的 $0.2\%\text{–}1.3\%$ 抬升约一个数量级以上（达到 $5\%\text{–}17\%$），且对应的 SVD 主子空间角需越过 $20^\circ\text{–}30^\circ$。在无复用设定下，这要求显著放大 $\eta\cdot T$ 预算（并相应承受更大的 KL 偏移与 OOD 遗忘风险）。
    - **数据覆盖与新信息密度门槛**：单纯重复小数据集只会沿病态 $1/p$ 权重方向过拟合记忆（Chu et al.[^chu25]；Wu et al.[^wu25]），需要几十万至百万级多样化轨迹或高难度长 CoT 推理链来持续提供非冗余梯度信号，把学生原支撑集外的路径拉入可采样区[^yue25]。
    - **全模块高秩优化门槛**：必须采用 Full-SFT（或满足 _LoRA Without Regret_ 条件的全层高秩 LoRA + $10\times$ 学习率[^schulman25]），避免低秩瓶颈截断特征学习所需的有效秩或制造侵入维度[^biderman24][^shuttleworth24]。

---

## 对 Paper 1 理论定位与实验验证的直接含义

1. **论文中不宜把“67K 离线 FKL 预热”表述为完成了 SFT 级特征学习**。按实测权重位移与旋转尺度，这段预热是**同流域内的切空间锚定、输出分布对齐与优化几何预处理**，它恰好把学生维持在初始基座/指令模型的 eNTK 邻域内，避免主子空间破坏和 OOD 遗忘[^bao26]。
2. **明确区分“预热阶段（$\sim 1\%$ 位移）”与“跨阶段 SFT（$\sim 16.5\%$ 位移）”两个动力学区**，可以直接统一解释仓内的两个核心现象：为何离线 FKL 轨迹符合短程次线性有效学习率缩放律（接近核区/移动河谷近似），以及为何 Base 起点无法靠同规模短步长 OPD 直接吸收 SFT+RL 教师。
3. **可直接补做的最小验证实验**：在现有 67K 离线 FKL 检查点（`u160`, `u480`, `u1058`）上补测三项廉价诊断即可将本文判定从“位移代理”升级为“直接机理证据”——① 一阶泰勒线性化 $f(\theta_0)+\langle\nabla f(\theta_0),\Delta\theta\rangle$ 解释了多少 `train_fkl` / `heldout_fkl` 降幅（对标 Malladi et al.[^malladi23] 的 $50\%$ 阈值）；② 末层及中层权重 SVD 的 PABS 主角度（对标 Jin et al.[^jin25] 的 $25^\circ\text{–}90^\circ$）与奇异值相对变化（对标 $0\text{–}0.005$）；③ 线性探针迁移与层间 CKA（对标 Tsatsos[^tsatsos26] 的 $17^\circ\text{–}35^\circ$）。

---

### 参考文献

[^jacot18]: Jacot A, Gabriel F, Hongler C. Neural Tangent Kernel: Convergence and Generalization in Neural Networks. NeurIPS 2018. [arXiv:1806.07572](https://arxiv.org/abs/1806.07572)

[^chizat19]: Chizat L, Oyallon E, Bach F. On Lazy Training in Differentiable Programming. NeurIPS 2019. [arXiv:1812.07956](https://arxiv.org/abs/1812.07956)

[^woodworth20]: Woodworth B, Gunasekar S, Lee J D, et al. Kernel and Rich Regimes in Overparametrized Models. COLT 2020. [arXiv:2002.09277](https://arxiv.org/abs/2002.09277)

[^fort20]: Fort S, Dziugaite G K, Paul M, et al. Deep learning versus kernel learning: an empirical study of loss landscape geometry and the time evolution of the Neural Tangent Kernel. NeurIPS 2020. [arXiv:2010.15110](https://arxiv.org/abs/2010.15110)

[^yang21]: Yang G, Hu E J. Tensor Programs IV: Feature Learning in Infinite-Width Neural Networks. ICML 2021. [arXiv:2011.14522](https://arxiv.org/abs/2011.14522)

[^malladi23]: Malladi S, Wettig A, Yu D, Chen D, Arora S. A Kernel-Based View of Language Model Fine-Tuning. ICML 2023. [arXiv:2210.05643](https://arxiv.org/abs/2210.05643)

[^zhou23]: Zhou C, Liu P, Xu P, et al. LIMA: Less Is More for Alignment. NeurIPS 2023. [arXiv:2305.11206](https://arxiv.org/abs/2305.11206)

[^jain24]: Jain S, Kirk R, Lubana E S, et al. Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks. ICLR 2024. [arXiv:2311.12786](https://arxiv.org/abs/2311.12786)

[^lin24]: Lin B Y, Ravichander A, Lu X, et al. The Unlocking Spell on Base LLMs: Rethinking Alignment via In-Context Learning. ICLR 2024. [arXiv:2312.01552](https://arxiv.org/abs/2312.01552)

[^prakash24]: Prakash N, Shaham T R, Haklay T, Belinkov Y, Bau D. Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking. ICLR 2024. [arXiv:2402.14811](https://arxiv.org/abs/2402.14811)

[^gekhman24]: Gekhman Z, Yona G, Aharoni R, et al. Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations? EMNLP 2024. [arXiv:2405.05904](https://arxiv.org/abs/2405.05904)

[^biderman24]: Biderman D, Portes J, Ortiz J J G, et al. LoRA Learns Less and Forgets Less. TMLR 2024. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673)

[^shuttleworth24]: Shuttleworth R, Andreas J, Torralba A, Sharma P. LoRA vs Full Fine-tuning: An Illusion of Equivalence. NeurIPS 2025 (arXiv Oct 2024). [arXiv:2410.21228](https://arxiv.org/abs/2410.21228)

[^lambert24]: Lambert N, Morrison J, Pyatkin V, et al. Tulu 3: Pushing Frontiers in Open Language Model Post-Training. Technical Report 2024. [arXiv:2411.15124](https://arxiv.org/abs/2411.15124)

[^deepseek25]: DeepSeek-AI, Guo D, Yang D, et al. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. 2025. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)

[^chu25]: Chu T, Zhai Y, Yang J, et al. SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training. ICML 2025. [arXiv:2501.17161](https://arxiv.org/abs/2501.17161)

[^muennighoff25]: Muennighoff N, Yang Z, Shi W, et al. s1: Simple test-time scaling. 2025. [arXiv:2501.19393](https://arxiv.org/abs/2501.19393)

[^yue25]: Yue Y, Chen Z, Lu R, et al. Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? NeurIPS 2025. [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)

[^mukherjee25]: Mukherjee S, Yuan L, Hakkani-Tur D, Peng H. Reinforcement Learning Finetunes Small Subnetworks in Large Language Models. 2025. [arXiv:2505.11711](https://arxiv.org/abs/2505.11711)

[^fu25]: Fu Y, Chen T, Chai J, et al. SRFT: A Single-Stage Method with Supervised and Reinforcement Fine-Tuning for Reasoning. 2025. [arXiv:2506.19767](https://arxiv.org/abs/2506.19767)

[^wu25]: Wu Y, Zhou Y, Ziheng Z, et al. On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification. 2025. [arXiv:2508.05629](https://arxiv.org/abs/2508.05629)

[^shenfeld25]: Shenfeld I, Pari J, Agrawal P. RL's Razor: Why Online Reinforcement Learning Forgets Less. NeurIPS 2025. [arXiv:2509.04259](https://arxiv.org/abs/2509.04259)

[^jin25]: Jin H, Luan S, Ni T, et al. RL Fine-Tuning Heals OOD Forgetting in SFT. 2025. [arXiv:2509.12235](https://arxiv.org/abs/2509.12235)

[^schulman25]: Schulman J, Thinking Machines Lab. LoRA Without Regret. Technical Blog, Sep 2025. [thinkingmachines.ai](https://thinkingmachines.ai/blog/lora/)

[^lin25]: Lin J. Feature Identification via the Empirical NTK. 2025. [arXiv:2510.00468](https://arxiv.org/abs/2510.00468)

[^wang25]: Wang P, Liu H, Liao Y, et al. Mining Useful General Data for Low-Resource Domain Adaptation. 2025. [arXiv:2511.07380](https://arxiv.org/abs/2511.07380)

[^sun26]: Sun Z, Raskutti G. A Theoretical Framework for LLM Fine-tuning Using Early Stopping for Non-random Initialization. 2026. [arXiv:2602.13942](https://arxiv.org/abs/2602.13942)

[^bao26]: Bao J, Gu J-C, Liu Q, et al. Geometric Calibration of Supervised Fine-Tuning. 2026. [arXiv:2610.18634](https://arxiv.org/abs/2610.18634)

[^tsatsos26]: Tsatsos M. Linear Probes Transfer from Base to Distilled Language Models despite Rotation. 2026. [arXiv:2610.35586](https://arxiv.org/abs/2610.35586)

[^lu26]: Lu J, Yang Z, Lasby M, et al. The Surprising Effectiveness of Deleting Weights in LLM Post-Training. 2026. [arXiv:2611.10866](https://arxiv.org/abs/2611.10866)
