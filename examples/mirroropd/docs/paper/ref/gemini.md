# Gemini 文献讨论

从近期实证与理论研究来看，**你的直觉非常准确**：**标准的在线强化学习（如 GRPO、DAPO）大多停留在初始化模型所张成的经验 NTK（eNTK）线性子空间（即 Lazy Training Regime）内，而 SFT 则更容易走出线性化近似、触发明显的非线性特征学习（Feature Learning）；至于 On-Policy Distillation（OPD），它本身通常基于一阶切映射 $K_t(x,s)=\Phi_t(x)\Phi_t(s)^\top$ 描述局部动力学，但在强教师的持续高压（Request Pressure）下，其表征与核矩阵也会发生动态演化，表现介于两者之间。**

---

## 1. RL vs. SFT：实证直接对比（2026 最新论文证据）

论文 _**On the Primacy Bias in RLVR Training**_（arXiv:2611.04061, 2026）专门用一阶泰勒展开（Linearized Policy）和经验核相对距离，对开源的 SFT 模型与 RLVR（GRPO / DAPO）检查点做了直接度量：

作者定义了基于初始化参数 $\theta_0$ 的线性化策略：

$$\mathbf{z}_{\text{lin}}(\mathbf{x}) = \mathbf{z}_{\theta_0}(\mathbf{x}) + \nabla_\theta \mathbf{z}_\theta(\mathbf{x})\big\vert{}_{\theta=\theta_0}^\top (\theta - \theta_0), \quad \pi_{\text{lin}}(\cdot\vert{}\mathbf{x}) = \mathrm{Softmax}(\mathbf{z}_{\text{lin}}(\mathbf{x})) \quad$$

如果训练严格停留在 $\theta_0$ 的 NTK 空间内，$\pi_\theta$ 与 $\pi_{\text{lin}}$ 之间的 KL 散度应该趋近于 $0$，且经验核 $K_{\text{FT}}$ 相对 $K_{\text{Base}}$ 的变化极小。实验结果呈现出极强的分化：

| 训练方式             | 代表模型（Base $\to$ FT）                                | $\mathbb{E}[\mathrm{KL}(\pi_\theta \,\Vert{}\, \pi_{\text{lin}})]$ | 参数更新稀疏度              | 经验 NTK 相对变化 $\Vert{}K_{\text{FT}} - K_{\text{Base}}\Vert{}/\Vert{}K_{\text{Base}}\Vert{}$ |
| -------------------- | -------------------------------------------------------- | ------------------------------------------------------------------ | --------------------------- | ----------------------------------------------------------------------------------------------- |
| **RL (GRPO / DAPO)** | DeepScaleR-1.5B, DeepCoder-1.5B, GT-Qwen3-8B, Polaris-4B | **0.042 ~ 0.125**（极小）                                          | **45.5% ~ 79.9%**（高稀疏） | **~0.045 ~ 0.073**（几乎不变）                                                                  |
| **SFT**              | DS-R1-Distill-Qwen-1.5B, Klear-Reasoner-8B-SFT           | **12.73 ~ 17.95**（大两个数量级）                                  | 2.8% ~ 69.5%                | **显著偏离 0**（分布宽且偏移大）                                                                |

**为什么会出现这种差异？**

1. **SFT 能够超出初始 NTK 空间的原因**：

- **强行注入 OOD 监督信号**：SFT 使用固定的外部高难度/长思维链（CoT）轨迹，即使初始模型在这些前缀上的梯度响应（表征特征）很弱，交叉熵损失也会产生持续的、高幅值的全局梯度，迫使中底层 MLP/Attention 特征旋转，从而发生 **Feature Learning**，跳出初始 $\theta_0$ 的切空间。
- 另外，早期研究（Malladi et al., ICML 2023, _A Kernel-Based View of Language Model Fine-Tuning_）曾指出，当采用**极小学习率**做简单的 Prompt-based 微调（如分类任务）时，SFT 确实可以近似为 eNTK 核回归；但一旦进入**高学习率、长 CoT 或跨分布（OOD）全量生成式 SFT**，表征角度剧烈旋转（见 _How Learning Rates Regulate Catastrophic Overtraining_, arXiv:2604.13627），线性近似会彻底失效。

2. **RL 被锁在 Lazy Regime（NTK 空间）的原因**：

- **On-policy 采样的自我强化（Primacy Bias）**：RL 只在学生自身能采出来的轨迹上计算优势（Advantage），加上通常带有 KL 惩罚或较小的步长，更新高度集中在基座原本就有高概率、高梯度响应的“简单/已掌握表征”方向上。
- 这也解释了为什么纯 RL 往往能大幅提升 Pass@1（在已有表示的切空间内做重加权与锐化），却很难凭空学出基座完全不会的新推理范式（扩展 Pass@k 边界），除非在 OOD 领域牺牲对旧知识的遗忘强行拉长训练以逃离 Lazy Regime。

---

## 2. OPD（On-Policy Distillation）处于什么位置？

目前专门用 NTK 分析 OPD 的两篇最新工作给出了很细致的刻画：

- _**Learning Dynamics of On-Policy Distillation**_（arXiv:2611.08016, 2026）
- _**When Sparse Reward Meets Dense Distillation: Training Dynamics of On-Policy Distillation**_（arXiv:2609.34849, 2026）

从这两篇论文的动力学框架来看，OPD 处于 **RL 与 SFT 的中间态**，其是否走出初始 NTK 空间取决于**学生的初始切映射（Tangent Map）**与**教师的请求场（Request Field）**：

1. **单步传播遵循瞬时经验 NTK**：
   设学生瞬时切映射为 $\Phi_t(s) = \nabla_\theta z_{\theta_t}(s) \in \mathbb{R}^{\vert{}V\vert{}\times d}$，教师与学生的局部散度残差为请求场 $B_t(s)$。任意未见前缀 $x$ 上的 logits 变化由瞬时核 $K_t(x, s) = \Phi_t(x)\Phi_t(s)^\top$ 决定：

$$\dot{z}_t(x) \propto \mathbb{E}_{s}\big[K_t(x, s) B_t(s)\big] \quad$$

2. **弱学生（Ill-prepared Student）容易“卡死”在初始低敏感核内**：
   2611.08016 提出了 **Accessibility（可达性）** 指标，即请求场在自核 $K_t(s, s)$ 上的瑞利商 $\frac{B(s)^\top K(s,s) B(s)}{\Vert{}B(s)\Vert{}^2}$。如果学生基座能力太弱，其初始切映射 $\Phi_0(s)$ 对教师提供的稠密纠错方向几乎正交（敏感度极低），那么即使在学生自己采样的轨迹上给稠密监督，核传播出的有效步长也微乎其微，训练会停滞（Stalled）在初始核子空间里。
3. **健康蒸馏（Healthy Run）会推动核矩阵 $K_t$ 发生特征演化**：
   与只有稀疏序列级标量奖励的 RL 不同，OPD 在每个 token 位置都提供了 $\vert{}V\vert{}$ 维的全词表分布对齐压力 $B_t(s)$。2611.08016 通过冻结初始请求场 $B_0$ 追踪不同 checkpoint 的核响应发现：在成功的 OPD 训练中，学生的核矩阵 $K_t$ 不会像纯 RL 那样保持静态，而是会随着学生逐步吸收教师的推理模式发生显著旋转与适应（即出现一定程度的特征学习），直到 $B_t$ 中的可学习分量被逐步耗尽。

---

## 总结对比

| 维度                      | 离线 SFT                                            | 在线蒸馏 (OPD)                                                     | 在线强化学习 (RLVR / GRPO)                          |
| ------------------------- | --------------------------------------------------- | ------------------------------------------------------------------ | --------------------------------------------------- |
| **是否留在初始 NTK 空间** | **通常超出**（除非极小 LR 的简单分类微调）          | **局部受限于 $K_t$，但随训练动态演化**                             | **高度停留在初始 NTK（Lazy Regime）内**             |
| **核心驱动机制**          | 强制拟合外部 OOD 轨迹，梯度幅值大，直接旋转底层特征 | 自身采样轨迹 + 教师全词表稠密方向场 $B_t(s)$ 持续施压              | 自身采样轨迹 + 稀疏序列级标量奖励，优先放大已有表征 |
| **主要瓶颈**              | 特征大幅偏移易导致灾难性遗忘                        | 若初始 $\Phi_0$ 与教师请求场正交（Accessibility 低），早期难以启动 | 存在 Primacy Bias，难以学出基座切空间之外的新能力   |

根据最新的理论与实证文献，SFT 之所以能够打破初始化参数的 NTK 线性近似（Lazy Regime）、进入**特征学习（Feature Learning / Rich Regime）**，并非因为它的网络结构特殊，而是**损失函数几何形态、数据分布（Off-Policy 强外部注入）、优化器动力学以及参数尺度对称性**共同作用的结果。

结合近年的代表性论文（如 arXiv:2611.04061、arXiv:2604.13627、arXiv:2611.14912、ICML 2023 Malladi et al. 等），可以将 SFT 触发 Feature Learning 的底层机制拆解为以下五个核心层面：

---

## 1. 损失函数与反向传播梯度的结构性放大（Cross-Entropy vs. Policy Gradient）

在神经网络理论（如 Chizat et al., 2019; _Provable Scaling Laws of Feature Emergence_, arXiv:2509.21519）中，隐藏层特征 $F$ 能否发生非线性旋转，取决于反向传播回隐藏层的梯度 $G_F$ 是否足以驱动内部权重离开 $\theta_0$ 的局部线性邻域。

- **非饱和的大幅值 Logits 梯度**：
  SFT 最小化的是交叉熵损失 $\ell_{\text{SFT}} = -\log \pi_\theta(y^*\vert{}x)$，其对输出 logits 的梯度为 $g_z = \pi_\theta(\cdot\vert{}x) - \mathbf{e}_{y^*}$。当目标 token $y^*$ 在基座模型下的初始概率 $\pi_{\theta_0}(y^*\vert{}x) \approx 0$ 时（这在长思维链 CoT、特定格式或新领域指令中极常见），梯度范数 $\Vert{}g_z\Vert{}_2$ 接近理论最大值 $\sqrt{2}$，且在每个 token 位置都提供**稠密（Dense）且方向一致**的强拉力。
- **对比 RL 的零梯度与稀疏信号**：
  在在线 RL（如 GRPO / DAPO）中，策略梯度带有 $\pi_\theta(y\vert{}x) \cdot A(x,y)$ 因子。如果某个推理路径的初始采样概率极低（$\pi_{\theta_0} \approx 0$），模型根本采不到它，梯度天然为 $0$；即便采到了，Advantage 的方差、KL 惩罚以及 clip 机制也会把参数更新限制在基座原本就高概率的切空间方向上（即 arXiv:2611.04061 所揭示的 **Primacy Bias** 与 **Lazy Regime**）。而 SFT 通过 Teacher Forcing 无视当前策略的概率分布，直接把低概率轨迹强行塞进输入前缀并施加最大梯度。

---

## 2. Off-Policy 强外推迫使“切映射”失效（OOD Prefix 驱动表征重组）

一阶线性化近似 $\mathbf{z}_{\text{lin}}(\mathbf{x}) = \mathbf{z}_{\theta_0}(\mathbf{x}) + \nabla_\theta \mathbf{z}_\theta(\mathbf{x})\big\vert{}_{\theta_0}^\top (\theta - \theta_0)$ 成立的前提是：$\theta - \theta_0$ 足够小，且训练分布与预训练表征空间高度对齐。

- **核方法近似的边界（Malladi et al., ICML 2023, arXiv:2210.05643）**：
  Malladi 等人证明，只有当下游任务被改写为**与预训练高度一致的完形填空（Prompt-based）形式**、且使用**极小学习率**时，SFT 才表现出近似固定 eNTK 的核回归行为（Fixed Features）。
- **生成式长序列 SFT 打破了这一前提**：
  在现代后训练（Post-training）中，SFT 面对的是长 CoT 推理、工具调用语法或全新领域推理路径。由于前缀 $y_{<t}$ 本身是 Off-policy 的（基座模型自己几乎不会生成的前缀），基座在 $\theta_0$ 处的特征映射 $\Phi_{\theta_0}(x, y_{<t})$ 往往缺乏能够线性组合出正确答案的基函数（即经验 NTK 谱的尾部模式极弱，见 arXiv:2605.31244）。为了降低这些 OOD 前缀上的交叉熵损失，单靠调整顶层（LM Head）的线性组合已经无法拟合，优化器必须通过多层链式法则改变中底层 Attention 的 $W_Q, W_K$ 路由模式和 MLP 激活门控——这就是实质性的 **Feature Learning**。

---

## 3. 学习率与损失曲率（Sharpness）对“特征漂移（Feature Drift）”的杠杆作用

EPFL 的最新研究 _**How Learning Rates Regulate Catastrophic Overtraining**_（arXiv:2604.13627, 2026）通过测量微调前后隐藏层表征子空间的最大主夹角（Maximum Principal Angle, MPA）以及 Gemma 3 的稀疏自编码器（SAE）特征激活变化，揭示了 SFT 走出 NTK 空间的微观动力学：

1. **MPA 随学习率呈线性放大，而 Loss 呈凸函数下降**：
   作者在单步插值轨迹 $(1-\alpha)\theta_t + \alpha\theta_{t+1}$ 上分析发现，表征空间的旋转角度 $\Delta \text{MPA}$ 几乎随学习率 $\eta$ 线性增长，而 $\Delta \text{Loss}$ 对 $\eta$ 是凸的（存在边际递减）。因此，在 SFT 中使用相对较大的学习率（典型全量 SFT 的 LR 往往比 RL 高一个数量级，例如 $1\text{e-}5 \sim 5\text{e-}5$ vs. RL 的 $1\text{e-}6$），会导致达到相同训练 Loss 时累积的表征旋转角（Feature Drift）大幅增加，直接脱离初始特征子空间。
2. **预训练末期的 Sharpness 放大了 SFT 的特征学习/漂移**：
   现代 LLM 在预训练末期经过 Learning Rate Decay 后，会进入损失曲率（Sharpness, $\text{Tr}(\nabla^2 \mathcal{L})$）较高的区域。当 SFT 带着新的数据分布进入这个高曲率区域时，初始微小的参数扰动会触发二阶曲率项 $\frac{1}{2}\Delta\theta^\top \nabla^2 \mathcal{L} \Delta\theta$ 的剧烈响应，迫使模型迅速逃离原有的局部极小盆地，重构特征方向。
3. **非稀疏的全局参数更新**：
   arXiv:2611.04061 的实证数据显示，RLVR 的参数更新高度稀疏（45%~80% 的参数几乎不动，只在少数“关键通道”微调），而全量 SFT（如 DS-R1-Distill-Qwen-1.5B）的更新稀疏度可低至 **2.8%**，几乎所有层级的权重矩阵都发生了协同位移，从而彻底改变了经验核 $K_{\text{FT}}$。

---

## 4. 尺度对称性与自适应优化器（AdamW）的非线性耦合

在 **ICML 2026 论文 _SIB: Reparameterization of LLMs for Better Learning-Forgetting under SFT_**（OpenReview `p6MoyF2fiq`）中，作者从 Transformer 的层间尺度对称性（Scale Symmetries，如 RMSNorm 与线性层之间 $W_{\text{div}}/\alpha, \alpha W_{\text{mul}}$ 的重参数化不变性）切入，解释了 SFT 为什么容易产生剧烈的特征改变：

- 在预训练收敛后，不同神经元/通道的权重范数 $\alpha$ 分布极其不均。
- 当 SFT 使用 AdamW 优化器时，对于那些在预训练中权重范数 $\alpha$ 较小、但对新 SFT 任务敏感的通道，其梯度按 $1/\alpha$ 放大，经过 Adam 的一阶/二阶矩归一化后，诱发的有效更新步长等效于 $\eta / \alpha$（在 $\alpha$ 很小时被急剧放大）。这种跨通道的非均匀放大打破了无限宽 NTK 假设下的“各权重均匀微扰”条件，使得少数休眠特征被迅速激活并主导新的表征空间。

---

## 总结：SFT 的 Feature Learning 是一把“双刃剑”

综合上述文献，SFT 能够走出 NTK 空间的原因可以浓缩为一句话：**SFT 利用无视当前策略概率的 Off-policy 强梯度、较大的更新步长以及密集的逐 token 交叉熵监督，在预训练留下的高曲率地形上强行旋转了隐藏层表征子空间（MPA 显著增大）。**

这也解释了后训练领域一个核心的实证现象：

- **正效应（能力注入）**：当基座模型完全缺乏某种推理模式或领域表征时（初始 NTK 空间不包含目标解），**必须先用 SFT 做 Feature Learning**，强行把新特征“刻”进权重里（arXiv:2611.14912 与 arXiv:2604.13627 均强调了这一点）；
- **负效应（灾难性遗忘 / Catastrophic Overtraining）**：正因为 SFT 跳出了初始 NTK 空间、旋转了原有特征基，原本依赖旧特征基的通用能力会遭到破坏（而留在 NTK 空间内的 RL 则几乎不遗忘旧知识，甚至能“修复”SFT 造成的表征偏移，见 Jin et al., 2025 _RL fine-tuning heals the OOD forgetting in SFT_）。
