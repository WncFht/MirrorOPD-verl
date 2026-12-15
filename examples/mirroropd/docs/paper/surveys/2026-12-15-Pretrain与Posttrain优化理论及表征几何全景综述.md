# Pre-training 与 Post-training 优化理论全景调研：从 Hessian、LR/BS 动力学到 Tight Frames 与后训练上限

> 更新日期：2026-12-15。面向 LLM 预训练与后训练（SFT / OPD / RLVR）的系统性优化理论手册。涵盖 **Hessian 谱、Edge of Stability、WSD/Cooldown、Batch Size/GNS/CBS、Weight Decay/μP/Muon、Superposition/Tight Frames/特征干涉、Post-training 隐式偏置与上限机制**，并与本仓库 `MirrorOPD-verl` 的本地诊断实验（含 `Qwen3-1.7B` Teacher Rollout 完整复核）做交叉印证。

---

## 1. 全局框架：Pre-training 与 Post-training 在优化几何上的根本差异

| 维度                 | Pre-training（预训练）                                                      | Post-training（SFT / OPD / RLVR）                                                                |
| -------------------- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| **起点几何**         | 随机初始化（近似各向同性、低锐度）                                          | 高度结构化的低损极小值（高锐度、已形成 Superposition / ETF 紧框架）                              |
| **核心矛盾**         | 有限算力下尽量压低全语料交叉熵（探索宽谷 → 结算收敛）                       | **可塑性（学新能力）vs. 稳定性（不破坏既有框架与生成分布）**                                     |
| **学习率（LR）角色** | 稳定期靠大 LR 保持低锐度与泛化；衰减期靠降 LR 落入谷底                      | 控制 **Lazy vs. Rich Regime** 的主开关；过大即引发特征漂移与生成式遗忘                           |
| **批大小（BS）角色** | 由 **Critical Batch Size (CBS)** 与梯度噪声尺度（GNS）决定算力–样本效率拐点 | 在固定 epoch 下决定优化步数与随机噪声；与 LR 共同决定增益–保留前沿                               |
| **主要瓶颈 / 上限**  | 数据/参数 Scaling Law（强叠加下的 $1/m$ 几何下界）                          | RL 的支持集与熵坍塌；SFT 的 OOD 特征干涉与长尾覆盖；OPD 的跨状态 Jacobian 响应错位与信用分配盲区 |

---

## 2. Pre-training 优化理论：Hessian、LR、Batch Size 与现代优化器

### 2.1 Transformer 的 Hessian 谱结构：为什么 SGD 不行而 AdamW 可以？

- **Block Heterogeneity（块异质性）**：**Zhang et al. (`arXiv:2402.16788`, _Why Transformers Need Adam: A Hessian Perspective_)** 系统测量了 Transformer 的分块 Hessian 谱（Attention Q/K/V/O、MLP、Embedding、LayerNorm），发现不同参数块的 Hessian 特征值尺度相差数个数量级（**跨块异质性**），而同一块内部相对齐整。
    - **为什么 SGD 惨败**：SGD 对所有参数共享一个标量学习率 $\eta$，为了不让最大特征值块（如 Embedding/LayerNorm/特定 Attention 块）发散，$\eta$ 必须压得很小，导致曲率小的块完全学不动。
    - **AdamW 的本质作用**：对角二阶矩预条件 $M = (\sqrt{\hat v_t} + \epsilon)^{-1}$ 近似做了**逐坐标/逐块的曲率归一化**，把不同块的有效 Hessian 谱拉到同一量级。
- **Hessian 的 Bulk + Outlier 双段结构**：深度网络（含 Transformer）的 Hessian 谱由大量接近 0 的平缓方向（Bulk）和少量极大的正特征值（Outliers，数量常与任务有效自由度/类别或高频结构相关）组成。

### 2.2 Edge of Stability (EoS)、Adaptive EoS (AEoS) 与 Edge of Convexity (EoC)

1. **经典 EoS（Cohen et al., `arXiv:2103.00065`）**：
    - 在固定步长 $\eta$ 的梯度下降中，模型会经历**渐进锐化（Progressive Sharpening）**：Hessian 最大特征值（sharpness）$\lambda_{\max}(\nabla^2 L)$ 单调上升，直到触及稳定性阈值 **$2/\eta$**，随后在 $2/\eta$ 附近振荡前进（loss 呈非单调锯齿下降）。
2. **Adaptive EoS（AEoS，Cohen et al., `arXiv:2207.14484`）**：
    - 在 Adam 等自适应优化器中，稳定性由**预条件后的有效 Hessian 最大特征值** $\lambda_{\max}(M^{1/2} H M^{1/2})$ 决定（阈值约 $38/\eta$ 量级，依赖 $\beta_1, \beta_2$）。当真实曲率 $H$ 上升时，二阶矩 $v_t$ 增大导致 $M$ 缩小，形成负反馈自稳定，使 Adam 能在高曲率区域继续推进。
3. **LLM 预训练的最新修正（2026）**：
    - 近期在高达 1.7B 参数 LLM 上实测发现，EoS 普遍存在但**并非处处成立**：
        - **Edge of Convexity (EoC)**：大规模 Transformer 中存在与 LR 无关的持续负曲率（Hessian 负特征值），导致局部二次近似失效；
        - **LR 衰减期 EoS 消失**：当进入 WSD 的 decay/cooldown 阶段（$\eta$ 骤降）或 batch size 低于临界值时，EoS 振荡特征消失，但**真实锐度 $\lambda_{\max}(H)$ 因 $2/\eta$ 上界抬升而急剧跃升**（这是后文 Catastrophic Overtraining 的直接伏笔）。

### 2.3 学习率调度与 WSD / Cooldown 的几何本质（River-Valley 景观）

- **River-Valley 假说（Wen et al., `arXiv:2410.05192`, _Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective_）**：
    - 将 LLM 预训练损失景观刻画为**“河谷（River-Valley）”结构**：沿着“河床”方向曲率极小、坡度平缓（承载长期语言建模进展），垂直于河床的“河岸”方向曲率极大（对应高频/易振荡方向）。
    - **Stable 阶段（恒定大 LR）**：大步长让参数在陡峭河岸之间来回弹跳（Loss 看起来下降慢且高），但沿着平缓河床方向快速前进。
    - **Decay / Cooldown 阶段（快速降 LR）**：步长缩小后，河岸方向的弹跳瞬间平息，参数迅速“沉入河床底部”，带来预训练 loss 的剧烈断崖式下降。
- **Cooldown 的双刃剑（Catastrophic Overtraining）**：
    - **Springer et al. (2025)** 发现预训练更晚的 checkpoint 本身更强，微调后 OOD 反而更差（灾难性过训练）。
    - **Rofin, Varre & Flammarion (`arXiv:2604.13627`, EPFL)** 在 WSD 调度的 Apertus 8B、SmolLM3 3B 上实证发现：**Stable 阶段基座锐度几乎平坦，一旦进入 LR Cooldown 期，基座锐度飙升，同时后续微调的特征漂移（MPA）与 OOD 遗忘同步骤增**。因为微调稳定性取决于 $\eta_{\mathrm{FT}} \times \text{sharpness}$，更锐利的基座等效于放大了微调学习率。

### 2.4 Batch Size 理论：Gradient Noise Scale (GNS) 与 Critical Batch Size (CBS)

- **经典 GNS（McCandlish et al., 2018）**：
    - 记真实梯度为 $G = \mathbb{E}[g]$，单样本梯度协方差为 $\Sigma$，定义简单噪声尺度 $B_{\mathrm{simple}} = \mathrm{tr}(\Sigma) / \|G\|_2^2$（二阶加权版为 $B_{\mathrm{noise}} = \mathrm{tr}(H\Sigma) / (G^\top H G)$）。
    - 当 $B \ll B_{\mathrm{crit}}$ 时，处于**噪声主导区**：增大 $B$ 几乎线性减少所需步数（数据并行完美扩展）；当 $B \gg B_{\mathrm{crit}}$ 时，处于**曲率/信号主导区**：继续增大 $B$ 几乎不再减少步数，纯浪费 token 算力。
    - _注：这与本仓库定义的去对角跨题梯度相干度 $D_Q$ 直接等价——$B_{\mathrm{noise}} \approx (1 - D_Q) / D_Q$（当 $D_Q \le 0.0025$ 时，$B_{\mathrm{noise}} \ge 400 > B=256$，单批内 99.75% 梯度能量互相抵消）。_
- **LLM 预训练 CBS 的 2024–2026 新发现**：
    - **Merrill et al. (`arXiv:2505.23971`, _Critical Batch Size Revisited_)**：传统 GNS 公式在非线性的 AdamW 下常低估真实 CBS；通过 checkpoint 分叉直接实测瞬时 CBS，发现 **CBS 在初始化时接近 0，随训练快速增长并最终进入平台**，从理论上严格证明了 **Batch Size Warmup** 的最优性（在 OLMo 级模型上节省高达 43% 梯度步）。
    - **Zhang et al. (`arXiv:2410.21676`) & Bergsma et al. (`arXiv:2505.13738`, _Power Lines_)**：最优与临界 batch size 主要随**总训练数据量 $D$ 呈幂律增长**，而几乎独立于模型参数量 $N$。

### 2.5 Weight Decay、Timescale 不变量、$\mu$P 与 Muon/SOAP

- **AdamW 的时间尺度不变量（Bergsma et al., `arXiv:2505.13738`；Wang & Aitchison）**：
    - AdamW 的权重衰减等效于对历史梯度做指数滑动平均（EMA），其有效记忆时间尺度为：
      $$\tau = \frac{B}{\eta \lambda D}$$
      其中 $B$ 为 batch size，$\eta$ 为学习率，$\lambda$ 为 decoupled weight decay，$D$ 为总 token 数。保持训练动力学不变要求 $\lambda$ 随 $B$ 线性缩放，而最优 $\tau$ 随 tokens-per-parameter（$D/N$）规律变化。
- **$\mu$P（Maximal Update Parameterization，Yang & Hu）**：
    - 区分 **Lazy (NTK) 极限**（宽度 $m\to\infty$ 时权重相对变化 $\to 0$，特征被冻结在初始化）与 **Rich ($\mu$P) 极限**（每层激活变化保持 $\Theta(1)$，实现真正的跨尺度特征学习），使小模型调好的 LR 可以零样本迁移到百亿参数模型。
- **矩阵结构优化器（Muon / SOAP）如何打破 AdamW 的 CBS 墙**：
    - **Muon** 通过 Newton–Schulz 迭代对二维权重矩阵的动量梯度做**近似正交化（polar factor / 谱归一化）**，而非像 AdamW 那样逐元素归一化；**Sato et al. (`arXiv:2507.01598`)** 与 **NVIDIA (2025/2026)** 证明，Muon 和 SOAP 在极大 batch size（高达 100M tokens/step）下仍保持高样本效率，**显著扩大了 Critical Batch Size 上限**，并改写了传统 EoS 曲率饱和形态。

---

## 3. 表征几何基础：Superposition、Tight Frames (ETF) 与特征干涉

这一节把预训练形成的内部表征几何与后训练遗忘/上限直接打通。

### 3.1 从 Superposition 到 Welch Bound 与 Equiangular Tight Frames (ETF)

- **核心矛盾**：LLM 需要表达的语义概念数 $k$ 远大于残差流维度 $m$（$k \gg m$），因此必然依赖 **Superposition（特征叠加）**（Elhage et al., 2022, _Toy Models of Superposition_），借助特征激活的极高稀疏性（$S \to 1$）与非线性（ReLU / 负偏置）来抑制串扰。
- **Welch Bound 与 ETF（Liu, Liu & Gore, `arXiv:2505.10465`, _Superposition Yields Robust Neural Scaling_）**：
    - 在 $m$ 维实空间中排布 $\nu \ge m$ 个单位特征向量 $w_i$，其最大成对内积满足经典 **Welch 下界**：
      $$\max_{i \neq j} |w_i \cdot w_j| \ge \sqrt{\frac{\nu - m}{m(\nu - 1)}} \approx \sqrt{\frac{1}{m}} \quad (\nu \gg m)$$
    - 下界当且仅当向量构成 **Equiangular Tight Frame（ETF，等角紧框架）** 时取到（与 Neural Collapse, Papyan et al. 2020 同源），且实空间 ETF 最多容纳 $\nu \le \frac{m(m+1)}{2}$ 个方向。
    - **Weight Decay 控制强/弱叠加相变与 Scaling Law**：
        - **大 Weight Decay（弱叠加）**：只表征前 $m$ 个最高频特征，损失取决于未学特征的频率尾巴 $L \propto m^{-(\alpha - 1)}$（依赖数据 Zipf 指数 $\alpha$）；
        - **小/负 Weight Decay（强叠加）**：约 $m^2/2$ 个高频特征自组织成 **ETF-like 结构**，成对平方内积均值严格按 $1/m$ 衰减，从而不依赖数据细节地导出鲁棒的 **$L \propto 1/m$ Scaling Law**。作者在 OPT、GPT-2、Qwen2.5、Pythia（100M–70B）的 LM Head 上实测验证：平方重叠按 $1/m$ 衰减，经验维度指数 $\alpha_m = 0.91 \pm 0.04$（与 Chinchilla $N \propto m^{2.52}, \alpha_N=0.35 \implies \alpha_m = 0.88$ 吻合）。

### 3.2 窄域 SFT 如何破坏 ETF：Feature Collapse 与 Laguerre–Voronoi 边界突破

- **Chen, Zhu & Wang (`arXiv:2611.05003`, _Unifying and Beyond the Theory of Pervasive Capability Degradation in LLM Post-training SFT from Feature Interference_)** 给出了完整的自底向上几何机制：
    1. **损失权重从 $L_1$ 向 $L_N$ 转移**：
       预训练中特征高度稀疏（$S \to 1$），重构损失由单特征独立激活项 $L_1$ 主导，模型将特征打包成近正交多面体（$|f_i^\top f_j| \le \epsilon \ll 1$）。进入窄域 SFT 数据集 $\mathcal{D}_T$ 后，任务相关的 $N$ 个特征高频**强共现**，损失转移到高阶共现项 $L_N$，其复合干涉代价按 **$\mathcal{O}(N^2)$** 爆炸：
       $$\mathcal{C}_{\mathrm{inter}}^{(N)} = I \sum_{n=1}^N \left(\sum_{j \neq n} f_n^\top f_j\right)^2$$
    2. **几何相变（Feature Collapse）**：
       在容量受限时，相比把共现特征正交化，将它们**坍缩合并到单一主成分方向 $f_{\mathrm{PCA}} = \frac{f_a + f_b}{\|f_a + f_b\|_2}$** 不仅消除了对内干涉，还释放了正交方向 $v$ 以降低与其余特征的串扰。
    3. **Ghost Signal Spike $\to$ Laguerre–Voronoi 预测翻转**：
       当通用任务 $\mathcal{D}_G$ 单独触发某个特征 $f_i \in \mathcal{S}$ 时，坍缩后的模型通过 $f_{\mathrm{PCA}}$ 重建，在所有同组休眠通道上激发**幽灵信号尖峰** $\Delta a_j = f_j^\top h_{\mathrm{recon}} \gg 0$，经层间 Jacobian 传播在输出层产生强各向异性激活位移 $\delta h \approx J_{\ell\to L}(x)\delta r_\ell$。由于 unembedding 矩阵 $W_U$ 将隐空间划分为 **Laguerre–Voronoi 图（LVD）**，一旦 $(W_{U,k} - W_{U,y})^\top \delta h \ge M_{y,k}^{(0)}$，激活越过决策超平面，发生离散预测翻转，即广泛能力退化（PCD）。

### 3.3 权重谱 $\Sigma$ vs. 奇异框架 $(U, V)$：外部文献与本地实验的一致结论

- **外部 SVD 分析**：**`arXiv:2509.12235`**（_RL Fine-Tuning Heals OOD Forgetting in SFT_）与 **`arXiv:2601`**（_Understanding Post-Training Structural Changes_）发现，SFT 与 RL 后训练中权重矩阵的**奇异值 $\Sigma$ 基本保持稳定/均匀缩放**，而任务能力学习、SFT 引发的 OOD 遗忘以及 RL 对遗忘的修复，主要由**奇异向量框架 $(U, V)$ 的旋转**承载。
- **本地决定性实验完全印证**：
    - 在 [谱恢复与 RKL.md](../../experiments/teacher-transfer/checkpoint-dynamics/谱恢复与RKL.md) 与 [跨模型结果.md](../../experiments/teacher-transfer/absorption/跨模型结果.md) 中，将权重替换为 $U_1 \Sigma_0 V_1^\top$（恢复初始奇异值），**16/16 条件及 E94–E104 的拟合几乎 100% 保留**；反之替换为 $U_0 \Sigma_1 V_0^\top$（恢复初始框架），**16/16 条件 RKL 退回初始模型的 91.4%–99.3%**。
    - 同时，本地在 [2026-12-08-OPD 全量实验总结与平台本质深度报告.md](../archive/stage-reports/2026-12-08-OPD全量实验总结与平台本质深度报告.md) 中直接观测到“表征混叠拔河”：高余弦跨题近邻（$\cos > 0.85$）中有 **36.2%–40.7%** 收到教师反向梯度，多留 `+0.118 ~ +0.403 nats` 残差 KL，与上述 Superposition 特征干涉理论高度呼应。

---

## 4. Post-training（SFT / OPD / RLVR）优化动力学与上限理论

### 4.1 学习率与批大小的隐式偏置：戳破“Off-Policy 必然遗忘”的混杂归因

四篇 2026 年独立研究形成了极其严密的证据闭环：

1. **单步凸性–线性漂移机制（EPFL, `arXiv:2604.13627`）**：单步 SFT 损失 $\ell(\alpha)$ 呈凸性，残差流子空间旋转（Mean Principal Angle, MPA）呈线性，导致每单位损失下降的特征漂移代价 $\frac{\alpha}{\ell(0)-\ell(\alpha)}$ 随 LR 单调递增。大 LR 推入 rich regime 覆盖预训练特征；小 LR 留在 lazy regime 保旧。
2. **公开 Checkpoint 的 LR 混杂（Cambridge, `arXiv:2609.35259`）**：公开文献中 SFT 的 LR 中位数（`5e-6`）比 RL（`5e-7`）大整整一个数量级。在强到弱蒸馏全因子解耦（OnPD/OffPD × FKL/RKL × LR）中：**LR 主导遗忘与参数更新稀疏度**（低 LR 遗忘 $\le 1.3$ pp、稀疏度 85%–90%；高 LR 遗忘 11–14 pp、稀疏度 52%–60%，同 LR 下 OffPD 至少与 OnPD 一样稀疏）；**KL 方向主导稳定性与覆盖度**（Theorem C.1 证明 FKL 梯度一致有界且对 rollout 分布 Lipschitz 稳定；Theorem C.2 证明 RKL 无分布无关稳定界）。
3. **Retention-Aware 调参平反（TTIC / Apple, `arXiv:2611.34579`）**：仅按新任务准确率选参会在 3 pp 平台区内撞上遗忘断崖；采用联合效用 $\Delta_{\mathsf{L}} + \Delta_{\mathsf{R}}$ 并选**低 LR + 小 BS（如 16）**后，原版 off-policy SFT 在 Science、ToolUse、MMLU、IFEval 及三阶段顺序微调上追平 SDFT/GRPO。且**遗忘高度集中在生成式能力（20–49 pp）**而非多选知识（3–8 pp），可用 `{MMLU, MATH, WildGuardTest}` 三元组 + 二分搜索省 81% 调参算力。
4. **OOD $1/p_t$ 梯度爆炸与数据重对齐（SEU / MSRA, `arXiv:2602.12222`）**：对于强 Instruct/Thinking 模型，外部强教师（如 R1）数据分布偏移过大时仅改 SFT loss 仍掉点；通过 SNR 最优的 Centered Log-Likelihood $\varphi_t = \log p_t(x_t) + H(p_t)$ 构造损失调制（IDFT）与熵自适应数据重写（Hinted Decoding），可在 SFT 管线内超越 Rej@16 / DPO@16 / SimPO@16。

### 4.2 平坦度（Flatness）、模式连通性（LMC）、SAM 与 Fisher 信息

- **Linear Mode Connectivity (LMC)**：持续微调中发生灾难性遗忘的几何标志，是优化路径离开预训练低损盆地、与基座失去线性模式连通性（如 I-LoRA 通过权重空间插值维持旧/新任务间的低损通道）。
- **SAM 与 Flat-RLVR**：将 Sharpness-Aware Minimization（SAM）引入 SFT 与 RLVR（如 _Flat-RLVR_, _GRPO-SG_），显式惩罚最坏邻域损失上升，把参数推向平坦极小值以同时提升泛化与防遗忘。
- **Fisher 信息保护**：利用对角 Fisher 信息矩阵（如 EWCLoRA）屏蔽对旧分布敏感的参数子空间，在无需回放旧数据的情况下抑制特征干涉。

### 4.3 RLVR 上限：Reweighting、Pass@k 收缩、Entropy Collapse 与突破边界

- **Base Support 上限与 Pass@k 收缩**：Yue et al. (NeurIPS 2025) 与 _The Invisible Leash_ (`arXiv:2507.14843`) 证明标准 RLVR 主要做已有路径的 reweighting/sharpening，大 $k$ 下 `pass@k` 常低于基座（Pass@k Inversion）。
- **熵坍塌与 Rank Inversion**：早期正优势更新持续耗竭熵；若前置 SFT 过训导致熵已枯竭，后续 GRPO 组内优势方差趋零，产生“SFT 越强、RL 后越差”的 Rank Inversion（2026）。
- **突破路径**：长程参考重置（**ProRL**, `2505.24864`）、超大广度探索（**BroRL**, `2510.01180`, $N=512$）、均衡聚合（**Balanced Aggregation**, `2605.04077`）、全象限裁剪（**ABC-GRPO**, 2026.08）、锚点隐状态对齐（**Hidden-Align**, `2606.03234`）以及结果级与教师蒸馏融合。

### 4.4 SFT 泛化上限：长尾解题方法覆盖（`arXiv:2611.14912`）

- **NUS / Yale (`2611.14912`)** 证明“RL 泛化、SFT 记忆”很大程度上源于**数据源失配（纯强教师轨迹）**与**rollout 预算不公（prompt 级 10k vs. RL 总 rollout 138k）**。
- 单层 Attention 理论证明：SFT 外积梯度被高频头部解法垄断，尾部解法注意力 logit 偏小，在仅含尾部线索的 OOD 题上注意力被连接词平分（准确率封顶 $\le 1/2$）；而 RL 对所有正确解法对称奖励。匹配 RL 总 rollout 预算并混合数据源（把尾部方法推过 $p_{l,k} \ge 1/\log K$ 覆盖阈值）后，SFT 在 12 项非数学通用推理上追平并超越 RL。

---

## 5. 本地 `MirrorOPD-verl` 实验全景复盘与纠偏

### 5.1 纠偏：`Qwen3-1.7B` vs. `R1-1.5B ← Polaris-7B` 上 Teacher Rollout 的不同形态

核查本地 [qwen-sources.md](../../experiments/rollout-policy/qwen-sources.md) 与 [exp.md](../exp.md)（§3–5）后，**`Qwen3-1.7B ← Qwen3-4B-Instruct-2507` 上 Teacher Rollout 的真实全貌如下**：

| 实验配对与目标                                                                                                          | 条件                                             |                 Math5 / 宏平均 |                        触顶率 / 均长 | 关键细粒度现象                                                                                                                                                                        |
| ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ | -----------------------------: | -----------------------------------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`R1-1.5B ← Polaris-7B`** (RKL, 640u, [r1-sources.md](../../experiments/rollout-policy/r1-sources.md))                 | `P-S0` / `P-S`                                   |            **53.28% / 52.02%** |                    5.5%–7.4% / 8.35k | 学生前缀大幅领先                                                                                                                                                                      |
|                                                                                                                         | `P-PM` / `P-LM` / `P-T`                          |   46.75% / 44.09% / **37.45%** |        **19.0%–30.9%** / 10.3k–12.9k | 异源强师前缀引发严重触顶与长度膨胀崩塌                                                                                                                                                |
| **`Qwen3-1.7B` (non-thinking) ← `4B`** (RKL, 640u, [qwen-sources.md](../../experiments/rollout-policy/qwen-sources.md)) | `initial`                                        |                         26.64% |                                    — | 初始起点                                                                                                                                                                              |
|                                                                                                                         | `S0` / `S` (current)                             |            **49.83% / 47.74%** |                                    — | `S0-S` 区间跨零；`S` 显著高于 `LM/PM/T`                                                                                                                                               |
|                                                                                                                         | `TM` / `LM` / `PM`                               |       45.54% / 44.50% / 42.47% |                                    — | 混合前缀居中                                                                                                                                                                          |
|                                                                                                                         | **`T` (teacher)**                                | **38.91%** (`-8.83 pp` vs `S`) |       训练均长 3.7k（短于 `S` 4.8k） | 固定 `Teacher-Math RKL` 全场最低（`0.2570`），`Teacher-Code RKL` 退化最少（`0.9944` vs `S` `1.1596`），但自由生成明显落后                                                             |
| **`Qwen3-1.7B ← 4B`** (**FKL**, B64/16K, [exp.md](../exp.md))                                                           | **`FKL teacher @ u80 / u160`**                   |            **42.10% / 41.90%** | **仅 3.57% / 2.67%**，均长 7.6k–8.4k | **没有发生触顶崩塌！** 在 4K 短预算内甚至略高于切换分支（30.87% vs 30.05%），固定 `T-FKL` 最低（0.1730）；瓶颈在于 4K–16K 自由生成暴露偏差                                            |
|                                                                                                                         | **`FKL teacher80→current @ u160 / u320 / u480`** |   **48.63% / 49.05% / 49.36%** |                u160 触顶仅 **0.25%** | 一旦从 teacher 切回 current，4K–16K 收益立刻补齐（+6.58 pp），OOD3 达 **39.69%**（u320）；但相对全程 `current FKL @ u160`（`50.20% / 39.56%`），前 80 步 teacher 预热未带来额外净增益 |

> **准确结论**：在 `Qwen3-1.7B ← 4B` 上，Teacher Rollout **并非**因为触顶失控而失败（FKL teacher 触顶率仅 `2.67%`、回答更短、且固定教师分布拟合最好），而是因为**前缀适应错位（Exposure Bias）**——学生自由生成时在早期分叉走向了教师未访问过的路径，导致 4K–16K 区间无法兑现为准确率；切回 `current` 即可迅速修复，但前 80 步 teacher 预热并不能把平台抬高到全程 `current` 之上。

### 5.2 本地已证实 vs. 已证伪的后训练平台核心证据

1. **已证伪**：
    - 换词表散度公式或加近端 anchor 破平台（5 种全词表目标 u320 全卡在 `48.2%–50.0%`）；
    - 高 CKA（`>0.99`）= 主干被 Lazy/NTK 锁死（Backbone 承载 **97%–99%** 功能变化，$\Delta W$ 右子空间持续旋转 `35°–50°`）；
    - 完整权重奇异值谱 $\Sigma$ 学不动（换回 $\Sigma_0$ 拟合几乎不变，换回框架 $(U_0, V_0)$ 抹去 91%–99% 收益）；
    - 仅词表中心化导致 KL/RL 切掉公共特征（所有 softmax 目标严格词表零和）。
2. **已证实**：
    - **起点谱系距离决定可吸收上限**：MiMo-7B 邻近阶段（`Base→Direct-RL`、`SFT→SFT+RL`）降 RKL `90%–96%` 并复刻教师；跨分支（`Base→SFT`、`SFT→Direct-RL`）仅降 `27%–31%`。
    - **两阶段相变 + Jacobian 响应效率鸿沟**：同源 `JustRL` vs 异源 `Polaris-7B` 的单位请求 Jacobian 响应效率 $A$ 差 **5.91 倍**，32 批梯度基底覆盖留出能量 `77.7% vs 26.2%`；`Qwen 1.7B ← 4B` 在 u80 耗尽共享低秩后，跨题梯度余弦归零（`-0.037 ~ +0.007`），留出净留存跌至 **`7.2%`**。
    - **高复用（reuse）与 AdamW 预条件放大滞后/噪声**：降低 reuse（8→2）使净下降 $G$ 增 68%；共享输出层仅占原始梯度能量 1.4%，却占 AdamW 预条件步长能量 `88.5%–96.2%`。
    - **OPD 上限显著高于同模型纯 RL**：本地 `Qwen3-1.7B ← 4B` 的 `RKL + S0 (4K, b128, r1) @ u60` 达 Math5 **`53.97%`**（MATH-500 `88.35%`、AMC23 `76.48%`、AIME24 `41.77%`、AIME25 `31.25%`、AIME26 `31.98%`，24K 评测），显著高于当前公开 `DAPO-Math-17K` 纯 RL 上限（`2606.03234`: AIME24 `31.87%`、AIME25 `27.50%`、AIME26 `24.27%`）。

---

## 6. 实操指南：Pre-training 到 Post-training 的优化决策 Cheat Sheet

| 调控旋钮                     | Pre-training 原则                                                                                               | Post-training（SFT / OPD / RLVR）原则                                                                                                                                                                     |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Learning Rate ($\eta$)**   | WSD 稳定期用较大 LR 沿河床快速推进；**注意 Cooldown 不宜过度拉高锐度**以免伤害下游可塑性（`2604.13627`）        | **遗忘第一主开关**。SFT/OPD 必须做 retention-aware 调参（通常比纯新任务最优 LR 低 2–5×）；注意不要拿大 LR 的 SFT 和小 LR 的 RL 做不公平对比                                                               |
| **Batch Size ($B$) & Reuse** | 遵循 **BS Warmup** 贴合随训练增长的 CBS（`2505.23971`）；超大 BS 时优先考虑 Muon / SOAP                         | 固定 epoch 的 SFT 下优先 **低 LR + 小 BS（如 16）**（`2611.34579`）；OPD 后期应**降低 batch reuse** 避免批次特有偏移放大（本地实证）                                                                      |
| **Weight Decay ($\lambda$)** | 保持时间尺度 $\tau = B/(\eta\lambda D)$ 稳定（`2505.13738`）；适度偏小以维持强叠加 $1/m$ 标度律（`2505.10465`） | 后训练常设 0 或极小，避免额外收缩预训练框架；若用则需随 $B$ 缩放                                                                                                                                          |
| **Rollout / 数据来源**       | 广覆盖、高稀疏度以建立健康 ETF 紧框架                                                                           | 避免直接拿强异源教师少量轨迹硬训 SFT；优先贴近基座的足量唯一 rollout（覆盖长尾方法 `2611.14912`）或数据重对齐（HD+IDFT `2602.12222`）；OPD 中 `S0`/可控前缀优于盲目常数 0.5 混合                          |
| **KL 方向与监控**            | —                                                                                                               | FKL 对 rollout 稳健且 pass@k 覆盖好；RKL 高度依赖前缀质量与梯度裁剪（`2609.35259`）。**防遗忘监控必须包含生成式任务**（如 `{MMLU, MATH, WildGuardTest}` 或本地 `OOD3`），绝不能只盯多选基准或固定 bank KL |
